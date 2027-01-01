"""Stable desktop entry and the entry point offered by launcher-aware Sync releases."""
from __future__ import annotations

import http.client
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__":   # The pinned launcher is invoked by path with isolated Python.
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))

from tools.paths import BOT as ROOT  # noqa: E402
from workers import launcher as ln  # noqa: E402

BUSY = 2
POOL_ENTRY = "workers/pool_entry.py"
B418_COMMIT = "530e96e953069b18e5681762a671ec1c5cb00912"
B418_LAUNCHER_SHA = "1f99510988095e332c348003a4d3b536f05e317f45e99d97e249b226ee3d47db"
# Keep the handover and drain protocol available while importing the verified legacy launcher and its own imports.
LEGACY_ENTRY = """import runpy, sys
sys.path.insert(0, sys.argv[1])
entry = runpy.run_path(sys.argv[2])
raise SystemExit(entry['main'](sys.argv[3:], legacy=True))
"""


def launcher_member(manifest):
    files = manifest["files"]
    if POOL_ENTRY in files:
        return POOL_ENTRY
    if (manifest["commit_sha"] == B418_COMMIT
            and files.get("workers/launcher.py", {}).get("sha256") == B418_LAUNCHER_SHA):
        return "workers/launcher.py"
    return None


def connect_pinned(worker):
    mode, address, pin = worker.coordinator
    client = ln.PoolClient(address, worker.ca, worker.identity, pin=pin)
    # Read readiness under the original TLS pin. Only send the operating expectation once readiness is confirmed.
    ready = client.request("GET", "/worker-ready")
    if not isinstance(ready, dict) or ready.get("status") != "ready":
        raise PermissionError("Worker processing is paused on POOL_LEAD.")
    client.mode = mode
    return client


def stage_release(worker, client, index):
    requested = index["release"]
    if not requested or (worker.desired and worker.desired[0] == requested):
        return
    try:
        pinned, manifest = ln.pool_release(client, worker.data, requested)
        worker.desired = (requested, pinned, launcher_member(manifest) is not None)
    except (OSError, ValueError, RuntimeError) as error:
        worker.release_error = f"Release refused ({type(error).__name__})"


def stage_worker(worker, _client, index):
    requested = index["release"]
    stop = ln.sf.beneath(worker.local, "stop")
    if worker.child and worker.child.poll() is None:
        if worker.active != requested:
            stop.touch()
        return
    if worker.desired is None or worker.desired[0] != requested:
        return
    farm = ln.sf.beneath(worker.data, "pool-farm.json")
    pool = {"schema": ln.sf.SCHEMA, "hostname": socket.gethostname(), "spool": str(worker.share),
            "local": str(worker.local), "pool": True}
    runner_idle = False
    try:
        with ln.sf.locked(worker.local / "runner.lock", attempts=1):
            runner_idle = True
            with ln.sf.locked(worker.local / "worker.lock", attempts=1):
                if (worker.launcher_release is not None and requested != worker.launcher_release
                        and requested not in worker.ignored_launchers and worker.desired[2]):
                    return ln.HANDOVER
                ln.sf.save(farm, {**pool, "role": index["lane"]})
                stop.unlink(missing_ok=True)
    except BlockingIOError:
        if not runner_idle:
            # The stop marker stops new leases and lets active ones finish. The runner releases its own lock.
            try:
                existing = ln.sf.get(farm)
            except (OSError, ValueError):
                return
            if (isinstance(existing, dict) and existing.get("pool") is True
                    and all(existing.get(key) == value for key, value in pool.items())):
                stop.touch()
        return
    from tools.worker_farm.runner import pinned_environment

    pinned = worker.desired[1]
    worker.child = subprocess.Popen([sys.executable, "-I", "-B", str(pinned / "tools/worker_farm/runner.py"),
                                     "work", "--farm", str(farm)], cwd=pinned, env=pinned_environment(worker.local))
    worker.active, worker.release_error = requested, None


def run_session(worker):
    worker.local.mkdir(parents=True, exist_ok=True)
    revision, last_seen = None, 0
    pending_pause = None
    threads = [threading.Thread(target=worker.background, args=(method, delay), daemon=True) for method, delay in
               ((worker.results, ln.POOL_POLL), (worker.stage_release, ln.POOL_POLL),
                (lambda client, index: worker.prepare(client, index) if worker.active == index["release"] else None,
                 ln.POOL_POLL),
                (lambda client, index: worker.mirror(client, index) if worker.active == index["release"] else None, 30))]
    with ln.sf.locked(worker.local / "launcher.lock", attempts=1):
        for thread in threads:
            thread.start()
        handover = False
        try:
            while not worker.closed.is_set():
                try:
                    if pending_pause is not None:
                        worker.sync_inbox(pending_pause)
                        pending_pause = None
                    try:
                        if worker.client is None:
                            worker.client = worker.connect()
                            if worker.client is not None and worker.coordinator:
                                print("Connected to POOL_LEAD. The OKX worker is running.", flush=True)
                        if worker.closed.is_set():
                            break
                        index = None
                        if worker.client is not None:
                            index = worker.client.request("GET", "/lane")
                            if not isinstance(index, dict):
                                raise ValueError("Invalid Pool lane response")
                            current_revision = index["sync_revision"]
                            worker.sync_inbox(index)
                    except (ValueError, KeyError, TypeError) as error:
                        raise PermissionError("Coordinator reply or pin refused") from error
                    if index is not None:
                        last_seen = time.monotonic()
                        worker.index = index
                        worker.events(worker.client, index)
                        if worker.stage_worker(worker.client, index) == ln.HANDOVER:
                            handover = True
                            return ln.HANDOVER
                        if revision != current_revision:
                            revision = current_revision
                            worker.sync_now.set()
                            worker.sync_now.clear()
                except (OSError, ValueError, http.client.HTTPException) as error:
                    if isinstance(error, (PermissionError, ValueError)) or time.monotonic() - last_seen >= 10:
                        if worker.index is not None:
                            pending_pause = {**worker.index, "mode": "paused", "entries": {}}
                        worker.index, worker.client = None, None
                worker.closed.wait(ln.POOL_POLL)
        finally:
            worker.closed.set()
            if handover:
                worker.sync_now.set()
                for thread in threads:
                    thread.join()
            elif worker.child and worker.child.poll() is None:
                (worker.local / "stop").touch()


def offer(data, ca, identity, coordinator):
    """Authorize again at handover. The child exit code alone never authorizes execution."""
    client = ln.PoolWorker(data, ca, identity, coordinator).connect()
    if client is not None:
        index = client.request("GET", "/lane")
        if not isinstance(index, dict):
            raise ValueError("Invalid Pool lane response")
        if index.get("mode") == "paused":
            raise PermissionError("Pool lane is paused")
        if requested := index.get("release"):
            pinned, manifest = ln.pool_release(client, data, requested)
            if launcher_member(manifest):
                return requested, pinned, manifest["canonical_sha256"]
    return None


def serve(data, ca, identity, coordinator=None):
    """Run one launcher at a time. A failed candidate falls back to the last verified launcher or the bootstrap."""
    work = ln.sf.beneath(data, "work")
    work.mkdir(parents=True, exist_ok=True)
    active = previous = None
    try:
        with ln.sf.locked(work / "launcher-entry.lock", attempts=1):
            rejects = ln.sf.beneath(work, "launcher-rejected.json")
            try:
                rejected = [ln.sf.release_version(item) for item in (ln.sf.get(rejects) or [])[-20:]]
            except (OSError, ValueError, TypeError):
                rejected = []
            while True:
                try:
                    if active:
                        release_id, root, digest = active
                        manifest = ln.rel.verify(root, release_id, check_environment=True, allow_pycache=False)
                        member = launcher_member(manifest)
                        if manifest["canonical_sha256"] != digest or member is None:
                            raise ValueError("Launcher release no longer matches the coordinator's manifest")
                        command = [str(root / member)] if member == POOL_ENTRY else [
                            "-c", LEGACY_ENTRY, str(root), str(ROOT / POOL_ENTRY),
                        ]
                        code = subprocess.call([
                            sys.executable, "-I", "-B", *command, str(data), str(ca), *map(str, identity),
                            ",".join(coordinator or ()), release_id, *rejected,
                        ], cwd=root)
                    else:
                        code = run_worker(data, ca, identity, coordinator, "", rejected)
                except (OSError, ValueError, ln.rel.ReleaseError, subprocess.SubprocessError) as error:
                    print(f"Pool launcher unavailable ({type(error).__name__})", flush=True)
                    code = 1
                if code == BUSY:
                    print("The OKX worker is already running on this PC.", flush=True)
                    return 0
                if code == ln.HANDOVER:
                    try:
                        candidate = offer(data, ca, identity, coordinator)
                        if candidate and candidate != active and candidate[0] not in rejected:
                            previous, active = active, candidate
                            continue
                    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
                        print(f"Pool launcher update deferred ({type(error).__name__})", flush=True)
                    time.sleep(ln.POOL_POLL)
                elif active:
                    rejected.append(active[0])
                    rejected = rejected[-20:]
                    try:
                        ln.sf.save(rejects, rejected)
                    except OSError as error:
                        print(f"Pool launcher rejection could not be saved ({type(error).__name__})", flush=True)
                    active, previous = previous, None
                    print("Pool launcher failed. Restoring the previous launcher.", flush=True)
                else:
                    return code
    except BlockingIOError:
        print("The OKX worker is already running on this PC.", flush=True)
        return 0


def run_worker(data, ca, identity, coordinator, release_id, rejected, *, legacy=False):
    worker_type = ln.PoolWorker
    if legacy:
        class LegacyWorker(ln.PoolWorker):
            stage_worker = stage_worker
            stage_release = stage_release
            run = run_session

            def connect(self):
                return connect_pinned(self) if self.coordinator else super().connect()

        worker_type = LegacyWorker
    worker = worker_type(data, ca, identity, coordinator)
    worker.launcher_release, worker.ignored_launchers = release_id, rejected
    try:
        return worker.run() or 0
    except BlockingIOError:
        return BUSY


def main(argv, *, legacy=False):
    data, ca, public, private, coordinator, release_id, *rejected = argv
    return run_worker(Path(data), Path(ca), (Path(public), Path(private)),
                      tuple(coordinator.split(",")) if coordinator else None, release_id, rejected, legacy=legacy)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
