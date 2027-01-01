"""Run one release-pinned lease under the local Windows resource policy."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import ipaddress
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

# -I deliberately ignores the current directory and PYTHONPATH. Import only this release.
if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import runlock
from state import atomic_write
from tools.worker_farm import spool as sf

HEARTBEAT = 10
_ATTEMPT = re.compile(r"[0-9a-f]{32}")
WORKER_LOCAL_WORKER_CAP = 10
WORKER_LOCAL_INPUT_LIMIT = 64 * 1024**2
SESSION_IDLE_S = 300   # A Prefect-started runner session ends after this long with no lease to run
SESSION = "prefect.session"   # The coordinator's ticket for the session it asked for (in the inbox)
# Work kind -> adapter module in this release. A module the release does not carry is an unregistered kind.
REGISTRY = {"outcomes": "training", "replay": "replay_work", "entry_search": "entry_work",
            "adaptive_exit_part": "adaptive_work", "walk_forward_fold": "fold_work", "booster_fit": "booster_work",
            "selector_fit": "selector_work", "replay_parity": "parity_work",
            "forest_fit": "forest_work", "optuna_tune": "tune_work",   # Walk-forward fits
            "replay_table_part": "table_work",
            "outcome_rows": "rows_work",
            "fit_history": "fit_work",   # the old years' coin-months
            "timesfm_forecast": "timesfm_work"}


def _absolute(value):
    p = Path(value)
    if not p.is_absolute():
        raise ValueError("Machine paths must be absolute")
    return p


def unc_host(path):
    r"""The server a \\server\share (or \\?\UNC\server\share) path names, else None."""
    text = str(path)
    if text[:8].casefold() == "\\\\?\\unc\\":
        text = "\\\\" + text[8:]
    if not text.startswith("\\\\") or text[2:3] in ("?", "."):
        return None
    return text[2:].split("\\", 1)[0] or None


def this_pc(server):
    """True when a share's server is this PC itself (its name, localhost, a loopback or own address);
    an address that cannot be checked counts as this PC (fail safe)."""
    name, me = server.casefold().rstrip("."), socket.gethostname().casefold()
    if name in ("localhost", me) or name.split(".")[0] == me:
        return True
    try:
        ip = ipaddress.ip_address(name.strip("[]"))
    except ValueError:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return True
    try:
        return str(ip) in {info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None)}
    except OSError:
        return True


def farm_config(path):
    path = _absolute(path)
    if sf._FORBIDDEN.search(path.name):
        raise ValueError("Machine file has a forbidden filename")
    config = sf.read(path)
    if set(config) - {"schema", "role", "hostname", "spool", "local", "games", "prefect", "local_worker_sid",
                      "mirror_source", "mirror_root", "lane", "coordinator", "pool"}:
        raise ValueError("Unknown machine option")
    pool = config.get("pool") is True
    valid_role = sf.worker_name(config.get("role")) if pool else config.get("role") in sf.WORKERS
    if config.get("schema") != sf.SCHEMA or not valid_role:
        raise ValueError("Unknown machine role")
    if config.get("hostname", "").casefold() != socket.gethostname().casefold():
        raise ValueError("This host does not match the enrollment")
    share, local = _absolute(config["spool"]), _absolute(config["local"])
    # A shared spool is never on this PC itself, and a named coordinator ("coordinator") is its server.
    server, lead = unc_host(share), config.get("coordinator")
    if pool and (server or share.drive.startswith("\\\\") or lead or "prefect" in config or "lane" in config
                 or "local_worker_sid" in config):
        raise ValueError("An Engine worker uses only its local HTTPS cache")
    if server and this_pc(server):
        raise ValueError("A worker's shared spool is never on this PC itself")
    if "coordinator" in config and (not isinstance(lead, str) or not server or server.casefold() != lead.casefold()):
        raise ValueError("The shared spool's server must be the enrolled coordinator")
    # The Worker_local as a worker in another coordinator's pool: that coordinator's share, never the isolated lane
    if "lane" in config and (config["lane"] != "remote" or config["role"] != "worker_local" or "local_worker_sid" in config
                             or not server or "coordinator" not in config):
        raise ValueError("Only the Worker_local takes lane remote, on its enrolled coordinator's share "
                         "(\\\\<coordinator>\\share, never this PC's own), not isolated")
    if local.is_relative_to(share) or share.is_relative_to(local) or str(local).startswith("\\\\"):
        raise ValueError("Local work and the shared spool must be separate")
    local = local.resolve()
    if local.is_relative_to(ROOT) or ROOT.is_relative_to(local):
        raise ValueError("Worker data needs its own directory outside the release")
    if "local_worker_sid" in config and (config["role"] != "worker_local" or str(share).startswith("\\\\")):
        raise ValueError("The isolated Worker_local lane must use its local spool")
    if prefect_routed(config) and config["role"] == "worker_local" and config.get("lane") != "remote":
        raise ValueError("Prefect starts the Worker_local's runner only as a remote worker (lane remote), never its own lane")
    if "mirror_source" in config or "mirror_root" in config:
        source, mirror = mirror_paths(config, local)
        if (config["role"] == "worker_local" or str(mirror).startswith("\\\\") or
                mirror.is_relative_to(ROOT) or ROOT.is_relative_to(mirror) or
                mirror.is_relative_to(share) or share.is_relative_to(mirror) or
                source and (source.is_relative_to(mirror) or mirror.is_relative_to(source))):
            raise ValueError("The desktop mirror needs an independent local directory")
    return config, share, local


def mirror_paths(config, local):
    source = _absolute(config["mirror_source"]) if "mirror_source" in config else None
    mirror = _absolute(config.get("mirror_root", local / "mirror")).resolve()
    if any(sf._FORBIDDEN.search(part) for path in (source, mirror) if path for part in path.parts[1:]):
        raise ValueError("The desktop mirror has a forbidden path")
    return source, mirror


def generation_sync_available():
    # Minimal standalone worker packages can omit the mirror publisher and run ordinary leases.
    return importlib.util.find_spec("tools.worker_farm.trigger") is not None


def isolated_local_worker(config):
    sid = config.get("local_worker_sid")
    if not isinstance(sid, str) or not re.fullmatch(r"S-1-5-21-(?:[0-9]+-){3}[0-9]+", sid):
        return False
    system = Path(os.environ["SystemRoot"]) / "System32"
    result = subprocess.run([system / "whoami.exe", "/user", "/fo", "csv", "/nh"],
                            capture_output=True, text=True, check=True, timeout=5)
    expected_user = f"{socket.gethostname()}\\B175Compute".casefold()
    user, actual_sid = next(csv.reader(result.stdout.splitlines()), ("", ""))
    if user.casefold() != expected_user or actual_sid != sid:
        raise ValueError("The Worker_local lane requires its dedicated Windows account")
    # Find the engine root for the isolated worker.
    from tools.paths import bot_beside

    for private in (bot_beside(_absolute(config["spool"])),
                    Path(os.environ["USERPROFILE"]).parent / "User"):
        try:
            with os.scandir(private):
                pass
        except PermissionError:
            continue
        raise ValueError("The Worker_local lane can access a private directory")
    return True


def prefect_routed(config):
    """This worker's leases start only through Prefect (farm.json prefect.enabled): its scheduled native
    runner stays off, and `work --prefect <release>` is the one execution path."""
    return isinstance(config.get("prefect"), dict) and config["prefect"].get("enabled") is True


def session_ticket(share, role, release, generation):
    """True while the coordinator's ticket in this worker's inbox names this Prefect session (role,
    release, generation). The coordinator removes or replaces it when its profile changes (a rollback, Pause), also
    when Prefect answered late, so a run started after that refuses to start or ends at its next pass."""
    try:
        ticket = sf.get(sf.beneath(sf.lane(share, role, "inbox"), SESSION))
    except (OSError, ValueError):
        return False
    return isinstance(ticket, dict) and [ticket.get(k) for k in ("role", "release", "generation")] == [role, release,
                                                                                                      generation]


def remote_local_worker(config):
    """The Worker_local enrolled as a remote worker (farm.json lane "remote", checked by farm_config)."""
    return config.get("role") == "worker_local" and config.get("lane") == "remote"


def worker_policy(worker, local, games, isolated, remote=False, pool=False):
    from tools.worker_farm.resources import pool_worker, snapshot

    if pool:
        control = sf.get(local / "pool.json") or {}
        policy = pool_worker(local, control.get("power"))
        mode = control.get("mode")
        if mode in ("paused", "draining"):
            policy.update(mode=mode, new_work="pause")
    else:
        policy = snapshot(worker, local, games, **({"server": False} if remote else {}))
    policy["workspace_free_gb"] = next((disk["free_gb"] for disk in policy.get("disks", ())
                                      if disk["path"] == Path(local).anchor), None)
    if isolated and policy["new_work"] == "allow" and policy["status"] == "ok":
        policy.update(eligible=True, cap_pct=WORKER_LOCAL_WORKER_CAP, enforced_cap_pct=None,
                      mode="local-worker", reason="Isolated CPU worker on the primary server")
    return policy


def warning_keys(policy, running):
    """What the dashboard's warnings read from a desk heartbeat: the PC's CPU use (no bot runs on a desk,
    so it is Training's share while a job runs) and, when nothing runs, one short reason."""
    mode = policy.get("mode")
    why = (None if running else "paused" if mode == "paused" else "game mode" if mode == "gaming" else
           "out of memory" if mode == "pressure" else
           f"not eligible: {policy.get('reason') or 'no reason given'}" if not policy.get("eligible") else "no work")
    return {"cpu_share_pct": policy.get("cpu_percent"), "idle_reason": why}


def small_outcome(payload, outputs, sizes):
    return (len(payload["units"]) == len(outputs) == 1 and len(payload["units"][0]["keys"]) == 1
            and len(sizes) <= 256 and sum(sizes) <= WORKER_LOCAL_INPUT_LIMIT)


def check_isolated_lease(share, lease):
    request = lease["request"]
    kind, payload = request["kind"], request["payload"]
    stamp = sf.version(request["inputs"])
    inputs = sf.read(sf.beneath(share / "snapshots", f"{stamp}.json"))
    if sf.digest(inputs) != stamp:
        raise ValueError("The input manifest does not match the Worker_local lease")
    if kind == "probe" and set(inputs) == {"probe.bin"} and inputs["probe.bin"]["size"] <= 65536:
        return
    if kind == "outcomes" and small_outcome(payload, request["outputs"], [item["size"] for item in inputs.values()]):
        return
    raise ValueError("The Worker_local lane only takes small, allowlisted work")


def request_for(share, worker, attempt, release):
    if not isinstance(attempt, str) or not _ATTEMPT.fullmatch(attempt):
        raise ValueError("Invalid attempt")
    lease = sf.read(sf.beneath(sf.lane(share, worker, "inbox"), f"{attempt}.json"))
    request = lease["request"]
    if (lease["worker"] != worker or lease["attempt"] != attempt or lease["job"] != sf.digest(request)
            or request["schema"] != sf.SCHEMA or request["release"] != release
            or request["config_digest"] != sf.digest(request["payload"])
            or request["outputs"] != sf.names(request["outputs"])):
        raise ValueError("Request does not match the pinned lane")
    if time.time() >= lease["deadline"]:
        raise TimeoutError("Execution deadline passed")
    return lease


def run_payload(request, inputs, files, proceed=None):
    """Only registered Training units and the fixed synthetic smoke unit are executable."""
    kind, payload = request["kind"], request["payload"]
    if kind == "probe":
        if payload != {"fixture": "probe.bin"} or request["outputs"] != ["probe.bin"]:
            raise ValueError("Unknown smoke probe")
        (files / "probe.bin").write_bytes((inputs / "probe.bin").read_bytes())
        return {"fixture": True}
    # entry_search and the kinds run on POOL_LEAD and Worker_peer only: check_isolated_lease keeps refusing them on the Worker_local lane
    module = REGISTRY.get(kind)
    if module is None:
        raise ValueError("Unregistered work kind")
    name = f"tools.worker_farm.{module}"
    try:
        adapter = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise ValueError("Unregistered work kind") from None
    return adapter.execute(kind, payload, inputs, files, proceed=proceed)


@contextmanager
def staged_result(out):
    # Publish with the outbox ACL. Python's private temporary-directory ACL would move with the result.
    stage = sf.beneath(out.parent, f"write-{uuid.uuid4().hex}")
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.exists() and stage.resolve().parent == out.parent.resolve() and not stage.is_symlink():
            shutil.rmtree(stage)


def deliver(share, lease, files, detail, *, source_root, compute_s=None):
    request = lease["request"]
    out = sf.output_path(share, lease)
    if out.exists():
        return
    with staged_result(out) as stage:
        inventory = {name: sf.file_record(sf.beneath(files, name), source_root=source_root)
                     for name in request["outputs"]}
        # The stable desktop launcher uploads the published files by their plain path, so a
        # path past MAX_PATH gets a short alias that the pool listener maps back; \\?\ here would strand the upload.
        staged_files = Path(os.path.abspath(stage / "files"))
        member = {}
        for name in inventory:
            path = staged_files / name
            member[name] = (name if sf.windows_path_units(path) <= sf.RESULT_PATH_MAX
                            and sf.windows_path_units(path.parent) < 248 else sf.result_alias(name))
        aliases = {short: name for name, short in member.items() if short != name}
        if aliases and lease.get("result_aliases") != 1:
            raise ValueError("B390 result path passes Windows MAX_PATH and the listener maps no short names")
        for name, info in inventory.items():
            sf.copy_file(sf.beneath(files, name), sf.beneath(stage / "files", member[name]), info,
                         mtime=False, source_root=source_root)
        if time.time() >= lease["deadline"]:
            raise TimeoutError("Result missed its deadline")
        sf.save(stage / sf.RECEIPT, {"state": "done", "job": lease["job"], "worker": lease["worker"],
                                    "attempt": lease["attempt"], "inputs": request["inputs"],
                                    "release": request["release"],
                                    "files": {member[name]: info for name, info in inventory.items()},
                                    **({"aliases": aliases} if aliases else {}), "detail": detail,
                                    "origin": "worker", "compute_s": compute_s})
        sf.publish_directory(stage, out)


def deadline(item, lease):
    """The lease's deadline as the controller last renewed it in the inbox copy (the original when unreadable)."""
    try:
        current = sf.get(item) or {}
        if sf.identical(lease, current) and isinstance(current.get("deadline"), (int, float)):
            return current["deadline"]
    except (OSError, ValueError, TypeError):
        pass
    return lease["deadline"]


def execute(share, local, lease, *, mirror=None):
    request = lease["request"]
    def proceed():
        inbox = sf.lane(share, lease["worker"], "inbox")
        drain = local / f"{lease['attempt']}.drain"
        item = inbox / f"{lease['attempt']}.json"
        why = ("paused" if (local / "paused").is_file()
               else f"drained: {_drain_reason(drain)}" if drain.is_file()
               else "lease withdrawn" if not item.is_file()
               else "deadline passed" if time.time() >= deadline(item, lease) else None)
        if why:
            raise RuntimeError(f"Worker lease stopped at a checkpoint ({why})")

    proceed()
    data = sf.materialize(share, local, request["inputs"], **({"mirror": mirror} if mirror is not None else {}))
    with tempfile.TemporaryDirectory(prefix="compute-", dir=local) as tmp:
        files = Path(tmp)
        started = time.monotonic()
        detail = run_payload(request, data, files, proceed)
        compute_s = time.monotonic() - started
        proceed()
        renewed = deadline(sf.lane(share, lease["worker"], "inbox") / f"{lease['attempt']}.json", lease)
        deliver(share, {**lease, "deadline": renewed}, files, detail, source_root=local, compute_s=compute_s)


def _drain_reason(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:120].strip() or "reason not recorded"
    except OSError:
        return "reason not recorded"


def fail(share, lease, error=None):
    dest = sf.output_path(share, lease)
    if not dest.exists():
        with staged_result(dest) as partial:
            fields = {k: lease[k] for k in ("job", "attempt", "worker")}
            if error is not None:   # The message too, so the Worker_local's logs say why, not only the type
                fields["failure"] = {**sf.failure_info(error), "message": sf.short_message(error)}
            sf.save(partial / sf.RECEIPT, {**fields, "state": "failed", "origin": "worker"})
            os.rename(partial, dest)


@contextmanager
def report_failure(share, lease):
    try:
        yield
    except Exception as error:
        try:
            fail(share, lease, error)
        except (OSError, ValueError):
            pass   # The original failure still reaches the runner's error path.
        raise


def bulk_loop(share, local, mirror, role, shutdown):
    """Sync's bulk path (robocopy from the read-only POOL_LEAD share) beside the leases, never blocking them."""
    from tools.worker_farm import trigger

    while not shutdown.is_set() and not (local / "stop").is_file():
        try:
            taken = trigger.bulk_fill(share, local, mirror, role, shutdown=shutdown)
            if taken:
                print(f"bulk sync handed {taken} verified files to Sync", flush=True)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as error:
            taken = None
            print(f"bulk sync deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)
        shutdown.wait(60 if taken else trigger.BULK_EVERY)


XGB_THREADS = 3   # boosters.THREADS, the nthread every XGBoost fit (POOL_LEAD and desktops) uses


def xgboost_fit(request):
    payload = (request or {}).get("payload") or {}
    return ((payload.get("kind"), payload.get("challenger")) == ("booster_fit", "xgb")
            or (payload.get("kind"), payload.get("model_kind")) == ("walk_forward_fold", "xgb"))


def pinned_environment(local, request=None):
    allowed = {"SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PATH", "COMSPEC", "PATHEXT", "USERPROFILE",
               "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "NUMBER_OF_PROCESSORS"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(TEMP=str(local), TMP=str(local), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", NUMBA_CACHE_DIR=str(local / "numba_cache"),
               CUDA_VISIBLE_DEVICES="-1")
    if xgboost_fit(request):
        # XGBoost caps nthread at OpenMP's limit and splits its row sample by thread, so a 1-thread fit differs
        # from POOL_LEAD's 3-thread fit. Only this lease gets the recipe's 3 (OpenMP reads it when xgboost loads).
        # On a machine with fewer than 3 logical CPUs, XGBoost can still fit with fewer threads.
        env["OMP_NUM_THREADS"] = str(XGB_THREADS)
    return env


ASIDE_AFTER = 600   # Seconds a finished result's lease must stay unlisted, launcher connected, before set-aside
_gone = {}   # Attempt -> monotonic time its lease was first seen unlisted


def set_aside_dead(share, local, worker, *, clock=time.monotonic):
    """The desktop launcher (its worker folder's own copy, never updated by a release) uploads finished results in
    name order and stops a pass at the first error, so one result whose lease died blocks every newer one. Move such a
    result, intact, to lanes/<worker>/aside (never deleted) once its lease has stayed out of the coordinator's list
    for ASIDE_AFTER while the launcher was connected (no paused marker, pool.json fresh). The launcher rewrites the
    inbox from each /lane read and pool.json on each, so one bad read or an offline POOL_LEAD never counts as gone."""
    now = clock()
    try:
        connected = not (local / "paused").exists() and time.time() - (local / "pool.json").stat().st_mtime < 30
    except OSError:
        connected = False
    if not connected:
        _gone.clear()
        return
    try:
        _set_aside(sf.lane(share, worker, "inbox"), sf.lane(share, worker, "outbox"), now)
    except (OSError, ValueError) as error:   # never stops the runner or its helper thread
        print(f"set-aside deferred ({type(error).__name__})", flush=True)


def _restore_result(outbox, attempt):
    # A launcher can refresh pool.json before it finishes putting a listed lease back in the inbox.
    saved = sf.beneath(outbox.parent, f"aside/{attempt}.done")
    if saved.is_dir():
        target = sf.beneath(outbox, saved.name)
        if not target.exists():
            saved.rename(target)


def _set_aside(inbox, outbox, now):
    seen = set()
    for item in inbox.glob("*.json"):
        if sf._POOL_LEASE.fullmatch(item.name):
            try:
                _restore_result(outbox, item.stem)
            except OSError:
                continue  # Held file. The next scan retries.
    for folder in sorted(outbox.glob("*.done")):
        attempt = folder.name.removesuffix(".done")
        if (not sf._POOL_LEASE.fullmatch(attempt + ".json") or folder.with_suffix(".uploaded").exists()
                or (inbox / f"{attempt}.json").exists()):
            continue
        seen.add(attempt)
        if now - _gone.setdefault(attempt, now) < ASIDE_AFTER:
            continue
        aside = sf.beneath(outbox.parent, "aside")   # no longer than "outbox": a kept path stays within MAX_PATH
        target = aside / folder.name
        if target.exists():
            target = aside / f"{attempt}-{uuid.uuid4().hex[:8]}.done"
        try:
            aside.mkdir(exist_ok=True)
            folder.rename(target)
        except OSError as error:   # e.g. a scanner holds one of its files open; the next pass tries again
            print(f"set-aside of {attempt} deferred ({type(error).__name__})", flush=True)
            continue
        del _gone[attempt]
        print(f"result {attempt} set aside: its lease has been gone for {ASIDE_AFTER} s", flush=True)
    for attempt in set(_gone) - seen:
        del _gone[attempt]


def prepare(share, local, inbox, outbox, worker, release, *, mirror=None):
    """Fetch and verify the exact inputs the Worker_local asks for, then prove it, before any compute lease for them."""
    for item in sorted(inbox.glob("*.prepare")):
        stamp = item.stem
        proof = sf.beneath(outbox, f"ready-{stamp}.json")
        try:
            if (sf.get(proof) or {}).get("release") == release:
                continue
            event = (sf.get(item) or {}).get("event")   # An approved data event, when the sync asked
            sf.materialize(share, local, stamp, mirror=mirror)
            sf.save(proof, {"schema": sf.SCHEMA, "inputs": stamp, "release": release, "worker": worker,
                            "at": time.time(), **({"event": event} if isinstance(event, str) else {})})
        except (OSError, ValueError, TypeError, KeyError):
            continue


RAM_PER_JOB_GB = 1.0   # Memory budget per worker job.


def room(beat):
    """Jobs a desktop runs side by side within its own CPU cap and free RAM (at least 1); the controller issues
    that many leases to it. only RAM above resources.RAM_RESERVE_GB counts, because a desk under that floor
    drains its running jobs. the
    desk floor is DESK_RESERVE_GB (2 GB) and a job counts 1 GB, so a desk runs up to one job per core in its cap."""
    from tools.worker_farm.resources import DESK_RESERVE_GB

    cpus = int((beat.get("logical_cpus") or 1) * (beat.get("cap_pct") or 0) / 100)
    # The RAM the desk's own running leases hold is theirs, not lost room (the controller subtracts them as running)
    running = beat.get("running_leases") if type(beat.get("running_leases")) is int else 0
    reserve = beat["reserve_gb"] if type(beat.get("reserve_gb")) in (int, float) else DESK_RESERVE_GB   # A Worker_local's 4
    spare = (beat.get("free_ram_gb") or 0) - reserve + running * RAM_PER_JOB_GB
    return max(1, min(cpus, int(spare // RAM_PER_JOB_GB)))


def _publish_availability(path, local, status, running, slots=None, *, draining=False):
    status = {**status, "at": time.time(), "running_leases": running, "draining": draining}
    if slots is not None:
        status["slots"] = slots
    if (local / "paused").is_file():
        status["eligible"] = False
        if not running:
            status["mode"] = "paused"   # The launcher treats this mode as confirmation that children have drained.
    sf.save(path, {**status, **warning_keys(status, running)})


def work_once(path, config, share, local, manifest, *, isolated=False, shutdown=None):
    worker, remote = config["role"], remote_local_worker(config)
    options = {"pool": True} if config.get("pool") else {}
    source, mirror = mirror_paths(config, local) if worker != "worker_local" and generation_sync_available() else (None, None)
    outbox = sf.lane(share, worker, "outbox")
    inbox = sf.lane(share, worker, "inbox")
    availability = sf.beneath(outbox, "worker.json")
    with sf.locked(local / "worker.lock", attempts=1):
        for stale in local.glob("*.drain"):   # No job runs here yet; a marker left by an ended runner kept updates waiting
            stale.unlink(missing_ok=True)
        policy = worker_policy(worker, local, config.get("games", ()), isolated, remote, **options)
        status = {"schema": sf.SCHEMA, "release": manifest["release_id"], "worker": worker,
                  "hostname": socket.gethostname(), "at": time.time(), **policy}
        if (local / "paused").is_file():
            status.update(cap_pct=0, eligible=False, mode="paused")
        _publish_availability(availability, local, status, 0)
        if config.get("pool"):   # A pool lane's dead results only; a local lane's late result can still be accepted
            set_aside_dead(share, local, worker)
        if not status["eligible"]:
            return False
        slots = 1 if isolated or (worker == "worker_local" and not remote) else room(status)   # Leases side by side
        if slots == 1 and mirror is None:
            prepare(share, local, inbox, outbox, worker, manifest["release_id"])
            return _supervise(path, config, share, local, manifest, status, inbox, availability, 1, isolated)
        stop, fetching, helpers = threading.Event(), [], []

        def poll(action, busy):
            while not stop.is_set():
                busy.set()
                try:
                    action()
                finally:
                    busy.clear()
                stop.wait(HEARTBEAT)

        def sync_mirror():
            from tools.worker_farm import trigger

            for root in dict.fromkeys((local, mirror)):
                try:
                    sf.sweep_read_aliases(root)
                except (OSError, ValueError):
                    pass   # Cleanup must not hold up the next input sync.
            try:
                trigger.sync_generations(share, local, worker, manifest["release_id"], source=source, mirror=mirror)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                print(f"input generation sync deferred ({type(error).__name__}): {sf.short_message(error)}", flush=True)

        # A long mirror pull must never block the ordinary per-lease proofs or lease heartbeats.
        actions = [lambda: prepare(share, local, inbox, outbox, worker, manifest["release_id"], mirror=mirror)]
        if mirror is not None:
            actions.append(sync_mirror)
        for action in actions:
            busy = threading.Event()
            busy.set()
            fetching.append(busy)
            helper = threading.Thread(target=poll, args=(action, busy), daemon=True)
            helpers.append(helper)
            helper.start()
        try:
            return _supervise(path, config, share, local, manifest, status, inbox, availability, slots, isolated,
                              fetching=(lambda: any(busy.is_set() for busy in fetching)) if mirror is not None else None,
                              shutdown=shutdown)
        finally:
            stop.set()
            for helper in helpers:
                helper.join()


def _supervise(path, config, share, local, manifest, status, inbox, availability, slots, isolated, *, fetching=None,
               shutdown=None):
    """Run up to `slots` leases side by side, each in its own capped child with its share of the cap (the sum stays
    within the desk's cap), its heartbeat, drain and failure report; new leases start as slots free up. True when at
    least one lease ran."""
    import contextlib
    from tools.worker_farm import resources

    worker = config["role"]
    options = {"pool": True} if config.get("pool") else {}
    active, ran, done = {}, False, set()   # done: leases this pass already ran; never started twice
    with contextlib.ExitStack() as everything:
        while True:
            current = worker_policy(worker, local, config.get("games", ()), isolated, remote_local_worker(config), **options)
            capacity = min(slots, room({**current, "running_leases": len(active)}))
            closing = (shutdown is not None and shutdown.is_set()) or (local / "stop").is_file()
            heavy_running = sum(job["heavy"] for job in active.values())
            for item in sorted(inbox.glob("*.json")):
                if (closing or len(active) >= capacity or not current["eligible"] or current.get("new_work") == "pause"
                        or (local / "paused").is_file()
                        or (slots == 1 and ran)):   # one slot: one lease per pass, as before (proofs in between)
                    break
                if item.stem in active or item.stem in done:
                    continue
                try:
                    lease = request_for(share, worker, item.stem, manifest["release_id"])
                    if isolated:
                        check_isolated_lease(share, lease)
                    if config.get("pool"):
                        _restore_result(sf.lane(share, worker, "outbox"), item.stem)
                    if sf.output_path(share, lease).exists():
                        continue
                except (OSError, ValueError, TypeError, KeyError, TimeoutError):
                    continue
                heavy = config.get("pool", False) and sf.heavy_request(lease["request"])
                if heavy and heavy_running >= sf.HEAVY_SLOTS:
                    continue
                share_cap = max(1, current["cap_pct"] // (len(active) + 1))
                # Already offered work can start while a child drains. That child still shares the desk's cap.
                for job in active.values():
                    if job["cap"] > share_cap:
                        job["child"].set_cap(share_cap)
                        job["cap"] = share_cap
                command = [sys.executable, "-I", "-B", str(ROOT / "tools" / "worker_farm" / "runner.py"),
                           "execute", "--farm", str(path), "--attempt", lease["attempt"]]
                stack = everything.enter_context(contextlib.ExitStack())
                stack.enter_context(report_failure(share, lease))
                child = stack.enter_context(resources.spawn(command, share_cap, cwd=ROOT,
                                                            env=pinned_environment(local, lease["request"])))
                active[item.stem] = {"lease": lease, "item": item, "child": child, "stack": stack, "sequence": 0,
                                     "cap": share_cap, "heavy": heavy, "drain": local / f"{lease['attempt']}.drain"}
                heavy_running += heavy
                ran = True
            if not active:
                if not closing and fetching is not None and fetching():
                    _publish_availability(availability, local, {**status, **current}, 0, slots)
                    time.sleep(1)
                    continue
                return ran
            for job in active.values():   # heartbeats before the wait, as one lease always had
                if job["child"].poll() is None and not job["drain"].is_file():
                    beat = {k: job["lease"][k] for k in ("job", "attempt", "worker")}
                    sf.save(sf.heartbeat_path(share, job["lease"]), {**beat, "sequence": job["sequence"], "origin": "worker"})
            next(iter(active.values()))["child"].wait_for(HEARTBEAT)   # one tick; the others are looked at after it
            if config.get("pool"):
                set_aside_dead(share, local, worker)
            current = worker_policy(worker, local, config.get("games", ()), isolated, remote_local_worker(config), **options)
            for name, job in list(active.items()):
                child, lease = job["child"], job["lease"]
                if child.poll() is not None:
                    if child.poll() != 0:
                        fail(share, lease)
                    job["stack"].close()
                    job["drain"].unlink(missing_ok=True)
                    del active[name]
                    done.add(name)
                    continue
                job["sequence"] += 1
                next_cap = 0 if not current["eligible"] else job["cap"]   # increase shares after all exits are known
                if (next_cap == 0 or (local / "paused").is_file() or not job["item"].is_file()
                        or time.time() >= deadline(job["item"], lease) or job["drain"].is_file()):
                    # The job ends at its next checkpoint at the desk's own cap, so an update or a retired lease
                    # waits minutes, not days at the 1% floor; only the desk's policy (games, pressure) gives 0
                    if not job["drain"].is_file():   # The first reason stays, the child reports it
                        atomic_write(job["drain"], str(current.get("reason") or "desk policy") if next_cap == 0 else
                                     "paused" if (local / "paused").is_file() else
                                     "lease withdrawn" if not job["item"].is_file() else "deadline passed")
                if job["cap"] != next_cap:
                    child.set_cap(next_cap)
                    job["cap"] = next_cap
            # The children do the compute while this loop publishes the heartbeats and the availability.
            if active and current["eligible"]:
                # A draining child can still use its last cap until its checkpoint.
                fixed = sum(max(1, j["cap"]) for j in active.values() if j["drain"].is_file())
                live = [j for j in active.values() if not j["drain"].is_file()]
                if live:
                    share_cap = max(1, (current["cap_pct"] - fixed) // len(live))
                    for job in live:
                        if job["cap"] != share_cap:
                            job["child"].set_cap(share_cap)
                            job["cap"] = share_cap
            _publish_availability(availability, local, {**status, **current}, len(active), slots,
                                  draining=any(job["drain"].is_file() for job in active.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("work", "execute", "probe", "pause", "resume"))
    parser.add_argument("--farm", required=True, type=Path)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--attempt")
    parser.add_argument("--prefect", metavar="RELEASE", help="started by a Prefect flow for this release; "
                        "works until idle for SESSION_IDLE_S")
    parser.add_argument("--generation", help="with --prefect, the coordinator's session ticket; the "
                        "session runs only while that ticket is its current one")
    args = parser.parse_args(argv)
    try:
        from tools.worker_farm.release import verify

        config, share, local = farm_config(args.farm)
        manifest = verify(ROOT, check_environment=True)
        remote = remote_local_worker(config)   # Never the isolated lane, nor its small-work allowlist
        isolated = (config["role"] == "worker_local" and not remote and args.action in {"work", "execute"}
                    and isolated_local_worker(config))
        local.mkdir(parents=True, exist_ok=True)
        if args.action == "execute":
            lease = request_for(share, config["role"], args.attempt, manifest["release_id"])
            with report_failure(share, lease):
                if config["role"] == "worker_local" and not remote:
                    if not isolated:
                        raise ValueError("Worker_local worker execution requires isolated enrollment")
                    check_isolated_lease(share, lease)
                os.environ["NUMBA_CACHE_DIR"] = str(sf.beneath(local, "numba_cache"))
                mirror = mirror_paths(config, local)[1] if config["role"] != "worker_local" and generation_sync_available() else None
                execute(share, local, lease, mirror=mirror)
        elif args.action == "probe":
            from tools.worker_farm.resources import snapshot

            print(sf.canonical(snapshot(config["role"], local, config.get("games", ()),
                                        **({"server": False} if remote else {}))))
        elif args.action == "pause":
            (local / "paused").touch()
        elif args.action == "resume":
            (local / "paused").unlink(missing_ok=True)
        else:
            asked = lambda: (args.prefect is None or args.generation is None   # noqa: E731  an owner's own trigger
                             or session_ticket(share, config["role"], args.prefect, args.generation))
            if args.prefect is not None and (not prefect_routed(config) or args.prefect != manifest["release_id"]
                                             or not asked()):
                print("work refused: a Prefect session needs prefect.enabled in farm.json, this runner's own "
                      "verified release and, when the coordinator asked for it, its current ticket", file=sys.stderr)
                return 4
            if args.prefect is None and prefect_routed(config):
                print("work refused: this worker's leases start through Prefect (farm.json prefect.enabled); its "
                      "scheduled runner stays off", file=sys.stderr)
                return 4
            try:   # One runner per worker folder; an orphaned or old pinned one keeps a second from starting
                held = sf.locked(local / "runner.lock", attempts=1)
                held.__enter__()
            except BlockingIOError:
                print("work refused: another runner already works from this folder", file=sys.stderr)
                return 3
            try:
                shutdown = threading.Event()
                with runlock.stop_signals(shutdown):
                    if config.get("pool") and config["role"] != "worker_local" and generation_sync_available():
                        threading.Thread(target=bulk_loop, args=(share, local, mirror_paths(config, local)[1],
                                                                 config["role"], shutdown), daemon=True).start()
                    last = time.monotonic()   # A Prefect session ends once idle for SESSION_IDLE_S
                    while not shutdown.is_set() and not (local / "stop").is_file():
                        if not asked():   # The coordinator withdrew or replaced this session's ticket
                            print("Prefect session ended: the coordinator no longer asks for it", flush=True)
                            break
                        ran = work_once(args.farm, config, share, local, manifest, isolated=isolated, shutdown=shutdown)
                        if args.once:
                            break
                        if ran:
                            last = time.monotonic()
                            continue
                        if args.prefect is not None and time.monotonic() - last >= SESSION_IDLE_S:
                            break
                        shutdown.wait(2)
                (local / "stop").unlink(missing_ok=True)
            finally:
                held.__exit__(None, None, None)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Worker action {args.action} unavailable ({type(exc).__name__})", file=sys.stderr)
        _log_failure(args, exc)
        return 1
    return 0


def _log_failure(args, exc):
    """The runner's console is hidden on a desktop, so its last failures go to <work>\\runner-errors.log."""
    import traceback

    try:
        log = farm_config(args.farm)[2] / "runner-errors.log"
    except (OSError, ValueError, KeyError, TypeError):
        log = Path(args.farm).parent / "work" / "runner-errors.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        if log.is_file() and log.stat().st_size > 1024**2:
            log.unlink()   # bounded: the newest failures matter
        with log.open("a", encoding="utf-8") as file:
            file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.action} failed: {type(exc).__name__} "
                       f"file={getattr(exc, 'filename', None)} winerror={getattr(exc, 'winerror', None)}\n"
                       f"{''.join(traceback.format_exception(exc))}\n")
    except OSError:
        pass   # logging never replaces the exit code


if __name__ == "__main__":
    raise SystemExit(main())
