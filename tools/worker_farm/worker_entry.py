"""The stable worker entry. The desk's scheduled task starts this file, never a release's own launcher, so a new
launcher reaches the desk by itself.

It runs the launcher of the active release (current.json in the install root) once that launcher passes its own check
(--check). The launcher ends with HANDOVER after it activated a release that carries a different launcher; this entry
then starts the new one. When the new launcher fails its check, or dies within SETTLE_S, the entry starts the last
launcher that ran well, with --reject-active: that launcher restores the previous release and rejects the new one.

Standard library only and never replaced by a release update. Copy it once, from a verified release, to
an administrator-controlled folder and point the scheduled task at it with the launcher's own arguments:
  python -I -B <protected entry>\\worker_entry.py --farm <worker>\\farm.json --install-root <install root>
         --release-auth <auth share> --release-writer <SID> [...]"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HANDOVER, BUSY = 75, 2   # launcher exit codes: a new launcher is active / another launcher already runs
SETTLE_S = 120           # a launcher that runs this long (or hands over) counts as good
CYCLE_S = 30
RELEASE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{1,127}")   # release.SAFE_RELEASE_ID_RE
STATE = "worker_entry.json"


def lock(path):
    """An OS file lock held for the entry's life, or None when another entry holds it."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except OSError:
        os.close(fd)
        return None


def load(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save(path, value):
    fd, draft = tempfile.mkstemp(prefix=".worker-entry-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(json.dumps(value, sort_keys=True))
            file.flush()
            os.fsync(file.fileno())
        os.replace(draft, path)
        if os.name != "nt":
            parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(parent)
            finally:
                os.close(parent)
    finally:
        Path(draft).unlink(missing_ok=True)


def release_id(store, rid):
    if not isinstance(rid, str) or not RELEASE.fullmatch(rid) or ".." in rid:
        return None
    try:
        store = Path(store).resolve()
        launcher = launcher_of(store, rid)
        if launcher.resolve() == launcher:
            return rid
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def launcher_of(store, rid):
    return Path(store) / "releases" / rid / "tools" / "worker_farm" / "launcher.py"


def command(python, store, rid, argv, *extra):
    return [python, "-I", "-B", str(launcher_of(store, rid)), *argv, "--handover", *extra]


def choose(current, good, previous, bad, check):
    """(release whose launcher runs, extra launcher arguments), or (None, ()) when no launcher can run."""
    if current and current != bad and check(current):
        return current, ()
    for fallback in dict.fromkeys((good, previous)):
        if fallback and fallback != current and fallback != bad and check(fallback):
            return fallback, ("--reject-active",) if current else ()
    return None, ()


def serve(store, argv, *, python=sys.executable, call=subprocess.call, clock=time.time, sleep=time.sleep, turns=None):
    store = Path(store)
    path = store / STATE

    def check(rid):
        launcher = launcher_of(store, rid)
        try:
            return launcher.is_file() and call(command(python, store, rid, argv, "--check"),
                                               cwd=str(launcher.parents[2])) == 0
        except OSError:
            return False

    while turns is None or turns > 0:
        turns = None if turns is None else turns - 1
        state, pointer = load(path), load(store / "current.json")
        current = release_id(store, pointer.get("release_id"))
        good = release_id(store, state.get("good"))
        previous = release_id(store, pointer.get("previous_release_id"))
        rid, extra = choose(current, good, previous, state.get("bad"), check)
        if rid is None:
            sleep(CYCLE_S)
            continue
        started = clock()
        code = call(command(python, store, rid, argv, *extra), cwd=str(launcher_of(store, rid).parents[2]))
        if code == HANDOVER or clock() - started >= SETTLE_S:
            state["good"] = rid
        elif code != BUSY and rid == current and rid != good:
            state["bad"] = rid   # a new launcher that dies at once is treated as a failed check
        save(path, state)
        if code != HANDOVER:
            sleep(CYCLE_S)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", required=True, type=Path)
    args, _ = parser.parse_known_args(argv)
    if os.name == "nt":
        from ctypes import windll

        if windll.shell32.IsUserAnAdmin():
            print("warning: the worker is running as administrator and can modify its own entry file",
                  file=sys.stderr)
    handle = lock(args.install_root / "worker_entry.lock")
    if handle is None:
        print("worker entry already runs on this computer", file=sys.stderr)
        return BUSY
    serve(args.install_root, argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
