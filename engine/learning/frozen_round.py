"""A Training job runs from its own frozen copy of the code, so copying new code into the bot folder never
changes a job that already runs.

At launch (auto_train.start_job) the bot folder's top-level .py files and tools/ are copied to
C:/example/round-code/<id>/ (beside the bot folder, so no folder walk inside the bot folder meets it), with
the few data files the code itself reads (COPY_FILES). Every other top-level folder (data, logs, state, models, the
two .venvs, ...) is a directory junction to the real one, so a tool that finds its folder from its own path still
reads and writes the real data. No other file is linked or copied: never one with settings, key, secret, token or api
in its name (B317); settings are read from the bot folder (settings_file). The job runs
<copy>/auto_train.py --root <bot folder> in the bot folder; its steps and the scheduler's child scripts run the copy's
scripts (code_args, code_root). The job holds <copy>/in_use.lock. make() removes unused copies except the one
named by an unfinished round's checkpoint. Removal unlinks the junctions first, so it can never delete
what they point to.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List
from uuid import uuid4

from engine.learning import compass_compute
from state import atomic_write
from tools.paths import CODE_DIRS, REPLAY_PREFILTER_DLL, REPLAY_PREFILTER_DLL_SHA256, REPLAY_PREFILTER_DLL_SIZE, folder

ENV = "OKX_FROZEN_ROUND"   # set for the job's process: the copy it runs from
FROM_ENV = "OKX_FROZEN_FROM"   # and the bot folder it was made from (its settings live there)
ROUND_ID_ENV = "OKX_TRAIN_ROUND_ID"
COMPASS_DLL = Path("engine/learning/compass_compute.dll")
COPY_FILES = ("announcements.csv", "requirements.txt", "requirements-agent.txt")   # read by code beside it, or hashed
PROTECTED = re.compile(r"settings|key|secret|token|api", re.I)
SKIP = ("__pycache__", ".git", ".pytest_cache")
LOCK = "in_use.lock"
GRACE_S = 300   # a copy younger than this may still be waiting for its job to take the lock
COPY_NAME = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{8}")
VALUES = "round-values.json"   # in a full round's copy: the strategy and risk values it started with, never a key
RETAIN = "retained.json"   # copies kept for a rollback window, written by tools/compass_supersede.py


class TrainingPaused(BaseException):
    """Stop at a recoverable boundary. Ordinary download and worker error handlers must let this propagate."""
    ENV = "OKX_TRAIN_PAUSE_FILE"

    @classmethod
    def requested(cls) -> bool:
        path = os.environ.get(cls.ENV)
        return bool(path and Path(path).is_file())

    @classmethod
    def check(cls) -> None:
        if cls.requested():
            raise cls()


def home(root: Path) -> Path:
    return folder("round_code", root)


def _link_dir(target: Path, link: Path) -> None:
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


def _is_link(p: Path) -> bool:
    return p.is_symlink() or getattr(os.path, "isjunction", lambda _p: False)(p)


def remove(copy: Path) -> None:
    """Junctions and links first (only the link goes), then the copied code."""
    copy = Path(copy)
    if not copy.is_dir() or _is_link(copy):
        return
    for entry in copy.iterdir():
        if _is_link(entry):
            (os.rmdir if os.name == "nt" and entry.is_dir() else os.unlink)(entry)
    for entry in copy.iterdir():
        if _is_link(entry):   # still there: never walk into it
            raise OSError(f"could not unlink {entry}")
    shutil.rmtree(copy)


def _checkpoint(root: Path) -> dict:
    """The committed round checkpoint; {} only when there is none. Unreadable raises."""
    from engine.learning import training_store   # It imports this module back for legacy_frozen.

    # Only the pins: a summary's display budget can push them out, and unrelated resume blobs are never decoded.
    return training_store.read_fields(Path(root) / "state" / "auto_train.json",
                                      (("resume", "frozen_copy"), ("round_pin",), ("state",)))[0]


def checkpoint_copy(root: Path, status=None) -> Path | None:
    """Find the frozen code named by the round's saved checkpoint, only within the managed copies."""
    if status is None:
        try:
            status = _checkpoint(root)
        except (OSError, ValueError, sqlite3.Error):
            return None
    resume = status.get("resume") if isinstance(status, dict) else None
    name = resume.get("frozen_copy") if isinstance(resume, dict) else None
    if not isinstance(name, str) or not COPY_NAME.fullmatch(name):
        return None
    copy = home(root) / name
    return copy if copy.is_dir() and not _is_link(copy) else None


def retained_copies(root: Path) -> set:
    """The copies an explicit retention record keeps, whatever the checkpoint says. Raises when uncertain."""
    managed = home(root)
    try:
        raw = (managed / RETAIN).read_bytes()
    except FileNotFoundError:
        return set()
    record = json.loads(raw)
    copies = record.get("copies") if isinstance(record, dict) else None
    if (not isinstance(copies, dict) or record.get("format") != 1 or not isinstance(record.get("home"), str)
            or Path(record["home"]) != managed.resolve()
            or not all(COPY_NAME.fullmatch(name) for name in copies)):
        raise ValueError("uncertain frozen copy retention record")
    return {managed / name for name in copies}


def clean(root: Path, now: float | None = None) -> List[str]:
    """Removes copies whose job has ended (its lock is free) and that are older than GRACE_S. Returns their names."""
    import runlock

    now, gone = time.time() if now is None else now, []
    try:
        copies = [p for p in home(root).iterdir() if COPY_NAME.fullmatch(p.name) and p.is_dir() and not _is_link(p)]
        status = _checkpoint(root)
        kept = retained_copies(root)
    except (OSError, ValueError, sqlite3.Error):
        return gone   # Retain every copy while the round checkpoint or the retention record is uncertain.
    retained = checkpoint_copy(root, status)
    # Older writers saved the final verdict as the state. Keep unknown states and any resume evidence.
    finished = status.get("state") in ("completed", "winner", "kept", "nothing")
    if retained is None and (status.get("resume") is not None or not finished):
        # Older attempts recorded only round_pin. Leave that copy available for recovery.
        legacy = status.get("round_pin")
        if isinstance(legacy, str) and COPY_NAME.fullmatch(legacy):
            retained = home(root) / legacy
    for copy in copies:
        if copy == retained or copy in kept:
            continue
        try:
            if now - copy.stat().st_mtime < GRACE_S or runlock.is_locked(copy / LOCK):
                continue
            remove(copy)
            gone.append(copy.name)
        except OSError:
            continue   # a file still open: the next launch tries again
    return gone


def _ignore(folder_name: str, names: list) -> set:
    """Skip caches, protected non-code files and files used only outside Training."""
    skip = {n for n in names if n in SKIP or n.lower() in {Path(REPLAY_PREFILTER_DLL).name, COMPASS_DLL.name}
            or (not n.endswith(".py") and PROTECTED.search(n))}
    folder = Path(folder_name)
    if folder.parts[-2:] == ("engine", "market"):
        skip.add("cmom_prepare.py")
    return skip | {"target"} if folder.name == "learning" else skip


def _copy_prefilter(root: Path, copy: Path) -> None:
    if not (copy / REPLAY_PREFILTER_DLL).parent.is_dir() or _is_link(root / "engine"):
        return
    try:
        with (root / REPLAY_PREFILTER_DLL).open("rb") as fh:
            data = fh.read(REPLAY_PREFILTER_DLL_SIZE + 1)
        if hashlib.sha256(data).hexdigest() == REPLAY_PREFILTER_DLL_SHA256:
            atomic_write(copy / REPLAY_PREFILTER_DLL, data)
    except OSError:
        pass  # The frozen Python replay also works without the DLL.


def _copy_compass(root: Path, copy: Path) -> None:
    dll = root / COMPASS_DLL
    frozen = copy / COMPASS_DLL
    try:
        if not dll.is_file() or dll.resolve(strict=True) != dll:
            return
        with dll.open("rb") as fh:
            data = fh.read(compass_compute.DLL_SIZE + 1)
        if len(data) != compass_compute.DLL_SIZE or hashlib.sha256(data).hexdigest() != compass_compute.DLL_SHA256:
            return
        source = frozen.with_suffix(".rs").read_bytes().replace(b"\r\n", b"\n")
        expected = Path(compass_compute.__file__).with_suffix(".rs").read_bytes().replace(b"\r\n", b"\n")
        # The pinned DLL embeds its Rust source, including its terminating NUL.
        if source == expected and source and source + b"\0" in data:
            atomic_write(frozen, data)
    except OSError:
        pass  # The frozen Python path also works without the DLL.


def _copy_file(src, dst):
    """Keep the frozen bytes durable before a round can reference the copy."""
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as fh:
        os.fsync(fh.fileno())
    shutil.copystat(src, dst)
    return dst


def make(root: Path) -> Path:
    """The frozen copy for one job. Raises OSError when it cannot be made (the caller then runs unfrozen)."""
    root = Path(root).resolve()
    clean(root)
    copy = home(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid4().hex[:8]}"
    copy.mkdir(parents=True)
    try:
        for entry in root.iterdir():
            if entry.name in SKIP or PROTECTED.search(entry.name):
                continue
            dst = copy / entry.name
            if entry.is_dir():
                if entry.name in CODE_DIRS and not _is_link(entry):
                    shutil.copytree(entry, dst, ignore=_ignore, copy_function=_copy_file)
                else:
                    _link_dir(entry, dst)
            elif entry.suffix == ".py" or entry.name in COPY_FILES:
                _copy_file(entry, dst)
        _copy_prefilter(root, copy)
        _copy_compass(root, copy)
    except BaseException:
        remove(copy)
        raise
    return copy


def freeze_values(copy: Path, root: Path) -> None:
    """Keep the strategy and risk values a full round starts with in its own copy, and nothing else of the settings. Every
    stage and every resume reads these, so a change by the owner counts from the next round."""
    import config

    values = config.load_settings(Path(root) / "settings.json", use_env=False)
    atomic_write(copy / VALUES, json.dumps({name: values[name] for name in ("analyst", "risk", "exit_rule")}, sort_keys=True))


def settings_file(default_root: Path) -> Path:
    """settings.json of the bot folder this job was copied from; outside a frozen job the usual one. A full round reads
    the values it froze."""
    values = Path(os.environ.get(ENV) or default_root) / VALUES
    if values.is_file():
        return values
    return Path(os.environ.get(FROM_ENV) or default_root) / "settings.json"


def code_root(root: Path) -> Path:
    """The folder this job's code runs from: its frozen copy when root is the bot folder it was copied from (every code
    hash and child script of a frozen job reads it), else root itself (outside a job, or another folder)."""
    copy, origin = os.environ.get(ENV), os.environ.get(FROM_ENV)
    if not copy or not Path(copy).is_dir():
        return Path(root)
    try:
        same = not origin or Path(root).resolve() == Path(origin).resolve()
    except OSError:
        same = False
    return Path(copy) if same else Path(root)


def code_args(root: Path, args) -> list:
    """A step's command with every script under the bot folder pointed at the same script in the frozen copy."""
    code = code_root(root)
    if code == Path(root):
        return list(args)
    out = []
    for a in args:
        if isinstance(a, Path) and a.suffix == ".py":
            try:
                a = code / a.relative_to(root)
            except ValueError:
                pass
        out.append(a)
    return out


@contextmanager
def held(code: Path) -> Iterator[None]:
    """Hold the copy's lock while it runs. The next launch cleans unreferenced copies."""
    import runlock

    code = Path(code).resolve()
    if os.environ.get(ENV) != str(code):
        yield
        return
    lock = runlock.acquire(code / LOCK)
    try:
        yield
    finally:
        if lock is not None:
            runlock.release(lock)
