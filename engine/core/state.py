"""Small persistent state file (atomic write) so a restart can reconcile without duplicating orders."""
from __future__ import annotations

import hashlib
import json
import errno
import logging
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

REPLACE_TRIES = 10   # up to ~2.5 s in all


_log = logging.getLogger(__name__)

def _replace(source: Path, target: Path) -> None:
    os.replace(source, target)


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise


def durable_replace(source: Path, target: Path, *, tries: int = REPLACE_TRIES, in_time=None) -> bool:
    """Publish a completed, same-directory draft. Flush it before the rename. B360 final: in_time(), when given, is asked
    after the flush and right before every rename attempt (each Windows retry too); once it says False the draft stays
    unpublished and this returns False. True: published."""
    source, target = Path(source), Path(target)
    with source.open("r+b") as fh:
        os.fsync(fh.fileno())
    for attempt in range(tries):
        if in_time is not None and not in_time():
            return False
        try:
            _replace(source, target)
            break
        except OSError as error:
            busy = isinstance(error, PermissionError) or getattr(error, "winerror", None) in (32, 33)
            if not busy or attempt == tries - 1:
                raise
            time.sleep(0.05 * (attempt + 1))
    _sync_directory(target.parent)
    return True


@contextmanager
def atomic_output(path: Path | str, *, tries: int = REPLACE_TRIES):
    """Give encoders a unique sibling draft outside the final-file naming patterns."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f"{p.name}.", suffix=".new", dir=p.parent)
    tmp = Path(name)
    os.close(fd)
    try:
        yield tmp
        durable_replace(tmp, p, tries=tries)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write(path: Path | str, text: str | bytes, *, newline=None,
                 tries: int = REPLACE_TRIES) -> None:
    with atomic_output(path, tries=tries) as tmp:
        if isinstance(text, bytes):
            tmp.write_bytes(text)
        else:
            tmp.write_text(text, encoding="utf-8", newline=newline)


PROMOTION_JOURNAL = "final_exam_promotion.json"   # tools/final_exam.py journals a champion pair move here


def settled_pair(load, model: Path, journal: Path, *, tries: int = 3, wait: float = 0.5):
    """load() a model and its .json only from one promotion generation. Raises LookupError while mixed."""
    def mark():
        seen = []
        for path in (journal, model, Path(model).with_suffix(".json")):
            try:
                data = Path(path).read_bytes()
            except FileNotFoundError:
                data = None
            seen.append(data if path is journal or data is None else hashlib.sha256(data).hexdigest())
        return seen

    for attempt in range(tries):
        before = mark()
        got = load()
        after = mark()
        if before == after:   # nothing moved while load() read
            try:
                pending = json.loads(after[0]) if after[0] is not None else {"committed": True}
            except ValueError:
                pending = {}
            if pending.get("committed") or after[1:] in (pending.get("old"), pending.get("new")):
                return got
        if attempt < tries - 1:
            time.sleep(wait)
    raise LookupError("the champion is being replaced")


def read_json_object(path: Path, *, default=None) -> dict | None:
    """Report a damaged optional projection or cache before returning its fallback."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except FileNotFoundError:
        return default
    except (OSError, ValueError, RecursionError) as error:
        _log.warning("Cannot read %s (%s)", path, type(error).__name__)
        return default


class StateError(ValueError):
    """Trading state could not be established."""


def read_trading_state(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        if any(data.get(k) is not None and not isinstance(data[k], dict)
               for k in ("position", "risk_position", "stop", "pending_entry", "close_order")):
            raise ValueError("invalid position or order state")
        return data
    except (OSError, ValueError, RecursionError) as error:
        raise StateError(f"Cannot verify trading state at {path} ({type(error).__name__})") from error

DEFAULT_STATE: Dict[str, Any] = {
    "pending_entry": None,   # {"cl_ord_id", "signal_id", "side", "pos_side", "sz", "placed_ms"}
    "position": None,        # last confirmed fill summary handed to RISK
    "stop": None,            # RISK: {"algo_id", "algo_cl_ord_id", "px", "confirmed_ms"}
    "close_order": None,     # RISK/EXECUTOR: in-flight close {"cl_ord_id", "placed_ms"}
    "used_signal_ids": [],   # every signal id EXECUTOR has ever acted on (dedupe across restarts)
    "last_exit_ms": 0,
}


class StateStore:
    def __init__(self, path: Optional[Path | str], *, strict: bool = False):
        self.path = Path(path) if path else None
        self._lock = threading.RLock()
        self.save_error: Optional[str] = None   # last failed save; the in-memory data stays current (RISK logs it)
        self.data: Dict[str, Any] = json.loads(json.dumps(DEFAULT_STATE))
        if self.path:
            try:
                self.data.update(read_trading_state(self.path))
            except StateError as error:
                aside = self.path.with_suffix(".unreadable")
                if isinstance(error.__cause__, FileNotFoundError):
                    if strict and aside.exists():
                        raise StateError(f"Only an unreadable copy of {self.path} exists") from error
                    return
                if strict:
                    raise
                try:
                    os.replace(self.path, aside)
                except OSError:
                    pass
                print(f"{error}. The unreadable file was kept for inspection. This market will reconcile "
                      "against the exchange.", flush=True)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self.data.get(key, default)

    def snapshot(self) -> Dict[str, Any]:
        """every key as of one moment (a reader of several keys never sees half of another thread's writes)."""
        with self._lock:
            return dict(self.data)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.data[key] = value
            self._save_quietly()

    def update(self, **kw: Any) -> None:
        with self._lock:
            self.data.update(kw)
            self._save_quietly()

    def _save_quietly(self) -> None:
        """A disk error must not stop the caller (RISK checks the stop and take-profit after writing)."""
        try:
            self.save()
        except OSError as e:
            self.save_error = f"{type(e).__name__}: {e}"

    def save(self) -> None:
        if not self.path:
            return
        with self._lock:
            atomic_write(self.path, json.dumps(self.data, indent=2, sort_keys=True),
                         tries=1 if self.save_error else REPLACE_TRIES)
            self.save_error = None
