"""One running bot per environment, and the stop request the dashboard leaves for it.

The lock is an OS file lock held for the bot's whole life. If the bot crashes, the OS releases it, so a
left-over file never blocks a restart. The dashboard probes the same lock to show whether a bot runs.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from config import resolve_path

if os.name == "nt":
    import msvcrt

    def _lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _p(rel: str, base: Path | str | None) -> Path:
    return Path(base) / rel if base else resolve_path(rel)


def lock_path(env: str, base: Path | str | None = None) -> Path:
    return _p(f"state/{env}_bot.lock", base)


def pid_path(env: str, base: Path | str | None = None) -> Path:
    return _p(f"state/{env}_bot.pid", base)


def stop_request_path(env: str, base: Path | str | None = None) -> Path:
    return _p(f"state/{env}_state.stop", base)


def open_lock(path: Path | str) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return os.open(p, os.O_RDWR | os.O_CREAT)


def acquire_fd(fd: int, attempts: int = 1, pause_s: float = 0.2) -> bool:
    """Lock a descriptor that its caller keeps open across operations."""
    for i in range(max(attempts, 1)):
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            _lock(fd)
            return True
        except OSError:
            if i + 1 < attempts:
                time.sleep(pause_s)
    return False


def release_fd(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        _unlock(fd)
    except OSError:
        pass


def acquire(path: Path | str, attempts: int = 1, pause_s: float = 0.2) -> Optional[int]:
    """Returns an open file descriptor that holds the lock, or None if another process holds it."""
    fd = open_lock(path)
    if acquire_fd(fd, attempts, pause_s):
        return fd
    os.close(fd)
    return None


def release(fd: Optional[int]) -> None:
    if fd is not None:
        release_fd(fd)
        os.close(fd)


@contextmanager
def stop_signals(event):
    """Ask the main loop to finish its work at the usual stop boundary."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = {}
    try:
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            signum = getattr(signal, name, None)
            if signum is not None:
                previous[signum] = signal.signal(signum, lambda *_: event.set())
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


_probe_lock = threading.Lock()


def is_locked(path: Path | str) -> bool:
    """True while the OS lock is held, without mistaking another local probe for a bot."""
    with _probe_lock:
        fd = acquire(path)
        if fd is None:
            return True
        release(fd)
        return False
