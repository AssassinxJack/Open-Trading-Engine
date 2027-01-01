"""Recover a torn JSONL tail without discarding earlier records."""
from __future__ import annotations

import atexit
import csv
import io
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import runlock

_log = logging.getLogger(__name__)
_writes = {}
SYNC_INTERVAL = 5.0


def _record(raw: bytes):
    row = json.loads(raw.decode("utf-8"))
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    return row


def jsonl_records(lines, path, *, damaged=None, containing=()):
    """Read relevant records and still count obvious damage in filtered-out lines."""
    needles = tuple(value.encode("utf-8") for value in containing)
    skipped = 0
    try:
        for raw in lines:
            if not raw.strip():
                continue
            selected = not needles or any(word in raw for word in needles)
            if not selected and raw.endswith(b"\n") and b"\x00" not in raw:
                continue
            try:
                row = _record(raw)
            except (ValueError, RecursionError):
                skipped += 1
                if damaged is not None:
                    yield damaged
                # A writer from before B350 could append a complete record after a stranded NUL block.
                if selected and b"\x00" in raw:
                    try:
                        yield _record(raw.strip(b"\r\n\x00"))
                    except (ValueError, RecursionError):
                        pass
            else:
                if selected:
                    yield row
    finally:
        if skipped:
            _log.warning("%s: skipped %d damaged JSONL record(s)", path, skipped)


def read_jsonl(path, *, damaged=None, containing=()):
    try:
        with Path(path).open("rb") as file:
            yield from jsonl_records(file, path, damaged=damaged, containing=containing)
    except FileNotFoundError:
        return


def _repair_tail(file, path, *, kind):
    end = file.seek(0, os.SEEK_END)
    if not end:
        return
    file.seek(-1, os.SEEK_END)
    if file.read(1) == b"\n":
        return
    position = end
    start = 0
    while position:
        size = min(position, 65536)
        position -= size
        file.seek(position)
        found = file.read(size).rfind(b"\n")
        if found >= 0:
            start = position + found + 1
            break
    file.seek(start)
    tail = file.read(end - start)
    ending = os.linesep.encode()
    try:
        if kind == "JSONL":
            _record(tail)
        else:
            if b"\x00" in tail:
                raise ValueError("NUL in CSV tail")
            fields = _csv_columns(tail)
            if start:
                file.seek(0)
                header = file.readline(start)
                if fields != _csv_columns(header):
                    raise ValueError("incomplete CSV row")
                ending = b"\r\n" if header.endswith(b"\r\n") else b"\n"
            file.seek(end)
    except (ValueError, RecursionError, csv.Error):
        file.truncate(start)
        file.seek(start)
        _log.warning("%s: trimmed 1 damaged %s tail (%d bytes)", path, kind, end - start)
    else:
        file.write(b"\n" if tail.endswith(b"\r") else ending)


def _csv_columns(row: bytes) -> int:
    return len(next(csv.reader([row.decode("utf-8-sig")], strict=True)))


def open_append_lock(path) -> int:
    """Keep the decisions journal independent of other appends in its directory."""
    path = Path(path).absolute()
    name = "decisions.jsonl.lock" if os.path.normcase(path.name) == "decisions.jsonl" else ".append.lock"
    return runlock.open_lock(path.with_name(name))


def append_jsonl(path, *, sync=False, lock_fd=None):
    return _append(path, kind="JSONL", sync=sync, lock_fd=lock_fd)


def append_csv(path, *, newline=""):
    return _append(path, kind="CSV", newline=newline)


@contextmanager
def _append(path, *, kind, newline=None, sync=False, lock_fd=None):
    """Append UTF-8 records under a process lock, syncing active streams in batches."""
    path = Path(path).absolute()
    fd = open_append_lock(path) if lock_fd is None else lock_fd
    try:
        if not runlock.acquire_fd(fd, attempts=21, pause_s=0.01):
            raise BlockingIOError(f"Cannot lock {kind} stream {path}")
        try:
            with path.open("a+b") as raw:
                _repair_tail(raw, path, kind=kind)
                with io.TextIOWrapper(raw, encoding="utf-8", newline=newline) as file:
                    try:
                        yield file
                    finally:
                        file.flush()
                        now = time.monotonic()
                        previous, _ = _writes.get(path, (None, False))
                        _writes[path] = (previous, True)
                        if sync or previous is None or now - previous >= SYNC_INTERVAL:
                            os.fsync(raw.fileno())
                            _writes[path] = (now, False)
        finally:
            runlock.release_fd(fd)
    finally:
        if lock_fd is None:
            os.close(fd)


@atexit.register
def flush_jsonl():
    for path, (_, dirty) in _writes.copy().items():
        if not dirty:
            continue
        try:
            with path.open("r+b") as file:
                os.fsync(file.fileno())
        except FileNotFoundError:
            continue
        except OSError as error:
            _log.warning("Cannot flush %s (%s)", path, type(error).__name__)
