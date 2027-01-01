"""Local worker-attempt history and incremental import of the previous log."""
import hashlib
import heapq
import json
import logging
import math
import os
import sqlite3
from contextlib import closing, contextmanager, nullcontext
from itertools import islice
from pathlib import Path

from tools.worker_farm import spool as sf

LEGACY = "logs/training/work_attempts.jsonl"
DATABASE = "logs/training/work_attempts.sqlite3"
_FORECAST = """CASE WHEN json_valid(body) THEN json_extract(body, '$.kind') END = 'timesfm_forecast'"""


def _identity(row):
    if row.get("attempt"):
        identity = [row.get(key) for key in ("machine", "kind", "work", "attempt", "outcome")]
        key = json.dumps(identity)
    else:
        key = json.dumps({k: v for k, v in row.items() if k != "at_s"}, sort_keys=True)
    return hashlib.sha256(key.encode()).digest()


def _ended(row):
    return float(row.get("ended_s") or 0)


def _values(row):
    ended = _ended(row)
    if not math.isfinite(ended):
        raise ValueError("Invalid worker attempt time")
    machine, outcome = row.get("machine"), row.get("outcome")
    for value in (machine, outcome):
        if value is not None:
            if not isinstance(value, str):
                raise ValueError("Invalid worker attempt text field")
            value.encode("utf-8")  # SQLite TEXT parameters must be encodable.
    body = json.dumps(row, sort_keys=True, allow_nan=False)
    return _identity(row), ended, machine, outcome, body


def _insert_values(db, values):
    return db.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                      values).rowcount == 1


def _insert(db, row):
    return _insert_values(db, _values(row))


def _boundary(stream, offset):
    """Recognize a rewritten legacy log before resuming an old byte offset."""
    start = max(0, offset - 256)
    stream.seek(start)
    return hashlib.sha256(stream.read(offset - start)).digest()


def _legacy_rows(path, saved, position):
    try:
        stream = sf.open_read(path)
    except FileNotFoundError:
        return
    with stream:
        stat = os.fstat(stream.fileno())
        source = f"{stat.st_dev}:{stat.st_ino}"
        offset = 0
        if saved and saved[0] == source and saved[1] <= stat.st_size and _boundary(stream, saved[1]) == saved[2]:
            offset = saved[1]
        stream.seek(offset)
        position[:] = [source, offset, _boundary(stream, offset)]
        while raw := stream.readline():
            offset = position[1]
            if not raw.endswith(b"\n"):
                logging.getLogger(__name__).warning("Pending worker attempt tail at byte %d", offset)
                break
            if raw.strip():
                try:
                    row = json.loads(raw.decode("utf-8-sig"))
                    if not isinstance(row, dict):
                        raise ValueError("Expected a worker attempt object")
                    values = _values(row)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    logging.getLogger(__name__).warning("Skipped invalid worker attempt at byte %d", offset)
                else:
                    yield row, values
            position[1] = stream.tell()
        position[2] = _boundary(stream, position[1])


def _checkpoint(db):
    return db.execute("SELECT source, offset, boundary FROM legacy WHERE id = 1").fetchone() if db else None


def _merge(db, path):
    position = []
    for _, values in _legacy_rows(path, _checkpoint(db), position):
        _insert_values(db, values)
    if position:
        db.execute("INSERT OR REPLACE INTO legacy VALUES (1, ?, ?, ?)", position)


@contextmanager
def _store(root):
    root = Path(root)
    path = sf.beneath(root, DATABASE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id BLOB PRIMARY KEY, ended REAL NOT NULL, machine TEXT, outcome TEXT, body TEXT NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS attempt_end ON attempts(ended)")
            db.execute("CREATE INDEX IF NOT EXISTS attempt_machine ON attempts(machine, ended)")
            db.execute("CREATE INDEX IF NOT EXISTS attempt_outcome ON attempts(outcome, ended)")
            db.execute(f"CREATE INDEX IF NOT EXISTS attempt_forecast ON attempts(ended) WHERE {_FORECAST}")
            db.execute("CREATE TABLE IF NOT EXISTS legacy (id INTEGER PRIMARY KEY, source TEXT, offset INTEGER, boundary BLOB)")
            _merge(db, sf.beneath(root, LEGACY))
        yield db


def record_attempt(root, row):
    with _store(root) as db, db:
        return _insert(db, row)


def iter_attempts(root, *, since=None, until=None, machine=None, outcome=None, newest=False,
                  limit=None, forecast_only=False):
    """Stream original rows in end-time order, with inclusive time bounds."""
    clauses, values = [], []
    for condition, value in (("ended >= ?", since), ("ended <= ?", until),
                             ("machine = ?", machine), ("outcome = ?", outcome)):
        if value is not None:
            clauses.append(condition)
            values.append(value)
    if forecast_only:
        clauses.append(_FORECAST)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    order = "DESC" if newest else "ASC"
    query = f"SELECT body FROM attempts{where} ORDER BY ended {order}, rowid {order} LIMIT ?"
    root = Path(root)
    with _reader(root) as db:
        legacy = _pending(root, db, since=since, until=until, machine=machine, outcome=outcome,
                          forecast_only=forecast_only)
        old = sorted(legacy, key=_ended, reverse=newest)
        stored = (json.loads(body) for (body,) in db.execute(query, (*values, -1 if limit is None else limit))) if db else ()
        yield from islice(heapq.merge(stored, old, key=_ended, reverse=newest), limit)


@contextmanager
def _reader(root):
    path = sf.beneath(root, DATABASE)
    try:
        path.stat()
    except FileNotFoundError:
        connection = nullcontext()
    else:
        connection = closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))
    with connection as db:
        if db:
            db.execute("BEGIN")
            # A concurrent first write can create the file before publishing its schema.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table'").fetchone():
                db = None
        yield db


def _pending(root, db, *, since=None, until=None, machine=None, outcome=None, forecast_only=False):
    legacy = {}
    for row, (key, ended, _, _, _) in _legacy_rows(sf.beneath(root, LEGACY), _checkpoint(db), []):
        if ((since is not None and ended < since) or (until is not None and ended > until)
                or (machine is not None and row.get("machine") != machine)
                or (outcome is not None and row.get("outcome") != outcome)
                or (forecast_only and row.get("kind") != "timesfm_forecast")):
            continue
        if not db or not db.execute("SELECT 1 FROM attempts WHERE id = ?", (key,)).fetchone():
            legacy.setdefault(key, row)
    return legacy.values()


def _receipt(row):
    if not isinstance(row, dict) or not isinstance(row.get("machine"), str):
        return None
    try:
        return row["machine"], float(row["ended_s"])
    except (ValueError, TypeError, KeyError):
        return None


def last_attempts_by_machine(root):
    """Return each machine's newest receipt time from one read snapshot."""
    root = Path(root)
    with _reader(root) as db:
        stored = []
        if db:
            for (machine,) in db.execute("SELECT DISTINCT machine FROM attempts WHERE machine IS NOT NULL"):
                with closing(db.execute(
                    "SELECT ended, rowid, body FROM attempts WHERE machine = ? ORDER BY ended DESC, rowid DESC",
                    (machine,),
                )) as candidates:
                    for ended, rowid, body in candidates:
                        row = json.loads(body)
                        if _receipt(row) is not None:
                            stored.append((ended, rowid, row))
                            break
        stored.sort(reverse=True)
        legacy = sorted(_pending(root, db), key=_ended, reverse=True)
        out = {}
        for row in heapq.merge((row for _, _, row in stored), legacy, key=_ended, reverse=True):
            receipt = _receipt(row)
            if receipt is not None:
                out.setdefault(*receipt)
        return out
