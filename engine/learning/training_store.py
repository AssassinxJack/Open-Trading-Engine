"""Authoritative automatic training checkpoint and its compact JSON projection."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import threading

from engine.learning.scheduler_store import roll_back
from state import atomic_write


DB_NAME = "auto_train.sqlite3"
MARKER = "_training_store"
TIMEOUT = 5
FIELD_LIMIT = 8192
PROJECTION_LIMIT = 256 * 1024
PROJECT_OBJECTS = {
    ("resume",), ("resume", "cohort"), ("measurement",), ("measurement", "child"),
    ("compass_round",), ("verdict",),
}
PRIVATE = {
    ("compass_inputs",), ("pending_round_results",),
    ("resume", "archive_inputs"), ("resume", "cohort", "historical_inputs"),
    ("resume", "cohort", "required_archives"),
}


class StoreWriteError(OSError):
    """The training checkpoint or its projection could not be written."""


def database_path(path):
    return Path(path).with_name(DB_NAME)


def _encode(value):
    return json.dumps(value, separators=(",", ":"))


def _digest(encoded):
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _parse(raw, path, projection_ok):
    value = json.loads(raw.decode("utf-8"))
    if not isinstance(value, dict) or (not projection_ok and MARKER in value):
        raise ValueError(f"Training checkpoint unavailable: {path}")
    return value


_summary_cache = (None, None)   # (exact legacy bytes, encoded summary); callers get a fresh decode
SUMMARY_CACHE_LIMIT = 8 << 20   # Larger legacy files are still read, just parsed on every call.
_summary_lock = threading.Lock()   # Simultaneous cold readers parse a large checkpoint once.


def _legacy(path, *, projection_ok=False, full=True):
    global _summary_cache
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    if full:
        return _parse(raw, path, projection_ok)
    # Keyed on the bytes read, not file metadata, so a same-size in-place rewrite is parsed again.
    with _summary_lock:
        cached = _summary_cache
        if cached[0] == raw:
            return json.loads(cached[1])
        value = _parse(raw, path, projection_ok)
        if MARKER not in value:
            for keys in PRIVATE:   # Inventory blobs never reach a summary, as after migration.
                target = value
                for key in keys[:-1]:
                    target = target.get(key) if isinstance(target, dict) else None
                if isinstance(target, dict):
                    target.pop(keys[-1], None)
            if len(raw) <= SUMMARY_CACHE_LIMIT:
                _summary_cache = raw, _encode(value)
        return value


def _forget():
    global _summary_cache
    with _summary_lock:
        _summary_cache = (None, None)


def _connect(path, mode):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=TIMEOUT)


def _row(db):
    version, = db.execute("PRAGMA user_version").fetchone()
    if version == 0:
        return None  # An interrupted first transaction can leave an empty SQLite file.
    if version != 1:
        raise ValueError(f"Unsupported training checkpoint version: {version}")
    row = db.execute("SELECT summary, refs, checksum FROM checkpoint WHERE id = 1").fetchone()
    if row is None or _digest(_encode(row[:2])) != row[2]:
        raise ValueError("Missing or corrupt SQLite training checkpoint")
    return row[:2]


def _read(path, *, full, fields=()):
    """Return the checkpoint and the file that supplied it (the database, or the legacy JSON)."""
    path = Path(path)
    database = database_path(path)
    if not database.exists():
        try:
            legacy = _legacy(path, projection_ok=True, full=full)
        except (OSError, ValueError):
            if not database.exists():
                raise
            legacy = None   # A migration replaced the file during the read; SQLite now decides.
        # Migration can publish the projection between the existence check and read.
        if legacy is not None and not database.exists():
            if MARKER in legacy:
                raise ValueError(f"Training checkpoint unavailable: {path}")
            return legacy, path
    roll_back(database)
    with closing(_connect(database, "ro")) as db:
        db.execute("BEGIN")
        row = _row(db)
        if row is None:
            return _legacy(path, full=full), path
        status = json.loads(row[0])
        status.pop(MARKER)
        decoded = {}
        for keys, pin in json.loads(row[1]) if full or fields else ():   # A plain summary needs no references.
            keys = tuple(keys)
            # A summary fetches only blobs on a requested path, never inventory, as a legacy summary holds them.
            if not full and (keys in PRIVATE or not any(keys[:len(f)] == f[:len(keys)] for f in fields)):
                continue
            if pin not in decoded:
                payload = db.execute("SELECT data FROM payload WHERE pin = ?", (pin,)).fetchone()
                if payload is None or _digest(payload[0]) != pin:
                    raise ValueError(f"Missing or corrupt training payload: {pin}")
                decoded[pin] = payload[0]
            target = status
            for key in keys[:-1]:
                target = target[key]
            target[keys[-1]] = json.loads(decoded[pin])
    _forget()   # Migrated: stop retaining legacy bytes.
    return status, database


def read_status(path):
    """Read the exact checkpoint, falling back only to a genuine legacy file."""
    return _read(path, full=True)[0]


def read_summary(path):
    """Read display and round identity fields without fetching inventory blobs."""
    return _read(path, full=False)[0]


def read_fields(path, fields):
    """Summary plus the full value under each requested key path, from one snapshot.

    Returns (status, source file) so a caller can check the file that actually supplied it."""
    return _read(path, full=False, fields=tuple(map(tuple, fields)))


def legacy_frozen(root, status=None):
    """Check whether an unfinished round still needs the old JSON writer."""
    from engine.learning import frozen_round

    if status is None:
        status = read_status(Path(root) / "state" / "auto_train.json")
    resume = status.get("resume") or {}
    if "frozen_copy" not in resume:
        return False
    pinned = frozen_round.checkpoint_copy(root, status)
    if pinned is None:
        raise ValueError("The training checkpoint names an unavailable frozen copy.")
    return not (pinned / "engine" / "learning" / "training_store.py").is_file()


def _split(status):
    blobs = {}
    refs = []
    remaining = PROJECTION_LIMIT

    def project(source, prefix=()):
        nonlocal remaining
        summary = {}
        for key, value in source.items():
            keys = (*prefix, key)
            if keys in PROJECT_OBJECTS and isinstance(value, dict):
                summary[key] = project(value, keys)
                continue
            encoded = _encode(value)
            size = len(encoded) + len(_encode(key)) + 2
            field_limit = 128 * 1024 if keys in (("measurement", "stages"), ("measurement", "child", "stages")) else FIELD_LIMIT
            if keys in PRIVATE or size > min(field_limit, remaining):
                pin = _digest(encoded)
                blobs[pin] = encoded
                refs.append((keys, pin))
            else:
                summary[key] = value
                remaining -= size
        return summary

    # Identity stays visible even when earlier legacy display fields fill the budget.
    identity = ("resume", "round_pin", "round_s", "dispatch_id", "state", "started_s", "log", "measurement")
    ordered = {key: status[key] for key in identity if key in status}
    ordered.update(status)
    summary = project(ordered)
    summary[MARKER] = 1
    return _encode(summary), _encode(refs), blobs


def refresh_projection(path, *, tries=None):
    """Repair a projection after a crash. Serialize publishers with checkpoint writers."""
    path = Path(path)
    database = database_path(path)
    if not database.exists():
        return
    with closing(_connect(database, "rw")) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = _row(db)
        if row is not None:
            try:
                current = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                current = None
            if current != row[0]:
                atomic_write(path, row[0], **({} if tries is None else {"tries": tries}))


def write_status(path, status, *, tries=None):
    """Commit first, then publish. Calls replacing a checkpoint hold the training lock."""
    try:
        _write_status(path, status, tries=tries)
    except (OSError, sqlite3.Error) as error:
        raise StoreWriteError(f"Cannot save training checkpoint: {path}: {error}") from error


def _write_status(path, status, *, tries):
    path = Path(path)
    database = database_path(path)
    summary, refs, blobs = _split(status)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_connect(database, "rwc")) as db, db:
        db.execute("PRAGMA synchronous = FULL")
        db.execute("BEGIN IMMEDIATE")
        previous = _row(db)
        if previous is None:
            _legacy(path)  # Reject a projected checkpoint whose database went missing.
            db.execute("CREATE TABLE payload (pin TEXT PRIMARY KEY, data TEXT NOT NULL) WITHOUT ROWID")
            db.execute("CREATE TABLE checkpoint (id INTEGER PRIMARY KEY CHECK(id = 1), "
                       "summary TEXT NOT NULL, refs TEXT NOT NULL, checksum TEXT NOT NULL)")
            db.execute("PRAGMA user_version = 1")
        old_pins = {pin for _, pin in json.loads(previous[1])} if previous else set()
        db.executemany("INSERT INTO payload VALUES (?, ?)",
                       ((pin, blobs[pin]) for pin in blobs.keys() - old_pins))
        if previous != (summary, refs):
            db.execute("INSERT OR REPLACE INTO checkpoint VALUES (1, ?, ?, ?)",
                       (summary, refs, _digest(_encode((summary, refs)))))
        db.executemany("DELETE FROM payload WHERE pin = ?", ((pin,) for pin in old_pins - blobs.keys()))
    refresh_projection(path, tries=tries)
