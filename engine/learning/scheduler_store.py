"""Durable scheduler jobs and hourly observations, with read-only legacy fallback."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3

from state import atomic_write

HISTORY = 200
FORCE_SOURCE = "owner_force"
LEARNING_POLL = Path("state/learning_poll.json")
TIMEOUT = 2


class StoreUnavailable(OSError):
    """The authoritative scheduler database could not be accessed."""


def database_path(root):
    return Path(root) / "state" / "scheduler.sqlite3"


def state_path(root):
    return Path(root) / "state" / "jobs.json"


def _legacy(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected a scheduler JSON object: {path}")
    return value


def roll_back(path):
    """A writer killed during its commit leaves a journal. Only a read-write open can undo it, and every reader here
    opens read-only. SQLite itself leaves the journal of a live writer alone."""
    if path.with_name(path.name + "-journal").exists():
        try:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True, timeout=TIMEOUT)) as db:
                db.execute("PRAGMA user_version").fetchone()
        except sqlite3.Error:
            pass   # the read that follows reports it


@contextmanager
def _connect(path, mode):
    if mode == "ro":
        roll_back(path)
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode={mode}", uri=True, timeout=TIMEOUT)) as db:
            with db:
                db.execute("BEGIN IMMEDIATE" if mode == "rwc" else "BEGIN")
                version, = db.execute("PRAGMA user_version").fetchone()
                if version == 0 and mode == "rwc":
                    db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, updated REAL, pending INTEGER NOT NULL, "
                               "ablation INTEGER NOT NULL, finished REAL, started REAL, body TEXT NOT NULL)")
                    db.execute("CREATE INDEX jobs_updated ON jobs(updated DESC, id)")
                    db.execute("CREATE INDEX jobs_pending ON jobs(id) WHERE pending = 1")
                    db.execute("CREATE INDEX jobs_ablation ON jobs(updated DESC, id) WHERE ablation = 1")
                    db.execute("CREATE INDEX jobs_finished ON jobs(finished)")
                    db.execute("CREATE INDEX jobs_started ON jobs(started)")
                    db.execute("CREATE TABLE polls (hour INTEGER PRIMARY KEY, observed REAL NOT NULL, body TEXT NOT NULL)")
                    db.execute("CREATE INDEX polls_latest ON polls(observed DESC)")
                    db.execute("CREATE TABLE jobs_imported (id INTEGER PRIMARY KEY CHECK(id = 1))")
                    db.execute("PRAGMA user_version = 1")
                    version = 1
                if version not in (0, 1):
                    raise StoreUnavailable(f"Unsupported scheduler database version: {version}")
                yield db if version else None
    except sqlite3.Error as error:
        raise StoreUnavailable(f"Scheduler database unavailable: {path}") from error


def _imported(db):
    return db is not None and db.execute("SELECT id FROM jobs_imported").fetchone() is not None


def jobs_migrated(root):
    path = database_path(root)
    if not path.exists():
        return False
    with _connect(path, "ro") as db:
        return _imported(db)


def _jobs(root, query, parameters=(), *, job_id=None):
    path = database_path(root)
    if path.exists():
        with _connect(path, "ro") as db:
            if _imported(db):
                return {key: json.loads(body) for key, body in db.execute(query, parameters)}
    legacy = _legacy(state_path(root))
    return legacy if job_id is None else {job_id: legacy.get(job_id)}


def read_jobs(root):
    """Recent jobs, every pending job, and the last started ablation."""
    return _jobs(root, """
        WITH recent AS (SELECT id FROM jobs ORDER BY updated DESC, id LIMIT ?),
             audit AS (SELECT id FROM jobs WHERE ablation = 1 ORDER BY updated DESC, id LIMIT 1)
        SELECT id, body FROM jobs WHERE id IN (
            SELECT id FROM recent UNION SELECT id FROM audit UNION SELECT id FROM jobs WHERE pending = 1
        ) ORDER BY id
        """, (HISTORY,))


def read_job(root, job_id):
    """Find a dispatch by identity, including jobs outside the recent window."""
    return _jobs(root, "SELECT id, body FROM jobs WHERE id = ?", (job_id,), job_id=job_id).get(job_id)


def poll_jobs(root, since):
    return _jobs(root, """
        SELECT id, body FROM jobs WHERE id IN (
           SELECT id FROM jobs WHERE pending = 1
           UNION SELECT id FROM jobs WHERE finished >= ?
           UNION SELECT id FROM jobs WHERE started >= ?
        ) ORDER BY id
        """, (since, since))


def legacy_snapshot(root, status):
    from tools import frozen_round

    if not (status.get("resume") or {}).get("frozen_copy"):
        return False
    pinned = frozen_round.checkpoint_copy(root, status)
    if pinned is None:
        raise ValueError("The training checkpoint names an unavailable frozen copy.")
    return not (pinned / "engine" / "learning" / "scheduler_store.py").is_file()


def save_jobs(root, records, *, legacy_writer):
    """Upsert changed jobs. Callers hold the dispatch lock, shared with old workers."""
    path = database_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path, "rwc") as db:
        if not _imported(db):
            previous = _legacy(state_path(root))
            if legacy_writer(previous):
                atomic_write(state_path(root), json.dumps({**previous, **records}, sort_keys=True))
                return
            records = {**previous, **records}
            db.execute("INSERT INTO jobs_imported VALUES (1)")
        db.executemany("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?)", (
            (key, job.get("updated_s", 0),
             job["state"] in ("queued", "running") or
             (job.get("source") == FORCE_SOURCE and job["state"] == "failed"),
             job["kind"] == "ablation" and bool(job.get("started_month")),
             (job.get("receipt") or {}).get("finished_s"),
             (job.get("start_receipt") or {}).get("started_s"), json.dumps(job))
            for key, job in records.items()
        ))


def finished_mark(root):
    path = database_path(root)
    if path.exists():
        with _connect(path, "ro") as db:
            if _imported(db):
                newest, = db.execute("SELECT MAX(finished) FROM jobs").fetchone()
                return newest or 0
    return None


def read_poll(root):
    path = database_path(root)
    if path.exists():
        with _connect(path, "ro") as db:
            row = db.execute("SELECT body FROM polls ORDER BY observed DESC LIMIT 1").fetchone() if db else None
            if row:
                return json.loads(row[0])
    return _legacy(Path(root) / LEARNING_POLL)


def save_poll(root, record):
    """Keep the latest observation per hour. Reject observations delivered out of order."""
    path = database_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path, "rwc") as db:
        newest, = db.execute("SELECT MAX(observed) FROM polls").fetchone()
        if newest is not None and newest > record["observed_s"]:
            return False
        db.execute("INSERT OR REPLACE INTO polls VALUES (?, ?, ?)",
                   (record["hour_s"], record["observed_s"], json.dumps(record, allow_nan=False)))
    return True
