"""Indexed quote staging and immutable Compass exit receipts."""
from contextlib import closing, contextmanager
import hashlib
from pathlib import Path
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS quotes (
    path TEXT NOT NULL, managed INTEGER NOT NULL, expires INTEGER NOT NULL,
    row BLOB NOT NULL, PRIMARY KEY (path, managed)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS quote_expiry ON quotes(expires);
CREATE TABLE IF NOT EXISTS receipts (
    account TEXT NOT NULL, ref TEXT NOT NULL, digest TEXT NOT NULL, body BLOB NOT NULL,
    PRIMARY KEY (account, ref)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS receipt_digest ON receipts(digest);
"""


@contextmanager
def connect(directory, *, write=False):
    file = Path(directory) / "exit_paths.sqlite3"
    try:
        if write:
            file.parent.mkdir(parents=True, exist_ok=True)
        uri = file.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=1)) as db:
            if write and db.execute("PRAGMA user_version").fetchone()[0] == 0:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA)
                db.execute("PRAGMA user_version=1")
            with db:
                yield db
    except sqlite3.Error as error:
        raise OSError("Compass exit storage: " + str(error)) from error


def append(directory, rows):
    if rows:
        with connect(directory, write=True) as db:
            db.executemany("INSERT INTO quotes VALUES (?, ?, ?, ?)", rows)


def read_quotes(directory, path):
    with connect(directory) as db:
        return [row for (row,) in db.execute(
            "SELECT row FROM quotes WHERE path=? ORDER BY managed", (path,))]


def expire(directory, now):
    if (Path(directory) / "exit_paths.sqlite3").is_file():
        with connect(directory, write=True) as db:
            db.execute("DELETE FROM quotes WHERE expires < ?", (now,))


def discard(directory, path):
    if (Path(directory) / "exit_paths.sqlite3").is_file():
        with connect(directory, write=True) as db:
            db.execute("DELETE FROM quotes WHERE path=?", (path,))


def publish(directory, account, ref, path, raw):
    digest = hashlib.sha256(raw).hexdigest()
    with connect(directory, write=True) as db:
        db.execute("INSERT OR IGNORE INTO receipts VALUES (?, ?, ?, ?)", (account, ref, digest, raw))
        saved = db.execute("SELECT digest FROM receipts WHERE account=? AND ref=?", (account, ref)).fetchone()
        if saved != (digest,):
            raise ValueError("exit receipt conflicts with the finalized trade")
        db.execute("DELETE FROM quotes WHERE path=?", (path,))
    return digest


def lookup(directory, account, ref):
    if (Path(directory) / "exit_paths.sqlite3").is_file():
        with connect(directory) as db:
            row = db.execute("SELECT digest FROM receipts WHERE account=? AND ref=?", (account, ref)).fetchone()
            return row[0] if row else None


def read_receipt(directory, digest):
    if (Path(directory) / "exit_paths.sqlite3").is_file():
        with connect(directory) as db:
            row = db.execute("SELECT body FROM receipts WHERE digest=? LIMIT 1", (digest,)).fetchone()
            return row[0] if row else None
