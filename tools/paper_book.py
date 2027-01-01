"""Durable Demo checkpoints. The JSON book remains the dashboard's published view."""

from contextlib import closing
import hashlib
import json
import math
import os
import sqlite3
import time

from state import atomic_write, read_json_object


class BookError(RuntimeError):
    pass


def _decode(raw, mend=None):
    """mend(book): puts right what it can of a damaged engine holding before the checks. Everything it leaves is judged as strictly as without it."""
    book = json.loads(raw)
    if mend is not None and isinstance(book, dict) and isinstance(book.get("accounts"), list):
        mend(book)
    if not (isinstance(book, dict) and type(book.get("start_ms")) is int
            and isinstance(book.get("learn"), dict) and _number(book.get("peak"))
            and isinstance(book.get("markets"), list) and book["markets"]
            and isinstance(book.get("accounts"), list) and book["accounts"]):
        raise ValueError("invalid Demo book structure")
    if any(not isinstance(m, dict) or not all(isinstance(m.get(k), str) and m[k] for k in ("coin", "fut"))
           or "spot" not in m or (m["spot"] is not None and not isinstance(m["spot"], str)) for m in book["markets"]):
        raise ValueError("invalid Demo market")
    names = set()
    for a in book["accounts"]:
        if not (isinstance(a, dict) and all(isinstance(a.get(k), str) and a[k] for k in ("name", "strategy", "market"))
                and a["name"] not in names and all(_number(a.get(k)) for k in
                                                    ("lev", "money", "realized", "trades", "wins", "peak", "worst"))
                and "grid" in a and (a["grid"] is None or isinstance(a["grid"], dict))):
            raise ValueError("invalid or duplicate Demo account")
        names.add(a["name"])
        positions, orders = a.get("positions"), a.get("orders", [])
        if (not isinstance(positions, list) or not isinstance(orders, list)
                or any(not isinstance(p, dict) or not all(isinstance(p.get(k), str) and p[k] for k in ("coin", "inst"))
                       for p in positions + orders)
                or any(p.get("side") not in ("long", "short") or not all(_number(p.get(k)) for k in
                       ("opened_ms", "entry", "qty", "notional")) or not {"stop", "tp", "be"} <= p.keys()
                       or any(p[k] is not None and not _number(p[k]) for k in ("stop", "tp", "be")) for p in positions)):
            raise ValueError("invalid Demo holding")
    return book


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _history(path):
    sizes = []
    for name in ("trades.jsonl", "experiment_trades.jsonl"):
        try:
            sizes.append(path.with_name(name).stat().st_size)
        except FileNotFoundError:
            sizes.append(None)
    return sizes


def _sha(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _version(row):
    data, digest = row
    if _sha(data) != digest:
        raise ValueError("Demo checkpoint checksum mismatch")
    return json.loads(data)


def _generation(db, age=0):
    # SQLite's sequence survives deletion. A missing newest row must never expose an older book as current.
    return db.execute("SELECT books.data, books.digest FROM books JOIN sqlite_sequence AS generation "
                      "ON books.seq = generation.seq - ? WHERE generation.name = 'books'", (age,)).fetchone()


def _published(path):
    try:
        with path.open(encoding="utf-8") as file:
            return file.read(), os.fstat(file.fileno()).st_mtime_ns // 1_000_000
    except FileNotFoundError:
        return None, None


def load(path, mend=None):
    """Return the book, its checkpoint time and any pending JSON publication (also a JSON-only book that `mend` changed: the first save starts from it)."""
    store = path.with_suffix(".sqlite3")
    try:
        try:
            raw, saved_ms = _published(path)
        except UnicodeError:
            raw, saved_ms = "", None   # damaged projection, distinct from a missing book
        if not store.exists():
            if store.with_suffix(".sqlite3-journal").exists():
                raise ValueError("Demo checkpoint database is missing while its journal exists")
            book = _decode(raw, mend) if raw is not None else None
            if book is not None and "b347_checkpoint" in book:
                raise ValueError("Demo checkpoint database is missing")
            changed = book is not None and mend is not None and json.dumps(book) != json.dumps(json.loads(raw))   # as text: true == 1.0 in Python
            return book, saved_ms, json.dumps(book, ensure_ascii=True) + "\n" if changed else None

        with closing(sqlite3.connect(store.resolve().as_uri() + "?mode=rw", uri=True)) as db:
            newest = _generation(db)
            prior = _generation(db, 1)
        if newest is None:
            raise ValueError("latest Demo checkpoint is missing")
        head = _version(newest)
        book = _decode(head["book"])
        if raw != head["book"]:
            # The projection can lag one commit if publication was interrupted.
            if raw is not None:
                try:
                    _decode(raw)
                except ValueError:
                    pass
                else:
                    if prior is None or raw != _version(prior)["book"]:
                        raise ValueError("published Demo book differs from both checkpoint generations")
            if _history(path) != head["history"]:
                raise ValueError("Demo trade history differs from the latest checkpoint")
            print("Demo will recover its latest verified book checkpoint.", flush=True)
            return book, head["saved_ms"], head["book"]
        return book, head["saved_ms"], None
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, OverflowError) as error:
        raise BookError(f"Demo startup blocked: cannot verify {path.name} ({error})") from error


def projection(path):
    """Read the published view, recovering a damaged publication only from a verified checkpoint."""
    view = read_json_object(path)
    if view is not None:
        return view
    try:
        book, _, _ = load(path)
        return book or {}
    except BookError as error:
        print(str(error), flush=True)
        return {}


def save(path, book, *, pending=None):
    """Commit the new book and keep its predecessor before publishing lab.json."""
    store = path.with_suffix(".sqlite3")
    try:
        raw = json.dumps({**book, "b347_checkpoint": True}, ensure_ascii=True) + "\n"
        _decode(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        initializing = not store.exists()
        if pending is not None and initializing:
            atomic_write(path, pending)  # a book from before the checkpoints, put right by load()
        legacy, stamp = _published(path) if initializing else (None, None)
        history = _history(path)
        with closing(sqlite3.connect(store)) as db, db:
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS books (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                       "data TEXT NOT NULL, digest TEXT NOT NULL)")
            if not initializing:
                newest = _generation(db)
                if newest is None:
                    raise ValueError("latest Demo checkpoint is missing")
                head = _version(newest)["book"]
                _decode(head)
                try:
                    there = _published(path)[0]
                except UnicodeError:
                    there = None
                if there != head:
                    atomic_write(path, head)   # the last save did not reach lab.json. First that one, or no new checkpoint: lab.json is never more than one behind
            elif legacy is not None:
                if "b347_checkpoint" in _decode(legacy):
                    raise ValueError("Demo checkpoint database is missing")
                data = json.dumps(dict(book=legacy, saved_ms=stamp, history=history))
                db.execute("INSERT INTO books (data, digest) VALUES (?, ?)", (data, _sha(data)))
            data = json.dumps(dict(book=raw, saved_ms=time.time_ns() // 1_000_000, history=history))
            seq = db.execute("INSERT INTO books (data, digest) VALUES (?, ?)", (data, _sha(data))).lastrowid
            db.execute("DELETE FROM books WHERE seq < ?", (seq - 1,))
        atomic_write(path, raw)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, OverflowError) as error:
        raise BookError(f"Demo book save failed for {path.name} ({error})") from error
