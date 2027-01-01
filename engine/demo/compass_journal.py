"""Durable Compass evidence stored beside the paper book."""

import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from engine.core.log_io import read_jsonl

DB_NAME = "compass_journal.sqlite3"
EVIDENCE_SCHEMA = 1
log = logging.getLogger(__name__)


class EvidenceGap(RuntimeError):
    """The journal cannot establish complete evidence for a training input."""


def _strict_rows(path, database, kind, key, sql, args=(), *, selected=None):
    def sources():
        damaged = object()
        for row in read_jsonl(path, damaged=damaged):
            if row is damaged:
                raise ValueError(f"damaged JSONL record in {path}")
            yield row
        try:
            database.stat()
        except FileNotFoundError:
            return
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            for identity, payload in db.execute(sql, args):
                row = json.loads(payload)
                if not isinstance(row, dict) or not identity or row.get(key) != identity:
                    raise ValueError(f"invalid SQLite {key} {identity!r}")
                yield row

    encode = json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).encode
    seen, conflicts, rows = {}, set(), []
    try:
        for row in sources():
            identity = row.get(key)
            # Closes of other experiments share timestamps as refs across coins. They are never round evidence.
            if key == "ref" and not row.get("round_decision_id") and row.get("round_model_version") is None:
                rows.append(row)
                continue
            if not isinstance(identity, str) or not identity:
                raise ValueError(f"missing {key}")
            payload = hashlib.sha256(encode(row).encode()).digest()
            if identity in seen:
                if seen[identity] != payload and identity not in conflicts:
                    if kind == "close":
                        raise ValueError(f"conflicting {key} {identity!r}")
                    log.warning("Compass excluded conflicting decision_id %r in %s", identity, path)
                    conflicts.add(identity)
                continue
            seen[identity] = payload
            if selected is None or selected(row):
                rows.append(row)
    except (OSError, sqlite3.Error, ValueError, RecursionError) as error:
        message = f"Compass {kind} evidence gap in {path.name} / {database.name}: {error}"
        log.error("%s", message)
        raise EvidenceGap(message) from error
    yield from (row for row in rows if not conflicts or row[key] not in conflicts)


def save_batch(out, batches, trades):
    """Commit a paper-book batch once, preserving conflicting decisions for validation."""
    if not batches and not trades:
        return
    with closing(sqlite3.connect(Path(out) / DB_NAME, timeout=0.1)) as db, db:
        db.execute("PRAGMA journal_mode=WAL").fetchone()
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS decisions (
            account TEXT NOT NULL, decision TEXT NOT NULL, bar INTEGER,
            fill TEXT, payload TEXT NOT NULL, UNIQUE(account, decision, payload)
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS decision_bars ON decisions(account, bar)")
        db.execute("CREATE INDEX IF NOT EXISTS decision_fills ON decisions(account, fill)")
        db.executemany("INSERT INTO decisions VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING", (
            (account, row["decision_id"], row.get("bar_cutoff_ms"), row.get("fill"),
             json.dumps(row, sort_keys=True, separators=(",", ":")))
            for account, rows in batches.items() for row in rows
        ))

        db.execute("""CREATE TABLE IF NOT EXISTS trades (
            ref TEXT PRIMARY KEY NOT NULL, closed_ms INTEGER NOT NULL, payload TEXT NOT NULL
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS trade_closes ON trades(closed_ms)")
        db.executemany("INSERT INTO trades VALUES (?, ?, ?) ON CONFLICT(ref) DO NOTHING", (
            (row["ref"], row["closed_ms"], json.dumps(row)) for row in trades
        ))


def whole_hour(path, bar):
    """Every decision of this account at this moment, for Live's orders: one row that can not be read, or is not what its place says, raises."""
    with closing(sqlite3.connect((path.parent.parent / DB_NAME).resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
        found = db.execute("SELECT decision, payload FROM decisions WHERE account = ? AND bar = ? ORDER BY rowid", (path.stem, bar)).fetchall()
    rows = [json.loads(payload) for _, payload in found]
    if not all(isinstance(row, dict) and row.get("decision_id") == ident and row.get("bar_cutoff_ms") == bar for row, (ident, _) in zip(rows, found)):
        raise ValueError("a decision in Demo's journal is not whole")
    return rows


def read_decisions(path, *, fill=None, start=None, stop=None, strict=False):
    """Read legacy evidence and the indexed journal. Callers reconcile decision IDs."""
    def selected(row):
        bar = row.get("bar_cutoff_ms")
        return ((fill is None or row.get("fill") == fill)
                and (start is None or type(bar) is int and start <= bar < stop))

    database = path.parent.parent / DB_NAME
    if strict:
        yield from _strict_rows(path, database, "decision", "decision_id",
                                "SELECT decision, payload FROM decisions WHERE account = ? ORDER BY bar, rowid",
                                (path.stem,), selected=selected)
        return
    yield from (row for row in read_jsonl(path) if selected(row))
    if not database.exists():
        return
    sql = "SELECT payload FROM decisions WHERE account = ?"
    args = [path.stem]
    if fill is not None:
        sql += " AND fill = ?"
        args.append(fill)
    if start is not None:
        sql += " AND bar >= ? AND bar < ?"
        args.extend((start, stop))
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            for (payload,) in db.execute(sql + " ORDER BY bar, rowid", args):
                yield json.loads(payload)
    except (sqlite3.Error, ValueError):
        log.exception("Compass decision evidence gap in %s", database)


def read_trades(out, *, strict=False):
    """Read experimental closes from the legacy ledger and Compass SQLite journal."""
    out = Path(out)
    if strict:
        yield from _strict_rows(out / "experiment_trades.jsonl", out / DB_NAME, "close", "ref",
                                "SELECT ref, payload FROM trades ORDER BY closed_ms, rowid")
        return
    legacy_refs = set()
    for row in read_jsonl(out / "experiment_trades.jsonl"):
        if row.get("round_decision_id") and isinstance(row.get("ref"), str):
            legacy_refs.add(row["ref"])
        yield row
    database = out / DB_NAME
    if not database.exists():
        return
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            for ref, payload in db.execute("SELECT ref, payload FROM trades ORDER BY closed_ms, rowid"):
                if ref not in legacy_refs:
                    yield json.loads(payload)
    except (sqlite3.Error, ValueError):
        log.exception("Compass close evidence gap in %s", database)
