"""Index trades, signals, and round records in SQLite alongside the source files."""
from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sqlite3
import sys
import threading
import time
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402

VERSION = 2
TIMEOUT_S, RETRIES, PAUSE_S = 2.0, 3, 0.2
# table: (its columns besides "row", the key columns)
TABLES: Dict[str, tuple] = {
    "trades": (("id", "source", "account", "strategy", "coin", "side", "status", "opened_ms", "closed_ms", "net",
                "net_bps"), ("id",)),
    "signal_rows": (("source", "ref", "inst_id", "strategy", "ts_ms"), ("source", "ref", "inst_id", "strategy")),
    "experience": (("id", "source", "closed_ms", "net"), ("id",)),
    "round_results": (("started", "reason", "outcome", "round_key"), ("round_key",)),
    "ledger_rows": (("id", "state"), ("id",)),
    "model_register": (("name", "made"), ("name",)),
}


def path(root: Path = ROOT) -> Path:
    return Path(root) / "data" / "desk.db"


def connect(root: Path = ROOT) -> sqlite3.Connection:
    db = path(root)
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db), timeout=TIMEOUT_S)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        con.execute(f"PRAGMA busy_timeout={int(TIMEOUT_S * 1000)}")
    except sqlite3.Error:
        con.close()
        raise
    return con


def _do(root: Path, job: Callable[[sqlite3.Connection], Any]) -> Any:
    """One transaction, and the connection closed after it (Windows keeps an open file locked)."""
    con = connect(root)
    try:
        with con:
            return job(con)
    finally:
        con.close()


def upgrade(root: Path = ROOT) -> int:
    """Bring the tables up to date without losing saved rows."""
    def job(con):
        con.execute("BEGIN IMMEDIATE")
        old_rounds = list(con.execute("PRAGMA table_info(round_results)"))
        if old_rounds and not any(col[1] == "round_key" for col in old_rounds):
            con.execute("ALTER TABLE round_results RENAME TO round_results_v1")
        else:
            old_rounds = []
        con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        for name, (cols, keys) in TABLES.items():
            con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({', '.join(cols)}, row TEXT, PRIMARY KEY ({', '.join(keys)}))")
        if old_rounds:
            rows = (_round_values(json.loads(row)) for (row,) in con.execute("SELECT row FROM round_results_v1"))
            con.executemany("INSERT OR IGNORE INTO round_results VALUES (?, ?, ?, ?, ?)", rows)
            con.execute("DROP TABLE round_results_v1")
        con.execute("INSERT OR REPLACE INTO meta VALUES ('version', ?)", (str(VERSION),))
    _do(root, job)
    return VERSION


def _say(log: Optional[Callable[[str], None]], text: str) -> None:
    try:
        (log or (lambda s: print(s, flush=True)))(text)
    except Exception:  # noqa: BLE001
        pass


def write(root: Path, table: str, rows: Iterable[Dict[str, Any]], log: Optional[Callable[[str], None]] = None,
          drop: Optional[tuple] = None, *, insert_only: bool = False) -> Optional[int]:
    """Upserts rows (dicts holding at least the table's key columns); drop: (where, args) of rows to delete first, in the
    same transaction (an open position that closed). Returns how many, or None after a failure, which is said once
    through log and never raised. Catch-up inserts leave any rows a writer has saved in the meantime alone."""
    try:
        cols, _keys = TABLES[table]
        if table == "round_results":
            data = [_round_values(row) for row in rows]
        else:
            data = [(*(r.get(c) for c in cols), json.dumps(r, default=str)) for r in rows]
        if not data and not drop:
            return 0

        def job(con):
            if drop:
                con.execute(f"DELETE FROM {table} WHERE {drop[0]}", drop[1])
            conflict = "IGNORE" if insert_only else "REPLACE"
            columns = ", ".join((*cols, "row"))
            placeholders = ", ".join("?" * (len(cols) + 1))
            con.executemany(f"INSERT OR {conflict} INTO {table} ({columns}) VALUES ({placeholders})", data)
        for k in range(RETRIES):
            try:
                _do(root, job)
                return len(data)
            except sqlite3.OperationalError as e:
                if ("no such table" in str(e)
                        or (table == "round_results" and "no column named round_key" in str(e))):
                    try:
                        upgrade(root)
                    except sqlite3.OperationalError:
                        if k == RETRIES - 1:
                            raise
                elif k == RETRIES - 1:
                    raise
                time.sleep(PAUSE_S)
        return None
    except Exception as e:  # noqa: BLE001  the database is a copy for now: the files still hold everything
        _say(log, f"desk.db: {table} not written ({type(e).__name__}: {e})"[:200])
        return None


def _read_rows(root: Path, table: str, where: str = "", args: tuple = ()) -> List[Dict[str, Any]]:
    con = sqlite3.connect(path(root).resolve().as_uri() + "?mode=ro", uri=True, timeout=TIMEOUT_S)
    try:
        got = con.execute(f"SELECT row FROM {table} {('WHERE ' + where) if where else ''}", args)
        rows = [json.loads(row[0]) for row in got]
        if any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"Invalid row in {table}")
        return rows
    finally:
        con.close()


def read(root: Path, table: str, where: str = "", args: tuple = ()) -> List[Dict[str, Any]]:
    """Return the rows' JSON, or [] when the file or table cannot be read."""
    try:
        return _read_rows(root, table, where, args) if path(root).exists() else []
    except Exception:  # noqa: BLE001
        return []


class Writer:
    """A background writer for the bots: put() never waits and never raises; a full queue drops the row (the files
    still hold it)."""

    def __init__(self, root: Path, log: Optional[Callable[[str], None]] = None, size: int = 1000):
        self.root, self.log, self.q = Path(root), log, queue.Queue(maxsize=size)
        self._thread = threading.Thread(target=self._run, name="desk-db", daemon=True)
        self._thread.start()

    def put(self, table: str, rows: List[Dict[str, Any]], drop: Optional[tuple] = None) -> None:
        try:
            self.q.put_nowait((table, rows, drop))
        except Exception:  # noqa: BLE001
            pass

    def _run(self) -> None:
        while True:
            table, rows, drop = self.q.get()
            write(self.root, table, rows, self.log, drop)
            self.q.task_done()

    def flush(self, timeout: float = 5.0) -> None:
        """Waits until the queue is empty (tests, and a bot stopping)."""
        end = time.time() + timeout
        while self.q.unfinished_tasks and time.time() < end:
            time.sleep(0.01)


# ---------- the rows, from what the bots and tools already have ----------
def live_trade_rows(view: Dict[str, Any]) -> List[Dict[str, Any]]:
    """trades rows from closed_trades.json's view: the bot's closed trades, and the open positions."""
    out = []
    for t in view.get("rows") or []:
        if t.get("by_bot") and t.get("open_ms"):
            closed = bool(t.get("fully_closed") and t.get("close_ms"))
            out.append({**t, "id": f"live:{t.get('inst_id')}:{t['open_ms']}:{t.get('close_ms')}" if closed
                        else f"live-open:{t.get('inst_id')}:{t['open_ms']}", "source": "live", "account": "Live",
                        "coin": str(t.get("inst_id") or "").split("-")[0], "side": t.get("direction"),
                        "status": "closed" if closed else "partial", "opened_ms": t["open_ms"],
                        "closed_ms": t.get("close_ms"), "net": t.get("net")})
    for p in view.get("unrealized") or []:
        out.append({**p, "id": f"live-open:{p.get('inst_id')}", "source": "live", "account": "Live",
                    "coin": str(p.get("inst_id") or "").split("-")[0], "status": "open", "net": p.get("upl")})
    return out


def paper_trade_row(t: Dict[str, Any], status: str = "closed") -> Dict[str, Any]:
    """One paper trade (paper_lab's closed trade or open position) as a trades row."""
    opened, closed = t.get("opened_ms"), t.get("closed_ms")
    notional = t.get("notional")
    net = t.get("net_after_funding", t.get("net"))
    return {**{k: v for k, v in t.items() if k != "inputs"}, "source": "paper",
            "id": f"paper:{t.get('account')}:{t.get('inst')}:{opened}:{closed}" if status == "closed"
            else f"paper-open:{t.get('account')}:{t.get('inst')}:{opened}",
            "status": status, "net": net, "net_bps": round(net / notional * 1e4, 2) if net is not None and notional else None}


def signal_row(line: Dict[str, Any], source: str) -> Dict[str, Any]:
    return {**line, "source": source, "ref": str(line.get("ref")), "strategy": line.get("strategy") or ""}


def round_row(line: Dict[str, Any]) -> Dict[str, Any]:
    return {**line, "started": line.get("started_s", line.get("started")), "reason": line.get("reason") or ""}


def _round_key(row: Dict[str, Any]) -> str:
    if row.get("finish_id"):
        return f"id:{row['finish_id']}"
    payload = round_row(row)
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return "legacy:" + hashlib.sha256(encoded).hexdigest()


def _round_values(row: Dict[str, Any]) -> tuple:
    normalized = round_row(row)
    return normalized["started"], normalized["reason"], row.get("outcome"), _round_key(row), json.dumps(row)


def read_round_results(root: Path) -> List[Dict[str, Any]]:
    """Read complete round history, merging legacy records and preferring committed SQLite rows."""
    merged = {}
    try:
        for row in read_jsonl(Path(root) / "logs" / "training" / "rounds.jsonl"):
            merged[_round_key(row)] = row
    except OSError:
        pass
    merged.update((_round_key(row), row) for row in read(root, "round_results"))

    def order(row):
        finished, started = row.get("finished_s"), row.get("started_s", row.get("started"))
        return tuple(v if isinstance(v, (int, float)) else 0 for v in (finished, started))

    return sorted(merged.values(), key=order)


# ---------- migration and the check ----------
def _lines(f: Path, word: str = "") -> Iterable[Dict[str, Any]]:
    yield from read_jsonl(f, containing=(word,) if word else ())


def _json(f: Path) -> Dict[str, Any]:
    try:
        return json.loads(Path(f).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def from_files(root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Every table's rows from legacy files and the experimental close journal."""
    from engine.demo.compass_journal import read_trades

    root = Path(root)
    lab, live, train = root / "logs" / "paper_lab", root / "logs" / "live", root / "logs" / "training"
    paper = [paper_trade_row(t) for t in chain(_lines(lab / "trades.jsonl"), read_trades(lab))
             if isinstance(t, dict) and {"account", "opened_ms", "closed_ms", "net"} <= t.keys()]
    for a in _json(lab / "lab.json").get("accounts") or []:
        paper += [paper_trade_row({**p, "account": a["name"]}, "open") for p in a.get("positions") or []]
    return {"trades": live_trade_rows(_json(live / "closed_trades.json")) + paper,
            "signal_rows": [signal_row(r, "live") for r in _lines(live / "decisions.jsonl", '"signal_row"')
                            if r.get("event") == "signal_row"]
            + [signal_row(r, "paper") for r in _lines(lab / "signal_rows.jsonl")],
            "experience": [t for t in _lines(root / "data" / "experience" / "trades.jsonl") if t.get("id")],
            "round_results": list(_lines(train / "rounds.jsonl")),
            "ledger_rows": [r for r in _json(train / "ledger.json").get("rows") or [] if isinstance(r, dict) and r.get("id")],
            "model_register": [m for m in _json(root / "models" / "register.json").get("models") or []
                               if isinstance(m, dict) and m.get("name")]}


def migrate(root: Path = ROOT) -> Dict[str, Optional[int]]:
    """Loads today's files once; again changes nothing that is the same (every key is upserted). Marks the database
    as migrated (meta "migrated") when every table was written."""
    upgrade(root)
    got = {table: write(root, table, rows, insert_only=table == "round_results")
           for table, rows in from_files(root).items()}
    if None not in got.values():
        _do(root, lambda con: con.execute("INSERT OR REPLACE INTO meta VALUES ('migrated', ?)",
                                          (time.strftime("%Y-%m-%d %H:%M"),)))
    return got


def meta(root: Path = ROOT) -> Dict[str, str]:
    """The database's version and when it was migrated; {} without a database."""
    if not path(root).exists():
        return {}
    try:
        con = sqlite3.connect(f"file:{path(root)}?mode=ro", uri=True, timeout=TIMEOUT_S)
        try:
            return dict(con.execute("SELECT key, value FROM meta").fetchall())
        finally:
            con.close()
    except Exception:  # noqa: BLE001
        return {}


def rows_or_file(root: Path, table: str, file_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Use the database's current rows only when it holds all current IDs. Keep saved history available without a file."""
    got = read(root, table)
    if not file_rows:
        return got
    current, stored = _by_id(table, file_rows), _by_id(table, got)
    return [stored[row_id] for row_id in current] if current.keys() <= stored.keys() else file_rows


def _by_id(table: str, rows: Iterable[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    if table == "round_results":
        return {_round_key(row): row for row in rows}
    cols = TABLES[table][1]
    return {tuple(r.get(c) for c in cols): r for r in rows}


def _net(row):
    value = row.get("net_after_funding", row.get("net"))
    return round(value, 6) if isinstance(value, (int, float)) else None


def _audit_rows(table, rows):
    if table == "round_results":
        return {_round_key(row): round_row(row) for row in rows}
    if table == "trades":  # Open positions are marked continuously; previous closed records stay fixed.
        rows = (r for r in rows if r.get("status") == "closed")
    return _by_id(table, rows)


def _sums(rows):
    return {"n": len(rows), "net": round(sum(_net(r) or 0.0 for r in rows.values()), 6)}


def check(root: Path = ROOT, *, catch_up: bool = False) -> Dict[str, Any]:
    """Check every current ID. The daily check inserts missing rows, retaining history and reporting conflicts."""
    out: Dict[str, Any] = {"made": time.strftime("%Y-%m-%d %H:%M"), "db": path(root).exists(), "tables": {}}
    for table, rows in from_files(root).items():
        files = _audit_rows(table, rows)
        db, restored, unreadable = {}, 0, False
        try:
            db = _audit_rows(table, _read_rows(root, table))
            missing = files.keys() - db.keys()
            if catch_up and missing:
                write(root, table, (files[row_id] for row_id in missing), insert_only=True)
                db = _audit_rows(table, _read_rows(root, table))
                restored = len(missing & db.keys())
        except (OSError, sqlite3.Error, ValueError, TypeError):
            unreadable = True
        shared = files.keys() & db.keys()
        different = sum((_net(files[k]) != _net(db[k]) if table == "trades" else files[k] != db[k]) for k in shared)
        missing = len(files.keys() - db.keys())
        out["tables"][table] = {"files": _sums(files), "db": _sums(db), "missing": missing, "different": different,
                                "retained": len(db.keys() - files.keys()), "caught_up": restored,
                                "unreadable": unreadable, "same": not (missing or different or unreadable)}
    out["same"] = out["db"] and all(t["same"] for t in out["tables"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the desk's one database (data/desk.db).")
    ap.add_argument("--root", type=Path, default=ROOT)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--upgrade", action="store_true")
    what.add_argument("--migrate", action="store_true")
    what.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.upgrade:
        print(f"desk.db ready, version {upgrade(a.root)}: {path(a.root)}", flush=True)
    elif a.migrate:
        got = migrate(a.root)
        print("desk.db loaded from the files: " + ", ".join(f"{k} {v}" for k, v in got.items()), flush=True)
    else:
        got = check(a.root)
        (Path(a.root) / "logs" / "training").mkdir(parents=True, exist_ok=True)
        atomic_write((Path(a.root) / "logs" / "training" / "desk_db_check.json"), json.dumps(got, indent=1))
        print("desk.db matches the files" if got["same"] else "desk.db differs from the files: " + ", ".join(
            f"{k} files {v['files']} db {v['db']}" for k, v in got["tables"].items() if not v["same"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
