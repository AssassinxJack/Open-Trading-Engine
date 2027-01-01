"""LOGGER module: append-only audit trail for all six desk modules.

Writes every decision to logs/decisions.jsonl (one JSON object per line) plus a SQLite
copy (logs/desk.sqlite) for the recap. Tracks fees, funding, realised and net P&L, and
drawdown. Credentials never reach disk: known secret values are masked in every string,
and any field whose name looks like a credential (api key, secret, passphrase, OK-ACCESS-*
headers, signatures, tokens) is replaced before writing.

Accepts dataclasses or dicts from the desk modules.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from log_io import append_jsonl, open_append_lock

REDACTED = "***REDACTED***"
COMMIT_ROWS, COMMIT_S = 50, 5.0   # the SQLite copy gets its lines every 50 lines or 5 s, at "stopped" and close
_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|secret|passphrase|password|^sign$|signature|ok-access-|authorization|token)", re.I)


def _now_ms() -> int:
    return int(time.time() * 1000)


class DeskLogger:
    def __init__(self, log_dir: Path | str, secrets: Iterable[str] = (), echo: bool = True):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._secrets = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)
        self._lock = threading.RLock()  # Risk monitor and signal loop log from different threads
        self.echo = echo
        self.jsonl = self.dir / "decisions.jsonl"
        self._append_lock = None
        self._journal_failures = 0
        self._sqlite_error = False
        self._db = sqlite3.connect(str(self.dir / "desk.sqlite"), check_same_thread=False)
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("CREATE TABLE IF NOT EXISTS events (ts_ms INTEGER, module TEXT, event TEXT, "
                         "ref TEXT, data TEXT)")
        self._db.execute("CREATE TABLE IF NOT EXISTS seen_bills (bill_id TEXT PRIMARY KEY)")
        self._db.commit()
        self._rows: List[tuple] = []           # lines not in SQLite yet, and when the last batch went in
        self._flushed = time.monotonic()
        self.fees = 0.0       # signed, OKX convention: negative = paid
        self.funding = 0.0    # signed: + received, - paid
        self.realized = 0.0   # gross realised P&L before fees and funding
        self.equity_peak = 0.0
        self.max_drawdown = 0.0
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []   # each gets every record, as written

    # ---------- redaction ----------
    def add_secret(self, value: str) -> None:
        if value and len(value) >= 4 and value not in self._secrets:
            self._secrets = sorted(set(self._secrets) | {value}, key=len, reverse=True)

    def scrub(self, obj: Any) -> Any:
        if is_dataclass(obj) and not isinstance(obj, type):
            obj = asdict(obj)
        if isinstance(obj, dict):
            return {k: (REDACTED if _SECRET_KEY_RE.search(str(k)) else self.scrub(v)) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.scrub(v) for v in obj]
        if isinstance(obj, str):
            for s in self._secrets:
                obj = obj.replace(s, REDACTED)
            return obj
        return obj

    # ---------- core ----------
    def log(self, module: str, event: str, ref: Optional[str] = None, **data: Any) -> Dict[str, Any]:
        module = module.upper()
        rec = {"ts_ms": _now_ms(), "module": module, "event": event, "ref": ref, **self.scrub(data)}
        line = json.dumps(rec, default=str)
        with self._lock:
            try:
                if self._append_lock is None:
                    self._append_lock = os.fdopen(open_append_lock(self.jsonl), "rb")
                with append_jsonl(self.jsonl, sync=event == "stopped", lock_fd=self._append_lock.fileno()) as fh:
                    fh.write(line + "\n")
            except OSError as error:
                self._journal_failures += 1
                logging.getLogger(__name__).warning("Decision journal append failure %d for %s (%s). "
                                                    "Keeping the record for SQLite.",
                                                    self._journal_failures, self.jsonl, error)
            self._rows.append((rec["ts_ms"], module, event, ref, line))   # a commit per line waited for the disk
            batch_ready = len(self._rows) >= COMMIT_ROWS and not self._sqlite_error
            if batch_ready or time.monotonic() - self._flushed >= COMMIT_S or event == "stopped":
                try:
                    self._flush()
                except sqlite3.Error as error:
                    if not self._sqlite_error:
                        logging.getLogger(__name__).warning("Cannot flush %s (%s). Retrying pending rows.",
                                                            self.dir / "desk.sqlite", error)
                    self._sqlite_error = True
                    self._flushed = time.monotonic()
                else:
                    self._sqlite_error = False
        if self.echo:
            ts = time.strftime("%H:%M:%S", time.localtime(rec["ts_ms"] / 1000))
            body = json.dumps({k: v for k, v in rec.items() if k not in ("ts_ms", "module", "event", "ref")},
                              default=str)
            try:
                print(f"{ts} [{module:<8}] {event} {ref or ''} {body[:220]}", flush=True)
            except OSError:
                pass
        for fn in self.listeners:   # RISK's technical pause; a listener's error never stops the logging
            try:
                fn(rec)
            except Exception:  # noqa: BLE001
                pass
        return rec

    def error(self, module: str, msg: str, **data: Any) -> None:
        self.log(module, "error", message=msg, **data)

    # ---------- typed helpers for the other modules ----------
    def snapshot(self, snap: Any) -> None:                       # SCOUT
        d = snap.summary() if hasattr(snap, "summary") else self.scrub(snap)
        self.log("SCOUT", "snapshot", ref=d.get("snapshot_id"), **d)

    def filter_result(self, res: Any) -> None:                   # FILTER (rejections included)
        d = self.scrub(res)
        self.log("FILTER", "approved" if d.get("approved") else "rejected", ref=d.get("snapshot_id"),
                 reasons=d.get("reasons", []), metrics=d.get("metrics", {}))

    def signal(self, sig: Any) -> None:                          # ANALYST
        d = self.scrub(sig)
        ev = "signal" if d.get("action") in ("LONG", "SHORT") else "no_trade"
        self.log("ANALYST", ev, ref=d.pop("signal_id", None), **d)

    def approval(self, appr: Any) -> None:                       # FILTER / ANALYST / RISK verdicts
        d = self.scrub(appr)
        self.log(d.pop("module", "RUNNER"), "approve" if d.get("approved") else "veto",
                 ref=d.pop("signal_id", None), **d)

    def order(self, action: str, ord_id: Optional[str], cl_ord_id: Optional[str], **data: Any) -> None:
        """EXECUTOR. action: placed / rejected / canceled / duplicate_skipped / skipped_min_size / close_placed."""
        self.log("EXECUTOR", f"order_{action}", ref=ord_id or cl_ord_id, ord_id=ord_id, cl_ord_id=cl_ord_id, **data)

    def fill(self, fr: Any) -> None:                             # EXECUTOR -> RISK fills, partials included
        d = self.scrub(fr)
        st = d.get("state")
        ev = "partial_fill" if st == "partially_filled" else f"fill_{st}"
        self.log("EXECUTOR", ev, ref=d.pop("ord_id", None), **d)

    def stop_change(self, action: str, algo_id: Optional[str], old_px: Optional[float], new_px: Optional[float],
                    reason: str, confirmed: bool, **data: Any) -> None:
        """RISK. action: placed / amended / amend_failed / kept / breached / triggered / reconciled."""
        self.log("RISK", f"stop_{action}", ref=algo_id, old_px=old_px, new_px=new_px,
                 reason=reason, confirmed=confirmed, **data)

    def position_closed(self, inst_id: str, realized_pnl: float, **data: Any) -> None:
        """Gross P&L of a closed position. Fees and funding come from ingest_bills to avoid double counting."""
        self.realized += float(realized_pnl)
        self.log("RISK", "position_closed", ref=inst_id, realized_pnl=realized_pnl, net_pnl=self.net_pnl(), **data)

    def ingest_bills(self, bills: List[Dict[str, Any]]) -> int:
        """Feed raw rows from GET /api/v5/account/bills. Trading fees come from the `fee` field,
        funding from type 8 (`balChg`). Deduped by billId in SQLite, so repeated polls and restarts
        never double count. Returns the number of new bills."""
        new = 0
        with self._lock:
            for b in bills:
                bid = str(b.get("billId") or "")
                if not bid:
                    continue
                cur = self.db.execute("INSERT OR IGNORE INTO seen_bills VALUES (?)", (bid,))
                if cur.rowcount == 0:
                    continue
                new += 1
                if str(b.get("type")) == "8":
                    amt = float(b.get("balChg") or 0)
                    self.funding += amt
                    self.log("LOGGER", "funding", ref=bid, amount=amt, ccy=b.get("ccy"), inst_id=b.get("instId"))
                fee = float(b.get("fee") or 0)
                if fee:
                    self.fees += fee
                    self.log("LOGGER", "fee", ref=bid, fee=fee, ccy=b.get("ccy"), ord_id=b.get("ordId"))
            self.db.commit()
        return new

    def equity(self, equity: float) -> float:
        """Record demo account equity; returns current drawdown fraction from peak."""
        if equity <= 0:
            return 0.0
        self.equity_peak = max(self.equity_peak, equity)
        dd = (self.equity_peak - equity) / self.equity_peak
        self.max_drawdown = max(self.max_drawdown, dd)
        self.log("LOGGER", "equity", equity=equity, peak=self.equity_peak, drawdown=round(dd, 6),
                 max_drawdown=round(self.max_drawdown, 6), net_pnl=self.net_pnl())
        return dd

    def net_pnl(self) -> float:
        return round(self.realized + self.fees + self.funding, 8)

    # ---------- multi-market scanner ----------
    def candidate(self, scan_id: str, inst_id: str, strategy: str, action: str, score: Optional[float],
                  reason: str, qualified: bool, costs: Optional[Dict[str, Any]] = None,
                  reject_codes: Optional[List[str]] = None, rank: Optional[int] = None, **data: Any) -> None:
        """One row of the scanner watchlist. costs (round trip, in bps of notional at the intended size):
        {"fee_bps", "spread_bps", "slippage_bps", "funding_bps", "total_bps", "size_usd"}."""
        self.log("SCANNER", "candidate", ref=f"{scan_id}:{inst_id}:{strategy}", scan_id=scan_id, inst_id=inst_id,
                 strategy=strategy, action=action, score=score, reason=reason, qualified=bool(qualified),
                 costs=costs or {}, reject_codes=reject_codes or [], rank=rank, **data)

    def scan_done(self, scan_id: str, scanned: int, qualified: int, **data: Any) -> None:
        self.log("SCANNER", "scan_done", ref=scan_id, scan_id=scan_id, scanned=scanned, qualified=qualified, **data)

    def strategy_result(self, strategy: str, split: str, trades: int, net_bps_total: float,
                        gross_bps_total: float, cost_bps_total: float, win_rate: Optional[float],
                        max_drawdown_bps: Optional[float], period_start_ms: int, period_end_ms: int,
                        tuned_period: Optional[str] = None, markets: Optional[List[str]] = None,
                        exit_mode: str = "original", **data: Any) -> None:
        """split: "in_sample" (data used for tuning) or "out_of_sample" (data NOT used for tuning).
        The dashboard only ranks strategies on out_of_sample rows."""
        self.log("SCANNER", "strategy_result", ref=f"{strategy}:{exit_mode}:{split}", strategy=strategy,
                 exit_mode=exit_mode, split=split,
                 trades=trades, net_bps_total=net_bps_total, gross_bps_total=gross_bps_total,
                 cost_bps_total=cost_bps_total, win_rate=win_rate, max_drawdown_bps=max_drawdown_bps,
                 period_start_ms=period_start_ms, period_end_ms=period_end_ms, tuned_period=tuned_period,
                 markets=markets or [], **data)

    # ---------- recap ----------
    def recap(self, since_ms: int = 0) -> Dict[str, Any]:
        with self._lock:
            rows = self.db.execute("SELECT module, event, COUNT(*) FROM events WHERE ts_ms >= ? "
                                   "GROUP BY module, event", (since_ms,)).fetchall()
            rej = self.db.execute("SELECT data FROM events WHERE module='FILTER' AND event='rejected' "
                                  "AND ts_ms >= ?", (since_ms,)).fetchall()
        reasons: Dict[str, int] = {}
        for (d,) in rej:
            for r in json.loads(d).get("reasons", []):
                k = str(r).split(":")[0]
                reasons[k] = reasons.get(k, 0) + 1
        return {"counts": {f"{m}.{e}": n for m, e, n in rows}, "rejection_reasons": reasons,
                "realized": self.realized, "fees": self.fees, "funding": self.funding,
                "net_pnl": self.net_pnl(), "max_drawdown": self.max_drawdown}

    @property
    def db(self) -> sqlite3.Connection:
        """The SQLite copy with every line logged so far: whoever reads it gets the waiting lines written first."""
        self._flush()
        return self._db

    def _flush(self) -> None:
        """the waiting lines in one short transaction, so no lock stays on desk.sqlite between batches (another
        writer, such as tools/scan_report.py, never waits for Live)."""
        with self._lock:
            if self._rows:
                with self._db:
                    self._db.executemany("INSERT INTO events VALUES (?,?,?,?,?)", self._rows)
                self._rows = []
            self._flushed = time.monotonic()

    def close(self) -> None:
        with self._lock:
            try:
                self._flush()
            finally:
                self._db.close()
                if self._append_lock is not None:
                    self._append_lock.close()
                    self._append_lock = None
