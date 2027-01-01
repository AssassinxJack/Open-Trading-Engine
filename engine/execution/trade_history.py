"""LOGGER: realised P&L per closed trade from OKX Position History, linked to the bot through fills.

Read-only. Endpoints (https://my.okx.com/docs-v5/en/):
  GET /api/v5/account/positions-history   one row per position lifecycle (instId + posId + cTime)
  GET /api/v5/trade/fills-history         fills of the last 3 months (clOrdId, tag, ordId, side)
  GET /api/v5/trade/order                 only for a closing fill we cannot attribute yet: tells
                                          whether it came from the desk's stop (algoClOrdId rskstop...)
  GET /api/v5/account/positions           open positions, unrealised P&L (kept separate)

Accounting rules:
  * Net result = OKX's `realizedPnl` (it already includes fees and funding, so they are never
    added again). Gross = `pnl`, trading costs = `fee`, funding = `fundingFee`, shown for reference.
  * Partial closes and several fills: OKX updates the same position row as it closes. Rows are keyed
    by (instId, posId, cTime) and only the newest version (largest uTime / closeTotalPos) is kept, so
    re-reading history, a restart or a backfill never counts a position twice. Fills are keyed by
    (instId, tradeId).
  * A position belongs to the bot when one of its opening fills has the desk's clOrdId prefix
    ("ex"), tag "sixroledesk", or an ordId the desk logged. If it was closed by any fill that is not
    the desk's (not rskclose..., not the desk's stop, not a desk ordId) it is "Closed manually".
  * Missing numbers are None and shown as "Not available".
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from log_io import read_jsonl
from state import atomic_write, read_json_object

ENTRY_PREFIX, CLOSE_PREFIX, STOP_PREFIX, TP_PREFIX, BOT_TAG = "ex", "rskclose", "rskstop", "rsktp", "sixroledesk"
CLOSED_TYPES = {"2": "closed", "3": "liquidated", "4": "partly_liquidated", "5": "adl"}
NA = "Not available"
INST_TYPES = ("FUTURES", "SWAP")


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def pos_key(r: Dict[str, Any]) -> str:
    return f"{r.get('instId')}|{r.get('posId')}|{r.get('cTime')}"


def fill_key(r: Dict[str, Any]) -> str:
    return f"{r.get('instId')}|{r.get('tradeId') or r.get('billId')}"


def _newer(a: Optional[Dict[str, Any]], b: Dict[str, Any]) -> bool:
    """True if b is a newer (or equal) version of the same position row than a."""
    if a is None:
        return True
    ua, ub = _i(a.get("uTime")), _i(b.get("uTime"))
    if ub != ua:
        return ub > ua
    return (_f(b.get("closeTotalPos")) or 0) >= (_f(a.get("closeTotalPos")) or 0)


# ---------------------------------------------------------------------------------------- cache
class TradeCache:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.data: Dict[str, Any] = {"positions": {}, "fills": {}, "orders": {}, "synced_ms": 0, "oldest_ms": None}
        self.data.update(read_json_object(self.path, default={}))

    def merge_positions(self, rows: Iterable[Dict[str, Any]]) -> int:
        n = 0
        for r in rows or []:
            k = pos_key(r)
            if _newer(self.data["positions"].get(k), r):
                self.data["positions"][k] = r
                n += 1
        return n

    def merge_fills(self, rows: Iterable[Dict[str, Any]]) -> int:
        n = 0
        for r in rows or []:
            k = fill_key(r)
            if k not in self.data["fills"]:
                n += 1
            self.data["fills"][k] = r
        return n

    def save(self) -> None:
        atomic_write(self.path, json.dumps(self.data, separators=(",", ":")))


# ---------------------------------------------------------------------------------------- sync
def _paged(client, path: str, params: Dict[str, Any], cursor_field: str, stop_before_ms: int,
           ts_field: str, max_pages: int = 50) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    after = None
    for _ in range(max_pages):
        p = dict(params, limit="100")
        if after:
            p["after"] = after
        rows = client.get(path, p, auth=True) or []
        out.extend(rows)
        if len(rows) < 100:
            break
        after = rows[-1].get(cursor_field)
        if not after or _i(rows[-1].get(ts_field)) < stop_before_ms:
            break
    return out


def sync(client, cache: TradeCache, history_days: int = 90, overlap_ms: int = 86_400_000,
         now_ms: Optional[int] = None) -> Dict[str, int]:
    """Fetch new and updated positions and fills; safe to call any number of times."""
    now = now_ms or int(time.time() * 1000)
    horizon = now - history_days * 86_400_000
    first = not cache.data.get("synced_ms")
    stop = horizon if first else max(horizon, int(cache.data["synced_ms"]) - overlap_ms)
    np_, nf = 0, 0
    for it in INST_TYPES:
        np_ += cache.merge_positions(_paged(client, "/api/v5/account/positions-history", {"instType": it},
                                            "uTime", stop, "uTime"))
        nf += cache.merge_fills(_paged(client, "/api/v5/trade/fills-history", {"instType": it},
                                       "billId", stop, "ts"))
    cache.data["synced_ms"] = now
    cache.data["oldest_ms"] = min([v for v in (cache.data.get("oldest_ms"), stop) if v] or [stop])
    return {"positions_updated": np_, "fills_new": nf}


def closing_ords_to_check(cache: TradeCache, bot: "BotIds") -> List[tuple]:
    """(instId, ordId) of closing fills of bot-opened positions that fills alone cannot attribute."""
    fills, orders, out = list(cache.data["fills"].values()), cache.data.get("orders") or {}, set()
    for r in cache.data["positions"].values():
        opening, closing = _fills_for(fills, r)
        if not any(bot.is_bot_fill(f, orders) for f in opening):
            continue
        for f in closing:
            oid = str(f.get("ordId") or "")
            if oid and oid not in orders and not bot.is_bot_fill(f, orders):
                out.add((f.get("instId"), oid))
    return sorted(out)


def resolve_close_orders(client, cache: TradeCache, bot: "BotIds", limit: int = 40) -> int:
    """Look up closing orders of bot positions (e.g. a triggered desk stop has algoClOrdId rskstop...)."""
    n = 0
    for inst, oid in closing_ords_to_check(cache, bot)[:limit]:
        try:
            rows = client.get("/api/v5/trade/order", {"instId": inst, "ordId": oid}, auth=True) or []
            o = rows[0] if rows else {}
            cache.data["orders"][oid] = {k: o.get(k) for k in ("algoId", "algoClOrdId", "clOrdId", "tag", "source")}
            n += 1
        except Exception:  # noqa: BLE001  unknown stays unattributed -> counted as manual
            cache.data["orders"][oid] = {}
    return n


# ---------------------------------------------------------------------------------------- attribution
class BotIds:
    """Everything that identifies the desk's own orders: id prefixes, tag, and ids from its logs."""

    def __init__(self, ord_ids: Iterable[str] = (), algo_ids: Iterable[str] = (),
                 flats: Iterable[Dict[str, Any]] = ()):
        self.ord_ids: Set[str] = {str(x) for x in ord_ids if x}
        self.algo_ids: Set[str] = {str(x) for x in algo_ids if x}
        # Risk's position_flat events: closed_by = risk_close | stop_triggered | manual_or_external
        self.flats: List[Dict[str, Any]] = [f for f in flats if f.get("closed_by")]

    def risk_flat(self, r: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Risk's own position_flat line of this position (matched on open time, then instrument)."""
        c = _i(r.get("cTime"))
        for f in self.flats:
            if f.get("inst_id") and r.get("instId") and f["inst_id"] != r.get("instId"):
                continue
            if f.get("opened_ms") and abs(_i(f["opened_ms"]) - c) <= 5_000:
                return f
        return None

    def risk_closed_by(self, r: Dict[str, Any]) -> Optional[str]:
        """Risk's own record of who closed this position: bot or manual."""
        f = self.risk_flat(r) or {}
        return {"risk_close": "bot", "stop_triggered": "bot", "tp_triggered": "bot",
                "manual_or_external": "manual"}.get(str(f.get("closed_by")))

    @classmethod
    def from_log(cls, jsonl: Path | str) -> "BotIds":
        ords, algos, flats = set(), set(), []
        p = Path(jsonl)
        for e in read_jsonl(p, containing=('"ord_id"', '"algo_id"', '"closed_by"')):
            if e.get("module") not in ("EXECUTOR", "RISK"):
                continue
            if e.get("event") == "position_flat" and e.get("closed_by"):
                flats.append(e)
                if e.get("stop_algo_id"):
                    algos.add(str(e["stop_algo_id"]))
            for k in ("ord_id", "entry_ord_id", "close_ord_id"):
                if e.get(k):
                    ords.add(str(e[k]))
            if e.get("algo_id"):
                algos.add(str(e["algo_id"]))
        return cls(ords, algos, flats)

    def is_bot_fill(self, f: Dict[str, Any], orders: Optional[Dict[str, Any]] = None) -> bool:
        cl, tag, oid = str(f.get("clOrdId") or ""), str(f.get("tag") or ""), str(f.get("ordId") or "")
        if tag == BOT_TAG or cl.startswith((ENTRY_PREFIX, CLOSE_PREFIX)) or oid in self.ord_ids:
            return True
        o = (orders or {}).get(oid) or {}
        return str(o.get("algoClOrdId") or "").startswith((STOP_PREFIX, TP_PREFIX)) \
            or str(o.get("algoId") or "") in self.algo_ids \
            or str(o.get("tag") or "") == BOT_TAG


def exit_reason(flat: Optional[Dict[str, Any]], closed_by: str) -> str:
    """Why the trade closed, in a few words: stop, take profit, time exit, stop breached (the bot closed past the
    stop), no stop placed, closed by the bot, manual, liquidation, adl or unknown. From Risk's position_flat line
    (closed_by, and for its own close order the reason it gave); without that line, from who closed it."""
    by = str((flat or {}).get("closed_by") or "")
    why = str((flat or {}).get("close_reason") or "")
    if closed_by in ("liquidation", "adl"):
        return closed_by
    if by == "stop_triggered":
        return "stop"
    if by == "tp_triggered":
        return "take profit"
    if by == "risk_close":
        for start, said in (("time exit", "time exit"), ("take profit", "take profit"), ("mark", "stop breached"),
                            ("no stop", "no stop placed")):
            if why.startswith(start):
                return said
        return "closed by the bot"
    if by == "manual_or_external" or closed_by == "manual":
        return "manual"
    return "closed by the bot" if closed_by == "bot" else "unknown"


def _side_open(direction: str) -> str:
    return "buy" if direction == "long" else "sell"


def _fills_for(fills: List[Dict[str, Any]], r: Dict[str, Any]) -> tuple[list, list]:
    inst, c, u = r.get("instId"), _i(r.get("cTime")), _i(r.get("uTime"))
    d = (r.get("direction") or r.get("posSide") or "").lower()
    side_open = _side_open(d)
    mine = [f for f in fills if f.get("instId") == inst and c - 5_000 <= _i(f.get("ts") or f.get("fillTime")) <= u + 5_000]
    opening = [f for f in mine if f.get("side") == side_open and _i(f.get("ts")) <= u]
    # opening fills must start at the position's creation time
    opening = [f for f in opening if _i(f.get("ts")) <= c + 5_000] or opening[:1]
    closing = [f for f in mine if f.get("side") and f.get("side") != side_open]
    return opening, closing


def closed_trades(cache: TradeCache, bot: BotIds, open_positions: Optional[List[Dict[str, Any]]] = None
                  ) -> Dict[str, Any]:
    fills = list(cache.data["fills"].values())
    orders = cache.data.get("orders") or {}
    rows: List[Dict[str, Any]] = []
    for r in cache.data["positions"].values():
        t = str(r.get("type") or "")
        d = (r.get("direction") or r.get("posSide") or "").lower()
        opening, closing = _fills_for(fills, r)
        by_bot = any(bot.is_bot_fill(f, orders) for f in opening)
        if t in ("3", "4"):
            closed_by = "liquidation"
        elif t == "5":
            closed_by = "adl"
        elif bot.risk_closed_by(r):
            closed_by = bot.risk_closed_by(r)
        elif not closing:
            closed_by = "unknown"
        elif all(bot.is_bot_fill(f, orders) for f in closing):
            closed_by = "bot"
        else:
            closed_by = "manual"
        label = {"bot": "Closed by bot", "manual": "Closed manually", "liquidation": "Liquidated",
                 "adl": "ADL", "unknown": "Closed (source unknown)"}[closed_by]
        if t == "1":
            label = "Partly closed" + (" (manually)" if closed_by == "manual" else "")
        flat = bot.risk_flat(r)
        rows.append({
            "key": pos_key(r), "inst_id": r.get("instId"), "direction": d or None,
            "open_ms": _i(r.get("cTime")) or None, "close_ms": _i(r.get("uTime")) or None,
            "entry_px": _f(r.get("openAvgPx")), "exit_px": _f(r.get("closeAvgPx")),
            "size": _f(r.get("closeTotalPos")), "max_size": _f(r.get("openMaxPos")),
            "gross": _f(r.get("pnl")), "fees": _f(r.get("fee")), "funding": _f(r.get("fundingFee")),
            "liq_penalty": _f(r.get("liqPenalty")), "net": _f(r.get("realizedPnl")),
            "ccy": r.get("ccy") or None, "fully_closed": t in CLOSED_TYPES, "by_bot": by_bot,
            "closed_by": closed_by, "label": label, "fills_open": len(opening), "fills_close": len(closing),
            "exit_reason": exit_reason(flat, closed_by),
            "stop_px": _f((flat or {}).get("previous_stop")),   # the stop's trigger price when it closed
        })
    rows.sort(key=lambda x: x["close_ms"] or 0, reverse=True)
    totals: Dict[str, Dict[str, Any]] = {}
    for x in rows:
        if not x["by_bot"]:
            continue
        ccy = x["ccy"] or "?"
        t = totals.setdefault(ccy, {"ccy": ccy, "net_closed": 0.0, "trades_closed": 0, "net_partial": 0.0,
                                    "trades_partial": 0, "missing": 0})
        if x["net"] is None:
            t["missing"] += 1
        elif x["fully_closed"]:
            t["net_closed"] += x["net"]
            t["trades_closed"] += 1
        else:
            t["net_partial"] += x["net"]
            t["trades_partial"] += 1
    unreal = []
    for p in open_positions or []:
        if _f(p.get("pos")):
            unreal.append({"inst_id": p.get("instId"), "pos": _f(p.get("pos")), "avg_px": _f(p.get("avgPx")),
                           "mark_px": _f(p.get("markPx")), "upl": _f(p.get("upl")), "ccy": p.get("ccy") or None})
    return {"rows": rows, "totals": list(totals.values()), "unrealized": unreal,
            "synced_ms": cache.data.get("synced_ms"), "oldest_ms": cache.data.get("oldest_ms"), "na": NA}


def refresh(client, log_dir: Path | str, history_days: int = 90) -> Dict[str, Any]:
    """One full read-only refresh: sync, attribute, write closed_trades.json for the dashboard."""
    log_dir = Path(log_dir)
    cache = TradeCache(log_dir / "trades_cache.json")
    stats = sync(client, cache, history_days)
    bot = BotIds.from_log(log_dir / "decisions.jsonl")
    resolve_close_orders(client, cache, bot)
    cache.save()
    try:
        open_pos = [p for it in INST_TYPES for p in (client.get("/api/v5/account/positions", {"instType": it},
                                                                auth=True) or [])]
    except Exception:  # noqa: BLE001
        open_pos = None
    view = closed_trades(cache, bot, open_pos)
    view["sync"] = stats
    view["unrealized_available"] = open_pos is not None
    out = log_dir / "closed_trades.json"
    atomic_write(out, json.dumps(view, default=str))
    return view
