"""Compare matching Live and mirrored Demo decisions and fills to measure execution differences."""
from __future__ import annotations

import statistics
from pathlib import Path

from log_io import jsonl_records
from typing import Any, Dict, List, Optional, Tuple

JOIN_MS = 60_000    # a mirror trade belongs to Live's closed trade of the same coin and side opened within a minute
WEEK_MS = 7 * 86_400_000
WEEKS = 8           # Require distinct 7-day blocks before a range may say more than "inconclusive"
KEEP = 500          # pairs shown in the table; coverage and the verdict use every pair
STORE = 20_000      # mirror trades the lab keeps: years at Live's pace (shortcut: a cap, not a file of its own;
                    # move them to their own file if Live ever trades thousands a month)
WAIT_MS = 300_000   # an entry whose coin has no price after this long is given up (said in the table)


def read_new(path: Path, pos: Optional[int]) -> Tuple[List[Dict[str, Any]], int]:
    """Live's log lines after byte pos (the first look starts at the end: only decisions from then on), and the new pos.
    A shorter file than pos (a new log) is read from its start; a half-written last line waits for the next look."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return [], pos or 0
    if pos is None:
        return [], size
    if size < pos:
        pos = 0
    with open(path, "rb") as fh:
        fh.seek(pos)
        data = fh.read(size - pos)
    cut = data.rfind(b"\n") + 1
    return list(jsonl_records(data[:cut].split(b"\n"), path)), pos + cut


def feed(state: Dict[str, Any], events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Live's events in, the mirror's intents out: {"do": "open", inst, side, share, live_px, live_notional, signal_id,
    ts} once Live's entry filled (its approval named the coin, its order the size), and {"do": "close", inst, ts,
    closed_by} once Live's position on that coin went flat."""
    seen, orders, out = state.setdefault("approved", {}), state.setdefault("orders", {}), []
    for e in events:
        what, sid = (e.get("module"), e.get("event")), e.get("signal_id")
        if what == ("RISK", "approve") and sid and e.get("inst_id"):
            seen[sid] = {"inst": e["inst_id"], "action": e.get("action")}
        elif what == ("EXECUTOR", "order_placed") and sid:
            orders[sid] = {"side": e.get("pos_side") or ("long" if e.get("side") == "buy" else "short"),
                           "notional": float(e.get("gross_value") or 0), "equity": float(e.get("equity") or 0),
                           "entry_order_id": e.get("ord_id")}
        elif what == ("EXECUTOR", "fill_filled") and sid in orders and (e.get("final") or e.get("state") == "filled"):
            o, a = orders.pop(sid), seen.pop(sid, {})
            inst = e.get("inst_id") or a.get("inst")
            if inst and o["equity"] > 0 and o["notional"] > 0:
                out.append({"do": "open", "inst": inst, "side": o["side"], "share": o["notional"] / o["equity"],
                            "live_px": float(e.get("avg_px") or 0), "live_notional": o["notional"], "signal_id": sid,
                            "ts": int(e.get("ts_ms") or 0)})
                # DeskLogger.fill stores the exchange order ID in ref. The signal ID alone cannot prove this join.
                if o.get("entry_order_id") and o["entry_order_id"] == e.get("ref"):
                    out[-1]["entry_order_id"] = o["entry_order_id"]
        elif what == ("RISK", "position_flat") and e.get("inst_id"):
            out.append({"do": "close", "inst": e["inst_id"], "ts": int(e.get("ts_ms") or 0), "closed_by": e.get("closed_by")})
    for d in (seen, orders):   # decisions that never filled: only the newest few hundred are kept
        for k in list(d)[:-300]:
            d.pop(k)
    return out


def bps(x: Optional[float], notional: Optional[float]) -> Optional[float]:
    return round(float(x) / float(notional) * 1e4, 2) if x is not None and notional else None


def _at(m: Dict[str, Any]) -> int:
    """When Live's entry of this mirror trade filled (the paper open can be minutes later, while a price is missing)."""
    return int(m.get("live_ms") or m["opened_ms"])


def _bots(t: Dict[str, Any]) -> bool:
    """A Live close the mirror can have: the bot's own, closed whole (a hand-made trade has no mirror). Live's writer
    (trade_history.py) always says both; a row that does not say so counts as neither."""
    return t.get("fully_closed") is True and t.get("by_bot") is True


def match(m: Dict[str, Any], live: List[Dict[str, Any]], taken=(), places=None) -> Optional[int]:
    """The place in `live` of the bot's closed Live trade of the same coin and side opened nearest Live's fill of the
    mirror trade, within JOIN_MS and not taken by another mirror trade yet; None without one. places: the places to look
    at (table() passes those of the same coin, so a long history stays quick)."""
    near = [k for k in (range(len(live)) if places is None else places) if k not in taken
            and (t := live[k]).get("inst_id") == m["inst"] and _bots(t)
            and t.get("direction") == m["side"] and abs(int(t.get("open_ms") or 0) - _at(m)) <= JOIN_MS]
    return min(near, key=lambda k: abs(int(live[k].get("open_ms") or 0) - _at(m))) if near else None


def pair(m: Dict[str, Any], t: Dict[str, Any], *, use_recorded_funding: bool = False) -> Dict[str, Any]:
    """Separate costs in bps. A cost-complete Mirror row already includes its recorded funding in net."""
    sign = 1 if m["side"] == "long" else -1
    move = sign * (float(t.get("exit_px") or 0) - float(t.get("entry_px") or 0))
    ln = abs(t["gross"] / move * float(t["entry_px"])) if t.get("gross") and move else m.get("live_notional")   # as filled
    mn = m["notional"]
    row = {"inst": m["inst"], "side": m["side"], "opened_ms": int(t.get("open_ms") or 0), "closed_ms": t.get("close_ms"),
           "live_entry": t.get("entry_px"), "mirror_entry": m["entry"], "live_exit": t.get("exit_px"), "mirror_exit": m["exit"],
           "entry_gap_bps": round(-sign * (m["entry"] / float(t["entry_px"]) - 1) * 1e4, 2) if t.get("entry_px") else None,
           "exit_gap_bps": round(sign * (m["exit"] / float(t["exit_px"]) - 1) * 1e4, 2) if t.get("exit_px") else None,
           "live_fees_bps": bps(t.get("fees"), ln), "mirror_fees_bps": bps(m.get("fees"), mn),
           "live_funding_bps": bps(t.get("funding"), ln), "live_net_bps": bps(t.get("net"), ln)}
    net = bps(m.get("net"), mn)
    if use_recorded_funding:
        row["mirror_funding_bps"] = bps(m["funding"], mn)
        row["mirror_net_bps"] = net
    else:
        row["mirror_funding_bps"] = row["live_funding_bps"] or 0.0   # legacy Mirror: transfer Live's funding rate
        row["mirror_net_bps"] = None if net is None else round(net + row["mirror_funding_bps"], 2)
    if row["live_net_bps"] is not None and row["mirror_net_bps"] is not None:
        row["gap_bps"] = round(row["mirror_net_bps"] - row["live_net_bps"], 2)
    return row


def verdict(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare the gap with zero using the 7-day block range (bootstrap.chance), the distinct weeks, and the label:
    credible positive (paper better than Live: the whole range above zero), credible negative (the whole range at or
    below zero), each on at least WEEKS weeks; otherwise inconclusive, with why."""
    got = [(int(r["opened_ms"]), r["gap_bps"]) for r in rows if r.get("gap_bps") is not None]
    if not got:
        return {"n": 0, "weeks": 0, "low": None, "high": None, "label": "inconclusive", "why": "no pair yet"}
    import bootstrap
    c = bootstrap.chance([t for t, _g in got], [g for _t, g in got], drawdown=False, block_days=7)
    weeks = len({t // WEEK_MS for t, _g in got})
    if weeks < WEEKS:
        label, why = "inconclusive", f"{weeks} of {WEEKS} weeks"
    elif c["low"] > 0:
        label, why = "credible positive", "paper looks better than Live gets"
    elif c["high"] <= 0:
        label, why = "credible negative", "paper looks worse than Live gets"
    else:
        label, why = "inconclusive", "the range includes zero"
    one = weeks < 2   # A single block's draws are that block: the "range" would only repeat the mean
    return {"n": len(got), "weeks": weeks, "low": None if one else c["low"], "high": None if one else c["high"],
            "label": label, "why": why}


def table(mirrored: List[Dict[str, Any]], live: List[Dict[str, Any]], since_ms: int) -> Dict[str, Any]:
    """The pairs table and its summary: how many of Live's closed trades since the mirror began found their mirror (each
    Live close once), the mean and median gap, its verdict, and the mean of each part."""
    taken, rows, by_coin = set(), [], {}
    for k, t in enumerate(live):
        by_coin.setdefault(t.get("inst_id"), []).append(k)
    for m in sorted(mirrored, key=_at):   # every kept mirror trade: coverage and the verdict are over all of them
        k = match(m, live, taken, by_coin.get(m["inst"], []))
        if k is not None:
            taken.add(k)
            rows.append(pair(m, live[k]))
    live_since = [t for t in live if int(t.get("open_ms") or 0) >= since_ms and _bots(t)]
    gaps = [r["gap_bps"] for r in rows if r.get("gap_bps") is not None]
    part = lambda k: round(statistics.mean(v), 2) if (v := [r[k] for r in rows if r.get(k) is not None]) else None  # noqa: E731
    return {"since_ms": since_ms, "live_closed": len(live_since), "paired": len(rows),
            "coverage": round(min(1.0, len(rows) / len(live_since)), 3) if live_since else None,
            "gap_mean_bps": round(statistics.mean(gaps), 2) if gaps else None,
            "gap_median_bps": round(statistics.median(gaps), 2) if gaps else None,
            "gap": verdict(rows),
            "parts": {k: part(k) for k in ("entry_gap_bps", "exit_gap_bps", "live_fees_bps", "mirror_fees_bps",
                                            "live_funding_bps", "mirror_funding_bps", "live_net_bps", "mirror_net_bps")},
            "pairs": rows[-KEEP:]}


def said(t: Dict[str, Any]) -> str:
    """One plain line for the dashboard."""
    if not t.get("paired"):
        return f"no pair yet: {t.get('live_closed') or 0} Live trades closed since it began"
    g = t.get("gap") or {}
    rng = f", 7-day range {g['low']:+.1f} to {g['high']:+.1f}" if g.get("low") is not None else ""
    return (f"{t['paired']} of {t['live_closed']} Live trades mirrored; paper minus Live {t['gap_mean_bps']:+.1f} bps a "
            f"trade{rng}: {g.get('label', 'inconclusive')} ({g.get('why', 'no pair yet')})")
