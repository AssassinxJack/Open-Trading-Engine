"""Read-only activity layer: what the six bots (Scout, Filter, Analyst, Executor, Risk, Logger) did, for the engine map.

Derived from Logger's audit trail (logs/decisions.jsonl) for the current run (since the last
RUNNER.start). build_activity gives:
  handoffs          recent module-to-module handoffs, newest last, each with a stable id
  stats             one useful number per bot (snapshots checked, passed/rejected,...)
  recent_by_module  last events per bot
with_steps adds module activity and handoffs to the engine map.
Never writes, never calls OKX, never returns credentials.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from dashboard_data import MODULES, _summary, _tail_jsonl  # Logger's reader and summaries

FILL_EVENTS = ("fill_filled", "fill_partially_filled", "partial_fill", "fill_canceled")
ENGINES = {"SCOUT": "market_data", "FILTER": "ai_decision", "ANALYST": "ai_decision", "EXECUTOR": "execution",
           "RISK": "risk", "LOGGER": "experience"}   # the engine each bot works in
NAMES = {"SCOUT": "Scout", "FILTER": "Filter", "ANALYST": "Analyst", "EXECUTOR": "Executor", "RISK": "Risk",
         "LOGGER": "Logger"}
SHOWN = 5   # a bot's latest steps in its engine's "click for more"


def _handoff(e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Map one logged event to the handoff it represents (or None)."""
    m, ev = e.get("module"), e.get("event", "")
    base = {"ts_ms": e.get("ts_ms"), "ref": e.get("ref"), "event": ev}
    if m == "SCOUT" and ev == "snapshot":
        return {**base, "from": "SCOUT", "to": "FILTER", "kind": "pass",
                "label": f"snapshot · mark {e.get('mark_px')}"}
    # a multi-market round logs three steps of its own, so every scan travels along the map (about once a minute)
    if m == "SCOUT" and ev == "scan_complete":
        return {**base, "from": "SCOUT", "to": "FILTER", "kind": "pass", "label": f"{e.get('scanned')} markets scanned"}
    if m == "SCANNER" and ev == "scan_done":
        return {**base, "from": "FILTER", "to": "ANALYST", "kind": "pass",
                "label": f"{e.get('scanned')} markets checked · {e.get('qualified') or 0} qualified"}
    if m == "RUNNER" and ev == "cycle" and e.get("stage") == "scan" and not e.get("qualified"):
        return {**base, "from": "ANALYST", "to": "LOGGER", "kind": "hold", "label": "no trade this round"}
    if m == "FILTER" and ev == "approved":
        return {**base, "from": "FILTER", "to": "ANALYST", "kind": "pass", "label": "snapshot passed all checks"}
    if m == "FILTER" and ev == "rejected":
        return {**base, "from": "FILTER", "to": "LOGGER", "kind": "reject",
                "label": "rejected: " + "; ".join(map(str, e.get("reasons") or [])) or "rejected"}
    if m == "ANALYST" and ev == "signal":
        sc = e.get("score")
        return {**base, "from": "ANALYST", "to": "RISK", "kind": "pass",
                "label": f"{e.get('action')} score {float(sc):.2f}" if isinstance(sc, (int, float)) else str(e.get("action"))}
    if m == "ANALYST" and ev == "crowd_observed":   # observation only (crowd.py): shown, decides nothing
        return {**base, "from": "ANALYST", "to": "LOGGER", "kind": "hold", "label": str(e.get("message") or "crowd")}
    if m == "ANALYST" and ev == "no_trade":
        sc = e.get("score")
        return {**base, "from": "ANALYST", "to": "LOGGER", "kind": "hold",
                "label": (f"no trade · score {float(sc):.2f}" if isinstance(sc, (int, float)) else "no trade")}
    if m == "RISK" and ev == "approve":
        return {**base, "from": "RISK", "to": "EXECUTOR", "kind": "pass", "label": "entry approved"}
    if m == "RISK" and ev == "veto":
        return {**base, "from": "RISK", "to": "LOGGER", "kind": "reject", "label": f"veto: {e.get('reason', '')}"}
    if m == "EXECUTOR" and ev in FILL_EVENTS:
        return {**base, "from": "EXECUTOR", "to": "RISK", "kind": "pass",
                "label": f"{ev.replace('_', ' ')} {e.get('acc_fill_sz')} @ {e.get('avg_px')}"}
    if m == "RISK" and ev in ("stop_placed", "stop_amended"):
        return {**base, "from": "RISK", "to": "LOGGER", "kind": "pass",
                "label": f"{ev.replace('_', ' ')} @ {e.get('trigger_px') or e.get('new_px')}"}
    if m == "RISK" and ev in ("stop_place_failed", "stop_amend_failed", "stop_breached", "close_sent"):
        return {**base, "from": "RISK", "to": "LOGGER", "kind": "reject", "label": ev.replace("_", " ")}
    return None


def build_activity(events: List[Dict[str, Any]], inst_id: Optional[str] = None,
                   max_handoffs: int = 60, per_module: int = 15) -> Dict[str, Any]:
    start_idx = max((i for i, e in enumerate(events) if e.get("module") == "RUNNER" and e.get("event") == "start"),
                    default=0)
    run = events[start_idx:]
    inst_id = inst_id or next((e.get("inst_id") for e in run if e.get("inst_id")), None)

    snaps = set()
    passed = rejected = signals = no_trades = vetoes = approvals = orders = fills = 0
    last_reasons: List[str] = []
    last_signal = last_any = last_order = None
    handoffs: List[Dict[str, Any]] = []
    seen_ids = set()
    by_mod: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODULES}
    for e in run:
        m, ev = e.get("module"), e.get("event", "")
        if m in by_mod:
            by_mod[m].append(e)
        if m in MODULES:
            last_any = e
        if m == "SCOUT" and ev == "snapshot" and (not inst_id or e.get("inst_id") in (None, inst_id)):
            snaps.add(e.get("ref") or e.get("snapshot_id") or e.get("ts_ms"))
        elif m == "FILTER" and ev == "approved":
            passed += 1
        elif m == "FILTER" and ev == "rejected":
            rejected += 1
            last_reasons = list(map(str, e.get("reasons") or []))
        elif m == "ANALYST" and ev in ("signal", "no_trade"):
            last_signal = e
            signals += ev == "signal"
            no_trades += ev == "no_trade"
        elif m == "RISK" and ev == "veto":
            vetoes += 1
        elif m == "RISK" and ev == "approve":
            approvals += 1
        elif m == "EXECUTOR" and ev == "order_placed":
            orders += 1
            last_order = e
        elif m == "EXECUTOR" and ev in ("fill_filled", "fill_partially_filled", "partial_fill"):
            fills += 1
        h = _handoff(e)
        if h:
            # a snapshot logged twice (same ref) is one handoff; other events are unique by time
            hid = f"{m}:{ev}:{h['ref']}" if (m == "SCOUT" and h.get("ref")) else f"{h['ts_ms']}:{m}:{ev}:{h.get('ref') or ''}"
            if hid in seen_ids:          # the same snapshot logged twice counts as one handoff
                continue
            seen_ids.add(hid)
            h["id"] = hid
            handoffs.append(h)

    def brief(e):
        return {"ts_ms": e.get("ts_ms"), "event": e.get("event"), "summary": _summary(e)}

    return {
        "inst_id": inst_id,
        "handoffs": handoffs[-max_handoffs:],
        "stats": {
            "SCOUT": {"snapshots": len(snaps)},
            "FILTER": {"passed": passed, "rejected": rejected, "last_reasons": last_reasons},
            "ANALYST": {"signals": signals, "no_trades": no_trades,
                        "last_action": (last_signal or {}).get("action"), "last_score": (last_signal or {}).get("score"),
                        "last_reason": (last_signal or {}).get("reason")},
            "EXECUTOR": {"orders": orders, "fills": fills,
                         "last_order": brief(last_order) if last_order else None},
            "RISK": {"approvals": approvals, "vetoes": vetoes},
            "LOGGER": {"events": len(run), "last_event": ({**brief(last_any), "module": last_any.get("module")}
                                                          if last_any else None)},
        },
        "recent_by_module": {m: [brief(e) for e in reversed(v[-per_module:])] for m, v in by_mod.items()},
    }


_activity_memo: Dict[str, tuple] = {}


def activity_for(log_path, inst_id: Optional[str] = None) -> Dict[str, Any]:
    events = _tail_jsonl(log_path)
    key = str(log_path)
    kept = _activity_memo.get(key)
    if kept and kept[0] is events and kept[1] == inst_id:
        return kept[2]
    activity = build_activity(events, inst_id)
    _activity_memo[key] = (events, inst_id, activity)
    return activity


def _numbers(m: str, s: Dict[str, Any]) -> str:
    """One bot's numbers of this run, as the Desk activity block showed them."""
    if m == "SCOUT":
        return f"Scout: {s.get('snapshots', 0)} snapshots this run"
    if m == "FILTER":
        why = "; ".join(s.get("last_reasons") or [])
        return f"Filter: {s.get('passed', 0)} passed, {s.get('rejected', 0)} rejected" + (f"; last rejection: {why}" if why else "")
    if m == "ANALYST":
        sc = s.get("last_score")
        last = (f"; last {s['last_action']}" + (f" score {sc:.2f}" if isinstance(sc, (int, float)) else "")
                + (f": {s['last_reason']}" if s.get("last_reason") else "")) if s.get("last_action") else ""
        return f"Analyst: {s.get('signals', 0)} signals, {s.get('no_trades', 0)} no trade" + last
    if m == "EXECUTOR":
        return f"Executor: {s.get('orders', 0)} orders, {s.get('fills', 0)} fills"
    if m == "RISK":
        return f"Risk: {s.get('approvals', 0)} approved, {s.get('vetoes', 0)} vetoes"
    e = s.get("last_event")
    return f"Logger: {s.get('events', 0)} events this run" + (
        f"; last: {NAMES.get(e.get('module'), e.get('module'))} · {e.get('summary')}" if e else "")


def with_steps(arch: Dict[str, Any], act: Dict[str, Any]) -> Dict[str, Any]:
    """the six bots on the engine map. Each engine box gets "steps" (the last step of each bot that works in
    it), last_ms (so the box pulses at every new step) and, in its "click for more", the bots' numbers and latest
    steps. Every logged handoff becomes a pulse ("pulses") along the engines' arrows, unless the map's own signal
    flows already have that event. A new dict: architecture keeps its own (it is remembered for a few seconds)."""
    if not (arch or {}).get("blocks"):
        return arch
    rec, stats = act.get("recent_by_module") or {}, act.get("stats") or {}
    clock = lambda ms: time.strftime("%H:%M:%S", time.localtime((ms or 0) / 1000))  # noqa: E731
    blocks = []
    for b in arch["blocks"]:
        mods = [m for m, e in ENGINES.items() if e == b["id"]]
        if not mods:
            blocks.append(b)
            continue
        steps = [{"module": m, "name": NAMES[m], **rec[m][0]} for m in mods if rec.get(m)]
        more = [_numbers(m, stats.get(m) or {}) for m in mods]
        more += [f"{clock(r.get('ts_ms'))} {NAMES[m]}: {r.get('summary')}" for m in mods for r in (rec.get(m) or [])[:SHOWN]]
        last = max([b.get("last_ms") or 0, *(s.get("ts_ms") or 0 for s in steps)]) or None
        blocks.append({**b, "steps": steps, "details": more + list(b.get("details") or []), "last_ms": last})
    flows = {(f["id"].split(":")[0], f["id"].split(":")[2]) for f in arch.get("flows") or () if f["id"].count(":") >= 2}
    wired = {tuple(e) for e in arch.get("edges") or ()}
    pulses = []
    for h in act.get("handoffs") or []:
        if (str(h.get("ts_ms")), h.get("event")) in flows:
            continue   # the map's own flow already shows it
        a, z = ENGINES.get(h["from"]), ENGINES.get(h["to"])
        way = ([["market_data", "strategy"], ["strategy", "ai_decision"]] if h["from"] == "SCOUT"   # data on its way in
               else [[a, z]] if (a, z) in wired else [])
        pulses.append({"id": f"h:{h['id']}", "ts_ms": h.get("ts_ms"), "edges": way, "at": z,
                       "label": f"{NAMES[h['from']]}: {h.get('label') or h.get('event')}", "kind": h.get("kind")})
    return {**arch, "blocks": blocks, "pulses": pulses[-40:]}


def sample_activity(now_ms: int) -> Dict[str, Any]:
    """Synthetic SAMPLE events that advance with the clock (a new cycle every 6 s) so the preview animates."""
    period = 6000
    k_now = now_ms // period
    ev: List[Dict[str, Any]] = [{"ts_ms": (k_now - 40) * period - 1, "module": "RUNNER", "event": "start", "mode": "demo",
                                 "inst_id": "BTC-USD_UM_XPERP-310328"}]
    for k in range(k_now - 39, k_now + 1):
        t = k * period
        mark = round(64_880 + (k % 17) * 3.7, 1)
        sid = f"snap-sample-{k}"
        ev.append({"ts_ms": t, "module": "SCOUT", "event": "snapshot", "ref": sid, "inst_id": "BTC-USD_UM_XPERP-310328",
                   "mark_px": mark, "bid_px": mark - 0.2, "ask_px": mark + 0.2})
        if k % 4 == 0:
            ev.append({"ts_ms": t + 400, "module": "FILTER", "event": "rejected", "ref": sid,
                       "reasons": ["spread_too_wide: 14.2 bps > 10.0"]})
            continue
        ev.append({"ts_ms": t + 400, "module": "FILTER", "event": "approved", "ref": sid, "reasons": []})
        if k % 10 == 1:
            sig = f"sig-sample-{k}"
            ev += [{"ts_ms": t + 800, "module": "ANALYST", "event": "signal", "ref": sig, "action": "LONG", "score": 0.71,
                    "reason": "close broke 15-bar high by 0.21%, volume 1.8x avg"},
                   {"ts_ms": t + 1200, "module": "RISK", "event": "approve", "ref": sig, "reason": "risk checks passed"},
                   {"ts_ms": t + 1600, "module": "EXECUTOR", "event": "order_placed", "ref": f"ord-{k}", "side": "buy", "sz": 0.008},
                   {"ts_ms": t + 2000, "module": "EXECUTOR", "event": "fill_filled", "ref": f"ord-{k}", "acc_fill_sz": 0.008,
                    "avg_px": mark},
                   {"ts_ms": t + 2400, "module": "RISK", "event": "stop_amended", "ref": "SAMPLE", "new_px": 61000.0}]
        else:
            sc = round(0.2 + (k % 7) * 0.05, 2)
            ev.append({"ts_ms": t + 800, "module": "ANALYST", "event": "no_trade", "ref": f"sig-{k}", "action": "NO_TRADE",
                       "score": sc, "reason": f"close {mark} inside 15-bar range"})
        ev.append({"ts_ms": t + 900, "module": "LOGGER", "event": "equity", "equity": 10_205.4, "net_pnl": 5.4})
    return build_activity([e for e in ev if e["ts_ms"] <= now_ms], "BTC-USD_UM_XPERP-310328")
