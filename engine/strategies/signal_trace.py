"""The signal trace. Every opportunity of Live and Demo in a window (default the last 2 days), followed from
signal generation (the scanner's candidate and its filter codes) through the model's score, Risk's approve or veto,
the order (type, price, fill or cancel) to the exit, and sorted into one class each:
  taken                    an entry filled (its exit, when the log has it)
  non-fill                 an order was placed and cancelled without a fill
  existing-position block  Risk left it because a position or entry was already open (or, marked "inferred", nothing
                           was logged for it while that market's own position was open)
  valid skip               Risk's other limits (cooldown, loss limits, a paper account's own rule), or a score below costs
  scanner-rejected         the filter rejected it (its codes, e.g. OVEREXTENDED)
  missing evidence         the chain breaks: a signal without a decision, an approval without an order, an order
                           without a fill or cancel record
Besides those, per market: "missing signal" stretches (SILENT_MIN or longer where the market was scanned but no
LONG/SHORT candidate came, with its price move), and per source the gaps with no scan at all (missing evidence).

    .venv\\Scripts\\python.exe tools\\signal_trace.py [--since 2026-12-06] [--until 2026-12-08] [--coin BTC]

Writes logs/training/signal_trace_<YYYYMMDD-HHMM>.txt and .json beside it. It only reads Live's and Demo's
desk.sqlite (read-only); it changes nothing in Live or Demo. No key, no orders, no internet.
shortcut: Demo groups by (scan, market), so several strategies of one scan share one line; split when Demo logs a
signal id per strategy.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT)]
from state import atomic_write  # noqa: E402

SOURCES = {"live": ("logs", "live", "desk.sqlite"), "demo": ("logs", "paper_lab", "logs", "demo", "desk.sqlite")}
MIN = 60_000
SILENT_MIN, GAP_MIN, DAYS = 60, 10, 2   # a missing-signal stretch; a gap without scans; the default window
EVENTS = ("candidate", "fast_candidate", "candidate_snapshot", "signal", "model_decision", "approve", "veto",
          "order_placed", "order_close_placed", "order_canceled", "fill_filled", "partial_fill", "fill_canceled", "position_flat", "stop_hit",
          "take_profit", "time_exit", "scan_done")
EXITS = ("position_flat", "stop_hit", "take_profit", "time_exit")
PAPER = re.compile(r"^paper-(\d+)-")
CODE = re.compile(r"filter rejected: ([A-Z_]+)")
HELD = re.compile(r"already (open|shows an open|has an open)|position or entry is already", re.I)
PRICE = re.compile(r"close ([0-9.]+)")
CLASSES = ("taken", "non-fill", "existing-position block", "valid skip", "scanner-rejected", "missing evidence")


def events(db: Path, lo: int, hi: int) -> List[Dict[str, Any]]:
    """The window's pipeline events, oldest first, read-only (never a write, never a lock held)."""
    if (Path(db).parent / "archive").is_dir():   # Demo's database keeps its newest days only; the archive has them all
        from tools import demo_log
        if lo < time.time() * 1000 - demo_log.DB_DAYS * demo_log.DAY_MS:
            return sorted((e for e in demo_log.records(Path(db).with_name("decisions.jsonl"), since_ms=lo)
                           if lo <= e["ts_ms"] < hi and e["event"] in EVENTS), key=lambda e: e["ts_ms"])
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        rows = con.execute(f"SELECT ts_ms, module, event, ref, data FROM events WHERE ts_ms >= ? AND ts_ms < ? AND "
                           f"event IN ({','.join('?' * len(EVENTS))}) ORDER BY ts_ms", (lo, hi, *EVENTS)).fetchall()
    finally:
        con.close()
    out = []
    for ts, module, event, ref, data in rows:
        try:
            d = json.loads(data or "{}")
        except ValueError:
            d = {}
        out.append({**(d if isinstance(d, dict) else {}), "ts_ms": ts, "module": module, "event": event, "ref": ref})
    return out


def signal_of(e: Dict[str, Any]) -> Optional[str]:
    """The signal an event belongs to: Live names it (signal_id); Demo's orders carry it in their paper id, its
    candidates in their scan, and its signal, approve and veto in ref."""
    if e.get("signal_id"):
        return str(e["signal_id"])
    m = PAPER.match(str(e.get("ref") or ""))
    if m:
        return m[1]
    if e["event"] == "candidate" and e.get("scan_id"):
        return str(e["scan_id"])
    if e["event"] in ("signal", "model_decision", "approve", "veto") and e.get("ref"):
        return str(e["ref"])
    return None


def classify(chain: List[Dict[str, Any]]) -> tuple:
    """(class, why) of one opportunity's events."""
    ev = Counter(e["event"] for e in chain)
    if ev["fill_filled"] or ev["partial_fill"]:
        return "taken", "entry filled"
    if ev["order_placed"]:
        if ev["fill_canceled"] or ev["order_canceled"]:
            return "non-fill", "order cancelled unfilled"
        return "missing evidence", "order placed, no fill or cancel record"
    vetoes = [str(e.get("reason") or "") for e in chain if e["event"] == "veto"]
    if any(HELD.search(v) for v in vetoes):
        return "existing-position block", next(v for v in vetoes if HELD.search(v))
    if vetoes and not ev["approve"]:
        return "valid skip", f"risk: {Counter(vetoes).most_common(1)[0][0]}" + (f" (+{len(vetoes) - 1} more)" if len(vetoes) > 1 else "")
    if ev["approve"]:
        return "missing evidence", "approved, no order record"
    cands = [e for e in chain if e["event"] in ("candidate", "fast_candidate")]
    codes = sorted({c for e in cands for c in (e.get("reject_codes") or CODE.findall(str(e.get("reason") or "")))})
    if codes:
        return "scanner-rejected", ",".join(codes)
    if cands and not any(e.get("qualified") for e in cands):
        return "valid skip", str(cands[-1].get("reason") or "not qualified").split("; ")[-1]
    return "missing evidence", "signal without a decision record"


def order_id(event):
    value = event.get("ord_id") or event.get("ref")
    return value if isinstance(value, str) and value.strip() else None


def opportunities(evs: List[Dict[str, Any]], source: str) -> List[Dict[str, Any]]:
    """One row per (signal, market) with a LONG or SHORT, oldest first."""
    market = {}
    placed = Counter()
    close_orders = set()
    exits = {}
    for e in evs:
        s = signal_of(e)
        inst = e.get("inst_id")
        if s and inst:
            market.setdefault(s, set()).add(inst)
        if e["event"] == "order_placed" and order_id(e):
            placed[order_id(e)] += 1
        if e["event"] == "order_close_placed" and order_id(e):
            close_orders.add(order_id(e))
        if e["event"] in EXITS:
            # Legacy paper Risk events sometimes name the entry order in ref.
            entry = e.get("entry_order_id") or (e.get("ref") if source == "demo" else None)
            if entry:
                exits.setdefault((inst, entry), []).append(e)
    chains: Dict[tuple, List[Dict[str, Any]]] = {}
    for e in evs:
        s = signal_of(e)
        if s:
            markets = market.get(s, ())
            inst = e.get("inst_id") or (next(iter(markets)) if len(markets) == 1 else "?")
            chains.setdefault((s, inst), []).append(e)
    out = []
    for (sid, inst), chain in chains.items():
        action = next((e.get("action") for e in chain if e.get("action") in ("LONG", "SHORT")), None)
        if action is None:
            continue   # a scan with no signal for this market: counted in the silent stretches
        orders = [e for e in chain if e["event"] == "order_placed"]
        exact = {order_id(e): e for e in orders if inst != "?" and placed[order_id(e)] == 1
                 and order_id(e) not in close_orders}
        outcomes = [e for e in chain if e["event"] in ("fill_filled", "partial_fill", "fill_canceled", "order_canceled")
                    and order_id(e) not in close_orders]
        # A fill can be logged before the placement acknowledgement. The entry ID links the observations.
        matched = [e for e in outcomes if order_id(e) in exact]
        gaps = []
        if len(exact) != len(orders) or len(matched) != len(outcomes):
            gaps.append("missing or ambiguous entry order attribution")
        unresolved = exact.keys() - {order_id(e) for e in matched}
        if unresolved:
            gaps.append("order placed, no fill or cancel record for " + ", ".join(sorted(unresolved)))
        fills = [e for e in matched if e["event"] in ("fill_filled", "partial_fill")]
        filled_ids = {order_id(e) for e in fills}
        finals = Counter(order_id(e) for e in fills if e["event"] == "fill_filled")
        if any(n > 1 for n in finals.values()):
            gaps.append("duplicate final entry fill")
        kind, why = classify([e for e in chain if e["event"] not in
                              ("fill_filled", "partial_fill", "fill_canceled", "order_canceled")] + matched)
        if gaps:
            kind, why = "missing evidence", ", ".join(gaps)
        first = chain[0]
        sig = next((e for e in chain if e["event"] == "signal"), {})
        model = next((e for e in chain if e["event"] == "model_decision"), {})
        cand = next((e for e in chain if e["event"] in ("candidate", "fast_candidate")), {})
        order = next(iter(exact.values())) if len(exact) == 1 and not gaps else {}
        fill = next((e for e in fills if e["event"] == "fill_filled"), fills[0] if fills else {}) if order else {}
        exit_row = None
        exit_status = None
        if filled_ids and not gaps:
            if len(filled_ids) == 1:
                entry, = filled_ids
                closes = exits.get((inst, entry), [])
                if len(closes) == 1 and closes[0]["ts_ms"] >= max(e["ts_ms"] for e in fills):
                    e = closes[0]
                    exit_row = {"ts_ms": e["ts_ms"], "how": e.get("closed_by") or e["event"],
                                "rule": e.get("exit_rule"), "why": e.get("reason")}
                elif closes:
                    exit_status = "duplicate exit records" if len(closes) > 1 else "exit precedes entry fill observation"
                else:
                    exit_status = "no exact exit in the window"
            else:
                exit_status = "multiple entry orders in this scan group"
        out.append({"source": source, "signal": sid, "inst_id": inst, "action": action, "ts_ms": first["ts_ms"],
                    "strategies": sorted({str(e["strategy"]) for e in chain if e.get("strategy")}),
                    "class": kind, "why": why,
                    "score": sig.get("score", cand.get("score")), "raw_score": cand.get("raw_score"),
                    "model_p": (model.get("lightgbm") or {}).get("p"), "min_score": model.get("min_score"),
                    "order_type": order.get("ord_type"), "order_px": order.get("px"),
                    "fill_px": fill.get("avg_px"), "fill_ms": fill.get("ts_ms"),
                    "entry_order_ids": sorted(exact), "exit_status": exit_status,
                    "approved": sum(e["event"] == "approve" for e in chain),
                    "vetoed": sum(e["event"] == "veto" for e in chain), "exit": exit_row})
    exits = [e for e in evs if e["event"] in EXITS]
    # a signal nothing decided on while this source held the market: Live skips it without a veto line
    held = [(e.get("inst_id"), opened, e["ts_ms"]) for e in exits
            if e["event"] == "position_flat" and type(opened := e.get("opened_ms")) is int and 0 < opened < e["ts_ms"]]
    held += [(o["inst_id"], o["fill_ms"], o["exit"]["ts_ms"])
             for o in out if o["fill_ms"] is not None and o["exit"]]
    for o in out:
        if o["why"] == "signal without a decision record" and any(i == o["inst_id"] and a < o["ts_ms"] < b for i, a, b in held):
            o["class"], o["why"] = "existing-position block", "inferred: no decision logged while its own position was open"
    return sorted(out, key=lambda o: o["ts_ms"])


def silent(evs: List[Dict[str, Any]], source: str) -> List[Dict[str, Any]]:
    """Per market, the stretches of SILENT_MIN or longer where it was scanned and no LONG/SHORT candidate came."""
    seen: Dict[str, List[tuple]] = {}
    for e in evs:
        inst = e.get("inst_id")
        if not inst or e["event"] not in ("candidate", "candidate_snapshot", "fast_candidate"):
            continue
        px = e.get("mark_px") or e.get("close")
        if px is None:
            m = PRICE.search(str(e.get("reason") or ""))
            px = float(m[1]) if m else None
        seen.setdefault(inst, []).append((e["ts_ms"], e.get("action") in ("LONG", "SHORT"), px))
    out = []
    for inst, marks in seen.items():
        run: List[tuple] = []
        for m in [*marks, (None, True, None)]:
            if m[1]:
                if run and run[-1][0] - run[0][0] >= SILENT_MIN * MIN:
                    pxs = [p for _, _, p in run if p]
                    out.append({"source": source, "inst_id": inst, "from_ms": run[0][0], "to_ms": run[-1][0],
                                "scans": len(run), "move_bps": round((pxs[-1] / pxs[0] - 1) * 1e4, 1) if len(pxs) > 1 else None,
                                "class": "missing signal"})
                run = []
            else:
                run.append(m)
    return sorted(out, key=lambda s: -abs(s["move_bps"] or 0))


def gaps(evs: List[Dict[str, Any]], source: str, lo: int, hi: int) -> List[Dict[str, Any]]:
    """Stretches of GAP_MIN or longer without a finished scan: no evidence either way."""
    marks = [lo, *(e["ts_ms"] for e in evs if e["event"] == "scan_done"), hi]
    return [{"source": source, "from_ms": a, "to_ms": b, "minutes": round((b - a) / MIN), "class": "missing evidence"}
            for a, b in zip(marks, marks[1:]) if b - a >= GAP_MIN * MIN]


def _t(ms: Optional[int]) -> str:
    return time.strftime("%m-%d %H:%M", time.gmtime(ms / 1000)) if ms else "-"


def trace(root: Path = ROOT, lo: Optional[int] = None, hi: Optional[int] = None, coin: str = "",
          read=events) -> Dict[str, Any]:
    hi = int(time.time() * 1000) if hi is None else hi
    lo = hi - DAYS * 86_400_000 if lo is None else lo
    got: Dict[str, Any] = {"from_ms": lo, "to_ms": hi, "coin": coin, "opportunities": [], "silent": [], "gaps": [],
                           "missing_sources": []}
    for source, rel in SOURCES.items():
        db = Path(root).joinpath(*rel)
        if not db.is_file():
            got["missing_sources"].append(source)
            continue
        evs = [e for e in read(db, lo, hi) if not coin or coin.upper() in str(e.get("inst_id") or "").upper()
               or e["event"] == "scan_done" or (not e.get("inst_id") and signal_of(e))]
        got["opportunities"] += [o for o in opportunities(evs, source) if not coin or coin.upper() in o["inst_id"].upper()]
        got["silent"] += silent(evs, source)
        got["gaps"] += gaps(evs, source, lo, hi)
    got["counts"] = {s: dict(Counter(o["class"] for o in got["opportunities"] if o["source"] == s)) for s in SOURCES}
    return got


def report(got: Dict[str, Any]) -> str:
    lines = [f"SIGNAL TRACE (B242b) {_t(got['from_ms'])} to {_t(got['to_ms'])} UTC{' · ' + got['coin'] if got['coin'] else ''}",
             "Live and Demo event chains by source. Times are the timestamps recorded on each event.",
             "Legacy scan groups can contain multiple strategies. Frozen decision and cost parity require separate evidence.", ""]
    for s in SOURCES:
        if s in got["missing_sources"]:
            lines.append(f"{s}: no log found (missing evidence)")
            continue
        c = got["counts"].get(s, {})
        lines.append(f"{s}: " + ", ".join(f"{k} {c.get(k, 0)}" for k in CLASSES))
    lines += ["", "OPPORTUNITIES"]
    for o in got["opportunities"]:
        ex = o["exit"] or {}
        lines.append(f"  {o['source']:<4} {_t(o['ts_ms'])} {o['inst_id'].split('-')[0]:<6} {o['action']:<5} "
                     f"{'/'.join(o['strategies']) or '-':<12} score {o['score']} p {o['model_p']} | {o['class']}: {o['why']}"
                     + (f" | {o['order_type'] or 'order'} {o['order_px'] or ''} fill {o['fill_px']}" if o["order_type"] or o["fill_px"] else "")
                     + (f" | exit {ex.get('how')} {_t(ex.get('ts_ms'))}" if ex else
                        f" | {o['exit_status']}" if o.get("exit_status") else ""))
    lines += ["", f"MISSING SIGNALS (scanned {SILENT_MIN}+ min with no LONG/SHORT candidate; largest move first)"]
    lines += [f"  {g['source']:<4} {g['inst_id'].split('-')[0]:<6} {_t(g['from_ms'])} to {_t(g['to_ms'])} "
              f"{g['scans']} looks, move {g['move_bps']} bps" for g in got["silent"][:40]] or ["  none"]
    lines += ["", f"MISSING EVIDENCE (no finished scan for {GAP_MIN}+ min)"]
    lines += [f"  {g['source']:<4} {_t(g['from_ms'])} to {_t(g['to_ms'])} ({g['minutes']} min)" for g in got["gaps"]] or ["  none"]
    return "\n".join(lines) + "\n"


def _ms(day: str) -> int:
    return int(calendar.timegm(time.strptime(day, "%Y-%m-%d"))) * 1000


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Trace Live's and Demo's opportunities (read-only).")
    ap.add_argument("--since", default="", help="YYYY-MM-DD (UTC); default: --days before --until")
    ap.add_argument("--until", default="", help="YYYY-MM-DD (UTC), exclusive; default: now")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--coin", default="", help="only markets whose name holds this, e.g. BTC")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(list(argv) if argv is not None else None)
    hi = _ms(a.until) if a.until else int(time.time() * 1000)
    got = write(Path(a.root), _ms(a.since) if a.since else hi - a.days * 86_400_000, hi, a.coin)
    print(summary(got), flush=True)
    return 0


def write(root: Path, lo: Optional[int] = None, hi: Optional[int] = None, coin: str = "", read=events) -> Dict[str, Any]:
    """trace(), written as logs/training/signal_trace_<time>.txt and .json; returns it."""
    got = trace(root, lo, hi, coin, read)
    out = Path(root) / "logs" / "training"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"signal_trace_{time.strftime('%Y%m%d-%H%M', time.gmtime(got['to_ms'] / 1000))}"
    atomic_write(stem.with_suffix(".txt"), report(got))
    atomic_write(stem.with_suffix(".json"), json.dumps(got, indent=1))
    return got


def summary(got: Dict[str, Any]) -> str:
    """One line: per source its classes, the missing-signal stretches and the scan gaps."""
    parts = [f"{s}: " + (", ".join(f"{k} {v}" for k, v in sorted(got["counts"][s].items())) or "no signals")
             for s in SOURCES if s not in got["missing_sources"]]
    parts += [f"{s}: no log" for s in got["missing_sources"]]
    return "; ".join(parts) + f"; {len(got['silent'])} missing-signal stretches, {len(got['gaps'])} scan gaps"


if __name__ == "__main__":
    sys.exit(main())
