"""Shared experience. One store of every closed trade of Live and of the paper lab, each with the whole row of
inputs it was decided on, so that what one learned the other can use. A report and a store: it trades nothing, and
Live's decisions never change by it.

    .venv\\Scripts\\python.exe tools\\experience.py     rebuilds data\\experience\\ and logs\\training\\experience.json

It runs at the end of every automatic round and once a day with the daily checks (auto_train.py).
Store, data/experience/trades.jsonl, one JSON line per closed trade:
  source (live or paper), account, strategy, coin, inst, side, order (market or limit), decision_ms, opened_ms,
  closed_ms, hold_min, intended_px (the price at the signal), fill_px, exit_px, slippage_bps (+ = worse than intended:
  a long paid more, a short got less), fees, funding, net, notional, net_bps, ref, joined (ref or time) and inputs
  (the signal's whole row: Live's signal_row in logs/live/decisions.jsonl, the paper lab's signal_rows.jsonl).
  Paper trades join their row by the scan's ref; Live's closed trades (logs/live/closed_trades.json, from OKX) by coin,
  side and time: the newest signal for that coin and side at most JOIN_MS before the position opened.
  It is rebuilt every time and merged with what it held, so a Live trade older than OKX's 90 days stays; the same trade
  is never written twice. Its sources are only read; no key, secret, settings or token file is ever opened.
  Live trades also carry exit_reason, stop_px and exit_slippage_bps, and mae_bps, mfe_bps, mae_min, mfe_min: run as a script, it asks OKX's public 1-minute candles of each new Live trade once (no key).
Uses:
  1. Real costs (a report, B33's way): Live's real slippage and fees per coin and order type against fill_sim's
     calibration (logs/training/fill_calibration.json). The cost settings stay as they are: the owner decides.
  2. The smart paper account learns per situation from the store, Live's and the paper lab's trades together
     (data/experience/learn.json: per situation and source, trades and the summed result in %), tagged by source;
     tools/paper_lab.py pools them, or weighs each source equally (paper_lab.SHARED). Paper only.
  3. A real-trade check (a report): per model, which of Live's real trades it would have taken and their result, with
     n and B32's chance test.
Rule: the one model never trains on this store until it holds at least ONE_MODEL_MIN (1,000) trades; nothing reads it
for training before that. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from engine.demo import fill_sim  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import jsonl_records  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry

JOIN_MS = 15 * 60_000   # a Live position opened at most this long after its signal
MIRROR_JOIN_MS = 60_000   # a mirror trade and its Live trade, as tools/live_mirror.JOIN_MS
ONE_MODEL_MIN = 1000    # the rule above: no training on the store before it holds this many trades
ENOUGH = 50             # trades before a model's real-trade result gets a chance test (as champion_test.MIN_PART)
PLAIN = " fut 10x"      # the paper accounts that take every signal of their strategy: what the smart account learns from


def store_dir(root: Path) -> Path:
    return Path(root) / "data" / "experience"


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _lines(path: Path, word: Any = "") -> Iterable[Dict[str, Any]]:
    """The JSON lines of a file; word (a text, or several): only lines that hold one of them are read."""
    words = (word,) if isinstance(word, str) else tuple(word)
    try:
        with path.open("rb") as fh:
            yield from jsonl_records(fh, path, containing=words if word else ())
    except OSError:
        return


def slippage_bps(side: str, intended: Optional[float], fill: Optional[float]) -> Optional[float]:
    """+ is worse than intended: a long that paid more, a short that sold for less."""
    if not intended or not fill:
        return None
    return round((fill / intended - 1) * 1e4 * (1 if side == "long" else -1), 2)


# ---------- the situation the smart account learns per (paper_lab: the same words, from Binance's figures) ----------
def situation_key(strategy: str, side: str, long_short: Optional[float], book_imb: Optional[float]) -> str:
    """strategy|side|crowd|book. long_short: Binance's log long/short ratio, book_imb: (bids - asks) / (bids + asks)
    within 0.2%; both as they are, not in the trade's direction.
    shortcut: fixed bands for the crowd (the lab's own OKX words rank the coin's last 30 days); rank per coin when the
    store is large enough."""
    if long_short is None or long_short != long_short:
        crowd = "crowd unknown"
    else:
        share = 1 / (1 + math.exp(-long_short))   # the share of accounts long
        crowd = "few longs" if share < 0.5 else "many longs" if share > 0.65 else "usual longs"
    if book_imb is None or book_imb != book_imb:
        book = "book unknown"
    else:
        buyers = (1 + book_imb) / 2
        book = "more sellers" if buyers < 0.45 else "more buyers" if buyers > 0.55 else "balanced"
    return f"{strategy}|{side}|{crowd}|{book}"


def _situation(t: Dict[str, Any]) -> Optional[str]:
    """A stored trade's situation, from its input row (signed in the trade's direction there: turned back)."""
    row, d = t.get("inputs") or {}, 1 if t.get("side") == "long" else -1
    if not row or not t.get("strategy") or not t.get("side"):
        return None
    ls, book = (row.get("inputs") or {}).get("long_short"), row.get("book_imb_02")
    return situation_key(t["strategy"], t["side"], None if ls is None else d * ls, None if book is None else d * book)


# ---------- the sources ----------
def _coin(inst: Any) -> str:
    """The coin of a market: a spot account trades ZEC-USDC, its signal row names the futures ZEC-USD_..."""
    return str(inst or "").split("-")[0]


NO_ROW = {"grid": "grid: it takes no signal", "before": "before input rows were logged",
          "none": "no signal row found"}   # why a trade has no inputs, never a guessed row


def paper_trades(root: Path) -> List[Dict[str, Any]]:
    lab = Path(root) / "logs" / "paper_lab"
    rows: Dict[tuple, Dict[str, Any]] = {}
    first = None
    for r in _lines(lab / "signal_rows.jsonl"):
        first = first or r.get("ts_ms")
        rows[(str(r.get("ref")), _coin(r.get("inst_id")), r.get("strategy"))] = r
    out = []
    for t in _lines(lab / "trades.jsonl"):
        if not {"account", "opened_ms", "closed_ms", "net"} <= set(t):
            continue
        strategy = t.get("strategy") or str(t["account"]).split(" ")[0]
        coin = t.get("coin") or _coin(t.get("inst"))
        row, how = (t["inputs"], "with the order") if t.get("inputs") else (rows.get((str(t.get("ref")), coin, strategy)), "ref")
        if row is None and coin:   # no row by its ref: that coin, strategy and side's row just before
            action = "LONG" if t.get("side") == "long" else "SHORT"
            near = [r for (_ref, c, s), r in rows.items() if c == coin and s == strategy
                    and r.get("action") == action and 0 <= t["opened_ms"] - int(r.get("ts_ms") or 0) <= JOIN_MS]
            row, how = (max(near, key=lambda r: r.get("ts_ms") or 0), "time") if near else (None, None)
        why = None if row else NO_ROW["grid"] if strategy == "grid" else NO_ROW["before"] if not first or t["opened_ms"] < first \
            else NO_ROW["none"]
        side, notional = t.get("side"), t.get("notional")
        out.append({"id": f"paper:{t['account']}:{t.get('inst')}:{t['opened_ms']}:{t['closed_ms']}", "source": "paper",
                    "account": t["account"], "strategy": strategy, "coin": t.get("coin"), "inst": t.get("inst"),
                    "side": side, "order": "limit" if t.get("limit") else "market",
                    "decision_ms": int(row["ts_ms"]) if row and row.get("ts_ms") else t["opened_ms"],
                    "opened_ms": t["opened_ms"], "closed_ms": t["closed_ms"],
                    "hold_min": round((t["closed_ms"] - t["opened_ms"]) / 60_000, 1), "intended_px": t.get("ref_px"),
                    "fill_px": t.get("entry"), "exit_px": t.get("exit"),
                    "slippage_bps": slippage_bps(side, t.get("ref_px"), t.get("entry")), "fees": t.get("fees"),
                    "funding": 0.0, "net": t["net"], "notional": notional,
                    "net_bps": round(t["net"] / notional * 1e4, 2) if notional else None, "ref": t.get("ref"),
                    "joined": how if row else None, "inputs": _row(row), "no_row": why,
                    "live_ms": (t.get("mirror") or {}).get("live_ms")})   # when Live's entry of a mirror trade filled
    return out


def _row(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The signal's inputs, without the log line's own bookkeeping."""
    if not row:
        return None
    return {k: v for k, v in row.items() if k not in ("ts_ms", "module", "event", "ref", "inst_id", "action", "score",
                                                       "outcome", "fast")}


def live_trades(root: Path) -> List[Dict[str, Any]]:
    live = Path(root) / "logs" / "live"
    signals: Dict[str, List[Dict[str, Any]]] = {}
    rows: Dict[str, List[Dict[str, Any]]] = {}
    starts: List[tuple] = []   # (when, its strategies) of every Live start, for a trade without a signal row
    first = None
    for e in _lines(live / "decisions.jsonl", ('"event": "signal', '"event": "start"')):
        if e.get("module") == "ANALYST" and e.get("event") == "signal" and e.get("inst_id"):
            signals.setdefault(e["inst_id"], []).append(e)
        elif e.get("event") == "signal_row" and e.get("ref"):
            first = first or e.get("ts_ms")
            rows.setdefault(str(e["ref"]), []).append(e)
        elif e.get("module") == "RUNNER" and e.get("event") == "start":
            starts.append((int(e.get("ts_ms") or 0), e.get("strategies") or [], e.get("exit_rule"), e.get("entry")))
    out = []
    for t in _read(live / "closed_trades.json").get("rows") or []:
        if not (t.get("by_bot") and t.get("fully_closed") and t.get("open_ms") and t.get("close_ms")):
            continue
        side = t.get("direction")
        action = "LONG" if side == "long" else "SHORT"
        near = [s for s in signals.get(t.get("inst_id"), []) if s.get("action") == action
                and -60_000 <= t["open_ms"] - int(s.get("ts_ms") or 0) <= JOIN_MS]
        # the newest signal that has its row; else the newest signal (a signal without a row is never guessed)
        sig = max(near, key=lambda s: (str(s.get("ref")) in rows, s.get("ts_ms") or 0)) if near else None
        mine = rows.get(str(sig.get("ref"))) if sig else None
        row = min(mine, key=lambda r: (bool(r.get("fast")), abs(int(r.get("ts_ms") or 0) - t["open_ms"]))) if mine else None
        entry, exit_, gross = t.get("entry_px"), t.get("exit_px"), t.get("gross")
        sign = 1 if side == "long" else -1
        qty = gross / (sign * (exit_ - entry)) if gross and entry and exit_ and exit_ != entry else None
        notional = abs(qty * entry) if qty else None   # OKX gives contracts: the money is found from the move
        net = t.get("net")
        ran, rule, entry_type = next(((s, r, n) for at, s, r, n in reversed(starts) if at <= t["open_ms"]),
                                ([], None, None))   # the start before the entry
        stop = t.get("stop_px") if t.get("exit_reason") in ("stop", "stop breached") else None
        out_side = "short" if side == "long" else "long"   # the exit trades the other way: + is worse
        out.append({"id": f"live:{t.get('inst_id')}:{t['open_ms']}:{t['close_ms']}", "source": "live", "account": "Live",
                    "strategy": (row or {}).get("strategy") or (ran[0] if len(ran) == 1 else None),
                    "coin": str(t.get("inst_id") or "").split("-")[0],
                    "inst": t.get("inst_id"), "side": side, "order": "market",
                    "decision_ms": int(sig["ts_ms"]) if sig else t["open_ms"], "opened_ms": t["open_ms"],
                    "closed_ms": t["close_ms"], "hold_min": round((t["close_ms"] - t["open_ms"]) / 60_000, 1),
                    "intended_px": (sig or {}).get("entry_ref_px"), "fill_px": entry, "exit_px": exit_,
                    "slippage_bps": slippage_bps(side, (sig or {}).get("entry_ref_px"), entry), "fees": t.get("fees"),
                    "funding": t.get("funding"), "net": net, "notional": round(notional, 6) if notional else None,
                    "net_bps": round(net / notional * 1e4, 2) if net is not None and notional else None,
                    "ref": (sig or {}).get("ref"), "joined": "time" if row else None, "inputs": _row(row),
                    "no_row": None if row else NO_ROW["before"] if not first or t["open_ms"] < first else NO_ROW["none"],
                    "exit_rule": rule, "entry": entry_type,   # the exit and entry Live ran with, for the reality gap
                    "exit_reason": t.get("exit_reason"), "stop_px": t.get("stop_px"),   # why it closed and
                    "exit_slippage_bps": slippage_bps(out_side, stop, exit_)})   # how far past the stop it filled
    return out


def same_setup(strategy: str, exit_rule: Optional[str], entry: Optional[str]) -> str:
    """B137 follow-up: the paper account that runs Live's setup of that run: Cow Milker, a 1- or 5-minute limit entry,
    the 15- or 5-minute exit; else the plain "<s> fut 10x"."""
    if exit_rule == "cow_milker_tight" and strategy == "breakout":   # its Demo twin
        return "cow milker tight loss"
    if exit_rule in ("cow_milker", "cow_milker_tight"):
        return f"{strategy} cow fut 10x"
    if entry in ("limit1", "limit5"):
        return f"{strategy} limit {entry[5:]}min fut 10x"
    if exit_rule in ("atr_15m", "atr_5m"):
        return f"{strategy} {exit_rule[4:]} fut 10x"
    return f"{strategy} fut 10x"


def reality_gap(trades: List[Dict[str, Any]], strict_since_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """The same signals on paper and Live. Each Live trade is paired with the paper account that ran Live's own
    setup of that run (same_setup: strategy, exit and entry), its trade of the same coin and side opened within JOIN_MS;
    when that account has no such trade, the plain "<s> fut 10x" stands in, labelled "fallback: plain account" (then
    the gap also holds the setup's difference). Per strategy, Live's exit and paper account: n, both averages after
    costs (bps) and the gap (paper minus Live; above 0: paper looks better than Live gets). strict_n: the pairs whose
    paper trade opened after the stricter fills began. B147: the "live mirror" account, which repeats Live's own
    decisions, is tried first, as match "mirror"; it pays Live's own funding of that trade (the paper lab counts none)."""
    paper: Dict[tuple, List[Dict[str, Any]]] = {}
    for t in trades:
        if t.get("source") == "paper" and t.get("net_bps") is not None:
            paper.setdefault((t.get("account"), t.get("coin"), t.get("side")), []).append(t)
    cells: Dict[tuple, List[tuple]] = {}
    used: set = set()   # a mirror trade belongs to one Live trade only
    at = lambda p, mirror: int((p.get("live_ms") if mirror else None) or p["opened_ms"])  # noqa: E731
    for t in trades:
        if t.get("source") != "live" or t.get("net_bps") is None or not t.get("strategy"):
            continue
        want = same_setup(t["strategy"], t.get("exit_rule"), t.get("entry"))
        for account, match in (("live mirror", "mirror"), (want, "same setup"), (f"{t['strategy']} fut 10x", "fallback: plain account")):
            mirror = match == "mirror"   # Live's own fill, the same minute (live_mirror.JOIN_MS), once
            near = [p for p in paper.get((account, t.get("coin"), t.get("side")), [])
                    if abs(at(p, mirror) - int(t["opened_ms"])) <= (MIRROR_JOIN_MS if mirror else JOIN_MS)
                    and not (mirror and p["id"] in used)]
            if near:
                p = min(near, key=lambda p: abs(at(p, mirror) - int(t["opened_ms"])))
                if mirror:
                    used.add(p["id"])
                paid = float(t.get("funding") or 0) / float(t["notional"]) * 1e4 if match == "mirror" and t.get("notional") else 0.0
                cells.setdefault((t["strategy"], t.get("exit_rule") or "?", account, match), []).append(   # the
                    (float(t["net_bps"]), float(p["net_bps"]) + paid,                                       # mirror pays
                     bool(strict_since_ms and p["opened_ms"] >= strict_since_ms)))                          # Live's funding
                break
    out = [{"strategy": s, "live_exit": e, "paper_account": a, "match": how, "n": len(v),
            "live_bps": round(sum(x[0] for x in v) / len(v), 2), "paper_bps": round(sum(x[1] for x in v) / len(v), 2),
            "gap_bps": round(sum(x[1] - x[0] for x in v) / len(v), 2), "strict_n": sum(x[2] for x in v)}
           for (s, e, a, how), v in cells.items()]
    return sorted(out, key=lambda r: -r["n"])


WEEK_MS = 7 * 86_400_000


def _seek_since(fh: Any, since_ms: int, near: int = 1 << 16) -> None:
    """Puts a binary log file (lines in time order) at a line written before since_ms and at most about `near`
    bytes before the first one after it, by halving: some 20 lines read instead of the whole file."""
    lo, hi = 0, os.fstat(fh.fileno()).st_size
    while hi - lo > near:
        mid = (lo + hi) // 2
        fh.seek(mid)
        fh.readline()   # the rest of a line cut in half
        ts = None
        for _ in range(5):   # the first whole line with a time
            try:
                ts = int(json.loads(fh.readline()).get("ts_ms") or 0) or None
                break
            except (ValueError, AttributeError):
                continue
        lo, hi = (mid, hi) if ts is not None and ts < since_ms else (lo, mid)   # unsure: earlier, reads more
    fh.seek(lo)
    if lo:
        fh.readline()


def live_rates(root: Path, learn: Dict[str, Any], now_ms: int) -> Dict[str, Any]:
    """Live's last 7 days, before anything is switched on: of its signal rows, how many the smart filter
    would have left out (smart_takes on today's shared store), and of its model_decision lines with the one model's
    expectation, how many its veto would have let through (more than 0 bps after costs). One pass over Live's log."""
    since, signals, left, judged, passed = now_ms - WEEK_MS, 0, 0, 0, 0
    log = Path(root) / "logs" / "live" / "decisions.jsonl"
    try:
        with log.open("rb") as fh:
            _seek_since(fh, since)   # the last 7 days only, not the whole log
            for e in jsonl_records(fh, log, containing=("signal_row", "model_decision")):
                if not isinstance(e, dict) or int(e.get("ts_ms") or 0) < since:
                    continue
                if e.get("event") == "signal_row" and not e.get("fast") and e.get("strategy"):
                    key = _situation({"inputs": e, "strategy": e["strategy"], "side": "long" if e.get("action") == "LONG" else "short"})
                    signals += 1
                    left += key is not None and not smart_takes(learn, key)[0]
                elif e.get("event") == "model_decision" and (e.get("one_model") or {}).get("expected_bps") is not None:
                    judged += 1
                    passed += float(e["one_model"]["expected_bps"]) > 0
    except OSError:
        pass
    return {"since_ms": since, "signals": signals, "filter_left": left, "veto_judged": judged, "veto_passed": passed}


# ---------- the uses ----------
def smart_takes(table: Dict[str, Any], key: str, least: int = 20) -> tuple:
    """The paper lab's smart account's rule, fed by the shared store: (takes it, why). It takes a signal while its
    situation has fewer than `least` trades (still learning), and after that only where they averaged a profit."""
    said = takes(table, key, least)
    if said is None:
        n = sum(v[0] for v in (table.get(key) or {}).values() if v)
        return True, f"{key}: still learning, {n} of {least} trades in the shared store"
    return said[0], f"{key}: {said[1]}"


def takes(table: Dict[str, Any], key: str, least: int = 20, weight: str = "pooled") -> Optional[tuple]:
    """(takes it, why) from the shared store (learn_table) for this situation, or None while it knows fewer
    than `least` trades there. weight: "pooled" (every trade counts once) or "equal" (each source's own average
    counts the same). The paper lab's smart account and Live's smart filter both decide with this."""
    cell = {s: v for s, v in (table.get(key) or {}).items() if v and v[0]}
    n = sum(v[0] for v in cell.values())
    if n < least:
        return None
    avg = (sum(v[1] / v[0] for v in cell.values()) / len(cell) if weight == "equal" else sum(v[1] for v in cell.values()) / n)
    tag = ", ".join(f"{s} {v[0]}" for s, v in sorted(cell.items()))
    return avg > 0, f"{n} trades in the shared store ({tag}) averaged {avg:+.2f}% after costs"


def learn_table(trades: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, list]]:
    """Use 2: per situation and source, [trades, summed result in % of the money in the trade]. The paper lab's plain
    accounts only (they take every signal of their strategy), and every Live trade."""
    out: Dict[str, Dict[str, list]] = {}
    for t in trades:
        key = _situation(t)
        if key is None or t.get("net_bps") is None or (t["source"] == "paper" and t["account"] != f"{t['strategy']}{PLAIN}"):
            continue
        cell = out.setdefault(key, {}).setdefault(t["source"], [0, 0.0])
        cell[0] += 1
        cell[1] = round(cell[1] + t["net_bps"] / 100, 6)
    return out


def real_costs(trades: List[Dict[str, Any]], cal: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Use 1: Live's real slippage and fees per coin and order type, against fill_sim's calibration."""
    out: Dict[tuple, Dict[str, Any]] = {}
    for t in trades:
        if t["source"] != "live":
            continue
        cell = out.setdefault((t["coin"], t["order"]), {"coin": t["coin"], "order": t["order"], "n": 0, "slips": [], "fees": []})
        cell["n"] += 1
        if t.get("slippage_bps") is not None:
            cell["slips"].append(t["slippage_bps"])
        if t.get("fees") is not None and t.get("notional"):
            cell["fees"].append(abs(t["fees"]) / t["notional"] * 1e4 / 2)   # per side, as fill_sim counts it
    half = cal.get("half_spread_bps") or {}
    rows = []
    for (coin, order), c in sorted(out.items()):
        mid = lambda v: round(sorted(v)[len(v) // 2], 2) if v else None  # noqa: E731
        expect = (half.get(coin, cal.get("default_half_spread_bps")) or 0) * (cal.get("k") or 1) if cal else None
        rows.append({"coin": coin, "order": order, "n": c["n"], "slippage_bps": mid(c["slips"]),
                     "fee_bps": mid(c["fees"]), "sim_slippage_bps": round(expect, 2) if expect is not None else None,
                     "sim_fee_bps": cal.get(f"fee_{'taker' if order == 'market' else 'maker'}_bps") if cal else None})
    return rows


def real_check(root: Path, trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Use 3: per model, which of Live's real trades it would have taken, their result and B32's chance test."""
    import bootstrap
    real = [t for t in trades if t["source"] == "live" and t.get("net_bps") is not None]

    def said(name: str, chosen: List[Dict[str, Any]], note: str = "") -> Dict[str, Any]:
        n = len(chosen)
        ch = bootstrap.chance([t["decision_ms"] for t in chosen], [t["net_bps"] for t in chosen]) if n >= ENOUGH else None
        return {"model": name, "n": n, "of": len(real), "net_bps": round(sum(t["net_bps"] for t in chosen) / n, 2) if n else None,
                "p": (ch or {}).get("p"), "low": (ch or {}).get("low"), "high": (ch or {}).get("high"),
                "note": note or (f"too few trades for a chance test (under {ENOUGH})" if n < ENOUGH else "")}

    out = [said("every real trade (as Live took them)", real)]
    placed = [f for f in (Path(root) / "models").glob("lightgbm_all_*.txt") if not re.search(r"_\d{8}-\d{4}$", f.stem)]
    for f in sorted(placed, key=lambda f: f.stat().st_mtime)[-1:]:   # the one model in place (not a kept copy)
        try:
            import assist
            import lightgbm as lgb
            import numpy as np
            booster = lgb.Booster(model_file=str(f))
            have = [t for t in real if (t.get("inputs") or {}).get("inputs")]
            x = np.asarray([assist.for_model(booster, [_num((t["inputs"]["inputs"]).get(k)) for k in assist.ONE_MODEL_INPUTS])
                            for t in have], dtype=float)
            yes = booster.predict(x) > 0 if len(have) else []
            out.append(said(f"one model ({f.name})", [t for t, y in zip(have, yes) if y],
                            f"{len(have)} of {len(real)} real trades have their input row" if len(have) < len(real) else ""))
        except Exception as e:  # noqa: BLE001  a report only
            out.append({"model": f"one model ({f.name})", "n": 0, "of": len(real), "net_bps": None, "p": None,
                        "low": None, "high": None, "note": f"could not be asked: {type(e).__name__}"})
    return out


def _num(v: Any) -> float:
    return float("nan") if v is None else float(v)


MOVES = ("mae_bps", "mfe_bps", "mae_min", "mfe_min")
MOVE_MAX_MS = 3 * 86_400_000   # up to 44 candle requests a trade; shortcut: a longer one gets none, page if needed


def moves(t: Dict[str, Any], get, sleep=time.sleep) -> Dict[str, Any]:
    """How far a Live trade went against it (mae) and with it (mfe), in bps of its real fill price and never below
    zero, and after how many minutes, from OKX's public 1-minute candles between its open and close, with the replay's
    own function (backtest.excursion), so Live and the replay are measured alike."""
    import backtest as bt
    import missed_signals
    none = dict.fromkeys(MOVES)
    opened, closed = int(t.get("opened_ms") or 0), int(t.get("closed_ms") or 0)
    if not (t.get("inst") and t.get("fill_px") and t.get("side")) or not 0 <= closed - opened <= MOVE_MAX_MS:
        return none
    c1 = [b for b in missed_signals.fetch(get, t["inst"], "1m", opened // 60_000 * 60_000, sleep, until_ms=closed + 60_000)
          if b["ts"] <= closed]
    if not c1:
        return none
    c1[0] = {**c1[0], "o": float(t["fill_px"])}   # from the real fill, not the minute's open
    return bt.excursion(c1, 0, closed, t["side"])


# ---------- the whole ----------
def build(root: Path = ROOT, get=None) -> Dict[str, Any]:
    """get: OKX's public candles (missed_signals.get) for B89's moves of Live trades; None asks nothing (tests)."""
    root = Path(root)
    store = store_dir(root) / "trades.jsonl"
    old = {t["id"]: t for t in _lines(store) if t.get("id")}
    kept = dict(old)
    paper = paper_trades(root)
    mirror = [t for t in paper if t["strategy"] == "mirror"]   # Live's own trades on paper: for the gap only
    kept.update({t["id"]: t for t in (*live_trades(root), *(t for t in paper if t["strategy"] != "mirror"))})   # new beats old, never twice
    for t in kept.values():   # each Live trade's moves, asked once and kept in the store
        if t.get("source") != "live" or "mae_bps" in t:
            continue
        if "mae_bps" in (old.get(t["id"]) or {}):
            t.update({k: old[t["id"]].get(k) for k in MOVES})
        elif get is not None:
            try:
                t.update(moves(t, get))
            except Exception:  # noqa: BLE001  OKX not reachable now: the next rebuild asks again
                pass
    trades = sorted(kept.values(), key=lambda t: (t.get("closed_ms") or 0, t["id"]))
    learn = learn_table(trades)
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "made_s": time.time(),
           "trades": {s: sum(t["source"] == s for t in trades) for s in ("live", "paper")},
           "joined": {s: sum(t["source"] == s and bool(t.get("inputs")) for t in trades) for s in ("live", "paper")},
           "no_row": {why: sum(t.get("no_row") == why for t in trades) for why in NO_ROW.values()},
           "strict_since_ms": _read(root / "logs" / "paper_lab" / "board.json").get("strict_since_ms"),
           "reality_gap": reality_gap(trades + mirror, _read(root / "logs" / "paper_lab" / "board.json").get("strict_since_ms")),
           "one_model_may_train": len(trades) >= ONE_MODEL_MIN, "one_model_min": ONE_MODEL_MIN,
           "costs": real_costs(trades, cal := fill_sim.load(root / "logs" / "training")), "costs_said": fill_sim.ASSUMED if cal.get("starter") else "",
           "real_check": real_check(root, trades), "situations": len(learn),
           "live_7d": live_rates(root, learn, int(time.time() * 1000))}   # for the Live page's switches
    return {"trades": trades, "learn": learn, "summary": out}


def write(root: Path = ROOT, get=None) -> Dict[str, Any]:
    got = build(root, get)
    folder = store_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    files = ((folder / "trades.jsonl", "".join(json.dumps(t, sort_keys=True) + "\n" for t in got["trades"])),
             (folder / "learn.json", json.dumps(got["learn"], indent=1, sort_keys=True)),
             (Path(root) / "logs" / "training" / "experience.json", json.dumps(got["summary"], indent=1)))
    for path, text in files:
        atomic_write(path, text)
    from tools import desk_db   # the same store in the database (a failure is said, never raised)
    desk_db.write(Path(root), "experience", got["trades"])
    return got["summary"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The shared experience of Live and the paper lab (read-only on its sources).")
    ap.add_argument("--root", type=Path, default=ROOT)
    import missed_signals
    s = write(ap.parse_args(argv).root, missed_signals.get)   # OKX's public candles, no key
    print(f"Shared experience: {s['trades']['live']} Live and {s['trades']['paper']} paper trades "
          f"({s['joined']['live']} and {s['joined']['paper']} with their inputs), {s['situations']} situations.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
