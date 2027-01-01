"""Run a three-level Demo model alongside a static control on the same entries.

The model is Training's newest frozen F1 policy (strategy_selector.COMBINED, "selector_b128"): level 1 the strategy
selector (which strategy and exit per signal, or no trade; its choices include level 3's searched B131 versions, its
"discoveries"), level 2 the B128 adaptive exit. Its account learns from its own closed trades between rounds:

- margin: the frozen margin (set each round by strategy_selector.adaptive_margin) moves by MARGIN_STEP_BPS: up after
  ADAPT_N closed trades that lost on average, down after ADAPT_N that won, and down once per idle day when signals came
  but none passed. Bounds: never below 0 in all, never more than MARGIN_UP_BPS above the frozen value. A frozen
  "no trade" margin (strategy_selector.NO_TRADE_MARGIN) never moves.
- exit: after ADAPT_N closed trades on the same entries, when the adaptive exits made less than the control's fixed
  exit on those very signals, the model falls back to the control's exit until the next frozen version.

Every step is written to the account ("adapt": before, after, evidence) and shown on the Demo page. Never adapts:
leverage, size, max positions, the stop every position keeps (the lab's own rules), Live (nothing here reaches Live;
the Put on Live button refuses these accounts). Decisions use only the signal at its close: no look-ahead.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

KIND = "selector_b128"
FIXED_EXIT = "auto_bodem"     # the control's exit: the static exit every B128 version is judged against
ADAPT_N = 20                  # closed trades per learning step
MARGIN_STEP_BPS = 25.0
MARGIN_UP_BPS = 500.0
IDLE_MS = 86_400_000
NO_TRADE_MARGIN = 100_000.0   # strategy_selector.NO_TRADE_MARGIN (kept equal by a test)
LOG_KEEP = 50


def names(cid: str) -> Dict[str, str]:
    return {"model": f"three-level model {cid[:8]} fut 10x (unproven)",
            "control": f"three-level control {cid[:8]} fut 10x (unproven)"}


def newest(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The newest frozen three-level candidate Training offered (selector + adaptive exit, with level 3's discoveries)."""
    got = [c for c in candidates if isinstance(c, dict) and c.get("kind") == KIND and isinstance(c.get("id"), str)
           and isinstance(c.get("frozen_ms"), int)]
    return max(got, key=lambda c: (c["frozen_ms"], c["id"])) if got else None


def fresh_state() -> Dict[str, Any]:
    return {"margin_shift_bps": 0.0, "exit": "adaptive", "step_trades": [], "pairs": {}, "last_entry_ms": None,
            "idle_from_ms": None, "log": []}


def _note(st: Dict[str, Any], now: int, what: str, before, after, evidence: str) -> None:
    st["log"] = (st.get("log") or [])[-(LOG_KEEP - 1):] + [
        {"ms": int(now), "at": time.strftime("%Y-%m-%d %H:%M", time.gmtime(now / 1000)), "what": what,
         "before": before, "after": after, "evidence": evidence}]


def decide(acct: Dict[str, Any], decisions: List[Dict[str, Any]], b128_exit) -> List[Dict[str, Any]]:
    """The model account's decisions with its learned margin shift and exit mode applied. b128_exit(strategy, coin)
    gives the adaptive exit of a signal the frozen margin left out (a shift down may take it)."""
    st = acct.setdefault("adapt", fresh_state())
    out = []
    for d in decisions:
        d = dict(d)
        score, margin = d.get("score_bps"), d.get("margin_bps")
        if score is not None and margin is not None and float(margin) < NO_TRADE_MARGIN:
            used = max(0.0, float(margin) + st["margin_shift_bps"])
            if score - used > 0:
                exit_ = d.get("exit") or b128_exit(d["strategy"], d["coin"])
                if exit_ is not None:
                    d.update(action="trade", exit=exit_, why=f"predicted net above its learned margin {used:.0f} bps")
            elif d.get("action") == "trade":
                d.update(action="no trade", exit=None, why=f"below its learned margin {used:.0f} bps: no trade")
            d["margin_bps"] = used
        if d.get("action") == "trade" and st["exit"] == "fixed":
            d.update(exit=FIXED_EXIT, why=d["why"] + "; the control's exit (its adaptive exits lost to it in Demo)")
        out.append(d)
    return out


def control(decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The static control: the model's very entries, every one with the fixed exit."""
    return [{**d, "exit": FIXED_EXIT, "why": "the model's entry, the fixed exit (static control)"}
            if d.get("action") == "trade" else dict(d) for d in decisions]


def idle(acct: Dict[str, Any], decisions: List[Dict[str, Any]], now: int) -> None:
    """Once per idle day with signals but no entry, the margin steps down (it must make trades to learn)."""
    st = acct.setdefault("adapt", fresh_state())
    if any(d.get("action") == "trade" for d in decisions):
        st["last_entry_ms"], st["idle_from_ms"] = int(now), None
        return
    frozen = (acct.get("experiment") or {}).get("margin_bps")
    if frozen is None or float(frozen) >= NO_TRADE_MARGIN or not any(d.get("score_bps") is not None for d in decisions):
        return
    frozen = float(frozen)
    start = next((v for v in (st.get("idle_from_ms"), st.get("last_entry_ms")) if v is not None), int(now))
    st["idle_from_ms"] = start
    if now - start >= IDLE_MS and frozen + st["margin_shift_bps"] > 0:
        before = st["margin_shift_bps"]
        st["margin_shift_bps"] = max(-frozen, before - MARGIN_STEP_BPS)
        st["idle_from_ms"] = int(now)
        _note(st, now, "margin shift (bps)", before, st["margin_shift_bps"],
              f"signals for {(now - start) / 3_600_000:.0f} h, none above the margin {frozen + before:.0f} bps")


def _bps(t: Dict[str, Any]) -> float:
    return float(t["net"]) / float(t["notional"]) * 1e4 if t.get("notional") else 0.0


def learn(lab: Dict[str, Any], closed: List[Dict[str, Any]], now: int) -> int:
    """Each closed trade of a three-level account steers its model: the margin after ADAPT_N trades, the exit after
    ADAPT_N same-signal pairs with its control. Returns the number of learning steps taken."""
    steps = 0
    by_name = {a["name"]: a for a in lab.get("accounts") or [] if a.get("three_level")}
    for t in closed:
        acct = by_name.get(t.get("account"))
        if acct is None:
            continue
        model = acct if acct["three_level"] == "model" else by_name.get(acct.get("pair_of"))
        if model is None:
            continue
        st = model.setdefault("adapt", fresh_state())
        sid = t.get("signal_id")
        if sid:
            pair = st["pairs"].setdefault(sid, {})
            pair[acct["three_level"]] = _bps(t)
        if acct is not model:
            continue
        st["step_trades"].append(_bps(t))
        if len(st["step_trades"]) >= ADAPT_N:
            mean = sum(st["step_trades"]) / len(st["step_trades"])
            before = st["margin_shift_bps"]
            frozen = float((model.get("experiment") or {}).get("margin_bps") or 0.0)
            if mean < 0:
                st["margin_shift_bps"] = min(MARGIN_UP_BPS, before + MARGIN_STEP_BPS)
            else:
                st["margin_shift_bps"] = max(-frozen, before - MARGIN_STEP_BPS)
            _note(st, now, "margin shift (bps)", before, st["margin_shift_bps"],
                  f"its last {len(st['step_trades'])} closed trades: {mean:+.1f} bps a trade after costs")
            st["step_trades"] = []
            steps += 1
    for model in (a for a in by_name.values() if a["three_level"] == "model"):
        st = model.setdefault("adapt", fresh_state())
        both = [p for p in st["pairs"].values() if "model" in p and "control" in p]
        if st["exit"] == "adaptive" and len(both) >= ADAPT_N:
            mine = sum(p["model"] for p in both) / len(both)
            fixed = sum(p["control"] for p in both) / len(both)
            if mine < fixed:
                st["exit"] = "fixed"
                _note(st, now, "exit", "adaptive", "fixed",
                      f"{len(both)} same entries: adaptive exits {mine:+.1f} bps a trade, the control's {fixed:+.1f}")
                steps += 1
            st["pairs"] = {}
        elif len(st["pairs"]) > 4 * ADAPT_N:   # bounded: pairs whose other arm never closed
            st["pairs"] = dict(list(st["pairs"].items())[-2 * ADAPT_N:])
    return steps


def shown(acct: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What the Demo page shows of an account's self-adjustment."""
    if acct.get("three_level") != "model":
        return None
    st = acct.get("adapt") or fresh_state()
    return {"margin_shift_bps": st["margin_shift_bps"], "exit": st["exit"], "log": (st.get("log") or [])[-5:]}
