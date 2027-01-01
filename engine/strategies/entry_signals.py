"""Vary the entry settings of each training strategy for paired control and variant
tests. Signals only: the caller replays them with the Training's own trade code (backtest / train_entry_model), so the
exit, costs and fills stay the base replay's. Paper research only; nothing here reaches Demo or Live by itself.

  GRID                     strategy -> entry setting -> its values in order (the native value is one of them)
  defaults(strategy, an)   the native entry values the Training replay uses (an: the settings' "analyst" part)
  signals(c1, c5, strategy, params, cutoff, cost_bps, symbol, lo, hi)
                           the Training's signal dictionaries ({"i", "action", "strategy", "score", "raw", "c5_end",
                           "exit_i" for ema5}) decided in [lo, hi) ms, post-cost score >= cutoff
  SUPPORTED / BLOCKED      what can be varied, and why the rest cannot

breakout and accel run the native backtest.signals_each with the varied config. trend_long / trend_short vary only the
minimum move as a multiple of the round-trip cost (native: 2x); the score still pays the real cost. ema5 varies the
entry EMAs; its label exit stays the next opposite 9/21 cross for every arm, and a cross on a forming or gapped 5m bar,
or without the next 1m open to fill at, is no signal. CUTOFFS: the bot's 0.30 and the scanner's 0.60, each applied to
control and variant alike. Not investment advice.
"""
from __future__ import annotations

import bisect
import math
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import backtest as bt  # noqa: E402
from analyst import LONG, SHORT, AnalystConfig  # noqa: E402
from scanner_analyst import AccelConfig, trend_signals  # noqa: E402

GRID: Dict[str, Dict[str, tuple]] = {
    "breakout": {"range_bars": (10, 15, 20, 30, 45), "breakout_buffer_pct": (0.0002, 0.0005, 0.001, 0.002),
                 "volume_lookback": (10, 15, 20, 30, 45)},
    "accel": {"accel_bars": (2, 3, 4, 5), "baseline_bars": (30, 45, 60),
              "min_vol_ratio": (1.2, 1.5, 2.0, 2.5, 3.0), "min_move_pct": (0.001, 0.0015, 0.0025, 0.004)},
    "trend_long": {"min_move_multiple": (1.0, 1.5, 2.0, 3.0, 4.0)},
    "trend_short": {"min_move_multiple": (1.0, 1.5, 2.0, 3.0, 4.0)},
    "ema5": {"fast": (5, 7, 9, 12, 15), "slow": (15, 18, 21, 26, 34)},
}
SUPPORTED = tuple(GRID)
BLOCKED = {
    "ema": "EMA 9/21 on 1m bars is not in the scheduled Training base (rule_test.STRATEGIES leaves it out: it floods), "
           "so there is no control arm to pair a variant with",
    "snapback": "Demo only. It brings its own stop, target and time "
                "limit that the base replay does not model",
    "bounce": "Demo only. It needs the live 24-hour low and its own stop, "
              "target and time limit that the base replay does not model",
}
CUTOFFS = (0.30, 0.60)
EMA_CONTROL = (9, 21)   # the label exit of every ema5 arm
TREND_NATIVE = 2.0      # scanner_analyst.trend_signals: net move >= 2 x the round-trip cost
M1, M5, WINDOW = bt.M1, bt.M5, bt.WINDOW


def defaults(strategy: str, analyst: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The native entry values of this strategy, every one the signals use. breakout: AnalystConfig with the
    settings' analyst values (analyst; None = the dataclass defaults), min_score and sentiment left out (the cutoff and
    the replay set those); accel: AccelConfig's defaults (the Training replay ignores the settings for accel)."""
    _check(strategy)
    if strategy == "breakout":
        an = AnalystConfig(**{k: v for k, v in (analyst or {}).items() if k in AnalystConfig.__dataclass_fields__})
        return {f.name: getattr(an, f.name) for f in fields(an) if f.name != "min_score" and not f.name.startswith("sentiment")}
    if strategy == "accel":
        return {f.name: getattr(AccelConfig(), f.name) for f in fields(AccelConfig)}
    if strategy == "ema5":
        return dict(zip(("fast", "slow"), EMA_CONTROL))
    return {"min_move_multiple": TREND_NATIVE}


def _check(strategy: str) -> None:
    if strategy not in GRID:
        why = BLOCKED.get(strategy, "not a Training strategy")
        raise ValueError(f"{strategy}: {why}")


def signals(c1: List[Dict[str, Any]], c5: List[Dict[str, Any]], strategy: str, params: Dict[str, Any], cutoff: float,
            cost_bps: float, symbol: str, lo: int, hi: int) -> List[Dict[str, Any]]:
    """The strategy's signals with these entry values (the full set defaults() gives, any value changed), decided in
    [lo, hi) ms (a bar's close), each bar using only bars up to it. A wrong name or value stops, never a guess."""
    _check(strategy)
    want = defaults(strategy)
    if set(params) != set(want):
        raise ValueError(f"{strategy}: params must be exactly {sorted(want)}, got {sorted(params)}")
    if not (math.isfinite(cutoff) and math.isfinite(cost_bps) and cost_bps >= 0):
        raise ValueError("cutoff and cost_bps must be finite, cost_bps >= 0")
    only = {strategy: [(lo, hi)]}
    if strategy in ("breakout", "accel"):
        an = AnalystConfig(**params, min_score=cutoff) if strategy == "breakout" else AnalystConfig(min_score=cutoff)
        ac = AccelConfig(**params) if strategy == "accel" else AccelConfig()
        return bt.signals_each(c1, c5, an, ac, cutoff, cost_bps, symbol, [strategy], only)[strategy]
    if strategy == "ema5":
        return _ema5(c1, c5, int(params["fast"]), int(params["slow"]), cutoff, cost_bps, lo, hi)
    mult = float(params["min_move_multiple"])
    if not (math.isfinite(mult) and mult > 0):
        raise ValueError("min_move_multiple must be > 0")
    # native trend_signals asks move >= 2 x its cost: scaling only that cost moves the gate, the score keeps the real cost
    if mult == TREND_NATIVE:   # the control is the native call itself
        return bt.signals_each(c1, c5, AnalystConfig(min_score=cutoff), AccelConfig(), cutoff, cost_bps, symbol,
                               [strategy], only)[strategy]
    side = LONG if strategy == "trend_long" else SHORT
    gate = trend_signals(c1, cost_bps * mult / TREND_NATIVE, side)
    starts5, out = [b["ts"] for b in c5], []
    for i in sorted(gate):
        if WINDOW <= i < len(c1) - 1 and lo <= c1[i]["ts"] + M1 < hi and c1[i + 1]["ts"] == c1[i]["ts"] + M1:
            net = 1.0 - 0.01 * cost_bps
            if net >= cutoff:
                out.append({"i": i, "action": side, "strategy": strategy, "score": round(net, 4), "raw": 1.0,
                            "c5_end": bisect.bisect_right(starts5, c1[i]["ts"] + M1 - M5)})
    return out



def _ema5(c1, c5, fast, slow, cutoff, cost_bps, lo, hi) -> List[Dict[str, Any]]:
    if not 1 <= fast < slow:
        raise ValueError(f"ema5: need 1 <= fast < slow, got {fast}/{slow}")
    ts1, starts5 = [b["ts"] for b in c1], [b["ts"] for b in c5]
    at = {b["ts"]: n for n, b in enumerate(c1)}

    def to_1m(k):   # a 5m cross is known at the close of the last 1m bar inside that 5m bar
        return bisect.bisect_left(ts1, c5[k]["ts"] + M5) - 1

    def closed(k):   # the 5m bar and the one before it: complete, consecutive, confirmed
        if k < 1 or c5[k - 1]["ts"] != c5[k]["ts"] - M5:
            return False
        for t in range(c5[k - 1]["ts"], c5[k]["ts"] + M5, M1):
            n = at.get(t)
            if n is None or str(c1[n].get("confirm", "1")) != "1":
                return False
        return True

    exits = sorted((to_1m(k), a) for k, a in bt.ema_crosses(c5, *EMA_CONTROL).items() if closed(k))
    net = bt.EMA_SCORE - 0.01 * cost_bps
    out = []
    for k, act in sorted(bt.ema_crosses(c5, fast, slow).items()):
        i = to_1m(k)
        if not (WINDOW <= i < len(c1) - 1 and lo <= c1[i]["ts"] + M1 < hi and net >= cutoff and closed(k)
                and c1[i + 1]["ts"] == c1[i]["ts"] + M1):
            continue
        ex = next((j for j, a in exits if j > i and a != act), None)
        s = {"i": i, "action": act, "strategy": "ema5", "score": round(net, 4), "raw": bt.EMA_SCORE,
             "c5_end": bisect.bisect_right(starts5, c1[i]["ts"] + M1 - M5)}
        if ex is not None:
            s["exit_i"] = ex
        out.append(s)
    return out
