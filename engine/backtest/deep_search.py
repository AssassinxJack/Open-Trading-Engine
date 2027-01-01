"""The older strategies that have their own code in deep_search.rs: their numbers in the order the rule reads them.

`tape` gives every signal with its result, one by one, as today's Python replay does: the proof that both are the same to the last bit.
"""
from __future__ import annotations

import ctypes
import itertools

import numpy as np

from engine.backtest import engine

# strategy: (its rule in deep_search.rs, how a trade ends beside its exit rule, {number: (today, values to try)}, fixed numbers).
RULE, TREND, CROSS5, CROSS1 = range(4)
TABLE = {
    "breakout": (0, RULE, {"range_bars": (15, (10, 15, 20, 30, 45, 60)), "breakout_buffer_pct": (0.0005, (0.0002, 0.0005, 0.001, 0.002)),
                           "volume_lookback": (15, (10, 15, 20, 30, 45)), "max_range_pct": (0.03, (0.015, 0.03, 0.06))}, (0.45, 0.35, 0.20)),
    # min_vol_ratio 3.0 of entry_signals.GRID divides by zero in accel_signal, so it cannot be tried.
    "accel": (1, RULE, {"accel_bars": (3, (2, 3, 4, 5)), "baseline_bars": (60, (30, 45, 60)), "min_vol_ratio": (1.5, (1.2, 1.5, 2.0, 2.5)),
                        "min_move_pct": (0.0015, (0.001, 0.0015, 0.0025, 0.004))}, ()),
    "trend_long": (2, TREND, {"min_move_multiple": (2.0, (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0))}, (1.0,)),
    "trend_short": (2, TREND, {"min_move_multiple": (2.0, (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0))}, (-1.0,)),
    "ema5": (3, CROSS5, {"fast": (9, (5, 7, 9, 12, 15)), "slow": (21, (15, 18, 21, 26, 34))}, ()),
    "ema": (4, CROSS1, {"fast": (9, (5, 7, 9, 12, 15)), "slow": (21, (15, 18, 21, 26, 34))}, ()),
    "channel_breakout": (5, RULE, {"bars": (5, (3, 4, 5, 7, 10, 15, 20))}, ()),
    "snapback": (6, RULE, {"move_bars": (30, (15, 30, 45, 60)), "min_move_pct": (0.02, (0.015, 0.02, 0.03, 0.04)), "turn_bars": (3, (2, 3, 5)),
                           "max_retraced": (1 / 3, (0.2, 1 / 3, 0.45))}, (0.5, 0.006)),
    "bounce": (7, RULE, {"sweep_bars": (15, (5, 10, 15, 30, 45)), "max_stop_pct": (0.02, (0.01, 0.015, 0.02, 0.03)),
                         "low_hours": (24, (12, 24, 48, 72))}, (0.001, 0.80)),
    "vol_breakout": (8, RULE, {"range_share": (0.5, (0.25, 0.35, 0.5, 0.7, 1.0, 1.4))}, ()),
    "nr7_breakout": (9, RULE, {"days": (7, (4, 5, 6, 7, 9))}, ()),
    "session_breakout": (10, RULE, {"last_hour": (7, (4, 7, 10, 14)), "range_hours": (1, (1, 2, 3))}, ()),
    "turtle_soup": (11, RULE, {"bars": (20, (10, 15, 20, 30, 40, 55))}, ()),
    "supertrend_4h": (12, RULE, {"atr_bars": (10, (7, 10, 14, 20)), "factor": (3, (1.5, 2, 3, 4))}, ()),
    "vix_fix": (13, RULE, {"high_bars": (22, (14, 22, 30)), "band_bars": (20, (14, 20, 30)), "range_bars": (50, (35, 50, 70)),
                           "share": (0.85, (0.8, 0.85, 0.9)), "deviations": (2, (1.5, 2, 2.5))}, ()),
    "kama_trend": (14, RULE, {"bars": (14, (7, 10, 14, 20, 30)), "efficiency": (0.3, (0.2, 0.3, 0.4, 0.5))}, (2 / 3, 2 / 31)),
    "streak_4h": (15, RULE, {"closes": (3, (2, 3, 4, 5, 6))}, ()),
    "residual_btc": (16, RULE, {"regression_bars": (180, (90, 135, 180)), "sum_bars": (42, (18, 30, 42)), "threshold": (1.5, (1.0, 1.5, 2.0, 2.5))}, ()),
    "tsmom_1d": (17, RULE, {"threshold": (0.5, (0.25, 0.5, 0.75, 1.0)), "sigma_days": (30, (20, 30))}, ()),
    "camarilla_fade": (18, RULE, {"reach": (1.1, (0.7, 0.9, 1.1, 1.4, 1.8))}, ()),
    "rsi2_pullback": (19, RULE, {"rsi_bars": (2, (2, 3, 4)), "low": (10, (5, 10, 15, 20)), "mean_hours": (200, (100, 150, 200))}, ()),
    "taker_divergence": (20, RULE, {"hours": (24, (12, 18, 24, 36, 48))}, ()),
    "vwap_reclaim": (21, RULE, {"deviations": (2, (1.5, 2, 2.5, 3)), "cost_multiple": (3, (2, 3, 5, 8))}, ()),
    "ichimoku_4h": (22, RULE, {"turn": (9, (7, 9, 12)), "base": (26, (20, 26, 34)), "far": (52, (40, 52, 68))}, ()),
    "funding_extreme": (23, RULE, {"deviations": (2.5, (1.5, 2, 2.5, 3)), "settlements": (90, (60, 90, 120))}, ()),
    "outside_bar_4h": (24, RULE, {}, ()),
    "pivot_fade_4h": (25, RULE, {"before": (4, (2, 3, 4, 6, 8)), "after": (2, (1, 2, 3))}, ()),
    "weekend_long": (26, RULE, {}, ()),
    "rsi_divergence": (27, RULE, {"rsi_bars": (14, (9, 14, 21)), "before": (5, (3, 5, 8)), "after": (3, (2, 3, 5)), "least_apart": (5, (5,)),
                                  "most_apart": (60, (40, 60)), "low": (30, (25, 30, 35))}, ()),
}

ROW = np.dtype([("setting", "i8"), ("i", "i8"), ("long", "i8"), ("raw", "f8"), ("net", "f8", (2,)), ("known", "i8", (2,))])


def today(name):
    return name, {number: now for number, (now, _) in TABLE[name][2].items()}


def settings(names=TABLE):
    """[(strategy, {number: value})] of the whole table, one strategy after another."""
    out = []
    for name in names:
        numbers = TABLE[name][2]
        for values in itertools.product(*(tries for _, tries in numbers.values())):
            one = dict(zip(numbers, values))
            if "fast" not in one or one["fast"] < one["slow"]:
                out.append((name, one))
    return out


def tape(symbol, ts, cols, gone, span, tried, *, older, funding, cal, room):
    """The signals of these settings decided in span: minute, side, score, and per exit the net result and when it was known (0: no result)."""
    if len(ts) <= engine.bt.WINDOW + 2:
        return np.zeros(0, dtype=ROW)
    asked = (engine.Setting * len(tried))(*(engine.Setting(TABLE[name][0], TABLE[name][1], (ctypes.c_double * 8)(*map(float, one.values()), *TABLE[name][3])) for name, one in tried))
    weeks = int(ts[-1]) // engine.eb.WEEK + 1
    shape, rows = (len(tried), len(engine.OWN_EXITS), weeks), np.zeros(room, dtype=ROW)
    book = np.zeros(shape), np.zeros(shape, np.int64), np.zeros(shape, np.int64)
    made, alive = engine.job(symbol, ts, cols, gone, funding, cal, rules=engine.exit_rules(engine.OWN_EXITS), exits=len(engine.OWN_EXITS), asked=asked, span=span,
                             older=older, weeks=(0, weeks, *book), rows=rows)
    got = engine.library().deep_search_v1(ctypes.byref(made))
    del alive
    if got < 0 or got > room:
        raise RuntimeError(f"the engine does not know this setting: {tried[-2 - got]}" if got <= -2 else f"the engine stopped, or {got} rows did not fit")
    return rows[:got]
