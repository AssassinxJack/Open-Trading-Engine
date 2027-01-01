"""The random-entry test (U17 idea B). Is accel's edge more than luck?

Accel's trades on BTC and ETH over the newest year of downloaded candles, against SETS sets of random entries: the
same coins, the same number of trades and the same sides per coin, the same exit rule, costs and funding (the rule
test's defaults and B82's real funding), only the entry minute drawn at random. Seeds are fixed, so each round draws
the same minutes on the same candles. Result: accel's mean per trade against the random sets' means, and how many it
beat. Writes logs/training/random_entry.json for the training page. A report only: nothing here touches the bot.

  .venv\\Scripts\\python.exe tools\\random_entry.py
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import backtest as bt  # noqa: E402
import binance_candles as bc  # noqa: E402
import train_entry_model as tm  # noqa: E402

COINS = ("BTCUSDT", "ETHUSDT")
SETS = 20
M1, M5 = 60_000, 300_000
MATCH_MS = 60 * M1


def matched_minutes(root, counts, excluded, start, end, fixed_cost, max_positions):
    """Draw eligible minutes uniformly in each coin, side, BTC situation and exact UTC hour."""
    from array import array

    import numpy as np
    import adaptive_exit
    import executable
    import rule_test as rt
    from tools.frozen_round import TrainingPaused

    if not counts:
        return {}
    folder = root / "data" / "klines"
    btc = bc.load(folder, "BTCUSDT", "1m", start - 32 * tm.DAY, end)
    if not btc:
        return {}
    origin = btc[0]["ts"]
    closes = array("d", [float("nan")]) * ((btc[-1]["ts"] - origin) // M1 + 1)
    for candle in btc:
        closes[(candle["ts"] - origin) // M1] = candle["c"]
    src, wild = {"btc": (origin, closes)}, {}
    del btc
    settings = tm.settings("auto_bodem")
    candidates = []
    coins = sorted({key[0] for key in counts})
    for coin_index, symbol in enumerate(coins):
        TrainingPaused.check()
        groups = sorted(key for key in counts if key[0] == symbol)
        c1 = bc.load(folder, symbol, "1m", start - tm.WARM, end + tm.TAIL)
        if len(c1) < bt.WINDOW + 2:
            continue
        c5 = bt.to_5m(c1)
        starts5 = [b["ts"] for b in c5]
        far = tm.far_levels(folder, symbol, through_ms=end)
        funding = tm.xi.funding(root / "data", symbol)
        starts = np.fromiter((candle["ts"] for candle in c1), dtype=np.int64, count=len(c1))
        for key in groups:
            TrainingPaused.check()
            _, side, situation, hour = key
            lo, hi = max(start, hour), min(end, hour + MATCH_MS)
            lo_idx, hi_idx = np.searchsorted(starts, (lo - M1, hi - M1))
            indices = list(range(max(bt.WINDOW, lo_idx), min(len(c1) - 1, hi_idx)))
            random.Random(f"B392:{symbol}:{side}:{situation}:{hour}").shuffle(indices)
            wanted = counts[key]
            for i in indices:
                decision = int(starts[i]) + M1
                if starts[i + 1] != decision or decision in excluded.get((symbol, side), ()):
                    continue
                trend = side * rt.btc_move(src, decision, rt.TREND["btc_30d_pct"])
                if adaptive_exit.situation(trend, rt.btc_wild(src, decision, wild)) != situation:
                    continue
                signal = {"i": i, "action": bt.LONG if side > 0 else bt.SHORT,
                          "strategy": "breakout", "score": 0.0, "raw": 0.0,
                          "c5_end": bisect.bisect_right(starts5, decision - M5)}
                trade, _ = tm.replay_signal(c1, c5, signal, settings, fixed_cost, 1.0, far, funding)
                if trade is None or trade["reason"] in ("open_at_end", "no_data"):
                    continue
                candidates.append((key, coin_index, decision, trade["hold_min"], trade["net_bps"]))
                wanted -= 1
                if not wanted:
                    break
    if not candidates:
        return {}
    keys, coin, ms, hold, net = zip(*candidates)
    ms = np.asarray(ms)
    chosen = executable.view(np.zeros(len(ms)), np.asarray(coin), ms, executable.ends(ms, hold),
                             np.zeros(len(ms)), max_pos=max_positions)
    matched = defaultdict(list)
    for i in np.flatnonzero(chosen):
        matched[keys[i]].append((int(ms[i]), float(net[i])))
    return matched


def coin(c1: List[Dict[str, Any]], s: Dict[str, Any], cost: float, f8: float, far, src, span: tuple,
         sym: str, sets: int) -> tuple:
    """(accel's net per trade, [each random set's nets]) on one coin's candles."""
    one = {**s, "analyst": {**s["analyst"], "strategies": ["accel"]}}
    funding = (src or {}).get("funding")
    rows = tm.build_dataset({sym: c1}, one, cost, f8, far={sym: far}, span=span, funding_rows=funding)
    c5 = bt.to_5m(c1)
    starts5 = [b["ts"] for b in c5]
    lo = max(bt.WINDOW, bisect.bisect_left(c1, span[0] - M1, key=lambda b: b["ts"]))   # decided inside the span
    hi = min(len(c1) - 2, bisect.bisect_left(c1, span[1] - M1, key=lambda b: b["ts"]) - 1)
    out: List[List[float]] = []
    for k in range(sets):
        rng = random.Random(f"{k}:{sym}")   # fixed: the same minutes every round on the same candles
        got = []
        for r in rows:
            j = rng.randint(lo, hi)
            sg = {"i": j, "action": r["signal"]["action"], "strategy": "accel", "score": 0.0, "raw": 0.0,
                  "c5_end": bisect.bisect_right(starts5, c1[j]["ts"] + M1 - M5)}
            got.append(tm.replay_signal(c1, c5, sg, s, cost, f8, far, funding)[0]["net_bps"])
        out.append(got)
    return [r["net_bps"] for r in rows], out


def run(folder: Path, data: Path | None, rule: str, cost: float, f8: float, coins=COINS, sets: int = SETS) -> Dict[str, Any]:
    s = tm.settings(rule)
    accel: List[float] = []
    rand: List[List[float]] = [[] for _ in range(sets)]
    used = []
    for sym in coins:
        fs = bc.files(folder, sym, "1m")
        if not fs:
            print(f"  {sym}: no 1m candles in {folder}, left out", flush=True)
            continue
        start = fs[-1][0] + bc.MONTH_MS - tm.YEAR   # the newest year: binance_years gives it as one span
        for _sym, c1, far, src, span in tm.binance_years(folder, [sym], start, data):
            t = time.time()
            mine, theirs = coin(c1, s, cost, f8, far, src, span, sym, sets)
            accel += mine
            for k, got in enumerate(theirs):
                rand[k] += got
            used.append(sym)
            print(f"  {sym}: accel {len(mine)} trades, {sets} random sets in {time.time() - t:.0f}s", flush=True)
    means = [round(statistics.mean(g), 2) if g else None for g in rand]
    mean = round(statistics.mean(accel), 2) if accel else None
    beat = sum(1 for m in means if m is not None and mean is not None and mean > m)
    if mean is None:
        said = "accel gave no trade on these coins: no verdict"
    else:
        said = (f"accel {mean:+.1f} bps per trade over {len(accel)} trades; it beat {beat} of {sets} random sets "
                f"(their means {min(means):+.1f} to {max(means):+.1f} bps)")
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "coins": sorted(set(used)), "rule": rule, "cost_bps": cost,
            "trades": len(accel), "accel_bps": mean, "random_bps": means, "beat": beat, "sets": sets, "said": said}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B83: accel against random entries (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--rule", default="auto_bodem", help="the exit rule, as the learning round replays")
    ap.add_argument("--fee-bps", type=float, default=5.0)   # the rule test's defaults
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--funding-bps-8h", type=float, default=1.0)
    a = ap.parse_args(argv)
    root = Path(a.root)
    got = run(root / "data" / "klines", root / "data", a.rule, 2 * (a.fee_bps + a.slip_bps), a.funding_bps_8h)
    out = root / "logs" / "training"
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "random_entry.json", json.dumps(got))
    print(f"Random-entry test (B83): {got['said']}. A report only; not investment advice.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
