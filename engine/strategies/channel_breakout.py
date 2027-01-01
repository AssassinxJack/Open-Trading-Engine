"""TradingView's published "Channel BreakOut Strategy" as a frozen, replay-only research benchmark.

Source: https://www.tradingview.com/support/solutions/43000599828-channel-breakout-strategy/
  upBound = ta.highest(high, 5); downBound = ta.lowest(low, 5); if notna(close[5]):
  strategy.entry long, stop = upBound + mintick; strategy.entry short, stop = downBound - mintick.
Frozen here on completed 4h bars, length 5, no Pine copied:
  - Orders are set at the close of 4h bar k-1 from bars k-5..k-1 (completed bars only) and rest through bar k.
    Bar k-6 must exist in the same unbroken run of bars (Pine's notna(close[length])).
  - The stops are checked minute by minute inside bar k, as a resting exchange stop would trigger. A fill is at the
    level, or at the minute's open when that open is already beyond it (a gap: never better than the open).
  - Stop and reverse: always in the market after the first fill. Each side fills at most once per 4h bar, never
    while already in that direction (pyramiding 0).
  - Conservative both-side rule: a minute that touches both stops fills both, the stop against the open position
    first (when flat, the stop nearer the minute's open first; an exact tie fills the long first), so the whipsaw
    loss is always taken. The second fill of such a minute is stamped 1 ms later only to keep the order.
  - A missing 4h bar ends the run: the open trade is left out as unfinished ("data_gap"), like one open at the end.
The adaptation (its own frozen id, never mixed with the reference): the minute a stop level is first crossed is a
signal, entered at the next minute's open with the fixed atr_1u exit that paper_recipes supports; a minute that
first crosses both levels gives no signal. The controls are B187's donchian_breakout/base and today's breakout at
the 0.60 cut, both with atr_1u, replayed through entry_search.rows_for exactly as B187 does.
Research only: nothing here is offered to Demo or Live. Results: logs/training/research/<strategy_id>.json,
both written together under one run_id (code, pinned data, coins, cap, cost calibration, funding files, window);
a run is done only when both files carry it. A coin-month with missing, non-finite or non-positive candles is left
out of every arm, with its reason. run() stops at entry_search's 20-minute budget and writes nothing then.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from bisect import bisect_right
from decimal import Decimal
from pathlib import Path

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

SOURCE = "https://www.tradingview.com/support/solutions/43000599828-channel-breakout-strategy/"
LENGTH, TF = 5, 240
REFERENCE = "b248_tv_channel_breakout_len5_4h_sar"
ADAPTATION = "b248_tv_channel_breakout_len5_4h_atr1u_adaptation"
DONCHIAN = "b187_donchian_breakout_base_atr1u"
BREAKOUT = "breakout_fixed_cut060_atr1u"
HOME = "research"
UNFINISHED = ("data_gap", "open_at_end")
M1 = 60_000


def tick_of(c1) -> float:
    """The price step: the most decimals seen in the first 2,000 candles.
    shortcut: inferred from the candle prices (OKX's tickSz is not in the archive); one tick changes a level by
    a few millionths of the price, so pass the instrument's tickSz when it is ever stored with the candles."""
    places = max((max(0, -Decimal(repr(float(r[k]))).normalize().as_tuple().exponent)
                  for r in c1[:2000] for k in ("o", "h", "l", "c") if math.isfinite(r[k])), default=0)
    return 10.0 ** -min(places, 8)


def _runs(c1, length, tick, check=None):
    """Yield (k, bars, up, down) for every 4h bar k whose stop orders the source would have resting."""
    from tools import market_hypotheses as mh

    bars = mh._bars(c1, TF, check)
    for k in range(length + 1, len(bars)):
        if check:
            check()
        if bars[k - length - 1]["seg"] != bars[k]["seg"]:
            continue
        prior = bars[k - length:k]
        yield k, bars, max(b["h"] for b in prior) + tick, min(b["l"] for b in prior) - tick


def reference_events(c1, length=LENGTH, tick=None, check=None):
    """(fills, trades) of the published rule. fills: {"i", "ts", "side", "px", "order"} in time order. trades:
    {"side", "entry_i", "entry_ts", "entry_px", "exit_i", "exit_ts", "exit_px", "reason", "gross_bps"}."""
    tick = tick_of(c1) if tick is None else tick
    fills, trades, pos, open_ = [], [], 0, None
    last_seg = last_e = None

    def close(i, ts, px, reason):
        nonlocal open_
        d = 1 if open_["side"] == "long" else -1
        trades.append({**open_, "exit_i": i, "exit_ts": ts, "exit_px": px, "reason": reason,
                       "gross_bps": d * (px - open_["entry_px"]) / open_["entry_px"] * 1e4})
        open_ = None

    for k, bars, up, down in _runs(c1, length, tick, check):
        b = bars[k]
        if open_ and b["seg"] != last_seg:   # the run broke: the real exit is unknown, so it is left out
            close(last_e, c1[last_e]["ts"] + M1, c1[last_e]["c"], "data_gap")
            pos = 0
        last_seg, last_e = b["seg"], b["e"]
        used = set()
        for i in range(b["e"] - TF + 1, b["e"] + 1):
            r = c1[i]
            hit_up, hit_dn = r["h"] >= up, r["l"] <= down
            if hit_up and hit_dn:
                order = ((-1, 1) if pos == 1 else (1, -1) if pos == -1 else
                         (1, -1) if up - r["o"] <= r["o"] - down else (-1, 1))
            else:
                order = (1,) if hit_up else (-1,) if hit_dn else ()
            stamp = r["ts"]
            for side in order:
                if side in used or side == pos:
                    continue
                px = max(up, r["o"]) if side == 1 else min(down, r["o"])
                if open_:
                    close(i, stamp, px, "reverse")
                name = "long" if side == 1 else "short"
                fills.append({"i": i, "ts": stamp, "side": name, "px": px,
                              "order": "ChBrkLE" if side == 1 else "ChBrkSE"})
                open_ = {"side": name, "entry_i": i, "entry_ts": stamp, "entry_px": px}
                used.add(side)
                pos, stamp = side, stamp + 1
    if open_:
        close(len(c1) - 1, c1[-1]["ts"] + M1, c1[-1]["c"], "open_at_end")
    return fills, trades


def adaptation_signals(c1, length=LENGTH, tick=None, check=None):
    """The adaptation's signals {"i", "action"}: the first minute of a 4h bar that crosses a resting level, per side."""
    from analyst import LONG, SHORT
    from tools import market_hypotheses as mh

    tick = tick_of(c1) if tick is None else tick
    out = []
    for k, bars, up, down in _runs(c1, length, tick, check):
        b = bars[k]
        rows = range(b["e"] - TF + 1, b["e"] + 1)
        first_up = next((i for i in rows if c1[i]["h"] >= up), None)
        first_dn = next((i for i in rows if c1[i]["l"] <= down), None)
        if first_up is not None and first_up == first_dn:
            continue   # both levels first crossed in one minute: the direction is unknown, no signal
        for i, act in ((first_up, LONG), (first_dn, SHORT)):
            if i is not None and mh._next_ok(c1, i):
                out.append({"i": i, "action": act})
    return sorted(out, key=lambda s: (s["i"], s["action"]))


def priced(trade, coin, cal, costs, funding, flat_bps_8h):
    """(net bps after OKX fees, the simulated spread/impact and stop slip, actual funding; funding from the file?)."""
    from tools import outcomes, train_entry_model as tm

    d = 1 if trade["side"] == "long" else -1
    paid = tm.paid_funding(funding, trade["side"], trade["entry_ts"], trade["exit_ts"])
    from_file = paid is not None
    if not from_file:
        paid = flat_bps_8h * (trade["exit_ts"] - trade["entry_ts"]) / 3_600_000 / 8
    at = costs.at(trade["entry_i"] - 1)   # the minute before the fill: what the stop order knew
    return outcomes.fs.costs_of(cal, coin, at, d, trade["gross_bps"] - paid, 0.0, stop=True)["net_sim_bps"], from_file


def arms(c1, c5, coin, window, cal, costs, funding, base, check=lambda: None, length=LENGTH, tick=None):
    """{arm id: {"labels": [[decision_ms, exit_ms, coin, 0.0, net_bps], ...], "unfinished": n,
    "flat": [[decision_ms, coin], ...] priced at the flat 8h funding rate (None for controls: not tracked)}}
    for decisions in [lo, stop) that close before end, the same candles and costs for every arm."""
    import config
    from tools import entry_search as es, entry_signals, outcomes, replay_store as replay, train_entry_model as tm

    lo, stop, end = window
    out = {}
    tick = tick_of(c1) if tick is None else tick
    _, trades = reference_events(c1, length, tick, check)
    ref = out[REFERENCE] = {"labels": [], "unfinished": 0, "flat": []}
    for t in trades:
        if not lo <= t["entry_ts"] < stop:
            continue
        if t["reason"] in UNFINISHED or t["exit_ts"] >= end:
            ref["unfinished"] += 1
            continue
        net, from_file = priced(t, coin, cal, costs, funding, base["flat_funding_bps_8h"])
        if not math.isfinite(net):
            continue
        if not from_file:
            ref["flat"].append([t["entry_ts"], coin])
        ref["labels"].append([t["entry_ts"], t["exit_ts"], coin, 0.0, net])
    ada = out[ADAPTATION] = {"labels": [], "unfinished": 0, "flat": []}
    starts = [b["ts"] for b in c5]
    for sg in adaptation_signals(c1, length, tick, check):
        moment = c1[sg["i"]]["ts"] + M1
        if not lo <= moment < stop:
            continue
        check()
        sg = {**sg, "strategy": "breakout", "c5_end": bisect_right(starts, moment - tm.bt.M5)}
        trade, paid = tm.replay_signal(c1, c5, sg, {"risk": base["risk"]}, base["fixed_cost_bps"],
                                       base["flat_funding_bps_8h"], None, funding)
        if trade["reason"] in outcomes.UNFINISHED or not moment <= trade["exit_ts"] < end:
            ada["unfinished"] += 1
            continue
        if paid is None:
            ada["flat"].append([moment, coin])
        net = outcomes.fs.costs_of(cal, coin, costs.at(sg["i"]), 1 if trade["side"] == "long" else -1,
                                   trade["net_bps"], base["fixed_cost_bps"], stop=trade["reason"] in replay.STOPS)
        if net.get("skip_reason"):
            continue
        ada["labels"].append([moment, trade["exit_ts"], coin, 0.0, net["net_sim_bps"]])
    item = {"strategy": "breakout", "recipe": base, "parent": {"id": None, "filters": []},
            "market_source": [SOURCE]}
    controls = {DONCHIAN: {"hypothesis": "donchian_breakout", "variant": "base"},
                BREAKOUT: entry_signals.defaults("breakout", analyst=config.DEFAULTS["analyst"])}
    for name, params in controls.items():
        rows = es.rows_for(c1, c5, coin, window, item, params, funding, costs, cal, None, check)
        out[name] = {"labels": [r["traded"] for r in rows if r["traded"] is not None],
                     "unfinished": sum(r.get("unresolved", False) for r in rows), "flat": None}
    return out


CHANGED = {   # one change per comparison where the pair allows it
    (REFERENCE, DONCHIAN): "the published rule as a whole (5-bar stop-and-reverse) against B187's 30-bar close entry",
    (REFERENCE, BREAKOUT): "the published rule as a whole against today's breakout entry",
    (REFERENCE, ADAPTATION): ("execution only: stop-and-reverse orders against a next-minute entry with atr_1u; "
                              "the adaptation also drops a minute that first crosses both levels"),
    (ADAPTATION, DONCHIAN): "entry rule only (both atr_1u, same costs)",
    (ADAPTATION, BREAKOUT): "entry rule only (both atr_1u, same costs)",
}
CONTROLS = {REFERENCE: [DONCHIAN, BREAKOUT, ADAPTATION], ADAPTATION: [DONCHIAN, BREAKOUT, REFERENCE]}


def results(labels, spans, cap, meta):
    """The B250 contract, one dict per strategy id, from the pooled labels of every arm."""
    from tools import entry_study

    start, stop, end = spans[0][0], spans[-1][1] - 1, spans[-1][2] - 1
    weeks_span = max((stop - start) / (7 * 86_400_000), 1e-9)
    out = {}
    for sid in (REFERENCE, ADAPTATION):
        diffs, own = {}, None
        for cid in CONTROLS[sid]:
            got = entry_study.compare(labels[cid]["labels"], labels[sid]["labels"], start, end, cap,
                                      decision_end_ms=stop)
            own = got["candidate"]
            diffs[cid] = {"changed": CHANGED.get((sid, cid)) or CHANGED[(cid, sid)],
                          "control_trades": got["control"]["trades"], "control_net_total": got["control"]["total_bps"],
                          "delta_total_bps": got["matched"]["total_delta_bps"],
                          "vs_control_weekly_range_bps": got["matched"]["vs_control_weekly_range_bps"],
                          "weekly": [{k: w[k] for k in ("start_ms", "control_bps", "candidate_bps", "delta_bps")}
                                     for w in got["weekly"]],
                          "status": got["status"], "reason": got["reason"]}
        _, taken = entry_study._arm(labels[sid]["labels"], start, stop, end, cap)
        flat = len(taken.keys() & {tuple(k) for k in labels[sid]["flat"]})   # counted after the cap, like trades
        costs = {**meta["costs"], "funding": "actual" if not flat else
                 f"mixed: flat {meta['flat_bps_8h']:g} bps per 8h on {flat} of {len(taken)} trades (no funding file)"}
        out[sid] = {**meta, "costs": costs, "strategy_id": sid,
                    "label": "reference" if sid == REFERENCE else "adaptation",
                    "state": "replay-only", "demo_only": True, "live_eligible": False, "window": {"from": start, "to": stop, "labels_to": end},
                    "controls": CONTROLS[sid], "trades": own["trades"], "net_bps_per_trade": own["mean_bps"],
                    "net_total": own["total_bps"], "max_drawdown": own["daily_drawdown_bps"],
                    "weeks": own["active_weeks"], "turnover": round(2 * own["trades"] / weeks_span, 3),
                    "turnover_unit": "filled sides per 7 days, after the max-positions budget",
                    "unfinished": labels[sid]["unfinished"], "flat_funding": flat,
                    "differences": diffs}
    return out


def version(root=ROOT) -> str:
    from tools import entry_search as es, replay_store as replay

    return replay.fingerprint(Path(root), (*es.CODE, "tools/entry_search.py", "tools/entry_study.py",
                                           "tools/market_hypotheses.py", "tools/channel_breakout.py"))


def _bad_candles(c1):
    """A reason when a price is not finite and positive or a volume is not finite and non-negative, else None."""
    for r in c1:
        if not all(math.isfinite(r[k]) and r[k] > 0 for k in ("o", "h", "l", "c")):
            return f"non-finite or non-positive price at {r['ts']}"
        if not (math.isfinite(r["vol"]) and r["vol"] >= 0):
            return f"non-finite or negative volume at {r['ts']}"
    return None


def run(root=ROOT, now=None, clock=time.monotonic) -> str:
    """One bounded replay of the reference, the adaptation and both controls on B187's pinned data and window."""
    from tools import entry_search as es, executable, manifest, outcomes, replay_store as replay, train_entry_model as tm
    from state import atomic_write

    root, now, started = Path(root), time.time() if now is None else now, clock()
    data = es.snapshot(root)
    if data is None:
        return "WAIT: no complete pinned source snapshot"
    markets = list(data["coins"])[:es.MARKET_LIMIT]
    spans = es.windows(root, data, markets, int(now * 1000))
    if not spans:
        return "WAIT: no common mature candle window"
    train = root / "logs" / "training"
    cal = outcomes.fs.load(train)
    cap, _ = executable.live_max_positions(root)
    base = es.market_recipe(es.recipe())
    code = version(root)
    funding = {coin: outcomes.xi.funding(root / "data", coin) for coin in markets}
    sigs = [[coin, replay.funding_sig(funding[coin], lo - es.MARKET_WARM, end), lo]
            for lo, _, end in spans for coin in markets]
    costs = {"fee_bps": cal["fee_taker_bps"], "slip_bps": statistics.median([*cal["half_spread_bps"].values()] or [cal["default_half_spread_bps"]]) * cal["k"],
             "funding": "actual",   # "made" is a clock stamp, not a cost: it must not change the run_id
             "calibration": manifest.digest({k: v for k, v in cal.items() if k != "made"})}
    window = {"from": spans[0][0], "to": spans[-1][1] - 1, "labels_to": spans[-1][2] - 1}
    run_id = manifest.digest([code, data["version"], markets, cap, costs, sigs, window])
    meta = {"run_id": run_id, "version": code, "source": SOURCE, "universe": markets, "cap": cap,
            "data_version": data["version"], "costs": costs, "flat_bps_8h": base["flat_funding_bps_8h"],
            "length": LENGTH, "timeframe_min": TF}
    folder = train / HOME
    if all(es.read(folder / f"{sid}.json").get("run_id") == run_id for sid in (REFERENCE, ADAPTATION)):
        return "done"

    def check():
        if clock() - started >= es.BUDGET_S:
            raise es.BudgetExceeded("time budget reached")

    pooled = {k: {"labels": [], "unfinished": 0, "flat": []} for k in (REFERENCE, ADAPTATION, DONCHIAN, BREAKOUT)}
    left_out = []
    try:
        for span in spans:
            lo, _, end = span
            for coin in markets:
                check()
                c1 = tm.bc.load(root / "data" / "klines", coin, "1m", lo - es.MARKET_WARM, end)
                reason = ("incomplete candles" if not es.complete(c1, lo - es.MARKET_WARM, end)
                          else _bad_candles(c1))
                if reason:
                    left_out.append([coin, lo, reason])   # every arm loses the same coin-month
                    continue
                got = arms(c1, tm.bt.to_5m(c1), coin, span, cal, outcomes.fs.Costs(cal, coin, c1),
                           funding[coin], base, check)
                for k, v in got.items():
                    pooled[k]["labels"] += v["labels"]
                    pooled[k]["unfinished"] += v["unfinished"]
                    pooled[k]["flat"] = None if v["flat"] is None else pooled[k]["flat"] + v["flat"]
    except es.BudgetExceeded:
        return f"WAIT: B248 reached its {es.BUDGET_S / 60:g}-minute budget; nothing written"
    folder.mkdir(parents=True, exist_ok=True)
    for sid, body in results(pooled, spans, cap, {**meta, "left_out": left_out, "made_s": now}).items():
        atomic_write(folder / f"{sid}.json", json.dumps(body, allow_nan=False))
    return "done"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B248: replay the published Channel Breakout benchmark (research only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    print(f"B248 channel breakout: {run(ap.parse_args(argv).root)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
