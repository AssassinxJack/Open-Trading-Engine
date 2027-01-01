"""Makes dashboard/strategy_pictures.json once: for each strategy one saved practice trade with the lines the strategy used.

python dashboard/strategy_pictures.py --desk.

Run it by hand after a strategy is added or changed. The dashboard only serves the file. It reads the saved outcomes of the
"atr_1u" exit and the candles, and writes nothing in the desk.

No indicator is written here. Each line is a value of the engine's own function: its result, or what it held in a variable
when it returned (``inside``). The trade is replayed by the engine as well; when its result is not the saved one, the picture
is not made and the page shows an example drawing instead.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from bisect import bisect_right
from pathlib import Path

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import binance_candles as bc  # noqa: E402
import train_entry_model as tm  # noqa: E402
from engine.learning import backtest as bt, outcomes, replay_store as rs  # noqa: E402
from engine.strategies import analyst, b275_strategies as native, model_entries as me, researched_rules as rules  # noqa: E402
from engine.strategies import scanner_analyst as scan  # noqa: E402
from state import atomic_write  # noqa: E402

OUT = Path(__file__).with_name("strategy_pictures.json")
EXIT, COINS = "atr_1u", ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "BNBUSDT", "LINKUSDT", "AVAXUSDT", "LTCUSDT", "ADAUSDT")
M1, M5, M15, HOUR, H4, DAY = 60_000, 300_000, 900_000, 3_600_000, 14_400_000, 86_400_000
# strategy: (size of the candles in the picture, how many before the entry)
VIEW = {"breakout": (M1, 30), "accel": (M1, 40), "trend_long": (M5, 24), "trend_short": (M5, 24), "ema": (M1, 40), "ema5": (M5, 40),
        "snapback": (M1, 40), "bounce": (HOUR, 27), "channel_breakout": (HOUR, 26), "cmom": (H4, 132), "vol_breakout": (HOUR, 30),
        "nr7_breakout": (H4, 48), "session_breakout": (M15, 24), "camarilla_fade": (M15, 60), "vwap_reclaim": (M15, 40),
        "tsmom_1d": (DAY, 36), "weekend_long": (HOUR, 30),
        **dict.fromkeys(("turtle_soup", "supertrend_4h", "streak_4h", "residual_btc", "ichimoku_4h", "outside_bar_4h", "pivot_fade_4h"), (H4, 34)),
        **dict.fromkeys((*native.NAMES, "vix_fix", "kama_trend", "rsi2_pullback", "taker_divergence", "funding_extreme"), (HOUR, 40)),
        "rsi_divergence": (HOUR, 66)}


def inside(name, fn, *args):
    """What the engine's function called name held in its variables each time it returned while fn(*args) ran."""
    seen = []

    def look(frame, event, _arg):
        if event == "return" and frame.f_code.co_name == name:
            seen.append(dict(frame.f_locals))
    old = sys.getprofile()
    sys.setprofile(look)
    try:
        fn(*args)
    finally:
        sys.setprofile(old)
    return seen


def last(name, fn, *args):
    return (inside(name, fn, *args) or [{}])[-1]


def saved_trades(store, months=9):
    """{strategy: [(decision ms, coin, side, bps, reason, minutes held)]} of the finished trades, newest first."""
    out = {}
    for coin in COINS:
        files = sorted((store / coin / EXIT).glob("*.csv.gz"), key=lambda f: (f.name[:7], f.stat().st_mtime), reverse=True)
        newest = {}
        for f in files:
            newest.setdefault(tuple(f.name.split("_")[:2]), f)
        for f in list(newest.values())[:months]:
            for line in gzip.decompress(f.read_bytes()).decode().splitlines():
                p = line.split(",", 10)
                if len(p) > 10 and p[4] not in outcomes.UNFINISHED:
                    out.setdefault(p[0], []).append((int(p[2]), coin, int(p[1]), float(p[3]), p[4], float(p[9])))
    return {name: sorted(rows, reverse=True) for name, rows in out.items()}


def candidates(rows, step):
    """The newest trades that last a few candles of the picture, so entry and exit can be told apart; else the longest."""
    fits = [r for r in rows if 3 * step <= r[5] * M1 <= 30 * step]
    return (fits or sorted((r for r in rows if r[5] * M1 <= 30 * step), key=lambda r: -r[5]))[:12]


def dicts(rows):
    return [dict(zip(("ts", "o", "h", "l", "c"), r)) for r in rows]


class Trade:
    """One saved trade, made again by the engine from the candles."""

    def __init__(self, desk, name, row):
        self.name, (self.ms, self.coin, d, self.net, self.reason, _held) = name, row
        folder, action = desk / "data" / "klines", bt.LONG if d > 0 else bt.SHORT
        self.side = "long" if d > 0 else "short"
        self.c1 = c1 = bt.Tape(bc.load(folder, self.coin, "1m", self.ms - 45 * DAY, self.ms + tm.TAIL))
        self.src = {**rs.signal_sources(desk / "data", self.coin), "cmom_rows": [[self.ms, action]] if name == "cmom" else ()}
        self.far, c5 = tm.far_levels(folder, self.coin), bt.to_5m(c1)
        s = tm.settings("cow_milker")
        self.an = tm.AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in tm.AnalystConfig.__dataclass_fields__})
        found = bt.signals_each(c1, c5, self.an, tm.AccelConfig(), self.an.min_score, outcomes.COST, self.coin, [name],
                                {name: [(self.ms, self.ms + 1)]}, self.src, self.far)[name]
        self.ok = False
        if not found or found[0]["action"] != action:
            return
        sg, risk = found[0], outcomes.rules()[EXIT]
        known = (lambda ms: native._known(self.src, ms)) if name in native.NAMES else None
        t = tm.replay_signal(c1, c5, sg, {"risk": risk}, outcomes.COST, outcomes.FUNDING, self.far, self.src.get("funding"), known)[0]
        if not t or abs(t["net_bps"] - self.net) > 0.02 or t["reason"] != self.reason:
            return
        sign, entry_i = 1 if d > 0 else -1, sg["i"] + 1
        self.i, self.entry_ts, self.exit_ts, self.entry = sg["i"], t["entry_ts"], t["exit_ts"], c1[entry_i]["o"]
        self.exit = self.entry * (1 + sign * t["gross_bps"] / 1e4)
        self.hours = native.replay_hours(c1)[0]
        if name in native.NAMES:
            self.stop = native.plan(name, self.side, self.before(self.hours, HOUR))["stop"]
        else:
            trade_risk, atr, _level = bt._exit_plan(c1, c5, sg, risk, entry_i, far=self.far)
            self.stop = self.entry - sign * bt.stop_distances(self.entry, self.entry, trade_risk, atr)["init"]
        self.ok = True

    def before(self, bars, step):
        """Only what was closed at the decision."""
        return bars[:bisect_right(bars, self.ms - step, key=lambda b: b["ts"])]

    def bars(self, step):
        if step in (H4, DAY):
            return dicts(self.far["4H" if step == H4 else "1D"][1])
        return self.hours if step == HOUR else self.c1 if step == M1 else bt.to_bars(self.c1, step)


def draw(t):
    """The picture of one trade: candles, the strategy's lines at their candles, and what stands in the small panel under them."""
    name, (step, back) = t.name, VIEW[t.name]
    bars = t.bars(step)
    at = lambda ts: bisect_right(bars, ts, key=lambda b: b["ts"]) - 1  # noqa: E731
    signal, first, end = at(t.ms - 1), max(0, at(t.entry_ts) - back), min(len(bars), at(t.exit_ts) + 5)
    lines, pane = [], None
    closed = t.before(bars, step)

    def line(label, points):
        part = []   # a value that is missing breaks the line
        for k, v in (*points, (None, None)):
            if v is not None and k >= first:
                part.append([round(k - first, 2), float(f"{v:.7g}")])
            elif part:
                lines.append({"name": label, "points": part})
                part = []

    def level(label, value, since, until=None):
        line(label, [(max(first, since), value), (signal if until is None else until, value)])

    def follow(names, fn, need, rows=None, size=None, per=lambda k: k):
        """Each engine value at every candle of the picture, worked out from the bars closed by then."""
        rows, points = bars if rows is None else rows, {n: [] for n in names}
        for k in range(first, end):
            upto = bisect_right(rows, bars[k]["ts"] + step - (size or step), key=lambda b: b["ts"])
            got = fn(rows[max(0, upto - need):upto]) if upto >= need else None
            for n, v in zip(names, got or [None] * len(names)):
                points[n].append((k, v))
        return points

    def small(label, points, marks=()):
        return {"name": label, "points": [[k - first, float(f"{v:.5g}")] for k, v in points if v is not None], "marks": list(marks)}

    if name == "breakout":
        c = analyst.Analyst(t.an)._evaluate({"inst_id": t.coin, "ts": closed[-1]["ts"], "candles": t.c1[t.i - bt.WINDOW + 1:t.i + 1]}).components
        level("Range high", c["range_high"], signal - t.an.range_bars)
        level("Range low", c["range_low"], signal - t.an.range_bars)
    elif name == "accel":
        cfg = tm.AccelConfig()
        v = last("accel_signal", scan.accel_signal, t.c1[t.i - bt.WINDOW + 1:t.i + 1], bt.to_5m(t.c1[t.i - 14:t.i + 1])[-1:], None, cfg)
        pane = {**small("Volume, and the level it must pass", [(k, bars[k]["vol"]) for k in range(first, end)], [v["med"] * cfg.min_vol_ratio]), "bars": True}
        line("Speeding up", [(signal - cfg.accel_bars, v["prior"][-1]["c"]), (signal, v["recent"][-1]["c"])])
    elif name in ("trend_long", "trend_short"):
        v = last("trend_signals", getattr(scan, f"{name}_signals"), t.c1[t.i - 24:t.i + 1], outcomes.COST)
        line("Four 5-minute closes", [(signal - 3 + n, v[key]) for n, key in enumerate(("first", "second", "third", "last"))])
    elif name in ("ema", "ema5"):
        got = {k: last("ema_crosses", bt.ema_crosses, bars[max(0, k - 1500):k + 1]) for k in range(first, end)}
        line("EMA 9", [(k, v["ef"]) for k, v in got.items()])
        line("EMA 21", [(k, v["es"]) for k, v in got.items()])
    elif name == "squeeze":
        names = ("Middle", "Bollinger", "Bollinger ", "Keltner", "Keltner ")
        for label, points in follow(names, native._bands, native.BB_N + 1).items():
            if label != "Middle":
                line(label, points)
    elif name == "funding_div":
        closes = [b["c"] for b in closed[-native.FUND_N:-1]]   # the engine's own window: prev in funding_div_side
        prev = last("funding_div_side", native.funding_div_side, closed, *(native._known(t.src, t.ms).get(k) for k in ("funding_bps", "oi_1h_pct")))["prev"]
        assert prev == closes
        level("Highest close" if t.side == "short" else "Lowest close", max(prev) if t.side == "short" else min(prev), signal - native.FUND_N + 1)
        times, rates = t.src["funding"][:2]
        pane = small("Funding (bps)", [(k, rates[j]) for k in range(first, end) if (j := bisect_right(times, bars[k]["ts"] + step) - 1) >= 0],
                     [native.FUND_EXTREME_BPS if t.side == "short" else -native.FUND_EXTREME_BPS])
    elif name == "meanrev_trend":
        for label, points in follow(("Middle", "Bollinger", "Bollinger "), native._bands, native.BB_N + 1).items():
            line(label, points)
        fours = native._grouped(t.hours, H4, 4)
        line("EMA 20 of 4 hours", follow(("x",), lambda rows: native._ema_last_two([b["c"] for b in rows], native.TREND_N)[1:], 100, fours, H4)["x"])
        pane = small("RSI 14", follow(("x",), lambda rows: (native._rsi([b["c"] for b in rows]),), native.RSI_N + 1)["x"], (native.RSI_LOW, native.RSI_HIGH))
    elif name == "mtf_momentum":
        for n in (native.FAST, native.SLOW):
            line(f"EMA {n}", follow(("x",), lambda rows, n=n: native._ema_last_two([b["c"] for b in rows], n)[1:], 120)["x"])
        days = native._days_from_hours(t.hours)
        line("EMA 20 of days", follow(("x",), lambda rows: native._ema_last_two([b["c"] for b in rows], native.TREND_N)[1:], 40, days, DAY)["x"])
    elif name == "channel_breakout":
        block = (t.ms - 1) // H4 * H4
        prior = native._grouped([b for b in t.hours if block - (me.LENGTH + 1) * H4 <= b["ts"] < block], H4, 4)
        up, down = me._channel_levels(block, prior)
        level("Channel high", up, at(block - me.LENGTH * H4))
        level("Channel low", down, at(block - me.LENGTH * H4))
    elif name == "cmom":
        days = {b["ts"]: (b["o"], b["c"], 1.0) for b in t.bars(DAY)}
        v = last("momentum", me.cmom.momentum, days, t.ms - me.cmom.DELAY)["bars"]
        line("21-day move", [(at(t.ms - me.cmom.DELAY - me.cmom.LOOKBACK * DAY), v[0][0]), (signal, v[-1][1])])
    elif name == "snapback":
        n = me.SNAPBACK.move_bars
        v = last("snapback_signal", scan.snapback_signal, t.c1[t.i - n + 1:t.i + 1], me.SNAPBACK)
        level("Highest of 30 minutes", v["hi"], signal - n + 1)
        level("Lowest of 30 minutes", v["lo"], signal - n + 1)
    elif name == "bounce":
        low = min(b["l"] for b in t.before(t.hours, HOUR)[-24:])   # as model_entries.latest hands it over
        v = last("bounce_signal", scan.bounce_signal, t.c1[t.i - me.BOUNCE.sweep_bars - 1:t.i + 1], me.BOUNCE, low)
        level("Low of 24 hours", v["day_low"], signal - 24)
        level("Low of the dip", v["low"], signal - 2, signal + 2)
    elif name in me.DAY_PART:
        day = (t.ms - 1) // DAY * DAY
        up, down = me._day_levels(name, t.before(t.hours, HOUR), day, next(b["o"] for b in t.c1 if b["ts"] == day))
        since = at(day - DAY if name == "nr7_breakout" else day)
        level({"nr7_breakout": "High of the narrow day", "session_breakout": "High of the first hour"}.get(name, "Open + half of yesterday"), up, since)
        level({"nr7_breakout": "Low of the narrow day", "session_breakout": "Low of the first hour"}.get(name, "Open - half of yesterday"), down, since)
    elif name == "turtle_soup":
        v = last("_soup_side", me._soup_side, closed[-me.SOUP_BARS - 2:])
        level("20-bar low" if t.side == "long" else "20-bar high", v["low" if t.side == "long" else "high"], signal - me.SOUP_BARS - 1)
    elif name == "supertrend_4h":
        def trend(rows):
            v = last("_trend_side", me._trend_side, rows)
            return (v["below"], None) if v["up"] else (None, v["above"])
        for label, points in follow(("Supertrend, rising", "Supertrend, falling"), trend, me.TREND_BARS).items():
            line(label, points)
    elif name == "vix_fix":
        got = follow(("fix", "band"), lambda rows: (lambda v: (v["fix"][-1], v["mean"] + 2 * v["deviation"]))(last("_spikes", me._spikes, rows)), me.FIX_BARS)
        pane = {**small("Vix Fix, and the level of a spike", got["fix"]), "second": small("", got["band"])["points"], "bars": True}
    elif name == "kama_trend":
        kama = last("kama_side", rules.kama_side, closed[-240:])["line"]
        line("KAMA 14", [(signal - len(kama) + 1 + n, v) for n, v in enumerate(kama)])
    elif name == "streak_4h":
        line("Closes in a row", [(k, bars[k]["c"]) for k in range(signal - 3, signal + 1)])
    elif name == "residual_btc":
        btc, n = dicts(t.far["BTC"][1]), me.STRENGTH_BARS
        def strength(rows):
            other = btc[bisect_right(btc, rows[-1]["ts"], key=lambda b: b["ts"]) - n:][:n]
            return (last("strength_side", rules.strength_side, rows, other)["now"],)
        pane = small("Strength against BTC", follow(("x",), strength, n)["x"], (-rules.STRENGTH, rules.STRENGTH))
    elif name == "tsmom_1d":
        pane = small("Momentum of 7, 14 and 28 days", follow(("x",), lambda rows: (last("momentum_side", rules.momentum_side, rows)["now"],), rules.SIGMA_DAYS + 2)["x"],
                     (-rules.MOMENTUM, rules.MOMENTUM))
    elif name == "camarilla_fade":
        day = (t.ms - 1) // DAY * DAY
        prior, today = [b for b in t.hours if day - DAY <= b["ts"] < day], [b for b in closed if b["ts"] >= day]
        v = last("fade_side", rules.fade_side, today, max(b["h"] for b in prior), min(b["l"] for b in prior), prior[-1]["c"])
        for key in ("r4", "r3", "s3", "s4"):
            level(key.upper(), v[key], at(day))
    elif name == "vwap_reclaim":
        quarters = rules.quarters(t.c1)
        def band(rows):
            v = last("vwap_side", rules.vwap_side, rows, outcomes.COST)
            return (v["mean"], v["mean"] + v["band"], v["mean"] - v["band"]) if "band" in v else None
        for label, points in follow(("VWAP of 24 hours", "Band", "Band "), band, DAY // M15, quarters).items():
            line(label, points)
    elif name == "rsi2_pullback":
        got = follow(("mean", "rsi"), lambda rows: (lambda v: (v["mean"], v["now"]))(last("pullback_side", rules.pullback_side, rows)), 210)
        line("Mean of 200 hours", got["mean"])
        pane = small("RSI 2", got["rsi"], (10, 90))
    elif name == "taker_divergence":
        side, then = rules.flow_extreme(closed)
        level("Highest close before" if side == bt.SHORT else "Lowest close before", next(b["c"] for b in closed if b["ts"] == then), at(then))
        flows, span = rules.taker_hours(t.c1), 2 * rules.FLOW_BARS - 1
        pane = small("Net buying in 24 hours", follow(("x",), lambda rows: (last("flow_side", rules.flow_side, side, rows[-rules.FLOW_BARS]["ts"], rows)["now"],), span, flows)["x"], (0,))
    elif name == "ichimoku_4h":
        def cloud(rows):
            v = last("cloud_side", rules.cloud_side, rows)
            return (*v["now"], v["turn"], v["base"])
        for label, points in follow(("Cloud", "Cloud ", "Turning line", "Base line"), cloud, 79).items():
            line(label, points)
    elif name == "funding_extreme":
        rows, hours = [{"ts": ts, "rate": rate} for ts, rate in zip(*t.src["funding"][:2])], closed[-25:]
        def out(k):
            upto = bisect_right(rows, bars[k]["ts"] + step - 1, key=lambda r: r["ts"])
            return last("funding_side", rules.funding_side, hours, [r for r in rows[:upto] if r["ts"] >= bars[k]["ts"] - 100 * DAY][-rules.SETTLEMENTS:]).get("z")
        pane = small("Funding, in deviations from its mean", [(k, out(k)) for k in range(first, end)], (-rules.EXTREME, rules.EXTREME))
    elif name == "outside_bar_4h":
        v = last("outside_side", rules.outside_side, closed[-2:])
        level("High of the bar before", v["a"]["h"], signal - 1)
        level("Low of the bar before", v["a"]["l"], signal - 1)
    elif name == "pivot_fade_4h":
        v = last("pivot_side", rules.pivot_side, closed[-7:])["p"]
        level("Swing low" if t.side == "long" else "Swing high", v["l" if t.side == "long" else "h"], signal - 6)
    elif name == "rsi_divergence":
        rows = closed[-240:]
        found = [v for v in inside("found", rules.divergence_side, rows) if "old" in v][-1]
        zero, key = len(closed) - len(rows), "l" if t.side == "long" else "h"
        line("Price", [(zero + p, rows[p][key]) for p in (found["old"], found["new"])])
        rsi = last("divergence_side", rules.divergence_side, rows)["line"]
        pane = {**small("RSI 14", [(zero + p, v) for p, v in enumerate(rsi) if zero + p >= first], (30, 70)),
                "second": [[zero + p - first, round(rsi[p], 2)] for p in (found["old"], found["new"])]}
    place = lambda ts: round(at(ts) - first + (ts - bars[at(ts)]["ts"]) / step - (0.5 if step > M1 else 0), 2)  # noqa: E731
    six = lambda v: float(f"{v:.7g}")  # noqa: E731
    return {"coin": t.coin, "side": t.side, "step": step, "start": bars[first]["ts"], "candles": [[six(b[k]) for k in "ohlc"] for b in bars[first:end]],
            "lines": lines, "pane": pane, **({"note": "Buys on Friday at 16:00 in New York, without a line"} if name == "weekend_long" else {}), "entry": [place(t.entry_ts), six(t.entry)], "stop": six(t.stop), "exit": [place(t.exit_ts), six(t.exit)],
            "entry_ms": t.entry_ts, "reason": t.reason, "net_bps": t.net}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--desk", type=Path, required=True)
    ap.add_argument("--only", default="", help="one strategy, or some with commas; the others stay as they are")
    a = ap.parse_args(argv)
    wanted = [n for n in VIEW if not a.only or n in a.only.split(",")]
    made = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    trades = saved_trades(a.desk / "logs" / "training" / "outcome_store")
    for name in wanted:
        made.pop(name, None)
        for row in candidates(trades.get(name, []), VIEW[name][0]):
            t = Trade(a.desk, name, row)
            if t.ok:
                made[name] = draw(t)
                break
        print(name, f"{t.coin} {t.reason} {t.net} bps, {len(made[name]['candles'])} candles" if name in made else "no picture", flush=True)
    atomic_write(OUT, json.dumps({n: made[n] for n in VIEW if n in made}, separators=(",", ":")))


if __name__ == "__main__":
    main()
