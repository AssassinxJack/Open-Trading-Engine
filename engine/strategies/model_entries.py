"""Point-in-time desk entries shared by historical replay and the model's Demo accounts."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import isfinite

from engine.strategies import cmom, researched_rules as rules
from engine.strategies.b275_strategies import _complete_hours, _grouped
from engine.strategies.channel_breakout import LENGTH, TF, tick_of
from scanner_analyst import BounceConfig, SnapbackConfig, bounce_signal, snapback_signal
from analyst import LONG, SHORT
from config import EXIT_RULES
from risk import atr_from_candles

# The researched entries of dashboard/strategy_research.json, restated and decided on closed bars only. They trade in Compass
# rounds and the accounts of their models alone (strategy_choices.BUILT_FROM).
RESEARCHED = ("vol_breakout", "turtle_soup", "supertrend_4h", "vix_fix",
              "nr7_breakout", "kama_trend", "streak_4h", "residual_btc", "tsmom_1d", "camarilla_fade", "rsi2_pullback",
              "taker_divergence", "vwap_reclaim", "ichimoku_4h", "funding_extreme", "outside_bar_4h", "session_breakout",
              "pivot_fade_4h", "weekend_long", "rsi_divergence")
NAMES = ("channel_breakout", "cmom", "snapback", "bounce", *RESEARCHED)
M1, HOUR, BLOCK, DAY = 60_000, 3_600_000, TF * 60_000, 86_400_000
RANGE_SHARE = 0.5                               # vol_breakout: this part of yesterday's range beyond today's open
SOUP_BARS = 20                                  # turtle_soup: the extreme of this many 4h bars
TREND_ATR, TREND_FACTOR, TREND_BARS = 10, 3, 120   # supertrend_4h: always the last 120 4h bars, in replay, Demo and Live
FIX_HIGH, FIX_BAND, FIX_RANGE, FIX_SHARE, FIX_BARS = 22, 20, 50, 0.85, 92   # vix_fix: 1h bars; 92 is the documented warm-up
FIX_FIRST = FIX_HIGH + FIX_RANGE - 1            # bars before the first spike can be judged
SNAPBACK, BOUNCE = SnapbackConfig(), BounceConfig()


def cmom_sides(coins, week):
    """Use only the 21 complete UTC days before the weekly rebalance."""
    scores = {}
    for coin, candles in coins.items():
        days = {b["ts"]: (b["o"], b["c"], b["vol"]) for b in candles}
        score = cmom.momentum(days, week)
        if score is not None and isfinite(score):
            scores[coin] = score
    legs = cmom.legs(scores)
    if legs is None:
        return {}
    return {coin: side for leg, side in zip(legs, (LONG, SHORT)) for coin in leg}


def cmom_decisions(folder, markets, start):
    """One bounded point-in-time ranking per week, distributed as small per-coin inputs."""
    from engine.market import binance_candles as bc

    if len(markets) * cmom.FRACTION[0] // cmom.FRACTION[1] < cmom.MIN_LEG:
        return {}
    day = cmom.DAY
    listed = {coin: bc.window(folder, coin) for coin in markets}
    bars = {coin: bc.load(folder, coin, "1d", start - cmom.LOOKBACK * day, 10**15) for coin in markets}
    days = {coin: {b["ts"]: b for b in rows} for coin, rows in bars.items()}
    end = max((rows[-1]["ts"] + day for rows in bars.values() if rows), default=start)
    out = {coin: [] for coin in markets}
    for week in cmom.mondays(start - cmom.DELAY, end + 1):
        prefix = range(week - cmom.LOOKBACK * day, week, day)
        eligible = {coin: [rows[t] for t in prefix if t in rows] for coin, rows in days.items()
                    if listed[coin][0] <= week - cmom.LOOKBACK * day and week < listed[coin][1]}
        for coin, side in cmom_sides(eligible, week).items():
            out[coin].append([week + cmom.DELAY, side])
    return out


def _closed_hours(hours, end, count):
    if (len(hours) >= count and hours[-1]["ts"] == end - HOUR
            and all(b["ts"] == end - (count - i) * HOUR for i, b in enumerate(hours[-count:]))):
        return hours[-count:]
    return []


def _channel_levels(block, prior):
    if len(prior) != LENGTH + 1 or any(b["ts"] != block - (LENGTH + 1 - i) * BLOCK
                                       for i, b in enumerate(prior)):
        return None
    recent = prior[-LENGTH:]
    tick = tick_of(recent)
    return max(b["h"] for b in recent) + tick, min(b["l"] for b in recent) - tick


def _channel_hit(bar, levels, previous_high, previous_low):
    up, down = levels
    long = bar["h"] >= up and previous_high < up
    short = bar["l"] <= down and previous_low > down
    return LONG if long and not short else SHORT if short and not long else None


def _atr_signal(side, name, hours, price):
    value = atr_from_candles(hours, 14)
    if not value or price <= 0:
        return None
    rule = EXIT_RULES["atr_1u"]
    exit_plan = {"stop": min(rule["atr_init_mult"] * value / price, 0.06),
                 "tp": rule["atr_take_profit_mult"] * value / price,
                 "be": rule["atr_breakeven_mult"] * value / price, "hold_min": None}
    return {"action": side, "raw_score": 1.0, "score": 1.0, "reason": name, "exit": exit_plan}


def _native(result):
    if result["action"] not in (LONG, SHORT):
        return None
    risk = result["components"]["exit"]
    return {**result, "raw_score": result["score"],
            "exit": {"stop": risk["initial_stop_pct"], "tp": risk["take_profit_pct"],
                     "be": risk["breakeven_trigger_pct"], "hold_min": risk["max_hold_minutes"]}}


def _snap(bars):
    n = SNAPBACK.move_bars
    if len(bars) >= n and bars[-1]["ts"] - bars[-n]["ts"] == (n - 1) * M1:
        return _native(snapback_signal(bars, SNAPBACK))
    return None


def _bounce(bars, day_low):
    n = BOUNCE.sweep_bars + 2
    if day_low is not None and len(bars) >= n and bars[-1]["ts"] - bars[-n]["ts"] == (n - 1) * M1:
        return _native(bounce_signal(bars, BOUNCE, day_low))
    return None


def _day_levels(name, hours, day, opening=None):
    """(up, down) that a minute of this day must close beyond. None: bars are missing. (): no setup today."""
    if name == "session_breakout":   # the first hour of the day
        return next(((b["h"], b["l"]) for b in hours if b["ts"] == day), None)
    if name == "nr7_breakout":
        week = _grouped([b for b in hours if day - 7 * DAY <= b["ts"] < day], DAY, 24)
        return rules.inside_levels(week) if len(week) == 7 else None
    # vol_breakout: today's open, plus and minus half of yesterday's range
    prior = [b for b in hours if day - DAY <= b["ts"] < day]
    span = max(b["h"] for b in prior) - min(b["l"] for b in prior) if len(prior) == 24 else 0
    return (opening + RANGE_SHARE * span, opening - RANGE_SHARE * span) if opening is not None and span > 0 else None


def _beyond(bar, levels):
    """The side a minute closes beyond, None between the levels. A close cannot be beyond both."""
    return LONG if bar["c"] > levels[0] else SHORT if bar["c"] < levels[1] else None


def _both(bar, levels):
    return bar["h"] > levels[0] and bar["l"] < levels[1]


def _day_side(name, c1, hours, older):
    """(side, known) of the last closed minute: the first close in the rule's part of this UTC day beyond a level, once per side."""
    last, day = c1[-1], c1[-1]["ts"] // DAY * DAY
    first, end = (day + part for part in DAY_PART[name])
    if not first <= last["ts"] < end:
        return None, True
    if name == "nr7_breakout":
        prior = [b for b in hours if day - DAY <= b["ts"] < day]
        if len(prior) == 24 and min(b["l"] for b in prior) <= last["c"] <= max(b["h"] for b in prior):
            return None, True   # inside yesterday: no signal, whatever the week before it was
        hours = _with_older(hours, day - 7 * DAY, older)
    levels = _day_levels(name, hours, day, next((b["o"] for b in (*hours, *c1) if b["ts"] == day), None))
    if not levels:
        return None, levels is not None
    side = _beyond(last, levels)
    if side is None or len(c1) > 1 and c1[-2]["ts"] >= first and _beyond(c1[-2], levels) == side:
        return None, True
    today = [b for b in (*(older(M1, first, c1[0]["ts"]) if c1[0]["ts"] > first else ()), *c1) if b["ts"] >= first]
    if [b["ts"] for b in today] != list(range(first, last["ts"] + M1, M1)):
        return None, False   # an earlier crossing cannot be ruled out
    return (None if _both(last, levels) or any(_beyond(b, levels) == side for b in today[:-1]) else side), True


def _soup_side(blocks):
    """turtle_soup: the bar before closed outside the 20-bar extreme it broke, and this bar closes back inside."""
    before, last = blocks[-2:]
    prior = blocks[-2 - SOUP_BARS:-2]
    low, high = min(b["l"] for b in prior), max(b["h"] for b in prior)
    if before["l"] < low and before["c"] <= low and last["c"] > low:
        return LONG
    if before["h"] > high and before["c"] >= high and last["c"] < high:
        return SHORT
    return None


def _trend_side(blocks):
    """supertrend_4h: TradingView's published bands and direction. A side only on the bar where the direction flips."""
    atr, true, up, was = None, [], False, False
    for i, b in enumerate(blocks):
        true.append(b["h"] - b["l"] if not i else max(b["h"], blocks[i - 1]["c"]) - min(b["l"], blocks[i - 1]["c"]))
        if i < TREND_ATR - 1:
            continue
        first = atr is None
        atr = sum(true) / TREND_ATR if first else (atr * (TREND_ATR - 1) + true[-1]) / TREND_ATR
        middle = (b["h"] + b["l"]) / 2
        upper, lower = middle + TREND_FACTOR * atr, middle - TREND_FACTOR * atr
        if first:
            above, below = upper, lower
            continue
        close = blocks[i - 1]["c"]
        above = upper if upper < above or close > above else above
        below = lower if lower > below or close < below else below
        was, up = up, b["c"] >= below if up else b["c"] > above
    return None if up == was else LONG if up else SHORT


def _spikes(hours):
    """vix_fix: per hour whether the Williams Vix Fix spikes, None while its 71 unbroken bars are not there."""
    fix, out, run = [], [], 0
    for i, b in enumerate(hours):
        run = run + 1 if i and hours[i - 1]["ts"] == b["ts"] - HOUR else 1
        top = max(h["c"] for h in hours[i - FIX_HIGH + 1:i + 1]) if run >= FIX_HIGH else None
        fix.append((top - b["l"]) / top * 100 if top else None)
        if run < FIX_FIRST or not top:
            out.append(None)
            continue
        band = fix[-FIX_BAND:]
        mean = sum(band) / FIX_BAND
        deviation = (sum((x - mean) ** 2 for x in band) / FIX_BAND) ** 0.5
        out.append(fix[-1] >= mean + 2 * deviation or fix[-1] >= FIX_SHARE * max(fix[-FIX_RANGE:]))
    return out


def _fix_side(hours, spikes):
    """Long at the first calm bar that closes higher after a spike. hours and spikes: the same FIX_BARS unbroken bars."""
    def calm(k):
        return spikes[k] is False and hours[k]["c"] > hours[k - 1]["c"]

    if not calm(FIX_BARS - 1):
        return None
    return next((LONG if spikes[k] else None for k in range(FIX_BARS - 2, FIX_FIRST - 2, -1) if spikes[k] or calm(k)), None)


DAY_PART = {"vol_breakout": (0, DAY), "nr7_breakout": (0, DAY), "session_breakout": (HOUR, 7 * HOUR)}
# {entry: (bar size, how many closed ones, rule)}, for the rules that need one size of bar and nothing else
BARS = {"turtle_soup": (BLOCK, SOUP_BARS + 2, _soup_side), "supertrend_4h": (BLOCK, TREND_BARS, _trend_side),
        "kama_trend": (HOUR, 240, rules.kama_side), "streak_4h": (BLOCK, 5, rules.streak_side),
        "tsmom_1d": (DAY, rules.SIGMA_DAYS + 2, rules.momentum_side), "rsi2_pullback": (HOUR, 210, rules.pullback_side),
        "ichimoku_4h": (BLOCK, 79, rules.cloud_side), "outside_bar_4h": (BLOCK, 2, rules.outside_side),
        "pivot_fade_4h": (BLOCK, rules.PIVOT_LEFT + 1 + rules.PIVOT_RIGHT, rules.pivot_side),
        "rsi_divergence": (HOUR, 240, rules.divergence_side)}
STRENGTH_BARS = rules.BETA_BARS + rules.SUM_BARS + 1   # residual_btc: closes of 4h bars
# how often an entry can give a signal
STEP = {**dict.fromkeys(DAY_PART, M1), **{name: bar[0] for name, bar in BARS.items()}, "residual_btc": BLOCK,
        "camarilla_fade": rules.QUARTER, "vwap_reclaim": rules.QUARTER,
        **dict.fromkeys(("vix_fix", "taker_divergence", "funding_extreme", "weekend_long"), HOUR)}
# closed hours an entry reads, and what it reads that is not in OKX's candles (LiveInputs.entry_rows)
HOURS_BACK = {**{name: count * step // HOUR for name, (step, count, _) in BARS.items()},
              "nr7_breakout": 8 * 24, "weekend_long": 5 * 24, "residual_btc": STRENGTH_BARS * (BLOCK // HOUR)}
OUTSIDE = {"residual_btc": "btc", "taker_divergence": "flow", "funding_extreme": "funding"}


def minutes_from(names, cutoff):
    """From when these entries need every closed minute, or None."""
    if "vwap_reclaim" in names:
        return cutoff - DAY
    return (cutoff - 1) // DAY * DAY if {"camarilla_fade", *DAY_PART}.intersection(names) else None


def _with_older(hours, start, older):
    return [*older(HOUR, start, hours[0]["ts"]), *hours] if hours and hours[0]["ts"] > start else hours


def _last_bars(hours, cutoff, step, count, older):
    """The last count whole bars of this size, or []. older(step, ...) may hold the ones from before the first hour."""
    if whole := getattr(older, "whole", None):
        bars = whole(step, cutoff - count * step, cutoff)
        if len(bars) == count and bars[-1]["ts"] - bars[0]["ts"] == (count - 1) * step:
            return bars
    hours, start = _with_older(hours, cutoff - count * step, older), cutoff - count * step
    bars = hours if step == HOUR else _grouped(hours, step, step // HOUR) if hours else []
    if step != HOUR and bars and bars[0]["ts"] > start:
        bars = [*older(step, start, bars[0]["ts"]), *bars]
    bars = bars[-count:]
    return bars if [b["ts"] for b in bars] == list(range(start, cutoff, step)) else []


def _quarters(start, cutoff, older):
    bars = older(rules.QUARTER, start, cutoff)
    return bars if [b["ts"] for b in bars] == list(range(start, cutoff, rules.QUARTER)) else []


def _side(name, c1, hours, cutoff, older, cost_bps):
    """(side, known) at a decision time of this entry."""
    if name in DAY_PART:
        return _day_side(name, c1, hours, older)
    if name in BARS:
        step, count, rule = BARS[name]
        bars = _last_bars(hours, cutoff, step, count, older)
        return (rule(bars), True) if bars else (None, False)
    if name == "vix_fix":
        bars = _closed_hours(hours, cutoff, FIX_BARS)
        return (_fix_side(bars, _spikes(bars)), True) if bars else (None, False)
    if name == "residual_btc":
        bars = _last_bars(hours, cutoff, BLOCK, STRENGTH_BARS, older)
        btc = older("btc", cutoff - STRENGTH_BARS * BLOCK, cutoff) if bars else ()
        whole = bars and [b["ts"] for b in btc] == [b["ts"] for b in bars]
        return (rules.strength_side(bars, btc), True) if whole else (None, False)
    if name == "taker_divergence":
        bars, span = _closed_hours(hours, cutoff, rules.FLOW_BARS), 2 * rules.FLOW_BARS - 1
        if not bars or not (hit := rules.flow_extreme(bars)):
            return None, bool(bars)
        flows = older("flow", cutoff - span * HOUR, cutoff)
        return (rules.flow_side(*hit, flows), True) if _closed_hours(flows, cutoff, span) else (None, False)
    if name == "funding_extreme":
        rows = older("funding", cutoff - 100 * DAY, cutoff)[-rules.SETTLEMENTS:]   # published before this hour ended
        if not rows or rows[-1]["ts"] < cutoff - HOUR:
            return None, bool(rows)
        bars = _closed_hours(hours, cutoff, 25)
        return (rules.funding_side(bars, rows), True) if bars and len(rows) >= rules.FEWEST else (None, False)
    if name == "weekend_long":
        if not rules.weekend(cutoff):
            return None, True
        return (LONG, True) if _last_bars(hours, cutoff, HOUR, HOURS_BACK[name], older) else (None, False)
    day = (cutoff - 1) // DAY * DAY
    if name == "camarilla_fade":
        prior, bars = [b for b in hours if day - DAY <= b["ts"] < day], _quarters(day, cutoff, older)
        if len(prior) != 24 or not bars:
            return None, False
        return rules.fade_side(bars, max(b["h"] for b in prior), min(b["l"] for b in prior), prior[-1]["c"]), True
    bars = _quarters(cutoff - DAY, cutoff, older)   # vwap_reclaim
    return (rules.vwap_side(bars, cost_bps), True) if bars else (None, False)


def researched(name, c1, hours, cutoff, older, cost_bps=14):
    """(signal or None, known) of one RESEARCHED entry at this closed minute. hours: closed 1H bars up to the cutoff.
    older(kind, start, end): closed bars before those, asked only when the rule needs them. known False: bars are missing."""
    if cutoff % STEP[name]:
        return None, True
    side, known = _side(name, c1, hours, cutoff, older, cost_bps)
    if side is None:
        return None, known
    signal = _atr_signal(side, name, _closed_hours(hours, cutoff // HOUR * HOUR, 15), c1[-1]["c"])
    return signal, signal is not None


def reader(tables, plain=False):
    """older() for a replay, over rows it already holds: {bar size or "btc", "flow", "funding": rows in order of ts}.
    plain: every minute was confirmed and known at its close, so bars grouped once hold for every decision (_last_bars)."""
    stamps = {kind: [b["ts"] for b in rows] for kind, rows in tables.items()}

    def older(kind, start, end):
        times = stamps.get(kind, ())
        return tables[kind][bisect_left(times, start):bisect_left(times, end)] if times else []
    if plain and (hours := tables.get(HOUR)):
        older.whole = reader({HOUR: hours, **{step: _grouped(hours, step, step // HOUR) for step in (BLOCK, DAY)}})
    return older


def replay_tables(names, c1, hours, funding=None, btc=()):
    """What these entries look back on, made once from a replay's minutes, settlements and BTC's 4h closes."""
    tables = {M1: c1, HOUR: hours}
    if {"camarilla_fade", "vwap_reclaim"}.intersection(names):
        tables[rules.QUARTER] = rules.quarters(c1)
    if "taker_divergence" in names:
        tables["flow"] = rules.taker_hours(c1)
    if "funding_extreme" in names and funding:
        tables["funding"] = [{"ts": ts, "rate": rate} for ts, rate in zip(*funding[:2])]
    if "residual_btc" in names:
        tables["btc"] = btc
    return tables


def latest(c1, hours, cutoff, names, cmom_side=None):
    if not c1 or c1[-1]["ts"] + M1 != cutoff:
        return {}
    signals = {}
    closed = _closed_hours(hours, cutoff // HOUR * HOUR, 15)
    if "snapback" in names:
        signals["snapback"] = _snap(c1)
    if "bounce" in names:
        day = _closed_hours(hours, cutoff // HOUR * HOUR, 24)
        signals["bounce"] = _bounce(c1, min((b["l"] for b in day), default=None))
    if "cmom" in names and cmom_side and (cutoff - cmom.MONDAY - cmom.DELAY) % cmom.WEEK == 0:
        signals["cmom"] = _atr_signal(cmom_side, "Weekly CMOM rank membership", closed, c1[-1]["c"])
    if "channel_breakout" in names:
        last = c1[-1]
        block = last["ts"] // BLOCK * BLOCK
        prior = _grouped([b for b in hours if block - (LENGTH + 1) * BLOCK <= b["ts"] < block], BLOCK, TF // 60)
        levels = _channel_levels(block, prior)
        inside = c1[bisect_left(c1, block, key=lambda b: b["ts"]):]
        if levels and len(inside) == (last["ts"] - block) // M1 + 1:
            side = _channel_hit(last, levels, max((b["h"] for b in inside[:-1]), default=-float("inf")),
                                min((b["l"] for b in inside[:-1]), default=float("inf")))
            if side:
                signals["channel_breakout"] = _atr_signal(side, "First 4h channel crossing", closed, last["c"])
    return {name: signal for name, signal in signals.items() if signal is not None}


def historical(c1, c5, names, only, cmom_rows, warmup, cutoff, cost_bps, far=None, funding=None, snap=None):
    """Generate the same signals in one sweep without rescanning a forming 4h bar each minute.
    far: the coin's own 4H and 1D history and BTC's 4H (tm.far_levels), for the bars an entry needs from before c1.
    snap: per bar False where a snapback is ruled out already (backtest.snap_maybe)."""
    out = {name: [] for name in names}
    if not names:
        return out
    hours, ends = _complete_hours(c1) if set(names) - {"snapback"} else ([], [])
    blocks = {b["ts"]: b for b in _grouped(hours, BLOCK, TF // 60)} if "channel_breakout" in names else {}
    memberships = dict(cmom_rows or ())
    hour_count = 0
    hour = block = levels = day_low = None
    hi, lo, contiguous = -float("inf"), float("inf"), False
    today, opened = None, False   # the UTC day, and whether every minute since its open is here
    daily = {}   # {entry of DAY_PART: (its levels today, the sides already crossed)}
    spikes = _spikes(hours) if "vix_fix" in names else ()
    sweeps = [name for name in names if name in STEP and name not in DAY_PART and name != "vix_fix"]
    older, usual = None, 5 * DAY // HOUR   # hours a decision starts with
    if sweeps and c1:
        def before(bar, step=0):   # whole bars that ended before c1; BTC's go on
            return [dict(zip(("ts", "o", "h", "l", "c"), r)) for r in (far or {}).get(bar, ((), ()))[1]
                    if not step or r[0] + step <= c1[0]["ts"]]
        tables = replay_tables(sweeps, c1, hours, funding, before("BTC") if "residual_btc" in sweeps else ())
        older = reader({**tables, BLOCK: before("4H", BLOCK), DAY: before("1D", DAY)}, bool(getattr(c1, "columns", None)))

    # Only these decision times count. A day and a 4h bar start afresh, so the days outside them are not walked.
    spans = [span for name in names for span in only.get(name, ())] if only is not None else [(-float("inf"), float("inf"))]
    opens, shuts = min((a for a, _ in spans), default=0), max((b for _, b in spans), default=0)

    def last_hours(count, end):
        return _closed_hours(hours[max(0, hour_count - count):hour_count], end, count)

    def append(name, signal, i, ms):
        if signal is None or (only is not None and not any(a <= ms < b for a, b in only.get(name, ()))):
            return
        raw = signal["raw_score"]
        net = raw - cost_bps * 0.01
        if net >= cutoff:
            out[name].append({"i": i, "action": signal["action"], "strategy": name, "score": round(net, 4),
                              "raw": raw, "c5_end": bisect_right(c5, ms - 5 * M1, key=lambda b: b["ts"]),
                              "model_exit": signal["exit"]})

    begin = next((i for i, b in enumerate(c1) if b["ts"] >= (opens - M1) // DAY * DAY), len(c1)) if only is not None else 0
    for i in range(begin, len(c1) - 1):
        bar = c1[i]
        stamp = bar["ts"]
        ms = stamp + M1
        if ms >= shuts:
            break
        fresh = {}
        if stamp // DAY != today:
            today, opened, daily = stamp // DAY, stamp % DAY == 0, {}
        opened = opened and (stamp % DAY == 0 or c1[i - 1]["ts"] == stamp - M1)
        for name in DAY_PART if opened else ():
            if name not in names or not DAY_PART[name][0] <= stamp % DAY < DAY_PART[name][1]:
                continue
            if name not in daily:
                upto = bisect_right(ends, i)
                daily[name] = _day_levels(name, hours[max(0, upto - 7 * 24):upto], today * DAY, bar["o"]), set()
            levels_now, crossed = daily[name]
            if levels_now and (side := _beyond(bar, levels_now)) and side not in crossed:
                crossed.add(side)
                fresh[name] = None if _both(bar, levels_now) else side
        judged = i >= warmup and c1[i + 1]["ts"] == ms and ms >= opens
        if judged:
            if hour != ms // HOUR:
                hour = ms // HOUR
                hour_count = bisect_right(ends, i)
                day = _closed_hours(hours[max(0, hour_count - 24):hour_count], hour * HOUR, 24)
                closed = day[-15:] if day else _closed_hours(hours[max(0, hour_count - 15):hour_count], hour * HOUR, 15)
                day_low = min((b["l"] for b in day), default=None)
            if "snapback" in names and (snap is None or snap[i]):
                append("snapback", _snap(c1[max(0, i - SNAPBACK.move_bars + 1):i + 1]), i, ms)
            # bounce_signal's first question: is this the first close back above the low?
            if "bounce" in names and day_low is not None and bar["c"] > day_low and min(bar["l"], c1[i - 1]["c"]) < day_low:
                append("bounce", _bounce(c1[max(0, i - BOUNCE.sweep_bars - 1):i + 1], day_low), i, ms)
            if "cmom" in names and (side := memberships.get(ms)):
                append("cmom", _atr_signal(side, "Weekly CMOM rank membership", closed, bar["c"]), i, ms)
            for name, side in fresh.items():
                if side:
                    append(name, _atr_signal(side, name, closed, bar["c"]), i, ms)
            if "vix_fix" in names and ms % HOUR == 0 and (bars := last_hours(FIX_BARS, ms)):
                if side := _fix_side(bars, spikes[hour_count - FIX_BARS:hour_count]):
                    append("vix_fix", _atr_signal(side, "vix_fix", closed, bar["c"]), i, ms)
            for name in sweeps if ms % rules.QUARTER == 0 else ():
                if ms % STEP[name] == 0:
                    signal, _ = researched(name, c1[i:i + 1], hours[max(0, hour_count - usual):hour_count], ms, older, cost_bps)
                    append(name, signal, i, ms)

        if "channel_breakout" not in names:
            continue
        start = stamp // BLOCK * BLOCK
        if start != block:
            block = start
            prior = [blocks[t] for t in range(block - (LENGTH + 1) * BLOCK, block, BLOCK) if t in blocks]
            levels = _channel_levels(block, prior)
            hi, lo, contiguous = -float("inf"), float("inf"), stamp == block
        elif stamp != c1[i - 1]["ts"] + M1:
            contiguous = False
        if levels and contiguous and judged:
            if side := _channel_hit(bar, levels, hi, lo):
                append("channel_breakout", _atr_signal(side, "First 4h channel crossing", closed, bar["c"]), i, ms)
        hi, lo = max(hi, bar["h"]), min(lo, bar["l"])
    return out
