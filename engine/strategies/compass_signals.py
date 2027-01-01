"""Compass entry signals from one bounded, decision-time candle prefix."""

from engine.decisions import round_decision
from engine.learning import compass_compute, strategy_registry
from engine.strategies import b275_strategies as hourly, model_entries, new_rules
from tools import backtest as bt
from scanner_analyst import AccelConfig, accel_candles, accel_signal, trend_long_signals, trend_short_signals


VERSION = "compass-entry-v1"
M1, M5, HOUR, DAY = bt.M1, bt.M5, hourly.HOUR, hourly.DAY
EMA_BARS = 299  # A 300-row request can include one forming candle.
HOUR_BARS, DAY_BARS = 120, 40
ACCEL = AccelConfig()
TRENDS = {"trend_long": (trend_long_signals, bt.LONG), "trend_short": (trend_short_signals, bt.SHORT)}
# The replay pins neither an order book nor a TimesFM receipt.
UNPINNED_FEATURES = dict.fromkeys(("book_imb_02", "tfm_15m_bps", "tfm_15m_width_bps"))


def usable(bar, at):
    seen = bar.get("available_ms")
    return str(bar.get("confirm", "1")) == "1" and (type(seen) is not int or seen <= at)


class Unbroken(list):
    """Bars that follow each other, confirmed and known at their close (prefix): tail need not walk back over them."""


def runs(rows, step):
    """Per bar how many bars up to it follow each other. None when one was known only after its close: then tail walks."""
    out = []
    for i, row in enumerate(rows):
        if usable(row, row["ts"] + step):
            out.append(out[-1] + 1 if i and rows[i - 1]["ts"] == row["ts"] - step else 1)
        elif str(row.get("confirm", "1")) == "1":
            return None
        else:
            out.append(0)
    return out


def prefix(rows, run, end, limit):
    return rows[max(0, end - limit):end] if run is None else Unbroken(rows[end - min(limit, run[end - 1] if end else 0):end])


def tail(rows, cutoff, at, step, limit):
    """Stop at a missing, unconfirmed or late bar. An open bar is never part of the prefix."""
    expected = cutoff // step * step - step
    if type(rows) is Unbroken and rows and rows[-1]["ts"] == expected:
        return rows[-limit:]
    result = []
    for row in reversed(rows):
        if row["ts"] > expected and not result:
            continue
        if row["ts"] != expected or not usable(row, at):
            break
        result.append(row)
        if len(result) == limit:
            break
        expected -= step
    return result[::-1]


def minute_limit(names, window):
    return max(window, EMA_BARS if "ema" in names else 0,
               model_entries.BLOCK // M1 if "channel_breakout" in names else 0)


def minute_prefix(bars, cutoff, at, names, window):
    return tail(bars, cutoff, at, M1, minute_limit(names, window))


def complete_bars(minutes, step):
    """Aggregate only complete clock buckets from ordered confirmed 1m bars."""
    if type(minutes) is bt.Tape:
        return minutes.once(("complete", step), lambda: _complete_bars(minutes, step))
    return _complete_bars(minutes, step)


def _complete_bars(minutes, step):
    buckets, latest = {}, {}
    for bar in minutes:
        if str(bar.get("confirm", "1")) != "1":
            continue
        key = bar["ts"] // step * step
        row = buckets.get(key)
        if row is None:
            row = buckets[key] = {**bar, "ts": key, "count": 0}
        else:
            row.update(h=max(row["h"], bar["h"]), l=min(row["l"], bar["l"]),
                       c=bar["c"], vol=row["vol"] + bar["vol"])
        row["count"] += 1
        if type(bar.get("available_ms")) is int:
            latest[key] = max(bar["available_ms"], latest.get(key, 0))
    return [{**row, **({"available_ms": latest[key]} if key in latest else {})}
            for key, row in buckets.items() if row["count"] == step // M1]


STEADY = 48   # unbroken hours up to a minute: more than any entry below reads back (channel_breakout: 27, yesterday: 47)


def watchlist(bars, run, hours, five, names, recipe, start, stop):
    """Per bar of a replay's Tape, for the decision at its close in [start, stop): the names signals() has to judge. The
    others surely give nothing there and miss nothing: their first question, asked for all minutes in one pass over the
    columns, was already no. All names wherever a bar is missing. None: every minute is judged, as in Demo and Live."""
    import numpy as np

    col = bt.columns(bars)
    if col is None or run is None or recipe["window"] < bt.WINDOW:
        return None
    me, ts, o, h, low, c = model_entries, *(col[k] for k in ("ts", "o", "h", "l", "c"))
    at, cost, hour_at = ts + M1, recipe["cost_bps"], np.array([bar["ts"] for bar in hours], dtype=np.int64)
    first, last = np.searchsorted(at, (start, stop)).tolist()
    steady = np.asarray(run) >= minute_limit(names, recipe["window"])
    if hours:
        hour_run = runs(hours, HOUR)
        if hour_run is None:
            return None
        k = np.searchsorted(hour_at, at // HOUR * HOUR - HOUR)   # the last closed hour of each decision
        found = k < len(hours)
        k[~found] = 0
        steady &= found & (hour_at[k] == at // HOUR * HOUR - HOUR) & (np.asarray(hour_run)[k] >= STEADY)
        hour_high, hour_low = (np.array([bar[key] for bar in hours]) for key in ("h", "l"))
    elif names.intersection((*me.NAMES, *hourly.NAMES, *new_rules.TRADED)) - {"snapback"}:
        return None

    def every(step, offset=0):
        return (at - offset) % step == 0

    def day_part(name):
        may, side = np.zeros(len(at), dtype=bool), np.zeros(len(at), dtype=np.int8)
        for day in range((start - M1) // DAY * DAY, stop, DAY):
            a, b = np.searchsorted(ts, [day + part for part in me.DAY_PART[name]]).tolist()
            open_at = int(np.searchsorted(ts, day))
            if a == b:
                continue
            rows = hours[slice(*np.searchsorted(hour_at, (day - 7 * DAY, day + HOUR)).tolist())]
            levels = me._day_levels(name, rows, day, float(o[open_at]) if ts[open_at] == day else None)
            if levels:
                side[a:b] = np.where(c[a:b] > levels[0], 1, np.where(c[a:b] < levels[1], -1, 0))
                may[a:b] = side[a:b] != 0
                may[a + 1:b] &= side[a + 1:b] != side[a:b - 1]   # the minute before was beyond it as well
            elif levels is None:   # not known; nr7_breakout says so only outside yesterday's range
                may[a:b] = True
                i, j = np.searchsorted(hour_at, (day - DAY, day)).tolist()
                if name == "nr7_breakout" and j - i == 24:
                    may[a:b] = (c[a:b] < hour_low[i:j].min()) | (c[a:b] > hour_high[i:j].max())
        return may

    def channel():
        may = np.ones(len(at), dtype=bool)
        for block in range((start - M1) // me.BLOCK * me.BLOCK, stop, me.BLOCK):
            a, b = np.searchsorted(ts, (block, block + me.BLOCK)).tolist()
            j = int(np.searchsorted(hour_at, block))
            i = j - me.LENGTH * me.BLOCK // HOUR
            if a == b or i < 0:
                continue
            top, bottom = (np.concatenate([[start_at], reach.accumulate(x[a:b])[:-1]]) for start_at, reach, x in
                           ((-np.inf, np.maximum, h), (np.inf, np.minimum, low)))
            may[a:b] = (h[a:b] >= hour_high[i:j].max()) & (h[a:b] > top) | (low[a:b] <= hour_low[i:j].min()) & (low[a:b] < bottom)
        return may

    def bounce():
        floor, back = bt._rolling(hour_low, 24, "min")[k], me.BOUNCE.sweep_bars
        return (c > floor) & ((low < floor) | (bt._back(c, 1) < floor)) & (bt._back(c, back) > floor)

    def trend(sign):
        was = bt._back(c, 15)
        return every(M5) & (sign * (c - was) > 0) & (np.abs(c - was) * 1e4 >= 2 * cost * was)

    def ema(rows, step):
        """Per decision whether this step's own crossing is on its last bar."""
        may, times = every(step), np.array([bar["ts"] for bar in rows], dtype=np.int64)
        lo, hi = np.searchsorted(times, (start - step, stop - step)).tolist()
        if hi > lo:
            closes = c if rows is bars else np.array([bar["c"] for bar in rows])
            crossed = bt.ema_maybe(closes, lo, hi, EMA_BARS)
            whole = np.asarray(runs(rows, step) if rows is not bars else run)[lo:hi] >= EMA_BARS
            where = np.searchsorted(at, times[lo:hi] + step)
            good = (where < len(at)) & (at[np.minimum(where, len(at) - 1)] == times[lo:hi] + step)
            may[where[good]] = (crossed | ~whole)[good]
        return may

    analyst = bt.AnalystConfig(**recipe["analyst"])
    ask = {"breakout": lambda: bt.range_maybe(col, analyst) & np.asarray(bt.breakout_maybe(bars, analyst) or True), "accel": lambda: bt.accel_maybe(col, ACCEL),
           "trend_long": lambda: trend(1), "trend_short": lambda: trend(-1), "ema": lambda: ema(bars, M1),
           "ema5": lambda: ema(five, M5), "snapback": lambda: bt.snap_maybe(col, me.SNAPBACK), "bounce": bounce,
           "channel_breakout": channel, "cmom": lambda: every(me.cmom.WEEK, me.cmom.MONDAY + me.cmom.DELAY),
           **{name: lambda name=name: day_part(name) for name in me.DAY_PART},
           **{name: lambda step=step: every(step) for name, step in me.STEP.items() if name not in me.DAY_PART},
           **dict.fromkeys((*hourly.NAMES, *new_rules.TRADED), lambda: every(HOUR))}
    order, marks = sorted(names), np.zeros(len(at), dtype=np.int64)
    for bit, name in enumerate(order):
        marks |= (~steady | (ask[name]() if name in ask else True)).astype(np.int64) << bit
    sets = {mark: frozenset(name for bit, name in enumerate(order) if mark >> bit & 1) for mark in np.unique(marks).tolist()}
    return [sets[mark] for mark in marks.tolist()]


def ema_signal(bars, cutoff, at, step):
    rows = tail(bars, cutoff, at, step, EMA_BARS)
    if len(rows) <= bt.WINDOW:
        return None, False
    crossing = compass_compute.ema_last(rows)
    action = (bt.ema_crosses(rows).get(len(rows) - 1) if crossing is None
              else {1: bt.LONG, -1: bt.SHORT}.get(crossing))
    if action is None:
        return None, True
    return {"action": action, "score": bt.EMA_SCORE, "cross_close": rows[-1]["c"]}, True


def base_volume(bars):
    normalized = []
    for bar in bars:
        volume = bar.get("base_volume", bar["vol"])
        normalized.append({**bar, "vol": float(volume) if volume not in ("", None) else float("nan")})
    return normalized


def signals(inst, minutes, hours, days, five, extra, cutoff, at, names, recipe, *, volume=None, cmom_side=None,
            older=lambda step, start, end: ()):
    """Evaluate the roster on closed prefixes. Track strategies whose required inputs are absent.
    older(step, start, end): closed bars from before these prefixes, for the entries that look further back
    (model_entries.reader also names what else it can hold). older.fresh(names, ms, price): the entries of the new strategies."""
    names = set(names)
    window = recipe["window"]
    if len(minutes) < window or extra is None:
        return {}, names
    closed = minutes[-window:]
    config = bt.AnalystConfig(**recipe["analyst"])
    cost = recipe["cost_bps"]
    hits, missing = {}, set()

    def add(name, signal):
        if signal and signal["action"] in (bt.LONG, bt.SHORT):
            raw = signal.get("raw_score", signal["score"])
            if raw - 0.01 * cost >= config.min_score:
                hits[name] = {**signal, "raw_score": raw}

    if "breakout" in names:
        bars = base_volume(closed)
        if any(round_decision.number(bar["vol"]) is None for bar in bars[-config.volume_lookback - 1:]):
            missing.add("breakout")
        else:
            prop = bt.Analyst(config)._evaluate({"inst_id": inst, "ts": closed[-1]["ts"], "candles": bars})
            add("breakout", {"action": prop.action, "score": prop.score})
    if "accel" in names:
        bars = closed if volume is None else accel_candles(closed, {"binance_vol_1m": volume})
        if any(bar["vol"] is None for bar in bars[-ACCEL.baseline_bars - ACCEL.accel_bars:]):
            missing.add("accel")
        else:
            add("accel", accel_signal(bars, complete_bars(closed[-15:], M5)[-2:], None, ACCEL))

    if cutoff % M5 == 0:
        for name in names.intersection(TRENDS):
            find, side = TRENDS[name]
            if len(minutes) < 25:
                missing.add(name)
            elif 24 in find(minutes[-25:], cost):
                add(name, {"action": side, "score": 1.0})
    for name, bars, step in (("ema", minutes, M1), ("ema5", five, M5)):
        if name in names and cutoff % step == 0:
            hit, known = ema_signal(bars, cutoff, at, step)
            if not known:
                missing.add(name)
            add(name, hit)

    extended = names.intersection(model_entries.NAMES)
    native = names.intersection(hourly.NAMES)
    if extended or native and cutoff % HOUR == 0:
        hs = tail(hours, cutoff, at, HOUR, HOUR_BARS)
        if "bounce" in extended and len(hs) < 24:
            missing.add("bounce")
        if "channel_breakout" in extended:
            block = minutes[-1]["ts"] // model_entries.BLOCK * model_entries.BLOCK
            if (not hs or hs[0]["ts"] > block - (model_entries.LENGTH + 1) * model_entries.BLOCK
                    or block < minutes[0]["ts"]):
                missing.add("channel_breakout")
        if "cmom" in extended:
            if (cutoff - model_entries.cmom.MONDAY - model_entries.cmom.DELAY) % model_entries.cmom.WEEK:
                extended.remove("cmom")
            elif cmom_side is None or cmom_side and len(hs) < 15:
                missing.add("cmom")
        for name, signal in model_entries.latest(minutes, hs, cutoff, extended - missing, cmom_side).items():
            add(name, signal)
        if inst in ("BTCUSDT", "BTC-USDT-SWAP"):
            extended.discard("residual_btc")   # BTC has no strength against itself
        for name in extended.intersection(model_entries.RESEARCHED):
            signal, known = model_entries.researched(name, minutes, hs, cutoff, older, cost)
            if not known:
                missing.add(name)
            add(name, signal)

        if native and cutoff % HOUR == 0:
            minimum = {"squeeze": hourly.BB_N + 2, "funding_div": 20, "meanrev_trend": 84 + (cutoff // HOUR) % 4,
                       "mtf_momentum": 22}
            ds = tail(days, cutoff, at, DAY, DAY_BARS) if "mtf_momentum" in native else []
            latest = {
                "squeeze": lambda: hourly.squeeze_side(hs),
                "funding_div": lambda: hourly.funding_div_side(hs, extra["funding_bps"], extra["oi_1h_pct"]),
                "meanrev_trend": lambda: hourly.meanrev_side(hs),
                "mtf_momentum": lambda: hourly.mtf_side(hs, ds),
            }
            for name in native:
                if (len(hs) < minimum[name] or name == "mtf_momentum" and len(ds) < 21
                        or name == "funding_div" and any(round_decision.number(extra.get(key)) is None
                                                        for key in ("funding_bps", "oi_1h_pct"))):
                    missing.add(name)
                    continue
                side = latest[name]()
                if side:
                    add(name, {"action": bt.LONG if side == "long" else bt.SHORT, "score": hourly.SCORE,
                               "b277_plan": hourly.plan(name, side, hs)})
    if (own := names.intersection(new_rules.TRADED)) and cutoff % HOUR == 0:
        fresh = getattr(older, "fresh", None)
        found, unknown = fresh(own, cutoff, closed[-1]["c"]) if fresh else ({}, own)
        missing |= unknown
        for name, (side, plans) in found.items():
            add(name, {"action": bt.LONG if side > 0 else bt.SHORT, "score": hourly.SCORE,
                       "b277_plan": next(iter(plans.values())), "plans": plans})
    return hits, missing


def features(minutes, extra, hits):
    """Use the same model inputs, market context and liquidity in both consumers."""
    market = {name: round_decision.number((extra or {}).get(name)) for name in ("btc_30d_pct", "btc_wild")}
    if not hits:
        return market, {}, (None, None)
    normalized = base_volume(minutes[-max(60, round_decision.assist.HISTORY):])
    span, volume = map(round_decision.number, strategy_registry.market_features(normalized))
    payloads = {}
    extra = {key: value for key, value in extra.items() if value is not None and key not in UNPINNED_FEATURES}
    for name, signal in hits.items():
        vector = round_decision.assist.one_model_vector(normalized, signal["action"], signal["raw_score"], extra)
        if vector is not None:
            payloads[name] = {key: round_decision.number(value)
                              for key, value in zip(round_decision.assist.ONE_MODEL_INPUTS, vector)}
    return market, payloads, (span, volume)


def project_paper_row(row):
    """Apply the pinned feature set to verified feedback from older paper rounds."""
    opportunity = row["opportunity"]
    signals = [{**signal, "inputs": {**signal["inputs"], **UNPINNED_FEATURES}}
               for signal in opportunity["signals"]]
    return {**row, "opportunity": {**opportunity, "signals": signals}}


def action_signal(spec, inputs, at, liquidity, cost, eligible, plans=None):
    """plans: {setting: plan} of a new strategy: only those settings gave this signal."""
    exits = spec["allowed_exits"] if plans is None else [exit_id for exit_id in spec["allowed_exits"] if exit_id in plans]
    return {"strategy": spec["strategy"], "settings_id": spec["settings_id"], "available_ms": at,
            "inputs": inputs, "eligible": eligible, "cost_bps": dict.fromkeys(exits, cost),
            "range_bps": liquidity[0], "dollar_volume": liquidity[1], **({} if plans is None else {"fired": exits})}
