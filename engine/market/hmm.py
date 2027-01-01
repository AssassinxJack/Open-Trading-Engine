"""Two-state Bitcoin HMM. Only completed, consecutive closes make a return."""
import json

import numpy as np

HOUR = 3_600_000
YEAR = 365 * 24
NAMES = ("btc_hmm_volatile", "btc_hmm_switch")


def month_of(at):
    return int(np.datetime64(int(at), "ms").astype("datetime64[M]").astype("datetime64[ms]").astype(int))


def likelihood(x, variances):
    square = np.nan_to_num(x, nan=0.) ** 2
    logs = -.5 * (square[:, None] / variances + np.log(variances))
    logs -= logs.max(axis=1, keepdims=True)
    return np.where(np.isnan(x[:, None]), 1., np.exp(logs))


def forward(emissions, p01, p10, reset=None):
    share = p01 / (p01 + p10)
    memory = 1 - p01 - p10
    p, values = share, []
    if reset is not None:
        for (calm, volatile), restart in zip(emissions.tolist(), reset.tolist()):
            pred = share if restart else p01 + memory * p
            p = pred * volatile / ((1 - pred) * calm + pred * volatile)
            values.append(p)
    else:
        for calm, volatile in emissions.tolist():
            pred = p01 + memory * p
            p = pred * volatile / ((1 - pred) * calm + pred * volatile)
            values.append(p)
    return np.asarray(values)


def backward(filtered, p01, p10):
    # Condition on tomorrow's state, then integrate its smoothed probability.
    prior = p01 + (1 - p01 - p10) * filtered[:-1]
    from_zero = filtered[:-1] * p10 / (1 - prior)
    from_one = filtered[:-1] * (1 - p10) / prior
    p, values = float(filtered[-1]), [float(filtered[-1])]
    for zero, one in zip(from_zero[::-1].tolist(), (from_one - from_zero)[::-1].tolist()):
        p = zero + p * one
        values.append(p)
    return np.asarray(values[::-1]), from_zero, from_one


def fit(returns, previous):
    valid = np.isfinite(returns)
    if valid.sum() < YEAR:
        return None, "less than one year of BTC returns"
    center, scale = returns[valid].mean(), returns[valid].std()
    if not np.isfinite(scale) or scale < 1e-12:
        return None, "flat BTC returns"
    x = (returns - center) / scale
    square = x[valid] ** 2
    variances, p01, p10 = np.array([.25, 2.25]), .05, .05
    if previous:
        _, old_scale, calm, volatile, p01, p10 = previous
        variances = np.maximum(1e-6, np.array([calm, volatile]) * (old_scale / scale) ** 2)
    for _ in range(4):
        filtered = forward(likelihood(x, variances), p01, p10)
        state, from_zero, from_one = backward(filtered, p01, p10)
        weights = state[valid]
        counts = np.array([len(square) - weights.sum(), weights.sum()])
        if not np.isfinite(counts).all() or counts.min() < .01 * len(square):
            return None, "degenerate BTC fit"
        variances = np.maximum(1e-6, [((1 - weights) * square).sum() / counts[0], (weights * square).sum() / counts[1]])
        p01 = (1 + (state[1:] * (1 - from_one)).sum()) / (2 + (1 - state[:-1]).sum())
        p10 = (1 + ((1 - state[1:]) * from_zero).sum()) / (2 + state[:-1].sum())
    if variances[0] > variances[1]:
        variances, p01, p10 = variances[::-1], p10, p01
    if not np.isfinite([center, scale, *variances, p01, p10]).all() or variances[1] < 1.05 * variances[0]:
        return None, "indistinct BTC volatility states"
    return list(map(float, [center, scale, *variances, p01, p10])), None


def columns(ts, close, start, end, pinned=None):
    """Inclusive UTC decision hours. Same prefix math for replay and inference."""
    ts, close = np.asarray(ts, dtype=np.int64), np.asarray(close, dtype=float)
    months = {key: value for key, value in (pinned or {}).items() if int(key) <= end}
    begin = min(month_of(start) - HOUR, int(ts[0])) if len(ts) else month_of(start) - HOUR
    clock = np.arange(begin, end + HOUR, HOUR, dtype=np.int64)
    prices = np.full(len(clock), np.nan)
    valid = (ts >= begin) & (ts <= end) & (ts % HOUR == 0) & np.isfinite(close) & (close > 0)
    prices[(ts[valid] - begin) // HOUR] = np.log(close[valid])
    returns = np.diff(prices, prepend=np.nan)
    borders = clock.astype("datetime64[ms]").astype("datetime64[M]")
    cuts = np.r_[0, np.flatnonzero(borders[1:] != borders[:-1]) + 1, len(clock)]
    values = np.full((len(clock), 2), np.nan, np.float32)
    last = {"params": None, "fitted": None}
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        border = month_of(clock[lo])
        key = str(border)
        if key not in months:
            params, why = fit(returns[:lo], last["params"])
            months[key] = {"params": params, "fitted": border, "why": None} if params else {**last, "why": why}
        last = months[key]
        if clock[hi - 1] < start or not last["params"]:
            continue
        center, scale, calm, volatile, p01, p10 = last["params"]
        x = (returns[lo:hi] - center) / scale
        at = np.arange(len(x))
        observed = np.maximum.accumulate(np.where(np.isfinite(prices[lo:hi]), at, -1))
        reset = (at - observed > 24) & (np.isnan(x))
        p = forward(likelihood(x, np.array([calm, volatile])), p01, p10, reset)
        values[lo:hi] = np.column_stack((p, (1 - p) * p01 + p * p10))
    return clock[clock >= start], values[clock >= start], months


def btc(source):
    try:
        if hours := source.coin("BTCUSDT"):
            close = np.array(hours["close"], dtype=float, copy=True)
            if "series" in hours:
                close[1:][np.diff(hours["series"]) != 0] = np.nan
            return hours["ts_ms"] + HOUR, close
    except (OSError, ValueError, KeyError) as error:
        print(f"BTC HMM source left out: {error}", flush=True)
    return np.empty(0, np.int64), np.empty(0)


def archive(features, folder, start, end, opening=None):
    from engine.core.state import atomic_write

    pins = folder / "hmm-months.json"
    try:
        previous = json.loads(pins.read_text(encoding="utf-8")) if pins.exists() else {}
        if not isinstance(previous, dict):
            raise ValueError("month record must be an object")
    except (OSError, ValueError) as error:
        print(f"BTC HMM month record left out: {error}", flush=True)
        previous = {}
    previous.update(opening or {})
    src = features.Source(hours=features.HOURS_EXAM if end > features.BORDER else features.HOURS,
                          live=features.FOLDER / "_no_live_rows", upto=end - 1, closed=True)
    clock, values, months = columns(*btc(src), start, end, previous)
    if months != previous:
        atomic_write(pins, json.dumps(months, allow_nan=False))
    return (clock, values), months


def live(at, pins, *, source=None, path=None):
    from engine.core import runlock
    from engine.core.state import atomic_write
    from engine.market import features

    if path is None:
        path = features.LIVE / "hmm-hourly.json"
    fd = None
    try:
        fd = runlock.acquire(path.with_suffix(".lock"), attempts=2)
        if fd is None:
            raise OSError("observation record is busy")
        source = source if source is not None else features.Source(upto=at)
        ts, close = btc(source)
        first = month_of(at) - HOUR
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
        else:
            saved = {"first": first, "last": first - HOUR, "months": {}, "closes": {}}
        if at > saved["last"]:
            new = (ts > saved["last"]) & (ts <= at) & np.isfinite(close) & (close > 0)
            saved["closes"].update((str(t), float(c)) for t, c in zip(ts[new], close[new]))
            saved["last"] = at
        older = ts < saved["first"]
        ts = np.r_[ts[older], np.fromiter(saved["closes"], np.int64)]
        close = np.r_[close[older], np.fromiter(saved["closes"].values(), float)]
        order = np.argsort(ts)
        _, value, months = columns(ts[order], close[order], at, at, {**saved["months"], **pins})
        saved["months"].update(months)
        atomic_write(path, json.dumps(saved, allow_nan=False))
        return value[0]
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"BTC HMM hour unknown: {error}", flush=True)
        return np.full(2, np.nan, np.float32)
    finally:
        runlock.release(fd)
