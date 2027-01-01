"""the store's numbers in the form the Rust engine reads: the minutes of one coin, and hourly columns [coin, hour] of many.

Hour k is the bar that closes at T0 + (k + 1) hours; NaN is unknown. Nothing known after `until_ms` is read, and nothing from
the exam year without LOCK.json (CONTRACT.md, time borders).
"""
from __future__ import annotations

import calendar
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.core import exam_lock
from engine.core.exam_lock import Closed  # noqa: F401  what allowed() raises
from engine.learning.adaptation import DOWN, UP, WILD_AT
from engine.market import feature_hours, market_store as store

M1, HOUR, DAY, WEEK = 60_000, 3_600_000, 86_400_000, 7 * 86_400_000


def utc(year, month=1, day=1):
    return calendar.timegm((year, month, day, 0, 0, 0)) * 1000


T0, BORDER = utc(2020), utc(2025, 12)          # the border of this build's round; a later round names its own
FOLDS = tuple((utc(y, m), utc(y + m // 7, 1 if m == 7 else 7)) for y in (2022, 2023, 2024, 2025) for m in (1, 7))[:7] + ((utc(2025, 7), BORDER),)


def moved(folds, border):
    """The folds move along with the border, month by month (CRITERIA E2)."""
    month = lambda at: np.datetime64(int(at), "ms").astype("datetime64[M]").astype(int)   # noqa: E731
    by = int(month(border) - month(folds[-1][1]))
    return tuple(tuple(int(np.datetime64(int(month(at)) + by, "M").astype("datetime64[ms]").astype(np.int64)) for at in fold) for fold in folds)


SETTLE = 15 * DAY      # a trade runs 14 days at most; one more for its funding
LISTED, LIST_LEAST, BUSY = 50, 30, 30
GONE = 2 * DAY         # a coin without a minute for so long before the end does not trade any more
# Use these data as inputs only (new_inputs.SKIP).
SKIP = {"BTCDOMUSDT", "DEFIUSDT", "USDCUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT", "PAXGUSDT", "XAUTUSDT"}
SOURCE = "binance-um_"
COLUMNS = ("O", "H", "L", "C", "V", "Q", "BOUGHT", "PREM", "OI", "CROWD", "TOP", "PAID", "COVERED", "DELAY", "PAID0")


def allowed(until_ms, lock=None, border=BORDER):
    """until_ms: nothing at or after it is read. From the border of a round on, and from this build's own border on in any round, that needs the
    LOCK.json of a round, for decisions inside its own window; minutes go on 15 days further, so that their trades can end."""
    if until_ms > min(border, BORDER):
        exam_lock.allow(max(until_ms - SETTLE, BORDER + 1), lock)


def symbols(until_ms, root=store.ROOT):
    """Every contract with minutes before until_ms, dead ones too."""
    year, folder = str(np.datetime64(int(until_ms - 1), "ms"))[:4], Path(root) / "candles" / "1m"
    return [s for s in feature_hours.symbols(Path(root)) if s not in SKIP and any(f.stem <= year for f in (folder / f"{SOURCE}{s}").glob("*.parquet"))]


def read(kind, interval, name, columns, until_ms, root=store.ROOT, *, gaps=None):
    """The rows known by until_ms as float64 columns (ts_ms: int64). A column the file does not have is NaN. {}: no such series."""
    parts = []
    for path in sorted((Path(root) / kind / interval / name).glob("*.parquet")):
        if path.stem.isdigit() and utc(int(path.stem)) >= until_ms:
            continue
        try:
            schema = pq.read_schema(path)
            have = set(schema.names)
            required = {"candles": {"open", "high", "low", "close", "volume"} if interval == "1m" else {"open", "high", "low", "close"},
                        "funding": {"rate", "interval_hours"}}.get(kind, set())
            if not ({"ts_ms", "known_ms"} | required) <= have:
                raise ValueError("required columns are missing")
            if any(not pa.types.is_int64(schema.field(c).type) for c in ("ts_ms", "known_ms")) or any(
                not (pa.types.is_floating(schema.field(c).type) or pa.types.is_integer(schema.field(c).type)) for c in set(columns) & have
            ):
                raise ValueError("wrong column types")
            table = pq.read_table(path, columns=["ts_ms", "known_ms", *(c for c in columns if c in have)], partitioning=None)
            if table["ts_ms"].null_count or table["known_ms"].null_count:
                raise ValueError("missing timestamp")
            if len(table) and (pc.max(table["known_ms"]).as_py() > until_ms or pc.max(table["ts_ms"]).as_py() >= until_ms):
                table = table.filter(pc.and_(pc.less_equal(table["known_ms"], until_ms), pc.less(table["ts_ms"], until_ms)))
            ts = table["ts_ms"].to_numpy()
            if len(ts) and ((np.diff(ts) <= 0).any() or parts and len(parts[-1]["ts_ms"]) and ts[0] <= parts[-1]["ts_ms"][-1]):
                raise ValueError("timestamps are out of order")
            if len(ts):
                parts.append({"ts_ms": ts, "known_ms": table["known_ms"].to_numpy(),
                              **{c: table[c].to_numpy().astype(np.float64) if c in have else np.full(len(table), np.nan) for c in columns}})
        except (OSError, pa.ArrowException, ValueError) as error:
            if gaps is not None:
                gaps[path.relative_to(root).as_posix()] = f"{type(error).__name__}: {error}"[:200]
    return {c: np.concatenate([p[c] for p in parts]) for c in parts[0]} if parts else {}


def candle_holes(gaps, series):
    prefix = f"candles/1m/{series}/"
    years = [int(p.stem) for name in tuple(gaps) if name.startswith(prefix)
             for p in (Path(name),) if p.stem.isdigit()]
    return [(utc(y), utc(y + 1)) for y in years]


def departure(last_ms, known_ms, until_ms):
    """When everybody could see that a coin left: two days after its last trade. 0: not by until_ms."""
    notice = max(int(last_ms) + GONE, int(known_ms))
    return notice if notice <= until_ms else 0


def minutes(symbol, until_ms, root=store.ROOT, *, source=SOURCE, since=T0, gaps=None):
    """One coin's minutes, prices, quote volume and departure notice (0 while unconfirmed). A fifth array gives exceptional receipts when present."""
    names = ("open", "high", "low", "close", "volume", "taker_buy_volume", "quote_volume")
    missing = {}
    m = read("candles", "1m", source + symbol, names, until_ms, root, gaps=missing)
    if gaps is not None:
        gaps.update(missing)
    if not m:
        return None
    ts, known, cols = m["ts_ms"], m["known_ms"], np.array([m[c] for c in names])
    good = np.isfinite(cols[:5]).all(0) & (cols[:4] > 0).all(0) & (cols[4] >= 0) & (ts >= since) & (ts % M1 == 0)
    if not good.all():
        ts, known, cols = ts[good], known[good], cols[:, good]
    if len(ts) and (np.diff(ts) <= 0).any():
        raise ValueError(f"{symbol}: minutes are not in order")
    traded = np.flatnonzero(cols[4] > 0)
    if not len(traded):
        return None
    gone = departure(ts[traded[-1]], known[traded[-1]], until_ms)
    if any(start <= gone and stop > ts[traded[-1]] for start, stop in candle_holes(missing, source + symbol)):
        gone = 0
    a, b = traded[0], traded[-1] + 1 if gone else len(ts)
    out = ts[a:b], np.ascontiguousarray(cols[:6, a:b]), cols[6, a:b], gone
    return (*out, known[a:b]) if (known[a:b] > ts[a:b] + M1).any() else out


def funding(symbol, until_ms, root=store.ROOT, *, whole_minutes=True, unit=1e4, gaps=None):
    """(times, rates in bps (unit 1: as they were published), hours each covers, when each was known). whole_minutes: a payment stamped a few
    milliseconds after 08:00 is the one of 08:00, which an order of 08:00 does not pay (BLOCKS.md section 4); the training replay compares the
    milliseconds and lets it pay."""
    m = read("funding", "event", SOURCE + symbol, ("rate", "interval_hours"), until_ms, root, gaps=gaps)
    if not m:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0, np.int64)
    ts = m["ts_ms"] // M1 * M1 if whole_minutes else m["ts_ms"]
    return ts, m["rate"] * unit, m["interval_hours"], m["known_ms"]


def payments(paid, hours):
    """Of funding(unit=1): PAID and COVERED, the rates and the hours they cover, in the hour of their own time; DELAY, how many hours later than that
    the first whole hour comes at which they were known (0: the usual); PAID0, per 8 hours in percent the newest payment by its own time among those
    that were known, at most 9 hours after it."""
    times, rates, covers, known = paid
    covers = np.where(covers > 0, covers, 8.0)
    since = np.maximum(times, known - 1)                       # a decision after this moment may read it
    at, seen = (times - T0) // HOUR, (since - T0) // HOUR
    use = (at >= 0) & (at < hours)
    out = {name: np.bincount(at[use], x[use], minlength=hours) for name, x in (("PAID", rates), ("COVERED", covers))}
    out["DELAY"], out["PAID0"], before = np.zeros(hours), np.full(hours, np.nan), T0 + (np.arange(hours) + 1) * HOUR - 1
    np.maximum.at(out["DELAY"], at[use], (seen - at)[use].astype(float))
    if len(times):
        k = np.searchsorted(times, before, side="right") - 1
        while (hidden := (k >= 0) & (since[np.maximum(k, 0)] > before)).any():      # not told yet: the one before it
            k[hidden] -= 1
        good = (k >= 0) & (before - times[np.maximum(k, 0)] < 9 * HOUR)
        out["PAID0"][good] = (rates * 100 * 8 / covers)[k[good]]
    return out


def hours_of(until_ms):
    """The folder of the feature store's hours for a period: those up to the border, or for the exam months the ones made with the lock, which
    begin in 2013 too: nothing has to be joined, and no coin seems to stop at the border."""
    folder = feature_hours.HOURS if until_ms <= BORDER else feature_hours.HOURS_EXAM
    if not any(Path(folder).glob("*.parquet")):
        raise FileNotFoundError(f"{folder} has no hours: features.build({'' if until_ms <= BORDER else 'lock=...'}) comes first")
    return folder


def hourly(symbol, hours, until_ms, root=store.ROOT, folder=feature_hours.HOURS, *, gaps=None):
    """({column: [hours]}, first minute, the end of its last hour with trade) of one coin from the feature store's own hours, so that a
    rule and the model see one number; None: no hour of the perpetual."""
    path = Path(folder) / f"{symbol}.parquet"
    if not path.exists():
        return None
    about = json.loads(pq.read_schema(path).metadata[b"about"])
    names = {"O": "open", "H": "high", "L": "low", "C": "close", "V": "volume", "Q": "usd", "BOUGHT": "bought", "PREM": "premium", "OI": "oi", "CROWD": "crowd", "TOP": "top_accounts"}
    table = pq.read_table(path, columns=["ts_ms", "minutes", "source", *names.values()],
                          filters=[("ts_ms", ">=", T0), ("ts_ms", "<=", until_ms - HOUR), ("source", "==", 0)], partitioning=None)
    at = (table["ts_ms"].to_numpy() - T0) // HOUR
    traded = table["volume"].to_numpy() > 0
    if not traded.any():
        return None
    whole, out = table["minutes"].to_numpy() >= 60, {}
    for name, column in names.items():
        values, out[name] = table[column].to_numpy(), np.full(hours, np.nan)
        use = whole if name in COLUMNS[:7] else np.ones(len(at), bool)
        with np.errstate(all="ignore"):
            out[name][at[use]] = (values * 100 if name == "PREM" else np.log(values) if name in ("CROWD", "TOP") else values)[use]
    last = T0 + (int(at[traded][-1]) + 1) * HOUR
    out["listed_q"] = np.zeros(hours, dtype=bool)
    out["listed_q"][at] = traded
    return {**out, **payments(funding(symbol, until_ms, root, unit=1, gaps=gaps), hours)}, about["first_minute_ms"], last


def forced(symbol, hours, until_ms, root=store.ROOT, *, gaps=None):
    """(LIQL, LIQS) per day: dollars of longs and of shorts closed by force, on the first day bar that closes when the figure is known: two hours
    after its day, or later when it came later. Of two that come together the newest day counts."""
    out = np.full((2, hours // 24), np.nan)
    m = read("open_interest", "1d", f"coinalyze_{symbol}", ("liq_long_usd", "liq_short_usd"), until_ms, root, gaps=gaps)
    if m:
        day = -(-(np.maximum(m["known_ms"], m["ts_ms"] + DAY + 2 * HOUR) - T0) // DAY) - 1
        use = (day >= 0) & (day < hours // 24)
        for row, column in zip(out, ("liq_long_usd", "liq_short_usd")):
            row[day[use]] = m[column][use]          # in the order of time: the newest is written last
    return out


def history(names, until_ms, root=store.ROOT, threads=4, folder=feature_hours.HOURS):
    """{"symbols", "hours", "first", "last", columns [coin, hour], LIQL and LIQS [coin, day], "left_out"} of the coins that have hours. A coin
    whose files cannot be read is left out as a whole, with its reason."""
    hours, left = int((until_ms - T0) // HOUR), {}

    def one(symbol):
        gaps = {}
        try:
            got = hourly(symbol, hours, until_ms, root, folder, gaps=gaps)
            return got and (*got, forced(symbol, hours, until_ms, root, gaps=gaps))
        except Exception as error:   # noqa: BLE001  one bad file never stops the round
            left[symbol] = f"{type(error).__name__}: {error}"[:200]
        finally:
            left.update(gaps)
    with ThreadPoolExecutor(threads) as pool:
        got = dict(zip(names, pool.map(one, names)))
    names = [s for s in names if got[s]]
    if not names:
        raise ValueError(f"no coin has hours before {np.datetime64(int(until_ms), 'ms')}: nothing to test" + (f"; left out: {left}" if left else ""))
    out = {"symbols": names, "hours": hours, "first": np.array([got[s][1] for s in names], np.int64),
           "last": np.array([got[s][2] + GONE if until_ms >= got[s][2] + GONE else np.iinfo(np.int64).max for s in names], np.int64), "left_out": dict(sorted(left.items()))}
    for name in (*COLUMNS, "listed_q"):
        out[name] = np.array([got[s][0].pop(name) for s in names])
    return {**out, **{name: np.array([got[s][3][k] for s in names]) for k, name in enumerate(("LIQL", "LIQS"))}}


def content(bars, until_ms, root=store.ROOT, made_up=None, threads=4):
    """A digest of every number a run reads: the hourly columns, and the content of the files (or the made-up arrays) behind minutes and payments."""
    said = hashlib.blake2b(digest_size=16)
    for name in (*COLUMNS, "LIQL", "LIQS", "listed_q", "first", "last"):
        if name in bars:
            said.update(np.ascontiguousarray(bars[name]).data)

    def one(symbol):
        own = hashlib.blake2b(symbol.encode(), digest_size=16)
        if made_up is not None:
            for part in made_up.get(symbol) or ():
                own.update(np.ascontiguousarray(part).data)
            return own.digest()
        for kind, interval in (("candles", "1m"), ("candles", "4h"), ("candles", "1d"), ("funding", "event")):
            for path in sorted((Path(root) / kind / interval / f"{SOURCE}{symbol}").glob("*.parquet")):
                if path.stem.isdigit() and utc(int(path.stem)) >= until_ms:
                    continue                                   # nothing behind the period is even opened for this
                own.update(path.name.encode())
                try:
                    if kind != "funding" and path.stem.isdigit() and utc(int(path.stem) + 1) <= until_ms:
                        own.update(path.read_bytes())
                    else:                                      # it can hold rows known after the end: only the rows that are read
                        table = pq.read_table(path, partitioning=None, filters=[("known_ms", "<=", until_ms)])
                        for name in table.column_names:
                            own.update(name.encode() + np.ascontiguousarray(table[name].to_numpy()).tobytes())
                except (OSError, pa.ArrowException) as error:  # the sweep leaves this coin out by name when it needs the file
                    own.update(type(error).__name__.encode())
        return own.digest()
    with ThreadPoolExecutor(threads) as pool:
        for digest in pool.map(one, [*bars["symbols"], *(["funding"] if made_up is not None else [])]):
            said.update(digest)
    return said.hexdigest()


def spot_series(symbol, decisions, root=store.ROOT, folder=feature_hours.HOURS):
    """[(folder of the minutes, places in `decisions`)]: which exchange's dollar price the features table had in the hour before each decision, so
    that a label and its inputs come from one series."""
    path = Path(folder) / f"{symbol}.parquet"
    if not path.exists():
        return []
    table = pq.read_table(path, columns=["ts_ms", "source"], partitioning=None)
    ts, source = table["ts_ms"].to_numpy(), table["source"].to_numpy()
    k = np.minimum(np.searchsorted(ts, decisions - HOUR), len(ts) - 1)
    of = np.where(ts[k] == decisions - HOUR, source[k], 0)
    found = [(feature_hours.series_of(symbol, int(n), Path(root)), np.flatnonzero(of == n)) for n in np.unique(of) if n > 0]
    return [(folder, rows) for folder, rows in found if folder]


# ---------- which coins, which market ----------
def months_of(days):
    return days.astype("datetime64[M]").astype(np.int64)


def alive_hours(bars):
    """At each decision hour, did the coin trade in the preceding 24 clock hours?"""
    hours = bars["hours"]
    traded = bars["listed_q"] if "listed_q" in bars else bars["Q"] > 0
    seen = np.cumsum(np.pad(traded[:, :hours] > 0, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
    alive = seen > 0
    alive[:, 24:] = seen[:, 24:] > seen[:, :-24]
    return alive


def lists(bars, count=LISTED):
    """[coin, hour]: whether it is one of the `count` busiest for a decision at t0 + that many hours, the one after the last hour too: the most dollars
    in the calendar month before, without that month's last day (new_inputs.month_top), among the coins that traded in the 24 hours before the
    decision. That a coin left is known when it did not trade for a day; then the next one takes its place. The same for history and Demo; the
    first month has none."""
    n, hours = len(bars["symbols"]), bars["hours"]
    days = hours // 24
    date = np.datetime64(bars.get("t0", T0), "ms").astype("datetime64[D]") + np.arange(days + 2)
    month = months_of(date) - months_of(date[:1])
    dollars = np.nansum(bars["Q"][:, :days * 24].reshape(n, days, 24), axis=2)
    alive = alive_hours(bars)
    inside = month[1:days + 1] == month[:days]                 # by the calendar: this day is not the last of its month
    of, out = month[np.arange(hours + 1) // 24], np.zeros((n, hours + 1), np.uint8)
    for m in range(1, int(of[-1]) + 1):
        traded, now = dollars[:, (month[:days] == m - 1) & inside].sum(1), np.flatnonzero(of == m)
        order = np.argsort(-traded, kind="stable")             # equal: in alphabetical order
        order = order[traded[order] > 0]
        there = alive[np.ix_(order, now)]
        out[np.ix_(order, now)] = there & (np.cumsum(there, 0) <= count)
    return out


def market_minutes(btc, until_ms, t0=T0):
    """Per minute since t0 the place in lessons.MARKETS of a decision at the start of that minute, 255 unknown: BTC's move over 30 days and its
    last 24 hours against the 720 before, as rule_test.btc_move and btc_wild. btc: (ts, closes)."""
    n = int((until_ms - t0) // M1)
    close = np.full(n + 1, np.nan)             # close[k]: of the minute that ends at t0 + k minutes
    at = (btc[0] - t0) // M1 + 1
    use = (at >= 0) & (at <= n)
    close[at[use]] = btc[1][use]
    receipt = None
    if len(btc) > 2:
        receipt = t0 + np.arange(n + 1, dtype=np.int64) * M1
        receipt[at[use]] = np.maximum(receipt[at[use]], btc[2][use])
    back = 30 * 1440
    moved = np.full(n, np.nan)
    moved[back:] = (close[back:n] / close[:max(n - back, 0)] - 1) * 100
    if receipt is not None:
        clock = t0 + np.arange(back, n, dtype=np.int64) * M1
        moved[back:][(receipt[back:n] > clock) | (receipt[:len(clock)] > clock)] = np.nan
    hour = close[:n:60]                        # hour[j]: the close at t0 + j hours
    with np.errstate(invalid="ignore"):
        moves = np.r_[np.nan, np.abs(hour[1:] / hour[:-1] - 1)]
    known, total = np.r_[0, np.cumsum(np.isfinite(moves))], np.r_[0, np.cumsum(np.nan_to_num(moves))]
    j = np.arange(len(hour))
    wild = np.full(len(hour), np.nan)
    a, b, c = np.maximum(j + 1 - 744, 0), np.maximum(j + 1 - 24, 0), j + 1
    many, old = known[c] - known[b], known[b] - known[a]
    current, past, end_seen = total[c] - total[b], total[b] - total[a], np.isfinite(hour)
    if receipt is not None:
        seen = receipt[:n:60]
        end_seen &= seen <= t0 + j * HOUR
        arrival = -(-(np.maximum(seen[1:], seen[:-1]) - t0) // HOUR)
        for k in np.flatnonzero((arrival > j[1:]) & np.isfinite(moves[1:])) + 1:
            stop = min(int(arrival[k - 1]), len(hour))
            now = slice(k, min(k + 24, stop))
            before = slice(k + 24, min(k + 744, stop))
            current[now] -= moves[k]
            past[before] -= moves[k]
            many[now] -= 1
            old[before] -= 1
    ok = end_seen & (many >= 18) & (old >= 540) & (past > 0)
    wild[ok] = (current[ok] / many[ok]) / (past[ok] / old[ok])
    wild = np.repeat(wild, 60)[:n]
    place = np.where(moved > UP, 0, np.where(moved < DOWN, 1, 2)) * 2 + (wild >= WILD_AT)
    return np.where(np.isfinite(moved) & np.isfinite(wild), place, 255).astype(np.uint8)
