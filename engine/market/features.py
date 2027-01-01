"""Everything known at a whole hour, for training, exam and Demo alike.

    history(symbols, start_ms, end_ms, lock=None) -> (market, coins)      from the stored tables that build() made
    live(symbols, decision_ms) -> (market, coins)                         one hour, from the store and the live rows beside it
    Ahead(symbols, decision_ms, hours) ... .finish()                      Demo's way: all of it that is known before the hour, then the last hour alone
    bars(symbols, decision_ms, hours=9600) -> (bars, market)              the same moment for the rule engine: raw hourly bars, and the features of those hours
    build(lock=None, check=None, progress=None)                           the training job's first step: makes what is new, nothing on a repeat

Both go through market_table() and coin_table(); there is no second formula. `market` has one row an hour, `coins` one row an
hour and coin. A number is only used from its known_ms on, plus the feed's `delay` (what a live reader needs to have it).
Every feed has `<feed>__state`: 0 fresh, 1 did not exist yet, 2 missing (nobody told it, or a part that must be there is empty), 3 stale (the
newest value is too old). In 1, 2 and 3 its numbers are empty (NaN). In 0 one number may still be empty: its span is longer than the feed's
(or the coin's) history. An event of unknown size makes the sums it belongs to empty, it never counts as 0. Feature inputs are part of the model recipe.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo
import datetime as dt

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.core import exam_lock
from engine.core.state import durable_replace
from engine.market import feature_hours, market_store as store, time_gate
from engine.market.extra_inputs import _closed
from engine.market.feature_hours import BOOK_FRESH, DAY, HOUR, HOURS, HOURS_EXAM, M1, METRIC_FRESH, METRIC_LATE, PRICE, SPARSE, SUMS, SPOT_ENDS, TOP_LATE, base_of, kind_of, newest, pick, symbols as all_symbols

VERSION = "449-1"
FOLDER = store.ROOT / "_features" / VERSION
SETTLE = 15 * DAY            # behind the end of a lock's window only hours are made, for the open trades to end in; no decision and no feature
EXAM = "exam"                # the rows from the border on lie apart, so the development tables never change when the exam year opens
LIVE = store.ROOT / "_live"
START = 1_388_534_400_000    # 1 January 2014, the first hour of the market table
BORDER = 1_764_547_200_000   # 1 December 2025: later decisions only with the path of LOCK.json (CONTRACT, time borders)
FRESH, NOT_YET, MISSING, STALE = 0, 1, 2, 3
NEVER = -1
Rows = Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]   # ts, known, {name: values}


class Source:
    """The store's series, with the live rows after them, all of them through the time gate. upto: only rows known by then (a replayed live moment).
    closed: `upto` is a border: also of the calendar nothing that lies after it is read, but the Fed's meetings that were announced before it.
    wrong: {file: why it could not be read}; its feed is missing, the others go on."""

    def __init__(self, root: Path = store.ROOT, live: Path = LIVE, hours: Optional[Path] = None, upto: Optional[int] = None, closed: bool = False):
        hours = hours or (HOURS_EXAM if (HOURS_EXAM / "BTCUSDT.parquet").exists() else HOURS)   # Demo goes on behind the newest archive hours there are
        self.root, self.live, self.hours, self.upto, self._kept = Path(root), Path(live), Path(hours), upto, {}
        self.closed, self.wrong = closed, {}
        self.hold: Optional[int] = None   # as_known(): of the rows that a newer one overtook only those known by then are there
        self.held: set = set()            # when such rows became known
        self.tails: Dict[str, Tuple[int, int, Dict[str, np.ndarray]]] = {}   # keep_tail(): {coin: (its first hour, the archive's last, its newest archive hours)}

    def table(self, kind: str, name: str, interval: Optional[str] = None) -> Optional[pa.Table]:
        key = (kind, name, interval)
        if key not in self._kept:
            parts = []
            for root in (self.root, self.live):
                base = store.folder(kind, name, interval, root)
                paths = sorted(base.glob("*.parquet")) if interval else [p for p in [base / f"{name}.parquet"] if p.exists()]
                # planned times are known before: calendar() and events() look themselves; and that a whale message was sent is known at once
                until = None if kind == "calendar" and not self.closed else self.upto
                planned = name == "fomc_planned"
                t = time_gate.rows(paths, ["announced_ms"] if planned else None, until, 0, self.wrong, "announced_ms" if planned else "ts_ms" if kind == "whale" else "known_ms")
                if t is None:
                    continue
                if parts and len(parts[0]):   # where both have a moment the store counts; the live rows go on after it and fill its holes
                    t = t.select([c for c in parts[0].column_names if c in t.column_names])
                    t = t.filter(pc.invert(pc.is_in(t["ts_ms"], value_set=parts[0]["ts_ms"].combine_chunks())))
                if len(t):
                    parts.append(t)
            t = pa.concat_tables(parts, promote_options="permissive") if parts else None
            if len(parts) > 1:
                t = t.sort_by([("ts_ms", "ascending"), *([("seq", "ascending")] if "seq" in t.column_names else [])])
            self._kept[key] = t if t is not None and len(t) else None
        return self._kept[key]

    def rows(self, kind: str, name: str, columns: Sequence[str], interval: Optional[str] = None, need: bool = True) -> Optional[Rows]:
        """ts, known and the asked columns as float64. need: a row whose first column is empty is no row (a closed day)."""
        t = self.table(kind, name, interval)
        if t is None:
            return None
        cols = {c: t[c].cast(pa.float64()).to_numpy(zero_copy_only=False) for c in columns}
        ts, known = t["ts_ms"].to_numpy(), t["known_ms"].to_numpy()
        if need:
            ok = np.isfinite(cols[columns[0]])
            ts, known, cols = ts[ok], known[ok], {c: v[ok] for c, v in cols.items()}
        there = self.there(known)
        ts, known, cols = ts[there], known[there], {c: v[there] for c, v in cols.items()}
        return (ts, np.maximum.accumulate(known), cols) if len(ts) else None

    def there(self, known: np.ndarray) -> np.ndarray:
        """Which rows are there: all of them, but a row that came in after a newer one only from then on (as_known)."""
        over = known > np.minimum.accumulate(known[::-1])[::-1]
        self.held.update(known[over].tolist())
        return ~over | (known <= (np.iinfo(np.int64).max if self.hold is None else self.hold))

    def keep_tail(self, symbol: str, since: int) -> None:
        """Remember a coin's archive from `since` on, so that a second look only reads its live rows."""
        path = self.hours / f"{symbol}.parquet"
        if path.exists() and symbol not in self.tails:
            t = pq.read_table(path, partitioning=None)
            a = {c: t[c].to_numpy() for c in t.column_names}
            first = int(a["ts_ms"][np.searchsorted(a["series"], a["series"][-1])])   # age counts from the first hour of its own series
            self.tails[symbol] = first, int(a["ts_ms"][-1]), {c: v[a["ts_ms"] >= since].copy() for c, v in a.items()}

    def archive_end(self, symbol: str) -> int:
        if symbol in self.tails:
            return self.tails[symbol][1]
        path = self.hours / f"{symbol}.parquet"
        return pq.read_table(path, columns=["ts_ms"], partitioning=None)["ts_ms"][-1].as_py() if path.exists() else 0

    def coin(self, symbol: str) -> Optional[Dict[str, np.ndarray]]:
        kept = self.tails.get(symbol)
        got = [] if kept is None or not len(kept[2]["ts_ms"]) else [kept[2]]
        live = self.live / "hours" / f"{symbol}.parquet"
        for path in ([] if got else [self.hours / f"{symbol}.parquet"]) + [live]:
            if path.exists():
                try:
                    columns = list(feature_hours.COLUMNS) if path == live else None
                    t = pq.read_table(path, columns=columns, partitioning=None)
                    hours = {c: t[c].to_numpy() for c in t.column_names}
                    if path == live and (any(v.dtype.kind not in "iuf" for v in hours.values())
                                         or any(hours[c].dtype.kind not in "iu" for c in ("ts_ms", "minutes", "source", "series"))):
                        raise pa.ArrowInvalid("invalid live hours columns")
                    got.append(hours)
                except (OSError, pa.ArrowException) as e:
                    if path != live:
                        raise
                    self.wrong["/".join(path.parts[-3:])] = f"{type(e).__name__}: {str(e)[:120]}"
        if not got:
            return None
        a = dict(got[0])
        if len(got) > 1:
            b = got[1]
            _, i, j = np.intersect1d(a["ts_ms"], b["ts_ms"], return_indices=True)
            new = ~np.isin(b["ts_ms"], a["ts_ms"]) & (b["ts_ms"] > a["ts_ms"][0])   # behind the archive's end, and its holes
            b["series"] = a["series"][np.maximum(newest(a["ts_ms"], b["ts_ms"]), 0)]
            order = np.argsort(np.concatenate([a["ts_ms"], b["ts_ms"][new]]), kind="stable")
            for c, v in a.items():
                if len(i) and v.dtype == float and np.isnan(v[i]).any():   # the archive has the candles sooner than the premium: the live rows fill what is empty
                    v = v.copy()
                    v[i] = np.where(np.isnan(v[i]), b[c][j], v[i])
                a[c] = np.concatenate([v, b[c][new]])[order]
        if self.upto is not None:
            keep = a["ts_ms"] <= self.upto - HOUR
            a = {c: v[keep] for c, v in a.items()}
        if not len(a["ts_ms"]):
            return None
        part = (a["minutes"] < 60) & (a["source"] < SPARSE)   # an hour without all its minutes is unknown, also for whoever looks back on it later
        if part.any():
            a = {c: np.where(part, np.nan, v) if c in (*PRICE, *SUMS) else v for c, v in a.items()}
        return a


# ---- small sums -------------------------------------------------------------------------------------------------

def before(ts: np.ndarray, v: np.ndarray, span: int, slack: int = 5 * DAY) -> np.ndarray:
    """The value `span` ago: the newest row at or before that moment, at most `slack` older than it."""
    row = newest(ts, ts - span)
    return np.where((row >= 0) & (ts - span - ts[np.maximum(row, 0)] <= slack), v[np.maximum(row, 0)], np.nan)


def pct(new: np.ndarray, old: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.where((new > 0) & (old > 0), (new / old - 1) * 100, np.nan)


def moves(ts, v, name: str, **spans: int) -> Dict[str, np.ndarray]:
    """{name_7d_pct: change in percent over 7 days, ...}"""
    return {f"{name}_{tag.strip('_')}_pct": pct(v, before(ts, v, span)) for tag, span in spans.items()}


def steps(ts, v, name: str, **spans: int) -> Dict[str, np.ndarray]:
    """The same as a difference, for numbers that are already a percentage or an index."""
    return {f"{name}_{tag.strip('_')}_chg": v - before(ts, v, span) for tag, span in spans.items()}


def last_rows(v: np.ndarray, n: int, how: Callable) -> np.ndarray:
    """how() over the last n rows, this one included; empty before there are n."""
    out = np.full(len(v), np.nan)
    if len(v) >= n:
        out[n - 1:] = how(np.lib.stride_tricks.sliding_window_view(v, n), axis=1)
    return out


class Clock:
    """Values on a clock without holes. A sum over whole days is made from sums within UTC days, so it does not depend, to the last bit, on
    where the series begins: a live window of forty days gives what the whole history gives."""

    def __init__(self, ts: np.ndarray):
        self.first = int(ts[0]) // DAY * 24
        self.at = (ts // HOUR - self.first).astype(np.int64)
        self.days = int(self.at[-1]) // 24 + 1

    def lay(self, v: np.ndarray, empty: float = np.nan) -> np.ndarray:
        out = np.full(self.days * 24, empty)
        out[self.at] = np.where(np.isfinite(v), v, empty)
        return out

    def _windows(self, x: np.ndarray, days: int, add, none: float) -> np.ndarray:
        d = x.reshape(self.days, 24)
        head, tail = add.accumulate(d, axis=1), add.accumulate(d[:, ::-1], axis=1)[:, ::-1]
        whole, out = head[:, -1], head.copy()
        for k in range(1, days):
            out[k:] = add(out[k:], whole[:-k, None])
        rest = np.full_like(d, none)
        rest[:, :-1] = tail[:, 1:]
        out[days:] = add(out[days:], rest[:-days])
        return out.reshape(-1)

    def total(self, v: np.ndarray, days: int, least: float = 0.9) -> np.ndarray:
        """Sum over the last days x 24 hours at each row; empty with fewer than `least` of the hours."""
        s, n = self._windows(self.lay(v, 0.0), days, np.add, 0.0), self.known(v, days)
        return np.where(n >= least * days * 24, s[self.at], np.nan)

    def known(self, v: np.ndarray, days: int) -> np.ndarray:
        return self._windows(self.lay(np.isfinite(v).astype(float), 0.0), days, np.add, 0.0)[self.at]

    def mean(self, v: np.ndarray, days: int) -> np.ndarray:
        return self.total(v, days) / np.maximum(self.known(v, days), 1)

    def high(self, v: np.ndarray, days: int) -> np.ndarray:
        return np.where(self.known(v, days) >= 0.9 * days * 24, self._windows(self.lay(v, -np.inf), days, np.maximum, -np.inf)[self.at], np.nan)

    def low(self, v: np.ndarray, days: int) -> np.ndarray:
        return -self.high(-v, days)

    def ago(self, v: np.ndarray, hours: int) -> np.ndarray:
        x, at = self.lay(v), self.at - hours
        return np.where(at >= 0, x[np.maximum(at, 0)], np.nan)


# ---- the market-wide feeds ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Feed:
    name: str
    make: Callable            # (source) -> Rows, or (source, T) -> (first known, last known at T, {name: values at T}) with on_clock
    longest: int              # older than this (since known_ms + delay) is stale
    rule: str                 # when a value counts as known
    live: str                 # where the live number comes from; "" = there is none: missing in Demo
    delay: int = 0
    on_clock: bool = False
    note: str = ""
    revised: bool = False     # old figures were corrected afterwards: nobody knows what stood there at the time (CRITERIA A1, point 7)
    must: Tuple[str, ...] = ()   # these must be there, or the feed is missing; without it one number is enough


def _join(*parts: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: v for p in parts for k, v in p.items()}


def level(kind: str, file: str, column: str, name: str, interval=None, pcts=(), chgs=()) -> Callable:
    """A daily series: its level and its changes over so many days."""
    def make(src: Source) -> Optional[Rows]:
        got = src.rows(kind, file, [column], interval)
        if not got:
            return None
        ts, known, c = got
        v = c[column]
        return ts, known, _join({name: v}, moves(ts, v, name, **{f"_{d}d": d * DAY for d in pcts}), steps(ts, v, name, **{f"_{d}d": d * DAY for d in chgs}))
    return make


def fund(file: str, name: str, pcts) -> Callable:
    """A fund: the level is the price as it was traded that day. A change is the return with dividends: a split or a dividend counts from its day on
    (the source corrects every older price for all later ones, but a ratio of two such prices only knows those between them)."""
    def make(src: Source) -> Optional[Rows]:
        got = src.rows("etf", file, ["adj_close", "close_traded"])
        return got and (got[0], got[1], _join({name: got[2]["close_traded"]}, moves(got[0], got[2]["adj_close"], name, **{f"_{d}d": d * DAY for d in pcts})))
    return make


def broad_dollar(src: Source) -> Optional[Rows]:
    """The index as the Fed published it at that time: weights of goods trade until 28 January 2019, the new one from 4 February 2019."""
    new, old = (src.rows("dollar", f, ["value"]) for f in ("fed_broad_index", "fed_broad_index_goods"))
    one = lambda got: (got[0], got[1], _join({"dollar_broad": got[2]["value"]}, moves(got[0], got[2]["value"], "dollar_broad", _20d=20 * DAY, _90d=90 * DAY)))   # noqa: E731
    if new is None or old is None:   # on a new PC a source can have been away: like any other feed that is not there, missing
        return None
    return after(one(old), one(new), NEW_DOLLAR)


NEW_DOLLAR = 1_549_238_400_000   # 4 February 2019


def after(first: Rows, then: Rows, border: int) -> Rows:
    """One series that ends and the next one from the fixed day `border` on. Every change stays inside its own series."""
    a, b = first[1] < border, then[1] >= border
    return np.concatenate([first[0][a], then[0][b]]), np.concatenate([first[1][a], then[1][b]]), {k: np.concatenate([v[a], then[2][k][b]]) for k, v in first[2].items()}


def hourly(name: str, minute: Tuple[str, str], yahoo: str) -> Callable:
    """A price by the hour: the archive's minutes, then the live future, tied together where they meet."""
    def make(src: Source) -> Optional[Rows]:
        """known: the end of the hour, or when the last of its minutes was known, whichever is later."""
        kind, series = minute
        t = src.table(kind, series, "1m")
        parts = []
        if t is not None:
            if "filled" in t.column_names:   # the source repeats the last close where nothing traded
                t = t.filter(pc.equal(t["filled"], 0))
            ts, close = t["ts_ms"].to_numpy(), t["close"].to_numpy()
            hour = ts // HOUR
            end = np.flatnonzero(np.r_[hour[1:] != hour[:-1], True])
            late = np.maximum.reduceat(t["known_ms"].to_numpy(), np.r_[0, end[:-1] + 1]) if len(end) else end
            good = ts[end] % HOUR >= 50 * M1   # an hour whose last ten minutes are not there has no close
            end, late = end[good], np.maximum(late[good], (hour[end[good]] + 1) * HOUR)
            if len(end):   # an hour that was only known after a newer one was is left out: it may not count early, nor hide the newer ones
                good = late <= np.minimum.accumulate(late[::-1])[::-1]
                end, late = end[good], late[good]
            parts.append((hour[end] * HOUR, close[end], late))
        f = src.rows(kind, yahoo, ["close"], "1h")
        if f:
            ts, known, v = f[0], f[1], f[2]["close"]
            if parts:   # the future's level is brought to the spot price by the last 24 hours they share
                a, b, _ = parts[0]
                _, i, j = np.intersect1d(a, ts, return_indices=True)
                later = ts > a[-1]
                if len(i) < 24:
                    later[:] = False
                else:
                    v = v * float(np.median(b[i[-24:]] / v[j[-24:]]))
                ts, known, v = ts[later], known[later], v[later]
            parts.append((ts, v, known))
        if not parts:
            return None
        ts, v, known = (np.concatenate(x) for x in zip(*parts))
        out = {name: v, **moves(ts, v, name, _4h=4 * HOUR, _24h=DAY, _7d=7 * DAY, _30d=30 * DAY, _90d=90 * DAY)}
        mean = np.concatenate([np.full(min(len(v), 999), np.nan), np.lib.stride_tricks.sliding_window_view(v, 1000).mean(axis=1)]) if len(v) >= 1000 else np.full(len(v), np.nan)
        out[f"{name}_ma_dist_1000h_pct"] = pct(v, mean)
        return ts, np.maximum.accumulate(known), out
    return make


def major(coin: str, symbol: str) -> Callable:
    def make(src: Source) -> Optional[Rows]:
        h = src.coin(symbol)
        if h is None:
            return None
        ts, c, k = h["ts_ms"], h["close"], Clock(h["ts_ms"])
        out = {f"{coin}_usd": c}
        for tag, n in (("1h", 1), ("4h", 4), ("24h", 24), ("7d", 168), ("30d", 720), ("90d", 2160), ("365d", 8760)):
            out[f"{coin}_ret_{tag}_pct"] = pct(c, k.ago(c, n))
        r = np.log(c / k.ago(c, 1))
        out[f"{coin}_vol_24h_pct"], out[f"{coin}_vol_30d_pct"] = (np.sqrt(k.total(r * r, d) / d) * 100 for d in (1, 30))
        for d in (50, 200):
            out[f"{coin}_ma_dist_{d}d_pct"] = pct(c, k.mean(c, d))
        lo, hi = k.low(h["low"], 90), k.high(h["high"], 90)
        out[f"{coin}_range_pos_90d"] = (c - lo) / (hi - lo)
        return ts, ts + HOUR, out
    return make


def eth_btc(src: Source) -> Optional[Rows]:
    a, b = src.coin("ETHUSDT"), src.coin("BTCUSDT")
    if a is None or b is None:
        return None
    ts, i, j = np.intersect1d(a["ts_ms"], b["ts_ms"], return_indices=True)
    v, k = a["close"][i] / b["close"][j], Clock(ts)
    return ts, ts + HOUR, {f"eth_btc_{t}_pct": pct(v, k.ago(v, n)) for t, n in (("24h", 24), ("7d", 168), ("30d", 720))}


def coinbase(src: Source) -> Optional[Rows]:
    """Coinbase's price against the spot price behind the perpetual: perpetual / (1 + premium index)."""
    a, b = src.rows("candles", "coinbase_BTC-USD", ["close"], "1h"), src.coin("BTCUSDT")
    if not a or b is None:
        return None
    ts, i, j = np.intersect1d(a[0], b["ts_ms"], return_indices=True)
    prem = np.where(b["source"][j] == 0, b["premium"][j], 0.0)
    v = (a[2]["close"][i] / (b["close"][j] / (1 + prem)) - 1) * 100
    return ts, np.maximum.accumulate(np.maximum(a[1][i], ts + HOUR)), {"cb_premium_1h_pct": v, "cb_premium_pct": Clock(ts).mean(v, 1)}


def vix(src):
    got = src.rows("vix", "cboe_vix", ["close"])
    if not got:
        return None
    ts, known, c = got
    v = c["close"]
    year = last_rows(v, 252, lambda w, axis: (w < w[:, -1:]).mean(axis=axis))
    return ts, known, _join({"vix": v}, steps(ts, v, "vix", _1d=DAY, _5d=5 * DAY, _20d=20 * DAY), {"vix_rank_1y": year})


def rates(src):
    got = src.rows("rates", "treasury_curve", ["y_10yr", "y_2yr", "y_3mo"])
    if not got:
        return None
    ts, known, c = got
    ten, two, short = c["y_10yr"], c["y_2yr"], c["y_3mo"]
    return ts, known, _join({"us10y": ten, "us2y": two, "us3m": short, "curve_10y_2y": ten - two, "curve_10y_3m": ten - short},
                            steps(ts, ten, "us10y", _5d=5 * DAY, _20d=20 * DAY), steps(ts, two, "us2y", _5d=5 * DAY, _20d=20 * DAY))


def currencies(src):
    got = src.rows("dollar", "ecb_reference_rates", ["usd_per_eur", "jpy_per_eur", "cny_per_eur"])
    if not got:
        return None
    ts, known, c = got
    return ts, known, _join(*(moves(ts, c[f"{n}_per_eur"] / c["usd_per_eur"], f"usd{n}", _5d=5 * DAY, _20d=20 * DAY) for n in ("jpy", "cny")),
                            moves(ts, c["usd_per_eur"], "eurusd", _5d=5 * DAY, _20d=20 * DAY))


def raw_goods(src):
    got = src.rows("commodities", "worldbank_month", ["copper_usd_t", "gas_us_usd_mmbtu"])
    if not got:
        return None
    ts, known, c = got
    return ts, known, {f"{n}_90d_pct": pct(c[k], before(ts, c[k], 89 * DAY, 4 * DAY)) for n, k in (("copper", "copper_usd_t"), ("gas", "gas_us_usd_mmbtu"))}   # three months back


def m2_us(src):
    """Every release tells its own newest month and the months before it as they stood then: no later revision comes in."""
    got = src.rows("m2", "us_releases", ["m2_0", "m2_3", "m2_12", "month_ms"])
    if not got:
        return None
    ts, known, c = got
    with np.errstate(all="ignore"):
        year = ((c["m2_3"] > 0) & (c["m2_0"] > 0)) * 1.0
        return ts, known, {"us_m2": c["m2_0"], "us_m2_yoy_pct": pct(c["m2_0"], c["m2_12"]),
                           "us_m2_3m_pct_a_year": np.where(year > 0, ((c["m2_0"] / c["m2_3"]) ** 4 - 1) * 100, np.nan),
                           "us_m2_month_age_d": (known - c["month_ms"]) / DAY}


def m2_year(name: str, *files: Tuple[str, str, float]) -> Callable:
    """Money of a year ago against now, from a series by month."""
    def make(src):
        parts = [(r[0], r[1], r[2][col] * scale) for file, col, scale in files for r in [src.rows("m2", file, [col])] if r]
        if not parts:
            return None
        ts, first = np.unique(np.concatenate([p[0] for p in parts]), return_index=True)
        known, v = (np.concatenate([p[k] for p in parts])[first] for k in (1, 2))
        return ts, np.maximum.accumulate(known), {f"{name}_m2_yoy_pct": pct(v, before(ts, v, 365 * DAY, 3 * DAY)), f"{name}_m2_3m_pct": pct(v, before(ts, v, 89 * DAY, 4 * DAY))}
    return make


ECB_ENDS = 1_749_043_800_000   # 4 June 2025 13:30 UTC, its last row; a fixed day, so a replayed hour takes the same source as history


def told_at_once(name: str, file: str) -> Callable:
    """Changes out of rows that each hold one whole publication: the newest month, a quarter and a year before it."""
    def make(src):
        a = src.rows("m2", file, ["m2_0", "m2_3", "m2_12"])
        return a and (a[0], a[1], {f"{name}_m2_yoy_pct": pct(a[2]["m2_0"], a[2]["m2_12"]), f"{name}_m2_3m_pct": pct(a[2]["m2_0"], a[2]["m2_3"])})
    return make


def m2_europe(src):
    """Use the available ECB publication vintage at each cutoff and calculate changes within a single release."""
    a, b, c = told_at_once("ea", "euro_area_releases")(src), m2_year("ea", ("euro_area_latest", "m2", 1.0))(src), told_at_once("ea", "euro_area_seen")(src)
    b = after(a, b, ECB_ENDS + 1) if a and b else b
    return after(b, c, SEEN_FROM) if b and c else b


def m2_japan(src):
    b, c = m2_year("jp", ("japan_latest", "m2", 1.0))(src), told_at_once("jp", "japan_seen")(src)
    return after(b, c, SEEN_FROM) if b and c else b


SEEN_FROM = 1_798_588_800_000   # Cutoff for first-seen observations.


def crypto_cap(src):
    got = src.rows("market_cap", "coinmarketcap_total", ["total_market_cap_usd", "altcoin_market_cap_usd", "btc_dominance_pct", "eth_dominance_pct", "volume_24h_usd"])
    if not got:
        return None
    ts, known, c = got
    total, alt = c["total_market_cap_usd"], c["altcoin_market_cap_usd"]
    dom, eth, usd = c["btc_dominance_pct"], c["eth_dominance_pct"], c["volume_24h_usd"]
    dom = np.where(dom > 0, dom, (1 - alt / total) * 100)   # the source gives 0 on five days; the other two columns are right there
    return ts, known, _join({"total_mcap_usd": total, "btc_dom_pct": dom, "eth_dom_pct": np.where(eth > 0, eth, np.nan),
                             "crypto_volume_to_cap": np.where(usd > 0, usd / total, np.nan)},
                            moves(ts, total, "total_mcap", _1d=DAY, _7d=7 * DAY, _30d=30 * DAY), moves(ts, alt, "alt_mcap", _7d=7 * DAY, _30d=30 * DAY),
                            steps(ts, dom, "btc_dom", _7d=7 * DAY, _30d=30 * DAY))


def stablecoins(src):
    """Coins of USDT and USDC in circulation, together, from the moment both are known. Before USDC's first day it is USDT alone; from that day
    on a day without USDC's number is unknown."""
    a, b = (src.rows("stablecoins", f"coinmetrics_{c}", ["supply"]) for c in ("usdt", "usdc"))
    if not a:
        return None
    ts, known, v = a[0], a[1].copy(), a[2]["supply"].copy()
    if not b:
        v = np.where(ts < USDC_FROM, v, np.nan)
    else:
        row = newest(b[0], ts)
        same, later = (row >= 0) & (b[0][np.maximum(row, 0)] == ts), ts >= USDC_FROM
        known = np.maximum.accumulate(np.where(same, np.maximum(known, pick(row, b[1].astype(float))), known).astype(np.int64))
        v = v + np.where(same, pick(row, b[2]["supply"]), np.where(later, np.nan, 0.0))
    return ts, known, _join({"stable_usd": v}, moves(ts, v, "stable", _7d=7 * DAY, _30d=30 * DAY))


USDC_FROM = 1_533_254_400_000   # 3 August 2018, the first day Coin Metrics has it


def every_day(ts: np.ndarray, cols: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """The same rows with an empty one for every day that is not there, and which of them were there: a sum over days sees the hole."""
    days = np.arange(ts[0], ts[-1] + DAY, DAY)
    at = (ts - ts[0]) // DAY
    return days, {n: _put_at(len(days), at, v) for n, v in cols.items()}, at


def _put_at(n: int, at: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.full(n, np.nan)
    out[at] = v
    return out


def running(v: np.ndarray) -> np.ndarray:
    """A running total from the first value on. With a hole in it, it is no total any more: empty from there on."""
    out = np.full(len(v), np.nan)
    have = np.flatnonzero(np.isfinite(v))
    if len(have):
        rest = v[have[0]:]
        out[have[0]:] = np.where(np.cumsum(~np.isfinite(rest)) > 0, np.nan, np.cumsum(np.nan_to_num(rest)))
    return out


def chain(coin: str) -> Callable:
    names = ["AdrActCnt", "CapMVRVCur", "FlowInExUSD", "FlowOutExUSD", "SplyExNtv", "TxCnt", "FeeTotNtv"] + (["HashRate"] if coin == "btc" else [])

    def make(src):
        got = src.rows("network", f"coinmetrics_{coin}", names)
        if not got:
            return None
        real, known, c = got
        ts, c, there = every_day(real, c)
        net = c["FlowInExUSD"] - c["FlowOutExUSD"]
        run = running(net)
        smooth = {n: last_rows(c[n], 7, np.mean) for n in ("AdrActCnt", "TxCnt", *names[7:])}
        out = {f"{coin}_active_addr": c["AdrActCnt"], f"{coin}_mvrv": c["CapMVRVCur"], f"{coin}_fees_coins": c["FeeTotNtv"], f"{coin}_exch_net_cum_usd": run,
               f"{coin}_exch_net_1d_musd": net / 1e6, f"{coin}_exch_net_7d_musd": last_rows(net, 7, np.sum) / 1e6}
        out |= moves(ts, smooth["AdrActCnt"], f"{coin}_active_7d_avg", _30d=30 * DAY) | moves(ts, smooth["TxCnt"], f"{coin}_tx_7d_avg", _30d=30 * DAY) | moves(ts, c["SplyExNtv"], f"{coin}_exch_supply", _30d=30 * DAY)
        if coin == "btc":
            out |= {"btc_hash_rate": c["HashRate"]} | moves(ts, smooth["HashRate"], "btc_hash_7d_avg", _30d=30 * DAY)
        return real, known, {n: v[there] for n, v in out.items()}
    return make


def etf(coin: str) -> Callable:
    def make(src):
        t = src.table("etf", f"farside_{coin}_flows")
        if t is None:
            return None
        t = t.filter(pa.array(src.there(t["known_ms"].to_numpy())))
        ts, known, big = t["ts_ms"].to_numpy(), t["known_ms"].to_numpy(), t["ibit_musd" if coin == "btc" else "etha_musd"].to_numpy(zero_copy_only=False)
        total = t["total_musd"].to_numpy(zero_copy_only=False)
        funds = np.array([t[c].to_numpy(zero_copy_only=False) for c in t.column_names if c.endswith("_musd") and c != "total_musd"])
        shut = np.isnan(funds).all(axis=0)   # a holiday: every fund empty and a total of 0
        whole = np.isfinite(big)   # the biggest fund empty: the page was read before that fund had told its day, so the total is not the total
        first = int(np.argmax(np.isfinite(big))) if np.isfinite(big).any() else len(big)
        ts, known, v, whole, shut = (x[first:] for x in (ts, known, total, whole, shut))
        keep = ~shut
        ts, known, v = ts[keep], np.maximum.accumulate(known[keep]), np.where(whole[keep], v[keep], np.nan)
        return ts, known, {f"etf_{coin}_cum_musd": running(v), f"etf_{coin}_1d_musd": v, f"etf_{coin}_5d_musd": last_rows(v, 5, np.sum), f"etf_{coin}_20d_musd": last_rows(v, 20, np.sum)}
    return make


def _later(known: np.ndarray, used: np.ndarray, other: np.ndarray) -> np.ndarray:
    """A number made from two sources is known when both are."""
    return np.maximum.accumulate(np.where(used, np.maximum(known, other), known))


def etf_trade(src):
    a, b = src.rows("etf", "yahoo_ibit", ["close", "volume"]), src.rows("etf", "yahoo_etha", ["close", "volume"])
    if not a:
        return None
    known = a[1]
    usd = a[2]["close"] * a[2]["volume"]
    out = {"ibit_volume_musd": usd / 1e6, "ibit_volume_ratio_20d": usd / last_rows(usd, 20, np.mean)}
    if b:
        eth = b[2]["close"] * b[2]["volume"]
        row = newest(b[0], a[0])
        same = np.where(row >= 0, b[0][np.maximum(row, 0)], 0) == a[0]
        known = _later(known, same, b[1][np.maximum(row, 0)])
        out["etha_volume_musd"] = np.where(same, pick(row, eth), np.nan) / 1e6
        out["etha_volume_ratio_20d"] = np.where(same, pick(row, eth / last_rows(eth, 20, np.mean)), np.nan)
    return a[0], known, out


def feargreed(src):
    got = src.rows("sentiment", "alternative_fear_greed", ["value"])
    if not got:
        return None
    ts, known, c = got
    v = c["value"]
    return ts, known, _join({"fng": v, "fng_30d_avg": last_rows(v, 30, np.mean)}, steps(ts, v, "fng", _1d=DAY, _7d=7 * DAY))


def options(src):
    out, base = {}, None
    for coin in ("BTC", "ETH"):
        got = src.rows("options", f"deribit_{coin}", ["put_call_oi", "put_call_volume", "atm_iv", "skew_iv"], "event")
        if got and base is None:
            base = got[:2]
        if got:
            row = newest(got[0], base[0] + 10 * M1)   # both coins are asked in the same minutes
            near = (row >= 0) & (base[0] - got[0][np.maximum(row, 0)] <= HOUR)
            base = base[0], _later(base[1], near, got[1][np.maximum(row, 0)])
            out |= {f"opt_{coin.lower()}_{k}": np.where(near, pick(row, v), np.nan) for k, v in got[2].items()}
    return (*base, out) if base else None


def exchange_oi(src):
    got = src.rows("open_interest", "coinglass_BTC_by_exchange", ["cme_usd", "binance_usd"])
    if not got:
        return None
    ts, known, c = got
    return ts, known, _join({"cme_oi_musd": c["cme_usd"] / 1e6, "cme_to_binance_oi": c["cme_usd"] / c["binance_usd"]}, moves(ts, c["cme_usd"], "cme_oi", _7d=7 * DAY))


def margin(src):
    """Open margin positions at Bitfinex, at each whole hour."""
    out, base = {}, None
    for coin in ("BTC", "ETH"):
        a, b = (src.rows("open_interest", f"bitfinex_{coin}USD-margin-{side}", ["coins"], "1m") for side in ("long", "short"))
        if not a or not b:
            continue
        hours = np.arange(max(a[0][0], b[0][0]) // HOUR + 1, min(a[1][-1], b[1][-1]) // HOUR + 2) * HOUR   # the last one: the hour that is still to come
        long, short = (pick(newest(x[1], hours), x[2]["coins"]) for x in (a, b))
        with np.errstate(all="ignore"):
            v = np.where((long > 0) & (short > 0), np.log(long / short), np.nan)
        if base is None:
            base = hours
        row = newest(hours, base)
        got = _join({f"{coin.lower()}_margin_long_short_ln": v}, steps(hours, v, f"{coin.lower()}_margin_long_short", _7d=7 * DAY), moves(hours, long, f"{coin.lower()}_margin_longs", _7d=7 * DAY))
        out |= {k: np.where(hours[np.maximum(row, 0)] == base, pick(row, x), np.nan) for k, x in got.items()}
    return (base, base, out) if base is not None and len(base) else None


# feeds that are counted on the clock itself: events, and the calendar

def _bucket(known: np.ndarray, T: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Running total of what was known up to each T."""
    run = np.concatenate([[0.0], np.cumsum(v)])
    return run[np.searchsorted(known, T, "right")]


def _over(known, T, v, span):
    return _bucket(known, T, v) - _bucket(known, T - span, v)


def _known_over(known, T, v, mine, span=None):
    """Sum of `mine` up to T, or over `span` before it; empty when an event of unknown size is among them."""
    bad = mine & ~np.isfinite(v)
    add = lambda x: _bucket(known, T, x) if span is None else _over(known, T, x, span)   # noqa: E731
    return np.where(add(bad.astype(float)) > 0, np.nan, add(np.where(mine & ~bad, v, 0.0)))


def _during(T, start, end, v):
    """Sum of v over the events that hold at T: from start up to, not at, end."""
    on = start < end
    a, b = np.argsort(start[on], kind="stable"), np.argsort(end[on], kind="stable")
    return _bucket(start[on][a], T, v[on][a]) - _bucket(end[on][b], T, v[on][b])


def whales(src, T):
    """Sums over the messages of a day, a week, or all. A message that was changed later is one we saw but whose words of then are gone: from its own
    minute until the change its sum is unknown, after it the changed text counts, at the message's own time. """
    t = src.table("whale", "whale_alert_transfers")
    if t is None:
        return None
    sent, known, usd = t["ts_ms"].to_numpy() + M1, t["known_ms"].to_numpy(), t["usd"].to_numpy(zero_copy_only=False)
    coin, way = (np.array(t[c].to_pylist(), object) for c in ("coin", "direction"))
    usd = np.where(usd < 2e10, usd, np.nan)   # Treat implausible dollar amounts as missing.
    known = np.maximum(sent, known)

    def total(v, mine, span):
        ends = sent + span
        size = mine & np.isfinite(v)
        waits = _during(T, sent, np.where(mine & ~size, ends, np.minimum(known, ends)), mine.astype(float))
        return np.where(waits > 0.5, np.nan, _during(T, known, ends, np.where(size, v, 0.0)))

    late = known > sent
    flow, moved = np.where(way == "from_exchange", -usd, usd), np.isin(way, ("to_exchange", "from_exchange"))
    stable = np.isin(coin, ("USDT", "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "HUSD", "GUSD", "PYUSD", "USDE", "RLUSD"))
    # of a message that is still to change nobody can say which coin or way it named: it waits in every sum
    # the running total never takes in a message that was changed more than an hour later, or it would jump on the day of the change; it is empty for
    # eight days after such a message, so no difference over a week can hide one
    btc, lost = moved & (coin == "BTC"), known - sent > HOUR
    lost |= btc & ~np.isfinite(flow)
    gone = _during(T, sent, sent + 8 * DAY, lost.astype(float)) > 0.5
    out = {"whale_btc_net_cum_usd": np.where(gone, np.nan, _during(T, known, np.full(len(sent), np.iinfo(np.int64).max // 2), np.where(btc & ~lost, flow, 0.0)))}
    for name, mine in (("btc", coin == "BTC"), ("eth", coin == "ETH"), ("stable", stable)):
        for tag, span in (("24h", DAY), ("7d", 7 * DAY)):
            out[f"whale_{name}_net_{tag}_musd"] = total(np.where(moved & mine, flow, 0.0), late | (moved & mine), span) / 1e6
    made = stable & np.isin(way, ("minted", "burned"))
    out["whale_stable_minted_7d_musd"] = total(np.where(made, np.where(way == "burned", -usd, usd), 0.0), late | made, 7 * DAY) / 1e6
    out["whale_posts_24h"] = _over(sent, T, np.ones(len(sent)), DAY)
    return sent[0], pick(newest(sent, T), sent.astype(float)), out


def news(src, T):
    names = ["articles", "crypto", "crypto_tone", "econ", "econ_tone", "rates", "rates_tone"]
    got = src.rows("news", "gdelt_15m", names)
    if not got:
        return None
    _, known, c = got
    day, week = ({n: _over(known, T, c[n], s) for n in names} for s in (DAY, 7 * DAY))
    hour = _over(known, T, c["crypto"], HOUR)
    files = _over(known, T, np.ones(len(known)), 7 * DAY)   # hours the source left out do not count as silence
    enough, part = _over(known, T, np.ones(len(known)), DAY) >= 86, files >= 605   # nine in ten of the files of a day, of a week
    with np.errstate(all="ignore"):
        share = day["crypto"] / day["articles"] * 100
        out = {"news_crypto_share_24h_pct": share, "news_crypto_share_to_week": share / (week["crypto"] / week["articles"] * 100), "news_crypto_1h": np.where(_over(known, T, np.ones(len(known)), HOUR) >= 4, hour, np.nan),
               "news_crypto_tone_24h": day["crypto_tone"] / day["crypto"], "news_econ_tone_24h": day["econ_tone"] / day["econ"],
               "news_econ_tone_to_week": day["econ_tone"] / day["econ"] - week["econ_tone"] / week["econ"], "news_rates_share_24h_pct": day["rates"] / day["articles"] * 100,
               "news_rates_tone_24h": day["rates_tone"] / day["rates"]}
    out = {k: np.where(enough & (part | ~np.isin(k, ("news_crypto_share_to_week", "news_econ_tone_to_week"))), v, np.nan) for k, v in out.items()}
    return known[0], pick(newest(known, T), known.astype(float)), out


def forced(src, T):
    t = src.table("liquidations", "binance_all", "event")
    if t is None:
        return None
    t = t.sort_by("known_ms")
    known, usd = t["known_ms"].to_numpy(), t["price"].to_numpy(zero_copy_only=False) * t["size"].to_numpy(zero_copy_only=False)
    side, plain = np.char.lower(np.array(t["side"].to_pylist(), str)), np.array([str(x).endswith("USDT") for x in t["inst"].to_pylist()])
    return known[0], pick(newest(known, T), known.astype(float)), {
        f"forced_{s}_{tag}_musd": _known_over(known, T, usd, plain & (side == s), span) / 1e6 for s in ("long", "short") for tag, span in (("1h", HOUR), ("24h", DAY))}


SURPRISE = tuple(dt.date(2020, 3, d).toordinal() - 719_163 for d in (3, 15))   # two decisions of the Fed that nobody had planned


def _said(text) -> float:
    m = re.match(r"[<>]?(-?[\d.,]+)\s*([KMBT%]?)", str(text or ""))
    return float(m[1].replace(",", "")) if m and re.search(r"\d", m[1]) else np.nan


FOMC = ("FOMC Statement", "Federal Funds Rate")

# The store's pre-2021 statement times, captured once. The scheduled March 2020 meeting was cancelled.
PAST_FOMC = np.array((
    "2014-01-29T19:00 2014-03-19T18:00 2014-04-30T18:00 2014-06-18T18:00 "
    "2014-07-30T18:00 2014-09-17T18:00 2014-10-29T18:00 2014-12-17T19:00 "
    "2015-01-28T19:00 2015-03-18T18:00 2015-04-29T18:00 2015-06-17T18:00 "
    "2015-07-29T18:00 2015-09-17T18:00 2015-10-28T18:00 2015-12-16T19:00 "
    "2016-01-27T19:00 2016-03-16T18:00 2016-04-27T18:00 2016-06-15T18:00 "
    "2016-07-27T18:00 2016-09-21T18:00 2016-11-02T18:00 2016-12-14T19:00 "
    "2017-02-01T19:00 2017-03-15T18:00 2017-05-03T18:00 2017-06-14T18:00 "
    "2017-07-26T18:00 2017-09-20T18:00 2017-11-01T18:00 2017-12-13T19:00 "
    "2018-01-31T19:00 2018-03-21T18:00 2018-05-02T18:00 2018-06-13T18:00 "
    "2018-08-01T18:00 2018-09-26T18:00 2018-11-08T19:00 2018-12-19T19:00 "
    "2019-01-30T19:00 2019-03-20T18:00 2019-05-01T18:00 2019-06-19T18:00 "
    "2019-07-31T18:00 2019-09-18T18:00 2019-10-30T18:00 2019-12-11T19:00 "
    "2020-01-29T19:00 2020-04-29T18:00 2020-06-10T18:00 2020-07-29T18:00 "
    "2020-09-16T18:00 2020-11-05T19:00 2020-12-16T19:00"
).split(), dtype="datetime64[ms]").astype(np.int64)


def announced(ts: np.ndarray) -> np.ndarray:
    """When a planned meeting of the Fed was surely known: its calendar of a year is out before 1 December of the year before."""
    year = ts.astype("datetime64[ms]").astype("datetime64[Y]")
    return ((year - np.timedelta64(1, "Y")).astype("datetime64[M]") + np.timedelta64(11, "M")).astype("datetime64[ms]").astype(np.int64)


def events(src: Source) -> Optional[dict]:
    """The calendar's rows with the live week after them; `live` rows also bring the published numbers."""
    if "events" not in src._kept:
        parts = [t for t in (src.table("calendar", n) for n in ("forexfactory_events", "week")) if t is not None]
        if not parts:
            return None
        end = parts[0]["ts_ms"][-1].as_py() if len(parts) > 1 else None
        if end:
            parts[1] = parts[1].filter(pc.greater(parts[1]["ts_ms"], end))
        cols = ["ts_ms", "known_ms", "currency", "impact", "name", "actual", "forecast"]
        t = pa.concat_tables([p.select(cols) for p in parts])
        src._kept["events"] = {c: np.array(t[c].to_pylist(), object) if c not in ("ts_ms", "known_ms") else t[c].to_numpy() for c in cols}
    return src._kept["events"]


def _next(moments: np.ndarray, T: np.ndarray) -> np.ndarray:
    if not len(moments):
        return np.full(len(T), np.nan)
    row = np.searchsorted(moments, T, "right")
    left = np.where(row < len(moments), moments[np.minimum(row, len(moments) - 1)] - T, np.nan)
    return left / HOUR


def _since(moments, T):
    if not len(moments):
        return np.full(len(T), np.nan)
    row = newest(moments, T)
    return np.where(row >= 0, T - moments[np.maximum(row, 0)], np.nan) / HOUR


TALK = "Speaks|Testif|Press Conference"


def _schedules(src: Source, T: np.ndarray, told: np.ndarray, reach: int) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    """(which moments, the planned events, how far they reach): in Demo the week's calendar as it stood at each moment, by its dated versions;
    before the first version, and in training, the one calendar there is. An event that was moved later is planned at its old time until then."""
    path, plans = src.live / "calendar" / "versions.jsonl", []
    for line in [] if src.closed or not path.exists() else path.read_bytes().split(b"\n")[:-1]:
        try:
            v = json.loads(line)
            at = [(int(dt.datetime.fromisoformat(e["date"]).timestamp() * 1000), e) for e in v["page"]]
            seen = int(v["seen_ms"])
            plan = sorted({t for t, e in at if e["country"] == "USD" and e["impact"].lower() == "high" and not re.search(TALK, e["title"])}), max((t for t, _ in at), default=0) + 5 * DAY
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):   # a line half written
            continue
        if at and (not plans or plans[-1][1:] != plan):   # another forecast only is no other plan
            plans.append((seen, *plan))
    edges = [*(p[0] for p in plans), np.iinfo(np.int64).max]
    out = [(T < edges[0], told, reach)] + [((T >= a) & (T < b), np.unique(np.r_[told[told <= a], [t for t in plan if t > a]]).astype(np.int64), far)
                                           for (a, plan, far), b in zip(plans, edges[1:])]
    return [x for x in out if x[0].any()]


def calendar(src, T):
    """Planned times only, so they may be read before they come. Nothing here says what was published."""
    fed, when = PAST_FOMC, announced(PAST_FOMC)
    if (more := src.table("calendar", "fomc_planned")) is not None:
        fed, when = np.r_[fed, more["ts_ms"].to_numpy()], np.r_[when, more["announced_ms"].to_numpy()]
    plans = np.full(len(T), np.nan)
    for at in np.unique(when):   # each meeting counts from its own announcement on
        plans = np.fmin(plans, np.where(at <= T, _next(np.sort(fed[when == at]), T), np.nan))
    e = events(src)
    if e is None:
        known = np.isfinite(plans)
        return (int(when.min()), np.where(known, T, np.nan), {"hours_to_fomc": np.floor(plans)}) if known.any() else None
    ts, high = e["ts_ms"], np.array([str(x).lower() == "high" for x in e["impact"]])
    usd = high & (e["currency"] == "USD")
    talk = np.array([bool(re.search(TALK, str(n))) for n in e["name"]])
    of = lambda *n: np.unique(ts[(e["currency"] == "USD") & np.isin(e["name"], n)])   # noqa: E731
    plan = np.unique(ts[usd & ~talk])
    told = plan[~np.isin(plan // DAY, SURPRISE)]   # an event nobody had announced only counts afterwards
    end = int(ts[-1])
    # how far the calendar on hand reaches: over a weekend it is not empty but not there yet; behind a border nothing is known
    reach = src.upto if src.closed else end + 5 * DAY
    first, soon = np.full(len(T), np.nan), np.full(len(T), np.nan)
    for mine, told, reach in _schedules(src, T, told, reach):
        t = T[mine]
        left = _next(told, t)
        first[mine] = np.where(left <= 48, left, np.where(t + 2 * DAY <= reach, 48.0, np.nan))
        soon[mine] = np.where(t + DAY <= reach, np.searchsorted(told, t + DAY, "right") - np.searchsorted(told, t, "right"), np.nan)
    out = {"hours_to_usd_event": first, "hours_since_usd_event": _since(plan, T),
           "usd_events_next_24h": soon,
           "hours_to_fomc": plans, "hours_since_fomc": _since(of(*FOMC), T), "hours_since_cpi": _since(of("CPI m/m", "CPI y/y"), T),
           "hours_since_jobs": _since(of("Non-Farm Employment Change"), T)}
    day = T // DAY
    span = np.arange(day[0], day[-1] + 370)
    shut = np.array([(d + 3) % 7 < 5 and _closed("nyse", int(d) * DAY) for d in span])
    near = np.flatnonzero(shut)
    out["days_to_us_holiday"] = (span[near][np.searchsorted(span[near], day)] - day).astype(float)
    ny = _new_york(T)
    out |= {"hour_utc": T // HOUR % 24, "weekday": (day + 3) % 7, "hour_new_york": ny}
    return int(ts[0]), np.where(T >= ts[0], np.minimum(T, end + 7 * DAY).astype(float), np.nan), {k: np.floor(v) if k.startswith("hours_") else v for k, v in out.items()}


def _new_york(T: np.ndarray) -> np.ndarray:
    zone, days = ZoneInfo("America/New_York"), np.unique(T // HOUR)
    hour = np.array([dt.datetime.fromtimestamp(int(h) * 3600, zone).hour for h in days], float)
    return hour[np.searchsorted(days, T // HOUR)]


def published(*names: Tuple[str, str]) -> Callable:
    """Numbers as they were published: {column: name in the calendar}, with the surprise against the forecast."""
    def make(src):
        e = events(src)
        if e is None:
            return None
        rows = {}
        for col, name in names:
            for i in np.flatnonzero((e["currency"] == "USD") & (e["name"] == name)):
                v = _said(e["actual"][i])
                if np.isfinite(v) and (src.upto is None or e["known_ms"][i] <= src.upto):
                    r = rows.setdefault(int(e["ts_ms"][i]), {"known": 0})
                    r["known"], r[col] = max(r["known"], int(e["known_ms"][i])), v
                    r[f"{col}_surprise"] = v - _said(e["forecast"][i])
        if not rows:
            return None
        ts = np.array(sorted(rows))
        known = np.maximum.accumulate([rows[t]["known"] for t in ts])
        return ts, known, {k: np.array([rows[t].get(k, np.nan) for t in ts]) for col, _ in names for k in (col, f"{col}_surprise")}
    return make


def jobs(src):
    got = published(("jobs", "Non-Farm Employment Change"), ("unemployment", "Unemployment Rate"), ("wages", "Average Hourly Earnings m/m"))(src)
    if not got:
        return None
    ts, known, c = got
    ok = np.isfinite(c["jobs"]) | np.isfinite(c["unemployment"])
    ts, known, c = ts[ok], known[ok], {k: v[ok] for k, v in c.items()}
    return ts, known, {"jobs_change_k": c["jobs"], "jobs_surprise": c["jobs_surprise"], "jobs_3m_avg_k": last_rows(c["jobs"], 3, np.mean), "unemployment_pct": c["unemployment"],
                       "unemployment_surprise": c["unemployment_surprise"], "unemployment_12m_chg": c["unemployment"] - before(ts, c["unemployment"], 350 * DAY, 75 * DAY), "wages_mom_pct": c["wages"]}


def prices(src):
    got = published(("m", "CPI m/m"), ("core", "Core CPI m/m"), ("y", "CPI y/y"), ("corey", "Core CPI y/y"))(src)
    if not got:
        return None
    ts, known, c = got
    return ts, known, {"cpi_mom_pct": c["m"], "cpi_surprise": c["m_surprise"], "cpi_core_mom_pct": c["core"], "cpi_core_surprise": c["core_surprise"], "cpi_yoy_pct": c["y"], "cpi_core_yoy_pct": c["corey"]}


BARS = "Yahoo's chart data, asked every hour"
CLOSE = "the close in New York counts from midnight UTC + 1 hour"
FEEDS: Tuple[Feed, ...] = (
    Feed("btc", major("btc", "BTCUSDT"), 2 * HOUR, "the end of the hour", "Binance's public 1h candles, as the desk asks them", note="spot exchanges before 2020"),
    Feed("eth", major("eth", "ETHUSDT"), 2 * HOUR, "the end of the hour", "Binance's public 1h candles, as the desk asks them", note="spot exchanges before 2020"),
    Feed("eth_btc", eth_btc, 2 * HOUR, "the end of the hour", "from the two above"),
    Feed("coinbase", coinbase, 4 * HOUR, "the end of the hour + 10 minutes, so an hour later at the decision", "Coinbase's public 1h candles, as the desk asks them", delay=10 * M1),
    Feed("gold", hourly("gold", ("gold", "dukascopy_XAUUSD_bid"), "yahoo_gold"), 5 * DAY, "the end of the hour + 15 minutes, so an hour later at the decision", BARS + " (future GC=F, brought to the spot level)", delay=15 * M1, note="Dukascopy minute data"),
    Feed("silver", hourly("silver", ("silver", "oanda_XAGUSD"), "yahoo_silver"), 5 * DAY, "as gold", BARS + " (SI=F)", delay=15 * M1, note="OANDA minute data"),
    Feed("spx", hourly("spx", ("shares", "oanda_SPX500USD"), "yahoo_spx"), 5 * DAY, "as gold", BARS + " (ES=F)", delay=15 * M1, note="OANDA minute data"),
    Feed("ndx", hourly("ndx", ("shares", "oanda_NAS100USD"), "yahoo_ndx"), 5 * DAY, "as gold", BARS + " (NQ=F)", delay=15 * M1, note="OANDA minute data"),
    Feed("nasdaq", level("shares", "yahoo_ixic", "close", "nasdaq", pcts=(1, 5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("dow", level("shares", "yahoo_dji", "close", "dow", pcts=(5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("russell", level("shares", "yahoo_rut", "close", "russell", pcts=(5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("vix", vix, 5 * DAY, CLOSE, "Cboe's day file, else Yahoo", delay=HOUR),
    Feed("dxy", level("dollar", "yahoo_dollar_index", "close", "dxy", pcts=(1, 5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("dollar_broad", broad_dollar, 14 * DAY, "the Fed's H.10: Monday 21:30 UTC after its week", "the Fed's page", note="until 28 Jan 2019 the index of goods trade, as it was then; the level jumps to the new index on 4 Feb 2019"),
    Feed("currencies", currencies, 6 * DAY, "midnight UTC after the ECB sets them", "the ECB's file", delay=HOUR, must=("usdjpy_5d_pct", "usdcny_5d_pct", "eurusd_5d_pct")),
    Feed("rates", rates, 6 * DAY, "22:00 UTC the next working day (late estimate)", "the Treasury's day file", must=("us10y", "us2y", "us3m")),
    Feed("fed_funds", level("rates", "nyfed_fed_funds", "rate", "fed_funds", chgs=(30, 180)), 6 * DAY, "22:00 UTC the next working day (late estimate)", "New York Fed"),
    Feed("bonds", fund("yahoo_tlt", "tlt", (5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("oil", level("commodities", "yahoo_wti_future", "close", "oil", pcts=(5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR, note="below zero on 20 Apr 2020: the change is empty there"),
    Feed("raw_goods", raw_goods, 45 * DAY, "7 days after the month (late estimate)", "World Bank's month file", must=("copper_90d_pct", "gas_90d_pct"), revised=True),
    Feed("m2_us", m2_us, 45 * DAY, "midnight UTC after the Fed's H.6 of that day; every value as published then", "the Fed's page", must=("us_m2", "us_m2_yoy_pct")),
    Feed("m2_europe", m2_europe, 100 * DAY, "the ECB's own stamp to June 2025; after that 35 days after the month", "ECB", note="after June 2025 the values of today, revised", revised=True),
    Feed("m2_china", m2_year("cn", ("china_imf", "m2", 1.0), ("china_nbs", "m2", 100.0)), 45 * DAY, "25 days after the month (late estimate)", "", note="revised later; the open source ends in February 2026", revised=True),
    Feed("m2_japan", m2_japan, 45 * DAY, "20 days after the month (late estimate)", "Bank of Japan", note="revised later", revised=True),
    Feed("jobs", jobs, 45 * DAY, "5 minutes after the release; the number as published then", "BLS, asked in the hour of the release; forecast from the week's calendar", note="the old forecasts have no date: the last one before the release", must=("jobs_change_k", "unemployment_pct")),
    Feed("inflation", prices, 60 * DAY, "5 minutes after the release; the number as published then", "BLS, asked in the hour of the release; forecast from the week's calendar", note="the old forecasts have no date: the last one before the release", must=("cpi_yoy_pct",)),
    Feed("calendar", calendar, 2 * DAY, "planned times, known a week ahead", "Forex Factory's week file and the Fed's calendar", on_clock=True,
         note="Legacy release data records the final date. New snapshots retain schedule changes."),
    Feed("crypto_cap", crypto_cap, 3 * DAY, "an hour after 00:00 UTC (late estimate)", "CoinMarketCap's open chart data", must=("total_mcap_usd", "btc_dom_pct"), revised=True),
    Feed("stablecoins", stablecoins, 4 * DAY, "12 hours after the day (late estimate)", "Coin Metrics", revised=True),
    Feed("chain_btc", chain("btc"), 4 * DAY, "12 hours after the day (late estimate)", "Coin Metrics", note="flows are revised by the source", must=("btc_active_addr", "btc_mvrv", "btc_exch_net_cum_usd", "btc_hash_rate"), revised=True),
    Feed("chain_eth", chain("eth"), 4 * DAY, "12 hours after the day (late estimate)", "Coin Metrics", note="flows are revised by the source", must=("eth_active_addr", "eth_exch_net_cum_usd"), revised=True),
    Feed("etf_btc", etf("btc"), 5 * DAY, "12:00 UTC the next day, or when first seen if later", "Farside's page"),
    Feed("etf_eth", etf("eth"), 5 * DAY, "12:00 UTC the next day, or when first seen if later", "Farside's page"),
    Feed("etf_trade", etf_trade, 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR),
    Feed("gbtc", fund("yahoo_gbtc", "gbtc_usd", (5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR, note="the price as traded that day: it jumps at a split and when a new fund was split off (GBTC 31 Jul 2024)"),
    Feed("ethe", fund("yahoo_ethe", "ethe_usd", (5, 20)), 5 * DAY, CLOSE, "Yahoo, once a day", delay=HOUR, note="the price as traded that day: it jumps at a split and when a new fund was split off (GBTC 31 Jul 2024)"),
    Feed("feargreed", feargreed, 3 * DAY, "01:00 UTC of the day it is stamped with", "alternative.me"),
    Feed("dvol_btc", level("dvol", "deribit_BTC", "close", "btc_dvol", "1h", chgs=(1, 7)), 4 * HOUR, "the end of the hour + 10 minutes, so an hour later at the decision", "Deribit's public DVOL, as the desk asks it", delay=10 * M1),
    Feed("dvol_eth", level("dvol", "deribit_ETH", "close", "eth_dvol", "1h", chgs=(1, 7)), 4 * HOUR, "the end of the hour + 10 minutes, so an hour later at the decision", "Deribit's public DVOL", delay=10 * M1),
    Feed("options", options, 3 * HOUR, "the moment of the snapshot + 15 minutes", "the desk's own hourly file", delay=15 * M1, must=("opt_btc_put_call_oi", "opt_btc_atm_iv", "opt_eth_put_call_oi", "opt_eth_atm_iv")),
    Feed("exchange_oi", exchange_oi, 4 * DAY, "a day later (late estimate)", "", note="Coinglass gives its last 1,000 days, and only through Firecrawl (paid credits)", must=("cme_oi_musd",)),
    Feed("margin", margin, 3 * HOUR, "a minute later + 15 minutes", "Bitfinex's public statistics", delay=15 * M1),
    Feed("whales", whales, 4 * DAY, "a minute after the message + 10 minutes", "the channel's public web page", delay=10 * M1, on_clock=True),
    Feed("news", news, 6 * HOUR, "15 minutes after the file's own time (late estimate)", "GDELT's newest files", on_clock=True, must=("news_crypto_share_24h_pct",)),
    Feed("forced", forced, 6 * HOUR, "the moment itself + 15 minutes", "the desk's own stream", delay=15 * M1, on_clock=True, note="coverage begins with locally collected snapshots"),
)


# the day a feed began in the world, where the store begins later or the feed is not there at all
BEGAN = {k: int(np.datetime64(v, "ms").astype(np.int64)) for k, v in dict(
    eth="2015-08-07", eth_btc="2015-08-07", coinbase="2015-07-20", stablecoins="2014-10-07", chain_eth="2015-07-31", etf_btc="2024-01-12", etf_eth="2024-07-24", etf_trade="2024-01-12",
    gbtc="2015-05-12", ethe="2019-06-15", feargreed="2018-02-01", dvol_btc="2021-03-24", dvol_eth="2021-03-24", options="2026-11-29", exchange_oi="2024-04-06", margin="2016-11-01",
    whales="2019-04-04", news="2015-02-18", forced="2026-11-25", premium="2020-01-01", funding="2020-01-01", oi="2020-09-01", crowd="2020-09-01", top="2020-09-01", liq="2020-11-11",
    bybit="2020-08-05", book="2023-01-01", book_far="2023-01-01").items()}


def _state(last: np.ndarray, T: np.ndarray, longest: int, must: Dict[str, np.ndarray], began: int = 0) -> np.ndarray:
    """last: when the newest value at T was known, NaN when there was none yet. must: the numbers without which the feed is missing. began: the
    feed's first day in the world. Whether a coin or a feed will get its first value later is never told: until then it is missing."""
    empty = np.any([~np.isfinite(v) for v in must.values()], axis=0) if must else np.zeros(len(T), bool)
    with np.errstate(invalid="ignore"):
        out = np.where(~np.isfinite(last), np.where(T < began, NOT_YET, MISSING), np.where(T - last > longest, STALE, np.where(empty, MISSING, FRESH)))
    return out.astype(np.int8)


def as_known(src: Source, at: np.ndarray, delay: int, once: Callable) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    """once(at), as each of these moments saw it. A row that came in after a newer one neither hides that one nor counts early: the feed is worked
    out again for each stretch between such arrivals, with the rows there were then. Without them, as nearly always, once is enough."""
    src.hold, src.held = None, set()
    got = once(at)
    late = sorted({k + delay for k in src.held if k + delay > at[0]}) if len(at) else []
    if not late:
        return got
    edges, parts = [int(at[0]), *(k for k in late if k <= at[-1]), int(at[-1]) + 1], []
    try:
        for a, b in zip(edges, edges[1:]):
            mine = at[(at >= a) & (at < b)]
            if len(mine):
                src.hold = a - delay
                parts.append((len(mine), once(mine)))
    finally:
        src.hold = None
    names = dict.fromkeys(n for _, p in parts for n in p[0])
    first = [p[2]["verified_start_ms"] for _, p in parts if p[2]]
    return ({n: np.concatenate([p[0].get(n, np.full(k, np.nan)) for k, p in parts]) for n in names}, np.concatenate([p[1] for _, p in parts]),
            {"verified_start_ms": min(first)} if first else {})


def _feed(feed: Feed, src: Source, T: np.ndarray, live: bool) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    return as_known(src, T, feed.delay, lambda at: _feed_once(feed, src, at, live))


def _feed_once(feed: Feed, src: Source, T: np.ndarray, live: bool) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    make = (lambda s: feed.make(s, T - feed.delay)) if feed.on_clock else feed.make
    got = None if live and not feed.live else make(src)
    if not got:
        return {}, _state(np.full(len(T), np.nan), T, 0, {}, BEGAN.get(feed.name, 0)), {}
    if feed.on_clock:
        first, last, cols = got
        cols = {k: np.asarray(v, float) for k, v in cols.items()}
    else:
        ts, known, rows = got
        known = known + feed.delay
        first, row = int(known[0]), newest(known, T)
        last = pick(row, known.astype(float))
        cols = {k: pick(row, np.asarray(v, float)) for k, v in rows.items()}
    any_one = {"any": np.where(np.any([np.isfinite(v) for v in cols.values()], axis=0), 0.0, np.nan)}
    state = _state(last, T - feed.delay if feed.on_clock else T, feed.longest, {n: cols[n] for n in feed.must} or any_one, BEGAN.get(feed.name, 0))
    return {k: np.where(state == FRESH, v, np.nan) for k, v in cols.items()}, state, {"verified_start_ms": int(first)}


def market_table(src: Source, T: np.ndarray, live: bool = False) -> Tuple[pa.Table, dict]:
    cols, about = {"decision_ms": pa.array(T, pa.int64())}, {}
    for feed in FEEDS:
        got, state, about[feed.name] = _feed(feed, src, T, live)
        for name in NAMES[feed.name]:
            cols[name] = pa.array(np.asarray(got.get(name, np.full(len(T), np.nan)), np.float32))
        extra = set(got) - set(NAMES[feed.name])
        if extra:
            raise ValueError(f"{feed.name}: names not in NAMES: {sorted(extra)}")
        cols[f"{feed.name}__state"] = pa.array(state)
    return pa.table(cols), about


# ---- per coin -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CoinFeed:
    name: str
    longest: int
    rule: str
    live: str
    note: str = ""
    revised: bool = False


COIN_FEEDS = (
    CoinFeed("candles", HOUR, "the end of the hour", "Binance's public 1h candles, as the desk asks them", "a coin has a row only for hours with a candle and a trade in the last 24 hours; before its perpetual the spot exchanges, then `perpetual` is 0; those rows only up to 1 Jan 2020, for every coin with a dollar price"),
    CoinFeed("premium", 5 * M1, "the end of the minute", "Binance's public premium index, as the desk asks it"),
    CoinFeed("funding", 9 * HOUR, "a minute after the payment: the payment of the decision's own minute does not count", "Binance's public funding rates, as the desk asks them"),
    CoinFeed("oi", 20 * M1, "10 minutes after the label of the figure: part of the files label it 5 minutes early", "Binance's public open interest figures, as the desk asks them"),
    CoinFeed("crowd", 20 * M1, "10 minutes after the label of the figure: part of the files label it 5 minutes early", "Binance's public account ratio, as the desk asks it"),
    CoinFeed("top", 35 * M1, "20 minutes after the figure's own time", "Binance's two public ratios of the large accounts, asked from 17 minutes before the hour, one a second"),
    CoinFeed("liq", 2 * DAY, "2 hours after the UTC day", "the desk's own Coinalyze files"),
    CoinFeed("bybit", 4 * DAY, "12 hours after the UTC day", "the desk's own Bybit files", "15 coins"),
    CoinFeed("cap", 4 * DAY, "12 hours after the day (late estimate)", "Coin Metrics", "calculated back by the source; only where the same coin is certain (NOT_THE_SAME)", True),
    CoinFeed("book", 5 * M1, "a minute after the snapshot", "Binance's public order book, as the desk asks it", "15 coins; where 1,000 levels do not reach 1% it stays empty live (Bitcoin, Ether)"),
    CoinFeed("book_far", 5 * M1, "a minute after the snapshot", "", "15 coins; the live book does not reach 5%"),
)
LOOK = 40 * DAY   # what live reads of a coin: more than the longest span


def coin_table(src: Source, symbol: str, T: Optional[np.ndarray] = None, btc: Optional[Tuple[np.ndarray, np.ndarray]] = None, live: bool = False,
               lookback: Optional[int] = None) -> Optional[pa.Table]:
    """The rows of _coin_rows, each stretch of `series` by itself: nothing looks back over a price that did not fit."""
    h = src.coin(symbol)
    if h is None:
        return None
    cut = np.flatnonzero(np.diff(h["series"])) + 1
    parts = [t for a, b in zip(np.r_[0, cut], np.r_[cut, len(h["ts_ms"])]) if (t := _coin_rows(src, symbol, {k: v[a:b] for k, v in h.items()}, T, btc, live, lookback)) is not None]
    return pa.concat_tables(parts).unify_dictionaries() if parts else None


def _coin_rows(src: Source, symbol: str, h: Dict[str, np.ndarray], T: Optional[np.ndarray], btc, live: bool, lookback: Optional[int]) -> Optional[pa.Table]:
    """All hours of a coin, or with T only those decisions (a coin that did not trade in the hour before one has no row).
    btc: BTCUSDT's hours and closes. lookback: read only so much before the first T; the numbers are the same."""
    born = int(h["ts_ms"][0]) if symbol not in src.tails else src.tails[symbol][0]
    if lookback and T is not None:
        keep = h["ts_ms"] >= int(T[0]) - lookback
        h = {k: v[keep] for k, v in h.items()}
        if not len(h["ts_ms"]):
            return None
    ts, at, c = h["ts_ms"], h["ts_ms"] + HOUR, h["close"]
    k, out, state = Clock(ts), {}, {}
    empty = np.full(len(ts), np.nan)
    with np.errstate(all="ignore"):
        back = {tag: pct(c, k.ago(c, n)) for tag, n in (("1h", 1), ("4h", 4), ("12h", 12), ("24h", 24), ("3d", 72), ("7d", 168), ("30d", 720))}
        out |= {f"ret_{t}_pct": v for t, v in back.items()}
        if btc is not None:
            row = newest(btc[0], ts)
            b = np.where(btc[0][np.maximum(row, 0)] == ts, pick(row, btc[1]), np.nan)
            for tag, n in (("24h", 24), ("7d", 168), ("30d", 720)):
                out[f"rel_btc_{tag}_pct"] = back[tag] - pct(b, k.ago(b, n))
        r = np.log(c / k.ago(c, 1))
        vol = {d: np.sqrt(k.total(r * r, d) / d) * 100 for d in (1, 7, 30)}
        for tag, d in (("24h", 1), ("7d", 7), ("30d", 30)):
            hi, lo = k.high(h["high"], d), k.low(h["low"], d)
            out |= {f"ma_dist_{tag}_pct": pct(c, k.mean(c, d)), f"range_pos_{tag}": np.where(hi > lo, (c - lo) / (hi - lo), np.nan), f"vol_{tag}_pct": vol[d]}
            if d == 30:
                out |= {"from_high_30d_pct": pct(c, hi), "from_low_30d_pct": pct(c, lo)}
        out["vol_24h_to_30d"] = vol[1] / vol[30]
        out |= {"bar_range_1h_pct": (h["high"] / h["low"] - 1) * 100, "bar_close_pos_1h": np.where(h["high"] > h["low"], (c - h["low"]) / (h["high"] - h["low"]), np.nan)}
        # dollars of another exchange are not this exchange's: a window over the hand-over is empty
        turn = np.r_[False, h["source"][1:] != h["source"][:-1]].astype(float)
        mixed = {d: k._windows(k.lay(turn, 0.0), d, np.add, 0.0)[k.at] > 0 for d in (1, 7, 30)}
        usd = {d: np.where(mixed[d], np.nan, k.total(h["usd"], d)) for d in (1, 30)}
        out |= {"volume_24h_musd": usd[1] / 1e6, "volume_1h_ratio": h["usd"] / (usd[30] / 720), "volume_24h_ratio": usd[1] / (usd[30] / 30)}
        out["taker_1h"] = np.where(h["usd"] > 0, h["bought_usd"] / h["usd"] - 0.5, np.nan)
        for tag, d in (("24h", 1), ("7d", 7)):
            out[f"taker_{tag}"] = np.where(mixed[d], np.nan, k.total(h["bought_usd"], d) / k.total(h["usd"], d) - 0.5)
        size = {d: k.total(h["usd"], d) / k.total(h["trades"], d) for d in (1, 30)}
        out["trade_size_ratio_24h"] = np.where(mixed[30], np.nan, size[1] / size[30])
        out["age_days"] = np.floor((at - born) / DAY)
        out["perpetual"] = (h["source"] == 0).astype(float)
        whole = (h["minutes"] >= 60) | (h["source"] >= SPARSE)   # the small exchanges have no row for a minute without a trade
        whole &= np.isfinite(c)
        state["candles"] = np.where(whole, FRESH, MISSING).astype(np.int8)
        out = {n: np.where(whole, v, np.nan) if n not in ("age_days", "perpetual") else v for n, v in out.items()}

        def hourly_feed(name: str, seen: str, late: int, fresh: int, cols: Dict[str, np.ndarray], main: str, value: Optional[np.ndarray] = None) -> None:
            """A figure of the hour table: seen = the time of the row that was used, fresh = how old that row may be, main = the column that says it was there."""
            value = h[main] if value is None else value
            there = np.isfinite(value)
            last = np.full(len(at), np.nan) if live and not LIVE_OF[name] else np.where(np.isfinite(h[seen]), h[seen] + late, np.nan)
            state[name] = _state(last, at, fresh - late, {main: value}, BEGAN[name])
            out.update({n: np.where((state[name] == FRESH) & there, v, np.nan) for n, v in cols.items()})

        p = h["premium"] * 1e4
        hourly_feed("premium", "premium_at", M1, 5 * M1, {"premium_bps": p, "premium_24h_bps": k.mean(p, 1), "premium_7d_bps": k.mean(p, 7)}, "premium")
        oi, usd_oi = h["oi"], h["oi_usd"]
        hourly_feed("oi", "metrics_at", METRIC_LATE, METRIC_FRESH, {"oi_musd": usd_oi / 1e6, "oi_4h_pct": pct(oi, k.ago(oi, 4)), "oi_24h_pct": pct(oi, k.ago(oi, 24)), "oi_7d_pct": pct(oi, k.ago(oi, 168)),
                                                             "oi_to_volume_24h": np.where(usd[1] > 0, usd_oi / usd[1], np.nan)}, "oi", oi + usd_oi)
        ln = lambda x: np.log(np.where(x > 0, x, np.nan))   # noqa: E731
        crowd = ln(h["crowd"])
        hourly_feed("crowd", "metrics_at", METRIC_LATE, METRIC_FRESH, {"crowd_long_short_ln": crowd, "crowd_24h_chg": crowd - k.ago(crowd, 24), "crowd_7d_avg_ln": k.mean(crowd, 7)}, "crowd")
        a, b = ln(h["top_accounts"]), ln(h["top_positions"])
        hourly_feed("top", "top_at", TOP_LATE, TOP_LATE + 15 * M1, {"top_accounts_ln": a, "top_positions_ln": b, "top_positions_24h_chg": b - k.ago(b, 24)}, "top_positions", a + b)
        hourly_feed("book", "book_at", M1, BOOK_FRESH, {"book_imb_02": h["book_imb_02"], "book_imb_1": h["book_imb_1"]}, "book_imb_1",
                    np.where(np.isfinite(h["book_imb_1"]), h["book_imb_1"], h["book_imb_02"]))
        hourly_feed("book_far", "book_at", M1, BOOK_FRESH, {"book_imb_5": h["book_imb_5"]}, "book_imb_5")

    def day_feed(name: str, make: Callable, delay: int, longest: int) -> None:
        def once(at: np.ndarray) -> tuple:
            got = make(src, symbol)
            if got is None:
                return {}, _state(np.full(len(at), np.nan), at, 0, {}, BEGAN.get(name, 0)), {}
            known = got[1] + delay
            row = newest(known, at)
            cols = {n: pick(row, v) for n, v in got[2].items()}
            return cols, _state(pick(row, known.astype(float)), at, longest, {n: cols[n] for n in NAMES[name][:1]}, BEGAN.get(name, 0)), {}

        cols, state[name], _ = as_known(src, at, delay, once)
        out.update({n: np.where(state[name] == FRESH, cols[n], np.nan) if cols else empty for n in NAMES[name]})

    day_feed("funding", _funding, M1, 9 * HOUR)
    day_feed("liq", _liq, 2 * HOUR, 2 * DAY)
    day_feed("bybit", _bybit, 12 * HOUR, 4 * DAY)
    day_feed("cap", _cap, 0, 4 * DAY)
    cols = {"symbol": pa.array([symbol] * len(ts)).dictionary_encode(), "decision_ms": pa.array(at, pa.int64())}
    for feed in COIN_FEEDS:
        for name in NAMES[feed.name]:
            cols[name] = pa.array(np.asarray(out.get(name, empty), np.float32))
        cols[f"{feed.name}__state"] = pa.array(state[feed.name])
    # the archive goes on with flat candles after a coin has left (43 coins, 288,025 hours): without one trade in 24 hours it is not a market
    # a spot price after 2019 is only here for coins that got a perpetual later: whoever decides on it knows the future
    t = pa.table(cols).filter(pa.array((k.known(np.where(h["usd"] > 0, 1.0, np.nan), 1) > 0) & ((h["source"] == 0) | (at <= SPOT_ENDS))))
    return t if T is None else t.filter(pc.is_in(t["decision_ms"], value_set=pa.array(T, pa.int64())))


LIVE_OF = {f.name: f.live for f in COIN_FEEDS}


def _funding(src, symbol):
    got = src.rows("funding", f"binance-um_{symbol}", ["rate", "interval_hours"], "event")
    if not got:
        return None
    ts, known, c = got
    every = np.where(c["interval_hours"] > 0, c["interval_hours"], 8.0)
    each, run, hours = c["rate"] * 8 / every * 1e4, np.cumsum(c["rate"] * 1e4), np.cumsum(every)
    row = newest(ts, ts - 7 * DAY + M1)
    span = hours - pick(row, hours)
    week = np.where((row >= 0) & (span >= 150) & (span <= 186), (run - pick(row, run)) / span * 8, np.nan)
    return ts, known, {"funding_8h_bps": each, "funding_7d_bps": week}


def _liq(src, symbol):
    got = src.rows("open_interest", f"coinalyze_{symbol}", ["liq_long_usd", "liq_short_usd", "oi_usd"], "1d")
    if not got:
        return None
    ts, known, c = got
    told = np.flatnonzero((c["liq_long_usd"] > 0) | (c["liq_short_usd"] > 0))   # zeros before the first forced close it ever told: it did not count them yet
    if not len(told):
        return None
    ts, known, c = ts[told[0]:], known[told[0]:], {k: v[told[0]:] for k, v in c.items()}
    a, b = c["liq_long_usd"], c["liq_short_usd"]
    with np.errstate(all="ignore"):
        wa, wb = last_rows(a, 7, np.sum), last_rows(b, 7, np.sum)
        return ts, known, {"liq_long_1d_musd": a / 1e6, "liq_short_1d_musd": b / 1e6, "liq_1d_to_oi_pct": np.where(c["oi_usd"] > 0, (a + b) / c["oi_usd"] * 100, np.nan),
                           "liq_long_share_7d": np.where(wa + wb > 0, wa / (wa + wb), np.nan)}


def _bybit(src, symbol):
    got = src.rows("open_interest", f"bybit_{symbol}", ["buy_ratio"], "1d")
    if not got:
        return None
    v = got[2]["buy_ratio"] - 0.5
    return got[0], got[1], {"bybit_long": v, "bybit_long_7d_chg": v - before(got[0], v, 7 * DAY, DAY)}


# Coin Metrics' letters that are not, or not surely, this contract's coin: its value divided by our price is no steady number of coins
NOT_THE_SAME = frozenset(json.loads(Path(__file__).with_name("not_the_same_coin.json").read_text(encoding="utf-8")))


def _cap(src, symbol):
    if symbol in NOT_THE_SAME:
        return None
    got = src.rows("market_cap", f"coinmetrics_{base_of(symbol)[0].lower()}", ["market_cap_usd", "market_cap_estimate_usd"], need=False)
    if not got:
        return None
    ts, known, c = got
    v = np.where(c["market_cap_usd"] > 0, c["market_cap_usd"], np.where(c["market_cap_estimate_usd"] > 0, c["market_cap_estimate_usd"], np.nan))
    ok = np.isfinite(v)
    return (ts[ok], known[ok], {"cap_musd": v[ok] / 1e6}) if ok.any() else None


# ---- history, live and bars -----------------------------------------------------------------------------------------

NAMES: Dict[str, List[str]] = json.loads(Path(__file__).with_name("feature_names.json").read_text(encoding="utf-8"))
CODE = ("features.py", "feature_hours.py", "kinds.json", "feature_names.json", "not_the_same_coin.json")


def manifest(folder: Path = FOLDER) -> dict:
    return json.loads((folder / "feature_manifest.json").read_text(encoding="utf-8"))


def symbols(folder: Path = FOLDER, spot: bool = False) -> List[str]:
    """The coins of the stored tables that have a perpetual; spot: also those that only had a price on a spot exchange before 2020."""
    return sorted(p.stem for p in (folder / "coins").glob("*.parquet") if kind_of(p.stem) == "COIN" and (spot or (pq.read_schema(p).metadata or {}).get(b"perpetual") == b"1"))   # a table that an older build made of a share token stays unread


def history(coins: Optional[Sequence[str]], start_ms: int, end_ms: int, *, lock: Optional[Path] = None, columns: Optional[Sequence[str]] = None,
            market: bool = True, folder: Path = FOLDER) -> Tuple[pa.Table, pa.Table]:
    """start_ms <= decision_ms < end_ms. coins None: every coin. columns: only these (and the keys), from either table. market False: of the table all coins share only its hours."""
    exam_lock.allow(end_ms, lock, start_ms)
    when = (pc.field("decision_ms") >= start_ms) & (pc.field("decision_ms") < end_ms)
    folders = [f for f, asked in ((folder, start_ms < BORDER), (folder / EXAM, end_ms > BORDER)) if asked]
    for f in folders:
        if not (f / "market.parquet").exists():
            raise FileNotFoundError(f"{f}: not made yet; build({'lock' if f.name == EXAM else ''}) comes first")

    def read(path: Path, keys: List[str], columns=columns) -> pa.Table:
        have = pq.read_schema(path).names
        return pq.read_table(path, columns=None if columns is None else keys + [c for c in columns if c in have and c not in keys], filters=when, partitioning=None).replace_schema_metadata(None)

    paths = [p for s in (sorted({s for f in folders for s in symbols(f, spot=True)}) if coins is None else sorted(set(coins))) for f in folders if (p := f / "coins" / f"{s}.parquet").exists()]
    wrong = {}

    def one(path: Path) -> Optional[pa.Table]:
        try:
            return read(path, ["symbol", "decision_ms"])
        except (OSError, pa.ArrowException) as e:   # one file that can not be read is named, the others go on (rule 13)
            wrong[path.stem] = f"{type(e).__name__}: {str(e)[:200]}"

    with ThreadPoolExecutor(4) as pool:
        parts = [t for t in pool.map(one, paths) if t is not None]
    shared = pa.concat_tables([read(f / "market.parquet", ["decision_ms"], columns if market else ()) for f in folders])
    if not parts:
        raise FileNotFoundError(f"none of these coins has a feature table in {folder}")
    return shared, named(pa.concat_tables(parts).unify_dictionaries(), wrong)


def named(t: pa.Table, wrong: Dict[str, str]) -> pa.Table:
    """The coins that were left out and why stand in the table itself: json.loads(table.schema.metadata[b"wrong"])."""
    return t.replace_schema_metadata({"wrong": json.dumps(wrong)})


def _btc(src: Source) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    b = src.coin("BTCUSDT")
    return (b["ts_ms"], b["close"]) if b else None


def live(coins: Sequence[str], decision_ms: int, *, source: Optional[Source] = None) -> Tuple[pa.Table, pa.Table]:
    """The two tables for one hour, from what feature_live.refresh() and fetch_coins() brought in. A row that was only known
    later is not used, also when a past hour is asked. A coin without a candle of that hour gets no row."""
    if decision_ms % HOUR:
        raise ValueError("a decision is a whole hour")
    src, T = source or Source(upto=decision_ms), np.array([decision_ms])
    market, _ = market_table(src, T, live=source is None)
    btc = _btc(src)
    parts, wrong = _each_coin(coins, lambda s: coin_table(src, s, T, btc, live=source is None, lookback=LOOK))
    parts = [t for t in parts if len(t)]
    return market, named(pa.concat_tables(parts).unify_dictionaries() if parts else coin_table_empty(), wrong)


def _each_coin(coins: Sequence[str], work: Callable) -> Tuple[list, Dict[str, str]]:
    """What work(coin) gives, in the order of the names; a coin that fails is named and left out (rule 13)."""
    wrong = {}

    def safe(symbol: str):
        try:
            return work(symbol)
        except Exception as e:  # noqa: BLE001  this coin only
            wrong[symbol] = f"{type(e).__name__}: {str(e)[:200]}"

    # one after the other: measured on 140 coins, 20 s with one thread, 32 with two, 60 with four (small numpy steps wait for each other)
    return [g for s in sorted(set(coins)) if (g := safe(s)) is not None], wrong


def _raw(h: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The rule engine's columns of a coin's hours; a candle without all its minutes is unknown."""
    whole = h["minutes"] >= 60
    out = {c: np.where(whole, h[name], np.nan) for c, name in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("V", "volume"), ("Q", "usd"), ("BOUGHT", "bought"))}
    with np.errstate(all="ignore"):
        return {**out, "PREM": h["premium"] * 100, "OI": h["oi"], "CROWD": np.log(h["crowd"]), "TOP": np.log(h["top_accounts"])}


def _coin_bars(src: Source, symbol: str, t0: int, T: np.ndarray, btc, live: bool) -> Optional[tuple]:
    """(symbol, first minute, columns of raw bars, columns of features) of one coin, on the hours T."""
    from engine.backtest import bars as rules   # one function for history and here: when a payment counts
    n = len(T)
    h = src.coin(symbol)
    path = src.hours / f"{symbol}.parquet"
    if h is None or not (h["source"] == 0).any():
        return None
    about = json.loads((pq.read_schema(path).metadata or {}).get(b"about", b"{}")) if path.exists() else {}
    out = {c: np.full(n, np.nan) for c in ("O", "H", "L", "C", "V", "Q", "BOUGHT", "PREM", "OI", "CROWD", "TOP")}
    at = (h["ts_ms"] - t0) // HOUR
    use = (at >= 0) & (at < n) & (h["source"] == 0)
    for c, v in _raw(h).items():
        out[c][at[use]] = v[use]
    # each payment with its own known_ms, one that came late does not hold up the next; without any: PAID, COVERED and DELAY are zeros
    f = src.table("funding", f"binance-um_{symbol}", "event")
    paid, told, rate, covers = ((f[c].to_numpy(zero_copy_only=False) for c in ("ts_ms", "known_ms", "rate", "interval_hours")) if f is not None else
                                (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0), np.zeros(0)))
    out |= rules.payments((paid // M1 * M1 - t0 + rules.T0, rate, covers.astype(float), told - t0 + rules.T0), n)
    out["LIQL"], out["LIQS"] = np.full(n // 24, np.nan), np.full(n // 24, np.nan)
    day = src.rows("open_interest", f"coinalyze_{symbol}", ["liq_long_usd", "liq_short_usd"], "1d", need=False)
    if day:   # as rules.forced: on the first day bar that closes when the figure is known
        k = -(-(np.maximum(day[1], day[0] + DAY + 2 * HOUR) - t0) // DAY) - 1
        for at_k, a, b in zip(k, day[2]["liq_long_usd"], day[2]["liq_short_usd"]):
            if 0 <= at_k < n // 24:
                out["LIQL"][at_k], out["LIQS"][at_k] = a, b
    t = coin_table(src, symbol, T, btc, live=live, lookback=LOOK)
    mine, k = {}, (t["decision_ms"].to_numpy() - t0) // HOUR - 1
    for c in t.column_names[2:]:
        mine[c] = np.full(n, float(MISSING) if c.endswith("__state") else np.nan)
        mine[c][k] = t[c].to_numpy()
    return symbol, about.get("first_minute_ms") or int(h["ts_ms"][h["source"] == 0][0]), out, mine


def bars(coins: Sequence[str], decision_ms: int, hours: int = 9600, *, source: Optional[Source] = None) -> Tuple[dict, Dict[str, np.ndarray]]:
    """What a rule looks back on. bars: `symbols`, `t0`, `hours`, `first`, `last`, `wrong` ({coin: why it is not there}) and float64 columns [coin, hour] (LIQL, LIQS [coin, day]) as
    engine/backtest/bars.py makes them for history: hour k is the bar that closes at t0 + (k + 1) hours, NaN is unknown. market: every feature
    of those hours by its name, [hour] or [coin, hour]. t0 is a UTC midnight, so there are at least `hours` hours."""
    if decision_ms % HOUR:
        raise ValueError("a decision is a whole hour")
    src, real = source or Source(upto=decision_ms), source is None
    t0 = (decision_ms - hours * HOUR) // DAY * DAY
    T = np.arange(t0 + HOUR, decision_ms + HOUR, HOUR)
    btc, wide = _btc(src), market_table(src, T, live=real)[0]
    market = {c: wide[c].to_numpy().astype(float) for c in wide.column_names if c != "decision_ms"}

    got, wrong = _each_coin(coins, lambda symbol: _coin_bars(src, symbol, t0, T, btc, real))
    out, more = _stack(got, wrong, t0, len(T))
    return out, {**market, **more}


def _stack(got: list, wrong: Dict[str, str], t0: int, n: int) -> Tuple[dict, Dict[str, np.ndarray]]:
    out = {"symbols": [g[0] for g in got], "wrong": wrong, "t0": t0, "hours": int(n), "first": np.array([g[1] for g in got], np.int64), "last": np.full(len(got), np.iinfo(np.int64).max)}
    if not got:
        return out, {}
    return out | {c: np.array([g[2][c] for g in got]) for c in got[0][2]}, {c: np.array([g[3][c] for g in got]) for c in got[0][3]}


OF_THE_HOUR = ("btc", "eth", "eth_btc", "coinbase")   # the market feeds that are made from the candle of the hour itself


class Ahead:
    """The hour that is coming, made in two steps, so that after the hour only its own candle is left to read and to work out.

        ahead = Ahead(symbols, h, hours)      before the hour, when fetch_top, refresh and fetch_figures are done: every hour up to h - 1 h, and all
                                              market feeds of h itself but the four of Bitcoin and Ether
        market, coins, bars, hours = ahead.finish()     after fetch_coins(symbols, h, src=ahead.src): the same as live() and bars() give"""

    def __init__(self, coins: Sequence[str], decision_ms: int, hours: int = 9600, *, source: Optional[Source] = None, live: bool = True):
        self.at, self.real, self.names = decision_ms, live, sorted(set(coins))
        self.src = source or Source(upto=decision_ms)
        for symbol in self.names:
            self.src.keep_tail(symbol, decision_ms - LOOK - 2 * DAY)
        whole = Source(self.src.root, self.src.live, self.src.hours, decision_ms)
        whole._kept = self.src._kept   # the store's series are read once; whole looks at all hours of a coin, src only at the newest
        self.t0 = (decision_ms - hours * HOUR) // DAY * DAY
        self.T = np.arange(self.t0 + HOUR, decision_ms + HOUR, HOUR)
        btc = _btc(whole)
        self.wide = market_table(whole, self.T, live=live)[0]
        self.got, self.wrong = _each_coin(self.names, lambda s: _coin_bars(whole, s, self.t0, self.T, btc, live))
        self.days = whole
        self.had = {s: self._before(self.src.coin(s)) for s in self.names}

    def _before(self, h: Optional[dict]) -> int:
        """How many hours of a coin are there, the one that ends now not counted."""
        return 0 if h is None else int((h["ts_ms"] < self.at - HOUR).sum())

    def finish(self) -> Tuple[pa.Table, pa.Table, dict, Dict[str, np.ndarray]]:
        T, k = self.T[-1:], len(self.T) - 1
        last = {c: self.wide[c].to_numpy()[-1:] for c in self.wide.column_names}
        for feed in FEEDS:
            if feed.name in OF_THE_HOUR:
                got, state, _ = _feed(feed, self.days, T, self.real)
                last.update({n: np.asarray(got.get(n, np.full(1, np.nan)), np.float32) for n in NAMES[feed.name]}, **{f"{feed.name}__state": state})
        market = pa.table({c: pa.array(v) for c, v in last.items()})
        hours = {c: np.r_[self.wide[c].to_numpy()[:-1], last[c]].astype(float) for c in self.wide.column_names if c != "decision_ms"}
        btc = _btc(self.days)

        def one(symbol: str) -> tuple:
            return symbol, self.src.coin(symbol), coin_table(self.src, symbol, T, btc, live=self.real, lookback=LOOK)

        fresh, wrong = _each_coin([g[0] for g in self.got], one)
        wrong = {**self.wrong, **wrong}
        rows, done = {g[0]: g[1:] for g in fresh}, [g for g in self.got if g[0] not in wrong]
        for symbol, _, raw, mine in done:
            h, t = rows[symbol]
            if h["ts_ms"][-1] == self.at - HOUR and h["source"][-1] == 0:
                for c, v in _raw({n: v[-1:] for n, v in h.items()}).items():
                    raw[c][k] = v[0]
            if len(t):
                for c in t.column_names[2:]:
                    mine[c][k] = t[c][0].as_py()
        # made whole now: a coin of which nothing was there before the hour (new at the exchange, or its first answer failed), or an older hour came in since
        again = {s for s in self.names if s not in {g[0] for g in self.got}} | {s for s, (h, _) in rows.items() if self._before(h) != self.had[s]}
        done = [g for g in done if g[0] not in again]
        late, more = _each_coin(again, lambda s: (_coin_bars(self.days, s, self.t0, self.T, btc, self.real), one(s)))
        for bars, row in late:
            if bars is not None and row[2] is not None:
                done.append(bars)
                rows[row[0]] = row[1:]
                wrong.pop(row[0], None)
        wrong.update(more)
        done.sort(key=lambda g: g[0])
        tables = [rows[s][1] for s in sorted(rows) if len(rows[s][1])]
        coins = named(pa.concat_tables(tables).unify_dictionaries() if tables else coin_table_empty(), wrong)
        bars, more = _stack(done, wrong, self.t0, len(self.T))
        return market, coins, bars, {**hours, **more}


def coin_table_empty() -> pa.Table:
    cols = {"symbol": pa.array([], pa.string()).dictionary_encode(), "decision_ms": pa.array([], pa.int64())}
    for feed in COIN_FEEDS:
        cols |= {n: pa.array([], pa.float32()) for n in NAMES[feed.name]} | {f"{feed.name}__state": pa.array([], pa.int8())}
    return pa.table(cols)


def _save(t: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(t, tmp, compression="zstd", row_group_size=131_072)
    durable_replace(tmp, path)


def unit(name: str) -> str:
    for end, said in (("_pct", "percent"), ("_bps", "basis points"), ("_musd", "million US$"), ("_usd", "US$"), ("_chg", "difference in its own unit"), ("_ln", "natural logarithm"), ("_ratio", "ratio"),
                      ("_k", "thousand"), ("_days", "days"), ("_d", "days")):
        if name.endswith(end):
            return said
    return "hours" if name.startswith("hours_") else "level or share"


def _code() -> str:
    return hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in CODE)).hexdigest()


def _mark(src: Source, symbol: str, begin: int, end: int, btc: str) -> str:
    """What a coin's table is made from: the code, its hours, Bitcoin's hours and its own small files."""
    path = src.hours / f"{symbol}.parquet"
    small = [src.root / "funding" / "event" / f"binance-um_{symbol}", *(src.root / "open_interest" / "1d" / f"{s}_{symbol}" for s in ("coinalyze", "bybit"))]
    files = [p for d in small for p in sorted(d.glob("*.parquet"))] + [src.root / "market_cap" / f"coinmetrics_{base_of(symbol)[0].lower()}.parquet"]
    said = [_code(), hours_mark(path), btc, begin, end, *((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files if p.exists())]
    return hashlib.sha256(repr(said).encode()).hexdigest()


def hours_mark(path: Path) -> str:
    return ((pq.read_schema(path).metadata or {}).get(b"mark", b"") if path.exists() else b"").decode()


def build(lock: Optional[Path] = None, *, check: Optional[Callable[[], None]] = None, progress: Optional[Callable[[int, int], None]] = None, coins: Optional[Sequence[str]] = None,
          folder: Path = FOLDER, src: Optional[Source] = None, threads: int = 4) -> dict:
    """Make what the stored tables still miss: the hours before the border; with LOCK.json the hours from the border on, in a folder of their own.
    Without the lock nothing that begins or is known after the last decision before the border is read, and nothing of it is in the manifest.
    check() is called between coins and may raise (Pause, Stop): finished coins stay. One coin that fails is named in the manifest and skipped."""
    if lock is not None:
        exam_lock.allow(exam_lock.read(lock)["window"][1], lock)
    src, check, progress = src or Source(hours=HOURS), check or (lambda: None), progress or (lambda done, total: None)
    begin, end, hours = START, BORDER - HOUR, src.hours
    if lock is not None:
        folder, begin, end, hours = folder / EXAM, BORDER, exam_lock.read(lock)["window"][1] - HOUR, src.hours.with_name(src.hours.name + "-exam")
    src = Source(src.root, src.root / "_no_live_rows", hours, end, True)   # a stored table is made from the archive alone
    names = sorted(set(coins or all_symbols(src.root)))
    wrong = {} if coins else {s: "left out: Binance's list does not say what kind it is" for p in (src.root / "candles" / "1m").glob("binance-um_*USDT") if kind_of(s := p.name[11:], src.root) == "unknown"}
    until = end if lock is None else end + HOUR + SETTLE   # a window ends before its last moment
    feature_hours.make("BTCUSDT", src.root, src.hours, until)
    btc = _btc(src)
    if btc is None:
        raise FileNotFoundError("no candles of BTCUSDT: every table needs them")
    end = min(end, int(btc[0][-1]) + HOUR)
    mark = hours_mark(src.hours / "BTCUSDT.parquet")

    def one(symbol: str) -> Dict[str, str]:
        """Makes the table of one coin; gives the files of it that could not be read and are left out."""
        feature_hours.make(symbol, src.root, src.hours, until)
        path, said = folder / "coins" / f"{symbol}.parquet", _mark(src, symbol, begin, end, mark)
        if path.exists() and hours_mark(path) == said:
            return json.loads(pq.read_schema(path).metadata[b"left_out"])
        when = pq.read_table(src.hours / f"{symbol}.parquet", columns=["ts_ms"], partitioning=None)["ts_ms"] if (src.hours / f"{symbol}.parquet").exists() else []
        if not len(when) or when[0].as_py() + HOUR > end or when[-1].as_py() + HOUR < begin:   # not a coin of this period
            path.unlink(missing_ok=True)
            return {}
        mine = Source(src.root, src.live, src.hours, end, True)
        t = coin_table(mine, symbol, btc=btc)
        if t is not None:
            t = t.filter((pc.field("decision_ms") >= begin) & (pc.field("decision_ms") <= end))
        if t is None or not len(t):
            path.unlink(missing_ok=True)
            return {}
        year = years_of(t["decision_ms"].to_numpy())
        share = {f.name: {int(y): [int((year == y).sum()), int((t[f"{f.name}__state"].to_numpy()[year == y] == FRESH).sum())] for y in np.unique(year)} for f in COIN_FEEDS}
        at, first = t["decision_ms"].to_numpy(), {}
        for f in COIN_FEEDS:
            fresh = t[f"{f.name}__state"].to_numpy() == FRESH
            if fresh.any():
                first[f.name] = int(at[np.argmax(fresh)])
        hours_of = json.loads(pq.read_schema(src.hours / f"{symbol}.parquet").metadata[b"about"])
        left_out = {**hours_of.get("left_out", {}), **mine.wrong}
        about = {"left_out": json.dumps(left_out), "mark": said, "rows": str(len(t)), "share": json.dumps(share), "first": json.dumps(first), "perpetual": str(int(bool((t["perpetual"].to_numpy() == 1).any()))),
                 "content": feature_hours.content(t) + feature_hours.hours_content(src.hours / f"{symbol}.parquet")}
        _save(t.replace_schema_metadata(about), path)
        return left_out

    with ThreadPoolExecutor(threads) as pool:
        jobs = {pool.submit(one, s): s for s in names}
        try:
            for done, job in enumerate(as_completed(jobs), 1):
                if job.exception():
                    wrong[jobs[job]] = f"{type(job.exception()).__name__}: {str(job.exception())[:200]}"
                    for old in (folder / "coins" / f"{jobs[job]}.parquet", src.hours / f"{jobs[job]}.parquet"):   # what an earlier build made of it goes too
                        old.unlink(missing_ok=True)
                elif job.result():   # the coin stays, without these files
                    wrong[jobs[job]] = job.result()
                progress(done, len(names))
                check()
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    T = np.arange(begin, end + HOUR, HOUR)
    market, about = market_table(src, T)
    _save(market, folder / "market.parquet")
    book = _manifest(market, about, folder, end)
    book |= dict(wrong={**dict(sorted(wrong.items())), **({"market": src.wrong} if src.wrong else {})})   # no time of day and no seconds in here: the same data must give the same book, also after a pause
    tmp = folder / "feature_manifest.part"
    tmp.write_text(json.dumps(book, indent=1), encoding="utf-8")
    durable_replace(tmp, folder / "feature_manifest.json")
    return book


def years_of(T: np.ndarray) -> np.ndarray:
    return T.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970


def filled(state: np.ndarray, T: np.ndarray) -> Dict[int, float]:
    year = years_of(T)
    return {int(y): round(float((state[year == y] == FRESH).mean()), 4) for y in np.unique(year)}


def _manifest(market: pa.Table, about: dict, folder: Path, end: int) -> dict:
    T, day = market["decision_ms"].to_numpy(), lambda ms: str(np.datetime64(int(ms), "ms"))[:16] if ms is not None else None
    feeds, features, share, rows, held, begun = {}, {}, [], 0, [feature_hours.content(market)], {}
    for path in sorted((folder / "coins").glob("*.parquet")):
        said = pq.read_schema(path).metadata
        share.append(json.loads(said[b"share"]))
        rows += int(said[b"rows"])
        for name, ms in json.loads(said[b"first"]).items():
            begun[name] = min(begun.get(name, ms), ms)
        held.append(f"{path.stem} {said[b'content'].decode()}")
    for f in FEEDS:
        state = market[f"{f.name}__state"].to_numpy()
        ok = np.flatnonzero(state == FRESH)
        lost = np.flatnonzero(np.diff(np.r_[0, ((state >= MISSING) & (T >= T[ok[0]])).astype(int), 0])).reshape(-1, 2) if len(ok) else []
        longest = sorted(((int(b - a), day(T[a])) for a, b in lost), reverse=True)[:5]
        feeds[f.name] = dict(table="market", publication=f.rule, used_after_minutes=f.delay // M1, longest_age_hours=f.longest / HOUR, live_source=f.live or None, revised=f.revised, note=f.note,
                             verified_start=day(about[f.name].get("verified_start_ms")), first_used=day(T[ok[0]]) if len(ok) else None, filled_share_by_year=filled(state, T),
                             gaps=[dict(hours=n, start=s) for n, s in longest])
    for f in COIN_FEEDS:
        by_year: Dict[str, List[int]] = {}
        for got in share:
            for y, (n, k) in got[f.name].items():
                a = by_year.setdefault(y, [0, 0])
                a[0], a[1] = a[0] + n, a[1] + k
        feeds[f.name] = dict(table="coins", publication=f.rule, longest_age_hours=f.longest / HOUR, live_source=f.live or None, revised=f.revised, note=f.note,
                             coins=sum(any(k for _, k in got[f.name].values()) for got in share),
                             first_used=day(begun.get(f.name)), filled_share_by_year={y: round(k / n, 4) for y, (n, k) in sorted(by_year.items())})
    for name, mine in NAMES.items():
        features.update({n: dict(feed=name, unit=unit(n)) for n in mine})
    return dict(version=VERSION, code_sha256=_code(), content=hashlib.sha256("\n".join(held).encode()).hexdigest(), state_columns={f"{n}__state": n for n in NAMES}, first_decision=day(T[0]), last_decision=day(end), coins=len(share), coin_rows=rows,
                states={"0": "fresh", "1": "did not exist yet", "2": "missing", "3": "stale"}, feeds=feeds, features=features)
