"""the thin Python side of the one Rust engine (lib.rs): the sweep over all rows of the catalogue, the trades of approved lines, single
moments, and Demo's live twin. Every signal, trade and cost is worked out in the library; nothing here decides anything.

A row is one configuration: strategy, setting and exit. A scope is a market (all, or one of lessons.MARKETS) with all coins or the 30 busiest
of the month before. One position per coin, row and scope; a position that ends at a moment makes room for a signal of that same moment.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import itertools
import json
import math
import re
import tempfile
import time
from collections import deque
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from engine.backtest import bars as eb
from engine.core import exam_lock
from engine.core.state import durable_replace
from engine.learning import lessons, outcomes
from engine.learning.manifest import digest
from engine.market import market_store as store
from tools.paths import BOT

bt, fs, tm = outcomes.bt, outcomes.fs, outcomes.tm
HERE = BOT / "engine" / "backtest"
DLL_SHA256 = "85dc4e9c26f75e20e1e474b9e7a863871a21dfe44264513c752e334a8e681f28"
SOURCES = ("lib.rs", "blocks.rs", "book.rs", "deep_search.rs", "../learning/replay_prefilter.rs")
OWN_EXITS = ("atr_1u", "atr_15m")
MARKETS = ("all markets", *lessons.MARKETS)
COINS = ("all coins", "30 busiest")
SCOPES = tuple((market, coins) for coins in COINS for market in MARKETS)      # the bits of the engine
FIELDS = ("trades", "won", "gross", "fees", "spread", "slippage", "funding", "known", "flat")
WHY = {-6: fs.NO_VOLUME, -5: "the files of the coin cannot be read", -4: "no short on spot", -3: "nothing traded in the hour before", -2: "no price in that minute", -1: "stop unknown or wider than 6%", 0: "no data to its end", 1: "stop gap", 2: "stop", 3: "trailing stop", 4: "target", 5: "time", 6: "own exit", 7: "trail", 8: "delisted"}
UNKNOWN = "situation unknown"
COUNTED = ("no data to its end", "stop unknown or wider than 6%", "no price in that minute", "nothing traded in the hour before", "closed by a delisting", "left up to an hour later, its minute was missing", fs.NO_VOLUME)
STOPS = "Binance's traded price stands in for the OKX mark price that sets off the desk's own stops: a wick can stop a trade here that the desk would keep"
_P, _D, _I, _N, _S = ctypes.c_void_p, ctypes.c_double, ctypes.c_int64, ctypes.c_size_t, ctypes.c_char_p


class Missing(RuntimeError):
    """The engine is not here or not the pinned one: no backtest, never a guess."""


class PrefixChanged(ValueError):
    """The saved part of the sweep cannot be used with these inputs."""


class Setting(ctypes.Structure):
    _fields_ = [("kind", _I), ("ending", _I), ("p", _D * 8)]


class Job(ctypes.Structure):
    _fields_ = [("bars", bt._Bars), ("vol", _P), ("bought", _P), ("four", bt._Bars), ("day", bt._Bars), ("btc", bt._Bars),
                ("funding_ts", _P), ("funding_bps", _P), ("funding_hours", _P), ("funding_len", _N), ("rules", _P), ("exits", _N),
                ("settings", _P), ("count", _N), ("lo", _I), ("hi", _I), ("first_week", _I), ("weeks", _N), ("cost", _D), ("flat", _D),
                ("cutoff", _D), ("half", _D), ("half_default", _D), ("steps", _P), ("step_count", _N), ("k", _D), ("size", _D), ("taker", _D),
                ("real_in", _D * 2), ("real_out", _D * 2), ("delisted", _I), ("pow", _P), ("log", _P), ("net", _P), ("trades", _P),
                ("known", _P), ("rows", _P), ("room", _N), ("sweep", _P), ("funding_known", _P), ("dollars", _P), ("minute_known", _P), ("candle_holes", _P), ("holes_len", _N), ("assumed", _I)]


class Sweep(ctypes.Structure):
    _fields_ = [("delta", _P), ("buckets", _N), ("day_words", _N), ("parts", _N), ("coin_words", _N), ("t0", _I),
                ("bucket_of", _P), ("part_of", _P), ("market", _P), ("busy", _P), ("lo", _I), ("hi", _I), ("coin", _I), ("first_row", _I),
                ("until", _P), ("emit", _P), ("out", _P)]


OUT = np.dtype([(n, "i8") for n in ("row", "coin", "decision_ms", "side", "entry_ms", "exit_ms", "known_ms", "why", "mask", "may", "flat", "late")]
               + [(n, "f8") for n in ("gross", "fees", "spread", "slippage", "funding", "net", "stop_bps", "mfe", "mae", "expected", "day_usd")])
ENTRY = np.dtype([(n, "i8") for n in ("row", "ms", "side", "size")] + [(n, "f8") for n in ("stop", "target", "trail")] + [("leave_ms", "i8"), ("until_ms", "i8")])
MOMENT = np.dtype([("ms", "i8"), ("side", "i8"), ("stop", "f8"), ("hold_ms", "i8")])


class Fold(ctypes.Structure):
    _fields_ = [("fires", _P), ("order", _P), ("n", _N), ("lo", _I), ("hi", _I), ("own", _I)]


class Measured(ctypes.Structure):
    _fields_ = [(name, _I) for name in ("trades", "days", "coins", "taken")] + [("replay_mean", _D), ("without_best_coin", _D)]


def library(path=HERE / "engine_backtest.dll"):
    """The pinned library, made from the sources beside it, or Missing."""
    if library.lib is None:
        try:
            if hashlib.sha256(path.read_bytes()).hexdigest() != DLL_SHA256:
                raise Missing(f"{path.name} is not the pinned one: no backtest")
            lib = ctypes.CDLL(str(path), winmode=0x800)
            for name, result, *takes in (
                    ("engine_source_v1", _S), ("deep_search_v1", _I, _P), ("engine_entries_v1", _I, _P, _N, _P),
                    ("engine_moments_v1", _I, _P, _P, _P, _N, _P, _N), ("engine_rows_new_v1", _P), ("engine_rows_v1", _N, _P, _P), ("engine_rows_free_v1", None, _P),
                    ("engine_delta_new_v1", _P), ("engine_late_v1", _N, _P, _P), ("engine_book_v1", None, _P, _P, _P, _P, _P),
                    ("world_new_v1", _P, _I, _N, _N, _N, _N, _N), ("world_free_v1", None, _P), ("world_column_v1", ctypes.c_bool, _P, _S, _I, _N, _N, _P),
                    ("world_coins_v1", None, _P, _P, _P, _P, _N), ("world_value_v1", _I, _P, _S, _S, _I, _P, _P, _N),
                    ("world_rule_v1", _I, _P, _P, _I, _I, _P, _P, _I, _I, _P, _N), ("world_ready_v1", _I, _P, _P, _N), ("world_entries_v1", _I, _P, _N, _P), ("world_clear_v1", None, _P), ("full_book_v1", None, _P, _P, _P, _P, _P, _P, _N, _N, _N),
                    ("served_v1", None, _P, _N, _P), ("stood_v1", None, _P, _N, _I, _I, _D), ("measure_v1", _I, _P, _N, _I, _I, _D, _N, _N, _P),
                    ("luck_v1", _I, _P, _P, _N, _P, _N, _N, _P, _N, _D, _D, _D, _N)):
                call = getattr(lib, name)
                call.restype, call.argtypes = result, takes
        except (OSError, AttributeError) as error:
            raise Missing(f"{path.name} cannot be used, so there is no backtest: {error}") from error
        source = b"".join((HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in SOURCES)
        if lib.engine_source_v1().replace(b"\r\n", b"\n") != source:
            raise Missing(f"{path.name} was built from other sources: no backtest")
        crt = ctypes.CDLL("ucrtbase")   # the maths Python itself uses
        lib.maths = [ctypes.cast(getattr(crt, name), _P) for name in ("pow", "log")]
        library.lib = lib
    return library.lib


library.lib = None


def at(array):
    return None if array is None else array.ctypes.data


def job(symbol, ts, cols, gone, funding, cal, *, sweep=None, rules=None, exits=0, asked=None, span=(0, 0), older=(None, None, None), weeks=(0, 0, None, None, None),
        cutoff=tm.TRAIN_MIN_SCORE, rows=None, dollars=None, minute_known=None, candle_holes=()):
    """(Job, what must stay alive during the call): one coin's minutes [o, h, l, c, volume, bought] with the desk's costs on them.
    older: its 4h and day candles and BTC's 4h ones, each (ts, [o, h, l, c])."""
    lib, times = library(), np.asarray(funding[0], dtype=np.int64)
    fund = [np.ascontiguousarray(part) for part in (times, *(np.asarray(part, dtype=np.float64) for part in funding[1:3]), np.asarray(funding[3], dtype=np.int64) if len(funding) > 3 else times)]
    ts, cols, steps = np.ascontiguousarray(ts, dtype=np.int64), np.ascontiguousarray(cols, dtype=np.float64), np.array(fs.SIZE_STEPS, dtype=np.float64)
    dollars = np.ascontiguousarray(dollars, dtype=np.float64) if dollars is not None else None
    minute_known = np.ascontiguousarray(minute_known, dtype=np.int64) if minute_known is not None else None
    if any(values is not None and values.shape != ts.shape for values in (dollars, minute_known)):
        raise ValueError(f"{symbol}: dollar volumes or receipts do not fit")
    holes = np.ascontiguousarray(candle_holes, dtype=np.int64).reshape(-1, 2)
    # The library trusts these sizes, and a fault in it ends the whole training: so nothing else gets through here.
    if ts.ndim != 1 or cols.shape != (6, len(ts)) or any(part.shape != times.shape for part in fund) or (np.diff(ts) <= 0).any() or (np.diff(times) < 0).any():
        raise ValueError(f"{symbol}: {len(ts)} minutes with prices {cols.shape} and payments {[part.shape for part in fund]} do not fit, or stand out of order")
    if any(one is not None and (one[1].shape != (4, len(one[0])) or not one[1].flags.c_contiguous or one[0].dtype != np.int64 or one[1].dtype != np.float64) for one in older):
        raise ValueError(f"{symbol}: its older candles do not fit")
    held = [bt._Bars() if one is None or not len(one[0]) else bt._Bars(one[0].ctypes.data, *(p.ctypes.data for p in one[1]), len(one[0])) for one in older]
    slip = [[fs.real_bps(cal, kind, symbol, key)[0] or 0.0 for key in keys]
            for kind, keys in (("entry", ("long|market", "short|market")), ("stop", ("long", "short")))]
    own = cal["half_spread_bps"].get(fs.base(symbol))
    first_week, count, *book = weeks
    made = Job(bt._Bars(ts.ctypes.data, *(c.ctypes.data for c in cols[:4]), len(ts)), cols[4].ctypes.data, cols[5].ctypes.data, *held,
               *(part.ctypes.data for part in fund[:3]), len(times), ctypes.cast(rules, _P) if rules else None, exits,
               ctypes.cast(asked, _P) if asked else None, len(asked or ()), *span, first_week, count, outcomes.COST, outcomes.FUNDING, cutoff,
               float("nan") if own is None else own, fs.SIZE_STEPS[-1][1], steps.ctypes.data, len(steps), *fs.impact_inputs(cal, symbol),
               fs.taker_fee_bps(cal, symbol), (_D * 2)(*slip[0]), (_D * 2)(*slip[1]), int(gone), *lib.maths, *(at(values) for values in book),
               at(rows), len(rows) if rows is not None else 0, ctypes.cast(ctypes.pointer(sweep), _P) if sweep is not None else None, fund[3].ctypes.data, at(dollars), at(minute_known), at(holes), len(holes), int(fs.uses_starter(cal, symbol)))
    return made, (dollars, minute_known, holes, ts, cols, fund, steps, rules, asked, older, book, rows, sweep)


def exit_rules(names):
    """Each exit's rule, and beside it the rule of a trend trade."""
    risk = [{**tm.DEFAULTS["risk"], **bt.EXIT_RULES[name]} for name in names]
    return (bt._Rule * (2 * len(names)))(*(bt._rule(bt._trade_risk(r, trend), None) for r in risk for trend in (False, True)))


# ---------- the rule language ----------
class World:
    """The hourly columns of all coins in the engine, and the rules' answers on them. bars: as bars.history; features: {name: [hour] or [coin, hour]}
    for F('name'), NaN where its feed's state is not fresh."""
    at, market = None, None     # market: per decision hour the place in lessons.MARKETS, for a row that is made for some of them

    def __init__(self, bars, features=None, threads=4):
        self.lib, names = library(), bars["symbols"]
        self.held = {}
        self.symbols, self.t0, self.hours, n = names, bars.get("t0", eb.T0), -(-bars["hours"] // 24) * 24, len(names)   # whole days, the rest unknown
        of = [names.index(s) if s in names else n for s in ("BTCUSDT", "ETHUSDT")]
        self.at = self.lib.world_new_v1(self.t0, self.hours, n, threads, *of)
        for name in eb.COLUMNS:
            if name in bars:         # DELAY: without it every payment was known at once
                self.column(name, 1, bars[name])
        for name in ("LIQL", "LIQS"):
            self.column(name, 24, bars[name])
        for name, values in (features or {}).items():
            self.column(f"F:{name}", 1, np.atleast_2d(values))
        self.lists = eb.lists(bars)
        first, last = (np.ascontiguousarray(bars[k], dtype=np.int64) for k in ("first", "last"))
        listed = np.ascontiguousarray(self.lists, dtype=np.uint8)
        if first.shape != (n,) or last.shape != (n,) or listed.shape[0] != n:
            raise ValueError(f"the listing dates {first.shape}, {last.shape} and the lists {listed.shape} do not fit {n} coins")
        self.lib.world_coins_v1(self.at, first.ctypes.data, last.ctypes.data, listed.ctypes.data, listed.shape[1])

    def column(self, name, size, values):
        """A column [coin or 1, bar]. The engine reads it where it lies, so it is kept here as long as the world."""
        rest = self.hours // size - values.shape[1]
        values = np.ascontiguousarray(np.pad(values, ((0, 0), (0, rest)), constant_values=np.nan) if rest else values, dtype=np.float64)
        if np.isinf(values).any():
            values = np.where(np.isinf(values), np.nan, values)
        if not self.lib.world_column_v1(self.at, name.encode(), size, *values.shape, values.ctypes.data):
            raise ValueError(f"column {name} on bars of {size}h does not fit: {values.shape}")
        self.held[name, size] = values

    def value(self, rule, size, params=None):
        """[coin or 1, bar] of an expression."""
        out, said = np.empty((len(self.symbols), self.hours // size)), ctypes.create_string_buffer(400)
        rows = self.lib.world_value_v1(self.at, rule.encode(), words_of(params), size, out.ctypes.data, said, len(said))
        if rows < 0:
            raise ValueError(said.value.decode())
        return out.reshape(-1)[:rows * out.shape[1]].reshape(rows, -1)

    def fire(self, spec, params, end, row, lo, hi):
        """Takes a catalogue row with this exit's numbers into the plan, for the moments of [lo, hi)."""
        from engine.strategies.catalog import BARS

        texts = [spec["long"], spec["short"], end.get("stop", spec["stop"]), *(end.get(k) for k in ("target", "trail", "leave_long", "leave_short")), str(end["hold"])]
        words = (_S * 9)(*(None if t is None else str(t).encode() for t in texts), words_of(params))
        only = None if spec.get("coins") is None else np.array([s in spec["coins"] for s in self.symbols], dtype=np.uint8)
        when = None if spec.get("markets", "all") == "all" else np.isin(self.market, [lessons.MARKETS.index(m) for m in spec["markets"]]).astype(np.uint8)
        if when is not None and when.shape != (self.hours,):
            raise ValueError(f"{spec['id']}: the markets of {when.shape} hours do not fit {self.hours}")
        said = ctypes.create_string_buffer(400)
        if self.lib.world_rule_v1(self.at, ctypes.cast(words, _P), BARS[spec["bar"]], row, at(only), at(when), lo, hi, said, len(said)) < 0:
            raise ValueError(f"{spec['id']}: {said.value.decode()}")

    def ready(self):
        """After the last rule, before the first coin: what all coins share, and the ranks."""
        said = ctypes.create_string_buffer(400)
        if self.lib.world_ready_v1(self.at, said, len(said)) < 0:
            raise RuntimeError(said.value.decode())

    def count(self, coin):
        """Works out where the rules fire for this coin, and keeps it for its trades."""
        if (n := self.lib.world_entries_v1(self.at, coin, None)) < 0:
            raise RuntimeError("the engine stopped on the rules for this coin")
        return n

    def entries(self, coin):
        out = np.empty(self.count(coin), dtype=ENTRY)
        self.lib.world_entries_v1(self.at, coin, out.ctypes.data)
        return out

    def clear(self):
        self.lib.world_clear_v1(self.at)

    def close(self):
        if self.at:
            self.lib.world_free_v1(self.at)
            self.at = None

    __del__ = close


def words_of(params):
    return ";".join(f"{name}={float(value)!r}" for name, value in (params or {}).items()).encode()


# ---------- the rows ----------
def rows_of(catalog, own_exits=OWN_EXITS):
    """[{strategy, spec, params, exit, settings_id}] of catalogue rows, those with their own code first (the engine wants them side by side)."""
    from engine.strategies.catalog import settings, settings_id

    out = []
    for spec in sorted(catalog, key=lambda s: s["path"] != "own"):
        for params in settings(spec):
            for end in ([{"id": e} for e in own_exits] if spec["path"] == "own" else spec["exits"]):
                out.append({"strategy": spec["id"], "spec": spec, "params": params, "exit": end, "settings_id": settings_id(spec, params, end["id"])})
    return out


def own_settings(rows):
    """The rows with their own code as (Setting array, how many rows); each setting with both exits, in that order."""
    from engine.backtest.deep_search import TABLE

    own = list(itertools.takewhile(lambda r: r["spec"]["path"] == "own", rows))
    assert all(r["exit"]["id"] == OWN_EXITS[i % 2] for i, r in enumerate(own)) and len(own) % 2 == 0
    asked = []
    for r in own[::2]:
        kind, ending, numbers, fixed = TABLE[r["strategy"]]
        asked.append(Setting(kind, ending, (_D * 8)(*(float(r["params"][n]) for n in numbers), *fixed)))
    return (Setting * len(asked))(*asked), len(own)


def settled(border):
    """The end of the last week that counts at a border: it ended 15 days before."""
    return (int(border) - eb.SETTLE) // eb.WEEK * eb.WEEK


class Days:
    """The calendar of a sweep: buckets of a week cut at month borders, the market per minute, the busiest coins per hour. A month has two parts: what is
    settled when the next one begins (it ended 15 days before), and the rest; so every month can be a border. part_of: per day its part."""

    def __init__(self, bars, until_ms, btc):      # btc: (ts, closes), or None: then no market is known
        n, self.t0 = bars["hours"] // 24, bars.get("t0", eb.T0)
        days = np.datetime64(self.t0, "ms").astype("datetime64[D]") + np.arange(n)
        self.week = (self.t0 + np.arange(n) * eb.DAY) // eb.WEEK
        self.month = eb.months_of(days) - eb.months_of(days[:1])
        ends = (days.astype("datetime64[M]") + np.timedelta64(1, "M")).astype("datetime64[ms]").astype(np.int64) - eb.SETTLE
        self.part_of = (2 * self.month + (self.t0 + np.arange(n) * eb.DAY >= ends)).astype(np.uint16)
        change = np.r_[True, (np.diff(self.week) != 0) | (np.diff(self.part_of) != 0)]
        self.bucket_of = (np.cumsum(change) - 1).astype(np.uint16)
        first = np.flatnonzero(change)
        self.start = self.t0 + first * eb.DAY                     # per bucket
        self.stop = np.r_[self.start[1:], self.t0 + n * eb.DAY]
        self.week_of, self.month_of = self.week[first], self.month[first]
        self.market = np.full((until_ms - self.t0) // eb.M1, 255, np.uint8) if btc is None else eb.market_minutes(btc, until_ms, self.t0)
        self.busy = np.ascontiguousarray(eb.lists(bars, eb.BUSY), dtype=np.uint8)
        self.n = n


def empty_book(rows, days, coins):
    words = lambda n: (n + 63) // 64   # noqa: E731
    return {"cells": np.zeros((rows, len(SCOPES), len(days.start), len(FIELDS)), np.int64), "days": np.zeros((rows, len(SCOPES), words(days.n)), np.uint64),
            "coins": np.zeros((rows, len(SCOPES), int(days.part_of.max()) + 1, words(coins)), np.uint64), "counts": np.zeros(len(COUNTED), np.int64), "late": np.empty((0, 12), np.int64)}


def array_digest(arrays):
    said = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        said.update(str(array.shape).encode())
        said.update(array.data)
    return said.hexdigest()


def tape_prefix(got, funding, older, end):
    """The data through the first sweep's last readable minute, including the tail after its last decision."""
    arrays = []
    if got is not None:
        ts, cols, dollars, gone, *receipt = got
        n = ts.searchsorted(end)
        arrays.extend((ts[:n], *(c[:n] for c in cols), dollars[:n], gone and n == len(ts), *(r[:n] for r in receipt)))
        n = funding[0].searchsorted(end)
        arrays.extend(x[:n] for x in funding)
        for ts, cols in older:
            n = ts.searchsorted(end)
            arrays.extend((ts[:n], *(c[:n] for c in cols)))
    return array_digest(arrays)


def copy_prefix(book, saved, places):
    """Put the first book into the longer calendar and move coin bits to their new places."""
    for name in ("cells", "days", "counts"):
        old = saved[name]
        if old.dtype != book[name].dtype or old.ndim != book[name].ndim or any(a > b for a, b in zip(old.shape, book[name].shape)):
            raise PrefixChanged
        book[name][tuple(slice(n) for n in old.shape)] = old
    late = saved["late"]
    if late.dtype != np.int64 or late.ndim != 2 or late.shape[1] != book["late"].shape[1]:
        raise PrefixChanged
    late[:, 1] = np.asarray(places, dtype=np.int64)[late[:, 1]]
    book["late"] = late
    old, into = saved["coins"], book["coins"]
    if old.dtype != into.dtype or old.ndim != into.ndim or old.shape[:2] != into.shape[:2] or old.shape[2] > into.shape[2] or old.shape[3] != (len(places) + 63) // 64:
        raise PrefixChanged
    parts = slice(old.shape[2])
    if places == list(range(len(places))):
        into[:, :, parts, :old.shape[3]] = old
        return
    for (before, after, shift), group in itertools.groupby(enumerate(places), key=lambda p: (p[0] // 64, p[1] // 64, p[1] - p[0])):
        start, _ = next(group)
        mask = np.uint64(((1 << (1 + sum(1 for _ in group))) - 1) << (start % 64))
        bits = old[..., before] & mask
        if shift := shift + 64 * (before - after):
            bits = bits << shift if shift > 0 else bits >> -shift
        into[:, :, parts, after] |= bits


KEEP = 4_000_000   # fires in memory, 0.7 GB


class Told:
    """The fires of a walk, coin after coin. Past KEEP rows they lie in a file, which goes when the last reader is done: busy lines over all years and
    coins can be 10 GB."""

    def __init__(self, dtype=OUT, folder=None):
        self.parts, self.rows, self.file = [], 0, None
        self.dtype, self.folder = dtype, folder

    def add(self, part):
        self.parts.append(part)
        self.rows += len(part)
        if self.rows > KEEP:
            if self.file is None:
                folder = self.folder or outcomes.ROOT / "logs" / "training"
                self.file = tempfile.TemporaryFile(prefix="fires-", dir=folder if folder.is_dir() else None)
            for one in self.parts:
                self.file.write(np.ascontiguousarray(one).view(np.uint8))
            self.parts = []

    def all(self):
        if self.file is None:
            return np.concatenate(self.parts) if self.parts else np.zeros(0, self.dtype)
        self.file.flush()
        return np.memmap(self.file, dtype=self.dtype, mode="r", shape=(self.rows,))


class Backtest:
    """The world of one period: every coin with minutes before until_ms, decisions from T0 to `last`."""

    def __init__(self, until_ms, cal, *, names=None, features=None, threads=4, root=store.ROOT, lock=None, minutes=None, bars=None, hours=None,
                 border=eb.BORDER, last=None):
        """minutes, bars: numbers that are here already, made-up ones or Demo's own: {symbol: (ts, cols, dollars, gone[, receipts])} with "funding" (of all coins, or {coin: its
        own}), and their hourly columns, with their own "t0" and, for the market of an hour, "btc" (ts, closes). Of those nothing in the store is opened."""
        if minutes is None:
            eb.allowed(until_ms, lock, border)
        hours = hours or (eb.hours_of(until_ms) if minutes is None else None)
        self.border, self.hours, self.until, self.cal, self.threads, self.root, self.made_up = border, hours, until_ms, cal, threads, root, minutes
        self.last = until_ms - eb.SETTLE if last is None else last
        self.bars = bars or eb.history(eb.symbols(until_ms, root) if names is None else sorted(names), until_ms, root, threads, hours)
        self.symbols = self.bars["symbols"]
        self.world, self.lock = World(self.bars, features, threads), lock
        self.known, self.read, self.said = set(features or ()), set(), None
        self.left, btc = dict(self.bars.get("left_out") or {}), None
        self.minute_notes, self.payment_notes = {}, {}
        try:
            btc = self.minutes("BTCUSDT") if "btc" not in self.bars else None
            self.btc4 = self.candles("4h", "BTCUSDT")
        except (KeyError, OSError, ValueError, RuntimeError) as error:
            self.btc4, self.left["BTCUSDT"] = None, f"{type(error).__name__}: {error}"[:200]
        if btc is None and "btc" not in self.bars:
            self.left.setdefault("BTCUSDT", "no minutes: the market is not known, only lines for all markets can trade")
        self.days = Days(self.bars, until_ms, self.bars.get("btc") or btc and (btc[0], btc[1][3], *btc[4:]))
        self.features = digest([{n: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for n, v in (features or {}).items()},
                                until_ms, border])
        self.world.market = np.r_[self.days.market[60::60], 255]

    def need(self, specs):
        """Brings in the columns of the features table that these rows read with F('name')."""
        if missing := sorted(names_read(specs) - self.known):
            # hours and minutes go on 15 days so that trades can end; the features table ends with the months the lock opened
            until = self.until if self.until <= eb.BORDER else max(self.last, min(self.until, exam_lock.read(self.lock)["window"][1]))
            columns, wrong = feature_columns(missing, self.symbols, self.bars["hours"], until, self.lock)
            self.left.update({f"{symbol} features": reason for symbol, reason in wrong.items()})
            for name, values in columns.items():
                self.world.column(f"F:{name}", 1, values)
            self.known |= set(missing)
            self.read |= set(missing)

    def identity(self):
        """What a result is made of: every number that is read, the features and the border. Worked out once."""
        if self.said is None:
            self.said = eb.content(self.bars, self.until, self.root, self.made_up, self.threads)
        said = digest([self.features, sorted(self.read), features_identity()]) if self.read else self.features      # in whatever order they were asked: a stopped round asks in another one
        return digest([self.said, said])

    def minutes(self, symbol):
        got = self.made_up[symbol] if self.made_up else eb.minutes(symbol, self.until, self.root, gaps=self.left)
        if got is not None:
            ts, cols = got[:2]
            late = np.count_nonzero(got[4] > ts + eb.M1) if len(got) > 4 else 0
            traded = ts[cols[4] > 0]
            silent = np.flatnonzero(np.diff(traded) > eb.GONE)      # it seemed gone and came back: from when to when
            self.minute_notes[symbol] = late, [[int(traded[i]) + eb.M1, int(traded[i + 1])] for i in silent]
        return got

    def funding(self, symbol):
        if self.made_up:
            paid = self.made_up["funding"]
            paid = paid[symbol] if isinstance(paid, dict) else paid
        else:
            paid = eb.funding(symbol, self.until, self.root, whole_minutes=False, gaps=self.left)
        if len(paid) > 3:
            self.payment_notes[symbol] = np.count_nonzero(paid[3] > paid[0] + 10 * eb.M1)
        return paid if self.made_up else (paid[0] // eb.M1 * eb.M1, *paid[1:])

    def candles(self, bar, symbol):
        """The store's own 4h or day candles as (ts, [o, h, l, c])."""
        m = {} if self.made_up else eb.read("candles", bar, eb.SOURCE + symbol, ("open", "high", "low", "close"), self.until, self.root, gaps=self.left)
        return (m["ts_ms"], np.array([m[c] for c in ("open", "high", "low", "close")])) if m else (np.zeros(0, np.int64), np.zeros((4, 0)))

    def sweep_of(self, coin, book, delta, lo, hi, until, emit, out):
        d = self.days
        return Sweep(delta, len(d.start), book["days"].shape[2] if book else 0, *(book["coins"].shape[2:] if book else (0, 0)), d.t0, at(d.bucket_of), at(d.part_of),
                     at(d.market), d.busy[coin].ctypes.data, lo, hi, coin, 0, at(until), at(emit), out)

    def coin(self, i, own, lo, hi, book=None, emit=None, *, until=None, origin=None, proof=None, through=None, late=None):
        """One coin: the rules in the world, and with `own` (own_settings) the strategies with their own code. It goes into the
        book as a whole or, when anything fails, not at all."""
        lib, symbol = library(), self.symbols[i]
        out = lib.engine_rows_new_v1() if emit is not None else None
        delta, whole = lib.engine_delta_new_v1() if book else None, False
        try:
            fires = self.world.count(i)
            reads = own is not None or fires
            got = self.minutes(symbol) if reads or proof is not None and proof[i] else None
            funding = self.funding(symbol) if got is not None else ()
            older = () if own is None or got is None else (self.candles("4h", symbol), self.candles("1d", symbol))
            if proof is not None and (reads or proof[i]):
                proof[i] = tape_prefix(got, funding, older, through)
            if got is None and fires:
                ts, values = np.empty(0, dtype=np.int64), np.empty(0)
                got = (ts, np.empty((6, 0)), values, False)
                funding = (ts, values, values)
            if got is not None:
                ts, cols, _, gone = got[:4]
                if origin is not None and own is not None:
                    a, b = ts.searchsorted((lo, through))
                    # The old rules can hold for 14 days of candles. With holes that can take more
                    # than 15 calendar days, unless the tape already ended or a full-day gap cut it.
                    if a and b - a < 14 * 1440 and not (gone and b == len(ts)) and not (np.diff(ts[a - 1:b]) > eb.DAY).any():
                        raise PrefixChanged
                made, alive = job(symbol, ts, cols, gone, funding, self.cal, sweep=self.sweep_of(i, book, delta, lo, hi, until, emit, out),
                                  dollars=got[2], minute_known=got[4] if len(got) > 4 else None,
                                  candle_holes=eb.candle_holes(self.left, eb.SOURCE + symbol))
                if lib.engine_entries_v1(self.world.at, i, ctypes.byref(made)) < 0:
                    raise RuntimeError("the engine stopped on these candles")
                if own is not None and len(ts):
                    self.own(i, symbol, got, funding, own, lo, hi, book, delta, emit, out, until, origin, older)
                del alive
            whole = True
            if out is None:
                return None
            told = np.empty(lib.engine_rows_v1(out, None), dtype=OUT)
            lib.engine_rows_v1(out, told.ctypes.data)
            return told
        finally:
            if delta is not None:
                if whole and late is not None and (n := lib.engine_late_v1(delta, None)):
                    pending = np.empty((n, 12), dtype=np.int64)
                    lib.engine_late_v1(delta, at(pending))
                    late[i] = pending
                lib.engine_book_v1(delta, *(at(book[k]) if whole else None for k in ("cells", "days", "coins", "counts")))
            if out is not None:
                lib.engine_rows_free_v1(out)

    def own(self, i, symbol, got, funding, asked, lo, hi, book, delta, emit, out, until, origin, older):
        """Year by year as the training replay does, a position that is open at the border goes along."""
        ts, cols, _, gone = got[:4]
        if until is None:
            until = np.zeros((len(asked) * len(OWN_EXITS), len(SCOPES)), np.int64)
        rules, (four, day) = exit_rules(OWN_EXITS), older
        first = max(lo if origin is None else origin, int(ts[0]) // eb.DAY * eb.DAY)
        first += max(0, (lo - first) // tm.YEAR) * tm.YEAR
        for a in range(first, min(hi, int(ts[-1]) + 1), tm.YEAR):
            b = min(a + tm.YEAR, hi)
            j, k = np.searchsorted(ts, (a - tm.WARM, b + tm.TAIL + eb.DAY))
            if k - j <= bt.WINDOW + 2:
                continue
            start = int(ts[j])
            older = [(t[:n], np.ascontiguousarray(p[:, :n])) for (t, p), step in ((four, 4 * eb.HOUR), (day, eb.DAY)) for n in [int(np.searchsorted(t, start - step, "right"))]]
            sweep = self.sweep_of(i, book, delta, lo, hi, until, emit, out)
            made, alive = job(symbol, ts[j:k], cols[:, j:k], gone and k == len(ts), funding, self.cal, sweep=sweep, rules=rules, exits=len(OWN_EXITS), asked=asked, dollars=got[2][j:k],
                               minute_known=got[4][j:k] if len(got) > 4 else None,
                               candle_holes=eb.candle_holes(self.left, eb.SOURCE + symbol),
                              span=(max(a, lo), b), older=(*older, self.btc4 if symbol != "BTCUSDT" else None))
            if library().deep_search_v1(ctypes.byref(made)) < 0:
                raise RuntimeError("the engine stopped on these candles")
            del alive

    def world_prefix(self, end, rows, places):
        """The columns and lists the first sweep could see, in its coin order."""
        hours = (end - eb.T0) // eb.HOUR
        features = {f"F:{n}" for n in names_read(r["spec"] for r in rows)}
        btc4 = ()
        if self.btc4 is not None:
            ts, prices = self.btc4
            n = ts.searchsorted(end)
            btc4 = ts[:n], prices[:, :n]
        arrays = (col[:, :hours // size] if len(col) == 1 else col[places, :hours // size]
                  for (name, size), col in sorted(self.world.held.items()) if not name.startswith("F:") or name in features)
        return array_digest(itertools.chain(arrays, (self.world.t0, self.bars["first"][places], self.bars["last"][places].clip(max=end),
                                                    self.world.lists[places, :hours], self.days.busy[places, :hours], self.days.market[:hours * 60], *btc4)))

    def run(self, rows, *, lo=eb.T0, hi=None, book=True, emit=None, state=None, check=None, say=None, capture=False, prefix=None, columns=OUT, folder=None):
        """Walk the rows, optionally keeping a resumable book or emitting trades. A valid prefix supplies the first book and open positions."""
        if prefix is not None:
            try:
                return self._run(rows, lo, hi, book, emit, state, check, say, capture, prefix, columns, folder)
            except (PrefixChanged, BadZipFile, FileNotFoundError):
                pass
        return self._run(rows, lo, hi, book, emit, state, check, say, capture, None, columns, folder)

    def _run(self, rows, lo, hi, book, emit, state, check, say, capture, prefix, columns, folder):
        """(book or None, emitted rows or None, {coin or rule: why it was left out}). state: a file; a sweep that stopped goes on from it, and the result is
        the same to the last byte. check: asked every two seconds; when it raises, the coins that run are finished and saved first.
        say(done, total, book): now and then, how many coins are done; the book can hold a few more already."""
        lo, hi = max(lo, self.days.t0), self.last if hi is None else min(hi, self.last)
        if state is not None and emit is not None:
            raise ValueError("a sweep that can stop and go on keeps its book, not single fires: ask for one of the two")
        if hi > self.days.t0 + self.days.n * eb.DAY or emit is not None and emit.shape != (len(rows),):
            raise ValueError("the period or the marks per row do not fit")
        asked, own = own_settings(rows)
        book = empty_book(len(rows), self.days, len(self.symbols)) if book is True else (book or None)
        self.need([r["spec"] for r in rows])
        done, left, told, saved = 0, dict(self.left), Told(columns, folder), time.monotonic()
        recipe = digest([DLL_SHA256, rows, self.cal])
        key = state and digest([recipe, self.identity(), self.symbols, lo, hi])
        kept, proof, checkpoint, through, origin, earlier, places = None, None, {}, self.until, None, {}, []
        if capture:
            kept = np.zeros((len(self.symbols), len(rows), len(SCOPES)), np.int64)
            proof = np.full(len(self.symbols), "", dtype="U64")
        if prefix is not None:
            try:
                previous_book = np.load(prefix)
            except (OSError, ValueError, EOFError) as error:
                raise PrefixChanged from error
            if not hasattr(previous_book, "files"):
                raise PrefixChanged
            with previous_book as z:
                need = {"recipe", "symbols", "cut", "through", "kept", "proof", "world", "done", "key", *book}
                if not need.issubset(z.files) or str(z["recipe"]) != recipe:
                    raise PrefixChanged
                symbols, through = z["symbols"].tolist(), int(z["through"])
                if int(z["done"]) != len(symbols) or through != self.border or int(z["cut"]) != through - eb.SETTLE:
                    raise PrefixChanged
                origin, lo = lo, int(z["cut"])
                new = set(self.symbols) - set(symbols)
                if lo <= origin or lo >= hi or set(symbols) - set(self.symbols) or new & {"BTCUSDT", "ETHUSDT"}:
                    raise PrefixChanged
                places = [self.symbols.index(s) for s in symbols]
                added = [i for i, s in enumerate(self.symbols) if s in new]
                if places != sorted(places) or (added and len(places) == 1) or np.any(self.bars["first"][added] < through):
                    raise PrefixChanged
                if np.any(self.world.lists[added, :(through - eb.T0) // eb.HOUR]) or self.world_prefix(through - eb.DAY, rows, places) != str(z["world"]):
                    raise PrefixChanged
                key = state and digest([key, str(z["key"])])
                previous, previous_proof = z["kept"], z["proof"]
                if previous.shape != (len(symbols), len(rows), len(SCOPES)) or previous.dtype != np.int64 or previous_proof.shape != (len(symbols),):
                    raise PrefixChanged
                proof = np.full(len(self.symbols), "", dtype="U64")
                earlier = dict(zip(places, enumerate(previous_proof)))
                proof[places] = previous_proof
                if not (state and Path(state).exists() and self.state_key(state) == key):
                    copy_prefix(book, z, places)
        if state is not None and Path(state).exists():
            with np.load(state) as z:
                if str(z["key"]) == key and (not capture or {"kept", "proof", "world"}.issubset(z.files)):
                    for name in book:
                        if name == "late":
                            book[name] = z[name]
                        else:
                            book[name][...] = z[name]
                    done, left = int(z["done"]), json.loads(str(z["left"]))
                    if done == len(self.symbols):
                        return book, None, left
                    if capture:
                        kept[...], proof[...] = z["kept"], z["proof"]
        if capture:
            checkpoint = dict(recipe=recipe, symbols=self.symbols, cut=hi, through=through, kept=kept, proof=proof,
                              world=self.world_prefix(through - eb.DAY, rows, list(range(len(self.symbols)))))
        self.world.clear()
        for i, r in enumerate(rows[own:], own):
            if emit is None or emit[i]:
                try:
                    self.world.fire(r["spec"], r["params"], r["exit"], i, lo, hi)
                except ValueError as error:      # a rule the engine cannot read leaves only itself out
                    left[f"{r['strategy']} {r['settings_id']}"] = str(error)

        late = [None] * len(self.symbols) if book is not None else None

        def collect_late():
            if late is not None and (parts := [part for part in late if part is not None]):
                merged = np.concatenate([book["late"], *parts])
                book["late"] = merged[np.lexsort((merged[:, 2], merged[:, 0], merged[:, 1]))]
                late[:] = [None] * len(late)

        def one(i):
            old, expected = earlier.get(i, (None, None))
            until = kept[i] if capture else previous[old].copy() if old is not None else None
            try:
                told = self.coin(i, asked if own else None, lo, hi, book, emit, until=until, origin=origin, proof=proof, through=through, late=late)
            except PrefixChanged:
                raise
            except Exception as error:   # noqa: BLE001  one bad coin never stops the sweep
                if expected and expected != "bad":
                    raise PrefixChanged from error
                if proof is not None:
                    proof[i] = "bad"
                left[self.symbols[i]] = f"{type(error).__name__}: {error}"
                return None
            if expected and proof[i] != expected:
                raise PrefixChanged
            if told is not None and columns != OUT:
                compact = np.empty(len(told), dtype=columns)
                for name in columns.names:
                    compact[name] = told[name]
                return compact
            return told

        def watched(work, until=ALL_COMPLETED):
            """Waits for them (or for the first of them) and asks check meanwhile; what check raised, for the caller to hand on after the save."""
            raised, running = None, True
            while running:
                got = wait(work, 2 if check and raised is None else None, until)
                running = bool(got.not_done) if until == ALL_COMPLETED else not got.done
                if check and raised is None:
                    try:
                        check()
                    except BaseException as error:   # noqa: BLE001  Pause or Stop
                        raised = error
            return raised
        with ThreadPoolExecutor(self.threads) as pool:
            work = [pool.submit(self.world.ready)]
            if raised := watched(work):
                raise raised
            work[0].result()
            running, after, shown = deque(), done, done      # the coins that started, in their order; the first one that did not
            while running or after < len(self.symbols):
                hold = raised is not None or state is not None and time.monotonic() - saved > 300      # a save, or an end: first every coin that started
                busy = [w for w in running if not w.done()]
                # one more than there are threads, so that none waits for the longest coin; behind it at most as many finished coins keep their fires in memory
                while not hold and after < len(self.symbols) and len(busy) <= self.threads and (emit is None or len(running) <= 2 * self.threads):
                    running.append(pool.submit(one, after))
                    busy.append(running[-1])
                    after += 1
                if raised is None and busy:
                    raised = watched(busy, FIRST_COMPLETED)
                elif busy:
                    wait(busy)
                while running and running[0].done():
                    try:
                        t = running.popleft().result()
                    except PrefixChanged:
                        if raised:
                            raise raised
                        raise
                    if t is not None and len(t):
                        told.add(t)
                    done += 1
                if say and (done == len(self.symbols) or done - shown >= 2 * self.threads):
                    say(done, len(self.symbols), book)
                    shown = done
                if running or raised is None and not hold:
                    continue
                left.update(self.left)
                if state is not None:
                    collect_late()
                    self.save(state, key, book, done, left, checkpoint)
                    saved = time.monotonic()
                if raised:
                    raise raised
        self.world.clear()
        left.update(self.left)
        collect_late()
        if state is not None:
            self.save(state, key, book, done, left, checkpoint)
        return book, told.all() if emit is not None else None, left

    @staticmethod
    def state_key(state):
        with np.load(state) as z:
            return str(z["key"])

    @staticmethod
    def save(state, key, book, done, left, checkpoint):
        tmp = Path(state).with_suffix(".part.npz")
        np.savez(tmp, key=key, done=done, left=json.dumps(left, sort_keys=True), **book, **checkpoint)
        durable_replace(tmp, Path(state))


def names_read(specs):
    """The columns of the features table these catalogue rows read."""
    texts = (t for spec in specs if spec["path"] == "blocks" for t in (spec["long"], spec["short"], spec["stop"], *(v for e in spec["exits"] for v in e.values())))
    return {name for t in texts if isinstance(t, str) for name in names_in(t)}


@lru_cache(maxsize=10_000)
def names_in(text):
    """As the engine itself reads the rule, however it is spaced. What it can not read asks for nothing and is left out by name later."""
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return ()
    return tuple(node.args[0].value for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "F" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str))


def feature_columns(names, symbols, hours, until_ms, lock):
    """({name: [1 or coin, hour]} from the features table, NaN where its feed is not fresh; {coin: why its file could not be read})."""
    from engine.market import features

    market, coins = features.history(symbols, eb.T0, until_ms, lock=lock, columns=list(names))
    out, at = {}, lambda table: (table["decision_ms"].to_numpy() - eb.T0) // eb.HOUR - 1   # noqa: E731
    place = {symbol: i for i, symbol in enumerate(symbols)}
    own = np.array([place.get(s, -1) for s in coins["symbol"].combine_chunks().dictionary.to_pylist()])[coins["symbol"].combine_chunks().indices.to_numpy()]
    for name in names:
        table, rows, coin = (market, 1, 0) if name in market.column_names else (coins, len(symbols), own)
        if name not in table.column_names:
            raise ValueError(f"the features table has no column {name}")
        out[name], hour = np.full((rows, hours), np.nan), at(table)
        use = (hour >= 0) & (hour < hours) & (np.broadcast_to(coin, hour.shape) >= 0)
        out[name][np.broadcast_to(coin, hour.shape)[use], hour[use]] = table[name].to_numpy()[use]
    return out, json.loads((coins.schema.metadata or {}).get(b"wrong", b"{}"))


def features_identity():
    """What the features table is made of; how long its making took says nothing about it."""
    from engine.market import features

    return digest({k: v for k, v in features.manifest().items() if k != "seconds"})


# ---------- what the round and Demo ask ----------
def period(end_ms, lock=None, *, cal=None, border=eb.BORDER):
    """The Backtest for decisions before end_ms, kept for the next question about the same period. A question that ends at the border of the round
    reads nothing after it, so its last decisions are 15 days earlier; one that goes on after it needs the lock."""
    cal = cal or fs.load(outcomes.ROOT / "logs" / "training")
    until = end_ms + eb.SETTLE if end_ms > border else min(end_ms + eb.SETTLE, border)
    key = until, str(lock), border, json.dumps(cal, sort_keys=True)
    if period.kept is None or period.kept[0] != key:
        period.kept = None            # one world at a time in memory
        period.kept = key, Backtest(until, cal, lock=lock, border=border, threads=WALKERS)
    return period.kept[1]


period.kept = None
WALKERS = 6      # the training job is held at 75% of the POOL_LEAD, 6 of its 8 processors; the answers do not depend on it
SAID = (("gross", "gross_bps"), ("fees", "fees_bps"), ("spread", "spread_bps"), ("slippage", "slippage_bps"), ("funding", "funding_bps"), ("net", "net_bps"),
        ("expected", "expected_cost_bps"), ("mfe", "mfe_bps"), ("mae", "mae_bps"), ("stop_bps", "stop_bps"), ("day_usd", "day_usd"))


def words(names, at):
    """The name at each place, as a text column: without a Python object for every row."""
    import pyarrow as pa

    return pa.array(names, pa.string()).take(pa.array(at))


def table_of(told, test, before=()):
    """Trades in the contract's words. No result: NaN and the reason."""
    import pyarrow as pa

    coin, nothing, since = np.maximum(told["coin"], 0), told["why"] <= 0, told["decision_ms"] - test.days.t0
    seen = (since >= 0) & (told["decision_ms"] < test.until)          # before 2020 neither the market nor the list of busiest coins is known here
    since = np.where(seen, since, 0)
    market = np.where(seen, np.minimum(test.days.market[since // eb.M1], len(lessons.MARKETS)), len(lessons.MARKETS))
    out = {"symbol": words(test.symbols, coin), "decision_ms": told["decision_ms"], **dict(before),
           "side": told["side"].astype(np.int8), **{k: told[k] for k in ("entry_ms", "exit_ms", "known_ms")},
           "reason": words([WHY[w] for w in sorted(WHY)], told["why"] - min(WHY))}
    out["late_exit"] = told["late"] != 0
    out["funding_flat"] = told["flat"] != 0        # its payments are not known: the desk's flat 1 bp per 8 hours stands in
    for name, said in SAID:
        out[said] = np.where(nothing & (name not in ("expected", "day_usd", "stop_bps")) | (name == "stop_bps") & ~(told[name] > 0), np.nan, told[name])      # a signal without a result still had its stop
    return pa.table({**out, "market": words([*lessons.MARKETS, UNKNOWN], market), "busy30": seen & (test.days.busy[coin, since // eb.HOUR] != 0)})


def rows_of_lines(lines):
    """The different rows behind lines of an approved list, and the place of each line's row."""
    rows, places = [], {}
    for line in lines:
        spec = line["spec"]
        if spec["path"] != "blocks":
            raise ValueError(f"{line['strategy']} has its own code and decides at any minute: it cannot be on the list")
        if (key := (line["strategy"], line["settings_id"], line["exit"])) not in places:
            places[key] = len(rows)
            rows.append({"strategy": line["strategy"], "spec": spec, "params": line["params"], "settings_id": line["settings_id"],
                         "exit": next(e for e in spec["exits"] if e["id"] == line["exit"])})
    return rows, [places[line["strategy"], line["settings_id"], line["exit"]] for line in lines]


def scope_bit(scope):
    return SCOPES.index((scope["market"], scope["coins"]))


def trades(lines, start_ms, end_ms, *, every=False, cut=None, lock=None, check=None, test=None, border=eb.BORDER, walk_from=eb.T0):
    """The trades of the lines with a decision in [start_ms, end_ms). Without `every` one position per coin and line, as it runs since 2020: what was
    open at the start stays open. With `every` each time a line fires inside its scope, also while an earlier one is open (taken: whether it was the
    one of its coin and line): an account that says no to a signal is free for the next. Metadata names what was left out and gives `odd` for the whole read.
    walk_from: with `every` the walk may begin at start_ms, no signal waits for an earlier one then.
    cut: [(from, to)], and the answer is one table per part, made one after the other from a single walk over all minutes (50 GB on disk)."""
    import pyarrow as pa

    if test is None:
        eb.allowed(end_ms + eb.SETTLE if end_ms > border else end_ms, lock, border)
    test, (rows, places) = test or period(end_ms, lock, border=border), rows_of_lines(lines)
    told, left = np.zeros(0, OUT), dict(test.left)
    if rows:
        _, told, left = test.run(rows, lo=walk_from, hi=end_ms, book=False, emit=np.full(len(rows), 2 if every else 1, np.uint8), check=check)
    bits = [scope_bit(line["scope"]) for line in lines]
    odd = {"late minutes": int(sum(n for n, _ in test.minute_notes.values())), "late payments": int(sum(test.payment_notes.values())),
           "silent coins": {s: silent for s, (_, silent) in sorted(test.minute_notes.items()) if silent}, "unreadable files": sorted(left)}
    metadata = {"left_out": json.dumps(left, sort_keys=True), "odd": json.dumps(odd), "stops": STOPS}
    clock, fired = told["decision_ms"].copy(), (told["why"] > 0) | every & np.isin(told["why"], (0, -2))   # every: also a fire whose price or end is missing: nobody knew that when it fired

    def table(lo, hi):
        mine = np.asarray(told)[(clock >= max(lo, start_ms)) & (clock < hi) & fired]
        row, scopes = mine["row"].copy(), mine["may" if every else "mask"].copy()      # asked once a line: from the records of 184 bytes that takes minutes
        parts = [np.flatnonzero((row == place) & (scopes >> bit & 1 == 1)) for bit, place in zip(bits, places)]
        number, at_ = np.repeat(np.arange(len(lines)), [len(p) for p in parts]), np.concatenate([*parts, np.zeros(0, int)]).astype(int)
        order = np.lexsort((number, mine["coin"][at_], mine["decision_ms"][at_]))
        number, at_ = number[order], at_[order]
        names = {k: words([line[k] for line in lines] or [""], number) for k in ("strategy", "settings_id", "exit")}
        taken = mine["mask"][at_] >> np.array(bits or [0])[number] & 1 == 1
        return table_of(mine[at_], test, {**names, "line": number, "taken": taken}.items()).replace_schema_metadata(metadata)
    return table(start_ms, end_ms) if cut is None else (table(lo, hi) for lo, hi in cut)


def moments(asked, exit, stop_pct=None, *, spot=False, lock=None, check=None, test=None, border=eb.BORDER):
    """The trade of every named moment (symbol, decision_ms, side), each on its own, in the order asked. exit: "hold_24h" with a stop at stop_pct of the
    decision close, or one of the desk's exits by name. A moment before the coin's perpetual existed, and with `spot` every one, is taken on the
    dollar spot series that the features table had at that hour (column kind "spot", source: which series): long only, no funding, the costs of a
    coin of that size. A coin that cannot be read gives its reason, the others go on."""
    symbols, ms, side = asked["symbol"].combine_chunks().dictionary_encode(), asked["decision_ms"].to_numpy().astype(np.int64), asked["side"].to_numpy().astype(np.int64)
    if len(ms):
        eb.allowed(int(ms.max()) + 1 + (eb.SETTLE if ms.max() >= border else 0), lock, border)
    test, held = test or period(max(int(ms.max()) + 1 if len(ms) else border, border), lock, border=border), re.fullmatch(r"hold_(\d+)h", exit)
    rules, out = None, np.zeros(len(ms), OUT)
    out["decision_ms"], out["side"], out["why"] = ms, side, -2
    out["expected"] = out["day_usd"] = np.nan
    if held is None:
        base = {**tm.DEFAULTS["risk"], **bt.EXIT_RULES[exit]}
        each = [base] + ([{**base, **rule} for rule in base.get("auto_rules") or ()] if base.get("atr_bar", "5m") == "auto" else [])
        rules = (bt._Rule * len(each))(*(bt._rule({**cfg, "atr_bar": cfg.get("atr_bar", "5m")}, None) for cfg in each))
    left = dict(test.left)
    names, which = symbols.dictionary.to_pylist(), symbols.indices.to_numpy()
    places, series, sizes = {symbol: i for i, symbol in enumerate(test.symbols)}, np.full(len(ms), "", dtype=object), {**test.cal, "half_spread_bps": {}}

    def one(n):
        symbol, mine = names[n], np.flatnonzero(which == n)
        mine = mine[ms[mine] < test.last]
        try:
            before = np.full(len(mine), spot) if spot or symbol not in places else ms[mine] < test.bars["first"][places[symbol]]
            early, late = mine[before & (side[mine] > 0)], mine[~before]
            out["why"][mine[before & (side[mine] < 0)]] = -4
            if len(late) and symbol in places:
                run(symbol, late, test.minutes(symbol), test.funding(symbol), test.cal)
            if len(early) and held and not test.made_up:
                for source, rows in eb.spot_series(symbol, ms[early], test.root, test.hours):
                    if (got := eb.minutes(source, test.until, test.root, source="", since=0, gaps=left)) is not None:
                        pays = np.arange(got[0][0] // (8 * eb.HOUR), got[0][-1] // (8 * eb.HOUR) + 3) * 8 * eb.HOUR
                        run(symbol, early[rows], got, (pays, np.zeros(len(pays)), np.full(len(pays), 8.0)), sizes, source=source)
                    series[early[rows]] = source
        except Exception as error:   # noqa: BLE001  one bad coin leaves only itself out
            out["why"][mine], left[symbol] = -5, f"{type(error).__name__}: {error}"[:200]

    def run(symbol, mine, got, funding, cal, *, source=None):
        if got is None:
            return
        ts, cols, _, gone = got[:4]
        ask, told = np.zeros(len(mine), MOMENT), np.zeros(len(mine), OUT)
        ask["ms"], ask["side"] = ms[mine], side[mine]
        if held:
            ask["stop"], ask["hold_ms"] = stop_pct, int(held[1]) * eb.HOUR
        older = () if held else (test.candles("4h", symbol), test.candles("1d", symbol))
        made, alive = job(symbol, ts, cols, gone, funding, cal, older=(*older, *[None] * (3 - len(older))), dollars=got[2],
                          minute_known=got[4] if len(got) > 4 else None,
                          candle_holes=eb.candle_holes(left if source else test.left, source or eb.SOURCE + symbol))
        if library().engine_moments_v1(ctypes.byref(made), ask.ctypes.data, ctypes.cast(rules, _P) if rules else None, len(rules or ()), told.ctypes.data, len(ask)) < 0:
            raise RuntimeError(f"the engine stopped on {symbol}")
        del alive
        told["coin"] = places.get(symbol, 0)
        out[mine] = told
    with ThreadPoolExecutor(test.threads) as pool:
        work = [pool.submit(one, n) for n in range(len(names))]
        try:
            for w in work:
                w.result()
                if check:
                    check()
        except BaseException:   # Pause or Stop: only the coins that run are finished
            pool.shutdown(cancel_futures=True)
            raise
    import pyarrow as pa
    left.update(test.left)
    table = table_of(out, test).set_column(0, "symbol", words(names, which))
    return table.append_column("kind", pa.array(np.where(series != "", "spot", "futures"), pa.string())).append_column("source", pa.array(np.where(series != "", series, "binance-um"), pa.string())).replace_schema_metadata({"left_out": json.dumps(left, sort_keys=True), "stops": STOPS})


def whole_hours(end_ms, lock=None, *, test=None, border=eb.BORDER):
    """{coin: the decisions before end_ms with every minute of the hour before}: what comes after is not known at the decision."""
    test = test or period(end_ms, lock, border=border)
    whole = np.isfinite(test.bars["C"])
    return {symbol: at_[at_ < end_ms] for coin, symbol in enumerate(test.symbols) for at_ in [eb.T0 + (np.flatnonzero(whole[coin]) + 1) * eb.HOUR]}


def listed_hours(end_ms, lock, *, test=None, border):
    """Decision hours before end_ms with trading in the preceding 24 hours, as known then."""
    if test is None:
        eb.allowed(end_ms, lock, border)
        try:
            test = period(end_ms, lock, border=border)
        except (FileNotFoundError, ValueError):
            test = None
    root = store.ROOT if test is None else getattr(test, "root", None)
    symbols = set(test.symbols) if test is not None else set()
    made_up = getattr(test, "made_up", None)
    if root is not None and made_up is None:
        symbols.update(eb.symbols(end_ms, root))
        symbols.update(p.name.removeprefix(eb.SOURCE) for p in (Path(root) / "funding" / "event").glob(f"{eb.SOURCE}*") if p.is_dir())
    names = {symbol: i for i, symbol in enumerate(test.symbols)} if test is not None else {}
    alive = eb.alive_hours(test.bars) if names else None
    t0 = test.bars.get("t0", eb.T0) if test is not None else eb.T0
    size = max(0, -(-(int(end_ms) - t0) // eb.HOUR))

    def received(ts, known):
        first = np.maximum(0, -(-(np.maximum(ts + 1, known) - t0) // eb.HOUR))
        past = np.minimum(size, (ts + eb.DAY - t0) // eb.HOUR + 1)
        use = first < past
        events = np.zeros(size + 1, dtype=np.int32)
        np.add.at(events, first[use], 1)
        np.add.at(events, past[use], -1)
        return events[:-1].cumsum() > 0

    listed = {}
    for symbol in sorted(symbols - eb.SKIP):
        row = alive[names[symbol]][:size] if symbol in names else np.zeros(0, dtype=bool)
        if symbol not in names and root is not None and made_up is None:
            if (minutes := eb.minutes(symbol, end_ms, root, gaps=getattr(test, "left", None))) is not None:
                ts, traded = minutes[0], minutes[1][4] > 0
                known = minutes[4] if len(minutes) > 4 else ts + eb.M1
                row = received(ts[traded], known[traded])
        if made_up is not None:
            paid = made_up["funding"]
        elif root is not None:
            paid = eb.funding(symbol, end_ms, root, whole_minutes=False, gaps=getattr(test, "left", None))
        else:
            paid = None
        if paid is not None and len(paid[0]):
            ts = paid[0]
            known = paid[3] if len(paid) > 3 else ts
            paid_ok = np.isfinite(paid[1])
            funded = received(ts[paid_ok], known[paid_ok])
            funded[:len(row)] |= row
            row = funded
        listed[symbol] = t0 + np.flatnonzero(row) * eb.HOUR
    return listed


def closes(end_ms, lock=None, *, test=None, border=eb.BORDER):
    """(where the clock begins, {coin: its row}, [coin, hour] the closes before end_ms), NaN where an hour is not whole."""
    test = test or period(end_ms, lock, border=border)
    return test.bars.get("t0", eb.T0), {symbol: i for i, symbol in enumerate(test.symbols)}, test.bars["C"][:, :(end_ms - eb.T0) // eb.HOUR]


def hours_needed(lines):
    """How many hours of bars Demo has to give for these lines: what the longest rule looks back on, its bar before, and the month before for the lists."""
    from engine.strategies.catalog import BARS, number

    def back(node, size, params):
        """Hours before the close of a bar of `size` that this expression reads."""
        sub = lambda *parts, on=size: max((back(p, on, params) for p in parts), default=0)   # noqa: E731
        if isinstance(node, ast.Name):
            return 16 * 24 if node.id == "DATR" else size
        if not isinstance(node, ast.Call):
            return sub(*(p for p in ast.iter_child_nodes(node) if isinstance(p, ast.expr)))
        name, args = node.func.id, node.args
        n = lambda k: int(number(args[k], params))   # noqa: E731  a whole number of settings
        if name in ("bar", "of"):
            return sub(args[1], on=BARS[args[0].value]) + BARS[args[0].value] if name == "bar" else sub(args[1])
        if name in ("atr", "flow", "fund", "resid", "F"):
            return {"atr": lambda: (n(0) + 1) * size, "flow": lambda: n(0) * size, "fund": lambda: max(n(0), 1) * 24 + size, "resid": lambda: (max(n(0), n(1) if len(args) > 1 else 60) + 1) * size,
                    "F": lambda: size}[name]()
        if name in ("rank", "breadth"):
            return max(sub(args[0]), 63 * 24)
        if name == "on":
            return sub(*args) + 399 * size
        far = {"at_high": 2, "at_low": 2}.get(name, 1)
        if name in ("abs", "ln", "sqrt", "min", "max"):
            return sub(*args)
        return sub(*args[:far]) + {"ema": 2 * n(far) - 1, "rsi": 10 * n(far), "mean": n(far) - 1, "sd": n(far) - 1, "slope": n(far) - 1}.get(name, n(far)) * size
    most = 63 * 24
    for line in lines:
        spec, end = line["spec"], next(e for e in line["spec"]["exits"] if e["id"] == line["exit"])
        texts = [spec["long"], spec["short"], end.get("stop", spec["stop"]), *(end.get(k) for k in ("target", "trail", "leave_long", "leave_short"))]
        size, params = BARS[spec["bar"]], {**line["params"], "SIDE": 1}
        held = float(params.get(end["hold"], end["hold"])) if any(texts[4:]) else 0       # leaves() looks back to the entry
        most = max(most, *(back(ast.parse(str(t), mode="eval").body, size, params) + size + int(held) for t in texts if t is not None))
    return most


def _hour(bars, market, lines, decision_ms):
    """(World of the last hours, its market now, which coins are among the busiest now), made once an hour."""
    names = names_read([line["spec"] for line in lines])
    key = decision_ms, id(bars), frozenset(names)
    if _hour.kept is None or _hour.kept[0] != key:
        _hour.kept = None
        world, btc = World(bars, {name: market[name] for name in names}, threads=4), bars["C"][bars["symbols"].index("BTCUSDT")]
        closes = world.t0 + (np.arange(len(btc)) + 1) * eb.HOUR
        place = eb.market_minutes((closes[np.isfinite(btc)] - eb.M1, btc[np.isfinite(btc)]), decision_ms + eb.M1, world.t0)[-1]
        _hour.kept = key, (world, lessons.MARKETS[place] if place < len(lessons.MARKETS) else UNKNOWN, eb.lists(bars, eb.BUSY)[:, (decision_ms - world.t0) // eb.HOUR] != 0)
    return _hour.kept[1]


_hour.kept = None


def signal_cost(cal, symbol, minutes, side):
    """Return a refusal instead of manufacturing a cost when the day has no known turnover."""
    if minutes:
        one = fs.Costs(cal, symbol, minutes).side(len(minutes) - 1)
        if math.isfinite(one):
            slip = fs.real_bps(cal, "entry", symbol, f"{'long' if side > 0 else 'short'}|market")[0]
            return 2 * fs.taker_fee_bps(cal, symbol) + max(one, slip or 0.0) + one, None
    return None, fs.NO_VOLUME if fs.uses_starter(cal, symbol) else None


def fires(lines, bars, market, decision_ms, *, candles=None, cal=None):
    """The lines that fire at this whole hour, inside their scope, by the code of the backtest. The entry price is not known yet: stop and target are
    counted from the last close, their distances stand beside them. candles: {symbol: its minutes up to now} for the expected costs."""
    if not lines:
        return []
    world, place, busy = _hour(bars, market, lines, decision_ms)
    (rows, places), out = rows_of_lines(lines), []
    world.clear()
    for i, r in enumerate(rows):
        spec = {**r["spec"], "markets": "all"} if r["spec"].get("markets", "all") == "all" or place in r["spec"]["markets"] else None
        if spec:
            world.fire(spec, r["params"], r["exit"], i, decision_ms, decision_ms + 1)
    world.ready()
    for coin, symbol in enumerate(world.symbols):
        minutes = candles.get(symbol) if candles else None
        if minutes:
            minutes = [b for b in minutes if decision_ms - eb.DAY <= b["ts"] < decision_ms]
        day_usd = None
        if minutes:
            day_usd = 0.0
            for row in minutes:
                if (row.get("known_ms") or row.get("available_ms") or 0) <= decision_ms:
                    quote = row.get("usd")
                    amount = quote if quote is not None and math.isfinite(quote) else (row.get("vol") or 0) * row["c"]
                    if math.isfinite(amount):
                        day_usd += amount
        for e in world.entries(coin):
            for number, line in enumerate(lines):
                if places[number] != e["row"] or line["scope"]["market"] not in (MARKETS[0], place) or line["scope"]["coins"] == COINS[1] and not busy[coin]:
                    continue
                side, close = int(e["side"]), float(bars["C"][coin, (decision_ms - world.t0) // eb.HOUR - 1])
                if not 0 < e["stop"] <= 0.06 * close or not e["target"] > 0 or not e["trail"] > 0:
                    continue
                target, costs = None if np.isinf(e["target"]) else float(e["target"]), None
                refusal = None
                if candles is not None:
                    cal = cal or fs.load(outcomes.ROOT / "logs" / "training")
                    costs, refusal = signal_cost(cal, symbol, minutes, side)
                out.append({"symbol": symbol, "line": number, "side": side, "stop": close - side * float(e["stop"]), "target": None if target is None else close + side * target,
                            "stop_distance": float(e["stop"]), "stop_bps": float(e["stop"]) / close * 1e4, "target_distance": target, "until_ms": int(e["until_ms"]), "expected_cost_bps": costs, "day_usd": day_usd, **({"cost_refusal": refusal} if refusal else {}),
                            "market": place, "busy30": bool(busy[coin])})
    return out


def followed(lines, bars, market, minutes, first_ms, until_ms, *, cal=None):
    """What became of every signal of these lines in Demo's own numbers, as trades(every=True) tells it: decided in [first_ms, until_ms), whole days that are over.
    One that is still open, or whose minutes are not there yet, has no result. minutes: {symbol: (ts, cols, dollars, gone)}, asked for the coins that fired only,
    and "funding": {symbol: its payments}."""
    end, btc = -(-bars["hours"] // 24) * eb.DAY + bars["t0"], None
    if "BTCUSDT" in bars["symbols"]:      # without it no market is known, and only lines for all markets fire
        closes, there = bars["t0"] + (np.arange(bars["hours"]) + 1) * eb.HOUR, bars["C"][bars["symbols"].index("BTCUSDT")]
        btc = (closes[np.isfinite(there)] - eb.M1, there[np.isfinite(there)])
    names = names_read([line["spec"] for line in lines])
    test = Backtest(end, cal or fs.load(outcomes.ROOT / "logs" / "training"), minutes=minutes, bars={**bars, "btc": btc}, features={name: market[name] for name in names}, last=until_ms)
    return trades(lines, first_ms, until_ms, every=True, test=test, border=end, walk_from=first_ms)


def leaves(lines, held, bars, market, decision_ms):
    """Per open position why it leaves at this whole hour ("time", "own exit", "trail"), or None. held: symbol, line, side, entry_ms, entry_px."""
    out = []
    for p in held:
        world, _, _ = _hour(bars, market, lines, decision_ms)
        from engine.strategies.catalog import BARS

        line = lines[p["line"]]
        end, size, params = next(e for e in line["spec"]["exits"] if e["id"] == line["exit"]), BARS[line["spec"]["bar"]], {**line["params"], "SIDE": p["side"]}
        entered, why = p["entry_ms"] // eb.HOUR * eb.HOUR, None
        now, then = (int((ms - world.t0) // (size * eb.HOUR)) - 1 for ms in (decision_ms, entered))   # the bars that close at the latest and the first moment
        if decision_ms >= entered + int(float(params.get(end["hold"], end["hold"])) * eb.HOUR):
            why = "time"
        elif p["symbol"] in world.symbols and (decision_ms - world.t0) % (size * eb.HOUR) == 0 and now > then >= 0:
            coin = world.symbols.index(p["symbol"])
            one = lambda text: (lambda v: v[coin if len(v) > 1 else 0])(world.value(text, size, params))   # noqa: E731
            leave = end["leave_long" if p["side"] > 0 else "leave_short"]
            if leave is not None and one(leave)[now] == 1:
                why = "own exit"
            elif end["trail"] is not None:
                closes, far = one("C")[then + 1:now + 1], one(str(end["trail"]))[then]
                if np.isfinite(closes[-1]) and p["side"] * (p["side"] * np.nanmax(p["side"] * np.r_[p["entry_px"], closes]) - closes[-1]) >= far:
                    why = "trail"
        out.append(why)
    return out
