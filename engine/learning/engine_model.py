"""What the One Engine model learns from and how (B449, contract schema 7, CRITERIA B and C).

One row per approved line that fired, with every feature of the manifest and the realised result in bps after all costs as its target:
nothing is subtracted, so a loss is negative also when every other trade lost more. "No trade" is the row worth 0; it needs no fitting,
its value is known. The scan part learns from moments of the whole hourly grid, with and without a signal, what entering would have made.
"""
import calendar
import json
import math
import time
import zlib
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine.decisions.engine_policy import ACTION, COSTS, SIDE, as_demo, clears
from engine.learning.manifest import digest
from engine.market.hmm import NAMES as HMM_NAMES

HOUR_MS, DAY_MS = 3_600_000, 86_400_000
EMBARGO_MS = 15 * DAY_MS   # a trade runs 14 days at most; one more for its funding
FAILED = ("no data to its end", "no price in that minute", "the files of the coin cannot be read")   # the engine's words for a simulation that failed; its other refusals are the desk's own rules


def ms(year, month):
    return calendar.timegm((year, month, 1, 0, 0, 0)) * 1000


FIRST_COIN, START, BORDER, EXAM_END = ms(2014, 1), ms(2020, 1), ms(2025, 12), ms(2026, 12)   # the first round's borders: nobody moves them
FOLDS = [(ms(y, m), ms(y + (m == 7), 1 if m == 7 else 7)) for y in (2022, 2023, 2024) for m in (1, 7)] + [
    (ms(2025, 1), ms(2025, 7)), (ms(2025, 7), BORDER)]


def later(at_ms, months):
    """The first of a month, so many months further on (or back)."""
    day = time.gmtime(at_ms / 1000)
    count = day.tm_year * 12 + day.tm_mon - 1 + months
    return ms(count // 12, count % 12 + 1)


def folds_of(border):
    """CRITERIA E2: the folds move along with the border, month by month. For the first border they are FOLDS."""
    then, now = (time.gmtime(at / 1000) for at in (BORDER, border))
    moved = (now.tm_year - then.tm_year) * 12 + now.tm_mon - then.tm_mon
    return [(later(first, moved), later(last, moved)) for first, last in FOLDS]


# One recipe for both models, not tuned: slow, shallow and with many rows per leaf, because a trade's result is mostly noise.
RECIPE = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.5,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0, "seed": 7, "deterministic": True, "force_col_wise": True,
          "verbose": -1}
TREES, LEAST_ROWS, LEAST_ACCEPTED, LUCK, LUCK_WEEKS = 200, 400, 100, 0.05, 4
FIT_ROWS, ASK_ROWS = 600_000, 400_000   # about 0.9 and 0.6 GB of inputs at a time
WIN_CAP = 99   # CRITERIA-10 point 6: the percentile of the wins at which the second model's targets are cut
KEEP_ROWS = 1_000_000   # up to 1.5 GB of inputs in memory; more in a file
SCAN_EVERY, SCAN_EXIT, SCAN_STOP = 1, "hold_24h", 0.05
SCAN_HOURS = 24   # neighbouring outcomes can share this many hourly decisions per coin
SCAN_BATCH = 65_536
RULES, DEPTH = 10, 3
PERPETUAL = "perpetual"   # the coin table's column: 1 on futures, 0 on a dollar spot price before there were futures


class Unreadable(Exception):
    """A coin that was there can not be read any more. It stands in Features.wrong now, so the same step once more goes on without it."""


def without_unreadable(step):
    """step() again and again until no coin falls out under it. Each time at least one coin more is in the wrong of its Features, so it ends."""
    while True:
        try:
            return step()
        except Unreadable:
            pass


class Features:
    """The feature table, read coin by coin. names: every feature and every state column, in the order the model gets them. A coin that can not be
    read is tried once more, then it is out for good and named in wrong: also when only its hours, or only its inputs, failed."""

    def __init__(self, history, start_ms, end_ms, *, hmm=None):
        self.history, self.span = history, (start_ms, end_ms)
        self.hmm = hmm
        self.market, self.names, self.wrong, self.shared = None, None, {}, np.empty(0, np.int64)

    def safe(self, symbol):
        """coin(), or None for one that has no hours or can not be read (rule 13)."""
        return self._tried(symbol, lambda: self.coin(symbol))

    def _tried(self, symbol, read):
        for last in (False, True):
            if symbol in self.wrong:
                return None
            try:
                return read()
            except FileNotFoundError:   # it has no hours in these years: not born yet, or gone
                return None
            except (OSError, ValueError, KeyError) as error:   # pyarrow's own errors are among these
                if last:
                    self.wrong[symbol] = f"{type(error).__name__}: {error}"[:200]

    def hours(self, symbol):
        """Only the coin's own hours, for a first look that needs no feature: empty when it has none or can not be read."""
        def read():
            market, own = self.history([symbol], *self.span, columns=[PERPETUAL])
            self.shared = _columns(market, ("decision_ms",))[0]
            return _columns(own, ("symbol", "decision_ms"))[0]
        got = self._tried(symbol, read)
        return np.array([], np.int64) if got is None else got

    def market_hours(self):
        return self.market[0] if self.market is not None else self.shared

    def coin(self, symbol):
        market, coins = self.history([symbol], *self.span, **({} if self.market is None else {"market": False}))      # the table all coins share is read once
        if self.market is None:
            self.market = _columns(market, ("decision_ms",))
        own = _columns(coins, ("symbol", "decision_ms"))
        names = [*self.market[1], *own[1]]
        if self.names is None:
            self.names = names
        if names != self.names:
            raise ValueError("the feature table changed its columns between two coins")
        return own

    def several(self, symbols):
        """safe() of each, in their order, the next few beside each other. The first that can be read goes alone: it says which columns all of them must have."""
        symbols = iter(symbols)
        while self.names is None and (symbol := next(symbols, None)) is not None:
            yield self.safe(symbol)
        yield from ahead(self.safe, symbols)

    def rows(self, symbols, decision_ms, *, names=None, out=None, places=None):
        """(x, known): one row per moment; known is False where the table has no row for it. out, places: write into these rows of a wider table
        instead of making one. names: the columns the caller expects."""
        symbols, decision_ms = np.asarray(symbols), np.asarray(decision_ms, dtype=np.int64)
        known, places = np.zeros(len(symbols), dtype=bool), np.arange(len(symbols)) if places is None else places
        codes, which = np.unique(symbols.astype(str), return_inverse=True) if len(symbols) else ([], np.empty(0, int))
        order = np.argsort(which, kind="stable")
        edges = np.searchsorted(which[order], np.arange(len(codes) + 1))
        for number, got in enumerate(self.several(str(symbol) for symbol in codes)):
            if got is None:
                continue
            expected = [*self.names, *HMM_NAMES] if self.hmm is not None else self.names
            if names is not None and list(names) != expected:
                raise ValueError("the feature table changed its columns during the round")
            clock, _, own = got
            out = np.full((len(symbols), len(expected)), np.nan, dtype=np.float32) if out is None else out
            at = order[edges[number]:edges[number + 1]]
            here, there = _found(clock, decision_ms[at]), _found(self.market[0], decision_ms[at])
            ok, wide = (here >= 0) & (there >= 0), self.market[2].shape[1]
            out[places[at[ok]], :wide] = self.market[2][there[ok]]
            out[places[at[ok]], wide:wide + own.shape[1]] = own[here[ok]]
            if self.hmm is not None:
                hours, values = self.hmm
                hmm_at = _found(hours, decision_ms[at[ok]])
                present = hmm_at >= 0
                out[places[at[ok][present]], -len(HMM_NAMES):] = values[hmm_at[present]]
            known[at[ok]] = True
        width = len(self.names or ()) + (len(HMM_NAMES) if self.hmm is not None else 0)
        return (np.full((len(symbols), width), np.nan, np.float32) if out is None else out), known


def _columns(table, keys):
    names = [name for name in table.column_names if name not in keys]
    clock = table["decision_ms"].to_numpy()
    if len(clock) > 1 and not (np.diff(clock) > 0).all():
        raise ValueError("a feature table is not in order of time, or has a moment twice")
    values = (np.column_stack([table[name].to_numpy().astype(np.float32) for name in names]) if names
              else np.empty((len(clock), 0), np.float32))
    return clock, names, values


def _found(clock, wanted):
    if not len(clock):
        return np.full(len(wanted), -1)
    at = np.minimum(np.searchsorted(clock, wanted), len(clock) - 1)
    return np.where(clock[at] == wanted, at, -1)


KEY = ("strategy", "settings_id", "exit")


def years(start_ms, end_ms):
    """A span cut at every new year: the engine answers one year at a time, so its words never fill the memory."""
    out, at = [], start_ms
    while at < end_ms:
        after = min(end_ms, ms(time.gmtime(at / 1000).tm_year + 1, 1))
        out.append((at, after))
        at = after
    return out


KEPT = np.float32   # every number of a signal as the one table keeps it: costs, stop, dollars, result. Demo decides on the same
MONEY = ("gross_bps", "fees_bps", "spread_bps", "slippage_bps", "funding_bps", "mfe_bps", "mae_bps", "stop_bps", "day_usd")   # beside its result, for an account and the log


def joined(trades, features, asked, start_ms, end_ms, logged=()):
    """The one table a round learns from: every fire of every line asked for in [start_ms, end_ms), and under them the closed trades of the log.
    Only what a trade is, some 40 bytes a row; its inputs are read when a fit or an arm needs them (inputs). Lists are row numbers into it
    (listed), never copies. known_ms: when a result was known, the later of its exit and its last funding; of a failed one when that was seen; else endless. known: the feature
    table has that hour. failed: it fired, and nobody can say what it would have paid."""
    import pyarrow as pa
    import pyarrow.compute as pc

    coins, markets, reasons, parts, out_of_it, odd = {}, {}, {}, [], {}, {}
    for got in trades(asked, start_ms, end_ms, cut=years(start_ms, end_ms)) if asked else ():
        n = len(got)
        out_of_it.update(json.loads((got.schema.metadata or {}).get(b"left_out", b"{}")))   # the engine's own words: a coin or a rule it could not read
        odd = json.loads((got.schema.metadata or {}).get(b"odd", b"{}")) or odd      # and what it met that a clean store does not have: of the whole period
        number = lambda name, kind=KEPT: got[name].to_numpy(zero_copy_only=False).astype(kind)   # noqa: E731
        failed = pc.is_in(got["reason"], value_set=pa.array(FAILED, pa.string())).to_numpy(zero_copy_only=False).astype(bool)
        closed, told = (np.nan_to_num(number(name, float), nan=np.inf) for name in ("exit_ms", "known_ms"))
        told = np.where(np.isfinite(number("net_bps")), np.maximum(closed, told), np.where(failed, told, np.inf))   # of a failed one: when that was seen
        parts.append({"coin": _codes(got["symbol"], coins, np.int32), "market": _codes(got["market"], markets, np.int8), "busy30": got["busy30"].to_numpy(zero_copy_only=False).astype(bool),
                      "source": got["line"].to_numpy().astype(np.int32), "decision_ms": got["decision_ms"].to_numpy().astype(np.int64), "known_ms": told,
                      "side": number("side", np.int8), "entry_ms": number("entry_ms", np.int64), "exit_ms": number("exit_ms", np.int64), "logged": np.zeros(n, bool),
                      **{name: number(name) for name in ("net_bps", "expected_cost_bps", *MONEY)}, "reason": _codes(got["reason"], reasons, np.int8),
                      "failed": failed})
    more = list(logged)
    lines = {same_line(line): number for number, line in enumerate(asked)}
    of_line = lambda row, market: lines.get((*(row[name] for name in KEY), market, row["coins"]))   # noqa: E731
    place = [next((number for market in (row["market"], "all markets") if (number := of_line(row, market)) is not None), -1) for row in more]
    parts.append({"coin": _codes(pa.chunked_array([pa.array([row["symbol"] for row in more], pa.string())]), coins, np.int32),
                  "market": _codes(pa.chunked_array([pa.array([row["market"] for row in more], pa.string())]), markets, np.int8),
                  "busy30": np.array([row["busy30"] for row in more], bool), "source": np.array(place, np.int32),
                  "known_ms": np.array([row["received_ms"] for row in more], float), "reason": np.zeros(len(more), np.int8), **{name: np.full(len(more), np.nan, np.float32) for name in MONEY}, "logged": np.ones(len(more), bool), "failed": np.zeros(len(more), bool),
                  **{name: np.array([row[name] for row in more], kind) for name, kind in (("decision_ms", np.int64), ("entry_ms", np.int64), ("exit_ms", np.int64), ("side", np.int8), ("net_bps", np.float32), ("expected_cost_bps", np.float32))}})
    out = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    n = len(out["coin"]) - len(more)
    names = np.array(sorted(coins), dtype=object)   # by name: which list saw a coin first never decides the order in which a model is taught
    rank = np.empty(len(names), np.int32)
    rank[np.array([coins[name] for name in names], int)] = np.arange(len(names))
    out["coin"] = rank[out["coin"]]
    out["known"] = np.r_[_there(features, names, out["coin"][:n], out["decision_ms"][:n]), np.ones(len(more), bool)]
    out["replaced_ms"] = np.full(n + len(more), np.inf)   # simulated, but Demo really made this trade: from this moment on learning takes the real one
    stamp = lambda at: (out["decision_ms"][at] * 100_000 + out["coin"][at]) * 2 + (out["side"][at] > 0)   # noqa: E731
    name_of = lambda line: (*(line[name] for name in KEY), line["scope"]["coins"])   # noqa: E731
    for name in {name_of(asked[number]) for number in place if number >= 0}:   # the same fire: strategy, setting, exit, coins, side, coin, hour and market
        same = np.array([name_of(line) == name for line in asked] + [False])
        mine, real = np.flatnonzero(same[out["source"][:n]]), n + np.flatnonzero(same[out["source"][n:]])
        real = real[np.argsort(stamp(real))]
        at = _found(stamp(real), stamp(mine))
        mine, real = mine[at >= 0], real[at[at >= 0]]
        ok = out["market"][mine] == out["market"][real]
        out["replaced_ms"][mine[ok]] = out["known_ms"][real[ok]]
    return {**out, "coins": names, "markets": list(markets), "asked": list(asked), "features": features, "more": more, "simulated": n, "out_of_it": out_of_it, "odd": odd,
            "reasons": list(reasons)}


def _codes(column, known, kind):
    """A text column as numbers; known grows with every new word."""
    words = column.combine_chunks().dictionary_encode()
    words = words if hasattr(words, "indices") else words.combine_chunks()
    table = np.array([known.setdefault(word, len(known)) for word in words.dictionary.to_pylist()] or [0], dtype=kind)
    return table[words.indices.to_numpy(zero_copy_only=False).astype(np.int64)] if len(words) else np.empty(0, kind)


def _there(features, names, coin, decision_ms):
    """Which of these moments stand in the feature table."""
    out = np.zeros(len(coin), dtype=bool)
    order = np.argsort(coin, kind="stable")
    edges = np.searchsorted(coin[order], np.arange(len(names) + 1))
    for number, name in enumerate(names):
        at = order[edges[number]:edges[number + 1]]
        if len(at):
            own = features.hours(str(name))
            out[at] = (_found(own, decision_ms[at]) >= 0) & (_found(features.market_hours(), decision_ms[at]) >= 0) if len(own) else False      # an hour that the market's own table lost is lost, and only that hour
    return out


def same_line(line):
    """What makes a line one and the same on two lists."""
    return (*(line[name] for name in KEY), line["scope"]["market"], line["scope"]["coins"])


def placed(got, approved, off=()):
    """Per row of the joined table the line of a list it belongs to, -1: none. A row belongs to a list only through its own line: the same setting in another
    scope is another line. Where two lines of a list hold for one trade the narrower one keeps it, as the decision does. off: strategies the owner switched off."""
    from engine.decisions import approved as approvals

    exact = {same_line(line): place for place, line in enumerate(approved["lines"])}
    n, m = len(got["asked"]), len(got["markets"])
    own = np.array([exact.get(same_line(line), -1) for line in got["asked"]] + [-1], dtype=np.int64)
    holds = np.full((n + 1, max(m, 1), 2), -1, dtype=np.int64)   # the place in the list that takes this setting in this market, busy or not
    for number, line in enumerate(got["asked"]):
        for at, market in enumerate(got["markets"]):
            for busy in (0, 1):
                place = approvals.line_of(approved, {**{name: line[name] for name in KEY}, "off": off}, market, bool(busy))[0]
                holds[number, at, busy] = -1 if place is None or approved["lines"][place]["scope"]["coins"] != line["scope"]["coins"] else place
    places = holds[got["source"], got["market"], got["busy30"].astype(int)] if len(got["source"]) else np.empty(0, np.int64)
    places[~got["logged"] & (places != own[got["source"]])] = -1
    return places


def listed(got, approved, off=()):
    """A list as row numbers into the joined table, of the rows with a result to learn from: at (the rows), line (each one's place in the list) and what was left out."""
    places = placed(got, approved, off)
    mine = places >= 0
    fine = got["known"] & np.isfinite(got["net_bps"]) & np.isfinite(got["expected_cost_bps"]) & np.isfinite(got["known_ms"])
    at = np.flatnonzero(mine & fine)
    at = at[np.lexsort((places[at], got["coin"][at], got["decision_ms"][at]))]
    return {"got": got, "at": at, "line": places[at], "left_out": {
        "not approved": int((~mine & ~got["logged"]).sum()), "no features": int((mine & ~got["known"]).sum()), "no result or costs": int((mine & got["known"] & ~fine).sum())}}


def of(table, name, rows=None):
    """One column of a list's rows."""
    if name == "line":
        return table["line"] if rows is None else table["line"][rows]
    at = table["at"] if rows is None else table["at"][rows]
    if name in ("symbol", "market"):
        return np.asarray(table["got"]["coins" if name == "symbol" else "markets"], dtype=object)[table["got"]["coin" if name == "symbol" else name][at]]
    return table["got"][name][at]


def simulated(table, first_ms=None, last_ms=None):
    """The rows an arm or a fold is judged on: the engine's own trades, never the logged ones, decided inside [first_ms, last_ms)."""
    clock = of(table, "decision_ms")
    return np.flatnonzero(~of(table, "logged") & (clock >= (first_ms or 0)) & (clock < (last_ms or np.inf)))


def leans_on(booster, x, decision_ms):
    """How much the trade model uses each input: its share of all gain. rising: this input goes up with the clock over the rows it was taught
    (rank correlation above 0.9), so it can stand for the date instead of for the market."""
    from scipy.stats import rankdata

    gain, out = booster.feature_importance("gain"), []
    for number in np.argsort(-gain, kind="stable"):
        rising = False
        if number < x.shape[1] - len(ACTION):
            known = np.isfinite(column := x[:, number])
            if known.sum() > 2 and np.ptp(column[known]) > 0:
                rising = bool(np.corrcoef(rankdata(column[known]), rankdata(decision_ms[known]))[0, 1] > 0.9)
        if gain[number] or rising:
            out.append({"input": booster.feature_name()[number], "share": float(gain[number] / max(gain.sum(), 1e-12)), "rising": rising})
    return out


def known_before(table, border_ms, embargo_ms=EMBARGO_MS):
    """The rows to learn from: their result was fetched the embargo before the border. A simulated trade that Demo really made is left to the
    real one, once that one was known by then too."""
    until = border_ms - embargo_ms
    known = of(table, "known_ms")
    return np.flatnonzero((np.where(of(table, "logged"), known, followed(known)) < until) & (of(table, "replaced_ms") >= until))


def mark_of(table, rows, inputs):
    """A digest of what a fit on these rows is taught, and how. inputs: the feature table's own digest of its content."""
    import hashlib

    said = hashlib.blake2b(digest_size=16)
    said.update(json.dumps([inputs, RECIPE, TREES, FIT_ROWS]).encode())
    said.update("|".join(of(table, "symbol", rows).tolist()).encode())
    for name in ("decision_ms", "known_ms", "side", "line", "net_bps", "expected_cost_bps", "logged"):
        said.update(np.ascontiguousarray(of(table, name, rows)).tobytes())
    return said.hexdigest()


def sample(table, rows):
    """At most FIT_ROWS of these rows, spread evenly by coin, hour and line; every real trade of the log stays. The share follows from these rows
    alone, so what comes after a fold never changes what the fold was taught.
    shortcut: 200 small trees learn nothing more from more rows; a larger number when that is no longer so."""
    if len(rows) <= FIT_ROWS:
        return rows
    got, at = table["got"], table["at"][rows]
    crc = np.array([zlib.crc32(str(name).encode()) for name in got["coins"]], dtype=np.uint64)
    mix = crc[got["coin"][at]] + (got["decision_ms"][at] // HOUR_MS).astype(np.uint64) * np.uint64(2_654_435_761) + table["line"][rows].astype(np.uint64) * np.uint64(40_503)
    mix = (mix ^ (mix >> np.uint64(15))) * np.uint64(2_246_822_519) >> np.uint64(13)
    return rows[(mix % np.uint64(math.ceil(len(rows) / FIT_ROWS)) == 0) | got["logged"][at]]


def first_days(x, decision_ms, names, feed_of):
    """{input group: the first day on which one of its numbers really stood in a row the model learned from}."""
    out = {}
    for number, name in enumerate(names):
        known = np.isfinite(x[:, number]) if name in feed_of else np.zeros(1, bool)
        if known.any():
            at = int(decision_ms[known].min())
            out[feed_of[name]] = min(at, out.get(feed_of[name], at))
    return {feed: None if feed not in out else time.strftime("%Y-%m-%d", time.gmtime(out[feed] / 1000)) for feed in sorted(set(feed_of.values()))}


def inputs(table, rows, names, lone=None):
    """The model's inputs of these rows, float32, read from the feature table now. lone: as Demo would have them."""
    got, at = table["got"], table["at"][rows]
    out = np.full((len(rows), len(names) + len(ACTION)), np.nan, dtype=np.float32)
    own = np.flatnonzero(~got["logged"][at])
    if len(own):
        out[own, :len(names)] = _simulated_inputs(got, at[own], names)
    for row in np.flatnonzero(got["logged"][at]):
        kept = got["more"][at[row] - got["simulated"]]["features"]
        out[row, :len(names)] = [np.nan if kept.get(name) is None else kept[name] for name in names]
    if lone:
        out[:, :len(names)] = as_demo(out[:, :len(names)], list(names), lone)
    for place, name in enumerate(("line", "side", "expected_cost_bps")):
        out[:, len(names) + place] = of(table, name, rows)
    return out


def _simulated_inputs(got, at, names):
    """The features of these simulated rows. Every coin is read once for the whole table; its rows stand together, in memory or, past KEEP_ROWS, in a file that goes with
    its last reader: dozens of fits and their questions ask for the same rows again and again, and reading all coins takes minutes."""
    if "x" not in got:
        rows = np.flatnonzero(got["known"][:got["simulated"]])
        rows = rows[np.argsort(got["coin"][rows], kind="stable")]
        x = kept_rows(len(rows), len(names))
        x, known = got["features"].rows(got["coins"][got["coin"][rows]], got["decision_ms"][rows], names=names, out=x)
        if not known.all():   # these hours were there when the table was made: never a blank row in their place
            for coin in set(got["coins"][got["coin"][rows[~known]]]):
                got["features"].wrong.setdefault(str(coin), "its hours can not be read any more")
            raise Unreadable
        got["x"], got["place"] = x, np.full(got["simulated"], -1)
        got["place"][rows] = np.arange(len(rows))
    return got["x"][got["place"][at]]


def kept_rows(count, width):
    """An empty table of inputs."""
    if count <= KEEP_ROWS or not width:
        return np.full((count, width), np.nan, dtype=np.float32)
    from engine.learning import outcomes
    import tempfile

    folder = outcomes.ROOT / "logs" / "training"
    with tempfile.TemporaryFile(prefix="inputs-", dir=folder if folder.is_dir() else None) as file:
        return np.memmap(file, dtype=np.float32, mode="w+", shape=(count, width))   # the map keeps the file


def fit(x, y, names, *, categorical=(), threads=4):
    import lightgbm as lgb

    return lgb.train({**RECIPE, "num_threads": threads}, lgb.Dataset(x, y, feature_name=list(names), categorical_feature=list(categorical)),
                     num_boost_round=TREES)


def capped(net):
    """A copy of these results with the exceptional wins cut at the WIN_CAP percentile of the wins. Every loss stays; without a win nothing is cut."""
    wins = net[net > 0]
    return np.minimum(net, np.percentile(wins, WIN_CAP)).astype(net.dtype) if len(wins) else net.copy()


def fit_trades(table, names, border_ms, *, threads=4, embargo_ms=EMBARGO_MS, tell=None, cap=False):
    """The trade model on what was known at the border, or None with fewer than LEAST_ROWS rows. tell: called with (the model, the rows it was
    taught, their inputs) while they are in memory. cap: taught with its exceptional wins cut; what it is judged on stays the real result."""
    known = known_before(table, border_ms, embargo_ms)
    if len(known) < LEAST_ROWS:
        return None
    rows = sample(table, known)
    x, net = inputs(table, rows, names), of(table, "net_bps", rows)
    booster = fit(x, capped(net) if cap else net, [*names, *ACTION], categorical=("action_line",), threads=threads)
    if tell:
        tell(booster, rows, x, len(known))
    return booster


def ask(booster, table, rows, names, lone, *, threads=4):
    """What the model says of these rows, coin by coin in parts that fit in memory."""
    out = np.empty(len(rows))
    order = np.argsort(table["got"]["coin"][table["at"][rows]], kind="stable")
    for start in range(0, len(rows), ASK_ROWS):
        part = order[start:start + ASK_ROWS]
        out[part] = booster.predict(inputs(table, rows[part], names, lone), num_threads=threads)
    return out


def best_per_moment(symbols, decision_ms, scores):
    """The one action of each moment: the highest score, the first line when equal."""
    symbols = np.unique(symbols, return_inverse=True)[1] if len(symbols) and symbols.dtype.kind in "OU" else symbols
    order = np.lexsort((np.arange(len(scores)), -scores, decision_ms, symbols))
    first = np.ones(len(order), dtype=bool)
    first[1:] = (symbols[order][1:] != symbols[order][:-1]) | (decision_ms[order][1:] != decision_ms[order][:-1])
    return np.sort(order[first])


def scored(got, approved, off, booster, names, lone, first_ms, last_ms, *, threads=4):
    """Every signal of a list decided inside [first_ms, last_ms), in order of time, coin and place on the list, with or without a result: {at, line, said}. said: what the
    model expects of it in net bps with the inputs Demo would have; NaN without inputs or without a model."""
    places, clock = placed(got, approved, off), got["decision_ms"]
    at = np.flatnonzero((places >= 0) & ~got["logged"] & (clock >= first_ms) & (clock < last_ms))
    at = at[np.lexsort((places[at], got["coin"][at], clock[at]))]
    table, said = {"got": got, "at": at, "line": places[at]}, np.full(len(at), np.nan)
    ready = np.flatnonzero(got["known"][at] & np.isfinite(got["expected_cost_bps"][at]))
    if booster is not None and len(ready):
        said[ready] = ask(booster, table, ready, names, lone, threads=threads)
    return {**table, "said": said}


def walk_forward(got, lists, names, folds, *, lone=None, off=(), threads=4, check=lambda: None, cap=False):
    """CRITERIA C: per fold the lines that would have been chosen then (lists, in the order of folds), taught on what was known before the fold
    and asked with the inputs Demo would have. One fold at a time over the one table. Returns the part of each (engine_adaptive), with its model."""
    out = []
    for approved, (first, last) in zip(lists, folds, strict=True):
        check()
        booster = fit_trades(listed(got, approved, off), names, first, threads=threads, cap=cap) if approved["lines"] else None
        out.append({**scored(got, approved, off, booster, names, lone, first, last, threads=threads), "booster": booster, "approved": approved, "from_ms": first, "to_ms": last, "border_ms": first})
    return out


def judged(part, border_ms, may=None):
    """What the threshold is chosen on: the scored signals decided 15 days before a border. One whose result was not fetched by then stays, without its result: the
    choice between the lines of a moment never knows which of them had one. may: which of them their line could trade at that moment; the others count as not said."""
    got, at, said = part["got"], part["at"], part["said"] if may is None else np.where(may, part["said"], np.nan)
    use = np.isfinite(said) & (got["decision_ms"][at] < border_ms - EMBARGO_MS)
    at = at[use]
    return {"symbol": got["coins"][got["coin"][at]].astype(str), **{name: got[name][at] for name in ("decision_ms", "expected_cost_bps")}, "said": said[use],
            "net_bps": np.where(followed(got["known_ms"][at]) < border_ms, got["net_bps"][at], np.nan)}


def together(parts):
    """The rows of several of them, one after the other."""
    empty = {"symbol": np.empty(0, "U1"), "decision_ms": np.empty(0, np.int64), "net_bps": np.empty(0, np.float32), "expected_cost_bps": np.empty(0, np.float32), "said": np.empty(0)}
    return {name: np.concatenate([empty[name], *(part[name] for part in parts)]) for name in empty}


def followed(known_ms):
    """When a result was fetched (evidence.followed); endless stays endless."""
    from engine.decisions import evidence

    known_ms = np.asarray(known_ms, dtype=float)
    there = np.isfinite(known_ms)
    return np.where(there, evidence.followed(np.where(there, known_ms, 0)), np.inf)


def _luck(y, ms, cut, score, best, draws=1000):
    """How often results without any edge give a threshold with at least this total. Every result keeps its own score; whole blocks of four
    neighbouring weeks are drawn with replacement, however full a week is, so all coins of a moment and trades that overlap stay together.
    Without an edge: what a cut really made is taken off again, except where that was a clear loss (Hansen, 2005: more than about two of its
    own standard deviations), so a cut that only loses never helps. The search is the real one: every positive cut, and in each draw the same least number."""
    week = (ms - ms.min()) // (7 * DAY_MS)
    weeks, allowed = int(week.max()) + 1, np.flatnonzero(cut & (score > 0))
    if weeks < 2 * LUCK_WEEKS:   # less than two blocks: nothing to draw from, so nothing is proven
        return 1.0
    rng, times = np.random.default_rng(449), np.zeros((draws, weeks))
    for number in range(draws):
        starts = rng.integers(weeks, size=-(-weeks // LUCK_WEEKS))
        np.add.at(times[number], ((starts[:, None] + np.arange(LUCK_WEEKS)) % weeks).ravel()[:weeks], 1)
    if not len(allowed):
        return 1.0
    from engine.backtest.engine import library

    y, week, allowed = y[:allowed[-1] + 1].copy(), week[:allowed[-1] + 1].astype(np.int64), allowed.astype(np.int64)      # beyond the last cut nothing is asked
    found = library().luck_v1(y.ctypes.data, week.ctypes.data, len(y), times.ctypes.data, draws, weeks, allowed.ctypes.data, len(allowed), LEAST_ACCEPTED, best, 2 * math.log(math.log(max(weeks, 16))), 8)
    if found < 0:
        raise RuntimeError("the engine stopped on the luck check")
    return found / draws


def threshold(table, said):
    """CRITERIA C: the entry threshold with the best total net result over the folds, at least 100 accepted trades and a positive result;
    None: the model abstains. "No trade" is worth 0, so no threshold is below it. The thresholds tried are the scores themselves. When more
    than LUCK of the draws without an edge find as much, the fixed threshold COSTS takes its place, if that one has 100 trades and a profit."""
    scored = np.flatnonzero(np.isfinite(said))
    result = {"threshold_bps": None, "judged": 0, "accepted": 0, "net_bps": 0.0, "take_all_net_bps": 0.0, "luck": None, "searched_bps": None}
    if not len(scored):
        return result
    chosen = lambda some: (best := some[best_per_moment(table["symbol"][some], table["decision_ms"][some], said[some])])[np.isfinite(table["net_bps"][best])]   # noqa: E731  first the choice, then whether it has a result
    best = chosen(scored)
    if not len(best):
        return result
    order = best[np.argsort(-said[best], kind="stable")]
    y = table["net_bps"][order].astype(np.float64)
    score, total, count = said[order], np.cumsum(y), np.arange(1, len(order) + 1)
    cut = np.append(score[1:] < score[:-1], True)   # equal scores are accepted together
    ok = np.flatnonzero(cut & (count >= LEAST_ACCEPTED) & (total > 0) & (score > 0))
    result.update(judged=len(order), take_all_net_bps=float(total[-1]))
    if len(ok):
        at = ok[np.argmax(total[ok])]
        below = score[at + 1] if at + 1 < len(score) else 0.0
        found, luck = float(max(0.0, below)), _luck(y, table["decision_ms"][order], cut, score, total[at])
        result.update(luck=luck, searched_bps=found)
        if luck <= LUCK:
            result.update(threshold_bps=found, accepted=int(count[at]), net_bps=float(total[at]))
        else:
            fixed = scored[clears(COSTS, said[scored], table["expected_cost_bps"][scored])]   # each signal on its own first, then one a coin and moment
            fixed = table["net_bps"][chosen(fixed)].astype(np.float64)
            if len(fixed) >= LEAST_ACCEPTED and fixed.sum() > 0:
                result.update(threshold_bps=COSTS, accepted=len(fixed), net_bps=float(fixed.sum()))
    return result


# --- the scan ------------------------------------------------------------------------------------------------------------------------

def per_year(decision_ms, spot):
    """{year: {spot moments, futures moments}}."""
    years = decision_ms.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    return {str(year): {"spot": int((spot & (years == year)).sum()), "futures": int((~spot & (years == year)).sum())} for year in np.unique(years)}


def grid_hours(symbol, clock, start_ms, end_ms, every):
    hours = (clock >= start_ms) & (clock < end_ms) & (clock % HOUR_MS == 0)
    if every != 1:
        hours &= (clock // HOUR_MS + zlib.crc32(symbol.encode())) % every == 0
    return hours


def grid(symbols, clock_of, start_ms, end_ms, every=SCAN_EVERY):
    """Every whole hour with or without a signal. The old staggered grid can still be reproduced with every=17."""
    found = [(symbol, clock[grid_hours(symbol, clock, start_ms, end_ms, every)]) for symbol in symbols for clock in (clock_of(symbol),)]
    return (np.concatenate([np.full(len(clock), symbol, dtype=object) for symbol, clock in found] or [np.array([], object)]),
            np.concatenate([clock for _, clock in found] or [np.array([], np.int64)]).astype(np.int64))


def scan_table(moments, features, symbols, decision_ms, *, prepared=None):
    """What the plain trade made after costs at every moment: both sides on futures, and before a coin had them the long side on its dollar
    spot price (CRITERIA E4). moments: the Rust engine's call. The input PERPETUAL says which of the two a row is."""
    import pyarrow as pa

    if prepared is None:
        x, known = features.rows(symbols, decision_ms)
        futures = x[:, features.names.index(PERPETUAL)] == 1 if features.names else np.zeros(len(x), bool)
    else:
        x, known, futures = prepared
    net, closed, told = (np.full((2, len(symbols)), np.nan) for _ in range(3))
    why = np.where(known, "", "no features").astype(object)
    why[known & futures & (decision_ms < START)] = "futures before 2020"
    for rows, sides, spot in ((np.flatnonzero(known & futures & (decision_ms >= START)), (1, -1), False), (np.flatnonzero(known & ~futures), (1,), True)):
        if not len(rows):
            continue
        n = len(rows)
        got = moments(pa.table({"symbol": pa.array(np.tile(symbols[rows], len(sides)), pa.string()), "decision_ms": np.tile(decision_ms[rows], len(sides)),
                                "side": np.repeat(np.array(sides, np.int8), n)}), SCAN_EXIT, SCAN_STOP, spot=spot)
        why[rows] = got["reason"].to_numpy(zero_copy_only=False)[:n]   # of the long side; counted below only where no side has a result
        for number in range(len(sides)):
            for out, name in ((net, "net_bps"), (closed, "exit_ms"), (told, "known_ms")):
                out[number, rows] = got[name].to_numpy(zero_copy_only=False).astype(float)[number * n:(number + 1) * n]
    done, closed = np.isfinite(net) & np.isfinite(closed) & np.isfinite(told), np.maximum(closed, told)
    net[~done], closed[~done] = np.nan, np.inf
    keep = done.any(axis=0)
    reasons, counts = np.unique(why[~keep].astype(str), return_counts=True)
    return {"x": x if keep.all() else x[keep], "net": net[:, keep], "known_ms": closed[:, keep], "decision_ms": decision_ms[keep],
            "symbol": symbols[keep], "left_out": {reason or "no reason given": int(count) for reason, count in zip(reasons, counts)}}


def ahead(work, items, many=2):
    """work(item) of every item, in their order; the next few are made on other threads while the caller is busy with one."""
    with ThreadPoolExecutor(many) as pool:
        made = deque()
        try:
            for item in items:
                made.append(pool.submit(work, item))
                if len(made) > many:
                    yield made.popleft().result()
            pool.shutdown(wait=False)   # its threads go with the last item, also when nobody asks on
            while made:
                yield made.popleft().result()
        finally:
            for one in made:
                one.cancel()


def scan_parts(moments, features, symbols, border, every, check):
    """Keep the coin inputs beside the outcomes and bound each call to the outcome engine."""
    def joined():
        for symbol, got in zip(symbols, features.several(symbols)):
            check()
            if got is None:
                features.wrong.setdefault(symbol, "no readable feature table before the scan border")
                continue
            clock, _, own = got
            rows = grid_hours(symbol, clock, FIRST_COIN, border, every)
            clock = clock[rows]
            at = _found(features.market[0], clock)
            if len(clock):
                yield np.full(len(clock), symbol, dtype=object), clock, own[rows], at

    def simulate(batch):
        coin, clock, x, at = map(np.concatenate, zip(*batch))
        shared = features.market[2]
        column = features.names.index(PERPETUAL) - shared.shape[1]
        if column >= 0:
            futures = x[:, column] == 1
        else:
            futures = shared[at, column] == 1 if len(shared) else np.zeros(len(x), bool)
        return len(clock), scan_table(moments, features, coin, clock, prepared=(x, at >= 0, futures))

    batch, count = [], 0
    for coin in joined():
        if batch and count + len(coin[0]) > SCAN_BATCH:
            yield simulate(batch)
            batch, count = [], 0
        batch.append(coin)
        count += len(coin[0])
    if batch:
        yield simulate(batch)


class ScanInputs:
    """Read one staged part at a time, including old column-major parts on resume."""

    def __init__(self, ends, paths, width, *, shared=None, decisions=None):
        self.ends, self.paths, self.shape = np.asarray(ends), paths, (ends[-1], width)
        self.start = np.r_[0, self.ends[:-1]]
        self.shared, self.shared_at, self.shared_width = None, None, 0
        if shared is not None:
            clock, self.shared = shared
            self.shared_at = np.searchsorted(clock, decisions).astype(np.int32)
            self.shared_width = self.shared.shape[1]

    def open(self, part):
        return np.load(self.paths[part], mmap_mode="r")   # a map of its own for each reader: several threads read at a time

    def take(self, part, rows):
        values = self.open(part)
        own = values[rows] if values.flags.c_contiguous else np.take(values.T, rows, axis=1).T
        if not self.shared_width:
            return own
        block = np.empty((len(rows), self.shape[1]), dtype=np.float32)
        block[:, :self.shared_width] = self.shared[self.shared_at[self.start[part] + rows]]
        block[:, self.shared_width:] = own
        return block

    def parts(self, rows):
        edges = np.searchsorted(rows, self.ends)
        for part, (lo, hi) in enumerate(zip(np.r_[0, edges[:-1]], edges)):
            if hi > lo:
                yield part, lo, hi

    def columns(self, rows, columns, check=lambda: None):
        out, columns = np.empty((len(columns), len(rows)), dtype=np.float32), np.asarray(columns, dtype=np.int64)
        market, own = np.flatnonzero(columns < self.shared_width), np.flatnonzero(columns >= self.shared_width)
        for part, lo, hi in self.parts(rows):   # each row is visited once for all its columns: it is the row that is slow to reach
            check()
            if len(market):
                out[market, lo:hi] = self.shared[np.ix_(self.shared_at[rows[lo:hi]], columns[market])].T
            if len(own):
                out[own, lo:hi] = self.open(part)[np.ix_(rows[lo:hi] - self.start[part], columns[own] - self.shared_width)].T
        return out

    def __getitem__(self, key):
        rows, column = key
        if isinstance(rows, slice):
            rows = np.arange(*rows.indices(self.shape[0]))
        if column < 0:
            column += self.shape[1]
        if not 0 <= column < self.shape[1]:
            raise IndexError("scan column out of range")
        return self.columns(rows, [column])[0]


def stage_scan(moments, history, symbols, border, folder, feed_of, *, every=SCAN_EVERY, check=lambda: None):
    """Keep outcomes and times in memory, and keep the exact float32 features on disk until the scan is sealed."""
    clocks, known, net, paths, ends = [], [], [], [], []
    count, results, spot = 0, 0, 0
    years, first, left = {}, {}, Counter()
    for size, part in scan_parts(moments, history, symbols, border, every, check):
        count += size
        left.update(part["left_out"])
        x, clock = part["x"], part["decision_ms"]
        if not len(clock):
            continue
        market_clock, _, shared_values = history.market
        wide = shared_values.shape[1]
        at = np.searchsorted(market_clock, clock)
        perpetual = history.names.index(PERPETUAL)
        is_spot = (shared_values[at, perpetual] if perpetual < wide else x[:, perpetual - wide]) != 1
        spot += int(is_spot.sum())
        for year, by_kind in per_year(clock, is_spot).items():
            years.setdefault(year, Counter()).update(by_kind)
        taught = (followed(part["known_ms"]) < border - EMBARGO_MS).any(axis=0)
        earliest = int(clock[taught].min()) if taught.any() else math.inf
        for feature, name in enumerate(history.names):
            if name in feed_of and earliest < first.get(feed_of[name], math.inf):
                feed = feed_of[name]
                column = shared_values[at, feature] if feature < wide else x[:, feature - wide]
                present = taught & np.isfinite(column)
                if present.any():
                    day = int(clock[present].min())
                    first[feed] = min(first.get(feed, day), day)
        check()
        path = folder / f"{len(paths)}.npy"
        np.save(path, x, allow_pickle=False)
        paths.append(path)
        results += len(clock)
        ends.append(results)
        clocks.append(clock)
        known.append(part["known_ms"])
        net.append(part["net"])
    if history.names is None:
        raise ValueError(f"not one coin of the feature table can be read: {history.wrong or 'it is empty'}"[:500])
    decisions = np.concatenate(clocks) if clocks else np.empty(0, np.int64)
    shared = None
    if paths and history.market[2].shape[1]:
        shared = history.market[0], history.market[2]
        np.savez(folder / "market.npz", clock=shared[0], values=shared[1])
    table = {"x": ScanInputs(ends, paths, len(history.names), shared=shared, decisions=decisions) if paths else np.empty((0, len(history.names)), np.float32),
             "net": np.concatenate(net, axis=1) if net else np.empty((2, 0)), "every": every, "decision_ms": decisions,
             "known_ms": np.concatenate(known, axis=1) if known else np.empty((2, 0))}
    info = {"moments": count, "with_result": results, "on_spot": spot, "per_year": years, "left_out": dict(left),
            "coins_left_out": history.wrong, "features": history.names,
            "first_days": {feed: time.strftime("%Y-%m-%d", time.gmtime(first[feed] / 1000)) if feed in first else None
                           for feed in sorted(set(feed_of.values()))}}
    return table, info


def scan_dataset(x, groups, names, params, check):
    """The bins are learned from these rows only. A fold never sees the distribution of a later hour."""
    import lightgbm as lgb

    class Rows(lgb.Sequence):
        batch_size = 8_192

        def __init__(self, rows, side, part=None):
            self.rows, self.side, self.part = rows, side, part

        def __len__(self):
            return len(self.rows)

        def take(self, index, dtype):
            check()
            rows = self.rows[index]
            block = x[rows] if self.part is None else x.take(self.part, rows)
            if self.side is None:
                return np.asarray(block, dtype=dtype, order="C")
            out = np.empty((len(rows), x.shape[1] + 1), dtype=dtype)
            out[:, :-1], out[:, -1] = block, self.side
            return out

        def __getitem__(self, index):
            if isinstance(index, slice):   # LightGBM asks for the blocks of all sequences one after the other
                block, asked = next(blocks)
                if asked != (self, index):
                    raise RuntimeError("LightGBM asked for its rows in another order")
                return block
            return self.take([index], np.float64)[0]

    class Dataset(lgb.Dataset):
        def _Dataset__sample(self, *, seqs, total_nrow):
            # LightGBM 4.7's Sequence sample, gathered in blocks into contiguous double columns.
            indices = self._create_sample_indices(total_nrow=total_nrow)
            sampled = np.empty((len(names), len(indices)), dtype=np.float64)
            start = left = 0
            for seq in seqs:
                end = start + len(seq)
                right = indices.searchsorted(end)
                if right > left:
                    sampled[:, left:right] = seq.take(indices[left:right] - start, np.float64).T
                start, left = end, right

            values, positions = [], []
            offsets = np.arange(len(indices), dtype=np.int32)
            for column in sampled:
                keep = (np.abs(column) > lgb.basic.ZERO_THRESHOLD) | np.isnan(column)
                values.append(column[keep])
                positions.append(offsets[keep])
            return values, positions

        def get_params(self):
            return {**super().get_params(), "num_threads": params["num_threads"]}

    sequences = []
    for rows, side in groups:
        if isinstance(x, ScanInputs):
            sequences.extend(Rows(rows[lo:hi] - x.start[part], side, part) for part, lo, hi in x.parts(rows))
        elif len(rows):
            sequences.append(Rows(rows, side))
    every = ((one, slice(start, min(start + one.batch_size, len(one)))) for one in sequences for start in range(0, len(one), one.batch_size))
    blocks = ahead(lambda asked: (asked[0].take(asked[1], np.float32), asked), every)
    return Dataset(sequences, feature_name=list(names), params=params)


def scan_known(table, border_ms):
    """The rows of each side whose own result was fetched the embargo before the border: a long and a short of one moment do not end together."""
    return [np.flatnonzero(followed(known) < border_ms - EMBARGO_MS) for known in table["known_ms"]]


def fit_scan(table, names, border_ms, *, threads=4, check=lambda: None):
    import lightgbm as lgb

    mine = scan_known(table, border_ms)
    hourly = table.get("every") == 1
    overlap = SCAN_HOURS if hourly else 1
    if max(map(len, mine)) < LEAST_ROWS * overlap:
        return None
    params = {**RECIPE, "num_threads": threads, "min_data_in_leaf": RECIPE["min_data_in_leaf"] * (2 * overlap if hourly else 1)}
    callbacks = [lambda _: check()]
    if hourly:
        params.update(max_bin=63, bin_construct_sample_cnt=65_536, use_quantized_grad=True, feature_fraction=1.0, bagging_fraction=1.0)
        # Every hour and input contributes to the first tree. Later trees use smaller bags of the overlapping rows.
        callbacks.append(lgb.reset_parameter(bagging_fraction=lambda n: 0.125 if n else 1.0,
                                             feature_fraction=lambda n: RECIPE["feature_fraction"] if n else 1.0))
    data = scan_dataset(table["x"], zip(mine, (1, -1)), [*names, SIDE], params, check)
    data.set_label(np.concatenate([table["net"][number, part] for number, part in enumerate(mine)]))
    return lgb.train(params, data, num_boost_round=TREES, callbacks=callbacks)


def scan_rules(table, names, border_ms, *, threads=4, check=lambda: None):
    """At most RULES patterns, seen only in trades closed before the border: the leaves of one small tree per side, learned on two of
    every three blocks of four weeks and kept when they earned again in the third. Blocks, not first years and last years: a feed that was
    born late (the ETF flows, 2024) must be in both."""
    import lightgbm as lgb

    every = table.get("every", 17)
    hourly = every == 1
    overlap = SCAN_HOURS if hourly else 1
    found, taught = [], {}
    data = data_rows = None
    for number, (side, rows) in enumerate(zip((1, -1), scan_known(table, border_ms))):
        block, closes = ((moments - FIRST_COIN) // (28 * DAY_MS) for moments in (table["decision_ms"][rows], table["known_ms"][number, rows]))
        whole = block == closes   # a trade over the edge of two blocks would be in both
        older, newer = rows[whole & (block % 3 != 2)], rows[whole & (block % 3 == 2)]
        taught[side] = older
        if len(older) < LEAST_ROWS * overlap or not len(newer):
            continue
        params = {**RECIPE, "learning_rate": 1.0, "num_leaves": 2 ** DEPTH, "max_depth": DEPTH, "min_data_in_leaf": max(LEAST_ROWS // 4 * overlap, len(older) // 100),
                  "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0, "num_threads": threads}
        if hourly:
            params.update(max_bin=63, bin_construct_sample_cnt=65_536)
        if data is None or not np.array_equal(data_rows, older):
            data = None
            data = scan_dataset(table["x"], [(older, None)], names, params, check)
        tree = lgb.train(params, data.set_label(table["net"][number, older]), num_boost_round=1)
        leaves = _leaves(tree.dump_model()["tree_info"][0]["tree_structure"], names)
        del tree
        data_rows = older
        if number == 1:
            data = None
        # A pattern of coins without futures can not be traded.
        leaves = [leaf for leaf in leaves if not any(name == PERPETUAL and way == "<=" for name, way, _ in leaf)]
        masks = (_where(table["x"], names, leaves, rows, check) for rows in (older, newer))
        before, after = masks
        net_before, net_after = table["net"][number, older], table["net"][number, newer]
        for conditions in leaves:
            check()
            first, again = before[conditions[0]].copy(), after[conditions[0]].copy()
            for condition in conditions[1:]:
                first &= before[condition]
                again &= after[condition]
            nets = net_before[first], net_after[again]
            clock = table["decision_ms"][newer[again]]
            days = len(np.unique(clock // DAY_MS))
            if len(nets[0]) and days >= 20 and nets[0].mean() > 0 and nets[1].mean() > 0:
                if hourly:
                    _, group = np.unique((clock - FIRST_COIN) // (28 * DAY_MS), return_inverse=True)
                    sizes = np.bincount(group)
                    if len(sizes) < 2:
                        continue
                    # Keep all hourly results, but count whole validation blocks as the independent observations.
                    error = np.linalg.norm(np.bincount(group, weights=nets[1] - nets[1].mean())) * math.sqrt(len(sizes) / (len(sizes) - 1)) / sizes.sum()
                else:
                    error = nets[1].std() / math.sqrt(days)
                low = nets[1].mean() - error
                if not hourly or low > 0:
                    found.append((low, side, conditions))
        del before, after
    found.sort(key=lambda row: (-row[0], row[1], str(row[2])))
    chosen = found[:RULES]
    x = table["x"]
    used = sorted({name for _, _, conditions in chosen for name, _, _ in conditions})
    sorted_columns = {side: {name: np.sort(col[np.isfinite(col)]) for name, col in zip(used, _scan_columns(x, names, used, rows, check))} for side, rows in taught.items()}
    return [as_rule(side, conditions, x, names, taught[side], sorted_columns=sorted_columns[side]) for _, side, conditions in chosen]


def _leaves(node, names, path=()):
    if "split_feature" not in node:
        return [path] if path else []
    name, cut = names[node["split_feature"]], float(node["threshold"])
    return (_leaves(node["left_child"], names, (*path, (name, "<=", cut))) + _leaves(node["right_child"], names, (*path, (name, ">", cut))))


def _scan_columns(x, names, used, rows, check):
    indices = [names.index(name) for name in used]
    if isinstance(x, ScanInputs):
        return x.columns(rows, indices, check) if indices else ()
    return (x[rows, column] for column in indices)


def _where(x, names, leaves, rows, check):
    """Test each split once, reading each column once. An unknown value makes either comparison false."""
    by_name, masks = {}, {}
    for leaf in leaves:
        for name, way, cut in leaf:
            by_name.setdefault(name, set()).add((way, cut))
    with np.errstate(over="ignore"):   # LightGBM can use a cut outside the float32 range to split on missingness
        columns = _scan_columns(x, names, by_name, rows, check)
        for (name, conditions), column in zip(by_name.items(), columns):
            for way, cut in conditions:
                masks[name, way, cut] = column <= cut if way == "<=" else column > cut
    return masks


def as_rule(side, conditions, x, names, rows=slice(None), *, sorted_columns=None):
    """The pattern in the catalog's row format. Beside each border its neighbours, 5% of the known values away, for "no lonely peak"."""
    params, words = {}, []
    for number, (name, way, cut) in enumerate(conditions):
        if sorted_columns is None:
            column = x[rows, names.index(name)]
            column = np.sort(column[np.isfinite(column)])
        else:
            column = sorted_columns[name]
        place = np.searchsorted(column, cut) / len(column)
        near = [float(column[int(np.clip(place + d, 0, 1) * (len(column) - 1))]) for d in (-0.05, 0.05)]
        params[f"cut{number}"] = {"values": sorted({near[0], cut, near[1]}), "start": cut}
        words.append(f"F('{name}') {way} cut{number}")
    rule = " and ".join(words)
    row = {"name": "the scan", "family": "the scan", "source": ["engine/learning/engine_model.py"], "why": "a pattern in moments without a signal",
           "path": "blocks", "bar": "1h", "long": rule if side == 1 else None, "short": rule if side == -1 else None, "needs": sorted({name for name, _, _ in conditions}),
           "params": params, "side": "long" if side == 1 else "short", "stop": f"min({SCAN_STOP}*C, {SCAN_STOP}*C)",
           "exits": [{"id": f"hold_{hours}h", "target": None, "trail": None, "leave_long": None, "leave_short": None, "hold": hours} for hours in (24, 48)],
           "coins": None, "markets": "all", "legacy": False, "nearest": "none", "difference": "found by the scan model"}
    return {"id": f"scan_{digest(row)[:12]}", **row}
