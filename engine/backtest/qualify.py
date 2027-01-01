"""Which configurations may trade (B449, CRITERIA.md section A; B450, CRITERIA-4.md rule 1), to the letter, over the engine's book of weeks.

run() is a step of the training job: the sweep over every row of the catalogue (it stops and goes on), then the judgement. It writes book.parquet,
qualification.parquet and approved.json in its folder. Nothing here looks at a price: only at the book and at trades of the engine.

A line is a strategy in one of the fourteen scopes. In every fold it trades the setting and exit that its own past chose; the folds together are its
unseen result. Every market has its own list: beside the line that also chose its setting in that market stands the one that chose it in all markets and is
judged by its trades in this market alone; that is a try of its own. A line of all markets together is judged once, over all of them, and may then stand in the
lists of the markets (CRITERIA-9). "The scan" is one strategy whose rules differ per fold; in a fold it trades the one rule
that did best before it. One book serves every border: Judge.at(border) sees what a sweep that ended there would have seen.
"""
from __future__ import annotations

import copy
import ctypes
import itertools
import json
import statistics
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from engine.backtest import bars as eb, engine
from engine.core.state import atomic_write, durable_replace
from engine.decisions.approved import ALL, IDEAS, made_by
from engine.learning.manifest import digest
from tools.paths import BOT

CRITERIA = BOT / "engine" / "learning" / "engine_criteria.md"
PROVEN, BEST = "proven", "best, not proven"
SCAN = "the scan"
Q, DRAWS, MORE, TOGETHER_WEEKS, LISTS = 0.05, 10_000, 1_000_000, 4, 12      # LISTS: a year has twelve lists, each with its part of Q
TRADES, DAYS, COINS, TRADES_ONE = 200, 60, 10, 100
CHOOSE_TRADES, CHOOSE_WEEKS, FOLD_TRADES, FOLD_LEAST, FOLD_SHARE = 20, 8, 20, 3, 0.6
POSITIONS, ONE_WAY, PER_MARKET, PER_FAMILY = 10, 6, 5, 2
MEASURE = np.dtype([("row", "i4"), ("coin", "i4"), ("decision_ms", "i8"), ("exit_ms", "i8"), ("known_ms", "i8"), ("side", "i1"), ("why", "i1"),
                    ("mask", "u2"), ("may", "u2"), ("entry_ms", "i8"), ("funding", "f8"), ("net", "f8"), ("day_usd", "f8"), ("stop_bps", "f8"), ("spread", "f8"), ("slippage", "f8")])
CROWD = ("crowd_wrong_break", "crowd_gives_up", "crowd_refuses_move", "crowd_all_one_side", "triple_crowded", "crowd_accounts_fade")      # CRITERIA-10: the basket that is only compared
CROWD_SCOPE = engine.SCOPES.index(("all markets", "30 busiest"))
Z = statistics.NormalDist().inv_cdf(0.975)
MILLION = 1e6
PRACTICE = "practice-months.json"
RAW = {"fund": "funding", "PREM": "premium", "OI": "oi", "CROWD": "crowd", "TOP": "top", "LIQL": "liq", "LIQS": "liq"}
WHY = {"earns": "it lost after costs over the folds", "enough": "too few trades, days or coins", "luck": "not more than luck, with every trial counted",
       "folds": "it earned in too few half-years", "month": "nothing is left without its best month", "coin": "nothing is left without its best coin",
       "costs": "nothing is left with spread and slippage 1.5 times as high", "peak": "most settings beside it lose", "setting": "today's setting lost over the folds",
       "minute": "its own code decides at any minute, the model and Demo at the whole hour", "live": "Demo has no live source for", "revised": "its old figures were corrected afterwards, so it can not be proven alone: ", "replay": "it lost with at most 10 positions, 6 one way", "no replay": "it could not be replayed with at most 10 positions, 6 one way",
       "none": "never enough trades to choose a setting"}


# ---------- the parts of the criteria ----------
def lower(net, trades, z):
    """(mean a trade, its lower end: z standard errors over weeks down) over the last axis; -inf with too few trades or weeks to choose."""
    n, weeks = trades.sum(-1), (trades > 0).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = net.sum(-1) / n
        off = net - mean[..., None] * trades
        error = np.sqrt((off * off).sum(-1) * weeks / (weeks - 1)) / n
    enough = (n >= CHOOSE_TRADES) & (weeks >= CHOOSE_WEEKS)
    return np.where(n > 0, mean, np.nan), np.where(enough, mean - z * error, -np.inf)


def chances(weekly, weeks):
    """One-sided chance of every row's sum when each block of four neighbouring weeks had a random sign; the same signs for all rows. weeks: the
    number of each column's week. A trade can run 14 days, so two weeks next to each other can share it. A row that can not pass any more stops there: its chance is that
    of the draws it had, 10,000 or more, and is always above what beyond_luck lets through."""
    if not len(weekly) or not len(weeks):
        return np.ones(len(weekly))
    weekly = np.add.reduceat(weekly, np.flatnonzero(np.r_[True, np.diff(weeks // TOGETHER_WEEKS) != 0]), axis=1)
    r, total, family = np.random.default_rng(449), weekly.sum(1), len(weekly)
    draws = max(MORE, int(np.ceil(LISTS * family / Q)))
    out, left = np.ones(len(weekly)), np.flatnonzero(weekly.any(1))
    least, above = total - 1e-9 * np.abs(weekly).sum(1), np.zeros(len(weekly), np.int64)
    for start in range(0, draws, DRAWS):
        if not len(left):
            return out
        batch = min(DRAWS, draws - start)
        above[left] += ((r.integers(0, 2, (batch, weekly.shape[1])) * 2.0 - 1.0) @ weekly[left].T >= least[left]).sum(0)
        stops = (total[left] <= 0) | ((1 + above[left]) / (draws + 1) > Q / LISTS)
        out[left[stops]] = (1 + above[left[stops]]) / (start + batch + 1)
        left = left[~stops]
    out[left] = (1 + above[left]) / (draws + 1)
    return out


def beyond_luck(p):
    """Benjamini-Hochberg over all of them, at the part of Q that one list has."""
    order = np.argsort(p, kind="stable")
    good = np.flatnonzero(p[order] <= Q / LISTS * np.arange(1, len(p) + 1) / len(p))
    out = np.zeros(len(p), bool)
    out[order[:good[-1] + 1 if len(good) else 0]] = True
    return out


def fires_of(told):
    """Where these signals lie, for the library: it trusts their size and their place."""
    if told.dtype != MEASURE or not told.flags.c_contiguous:
        raise ValueError("these are not whole signals of the judging")
    return told.ctypes.data


def as_served(told):
    """The order in which an account sees these signals: a full book takes the most traded coin first."""
    order = np.empty(len(told), np.int64)
    engine.library().served_v1(fires_of(told), len(told), order.ctypes.data)
    return order


def full_book(told, order=None):
    """Which signals an account with at most 10 positions, 6 one way and one a coin takes. A full book: the most traded coin first."""
    order = as_served(told) if order is None else order
    columns = [np.ascontiguousarray(told[k][order], dtype=np.int64) for k in ("decision_ms", "coin", "side", "why", "exit_ms")]
    seen, taken = np.zeros(len(told), bool), np.zeros(len(told), bool)
    engine.library().full_book_v1(*(c.ctypes.data for c in columns), seen.ctypes.data, len(told), POSITIONS, ONE_WAY)
    taken[order] = seen
    return taken


def by_row(told, rows, folder):
    """Keep the original coin and signal order within a row, even when the fires exceed RAM."""
    if not isinstance(told, np.memmap):
        ordered = told[np.argsort(told["row"], kind="stable")]
        return ordered, np.searchsorted(ordered["row"], np.arange(rows + 1))
    step = 1_000_000
    counts = np.zeros(rows, np.int64)
    for start in range(0, len(told), step):
        counts += np.bincount(told["row"][start:start + step], minlength=rows)
    cut = np.r_[0, counts.cumsum()]
    put = cut[:-1].copy()
    with tempfile.TemporaryFile(prefix="judge-", dir=folder) as file:
        ordered = np.memmap(file, dtype=told.dtype, mode="w+", shape=told.shape)
        for start in range(0, len(told), step):
            part = told[start:start + step]
            part = part[np.argsort(part["row"], kind="stable")]
            cuts = np.searchsorted(part["row"], np.arange(rows + 1))
            for r in np.flatnonzero(cuts[1:] != cuts[:-1]):
                size = cuts[r + 1] - cuts[r]
                ordered[put[r]:put[r] + size] = part[cuts[r]:cuts[r + 1]]
                put[r] += size
    return ordered, cut


def above(x, least=0.0):
    """A finite number above it: what is unknown or endless passes nothing."""
    return bool(np.isfinite(x) and x > least)


def ones(words):
    return np.bitwise_count(words).sum(-1)


def late_at(late, days, border):
    # Expand only exceptional results into their scopes, after testing both clocks.
    use = late[(late[:, 2] < border - eb.SETTLE) & (late[:, 3] < border)]
    trade, scope = np.nonzero(use[:, 4, None] >> np.arange(len(engine.SCOPES)) & 1)
    f = use[trade]
    day = (f[:, 2] - eb.T0) // eb.DAY
    return (f[:, 0], scope, days.bucket_of[day]), day, f


# ---------- what is judged ----------
class Rule:
    """One rule of a strategy: its rows in the sweep, and from when to when it can be used. A rule that somebody found has a day on which it was found."""

    def __init__(self, spec, rows, since=0, until=np.inf):
        self.spec, self.rows, self.since, self.until = spec, np.array(rows), since, until


class Judge:
    """The book of a sweep; at(border) judges what was known there. rank() gives several borders their lists together."""

    pending = None
    together = True      # CRITERIA-9: lines of all markets, and the order of a full account; False: a model that was locked before it goes on by its own rules

    def __init__(self, test, rows, book, strategies, live=None, check=None, folder=None, tried=()):
        """strategies: {name: [Rule]}. live: {feed: has a live source} and the feed of every feature, or None: made-up markets, all live.
        tried: the ideas of discovery, [{row: its name in the sweep or None, first_look_ms}]."""
        self.tried, self.ideas = tried, {name for name, rules in strategies.items() if any(made_by(rule.spec, IDEAS) for rule in rules)}
        self.test, self.rows, self.strategies, self.live, self.check = test, rows, strategies, live, check or (lambda: None)
        self.folder = folder
        d = self.days = test.days
        c = book["cells"]
        self.trades = np.ascontiguousarray(c[..., 0])
        self.extra = c[..., 4] + c[..., 5]
        self.net = c[..., 2] - c[..., 3] - c[..., 6] - self.extra
        self.late = book.get("late", np.empty((0, 12), dtype=np.int64))
        self.counts, self.flat = book["counts"], int(book["cells"][:, 0, :, 8].sum())
        self.day_bits, self.coin_bits = book["days"], book["coins"]
        self.first = np.flatnonzero(np.r_[True, np.diff(d.week_of) != 0])               # the first bucket of each week
        self.week_of = d.week_of[self.first]
        self.week_end = (self.week_of + 1) * eb.WEEK
        self.told, self.inside, self.kept = {}, {}, {}                                                     # shared by all borders: single trades, and the choices made at a moment
        self.neighbours = {}
        self.feeds_by_rule = {rule: (self.unfit_rule(rule), self.revised_feeds(rule)) for rules in strategies.values() for rule in rules}
        self.rule_by_row = {int(r): rule for rules in strategies.values() for rule in rules for r in rule.rows}
        self.names = list(strategies)
        self.actions = [action_of(row) for row in rows]
        many = len(engine.MARKETS)
        self.lines = [(name, s, s) for name in self.names for s in range(len(engine.SCOPES))]       # strategy, scope, the scope in which its setting was chosen
        self.lines += [(name, s, s // many * many) for name in self.names for s in range(len(engine.SCOPES)) if s % many]
        place = {name: n for n, name in enumerate(self.names)}
        self.at_, self.scope, self.by = (np.array(x) for x in zip(*((place[name], s, by) for name, s, by in self.lines))) if self.lines else [np.empty(0, int)] * 3

    def at(self, border, folds):
        """The same book as it stood at a border. folds: [(from, to)], the last one ends there."""
        one = copy.copy(self)
        one.border, one.folds, one.basket, d = int(border), tuple(map(tuple, folds)), None, self.days
        one.usable = d.stop <= border - eb.SETTLE
        one.scored_weeks = one.week_of * eb.WEEK < border - eb.SETTLE
        one.fold_of = np.full(len(d.start), -1)
        for f, (lo, hi) in enumerate(one.folds):
            one.fold_of[(d.start >= lo) & (d.start < hi) & one.usable] = f
        one.fold_masks = {tuple(range(len(one.folds))): one.fold_of >= 0}
        one.fold_nets = {}
        starts = [lo for lo, _ in one.folds] + [one.border]
        current = {name: [rule for rule in rules if rule.since <= one.border < rule.until] for name, rules in self.strategies.items()}
        present = {name: [rule for rule in rules if any(rule.since <= start < rule.until for start in starts)]
                   for name, rules in self.strategies.items()}
        active = np.array([bool(present[name]) for name in self.names], dtype=bool)
        one.active = active[self.at_]
        looked = sum(one_["first_look_ms"] <= border and not present.get(one_["row"]) for one_ in self.tried)
        one.unseen = looked * (2 * len(engine.SCOPES) - len(engine.SCOPES) // len(engine.MARKETS))      # an idea that was looked at and is not in this sweep counts with all its lines
        one.strategies_tried = int(active.sum())
        one.settings_tried = sum(len(rule.rows) for rules in present.values() for rule in rules)
        one.unfits = {name: next((self.feeds_by_rule[r][0] for r in rules), None) if all(self.feeds_by_rule[r][0] for r in rules) else None
                      for name, rules in current.items()}
        one.revised = {name: next((self.feeds_by_rule[r][1] for r in rules if self.feeds_by_rule[r][1]), None) for name, rules in current.items()}
        one.picked = [one.choose(start)[0] for start in starts]
        return one

    def weekly(self, x):
        return np.add.reduceat(x, self.first, axis=-1)

    def amended(self, indices, fires):
        # Copy only rows touched by exceptional receipts, in integer millionths.
        row, scope, bucket = indices
        unique, where = np.unique(row, return_inverse=True)
        if not len(unique):
            return {}
        sums = [self.net[unique], self.trades[unique], self.extra[unique]]
        extra = fires[:, 8] + fires[:, 9]
        net = fires[:, 6] - fires[:, 7] - fires[:, 10] - extra
        for values, add in zip(sums, (net, 1, extra)):
            np.add.at(values, (where, scope, bucket), add)
        return dict(zip(unique, zip(*sums)))

    # ---------- the choice ----------
    def choose(self, moment):
        """([strategy, scope] the row that its past chose at a moment, -1: too few trades; that choice's lower end). Of the scan the one rule that did best
        of those found by then."""
        if moment in self.kept:
            return self.kept[moment]
        pick, end = np.full((len(self.names), len(engine.SCOPES)), -1), np.full((len(self.names), len(engine.SCOPES)), -np.inf)
        use = np.flatnonzero(self.week_end <= moment - eb.SETTLE)
        if len(use):
            weeks = slice(None, len(use))
            indices, _, fires = late_at(self.late, self.days, moment)
            amended = self.amended(indices, fires)
            for n, name in enumerate(self.names):
                for rule in self.strategies[name]:
                    if not rule.since <= moment < rule.until or name == SCAN and self.feeds_by_rule[rule][0]:
                        continue
                    if rule not in self.kept:
                        self.kept[rule] = self.weekly(self.net[rule.rows]), self.weekly(self.trades[rule.rows])
                    net, trades = self.kept[rule]
                    if amended and (affected := [(i, amended[r]) for i, r in enumerate(rule.rows) if r in amended]):
                        net, trades = net.copy(), trades.copy()
                        for i, (new_net, new_trades, _) in affected:
                            net[i], trades[i] = self.weekly(new_net), self.weekly(new_trades)
                    low = lower(net[..., weeks] / MILLION, trades[..., weeks], statistics.NormalDist().inv_cdf(1 - 0.025 / len(rule.rows)))[1]
                    best = low.max(0)
                    pick[n] = np.where(best > end[n], rule.rows[low.argmax(0)], pick[n])
                    end[n] = np.maximum(end[n], best)
        self.kept[moment] = pick, end
        return pick, end

    def row(self, i, border):
        """The row a line trades in a fold, or (the number of folds) from the border on; None: too few trades to choose one."""
        r = int(self.picked[border][self.at_[i], self.by[i]])
        return None if r < 0 else r

    # ---------- a line over the folds ----------
    def judged_in(self, scope):
        """The scopes whose trades are those of a line: its own; of a line of all markets the six markets. A trade in an hour without a known market stands in no
        list, so it proves nothing (CRITERIA-9, point 1)."""
        many = len(engine.MARKETS)
        return range(scope + 1, scope + many) if self.together and scope % many == 0 else range(scope, scope + 1)

    def gather(self):
        """Per line and bucket what its chosen rows made in the folds, and its days and coins."""
        n, b, d = len(self.lines), len(self.days.start), self.days
        self.line_net, self.line_trades, self.line_extra = (np.zeros((n, b)) for _ in range(3))
        day_bits, coin_bits = np.zeros((n, self.day_bits.shape[2]), np.uint64), np.zeros((n, self.coin_bits.shape[3]), np.uint64)
        indices, delayed_days, delayed = late_at(self.late, d, self.border)
        self.amendments = self.amended(indices, delayed)
        counts = np.array([[s in self.judged_in(scope) for s in range(len(engine.SCOPES))] for scope in range(len(engine.SCOPES))])
        for f in range(len(self.folds)):
            here = np.flatnonzero(self.fold_of == f)
            row = self.picked[f][self.at_, self.by]
            mine = np.flatnonzero(row >= 0)
            if not len(here) or not len(mine):
                continue
            parts = [(some, s) for s in range(len(engine.SCOPES)) if len(some := mine[counts[self.scope[mine], s]])]
            for some, s in parts:
                for out, values in ((self.line_net, self.net), (self.line_trades, self.trades), (self.line_extra, self.extra)):
                    out[some[:, None], here[None]] += values[row[some, None], s, here[None]]
            if self.amendments:
                for i in mine:
                    if (adjusted := self.amendments.get(row[i])) is not None:
                        for out, values in zip((self.line_net, self.line_trades, self.line_extra), adjusted):
                            out[i, here] = values[self.judged_in(self.scope[i])][:, here].sum(0)
                added = np.flatnonzero(self.fold_of[indices[2]] == f)
                for k in added:
                    r, s = indices[0][k], indices[1][k]
                    i = np.flatnonzero((row == r) & counts[self.scope, s])
                    day, coin = int(delayed_days[k]), int(delayed[k, 1])
                    day_bits[i, day // 64] |= np.uint64(1 << (day % 64))
                    coin_bits[i, coin // 64] |= np.uint64(1 << (coin % 64))
            days = np.flatnonzero(np.isin(d.bucket_of, here))
            words = np.zeros(self.day_bits.shape[2], np.uint64)
            np.bitwise_or.at(words, days // 64, np.uint64(1) << (days % 64).astype(np.uint64))
            for some, s in parts:
                day_bits[some] |= self.day_bits[row[some], s] & words
                for part in np.unique(d.part_of[days]):
                    coin_bits[some] |= self.coin_bits[row[some], s, part]
        self.line_net /= MILLION
        self.line_extra /= MILLION
        self.line_days, self.line_coins = ones(day_bits), ones(coin_bits)

    def one_coin(self, name, choices=None):
        return all(set(rule.spec.get("coins") or [None]) <= {"BTCUSDT", "ETHUSDT"} for rule in (choices or self.strategies[name]))

    def over_folds(self, r, scope, folds):
        """What one row made in these folds, as far as it was known at the border."""
        folds = tuple(folds)
        key = r, scope, folds
        if key not in self.fold_nets:
            if folds not in self.fold_masks:
                self.fold_masks[folds] = np.isin(self.fold_of, folds)
            here = self.fold_masks[folds]
            values = self.amendments[r][0] if r in self.amendments else self.net[r]
            self.fold_nets[key] = float(values[self.judged_in(scope)][:, here].sum() / MILLION)
        return self.fold_nets[key]

    def rule_of(self, name, r):
        return next(rule for rule in self.strategies[name] if r in rule.rows)

    def beside(self, i):
        """The share of the settings one step away that earned over the same folds; NaN: there is none beside it, and then only a rule without any number can be proven."""
        name, scope, _ = self.lines[i]
        folds = range(len(self.folds))
        used = {self.row(i, len(self.folds)): list(folds)} if name != SCAN else {r: [f for f in folds if self.row(i, f) == r] for r in {self.row(i, f) for f in folds}}
        seen = [self.over_folds(near, scope, there) > 0 for r, there in used.items() if r is not None for near in self.near(self.rule_of(name, r), r)]
        return float(np.mean(seen)) if seen else np.nan

    def near(self, rule, r):
        if r in self.neighbours:
            return self.neighbours[r]
        me, out = self.rows[r], []
        for other in rule.rows:
            row = self.rows[other]
            steps = [abs(p["values"].index(me["params"][n]) - p["values"].index(row["params"][n])) for n, p in rule.spec["params"].items()]
            if row["exit"]["id"] == me["exit"]["id"] and sum(steps) == 1:
                out.append(int(other))
        self.neighbours[r] = out
        return out

    def feeds(self, spec):
        """The feeds a rule reads; `<feed>__state` is a column of its feed."""
        import re

        texts = " ".join(str(t) for t in (spec["long"], spec["short"], spec["stop"], *(v for e in spec["exits"] for v in e.values())))
        named = {n[:-7] if n.endswith("__state") else self.live["features"].get(n, n) for n in engine.names_read([spec])}
        return named | {feed for raw, feed in RAW.items() if re.search(rf"\b{raw}\b", texts)}

    def unfit_rule(self, rule):
        """Why Demo cannot work this rule out at the whole hour, or None."""
        if rule.spec["path"] == "own":
            return WHY["minute"]
        dead = sorted(f for f in self.feeds(rule.spec) if not self.live["feeds"].get(f)) if self.live else []
        return f"{WHY['live']} {', '.join(dead)}" if dead else None

    def revised_feeds(self, rule):
        if not self.live:
            return None
        found = sorted(self.feeds(rule.spec) & set(self.live.get("revised", ())))
        return WHY["revised"] + ", ".join(found) if found else None

    def odds_inputs(self):
        self.gather()
        self.check()
        weeks = self.scored_weeks
        return self.weekly(self.line_net)[:, weeks], self.week_of[weeks]

    def trial_weeks(self, weekly):
        basket = self.basket_weekly if self.basket else np.zeros(weekly.shape[1])
        return np.vstack((weekly[self.active], basket, np.zeros((self.unseen, weekly.shape[1]))))

    def judge(self):
        """Every number of A1 for every line that the book itself can tell; the single trades come in rank()."""
        if self.pending is None:
            weekly_net, week_of = self.odds_inputs()
            p = chances(self.trial_weeks(weekly_net), week_of)
        else:
            weekly_net, result = self.pending
            p = result.result()
            self.pending = None
        self.p = np.ones(len(self.lines))
        tried = int(self.active.sum())
        self.p[self.active] = p[:tried]
        if self.basket is not None:
            self.basket["p"] = float(p[tried])
        until, weeks = int(self.usable.sum()), self.scored_weeks      # what comes later is empty: it must not even move the last digit, or the dice
        n, total, net, today = self.line_trades[:, :until].sum(1), len(self.lines), self.line_net[:, :until].sum(1), len(self.folds)
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = net / n
        weekly_trades = self.weekly(self.line_trades)[:, weeks]
        low = lower(np.ascontiguousarray(weekly_net), np.ascontiguousarray(weekly_trades), Z)[1]
        fold_net = np.stack([self.line_net[:, self.fold_of == f].sum(1) for f in range(today)], 1)
        fold_n = np.stack([self.line_trades[:, self.fold_of == f].sum(1) for f in range(today)], 1)
        counted = fold_n >= FOLD_TRADES
        share = np.divide(((fold_net > 0) & counted).sum(1), counted.sum(1), out=np.zeros(total), where=counted.any(1))
        month = np.add.reduceat(self.line_net, np.flatnonzero(np.r_[True, np.diff(self.days.month_of) != 0]), axis=1)
        self.numbers = []
        for i, (name, s, _) in enumerate(self.lines):
            r = self.row(i, today)
            choices = [self.rule_by_row[row] for f in range(today + 1) if (row := self.row(i, f)) is not None]
            unfit = next((self.feeds_by_rule[rule][0] for rule in choices if self.feeds_by_rule[rule][0]), self.unfits[name])
            revised = next((self.feeds_by_rule[rule][1] for rule in choices if self.feeds_by_rule[rule][1]), None)
            self.numbers.append({"trades": int(n[i]), "mean": float(mean[i]) if n[i] else np.nan, "low": float(low[i]) if net[i] > 0 else -np.inf,
                                 "days": int(self.line_days[i]), "coins": int(self.line_coins[i]), "p": float(self.p[i]), "folds": int(counted[i].sum()), "folds_earned": float(share[i]),
                                 "without_best_month": float(net[i] - month[i].max()) if n[i] else np.nan, "without_best_coin": np.nan,
                                 "mean_costs_up": float((net[i] - 0.5 * self.line_extra[i, :until].sum()) / n[i]) if n[i] else np.nan, "beside": self.beside(i) if net[i] > 0 else np.nan,
                                 "today_net": np.nan if r is None else self.over_folds(r, s, range(today)), "replay_mean": np.nan,      # of the scan: on the years it was found on
                                 "fold_means": [float(a / b) if b else None for a, b in zip(fold_net[i], fold_n[i])], "one_coin": self.one_coin(name, choices), "unfit": unfit, "revised": revised,
                                 "today_is_unseen": name != SCAN, "has_numbers": bool(r is not None and self.rows[r]["spec"]["params"])})
        trial = np.r_[self.active, True]
        self.luck = np.zeros(len(trial), bool)
        self.luck[trial] = beyond_luck(p)[:tried + 1]      # the basket is a try too; only the border of a round has one
        self.measured, self.best = set(), []

    # ---------- the lists of the markets ----------
    def id_of(self, i):
        """What a line is, whatever its place: ties go by it."""
        name, s, _ = self.lines[i]
        row = self.rows[self.row(i, len(self.folds))]
        return name, row["settings_id"], row["exit"]["id"], *engine.SCOPES[s]

    def passes_a2(self, i):
        x = self.numbers[i]
        return (self.earns_enough(x) and x["unfit"] is None and above(x["today_net"]) and above(x["low"], -np.inf)
                and (i not in self.measured or above(x["replay_mean"]))
                and (self.lines[i][0] not in self.ideas or self.may_be_proven(i)))      # Discovery ideas require proven evidence.

    def basket_choices(self):
        # The original A2 across the fourteen original scopes.
        order = sorted((i for i, (_, s, by) in enumerate(self.lines) if s == by and self.passes_a2(i)),
                       key=lambda i: (-self.numbers[i]["low"], self.id_of(i)))
        best, names, actions, families = [], set(), set(), Counter()
        for i in order:
            name, scope, _ = self.lines[i]
            r = self.row(i, len(self.folds))
            family = self.rows[r]["spec"]["family"]
            action = self.actions[r], scope
            if name in names or action in actions or families[family] >= 3:
                continue
            best.append(i)
            names.add(name)
            actions.add(action)
            families[family] += 1
            if len(best) == 10:
                break
        return best

    def may_be_proven(self, i):
        """Proven, or nothing but its single trades is missing for it."""
        return self.reason(self.numbers[i], bool(self.luck[i])) in ((None,) if i in self.measured else (WHY["coin"], WHY["no replay"]))

    def homes(self, i):
        """The scopes whose lists a line may stand in: its own; of a line of all markets those of the six markets. Whether it trades there is up to the evidence gate."""
        return self.judged_in(self.lines[i][1])

    def look(self, *, basket=False):
        """Makes the lists with what is known now: per market the proven lines, then the other ones that pass points 1, 2, 5, 7 and the first half of 4, each by what is
        left with at most 10 positions, 6 one way; five, one a strategy and two a family, never filled up. best: [(line, the scope it stands in)]. Returns the lines
        whose single trades it still has to see: every one that could get a place comes before the order."""
        could = [i for i in range(len(self.lines)) if (self.together or self.lines[i][1] % len(engine.MARKETS)) and self.passes_a2(i)]
        self.best = []
        if self.together and (asked := [i for i in could if i not in self.measured]):
            return asked
        self.best = self.placed(could)
        basket_choices = self.basket_choices() if basket else []
        return [i for i in dict.fromkeys((*(i for i in could if self.may_be_proven(i)), *(i for i, _ in self.best), *basket_choices)) if i not in self.measured]

    def placed(self, could, per_family=PER_FAMILY):
        """[(line, the scope it stands in)] of these lines, in the order of a list and as far as its places go."""
        best, seen, by = [], Counter(), "replay_mean" if self.together else "low"
        order = sorted(could, key=lambda i: (not self.may_be_proven(i), -self.numbers[i][by], self.id_of(i)))
        for i, scope in ((i, scope) for i in order for scope in self.homes(i)):
            name, r = self.lines[i][0], self.row(i, len(self.folds))
            market, family = scope % len(engine.MARKETS), self.rows[r]["spec"]["family"]
            action = (scope, "action", action_of(self.rows[r], within_market=True))
            if seen[market] == PER_MARKET or seen[market, "strategy", name] or seen[market, "family", family] == per_family or seen[action]:
                continue
            best.append((i, scope))
            seen.update([market, (market, "strategy", name), (market, "family", family), action])
        return best

    @property
    def lines_without_replay(self):
        """The lines that could have had a place, and could not be replayed in a full account."""
        today = len(self.folds)
        return [{name: line[name] for name in ("strategy", "settings_id", "exit", "scope")} for i in sorted(self.measured) if not np.isfinite(self.numbers[i]["replay_mean"])
                for line in [line_of(self.rows[self.row(i, today)], self.lines[i][1], BEST, None)]] if self.together else []

    def measure(self, i):
        """Days, coins, without the best coin, and in a full book: the points that need single trades."""
        folds, held, got = [], [], engine.Measured()
        for f, (lo, hi) in enumerate(self.folds):
            if (r := self.row(i, f)) is not None:
                t = self.told[r]
                order = self.inside.get(r)
                if order is None:      # one order for all lines and borders of a strategy; of two threads the first one's stays, and lives as long as the library reads it
                    order = self.inside.setdefault(r, as_served(t))
                held.append((t, order))
                folds.append(engine.Fold(fires_of(t), order.ctypes.data, len(t), lo, min(hi, self.border - eb.SETTLE), self.is_own(r)))
        if engine.library().measure_v1((engine.Fold * len(folds))(*folds), len(folds), self.bits_of(self.lines[i][1]), self.border, engine.outcomes.FUNDING, POSITIONS, ONE_WAY, ctypes.byref(got)):
            raise ValueError(f"the single trades of {self.lines[i]} can not be replayed")
        self.numbers[i].update(days=got.days, coins=got.coins, replay_mean=got.replay_mean + 0.0 if got.taken else -np.inf,      # + 0.0: never minus zero, as numpy tells it
                               without_best_coin=got.without_best_coin + 0.0 if got.trades else np.nan)
        self.measured.add(i)

    @staticmethod
    def earns_enough(x):
        """Points 1, 2, 5 and the first half of 4."""
        enough = x["trades"] >= (TRADES_ONE if x["one_coin"] else TRADES) and x["days"] >= DAYS and (x["one_coin"] or x["coins"] >= COINS)
        return above(x["mean"]) and enough and x["folds"] >= FOLD_LEAST and FOLD_SHARE <= x["folds_earned"] <= 1 and above(x["mean_costs_up"])

    @staticmethod
    def reason(x, luck):
        """None: proven. Else the first point of A1 that does not hold."""
        if not x["trades"]:
            return WHY["none"]
        if not above(x["mean"]):
            return WHY["earns"]
        if x["trades"] < (TRADES_ONE if x["one_coin"] else TRADES) or x["days"] < DAYS or not x["one_coin"] and x["coins"] < COINS:
            return WHY["enough"]
        if not luck:
            return WHY["luck"]
        if x["folds"] < FOLD_LEAST or not FOLD_SHARE <= x["folds_earned"] <= 1:
            return WHY["folds"]
        if not above(x["without_best_month"]):
            return WHY["month"]
        if not above(x["mean_costs_up"]):
            return WHY["costs"]
        if x["has_numbers"] and not above(x["beside"], 0.5):
            return WHY["peak"]
        if not above(x["today_net"]):
            return WHY["setting"]
        if x["unfit"] or x["revised"]:
            return x["unfit"] or x["revised"]
        if not x["one_coin"] and not above(x["without_best_coin"]):
            return WHY["coin"]
        return None if above(x["replay_mean"]) else WHY["replay" if np.isfinite(x["replay_mean"]) else "no replay"]

    @property
    def reasons(self):
        return [self.reason(x, bool(luck)) for x, luck in zip(self.numbers, self.luck)]

    # ---------- single trades ----------
    def bring(self, rows):
        """Every signal of these rows, from the engine. What an earlier question brought stays in its file: a walk over all coins costs minutes, and most is asked again."""
        self.inside.clear()
        if rows := set(rows) - self.told.keys():
            own = {r for r, row in enumerate(self.rows) if row["spec"]["path"] == "own"}
            ask = sorted((own if rows & own else set()) | rows)     # those with their own code only run together
            emit = np.array([2 if r in rows else 0 for r in ask], np.uint8)
            told = self.test.run([self.rows[r] for r in ask], book=False, emit=emit, check=self.check, columns=MEASURE, folder=self.folder)[1]
            told, cut = by_row(told, len(ask), self.folder)
            self.told.update({r: told[a:b] for r, a, b in zip(ask, cut, cut[1:]) if r in rows})

    def bits_of(self, scope):
        return sum(1 << s for s in self.judged_in(scope))

    def is_own(self, r):
        return self.rows[r]["spec"]["path"] == "own"

    def signals(self, r, scope, fold):
        """The signals of a row in a fold, in the weeks that count there, as a sweep that ended at the border tells them, so that each keeps its place in the account."""
        t, (lo, hi) = self.told[r], self.folds[fold]
        t = t[(t["may"] & self.bits_of(scope) != 0) & (t["decision_ms"] >= lo) & (t["decision_ms"] < min(hi, self.border - eb.SETTLE))]
        engine.library().stood_v1(fires_of(t), len(t), self.border, self.is_own(r), engine.outcomes.FUNDING)
        return t

    def rows_of(self, i):
        return {r for f in range(len(self.folds)) if (r := self.row(i, f)) is not None}

    # ---------- A3 ----------
    def judge_basket(self, lists):
        """The original A2 basket at each fold's start, lists: [[(strategy, scope, row)]], traded together with equal risk: a result is counted in units of the
        loss at its first stop. A comparison: its lines are not proven by it."""
        rows = {r for one in lists for _, _, r in one}
        self.bring(rows)
        parts = [self.signals(r, s, f) for f, one in enumerate(lists) for _, s, r in one]
        place = np.repeat([k for one in lists for k in range(len(one))], [len(p) for p in parts]).astype(int)
        t = np.concatenate(parts) if parts else np.zeros(0, engine.OUT)
        t = t[full_book(t, np.lexsort((place, t["coin"], -t["day_usd"], t["decision_ms"])))]      # one account over all folds: what is open stays open
        bucket = self.days.bucket_of[(t["decision_ms"] - eb.T0) // eb.DAY].astype(int)
        with np.errstate(divide="ignore", invalid="ignore"):
            risk, up = t["net"] / t["stop_bps"], (t["net"] - 0.5 * (t["spread"] + t["slippage"])) / t["stop_bps"]
        by = lambda x: np.bincount(bucket, x, minlength=len(self.days.start))   # noqa: E731
        net, n = by(risk), by(np.ones(len(t)))
        fold_net, fold_n = (np.array([x[self.fold_of == f].sum() for f in range(len(self.folds))]) for x in (net, n))
        counted = fold_n >= FOLD_TRADES
        weeks = self.scored_weeks
        self.basket_weekly = self.weekly(net)[weeks]
        self.basket = {
            "trades": len(t), "mean": float(risk.mean()) if len(t) else np.nan, "days": len(np.unique(t["decision_ms"] // eb.DAY)), "coins": len(np.unique(t["coin"])),
            "folds": int(counted.sum()), "folds_earned": float(((fold_net > 0) & counted).sum() / max(counted.sum(), 1)),
            "without_best_month": float(net.sum() - np.bincount(self.days.month_of, net).max()), "without_best_coin": float(net.sum() - np.bincount(t["coin"], risk).max()) if len(t) else np.nan,
            "mean_costs_up": float(up.mean()) if len(t) else np.nan, "mean_net_bps": float(t["net"].mean()) if len(t) else np.nan, "one_coin": False,
            "beside": 1.0, "has_numbers": True, "today_net": 1.0, "unfit": None, "revised": None, "replay_mean": 1.0}     # points 6 and 7 are not asked of the basket: it is a replay already

    def basket_lines(self):
        return [(self.lines[i][0], self.lines[i][1], self.row(i, len(self.folds))) for i in self.basket_choices()]


def rank(judges, *, keep_fold_tables=True, basket=False):
    """The lists of these borders. Together, so that the coins are read once for all of them: the lines of one strategy ask for the same rows at every border."""
    if not judges:
        return judges
    # Each worker's draw matrix has DRAWS rows. Bound the total number of line columns in flight.
    workers = min(4, getattr(judges[0].test, "threads", 1), max(1, 10_000 // max(1, len(judges[0].lines))))
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(judges), workers):
            batch = judges[start:start + workers]
            if len(batch) > 1:
                for judge in batch:
                    weekly, weeks = judge.odds_inputs()
                    judge.pending = weekly, pool.submit(chances, judge.trial_weeks(weekly), weeks)
            for judge in batch:
                judge.judge()
                if not keep_fold_tables:
                    del judge.line_net, judge.line_trades, judge.line_extra, judge.fold_nets, judge.fold_masks, judge.amendments
    while asked := [(judge, i) for judge in judges for i in judge.look(basket=basket)]:
        strategy = lambda one: one[0].at_[one[1]]   # noqa: E731
        asked.sort(key=strategy)
        judges[0].bring(set().union(*(judge.rows_of(i) for judge, i in asked)))      # one walk over the coins for all of them
        with ThreadPoolExecutor(getattr(judges[0].test, "threads", 1)) as pool:
            for _, lines in itertools.groupby(asked, strategy):      # only the lines of one strategy share rows
                list(pool.map(lambda one: one[0].measure(one[1]), lines))
                judges[0].inside.clear()
    return judges


# ---------- the step of the job ----------
def action_of(row, *, within_market=False):
    spec = row["spec"]
    coins, markets = (spec.get(k) for k in ("coins", "markets"))
    return digest([*[spec.get(k) for k in ("path", "bar", "long", "short", "stop")],
                   sorted(coins) if coins not in (None, "all") else [], sorted(markets) if not within_market and markets not in (None, "all") else [],
                   sorted((name, float(value)) for name, value in row["params"].items()),
                   row["exit"] if spec["path"] == "own" else {k: v for k, v in row["exit"].items() if k != "id"},
                   spec["id"] if spec["path"] == "own" else None])


def strategies_of(catalog, extra, scan, border, *, off=frozenset()):
    """({name: [Rule]}, all rows): every strategy that is tried, and every row of the sweep. A change proposed from losses is only tried in folds that began after
    they were known; the scan's rules of a look are used from that look on until the next one, those without a start from the border of the round on."""
    looks = [border if part["fold_start_ms"] is None else part["fold_start_ms"] for part in scan]
    specs = [(spec["id"], spec, 0, np.inf) for spec in catalog]
    specs += [(spec["id"], spec, spec.get("from_ms", spec["found_on"][1] + eb.SETTLE if spec.get("found_on") else 0), np.inf if spec.get("until_ms") is None else spec["until_ms"]) for spec in extra]
    specs += [(SCAN, spec, since, until) for part, since, until in zip(scan, looks, [*looks[1:], np.inf]) for spec in part["rules"]]
    specs.sort(key=lambda x: x[1]["path"] != "own")
    out, rows = {}, []
    disabled = {action_of(row) for name, spec, _, _ in specs if name in off or spec["id"] in off for row in engine.rows_of([spec])}
    for name, spec, since, until in specs:
        if name in off or spec["id"] in off or ("change" in spec and spec.get("nearest") in off):
            continue
        mine = [r for r in engine.rows_of([spec]) if not disabled or action_of(r) not in disabled]
        if not mine:
            continue
        for r in mine:
            r["strategy"] = name
            if name == SCAN or "from_ms" in spec or "found_on" in spec:
                r["settings_id"] = digest([r["settings_id"], action_of(r)])[:16]
        out.setdefault(name, []).append(Rule(spec, range(len(rows), len(rows) + len(mine)), since, until))
        rows += mine
    return out, rows


def live_sources():
    from engine.market import features

    book = features.manifest()
    return {"feeds": {name: bool(feed["live_source"]) for name, feed in book["feeds"].items()}, "revised": [name for name, feed in book["feeds"].items() if feed.get("revised") or "revised" in str(feed.get("note"))], "features": {name: f["feed"] for name, f in book["features"].items()},
            "version": book["version"], "digest": engine.features_identity()}


def run(out, *, end_ms, folds=eb.FOLDS, extra=(), scan=(), lock=None, check=None, progress=None, detail=None, test=None, catalog=None, live=None, off=frozenset(), tried=(), crowd=None):
    """The sweep and the judgement; approved.json as a dict. crowd: see months(). end_ms: the border of this round, where its last fold ends; folds: [(from, to)] in whole months.
    lock: in a later round the LOCK.json of the round before, which opened the months this one learns from.
    test, catalog, live: made-up markets, for the checks of the criteria."""
    out, folds = Path(out), tuple(map(tuple, folds))
    if folds[-1][1] != end_ms or any(a[1] != b[0] for a, b in zip(folds, folds[1:])):
        raise ValueError("the folds must follow each other and end at the border")
    judge, book, left = swept(out, end_ms, end_ms, extra, scan, lock, check, progress, test, catalog, live, capture=True, off=off, tried=tried)
    if detail:
        detail(0, 1, part="judge-costs")
    past = rank([judge.at(lo, eb.moved(folds, lo)) for lo, _ in folds], keep_fold_tables=False, basket=True)       # the lists as they would have been at the start of every fold
    now = judge.at(end_ms, folds)
    now.judge_basket([one.basket_lines() for one in past])
    rank([now])
    if detail:
        detail(1, 1, part="judge-costs")
        detail(0, 1, part="approved-list")
    try:
        atomic_write(out / PRACTICE, json.dumps(practice_months(now, book), allow_nan=False), tries=1)
    except Exception:
        pass   # display evidence is optional
    write_book(out / "book.parquet", judge.test, judge.rows, book, end_ms)
    write_qualification(out / "qualification.parquet", now)
    approved = approve(now, left)
    crowd_beside(crowd, now, off)
    atomic_write(out / "approved_per_fold.json", json.dumps({"folds": [{"fold_start_ms": lo, "fold_end_ms": hi, **list_of(one)} for one, (lo, hi) in zip(past, folds)]}, indent=1))
    atomic_write(out / "approved.json", json.dumps(approved, indent=1))
    if detail:
        detail(1, 1, part="approved-list")
    return approved


def months(out, borders, *, end_ms, border, folds=eb.FOLDS, extra=(), scan=(), lock=None, check=None, progress=None, detail=None, test=None, catalog=None, live=None, prefix=None, off=frozenset(), tried=(), together=True, crowd=None):
    """{border: its list} for the months after the border of the round, from one sweep that goes on to end_ms: each reads only what was known at its own border.
    Each fold uses its own scan and the proposal spans frozen for the round. together: see Judge. crowd: a dict that gets the basket of every border (crowd_of)."""
    judge, _, _ = swept(Path(out), end_ms, border, extra, scan, lock, check, progress, test, catalog, live, prefix=prefix, off=off, tried=tried)
    judge.together = together
    if detail:
        detail(0, 1, part="judge-months")
    ranked = rank([judge.at(at, eb.moved(folds, at)) for at in borders], keep_fold_tables=False)
    if detail:
        detail(1, 1, part="judge-months")
        detail(0, len(ranked), part="monthly-lists", labels=[time.strftime("%Y-%m", time.gmtime(one.border / 1000)) for one in ranked])
    lists = {}
    for done, one in enumerate(ranked, 1):
        lists[one.border] = list_of(one)
        if detail:
            detail(done, len(ranked), part="monthly-lists")
        crowd_beside(crowd, one, off)
    return lists


def swept(out, end_ms, border, extra, scan, lock, check, progress, test, catalog, live, *, capture=False, prefix=None, off=frozenset(), tried=()):
    """(the Judge over the whole book, the book, what was left out)."""
    from engine.strategies import catalog as rows_

    out.mkdir(parents=True, exist_ok=True)
    strategies, rows = strategies_of(rows_.load() if catalog is None else catalog, extra, scan, border, off=off)
    if test is None:
        test, live = engine.period(end_ms, lock, border=border), live_sources()

    def say(done, total, book):   # every rule goes over the coins together, so they are all finished with the last coin
        if progress:
            net, whole = book["cells"][:, 0, :, 2:7].sum(1), done == total
            earned = int((net[:, 0] - net[:, 1:].sum(1) > 0).sum())
            progress(done, total, strategies=len(strategies) * whole, strategies_total=len(strategies), settings=len(rows) * whole, settings_total=len(rows), earned=earned)
    book, _, left = test.run(rows, state=out / "sweep.npz", check=check, say=say, capture=capture, prefix=prefix)
    return Judge(test, rows, book, strategies, live, check, out, tried), book, left


def practice_months(judge, book):
    """The all-coins, all-markets choices already scored in the folds, by signal month."""
    scope = engine.SCOPES.index(("all markets", "all coins"))
    buckets = judge.days.start.astype("datetime64[ms]").astype("datetime64[M]")
    first = np.flatnonzero(np.r_[True, buckets[1:] != buckets[:-1]])
    out = {}
    indices, _, late = late_at(book["late"], judge.days, judge.border) if len(book.get("late", ())) else (None, None, ())
    for i, (name, s, _) in enumerate(judge.lines):
        if s != scope or not judge.line_trades[i].any():
            continue
        wins = np.zeros(len(buckets), dtype=np.int64)
        for f in range(len(judge.folds)):
            here = judge.fold_of == f
            if (row := judge.row(i, f)) is not None:
                wins[here] += book["cells"][row][judge.judged_in(s)][:, here, 1].sum(0)
                if len(late):
                    use = (indices[0] == row) & np.isin(indices[1], judge.judged_in(s)) & here[indices[2]]
                    np.add.at(wins, indices[2][use], late[use, 5])
        net, trades, won = (np.add.reduceat(values, first) for values in (judge.line_net[i], judge.line_trades[i], wins))
        out[name] = {str(m): [float(v) / 100, int(n), int(w)] for m, v, n, w in zip(buckets[first], net, trades, won) if n}
    return out


def line_of(row, scope, level, evidence):
    market, coins = engine.SCOPES[scope]
    return {"strategy": row["strategy"], "settings_id": row["settings_id"], "params": row["params"], "exit": row["exit"]["id"], "scope": {"market": market, "coins": coins}, "level": level,
            "family": row["spec"]["family"], "evidence": evidence, "spec": row["spec"]}


def lines_of(judge):
    """The lines of a border's lists, each with its level and its numbers. A line of all markets stands in the list of a market as a line of that market: the model, the
    evidence, Demo and Live read it as any other. judged_in says that its numbers are those of all markets."""
    clean, today = lambda x: {k: None if isinstance(v, float) and not np.isfinite(v) else v for k, v in x.items()}, len(judge.folds)   # noqa: E731
    return [line_of(judge.rows[judge.row(i, today)], scope, PROVEN if judge.reason(judge.numbers[i], bool(judge.luck[i])) is None else BEST,
                    {**clean(judge.numbers[i]), **({} if scope == judge.lines[i][1] else {"judged_in": ALL})}) for i, scope in judge.best], clean


def unplaced(judge):
    """Said only when there are any, so that every other list looks as it always did."""
    return {"without_replay": lines} if (lines := judge.lines_without_replay) else {}


def list_of(judge):
    """The lists of one border, as a list the model can be taught with."""
    said = {"schema": 1, "known_before_ms": judge.border, "lines": lines_of(judge)[0], **unplaced(judge)}
    return {**said, "version": digest(said)}


def crowd_definition(judge):
    """What the basket is: the six rules by the digest of their text (None: not in this round), where their setting is chosen, and its places."""
    return {"rules": {name: digest(judge.strategies[name][0].spec) if name in judge.strategies else None for name in CROWD}, "scope": list(engine.SCOPES[CROWD_SCOPE]),
            "places": PER_MARKET, "places_beside": PER_FAMILY, "positions": POSITIONS, "one_way": ONE_WAY}


def crowd_beside(crowd, judge, off):
    """The basket at this border into crowd, {border: basket}. A comparison never stops a round: after a fault that border is not in it."""
    if crowd is not None:
        try:
            crowd[judge.border] = json.loads(json.dumps({"definition_sha256": digest(crowd_definition(judge)), **crowd_of(judge, off)}, allow_nan=False))
        except Exception as error:   # noqa: BLE001
            print(f"no crowd basket at {judge.border}: {type(error).__name__}: {error}", flush=True)


def crowd_of(judge, off=()):
    """The basket of the six crowd rules at a border (CRITERIA-10), read from what rank() left: every line that can have a place has its replay by then, so nothing is asked, drawn or
    changed here. five: they compete for all places of a market; two: as many of them as a family gets on the desk. rules: what became of each, also of the weak ones."""
    lines = {name: i for i, (name, s, by) in enumerate(judge.lines) if name in CROWD and s == by == CROWD_SCOPE}
    could, out, rules = [i for i in lines.values() if judge.passes_a2(i)], {"known_before_ms": judge.border}, {}
    for word, many in (("five", PER_MARKET), ("two", PER_FAMILY)):
        one = copy.copy(judge)
        one.best = judge.placed(could, many)
        said = {"schema": 1, "known_before_ms": judge.border, "lines": lines_of(one)[0]}
        out[word] = {**said, "version": digest(said)}
    for name in CROWD:
        i, stands = lines.get(name), sum(line["strategy"] == name for line in out["five"]["lines"])
        if i is None:
            rules[name] = {"places": 0, "why": "switched off" if name in off else "not in this round"}
            continue
        x = judge.numbers[i]
        rest = {"without_best_month": 1.0, "has_numbers": False, "revised": None, "without_best_coin": 1.0, "replay_mean": x["replay_mean"] if i in judge.measured else 1.0}      # what a place does not ask
        why = None if stands else "five others were better" if i in could else judge.reason({**x, **rest}, True) or WHY["enough"]
        rules[name] = {"places": stands, "why": why, "trades": x["trades"], "replay_mean": x["replay_mean"] if np.isfinite(x["replay_mean"]) else None}
    return {**out, "rules": rules}


def approve(judge, left):
    lines, clean = lines_of(judge)
    reason = judge.reason(judge.basket, bool(judge.luck[-1]))
    said = {"schema": 1, "known_before_ms": judge.border, "criteria_sha256": engine.hashlib.sha256(CRITERIA.read_bytes()).hexdigest() if CRITERIA.is_file() else None,
            "engine_sha256": engine.DLL_SHA256, "features": judge.live and {k: judge.live[k] for k in ("version", "digest")}, "coins": len(judge.test.symbols),
            "strategies_tried": judge.strategies_tried, "settings_tried": judge.settings_tried, "lines_tried": int(judge.active.sum()) + 1 + judge.unseen, "left_out": left, "counted": dict(zip(engine.COUNTED, judge.counts.tolist())), "stops": engine.STOPS, "data_identity": judge.test.identity(),
            "trades_with_flat_funding": judge.flat, "basket": {**clean(judge.basket), "reason": reason},
            "last_decision_before_ms": judge.test.last, "lines": lines, **unplaced(judge)}
    return {**said, "version": digest(said)}


# ---------- the tables ----------
def save_table(path, table):
    import pyarrow.parquet as pq

    tmp = Path(path).with_suffix(".part")
    pq.write_table(table, tmp, compression="zstd")
    durable_replace(tmp, Path(path))


def names_of(rows, r, s):
    """The columns that say which configuration it is."""
    import pyarrow as pa

    word = lambda values, at: pa.DictionaryArray.from_arrays(at.astype(np.int32), pa.array(values, pa.string()))   # noqa: E731
    return {"strategy": word([x["strategy"] for x in rows], r), "settings_id": word([x["settings_id"] for x in rows], r), "params": word([json.dumps(x["params"]) for x in rows], r),
            "exit": word([x["exit"]["id"] for x in rows], r), "market": word([m for m, _ in engine.SCOPES], s), "coins": word([c for _, c in engine.SCOPES], s)}


def write_book(path, test, rows, book, border):
    import pyarrow as pa

    indices, _, late = late_at(book["late"], test.days, border)
    cells = book["cells"]
    if len(late):
        cells = cells.copy()
        np.add.at(cells[..., 0], indices, 1)
        for field in range(1, 7):
            np.add.at(cells[..., field], indices, late[:, field + 4])
        np.maximum.at(cells[..., 7], indices, late[:, 3])
        np.add.at(cells[..., 8], indices, late[:, 11])
    r, s, b = np.nonzero(cells[..., 0])
    c = cells[r, s, b]
    money = {name: c[:, k] / MILLION for k, name in enumerate(engine.FIELDS) if 2 <= k <= 6}
    net = (c[:, 2] - c[:, 3:7].sum(1)) / MILLION
    save_table(path, pa.table({**names_of(rows, r, s), "from_ms": test.days.start[b], "to_ms": test.days.stop[b], "trades": c[:, 0], "won": c[:, 1],
                               **{f"{k}_bps": v for k, v in money.items()}, "net_bps": net, "net_costs_up_bps": net - 0.5 * (money["spread"] + money["slippage"]), "known_ms": c[:, 7], "flat_funding_trades": c[:, 8]}))


def write_qualification(path, judge):
    """One row a configuration and scope: its own numbers over the folds, whether it is the one its past chose, and its line's numbers and reason."""
    import pyarrow as pa

    r, s = (x.ravel() for x in np.meshgrid(np.arange(len(judge.rows)), np.arange(len(engine.SCOPES)), indexing="ij"))
    folds = judge.fold_of >= 0
    n, net, extra = (x[..., folds].sum(-1) for x in (judge.trades, judge.net, judge.extra))
    for row, values in judge.amendments.items():
        net[row], n[row], extra[row] = (x[:, folds].sum(-1) for x in values)
    n, net, extra = n.ravel(), net.ravel() / MILLION, extra.ravel() / MILLION
    with np.errstate(divide="ignore", invalid="ignore"):
        own = {"own_trades": n.astype(np.int64), "own_mean_net_bps": net / n, "own_mean_net_costs_up_bps": (net - 0.5 * extra) / n}
    own["own_trades_all_years"] = judge.trades.sum(-1).ravel().astype(np.int64)
    at, today = {(name, scope): i for i, (name, scope, by) in enumerate(judge.lines) if by == scope}, np.zeros((len(judge.rows), len(engine.SCOPES)), bool)
    line = np.array([at[judge.rows[a]["strategy"], b] for a, b in zip(r, s)], dtype=np.int64)
    times = np.zeros((len(judge.rows), len(engine.SCOPES)), np.int64)
    for f, pick in enumerate(judge.picked):
        name, scope = np.nonzero(pick >= 0)
        if f < len(judge.folds):
            np.add.at(times, (pick[name, scope], scope), 1)
        else:
            today[pick[name, scope], scope] = True
    for i, (name, scope, by) in enumerate(judge.lines):       # the setting that all markets chose, where this market itself chose another one
        if by != scope and (row := judge.row(i, len(judge.folds))) is not None and not today[row, scope]:
            today[row, scope], line[row * len(engine.SCOPES) + scope] = True, i
    numbers = {f"line_{k}": np.array([judge.numbers[i][k] for i in line]) for k in ("trades", "mean", "low", "days", "coins", "p", "folds", "folds_earned", "without_best_month",
                                                                                   "without_best_coin", "mean_costs_up", "beside", "today_net", "replay_mean")}
    today = today.ravel()
    reasons = judge.reasons
    why = [("proven" if reasons[i] is None else reasons[i]) if t or reasons[i] == WHY["none"] else "another setting of it was chosen on all years" for i, t in zip(line, today)]
    save_table(path, pa.table({**names_of(judge.rows, r, s), **own, "chosen_in_folds": times.ravel(), "chosen_today": today, **numbers, "beyond_luck": judge.luck[line], "result": pa.array(why, pa.string()),
                               "line_fold_means": pa.array([judge.numbers[i]["fold_means"] for i in line], pa.list_(pa.float64()))}))
