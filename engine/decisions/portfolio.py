"""What one more trade adds, given the open ones (B450, CRITERIA-5.md rule 9). One code for the exam's accounts and Demo; every number is from that page.

Different coins can be the same bet: they move together, their signals ended together, or the whole market falls. Every candidate of an hour gets a value: what the
model expects of it, less half its own risk, less what it shares with every open trade. The most valuable is taken first and the others are worked out again beside it;
at or below 0 nothing is opened. Sizes, stops and the limits on positions stay what they are: this only says yes or no.
"""
from bisect import bisect_left
import math

import numpy as np

from engine.risk import limits

HOUR_MS, DAY_MS = 3_600_000, 86_400_000
AVERSION = 1.0
LOOK_BACK_MS, APART_MS, PRIOR = 364 * DAY_MS, 14 * DAY_MS, 8
MOVES, LEAST_MOVES, MOVES_PRIOR = 28 * 24, 168, 24
LEAST_PAIRS, QUIET = 3, 0.25
STRESS, STRESS_DAYS = 2.0, 28
LINKED = 0.75
LIMITS, RANKED, ALONE, SAME = "no room: coin, side or account full", "another line of this coin first", "too little for its own risk", "same bet as what is open"


def pearson(a, b):
    """The correlation of two rows, or None when one of them does not move."""
    a, b = a - a.mean(), b - b.mean()
    both = float(a @ a) * float(b @ b)
    return max(-1.0, min(1.0, float(a @ b) / math.sqrt(both))) if both > 0 else None


def apart(times):
    """Places of the first moment and of each next one at least 14 days after the one before."""
    out, at = [], 0
    while at < len(times):
        out.append(at)
        at = bisect_left(times, times[at] + APART_MS, at + 1)
    return out


class Risk:
    """closes: [coin, hour], hour k closes at t0_ms + (k + 1) hours, NaN when it is not known; places: {symbol: its row}. shadows(line key, symbol, side): the followed
    signals of that line as three lists in order of time: decided at, net bps, released at (endless when it never was).

    A position is a dict: symbol, side, key (evidence.key_of), strategy, hold_ms, from_ms, sigma; a candidate has score_bps, stop_bps, day_usd, line (its place on the
    list) and share (its dollars / the closed cash) too. The caller supplies day_usd as the dollar volume of the preceding 24 clock hours."""

    def __init__(self, t0_ms, places, closes, shadows):
        self.t0, self.places, self.shadows = t0_ms, places, shadows
        with np.errstate(divide="ignore", invalid="ignore"):
            self.logs = np.log(np.where(closes > 0, closes, np.nan))
        self.hour, self.kept = None, {}

    def _at(self, now_ms):
        if now_ms != self.hour:
            self.hour, self.kept = now_ms, {}
        return self.kept

    def last(self, now_ms):
        """The place of the last hour that closed by now."""
        return (now_ms - self.t0) // HOUR_MS - 1

    # ---------- the inputs ----------
    def stressed(self, now_ms):
        kept = self._at(now_ms)
        if "stress" not in kept:
            k, row = self.last(now_ms), self.places.get("BTCUSDT")
            at = k - 24 * np.arange(STRESS_DAYS + 2)
            kept["stress"] = True
            if row is not None and at[-1] >= 0:
                days = -np.diff(self.logs[row, at])
                usual = math.sqrt(float(np.mean(days[1:] ** 2)))
                kept["stress"] = not (math.isfinite(days[0]) and usual > 0 and abs(days[0]) < STRESS * usual)
        return kept["stress"]

    def together(self, now_ms, symbols):
        """({coin: its place}, their correlations, the pairs of hours behind them) of the hourly moves; what was worked out for this hour is kept."""
        kept = self._at(now_ms)
        names, *_ = kept.get("moves", ({},))
        if not names.keys() >= set(symbols):
            names = {one: i for i, one in enumerate(sorted(names.keys() | set(symbols)))}
            k, rows, x = self.last(now_ms), np.array([self.places.get(one, -1) for one in names]), np.full((len(names), MOVES + 1), np.nan)
            lo = max(0, k - MOVES)
            if k >= 0:
                x[:, MOVES + lo - k:] = np.where(rows[:, None] >= 0, self.logs[rows, lo:k + 1], np.nan)
            x = np.diff(x, axis=1)
            there = np.isfinite(x)
            x, one = np.where(there, x, 0.0), there.astype(float)
            n, total, square, both = one @ one.T, x @ one.T, (x * x) @ one.T, x @ x.T
            with np.errstate(divide="ignore", invalid="ignore"):
                spread = square - total * total / n          # of the first coin, over the hours that both have
                moves = np.minimum(spread, spread.T) > 1e-12 * np.maximum(square, square.T)
                kept["moves"] = names, np.where((n >= LEAST_MOVES) & moves, np.clip((both - total * total.T / n) / np.sqrt(spread * spread.T), -1, 1), np.nan), n
        return kept["moves"]

    def series(self, now_ms, key, symbol, side):
        times, nets, released = self.shadows(key, symbol, side)
        lo, hi = bisect_left(times, now_ms - LOOK_BACK_MS), bisect_left(times, now_ms)
        return times[lo:hi], nets[lo:hi], released[lo:hi]

    def sigma(self, now_ms, one):
        """How far a trade of this line, coin and side goes, as a part of its size: its followed results 14 days apart, and its stop as eight more."""
        kept, name = self._at(now_ms), ("sigma", one["key"], one["symbol"], one["side"], one["stop_bps"])
        if name not in kept:
            times, nets, released = self.series(now_ms, *name[1:4])
            y = np.array([nets[i] for i in apart(times) if released[i] < now_ms]) / 1e4
            kept[name] = math.sqrt((PRIOR * (one["stop_bps"] / 1e4) ** 2 + (float(((y - y.mean()) ** 2).sum()) if len(y) else 0.0)) / (PRIOR + max(len(y) - 1, 0)))
        return kept[name]

    def ended_together(self, now_ms, a, b):
        """How the followed signals of one strategy and side ended together, on the hours at which both fired."""
        if a["strategy"] != b["strategy"] or a["side"] != b["side"]:
            return 0.0
        names = sorted(((one["key"], one["symbol"], one["side"]) for one in (a, b)))
        kept, name = self._at(now_ms), ("ended", *names)
        if name not in kept:
            first, second = (self.series(now_ms, *one) for one in names)
            places = {at: i for i, at in enumerate(second[0])}
            both = [(at, i, places[at]) for i, at in enumerate(first[0]) if at in places]
            pairs = [both[k][1:] for k in apart([at for at, _, _ in both])]
            pairs = [(first[1][i], second[1][j]) for i, j in pairs if first[2][i] < now_ms and second[2][j] < now_ms]
            said = pearson(*np.array(pairs).T) if len(pairs) >= LEAST_PAIRS else None
            kept[name] = 0.0 if said is None else said * (len(pairs) - 1) / (len(pairs) - 1 + PRIOR)
        return kept[name]

    def left_ms(self, now_ms, one):
        """How long it may still run; one that is open past its end counts whole until its release is seen."""
        rest = one["from_ms"] + one["hold_ms"] - now_ms
        return one["hold_ms"] if rest <= 0 else min(rest, one["hold_ms"])

    def shared(self, now_ms, a, b):
        """The part of the risk of two trades that is one bet: 0 to 1."""
        names, moved, n = self._at(now_ms).get("moves") or self.together(now_ms, (a["symbol"], b["symbol"]))
        if a["symbol"] not in names or b["symbol"] not in names:
            names, moved, n = self.together(now_ms, (a["symbol"], b["symbol"]))
        at = names[a["symbol"]], names[b["symbol"]]
        u = a["side"] * b["side"] * float(moved[at] * n[at] / (n[at] + MOVES_PRIOR)) if math.isfinite(moved[at]) else 1.0
        base = 0.0 if a["side"] != b["side"] else 1.0 if self.stressed(now_ms) else QUIET + (1 - QUIET) * u
        return max(0.0, u, self.ended_together(now_ms, a, b), base) * min(self.left_ms(now_ms, a), self.left_ms(now_ms, b)) / math.sqrt(a["hold_ms"] * b["hold_ms"])

    # ---------- the choice ----------
    def admit(self, now_ms, cash, book, candidates):
        """([the places of the candidates that are taken, in order], [(why, what it shares with whom) of every other one, by its place]). book: the open positions with
        their dollars (usd). The sigma of a candidate is written into it: it stays what it was at the entry."""
        why, taken, open_ = [None] * len(candidates), [], [dict(one, share=one["usd"] / cash) for one in book] if cash > 0 else []
        if cash <= 0 or not candidates:
            return taken, [(LIMITS, [])] * len(candidates)
        coins, sides = {one["symbol"] for one in book}, [one["side"] for one in book]
        room = lambda one: one["symbol"] not in coins and limits.refusal(["long" if side == 1 else "short" for side in sides], "long" if one["side"] == 1 else "short", limits.MAX_OPEN) is None   # noqa: E731
        self.together(now_ms, [one["symbol"] for one in (*open_, *candidates)])
        alone, charges, left = [], [[] for _ in candidates], []
        for i, one in enumerate(candidates):
            one["sigma"] = self.sigma(now_ms, one)
            alone.append(one["share"] * one["score_bps"] / 1e4 - AVERSION * one["share"] ** 2 * one["sigma"] ** 2 / 2)
            left.append(i) if room(one) else why.__setitem__(i, (LIMITS, []))

        def beside(i, other):
            one = candidates[i]
            charges[i].append((other["symbol"], AVERSION * one["share"] * other["share"] * one["sigma"] * other["sigma"] * self.shared(now_ms, one, other)))
        value = lambda i: alone[i] - math.fsum(charge for _, charge in charges[i])   # noqa: E731
        for i in left:
            for other in open_:
                beside(i, other)
        while True:
            able = [i for i in left if room(candidates[i]) and value(i) > 0]
            if not able:
                break
            best = min(able, key=lambda i: (-value(i), -candidates[i]["score_bps"], -candidates[i]["day_usd"], candidates[i]["symbol"], candidates[i]["line"], candidates[i]["key"], candidates[i]["side"]))
            one = candidates[best]
            taken.append(best)
            coins.add(one["symbol"])
            sides.append(one["side"])
            for i in left:
                if i != best and candidates[i]["symbol"] == one["symbol"]:
                    why[i] = RANKED, []
            left = [i for i in left if candidates[i]["symbol"] != one["symbol"]]
            for i in left:
                beside(i, one)
        for i in left:
            why[i] = (ALONE, []) if alone[i] <= 0 else (SAME, sorted((one for one in charges[i] if one[1] > 0), key=lambda one: -one[1])) if value(i) <= 0 else (LIMITS, [])
        return taken, why

    def bets(self, now_ms, book):
        """Effective count and all maximal groups of at least four mutually linked symbols."""
        n = len(book)
        if not n:
            return 0.0, []
        a = np.eye(n)
        self.together(now_ms, [one["symbol"] for one in book])
        for i in range(n):
            for j in range(i):
                a[i, j] = a[j, i] = self.shared(now_ms, book[i], book[j])
        linked, groups = a >= LINKED, [()]
        for i in range(n):   # every set of linked trades, at most ten are open
            groups += [(*group, i) for group in groups if all(linked[i, j] for j in group)]
        largest = []
        for group in sorted((set(group) for group in groups if len(group) >= 4), key=len, reverse=True):
            if not any(group <= other for other in largest):
                largest.append(group)
        return n * n / float(a.sum()), sorted(sorted(book[i]["symbol"] for i in group) for group in largest)
