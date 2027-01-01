"""The year of a model that goes on learning (B450, CRITERIA-4.md and CRITERIA-5.md): the followed signals, the alarms, the months, and what each arm of the exam
may take. The rules themselves are in engine/decisions (evidence, portfolio), where Demo reads them too.

A part is one stretch of time with one list, one model and one threshold: a fold before the border, the opening of the exam, or a month of it. Nothing of a
month is used before it was there: the results are fetched once a day, and a list and model made at a month's first hour trade from the next day on.
"""
import copy
import math
from operator import itemgetter

import numpy as np

from engine.decisions import evidence, portfolio
from engine.decisions.engine_policy import clears
from engine.learning import engine_model
from engine.learning.engine_model import DAY_MS, HOUR_MS, best_per_moment, followed

READY_MS = 3 * DAY_MS   # what is learned at a month's first hour is ready three days later, in the exam as in Demo
NO_MODEL, REFUSED, ANOTHER = "no prediction", "refused by the model", "another line of this coin scored higher"
WHY = (None, evidence.OFF, evidence.WEAK)


def days_of(got, at):
    """Signals (row numbers, in order of time) by the day they were decided: (days, first place of each day, average net bps, how many, when the last result was
    fetched). A signal without a result makes its day NaN and endless."""
    day = got["decision_ms"][at] // DAY_MS
    first = np.flatnonzero(np.r_[True, day[1:] != day[:-1]]) if len(at) else np.empty(0, int)
    if not len(at):
        return day, first, np.empty(0), first, np.empty(0)
    many = np.diff(np.r_[first, len(at)])
    known = np.maximum(np.maximum.reduceat(got["known_ms"][at], first), (day[first] + 1) * DAY_MS)
    actual = got["net_bps"][at].astype(np.float64)
    if "failed" in got:  # Demo's shadow rows already encode failures as NaN
        actual[got["failed"][at]] = np.nan
    return day[first], first, np.add.reduceat(actual, first) / many, many, followed(known)


def give_up(day):
    return evidence.followed((day + 1 + evidence.LATE_DAYS) * DAY_MS)


def releases(key, day, net, short, many, ready, *, earlier=()):
    """The ordered queue for both a new line's past and its followed days."""
    older = iter(earlier)
    before = next(older, None)
    last = 0
    for d, y, e, n, at in zip(day.tolist(), net.tolist(), short.tolist(), many.tolist(), ready.tolist()):
        while before is not None and before[0] < d:
            last = max(last, before[1])
            before = next(older, None)
        late = give_up(d)
        whole = math.isfinite(y) and at <= late
        last = max(last, at if whole else late)
        yield [int(last), key, d, y if whole else None, e if whole and math.isfinite(e) else None, n, whole]


class Watch:
    """The followed signals of one arm. The days of a strategy in a market go into the evidence in their order, each when all its results were there; one that is not
    whole after 15 days is left out by name. moving: whether that changes what may trade; without it a line keeps the word it had when it came on the list."""

    def __init__(self, got, *, moving=True, kept=None):
        kept = copy.deepcopy(kept) if kept else {"state": evidence.new(), "queue": {}, "seen": {}}
        self.got, self.moving, self.state, self.queue = got, moving, kept["state"], kept["queue"]
        self.last = kept.get("last", {pair: days[-1][0] for pair, days in self.queue.items() if days})
        self.seen = {key: {int(day): math.inf if at is None else at for day, at in days} for key, days in kept["seen"].items()}   # {line: {day followed: when it was released}}
        self.lines, self.said, self.story, self.missed = {}, {}, [], []
        order = np.lexsort((got["decision_ms"], got["source"]))
        order = order[~got["logged"][order]]
        edges = np.searchsorted(got["source"][order], np.arange(len(got["asked"]) + 1))
        self.rows = {evidence.key_of(line): order[a:b] for line, a, b in zip(got["asked"], edges, edges[1:])}

    def kept(self, now_ms):
        """What another Watch goes on from; of the days only what a year of looking back needs."""
        since = (now_ms - portfolio.LOOK_BACK_MS) // DAY_MS - 1
        return {"state": self.state, "queue": self.queue, "last": self.last, "seen": {key: [[day, at if math.isfinite(at) else None] for day, at in days.items() if day >= since] for key, days in self.seen.items()}}

    def put_on(self, lines, now_ms, known_ms=None):
        """Install the list. Only days released before the border can seed the line immediately."""
        known_ms = now_ms if known_ms is None else known_ms
        active = {evidence.pair_of(line) for line in lines}
        for pair in self.state["pairs"].keys() - active:
            self.state["pairs"][pair]["line"] = None
        for line in lines:
            key = evidence.key_of(line)
            self.lines[key] = line
            if key in self.state["lines"]:
                evidence.put_on(self.state, line)
            else:
                rows = self.rows[key]
                end = np.searchsorted(self.got["decision_ms"][rows], known_ms // DAY_MS * DAY_MS)
                day, _, net, many, ready = days_of(self.got, rows[:end])
                pair = evidence.pair_of(line)
                earlier = sorted((d, at if math.isfinite(at) else give_up(d))
                                 for other in self.got["asked"] if evidence.pair_of(other) == pair
                                 for d, at in self.seen.get(evidence.key_of(other), {}).items())
                past, pending, seen = [], [], self.seen.setdefault(key, {})
                first_look = int(evidence.followed(now_ms - 1))
                for one in releases(key, day, net, np.full(len(day), np.nan), many, ready, earlier=earlier):
                    at, _, d, y, _, n, whole = one
                    if at >= known_ms:
                        one[0] = max(at, first_look)
                        pending.append([*one, None, None])
                    else:
                        seen[d] = at if whole else math.inf
                        if whole:
                            past.append((d, y, n))
                        else:
                            self.missed.append([key, d])
                evidence.put_on(self.state, line, past, now_ms=now_ms)
                if pending:
                    self._enqueue(pair, pending)
            self._note(line, now_ms - 1)

    def _enqueue(self, pair, days):
        """Merge by decision day, carrying any earlier release delay into the later days."""
        queue = self.queue.setdefault(pair, [])
        last = 0 if queue else self.last.get(pair, 0)
        for one in days:
            at, key, day, _, _, _, whole, *_ = one
            seen = self.seen.setdefault(key, {})
            if day not in seen:
                queue.append(one)
                seen[day] = at if whole else math.inf
        queue.sort(key=itemgetter(2))
        for one in queue:
            at, key, day, _, _, _, whole, *_ = one
            one[0] = last = max(last, at)
            self.seen[key][day] = last if whole else math.inf
        if queue:
            self.last[pair] = last

    def follow(self, part, lines):
        """The signals of a part, with what the model said of them."""
        for place, line in enumerate(lines):
            mine = part["line"] == place
            rows = part["at"][mine]
            day, first, net, many, ready = days_of(self.got, rows)
            if not len(day):
                continue
            short = np.add.reduceat(part["said"][mine], first) / many - net
            key, pair = evidence.key_of(line), evidence.pair_of(line)
            h = evidence.height(line)
            decided = self.got["decision_ms"][rows[first]].tolist()
            self._enqueue(pair, ([*one, first_ms, h] for one, first_ms in zip(releases(key, day, net, short, many, ready), decided)))

    def advance(self, until_ms):
        """Everything that was known before a moment."""
        for pair, queue in self.queue.items():
            gone = 0
            for at, key, day, net, short, many, whole, *frozen in queue:
                if at >= until_ms:
                    break
                gone += 1
                if not whole:
                    self.missed.append([key, day])
                    continue
                if key not in self.lines:   # taken over from before this Watch: only its days still come in
                    self.lines[key] = next(line for line in self.got["asked"] if evidence.key_of(line) == key)
                decided, h = frozen or (None, None)
                alarm = self.moving and frozen != [None, None]   # seed days carry no prediction or alarm class
                event = evidence.settle(self.state, self.lines[key], day, net, short, many, at, alarm=alarm, decision_ms=decided, h=h)
                if event:
                    self.story.append({"what": event, "at_ms": int(at), "pair": pair, "line": key})
                now = self.lines.get(self.state["pairs"][pair]["line"])
                if now is not None:
                    self._note(now, at)
            del queue[:gone]

    def _note(self, line, at_ms):
        said, code = self.said.setdefault(evidence.key_of(line), ([], [])), WHY.index(evidence.refusal(self.state, line))
        if not said[1] or said[1][-1] != code:
            said[0].append(at_ms)
            said[1].append(code)

    def words(self, part, lines, from_ms):
        """Per signal the place in WHY: what was known of its line before that hour."""
        out, clock = np.zeros(len(part["at"]), np.int8), self.got["decision_ms"][part["at"]]
        for place, line in enumerate(lines):
            mine = np.flatnonzero(part["line"] == place)
            times, codes = (np.array(some) for some in self.said[evidence.key_of(line)])
            asked = clock[mine] if self.moving else np.full(len(mine), from_ms)
            out[mine] = codes[np.searchsorted(times, asked, side="left") - 1]
        return out

    def shadows(self):
        """What portfolio.Risk asks: the followed signals of a line, coin and side as (decided at, net bps, released at)."""
        kept, got = {}, self.got

        def of(key, symbol, side):
            if key not in kept:
                rows, seen = self.rows[key], self.seen.get(key, {})
                released = np.array([seen.get(day, np.nan) for day in (got["decision_ms"][rows] // DAY_MS).tolist()])
                rows, released = rows[~np.isnan(released)], released[~np.isnan(released)]
                order = np.lexsort((got["decision_ms"][rows], got["side"][rows], got["coin"][rows]))
                rows, released = rows[order], released[order]
                mark = got["coin"][rows].astype(np.int64) * 2 + (got["side"][rows] > 0)
                edges = np.flatnonzero(np.r_[True, mark[1:] != mark[:-1], True]) if len(rows) else [0]
                kept[key] = {(got["coins"][got["coin"][rows[a]]], int(got["side"][rows[a]])): (got["decision_ms"][rows[a:b]].tolist(), got["net_bps"][rows[a:b]].tolist(), released[a:b].tolist())
                             for a, b in zip(edges, edges[1:])}
            return kept[key].get((symbol, side), ([], [], []))
        return of


def walk(got, parts, *, moving=True, kept=None, before=(), threshold=None):
    """One arm through its parts, in order of time. parts: [{approved, from_ms, to_ms, border_ms, at, line, said}]. Per part: why each of its signals may not trade (the
    place in WHY), and its threshold: the one given for the first, for a later part the one chosen at its border on every part gone by. before: the parts of the folds.
    Returns (the parts with why, chosen and may; the Watch)."""
    watch, out = Watch(got, moving=moving, kept=kept), []
    for number, part in enumerate(parts):
        lines = part["approved"]["lines"]
        watch.advance(part["from_ms"])
        watch.put_on(lines, part["from_ms"], part["border_ms"])
        watch.follow(part, lines)
        watch.advance(part["to_ms"])
        why = watch.words(part, lines, part["from_ms"])
        chosen = threshold if number == 0 else cut([*before, *out], part["border_ms"])
        out.append({**part, "got": got, "why": why, "chosen": chosen})
    return out, watch


def cut(parts, border_ms):
    """The threshold at a border: the folds, and every month gone by with what its own list and model said then."""
    rows = engine_model.together([engine_model.judged(part, border_ms, part["why"] == 0) for part in parts])
    return engine_model.threshold(rows, rows["said"])


def passed(part):
    """Which signals of a part may trade on their own: their line is on, has its evidence, and the model's score clears the threshold."""
    limit = part["chosen"]["threshold_bps"] if part["chosen"] else None
    return (part["why"] == 0) & np.isfinite(part["said"]) & clears(limit, np.nan_to_num(part["said"], nan=-np.inf), part["got"]["expected_cost_bps"][part["at"]])


def one_a_coin(part, rows):
    """Of these signals the best one of each coin and hour; the first on the list when equal."""
    at = part["at"][rows]
    return rows[best_per_moment(part["got"]["coin"][at], part["got"]["decision_ms"][at], part["said"][rows])]


def by_volume(got, at):
    """The order in which an account sees them: the hour, then the most traded coin, then its name."""
    names = np.argsort(np.argsort(got["coins"].astype(str)))
    return np.lexsort((names[got["coin"][at]], -np.nan_to_num(got["day_usd"][at]), got["decision_ms"][at]))


def in_silence(silent, symbol, entry_ms, exit_ms):
    """Whether a trade was open in one of the stretches in which nobody traded its coin for two days and more."""
    return any(entry_ms < back and exit_ms > left for left, back in silent.get(symbol, ()))


def details(part, rows):
    """These signals of a part as an account and the log want them. An accepted failure costs the whole original stop plus expected costs at expiry or later discovery.
    So does a trade that was open while its coin was silent for two days and then came back: what it really made there does not count, unless it was worse.
    A missing stop or expected cost leaves the net unknown."""
    got, lines = part["got"], part["approved"]["lines"]
    silent = got["odd"].get("silent coins") or {}
    about = [(evidence.key_of(line), evidence.hold_ms(line)) for line in lines]
    for start in range(0, len(rows), 10_000):
        some = rows[start:start + 10_000]
        at = part["at"][some]
        columns = {name: got[name][at].tolist() for name in ("coin", "market", "busy30", "side", "decision_ms", "entry_ms", "exit_ms", "known_ms", "net_bps", "expected_cost_bps", "failed", "reason", *engine_model.MONEY)}
        for n, (row, place, said) in enumerate(zip(at.tolist(), part["line"][some].tolist(), part["said"][some].tolist())):
            one, line = {name: values[n] for name, values in columns.items()}, lines[place]
            key, hold = about[place]
            costs = {name: one.pop(name) for name in ("fees_bps", "spread_bps", "slippage_bps", "funding_bps")}
            one.update({name: line[name] for name in engine_model.KEY}, symbol=str(got["coins"][one.pop("coin")]), market=got["markets"][one["market"]], reason=got["reasons"][one["reason"]], level=line["level"],
                       costs=costs, line=place, row=row, score_bps=said, key=key, hold_ms=hold, from_ms=one["decision_ms"], imputed=bool(one.pop("failed")))
            stop, expected = one["stop_bps"], one["expected_cost_bps"]
            if in_silence(silent, one["symbol"], one["entry_ms"], one["exit_ms"]):
                one["imputed"] = True
            if one["imputed"]:
                grace = 0 if one["reason"] == "no price in that minute" else HOUR_MS
                end = one["decision_ms"] + hold + grace
                if math.isfinite(one["known_ms"]):
                    end = max(end, int(one["known_ms"]))
                one.update(entry_ms=one["decision_ms"], exit_ms=end, known_ms=end, net_bps=min(-(stop + expected), one["net_bps"] if math.isfinite(one["net_bps"]) else math.inf), mae_bps=-stop)
            if not (math.isfinite(stop) and stop > 0 and math.isfinite(expected)):
                one["net_bps"] = math.nan
            yield one
