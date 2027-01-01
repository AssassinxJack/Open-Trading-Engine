"""The exam of a round: its model on the unseen months, beside the plain strategies and the best model so far.

Twelve months of opportunities do not fit in memory as records. The saved parts are read twice: first every arm decides
and only numbers are kept (what it chose, its score, when that trade ends); the position limit runs over those numbers;
then only the trades that got a place are read back in full. All other opportunities are counted.

An opportunity where any arm chose a trade without a result in the data is left out for all arms and counted, so it holds
no place and decides nothing. A delisted coin has a result: it closes at its last real price (backtest._replay_exit).
"""

from collections import Counter
import copy
from functools import partial
import gzip
import io
import json
import math

import numpy as np

from engine.learning import compass_report, compass_windows, holdout
from engine.learning.lessons import winners_said

ARMS = {"model": "the new model", "twin": "the new model without its lessons", "reference": "the plain strategies",
        "best": "the best model so far"}
NO_RESULT = "no result in the data"
RESEARCHED = ("2022-01", "2025-07")   # the months the research of Dec 2026 chose and judged its ideas on: not unseen either


def earlier_looks(history, window):
    """How often these months were tested on by earlier rounds; history: compass_feedback._past_reports."""
    lo, hi = window
    first, last = (holdout._index(holdout._day(ms)[:7]) for ms in (lo, hi - 1))
    spans = [report["windows"]["evaluation"] for _folder, report in history]
    counts = {holdout._month(i): sum(a < holdout._ms(holdout._month(i + 1)) and holdout._ms(holdout._month(i)) < b for a, b in spans)
              for i in range(first, last + 1)}
    seen = [month for month, n in counts.items() if n or RESEARCHED[0] <= month <= RESEARCHED[1]]
    rounds, fresh = sum(a < hi and lo < b for a, b in spans), not seen
    said = "No earlier round was tested on these months."
    if rounds:
        said = (f"{rounds} earlier round{'s were' if rounds > 1 else ' was'} tested on some of these months: "
                + ", ".join(f"{m} {n} time{'s' * (n != 1)}" for m, n in counts.items() if n)
                + ". The luck test counts every one of them.")
    if seen:
        said += " A pass needs every exam month to be unseen."
    said += f" {len(seen)} of {len(counts)} exam months were seen before, by an earlier round or by research."
    return {"rounds": rounds, "months": counts, "seen": seen, "fresh": fresh, "said": said}


def decisions(who, opps):
    """What one arm decides. who: a model as strategy_selector.load_round has it, a list of actions (the plain strategies: always
    the strongest signal), or {month: model} for one that learns on."""
    from engine.decisions import strategy_selector as selector

    if isinstance(who, dict):
        months = {}
        for opp in opps:
            months.setdefault(holdout._day(opp["decision_ms"])[:7], []).append(opp)
        for month, mine in months.items():
            yield from selector.replay_round(who[month], mine)
    elif isinstance(who, list):
        yield from compass_report.reference_choices(opps, who)
    else:
        yield from selector.replay_round(who, opps)


def best_so_far(history, recipe, root, *, named=None):
    """The best model so far, as best_model.json names it: the exam version of that round, when it can decide on the
    same signals. Never a version that learned more afterwards."""
    from engine.decisions import strategy_selector
    from engine.learning import best_model, compass_round

    frozen = named is not None
    named = best_model.read(root) if named is None else named
    folder = next((folder for folder, _ in history if folder.name == named.get("round_id")), None)
    if folder is None:
        return {"why": "its round is not on this desk" if named else "there is no best model yet"}
    try:
        if dict(history)[folder].get("signal_recipe") != recipe:
            raise ValueError("it was made for other signals")
        policy = compass_round.exam_policy(folder)
        if frozen:
            report = dict(history)[folder]
            paired = (report.get("exam") or {}).get("paired") or {}
            if policy["model_version"] != (paired.get("selected_version") or report["model_version"]):
                raise ValueError("the incumbent policy differs from its completed report")
        return {"round_id": folder.name, "policy": policy, "runtime": strategy_selector.load_round(policy),
                "chosen_on": named["chosen_on"],
                **({"exit_recipes": compass_round.read(folder / "exit-recipes.json") or {}} if frozen else {})}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"why": f"the best model cannot decide on these months ({error})"}


def per_month(names, frozen, arm):
    settled = {tuple(row["action"]): row["net_bps"] for row in frozen["settled"]}
    nets = {month: [] for month in names}
    for record in frozen["cohort"]:
        if record[arm] and tuple(record[arm]["action"]) in settled:
            nets[holdout._day(record["decision_ms"])[:7]].append(settled[tuple(record[arm]["action"])])
    return {month: {"trades": len(net), "net_bps": math.fsum(net)} for month, net in nets.items()}


def by_strategy(frozen):
    """The model's own trades of the exam per strategy, after costs."""
    settled, found = {tuple(row["action"]): row["net_bps"] for row in frozen["settled"]}, {}
    for record in frozen["cohort"]:
        if record["model"] and (action := tuple(record["model"]["action"])) in settled:
            row = found.setdefault(action[1], {"trades": 0, "won": 0, "net_bps": 0.0})
            row["trades"] += 1
            row["won"] += settled[action] > 0
            row["net_bps"] += settled[action]
    return found


def plain_words(report):
    """What the round learned and what its exam says, line by line, for the page."""
    exam, learned, looks = report["exam"], report["lessons"], report["exam"]["looks"]
    filled = learned.get("inputs_filled", {})
    empty = [name for name, share in filled.items() if not share]
    partly = [f"{name} {share:.0%}" for name, share in filled.items() if 0 < share < .6]
    said = [f"The model learned from {report['fit_rows']:,} trades of the old years up to and including {report['fit_history']['through']}, in "
            f"{report['fit_history']['trees']:,} trees.",
            f"Lessons: {learned['found']} ideas found on the older years, {learned['proven']} proven on the last two, {learned['used']} usable: in those "
            "markets the engine stays out of that strategy."]
    if listed := learned.get("winners"):
        said += winners_said(listed)
        if listed["every"]:
            said.append(f"The model takes every signal on the list: {listed['every']}.")
        if months := {m: row["policies"]["B_listed"] for m, row in (exam.get("paired") or {}).get("months", {}).items() if "B_listed" in row.get("policies", {})}:
            said.append("Account B renews the list every month. Lines on it: " + ", ".join(f"{m} {len(names)}{' not proven' if names and not names[0][2] else ''}" for m, names in months.items())
                        + (". Not proven: won twice, this can be luck." if any(names and not names[0][2] for names in months.values()) else "."))
    if lessons := exam.get("lessons"):
        said.append(f"With its lessons the model made {lessons['with_bps']:+,.0f} bps in the exam, without them {lessons['without_bps']:+,.0f}. "
                    f"The version {'with' if lessons['used'] else 'without'} lessons goes on.")
    said.append(f"{len(looks['seen'])} of {len(looks['months'])} exam months were seen before, by an earlier round or by research.")
    if learning := exam.get("learning_on"):
        said.append(learning["said"])
    said += [exam["paired"][name] for name in ("said", "costs_said") if name in (exam.get("paired") or {})]   # a research round's two accounts
    if empty:
        said.append(f"Inputs that are always empty in the old years: {', '.join(empty)}.")
    if partly:
        said.append(f"Inputs that are often empty in the old years, with how much is there: {', '.join(partly)}.")
    return said + [f"Not taught: {name}. {row['why_not']}." for name, row in report["strategies_learned"].items() if row.get("why_not")]


def learned_on(exam, months):
    """Did learning on every month earn more than the same model left as it was? Said only after more profit in total and in at
    least two of every three months. A few months are weak proof, so it never decides which model is the best."""
    frozen = exam.against("model", "reference")
    on, fixed = (per_month(months, frozen, arm) for arm in ("model", "reference"))
    total = {name: {key: sum(row[key] for row in arm.values()) for key in ("trades", "net_bps")} for name, arm in (("on", on), ("fixed", fixed))}
    better = sum(on[month]["net_bps"] > fixed[month]["net_bps"] for month in months)
    yes = total["on"]["net_bps"] > total["fixed"]["net_bps"] and 3 * better >= 2 * len(months)
    return {**total, "months": {month: {"on": on[month], "fixed": fixed[month]} for month in months}, "better_months": better, "yes": yes,
            "said": f"The twin that learned on every month made {total['on']['net_bps']:+,.0f} bps after costs in {total['on']['trades']:,} trades, the same "
                    f"model left as it was {total['fixed']['net_bps']:+,.0f} in {total['fixed']['trades']:,}. It was better in {better} of {len(months)} months: "
                    + ("learning on helps." if yes else "no proof that learning on helps.") + f" {len(months)} months are weak proof."}


def _side(*side):   # in a child process, once
    global _SIDE
    _SIDE = side


def _from_disk(path):
    from engine.learning import compass_round

    return _decided(compass_round.read_part(path), *_SIDE, lambda: None)


def _decided(part, exam, runtime, reference, check):
    """Every arm on one part, with codes of its own (Exam._add gives them the exam's) and the model's decisions as gzip."""
    one, text = copy.copy(exam), io.BytesIO()
    one.names, one.left_out = {}, {"opportunities": 0, "trades": Counter()}
    with gzip.open(text, "wt", encoding="utf-8", newline="\n") as out:
        rows, choices = one._numbers(part, one._decide(runtime, part["opportunities"], reference), out, check)
    return rows, choices, one.names, one.left_out, part.get("clock"), text.getvalue()


class Exam:
    """parts: read twice, so a list or a ReplayPhase, not a generator. runtime, twin and reference: see decisions(). Of the model
    and its twin (the same without its lessons) the one that earned more over the window goes on: judged."""

    ROW = np.dtype([("ms", "i8"), ("coin", "i4"), ("lost", "?")])
    CHOICE = np.dtype([("pick", "i4"), ("regime", "i2"), ("why", "i2"), ("scored", "?"), ("side", "i1"), ("score", "f8"), ("end", "i8")])

    def __init__(self, parts, window, runtime, *, reference, best, out, check, cutoff_ms, cap, twin=None, protected=(), workers=1):
        from engine.learning import compass_round

        self.best, self.window = best, window
        self.limits = {"cutoff_ms": cutoff_ms, "cap": cap, "protected": protected}
        self.names, self.clock, self.left_out = {}, None, {"opportunities": 0, "trades": Counter()}
        self.twin = twin
        names = [name for name in ARMS if {"best": best.get("policy"), "twin": twin}.get(name, True)]
        rows, arms = [], {name: [] for name in names}
        side, paths = (self, runtime, reference), [(path,) for path in getattr(parts, "paths", ())]
        for got in (compass_round.in_children(_from_disk, paths, workers, _side, side, check) if min(workers, len(paths)) > 1
                    else (_decided(part, *side, check) for part in parts)):
            check()
            numbers, choices = self._add(*got, out)
            rows.append(numbers)
            for name in names:
                arms[name].append(choices[name])
        self.table = np.concatenate(rows or [np.empty(0, self.ROW)])
        self.arms = {name: np.concatenate(arms.pop(name) or [np.empty(0, self.CHOICE)]) for name in names}
        # the parts come coin by coin; the position limit reads one clock, and coins of one minute in the order of their ids
        by_name = self._list("coin")
        rank = np.empty(len(by_name), dtype=np.int32)
        rank[sorted(range(len(by_name)), key=by_name.__getitem__)] = np.arange(len(by_name))
        self.order = np.lexsort((rank[self.table["coin"]], self.table["ms"]))
        self.held = {name: self._admitted(name) for name in names}
        if "best" in names:   # only on what the best model has not learned from
            for name in ("model", "twin") if twin else ("model",):
                self.held[f"{name} against best"] = self._admitted(name, best["policy"]["cutoff_ms"])
        self._read_back(parts, check)
        self.judged, self.lessons = "model", None
        if twin:
            both = compass_report.performance(*self._performed(self.against("model", "twin")))
            nets = {name: both[arm]["net_bps"] for name, arm in (("model", "model"), ("twin", "fixed_reference"))}
            self.judged = "twin" if nets["twin"] > nets["model"] else "model"
            self.lessons = {"used": self.judged == "model", "with_bps": nets["model"], "without_bps": nets["twin"]}

    def _code(self, kind, value):
        return self.names.setdefault(kind, {}).setdefault(value, len(self.names[kind]))

    def _add(self, rows, choices, names, left_out, clock, text, out):
        """One part's numbers with the exam's own codes, given in the order the parts come."""
        out.write(text)   # gzip parts may simply follow each other in one file
        self.left_out["opportunities"] += left_out["opportunities"]
        self.left_out["trades"].update(left_out["trades"])
        self._count(clock)
        at = {kind: np.array([self._code(kind, value) for value in values]) for kind, values in names.items()}
        if len(rows):
            rows["coin"] = at["coin"][rows["coin"]]
        for mine in choices.values():
            if len(mine):
                mine["regime"], mine["why"] = at["regime"][mine["regime"]], at["why"][mine["why"]]
            chosen = mine["pick"] >= 0
            if chosen.any():
                mine["pick"][chosen] = at["pick"][mine["pick"][chosen]]
        return rows, choices

    def _list(self, kind):
        return list(self.names.get(kind, ()))

    def _numbers(self, part, decisions, out, check):
        lo, hi = self.window
        opps = part["opportunities"]
        if any(not lo <= opp["decision_ms"] < hi for opp in opps):
            raise ValueError("a held-out opportunity fell outside the frozen evaluation interval")
        labels, at = compass_report.index(part["rows"]), {opp["opportunity_id"]: i for i, opp in enumerate(opps)}
        rows, choices = np.zeros(len(opps), self.ROW), {}
        for i, opp in enumerate(opps):
            rows[i]["ms"], rows[i]["coin"] = opp["decision_ms"], self._code("coin", opp["opportunity_id"].rsplit(":", 1)[0] + ":")
        for name, decided in decisions:
            mine = choices[name] = np.zeros(len(opps), self.CHOICE)
            mine["pick"] = -1
            n = 0
            for n, decision in enumerate(decided, 1):
                if n % 8192 == 1:
                    check()
                if name == "model":
                    out.write(json.dumps(decision, allow_nan=False, sort_keys=True) + "\n")
                i, choice = at[decision["opportunity_id"]], decision["selected"]
                pick, side, score, end = -1, 0, 0.0, 0
                if choice:
                    key = compass_report.action(decision["opportunity_id"], choice)
                    pick, score = self._code("pick", key[1:]), choice["score_bps"]
                    side = compass_report.signal_side(opps[i], choice) or 0
                    label = compass_report.outcome(labels.get(key), key, opps[i])
                    end = compass_report.closes(label, decision["decision_ms"], **self._times())
                    if not compass_report.settles(label, decision["decision_ms"], **self._times()):
                        rows[i]["lost"] = True
                        self.left_out["trades"][name] += 1
                mine[i] = (pick, self._code("regime", decision["regime"]), self._code("why", decision["skip_reason"]),
                           any(s["score_bps"] is not None for s in decision["scores"]), side, score, end)
            if name != "best" and n != len(opps):
                raise ValueError("held-out replay returned an incomplete opportunity roster")
        self.left_out["opportunities"] += int(rows["lost"].sum())
        return rows, choices

    def _times(self):
        return {name: self.limits[name] for name in ("cutoff_ms", "protected")}

    def _decide(self, runtime, opps, reference):
        yield "model", decisions(runtime, opps)
        if self.twin:
            yield "twin", decisions(self.twin, opps)
        yield "reference", decisions(reference, opps)
        if self.best.get("policy"):   # only on what it has not learned from either
            yield "best", decisions(self.best["runtime"], [opp for opp in opps if opp["decision_ms"] > self.best["policy"]["cutoff_ms"]])

    def _admitted(self, name, after=None):
        """Which opportunities this arm holds a place for, under its own position limit."""
        from engine.decisions import executable

        table, mine = self.table[self.order], self.arms[name][self.order]
        offered = (mine["pick"] >= 0) & ~table["lost"]
        if after is not None:
            offered &= table["ms"] > after
        table, mine, held = table[offered], mine[offered], np.zeros(len(self.table), dtype=bool)
        held[self.order[offered]] = executable.view(np.zeros(len(mine), dtype=np.int8), table["coin"], table["ms"],
                                                    mine["end"], mine["score"], self.limits["cap"], mine["side"])
        return held

    def _read_back(self, parts, check):
        """The signal and the result of every trade that got a place in any arm, and of what the others chose there."""
        needed, picks, start = np.logical_or.reduce(list(self.held.values())), self._list("pick"), 0
        self.rows, self.opportunities, self.ids = [], {}, {}
        for part in parts:
            check()
            opps, wanted = part["opportunities"], {}
            for i in np.flatnonzero(needed[start:start + len(opps)]).tolist():
                self.ids[start + i] = opps[i]["opportunity_id"]
                for mine in self.arms.values():
                    if (pick := int(mine["pick"][start + i])) >= 0:
                        wanted[opps[i]["opportunity_id"], *picks[pick]] = opps[i]
            start += len(opps)
            labels = {key: row for row in part["rows"]
                      if (key := compass_report.action(row["opportunity"]["opportunity_id"], row)) in wanted}
            for key in sorted(wanted):
                self._keep(key, wanted[key], labels.get(key))
        if start != len(needed):
            raise ValueError("the held-out parts changed while the exam read them")

    def _keep(self, key, opp, label):
        kept = self.opportunities.setdefault(
            key[0], {"opportunity_id": key[0], "decision_ms": opp["decision_ms"], "signals": []})
        if all((s["strategy"], s["settings_id"]) != key[1:3] for s in kept["signals"]):
            kept["signals"] += [{**s, "inputs": {"side": (s.get("inputs") or {}).get("side")}} for s in opp["signals"]
                                if (s["strategy"], s["settings_id"]) == key[1:3]]
        if label is not None:
            self.rows.append({**label, "opportunity": kept})

    def _count(self, clock):
        if clock is None:
            return
        if self.clock is None:
            self.clock = {name: Counter() if isinstance(value, dict) else 0 for name, value in clock.items()}
            self.clock["compact"] = {}
        for name, value in clock.items():
            if name == "compact":
                for regime, counts in value.items():
                    self.clock["compact"].setdefault(regime, Counter()).update(counts)
            elif isinstance(value, dict):
                self.clock[name].update(value)
            else:
                self.clock[name] += value

    def against(self, arm, other):
        """Both arms on the same opportunities, each with its own position limit."""
        held, after, clock = self.held[arm] | self.held[other], np.ones(len(self.table), dtype=bool), self.clock
        if other == "best":
            after, clock = self.table["ms"] > self.best["policy"]["cutoff_ms"], None
            held = (self.held[f"{arm} against best"] | self.held["best"]) & after
        full = self.order[held[self.order]].tolist()
        # Trades the limit refused take no place, so the limit gives the same answer without the ones not read back.
        frozen = compass_report.freeze(self._decisions(arm, full), self.rows, self._decisions(other, full), self.opportunities,
                                       clock={}, **self.limits)
        frozen["cohort"] += self._counted(arm, after & ~held)
        if clock is None:
            del frozen["clock"]
            return frozen
        return {**frozen, "clock": clock}

    def _performed(self, frozen):
        return frozen["cohort"], {tuple(row["action"]): row for row in frozen["settled"]}, self.limits["cap"]

    def _decisions(self, name, rows):
        picks, regimes, why = self._list("pick"), self._list("regime"), self._list("why")
        for i in rows:
            mine = self.arms[name][i]
            chosen = dict(zip(("strategy", "settings_id", "exit_variant"), picks[mine["pick"]])) if mine["pick"] >= 0 else None
            yield {"opportunity_id": self.ids[i], "decision_ms": int(self.table["ms"][i]), "regime": regimes[mine["regime"]],
                   "selected": chosen and {**chosen, "score_bps": float(mine["score"])}, "skip_reason": why[mine["why"]],
                   "scores": [{"score_bps": 0.0}] if mine["scored"] else []}

    def _counted(self, name, rows):
        """The opportunities where neither arm holds a trade: one record per kind, with how many there were."""
        mine, table, regimes, why = self.arms[name], self.table, self._list("regime"), self._list("why")
        reason = np.where(table["lost"], -2, np.where(mine["pick"] >= 0, -1, mine["why"]))[rows]
        kinds, counts = np.unique(np.stack([mine["regime"][rows], reason, mine["scored"][rows]]), axis=1, return_counts=True)
        return [{"count": n, "regime": regimes[regime], "reason": {-2: NO_RESULT, -1: "trading limit"}.get(r) or why[r],
                 "scored": bool(scored), "model": None, "reference": None}
                for (regime, r, scored), n in zip(kinds.T.tolist(), counts.tolist())]

    def _not_unseen(self, months):
        """Which exam months the best model learned from, and on which it became the best: there its number is not unseen."""
        span = {month: (holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 1))) for month in months}
        lo, hi = self.best["chosen_on"]
        return {"learned_from_months": [m for m, (a, _) in span.items() if a <= self.best["policy"]["cutoff_ms"]],
                "chosen_on_months": [m for m, (a, b) in span.items() if a < hi and lo < b]}

    def compared(self, baseline, result, looks, tries):
        """Per month and in total, after costs. A trade counts in the month it was decided in."""
        months = partial(per_month, looks["months"])
        middle = compass_windows.half(self.window)

        def halves(arm):
            if middle and "months" in arm:
                at = holdout._day(middle)[:7]
                arm["halves"] = [{key: sum(row[key] for month, row in arm["months"].items() if (month >= at) is late)
                                  for key in ("trades", "net_bps")} for late in (False, True)]
            return arm

        def scored(frozen, **options):
            return compass_report.performance(*self._performed(frozen), clock=frozen.get("clock"), **options)

        arms = {"model": {**result["model"], "months": months(baseline, "model")},
                "reference": {**result["fixed_reference"], "months": months(baseline, "reference")}}
        names = ARMS
        if self.twin:   # the version that did not go on, beside the one that did
            frozen = self.against(self.judged, "twin" if self.judged == "model" else "model")
            arms["twin"] = {**scored(frozen)["fixed_reference"], "months": months(frozen, "reference")}
            if not self.lessons["used"]:
                names = {**ARMS, "model": "the new model (without its lessons)", "twin": "the new model with its lessons"}
        arms["best"] = {"status": "unavailable", "reason": self.best.get("why") or "it learned from all of these months"}
        if "best" in self.arms and (self.table["ms"] > self.best["policy"]["cutoff_ms"]).any():
            frozen = self.against(self.judged, "best")
            duel = scored(frozen, earlier_looks=tries, fresh=looks["fresh"], half_ms=middle)
            arms["best"] = {"round_id": self.best["round_id"], "from_ms": self.best["policy"]["cutoff_ms"] + 1,
                            **duel["fixed_reference"], "months": months(frozen, "reference"),
                            "new_model_on_the_same_trades": duel["model"], "difference": duel["paired_net_delta_bps"],
                            "verdict": duel["verdict"], **self._not_unseen(looks["months"])}
        return {"window": list(self.window), "half_ms": middle, "names": names, "strategies": by_strategy(baseline), **({"lessons": self.lessons} if self.twin else {}),
                "arms": {name: halves(arm) for name, arm in arms.items()}, "looks": looks,
                "left_out": {**self.left_out, "of": len(self.table)}}
