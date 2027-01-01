"""Can the teaching learn at all? Asked first in every round, before the long steps, of the very fit the round will use.

One in sixteen saved coin-months gets results in which nothing can be known: the real results with a sign that is drawn once a
week, so big moves and good and bad weeks stay. Then 40 bps are planted on the 2% of the signals with the highest last minute.
The fit must find them in half a year it did not learn from, and must pick nearly nothing when nothing is planted.
"""
from pathlib import Path

from engine.learning import evidence, fit_history

FAILS = "The teaching does not work"
ONE_IN, FEWEST, COST_BPS, EDGE_BPS, PLANTED, JUDGE_WEEKS = 16, 50, -19.0, 40.0, .02, 26
FOUND, QUIET, TREES, TRIES = .10, .005, 10, 3   # the share of the planted signals that must be found; the most it may pick in noise


class Fails(Exception):
    """The round ends here as finished: nothing is learned, examined or published. Saved results stay."""


def at_hand(parts, before):
    """Every sixteenth pre-cutoff part from the history selected for this round."""
    chosen = sorted(name for name in parts if Path(name).name[:7] < before)[::ONE_IN]
    return {name: parts[name] for name in chosen}


def ask(train, parts, costs, actions, deadline_ms, check=lambda: None):
    """Return the teaching result for the selected history sample."""
    import numpy as np

    from engine.decisions import round_decision, strategy_selector

    history = fit_history.opened({"parts": parts, "span": [0, deadline_ms]}, train, costs, actions, deadline_ms)
    roster = round_decision.actions_by_id(actions)
    codes, column = strategy_selector._round_action_codes(roster), round_decision.FEATURES.index("ret_1_bps")
    until, rows = deadline_ms - JUDGE_WEEKS * evidence.WEEK_MS, {}
    stop = until - fit_history.RECIPE["stop_weeks"] * evidence.WEEK_MS
    for name, sha in parts.items():
        check()
        part = fit_history.read(Path(train) / name, sha)
        fit_history.priced(history, name, part, roster, codes)
        keep, numbers = fit_history.select(part, roster, codes, (0, deadline_ms), deadline_ms)
        # select ensures decision <= exit <= known, so known < stop is exactly the fit's learning split.
        rows[name] = keep, numbers, part["ms"][keep], part["x"][keep, column], part["known"][keep] < stop
    numbers, ms, last, learn = (np.concatenate([row[i] for row in rows.values()]) for i in (1, 2, 3, 4))
    real = np.concatenate([history["nets"][name][row[0]] for name, row in rows.items()]).astype(np.float64)
    learning_actions = numbers[learn].astype(int)
    counts = np.bincount(learning_actions, minlength=len(codes))
    per = np.bincount(learning_actions, real[learn], minlength=len(codes)) / np.maximum(1, counts)
    beside, week = real - per[numbers.astype(int)], ms // evidence.WEEK_MS
    threshold = np.nanquantile(last[learn], 1 - PLANTED) if learn.any() else np.nan
    planted = last > threshold

    def picks(results):
        """What a fit on these results expects to earn, in the half year it did not learn from."""
        check()
        nets, start = {}, 0
        for name, row in rows.items():
            nets[name] = np.full(len(history["nets"][name]), np.nan, dtype=np.float32)
            nets[name][row[0]] = results[start:start + len(row[0])]
            start += len(row[0])
        booster, said = fit_history.fit({**history, "nets": nets}, actions=actions, deadline_ms=until)
        chosen = []
        for name, (keep, number, when, _, _) in rows.items():
            late = when >= until
            expected = np.empty(0)
            if late.any():
                part = fit_history.read(Path(train) / name, parts[name])
                expected = booster.predict(fit_history.inputs(part["x"][keep[late]], number[late]))
            mine = np.zeros(len(keep), dtype=bool)
            mine[late] = expected > said["margin_bps"]
            chosen.append(mine)
        return np.concatenate(chosen), said["trees"]

    tries, judged = [], ms >= until
    for seed in range(1, TRIES + 1):
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=int(week.max()) + 1)
        noise = COST_BPS + beside * signs[week]
        found, trees = picks(noise + EDGE_BPS * planted)
        quiet, _ = picks(noise)
        true = float((COST_BPS + EDGE_BPS * planted[found]).mean()) if found.any() else None
        got = {"trees": trees, "found": round(float(planted[found].sum() / max(1, planted[judged].sum())), 4), "picks_earn_bps": true and round(true, 1),
               "picked_in_noise": round(float(quiet[judged].mean()), 5)}
        got["passed"] = trees >= TREES and got["found"] >= FOUND and (true or 0) > 0 and got["picked_in_noise"] <= QUIET
        tries.append(got)
        good = sum(one["passed"] for one in tries)
        if good == 2 or len(tries) - good == 2:   # one try can be bad or good luck: two of three decide
            break
    best = tries[-1]
    said = (f"{len(tries)} tests on {int((~judged).sum()):,} signals with {EDGE_BPS:.0f} bps planted on {PLANTED:.0%} of them. In the last one it found "
            f"{best['found']:.0%} of the planted signals in {best['trees']} trees, and picked {best['picked_in_noise']:.2%} where nothing was planted.")
    return {"passed": good == 2, "tries": tries, "rows": len(ms), "said": f"The teaching works. {said}" if good == 2 else
            f"{FAILS}. {said} Nothing was learned, examined or published in this round. Saved results are kept."}
