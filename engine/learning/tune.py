"""Optuna tunes the one model's settings (LightGBM's hyperparameters), a small fixed number of tries.

    <agent python>  tools\\tune.py --tune      the search; writes models\\tuned\\params_<rule>.json
    <bot python>    tools\\tune.py --judge     the one model with the best settings, through the same tests as any other

Where it may look: only the learning side of the newest table, the part before the champion test's test period
(ta.split), with the 14-day gap. There it runs a walk-forward of TUNE_MONTHS months (learn on the past, take the next
month's trades the model expects to win) for each try, and keeps the settings whose taken trades did best after costs.
So the champion test's trades and the months the walk-forward reports are never seen by the search.
Then --judge trains the one model with those settings on the usual split and holds it to the champion test against
the model in place, and runs the walk-forward of its recipe over the usual months. Only a winner takes the place, as
in the learning round (the champion kept under its date), and it then still has to pass the final exam before
the paper test; a loser moves to models\\afgevallen. Nothing changes in Live: the bots read the model at their start, to
observe only.
Optuna and the search's LightGBM live in the agent's Python (.venv-agent, B124; or C:/example); the bot's .venv has no Optuna.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_output, atomic_write  # noqa: E402   B71: one safe write with the Windows retry
import walk_forward as wf  # noqa: E402  the table reading and the walk-forward masks; also the agent's requests stand-in
ta = wf.ta

TRIALS = 40              # tries, bounded by the time budget (was 12); the luck guard counts each try
TOOK = 10                # --judge's exit code when the tuned model took the place (auto_train.TUNED_WON)
LOST = 11                # --judge's exit code when it sat the champion test and the champion stays (auto_train.TUNED_LOST)
UNTESTED = "OPTUNA (B30): nothing to test"
TUNE_MONTHS = 3          # walk-forward months on the learning side, per try
LEAST = 300              # a try whose taken trades are fewer than this counts as no good
SEED = 7
SPACE = {"num_leaves": (7, 63), "min_data_in_leaf": (300, 5000), "learning_rate": (0.01, 0.1),
         "feature_fraction": (0.5, 1.0), "lambda_l2": (0.1, 30.0),   # around ta.PARAMS
         "bagging_fraction": (0.5, 1.0), "lambda_l1": (0.01, 10.0)}  # two more


def params_file(models: Path, rule: str) -> Path:
    return Path(models) / "tuned" / f"params_{rule}.json"


def learning_side(ts) -> int:
    """The end of what the search may read: the champion test's test period begins at ta.split's border."""
    return int(ta.split(ts)[3]) - ta.GAP


def score(data: Dict[str, Any], params: Dict[str, Any], months, side: int) -> tuple:
    """(mean net bps of the trades taken, how many) over these walk-forward months, with these settings; no trade
    decided at or after `side` is read."""
    X, y, ts, _strat = ta.arrays(data)
    return _score_arrays(X, y, ts, data["inputs"], params, months, side)


def _score_arrays(X, y, ts, inputs, params, months, side):
    import numpy as np

    taken = []
    for _name, start, end in months:
        fit, val, test = wf.masks(ts, start, end)
        test &= ts < side   # the last month may run past the border
        if min(fit.sum(), val.sum(), test.sum()) < wf.LEAST:
            continue
        p = ta.fit_booster(X, y, fit, val, inputs, params).predict(X[test])
        taken.append(y[test][np.asarray(p) > 0])
    got = np.concatenate(taken) if taken else np.zeros(0)
    return (float(got.mean()) if len(got) else None), int(len(got))


def _run_study(X, y, ts, side, max_minutes, trials, *, inputs=None, proceed=None):
    import optuna

    inputs = ta.INPUTS if inputs is None else inputs
    months = wf.months_of(ts[ts < side], TUNE_MONTHS)
    tried: List[Dict[str, Any]] = []

    def objective(trial) -> float:
        if proceed is not None:
            proceed()
        lo = lambda k: SPACE[k][0]  # noqa: E731
        hi = lambda k: SPACE[k][1]  # noqa: E731
        mine = {"num_leaves": trial.suggest_int("num_leaves", lo("num_leaves"), hi("num_leaves"), log=True),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", lo("min_data_in_leaf"), hi("min_data_in_leaf"),
                                                      log=True),
                "learning_rate": trial.suggest_float("learning_rate", lo("learning_rate"), hi("learning_rate"), log=True),
                "feature_fraction": trial.suggest_float("feature_fraction", lo("feature_fraction"), hi("feature_fraction")),
                "lambda_l2": trial.suggest_float("lambda_l2", lo("lambda_l2"), hi("lambda_l2"), log=True),
                "bagging_fraction": trial.suggest_float("bagging_fraction", lo("bagging_fraction"), hi("bagging_fraction")),
                "lambda_l1": trial.suggest_float("lambda_l1", lo("lambda_l1"), hi("lambda_l1"), log=True)}
        bps, n = _score_arrays(X, y, ts, inputs, {**ta.PARAMS, **mine}, months, side)
        tried.append({"params": mine, "net_bps": None if bps is None else round(bps, 2), "trades": n})
        print(f"  try {len(tried)}: {'no trades' if bps is None else f'{bps / 100:+.3f}% per trade'} ({n})", flush=True)
        return bps if bps is not None and n >= LEAST else -1e9

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials, timeout=max_minutes * 60)
    best = max(tried, key=lambda t: (t["trades"] >= LEAST, t["net_bps"] if t["net_bps"] is not None else -1e9))
    return {"optuna": optuna.__version__,
           "read_until_ms": side, "months": [m for m, _a, _b in months], "trials": tried,
           "params": {**ta.PARAMS, **best["params"]}, "net_bps": best["net_bps"], "trades": best["trades"],
           "usable": best["trades"] >= LEAST and best["net_bps"] is not None}


def tune(table: Path, models: Path, max_minutes: float, trials: int = TRIALS, *, worker_root=None) -> Dict[str, Any]:
    """The search. Writes and returns models/tuned/params_<rule>.json."""
    data = ta.read(table)
    X, y, ts, _strat = ta.arrays(data)
    side = learning_side(ts)
    result = None
    if worker_root is not None and tuple(data["inputs"]) == tuple(ta.INPUTS):
        from tools.worker_farm import tune_work

        result = tune_work.dispatch(worker_root, X, y, ts, side, max_minutes, trials)
    if result is None:
        result = _run_study(X, y, ts, side, max_minutes, trials, inputs=data["inputs"])
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, **result}
    p = params_file(models, ta.rule_of(table))
    atomic_write(p, json.dumps(out, indent=1))
    return out


def judge(table: Path, models: Path, out_dir: Path, report: Path | None = None, *, b406=False) -> tuple:
    """The tuned one model through the champion test (and the walk-forward of its recipe). (one line, also added to
    the round's report; whether it took the place)."""
    import champion_test as ct
    import learning_round as lr
    rule = ta.rule_of(table)
    got = json.loads(params_file(models, rule).read_text(encoding="utf-8")) if params_file(models, rule).exists() else {}
    took = False
    if got.get("table") != table.name or not got.get("usable"):
        line = UNTESTED + (" (no usable settings for this table)" if got else " (no search yet)")
    else:
        data = ta.read(table)
        booster, meta, text = ta.train(data, got["params"])
        found, taken = wf.walk(data, ["breakout", "lightgbm"], params=got["params"])
        walked = {k: wf.summary(found, k, v) for k, v in taken.items()}
        mine = Path(models) / "uitdager" / f"lightgbm_all_{rule}.txt"
        mine.parent.mkdir(parents=True, exist_ok=True)
        with atomic_output(mine) as draft:
            booster.save_model(str(draft), num_iteration=booster.best_iteration)
        atomic_write(mine.with_suffix(".json"), json.dumps({**meta, "table": table.name, "costs": "fixed", "tuned": {
            k: got[k] for k in ("made", "optuna", "months", "net_bps", "trades")}, "walk_forward": {
                "table": table.name, "models": walked}}, indent=1))
        place = Path(models) / f"lightgbm_all_{rule}.txt"
        from engine.learning import learned_loop
        pin = learned_loop.active_bundle(Path(models).parent) if b406 else None
        control = learned_loop.bundle_path(Path(models).parent, pin) / learned_loop.ENTRY if pin else place

        demo_candidate, complete_candidate = learned_loop.try_publish_candidate(Path(models).parent, mine) if b406 else (None, False)
        champions = ["breakout", "massa", *([str(control)] if control.exists() else [])]
        test, won = ct.run(table, str(mine), champions, label="tuned")
        stamp = time.strftime("%Y%m%d-%H%M")
        atomic_write((Path(out_dir) / f"toets_tuned_{rule}_{stamp}.txt"), text + "\n" + test)
        took = bool(won[-1] if control.exists() else won[0])   # as the learning round: the champion, else Live's way
        if demo_candidate:
            learned_loop.record_candidate_comparison(Path(models).parent, demo_candidate, took, complete_candidate)
        if demo_candidate and not complete_candidate:
            lr._move(mine, Path(models) / "afgevallen" / f"{mine.stem}_tuned_paper_{stamp}{mine.suffix}")
            line = "OPTUNA (B30): Demo is running the tuned entry model. Exam admission needs fitted exit choice and timing."
        elif took and (control.exists() or b406):   # it waits for the final exam (queued behind one already waiting)
            slot = lr.wait_for_exam(Path(models), place, mine, control=control)
            where = "waits" if slot == lr.waiting_path(models, place) else "is queued (B279) behind the one waiting"
            line = (f"OPTUNA (B30): the tuned one model WON the champion test, is frozen and {where} for the final exam "
                    f"(B145, the rolling window); the champion keeps its place until it passes. Live is unchanged. "
                    f"Walk-forward of its recipe: {wf._said(walked.get('lightgbm'))}")
        elif took:   # no champion yet: it takes the empty place, to watch, as the learning round does
            lr._move(mine, place)
            line = (f"OPTUNA (B30): the tuned one model WON the champion test and takes the empty place. Walk-forward "
                    f"of its recipe: {wf._said(walked.get('lightgbm'))}")
        else:
            lr._move(mine, Path(models) / "afgevallen" / f"{mine.stem}_tuned_{stamp}{mine.suffix}")
            line = "OPTUNA (B30): the tuned one model lost the champion test; the champion stays."
    if report and Path(report).exists():
        with open(report, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return line, took


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Optuna tunes the one model's settings (read-only for the bots).")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--tune", action="store_true")
    what.add_argument("--judge", action="store_true")
    ap.add_argument("--b406", action="store_true")
    ap.add_argument("--table", default="")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--report", default="", help="with --judge: add the line to this report")
    ap.add_argument("--max-minutes", type=float, default=60.0, help="with --tune: the search stops after this long")
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir), a.table)
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 1
    if a.tune:
        try:
            got = tune(table, Path(a.models), a.max_minutes, worker_root=ROOT)
        except ModuleNotFoundError as e:
            print(f"  Optuna: {e.name} is not installed here; skipped", flush=True)
            return 0
        except ValueError as e:
            print(f"  Not tuned: {e}", flush=True)
            return 1
        print(f"  Optuna: {len(got['trials'])} tries on {', '.join(got['months'])}; best "
              + (f"{got['net_bps'] / 100:+.3f}% per trade ({got['trades']})" if got["usable"] else "none usable"), flush=True)
        return 0
    try:
        line, took = judge(table, Path(a.models), Path(a.out_dir), Path(a.report) if a.report else None, b406=a.b406)
    except ValueError as e:
        print(f"  The tuned model could not be tested: {e}", flush=True)
        return 1
    print(line, flush=True)
    return TOOK if took else 0 if line.startswith(UNTESTED) else LOST


if __name__ == "__main__":
    sys.exit(main())
