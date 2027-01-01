"""Adaptive Random Forest: River's ARFClassifier, its own ADWIN drift detection on, learns the replayed trades one
at a time. It only competes with the champion: nothing loads it and it never takes a model's place. A win is only
reported; the owner decides.

    <agent python> tools\\online_forest.py --train     learn from the newest table, write models\\arf\\
    <bot python>   tools\\online_forest.py --judge     the champion test, as for the XGBoost and CatBoost challengers

Same table, live-only inputs and net result as tools/boosters.py, read with the same code. River lives in the agent's
own Python (.venv-agent, B124; or C:/example), never in the bot's .venv, so --train also writes the forest's answers (.npy) for --judge.
In time order, predict first, then learn (prequential). A trade is learned only 14 days after its decision, when its
result is surely known: learning it at once would show the forest what has not happened yet.
River's classifier learns win or lose. The answer is the expected result: chance x average win - (1 - chance) x
average loss, so above zero means "take it", as for the other models.
No key, no orders, no internet.
shortcut: a forest learns one trade at a time, so it learns LEARN trades and answers SCORE test trades, both spread
evenly over the table's period; the champion test counts a trade without an answer as not taken.
a pool desktop may run the stream (first_rows, first_half); POOL_LEAD reads its forest and answers back (second_half),
and every answer is fit_stream's own.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_output, atomic_write  # noqa: E402
import boosters  # noqa: E402  the same table reading; it also makes the bot code importable in the agent's Python
ta = boosters.ta

TITLE = "Adaptive Random Forest"
TREES, SEED = 10, 7
GRACE, DEPTH = 1000, 6            # small trees: River's own settings grew a forest of hundreds of MB that crawled
LEARN, SCORE = 400_000, 800_000   # trades; about 10 minutes with the table's reading
KEEP = 5                          # runs kept in models/arf; older ones move to models/afgevallen/arf
FILES = (".json", ".npy", ".pkl", ".exam.npy")   # the last: legacy run archives


def make_forest(n_inputs: int) -> Tuple[Any, str]:
    """(a new forest, River's version). ModuleNotFoundError where River is not installed."""
    import river
    from river import forest
    return (forest.ARFClassifier(n_models=TREES, max_features=max(2, round(math.sqrt(n_inputs))), seed=SEED,
                                 grace_period=GRACE, max_depth=DEPTH, leaf_prediction="mc",
                                 nominal_attributes=["strategy"]), river.__version__)


def spread(mask, most: int):
    """At most `most` of the rows in mask (in time order), evenly spread over them."""
    import numpy as np
    rows = np.flatnonzero(mask)
    return rows if len(rows) <= most else rows[np.linspace(0, len(rows) - 1, most).astype(np.int64)]


def stream(forest, names, X, net, ts, learn, score, stop_at: float, gap: int = ta.GAP, *, proceed=None,
           carry=None) -> Tuple[Any, int, int]:
    """Goes through the rows to learn (learn) and to answer (score) in time order. Each gets its answer before it is
    learned, and learning waits `gap` ms. Returns (answer per table row, NaN where none; trades learned; the decision
    time from which learning stopped because the time was up, None if it did not).
    carry (a dict) is the learning so far, read at the start and written at the end: with that stream's forest,
    a stream goes on where another ended."""
    import numpy as np
    out = np.full(len(net), np.nan, dtype=np.float32)
    row = lambda i: {n: float(v) for n, v in zip(names, X[i]) if v == v}   # an unknown value is left out  # noqa: E731
    order = lambda rows: rows[np.argsort(ts[rows], kind="stable")]  # noqa: E731
    queue = order(np.asarray(learn))
    visit = order(np.union1d(learn, score))
    carry = {} if carry is None else carry
    j, learned, stopped = 0, carry.get("learned", 0), carry.get("stopped")
    sums, counts = carry.get("sums", [0.0, 0.0]), carry.get("counts", [0, 0])   # of the losses [0] and the wins [1]
    for k, i in enumerate(visit):
        if proceed is not None and k % 1_000 == 0:
            proceed()
        while j < len(queue) and ts[queue[j]] <= ts[i] - gap:
            if stopped is None and learned % 100 == 0 and time.time() >= stop_at:
                stopped = int(ts[queue[j]])
            if stopped is None:
                n = queue[j]
                won = int(net[n] > 0)
                forest.learn_one(row(n), won)
                sums[won] += abs(float(net[n]))
                counts[won] += 1
                learned += 1
            j += 1
        if learned:
            p = forest.predict_proba_one(row(i)).get(1, 0.0)
            loss, win = (sums[w] / counts[w] if counts[w] else 0.0 for w in (0, 1))
            out[i] = p * win - (1 - p) * loss
        else:
            out[i] = 0.0   # knows nothing yet: takes nothing
        if k and k % 50_000 == 0:
            print(f"  {k} of {len(visit)} trades, {learned} learned", flush=True)
    carry.update(learned=learned, stopped=stopped, sums=sums, counts=counts)
    return out, learned, stopped


def _score(answers, net, rows) -> Dict[str, Any]:
    """Over these rows: all of them, and the ones the forest would take."""
    chosen = net[rows][answers[rows] > 0]
    return {"n_test": int(len(rows)), "avg_net_bps_all": round(float(net[rows].mean()), 2) if len(rows) else None,
            "n_expected_positive": int(len(chosen)),
            "avg_net_bps_expected_positive": round(float(chosen.mean()), 2) if len(chosen) else None}


def keep_newest(folder: Path, keep: int = KEEP) -> None:
    """The newest runs stay; older ones move to afgevallen/arf beside this folder."""
    old = sorted(folder.glob("arf_*.json"), key=lambda f: (f.stat().st_mtime, f.name), reverse=True)[keep:]
    to = folder.parent / "afgevallen" / "arf"
    for meta in old:
        to.mkdir(parents=True, exist_ok=True)
        for f in (meta.with_suffix(s) for s in FILES):
            if f.exists():
                f.replace(to / f.name)


def fit_stream(X, net, ts, inputs, stop_at, *, proceed=None):
    """Fit the same chronological stream on the controller and on a desktop."""
    import numpy as np

    _fit, _val, test, cut = ta.split(ts)
    forest, version = make_forest(len(inputs))
    learn = spread(np.ones(len(net), dtype=bool), LEARN)
    score = spread(test, SCORE)
    n = len(net)
    options = {"proceed": proceed} if proceed is not None else {}
    answers, learned, stopped = stream(
        forest, inputs, X, net, ts, learn, score, stop_at, **options)
    return forest, answers, {
        "model": f"River {version} ARFClassifier, {TREES} trees", "rows": n, "split_ms": cut,
        "learned": learned, "stopped_learning_ms": stopped,
        "drift_resets": int(forest.n_drifts_detected()), "drift_warnings": int(forest.n_warnings_detected()),
        "prequential": _score(answers, net, np.union1d(learn, score)), "held_out": _score(answers, net, score),
    }


def _plan(ts):
    """fit_stream's own choice over all the rows: (rows to learn, rows to answer, the border it judges from)."""
    import numpy as np

    _fit, _val, test, cut = ta.split(ts)
    return spread(np.ones(len(ts), dtype=bool), LEARN), spread(test, SCORE), cut


def first_rows(X, net, ts):
    """First_half's input: X, net and ts, and which rows fit_stream learns and answers."""
    learn, score, _cut = _plan(ts)
    return X, net, ts, learn, score


def first_half(X, net, ts, learn, score, inputs, stop_at, *, proceed=None):
    """B380, on a desktop: fit_stream's stream over first_rows. Returns (forest, answers, carry for second_half)."""
    forest, _version = make_forest(len(inputs))
    carry = {}
    answers, _learned, _stopped = stream(forest, inputs, X, net, ts, learn, score, stop_at, proceed=proceed,
                                         carry=carry)
    return forest, answers, carry


def second_half(forest, carry, answers, net, ts):
    """B380, on POOL_LEAD: what fit_stream returns, from first_half's forest, carry and answers."""
    import numpy as np
    import river

    learn, score, cut = _plan(ts)
    n, learned, stopped = len(net), carry["learned"], carry["stopped"]
    return forest, answers, {
        "model": f"River {river.__version__} ARFClassifier, {TREES} trees", "rows": n, "split_ms": cut,
        "learned": learned, "stopped_learning_ms": stopped,
        "drift_resets": int(forest.n_drifts_detected()), "drift_warnings": int(forest.n_warnings_detected()),
        "prequential": _score(answers, net, np.union1d(learn, score)), "held_out": _score(answers, net, score),
    }


def train(table: Path, models: Path, max_minutes: float, *, worker_root=None) -> Path:
    """Learns this table and writes models/arf/arf_<rule>_<date>.pkl, .npy and .json. Returns the .json."""
    import numpy as np

    started = time.time()
    data = ta.read(table)
    X, net, ts, _strat = ta.arrays(data)
    remote = None
    dispatch_seconds = 0.0
    if worker_root is not None and tuple(data["inputs"]) == tuple(ta.INPUTS):
        from tools.worker_farm import forest_work

        dispatch_started = time.time()
        remote = forest_work.dispatch(worker_root, X, net, ts, max_minutes)
        dispatch_seconds = time.time() - dispatch_started
    folder = Path(models) / "arf"
    stem = folder / f"arf_{ta.rule_of(table)}_{time.strftime('%Y%m%d-%H%M%S', time.localtime(started))}"
    if remote is None:
        stop_at = started + dispatch_seconds + max_minutes * 60
        remote = fit_stream(X, net, ts, data["inputs"], stop_at)
    forest, answers, fit = remote
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_output(stem.with_suffix(".npy")) as draft, draft.open("wb") as file:
        np.save(file, answers)
    with atomic_output(stem.with_suffix(".pkl")) as draft, draft.open("wb") as fh:
        pickle.dump(forest, fh)
    meta ={**fit, "trained_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "table": table.name,
            "features": list(data["inputs"]), "hidden_inputs": list(ta.HIDDEN),
            "minutes": round((time.time() - started) / 60, 1)}
    path = stem.with_suffix(".json")
    atomic_write(path, json.dumps(meta, indent=1))
    keep_newest(folder)
    return path


def newest_run(table: Path, models: Path) -> Path | None:
    """The answers file of the newest run that learned this table."""
    runs = sorted((Path(models) / "arf").glob(f"arf_{ta.rule_of(table)}_[0-9]*.json"),
                  key=lambda f: (f.stat().st_mtime, f.name), reverse=True)
    for meta in runs:
        if json.loads(meta.read_text(encoding="utf-8")).get("table") == table.name:
            return meta.with_suffix(".npy")
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="An Adaptive Random Forest as a challenger of the one model (read-only).")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--train", action="store_true")
    what.add_argument("--judge", action="store_true")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--report", default="", help="with --judge: add the line to this report")
    ap.add_argument("--max-minutes", type=float, default=30.0, help="with --train: learning stops after this long")
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir), a.table)
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 1
    if a.train:
        try:
            meta = json.loads(train(table, Path(a.models), a.max_minutes, worker_root=ROOT).read_text(encoding="utf-8"))
        except ModuleNotFoundError as e:
            print(f"  {TITLE}: {e.name} is not installed here; skipped", flush=True)
            return 0
        except ValueError as e:
            print(f"  Not trained: {e}", flush=True)
            return 1
        pre = meta["prequential"]
        got = pre["avg_net_bps_expected_positive"]
        print(f"  {TITLE} learned {meta['learned']} trades of {table.name} in {meta['minutes']} minutes, "
              f"{meta['drift_resets']} drift resets" + (" (time was up: it stopped learning early)"
                                                          if meta["stopped_learning_ms"] is not None else "")
              + f".\n  Prequential: of {pre['n_test']} trades, each predicted before it was learned, it would take "
              f"{pre['n_expected_positive']}: {'none' if got is None else f'{got / 100:+.2f}% each'} "
              f"(all trades {pre['avg_net_bps_all'] / 100:+.2f}%).", flush=True)
        return 0
    answers = newest_run(table, Path(a.models))
    lines = boosters.judge(table, Path(a.models), Path(a.out_dir), Path(a.report) if a.report else None,
                           [(TITLE, answers)]) if answers else []
    print("\n".join(lines) or f"  No {TITLE} was trained on {table.name}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
