"""Walk-forward test. Learn on the past, test on the next month, step a month on, repeat.

    <bot python>    tools\\walk_forward.py --only breakout,lightgbm,arf
    <agent python>  tools\\walk_forward.py --only xgb,cat --add

The last MONTHS months of the newest table. For each month a model
learns the trades decided at least 14 days (ta.GAP) before the month began, the last fifth of that time only stops the
boosting (as ta.split), and takes the month's trades it expects to end above zero after costs.
  breakout   every breakout, what Live does today: the yardstick, nothing is learned
  lightgbm   the one model's recipe (the champion's kind), learned again for every month
  frozen     the same recipe learned once, before the first month, and never again (B65: does relearning adapt?
             tools/adaptation.py compares the two)
  xgb, cat   the XGBoost and CatBoost challengers (tools/boosters.py), the same way
  arf        the Adaptive Random Forest already learns this way, trade by trade: its months come from the answers of
             its newest run (tools/online_forest.py), nothing is learned again
with lightgbm it also keeps, per market situation at the decision (BTC's 30-day trend, calm or wild), what the one
model took in the test months against every single strategy there ("situations", tools/adaptation.situations).
Writes logs/training/walk_forward.json (the dashboard reads it) and walk_forward_<table>.txt; with --add the models
join what an earlier run wrote for the same table and months. The report's month models are cached beside it.
B392's --development writes a separate historical report on four overlapping three-month checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write, durable_replace  # noqa: E402   B71: one safe write with the Windows retry
import boosters  # noqa: E402  the same table reading; it also makes the bot code importable in the agent's Python
import bootstrap  # noqa: E402
import champion_test as ct  # noqa: E402
import executable  # noqa: E402   B150: the view its trades are read in
import holdout  # noqa: E402
import manifest  # noqa: E402   B151: the manifest its report names
import online_forest as of  # noqa: E402

ta = boosters.ta
MONTHS = 12
DEVELOPMENT_FROM, DEVELOPMENT_TO = "2025-07", "2026-07"
DEVELOPMENT_START_MS, DEVELOPMENT_END_MS = holdout._ms(DEVELOPMENT_FROM), holdout._ms(DEVELOPMENT_TO)
DEVELOPMENT_REPORT = "development_walk_forward.json"
LEAST = 100                 # fewer trades to learn, to stop on or to test: the month is left out
ENOUGH = ct.MIN_PART        # a month counts as above zero only with this many trades taken
NAMES = {"breakout": "every breakout", "lightgbm": "one model", "frozen": "one model, frozen", "xgb": "XGBoost",
         "cat": "CatBoost", "ert": "ExtraTrees", "lin": "linear baseline", "arf": "forest", "lgbw": "one model, recent weighted"}   # ert, lin
SITUATION = ("btc_wild",)   # read beside the model's inputs for the situations; no model learns from it
MODEL_SUFFIX = {"lightgbm": ".txt", "lgbw": ".txt", "ert": ".txt", "xgb": ".ubj", "cat": ".cbm", "lin": ".npz"}
MODEL_CODE = ("tools/walk_forward.py", "tools/train_all_strategies.py", "tools/train_entry_model.py")
MODEL_PACKAGE = {"lightgbm": "lightgbm", "lgbw": "lightgbm", "ert": "lightgbm", "xgb": "xgboost",
                 "cat": "catboost", "lin": "numpy"}


def month_start(ms: int) -> int:
    t = time.gmtime(ms / 1000)
    return holdout._ms(f"{t.tm_year:04d}-{t.tm_mon:02d}")


def months_of(ts, most: int) -> List[tuple]:
    """(name, start, end) of the last `most` months the trades lie in."""
    found, end = [], int(ts.max()) + 1
    while len(found) < most and end > int(ts.min()):
        start = month_start(int(ts[ts < end].max()))
        found.append((time.strftime("%Y-%m", time.gmtime(start / 1000)), start, month_start(start + 32 * 86_400_000)))
        end = start
    return found[::-1]


def masks(ts, start: int, end: int, gap: int = ta.GAP, *, fit_start=None):
    """(fit, stop on, test) for [start, end), with an optional lower bound on fitting history."""
    first = int(ts.min()) if fit_start is None else fit_start
    vcut = first + int((start - first) * (1 - ta.tm.VALID))
    fit = ts < vcut - gap
    if fit_start is not None:
        fit &= ts >= fit_start
    return fit, (ts >= vcut) & (ts < start - gap), (ts >= start) & (ts < end)


def development_windows():
    """Calendar bounds (fit start, check start, check end) for B392, with a one-month stride."""
    first, end = holdout._index(DEVELOPMENT_FROM), holdout._index(DEVELOPMENT_TO)
    fit_months, check_months = 6, 3
    for month in range(first, end - fit_months - check_months + 1):
        yield tuple(holdout._ms(holdout._month(month + offset)) for offset in (0, fit_months, fit_months + check_months))


def development_folds(ts):
    """Eligible B392 checks and their masks. Check labels must finish inside the historical window."""
    import numpy as np

    check_limit = DEVELOPMENT_END_MS - ta.GAP
    months_seen = ts[(ts >= DEVELOPMENT_START_MS) & (ts < check_limit)].astype("datetime64[ms]").astype("datetime64[M]")
    present = set(np.unique(months_seen))
    for first, start, end in development_windows():
        months = np.arange(np.datetime64(ta._day(first)[:7]), np.datetime64(ta._day(end)[:7]))
        if not present.issuperset(months):
            continue
        fit, val, test = masks(ts, start, min(end, check_limit), fit_start=first)
        if min(fit.sum(), val.sum(), test.sum()) >= LEAST:
            yield ta._day(start)[:7], fit, val, test


def predictor(kind: str, X, y, fit, val, params=None, ts=None):
    """A function from inputs to expected net result, learned on the fit trades. params: the one model's settings
    (default ta.PARAMS; tools/tune.py passes its own)."""
    if kind == "lightgbm":
        return ta.fit_booster(X, y, fit, val, params=params).predict
    return boosters.fit_one(kind, X, y, fit, val, ts)[0]


def _saved_predictor(kind, path):
    if kind == "xgb":
        import xgboost as xgb
        model = xgb.Booster(model_file=str(path))
        return lambda rows: model.predict(xgb.DMatrix(rows), iteration_range=(0, model.best_iteration + 1))
    if kind == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor().load_model(str(path)).predict
    if kind == "lin":
        import numpy as np
        with np.load(path, allow_pickle=False) as data:
            mu, sd, w = data["mu"], data["sd"], data["w"]
        return lambda rows: boosters.linear_predict(rows, mu, sd, w)
    import lightgbm as lgb
    return lgb.Booster(model_file=str(path)).predict


class MonthModels:
    """Index models by table manifest hash and month, sharing fits across tables when their training rows match."""

    def __init__(self, out: Path, table_hash: str, features=ta.INPUTS, categorical=("strategy",), recipe=None):
        from tools.worker_farm.fold_work import cache_source

        self.folder = Path(out) / "walk_forward_models"
        self.index = self.folder / "tables" / f"{table_hash}.json"
        self.features, self.categorical = features, categorical
        self.standard = features == ta.INPUTS and categorical == ("strategy",) and recipe is None
        versions = manifest.packages()
        sources = [manifest.sha256(ROOT / f) for f in MODEL_CODE]
        sources[0] = cache_source(sources[0])
        common = [features, ta.STRATEGIES, versions.get("python"), versions.get("numpy"), sources]
        if recipe is not None or categorical != ("strategy",):
            common.extend([categorical, recipe])
        extras = cache_source(manifest.sha256(ROOT / "tools" / "boosters.py"), fold=True)
        self.recipes = {kind: manifest.digest([common, versions.get(package), extras if kind != "lightgbm" else None])
                        for kind, package in MODEL_PACKAGE.items()}
        try:
            self.months = json.loads(self.index.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.months = {}
        if not isinstance(self.months, dict):
            self.months = {}

    @staticmethod
    def inputs(X, y, ts, fit, val, params):
        import numpy as np
        schema = [(values.dtype.str, values.shape[1:]) for values in (X, y, ts)]
        h = hashlib.sha256(manifest.digest([params, schema]).encode())
        for mask in (fit, val):
            indices = np.flatnonzero(mask)
            h.update(str(len(indices)).encode() + b"\0")
            for start in range(0, len(indices), 32_768):
                rows = indices[start:start + 32_768]
                for values in (X, y, ts):
                    h.update(np.ascontiguousarray(values[rows]))
        return h.hexdigest()

    def path(self, kind, month, inputs):
        inputs = manifest.digest([inputs, self.recipes[kind]])
        return self.folder / f"{month}_{kind}_{inputs}{MODEL_SUFFIX[kind]}"

    def predictor(self, kind, month, inputs, X, y, ts, fit, val, params):
        suffix = MODEL_SUFFIX[kind]
        path = self.path(kind, month, inputs)
        if path.is_file():
            try:
                predict = _saved_predictor(kind, path)
                self.months.setdefault(month, {})[kind] = path.name
                return predict
            except ModuleNotFoundError:
                raise
            except Exception as e:  # noqa: BLE001  a broken cache file is replaced after the next fit
                print(f"  {month} {kind}: could not read cached model ({type(e).__name__})", flush=True)
        if kind == "lightgbm":
            opts = {"inputs": self.features, "categorical": self.categorical} if self.features != ta.INPUTS else {}
            model = ta.fit_booster(X, y, fit, val, params=params, **opts)
            predict = model.predict
            save = lambda stem: model.save_model(f"{stem}{suffix}", num_iteration=model.best_iteration)
        else:
            predict, _, save, _ = boosters.fit_one(kind, X, y, fit, val, ts)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.folder) as temp:
                stem = Path(temp) / path.stem
                save(stem)
                durable_replace(stem.with_suffix(suffix), path)
            self.months.setdefault(month, {})[kind] = path.name
        except Exception as e:  # noqa: BLE001  cache writes never undo a successful fit
            print(f"  {month} {kind}: could not keep cached model ({type(e).__name__})", flush=True)
        return predict

    def finish(self):
        try:
            atomic_write(self.index, json.dumps(self.months, sort_keys=True))
        except OSError as e:
            print(f"  Could not keep the month-model index ({type(e).__name__})", flush=True)


def _cell(taken) -> Dict[str, Any]:
    """The trades taken: how many, their average and its spread (the ledger's "clearly above zero", B57)."""
    return {"n": int(len(taken)), "net_bps": round(float(taken.mean()), 2) if len(taken) else None,
            "sd_bps": round(float(taken.std(ddof=1)), 2) if len(taken) > 1 else None}


def eligible_folds(ts, months):
    for name, start, end in months_of(ts, months):
        fit, val, test = masks(ts, start, end)
        if min(fit.sum(), val.sum(), test.sum()) >= LEAST:
            yield name, fit, val, test


def _dispatch_folds(root, cache, X, y, ts, kinds, months, status, stage):
    from tools.worker_farm import controller, fold_work

    dispatch = getattr(controller, "run_parts", None)
    preflight = getattr(controller, "preflight", None)
    if dispatch is None or preflight is None:
        status["reason"] = "worker dispatcher unavailable"
        return {}
    inputs = {}
    fold_kinds = [k for k in kinds if k in MODEL_SUFFIX]
    if "frozen" in kinds and "lightgbm" not in fold_kinds:
        fold_kinds.append("lightgbm")
    seconds = fold_work.STAGE_SECONDS if fold_kinds == ["lightgbm"] else fold_work.sf.HEAVY_LEASE
    deadline = time.time() + seconds
    threads = {k: os.environ.get(k) for k in fold_work.THREAD_ENV}
    try:
        peers = preflight(root, fold_work, fold_work.KINDS)
        if not peers["remote"]:
            status["reason"] = peers["reason"]
            return inputs
        payloads = fold_work.prepare(root, cache, X, y, ts, eligible_folds(ts, months), "lightgbm" not in kinds,
                                     inputs, status, kinds=fold_kinds, threads=threads)
        if payloads and time.time() < deadline:
            status["dispatch"] = dispatch(root, fold_work, payloads, stage=stage, deadline=deadline,
                                          local=lambda payload: fold_work.run_local(root, payload, X, y, ts))
        elif payloads:
            status["reason"] = "bundle preparation used the dispatch window"
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        status["reason"] = f"worker folds deferred ({type(error).__name__})"
    return inputs


def walk(data: Dict[str, Any], kinds: List[str], answers=None, months: int = MONTHS, params=None, picked=None,
         cache=None, *, worker_root=None, worker_status=None, worker_stage="walk_forward", development=False) -> tuple:
    """({month: {kind: {n, net_bps}}}, {kind: (decision times, net results) of the trades it took, all months
    together}). answers: the forest's answer for every row. picked: a dict that gets, per kind, the row numbers it took
    and under "tested" every test month's row."""
    import numpy as np
    X, y, ts, strat = ta.arrays(data)
    X = X[:, :len(ta.INPUTS)]   # columns read for the situations only (SITUATION) stay out of every model
    out, taken, frozen = {}, {}, None
    dispatched = {}
    if worker_status is not None:
        worker_status["local_backends"] = {}
        if (not development and worker_root is not None and cache is not None and params is None
                and ({"frozen"} | set(MODEL_SUFFIX)).intersection(kinds)):
            dispatched = _dispatch_folds(worker_root, cache, X, y, ts, kinds, months, worker_status, worker_stage)
        elif params is not None:
            worker_status["reason"] = "custom LightGBM fit parameters stay local"
    folds = development_folds(ts) if development else eligible_folds(ts, months)
    for name, fit, val, test in folds:
        out[name], net, rows = {}, y[test], X[test]
        inputs = dispatched.get(name)
        if inputs is None and cache and any(k in MODEL_SUFFIX or (k == "frozen" and frozen is None) for k in kinds):
            inputs = cache.inputs(X, y, ts, fit, val, params)

        def learned(kind):
            if cache is not None:
                return cache.predictor(kind, name, inputs, X, y, ts, fit, val, params)
            return predictor(kind, X, y, fit, val, params, ts)

        if picked is not None:
            picked.setdefault("tested", []).append(np.flatnonzero(test))
        for kind in kinds:
            if kind == "breakout":
                yes = strat[test] == ta.STRATEGIES.index("breakout")
            elif kind == "arf":
                yes = answers[test] > 0   # no answer (NaN): not taken
            elif kind == "frozen":   # learned on the first month's past only, then never again
                frozen = frozen or learned("lightgbm")
                yes = np.asarray(frozen(rows)) > 0
            else:
                try:
                    yes = np.asarray(learned(kind)(rows)) > 0
                except ModuleNotFoundError as e:
                    print(f"  {NAMES[kind]}: {e.name} is not installed here; skipped", flush=True)
                    kinds = [k for k in kinds if k != kind]
                    continue
            out[name][kind] = _cell(net[yes])
            if not development:
                taken.setdefault(kind, []).append((ts[test][yes], net[yes]))
            if picked is not None:
                picked.setdefault(kind, []).append(np.flatnonzero(test)[yes])
        print(f"  {name}: " + ", ".join(f"{NAMES[k]} {_said(v)}" for k, v in out[name].items()), flush=True)
    return out, {k: tuple(np.concatenate(part) for part in zip(*v)) for k, v in taken.items()}


def summary(months: Dict[str, Any], kind: str, taken) -> Dict[str, Any]:
    """taken: (decision times, net results) of the trades it took. With the chance test of them."""
    cells = [m[kind] for m in months.values() if kind in m]
    return {**_cell(taken[1]), "months_tested": len(cells),
            "months_above": sum(c["n"] >= ENOUGH and c["net_bps"] > 0 for c in cells), "chance": bootstrap.chance(*taken)}


def _said(cell: Dict[str, Any] | None) -> str:
    if not cell:
        return "-"
    return "no trades" if cell["net_bps"] is None else f"{cell['net_bps'] / 100:+.2f}% ({cell['n']})"


def report(got: Dict[str, Any]) -> str:
    kinds = [k for k in NAMES if k in got["models"]]
    workers = got.get("worker_folds") or {}
    fallback = workers.get("reason") or (workers.get("dispatch") or {}).get("fallback")
    row = lambda first, cells: "  " + f"{first:<10}" + "".join(f"{c:<22}" for c in cells).rstrip()  # noqa: E731
    return "\n".join([
        f"WALK-FORWARD TEST, made {got['made']}",
        f"Table: {got['table']}. For each month a model learns only from trades decided at least {ta.GAP // ta.tm.DAY} "
        "days before it, then takes that month's trades it expects to end above zero.",
        "Result per trade after fixed costs; between brackets the number of trades taken.",
        executable.RAW_VIEW,
        "",
        row("month", [NAMES[k] for k in kinds]),
        *(row(m, [_said(v.get(k)) for k in kinds]) for m, v in got["months"].items()),
        row("TOTAL", [_said(got["models"][k]) for k in kinds]),
        row("above 0", [f"{got['models'][k]['months_above']} of {got['models'][k]['months_tested']} months" for k in kinds]),
        "",
        "B293 SCORE BANDS (each model's taken trades by their score after costs; Training takes 0.30 and up since B293):",
        *(f"  {NAMES[k]}: {ta.bands_said(got['models'][k].get('bands'))}" for k in kinds),
        "",
        "NOTES",
        f"  - A month counts as above zero only with at least {ENOUGH} trades taken.",
        "  - These are replayed trades. The forest answers only a sample of them, so it takes fewer.",
        "  - Month models are cached for this report. Nothing changes in Live. This is not investment advice.",
        *([f"  - Worker folds: {fallback}."] if fallback else []),
        ""])


def run(table: Path, models: Path, out_dir: Path, only: List[str], months: int = MONTHS,
        add: bool = False, *, worker_root=None) -> Dict[str, Any]:
    """Tests these models on this table and writes logs/training/walk_forward.json and the report."""
    import numpy as np
    import adaptation
    data = ta.read(table, (*ta.INPUTS, *SITUATION))
    kinds, answers = list(only), None
    if "arf" in kinds:
        path = of.newest_run(table, models)
        answers = np.load(path) if path else None
        if answers is None or len(answers) != len(data["ts"]):
            print("  forest: no answers for this table; left out", flush=True)
            kinds.remove("arf")
    picked: Dict[str, Any] = {}
    cache = MonthModels(out_dir, manifest.sha256(table))
    worker_status = {} if worker_root is not None else None
    found, taken = walk(data, kinds, answers, months, picked=picked, cache=cache,
                        worker_root=worker_root, worker_status=worker_status,
                        worker_stage="walk_forward_add" if add else "walk_forward")
    cache.finish()
    if not found:
        raise ValueError("no month has enough trades to learn and to test")
    path = Path(out_dir) / "walk_forward.json"
    try:
        got = json.loads(path.read_text(encoding="utf-8")) if add else {}
    except (OSError, ValueError):
        got = {}
    if got.get("table") != table.name or list(got.get("months") or {}) != list(found):
        got = {"table": table.name, "months": {m: {} for m in found}, "models": {}}
    got.update(made=time.strftime("%Y-%m-%d %H:%M"),
               used_through_ms=int(np.asarray(data["ts"]).max()) if len(data["ts"]) else None)
    if worker_status:
        publication = got.setdefault("worker_folds", {})
        publication.setdefault("local_backends", {}).update(worker_status.pop("local_backends"))
        publication.update(worker_status)
    for m, cells in found.items():
        got["months"][m].update(cells)
    got["models"].update({k: summary(found, k, v) for k, v in taken.items()})
    if taken and data.get("ts") is not None:   # each model's taken trades by score band; none on an empty table
        X, y, _ts, _strat = ta.arrays(data)
        high = ta.high_band(X, data["inputs"])
        for k in taken:
            rows = np.concatenate(picked[k]) if picked.get(k) else np.zeros(0, dtype=int)
            got["models"][k]["bands"] = ta.bands(y[rows], high[rows])
    if picked.get("lightgbm"):   # what the one model took per market situation, against each single strategy
        X, y, _ts, strat = ta.arrays(data)
        col = data["inputs"].index
        got["situations"] = adaptation.situations(
            X[:, col("btc_30d_pct")] * X[:, col("side")], X[:, col("btc_wild")], y, strat, ta.STRATEGIES,
            np.concatenate(picked["tested"]), np.concatenate(picked["lightgbm"]))
    atomic_write(path, json.dumps(got, indent=1))
    atomic_write((Path(out_dir) / f"walk_forward_{table.name.removeprefix('trades_').removesuffix('.csv.gz')}.txt"),
        report(got).rstrip("\n") + "\n" + manifest.line(out_dir, table) + "\n")
    return got


def run_development(table: Path, out_dir: Path, only: List[str], add: bool = False) -> Dict[str, Any]:
    """Write historical checks to a report and model cache outside the ordinary walk-forward flow."""
    table_hash = manifest.sha256(table)
    cache = MonthModels(out_dir / "development", table_hash)
    found, _ = walk(ta.read(table), only, cache=cache, development=True)
    cache.finish()
    path = out_dir / DEVELOPMENT_REPORT
    windows = {ta._day(start)[:7]: {"fit_window_ms": [first, start], "check_window_ms": [start, end],
                                   "check_decisions_before_ms": min(end, DEVELOPMENT_END_MS - ta.GAP)}
               for first, start, end in development_windows()}
    got = {"table": table.name, "table_sha256": table_hash, "historical_window_ms": [DEVELOPMENT_START_MS, DEVELOPMENT_END_MS],
           "label_gap_ms": ta.GAP, "folds": windows}
    try:
        previous = json.loads(path.read_text(encoding="utf-8")) if add else {}
    except (OSError, ValueError):
        previous = {}
    for name, window in windows.items():
        models = found.get(name, {})
        if isinstance(previous, dict) and previous.get("table_sha256") == table_hash and name in found:
            before = (previous.get("folds") or {}).get(name) or {}
            if all(before.get(key) == value for key, value in window.items()):
                models = {**(before.get("models") or {}), **models}
        window.update(status="checked" if models else "insufficient", models=models)
    atomic_write(path, json.dumps(got, indent=1))
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Walk-forward test of the one model and its challengers (read-only).")
    ap.add_argument("--only", default="breakout,lightgbm,frozen,xgb,cat,ert,lin,lgbw,arf", help="which to test, comma list")
    ap.add_argument("--add", action="store_true", help="join the result an earlier run wrote for this table")
    ap.add_argument("--development", action="store_true", help="B392 historical development checks, July 2025 through June 2026")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    if not only or set(only) - set(NAMES):
        ap.error(f"--only: choose from {', '.join(NAMES)}")
    if a.development:
        only = [kind for kind in only if kind in MODEL_SUFFIX or kind == "breakout"]
        if not only:
            ap.error("--development requires a rolling model or the breakout baseline")
    table = ta.newest_table(Path(a.out_dir), a.table)
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 1
    mode = "Historical development" if a.development else "Walk-forward"
    print(f"{mode} on {table.name}: {', '.join(NAMES[k] for k in only)} ...", flush=True)
    try:
        if a.development:
            got = run_development(table, Path(a.out_dir), only, a.add)
            checked = sum(fold["status"] == "checked" for fold in got["folds"].values())
            print(f"Historical development: {checked} of {len(got['folds'])} checks completed. {DEVELOPMENT_REPORT}",
                  flush=True)
            return 0
        got = run(table, Path(a.models), Path(a.out_dir), only, MONTHS, a.add, worker_root=ROOT)
    except ValueError as e:
        print(f"  Not done: {e}", flush=True)
        return 1
    print("\n" + report(got), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
