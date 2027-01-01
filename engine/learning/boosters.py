"""XGBoost and CatBoost as challengers, and since B112c two cheap ones: ExtraTrees (LightGBM's random-forest
mode with random splits) and a linear baseline (numpy): the same table, split and live-only inputs as the LightGBM model, and the
same champion test. They only compete: the bot never loads them and they never take a model's place.

    <agent python> tools\\boosters.py --train      learn from the newest table, write models\\challengers\\
    <bot python>   tools\\boosters.py --judge      the champion test for each, one line per challenger

Two Pythons: XGBoost and CatBoost live in the agent's own environment (.venv-agent, B124; or C:/example; never the bot's .venv), and the
champion test needs the bot's LightGBM. So --train also writes each challenger's answer for every row of the table
(<name>.npy beside <name>.json), and tools/champion_test.py judges those. B114: also its answers for the block kept
apart (<name>.exam.npy), which only tools/final_exam.py reads, and only for a challenger that won its champion test;
nothing here looks at those trades' results. No key, no orders, no internet.
lgbr (B130's name, B219's weight study kept) is again a champion-test challenger: lgbw's recipe that also learns
every matured Live and Demo signal, taken and skipped, labelled with the simulated result of the table's own exit from
the outcome store (actual fills only reported apart, never a label), decided before the table's newest TEST_DAYS; the
champion test judges both players on those days only. Too few signals: no answers, and the judge says so plainly.
shortcut: the strategy's number goes in as a plain number; LightGBM treats it as a category.
"""
from __future__ import annotations

import argparse
import json
import math
from operator import index
import sys
import time
from tempfile import TemporaryDirectory
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
try:
    import requests  # noqa: F401
except ModuleNotFoundError:   # the agent's environment has no requests; the bot code imports it, nothing here calls it
    sys.modules["requests"] = types.ModuleType("requests")
import train_all_strategies as ta  # noqa: E402
from state import atomic_output, atomic_write, durable_replace  # noqa: E402

LIBRARIES = {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "Linear baseline",
             "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades"}   # lgbr, lgbw + Live's and paper's real trades   # file prefix: name; B134: lgbw, the one model with newer trades weighing more
ERT_TREES, LIN_RIDGE, CHUNK = 100, 10.0, 200_000   # the forest's trees; the ridge's weight; rows per chunk
ROUNDS, STOP_AFTER, THREADS = 600, 40, 3            # as the LightGBM model
MIN_ROWS = ta.PARAMS["min_data_in_leaf"]
Fitted = Tuple[Callable[[Any], Any], List[float], Callable[[Path], None], str]   # predict, gain per input, save, version


def _fit_weight(weight, size):
    """One weight per fit row, in the same order as X[fit]."""
    import numpy as np
    weight = np.asarray(weight, dtype=float)
    if weight.shape != (size,) or not np.isfinite(weight).all() or (weight < 0).any() or not (weight > 0).any():
        raise ValueError("fit weights must be finite and nonnegative, with one per fit row and a positive total")
    return weight


def _fit_rounds(rounds, default):
    if rounds is None:
        return default
    try:
        count = index(rounds)
    except TypeError as error:
        raise ValueError("fit rounds must be a positive integer") from error
    if count <= 0 or isinstance(rounds, bool):
        raise ValueError("fit rounds must be a positive integer")
    return count


def _validation_rows(X, y, val, rounds):
    if rounds is None:
        return X[val], y[val]
    if val is not None:
        valid = X[val]
        if len(valid):
            return valid, y[val]
    return None


def fit_xgboost(X, y, fit, val, *, weight=None, rounds=None) -> Fitted:
    import xgboost as xgb
    params = {"objective": "reg:squarederror", "eta": 0.03, "tree_method": "hist", "grow_policy": "lossguide",
              "max_leaves": 15, "max_depth": 0, "min_child_weight": MIN_ROWS, "subsample": 0.8, "colsample_bytree": 0.8,
              "lambda": 10.0, "seed": 7, "nthread": THREADS, "verbosity": 0}
    fit_x = X[fit]
    weights = {} if weight is None else {"weight": _fit_weight(weight, len(fit_x))}
    training = xgb.DMatrix(fit_x, y[fit], **weights)
    valid = _validation_rows(X, y, val, rounds)
    stopping = {} if valid is None else {"evals": [(xgb.DMatrix(*valid), "val")], "early_stopping_rounds": STOP_AFTER}
    count = _fit_rounds(rounds, ROUNDS)
    booster = xgb.train(params, training, num_boost_round=count, verbose_eval=False, **stopping)
    best = (0, count if valid is None else booster.best_iteration + 1)
    gain = booster.get_score(importance_type="gain")
    return (lambda M: booster.predict(xgb.DMatrix(M), iteration_range=best),
            [float(gain.get(f"f{k}", 0.0)) for k in range(X.shape[1])],
            lambda stem: booster.save_model(f"{stem}.ubj"), xgb.__version__)


def fit_catboost(X, y, fit, val, *, weight=None, rounds=None) -> Fitted:
    import catboost
    count = _fit_rounds(rounds, ROUNDS)
    model = catboost.CatBoostRegressor(loss_function="RMSE", learning_rate=0.03, iterations=count, depth=4,
                                       l2_leaf_reg=10.0, bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8,
                                       random_seed=7, thread_count=THREADS, verbose=False, allow_writing_files=False)
    fit_x = X[fit]
    weights = {} if weight is None else {"sample_weight": _fit_weight(weight, len(fit_x))}
    valid = _validation_rows(X, y, val, rounds)
    stopping = {} if valid is None else {"eval_set": valid, "early_stopping_rounds": STOP_AFTER}
    model.fit(fit_x, y[fit], **stopping, **weights)
    return (model.predict, [float(g) for g in model.get_feature_importance()],
            lambda stem: model.save_model(f"{stem}.cbm"), catboost.__version__)


def fit_extratrees(X, y, fit, val, *, weight=None, rounds=None) -> Fitted:
    """An ExtraTrees-style forest with LightGBM's random-forest mode and random split points (sklearn is in
    neither Python, and nothing is installed for it): many deep trees, averaged, no boosting."""
    import lightgbm as lgb
    params = {"objective": "regression", "boosting": "rf", "extra_trees": True, "num_leaves": 63,
              "min_data_in_leaf": MIN_ROWS, "bagging_fraction": 0.632, "bagging_freq": 1, "feature_fraction": 0.6,
              "seed": 7, "deterministic": True, "num_threads": THREADS, "verbose": -1}
    fit_x = X[fit]
    weights = {} if weight is None else {"weight": _fit_weight(weight, len(fit_x))}
    booster = lgb.train(params, lgb.Dataset(fit_x, y[fit], **weights), num_boost_round=_fit_rounds(rounds, ERT_TREES))
    return (booster.predict, [float(g) for g in booster.feature_importance("gain")],
            lambda stem: booster.save_model(f"{stem}.txt"), f"LightGBM {lgb.__version__}")


def _linear_design(M, mu, sd, at):
    import numpy as np
    Z = np.nan_to_num((np.asarray(M, dtype=np.float64) - mu) / sd)
    extra = [np.ones((len(M), 1))]
    if at is not None:
        Z[:, at] = 0.0
        width = len(ta.STRATEGIES) + 1
        extra.append(np.eye(width)[np.clip(np.asarray(M)[:, at].astype(int), 0, width - 1)])
    return np.hstack([Z, *extra])


def linear_predict(M, mu, sd, w):
    import numpy as np
    at = ta.INPUTS.index("strategy") if M.shape[1] >= len(ta.INPUTS) else None
    if not len(M):
        return np.zeros(0)
    chunks = np.array_split(np.arange(len(M)), max(1, len(M) // CHUNK))
    return np.concatenate([_linear_design(M[rows], mu, sd, at) @ w for rows in chunks])


def _weighted_scaling(X, rows, weight, parts):
    """Fit-weighted feature moments, with missing features excluded feature by feature."""
    import numpy as np
    total, sums = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for part in parts:
        values = X[rows[part]]
        total += weight[part] @ ~np.isnan(values)
        sums += weight[part] @ np.nan_to_num(values, nan=0.0)
    total[total == 0] = 1.0
    mu = sums / total
    sums.fill(0)
    for part in parts:
        centered = np.nan_to_num(X[rows[part]] - mu, nan=0.0, copy=False)
        sums += weight[part] @ np.square(centered)
    return mu, np.sqrt(sums / total)


def fit_linear(X, y, fit, val, *, weight=None, rounds=None) -> Fitted:
    """The plainest baseline, a ridge regression in numpy alone: each input scaled on the learning trades
    (unknown = its mean), the strategy as one column per strategy. Optional fit weights apply to scaling and ridge.
    The common rounds argument applies to the tree families."""
    import numpy as np
    at = ta.INPUTS.index("strategy") if X.shape[1] >= len(ta.INPUTS) else None
    import warnings
    rows = np.flatnonzero(fit)
    if weight is not None:
        weight = _fit_weight(weight, len(rows))
        positive = weight > 0
        rows, weight = rows[positive], weight[positive]
    parts = np.array_split(np.arange(len(rows)), max(1, len(rows) // CHUNK))
    if weight is None:
        with warnings.catch_warnings():   # an input never known has no mean: it becomes 0 below
            warnings.simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(X[rows], axis=0), np.nanstd(X[rows], axis=0)
    else:
        mu, sd = _weighted_scaling(X, rows, weight, parts)
    mu, sd = np.nan_to_num(mu), np.where(np.nan_to_num(sd) > 0, np.nan_to_num(sd), 1.0)
    width = len(ta.STRATEGIES) + 1

    k = X.shape[1] + 1 + (width if at is not None else 0)
    A, b = np.eye(k) * LIN_RIDGE, np.zeros(k)
    for part in parts:
        row = rows[part]
        D = _linear_design(X[row], mu, sd, at)
        if weight is None:
            A += D.T @ D
            b += D.T @ y[row]
        else:
            A += D.T @ (D * weight[part, None])
            b += D.T @ (y[row] * weight[part])
    w = np.linalg.solve(A, b)

    def predict(M):
        return linear_predict(M, mu, sd, w)
    return predict, [float(abs(v)) for v in w[:X.shape[1]]], lambda stem: np.savez(f"{stem}.npz", mu=mu, sd=sd, w=w), \
        f"numpy {np.__version__}"


def fit_recent(X, y, fit, val, ts) -> Fitted:
    """The one model's own recipe and settings, each learning trade weighted by its age (ta.HALF_LIFE_DAYS), so
    the champion test against the unweighted one model tells whether newer data should count more."""
    import lightgbm as lgb
    booster = ta.fit_booster(X, y, fit, val, weight=ta.recent_weight(ts, fit))
    return (booster.predict, [float(g) for g in booster.feature_importance("gain")],
            lambda stem: booster.save_model(f"{stem}.txt"), f"LightGBM {lgb.__version__}, half-life {ta.HALF_LIFE_DAYS} days")


REAL_WEIGHTS = {  # fixed (Live, Demo) multipliers, on top of the existing age weight.
    "pooled": (5, 5), "replay": (0, 0), "live1-demo1": (1, 1),
    "live2-demo1": (2, 1), "live5-demo1": (5, 1), "live5-demo2": (5, 2),
}
RECENT_LEAST, DAY_MS, MINUTE_MS = 100, 86_400_000, 60_000
REAL_WINDOW = 16 * 7 * DAY_MS


class Keep(Exception):
    """The fit could not run here (the outcome store cannot be read): the published answers stay as they are."""


class NotYet(Exception):
    """The B219 comparison needs more eligible data."""


def decision(coin, strategy, ms):
    """Replay uses Binance symbols and candle minutes; the close store uses coins and signal timestamps."""
    symbol = str(coin or "").upper().split("-")[0]
    if len(symbol) > 4 and symbol.endswith(("USDT", "USDC")):
        symbol = symbol[:-4]
    return symbol, strategy, int(ms) // MINUTE_MS


def real_rows(root: Path, before_ms: int):
    """One settled label per decision. Prefer Live when Demo observed the same signal."""
    import numpy as np
    import experience
    trades = {}
    for t in experience._lines(experience.store_dir(root) / "trades.jsonl"):
        source, strategy = t.get("source"), t.get("strategy")
        coin = t.get("coin") or t.get("inst")
        if source not in ("live", "paper") or strategy not in ta.STRATEGIES or not coin:
            continue
        inputs = (t.get("inputs") or {}).get("inputs")
        if not inputs:
            continue
        try:
            ms, closed = int(t["decision_ms"]), int(t["closed_ms"])
            net = float(t["net_bps"])
            if not (0 < ms <= closed < before_ms and math.isfinite(net)):
                continue
            code = ta.STRATEGIES.index(strategy)
            row = [code if n == "strategy" else float(inputs[n]) if inputs.get(n) is not None else np.nan
                   for n in ta.INPUTS]
        except (KeyError, TypeError, ValueError):
            continue
        identity = decision(coin, code, ms)
        priority = (source != "live", ms, closed, str(t.get("id", "")))
        if identity not in trades or priority < trades[identity][0]:
            trades[identity] = (priority, row, net, ms)
    if len(trades) < experience.ONE_MODEL_MIN:
        raise NotYet(f"{len(trades)} eligible closed decisions with inputs; {experience.ONE_MODEL_MIN} needed")
    priorities, rows, net, times = zip(*trades.values())
    live = np.array([not priority[0] for priority in priorities])
    if not live.any() or live.all():
        raise NotYet("eligible Live and Demo decisions are both needed")
    return np.asarray(rows, dtype=np.float32), np.asarray(net, dtype=np.float32), np.asarray(times), live, trades.keys()


def fit_real_weights(data, root, folder, now_ms):
    """Fit once, with a replay embargo before early stopping and a later prospective test."""
    import numpy as np

    X, y, ts, strat = ta.arrays(data)
    known = strat < len(ta.STRATEGIES)   # B275 rows stay out of the agent fit
    X, y, ts, strat = X[known], y[known], ts[known], strat[known]
    data_coin = np.frombuffer(data["coin"], dtype=np.uint16)[known]
    available = min(now_ms, int(ts.max()) + 1) - ta.GAP if len(ts) else 0
    vcut = (available // DAY_MS - 7) * DAY_MS
    fit, val = ts < vcut - ta.GAP, (ts >= vcut) & (ts < available)
    if min(fit.sum(), val.sum()) < RECENT_LEAST:
        raise NotYet("too few replay rows for chronological fitting and validation")
    Xr, yr, tr, live, real_ids = real_rows(root, vcut)
    coins = data_coin
    names = data["coin_names"]
    kept = fit.copy()
    # Scan only the date range that can contain matches.
    minutes = ts // MINUTE_MS
    nearby = fit & (minutes >= tr.min() // MINUTE_MS) & (minutes <= tr.max() // MINUTE_MS)
    for i in np.flatnonzero(nearby):
        if decision(names[coins[i]], strat[i], ts[i]) in real_ids:
            kept[i] = False
    if kept.sum() < RECENT_LEAST:
        raise NotYet("too few replay rows remain after replacing matched decisions")

    replay = ta.fit_booster(X, y, fit, val, weight=ta.recent_weight(ts, fit))
    atomic_write(folder / "replay.txt", replay.model_to_string())
    use = kept | val
    X2, y2, t2 = np.vstack([X[use], Xr]), np.r_[y[use], yr], np.r_[ts[use], tr]
    fit2 = np.r_[kept[use], np.ones(len(tr), dtype=bool)]
    val2 = ~fit2
    age = ta.recent_weight(t2, fit2)
    for name, (live_weight, demo_weight) in REAL_WEIGHTS.items():
        if name == "replay":
            continue
        weights = age.copy()
        weights[-len(tr):] *= np.where(live, live_weight, demo_weight)
        model = ta.fit_booster(X2, y2, fit2, val2, weight=weights)
        atomic_write(folder / f"{name}.txt", model.model_to_string())
    return {"validation_from_ms": vcut, "training_until_ms": available,
            "live_trades": int(live.sum()), "demo_trades": int((~live).sum()),
            "replay_replaced": int(fit.sum() - kept.sum())}


def score_real_weights(folder, X, net, ts):
    """Compare net bps per common opportunity, pairing skips as zero."""
    import lightgbm as lgb
    import numpy as np
    import bootstrap
    import evidence

    picks = {name: (lgb.Booster(model_file=str(folder / f"{name}.txt")).predict(X) > 0
                    if len(ts) else np.zeros(0, dtype=bool)) for name in REAL_WEIGHTS}
    out = {}
    for name, take in picks.items():
        pnl = net * take
        control = name == "pooled"
        baseline = picks["pooled"]
        diff = pnl if control else pnl - net * baseline
        active = take if control else take | baseline
        sufficient = min(take.sum(), baseline.sum()) >= RECENT_LEAST
        chance = bootstrap.chance(ts, diff, drawdown=False, block_days=7) if sufficient else {"n": len(ts)}
        absolute = bootstrap.chance(ts, pnl, drawdown=False, block_days=7) if sufficient and not control else chance
        if not control and sufficient:
            chance["p"] = max(chance["p"], absolute["p"])
        out[name] = {"chance": chance, "months": evidence.months_of(ts[active], diff[active]), "taken": int(take.sum()),
                     "net_bps": float(pnl.mean()) if len(pnl) else None, "absolute_low_bps": absolute.get("low")}
    return out


def recent_test(table: Path, data, root: Path, out_dir: Path, stem: Path, now_ms=None) -> Dict[str, Any]:
    """Register one study per replay rule, freeze all arms together and score its fixed window once."""
    import numpy as np
    import evidence

    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    folder = stem.parent / "b219" / stem.name
    receipt = folder / "study.json"
    try:
        study = json.loads(receipt.read_text(encoding="utf-8"))
    except FileNotFoundError:
        study = {"registered_ms": now_ms, "weights": {k: list(w) for k, w in REAL_WEIGHTS.items()}}
        atomic_write(receipt, json.dumps(study))
    if study["weights"] != {k: list(w) for k, w in REAL_WEIGHTS.items()}:
        raise ValueError("the saved B219 study has a different set of weights")

    why = "waiting for the full prospective window and replay outcomes"
    if "freeze_ms" not in study:
        try:
            study.update(fit_real_weights(data, root, folder, now_ms))
        except NotYet as e:
            why = str(e)
        else:
            study["freeze_ms"] = max(now_ms, int(time.time() * 1000))
            start = study["freeze_ms"] + evidence.EMBARGO_MS
            study["evaluation_window"] = [start, start + REAL_WINDOW]
            atomic_write(receipt, json.dumps(study))
    if "evaluation_window" in study and "scores" not in study:
        start, end = study["evaluation_window"]
        if now_ms >= end + ta.GAP and max(data["ts"], default=0) >= end + ta.GAP:
            try:
                X, net, ts, strat = ta.arrays(ta.read(table, target="net_sim_bps"))
                if strat is not None:
                    keep = strat < len(ta.STRATEGIES)   # B275 rows are code "other"
                    X, net, ts = X[keep], net[keep], ts[keep]
            except ValueError as e:
                if "no net_sim_bps column" not in str(e):
                    raise
                why = "the replay table has no simulated after-cost labels"
            else:
                test = (ts >= start) & (ts < end) & np.isfinite(net)
                study["scores"] = score_real_weights(folder, X[test], net[test], ts[test])
                study["evaluated_table"] = table.name
                study["manifest_id"] = evidence.manifest_of(out_dir, table)
                atomic_write(receipt, json.dumps(study))

    scores = study.get("scores", {})
    rows = []
    for name, weights in REAL_WEIGHTS.items():
        score = scores.get(name, {})
        compared_to = "no trade" if name == "pooled" else "Live 5 / Demo 5"
        # The registration identifies the same look while it is waiting and after it is scored.
        row = evidence.line("B219 real trade weights", f"{stem.name}: Live {weights[0]} / Demo {weights[1]}",
                            score.get("chance"), freeze_time=study.get("freeze_ms"), post_freeze=True,
                            data_window=[study["registered_ms"]], cost_column="sim", months=score.get("months"),
                            manifest_id=study.get("manifest_id", ""), compared_to=compared_to, unit="bps/opportunity")
        rows.append({**row, "evaluation_window": study.get("evaluation_window"), "net_bps": score.get("net_bps")})

    qs = evidence.bh(evidence.read(out_dir) + rows)
    arms = {}
    for name, row in zip(REAL_WEIGHTS, rows):
        label, reason = evidence.label(row, qs.get(row["id"]))
        score = scores.get(name, {})
        verdict = "insufficient"
        if label == "credible negative":
            verdict = "rejected"
        elif label == "credible positive":
            if (score.get("absolute_low_bps") or 0) > 0:
                verdict = "proven"
            else:
                reason = "absolute after-cost expectancy is unproven"
        elif not row["chance_ran"]:
            reason = "too few taken trades in the prospective window" if scores else why
        row.update(verdict=verdict, verdict_reason=reason)
        arms[name] = {"weights": REAL_WEIGHTS[name], "verdict": verdict, "why": reason, "q": qs[row["id"]],
                      "net_bps": score.get("net_bps"), "difference_bps": row["mean_bps"], "taken": score.get("taken")}
    evidence.append(out_dir, rows)

    proven = [name for name, arm in arms.items() if name != "pooled" and arm["verdict"] == "proven"]
    selected = max(proven, key=lambda name: arms[name]["difference_bps"], default="pooled")
    said = f"{selected} is the proven research candidate" if proven else "keep the incumbent weights"
    return {**{k: v for k, v in study.items() if k != "scores"}, "arms": arms, "selected": selected, "said": said}


# ---------- B242b: the challenger that also learns from Live's and Demo's taken and skipped signals ----------
TEST_DAYS = 28             # the newest days of the table the champion test judges it on: no signal before them is learned
LATE_MS = 5 * MINUTE_MS    # a row logged later than this after its decision minute may hold later news: not learned
SIGNAL_LOGS = (("live", ("logs", "live", "decisions.jsonl"), '"event": "signal_row"'),
               ("demo", ("logs", "paper_lab", "signal_rows.jsonl"), ""))


def signal_rows(root: Path, rule: str, names, before_ms: int, sides=None) -> Dict[str, Any]:
    """Every Live and Demo signal decided before before_ms, taken or skipped, with the inputs it logged at decision
    time (names: the table's columns, in order). Its label is the simulated net of `rule`, the table's exit, from the
    outcome store (tools/outcomes.py): the same exit for taken and skipped alike, completed outcomes only, and (sides:
    {decision: +1/-1} from the table) only where the table's decision has the signal's side. What a taken one really
    made (data/experience, joined by source, ref, coin AND strategy) stays in "actual", never a label. taken: 1 joined
    to a closed trade, 0 a Live row that says it was not filled, -1 unknown. One row per decision: Live's first."""
    import numpy as np
    import experience
    import outcomes

    actual: Dict[tuple, float] = {}
    for t in experience._lines(experience.store_dir(root) / "trades.jsonl"):
        source = {"live": "live", "paper": "demo"}.get(t.get("source"))
        if source and t.get("ref") is not None and t.get("net_bps") is not None and t.get("strategy"):
            actual.setdefault((source, str(t["ref"]), experience._coin(t.get("coin") or t.get("inst")), t["strategy"]),
                              float(t["net_bps"]))
    found, late, wrong_side = {}, 0, 0
    for source, rel, word in SIGNAL_LOGS:
        for r in experience._lines(Path(root).joinpath(*rel), word):
            strategy, inputs = r.get("strategy"), r.get("inputs")
            if r.get("event", "signal_row") != "signal_row" or strategy not in ta.STRATEGIES or not inputs \
                    or r.get("action") not in ("LONG", "SHORT") or not r.get("ts_ms"):
                continue
            ms = int(r["candle_ms"]) + MINUTE_MS if r.get("candle_ms") else int(r["ts_ms"])   # replay: the next minute's open
            if not ms < before_ms:
                continue
            if int(r["ts_ms"]) - ms > LATE_MS:
                late += 1
                continue
            code, coin = ta.STRATEGIES.index(strategy), experience._coin(r.get("inst_id"))
            key = decision(coin, code, ms)
            if sides is not None and sides.get(key) != (1 if r["action"] == "LONG" else -1):
                wrong_side += 1   # the table's decision is the other side, or not there: its outcome is not this signal's
                continue
            took = actual.get((source, str(r.get("ref")), coin, strategy))
            said = str(r.get("outcome") or "")
            status = 1 if took is not None else 0 if source == "live" and said and "filled" not in said else -1
            have = found.get(key)
            if have is None or (have["source"] != "live" and source == "live"):
                row = [code if n == "strategy" else float(inputs[n]) if isinstance(inputs.get(n), (int, float)) else np.nan
                       for n in names]
                found[key] = {"source": source, "ms": ms, "row": row, "actual": took,
                              "taken": max(status, have["taken"]) if have else status}
            else:
                have["taken"] = max(have["taken"], status)
                have["actual"] = have["actual"] if have["actual"] is not None else took
    sim: Dict[tuple, float] = {}
    if found:
        first = min(v["ms"] for v in found.values())
        lo = outcomes.bc.month_ms(time.strftime("%Y-%m", time.gmtime(first / 1000)))
        for coin, _variant, strategy, ms, _fixed, net_sim, reason, *_ in outcomes.rows(root, [rule], spans=[(lo, 1 << 62)]):
            if strategy in ta.STRATEGIES and net_sim is not None and math.isfinite(net_sim) \
                    and reason not in outcomes.UNFINISHED:   # an exit the candles have not reached is no label
                sim[decision(coin, ta.STRATEGIES.index(strategy), ms)] = float(net_sim)
    keep = [(k, v) for k, v in found.items() if k in sim]
    nan = float("nan")
    return {"X": np.asarray([v["row"] for _, v in keep], dtype=np.float32).reshape(len(keep), len(names)),
            "sim": np.asarray([sim[k] for k, _ in keep], dtype=np.float32),
            "actual": np.asarray([nan if v["actual"] is None else v["actual"] for _, v in keep], dtype=np.float32),
            "taken": np.asarray([v["taken"] for _, v in keep], dtype=np.int8),
            "live": np.asarray([v["source"] == "live" for _, v in keep], dtype=bool),
            "ts": np.asarray([v["ms"] for _, v in keep], dtype=np.int64),
            "counts": {"signals": len(found), "no_outcome": len(found) - len(keep), "logged_late": late,
                       "wrong_side": wrong_side}}


def _sides(data, X, ts, strat) -> Dict[tuple, int]:
    """{decision: +1/-1}: the side of each of the table's decisions, to match a signal's outcome to its side."""
    import numpy as np
    names, coins = list(data.get("inputs") or ()), data.get("coin_names")
    if "side" not in names or not coins or "coin" not in data:
        return {}   # no side known: no signal's outcome can be matched to it, so none is learned
    coin = np.frombuffer(data["coin"], dtype=np.uint16)
    j = names.index("side")
    return {decision(coins[int(c)], int(s), int(t)): (1 if x > 0 else -1)
            for c, s, t, x in zip(coin, strat, ts, X[:, j]) if np.isfinite(x)}


def signal_challenger(data, X, ysim, ts, strat, fit, val, test, cut, rule: str, stem: Path, root: Path = ROOT,
                      previous=None):
    """The one model's recipe with lgbw's age weights, learning the replay's fit trades and every matured Live and
    Demo signal (taken and skipped, each at REAL_WEIGHTS["pooled"]) decided before the newest TEST_DAYS of the table.
    Every target is on the simulated cost (ysim: the table's net_sim_bps; the signals' outcome-store sim), and its
    champion test judges on the same column (meta cost_column). It learned until there, so the champion test judges
    both players only on the days after (champion_test takes the later split). Returns (meta, report, {final path:
    written temp file}) for the caller to publish, or None when previous (this table's meta) learned the same rows.
    NotYet when too few."""
    import hashlib
    import lightgbm as lgb
    import numpy as np

    learned_until = max(int(cut), int(ts.max()) - TEST_DAYS * DAY_MS)
    try:
        got = signal_rows(root, rule, data["inputs"], learned_until - ta.GAP, _sides(data, X, ts, strat))
    except ImportError as e:   # shortcut: the outcome store's readers must import in this Python; say so, train nothing
        raise Keep(f"the outcome store cannot be read here ({e})") from e
    taken, n = got["taken"], len(got["ts"])
    rows = hashlib.sha256(b"".join(np.ascontiguousarray(got[k]).tobytes() for k in ("X", "sim", "taken", "live", "ts"))
                          + str(learned_until).encode()).hexdigest()
    if previous and (previous.get("signals") or {}).get("rows_digest") == rows and Path(f"{stem}.npy").exists():
        return None   # the same eligible rows: no refit, the published answers stay
    if n < RECENT_LEAST or not (taken == 1).any() or not (taken == 0).any():
        raise NotYet(f"{n} matured Live/Demo signals before {time.strftime('%Y-%m-%d', time.gmtime(learned_until / 1000))}"
                     f" ({int((taken == 1).sum())} taken, {int((taken == 0).sum())} skipped, {int((taken == -1).sum())}"
                     f" unknown); {RECENT_LEAST} with both kinds needed")
    live_w, demo_w = REAL_WEIGHTS["pooled"]
    own = (fit | val) & np.isfinite(ysim)   # a replay row without a simulated cost is no target
    if not (own & fit).any() or not (own & val).any():
        raise NotYet("the table has no simulated cost (net_sim_bps) to learn the replay rows on")
    X2, y2 = np.vstack([X[own], got["X"]]), np.r_[ysim[own], got["sim"]]
    fit2 = np.r_[fit[own], np.ones(n, dtype=bool)]
    weight = np.r_[ta.recent_weight(ts, fit)[np.isfinite(ysim[fit])], np.where(got["live"], live_w, demo_w)]   # per fit row
    booster = ta.fit_booster(X2, y2, fit2, ~fit2, inputs=list(data["inputs"]), weight=weight)
    p = np.asarray(booster.predict(X), dtype=np.float32)
    p_test = p[test].astype(float)
    p_test[ts[test] < learned_until] = np.nan   # decisions it may have seen as signals are never its picks here
    leans_on = [f for g, f in sorted(zip(booster.feature_importance("gain"), data["inputs"]), reverse=True)[:8] if g > 0]
    meta, report = ta.judge(data, "LIGHTGBM, RECENT WEIGHTED + TAKEN AND SKIPPED SIGNALS (B242b)", p[val], p_test, leans_on)
    both = (taken == 1) & np.isfinite(got["actual"])
    meta.update(split_ms=learned_until, cost_column="sim", signals={
        **got["counts"], "learned": n, "taken": int((taken == 1).sum()), "skipped": int((taken == 0).sum()),
        "unknown": int((taken == -1).sum()), "live": int(got["live"].sum()), "demo": int((~got["live"]).sum()),
        "label": f"simulated {rule} exit for taken and skipped alike; actual fills only in actual_*, never a label",
        "actual_n": int(both.sum()),
        "actual_net_bps": round(float(got["actual"][both].mean()), 2) if both.any() else None,
        "simulated_net_bps_of_those": round(float(got["sim"][both].mean()), 2) if both.any() else None,
        "learned_until_ms": learned_until, "rows_digest": rows})
    files = {}
    for path, write in ((Path(f"{stem}.npy"), lambda f: np.save(f, p)),
                        (Path(f"{stem}.txt"), lambda f: f.write(booster.model_to_string().encode()))):
        tmp = path.with_name(path.name + ".new")
        with open(tmp, "wb") as fh:
            write(fh)
        files[path] = tmp
    # the .json (written last) names its answers' bytes, so the judge never scores answers it does not describe
    meta["answers_sha256"] = {path.name: hashlib.sha256(tmp.read_bytes()).hexdigest()
                              for path, tmp in files.items() if path.name.endswith(".npy")}
    return meta, report + (f"\nB242b: learned until {time.strftime('%Y-%m-%d', time.gmtime(learned_until / 1000))} from "
                           f"{n} Live/Demo signals ({int((taken == 1).sum())} taken, {int((taken == 0).sum())} skipped, "
                           f"{int((taken == -1).sum())} unknown), labels simulated under {rule}, like the replay rows; the "
                           f"champion test starts there on the simulated cost. LightGBM {lgb.__version__}.\n"), files


FITTERS: Dict[str, Callable[..., Fitted]] = {"xgb": fit_xgboost, "cat": fit_catboost, "ert": fit_extratrees,
                                             "lin": fit_linear, "lgbw": fit_recent}
TIMED = ("lgbw",)   # the fitters that also get the decision times


def fit_one(kind: str, X, y, fit, val, ts) -> Fitted:
    return FITTERS[kind](X, y, fit, val, *((ts,) if kind in TIMED else ()))


def train(table: Path, models: Path, out_dir: Path, skip: Tuple[str, ...] = (), *, worker_root=None) -> List[str]:
    """Trains every challenger this Python has the library for. Returns their names. skip: B144, the benched ones
    that sit this round out (their files stay as they are, from the round they last ran)."""
    import numpy as np
    data = ta.read(table)
    X, y, ts, _strat = ta.arrays(data)
    known = _strat < len(ta.STRATEGIES)   # B275 rows stay out of the agent fit
    X, y, ts, _strat = X[known], y[known], ts[known], _strat[known]
    fit, val, test, cut = ta.split(ts)
    delegated = {}
    if worker_root is not None:
        from tools.worker_farm import booster_work

        delegated = booster_work.dispatch(worker_root, X, y, ts, fit, val, cut, skip)
    folder, rule, done = Path(models) / "challengers", ta.rule_of(table), []
    folder.mkdir(parents=True, exist_ok=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for kind, title in LIBRARIES.items():
        if kind in skip:
            print(f"  {title}: benched, not this round (B144)", flush=True)
            continue
        if kind == "lgbr":   # B219's weight study, and since B242b a champion-test challenger on taken and skipped signals
            stem = folder / f"{kind}_{rule}"
            got = recent_test(table, data, ROOT, Path(out_dir), stem)
            try:
                previous = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = {}
            ysim = ta.arrays(ta.read(table, (*data["inputs"], "net_sim_bps")))[0][:, -1][known]   # the simulated cost column
            meta, report = {"signals": {}}, ""
            try:
                made = signal_challenger(data, X, ysim, ts, _strat, fit, val, test, cut, rule, stem, ROOT,
                                         previous if previous.get("table") == table.name else None)
            except Keep as e:   # the fit could not run here: the published answers stay untouched
                print(f"  {title}: not refit, its published answers stay ({e})", flush=True)
                done.append(title)
                continue
            except NotYet as e:   # the fit ran and found too few rows: remove the old answers, never judge an older round's
                meta["signals"]["said"] = f"not trained: {e}"
                made = (meta, report, {Path(f"{stem}.npy"): None})
            if made is None:
                print(f"  {title}: the same Live/Demo signal rows as its published answers; not refit", flush=True)
                done.append(title)
                continue
            meta, report, files = made
            for path, tmp in files.items():   # a whole set first; the .json last, as the commit marker the judge reads
                durable_replace(tmp, path) if tmp else path.unlink(missing_ok=True)
            atomic_write(stem.with_suffix(".json"), json.dumps(
                {**meta, "model": title, "table": table.name, "recent_test": got}, indent=1))
            atomic_write((Path(out_dir) / f"{stem.name}_{time.strftime('%Y%m%d-%H%M')}.txt"),
                f"{title.upper()}: PROSPECTIVE WEIGHT TEST (B219)\n" + json.dumps(got, indent=2) + "\n\n"
                + (report or f"B242b: {meta['signals']['said']}\n"))
            print(f"  {title}: {got['said']}; B242b: {meta['signals'].get('said') or 'trained'}", flush=True)
            done.append(title)
            continue
        if kind not in FITTERS:
            continue
        stem = folder / f"{kind}_{rule}"
        try:
            predict, gain, save, version = delegated.get(kind) or fit_one(kind, X, y, fit, val, ts)
        except ModuleNotFoundError as e:
            print(f"  {title}: {e.name} is not installed here; skipped", flush=True)
            continue
        p = np.asarray(predict(X), dtype=np.float32)
        leans_on = [f for g, f in sorted(zip(gain, data["inputs"]), reverse=True)[:8] if g > 0]
        meta, report = ta.judge(data, f"{title.upper()} AS A CHALLENGER", p[val], p[test], leans_on)
        with atomic_output(f"{stem}.npy") as draft, draft.open("wb") as file:
            np.save(file, p)
        with TemporaryDirectory(dir=stem.parent) as stage:
            save(Path(stage) / stem.name)
            for draft in Path(stage).iterdir():
                durable_replace(draft, stem.parent / draft.name)
        atomic_write(stem.with_suffix(".json"), json.dumps(
            {**meta, "model": f"{title} {version}", "table": table.name, "rows": len(p)}, indent=1))
        atomic_write((Path(out_dir) / f"{stem.name}_{time.strftime('%Y%m%d-%H%M')}.txt"), report)
        print(f"  {title} {version} trained on {table.name}", flush=True)
        done.append(title)
    return done


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def answers_ok(meta: Dict[str, Any], path: Path) -> bool:
    """Lgbr's answers must match the sha256 its .json names (missing: refused); another challenger's only when its
    .json names one. Used by the champion test's judge and the final exam."""
    digest = (meta.get("answers_sha256") or {}).get(Path(path).name)
    if digest is None:
        return not Path(path).name.startswith("lgbr_")
    return _sha256(path) == digest


def judge(table: Path, models: Path, out_dir: Path, report: Path | None = None,
          challengers: List[Tuple[str, Path]] | None = None, skip: Tuple[str, ...] = ()) -> List[str]:
    """The champion test for every challenger trained on this table. One line each, also added to the round's report.
    challengers: (name, its answers) of another kind of challenger (tools/online_forest.py) instead of these.
    skip: B144, the benched kinds: not judged again, also when this round reuses the table they last ran on."""
    import champion_test as ct
    rule = ta.rule_of(table)
    place = Path(models) / f"lightgbm_all_{rule}.txt"
    champions = ["breakout", "massa", *([str(place)] if place.exists() else [])]
    lines = []
    if challengers is None:
        challengers = [(t, Path(models) / "challengers" / f"{kind}_{rule}.npy") for kind, t in LIBRARIES.items()
                       if kind not in skip]
    for title, answers in challengers:
        try:
            meta = json.loads(answers.with_suffix(".json").read_text(encoding="utf-8"))
            if meta.get("table") != table.name:
                continue   # an older table's: not trained this round
            if not answers.exists():   # lgbr gave no answers this round (B219 study only, or too few signals)
                lines.append(f"CHALLENGER {title}: no answers this round, not judged "
                             f"({(meta.get('signals') or {}).get('said') or 'research study only'})")
                continue
            if not answers_ok(meta, answers):   # answers and metadata from different fits
                lines.append(f"CHALLENGER {title}: its answers do not match their metadata, not judged")
                continue
            text, won = ct.run(table, str(answers), champions)
        except FileNotFoundError:
            continue   # never trained
        except Exception as e:  # noqa: BLE001
            lines.append(f"CHALLENGER {title}: the champion test did not run ({type(e).__name__}: {e})")
            continue
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        atomic_write((Path(out_dir) / f"toets_{answers.stem}_{time.strftime('%Y%m%d-%H%M')}.txt"), text)
        results = ", ".join(f"{'the champion' if c == str(place) else c}: {'won' if w else 'lost'}"
                            for c, w in zip(champions, won))
        lines.append(f"CHALLENGER {title} (the bot never loads it) against {results}")
    if lines and report and Path(report).exists():
        with open(report, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="XGBoost and CatBoost as challengers of the one model (read-only).")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--train", action="store_true")
    what.add_argument("--judge", action="store_true")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--report", default="", help="with --judge: add the lines to this report")
    ap.add_argument("--skip", default="", help="kinds that sit this round out, comma list (B144): not trained, not judged")
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir), a.table)
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 1
    if a.train:
        try:
            train(table, Path(a.models), Path(a.out_dir), tuple(k for k in a.skip.split(",") if k), worker_root=ROOT)
        except ValueError as e:
            print(f"  Not trained: {e}", flush=True)
            return 1
        return 0
    lines = judge(table, Path(a.models), Path(a.out_dir), Path(a.report) if a.report else None,
                  skip=tuple(k for k in a.skip.split(",") if k))
    print("\n".join(lines) or f"  No challenger was trained on {table.name}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
