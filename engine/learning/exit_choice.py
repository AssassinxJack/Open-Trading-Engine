"""B406 part B: the champion scores each exit at entry and keeps the best expected result.

The rows are the B164a outcome table: one row per signal and exit variant. The exit name is an input. MFE, MAE,
holding time and the result are labels only. The held-out exam minutes are not fit. This replaces the B128 table
learner for the choice at entry. The hard stop of the chosen plan stays in place.
"""
from __future__ import annotations

from math import isfinite
from typing import Any, Dict, Iterable, List, Optional, Sequence

LABELS = ("net_bps", "net_sim_bps", "mfe", "mae", "mfe_bps", "mae_bps", "hold_min", "holding_min",
          "result", "result_bps", "duration", "recovery")
MODEL_NAME = "exit_choice.txt"
PURGE_MS = 14 * 86_400_000
PLANS = {
    "auto_bodem": {"stop": 0.02, "tp": 0.04, "be": 0.015},
    "cow_milker": {"stop": 0.02, "tp": 0.06, "be": 0.01},
    "atr_1u": {"stop": 0.03, "tp": 0.05, "be": 0.02},
    "atr_15m": {"stop": 0.025, "tp": 0.04, "be": 0.012},
    "atr_5m": {"stop": 0.02, "tp": 0.03, "be": 0.01},
}


# Candidate plans apply at entry to the same frozen ATR distances on all routes.
VARIANTS = ("auto_bodem", "atr_stop_1_5", "atr_stop_2", "atr_be_1_5", "atr_be_2")


def round_findings(spec, regime, findings, cutoff_ms):
    """Look up eligible findings for this exact strategy, settings, regime and control exit."""
    for result in findings:
        if (result["verdict"] == "validated" and result["available_ms"] < cutoff_ms
                and result["regime"] == regime and result["control_exit"] == spec["control_exit"]
                and (result["strategy"], result["settings_id"]) == (spec["strategy"], spec["settings_id"])):
            yield result


def round_exits(spec, regime, findings, cutoff_ms, entry_cohort=None):
    """Only mature, validated one-change exit results expand the paper policy's eligible actions."""
    from engine.learning.exit_evidence import applied

    control = spec["control_exit"]
    allowed = {control}
    for result in round_findings(spec, regime, findings, cutoff_ms):
        if (result["kind"] == "exit" and applied(result) and result["recipe_cohort"] == entry_cohort
                and result["alternative_exit"] in spec["allowed_exits"]):
            allowed.add(result["alternative_exit"])
    return (control, *sorted(allowed - {control}))


def variant_plan(base: dict, name: str) -> dict:
    plan = {key: base.get(key) for key in ("stop", "tp", "be", "hold_min")}
    if not all(_finite(plan[k]) and plan[k] > 0 for k in ("stop", "tp", "be")):
        raise ValueError("the exit needs confirmed entry distances")
    key = "stop" if name.startswith("atr_stop_") else "be" if name.startswith("atr_be_") else None
    if key:
        plan[key] *= 1.5 if name.endswith("_1_5") else 2
    plan["stop"] = min(plan["stop"], 0.06)
    plan["hold_min"] = plan["hold_min"] or 1440
    return {**plan, "schema": "b406-exit", "exit_id": name}


class LookAhead(ValueError):
    """A label was offered as an input."""


def check_features(feature_names: Sequence[str]) -> None:
    banned = [name for name in feature_names if name in LABELS]
    if banned:
        raise LookAhead(f"labels are not inputs: {', '.join(banned)}")


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def prepare(rows: Iterable[Dict[str, Any]], feature_names: Sequence[str], exits: Sequence[str],
            exam: Iterable[int] = ()) -> Dict[str, Any]:
    """Keep rows whose exit is known."""
    from engine.decisions.assist import ONE_MODEL_INPUTS

    check_features(feature_names)
    blocked = set(exam)
    codes = {name: index for index, name in enumerate(exits)}
    kept = []
    for row in rows:
        exit_name = row.get("exit")
        ms = row.get("decision_ms")
        end, label = row.get("trade_end_ms"), row.get("label_end_ms")
        if (exit_name not in codes or type(ms) is not int or ms in blocked
                or type(end) is not int or type(label) is not int or not ms < end <= label
                or not _finite(row.get("net_bps"))):
            continue
        kept.append(row)
    kept.sort(key=lambda row: (row["decision_ms"], codes[row["exit"]]))
    return {"rows": kept, "exits": tuple(exits), "features": ONE_MODEL_INPUTS, "codes": codes}


def split_rows(rows: Sequence[Dict[str, Any]], train_frac: float = 0.6) -> tuple:
    if not rows:
        return [], []
    times = sorted({row.get("trade_start_ms", row["decision_ms"]) for row in rows})
    cut = times[min(len(times) - 1, max(0, int(len(times) * train_frac)))]
    train, hold = [], []
    for row in rows:
        start = row.get("trade_start_ms", row["decision_ms"])
        end, label = row.get("trade_end_ms"), row.get("label_end_ms")
        if type(end) is not int or type(label) is not int:
            continue
        if start >= cut:
            hold.append(row)
        elif max(end, label) < cut:
            train.append(row)
    return train, hold


def _matrix(rows: Sequence[Dict[str, Any]], features: Sequence[str], codes: Dict[str, int]):
    import numpy as np
    x, y = [], []
    for row in rows:
        values = []
        for name in features:
            value = row.get(name)
            values.append(float(value) if _finite(value) else np.nan)
        values.append(float(codes[row["exit"]]))
        x.append(values)
        y.append(float(row["net_bps"]))
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=np.float32)


def fit(rows: Iterable[Dict[str, Any]], feature_names: Sequence[str], exits: Sequence[str],
        exam: Iterable[int] = (), rounds: int = 20) -> Dict[str, Any]:
    """Fit a small LightGBM on entry features plus the exit code. Returns the booster and the book of exits."""
    import lightgbm as lgb
    ready = prepare(rows, feature_names, exits, exam)
    train, hold = split_rows(ready["rows"])
    if len(train) < 4 or not hold or len({row["exit"] for row in train}) < 2:
        from engine.learning.learned_loop import ExitDataUnavailable

        raise ExitDataUnavailable("too few outcome rows to score exits")
    x, y = _matrix(train, ready["features"], ready["codes"])
    booster = lgb.train(
        {"objective": "regression", "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 1,
         "verbose": -1, "seed": 7, "deterministic": True, "num_threads": 1},
        lgb.Dataset(x, y, weight=[row.get("weight", 1) for row in train], feature_name=[*ready["features"], "exit"]),
        num_boost_round=rounds,
    )
    return {"booster": booster, "features": ready["features"], "exits": ready["exits"], "codes": ready["codes"],
            "n_train": len(train), "n_hold": len(hold)}


def choose(model: Dict[str, Any], features: Dict[str, Any], exits: Optional[Sequence[str]] = None) -> str:
    """The exit with the highest expected net result. Ties keep the earlier exit, which is auto_bodem when it is first."""
    import numpy as np
    codes = model["codes"]
    names = tuple(name for name in (exits or model["exits"]) if name in codes)
    rows = []
    for name in names:
        values = [float(features[n]) if _finite(features.get(n)) else np.nan for n in model["features"]]
        values.append(float(codes[name]))
        rows.append(values)
    if not rows:
        return "auto_bodem"
    pred = model["booster"].predict(np.asarray(rows, dtype=np.float32), num_threads=1)
    return names[int(max(range(len(pred)), key=lambda i: (float(pred[i]), -i)))]


def entry_plan(model: Optional[Dict[str, Any]], features: Dict[str, Any], default: str = "auto_bodem", *, base: Optional[dict] = None) -> Dict[str, Any]:
    """Numeric stop, target and breakeven that Live's entry row can read. The exit id is not the plan."""
    name = default if not model else choose(model, features)
    if base is not None:
        return variant_plan(base, name)
    body = dict(PLANS.get(name, PLANS["auto_bodem"]))
    body.update(schema="b406-exit", exit_id=name)
    return body
