"""Loss-cause targets for mature Demo selector outcomes."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from pathlib import Path

from engine.core.state import atomic_write
from engine.learning import demo_selector_rows, evidence, loss_review


DAY_MS = loss_review.DAY_MIN * 60_000
LOSS_CLASSES = (*loss_review.CAUSES, "unknown")
CAUSE_CLASSES = (*LOSS_CLASSES, "win", "nonloss")
SIGNAL_FEATURES = (*(name for name in demo_selector_rows.ONE_MODEL_INPUTS
                     if name not in ("strategy", *demo_selector_rows.FORECAST_FEATURES)), "btc_wild")
CAUSE_FEATURES = (*SIGNAL_FEATURES, "strategy_code", "exit_code")
CAUSE_ROUNDS = 40


def _eligible(row, as_of):
    if not isinstance(row, Mapping) or row.get("source") != "demo":
        return False
    decision, opened, closed, processed, mature = (row.get(k) for k in
        ("decision_ms", "opened_ms", "closed_ms", "processed_ms", "matures_ms"))
    known = row.get("outcome_available_ms", mature)
    return (demo_selector_rows._digest(row.get("row_id"), 20)
            and all(demo_selector_rows._time(t) for t in (decision, opened, closed, processed, mature, known))
            and decision <= opened < closed <= processed and mature == processed + evidence.EMBARGO_MS
            and mature <= known < as_of
            and isinstance(row.get("inst"), str) and bool(row["inst"]) and row.get("side") in ("long", "short")
            and demo_selector_rows._finite(row.get("net_bps")))


def _observed_bps(observation, start, end, as_of, *, allow_lower_bound=False):
    if not isinstance(observation, Mapping):
        return None
    left, right, seen, bps = (observation.get(name) for name in ("from_ms", "through_ms", "observed_ms", "bps"))
    lower_bound = observation.get("lower_bound", False)
    if (type(lower_bound) is not bool or (lower_bound and not allow_lower_bound)
            or not all(demo_selector_rows._time(t) for t in (left, right, seen))
            or not right <= seen < as_of or not demo_selector_rows._finite(bps)):
        return None
    covered = start <= left <= right <= end if lower_bound else left == start and right == end
    return bps if covered else None


def _costs_only(row):
    gross, fees, funding = (row.get("gross_bps"), row.get("fees_bps"), row.get("funding_bps", 0.0))
    if not all(demo_selector_rows._finite(value) for value in (gross, fees, funding)):
        return False
    # The row reader reconciles gross against realized net at the paper journal's dollar precision.
    before_fees = float(gross) + funding
    return gross >= 0 and before_fees >= 0 and fees < 0 and before_fees + fees < 0


def _wrong_situation(row, proof):
    if not isinstance(proof, Mapping):
        return False
    start, end, seen = (proof.get(k) for k in ("from_ms", "through_ms", "observed_ms"))
    count, mean = proof.get("n"), proof.get("mean_net_bps")
    return (all(demo_selector_rows._time(t) for t in (start, end, seen)) and start <= end <= seen <= row["decision_ms"]
            and proof.get("strategy") == row.get("strategy")
            and proof.get("situation") == row.get("selector_situation")
            and row.get("selector_situation") not in (None, "situation unknown")
            and type(count) is int and count >= loss_review.bootstrap.SPOT_ENOUGH
            and demo_selector_rows._finite(mean) and mean < 0)


def _cause(row, observation, as_of):
    if row["net_bps"] >= 0:
        return "win" if row["net_bps"] > 0 else "nonloss"
    if (not isinstance(observation, Mapping) or observation.get("inst") != row["inst"]
            or observation.get("side") != row["side"]):
        observation = {}
    opened, closed, decision = (row[k] for k in ("opened_ms", "closed_ms", "decision_ms"))
    mfe_receipt = observation.get("mfe")
    mfe = _observed_bps(mfe_receipt, opened, closed, as_of, allow_lower_bound=True)
    if mfe is not None and mfe < 0:
        mfe = None
    exact_mfe = mfe is not None and not mfe_receipt.get("lower_bound", False)
    upper = _observed_bps(observation.get("mfe_upper"), opened, closed, as_of)
    if upper is not None and (upper < 0 or mfe is not None and upper < mfe):
        upper = None
    max_mfe = mfe if exact_mfe else upper
    short_hold = closed - opened < DAY_MS
    fwd = _observed_bps(observation.get("fwd_1d"), decision, decision + DAY_MS, as_of) if short_hold else None
    matches = {
        "costs only": _costs_only(row),
        "exit too late": mfe is not None and mfe >= loss_review.LATE_BPS,
        "out too soon": fwd is not None and fwd > loss_review.COST_BPS,
        "bad entry": max_mfe is not None and max_mfe < loss_review.EARLY_BPS,
        "wrong situation": _wrong_situation(row, observation.get("weak_spot")),
        "other": (exact_mfe or (max_mfe is not None and max_mfe < loss_review.LATE_BPS
                                and mfe is not None and mfe >= loss_review.EARLY_BPS)) and (not short_hold or fwd is not None),
    }
    return next((cause for cause in loss_review.CAUSES if matches.get(cause)), "unknown")


def _unique_eligible(rows, as_of):
    eligible = {}
    for row in rows:
        if _eligible(row, as_of):
            row_id = row["row_id"]
            if eligible.setdefault(row_id, row) != row:
                eligible[row_id] = None
    return sorted((row for row in eligible.values() if row is not None), key=lambda row: (row["decision_ms"], row["row_id"]))


def weak_spot_receipts(rows, as_of_ms):
    """Use only strategy/situation outcomes already available when the tagged trade entered."""
    ordered = _unique_eligible(rows, as_of_ms)
    released = sorted(ordered, key=lambda row: row.get("outcome_available_ms", row["matures_ms"]))
    next_result, evidence_by_context, receipts = 0, {}, {}

    def context(row):
        return row.get("strategy"), row.get("selector_situation")

    for row in ordered:
        decision = row["decision_ms"]
        while next_result < len(released):
            prior = released[next_result]
            known = prior.get("outcome_available_ms", prior["matures_ms"])
            if known >= decision:
                break
            start, end = prior["decision_ms"], prior["processed_ms"]
            info = evidence_by_context.setdefault(context(prior), {"from_ms": start, "through_ms": end, "n": 0, "sum": 0.0})
            info.update(from_ms=min(info["from_ms"], start), through_ms=max(info["through_ms"], end),
                        n=info["n"] + 1, sum=math.fsum((info["sum"], prior["net_bps"])), observed_ms=known)
            next_result += 1
        strategy, situation = context(row)
        info = evidence_by_context.get(context(row))
        if info and info["n"] >= loss_review.bootstrap.SPOT_ENOUGH and info["sum"] < 0:
            receipts[row["row_id"]] = {"strategy": strategy, "situation": situation, "from_ms": info["from_ms"],
                                       "through_ms": info["through_ms"], "observed_ms": info["observed_ms"],
                                       "n": info["n"], "mean_net_bps": info["sum"] / info["n"]}
    return receipts


def label_rows(rows, market_observations, as_of_ms):
    """Return row IDs and cause tags in decision order for the normalized Demo rows.

    Each observation is keyed by row ID and bears the instrument and trade side. Its optional ``mfe`` and
    ``fwd_1d`` measures contain signed ``bps``, exact ``from_ms`` and ``through_ms``, and ``observed_ms``.
    An MFE ``lower_bound`` may cover a smaller window within the hold and can establish a late exit.
    ``mfe_upper`` bounds the extremes over the complete hold and can establish a bad entry.
    A ``weak_spot`` can carry a prior strategy/situation statistic with its sample window, timestamp,
    sample count ``n``, and ``mean_net_bps``. These measurements and the tags are outcome targets.
    """
    if not demo_selector_rows._time(as_of_ms):
        raise ValueError("loss label cutoff must be positive integer milliseconds")
    if not isinstance(market_observations, Mapping):
        raise ValueError("market observations must be keyed by Demo row ID")
    return [{"row_id": row["row_id"], "cause": _cause(row, market_observations.get(row["row_id"]), as_of_ms)}
            for row in _unique_eligible(rows, as_of_ms)]


def _encode(inputs, strategy_code, exit_code):
    def numeric(name):
        value = inputs.get(name)
        return float(value) if demo_selector_rows._finite(value) else math.nan
    return [*(numeric(name) for name in SIGNAL_FEATURES), strategy_code, exit_code]


class CauseModel:
    def __init__(self, booster, classes, strategies, exits, means, n_fit, as_of_ms):
        self._booster = booster
        self._classes = tuple(classes)
        self._strategies, self._exits = dict(strategies), dict(exits)
        self._means = dict(means)
        self._n_fit, self._as_of_ms = n_fit, as_of_ms

    @property
    def metadata(self):
        return {"schema": 1, "model": "lightgbm", "classes": list(self._classes), "features": list(CAUSE_FEATURES),
                "strategy_codes": dict(self._strategies), "exit_codes": dict(self._exits),
                "class_mean_net_bps": dict(self._means), "n_fit": self._n_fit, "as_of_ms": self._as_of_ms}

    def predict_proba(self, inputs, strategy, exit_variant):
        """Score the causal signal snapshot and the recipe under consideration."""
        if (not isinstance(inputs, Mapping) or not isinstance(strategy, str) or strategy not in self._strategies
                or not isinstance(exit_variant, str) or exit_variant not in self._exits):
            return None
        import numpy as np
        matrix = np.asarray([_encode(inputs, self._strategies[strategy], self._exits[exit_variant])], dtype=float)
        try:
            got = self._booster.predict(matrix, num_threads=1)
        except Exception:  # noqa: BLE001  a scoring failure leaves the optional auxiliary unavailable
            return None
        if got.shape != (1, len(self._classes)):
            return None
        probabilities = [float(p) for p in got[0]]
        if not all(0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-10):
            return None
        return dict(zip(self._classes, probabilities))


def _label_matches_net(tag, net):
    return (net > 0 and tag == "win") or (net == 0 and tag == "nonloss") or (net < 0 and tag in LOSS_CLASSES)


def _training_tag(row, tag):
    if not _label_matches_net(tag, row["net_bps"]):
        return False
    identity = demo_selector_rows._identity(row)
    decision, available, frozen = (row.get(k) for k in ("decision_ms", "available_ms", "selector_frozen_ms"))
    strategy, exit_variant, inputs = (row.get(k) for k in ("strategy", "exit_variant", "inputs"))
    if (identity is None or not all(demo_selector_rows._time(t) for t in (available, frozen))
            or not frozen <= decision <= available <= row["opened_ms"]
            or not all(isinstance(s, str) and s and s.strip() == s for s in (strategy, exit_variant))
            or not isinstance(inputs, Mapping) or inputs.get("side") != (1 if row["side"] == "long" else -1)):
        return False
    ref = f"{identity[-1]}:{decision}:{row['inst']}"
    return (row["row_id"] == demo_selector_rows.paper_experiments.definition_id({"recipe": "B393", "ref": ref})
            and row.get("signal_id") == f"okx:{row['inst']}:{decision}:{strategy}")


def _artifact_path(path):
    path = Path(path)
    if path.is_symlink() or any(word in path.name.casefold() for word in ("key", "secret", "token", "api", "settings", "login")):
        raise ValueError("invalid Demo cause model artifact path")
    return path


def fit_cause_model(rows, tags, as_of_ms, *, path=None):
    """Fit on the normalized Demo rows and tags produced at this cutoff. Return None with fewer than two classes."""
    if not demo_selector_rows._time(as_of_ms):
        raise ValueError("cause model cutoff must be positive integer milliseconds")
    by_id = {}
    for tag in tags:
        if not isinstance(tag, Mapping) or not demo_selector_rows._digest(tag.get("row_id"), 20):
            continue
        row_id, cause = tag["row_id"], tag.get("cause")
        cause = cause if isinstance(cause, str) else None
        if by_id.setdefault(row_id, cause) != cause:
            by_id[row_id] = None
    fit = [(row, by_id.get(row["row_id"])) for row in _unique_eligible(rows, as_of_ms)]
    fit = [(row, tag) for row, tag in fit if _training_tag(row, tag)]
    present = {tag for _, tag in fit}
    classes = tuple(cause for cause in CAUSE_CLASSES if cause in present)
    if len(classes) < 2:
        return None

    import lightgbm as lgb
    import numpy as np
    strategy_codes = {name: n for n, name in enumerate(sorted({row["strategy"] for row, _ in fit}))}
    exit_codes = {name: n for n, name in enumerate(sorted({row["exit_variant"] for row, _ in fit}))}
    class_codes = {name: n for n, name in enumerate(classes)}
    matrix = np.asarray([_encode(row["inputs"], strategy_codes[row["strategy"]], exit_codes[row["exit_variant"]])
                         for row, _ in fit], dtype=float)
    target = np.asarray([class_codes[tag] for _, tag in fit], dtype=int)
    dataset = lgb.Dataset(matrix, label=target, feature_name=list(CAUSE_FEATURES),
                          categorical_feature=["strategy_code", "exit_code"])
    net = {cause: [] for cause in classes}
    for row, tag in fit:
        net[tag].append(row["net_bps"])
    means = {cause: math.fsum(v / len(values) for v in values) for cause, values in net.items()}
    params = {"objective": "multiclass", "num_class": len(classes), "learning_rate": 0.05, "num_leaves": 7,
              "min_data_in_leaf": 5, "seed": 7, "deterministic": True, "force_col_wise": True,
              "num_threads": 1, "verbosity": -1}
    model = CauseModel(lgb.train(params, dataset, num_boost_round=CAUSE_ROUNDS), classes, strategy_codes,
                       exit_codes, means, len(fit), as_of_ms)
    if path is not None:
        payload = {**model.metadata, "model_text": model._booster.model_to_string()}
        atomic_write(_artifact_path(path), json.dumps(payload, sort_keys=True, allow_nan=False))
    return model


def _valid_codes(codes):
    return (isinstance(codes, dict) and bool(codes) and all(k and k.strip() == k and type(codes[k]) is int and codes[k] == i
                                                          for i, k in enumerate(sorted(codes))))


def decode_cause_model(raw):
    """Decode the exact auxiliary artifact bytes used by the caller's integrity check."""
    if not isinstance(raw, bytes):
        return None
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict) or type(payload.get("schema")) is not int or payload["schema"] != 1:
            return None
        classes, features = payload.get("classes"), payload.get("features")
        strategies, exits = payload.get("strategy_codes"), payload.get("exit_codes")
        means = payload.get("class_mean_net_bps")
        n_fit, as_of = payload.get("n_fit"), payload.get("as_of_ms")
        if (payload.get("model") != "lightgbm" or features != list(CAUSE_FEATURES)
                or not isinstance(classes, list) or len(classes) < 2
                or classes != [cause for cause in CAUSE_CLASSES if cause in classes]
                or not _valid_codes(strategies) or not _valid_codes(exits)
                or not isinstance(means, dict) or means.keys() != set(classes)
                or not all(demo_selector_rows._finite(v) and _label_matches_net(cause, v) for cause, v in means.items())
                or type(n_fit) is not int or n_fit < len(classes) or not demo_selector_rows._time(as_of)):
            return None
        import lightgbm as lgb
        booster = lgb.Booster(model_str=payload["model_text"])
        if booster.feature_name() != features or booster.num_model_per_iteration() != len(classes):
            return None
        return CauseModel(booster, classes, strategies, exits, means, n_fit, as_of)
    except Exception:  # noqa: BLE001  optional artifact can be absent, unreadable, or incompatible
        return None


def load_cause_model(path):
    """Load a previously written auxiliary artifact, or return None when unavailable."""
    try:
        raw = _artifact_path(path).read_bytes()
    except (OSError, TypeError, ValueError):
        return None
    return decode_cause_model(raw)
