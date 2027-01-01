"""One decision of the One Engine model, the same code for training, the exam and Demo.

A policy (schema 2) holds the approved list, the trade model, the entry threshold chosen on the development folds, and the scan model.
At a moment every approved line that fires gets a score: the net result in bps the model expects after all costs. "No trade" is worth
exactly 0 bps, so the best line is taken only when its score clears the threshold (clears), which is never below 0. The scan model also scores every moment, with
or without a signal; its score is a judgement in the receipt and never a trade.
"""
import json
import math

import numpy as np

from engine.decisions import approved as approvals, evidence
from engine.learning.manifest import digest
from engine.market import hmm

SCHEMA = 2
ACTION = ("action_line", "action_side", "expected_cost_bps")   # beside the features of the manifest
SIDE = "action_side"
NO_TRADE = "no trade"
MISSING = 2   # the feature table's state of a feed that has no number now
DEMO_WAITS = "an adaptive model: Demo can not follow its refused signals yet"
COSTS = "expected costs"   # the fixed threshold of CRITERIA C: the expected net result is at least the trade's expected costs


def clears(threshold, scores, costs):
    """Which scores are high enough. threshold: a number of bps to be above, COSTS, or None: the model abstains."""
    scores = np.asarray(scores, dtype=float)
    if threshold is None:
        return np.zeros(len(scores), dtype=bool)
    return (scores > 0) & (scores >= np.asarray(costs, dtype=float)) if threshold == COSTS else scores > threshold


def seal(body):
    body = json.loads(json.dumps({**body, "schema": SCHEMA, "lineage": "lightgbm"}, allow_nan=False))
    return {**body, "model_version": digest(body)}


def is_engine(policy):
    return policy.get("schema") == SCHEMA


def load(policy):
    """Raises when the policy, its list or its models are not what the lock says."""
    import lightgbm as lgb

    body = {name: value for name, value in policy.items() if name != "model_version"}
    threshold = policy.get("threshold_bps")
    if (policy.get("schema") != SCHEMA or policy.get("lineage") != "lightgbm" or digest(body) != policy.get("model_version")
            or threshold not in (None, COSTS) and not (type(threshold) in (int, float) and math.isfinite(threshold) and threshold >= 0)):
        raise ValueError("the engine policy does not match its version")
    approvals.checked(policy["approved"])
    trade = lgb.Booster(model_str=policy["model_text"]) if policy["model_text"] else None
    scan = lgb.Booster(model_str=policy["scan_text"]) if policy["scan_text"] else None
    if (trade is not None and trade.feature_name() != [*policy["features"], *ACTION]
            or scan is not None and scan.feature_name() != [*scan_features(policy), SIDE]):
        raise ValueError("the engine models have other inputs than the policy names")
    return {"policy": policy, "trade": trade, "scan": scan}


def as_demo(x, names, lone):
    """The rows as Demo would have them: a feed without a live source is always "missing" (state 2) and its numbers are empty. Learning sees
    them as they were; wherever a decision is judged, the model sees this. lone: {feed: its features}."""
    x = x.copy()
    for feed, mine in lone.items():
        x[:, [names.index(name) for name in mine]] = np.nan
        x[:, names.index(f"{feed}__state")] = MISSING
    return x


def scan_features(policy):
    return policy["features"] if "hmm_months" not in policy else policy["features"][:-len(hmm.NAMES)]


def live_rows(market, coins, names, *, hmm_months=None):
    """{symbol: its features in the model's order} of the live feature table of one hour. Raises when the columns are not the model's."""
    shared = [name for name in market.column_names if name != "decision_ms"]
    own = [name for name in coins.column_names if name not in ("symbol", "decision_ms")]
    extra = hmm.NAMES if hmm_months is not None else ()
    if [*shared, *own, *extra] != list(names) or len(market) != 1:
        raise ValueError("the live features are not the model's")
    first = [market[name][0].as_py() for name in shared]
    values = [coins[name].to_pylist() for name in own]
    regime = hmm.live(market["decision_ms"][0].as_py(), hmm_months) if extra else ()
    return {symbol: np.array([*first, *(column[row] for column in values), *regime], dtype=np.float32) for row, symbol in enumerate(coins["symbol"].to_pylist())}


def scores(runtime, x, lines, sides, costs, *, threads=1):
    """The trade model on many actions at once: x is one row of features per action."""
    if runtime["trade"] is None:
        return np.full(len(x), np.nan)
    return runtime["trade"].predict(np.column_stack([x, lines, sides, costs]), num_threads=threads)


def scan_scores(runtime, x, *, threads=1):
    """(long, short): what the scan model expects of entering at each moment, signal or not."""
    if runtime["scan"] is None:
        return np.full((2, len(x)), np.nan)
    if "hmm_months" in runtime.get("policy", {}):
        x = x[:, :len(scan_features(runtime["policy"]))]
    return np.array([runtime["scan"].predict(np.column_stack([x, np.full(len(x), side)]), num_threads=threads) for side in (1, -1)])


def decide(runtime, moment, state=None):
    """moment: symbol, decision_ms, market, busy30, features (in the policy's order, None when there are none) and fires, one dict per line
    that fires now with strategy, settings_id, exit, side (1 or -1) and expected_cost_bps. state: what the followed signals say (engine/decisions/evidence.py); a model that
    adapts is refused by name without it. Returns the receipt; passing: every action that may trade on its own, for engine/decisions/portfolio.py."""
    policy = runtime["policy"]
    symbol, ms, market, features = (moment[name] for name in ("symbol", "decision_ms", "market", "features"))
    if type(ms) is not int or ms <= policy["cutoff_ms"]:
        raise ValueError("the engine model can only decide after its cutoff")
    receipt = {"decision_id": digest([policy["model_version"], symbol, ms]), "model_version": policy["model_version"],
               "symbol": symbol, "decision_ms": ms, "market": market, "scan": None, "scores": [], "refused": [], "passing": [],
               "selected": None, "skip_reason": None}
    if policy.get("adaptive") and state is None:
        return {**receipt, "skip_reason": DEMO_WAITS}
    if features is None:
        return {**receipt, "skip_reason": "missing data"}
    x = np.asarray(features, dtype=np.float32).reshape(1, -1)
    if x.shape[1] != len(policy["features"]):
        raise ValueError("the moment has other inputs than the model")
    long, short = (None if math.isnan(value) else float(value) for value in scan_scores(runtime, x)[:, 0])
    receipt["scan"] = {"long_bps": long, "short_bps": short}
    allowed, places = [], []
    for action in moment["fires"]:
        place, why = approvals.line_of(policy["approved"], action, market, moment["busy30"])
        if why is None and (action["side"] not in (1, -1) or action["expected_cost_bps"] is None or not math.isfinite(action["expected_cost_bps"])):
            why = action.get("cost_refusal") or "missing data"
        if why:
            receipt["refused"].append({**{name: action[name] for name in ("strategy", "settings_id", "exit")}, "reason": why})
        else:
            allowed.append(action)
            places.append(place)
    if not allowed:
        return {**receipt, "skip_reason": receipt["refused"][0]["reason"] if receipt["refused"] else "no signal"}
    got = scores(runtime, np.repeat(x, len(allowed), axis=0), places, [a["side"] for a in allowed],
                 [a["expected_cost_bps"] for a in allowed])
    off = [state and evidence.refusal(state, policy["approved"]["lines"][place]) for place in places]   # asked after the score: what the model said of a line that is off is kept, as the exam keeps it
    receipt["refused"] += [{**{name: a[name] for name in ("strategy", "settings_id", "exit")}, "reason": why} for a, why in zip(allowed, off) if why]
    receipt["scores"] = [{"action": NO_TRADE, "score_bps": 0.0}] + [
        {**{name: a[name] for name in ("strategy", "settings_id", "exit", "side", "expected_cost_bps")},
         "level": policy["approved"]["lines"][place]["level"], "score_bps": None if math.isnan(score) else float(score)}
        for a, place, score in zip(allowed, places, got)]
    if policy["threshold_bps"] is None or runtime["trade"] is None:
        return {**receipt, "skip_reason": "the model has no proven threshold"}
    passing = np.flatnonzero(clears(policy["threshold_bps"], got, [a["expected_cost_bps"] for a in allowed])).tolist()   # each on its own, then the best
    if all(off):
        return {**receipt, "skip_reason": off[0]}
    passing = [i for i in passing if not off[i]]
    receipt["passing"] = [receipt["scores"][i + 1] for i in passing]
    if not passing:
        return {**receipt, "skip_reason": NO_TRADE}
    best = max(passing, key=lambda i: (got[i], -places[i]))
    return {**receipt, "selected": receipt["scores"][best + 1]}
