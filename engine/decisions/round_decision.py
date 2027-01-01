
"""Shared decision-time contract for the single LightGBM replay and Demo policy."""
from collections import Counter
import math
from numbers import Real

from engine.decisions import assist
from engine.learning.adaptive_exit import situation
from engine.learning.manifest import digest

# Codes pin a strategy, its exact settings and an allowed exit. Signal inputs keep their existing meaning.
SIGNAL_INPUTS = tuple(name for name in assist.ONE_MODEL_INPUTS
                      if name not in {*assist.NOT_LIVE, *assist.RETIRED_INPUTS, "strategy"})
FEATURES = (*SIGNAL_INPUTS, "market_btc_30d_pct", "btc_wild", "expected_cost_bps", "round_action")


def number(value):
    if type(value) is float:   # nearly every call, without the slow Real check
        return value if math.isfinite(value) else None
    return float(value) if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value) else None


def known(row, decision_ms):
    return type(row.get("available_ms")) is int and 0 <= row["available_ms"] <= decision_ms


def market_context(opportunity):
    market = opportunity.get("market") or {}
    fields = ("btc_30d_pct", "btc_wild")
    values = {name: number(market.get(name)) if known(market, opportunity["decision_ms"]) else None
              for name in fields}
    if values["btc_wild"] is not None and values["btc_wild"] < 0:
        values["btc_wild"] = None
    regime = situation(*(math.nan if value is None else value for value in values.values()))
    return {**values, "available_ms": market.get("available_ms")}, regime


def actions_by_id(actions):
    by_id = {}
    for spec in actions:
        identity = spec["strategy"], spec["settings_id"]
        exits = spec["allowed_exits"]
        if (identity in by_id or not all(isinstance(value, str) and value for value in identity)
                or not isinstance(spec["parameters"], dict)
                or not isinstance(exits, (list, tuple)) or not exits
                or any(not isinstance(exit_id, str) or not exit_id for exit_id in exits)
                or len(set(exits)) != len(exits) or spec["control_exit"] not in exits):
            raise ValueError("invalid round action roster")
        by_id[identity] = spec
    if not by_id:
        raise ValueError("the round must pin at least one strategy and exit")
    return by_id


def check_winners(winners, roster):
    """A list that names an unknown strategy, market, exit or filter would trade something nobody chose: refuse the model."""
    from engine.learning.lessons import MARKETS
    from engine.learning.strategy_registry import DEFAULTS, OI_FALL, OI_FALLS

    listed = winners["list"]
    if (not isinstance(listed, list) or len({(row["strategy"], row["settings_id"], row["regime"]) for row in listed}) != len(listed)
            or any(row["regime"] not in MARKETS or (number(row["last"]["mean"]) or 0) <= 0 for row in listed)
            or any((spec := roster.get((row["strategy"], row["settings_id"]))) is None or row["exit"] not in spec["allowed_exits"]
                   or row["parameters"].keys() - ({OI_FALL} if row["strategy"] in OI_FALLS else set()) != dict(DEFAULTS).keys()
                   or any(number(v) is None or v < 0 for k, v in row["parameters"].items() if k != "max_range_bps" or v is not None)
                   for row in listed)):
        raise ValueError("the round's winners list does not match its strategies, markets, exits and filters")


def can_trade(policy):
    """A model with an empty winners list never opens a trade."""
    return "winners" not in policy or bool(policy["winners"]["list"])


def own_exits(policy):
    """{new strategy: the settings this model can trade}: what Demo and Live work out every hour. The winners list names them; without one the start values."""
    from engine.strategies import new_rules

    rows = ([(row["strategy"], row["exit"]) for row in policy["winners"]["list"]] if "winners" in policy else
            [(spec["strategy"], spec["control_exit"]) for spec in policy["actions"]])
    out = {}
    for strategy, exit_id in rows:
        if strategy in new_rules.TRADED:
            out.setdefault(strategy, set()).add(exit_id)
    return {strategy: sorted(some) for strategy, some in sorted(out.items())}


def signal_context(opportunity, roster):
    """Project only fields the inference contract can see, with the original signal timing."""
    signals = opportunity.get("signals")
    if signals is None:
        return None
    recorded = {}
    for signal in signals:
        identity = signal["strategy"], signal["settings_id"]
        if identity not in roster:
            continue
        if identity in recorded:
            raise ValueError("duplicate signal for a frozen strategy and its settings")
        available = known(signal, opportunity["decision_ms"])
        inputs, costs = signal.get("inputs") or {}, signal.get("cost_bps") or {}
        range_bps, dollar_volume = (number(signal.get(name)) if available else None
                                    for name in ("range_bps", "dollar_volume"))
        recorded[identity] = {
            "strategy": identity[0], "settings_id": identity[1], "available_ms": signal.get("available_ms"),
            "eligible": signal.get("eligible") if available else None,
            "range_bps": range_bps, "dollar_volume": dollar_volume,
            "inputs": {name: number(inputs.get(name)) if available else None for name in SIGNAL_INPUTS},
            "cost_bps": {name: number(costs.get(name)) if available else None
                         for name in roster[identity]["allowed_exits"]},
        }
        if "fired" in signal:   # the settings that gave this signal; the others have no trade here
            recorded[identity]["fired"] = signal["fired"]
        if available and signal.get("exit_cohort"):
            recorded[identity]["exit_cohort"] = signal["exit_cohort"]
    return recorded


def accepts_settings(spec, signal):
    from engine.learning.strategy_registry import DEFAULTS, OI_FALL, accepts

    params = dict(DEFAULTS) | spec["parameters"]
    values, fall = (signal["range_bps"], signal["dollar_volume"]), signal["inputs"]["oi_1h_pct"]
    if any(v is None for v in values) and params != dict(DEFAULTS) or fall is None and OI_FALL in params:
        return None
    return accepts(params, *(math.nan if v is None else v for v in values), fall)


def action_vector(signal, market, exit_variant, code):
    cost = signal["cost_bps"][exit_variant]
    values = signal["inputs"]
    # Optional auxiliary inputs remain missing-aware for LightGBM.
    if (signal["eligible"] is not True or values.get("side") not in (-1, 1)
            or values.get("raw_score") is None or cost is None or cost < 0
            or market["btc_30d_pct"] is None or market["btc_wild"] is None):
        return None
    return [math.nan if values[name] is None else values[name] for name in SIGNAL_INPUTS] + [
        market["btc_30d_pct"], market["btc_wild"], cost, code,
    ]


def decide(runtime, opportunity):
    """Score only decision-time inputs. A receipt accounts for one opportunity, including zero signals."""
    from engine.learning.exit_choice import round_exits, round_findings
    from engine.learning.strategy_registry import DEFAULTS
    import numpy as np

    snapshot, roster, codes, predict = runtime
    ms, identity = opportunity["decision_ms"], opportunity["opportunity_id"]
    if type(ms) is not int or ms <= snapshot["cutoff_ms"] or not isinstance(identity, str) or not identity:
        raise ValueError("the frozen round can score only identified opportunities after its cutoff")
    market, regime = market_context(opportunity)
    signals = signal_context(opportunity, roster)
    receipt = {"decision_id": digest([snapshot["model_version"], identity, ms]),
               "model_version": snapshot["model_version"], "opportunity_id": identity,
               "decision_ms": ms, "regime": regime, "market": market,
               "signals": list(signals.values()) if signals is not None else None,
               "scores": [], "vetoes": [], "selected": None, "skip_reason": None}
    if signals is None or regime == "situation unknown":
        return {**receipt, "skip_reason": "missing data"}
    if not signals:
        return {**receipt, "skip_reason": "no signal"}

    # Only what is on the winners list may trade, in the market of its line, with that line's filter and exit. A model from before the
    # list has none: all may.
    listed = ({(row["strategy"], row["settings_id"]): row for row in snapshot["winners"]["list"] if row["regime"] == regime}
              if "winners" in snapshot else None)
    candidates, vectors = [], []
    missing, filtered, unlisted = False, False, False
    for action, signal in signals.items():
        spec = roster[action]
        if signal["eligible"] is False:
            continue
        winner = listed and listed.get(action)
        if listed is not None:
            if not winner:
                unlisted = True
                continue
            spec = {**spec, "parameters": winner["parameters"]}
        tuned = accepts_settings(spec, signal)
        if tuned is not True:
            missing |= tuned is None
            filtered |= tuned is False
            continue
        applied = [result["result_id"] for result in round_findings(spec, regime, snapshot["exit_findings"],
                                                                   snapshot["cutoff_ms"]) if result["kind"] == "skip"]
        # A lesson was measured on the strategy's own setting: it says nothing about a listed line with another filter or exit.
        if applied and (not winner or (winner["exit"], winner["parameters"]) == (spec["control_exit"], dict(DEFAULTS) | roster[action]["parameters"])):
            control = spec["control_exit"]
            if action_vector(signal, market, control, codes[(*action, control)]) is None:
                missing = True
            else:
                receipt["vetoes"].append({"strategy": action[0], "settings_id": action[1], "findings": sorted(applied)})
            continue
        for exit_variant in (winner["exit"],) if winner else round_exits(spec, regime, snapshot["exit_findings"], snapshot["cutoff_ms"],
                                                                         signal.get("exit_cohort")):
            if exit_variant not in signal.get("fired", (exit_variant,)):
                filtered = True
                continue
            vec = action_vector(signal, market, exit_variant, codes[(*action, exit_variant)])
            if vec is None:
                missing = True
                continue
            candidates.append({"strategy": action[0], "settings_id": action[1], "parameters": spec["parameters"],
                               "exit_variant": exit_variant, "cost_bps": signal["cost_bps"][exit_variant]})
            vectors.append(vec)
    if candidates:
        # every: too little to learn from, so each signal on the list counts the same.
        scores = [0.0] * len(candidates) if listed is not None and snapshot["winners"]["every"] else predict(
            np.asarray(vectors, dtype=np.float32), num_threads=1)
        if len(scores) != len(candidates):
            raise ValueError("the round model returned the wrong number of scores")
        for candidate, score in zip(candidates, scores):
            # With a list the model says how much better or worse this moment is than its line; what the line itself made after costs in the
            # last two years is added here.
            candidate["score_bps"] = number(score if listed is None else score + listed[candidate["strategy"], candidate["settings_id"]]["last"]["mean"])
        receipt["scores"] = candidates
        valid = [item for item in candidates if item["score_bps"] is not None]
        if valid:
            best = min(valid, key=lambda x: (-x["score_bps"], x["strategy"], x["settings_id"],
                                             x["exit_variant"] != roster[x["strategy"], x["settings_id"]]["control_exit"],
                                             x["exit_variant"]))
            if best["score_bps"] > snapshot["margin_bps"]:
                receipt["selected"] = best
                return receipt
        missing |= len(valid) < len(candidates)
    receipt["skip_reason"] = ("missing data" if missing else "edge below margin" if candidates else
                              "validated skip" if receipt["vetoes"] else "settings filter" if filtered else
                              "not on the winners list" if unlisted else "risk gate")
    return receipt


def summarize(decisions, outcomes):
    """Reconcile the receipt roster and settled net outcomes in close-time order, per market."""
    from engine.learning.factorial import worst_drawdown

    by_market, seen = {}, set()
    for decision in decisions:
        did = decision["decision_id"]
        if did in seen:
            raise ValueError("duplicate decision receipt")
        seen.add(did)
        counts, results = by_market.setdefault(decision["regime"], (Counter(), []))
        choice = decision["selected"]
        counts["seen"] += 1
        counts["scored"] += int(any(item["score_bps"] is not None for item in decision["scores"]))
        counts["selected" if choice else decision["skip_reason"]] += 1
        if choice:
            row = outcomes.get(did)
            if (row is not None and type(row.get("closed_ms")) is int and row["closed_ms"] > decision["decision_ms"]
                    and number(row.get("net_bps")) is not None):
                results.append((row["closed_ms"], did, row["net_bps"]))
            else:
                counts["pending"] += 1
    report = {}
    for market, (counts, results) in by_market.items():
        net = [net for _, _, net in sorted(results)]
        report[market] = {**counts, "trades": len(net), "net_bps": math.fsum(net),
                          "realized_drawdown_bps": worst_drawdown(net),
                          "skipped": counts["seen"] - counts["selected"]}
    return report


def diagnose_historical_skips(accounting):
    """Preserve the distinctions supported by the legacy aggregate receipts."""
    reasons = accounting["total"]["skipped_by_reason"]
    windows = accounting["windows"]
    return {
        "unavailable_or_immature": reasons["missing data"],
        "deliberate_below_margin": reasons["edge below margin"],
        "trading_limit": reasons["trading limit"],
        "undetermined": reasons["unexplained"],
        "undetermined_in_unscored_windows": sum(w["skipped_by_reason"]["unexplained"] for w in windows if not w["scored"]),
    }
