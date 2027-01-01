"""Read-only five-arm Compass evaluation over one pinned decision clock."""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import math

from engine.decisions import round_decision
from engine.learning import compass_report, exit_evidence, manifest
from engine.learning.factorial import worst_drawdown
from engine.learning.paired_exits import label_status, outcome_status, priced


@dataclass(frozen=True)
class FrozenAdapter:
    """Pre-evaluation model artifact and its decision-only inference/replay callable."""

    pin: str
    frozen_ms: int
    run: object
    with_baseline: bool = False


def numeric_exit_id(fit):
    """Stable identity for the cohort and its fitted numeric knob."""
    identity = [fit.strategy, fit.regime, fit.knob, getattr(fit.rules, fit.knob)]
    if fit.ordinary_factor is not None:
        identity.append(fit.ordinary_factor)
    return "numeric:" + manifest.digest(identity)


def evaluate(root, table, source, recipe, *, original, tuned, optimized_exits, frozen_ms,
             cutoff_ms, cap, risk_pin, entry=None, position=None, numeric_fits=(), exit_sample=None,
             protected=(), check=lambda: None):
    """Evaluate the five incremental policies without fitting or publishing.

    Original and tuned use round_actions' selected-recipe input format. The exit
    map contains the frozen C selections, with omitted strategies retaining their
    original exits. Entry receives a projected decision opportunity and the tuple
    of eligible C choices, returning a scored choice or None. Position receives
    the same projected opportunity and D choice and returns a replay label or
    None for unwitnessed execution. Its callable must replay a frozen model on
    closed prefixes with the pinned risk and cost rules. A position adapter
    declaring with_baseline receives the D label for execution parity only.
    Adapter provenance and prefix isolation inside
    the callable are the caller's responsibility. The numeric evidence adapter
    receives the decision opportunity and original exit choice and must return
    a Sample backed by observed ordered marks and the shared risk/cost inputs.
    Use numeric_exit_id(fit) to resolve a numeric choice in the position adapter.
    """
    from engine.decisions.strategy_selector import round_actions, round_replay_inputs

    from engine.learning import compass_exit_opt

    start, stop = source.windows["evaluation"]
    cost = source.cost_model_id
    if (type(frozen_ms) is not int or type(cutoff_ms) is not int
            or not 0 <= frozen_ms < start < stop <= cutoff_ms
            or type(cap) is not int or cap <= 0 or not risk_pin or not cost
            or not recipe.get("entry_contract") or original.keys() != tuned.keys()
            or optimized_exits.keys() - original.keys()):
        raise ValueError("invalid frozen Compass comparison scope")
    for adapter in (entry, position):
        if adapter is not None and (not adapter.pin or type(adapter.frozen_ms) is not int
                                    or not 0 <= adapter.frozen_ms < start or not callable(adapter.run)):
            raise ValueError("comparison model was not frozen before evaluation")

    numeric = {}
    for fit in numeric_fits:
        key = fit.strategy, fit.regime
        if (key in numeric or fit.strategy not in original or fit.strategy in optimized_exits
                or fit.reason != "validated" or fit.rules is None or fit.knob not in compass_exit_opt.KNOBS
                or not 0 < fit.holdout_start_ms < fit.holdout_end_ms <= frozen_ms):
            raise ValueError("invalid frozen numeric exit fit")
        value = getattr(fit.rules, fit.knob)
        if value is None:
            raise ValueError("numeric exit fit has no fitted distance")
        numeric[key] = (fit, numeric_exit_id(fit))
    if numeric and not callable(exit_sample):
        raise ValueError("numeric exits require an ordered-mark evidence adapter")

    base = round_actions(original)
    tuned = {name: {**choice, "exit": original[name]["exit"]} for name, choice in tuned.items()}
    revised = round_actions(tuned, {name: [exit_id] for name, exit_id in optimized_exits.items()})
    roster = {}
    for spec in (*base, *revised):
        key = spec["strategy"], spec["settings_id"]
        old = roster.get(key, spec)
        roster[key] = {**spec, "allowed_exits": sorted(set(old["allowed_exits"]) | set(spec["allowed_exits"]))}
    pin = source.pins["evaluation"]
    expected_path_scope = {"source_pin": pin, "cost_model_id": cost, "risk_pin": risk_pin,
                           "window": [start, stop], "cutoff_ms": cutoff_ms, "cap": cap,
                           "protected": protected}
    path_pins = set()
    for callback in (exit_sample, position.run if position else None):
        binding = getattr(callback, "comparison_path", None)
        if binding:
            path_pin, path_scope = binding
            if path_scope != manifest.digest(expected_path_scope):
                raise ValueError("execution path scope does not match evaluation")
            path_pins.add(path_pin)
    if len(path_pins) > 1:
        raise ValueError("comparison adapters use different execution paths")
    universe_pin = manifest.digest(source.frozen["universes"]["evaluation"])
    replay = round_replay_inputs(root, table, source, "evaluation", list(roster.values()), recipe=recipe, check=check)
    if (source.pins["evaluation"] != pin or tuple(source.windows["evaluation"]) != (start, stop)
            or source.cost_model_id != cost or manifest.digest(source.frozen["universes"]["evaluation"]) != universe_pin):
        raise ValueError("the frozen Compass comparison source changed")

    clock = replay["clock"]
    opportunities = {}
    for opp in replay["opportunities"]:
        ms = opp["decision_ms"]
        identity = opp["opportunity_id"]
        if not start <= ms < stop or identity != f"{opp['coin']}:{ms}" or identity in opportunities:
            raise ValueError("invalid held-out opportunity identity")
        opportunities[identity] = opp
    labels = compass_report.index(replay["rows"])
    for key, row in labels.items():
        if (row["opportunity"] != opportunities.get(key[0]) or row.get("cost_model_id") != cost
                or row.get("source") != "replay" or (row.get("net_bps") is not None and not priced(row))):
            raise ValueError("comparison label has incompatible replay evidence")

    a = list(compass_report.reference_choices(opportunities.values(), base))
    b = list(compass_report.reference_choices(opportunities.values(), revised))
    c = []
    optimized_labels = dict(labels)
    numeric_missing = {}
    position_missing = {}
    for decision in b:
        choices = []
        identity = decision["opportunity_id"]
        opp = opportunities[identity]
        for choice in decision["scores"]:
            exit_id = optimized_exits.get(choice["strategy"], choice["exit_variant"])
            fitted = numeric.get((choice["strategy"], decision["regime"]))
            if fitted:
                check()
                fit, exit_id = fitted
                control = labels.get(compass_report.action(identity, choice))
                row = numeric_label(opp, choice, control, fit, exit_id, exit_sample,
                                    cutoff_ms=cutoff_ms, protected=protected)
                if row is not None:
                    optimized_labels[compass_report.action(identity, row)] = row
                else:
                    key = compass_report.action(identity, choice)
                    reasons = getattr(exit_sample, "missing", {})
                    numeric_missing[(*key[:3], exit_id)] = reasons.get(
                        ("C/D", key), "missing eligible historical control or ordered path parity")
            choices.append({**choice, "exit_variant": exit_id})
        selected = choices[decision["scores"].index(decision["selected"])] if decision["selected"] else None
        c.append({**decision, "scores": choices, "selected": selected})

    d, e_labels = None, {}
    if entry is not None:
        d = []
        revised_roster = round_decision.actions_by_id(revised)
        for decision in c:
            check()
            identity = decision["opportunity_id"]
            opp = opportunities[identity]
            market, _ = round_decision.market_context(opp)
            current = {**{field: opp[field] for field in ("opportunity_id", "coin", "decision_ms")},
                       "market": market, "signals": list(round_decision.signal_context(opp, revised_roster).values())}
            choices = decision["scores"]
            pick = entry.run(deepcopy(current), deepcopy(tuple(choices))) if choices else None
            if pick is not None and (round_decision.number(pick.get("score_bps")) is None or
                                     not any(compass_report.action(identity, pick) ==
                                             compass_report.action(identity, choice) for choice in choices)):
                raise ValueError("entry model selected an action outside the optimized roster")
            d.append({**decision, "selected": pick, "skip_reason": None if pick else
                      ("entry model skipped" if choices else decision["skip_reason"])})
            if position is not None and pick is not None:
                key = compass_report.action(identity, pick)
                baseline = optimized_labels.get(key, {})
                args = (deepcopy(current), deepcopy(pick))
                if position.with_baseline:
                    if outcome_status(baseline, opp["decision_ms"], cutoff_ms, protected) != "eligible":
                        position_missing[key] = "missing eligible historical baseline"
                        continue
                    if key[3] == exit_evidence.ALTERNATE:
                        cohort = next((signal.get("exit_cohort") for signal in opp["signals"]
                                       if (signal["strategy"], signal["settings_id"]) == key[1:3]), None)
                        if not cohort or baseline.get("fill_exit_cohort") != cohort:
                            position_missing[key] = "missing matching alternate exit cohort"
                            continue
                    args += (deepcopy(baseline),)
                row = position.run(*args)
                if row is None:
                    position_missing[key] = getattr(position.run, "missing", {}).get(
                        ("E", key), "missing witnessed position execution")
                    continue
                if (row.get("source") != "replay" or row.get("cost_model_id") != cost
                        or row.get("risk_pin") != risk_pin or compass_report.action(identity, row) != key
                        or (row.get("net_bps") is not None and not priced(row))):
                    raise ValueError("position replay changed the action, risk or cost contract")
                if baseline.get("entry_id") and baseline["entry_id"] != row.get("entry_id"):
                    raise ValueError("position replay changed the witnessed entry")
                if position.with_baseline and key[3] == exit_evidence.ALTERNATE:
                    row = {**row, "fill_exit_cohort": baseline["fill_exit_cohort"]}
                e_labels[key] = {**row, "opportunity": opp}

    results, executions = {}, {}
    for name, decisions, rows in zip("ABCDE", (a, b, c, d, d if position else None),
                                     (labels, labels, optimized_labels, optimized_labels, e_labels)):
        if decisions is None:
            results[name] = {"status": "unavailable", "reason": "missing frozen model adapter"}
            continue
        result, executions[name] = report(decisions, rows, opportunities, cutoff_ms=cutoff_ms,
                                          cap=cap, protected=protected, clock=clock)
        reasons = numeric_missing if name in "CD" else position_missing if name == "E" else {}
        result["missing_reasons"] = dict(Counter(
            reasons.get(key, "missing eligible settlement")
            for key, _, settlement, _ in executions[name].values() if settlement is None))
        results[name] = result

    return {"scope": {"window": [start, stop], "cutoff_ms": cutoff_ms, "source_pin": pin,
                      "universe_pin": universe_pin, "cost_model_id": cost, "risk_pin": risk_pin,
                      "cap": cap, "frozen_ms": frozen_ms, "entry_pin": entry.pin if entry else None,
                      "position_pin": position.pin if position else None,
                      "execution_path_pin": next(iter(path_pins), None),
                      "recipe_pin": manifest.digest(recipe),
                      "action_pin": manifest.digest([base, revised, optimized_exits,
                                                     sorted(exit_id for _, exit_id in numeric.values())])},
            "clock": clock, "variants": results,
            "comparisons": {f"{right}-{left}": compare(executions.get(left), executions.get(right),
                                                        results[left], results[right])
                            for left, right in zip("ABCD", "BCDE")}}


def numeric_label(opp, choice, control, fit, exit_id, load_sample, *, cutoff_ms, protected):
    """Price a numeric arm only when the ordered path reproduces the pinned control."""
    from engine.learning import compass_exit_opt

    ms = opp["decision_ms"]
    if outcome_status(control, ms, cutoff_ms, protected) != "eligible" or not control.get("entry_id"):
        return None
    sample = load_sample(deepcopy(opp), deepcopy(choice))
    if sample is None:
        return None
    entry = sample.entry
    detail = control.get("exit_evidence") or {}
    protection = detail.get("protection") or {}
    if (entry.native_costs is not None or entry.entry_id != control["entry_id"] or entry.entry_ms != ms or entry.strategy != choice["strategy"]
            or entry.side != compass_report.signal_side(opp, choice) or entry.regime != fit.regime
            or (detail.get("entry") and detail["entry"][1] != entry.price)
            or ("stop" in protection and protection["stop"] != entry.stop_price)
            or not sample.marks
            or label_status(ms, sample.marks[-1].ms, sample.available_ms, cutoff_ms, protected) != "eligible"):
        return None
    try:
        witness = compass_exit_opt._control_fill(sample)
        if (witness.ms != control["closed_ms"]
                or not math.isclose(witness.net_bps, control["net_bps"], rel_tol=0, abs_tol=0.01)):
            return None
        rules = compass_exit_opt.demo_exit_rules(entry, fit, mode="demo")
        fill = compass_exit_opt.replay_exit(sample, rules)
    except ValueError:
        return None
    gross = entry.side * (fill.price / entry.price - 1) * 10_000
    mfe = max((entry.side * (mark.price / entry.price - 1) * 10_000
               for mark in sample.marks if mark.ms < fill.ms), default=0.0)
    mfe = max(0.0, mfe, gross)
    return {**control, "exit_variant": exit_id, "closed_ms": fill.ms, "label_end_ms": fill.ms,
            "available_ms": sample.available_ms, "net_bps": fill.net_bps, "gross_bps": gross, "mfe_bps": mfe,
            "net_cost_basis": "published simulated net", "exit_evidence": None, "costs_bps": None}


def report(decisions, labels, opportunities, *, cutoff_ms, cap, protected, clock):
    """Apply the shared cap and summarize witnessed settlements and unknowns."""
    # Do not let an unverified alternate close release capacity.
    rows = []
    for key, row in labels.items():
        if key[3] == exit_evidence.ALTERNATE:
            signals = opportunities[key[0]]["signals"]
            cohort = next((signal.get("exit_cohort") for signal in signals
                           if (signal["strategy"], signal["settings_id"]) == key[1:3]), None)
            if not cohort or row.get("fill_exit_cohort") != cohort:
                continue
        rows.append(row)
    frozen = compass_report.freeze(decisions, rows, decisions, opportunities, cutoff_ms=cutoff_ms,
                                    cap=cap, protected=protected, clock=clock)
    settled = {tuple(row["action"]): row for row in frozen["settled"]}
    groups = defaultdict(Counter)
    trades = defaultdict(list)
    executions = {}
    for record in frozen["cohort"]:
        regime = record["regime"]
        arm = record["model"]
        groups[regime]["opportunities"] += 1
        groups[regime]["admitted" if arm else record["reason"]] += 1
        if arm:
            key = tuple(arm["action"])
            outcome = settled.get(key)
            label = labels.get(key, {})
            executions[key[0]] = (key, arm["side"], outcome, label.get("entry_id"))
            if outcome:
                mfe = round_decision.number(label.get("mfe_bps"))
                gross = round_decision.number(label.get("gross_bps"))
                giveback = max(0.0, mfe - gross) if mfe is not None and gross is not None else None
                trades[regime].append((outcome["closed_ms"], key, outcome["net_bps"], giveback))
            else:
                groups[regime]["pending"] += 1
    for regime, skips in clock["compact"].items():
        if any(reason not in ("missing data", "no signal") or type(n) is not int or n < 0
               for reason, n in skips.items()):
            raise ValueError("invalid compact comparison clock")
        groups[regime].update(skips)
        groups[regime]["opportunities"] += sum(skips.values())
    if (clock["materialized"] != len(opportunities) or clock["expected"] <= 0
            or sum(counts["opportunities"] for counts in groups.values()) != clock["expected"]):
        raise ValueError("incomplete comparison clock")

    def totals(rows):
        net = [net for _, _, net, _ in sorted(rows)]
        losses = -math.fsum(value for value in net if value < 0)
        giveback = [value for _, _, _, value in rows if value is not None]
        return {"trades": len(net), "settled_net_bps": math.fsum(net) if net else None,
                "giveback_trades": len(giveback),
                "mean_giveback_bps": math.fsum(giveback) / len(giveback) if giveback else None,
                "realized_drawdown_bps": worst_drawdown(net) if net else None,
                "profit_factor": math.fsum(value for value in net if value > 0) / losses if losses else None}

    counts = sum(groups.values(), Counter())
    return ({"status": "inconclusive", **counts,
             **totals([trade for rows in trades.values() for trade in rows]),
             "by_regime": {name: {**group, **totals(trades[name])} for name, group in groups.items()},
             "missing_by_strategy": clock["missing_by_strategy"]}, executions)


def compare(left, right, baseline, candidate):
    """Count unmatched coverage and describe same-entry exit timing evidence."""
    if left is None or right is None:
        return {"status": "unavailable", "reason": "comparison arm unavailable"}
    timing = Counter()
    paired_deltas = []
    for identity in left.keys() & right.keys():
        lhs, side, a, fill = left[identity]
        rhs, other_side, b, other_fill = right[identity]
        if (lhs[1:3] != rhs[1:3] or side is None or side != other_side
                or not fill or fill != other_fill or not a or not b):
            continue
        timing["settled_same_action_entry"] += 1
        paired_deltas.append(b["net_bps"] - a["net_bps"])
        if b["closed_ms"] > a["closed_ms"] and b["net_bps"] < a["net_bps"]:
            timing["candidate_later_and_worse"] += 1
        if b["closed_ms"] < a["closed_ms"] and b["net_bps"] < a["net_bps"]:
            timing["candidate_earlier_and_worse"] += 1
    complete = all(not (arm.get("pending") or arm.get("missing data") or
                        any(arm["missing_by_strategy"].values())) for arm in (baseline, candidate))
    return {"status": "inconclusive", "baseline_only": len(left.keys() - right.keys()),
            "candidate_only": len(right.keys() - left.keys()), "both": len(left.keys() & right.keys()),
            "net_delta_bps": ((candidate["settled_net_bps"] or 0) - (baseline["settled_net_bps"] or 0))
            if complete and (left or right) else None,
            "settled_same_entry_net_delta_bps": math.fsum(paired_deltas) if paired_deltas else None,
            "exit_timing": dict(timing) if timing else None}
