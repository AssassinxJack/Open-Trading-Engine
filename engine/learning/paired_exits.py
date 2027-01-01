
"""Measure one frozen change using the original opportunities and matured, comparable net outcomes."""
from collections import Counter
import math

from engine.decisions.round_decision import number
from engine.learning import bootstrap, evidence
from engine.learning import exit_evidence
from engine.learning.manifest import digest

COSTS = ("fees", "spread", "slippage", "funding")
LABEL_TIMING_VERSION = 1


def label_status(decision_ms, label_end_ms, available_ms, cutoff_ms, holdout_windows=()):
    """Check the entire time span needed to settle a label against exclusive cutoffs."""
    if available_ms is None:
        return "pending"
    if (type(label_end_ms) is not int or type(available_ms) is not int
            or not decision_ms <= label_end_ms <= available_ms):
        return "invalid timing"
    if any(decision_ms < hi and lo <= available_ms for lo, hi in holdout_windows):
        return "holdout"
    return "pending" if available_ms >= cutoff_ms else "eligible"


def outcome_status(row, decision_ms, cutoff_ms, holdout_windows=(), *, at_close=False):
    """Evaluate settlement timing, or only exit timing for capacity accounting."""
    if row is None:
        return "pending"
    source = row.get("source")
    if source not in ("replay", "demo", "synthetic"):
        return "invalid source"
    closed, label = row.get("closed_ms"), row.get("label_end_ms")
    if closed is None or label is None:
        return "pending"
    # The replay records the exit candle's timestamp even when it closes in the entry minute.
    minute_exit = (row.get("exit_evidence") or {}).get("schema") == exit_evidence.SCHEMA and source == "replay"
    if (type(closed) is not int or type(label) is not int
            or not decision_ms <= closed <= label or closed == decision_ms and not minute_exit):
        return "invalid timing"
    status = label_status(decision_ms, label, label if at_close else row.get("available_ms"),
                          cutoff_ms, holdout_windows)
    if status != "eligible":
        return status
    if source == "demo" and label + evidence.EMBARGO_MS >= cutoff_ms:
        return "pending"
    if number(row.get("net_bps")) is None:
        return "missing net"
    return "eligible"


def linked(row, decision, action, exit_variant):
    return (row.get("decision_id") == decision["decision_id"] and row.get("model_version") == decision["model_version"]
            and (row.get("strategy"), row.get("settings_id"), row.get("exit_variant")) == (*action, exit_variant))


def priced(row):
    """Require the same post-cost convention on both arms, including signed funding."""
    if row.get("source") == "replay" and row.get("net_cost_basis") == "published simulated net":
        return bool(row.get("cost_model_id")) and number(row.get("net_bps")) is not None
    costs = row.get("costs_bps") or {}
    amounts = [number(costs.get(name)) for name in COSTS]
    gross, net = number(row.get("gross_bps")), number(row.get("net_bps"))
    tolerance = 0.02 if row.get("net_cost_basis") == "versioned simulated net" else 0.0001
    return (gross is not None and net is not None and all(cost is not None for cost in amounts)
            and all(cost >= 0 for cost in amounts[:-1])
            and math.isclose(net, gross - math.fsum(amounts), abs_tol=tolerance, rel_tol=0))


def target_pair_status(control, alternate, recipe_cohort):
    """Prove cohort membership before inspecting outcome maturity or returns."""
    if control is None or alternate is None:
        return "pending"
    a, b = (row.get("exit_evidence") for row in (control, alternate))
    if not a or not b:
        return "missing experiment evidence"
    if a.get("plan_status") == "missing history" or b.get("plan_status") == "missing history":
        return "missing entry history"
    if exit_evidence.cohort(a.get("recipe_id"), b.get("recipe_id")) != recipe_cohort:
        return "different exit recipes"
    if not a.get("entry") or a["entry"] != b.get("entry"):
        return "different fill"
    if exit_evidence.entry_cohort(a, b) != recipe_cohort:
        return "outside target-only cohort"
    if control.get("closed_ms") is None or alternate.get("closed_ms") is None:
        return "pending"
    if not a.get("complete_exit_path") or not b.get("complete_exit_path"):
        return "missing exit history"
    if (not a.get("funding") or not b.get("funding")
            or any(a["funding"].get(k) != b["funding"].get(k) for k in ("source", "method", "flat_rate_bps_8h"))
            or not a["funding"].get("source") or a.get("fixed_cost_bps") != b.get("fixed_cost_bps")):
        return "different funding or fixed costs"
    return "eligible"


def action_matches(item, action):
    return (item["strategy"], item["settings_id"]) == action


def compare(change, pairs, *, cutoff_ms, min_pairs, holdout_windows=(), trial_count=1):
    """Return one linked test receipt. Validate all opportunities in the frozen future cohort."""
    if type(trial_count) is not int or trial_count < 1:
        raise ValueError("the multiplicity correction needs the count of frozen changes tried")
    action = change["strategy"], change["settings_id"]
    start, stop = change["validation_ms"]
    kind = change["kind"]
    if not change["frozen_ms"] <= start < stop or kind not in ("exit", "skip", "missed"):
        raise ValueError("invalid frozen paired test")
    base_exit, alternate = change["control_exit"], change["alternative_exit"]
    target_test = kind == "exit" and change.get("exit_schema") == exit_evidence.SCHEMA
    counts, matched, seen, bindings_seen = Counter(), [], set(), []
    for pair in pairs:
        decision = pair["decision"]
        ms, did = decision["decision_ms"], decision["decision_id"]
        if not start <= ms < stop or ms >= cutoff_ms or decision["regime"] != change["regime"]:
            continue
        selected = decision["selected"]
        if kind == "missed":
            # A counterfactual for a genuine model abstention. No trial for missing data or failed risk limits.
            if (decision["skip_reason"] != "edge below margin"
                    or not any(action_matches(score, action) and score["exit_variant"] == alternate
                               and number(score["score_bps"]) is not None for score in decision["scores"])):
                continue
        elif not selected or not action_matches(selected, action) or selected["exit_variant"] != base_exit:
            continue
        if did in seen:
            raise ValueError("duplicate validation decision")
        seen.add(did)

        arms = [(pair.get("control"), base_exit)] if kind != "missed" else []
        if kind != "skip":
            arms.append((pair.get("alternative"), alternate))
        if target_test:
            status = target_pair_status(arms[0][0], arms[1][0], change["recipe_cohort"])
            if status != "eligible":
                counts[status] += 1
                continue
        status = next((state for arm, _ in arms
                       if (state := outcome_status(arm, ms, cutoff_ms, holdout_windows)) != "eligible"), None)
        if status:
            counts[status] += 1
            continue
        if any(not linked(arm, decision, action, exit_variant) or not priced(arm) for arm, exit_variant in arms):
            counts["unlinked or unpriced"] += 1
            continue
        if len(arms) == 2:
            control, variant = arms[0][0], arms[1][0]
            bindings = ("entry_id", "protection_id", "cost_model_id", "source")
            if not all(control.get(name) and control[name] == variant.get(name) for name in bindings):
                counts["different entry, protection or costs"] += 1
                continue
        control_bps = arms[0][0]["net_bps"] if kind != "missed" else 0.0
        alternate_bps = arms[-1][0]["net_bps"] if kind != "skip" else 0.0
        control_close = arms[0][0]["closed_ms"] if kind != "missed" else ms
        alternative_close = arms[-1][0]["closed_ms"] if kind != "skip" else ms
        matched.append((ms, did, control_bps, alternate_bps, control_close, alternative_close))
        if target_test:
            bindings_seen.append((did, control["entry_id"], control["protection_id"], control["cost_model_id"],
                                  control["exit_evidence"], variant["exit_evidence"]))

    matched.sort()
    ts = [row[0] for row in matched]
    deltas = [row[3] - row[2] for row in matched]
    chance = bootstrap.chance(ts, deltas, drawdown=False, block_days=7)
    same, months = evidence.months_of(ts, deltas)
    from engine.learning.factorial import worst_drawdown
    # Compare realized drawdown with each arm closed in its own chronological order.
    # The paired test uses decision-aligned rows and the same set of entries.
    drawdowns = {}
    for key, index in (("control", 2), ("alternative", 3)):
        drawdowns[key] = worst_drawdown(row[index] for row in sorted(matched, key=lambda row: (row[index + 2], row[1])))
    n, p = chance["n"], chance["p"]
    if stop > cutoff_ms or counts["pending"]:
        verdict, reason = "pending", "validation window or paired outcomes are unfinished"
    elif n < min_pairs or (chance["blocks"] or 0) < evidence.WEEKS:
        verdict, reason = "insufficient", "too few eligible pairs or weekly blocks"
    elif chance["high"] < 0:
        verdict, reason = "rejected", "paired net return decreased after costs"
    elif (any(name != "outside target-only cohort" for name in counts)
          or kind == "exit" and not target_test
          or chance["low"] <= 0 or p * trial_count >= evidence.Q or months < evidence.MONTHS
          or same * 2 <= months or drawdowns["alternative"] > drawdowns["control"]):
        verdict, reason = "insufficient", "coverage, consistency, drawdown or corrected uncertainty did not pass"
    else:
        verdict, reason = "validated", "paired net return improved after costs"
    proof = digest(sorted(bindings_seen)) if target_test else None
    identity = [change, cutoff_ms, matched, sorted(counts.items()), trial_count]
    if target_test:
        identity.append(proof)
    return {**change, "available_ms": cutoff_ms, "verdict": verdict, "reason": reason, "pairs": n,
            "decision_ids": [row[1] for row in matched], "exclusions": dict(counts),
            "chance": chance, "positive_months": same, "months": months, "trial_count": trial_count,
            "realized_drawdown_bps": drawdowns,
            **({"pair_evidence_id": proof} if proof else {}),
            "result_id": digest(identity)}
