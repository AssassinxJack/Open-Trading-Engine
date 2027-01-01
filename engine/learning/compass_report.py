"""Reconcile a frozen policy's held-out decisions with settled replay outcomes."""

from collections import Counter
import math

from engine.learning import bootstrap, evidence, exit_evidence, strategy_registry
from engine.learning.compass_windows import NOT_PROVEN, VERDICTS  # noqa: F401  callers read them here
from engine.learning.factorial import worst_drawdown
from engine.learning.paired_exits import outcome_status, priced




def action(identity, choice):
    return identity, choice["strategy"], choice["settings_id"], choice["exit_variant"]


def price(row, decision_ms, cutoff_ms):
    return row if outcome_status(row, decision_ms, cutoff_ms) == "eligible" else None


def reference_choices(opportunities, actions):
    """The strongest eligible native signal under the supplied fixed settings and exit."""
    from engine.decisions import round_decision
    from engine.learning.strategy_registry import accepts

    roster = round_decision.actions_by_id(actions)
    for opp in opportunities:
        eligible = []
        for signal in opp.get("signals") or ():
            spec = roster.get((signal["strategy"], signal["settings_id"]))
            raw = round_decision.number(signal["inputs"].get("raw_score"))
            if (spec and raw is not None and signal.get("eligible") is True
                    and round_decision.known(signal, opp["decision_ms"])
                    and accepts(spec["parameters"], signal.get("range_bps"), signal.get("dollar_volume"), signal["inputs"].get("oi_1h_pct"))):
                eligible.append({"strategy": spec["strategy"], "settings_id": spec["settings_id"],
                                 "exit_variant": spec["control_exit"], "score_bps": raw})
        _, regime = round_decision.market_context(opp)
        choice = min(eligible, key=lambda x: (-x["score_bps"], x["strategy"], x["settings_id"]), default=None)
        yield {"opportunity_id": opp["opportunity_id"], "decision_ms": opp["decision_ms"], "regime": regime,
               "scores": eligible, "selected": choice, "skip_reason": None if choice else "no signal"}


def index(rows):
    labels = {}
    for row in rows:
        key = action(row["opportunity"]["opportunity_id"], row)
        if labels.setdefault(key, row) != row:
            raise ValueError("conflicting replay outcome for one action")
    return labels


def signal_side(opportunity, choice):
    from engine.decisions.round_decision import known, number

    sides = [number((signal.get("inputs") or {}).get("side"))
             for signal in opportunity.get("signals") or ()
             if (signal["strategy"], signal["settings_id"]) == (choice["strategy"], choice["settings_id"])
             and signal.get("eligible") is True and known(signal, opportunity["decision_ms"])]
    return sides[0] if len(sides) == 1 and sides[0] in (-1, 1) else None


def outcome(label, key, opportunity):
    """The label of a chosen trade; none when an alternate exit was filled under another recipe than its signal froze."""
    cohort_id = exit_cohort(key, opportunity)
    return None if label and cohort_id and label.get("fill_exit_cohort") != cohort_id else label


def exit_cohort(key, opportunity):
    if key[3] != exit_evidence.ALTERNATE:
        return None
    return next((signal["exit_cohort"] for signal in opportunity.get("signals") or ()
                 if (signal["strategy"], signal["settings_id"]) == key[1:3] and signal.get("exit_cohort")), None)


def settles(label, ms, cutoff_ms, protected=()):
    return outcome_status(label, ms, cutoff_ms, protected) == "eligible"


def closes(label, ms, cutoff_ms, protected=()):
    """When a chosen trade gives its place back; not before the end of the data while that is not known."""
    label = label or {}
    end = label.get("closed_ms")
    if end is not None and label.get("source") == "replay":
        # The replay label ends at the exit candle's close, before any later funding witness.
        end = label.get("label_end_ms")
    return end if (type(end) is int and ms < end < cutoff_ms and outcome_status(label, ms, cutoff_ms, protected, at_close=True)
                   in ("eligible", "missing net")) else cutoff_ms


def freeze(decisions, rows, references, opportunities, *, cutoff_ms, cap, protected=(), clock=None):
    """Pin the offered choices, cap admissions and known labels before any later replay."""
    import numpy as np
    from engine.decisions import executable

    labels = index(rows)
    decisions = list(decisions)
    references = {row["opportunity_id"]: row for row in references}

    def apply_cap(receipts):
        offered = [row for row in receipts if row["selected"]]
        if not offered:
            return set()
        times = np.asarray([row["decision_ms"] for row in offered], dtype=np.int64)
        identities = [row["opportunity_id"] for row in offered]
        _, coins = np.unique([key.rsplit(":", 1)[0] for key in identities], return_inverse=True)
        ends = [closes(labels.get(action(row["opportunity_id"], row["selected"])), row["decision_ms"], cutoff_ms, protected)
                for row in offered]
        kept = executable.view(np.zeros(len(times), dtype=np.int8), coins, times, np.asarray(ends, dtype=np.int64),
                               np.asarray([row["selected"]["score_bps"] for row in offered]), cap,
                               [signal_side(opportunities.get(key, row), row["selected"]) or 0 for key, row in zip(identities, offered)])
        return {key for key, keep in zip(identities, kept) if keep}

    allowed = apply_cap(decisions)
    reference_allowed = apply_cap(references.values())
    seen, cohort, settled = set(), [], {}
    for decision in decisions:
        identity, ms = decision["opportunity_id"], decision["decision_ms"]
        if identity in seen or identity not in references or references[identity]["decision_ms"] != ms:
            raise ValueError("held-out decisions and the frozen opportunity roster do not agree")
        seen.add(identity)
        reason = "trading limit" if decision["selected"] and identity not in allowed else decision["skip_reason"]
        record = {"opportunity_id": identity, "decision_ms": ms, "regime": decision["regime"], "reason": reason,
                  "scored": any(item["score_bps"] is not None for item in decision["scores"])}
        for arm, receipt, admitted in (("model", decision, allowed), ("reference", references[identity], reference_allowed)):
            choice = receipt["selected"]
            if not choice or identity not in admitted:
                record[arm] = None
                continue
            key = action(identity, choice)
            opportunity = opportunities.get(identity, decision)
            record[arm] = {"action": list(key), "side": signal_side(opportunity, choice)}
            label = labels.get(key)
            detail = (label or {}).get("exit_evidence") or {}
            for field in ("entry", "exit"):
                if field in detail:
                    record[arm][field] = detail[field]
            if protection_pin := exit_evidence.native_mtf_protection_pin(detail):
                record[arm]["native_protection_pin"] = protection_pin
            if cohort_id := exit_cohort(key, opportunity):
                record[arm]["exit_cohort"] = cohort_id
            if settles(label := outcome(label, key, opportunity), ms, cutoff_ms, protected):
                settled[key] = settlement(key, label)
        cohort.append(record)
    if seen != references.keys() or not (seen or clock is not None):
        raise ValueError("held-out replay returned an incomplete opportunity roster")
    return {"cohort": cohort, "settled": list(settled.values()), **({"clock": clock} if clock is not None else {})}


def settlement(key, row):
    return {"action": list(key), **{field: row[field] for field in ("closed_ms", "label_end_ms", "available_ms", "net_bps")}}


def pending(cohort, settled):
    return {tuple(row[arm]["action"]): (row["decision_ms"], row[arm]["side"])
            for row in cohort for arm in ("model", "reference")
            if row[arm] and tuple(row[arm]["action"]) not in settled}


def matured(wanted, labels, *, cutoff_ms, protected, cost_model_id, arm_evidence=None):
    """Admit priced replay arms that agree with their frozen execution evidence."""
    for key, (ms, side) in sorted(wanted.items()):
        if (row := labels.get(key)) is None:
            continue
        original = (arm_evidence or {}).get(key, {})
        detail = row.get("exit_evidence") or {}
        if key[1] == "mtf_momentum" and key[3] == strategy_registry.NATIVE_EXIT:
            pin = original.get("native_protection_pin")
            if not pin or exit_evidence.native_mtf_protection_pin(detail) != pin:
                continue
        if arm_evidence is not None:
            if any(field in original and detail.get(field) != original[field] for field in ("entry", "exit")):
                continue
            if key[3] == exit_evidence.ALTERNATE:
                if not (cohort := original.get("exit_cohort")) or row.get("fill_exit_cohort") != cohort:
                    continue
        opp = row["opportunity"]
        if (side is not None and opp["decision_ms"] == ms and signal_side(opp, row) == side
                and row.get("source") == "replay" and row.get("cost_model_id") == cost_model_id
                and outcome_status(row, ms, cutoff_ms, protected) == "eligible" and priced(row)):
            yield settlement(key, row)


def performance(cohort, settled, cap, *, clock=None, earlier_looks=0, fresh=True, half_ms=None):
    """Recompute close-ordered totals and paired uncertainty from the original admitted arms. earlier_looks counts overlapping
    rounds and the extra lessons comparison, when made. fresh means every exam month is unseen.
    half_ms: the exam midpoint used to report the two halves separately."""
    markets, paired, model, fixed = {}, [], [], []
    halves = [{"model": [], "fixed_reference": [], "paired": []} for _ in range(2 if half_ms else 0)]
    pending_reference = 0
    for record in cohort:
        counts, results = markets.setdefault(record["regime"], (Counter(), []))
        if several := record.get("count"):   # compass_exam: opportunities where neither arm holds a trade
            counts.update({"seen": several, "scored": several * record["scored"], record["reason"]: several})
            continue
        identity, ms = record["opportunity_id"], record["decision_ms"]
        counts["seen"] += 1
        counts["scored"] += record["scored"]
        picked, baseline = record["model"], record["reference"]
        a = settled.get(tuple(picked["action"])) if picked else None
        b = settled.get(tuple(baseline["action"])) if baseline else None
        counts["selected" if picked else record["reason"]] += 1
        part = halves[ms >= half_ms] if halves else {"model": [], "fixed_reference": [], "paired": []}
        if a:
            trade = (a["closed_ms"], identity, a["net_bps"])
            model.append(trade)
            part["model"].append(trade)
            results.append(trade)
        elif picked:
            counts["pending outcome"] += 1
        if b:
            fixed.append((b["closed_ms"], identity, b["net_bps"]))
            part["fixed_reference"].append(fixed[-1])
        elif baseline:
            pending_reference += 1
        if ((picked or baseline) and (not picked or a) and (not baseline or b)
                and record["reason"] != "missing data"):
            paired.append((ms, (a or {}).get("net_bps", 0.0) - (b or {}).get("net_bps", 0.0)))
            part["paired"].append(paired[-1])

    expected = materialized = sum(record.get("count", 1) for record in cohort)
    if clock is not None:
        for regime, skips in clock["compact"].items():
            counts, _ = markets.setdefault(regime, (Counter(), []))
            if any(reason not in ("missing data", "no signal") or type(count) is not int or count < 0
                   for reason, count in skips.items()):
                raise ValueError("invalid compact Compass decision counts")
            counts.update(skips)
            counts["seen"] += sum(skips.values())
            expected += sum(skips.values())
        if expected <= 0 or expected != clock["expected"] or clock["materialized"] != materialized:
            raise ValueError("held-out replay returned an incomplete Compass decision clock")

    def totals(trades):
        net = [net for _, _, net in sorted(trades)]
        return {"trades": len(net), "net_bps": math.fsum(net), "drawdown_bps": worst_drawdown(net)}

    uncertainty = bootstrap.chance([t for t, _ in paired], [n for _, n in paired], drawdown=False, block_days=7)
    halves = [{"model": totals(part["model"]), "fixed_reference": totals(part["fixed_reference"]),
               "ahead_bps": math.fsum(net for _, net in part["paired"]),
               "weeks": len({ms // evidence.WEEK_MS for ms, _ in part["paired"]})} for part in halves]
    pending_model = sum(c["pending outcome"] for c, _ in markets.values())
    looked = min(1.0, uncertainty["p"] * (1 + earlier_looks)) if earlier_looks and uncertainty["p"] is not None else None
    verdict = "insufficient evidence"
    if uncertainty["blocks"] >= evidence.WEEKS and not (pending_model or pending_reference):
        if uncertainty["low"] > 0:
            verdict = "improvement" if fresh and (looked is None or looked < evidence.Q) else NOT_PROVEN
        elif uncertainty["high"] < 0:
            verdict = "regression"
    return {"verdict": verdict, "opportunities": expected, "model": totals(model), "fixed_reference": totals(fixed),
            "position_limit": cap, "pending_model_outcomes": pending_model, "pending_reference_outcomes": pending_reference,
            "paired_net_delta_bps": uncertainty, **({"p_after_looks": looked} if looked is not None else {}),
            **({"half_ms": half_ms, "halves": halves} if halves else {}), "by_market": {name: {**counts, **totals(results)}
                                                               for name, (counts, results) in markets.items()},
            **({"decision_clock": clock} if clock is not None else {})}


def score(decisions, rows, references, *, cutoff_ms, cap, protected=(), clock=None):
    frozen = freeze(decisions, rows, references, {}, cutoff_ms=cutoff_ms, cap=cap, protected=protected, clock=clock)
    return performance(frozen["cohort"], {tuple(row["action"]): row for row in frozen["settled"]}, cap, clock=clock)
