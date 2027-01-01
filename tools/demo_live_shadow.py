"""Read-only eligibility for one frozen version and its assigned Demo account."""

from decimal import Decimal, InvalidOperation
from fractions import Fraction

from tools import paper_experiments


PROFIT = Fraction(1, 20)   # The net return must exceed this threshold.
LOSS = Fraction(1, 20)     # The worst marked drop below starting equity stays under this


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _time(ms):
    return type(ms) is int and ms > 0


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _money(value):
    amount = Decimal(str(value))
    _require(amount.is_finite(), "non-finite money")
    return amount


def _binding(experiment, asof_ms):
    policy = experiment["policy"]
    _require(_time(policy["frozen_ms"]), "invalid policy freeze time")
    record = paper_experiments.candidate_record(policy)
    fields = ("id", "policy_hash", "frozen_ms", "definition", "kind", "strategy", "exit_variant", "cohort")
    _require(experiment.get("status") == "active" and record["definition"]
             and all(experiment.get(field) == record[field] for field in fields), "B179 frozen metadata mismatch")
    recipes = record["definition"].get("exit_recipes")
    _require(_text(record["policy_hash"]) and isinstance(recipes, dict) and recipes, "B179 frozen recipe missing")
    frozen, start = experiment["frozen_ms"], experiment["started_ms"]
    _require(all(map(_time, (frozen, start, asof_ms))) and frozen <= start < asof_ms, "invalid prospective Demo window")
    return {field: experiment[field] for field in ("id", "policy_hash", "frozen_ms", "started_ms")}


def _equity(account, experiment, binding, asof_ms):
    _require(account.get("binding") == binding and account.get("experiment_id") == binding["id"]
             and account.get("source") == "b179_demo"
             and account.get("complete") is True and account.get("net_marked") is True,
             "prospective Demo equity or cost coverage missing")
    _require(account.get("cash_flows") == [] and account.get("resets") == [], "capital change or reset unverified")
    marks, cadence = account["marks"], account["max_gap_ms"]
    _require(isinstance(marks, list) and len(marks) >= 2 and _time(cadence), "equity history missing")
    anchor = account.get("anchor")   # An unanchored history's fresh anchor: the evidence starts there
    start = _money(anchor["equity"] if anchor else experiment["start_balance"])
    previous_ms = anchor["at_ms"] if anchor else binding["started_ms"]
    _require(start > 0 and marks[0]["at_ms"] == previous_ms and _money(marks[0]["equity"]) == start,
             "starting equity mismatch")
    initial = peak = Fraction(start)
    lowest = start
    drawdown = Fraction(0)
    for seq, mark in enumerate(marks):
        at_ms = mark["at_ms"]
        _require(type(mark["seq"]) is int and mark["seq"] == seq and _time(at_ms)
                 and 0 <= at_ms - previous_ms <= cadence, "equity history gap")
        end = _money(mark["equity"])
        now = Fraction(end)
        lowest = min(lowest, end)
        peak = max(peak, now)
        drawdown = max(drawdown, (peak - now) / peak)
        previous_ms = at_ms
    _require(previous_ms == asof_ms, "current equity missing at requested cutoff")
    profit = now / initial - 1
    loss = 1 - Fraction(lowest) / initial
    return {"start_equity": str(start), "current_equity": str(end),
            "lowest_equity": str(lowest), "marks": len(marks),
            "net_return_pct": float(100 * profit), "worst_loss_from_start_pct": float(100 * loss),
            "peak_drawdown_pct": float(100 * drawdown), "profit_pass": profit > PROFIT,
            "loss_pass": loss < LOSS}


def _gates(gates, binding, asof_ms):
    for name in ("technical", "b152", "forward", "b41"):
        receipt = gates.get(name) or {}
        valid = receipt.get("status") == "passed"
        if name == "b41" and receipt.get("status") == "not_applicable":
            valid = _text(receipt.get("reason"))
        at_ms = receipt.get("at_ms")
        _require(valid and receipt.get("binding") == binding and _text(receipt.get("evidence_id"))
                 and _time(at_ms) and binding["frozen_ms"] <= at_ms <= asof_ms,
                 f"{name} gate missing, invalid or for another version")
    first, last = gates["forward"]["window_ms"]
    _require(_time(first) and _time(last)
             and binding["frozen_ms"] <= first < last <= gates["forward"]["at_ms"]   # No minimum time before evaluation.
             and gates["forward"].get("against_zero") is True and gates["forward"].get("against_champion") is True,
             "forward window or comparisons are not eligible")


def _decisions(rows, experiment, start, end):
    _require(isinstance(rows, list) and rows, "decision evidence is missing")
    recipe = experiment["definition"]
    fields = ("decision_ms", "inst_id", "side", "strategy", "exit", "regime", "inputs_hash", "action")
    decisions = {}
    for row in rows:
        sid = row["signal_id"]
        decision, inst, side, strategy, exit_id, regime, inputs_hash, action = (row[key] for key in fields)
        _require(_text(sid) and sid not in decisions and _time(decision) and start <= decision <= end
                 and _text(inst) and side in ("long", "short") and _text(strategy)
                 and (strategy == recipe["strategy"] if recipe.get("strategy") else strategy in recipe.get("strategies", ()))
                 and _text(regime) and regime.casefold() not in ("unknown", "unclassified", "situation unknown")
                 and _text(inputs_hash) and action in ("trade", "skip")
                 and (exit_id in recipe["exit_recipes"] if action == "trade" else exit_id is None),
                 "invalid decision identity, regime or frozen recipe")
        decisions[sid] = tuple(row[key] for key in fields)
    return decisions


def _parity(parity, experiment, binding, asof_ms):
    start = binding["started_ms"]
    _require(parity.get("binding") == binding and parity.get("asof_ms") == asof_ms
             and parity.get("complete") is True and _text(parity.get("evidence_id")), "parity coverage missing")
    demo = _decisions(parity["demo"], experiment, start, asof_ms)
    mirror = _decisions(parity["live_mirror"], experiment, start, asof_ms)
    _require(demo == mirror and any(row[-1] == "trade" for row in demo.values()), "Demo and Live-Mirror decisions differ")
    coverage = parity["mirror_coverage"]
    # Counts plus the source join to the exact closed decision IDs within that scope.
    closed, paired, costed = coverage["live_closed"], coverage["paired"], coverage["gap"]["n"]
    closed_ids = coverage["closed_signal_ids"]
    _require(coverage.get("binding") == binding and coverage.get("since_ms") == start
             and coverage.get("asof_ms") == asof_ms and all(map(_time, (closed, paired, costed)))
             and closed == paired == costed and isinstance(closed_ids, list) and len(closed_ids) == closed
             and len(set(closed_ids)) == closed and all(sid in demo and demo[sid][-1] == "trade" for sid in closed_ids),
             "Live-Mirror closed-fill coverage incomplete")
    return {"matched_decisions": len(demo), "paired_closes": closed}


def _shared_risk(risk, binding, asof_ms):
    # The producer supplies the existing and account guard limits, including pending exposure.
    _require(risk.get("binding") == binding and risk.get("asof_ms") == asof_ms and risk.get("complete") is True
             and risk.get("guard_allowed") is True and _text(risk.get("evidence_id")), "shared risk evidence missing")
    positions, cap = risk["positions"], risk["max_positions"]
    capital_limit = _money(risk["capital_limit"])
    _require(isinstance(positions, list) and _time(cap) and capital_limit > 0, "invalid shared limit evidence")
    coins, strategies, capital = set(), set(), Fraction(0)
    for position in positions:
        coin, strategy, used = position["coin"], position["strategy"], _money(position["capital"])
        _require(_text(coin) and coin not in coins and _text(strategy) and used >= 0, "invalid shared position evidence")
        coins.add(coin)
        strategies.add(strategy)
        capital += Fraction(used)
    _require(len(positions) <= cap and capital <= Fraction(capital_limit), "shared position or capital limit exceeded")
    return {"positions": len(positions), "strategies": sorted(strategies), "capital_used": float(capital)}


def report(*, experiment, account, parity, gates, asof_ms):
    """Evaluate one version using normalized, source-verified receipts from the caller.

    experiment is the active registry record with its pinned policy. Every receipt's binding
    matches id, policy_hash, frozen_ms and started_ms. asof_ms is the requested evaluation cutoff.
    account marks carry zero-based source seq, at_ms and exact net equity including open P&L,
    fills, fees and funding. The producer certifies full mark/event coverage, native max_gap_ms,
    all cash flows and resets. A latest board or inferred/forward-filled marks cannot certify it.
    parity contains complete same-window decisions from both paths, scoped table counts,
    and the exact signal IDs of all those closed pairs. inputs_hash is the canonical decision-time
    input digest on both paths. Gate receipts carry the existing validators' verdicts, IDs and
    timestamps. Forward also gives its window and verifies both zero and champion comparisons.
    shared_risk is the whole-account allocation snapshot from the existing limits and guards.
    Result eligibility is bound to this cutoff and version. Initial Live startup requires typed LIVE."""
    result = {"eligible": False, "status": "WAIT", "binding": None, "asof_ms": asof_ms, "reasons": []}
    try:
        binding = result["binding"] = _binding(experiment, asof_ms)
        result["equity"] = _equity(account, experiment, binding, asof_ms)
        _gates(gates, binding, asof_ms)
        result["parity"] = _parity(parity, experiment, binding, asof_ms)
        result["shared_risk"] = _shared_risk(gates["shared_risk"], binding, asof_ms)
    except ValueError as error:
        result["reasons"].append(str(error))
        return result
    except (AttributeError, InvalidOperation, KeyError, OverflowError, TypeError):
        result["reasons"].append("missing or malformed evidence")
        return result
    equity = result["equity"]
    if not equity["profit_pass"]:
        result["reasons"].append(f"net total account return must exceed {float(PROFIT):.0%}")
    if not equity["loss_pass"]:
        result["reasons"].append("worst loss from starting equity must be below 5%")
    result["eligible"] = not result["reasons"]
    result["status"] = "ELIGIBLE" if result["eligible"] else "INELIGIBLE"
    return result
