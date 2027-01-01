"""Observation capture and evidence join. All inputs are local observations supplied by the caller."""

import json
import math

from tools import demo_live_shadow as shadow, live_mirror, manifest, paper_experiments, policy_runtime
from tools.demo_live_shadow import _require, _text, _time


def decision_regime(inputs):
    """Use the selector’s decision-time trend and volatility categories."""
    from tools import adaptive_exit

    trend, wild, side = (inputs.get(name) for name in ("btc_30d_pct", "btc_wild", "side"))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (trend, wild, side)) or side not in (-1, 1):
        return None
    return adaptive_exit.situation(trend * side, wild)


def decision_record(*, bundle, binding, signal_id, signal, decision, availability_ms, observed_ms, regime, action, exit_id):
    """Capture at the decision path using its shared source ID, observed decision and final entry outcome."""
    candidate = bundle["candidate"]
    definition = candidate["definition"]
    record = paper_experiments.candidate_record(candidate)
    _require(all(record[field] == binding[field] for field in ("id", "policy_hash", "frozen_ms")),
             "decision is for a different frozen policy")
    at = signal["ts_ms"]
    _require(all(map(_time, (at, availability_ms, observed_ms)))
             and binding["frozen_ms"] <= binding["started_ms"] <= at and availability_ms <= at <= observed_ms,
             "decision-time availability or source timestamp missing")
    inputs = signal["inputs"]
    _require(isinstance(inputs, dict) and set(policy_runtime.required_inputs(bundle)) <= inputs.keys(),
             "required decision-time input observations missing")
    context = {"inputs": inputs, "score": signal["score"], "coin": signal["coin"]}
    json.dumps(context, allow_nan=False)
    fields = ("coin", "strategy", "action", "exit")
    expected, = policy_runtime.entry(bundle, [signal])
    _require(all(expected[field] == decision[field] for field in fields), "observed decision differs from B179 inference")
    row = {"binding": dict(binding), "signal_id": signal_id, "decision_ms": at, "inst_id": signal["inst_id"],
           "side": signal["action"].lower(), "strategy": signal["strategy"], "regime": regime,
           "inputs_hash": manifest.digest(context), "action": action, "exit": exit_id,
           "policy_action": decision["action"], "policy_exit": decision["exit"],
           "availability_ms": availability_ms, "observed_ms": observed_ms}
    _decision_rows([row], {"definition": definition}, binding, observed_ms)
    return row


def _decision_rows(rows, experiment, binding, asof_ms):
    duplicates = _duplicates(rows, "signal_id")
    _require(not duplicates, f"duplicate decision signal IDs: {', '.join(duplicates)}")
    decisions = shadow._decisions(rows, experiment, binding["started_ms"], asof_ms)
    recipe = experiment["definition"]["exit_recipes"]
    for row in rows:
        decision, available, observed = (row[field] for field in ("decision_ms", "availability_ms", "observed_ms"))
        _require(row.get("binding") == binding, "decision record is for a different frozen policy")
        _require(_time(available) and _time(observed) and available <= decision <= observed <= asof_ms,
                 "decision context was unavailable at its cutoff")
        policy_action, policy_exit = row["policy_action"], row["policy_exit"]
        _require((policy_action == "trade" and policy_exit in recipe or policy_action == "no trade" and policy_exit is None)
                 and (row["action"] == "skip" or (policy_action, policy_exit) == ("trade", row["exit"])),
                 "final decision conflicts with the frozen policy")
        decisions[row["signal_id"]] += (policy_action, policy_exit)
    return decisions


def _duplicates(rows, field):
    seen, duplicates = set(), set()
    for row in rows:
        value = row.get(field)
        if _text(value):
            if value in seen:
                duplicates.add(value)
            seen.add(value)
    return sorted(duplicates)


def _differences(demo, other, other_source):
    return {"demo_only": sorted(demo.keys() - other.keys()),
            f"{other_source}_only": sorted(other.keys() - demo.keys()),
            "different": sorted(sid for sid in demo.keys() & other.keys() if demo[sid] != other[sid])}


def compare_decisions(*, experiment, demo, live_shadow, since_ms, until_ms):
    """Compare saved Demo and shadow decisions in [since_ms, until_ms)."""
    round_gaps = []
    result = {"status": "insufficient evidence", "since_ms": since_ms, "until_ms": until_ms,
              "matched_signal_ids": [], "issues": {}, "shadow_round_gaps": round_gaps}
    try:
        binding = result["binding"] = shadow._binding(experiment, until_ms)
        _require(_time(since_ms) and since_ms < until_ms, "invalid decision window")
    except (ValueError, KeyError, TypeError) as error:
        result["issues"]["window"] = str(error)
        return result
    sources, present = {}, {}
    for name, rows in (("demo", demo), ("live_shadow", live_shadow)):
        issues, scoped, verified = [], [], {}
        previous_dropped = 0
        if not isinstance(rows, list):
            issues.append("decision receipt missing")
            rows = []
        for row in rows:
            if isinstance(row, dict) and row.get("event") == "shadow_round" and name == "live_shadow":
                at = row.get("decision_ms")
                if not _time(at) or at >= until_ms:
                    continue
                dropped = row.get("dropped_rounds")
                # The writer records a cumulative count. A prior round can establish the baseline.
                new_drops = type(dropped) is int and dropped > previous_dropped
                if type(dropped) is int and dropped >= 0:
                    previous_dropped = dropped
                if at < max(since_ms, binding["started_ms"]):
                    continue
                versions = row.get("versions")
                version = versions.get(binding["id"]) if isinstance(versions, dict) else None
                status = version.get("status") if isinstance(version, dict) else None
                no_candles = row.get("no_candles")
                if status != "OK" or no_candles or new_drops:
                    gap = {"decision_ms": at, "status": status, "no_candles": no_candles,
                           "dropped_rounds_total": dropped}
                    if not _text(status):
                        gap.update(status="UNVERIFIED", reason="target version coverage missing from shadow round")
                    round_gaps.append(gap)
                continue
            if not isinstance(row, dict) or not isinstance(row.get("binding"), dict):
                issues.append("decision binding missing")
                continue
            version = dict(row["binding"])
            if name == "live_shadow" and "start_ms" in version and "started_ms" not in version:
                version["started_ms"] = version.pop("start_ms")
            if version != binding:
                at = row.get("decision_ms")
                if version.get("id") == binding["id"] and _time(at) and since_ms <= at < until_ms:
                    issues.append(f"{row.get('signal_id')} at {at}: frozen binding differs")
                continue
            at = row.get("decision_ms")
            if not _time(at):
                issues.append("decision cutoff missing")
            elif since_ms <= at < until_ms:
                scoped.append({**row, "binding": version})
        if not scoped and not issues:
            issues.append("no decisions for this binding and window")
        duplicates = set(_duplicates(scoped, "signal_id"))
        issues.extend(f"{sid}: duplicate decision" for sid in sorted(duplicates))
        present[name] = {r["signal_id"] for r in scoped if _text(r.get("signal_id"))}
        for row in scoped:
            sid = row.get("signal_id")
            label = sid if _text(sid) else f"{row.get('inst_id')} at {row['decision_ms']}"
            if _text(sid) and sid in duplicates:
                continue
            try:
                if name == "demo":
                    _require(row.get("status") == "RECORDED", "B190 RECORDED decision required")
                else:
                    _require(row.get("event") == "shadow_decision" and row.get("status") == "DECIDED",
                             "B217 shadow_decision with DECIDED status required")
                    row.setdefault("observed_ms", row.get("ts_ms"))
                _require(not row.get("missing_inputs"), "decision inputs missing")
                _require(_time(row.get("availability_ms")) and _time(row.get("observed_ms")),
                         "decision input availability or observation time missing")
                _require(_text(row.get("regime")), "decision-time regime missing")
                verified.update(_decision_rows([row], experiment, binding, until_ms))
            except ValueError as error:
                reason = row.get("reason")
                issues.append(f"{label}: {error}" + (f" ({reason})" if reason else ""))
            except (AttributeError, KeyError, TypeError):
                issues.append(f"{label}: malformed decision evidence")
        sources[name] = verified
        if issues:
            result["issues"][name] = issues
    a, b = sources["demo"], sources["live_shadow"]
    differences = _differences(a, b, "live_shadow")
    differences["demo_only"] = sorted(a.keys() - present["live_shadow"])
    differences["live_shadow_only"] = sorted(b.keys() - present["demo"])
    result.update(differences, matched_signal_ids=sorted(sid for sid in a.keys() & b.keys() if a[sid] == b[sid]))
    if not result["issues"] and not round_gaps and result["matched_signal_ids"] and not any(differences.values()):
        result["status"] = "matched decisions"
    return result


def _source(stream, source, binding, asof_ms):
    _require(isinstance(stream, dict) and stream.get("source") == source and stream.get("binding") == binding,
             f"{source} prospective version or source identity missing")
    _require(stream.get("complete") is True and stream.get("since_ms") == binding["started_ms"]
             and stream.get("asof_ms") == asof_ms and _text(stream.get("evidence_id")),
             f"{source} prospective coverage incomplete")
    _require(isinstance(stream.get("decisions"), list) and stream["decisions"], f"{source} prospective decisions missing")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _closes(rows, decisions, binding, asof_ms, *, source, opened, closed, inst, side, prices):
    _require(isinstance(rows, list) and rows, f"{source} prospective costed closes missing")
    for field in ("signal_id", "entry_order_id"):
        duplicates = _duplicates(rows, field)
        _require(not duplicates, f"{source} duplicate {field}: {', '.join(duplicates)}")
    trades = {}
    for row in rows:
        sid, oid = row.get("signal_id"), row.get("entry_order_id")
        _require(_text(sid) and sid in decisions and _text(oid)
                 and row.get("binding") == binding, f"{source} exact version, signal or order identity missing")
        decision, market, direction, strategy, exit_id, _, _, action, _, _ = decisions[sid]
        _require((row.get("decision_ms"), row.get(inst), row.get(side), row.get("strategy"), row.get("exit_variant"))
                 == (decision, market, direction, strategy, exit_id) and action == "trade",
                 f"{source} close does not match the recorded decision")
        times = tuple(row.get(field) for field in (opened, closed, "observed_ms"))
        _require(all(map(_time, times)) and decision <= times[0] <= times[1] <= times[2] <= asof_ms,
                 f"{source} close times do not match the prospective window")
        _require(row.get("costs_complete") is True and all(_number(row.get(field)) for field in ("fees", "funding", "net"))
                 and all(_number(row.get(field)) and row[field] > 0 for field in prices),
                 f"{source} fill, fee, funding or net evidence incomplete")
        trades[sid] = row
    return trades


def collect(*, experiment, asof_ms, demo=None, mirror=None, shared_risk=None):
    """Produce report parity and shared_risk receipts for an exact version and cutoff.

    Streams are b179_demo and b147_frozen, each with binding, since_ms, asof_ms, evidence_id,
    complete and decisions from decision_record. The observer certifies full opportunity and
    execution coverage, including skips. The Mirror stream also has mirror_closes and live_closes
    in trade shapes. A source must link both closes to the same exact opening order and
    signal, and certify when fees, funding and net are complete. No exchange or file I/O here."""
    result = {"status": "WAIT", "binding": None, "asof_ms": asof_ms}
    try:
        binding = result["binding"] = shadow._binding(experiment, asof_ms)
        _source(demo, "b179_demo", binding, asof_ms)
        _source(mirror, "b147_frozen", binding, asof_ms)
        decisions = _decision_rows(demo["decisions"], experiment, binding, asof_ms)
        differences = _differences(decisions, _decision_rows(mirror["decisions"], experiment, binding, asof_ms), "mirror")
        if any(differences.values()):
            result["decision_differences"] = differences
            raise ValueError("Demo and frozen Mirror decisions or context differ")
        shadow._shared_risk(shared_risk or {}, binding, asof_ms)
        live = _closes(mirror.get("live_closes"), decisions, binding, asof_ms, source="Live",
                       opened="open_ms", closed="close_ms", inst="inst_id", side="direction",
                       prices=("entry_px", "exit_px"))
        mirrored = _closes(mirror.get("mirror_closes"), decisions, binding, asof_ms, source="Mirror",
                           opened="opened_ms", closed="closed_ms", inst="inst", side="side",
                           prices=("entry", "exit", "notional", "live_notional"))
        if live.keys() != mirrored.keys():
            result["close_differences"] = {"live_only": sorted(live.keys() - mirrored.keys()),
                                           "mirror_only": sorted(mirrored.keys() - live.keys())}
            raise ValueError("Live and Mirror closed signal coverage differs")
        pairs = []
        for sid, trade in live.items():
            m = mirrored[sid]
            _require(m["entry_order_id"] == trade["entry_order_id"] and _time(m.get("live_ms"))
                     and trade["open_ms"] <= m["live_ms"] <= m["opened_ms"], "Mirror does not identify the exact Live entry")
            _require(live_mirror._bots(trade), "exact pair fails B147 closed-trade checks")
            # Falls back to the submitted Live notional when fills do not imply an executed notional.
            _require(_number(trade.get("gross")) and trade["gross"] != 0 and trade["entry_px"] != trade["exit_px"],
                     "Live executed notional unavailable for exact costs")
            pair = live_mirror.pair(m, trade, use_recorded_funding=True)
            _require(_number(pair.get("gap_bps")), "exact pair has incomplete B147 costs")
            pairs.append({**pair, "signal_id": sid, "entry_order_id": m["entry_order_id"]})
        coverage = {"binding": binding, "since_ms": binding["started_ms"], "asof_ms": asof_ms,
                    "live_closed": len(live), "paired": len(pairs), "gap": {"n": len(pairs)},
                    "closed_signal_ids": list(live)}
        parity = {"binding": binding, "asof_ms": asof_ms, "complete": True,
                  "evidence_id": manifest.digest([binding, asof_ms, demo["evidence_id"], mirror["evidence_id"]]),
                  "demo": demo["decisions"], "live_mirror": mirror["decisions"], "mirror_coverage": coverage}
        shadow._parity(parity, experiment, binding, asof_ms)
    except ValueError as error:
        return {**result, "reason": str(error)}
    except (AttributeError, ArithmeticError, KeyError, TypeError):
        return {**result, "reason": "malformed version-bound decision, close or shared-risk evidence"}
    return {**result, "status": "READY", "parity": parity, "shared_risk": shared_risk, "pairs": pairs}
