"""Fit and evaluate numeric exit candidates using frozen, funded Demo receipts."""

from collections import defaultdict
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from engine.learning import compass_exit_opt as opt, manifest


def decode_sample(body):
    entry = body["entry"]
    costs = entry.get("native_costs")
    ordinary = entry.get("ordinary_protection")
    protection = {"ordinary_protection": opt.OrdinaryDemoProtection(**ordinary)} if ordinary else {}
    entry = opt.Entry(**{**entry, "control": opt.ExitRules(**entry["control"]),
                         "native_costs": opt.NativeDemoCostsV1(**costs) if costs else None, **protection})
    return opt.Sample(entry, tuple(opt.Mark(**mark) for mark in body["marks"]),
                      opt.Fill(**body["original"]), body["available_ms"])


def fit_shadow(rows, *, actions, validation, pin, protected):
    roster = {(a["strategy"], a["settings_id"], a["control_exit"]) for a in actions}
    groups = defaultdict(list)
    for row in rows:
        if (row["strategy"], row["settings_id"], row["exit_variant"]) not in roster or "exit_sample" not in row:
            continue
        sample = decode_sample(row["exit_sample"]["sample"])
        if not any(sample.entry.entry_ms < stop and start <= sample.available_ms for start, stop in protected):
            groups[sample.entry.strategy, sample.entry.regime].append(sample)
    fits = [asdict(opt.optimize_exits(samples, strategy=strategy, regime=regime,
                                    holdout_start_ms=validation[0], holdout_end_ms=validation[1]))
            for (strategy, regime), samples in sorted(groups.items())]
    try:
        optimizer_version = version("optuna")
    except PackageNotFoundError:
        optimizer_version = None
    body = {"schema": 1, "mode": "shadow", "input_pin": pin, "fits": fits, "optimizer": optimizer_version,
            "actions": [list(action) for action in sorted(roster)],
            "sample_count": sum(map(len, groups.values())), "validation": list(validation),
            "missing_reason": None if groups else "no eligible settled Demo ordered execution receipts"}
    return {**body, "version": manifest.digest(body)}


def validated(snapshot):
    body = {key: value for key, value in snapshot.items() if key != "version"}
    if body.get("schema") != 1 or body.get("mode") != "shadow" or manifest.digest(body) != snapshot.get("version"):
        raise ValueError("invalid frozen Compass exit shadow")
    return tuple(opt.Fit(**{**item, "rules": opt.ExitRules(**item["rules"])}) for item in body["fits"]
                 if item["reason"] == "validated" and item["rules"] is not None)


def evaluate_shadow(snapshot, sample, action):
    """Score the shadow against the independently settled control, after both paths are known."""
    if list(action) not in snapshot["actions"]:
        return None
    fit = next((fit for fit in validated(snapshot)
                if (fit.strategy, fit.regime) == (sample.entry.strategy, sample.entry.regime)
                and sample.entry.entry_ms >= fit.holdout_end_ms), None)
    if fit is None:
        return None
    rules = opt.demo_exit_rules(sample.entry, fit, mode="demo")
    candidate = opt.replay_exit(sample, rules)
    return {"version": snapshot["version"], "control": asdict(sample.original), "shadow": asdict(candidate)}


def prospective_report(root, rows, cutoff, protected):
    """Score each verified prior Demo account against its own pre-entry snapshots."""
    from engine.demo import round_accounts
    from engine.learning import compass_comparison_path as path
    from engine.learning.compass_exit_capture import RECEIPTS

    root = Path(root).resolve()
    groups = defaultdict(list)
    missing = defaultdict(int)
    for row in rows:
        if "exit_control" in row:
            groups[row["round_id"]].append(row)
        else:
            missing["missing independently journaled unrounded control"] += 1
    accounts = []
    for round_id, evidence in sorted(groups.items()):
        account_id = round_accounts._account_id(round_id)
        try:
            account = round_accounts.read(root / round_accounts.HOME / f"{account_id}.json")
        except (OSError, ValueError, KeyError, TypeError):
            missing["missing verified Demo account"] += len(evidence)
            continue
        frozen = account["completed_ms"]
        exit_snapshot = account.get("exit_shadow")
        if not exit_snapshot:
            missing["no numeric shadow frozen for account"] += len(evidence)
            continue
        receipt_dir = root / "logs" / "paper_lab" / RECEIPTS
        controls = []
        statuses = {}
        for row in evidence:
            identity = row["exit_control"]
            if identity["policy_hash"] != account["policy_hash"] or not frozen < identity["decision_ms"] < cutoff:
                missing["control does not follow its pinned Demo publication"] += 1
                continue
            position = row.get("position_path")
            bars = position["bars"] if position else None
            record = {"identity": identity, "action": [row[key] for key in ("strategy", "settings_id", "exit_variant")],
                      "evidence_pin": row.get("exit_sample", {}).get("receipt_sha256"), "receipt_dir": receipt_dir,
                      "risk_pin": account["policy_hash"], "cap": account["position_limit"],
                      "cost_model_id": path.DEMO_COST_MODEL}
            if bars:
                record["bars"] = bars
            # Demo touches lack independent full-size execution depth. Preserve the observed bars so hold-only
            # evaluations remain possible, and let the evaluator abstain from any unsupported early close.
            controls.append(record)
            statuses[identity["ref"]] = row.get("exit_receipt_status", "no eligible receipt")
        if not controls:
            continue
        scope = {"source_pin": path.demo_source_pin(controls), "cost_model_id": path.DEMO_COST_MODEL,
                 "risk_pin": account["policy_hash"], "cap": account["position_limit"], "frozen_ms": frozen,
                 "window": [frozen + 1, cutoff], "cutoff_ms": cutoff, "protected": protected}
        pos = account.get("position_shadow")
        result = path.evaluate_demo(scope, controls, exit_snapshot=exit_snapshot, exit_pin=exit_snapshot["version"],
                                    position_snapshot=pos, position_pin=pos["version"] if pos else None)
        for row in result["controls"]:
            status = statuses[row["ref"]]
            if status != "verified" and row["control"] is None:
                row["missing"] = dict.fromkeys(("control", "optimized", "position"), status)
        accounts.append({"account_id": account_id, **result,
                         "full_size_position_close_status": "unavailable",
                         "full_size_position_close_reason":
                             "Paper ticker capture lacks decision-time size in the position quantity units"})
    return {"accounts": accounts, "excluded": dict(missing)}
