"""Reconcile late labels of earlier exams."""

from collections import defaultdict
import gzip
import json
import re

from engine.core.state import atomic_output
from engine.learning import comparison_costs, compass_report, manifest


BASELINE = "heldout-scoring.json.gz"
UPDATES = "heldout-updates.json"


def write_baseline(folder, body):
    with atomic_output(folder / BASELINE) as draft, gzip.open(draft, "wt", encoding="utf-8", newline="\n") as out:
        json.dump(body, out, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return manifest.sha256(folder / BASELINE)


def _verified(path, sha256):
    if manifest.sha256(path) != sha256:
        raise ValueError(f"Compass feedback receipt changed: {path.name}")
    return path


def verify_report(folder, report):
    if receipt := report.get("heldout_scoring_sha256"):
        _verified(folder / BASELINE, receipt)
    if receipt := report.get("heldout_followup"):
        _verified(folder / UPDATES, receipt["sha256"])


def _past_reports(folder, cutoff_ms):
    from engine.learning import compass_round

    history = []
    for path in folder.parent.glob("*/completed.json"):
        if path.parent == folder or not re.fullmatch(r"[a-f0-9]{32}", path.parent.name):
            continue
        record = compass_round.read(path)
        if record["completed_ms"] < cutoff_ms:
            report = compass_round.read(_verified(path.parent / "report.json", record["report_sha256"]))
            if (report["round_id"] != path.parent.name or report["completed_ms"] != record["completed_ms"]
                    or report["data_cutoff_ms"] != record["data_cutoff_ms"]):
                raise ValueError("Compass feedback report does not match its completion")
            history.append((path.parent, report))
    return sorted(history, key=lambda item: (item[1]["data_cutoff_ms"], item[0].name))


def settle(root, folder, table, source, inputs, actions, *, protected, check):
    """Append exact settlements under the later round, using its verified source after policy fit."""
    from engine.decisions import strategy_selector
    from engine.learning import compass_round

    path = folder / UPDATES
    cutoff, archive = inputs["data_cutoff_ms"], inputs["archive_cutoff_ms"]
    history = [(past, report) for past, report in _past_reports(folder, cutoff)
               if not comparison_costs.is_simulation(report)]
    updates = defaultdict(list)
    for past, report in history:
        if summary := report.get("heldout_followup"):
            proof = compass_round.read(_verified(past / UPDATES, summary["sha256"]))
            if proof["source"] != _source(report):
                raise ValueError("Compass settlement has a mismatched source")
            for entry in proof["rounds"]:
                updates[entry["round_id"]].append((proof["source"], entry))

    requests, legacy = [], []
    groups = {}
    for past, report in history:
        check()
        perf = report["performance"]
        if not (perf["pending_model_outcomes"] or perf["pending_reference_outcomes"]):
            continue
        if not (pin := report.get("heldout_scoring_sha256")):
            legacy.append(past.name)
            continue
        previous = updates[past.name]
        if previous:
            perf = previous[-1][1]["performance"]
            if not (perf["pending_model_outcomes"] or perf["pending_reference_outcomes"]):
                continue
        if archive < report["archive_cutoff_ms"] or inputs.get("cost_rule_id") != report.get("cost_rule_id"):
            continue
        looks = {key: value for key, value in (report.get("evaluation_context") or {}).items() if key in ("earlier_looks", "fresh")}
        looks["half_ms"] = (report.get("performance") or {}).get("half_ms")   # as that round judged it; older ones had one week
        with gzip.open(_verified(past / BASELINE, pin), "rt", encoding="utf-8") as file:
            baseline = json.load(file)
        cohort = baseline["cohort"]
        settled = {tuple(row["action"]): row for row in baseline["settled"]}
        for origin, entry in previous:
            if entry["baseline_sha256"] != pin or origin["data_cutoff_ms"] <= report["data_cutoff_ms"]:
                raise ValueError("Compass settlement does not follow its baseline")
            for row in entry["settlements"]:
                key = tuple(row["action"])
                if key in settled:
                    raise ValueError("Compass settlement repeats an already settled arm")
                settled[key] = row
        wanted = {key: (ms, side) for key, (ms, side) in compass_report.pending(cohort, settled).items()
                  if side is not None and not any(lo <= ms < hi for lo, hi in protected)
                  and any(lo <= ms < hi for lo, hi in source.windows.values())}
        if wanted:
            recipe = report.get("signal_recipe") or {}
            contract = recipe.get("entry_contract")
            if contract and "decision_inputs" not in getattr(source, "frozen", {}):
                continue
            group_id = manifest.digest(recipe) if contract else None
            group = groups.setdefault(group_id, (recipe, [actions], set(), set()))
            group[1].extend((report["actions"], report["reference_actions"]))
            group[2].update(wanted)
            group[3].update(ms for ms, _ in wanted.values())
            arm_evidence = ({tuple(arm["action"]): arm for row in cohort for arm in (row["model"], row["reference"])
                             if arm and tuple(arm["action"]) in wanted} if contract else None)
            requests.append((past.name, pin, report["position_limit"], cohort, settled, wanted, looks,
                             baseline.get("clock"), group_id, arm_evidence))

    labels = {}
    for group_id, (recipe, rosters, needed, times) in groups.items():
        combined = compass_round.merge_actions(*rosters)
        rows = []
        for phase, (lo, hi) in source.windows.items():
            if any(lo <= ms < hi for ms in times):
                joined = strategy_selector.round_replay_inputs(root, table, source, phase, combined,
                                                               **({"recipe": recipe} if group_id else {}), check=check)
                rows.extend(row for row in joined["rows"]
                            if compass_report.action(row["opportunity"]["opportunity_id"], row) in needed)
        labels[group_id] = compass_report.index(rows)
    rounds = []
    for round_id, pin, cap, cohort, settled, wanted, looks, clock, group_id, arm_evidence in requests:
        check()
        new = list(compass_report.matured(wanted, labels[group_id], cutoff_ms=archive, protected=protected,
                                         cost_model_id=inputs.get("cost_model_id"), arm_evidence=arm_evidence))
        if new:
            settled.update((tuple(row["action"]), row) for row in new)
            rounds.append({"round_id": round_id, "baseline_sha256": pin, "settlements": new,
                           "performance": compass_report.performance(cohort, settled, cap, clock=clock, **looks)})
    if not (rounds or legacy):
        return None
    proof = {"schema": 1, "source": _source(inputs), "rounds": rounds, "legacy_without_frozen_arms": legacy}
    compass_round.write_once(path, proof)
    return {"receipt": UPDATES, "sha256": manifest.sha256(path), "scored_rounds": len(rounds),
            "newly_settled": sum(len(entry["settlements"]) for entry in rounds), "legacy_pending_rounds": len(legacy)}


def _source(report):
    return {key: report[key] for key in ("round_id", "data_cutoff_ms", "archive_cutoff_ms", "pins", "primary")}
