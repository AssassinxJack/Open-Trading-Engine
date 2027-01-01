"""Read-only cache impact of a candidate copy against the installed and receipts."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import auto_train as at
from tools import manifest, outcomes, replay_store, scheduler

REPLAY = (*replay_store.TRADE_CODE, "tools/rule_test.py")
OUTCOME = (*replay_store.TRADE_CODE, "tools/outcomes.py")
APPEND = (*OUTCOME, "tools/rule_test.py", "tools/extra_inputs.py", "tools/news.py", "tools/train_all_strategies.py")
TRIGGER = ("auto_train.py", "tools/manifest.py")


def diff(installed, candidate, files):
    return [name for name in files if replay_store.fingerprint(installed, (name,)) !=
            replay_store.fingerprint(candidate, (name,))]


def scope(folder, files, recent, unchanged):
    present = tuple(folder.glob("*/*/*.csv.gz"))
    n = len(present)
    return {"changed_dependencies": files, "snapshot_files": n, "last_round": recent,
            "reusable_by_copy": n if unchanged else 0, "invalidated_by_copy": 0 if unchanged else n}


def run(installed, candidate, now=None):
    """Compare code-owned keys while holding the existing input and calibration generations fixed."""
    installed, candidate = Path(installed), Path(candidate)
    now = time.time() if now is None else now
    train = installed / "logs" / "training"
    pin = manifest.newest(train)
    b151 = scheduler.read(pin) if pin else {}
    round_state = scheduler.read(at.status_file(installed))
    replay = scheduler.read(train / replay_store.STATUS)
    outcomes_status = scheduler.read(train / outcomes.STATUS)
    trigger_changes = diff(installed, candidate, TRIGGER)
    code = tuple(list(at.CODE))  # passing the actual CODE object would read the runtime configuration
    round_edits = diff(installed, candidate, code)
    replay_edits = diff(installed, candidate, REPLAY)
    outcome_edits = diff(installed, candidate, OUTCOME)
    append_edits = diff(installed, candidate, APPEND)
    current_replay = replay_store.replay_code(installed)
    copied_replay = replay_store.replay_code(candidate)
    recorded_code = b151.get("code", {}).get("files", {})
    pinned_source_drift = []
    for name in code:
        sha = manifest.code_hash(installed, name)
        if name not in recorded_code or recorded_code[name] != sha:
            pinned_source_drift.append(name)
    pin_matches = bool(round_state.get("code") and round_state["code"] == b151.get("code", {}).get("fingerprint")
                       and not pinned_source_drift)
    code_triggers_round = at.fingerprint(installed, code) != at.fingerprint(candidate, code)
    full_before = replay_store.full_due(replay, now, current_replay)
    full_after = replay_store.full_due(replay, now, copied_replay)
    result = {"manifest": pin.name if pin else None, "matches_last_round": pin_matches,
              "round_files_different_from_manifest": pinned_source_drift,
              "round_recipe_changed": code_triggers_round if not trigger_changes else None,
              "round_code_edits": round_edits, "trigger_logic_changes": trigger_changes,
              "full_replay_due_before_copy": full_before, "full_replay_due_after_copy": full_after,
              "consumer_edits": diff(installed, candidate, scheduler.CONSUMERS),
              "newest_replay_code": copied_replay,
              "calendar_month_and_other_inputs": "Monthly safety and legitimate data, calibration and runtime triggers still apply."}
    result["replay"] = scope(train / replay_store.HOME, replay_edits,
                             {key: replay.get(key) for key in ("reused", "replayed", "full", "table")},
                             not diff(installed, candidate, replay_store.TRADE_CODE))
    result["outcomes"] = scope(train / outcomes.HOME, outcome_edits,
                               {key: outcomes_status.get(key) for key in ("reused", "replayed", "window")}, not outcome_edits)
    result["append_dependencies_changed"] = append_edits
    result["append_units"] = len(outcomes.published(train))
    result["new_replay_dependency"] = full_after and not full_before
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installed", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    report = run(args.installed, args.candidate)
    print(json.dumps(report, indent=2))
    return int(bool(report["new_replay_dependency"] or report["trigger_logic_changes"] or
                    report["round_recipe_changed"] or report["append_dependencies_changed"]))


if __name__ == "__main__":
    raise SystemExit(main())
