"""CPU-only Compass round orchestration and its durable paper hand-off."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait
from copy import copy
from datetime import datetime, timedelta
import hashlib
import inspect
import json
from functools import partial
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile
import threading
import time

from engine.core.state import atomic_output, atomic_write, durable_replace
from engine.learning import comparison_costs, compass_producer_inputs, compass_publication, manifest


HOME = Path("logs/training/compass")
PHASES = ("train", "validation", "evaluation")
TEACHING = "teaching.json"   # whether the fit finds a planted edge (engine/learning/teaching.py)
LESSONS = "lessons.json"   # what the old years taught beside the model (engine/learning/lessons.py)
REQUIRED_RECEIPTS = ("round.json", "ranking.json", "primary.json", "inputs.json", "exit-recipes.json", "fit-history.json",
                     LESSONS, compass_publication.RECEIPT,
                     "outcome-publications.json", "heldout-decisions.jsonl.gz")
REFIT, REFIT_RECEIPT = "refit-policy.json", "refit.json"   # the winner after it learned up to today, and how that went
PRODUCER_RECEIPTS = (compass_producer_inputs.RECEIPT, "outcome-replay.json")
PAPER_FIELDS = ("round_id", "completed_ms", "account_id", "account")
PAPER_FILES = ("pending-paper.json", "paper.json", REFIT, REFIT_RECEIPT)
PENDING_FIELDS = ("round_id", "completed_ms", "policy", "signal_recipe", "exit_recipes", "position_limit")


def directory(root, round_id):
    if not isinstance(round_id, str) or not re.fullmatch(r"[a-f0-9]{32}", round_id):
        raise ValueError("invalid Compass round identity")
    return Path(root) / HOME / round_id


class InputsChanged(ValueError):
    """What this round reads is not what it was when it began. It can never go on: the job lets go of it, and the next look begins a new one."""


class IdeasLost(InputsChanged):
    """What discovery gave this round can not be read or written: the round after it goes without discovery."""


def read(path):
    try:
        result = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise ValueError(f"damaged Compass receipt {path.name}: {error}") from error
    if not isinstance(result, dict):
        raise ValueError(f"invalid Compass receipt {path.name}")
    return result


def write_once(path, body):
    """The scheduler's existing training lock serializes writers and recovery."""
    data = json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":"))
    original = read(path)
    if original is None:
        atomic_write(path, (data + "\n").encode("utf-8"))
    elif data != json.dumps(original, sort_keys=True, allow_nan=False, separators=(",", ":")):
        raise ValueError(f"Compass receipt {path.name} changed after it was frozen")


def archive_cutoff(receipt):
    raw = receipt.get("data_cutoff")
    parsed = datetime.fromisoformat(raw) if isinstance(raw, str) else None
    if (receipt.get("status") != "ready" or parsed is None or parsed.utcoffset() != timedelta()
            or type(receipt.get("data_cutoff_ms")) is not int or int(parsed.timestamp() * 1000) != receipt["data_cutoff_ms"]):
        raise ValueError("Compass archive receipt needs an exact exclusive UTC cutoff")
    return receipt["data_cutoff_ms"]


def call_archive_preparer(prepare, /, *args, progress=None, before_archives=None, **kwargs):
    """Pass optional hooks supported by the archive preparer."""
    for name, value in (("progress", progress), ("before_archives", before_archives)):
        if value is not None:
            try:
                inspect.signature(prepare).bind_partial(**{name: value})
            except (TypeError, ValueError):
                continue
            kwargs[name] = value
    return prepare(*args, **kwargs)


def prepare_inputs(root, now, *, allow_download, check, progress=None, before_archives=None):
    if before_archives is not None:
        before_archives()
    from engine.learning.compass_inputs import prepare_compass_inputs

    return call_archive_preparer(prepare_compass_inputs, now=now, data_root=root / "data",
                                 allow_download=allow_download, check=check, progress=progress)


def verify_inputs(root, receipt):
    from engine.learning.compass_inputs import verify_compass_inputs

    if not verify_compass_inputs(receipt, data_root=root / "data"):
        raise RuntimeError("the frozen monthly archives or listing window changed; the original snapshot is required")


def readmit_inputs(root, receipt, *, before_archives=None):
    from engine.learning import compass_windows
    from engine.learning.compass_inputs import revalidate_compass_inputs

    if before_archives is not None:
        before_archives()
    archives = revalidate_compass_inputs(receipt, data_root=root / "data")
    if archives is None:
        raise compass_windows.Deferred("a file or listing date of the monthly intake changed before the freeze; the next try reads them again")
    return {**receipt, "archives": archives}


def staged_inputs(folder):
    """The outcome plan is written only after all producer input paths have been staged."""
    return (folder / compass_publication.RECEIPT).is_file()


def exam_policy(folder):
    """The tested policy chosen by the saved exam, including the final tested snapshot of a winning B."""
    from engine.learning import best_model, fit_history, paired_exam

    policy, report = read(folder / "policy.json"), read(folder / "report.json") or {}
    exam = report.get("exam") or {}
    if best_model.can_replace(report) and exam.get("paired", {}).get("selection", {}).get("winner") == "B":
        policy = read(folder / paired_exam.POLICY)
        if not policy or policy["model_version"] != exam["paired"]["selected_version"]:
            raise ValueError("the adaptive winner's tested policy is missing or changed")
        return policy
    return fit_history.without_lessons(policy) if (exam.get("lessons") or {}).get("used") is False else policy


def demo_policy(folder):
    """What the round's Demo account runs: the winner after it learned up to today, else the model of the exam."""
    return read(folder / REFIT) or exam_policy(folder)


def learn_to_today(root, folder, report, old_rows, ranked, archive_ms, costs, *, cpus, stage, check):
    """The model for Demo once more on all data up to today: after a passed exam the new one; else the best model so far, when
    its own exam said that learning on helps. The exam's result stays that of the exam's model. When it fails the reason is kept
    and the model of this round's exam goes to Demo as it is: the round never stops on it."""
    from engine.learning import auto_train, best_model, fit_history

    exam = report.get("exam") or {}
    best = best_model.read(root)
    winner = best_model.can_replace(report)
    if winner and "paired" in exam:
        return   # publish the version actually tested, without repricing its lessons
    teacher = folder if winner else (
        folder.parent / best["round_id"] if best.get("learn_on") and "verdict" in exam.get("arms", {}).get("best", {}) else None)
    if teacher is None or read(folder / REFIT_RECEIPT) is not None:
        return
    stage("teach the winner everything up to today")
    try:
        new = read(folder / REFIT) or fit_history.refit(root, exam_policy(teacher), old_rows, ranked, archive_ms, costs,
                                                        round_id=folder.name, cpus=cpus, check=check)
        if report.get("research") and not new.get("research"):
            new = fit_history.for_research(new)
        write_once(folder / REFIT, new)
        said = {"status": "done", "model_version": new["model_version"], "fit_rows": new["fit_rows"], "through": new["history"]["through"],
                **({} if teacher == folder else {"model_of_round": teacher.name})}
    except (auto_train.Paused, auto_train.Interrupted):
        raise
    except Exception as error:   # noqa: BLE001  whatever it is, the exam's own model is there
        said = {"status": "failed", "reason": f"{type(error).__name__}: {error}"[:300]}
        print(f"The winner could not learn up to today; Demo gets the model of the exam. {said['reason']}", flush=True)
    write_once(folder / REFIT_RECEIPT, said)


def history_binding(path, saved, recipe, deadline):
    from engine.learning import compass_windows

    span, parts = saved.get("span"), saved.get("parts")
    if (not isinstance(span, list) or len(span) != 2 or any(type(ms) is not int for ms in span)
            or not span[0] < span[1] == deadline or saved.get("recipe") != recipe or not isinstance(parts, dict) or not parts):
        raise compass_windows.Deferred(f"{path.name} differs from the frozen history deadline, recipe or part selection.")
    for name, sha in parts.items():
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise compass_windows.Deferred(f"{path.name} has no valid history digest for {name}.")
    for field, kind in (("half_life_days", int), ("coins", dict), ("actions", list), ("targets", dict),
                        ("left_out", dict), ("trades", dict)):
        if type(saved.get(field)) is not kind:
            raise compass_windows.Deferred(f"{path.name} has missing or invalid {field}.")
    if any(type(count) is not int or count < 0 for count in saved["trades"].values()):
        raise compass_windows.Deferred(f"{path.name} has invalid trade counts.")
    return {"sha256": manifest.digest({"round_id": path.parent.name, "receipt": path.name, "selection": saved})}


def read_history(path, recipe, deadline, *, saved_for):
    """Check the original complete selection before any part restoration or saved work."""
    from engine.learning import compass_windows

    pin = path.with_suffix(".binding.json")
    try:
        saved = read(path)
        if saved is not None:
            expected = history_binding(path, saved, recipe, deadline)
            if read(pin) != expected:
                raise compass_windows.Deferred(f"{pin.name} is missing or does not bind {path.name}.")
        elif saved_for is not None:
            raise compass_windows.Deferred(f"{path.name} is missing for {saved_for}.")
    except compass_windows.Deferred:
        raise
    except (OSError, ValueError, RecursionError) as error:
        raise compass_windows.Deferred(f"{path.name}: {error}") from error
    return saved


def prepare_history(path, recipe, deadline, prepare, *, saved_for):
    """Freeze a new selection, or restore only the parts of a verified one."""
    from engine.learning import compass_windows

    saved = read_history(path, recipe, deadline, saved_for=saved_for)
    prepared = prepare(frozen=saved)
    if saved is not None:
        return saved
    binding = history_binding(path, prepared, recipe, deadline)
    pin = path.with_suffix(".binding.json")
    try:
        # A retry between writes must select the same history to finish the receipt.
        write_once(pin, binding)
        write_once(path, prepared)
    except (OSError, ValueError, RecursionError) as error:
        raise compass_windows.Deferred(f"{path.name}: {error}") from error
    return prepared


def learn_on(root, folder, history, old_rows, ranked, fixed, obey, window, *, parts, cpus, check, **limits):
    """The last months of the exam once more, by a twin that learns on: before every month the same recipe on all that was known by
    then, lessons too. Beside it the fixed model on the same months. It never decides which model is the best."""
    from engine.decisions import strategy_selector
    from engine.learning import compass_exam, fit_history, holdout

    months = fit_history.months(*window)
    models = {month: strategy_selector.load_round(policy) for month, policy in taught_monthly(
        root, folder, history, old_rows, ranked, fixed, obey, months, "learn-on", cpus=cpus, check=check).items()}
    with open(os.devnull, "wb") as out:
        exam = compass_exam.Exam(parts(), window, models, reference=strategy_selector.load_round(fixed), best={}, out=out, check=check, **limits)
    return compass_exam.learned_on(exam, months)


def taught_monthly(root, folder, history, old_rows, ranked, fixed, obey, months, name, *, cpus, check):
    """{month: policy}: the fixed model's recipe on all that was known before each month. Each one is saved once."""
    from engine.learning import fit_history, holdout

    if not months:
        return {}
    policies = {month: folder / f"{name}-{month}.json" for month in months}
    until = holdout._ms(months[-1])
    path = folder / f"{name}-history.json"
    saved_for = next((policy.name for policy in policies.values() if policy.exists()), None)

    def prepare(*, frozen):
        if frozen is None:
            return fit_history.later(root, old_rows, ranked, until, cpus=cpus, check=check)
        return fit_history.prepare(root, None, None, None, frozen=frozen, cpus=cpus, check=check)

    later = prepare_history(path, old_rows["recipe"], until, prepare, saved_for=saved_for)
    train = root / "logs" / "training"
    history = ({**history, **later} if history["home"] == train
               else fit_history.opened(later, train, history["costs"], fixed["actions"], holdout._ms(holdout._month(holdout._index(months[-1]) + 1)),
                                        fit_history.filters_in(fixed)))
    models = {}
    for month, path in policies.items():
        check()
        first = holdout._ms(month)
        if (policy := read(path)) is None:
            policy = fit_history.teach_month(history, fixed, folder.name, first, obey=obey)
            write_once(path, policy)
        models[month] = policy
    return models


def research_accounts(root, folder, history, old_rows, ranked, fixed, window, *, parts, cpus, check, source, **limits):
    """The exam months once more with two $1,000 accounts: A, the round's model, and B, taught again before every later month."""
    from engine.decisions import strategy_selector
    from engine.learning import auto_train, compass_exam, compass_report, fit_history, research_accounts as accounts
    from engine.market import extra_inputs

    months = fit_history.months(*window)
    try:
        policies = {months[0]: fixed, **taught_monthly(root, folder, history, old_rows, ranked, fixed, bool(fixed["exit_findings"]), months[1:],
                                                       "account-b", cpus=cpus, check=check)}
        with open(os.devnull, "wb") as out:
            exam = compass_exam.Exam(parts(), window, {month: strategy_selector.load_round(policy) for month, policy in policies.items()},
                                     reference=strategy_selector.load_round(fixed), best={}, out=out, check=check, **limits)
        frozen, files = exam.against("model", "reference"), {}

        def funding(coin):
            if coin not in files:
                files[coin] = extra_inputs.funding(source.data, coin)
            return files[coin]

        chance = compass_report.performance(*exam._performed(frozen), clock=frozen.get("clock"))["paired_net_delta_bps"]
        return accounts.report(window, fixed, frozen, policies, source.calibration, funding, chance)
    except (auto_train.Paused, auto_train.Interrupted, MemoryError, OSError):   # the round tries again; finished months are kept
        raise
    except Exception as error:   # noqa: BLE001  the round's own exam stands without the two accounts
        if isinstance(error.__cause__, OSError):   # a disk fault that read_history or prepare_history says in its own words
            raise
        return accounts.unavailable(window, fixed, f"{type(error).__name__}: {error}"[:300])


def completed(folder, *, for_paper=False):
    from engine.decisions import round_decision
    from engine.learning import paired_preparation, strategy_choices

    record = read(folder / "completed.json")
    if record is None:
        return None
    if record.get("engine"):
        from engine.learning import engine_round

        return engine_round.completed(folder)
    inputs = read(folder / "inputs.json") or {}
    report = read(folder / "report.json") or {}
    choices = read(folder / strategy_choices.RECEIPT) or {}
    round_inputs = read(folder / "round.json") or {}
    simulation = any(comparison_costs.is_simulation(doc) for doc in (record, choices, round_inputs, inputs, report))
    pending_path = folder / "pending-paper.json"
    if simulation:
        if for_paper:
            return None
        seal = read(folder / paired_preparation.SCOPE) or {}
        exam = report.get("exam") or {}
        paired = exam.get("paired") or {}
        teaching = read(folder / TEACHING) or {}
        needed = {*REQUIRED_RECEIPTS, strategy_choices.RECEIPT, TEACHING, paired_preparation.SCOPE}
        if (any(doc.get("paired_mode") != comparison_costs.MODE for doc in (record, choices, round_inputs, inputs, report, seal))
                or paired.get("mode") != comparison_costs.MODE
                or paired.get("promotion_eligible") is not False
                or (exam.get("verdict") or {}).get("replaces") is not False
                or (paired.get("selection") or {}).get("winner") is not None
                or comparison_costs.PIN not in (inputs.get("paired_source") or {})
                or paired.get("source") != inputs["paired_source"] or report.get("paired_source") != inputs["paired_source"]
                or report.get("paired_scope") != inputs.get("paired_scope") or inputs.get("paired_scope") != manifest.digest(seal)
                or teaching.get("passed") is not True or manifest.digest(teaching) != inputs.get("paired_teaching")
                or report.get("paired_teaching") != inputs["paired_teaching"]
                or not needed <= record["required_sha256"].keys()
                or "pending_sha256" in record or "paper_receipt" in report or "paper_account_id" in report
                or any((folder / name).exists() for name in PAPER_FILES)):
            raise ValueError("Compass simulation completion and its pinned receipts disagree")
    pending = None if simulation else read(pending_path)
    if (record.get("schema") != 1 or record.get("round_id") != folder.name
            or record["report_sha256"] != manifest.sha256(folder / "report.json")
            or record["policy_sha256"] != manifest.sha256(folder / "policy.json")
            or record.get("refit_sha256") != (manifest.sha256(folder / REFIT) if (folder / REFIT).exists() else None)
            or not {"round.json", "inputs.json", "outcome-publications.json"} <= record["required_sha256"].keys()
            or (inputs.get("paired_scope") is not None and paired_preparation.SCOPE not in record["required_sha256"])
            or record["required_sha256"] != {name: manifest.sha256(folder / name) for name in record["required_sha256"]}
            or ("producer_sha256" not in record and ((folder / "producer-data").exists()
                or any((folder / name).exists() for name in PRODUCER_RECEIPTS)))
            or ("producer_sha256" in record
                and record["producer_sha256"] != {name: manifest.sha256(folder / name) for name in PRODUCER_RECEIPTS})
            or ("position_shadow_sha256" in record
                and record["position_shadow_sha256"] != manifest.sha256(folder / "position-shadow.json"))
            or ("exit_shadow_sha256" in record
                and record["exit_shadow_sha256"] != manifest.sha256(folder / "exit-shadow.json"))
            or (pending is not None and any(pending.get(key) != read(folder / name) for key, name in (
                ("position_shadow", "position-shadow.json"), ("exit_shadow", "exit-shadow.json"))))
            or (not simulation and record.get("no_demo", False) is round_decision.can_trade(demo_policy(folder)))
            or (pending is not None and (record.get("pending_sha256") != manifest.sha256(pending_path)
                                        or pending.get("round_id") != folder.name
                                        or record["completed_ms"] != pending.get("completed_ms")
                                        or pending.get("policy") != demo_policy(folder)))):
        raise ValueError("Compass completion and its pinned receipts disagree")
    from engine.learning import compass_feedback

    compass_feedback.verify_report(folder, report)
    return record


def _verified_paper(root, folder, record):
    from engine.demo import round_accounts

    account = round_accounts.read(round_accounts.manifest_path(root, folder.name))
    paper = {key: account[key] for key in PAPER_FIELDS}
    if paper != read(folder / "paper.json") or account["completed_ms"] != record["completed_ms"]:
        raise ValueError("the Demo account and receipt differ from the completed Compass round")
    if record.get("engine"):
        from engine.learning import engine_round

        policy = (engine_round.earlier(root, folder.name) if account["account"] == f"Engine round {folder.name}"
                  else engine_round.for_demo(folder))
        if account["policy"] != policy:
            raise ValueError("the Demo account differs from the completed engine policy")
        return paper
    pending = {key: account[key] for key in (*PENDING_FIELDS, "position_shadow", "exit_shadow") if key in account or key in PENDING_FIELDS}
    encoded_pending = round_accounts.encoded(pending)
    pending_hashes = {hashlib.sha256(encoded_pending + newline).hexdigest() for newline in (b"\n", b"\r\n")}
    if (record["pending_sha256"] not in pending_hashes
            or round_accounts.encoded(account["policy"]) != round_accounts.encoded(demo_policy(folder))):
        raise ValueError("the Demo account and receipt differ from the completed Compass policy")
    return paper


def verify_paper(root, folder, record):
    """Re-open the immutable account before acknowledging durable completion."""
    if comparison_costs.is_simulation(record):
        return False
    _verified_paper(root, folder, record)
    return True


def _verify_b420_pending(folder, record, round_inputs, archive_inputs, inputs):
    """Bind the legacy inventory to the original completed round and replay."""
    from engine.learning.frozen_round import COPY_NAME

    month = archive_inputs.get("target_month")
    cutoff = archive_cutoff(archive_inputs)
    replay = read(folder / "outcome-replay.json")
    code = round_inputs.get("code")
    copy = round_inputs.get("frozen_copy")
    if (round_inputs.get("compass_id") != folder.name or not isinstance(code, str)
            or not re.fullmatch(r"[a-f0-9]{64}", code) or not isinstance(copy, str) or not COPY_NAME.fullmatch(copy)
            or round_inputs.get("data_cutoff_ms") != record.get("data_cutoff_ms")
            or type(record.get("data_cutoff_ms")) is not int or record["data_cutoff_ms"] < cutoff
            or not isinstance(month, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month)
            or not isinstance(archive_inputs.get("archives"), dict) or not archive_inputs["archives"]
            or inputs.get("cutoff_ms") != cutoff or replay is None
            or replay.get("inputs_sha256") != record["producer_sha256"][compass_producer_inputs.RECEIPT]):
        raise ValueError("the B420 pending producer receipt does not match the completed round")


def publish_pending(root, folder):
    """A disconnected or crashed publication always retries with the original policy and time."""
    record = completed(folder, for_paper=True)
    if record is None:
        return None
    if record.get("engine"):
        from engine.learning import engine_round

        return engine_round.publish(root, folder)
    if record.get("no_demo"):   # legacy Compass with an empty winners list
        return None
    from engine.demo import round_accounts

    path = folder / "pending-paper.json"
    if (pending := read(path)) is not None:
        verify_months(folder)
        round_inputs = read(folder / "round.json")
        inputs = read(folder / compass_producer_inputs.RECEIPT) if "producer_sha256" in record else None
        if "cohort" in round_inputs or round_inputs.get("frozen_copy"):
            ranking_path = folder / "ranking.json"
            ranking = read(ranking_path)
            if (inputs is None or ranking is None or round_inputs.get("cohort") != ranking
                    or inputs.get("ranking_sha256") != manifest.sha256(ranking_path)):
                raise ValueError("the Compass producer receipt differs from the frozen cohort")
            archive_inputs = round_inputs.get("archive_inputs")
            legacy = compass_producer_inputs.b420_pending_pins(ranking)
            if legacy is not None:
                _verify_b420_pending(folder, record, round_inputs, archive_inputs or {}, inputs)
                compass_producer_inputs.require_historical_pins(inputs.get("files"), legacy)
            else:
                frozen, target = compass_producer_inputs.frozen_archives(ranking, archive_inputs, required=True)
                compass_producer_inputs.require_archive_inventory(inputs.get("files"), frozen, target)
        if inputs is not None:
            compass_producer_inputs.stage((root / "data").resolve(), folder.resolve() / "producer-data",
                                          inputs["files"], create=False)
        paper = round_accounts.publish(root, status="completed", **pending)
        if (not paper or any(paper.get(name) != value for name, value in pending.items())
                or paper.get("account_id") != round_accounts._account_id(folder.name)):
            raise RuntimeError("completed Compass round has no verified Demo account")
        receipt = {key: paper[key] for key in PAPER_FIELDS}
        write_once(folder / "paper.json", receipt)
        from engine.learning import best_model

        best_model.settle(root, folder)   # before the pending receipt goes: after a kill this line runs again
        path.unlink()
        return receipt
    return _verified_paper(root, folder, record)


def recover_pending(root):
    for path in sorted((Path(root) / HOME).glob("*/pending-paper.json")):
        if re.fullmatch(r"[a-f0-9]{32}", path.parent.name):
            publish_pending(root, path.parent)


def boundary(windows):
    """The inference contract admits decisions strictly after the fitted model's cutoff."""
    return windows["evaluation"][0] - 1


def prepare_outcomes(root, folder, cutoff_ms, attempt, *, cpus, run, stage, desk_outcomes, cohort=None,
                     archive_inputs=None, calibration=None):
    """Use the existing incremental ranked replay and its verified CPU outcome publisher."""
    from engine.learning import compass_preflight
    from tools import backtest, entry_search, holdout, learning_round, outcomes, rule_test
    from tools.worker_farm import resources
    from workers import second_check

    _require_attempt(root, attempt)
    train, original_data, cohort_arg = folder.parent.parent, (root / "data").resolve(), cohort
    data = folder.resolve() / "producer-data"
    klines = data / "klines"
    stage("rank historical months")
    ranking_path = folder / "ranking.json"
    ranking = cohort if cohort is not None else read(ranking_path)
    if ranking is None:
        ranking = entry_search.round_cohort(root, cutoff_ms)
    frozen, target = compass_producer_inputs.frozen_archives(ranking, archive_inputs)
    write_once(ranking_path, ranking)
    coins = ranking["coins"]
    inputs_path = folder / compass_producer_inputs.RECEIPT
    replay_path = folder / "outcome-replay.json"
    if second_check.pending(root):   # a PC gave a wrong result: what was built from its parts goes before the parts do
        table = (read(replay_path) or {}).get("table")
        for path in (replay_path, folder / "outcome-publications.json", *folder.glob("outcome-????-??.json"),
                     *([train / f"{table}.key"] if table else [])):
            path.unlink(missing_ok=True)
        second_check.drop(root)
    inputs = read(inputs_path)
    replay = read(replay_path)
    fs = rule_test.fs
    if inputs is not None or (folder / fs.FILE).exists():
        costs = fs.pinned(folder)
        if calibration is not None and calibration != costs:
            raise ValueError("The supplied costs differ from this round's pinned copy")
    else:
        costs = calibration if calibration is not None else fs.starter(fs.refresh(train.parent, train), coins)
        if not fs.usable(costs):
            raise ValueError("The round cannot pin incomplete costs")
        write_once(folder / fs.FILE, costs)
    calibration_sha256 = manifest.digest(costs)
    binding = {"cutoff_ms": cutoff_ms, "ranking_sha256": manifest.sha256(ranking_path)}
    if inputs is None:
        if replay is not None or (folder / compass_publication.RECEIPT).exists() or data.exists():
            raise ValueError("the frozen Compass producer input receipt is missing")
        names = compass_producer_inputs.inventory(original_data, coins, cutoff_ms,
                                                  windows=ranking["windows"] if frozen else None)
        names = compass_producer_inputs.admitted_inventory(names, target)
        inputs = {**binding, "files": compass_producer_inputs.pin(original_data, names, historical=frozen),
                  "calibration_sha256": calibration_sha256}
        write_once(inputs_path, inputs)
    elif any(inputs.get(key) != value for key, value in binding.items()):
        raise ValueError("the Compass producer inventory belongs to a different ranking or cutoff")
    if inputs.get("calibration_sha256") != calibration_sha256:
        raise ValueError("the frozen Compass replay calibration differs from its fixed pin")
    inputs_sha256 = manifest.sha256(inputs_path)
    if replay is not None and replay.get("inputs_sha256") != inputs_sha256:
        raise ValueError("the frozen Compass producer input receipt differs from the replay checkpoint")
    if replay is None and ((folder / "outcome-publications.json").exists() or any(folder.glob("outcome-????-??.json"))):
        raise ValueError("the frozen Compass replay receipt is missing")
    pins = inputs.get("files")
    compass_producer_inputs.require_archive_inventory(pins, frozen, target)
    resumed_replay = replay is not None
    stamps = compass_producer_inputs.stage(original_data, data, pins, create=not (resumed_replay or staged_inputs(folder)),
                                          verify_view=resumed_replay)
    plans = compass_publication.plan_months(root, ranking, klines=klines)
    write_once(folder / compass_publication.RECEIPT, plans)

    if replay is None:
        stage("replay the historical market union")
        replay_started = time.perf_counter()
        workers = min(cpus, resources.pool_lead_training_cores() or learning_round.REPLAY_WORKERS)
        compass_producer_inputs.verify(data, pins, stamps)
        if manifest.sha256(inputs_path) != inputs_sha256:
            raise ValueError("the frozen Compass producer input receipt changed before replay")
        (train / rule_test.LEFT_OUT).unlink(missing_ok=True)   # what stands there after a fault is of this run
        try:
            run(sys.executable, "-u", root / "tools" / "rule_test.py", "--binance-dir", klines, "--extra-dir", data,
                "--out-dir", train, "--fixed-calibration", calibration_sha256, "--compass-inputs-sha256", inputs_sha256,
                "--rule", "auto_bodem", "--workers", workers, "--symbols", ",".join(coins), "--check-parity",
                "--round-replay", "reuse", "--round-start", attempt["round_s"], "--ranking", ranking_path)
        except RuntimeError as error:
            left = read(train / rule_test.LEFT_OUT) or {}
            compass_preflight.crashed(error, coins, left.get("coins", ()), left.get("why", {}), left.get("deferred", ()), root)
        compass_producer_inputs.verify(data, pins, stamps)
        report = outcomes.rs.read_status(train)
        name = report.get("table", "")
        if not re.fullmatch(r"trades_[A-Za-z0-9_-]+\.csv\.gz", name):
            raise RuntimeError("Compass replay did not publish an identifiable primary table")
        replay = {"table": name, "sha256": manifest.sha256(train / name), "inputs_sha256": inputs_sha256,
                  "work": {**{key: report[key] for key in ("replayed", "reused", "coins_resumed", "local_backends", "fallback")
                              if key in report}, "seconds": round(time.perf_counter() - replay_started, 3)}}
    table = train / replay["table"]
    if (not re.fullmatch(r"trades_[A-Za-z0-9_-]+\.csv\.gz", table.name) or table.parent != train
            or outcomes.rs.read_status(train).get("table") != table.name or manifest.sha256(table) != replay["sha256"]
            or manifest.sha256(inputs_path) != replay["inputs_sha256"]):
        raise RuntimeError("the verified primary replay changed since the Compass checkpoint")
    rule_test.verify_saved_calibration(train, calibration_sha256)
    if not resumed_replay:
        write_once(replay_path, replay)

    publication_path = folder / "outcome-publications.json"
    previous_publications = read(publication_path) or {}
    if previous_publications:
        verify_months(folder)
    publications, stats = {}, {}
    for month, cohort in sorted(ranking["months"].items()):
        stage(f"verify exit outcomes for {month}")
        checkpoint_path = folder / f"outcome-{month}.json"
        checkpoint = read(checkpoint_path)
        previous = previous_publications.get(month)
        if checkpoint or previous:
            proof = checkpoint["publication"] if checkpoint else previous
            if previous is not None and proof != previous:
                raise ValueError(f"two Compass publication receipts disagree for {month}")
            verify_publication(train, month, cohort, plans[month], proof, {})
            publications[month] = proof
            status = checkpoint["status"] if checkpoint else outcomes._read(train / outcomes.STATUS)
            stats[month] = publication_stats(status, reused=True)
            continue
        ranked = cohort["coins"]
        basis = {"rank_month": holdout._month(holdout._index(month) - 1), "ranked": ranked,
                 "primary_extra": sorted(set(coins) - set(ranked)), "window": [holdout._ms(month)],
                 "exits": compass_publication.round_exits()}
        recovered = _published_month(outcomes, train, month, basis, plans[month], replay, attempt)
        if recovered:
            status, catalog = recovered
            scope = status["scope"]
        else:
            _require_attempt(root, attempt)
            scope = outcomes.bind_scope(train, basis, attempt)
            if scope is None:
                raise RuntimeError(f"replay did not produce the exact ranked scope for {month}")
            stop = threading.Event()
            desktop = None
            # With the Rust exits this PC makes a month in less time than it takes to plan the offer for the other PCs.
            if backtest._rust_exit() is None and (root / "state" / "worker_farm.json").is_file():
                desktop = threading.Thread(target=desk_outcomes, args=(root, stop, scope),
                                           kwargs={"producer_data": data, "inputs_sha256": inputs_sha256,
                                                   "calibration_sha256": calibration_sha256}, daemon=True)
                desktop.start()
            failed = None
            try:
                run(sys.executable, "-u", root / "tools" / "outcomes.py", "--root", root, "--workers", cpus,
                    "--scope-id", scope["id"], "--data-dir", data)
            except Exception as error:   # noqa: BLE001  raised below, unless a wrong PC result explains it
                failed = error
            finally:
                stop.set()
                if desktop is not None:
                    desktop.join(timeout=second_check.TRIES * second_check.LIMIT_S)   # a PC's first check may still run
            if second_check.pending(root):   # once per PC at most: it gets no more work in this round
                return prepare_outcomes(root, folder, cutoff_ms, attempt, cpus=cpus, run=run, stage=stage,
                                        desk_outcomes=desk_outcomes, cohort=cohort_arg, archive_inputs=archive_inputs,
                                        calibration=calibration)
            if isinstance(failed, RuntimeError):
                got = outcomes._read(train / outcomes.STATUS)
                left = got if got.get("scope") == scope else {}
                compass_preflight.crashed(failed, ranked, left.get("left_out", ()), left.get("left_out_reasons", {}),
                                          left.get("deferred", ()), root)
            if failed is not None:
                raise failed
            rule_test.verify_saved_calibration(train, calibration_sha256)
            # Size, time and file number. Every byte is read behind the last month, and at a resume.
            # shortcut: a file changed in place and put back before then, size and time too, is not seen; nothing here writes them.
            compass_producer_inputs.verify_stamps(data, pins, stamps)
            status = outcomes._read(train / outcomes.STATUS)
            catalog = outcomes._catalog(train, status, scope)
            if not catalog:
                raise RuntimeError(f"verified outcome catalog is unavailable for {month}")
            compass_publication.require_coverage(month, plans[month], catalog)
            if (require_outcomes(root, attempt) != table or status.get("primary_data_sha256") != replay["sha256"]
                    or outcomes._read(train / outcomes.STATUS) != status):
                raise RuntimeError(f"verified outcome catalog does not belong to the primary replay for {month}")
        stats[month] = publication_stats(status, reused=bool(recovered))
        proof = {"rank_evidence": cohort["rank_evidence"], "units": {name: pin[3] for name, pin in catalog.items()},
                 "scope_id": scope["id"], "catalog_sha256": status["units_sha256"]}
        write_once(checkpoint_path, {"publication": proof, "status": status})
        publications[month] = proof

    if second_check.pending(root) or second_check.unproven(root):   # the PCs' last work: nothing of theirs stays unchecked
        return prepare_outcomes(root, folder, cutoff_ms, attempt, cpus=cpus, run=run, stage=stage,
                                desk_outcomes=desk_outcomes, cohort=cohort_arg, archive_inputs=archive_inputs,
                                calibration=calibration)

    # Keep the native current-attempt outcome gate usable when the final month was already durable.
    latest = max(publications)
    last = read(folder / f"outcome-{latest}.json")
    status = last["status"] if last else outcomes._read(train / outcomes.STATUS)
    original = status.get("publication_scope", status.get("scope"))
    if status.get("units_sha256") != publications[latest]["catalog_sha256"] or original is None:
        raise RuntimeError("Compass cannot rebind the last verified outcome catalog")
    _require_attempt(root, attempt)
    scope, current = outcomes.load_scope(root), status
    if scope != status["scope"] or status["scope"]["attempt_id"] != attempt["attempt_id"]:
        scope = outcomes.bind_scope(train, original, attempt, reused=original)
        current = {**status, "scope": scope, "publication_scope": original}
    if scope is None or not outcomes._catalog(train, current, scope):
        raise RuntimeError("the verified Compass outcome catalog cannot bind to the current replay")
    # The mutable status may still name an earlier month; restore the durable final proof.
    if outcomes._read(train / outcomes.STATUS) != current:
        atomic_write(train / outcomes.STATUS, json.dumps(current, indent=1))
    if require_outcomes(root, attempt) != table:
        raise RuntimeError("the rebound Compass catalog belongs to a different replay")
    compass_producer_inputs.verify(data, pins, stamps)
    write_once(publication_path, publications)
    return table, {"replay": publication_stats(replay["work"], reused=resumed_replay),
                   "outcomes": {"months": stats, "failed": 0, "replayed": sum(row.get("replayed", 0) for row in stats.values()),
                                "reused": sum(row.get("reused", 0) for row in stats.values())}}


def publication_stats(status, *, reused=False):
    work = {key: status[key] for key in ("seconds", "replayed", "reused", "coins_resumed", "memory", "skipped_rows",
                                       "local_backends", "fallback") if key in status}
    if reused:
        work.update(replayed=0, reused=work.get("replayed", 0) + work.get("reused", 0))
    return work


def verify_months(folder):
    """Check every earlier monthly publication after the final scope replaces the mutable status pointer."""
    ranking = read(folder / "ranking.json")["months"]
    publications = read(folder / "outcome-publications.json")
    plans = read(folder / compass_publication.RECEIPT)
    if not ranking or not publications or not plans or not publications.keys() == ranking.keys() == plans.keys():
        raise RuntimeError("Compass has missing historical outcome months")
    verified = {}
    train = folder.parent.parent
    for month, publication in publications.items():
        verify_publication(train, month, ranking[month], plans[month], publication, verified)


def verify_publication(train, month, cohort, plan, publication, verified):
    if publication["rank_evidence"] != cohort["rank_evidence"] or not publication["units"]:
        raise RuntimeError(f"historical outcome publication does not match the ranked scope for {month}")
    compass_publication.require_coverage(month, plan, publication["units"])
    digest = publication["catalog_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError(f"invalid historical outcome catalog identity for {month}")
    catalog = train / "outcome_store" / f"published-{digest}.json"
    if manifest.sha256(catalog) != digest:
        raise RuntimeError(f"historical outcome catalog changed for {month}")
    body = read(catalog)
    if (body["scope_id"] != publication["scope_id"] or sorted(body["units"]) != sorted(publication["units"])
            or {name: pin[3] for name, pin in body["pins"].items()} != publication["units"]):
        raise RuntimeError(f"historical outcome catalog does not belong to {month}")
    for name, expected in publication["units"].items():
        path = train / name
        if not path.resolve().is_relative_to((train / "outcome_store").resolve()):
            raise ValueError("a historical outcome partition leaves the verified store")
        if name not in verified:
            verified[name] = manifest.sha256(path)
        if verified[name] != expected:
            raise RuntimeError(f"a historical outcome partition changed for {month}")


def require_outcomes(root, attempt):
    from engine.learning import outcomes

    return outcomes.require_round_publication(root, attempt["round_s"], attempt_id=attempt["attempt_id"])


def _require_attempt(root, attempt):
    """Refuse a superseded call before it rewrites a shared outcome pointer (the same test as load_scope)."""
    from engine.learning import outcomes

    job = outcomes._ranked_job(root)
    measurement = (job or {}).get("measurement") or {}
    dispatch = measurement.get("dispatch_id") or measurement.get("log_id") or "manual"
    if job is None or (job.get("state") == "running" and (
            attempt.get("round_s") != measurement.get("resume_id")
            or attempt.get("attempt_id") != f"{dispatch}:{measurement.get('started_s')}")):
        raise RuntimeError("The required outcome publication does not belong to this round attempt")


def _published_month(outcomes, train, month, basis, plan, replay, attempt):
    """A catalog that finished for this month before its receipt was written, kept under its own owner."""
    status = outcomes._read(train / outcomes.STATUS)
    owner = status.get("scope")
    if (not isinstance(owner, dict) or status.get("publication_scope", owner) != owner
            or outcomes._verified_scope(train, {"outcome_scope": owner, "table": replay["table"]}) != owner
            or any(owner.get(key) != value for key, value in basis.items()) or owner["round_s"] != attempt["round_s"]
            or owner["origin"].get("round_s") != attempt["round_s"]
            or status.get("primary_data_sha256") != replay["sha256"]):
        return None
    catalog = outcomes._catalog(train, status, owner)
    try:
        compass_publication.require_coverage(month, plan, catalog or {})
        if any(outcomes._exact_file(train / name) != pin for name, pin in catalog.items()):
            return None
    except (OSError, ValueError, RuntimeError):
        return None   # unproven evidence is never adopted; the producer publishes it again
    return status, catalog


def _verified_batches(reader, batch_size=65_536):
    for batch in reader.iter_batches(batch_size=batch_size):
        batch.validate(full=True)
        yield batch


def _same_parquet(draft, existing, batch_size):
    """Compare verified values across independent Parquet batch boundaries."""
    import numpy as np
    import pyarrow as pa
    from pyarrow import parquet as pq

    try:
        with pq.ParquetFile(draft, page_checksum_verification=True) as staged, pq.ParquetFile(
                existing, page_checksum_verification=True) as current:
            if (not staged.schema_arrow.equals(current.schema_arrow, check_metadata=True)
                    or staged.metadata.num_rows != current.metadata.num_rows):
                return False
            batches = _verified_batches(current, batch_size)
            right = next(batches, None)
            for left in staged.iter_batches(batch_size=batch_size):
                while left.num_rows:
                    if right is None:
                        return False
                    count = min(left.num_rows, right.num_rows)
                    for a, b in zip(left.slice(0, count).columns, right.slice(0, count).columns):
                        if pa.types.is_floating(a.type):
                            if not a.is_null().equals(b.is_null()):
                                return False
                            x, y = a.to_numpy(), b.to_numpy()
                            if (not np.array_equal(x, y, equal_nan=True)
                                    or not np.array_equal(np.signbit(x[x == 0]), np.signbit(y[y == 0]))):
                                return False
                        elif not a.equals(b):
                            return False
                    left = left.slice(count)
                    right = right.slice(count) if count < right.num_rows else next(batches, None)
            return right is None
    except (OSError, ValueError):
        return False


def _stage_primary(folder, table, parquet, primary):
    from engine.learning import train_all_strategies

    # The scheduler's training lock covers the sibling receipts and sidecar publication.
    with tempfile.TemporaryDirectory(prefix=".primary-", dir=parquet.parent) as scratch:
        draft = Path(scratch) / parquet.name
        if train_all_strategies.write_parquet(table, destination=draft) is None:
            raise RuntimeError("verified primary replay has no Parquet decision reader")
        from pyarrow import parquet as pq

        with pq.ParquetFile(draft, page_checksum_verification=True) as reader:
            for _ in _verified_batches(reader):
                pass
        staged_sha = manifest.sha256(draft)
        try:
            existing_sha = manifest.sha256(parquet)
        except FileNotFoundError:
            existing_sha = None
        reuse = existing_sha is not None and (
            existing_sha == staged_sha or _same_parquet(draft, parquet, train_all_strategies.READ_ROWS))
        if manifest.sha256(table) != primary["sha256"]:
            raise ValueError("primary CSV changed during Parquet verification")
        for path in folder.parent.glob("*/primary.json"):
            frozen = read(path)
            if frozen is not None and (frozen.get("table") == table.name or frozen.get("parquet") == parquet.name):
                expected = dict(primary, parquet_sha256=existing_sha)
                if not reuse or frozen != expected:
                    raise ValueError(f"shared primary Parquet conflicts with frozen receipt {path}")
        if reuse:
            return existing_sha
        durable_replace(draft, parquet)
        return staged_sha


def pin_primary(root, folder, table, cutoff_ms):
    from engine.learning import train_all_strategies

    path = folder / "primary.json"
    frozen = read(path)
    parquet = train_all_strategies.parquet_of(table)
    try:
        primary = {"table": table.name, "sha256": manifest.sha256(table), "parquet": parquet.name}
        if frozen is not None:
            primary["parquet_sha256"] = manifest.sha256(parquet)
    except FileNotFoundError as exc:
        if frozen is None:
            raise
        raise ValueError(f"Compass receipt {path.name} changed after it was frozen") from exc
    if frozen is not None and primary != frozen:
        raise ValueError(f"Compass receipt {path.name} changed after it was frozen")

    producer_sha256 = manifest.sha256(folder / compass_producer_inputs.RECEIPT)
    if frozen is None:
        primary["parquet_sha256"] = _stage_primary(folder, table, parquet, primary)
        write_once(path, primary)
    stamp = time.strftime("%Y%m%d-%H%M", time.gmtime(cutoff_ms / 1000)) + "-compass-" + folder.name
    found = table.parent / f"manifest_{stamp}.json"
    b151 = read(found)
    data = folder.resolve() / "producer-data"
    if (b151 is None or b151.get("table") != table.name
            or b151.get("producer_inputs_sha256") != producer_sha256
            or b151.get("tables", {}).get(table.name, {}).get("sha256") != primary["sha256"]
            or b151.get("tables", {}).get(parquet.name, {}).get("sha256") != primary["parquet_sha256"]
            or found.stat().st_mtime_ns < max(table.stat().st_mtime_ns, parquet.stat().st_mtime_ns)):
        receipt = manifest.make(root, table, (), data / "klines", data, stamp)
        receipt["producer_inputs_sha256"] = producer_sha256
        manifest.write(table.parent, receipt)
    return primary


def merge_actions(*rosters):
    actions = {}
    for roster in rosters:
        for spec in roster:
            key = spec["strategy"], spec["settings_id"]
            if key not in actions:
                actions[key] = dict(spec)
            else:
                old = actions[key]
                old["allowed_exits"] = sorted(set(old["allowed_exits"]) | set(spec["allowed_exits"]))
    return list(actions.values())


def latest_round(folder, cutoff_ms):
    candidates = []
    for path in folder.parent.glob("*/completed.json"):
        if path.parent != folder and re.fullmatch(r"[a-f0-9]{32}", path.parent.name):
            record = read(path)
            if record and record["completed_ms"] < cutoff_ms:
                candidates.append((record["completed_ms"], path.parent))
    for _, previous in sorted(candidates, reverse=True):
        if completed(previous, for_paper=True):
            return previous
    return None


class _Part:
    """The frozen source, offering only these coins of one month to the decision replay."""

    def __init__(self, source, phase, month, coins):
        universes = source.frozen["universes"]
        rank = universes[phase][month]
        rank = {**rank, "coins": coins, "listing": {coin: rank["listing"][coin] for coin in coins}}
        self._source, self.frozen = source, {**source.frozen, "universes": {**universes, phase: {month: rank}}}

    def __getattr__(self, name):
        return getattr(self._source, name)


def replay_part(root, table, phase, actions, recipe, part, check):
    from engine.decisions import strategy_selector

    return strategy_selector.round_replay_inputs(root, table, part, phase, actions, recipe=recipe, check=check)


def side_by_side(cpus):
    """How many parts at once: the replay's own core limit and memory rule."""
    from engine.learning import learning_round, rule_test
    from workers import resources

    return rule_test.fit_workers(min(cpus, resources.pool_lead_training_cores() or learning_round.REPLAY_WORKERS), rule_test.free_commit_gb())


def _side(*side):   # in a child process, once
    global _SIDE
    _SIDE = side


def _make_part(path, phase, month, coins, side=None):
    source, replay, check = side or (*_SIDE, lambda: None)
    data = replay(_Part(source, phase, month, coins), check)
    body = pickle.dumps({name: data[name] for name in ("opportunities", "rows", "clock") if name in data}, pickle.HIGHEST_PROTOCOL)
    del data
    atomic_write(path, hashlib.sha256(body).digest() + body)


def read_part(path):
    body = path.read_bytes()
    if hashlib.sha256(memoryview(body)[32:]).digest() != body[:32]:
        path.unlink()   # the next try computes this part again
        raise ValueError(f"a saved replay part is damaged: {path.name}")
    return pickle.loads(memoryview(body)[32:])


def in_children(job, todo, workers, begin, args, check):
    """job(*one) for each of todo, side by side; the results come in the order of todo. A stop or a fault ends the children."""
    with ProcessPoolExecutor(min(workers, len(todo)), initializer=begin, initargs=args) as pool:
        try:
            futures = deque([pool.submit(job, *one) for one in todo])
            while futures:
                while wait([futures[0]], 1).not_done:
                    check()
                check()
                yield futures.popleft().result()
        except BaseException:
            for child in list(pool._processes.values()):
                child.terminate()
            raise


class ReplayPhase:
    """One phase of the decision replay on disk, in parts of a few coins. A whole phase takes about 4 GB in memory, so
    only one is loaded at a time. A finished part is kept for the next try. No part reads another, so workers can make
    them side by side; they are always read back in the one order."""

    COINS = 10

    def __init__(self, folder, pin, source, phase, replay, check, workers=1, window=None):
        from engine.learning import holdout

        self.paths, todo = [], []
        folder.mkdir(exist_ok=True)
        for month, rank in sorted(source.frozen["universes"][phase].items()):
            if window and not (window[0] < holdout._ms(holdout._month(holdout._index(month) + 1)) and holdout._ms(month) < window[1]):
                continue
            listed = sorted(rank["listing"])
            for i in range(0, len(listed), self.COINS):
                check()
                coins = listed[i:i + self.COINS]
                path = folder / f"{manifest.digest([pin, phase, month, coins])}.pickle"
                if not path.is_file():
                    todo.append((path, phase, month, coins))
                self.paths.append(path)
        if min(workers, len(todo)) < 2:
            for part in todo:
                check()
                _make_part(*part, (source, replay, check))
            return
        for _ in in_children(_make_part, todo, workers, _side, (source, replay), check):
            pass   # after a stop finished parts stay for the next try, a half one is never named

    def __iter__(self):   # every loop reads them again
        return map(read_part, self.paths)

    def rows(self):
        return (row for part in self for row in part["rows"])


def run(root, folder, resume, attempt, *, cpus, run, stage, check, clock, desk_outcomes):
    """Freeze, tune, fit once, score, and commit all required round results."""
    from engine.decisions import executable, round_decision, strategy_selector
    from engine.demo import fill_sim, round_accounts
    from engine.learning import best_model, compass_report, compass_windows, entry_search, lessons, paired_exam
    from engine.learning import compass_feedback, entry_study, evidence, fit_history, learning_round, paired_preparation, strategy_choices, teaching
    from tools.worker_farm import resources
    from engine.strategies.compass_signals import VERSION

    from engine.learning import backtest, compass_compute

    for name, there in (("replay_prefilter.dll", backtest._rust_prefilter()), ("compass_compute.dll", compass_compute._library())):
        if there is None:
            print(f"{name} is not here or not the approved one: Python does its work, slower, with the same results.", flush=True)
    cutoff_ms, archive_ms = resume["data_cutoff_ms"], archive_cutoff(resume["archive_inputs"])
    cohort = resume.get("cohort")
    registry = {name: spec for name, spec in strategy_choices.registry(resume.get("strategies")).items()
                if name not in strategy_choices.NOT_TAUGHT}
    round_receipt = {key: resume[key] for key in ("compass_id", "id", "code", "frozen_copy", "data_cutoff_ms", "archive_inputs",
                                                  "strategies")}
    simulation = resume.get("paired_mode") == comparison_costs.MODE
    research = resume.get("research") is True   # no strict paired evidence on this desk: measured and estimated costs, never the best model
    if research:
        round_receipt["research"] = True
    if simulation:
        round_receipt["paired_mode"] = comparison_costs.MODE
    if "cohort" in resume or resume["frozen_copy"] is not None:
        if not isinstance(cohort, dict) or not {"coins", "months", "windows"} <= cohort.keys():
            raise ValueError("invalid pinned Compass cohort")
        compass_producer_inputs.historical_pins(cohort, required=True)
        round_receipt["cohort"] = cohort
    frozen = read(folder / "inputs.json")
    paired_window = compass_windows.fixed(cohort["windows"]["evaluation"]) if cohort is not None else None
    paired_required = not research and paired_window is not None and paired_exam.required(paired_window)
    seal = None
    if simulation or paired_required or (folder / paired_preparation.SCOPE).exists() or (frozen or {}).get("paired_scope"):
        stage("verify paired scope and evidence")
        seal, paired_best, calibration, everything = paired_preparation.prepare(root, folder, resume, check)
        if not paired_required or cohort["windows"] != seal["windows"]:
            raise compass_windows.Deferred("The archive calendar differs from the sealed paired exam window.")
        paired_source, membership = paired_preparation.admit(root, seal, cohort, check, frozen=frozen)
    write_once(folder / "round.json", round_receipt)

    policy_path = folder / "policy.json"

    def teaching_works(actions, *, train, parts, deadline, costs, scope=None):
        """Require a passing check on the exact sample and fit basis of this round."""
        if len(parts) < teaching.FEWEST:
            raise compass_windows.Deferred(
                f"Teaching needs at least {teaching.FEWEST} verified parts; this round selected {len(parts)}.")
        path = folder / TEACHING
        basis = manifest.digest({"round_id": folder.name, "code": resume["code"], "parts": parts, "actions": actions,
                                 "deadline_ms": deadline, "calibration": costs, "fit_recipe": fit_history.RECIPE,
                                 "paired_scope": scope})
        binding = {"basis": basis, **({"paired_scope": scope} if scope else {})}
        got = read(path)
        if scope is not None and frozen is not None and (got is None or manifest.digest(got) != frozen.get("paired_teaching")):
            raise compass_windows.Deferred("The frozen paired teaching verdict is missing or changed.")
        if got is None:
            if policy_path.exists():
                raise compass_windows.Deferred("The saved policy has no teaching verdict.")
            stage("test whether the teaching works")
            got = {**teaching.ask(train, parts, costs, actions, deadline, check), **binding}
            write_once(path, got)
        else:
            if any(got.get(key) != expected for key, expected in binding.items()):
                raise compass_windows.Deferred("The saved teaching verdict differs from this round's teaching basis.")
            if got["passed"] is True:
                stage("verify saved teaching evidence")
                for name, sha in parts.items():
                    check()
                    try:
                        paired_preparation.verify_bytes(train / name, sha, check, part=True)
                    except (OSError, paired_exam.Gap) as error:
                        raise compass_windows.Deferred(f"Saved teaching evidence: {error}") from error
        if got["passed"] is not True:
            raise teaching.Fails(got["said"])
        return manifest.digest(got)

    if seal:
        paired_scope = manifest.digest(seal)
        selected = {name: seal["history"]["parts"][name] for name in seal["teaching_parts"]}
        teaching_digest = teaching_works(everything, train=root / paired_preparation.PRE_EXAM, parts=selected,
                                         deadline=seal["learning_end"], costs=calibration, scope=paired_scope)
    else:
        everything = strategy_selector.round_actions({name: spec.baseline() for name, spec in registry.items()})
    table, work = prepare_outcomes(root, folder, archive_ms, attempt, cpus=cpus, run=run, stage=stage,
                                   desk_outcomes=desk_outcomes, cohort=cohort, archive_inputs=resume["archive_inputs"],
                                   **({"calibration": calibration} if seal else {}))
    stage("pin causal decision inputs")
    primary = pin_primary(root, folder, table, cutoff_ms)
    verify_months(folder)
    ranking = read(folder / "ranking.json")
    publications = read(folder / "outcome-publications.json")
    producer_inputs = read(folder / compass_producer_inputs.RECEIPT)
    replay = read(folder / "outcome-replay.json")
    if (replay is None) != (producer_inputs is None) or (
            replay is not None and replay["inputs_sha256"] != manifest.sha256(folder / compass_producer_inputs.RECEIPT)):
        raise ValueError("the Compass producer input receipt changed after replay")
    if cohort is not None and (ranking != cohort or producer_inputs is None
                               or producer_inputs.get("ranking_sha256") != manifest.sha256(folder / "ranking.json")):
        raise ValueError("the Compass producer receipt differs from the frozen cohort")
    recipe = (seal["signal_recipe"] if seal else frozen["signal_recipe"] if frozen
              else {**strategy_selector.signal_recipe(), "entry_contract": VERSION})
    source = entry_search.tuning_source(root, archive_ms, windows=ranking["windows"], check=check,
                                        decision_clock=bool(recipe.get("entry_contract")),
                                        **({"compass_windows": True} if cohort is not None else {}),
                                        **({"data_dir": folder / "producer-data"} if producer_inputs else {}),
                                        **({"pins": frozen["pins"], "exit_pins": frozen.get("exit_pins")} if frozen else {
                                            "left_out": entry_search._left_out(ranking["months"]),
                                            "catalog_ids": [proof["catalog_sha256"] for proof in publications.values()]}))
    windows = {phase: list(source.windows[phase]) for phase in PHASES}
    if cohort is not None and windows != ranking["windows"]:
        raise ValueError("the tuning source changed the pinned Compass windows")
    if recipe.get("entry_contract") and isinstance(source, entry_search._TuningSource):
        ranked = {month: rank for phase in source.frozen["universes"].values() for month, rank in phase.items()}
        if ranked != ranking["months"]:
            raise ValueError("the decision clock changed the pinned Compass monthly cohorts")
    fit_cutoff = boundary(windows)
    if seal:
        cap, cap_source = seal["cap"]["limit"], seal["cap"]["source"]
        if manifest.digest(source.calibration) != manifest.digest(calibration):
            raise compass_windows.Deferred("The ordinary replay differs from the verified seed calibration.")
    else:
        cap, cap_source = ((frozen["position_limit"], frozen["position_limit_source"]) if frozen
                           else executable.live_max_positions(root))
    previous_round = None if simulation else latest_round(folder, cutoff_ms)
    previous_report = read(previous_round / "report.json") if previous_round else {}
    inputs = {"round_id": folder.name, "data_cutoff_ms": cutoff_ms, "archive_cutoff_ms": archive_ms,
              "archive_month": resume["archive_inputs"].get("target_month"), "fit_cutoff_ms": fit_cutoff,
              "prior_round_id": previous_round.name if previous_round else None,
              "windows": windows, "pins": source.pins, "primary": primary, "signal_recipe": recipe,
              "exit_pins": source.exit_pins,
              "position_limit": cap, "position_limit_source": cap_source, "code": resume["code"], **({"research": True} if research else {})}
    first = compass_windows.fixed(windows["evaluation"])
    if seal:
        inputs.update(paired_scope=paired_scope, paired_teaching=teaching_digest, paired_source=paired_source)
        if simulation:
            inputs["paired_mode"] = comparison_costs.MODE
        else:
            inputs["paired_incumbent"] = seal["incumbent"]
    elif frozen is not None:
        inputs.update({key: frozen[key] for key in ("paired_source", "paired_incumbent") if key in frozen})
    write_once(folder / "inputs.json", inputs)
    holdout = (tuple(windows["evaluation"]),)

    stage("learn from the old years")
    history_path = folder / fit_history.RECEIPT
    if seal:
        old_rows = seal["history"]
        write_once(history_path, old_rows)
    else:
        deadline = compass_windows.learning_end(windows)
        saved_for = next((name for name in (TEACHING, "exit-recipes.json", LESSONS, policy_path.name, "report.json", REFIT,
                                            REFIT_RECEIPT, "pending-paper.json") if (folder / name).exists()), None)
        prepare = partial(fit_history.prepare, root, windows, holdout, recipe, check=check,
                          cpus=min(cpus, resources.pool_lead_training_cores() or learning_round.REPLAY_WORKERS))
        old_rows = prepare_history(history_path, recipe, deadline, prepare, saved_for=saved_for)
        selected = teaching.at_hand(old_rows["parts"], fit_history.holdout._day(deadline)[:7])
        teaching_digest = teaching_works(everything, train=root / "logs" / "training", parts=selected,
                                         deadline=deadline, costs=source.calibration)
    # Every strategy with enough trades in all the learning years together, with the engine's own setting and its own exit.
    trades = old_rows["trades"]
    listed = {name: spec.baseline() for name, spec in registry.items() if trades.get(name, 0) >= entry_study.SCREENING_TRADES}
    if not listed:
        raise RuntimeError("no strategy has enough trades in the learning years")
    taught = {name: {"old_trades": trades.get(name, 0), "in_the_model": name in listed,
                     **({} if name in listed else {"why_not": strategy_choices.NOT_TAUGHT.get(name) or
                        f"fewer than {entry_study.SCREENING_TRADES} trades in the learning years"})}
              for name in (*registry, *(name for name in resume["strategies"] if name in strategy_choices.NOT_TAUGHT))}
    # The winners list may choose the other saved exit too. The strict paired scope pins each strategy's own exit only.
    actions = strategy_selector.round_actions(listed, None if seal else {name: registry[name].exits for name in listed})
    recipes_path = folder / "exit-recipes.json"
    exit_recipes = read(recipes_path)
    if seal:
        if actions != seal["actions"]:
            raise ValueError("the fit action roster differs from the paired scope")
        exit_recipes = {key: seal["recipes"][key] for spec in actions for key in spec["allowed_exits"]}
        write_once(recipes_path, exit_recipes)
    elif exit_recipes is None:
        exit_recipes = strategy_selector.exit_recipes({exit_name for spec in actions for exit_name in spec["allowed_exits"]})
        write_once(recipes_path, exit_recipes)
    history_home = root / (paired_preparation.PRE_EXAM if seal else Path("logs/training"))
    history = fit_history.opened(old_rows, history_home, source.calibration, actions, windows["evaluation"][1],
                                 lessons.filters_of({name: registry[name] for name in listed}))
    policy = read(policy_path)
    if policy is None:
        stage("fit one CPU LightGBM policy")
        # Old rows carry no costs: they are priced as they are read, with this round's own frozen costs.
        policy, learned = fit_history.taught(history, round_id=folder.name, actions=actions, deadline_ms=old_rows["span"][1],
                                             cutoff_ms=fit_cutoff)
        if research:
            policy = fit_history.for_research(policy)
        write_once(folder / LESSONS, learned)
        write_once(policy_path, policy)
    if (policy.get("lineage") != "lightgbm" or policy.get("round_id") != folder.name or policy.get("cutoff_ms") != fit_cutoff
            or policy.get("actions") != actions):
        raise RuntimeError("Compass fitted policy is missing or mismatched")
    runtime = strategy_selector.load_round(policy)

    stage("score untouched evaluation")
    report_path = folder / "report.json"
    report = read(report_path)
    decisions_path = folder / "heldout-decisions.jsonl.gz"
    if report is None:
        if require_outcomes(root, attempt) != table:
            raise RuntimeError("the verified primary tape changed before held-out evaluation")
        from engine.learning import auto_train, compass_exam

        past = compass_feedback._past_reports(folder, cutoff_ms)
        last = windows["evaluation"][1]
        looks = compass_exam.earlier_looks(past, first)
        if simulation:
            best = {"why": "the paired simulation uses the shared seed"}
            roster = seal["roster"]
        elif seal:
            best = ({**paired_best, "runtime": strategy_selector.load_round(paired_best["policy"])}
                    if paired_best else {"why": "there was no incumbent at the exam boundary"})
            roster = seal["roster"]
        else:
            best = compass_exam.best_so_far(past, recipe, root)
            roster = merge_actions(actions, best["policy"]["actions"] if best.get("policy") else ())
        protected = holdout[1:]

        replay_exam = partial(replay_part, root, table, "evaluation", roster, recipe)

        def parts(window):
            if recipe.get("entry_contract") and "decision_inputs" in getattr(source, "frozen", {}):
                return ReplayPhase(folder / "exam-parts", manifest.digest([inputs, roster]), source, "evaluation",
                                   replay_exam, check, side_by_side(cpus), window)
            part = copy(source)
            part.windows = {**source.windows, "evaluation": window}
            return (replay_exam(part, check),)

        limits = {"check": check, "cutoff_ms": archive_ms, "cap": cap, "protected": protected, "workers": side_by_side(cpus)}
        with atomic_output(decisions_path) as draft, open(draft, "wb") as out:
            exam = compass_exam.Exam(parts(first), first, runtime, reference=actions, best=best, out=out,
                                     twin=strategy_selector.load_round(fit_history.without_lessons(policy))
                                     if policy["exit_findings"] and not (paired_required or research) else None,   # nothing is chosen on the accounts' months
                                     **limits)
        tries = looks["rounds"] + bool(exam.twin)   # the better of two versions is one look more
        judged = policy if exam.judged == "model" else fit_history.without_lessons(policy)
        baseline = exam.against(exam.judged, "reference")
        settled = {tuple(row["action"]): row for row in baseline["settled"]}
        result = compass_report.performance(baseline["cohort"], settled, cap, clock=baseline.get("clock"),
                                            earlier_looks=tries, fresh=looks["fresh"], half_ms=compass_windows.half(first))
        baseline_sha256 = compass_feedback.write_baseline(folder, baseline)
        beside = {**policy["history"], "left_out": old_rows["left_out"]}
        comparison = None
        if cohort is not None and recipe.get("entry_contract"):
            stage("compare frozen entry settings on untouched opportunities")
            comparison = exam.compared(baseline, result, looks, tries)
            if paired_required or research:
                stage("replay paired offline accounts")
            if paired_required:
                paired, winner = paired_exam.sit(root, first, paired_source, policy, best, looks, seal["recipes"], cap,
                                                paired_source["scope"], check, incumbent_named=bool(seal.get("incumbent")),
                                                membership=membership, roster=roster)
                if not simulation and winner and paired["selection"]["winner"] == "B":
                    write_once(folder / paired_exam.POLICY, winner)
                comparison["paired"] = paired
                comparison["verdict"] = best_model.judge_paired(paired)
            else:
                comparison["verdict"] = best_model.judge(comparison, result)
            if research:
                comparison["verdict"] = best_model.barred(comparison["verdict"])
                comparison["paired"] = research_accounts(root, folder, history, old_rows, ranking["months"], policy, first, parts=lambda: parts(first),
                                                         cpus=cpus, source=source, **limits)
            del exam
            if first[1] < last:
                stage("let a twin learn on, month by month")
                try:
                    comparison["learning_on"] = learn_on(
                        root, folder, history, old_rows, ranking["months"], judged, bool(judged["exit_findings"]), (first[1], last),
                        parts=lambda: parts((first[1], last)), cpus=cpus, **limits)
                except (auto_train.Paused, auto_train.Interrupted, MemoryError):
                    raise
                except compass_windows.Deferred as error:
                    comparison["learning_on"] = {"yes": False, "said": f"Learning on could not be tested. {error}"}
                except Exception as error:   # noqa: BLE001  it decides nothing about this round's model, so it never stops the round
                    comparison["learning_on"] = {"yes": False, "said": f"Learning on could not be tested. {type(error).__name__}: {error}"[:300]}
        cost_model_id, cost_rule_id = getattr(source, "cost_model_id", None), getattr(source, "cost_rule_id", None)
        followup = None
        if not simulation:
            stage("settle prior held-out outcomes")
            followup = compass_feedback.settle(root, folder, table, source, {**inputs, "cost_model_id": cost_model_id, "cost_rule_id": cost_rule_id},
                                              actions, protected=protected, check=check)
        completed_ms = int(clock() * 1000)
        old_actions = {old["strategy"]: old for old in previous_report.get("actions", [])}
        report = {**inputs, "status": "completed", "completed_ms": completed_ms, "elapsed_s": completed_ms / 1000 - resume["id"],
                  "cost_rule_id": cost_rule_id, "costs_said": fill_sim.said(fill_sim.load(folder)),
                  "model_version": judged["model_version"], "fit_rows": policy["fit_rows"],
                  "validation_rows": policy["validation_rows"], "actions": actions, "performance": result,
                  "reference_actions": actions, "cost_model_id": cost_model_id,
                  **({"exam": comparison} if comparison is not None else {}),
                  "fit_history": beside, "strategies_learned": taught, "lessons": read(folder / LESSONS),
                  "coins_left_out": entry_search._left_out(ranking["months"]),
                  "coins_stopped_trading": ranking.get("stopped_trading", {}),
                  "evaluation_context": {"start_ms": first[0], "stop_ms": first[1],
                                         "opportunities": result["opportunities"],
                                         "settled_model": result["model"]["trades"],
                                         "settled_reference": result["fixed_reference"]["trades"],
                                         "paired_blocks": result["paired_net_delta_bps"]["blocks"] or 0,
                                         "minimum_blocks": evidence.WEEKS,
                                         "earlier_looks": tries, "fresh": looks["fresh"], "looks": looks["said"]},
                  "changed_strategies": sorted({spec["strategy"] for spec in actions if spec != old_actions.get(spec["strategy"])}
                                               | (old_actions.keys() - listed.keys())),
                  "heldout_source_reused": source.pins["evaluation"] == previous_report.get("pins", {}).get("evaluation"),
                  "applied_exit_findings": [{key: finding[key] for key in ("result_id", "kind", "strategy", "regime", "control_exit")}
                                            for finding in judged["exit_findings"]],
                  "computation": work,
                  "heldout_decisions_sha256": manifest.sha256(decisions_path),
                  "heldout_scoring_sha256": baseline_sha256, "heldout_followup": followup,
                  "next": "The next round learns from the same years and one month more."}
        if comparison is not None:
            report["plain_words"] = compass_exam.plain_words(report)
        best = {}
        if not simulation:
            if round_decision.can_trade(judged):
                report.update(paper_receipt="paper.json", paper_account_id=round_accounts._account_id(folder.name))
            best = ({"demo_account": report["paper_account_id"]} if (comparison or {}).get("verdict", {}).get("replaces")
                    else best_model.read(root))
        report["five_lines"] = best_model.lines(report, best)
        write_once(report_path, report)
        shutil.rmtree(folder / "exam-parts", ignore_errors=True)
    if paired_required and ("paired" not in (report.get("exam") or {}) or report.get("paired_scope") != paired_scope
                            or report.get("paired_teaching") != teaching_digest or report.get("paired_source") != paired_source):
        raise ValueError("the saved report differs from the paired exam seals")
    if comparison_costs.is_simulation(report) != simulation:
        raise ValueError("the saved report differs from the round's original comparison mode")
    if simulation and any((folder / name).exists() for name in PAPER_FILES):
        raise ValueError("the comparison round has unexpected paper publication files")
    if not simulation:
        learn_to_today(root, folder, report, old_rows, ranking["months"], archive_ms, getattr(source, "calibration", None),
                       cpus=cpus, stage=stage, check=check)
    check()
    verify_months(folder)
    if producer_inputs:
        original_data, view = (root / "data").resolve(), folder.resolve() / "producer-data"
        pins = producer_inputs["files"]
        compass_producer_inputs.stage(original_data, view, pins, create=False)
    compass_feedback.verify_report(folder, report)
    if (require_outcomes(root, attempt) != table or primary != pin_primary(root, folder, table, cutoff_ms)
            or report["heldout_decisions_sha256"] != manifest.sha256(decisions_path)):
        raise RuntimeError("a required Compass result changed before completion")
    if not seal:
        history_pin = history_path.with_suffix(".binding.json")
        checked_history = read_history(history_path, recipe, deadline, saved_for=policy_path.name)
        if manifest.digest(checked_history) != manifest.digest(old_rows):
            raise compass_windows.Deferred(f"{history_path.name} changed before round completion.")
    completed_ms = report["completed_ms"]
    record = {"schema": 1, "round_id": folder.name, "completed_ms": completed_ms, "data_cutoff_ms": cutoff_ms,
              "policy_sha256": manifest.sha256(policy_path), "report_sha256": manifest.sha256(report_path),
              "required_sha256": {name: manifest.sha256(folder / name) for name in REQUIRED_RECEIPTS}}
    if simulation:
        record["paired_mode"] = comparison_costs.MODE
        record["required_sha256"][strategy_choices.RECEIPT] = manifest.sha256(folder / strategy_choices.RECEIPT)
    elif not round_decision.can_trade(demo_policy(folder)):
        record["no_demo"] = True
    else:
        pending_path = folder / "pending-paper.json"
        write_once(pending_path, {"round_id": folder.name, "completed_ms": completed_ms, "policy": demo_policy(folder),
                                  "signal_recipe": recipe, "exit_recipes": exit_recipes, "position_limit": cap})
        record["pending_sha256"] = manifest.sha256(pending_path)
    if manifest.digest(read(folder / TEACHING)) != teaching_digest:
        raise ValueError("the teaching verdict changed before round completion")
    record["required_sha256"][TEACHING] = manifest.sha256(folder / TEACHING)
    if not seal:
        record["required_sha256"][history_pin.name] = manifest.sha256(history_pin)
    if seal:
        if manifest.digest(read(folder / paired_preparation.SCOPE)) != paired_scope:
            raise ValueError("the paired scope changed before round completion")
        record["required_sha256"][paired_preparation.SCOPE] = manifest.sha256(folder / paired_preparation.SCOPE)
    if (folder / REFIT).exists():
        record["refit_sha256"] = manifest.sha256(folder / REFIT)
    if (report.get("exam") or {}).get("paired", {}).get("selection", {}).get("winner") == "B":
        record["required_sha256"][paired_exam.POLICY] = manifest.sha256(folder / paired_exam.POLICY)
    if producer_inputs is not None:
        record["producer_sha256"] = {name: manifest.sha256(folder / name) for name in PRODUCER_RECEIPTS}
        if (record["producer_sha256"][compass_producer_inputs.RECEIPT] != replay["inputs_sha256"]
                or read(folder / "outcome-replay.json") != replay):
            raise ValueError("the Compass producer receipts changed before completion")
    write_once(folder / "completed.json", record)
    return record
