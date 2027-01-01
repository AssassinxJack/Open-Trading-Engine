"""Dashboard scheduling for the Compass round.

The dashboard looks once an hour (watch). When a round is due it starts this file as a process of its own (--job),
without a window (its output goes to logs/training/auto_train_console.log), at low priority on
config.TRAIN_THREADS processors. Every job runs the CPU Compass pipeline (compass_job, engine/learning/compass_round.py):
freeze inputs, replay, tune, fit one LightGBM policy, score untouched data, and publish eligible rounds to Demo.
state/auto_train.json says how it stands and the dashboard shows it as a banner.

Due, one is enough:
  new candles   a finished month the candle folder lacks (asked once a day), or candle files newer than the last round
  new code      the files that define the model's inputs or the trainer differ from those of the last finished round
  a week        7 days since the last round
  agent code    only the practice world or the agent's trainer changed: check if the agents are due
Never: switched off (config.AUTO_TRAIN), no downloaded candles, a training running, a bot started under 10 minutes
ago, or within RETRY_S of a failed job. A job that was stopped before it finished (its process ended, say a window
closed by hand) can restart after RETRY_S. Train now bypasses the scheduled retry delay.
Resume: the job keeps its checkpoint in state/auto_train.sqlite3; a job after a stop or an error, under the same code, reason and candles, skips them and goes on; the step that failed runs again. Inside the replay tools/rule_test.py keeps each coin it finished, so
the replay goes on with the coins still missing. The banner and the dashboard's Programs line say how far it got.

It never starts, stops or restarts a bot, never ends a process, never opens settings.json, and changes no order, stop,
exit rule, threshold, leverage, size or risk value. It never changes Live: only the owner's Put on Live does.
shortcut: a job already running goes on when a bot starts; it stays at low priority.
"""
from __future__ import annotations

from contextlib import ExitStack

import argparse
import calendar
import hashlib
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from uuid import uuid4

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402

import config
import runlock
from engine.learning import scheduler_store, training_store
from state import atomic_write, read_json_object
from tools import bench, checks, frozen_round, manifest, scheduler
from engine.demo.fill_sim import ROUND_COSTS  # noqa: E402
from tools.paths import AGENT_CODE, CODE, LEGACY_CODE, code_bytes  # owned there

DAY_S, HOUR_S = 86_400, 3_600
BOT_GRACE_S = 600       # no job this soon after a bot started
TRAINING_POLL_S = 300   # check eligibility between maintenance runs
FORCE_POLL_S = 5        # a queued request can be waiting on another process's lock
FINISH_CHECK_S = 10     # how often the dashboard looks whether a scheduler job finished
FINISH_LOOK_MIN_S = 30  # a finished job brings the next look forward, but never closer than this to the last one
ENGINE = True           # a new round is a One Engine round (engine_round.py); a stopped round of the old kind still ends as it began
CPUS = config.TRAIN_THREADS   # 12, all threads (B103: 5, was 3)
OLD_AGENT_PYTHON = Path(ROOT.anchor, "PPO-test", ".venv", "Scripts", "python.exe")   # built by hand (U11), before B124; on the Engine's drive


def cow_due(root: Path) -> bool:
    """The full Cow Milker replay every other round: none yet, or two learning rounds' reports since the newest."""
    train = Path(root) / "logs" / "training"
    from tools import outcomes

    if outcomes.ranked_cow_required(train):
        previous = outcomes.last_ranked_cow(train)
        if previous is None:
            return True
        since = previous["published_s"]
    else:
        found = sorted((train / "cow_milker").glob("trades_cow_milker_*.csv.gz"), key=lambda f: f.stat().st_mtime)
        if not found:
            return True
        since = found[-1].stat().st_mtime
    return sum(f.stat().st_mtime > since for f in train.glob("leerronde_*.txt")) >= 2


def agent_python(root: Path, old: Optional[Path] = None) -> Path:
    """The agent's Python (PyTorch, Stable-Baselines3, XGBoost, CatBoost, River, Optuna) inside the folder,
    .venv-agent as Setup OKX Desk.bat builds it, so the desk works wherever the folder sits; else the old one."""
    old = old or OLD_AGENT_PYTHON
    own = Path(root) / ".venv-agent" / "Scripts" / "python.exe"
    return own if own.exists() or not old.exists() else old


AGENT_PYTHON = agent_python(ROOT)
# the parts of a CODE file that never change the trades the round learns from: in assist.py the Live-only ones
#, in config.py the processors, the round's
# switch, key handling and Live's leverage choices (B103: a change of TRAIN_THREADS alone starts no round). A change
# there never starts a round; a name not listed counts, so new code starts a round until it is named here.
UNTRAINED = {"assist.py": frozenset((
    "MODES", "SWITCHED", "ASSISTABLE", "GUARD_MIN", "GUARD_MEAN_PCT", "_files", "GUARDED", "modes_for", "switches_path",
    "model_version", "version_approved", "guard_path", "read_small", "live_mode", "_switched_on", "_stopped",
    "smart_filter_since", "smart_filter", "_guard_write", "guard_open", "guard_settle", "guard_stop_all",
    "max_influence", "lightgbm_part", "timesfm_part", "_lightgbm", "_timesfm", "evaluate")),
             "config.py": frozenset((
    "BASE_DIR", "DEFAULT_SETTINGS_FILE", "PLACEHOLDER_PREFIX", "AUTO_TRAIN", "TRAIN_THREADS", "ENV_OVERRIDES",
    "ENVIRONMENTS", "ConfigError", "is_placeholder", "require_credentials", "secrets_of", "resolve_path", "LEVERAGES",
    "STRATEGY_CHOICES", "with_leverage"))}
# five coins and the newest three test months; learning stops after 60 minutes (was 90 on BTC alone), the
# challengers after 30 each (were 45): about 2 hours of learning a round instead of 3, plus reading and judging
AGENT_COINS = "BTCUSDT,ETHUSDT,SOLUSDT,XRPUSDT,DOGEUSDT"
AGENT_ARGS = ("--symbols", AGENT_COINS, "--test-months", "3", "--steps", "100000", "--max-minutes", "60")
TUNED_WON = 10                          # tools/tune.py --judge's exit code when the tuned one model won (B145: it waits)
TUNED_LOST = 11                         # tools/tune.py --judge's exit code when it lost the champion test
# Recurrent PPO challenges the PPO agent in the same practice world, after it; shorter, it is slower per step
RPPO_ARGS = ("--symbols", AGENT_COINS, "--test-months", "3", "--steps", "100000", "--max-minutes", "30", "--algo", "rppo")
SAC_ARGS = ("--symbols", AGENT_COINS, "--test-months", "3", "--steps", "100000", "--max-minutes", "30",
            "--algo", "sac")   # B36, after it
RETRY_S = 55 * 60       # item 6: a job stopped or failed starts again after about an hour (the next look); B304: no daily cap
COMPASS_WAIT_STATES = ("paused", "stopped", "deferred")
RESUME_S = 5 * 60       # a restart or temporary fault (memory, disk, a locked file) goes on after this, then waits longer
FAILED_MAX_S = 6 * 3_600   # the same error again and again: never more often than this in the end
FAULTS_MOST = 5            # after this many of the same disk, file or database faults in a row it is no wait but a failure
CHANGED_MOST = 3          # rounds in a row that ended because the files they read changed, then training pauses itself
STOPPED = "it was stopped before it finished"
# monthly agents; the other cadences are unchanged.
# the round does not run the agents. Past results and model files stay. One win does not bring them back.
# Optuna remains a step of the round.
BENCHED = ("agents",)
CADENCE = {"agents": "month", "tune": "other"}
CADENCE_SAID = {"agents": "the PPO agent, Recurrent PPO and SAC", "tune": "Optuna tuning of the one model"}
SKIPPED = "skipped"   # a step's result in the resume list when its cadence left it out of this round
WINNER = ("A new model passed the champion test and the final exam and took the champion's place. Live's veto uses it "
          "only after you approve it on the Live page.")
KEPT = "Training done: the old model stays, nothing to do."
NOTHING = ("Training done: no new candles and the one model is unchanged, so no new model sat the champion test; "
           "the old model stays.")
Status = Dict[str, Any]


def status_file(root: Path) -> Path:
    return Path(root) / "state" / "auto_train.json"


def round_file(root: Path) -> Path:   # the running round's step and outcome (tools/learning_round.py --status)
    return Path(root) / "state" / "auto_train_round.json"


def lock_file(root: Path) -> Path:    # held for as long as a training runs, also one started by hand
    return Path(root) / "state" / "training.lock"


def _read(path: Path) -> Status:
    if path.name == "auto_train.json":
        return training_store.read_status(path)
    return read_json_object(path, default={})


PAUSED = "paused by you"   # the verdict's message of a round the owner paused


MEASUREMENT_ENV = "OKX_TRAINING_MEASUREMENT"
MEASUREMENT_ID = ("run_id", "dispatch_id", "attempt", "log_id", "started_s", "resume_id", "origin")
MEASUREMENT_LIMIT = 128
RECEIPT_LIMIT = 256
ADMISSIONS = ("pending", "admitted", "skipped", "reused", "blocked")
STAGE_STATES = ("running", "resolved", "succeeded", "skipped", "reused", "deferred", "failed", "partial",
                "paused", "interrupted", "blocked")


def measurement_identity(record: dict) -> dict:
    return {key: record.get(key) for key in MEASUREMENT_ID}


def matching_measurement(parent: dict, child: Any) -> bool:
    return (isinstance(child, dict) and child.get("schema") == 1 and child.get("scope") == "learning"
            and child.get("bound") is True and isinstance(child.get("stages"), dict)
            and bool(parent.get("run_id")) and measurement_identity(parent) == measurement_identity(child))


def measurement_open(record: dict, stream_id: str, *scopes: str) -> None:
    record["graph"] = dict(schema=1, scopes={s: {"state": "open", "revision": 0} for s in scopes}, nodes={})
    record["receipts"] = dict(schema=1, stream_id=stream_id, first_ordinal=1, next_ordinal=1, events=[])


def measurement_receipt(record: dict, kind: str, event: dict) -> None:
    stream = record.get("receipts")
    if stream is None:
        return
    ordinal = stream["next_ordinal"]
    events = stream["events"]
    row = {**event, "kind": kind, "ordinal": ordinal}
    # Command messages can be much larger than the underlying status boundary.
    for field in ("reason", "outcome"):
        if isinstance(row.get(field), str):
            row[field] = row[field][:300]
    events.append(row)
    stream["next_ordinal"] = ordinal + 1
    if len(events) > RECEIPT_LIMIT:
        events.pop(0)
        stream["first_ordinal"] += 1


def measurement_admit(record: dict, stage: str, now: float, *, scope=None, admission="pending", reason=None,
                      parent=None, lane=None, after=(), success=()) -> None:
    graph = record.get("graph")
    if graph is None:
        return
    previous = graph["nodes"].get(stage)
    if scope is None:
        if previous is None:
            return
        scope = previous["scope"]
        node = {**previous, "admission": admission, "reason": reason}
    else:
        if previous is None and len(graph["nodes"]) >= MEASUREMENT_LIMIT:
            graph["truncated"] = True
            return
        edges = [{"stage": name, "condition": condition} for names, condition in ((after, "after"), (success, "succeeded"))
                 for name in names]
        node = dict(stage=stage, scope=scope, parent=parent, lane=lane, admission=admission,
                    reason=reason, depends_on=edges)
    if previous != node:
        graph["nodes"][stage] = node
        graph["scopes"][scope]["revision"] += 1
        measurement_receipt(record, "admission", dict(stage=stage, source_s=now, state=admission,
                                                     parent=node["parent"], lane=node["lane"], reason=reason))


def measurement_chain(record: dict, scope: str, stages, now: float, *, parent=None, lane=None, after=()) -> None:
    for stage in stages:
        measurement_admit(record, stage, now, scope=scope, parent=parent, lane=lane, after=after)
        after = (stage,)


def measurement_close(record: dict, scope: str) -> None:
    graph = record.get("graph")
    if graph is not None and not graph.get("truncated"):
        state = graph["scopes"][scope]
        if state["state"] == "open":
            state.update(state="complete", revision=state["revision"] + 1)


def measurement_number(value: Any) -> bool:
    return type(value) in (float, int) and 0 <= value < math.inf


def measurement_fields(value: Any, states) -> bool:
    return (isinstance(value, dict) and value.get("state") in states and measurement_number(value.get("source_s"))
            and type(value.get("ordinal")) is int and value["ordinal"] > 0)


def measurement_recover(record: Any) -> dict | None:
    """Optional data can be absent or damaged after a crash. Never rely on it for legacy publication."""
    if (not isinstance(record, dict) or type(record.get("schema")) is not int or record["schema"] != 1
            or not isinstance(record.get("stages"), dict) or not isinstance(record.get("run_id"), str)
            or not record["run_id"] or not measurement_number(record.get("started_s"))
            or type(record.get("ordinal")) is not int or record["ordinal"] < 0):
        return None
    clean = dict(record)
    clean["stages"] = {
        name: row for name, row in list(record["stages"].items())[:MEASUREMENT_LIMIT]
        if isinstance(name, str) and measurement_fields(row, STAGE_STATES)
        and row.get("stage") == name and row["ordinal"] <= record["ordinal"]
        and ("started_s" not in row or measurement_number(row["started_s"]))
        and ("finished_s" not in row or "started_s" in row and measurement_number(row["finished_s"]))
    }
    if len(clean["stages"]) != len(record["stages"]):
        clean["incomplete"] = True

    graph = clean.get("graph")
    scopes = graph.get("scopes") if isinstance(graph, dict) and graph.get("schema") == 1 else None
    nodes = graph.get("nodes") if isinstance(scopes, dict) else None
    if not (isinstance(nodes, dict) and len(nodes) <= MEASUREMENT_LIMIT
            and len(scopes) <= MEASUREMENT_LIMIT and all(isinstance(s, dict) and s.get("state") in ("open", "complete")
                    and type(s.get("revision")) is int and s["revision"] >= 0 for s in scopes.values())
            and all(isinstance(n, dict) and n.get("stage") == name and isinstance(n.get("scope"), str)
                    and n["scope"] in scopes and n.get("admission") in ADMISSIONS
                    and isinstance(n.get("depends_on"), list) and len(n["depends_on"]) <= MEASUREMENT_LIMIT
                    and all(isinstance(d, dict) and isinstance(d.get("stage"), str)
                            and d.get("condition") in ("after", "succeeded") for d in n["depends_on"])
                    for name, n in nodes.items())):
        clean.pop("graph", None)
    stream = clean.get("receipts")
    if isinstance(stream, dict) and stream.get("schema") == 1:
        events, first, end = (stream.get(k) for k in ("events", "first_ordinal", "next_ordinal"))
        valid = (isinstance(stream.get("stream_id"), str) and bool(stream["stream_id"])
                 and isinstance(events, list) and len(events) <= RECEIPT_LIMIT
                 and type(first) is int and type(end) is int and 1 <= first <= end and end - first == len(events)
                 and all(measurement_fields(e, STAGE_STATES + ADMISSIONS) and e["ordinal"] == i
                         and e.get("kind") in ("boundary", "admission") and isinstance(e.get("stage"), str)
                         for i, e in enumerate(events, first)))
    else:
        valid = False
    if not valid:
        clean.pop("receipts", None)
    return clean


def measurement_stamp(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def measurement_stage(record: dict, stage: str, state: str, now: float, *, parent=None, lane=None, **details) -> None:
    """One latest boundary per stage. The owning writer supplies the lock and publishes it."""
    stages = record["stages"]
    previous = stages.get(stage, {})
    if not previous and len(stages) >= MEASUREMENT_LIMIT:
        record["truncated"] = True
        return
    ordinal = record.get("ordinal", 0) + 1
    entry = dict(stage=stage, parent=parent, lane=lane, ordinal=ordinal, source_s=now, state=state, **details)
    if "progress" in entry:
        entry["progress"] = {**entry["progress"], "pass_id": f"{record['run_id']}:{stage}"}
    if state == "running":
        entry["started_s"] = previous.get("started_s", now)
    elif previous.get("state") == "running":
        entry.update(started_s=previous["started_s"], finished_s=now)
    elif "finished_s" in previous:
        entry.update(started_s=previous["started_s"], finished_s=previous["finished_s"])
    record.update(ordinal=ordinal, source_s=now)
    stages[stage] = entry
    node = record.get("graph", {}).get("nodes", {}).get(stage)
    if node is not None:
        if state in ("reused", "skipped"):
            measurement_admit(record, stage, now, admission=state, reason=entry.get("reason"))
        elif (node["admission"] == "pending" and state in ("running", "resolved", "succeeded", "partial", "deferred", "failed")
              and not (state == "running" and node["reason"] == "awaiting_cadence")):
            measurement_admit(record, stage, now, admission="admitted")
    measurement_receipt(record, "boundary", entry)


class Interrupted(Exception):
    """Finish the current step and keep its resume checkpoint."""


class Paused(Exception):
    """The owner paused the training; the round stops at this step boundary and goes on after Resume."""


def pause_file(root: Path) -> Path:   # written and removed by the dashboard's Pause / Resume training button
    return Path(root) / "state" / "train_pause.json"


def paused(root: Path) -> Optional[Dict[str, Any]]:
    """{"since_ms", "by"} while the training is paused, else None. by: the owner, or training itself, then with its why."""
    p = pause_file(root)
    return (_read(p) or {"since_ms": None, "by": "owner"}) if p.exists() else None


def pause(root: Path, now: Optional[float] = None, why: Optional[str] = None) -> str:
    """No new round starts; a running round stops after its running step. Live and Demo are never touched.
    why: training pauses itself for this reason, and every page says so."""
    if why or paused(root) is None:
        atomic_write(pause_file(root), json.dumps({"since_ms": int((time.time() if now is None else now) * 1000),
                                                   **({"by": "training", "why": why} if why else {"by": "owner"})}))
    return "New training starts are paused. Wait for any running round to confirm its checkpoint before restarting."


def unpause(root: Path) -> str:
    """The next check starts an eligible round; a paused round goes on after the steps it finished."""
    pause_file(root).unlink(missing_ok=True)
    settle_stopped(root, time.time(), time.time())   # Resume after a crash goes on now, as after a Pause
    return "Training resumes: the dashboard's next look starts it, a paused round goes on where it stopped."


NO_ROUND = "no saved round"   # first in the identity of a pause without a round; never a round id


def resume_view(root, *, status=None, writer_held=None):
    """Cheap dashboard verdict. Full payload and frozen configuration are verified on POST."""
    check = {"can_request": False, "identity": None}
    hold = paused(root)
    if hold is None:
        return {**check, "state": "not paused", "message": "Training is not paused."}
    if writer_held is None:
        lock = lock_file(root)
        writer_held = lock.exists() and runlock.is_locked(lock)
    if writer_held:
        return {**check, "state": "saving", "message": "Pause requested. Waiting for the Training writer to release its checkpoint."}
    preview = status is None
    try:
        if preview:
            fields = tuple(("resume", k) for k in ("compass_id", "id", "code", "reason", "frozen_copy"))
            fields += tuple(("measurement", k) for k in ("run_id", "attempt", "started_s", "dispatch_id", "resume_id", "log_id"))
            status = training_store.read_fields(status_file(root), fields)[0]
        resume = status.get("resume")
        if "resume" not in status and status.get("state") in ("deferred", "completed", "nothing", "winner", "kept", "failed", "paused", "stopped"):
            if why := legacy_hold(root):
                return {**check, "state": "unverified", "message": why}
            attempt, started = status.get("measurement") or {}, status.get("started_s")
            if attempt and attempt.get("started_s") != started or scheduler._active_job(scheduler.read_jobs(root), time.time()):
                raise ValueError("mismatched checkpoint, or a Training job still holds the scheduler lease")
            identity = [NO_ROUND, hold["since_ms"], status["state"], started, attempt.get("run_id")]
            message = ("No saved round to resume. Resume training only removes the pause, and a new round may then start."
                       if config.AUTO_TRAIN else "Automatic Training is disabled.")
            return {"can_request": bool(config.AUTO_TRAIN), "state": "retired", "identity": identity, "message": message}
        if not isinstance(resume, dict):
            raise ValueError("missing resume evidence")
        from engine.learning.compass_round import directory

        ident = directory(root, resume.get("compass_id")).name
        checkpoint = status.get("measurement") or {}
        started, dispatch = status.get("started_s"), status.get("dispatch_id")
        first = resume.get("id")
        if (type(started) not in (int, float) or type(first) not in (int, float) or not 0 < first <= started < math.inf
                or checkpoint.get("started_s") != started or checkpoint.get("resume_id") != resume["id"]
                or checkpoint.get("dispatch_id") != dispatch or not checkpoint.get("run_id")
                or checkpoint.get("log_id") != f"auto_train_{ident}.log"
                or status.get("state") not in ("running", "paused", "stopped", "failed", "deferred")
                or resume.get("reason") not in WHY or resume["reason"] == "agent"
                or frozen_round.checkpoint_copy(root, status) is None):
            raise ValueError("missing or mismatched resume evidence")
        if why := legacy_hold(root):
            return {**check, "state": "unverified", "message": why}
        now = time.time()
        retry = scheduler.resume_wait(root, status, resume["reason"], now, preview=preview)
        identity = [ident, resume["id"], started, dispatch, checkpoint.get("attempt"), checkpoint["run_id"]]
        message = "Saved round verified for a Resume request." if config.AUTO_TRAIN else "Automatic Training is disabled."
        return {"can_request": bool(config.AUTO_TRAIN), "state": "saved", "identity": identity,
                "retry_s": retry, "message": message}
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, AttributeError):
        return {**check, "state": "unverified", "message": "Checkpoint could not be verified."}


def resume_paused_round(root, identity):
    """Guard the dashboard's Resume action with the scheduler and writer locks."""
    preview = resume_view(root)
    if not preview["can_request"]:
        return False, preview["message"]
    if preview["identity"] != identity:
        return False, "This request does not match the current pause and saved round. Check the Training page before requesting Resume."
    try:
        guard = runlock.acquire(scheduler.dispatch_lock(root))
    except OSError:
        return False, "The scheduler lock could not be verified."
    if guard is None:
        return False, "The scheduler is checking Training. Try again after the next controls update."
    try:
        try:
            writer = runlock.acquire(lock_file(root))
        except OSError:
            return False, "The Training writer lock could not be verified."
        if writer is None:
            return False, "The Training writer is still saving its checkpoint."
        try:
            status = training_store.read_status(status_file(root))
            result = resume_view(root, status=status, writer_held=False)
            if not result["can_request"]:
                return False, result["message"]
            if result["identity"] != identity:
                return False, "This request does not match the current pause and saved round. Check the Training page before requesting Resume."
            if result["state"] == "saved":
                _recovery_copy(root, status, status["resume"]["reason"])
                now = time.time()
                _settle_stopped(root, status, now, max(now, result["retry_s"] or 0))
            pause_file(root).unlink()
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, AttributeError):
            return False, "Checkpoint could not be verified. Training stays paused."
        finally:
            runlock.release(writer)
    finally:
        runlock.release(guard)
    if result["state"] == "retired":
        return True, "The pause is removed. No round was saved, so a new round may start at a next scheduler check."
    return True, "Resume requested for this round. Waiting for the scheduler and any retry delay."


HOLD_REASON = "original writer holds"


def legacy_hold(root: Path, *, paused_only: bool = True) -> Optional[str]:
    """Why the dashboard watcher writes nothing for the current checkpoint, else None. A round whose frozen copy
    predates the SQLite stores keeps its original writer, so no lock, database, schema, job, poll, report or round
    result is written for it: while the owner pauses it, or at any time with paused_only=False. Without a frozen copy in
    the checkpoint, an older round pin or the pre-store jobs file is the evidence. A checkpoint or named frozen copy that
    cannot be verified always holds. Finished, fresh and explicitly superseded checkpoints never hold."""
    try:
        return _legacy_hold(Path(root), paused_only)
    except Exception as e:  # noqa: BLE001  an owner that cannot be ruled out holds
        return f"Automatic training holds: the original Training writer cannot be ruled out ({type(e).__name__}: {e})."


def _legacy_hold(root: Path, paused_only: bool) -> Optional[str]:
    try:
        status = training_store.read_fields(status_file(root), (("resume", "frozen_copy"),))[0]
    except Exception as e:  # noqa: BLE001  an unreadable checkpoint may still belong to the original writer
        return f"Automatic training holds: the training checkpoint is unreadable ({type(e).__name__}: {e})."
    resume = status.get("resume")
    pinned = isinstance(resume, dict) and "frozen_copy" in resume
    if not pinned and paused_only and paused(root) is None:
        return None
    if pinned:
        name, label = resume["frozen_copy"], "frozen copy"
    elif status and not isinstance(resume, dict):
        return None   # no unfinished round: finished, or its attempt explicitly superseded
    elif isinstance(status.get("round_pin"), str):   # older attempts recorded only round_pin
        name, label = status["round_pin"], "older round pin"
    else:
        job = _legacy_round_job(root)
        return job and (f"Automatic training holds: the training checkpoint {'names no frozen copy' if status else 'is missing'}"
                        f" while the pre-SQLite jobs file still holds full round {job}.")
    pin = {"resume": {"frozen_copy": name}}
    try:
        legacy = training_store.legacy_frozen(root, pin) or scheduler_store.legacy_snapshot(root, pin)
    except (OSError, ValueError):
        return (f"Automatic training holds: the checkpoint names {label} {name!r}, which is missing or invalid in "
                f"{frozen_round.home(root)}. Restore that copy before Training resumes.")
    if not legacy or (paused_only and paused(root) is None):
        return None
    return (f"Automatic training holds: {label} {name} predates the SQLite stores, so its original writer keeps "
            "the checkpoint, jobs, polls and round results.")


def _legacy_round_job(root: Path) -> Optional[str]:
    """An unfinished full round in the pre-SQLite jobs file, while that file is still the scheduler's authority."""
    if scheduler_store.jobs_migrated(root):
        return None
    try:
        jobs = json.loads(scheduler_store.state_path(root).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return next((key for key, job in jobs.items() if isinstance(job, dict) and job.get("kind") == "full_round"
                 and job.get("source") != scheduler_store.FORCE_SOURCE
                 and job.get("state") in ("queued", "running", "failed")), None)


def settle_stopped(root: Path, now: float, retry_s: float) -> bool:
    """A round whose status says running while nobody holds its lock was stopped: failed, its checkpoint kept, to go on
    from retry_s. True when it settled one."""
    lock = runlock.acquire(lock_file(root))
    if lock is None:
        return False
    try:
        return _settle_stopped(root, _read(status_file(root)), now, retry_s)
    finally:
        runlock.release(lock)


def _settle_stopped(root, status, now, retry_s):
    if status.get("state") != "running":
        return False
    status["stops"] = [s for s in status.get("stops") or () if now - s < DAY_S] + [now]
    outcome = "stopped" if (status.get("resume") or {}).get("compass_id") else "failed"
    _finish(root, status, outcome, now, retry_s=retry_s, message=STOPPED, report=status.get("log"))
    return True


def _grown(count: int, first: float, most: float) -> float:
    return min(most, first * 2 ** min(count - 1, 10))


def _fault_wait(status: Status, error: BaseException, *, temporary: bool) -> float:
    """The next wait after a fault in this step. It grows while the same fault repeats."""
    key, last = [status.get("step"), type(error).__name__], status.get("faults") or {}
    count = last.get("count", 0) + 1 if last.get("key") == key else 1
    status["faults"] = {"key": key, "count": count}
    if temporary and not _passes(error) and count > FAULTS_MOST:
        return _grown(count - FAULTS_MOST, RETRY_S, FAILED_MAX_S)
    return _grown(count, *((RESUME_S, RETRY_S) if temporary else (RETRY_S, FAILED_MAX_S)))


def _passes(error: BaseException) -> bool:
    """Memory, the network and a busy store come back by themselves. A missing or damaged file does not."""
    from urllib.error import HTTPError, URLError

    if isinstance(error, HTTPError):
        return error.code in (408, 418, 429) or error.code >= 500
    return (isinstance(error, (MemoryError, TimeoutError, ConnectionError, URLError))
            or isinstance(error, sqlite3.OperationalError) and any(word in str(error) for word in ("locked", "busy")))


def _workers(status: Status) -> int:
    """Half as many for every time in a row that this round ran out of memory in one step. Never one: then the replay
    would no longer give each coin its own process."""
    faults = status.get("faults") or {}
    return min(CPUS, max(2, CPUS >> faults["count"])) if (faults.get("key") or [""])[-1] == "MemoryError" else CPUS


def _stop_wait(status: Status, now: float) -> float:
    """After a restart the round goes on soon. Several stops in one day wait longer, up to RETRY_S."""
    return _grown(1 + sum(now - s < DAY_S for s in status.get("stops") or ()), RESUME_S, RETRY_S)


def write_status(root: Path, status: Status, *, best_effort: bool = False) -> None:
    path = status_file(root)
    tries = 1 if best_effort else None
    if training_store.legacy_frozen(root, status):
        if training_store.database_path(path).exists():
            raise ValueError("The pinned training code predates the SQLite checkpoint.")
        # Keep the original format while this unfinished copy is still the writer.
        atomic_write(path, json.dumps(status, indent=1), **({} if tries is None else {"tries": tries}))
        return
    training_store.write_status(path, status, tries=tries)


def newest_month(root: Path) -> str:
    """The newest candle month in data/klines; a round's finished steps count after a stop only under it."""
    return max((f.name[-11:-4] for f in (Path(root) / "data" / "klines").glob("*/1m/*-1m-????-??.zip")), default="")


def replay_progress(root: Path) -> Optional[tuple]:
    """(coins replayed, coins in all) of a replay that runs or was stopped, from the parts tools/rule_test.py keeps
    in logs/training/replay_parts/<key>/ until its table is joined; None without one."""
    for f in sorted((Path(root) / "logs" / "training" / "replay_parts").glob("*/coins.json")):
        try:
            return len(list(f.parent.glob("*.csv.gz"))), len(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return None


def _joined_later(root: Path, name: str) -> bool:
    """A file that is not here and that this code's own list (tools/paths.py) does not name either: it joined CODE later."""
    try:
        return f'"{name}"'.encode() not in code_bytes(root, "tools/paths.py")
    except OSError:
        return False


def fingerprint(root: Path, names: tuple = CODE, settings_root: Optional[Path] = None) -> str:
    h = hashlib.sha256()
    for name in names:
        try:
            data = trained_part(name, code_bytes(root, name).replace(b"\r\n", b"\n"))
        except OSError:
            if name in ("engine/learning/strategy_choices.py", "engine/learning/compass_exam.py", "engine/learning/fit_history.py",
                        "engine/risk/limits.py",
                        "engine/strategies/researched_rules.py") or names is CODE and _joined_later(root, name):
                continue   # a round frozen before such a file existed never counted it, and must still be able to go on
            data = b"missing"
        h.update(name.encode() + b"\0" + data + b"\0")
    if names is CODE:   # the strategy settings, as the replay reads them
        h.update(b"settings\0" + settings_part(settings_root or root) + b"\0")   # the bot folder's, in a copy too
    return h.hexdigest()


def consumers_only(root: Path, status: Dict[str, Any]) -> bool:
    """Keep B178's consumer transition and verified dispatch-only changes from forcing a full round."""
    from tools import manifest
    from tools.worker_farm.fold_work import cache_source
    m = manifest.newest(Path(root) / "logs" / "training")
    try:
        got = json.loads(m.read_text(encoding="utf-8")) if m else {}
    except (OSError, ValueError):
        return False
    code = got.get("code") or {}
    if not status.get("code") or code.get("fingerprint") != status.get("code") or got.get("settings") != settings_part(root).decode():
        return False
    files = code.get("files") or {}
    if set(files) not in (set(LEGACY_CODE), set(CODE)):
        return False
    for name in CODE:
        now = manifest.code_hash(root, name)
        if files.get(name) not in (now, cache_source(now)):
            return False
    return True


def trained_part(name: str, data: bytes) -> bytes:
    """A CODE file as the round depends on it: for a file in UNTRAINED its code (parsed, so comments and layout
    never count) without the named definitions; every other file whole. A file that does not parse: whole."""
    drop = UNTRAINED.get(name)
    if not drop:
        return data
    import ast
    try:
        tree = ast.parse(data.decode("utf-8"))
    except (SyntaxError, UnicodeDecodeError, ValueError):
        return data
    kept = []
    for node in tree.body:
        targets = getattr(node, "targets", None) or ([node.target] if isinstance(node, ast.AnnAssign) else [])
        names = {getattr(node, "name", None), *(getattr(t, "id", None) for t in targets),
                 *(getattr(e, "id", None) for t in targets for e in getattr(t, "elts", ()))}
        if not names & drop:
            kept.append(ast.dump(node, include_attributes=False))
    return "\n".join(kept).encode("utf-8")


def settings_part(root: Path) -> bytes:
    """The analyst and risk values the replay reads (as tools/train_entry_model.settings builds them, for the
    round's exit rule), never the file itself: only this hash leaves this function, nothing is shown or kept."""
    path = frozen_round.settings_file(root)   # inside a round, and for its copy: the values it froze
    for attempt in range(3):   # a file being saved right now (Configure Keys) reads again a moment later
        try:
            base = config.load_settings(path, use_env=False) if path.exists() else config.DEFAULTS
            s = config.apply_env({**base, "exit_rule": {**(base.get("exit_rule") or {}), "live": "auto_bodem"}}, "live")
            return hashlib.sha256(json.dumps({"analyst": s.get("analyst"), "risk": s.get("risk")}, sort_keys=True,
                                             default=str).encode("utf-8")).hexdigest().encode()
        except Exception:  # noqa: BLE001  still unreadable after that: one more state, never a crash
            if attempt < 2:
                time.sleep(1.0)
    return b"unreadable"


def last_full_month(now: float) -> str:
    y, m = time.gmtime(now)[:2]
    return f"{y - 1}-12" if m == 1 else f"{y}-{m - 1:02d}"


def due(root: Path, now: float, *, early: bool = False, observation=None) -> Optional[str]:
    """The ordinary round reason. An owner request (early) can make the weekly full round eligible early and never waits
    for a retry."""
    if paused(root) is not None:   # the owner paused the training
        return None
    status = _read(status_file(root))
    wait = next_try(status) or 0
    resume = status.get("resume") or {}
    if resume.get("compass_id") and resume.get("reason") in WHY and (early or now >= wait):
        return resume["reason"]
    files = list((Path(root) / "data" / "klines").glob("*/1m/*-1m-????-??.zip"))
    if not files or (now < wait and not early):   # nothing to learn from yet, or it failed
        if observation is not None:
            observation["force_wait"] = ("waiting for candle inputs" if not files else
                                         "round retry cooldown until " + time.strftime("%Y-%m-%d %H:%M", time.localtime(wait)))
        return None
    if (resume.get("frozen_copy") or resume.get("pause_checkpoint")) and resume.get("reason") in WHY:
        return resume["reason"]
    code = fingerprint(root)
    month = max(f.name[-11:-4] for f in files)
    if code != status.get("code") and consumers_only(root, status):
        code = status.get("code")   # only a consumer changed since the last round (its manifest says so)
    if (resume.get("reason") in WHY and resume.get("code") == code and resume.get("month", month) == month
            and ("agent_code" not in resume or resume["agent_code"] == agent_recipe(root, AGENT_PYTHON))):
        return resume["reason"]
    if code != status.get("code"):
        return "code"
    last = status.get("round_s", 0)
    missing = month < last_full_month(now)
    if (missing and now - last >= DAY_S) or any(f.stat().st_mtime > last for f in files):
        return "candles"
    if early or now - last >= 7 * DAY_S:
        return "week"
    return None


WHY = {"code": "the code changed", "candles": "new candles", "week": "7 days since the last round",
       "agent": "the agent's code changed: check the agent cadence"}


def next_round(root: Path, now: float) -> str:
    """When the next round comes, for the dashboard: running now, due now and why, or the latest day it is due and
    what brings it sooner (due()'s rules: the code, a finished month of candles, 7 days)."""
    status = _read(status_file(root))
    day = lambda s: time.strftime("%a %d-%m %H:%M", time.localtime(s))  # noqa: E731
    if hold := paused(root):
        return f"Next round: {'training paused itself and needs a look' if hold.get('why') else 'paused by you'}; Resume training to go on"
    if status.get("state") == "running":
        return f"Next round: running now ({status.get('step') or 'starting'})"
    planned, why = scheduler.plan(root, now, check_resources=False)
    if planned:
        if planned["kind"] != "full_round":
            return f"Next round: {planned['kind']} ({why}) may start (resources checked at start)"
        return f"Next round: due now ({WHY.get(why, why)}) [{planned['kind']}: {why}]"
    if why != "nothing changed":
        return f"Next round: waiting ({why})"
    retry = next_try(status)
    if retry and retry > now:
        return f"Next round: the last one did not finish; it tries again from {day(retry)}"
    if not list((Path(root) / "data" / "klines").glob("*/1m/*-1m-????-??.zip")):
        return "Next round: none until candles are downloaded"
    y, m = time.gmtime(now)[:2]
    month_end = calendar.timegm((y + m // 12, m % 12 + 1, 1, 0, 0, 0))   # this month's candles are whole from then
    return (f"Next round: at the latest {day(float(status.get('round_s') or now) + 7 * DAY_S)} (7 days after the last), "
            f"sooner when this month's candles are complete (from {day(month_end)}) or the code changes")


def bot_just_started(root: Path, now: float) -> bool:
    for env in ("demo", "live"):   # Demo is the paper lab; both write their process number when they start
        if runlock.is_locked(runlock.lock_path(env, root)):
            try:
                if now - runlock.pid_path(env, root).stat().st_mtime < BOT_GRACE_S:
                    return True
            except OSError:
                return True   # locked, number not written yet: it is starting this second
    return False


def console_log(root: Path) -> Path:   # what the job itself prints (each step writes its own log, as before)
    return Path(root) / "logs" / "training" / "auto_train_console.log"


def _recovery_copy(root, status, reason):
    resume = status.get("resume") or {}
    pinned = None
    if resume.get("compass_id") or "frozen_copy" in resume or resume.get("pause_checkpoint"):
        pinned = frozen_round.checkpoint_copy(root, status)
        if (((resume.get("compass_id") or "frozen_copy" in resume) and pinned is None) or reason != resume.get("reason")
                or fingerprint(pinned or root, settings_root=pinned if pinned and (pinned / frozen_round.VALUES).is_file() else root)
                != resume.get("code")):
            raise ValueError("The interrupted round needs its original training code and configuration.")
    path = status_file(root)
    if pinned is not None:
        if training_store.legacy_frozen(root, status) and training_store.database_path(path).exists():
            raise ValueError("The pinned training code predates the SQLite checkpoint.")
        if scheduler_store.legacy_snapshot(root, status) and scheduler_store.jobs_migrated(root):
            raise ValueError("The pinned training code predates the SQLite scheduler.")
    return pinned


def start_job(root: Path, reason: str, popen: Callable[..., Any] = subprocess.Popen,
              job_id: str | None = None, attempt: int = 0) -> None:
    env, code = {**os.environ, "PYTHONIOENCODING": "utf-8"}, Path(root)
    path = status_file(root)
    status = _read(path)
    full_job = job_id is None or job_id.startswith("full_round:")
    pinned = _recovery_copy(root, status, reason) if full_job else None
    # Frozen-copy cleanup reads the compatibility file to find the retained copy.
    training_store.refresh_projection(path)
    try:   # the job runs from its own frozen copy, so a code copy into the bot folder never changes it
        code = pinned or frozen_round.make(root)
        if full_job and pinned is None:
            frozen_round.freeze_values(code, root)
        env[frozen_round.ENV], env[frozen_round.FROM_ENV] = str(code), str(Path(root).resolve())
    except Exception as e:  # noqa: BLE001  no copy: the job runs from the bot folder, as before B317
        if full_job:
            raise
        env.pop(frozen_round.ENV, None)
        env.pop(frozen_round.FROM_ENV, None)
        print(f"Training runs from the bot folder (no frozen copy: {type(e).__name__}: {e})", flush=True)
    args = [sys.executable, "-u", str(code / "auto_train.py"), "--job", "--reason", reason]
    if job_id is not None:
        args += ["--job-id", job_id, "--attempt", str(attempt)]
    args += ["--root", str(root)]
    kw: Dict[str, Any] = {"cwd": str(root), "stdin": subprocess.DEVNULL, "env": env}
    if os.name == "nt":   # item 6: no window, so nobody closes it by hand; closing the dashboard leaves it running
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
    else:
        kw["start_new_session"] = True
    log = console_log(root)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:   # the job keeps its own copy of the handle
        popen(args, stdout=out, stderr=subprocess.STDOUT, **kw)


RETIRED = ("447 One Engine", "453 Scroll Hold")


def retired(root: Path, resume: Dict[str, Any]) -> bool:
    """A saved round of the engine that a RETIRED version made and whose exam was never opened."""
    copy = frozen_round.checkpoint_copy(root, {"resume": resume}) if resume.get("engine") else None
    if copy is None:
        return False
    try:
        version = (copy / "dashboard" / "release.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return False
    if version not in RETIRED:
        return False
    from engine.learning import compass_round, engine_exam   # only here: every look of the scheduler comes by

    folder = compass_round.directory(root, resume.get("compass_id"))
    return not (folder / "exam.json").exists() and not any(row["round_id"] == folder.name and row.get("opened_ms") for row in engine_exam.exams(root))


def drop_unstarted(root: Path, now: float) -> bool:
    """A waiting round that froze nothing yet, made by other code, gives way to a new one: its own copy would wait for ever for the
    evidence the new code no longer needs. Anything it did freeze keeps it. So does a round of a RETIRED version with its exam still closed: its
    own code would open the exam and lose the comparison."""
    from engine.learning import compass_round, paired_preparation, strategy_choices

    def unstarted(status):
        resume = status.get("resume") or {}
        if retired(root, resume):
            return True
        if (status.get("state") != "deferred" or set(status.get("timings") or ()) != {"verify paired preparation"} or not resume.get("compass_id")
                or resume.get("paired_mode") or {"cohort", "data_cutoff_ms", "archive_inputs"} & resume.keys()
                or (root / paired_preparation.PRE_EXAM / paired_preparation.APPROVAL).exists() or resume.get("code") == fingerprint(root)):
            return False
        return {path.name for path in compass_round.directory(root, resume["compass_id"]).glob("*")} <= {strategy_choices.RECEIPT}

    if paused(root) is not None or not unstarted(_read(status_file(root))):
        return False
    lock = runlock.acquire(lock_file(root))
    if lock is None:
        return False
    try:
        status = _read(status_file(root))
        if not unstarted(status):
            return False
        was_retired = retired(root, status["resume"])
        gone = status.pop("resume")["compass_id"]
        status["retry_s"] = now
        status["verdict"] = {**(status.get("verdict") or {}), "message": f"Round {gone} {'stopped before its exam' if was_retired else 'had not started'} and gives way to the installed version"}
        write_status(root, status)
        return True
    finally:
        runlock.release(lock)


def tick(root: Path, now: float, popen: Callable[..., Any] = subprocess.Popen, *,
         observation=None, force_only: bool = False) -> Optional[str]:
    """One look: starts a job when one is due and allowed. Returns its reason."""
    root = Path(root)
    if observation is None:
        observation = {}
    if hold := legacy_hold(root):   # before any lock, store write, projection or dispatch
        observation["reason"], observation["hold"] = HOLD_REASON, hold
        return None
    if not config.AUTO_TRAIN:
        observation["reason"] = "disabled"
        return None
    guard = runlock.acquire(scheduler.dispatch_lock(root))
    if guard is None:
        if owner := scheduler.pending_force(root):
            observation["force_id"] = owner["id"]
            observation["force_recheck"] = True
        observation["reason"] = "dispatch lock busy"
        return None
    try:
        scheduler.settle_force(root, now)
        status = _read(status_file(root))
        # the original writer projects its own results; this desk.db write would upgrade its schema.
        if status.get("pending_round_results") and legacy_hold(root, paused_only=False) is None:
            lock = runlock.acquire(lock_file(root))
            if lock is not None:
                try:
                    _project_round_results(root, _read(status_file(root)))
                finally:
                    runlock.release(lock)
        scheduler.close_stale(root, now)   # a lapsed lease whose process is gone; never the dispatched round
        if drop_unstarted(root, now):
            status = _read(status_file(root))
        # Older Compass failures persisted the same 24-hour retry in both status and the dispatch record.
        if (dispatch_id := status.get("dispatch_id")) and _legacy_compass_retry(status):
            dispatch = scheduler_store.read_job(root, dispatch_id) or {}
            if (dispatch.get("kind") == "full_round" and dispatch.get("state") == "failed"
                    and dispatch.get("retry_s") == status["retry_s"]):
                dispatch["retry_s"] = next_try(status)
                scheduler.save(root, {dispatch_id: dispatch})
        planned, reason = scheduler.plan(root, now, observation=observation, force_only=force_only)
        observation["reason"] = reason
        if reason == "interrupted round" and settle_stopped(root, now, now + _stop_wait(status, now)):
            # plan again in this look, so the owner's Force after a crash starts now, not a poll later
            planned, reason = scheduler.plan(root, now, observation=observation, force_only=force_only)
            observation["reason"] = reason
        if not planned:
            return None
        attempt = scheduler.reserve(root, planned, now)
        if attempt is None:
            observation["reason"] = "the ranked exit outcomes are quarantined"
            return None
        try:
            start_job(root, planned["reason"] if planned["kind"] == "full_round" else "week", popen, planned["id"], attempt)
        except Exception:
            scheduler.finish(root, planned["id"], attempt, "failed", now, console_log(root))
            observation.setdefault("ready_waits", {})[planned["id"]] = "worker process could not start"
            raise
        observation["launched"] = {"id": planned["id"], "kind": planned["kind"], "attempt": attempt,
                                  "origin": scheduler.start_origin(planned, attempt), "dispatch_s": now}
        if planned.get("source") == scheduler.FORCE_SOURCE:
            observation["launched"]["source"] = scheduler.FORCE_SOURCE
        return reason
    finally:
        runlock.release(guard)


def _maintenance(root: Path, say: Callable[[str], None]) -> None:
    if legacy_hold(root):   # no report, collector, worker or database side effect for a held round
        return
    owner = legacy_hold(root, paused_only=False)   # the original writer's desk.db keeps its schema
    now = time.time()
    collection = {"observed_s": now}
    try:   # the daily health line's state file (rounds, failed jobs, hours per PC, nightly tests), hourly
        from tools import robustness
        robustness.write_health(root, now)
    except Exception as e:  # noqa: BLE001
        say(f"Health line: could not write ({type(e).__name__}: {e})")
    try:
        from tools import experience

        checked = checks.daily(root, now)
        last_store = root / "logs" / "training" / "experience.json"
        live_closes = root / "logs" / "live" / "closed_trades.json"
        newer = live_closes.is_file() and (not last_store.is_file() or live_closes.stat().st_mtime_ns > last_store.stat().st_mtime_ns)
        if (checked or newer) and owner:   # experience.write can create or upgrade desk.db
            collection["experience"] = {"status": "waiting for the original Training writer"}
        elif (checked or newer) and not runlock.is_locked(lock_file(root)):
            report = experience.write(root)   # B67 joins local decisions; no exchange requests here.
            collection["experience"] = {"status": "written", "trades": report["trades"], "joined": report["joined"]}
        else:
            collection["experience"] = {"status": "waiting for Training lease" if checked or newer else "no newer Live closes"}
    except Exception as e:  # noqa: BLE001
        collection["experience"] = {"status": "failed", "error": type(e).__name__}
        say(f"Daily checks: could not run ({type(e).__name__}: {e})")
    try:
        from tools import coinalyze   # once a day, in the background; Coinalyze keeps 5-minute rows ~6 days
        if coinalyze.due(root, now):
            coinalyze.start(root)
            collection["coinalyze"] = {"status": "collector launched"}
        else:
            collection["coinalyze"] = {"status": "daily cadence"}
    except Exception as e:  # noqa: BLE001
        collection["coinalyze"] = {"status": "failed", "error": type(e).__name__}
        say(f"Coinalyze collector: could not start ({type(e).__name__}: {e})")
    try:
        from tools import demo_log   # once a day, in the background: Demo's old log days compressed, its database trimmed
        if demo_log.due(root, now):
            demo_log.start(root)
            say("Demo's old log lines are archived now, in the background (logs/demo_log.log).")
    except Exception as e:  # noqa: BLE001
        say(f"Demo log: could not start ({type(e).__name__}: {e})")
    try:
        from tools import collect_options   # one Deribit snapshot an hour, two public requests
        if collect_options.due(root, now):
            rows = collect_options.snapshot(root, now)
            collection["options"] = {"status": "snapshot completed", "rows_written": rows}
        else:
            collection["options"] = {"status": "hourly cadence"}
    except Exception as e:  # noqa: BLE001
        collection["options"] = {"status": "failed", "error": type(e).__name__}
        say(f"Options snapshot: could not run ({type(e).__name__}: {e})")
    try:
        from tools import desk_db   # on a desk that got the database by a copy, not by Setup: load once
        if owner is None and not desk_db.meta(root).get("migrated"):   # migrate() upgrades desk.db to version 2
            desk_db.migrate(root)
    except Exception as e:  # noqa: BLE001
        say(f"Database: could not load the files ({type(e).__name__}: {e})")
    try:
        from tools import refresh_daily   # the ETF flows and Coin Metrics' day file, once a day
        if refresh_daily.due(root, now):
            refresh_daily.run(root, now)
        # Not beside a round. One that this same look started may not hold its lock yet: no harm, it reads its own pinned copies.
        if refresh_daily.open_interest_due(root, now) and not runlock.is_locked(lock_file(root)):
            if not refresh_daily.open_interest(root, now):
                say("The daily open interest files are not all here yet; the next hourly look goes on.")
    except Exception as e:  # noqa: BLE001
        collection["daily_refresh_error"] = type(e).__name__
        say(f"Daily data refresh: could not run ({type(e).__name__}: {e})")
    collection["daily_refresh"] = scheduler.read(root / "state" / "refresh_daily.json")
    try:
        from tools import training_input_coverage

        report = training_input_coverage.write(root, time.time())
        collection["coverage"] = {"observed_s": report["made_s"], "manifest": report["manifest"], "waits": report["waits"]}
        atomic_write(root / "state" / "learning_collection.json", json.dumps(collection, allow_nan=False))
    except Exception as e:  # noqa: BLE001
        say(f"Training source coverage: could not record ({type(e).__name__})")
    _research_report(root, say)
    try:
        from tools.worker_farm import trigger

        trigger.refresh_input_generation(root)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as e:
        say(f"Training input refresh could not run ({type(e).__name__})")


def _research_report(root: Path, say: Callable[[str], None]) -> None:
    try:
        from tools import research_report   # what research and each machine did, Live kept apart

        research_report.write(root)
    except Exception as e:  # noqa: BLE001
        say(f"Research report: could not write ({type(e).__name__})")


def _finish_watch(root: Path, finished, wake, stop) -> None:
    """When a scheduler job finishes, flag it and wake the watcher, so the next eligible job starts within
    seconds instead of at the next five-minute poll. Reads state/jobs.json only when it changed."""
    mark = None
    while not stop.wait(FINISH_CHECK_S):
        try:
            got = scheduler.finished_mark(root, mark)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if got and mark and got[1] > mark[1]:
            finished.set()
            wake.set()
        mark = got or mark


def watch(root: Path, stop, say: Callable[[str], None] = print, *, wake=None) -> None:
    """Keep regular polls and maintenance on their cadence, with extra checks for a queued Force. B263: a finished
    job brings the next regular poll forward (at most one look per FINISH_LOOK_MIN_S)."""
    from workers import update as worker_update

    next_regular = next_maintenance = time.monotonic()
    last_regular = None
    report_due = False
    said = None
    finished = threading.Event()
    if wake is not None:
        threading.Thread(target=_finish_watch, args=(root, finished, wake, stop), daemon=True).start()
    while True:
        # Clear before reading the queue so a save during the check can still wake the wait.
        if wake is not None:
            wake.clear()
        if stop.is_set():
            return
        started = time.monotonic()
        if finished.is_set():
            finished.clear()
            report_due = True
            soonest = started if last_regular is None else last_regular + FINISH_LOOK_MIN_S
            next_regular = min(next_regular, max(started, soonest))
        regular = started >= next_regular
        if regular:
            last_regular = started
        polled, observation = time.time(), {}
        delay = TRAINING_POLL_S
        hold = legacy_hold(root)   # once per look, before the Force probe, tick, poll record or maintenance
        syncing = False
        try:   # between rounds: give the PCs the installed version, and them a little time, before the next round starts
            syncing = not hold and worker_update.look(root, say)
        except Exception as e:  # noqa: BLE001  the round then starts with the PCs as they are
            say(f"The PCs' update could not be checked ({type(e).__name__}: {e})")
        if syncing:
            stop.wait(worker_update.POLL_S)
            continue
        if not hold and (regular or scheduler.force_needs_poll(root)):
            try:
                reason = tick(root, polled, observation=observation, force_only=not regular)
                if reason:
                    origin = observation.get("launched", {}).get("origin", "scheduler")
                    say(f"Training dispatched ({origin}, {reason}), in the background.")
            except Exception as e:  # noqa: BLE001  training must never hurt the dashboard
                observation["reason"] = f"poll failed ({type(e).__name__})"
                say(f"Automatic training: could not look ({type(e).__name__}: {e})")
            now = time.monotonic()
            if observation.get("force_recheck") and scheduler.force_needs_poll(root):
                delay = FORCE_POLL_S
            hold = observation.get("hold")   # the tick's own check, should a hold begin during this look
            if not hold:
                try:
                    wait = delay if regular else min(delay, max(0, next_regular - now))
                    scheduler.record_hour(root, polled, observation, now - started + wait)
                except (OSError, ValueError, TypeError, KeyError) as e:
                    say(f"Training scheduler: could not record poll ({type(e).__name__})")
                if regular and now >= next_maintenance:
                    next_maintenance = now + HOUR_S
                    _maintenance(root, say)
                elif regular and report_due:
                    _research_report(root, say)
                report_due = report_due and not regular
        if hold and hold != said:
            say(hold)
        said = hold
        if regular:   # a held look keeps the regular cadence; maintenance and reports wait for the hold to clear
            next_regular = time.monotonic() + TRAINING_POLL_S
        (wake if wake is not None else stop).wait(min(delay, max(0, next_regular - time.monotonic())))


def _project_round_results(root: Path, status: Status) -> None:
    """Repair the history projections from committed round results. The training lock is held."""
    from sqlite3 import Error as SQLiteError

    from tools import desk_db

    pending = status.get("pending_round_results")
    if not pending or desk_db.write(Path(root), "round_results", pending) != len(pending):
        return
    projected = dict(status)
    projected.pop("pending_round_results")
    try:
        write_status(root, projected)
    except (OSError, SQLiteError):
        return
    status.pop("pending_round_results")


def _finish(root: Path, status: Status, outcome: str, now: float, retry_s: Optional[float] = None, **more: Any) -> None:
    """outcome: winner, kept, nothing or failed. An agent-only job leaves the last verdict on the page; a full round
    with nothing new says so (B206: full=True). retry_s: a stopped job starts again from then instead of after RETRY_S."""
    status.update(state=outcome, step=None)
    status.pop("retry_s", None)
    if retry_s is not None:
        status["retry_s"] = retry_s
    if outcome == "failed":
        status["failed_s"] = now
    else:
        status.pop("failed_s", None)   # a finished round clears the old stop time, so it cannot hold the next one
    if outcome != "nothing" or more.get("full"):
        status["verdict"] = {"outcome": outcome, "finished_s": now, "report": more.get("report"),
                             "message": more.get("message")}
    measurement = measurement_recover(status.pop("measurement", None))
    if (measurement is not None and measurement["started_s"] == status.get("started_s")
            and measurement.get("dispatch_id") == status.get("dispatch_id")
            and measurement.get("origin") == status.get("origin")
            and isinstance(status.get("log"), str) and measurement.get("log_id") == Path(status["log"]).name):
        message = more.get("message")
        state = ("paused" if message == PAUSED else "interrupted" if message == STOPPED
                 or message == "Shutdown requested between training steps" else
                 outcome if outcome in ("failed", "deferred") else "succeeded")
        if state == "succeeded" and measurement["stages"].get("learning round", {}).get("state") == "partial":
            state = "partial"
        measurement.update(state=state, outcome=outcome, reason=message, source_s=now)
        if message != STOPPED:  # recovery observed a dead process, not its actual end time
            measurement["finished_s"] = now
        for item in measurement["stages"].values():
            if item["state"] == "running":
                measurement["ordinal"] += 1
                item.update(state="interrupted", source_s=now, ordinal=measurement["ordinal"],
                            reason="attempt_ended_without_stage_result")
                measurement_receipt(measurement, "boundary", item)
        for name, node in measurement.get("graph", {}).get("nodes", {}).items():
            if node["admission"] == "pending" and state in ("failed", "interrupted", "partial", "deferred"):
                measurement_admit(measurement, name, now, admission="blocked", reason="attempt_ended")
        try:
            child = _read(round_file(root)).get("measurement")
        except Exception:  # evidence remains optional even during stale-round recovery
            child = None
        embedded = measurement.pop("child", None)
        for candidate in (child, embedded):
            accepted = measurement_recover(candidate)
            if matching_measurement(measurement, accepted):
                measurement["child"] = accepted
                break
        measurement_receipt(measurement, "boundary", dict(stage="attempt finish", source_s=now, state=state,
                                                         parent=None, lane=None, outcome=outcome, reason=message))
        status["measurement"] = measurement
    else:
        measurement = None
    trail = status.pop("trail", None)
    if trail is not None:   # every job, one line in rounds.jsonl, for the training page (tools/training_page.py)
        started = status.get("started_s")
        started = started if isinstance(started, (int, float)) else now
        previous = status.get("timings")
        previous = previous if isinstance(previous, dict) else {}
        measured = {name: round(pair[1] - pair[0], 3) for name, pair in previous.items()
                    if isinstance(pair, list) and len(pair) == 2 and all(isinstance(t, (int, float)) for t in pair)
                    and started <= pair[0] <= pair[1] <= now}
        line = {"started_s": status.get("started_s"), "finished_s": now, "reason": status.get("reason"),
                "outcome": outcome, "message": more.get("message"), "report": more.get("report"),
                "log": status.get("log"), "steps": trail, "dispatch_id": status.get("dispatch_id"),
                "timings_s": measured, "learning_inputs": status.get("learning_inputs"),
                "origin": status.get("origin"), "finish_id": uuid4().hex}
        if isinstance(measurement, dict):
            line["measurement"] = measurement
        status.setdefault("pending_round_results", []).append(line)
    write_status(root, status)
    _project_round_results(root, status)
    if outcome not in ("failed", *COMPASS_WAIT_STATES):
        try:   # free the worker spool of what only finished rounds used.
            from tools.worker_farm import controller as worker_farm
            worker_farm.prune_after_round(Path(root), now)
        except Exception:  # noqa: BLE001
            pass


def cadence_due(status: Status, name: str, now: float) -> bool:
    """Whether a step with a cadence runs in this round."""
    c = (status.get("cadence") or {}).get(name) or {}
    if not c.get("last_s"):
        return True   # never ran
    if CADENCE[name] == "week":
        return now - float(c["last_s"]) >= 7 * DAY_S
    if CADENCE[name] == "month":
        return time.localtime(float(c.get("month_s") or c["last_s"]))[:2] != time.localtime(now)[:2]
    return int(c.get("skipped") or 0) >= 1   # it sat out the last round


def schedule(root: Path, now: Optional[float] = None) -> list:
    """Per step with a cadence, when it last ran and when it runs next, for the Training page."""
    now = time.time() if now is None else now
    status = _read(status_file(root))
    day = lambda s: time.strftime("%a %d-%m %H:%M", time.localtime(s))  # noqa: E731
    out = []
    for name, every in CADENCE.items():
        c = (status.get("cadence") or {}).get(name) or {}
        last = c.get("last_s")
        if name in BENCHED:   # the Training page says they sit out; the files stay
            out.append({"step": name, "said": f"{CADENCE_SAID[name]}: benched (B267)",
                        "every": "benched (B267)", "last": day(float(last)) if last else None,
                        "next": "not in the round"})
            continue
        if every == "week":
            nxt = ("the next round" if not last or now - float(last) >= 7 * DAY_S
                   else f"the first round from {day(float(last) + 7 * DAY_S)}")
        elif every == "month":
            nxt = "the next round with new data" if cadence_due(status, name, now) else \
                "the first round next month, or the next round after an agent win, with new data"
        else:
            nxt = "the next round" if cadence_due(status, name, now) else "the round after next"
        out.append({"step": name, "said": CADENCE_SAID[name],
                    "every": {"other": "every other round", "week": "weekly", "month": "monthly or after a win"}[every],
                    "last": day(float(last)) if last else None, "next": nxt})
    for b in bench.page(root)["benched"]:   # the benched challengers, in the same card
        if b["kind"] in bench.AGENTS:
            continue   # B164b gives every agent the same monthly or after-win gate
        out.append({"step": b["said"], "said": f"benched since {b['since']}: lost {b['lost_in_a_row']} tests in a row; "
                    "one win brings it back", "every": f"every {bench.EVERY}th round (benched)", "last": b["last"],
                    "next": b["next"]})
    return out


def agent_recipe(root: Path, python: Path) -> str:
    """Fingerprint the actual agent environment without starting its interpreter."""
    env = python.parent.parent / "Lib" / "site-packages"
    packages = [p.replace("-", "_") for p in (*manifest.PACKAGES, "gymnasium", "sb3-contrib")]
    versions = {p: sorted(path.name for path in env.glob(f"{p}-*.dist-info")) for p in packages}
    try:
        interpreter = manifest.sha256(python)
    except OSError:
        interpreter = None
    return manifest.fit_inputs(root, [AGENT_ARGS, RPPO_ARGS, SAC_ARGS, interpreter],
                               (*AGENT_CODE, "requirements-agent.txt"), versions)


def round_history(root: Path) -> Path:
    return Path(root) / "logs" / "training" / "rounds.jsonl"


def free_ram_gb() -> float:
    """The memory free now, in GB (0 when it cannot be read)."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):   # MEMORYSTATUSEX
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in (
                    "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended_free"))]
            s = Status()
            s.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.free / 2 ** 30
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    except (OSError, ValueError, AttributeError):
        return 0.0


def desk_outcomes(root: Path, done: threading.Event, scope=None, *, producer_data=None,
                  inputs_sha256=None, calibration_sha256=None) -> Dict[str, Any]:
    """Desktops start at the other end of the coin list while outcomes.py works from the start, until
    done is set; a coin the store already holds goes to no desktop. Each unit is written once: publish and
    outcomes.coin skip a unit that is already in the store."""
    from tools import outcomes
    from tools.worker_farm import controller as worker_farm, training as adapter

    bound = outcomes.load_scope(root)
    if bound is None or (scope is not None and scope != bound):
        return {"kind": "outcomes", "mode": "blocked", "detail": "No current B341 outcome scope."}
    scope = bound
    store = Path(root) / "logs" / "training" / outcomes.HOME

    class Desks:   # training's adapter, plus cached(): what the Worker_local already wrote is not shipped
        def __getattr__(self, name: str) -> Any:
            return getattr(adapter, name)

        @staticmethod
        def cached(_root: Path, payload: Dict[str, Any]) -> bool:
            return all(outcomes._unit_ready(store / p) for p in adapter.expected_paths(payload))

    started, receipt = time.time(), {"kind": "outcomes", "mode": "local"}
    try:
        reading = worker_farm.validated(root)   # B360 farm fix: before profile(); a change from here on stops every lease
        farm = worker_farm._peers_for(Path(root), adapter, set(adapter.KINDS))   # exactly this round's code, or no offer
        if isinstance(farm, str):
            receipt["detail"] = farm
            worker_farm.say_idle(root, "outcome", farm)
        else:
            share, manifest, hosts = farm
            receipt.update(release=manifest["release_id"], made=int(started))
            options = {}
            if producer_data is not None:
                from engine.learning.compass_producer_inputs import verify_content
                from tools.worker_farm.parity_work import ProducerView

                class OutcomeView(ProducerView):
                    def verify_payload(self, payload):
                        names = [item["path"].removeprefix("data/") for item in payload["inputs"]]
                        verify_content(self.path, {name: self.pins[name] for name in names})
                        if done.is_set():
                            raise ValueError("the local Compass outcome publisher finished")

                options["data_view"] = OutcomeView(producer_data, inputs_sha256, calibration_sha256)
            payloads = adapter.plan_outcomes(root, scope=scope, **options)[::-1]
            result = worker_farm.dispatch(root, share, manifest, hosts, Desks(), payloads, hold=done.is_set,
                                          reading=reading, **options)
            receipt.update(mode="distributed" if result["remote_units"] else "local", planned_jobs=len(payloads), **result)
    except Exception as e:  # noqa: BLE001  the Worker_local makes whatever the desktops did not
        receipt["detail"] = f"Worker desktops failed ({type(e).__name__})"
        worker_farm.say_idle(root, "outcome", f"offering it failed ({type(e).__name__}: {e})")
    receipt["elapsed_s"] = round(time.time() - started, 2)
    try:
        worker_farm.sf.save(worker_farm.sf.beneath(root, worker_farm.STATUS), receipt)
    except OSError:
        pass
    return receipt


def compass_job(root, reason, *, run=subprocess.run, clock=time.time, locked=False, dispatch_id=None,
                shutdown=None):
    """The new dashboard entry point, under the same lock as the historical job."""
    from engine.demo import compass_journal
    from engine.learning import comparison_costs, compass_preflight, compass_round, compass_windows, entry_search
    from engine.learning import paired_preparation, strategy_choices, teaching

    root = Path(root)
    lock = None if locked else runlock.acquire(lock_file(root), attempts=5)
    if lock is None and not locked:
        return 0
    try:
        status = _read(status_file(root))
        _project_round_results(root, status)
        compass_round.recover_pending(root)
        previous = status.get("compass_round") or {}
        if dispatch_id and previous.get("dispatch_id") == dispatch_id and not status.get("resume"):
            folder = compass_round.directory(root, previous["round_id"])
            record = compass_round.completed(folder)
            if record and (comparison_costs.is_simulation(record) or (record.get("no_demo") and not record.get("engine")) or record.get("demo_waits")
                           or compass_round.publish_pending(root, folder)):
                return 0

        code_root = frozen_round.code_root(root).resolve()
        if code_root.parent != frozen_round.home(root).resolve():
            raise RuntimeError("Compass requires the dashboard's frozen code copy")
        code = fingerprint(code_root, settings_root=root)
        resume = status.get("resume")
        started = clock()
        fresh = resume is None
        if fresh:
            try:
                frozen = strategy_choices.freeze(root)   # Freeze the choices once for use on every resume.
            except (OSError, ValueError) as error:
                _finish(root, status, "failed", started, message=f"No round started. {error}"[:200])
                return 1
            resume = {"compass_id": uuid4().hex, "id": started, "code": code, "reason": reason,
                      "frozen_copy": code_root.name,
                      "strategies": frozen["strategies"]}
            if ENGINE:
                resume["engine"] = 1
                resume["demo_off"] = sorted(strategy_choices.demo_off(root, "model"))   # the owner's switches of this moment, before anything reads them
                resume["claude"] = strategy_choices.claude_on(root)
                resume["ideas_lost"] = status.pop("ideas_lost", None)
                if strategy_choices.training_on(root, strategy_choices.HMM):
                    resume["hmm_trial"] = True
            elif (root / paired_preparation.PRE_EXAM / paired_preparation.COMPARISON_APPROVAL).exists():
                resume["paired_mode"] = frozen["paired_mode"] = comparison_costs.MODE
            elif not (root / paired_preparation.PRE_EXAM / paired_preparation.APPROVAL).exists():
                resume["research"] = frozen["research"] = True   # Include measured and estimated costs in research.
        elif (not resume.get("compass_id") or resume.get("code") != code or resume.get("reason") != reason
              or resume.get("frozen_copy") != code_root.name):
            raise RuntimeError("the interrupted round requires its original job, code and checkpoint")
        folder = compass_round.directory(root, resume["compass_id"])
        os.environ[ROUND_COSTS] = str(folder)   # this round and its steps read the costs it froze
        if fresh:   # on record before the checkpoint: a pause can come long before round.json
            status.pop("faults", None)   # they belong to an earlier round
            compass_round.write_once(folder / strategy_choices.RECEIPT, frozen)
        log = root / "logs" / "training" / f"auto_train_{folder.name}.log"
        origin = "manual"
        dispatch_attempt = None
        if dispatch_id:
            dispatch = scheduler_store.read_job(root, dispatch_id) or {}
            origin, dispatch_attempt = dispatch.get("origin") or "scheduler", dispatch.get("attempts")
        attempt = {"round_s": resume["id"], "started_s": started,
                   "attempt_id": f"{dispatch_id or log.name}:{started}"}
        measurement = dict(schema=1, run_id=uuid4().hex, dispatch_id=dispatch_id, attempt=dispatch_attempt,
                           log_id=log.name, started_s=started, resume_id=resume["id"], origin=origin,
                           scope="full", state="running", source_s=started, ordinal=0, stages={})
        measurement_open(measurement, "scheduler", "compass")
        status.update(state="running", step="preparing Compass round", reason=reason, started_s=started, log=str(log),
                      resume=resume,
                      origin=origin, measurement=measurement, round_pin=code_root.name, timings={},
                      trail=[["preparing Compass round", started]])
        if dispatch_id:
            status["dispatch_id"] = dispatch_id
        else:
            status.pop("dispatch_id", None)
        status.pop("learning_inputs", None)
        status.pop("retry_s", None)
        status.pop("failed_s", None)
        previous_progress = status.pop("compass_progress", None)
        if not fresh and (previous_progress or {}).get("parts"):
            status["compass_progress"] = {"parts": previous_progress["parts"]}
        if "archive_inputs" not in resume:
            status.pop("compass_inputs", None)
        if (status.get("verdict") or {}).get("outcome") in ("failed", *COMPASS_WAIT_STATES):
            status.pop("verdict")
        round_file(root).unlink(missing_ok=True)
        write_status(root, status)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as out:
            env = {**os.environ, frozen_round.ROUND_ID_ENV: str(resume["id"]),
                   **{name: str(CPUS) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}

            def check():
                if shutdown is not None and shutdown.is_set():
                    raise Interrupted()
                if paused(root) is not None:
                    raise Paused()

            def end_stage():
                name = status.get("step")
                if measurement["stages"].get(name, {}).get("state") == "running":
                    at = clock()
                    measurement_stage(measurement, name, "succeeded", at)
                    status["timings"][name].append(at)

            def stage(name):
                check()
                end_stage()
                at = clock()
                status["step"] = name
                status["trail"].append([name, at])
                status["timings"][name] = [at]
                measurement_admit(measurement, name, at, scope="compass", admission="admitted")
                measurement_stage(measurement, name, "running", at)
                write_status(root, status)
                print(name, file=out, flush=True)

            def command(*args):
                check()
                args = frozen_round.code_args(root, args)
                result = run([str(a) for a in args], cwd=str(root), stdout=out, stderr=subprocess.STDOUT, env=env)
                if result.returncode:
                    check()
                    script = Path(args[2]).name
                    from engine.learning import rule_test

                    if script in ("rule_test.py", "outcomes.py") and result.returncode == rule_test.DEFERRED:
                        raise MemoryError(f"{script} is waiting for commit memory")
                    raise RuntimeError(f"{script} returned {result.returncode}")

            mode = resume.get("paired_mode")
            frozen_choices = compass_round.read(folder / strategy_choices.RECEIPT) or {}
            if not fresh and frozen_choices.get("strategies") != resume.get("strategies"):
                raise ValueError("the strategies this round froze when it started are missing or were changed")
            if mode not in (None, comparison_costs.MODE) or frozen_choices.get("paired_mode") != mode:
                raise ValueError("the round requires its original comparison mode")
            research = resume.get("research")
            if research not in (None, True) or frozen_choices.get("research") != research:
                raise ValueError("the round requires its original research mode")
            record = compass_round.completed(folder)
            if record is None and resume.get("engine"):
                from engine.learning import engine_round

                last_publish = float("-inf")
                part_stage = None

                def step_progress(done, total, *, part=None, labels=None, detail_only=False, **counts):
                    nonlocal last_publish, part_stage
                    at, last = clock(), status.get("compass_progress") or {}
                    step = status["step"]
                    parts = last.get("parts", {})
                    same = last.get("step") == step
                    if part is not None:
                        if part_stage != step:
                            parts[step] = {}
                            part_stage = step
                        row = parts[step].setdefault(part, {})
                        row.update(done=done, total=total, **counts)
                        if labels is not None:
                            row["labels"] = labels
                    summary = last if same and detail_only else {
                        "step": step, "done": 0 if detail_only else done, "total": 0 if detail_only else total, **counts,
                        "started_s": last["started_s"] if same else at,
                    }
                    summary.update(updated_s=at, part=part, parts=parts)
                    status["compass_progress"] = summary
                    if at - last_publish >= 2:
                        last_publish = at
                        try:
                            write_status(root, status, best_effort=True)
                        except OSError:
                            pass   # the existing stage writes still carry the progress

                record = engine_round.run(root, folder, resume, stage=stage, check=check, clock=clock, threads=min(4, _workers(status)),
                                          progress=step_progress, keep=lambda: write_status(root, status))
            elif record is None:
                receipt = resume.get("archive_inputs")
                unfrozen = "cohort" not in resume
                if unfrozen and ("data_cutoff_ms" in resume or (folder / "round.json").exists()
                                 or compass_round.staged_inputs(folder)):
                    raise ValueError("the interrupted round requires its original Compass cohort checkpoint")
                if not unfrozen and receipt is None:
                    raise ValueError("the frozen Compass cohort requires its original monthly archive receipt")
                if research:
                    seal = {"windows": compass_windows.approved_paired()}
                    print("Research round: no strict paired evidence on this desk. Measured and estimated costs; it can never become the best model.",
                          file=out, flush=True)
                else:
                    stage("verify paired preparation")
                    seal, *_ = paired_preparation.prepare(root, folder, resume, check)

                if receipt is None:
                    at = clock()
                    progress = status["compass_progress"] = dict(done=0, total=0, started_s=at, updated_s=at)
                    stage("refresh complete monthly archives")

                    def archive_progress(done, total):
                        at = clock()
                        publish = total != progress["total"] or at - progress["updated_s"] >= 2
                        progress.update(done=done, total=total)
                        if publish:
                            progress["updated_s"] = at
                            write_status(root, status)

                    try:
                        receipt = compass_round.call_archive_preparer(
                            compass_round.prepare_inputs, root, started, allow_download=config.AUTO_TRAIN,
                            check=check, progress=archive_progress)
                    finally:
                        progress["updated_s"] = clock()
                        write_status(root, status)
                    status["compass_inputs"] = receipt
                    if receipt.get("status") != "ready":
                        check()
                        raise compass_windows.Deferred(f"monthly archive preparation is {receipt.get('status', 'invalid')}")
                    archive_ms = compass_round.archive_cutoff(receipt)
                    if not 0 < archive_ms <= int(started * 1000):
                        raise ValueError("the monthly archive ends after the round started")
                    resume["archive_inputs"] = receipt
                    write_status(root, status)
                elif unfrozen:
                    stage("revalidate monthly archive intake")
                    receipt = compass_round.readmit_inputs(root, receipt)
                if unfrozen:
                    archive_ms = compass_round.archive_cutoff(receipt)
                    stage("preflight complete Compass windows")
                    windows = {phase: span[:] for phase, span in seal["windows"].items()}
                    cohort = compass_preflight.compass_cohort(root, archive_ms, receipt=receipt, allow_download=config.AUTO_TRAIN,
                                                              check=check, skip=resume.get("skip"),
                                                              failed=resume.setdefault("failed_files", {}),
                                                              windows=windows)
                    paired_preparation.require_calendar(cohort, seal["windows"])
                    for month, coins in sorted(entry_search._left_out(cohort["months"]).items()):
                        print(f"Left out of {month}, for every model alike: " + "; ".join(coins.values()), file=out, flush=True)
                    for note in cohort.get("notes", ()):
                        print(f"Note: {note}", file=out, flush=True)
                    for month, coins in cohort.get("stopped_trading", {}).items():
                        print(f"Stays in {month} up to its last trade: " + "; ".join(coins.values()), file=out, flush=True)
                stage("verify frozen monthly archives")
                if unfrozen or not compass_round.staged_inputs(folder):
                    compass_round.verify_inputs(root, receipt)
                if unfrozen:
                    check()
                    cutoff_ms = int(clock() * 1000)
                    if archive_ms > cutoff_ms:
                        raise ValueError("the monthly archive ends after the round's freeze clock")
                    readmitted = receipt != resume["archive_inputs"]
                    resume.update(data_cutoff_ms=cutoff_ms, cohort=cohort, archive_inputs=receipt)
                    status["compass_inputs"] = receipt
                    write_status(root, status)
                    if readmitted:
                        print("Re-admitted validated monthly archives before Compass cohort freeze", file=out, flush=True)
                record = compass_round.run(root, folder, resume, attempt, cpus=_workers(status), run=command, stage=stage,
                                           check=check, clock=clock, desk_outcomes=desk_outcomes)
            end_stage()
            if record.get("paired_mode") != mode:
                raise ValueError("completion differs from the round's original comparison mode")
            summary = {**record, "dispatch_id": dispatch_id}
            if mode == comparison_costs.MODE:
                if compass_round.completed(folder) != record:
                    raise ValueError("the comparison has no verified Training completion")
                message = "Compass comparison simulation finished. See the Training report."
            elif record.get("demo_waits"):   # an adaptive model: its account opens with the version of Demo that can follow it
                message = compass_round.read(folder / "exam.json")["verdict"]["said"][:500]
            elif record.get("no_demo") and not record.get("engine"):
                message = "Compass round completed. No strategy is on the winners list, so the model takes no trades and gets no Demo account."
            else:
                # A failed paper write keeps this exact resume.
                status.update(state="publishing", step="publishing Compass paper account")
                write_status(root, status)
                paper = compass_round.publish_pending(root, folder)
                summary["account_id"] = paper["account_id"]
                message = (f"Demo policy published. {paper['account']}" if record.get("engine")
                           else f"Compass round completed. {paper['account']} is ready.")
        status.update(code=code, round_s=record["completed_ms"] / 1000, compass_round=summary)
        status.pop("resume", None)
        status.pop("faults", None)
        status.pop("changed_rounds", None)
        measurement_close(measurement, "compass")
        _finish(root, status, "completed", clock(), report=str(folder / "report.json"), full=True,
                message=message)
        return 0
    except teaching.Fails as error:   # finished, with nothing learned; the next round comes when it is due, or when the code changes
        now = clock()
        status.update(code=code, round_s=now)
        status.pop("resume", None)
        status.pop("faults", None)
        status.pop("changed_rounds", None)
        measurement_stage(measurement, status["step"], "failed", now, reason="teaching_does_not_work")
        _finish(root, status, "nothing", now, report=str(folder / compass_round.TEACHING), full=True, message=str(error))
        return 0
    except (compass_windows.Deferred, compass_journal.EvidenceGap) as error:
        now, dropped, skip = clock(), None, {}
        if (bad := getattr(error, "bad", None)) and not (folder / paired_preparation.SCOPE).exists():
            skip = compass_preflight.third_time(resume, status["step"], bad)
            try:   # {} when the round never got to a coin list
                compass_preflight.limit({**resume.get("skip", {}), **skip}, {*(resume.get("cohort") or {}).get("coins", ())})
            except compass_preflight.TooMany as many:
                error, skip = many, {}
        if isinstance(error, compass_preflight.TooMany):
            pause(root, now, why=str(error)[:500])
            _finish(root, status, "failed", now, retry_s=now, message=f"Training paused itself, it needs a look: {error}"[:600],
                    report=status.get("log"))
            return 1
        if skip:
            # The frozen coin list falls, so the round goes on in a new folder; every finished coin-month is reused.
            dropped, resume["compass_id"] = folder, uuid4().hex
            resume["skip"] = {**resume.get("skip", {}), **skip}
            compass_round.write_once(compass_round.directory(root, resume["compass_id"]) / strategy_choices.RECEIPT,
                                     compass_round.read(folder / strategy_choices.RECEIPT))
            for name in ("cohort", "data_cutoff_ms"):
                resume.pop(name, None)
        if "cohort" not in resume:
            # A later archive or a repaired input can make an unfrozen cohort admissible.
            resume.pop("archive_inputs", None)
        measurement_stage(measurement, status["step"], "deferred", now, reason="waiting_for_evidence")
        retry = now + (60 if skip else getattr(error, "retry_s", RETRY_S))
        _finish(root, status, "deferred", now, retry_s=retry,
                message=f"Compass waiting for admissible evidence: {error}", report=status.get("log"))
        if dropped is not None:
            shutil.rmtree(dropped, ignore_errors=True)
        return 1
    except Paused:
        if status.get("resume"):
            status["resume"]["pause_checkpoint"] = True
        now = clock()
        _finish(root, status, "paused", now, retry_s=now, message=PAUSED, report=status.get("log"))
        return 0
    except Interrupted:
        now = clock()
        retry = now + _stop_wait(status, now)
        status["stops"] = [s for s in status.get("stops") or () if now - s < DAY_S] + [now]
        _finish(root, status, "stopped", now, retry_s=retry, message=STOPPED, report=status.get("log"))
        return 1
    except training_store.StoreWriteError:
        # A failed write must recover from the last durable transaction.
        raise
    except (MemoryError, OSError, sqlite3.OperationalError) as error:   # OSError includes timeouts and a full disk
        if "measurement" not in locals() or status.get("state") == "publishing":
            print(f"Compass: {type(error).__name__}: {error}", flush=True)
            return 1
        now, step = clock(), status["step"] or ""
        retry = now + _fault_wait(status, error, temporary=True)
        message, outcome = f"{type(error).__name__}: {error}"[:200], "deferred"
        if isinstance(error, MemoryError):
            message += ". Finished parts are kept"
            if step.startswith(("replay the historical", "verify exit outcomes")):
                message += f". The next try uses {_workers(status)} workers"
        elif not _passes(error) and (count := status["faults"]["count"]) > FAULTS_MOST:
            message, outcome = f"The same fault {count} times in a row, it needs a repair. Finished work is kept. {message}", "failed"
        if step in measurement["stages"]:
            measurement_stage(measurement, step, outcome, now, reason=type(error).__name__)
        _finish(root, status, outcome, now, retry_s=retry, message=message, report=status.get("log"))
        return 1
    except Exception as error:
        message = f"{type(error).__name__}: {error}"[:200]
        if isinstance(error, compass_round.InputsChanged):
            status.pop("resume", None)
            if isinstance(error, compass_round.IdeasLost):
                status["ideas_lost"] = str(error)      # the round that begins now goes without discovery
            status["changed_rounds"] = status.get("changed_rounds", 0) + 1   # a new round each time, but not for ever
            if status["changed_rounds"] >= CHANGED_MOST:
                pause(root, why=f"the files a round reads changed during {status['changed_rounds']} rounds in a row, something writes in Market-Data while it runs. The last: {error}"[:300])
        if "measurement" in locals() and (status.get("state") != "publishing"):
            if status.get("step") in measurement["stages"]:
                measurement_stage(measurement, status["step"], "failed", clock(), reason=type(error).__name__)
            now = clock()
            _finish(root, status, "failed", now, retry_s=now + _fault_wait(status, error, temporary=False),
                    message=message, report=status.get("log"))
        else:
            print(f"Compass: {message}", flush=True)
        return 1
    finally:
        runlock.release(lock)


def _legacy_compass_retry(status: Status) -> bool:
    failed = status.get("failed_s")
    verdict = status.get("verdict") or {}
    return (status.get("state") == "failed" and isinstance(failed, (int, float))
            and status.get("retry_s") == failed + DAY_S
            and (verdict.get("message") or "").startswith("Compass waiting for admissible evidence: "))


def next_try(status: Status) -> Optional[float]:
    """Job 8: when a failed or stopped round may start again (seconds), as due() waits for it: from then on, at the
    watcher's next check. None when the last round did not fail."""
    if status.get("state") in COMPASS_WAIT_STATES:
        return status.get("retry_s")
    if status.get("state") != "failed":
        return None
    if _legacy_compass_retry(status):
        return status["failed_s"] + RETRY_S
    return status.get("retry_s") or status.get("failed_s", 0) + RETRY_S


def pause_message(root: Path, hold: dict, status: Status | None = None) -> str:
    """Only acknowledge a completed checkpoint after the scheduler releases the training lock."""
    if runlock.is_locked(lock_file(root)):
        return "Pause requested. Saving progress. Wait before shutting down."
    if hold.get("why"):
        return f"Training paused itself, it needs a look: {hold['why']}. When that is repaired, press Resume training."
    if status is None:
        status = _read(status_file(root))
    if (status.get("resume") or {}).get("pause_checkpoint") and (status.get("verdict") or {}).get("message") == PAUSED:
        return "Training checkpoint saved. You can shut down and resume after restarting."
    if status.get("state") == "running":
        return "Training stopped before confirming its checkpoint."
    ms = hold.get("since_ms")
    since = time.strftime("%d-%m %H:%M", time.localtime(ms / 1000)) if ms else "now"
    return f"Training paused by you since {since}. Resume training to continue."


def banner(root: Path) -> Optional[Dict[str, Any]]:
    """What the dashboard shows: {kind, id, text, more, date, report}, or None. id changes with every new message."""
    status = _read(status_file(root))
    day = lambda s: time.strftime("%d-%m %H:%M", time.localtime(s or 0))  # noqa: E731
    hold = paused(root)
    if hold is not None:   # the owner's pause, above every other training message
        since = day((hold.get("since_ms") or 0) / 1000) if hold.get("since_ms") else "now"
        return {"kind": "paused", "id": f"paused-{hold.get('since_ms')}", "date": since, "report": status.get("log"),
                "more": "", "paused": True,
                "text": pause_message(root, hold, status)}
    if status.get("state") == "publishing":
        started = status.get("started_s")
        return {"id": f"publishing-{started}", "date": day(started), "report": status.get("log"), "more": "",
                "kind": "running", "paused": False, "text": "Compass round completed. Demo account publication is pending."}
    if status.get("state") == "running":
        started = status.get("started_s")
        out = {"id": f"running-{int(started or 0)}", "date": day(started), "report": status.get("log"), "more": ""}
        prog = replay_progress(root)
        if runlock.is_locked(lock_file(root)):
            step = _read(round_file(root)).get("step") or status.get("step") or "starting"
            return {**out, "kind": "running", "paused": False, "text": f"Training running (step {step})"
                    + (f", {prog[0]} of {prog[1]} coins done" if prog else "")}
        kind = "stopped" if (status.get("resume") or {}).get("compass_id") else "failed"
        return {**out, "id": f"stopped-{int(started or 0)}", "kind": kind, "paused": False,
                "text": "Training was stopped before it finished. Next try in about an hour."
                + (f" It resumes: {prog[0]} of {prog[1]} coins done." if prog else "")}
    v = status.get("verdict")
    if not v:
        return None
    again, prog = next_try(status), replay_progress(root)
    then = f" Next try from {day(again)}." if again else ""
    then += f" It resumes: {prog[0]} of {prog[1]} coins done." if again and prog else ""
    text = {"winner": WINNER, "kept": KEPT, "nothing": v.get("message") or NOTHING, "completed": v.get("message")}.get(v["outcome"]) or (
        "Training was paused by you; it goes on where it stopped at the next look." if v.get("message") == PAUSED
        else "Training was stopped before it finished." + then if v.get("message") == STOPPED
        else (v.get("message") or "Training is waiting for its next try") + "." + then if v["outcome"] == "deferred"
        else f"Training failed: {v.get('message') or 'see the report'}." + then)
    more = ("The bots read a model when they start: stop and start Demo and Live to use it. It only watches."
            if v["outcome"] == "winner" else "")
    return {"kind": v["outcome"], "id": f"{v['outcome']}-{int(v.get('finished_s') or 0)}", "text": text, "more": more, "paused": False,
            "date": day(v.get("finished_s")), "report": v.get("report")}


def limit_cpus() -> None:
    """This process and everything it starts: at most CPUS processors, so the bots keep the rest."""
    if os.name != "nt":
        return
    import ctypes
    from tools.worker_farm.resources import pool_lead_training_cores

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(),
                                  cpu_mask(os.cpu_count() or 1, pool_lead_training_cores() or CPUS))


def cpu_mask(n: int, cpus: int) -> int:
    """Use every other logical processor when there are at least twice as many as requested,
    else the first `cpus`."""
    return sum(1 << (2 * k) for k in range(cpus)) if n >= 2 * cpus else (1 << min(cpus, n)) - 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The training the dashboard starts by itself.")
    ap.add_argument("--job", action="store_true", help="run one training now")
    ap.add_argument("--reason", default="week", choices=("code", "candles", "week", "agent"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--job-id")
    ap.add_argument("--attempt", type=int, default=0)
    a = ap.parse_args(argv)
    if not a.job:
        ap.error("the dashboard starts this with --job")
    with ExitStack() as caps:
        caps.enter_context(frozen_round.held(ROOT))
        farm = a.root / "state" / "worker_farm.json"
        if farm.is_file():
            try:
                from tools.worker_farm import resources, spool
                from tools.worker_farm import controller as worker_farm

                configured, _ = worker_farm.validated(a.root)
                if (spool.get(farm) or {}).get("enabled") is True or (
                        configured and configured["schema"] == worker_farm.POOL_SCHEMA):
                    # Idle priority lets the local worker yield CPU time to Live,
                    # Demo and the dashboard (Normal) go first, and the free-RAM floor still steps the ceiling down.
                    ceiling_file = a.root / "logs" / "training" / "worker_farm" / "worker_local_ceiling.json"   # the
                    seen: Dict[str, Any] = {}   # coordinator's ceiling, under its old name (machines() reads it)
                    own = worker_farm.roles(a.root)[0]   # the profile's coordinator; the Worker_local in schema 1

                    def said(cap, reason):   # one line per change of the Worker_local Training ceiling, and a receipt
                        print(f"B224 {resources.NAMES.get(own, own)} Training ceiling {cap}%: {reason}", flush=True)
                        seen.update(cap_pct=cap, reason=reason, at=int(time.time()))
                        spool.save(ceiling_file, seen)

                    def used(pct):   # what Training really used of the Worker_local, for the dashboard's warnings
                        seen.update(cpu_share_pct=pct, at=int(time.time()))
                        spool.save(ceiling_file, seen)
                    cap = resources.cap_training_process(a.root, maximum_pct=None, used=used, role=own,
                                                         desks=lambda: worker_farm.desk_state(a.root), said=said)
                    ceiling = caps.enter_context(cap)["cap_pct"]
                    print(f"Local Training CPU ceiling {ceiling}%", flush=True)
            except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
                os.environ["OKX_B175_LOCAL_ONLY"] = "1"
                print(f"CPU cap unavailable ({type(exc).__name__}). Local Training uses its normal limits.", flush=True)
        limit_cpus()
        print(f"Compass CPU training ({free_ram_gb():.0f} GB free, {CPUS} processors for the round)", flush=True)
        shutdown = threading.Event()
        with runlock.stop_signals(shutdown):
            if a.job_id:
                return scheduler.execute(a.root, a.job_id, a.attempt,
                                         lambda reason: compass_job(a.root, reason, locked=True,
                                                                    dispatch_id=a.job_id, shutdown=shutdown))
            return compass_job(a.root, a.reason, shutdown=shutdown)


if __name__ == "__main__":
    sys.exit(main())
