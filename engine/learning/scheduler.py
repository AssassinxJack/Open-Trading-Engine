"""Reconcile Training inputs with local job receipts."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import config
import runlock
from engine.learning import scheduler_store, training_store
from engine.learning.scheduler_store import (
    FORCE_SOURCE, HISTORY, LEARNING_POLL, read_job, read_jobs, read_poll, state_path,
)
from log_io import append_jsonl, read_jsonl
from state import atomic_write, read_json_object

HOUR = 3600
DAY = 24 * HOUR
LEASE = 120
JOB_RETRIES = 2   # jobs other than the full round: retried at most this often a day (B304: the full round has no cap)
HEARTBEAT = 30
RAM_RESERVE = 4
MAX_CPU_BUSY = .80
EVENT_REPORTS = {"training_events": "logs/training/training_events.json",
                 "demo_inactivity": "logs/training/demo_inactivity.json",
                 "live_eligibility": "logs/paper_lab/live_eligibility.json",   # report only, never admits
                 "b240_eligibility": "logs/paper_lab/b240/live_eligibility.json"}   # B240 phase 1: its own report only
NEW_ROUND_FREE_GB = 25   # no new round under this; one that already started may go on
COOLDOWN = {"selector_refit": DAY, "training_events": 300, "demo_inactivity": 300, "live_eligibility": 6 * HOUR,
            "b240_eligibility": HOUR, "research_daily": DAY, "nightly_tests": 12 * HOUR}
from tools.paths import CONSUMERS, code_bytes  # noqa: E402  B351: the round's consumers, owned by tools/paths.py
OUTPUTS = {
    "full_round": ("state/auto_train.json", "logs/training/strategy_selector.json"),
    "selector_refit": ("logs/training/strategy_selector.json", "logs/training/selector_policies.json"),
    "candidate_eval": ("logs/training/selector_discoveries.json",),
    "research_daily": ("logs/training/research_daily.json",),
    "nightly_tests": ("logs/training/nightly_tests.json",),
    **{kind: (path,) for kind, path in EVENT_REPORTS.items()},
}
# kinds that run beside a round on their own lock (state/research.lock), one at a time. They read Live/Demo logs
# and whole (atomically replaced) files and write only their own report, never a file a round reads. Every other kind
# still needs the round's training.lock.
OVERLAP = frozenset(EVENT_REPORTS)
FORCE_REASON = "owner requested a full round"


def read(path):
    path = Path(path)
    if path.parent.name == "state":
        if path.name == "jobs.json":
            return read_jobs(path.parent.parent)
        if path.name == LEARNING_POLL.name:
            return read_poll(path.parent.parent)
    return read_json_object(path, default={})


def _code(root):   # a job's child scripts run from its frozen copy (tools/frozen_round.py), else the bot folder
    from tools import frozen_round

    return frozen_round.code_root(root)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dispatch_lock(root):
    return root / "state" / "jobs.lock"


def research_lock(root):
    return Path(root) / "state" / "research.lock"


def save(root, records):
    def legacy_writer(previous):
        status = training_store.read_summary(Path(root) / "state" / "auto_train.json")
        if scheduler_store.legacy_snapshot(root, status):
            return True
        # A pre-store worker may be between reserve and execute, or between
        # publishing its final Training status and writing the scheduler receipt.
        return any(job["state"] in ("queued", "running") and job.get("lease")
                   for job in previous.values())

    scheduler_store.save_jobs(root, records, legacy_writer=legacy_writer)


LEDGER_BUSY = "ledger busy"   # a job whose ledger lines were not written; it is planned again


def record(kind, inputs, reason):
    return {"id": f"{kind}:{digest(inputs)}", "kind": kind, "inputs": inputs,
            "needs": {"cpus": config.TRAIN_THREADS if kind in ("full_round", "selector_refit") else 1,
                      "ram_gb": 2, "capability": "local"},
            "reason": reason, "state": "queued", "lease": None, "attempts": 0, "receipt": None}


def _pending_force(records):
    return next((job for job in records.values() if isinstance(job, dict) and job.get("source") == FORCE_SOURCE
                 and job.get("state") in ("queued", "running", "failed")), None)


def pending_force(root):
    return _pending_force(read_jobs(root))


def _active_job(records, now, research=False):
    """The live job in the round's slot, or with research=True in the B236 research slot."""
    return next((job for job in records.values() if job["state"] in ("queued", "running")
                 and (job["kind"] in OVERLAP) == research
                 and (job.get("lease") or {}).get("expires_s", 0) > now), None)


def _compass_finished(root, status, measurement):
    from engine.learning import comparison_costs, compass_round

    summary, verdict = status.get("compass_round"), status.get("verdict")
    if (status.get("resume") or measurement.get("scope") != "full" or measurement.get("state") != "succeeded"
            or measurement.get("outcome") != "completed" or measurement.get("dispatch_id") != status["dispatch_id"]
            or not isinstance(verdict, dict) or verdict.get("outcome") != "completed"
            or verdict.get("finished_s") is None or measurement.get("finished_s") != verdict["finished_s"]
            or not isinstance(summary, dict) or summary.get("dispatch_id") != status["dispatch_id"]):
        return False
    try:
        folder = compass_round.directory(root, summary.get("round_id"))
        if measurement.get("log_id") != f"auto_train_{folder.name}.log":
            return False
        record = compass_round.completed(folder)
        if (record is None or any(summary.get(name) != value for name, value in record.items())
                or status.get("round_s") != record["completed_ms"] / 1000):
            return False
        if comparison_costs.is_simulation(record) or (record.get("no_demo") and (not record.get("engine") or "account_id" not in summary)):
            return "account_id" not in summary
        if not compass_round.verify_paper(root, folder, record):
            return False
        paper = compass_round.read(folder / "paper.json")
        return bool(paper and paper.get("account_id") == summary.get("account_id"))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        return False


def _round_status_matches(job_id, attempt, status):
    measurement = status.get("measurement")
    if status.get("dispatch_id") != job_id or not isinstance(measurement, dict) or measurement.get("attempt") != attempt:
        return False
    if "dispatch_id" not in measurement and status.get("state") in ("winner", "kept", "nothing"):
        return True
    return measurement.get("dispatch_id") == job_id


def _recover_round(root, job, status, now):
    """Write the missing job receipt after the training lock has been released."""
    import auto_train as at

    measurement = status.get("measurement")
    if job["kind"] != "full_round" or not _round_status_matches(job["id"], job["attempts"], status):
        return False
    retry = at.next_try(status)
    if retry is not None:
        reason = (status.get("verdict") or {}).get("message")
        finish(root, job["id"], job["attempts"], "failed", now,
               status.get("log") or at.console_log(root), retry, reason)
        return True
    state = status.get("state")
    if state not in ("winner", "kept", "nothing") and not (
            state == "completed" and _compass_finished(root, status, measurement)):
        return False
    finished = (status.get("verdict") or {}).get("finished_s") or now
    finish(root, job["id"], job["attempts"], "done", finished, status.get("log") or at.console_log(root))
    return True


def close_stale(root, now):
    """Close a queued or running record whose lease lapsed two periods ago and whose process is gone, as failed
    with a retry. Dispatch lock held. While its slot's lock is held, only a full round that is not the dispatched round
    can be told apart, so other records wait for the lock to free."""
    import auto_train as at

    records = read_jobs(root)
    status = at._read(at.status_file(root))
    dispatched = status.get("dispatch_id")
    held = {False: runlock.is_locked(at.lock_file(root)), True: runlock.is_locked(research_lock(root))}
    closed = []
    for job in list(records.values()):
        lease = job.get("lease") or {}
        if job["state"] not in ("queued", "running") or not lease:
            continue
        if not held[False] and _recover_round(root, job, status, now):
            closed.append(job["id"])
            continue
        # execute() holds the training lock from before "running" until after finish(), so a running full
        # round without it has no process: close it now, not two lease periods later (a Force meanwhile was absorbed).
        dead = job["kind"] == "full_round" and job["state"] == "running" and not held[False]
        if not dead and lease.get("expires_s", 0) + LEASE > now:
            continue
        if held[job["kind"] in OVERLAP] and (job["kind"] != "full_round" or job["id"] == dispatched):
            continue
        cap = None if job["kind"] == "full_round" else JOB_RETRIES + 1
        retry = max(now, _retry_at(job, now, cap))   # the daily start cap still holds
        finish(root, job["id"], job["attempts"], "failed", now, at.console_log(root), retry,
               at.STOPPED if dead else "lease expired")
        closed.append(job["id"])
    return closed


def _force_running(job, now):
    return job["state"] == "running" and (job.get("lease") or {}).get("expires_s", 0) > now


def force_needs_poll(root):
    import auto_train as at

    try:
        job = pending_force(root)
    except scheduler_store.StoreUnavailable:
        return False
    return bool(job and job["state"] == "queued" and not job.get("lease")
                and config.AUTO_TRAIN and at.paused(root) is None)


def _pressed(job):
    """The owner pressed Train now after this request's last start."""
    return job.get("pressed_s", 0) > max(job.get("starts") or [0])


def _owner_wait(job):
    """A stopped owner round goes again RETRY_S after its last start, like any stopped round; a new press, at once."""
    import auto_train as at

    starts = job.get("starts") or []
    if (job.get("receipt") or {}).get("reason") == at.PAUSED:
        return job.get("retry_s", 0)
    return max(job.get("retry_s", 0), starts[-1] + at.RETRY_S if starts and not _pressed(job) else 0)


def _force_view(root, now, records, local_control, observation=None):
    import auto_train as at

    job = _pending_force(records)
    blocked = ("Automatic Training is disabled." if not config.AUTO_TRAIN else
               "Training is paused." if at.paused(root) is not None else "")
    stopped = ""
    if job and job["state"] == "failed" and not _pressed(job):   # the button stays usable; a press starts it now
        stopped = ("Your requested round stopped; it tries again from "
                   + time.strftime("%Y-%m-%d %H:%M", time.localtime(_owner_wait(job))) + ". Press to start it now.")
        job = None
    if job:
        if _force_running(job, now):
            return {"state": "running", "can_request": False, "message": "Your requested full round is running."}
        active = _active_job(records, now)
        if not blocked and active:
            blocked = ("The scheduler is starting your requested full round." if active is job else
                       f"Waiting for {active['kind']} ({active['reason']}) to finish.")
        if not blocked and _owner_wait(job) > now:
            blocked = "Round retry cooldown until " + time.strftime("%Y-%m-%d %H:%M.", time.localtime(_owner_wait(job)))
        if not blocked and observation and observation.get("force_id") == job["id"]:
            reason = observation.get("force_wait") or (not observation.get("launched") and observation.get("reason"))
            if reason:
                blocked = f"The last scheduler check reported “{reason}”."
        return {"state": "queued", "can_request": False,
                "message": f"Full round queued. {blocked or 'Waiting for the scheduler to check eligibility.'}"}
    active = _active_job(records, now)
    if active and active["kind"] == "full_round":
        running = active["state"] == "running"
        return {"state": "running" if running else "queued", "can_request": False,
                "message": f"A full Training round is already {'running' if running else 'starting'}."}
    return {"state": "idle", "can_request": local_control and not blocked,
            "message": blocked or stopped or ("Request the next eligible full round." if local_control else "Local dashboard control only.")}


def training_status(root, now, local_control):
    """The request and the most recent actual B189 poll, without probing or creating locks."""
    poll = read_poll(root)
    return {"force": _force_view(root, now, read_jobs(root), local_control, poll.get("observation")),
            "learning": {"reason": (poll.get("observation") or {}).get("reason") or "Waiting for the first scheduler poll.",
                         "last_poll_s": poll.get("observed_s"), "next_poll_s": poll.get("next_poll_s")}}


def request_force(root, now, *, wake=None):
    """Persist a single request under the same lock as reservation and finish."""
    guard = runlock.acquire(dispatch_lock(root), attempts=5)
    if guard is None:
        return 409, "Training scheduler is busy. Try again shortly.", None
    try:
        close_stale(root, now)   # a round killed with its lease still valid is not "running"
        records = read_jobs(root)
        poll = read_poll(root)
        view = _force_view(root, now, records, True, poll.get("observation"))
        if view["state"] != "idle":
            return (200 if view["state"] == "running" else 202), view["message"], view
        if not view["can_request"]:
            return 409, view["message"], view
        if (job := _pending_force(records)) and job["state"] == "failed":   # a press restarts his stopped request now
            job.update(retry_s=0, pressed_s=now)
        else:
            job = {**record("full_round", {"owner_request": uuid4().hex}, "week"), "source": FORCE_SOURCE, "updated_s": now}
        records[job["id"]] = job
        save(root, {job["id"]: job})
        view = _force_view(root, now, records, True)
    except scheduler_store.StoreUnavailable:
        return 409, "Training scheduler is busy. Try again shortly.", None
    finally:
        runlock.release(guard)
    if wake is not None:
        wake()
    return 202, view["message"], view


def settle_force(root, now):
    """Recover a round whose process exited before writing its receipt. Dispatch lock held."""
    import auto_train as at

    job = pending_force(root)
    lease = job and job.get("lease")
    if lease and lease["expires_s"] <= now and not runlock.is_locked(at.lock_file(root)):
        _recover_round(root, job, at._read(at.status_file(root)), now)


def _system_times():
    if os.name == "nt":
        idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
        get = ctypes.WinDLL("kernel32").GetSystemTimes
        if get(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return idle.value, kernel.value + user.value
    elif Path("/proc/stat").is_file():
        with Path("/proc/stat").open() as fh:
            ticks = list(map(int, fh.readline().split()[1:9]))
        return ticks[3] + ticks[4], sum(ticks)
    return None


def resources():
    """Sample host CPU only when a light job is ready to start."""
    from auto_train import free_ram_gb

    ram = free_ram_gb()
    if ram < RAM_RESERVE + 2:
        return ram, None
    first = _system_times()
    if first is None:
        return ram, os.getloadavg()[0] / (os.cpu_count() or 1) if hasattr(os, "getloadavg") else None
    time.sleep(.05)
    second = _system_times()
    if second is None or second[1] <= first[1]:
        return ram, None
    return ram, 1 - (second[0] - first[0]) / (second[1] - first[1])


def candidate_hash(item):
    """B131 definition identity before B165 adds the current schema and exit rule."""
    try:
        parts = {k: item[k] for k in ("strategy", "situation", "coins", "exit")}
        parts["filters"] = sorted((name, side, float(cut)) for name, side, cut in item["filters"])
        return digest(parts)
    except (TypeError, KeyError, ValueError):
        return None


def candidates(train):
    stored = read(train / "selector_discoveries.json")
    seen = {candidate_hash(p.get("definition") or {}) for p in stored.values()}
    population = read(train / "evolve.json").get("population") or []
    return list(dict.fromkeys(cid for item in population if (cid := candidate_hash(item)) and cid not in seen))


def ranked_outcomes_ready(root):
    from tools import outcomes

    train = Path(root) / "logs" / "training"
    return bool(not lanes_stopped(train) and outcomes.load_scope(root) and outcomes.unit_index(train))


def lanes_stopped(train):
    """Return why research between rounds is paused, or an empty string while it is active.
    Each round builds only the months and exits it reads."""
    if _short_replay(train) or (read(train / "outcomes.json").get("scope") or {}).get("exits"):
        return ("Stopped between rounds: selector training, adaptive exit and in-position. "
                "The last round made only the months and exits it needed itself. Accounts keep the versions they have")
    return ""


def _short_replay(train):
    """The last replay was a Compass round's own few months: no table for the older research lanes to learn from."""
    from tools.paths import SHORT_TABLE

    return str(read(train / "replay_store.json").get("table") or "").endswith(SHORT_TABLE)


def consumer_code(root):
    h = hashlib.sha256()
    for name in CONSUMERS:
        try:
            data = code_bytes(root, name).replace(b"\r\n", b"\n")
        except OSError:
            data = b"missing"
        h.update(name.encode() + b"\0" + data + b"\0")
    return h.hexdigest()


def consumer_job(root, records):
    """A selector_refit job ("consumer code") when the consumers' code differs from what the last finished round or
    consumer job ran with (none on record yet: once, so a copied consumer runs without a round)."""
    consumers = consumer_code(root)
    ran = [p for p in records.values() if p["state"] == "done" and "consumers" in p["inputs"]]
    last = max(ran, key=lambda p: p["receipt"]["finished_s"])["inputs"]["consumers"] if ran else None
    return record("selector_refit", {"consumers": consumers}, "consumer code") if consumers != last else None


PRODUCERS = (("tools/channel_breakout.py", 20 * 60), ("tools/cmom.py", 40 * 60))   # their time budgets


def research_daily_job(root, now):
    """Once a UTC day, when a research producer is installed or a research result exists."""
    root = Path(root)
    if not (any((root / name).is_file() for name, _ in PRODUCERS)
            or any((root / "logs" / "training" / "research").glob("*.json"))):
        return None
    return record("research_daily", {"day": time.strftime("%Y-%m-%d", time.gmtime(now))}, "daily research results")


def research_daily(root, now, run=None):
    """Never during a full round (it uses the round's slot): each research producer installed here (B248 channel
    breakout, B249 CMOM), stopped at its time budget, then evidence --research, which stamps the weeks that arrived (so a
    week is seen within a day of its end and can count as arrived live) and writes the looks. A producer that is
    absent is skipped; a failed or stopped one is reported and the ledger step still runs on what is there."""
    import subprocess

    root, run = Path(root), run or subprocess.run
    said = {}
    for name, budget in PRODUCERS:
        if not (root / name).is_file():
            said[name] = "not installed"
            continue
        try:
            rc = run([sys.executable, "-u", str(_code(root) / name), "--root", str(root)], cwd=str(root), timeout=budget).returncode
            said[name] = "done" if rc == 0 else f"exit code {rc}"
        except subprocess.TimeoutExpired:
            said[name] = f"stopped at its {budget // 60}-minute budget; nothing written by it"
    rc = run([sys.executable, "-u", str(_code(root) / "tools" / "evidence.py"), "--root", str(root), "--research"],
             cwd=str(root), timeout=30 * 60).returncode
    atomic_write(root / "logs" / "training" / "research_daily.json",
                 json.dumps({"at_s": now, "producers": said, "evidence_exit": rc}, sort_keys=True))
    return "done" if rc == 0 else "failed"   # the ledger step failed (or its lock stayed held): planned again


def full_inputs(root, status, reason):
    import auto_train as at

    candles = root / "data" / "klines"
    files = sorted((p.relative_to(candles).as_posix(), p.stat().st_mtime_ns)
                   for p in candles.glob("*/1m/*-1m-????-??.zip"))
    resume = status.get("resume") or {}
    pinned = resume.get("frozen_copy") or resume.get("pause_checkpoint")
    code = resume["code"] if pinned and resume.get("reason") == reason else at.fingerprint(root)
    return {"code": code, "candles": digest(files), "reason": reason, "consumers": consumer_code(root),
            "round_s": status.get("round_s"), "agent": at.agent_recipe(root, at.AGENT_PYTHON) if reason == "agent" else None}


def _last(records, kind, reason=None):
    return max((job["receipt"]["finished_s"] for job in records.values()
                if job["kind"] == kind and job["state"] in ("done", "skipped")
                and job["receipt"].get("reason") != "pending look"
                and (reason is None or job["reason"] == reason)), default=0)


def event_jobs(root, records, now):
    from tools import b240_eligibility, demo_inactivity, live_eligibility, training_events

    for module in (demo_inactivity, training_events, live_eligibility, b240_eligibility):
        event = module.choose(root, now, records)
        if event is not None:
            kind = module.__name__.rsplit(".", 1)[-1]
            cohort = event["evidence"].get("cohort")
            inputs = {**event, "cohort_id": cohort["cohort_id"]} if cohort and cohort.get("route") else event
            job = record(kind, inputs, event["reason"])
            job["id"] = f"{kind}:{digest(event['event_id'])}"
            yield job


def _retry_at(job, now, max_starts=None):
    retry = job.get("retry_s", 0)
    if max_starts is not None and job.get("state") in ("queued", "running"):
        starts = [stamp for stamp in job.get("starts", []) if now - stamp < DAY]
        if len(starts) >= max_starts:
            retry = max(retry, starts[0] + DAY)
    return retry


def _round_job_matches(job, status, reason):
    return (job["kind"] == "full_round" and job["reason"] == reason
            and job["state"] in ("queued", "running", "failed")
            and job["inputs"].get("round_s") == status.get("round_s"))


def _ordinary_recovery_job(root, status, reason, records, *, build_inputs=True):
    resume = status.get("resume") or {}
    dispatched = status.get("dispatch_id") if resume else None

    def resumable(job):
        return job.get("source") != FORCE_SOURCE and _round_job_matches(job, status, reason)

    # The checkpoint's own job can be outside the recent window.
    exact = dispatched and (records.get(dispatched) or read_job(root, dispatched))
    if exact:
        return exact if resumable(exact) else None
    matches = [job for job in records.values() if resumable(job) and job["inputs"].get("code") == resume.get("code")]
    if len(matches) > 1 or dispatched and (matches or scheduler_store.jobs_migrated(root)):
        return None
    if matches:
        return matches[0]
    return record("full_round", full_inputs(root, status, reason), reason) if build_inputs else {}


def resume_wait(root, status, reason, now, *, preview=False):
    """Check that the scheduler can route this checkpoint back to its own job."""
    import auto_train as at

    records = read_jobs(root)
    if _active_job(records, now):
        raise ValueError("A Training job still holds the scheduler lease.")
    dispatch = status.get("dispatch_id")
    owner = _pending_force(records)
    own = dispatch and owner and owner["id"] == dispatch
    job = owner if own else _ordinary_recovery_job(root, status, reason, records, build_inputs=not preview)
    if ((own and not _round_job_matches(job, status, reason)) or job is None
            or dispatch and (job.get("id") != dispatch or not _round_status_matches(dispatch, job["attempts"], status))):
        raise ValueError("The saved round does not match an eligible scheduler job.")
    retry = max(at.next_try(status) or 0, _retry_at(job, now), _owner_wait(job) if own else 0)
    return retry if retry > now else None


def plan(root, now, *, check_resources=True, observation=None, force_only=False):
    """Return one eligible job and reason, or the reason this look waits."""
    import auto_train as at

    root = Path(root)
    if not config.AUTO_TRAIN:
        return None, "disabled"
    if at.paused(root) is not None:
        return None, "paused"
    records = read_jobs(root)
    owner = _pending_force(records)
    if owner and observation is not None:
        observation["force_id"] = owner["id"]
    if force_only and not owner:
        return None, "no pending Force request"
    past, locked = _active_job(records, now), runlock.is_locked(at.lock_file(root))
    research_busy = _active_job(records, now, research=True) is not None or runlock.is_locked(research_lock(root))
    round_busy = None   # the round's slot is taken; only OVERLAP kinds may start, in the research slot
    if locked or past:
        if owner and observation is not None:
            observation["force_recheck"] = True
        if locked and not owner:
            round_busy = "round running"
        elif not past:
            round_busy = "Training lock is held"
        elif past.get("source") == FORCE_SOURCE:
            round_busy = f"owner-requested full round {'running' if past['state'] == 'running' else 'starting'}"
        else:
            round_busy = f"running {past['kind']} ({past['reason']})"
        if research_busy or force_only:
            return None, round_busy
    status = at._read(at.status_file(root))
    if not round_busy and status.get("state") == "running":
        return None, "interrupted round"
    if not owner and at.bot_just_started(root, now):
        return None, "bot just started"

    why = None if round_busy else at.due(root, now)
    if (owner or why) and not round_busy and not status.get("resume"):
        free = shutil.disk_usage(root).free / 1e9
        if free < NEW_ROUND_FREE_GB:
            low = f"only {free:.0f} GB free on disk, a new round needs {NEW_ROUND_FREE_GB}"
            if owner and observation is not None:
                observation["force_wait"] = low
            return None, low
    choices = []
    waiting, stopped = "nothing changed", ""
    force_wait = None
    repeated = False
    next_eligible = []
    # An interrupted ordinary round keeps its checkpoints before the owner's next full round.
    resume_first = owner and status.get("resume") and status.get("dispatch_id") != owner["id"]
    if owner and not resume_first and not round_busy:
        delay = _owner_wait(owner)   # no daily cap; RETRY_S between starts unless the owner pressed again
        if delay > now:
            waiting = "owner-requested round cooldown until " + time.strftime("%Y-%m-%d %H:%M", time.localtime(delay))
            next_eligible.append(delay)
            if why and why != "agent":
                # The ordinary path must not dispatch the same round under a different job ID during its retry delay.
                if (status.get("resume") and status.get("dispatch_id") == owner["id"]
                        or owner["inputs"] == {**full_inputs(root, status, why), "owner_request": owner["inputs"]["owner_request"]}):
                    why = None
        else:
            reason = at.due(root, now, early=True, observation=observation) if why in (None, "agent") else why
            if reason and reason != "agent":
                choices.append({**owner, "reason": reason, "inputs": {**owner["inputs"], **full_inputs(root, status, reason)}})
            elif not reason:
                waiting = (observation or {}).get("force_wait", "owner-requested round waiting for retry or candle inputs")
    if owner and not choices and not round_busy:
        force_wait = "an interrupted full round must resume first" if resume_first else waiting
        if observation is not None:
            observation["force_wait"] = force_wait
        if force_only:
            return None, force_wait
        if at.bot_just_started(root, now):
            return None, "bot just started"
    planning = not choices and not why   # no round to choose: plan research
    if planning and (status.get("resume") or {}).get("cohort") is not None:
        # The interrupted Compass attempt still owns the shared primary replay and outcome status.
        retry = at.next_try(status)
        if observation is not None and retry is not None and retry > now:
            observation["next_eligible_s"] = retry
        return None, "waiting to resume frozen Compass round"
    if not choices and why:
        job = _ordinary_recovery_job(root, status, why, records)
        if job is None:
            return None, "interrupted round checkpoint names no single eligible job"
        choices.append(job)
    elif not choices:
        train = root / "logs" / "training"
        ready, stopped = ranked_outcomes_ready(root), lanes_stopped(train)
        research = list(event_jobs(root, records, now))
    if planning and not round_busy:   # the round's slot is free: plan the kinds that need it too
        review = read(root / "state" / "selector_review.json")
        if ready and review:
            choices.append(record("selector_refit", {"review": digest(review)}, "drift"))
        if ready and (job := consumer_job(root, records)):   # only the consumers' steps
            choices.append(job)
        if job := research_daily_job(root, now):   # published strategies' new weeks, daily, never in a round
            choices.append(job)
        from tools import robustness

        if job := robustness.nightly_job(root, now):   # the full test suite once a night, never in a round
            choices.append(job)
        checked = {cid for p in records.values() if p["kind"] == "candidate_eval" and p["state"] == "done"
                   for cid in p["inputs"]["candidates"]}
        if ready and (new := [cid for cid in candidates(train) if cid not in checked]):
            from tools.strategy_selector import DISCOVERY_LIMIT

            research.append(record("candidate_eval", {"candidates": new[:DISCOVERY_LIMIT]}, "new candidates"))
    if planning:
        choices.extend(sorted(research, key=lambda job: _last(records, job["kind"])))
        expired = [p for p in records.values() if p["kind"] in OUTPUTS and p["kind"] != "full_round"   # a kind that is gone never starts again
                   and p["state"] in ("queued", "running")]
        choices = expired + choices
    resource_sample = None
    selected = None
    ready_waits = {}
    cooling = set()
    completed = None
    for candidate in choices:
        kind = candidate["kind"]
        # each slot runs one job; OVERLAP kinds never delay the round or a Force, so they never yield to one.
        if (kind in OVERLAP and research_busy) or (kind not in OVERLAP and round_busy):
            continue
        if owner and kind in RESEARCH_CODE and kind not in OVERLAP:
            continue
        old = records.get(candidate["id"]) or read_job(root, candidate["id"])
        # a refit deferred by an old B170a "pending look" receipt runs once; any other finished job is done.
        if old and old["state"] in ("done", "skipped") and (old.get("receipt") or {}).get("reason") != "pending look":
            continue
        cap = JOB_RETRIES + 1 if kind != "full_round" else None
        retry = _retry_at(old or {}, now, cap)
        gap = COOLDOWN.get(kind, 0)
        ready_at = _last(records, kind) + gap if _last(records, kind) else 0
        if candidate["reason"] == "drift" and (last := _last(records, kind, "drift")):
            ready_at = max(ready_at, last + 14 * DAY)
        delay = max(retry, ready_at)
        if delay > now:
            cooling.add(candidate["id"])
            next_eligible.append(delay)
            waiting = "cooldown until " + time.strftime("%Y-%m-%d %H:%M", time.localtime(delay))
            continue
        if kind in RESEARCH_CODE:
            if completed is None:
                completed = _completed_experiments(root)
            if completed:
                _, choice = _prepare_choice(root, candidate, now)
                if choice["exact_inputs"] and choice["experiment_id"] in completed:
                    repeated = True
                    continue
        if kind != "full_round" and check_resources:
            if resource_sample is None:
                resource_sample = resources()
            ram, busy = resource_sample
            if ram < RAM_RESERVE + candidate["needs"]["ram_gb"] or busy is None or busy >= MAX_CPU_BUSY:
                waiting = "resource pressure"
                ready_waits.setdefault(candidate["id"], waiting)
                continue
        if selected is None:
            selected = candidate
            if observation is None:
                break
        elif candidate["id"] != selected["id"]:
            ready_waits.setdefault(candidate["id"], f"selected {selected['kind']} first")
    if observation is not None:
        if ready_waits:
            observation["ready_waits"] = ready_waits
        if cooling:
            observation["cooling_jobs"] = sorted(cooling)
    if selected is not None:
        resume = status.get("resume") or {}
        if (selected["kind"] == "full_round" and selected.get("source") != FORCE_SOURCE
                and status.get("state") in ("failed", *at.COMPASS_WAIT_STATES) and resume.get("reason") == selected["reason"]
                and resume.get("code") == selected["inputs"].get("code")):
            selected = {**selected, "origin": "retry"}
        return selected, FORCE_REASON if selected.get("source") == FORCE_SOURCE else selected["reason"]
    if round_busy:
        return None, round_busy
    if observation is not None:
        if next_eligible:
            observation["next_eligible_s"] = min(next_eligible)
        if not owner and waiting == "nothing changed":
            detail = ("already completed with the same code, inputs and parameters" if repeated else
                      "no eligible experiment in the published inputs")
            waiting = f"nothing new to test ({detail})"
            observation["research_idle"] = {"status": "nothing new to test", "reason": detail}
    return None, force_wait or (f"{waiting}. {stopped}" if stopped else waiting)


def start_origin(job, attempt):
    if job.get("source") == FORCE_SOURCE:
        return FORCE_SOURCE
    if attempt > 1 or job.get("origin") == "retry":
        return "retry"
    return "scheduler"


def _quarantined_outcome_job(root, kind):
    if kind not in {"selector_refit", "candidate_eval"}:
        return False
    from tools import outcomes

    return outcomes.resume_quarantined(root)


def reserve(root, job, now):
    """Called under the dispatch lock before launching the worker."""
    if _quarantined_outcome_job(root, job["kind"]):
        return None
    old = read_job(root, job["id"]) or {}
    attempt = old.get("attempts", 0) + 1
    failures = [stamp for stamp in old.get("starts", []) if now - stamp < DAY]
    job = {**job, "state": "queued", "lease": {"worker": "local", "heartbeat_s": now, "expires_s": now + LEASE},
           "attempts": attempt, "starts": [*failures, now], "updated_s": now, "receipt": None, "retry_s": 0,
           "origin": start_origin(job, attempt)}
    job.pop("start_receipt", None)
    save(root, {job["id"]: job})
    return attempt


def finish(root, job_id, attempt, outcome, now, log, retry_at=None, reason=None):
    """Called under the dispatch lock, including when Popen itself fails."""
    job = read_job(root, job_id)
    if not job or job["attempts"] != attempt or job["state"] not in ("queued", "running"):
        return
    outputs = {}
    if outcome != "failed" and reason != "pending look":
        for name in OUTPUTS[job["kind"]]:
            try:
                outputs[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
            except OSError:
                pass
    retry = 0
    if outcome == "failed":
        capped = job["kind"] != "full_round" and len(job.get("starts", [])) > JOB_RETRIES
        retry = retry_at if retry_at is not None else now + (DAY if capped else HOUR)
    receipt = {"outcome": outcome, "outputs": outputs, "finished_s": now, "log": str(log)}
    if job.get("origin"):
        receipt["origin"] = job["origin"]
    receipt.update(job.get("start_receipt") or {})
    if job.get("source") == FORCE_SOURCE:
        receipt["source"] = FORCE_SOURCE
    if reason:
        receipt["reason"] = reason
    job.update(state=outcome, lease=None, updated_s=now, retry_s=retry, receipt=receipt)
    save(root, {job_id: job})
    if outcome == "done":
        _clear_matching_review(root, job["inputs"])


def _clear_matching_review(root, inputs):
    flag = root / "state" / "selector_review.json"
    if inputs.get("review") and digest(read(flag)) == inputs["review"]:
        flag.unlink(missing_ok=True)


def finished_mark(root, last=None):
    """Track the newest receipt by index or, on legacy desks, by file stamp."""
    newest = scheduler_store.finished_mark(root)
    if newest is not None:
        return None, newest
    try:
        stamp = state_path(Path(root)).stat().st_mtime_ns
    except OSError:
        return None
    if last and last[0] == stamp:
        return last
    return stamp, max(((job.get("receipt") or {}).get("finished_s") or 0 for job in read(state_path(Path(root))).values()
                       if isinstance(job, dict)), default=0)


_mirror_poll_s = None


def _poll_input_mirror(root, now):
    global _mirror_poll_s
    if _mirror_poll_s is not None and now - _mirror_poll_s < 300:
        return
    from tools.worker_farm.trigger import refresh_input_generation

    _mirror_poll_s = now
    try:
        refresh_input_generation(root, now=now)
    except OSError:
        # A failed launch must not prevent the scheduler recording its jobs.
        pass


def record_hour(root, now, observation, poll_s):
    """Keep actual scheduler observations and completed job receipts, grouped by UTC hour."""
    _poll_input_mirror(root, now)
    guard = runlock.acquire(dispatch_lock(root), attempts=5)
    if guard is None:
        raise OSError("Training scheduler is busy")
    try:
        _record_hour(root, now, observation, poll_s)
    finally:
        runlock.release(guard)


def _record_hour(root, now, observation, poll_s):
    hour = int(now // HOUR) * HOUR
    previous = read_poll(root)
    last_poll = previous.get("observed_s", now)
    if last_poll > now:
        return
    jobs = scheduler_store.poll_jobs(root, min(hour, last_poll))
    running = []
    same_hour = previous.get("hour_s") == hour
    completed = {(job["id"], job["attempt"]): job for job in previous.get("completed", ()) if same_hour}
    starts = {(job["id"], job["attempt"]): job for job in previous.get("starts", ()) if same_hour}
    for job in jobs.values():
        lease, receipt = job.get("lease") or {}, job.get("receipt") or {}
        identity = {"id": job["id"], "kind": job["kind"], "reason": job["reason"], "attempt": job["attempts"]}
        if job.get("source") == FORCE_SOURCE:
            identity["source"] = FORCE_SOURCE
        if lease.get("expires_s", 0) > now:
            running.append({**identity, "lease": lease})
        start = job.get("start_receipt") or {}
        if min(hour, last_poll) <= start.get("started_s", -1) <= now:
            starts[(job["id"], job["attempts"])] = {**identity, **start}
        if min(hour, last_poll) <= receipt.get("finished_s", -1) <= now:
            completed[(job["id"], job["attempts"])] = {**identity, "receipt": receipt}
    waits, pending = _hour_waits(previous, observation, now, same_hour)
    reason, was = observation.get("reason"), previous.get("waiting") or {}
    waiting = None if observation.get("launched") or not reason else {   # what it waits on, and since when
        "reason": reason, "since_s": was["since_s"] if was.get("reason") == reason and "since_s" in was else now}
    record = {"schema": 1, "hour_s": hour, "observed_s": now, "next_poll_s": now + poll_s, "waiting": waiting,
              "observation": observation, "running": running, "completed": list(completed.values()),
              "starts": list(starts.values()), "ready_waits": waits, "pending_waits": pending,
              "collection": read(root / "state" / "learning_collection.json")}
    if not scheduler_store.save_poll(root, record):
        return
    # Retain the fields consumed by the legacy hourly dashboard and poll readers.
    summary = {k: record[k] for k in ("schema", "hour_s", "observed_s", "next_poll_s", "waiting")}
    summary["observation"] = {k: observation[k] for k in ("reason", "force_wait", "force_id", "launched")
                              if k in observation}
    audit = {**summary, "starts": record["starts"], "ready_waits": waits,
             "completed": [{**job, "receipt": {
                 k: value for k, value in job["receipt"].items()
                 if k in ("outcome", "finished_s", "started_s", "origin", "source")
             }} for job in completed.values()]}
    folder = root / "logs" / "training" / "learning_hours"
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(folder / f"{hour}.json", json.dumps(audit, sort_keys=True))
    atomic_write(root / LEARNING_POLL, json.dumps(summary, sort_keys=True))


RESEARCH_CODE = {
    "candidate_eval": ("tools/strategy_selector.py",),
    "selector_refit": CONSUMERS,
}


def _research_candidates(inputs):
    return {p["id"] for p in inputs.get("proposals", []) if "id" in p} | set(inputs.get("candidates", []))


def _known_negative(inputs, ledger):
    data = inputs.get("data") or {}
    version = data.get("version") if isinstance(data, dict) else None
    version = version or inputs.get("manifest")
    candidates = _research_candidates(inputs)
    return bool(version and any(row.get("manifest_id") == version and row.get("candidate_id") in candidates
                                and row.get("label") == "credible negative" for row in ledger))


def _selector_evaluation_inputs(train, root, now_ms, spans):
    from tools import evidence, strategy_selector as selector

    policies, discoveries = (read(train / name) for name in (selector.POLICIES, selector.DISCOVERIES))
    freezes = [p["freeze"] for registry in (policies, discoveries) for p in registry.values() if "freeze" in p]
    registry = evidence._frozen(train / "selector")
    model_registry = evidence._frozen(root / "models")
    bound = min(now_ms, spans[-1][1]) - selector.ta.GAP if spans else now_ms - selector.ta.GAP
    mature = [f for f in sorted(set(freezes)) if f + evidence.EMBARGO_MS + selector.PROSPECTIVE <= bound]
    retired_by_time = [key for key, record in sorted({**registry, **model_registry}.items())
                       if now_ms - record["freeze_time"] > evidence.TIMEOUT_WEEKS * evidence.WEEK_MS]
    folder = train / "selector"
    artifacts = list((folder / selector.ADAPTIVE_HOME).glob("*.json"))
    for policy in policies.values():
        if policy.get("model"):
            artifacts.append(folder / "walk_forward_models" / policy["model"])
        if policy.get("champion"):
            champion = folder / policy["champion"]
            artifacts.extend((champion, champion.with_suffix(".json")))
    return [policies, discoveries, registry, model_registry, mature, retired_by_time,
            evidence.file_hash(train / evidence.LEDGER),
            [(path.name, evidence.file_hash(path)) for path in sorted(set(artifacts))]]


def _comparison_inputs(root, job, now):
    kind, inputs = job["kind"], job["inputs"]
    train = root / "logs" / "training"
    now_ms = int(now * 1000)
    if kind in ("selector_refit", "candidate_eval"):
        from tools import strategy_selector as selector

        table = selector.outcomes.main_table(train)
        plan = selector.setup(root, table) if table is not None else None
        spans = plan[1] if plan else []
        effective = {k: inputs[k] for k in ("consumers", "candidates") if k in inputs}
        return [effective, job.get("selector_input_hash"), _selector_evaluation_inputs(train, root, now_ms, spans)]
    return inputs


def _choice_receipt(root, job, now):
    from tools import evidence, manifest
    from tools.paths import BOT as ROOT

    kind, inputs = job["kind"], job["inputs"]
    modules = (*RESEARCH_CODE[kind], "tools/bootstrap.py", "tools/evidence.py", "tools/holdout.py")
    source = ROOT
    code = [manifest.sha256(root / name if (root / name).is_file() else source / name) for name in modules]
    parameters = {k: inputs[k] for k in ("phase", "proposals", "candidates", "recipe", "rule", "cap") if k in inputs}
    hashes = {"code_sha256": digest(code), "inputs_sha256": digest(_comparison_inputs(root, job, now)),
              "params_sha256": digest(parameters)}
    experiment_id = digest([kind, hashes])
    train = root / "logs" / "training"
    ledger = evidence.newest(evidence.read(train))
    candidate_ids = _research_candidates(inputs)
    focus = inputs.get("focus") or {}
    cohort = (focus.get("evidence") or {}).get("cohort") or {}
    family, regime = focus.get("family"), cohort.get("regime")
    relevant = [row for row in ledger if row.get("candidate_id") in candidate_ids
                or (family and regime and row.get("family") == family and row.get("context") == regime)]
    return {"at_s": now, "kind": kind, "job_id": job["id"], "attempt": job.get("attempts"),
            "experiment_id": experiment_id, **hashes, "candidate_ids": sorted(candidate_ids),
            "family": family, "regime": regime, "prior_negative_on_same_data": _known_negative(inputs, ledger),
            "looks_total": sum(int(row.get("looks", 1)) for row in ledger),
            "prior_labels": [{k: row.get(k) for k in ("id", "candidate_id", "label", "context")} for row in relevant],
            "why": job["reason"] + ("; prior ledger evidence recorded for this candidate or cohort"
                                    if relevant else "; no matching prior ledger evidence")}


def _hour_waits(previous, observation, now, same_hour):
    """Keep observed readiness, including across hourly overwrites, without inferring readiness between polls."""
    def identity(row):
        return row["job_id"], row["ready_since_s"], row["reason"]

    waits = {identity(row): row for row in previous.get("ready_waits", ()) if same_hour}
    cooling = set(observation.get("cooling_jobs", ()))
    pending = {identity(row): row for row in previous.get("pending_waits", ()) if row["ready_since_s"] <= now}
    for key, row in pending.items():
        if row["job_id"] in cooling and not row.get("eligibility_interrupted"):
            pending[key] = waits[key] = {**row, "eligibility_interrupted": True}
    continuing = {(row["job_id"], row["reason"]): row["ready_since_s"] for row in pending.values()
                  if not row.get("eligibility_interrupted")}
    for job_id, reason in observation.get("ready_waits", {}).items():
        row = {"job_id": job_id, "reason": reason, "ready_since_s": continuing.get((job_id, reason), now),
               "last_s": now, "dispatch_s": None}
        pending[identity(row)] = waits[identity(row)] = row
    launched = observation.get("launched") or {}
    if launched.get("dispatch_s") is not None:
        for key in [key for key in pending if key[0] == launched["id"]]:
            waits[key] = {**pending.pop(key), "dispatch_s": launched["dispatch_s"], "attempt": launched["attempt"]}
    return list(waits.values()), sorted(pending.values(), key=lambda row: row["last_s"], reverse=True)[:HISTORY]


def _prepare_choice(root, job, now):
    train = root / "logs" / "training"
    if job["kind"] in ("selector_refit", "candidate_eval"):
        from tools import strategy_selector

        table = strategy_selector.outcomes.main_table(train)
        pin = strategy_selector.signature(root, table) if table is not None else None
        job = {**job, "selector_input_hash": pin}
    choice = _choice_receipt(root, job, now)
    choice["exact_inputs"] = (job["kind"] not in ("selector_refit", "candidate_eval")
                              or job.get("selector_input_hash") is not None)
    return job, choice


def _choice_path(root):
    return root / "logs" / "training" / "experiment_choice.jsonl"


def _completed_experiments(root):
    return {row.get("experiment_id") for row in read_jsonl(_choice_path(root)) if row.get("status") == "done"}


def run_light(root, job, now, run=None):
    if job["kind"] not in RESEARCH_CODE:
        return _run_light(root, job, now, run)
    from tools import evidence

    train = root / "logs" / "training"
    path = _choice_path(root)
    job, choice = _prepare_choice(root, job, now)

    def append(row):
        path.parent.mkdir(parents=True, exist_ok=True)
        with append_jsonl(path, sync=True) as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    if choice["exact_inputs"] and choice["experiment_id"] in _completed_experiments(root):
        append({**choice, "status": "refused", "why": "already completed with the same code, inputs and parameters"})
        _clear_matching_review(root, job["inputs"])
        return "skipped"
    append({**choice, "status": "chosen"})
    before = len(evidence.read(train))
    try:
        outcome = _run_light(root, job, now, run)
    except Exception:
        append({**choice, "status": "failed"})
        raise
    results = evidence.read(train)[before:]
    append({**choice, "status": outcome, "ledger_results": [row["id"] for row in results]})
    return outcome


def _run_light(root, job, now, run=None):
    kind, inputs = job["kind"], job["inputs"]
    if _quarantined_outcome_job(root, kind):
        return "failed"
    if kind in ("selector_refit", "candidate_eval") and not ranked_outcomes_ready(root):
        return "failed"
    if kind in EVENT_REPORTS:
        from importlib import import_module

        return import_module(f"tools.{kind}").run(root, inputs, now)
    if kind == "research_daily":
        return research_daily(root, now, run)
    if kind == "nightly_tests":
        from tools import robustness

        return robustness.nightly_tests(root, now, run)
    from tools import strategy_selector

    if "consumers" in inputs:   # B128, then B166, then the selector, then B242c (as the round orders them)
        steps = [(["--root", str(root)], "adaptive_exit"),
                 (["--root", str(root), "--workers", str(config.TRAIN_THREADS)], "inposition"),
                 (["--root", str(root)], "strategy_selector"),
                 (["--root", str(root)], "factorial"),
                 (["--root", str(root), "--research"], "evidence")]   # new research results into the ledger
        for argv, name in steps:
            if run is None:
                import importlib
                rc = importlib.import_module(f"tools.{name}").main(argv)
            else:
                rc = run([sys.executable, "-u", str(_code(root) / "tools" / f"{name}.py"), *argv], cwd=str(root)).returncode
            if rc:
                return "failed"
        return "done"
    args = [sys.executable, "-u", str(_code(root) / "tools" / "strategy_selector.py"), "--root", str(root)]
    if kind == "candidate_eval":
        args += ["--candidate", *inputs["candidates"]]
    elif run is None:
        # A normal research pass evaluates the existing frozen policy and preserves a pending formal look.
        # Keep the selector's code and artifact fingerprints unchanged. Validate inputs before using that path.
        table = strategy_selector.outcomes.main_table(root / "logs" / "training")
        input_hash = job.get("selector_input_hash") or (strategy_selector.signature(root, table) if table is not None else None)
        if not input_hash:
            return "failed"
        args += ["--input-hash", input_hash]
    if run is None:
        # start_job already launched a separate process. Keep the writer and the OS lock in that process.
        rc = strategy_selector.main(args[3:])
    else:
        rc = run(args, cwd=str(root)).returncode
    return "failed" if rc else "done"


PATH_DIRS = r"(?:(?<!\w)[A-Za-z]:|\\\\|//)[^\s:*?\"<>|]*[\\/]"   # drive or UNC path up to its file name (no spaces)

def execute(root, job_id, attempt, full, clock=time.time):
    """Use the same OS lock as a manual round (B236: OVERLAP kinds use the research lock). A late worker cannot take a
    newer reservation."""
    import auto_train as at

    overlap = job_id.split(":", 1)[0] in OVERLAP
    lock = runlock.acquire(research_lock(root) if overlap else at.lock_file(root), attempts=5)
    if lock is None:
        return 0
    stop = threading.Event()
    thread = None
    started = False
    log = at.console_log(root)
    outcome = "failed"
    retry_at = None
    skip_reason = None
    try:
        guard = runlock.acquire(dispatch_lock(root), attempts=25)
        if guard is None:
            return 1
        try:
            job = read_job(root, job_id)
            if not job or job["attempts"] != attempt or job["state"] != "queued":
                return 0
            owner = job.get("source") == FORCE_SOURCE
            if owner and (job.get("lease") or {}).get("expires_s", 0) <= clock():
                return 0
            if _quarantined_outcome_job(root, job["kind"]):
                job.update(state="failed", lease=None, retry_s=0, updated_s=clock())
                save(root, {job_id: job})
                return 0
            force_first = job["kind"] in RESEARCH_CODE and not overlap and pending_force(root) is not None
            if (at.paused(root) is not None or not config.AUTO_TRAIN or (not owner and at.bot_just_started(root, clock()))
                    or force_first or (owner and at.due(root, clock(), early=True) in (None, "agent"))):
                if force_first:
                    job["starts"] = job.get("starts", [])[:-1]
                job.update(state="failed", lease=None, retry_s=0, updated_s=clock())
                save(root, {job_id: job})
                return 0
            at_start = clock()
            origin = FORCE_SOURCE if owner else job.get("origin") or start_origin(job, attempt)
            job.update(state="running", updated_s=at_start, origin=origin,
                       start_receipt={"origin": origin, "started_s": at_start})
            if owner:
                job["lease"].update(heartbeat_s=at_start, expires_s=at_start + LEASE)
            save(root, {job_id: job})
            started = True
        finally:
            runlock.release(guard)

        def heartbeat():
            while not stop.wait(HEARTBEAT):
                guard = runlock.acquire(dispatch_lock(root), attempts=5)
                if guard is None:
                    continue
                try:
                    current = read_job(root, job_id)
                    if not current or current["attempts"] != attempt or current["state"] != "running":
                        return
                    now = clock()
                    current["lease"].update(heartbeat_s=now, expires_s=now + LEASE)
                    save(root, {job_id: current})
                except scheduler_store.StoreUnavailable:
                    continue
                finally:
                    runlock.release(guard)

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        if job["kind"] == "full_round":
            rc = full(job["reason"])
            status = at._read(at.status_file(root))
            if _round_status_matches(job_id, attempt, status):
                log = status.get("log") or log
                retry_at = at.next_try(status)
            outcome = "failed" if rc or retry_at is not None else "done"
            if retry_at is not None:
                skip_reason = (status.get("verdict") or {}).get("message")
        else:
            try:
                outcome = run_light(root, job, clock())
            except Exception as error:  # noqa: BLE001
                if type(error).__name__ != "LedgerBusy":   # by name: evidence loads as tools.evidence and as evidence
                    skip_reason = f"{type(error).__name__}: {re.sub(PATH_DIRS, '', str(error))[:160]}"   # reason, file names only
                    raise
                outcome, skip_reason = "failed", f"{LEDGER_BUSY}: {error}"   # nothing reached the ledger
        return int(outcome == "failed")
    finally:
        stop.set()
        if thread:
            thread.join()
        try:
            if started and (guard := runlock.acquire(dispatch_lock(root), attempts=25)) is not None:
                try:
                    finish(root, job_id, attempt, outcome, clock(), log, retry_at, skip_reason)
                finally:
                    runlock.release(guard)
        finally:
            runlock.release(lock)
