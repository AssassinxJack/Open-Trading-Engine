"""B317 robustness pack: the watchdog's warnings (part 3), the hardware lines the owner can tick
(part 6), the daily health line and its state file (part 7) and what the release check found (part 4).

Never starts, stops or restarts Live, Demo, the collector or any process: for those it only warns. A dead Training
round is already restarted by auto_train.tick ("interrupted round" -> retry); a desktop worker restarts itself (its
own launcher); the dashboard starts nothing else. Status reads write nothing: state/health.json is written hourly by
auto_train's maintenance, the ticks only by the owner's Done button, the test result only by tools/release.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import stat
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine.learning import scheduler_store, training_store

DAY = 86_400
HUNG_ROUND_S = 3 * 3600   # warn after this long without a watched Training report
HUNG_BOT_S = 20 * 60      # Live, Demo and the collector print every minute or so (their console logs)
HEALTH = Path("state/health.json")
TICKS = Path("state/hardware_ticks.json")
TESTS = Path("logs/training/release_tests.json")   # tools/release.py writes it at an install
ROUND_LOG = re.compile(r"auto_train_[0-9]{8}-[0-9]{4}(?:[0-9]{2})?\.log")
PARALLEL = re.compile(r"challengers and reports \(([0-9]{1,2}) side by side in ([0-9]{1,2}) lanes\)")
LANE_BYTES = 64 * 1024
OUTCOME_VARIANTS = ("cow_milker", "auto_bodem", "atr_1u", "atr_15m", "atr_5m", "cow_milker_tight")
OUTCOME_UNIT = re.compile(r"([0-9]{4}-(?:0[1-9]|1[0-2]))_([0-9]{13})_[0-9a-f]{20}\.csv\.gz")
B131_RECEIPT = re.compile(r"Strategy search \(B131\) on trades_[\w.-]+\.csv\.gz: .+")
OUTCOME_BEGIN = re.compile(r"  B299: [0-9]+ coins side by side at the start, not [0-9]+: .+")
COIN_ADMISSION = re.compile(r"  B360: ([A-Z0-9]{2,40}) (starts|waits for commit memory \(.+\))")
COIN_RESULT = re.compile(r"  ([A-Z0-9]{2,40}) (?:done: replayed [0-9]+, reused [0-9]+(?:, .+)?|left out[:, ].+)")
TICK_ITEMS = {
    "backup": "There is no backup of the data and models folders on a second disk. Copy both to another disk "
              "(an external one works), then press Done.",
    "memtest": "The Worker_local's memory test has not been done. Run Windows Memory Diagnostic (mdsched) at its next "
               "restart, then press Done.",
}


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _age(path: Path, now: float) -> Optional[float]:
    try:
        return now - Path(path).stat().st_mtime
    except OSError:
        return None


def _warn(key: str, level: int, text: str, **more: Any) -> Dict[str, Any]:
    return {"key": key, "level": level, "text": text, **more}


def _plain(path: Path, check=stat.S_ISREG) -> Optional[os.stat_result]:
    try:
        info = path.lstat()
        if check(info.st_mode) and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return info
    except OSError:
        pass
    return None


def _birth(info: os.stat_result) -> float:
    # Windows before Python 3.12 exposes creation time as st_ctime.
    return getattr(info, "st_birthtime", info.st_ctime if os.name == "nt" else 0)


def _extent(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, _birth(info), info.st_size, info.st_mtime_ns


def _watch_text(path: Path, limit: int, *, tail: bool = False) -> tuple:
    """Read one bounded snapshot. An unstable or incomplete read provides no evidence."""
    first = _plain(path)
    if first is None or (not tail and first.st_size > limit):
        return None, "", False
    offset = max(0, first.st_size - limit)
    try:
        with path.open("rb") as file:
            opened = os.fstat(file.fileno())
            if _extent(first) != _extent(opened):
                return None, "", False
            file.seek(offset)
            raw = file.read(limit + 1)
        final = _plain(path)
        if final is not None and _extent(first) == _extent(final) and len(raw) == first.st_size - offset:
            if offset:
                raw = raw.partition(b"\n")[2]
            return first, raw.decode("utf-8", errors="replace"), not offset
    except OSError:
        pass
    return None, "", False


def _object(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _in_time(value: Any, start: float, end: float) -> bool:
    return type(value) in (int, float) and start <= value <= end


def _outcome_coin(lines: list[str]) -> Optional[str]:
    """The frozen full-round chain puts the outcomes command directly after B131."""
    receipts = [i for i, line in enumerate(lines) if B131_RECEIPT.fullmatch(line)]
    if len(receipts) != 1:
        return None
    segment = lines[receipts[0] + 1:]
    if not segment or not OUTCOME_BEGIN.fullmatch(segment[0]):
        return None
    starts, pending = set(), {}
    for line in segment[1:]:
        if admission := COIN_ADMISSION.fullmatch(line):
            coin, action = admission.groups()
            pending.pop(coin, None)
            if action == "starts":
                if coin not in starts:
                    pending[coin] = None
                starts.add(coin)
        elif result := COIN_RESULT.fullmatch(line):
            pending.pop(result[1], None)
        else:
            return None
    return next(reversed(pending), None)


def _outcome_stamp(train: Path, coin: str, start: float, now: float) -> float:
    """Inspect final unit metadata only, for one explicitly admitted coin."""
    store = train / "outcome_store"
    home = store / coin
    if not all(_plain(p, stat.S_ISDIR) for p in (store, home)):
        return 0
    latest = 0.0
    for variant in OUTCOME_VARIANTS:
        folder = home / variant
        directory = _plain(folder, stat.S_ISDIR)
        if directory is None:
            continue
        candidate, seen = None, 0
        try:
            with os.scandir(folder) as entries:
                for seen, entry in enumerate(entries, 1):
                    if seen > 128:
                        break
                    match = OUTCOME_UNIT.fullmatch(entry.name)
                    if match is None or time.strftime("%Y-%m", time.gmtime(int(match[2]) / 1000)) != match[1]:
                        continue
                    info = _plain(Path(entry.path))
                    if (info is not None and info.st_size >= 20 and info.st_nlink == 1
                            and start <= _birth(info) <= info.st_mtime <= now
                            and (candidate is None or info.st_mtime > candidate[1].st_mtime)):
                        candidate = Path(entry.path), info
        except OSError:
            continue
        current_dir = _plain(folder, stat.S_ISDIR)
        if seen <= 128 and candidate and current_dir and os.path.samestat(directory, current_dir):
            current = _plain(candidate[0])
            if current is not None and _extent(current) == _extent(candidate[1]):
                latest = max(latest, current.st_mtime)
    return latest


def _parallel_stamp(root: Path, status: dict, log: Path, now: float, watched: float) -> float:
    step = status.get("step")
    parallel = PARALLEL.fullmatch(step) if isinstance(step, str) else None
    trail = status.get("trail")
    checkpoint = trail[-1] if isinstance(trail, list) and trail else None
    started = status.get("started_s")
    if (parallel is None or not isinstance(checkpoint, list) or len(checkpoint) != 2 or checkpoint[0] != step
            or not _in_time(started, 0, now) or not _in_time(checkpoint[1], started, now)):
        return watched
    chains, width = map(int, parallel.groups())
    since = checkpoint[1]
    main = _plain(log)
    if not 1 <= width <= chains <= 20 or main is None or not started <= _birth(main) <= since <= now:
        return watched

    job_id = status.get("dispatch_id")
    if not isinstance(job_id, str) or not re.fullmatch(r"full_round:[0-9a-f]{64}", job_id):
        return watched
    db = scheduler_store.database_path(root)
    if db.exists() and _plain(db) is None:
        return watched
    try:
        migrated = scheduler_store.jobs_migrated(root)
        legacy = None if migrated else _plain(scheduler_store.state_path(root))
        if not migrated and legacy is None:
            return watched
        jobs = scheduler_store.read_jobs(root)
        if not migrated:
            # A legacy file of any size counts only if it stayed unmigrated and unchanged while it was read.
            after = _plain(scheduler_store.state_path(root))
            if after is None or _extent(after) != _extent(legacy) or scheduler_store.jobs_migrated(root):
                return watched
    except (OSError, ValueError):
        return watched
    job = _object(jobs.get(job_id))
    receipt = _object(job.get("start_receipt"))
    origin = status.get("origin")
    attempt = job.get("attempts")
    measurement = status.get("measurement")
    if (job.get("id") != job_id or job.get("kind") != "full_round" or job.get("state") != "running"
            or type(attempt) is not int or attempt < 1 or _object(job.get("lease")).get("worker") != "local"
            or origin not in ("scheduler", "retry", "owner_force") or origin != receipt.get("origin")
            or not _in_time(receipt.get("started_s"), started - 60, started)
            or (measurement is not None and any(_object(measurement).get(k) != v for k, v in
                (("dispatch_id", job_id), ("attempt", attempt), ("started_s", started), ("log_id", log.name))))):
        return watched

    other_writers = set()
    for other_id, other in jobs.items():
        other = _object(other)
        kind = other.get("kind")
        if other_id == job_id or kind != "full_round":
            continue
        at = _object(other.get("start_receipt")).get("started_s")
        if other.get("state") == "running" or _in_time(at, started, float("inf")):
            other_writers.add(kind)
    if "full_round" in other_writers:
        return watched

    if _birth(main) <= main.st_mtime <= now:
        watched = max(watched, main.st_mtime)
        if now - watched <= HUNG_ROUND_S:
            return watched

    done = _object(_object(status.get("resume")).get("done"))
    search = _object(status.get("timings")).get("strategy search")
    search_end = None
    if (done.get("strategy search") is True and "cow replay" not in done and isinstance(search, list) and len(search) == 2
            and _in_time(search[0], since, now) and _in_time(search[1], search[0], now)):
        search_end = search[1]
    outcome_scopes = []
    for lane in range(1, chains + 1):
        path = log.with_name(f"{log.stem}_lane-{lane}.log")
        info, content, whole = _watch_text(path, LANE_BYTES, tail=True)
        if (info is None or not since <= _birth(info) <= info.st_mtime <= now
                or not content.endswith("\n") or not content.strip()):
            continue
        watched = max(watched, info.st_mtime)
        if now - watched <= HUNG_ROUND_S:
            return watched
        if whole and search_end is not None and _birth(info) <= search[0] <= search_end <= info.st_mtime:
            if coin := _outcome_coin([line for line in content.splitlines() if line.strip()]):
                # The untimed admission line was already present by this write.
                outcome_scopes.append((coin, info.st_mtime))
    if len(outcome_scopes) == 1 and not other_writers:
        coin, since = outcome_scopes[0]
        watched = max(watched, _outcome_stamp(log.parent, coin, since, now))
    return watched


# Fields the watchdog reads, restored from SQLite even when the display budget moved them out of the summary.
WATCHED_FIELDS = (("state",), ("step",), ("trail",), ("started_s",), ("dispatch_id",), ("log",), ("origin",),
                  *(("measurement", k) for k in ("dispatch_id", "attempt", "started_s", "log_id")),
                  ("resume", "done"), ("timings",))


def watchdog(root: Path, progs: Dict[str, Dict[str, Any]], now: float) -> List[Dict[str, Any]]:
    """Part 3: warn about quiet running jobs and a dead collector."""
    root, out = Path(root).absolute(), []
    t = progs.get("training") or {}
    state, train = root / "state", root / "logs" / "training"
    status_path = state / "auto_train.json"
    if t.get("running") and all(_plain(p, stat.S_ISDIR) for p in (root, state)):
        sources = (status_path, training_store.database_path(status_path))
        before = [_plain(p) for p in sources]
        try:
            # SQLite is authoritative once present; a legacy file of any size gives its summary.
            status, status_path = (training_store.read_fields(status_path, WATCHED_FIELDS) if any(before)
                                   else ({}, status_path))
        except (OSError, ValueError, sqlite3.Error):
            status = {}
        # Timestamps come from the file that supplied the checkpoint (the legacy JSON after an interrupted migration).
        status_info = before[sources.index(status_path)]

        def unchanged():   # Neither the JSON nor the database moved since the snapshot (absent stays absent).
            return [i and _extent(i) for i in before] == [i and _extent(i) for i in map(_plain, sources)]
        if status_info is None or not unchanged():
            status = {}   # A migration or write during the read gives no evidence.
        if status.get("state") == "running":
            parallel = isinstance(status.get("step"), str) and PARALLEL.fullmatch(status["step"])
            files = [status_info]
            log = None
            if all(_plain(p, stat.S_ISDIR) for p in (train.parent, train)):
                if isinstance(status.get("log"), str):
                    named = Path(status["log"]).absolute()
                    if named.parent == train and ROUND_LOG.fullmatch(named.name):
                        log = named
                if not parallel:
                    files.append(_plain(train / "auto_train_console.log"))
            # The inner round is over at the parallel checkpoint. Its report and the
            # shared scheduler console cannot attribute writes to the active lanes.
            if not parallel:
                files.append(_plain(state / "auto_train_round.json"))
                if log is not None:
                    files.append(_plain(log))
            watched = max((i.st_mtime for i in files if i and 0 < i.st_mtime <= now), default=0)
            if watched and now - watched > HUNG_ROUND_S:
                if parallel and log is not None:
                    watched = _parallel_stamp(root, status, log, now, watched)
                # A write, or SQLite becoming authoritative, during the checks above voids the snapshot.
                if now - watched > HUNG_ROUND_S and unchanged():
                    out.append(_warn("round_hung", 1,
                                     f"Training has posted no watched reports for {(now - watched) / 3600:.0f} h "
                                     f"(step: {status.get('step') or 'unknown'}). Training is still running. "
                                     "Check the training log.", observed_s=watched, quiet_for_s=now - watched))
    beats = {"demo": "logs/paper_lab/lab.json", "live": "logs/live/decisions.jsonl", "liquidations": "logs/liquidations_console.log"}
    for env, name in (("demo", "Demo"), ("live", "Live"), ("liquidations", "The liquidation collector")):
        p = progs.get(env) or {}
        if p.get("running"):
            ages = [a for a in (_age(root / "logs" / f"{env}_console.log", now), _age(root / beats[env], now))
                    if a is not None]
            age = min(ages) if ages else None
            if age is not None and age > HUNG_BOT_S:
                out.append(_warn(f"{env}_hung", 1, f"{name} runs but has written nothing for {age // 60:.0f} min. "
                                                   f"Stop it and start it again from the header"
                                                   + (" (you type LIVE)." if env == "live" else ".")))
        elif env == "liquidations" and p.get("died"):
            out.append(_warn("liquidations_off", 2, "The liquidation collector stopped by itself. Start it again "
                                                    "from the header."))
    return out


def hardware(root: Path, startup: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Part 6 (no B316 box on this base, so warning lines): no start after a reboot, and the two lines the owner ticks."""
    out = []
    try:
        from tools import autostart

        folder = startup if startup is not None else autostart.startup_folder() if os.name == "nt" else None
        if folder is not None and not autostart.is_on(folder):
            out.append(_warn("hw_autostart", 3, "The engine does not start with Windows. Use Start Open Trading Engine after a reboot."))
    except (OSError, ImportError):
        pass
    ticked = _read(Path(root) / TICKS)
    out += [_warn(f"hw_{item}", 3, text, tick=item) for item, text in TICK_ITEMS.items() if not ticked.get(item)]
    return out


def tick(root: Path, item: Any, now: Optional[float] = None) -> tuple:
    """the owner's Done on a hardware line. Returns (http code, message)."""
    from state import atomic_write

    if item not in TICK_ITEMS:
        return 400, "unknown item"
    path = Path(root) / TICKS
    ticks = {**_read(path), item: time.time() if now is None else now}
    atomic_write(path, json.dumps(ticks, sort_keys=True))
    return 200, "Ticked. The line is gone."


def tests_ran(root: Path) -> tuple:
    """(the full suite ran for the program files as they are now, one line with when). An install outside
    tools/release.py changes files without its check, so it shows here."""
    got = _read(root / TESTS)
    when = time.strftime("%d-%m %H:%M", time.localtime(got.get("at_s") or 0))
    if not got.get("files"):
        return False, "tests did not run for what is installed (no run on record)"
    other = 0
    for name, sha in got["files"].items():
        try:
            other += hashlib.sha256((root / name).read_bytes()).hexdigest() != sha
        except OSError:
            other += 1
    if other:
        return False, f"tests did not run for what is installed ({other} files differ from the last run, {when})"
    if got.get("deferred"):
        return False, f"Test files deferred at install ({len(got['deferred'])}), {when}"
    return True, f"tests {got['passed']} passed, {got['failed']} failed (known), {when}"


def health(root: Path, now: float) -> Dict[str, Any]:
    """Part 7: the last 24 h: rounds finished, jobs failed, hours each PC worked, the tests."""
    root, since = Path(root), now - DAY
    jobs = scheduler_store.poll_jobs(root, since)
    rounds = failed = 0
    worker_local = 0.0
    for job in jobs.values():
        if not isinstance(job, dict):
            continue
        r = job.get("receipt") or {}
        end = r.get("finished_s") if isinstance(r.get("finished_s"), (int, float)) else None
        start = (job.get("start_receipt") or {}).get("started_s") or r.get("started_s")
        if job.get("state") == "running":
            end = now
        if isinstance(start, (int, float)) and end and end > since:
            worker_local += end - max(start, since)
        if end and end > since and job.get("state") == "done" and job.get("kind") == "full_round":
            rounds += 1
        if end and end > since and job.get("state") == "failed":
            failed += 1
    hours = {"worker_local": round(worker_local / 3600, 1), "pool_lead": 0.0, "worker_peer": 0.0}
    for f in sorted((root / "logs" / "training" / "worker_farm").glob("*.json")):
        for part in _read(f).get("accepted") or []:   # every consumed part names its PC and seconds used
            if (isinstance(part, dict) and part.get("worker") in ("pool_lead", "worker_peer") and part.get("reused") is False
                    and isinstance(part.get("seconds"), (int, float)) and (part.get("accepted_s") or 0) > since):
                hours[part["worker"]] = round(hours[part["worker"]] + part["seconds"] / 3600, 1)
    ran, said = tests_ran(root)
    line = (f"Last 24 h: {rounds} round{'s' * (rounds != 1)} finished, {failed} job{'s' * (failed != 1)} failed; "
            f"work hours Worker_local {hours['worker_local']}, POOL_LEAD {hours['pool_lead']}, Worker_peer {hours['worker_peer']}; {said}.")
    return {"at_s": now, "rounds_finished": rounds, "jobs_failed": failed, "hours": hours, "tests": None if ran else said,
            "line": line}


def write_health(root: Path, now: float) -> Dict[str, Any]:
    from state import atomic_write

    got = health(root, now)
    atomic_write(Path(root) / HEALTH, json.dumps(got, sort_keys=True))
    return got


def extra(root: Path, progs: Dict[str, Dict[str, Any]], now: float) -> List[Dict[str, Any]]:
    """What dashboard_data.desk_warnings adds: the watchdog, the hardware lines, missing tests and, last, the
    health line (level 4: information, not a warning)."""
    root = Path(root)
    out = watchdog(root, progs, now) + hardware(root)
    h = _read(root / HEALTH)
    if h.get("line") and isinstance(h.get("at_s"), (int, float)) and now - h["at_s"] < 2 * DAY:
        if isinstance(h.get("tests"), str):   # health() compares every program file, so only once an hour
            out.append(_warn("tests_missing", 3, f"The {h['tests']}."))
        out.append(_warn("health", 4, h["line"]))
    return out


def nightly_job(root: Path, now: float):
    """Keep the scheduler hook available without starting a nightly test job."""
    return None
