"""Use eligible lanes during an ordinary Training step, then keep the local fallback."""
from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import contextlib
import functools
import hashlib
import json
import logging
import math
import os
import re
import socket
import sqlite3
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paths import at_desk  # worker_farm.json paths may be relative to the desk
from tools.worker_farm import runner
from tools.worker_farm import spool as sf
from tools.worker_farm.release import LAUNCH_ONLY, differing, verify
from tools.worker_farm.resources import NAMES   # Each role's display name, kept with the roles' hardware
from tools.worker_farm.runner import REGISTRY, room, small_outcome
from workers import second_check

PROFILE = "state/worker_farm.json"
STATUS = "logs/training/worker_farm.json"
READY_AGE = 40
WORKERS = {"worker_local", "pool_lead", "worker_peer"}
STAGES = "logs/training/worker_farm"   # One bounded receipt per stage, read by the Training page
PEERS = ("pool_lead", "worker_peer")               # The Worker_local computes locally beside them
LEGACY = "worker_local"   # Schema 1 is the Worker_local's own profile: it coordinates, POOL_LEAD and Worker_peer are its peers (PEERS)
COORDINATED = 2    # The opt-in profile that names its coordinator (role and Windows host) and its remote workers
POOL_SCHEMA = 3
POOL_STATE = "state/worker_pool.json"
POOL_SESSION = "state/worker_pool_session.json"
ENROLLMENT_DIR = "worker-pool/enrollment"
ENROLL_S = 300
STEAL_S = 30                           # A lease without a worker heartbeat by then goes back to the Worker_local
NO_START_LIMIT = 3
SHOWN = 20
PREPARE_S = 120   # How long a desktop may take to prove it holds a job's exact inputs; then the Worker_local computes it
LANE_LOCK = "state/worker_farm_dispatch.lock"   # One dispatcher at a time owns the physical POOL_LEAD/Worker_peer lanes
GUARD = "state/worker_farm.lock"   # The profile guard (guard), held for a few file writes at a time
GUARD_TRIES = 50   # 0.2 s apart: up to 10 s for the other side's writes
WAIT_S = 5   # Beside the Worker_local (hold), how often a full or busy lane is asked again
PROGRESS_S = 300   # How often the dispatch prints its jobs per desktop and the jobs left
SEAL_PROGRESS_S = 60
SEAL_WAIT_S = 300   # A remote-only dispatch gives a newly sealed generation time to reach the worker.
_STAGE = re.compile(r"[a-z][a-z0-9_]{0,40}")
ATTEMPTS = "logs/training/work_attempts.jsonl"   # legacy history path
FORECAST_VERIFICATION = "timesfm_bits"
GENERATION = f"{STAGES}/input_generation.json"
WAKE = f"{STAGES}/prefect_wake.json"   # When each Prefect-routed worker was last asked for a runner session
WAKE_S = 300   # One session request per Prefect-routed worker this often at most (runner.SESSION_IDLE_S)
COLD_S = 180   # How long a ranked replay with no local room waits for an asked Prefect session to beat
MARKET_PATHS = ("data/", "logs/training/replay_store/", "logs/training/outcome_store/")
# A profile folder name Windows cannot hold: NUL or another control character, <>:"|?*, a trailing dot or
# space (also "." and ".."), or a device name such as NUL or COM1
# Also CONIN$, CONOUT$, COM/LPT with a superscript digit, and spaces before the extension ("CON.txt")
_UNNAMEABLE = re.compile(r'[\x00-\x1f<>:"|?*]|[. ]\Z|\A(con|prn|aux|nul|conin\$|conout\$|com[\d¹²³]|lpt[\d¹²³]) *(\..*)?\Z',
                         re.I)


def work_size(payload):
    """Use the plan's cost proxy, without reading candle or table contents."""
    if payload.get("kind") == "replay":
        return sum(item["bytes"] for item in payload.get("inputs", ()) if "/1m/" in item["path"]) or sum(
            len({tuple(unit["unit"]) for unit in period["units"]}) for period in payload.get("periods", ())) or 1
    if payload.get("kind") == "outcomes":
        return sum(len(unit["keys"]) for unit in payload.get("units", ())) or 1
    if payload.get("kind") == "replay_table_part":
        rows = 0
        for item in payload.get("inputs", ()):
            path = Path(item["path"])
            if path.parent.name != "1m" or path.parent.parent.name not in payload["coins"]:
                continue
            month = re.search(r"-1m-(\d{4})-(\d{2})(-\d{2})?\.zip$", path.name)
            if month:
                rows += 1440 * (1 if month[3] else calendar.monthrange(int(month[1]), int(month[2]))[1])
        return rows or 1
    return payload.get("rows") or sum(item["bytes"] for item in payload.get("inputs", ())) or 1


def outcome_parts(payload):
    """Keep the original pinned inputs and bound the variant-month work of each lease."""
    # Cap each lease at 32 outputs to leave headroom for slower workers within the 80-minute lease ceiling.
    limit = 32

    def claim(units):
        names = {name for unit in units for name in unit["keys"]}
        return {**payload, "units": units, "risk": {name: payload["risk"][name] for name in sorted(names)}}

    batch, count = [], 0
    for unit in payload["units"]:
        items = list(unit["keys"].items())
        for i in range(0, len(items), limit):
            keys = dict(items[i:i + limit])
            if count + len(keys) > limit:
                yield claim(batch)
                batch, count = [], 0
            batch.append({**unit, "keys": keys})
            count += len(keys)
    if batch:
        yield claim(batch)


def replay_parts(payload):
    """Split large replay claims by strategy while retaining the whole period's signal and exit context."""
    from itertools import batched

    for period in payload["periods"]:
        lo, hi = period["period"]
        names = [n for n in payload["strategies"] if any(u["strategy"] == n for u in period["units"])]
        width = 4 if hi - lo >= 180 * 86_400_000 else max(1, len(names))
        for group in batched(names, width):
            picked = [u for u in period["units"] if u["strategy"] in group]
            yield {**payload, "periods": [{**period, "whole": period["whole"] and picked == period["units"],
                                           "units": picked}]}


def _partition_jobs(payloads):
    for payload in payloads:
        if payload["kind"] == "outcomes" and "outcome_scope" in payload:
            yield from outcome_parts(payload)
        elif payload["kind"] == "replay" and payload.get("periods") and "versions" in payload:
            yield from replay_parts(payload)
        else:
            yield payload


def _fold_sizes(root, payloads):
    # Every fold using the same bundle shares timestamps, but has its own fit and validation windows.
    import numpy as np
    from tools import walk_forward as wf

    stamps, rows, out = {}, {}, {}
    for payload in payloads:
        try:
            source, month = payload["inputs"][0]["path"], payload["month"]
            if source not in stamps:
                with np.load(sf.beneath(root, source), allow_pickle=False) as data:
                    stamps[source] = data["ts"]
            if (source, month) not in rows:
                start = wf.holdout._ms(month)
                fit, val, _ = wf.masks(stamps[source], start, wf.month_start(start + 32 * 86_400_000))
                rows[source, month] = int(fit.sum() + val.sum())
            out[id(payload)] = max(1, rows[source, month])
        except (OSError, ValueError, KeyError, IndexError, BadZipFile):
            continue   # Preserve the input-byte estimate if the bundle cannot be read.
    return out


def _read_beat(share, role):
    try:
        beat = sf.get(sf.beneath(sf.lane(share, role, "outbox"), "worker.json"))
        return beat if isinstance(beat, dict) else {}
    except (OSError, ValueError):
        return {}


def _slots(beat, mine):
    if beat.get("draining") or beat.get("new_work") == "pause":
        return 0
    from tools.worker_farm.resources import DESK_RESERVE_GB
    from tools.worker_farm.runner import RAM_PER_JOB_GB

    cap = min(room(beat), beat["slots"]) if type(beat.get("slots")) is int else room(beat)
    running = beat.get("running_leases") if type(beat.get("running_leases")) is int else 0
    available = cap - max(mine, running)
    if type(beat.get("free_ram_gb")) in (float, int):
        reserve = beat.get("reserve_gb")
        reserve = reserve if type(reserve) in (float, int) else DESK_RESERVE_GB
        available = min(available, (beat["free_ram_gb"] - reserve) // RAM_PER_JOB_GB)
    return max(0, int(available))


def _heavy_parts(adapter, payloads):
    parts = set()
    for payload in payloads:
        kind = payload["kind"]
        try:
            outputs = adapter.expected_paths(payload) if kind == "outcomes" else ()
        except (OSError, ValueError, RuntimeError, TypeError, KeyError):
            continue   # Let normal staging record the malformed part.
        if sf.heavy_request({"kind": kind, "payload": payload, "outputs": outputs}):
            parts.add(id(payload))
    return parts


def _heavy_room(share, slots, now):
    return {role: max(0, sf.HEAVY_SLOTS - len(_heavy_leases(share, role, now)))
            for role, count in slots.items() if count}


def seal_round_inputs(root, manifest, bound, coins):
    from tools.worker_farm import trigger

    started = time.monotonic()
    progress = threading.Timer(SEAL_PROGRESS_S, lambda: print(
        f"replay input sealing is still checking files after {SEAL_PROGRESS_S:g} seconds.", flush=True))
    progress.daemon = True
    progress.start()
    try:
        generation = trigger.seal_input_generation(root, bound, coins=coins)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"replay seal unavailable ({type(error).__name__}). Desktops can still prove each lease.", flush=True)
        generation = None
    finally:
        progress.cancel()
        progress.join()
        print(f"replay input seal took {time.monotonic() - started:.2f} seconds.", flush=True)
    sf.save(sf.beneath(root, GENERATION), {"round": bound, "release": manifest["release_id"], "generation": generation})


def _local_status(path):
    """Load coordinator-owned status without the worker transport size limit."""
    try:
        with sf.open_read(path) as stream:
            status = json.load(stream)
    except FileNotFoundError:
        return {}
    if not isinstance(status, dict):
        raise ValueError(f"Expected a status object in {path}")
    return status


def _training_status(root):
    path = sf.beneath(root, "state/auto_train.json")
    try:
        from engine.learning.training_store import read_summary
    except ModuleNotFoundError as error:
        if error.name not in ("engine", "engine.learning", "engine.learning.training_store"):
            raise
        return _local_status(path)  # pinned bundles without the coordinator store
    return read_summary(path)


def _scheduler_status(root, name):
    try:
        from engine.learning.scheduler_store import read_jobs, read_poll
    except ModuleNotFoundError as error:
        if error.name not in ("engine", "engine.learning", "engine.learning.scheduler_store"):
            raise
        return _local_status(sf.beneath(root, f"state/{name}.json"))
    return read_jobs(root) if name == "jobs" else read_poll(root)


def _generation_round(train):
    # Resumes the same checkpoint under a new attempt timestamp.
    return (train.get("resume") or {}).get("id") or train.get("started_s")


def _round_generation(root, manifest):
    """None outside a full Training round, an empty string when the round has no usable seal."""
    try:
        train = _training_status(root)
        if train.get("state") != "running":
            return None
        bound = _generation_round(train)
        stamp = sf.get(sf.beneath(root, GENERATION)) or {}
        if stamp.get("round") == bound and stamp.get("release") == manifest["release_id"]:
            return stamp.get("generation") or ""
    except (OSError, ValueError):
        pass
    return ""


def _dispatch_generation(root, share, manifest, payloads, *, data_view=None):
    generation = _round_generation(root, manifest)
    if generation or (generation is not None and data_view is None):
        return generation
    if not any(f["path"].casefold().startswith(MARKET_PATHS) for p in payloads for f in p.get("inputs", ())):
        return None
    # Standalone market jobs use the latest safe mirror index.
    try:
        return (sf.get(sf.generation_head(share, "inputs")) or {}).get("current") or ""
    except (OSError, ValueError):
        return ""


def generation_ready(share, role, manifest, generation):
    if not generation:
        return False
    from tools.worker_farm import trigger

    return trigger.acknowledged_generation(share, role, manifest["release_id"], generation) == generation


def _seal_required(root, manifest, generation):
    # A full round needs its own seal. A standalone job without a mirror can still prove its safe per-lease inputs.
    return bool(generation or (generation == "" and _round_generation(root, manifest) is not None))


def desk_cause(beat, host, release, now, *, fresh_for=READY_AGE):
    at = beat.get("at")
    if type(at) not in (int, float) or not 0 <= now - at < fresh_for:
        return "off or asleep (no fresh heartbeat)"
    if release and beat.get("release") != release:
        return "another version, it updates by itself"
    if str(beat.get("hostname", "")).casefold() != host.casefold():
        return "heartbeat names another computer"
    if beat.get("mode") == "gaming":
        return "game mode"
    if beat.get("mode") == "pressure":
        return "low memory"
    if beat.get("eligible") is not True:
        return "worker paused" if beat.get("mode") == "paused" else beat.get("reason") or "worker unavailable"
    if type(beat.get("workspace_free_gb")) in (float, int) and beat["workspace_free_gb"] < 2:
        return "low disk"
    return None


class StageActivity:
    def __init__(self, root, stage, clock, peers, sizes, local=LEGACY):
        self.root, self.stage, self.clock, self.peers, self.sizes = root, stage, clock, peers, sizes
        self.last = self.reported = clock()
        self.rows = {role: dict(preparing=0.0, computing=0.0, waiting=0.0, accepted=0, failed=0)
                     for role in (*sorted(peers), local)}   # The coordinator's own row is its role
        self.state = {}
        self.input_paths = {}
        self.work = dict.fromkeys(self.rows, 0)
        self.compute = dict.fromkeys(self.rows, 0.0)
        self.log = None
        try:
            train = _training_status(root)
            log = Path(str(train.get("log"))).resolve().relative_to(Path(root).resolve())
            if train.get("state") == "running" and log.parent.as_posix() == "logs/training":
                self.log = sf.beneath(root, log.as_posix())
        except (OSError, ValueError):
            pass

    def end(self, role, payload, seconds=None, *, failed=False):
        if role not in self.rows:
            return
        self.rows[role]["failed" if failed else "accepted"] += 1
        if type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0 and not failed:
            self.work[role] += self.sizes[id(payload)]
            self.compute[role] += seconds

    def say(self, line):
        if self.log is not None:
            try:
                with self.log.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                return
            except OSError:
                pass
        print(line, flush=True)

    def inputs(self, role, generation):
        if self.input_paths.get(role) == bool(generation):
            return
        self.input_paths[role] = bool(generation)
        path = "uses the verified mirror and proves each lease" if generation else "stages and proves each lease"
        self.say(f"B345 {self.stage} {role} {path}.")

    def tick(self, running=(), preparing=(), *, beats=None, manifest=None, waiting=False,
             finished=False, last_failure=None):
        now = self.clock()
        old = self.state
        self.state = {}
        for role, row in self.rows.items():
            phase, _ = old.get(role, ("waiting", None))
            row[phase] += now - self.last
            cause = (desk_cause((beats or {}).get(role, {}), self.peers[role], manifest["release_id"], now)
                     if role in self.peers and manifest else None)
            self.state[role] = (("waiting", cause) if cause else
                                ("computing", None) if role in running else
                                ("preparing", None) if role in preparing else
                                ("waiting", (last_failure or {}).get(role) or (
                                 "waiting for a slot" if waiting else "no work to offer")))
        self.last = now
        due = now - self.reported >= PROGRESS_S
        if old == self.state and not due and not finished:
            return
        rows = {r: {**{f"{phase}_min": round(v[phase] / 60, 2) for phase in ("preparing", "computing", "waiting")},
                    "accepted": v["accepted"], "failed": v["failed"], "phase": self.state[r][0],
                    "cause": self.state[r][1], "work_per_compute_min": round(self.work[r] * 60 / self.compute[r], 2)
                    if self.compute[r] else None} for r, v in self.rows.items()}
        if due or finished:
            self.reported = now
            self.say(f"B345 {self.stage}: {json.dumps(rows, sort_keys=True)}")
        try:
            sf.save(sf.beneath(self.root, f"{STAGES}/activity-{self.stage}.json"),
                    {"updated": now, "finished": finished, "pcs": rows})
        except (OSError, ValueError):
            pass


class PartProgress:
    """Display-only records. A lease is an assignment, and only a collected result can complete it."""

    def __init__(self, payloads, clock):
        self.clock = clock
        self.revision = 0
        self.plan = [self.describe(payload) for payload in payloads]
        self.results = {}
        self.failures = {}

    @staticmethod
    def describe(payload):
        def name(value):
            return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.+ -]{1,48}", value) else None

        if not isinstance(payload, dict):
            return {"kind": None, "coins": [], "scope": {}}
        coins = payload.get("coins")
        symbols = []
        batches = {}
        if isinstance(coins, (tuple, list)):
            for entry in coins:
                if isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[1], list):
                    if symbol := name(entry[0]):
                        symbols.append(symbol)
                        batches[symbol] = len(entry[1])
                elif symbol := name(entry):
                    symbols.append(symbol)
        if symbol := name(payload.get("sym") or payload.get("coin")):
            symbols.insert(0, symbol)
        scope = {field: value for field in ("strategy", "month", "fold", "model", "algo", "window")
                 if (value := name(payload.get(field))) is not None}
        strategies = payload.get("strategies")
        if isinstance(strategies, dict):
            strategies = list(strategies)
        if isinstance(strategies, (tuple, list)):
            scope["strategies"] = [value for item in strategies if (value := name(item)) is not None]
        periods = payload.get("periods")
        if payload.get("kind") == "replay" and isinstance(periods, list):
            units = {}
            for period in periods:
                entries = period.get("units") if isinstance(period, dict) else None
                for unit in entries if isinstance(entries, list) else ():
                    if isinstance(unit, dict) and (strategy := name(unit.get("strategy"))):
                        units[strategy] = units.get(strategy, 0) + 1
            scope["strategy_units"] = units
        return {"kind": name(payload.get("kind")), "coins": list(dict.fromkeys(symbols)), "scope": scope,
                **({"batches": batches} if batches else {})}

    def finish(self, index, state, worker=None, outputs=None):
        self.results[index] = {"state": state, "worker": worker, "at_s": self.clock(), "outputs": outputs}
        self.revision += 1

    def failed(self, index, worker, reason):
        self.failures.setdefault(index, {})[worker] = {"worker": worker, "reason": reason, "at_s": self.clock()}
        self.revision += 1

    def snapshot(self, queued, preparing, assignments, finished):
        active = {}
        for index, role, attempt in assignments:
            active.setdefault(index, []).append({"worker": role, "attempt": attempt})
        return [
            {"part": index + 1, **plan, "failures": list(self.failures.get(index, {}).values()),
             **(self.results.get(index) or
                ({"state": "assigned", "assignments": active[index]} if index in active and not finished else
                 {"state": "preparing", "worker": preparing[index]} if index in preparing and not finished else
                 {"state": "queued"} if index in queued and not finished else {"state": "unresolved"}))}
            for index, plan in enumerate(self.plan)
        ]


def log_attempt(root, **row):
    """Record a terminal attempt without interrupting worker execution."""
    row = {"schema": 1, "at_s": time.time(), **row}
    try:
        from workers.attempt_store import record_attempt

        record_attempt(root, row)
    except (OSError, sqlite3.Error, ValueError, TypeError):
        logging.getLogger(__name__).exception("Could not record worker attempt")


def _worker_timing(lease, entry, accepted_s):
    """Split an authenticated fresh pool result's elapsed time without changing the speed estimator."""
    if (not lease or not entry or lease.get("sequence") != -1
            or entry.get("origin") != "worker" or not sf.identical(lease, entry)):
        return {}
    # Before the first heartbeat, expiry still identifies the original issue time, even on re-entry.
    issued_s = lease["expires"] - sf.TTL
    elapsed = accepted_s - issued_s
    compute = entry.get("compute_s")
    if type(compute) not in (int, float) or not 0 <= compute <= elapsed < math.inf:
        return {}
    return {"timing": {"lease_issued_s": issued_s, "accepted_s": accepted_s, "lease_to_accept_s": elapsed,
                       "worker_compute_s": compute, "mixed_overhead_s": elapsed - compute}}


def _measured(share, role, lease):
    """What the desktop's own heartbeat measured at the attempt's end, and how many beats the lease saw."""
    out = {"heartbeats": None, "cpu_percent": None, "free_ram_gb": None, "gpu_percent": None}
    try:
        state = sf.get(sf.lease_record(share, lease)) or {}
        if type(state.get("sequence")) is int and state.get("attempt") == lease.get("attempt"):
            out["heartbeats"] = state["sequence"] + 1
        beat = sf.get(sf.beneath(sf.lane(share, role, "outbox"), "worker.json")) or {}
        out.update({k: beat.get(k) for k in ("cpu_percent", "free_ram_gb", "gpu_percent")
                    if type(beat.get(k)) in (int, float)})
    except (OSError, ValueError, TypeError):
        pass
    return out


def roles(root, reading=None):
    """(this coordinator's role, its remote worker roles) from the validated membership; a missing or refused
    profile is labelled as the legacy farm (the Worker_local beside POOL_LEAD and Worker_peer). Labels only: profile decides dispatch.
    reading: the caller's validated(root), so one view or pass reads the profile once."""
    farm, _refused = reading or validated(root)
    return (farm["own"], tuple(sorted(farm["peers"]))) if farm else (LEGACY, PEERS)


def _this_host(host):
    return isinstance(host, str) and host.casefold() == socket.gethostname().casefold()


@functools.lru_cache(maxsize=1)
def _hardware_role():
    """Which of the three PCs this is by its processor, as resources checks every worker's enrollment;
    None when it cannot be told."""
    try:
        from tools.worker_farm import resources
        role = resources._role_of_cpu(resources._cpu_name())
    except (OSError, ImportError):
        return None
    return role if role in WORKERS else None


def _remote_drive(path):
    if os.name != "nt" or not path.drive or path.drive.startswith("\\\\"):
        return False
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(path.drive + "\\") == 4   # DRIVE_REMOTE: a mapped network drive


def _described_dir(root, value, what):
    path = at_desk(root, value) if isinstance(value, str) and value else None
    if path is None or not path.is_absolute():
        raise ValueError(f"The {what} is not a folder path")
    if any(_UNNAMEABLE.search(part) for part in Path(value).parts[1 if Path(value).anchor else 0:]):
        raise ValueError(f"The {what} names a folder Windows cannot hold")
    return path


def _local_dir(root, value, what):
    """Refuse remote, redirected or incompatible profile folders before using them."""
    path = _described_dir(root, value, what)
    remote = f"The {what} must be a folder on this PC, not a share, a mapped drive or a link to one"
    if str(path).startswith("\\\\") or _remote_drive(path):
        raise ValueError(remote)
    real = Path(os.path.realpath(path))
    if str(real).startswith("\\\\") or _remote_drive(real):
        raise ValueError(remote)
    if real.exists() and not real.is_dir():
        raise ValueError(f"The {what} is a file, not a folder")
    return path


def membership(root):
    """The one validated reading of state/worker_farm.json, for dispatch, pruning, input generations, the
    round and the dashboard alike. None when this PC has no profile; ValueError (the reason) when it may not use it;
    else {"own": the coordinator's role, "hosts": every enrolled lane {role: host} (a legacy profile may name the Worker_local's
    own isolated lane), "peers": the remote workers {role: host}, "share", "release": Paths, "enabled", "schema"}.
    Schema 1 (legacy) is the Worker_local's alone: this PC's processor is the Worker_local's, no worker entry names this PC, and a
    "worker_local" entry (its own isolated lane) names this PC. Schema 2 names its coordinator: this PC by host, and neither its
    role nor its host among the workers, and may name the workers whose leases start through POOL_LEAD's Prefect ("prefect":
    roles, see prefect_wake). All hosts are distinct (case-insensitive). Spool and release: _local_dir.
    "stamp" is the file's identity after the read, so any rewrite (also back to the same bytes) differs."""
    try:
        path = sf.beneath(root, PROFILE)
        farm = sf.read(path)
        stamp = os.stat(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ValueError(f"The worker profile cannot be read ({type(error).__name__})") from None
    # A file that holds null is a malformed profile, not a missing one
    return {**_member(root, farm), "stamp": (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)}


def validated(root):
    """(membership(root), None), or (None, why this PC may not use its profile): the one reading a dispatch
    pass or a dashboard view shares, so its roles, folders, Prefect routes and pause agree."""
    try:
        return membership(root), None
    except ValueError as error:
        return None, str(error)


def _profile_fields(farm):
    schema = farm.get("schema") if isinstance(farm, dict) else None
    coordinated = schema in (COORDINATED, POOL_SCHEMA)
    keys = {"schema", "enabled", "spool", "release_dir", "workers", *(["coordinator"] if coordinated else [])}
    optional = {"enrollment"} if schema == POOL_SCHEMA else {"prefect"} if schema == COORDINATED else set()
    if (not isinstance(farm, dict) or set(farm) - optional != keys
            or schema not in (sf.SCHEMA, COORDINATED, POOL_SCHEMA) or type(farm["enabled"]) is not bool):
        raise ValueError("Invalid controller profile")
    hosts = farm["workers"]
    if (not isinstance(hosts, dict) or set(hosts) - WORKERS or schema == POOL_SCHEMA and hosts
            or not all(isinstance(h, str) and h.strip() == h and h for h in hosts.values())):
        raise ValueError("Unknown computer role")
    return schema, hosts


def _profile_coordinator(farm, hosts):
    lead = farm["coordinator"]
    if (not isinstance(lead, dict) or set(lead) != {"role", "host"} or not isinstance(lead["role"], str)
            or lead["role"] not in WORKERS or not isinstance(lead["host"], str) or not lead["host"]):
        raise ValueError("Invalid coordinator identity")
    if lead["role"] in hosts or any(host.casefold() == lead["host"].casefold() for host in hosts.values()):
        raise ValueError("The coordinator cannot also be one of its own workers")
    if not all(isinstance(farm[name], str) and Path(farm[name]).is_absolute() for name in ("spool", "release_dir")):
        raise ValueError("A schema 2 profile names its spool and release by absolute path")
    routed = farm.get("prefect", [])
    from tools.worker_farm.prefect_bridge import ROUTED
    if (not isinstance(routed, list)
            or not all(isinstance(role, str) and role in ROUTED and role in hosts for role in routed)
            or len(set(routed)) != len(routed)):
        raise ValueError(f"A profile routes through Prefect only its own workers among {', '.join(ROUTED)}")
    return lead, routed


def _member(root, farm):
    schema, hosts = _profile_fields(farm)
    if schema == POOL_SCHEMA:
        hosts = {item["lane"]: item["host"] for item in pool_state(root, farm)["devices"].values()
                 if item["status"] == "approved"}
    if len({h.casefold() for h in hosts.values()}) != len(hosts):
        raise ValueError("Two roles name the same computer")
    if schema in (COORDINATED, POOL_SCHEMA):
        lead, routed = _profile_coordinator(farm, hosts)
        if schema == POOL_SCHEMA and lead["role"] != "pool_lead":
            raise ValueError("POOL_LEAD is the B363 pool coordinator")
        if not _this_host(lead["host"]):
            raise ValueError(f"This PC is not the coordinator the profile names ({lead['host']})")
        own, peers = lead["role"], dict(hosts)
    else:   # schema 1: the Worker_local's own legacy profile; its "worker_local" entry is its own isolated lane, never a remote worker
        if any(_this_host(h) for r, h in hosts.items() if r != LEGACY):
            raise ValueError("This PC is a worker in this legacy profile; only the Worker_local coordinates it")
        if LEGACY in hosts and not _this_host(hosts[LEGACY]):
            raise ValueError(f"This legacy profile's own Worker_local lane names another PC ({hosts[LEGACY]})")
        if (seen := _hardware_role()) != LEGACY:
            raise ValueError("A legacy (schema 1) profile is the Worker_local's alone; this PC is "
                             + (f"the {NAMES[seen]}" if seen else "not recognised as the Worker_local"))
        own, peers, routed = LEGACY, {r: h for r, h in hosts.items() if r in PEERS}, []
    return {"own": own, "hosts": dict(hosts), "peers": peers, "enabled": farm["enabled"], "schema": schema,
            "prefect": tuple(routed),
            "share": _local_dir(root, farm["spool"], "spool"), "release": _local_dir(root, farm["release_dir"], "release")}


def topology(root):
    """A key of the validated membership (or of its refusal): a dashboard snapshot made under one topology
    is never shown under another."""
    try:
        farm = membership(root)
    except ValueError as error:
        return ("refused", str(error))
    if not farm:
        return None
    pool_stamp = None
    if farm["schema"] == POOL_SCHEMA:
        try:
            pool_stamp = sf.beneath(_registry_root(root), POOL_STATE).stat().st_mtime_ns
        except FileNotFoundError:
            pass
    return (farm["own"], tuple(sorted(farm["peers"].items())), farm["enabled"], farm["prefect"],
            str(farm["share"]), str(farm["release"]), pool_stamp)


def prefect_ready(root, reading=None):
    """For the Training page: {role: what Prefect was last asked for that worker} of the Prefect-routed
    workers of a validated profile ({} when none is routed). reading: the view's validated(root)."""
    farm, _refused = reading or validated(root)
    try:
        wake = (sf.get(sf.beneath(root, WAKE)) or {}) if farm and farm["prefect"] else {}
    except (OSError, ValueError):
        return {}
    wake = wake if isinstance(wake, dict) else {}
    return {role: wake.get(role) if isinstance(wake.get(role), dict) else {} for role in (farm or {}).get("prefect", ())}


def profile(root, check_environment=True):
    """(share, verified manifest, {role: host}) of an enabled profile, else None (the farm is off). only through
    membership's validation (a copied Worker_local profile on POOL_LEAD would lease to POOL_LEAD itself through a local folder that is
    not the Worker_local's share); a profile that is off is off before it is validated, as before."""
    farm = sf.get(sf.beneath(root, PROFILE))
    if not isinstance(farm, dict) or farm.get("enabled") is not True:
        return None
    farm = _member(root, farm)
    return farm["share"], verify(farm["release"], check_environment=check_environment), farm["hosts"]


def _enrollment_path(root):
    return sf.beneath(sf.real_root(root).parent, ENROLLMENT_DIR)


def staged_enrollment(root):
    """Pairing is available only under a legacy profile and an isolated, paused staging scope."""
    scope = _enrollment_path(root)
    farm = sf.get(sf.beneath(scope, PROFILE))
    if farm is None:
        return None
    live = sf.get(sf.beneath(root, PROFILE))
    if not isinstance(live, dict) or type(live.get("schema")) is not int or live["schema"] not in (sf.SCHEMA, COORDINATED):
        return None
    schema, hosts = _profile_fields(live)
    # POOL_LEAD can hold a valid legacy worker profile without being its dispatcher. Check the
    # profile description without resolving its paths or authorizing its lanes.
    if len({host.casefold() for host in hosts.values()}) != len(hosts):
        raise ValueError("The legacy worker profile is invalid")
    for field in ("spool", "release_dir"):
        if str(_described_dir(root, live[field], field)).startswith("\\\\"):
            raise ValueError("The legacy worker profile names a remote folder")
    if schema == COORDINATED:
        _profile_coordinator(live, hosts)
    if (not isinstance(farm, dict) or farm.get("schema") != POOL_SCHEMA
            or farm.get("enabled") is not False or "enrollment" in farm):
        raise ValueError("The enrollment profile must be an isolated, paused POOL_LEAD pool")
    reading = _member(scope, farm)
    for kind in ("share", "release"):
        expected = sf.beneath(scope, "spool" if kind == "share" else "release")
        if reading[kind] != expected:
            raise ValueError("The enrollment profile must use its own spool and release paths")
    return scope


def _registry_root(root, farm=None):
    if farm is None:
        farm = sf.get(sf.beneath(root, PROFILE))
    if not isinstance(farm, dict) or farm.get("schema") != POOL_SCHEMA or "enrollment" not in farm:
        return Path(root)
    if farm["enrollment"] is not True:
        raise ValueError("Invalid POOL_LEAD enrollment registry selection")
    scope = _enrollment_path(root)
    if not scope.is_dir():
        raise ValueError("The POOL_LEAD enrollment registry is unavailable")
    return scope


def _profile_guard(root):
    return sf.locked(sf.beneath(root, GUARD), attempts=GUARD_TRIES)


@contextlib.contextmanager
def guard(root):
    """The profile guard. The dashboard's Pause / Resume replaces the profile under it; a dispatch
    reads the profile one last time and publishes a lease under it (_issue), and prefect_wake writes a session ticket
    under it. So a lease or a ticket is out before the profile changes, or it reads the change and is never made."""
    with _profile_guard(root):
        try:
            registry = _registry_root(root)
        except (OSError, ValueError):
            # Callers still validate the profile and report why it cannot be used.
            registry = Path(root)
        if registry == Path(root):
            yield
        else:
            # The operating profile and enrollment listener serialize changes to the same registry.
            with _profile_guard(registry):
                yield


@contextlib.contextmanager
def _pool_change_root(root, enrollment_only):
    if not enrollment_only:
        with guard(root):
            yield root
        return
    # Recheck the mode under the same live-then-registry lock order as cutover.
    with _profile_guard(root):
        scope = _enrollment_path(root)
        if not sf.beneath(scope, PROFILE).is_file():
            raise ValueError("The staged enrollment profile is unavailable")
        with _profile_guard(scope):
            if staged_enrollment(root) != scope:
                raise ValueError("Pairing requires a valid legacy worker profile on POOL_LEAD")
            yield scope


def pool_state(root, farm=None):
    return sf.get(sf.beneath(_registry_root(root, farm), POOL_STATE)) or {"devices": {}, "enroll_until": 0}


def pool_device(root, fingerprint, farm=None):
    device = pool_state(root, farm)["devices"].get(fingerprint)
    return device if device and device["status"] == "approved" else None


def pool_enroll(root, certificate, name, host, cores, ram_gb, *, now=None, enrollment_only=False):
    """Request approval for a public certificate. The private key stays on the worker."""
    import ssl

    now = time.time() if now is None else now
    if (not isinstance(certificate, str) or not 1 <= len(certificate) <= 8192
            or certificate.count("-----BEGIN CERTIFICATE-----") != 1
            or certificate.count("-----END CERTIFICATE-----") != 1 or not sf.worker_name(name)
            or not isinstance(host, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,62}", host)
            or type(cores) is not int or not 1 <= cores <= 1024
            or type(ram_gb) not in (int, float) or not 0 < ram_gb <= 1024 * 1024):
        raise ValueError("Invalid worker identity or resources")
    certificate = certificate.strip()
    fingerprint = hashlib.sha256(ssl.PEM_cert_to_DER_cert(certificate)).hexdigest()
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_verify_locations(cadata=certificate)
    with _pool_change_root(root, enrollment_only) as root:
        farm = membership(root)
        if (not farm or farm["schema"] != POOL_SCHEMA or enrollment_only and farm["enabled"]
                or name == farm["own"] or _this_host(host)):
            raise ValueError("This worker needs a B363 coordinator and a distinct name and host")
        state = pool_state(root)
        devices = state["devices"]
        item = devices.get(fingerprint)
        expires_at = item.get("expires_at", math.inf) if item else math.inf
        if item and (item["status"] != "pending" or expires_at > now):
            return {"status": item["status"], "fingerprint": fingerprint}
        if state["enroll_until"] <= now:
            if item:
                return {"status": "expired", "fingerprint": fingerprint}
            raise PermissionError("Open Add worker on the Training page")
        # A short enrolment window limits requests from unauthenticated devices.
        devices = {key: item for key, item in devices.items()
                   if item["status"] != "pending" or now - item["requested_at"] < ENROLL_S * 2}
        if sum(item["status"] == "pending" for item in devices.values()) >= 32:
            raise ValueError("Too many pending workers")
        devices[fingerprint] = {"name": name, "lane": f"{name[:50]}-{fingerprint[:12]}",
                                "host": host, "certificate": certificate, "cores": cores,
                                "ram_gb": ram_gb, "requested_at": now, "status": "pending", "mode": "ready",
                                "power": "full", "sync_revision": 0}
        if enrollment_only:
            devices[fingerprint]["expires_at"] = state["enroll_until"]
        sf.save(sf.beneath(_registry_root(root), POOL_STATE), {**state, "devices": devices})
    return {"status": "pending", "fingerprint": fingerprint}


def pool_control(root, action, fingerprint=None, *, now=None, enrollment_only=False):
    if enrollment_only and action not in ("add", "accept", "reject", "remove"):
        raise ValueError("Only fingerprint approval and revocation are available while pairing")
    now = time.time() if now is None else now
    with _pool_change_root(root, enrollment_only) as root:
        farm = membership(root)
        if not farm or farm["schema"] != POOL_SCHEMA:
            raise ValueError("The B363 pool needs a coordinator profile")
        if enrollment_only and farm["enabled"]:
            raise ValueError("The staged enrollment profile is unavailable")
        state = pool_state(root)
        devices = state["devices"]
        if action == "add":
            state["enroll_until"] = now + ENROLL_S
        else:
            item = devices.get(fingerprint) if isinstance(fingerprint, str) else None
            if not item:
                raise ValueError("Unknown worker")
            status = item["status"]
            if status == "pending" and item.get("expires_at", math.inf) <= now:
                raise ValueError("The pairing request expired. Open a new pairing window.")
            if action == "accept" and status == "pending":
                if any(other["status"] == "approved" and
                       (other["name"] == item["name"] or other["host"].casefold() == item["host"].casefold())
                       for other in devices.values()):
                    raise ValueError("An approved worker already uses that name or host")
                item["status"] = "approved"
            elif action == "reject" and status == "pending":
                item["status"] = "rejected"
            elif action == "remove" and status == "approved":
                item["status"] = "revoked"
            elif status == "approved" and action in ("pause", "resume", "drain"):
                item["mode"] = {"pause": "paused", "resume": "ready", "drain": "draining"}[action]
            elif status == "approved" and action in ("full", "light"):
                item["power"] = action
            elif status == "approved" and action == "sync":
                item["sync_revision"] += 1
            else:
                raise ValueError("This action is unavailable for that worker")
        sf.save(sf.beneath(_registry_root(root), POOL_STATE), state)
    return state["enroll_until"]


def pool_confirm(root, fingerprint, *, now=None):
    """An approved certificate holder confirms the same identity over TLS."""
    with _pool_change_root(root, enrollment_only=True) as root:
        farm = membership(root)
        if not farm or farm["schema"] != POOL_SCHEMA or farm["enabled"]:
            raise PermissionError("The staged enrollment profile is unavailable")
        state = pool_state(root)
        item = state["devices"].get(fingerprint)
        if not item or item["status"] != "approved":
            raise PermissionError("Worker approval is required")
        if "confirmed_at" not in item:
            item["confirmed_at"] = time.time() if now is None else now
            sf.save(sf.beneath(_registry_root(root), POOL_STATE), state)
        return {"status": "paired", "fingerprint": fingerprint, "confirmed_at": item["confirmed_at"]}


def pool_modes(root, farm):
    """The lanes that may work. A PC that gave a wrong result is out for the rest of the round."""
    if not farm or farm["schema"] != POOL_SCHEMA:
        return {}
    wrong = second_check.wrong(root)
    return {item["lane"]: item["mode"] for item in pool_state(root)["devices"].values()
            if item["status"] == "approved" and item["lane"] not in wrong}


def pool_name(root, role):
    """The name a PC was approved under, for the round's log and its card."""
    try:
        return next((item["name"] for item in pool_state(root)["devices"].values() if item["lane"] == role),
                    NAMES.get(role, role))
    except (OSError, ValueError, KeyError, TypeError):
        return NAMES.get(role, role)


def round_line(root, line):
    """One line in the running round's own log, else on the console."""
    StageActivity(root, "", time.time, {}, {}).say(line)


def say_idle(root, work, why, roles=None):
    """Never a silent refusal: each PC that gets none of this work, and why, in the round's log."""
    for role in _enrolled(root) if roles is None else roles:
        round_line(root, f"  {pool_name(root, role)}: no {work} work, {why(role) if callable(why) else why}.")


def _pool_generation(root, farm, release):
    return sf.digest({"release": release, "profile": list(farm["stamp"]), "round": _round(root)})


def grant_pool_session(root, release, generation):
    """The POOL_LEAD Prefect flow authorizes one Engine session and never starts worker compute."""
    with guard(root):
        farm = membership(root)
        path = sf.beneath(root, POOL_SESSION)
        ticket = sf.get(path) or {}
        if (not farm or farm["schema"] != POOL_SCHEMA or not farm["enabled"]
                or generation != _pool_generation(root, farm, release)
                or (ticket.get("release"), ticket.get("generation")) != (release, generation)):
            raise ValueError("Pool session changed before Prefect started")
        sf.save(path, {**ticket, "granted": True})


def pool_session(root, reading, release, now, *, ask=False):
    from tools.worker_farm import prefect_bridge as pb

    farm, _ = reading
    if not farm or farm["schema"] != POOL_SCHEMA:
        return True
    generation = _pool_generation(root, farm, release)
    path = sf.beneath(root, POOL_SESSION)
    ticket = sf.get(path) or {}
    current = ticket.get("generation") == generation
    if current and ticket.get("granted") is True:
        return True
    if not ask or not farm["enabled"] or current and _within(ticket.get("at"), now, 60):
        return False
    new = {"generation": generation, "release": release, "at": now, "granted": False}
    try:
        with guard(root):
            if validated(root) != reading:
                return False
            sf.save(path, new)
        run = pb.start_run(pb.coordinator(release), pb.ENGINE_QUEUE, generation=generation,
                           key=f"engine-{generation}-{int(now // 60)}")
        patch = {"flow_run": run}
    except (pb.BridgeError, OSError, ValueError) as error:
        patch = {"error": str(error)[:200]}
    with guard(root):
        ticket = sf.get(path) or {}
        if ticket.get("generation") == generation:
            sf.save(path, {**ticket, **patch})
            return ticket.get("granted") is True
    return False


def _issue(root, start, controller, request, role, *, replica=False, generation=None):
    """The last profile check and the lease's publication, both under guard: the lease, None (a
    result was accepted meanwhile), or False (the profile no longer reads as `start`: no lease)."""
    with guard(root):
        reading = validated(root)
        if not _bound(start, reading):
            return False
        farm = reading[0]
        if farm and farm["schema"] == POOL_SCHEMA:
            if pool_modes(root, farm).get(role) != "ready" or not pool_session(
                    root, reading, request["release"], controller.clock()):
                raise BlockingIOError("This worker is not taking new work")
            beat = _read_beat(controller.root, role)
            if beat.get("draining") or beat.get("new_work") == "pause":
                raise BlockingIOError("This worker is draining or has paused new work")
            if generation and not generation_ready(controller.root, role, {"release_id": request["release"]}, generation):
                raise BlockingIOError("This worker has not proved the sealed inputs")
            if sf.heavy_request(request):
                heavy = _heavy_leases(controller.root, role, controller.clock())
                if len(heavy - {sf.digest(request)}) >= sf.HEAVY_SLOTS:
                    raise BlockingIOError("This worker has reached its heavy lease limit")
        if request["kind"] == "outcomes":
            from tools.worker_farm import training

            training.check_scope(root, request["payload"])
        return controller.issue(request, role, replica=True) if replica else controller.issue(request, role)


def _ticket(root, reading, path, ticket):
    """prefect_wake's fence once Prefect named the deployment: under guard, write the session's
    ticket while the profile still reads as `reading` (True), else withdraw any stale ticket there (False: no run)."""
    with guard(root):
        if validated(root) != reading:
            _withdraw(root, reading[0])
            return False
        sf.save(path, ticket)
        return True


def _generation(release, role, farm):
    """A session's generation, owned by the profile reading it was asked under (its file identity)."""
    return sf.digest({"release": release, "role": role, "profile": list(farm["stamp"])})


def _void(path):
    """Remove a session ticket. Windows refuses to delete a file another process holds open (a
    sharing violation, also over SMB); a reader's handle shares writing, so the ticket is then emptied in place, which
    no runner accepts. OSError when neither is possible."""
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        with open(path, "r+b") as held:
            held.truncate()


def _withdraw(root, farm):
    """The caller holds guard: withdraw each session ticket in `farm`'s Prefect lanes that the
    profile, read now, does not own (paused, changed, refused or removed). The current generation's ticket stays, so an
    older stage never withdraws the session asked for after a Resume. Returns the roles whose stale ticket remains."""
    now, left = validated(root)[0], []
    for role in farm["prefect"] if farm else ():
        try:
            path = sf.beneath(sf.lane(farm["share"], role, "inbox"), runner.SESSION)
            try:
                ticket = sf.get(path)
            except ValueError:
                ticket = {}   # an emptied or damaged ticket: remove it
            if ticket is None or (now and now["enabled"] and role in now["prefect"] and isinstance(ticket, dict)
                                  and ticket.get("generation") == _generation(ticket.get("release"), role, now)):
                continue
            _void(path)
        except (OSError, ValueError, TypeError):
            left.append(role)
    return left


def withdraw_sessions(root, start, held=False):
    """The profile no longer reads as `start` (a pass saw it change, or the dashboard's Pause / Resume
    just replaced it): no Prefect session asked for under `start` may start now (the worker's runner checks its
    ticket when its session starts and before each pass). under guard (held: the caller holds
    it), and only tickets the current profile does not own. Returns the roles whose stale ticket remains (all of them
    when the guard stayed busy): the caller must not report the change as complete."""
    try:
        with contextlib.nullcontext() if held else guard(root):
            return _withdraw(root, start[0])
    except BlockingIOError:
        return list(start[0]["prefect"]) if start[0] else []


def prefect_wake(root, release, roles, ready, waiting, now=None, reading=None):
    """While work waits, ask POOL_LEAD's Prefect (pool ComputeCluster, the role's own queue) for one runner
    session of this release on each Prefect-routed worker without a fresh heartbeat, at most once per WAKE_S. The
    session's runner binds the release to its own verified manifest and then takes leases as the native runner does.
    Never raises: a failure (Prefect down, a paused queue, no deployment) is recorded in WAKE for the Training page and
    the work goes on locally and on the other lanes. Returns {role: the last request}. reading: the pass's
    validated(root). each request is made only while the profile still reads exactly as `reading`.
    the run is created only if, once Prefect named the deployment (however late), the profile still
    reads as `reading`; then, under guard, the role's ticket (this release and the profile's generation) is written
    to its inbox and the run carries that generation. A change after that (a late answer, a rollback, Pause) removes
    the ticket here or in the next pass (withdraw_sessions), and the session refuses to start."""
    if not waiting:
        return {}
    reading = reading or validated(root)
    farm, _refused = reading
    routed = [role for role in (farm or {}).get("prefect", ()) if role in roles and role not in ready]
    if not routed or not farm["enabled"]:
        return {}
    from tools.worker_farm import prefect_bridge as pb

    now = time.time() if now is None else now
    path = sf.beneath(root, WAKE)
    try:
        seen = sf.get(path) or {}
    except (OSError, ValueError):
        seen = {}
    seen = seen if isinstance(seen, dict) else {}
    for role in routed:
        last = seen.get(role) if isinstance(seen.get(role), dict) else {}
        generation = _generation(release, role, farm)
        if last.get("release") == release and last.get("generation") == generation and _within(last.get("at"), now,
                                                                                                WAKE_S):
            continue
        if validated(root) != reading:   # Changed (also and back) since the pass read it: ask for nothing
            break
        entry = {"at": now, "release": release, "generation": generation}
        try:
            ticket = sf.beneath(sf.lane(farm["share"], role, "inbox"), runner.SESSION)
            written = {"schema": 1, "role": role, "release": release, "generation": generation, "at": now}
            entry["flow_run"] = pb.start_run(pb.coordinator(release), role, generation=generation,
                                             fence=functools.partial(_ticket, root, reading, ticket, written),
                                             key=f"{release}-{role}-{int(now // WAKE_S)}-{generation[:12]}")
            if validated(root) != reading:   # Answered after a change: that session must not start
                left = withdraw_sessions(root, reading)
                raise pb.BridgeError("the worker profile changed before Prefect answered; that session will not start"
                                     + (" (its ticket is still held open; withdrawn at the next pass)" if left else ""))
            print(f"asked Prefect ({pb.POOL}/{role}) for a {NAMES.get(role, role)} runner session.", flush=True)
        except pb.Fenced:
            break   # as a change seen before the request: nothing asked, nothing recorded
        except (pb.BridgeError, OSError, ValueError) as error:
            entry.pop("flow_run", None)
            entry["error"] = str(error)[:200]
            print(f"Prefect could not start a {NAMES.get(role, role)} runner session: {entry['error']}", flush=True)
        seen[role] = entry
    try:
        sf.save(path, seen)
    except (OSError, ValueError):
        pass
    return seen


def _within(at, now, seconds):
    """`at` is a recorded time (epoch s) less than `seconds` before now."""
    return isinstance(at, (int, float)) and 0 <= now - at < seconds


def _paused(reading):
    """Pause workers (the profile's "enabled": false) or a profile this PC may no longer use stops new
    leases at once, also in the middle of a stage or a Prefect session; leases already out are still collected or
    retired. No profile file at all is not a pause: the caller then named its lanes itself."""
    farm, refused = reading
    return bool(refused) or (farm is not None and not farm["enabled"])


def _bound(start, reading):
    """A dispatch or stage issues a lease only while the profile reads exactly as when it began (role,
    workers, Prefect routes, spool, release) and is on. Paused, refused, null, removed or changed ends its issuance for
    good: the leases already out are still collected, also when the profile changes back meanwhile. the
    reading's stamp makes a rewrite seen only in between (A, then B, then A again) a change too."""
    return reading == start and not _paused(reading)


def _planned(start, share, hosts):
    """The spool and lanes a dispatch was handed are those of the profile it began under (none: the caller
    named its lanes itself)."""
    farm = start[0]
    return farm is None or (farm["share"] == Path(share) and all(farm["hosts"].get(r) == h for r, h in hosts.items()))


def _cold(wake, beats, hosts, release, now):
    """The workers among `beats` whose Prefect runner session was asked for this release within COLD_S and
    whose session of this release has not beaten since: a PC still starting up, not one that is busy. a
    heartbeat of another release or another computer (a retired session still beating) is not that session."""
    return [role for role, asked in wake.items()
            if role in beats and isinstance(asked, dict) and asked.get("release") == release and asked.get("flow_run")
            and _within(asked.get("at"), now, COLD_S)
            and not (beats[role].get("release") == release and _within(beats[role].get("at"), now, READY_AGE)
                     and str(beats[role].get("hostname", "")).casefold() == hosts[role].casefold())]


DESK_FULL = 90         # A desktop at its CPU ceiling cannot take a new lease.


def _live_lease(share, role, path, now):
    """The controller's record of the lease in role's inbox file `path` when it is that same lease (job, attempt,
    worker) and within its expiry and deadline, else None: an inbox copy left behind by a retired, expired or reissued
    lease is no work. Malformed files raise (OSError, ValueError, TypeError, KeyError, AttributeError)."""
    if not re.fullmatch(r"[0-9a-f]{32}\.json", path.name):
        return None
    lease = sf.get(path) or {}
    current = sf.get(sf.lease_record(share, lease)) or {}
    # The inbox expiry is the original one. Only the controller renews or retires it.
    return current if (lease["worker"] == role and lease["attempt"] == path.stem and sf.identical(lease, current)
                       and now < min(current["expires"], current["deadline"])) else None


def _heavy_leases(share, role, now):
    jobs = set()
    for path in sf.lane(share, role, "inbox").glob("*.json"):
        try:
            lease = _live_lease(share, role, path, now)
            if lease and sf.heavy_request(lease["request"]):
                jobs.add(lease["job"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue   # An inbox copy may disappear or be incomplete while a lease is retired.
    return jobs


def _desk_has_work(share, role, outbox, now):
    for path in sf.lane(share, role, "inbox").glob("*.json"):
        try:
            if _live_lease(share, role, path, now):
                return True
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    for path in outbox.glob("*.heartbeat.json"):
        try:
            if (re.fullmatch(r"[0-9a-f]{32}\.heartbeat\.json", path.name)
                    and 0 <= now - path.stat().st_mtime < READY_AGE):
                return True
        except OSError:
            continue
    return False


def desk_state(root, now=None):
    """{role: {eligible, cpu_percent, cap_pct}} of the enrolled POOL_LEAD/Worker_peer from their heartbeats; cheap enough for
    the Worker_local cap watcher (no release verification: eligibility for leases stays eligible below)."""
    now = time.time() if now is None else now
    try:   # Only a validated profile's workers, on its validated share
        farm = membership(root)
    except ValueError:
        farm = None
    if not farm or not farm["enabled"]:
        return {}
    out = {}
    for role, host in farm["peers"].items():
        beat, ready, working = {}, False, False
        try:
            share = farm["share"]
            outbox = sf.lane(share, role, "outbox")
            try:
                beat = sf.get(sf.beneath(outbox, "worker.json"))
            except (OSError, ValueError):
                beat = None
            if not isinstance(beat, dict):
                beat = {}
            if not beat or str(beat.get("hostname", "")).casefold() == str(host).casefold():
                fresh = isinstance(beat.get("at"), (int, float)) and 0 <= now - beat["at"] < READY_AGE
                working = _desk_has_work(share, role, outbox, now)   # A live lease or job heartbeat
                ready = beat.get("eligible") is True if fresh else working
        except (OSError, ValueError, TypeError, KeyError):
            pass
        out[role] = {"eligible": ready, "working": working,
                     "cpu_percent": beat.get("cpu_percent"), "cap_pct": beat.get("cap_pct")}
    return out


def eligible(share, manifest, hosts, now):
    for role, host in sorted(hosts.items()):   # This order is the dispatch priority: pool_lead, worker_peer, worker_local
        try:
            status = sf.get(sf.beneath(sf.lane(share, role, "outbox"), "worker.json"))
            if (status and status.get("worker") == role and status.get("release") == manifest["release_id"]
                    and status.get("schema") == sf.SCHEMA and status.get("eligible") is True
                    and status.get("hostname", "").casefold() == host.casefold()
                    and 0 <= now - status["at"] < READY_AGE):
                yield role
        except (OSError, ValueError, TypeError, KeyError):
            continue


def pool_lanes(root, share, manifest, now, reading, waiting, lanes):
    farm, _ = reading
    if not farm or farm["schema"] != POOL_SCHEMA:
        return lanes
    if not lanes or not pool_session(root, reading, manifest["release_id"], now, ask=waiting):
        return []
    modes = pool_modes(root, farm)
    speed = pool_speeds(root)
    return sorted((role for role in lanes if modes.get(role) == "ready" and
                   _within(_read_beat(share, role).get("at"), now, STEAL_S)),
                  key=lambda role: (-speed.get(role, 1), role))


def pool_speeds(root):
    """Cost units per second from the bounded attempt history, per worker."""
    from workers.attempt_store import iter_attempts

    try:
        rows = list(iter_attempts(root, newest=True, limit=512))
    except (OSError, sqlite3.Error, ValueError):
        logging.getLogger(__name__).exception("Worker speed history unavailable")
        return {}
    totals = {}
    for row in rows:
        try:
            if not row.get("accepted") or not sf.worker_name(row.get("machine")):
                continue
            elapsed = row.get("compute_s") or row["ended_s"] - row["issued_s"]
            units = row.get("estimated_work") or row.get("units")
            if type(units) not in (int, float) or not units > 0 or not elapsed > 0:
                continue
            work, seconds = totals.get(row["machine"], (0, 0))
            totals[row["machine"]] = work + units, seconds + elapsed
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return {role: work / seconds for role, (work, seconds) in totals.items()}


def pool_stalled(share, role, lease, issued, now):
    if not _within(_read_beat(share, role).get("at"), now, STEAL_S):
        return True
    beat = sf.get(sf.heartbeat_path(share, lease)) or {}
    return now - (beat.get("seen_s") or issued) >= STEAL_S


class _MissedStarts:
    """Back off each lane, bound each part's retries, and distinguish a reported drain from a silent runner."""

    def __init__(self):
        self.until = {}
        self.draining_attempts = set()
        self.drain_retry_used = set()
        self.by_role = Counter()
        self.by_part = Counter()

    def observe(self, lease, beat, issued, now):
        at = beat.get("at")
        if (beat.get("draining") is True and beat.get("worker") == lease["worker"]
                and beat.get("release") == lease["request"]["release"]
                and _within(at, now, READY_AGE) and at >= issued):
            self.draining_attempts.add(lease["attempt"])

    def missed(self, role, part, attempt, now):
        self.until[role] = now + STEAL_S
        if attempt in self.draining_attempts:
            self.draining_attempts.discard(attempt)
            retry = part not in self.drain_retry_used and self.by_part[part] < NO_START_LIMIT
            self.drain_retry_used.add(part)
            return "lease did not start while the worker was draining", False, retry
        self.by_role[role] += 1
        self.by_part[part] += 1
        failed = self.by_role[role] >= NO_START_LIMIT
        reason = "worker repeatedly did not start its leases" if failed else "lease did not start"
        return reason, failed, self.by_part[part] < NO_START_LIMIT


def pool_replica(root, start, controller, idle, candidates, sizes, replicated, asked, *, generation=None, heavy_room,
                 verify_producer=None):
    """Offer one copy of a measured straggler to a different idle worker."""
    if not idle:
        return None
    speed = pool_speeds(root)
    now = controller.clock()
    role = idle[0]
    for primary, payload, issued in candidates:
        rate = speed.get(primary["worker"])
        if (primary["job"] in replicated or primary.get("replica") or not rate
                or now - issued <= max(STEAL_S, 2 * sizes[id(payload)] / rate)):
            continue
        request = primary["request"]
        heavy = sf.heavy_request(request)
        if heavy and not heavy_room.get(role, 0):
            continue
        if gate(controller.root, role, request, request["release"], asked, (role, primary["job"]), now) is not True:
            continue
        try:
            if verify_producer is not None:
                verify_producer(payload)
            lease = _issue(root, start, controller, request, role, replica=True, generation=generation)
        except BlockingIOError:
            if heavy:
                heavy_room[role] = 0
            continue
        except (OSError, ValueError):
            continue
        if lease:
            replicated.add(primary["job"])
            return lease, primary["attempt"]
    return None


def retire_copies(controller, running, winner):
    for attempt, (_role, lease, *_) in list(running.items()):
        if attempt != winner["attempt"] and lease["job"] == winner["job"]:
            try:
                controller.retire(lease, reason={"reason": "another worker returned the verified result"})
            except (OSError, ValueError):
                pass   # The authoritative acceptance also excludes this lease from the HTTPS inbox.
            del running[attempt]


def proven(share, role, request, release):
    """The worker's proof that it holds this request's exact, verified input snapshot on this release."""
    try:
        proof = sf.get(sf.beneath(sf.lane(share, role, "outbox"), f"ready-{request['inputs']}.json"))
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return (isinstance(proof, dict) and proof.get("inputs") == request["inputs"] and proof.get("release") == release
            and proof.get("worker") == role)


def gate(share, role, request, release, asked, key, now):
    """True when the lane proved this request's exact inputs; else asks once and says whether to keep waiting
    ("wait") or give up on this lane ("expired")."""
    if proven(share, role, request, release):
        sf.beneath(sf.lane(share, role, "inbox"), f"{request['inputs']}.prepare").unlink(missing_ok=True)
        return True
    ask = sf.beneath(sf.lane(share, role, "inbox"), f"{request['inputs']}.prepare")
    if not ask.is_file():
        sf.save(ask, {"schema": sf.SCHEMA, "inputs": request["inputs"]})
    return "wait" if now - asked.setdefault(key, now) < PREPARE_S else "expired"


def _ship(root, share, manifest, adapter, payload, records=None, *, generation=None, data_view=None):
    # Inspect identities before staging, then again via the signed worker input snapshot.
    from tools.worker_farm import trigger

    if data_view is not None and (
        payload["kind"] not in ("replay", "replay_table_part", "replay_parity", "outcomes") or not generation
    ):
        raise trigger.LocalOnly("Pinned producer work requires a verified input generation")
    for source in payload["inputs"]:
        name = source["path"]
        relative = sf.relative(name)
        lower = name.casefold()
        if lower.startswith(MARKET_PATHS) and not name.startswith(MARKET_PATHS):
            raise ValueError("Training input has a noncanonical market path")
        if name.startswith(MARKET_PATHS[1:]) and not trigger.generation_path(name, "learning"):
            raise trigger.LocalOnly("a file outside the shared stores")
        if name.startswith("data/") and not generation:
            # A per-lease proof can verify bytes. It cannot certify raw series that the mirror would filter.
            if not trigger.generation_path(name, "inputs") or relative.suffix.casefold() in (".csv", ".jsonl"):
                raise trigger.LocalOnly("a market input outside the safe input policy")
        pinned = data_view is not None and name.startswith("data/")
        if pinned and not trigger.generation_path(name, "inputs"):
            raise trigger.LocalOnly("A pinned producer file is outside the safe input policy")
        path = sf.beneath(data_view.path, name.removeprefix("data/")) if pinned else sf.beneath(root, name)
        status = path.stat()
        if (status.st_size, status.st_mtime_ns) != (source["bytes"], source["mtime_ns"]):
            raise ValueError("Training input changed during planning")
    mirror = trigger.job_mirror_records(share, generation, payload["inputs"]) if generation else None
    if data_view is not None and any(
        mirror.get(source["path"], {}).get("sha256") != sf.version(source["sha256"])
        for source in payload["inputs"] if source["path"].startswith("data/")
    ):
        raise ValueError("The safe generation does not match the pinned producer fingerprint")
    inputs = sf.snapshot(share, root, [source["path"] for source in payload["inputs"]], records,
                         mirror_records=mirror, **({"data_view": data_view.path} if data_view is not None else {}))
    return sf.spec(manifest["release_id"], payload["kind"], payload, inputs, adapter.expected_paths(payload))


def dispatch(root, share, manifest, hosts, adapter, payloads, *, clock=time.time, sleep=time.sleep,
             deadline=None, accepted=None, hold=None, finish_by=None, local=None, local_slots=1, local_room=None,
             reading=None, data_view=None, cancelled=None):
    """Use each desktop's free slots. With local, Worker_local workers claim from this same queue. with hold (the
    Worker_local works beside the desktops) busy or full lanes are asked again every WAIT_S until hold says the Worker_local is done,
    so a desktop takes work whenever it frees up, not only at the start. after `deadline` no new lease starts, but
    a running one may finish until `finish_by`; a desk lease that fails is offered once to the other desk, then the
    Worker_local computes it. with local_room(handed) a local part is handed out only while it says one more
    starts now (up to local_slots), so the local side ramps with the memory and never holds parts a desk could take.
    reading, the validated(root) the caller planned under; every lease is issued under it (_bound)."""
    payloads = list(_partition_jobs(payloads))
    while True:
        try:
            with sf.locked(sf.beneath(root, LANE_LOCK), attempts=1), contextlib.ExitStack() as stack:
                pool = stack.enter_context(concurrent.futures.ThreadPoolExecutor(local_slots)) if local else None
                return _dispatch(root, share, manifest, hosts, adapter, payloads, clock=clock, sleep=sleep,
                                 deadline=deadline, accepted=accepted, hold=hold, finish_by=finish_by,
                                 submit=(lambda p: pool.submit(local, p)) if pool else None, local_slots=local_slots,
                                 local_room=local_room, reading=reading, data_view=data_view, cancelled=cancelled)
        except BlockingIOError:   # Another stage owns the lanes; the caller's local path computes everything
            if hold is None or hold():
                return {"remote_jobs": 0, "remote_units": 0, "deferred": len(payloads),
                        "detail": "lanes busy with another stage"}
            sleep(WAIT_S)


def _dispatch(root, share, manifest, hosts, adapter, payloads, *, clock, sleep, deadline, accepted, hold=None,
              finish_by=None, submit=None, local_slots=1, local_room=None, reading=None, data_view=None, cancelled=None):
    instance = uuid.uuid4().hex   # This dispatch's own id, in its receipt and in each lease it issues
    controller = sf.Controller(share, clock, dispatch=instance)
    sizes = {id(payload): work_size(payload) for payload in payloads}
    start = reading or validated(root)
    pool = start[0] and start[0]["schema"] == POOL_SCHEMA
    heavy_parts = _heavy_parts(adapter, payloads) if pool else set()
    outcome_batch = all(payload["kind"] == "outcomes" for payload in payloads)
    ranked = (submit is not None or (outcome_batch and hold is None)
              or all(p["kind"] in ("replay", "replay_table_part") for p in payloads))
    # desk_outcomes hands the desktops the far end of the list outcomes.py walks from the start; a size sort would put
    # both on the same largest coins
    far_end = hold is not None and all(p["kind"] in ("outcomes", "fit_history") for p in payloads)
    by_size = ranked or (pool and not far_end)
    waiting = sorted(payloads, key=lambda p: -sizes[id(p)]) if by_size else list(payloads)
    running = {}   # Attempt -> (role, lease, payload); a desktop holds up to room leases at once
    recheck_until = 0
    shipped, asked, records = {}, {}, {}   # one input snapshot per payload; one hash per shared source
    progress = {"remote_jobs": 0, "remote_units": 0, "deferred": 0}
    end = None if deadline is None else max(deadline, finish_by or deadline)   # Running leases may finish by then
    failed_on = {}   # id(payload) -> the desk whose lease failed; offered once to another desk, then the Worker_local
    # An unproven input request reserves a worker slot until it is retried or expires.
    reserved = {}
    options = {"data_view": data_view} if data_view is not None else {}
    generation = _dispatch_generation(root, share, manifest, payloads, **options)
    seal_required = pool and _seal_required(root, manifest, generation)
    seal_until = clock() + SEAL_WAIT_S
    stage = waiting[0]["kind"] if waiting else "dispatch"
    pinned_replay = stage == "replay" and data_view is not None
    verify_producer = getattr(data_view, "verify_payload", None) if outcome_batch or pinned_replay else None
    kinds = sorted({p["kind"] for p in payloads})   # A live lease shows only on a stage of its kind
    issuing = _planned(start, share, hosts)
    own, peers = roles(root, start)   # The coordinator's own role and its remote workers
    activity = StageActivity(root, stage, clock, {r: h for r, h in hosts.items() if r in peers}, sizes, own)
    local_jobs, local_only, lane_failures = {}, [], {}
    lanes, beats, unproven = [], {}, {}
    number, made, shown = {id(p): i for i, p in enumerate(payloads)}, clock(), None
    parts = PartProgress(payloads, clock)
    checks = second_check.Checks(root, share, data_view, activity.say) if (
        pool and stage in second_check.HOMES and _round(root)) else None
    forecast_reports, forecast_accepted, forecast_lock = [], [], threading.RLock()
    dispatch_finished = False
    try:
        this_round = _round(root)
    except (OSError, ValueError):
        this_round = None

    def write(finished=False):   # This stage's receipt for the Training page, as run_parts writes its own
        nonlocal shown
        with forecast_lock:
            reports = forecast_reports[:]
            forecast_reports.clear()
        for payload, entry, reason, issued_s in reports:
            worker = entry["worker"]
            part = number[id(payload)]
            parts.finish(part, "failed" if reason else "accepted", worker)
            if reason:
                parts.failed(part, worker, reason)
                lane_failures[worker] = reason
            else:
                progress["remote_jobs"] += 1
                forecast_accepted.append({"part": part + 1, "worker": worker, "host": hosts.get(worker),
                                          "job": entry["job"], "attempt": entry["attempt"], "round": this_round,
                                          "accepted_s": clock(), "reused": False})
            activity.end(worker, payload, entry.get("compute_s"), failed=bool(reason))
            log_attempt(root, kind=stage, stage=stage, work=entry["job"], attempt=entry["attempt"], machine=worker,
                        host=hosts.get(worker), release=manifest["release_id"], issued_s=issued_s, ended_s=clock(),
                        outcome="refused" if reason else "accepted", accepted=not reason, units=0,
                        verification=FORECAST_VERIFICATION,
                        reason=reason or "forecast batches used after the POOL_LEAD bit check")
        if reports and finished:
            activity.tick(beats=beats, manifest=manifest, finished=True, last_failure=lane_failures)
        leased = {} if finished else running
        preparing = {number[id(p)]: role for role, mine in reserved.items() for p in mine}
        queued = {number[id(p)] for p in (*waiting, *local_only)}
        state = (sorted(leased), sorted(queued), sorted(preparing.items()), len(local_jobs), parts.revision, finished)
        if state == shown or not _STAGE.fullmatch(stage):
            return
        shown, now, total = state, clock(), len(payloads)
        task = f"{len(local_jobs)} parts of {total}" if local_jobs else None
        try:
            rows = _host_rows(share, manifest, activity.peers, now,
                              {k: (r, lease, number[id(p)], p, None) for k, (r, lease, p) in leased.items()}, total,
                              {r: row["accepted"] for r, row in activity.rows.items()}, waiting=waiting,
                              local_task=task, local=own)
            sf.save(sf.beneath(root, f"{STAGES}/{stage}.json"),
                    {"schema": 1, "stage": stage, "round": this_round, "made": int(made), "updated": int(now),
                     "elapsed_s": round(now - made, 1), "deadline": deadline, "release": manifest["release_id"],
                     "kinds": kinds, "dispatch": instance, "hosts": rows, "local_task": task,
                     "queue": {"total": total, "waiting": len(waiting),
                     "leased": len(leased), "local": len(local_jobs), "done": progress["remote_jobs"]},
                     "consumed": {"remote": progress["remote_jobs"], "local": activity.rows[own]["accepted"]},
                     "completed": progress["remote_jobs"] + activity.rows[own]["accepted"],
                     "failed": sum(p["state"] == "failed" for p in parts.results.values()),
                     "parts": parts.snapshot(queued, preparing, [(number[id(p)], r, attempt)
                                             for attempt, (r, _lease, p) in leased.items()] +
                                             [(number[id(p)], own, None) for p, _since in local_jobs.values()], finished),
                     "accepted": forecast_accepted,
                     "finished": finished})
        except (OSError, ValueError, TypeError, KeyError):
            pass   # a page receipt only: never a reason to stop the work

    def publish(path, payload, reused, *, verified=False):
        if cancelled is not None and cancelled():
            raise ValueError("Replay paused before publication")
        if data_view is not None:
            data_view.check(payload)
        if verify_producer is not None and not verified:
            verify_producer(payload)
        entry = sf.read(path / sf.RECEIPT)
        if payload["kind"] == "timesfm_forecast":
            issued_s = issued.get(entry["attempt"])

            def report(reason):
                try:
                    with forecast_lock:
                        if dispatch_finished:
                            current = sf.get(sf.beneath(root, f"{STAGES}/{stage}.json")) or {}
                            if not isinstance(current, dict) or current.get("dispatch") != instance:
                                return
                        forecast_reports.append((payload, entry, reason, issued_s))
                        if dispatch_finished:
                            write(finished=True)
                except Exception:  # noqa: BLE001
                    pass   # a late display receipt is not a forecast dependency

            adapter.publish(root, payload, path / "files", entry["detail"], report=report)
            return entry, 0
        published = adapter.publish(root, payload, path / "files", entry["detail"],
                                    **({"data": data_view.path} if pinned_replay else {}))
        if accepted is not None:
            accepted.append({"worker": entry["worker"], "job": entry["job"], "attempt": entry["attempt"],
                             "hostname": hosts.get(entry["worker"]), "accepted_s": clock(),
                             "paths": [p.relative_to(root).as_posix() for p in published], "reused": reused})
        progress["remote_units"] += len(published)
        return entry, len(published)

    issued = {}   # Attempt -> when its lease was issued
    missed_starts = _MissedStarts()
    replicas, replica_asks = set(), {}
    transient = {}   # Attempt -> first transient Windows sharing error while collecting; retried up to TTL

    def ended(role, lease, payload, outcome, reason, units=0, entry=None):
        now = clock()
        log_attempt(root, kind=payload.get("kind"), work=lease["job"], attempt=lease["attempt"], machine=role,
                    host=hosts.get(role), release=manifest.get("release_id"), issued_s=issued.pop(lease["attempt"], None),
                    ended_s=now, outcome=outcome, reason=reason, accepted=outcome == "accepted", units=units,
                    estimated_work=sizes[id(payload)], **_measured(share, role, lease),
                    **(_worker_timing(lease, entry, now) if pool and units else {}))

    cached = getattr(adapter, "cached", None)   # A part the Worker_local already made goes to no desktop
    scope_check = getattr(adapter, "check_scope", None)
    validate = getattr(adapter, "validate_result", None)
    available_slots = getattr(adapter, "available_slots", None)

    def validate_collection(payload, path, detail):
        if cancelled is not None and cancelled():
            raise ValueError("Replay paused before collection")
        if data_view is not None:
            data_view.check(payload)
        if scope_check is not None:
            scope_check(root, payload)
        if validate is not None:
            validate(payload, path, detail)
        if verify_producer is not None:
            verify_producer(payload)

    def give_back(role, mine):   # To the front of the queue, for any desk; a later ask starts afresh
        waiting[:0] = mine
        for payload in mine:
            asked.pop((role, id(payload)), None)

    def defer(payload):
        if submit is None:
            progress["deferred"] += 1
        else:
            local_only.append(payload)

    fallback = "no eligible lane"
    write()
    while ((running or waiting or any(reserved.values()) or local_jobs or local_only)
           and (submit is not None and (finish_by is None or clock() < end)   # A budgeted stage ends on time
                or deadline is None or clock() < deadline or (running and clock() < end))):
        if cancelled is not None and cancelled():
            fallback = "local replay paused"
            break
        if scope_check is not None:
            try:
                scope_check(root, payloads[0])
            except (OSError, ValueError):
                fallback = "ranked outcome scope changed"
                break
        if hold is not None and hold():   # The caller finished the rest; open leases are retired below
            fallback = "local replay finished"
            break
        assigned = pending = False
        if by_size:
            waiting.sort(key=lambda p: -sizes[id(p)])
        busy = [role for role, _lease, _payload in running.values()]
        beats = {role: _read_beat(share, role) for role in activity.peers}
        reading = validated(root)   # One profile reading per pass, for its pause and its Prefect routes
        modes = pool_modes(root, reading[0]) if pool else {}
        if not _bound(start, reading):   # No session asked for under `start` may start now
            issuing = False   # Once it stops, it stops for this whole dispatch
            withdraw_sessions(root, start)
        ready = eligible(share, manifest, hosts, clock()) if issuing else ()
        lanes = [role for role in ready if role in activity.peers or
                 (role == own and submit is None and generation is None)]   # schema 1: the isolated Worker_local lane
        stage_room = {role: available_slots(beats.get(role, {})) for role in lanes} if available_slots else {}
        lanes = [role for role in lanes if stage_room.get(role, 1)]
        if pool and lanes:
            lanes = pool_lanes(root, share, manifest, clock(), reading, bool(waiting or local_only), lanes)
        mirrors = {role for role in lanes if role in peers and generation_ready(share, role, manifest, generation)}
        unproven = dict.fromkeys(set(lanes) - mirrors, "is still checking the round's sealed input files" if generation else
                                 "the round has no sealed list of input files") if seal_required else {}
        wake = (prefect_wake(root, manifest["release_id"], activity.peers, lanes, bool(waiting or local_only), clock(),
                             reading) if issuing else {})
        if seal_required:
            pending = bool(generation and waiting and clock() < seal_until and any(role not in mirrors for role in lanes))
            lanes = [role for role in lanes if role in mirrors]
        now = clock()
        lanes = [role for role in lanes if now >= missed_starts.until.get(role, 0)]
        activity.tick(busy + ([own] if local_jobs else []), reserved, beats=beats, manifest=manifest,
                      waiting=bool(waiting or local_only), last_failure={**lane_failures, **unproven})
        room_by_role = {role: _slots(beats[role], busy.count(role)) if role in peers else int(role not in busy)
                        for role in lanes}
        free = [role for role, room in room_by_role.items() for _ in range(min(room, stage_room.get(role, room)))]
        heavy_room = _heavy_room(share, room_by_role, now) if heavy_parts else {}
        retry, reserved = reserved, {}   # Each ask is looked at once per pass; a "wait" goes back to reserved
        no_match = set()
        for role in free:
            if deadline is not None and clock() >= deadline:
                break
            if role in no_match:
                continue
            stamp = generation if role in mirrors else None
            heavy_slots = heavy_room.get(role, 0)
            mine = retry.get(role, [])
            ask = next((i for i, payload in enumerate(mine) if id(payload) not in heavy_parts or heavy_slots), None)
            if ask is not None:   # This desk's own asks first, within its remaining capacity.
                payload = mine.pop(ask)
            else:
                def fits(payload):
                    return failed_on.get(id(payload)) != role and (id(payload) not in heavy_parts or heavy_slots)

                if role == own:   # Schema 1's isolated lane on the coordinator; schema 2 has none
                    index = next((i for i, payload in enumerate(waiting) if fits(payload) and payload["kind"] == "outcomes"
                                  and small_outcome(payload, adapter.expected_paths(payload),
                                                    [item["bytes"] for item in payload["inputs"]])), None)
                else:
                    index = next((i for i, payload in enumerate(waiting) if fits(payload)), None)
                    if index is not None and outcome_batch and submit is None:
                        index = next((i for i, payload in enumerate(waiting) if fits(payload)
                                      and (request := shipped.get((id(payload), stamp)))
                                      and proven(share, role, request, manifest["release_id"])), index)
                if index is None:
                    no_match.add(role)
                    continue
                payload = waiting.pop(index)
            assigned = True
            heavy = id(payload) in heavy_parts
            try:
                if data_view is not None:
                    data_view.check(payload)
                if scope_check is not None:
                    scope_check(root, payload)
                if cached is not None and cached(root, payload):
                    parts.finish(number[id(payload)], "deferred" if payload["kind"] == "timesfm_forecast" else "cached")
                    continue
                activity.inputs(role, stamp)
                key = (id(payload), stamp)
                if key not in shipped:
                    if stamp or options:
                        shipped[key] = _ship(root, share, manifest, adapter, payload, records, generation=stamp, **options)
                    else:
                        shipped[key] = _ship(root, share, manifest, adapter, payload)
                request = shipped[key]
                ready = controller.accepted(request)
                if ready is not None:
                    entry, units = publish(ready, payload, reused=True)
                    if checks:
                        checks.add(entry, request)
                    forecast = payload["kind"] == "timesfm_forecast"
                    parts.finish(number[id(payload)], "received" if forecast else "reused", entry["worker"],
                                 None if forecast else units)
                    if not forecast:
                        activity.end(entry["worker"], payload)
                        log_attempt(root, kind=payload.get("kind"), work=entry["job"], attempt=entry["attempt"],
                                    machine=entry["worker"], host=hosts.get(entry["worker"]), release=manifest.get("release_id"),
                                    issued_s=None, ended_s=clock(), outcome="reused", accepted=True, units=units,
                                    reason="accepted before; counted once")
                    continue
                proof = gate(share, role, request, manifest["release_id"], asked, (role, id(payload)), clock())
                if proof == "wait":
                    reserved.setdefault(role, []).append(payload)
                    if heavy:
                        heavy_room[role] -= 1
                    pending = True
                    continue
                if proof is True:   # A desk fetches its asks one at a time; while it proves one, the rest wait
                    for key in [k for k in asked if k[0] == role]:   # PREPARE_S from now (6 x 20 s passed 120 s)
                        asked[key] = clock()
                if proof == "expired":
                    parts.failed(number[id(payload)], role, "Inputs not proven")
                    defer(payload)   # the lane never proved it holds the inputs: the Worker_local computes it
                    activity.end(role, payload, failed=True)
                    lane_failures[role] = "failed jobs"
                    log_attempt(root, kind=payload.get("kind"), work=sf.digest(request), attempt=None, machine=role,
                                host=hosts.get(role), release=manifest.get("release_id"), issued_s=None, ended_s=clock(),
                                outcome="inputs not proven", accepted=False, units=0,
                                reason="the desktop did not prove it holds the exact inputs in time")
                    continue
                try:
                    if verify_producer is not None:
                        verify_producer(payload)
                    if cancelled is not None and cancelled():
                        raise ValueError("Replay paused before leasing")
                    lease = _issue(root, start, controller, request, role, generation=stamp)
                except BlockingIOError:
                    waiting.append(payload)
                    if heavy:
                        heavy_room[role] = 0
                    pending = True
                    continue
                if lease is False:   # The proof took a while and the profile changed meanwhile
                    issuing = False
                    waiting.insert(0, payload)
                    break
                if lease is not None:
                    running[lease["attempt"]] = (role, lease, payload)
                    issued[lease["attempt"]] = clock()
                    if heavy:
                        heavy_room[role] -= 1
                elif submit is not None:
                    waiting.append(payload)   # a result was accepted between the check and issue
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                print(f"Worker stage {stage}: part {number[id(payload)] + 1} could not be staged for {role} "
                      f"({type(error).__name__}: {sf.short_message(error)})", flush=True)
                parts.failed(number[id(payload)], role, "Input preparation failed")
                defer(payload)
                activity.end(role, payload, failed=True)
                lane_failures[role] = _staging_cause(error, stamp)
        for role, mine in retry.items():   # Asks of a desk with no free slot now (full or dropped out) go to
            if mine:                       # the front of the queue, for a desk that has one
                give_back(role, mine)
        if (pool and issuing and (data_view is None or outcome_batch) and not (waiting or reserved or local_only)
                and (deadline is None or clock() < deadline)):
            active = {role for role, *_rest in running.values()}
            idle = [role for role in lanes if room_by_role[role] and role not in active]
            candidates = [(lease, payload, issued[key]) for key, (_role, lease, payload) in running.items()]
            if copied := pool_replica(root, start, controller, idle, candidates, sizes, replicas, replica_asks,
                                      generation=generation, heavy_room=heavy_room,
                                      **({"verify_producer": verify_producer} if verify_producer is not None else {})):
                lease, primary = copied
                running[lease["attempt"]] = (lease["worker"], lease, running[primary][2])
                issued[lease["attempt"]] = clock()
        for key, (role, lease, payload) in list(running.items()):
            if key not in running:
                continue
            missed_starts.observe(lease, beats.get(role, {}), issued[key], clock())
            retirement = {"reason": "result collected"}
            try:
                if pool and role not in modes:
                    raise TimeoutError("Worker approval was withdrawn")
                verified = False

                def verify(path, detail):
                    nonlocal verified
                    validate_collection(payload, path, detail)
                    verified = True

                ready = controller.collect(lease, verify if scope_check or validate or data_view else None)
                if retry := getattr(controller, "collect_retry", None):
                    retries = progress.setdefault("collection_retries", [])
                    if len(retries) < SHOWN:
                        retries.append({"worker": role, "attempt": lease["attempt"], **retry})
                if ready is None:
                    if pool and pool_stalled(share, role, lease, issued[key], clock()):
                        raise TimeoutError("Pool worker stopped reporting")
                    continue
                _entry, units = publish(ready, payload, reused=False, verified=verified)
                if checks:
                    checks.add(_entry, lease["request"])
                forecast = payload["kind"] == "timesfm_forecast"
                parts.finish(number[id(payload)], "received" if forecast else "accepted", role,
                             None if forecast else units)
                lane_failures.pop(role, None)
                missed_starts.by_role.pop(role, None)
                if forecast:
                    issued.pop(lease["attempt"], None)
                else:
                    progress["remote_jobs"] += 1
                    activity.end(role, payload, _entry.get("compute_s"))
                    ended(role, lease, payload, "accepted", "result collected", units, entry=_entry)
                if pool:
                    retire_copies(controller, running, lease)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                # Built-in open says errno 13, winerror None. not `number`, write's part numbers
                code = getattr(error, "winerror", None)
                if ((code in (5, 32, 33) or (code is None and isinstance(error, PermissionError)))
                        and clock() - transient.setdefault(key, clock()) < sf.TTL):
                    continue   # Windows held a file for a moment (a scan under load); collect again next poll
                copy_running = pool and any(other["job"] == lease["job"] for attempt, (_r, other, _p)
                                            in running.items() if attempt != key)
                unstarted = isinstance(error, TimeoutError) and not sf.lease_started(share, lease)
                if unstarted:
                    reason, start_failed, retry_part = missed_starts.missed(role, id(payload), key, clock())
                else:
                    if isinstance(error, TimeoutError):
                        missed_starts.by_role.pop(role, None)
                    start_failed, retry_part = False, True
                if unstarted and not start_failed:
                    retirement = {"reason": reason}
                    ended(role, lease, payload, "not started", reason)
                    if not copy_running:
                        if retry_part:
                            waiting.insert(0, payload)
                        else:
                            defer(payload)
                else:
                    again = (retry_part and role in peers and id(payload) not in failed_on
                             and (deadline is None or clock() < deadline))
                    if copy_running:
                        failed_on.setdefault(id(payload), role)
                    elif again:   # One more offer, to another desk, then the coordinator computes it
                        failed_on[id(payload)] = role
                        waiting.insert(0, payload)
                    else:
                        defer(payload)
                    failure = error.failure if isinstance(error, sf.WorkerFailed) else None
                    retirement = {"reason": "collection failed", **(failure or sf.failure_info(error))}
                    if start_failed:
                        retirement["message"] = reason
                    part_failure = (reason if start_failed else "Lease timed out" if isinstance(error, TimeoutError)
                                    else "Result failed verification or collection")
                    parts.failed(number[id(payload)], role, part_failure)
                    progress.setdefault("failures", []).append({
                        "worker": role, "job": lease["job"], "attempt": lease["attempt"],
                        **{k: retirement[k] for k in ("exception", "winerror")},
                    })
                    said = retirement.get("message")   # The desktop's reason, e.g. a drain under the RAM floor
                    ended(role, lease, payload, "timeout" if isinstance(error, TimeoutError) and not start_failed else "failed",
                          f"{retirement.get('exception') or type(error).__name__}" + (f": {said}" if said else ""))
                    activity.end(role, payload, failed=True)
                    lane_failures[role] = reason if start_failed else "failed jobs"
            try:
                controller.retire(lease, reason=retirement)
            except (OSError, ValueError):
                pass
            del running[key]
            if outcome_batch and role in peers:
                recheck_until = clock() + READY_AGE
            assigned = True
        for future, (payload, since) in list(local_jobs.items()):
            if not future.done():
                continue
            del local_jobs[future]
            try:
                future.result()
                parts.finish(number[id(payload)], "computed", own)
                seconds = clock() - since
                activity.end(own, payload, seconds)
                _log_local_replay(root, payload, manifest["release_id"], since, clock(), sizes[id(payload)], seconds,
                                  machine=own)
            except Exception as error:   # the native replay/join will retry any missing units
                parts.finish(number[id(payload)], "retry", own)
                activity.end(own, payload, failed=True)
                progress["deferred"] += 1
                _log_local_replay(root, payload, manifest["release_id"], since, clock(), sizes[id(payload)],
                                  None, type(error).__name__, machine=own)
                print(f"Worker stage {stage}: local part failed ({type(error).__name__}); the joining pass will retry it.",
                      flush=True)
        if submit is not None:
            if waiting:
                waiting.sort(key=lambda p: -sizes[id(p)])
            local_only.sort(key=lambda p: -sizes[id(p)])
            while ((waiting or local_only) and len(local_jobs) < local_slots
                   and (local_room is None or local_room(len(local_jobs)))):
                queue = local_only if not waiting or (local_only and sizes[id(local_only[0])] >= sizes[id(waiting[0])]) else waiting
                payload = queue.pop(0)
                if cached is None or not cached(root, payload):
                    local_jobs[submit(payload)] = (payload, clock())
                else:
                    parts.finish(number[id(payload)], "cached")
        if checks:
            checks.step(lambda: local_room is None or local_room(len(local_jobs)))
        write()
        if running or pending or local_jobs or (waiting and clock() < recheck_until):
            sleep(1 if deadline is None or submit is not None else max(0, min(1, end - clock())))
        elif not assigned:
            # The local side has no room to start (its gate said no) while a Prefect session was asked for
            # a cold worker: it gets COLD_S to beat and take the parts before they go to the native, gated join
            starting = submit is not None and _cold(wake, beats, hosts, manifest["release_id"], clock())
            if hold is None and not starting:
                break
            sleep(WAIT_S)   # No lane free now; beside the Worker_local a desktop may free up later
    for role, lease, payload in running.values():
        reason = "dispatch deadline passed" if deadline is not None and clock() >= deadline else fallback
        try:
            controller.retire(lease, reason={"reason": reason})
        except (OSError, ValueError):
            pass
        ended(role, lease, payload, "deadline" if reason == "dispatch deadline passed" else "returned", reason)
    waiting += [payload for mine in reserved.values() for payload in mine]
    if checks:   # beside outcomes.py (hold) the round has moved on: then only what a PC needs to be trusted
        checks.finish(hold is None, sleep, cancelled)
    with forecast_lock:
        write(finished=True)   # no lease is active; a received TimesFM result may get its verdict later
        beats = beats or {role: _read_beat(share, role) for role in activity.peers}   # over before one look at the PCs
        activity.tick(beats=beats, manifest=manifest, finished=True, last_failure={**lane_failures, **unproven})
        dispatch_finished = True
    progress["deferred"] += len(waiting) + len(running) + len(local_only)
    if waiting:   # Why the rest was never leased and goes to the local path
        progress["detail"] = ("dispatch deadline passed" if deadline is not None and clock() >= deadline else
                              fallback if fallback in ("local replay finished", "ranked outcome scope changed") or not lanes else
                              "no lane could take the rest")
    return progress


def _staging_cause(error, generation):
    from tools.worker_farm import trigger

    if isinstance(error, trigger.LocalOnly):
        return f"job input stays on the POOL_LEAD ({error})"
    if isinstance(error, OSError) and (getattr(error, "winerror", None) in (39, 112)
                                      or "insufficient free space" in str(error)):
        return "low disk"
    return "stale data (job input outside the sealed generation)" if generation and isinstance(error, ValueError) else "failed jobs"


def _log_local_replay(root, payload, release, since, ended, size, seconds, failure=None, *, machine=LEGACY):
    work = f"{payload.get('sym')} year {payload['periods'][0]['period'][0]}" if payload.get("periods") else None
    log_attempt(root, kind=payload["kind"], machine=machine, host=socket.gethostname(), work=work,
                release=release, attempt=uuid.uuid4().hex, estimated_work=size, compute_s=seconds,
                issued_s=since, ended_s=ended, outcome="failed" if failure else "accepted",
                reason=failure or f"computed on the {NAMES.get(machine, machine)}", accepted=failure is None)


def _peers_for(root, adapter, kinds):
    """(share, manifest, peers) when POOL_LEAD/Worker_peer can run this adapter's exact pinned code, else the honest local reason."""
    if os.environ.get("OKX_B175_LOCAL_ONLY") == "1":
        return "local only by environment"
    check = getattr(adapter, "compatible_release", None)   # an adapter's own pins (versions, sources) on the verified manifest
    # An adapter that checks its own runtime gets content-only verification of the signed package here, on the
    # coordinator; every worker still verifies its full environment before it runs anything.
    farm = profile(root, check is None)
    if farm is None:
        return "no enabled worker profile"
    share, manifest, hosts = farm
    if any(kind not in REGISTRY for kind in kinds):
        return "the worker registry has no entry for this work"
    module = Path(adapter.__file__).resolve()
    runner_rel = Path(runner.__file__).resolve().relative_to(ROOT).as_posix()
    needed = {rel: {"sha256": None} for rel in (module.relative_to(ROOT).as_posix(), runner_rel)}
    if changed := differing(ROOT, {**needed, **manifest["files"]}, LAUNCH_ONLY):   # every shipped file, not only these two
        return (f"the PCs have an older version than this work ({len(changed)} files differ, first {changed[0]}); "
                "they update between rounds")
    if check is not None and not check(manifest):
        return "the pinned worker release does not match this adapter's pinned versions"
    remote = roles(root)[1]   # Schema 2's named workers; schema 1's POOL_LEAD and Worker_peer
    peers = {role: host for role, host in hosts.items() if role in remote}
    return (share, manifest, peers) if peers else "no remote worker enrolled"


def preflight(root, adapter, kinds):
    """Read only: can a desktop take this adapter's parts now? Ask before preparing large shared inputs, so an old
    enrolled release or no ready desktop costs nothing. {remote, ready: [roles], reason}."""
    try:
        farm = _peers_for(Path(root), adapter, set(kinds))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        farm = f"worker preflight failed ({type(exc).__name__})"
    if isinstance(farm, str):
        return {"remote": False, "ready": [], "reason": farm}
    share, manifest, peers = farm
    ready = sorted(eligible(share, manifest, peers, time.time()))
    return {"remote": bool(ready), "ready": ready, "reason": None if ready else "no compatible desktop heartbeat"}


def lane_state(share, release, role, host, now):
    """(state, the release its heartbeat names, why it cannot take work or None when it is ready)."""
    try:
        status = sf.get(sf.beneath(sf.lane(share, role, "outbox"), "worker.json"))
    except (OSError, ValueError):
        status = None
    if not isinstance(status, dict):
        return "unavailable", None, "no heartbeat from this desktop"
    seen = status.get("release")
    if role in set(eligible(share, {"release_id": release}, {role: host}, now)):
        return "ready", seen, None
    if status.get("mode") == "paused" or status.get("eligible") is not True:
        return "paused", seen, f"paused: {status.get('reason') or 'no reason given'}"
    if seen != release:
        return "unavailable", seen, f"runs release {seen}, this work needs {release}"
    if str(status.get("hostname", "")).casefold() != host.casefold():
        return "unavailable", seen, "heartbeat names another computer"
    at = status.get("at")
    age = f"{int(now - at)} s old" if type(at) in (int, float) else "without a time"
    return "unavailable", seen, f"no fresh heartbeat ({age})"


def _host_rows(share, manifest, peers, now, running, total, done_by, *, waiting=(), late=False, preparing=None,
               local_task=None, fallback=None, enrolled=None, local=LEGACY):
    """One row per PC with its release and, when it computes nothing, why. the coordinator's row is its
    own role (schema 2), the Worker_local's in a legacy profile."""
    release = manifest["release_id"] if manifest else None
    preparing = preparing or {}
    rows, name = [], NAMES.get(local, local)
    for role, host in sorted((peers or enrolled or {}).items()):
        if not peers:   # this stage never reached the lanes: the stage's own reason holds for every desktop
            rows.append({"role": role, "host": host, "state": "unused", "task": None, "completed": 0, "release": None,
                         "idle_reason": fallback or "the stage did not use the desktops"})
            continue
        state, seen, why = lane_state(share, release, role, host, now)
        task = None
        active = [index + 1 for desk, _lease, index, _p, _issued in running.values() if desk == role]
        checking = [index + 1 for index, desk in preparing.items() if desk == role]
        if active:
            task = (f"part {active[0]} of {total}" if len(active) == 1 else f"{len(active)} parts of {total}")
            state, why = "busy", None
        elif checking:
            why = f"checking the exact inputs of part {checking[0]}" if len(checking) == 1 else f"checking {len(checking)} inputs"
        elif why is None:
            why = (f"the stage deadline passed; the {name} finishes the rest" if late and waiting else
                   "no part waiting for a desktop" if not waiting else
                   f"the waiting parts already failed here or must run on the {name}")
        rows.append({"role": role, "host": host, "state": state, "task": task, "completed": done_by.get(role, 0),
                     "release": seen, "idle_reason": why,
                     "basis": "active lease" if task else "heartbeat at this stage's last look"})   # Review
    rows.append({"role": local, "host": socket.gethostname(), "state": "busy" if local_task else "idle",
                 "task": local_task, "completed": done_by.get(local, 0), "release": release,
                 "idle_reason": None if local_task else
                 f"no part left for the {name}" if not waiting else "the waiting parts are reserved for desktops"})
    return rows


def _round(root):
    """The Training round a stage belongs to (state/auto_train.json); otherwise use the running scheduler job
    (state/jobs.json), so a part made between rounds names its job too; None when neither runs."""
    status = _training_status(root)
    if status.get("state") == "running":
        return {"started_s": status.get("started_s"), "dispatch_id": status.get("dispatch_id")}
    now = time.time()
    jobs = _scheduler_status(root, "jobs")
    for job_id, job in (jobs.items() if isinstance(jobs, dict) else ()):
        if (isinstance(job, dict) and job.get("state") == "running"
                and ((job.get("lease") or {}).get("expires_s") or 0) > now):
            return {"started_s": (job.get("starts") or [None])[-1], "dispatch_id": job_id}
    return None


def _enrolled(root):
    """The desktops the profile names, read without verifying the release (cheap: every page poll). only
    an enabled profile membership accepts on this PC."""
    try:
        farm = membership(root)
    except ValueError:
        farm = None
    return dict(farm["peers"]) if farm and farm["enabled"] else {}


def prune_after_round(root, now=None):
    """After a round, free the spool of what only finished rounds used (current and previous round kept), under
    the lane lock so no stage snapshots meanwhile. The receipt (bytes freed) goes to logs/training/worker_farm."""
    root, now = Path(root), time.time() if now is None else now
    try:   # Only the validated profile's own share is pruned
        farm = membership(root)
    except ValueError:
        return None
    if not farm or not farm["enabled"] or not farm["share"].is_dir():
        return None
    try:
        from tools.desk_db import read_round_results

        starts = sorted({row["started_s"] for row in read_round_results(root)
                         if isinstance(row.get("started_s"), (int, float))})
    except OSError:
        return None
    if len(starts) < 2:
        return None
    try:
        with sf.locked(sf.beneath(root, LANE_LOCK), attempts=1):
            got = sf.prune(farm["share"], starts[-2], now)
    except BlockingIOError:
        return None
    sf.save(sf.beneath(root, f"{STAGES}/spool_prune.json"), {**got, "made": int(now)})
    return got


def run_parts(root, adapter, payloads, *, stage, deadline, local, clock=time.time, sleep=time.sleep, data_view=None):
    """One stage's parts over ready POOL_LEAD/Worker_peer lanes and the Worker_local at once. Each part is consumed once: a peer's
    accepted result (fresh or reused) or local(payload), which publishes the same cache unit and returns its paths.
    A part a peer failed goes to one other peer at most, then stays on the Worker_local. A missed start requeues it. After `deadline`
    (epoch s) no lease is issued and what is left runs locally, so the stage always completes."""
    root = Path(root)
    if not _STAGE.fullmatch(stage):
        raise ValueError("Invalid B193 stage name")
    waiting, total, began = list(enumerate(payloads)), len(payloads), clock()
    parts = PartProgress(payloads, clock)
    outputs = [name.casefold() for payload in payloads for name in adapter.expected_paths(payload)]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Two B193 parts claim the same result")
    try:
        bound = _round(root)
    except (OSError, ValueError):
        bound = None
    receipt = {"schema": 1, "stage": stage, "round": bound, "made": int(began), "updated": int(began), "elapsed_s": 0,
               "deadline": deadline, "release": None, "kinds": sorted({p["kind"] for p in payloads}), "hosts": [],
               "dispatch": uuid.uuid4().hex,   # This stage's own id, also in each lease it issues
               "local_task": None,
               "queue": {"total": total, "waiting": total, "leased": 0, "local": 0, "done": 0},
               "consumed": {"remote": 0, "reused": 0, "local": 0, "cached": 0}, "completed": 0, "failed": 0,
               "accepted": [], "fallback": None, "finished": False}
    running, local_job, errors, done_by, tried, local_only = {}, None, [], {}, {}, set()
    start = validated(root)   # The one profile reading every lease of this stage is issued under
    pool = start[0] and start[0]["schema"] == POOL_SCHEMA
    heavy_parts = _heavy_parts(adapter, payloads) if pool else set()
    own = roles(root, start)[0]   # The coordinator's own role labels its parts (the Worker_local's in a legacy profile)
    asked = {}   # When each lane was first asked to prove a part's inputs
    preparing = {}  # index -> role; an input proof holds one slot
    replicas, replica_asks = set(), {}
    missed_starts = _MissedStarts()
    missed_attempts = Counter()   # Retain this dispatcher's two-attempt local fallback.
    share = manifest = controller = None
    peers = {}
    note = lambda reason: receipt.update(fallback=receipt["fallback"] or reason)   # noqa: E731  the first honest reason

    def write():
        now = clock()
        receipt["queue"].update(waiting=len(waiting), leased=len(running), local=int(local_job is not None))
        receipt["completed"] = receipt["queue"]["done"] = sum(receipt["consumed"].values())
        receipt["parts"] = parts.snapshot({i for i, _p in waiting}, preparing,
                                          [(i, role, attempt) for attempt, (role, _lease, i, _p, _s) in running.items()] +
                                          ([(local_job[1], own, None)] if local_job else []), receipt["finished"])
        receipt.update(updated=int(now), elapsed_s=round(now - began, 1),
                       local_task=f"part {local_job[1] + 1} of {total}" if local_job else None)
        try:
            receipt["hosts"] = _host_rows(share, manifest, peers, now, running, total, done_by, waiting=waiting,
                                          late=now >= deadline, preparing=preparing, local_task=receipt["local_task"],
                                          fallback=receipt["fallback"], enrolled=None if peers else _enrolled(root),
                                          local=own)
        except (OSError, ValueError, TypeError, KeyError):
            pass   # the receipt still records the queue and the parts
        try:
            sf.save(sf.beneath(root, f"{STAGES}/{stage}.json"), receipt)
        except OSError:
            pass

    def published(index, paths, payload):
        got = sorted(Path(p).resolve().relative_to(sf.real_root(root)).as_posix() if Path(p).is_absolute()
                     else Path(p).as_posix() for p in paths)
        if got == sorted(adapter.expected_paths(payload)):
            return True
        if not got and cached is not None and cached(root, payload):
            receipt["consumed"]["cached"] += 1
            parts.finish(index, "cached")
            return False
        raise RuntimeError("published result differs from the planned units")

    def part(index, worker, host, job, attempt, reused, sha256, since):
        # Every consumed part, remote or local, names its PC, round or job, attempt, time and seconds used
        now = clock()
        done_by[worker] = done_by.get(worker, 0) + 1
        receipt["accepted"].append({"part": index + 1, "worker": worker, "host": host, "job": job, "attempt": attempt,
                                    "reused": reused, "local": worker == own, "sha256": sha256,
                                    "round": (bound or {}).get("dispatch_id"), "accepted_s": now,
                                    "seconds": round(now - since, 1) if since is not None else None})
        parts.finish(index, "reused" if reused else "accepted", worker, len(sha256) if sha256 is not None else None)

    def logged(index, payload, machine, outcome, reason, *, work=None, attempt=None, since=None, lease=None,
               entry=None):
        now = clock()
        log_attempt(root, kind=payload.get("kind"), stage=stage, part=index + 1, work=work, attempt=attempt,
                    machine=machine, host=peers.get(machine) if machine != own else socket.gethostname(),
                    release=receipt["release"], issued_s=since, ended_s=now, outcome=outcome, reason=reason,
                    accepted=outcome in ("accepted", "reused"), units=len(adapter.expected_paths(payload)),
                    estimated_work=work_size(payload),
                    fallback=machine == own and bool(tried.get(index) or missed_attempts[index]),
                    **(_measured(share, machine, lease) if lease and share is not None else {}),
                    **(_worker_timing(lease, entry, now) if pool and outcome == "accepted" else {}))

    def take(index, payload, ready, reused, since=None, lease=None):
        if data_view is not None:
            data_view.check(payload)
        entry = sf.read(ready / sf.RECEIPT)
        if not published(index, adapter.publish(root, payload, ready / "files", entry["detail"]), payload):
            return
        receipt["consumed"]["reused" if reused else "remote"] += 1
        part(index, entry["worker"], peers.get(entry["worker"]), entry["job"], entry["attempt"], reused,
             sorted(info["sha256"] for info in entry["files"].values()), since)
        activity.end(entry["worker"], payload, None if reused else entry.get("compute_s"))
        logged(index, payload, entry["worker"], "reused" if reused else "accepted",
               "accepted before; counted once" if reused else "result collected",
               work=entry["job"], attempt=entry["attempt"], since=since, lease=lease,
               entry=entry if not reused else None)

    with contextlib.ExitStack() as stack:
        try:
            farm = _peers_for(root, adapter, {p["kind"] for p in payloads})
            if not isinstance(farm, str):
                stack.enter_context(sf.locked(sf.beneath(root, LANE_LOCK), attempts=1))
        except BlockingIOError:
            farm = "peers busy with another Training stage"
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
            farm = f"worker preflight failed ({type(exc).__name__})"
        if isinstance(farm, str):
            note(farm)
        else:
            share, manifest, peers = farm
            receipt["release"] = manifest["release_id"]
            controller = sf.Controller(share, clock, dispatch=receipt["dispatch"])
        issuing = controller is not None and _planned(start, share, peers)
        options = {"data_view": data_view} if data_view is not None else {}
        generation = _dispatch_generation(root, share, manifest, payloads, **options) if manifest else None
        seal_required = pool and _seal_required(root, manifest, generation)
        sizes = {id(p): work_size(p) for p in payloads}
        folds = [p for p in payloads if p["kind"] == "walk_forward_fold"]
        if folds:
            sizes.update(_fold_sizes(root, folds))
        waiting.sort(key=lambda ip: -sizes[id(ip[1])])
        activity = StageActivity(root, stage, clock, peers, sizes, own)
        beats, lane_failures = {}, {}
        records, requests = {}, {}   # one hash per shared source and one request per part
        cached = getattr(adapter, "cached", None)
        if cached is not None:
            fresh = [(i, p) for i, p in waiting if not cached(root, p)]
            for index in {i for i, _ in waiting} - {i for i, _ in fresh}:
                parts.finish(index, "cached")
            receipt["consumed"]["cached"] = len(waiting) - len(fresh)
            waiting = fresh
        executor = stack.enter_context(concurrent.futures.ThreadPoolExecutor(1))
        validate = getattr(adapter, "validate_result", None)

        def verify(payload, path, detail):
            if data_view is not None:
                data_view.check(payload)
            if validate is not None:
                validate(payload, path, detail)

        write()
        while waiting or running or local_job:
            changed, now = False, clock()
            late = now >= deadline
            reading = validated(root)
            modes = pool_modes(root, reading[0]) if pool else {}
            beats = {role: _read_beat(share, role) for role in peers}
            for attempt, (role, lease, index, payload, issued) in list(running.items()):
                if attempt not in running:
                    continue
                back, unstarted = None, False
                missed_starts.observe(lease, beats[role], issued, now)
                try:
                    if pool and role not in modes:
                        raise TimeoutError("Worker approval was withdrawn")
                    ready = controller.collect(lease, (lambda path, detail, p=payload: verify(p, path, detail))
                                               if validate or data_view else None)
                    if ready is None:
                        started = sf.lease_started(share, lease)
                        if late:
                            back = "the stage deadline passed"
                        elif pool and pool_stalled(share, role, lease, issued, now):
                            back = f"{role} stopped reporting"
                        elif now - issued >= STEAL_S and not started:
                            back = f"{role} did not start its part"
                        else:
                            continue
                        unstarted = not started
                    else:
                        take(index, payload, ready, reused=False, since=issued, lease=lease)
                        missed_starts.by_role.pop(role, None)
                        if pool:
                            retire_copies(controller, running, lease)
                except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
                    back = f"{role} part failed ({type(exc).__name__})"
                    unstarted = isinstance(exc, TimeoutError) and not sf.lease_started(share, lease)
                start_failed, retry_part = False, True
                if unstarted:
                    if late and now - issued < STEAL_S:
                        reason, retry_part = "stage ended before the lease started", False
                    else:
                        reason, start_failed, retry_part = missed_starts.missed(role, index, attempt, now)
                    back = f"{role} repeatedly did not start its leases" if start_failed else f"{role} did not start its part"
                try:
                    controller.retire(lease, reason={"reason": reason} if unstarted else None)
                except (OSError, ValueError):
                    pass
                if back:
                    if unstarted and not start_failed:
                        missed_attempts[index] += 1
                    else:
                        parts.failed(index, role, back)
                        tried.setdefault(index, set()).add(role)
                        activity.end(role, payload, failed=True)
                        lane_failures[role] = reason if start_failed else "failed jobs"
                    if not retry_part or missed_attempts[index] + len(tried.get(index, ())) >= 2:
                        local_only.add(index)
                    logged(index, payload, role, "failed" if start_failed else "not started" if unstarted
                           else "deadline" if "deadline" in back
                           else "timeout" if "TimeoutError" in back or "stopped reporting" in back else "failed", back,
                           work=lease["job"], attempt=lease["attempt"], since=issued, lease=lease)
                    note(back)
                    if not pool or not any(other["job"] == lease["job"]
                                           for key, (_r, other, *_rest) in running.items() if key != attempt):
                        waiting.insert(0, (index, payload))
                else:
                    lane_failures.pop(role, None)
                del running[attempt]
                changed = True
            if local_job is not None and local_job[0].done():
                future, index, payload, since = local_job
                local_job, changed = None, True
                try:
                    if published(index, future.result(), payload):
                        receipt["consumed"]["local"] += 1
                        try:
                            digests = sorted(sf.sha(sf.beneath(root, p)) for p in adapter.expected_paths(payload))
                        except OSError:
                            digests = None   # published and counted; only its digest is unknown
                        part(index, own, socket.gethostname(), None, uuid.uuid4().hex, False, digests, since)
                        fallback = tried.get(index) or missed_attempts[index]
                        logged(index, payload, own, "accepted", f"computed on the {NAMES.get(own, own)}"
                               + (" after a desktop attempt" if fallback else ""), since=since)
                        activity.end(own, payload, clock() - since)
                except Exception as exc:  # noqa: BLE001  recorded and raised after the receipt is written
                    receipt["failed"] += 1
                    parts.finish(index, "failed", own)
                    errors.append(f"part {index + 1}: {type(exc).__name__}")
                    logged(index, payload, own, "failed", type(exc).__name__, since=since)
                    activity.end(own, payload, failed=True)
            busy = [role for role, *_rest in running.values()]
            if not _bound(start, reading):   # No session asked for under `start` may start now
                issuing = False   # Once it stops, it stops for this whole stage
                withdraw_sessions(root, start)
            lanes = list(eligible(share, manifest, peers, now)) if issuing and not late else []
            if pool and lanes:
                lanes = pool_lanes(root, share, manifest, now, reading, bool(waiting), lanes)
            if issuing and not late:
                prefect_wake(root, manifest["release_id"], peers, lanes, bool(waiting), now, reading)
            mirrors = {role for role in lanes if generation_ready(share, role, manifest, generation)}
            if seal_required:
                lanes = [role for role in lanes if role in mirrors]
            slots = {role: _slots(beats[role], busy.count(role)) for role in lanes if now >= missed_starts.until.get(role, 0)}
            free = [role for role, count in slots.items() for _ in range(count)]
            heavy_room = _heavy_room(share, slots, now) if heavy_parts else {}
            activity.tick(busy + ([own] if local_job else []), preparing.values(), beats=beats, manifest=manifest,
                          waiting=bool(waiting), last_failure=lane_failures)
            previous, preparing = {i: role for i, role in preparing.items() if role in free}, {}
            if free:
                no_match = set()
                for role in free:
                    if clock() >= deadline:
                        preparing.clear()
                        break
                    if not issuing:
                        break
                    if role in no_match:
                        continue
                    heavy_slots = heavy_room.get(role, 0)
                    pick = next((n for n, (i, p) in enumerate(waiting)
                                 if previous.get(i) == role and (id(p) not in heavy_parts or heavy_slots)), None)
                    if pick is None:
                        pick = next((n for n, (i, p) in enumerate(waiting)
                                     if i not in preparing and i not in previous and i not in local_only
                                     and (id(p) not in heavy_parts or heavy_slots)
                                     and role not in tried.get(i, ())), None)
                    if pick is None:
                        no_match.add(role)
                        continue
                    index, payload = waiting.pop(pick)
                    previous.pop(index, None)
                    heavy = id(payload) in heavy_parts
                    try:
                        if data_view is not None:
                            data_view.check(payload)
                        stamp = generation if role in mirrors else None
                        activity.inputs(role, stamp)
                        key = (index, stamp)
                        if key not in requests:
                            requests[key] = _ship(root, share, manifest, adapter, payload, records,
                                                  **({"generation": stamp} if stamp else {}), **options)
                        request = requests[key]
                        ready = controller.accepted(request)
                        if ready is not None:   # a result accepted before a restart: published, never recomputed
                            take(index, payload, ready, reused=True)
                        elif clock() >= deadline:
                            note("the stage deadline passed during input preparation")
                            preparing.clear()
                            waiting.insert(0, (index, payload))
                        elif (proof := gate(share, role, request, manifest["release_id"], asked,
                                            (role, index), clock())) is not True:
                            if proof == "expired":   # Never proved its inputs: another lane or the Worker_local
                                note(f"{role} did not prove the part's inputs")
                                parts.failed(index, role, "Inputs not proven")
                                logged(index, payload, role, "inputs not proven",
                                       "the desktop did not prove it holds the exact inputs in time")
                                activity.end(role, payload, failed=True)
                                lane_failures[role] = "failed jobs"
                                tried.setdefault(index, set()).add(role)
                                if len(tried[index]) >= 2:
                                    local_only.add(index)
                            else:
                                preparing[index] = role
                                if heavy:
                                    heavy_room[role] -= 1
                            waiting.insert(0, (index, payload))
                        elif (lease := _issue(root, start, controller, request, role, generation=stamp)) is False:
                            issuing = False   # Read again after the proof; farm atomic: under guard
                            waiting.insert(0, (index, payload))
                        elif lease is not None:
                            running[lease["attempt"]] = (role, lease, index, payload, clock())
                            if heavy:
                                heavy_room[role] -= 1
                            for key in asked:
                                if key[0] == role:
                                    asked[key] = clock()
                        else:
                            waiting.insert(0, (index, payload))
                    except BlockingIOError:
                        waiting.append((index, payload))   # an older lease still runs: retry after it expires
                        if heavy:
                            heavy_room[role] = 0
                    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
                        note(f"part could not be staged ({type(exc).__name__}: {sf.short_message(exc)})")
                        parts.failed(index, role, "Input preparation failed")
                        activity.end(role, payload, failed=True)
                        lane_failures[role] = _staging_cause(exc, stamp)
                        local_only.add(index)
                        waiting.append((index, payload))
                    changed = True
            elif late and controller is not None:
                note("the stage deadline passed")
            elif not issuing and controller is not None:
                note("the worker profile was paused, refused or changed during the stage")
            elif controller is not None and waiting and not running:
                note("no desktop has proved the sealed inputs" if seal_required and not mirrors
                     else "no compatible desktop heartbeat")
            if pool and issuing and data_view is None and not (waiting or late):
                active = {role for role, *_rest in running.values()}
                idle = [role for role, count in slots.items() if count and role not in active]
                candidates = [(lease, payload, issued) for _role, lease, _index, payload, issued in running.values()]
                if copied := pool_replica(root, start, controller, idle, candidates, sizes, replicas, replica_asks,
                                          generation=generation, heavy_room=heavy_room):
                    lease, primary = copied
                    _, _, index, payload, _ = running[primary]
                    running[lease["attempt"]] = (lease["worker"], lease, index, payload, clock())
                    changed = True
            if local_job is None and waiting:
                pick = next((n for n in range(len(waiting) - 1, -1, -1) if waiting[n][0] not in preparing), None)
                if pick is not None:
                    index, payload = waiting.pop(pick)
                    since = clock()
                    local_job, changed = (executor.submit(local, payload), index, payload, since), True
            if changed:
                write()
            if local_job is not None:   # also look for free peers every second while the Worker_local computes
                concurrent.futures.wait([local_job[0]], timeout=1)
            elif running or waiting:
                sleep(1)
        receipt["finished"] = True
        write()
        activity.tick(beats=beats, manifest=manifest, finished=True, last_failure=lane_failures)
    if errors:
        raise RuntimeError(f"B193 {stage}: {len(errors)} parts failed locally ({'; '.join(errors[:3])})")
    return receipt


def _leased(share, roles, now, attempts=None):
    """Read only: {(role, kind, release, dispatch): leases its lane inbox holds now}: issued, not yet
    collected or retired. keyed by the lease's own work kind and release. live by the
    controller's own record (_live_lease: an expired, retired or reissued lease's inbox copy is not counted), and keyed
    by the dispatch that issued it (None for a lease from before this fix)."""
    out = {}
    for role in roles:
        try:
            items = list(sf.lane(share, role, "inbox").glob("*.json"))
        except (OSError, ValueError):
            continue
        for item in items:
            try:
                lease = _live_lease(share, role, item, now)
                if lease:
                    key = (role, lease["request"]["kind"], lease["request"]["release"], lease.get("dispatch"))
                    out[key] = out.get(key, 0) + 1
                    if attempts is not None:
                        attempts.add((lease.get("dispatch"), role, lease["attempt"]))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
    return out


def training_status(root, reading=None, *, include_parts=False, leases=None):
    """Read only, for the Training page: the newest stage receipts without payloads, inputs, paths or keys.
    current: true only for a receipt of the round that is running now. with the view's validated(root), a
    lease out now shows on the running stage at once ("busy", basis "active lease"), before its next receipt. farm
    session: and a saved "active lease" row shows as one only while its stage holds a live lease. Without a reading
    (no live controls to consult) the receipts are returned as saved."""
    folder, out = Path(root) / STAGES, []
    farm = reading[0] if reading else None
    known_workers = WORKERS | (set(farm["peers"]) | {roles(root, reading)[0]} if farm else set())
    now = time.time()
    attempts = set() if include_parts else None
    import runlock

    live = leases if leases is not None else _leased(farm["share"], farm["peers"], now, attempts) if farm else {}
    try:
        status = _training_status(root)
        now_round = _round(root)
        if now_round:
            from engine.learning.scheduler import OVERLAP, _round_status_matches, research_lock

            job_id = now_round["dispatch_id"]
            job = (_scheduler_status(root, "jobs") or {}).get(job_id) if job_id else None
            lock = research_lock(root) if job and job.get("kind") in OVERLAP else Path(root) / "state" / "training.lock"
            if not (lock.exists() and runlock.is_locked(lock)):
                now_round = None
            elif (status.get("state") == "running" and job_id and
                  (not job or job.get("state") != "running" or
                   not _round_status_matches(job_id, job.get("attempts"), status))):
                now_round = None
    except (OSError, sqlite3.Error, ValueError, TypeError):
        now_round = None
    try:
        files = sorted((f for f in folder.glob("*.json") if not f.name.startswith("activity-") and
                        f.name != Path(GENERATION).name), key=lambda f: f.stat().st_mtime, reverse=True)[:SHOWN]
    except OSError:
        files = []
    keys = ("stage", "round", "made", "updated", "elapsed_s", "deadline", "release", "local_task", "queue", "consumed",
            "completed", "failed", "fallback", "finished")
    receipts = []
    for f in files:
        try:
            r = sf.get(f)
        except (OSError, ValueError):
            continue
        if isinstance(r, dict) and r.get("schema") == 1 and _STAGE.fullmatch(str(r.get("stage"))):
            receipts.append(r)
    # A lease shows on the stage whose dispatch issued it, and nowhere else (two unfinished stages of
    # One kind, such as adaptive_exit_window beside adaptive_exit_all). for a lease from before that: a
    # lone running stage holds every live lease of its release; with two, only the one dispatching its kind does
    running = sum(now_round is not None and r.get("round") == now_round and not r.get("finished") for r in receipts)
    for r in receipts:
        hosts = [{k: h.get(k) for k in ("role", "host", "state", "task", "completed", "release", "idle_reason",
                                        "basis")}   # Active lease or heartbeat, as the stage saw it
                 for h in r.get("hosts") or [] if isinstance(h, dict) and h.get("role") in known_workers]
        accepted = [{k: a.get(k) for k in ("part", "worker", "host", "job", "attempt", "reused", "local", "sha256",
                                           "round", "accepted_s", "seconds")}
                    for a in (r.get("accepted") or [])[:500] if isinstance(a, dict)]
        current = now_round is not None and r.get("round") == now_round
        kinds = r.get("kinds") if isinstance(r.get("kinds"), list) else [r.get("stage")]   # older receipts: the stage
        for h in hosts:   # With the view's reading, "active lease" comes from the live controls alone
            held = current and not r.get("finished") and sum(
                n for (role, kind, release, dispatch), n in live.items()
                if role == h["role"] and (dispatch == r.get("dispatch") if dispatch else
                                          release == r.get("release") and (running == 1 or kind in kinds)))
            if held and h["basis"] != "active lease":
                h.update(state="busy", basis="active lease", task=h["task"] or f"{held} part(s) on lease")
            elif reading and not held and h["basis"] == "active lease":   # expired, retired, or taken over
                h.update(state=None, task=None, basis=None, idle_reason="no live lease of this stage now")
        stage = {**{k: r.get(k) for k in keys}, "hosts": hosts, "accepted": accepted, "current": current}
        if include_parts or current:
            stage["dispatch"] = r.get("dispatch")
        if include_parts:
            parts = r.get("parts")
            if isinstance(parts, list):
                stage["parts"] = [dict(p) for p in parts if isinstance(p, dict)]
                for part in stage["parts"]:
                    if part.get("state") == "assigned":
                        part["assignments"] = [
                            {**a, "live": bool(current and not r.get("finished") and
                                             ((r.get("dispatch"), a.get("worker"), a.get("attempt")) in attempts))}
                            for a in part.get("assignments", ()) if isinstance(a, dict)
                        ]
        out.append(stage)
    return {"stages": out, "made": now if include_parts else int(now)}


def machines(root, now=None, reading=None):
    """Read only, for the Training page between stages: per PC {release, idle_reason}. A desktop that is ready
    but gets nothing says what the Worker_local's scheduler waits on (state/learning_poll.json); a running stage's own host
    rows say more. The release comes from the profile's folder name, unverified (cheap enough for every page poll).
    reading: the view's validated(root)."""
    root, now = Path(root), time.time() if now is None else now
    reading = reading or validated(root)   # The same validated membership as dispatch
    local, peers = roles(root, reading)
    farm, refused = reading
    why = (f"worker profile refused: {refused}" if refused else None if farm and farm["enabled"] else
           "no enabled worker profile" if farm else "no worker profile on this PC: the farm is not set up")
    if why:
        return {role: {"release": None, "idle_reason": why} for role in (local, *peers)}
    release = farm["release"].name
    work = _round(root)
    train = _training_status(root)
    look = _scheduler_status(root, "learning_poll").get("observation") or {}
    if train.get("state") == "running":
        waits = f"the round's step '{train.get('step') or 'starting'}' has no desktop parts now"
    elif work:
        waits = f"the running job {str(work['dispatch_id']).split(':')[0]} has no desktop parts now"
    else:
        waits = f"no Training work waiting (scheduler: {look.get('reason') or 'no look recorded yet'})"
    tally = _attempt_tally(root, now)
    ceiling = sf.get(sf.beneath(root, f"{STAGES}/worker_local_ceiling.json")) or {}
    out = {local: {"release": release, "idle_reason": None if work else waits,   # The coordinator's own row
                   "cap_pct": ceiling.get("cap_pct"), "cpu_share_pct": ceiling.get("cpu_share_pct"),
                   "heartbeat_s": ceiling.get("at"), "idle_kind": "working" if work else "no work",
                   **tally.get(local, _NO_TALLY)}}
    share = farm["share"]
    for role, host in farm["peers"].items():
        state, seen, why = lane_state(share, release, role, host, now)
        out[role] = {"release": seen, "idle_reason": why or waits, **_desk_row(share, role, state, seen, release),
                     "basis": "last heartbeat (no lease between stages)", **tally.get(role, _NO_TALLY)}   # Review
    return out


_NO_TALLY = {"jobs_24h": {}, "last_failure": None}


def _desk_row(share, role, state, seen, release):
    """For the dashboard's warnings: the desk's own heartbeat numbers and one word for why it is idle."""
    try:
        beat = sf.get(sf.beneath(sf.lane(share, role, "outbox"), "worker.json"))
    except (OSError, ValueError):
        beat = None
    beat = beat if isinstance(beat, dict) else {}
    running = beat.get("running_leases") if type(beat.get("running_leases")) is int else 0
    mode = beat.get("mode")
    kind = ("offline" if not beat or (state == "unavailable" and seen == release) else
            "old version" if seen != release else
            "game mode" if mode == "gaming" else "out of memory" if mode == "pressure" else
            "paused" if state == "paused" else "working" if running else "no work")
    return {"heartbeat_s": beat.get("at"), "cpu_share_pct": beat.get("cpu_share_pct", beat.get("cpu_percent")),
            "cap_pct": beat.get("cap_pct"),
            "free_ram_gb": beat.get("free_ram_gb"), "running_leases": running, "slots": beat.get("slots"),
            "mode": mode, "policy_reason": beat.get("reason"), "idle_kind": kind}


def _attempt_tally(root, now, *, tail=256 * 1024):
    """Per machine, group the last 24 hours and report the latest failure."""
    from workers.attempt_store import iter_attempts

    out = {}
    for row in iter_attempts(root, since=now - 86400, until=now):
        if tail is None and row.get("outcome") not in ("accepted", "reused"):
            continue
        try:
            ended, machine = float(row.get("ended_s") or 0), row.get("machine")
        except (ValueError, TypeError, AttributeError):
            continue
        if not sf.worker_name(machine) or not 0 <= now - ended <= 86400:
            continue
        outcome = str(row.get("outcome"))
        if (row.get("kind") == "timesfm_forecast" and outcome in ("accepted", "reused")
                and row.get("verification") != FORECAST_VERIFICATION):
            continue   # a returned transfer is not a verified forecast
        mine = out.setdefault(machine, {"jobs_24h": {}, "last_failure": None})
        mine["jobs_24h"][outcome] = mine["jobs_24h"].get(outcome, 0) + 1
        if row.get("accepted") is not True and outcome not in ("reused", "returned", "not started"):
            mine["last_failure"] = {"kind": row.get("kind"), "outcome": outcome, "reason": row.get("reason"),
                                    "ended_s": ended}
    return out


def warm_entry(root, plan, *, seconds, finish=None, desktop_only=False):
    """Offer uncached pairs to a matching peer release within the study budget. leases start within
    `seconds`; a running one may finish within `finish` seconds."""
    from tools.worker_farm import entry_work

    root = Path(root)
    deadline = time.time() + seconds
    finish_by = None if finish is None else time.time() + finish
    try:
        reading = validated(root)   # Before profile; a change from here on stops every lease
        farm = None if os.environ.get("OKX_B175_LOCAL_ONLY") == "1" else profile(root)
        if farm is None:
            return {"mode": "local", "detail": "no enabled worker profile"}
        share, manifest, hosts = farm
        files = manifest["files"]
        for module in (entry_work, runner):
            path = Path(module.__file__).resolve().relative_to(ROOT).as_posix()
            spec = files.get(path)
            if not spec or hashlib.sha256((root / path).read_bytes()).hexdigest() != spec["sha256"]:
                return {"mode": "local", "detail": "pinned worker release does not match the entry_search adapter",
                        "release": manifest["release_id"]}
        # The profile's own remote workers (on POOL_LEAD that can be the Worker_local), not a fixed POOL_LEAD/Worker_peer pair
        peers = {role: host for role, host in hosts.items() if role in roles(root, reading)[1]}
        payloads = entry_work.plan_entry(root, plan)
        missing = sum(len(payload["units"]) for payload in payloads)
        total = len(plan["markets"]) * len(plan["windows"]) * len(plan["proposals"])
        receipt = {"release": manifest["release_id"], "cached_before": total - missing, "pairs_missing": missing,
                   "planned_jobs": len(payloads), "accepted": []}
        if not payloads:
            return {**receipt, "mode": "cached"}
        if not list(eligible(share, manifest, peers, time.time())):
            return {**receipt, "mode": "local", "detail": "no compatible peer heartbeat"}
        # POOL_LEAD takes parts from the same queue while the desktops' leases may start, as a desktop computes them
        local = None if desktop_only else lambda payload: entry_work.local(root, payload)
        result = dispatch(root, share, manifest, peers, entry_work, payloads, deadline=deadline, accepted=receipt["accepted"],
                          finish_by=finish_by, reading=reading, local=local,
                          local_room=lambda _handed: time.time() < deadline)
        return {**receipt, "mode": "distributed" if result["remote_units"] else "local", **result}
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        return {"mode": "local", "detail": f"entry_search dispatch deferred ({type(exc).__name__})"}


def _replay_year(job):
    """Populate the native store for one claimed year, using the Worker_local's full replay inputs."""
    from tools.worker_farm import replay_work as adapter

    adapter.fill_local(*job)


@contextlib.contextmanager
def replay_route(root, replay_module, rule="auto_bodem", *, fresh_since=None, coins=None, view=None):
    """Plan after the input check, seal once, then fill missing years from the shared queue before joining."""
    from tools.worker_farm import replay_work as adapter

    receipt = {"kind": "replay", "mode": "local", "made": int(time.time())}
    began = time.monotonic()
    original = replay_module.replay_all
    here = NAMES[roles(root)[0]]
    plan = []
    try:
        reading = validated(root) if view is None else None
        farm = None if view is not None or os.environ.get("OKX_B175_LOCAL_ONLY") == "1" else profile(root)
        if farm is not None:
            share, manifest, hosts = farm
            peers = {role: host for role, host in hosts.items() if role in roles(root, reading)[1]}
            # A zero freshness cutoff makes the reuse plan keep every current key and retain one coin-year per claim.
            plan = list(_partition_jobs(adapter.plan_replay(root, rule=rule, counts=receipt,
                                                           fresh_since=fresh_since or 0.0, batch=1, coins=coins)))
            receipt.update(planned_jobs=len(plan), estimated_work=sum(work_size(p) for p in plan),
                           compatible_peers=list(eligible(share, manifest, peers, time.time())),
                           release=manifest["release_id"], detail="dispatching the ranked replay queue")
            ready = ", ".join(receipt["compatible_peers"]) or "none confirmed"
            print(f"replay planned {len(plan)} coin-years covering {receipt['estimated_work']:,} estimated "
                  f"candle bytes. {receipt['scanned_units']} scanned, {receipt['cache_hits']} cache hits, "
                  f"{receipt['cache_misses']} misses. Compatible peers at preflight: {ready}.", flush=True)
            if receipt["cache_hits"] and not plan:
                print("Replay table: reuse a matching joined table or assemble it locally from the cached replay units.",
                      flush=True)
            try:
                sf.save(sf.beneath(root, STATUS), receipt)
            except (OSError, ValueError):
                pass
            try:
                train = _training_status(root)
                seal_round_inputs(root, manifest, _generation_round(train), coins)
            except (OSError, ValueError) as error:
                print(f"replay seal receipt unavailable ({type(error).__name__}). Desktops can still prove each lease.",
                      flush=True)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"desktop replay work could not start: {type(exc).__name__}: {exc}. The {here} does it alone.", flush=True)
        plan = []
        receipt["detail"] = f"Worker preflight failed ({type(exc).__name__})"

    def dispatch_pending(jobs, workers, faults):
        if view is None:
            scope, claims, binding = (share, manifest, peers), plan, reading
        else:
            replay_module.TrainingPaused.check()
            binding = validated(root)
            scope = _peers_for(root, adapter, adapter.KINDS)
            if isinstance(scope, str):
                receipt["detail"] = scope
                say_idle(root, "replay", scope)
                return
            now = time.time()
            ready = list(eligible(*scope, now))
            receipt["compatible_peers"] = ready
            say_idle(root, "replay", lambda role: desk_cause(
                _read_beat(scope[0], role), scope[2][role], scope[1]["release_id"], now) or "it is not ready",
                sorted(scope[2].keys() - set(ready)))
            if not ready:
                receipt["detail"] = "no compatible desktop heartbeat"
                return
            claims = list(_partition_jobs(adapter.plan_replay(root, counts=receipt, fresh_since=0.0,
                                                              view=view, jobs=jobs)))
            receipt.update(planned_jobs=len(claims), estimated_work=sum(work_size(p) for p in claims),
                           release=scope[1]["release_id"], detail="pinned Compass replay units")
            sf.save(sf.beneath(root, STATUS), receipt)   # the units already there, for the round's percentage
        # rule_test has already frozen the round's cost calibration here, including when a partial table resumes.
        cal = next(iter(jobs.values()))[8]
        payloads = claims if view is not None else [
            {**p, "calibration": adapter.cost_inputs(cal, p["sym"])} for p in claims if p["sym"] in jobs]
        if payloads:
            def local(p):
                if view is not None:
                    view.check(p)
                return replay_module._isolated_worker(_replay_year, (root, p, cal, view.path if view else None),
                                                      p["sym"], faults)

            options = {"data_view": view, "cancelled": replay_module.TrainingPaused.requested} if view else {}
            result = dispatch(root, *scope, adapter, payloads, local=local, local_slots=workers,
                              local_room=replay_module.ADMISSION.room_for, reading=binding, **options)
            receipt.update(result, mode="distributed" if result["remote_units"] else "local")

    def replay(jobs, workers, faults, fn=None, why=None):
        if fn is None and jobs and (view is not None or plan):
            try:
                dispatch_pending(jobs, workers, faults)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
                print(f"desktop replay work could not start: {type(exc).__name__}: {exc}. "
                      f"The {here} finishes the replay.", flush=True)
                receipt["detail"] = f"Worker preflight failed ({type(exc).__name__})"
            second_check.drop(root)   # the join below makes every removed unit again
        if view is not None:
            replay_module.TrainingPaused.check()
        return original(jobs, workers, faults, fn, why)

    replay_module.replay_all = replay
    try:
        yield
    finally:
        replay_module.replay_all = original
        receipt["elapsed_s"] = round(time.monotonic() - began, 2)
        try:
            sf.save(sf.beneath(root, STATUS), receipt)
        except (OSError, ValueError):
            pass


def warm(root, kind, rule="auto_bodem", *, fresh_since=None, hold=None, coins=None):
    """Desktop cache pass. An automatic replay uses replay_route() to share claims with the Worker_local."""
    root = Path(root)
    started = time.monotonic()
    receipt = {"mode": "local"}
    if kind == "replay":
        receipt.update(kind=kind, compatible_peers=[], scanned_units=None, cache_hits=None, cache_misses=None)
    try:
        local_only = os.environ.get("OKX_B175_LOCAL_ONLY") == "1"
        reading = validated(root)   # Before profile; a change from here on stops every lease
        farm = None if local_only else profile(root)
        if farm is None:
            if kind != "replay":
                return receipt
            receipt["detail"] = "local only by environment" if local_only else "worker farm profile disabled or missing"
        else:
            share, manifest, hosts = farm
            receipt.update(release=manifest["release_id"], made=int(time.time()), kind=kind)
            ready = list(eligible(share, manifest, hosts, time.time()))
            if kind == "replay":
                receipt["compatible_peers"] = [role for role in ready if role in roles(root, reading)[1]]
            if not ready and hold is None:   # Beside the Worker_local a desktop that comes up later still takes work
                receipt["detail"] = "no compatible worker heartbeat"
            else:
                if kind == "replay":
                    from tools.worker_farm import replay_work as adapter
                    # Use one year per lease so worker parallelism stays within the resource cap.
                    receipt["batch"] = 1
                    payloads = adapter.plan_replay(root, rule=rule, counts=receipt, fresh_since=fresh_since, batch=1,
                                                   coins=coins)
                elif kind == "outcomes":
                    from tools.worker_farm import training as adapter

                    scope = adapter.ot.load_scope(root)
                    if not scope or not scope["ranked"] or (coins is not None and list(coins) != scope["ranked"]):
                        payloads = []
                    else:
                        receipt["outcome_scope_id"] = scope["id"]
                        payloads = adapter.plan_outcomes(root, scope=scope)
                else:
                    raise ValueError("Unknown Training step")
                payloads = list(_partition_jobs(payloads))
                if not payloads:   # Zero planned units is not distributed work
                    detail = "no remote units planned (cached or none needed)"
                    if kind == "replay":
                        detail = "all replay units already cached" if receipt["cache_hits"] else "no replay units in scope"
                    elif "outcome_scope_id" not in receipt:
                        detail = "waiting for the matching ranked outcome scope"
                    receipt.update(planned_jobs=0, detail=detail)
                else:
                    try:   # A live receipt while the desktops work (dispatch can run the whole round)
                        sf.save(sf.beneath(root, STATUS), {**receipt, "planned_jobs": len(payloads), "made": int(time.time()),
                                                          "detail": "dispatching to the desktops"})
                    except OSError:
                        pass
                    result = dispatch(root, share, manifest, hosts, adapter, payloads, **({"hold": hold} if hold else {}),
                                      reading=reading)
                    receipt.update(mode="distributed" if result["remote_units"] else "local", planned_jobs=len(payloads),
                                   **result)
                    if kind == "replay" and not receipt["compatible_peers"] and not result["remote_units"]:
                        receipt["detail"] = "no compatible desktop heartbeat at preflight"
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        if kind != "replay":
            receipt = {"mode": "local"}
        receipt["detail"] = f"Worker preflight failed ({type(exc).__name__})"
        print(f"desktop {kind} work could not start: {type(exc).__name__}: {exc}. The {NAMES[roles(root)[0]]} does it alone.",
              flush=True)   # Never silent again
    if kind == "replay" and "made" not in receipt:
        receipt["made"] = int(time.time())
    receipt["elapsed_s"] = round(time.monotonic() - started, 2)
    try:
        sf.save(sf.beneath(root, STATUS), receipt)
    except (OSError, ValueError) as exc:   # Report a failure before falling back to local work.
        print(f"desktop {kind} status not saved: {type(exc).__name__}: {exc}.", flush=True)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--kind", choices=("outcomes", "replay"), default="outcomes")
    parser.add_argument("--rule", default="auto_bodem")
    args = parser.parse_args(argv)
    print(sf.canonical(warm(args.root, args.kind, args.rule)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
