"""Caps for one Windows machine. Training policy and a job-object child only.

Shared API, same process the worker runner already calls:
- offer(role, facts, games=, *, opt_in=False, previous_cap=None) -> caps and eligibility
- snapshot(role, local, games=, *, facts=None, opt_in=False) -> offer plus a live reading
- spawn(command, cap_pct, *, cwd, env) -> pinned runner child inside the cap
- spawn_pinned("sleep", cap_pct, *, seconds) -> synthetic sleep, 0 to 5 seconds, dev only

A requested cap is a hard CPU rate on the child tree before it is resumed. There is
no uncapped start. True 0% is not claimed: Windows cannot show it, so the result is
drain/incomplete and the process is left running under the last real cap."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

WORKER_LOCAL_CAP = 95   # Training can use all cores at idle priority.
WORKER_LOCAL_FLOOR = 40
WORKER_LOCAL_STEP_DOWN = 10
WORKER_LOCAL_STEP_UP = 5
RAM_RESERVE_GB = 4  # same free-memory floor the scheduler already keeps for the bots
DESK_RESERVE_GB = 2   # Keep this amount of memory free on a desktop worker.
POOL_RESERVE_THREADS = 2
WORKER_PEER_CAP = 95
POOL_LEAD_IDLE = 95
POOL_LEAD_ACTIVE = 95   # Use the full desktop CPU budget outside game mode.
ACTIVE_INPUT_S = 300
SLEEP_MAX_S = 5
# Whole-percent floor the CPU-rate API will actually take. Not zero.
ENFORCED_FLOOR = 1

# Use the configured process names to detect games.
KNOWN_GAMES = (
    "cs2.exe",
    "dota2.exe",
    "fortniteclient-win64-shipping.exe",
    "gta5.exe",
    "r5apex.exe",
    "rocketleague.exe",
    "tslgame.exe",
    "valorant-win64-shipping.exe",
    "wow.exe",
)

def _configured_legacy_profiles():
    """Load optional private hardware matches from this machine's environment."""
    try:
        profiles = json.loads(os.environ.get("OTE_LEGACY_WORKER_HARDWARE", "{}"))
        if not isinstance(profiles, dict):
            return {}
        configured = {}
        for role, spec in profiles.items():
            if role not in ("worker_local", "worker_peer", "pool_lead"):
                continue
            cpu, gpus, ram = spec["cpu"], spec["gpus"], spec["ram"]
            if not isinstance(cpu, str) or not cpu.strip() or not isinstance(gpus, list):
                continue
            if any(not isinstance(gpu, str) or not gpu.strip() for gpu in gpus):
                continue
            low, high = ram
            if type(low) is int and type(high) is int and 0 < low <= high:
                configured[role] = {"cpu": re.escape(cpu.casefold()), "gpus": tuple(gpu.casefold() for gpu in gpus),
                                    "ram": (low, high)}
        return configured
    except (ValueError, KeyError, TypeError):
        return {}


_ROLES = _configured_legacy_profiles()
NAMES = {"worker_local": "Local worker", "pool_lead": "Coordinator", "worker_peer": "Remote worker"}   # How logs and the controller name each role
_LAST_CAP: dict[str, int] = {}
_HELD: list = []
_FORBIDDEN = re.compile(r"key|secret|token|api|settings", re.I)
_ATTEMPT = re.compile(r"[0-9a-f]{32}")
_SLEEP = re.compile(r"import time; time\.sleep\(([0-5])\)\Z")


class CapError(RuntimeError):
    """The cap was requested and could not be applied. Nothing was left uncapped."""


def reset_pressure() -> None:
    """Drop remembered Worker_local steps. Tests call this. Live snapshot keeps them."""
    _LAST_CAP.clear()


def _round(value, places):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")) or number < 0:
        return None
    return round(number, places)


def _game_names(games):
    names = set()
    for item in (*KNOWN_GAMES, *(games or ())):
        name = str(item).replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if name:
            names.add(name)
    return names


def _role_of_cpu(cpu_name):
    text = (cpu_name or "").casefold()
    if not text:
        return None
    hits = [role for role, spec in _ROLES.items() if re.search(spec["cpu"], text)]
    if len(hits) == 1:
        return hits[0]
    return "conflict" if hits else "unrecognized"


def _role_of_gpu(gpu_name):
    text = (gpu_name or "").casefold()
    if not text or "basic display" in text:
        return None
    hits = [role for role, spec in _ROLES.items() if any(mark in text for mark in spec["gpus"])]
    if len(hits) == 1:
        return hits[0]
    return "unrecognized" if not hits else "conflict"


def _ram_ok(role, ram_gb):
    if ram_gb is None or role not in _ROLES:
        return None
    low, high = _ROLES[role]["ram"]
    return low <= ram_gb <= high


def _hardware(role, facts):
    """Return conflict text, or None when this role is still usable."""
    cpu_role = _role_of_cpu(facts.get("cpu_name"))
    gpu_role = _role_of_gpu(facts.get("gpu_name"))
    if cpu_role in _ROLES and cpu_role != role:
        return f"cpu is {cpu_role}, enrolled role is {role}"
    if gpu_role in _ROLES and gpu_role != role:
        return f"gpu is {gpu_role}, enrolled role is {role}"
    ram = _round(facts.get("ram_gb"), 2)
    if ram is not None and _ram_ok(role, ram) is False and cpu_role == role:
        return f"installed ram {ram} GB does not match {role}"
    return None


def _unknowns(role, facts, extra):
    unknown = list(extra)
    if not facts.get("cpu_name"):
        unknown.append("cpu_name")
    elif _role_of_cpu(facts.get("cpu_name")) == "unrecognized":
        unknown.append("cpu_name unrecognized")
    if facts.get("ram_gb") is None:
        unknown.append("ram_gb")
    if facts.get("free_ram_gb") is None:
        unknown.append("free_ram_gb")
    if facts.get("cpu_percent") is None:
        unknown.append("cpu_percent")
    if not facts.get("gpu_name"):
        unknown.append("gpu_name")
    if not facts.get("driver_version"):
        unknown.append("driver_version")
    if role == "pool_lead":
        if facts.get("input_age_s") is None:
            unknown.append("input_age_s")
        if facts.get("fullscreen") is None:
            unknown.append("fullscreen")
        if facts.get("game_hits") is None:
            unknown.append("game_list")
    return list(dict.fromkeys(unknown))


def _base(role, facts, *, cap, enforced, eligible, mode, work, status, reason, pressure, unknowns, gpu, catboost):
    disks = []
    for item in facts.get("disks") or []:
        if not isinstance(item, dict):
            continue
        disks.append({"path": str(item.get("path") or ""), "free_gb": _round(item.get("free_gb"), 2),
                      "total_gb": _round(item.get("total_gb"), 2), "kind": "unknown"})
    return {
        "mode": mode,
        "cap_pct": cap,
        "enforced_cap_pct": enforced,
        "eligible": eligible,
        "prefect_worker": role in ("pool_lead", "worker_peer") and eligible,
        "gpu_allowed": gpu,
        "dispatch": "cpu",
        "new_work": work,
        "status": status,
        "zero_verified": False,
        "pressure": pressure,
        "reason": reason,
        "unknowns": unknowns,
        "hardware_role": _role_of_cpu(facts.get("cpu_name")) if _role_of_cpu(facts.get("cpu_name")) in _ROLES else "unknown",
        "cpu_name": facts.get("cpu_name") or None,
        "logical_cpus": facts.get("logical_cpus") if isinstance(facts.get("logical_cpus"), int) else None,
        "physical_cores": None,
        "ram_gb": _round(facts.get("ram_gb"), 2),
        "free_ram_gb": _round(facts.get("free_ram_gb"), 2),
        "cpu_percent": _round(facts.get("cpu_percent"), 1),
        "gpu_name": facts.get("gpu_name") or None,
        "driver_version": facts.get("driver_version") or None,
        "gpus": list(facts.get("gpus") or []),
        "disks": disks,
        "temperature_available": False,
        "input_age_s": _round(facts.get("input_age_s"), 1),
        "fullscreen": facts.get("fullscreen") if isinstance(facts.get("fullscreen"), bool) else None,
        "game_hits": list(facts.get("game_hits") or []) if facts.get("game_hits") is not None else None,
        "catboost": catboost,
        "limitations": ["physical cores unknown", "disk kind unknown", "temperature not available"],
    }


def _catboost(role, facts, opt_in):
    record = {"dispatch": "cpu", "fit": False, "opt_in": bool(opt_in), "parity": "not_run", "eligible": False}
    if role != "worker_peer":
        record["status"] = "ineligible"
        record["reason"] = "CatBoost GPU probe is Worker_peer only"
        return record
    if not opt_in:
        record["status"] = "skipped"
        record["reason"] = "opt-in required; baseline dispatch stays CPU"
        return record
    installed = facts.get("catboost_installed")
    if installed is None:
        installed = importlib.util.find_spec("catboost") is not None
    if not installed:
        record["status"] = "not_installed"
        record["reason"] = "catboost is not installed"
        return record
    record["eligible"] = True
    record["status"] = "capability"
    record["reason"] = "no model fit; baseline dispatch is CPU"
    if facts.get("probe_devices") is True:
        record["gpu_devices"] = _gpu_device_count()
    return record


def _gpu_device_count():
    """Capability read only. This never fits a model."""
    try:
        import catboost
    except Exception as exc:  # noqa: BLE001 - the probe reports the failure, it does not train
        return {"seen": False, "error": type(exc).__name__}
    getter = getattr(getattr(catboost, "utils", None), "get_gpu_device_count", None)
    if getter is None:
        return {"seen": True, "status": "unverified"}
    try:
        return {"seen": True, "devices": int(getter()), "status": "seen"}
    except Exception as exc:  # noqa: BLE001
        return {"seen": True, "status": "unverified", "error": type(exc).__name__}


def probe_catboost(role, facts=None, *, opt_in=False, touch=False):
    """Worker_peer-only capability note. touch may ask the installed package how many GPUs it sees. No fit."""
    data = dict(facts or {})
    if touch:
        data["probe_devices"] = True
        data.setdefault("catboost_installed", importlib.util.find_spec("catboost") is not None)
    return _catboost(role, data, opt_in)


def _isolated_worker_cap(previous, pressure):
    current = WORKER_LOCAL_CAP if previous is None else max(WORKER_LOCAL_FLOOR, min(WORKER_LOCAL_CAP, int(previous)))
    if pressure:
        return max(WORKER_LOCAL_FLOOR, current - WORKER_LOCAL_STEP_DOWN)
    if current < WORKER_LOCAL_CAP:
        return min(WORKER_LOCAL_CAP, current + WORKER_LOCAL_STEP_UP)
    return WORKER_LOCAL_CAP


def offer(role, facts=None, games=(), *, opt_in=False, previous_cap=None, server=None):
    """Caps and eligibility for one enrolled role. facts are numbers the caller already measured.
    server True is the coordinator's own Training ceiling (it takes no lease) on its enrolled hardware, False a
    worker lane (the Worker_local's too, in another coordinator's pool); None keeps each role's legacy part: the Worker_local serves,
    POOL_LEAD and Worker_peer work."""
    facts = dict(facts or {})
    catboost = _catboost(role, facts, opt_in)
    if role == "worker_local" and server is True and role not in _ROLES:
        return _offer_server(role, facts, previous_cap, catboost)
    if role not in _ROLES:
        return _base(role, facts, cap=None, enforced=None, eligible=False, mode="unknown", work="pause",
                     status="incomplete", reason="Legacy worker hardware is not configured", pressure="unknown",
                     unknowns=_unknowns("pool_lead", facts, ["role"]), gpu=False, catboost=catboost)
    conflict = _hardware(role, facts)
    if conflict:
        return _base(role, facts, cap=None, enforced=None, eligible=False, mode="unknown", work="pause",
                     status="incomplete", reason=conflict, pressure="unknown",
                     unknowns=_unknowns(role, facts, [conflict]), gpu=False, catboost=catboost)
    serving = role == "worker_local" if server is None else server
    if serving:
        return _offer_server(role, facts, previous_cap, catboost)
    if role == "worker_local":
        return _offer_isolated_worker(facts, catboost)
    free = _round(facts.get("free_ram_gb"), 2)
    if free is not None and free < DESK_RESERVE_GB:
        return _base(role, facts, cap=0, enforced=None, eligible=False, mode="pressure", work="drain",
                     status="incomplete", reason="free memory is under the training reserve", pressure="ram",
                     unknowns=_unknowns(role, facts, []), gpu=False, catboost=catboost)
    if role == "worker_peer":
        return _offer_worker_peer(facts, catboost, opt_in)
    return _offer_pool_lead(facts, games, catboost)


def _offer_server(role, facts, previous, catboost):
    """The coordinator's own Training ceiling for the enrolled hardware named by the profile:
    WORKER_LOCAL_CAP, stepped down while free RAM is under RAM_RESERVE_GB, and no worker lease."""
    free = _round(facts.get("free_ram_gb"), 2)
    cpu = _round(facts.get("cpu_percent"), 1)
    unknowns = _unknowns(role, facts, [])
    if free is None and cpu is None:
        return _base(role, facts, cap=WORKER_LOCAL_CAP, enforced=WORKER_LOCAL_CAP, eligible=False, mode="server",
                     work="pause", status="incomplete", pressure="unknown",
                     reason=f"RAM and CPU are both unknown; new work stays paused; cap is only the {WORKER_LOCAL_CAP}% ceiling",
                     unknowns=unknowns, gpu=False, catboost=catboost)
    pressure = "none"
    if free is not None and free < RAM_RESERVE_GB:   # No CPU step-down; Training's idle priority lets Live/Demo go first
        pressure = "ram"
    elif free is None:
        pressure = "unknown"
    cap = _isolated_worker_cap(previous, pressure == "ram")
    paused = pressure != "none"
    reason = f"{NAMES.get(role, role)} does not take worker leases; this cap is the local training ceiling"
    if pressure == "ram":
        reason = f"free RAM is under {RAM_RESERVE_GB} GB; training cap stepped down"
    elif pressure == "unknown":
        reason = "free RAM is unknown; new training stays paused and the last ceiling is kept"
    return _base(role, facts, cap=cap, enforced=cap, eligible=False, mode="server",
                 work="pause" if paused else "allow", status="incomplete" if pressure == "unknown" else "ok",
                 pressure=pressure, reason=reason, unknowns=unknowns, gpu=False, catboost=catboost)


def _offer_isolated_worker(facts, catboost):
    """The Worker_local as a remote worker in another coordinator's pool (farm.json lane "remote"). It may still run Live,
    Demo and the dashboard, so it keeps RAM_RESERVE_GB free, not a desk's DESK_RESERVE_GB, and drains under it."""
    unknowns = _unknowns("worker_local", facts, [])
    free = _round(facts.get("free_ram_gb"), 2)
    if free is None or free < RAM_RESERVE_GB:
        known = free is not None
        policy = _base("worker_local", facts, cap=0, enforced=None, eligible=False, mode="pressure" if known else "unknown",
                       work="drain", status="incomplete", pressure="ram" if known else "unknown",
                       reason=(f"free memory is under the {RAM_RESERVE_GB} GB the Worker_local keeps for Live and Demo" if known
                               else "free RAM is unknown; the Worker_local takes no new work"),
                       unknowns=unknowns, gpu=False, catboost=catboost)
    else:
        policy = _base("worker_local", facts, cap=WORKER_LOCAL_CAP, enforced=WORKER_LOCAL_CAP, eligible=True, mode="idle", work="allow",
                       status="ok" if not unknowns else "incomplete", pressure="none",
                       reason=f"Worker_local worker cap is {WORKER_LOCAL_CAP}%; {RAM_RESERVE_GB} GB stays free for Live and Demo",
                       unknowns=unknowns, gpu=False, catboost=catboost)
    # runner.room counts the leases above this floor; prefect_bridge takes the Worker_local only in this lane
    return {**policy, "reserve_gb": RAM_RESERVE_GB, "prefect_worker": policy["eligible"]}


def _offer_worker_peer(facts, catboost, opt_in):
    gpu = bool(opt_in and catboost.get("eligible"))
    return _base("worker_peer", facts, cap=WORKER_PEER_CAP, enforced=WORKER_PEER_CAP, eligible=True, mode="idle", work="allow",
                 status="ok" if not _unknowns("worker_peer", facts, []) else "incomplete",
                 pressure="none", reason="Worker_peer worker cap is 95%; dispatch stays CPU",
                 unknowns=_unknowns("worker_peer", facts, []), gpu=gpu, catboost=catboost)


def _offer_pool_lead(facts, games, catboost):
    unknowns = _unknowns("pool_lead", facts, [])
    names = _game_names(games)
    hits = facts.get("game_hits")
    listed = None if hits is None else [name for name in hits if str(name).casefold() in names]
    fullscreen = facts.get("fullscreen") if isinstance(facts.get("fullscreen"), bool) else None
    age = _round(facts.get("input_age_s"), 1)
    if listed and fullscreen is True:
        return _base("pool_lead", facts, cap=0, enforced=None, eligible=False, mode="gaming", work="drain",
                     status="incomplete", pressure="none",
                     reason="listed game is fullscreen; true 0% is not verified, so new work drains and nothing is stopped",
                     unknowns=unknowns, gpu=False, catboost=catboost)
    if age is not None and age >= ACTIVE_INPUT_S and listed == [] and fullscreen is False:
        return _base("pool_lead", facts, cap=POOL_LEAD_IDLE, enforced=POOL_LEAD_IDLE, eligible=True, mode="idle", work="allow",
                     status="ok", pressure="none", reason="Pool_lead idle cap is 95%; GPU stays off",
                     unknowns=unknowns, gpu=False, catboost=catboost)
    reason = f"Pool_lead desktop cap is {POOL_LEAD_ACTIVE}%; GPU stays off"
    status = "ok"
    if listed and fullscreen is None:
        reason = f"a listed game is running but fullscreen is not verified; staying at {POOL_LEAD_ACTIVE}%, not claiming 0%"
        status = "incomplete"
    elif fullscreen is True:
        reason = f"fullscreen is verified without a listed game; staying at {POOL_LEAD_ACTIVE}%, not claiming gaming"
        status = "incomplete"
    elif age is None or hits is None or fullscreen is None:
        reason = f"idle is not verified; staying at {POOL_LEAD_ACTIVE}% instead of {POOL_LEAD_IDLE}%"
        status = "incomplete"
    return _base("pool_lead", facts, cap=POOL_LEAD_ACTIVE, enforced=POOL_LEAD_ACTIVE, eligible=True, mode="active", work="allow",
                 status=status, pressure="none", reason=reason, unknowns=unknowns, gpu=False, catboost=catboost)


def snapshot(role, local, games=(), *, facts=None, opt_in=False, server=None):
    """What the runner stores in worker.json. facts=None reads this PC once. server: as offer's."""
    measured = discover(local) if facts is None else dict(facts)
    previous = _LAST_CAP.get(role) if facts is None else measured.get("previous_cap")
    policy = offer(role, measured, games, opt_in=opt_in, previous_cap=previous, server=server)
    if facts is None and isinstance(policy.get("cap_pct"), int):
        _LAST_CAP[role] = policy["cap_pct"]
    return policy


def pool_worker(local, power, *, facts=None):
    """An enrolled pool worker is identified by its certificate, independent of CPU model."""
    if facts is None:
        facts = discover(local)
        if facts.get("gpus") and os.name == "nt":
            _read(facts, "gpu_percent", _pool_gpu_percent)
    cap = 50 if power == "light" else 100
    free = _round(facts.get("free_ram_gb"), 2)
    eligible = bool(facts.get("logical_cpus")) and free is not None and free >= DESK_RESERVE_GB
    policy = _base("pool", facts, cap=cap if eligible else 0, enforced=cap if eligible else None,
                   eligible=eligible, mode="idle" if eligible else "pressure", work="allow" if eligible else "drain",
                   status="ok" if eligible else "incomplete", reason=f"{cap}% CPU" if eligible else "low or unknown RAM",
                   pressure="none" if eligible else "ram", unknowns=[], gpu=False, catboost={})
    policy["reserve_gb"] = DESK_RESERVE_GB
    policy["gpu_percent"] = _round(facts.get("gpu_percent"), 1)
    return policy


def _pool_gpu_percent():
    measured = getattr(_pool_gpu_percent, "sample", (0, None))
    now = time.monotonic()
    if now - measured[0] < 30:
        return measured[1]
    query = ("Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine | "
             r"Group-Object -Property { $_.Name -replace '^pid_\d+_', '' } | "
             "ForEach-Object { ($_.Group | Measure-Object -Property UtilizationPercentage -Sum).Sum }")
    try:
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                                capture_output=True, text=True, timeout=3, check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        samples = [float(line) for line in result.stdout.splitlines() if line.strip()]
        load = min(100, max(samples)) if samples else None
    except (OSError, ValueError, subprocess.SubprocessError):
        load = None
    _pool_gpu_percent.sample = (now, load)
    return load


def _pool_ceiling(local, current):
    from tools.worker_farm import controller

    profile, _ = controller.validated(local)
    if not profile or profile["schema"] != controller.POOL_SCHEMA:
        return current
    facts = discover(local)
    cpus = facts.get("logical_cpus") or os.cpu_count() or 1
    cap = max(1, (cpus - POOL_RESERVE_THREADS) * 100 // cpus)
    return {**current, "cap_pct": cap, "enforced_cap_pct": cap}


def pool_lead_training_cores():
    """Reserve coordinator threads only on a configured eight-core legacy profile."""
    logical = os.cpu_count()
    coordinator_hosts = {
        host.strip().casefold().split(".")[0]
        for host in os.environ.get("OTE_WORKER_COORDINATORS", "").split(",")
    }
    if os.name != "nt" or logical != 8 or socket.gethostname().casefold().split(".")[0] not in coordinator_hosts:
        return None
    try:
        if _role_of_cpu(_cpu_name()) == "pool_lead":
            return logical - POOL_RESERVE_THREADS
    except OSError:
        pass
    return None


def training_ceiling(base, desks, name="Worker_local"):
    """Report the local compute ceiling and the workers contributing to this round. Worker_local Training keeps its own ceiling (WORKER_LOCAL_CAP, lower only when free RAM is under
    RAM_RESERVE_GB); the desktops take work in parallel through dispatch (several leases each, runner.room). The reason
    names who is working. name is the coordinator's (the Worker_local in a legacy profile)."""
    working = sorted(r for r, d in (desks or {}).items() if d.get("eligible") and d.get("working"))
    return base, (f"{name} at its ceiling {base}%; desktops take parallel work ({', '.join(working)} working)" if working
                  else f"{name} at its ceiling {base}%; no desktop job running")


@contextmanager
def cap_training_process(local, *, maximum_pct=None, desks=None, said=None, used=None, role="worker_local"):
    """Apply the Worker_local ceiling inside a newly started Training process and its descendants. desks: a callable
    giving the desktops' state; said(cap, reason) is told each change of the ceiling and why; used(pct) is told
    every 10 s the share of all the Worker_local's processors Training's processes used. role is the coordinator's
    enrolled hardware (controller.roles); its server ceiling applies, so an POOL_LEAD coordinator is capped, not refused."""
    name = NAMES.get(role, role)
    import ctypes
    import threading
    from ctypes import wintypes

    if os.name != "nt":
        raise CapError("Windows Job Object is unavailable")
    last = {}

    def policy():
        current = _pool_ceiling(local, snapshot(role, local, server=True))
        if maximum_pct is not None and current["cap_pct"] is not None:
            cap = min(current["cap_pct"], maximum_pct)
            current.update(cap_pct=cap, enforced_cap_pct=cap)
        if desks is not None and current["cap_pct"] is not None:
            try:
                state = desks()
            except Exception:  # noqa: BLE001  unknown desktops: keep the Worker_local's own ceiling
                state = {}
            cap, reason = training_ceiling(current["cap_pct"], state, name)
            current.update(cap_pct=cap, enforced_cap_pct=cap, ceiling_reason=reason)
            if said is not None and last.get("said") != (cap, reason):
                last["said"] = (cap, reason)
                said(cap, reason)
        return current

    current = policy()
    if not isinstance(current["cap_pct"], int):
        raise CapError(f"{name} hardware could not be identified")
    handle = _open_job(current["cap_pct"])
    stop = threading.Event()
    watch = None
    try:
        kernel = _kernel()
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        if _breakaway(handle) is not False or not kernel.AssignProcessToJobObject(handle, kernel.GetCurrentProcess()):
            raise CapError(f"{name} Training job could not be attached ({ctypes.get_last_error()})")

        def watch_pressure():
            cap, spent, then = current["cap_pct"], job_cpu_seconds(handle), time.monotonic()
            while not stop.wait(10):
                if used is not None:
                    now_spent, now = job_cpu_seconds(handle), time.monotonic()
                    if spent is not None and now_spent is not None and now > then:
                        try:
                            used(round(100 * (now_spent - spent) / ((now - then) * (os.cpu_count() or 1)), 1))
                        except Exception:  # noqa: BLE001  a status write never stops the cap watcher
                            pass
                    spent, then = now_spent, now
                want = policy()["cap_pct"]
                if want != cap:
                    try:
                        _set_rate(handle, want)
                        cap = want
                    except CapError:
                        return

        watch = threading.Thread(target=watch_pressure, daemon=True)
        watch.start()
        yield current
    finally:
        stop.set()
        if watch is not None:
            watch.join()
        _close(handle)


def _pinned(command, *, synthetic):
    if not isinstance(command, (list, tuple)) or not command:
        raise CapError("unpinned command")
    exe = Path(str(command[0]))
    if not exe.is_absolute() or exe.name.casefold() not in {"python.exe", "pythonw.exe"}:
        raise CapError("unpinned python")
    if not exe.is_file():
        raise CapError("python executable is missing")
    if synthetic:
        if list(command[1:3]) != ["-I", "-B", "-c"][0:2] or len(command) != 5 or command[3] != "-c":
            raise CapError("unpinned synthetic command")
        match = _SLEEP.fullmatch(str(command[4]))
        if not match:
            raise CapError("unpinned synthetic command")
        return
    if len(command) != 9 or list(command[1:3]) != ["-I", "-B"]:
        raise CapError("unpinned command")
    script = Path(str(command[3]))
    if not script.is_absolute() or script.parts[-3:] != ("tools", "worker_farm", "runner.py"):
        raise CapError("unpinned command")
    if not script.is_file() or command[4] != "execute" or command[5] != "--farm" or command[7] != "--attempt":
        raise CapError("unpinned command")
    farm = Path(str(command[6]))
    if not farm.is_absolute() or any(_FORBIDDEN.search(part) for part in farm.parts) or not _ATTEMPT.fullmatch(str(command[8])):
        raise CapError("unpinned command")


def _check_paths(cwd):
    folder = Path(cwd)
    if not folder.is_absolute() or not folder.is_dir():
        raise CapError("cwd must be an absolute directory")
    if any(_FORBIDDEN.search(part) for part in folder.parts):
        raise CapError("cwd is not a worker path")
    return folder


def _env_block(env):
    if not isinstance(env, dict) or not env:
        raise CapError("refusing to inherit the parent environment")
    rows = []
    for key in sorted(env):
        value = env[key]
        if not isinstance(key, str) or not isinstance(value, str) or "=" in key or "\0" in key or "\0" in value:
            raise CapError("environment is not a plain string map")
        rows.append(f"{key}={value}")
    return "\0".join(rows) + "\0\0"


def spawn_pinned(command_id, cap_pct, *, seconds=1, cwd=None, env=None):
    """Start the one synthetic child. seconds is an int from 0 to 5."""
    if command_id != "sleep" or isinstance(seconds, bool) or not isinstance(seconds, int) or not 0 <= seconds <= SLEEP_MAX_S:
        raise CapError("unpinned synthetic command")
    command = [sys.executable, "-I", "-B", "-c", f"import time; time.sleep({seconds})"]
    return spawn(command, cap_pct, cwd=cwd or os.getcwd(), env=env or _minimal_env(), synthetic=True)


def spawn(command, cap_pct, *, cwd, env, synthetic=False):
    """Pinned child. The runner passes its own execute argv; tests pass sleep through spawn_pinned."""
    _pinned(command, synthetic=synthetic)
    _check_paths(cwd)
    _env_block(env)
    if isinstance(cap_pct, bool) or not isinstance(cap_pct, int) or not 1 <= cap_pct <= 100:
        raise CapError("true 0% is not enforceable; child not started" if cap_pct == 0
                       else "cap must be a whole percent from 1 to 100")
    if os.name != "nt":
        raise CapError("job object is Windows-only; child not started")
    return _capped(list(command), cap_pct, str(cwd), env)


def _minimal_env():
    keep = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT")
    return {key: os.environ[key] for key in keep if os.environ.get(key)}


@contextmanager
def _capped(command, cap_pct, cwd, env):
    _sweep()
    child = _Child(cap_pct)
    job = None
    try:
        job = _open_job(cap_pct)
        child.breakaway = _breakaway(job)
        _launch(child, job, command, cwd, env)
        child._job = job
        job = None
        yield child
    except CapError:
        if job is not None:
            _close(job)
        raise
    finally:
        child.release()


class _Child:
    def __init__(self, cap_pct):
        self.cap_percent = cap_pct
        self.enforced_percent = None
        self.zero_verified = False
        self.status = "incomplete"
        self.work = "run"
        self.reason = ""
        self.in_job = None
        self.capped_before_resume = False
        self.breakaway = None
        self.pid = None
        self.returncode = None
        self.stopped_by_us = False
        self.winerror = None
        self._process = None
        self._thread = None
        self._job = None

    def poll(self):
        return self._wait(0)

    def wait_for(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0:
            raise CapError("wait must be a positive number of seconds")
        return self._wait(int(seconds * 1000))

    def set_cap(self, cap_pct):
        """Change the live hard cap. 0 becomes the 1% floor and stays unverified as zero."""
        if self._job is None:
            raise CapError("no job is open for this child")
        if isinstance(cap_pct, bool) or not isinstance(cap_pct, int) or cap_pct < 0 or cap_pct > 100:
            raise CapError("cap must be a whole percent from 0 to 100")
        target = ENFORCED_FLOOR if cap_pct == 0 else cap_pct
        try:
            _set_rate(self._job, target)
        except CapError:
            self.status = "incomplete"
            self.reason = "new cap was refused; the previous hard cap is unchanged; process not stopped"
            raise
        self.enforced_percent = target
        self.cap_percent = cap_pct
        if cap_pct == 0:
            self.zero_verified = False
            self.status = "incomplete"
            self.work = "drain"
            self.reason = "requested 0%; hard cap left at 1% because true zero is not verified; process not stopped"
        else:
            self.status = "ok"
            self.work = "run"
            self.reason = ""
        return {"cap_pct": cap_pct, "enforced_cap_pct": target, "zero_verified": self.zero_verified,
                "status": self.status, "work": self.work}

    def _wait(self, millis):
        if self.returncode is not None or self._process is None:
            return self.returncode
        import ctypes
        from ctypes import wintypes
        kernel = _kernel()
        if kernel.WaitForSingleObject(self._process, millis) != 0:
            return None
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(self._process, ctypes.byref(code)):
            return None
        if code.value == 259:  # STILL_ACTIVE
            return None
        self.returncode = int(code.value)
        return self.returncode

    def release(self):
        """Close handles only after this child has exited. A live child keeps its own job. It is not stopped."""
        if getattr(self, "_kept", False):
            return
        if self.poll() is None and self._process is not None:
            self.status = "incomplete"
            self.reason = "still running; cap handle kept; process not stopped"
            self._kept = True
            _HELD.append(self)
            return
        self._close_handles()

    def _close_handles(self):
        kernel = _kernel() if os.name == "nt" else None
        for handle in (self._thread, self._process, self._job):
            if handle is not None and kernel is not None:
                kernel.CloseHandle(handle)
        self._thread = self._process = self._job = None


def _sweep():
    for child in list(_HELD):
        if child.poll() is not None:
            child._close_handles()
            _HELD.remove(child)


def _kernel():
    import ctypes
    from ctypes import wintypes
    kernel = getattr(_kernel, "_dll", None)
    if kernel is None:
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel.SetInformationJobObject.restype = wintypes.BOOL
        kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                                     ctypes.POINTER(wintypes.DWORD)]
        kernel.QueryInformationJobObject.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        kernel.IsProcessInJob.restype = wintypes.BOOL
        kernel.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel.ResumeThread.restype = wintypes.DWORD
        kernel.TerminateProcess.argtypes = [wintypes.HANDLE, ctypes.c_uint]
        kernel.TerminateProcess.restype = wintypes.BOOL
        kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p,
                                          wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
                                          ctypes.c_void_p, ctypes.c_void_p]
        kernel.CreateProcessW.restype = wintypes.BOOL
        _kernel._dll = kernel
    return kernel


def _close(handle):
    if handle:
        _kernel().CloseHandle(handle)


def _rate_struct(percent):
    import ctypes
    class CpuRate(ctypes.Structure):
        _fields_ = [("ControlFlags", ctypes.c_uint32), ("CpuRate", ctypes.c_uint32)]
    info = CpuRate(0x1 | 0x4, int(percent) * 100)  # ENABLE | HARD_CAP, percent * 100
    return info


def job_cpu_seconds(job):
    """User + kernel CPU seconds of every process the Job Object ever held (None when Windows refuses)."""
    import ctypes

    class Accounting(ctypes.Structure):   # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [("user", ctypes.c_int64), ("kernel", ctypes.c_int64), ("period_user", ctypes.c_int64),
                    ("period_kernel", ctypes.c_int64), ("faults", ctypes.c_uint32), ("processes", ctypes.c_uint32),
                    ("active", ctypes.c_uint32), ("ended", ctypes.c_uint32)]

    info = Accounting()
    if not _kernel().QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
        return None
    return (info.user + info.kernel) / 1e7


def _set_rate(job, percent):
    import ctypes
    info = _rate_struct(percent)
    kernel = _kernel()
    if not kernel.SetInformationJobObject(job, 15, ctypes.byref(info), ctypes.sizeof(info)):
        raise CapError(f"CPU hard cap was refused (winerror {ctypes.get_last_error()}); child not started")
    seen = _rate_struct(0)
    if not kernel.QueryInformationJobObject(job, 15, ctypes.byref(seen), ctypes.sizeof(seen), None):
        raise CapError(f"CPU hard cap could not be read back (winerror {ctypes.get_last_error()})")
    if seen.ControlFlags & 0x5 != 0x5 or seen.CpuRate != percent * 100:
        raise CapError(f"CPU hard cap read back as {seen.CpuRate}, not {percent * 100}")


def _open_job(percent):
    job = _kernel().CreateJobObjectW(None, None)
    if not job:
        import ctypes
        raise CapError(f"job object was not created (winerror {ctypes.get_last_error()}); child not started")
    try:
        _set_rate(job, percent)
    except CapError:
        _close(job)
        raise
    return job


def _job_basic_limits():
    import ctypes
    from ctypes import wintypes
    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]
    return Basic


def _breakaway(job):
    """True only when the job itself allows a child to escape the cap."""
    import ctypes

    info = _job_basic_limits()()
    if not _kernel().QueryInformationJobObject(job, 2, ctypes.byref(info), ctypes.sizeof(info), None):
        return None
    return bool(info.LimitFlags & (0x800 | 0x01000000))


def _end_suspended(process):
    """Last resort for a process this call created and has not resumed. Success never calls this."""
    if process:
        _kernel().TerminateProcess(process, 1)
        _kernel().CloseHandle(process)


def _launch(child, job, command, cwd, env):
    """Create the child suspended, put it in the job, and only then resume it."""
    import ctypes
    from ctypes import wintypes
    kernel = _kernel()
    class Startup(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                    ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                    ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                    ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                    ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                    ("lpReserved2", ctypes.POINTER(wintypes.BYTE)), ("hStdInput", wintypes.HANDLE),
                    ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]
    class Process(ctypes.Structure):
        _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                    ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]
    startup = Startup()
    startup.cb = ctypes.sizeof(Startup)
    started = Process()
    command_line = ctypes.create_unicode_buffer(subprocess.list2cmdline(command))
    environment = ctypes.create_unicode_buffer(_env_block(env))
    flags = 0x4 | 0x08000000 | 0x00000200 | 0x00000400  # suspended, no window, new group, unicode env
    if not kernel.CreateProcessW(str(command[0]), command_line, None, None, False, flags, ctypes.addressof(environment),
                                cwd, ctypes.byref(startup), ctypes.byref(started)):
        raise CapError(f"child was not created (winerror {ctypes.get_last_error()}); nothing was left running")
    process, thread = started.hProcess, started.hThread
    try:
        if not kernel.AssignProcessToJobObject(job, process):
            raise CapError(f"child could not be capped (winerror {ctypes.get_last_error()}); it was not resumed")
        inside = wintypes.BOOL()
        if not kernel.IsProcessInJob(process, job, ctypes.byref(inside)) or not inside.value:
            raise CapError("child was not in the job before resume; it was not resumed")
        child.in_job = True
        child.capped_before_resume = True
        child.enforced_percent = child.cap_percent
        child.pid = int(started.dwProcessId)
        child.status = "ok"
        if kernel.ResumeThread(thread) == 0xFFFFFFFF:
            raise CapError(f"capped child could not be resumed (winerror {ctypes.get_last_error()})")
    except CapError:
        child.stopped_by_us = True
        _end_suspended(process)
        _close(thread)
        raise
    child._process = process
    child._thread = thread


def discover(local=None):
    """One passive reading. Missing sensors stay missing. This does not start or stop anything."""
    facts = {"cpu_name": None, "logical_cpus": os.cpu_count(), "ram_gb": None, "free_ram_gb": None,
             "cpu_percent": None, "gpu_name": None, "driver_version": None, "gpus": [], "disks": [],
             "input_age_s": None, "fullscreen": None, "game_hits": None, "temperature_available": False}
    if os.name != "nt":
        facts["disks"] = _disks(local)
        return facts
    _read(facts, "cpu_name", _cpu_name)
    try:
        total, free = _memory()
        facts["ram_gb"] = total
        facts["free_ram_gb"] = free
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    _read(facts, "cpu_percent", _cpu_percent)
    try:
        gpus = _gpus()
        facts["gpus"] = gpus
        chosen = _pick_gpu(gpus)
        if chosen:
            facts["gpu_name"] = chosen["name"]
            facts["driver_version"] = chosen.get("driver")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    facts["disks"] = _disks(local)
    _read(facts, "input_age_s", _input_age)
    _read(facts, "fullscreen", _fullscreen)
    _read(facts, "game_hits", _game_hits)
    return facts


def _read(facts, key, fn):
    try:
        facts[key] = fn()
    except (OSError, ValueError, TypeError, AttributeError):
        facts[key] = None


def _cpu_name():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        value, _kind = winreg.QueryValueEx(key, "ProcessorNameString")
    return str(value).strip() or None


def _memory():
    import ctypes
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *((name, ctypes.c_ulonglong) for name in (
                        "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended_free"))]
    status = Status()
    status.length = ctypes.sizeof(Status)
    if not ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("memory unreadable")
    return status.total / 2 ** 30, status.free / 2 ** 30


def _cpu_percent():
    import ctypes
    import time
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    def sample():
        idle, kernel_time, user = (ctypes.c_uint64() for _ in range(3))
        if not kernel.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel_time), ctypes.byref(user)):
            raise OSError("cpu unreadable")
        return idle.value, kernel_time.value + user.value
    first = sample()
    time.sleep(0.05)
    second = sample()
    spent = second[1] - first[1]
    if spent <= 0:
        return None
    return (1 - (second[0] - first[0]) / spent) * 100


def _gpus():
    import winreg
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    found = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
        index = 0
        while True:
            try:
                name = winreg.EnumKey(key, index)
            except OSError:
                break
            index += 1
            if not name.isdigit():
                continue
            try:
                with winreg.OpenKey(key, name) as sub:
                    desc, _kind = winreg.QueryValueEx(sub, "DriverDesc")
                    try:
                        version, _kind = winreg.QueryValueEx(sub, "DriverVersion")
                    except OSError:
                        version = None
            except OSError:
                continue
            if desc:
                found.append({"name": str(desc), "driver": None if version is None else str(version)})
    return found


def _pick_gpu(gpus):
    real = [gpu for gpu in gpus if "basic display" not in gpu["name"].casefold()]
    matched = [gpu for gpu in real if _role_of_gpu(gpu["name"]) in _ROLES]
    if len(matched) == 1:
        return matched[0]
    if len(real) == 1:
        return real[0]
    return None


def _disks(local):
    letters = []
    if local:
        anchor = Path(local).anchor
        if anchor:
            letters.append(anchor)
    for letter in "CDEFGHIJ":
        root = f"{letter}:\\"
        if root not in letters and os.path.exists(root):
            letters.append(root)
    found = []
    for root in letters:
        try:
            usage = shutil.disk_usage(root)
        except OSError:
            continue
        found.append({"path": root, "free_gb": usage.free / 2 ** 30, "total_gb": usage.total / 2 ** 30,
                      "kind": "unknown"})
    return found


def _input_age():
    import ctypes
    from ctypes import wintypes
    class Last(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]
    user = ctypes.WinDLL("user32", use_last_error=True)
    user.GetLastInputInfo.argtypes = [ctypes.POINTER(Last)]
    user.GetLastInputInfo.restype = wintypes.BOOL
    last = Last(ctypes.sizeof(Last), 0)
    if not user.GetLastInputInfo(ctypes.byref(last)):
        raise OSError("input age unreadable")
    return ((ctypes.WinDLL("kernel32").GetTickCount() - last.dwTime) & 0xFFFFFFFF) / 1000


def _fullscreen():
    import ctypes
    state = ctypes.c_int()
    shell = ctypes.WinDLL("shell32", use_last_error=True)
    shell.SHQueryUserNotificationState.argtypes = [ctypes.POINTER(ctypes.c_int)]
    shell.SHQueryUserNotificationState.restype = ctypes.HRESULT
    if shell.SHQueryUserNotificationState(ctypes.byref(state)) != 0:
        return None
    return state.value in (3, 4)  # full-screen D3D or presentation mode; other values are verified not fullscreen


def _game_hits():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    TH32CS_SNAPPROCESS = 0x2
    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32FirstW.restype = wintypes.BOOL
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.restype = wintypes.BOOL
    snap = kernel.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value or not snap:
        raise OSError("process list unreadable")
    known = _game_names(())
    hits = []
    try:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(Entry)
        if not kernel.Process32FirstW(snap, ctypes.byref(entry)):
            raise OSError("process list unreadable")
        while True:
            name = entry.szExeFile.casefold()
            if name in known:
                hits.append(entry.szExeFile)
            if not kernel.Process32NextW(snap, ctypes.byref(entry)):
                break
    finally:
        kernel.CloseHandle(snap)
    return hits
