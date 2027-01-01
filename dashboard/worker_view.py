"""One read-only list of the workers for every page, made from what training_workers already read.

Row: id, name, icon, host, release, link (online, stale, offline, unseen), contact_s, link_age_s, activity (coordinator, working,
idle, paused, unavailable), task, why, basis (lease, heartbeat, process, none), cpu, ram_gb (free), gpu, updated_s.
A worker needs fresh contact and a lease or heartbeat that counts one. A lease can still be open when dispatch pauses.
The coordinator's work requires a confirmed writer. The other rows describe the last contact and what it establishes.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

TTL_S = 30   # a contact older than this is stale (the farm's own heartbeat_ttl_s when it gives one)


def _num(value: Any) -> Optional[float]:
    return value if type(value) in (int, float) and value == value else None


def _row(role: str, name: Dict[str, str], machine: Dict[str, Any], now: float, **more: Any) -> Dict[str, Any]:
    host, contact = machine.get("host"), more.get("contact_s")
    return {"id": role, "name": name.get("name") or host or machine.get("name") or role, "icon": name.get("icon") or "desktop",
            "host": host, "release": machine.get("release"), "task": None, "cpu": _num(machine.get("cpu_percent", machine.get("cpu_share_pct"))),
            "ram_gb": _num(machine.get("free_ram_gb")), "gpu": _num(machine.get("gpu_percent")), "updated_s": now,
            "link_age_s": None if contact is None else max(0, round(now - contact)), **more}


def _peer(role: str, name, machine: Dict[str, Any], farm: Dict[str, Any], now: float) -> Dict[str, Any]:
    contact = _num(machine.get("last_contact_s", machine.get("heartbeat_s")))
    age = None if not contact else now - contact
    link = ("unseen" if age is None else "online" if -5 <= age < (farm.get("heartbeat_ttl_s") or TTL_S)
            else "offline" if age > 600 or machine.get("connection") == "offline" else "stale")
    leased = machine.get("running") if "running" in machine else None   # live leases, counted by the coordinator
    legacy = next((h for stage in farm.get("stages", ()) if stage.get("current") and not stage.get("finished")
                   for h in stage.get("hosts", ()) if h.get("role") == role and h.get("basis") == "active lease"), None)
    beating = machine.get("running_leases") if link == "online" else None
    reason = machine.get("reason") or machine.get("policy_reason")   # its own word on taking work, not why it has none
    paused = machine.get("mode") in ("paused", "draining") or machine.get("state") == "paused" or machine.get("idle_kind") == "paused"
    pool = farm.get("pool") or {}
    if link != "online":   # what an unreachable PC does is not known, whatever its last word was
        activity, basis = "unavailable", "none"
        why = {"unseen": "It has not reported to this coordinator.", "stale": "Its last heartbeat is too old to say what it does now.",
               "offline": "It does not answer."}[link] + (f" It still holds {leased} leased part{'s' * (leased != 1)}." if leased else "")
    elif leased or beating or legacy:
        activity, basis, why = "working", "lease" if leased or legacy else "heartbeat", None
        if (leased or legacy) and (paused or pool.get("enabled") is False or machine.get("current_units") == 0):
            activity, why = "finishing", "A live lease is still open."
    elif pool.get("enabled") is False:
        activity, basis, why = "paused", "heartbeat", "Workers are paused."
    elif paused:
        activity, basis, why = "paused", "heartbeat", reason or "This worker is paused."
    elif machine.get("eligible") is False:
        activity, basis, why = "unavailable", "heartbeat", reason or "It says it cannot take work now."
    else:
        activity, basis, why = "idle", "heartbeat", machine.get("why") or machine.get("idle_reason") or "No work is assigned to it."
    kinds = machine.get("work") or []
    count = leased or beating or 0
    task = (legacy or {}).get("task") or ", ".join(str(k).replace("_", " ") for k in kinds) or (
        f"{count} part{'s' * (count != 1)}" if count else "Active lease")
    return _row(role, name, machine, now, link=link, contact_s=contact, activity=activity, basis=basis, why=why,
                task=task if activity in ("working", "finishing") else None, units=leased if link == "online" else None,
                current_units=machine.get("current_units") if link == "online" else None, enrolled=True)


def worker_rows(farm: Dict[str, Any], *, training_held: bool, training_known: bool = True,
                step: Optional[str] = None, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """farm: training_workers's view. training_held: the training process holds its lock now. step: its current step."""
    now = time.time() if now is None else now
    names, machines = farm.get("worker_display") or {}, {m["role"]: m for m in farm.get("machines") or () if m.get("role")}
    own, rows = farm.get("coordinator"), []
    if own:
        mine = machines.get(own) or {}
        rows.append(_row(own, names.get(own) or {}, mine, now, link="online", contact_s=now, basis="process",
                         activity="coordinator" if training_held else "idle" if training_known else "unavailable",
                         task=step if training_held else None, enrolled=True,
                         why=None if training_held else "No current Training writer confirmed." if training_known
                         else "Checkpoint could not be verified."))
    if farm.get("pool"):
        peers = {d["role"]: {**machines.get(d["role"], {}), **d} for d in farm["pool"].get("devices") or ()
                 if d.get("role") and d.get("role") != own and d.get("status") == "approved"}
    else:
        peers = {role: machine for role, machine in machines.items() if role != own}
    for role, machine in peers.items():
        if machine.get("state") == "unenrolled":
            rows.append(_row(role, names.get(role) or {}, machine, now, link="unseen", contact_s=None, activity="unavailable",
                             basis="none", why="It is not enrolled.", enrolled=False))
        else:
            rows.append(_peer(role, names.get(role) or {}, machine, farm, now))
    return rows
