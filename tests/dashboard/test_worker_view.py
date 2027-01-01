"""One worker list: a worker "works" only on a live lease or a fresh heartbeat that counts one."""
import pytest

from dashboard.worker_view import worker_rows

NOW = 1_000_000.0


def rows(device, *, machine=None, enabled=True, held=False):
    farm = {"coordinator": "pool_lead", "heartbeat_ttl_s": 30, "worker_display": {"worker_peer": {"name": "Big Worker_peer", "icon": "laptop"}},
            "machines": [{"role": "pool_lead", "idle_reason": "no Training work waiting"}, {"role": "worker_peer", "idle_reason": "no parts now", **(machine or {})}],
            "pool": {"enabled": enabled, "devices": [{"role": "worker_peer", "status": "approved", "host": "WORKER_PEER-1", **device}, {"role": "new", "status": "pending"}]}}
    return worker_rows(farm, training_held=held, step="replay", now=NOW)


@pytest.mark.parametrize("device,enabled,activity,basis,link", [
    ({"last_contact_s": NOW - 5, "running": 2, "work": ["booster_fit"]}, True, "working", "lease", "online"),
    ({"last_contact_s": NOW - 5, "running": 0}, True, "idle", "heartbeat", "online"),
    ({"last_contact_s": NOW - 5, "running": 0}, False, "paused", "heartbeat", "online"),
    ({"last_contact_s": NOW - 5, "running": 0, "mode": "draining", "reason": "draining"}, True, "paused", "heartbeat", "online"),
    ({"last_contact_s": NOW - 5, "running": 0, "eligible": False, "reason": "game mode"}, True, "unavailable", "heartbeat", "online"),
    ({"last_contact_s": NOW - 90, "running": 2}, True, "unavailable", "none", "stale"),   # a lease alone does not prove an unseen PC works
    ({"last_contact_s": NOW - 9000, "running": 0}, True, "unavailable", "none", "offline"),
    ({"running": 0}, True, "unavailable", "none", "unseen"),
])
def test_what_a_worker_does_is_never_more_than_was_seen(device, enabled, activity, basis, link):
    own, worker_peer = rows(device, enabled=enabled)
    assert (worker_peer["activity"], worker_peer["basis"], worker_peer["link"], worker_peer["name"], worker_peer["icon"]) == (activity, basis, link, "Big Worker_peer", "laptop")
    assert worker_peer["link_age_s"] == (NOW - device["last_contact_s"] if "last_contact_s" in device else None) and own["link_age_s"] == 0
    assert bool(worker_peer["task"]) == (activity == "working") and bool(worker_peer["why"]) != (activity == "working")


def test_the_coordinator_works_only_while_the_training_process_lives():
    assert [(r["activity"], r["task"]) for r in (rows({}, held=True)[0], rows({}, held=False)[0])] == [("coordinator", "replay"), ("idle", None)]
    farm = {"coordinator": "worker_local", "machines": [{"role": "worker_local"}, {"role": "worker-three", "state": "unenrolled"},
                                                 {"role": "worker_peer", "heartbeat_s": NOW - 1, "running_leases": 1}]}
    assert [(r["id"], r["activity"], r["basis"]) for r in worker_rows(farm, training_held=False, now=NOW)] == [
        ("worker_local", "idle", "process"), ("worker-three", "unavailable", "none"), ("worker_peer", "working", "heartbeat")]


def test_paused_pool_retains_a_fresh_finishing_lease_and_dates_stale_activity():
    farm = {"coordinator": "worker_local", "machines": [{"role": "worker_local", "task": "old replay"}],
            "pool": {"enabled": True, "devices": [
                {"role": "worker_peer", "status": "approved", "mode": "paused", "last_contact_s": NOW - 2,
                 "running": 1, "current_units": 1, "work": ["outcomes"]},
                {"role": "worker-three", "status": "approved", "last_contact_s": NOW - 3, "running": 0, "current_units": 0},
                {"role": "pool_lead", "status": "approved", "last_contact_s": NOW - 90, "running": 2, "current_units": 2}]}}
    coordinator, finishing, idle, stale = worker_rows(farm, training_held=False, now=NOW)
    assert (coordinator["activity"], coordinator["task"]) == ("idle", None)
    assert (finishing["activity"], finishing["units"], finishing["current_units"]) == ("finishing", 1, 1)
    assert (idle["activity"], idle["units"], idle["current_units"]) == ("idle", 0, 0)
    assert (stale["activity"], stale["units"], stale["current_units"], stale["contact_s"]) == ("unavailable", None, None, NOW-90)


def test_an_idle_worker_says_the_rounds_reason_before_the_technical_one():
    why = "Older version than this round, so no work. Updates after this round."
    assert rows({"last_contact_s": NOW - 5, "running": 0, "why": why}, held=True)[1]["why"] == why
