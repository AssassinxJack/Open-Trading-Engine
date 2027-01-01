"""The PIN gate by itself: the wait after wrong tries, sessions, and what a restart keeps."""
import json
import threading

import pytest

from dashboard import gear_pin as gp, gear_store as store

PIN, PHONE = "482913", "192.0.2.20"


@pytest.fixture
def clock(monkeypatch):
    now = {"t": 1_800_000_000.0}
    monkeypatch.setattr(gp.time, "time", lambda: now["t"])
    monkeypatch.setattr(gp.time, "monotonic", lambda: now["t"] - 1_799_000_000)
    monkeypatch.setitem(gp.SCRYPT, "n", 2)   # the cost is not what is tested here
    return now


def refuse(code, call, *args):
    with pytest.raises(store.Refused) as error:
        call(*args)
    assert error.value.code == code
    return str(error.value)


def test_the_wait_grows_and_survives_a_restart(tmp_path, clock):
    gp.Gate(tmp_path).set(PIN, "this PC")
    assert [refuse(403, gp.Gate(tmp_path).unlock, "000000", PHONE) for _ in range(4)][-1] == "Wrong PIN. 1 more before a wait."
    assert "Try again after" in refuse(429, gp.Gate(tmp_path).unlock, "000000", PHONE)
    waits = []
    for _ in range(9):
        assert "Too many wrong tries" in refuse(429, gp.Gate(tmp_path).unlock, PIN, PHONE)   # a new process, the right PIN: still wait
        until = json.loads((tmp_path / gp.FILE).read_text())["wait_until_s"]
        waits.append(until - clock["t"])
        clock["t"] = until + 1
        refuse(429, gp.Gate(tmp_path).unlock, "000000", PHONE)   # one guess per wait
    assert waits == [60, 120, 240, 480, 960, 1920, 3600, 3600, 3600]
    clock["t"] -= 10 ** 7   # a clock set back does not lock for ever
    refuse(429, gp.Gate(tmp_path).unlock, PIN, PHONE)
    clock["t"] += 10 ** 7 + 3601
    gate = gp.Gate(tmp_path)
    assert gate.unlock(PIN, PHONE) and gate.status() == {"set": True, "wrong": 0}


def test_a_try_is_counted_before_it_is_compared(tmp_path, clock, monkeypatch):
    """Ending the dashboard during a guess, or a disk that takes no count, gives no free guess."""
    gate = gp.Gate(tmp_path)
    gate.set(PIN, "this PC")
    with monkeypatch.context() as crash:
        crash.setattr(gp.hmac, "compare_digest", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        with pytest.raises(KeyboardInterrupt):
            gate.unlock("000000", PHONE)
    assert gp.Gate(tmp_path).status()["wrong"] == 1
    with monkeypatch.context() as full:
        full.setattr(gp, "atomic_write", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        with pytest.raises(OSError):
            gate.unlock(PIN, PHONE)
    assert not gate._sessions


def test_guesses_at_the_same_time_are_counted_one_by_one(tmp_path, clock):
    gate, codes = gp.Gate(tmp_path), []
    gate.set(PIN, "this PC")

    def guess():
        try:
            gate.unlock("000000", PHONE)
        except store.Refused as error:
            codes.append(error.code)

    threads = [threading.Thread(target=guess) for _ in range(20)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert sorted(codes) == [403] * 4 + [429] * 16 and gate.status()["wrong"] == 5


def test_a_session_ends_by_time_restart_new_pin_and_removal(tmp_path, clock):
    gate = gp.Gate(tmp_path)
    assert gate.set(PIN, "this PC").startswith("The PIN is set")
    first = gate.unlock(PIN, PHONE)
    assert gate.allowed(first, PHONE) and not gate.allowed(first, "192.0.2.66") and not gate.allowed(None, PHONE) and not gate.allowed("", "")
    assert not gp.Gate(tmp_path).allowed(first, PHONE)   # a restart
    clock["t"] += gp.SESSION_S - 1
    assert gate.allowed(first, PHONE)
    clock["t"] += 1
    assert not gate.allowed(first, PHONE)
    second = gate.unlock(PIN, PHONE)
    assert first not in gate._sessions and second != first
    assert gate.set("739155", "this PC").startswith("The PIN is changed") and not gate.allowed(second, PHONE)
    refuse(403, gate.unlock, PIN, PHONE)
    third = gate.unlock("739155", PHONE)
    gate.remove("this PC")
    assert not gate.allowed(third, PHONE) and refuse(403, gate.unlock, "739155", PHONE) == gp.NO_PIN and refuse(409, gate.remove, "this PC") == "No PIN is set."
    assert [r["new"] for r in store.audit(tmp_path)] == ["set", "changed", "removed"] and not (tmp_path / gp.FILE).exists()


def test_only_a_salted_slow_hash_is_kept(tmp_path):
    seen = []
    for name in ("a", "b"):
        gp.Gate(tmp_path / name).set(PIN, "this PC")
        seen.append(json.loads((tmp_path / name / gp.FILE).read_text()))
    assert seen[0]["hash"] != seen[1]["hash"] and set(seen[0]) == {"salt", "hash", "wrong", "wait_until_s"} and PIN not in json.dumps(seen)
    assert gp.SCRYPT["n"] >= 2 ** 15 and gp.SCRYPT["r"] == 8


@pytest.mark.parametrize("text", ["{half", "[]", '{"salt": "zz", "hash": "00", "wrong": 0, "wait_until_s": 0}', '{"salt": "00", "hash": "00"}'])
def test_a_damaged_file_refuses_and_a_new_pin_repairs_it(tmp_path, clock, text):
    (tmp_path / "state").mkdir()
    (tmp_path / gp.FILE).write_text(text, encoding="utf-8")
    gate = gp.Gate(tmp_path)
    assert "cannot be read" in refuse(409, gate.unlock, PIN, PHONE) and gate.status()["set"] is False
    gate.set(PIN, "this PC")
    assert gate.unlock(PIN, PHONE)
