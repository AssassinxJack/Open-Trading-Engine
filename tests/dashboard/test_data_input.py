"""The inbox: what may move in, what never does, and that a running round never gets a loaded file."""
import hashlib
import io
import json
import os
import threading
import zipfile

import pytest

import auto_train
import runlock
from dashboard import data_input as di, gear_store
from engine.learning import training_store
from engine.market import binance_candles as bc

NOW = 1_797_800_000
MONTH = "2026-10"
START = bc.month_ms(MONTH)
FULL = {"compass_id": "a" * 32, "reason": "code", "frozen_copy": "20261221-000000-aaaaaaaa"}


def candles(n=3, step=86_400_000, start=START, head=True, price="10", vol="5"):
    rows = [f"{start + i * step},{price},11,9,10,{vol},{start + (i + 1) * step - 1},50,7,1,1,0" for i in range(n)]
    return ([di.CANDLE] if head else []) + rows


def packed(stem, lines):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(stem + ".csv", "\n".join(lines) + "\n")
    return out.getvalue()


@pytest.fixture
def desk(tmp_path):
    klines = tmp_path / "data" / "klines"
    (klines / "BTCUSDT" / "1d").mkdir(parents=True)
    (klines / bc.LISTINGS).write_text(json.dumps({"BTCUSDT": [bc.month_ms("2026-07"), 4_133_404_800_000]}), encoding="utf-8")
    (tmp_path / di.INBOX / di.PREMIUM).mkdir(parents=True)
    return di.DataInput(tmp_path)


def drop(desk, name, data, folder="", proof=True):
    """A file in the inbox, with Binance's own checksum file beside it."""
    file = desk.root / di.INBOX / folder / name
    file.write_bytes(data)
    if proof:
        file.with_name(name + ".CHECKSUM").write_text(f"{hashlib.sha256(data).hexdigest()}  {name}\n", encoding="utf-8")
    return file


def inspect(root, name, data, *, premium=False, now=None):
    """Place and check, as the loader does it."""
    spec = di._place(root, name, premium, now)
    file = root / "candidate"
    file.write_bytes(data)
    return spec["target"], di.check(file, spec)


def test_a_good_file_moves_in_once_and_never_over_another(desk):
    name = f"BTCUSDT-1d-{MONTH}.zip"
    good, target = packed(name[:-4], candles()), desk.root / "data/klines/BTCUSDT/1d" / name
    file = drop(desk, name, good)
    assert desk.load("this PC")["said"] == "1 loaded"
    assert target.read_bytes() == good and not file.exists()
    row = gear_store.audit(desk.root)[-1]
    assert (row["new"], row["who"], row["state"]) == (f"{name} · loaded", "this PC", "saved")
    drop(desk, name, good)
    assert desk.load()["said"] == "1 already here" and file.exists()   # Leave the unused copy in place.
    other = packed(name[:-4], candles(4))
    drop(desk, name, other)
    got = desk.load()["files"][0]
    assert got["state"] == "refused" and "never replaced" in got["why"] and target.read_bytes() == good and file.read_bytes() == other
    assert len(gear_store.audit(desk.root)) == 1 and not list((desk.root / di.WAITING).iterdir())
    with pytest.raises(gear_store.Refused, match="no change to undo"):
        gear_store.undo(desk.root, "market_data", who="this PC", local=True)


@pytest.mark.parametrize("name,lines,why", [
    ("BTCUSDT-1d-2026-10.zip", [di.CANDLE.replace("open_time", "time"), *candles()[1:]], "milliseconds"),
    ("BTCUSDT-1d-2026-10.zip", [di.CANDLE, "1,2,3"], "3 columns"),
    ("BTCUSDT-1d-2026-10.zip", candles(3, start=START - 86_400_000), "outside the month"),
    ("BTCUSDT-1d-2026-10.zip", [*candles(), candles()[3]], "repeats a time"),
    ("BTCUSDT-1d-2026-10.zip", [di.CANDLE, *reversed(candles(head=False))], "out of order"),
    ("BTCUSDT-1d-2026-10.zip", candles(price="nan"), "not a number"),
    ("BTCUSDT-1d-2026-10.zip", candles(price="99"), "impossible prices"),
    ("BTCUSDT-1d-2026-10.zip", candles(vol="0"), "premium index file"),
    ("BTCUSDT-1d-2026-10.zip", [di.CANDLE], "no rows"),
    ("BTCUSDT-1h-2026-10.zip", candles(start=START + 60_000), "whole 1h candle"),
    ("BTCUSDT-1d-2026-12.zip", candles(start=bc.month_ms("2026-12")), "not over yet"),
    ("NOPEUSDT-1d-2026-10.zip", candles(), "not a coin this desk knows"),
    ("notes.zip", candles(), "not one this desk knows"),
    ("BTCUSDT-metrics-2026-10-32.zip", candles(), "not a date"),
    ("BTCUSDT-metrics-2026-10.zip", candles(), "per day"),
    ("BTCUSDT-fundingRate-2026-10.zip", ["a,b,c", "1,8,0.1"], "column names"),
    ("BTCUSDT-fundingRate-2026-10.zip", [di.HEADS["fundingRate"], f"{START},8,0.1", f"{START},8,0.1"], "repeats a time"),
    ("BTCUSDT-bookDepth-2026-10-02.zip", [di.HEADS["bookDepth"], "2026-10-02 00:01:00,5,1,1", "2026-10-02 00:00:00,5,1,1"], "out of order"),
    ("BTCUSDT-bookDepth-2026-10-02.zip", [di.HEADS["bookDepth"], "2026-10-02 00:01:00,5,1,1", "2026-10-02 00:01:00,5,1,1"], "repeats a time"),
    ("BTCUSDT-metrics-2026-10-02.zip", [di.METRIC, "2026-10-02 00:00:00,BTCUSDT,many,1,1,1,1,1"], "not a number"),
    ("BTCUSDT-metrics-2026-10-02.zip", [di.METRIC, "2026-10-02 00:00:00,ETHUSDT,1,1,1,1,1,1"], "about ETHUSDT"),
])
def test_a_wrong_file_is_refused_with_its_reason(desk, name, lines, why):
    with pytest.raises(di.Bad, match=why):
        inspect(desk.root, name, packed(name[:-4], lines), now=NOW)


def test_the_other_kinds_find_their_place(desk):
    def place(name, lines, **kw):
        data = packed(name[:-4], lines) if name.endswith(".zip") else "\n".join(lines).encode()
        return inspect(desk.root, name, data, now=NOW, **kw)[0].relative_to(desk.root / "data").as_posix()

    assert place("BTCUSDT-fundingRate-2026-10.zip", [di.HEADS["fundingRate"], f"{START + 3},8,0.0001"]) == "fundingRate/BTCUSDT/BTCUSDT-fundingRate-2026-10.zip"
    # Binance's own metrics files are not in time order, and an order book has twelve rows per time
    assert place("BTCUSDT-metrics-2026-10-02.zip", [di.METRIC, "2026-10-02 00:05:00,BTCUSDT,1,1,1,,\"\",1", "2026-10-02 00:00:00,BTCUSDT,1,1,1,1,1,1"]).startswith("metrics/BTCUSDT/")
    assert place("BTCUSDT-bookDepth-2026-10-02.zip", [di.HEADS["bookDepth"], "2026-10-02 00:00:10,-5,1,1", "2026-10-02 00:00:10,5,1,1"]).startswith("bookDepth/")
    assert place("BTCUSDT-1m-2026-10.zip", [di.CANDLE, f"{START},-0.1,0.1,-0.2,0,0,{START + 59_999},0,12,0,0,0"], premium=True) == "premium/BTCUSDT/1m/BTCUSDT-1m-2026-10.zip"
    assert place("gdelt_hourly_crypto_econ.csv", [",".join(di.OWNER["gdelt_hourly_crypto_econ.csv"][1]), "2026-10-02 13:00,4,1,1,1,1"]) == "news/gdelt_hourly_crypto_econ.csv"
    for name, lines, why in (("whale_hourly_flows.csv", ["hour_utc,net_to_exchange_usd,coin", "2026-10-02 13:00,5,BTC"], "in this order"),
                             ("gdelt_hourly_crypto_econ.csv", [",".join(di.OWNER["gdelt_hourly_crypto_econ.csv"][1]), "2026-10-02 13:00,4,many,1,1,1"], "not a number")):
        with pytest.raises(di.Bad, match=why):
            place(name, lines)
    with pytest.raises(di.Bad, match="candle file"):
        place("BTCUSDT-1m-2026-10.zip", candles(1), premium=True)


def funding_row(at=START + 3):
    return [di.HEADS["fundingRate"], f"{at},8,0.0001"]


def test_a_funding_file_joins_the_existing_history_and_opens_no_second_folder(desk):
    """data/fundingRate wins over data/New folder/fundingRate as soon as it holds one file: it would hide all history."""
    data = desk.root / "data"
    old = data / "New folder" / "fundingRate" / "BTCUSDT" / "BTCUSDT-fundingRate-2026-09.zip"
    old.parent.mkdir(parents=True)
    old.write_bytes(packed(old.stem, funding_row(bc.month_ms("2026-09") + 3)))
    before = di.xi._folder(data, "fundingRate")
    name = "BTCUSDT-fundingRate-2026-10.zip"
    drop(desk, name, packed(name[:-4], funding_row()))
    status(desk.root, state="running")   # and not while it waits either
    desk.load()
    assert di.xi._folder(data, "fundingRate") == before and len(di.xi.funding(data, "BTCUSDT")[0]) == 1
    status(desk.root, state="completed")
    assert desk.place_waiting()["said"] == "1 loaded"
    assert di.xi._folder(data, "fundingRate") == before == data / "New folder" / "fundingRate" and not (data / "fundingRate").exists()
    assert len(di.xi.funding(data, "BTCUSDT")[0]) == 2   # training's own reader sees the old month and the new one


def test_a_folder_dropped_in_the_inbox_cannot_hide_the_history(desk):
    """The inbox lies one folder deeper than any reader looks, and looking at the card changes nothing."""
    data, name = desk.root / "data", "BTCUSDT-fundingRate-2026-10.zip"
    old = data / "New folder" / "fundingRate" / "BTCUSDT"
    old.mkdir(parents=True)
    (old / "BTCUSDT-fundingRate-2026-09.zip").write_bytes(b"")
    (desk.root / di.INBOX / "fundingRate" / "BTCUSDT").mkdir(parents=True)
    drop(desk, name, packed(name[:-4], funding_row()), "fundingRate/BTCUSDT")
    assert di.xi._folder(data, "fundingRate") == old.parent
    assert desk.load()["said"] == "1 loaded" and (old / name).is_file()

    wrong = desk.root / di.INCOMING / "fundingRate" / "BTCUSDT"   # straight in data/incoming: the hazard itself
    wrong.mkdir(parents=True)
    assert di.xi._folder(data, "fundingRate") == wrong.parent
    later = "BTCUSDT-fundingRate-2026-08.zip"
    drop(desk, later, packed(later[:-4], funding_row(bc.month_ms("2026-08") + 3)))
    before = sorted(desk.root.rglob("*"))
    assert desk.view()["shadows"] == ["fundingRate"] and sorted(desk.root.rglob("*")) == before
    assert "Move the folder fundingRate out" in desk.load()["said"] and not list(wrong.iterdir())
    wrong.rmdir(), wrong.parent.rmdir()
    assert desk.load()["said"] == "1 loaded" and (old / later).is_file()


def test_a_file_that_comes_in_at_the_same_moment_is_not_replaced(desk, monkeypatch):
    """Compass writes archives without the download lock; Windows refuses the rename."""
    name = f"BTCUSDT-1d-{MONTH}.zip"
    target, real = desk.root / "data/klines/BTCUSDT/1d" / name, di.gear_store.logged

    def meanwhile(*a, **k):
        target.write_bytes(b"compass")
        return real(*a, **k)

    monkeypatch.setattr(di.gear_store, "logged", meanwhile)
    file = drop(desk, name, packed(name[:-4], candles()))
    assert "at the same moment" in desk.load()["files"][0]["why"]
    assert target.read_bytes() == b"compass" and file.exists() and gear_store.audit(desk.root)[-1]["state"] == "failed"


def test_a_file_without_its_coin_inside_needs_binance_s_checksum(desk):
    """A candle file of another coin under this name looks right in every row."""
    name, metrics = f"BTCUSDT-1d-{MONTH}.zip", "BTCUSDT-metrics-2026-10-02.zip"
    data = packed(name[:-4], candles())
    file = drop(desk, name, data, proof=False)
    beside = file.with_name(name + ".CHECKSUM")
    assert "which coin they are" in desk.load()["files"][0]["why"]
    for text in ("0" * 64 + "  " + name, hashlib.sha256(data).hexdigest() + "  ETHUSDT-1d-2026-10.zip", hashlib.sha256(data).hexdigest(), "x" * 5_000_000):
        beside.write_text(text, encoding="utf-8")
        assert "does not match the checksum" in desk.load()["files"][0]["why"]
    file.unlink(), beside.unlink()
    drop(desk, metrics, packed(metrics[:-4], [di.METRIC, "2026-10-02 00:00:00,BTCUSDT,1,1,1,1,1,1"]), proof=False)   # names its coin itself
    assert desk.load()["said"] == "1 loaded"


def test_a_file_far_too_large_is_refused_before_it_is_read(desk, monkeypatch):
    """Bytes and lines are bounded, packed and unpacked."""
    name = f"BTCUSDT-1d-{MONTH}.zip"
    drop(desk, name, packed(name[:-4], candles()))
    with monkeypatch.context() as small:
        small.setattr(di, "MOST_LINES", 2)
        assert "more than 2 lines" in desk.load()["files"][0]["why"]
        small.setattr(di, "BIG", 250)   # the zip fits, what is in it does not
        assert "inside the zip is far too large" in inspect_error(desk, name, packed(name[:-4], candles(20)))
        small.setattr(di, "BIG", 100)
        small.setattr(di.shutil, "copyfile", lambda *a: pytest.fail("read a file that is too large"))
        assert "far too large" in desk.load()["files"][0]["why"]
    assert desk.load()["said"] == "1 loaded"


def inspect_error(desk, name, data):
    with pytest.raises(di.Bad) as error:
        inspect(desk.root, name, data)
    return str(error.value)


def test_the_locks_are_held_only_for_the_rename(desk, monkeypatch):
    """No round and no download can begin during the last look and the rename, and both can during the check."""
    training, download, seen = auto_train.lock_file(desk.root), desk.root / "state" / "download.lock", {}
    look = lambda: [runlock.is_locked(training), runlock.is_locked(download)]   # noqa: E731
    real_check, real_rename = di.check, os.rename
    monkeypatch.setattr(di, "check", lambda *a: (seen.update(check=look()), real_check(*a))[1])
    monkeypatch.setattr(di.os, "rename", lambda *a: (seen.update(rename=look()), real_rename(*a))[1])
    drop(desk, f"BTCUSDT-1d-{MONTH}.zip", packed(f"BTCUSDT-1d-{MONTH}", candles()))
    assert desk.load()["said"] == "1 loaded" and seen == {"check": [False, False], "rename": [True, True]} and look() == [False, False]


def test_what_cannot_move_in_is_not_checked_again_and_again(desk, monkeypatch):
    """A waiting file whose place was taken meanwhile stays, once checked, until it changes or the user presses."""
    name = f"BTCUSDT-1d-{MONTH}.zip"
    status(desk.root, state="running")
    drop(desk, name, packed(name[:-4], candles()))
    desk.load()
    (desk.root / "data/klines/BTCUSDT/1d" / name).write_bytes(b"another")
    status(desk.root, state="completed")
    assert "never replaced" in desk.place_waiting()["files"][0]["why"]
    monkeypatch.setattr(di, "check", lambda *a: pytest.fail("checked again"))
    assert desk.place_waiting() is None and desk.view()["waiting"] == [name]


def test_a_day_file_says_when_it_counts(desk):
    month = f"BTCUSDT-1d-{MONTH}.zip"   # three days of October: training's own rule says it is not whole
    drop(desk, month, packed(month[:-4], candles()))
    assert "month is not whole" in desk.load()["files"][0]["why"]
    name = "BTCUSDT-1d-2026-12-02.zip"
    drop(desk, name, packed(name[:-4], candles(1, start=bc.month_ms("2026-12") + 86_400_000)))
    got = desk.load()["files"][0]
    assert got["state"] == "loaded" and "1m, 4h and 1d" in got["why"]


def test_a_busy_download_moves_nothing(desk):
    name = f"BTCUSDT-1d-{MONTH}.zip"
    file = drop(desk, name, packed(name[:-4], candles()))
    lock = runlock.acquire(desk.root / "state" / "download.lock")
    try:
        assert "a download is running" in desk.load()["files"][0]["why"]
    finally:
        runlock.release(lock)
    assert file.exists() and not list((desk.root / "data/klines/BTCUSDT/1d").iterdir()) and not gear_store.audit(desk.root)


def status(root, **fields):
    (root / "state").mkdir(exist_ok=True)
    training_store.write_status(auto_train.status_file(root), {"started_s": 1.0, **fields})


def round_inputs(root):
    """Every file a round could list as input, as training's own reader finds it."""
    return [path.name for _, path in bc.files(root / "data" / "klines", "BTCUSDT", "1d")]


@pytest.mark.parametrize("state,resume,held,open_", [
    ("running", FULL, True, True), ("running", FULL, False, True), ("paused", FULL, False, True), ("stopped", FULL, False, True),
    ("deferred", {**FULL, "cohort": {}}, False, True),
    ("deferred", FULL, False, True),   # The same round tries again with the same id, so it counts as open
    ("completed", None, False, False), ("kept", None, False, False), ("kept", None, True, True),
])
def test_a_loaded_file_never_reaches_the_open_round_and_counts_from_the_next(desk, state, resume, held, open_):
    name = f"BTCUSDT-1d-{MONTH}.zip"
    status(desk.root, state=state, **({"resume": resume} if resume else {}))
    lock = runlock.acquire(auto_train.lock_file(desk.root)) if held else None
    try:
        assert (di.round_state(desk.root) != "none") is open_
        drop(desk, name, packed(name[:-4], candles()))
        assert desk.load()["said"] == ("1 checked, waiting for the open round to end" if open_ else "1 loaded")
        assert round_inputs(desk.root) == ([] if open_ else [name])
        view = desk.view()
        assert view["waiting"] == ([name] if open_ else []) and view["round"] == ("none" if not open_ else "waiting" if state == "deferred" else "open")
        assert view["last"]["files"][0]["to"] == ("data/incoming/waiting" if open_ else "data") + "/klines/BTCUSDT/1d"   # the card says where it went
        assert desk.load()["said"] == "The inbox is empty."
        if open_:
            assert desk.place_waiting() is None and round_inputs(desk.root) == []   # the watcher waits too
    finally:
        if lock is not None:
            runlock.release(lock)
    status(desk.root, state="completed")
    desk.place_waiting()
    assert round_inputs(desk.root) == [name] and not [f for f in (desk.root / di.WAITING).rglob("*") if f.is_file()]


def test_a_round_that_cannot_be_read_counts_as_open(desk):
    (desk.root / "state").mkdir()
    auto_train.status_file(desk.root).write_text("{half", encoding="utf-8")
    assert di.round_state(desk.root) == "open"


def test_missing_months_come_from_the_file_names(desk):
    folder = desk.root / "data/klines/BTCUSDT/1d"
    for month in ("2026-08", "2026-11"):
        (folder / f"BTCUSDT-1d-{month}.zip").write_bytes(b"")
    funding = desk.root / "data/fundingRate/BTCUSDT"
    funding.mkdir(parents=True)
    (funding / "BTCUSDT-fundingRate-2026-10.zip").write_bytes(b"")
    metrics = desk.root / "data/metrics/BTCUSDT"
    metrics.mkdir(parents=True)
    for day in range(1, 31):
        if day != 7:
            (metrics / f"BTCUSDT-metrics-2026-11-{day:02d}.zip").write_bytes(b"")
    got = {(g["source"], g.get("sub")): g for g in di.missing(desk.root, now=NOW)}
    assert got["candles", "1d"]["rows"] == [{"coin": "BTCUSDT", "count": 3, "said": "2026-07, 2026-09 to 2026-10"}]   # from its listing month
    assert got["candles", "1m"]["total"] == 5
    assert got["funding", ""]["rows"][0]["said"] == "2026-11" and got["open interest", ""]["total"] == 1
    assert got["premium index", None]["note"] == "the folder is not there"


def test_one_job_at_a_time_and_the_card_shows_it(desk, monkeypatch):
    go = threading.Event()
    monkeypatch.setattr(di, "missing", lambda root: go.wait(5) and [])
    assert desk.start("load") is True
    assert desk.start("load") is False and desk.view()["busy"] == "load"
    go.set()
    for thread in threading.enumerate():
        if thread.name == "data-input":
            thread.join(5)
    assert desk.view()["busy"] is None and desk.view()["missing"] == [] and desk.view()["last"]["said"] == "The inbox is empty."
