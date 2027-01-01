"""The dashboard's settings: what may change, what never leaves, and what training must not see."""
import json
import os
from pathlib import Path
import sys

import pytest

import auto_train
import config
import runlock
from dashboard import data, gear_store as store
from tools import paths

ROOT = Path(__file__).resolve().parents[2]
CANARY = "canary-Zq81-secret-value"


@pytest.fixture(autouse=True)
def own_constants():
    """A saved limit is set in this process; every test hands the code's own values back."""
    yield
    for row in store.ROWS.values():
        if "constant" in row:
            store._set_constant(row["constant"], row["default"])


KEY = {"api_key": CANARY, "secret_key": CANARY + "s", "passphrase": CANARY + "p"}


@pytest.fixture(autouse=True)
def configure_keys_is_closed(monkeypatch, request):
    if "real_window" not in request.keywords:
        monkeypatch.setattr(store, "configure_open", lambda: False)


def change(root, card, key, value=None, local=True, who="this PC"):
    return store.change(root, card, key, value, who=who, local=local)


def refused(code, *args, **kw):
    with pytest.raises(store.Refused) as error:
        change(*args, **kw)
    assert error.value.code == code
    return str(error.value)


def test_every_row_says_where_it_lives_and_a_locked_row_cannot_be_written(tmp_path):
    for (card, key), row in store.ROWS.items():
        assert row["where"] and row["mark"] in ("safe", "restart", "not_now", "saved") and any(card in c for c in store.CARDS.values())
        assert row["type"] not in ("int", "number") or row["min"] <= row["default"] <= row["max"], key
        if row["mark"] == "not_now":
            refused(403, tmp_path, card, key, 1)
    locked = {key.split(".")[0] for (_, key), row in store.ROWS.items() if row["mark"] == "not_now"}
    assert {"risk", "analyst", "executor", "sizing", "exit_rule"} <= locked
    assert not any(tmp_path.rglob("*.json*"))


@pytest.mark.parametrize("card,key,value,words", [
    ("engine_map", "poll_s", 1, "from 2 to 120"), ("engine_map", "poll_s", 2.5, "whole number"), ("engine_map", "poll_s", True, "whole number"),
    ("market_regime", "wild_at", float("nan"), "0.1 to 10"), ("training_device", "device", "tpu", "CPU, GPU, CPU & GPU"),
    ("market_downloads", "daily", "yes", "on or off"), ("forecast", "models.demo.timesfm", "observe", "Unknown setting"),
    ("market_data", "okx.base_url", "https://evil.example/okx.com", "okx.com"), ("market_data", "okx.base_url", "https://okx.com.evil.example", "okx.com"),
    ("market_data", "okx.base_url", "https://x@eea.okx.com", "okx.com"), ("market_data", "okx.base_url", "http://eea.okx.com", "okx.com"),
    ("market_data", "sentiment.api_key", "two words", "without spaces"), ("market_data", "okx.key", {"api_key": "a", "secret_key": "b"}, "all three parts"),
    ("market_data", "okx.key", {**KEY, "secret_key": "two words"}, "Secret key: paste the whole key"), ("market_data", "runtime.ws_public_url.demo", "wss://wseea.okx.com", "saved Live model"), ("nowhere", "x", 1, "Unknown setting"), (["a"], {}, 1, "Unknown setting"),
])
def test_a_wrong_value_is_refused_in_plain_words(tmp_path, card, key, value, words):
    message = refused(403 if str(key).startswith("runtime") else 400, tmp_path, card, key, value)
    assert words in message and "two words" not in message
    assert not any(tmp_path.rglob("*.json*"))


def test_a_change_is_saved_used_audited_undone_and_reset(tmp_path):
    before = data.WILD_AT
    assert "next refresh" in change(tmp_path, "market_regime", "wild_at", 2.0)
    assert data.WILD_AT == 2.0 and store.value(tmp_path, "market_regime", "wild_at") == 2.0
    change(tmp_path, "market_regime", "wild_at", 3.0)
    assert store.undo(tmp_path, None, who="this PC", local=True).endswith("previous value.")
    assert data.WILD_AT == 2.0
    store.undo(tmp_path, "market_regime", who="this PC", local=True)
    assert data.WILD_AT == before and store.overlay(tmp_path) == {}
    with pytest.raises(store.Refused, match="no change to undo"):
        store.undo(tmp_path, None, who="this PC", local=True)
    change(tmp_path, "market_data", "month_old_s", 86_400 * 40)
    assert data.FRESH_S["month"] == 86_400 * 40
    change(tmp_path, "market_data", "month_old_s")   # reset
    assert data.FRESH_S["month"] == 35 * 86_400
    rows = store.audit(tmp_path)
    assert [(r["old"], r["new"], "undo_of" in r) for r in rows] == [
        (None, 2.0, False), (2.0, 3.0, False), (3.0, 2.0, True), (2.0, None, True), (None, 86_400 * 40, False), (86_400 * 40, None, False)]
    assert all(r["who"] == "this PC" and r["ts_ms"] and r["card"] and r["key"] for r in rows)


def test_undo_refuses_a_setting_changed_elsewhere_since(tmp_path):
    change(tmp_path, "experience", "trades.sync_s", 60)
    (tmp_path / "settings.json").write_text('{"trades": {"sync_s": 90}}', encoding="utf-8")
    with pytest.raises(store.Refused, match="changed somewhere else"):
        store.undo(tmp_path, None, who="this PC", local=True)
    assert config.load_settings(tmp_path / "settings.json", use_env=False)["trades"]["sync_s"] == 90


def test_a_key_is_written_and_never_comes_back(tmp_path, capsys):
    (tmp_path / "settings.json").write_text(json.dumps({"okx": {"api_key": "YOUR_KEY", "base_url": "https://eea.okx.com"}, "own": {"kept": 1}}), encoding="utf-8")
    change(tmp_path, "market_data", "okx.key", KEY)
    change(tmp_path, "market_data", "sentiment.api_key", CANARY + "2")
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert saved == {"okx": {**KEY, "base_url": "https://eea.okx.com"}, "own": {"kept": 1}, "sentiment": {"api_key": CANARY + "2"}}   # those fields only
    shown = {r["key"]: r for r in store.view(tmp_path, "market_data", local=True)}
    assert shown["okx.key"]["set"] is True and shown["okx_live.key"]["set"] is False and shown["sentiment.api_key"]["set"] is True
    assert not {"value", "default"} & (shown["okx.key"].keys() | shown["sentiment.api_key"].keys())
    with pytest.raises(store.Refused) as error:
        store.undo(tmp_path, None, who="this PC", local=True)
    change(tmp_path, "market_data", "okx.key")   # clear
    assert json.loads((tmp_path / "settings.json").read_text(encoding="utf-8")) == {"okx": {"base_url": "https://eea.okx.com"}, "own": {"kept": 1}, "sentiment": {"api_key": CANARY + "2"}}
    everything = json.dumps([store.view(tmp_path, None, local=True), store.for_browser(tmp_path), store.audit(tmp_path)]) + str(error.value) + "".join(capsys.readouterr())
    assert "canary" not in everything and [r["new"] for r in store.audit(tmp_path)] == ["set", "set", "cleared"]
    assert not list(tmp_path.glob("*.new"))
    (tmp_path / "settings.json").write_text('{"okx": {"api_key": "a"}}', encoding="utf-8")
    assert {r["key"]: r for r in store.view(tmp_path, "market_data", local=True)}["okx.key"]["incomplete"] is True


def test_live_changes_only_while_live_is_stopped_and_only_on_this_pc(tmp_path):
    lock = runlock.acquire(runlock.lock_path("live", tmp_path))
    try:
        assert "Stop Live first" in refused(409, tmp_path, "market_data", "okx_live.key", KEY)
        change(tmp_path, "market_data", "okx.key", KEY)   # Demo's own key is not held up by Live
    finally:
        runlock.release(lock)
    assert "not encrypted" in refused(403, tmp_path, "market_data", "okx_live.key", KEY, local=False)
    for key in ("okx.key", "sentiment.api_key", "okx.base_url", "okx_live.base_url"):
        refused(403, tmp_path, "market_data", key, "x", local=False)
    refused(403, tmp_path, "experience", "trades.sync_s", 60, local=False)
    assert "only you start Live" in change(tmp_path, "market_data", "okx_live.key", KEY)
    assert "next refresh" in change(tmp_path, "attention", "worker_silent_s", 600, local=False, who="192.0.2.20")
    assert store.audit(tmp_path)[-1]["who"] == "192.0.2.20"


@pytest.mark.parametrize("name,args", [("settings.json", ("market_data", "okx.key", KEY)), ("state/dashboard_settings.json", ("step_times", "shown", 3))])
def test_a_damaged_file_is_never_written_over(tmp_path, name, args):
    file = tmp_path / name
    file.parent.mkdir(exist_ok=True)
    file.write_text("{half", encoding="utf-8")
    refused(409, tmp_path, *args)
    assert file.read_text(encoding="utf-8") == "{half" and [r["state"] for r in store.audit(tmp_path)] == ["failed"]


def test_the_demo_model_modes_are_gone_and_what_is_saved_stays(tmp_path):
    """Today's Demo does not read them . The panel, the API and undo leave settings.json as it is."""
    text = '{"models": {"demo": {"lightgbm": "assist"}}}'
    (tmp_path / "settings.json").write_text(text, encoding="utf-8")
    assert not [key for _, key in store.ROWS if key.startswith("models.demo")]
    for card, model in (("forecast", "timesfm"), ("prediction", "lightgbm")):
        assert refused(400, tmp_path, card, f"models.demo.{model}", "off") == "Unknown setting."
        assert refused(400, tmp_path, card, f"models.demo.{model}") == "Unknown setting."
    assert (tmp_path / "settings.json").read_text(encoding="utf-8") == text and not store.audit(tmp_path)


def approval(root):
    from tools import live_models

    got = live_models.profile(config.apply_env(config.load_settings(root / "settings.json", use_env=False), "live"))
    return got["fingerprint"], got["compass_fingerprint"]


def test_no_change_here_touches_the_approval_of_the_saved_live_model(tmp_path):
    """Live refuses its next start when anything in that profile differs from what the user approved."""
    (tmp_path / "settings.json").write_text('{"risk": {"max_positions": 2}, "models": {"demo": {"timesfm": "off"}}}', encoding="utf-8")
    before, tried = approval(tmp_path), 0
    values = {"keys": lambda r: KEY, "secret": lambda r: CANARY, "url": lambda r: r["scheme"] + "://www.okx.com/x", "int": lambda r: r["max"], "number": lambda r: r["max"],
              "bool": lambda r: not r["default"], "choice": lambda r: r["choices"][-1][0]}
    for (card, key), row in store.ROWS.items():
        if row["mark"] != "not_now":
            change(tmp_path, card, key, values[row["type"]](row))
            assert approval(tmp_path) == before, key
            tried += 1
    assert tried > 15
    (tmp_path / "settings.json").write_text('{"runtime": {"ws_public_url": {"demo": "wss://x.okx.com"}}}', encoding="utf-8")
    assert approval(tmp_path) != before   # the test sees a change that does count


def test_live_cannot_start_between_the_check_and_the_write(tmp_path, monkeypatch):
    """The write holds Live's own lock; a fresh Start counts before the bot has its lock; the three parts are one write."""
    lock, real, seen = runlock.lock_path("live", tmp_path), store._replace, []

    def during(file, text, before):
        seen.append((runlock.acquire(lock), json.loads(text)["okx_live"].keys() >= KEY.keys()))
        real(file, text, before)

    monkeypatch.setattr(store, "_replace", during)
    change(tmp_path, "market_data", "okx_live.key", KEY)
    assert seen == [(None, True)] and not runlock.is_locked(lock)   # Live could not have come up, and can again now
    note = lock.with_name("live_run.json")
    note.write_text(json.dumps({"started_ms": int(store.time.time() * 1000) - 5000, "stop_ms": None}), encoding="utf-8")
    assert "running or starting" in refused(409, tmp_path, "market_data", "okx_live.key", KEY)
    note.write_text(json.dumps({"started_ms": int(store.time.time() * 1000) - 5000, "stop_ms": 1}), encoding="utf-8")
    change(tmp_path, "market_data", "okx_live.key", KEY)
    real_look = store.live_running   # Live takes its lock right after the first look
    monkeypatch.setattr(store, "live_running", lambda root: (real_look(root), seen.append(runlock.acquire(lock)))[0])
    assert "running or starting" in refused(409, tmp_path, "market_data", "okx_live.key", KEY)
    runlock.release(seen[-1])


def test_another_program_never_loses_what_it_saved(tmp_path, monkeypatch):
    """A file that changed after it was read is left alone, and an open Configure OKX Keys refuses."""
    file = tmp_path / "settings.json"
    file.write_text('{"exit_rule": {"live": "vast"}}', encoding="utf-8")
    real = store._same_access

    def meanwhile(source, draft):
        real(source, draft)
        file.write_text('{"exit_rule": {"live": "auto_bodem"}}', encoding="utf-8")

    monkeypatch.setattr(store, "_same_access", meanwhile)
    assert "changed by another program" in refused(409, tmp_path, "market_data", "okx.key", KEY)
    assert json.loads(file.read_text(encoding="utf-8")) == {"exit_rule": {"live": "auto_bodem"}} and not list(tmp_path.glob("*.new"))
    monkeypatch.setattr(store, "configure_open", lambda: True)
    assert "Close it first" in refused(409, tmp_path, "market_data", "okx.key", KEY)
    change(tmp_path, "step_times", "shown", 3)   # what is not in settings.json does not wait for it


def test_the_log_tells_saved_from_failed_and_from_not_confirmed(tmp_path, monkeypatch):
    with monkeypatch.context() as disk:
        disk.setattr(store, "atomic_write", lambda *a: (_ for _ in ()).throw(OSError(28, "full")))
        with pytest.raises(OSError):
            change(tmp_path, "step_times", "shown", 3)
    with monkeypatch.context() as stopped:   # the dashboard ends right after the change
        real = store.append_jsonl
        calls = []
        stopped.setattr(store, "append_jsonl", lambda *a, **k: (calls.append(1), real(*a, **k) if len(calls) == 1 else (_ for _ in ()).throw(OSError()))[1])
        change(tmp_path, "step_times", "shown", 4)
    change(tmp_path, "step_times", "shown", 5)
    assert [(r["new"], r["state"]) for r in store.audit(tmp_path)] == [(3, "failed"), (4, "not confirmed"), (5, "saved")]
    store.undo(tmp_path, None, who="this PC", local=True)
    store.undo(tmp_path, None, who="this PC", local=True)   # the unconfirmed one did happen: its value is there
    assert store.overlay(tmp_path) == {}
    with pytest.raises(store.Refused, match="no change to undo"):
        store.undo(tmp_path, None, who="this PC", local=True)
    with monkeypatch.context() as unwritable:   # no log line, no change
        unwritable.setattr(store, "append_jsonl", lambda *a, **k: (_ for _ in ()).throw(OSError()))
        with pytest.raises(OSError):
            change(tmp_path, "step_times", "shown", 6)
    assert store.overlay(tmp_path) == {}


def test_training_sees_none_of_it(tmp_path, monkeypatch):
    """The device choice, the display limits and every restart row leave the round's fingerprint and settings as they were."""
    file = tmp_path / "settings.json"
    file.write_text('{"risk": {"max_positions": 2}}', encoding="utf-8")
    seen = lambda: (auto_train.fingerprint(ROOT, settings_root=tmp_path), {k: v for k, v in config.load_settings(file, use_env=False).items()   # noqa: E731
                                                                          if k in ("risk", "analyst", "exit_rule", "executor", "sizing")})
    before = seen()
    values = {"choice": lambda r: r["choices"][-1][0], "bool": lambda r: not r["default"], "int": lambda r: r["max"], "number": lambda r: r["max"],
              "secret": lambda r: CANARY, "keys": lambda r: KEY, "url": lambda r: r["scheme"] + "://www.okx.com/x"}
    for (card, key), row in store.ROWS.items():
        if row["mark"] != "not_now":
            change(tmp_path, card, key, values[row["type"]](row))
    assert seen() == before
    readers = [p for folder in ("engine", "workers", "tools") for p in (ROOT / folder).rglob("*.py")] + list(ROOT.glob("*.py"))
    assert not [p.name for p in readers if "dashboard_settings" in p.read_text(encoding="utf-8") or "gear_store" in p.read_text(encoding="utf-8")]


def test_display_choices_are_checked_and_a_card_with_controls_never_hides(tmp_path):
    change(tmp_path, "display", "demo.overview", {"title": "My money", "fields": ["Leverage", "Mark price"], "hidden": ["Bid / Ask"], "labels": {"Leverage": "Hefboom"}})
    change(tmp_path, "display", "training.order", ["rounds", "champion"])
    assert store.for_browser(tmp_path)["display"]["demo.overview"]["title"] == "My money"
    for key, value in (("demo.scoreboard", {"show": False}), ("training.data_status", {"show": False}), ("demo.risk", {"show": False}), ("demo.overview", {"title": "<b>x"}), ("demo.overview", {"color": 1}),
                       ("demo.order", ["overview"]), ("demo.order", ["ready", "ready"]), ("moon.overview", {}), ("demo.nothing", {})):
        refused(400, tmp_path, "display", key, value)
    store.undo(tmp_path, None, who="this PC", local=True)
    assert "training.order" not in store.for_browser(tmp_path)["display"]


