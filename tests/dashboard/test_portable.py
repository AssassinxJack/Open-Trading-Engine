from copy import deepcopy
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from dashboard import gear_store as gear, settings_transfer as portable, strategy_manager
from dashboard import live_view
from dashboard.server import BotControl, make_server
from engine.learning import strategy_choices as choices


def test_portable_export_and_import(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    markers = ["FAKEKEY_secret", "Fake Person", "C:/private/folder", "192.0.2.31", "test-account"]
    (source / "state").mkdir(parents=True)
    (source / "settings.json").write_text(json.dumps({"okx": dict(zip(
        ("api_key", "secret_key", "passphrase", "base_url", "account"), markers))}))
    gear.write_overlay(source, {"engine_map": {"poll_s": 33},
                                "display": {"demo.recent_activity": {"title": markers[1], "show": False}}})
    choices.save(source, {"breakout": {"training": False, "demo": True, "title": markers[2],
                                       "parameters": {"min_range_bps": 3, "max_range_bps": None, "min_dollar_volume": 0}}})
    choices.save(target, {"breakout": {"demo": False, "title": "local name"}})
    profile = portable.export(source)
    raw = json.dumps(profile)
    assert all(v not in raw for v in markers)
    assert profile["strategies"]["breakout"]["training"] is False
    assert "demo" not in profile["strategies"]["breakout"]

    checked = portable.transfer(target, {"profile": profile}, "test")
    assert ["Refresh Home every", 3, 33] in checked["changes"]
    assert gear.value(target, "engine_map", "poll_s") == 3
    assert choices.load(target)["breakout"].get("training") is None
    with pytest.raises(gear.Refused, match="since the preview"):
        portable.transfer(target, {"profile": profile, "preview": "wrong"}, "test")

    portable.transfer(target, {"profile": profile, "preview": checked["preview"]}, "test")
    assert gear.value(target, "engine_map", "poll_s") == 33
    assert choices.load(target)["breakout"] == {**profile["strategies"]["breakout"], "demo": False, "title": "local name"}
    assert portable.transfer(target, {"profile": profile}, "test")["changes"] == []
    assert not (target / "settings.json").exists()


@pytest.mark.parametrize("kind,match", [
    ("poll", "whole number"), ("nan", "whole number"), ("risk", "nonportable"),
    ("parameter", "number from 0"), ("zero", "At least one"), ("key", "nonportable"),
    ("label", "only card order"), ("demo", "Training switch")
])
def test_bad_file_is_refused_before_any_save(tmp_path, kind, match):
    profile = portable.export(tmp_path)
    if kind == "poll":
        profile["dashboard"]["engine_map"]["poll_s"] = 121
    elif kind == "nan":
        profile["dashboard"]["engine_map"]["poll_s"] = float("nan")
    elif kind == "risk":
        profile["dashboard"]["risk"] = {"max_positions": 99}
    elif kind == "parameter":
        profile["strategies"]["breakout"]["parameters"] = {**dict(choices.DEFAULTS), "min_range_bps": -1}
    elif kind == "zero":
        profile["strategies"] = {sid: {"training": False} for sid in choices.REGISTRY}
    elif kind == "key":
        profile["dashboard"]["market_data"]["okx.key"] = "synthetic"
    elif kind == "label":
        profile["layout"]["demo.recent_activity"] = {"title": "synthetic"}
    elif kind == "demo":
        profile["strategies"]["breakout"]["demo"] = True
    with pytest.raises(gear.Refused, match=match):
        portable.transfer(tmp_path, {"profile": profile}, "test")
    assert list(tmp_path.iterdir()) == []


def test_stale_preview_and_failed_save(tmp_path, monkeypatch):
    profile = portable.export(tmp_path)
    profile["dashboard"]["engine_map"]["poll_s"] = 22
    profile["strategies"]["breakout"]["training"] = False
    checked = portable.transfer(tmp_path, {"profile": profile}, "test")
    gear.change(tmp_path, "engine_map", "poll_s", 11, who="test", local=True)
    with pytest.raises(gear.Refused, match="since the preview"):
        portable.transfer(tmp_path, {"profile": profile, "preview": checked["preview"]}, "test")
    checked = portable.transfer(tmp_path, {"profile": profile}, "test")

    def fail(*args, **kwargs):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(choices, "save", fail)
    with pytest.raises(OSError):
        portable.transfer(tmp_path, {"profile": deepcopy(profile), "preview": checked["preview"]}, "test")
    assert gear.value(tmp_path, "engine_map", "poll_s") == 11
    assert not choices.load(tmp_path)


def test_failed_first_strategy_write_restores_defaults(tmp_path, monkeypatch):
    profile = portable.export(tmp_path)
    profile["dashboard"]["engine_map"]["poll_s"] = 20
    profile["strategies"]["breakout"]["training"] = False
    checked = portable.transfer(tmp_path, {"profile": profile}, "test")

    def fail(path, data):
        assert path == tmp_path / choices.SPARE
        assert choices.established(tmp_path)
        raise PermissionError("synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(choices, "atomic_write", fail)
        with pytest.raises(PermissionError, match="synthetic write failure"):
            portable.transfer(tmp_path, {"profile": profile, "preview": checked["preview"]}, "test")
    assert gear.value(tmp_path, "engine_map", "poll_s") == 3
    assert choices.load(tmp_path) == {}
    assert not choices.established(tmp_path)
    portable.transfer(tmp_path, {"profile": profile, "preview": checked["preview"]}, "test")
    assert gear.value(tmp_path, "engine_map", "poll_s") == 20


def test_import_requires_explicit_claude_consent(tmp_path):
    profile = portable.export(tmp_path)
    profile["training"]["discovery"] = True
    checked = portable.transfer(tmp_path, {"profile": profile}, "test")
    assert ["Claude ideas", False, True] in checked["changes"]
    assert checked["claude_notice"] == (
        "Claude ideas: Off to On. Training then sends your rules and results per market to Anthropic on your own subscription."
    )
    apply = {"profile": profile, "preview": checked["preview"]}
    for payload in (apply, {**apply, "confirm_claude": False}):
        with pytest.raises(gear.Refused, match="Confirm.*Anthropic"):
            portable.transfer(tmp_path, payload, "test")
    assert choices.claude_on(tmp_path) is False
    portable.transfer(tmp_path, {**apply, "confirm_claude": True}, "test")
    assert choices.claude_on(tmp_path) is True
    assert portable.transfer(tmp_path, {"profile": profile}, "test")["claude_notice"] is None


def test_claude_is_opt_in_and_reset_uses_default(tmp_path):
    assert choices.claude_on(tmp_path) is False
    assert choices.training_on(tmp_path, choices.HMM) is True
    strategy_manager.change(tmp_path, {"action": "claude", "on": True, "seen": strategy_manager._state(tmp_path)},
                            who="test", local=True)
    assert choices.claude_on(tmp_path) is True
    strategy_manager.change(tmp_path, {"action": "claude", "reset": True, "seen": strategy_manager._state(tmp_path)},
                            who="test", local=True)
    assert choices.claude_on(tmp_path) is False


def test_old_download_preference_and_reset(tmp_path):
    marker = tmp_path / gear.LEGACY_CMOM
    marker.parent.mkdir()
    marker.touch()
    assert gear.value(tmp_path, "market_downloads", "cmom") is True
    gear.change(tmp_path, "market_downloads", "cmom", who="test", local=True)
    assert gear.value(tmp_path, "market_downloads", "cmom") is False
    gear.undo(tmp_path, "market_downloads", who="test", local=True)
    assert gear.value(tmp_path, "market_downloads", "cmom") is True


def test_current_exam_supplies_aggregate_share_fields(tmp_path, monkeypatch):
    folder = tmp_path / "logs/training/compass/synthetic"
    document = {"round_id": folder.name, "completed_ms": 2000, "engine_exam": {},
                "performance": {"verdict": "insufficient evidence", "model": {}, "fixed_reference": {}},
                "windows": {"evaluation": [1000, 1999]}}
    monkeypatch.setattr(strategy_manager, "_compass_receipt", lambda *a, **k: document)
    monkeypatch.setattr(live_view, "model_exam", lambda root, sid, report: {
        "picked": [["breakout", 4, 3, 1.2], ["Fake Person", 10, 4, 5]],
        "balance": 123.45, "account": "fake_account"})
    saved = strategy_manager._report(folder, "synthetic")
    assert set(saved["strategies"]) == {"breakout"}
    result = saved["strategies"]["breakout"]
    assert result["parameters"] == {}
    assert result["result"]["trades"] == 4
    assert result["result"]["win_rate"] == .75
    assert result["result"]["mean_bps"] == 30
    assert "fake_account" not in json.dumps(saved)


def test_strategies_without_research(tmp_path, monkeypatch):
    monkeypatch.setattr(strategy_manager, "RESEARCH", tmp_path / "strategy_research.json")
    assert strategy_manager.research() == []
    with make_server(0, tmp_path, control=BotControl(tmp_path)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(url + "/strategies", timeout=5) as response:
                assert response.status == 200
            with urlopen(url + "/api/settings/strategies", timeout=5) as response:
                assert response.status == 200
                assert json.load(response)["rows"]
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_portable_http_requires_token_and_preview(tmp_path):
    server = make_server(0, tmp_path, control=BotControl(tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/api/settings/portable"

    def call(body=None, token=None):
        headers = {"X-Desk-Token": token} if token else {}
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url, data, headers), timeout=5) as response:
            return json.load(response)

    try:
        profile = call()
        profile["dashboard"]["engine_map"]["poll_s"] = 20
        with pytest.raises(HTTPError) as error:
            call({"profile": profile})
        assert error.value.code == 403
        token = server.RequestHandlerClass.token
        checked = call({"profile": profile}, token)
        assert checked["ok"] and checked["changes"]
        assert gear.value(tmp_path, "engine_map", "poll_s") == 3
        assert call({"profile": profile, "preview": checked["preview"]}, token)["ok"]
        assert gear.value(tmp_path, "engine_map", "poll_s") == 20
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
