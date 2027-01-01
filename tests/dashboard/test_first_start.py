"""The first start on a new PC: its port, the test of the key, other devices, and what the page says is here."""
import json
import socket
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from dashboard import data_jobs, first_start as fs, gear_pin, server, tray
from dashboard.gear_store import Refused
from engine.core import config
from engine.core.state import StateStore
from engine.execution.executor import Executor
from engine.market import okx_client

ROOT = Path(__file__).resolve().parents[2]
KEY = {"api_key": "AAAA-1111", "secret_key": "BBBB2222", "passphrase": "CCCC3333", "base_url": "https://eea.okx.com"}


@pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0"])
def test_a_port_of_another_program_is_never_shared(address):
    with socket.socket() as other:
        other.bind((address, 0))
        other.listen()
        assert fs.taken(other.getsockname()[1])


def test_the_port_of_last_time_then_a_free_one(tmp_path, monkeypatch):
    assert fs.port(tmp_path) == fs.PORT
    for bad in ("nonsense", "[]", '{"port": "8771"}', '{"port": 80}', '{"port": true}'):
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / fs.NOTE).write_text(bad, encoding="utf-8")
        assert fs.port(tmp_path) == fs.PORT
    monkeypatch.setattr(fs, "taken", lambda p: p in (8770, 8771))
    assert fs.free_port(tmp_path) == 8772
    fs.change(tmp_path, port=9000)
    fs.change(tmp_path, ready=True)
    assert fs.free_port(tmp_path) == 9000 and fs.note(tmp_path) == {"port": 9000, "ready": True}


def test_other_devices_only_with_a_pin(tmp_path, monkeypatch):
    monkeypatch.setitem(gear_pin.SCRYPT, "n", 2)
    turn = {"card": "first_start", "action": "phone", "on": True}
    with pytest.raises(Refused):
        fs.act(tmp_path, turn, local=True)
    gear_pin.Gate(tmp_path).set("482913", "this PC")
    with pytest.raises(Refused):
        fs.act(tmp_path, turn, local=False)
    assert not fs.phone(tmp_path)
    fs.act(tmp_path, turn, local=True)
    assert fs.phone(tmp_path)
    gear_pin.Gate(tmp_path).remove("this PC")
    assert not fs.phone(tmp_path)


@pytest.mark.parametrize("answer, said", [
    ({"perm": "read_only,trade", "ip": "192.0.2.1"}, "cannot withdraw."),
    ({"perm": "read_only,trade", "ip": ""}, "every internet address"),
    ({"perm": "read_only", "ip": ""}, "only read"),
    ({"perm": "read_only,trade,withdraw", "ip": ""}, "may withdraw money"),
    (okx_client.OkxError("50113", "Invalid Sign BBBB2222"), "the secret key is wrong (number 50113)"),
    (okx_client.OkxError("AAAA-1111", "CCCC3333"), "without a reason that is known here"),
    ("nonsense", "not one of OKX"),
    (okx_client.requests.ConnectionError("https://x/?k=CCCC3333"), "no answer (ConnectionError)")])
def test_the_key_test_reads_once_and_never_shows_a_key(tmp_path, monkeypatch, answer, said):
    asked = []

    class Client:
        has_credentials = True

        def __init__(self, *_a, **kw):
            assert kw["read_only"] is True

        def get(self, path, **_kw):
            asked.append(path)
            if isinstance(answer, Exception):
                raise answer
            return [answer]

    monkeypatch.setattr(config, "load_settings", lambda _p: {"okx_live": KEY})
    monkeypatch.setattr(okx_client, "OkxClient", Client)
    for name in config.ENV_OVERRIDES.values():
        monkeypatch.delenv(name, raising=False)
    try:
        got = fs.act(tmp_path, {"card": "first_start", "action": "test_key"}, local=True)
    except Refused as error:
        got = str(error)
    assert said in got and got.endswith("Used: the saved key.") and asked == ["/api/v5/account/config"]
    assert not any(KEY[part] in got for part in ("api_key", "secret_key", "passphrase"))


@pytest.mark.parametrize("address, goes", [
    ("https://eea.okx.com", True), ("https://us.okx.com/", True), ("https://www.okx.com", True), ("https://EEA.OKX.com", True), ("http://eea.okx.com", False), ("https://eea.okx.com.example", False),
    ("https://eea.okx.com@example.com", False), ("https://eea.okx.com/x", False), ("https://any.okx.com", False)])
def test_a_key_goes_only_to_okx_and_follows_no_redirect(tmp_path, monkeypatch, address, goes):
    sent = []

    class Answer:
        status_code = 302

        def json(self):
            return {"code": "<b>CCCC3333</b>", "msg": "x"}

    monkeypatch.setattr(okx_client.requests.Session, "request", lambda self, method, url, **kw: sent.append((url, kw["allow_redirects"])) or Answer())
    monkeypatch.setattr(config, "load_settings", lambda _p: {"okx_live": {**KEY, "base_url": address}})
    monkeypatch.setenv("OKX_LIVE_API_KEY", "DDDD-4444")
    with pytest.raises(Refused) as refused:
        fs.test_key(tmp_path)
    assert sent == ([(address.rstrip("/") + "/api/v5/account/config", False)] if goes else [])
    assert ("without a reason" if goes else "Nothing was sent") in str(refused.value)
    assert "OKX_LIVE_API_KEY of this PC's environment" in str(refused.value) and "CCCC" not in str(refused.value) and "DDDD" not in str(refused.value)


@pytest.mark.parametrize("env", ["live", "demo"])
def test_every_signed_request_goes_to_okx_or_nowhere(monkeypatch, env):
    sent = []

    class Answer:
        status_code = 200

        def json(self):
            return {"code": "0", "data": [{"ordId": "1"}]}

    monkeypatch.setattr(okx_client.requests.Session, "request", lambda self, method, url, **kw: sent.append((method, url, kw)) or Answer())
    order, body = "/api/v5/trade/order", {"instId": "BTC-USDT-SWAP", "sz": "1"}
    for address in ("https://example.com", "http://eea.okx.com"):
        client = okx_client.OkxClient("a", "b", "c", address, env=env, allow_live_orders=True)
        for ask in (lambda: client.get("/api/v5/account/balance", auth=True), lambda: client.post(order, body)):
            with pytest.raises(okx_client.OkxError) as refused:
                ask()
            assert "nothing was sent" in str(refused.value) and not refused.value.outcome_unknown
    client = okx_client.OkxClient("a", "b", "c", KEY["base_url"], env=env, allow_live_orders=True)
    for ask in (lambda: client.get("@example.com/", auth=True), lambda: client.post(".example.com/", body)):   # would change the host
        with pytest.raises(okx_client.OkxError, match="nothing was sent"):
            ask()
    assert sent == []
    client.get("/api/v5/account/balance", auth=True)
    client.post(order, body, exp_time_ms=5)
    assert [(method, url, kw["allow_redirects"]) for method, url, kw in sent] == [
        ("GET", KEY["base_url"] + "/api/v5/account/balance", False), ("POST", KEY["base_url"] + order, False)]
    assert sent[1][2]["data"] == '{"instId":"BTC-USDT-SWAP","sz":"1"}' and sent[1][2]["headers"]["expTime"] == "5"
    signs = [file.name for file in ROOT.rglob("*.py") if ".venv" not in file.as_posix() and "tests" not in file.parts
             and "OK-ACCESS-SIGN" in file.read_text(encoding="utf-8")]
    assert signs == ["okx_client.py"]   # the one place


def test_an_order_answered_with_a_redirect_stays_pending(tmp_path, monkeypatch):
    class Answer:
        status_code = 302

        def json(self):   # a refusal, had it been OKX's answer
            return {"code": "51008", "data": []}

    monkeypatch.setattr(okx_client.requests.Session, "request", lambda *_a, **_k: Answer())
    client, state = okx_client.OkxClient("a", "b", "c", env="live", allow_live_orders=True), StateStore(tmp_path / "live_state.json")
    executor = Executor(client, {"instrument": {"inst_id": "BTC-USDT-SWAP"}, "executor": {"fill_timeout_s": 0}}, state=state, sleep=lambda _s: None)
    executor.pos_mode = "net_mode"
    plan = {"equity": 1000, "sz": 1, "gross_value": 50, "cap_value": 80, "raised": False, "cap_pct": 0.08}
    for name, value in (("check_approvals", None), ("has_open_position", False), ("plan", plan), ("exact_attached_stop", ("90", None))):
        monkeypatch.setattr(executor, name, lambda *_a, value=value, **_k: value)
    assert executor.try_enter({"signal_id": "s1", "action": "LONG"}, {}, None, 100.0).status == "unknown"
    assert state.get("pending_entry")["signal_id"] == "s1" and state.get("pending_entry")["unknown_ms"]


def test_another_copy_on_the_port_obeys_no_command_and_shows_no_page(tmp_path, monkeypatch):
    mine, copied, stopped, opened = tmp_path / "mine", tmp_path / "copied", [], []
    control = types.SimpleNamespace(stop=lambda env: stopped.append(env) or (200, "stopped"), status=lambda *_a, **_k: {})
    srv = server.make_server(0, mine, control=control)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for root in (mine, copied):   # the folder was copied: the same port and the same number
        fs.change(root, port=srv.server_address[1], id="the same")
    try:
        monkeypatch.setattr(tray, "ROOT", copied)
        desk = tray.Desk()
        todo = tray.actions(desk, web=opened.append)
        assert desk.bots() is None and todo["live_stop"]() == server.OTHER_COPY
        desk.token = srv.RequestHandlerClass.token   # also with the token of that page
        assert todo["live_stop"]() == server.OTHER_COPY and stopped == []
        todo["open"]()
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(opened[0])
        assert refused.value.code == 409 and refused.value.read().decode() == server.OTHER_COPY

        monkeypatch.setattr(tray, "ROOT", mine)
        assert todo["live_stop"]() == "stopped" and stopped == ["live"]
        monkeypatch.setattr(server, "ROOT", mine)   # a second start while the first has the lock
        monkeypatch.setattr(server.runlock, "acquire", lambda *_a, **_k: None)
        monkeypatch.setattr(server.webbrowser, "open", opened.append)
        assert server.main([]) == 0 and opened[1] == fs.page(mine, "/setup")
        for page in (opened[1], fs.page(mine, "/?env=live"), fs.url(mine)):   # a typed address says no copy
            assert urllib.request.urlopen(page).status == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_what_is_here_is_looked_at_file_by_file(tmp_path):
    data, now = tmp_path / "data", time.gmtime()
    months = [f"{m // 12}-{m % 12 + 1:02}" for m in range(2020 * 12, now.tm_year * 12 + now.tm_mon - 2)]   # the newest may miss
    files = [data / "klines/BTCUSDT" / step / f"BTCUSDT-{step}-{m}.zip" for step in ("1m", "4h", "1d") for m in months]
    for file in files[:1]:
        file.parent.mkdir(parents=True)
        file.touch()
    assert not data_jobs.bitcoin_whole(data)   # one file said "all is here" before
    for file in files[1:]:
        file.parent.mkdir(exist_ok=True)
        file.touch()
    assert data_jobs.bitcoin_whole(data)
    files[7].unlink()
    assert not data_jobs.bitcoin_whole(data)


def test_the_page_has_the_head_of_settings_and_an_empty_folder_says_what_is_missing(tmp_path):
    start = b'<main class="ds-page">'
    assert (ROOT / "dashboard/gear.html").read_bytes().count(start) == 1
    assert (ROOT / "dashboard/setup.html").read_bytes().startswith(start)
    sources = types.SimpleNamespace(market=tmp_path / "Market-Data", job=lambda: {}, job_refused=lambda: "", here=lambda: {"coins": 0})
    got = fs.view(tmp_path, sources, listening=False)
    assert not (got["here"]["coins"] or got["first"] or got["candles"] or got["model"] or got["demo"] or got["live"] or got["ready"] or got["phone"]["on"])
    assert data_jobs._rows(types.SimpleNamespace(ROOT=tmp_path), data_jobs.FIRST) == []
