from concurrent.futures import ThreadPoolExecutor
import functools, json, re, socket, threading, time, urllib.request, urllib.error
from tools.paths import BOT as ROOT
from dashboard.server import PIN_PAGE
from dashboard_server import make_server


def _serve(root):
    srv = make_server(0, root)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_read_only_and_sample(tmp_path):
    srv, base = _serve(tmp_path)
    try:
        for route in ("/", "/trading", "/strategies", "/training", "/settings", "/setup"):
            with urllib.request.urlopen(base + route, timeout=5) as response:
                page = response.read()
                assert b'<img class="logo" src="/logo.png" alt="">' in page, route
                assert b'href="/logo-64.png"' in page and b'href="/logo-180.png"' in page
                if route in ("/", "/training"):
                    assert b'id="ver">V0.9.465<' in page
                if route == "/":
                    assert b"Open Trading Engine" in page
        for route, name in (("/logo.png", "logo.png"), ("/logo-64.png", "logo-64.png"),
                            ("/favicon.ico", "logo-64.png"), ("/logo-180.png", "logo-180.png")):
            with urllib.request.urlopen(base + route, timeout=5) as response:
                assert response.headers.get_content_type() == "image/png"
                assert response.read() == (ROOT / "dashboard" / name).read_bytes()
        s = json.loads(urllib.request.urlopen(base + "/api/sample").read())
        assert s["sample"] is True and "SAMPLE" in s["sample_label"]
        live = json.loads(urllib.request.urlopen(base + "/api/status").read())   # empty folder, no key
        assert live["sample"] is False and live["meta"]["status"] == "no_data"
        with urllib.request.urlopen(base + "/api/training?summary=1", timeout=5) as response:
            farm = json.load(response)["worker_farm"]
        assert [row["id"] for row in farm["workers"]] == [farm["coordinator"]]
        assert "activity" not in live and live["architecture"]["pulses"] == []   # job 9: on the engine map now
        steps = {b["id"]: b.get("steps") for b in s["architecture"]["blocks"]}
        assert steps["market_data"][0]["name"] == "Scout" and s["architecture"]["pulses"]   # the sample moves too
        page = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "Six-bot map" not in page and "Desk activity" not in page and 'id="map"' not in page
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            req = urllib.request.Request(base + "/api/status", data=b"{}", method=method)
            try:
                urllib.request.urlopen(req)
                raise AssertionError(f"{method} accepted")
            except urllib.error.HTTPError as e:
                assert e.code == 405
    finally:
        srv.shutdown()
        srv.server_close()


def test_position_and_protection_gets_the_newest_open_position(tmp_path):
    """Job 9: in multi-market mode the one-coin "position" is null; the panel shows positions[0], the newest."""
    d = tmp_path / "state" / "live_state_markets"
    d.mkdir(parents=True)
    for coin, opened in (("ETH", 1_000), ("SOL", 3_000), ("XRP", 2_000)):
        (d / f"{coin}-USDT-SWAP.json").write_text(json.dumps({"risk_position": {
            "inst_id": f"{coin}-USDT-SWAP", "side": "long", "sz": 1, "entry_px": 10, "mark_px": 11, "opened_ms": opened},
            "stop": {"px": 9, "confirmed": True}}), encoding="utf-8")
    srv, base = _serve(tmp_path)
    try:
        live = json.loads(urllib.request.urlopen(base + "/api/status?env=live").read())
    finally:
        srv.shutdown()
        srv.server_close()
    assert live["position"] is None and [p["inst_id"] for p in live["positions"]] == [
        "SOL-USDT-SWAP", "XRP-USDT-SWAP", "ETH-USDT-SWAP"]
    page = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    assert "rows.find(r=>posKey(r)===posPick) || rows[0]" in page and "renderProtection(s.positions||[]" in page


def test_a_phone_sees_nothing_before_the_pin_and_then_only_looks(tmp_path, monkeypatch):
    from dashboard import gear_pin
    from dashboard_server import BotControl
    monkeypatch.setitem(gear_pin.SCRYPT, "n", 2)
    started = []
    with make_server(0, tmp_path, phone=True) as no_pin:                 # --phone without a PIN: this PC only
        assert no_pin.server_address[0] == "127.0.0.1" and not no_pin.RequestHandlerClass.phone
    srv = make_server(0, tmp_path, control=BotControl(tmp_path, popen=lambda *a, **k: started.append(a)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    handler, port = srv.RequestHandlerClass, srv.server_address[1]
    lan = f"192.0.2.20:{port}"

    def ask(path, host, post=None, cookie=""):
        head = {"Host": host, "X-Desk-Token": handler.settings_token if "settings" in path else handler.token, "Content-Type": "application/json",
                "Origin": f"http://{host}", "Cookie": f"other=1; desk_session={cookie}"}
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=head, data=json.dumps(post).encode() if post else None)
        try:
            return 200, urllib.request.urlopen(req).read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        assert ask("/", lan)[0] == 403                                   # without --phone only the laptop's own address
        assert b'<meta name="desk-token"' in ask("/", f"127.0.0.1:{port}")[1]
        handler.phone = True                                             # what --phone switches on (the test stays on 127.0.0.1)
        assert ask("/", lan)[0] == 403                                   # and nothing opens while there is no PIN
        srv.pin.set("482913", "this PC")
        assert json.loads(ask("/api/bots", lan)[1])["control"] is True   # the laptop itself keeps its buttons
        assert ask("/", f"evil.example:{port}")[0] == 403                # a website pointing its own name at the laptop
        assert ask("/", "192.0.2.20:1")[0] == 403
        handler._visitor = lambda self: "192.0.2.7"                    # from here on the visitor is another device at home
        pin_page = PIN_PAGE.replace("<!--said-->", "").encode()
        source = (ROOT / "dashboard/server.py").read_text(encoding="utf-8")
        routes = set(re.findall(r'path == "(/[^"]*)"', source)) | {"/", "/settings", "/strategies", "/nothing"}
        assert len(routes) > 25
        for path in routes:                                              # every page, file and read there is
            code, got = ask(path, lan)
            assert code == 403 and (b"enter the PIN" in got and len(got) < 100 if path.startswith("/api/") else got == pin_page), path
        assert "src=" not in PIN_PAGE and "url(" not in PIN_PAGE and "link" not in PIN_PAGE   # and the PIN page needs no other file

        class Stay(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *_a):
                return None

        def unlock(pin, origin=f"http://{lan}"):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/unlock", data=f"pin={pin}".encode(), headers={"Host": lan, "Origin": origin})
            try:
                urllib.request.build_opener(Stay).open(req)
            except urllib.error.HTTPError as e:
                return e.code, e.headers.get("Set-Cookie") or "", e.read()

        assert unlock("482913", "http://evil.example")[0] == 403         # another website cannot send it
        begun = time.monotonic()                                         # a form that never comes does not hold the dashboard
        with socket.create_connection(("127.0.0.1", port)) as slow:
            slow.sendall(f"POST /unlock HTTP/1.1\r\nHost: {lan}\r\nOrigin: http://{lan}\r\nContent-Length: 10\r\n\r\n".encode())
            slow.settimeout(20)
            assert slow.recv(1) == b"" and 4 < time.monotonic() - begun < 9
        code, cookie, got = unlock("000000")
        assert code >= 400 and not cookie and b"Enter the PIN" in got
        code, cookie, got = unlock("482913")
        assert code == 303 and got == b"" and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        session = cookie.partition("desk_session=")[2].partition(";")[0]
        plain, ask = ask, functools.partial(ask, cookie=session)
        code, page = ask("/", lan)
        assert code == 200 and b"Open Trading Engine" in page and b'<meta name="desk-token"' not in page
        assert ask("/api/status?env=live", lan)[0] == 200
        assert json.loads(ask("/api/setup", lan)[1])["phone"]["pin"] is True
        assert json.loads(ask("/api/bots", lan)[1]) == {"control": False}
        for path in ("/api/bot/start", "/api/bot/stop"):                 # even with the right token: refused
            assert ask(path, lan, post={"env": "demo"})[0] == 403 and ask(path, f"127.0.0.1:{port}", post={"env": "demo"})[0] == 403
        assert started == []
        handler._visitor = lambda self: "100.64.0.9"                     # a VPN's own address range is home too, with its own PIN
        assert ask("/", lan)[1] == pin_page
        session = json.loads(plain("/api/settings/unlock", lan, post={"pin": "482913"})[1])["session"]
        assert plain("/", lan, cookie=session)[0] == 200
        handler._visitor = lambda self: "8.8.8.8"                        # the open internet never gets the page
        assert ask("/", lan)[0] == 403 and ask("/api/status", lan)[0] == 403
        handler._visitor = lambda self: "192.0.2.7"
        srv.pin.remove("this PC")
        assert ask("/", lan)[0] == 403                                   # without the PIN the door is shut again
    finally:
        srv.shutdown()
        srv.server_close()


def test_launcher_does_not_start_trading():
    bat = (ROOT / "scripts" / "Start dashboard.bat").read_text()
    assert "dashboard_server.py" in bat and "bot.py" not in bat


def test_a_value_that_is_not_a_number_never_breaks_the_page(tmp_path, monkeypatch):
    import dashboard_server as ds
    nan, inf = float("nan"), float("inf")
    monkeypatch.setattr(ds, "build_view", lambda root, env, *, include_agents: {   # as a TimesFM forecast that came out as NaN
        "sample": False, "generated_ms": 1, "meta": {"status": "live", "env": env},
        "positions": [{"forecast": {"close": nan, "lo": -inf, "hi": inf, "made_ms": 5}, "entry_px": 2.5}]})

    def refuse(word):   # the browser's JSON.parse has no NaN or Infinity
        raise AssertionError(f"the reply holds {word}")

    srv, base = _serve(tmp_path)
    try:
        got = json.loads(urllib.request.urlopen(base + "/api/status?env=live").read(), parse_constant=refuse)
    finally:
        srv.shutdown()
        srv.server_close()
    assert got["positions"] == [{"forecast": {"close": None, "lo": None, "hi": None, "made_ms": 5}, "entry_px": 2.5}]
    assert json.loads(ds.dumps({"a": (nan, [1.5, {"b": inf}], "NaN")}), parse_constant=refuse) == {"a": [None, [1.5, {"b": None}], "NaN"]}


def test_two_dashboard_lock_probes_do_not_report_an_idle_bot_running(tmp_path, monkeypatch):
    from engine.core import runlock

    path = runlock.lock_path("live", tmp_path)
    release = runlock.release
    first_probing = threading.Event()
    second_started = threading.Event()

    def hold_first_probe(fd):
        if not first_probing.is_set():
            first_probing.set()
            assert second_started.wait(2)
            time.sleep(0.05)
        release(fd)

    def second_probe():
        second_started.set()
        return runlock.is_locked(path)

    monkeypatch.setattr(runlock, "release", hold_first_probe)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(runlock.is_locked, path)
        assert first_probing.wait(2)
        second = pool.submit(second_probe)
        assert not first.result(timeout=2)
        assert not second.result(timeout=2)

    held = runlock.acquire(path)
    assert held is not None
    try:
        assert runlock.is_locked(path)
    finally:
        release(held)
