"""Prefect bridge: synthetic only. No network, no Prefect, no worker, no real runner."""
import importlib.util
import json
import subprocess
import urllib.error
from pathlib import Path

import pytest

from tools import paths

SRC = Path(__file__).resolve().parent.parent / "tools" / "worker_farm" / "prefect_bridge.py"
spec = importlib.util.spec_from_file_location("prefect_bridge_under_test", paths.real_file(SRC))
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

API = "http://10.1.2.3:4200/api"


@pytest.fixture(autouse=True)
def no_machine_settings(monkeypatch, tmp_path):
    """Prefect's settings come from the environment or the active profile; never this PC's own here."""
    for name in pb.SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("PREFECT_PROFILE", raising=False)
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "no-prefect-home"))


@pytest.fixture
def rel(tmp_path):
    d = tmp_path / "release"
    (d / "tools" / "worker_farm").mkdir(parents=True)
    (d / "tools" / "worker_farm" / "runner.py").write_text("# runner")
    py = tmp_path / "python.exe"
    py.write_text("")
    return d, py


def farm(tmp_path, rel, **over):
    d, py = rel
    block = {"enabled": True, "api_url": API, "role": "worker_peer", "release_id": "r1", "release_dir": str(d),
             "runner_python": str(py)}
    block.update(over)
    p = tmp_path / "farm.json"
    p.write_text(json.dumps({"other": {"x": 1}, "prefect": block}))
    return p


class Resp:
    def __init__(self, status, body):
        self.status, self._b = status, json.dumps(body).encode()

    def read(self, n=-1):
        return self._b[:n] if n >= 0 else self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Net:
    def __init__(self, *answers):
        self.answers, self.reqs, self.headers, self.contexts = list(answers), [], [], []

    def __call__(self, req, timeout, context=None):
        self.reqs.append((req.get_method(), req.full_url, json.loads(req.data) if req.data else None, timeout))
        self.headers.append(dict(req.header_items()))
        self.contexts.append(context)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return Resp(*a)


def test_off_by_default_and_unknown_keys(tmp_path, rel):
    p = tmp_path / "f.json"
    p.write_text("{}")
    assert pb.load(p) is None
    with pytest.raises(pb.BridgeError):
        pb.need(pb.load(p))
    off = pb.load(farm(tmp_path, rel, enabled=False))
    with pytest.raises(pb.BridgeError):
        pb.setup(off, "worker_peer", True)
    with pytest.raises(pb.BridgeError):
        pb.load(farm(tmp_path, rel, command="calc.exe"))


def test_plan_points_the_file_loader_at_the_real_bridge(tmp_path, rel, monkeypatch):
    release_dir, _ = rel
    canonical = "workers/prefect_bridge.py"
    (release_dir / pb.BRIDGE).write_bytes(paths.SHIM_MARKER + b"\n")
    (release_dir / "workers").mkdir()
    (release_dir / canonical).write_text("# Real bridge\n", encoding="utf-8")
    monkeypatch.setitem(paths.PATH_ALIAS, pb.BRIDGE, canonical)
    cfg = pb.load(farm(tmp_path, rel))
    assert pb.deploy(cfg, "worker_peer", apply=False)["entrypoint"] == canonical + ":farm_lease_once"


@pytest.mark.parametrize("url,allowed,ok", [
    ("http://127.0.0.1:4200/api", [], True),
    ("http://192.0.2.5:4200/api", [], True),
    ("http://100.64.0.5:4200/api", [], True),
    ("http://8.8.8.8:4200/api", [], False),
    ("http://worker_local.lan:4200/api", [], False),
    ("http://worker_local.lan:4200/api", ["worker_local.lan"], True),
    ("https://user:pw@10.0.0.1/api", [], False),
    ("http://10.0.0.1:4200/api?x=1", [], False),
    ("http://10.0.0.1:4200/other", [], False),
    ("ftp://10.0.0.1/api", [], False),
    ("http://10.0.0.1:99999/api", [], False),
])
def test_api_url_allowlist(url, allowed, ok):
    if ok:
        assert pb.check_url(url, allowed).endswith("/api")
    else:
        with pytest.raises(pb.BridgeError):
            pb.check_url(url, allowed)


def test_bad_config_values(tmp_path, rel):
    for over in ({"role": "worker_local"}, {"release_id": "a b"}, {"release_dir": "relative"},
                 {"allowed_hosts": ["8.8.8.8"]}, {"timeout_s": 1}, {"runner_python": "python.exe"}):
        with pytest.raises(pb.BridgeError):
            pb.load(farm(tmp_path, rel, **over))


def test_setup_only_reads_the_commissioned_pools_queue(tmp_path, rel, monkeypatch):
    """ComputeCluster and its queues are commissioned on POOL_LEAD; nothing is created, setup says whether the
    role's queue is there and paused (Prefect readiness)."""
    cfg = pb.load(farm(tmp_path, rel))
    net = Net()
    monkeypatch.setattr(pb, "_open", net)
    out = pb.setup(cfg, "worker_peer", False)
    assert net.reqs == [] and (out["pool"], out["queue"]) == ("ComputeCluster", "worker_peer")
    assert any("--pool ComputeCluster --work-queue worker_peer" in line for line in out["owner_runs_on_worker"])
    net.answers = [(200, {"name": "worker_peer", "is_paused": True})]
    got = pb.setup(cfg, "worker_peer", True)
    assert (got["queue_exists"], got["queue_paused"]) == (True, True)
    assert [(m, u.split("/api")[1]) for m, u, *_ in net.reqs] == [("GET", "/work_pools/ComputeCluster/queues/worker_peer")]
    net.answers = [(404, {})]
    assert pb.setup(cfg, "worker_peer", True)["queue_exists"] is False and all(m == "GET" for m, *_ in net.reqs)
    with pytest.raises(pb.BridgeError):
        pb._role("worker_local")
    with pytest.raises(pb.BridgeError):
        pb._role("pool_lead")                                                                    # POOL_LEAD runs no worker


def test_deploy_is_fixed_and_version_targeted(tmp_path, rel, monkeypatch):
    cfg = pb.load(farm(tmp_path, rel))
    net = Net((200, {"id": "f1"}), (201, {"id": "d1"}))
    monkeypatch.setattr(pb, "_open", net)
    assert pb.deploy(cfg, "worker_peer", True)["deployment_id"] == "d1"
    body = net.reqs[1][2]
    assert body["name"] == "lease-r1-worker_peer" and (body["work_pool_name"], body["work_queue_name"]) == ("ComputeCluster", "worker_peer")
    assert body["entrypoint"] == "tools/worker_farm/prefect_bridge.py:farm_lease_once"
    assert body["enforce_parameter_schema"] is True and body["job_variables"] == {}
    assert set(body["parameter_openapi_schema"]["properties"]) == {"release_id", "role", "generation"}
    assert body["parameter_openapi_schema"]["required"] == ["release_id", "role"]   # An owner's trigger
    text = json.dumps(body)
    assert "git" not in text and "http" not in text and "command" not in text


def test_trigger_one_bounded_request_no_overrides(tmp_path, rel, monkeypatch):
    cfg = pb.load(farm(tmp_path, rel))
    net = Net((200, {"id": "d1"}), (201, {"id": "run1"}))
    monkeypatch.setattr(pb, "_open", net)
    assert pb.trigger(cfg, "worker_peer", True)["flow_run_id"] == "run1"
    m, url, body, timeout = net.reqs[1]
    assert (m, url.endswith("/deployments/d1/create_flow_run"), timeout) == ("POST", True, 15)
    assert body["parameters"] == {"release_id": "r1", "role": "worker_peer"} and len(body["idempotency_key"]) == 32
    assert not {"job_variables", "work_queue_name", "command", "state"} & set(body)
    net.answers = [(404, {})]
    with pytest.raises(pb.BridgeError, match="deploy"):
        pb.trigger(cfg, "worker_peer", True)


@pytest.mark.parametrize("deployment, run", [({}, {"id": "run1"}), ({"id": None}, {"id": "run1"}),
                                             ({"id": "a/../b"}, {"id": "run1"}), ([], {"id": "run1"}),
                                             ({"id": "d1"}, {}), ({"id": "d1"}, {"id": 5}), ({"id": "d1"}, "run1")])
def test_b360_final_an_answer_without_a_well_formed_id_is_a_bridge_error(tmp_path, rel, monkeypatch, deployment, run):
    """A response without a deployment ID raises the bridge’s own error."""
    cfg = pb.load(farm(tmp_path, rel))
    net = Net((200, deployment), (201, run))
    monkeypatch.setattr(pb, "_open", net)
    with pytest.raises(pb.BridgeError, match="prefect answered without a valid (deployment|flow run) id"):
        pb.start_run(cfg, "worker_peer")
    assert len(net.reqs) == (2 if isinstance(deployment, dict) and deployment.get("id") == "d1" else 1)
    monkeypatch.setattr(pb, "_open", Net((201, {"name": "okx-farm-lease"})))
    with pytest.raises(pb.BridgeError, match="valid flow id"):
        pb.deploy(cfg, "worker_peer", True)


def test_http_errors_and_bad_replies(tmp_path, rel, monkeypatch):
    cfg = pb.load(farm(tmp_path, rel))
    monkeypatch.setattr(pb, "_open", Net(urllib.error.URLError("down")))
    with pytest.raises(pb.BridgeError, match="failed"):
        pb.call(cfg, "GET", "/health")
    monkeypatch.setattr(pb, "_open", Net((500, {})))
    with pytest.raises(pb.BridgeError, match="500"):
        pb.call(cfg, "POST", "/flows/", {})
    monkeypatch.setattr(pb, "_open", Net((404, {})))
    with pytest.raises(pb.BridgeError):  # a 404 on POST is an error; only GET may say "missing"
        pb.call(cfg, "POST", "/flows/", {})
    monkeypatch.setattr(pb, "MAX_BODY", 3)
    monkeypatch.setattr(pb, "_open", Net((200, {"a": "long"})))
    with pytest.raises(pb.BridgeError, match="large"):
        pb.call(cfg, "GET", "/x")


def test_run_lease_launches_exact_fixed_command(tmp_path, rel, monkeypatch):
    d, py = rel
    f = farm(tmp_path, rel)
    seen = {}

    def fake(cmd, **kw):
        seen.update(cmd=cmd, kw=kw)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pb.subprocess, "run", fake)
    out = pb.run_lease(pb.load(f), "r1", "worker_peer")
    runner = str((d / "tools" / "worker_farm" / "runner.py").resolve())   # The release goes to the runner
    assert seen["cmd"] == [str(py), "-I", runner, "work", "--farm", str(f), "--prefect", "r1"] == out["cmd"]
    assert seen["kw"]["shell"] is False and seen["kw"]["timeout"] == 3600
    assert set(seen["kw"]["env"]) <= {"SystemRoot", "TEMP", "TMP"}


def test_run_lease_refuses_foreign_params_and_missing_files(tmp_path, rel, monkeypatch):
    monkeypatch.setattr(pb.subprocess, "run", lambda *a, **k: pytest.fail("must not launch"))
    cfg = pb.load(farm(tmp_path, rel))
    for args in (("r2", "worker_peer"), ("r1", "pool_lead")):
        with pytest.raises(pb.BridgeError):
            pb.run_lease(cfg, *args)
    (rel[0] / "tools" / "worker_farm" / "runner.py").unlink()
    with pytest.raises(pb.BridgeError, match="runner missing"):
        pb.run_lease(cfg, "r1", "worker_peer")
    controller = pb.load(farm(tmp_path, rel))
    controller.pop("role")
    with pytest.raises(pb.BridgeError, match="needs role"):
        pb.run_lease(controller)


def test_run_lease_failures_surface(tmp_path, rel, monkeypatch):
    cfg = pb.load(farm(tmp_path, rel))
    monkeypatch.setattr(pb.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 3))
    with pytest.raises(pb.BridgeError, match="exited 3"):
        pb.run_lease(cfg)

    def boom(c, **k):
        raise subprocess.TimeoutExpired(c, 1)

    monkeypatch.setattr(pb.subprocess, "run", boom)
    with pytest.raises(pb.BridgeError, match="timed out"):
        pb.run_lease(cfg)


def test_flow_entry_uses_local_env_config_only(tmp_path, rel, monkeypatch):
    f = farm(tmp_path, rel)
    monkeypatch.setattr(pb.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 0))
    monkeypatch.setenv("OKX_FARM_CONFIG", str(f))
    assert pb.farm_lease_once("r1", "worker_peer")["returncode"] == 0
    with pytest.raises(pb.BridgeError):
        pb.farm_lease_once("r9", "worker_peer")
    monkeypatch.delenv("OKX_FARM_CONFIG")
    with pytest.raises(pb.BridgeError):
        pb.farm_lease_once("r1", "worker_peer")


def test_cli_plan_works_off_and_apply_commands_refuse_when_off(tmp_path, rel, capsys, monkeypatch):
    monkeypatch.setattr(pb, "_open", lambda *a: pytest.fail("no network"))
    off = farm(tmp_path, rel, enabled=False)
    assert pb.main(["plan", "--farm", str(off), "--role", "worker_peer"]) == 0
    assert json.loads(capsys.readouterr().out)["pool"] == "ComputeCluster"
    assert pb.main(["trigger", "--farm", str(off), "--role", "worker_peer", "--apply"]) == 2
    assert pb.main(["plan", "--farm", str(off), "--role", "pool_lead"]) == 2                    # no POOL_LEAD queue
    assert pb.main(["plan", "--farm", str(off), "--role", "worker_local"]) == 2
    assert pb.main(["plan", "--farm", "relative.json", "--role", "worker_peer"]) == 2


def test_b360_prefect_takes_the_local_role_only_as_a_remote_worker(tmp_path, rel):
    """The Worker_local's Prefect worker runs under its existing account: no new account or ACL, but only for the remote lane's
    runner (release pin and role still compared on the worker); never with the isolated lane."""
    block = json.loads(farm(tmp_path, rel, role="worker_local").read_text())["prefect"]
    remote, isolated = tmp_path / "remote.json", tmp_path / "isolated.json"
    remote.write_text(json.dumps({"lane": "remote", "prefect": block}))
    isolated.write_text(json.dumps({"local_worker_sid": "S-1-5-21-1-2-3-1001", "prefect": block}))
    cfg = pb.load(remote)
    assert cfg["role"] == "worker_local" and (pb.plan(cfg, "worker_local")["pool"], pb.plan(cfg, "worker_local")["queue"]) == (
        "ComputeCluster", "worker_local")
    with pytest.raises(pb.BridgeError, match="lane"):
        pb.load(isolated)
    with pytest.raises(pb.BridgeError, match="does not match this worker's role"):
        pb.run_lease(cfg, "r1", "worker_peer")
    with pytest.raises(pb.BridgeError, match="pinned release"):
        pb.run_lease(cfg, "r2", "worker_local")
    assert pb.main(["plan", "--farm", str(remote), "--role", "worker_local"]) == 0
    with pytest.raises(pb.BridgeError):
        pb._role("worker_local")                                                                   # never without the lane


def test_b360_review_settings_come_from_the_environment_else_the_active_profile(tmp_path, monkeypatch):
    home = tmp_path / "prefect-home"
    home.mkdir()
    (home / "profiles.toml").write_text('active = "okx"\n[profiles.okx]\nPREFECT_API_URL = "https://127.0.0.1:4200/api"\n'
                                        'PREFECT_API_SSL_CERT_FILE = "C:\\\\Prefect\\\\okx-ca.pem"\n', encoding="utf-8")
    monkeypatch.setenv("PREFECT_HOME", str(home))
    assert pb.setting("PREFECT_API_URL") == "https://127.0.0.1:4200/api"
    assert pb.setting("PREFECT_API_SSL_CERT_FILE") == "C:\\Prefect\\okx-ca.pem"
    assert pb.setting("PREFECT_API_AUTH_STRING") is None
    monkeypatch.setenv("PREFECT_API_URL", "https://192.0.2.110:4200/api")                 # the environment wins
    assert pb.coordinator("r1") == {"enabled": True, "api_url": "https://192.0.2.110:4200/api", "release_id": "r1"}
    with pytest.raises(pb.BridgeError):
        pb.setting("SOMETHING_ELSE")
    monkeypatch.delenv("PREFECT_API_URL")
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "none"))
    with pytest.raises(pb.BridgeError, match="PREFECT_API_URL is not set"):
        pb.coordinator("r1")
    monkeypatch.setenv("PREFECT_API_URL", "https://8.8.8.8/api")
    with pytest.raises(pb.BridgeError, match="public"):
        pb.coordinator("r1")


def test_b360_review_the_credential_goes_in_its_header_over_https_only_and_never_in_text(tmp_path, rel, monkeypatch,
                                                                                          capsys):
    secret = "worker_peer:s3cr3t-value"
    monkeypatch.setenv("PREFECT_API_AUTH_STRING", secret)
    ca = tmp_path / "okx-ca.pem"
    ca.write_text("pem")
    monkeypatch.setenv("PREFECT_API_SSL_CERT_FILE", str(ca))
    made = []
    monkeypatch.setattr(pb.ssl, "create_default_context", lambda cafile=None: made.append(cafile) or "ctx")
    cfg = {**pb.load(farm(tmp_path, rel)), "api_url": "https://192.0.2.110:4200/api"}
    net = Net((200, {"id": "d1"}), (201, {"id": "run1"}))
    monkeypatch.setattr(pb, "_open", net)
    assert pb.start_run(cfg, "worker_peer", key="r1-worker_peer-1") == "run1"
    import base64
    want = "Basic " + base64.b64encode(secret.encode()).decode()
    assert [h.get("Authorization") for h in net.headers] == [want, want] and net.contexts == ["ctx", "ctx"]
    assert made == [str(ca), str(ca)] and net.reqs[1][2]["idempotency_key"] == "r1-worker_peer-1"
    with pytest.raises(pb.BridgeError, match="only sent over https"):                      # never in the clear
        pb.call(pb.load(farm(tmp_path, rel)), "GET", "/health")
    monkeypatch.setattr(pb, "_open", Net(urllib.error.URLError("refused")))
    with pytest.raises(pb.BridgeError) as error:
        pb.call(cfg, "GET", "/health")
    out = pb.plan(cfg, "worker_peer")
    assert out["settings"]["PREFECT_API_AUTH_STRING"] == "set"
    assert secret not in str(error.value) + json.dumps(out, default=str) + capsys.readouterr().out
    monkeypatch.setenv("PREFECT_API_SSL_CERT_FILE", "okx-ca.pem")
    with pytest.raises(pb.BridgeError, match="absolute"):
        pb.call(cfg, "GET", "/health")


def test_b360_review_the_flow_is_decorated_only_inside_a_prefect_process(monkeypatch):
    """The coordinator imports the bridge for start_run() without importing Prefect; a Prefect worker loading the
    entrypoint (Prefect already imported) gets the flow."""
    import sys
    import types
    assert not hasattr(pb.farm_lease_once, "flow_marker") and pb.ROUTED == ("worker_local", "worker_peer")
    fake = types.ModuleType("prefect")
    fake.flow = lambda **kw: (lambda fn: setattr(fn, "flow_marker", kw) or fn)
    monkeypatch.setitem(sys.modules, "prefect", fake)
    assert pb._flow(lambda release_id, role: None).flow_marker == {"name": pb.FLOW, "validate_parameters": True}
    monkeypatch.delitem(sys.modules, "prefect")
    assert not hasattr(pb._flow(lambda: None), "flow_marker")


@pytest.mark.parametrize("value, ok", [("dep\n", False), ("r1\n", False), (".", False), ("..", False), ("...", False),
                                       ("dep-worker_peer", True), ("a.b", True), ("0f3c2_1", True), (".hidden", True)])
def test_b360_retry_a_prefect_id_is_one_plain_name_never_dots_only_or_with_a_trailing_newline(tmp_path, rel, value, ok):
    """Reject deployment IDs with a trailing newline or a dots-only path segment."""
    if ok:
        assert pb.object_id({"id": value}, "deployment") == value and pb.load(farm(tmp_path, rel, release_id=value))
        return
    with pytest.raises(pb.BridgeError, match="without a valid deployment id"):
        pb.object_id({"id": value}, "deployment")
    with pytest.raises(pb.BridgeError, match="release_id must match"):
        pb.load(farm(tmp_path, rel, release_id=value))
    with pytest.raises(pb.BridgeError, match="release_id must match"):
        pb.coordinator(value)


@pytest.mark.parametrize("fenced", [False, True])
def test_b360_farm_atomic_the_fence_is_asked_after_the_lookup_and_before_any_run(tmp_path, rel, monkeypatch, fenced):
    """A profile change during deployment lookup prevents creation of a run for the stale release."""
    cfg = pb.load(farm(tmp_path, rel))
    net, asked = Net((200, {"id": "d1"}), (201, {"id": "run1"})), []
    monkeypatch.setattr(pb, "_open", net)
    generation = "a" * 64

    def fence():
        asked.append([m for m, *_ in net.reqs])   # what Prefect had been asked when the fence was
        return not fenced
    if fenced:
        with pytest.raises(pb.Fenced, match="no session was requested"):
            pb.start_run(cfg, "worker_peer", key="k", fence=fence, generation=generation)
        assert asked == [["GET"]] and [m for m, *_ in net.reqs] == ["GET"]                # no run was created
        assert issubclass(pb.Fenced, pb.BridgeError)
        return
    assert pb.start_run(cfg, "worker_peer", key="k", fence=fence, generation=generation) == "run1" and asked == [["GET"]]
    assert net.reqs[1][2]["parameters"] == {"release_id": "r1", "role": "worker_peer", "generation": generation}
    seen = {}
    monkeypatch.setattr(pb.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd) or subprocess.CompletedProcess(cmd, 0))
    pb.run_lease(cfg, "r1", "worker_peer", generation)
    assert seen["cmd"][-4:] == ["--prefect", "r1", "--generation", generation]
    for bad in ("A" * 64, "a" * 63, "../x", ""):
        with pytest.raises(pb.BridgeError, match="generation"):
            pb.run_lease(cfg, "r1", "worker_peer", bad)
