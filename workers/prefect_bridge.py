"""Optional Prefect 3 bridge: POOL_LEAD's commissioned Prefect server starts the packaged native runner on a worker.

Default OFF: nothing here is needed by the controller or the workers (the authenticated spool works alone).
Standard library only; `prefect` is imported only inside the flow body on a worker. It never starts or registers a
worker, never creates a pool or queue, never touches the firewall, and reads only the farm JSON's "prefect" object and
Prefect's own settings.

the Engine route: the coordinator (controller.prefect_wake) asks the commissioned pool ComputeCluster, in
the worker role's own queue (worker_local, worker_peer), for one run of deployment lease-<release>-<role>, where <release> is the
coordinator's verified worker release. The flow runs only the fixed runner of the worker's pinned release with
`work --prefect <release>`: the runner refuses unless its own verified manifest is that release, then works the same
spool as the native runner (heartbeat, input proofs, leases, results) until it is idle. A worker whose farm JSON
has prefect.enabled takes leases only that way (its scheduled runner refuses to start), so each lease has one
execution path; runner.lock keeps one runner per worker folder either way.

Settings (never arguments, never written, never printed): PREFECT_API_URL (the coordinator's API; private, loopback or
Tailscale only), PREFECT_API_SSL_CERT_FILE (the private CA) and PREFECT_API_AUTH_STRING (this machine's own Basic
credential, sent only over https), each from the environment, else the active Prefect profile, as Prefect reads them.

CLI (python -I prefect_bridge.py <cmd> --farm <absolute farm.json> [--role worker_local|worker_peer] [--apply]); worker_local only with
the farm JSON's "lane": "remote":
  plan       print the validated plan, no network (works while disabled)
  setup      read only: does the commissioned pool have this role's queue, and is it paused
  deploy     version-targeted deployment for (release_id, role) in ComputeCluster/<role>; dry run unless --apply
  trigger    ONE bounded REST request creating one flow run; dry run unless --apply
  run-lease  worker side: run the fixed runner's Prefect session (also what the deployed flow does)
Worker env (locally provisioned, in the Prefect worker's launcher): OKX_FARM_CONFIG = absolute farm.json on that machine."""
import argparse
import base64
import ipaddress
import json
import os
import re
import ssl
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))

FLOW = "okx-farm-lease"
POOL = "ComputeCluster"   # Configured Prefect pool for the worker queues.
ENGINE_QUEUE = "engine-pool"
ROLES = ("worker_peer",)         # Only remote workers run on this pool.
# The local role can use Prefect when configured as a remote worker.
REMOTE_ONLY = ("worker_local",)
ROUTED = (*REMOTE_ONLY, *ROLES)   # The queues a coordinator may route leases to
KEYS = {"enabled", "api_url", "allowed_hosts", "role", "release_id", "release_dir", "runner_python", "timeout_s"}
SETTINGS = ("PREFECT_API_URL", "PREFECT_API_SSL_CERT_FILE", "PREFECT_API_AUTH_STRING")
ID = re.compile(r"(?!\.+\Z)[A-Za-z0-9._-]{1,64}\Z")   # \Z, never a trailing newline; never only dots
HOST = re.compile(r"[a-z0-9.-]{1,253}\Z")
RUNNER = Path("tools/worker_farm/runner.py")
BRIDGE = "tools/worker_farm/prefect_bridge.py"
MAX_BODY = 1 << 20
CGNAT = ipaddress.ip_network("100.64.0.0/10")  # Tailscale


class BridgeError(Exception):
    pass


class Fenced(BridgeError):
    """start_run's fence refused the run before it was created (the profile moved on)."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


def _open(req, timeout, context=None):  # tests replace this
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect,
                                       urllib.request.HTTPSHandler(context=context)).open(req, timeout=timeout)


def setting(name):
    """One of Prefect's own settings as this machine has it: the environment, else the active profile
    (PREFECT_HOME, default ~/.prefect, profiles.toml). None when unset."""
    if name not in SETTINGS:
        raise BridgeError(f"unknown setting {name}")
    if os.environ.get(name):
        return os.environ[name]
    try:
        import tomllib
        home = Path(os.environ.get("PREFECT_HOME") or Path.home() / ".prefect")
        profiles = tomllib.loads((home / "profiles.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError, ImportError):
        return None
    active = os.environ.get("PREFECT_PROFILE") or profiles.get("active") or "ephemeral"
    value = ((profiles.get("profiles") or {}).get(active) or {}).get(name)
    return str(value) if value not in (None, "") else None


def _tls(url):
    """The https context: Prefect's PREFECT_API_SSL_CERT_FILE (the private CA) when set, else Windows' own store."""
    if not url.startswith("https:"):
        return None
    ca = setting("PREFECT_API_SSL_CERT_FILE")
    if ca and not os.path.isabs(ca):
        raise BridgeError("PREFECT_API_SSL_CERT_FILE must be an absolute path")
    try:
        return ssl.create_default_context(cafile=ca or None)
    except (OSError, ssl.SSLError) as e:
        raise BridgeError(f"the Prefect CA file cannot be used ({type(e).__name__})") from None


def _auth(url):
    """Authorization from this machine's own PREFECT_API_AUTH_STRING, as Prefect sends it; never over plain http."""
    secret = setting("PREFECT_API_AUTH_STRING")
    if not secret:
        return {}
    if not url.startswith("https:"):
        raise BridgeError("a Prefect credential is only sent over https")
    return {"Authorization": "Basic " + base64.b64encode(secret.encode("utf-8")).decode("ascii")}


def dep_name(cfg, role):
    return f"lease-{cfg['release_id']}-{role}"


def _role(role, remote=False):
    if role not in ROLES and not (remote and role in REMOTE_ONLY):
        raise BridgeError(f"role must be one of {ROLES}" + ("" if remote else
                                                             ', or worker_local with the farm JSON\'s "lane": "remote"'))
    return role


def _abs(p, what):
    p = str(p)
    if not os.path.isabs(p) or ".." in Path(p).parts:
        raise BridgeError(f"{what} must be an absolute path without '..'")
    return Path(p)


def check_url(url, allowed):
    u = urllib.parse.urlsplit(str(url))
    try:
        u.port
    except ValueError:
        raise BridgeError("api_url port is invalid")
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise BridgeError("api_url must be http(s)://host[:port]/api without credentials or query")
    if u.path.rstrip("/") != "/api":
        raise BridgeError("api_url path must be /api")
    host = u.hostname.lower()
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if not (ip.is_private or ip.is_loopback or ip in CGNAT):
            raise BridgeError("api_url IP is not private/loopback/Tailscale: public servers are refused")
    elif host not in allowed:
        raise BridgeError("api_url host is not in allowed_hosts")
    return f"{u.scheme}://{u.netloc.lower()}/api"


def load(farm):
    """Validated config dict from the farm JSON's "prefect" object; None when absent."""
    p = _abs(farm, "--farm")
    try:
        whole = json.loads(p.read_text(encoding="utf-8"))
        raw = whole.get("prefect")
    except (OSError, ValueError, AttributeError) as e:
        raise BridgeError(f"farm config unreadable: {e}")
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - KEYS:
        raise BridgeError(f"prefect keys must be within {sorted(KEYS)}")
    allowed = raw.get("allowed_hosts", [])
    if not isinstance(allowed, list) or not all(isinstance(h, str) and HOST.match(h) for h in allowed):
        raise BridgeError("allowed_hosts must be lowercase hostnames")
    if any(_is_ip(h) for h in allowed):
        raise BridgeError("allowed_hosts holds hostnames only; private IP literals need no entry")
    cfg = {
        "enabled": raw.get("enabled") is True,
        "api_url": check_url(raw.get("api_url", ""), allowed),
        "release_id": raw.get("release_id", ""),
        "release_dir": _abs(raw.get("release_dir", ""), "release_dir"),
        "timeout_s": raw.get("timeout_s", 3600),
        "farm": p,
    }
    if not ID.match(str(cfg["release_id"])):
        raise BridgeError("release_id must match [A-Za-z0-9._-]{1,64}")
    if not isinstance(cfg["timeout_s"], int) or isinstance(cfg["timeout_s"], bool) or not 10 <= cfg["timeout_s"] <= 86400:
        raise BridgeError("timeout_s must be an integer 10..86400")
    cfg["remote"] = whole.get("lane") == "remote"
    if "role" in raw:
        cfg["role"] = _role(raw["role"], cfg["remote"])
    if "runner_python" in raw:
        cfg["runner_python"] = _abs(raw["runner_python"], "runner_python")
    return cfg


def coordinator(release_id):
    """The coordinator's own config: its PREFECT_API_URL (loopback on POOL_LEAD, so no credential needed) and
    the release its verified worker manifest names. Nothing else is read."""
    if not ID.match(str(release_id)):
        raise BridgeError("release_id must match [A-Za-z0-9._-]{1,64}")
    url = setting("PREFECT_API_URL")
    if not url:
        raise BridgeError("PREFECT_API_URL is not set. Prefect workers are off.")
    return {"enabled": True, "api_url": check_url(url, []), "release_id": release_id}


def _is_ip(h):
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def need(cfg):
    if cfg is None or not cfg["enabled"]:
        raise BridgeError("prefect bridge is off (farm JSON prefect.enabled must be true)")
    return cfg


def call(cfg, method, path, body=None, ok=(200, 201), timeout=15):
    """One bounded JSON request to the allowlisted Prefect API; returns (status, json). The credential goes in its
    header only; no error text carries it."""
    data = None if body is None else json.dumps(body).encode()
    url = cfg["api_url"]
    req = urllib.request.Request(url + path, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          **_auth(url)})
    try:
        with _open(req, timeout, _tls(url)) as r:
            status, raw = r.status, r.read(MAX_BODY + 1)
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read(MAX_BODY + 1)
    except (urllib.error.URLError, OSError) as e:
        raise BridgeError(f"prefect request failed ({type(e).__name__}: {getattr(e, 'reason', e)})")
    if len(raw) > MAX_BODY:
        raise BridgeError("prefect response too large")
    try:
        out = json.loads(raw) if raw else None
    except ValueError:
        raise BridgeError("prefect response is not JSON")
    if status not in ok and not (status == 404 and method == "GET"):
        raise BridgeError(f"prefect answered {status} for {method} {path}")
    return status, out


def object_id(answer, what):
    """The id of the object Prefect answered with; a reply without a well-formed one is a BridgeError (the
    coordinator records it), never a KeyError or TypeError past the bridge's error handling."""
    got = answer.get("id") if isinstance(answer, dict) else None
    if not isinstance(got, str) or not ID.match(got):
        raise BridgeError(f"prefect answered without a valid {what} id")
    return got


def plan(cfg, role):
    from tools.paths import real_file

    api = cfg["api_url"]
    release_dir = Path(cfg["release_dir"])
    bridge = real_file(release_dir / BRIDGE).relative_to(release_dir).as_posix()
    return {
        "enabled": cfg["enabled"], "api_url": api, "role": role, "pool": POOL, "queue": role,
        "deployment": f"{FLOW}/{dep_name(cfg, role)}", "release_dir": str(cfg["release_dir"]),
        "entrypoint": f"{bridge}:farm_lease_once",
        "settings": {name: ("set" if setting(name) else "not set") for name in SETTINGS},   # never a value
        "owner_runs_on_worker": [
            f"the commissioned worker: prefect worker start --pool {POOL} --work-queue {role} (already running)",
            f"its launcher also sets OKX_FARM_CONFIG=<absolute farm.json on the {role} machine>",
        ],
        "setup_checks": f"GET /work_pools/{POOL}/queues/{role} (read only; nothing is created)",
    }


def setup(cfg, role, apply):
    """Read only. The pool and its queues are commissioned on POOL_LEAD; this only says whether the role's
    queue is there and paused (Prefect readiness)."""
    need(cfg)
    p = plan(cfg, role)
    if apply:
        st, queue = call(cfg, "GET", f"/work_pools/{POOL}/queues/{role}")
        p["queue_exists"] = st != 404
        p["queue_paused"] = bool((queue or {}).get("is_paused")) if st != 404 else None
    return p


def deploy(cfg, role, apply):
    need(cfg)
    p = plan(cfg, role)
    if apply:
        _, flow = call(cfg, "POST", "/flows/", {"name": FLOW})
        _, dep = call(cfg, "POST", "/deployments/", {
            "name": dep_name(cfg, role), "flow_id": object_id(flow, "flow"), "work_pool_name": POOL,
            "work_queue_name": role,
            "path": p["release_dir"], "entrypoint": p["entrypoint"],
            "pull_steps": [{"prefect.deployments.steps.set_working_directory": {"directory": str(cfg["release_dir"])}}],
            "parameter_openapi_schema": {"type": "object", "additionalProperties": False,
                                         "properties": {"release_id": {"type": "string"}, "role": {"type": "string"},
                                                        "generation": {"type": "string"}},   # Farm atomic
                                         "required": ["release_id", "role"]},
            "enforce_parameter_schema": True, "tags": [cfg["release_id"], role], "job_variables": {},
        })
        p["deployment_id"] = object_id(dep, "deployment")
    return p


def start_run(cfg, role, key=None, fence=None, generation=None):
    """One flow run of this release's deployment for the role (its queue in ComputeCluster); returns its id. No
    job_variables, no command, no queue override: the run can only do what the deployment says. key: Prefect's
    idempotency key, so one wake asked twice is one run. fence is asked after Prefect named the
    deployment, however late it answered, and before the run is created: False creates nothing (Fenced). generation:
    the coordinator's session ticket, passed to the run, which the worker's runner checks when the session starts."""
    st, dep = call(cfg, "GET", f"/deployments/name/{FLOW}/{dep_name(cfg, role)}")
    if st == 404:
        raise BridgeError("deployment missing: run `deploy --apply` for this release and role first")
    deployment = object_id(dep, "deployment")
    if fence is not None and not fence():
        raise Fenced("the worker profile changed while Prefect was asked; no session was requested")
    ticket = {"generation": generation} if generation else {}
    _, run = call(cfg, "POST", f"/deployments/{deployment}/create_flow_run", {
        "parameters": {"release_id": cfg["release_id"], "role": role, **ticket},
        "idempotency_key": key or uuid.uuid4().hex, "tags": [cfg["release_id"], role]})
    return object_id(run, "flow run")


def trigger(cfg, role, apply):
    need(cfg)
    p = plan(cfg, role)
    if apply:
        p["flow_run_id"] = start_run(cfg, role)
    return p


def run_lease(cfg, release_id=None, role=None, generation=None):
    """Worker side. Parameters from Prefect are only compared with the LOCAL locally provisioned config; the runner then
    binds the release to its own verified manifest (`work --prefect <release>`) and works the spool until idle.
    farm atomic: a coordinator's run names its ticket (`--generation`); the runner starts only while that ticket is the
    coordinator's current one for this worker."""
    need(cfg)
    if "role" not in cfg or "runner_python" not in cfg:
        raise BridgeError("worker config needs role and runner_python")
    if release_id is not None and release_id != cfg["release_id"]:
        raise BridgeError("release_id does not match this worker's pinned release")
    if role is not None and role != cfg["role"]:
        raise BridgeError("role does not match this worker's role")
    if generation is not None and not re.fullmatch(r"[0-9a-f]{64}", str(generation)):
        raise BridgeError("generation must be the coordinator's 64-hex session ticket")
    rel = cfg["release_dir"].resolve()
    runner = (rel / RUNNER).resolve()
    if not runner.is_relative_to(rel) or not runner.is_file():
        raise BridgeError("fixed runner missing in the pinned release")
    if not cfg["runner_python"].is_file():
        raise BridgeError("runner_python missing")
    cmd = [str(cfg["runner_python"]), "-I", str(runner), "work", "--farm", str(cfg["farm"]), "--prefect",
           cfg["release_id"], *(["--generation", generation] if generation is not None else [])]
    env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP") if k in os.environ}   # no Prefect setting passes
    try:
        r = subprocess.run(cmd, shell=False, cwd=str(rel), env=env, timeout=cfg["timeout_s"])
    except subprocess.TimeoutExpired:
        raise BridgeError("runner timed out")
    if r.returncode:
        raise BridgeError(f"runner exited {r.returncode}")
    return {"returncode": 0, "cmd": cmd}


def _flow(fn):
    # Decorated only inside a Prefect process (a worker loading the deployment's entrypoint has imported prefect); the
    # coordinator imports this module for start_run() without importing Prefect.
    if sys.modules.get("prefect") is None:   # not imported, or blocked
        return fn
    from prefect import flow
    return flow(name=FLOW, validate_parameters=True)(fn)


@_flow
def farm_lease_once(release_id: str, role: str, generation: str = ""):
    if role == ENGINE_QUEUE:
        from tools.worker_farm import controller

        root = os.environ.get("OKX_POOL_ROOT")
        if not root or not Path(root).is_absolute():
            raise BridgeError("The Engine queue requires its coordinator's OKX_POOL_ROOT")
        controller.grant_pool_session(Path(root), release_id, generation)
        return {"release": release_id, "generation": generation}
    farm = os.environ.get("OKX_FARM_CONFIG", "")
    return run_lease(load(farm), release_id, role, generation or None)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="prefect_bridge")
    ap.add_argument("cmd", choices=("plan", "setup", "deploy", "trigger", "run-lease", "pool-deploy"))
    ap.add_argument("--farm")
    ap.add_argument("--pool-root", type=Path)
    ap.add_argument("--role")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "pool-deploy":
            from tools.worker_farm import controller, release

            if not a.pool_root or not a.pool_root.is_absolute():
                raise BridgeError("pool-deploy requires an absolute --pool-root")
            profile = controller.membership(a.pool_root)
            if not profile or profile["schema"] != controller.POOL_SCHEMA:
                raise BridgeError("The B363 coordinator profile is required")
            manifest = release.verify(profile["release"])
            cfg = {**coordinator(manifest["release_id"]), "release_dir": profile["release"]}
            if a.apply:
                status, queue = call(cfg, "GET", f"/work_pools/{POOL}/queues/{ENGINE_QUEUE}")
                if status != 200 or not isinstance(queue, dict) or queue.get("is_paused") is not True:
                    raise BridgeError("Create the dedicated Engine queue paused before deploying")
            print(json.dumps(deploy(cfg, ENGINE_QUEUE, a.apply), default=str))
            return 0
        if not a.farm:
            raise BridgeError("--farm is required")
        cfg = load(a.farm)
        if cfg is None:
            raise BridgeError("no prefect object in the farm JSON (bridge is off)")
        if a.cmd == "run-lease":
            out = run_lease(cfg)
        else:
            role = _role(a.role or "", cfg["remote"])
            out = plan(cfg, role) if a.cmd == "plan" else {"setup": setup, "deploy": deploy, "trigger": trigger}[a.cmd](cfg, role, a.apply)
    except (BridgeError, OSError, ValueError, RuntimeError) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(out, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
