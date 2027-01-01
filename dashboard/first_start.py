"""The first start on a new PC: where this folder's dashboard answers, what is here, and what is still missing.

state/dashboard.json holds {"port", "phone", "ready", "id"}: the port it took at its last start, whether another device may open
the page, whether the first setup was finished, and the random number of this copy. The dashboard writes it; the tray reads it.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import socket
from pathlib import Path
from typing import Any, Dict, Optional

PORT, NOTE = 8770, Path("state/dashboard.json")
HISTORY_GB, KEPT_FREE_GB = 55, 60   # what the futures history takes, and what the market store always leaves free
# What OKX's own numbers mean for someone who just typed a key. Any other answer is never shown: it may not be OKX's
MEANING = {"50101": "this key was made for demo trading, not for real trading", "50102": "the clock of this PC is wrong",
           "50105": "the passphrase is wrong", "50110": "this internet address is not on the key's list of IP addresses",
           "50111": "the API key is wrong", "50113": "the secret key is wrong",
           "50119": "this region does not know the key. Check the region, or make a new key"}


def note(root: Path) -> Dict[str, Any]:
    try:
        got = json.loads((Path(root) / NOTE).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def change(root: Path, **more: Any) -> None:
    from engine.core.state import atomic_write

    (Path(root) / NOTE).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(Path(root) / NOTE, json.dumps({**note(root), **more}))


def port(root: Path) -> int:
    got = note(root).get("port")
    return got if type(got) is int and 1024 <= got <= 65535 else PORT


def url(root: Path) -> str:
    return f"http://127.0.0.1:{port(root)}"


def copy_id(root: Path) -> str:
    """This copy of the engine. The folder is in it: a copied folder is another copy."""
    return hashlib.sha256(f"{note(root).get('id')}|{os.path.normcase(Path(root).resolve())}".encode()).hexdigest()


def page(root: Path, path: str = "/", number: Optional[int] = None) -> str:
    """The address to open in a browser. It says whose page it wants: another copy that has the port by now refuses."""
    return f"http://127.0.0.1:{number or port(root)}{path}{'&' if '?' in path else '?'}copy={copy_id(root)}"


def taken(number: int) -> bool:
    """Whether any program has this port, on any address. Windows lets 127.0.0.1 and 0.0.0.0 be taken by two programs, and the
    newer one then gets the older one's visitors, so a plain bind() says nothing. Nothing listens here and nobody is asked."""
    with socket.socket() as probe:
        if os.name == "nt":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            probe.bind(("0.0.0.0", number))
        except OSError:
            return True
    return False


def free_port(root: Path) -> int:
    """The port of last time, so a bookmark stays right; else 8770; else the next free one."""
    return next((p for p in (port(root), *range(PORT, PORT + 50)) if not taken(p)), PORT)


def phone(root: Path) -> bool:
    """Another device may open the page: only when that was turned on here, and only while there is a PIN."""
    from dashboard import gear_pin

    return note(root).get("phone") is True and gear_pin.Gate(root).status()["set"]


def no_model(root: Path) -> bool:
    """Nothing for Demo to trade with: no finished training, no best model, and no books of an earlier Demo."""
    from engine.demo import places, round_accounts

    return not round_accounts.manifests(root) and places.champion(root) is None and not (Path(root) / "logs/paper_lab/lab.json").exists()


def view(root: Path, sources: Any, *, listening: bool) -> Dict[str, Any]:
    """What the setup page shows. Files of this folder only: no internet, no OKX, and never a part of a key."""
    from dashboard import data_jobs, gear_pin, gear_store
    from engine.core import runlock
    from engine.demo import fill_sim

    root = Path(root)
    disk = next(p for p in (sources.market, *sources.market.parents) if p.exists())
    costs, job = fill_sim.load(root / "logs" / "training"), sources.job()
    demo = runlock.lock_path("demo", root)
    return {"ready": note(root).get("ready") is True, "free_gb": shutil.disk_usage(disk).free // 10**9,
            "history_gb": HISTORY_GB, "kept_free_gb": KEPT_FREE_GB, "folder": str(sources.market),
            "here": sources.here(), "first": job.get("first"), "candles": data_jobs.bitcoin_whole(root / "data"),
            "job": job, "refused": sources.job_refused(), "model": not no_model(root),
            "costs": fill_sim.said(costs) if costs.get("starter") else "", "demo": demo.exists() and runlock.is_locked(demo), "live": gear_store.live_running(root),
            "phone": {"on": note(root).get("phone") is True, "pin": gear_pin.Gate(root).status()["set"], "now": listening}}


def test_key(root: Path) -> str:
    """One read of the account's own settings at OKX, and which key that was. Only numbers we know are ever shown."""
    from dashboard.gear_store import Refused
    from engine.core.config import ENV_OVERRIDES

    names = [name for (section, _), name in ENV_OVERRIDES.items() if section == "okx_live" and os.environ.get(name)]
    used = f"Used: {', '.join(names)} of this PC's environment, which goes before the saved key." if names else "Used: the saved key."
    try:
        return f"{_ask_okx(root)} {used}"
    except Refused as refused:
        raise Refused(f"{refused} {used}", refused.code) from None


def _ask_okx(root: Path) -> str:
    import requests

    from dashboard.gear_store import Refused
    from engine.core.config import load_settings
    from engine.market.okx_client import OkxClient, OkxError

    saved = load_settings(Path(root) / "settings.json")["okx_live"]
    client = OkxClient(saved["api_key"], saved["secret_key"], saved["passphrase"], str(saved["base_url"]), env="live", read_only=True)
    if not client.has_credentials:
        raise Refused("There is no complete key yet. Fill in the three parts, press Save, then Test.", 409)
    try:
        about = client.get("/api/v5/account/config", auth=True)[0]
        may = {x.strip() for x in about["perm"].split(",")}
    except OkxError as error:
        code = str(error.code)
        if code == "auth":   # refused here, before it was sent
            raise Refused("Nothing was sent: the saved address is not one of OKX. Choose your region above, then Test again.", 409) from None
        raise Refused(f"OKX refused the key: {MEANING[code]} (number {code})." if code in MEANING else
                      "The key was not accepted, without a reason that is known here. Check the region and the three parts.", 409) from None
    except requests.RequestException as error:
        raise Refused(f"OKX gave no answer ({type(error).__name__}). Check the internet connection and the region.", 503) from None
    except (LookupError, AttributeError, TypeError):
        raise Refused("The answer was not one of OKX. Check the region.", 503) from None
    if "withdraw" in may:
        raise Refused("The key works, but it may withdraw money. Delete it at OKX and make one with only Read and Trade.", 409)
    if "trade" not in may:
        return "The key works, but it may only read. Live also needs Trade."
    return "The key works: it may read and trade, and cannot withdraw." + (
        "" if about.get("ip") else " It works from every internet address. Put your own IP address on it at OKX.")


def act(root: Path, body: Dict[str, Any], *, local: bool) -> str:
    """One button of the setup page. The server has checked the page's token."""
    from dashboard import gear_pin
    from dashboard.gear_store import Refused

    if not local:
        raise Refused("The first setup is done on the PC itself.", 403)
    action = body.get("action")
    if action == "test_key" and body.keys() == {"card", "action"}:
        return test_key(root)
    if action == "ready" and body.keys() == {"card", "action"}:
        change(root, ready=True)
        return "Setup finished. You can open this page again from the tray."
    if action == "phone" and body.keys() == {"card", "action", "on"} and type(body["on"]) is bool:
        if body["on"] and not gear_pin.Gate(root).status()["set"]:
            raise Refused("Set a PIN first.", 409)
        change(root, phone=body["on"])
        return f"Other devices: {'on' if body['on'] else 'off'}, from the next start of the dashboard (tray, Restart dashboard)."
    raise Refused("Invalid request.")
