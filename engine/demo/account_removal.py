"""The owner deletes a paper account. The dashboard writes the request; Demo, the only writer of its books, carries it out:
no new entries, its paper positions closed at the quote through the ordinary retirement, then into the archive. Its closed
trades stay there, because training learns from them. An account Live follows, or others are measured against, is kept."""

import json
from pathlib import Path
import time

from engine.core.state import atomic_write
from engine.learning import paper_experiments as experiments

REQUESTS = Path("logs") / "paper_lab" / "removals.json"


def requests(root):
    """[{"name", "since_ms", "asked_ms", "who"}]: which exact account, never one that later gets the same name."""
    try:
        got = json.loads((Path(root) / REQUESTS).read_bytes())
    except FileNotFoundError:
        return []
    rows = got.get("requests") if isinstance(got, dict) else None
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get("name"), str) or type(r.get("since_ms")) is not int
                                         or type(r.get("asked_ms")) is not int for r in rows):
        raise ValueError("the list of accounts to delete is damaged")
    return rows


def ask(root, account, who):
    row = {"name": account["name"], "since_ms": account["since_ms"], "asked_ms": int(time.time() * 1000), "who": who}
    kept = [r for r in requests(root) if (r["name"], r["since_ms"]) != (row["name"], row["since_ms"])]
    atomic_write(Path(root) / REQUESTS, json.dumps({"requests": [*kept, row]}))


def _live_names(root):
    """The Demo accounts Live's own files name: approved, displaced, running, last started or followed."""
    from tools import live_copy

    root = Path(root)
    names = {ref["name"] for ref in live_copy.retained_references(root).values()}
    saved, state = live_copy.saved_choice(root, strict=True), root / "state"
    models = {(doc.get("saved_model") or {}).get("model") for doc in (saved, saved.get("previous_choice") or {})}
    followed = experiments.read(state / "live_state.json", {}).get("b240_follow") or {}
    running = live_copy.running_choice(root)
    for doc in (saved, followed, running.get("pick") or {}, *(experiments.read(state / name, {}) for name in ("live_last_start.json", "live_next.json"))):
        pick = doc.get("pick") if isinstance(doc.get("pick"), dict) else {}
        models |= {pick.get("model"), doc.get("model")}
        names |= {name for name in (doc.get("account"), doc.get("name"), *(pick.get("accounts") or ())) if isinstance(name, str)}
    return names, models


def blocked(root, accounts, account):
    """Why this account cannot be deleted now, or None. accounts: every account in Demo's books."""
    from tools import live_copy

    name = account["name"]
    if account.get("control") or account.get("pair_of"):
        return "It is a fixed comparison account: the other accounts are measured against it."
    if twin := next((a["name"] for a in accounts if a.get("twin_of") == name), None):
        return f"The account {twin} copies its trades. Delete that one first."
    if account.get("three_level"):
        return "It is one half of a pair that Demo makes again by itself."
    try:
        names, models = _live_names(root)
    except (OSError, ValueError, AttributeError, TypeError):
        return "Live's own choice cannot be read now, so it is not certain that Live can do without it."
    if name in names or live_copy.approval_key(account) in models:
        return "Live follows it, or is approved to: Live needs its decisions and its exits. Choose another account for Live first and start that one."
    return None
