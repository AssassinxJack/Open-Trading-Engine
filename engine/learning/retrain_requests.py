"""Flag a Demo account that has gone more than 24 hours without an executed entry. When its
strategy had valid signals that never became an entry, a request goes to the next round's strategy search
(tools/evolve.py, B131, level 3 of B310), which re-searches that strategy's entry filters and exit. A version proven there
on unseen trades is frozen and offered to Demo by the existing B179 path (strategy_selector discoveries, paper_experiments),
next to the old account, which stays unchanged as its static control. No second search is built.

Reads B186's diagnosis (tools/demo_inactivity.py); writes only logs/training/retrain_requests.json. Never changes an
account, a risk value or Live. "No valid signal" is a reason, not a fault, and sends nothing: a search of a strategy's
filters cannot make signals. A request is taken by one round only; the account is sent again only after another full idle
day after that search. Every function here keeps its errors to itself: a failure never stops a round or Demo.
"""
from __future__ import annotations

import json
from pathlib import Path

from state import atomic_write

FILE = "retrain_requests.json"
IDLE_MS = 86_400_000
SEND = ("strict filter", "unexplained", "pending")   # signals came, none became an entry: the strategy's own settings
from engine.learning.train_all_strategies import STRATEGIES as SEARCHABLE  # noqa: E402  every champion strategy, including new ones


def path(root):
    return Path(root) / "logs" / "training" / FILE


def read(root):
    try:
        got = json.loads(path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _accounts(doc):
    got = doc.get("accounts")
    return {k: v for k, v in got.items() if isinstance(v, dict)} if isinstance(got, dict) else {}


def _verdict(d):
    """(send to Training, the reason in plain words)."""
    klass, why, strategy = d.get("class"), d.get("reason") or "", d.get("strategy")
    if klass == "no genuine opportunities":
        return False, f"no valid signal: a reason, not a fault ({why})"
    if klass not in SEND:
        return False, f"{klass}: {why}; not a strategy setting, nothing sent"
    if strategy not in SEARCHABLE:
        return False, f"{why}; the strategy search cannot vary {strategy} yet, nothing sent"
    return True, f"{why}; sent to Training to re-search its entry and exit settings"


def flag(root, now, diags=None):
    """Flag every Demo account more than 24 h without an entry (nothing held open). "done", "skipped" or "failed"."""
    try:
        now_ms = int(now * 1000)
        if diags is None:
            from tools import demo_inactivity
            diags = demo_inactivity.diagnose(root, now)
        if not diags:
            return "skipped"   # unreadable books: judge nothing
        doc = read(root)
        old, out = _accounts(doc), {}
        for d in diags.values():
            idle = d.get("idle_s")
            if idle is None or idle * 1000 <= IDLE_MS or d.get("class") == "open exposure":
                continue
            send, why = _verdict(d)
            prev = old.get(d["account"], {})
            row = {k: prev[k] for k in ("round", "searched_ms", "answer") if k in prev}
            row.update(strategy=d.get("strategy"), cls=d.get("class"), reason=why, idle_h=round(idle / 3600, 1),
                       flagged_ms=prev.get("flagged_ms") or now_ms, status="logged")
            if send:
                searched = prev.get("searched_ms") if isinstance(prev.get("searched_ms"), int) else 0
                if prev.get("status") == "searched" and now_ms - searched < IDLE_MS:
                    row["status"] = "searched"   # one round has it; again only after another full idle day
                else:
                    row["status"] = "waiting"
                    if prev.get("status") != "waiting":
                        row["flagged_ms"] = now_ms
            out[d["account"]] = row
        if out == old:
            return "skipped"
        atomic_write(path(root), json.dumps({"schema": 1, "made_ms": now_ms, "accounts": out}, sort_keys=True) + "\n")
        return "done"
    except Exception:   # noqa: BLE001  a flag must never stop Demo's diagnosis or a round
        return "failed"


# shortcut: the dashboard's flag and the round's take can overlap; the loser re-sends one request once more. A lock if seen.
def take(root, round_id, now):
    """{account: strategy} of the waiting requests, each marked as taken by this round. {} on any failure."""
    try:
        flag(root, now)
        doc = read(root)
        rows, got = _accounts(doc), {}
        for name, row in rows.items():
            if row.get("status") == "waiting" and row.get("strategy") in SEARCHABLE:
                row.update(status="searched", round=str(round_id), searched_ms=int(now * 1000), answer="searching")
                got[name] = row["strategy"]
        if got:
            atomic_write(path(root), json.dumps({**doc, "accounts": rows}, sort_keys=True) + "\n")
        return got
    except Exception:   # noqa: BLE001  the round goes on without B319
        return {}


def answer(root, round_id, answers):
    """Write the round's answer per strategy (proven, rejected or not enough evidence yet) on its requests."""
    try:
        doc = read(root)
        rows = _accounts(doc)
        hit = False
        for row in rows.values():
            if row.get("status") == "searched" and row.get("round") == str(round_id):
                row["answer"] = answers.get(row.get("strategy")) or "the strategy search did not finish"
                hit = True
        if hit:
            atomic_write(path(root), json.dumps({**doc, "accounts": rows}, sort_keys=True) + "\n")
    except Exception:   # noqa: BLE001  the round goes on without B319
        pass
