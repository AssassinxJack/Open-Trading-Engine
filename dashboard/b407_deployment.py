"""The  paper deployment and exam readout for Training and Home."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from dashboard import b406_api
from dashboard.b406_api import _read
from engine.learning import learned_loop
from tools import live_copy


@lru_cache(maxsize=8)
def _legacy_digest(path, mtime_ns, size):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()[:8]


def _bundle_report(root, pin, books, *, legacy=False):
    if not pin:
        return {"bundle": None, "accounts": [], "strategies": []}
    if legacy:
        path = root / "models" / "lightgbm_all_auto_bodem.json"
        members = [a for a in books.values() if a.get("model_hash") == pin and a.get("challenger")]
        strategies = learned_loop.model_strategies(path)
        exam = "Passed" if _read(path).get("final_exam", {}).get("passed") else "Legacy record"
        comparison, verified = {}, None
    else:
        folder = learned_loop.bundle_path(root, pin)
        members = [a for a in books.values() if a.get("b406_bundle") == pin]
        strategies = learned_loop.model_strategies(folder / "entry.json")
        result = _read(folder / "exam.json")
        comparison = _read(folder / "comparison.json")
        _, passed, accepted = learned_loop.evidence(root, pin)
        receipt = _read(folder / "demo.json")
        rejected = (passed and receipt.get("bundle") == pin and receipt.get("status") == "rejected"
                    and receipt.get("exam_sha256") == learned_loop._digest(passed))
        verified = accepted or (receipt if rejected else None)
        if result.get("verdict") == "passed" and result.get("exit_verdict") == "failed":
            exam = "Exit exam failed"
        else:
            exam = {"passed": "Passed", "failed": "Failed"}.get(result.get("verdict"), "Waiting")
        if comparison.get("status") == "lost":
            exam = "Did not qualify"
        elif comparison.get("status") == "ineligible" or _read(folder / "bundle.json").get("entry_only"):
            exam = "Ineligible"
    accounts = sorted(a["name"] for a in members if not any(a.get(k) for k in ("blown", "retiring", "drain_only")))
    closed = sum(a.get("trades", 0) for a in members)
    net = round(sum(a.get("realized", 0) for a in members), 2)
    if legacy:
        status = "Trading" if accounts else "Waiting for accounts"
    elif verified and verified.get("bundle") == pin and verified.get("status") in ("accepted", "rejected"):
        status = "Accepted" if verified["status"] == "accepted" else "Rejected"
    elif accounts:
        status = "Collecting paper results"
    else:
        status = "Waiting for accounts"
    return {"bundle": pin, "accounts": accounts, "strategies": list(strategies), "exam": exam,
            "exam_reason": comparison.get("reason"), "result": {"status": status, "closed": closed, "net": net}}


def _deployment(root, deployed):
    root = Path(root)
    pin = deployed["demo"]["bundle"]
    books = live_copy.accounts(root / "logs" / "paper_lab")
    legacy = None
    if pin is None:
        file = root / "models" / "lightgbm_all_auto_bodem.txt"
        try:
            stat = file.stat()
            legacy = _legacy_digest(file, stat.st_mtime_ns, stat.st_size)
        except OSError:
            pass
    demo = _bundle_report(root, pin or legacy, books, legacy=bool(legacy))
    pending = learned_loop.pending_bundle(root)
    newest = learned_loop.candidate_bundle(root) or pending
    candidate = _bundle_report(root, newest, books) if newest and newest != pin else None
    pending_demo = _bundle_report(root, pending, books) if pending and pending not in (pin, newest) else None
    return {**deployed, "demo": demo, "candidate": candidate, "pending_demo": pending_demo}


def deployment(root, pin=None):
    return _deployment(root, b406_api.deployment(root, pin))


def _augment(root, report):
    deployed = _deployment(root, report["deployment"])
    report = {**report, "deployment": deployed, "strategies": deployed["demo"]["strategies"]}
    if not report["bundle"] and deployed["demo"]["bundle"]:
        report["loop"] = {**report["loop"], "text": "The legacy LightGBM champion trades in Demo."}
    return report


def attach(root, payload):
    view = b406_api.attach(root, payload)
    view["champion"] = _augment(root, view["champion"])
    return view
