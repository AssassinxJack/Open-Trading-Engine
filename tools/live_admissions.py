"""Persist one automatic admission for each exact eligible frozen Live version."""
from __future__ import annotations

import json
from pathlib import Path

import runlock
from state import atomic_write
from tools import demo_live_shadow, manifest

REGISTRY = Path("state/live_admissions.json")


def admitted(root):
    """Read the recorded versions without treating a damaged registry as empty."""
    path = Path(root) / REGISTRY
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if body.get("schema") != 1 or not isinstance(body.get("versions"), dict):
        raise ValueError("invalid Live admission registry")
    for version_id, row in body["versions"].items():
        if row.get("binding", {}).get("id") != version_id:
            raise ValueError("Live admission registry does not bind its version")
    return body["versions"]


def admit(root, *, running_live, executable_recipes, experiment, account, parity, gates, asof_ms):
    """Recheck sourced evidence and binding, then durably admit into the running engine's version list."""
    result = demo_live_shadow.report(experiment=experiment, account=account, parity=parity, gates=gates, asof_ms=asof_ms)
    if not result["eligible"]:
        return {**result, "admitted": False}
    if running_live is not True:
        return {**result, "status": "WAIT", "admitted": False, "reasons": ["the Live engine has not started"]}
    binding = result["binding"]
    expected = experiment["definition"]["exit_recipes"]
    if not isinstance(executable_recipes, dict) or any(executable_recipes.get(name) != recipe for name, recipe in expected.items()):
        return {**result, "status": "WAIT", "admitted": False, "reasons": ["the running executor cannot prove every frozen exit"]}
    path = Path(root) / REGISTRY
    lock = runlock.acquire(path.with_suffix(".lock"))
    if lock is None:
        return {**result, "status": "WAIT", "admitted": False, "reasons": ["the Live admission registry is busy"]}
    try:
        versions = admitted(root)
        version_id = binding["id"]
        if existing := versions.get(version_id):
            if existing["binding"] != binding:
                return {**result, "status": "WAIT", "admitted": False,
                        "reasons": ["the frozen version already has another account lineage"]}
            return {**result, "status": "ALREADY_ADMITTED", "admitted": True, "record": existing}
        record = {"binding": binding, "admitted_ms": asof_ms, "exit_recipes_sha256": manifest.digest(expected),
                  "fit_and_validation": {name: gates[name]["evidence_id"] for name in ("technical", "b152", "forward", "b41")},
                  "equity": result["equity"], "parity_evidence": parity["evidence_id"],
                  "risk_evidence": gates["shared_risk"]["evidence_id"]}
        versions[version_id] = record
        atomic_write(path, json.dumps({"schema": 1, "versions": versions}, sort_keys=True, allow_nan=False))
        return {**result, "status": "ADMITTED", "admitted": True, "record": record}
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return {**result, "status": "WAIT", "admitted": False, "reasons": [f"registry unavailable ({type(error).__name__})"]}
    finally:
        runlock.release(lock)
