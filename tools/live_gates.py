"""Record per-version Live gates using the exact frozen policy’s Demo equity, research evidence, and any required final exam."""
from __future__ import annotations

import json
from pathlib import Path

from state import atomic_write
from tools import demo_live_shadow as shadow, evidence

HOME = "logs/paper_lab/live_gates"
OWNED = ("b152", "forward", "b41")
RESEARCH = "logs/training/strategy_selector.json"
NO_EXAM = ("variant", "b131")   # Variant and recipe versions are exempt from the final exam.
RULE = "Demo evidence requires an account-wide net return above 5%, with no minimum elapsed time."
LOOK = "B229 Demo own trades"


def _json(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def training_key(root, record):
    """The research key whose frozen definition is this exact version (policy hash and freeze time), or None."""
    results = _json(Path(root) / RESEARCH).get("research_results") or {}
    keys = [k for k, r in results.items() if isinstance(r, dict) and r.get("policy_hash") == record.get("policy_hash")
            and r.get("freeze_ms") == record.get("frozen_ms")]
    return keys[0] if len(keys) == 1 else None


def receipts(root, record, binding, equity, asof_ms):
    """({gate: receipt} the evidence passes, {gate: why not yet}, {gate: why rejected}). equity: _equity of the
    version's own Demo account at asof_ms, or None when its history cannot be certified."""
    root = Path(root)
    lines = evidence.newest(evidence.read(root / "logs" / "training"))
    out, gaps, failed = {}, {}, {}
    key = training_key(root, record)
    looks = [r for r in lines if key and r.get("candidate_id") == key and r.get("post_freeze") is True
             and r.get("what") != "final exam"]
    if any(r.get("label") == "credible negative" for r in looks):
        failed["b152"] = "a formal post-freeze look of this exact version is credible negative"
    first = binding["started_ms"]   # The Demo account's start, after the freeze (binding checks that order)
    if equity is None:
        gaps["b152"] = gaps["forward"] = "the version's own Demo account history is not certified yet"
    elif not (equity["profit_pass"] and equity["loss_pass"]):
        gaps["b152"] = gaps["forward"] = (f"own Demo account {equity['net_return_pct']:.2f}% net, worst drop "
                                          f"{equity['worst_loss_from_start_pct']:.2f}% (needs >{float(shadow.PROFIT):.0%} "
                                          f"and <{float(shadow.LOSS):.0%})")
    else:
        line = evidence.line(LOOK, record["id"], None, code_hash=record.get("policy_hash"),
                             freeze_time=binding["frozen_ms"], data_window=[first, None], post_freeze=True,
                             cost_column="paper", compared_to="zero")
        evidence.append(root / "logs" / "training", [line], asof_ms)   # one look per version; a rerun adds none
        proof = {"status": "passed", "binding": binding, "evidence_id": line["id"], "at_ms": asof_ms, "rule": RULE,
                 "net_return_pct": equity["net_return_pct"], "worst_loss_from_start_pct": equity["worst_loss_from_start_pct"]}
        out["b152"] = proof
        out["forward"] = {**proof, "window_ms": [first, asof_ms], "against_zero": True, "against_champion": True}
    if record.get("kind") in NO_EXAM:
        out["b41"] = {"status": "not_applicable", "reason": RULE + ": variant and recipe versions sit no exam",
                      "binding": binding, "evidence_id": "B229 owner rule", "at_ms": binding["frozen_ms"]}
        return out, gaps, failed
    sat = [r for r in lines if r.get("what") == "final exam" and r.get("exam_sat") is True
           and r.get("code_hash") == record.get("policy_hash")]
    exams = [r for r in sat if r.get("label") == "credible positive"]
    if any(r.get("label") == "credible negative" for r in sat):
        failed["b41"] = "the B41 final exam of this exact version is credible negative"
    if exams:
        e = max(exams, key=lambda r: r.get("at_ms") or 0)
        out["b41"] = {"status": "passed", "binding": binding, "evidence_id": e["id"], "at_ms": e.get("at_ms")}
    else:
        gaps["b41"] = "no B41 final exam has sat this exact model version"
    return out, gaps, failed


def write(root, record, binding, now_ms, equity=None, asof_ms=None):
    """The version's receipt file with this look's owned gates (others kept); returns the whole file's content."""
    path = Path(root) / HOME / f"{record['id']}.json"
    got, gaps, failed = receipts(root, record, binding, equity, now_ms if asof_ms is None else asof_ms)
    body = {k: v for k, v in _json(path).items() if k not in (*OWNED, "gaps", "failed", "made_ms")}
    body.update(got, gaps=gaps, failed=failed, made_ms=int(now_ms))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(body, sort_keys=True, allow_nan=False) + "\n")
    return body
