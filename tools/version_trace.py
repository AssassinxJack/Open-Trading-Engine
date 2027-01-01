"""One trace per frozen version from Training to its first Demo decision, in logs/paper_lab/version_trace.json:
freeze (frozen_ms) -> offer (listed in logs/training/demo_candidates.json or recipe_demo_candidates.json) -> B179
admission (the registry's latest status with its exact reason: queued and why it waits, rejected, active, retired)
-> the first ENTER or SKIP Demo recorded for it. A selector version Training froze but did not offer is listed
with Training's own reason. The paper lab writes it once a minute; it reads files only and changes no decision."""
from __future__ import annotations

import json
from pathlib import Path

CANDIDATE_FILES = ("demo_candidates.json", "recipe_demo_candidates.json")


def _read(path):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def stage(row):
    """The furthest step reached and, when it stopped short of a decision, the exact blocking check."""
    adm, first = row.get("admission"), row.get("first_decision")
    if first:
        return first["decision"], None
    if not row.get("offered_ms"):
        return "frozen, not offered", row.get("training_reason") or "not in Training's Demo hand-off"
    if adm is None:
        return "offered", "not read by the lab yet"
    if adm["status"] == "active":
        return "admitted", "no opportunity decided yet"
    return adm["status"], adm.get("reason")


def build(root, accounts, latest, now):
    root = Path(root)
    train = root / "logs" / "training"
    rows = {}
    for name in CANDIDATE_FILES:
        doc = _read(train / name)
        for c in (doc.get("candidates") or []) if doc.get("schema") == 2 else []:
            if isinstance(c, dict) and isinstance(c.get("id"), str):
                rows[c["id"]] = {"id": c["id"], "kind": c.get("kind"), "state": c.get("state"),
                                 "frozen_ms": c.get("frozen_ms"), "offered_ms": doc.get("made_ms"), "source": name}
    research = _read(train / "strategy_selector.json").get("research_results") or {}
    for key, r in research.items():   # Training's selector versions that never reached the hand-off
        if isinstance(r, dict) and r.get("kind") == "selector" and not any(
                x.get("kind") == "selector" and x.get("frozen_ms") == r.get("freeze_ms") for x in rows.values()):
            rows[f"training:{key}"] = {"id": key, "kind": "selector", "frozen_ms": r.get("freeze_ms"), "offered_ms": None,
                                       "training_reason": r.get("demo") or r.get("preflight") or r.get("why")}
    by_id = {a.get("experiment_id"): a for a in accounts if a.get("experiment_id")}
    for vid, rec in latest.items():
        if rec.get("cohort") == "legacy":
            continue
        row = rows.setdefault(vid, {"id": vid, "kind": rec.get("kind"), "frozen_ms": rec.get("frozen_ms"),
                                    "offered_ms": None, "source": "registry only (no longer offered)"})
        row["admission"] = {"status": rec.get("status"), "reason": rec.get("reason"), "at_ms": rec.get("at_ms"),
                            "started_ms": rec.get("started_ms")}
        if vid in by_id and by_id[vid].get("first_decision"):
            row["first_decision"] = by_id[vid]["first_decision"]
    versions = []
    for row in rows.values():
        row["stage"], row["blocking"] = stage(row)
        versions.append(row)
    versions.sort(key=lambda r: (r.get("kind") != "selector", str(r["id"])))
    return {"schema": 1, "made_ms": now, "versions": versions}


def write(root, out, accounts, latest, now):
    from state import atomic_write   # the bots' own atomic writer
    doc = build(root, accounts, latest, now)
    atomic_write(Path(out) / "version_trace.json", json.dumps(doc, ensure_ascii=True, default=str) + "\n")
    return doc


def said(doc):
    """One line for the Training page: how far each version got, the selector's own stage first."""
    versions = doc.get("versions") or []
    if not versions:
        return "Version trace (B233): no frozen version offered or recorded yet"
    counts = {}
    for v in versions:
        counts[v.get("stage")] = counts.get(v.get("stage"), 0) + 1
    text = ", ".join(f"{n} {s}" for s, n in sorted(counts.items(), key=lambda kv: -kv[1]))
    sel = next((v for v in versions if v.get("kind") == "selector"), None)
    if sel:
        text += f" · selector: {sel['stage']}" + (f" ({sel['blocking']})" if sel.get("blocking") else "")
    return f"Version trace (B233), {len(versions)} versions: {text}"
