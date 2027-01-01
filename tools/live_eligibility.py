"""Check the exact Demo version’s marked equity, gates, and decision parity before it can qualify for Live."""
from __future__ import annotations

import json
from pathlib import Path

from log_io import read_jsonl
from state import atomic_write
from tools import demo_equity, demo_live_shadow as shadow, live_gates, manifest, paper_experiments

LOOK_S = 3600   # Evaluate once per hour while a Demo version is active.
REPORT = "logs/paper_lab/live_eligibility.json"
SHADOW = "logs/live/shadow_decisions.jsonl"
GATES = ("b152", "forward", "b41")


def _active(out):
    try:
        registry = paper_experiments.Registry(out)
    except (OSError, ValueError, KeyError, TypeError):
        return None, []
    return registry, [r for r in registry.latest.values() if r.get("cohort") != "legacy" and r.get("status") == "active"
                      and not (paper_experiments.old_path_blocked(r) or paper_experiments.live_blocked(r))]


def choose(root, now, records):
    """One look per hour while at least one version is active in Demo."""
    _, active = _active(Path(root) / "logs" / "paper_lab")
    if not active:
        return None
    return {"event_id": f"live_eligibility:{int(now) // LOOK_S}", "reason": "B216 report-only Live qualification look",
            "family": None, "action": "report", "evidence": {}, "observed_s": int(now)}


def _rows(path):
    try:
        return list(read_jsonl(path))
    except OSError:
        return []


def _check(gaps, label, fn, *args):
    try:
        return fn(*args)
    except ValueError as error:
        gaps.append(f"{label}: {error}")
    except (AttributeError, KeyError, TypeError, OverflowError, ArithmeticError):
        gaps.append(f"{label}: missing or malformed evidence")
    return None


def _technical(registry, record, binding):
    """The lab's own smoke check at admission is the technical gate (tools/paper_lab.py admit)."""
    passed = [e for e in registry.events if e.get("id") == record["id"] and e.get("status") == "active"
              and e.get("reason") == "passed smoke checks" and e.get("started_ms") == record.get("started_ms")]
    if not passed:
        return None
    return {"status": "passed", "binding": binding, "evidence_id": manifest.digest(passed[-1]), "at_ms": passed[-1]["at_ms"]}


def _parity(out, root, record, binding, asof_ms, gaps):
    demo = [r for r in _rows(out / "decisions" / f"{record['id']}.jsonl") if r.get("binding") == binding]
    if waits := sum(r.get("status") != "RECORDED" for r in demo):
        gaps.append(f"parity: {waits} Demo decisions could not be certified (WAIT rows)")
    live = [r for r in _rows(root / SHADOW) if r.get("binding") == binding]
    if not live:
        gaps.append("parity: insufficient: no shadow evidence (B217 Live shadow decisions for this version)")
        return None
    first = min((r.get("decision_ms") for r in live if isinstance(r.get("decision_ms"), int)), default=None)
    if first is None:
        gaps.append("parity: Live shadow rows carry no decision time")
        return None
    demo = [r for r in demo if r.get("status") == "RECORDED" and isinstance(r.get("decision_ms"), int)
            and first <= r["decision_ms"] <= asof_ms]
    window = record["started_ms"], asof_ms
    a = _check(gaps, "parity (Demo decisions)", shadow._decisions, demo, record, *window)
    b = _check(gaps, "parity (Live shadow decisions)", shadow._decisions,
               [r for r in live if r.get("decision_ms", 0) <= asof_ms], record, *window)
    if a is None or b is None:
        return None
    if a != b:
        gaps.append(f"parity: Demo and Live shadow decisions differ ({len(a.keys() ^ b.keys())} signals on one side only, "
                    f"{sum(a[k] != b[k] for k in a.keys() & b.keys())} decided differently)")
        return None
    if not any(row[-1] == "trade" for row in a.values()):
        gaps.append("parity: no matched trade decision yet")
        return None
    return {"matched_decisions": len(a), "since_ms": first}


def evaluate(root, registry, record, now_ms):
    """One version's verdict and every gap found; nothing here writes or admits."""
    root, out = Path(root), Path(root) / "logs" / "paper_lab"
    gaps = []
    account = demo_equity.evidence(out, record)
    gaps += [f"equity: {p}" for p in account["problems"]]
    asof_ms = account["marks"][-1]["at_ms"] if account["marks"] else now_ms
    row = {"id": record["id"], "name": record.get("name"), "kind": record.get("kind"), "strategy": record.get("strategy"),
           "policy_hash": record.get("policy_hash"), "started_ms": record.get("started_ms"), "asof_ms": asof_ms}
    binding = _check(gaps, "binding", shadow._binding, record, asof_ms)
    equity = None
    if binding is not None:
        if not account["problems"]:
            equity = row["equity"] = _check(gaps, "equity", shadow._equity, account, record, binding, asof_ms)
        receipts = live_gates.write(root, record, binding, now_ms, equity, asof_ms)
        receipts["technical"] = _technical(registry, record, binding)
        missing = [n for n in ("technical", *GATES) if not receipts.get(n)]
        gaps += [f"{n} gate: {receipts['gaps'].get(n) or 'no receipt bound to this version'}" for n in missing]
        if not missing:
            _check(gaps, "gates", shadow._gates, receipts, binding, asof_ms)
        if receipts.get("shared_risk"):
            row["shared_risk"] = _check(gaps, "shared risk", shadow._shared_risk, receipts["shared_risk"], binding, asof_ms)
        else:   # Enforce account-wide limits when admitting a version.
            row["shared_risk"] = "enforced at admission (B220)"
        row["parity"] = _parity(out, root, record, binding, asof_ms, gaps)
    failed = [f"{n} gate: {why}" for n, why in sorted((receipts.get("failed") or {}).items())] if binding else []
    if equity is not None:
        if not equity["profit_pass"]:
            failed.append(f"net total account return must exceed {float(shadow.PROFIT):.0%}")
        if not equity["loss_pass"]:
            failed.append("worst loss from starting equity must be below 5%")
    row["verdict"] = "not qualified" if failed else "insufficient" if gaps else "qualified"
    row["failed"], row["gaps"] = failed, gaps
    marks = demo_equity.marks(out, record)   # Closed Demo trades since the start, from the marks' trade counts
    counts = (marks[0].get("trades"), marks[-1].get("trades")) if marks else ()
    row["closed_trades"] = counts[1] - counts[0] if counts and all(type(c) is int for c in counts) else None
    from tools import live_routing   # The Demo verdict stays; Live routing says why it waits
    row["live_wait"] = live_routing.live_wait(record.get("policy"), row)
    return row


def run(root, event, now):
    """Write the report for this look. Report only: it never calls tools/live_admissions.admit."""
    root = Path(root)
    now_ms = int(now * 1000)
    registry, active = _active(root / "logs" / "paper_lab")
    if registry is None:
        return "failed"
    versions = {r["id"]: evaluate(root, registry, r, now_ms) for r in sorted(active, key=lambda r: r["id"])}
    counts = {v: sum(row["verdict"] == v for row in versions.values()) for v in ("qualified", "not qualified", "insufficient")}
    doc = {"schema": 1, "made_ms": now_ms, "report_only": True, "admits": False, "counts": counts, "versions": versions,
           "inputs": {"shadow_decisions": SHADOW, "gates": "logs/paper_lab/live_gates/<id>.json"}}
    atomic_write(root / REPORT, json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
    return "done"
