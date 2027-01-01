"""Fixed B152 evidence for paper selector generations, isolated from the Live gate."""

import json
import math
from pathlib import Path
import re

from engine.core import state
from engine.learning.demo_selector_replacement import EVIDENCE_DIR
from tools import bootstrap, evidence


CONTROLS = ("zero", "fixed incumbent")
COSTS = ("fixed", "simulated")


def ledger_dir(root):
    return Path(root) / "logs" / "training" / EVIDENCE_DIR


def load_plan(root, version):
    """Read an immutable prospective declaration, including one whose window is still open."""
    if not isinstance(version, str) or not re.fullmatch(r"[a-f0-9]{64}", version):
        raise ValueError("invalid Demo evidence generation")
    path = ledger_dir(Path(root).resolve()) / "prospective" / f"{version}.json"
    if path.resolve() != path:
        raise ValueError("redirected Demo prospective declaration")
    try:
        plan = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    if not isinstance(plan, dict):
        raise ValueError("invalid Demo prospective declaration")
    proof, maturity = plan.pop("sha256", None), plan.get("matures_ms")
    if (proof != evidence.rules_hash(plan) or plan.get("generation") != version
            or type(maturity) is not int or plan.get("coverage_deadline_ms") != maturity + evidence.PROSPECTIVE_WAIT_MS):
        raise ValueError("invalid Demo prospective declaration")
    return {**plan, "sha256": proof}


def declare(root, generation, closure, declared_ms):
    """Freeze the evaluator and both control receipts with an exclusive prospective window."""
    version = generation.get("version")
    if not isinstance(version, str) or not re.fullmatch(r"[a-f0-9]{64}", version):
        raise ValueError("invalid Demo evidence generation")
    if type(declared_ms) is not int or declared_ms < generation["frozen_ms"]:
        raise ValueError("Demo evidence predates the generation freeze")
    path = ledger_dir(root) / "prospective" / f"{version}.json"
    rules = {"embargo_ms": evidence.EMBARGO_MS, "block_days": 7, "draws": bootstrap.N, "seed": bootstrap.SEED,
             "month_least": evidence.MONTH_LEAST}
    prospective = {"declared_ms": declared_ms,
                   "window_ms": evidence._prospective_window(declared_ms, rules["embargo_ms"])}
    plan = {"schema": 1, "generation": version, "generation_manifest": generation, "closure": closure, "rules": rules,
            "prospective": prospective, "controls": list(CONTROLS), "costs": list(COSTS),
            "demo_window_ms": [declared_ms, prospective["window_ms"][1]],
            "random_control": "requires a separately frozen strategy and exit parity receipt"}
    plan["matures_ms"] = evidence._prospective_maturity(prospective["window_ms"], rules["embargo_ms"])
    plan["coverage_deadline_ms"] = plan["matures_ms"] + evidence.PROSPECTIVE_WAIT_MS
    existing = load_plan(root, version)
    if existing is not None:
        if existing["generation_manifest"] != generation or existing["closure"] != closure:
            raise ValueError("the immutable Demo prospective declaration changed")
        return existing
    plan["sha256"] = evidence.rules_hash(plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    state.atomic_write(path, json.dumps(plan, sort_keys=True, allow_nan=False))
    return plan


def training_looks(plan, policy_hash, as_of_ms, opportunities, mine, incumbent):
    """Compute separate executed-arm payoffs from one verified, complete opportunity set."""
    if as_of_ms < plan["matures_ms"]:
        return []
    start, stop = plan["prospective"]["window_ms"]
    scope = set(opportunities)
    if any(not start <= t < stop for _, t in scope):
        raise ValueError("prospective opportunities are outside the frozen window")
    rows = []
    for cost in plan["costs"]:
        picks, fixed = mine[cost], incumbent[cost]
        if not (picks.keys() | fixed.keys()) <= scope or not all(math.isfinite(v) for v in (*picks.values(), *fixed.values())):
            raise ValueError("missing or nonfinite matched prospective payoffs")
        if picks.keys() != mine[plan["costs"][0]].keys() or fixed.keys() != incumbent[plan["costs"][0]].keys():
            raise ValueError("the registered action set changed across cost bases")
        for control in plan["controls"]:
            peer = {} if control == "zero" else fixed
            keys = sorted(picks.keys() | peer.keys(), key=lambda key: (key[1], key[0]))
            times = [t for _, t in keys]
            payoffs = [picks.get(key, 0.0) - peer.get(key, 0.0) for key in keys]
            settings = plan["rules"]
            chance = bootstrap.chance(times, payoffs, draws=settings["draws"], seed=settings["seed"],
                                      block_days=settings["block_days"], drawdown=False) if keys else None
            arms = [len(picks), len(peer)] if peer or control != "zero" else None
            look = evidence.line("B393 prospective Training", policy_hash, chance, code_hash=plan["sha256"],
                                 freeze_time=plan["generation_manifest"]["frozen_ms"], data_window=[start, stop],
                                 cost_column=cost, post_freeze=True, compared_to=control,
                                 months=evidence.months_of(times, payoffs, settings["month_least"]), arm_trades=arms)
            rows.append({**look, "prospective_sha256": plan["sha256"], "prospective_matures_ms": plan["matures_ms"]})
    result_hash = evidence.rules_hash(rows)
    return [{**row, "prospective_result_sha256": result_hash} for row in rows]


def recommendation(train, plan, policy_hash, demo, as_of_ms):
    """A paper report can identify a policy for owner review after both evidence sources clear."""
    all_rows = [row for row in evidence.read(train) if row.get("at_ms", as_of_ms + 1) <= as_of_ms]
    latest = evidence.newest(all_rows)
    qs = evidence.bh(latest)
    applicable = [row for row in latest if row.get("candidate_id") == policy_hash
                  and row.get("prospective_sha256") == plan["sha256"]
                  and row.get("what") == "B393 prospective Training"
                  and row.get("data_window") == plan["prospective"]["window_ms"]
                  and row.get("at_ms", 0) >= plan["matures_ms"]]
    expected = {(control, cost) for control in plan["controls"] for cost in plan["costs"]}
    got = {(row["compared_to"], row["cost_column"]) for row in applicable}
    proof = {row.get("prospective_result_sha256") for row in applicable}
    training = (got == expected and len(applicable) == len(expected) and len(proof) == 1 and None not in proof
                and all(evidence.label(row, qs.get(row["id"]))[0] == "credible positive" for row in applicable))
    actual = (demo is not None and demo.get("candidate_id") == policy_hash and demo.get("post_freeze")
              and demo.get("what") == "B393 prospective Demo" and demo.get("prospective_sha256") == plan["sha256"]
              and demo.get("data_window") == plan.get("demo_window_ms", plan["prospective"]["window_ms"])
              and any(row["id"] == demo["id"] and row == demo for row in latest)
              and evidence.label(demo, qs.get(demo["id"]))[0] == "credible positive")
    return {"status": "eligible for owner review" if training and actual else "awaiting prospective Training and Demo evidence",
            "candidate": policy_hash if training and actual else None}


def demo_look(plan, policy_hash, paper_rows, as_of_ms):
    """Use only the settled post-freeze cohort of the exact Demo policy under assessment."""
    if as_of_ms < plan["matures_ms"]:
        return None
    start, stop = plan.get("demo_window_ms", plan["prospective"]["window_ms"])
    available_before = min(as_of_ms, plan["coverage_deadline_ms"])
    cohort = [row for row in paper_rows if row["source"] == "demo" and row["policy_hash"] == policy_hash
              and row["selector_generation"] == plan["generation"]
              and plan["generation_manifest"]["frozen_ms"] == row["selector_frozen_ms"]
              and start <= row["decision_ms"] < stop
              and row.get("outcome_available_ms", row["matures_ms"]) < available_before]
    if not cohort or len({(row["account"], row["selector_mode"], row["selector_model_version"]) for row in cohort}) != 1:
        return None
    times, pnl = [row["decision_ms"] for row in cohort], [row["net_bps"] for row in cohort]
    rules = plan["rules"]
    chance = bootstrap.chance(times, pnl, draws=rules["draws"], seed=rules["seed"], drawdown=False,
                              block_days=rules["block_days"])
    row = evidence.line("B393 prospective Demo", policy_hash, chance, code_hash=plan["sha256"],
                        freeze_time=plan["generation_manifest"]["frozen_ms"], data_window=[start, stop],
                        cost_column="settled Demo", post_freeze=True, compared_to="zero",
                        months=evidence.months_of(times, pnl, rules["month_least"]))
    return {**row, "prospective_sha256": plan["sha256"], "prospective_matures_ms": plan["matures_ms"],
            "account": cohort[0]["account"]}
