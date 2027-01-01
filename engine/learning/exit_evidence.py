"""Eligibility and provenance for Compass's target-only exit experiment."""
import math

from engine.learning.manifest import digest
from engine.risk.risk import stop_distances


CONTROL = "atr_1u"
ALTERNATE = "auto_bodem"
STRATEGIES = frozenset(("breakout", "accel"))
SCHEMA = "compass-target-v1"
NATIVE_MTF_SCHEMA = "compass-native-label-v1"
TARGET_KEYS = {"atr_take_profit_mult", "take_profit_pct", "sr_lookback", "sr_tp_atr", "sr_swing", "sr_min_pct"}


def offered(strategy, control):
    return strategy in STRATEGIES and control == CONTROL


def native_mtf_protection_pin(detail):
    plan = detail.get("protection")
    if (detail.get("schema") == NATIVE_MTF_SCHEMA and isinstance(plan, dict)
            and {"inst_id", "tick", "stop", "tp", "deadline_ms", "policy_id"} <= plan.keys()):
        return digest(plan)
    return None


def plan_terms(side, entry, plan):
    """Describe the terms passed to the actual executor, excluding the target distance."""
    rule, atr, stop, target, breakeven = plan
    if (rule.get("atr_bar") != "1H" or rule.get("stop_mode") != "atr" or side not in ("long", "short")
            or any(not isinstance(n, (int, float)) or not math.isfinite(n) or n <= 0
                   for n in (entry, atr, stop, target, breakeven))):
        return None
    terms = stop_distances(entry, entry, rule, atr)
    if stop != terms["init"] or breakeven != terms["be"]:
        return None
    rule_id = digest({k: v for k, v in rule.items() if k not in TARGET_KEYS | {"auto_rules", "name", "exit_rule"}})
    return {"atr_bar": "1H", "atr": atr, "stop": stop, "be": breakeven,
            "trail_activation": terms["act"], "trail_distance": terms["trail"], "rule_id": rule_id}


def cohort(control_recipe_id, alternative_recipe_id):
    return digest([SCHEMA, control_recipe_id, alternative_recipe_id])


def recipe_cohort(recipes):
    return cohort(digest(recipes[CONTROL]), digest(recipes[ALTERNATE]))


def entry_cohort(control, alternate):
    """Only fill-time facts enter the cohort gate, independent of later exit or funding results."""
    if (not control or not alternate or control.get("schema") != SCHEMA or alternate.get("schema") != SCHEMA
            or control.get("plan_status") != "resolved" or alternate.get("plan_status") != "resolved"
            or not control.get("entry") or control["entry"] != alternate.get("entry")
            or not control.get("protection") or control["protection"] != alternate.get("protection")
            or not control.get("recipe_id") or not alternate.get("recipe_id")):
        return None
    return cohort(control["recipe_id"], alternate["recipe_id"])


def applied(result):
    """Require the prospective, versioned experiment receipt before expanding an exit roster."""
    from engine.learning import evidence

    return (result.get("exit_schema") == SCHEMA and result.get("recipe_cohort") and result.get("pair_evidence_id")
            and offered(result.get("strategy"), result.get("control_exit"))
            and result.get("alternative_exit") == ALTERNATE and result.get("prospective_round")
            and result.get("months", 0) >= evidence.MONTHS)
