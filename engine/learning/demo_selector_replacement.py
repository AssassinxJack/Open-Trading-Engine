"""Bounded, fit-only B393 replacement comparisons and an idle eligibility check."""

from __future__ import annotations

import math
import json
from pathlib import Path
from statistics import mean

from engine.demo import compass_journal
from engine.learning import evidence, paper_experiments
from engine.core import state


EVIDENCE_DIR = "b393_evidence"
LOOKBACK_MS = 90 * evidence.DAY_MS
STRATEGIES = frozenset(("breakout", "accel", "trend_long", "trend_short", "ema5", "ema"))
MIN_MATCHED = 5
REPLACEMENT_GAP_MS = 7 * evidence.DAY_MS
REPLACEMENT_WINDOW_MS = 30 * evidence.DAY_MS
REPLACEMENTS_PER_WINDOW = 4


def definitions(strategy):
    """Change one of the reviewed score cuts, outcome-priced exits or known market situations."""
    from tools import entry_signals, outcomes, paper_recipes
    from engine.learning.adaptation import MOODS, TRENDS

    if not isinstance(strategy, str) or strategy not in STRATEGIES:
        return []
    cuts = sorted(entry_signals.CUTOFFS)
    base_cut, base_exit = cuts[0], paper_recipes.EXIT
    choices = [(cut, base_exit, None) for cut in cuts]
    choices.extend((base_cut, exit_id, None) for exit_id, _, _ in outcomes.variants() if exit_id != base_exit)
    choices.extend((base_cut, base_exit, f"{trend}, {mood}") for trend in TRENDS[:3] for mood in MOODS[:2])
    result = []
    for cut, exit_id, situation in choices:
        definition = {"recipe": "B393-replacement", "strategy": strategy, "score_cutoff": cut,
                      "exit_variant": exit_id, "selector_situation": situation}
        result.append({**definition, "id": paper_experiments.definition_id(definition)})
    return result


def _finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _eligible_row(row, strategy, before):
    if not isinstance(row, dict) or row.get("source") != "demo" or row.get("strategy") != strategy:
        return False
    decision, closed, maturity = (row.get(k) for k in ("decision_ms", "closed_ms", "matures_ms"))
    processed = row.get("processed_ms", closed)
    known = row.get("outcome_available_ms", maturity)
    signal_id = row.get("signal_id")
    return (all(type(v) is int for v in (decision, closed, processed, maturity, known))
            and max(0, before - LOOKBACK_MS) < decision < closed <= processed
            and processed + evidence.EMBARGO_MS <= maturity <= known < before
            and isinstance(signal_id, str) and bool(signal_id.strip())
            and _finite(row.get("net_bps")) and isinstance(row.get("row_id"), str) and bool(row["row_id"]))


def search(strategy, observations, score_model, *, fit_before_ms, allowed_exits=None, previous_choice=None):
    """Compare only exact measured exits, and return every trial for B152 accounting."""
    from tools import outcomes

    if type(fit_before_ms) is not int or fit_before_ms <= 0:
        raise ValueError("replacement fit cutoff must be positive integer milliseconds")
    candidates = [candidate for candidate in definitions(strategy) if candidate["id"] != previous_choice]
    if allowed_exits is not None:
        candidates = [candidate for candidate in candidates if candidate["exit_variant"] in allowed_exits]
    seen = {}
    for row in observations:
        if _eligible_row(row, strategy, fit_before_ms):
            row_id = row["row_id"]
            if seen.setdefault(row_id, row) != row:
                seen[row_id] = None
    priced = {}
    for row in seen.values():
        if row is not None and isinstance(row.get("exit_variant"), str):
            priced.setdefault(row["exit_variant"], []).append(row)

    trials = []
    for definition in candidates:
        context = definition["selector_situation"]
        matched = {}
        for row in priced.get(definition["exit_variant"], ()):
            inputs = row.get("inputs")
            raw = inputs.get("raw_score") if isinstance(inputs, dict) else None
            if (_finite(raw) and raw >= definition["score_cutoff"] + outcomes.COST / 100
                    and (context is None or row.get("selector_situation") == context)):
                matched.setdefault(row["signal_id"], []).append(row)
        trial = {"id": definition["id"], "definition": definition, "matched": len(matched),
                 "measured_net_bps": None, "modeled_net_bps": None, "status": "no measured outcome"}
        trials.append(trial)
        if not matched:
            continue
        if len(matched) < MIN_MATCHED:
            trial["status"] = "insufficient independent signals"
            continue
        trial["measured_net_bps"] = mean(mean(row["net_bps"] for row in group) for group in matched.values())
        try:
            modeled = [mean(score_model(dict(definition), row) for row in group) for group in matched.values()]
        except Exception:  # noqa: BLE001  a failed frozen model is counted as a rejected trial
            modeled = []
        if not modeled or not all(_finite(value) for value in modeled):
            trial["status"] = "no modeled outcome"
            continue
        trial["modeled_net_bps"] = mean(modeled)
        trial["status"] = ("positive" if min(trial["measured_net_bps"], trial["modeled_net_bps"]) > 0 else "nonpositive")

    selected = max((trial for trial in trials if trial["status"] == "positive"),
                   key=lambda trial: (min(trial["measured_net_bps"], trial["modeled_net_bps"]), trial["id"]), default=None)
    return {"status": "selected" if selected else "wait", "selected": selected,
            "trial_count": len(trials), "trials": trials}


def budget_available(records, strategy, now):
    starts = [row["started_ms"] for row in records if row.get("kind") == "model_replacement"
              and row.get("strategy") == strategy and type(row.get("started_ms")) is int
              and 0 <= now - row["started_ms"] < REPLACEMENT_WINDOW_MS]
    return len(starts) < REPLACEMENTS_PER_WINDOW and all(now - stamp >= REPLACEMENT_GAP_MS for stamp in starts)


def retirement_eligibility(account, now_ms, *, last_entry_ms=None, healthy_feed=False):
    """Report when an idle, flat account may enter the ordinary retirement path."""
    if (account.get("name") in paper_experiments.CONTROLS or account.get("strategy") in ("mirror", "grid")
            or any(account.get(k) for k in ("control", "mirror", "twin_of", "read_only", "three_level"))):
        return {"eligible": False, "status": "exempt", "reason": "control, mirror or read-only account", "idle_since_ms": None}
    since = account.get("since_ms")
    entered = last_entry_ms if last_entry_ms is not None else account.get("last_entry_ms")
    anchor = None
    if type(now_ms) is int and type(since) is int and 0 < since <= now_ms:
        if entered is None:
            anchor = since
        elif type(entered) is int and 0 < entered <= now_ms:
            anchor = max(since, entered)
    if account.get("retiring") or account.get("blown") or account.get("status") not in (None, "active"):
        reason = "account is outside the active retirement path"
    elif account.get("positions") or account.get("orders"):
        reason = "wait until the account is flat with no resting orders"
    elif anchor is None:
        reason = "activation or last executed entry timestamp is unproven"
    elif now_ms - anchor <= evidence.DAY_MS:
        reason = "at most 24 hours since the latest executed entry or activation"
    elif healthy_feed is not True:
        reason = "healthy Demo feed evidence is unavailable"
    else:
        return {"eligible": True, "status": "eligible", "reason": "more than 24 hours without an executed entry",
                "idle_since_ms": anchor}
    return {"eligible": False, "status": "wait", "reason": reason, "idle_since_ms": anchor}


def publish_replacements(root, rows, base_candidate, score_model, as_of_ms):
    """Reserve each tested setting in B152 before a validated retired-origin replacement is offered."""
    root = Path(root)
    train = root / "logs" / "training"
    out = train / "demo_selector_replacements.json"
    previous = paper_experiments.read(out, {})
    candidates = dict(previous.get("candidates") or {})
    audits = dict(previous.get("audits") or {})
    registry = paper_experiments.Registry(root / "logs" / "paper_lab")
    pending = []
    for origin in registry.latest.values():
        request = origin.get("replacement_request")
        requested = origin.get("replacement_requested_ms")
        if (origin.get("status") != "active" or origin.get("retirement_pending")
                or not isinstance(request, dict) or type(requested) is not int or requested > as_of_ms):
            continue
        account_id, request_id = origin["id"], request.get("request_id")
        strategy = request.get("strategy")
        existing = candidates.get(account_id) or {}
        if (not isinstance(request_id, str) or not request_id or not isinstance(strategy, str)
                or existing.get("request_id") == request_id or not budget_available(registry.latest.values(), strategy, as_of_ms)):
            continue
        eligible = [row for row in rows if _eligible_row(row, strategy, as_of_ms)]
        if not eligible:
            continue
        scope = {"request": request_id, "selector": base_candidate["id"], "rows": sorted(row["row_id"] for row in eligible)}
        search_id = paper_experiments.definition_id(scope)
        if search_id in audits:
            continue
        result = search(strategy, eligible, score_model, fit_before_ms=as_of_ms,
                        allowed_exits=base_candidate["reachable_exits"], previous_choice=request.get("previous_choice"))
        if not result["trial_count"]:
            continue
        # A family with no p-list reserves one p=1 slot per test under the existing B152 correction.
        pending.append(evidence.line("B393 idle Demo replacement search", search_id, None,
                                     code_hash=base_candidate["definition"]["policy_hash"],
                                     looks=result["trial_count"], cost_column="settled Demo",
                                     data_window=[min(row["decision_ms"] for row in eligible), as_of_ms],
                                     unit="bps", manifest_id=search_id, compared_to="zero"))
        audits[search_id] = {"request_id": request_id, "origin": account_id, **result}
        if result["selected"]:
            best = result["selected"]
            candidates[account_id] = {"request_id": request_id, "base_candidate": base_candidate["id"],
                                      "selected": best["definition"], "modeled_net_bps": best["modeled_net_bps"],
                                      "measured_net_bps": best["measured_net_bps"], "matched": best["matched"],
                                      "frozen_ms": as_of_ms, "search_id": search_id}
    if pending:
        ledger = train / EVIDENCE_DIR
        ledger.mkdir(parents=True, exist_ok=True)
        evidence.append(ledger, pending, now_ms=as_of_ms)
        state.atomic_write(out, json.dumps({"schema": 1, "candidates": candidates, "audits": audits}, allow_nan=False))
    return {"offered": len(candidates), "attempted_searches": len(audits)}


def post_start_results(root, as_of_ms):
    """Score only settled, mature fills actually taken by each model-adjusted account."""
    from engine.learning import demo_selector_rows

    out = Path(root) / "logs" / "paper_lab"
    registry = paper_experiments.Registry(out)
    latest = {cid: record for cid, record in registry.latest.items() if record.get("kind") == "model_replacement"
              and type(record.get("started_ms")) is int and record["started_ms"] <= as_of_ms}
    if not latest:
        return []
    ledger = paper_experiments.read(out / "funding_settled.json", {})
    receipts = demo_selector_rows.funding_receipts(out, as_of_ms)
    books = {cid: {} for cid in latest}
    for trade in compass_journal.read_trades(out):
        cid = trade.get("experiment_id")
        if not isinstance(cid, str) or cid not in latest:
            continue
        record = latest[cid]
        ref, inst, snapshot = trade.get("ref"), trade.get("inst"), trade.get("inputs")
        processed, amounts = trade.get("processed_ms"), paper_experiments._amounts(trade)
        if (not isinstance(ref, str) or not isinstance(inst, str) or not isinstance(snapshot, dict)
                or snapshot.get("source") != "demo" or type(processed) is not int or amounts is None
                or trade.get("account") != record["name"] or trade.get("replacement_origin") != record["replacement_origin"]
                or trade.get("policy_hash") != record["policy_hash"] or trade.get("strategy") != record["strategy"]
                or trade.get("exit_variant") != record["exit_variant"]):
            continue
        decision, opened, closed, net, _fees, _funding = amounts
        if (ref != f"{cid}:{decision}:{inst}" or not record["started_ms"] <= decision <= opened < closed <= processed
                or processed + evidence.EMBARGO_MS >= as_of_ms):
            continue
        cover = demo_selector_rows.funding_cover(trade, ledger, receipts)
        if demo_selector_rows._funding(trade, cover, as_of_ms):
            outcome = decision, closed, net
            accepted = books[cid]
            if accepted.setdefault(ref, outcome) != outcome:
                accepted[ref] = None
    result = []
    for cid, record in sorted(latest.items(), key=lambda item: -item[1]["started_ms"]):
        settled = [value[2] for value in books[cid].values() if value is not None]
        pnl = math.fsum(settled)
        result.append({"account": record["name"], "experiment_id": cid, "policy_hash": record["policy_hash"],
                       "started_ms": record["started_ms"], "status": "settled" if settled else "awaiting mature outcomes",
                       "closed_trades": len(settled), "net_usd": pnl if settled else None})
    return result


def lineage_report(root, outcomes, as_of_ms):
    """Show an offer and a started account only when the ordinary archive binds the exact request."""
    root = Path(root)
    registry = paper_experiments.Registry(root / "logs" / "paper_lab")
    doc = paper_experiments.read(root / "logs" / "training" / "demo_selector_replacements.json", {})
    if not isinstance(doc, dict):
        raise ValueError("Invalid Demo replacement report")
    offers, audits = doc.get("candidates") or {}, doc.get("audits") or {}
    if not isinstance(offers, dict) or not isinstance(audits, dict):
        raise ValueError("Invalid Demo replacement receipts")
    successors = {(row.get("replacement_origin"), row.get("replacement_request_id")): row for row in registry.latest.values()
                  if row.get("kind") == "model_replacement" and type(row.get("started_ms")) is int
                  and row["started_ms"] <= as_of_ms}
    settled = {row["experiment_id"]: row for row in outcomes}
    lineages = []
    pending = (row for row in registry.latest.values() if row.get("status") == "active" and row.get("replacement_request"))
    for origin in (*registry.retired(), *pending):
        request = origin.get("replacement_request")
        ended = origin.get("ended_ms")
        requested = origin.get("replacement_requested_ms", ended)
        retired = origin["status"] == "retired"
        if (not isinstance(request, dict) or type(requested) is not int or requested > as_of_ms
                or retired and (type(ended) is not int or ended > as_of_ms)):
            continue
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or request.get("origin_id") != origin["id"]:
            continue
        reason = origin.get("replacement_idle_reason")
        if retired:
            archive = paper_experiments.read(registry.archive_dir(origin["id"], origin.get("generation")) / "metadata.json", {})
            if (not isinstance(archive, dict) or archive.get("replacement_request") != request
                    or archive.get("ended_ms") != ended or archive.get("status") != "retired"):
                continue
            reason = archive.get("reason")
        row = {"origin": origin["name"], "strategy": request.get("strategy"), "status": "awaiting offer",
               "idle_since_ms": request.get("idle_since_ms"), "requested_ms": requested, "retired_ms": ended, "reason": reason}
        found = offers.get(origin["id"]) or {}
        found = found if isinstance(found, dict) else {}
        offered = found.get("frozen_ms")
        search_id = found.get("search_id")
        audit = audits.get(search_id) if isinstance(search_id, str) else None
        if (isinstance(audit, dict) and found.get("request_id") == request_id and type(offered) is int and requested <= offered <= as_of_ms
                and audit.get("status") == "selected" and audit.get("request_id") == request_id):
            row.update(status="offered", offered_ms=offered)
        successor = successors.get((origin["id"], request_id))
        if successor and retired and requested <= successor["started_ms"] <= ended:
            row.update(status="started", successor=successor["name"], started_ms=successor["started_ms"],
                       result=settled.get(successor["id"]))
        lineages.append(row)
    return {"scope": "Eligible paper-only directional futures accounts and their model-adjusted successors after a healthy 24-hour idle period",
            "strategies": sorted(STRATEGIES), "rows": sorted(lineages, key=lambda row: -row["requested_ms"])}
