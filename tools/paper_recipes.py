"""Close the exact frozen Training entry recipes (entry_signals, market_hypotheses) in Demo.

A pure adapter. It calls no exchange, reads no settings file, writes nothing and trades nothing; paper_lab wires it.

  decide(recipe, inst_id, c1, cutoff) -> None | {"source", "recipe_id", "inst_id", "ts_ms", "strategy", "action", "score",
                                                  "exit", "next_open": "paper snapshot"}
    recipe   the frozen definition (see below); inst_id the market; cutoff the decision minute (ms, a minute boundary)
    c1       the CLOSED, confirmed 1m rows of that market, strictly before cutoff (ts, o, h, l, c, vol, confirm)
    Raises RecipeError (a ValueError, which paper_lab already turns into a logged skip) on anything it cannot prove:
    wrong code or parameter hash, an exit other than the fixed atr_1u, a 1m gap or unconfirmed row in the warm-up, a stale
    last candle, too short a history. None means "no signal at this close".

  recipe = {"source": "b135" | "b187", "strategy": "breakout|accel|trend_long|trend_short|ema5"      (b135)
                                       "family":..., "variant":...                               (b187),
            "params": {...} (b135: exactly entry_signals.defaults(strategy)), "cutoff": 0.30|0.60 (b135), "cost_bps": >= 0,
            "code": Training's code fingerprint, "warm_ms": >= MIN_WARM[source], "param_hash": recipe_id(recipe),
            "exit": {"rule": "atr_1u", "risk": entry_search.recipe["risk"]}}

Offline versus real time: the offline generators only look at the NEXT row's timestamp and confirm flag (is there an
adjacent confirmed open to fill at?). Here the next row does not exist yet, so a placeholder row stamped `cutoff` and
priced at the last close stands in. Only its ts and confirm are ever read; no future price is used (the test feeds a wild
real next row to the offline generator and gets the identical decision). The fill itself is the paper snapshot's
executable quote at the decision minute, handled by paper_lab's strict fill path, not here."""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import config  # noqa: E402
import backtest as bt  # noqa: E402
import entry_signals  # noqa: E402
import market_hypotheses  # noqa: E402
from state import atomic_write  # noqa: E402

M1 = 60_000
EXIT = "atr_1u"   # the one fixed research exit of entry_search.RULE; any other exit is unsupported here
CANDIDATES = "recipe_demo_candidates.json"
# Shortcut: b135's minimum is a flat 12 h (ema5 34-bar EMA on 5m needs ~3 h); raise it when a slower setting is admitted
MIN_WARM = {"b135": (bt.WINDOW + 1) * M1, "b187": 40 * 86_400_000}   # entry_search.MARKET_WARM


class RecipeError(ValueError):
    pass


def recipe_id(recipe):
    """The parameter hash: everything that decides an entry or an exit, nothing about code or warm-up."""
    keys = ("source", "strategy", "family", "variant", "params", "cutoff", "cost_bps", "exit")
    data = json.dumps({k: recipe.get(k) for k in keys}, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:20]


def fixed_exit():
    """What entry_search.recipe() freezes for the exit, rebuilt from config (no settings file is read)."""
    requested = {**config.DEFAULTS, "exit_rule": {**config.DEFAULTS.get("exit_rule", {}), "live": EXIT}}
    return {"rule": EXIT, "risk": config.apply_env(requested, "live")["risk"]}


def code_fingerprint(source, root=ROOT):
    from tools import entry_search

    if source == "b135":
        return entry_search.code_fingerprint(root)
    if source == "b187":
        return entry_search.market_recipe({}, root=root)["signal_code"]
    raise RecipeError(f"unsupported source {source!r}")


def check(recipe, root=ROOT):
    """Raise RecipeError unless this frozen recipe is exactly what this code runs. Returns the source name."""
    if not isinstance(recipe, dict):
        raise RecipeError("recipe is not a dict")
    source = recipe.get("source")
    try:
        expected = code_fingerprint(source, root)
    except RecipeError:
        raise
    except (OSError, ValueError) as error:
        raise RecipeError("the frozen signal code cannot be verified") from error
    if recipe.get("code") != expected:
        raise RecipeError("the signal code differs from the frozen recipe")
    if recipe.get("param_hash") != recipe_id(recipe):
        raise RecipeError("the parameter hash differs from the frozen recipe")
    if recipe.get("exit") != fixed_exit():
        raise RecipeError("unsupported or looser exit: only the fixed atr_1u exit is closed")
    warm = recipe.get("warm_ms")
    if type(warm) is not int or warm < MIN_WARM[source]:
        raise RecipeError("warm-up shorter than the signal needs")
    cost = recipe.get("cost_bps")
    if not isinstance(cost, (int, float)) or isinstance(cost, bool) or not math.isfinite(cost) or cost < 0:
        raise RecipeError("cost_bps must be finite and >= 0")
    if source == "b135":
        if recipe.get("strategy") not in ("breakout", "accel"):
            raise RecipeError("only B135 breakout and accel share the fixed Demo entry and exit contract")
        if set(recipe.get("params") or {}) != set(entry_signals.defaults(recipe["strategy"])):
            raise RecipeError("the B135 parameters are incomplete")
        if recipe.get("cutoff") not in entry_signals.CUTOFFS:
            raise RecipeError("score cut-off is not 0.30 or 0.60")
    elif recipe.get("variant") not in market_hypotheses.GRID.get(recipe.get("family"), {}).get("variants", ()):
        raise RecipeError("unknown B187 family or variant")
    return source


def history(c1, cutoff, warm_ms):
    """Rows must be every minute of [cutoff - warm_ms, cutoff), all confirmed; the last closed minute is cutoff - 1m."""
    if cutoff % M1:
        raise RecipeError("cutoff is not a minute boundary")
    rows = [b for b in c1 if b["ts"] >= cutoff - warm_ms]
    want = range(cutoff - warm_ms, cutoff, M1)
    if len(rows) != len(want) or any(b["ts"] != t or str(b.get("confirm", "1")) != "1" for b, t in zip(rows, want)):
        raise RecipeError("1m history is stale, has a gap or an unconfirmed candle")
    if any(b["ts"] >= cutoff for b in c1):
        raise RecipeError("a candle at or after the decision minute was passed in")
    return rows


def decide(recipe, inst_id, c1, cutoff, root=ROOT):
    source = check(recipe, root)
    rows = history(c1, cutoff, recipe["warm_ms"])
    last = rows[-1]
    # placeholder for the next open's existence only (see the module note); its price is never read
    padded = rows + [{"ts": cutoff, "o": last["c"], "h": last["c"], "l": last["c"], "c": last["c"], "vol": 0.0, "confirm": "1"}]
    last_i = len(rows) - 1
    if source == "b187":
        found = market_hypotheses.signals(padded, recipe["family"], recipe["variant"])
        name = f"{recipe['family']}/{recipe['variant']}"
        found = [{**s, "score": None} for s in found if s["i"] == last_i]
    else:
        found = entry_signals.signals(padded, [b for b in bt.to_5m(rows) if b["ts"] + bt.M5 <= cutoff], recipe["strategy"], recipe["params"], recipe["cutoff"],
                                      recipe["cost_bps"], inst_id, cutoff, cutoff + M1)
        name, found = recipe["strategy"], [s for s in found if s["i"] == last_i]
    if len(found) > 1:
        raise RecipeError("more than one signal at one close")
    if not found:
        return None
    s = found[0]
    return {"source": source, "recipe_id": recipe["param_hash"], "inst_id": inst_id, "ts_ms": cutoff, "strategy": name,
            "action": s["action"], "score": s["score"], "exit": EXIT, "next_open": "paper snapshot"}


def fixed_recipe(strategy, params, base):
    """The frozen Demo recipe for one parameter set of a study (control or candidate)."""
    recipe = {"source": "b135", "strategy": strategy, "params": params, "cutoff": 0.60,
              "code": base["code"], "warm_ms": MIN_WARM["b135"], "cost_bps": base["fixed_cost_bps"],
              "exit": {"rule": base["rule"], "risk": base["risk"]}}
    recipe["param_hash"] = recipe_id(recipe)
    return recipe


INDEX_ROWS = 24
EVIDENCE = "logs/training/entry_search/paper/evidence"
LOSS_REASONS = ("repeated_loss", "degrading")


def loss_cohort(focus):
    """The routed closed-loss cohort behind a focus, when its membership is recorded."""
    cohort = ((focus or {}).get("evidence") or {}).get("cohort")
    ok = (isinstance(cohort, dict) and cohort.get("route") and cohort.get("status") == "ready"
          and isinstance(cohort.get("cohort_id"), str) and isinstance(cohort.get("members"), list) and cohort["members"])
    return cohort if ok and focus.get("reason") in LOSS_REASONS else None


def lineage(result, run, phase):
    """Closed-loss event and cohort -> proposal -> evaluator run -> the exact control and candidate recipe IDs
    it compared. Written for every loss-linked result, rejected ones included."""
    item, focus = result["proposal"], result["focus"]
    cohort = loss_cohort(focus)
    return {"event_id": focus["event_id"], "cohort_id": cohort["cohort_id"], "cohort_members": cohort["members"],
            "proposal_id": item["id"],
            "changed": item["changed"], "evaluator_run": run, "phase": phase, "status": result.get("status"),
            "demo_supported": item["strategy"] in ("breakout", "accel"),
            "recipes": {arm: fixed_recipe(item["strategy"], item[arm], item["recipe"])["param_hash"]
                        for arm in ("control", "candidate")}}


def _freeze(root, recipe, study, item, now, pair=None):
    from tools import paper_experiments

    strategy, base = item["strategy"], item["recipe"]
    pinned_exit = {**base["risk"], "exit_rule": EXIT}
    definition = {"kind": "variant", "strategy": strategy, "exit_variant": EXIT, "universe": [strategy],
                  "inputs": [], "artifact_hashes": {}, "entry_recipe": recipe, "research_recipe_id": item["id"],
                  "policy_hash": recipe["param_hash"], "markets": study["markets"], "position_limit": study["cap"],
                  "exit_recipes": {EXIT: pinned_exit}, **({"pair": pair} if pair else {})}
    cid = paper_experiments.definition_id(definition)
    rel = f"logs/training/entry_search/paper/{cid}.json"
    body = json.dumps(definition, sort_keys=True, allow_nan=False)
    if not (root / rel).exists():
        atomic_write(root / rel, body)
    return {"id": cid, "definition": definition, "kind": "variant", "strategy": strategy,
            "exit_variant": EXIT, "universe": [strategy], "reachable_exits": [EXIT], "inputs": [],
            "state": "experimental", "frozen_ms": int(now * 1000),
            "artifacts": [{"role": "definition", "path": rel,
                           "sha256": hashlib.sha256(body.encode()).hexdigest()}]}


def unqualified(study):
    """Why a later study may not reach Demo, or None. Shared by publish and the admission evidence check."""
    item, pair = study["proposal"], study["comparisons"].get("0.60")
    if not pair or item["parent"]["filters"] or item["strategy"] not in ("breakout", "accel"):
        return "blocked", "the candidate needs a compatible fixed Demo signal and exit"
    bands = pair.get("matched") or {}
    if (pair.get("status_kind") != "later" or pair["status"] in ("insufficient", "insufficient coverage", "rejected")
            or any(not bands.get(key) or bands[key][0] <= 0 for key in (
                "vs_control_weekly_range_bps", "vs_no_trade_weekly_range_bps"))):
        return "kept", "independent net results did not clear the fixed and no-trade controls"
    if type(study["cap"]) is not int or study["cap"] <= 0:
        return "blocked", "no compatible fixed exposure limit"
    return None


def verdict_ok(verdict, link, arms=None):
    """The saved verdict is a qualified later comparison of a routed, member-listed loss cohort, from one exact run,
    and (at admission) both frozen arms are its exact control and candidate with its markets and cap."""
    from tools import paper_experiments

    item, lineage, cohort = verdict["proposal"], verdict["lineage"], loss_cohort(verdict.get("focus"))
    if (unqualified(verdict) or cohort is None or lineage["phase"] != "later" or lineage["proposal_id"] != item["id"]
            or lineage["event_id"] != verdict["focus"]["event_id"]
            or lineage["cohort_members"] != cohort["members"] or lineage["cohort_id"] != cohort["cohort_id"]
            or not re.fullmatch(r"logs/training/entry_search/runs/[a-f0-9]{64}\.json", lineage["evaluator_run"])
            or type(verdict.get("frozen_ms")) is not int):
        return False
    comparison = verdict["comparisons"]["0.60"]
    if (comparison.get("cap") != verdict["cap"] or type(comparison.get("end_ms")) is not int
            or comparison["end_ms"] + 1 != verdict.get("evaluated_through_ms")):
        return False
    if (any(lineage[field] != link[field] for field in ("event_id", "cohort_id", "evaluator_run"))
            or lineage["recipes"] != {arm: link[arm] for arm in paper_experiments.PAIR_ARMS}
            or verdict["evaluated_through_ms"] != link["evaluated_through_ms"]):
        return False
    return all(d["markets"] == verdict["markets"] and d["position_limit"] == verdict["cap"]
               and d["research_recipe_id"] == item["id"]
               and d["entry_recipe"] == fixed_recipe(item["strategy"], item[arm], item["recipe"])
               for arm, d in (arms or {}).items())


def evidence_ok(root, ref, link=None, arms=None):
    """Check the evaluator artifact and, at admission, its binding to this exact pair. A junction or link that moves
    the file away from its lexical place under the resolved root is refused before reading."""
    from tools import paper_experiments

    try:
        digest, relative = ref["sha256"], ref["path"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest) or relative != f"{EVIDENCE}/{digest[:20]}.json":
            return False
        expected = Path(root).resolve() / relative
        path = paper_experiments.artifact_path(Path(root), relative, (EVIDENCE,))
        if path != expected or expected.resolve(strict=True) != expected:
            return False
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            return False
        return link is None or verdict_ok(json.loads(data), link, arms)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _keep(rows):
    """The newest INDEX_ROWS rows, never splitting a pair; evicted rows are named with their reason."""
    groups = []
    for row in rows:
        pid = (row.get("definition", {}).get("pair") or {}).get("pair_id")
        if pid and groups and groups[-1][0] == pid:
            groups[-1][1].append(row)
        else:
            groups.append((pid, [row]))
    kept, size = [], 0
    for pid, group in reversed(groups):
        if size + len(group) > INDEX_ROWS:
            break
        kept.insert(0, (pid, group))
        size += len(group)
    dropped = [row for _, group in groups[:len(groups) - len(kept)] for row in group]
    return [row for _, group in kept for row in group], [
        {"id": row["id"], "pair_id": (row["definition"].get("pair") or {}).get("pair_id"),
         "reason": f"the index keeps the newest {INDEX_ROWS} rows; whole pairs are kept or evicted together"}
        for row in dropped]


def publish(root, study, now):
    """Offer a parity-supported fixed recipe after an untouched, positive paired comparison. a loss-linked
    (focus) change goes out as a pair, its exact old control beside it, for the same future Demo window."""
    from tools import paper_experiments

    item = study["proposal"]
    if why := unqualified(study):
        return {"status": why[0], "reason": why[1]}
    cohort = loss_cohort(study.get("focus")) if "lineage" in study else None
    if (study.get("focus") or {}).get("reason") in LOSS_REASONS and not cohort:
        return {"status": "blocked", "reason": "loss cohort membership or evaluator lineage is unverified"}
    recipes = {arm: fixed_recipe(item["strategy"], item[arm], item["recipe"])
               for arm in (("control", "candidate") if cohort else ("candidate",))}
    for recipe in recipes.values():
        check(recipe)
    if cohort:
        from tools.strategy_selector import PROSPECTIVE

        # The evaluator's verdict bytes, content-addressed, saved before any arm exists; admission checks them again
        body = json.dumps({k: v for k, v in study.items() if k != "demo"}, sort_keys=True, allow_nan=False).encode()
        digest = hashlib.sha256(body).hexdigest()
        ref = {"path": f"{EVIDENCE}/{digest[:20]}.json", "sha256": digest}
        if not (root / ref["path"]).exists():
            atomic_write(root / ref["path"], body.decode())
        # The common window is declared here, before either arm trades: from both arms' start for prospective look
        link = {"event_id": study["focus"]["event_id"], "cohort_id": cohort["cohort_id"],
                "control": recipes["control"]["param_hash"], "candidate": recipes["candidate"]["param_hash"],
                "evaluated_through_ms": study.get("evaluated_through_ms"), "window_ms": PROSPECTIVE,
                "evaluator_run": study["lineage"]["evaluator_run"], "evidence": ref}
        link["pair_id"] = paper_experiments.definition_id(link)
        if not evidence_ok(root, ref, link):
            return {"status": "blocked", "reason": "the stored evaluator evidence differs from or does not support this verdict"}
        made = {arm: _freeze(root, recipe, study, item, now, {**link, "arm": arm}) for arm, recipe in recipes.items()}
    else:
        made = {"candidate": _freeze(root, recipes["candidate"], study, item, now)}
    index = root / "logs/training" / CANDIDATES
    doc = paper_experiments.read(index, {})
    stored = doc.get("candidates", [])
    new = [c for c in made.values() if not any(row["id"] == c["id"] for row in stored)]
    if new:
        kept, evicted = _keep([*stored, *new])
        atomic_write(index, json.dumps({"schema": 2, "candidates": kept,
                                        "evicted": [*doc.get("evicted", []), *evicted][-INDEX_ROWS:]}))
    out = {"status": "eligible for Demo review", "candidate_id": made["candidate"]["id"],
           "proof": "awaiting B179 smoke and capacity"}
    if "control" in made:
        out.update(control_id=made["control"]["id"], pair_id=link["pair_id"], evidence=link["evidence"],
                   proof="awaiting B179 smoke and two free starts for the paired control and candidate")
    return out
