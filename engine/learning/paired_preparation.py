"""Admit independently verified local evidence for the paired exam, without building any of it."""
import hashlib
import json
import re
from collections import Counter

from engine.learning import comparison_costs, compass_windows, fit_history, holdout, manifest, paired_exam

SCOPE = "paired-scope.json"
APPROVAL = "preparation.json"
COMPARISON_APPROVAL = "comparison-preparation.json"
PRE_EXAM = paired_exam.HOME / "pre-exam"
PART = re.compile(r"fit_history/([A-Z0-9]+)/([0-9]{4}-(?:0[1-9]|1[0-2]))_[a-f0-9]{20}\.bin")
SEED_PINS = ("plan", "listings", "metrics", "settled_outcomes", "costs", "teaching")
SOURCE_PINS = (*SEED_PINS, "incumbent", "position_limit")
INPUT_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError, paired_exam.Gap)


def digest_pins(pins, names):
    return set(pins) == set(names) and all(paired_exam.SHA.fullmatch(pin) for pin in pins.values())


def screen(history, basis, home, actions, check):
    """Reuse the fit's row eligibility and entry filters, before the fit's stop-week embargo."""
    import numpy as np

    from engine.decisions import round_decision

    roster = round_decision.actions_by_id(actions)
    controls = {(*identity, spec["control_exit"]): i for i, (identity, spec) in enumerate(roster.items())}
    counts, partitions, teaching = Counter(), set(), []
    start, deadline = history["span"]
    if not history["parts"] or history["parts"].keys() != basis.keys():
        raise paired_exam.Gap("pre-exam history has no verified part inventory")
    for name, sha in sorted(history["parts"].items()):
        check()
        match = PART.fullmatch(name)
        if match is None or not paired_exam.SHA.fullmatch(sha):
            raise paired_exam.Gap(f"{name} has no valid pre-exam part pin")
        coin, month = match.groups()
        lo = holdout._ms(month)
        hi = holdout._ms(holdout._month(holdout._index(month) + 1))
        source = basis[name]
        bound = paired_exam.stamp(source["last_observed_ms"], "pre-exam source observation")
        lifetime = history["coins"].get(coin, {}).get(month)
        if ((coin, month) in partitions or source["sha256"] != sha or not start <= bound < deadline
                or not start <= lo < deadline or not lifetime):
            raise paired_exam.Gap(f"{name} has a late, duplicate or unbound source")
        partitions.add((coin, month))
        part = fit_history.read(home / name, sha)
        ms, end, known, numbers = (part[key] for key in ("ms", "end", "known", "action"))
        if (part["coin"].item() != coin or "settled_net_bps" in part
                or any(a.shape != ms.shape or a.ndim != 1 or a.dtype.kind not in "iu" for a in (ms, end, known, numbers))
                or np.any((ms < max(lo, lifetime[0])) | (ms >= min(hi, deadline, lifetime[1]))
                          | (ms > end) | (end > known) | (known > bound))
                or np.any((numbers < 0) | (numbers >= len(part["actions"])))):
            raise paired_exam.Gap(f"{name} contains rows outside its verified pre-exam partition")
        keep, codes = fit_history.select(part, roster, controls, (start, deadline), deadline)
        if len(set(zip(ms[keep].tolist(), codes.tolist()))) != len(keep):
            raise paired_exam.Gap(f"{name} contains duplicate control outcomes")
        counts.update(int(code) for code in codes)
        if month < holdout._day(deadline)[:7]:
            teaching.append(name)
    for coin, months in history["coins"].items():
        for month in months:
            if (coin, month) not in partitions and not history["left_out"].get(f"{coin} {month}"):
                raise paired_exam.Gap(f"{coin} {month} is missing from the pre-exam history without a named gap")
    return {strategy: counts[i] for i, (strategy, _) in enumerate(roster)}, teaching


def incumbent(home, record, recipe, candidate_recipes, cutoff, resolve_exits):
    """Verify the as-of best, its actual selection and the bytes it can execute before merging."""
    from engine.decisions import round_decision, strategy_selector
    from engine.learning import best_model

    if record["as_of_ms"] != cutoff - 1:
        raise paired_exam.Gap("incumbent as-of evidence differs from the exam boundary")
    named = record["named"]
    if named == {}:
        return {}, {}
    rid, chosen_on = named["round_id"], named["chosen_on"]
    lo, hi = (paired_exam.stamp(ms, "incumbent selection window") for ms in chosen_on)
    selected, available = (paired_exam.stamp(record[key], f"incumbent {key}") for key in ("selected_ms", "available_ms"))
    if not re.fullmatch(r"[a-f0-9]{32}", rid) or not 0 < lo < hi <= selected <= available < cutoff:
        raise paired_exam.Gap("incumbent selection or availability overlaps the exam")
    pins = record["pins"]
    if not digest_pins(pins, ("report", "policy", "exits")):
        raise paired_exam.Gap("incumbent has no verified report, policy and exit pins")
    report, policy, exits = (paired_exam.pinned_json(home / f"incumbent-{name}.json", pins[name])
                             for name in ("report", "policy", "exits"))
    exam = report["exam"]
    policy_at = paired_exam.stamp(policy["cutoff_ms"], "incumbent fit cutoff")
    if (report["round_id"] != rid or policy["round_id"] != rid or report["status"] != "completed"
            or not hi <= paired_exam.stamp(report["completed_ms"], "incumbent completion") <= selected
            or not 0 < policy_at < hi or (exam.get("window") or report["windows"]["evaluation"]) != chosen_on
            or report["signal_recipe"] != recipe or not best_model.can_replace(report)
            or policy["model_version"] != ((exam.get("paired") or {}).get("selected_version") or report["model_version"])
            or policy["model_version"] != manifest.digest({k: v for k, v in policy.items() if k != "model_version"})):
        raise paired_exam.Gap("incumbent policy or winning decision differs from its as-of evidence")
    roster = round_decision.actions_by_id(policy["actions"])
    needed = {variant for spec in roster.values() for variant in spec["allowed_exits"]}
    if (any(spec["settings_id"] != manifest.digest([spec["strategy"], spec["parameters"]]) for spec in roster.values())
            or not needed <= exits.keys()
            or {key: exits[key] for key in needed} != resolve_exits(needed)
            or any(exits[key] != candidate_recipes[key] for key in needed & candidate_recipes.keys())):
        raise paired_exam.Gap("incumbent has different, unsupported or missing pinned exits")
    strategy_selector.load_round(policy)
    return {"round_id": rid, "chosen_on": chosen_on, "policy": policy}, {key: exits[key] for key in sorted(needed)}


def verified_preparation(root, code, strategies, check, *, expected_approval=None, mode=None):
    """Read the preparation approved for Training."""
    home = root / PRE_EXAM
    try:
        approval = COMPARISON_APPROVAL if mode == comparison_costs.MODE else APPROVAL
        raw = (home / approval).read_bytes()
    except INPUT_ERRORS as error:
        raise compass_windows.Deferred(f"Paired pre-exam evidence: {error}") from error
    return preparation_contents(home, raw, code, strategies, check, expected_approval=expected_approval, mode=mode)


def baseline_registry(strategies):
    from engine.learning import strategy_choices

    return {name: spec.baseline() for name, spec in strategy_choices.registry(strategies).items()
            if name not in strategy_choices.NOT_TAUGHT}


def preparation_contents(home, raw, code, strategies, check, *, expected_approval=None, frozen_recipes=None, mode=None):
    """Derive the same scope from receipt bytes without publishing an approval."""
    from engine.decisions import strategy_selector
    from engine.demo import fill_sim
    from engine.learning import compass_round, entry_study, learning_round, outcomes, teaching
    from engine.strategies.compass_signals import VERSION

    try:
        pin = hashlib.sha256(raw).hexdigest()
        if expected_approval is not None and pin != expected_approval:
            raise paired_exam.Gap("the sealed preparation receipt changed")
        approved = json.loads(raw)
        windows = approved["windows"]
        if manifest.digest(windows) != manifest.digest(compass_windows.approved_paired()):
            raise paired_exam.Gap("the preparation calendar differs from the approved May 2025 through April 2026 exam "
                                  "and its six following months")
        window = compass_windows.fixed(windows["evaluation"])
        deadline = compass_windows.learning_end(windows)
        seed_cutoff = compass_round.boundary(windows)
        if frozen_recipes is None:
            expected_recipe = {**strategy_selector.signal_recipe(), "entry_contract": VERSION}
            resolve_exits = strategy_selector.exit_recipes
        else:
            expected_recipe, exits = frozen_recipes

            def resolve_exits(needed):
                return {name: exits[name] for name in sorted(needed)}

        recipe = approved["signal_recipe"]
        if mode not in (None, comparison_costs.MODE) or approved.get("paired_mode") != mode:
            raise paired_exam.Gap("preparation differs from the round's frozen comparison mode")
        simulation = mode == comparison_costs.MODE
        if simulation:
            from engine.risk import limits

            if "incumbent" in approved or "cap" in approved:
                raise paired_exam.Gap("comparison preparation contains historical incumbent or cap fields")
            cap = {"limit": limits.MAX_OPEN, "one_way": limits.MAX_ONE_WAY, "source": "Demo limits"}
        else:
            cap = approved["cap"]
            if (type(cap["limit"]) is not int or not 1 <= cap["limit"] <= 10 or not cap["source"]
                    or not 0 <= paired_exam.stamp(cap["available_ms"], "position cap availability") < window[0]):
                raise paired_exam.Gap("pre-exam position cap is unverified")
        if (approved["schema"] != 1 or approved["code"] != code
                or approved["strategies_sha256"] != manifest.digest(strategies)
                or not paired_exam.required(window) or not 0 < paired_exam.stamp(deadline, "learning deadline") <= seed_cutoff
                or recipe != expected_recipe or recipe.get("entry_contract") != VERSION
                or approved["fit_recipe"] != fit_history.RECIPE
                or not digest_pins(approved["sources"], SEED_PINS if simulation else SOURCE_PINS)
                or not 0 <= paired_exam.stamp(approved["costs_observed_ms"], "seed cost availability") < deadline
                or not fill_sim.measured(approved["calibration"])):
            raise paired_exam.Gap("pre-exam plan, code, recipe, costs, cap or source pins are unverified")
        history, calibration = approved["history"], approved["calibration"]
        if (history["span"] != [holdout._ms(outcomes.START), deadline] or history["recipe"] != recipe
                or history["half_life_days"] != fit_history.RECIPE["half_life_days"]
                or not isinstance(history["left_out"], dict) or not isinstance(history["coins"], dict)):
            raise paired_exam.Gap("pre-exam fit history has a different decision span, recipe or plan")
        if (not 0 < paired_exam.number(calibration["size_usd"], "seed cost size")
                or not 0 <= paired_exam.number(calibration["fee_maker_bps"], "seed maker fee") <= 100):
            raise paired_exam.Gap("seed cost recipe has invalid measured inputs")
        used_coins = {match[1] for name in history["parts"] if (match := PART.fullmatch(name))}
        cost_fields = (("fee", "all"), ("entry", "long|market"), ("entry", "short|market"),
                       ("stop", "long"), ("stop", "short"))
        for coin in sorted(used_coins):
            base = fill_sim.base(coin)
            costs = [fill_sim.real_bps(calibration, kind, coin, key) for kind, key in cost_fields]
            if base not in calibration["half_spread_bps"] or any(source != f"coin {base}" for _, source in costs):
                raise paired_exam.Gap(f"{coin} seed costs lack direct per-coin evidence")
            for amount, _ in costs:
                paired_exam.number(amount, f"{coin} seed cost")
        registry = baseline_registry(strategies)
        everything = strategy_selector.round_actions(registry)
        counts, candidates = screen(history, approved["part_sources"], home, everything, check)
        actions = strategy_selector.round_actions({name: spec for name, spec in registry.items()
                                                    if counts[name] >= entry_study.SCREENING_TRADES})
        if not actions:
            raise paired_exam.Gap("no strategy has 100 timely control outcomes")
        recipes = resolve_exits({exit_ for action in actions for exit_ in action["allowed_exits"]})
        if simulation:
            best, roster, paired_recipes = {}, actions, recipes
            binding = {"paired_mode": mode}
        else:
            best, previous = incumbent(home, approved["incumbent"], recipe, recipes, window[0], resolve_exits)
            roster = compass_round.merge_actions(actions, (best.get("policy") or {}).get("actions", ()))
            paired_recipes = {**previous, **recipes}
            binding = {"incumbent": approved["incumbent"]["named"], "incumbent_pins": approved["incumbent"].get("pins", {})}
        rule = {"version": "prior-closed-daily-quote-volume", "top": learning_round.TOP_COINS,
                "tie": "symbol", "as_of": "month-open", "later_gaps": "keep-rank", "window": window}
        material = {"schema": 1, "code": code, "windows": windows,
                    "window": window, "learning_end": deadline, "seed_cutoff": seed_cutoff, "signal_recipe": recipe,
                    "strategies_sha256": approved["strategies_sha256"], "approval_sha256": pin,
                    "cap": cap, "fit_recipe": fit_history.RECIPE, "rank_rule": rule, "actions": actions,
                    "recipes": paired_recipes, "roster": roster, **binding,
                    "scope": paired_exam.scope(recipe, paired_recipes, roster, cap["limit"], rule),
                    "history": {**history, "trades": counts}, "teaching_parts": candidates[::teaching.ONE_IN]}
        return material, best, calibration, everything
    except INPUT_ERRORS as error:
        raise compass_windows.Deferred(f"Paired pre-exam evidence: {error}") from error


def require_calendar(cohort, windows):
    if not isinstance(cohort, dict) or manifest.digest(cohort.get("windows")) != manifest.digest(windows):
        raise compass_windows.Deferred(
            "Paired pre-exam evidence: the verified archive calendar differs from the sealed exam plan")


def prepare(root, folder, resume, check):
    """Seal the verified preparation to this round before opening any exam input."""
    from engine.learning import compass_round

    try:
        scope_path = folder / SCOPE
        saved = compass_round.read(scope_path)
        inputs = compass_round.read(folder / "inputs.json")
        mode = resume.get("paired_mode")
        if any(doc is not None and doc.get("paired_mode") != mode for doc in (saved, inputs)):
            raise paired_exam.Gap("the sealed preparation uses a different comparison mode")
        if inputs is not None and (saved is None or inputs.get("paired_scope") != manifest.digest(saved)):
            reason = ((inputs.get("paired_source") or {}).get("reason") or
                      "The existing round has no matching v4 scope seal.")
            raise paired_exam.Gap(reason)
        if saved is None and "cohort" in resume:
            raise paired_exam.Gap("the frozen archive calendar is missing its original paired scope seal")
        if saved is None and ((folder / "round.json").exists() or (folder / compass_round.TEACHING).exists()
                              or compass_round.staged_inputs(folder)):
            raise paired_exam.Gap("The existing round started before a v4 scope seal.")
        if saved is not None and (saved["round_id"] != folder.name or saved["code"] != resume["code"]
                                  or saved["strategies_sha256"] != manifest.digest(resume["strategies"])):
            raise paired_exam.Gap("the sealed preparation receipt changed")
        material, best, calibration, everything = verified_preparation(
            root, resume["code"], resume["strategies"], check,
            expected_approval=saved["approval_sha256"] if saved is not None else None, mode=mode)
        if "cohort" in resume:
            require_calendar(resume["cohort"], material["windows"])
        seal = {**material, "round_id": folder.name}
        compass_round.write_once(scope_path, seal)
        return seal, best, calibration, everything
    except compass_windows.Deferred:
        raise
    except INPUT_ERRORS as error:
        raise compass_windows.Deferred(f"Paired pre-exam evidence: {error}") from error


def monthly_rank(month, opening, receipt):
    """Recompute the existing ranking on the listing and prior-day volumes known at this opening."""
    from engine.learning import entry_search, outcomes

    if receipt["opening_ms"] != opening or not digest_pins(receipt["sources"], ("listing", "volume", "omissions", "contracts")):
        raise paired_exam.Gap(f"{month} has no verified opening rank evidence")
    previous, prior, lo = entry_search._rank_period(month)
    listing = {}
    for coin, (on, off, seen) in receipt["listing"].items():
        if not re.fullmatch(r"[A-Z0-9]+USDT", coin) or paired_exam.stamp(seen, "listing observation") > opening:
            raise paired_exam.Gap(f"{month} {coin} listing is unknown at opening")
        listing[coin] = [on, off]
    if not entry_search._valid_listing(listing):
        raise paired_exam.Gap(f"{month} has invalid dated listing spans")
    left_out, daily = {}, {}
    candidates = {coin: days for coin, _, _, days in entry_search._rank_candidates(listing, prior, lo)}
    for coin, (seen, why) in receipt["left_out"].items():
        if coin not in candidates or not isinstance(why, str) or not why or paired_exam.stamp(seen, "rank omission") > opening:
            raise paired_exam.Gap(f"{month} {coin} rank omission was unknown at opening")
        left_out[coin] = why
    volumes = receipt["volumes"]
    if set(volumes) != candidates.keys() - left_out.keys():
        raise paired_exam.Gap(f"{month} prior volume evidence is incomplete")
    for coin, rows in volumes.items():
        day = outcomes.bc.DAY_MS
        wanted = range(lo - candidates[coin] * day, lo, day)
        if [row[0] for row in rows] != list(wanted):
            raise paired_exam.Gap(f"{coin} lacks the complete {previous} volume window")
        for when, volume, seen in rows:
            amount = paired_exam.number(volume, "prior quote volume")
            if amount < 0 or not when + day <= paired_exam.stamp(seen, "prior volume availability") <= opening:
                raise paired_exam.Gap(f"{coin} prior quote volume was unknown at {month} opening")
            daily[coin, when] = (None, None, None, amount)
    rank = entry_search._archived_rank(None, listing, month, read_daily=lambda coin, when: daily[coin, when], left_out=left_out)
    if left_out:
        rank["left_out"] = left_out
    contracts, insts = receipt["contracts"], {}
    if set(contracts) != set(rank["coins"]):
        raise paired_exam.Gap(f"{month} ranked coins lack exact swap identities")
    for coin, (inst, on, off, seen) in contracts.items():
        if (not re.fullmatch(r"[A-Z0-9]+-USDT-SWAP", inst) or inst in insts
                or not paired_exam.stamp(on, "swap listing") <= opening < paired_exam.stamp(off, "swap end")
                or paired_exam.stamp(seen, "swap identity availability") > opening):
            raise paired_exam.Gap(f"{month} {coin} swap identity or life was unknown at opening")
        insts[inst] = off
    return rank, insts


def verify_bytes(path, sha, check, *, part=False):
    """Verify the exact bytes that the runtime will read, without decoding future parts."""
    actual = hashlib.sha256()
    with path.open("rb") as stream:
        if part and stream.read(32).hex() != sha:
            raise paired_exam.Gap(f"{path.name} has the wrong history part header")
        while block := stream.read(manifest.CHUNK):
            check()
            actual.update(block)
    if actual.hexdigest() != sha:
        raise paired_exam.Gap(f"{path.name} differs from its verified bytes")


def admit(root, seal, cohort, check, *, frozen=None):
    """Verify the post-window bundle against the early seal before allowing any held-out scoring."""
    try:
        simulation = seal.get("paired_mode") == comparison_costs.MODE
        if frozen is not None and frozen["paired_scope"] != manifest.digest(seal):
            raise paired_exam.Gap("the final inputs belong to a different paired scope")
        window = seal["window"]
        home = paired_exam.location(root, window)
        raw = (home / "verification.json").read_bytes()
        verified = json.loads(raw)
        approval_sha = hashlib.sha256(raw).hexdigest()
        if frozen is not None and frozen["paired_source"]["verification_sha256"] != approval_sha:
            raise paired_exam.Gap("the sealed bundle verification receipt changed")
        # Bundle material is known before Start; the local seal also binds the new round ID.
        prep = manifest.digest({name: value for name, value in seal.items() if name != "round_id"})
        sources = ("opening_ranks", "entry_coverage", "carry", "settled_history")
        if simulation != (comparison_costs.SOURCE in verified["sources"]):
            raise paired_exam.Gap("bundle verification does not match the round's frozen comparison mode")
        if simulation:
            sources += (comparison_costs.SOURCE,)
        if (verified["schema"] != 1 or verified["preparation"] != prep
                or not paired_exam.SHA.fullmatch(verified["manifest_sha256"])
                or not digest_pins(verified["sources"], sources)):
            raise paired_exam.Gap("bundle lacks independent verification for the sealed preparation")
        sha = verified["manifest_sha256"]
        prior = {} if frozen is None else frozen["paired_source"]
        info = paired_exam.pinned_json(home / "manifest.json", sha)
        cost_pin = {}
        if simulation != (comparison_costs.PIN in info):
            raise paired_exam.Gap("bundle cost pin does not match the round's frozen comparison mode")
        if simulation:
            cost_sha = info.get(comparison_costs.PIN)
            if not cost_sha or cost_sha != verified["sources"].get(comparison_costs.SOURCE):
                raise paired_exam.Gap("Comparison costs differ from their independent verification pin")
            comparison_costs.load(home, cost_sha)
            cost_pin[comparison_costs.PIN] = cost_sha
        spans = paired_exam.spans(window)
        if (info["schema"] != 3 or info["venue"] != "OKX" or info["window"] != window or info["preparation"] != prep
                or info["fit_recipe"] != seal["fit_recipe"] or info["opening_scope"] != seal["scope"]
                or info["months"].keys() != spans.keys()):
            raise paired_exam.Gap("bundle differs from the frozen window, recipe, roster or rules")
        ranks, membership, gaps = {}, {}, {}
        for month, span in spans.items():
            check()
            tape = info["months"][month]
            rank, membership[month] = monthly_rank(month, span[0],
                                                    paired_exam.pinned_json(home / f"{month}.rank.json", tape["rank_sha256"]))
            ranks[month] = rank
            ranked = cohort["months"].get(month)
            if rank != ranked:
                changed = sorted(set((ranked or {}).get("coins", ())) ^ set(rank["coins"]))
                raise paired_exam.Gap(f"{month} ordinary replay cohort differs from its opening rank: {changed or 'rank or listing evidence'}")
        scope = paired_exam.scope(seal["signal_recipe"], seal["recipes"], seal["roster"], seal["cap"]["limit"], ranks)
        if info["scope"] != scope:
            raise paired_exam.Gap("bundle realized scope differs from the verified opening ranks")
        for month, span in spans.items():
            tape = info["months"][month]
            if month in prior.get("gaps", {}):
                gaps[month] = prior["gaps"][month]
                continue
            try:
                _, missing = paired_exam.covered(home, month, span, scope, tape, allow_gaps=True,
                                                 comparison_sha=cost_pin.get(comparison_costs.PIN))
                if missing:
                    gaps[month] = missing
                else:
                    verify_bytes(home / f"{month}.jsonl", tape["sha256"], check)
            except INPUT_ERRORS as error:
                if frozen is not None:
                    raise
                gaps[month] = {"coverage": str(error)}
        settled = paired_exam.settled_manifest(info, seal["seed_cutoff"], window)
        if set(settled["first_decision_ms"]) != settled["parts"].keys():
            raise paired_exam.Gap("settled history is missing decision bounds")
        part_gaps = dict(prior.get("part_gaps", {}))
        for name, part_sha in settled["parts"].items():
            first = paired_exam.stamp(settled["first_decision_ms"][name], "partition first decision")
            if not settled["start_ms"] <= first < window[1]:
                raise paired_exam.Gap(f"{name} starts outside the settled history")
            if name in part_gaps:
                continue
            try:
                verify_bytes(home / name, part_sha, check, part=True)
                verify_bytes(home / name.replace(".bin", ".closes.json"), settled["closes"][name], check)
            except (OSError, paired_exam.Gap) as error:
                if frozen is not None:
                    raise
                part_gaps[name] = str(error)
        funding = paired_exam.pinned_json(home / "funding-history.json", settled["funding_sha256"])
        paired_exam.Funding(funding, [settled["start_ms"], window[0]], scope)
        pin = {"sha256": sha, "verification_sha256": approval_sha, "scope": scope, "gaps": gaps, "part_gaps": part_gaps,
               **cost_pin}
        if frozen is not None and frozen["paired_source"] != pin:
            raise paired_exam.Gap("the verified bundle differs from the original final inputs")
        return pin, membership
    except INPUT_ERRORS as error:
        raise compass_windows.Deferred(f"Paired exam bundle: {error}") from error
