"""fit and evaluate a strategy/exit selector inside the automatic Training round.

The fit purges each decision using its latest exit and adds a one-day embargo at each split.
B152 prospective evaluation uses a separate 14-day embargo after a candidate is frozen.

the experimental tier.
Every round (and every B170 consumer-code job) runs, on the decisions after each one's freeze plus the embargo, the newest
frozen selector candidate, every frozen "selector entry x B128 exit" policy (F1, frozen with its own hash and judged by
B152 exactly like the selector), every frozen B128 version (its exact bytes archived by hash), the newest selector
candidate with each frozen B166 version layered on its cow_milker trades (F2: inposition_trades.json, only after the
B166 freeze plus the embargo, coverage reported), every frozen B131 discovery and a predeclared budget of bounded
variants (strategy x B164a/B160 exit). Each is reported in research_results (policy and artifact hashes, actions, n,
net) and written to the one ledger as an exploratory line with its own trial id: never a B152 look, never a claim.
A candidate that passes the technical checks (it runs on the outcome table, causal inputs, real costs, B150 limits,
TECH_MIN trades, a reproducible hash) is listed in logs/training/demo_candidates.json for B179; the validated state still
needs the unchanged 16-week look (evaluate_policy). Fixed controls and no trade stay in every report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import sys
import time
import zlib

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import champion_test  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import evolve  # noqa: E402
import executable  # noqa: E402
import experience  # noqa: E402
import holdout  # noqa: E402
import manifest  # noqa: E402
import numpy as np  # noqa: E402
import outcomes  # noqa: E402
import situation_map as situations  # noqa: E402
import train_all_strategies as ta  # noqa: E402
import walk_forward  # noqa: E402
from state import atomic_write  # noqa: E402

STATUS = "strategy_selector.json"
POLICIES = "selector_policies.json"
DISCOVERIES = "selector_discoveries.json"
SOURCES = ("tools/strategy_selector.py", "tools/inposition.py", "tools/train_all_strategies.py", "tools/walk_forward.py", "tools/outcomes.py",
           "tools/evolve.py", "tools/situation_map.py", "tools/executable.py", "tools/holdout.py", "tools/evidence.py",
           "tools/champion_test.py", "tools/fill_sim.py", "assist.py")
EXECUTION = ("tools/backtest.py", "tools/train_entry_model.py", "risk.py", "config.py")
COST_INPUTS = ("fee_taker_bps", "k", "half_spread_bps", "default_half_spread_bps", "size_usd", "real", "size_samples", "fills_with_book", "legacy")
CAUSAL = tuple(name for name in ta.INPUTS if name not in ta.HIDDEN)
READ = (*CAUSAL, "btc_wild", *(name for name in ta.OPTIONAL if name not in ta.HIDDEN))
FEATURES = (*CAUSAL, "exit_variant", "coin_group")
CATEGORICAL = ("strategy", "exit_variant", "coin_group")
DAY = evidence.DAY_MS
EMBARGO = DAY
FOLD = 28 * DAY
LEAST = 100
FIT_SIGNAL_LIMIT = 12_000
DISCOVERY_LIMIT = 4
PENDING_LOOK_EXIT = 20   # a postponed refit, not a worker failure
DISCOVERY_LOOK = "B165 B131 discovery"
POLICY_LOOK = "B165 frozen selector"
POLICY_COMPARISON = "B165 frozen selector vs champion"
SELECTOR_FIELDS = ("model_hash", "margin", "discoveries", "code", "schema", "rule", "limit", "champion")
PROSPECTIVE = 16 * 7 * DAY
DRIFT, REVIEW = "selector_drift.json", "selector_review.json"   # in logs/training; the review flag in state/
DRIFT_INPUTS = ("btc_30d_pct", "btc_wild", "raw_score")          # causal inputs the selector uses, watched by ADWIN
RESEARCH = "B178 exploratory"            # the ledger "what" of a research run: never a look
COMBINED = "selector_b128"               # F1: the selector's entries with B128's exits, a policy of its own
ADAPTIVE_HOME = "adaptive"               # logs/training/selector/adaptive/<hash>.json: every B128 version's exact bytes
VARIANT_POOL = "selector_variants.json"  # bounded variants, frozen when first seen
VARIANT_BUDGET = 24                      # bounded variants at most, in the predeclared order of variant_definitions(limit)
TECH_MIN = 30                            # technical check: at least this many trades on the outcome table
PAIRED = "B165 historical forward: selector minus champion"   # one paired line on the same opportunities
MISSING, UNEXPLAINED, BELOW_MARGIN, TRADING_LIMIT, ENTERED = range(5)
SKIP_REASONS = ("missing data", "unexplained", "edge below margin", "trading limit")
DEMO = "demo_candidates.json"            # the hand-off to Demo
B166_TRADES = "inposition_trades.json"   # tools/inposition.TRADES
B166_BASE = "cow_milker"                 # tools/inposition.BASE
UNIVERSE = ("breakout",)                 # the Demo signal universe of a scoped candidate (B179: what the lab emits that
                                         # matches Training's recipe; accel only once its signal parity is shown)
VARIANTS = tuple(name for name, _, _ in outcomes.variants())


def round_actions(selected, allowed_exits=None, *, target_experiment=False):
    """Translate tuning's selected recipes into the immutable roster for fit and Demo."""
    from engine.learning import exit_evidence
    from engine.learning.strategy_registry import fits

    allowed_exits = allowed_exits or {}
    roster = []
    for strategy, choice in sorted(selected.items()):
        params, control = choice["parameters"], choice["exit"]
        exits = {control, *allowed_exits.get(strategy, ())}
        if target_experiment and exit_evidence.offered(strategy, control):
            exits.add(exit_evidence.ALTERNATE)
        if not fits(strategy, exits):
            raise ValueError("the round action has an incompatible native exit")
        roster.append({"strategy": strategy, "settings_id": manifest.digest([strategy, params]),
                       "parameters": params, "control_exit": control,
                       "allowed_exits": sorted(exits)})
    return roster


def _round_action_codes(roster):
    return {action: code for code, action in enumerate(sorted(
        (*identity, exit_variant) for identity, spec in roster.items() for exit_variant in spec["allowed_exits"]))}


def fit_round(rows, *, round_id, cutoff_ms, validation_start_ms, margin_bps, actions, exit_findings=(),
              holdout_windows=(), prospective_exit_trials=()):
    """Freeze the single selected LightGBM lineage for later held-out replay and Demo."""
    from engine.decisions import round_decision
    from engine.learning.round_booster import fit_round_booster

    if (not isinstance(round_id, str) or not round_id or type(cutoff_ms) is not int
            or type(validation_start_ms) is not int or round_decision.number(margin_bps) is None or margin_bps < 0):
        raise ValueError("the round needs a valid cutoff and its existing scoring margin")
    roster = round_decision.actions_by_id(actions)
    findings = sorted((finding for finding in exit_findings
                       if finding["verdict"] == "validated" and finding["available_ms"] < cutoff_ms),
                      key=lambda finding: finding["result_id"])
    booster, counts = fit_round_booster(
        rows, cutoff_ms=cutoff_ms, validation_start_ms=validation_start_ms, roster=roster,
        codes=_round_action_codes(roster), holdout_windows=tuple(holdout_windows),
    )
    snapshot = {"schema": 1, "lineage": "lightgbm", "round_id": round_id, "cutoff_ms": cutoff_ms,
                "validation_start_ms": validation_start_ms, "margin_bps": float(margin_bps),
                "actions": list(roster.values()), "model_text": booster.model_to_string(),
                "features": list(round_decision.FEATURES), "exit_findings": findings, **counts}
    if prospective_exit_trials:
        snapshot["prospective_exit_trials"] = prospective_exit_trials
    # Detach the snapshot from mutable tuning and evidence data before publication.
    snapshot = json.loads(json.dumps(snapshot, allow_nan=False))
    return {**snapshot, "model_version": manifest.digest(snapshot)}


def load_round(snapshot):
    """Load a pinned round snapshot. Its exact features and policy are part of the model version."""
    import lightgbm as lgb
    from engine.decisions import round_decision

    body = {name: value for name, value in snapshot.items() if name != "model_version"}
    if (snapshot.get("schema") != 1 or snapshot.get("lineage") != "lightgbm"
            or manifest.digest(body) != snapshot.get("model_version")
            or tuple(snapshot.get("features", ())) != round_decision.FEATURES
            or round_decision.number(snapshot.get("margin_bps")) is None or snapshot["margin_bps"] < 0):
        raise ValueError("the LightGBM round snapshot does not match the decision contract")
    snapshot = json.loads(json.dumps(snapshot, allow_nan=False))
    roster = round_decision.actions_by_id(snapshot["actions"])
    booster = lgb.Booster(model_str=snapshot["model_text"])
    if tuple(booster.feature_name()) != round_decision.FEATURES:
        raise ValueError("the LightGBM model features do not match the round")
    if "winners" in snapshot:
        round_decision.check_winners(snapshot["winners"], roster)
    return snapshot, roster, _round_action_codes(roster), booster.predict


def demo_decision(runtime, opportunity):
    """Use the frozen replay policy on a decision-time opportunity in Demo."""
    from engine.decisions.round_decision import decide

    return decide(runtime, opportunity)


def replay_round(runtime, opportunities):
    """Yield the same receipts as Demo; outcomes are available to evaluation after inference."""
    for opportunity in opportunities:
        yield demo_decision(runtime, opportunity)


def round_performance(decisions, outcomes):
    """Report opportunity counts, settled net return and realized drawdown by regime."""
    from engine.decisions.round_decision import summarize

    return summarize(decisions, outcomes)


def _round_label_records(opp, spec, supported, arms, cohort, net_basis):
    from engine.decisions import round_decision
    from engine.learning import exit_evidence, paired_exits

    coin, ms, strategy = opp["coin"], opp["decision_ms"], spec["strategy"]
    new_records = {}
    for exit_variant in supported:
        arm = arms.get(exit_variant)
        if arm is None or arm.label_end_ms <= ms:
            continue
        detail = getattr(arm, "exit_evidence", None)
        if arm.reason in outcomes.UNFINISHED and detail is None:
            continue
        net = round_decision.number(arm.net_bps)
        if net is None:
            raise ValueError("a completed replay arm has no finite net label")
        paired_fields = ("entry_id", "protection_id", "cost_model_id", "net_cost_basis", "gross_bps", "costs_bps",
                         "mfe_bps", "hold_min", "fwd_1d_bps")
        record = {"opportunity": opp, "source": "replay", "strategy": strategy,
                       "settings_id": spec["settings_id"], "exit_variant": exit_variant,
                       "closed_ms": arm.label_end_ms, "label_end_ms": arm.label_end_ms,
                       "available_ms": arm.label_end_ms, "net_bps": net, **net_basis,
                       **{name: getattr(arm, name) for name in paired_fields if hasattr(arm, name)}}
        if detail:
            record.update({name: detail[name] for name in (
                "closed_ms", "available_ms", "mfe_bps", "hold_min", "gross_bps", "costs_bps")})
            record.update(exit_evidence=detail,
                          net_cost_basis="versioned simulated net",
                          entry_id=manifest.digest([coin, ms, detail["entry"]]),
                          protection_id=manifest.digest(detail["protection"]) if detail["protection"] else None)
        new_records[exit_variant] = record
    a, b = (new_records.get(name) for name in (exit_evidence.CONTROL, exit_evidence.ALTERNATE))
    if cohort and paired_exits.target_pair_status(a, b, cohort) == "eligible":
        if paired_exits.priced(a) and paired_exits.priced(b) and a["available_ms"] and b["available_ms"]:
            b["experiment_fit_eligible"] = True
            b["paired_available_ms"] = max(a["available_ms"], b["available_ms"])
    return new_records.values()


def round_replay_inputs(root, table, source, phase, actions, *, recipe=None, check=lambda: None):
    """Join one pinned causal feature window to the tuning source's exact outcome phase."""
    if recipe and recipe.get("entry_contract"):
        from engine.learning import compass_replay

        return compass_replay.inputs(source, phase, actions, recipe, _round_label_records, check=check)

    from contextlib import ExitStack
    from itertools import chain
    import pyarrow.parquet as pq

    from engine.decisions import round_decision
    from engine.learning.entry_search import _TuningSource
    from engine.learning import exit_evidence
    from engine.learning.strategy_registry import NATIVE_EXITS, native

    table = Path(table)
    train = Path(root) / "logs" / "training"
    lo, hi = source.windows[phase]
    roster = round_decision.actions_by_id(actions)
    excluded = getattr(source, "excluded", ())
    by_strategy = {}
    for (strategy, _), spec in roster.items():
        if strategy not in excluded:
            by_strategy.setdefault(strategy, []).append(spec)
    exits_by_strategy = {strategy: {exit_id for spec in specs for exit_id in spec["allowed_exits"]
                                    if native(exit_id) == (strategy in NATIVE_EXITS)}
                         for strategy, specs in by_strategy.items()}
    includes = getattr(source, "includes", lambda _coin, _ms: True)
    market_features = getattr(source, "market_features", None)
    net_basis = {}
    if isinstance(source, _TuningSource):
        # This source verifies the published row bytes and reprices their funding-inclusive result.
        net_basis = {"net_cost_basis": "published simulated net", "cost_model_id": source.cost_model_id}
    labels = {}
    alternate_strategies = {strategy for strategy, specs in by_strategy.items() if any(
        exit_evidence.offered(strategy, spec["control_exit"]) and exit_evidence.ALTERNATE in spec["allowed_exits"]
        for spec in specs)}
    extras = (source.load(phase, alternate_strategies, exit_experiment=True)
              if isinstance(source, _TuningSource) and alternate_strategies else ())
    for count, item in enumerate(chain(source.load(phase, by_strategy), extras)):
        if count % 8192 == 0:
            check()
        if (item.exit not in exits_by_strategy.get(item.strategy, ()) or not lo <= item.decision_ms < hi
                or not includes(item.coin, item.decision_ms)):
            continue
        key = item.coin, item.decision_ms, item.strategy
        group = labels.setdefault(key, {})
        if item.exit in group:
            raise ValueError("the pinned outcome phase contains a duplicate round arm")
        group[item.exit] = item

    parquet, _, pin = _b379_ledger_scope(train, table)
    opportunities, signals_seen, joined = {}, set(), []

    def opportunity(coin, ms):
        return opportunities.setdefault((coin, ms), {
            "opportunity_id": f"{coin}:{ms}", "coin": coin, "decision_ms": ms, "market": None, "signals": None,
        })

    with ExitStack() as stack:
        stream, stamp = _b379_open_parquet(parquet, pin, stack)
        with pq.ParquetFile(stream) as reader:
            present = set(reader.schema_arrow.names)
            identity = ("symbol", "strategy", "decision_ms")
            required = (*identity, "side", "raw_score", "btc_30d_pct", "btc_wild")
            if not set(required) <= present:
                raise ValueError("the round's pinned decision table lacks required causal features")
            features = [name for name in (*round_decision.SIGNAL_INPUTS, "btc_wild") if name in present]
            def phase_batches():
                for batch in reader.iter_batches(columns=[*identity, *features], use_threads=False, batch_size=8192):
                    yield (row for row in batch.to_pylist() if row["strategy"] != "cmom")
                if "cmom" in by_strategy:
                    yield getattr(source, "cmom_signals", lambda _phase: ())(phase)

            for batch in phase_batches():
                check()
                for signal in batch:
                    coin, strategy, ms = (signal[name] for name in identity)
                    if (strategy not in by_strategy or type(ms) is not int or not lo <= ms < hi
                            or not includes(coin, ms)):
                        continue
                    key = coin, ms, strategy
                    if key in signals_seen:
                        raise ValueError("the pinned decision table contains a duplicate causal signal")
                    signals_seen.add(key)
                    opp = opportunity(coin, ms)
                    side = round_decision.number(signal["side"])
                    trend = round_decision.number(signal["btc_30d_pct"])
                    wild = round_decision.number(signal["btc_wild"])
                    if side in (-1, 1) and trend is not None and wild is not None:
                        context = {"available_ms": ms, "btc_30d_pct": trend * side, "btc_wild": wild}
                        if opp["market"] not in (None, context):
                            raise ValueError("causal signals disagree about the same market opportunity")
                        opp["market"] = context
                    for name in identity:
                        del signal[name]
                    del signal["btc_wild"]
                    arms = labels.pop(key, {})
                    if market_features is not None:
                        span, volume = map(round_decision.number, market_features(phase, coin, ms))
                        if span is None or volume is None:
                            continue
                    else:
                        liquidity = next(iter(arms.values()), None)
                        span = round_decision.number(getattr(liquidity, "range_bps", None))
                        volume = round_decision.number(getattr(liquidity, "dollar_volume", None))
                    if opp["signals"] is None:
                        opp["signals"] = []
                    for spec in by_strategy[strategy]:
                        base = getattr(arms.get(exit_evidence.CONTROL), "exit_evidence", None)
                        alternate = getattr(arms.get(exit_evidence.ALTERNATE), "exit_evidence", None)
                        cohort = exit_evidence.entry_cohort(base, alternate) if strategy in alternate_strategies else None
                        supported = [exit_id for exit_id in spec["allowed_exits"] if exit_id in exits_by_strategy[strategy]]
                        signal_row = {
                            "strategy": strategy, "settings_id": spec["settings_id"], "available_ms": ms,
                            "inputs": signal, "eligible": True,
                            "range_bps": span, "dollar_volume": volume,
                            # The fixed replay execution budget is known at entry. Simulated realized costs are labels.
                            "cost_bps": dict.fromkeys(supported, outcomes.COST),
                        }
                        if cohort:
                            signal_row["exit_cohort"] = cohort
                        opp["signals"].append(signal_row)
                        joined.extend(_round_label_records(opp, spec, supported, arms, cohort, net_basis))
        if _b379_stamp(parquet) != stamp:
            raise ValueError("the pinned round decision table changed during its read")
    for coin, ms, _ in labels:
        opportunity(coin, ms)
    if not any(item["market"] is not None for item in opportunities.values()):
        raise ValueError("the pinned replay phase has no usable decision-time market evidence")
    ordered = [opportunities[key] for key in sorted(opportunities, key=lambda x: (x[1], x[0]))]
    return {"opportunities": ordered, "rows": joined}


def read(path):
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def save(path, got):
    atomic_write(path, json.dumps(got, sort_keys=True, indent=1))


def setup(root, table):
    train = root / "logs" / "training"
    status = read(train / outcomes.STATUS)
    window = status.get("window") or []
    if not window or status.get("left_out"):
        return None
    index = outcomes.unit_index(train, status)
    if index is not None:
        scope = outcomes.load_scope(root)
        if not index or scope is None or scope["table"] != table.name:
            return None
    spans = [(holdout._ms(m), holdout._ms(holdout._month(holdout._index(m) + 1))) for m in sorted(set(window))]
    spans = _b379_qualified_spans(spans)
    if not spans:
        return None
    current = outcomes.current_span(root, window)   # the running month's matured outcomes, after the window
    if current and current[0] >= spans[-1][1]:
        spans.append(current[:2])
    rule = ta.rule_of(table)
    champion = root / "models" / f"lightgbm_all_{rule}.txt"
    limit, source = executable.live_max_positions(root)
    return train, spans, rule, champion, limit, source


def signature(root, table):
    """Content identity for the joined outcomes, execution controls, and discovery definitions."""
    plan = setup(root, table)
    if plan is None:
        return None
    train, spans, rule, champion, limit, source = plan
    months = {time.strftime("%Y-%m", time.gmtime(lo / 1000)) for lo, _ in spans}
    index = outcomes.unit_index(train)
    if index is None:
        units = sorted(str(f.relative_to(train)) for f in (train / outcomes.HOME).glob("*/*/*.csv.gz") if f.name[:7] in months)
    else:
        units = sorted(name for name in index | outcomes.published(train) if Path(name).name[:7] in months)
    if not units:
        return None
    # B164a unit names contain content-derived keys, independent of rebuild time.
    evo = read(train / "evolve.json")
    definitions = sorted({manifest.digest(d) for c in (evo.get("population") or [])[:DISCOVERY_LIMIT]
                          if (d := definition(c)) is not None})
    meta = read(champion.with_suffix(".json"))
    cal = outcomes.fs.load(train)
    controls = [evidence.file_hash(champion), {name: meta.get(name) for name in ("features", "split_ms")},
                {name: cal.get(name) for name in COST_INPUTS}]
    versions = manifest.packages()
    real_check = evidence.file_hash(experience.store_dir(root) / "trades.jsonl")
    adaptive = adaptive_policy(root, train)
    adaptive_input = [adaptive[0], adaptive[1]] if adaptive else None
    current = current_table(root, spans)
    inputs = [manifest.table_inputs(table), units, spans, rule, limit, source, controls, definitions,
              real_check, adaptive_input, evidence.file_hash(current) if current else None,
              evidence.file_hash(train / B166_TRADES), _b379_loss_proof_pins(train)]
    pin = _prospective_retry_pin(train, read(train / STATUS).get("prospective_wait"))
    if pin is not None:
        inputs.append({"prospective_outcomes": pin})
    return _fit_inputs(root, inputs,
                               (*SOURCES, *EXECUTION, "tools/bootstrap.py", "tools/experience.py", "tools/adaptive_exit.py",
                                "tools/loss_tests.py"),
                               {p: versions.get(p) for p in ("python", "numpy", "lightgbm")})


def _fit_inputs(root, inputs, sources, versions):
    """manifest.fit_inputs, except that a source edited only to orchestrate B193's worker parts keeps its prior
    identity (selector_work.cache_source), so no cached fit, signature or policy schema changes because of it."""
    from tools.worker_farm.selector_work import cache_source

    from tools.frozen_round import code_root   # a frozen job hashes the code it runs
    from tools.paths import real_file

    tree = code_root(root)
    paths = [real_file(tree / name) for name in sources]
    return manifest.digest([inputs, versions, [cache_source(name, manifest.sha256(p)) if p.is_file() else None
                                               for name, p in zip(sources, paths)]])


def policy_schema(root):
    return _fit_inputs(root, [FEATURES, outcomes.variants(), ta.STRATEGIES], (*EXECUTION, *SOURCES), None)


def current_table(root, spans):
    """the running month's decision table when setup() added its span, else None."""
    current = outcomes.current_span(root, read(root / "logs" / "training" / outcomes.STATUS).get("window") or [])
    return current[2] if current and tuple(current[:2]) in {tuple(s) for s in spans} else None


class IncompleteOutcomeJoin(ValueError):
    """The decision tape could not be joined to an unambiguous set of outcome variants."""

    def __init__(self, message, scopes, coverage):
        super().__init__(message)
        self.scopes = scopes
        self.coverage = coverage


def _outcome_publication(train):
    """Snapshot the two publishers that can supply labels to the ordinary join."""
    receipts = []
    try:
        for name in (outcomes.STATUS, outcomes.APPEND):
            path = train / name
            try:
                stamp = _b379_stamp(path)
            except FileNotFoundError:
                receipts.append((None, {}))
                continue
            receipt = read(path)
            if _b379_stamp(path) != stamp:
                return None
            receipts.append((stamp, receipt))
    except (OSError, ValueError):
        return None
    return tuple(receipts)


def _pending_plans(train):
    plans = {}
    for cid, item in read(train / DISCOVERIES).items():
        candidate = item.get("definition") or {}
        if candidate.get("prospective") and definition(candidate) is not None and not item.get("look") and not item.get("window_set_aside"):
            if window := _look_window(candidate, item.get("freeze")):
                plans[cid] = (window, candidate)
    for cid, policy in read(train / POLICIES).items():
        if (policy.get("prospective") and not policy.get("look") and not policy.get("window_set_aside")
                and not policy.get("registration_pending")):
            if window := _look_window(policy, policy.get("freeze")):
                plans[cid] = (window, None)
    return plans


def _coverage_scope(data, window, candidate):
    start, end = window
    cohort = (data["ts"] >= start) & (data["ts"] < end)
    if candidate is not None:
        cohort &= matches(data, candidate)
    names = data["coin_names"]
    return cohort, [names[i] for i in np.unique(data["coin"][cohort])]


def _coverage_requests(plans, scopes):
    requests = {}
    for cid, coins in scopes.items():
        if cid not in plans or not isinstance(coins, list):
            continue
        start, end = plans[cid][0]
        months = _window_months(start, end + ta.GAP)
        for coin in coins:
            if isinstance(coin, str) and coin.isascii() and coin.isalnum() and coin.isupper():
                requests.setdefault(coin, set()).update(months)
    return requests


def _local_stamp(path, owner):
    if not path.resolve().is_relative_to(owner):
        raise ValueError("the outcome input leaves its local inventory")
    return _b379_stamp(path)


def _coin_outcome_inventory(train, candles, store, listed, shown, index, coin, months):
    bounds = listed.get(coin, (0, 10**15))
    if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or any(type(ms) is not int for ms in bounds)
            or not 0 <= bounds[0] < bounds[1]):
        return {}
    candle_root, store_root = candles.resolve(), store.resolve()
    coin_dir = store / coin
    archive_dir = candles / coin / "1m"
    if not coin_dir.resolve().is_relative_to(store_root) or not archive_dir.resolve().is_relative_to(candle_root):
        return {}
    required = {time.strftime("%Y-%m", time.gmtime(lo / 1000)): (lo, hi)
                for lo, hi in months if lo < bounds[1] and hi > bounds[0]}
    inventory = {(coin, lo, hi): {"listed": tuple(bounds)} for lo, hi in months}
    if not required:
        return inventory
    periods = {}
    for lo, hi in outcomes.tm.year_spans(candles, coin, outcomes.bc.month_ms(outcomes.START)):
        for month, start, end in outcomes.rs.units(lo, hi):
            if month in required:
                periods.setdefault(month, []).append((start, end))
    paths = {month: [] for month in required}
    for variant in VARIANTS:
        folder = coin_dir / outcomes.slug(variant)
        for path in outcomes.unit_files(train, folder, index, shown):
            month = path.name[:7]
            if month not in paths:
                continue
            relative = path.relative_to(train).as_posix()
            parts = path.name.removesuffix(".csv.gz").split("_")
            partial = len(parts) >= 3 and outcomes.partial(path)
            if partial and relative not in shown:
                continue
            start = int(parts[1]) if len(parts) == 3 and parts[1].isascii() and parts[1].isdigit() else None
            try:
                stamp = _local_stamp(path, store_root)
            except (OSError, ValueError):
                stamp = None
            whole = not partial and start is not None and _b379_sha(parts[2], 20)
            paths[month].append((variant, start, relative, stamp, whole))
    for month, (lo, hi) in required.items():
        filename = archive_dir / f"{coin}-1m-{month}.zip"
        try:
            stamp = _local_stamp(filename, candle_root)
        except (OSError, ValueError):
            stamp = None
        inventory[coin, lo, hi].update(archive=(filename.relative_to(candles).as_posix(), stamp),
                                      periods=periods.get(month, []), units=paths[month])
    return inventory


def _outcome_scopes(plans, data):
    scopes = {}
    for cid, (window, candidate) in plans.items():
        _, coins = _coverage_scope(data, window, candidate)
        if coins:
            scopes[cid] = coins
    return scopes


def _coverage_inventory(train, requests, append):
    """Only locally enumerable paths the outcome reader could admit, never paths from a receipt."""
    if not requests:
        return {}
    candles = train.parent.parent / "data" / "klines"
    store = train / outcomes.HOME
    listed = outcomes.bc.listed(candles)
    names = append.get("units")
    shown = {name for name in names if isinstance(name, str)} if (
        append.get("selector_ready") and isinstance(names, list) and outcomes._append_verified(train, append)) else set()
    index, inventory = outcomes.unit_index(train), {}
    for coin, months in sorted(requests.items()):
        try:
            inventory.update(_coin_outcome_inventory(train, candles, store, listed, shown, index, coin, months))
        except (OSError, ValueError, OverflowError):
            continue   # A failed coin cannot invalidate a different candidate's scope.
    return inventory


def _unit_covers_period(path, begin, end):
    try:
        # The producer permits a correctly published empty gzip for a unit with
        # no signals. That does not substitute for its candle archive.
        return all(begin <= row[2] < end for row in outcomes._unit_rows(path))
    except (OSError, EOFError, ValueError, zlib.error):
        return False


def _complete_coin_month(train, data, cohort, coin, lo, hi, entry):
    on, off = entry["listed"]
    coin_rows = cohort & (data["coin"] == data["coin_names"].index(coin))
    times = data["ts"][coin_rows]
    if np.any((times < on) | (times >= off)):
        return False
    if not (lo < off and hi > on):
        return True
    archive, stamp = entry["archive"]
    periods = entry["periods"]
    if stamp is None or not covered(periods, lo, hi):
        return False
    units = entry["units"]
    expected = {(variant, start) for variant in VARIANTS for start, _ in periods}
    if (len(units) != len(expected) or {(v, start) for v, start, *_ in units} != expected
            or any(not whole or pin is None or pin[1] < 20 for _, _, _, pin, whole in units)):
        return False

    verified = data["coverage_validated"]
    archive_path = train.parent.parent / "data" / "klines" / archive
    try:
        if (archive_path, stamp) not in verified:
            with ZipFile(archive_path) as bundle:
                members = bundle.infolist()
                if not members or members[0].is_dir() or not members[0].file_size:
                    return False
            verified.add((archive_path, stamp))
    except (OSError, BadZipFile):
        return False

    # A complete joined decision proves its unique whole unit was decoded.
    # Check otherwise unused units (and split months) directly, once per stamp.
    for _, start, relative, pin, _ in units:
        stop = dict(periods)[start]
        if len(periods) == 1 and np.any((times >= start) & (times < stop)):
            continue
        path = train / relative
        if (path, pin) not in verified:
            if not _unit_covers_period(path, start, stop):
                return False
            verified.add((path, pin))
    return True


def _full_month_starts(full):
    try:
        spans, _ = _b379_published_months(full, 10**15)
        return {lo for lo, _ in spans} if _full_outcome_publication(full, spans) else set()
    except (TypeError, ValueError, OverflowError):
        return set()


def _scope_inventory_key(train, scopes, coverage=None):
    requests = _coverage_requests(_pending_plans(train), scopes)
    if not requests:
        return None
    if coverage is None:
        publication = _outcome_publication(train)
        inventory = _coverage_inventory(train, requests, publication[1][1]) if publication else {}
    else:
        publication, inventory = coverage
    whole = _full_month_starts(publication[0][1]) if publication else set()
    # Ignore incidental receipt timestamps and unselected files. Retry only on
    # differences in the actual reader inputs for a still-pending cohort.
    keys = sorted((coin, lo, hi) for coin, months in requests.items() for lo, hi in months)
    return manifest.digest([(key, key[1] in whole, inventory.get(key)) for key in keys])


def _prospective_retry_pin(train, wait):
    if not isinstance(wait, dict) or not isinstance(wait.get("scopes"), dict):
        return None
    current = _scope_inventory_key(train, wait["scopes"])
    if current is None:
        return None
    return wait.get("retry_pin") if current == wait.get("observed") else current


def _save_prospective_wait(train, report, scopes, retry_pin, coverage=None):
    if scopes and (observed := _scope_inventory_key(train, scopes, coverage)) is not None:
        report["prospective_wait"] = {"scopes": scopes, "observed": observed, "retry_pin": retry_pin}
    else:
        report.pop("prospective_wait", None)


def load(root, table, spans):
    """Join decision features to exit labels, keeping features once per signal. B170b: with the running month's own
    decision table beside the round's when its span is in."""
    train = root / "logs" / "training"
    publication = _outcome_publication(train)
    source = ta.read(table, READ, target=None)
    x, _, ts, strat = ta.arrays(source)
    names = list(source["coin_names"])
    coin = np.frombuffer(source["coin"], dtype=np.uint16)
    current = current_table(root, spans)
    if current is not None:
        more = ta.read(current, READ, target=None)
        x2, _, ts2, strat2 = ta.arrays(more)
        code = {name: i for i, name in enumerate(names)}
        for name in more["coin_names"]:
            code.setdefault(name, len(code))
        names = sorted(code, key=code.get)
        remap = np.asarray([code[name] for name in more["coin_names"]] or [0], dtype=np.uint16)
        coin2 = remap[np.frombuffer(more["coin"], dtype=np.uint16)]
        x, ts, strat, coin = (np.concatenate(pair) for pair in ((x, x2), (ts, ts2), (strat, strat2), (coin, coin2)))
    window = np.zeros(len(ts), dtype=bool)
    for lo, hi in spans:
        window |= (ts >= lo) & (ts < hi)
    x, ts, strat, coin = x[window], ts[window], strat[window], coin[window]
    # B275 names are code len(STRATEGIES) ("other"). They are not agent inputs; drop them before the key check.
    known = strat < len(ta.STRATEGIES)
    x, ts, strat, coin = x[known], ts[known], strat[known], coin[known]
    ranked = outcomes.load_scope(root)
    if ranked is not None:
        excluded = sorted({names[c] for c in np.unique(coin)} - set(ranked["ranked"]))
        if excluded:
            raise ValueError("the primary decision table requires excluded exit outcomes for " + ", ".join(excluded))
    group = np.asarray([0 if n.startswith("BTC") else 1 if n.startswith("ETH") else 2 for n in names], dtype=np.int8)[coin]
    scope_data = {"X": x, "ts": ts, "strat": strat, "coin": coin, "group": group, "coin_names": names}
    plans = _pending_plans(train)
    scopes = _outcome_scopes(plans, scope_data)
    requests = _coverage_requests(plans, scopes)
    inventory = _coverage_inventory(train, requests, publication[1][1]) if publication else {}
    observed_coverage = (publication, inventory)
    lookup = {(names[c], ta.STRATEGIES[s], t): i for i, (c, s, t) in enumerate(zip(coin.tolist(), strat.tolist(), ts.tolist()))}
    if len(lookup) != len(ts):
        raise IncompleteOutcomeJoin("the replay has unknown strategies or duplicate decision keys", scopes, observed_coverage)
    code = {name: i for i, name in enumerate(VARIANTS)}
    net = np.full((len(ts), len(code)), np.nan, dtype=np.float32)
    end = np.zeros(net.shape, dtype=np.int64)
    mfe = np.full_like(net, np.nan)
    funded = np.full_like(net, np.nan)
    seen = np.zeros(net.shape, dtype=bool)
    for record in outcomes.rows(root, VARIANTS, spans=spans, include_label_end=True):
        name, variant, strategy, ms, fixed_net, sim, reason, favorable, _, hold, label_end = record
        i = lookup.get((name, strategy, ms))
        if i is None:
            continue
        j = code[variant]
        if seen[i, j]:
            raise IncompleteOutcomeJoin("the outcome store contains a duplicate decision and exit", scopes, observed_coverage)
        seen[i, j] = True
        if (reason not in outcomes.UNFINISHED and math.isfinite(sim) and math.isfinite(hold)
                and 0 <= hold <= ta.GAP / 60_000 and type(label_end) is int and holdout.label_allowed(ms, label_end)):
            net[i, j] = sim
            end[i, j] = label_end
            mfe[i, j] = favorable
            funded[i, j] = fixed_net + outcomes.COST
    # A decision is usable only with the full set of outcomes. Purge on the latest exit of the whole decision.
    complete = np.isfinite(net).all(axis=1)
    last_end = end.max(axis=1)
    complete &= labels_in_spans(ts, last_end, spans)
    safe_asof = spans[-1][1] - ta.GAP
    if np.any(~seen.all(axis=1) & (ts < safe_asof)):
        raise IncompleteOutcomeJoin("the outcome store is missing variants for mature decisions", scopes, observed_coverage)
    after = _outcome_publication(train)
    if publication and after and after[0] == publication[0]:
        joined = _coverage_inventory(train, requests, after[1][1])
        inventory = {key: entry for key, entry in inventory.items() if joined.get(key) == entry}
    else:
        publication, inventory = None, {}

    complete = simultaneous(coin, ts, complete, np.logical_and)
    cal = outcomes.fs.load(root / "logs" / "training")
    fees = np.asarray([2 * outcomes.fs.taker_fee_bps(cal, name) for name in names])
    return {"X": x, "ts": ts, "strat": strat, "coin": coin, "group": group, "net": net, "end": end,
            "last_end": simultaneous(coin, ts, last_end, np.maximum), "complete": complete,
            "safe_asof": safe_asof, "spans": spans, "mfe": mfe, "funded": funded, "fees": fees[coin], "coin_names": names,
            "outcome_publication": publication, "outcome_inventory": inventory, "coverage_validated": set(),
            "observed_coverage": observed_coverage, "prospective_wait_scopes": {}}


def labels_in_spans(ts, end, spans):
    """Keep exits that closed strictly inside the decision's continuous span of published months."""
    keep = np.zeros(len(ts), dtype=bool)
    next_start = cutoff = None
    for lo, hi in reversed(spans):
        if hi != next_start:
            cutoff = hi
        keep |= (ts >= lo) & (ts < hi) & holdout.label_before(ts, end, cutoff)
        next_start = lo
    return keep & holdout.label_allowed(ts, end)


def groups(coin, ts):
    order = np.lexsort((ts, coin))
    starts = np.r_[0, 1 + np.flatnonzero((np.diff(ts[order]) != 0) | (np.diff(coin[order]) != 0))]
    return order, starts


def simultaneous(coin, ts, values, reduction):
    if not len(ts):
        return values
    order, starts = groups(coin, ts)
    output = np.empty_like(values)
    output[order] = np.repeat(reduction.reduceat(values[order], starts), np.diff(np.r_[starts, len(order)]))
    return output


def earlier(spans, cut):
    """Walk back one partition's worth of available days, across gaps such as the held-out block."""
    days = FOLD
    for lo, hi in reversed(spans):
        length = max(0, min(hi, cut) - lo)
        if length >= days:
            return min(hi, cut) - days
        days -= length
    return cut - FOLD if not spans else min(spans[0][0], cut) - days


def splits(data, cut):
    """Expanding chronological fit, early stopping, and out-of-fold calibration, purged by group.

    An entire (coin, decision time) stays in the same partition. The time boundaries also embargo
    every coin against every other coin, including strategies with different exit horizons.
    """
    t, end = data["ts"], data["last_end"]
    cal = earlier(data["spans"], cut)
    val = earlier(data["spans"], cal)
    good = data["complete"]
    return (good & (t < val) & (end < val - EMBARGO),
            good & (t >= val) & (t < cal) & (end < cal - EMBARGO),
            good & (t >= cal) & (t < cut) & (end < cut - EMBARGO))


def definition(c):
    """B131 definitions copied at freeze. Exact cuts and a version are part of their identity."""
    try:
        c = {**c, "exit": "own" if c["exit"] == "base" else c["exit"]}   # evolve names its own exit "base"
        if (c["strategy"] not in ta.STRATEGIES or c["situation"] not in ("all markets", *evolve.SITUATIONS)
                or c["coins"] not in ("all coins", *situations.GROUPS) or c["exit"] not in ("cow", "own")):
            return None
        filters = sorted((name, side, float(cut)) for name, side, cut in c["filters"])
        if any(name not in (*CAUSAL, "btc_wild") or side not in ("top", "bottom") or not math.isfinite(cut)
               for name, side, cut in filters):
            return None
        return {"version": 1, **{k: c[k] for k in ("strategy", "situation", "coins", "exit")}, "filters": filters}
    except (TypeError, KeyError, ValueError):
        return None


def matches(data, candidate):
    at = {name: i for i, name in enumerate(READ)}
    x = data["X"]
    keep = data["strat"] == ta.STRATEGIES.index(candidate["strategy"])
    if candidate["coins"] != "all coins":
        keep &= data["group"] == situations.GROUPS.index(candidate["coins"])
    if candidate["situation"] != "all markets":
        keep &= context_codes(data) == evolve.SITUATIONS.index(candidate["situation"])
    for name, side, cut in candidate["filters"]:
        values = x[:, at[name]]
        keep &= np.isfinite(values) & ((values < cut) if side == "top" else (values > cut))
    return keep


def choices(data, keep, discovered):
    """All base candidates, followed by eligible B131 definitions with their original entry/exit labels."""
    rows = np.flatnonzero(keep)
    parts = [(np.repeat(rows, len(VARIANTS)), np.tile(np.arange(len(VARIANTS)), len(rows)),
              np.repeat(data["strat"][rows], len(VARIANTS)))]
    for i, candidate in enumerate(discovered, len(ta.STRATEGIES)):
        ix = np.flatnonzero(keep & matches(data, candidate))
        variant = VARIANTS.index(candidate["exit_rule"])
        parts.append((ix, np.full(len(ix), variant), np.full(len(ix), i)))
    return tuple(np.concatenate(part) for part in zip(*parts))


def features(data, rows, exits, strategy):
    x = np.empty((len(rows), len(FEATURES)), dtype=np.float32)
    x[:, :len(CAUSAL)] = data["X"][rows, :len(CAUSAL)]
    x[:, CAUSAL.index("strategy")] = strategy
    x[:, -2] = exits
    x[:, -1] = data["group"][rows]
    return x


def predict_rows(predict, data, rows, exits, strategy):
    result = np.empty(len(rows))
    for start in range(0, len(rows), 65_536):
        block = slice(start, start + 65_536)
        result[block] = predict(features(data, rows[block], exits[block], strategy[block]))
    return result


def calibrate(data, predict, rows, exits, strategy):
    """Return the pair (margin,
    evidence) chosen on the calibration block, which the fit never saw (splits()), by adaptive_margin(); None when the
    block is too small."""
    pred = predict_rows(predict, data, rows, exits, strategy)
    return adaptive_margin(data["coin"][rows], data["ts"][rows], pred, data["net"][rows, exits])


NO_TRADE_MARGIN = 100_000.0   # 1,000% a trade: no prediction passes it, the selector takes no trade
MARGIN_STEPS = 10   # the margins tried: 0, the deciles of the traded choice's prediction, and the old 90% rule


def adaptive_margin(coin, ts, pred, net):
    """per (coin, time) the selector trades its best-predicted choice when the prediction beats the margin. Of the
    margins tried, the one whose trades made the most net after costs (the simulated column) on this block, with at least
    LEAST trades. When none has a positive net result, return the no-trade margin.
    The cautious reference is the 90th percentile of the worst overprediction for each decision.
    Evidence records the reference margin, the selected margin and the reason."""
    cautious = calibration_margin(coin, ts, pred - net)
    if cautious is None:   # no calibration block: not enough evidence, so no trade
        return NO_TRADE_MARGIN, {"margin_rule": "B310 best net after costs on the calibration block",
                                 "margin_why": "not enough evidence: no calibration block of LEAST decisions: no trade",
                                 "calibration_decisions": int(len(set(zip(np.asarray(coin).tolist(),
                                                                          np.asarray(ts).tolist()))))}
    order, starts = groups(coin, ts)
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))
    best = order[np.lexsort((-pred[order], gid))][starts]   # each decision's best-predicted choice
    top, got = pred[best], net[best]
    tried = {0.0, float(cautious)}
    if (top > 0).any():
        tried |= {float(q) for q in np.quantile(top[top > 0], np.linspace(0, 0.9, MARGIN_STEPS))}
    results = []
    for m in sorted(tried):
        take = top > m
        if take.sum() >= LEAST:
            results.append((float(got[take].sum()), -m, int(take.sum()), float(got[take].mean())))
    evidence_ = {"margin_rule": "B310 best net after costs on the calibration block", "margin_old_rule_bps": float(cautious),
                 "margin_tried": len(tried), "calibration_decisions": int(len(starts))}
    if not results or max(results)[0] <= 0:
        evidence_.update(margin_why="no margin gave a positive net after costs on the calibration block: no trade",
                         margin_best_net_bps=round(max(results)[0], 2) if results else None)
        return NO_TRADE_MARGIN, evidence_
    total, neg_m, n, mean = max(results)
    evidence_.update(margin_why=f"{n} trades, {mean:+.1f} bps a trade, {total:+.0f} bps in all on the calibration block",
                     margin_best_net_bps=round(total, 2))
    return -neg_m, evidence_


def calibration_margin(coin, ts, residual):
    """One adverse residual per simultaneous coin decision, covering the whole choice set."""
    if not len(residual) or not np.isfinite(residual).all():
        return None
    order, starts = groups(coin, ts)
    worst = np.maximum.reduceat(residual[order], starts)
    k = math.ceil((len(worst) + 1) * .9)
    return max(0.0, float(np.partition(worst, k - 1)[k - 1])) if len(worst) >= LEAST and k <= len(worst) else None


def sample_signals(data, mask):
    """Bound the fit matrix while retaining all exit variants of each sampled signal."""
    rows = np.flatnonzero(mask)
    if len(rows) <= FIT_SIGNAL_LIMIT:
        return mask
    order = np.lexsort((data["coin"][rows], data["ts"][rows], data["strat"][rows]))
    sample = rows[order[np.linspace(0, len(rows) - 1, FIT_SIGNAL_LIMIT, dtype=int)]]
    keep = np.zeros_like(mask)
    keep[sample] = True
    return keep


def fit_rows(data, cut, discovered):
    """The exact rows a window's LightGBM fit learns from: (x, y, t, fit, val, calibration mask), or None when a split
    is too small. B193: the same rows a worker fits (tools/worker_farm/selector_work.py)."""
    fit_mask, val_mask, cal_mask = splits(data, cut)
    if min(fit_mask.sum(), val_mask.sum(), cal_mask.sum()) < LEAST:
        return None
    fit_mask, val_mask = sample_signals(data, fit_mask), sample_signals(data, val_mask)
    rows, exits, strategy = choices(data, fit_mask | val_mask, discovered)
    x, y = features(data, rows, exits, strategy), data["net"][rows, exits]
    return x, y, data["ts"][rows], fit_mask[rows], val_mask[rows], cal_mask


def fit(data, cut, cache, window, discovered, params):
    got = fit_rows(data, cut, discovered)
    if got is None:
        return None
    x, y, t, f, v, cal_mask = got
    inputs = cache.inputs(x, y, t, f, v, params)
    predict = cache.predictor("lightgbm", window, inputs, x, y, t, f, v, params)
    got = calibrate(data, predict, *choices(data, cal_mask, discovered))
    if got is None:
        return None
    margin, chosen = got
    model = cache.months.get(window, {}).get("lightgbm")
    return predict, model, margin, {"fit_rows": int(f.sum()), "validation_rows": int(v.sum()),
                                     "calibration_signals": int(cal_mask.sum()), **chosen}


def select(data, rows, exits, scores, margin, limit):
    """one position per coin and the existing shared position cap; zero is the outside option."""
    good = np.isfinite(scores) & (scores - margin > 0)
    rows, exits, scores = rows[good], exits[good], scores[good]
    accepted = executable.view(np.zeros(len(rows), dtype=np.int8), data["coin"][rows], data["ts"][rows],
                               data["end"][rows, exits], scores, limit)
    return rows[accepted], exits[accepted]


def fixed(data, keep, variant, limit):
    rows = np.flatnonzero(keep)
    exits = np.full(len(rows), VARIANTS.index(variant))
    score = data["X"][rows, CAUSAL.index("raw_score")]
    accepted = executable.view(np.zeros(len(rows), dtype=np.int8), data["coin"][rows], data["ts"][rows],
                               data["end"][rows, exits], score, limit)
    return rows[accepted], exits[accepted]


def result(data, picked, net=None):
    rows, exits = picked
    t, x = data["ts"][rows], data["net"][rows, exits] if net is None else net
    stats = executable.judged(t, x, "sim")
    wins, losses = x[x > 0], x[x < 0]
    closes = np.argsort(data["end"][rows, exits], kind="stable")
    curve = np.r_[0.0, np.cumsum(x[closes], dtype=np.float64)]
    stats.update(total_bps=round(float(curve[-1]), 4), mean_win_bps=float(wins.mean()) if len(wins) else None,
                 mean_loss_bps=float(losses.mean()) if len(losses) else None,
                 profit_factor=float(wins.sum(dtype=float) / -losses.sum(dtype=float)) if len(losses) else None,
                 realized_drawdown_bps=round(float((np.maximum.accumulate(curve) - curve).max()), 4))
    return stats, evidence.months_of(t, x)


def interval(values, block, draws):
    ok = np.isfinite(values)
    if not ok.any():
        return {"n": 0, "mean": None, "low": None, "high": None}
    sums = np.bincount(block[ok], values[ok], minlength=draws.shape[1])
    counts = np.bincount(block[ok], minlength=draws.shape[1])
    denom = counts[draws].sum(axis=1)
    usable = denom > 0
    bounds = np.percentile(sums[draws].sum(axis=1)[usable] / denom[usable], [2.5, 97.5]) if usable.any() else (None, None)
    return {"n": int(ok.sum()), "mean": float(values[ok].mean()), "low": bounds[0], "high": bounds[1]}


def diagnostics(data, picked):
    """Seven-day block intervals for attribution metrics. None means no denominator or no observation."""
    rows, exits = picked
    got, _ = result(data, picked)
    if not len(rows):
        return got
    x, ends = data["net"][rows, exits], data["end"][rows, exits]
    blocks, block = np.unique(data["ts"][rows] // executable.WEEK_MS, return_inverse=True)
    draws = np.random.default_rng(bootstrap.SEED).integers(0, len(blocks), size=(bootstrap.N, len(blocks)))
    fees = data["fees"][rows]
    favorable = data["mfe"][rows, exits]
    giveback = np.maximum(0, favorable - data["funded"][rows, exits])
    reversal = (favorable > 0) & (x < 0)
    later = data["end"][rows] > ends[:, None]
    best_later = np.max(np.where(later, data["net"][rows], -np.inf), axis=1)
    early = best_later > x
    distributions = {
        "wins_bps": np.where(x > 0, x, np.nan), "losses_bps": np.where(x < 0, x, np.nan),
        "fees_bps": fees, "mfe_given_back_bps": giveback,
        "reversal_loss_rate": np.where(np.isfinite(favorable), reversal, np.nan),
        "early_exit_rate": early.astype(float),
        "missed_later_net_bps": np.where(early, best_later - x, np.nan),
    }
    got["ranges"] = {name: interval(value, block, draws) for name, value in distributions.items()}
    gains = np.bincount(block, np.maximum(x, 0), minlength=len(blocks))[draws].sum(axis=1)
    losses = np.bincount(block, np.maximum(-x, 0), minlength=len(blocks))[draws].sum(axis=1)
    ratio = gains[losses > 0] / losses[losses > 0]
    got["profit_factor_range"] = np.percentile(ratio, [2.5, 97.5]).tolist() if len(ratio) else None
    # Keep the observed trade-by-trade drawdown above. Resampling gives a range at weekly closes.
    weeks = ends // executable.WEEK_MS
    weekly = np.bincount(weeks - weeks.min(), x)
    pick = np.random.default_rng(bootstrap.SEED).integers(0, len(weekly), size=(bootstrap.N, len(weekly)))
    curves = weekly[pick].cumsum(axis=1)
    falls = (np.maximum(np.maximum.accumulate(curves, axis=1), 0) - curves).max(axis=1)
    got["weekly_drawdown_range_bps"] = np.percentile(falls, [2.5, 97.5]).tolist()
    turnover = np.bincount(data["ts"][rows] // executable.WEEK_MS - blocks[0]) * 2
    got["weekly_turnover_legs"] = {"weeks": len(turnover), "low": int(turnover.min()), "high": int(turnover.max())}
    got.update(fees_bps=float(fees.sum()), turnover_legs=2 * len(rows), reversal_losses=int(reversal.sum()),
               early_exits=int(early.sum()), turnover_note="entry and exit legs; fill notionals are unavailable",
               giveback_note="MFE minus return before fees and slippage, with funding included")
    return got


def context_codes(data):
    trend = data["X"][:, READ.index("btc_30d_pct")] * data["X"][:, READ.index("side")]
    wild = data["X"][:, READ.index("btc_wild")]
    code = np.where(trend > situations.UP, 0, np.where(trend < situations.DOWN, 1, 2)) * 2 + (wild >= situations.WILD_AT)
    return np.where(np.isfinite(trend) & np.isfinite(wild), code, -1)


def attribution(data, picked):
    rows, exits = picked
    contexts = context_codes(data)[rows]
    cells = {}
    for strat in np.unique(data["strat"][rows]):
        base = data["strat"][rows] == strat
        cells[ta.STRATEGIES[strat]] = {
            evolve.SITUATIONS[ctx] if ctx >= 0 else "unknown": diagnostics(data, (rows[here], exits[here]))
            for ctx in np.unique(contexts[base]) if (here := base & (contexts == ctx)).any()
        }
    return cells


def observation(data, picked, what, candidate, start, end, signature, code, frozen=None):
    chance, months = result(data, picked)
    line = evidence.line(what, candidate, chance, code_hash=code, freeze_time=frozen, data_window=[start, end],
                         post_freeze=frozen is not None, cost_column="sim", months=months, manifest_id=signature,
                         compared_to="no trade")
    return chance, line


def mature(data, start, end):
    # End the decision window before the observation watermark so every candidate had time to close.
    return data["complete"] & (data["ts"] >= start) & (data["ts"] < min(end, data["safe_asof"]))


def covered(spans, start, end):
    for lo, hi in spans:
        if lo <= start < hi:
            start = hi
    return start >= end


def _implicit_window(frozen):
    start = frozen + evidence.EMBARGO_MS
    return start, start + PROSPECTIVE


def _window_months(start, end):
    first, last = (holdout._index(time.strftime("%Y-%m", time.gmtime(ms / 1000))) for ms in (start, end - 1))
    return [(holdout._ms(holdout._month(i)), holdout._ms(holdout._month(i + 1))) for i in range(first, last + 1)]


def _window_loss(window, floor=None):
    start, end = window
    months = _window_months(start, end + ta.GAP)
    if len(months) > outcomes.MONTHS:
        return "decision window and outcome tail exceed the full publisher retention capacity"
    if floor is not None and start < floor:
        return "the published full outcome retention boundary has passed the decision window start"
    return None


def _planned_window(frozen):
    start = _implicit_window(frozen)[0]
    if _window_loss((start, start + PROSPECTIVE)):
        start = _window_months(start, start + PROSPECTIVE + ta.GAP)[0][1]
    if _window_loss((start, start + PROSPECTIVE)):
        raise ValueError("the outcome publisher has no viable selector decision and tail window")
    return start, start + PROSPECTIVE


def _look_window(definition, frozen):
    if type(frozen) is not int or frozen <= 0:
        return None
    if "prospective" not in definition:
        return _implicit_window(frozen)
    plan = definition["prospective"]
    if (not isinstance(plan, dict) or set(plan) != {"prior", "declared_ms", "window_ms"}
            or plan["declared_ms"] != frozen or (plan["prior"] is not None and not _b379_sha(plan["prior"]))
            or not isinstance(plan["window_ms"], list) or [type(ms) for ms in plan["window_ms"]] != [int, int]
            or plan["window_ms"][1] - plan["window_ms"][0] != PROSPECTIVE
            or plan["window_ms"][0] < _planned_window(frozen)[0]):   # retain the original window in a legacy plan
        return None
    return tuple(plan["window_ms"])


def _planned_definition(definition, frozen, prior=None):
    scope = {k: v for k, v in definition.items() if k != "prospective"}
    return {**scope, "prospective": {"prior": prior, "declared_ms": frozen, "window_ms": list(_planned_window(frozen))}}


def _first_definition(definition, existing, now):
    if manifest.digest(definition) in existing:
        return definition
    # A plan chosen before the first freeze is also single-use. A later
    # iteration must resolve that same first declaration, even across months.
    planned = _first_planned_definition(definition, existing)
    return planned or (_planned_definition(definition, now) if _window_loss(_implicit_window(now)) else definition)


def _first_planned_definition(definition, existing):
    original = manifest.digest(definition)
    for cid, item in existing.items():
        descriptor = item.get("definition", item)
        plan = descriptor.get("prospective")
        if isinstance(plan, dict) and plan.get("prior") is None:
            scope = {k: descriptor[k] for k in definition if k in descriptor}
            planned = {**definition, "prospective": plan}
            if (manifest.digest(scope) == original and manifest.digest(planned) == cid
                    and _look_window(descriptor, item.get("freeze"))):
                return planned
    return None


def _observed_floor(train, now):
    try:
        return _b379_published_months(read(train / outcomes.STATUS), now)[1]
    except (TypeError, ValueError):
        return None


def _retire_unavailable(item, window, now, floor, *, may_replace=True):
    retirement = item.get("window_set_aside")
    if retirement is None and (reason := _window_loss(window, floor)):
        retirement = {"window_ms": list(window), "reason": reason, "at_ms": now,
                      "floor_ms": floor, "replacement": may_replace, "verdict": None}
        item["window_set_aside"] = retirement
    return retirement


def _valid_replacement(definition, original, original_definition, now):
    plan = definition.get("prospective") or {}
    retired = original.get("window_set_aside") or {}
    old_window = _look_window(original_definition, original.get("freeze"))
    if not isinstance(retired, dict) or (retired.get("floor_ms") is not None and type(retired["floor_ms"]) is not int):
        return False
    return (old_window is not None and not original.get("look")
            and not (original_definition.get("prospective") or {}).get("prior")
            and retired.get("replacement") is True and retired.get("verdict") is None
            and retired.get("window_ms") == list(old_window)
            and isinstance(retired.get("reason"), str)
            and retired["reason"] == _window_loss(old_window, retired.get("floor_ms"))
            and type(retired.get("at_ms")) is int and original["freeze"] <= retired["at_ms"] <= now
            and retired["at_ms"] == plan.get("declared_ms")
            and manifest.digest(_planned_definition(original_definition, retired["at_ms"], plan.get("prior")))
            == manifest.digest(definition))


def frozen_window(spans, data, frozen, now):
    start, end = _implicit_window(frozen)
    if min(data["safe_asof"], now - ta.GAP) >= end and covered(spans, start, end + ta.GAP):
        return start, end
    return None


def _published_frozen_window(train, data, window, now, candidate=None):
    """Protect the one planned look from gaps, unfinished labels and current-month append data."""
    if window is None:
        return None
    start, end = window
    tail = end + ta.GAP
    if now < tail or data["safe_asof"] < end:
        return None
    publication = data.get("outcome_publication")
    if publication is None:
        return None
    _, full = publication[0]
    try:
        spans, _ = _b379_published_months(full, now)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not _full_outcome_publication(full, spans) or not covered(spans, start, tail)
            or not covered(data["spans"], start, tail)):
        return None
    cohort, coins = _coverage_scope(data, window, candidate)
    if not cohort.any() or not data["complete"][cohort].all():
        return None
    inventory = data["outcome_inventory"]
    for coin in coins:
        for lo, hi in _window_months(start, tail):
            entry = inventory.get((coin, lo, hi))
            if entry is None or not _complete_coin_month(train, data, cohort, coin, lo, hi, entry):
                return None
    return window


def _stage_coverage_wait(data, cid, window, now, candidate=None):
    if window and now >= window[1] + ta.GAP:
        _, coins = _coverage_scope(data, window, candidate)
        if coins:
            data["prospective_wait_scopes"][cid] = coins


def _append_planned_looks(train, data, looks, planned, now):
    if not planned:
        evidence.append(train, looks, now)
        return
    requests = {}
    for _, _, _, _, window, coins in planned:
        for coin in coins:
            requests.setdefault(coin, set()).update(_window_months(window[0], window[1] + ta.GAP))
    publication = _outcome_publication(train)
    same_full = publication is not None and publication[0] == data["outcome_publication"][0]
    current = _coverage_inventory(train, requests, publication[1][1]) if same_full else {}
    confirmed = _outcome_publication(train) if same_full else None
    if confirmed is None or confirmed[0] != publication[0]:
        current = {}
    elif confirmed[1] != publication[1]:
        refreshed = _coverage_inventory(train, requests, confirmed[1][1])
        current = {key: entry for key, entry in current.items() if refreshed.get(key) == entry}
        if _outcome_publication(train) != confirmed:
            current = {}
    joined = data["outcome_inventory"]
    approved = []
    for cid, item, update, lines, window, coins in planned:
        keys = [(coin, lo, hi) for coin in coins for lo, hi in _window_months(window[0], window[1] + ta.GAP)]
        if all(key in current and current[key] == joined.get(key) for key in keys):
            looks.extend(lines)
            approved.append((item, update))
        else:
            data["prospective_wait_scopes"][cid] = coins
    evidence.append(train, looks, now)
    for item, update in approved:
        item.update(update)


def verdicts(train, rows=None):
    if rows is None:
        rows = evidence.newest(evidence.read(train))
    qs = evidence.bh(rows)
    return {line["id"]: evidence.label(line, qs.get(line["id"]))[0] for line in rows}


def _legacy_look(ledger, what, cid, code, frozen, compared_to, now, window=None):
    start, end = _implicit_window(frozen) if window is None else window
    expected = evidence.line(what, cid, None, code_hash=code, freeze_time=frozen, data_window=[start, end],
                             post_freeze=True, cost_column="sim", compared_to=compared_to)
    row = ledger.get(expected["id"])
    if row is not None:
        keys = ("what", "candidate_id", "code_hash", "freeze_time", "data_window",
                "post_freeze", "cost_column", "unit", "compared_to")
        if (row.get("exploratory") or any(row.get(k) != expected[k] for k in keys)
                or type(row.get("at_ms")) is not int or not end + ta.GAP <= row["at_ms"] <= now
                or not isinstance(row.get("manifest_id"), str) or not row["manifest_id"]):
            raise ValueError("the installed selector look has no matching evidence chronology")
    return row


def _registered_discoveries(registry, ledger, rule, now, schema, code):
    """Keep exact writer identities and their own native looks, including linked future declarations."""
    approved = set()
    for cid, item in registry.items():
        descriptor = item.get("definition") or {}
        frozen = item.get("freeze")
        candidate = definition(descriptor)
        window = _look_window(descriptor, frozen)
        if candidate is None or descriptor.get("schema") != schema or window is None or frozen > now:
            continue
        exit_rule = "cow_milker" if candidate["exit"] == "cow" else rule
        original = {**candidate, "exit_rule": exit_rule, "schema": schema}
        if "prospective" in descriptor:
            original["prospective"] = descriptor["prospective"]
        if manifest.digest(descriptor) != cid or manifest.digest(original) != cid:
            continue
        try:
            recorded = _legacy_look(ledger, DISCOVERY_LOOK, cid, code, frozen, "no trade", now, window)
        except ValueError:
            continue
        if item.get("look") and (not recorded or item["look"] != recorded["id"]
                                 or item.get("mean") != recorded["mean_bps"]):
            continue
        if recorded:
            # The ledger may have committed before the registry saved its pointer.
            item.update(look=recorded["id"], mean=recorded["mean_bps"])
        approved.add(cid)
    return {cid for cid in approved
            if not (prior := (registry[cid]["definition"].get("prospective") or {}).get("prior"))
            or (prior in approved and _valid_replacement(registry[cid]["definition"], registry[prior],
                                                         registry[prior]["definition"], now))}


def _legacy_discoveries(registry, ledger, rule, now):
    return _registered_discoveries(registry, ledger, rule, now, B379_INSTALLED_SCHEMA, B379_INSTALLED_CODE)


def discoveries(train, data, spans, rule, limit, now, digest, code, schema, candidates=None, *, legacy=False):
    from tools.scheduler import candidate_hash

    registry = read(train / DISCOVERIES)
    ledger = {row["id"]: row for row in evidence.newest(evidence.read(train))}
    old = _legacy_discoveries(registry, ledger, rule, now) if legacy else set()
    evo = read(train / "evolve.json")
    proven = list((evo.get("proven") or {}).values())   # what passed on unseen trades is frozen first
    population = [*proven, *(evo.get("population") or [])]
    selected = None if candidates is None else set(candidates[:DISCOVERY_LIMIT])
    if selected is not None:
        population = list({cid: item for item in population if (cid := candidate_hash(item)) in selected}.values())
    for item in population[:max(DISCOVERY_LIMIT, len(proven))]:
        candidate = definition(item)
        if candidate is not None:
            exit_rule = "cow_milker" if candidate["exit"] == "cow" else rule
            descriptor = {**candidate, "exit_rule": exit_rule, "schema": schema}
            old_definition = {**descriptor, "schema": B379_INSTALLED_SCHEMA}
            if legacy:
                old_cid = manifest.digest(old_definition)
                registered = registry.get(old_cid)
                if (registered and manifest.digest(registered.get("definition")) == old_cid
                        or _first_planned_definition(old_definition, registry) is not None):
                    # An invalid historical look must not trigger a retry under a newly minted schema ID.
                    continue
            descriptor = _first_definition(descriptor, registry, now)
            cid = manifest.digest(descriptor)
            registry.setdefault(cid, {"definition": descriptor, "freeze": now})
    current = _registered_discoveries(registry, ledger, rule, now, schema, code)
    eligible_ids = old | current
    floor = _observed_floor(train, now)
    for cid in sorted(eligible_ids):
        item = registry[cid]
        descriptor = item["definition"]
        if item.get("look") or (selected is not None and candidate_hash(descriptor) not in selected):
            continue
        previous = (descriptor.get("prospective") or {}).get("prior")
        retirement = _retire_unavailable(item, _look_window(descriptor, item["freeze"]), now, floor,
                                         may_replace=previous is None)
        if retirement and retirement.get("replacement") and previous is None:
            renewed = _planned_definition(descriptor, retirement["at_ms"], cid)
            if not _valid_replacement(renewed, item, descriptor, now):
                continue
            new_id = manifest.digest(renewed)
            registry.setdefault(new_id, {"definition": renewed, "freeze": retirement["at_ms"]})
    # Persist what was frozen before any testing.
    save(train / DISCOVERIES, registry)
    looks, planned = [], []
    for cid, item in registry.items():
        if selected is not None and candidate_hash(item["definition"]) not in selected:
            continue
        if cid not in eligible_ids or item.get("look") or item.get("window_set_aside"):
            continue
        candidate = item["definition"]
        prospective = candidate.get("prospective")
        if prospective:
            window = _look_window(candidate, item["freeze"])
            due = _published_frozen_window(train, data, window, now, candidate)
            if due is None:
                _stage_coverage_wait(data, cid, window, now, candidate)
                continue
        else:
            due = frozen_window(spans, data, item["freeze"], now)
        if due is None:
            continue
        start, end = due
        keep = mature(data, start, end) & matches(data, candidate)
        chance, line = observation(data, fixed(data, keep, candidate["exit_rule"], limit), DISCOVERY_LOOK,
                                    cid, start, end, digest, B379_INSTALLED_CODE if cid in old else code,
                                    item["freeze"])
        update = {"look": line["id"], "mean": chance["mean"]}
        if prospective:
            _, coins = _coverage_scope(data, due, candidate)
            planned.append((cid, item, update, [line], due, coins))
        else:
            item.update(update)
            looks.append(line)
    _append_planned_looks(train, data, looks, planned, now)
    save(train / DISCOVERIES, registry)
    labels = verdicts(train)
    eligible = [(cid, item) for cid, item in registry.items()
                if cid in eligible_ids and labels.get(item.get("look")) == "credible positive"]
    eligible.sort(key=lambda t: (-t[1]["mean"], t[0]))
    return [dict(item["definition"], definition_hash=cid) for cid, item in eligible[:DISCOVERY_LIMIT]]


def policy_predict(train, policy):
    path = train / "selector" / "walk_forward_models" / policy["model"]
    if manifest.sha256(path) != policy["model_hash"]:
        raise ValueError(f"{path.name}: frozen selector contents changed")
    return walk_forward._saved_predictor("lightgbm", path)


def experience_calibration(root, train, policy, now):
    """Compare like-for-like closed trades after freeze. Experience never feeds fit or promotion."""
    out = {"model_hash": policy["model_hash"] if policy else None, "live": {}, "paper": {}}
    if policy is None:
        return {**out, "why": "no frozen selector"}
    samples = {"live": [], "paper": []}
    for row in experience._lines(experience.store_dir(root) / "trades.jsonl"):
        source, strat, coin = row.get("source"), row.get("strategy"), row.get("coin")
        when, closed = row.get("decision_ms"), row.get("closed_ms")
        payload = row.get("inputs")
        rule = row.get("exit_rule")
        if source == "paper" and not rule:
            rule = {f"{strat} 15m fut 10x": "atr_15m", f"{strat} 5m fut 10x": "atr_5m",
                    "cow milker tight loss": "cow_milker_tight"}.get(row.get("account"))
        realized = row.get("net_bps")
        if (source not in samples or not coin or strat not in ta.STRATEGIES or rule not in VARIANTS
                or row.get("order") != "market" or not isinstance(when, int) or not isinstance(closed, int)
                or not policy["freeze"] < when < closed <= now
                or not isinstance(realized, (int, float)) or not math.isfinite(realized)
                or not isinstance(payload, dict) or not isinstance(payload.get("inputs"), dict)
                or not any(isinstance(v, (int, float)) and math.isfinite(v) for v in payload["inputs"].values())):
            continue
        x = [payload["inputs"].get(name) for name in CAUSAL]
        x = [v if isinstance(v, (int, float)) and math.isfinite(v) else np.nan for v in x]
        x[CAUSAL.index("strategy")] = ta.STRATEGIES.index(strat)
        group = 0 if coin.startswith("BTC") else 1 if coin.startswith("ETH") else 2
        samples[source].append((when, realized, [*x, VARIANTS.index(rule), group]))
    if not any(samples.values()):
        return {**out, "why": "no comparable post-freeze closed trades"}
    predict = policy_predict(train, policy)
    for source, rows in samples.items():
        if not rows:
            continue
        t, realized, x = zip(*rows)
        t, realized = np.asarray(t), np.asarray(realized)
        predicted = predict(np.asarray(x, dtype=np.float32))
        out[source] = {"predicted": executable.judged(t, predicted, "sim"),
                       "realized": executable.judged(t, realized, "sim"),
                       "realized_minus_prediction": executable.judged(t, realized - predicted, "sim"),
                       "net_usd_source": "B67; shown in bps"}
    return out


def champion_mask(data, path, *, installed_freeze=None):
    columns = {name: i for i, name in enumerate((*ta.INPUTS, *ta.OPTIONAL))}
    expanded = np.full((len(data["ts"]), len(ta.INPUTS) + len(ta.OPTIONAL)), np.nan, dtype=np.float32)
    for name, i in columns.items():
        if name in READ:
            expanded[:, i] = data["X"][:, READ.index(name)]
    if installed_freeze is None:
        return champion_test.picks(str(path), expanded, data["strat"])

    snapshot = _b379_champion_source(path.parent.parent, path.name, installed_freeze)
    if snapshot is None:
        raise ValueError("the installed selector's champion snapshot changed")
    text, feats = snapshot
    import lightgbm as lgb

    # Windows snapshots can contain CRLF. LightGBM's tree offsets refer to the
    # canonical text used in the snapshot digest, never the translated bytes.
    return lgb.Booster(model_str=text).predict(ta.model_matrix(expanded, columns, feats)) > 0


def snapshot_champion(train, champion):
    """Freeze the reference policy as it stood before the prospective window."""
    meta = read(champion.with_suffix(".json"))
    if not champion.is_file() or not meta.get("features") or not meta.get("split_ms"):
        return None
    content = champion.read_text(encoding="utf-8")
    cid = manifest.digest([content, meta["features"]])
    path = train / "selector" / f"champion-{cid}.txt"
    if not path.is_file():
        atomic_write(path, content)
    save(path.with_suffix(".json"), {"features": meta["features"], "split_ms": meta["split_ms"]})
    return path.name


def paired_delta(data, keep, mine, theirs):
    # Paired net bps per opportunity, with zero contribution for every omitted trade.
    delta = np.zeros(len(keep))
    for (rows, exits), sign in ((mine, 1), (theirs, -1)):
        np.add.at(delta, rows, sign * data["net"][rows, exits])
    return data["ts"][keep], delta[keep]


def opportunity_states(data, rows, bounds, picked):
    """Classify each opportunity once, even when several exits were scored."""
    ready = data["complete"] & (data["ts"] < data["safe_asof"])
    states = np.where(ready, UNEXPLAINED, MISSING).astype(np.int8)
    states[rows] = MISSING
    finite = np.isfinite(bounds)
    np.maximum.at(states, rows[finite], np.where(bounds[finite] > 0, TRADING_LIMIT, BELOW_MARGIN))
    states[picked[0]] = ENTERED
    return states


def opportunity_text(counts):
    skipped = ", ".join(f"{n:,} {reason}" for reason, n in counts["skipped_by_reason"].items())
    return (f"{counts['seen']:,} seen, {counts['scored']:,} scored, {counts['entered']:,} entered, "
            f"{counts['skipped']:,} skipped ({skipped})")


def opportunity_accounting(data, spans, states, *, since=None, until=None):
    from engine.decisions.round_decision import diagnose_historical_skips

    windows = []
    total = np.zeros(ENTERED + 1, dtype=int)

    def counts(tally):
        return {"seen": int(tally.sum()), "scored": int(tally[BELOW_MARGIN:].sum()),
                "entered": int(tally[ENTERED]), "skipped": int(tally[:ENTERED].sum()),
                "skipped_by_reason": {reason: int(tally[i]) for i, reason in enumerate(SKIP_REASONS)}}

    for lo, hi in spans:
        start = lo if since is None else max(lo, since)
        hi = hi if until is None else min(hi, until)
        if start >= hi:
            continue
        tally = np.bincount(states[(data["ts"] >= start) & (data["ts"] < hi)], minlength=len(total))
        total += tally
        windows.append({"window_ms": [int(start), int(hi)], **counts(tally)})
    summary = counts(total)
    accounting = {"total": summary, "windows": windows, "said": opportunity_text(summary)}
    return {**accounting, "historical_diagnosis": diagnose_historical_skips(accounting)}


def choice_table(data, keep, mine, theirs):
    """who takes each shared opportunity (both, only the selector, only the champion, neither) per market regime
    and month, and per side how often its most-taken strategy within a regime changes from one month to the next."""
    rows = np.flatnonzero(keep)
    took = []
    for picked in (mine, theirs):
        hit = np.zeros(len(keep), dtype=bool)
        hit[picked[0]] = True
        took.append(hit[rows])
    kinds = ("both", "only selector", "only champion", "neither")
    kind = np.where(took[0] & took[1], 0, np.where(took[0], 1, np.where(took[1], 2, 3)))
    codes = context_codes(data)[rows]
    regime = np.array([evolve.SITUATIONS[c] if c >= 0 else "unknown" for c in codes], dtype=object)
    month = data["ts"][rows].astype("datetime64[ms]").astype("datetime64[M]").astype(str)
    table, switch = {}, {}
    for name in sorted(set(regime)):
        here = regime == name
        cell = {k: int((kind[here] == i).sum()) for i, k in enumerate(kinds)}
        cell["months"] = {m: {k: int((kind[here & (month == m)] == i).sum()) for i, k in enumerate(kinds)}
                          for m in sorted(set(month[here]))}
        table[name] = cell
    for side, hit in (("selector", took[0]), ("champion", took[1])):
        changes = steps = 0
        for name in table:
            months = sorted(table[name]["months"])
            top = []
            for m in months:
                strat = data["strat"][rows[(regime == name) & (month == m) & hit]]
                top.append(ta.STRATEGIES[int(np.bincount(strat).argmax())] if len(strat) else "none")
            steps += max(0, len(top) - 1)
            changes += sum(a != b for a, b in zip(top, top[1:]))
        switch[side] = {"switches": changes, "month_steps": steps, "rate": round(changes / steps, 4) if steps else None}
    return {"opportunities": int(len(rows)), "by_regime": table, "switch": switch}


def paired_report(data, keep, mine, theirs, trial, start, end, digest, code, compared_to, ranges):
    """selector minus champion on the same opportunities, before any freeze, so never a credible positive.
    ranges: the existing B150 drawdown figures of each side, reported next to it; no limit is applied."""
    t, x = paired_delta(data, keep, mine, theirs)
    trades = {side: int(keep[rows].sum()) for side, (rows, _) in (("selector", mine), ("champion", theirs))}
    chance = executable.judged(t, x, "sim", arm_trades=list(trades.values()))
    line = evidence.line(PAIRED, trial, chance, code_hash=code, data_window=[start, end], cost_column="sim",
                         months=evidence.months_of(t, x), manifest_id=digest, compared_to=compared_to)
    few = min(trades.values())
    got = {"opportunities": int(keep.sum()), "trades": trades, "sum_delta_bps": round(float(x.sum()), 4),
           "mean_delta_bps": chance.get("mean"), "range_bps": [chance.get("low"), chance.get("high")],
           "verdict": f"insufficient: {few} trades < {LEAST}" if few < LEAST else "see the ledger label",
           "drawdown": {side: {k: r.get(k) for k in ("realized_drawdown_bps", "weekly_drawdown_range_bps")}
                        for side, r in ranges.items()},
           "choices": choice_table(data, keep, mine, theirs), "ledger_id": line["id"]}
    return got, line


def comparison(data, keep, mine, theirs, cid, start, end, digest, policy):
    t, x = paired_delta(data, keep, mine, theirs)
    chance = executable.judged(t, x, "sim", arm_trades=[int(keep[rows].sum()) for rows, _ in (mine, theirs)])
    return evidence.line(POLICY_COMPARISON, cid, chance, code_hash=policy.get("receipt", policy["code"]),
                         freeze_time=policy["freeze"], data_window=[start, end], post_freeze=True,
                         cost_column="sim", months=evidence.months_of(t, x), manifest_id=digest,
                         compared_to=policy["champion"])


def set_aside(train, policy, now, *, include_window=True):
    if include_window and policy.get("window_set_aside") and not policy.get("look"):
        return policy["window_set_aside"]["reason"]
    receipt = policy.get("receipt")
    shared = getattr(evidence, "set_aside", None)
    return shared(train, train / "selector", receipt, now) if shared and receipt else None


def freeze_policy(train, descriptor, now):
    """Apply B152 retirement even if only the freeze record survived an interrupted round."""
    if set_aside(train, {"receipt": evidence.file_hash(descriptor)}, now):
        return None
    options = {"train": train} if hasattr(evidence, "set_aside") else {}
    return evidence.freeze(train / "selector", descriptor, now, **options)


def adaptive_policy(root, train, now=None):
    """Read the exact fitted B128 artifact. A report or a previously frozen hash cannot stand in for its bytes."""
    shared = getattr(evidence, "set_aside", None)
    if shared is None:   # B128 and its shared ledger change land together
        return None
    try:
        import adaptive_exit
    except ModuleNotFoundError as error:
        if error.name != "adaptive_exit":
            raise
        return None
    models = root / "models"
    try:
        body = (models / adaptive_exit.POLICY).read_bytes()
        policy = json.loads(body)
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256(body).hexdigest()[:16]
    pin = evidence._frozen(models).get(digest)
    if not isinstance(policy, dict) or not pin or shared(train, models, digest, now):
        return None
    archive = train / "selector" / ADAPTIVE_HOME / f"{digest}.json"   # every version stays runnable by its hash
    if not archive.is_file():
        atomic_write(archive, body)
    return digest, int(pin["freeze_time"]), policy, adaptive_exit


def adaptive_versions(root, train, now=None):
    """every frozen, not set-aside B128 version whose archived bytes still have its hash, by that hash."""
    current = adaptive_policy(root, train, now)
    if current is None and getattr(evidence, "set_aside", None) is None:
        return {}
    try:
        import adaptive_exit
    except ModuleNotFoundError as error:
        if error.name != "adaptive_exit":
            raise
        return {}
    models, out = root / "models", {}
    for f in sorted((train / "selector" / ADAPTIVE_HOME).glob("*.json")):
        body = f.read_bytes()
        digest = hashlib.sha256(body).hexdigest()[:16]
        pin = evidence._frozen(models).get(digest)
        if digest != f.stem or not pin or evidence.set_aside(train, models, digest, now):
            continue
        out[digest] = (digest, int(pin["freeze_time"]), json.loads(body), adaptive_exit)
    return out


def adaptive_choice(data, adaptive, keep, *, technical=False):
    _, freeze, policy, b128 = adaptive
    if not technical:
        keep = keep & (data["ts"] >= freeze + evidence.EMBARGO_MS)
    rows = np.flatnonzero(keep)
    x = data["X"]
    trend = x[:, READ.index("btc_30d_pct")] * x[:, READ.index("side")]
    wild = x[:, READ.index("btc_wild")]
    coins = data["coin_names"]
    cache = {}
    exits = np.empty(len(rows), dtype=int)
    for j, i in enumerate(rows):
        cell = (ta.STRATEGIES[data["strat"][i]], b128.situation(trend[i], wild[i]), b128.group(coins[data["coin"][i]]))
        if cell not in cache:
            cache[cell] = VARIANTS.index(b128.exit_id(policy, *cell))
        exits[j] = cache[cell]
    return rows, exits


def frozen_picks(train, data, keep, policy, limit, adaptive=None, *, technical=False):
    """Execute the saved, hash-verified selector over forward decisions under B150 limits."""
    predict = policy_predict(train, policy)
    if adaptive:
        rows, exits = adaptive_choice(data, adaptive, keep, technical=technical)
        strategy = data["strat"][rows]
    else:
        rows, exits, strategy = choices(data, keep, policy["discoveries"])
    return select(data, rows, exits, predict_rows(predict, data, rows, exits, strategy), policy["margin"], limit)


def policy_picks(train, data, keep, policy, limit, adaptives, *, technical=False):
    """A frozen selector policy, or F1's combined policy with the B128 version it names (by hash): None when that
    version is not available (set aside, or its bytes gone)."""
    if policy.get("kind") == COMBINED:
        adaptive = adaptives.get(policy["adaptive"])
        if adaptive is None:
            return None
        if not adaptive[2].get("cells") and _b379_adaptive_source(
                train, adaptive[0], policy["rule"], policy["freeze"]) != (adaptive[1], adaptive[2]):
            return None
        return frozen_picks(train, data, keep, policy, limit, adaptive, technical=technical)
    return frozen_picks(train, data, keep, policy, limit)


def evaluate_policy(train, data, spans, rule, limit, old_policies, digest, now, adaptives=None):
    """Spend each frozen policy's independent look once, on a predeclared, fully matured window. B178: F1's combined
    policies are judged the same way (their own freeze, their own look, the same champion comparison)."""
    looks, planned = [], []
    ledger = None
    for cid, policy in old_policies.items():
        if policy.get("look") or set_aside(train, policy, now):
            continue
        window = _look_window(policy, policy["freeze"])
        if window is None:
            continue
        prospective = policy.get("prospective")
        if prospective:
            due = _published_frozen_window(train, data, window, now)
            if due is None:
                _stage_coverage_wait(data, cid, window, now)
                continue
        else:
            due = frozen_window(spans, data, policy["freeze"], now)
        if due is None:
            continue
        start, end = due
        installed = policy.get("schema") == B379_INSTALLED_SCHEMA
        previous = paired = None
        if installed or policy.get("prospective"):
            if ledger is None:
                ledger = {row["id"]: row for row in evidence.newest(evidence.read(train))}
            try:
                previous = _legacy_look(ledger, POLICY_LOOK, cid, policy["receipt"], policy["freeze"], "no trade", now, window)
                if policy.get("champion"):
                    paired = _legacy_look(ledger, POLICY_COMPARISON, cid, policy["receipt"], policy["freeze"],
                                          policy["champion"], now, window)
            except ValueError:
                continue
            if any(row and row["manifest_id"] != digest for row in (previous, paired)):
                continue   # A partial commit can finish only against its original input and cost receipt.
        keep = mature(data, start, end)
        picked = policy_picks(train, data, keep, policy, limit, adaptives or {})
        if picked is None:
            continue
        chance, line = observation(data, picked, POLICY_LOOK, cid, start, end, digest,
                                   policy.get("receipt", policy["code"]), policy["freeze"])
        update = {"look": line["id"], "mean": previous["mean_bps"] if previous else chance["mean"], "test_end": end}
        lines = [] if previous else [line]
        if policy.get("champion"):
            options = {"installed_freeze": policy["freeze"]} if installed else {}
            champion = champion_mask(data, train / "selector" / policy["champion"], **options) if keep.any() else keep
            vs = comparison(data, keep, picked, fixed(data, keep & champion, rule, limit), cid, start, end, digest, policy)
            update["comparison"] = vs["id"]
            if not paired:
                lines.append(vs)
        if prospective:
            _, coins = _coverage_scope(data, due, None)
            planned.append((cid, policy, update, lines, due, coins))
        else:
            policy.update(update)
            looks.extend(lines)
    _append_planned_looks(train, data, looks, planned, now)
    labels = verdicts(train)
    positive = [(cid, p) for cid, p in old_policies.items() if labels.get(p.get("look")) == "credible positive"
                and labels.get(p.get("comparison")) == "credible positive" and not set_aside(train, p, now)]
    return min(positive, key=lambda x: (-x[1]["mean"], x[0]), default=(None, None))


def _daily(ms, values):
    """[[day start ms, mean, n], ...] in time order: ADWIN reads days, not single trades (it is quadratic)."""
    day = np.asarray(ms) // DAY
    if not len(day):
        return []
    days, at = np.unique(day, return_inverse=True)
    sums, counts = np.bincount(at, np.asarray(values, dtype=float)), np.bincount(at)
    return [[int(d * DAY), round(float(s / c), 4), int(c)] for d, s, c in zip(days, sums, counts)]


def drift_streams(data, scored):
    """what tools/drift_watch.py --selector watches. "errors": per strategy and exit, the daily mean of the
    forward prediction error (realised net minus the fold's prediction, matured decisions only); "inputs": the daily
    mean of DRIFT_INPUTS over the window's complete decisions."""
    out = {"errors": {}, "inputs": {}}
    if scored:
        rows, exits, scores = (np.concatenate(part) for part in zip(*scored))
        error = data["net"][rows, exits] - scores
        strat = data["strat"][rows]
        for s in np.unique(strat):
            for e in np.unique(exits):
                here = (strat == s) & (exits == e) & np.isfinite(error)
                if here.any():
                    out["errors"][f"{ta.STRATEGIES[int(s)]}/{VARIANTS[int(e)]}"] = _daily(data["ts"][rows][here], error[here])
    keep = data["complete"]
    for name in DRIFT_INPUTS:
        if name in READ:
            v = data["X"][keep, READ.index(name)]
            ok = np.isfinite(v)
            out["inputs"][name] = _daily(data["ts"][keep][ok], v[ok])
    return out


def historical(data, spans, cache, rule, champion, limit, digest, code, params, adaptive=None):
    """Fit on each month's past. Execute its forward forecasts together so positions carry over month boundaries."""
    seen = np.zeros(len(data["ts"]), dtype=bool)
    predictions, folds, windows, raw = [], [], [], []   # raw: B167's forward predictions before the margin
    for start, end in spans:
        keep = mature(data, start, end)
        if not keep.any():
            continue
        month = time.strftime("%Y-%m", time.gmtime(start / 1000))
        trained = fit(data, start, cache, month, (), params)
        if trained is None:
            continue
        _, model, margin, metrics = trained
        if not model:
            continue
        model_hash = manifest.sha256(cache.folder / model)
        predict = policy_predict(cache.folder.parents[1], {"model": model, "model_hash": model_hash})
        rows, exits, strategy = choices(data, keep, ())
        scores = predict_rows(predict, data, rows, exits, strategy)
        predictions.append((rows, exits, scores - margin))
        raw.append((rows, exits, scores))
        seen |= keep
        windows.append((start, end))
        folds.append({"month": month, "model": model, "model_hash": model_hash, "margin_bps": margin, **metrics})
    if not predictions:
        reports = {f"adaptive@{adaptive[0]}": {"model_hash": adaptive[0], "decisions": 0, "n": 0,
                                              "why": "no executable forward folds"}} if adaptive else {}
        empty = np.empty(0, dtype=int)
        states = opportunity_states(data, empty, empty, (empty, empty))
        return {"folds": folds, "scored": {}, "reports": reports, "drift": drift_streams(data, raw),
                "opportunity_accounting": opportunity_accounting(data, spans, states),
                "missed_winners": {"said": "insufficient: no executable forward folds", "incumbent_kept": True,
                                   "verdict": "insufficient", "cohorts": []}}, []

    rows, exits, bounds = [np.concatenate(part) for part in zip(*predictions)]
    start, end = windows[0][0], windows[-1][1]
    scored = {name: int((data["strat"][rows] == i).sum()) for i, name in enumerate(ta.STRATEGIES)}
    reports, looks = {}, []

    def report(name, picked, lo=start, hi=end, definition_id=None):
        trial = manifest.digest([name, rule, limit, definition_id])[:16]
        stats, line = observation(data, picked, f"B165 historical forward: {name}", trial, lo, hi, digest, code)
        reports[name] = diagnostics(data, picked)
        if name.startswith("selector"):
            reports[name]["selection"] = "predicted lower bound above zero" if stats["n"] else "nothing selected"
        looks.append(line)

    selected = select(data, rows, exits, bounds, 0, limit)
    states = opportunity_states(data, rows, bounds, selected)
    # Imported here so the worker that only fits a model does not need the loss-review tools.
    from loss_tests import missed_winners

    control_exit = VARIANTS.index(rule)
    missed, lines = missed_winners({**data, "at": {name: i for i, name in enumerate(READ)},
                                   "sit": context_codes(data), "net": data["net"][:, control_exit],
                                   "closed_ms": data["end"][:, control_exit]},
                                  states == BELOW_MARGIN, spans, rule, digest, code)
    looks.extend(lines)
    report("selector", selected)
    if adaptive:
        name = f"adaptive@{adaptive[0]}"
        adaptive_rows, adaptive_exits = adaptive_choice(data, adaptive, seen)
        # The adaptive option inherits the score of the concrete exit chosen at entry.
        score_by_exit = bounds.reshape(-1, len(VARIANTS))
        position = np.empty(len(seen), dtype=int)
        position[rows[::len(VARIANTS)]] = np.arange(len(score_by_exit))
        picked = select(data, adaptive_rows, adaptive_exits,
                        score_by_exit[position[adaptive_rows], adaptive_exits], 0, limit)
        if len(adaptive_rows):
            report(name, picked, lo=max(start, adaptive[1] + evidence.EMBARGO_MS))
        else:
            reports[name] = {"n": 0, "why": "no forward decisions after the freeze and embargo"}
        reports[name].update(model_hash=adaptive[0], decisions=int(len(adaptive_rows)))
    for i, name in enumerate(ta.STRATEGIES):
        report(name, fixed(data, seen & (data["strat"] == i), rule, limit))
    crowd = data["X"][:, CAUSAL.index("long_short")]
    report("fixed massa", fixed(data, seen & (data["strat"] == ta.STRATEGIES.index("breakout"))
                                 & (crowd <= -math.log(3)), rule, limit))
    empty = np.empty(0, dtype=int)
    report("no trade", (empty, empty))
    if not champion.is_file():
        reports["champion"] = {"why": "no champion model is available"}
    else:
        try:
            cut = champion_test.learned_until(str(champion)) + evidence.EMBARGO_MS
            post = seen & (data["ts"] >= cut)
            picks = champion_mask(data, champion)
        except (TypeError, ValueError, KeyError, OSError):
            reports["champion"] = {"why": "champion metadata or model unavailable"}
        else:
            if post.any():
                same = post[rows]
                mine = select(data, rows[same], exits[same], bounds[same], 0, limit)
                theirs = fixed(data, post & picks, rule, limit)
                champion_id = evidence.file_hash(champion)
                report("selector on champion window", mine, max(cut, start))
                report("champion", theirs, max(cut, start), definition_id=champion_id)
                trial = manifest.digest([PAIRED, rule, limit, champion_id])[:16]
                paired, line = paired_report(
                    data, post, mine, theirs, trial, max(cut, start), end, digest, code, champion_id or "champion",
                    {"selector": reports["selector on champion window"], "champion": reports["champion"]})
                paired_states = opportunity_states(data, rows[same], bounds[same], mine)
                paired["opportunity_accounting"] = opportunity_accounting(data, spans, paired_states,
                                                                          since=max(cut, start), until=end)
                reports[PAIRED.removeprefix("B165 historical forward: ")] = paired
                looks.append(line)
            else:
                reports["champion"] = {"why": "no shared unseen decisions after the champion cutoff"}
    return {"folds": folds, "scored": scored, "reports": reports, "by_strategy_context": attribution(data, selected),
            "drift": drift_streams(data, raw), "opportunity_accounting": opportunity_accounting(data, spans, states),
            "missed_winners": missed}, looks


def compatible_policies(train, policies, rule, limit, schema, *, legacy=False, now=None):
    models = train / "selector" / "walk_forward_models"
    now = int(time.time() * 1000) if now is None else now
    controls = {cid: p for cid, p in policies.items() if not p.get("registration_pending")
                and p.get("rule") == rule and p.get("limit") == limit
                and p.get("model_hash") and isinstance(p.get("model"), str) and Path(p["model"]).name == p["model"]
                and (models / p["model"]).is_file()}
    ledger = {row["id"]: row for row in evidence.newest(evidence.read(train))} if (
        legacy or any(p.get("prospective") for p in controls.values())) else {}
    compatible = {}
    for cid, p in controls.items():
        if p.get("schema") != schema or schema == B379_INSTALLED_SCHEMA:
            continue
        if p.get("prospective"):
            window = _look_window(p, p.get("freeze"))
            if (window is None or p["freeze"] > now or not _policy_receipt(train, cid, p)
                    or not _policy_replacement(train, p, controls, now)
                    or not _policy_looks(ledger, cid, p, now, window)):
                continue
        compatible[cid] = p
    if legacy:
        installed = [(cid, p) for cid, p in controls.items() if p.get("schema") == B379_INSTALLED_SCHEMA]
        # Verify the original before its one successor, and parents before F1 children.
        installed.sort(key=lambda t: (t[1].get("kind") == COMBINED,
                                      bool((t[1].get("prospective") or {}).get("prior"))))
        for cid, p in installed:
            if _b379_old_policy(train, models, cid, p, ledger, now, parents=compatible):
                compatible[cid] = p
    return compatible


def has_pending_look(train, policies, now):
    """F1 does not reserve the base fit, and a provably unavailable look cannot reserve it."""
    floor = _observed_floor(train, now)
    return any(not p.get("look") and not set_aside(train, p, now) and p.get("kind") != COMBINED
               and (window := _look_window(p, p.get("freeze"))) is not None
               and not _window_loss(window, floor) for p in policies.values())


def newest_selector(train, policies, now):
    """The newest frozen selector candidate (not a combined policy) that is not set aside: (id, policy) or (None, None)."""
    alive = [(p["freeze"], cid, p) for cid, p in policies.items() if p.get("kind") != COMBINED and not set_aside(train, p, now)]
    return max(alive, key=lambda t: (t[0], t[1]))[1:] if alive else (None, None)


B128_CELL_INPUTS = ("btc_30d_pct", "btc_wild", "side")   # a Demo candidate's B128 cell needs all three finite (fail closed)


def signal_recipe():
    """The signal recipe the outcome table's decisions come from (outcomes.coin): the effective analyst settings, the
    candle window a signal may look back and the fixed round-trip cost of the breakout gate."""
    import dataclasses
    an = outcomes.tm.settings("cow_milker")["analyst"]
    config = outcomes.tm.AnalystConfig(**{k: v for k, v in an.items() if k in outcomes.tm.AnalystConfig.__dataclass_fields__})
    return {"analyst": json.loads(json.dumps(dataclasses.asdict(config), default=str)), "window": outcomes.bt.WINDOW,
            "cost_bps": float(outcomes.COST)}


def exit_recipes(exits):
    """Each reachable exit's whole risk settings, as the outcome table replayed it (outcomes.rules)."""
    from engine.learning.strategy_registry import NATIVE_EXIT, native
    from engine.strategies import new_rules

    exits = set(exits)
    rules = outcomes.rules() if any(not native(e) for e in exits) else {}
    for exit_id in filter(new_rules.own, exits):   # the most minutes; every trade also has a last moment of its own (new_rules.plan)
        rules[exit_id] = {"exit_rule": exit_id, "planner_sha256": manifest.sha256(Path(new_rules.__file__)),
                          "max_hold_minutes": new_rules.MAX_HOLD // new_rules.M1}
    if NATIVE_EXIT in exits:
        planner = outcomes.bt.b275_strategies
        rules[NATIVE_EXIT] = {"exit_rule": NATIVE_EXIT, "planner_sha256": manifest.sha256(Path(planner.__file__)),
                              "max_hold_minutes": planner.MAX_HOLD_MINUTES}
    return {v: json.loads(json.dumps(rules[v], sort_keys=True, default=str)) for v in sorted(exits)}


def variant_definitions(limit):
    """The bounded variants in their predeclared order, the first VARIANT_BUDGET of them: today's Live exits
    (outcomes.TODAY) for breakout and accel (the Demo lab's signal universe), then breakout with B160's Cow grid, then
    every other strategy and exit. Each carries its exit and signal recipes (a changed recipe is a new definition, a
    new id, a new freeze)."""
    first = [(st, v) for v in outcomes.TODAY for st in ("breakout", "accel")]
    rest = [(st, v) for st in outcomes.rt.STRATEGIES for v in VARIANTS if (st, v) not in first]
    out = []
    for st, v in [(st, v) for st, v in first + rest if st in outcomes.rt.STRATEGIES and v in VARIANTS][:VARIANT_BUDGET]:
        out.append({"kind": "variant", "strategy": st, "exit_variant": v, "exit_recipes": exit_recipes([v]),
                    "signal_recipe": signal_recipe(), "position_limit": int(limit)})
    return out


def fixed_rows(data, rows, exits, limit):
    """Take every given decision with its given exit under B150's limits, the raw score first (as fixed())."""
    accepted = executable.view(np.zeros(len(rows), dtype=np.int8), data["coin"][rows], data["ts"][rows],
                               data["end"][rows, exits], data["X"][rows, CAUSAL.index("raw_score")], limit)
    return rows[accepted], exits[accepted]


def b166_frame(data, meta):
    """F2 BEFORE the B150 selection: the decision frame with each matched cow_milker trade decided after B166's freeze plus
    the embargo carrying B166's frozen leave/hold result: its net (the base's plus B166's own gain on that very trade,
    fixed costs) and, where it left, its end at the leave minute (never later than the base's), so the executable view
    frees that slot then. Unmatched trades and trades before the freeze keep the base exit. Returns (frame, {row: left})."""
    col = VARIANTS.index(B166_BASE)
    names = data["coin_names"]
    index = {f"{names[c]}|{ta.STRATEGIES[st]}|{int(t)}": i
             for i, (c, st, t) in enumerate(zip(data["coin"].tolist(), data["strat"].tolist(), data["ts"].tolist()))}
    start = int(meta["freeze_ms"]) + evidence.EMBARGO_MS
    net, end, matched = data["net"].copy(), data["end"].copy(), {}
    for sid, base, mine, at in zip(meta.get("signal") or [], meta.get("base_net_bps") or [], meta.get("net_bps") or [],
                                   meta.get("action_ms") or []):
        i = index.get(sid)
        if i is None or data["ts"][i] < start:
            continue
        net[i, col] += mine - base
        if at is not None:
            end[i, col] = min(int(end[i, col]), int(at))
        matched[i] = at is not None
    return dict(data, net=net, end=end), matched


def b166_layer(frame, picked, version, meta, matched):
    """The picks' nets from the B166 frame and its coverage: how many of the eligible picks (cow_milker, after the freeze
    plus the embargo) B166 evaluated and left, evaluated and held, or never saw (the base exit stood)."""
    rows, exits = picked
    eligible = ((exits == VARIANTS.index(B166_BASE)) & (frame["ts"][rows] >= int(meta["freeze_ms"]) + evidence.EMBARGO_MS))
    left = sum(matched.get(int(i)) is True for i in rows[eligible])
    held = sum(matched.get(int(i)) is False for i in rows[eligible])
    n = int(eligible.sum())
    return frame["net"][rows, exits], {"b166": version, "eligible": n, "evaluated_left": int(left), "evaluated_held": int(held),
                                       "unmatched": n - int(left) - int(held),
                                       "coverage": round((left + held) / n, 4) if n else None,
                                       "executable": "B150 slots released at B166's leave minute (matched trades after its "
                                                     "freeze plus the embargo); unmatched trades keep the base exit"}


def technical(data, rows, net):
    """B178's entry gate to the experimental state: it ran on the outcome table (causal inputs only, real simulated
    costs, B150 limits) with at least TECH_MIN finite trades. None when it passes, else why not."""
    if len(rows) < TECH_MIN:
        return f"{len(rows)} trades on the outcome table; at least {TECH_MIN}"
    if not np.isfinite(net).all():
        return "a trade without a finite net after costs"
    return None


def research(root, train, data, rule, limit, policies, adaptives, active, now, digest, code, *, legacy=False):
    """every frozen candidate of the experimental tier on the decisions after its own freeze plus the embargo, as
    research_results and exploratory ledger lines; and the Demo hand-off (demo_candidates.json, the schema agreed with
    every artifact pinned by its byte sha256) of every candidate that passes the technical checks. A report and a
    hand-off only: no look is spent and no policy is chosen here. "No post-freeze data yet" is said as such; the
    technical check is a preflight on the outcome table, never a prospective result."""
    end = data["safe_asof"]
    everything = mature(data, 0, end)
    results, lines, demo = {}, [], []
    ledger = evidence.newest(evidence.read(train))
    verdict = verdicts(train, ledger)
    selector_inputs = [n for n in CAUSAL if n != "strategy"]
    universe = [st for st in UNIVERSE if st in ta.STRATEGIES]
    in_universe = np.isin(data["strat"], [ta.STRATEGIES.index(st) for st in universe])
    cells_known = np.isfinite(data["X"][:, [READ.index(n) for n in B128_CELL_INPUTS]]).all(axis=1)   # the lab's domain
    BROAD = "kept in Training for its own look; the lab runs its scoped version (the Demo signal universe)"

    def canonical(definition, artifacts, fields):
        """The definition B179 admits by: its recipes, codebooks and every artifact's byte hash inside, before its id
        and its freeze."""
        return {**definition, "exit_recipes": exit_recipes(fields.get("reachable_exits") or ()),
                "signal_recipe": signal_recipe(), "position_limit": int(limit),   # the cap Training simulated
                "artifact_hashes": {r: manifest.sha256(root / q) for r, q in artifacts if (root / q).is_file()},
                **{k: fields[k] for k in ("feature_names", "strategies", "variants", "inputs", "margin_bps", "domain", "universe")
                   if k in fields}}

    def scoped(definition):
        """A distinct, narrowly scoped definition for the Demo universe: its own pinned file and freeze (its id differs
        from the broad one; the broad candidate and its formal look stay as they are)."""
        d = {**definition, "universe": universe}
        cid = manifest.digest(d)
        frozen = freeze_policy(train, root / pinned(train, cid, d), now)
        return (None, None) if not frozen or frozen.get("refused") else ({**d, "scope_receipt": frozen["code_hash"]},
                                                                         (int(frozen["freeze_time"]), cid))

    def add(key, kind, frozen, run, definition, artifacts, fields, priority, why, layer=None, admissible=None,
            *, technical_run=None, offer=False, window_start=None):
        start = frozen + evidence.EMBARGO_MS if window_start is None else window_start
        keep = mature(data, start, end)
        try:
            picked = run(keep)
        except (OSError, ValueError) as error:   # a frozen file that changed is never used
            results[key] = {"kind": kind, "why": f"its frozen artifact failed its check: {error}"}
            return
        if picked is None:
            results[key] = {"kind": kind, "why": "its frozen artifact is not available"}
            return
        net, extra = layer(picked) if layer else (None, {})
        rows, exits = picked
        stats, months = result(data, picked, net)
        x = data["net"][rows, exits] if net is None else net
        line = evidence.line(f"{RESEARCH}: {kind}", key, stats, code_hash=definition["policy_hash"], freeze_time=frozen,
                             data_window=[int(start), int(end)], post_freeze=True, cost_column="sim", months=months,
                             manifest_id=digest, compared_to="no trade", exploratory=True)
        lines.append(line)
        whole = (technical_run or run)(everything)
        tech = technical(data, whole[0], data["net"][whole[0], whole[1]]) if whole is not None else "it did not run"
        results[key] = {"kind": kind, "trial": line["id"], "policy_hash": definition["policy_hash"],
                        "artifacts": [p for _r, p in artifacts], "freeze_ms": int(frozen), "window": [int(start), int(end)],
                        "n": int(len(rows)), "post_freeze": "trades" if len(rows) else (
                            "no post-freeze data yet" if not keep.any() else "no trade taken after the freeze"),
                        "net_mean_bps": float(x.mean()) if len(x) else None, "net_total_bps": float(x.sum()) if len(x) else 0.0,
                        "actions": {"strategy": {ta.STRATEGIES[k]: int(n) for k, n in zip(*np.unique(data["strat"][rows], return_counts=True))},
                                    "exit": {VARIANTS[k]: int(n) for k, n in zip(*np.unique(exits, return_counts=True))},
                                    "no_trade": int(keep.sum() - len(rows))},
                        "preflight": tech or "passed (the outcome table, not a prospective result)",
                        "state": "experimental" if tech is None else "checks failed",
                        "label": "exploratory: never a B152 look", **extra}
        if tech is not None and not (offer and whole is not None and len(whole[0]) < TECH_MIN
                                     and np.isfinite(data["net"][whole[0], whole[1]]).all()):
            return
        if tech is not None:   # too few historical trades only; Demo's B179 smoke checks and caps still decide
            results[key]["demo"] = f"offered to Demo under B179's caps (B233); historical check: {tech}"
        if admissible:
            results[key]["demo"] = admissible
            return
        missing = [p for _r, p in artifacts if not (root / p).is_file()]
        if missing:
            results[key]["demo"] = f"not handed to Demo: {missing[0]} is missing"
            return
        state = "validated" if key == active else "experimental"
        demo.append({"id": manifest.digest(definition)[:20], "kind": kind, "state": state, "definition": definition,
                     "strategy": definition.get("strategy"), "exit_variant": definition.get("exit_variant"),
                     "artifacts": [{"role": r, "path": p, "sha256": manifest.sha256(root / p)} for r, p in artifacts],
                     "priority": 1 if state == "validated" else priority, "frozen_ms": int(frozen), "why": why, **fields})

    def selector_fields(policy, exits):
        return {"feature_names": list(FEATURES), "strategies": list(ta.STRATEGIES), "variants": list(VARIANTS),
                "inputs": sorted({*selector_inputs, *(f[0] for d in policy.get("discoveries") or [] for f in d.get("filters") or [])}),
                "margin_bps": float(policy["margin"]), "reachable_exits": sorted(exits)}

    def b128_exits(adaptive, strategies=None):
        """The exits B128 can give (choose(): its cells, else auto_bodem), only those of these strategies' cells."""
        cells = adaptive[2].get("cells") or {}
        return sorted({v for k, v in cells.items() if strategies is None or k == "all" or k.split("|")[0] in strategies}
                      | {"auto_bodem"})

    pol = lambda cid: f"logs/training/selector/policy-{cid}.json"   # noqa: E731
    model = lambda p: f"logs/training/selector/walk_forward_models/{p['model']}"   # noqa: E731
    newest_id, newest = newest_selector(train, policies, now)
    if newest is not None:
        pin = newest.get("receipt", newest["code"])
        broad = {"kind": "selector", "strategy": None, "exit_variant": None, "policy_hash": pin, "model_hash": newest["model_hash"]}
        add(newest_id, "selector", newest["freeze"], lambda keep: frozen_picks(train, data, keep, newest, limit), broad,
            [("descriptor", pol(newest_id)), ("model", model(newest))], selector_fields(newest, VARIANTS), 2,
            "the newest frozen selector candidate (B165)", admissible=BROAD)
        fields = {**selector_fields(newest, VARIANTS), "universe": universe}
        d, at = scoped(canonical(broad, [("descriptor", pol(newest_id)), ("model", model(newest))], fields))
        if d:
            add(f"{newest_id}@{at[1][:8]}", "selector", at[0], lambda keep: frozen_picks(train, data, keep & in_universe, newest, limit),
                d, [("descriptor", pol(newest_id)), ("model", model(newest)), ("scope", f"logs/training/selector/candidate-{at[1]}.json")],
                fields, 2,
                f"the newest selector candidate on the Demo universe ({', '.join(universe)})", offer=True)
    for cid, policy in sorted(policies.items()):
        if policy.get("kind") == COMBINED and not set_aside(train, policy, now):
            adaptive = adaptives.get(policy["adaptive"])
            broad = {"kind": COMBINED, "strategy": None, "exit_variant": "adaptive", "policy_hash": policy["receipt"],
                     "selector_receipt": policy["selector_receipt"], "model_hash": policy["model_hash"], "adaptive": policy["adaptive"]}
            parts = [("descriptor", pol(cid)), ("selector_descriptor", pol(policy["selector"])), ("model", model(policy)),
                     ("b128", policy["adaptive_path"])]
            fields = selector_fields(policy, b128_exits(adaptive) if adaptive else ())
            fields["inputs"] = sorted({*fields["inputs"], "btc_30d_pct", "btc_wild", "side"})   # B128's cell inputs too
            def combined(keep, *, technical=False):
                return policy_picks(train, data, keep, policy, limit, adaptives, technical=technical)

            add(cid, COMBINED, policy["freeze"], combined,
                broad, parts, fields, 2, f"F1: the selector's entries with B128 version {policy['adaptive']}'s exits",
                admissible=BROAD, technical_run=lambda keep: combined(keep, technical=True),
                window_start=_look_window(policy, policy["freeze"])[0])
            if adaptive and adaptive[2].get("cells") == {} and adaptive[2].get("variants") == {}:
                continue   # The authenticated empty fallback is evaluated only in Training F1.
            scoped_fields = {**fields, "universe": universe, "domain": list(B128_CELL_INPUTS),
                             "reachable_exits": b128_exits(adaptive, universe) if adaptive else []}
            d, at = scoped(canonical(broad, parts, scoped_fields))
            if d:
                def scoped_combined(keep, *, technical=False):
                    return combined(keep & in_universe & cells_known, technical=technical)

                add(f"{cid}@{at[1][:8]}", COMBINED, at[0],
                    scoped_combined,
                    d, [*parts, ("scope", f"logs/training/selector/candidate-{at[1]}.json")], scoped_fields, 2,
                    f"F1 on the Demo universe ({', '.join(universe)}): the selector's entries with B128 version "
                    f"{policy['adaptive']}'s exits", technical_run=lambda keep: scoped_combined(keep, technical=True),
                    offer=True)   # the three-level model gets its own Demo account (tools/three_level.py)
    for version, adaptive in sorted(adaptives.items()):
        strategy = adaptive[3].DEMO_ACCOUNT["strategy"]

        def run(keep, *, technical=False):
            eligible = keep & cells_known & (data["strat"] == ta.STRATEGIES.index(strategy))
            rows, exits = adaptive_choice(data, adaptive, eligible, technical=technical)
            return fixed_rows(data, rows, exits, limit)
        parts = [("b128", f"logs/training/selector/{ADAPTIVE_HOME}/{version}.json")]
        fields = {"inputs": list(B128_CELL_INPUTS), "strategies": list(ta.STRATEGIES), "margin_bps": None,
                  "domain": list(B128_CELL_INPUTS), "reachable_exits": b128_exits(adaptive, [strategy])}
        add(f"b128@{version}", "b128", adaptive[1], run,
            canonical({"kind": "b128", "strategy": strategy, "exit_variant": "adaptive", "policy_hash": version}, parts, fields),
            parts, fields, 3, f"a frozen B128 version on {strategy}", technical_run=lambda keep: run(keep, technical=True))
    b166 = read(train / B166_TRADES).get("versions") or {}
    if newest is not None:
        for version, meta in sorted(b166.items()):
            if "freeze_ms" not in meta or meta.get("skipped"):
                continue
            frozen = max(int(newest["freeze"]), int(meta["freeze_ms"]))
            broad = {"kind": "selector_b166", "strategy": None, "exit_variant": None, "policy_hash": f"{pin}+{version}",
                     "selector_receipt": pin, "model_hash": newest["model_hash"], "b166": version, "b166_base": B166_BASE}
            parts = [("descriptor", pol(newest_id)), ("model", model(newest)), ("b166_meta", f"models/inposition/{version}.json"),
                     ("b166_model", f"models/inposition/{version}.txt")]
            frame, matched = b166_frame(data, meta)
            layer = lambda picked, version=version, meta=meta, frame=frame, matched=matched: b166_layer(   # noqa: E731
                frame, picked, version, meta, matched)
            add(f"selector+b166@{version}", "selector_b166", frozen,
                lambda keep, frame=frame: frozen_picks(train, frame, keep, newest, limit),
                broad, parts, selector_fields(newest, VARIANTS), 3,
                f"F2: B166 version {version} layered on the newest selector candidate's {B166_BASE} trades", layer=layer,
                admissible=BROAD)
            fields = {**selector_fields(newest, VARIANTS), "universe": universe}
            d, at = scoped(canonical(broad, parts, fields))
            if d:
                add(f"selector+b166@{version}@{at[1][:8]}", "selector_b166", max(frozen, at[0]),
                    lambda keep, frame=frame: frozen_picks(train, frame, keep & in_universe, newest, limit), d,
                    [*parts, ("scope", f"logs/training/selector/candidate-{at[1]}.json")], fields, 3,
                    f"F2 on the Demo universe ({', '.join(universe)}): B166 version {version} on the selector's {B166_BASE} trades",
                    layer=layer)
    registry = read(train / DISCOVERIES)
    installed = set()
    if legacy:
        installed = _legacy_discoveries(registry, {row["id"]: row for row in ledger}, rule, now)
    for cid, item in sorted(registry.items()):
        c = item.get("definition") or {}
        window = _look_window(c, item.get("freeze"))
        if window is None or (item.get("window_set_aside") and not item.get("look")):
            continue
        if c.get("schema") == B379_INSTALLED_SCHEMA and cid not in installed:
            continue
        if c.get("strategy") not in ta.STRATEGIES or verdict.get(item.get("look")) == "credible negative":
            continue
        fields = {"inputs": sorted({f[0] for f in c.get("filters") or []}), "strategies": list(ta.STRATEGIES),
                  "margin_bps": None, "reachable_exits": [c["exit_rule"]]}
        full = canonical({"kind": "b131", "strategy": c["strategy"], "exit_variant": c["exit_rule"], "policy_hash": cid,
                          "filters": c.get("filters") or [], "situation": c.get("situation"), "coins": c.get("coins")},
                         [], fields)
        descriptor = pinned(train, manifest.digest(full), full)
        add(f"b131@{cid}", "b131", item["freeze"], lambda keep, c=c: fixed(data, keep & matches(data, c), c["exit_rule"], limit),
            full, [("definition", descriptor)], fields, 4, "a frozen B131 discovery", window_start=window[0])
        # the situation and coin-group cuts are decision-time inputs Demo applies as B128 does (policy_runtime)
    pool = read(train / VARIANT_POOL)
    for definition in variant_definitions(limit):   # each frozen with its own pinned descriptor before any test
        cid = manifest.digest(definition)
        if cid not in pool:
            frozen = freeze_policy(train, train / "selector" / pinned(train, cid, definition).split("/")[-1], now)
            if frozen and not frozen.get("refused"):
                pool[cid] = {"definition": definition, "freeze": frozen["freeze_time"], "receipt": frozen["code_hash"]}
    save(train / VARIANT_POOL, pool)
    for cid, item in sorted(pool.items()):
        d = item["definition"]
        if (d not in variant_definitions(limit) or d["exit_variant"] not in VARIANTS or d["strategy"] not in ta.STRATEGIES
                or set_aside(train, item, now)):
            continue   # outside today's budget, an exit the table no longer holds, or set aside
        add(f"variant@{cid}", "variant", item["freeze"],
            lambda keep, d=d: fixed(data, keep & (data["strat"] == ta.STRATEGIES.index(d["strategy"])), d["exit_variant"], limit),
            {**d, "policy_hash": item["receipt"], "strategies": list(ta.STRATEGIES), "inputs": []},
            [("definition", f"logs/training/selector/candidate-{cid}.json")],
            {"inputs": [], "strategies": list(ta.STRATEGIES), "margin_bps": None, "reachable_exits": [d["exit_variant"]]}, 4,
            "a bounded variant (B164a / B160)")
    demo.sort(key=lambda c: (c["priority"], c["frozen_ms"], c["id"]))
    return results, lines, demo


def pinned(train, cid, definition):
    """A candidate's definition as a file of its own, written once (its bytes never change after): its root path."""
    path = train / "selector" / f"candidate-{cid}.json"
    if not path.is_file():
        save(path, definition)
    return f"logs/training/selector/candidate-{cid}.json"


def _policy_definition(policy):
    keys = list(SELECTOR_FIELDS)
    if policy.get("kind") == COMBINED:
        keys.extend(("kind", "selector", "selector_receipt", "adaptive", "adaptive_path"))
    if "prospective" in policy:
        keys.append("prospective")
    return {k: policy[k] for k in keys if k in policy}


def _register_policy(train, policies, definition, model, metrics, now):
    """Commit a prospective declaration before the native freeze so retries reuse its exact ID."""
    cid = manifest.digest(definition)
    prior = policies.get(cid)
    if prior and not prior.get("registration_pending"):
        return cid
    plan = definition.get("prospective")
    frozen_ms = plan["declared_ms"] if plan else now
    descriptor = train / "selector" / f"policy-{cid}.json"
    if descriptor.is_file():
        if manifest.digest(read(descriptor)) != cid:
            return cid
    else:
        save(descriptor, definition)
    if plan and prior is None:
        policies[cid] = {**definition, "model": model, "metrics": metrics, "freeze": frozen_ms,
                         "registration_pending": True}
        save(train / POLICIES, policies)
    elif prior and (prior.get("model") != model or prior.get("freeze") != frozen_ms
                    or manifest.digest(_policy_definition(prior)) != cid):
        return cid
    receipt = freeze_policy(train, descriptor, frozen_ms)
    if receipt and not receipt.get("refused") and (not plan or receipt["freeze_time"] == frozen_ms):
        policies[cid] = {**definition, "model": model, "metrics": metrics,
                         "freeze": receipt["freeze_time"], "receipt": receipt["code_hash"]}
        if plan:
            save(train / POLICIES, policies)
    return cid


def _maintain_policy_windows(train, policies, compatible, now):
    floor = _observed_floor(train, now)
    successors = []
    touched = False
    for cid, item in compatible.items():
        if item.get("look"):
            continue
        window = _look_window(item, item["freeze"])
        if window is None:
            continue
        definition = _policy_definition(item)
        prior = (definition.get("prospective") or {}).get("prior")
        before = item.get("window_set_aside")
        if not before and not _window_loss(window, floor):
            continue
        retirement = _retire_unavailable(
            item, window, now, floor, may_replace=(prior is None and _policy_receipt(train, cid, item)
                                                   and not set_aside(train, item, now, include_window=False)))
        if not retirement:
            continue
        touched |= before is None
        if retirement.get("replacement") and not prior and not set_aside(train, item, now, include_window=False):
            successor = _planned_definition(definition, retirement["at_ms"], cid)
            replacement = policies.get(manifest.digest(successor))
            if (replacement is None or replacement.get("registration_pending")) and _valid_replacement(
                    successor, item, definition, now):
                successors.append((successor, item["model"], item.get("metrics", {})))
    if touched:
        save(train / POLICIES, policies)
    for definition, model, metrics in successors:
        _register_policy(train, policies, definition, model, metrics, now)
    return touched or bool(successors)


def _combined_definition(cid, parent, adaptive):
    return {**{k: parent[k] for k in SELECTOR_FIELDS}, "kind": COMBINED, "selector": cid,
            "selector_receipt": parent.get("receipt", parent["code"]), "adaptive": adaptive,
            "adaptive_path": f"logs/training/selector/{ADAPTIVE_HOME}/{adaptive}.json"}


def freeze_combined(train, policies, compatible, adaptive, now, *, legacy=False):
    """F1 freezes its own fixed opportunity window under the exact selector and B128 identities."""
    newest_id, newest = newest_selector(train, compatible, now)
    if newest is None or adaptive is None:
        return
    models = train / "selector" / "walk_forward_models"
    old = newest["schema"] == B379_INSTALLED_SCHEMA
    ledger = {}
    if old:
        if not legacy:
            return
        ledger = {row["id"]: row for row in evidence.newest(evidence.read(train))}
        if not _b379_old_policy(train, models, newest_id, newest, ledger, now, parents=compatible):
            return
    if old or not adaptive[2].get("cells"):
        frozen_adaptive = _b379_adaptive_source(train, adaptive[0], newest["rule"], now)
        if frozen_adaptive != (adaptive[1], adaptive[2]):
            return
    # A successor base keeps the same model. If the identical B128 combination
    # already belongs to that base's original lineage, it has its own lifecycle.
    prior_id = (newest.get("prospective") or {}).get("prior")
    if prior_id in compatible:
        prior = _combined_definition(prior_id, compatible[prior_id], adaptive[0])
        if manifest.digest(prior) in policies or _first_planned_definition(prior, policies):
            return
    definition = _first_definition(_combined_definition(newest_id, newest, adaptive[0]), policies, now)
    cid = _register_policy(train, policies, definition, newest["model"], newest.get("metrics", {}), now)
    if cid in policies and not policies[cid].get("registration_pending") and not set_aside(train, policies[cid], now):
        if not old or _b379_old_policy(train, models, cid, policies[cid], ledger, now, parents=compatible):
            compatible[cid] = policies[cid]


def refit_waits_for_look(root, now):
    train = root / "logs" / "training"
    table = outcomes.main_table(train)
    if table is None or (inputs := setup(root, table)) is None:
        return False
    _, _, rule, _, limit, _ = inputs
    policies = compatible_policies(train, read(train / POLICIES), rule, limit, policy_schema(root),
                                   legacy=_b379_legacy_dependencies(root), now=now)
    return has_pending_look(train, policies, now)


def run(root, table, digest, now, params=None, *, candidates=None, refit=False):
    train, spans, rule, champion, limit, source = setup(root, table)
    if rule not in VARIANTS:
        raise ValueError(f"the current replay exit has no B164a outcome variant: {rule}")
    policies = read(train / POLICIES)
    # Older frozen feature/variant schemas cannot be applied to this table.
    schema = policy_schema(root)
    legacy = _b379_legacy_dependencies(root)
    compatible = compatible_policies(train, policies, rule, limit, schema, legacy=legacy, now=now)
    if _maintain_policy_windows(train, policies, compatible, now):
        compatible = compatible_policies(train, policies, rule, limit, schema, legacy=legacy, now=now)
    if refit and has_pending_look(train, compatible, now):
        return {"skipped": "pending look"}
    previous = read(train / STATUS)
    retry_pin = _prospective_retry_pin(train, previous.get("prospective_wait"))
    try:
        data = load(root, table, spans)
    except IncompleteOutcomeJoin as error:
        plans = _pending_plans(train)
        waiting = {cid: coins for cid, coins in error.scopes.items()
                   if cid in plans and now >= plans[cid][0][1] + ta.GAP}
        if not waiting:
            raise
        report = dict(previous)
        _save_prospective_wait(train, report, waiting, retry_pin, error.coverage)
        _b379_publish(train, report, previous=previous)
        return {"skipped": "incomplete prospective outcomes"}
    code = _fit_inputs(root, [FEATURES, VARIANTS], SOURCES, None)
    eligible = discoveries(train, data, spans, rule, limit, now, digest, code, schema, candidates, legacy=legacy)
    if candidates is not None:
        return {"eligible": eligible}
    cache = walk_forward.MonthModels(train / "selector", digest, FEATURES, CATEGORICAL, code)
    adaptive = adaptive_policy(root, train, now)
    adaptives = adaptive_versions(root, train, now)
    started = time.monotonic()
    try:   # missing month fits on ready POOL_LEAD/Worker_peer workers; historical() fits anything they did not return
        from tools.worker_farm import selector_work
        parts = selector_work.dispatch(root, data, spans, cache, params, code)
    except Exception as e:  # noqa: BLE001  the ordinary local fits are always the fallback
        parts = {"mode": "local", "detail": f"{type(e).__name__}: {e}"[:200]}
    dispatched = time.monotonic()
    report, looks = historical(data, spans, cache, rule, champion, limit, digest, code, params, adaptive)
    # Timings differ every run: kept beside the status, whose bytes a rerun must reproduce.
    (train / "selector").mkdir(parents=True, exist_ok=True)
    save(train / "selector" / "fit_timings.json", {**parts, "dispatch_s": round(dispatched - started, 2),
                                                   "historical_s": round(time.monotonic() - dispatched, 2)})
    evidence.append(train, looks, now)
    paired = report["reports"].get("selector minus champion")
    missed = report["missed_winners"]
    ledger = evidence.read(train) if paired or missed.get("cohorts") else []
    if paired:   # where the paired line sits on the many-tests list, also when its result was already on record
        held = next((r for r in reversed(ledger) if r.get("id") == paired["ledger_id"]), {})
        paired.update({k: held.get(k) for k in ("look_count", "q", "label", "why")})
    if missed.get("cohorts"):
        from loss_tests import summarize

        summarize(missed, ledger, "missed-winner")
    active, policy = evaluate_policy(train, data, spans, rule, limit, compatible, digest, now, adaptives)
    # The active copy is used as-is in each later Training round. Its fit and calibration stay frozen.
    if policy is not None:
        selected_on = policy.get("test_end", policy["freeze"] + evidence.EMBARGO_MS + PROSPECTIVE)
        keep = mature(data, selected_on, data["safe_asof"])
        selected = policy_picks(train, data, keep, policy, limit, adaptives)
        report["active_training_result"] = diagnostics(data, selected)
        report["active_strategy_context"] = attribution(data, selected)
        report["active_model_hash"] = policy["model_hash"]
        if adaptive:
            option = frozen_picks(train, data, keep, policy, limit, adaptive)
            report["active_exit_options"] = {f"adaptive@{adaptive[0]}": diagnostics(data, option)}
    reference = None if has_pending_look(train, compatible, now) else snapshot_champion(train, champion)
    if reference:
        cut = min(now, spans[-1][1])
        month = "frozen-" + time.strftime("%Y-%m", time.gmtime(cut / 1000))
        trained = fit(data, cut, cache, month, eligible, params)
        if trained is not None:
            _, model, margin, metrics = trained
            if model:
                model_hash = manifest.sha256(cache.folder / model)
                definition = {"model_hash": model_hash, "margin": margin, "discoveries": eligible, "code": code,
                              "schema": schema, "rule": rule, "limit": limit, "champion": reference}
                definition = _first_definition(definition, policies, now)
                cid = _register_policy(train, policies, definition, model, metrics, now)
                if cid in policies and not policies[cid].get("registration_pending") and not set_aside(train, policies[cid], now):
                    compatible[cid] = policies[cid]
    freeze_combined(train, policies, compatible, adaptive, now, legacy=legacy)   # F1
    pending = next(((cid, p) for cid, p in sorted(compatible.items()) if not p.get("look") and p.get("kind") != COMBINED
                    and not set_aside(train, p, now)), (None, None))
    if pending[1] is not None:
        cid, p = pending
        report["candidate"] = {"id": cid, "model_hash": p["model_hash"], **p["metrics"]}
    results, research_lines, demo = research(root, train, data, rule, limit, compatible, adaptives, active, now, digest, code,
                                              legacy=legacy)
    evidence.append(train, research_lines, now)
    report["research_results"] = results
    save(train / DEMO, {"schema": 2, "made_ms": int(now), "round": digest, "candidates": demo})   # B179's hand-off
    cache.finish()
    save(train / POLICIES, policies)
    _save_prospective_wait(train, report, data.get("prospective_wait_scopes", {}), retry_pin, data.get("observed_coverage"))
    made = previous.get("made") if previous.get("manifest") == digest else None
    report.update(table=table.name, manifest=digest, policy=active, policy_source="B165" if active else "current champion",
                  position_limit=limit, limit_source=source, eligible=[c["definition_hash"] for c in eligible],
                  used_through_ms=int(data["ts"].max()) if len(data["ts"]) else None,
                  outcome_rows=int(np.isfinite(data["net"]).sum()), complete_signals=int(data["complete"].sum()),
                  calibration=experience_calibration(root, train, policy or pending[1], now),
                  adaptive_model_hash=adaptive[0] if adaptive else None,
                  made=made or time.strftime("%Y-%m-%d %H:%M", time.gmtime(now / 1000)))
    save(train / DRIFT, {"made": report.get("made"), **report.pop("drift", {})})   # for drift_watch --selector
    _b379_publish(train, report, previous=previous)
    return report


# B379 uses an independent research artifact and the existing B165 coordinator entry point.
# Existing B379 policies keep their original categories while the LightGBM champion expands.
B379_STRATEGIES = tuple(s for s in outcomes.rt.STRATEGIES if s not in outcomes.bt.model_entries.NAMES)
B379_CODES = tuple(s for s in ta.STRATEGIES if s in B379_STRATEGIES)
B379_COHORT_LIMIT = 8
B379_FEATURES = tuple(f for f in FEATURES if f not in ("tfm_15m_bps", "tfm_15m_width_bps"))
B379_COLUMNS = tuple(f for f in B379_FEATURES if f not in CATEGORICAL)
B379_LANES = ("unified_selector", "loss_guided")
B379_MAX_ROWS = 150_000
B379_MAX_UNIT_BYTES = 64 * 1024**2
B379_INSTALLED_SCHEMA = "ebc2358e066ee161aee2da975ed8177d113ab2aeee016fae3067e9fe520ee91d"
B379_INSTALLED_CODE = "5d843825fab661228b56d7110172da6b332581e0be656eae856c7292613a55d1"
B379_INSTALLED_DEPS = "e40b6d783134b7d3c3c477a918fad6033d569eb1b04c4f40b02e70d1c65107ad"
# Exact legacy dependencies with only the B277 no-plan producer correction.
B379_ABSTENTION_DEPS = "fd6b0d33ccc2d6a1d38b6dc5515a2d7d01f10f082f4cecfd7eadd28d700addcb"
B380_RANKED_DEPS = "1c75cbacb0a6686dd534b0694ae299f3c4a2001e11dc23ee87b94bb4a28a3401"
# The market-input release uses persisted outcome close times and fixed fallback costs.
B379_MARKET_INPUT_DEPS = "f8078cada6801eab74fde70ff3085dfcdbecc7502133c0e2969383f39322fd0a"
# Exact producer bytes with the Board H.6 and Dukascopy archive pins.
B379_BOARD_H6_GOLD_DEPS = "76b41bff39beb0ee862cbd2d19af99840523211a7b05813de4a7db3c1859de6c"
# The same dependencies with 07aa13e's stricter outcome publication and reader checks.
B379_VERIFIED_OUTCOME_DEPS = "83fd433969672aa4ba967990038b8461bea3ce06e375a05ca9372ec6e1433b9b"
# Exact producer bytes with B420 Compass exit evidence.
B379_COMPASS_EXIT_EVIDENCE_DEPS = "7eccad5d4da8b0c491e2b53b6a8fd63e5aee7d384823c33f84705d6594215f54"
# Exact legacy dependencies with the reviewed Compass producer inventory change.
B379_COMPASS_INVENTORY_DEPS = "12af13524ae7ff7cfd89b2d8bbbacd8f3b967ae8a3259d261e89f0209b0071b4"
# Exact inventory dependencies with the reviewed Compass fill reconciliation in risk.py.
B379_COMPASS_RISK_DEPS = "04dd39dd76619e9dd51fef25fdeabe28afa793df6e3c0ac0d2905ad7a4bc309f"
# Exact Compass integration dependencies verified at ac97c27.
B379_COMPASS_INTEGRATED_DEPS = "25a8ef51fdd87eef27c47c3f09b8005828bb61fa9c38bc722e39303dfbd103c6"
B380_RANKED_ADAPTIVE = "c960709293623cc8bbed494a08585b58b7096b0bcc97ad05c3f17c3a87118990"
B379_INSTALLED_ADAPTIVE = "70dfcb824ae5b94f7557cf70c465de5c5c1fc70b0f36ae8ef636b6c15b447d0d"
B380_FREE_CALENDAR_ADAPTIVE = "a342a0d1d0216f88baf81ab4b6e7e53234c15a66ec9555bc0e7d7a3cc6d67276"


def _b379_loss_proof_pins(train):
    section = read(train / "loss_tests.json").get("b379")
    proofs = section.get("findings") if isinstance(section, dict) else None
    pins = set()
    for finding in proofs if isinstance(proofs, list) else ():
        if not isinstance(finding, dict):
            continue
        test, look = finding.get("test") or {}, finding.get("look") or {}
        if not isinstance(test, dict) or not isinstance(look, dict):
            continue
        pin = (finding.get("pin"), test.get("ledger_id"), look.get("validation_manifest_sha256"), look.get("pairs_sha256"))
        lid = pin[1]
        if (finding.get("state") == "recorded" and test.get("verdict") == "proven"
                and _b379_sha(lid, 16) and (_b379_sha(pin[0], 16) or _b379_sha(pin[0]))
                and all(_b379_sha(pin[i]) for i in (2, 3))):
            pins.add(pin)
    return sorted(pins)


def _b379_legacy_dependencies(root):
    """Compatibility for the installed earlier policy, independent of the current source/fit keys."""
    from tools.frozen_round import code_root

    tree = code_root(root)
    try:
        pins = [[name, manifest.sha256(tree / name)] for name in (*EXECUTION, *SOURCES)
                if name != "tools/strategy_selector.py"]
    except (OSError, ValueError):
        return False
    return manifest.digest(pins) in (B379_INSTALLED_DEPS, B379_ABSTENTION_DEPS, B380_RANKED_DEPS,
                                     B379_MARKET_INPUT_DEPS, B379_BOARD_H6_GOLD_DEPS, B379_VERIFIED_OUTCOME_DEPS,
                                     B379_COMPASS_EXIT_EVIDENCE_DEPS, B379_COMPASS_INVENTORY_DEPS,
                                     B379_COMPASS_RISK_DEPS, B379_COMPASS_INTEGRATED_DEPS)


def _b379_champion_source(train, name, frozen):
    if not isinstance(name, str) or not name.startswith("champion-") or not name.endswith(".txt"):
        return None
    cid = name.removeprefix("champion-").removesuffix(".txt")
    if not _b379_sha(cid):
        return None
    path = train / "selector" / name
    meta = read(path.with_suffix(".json"))
    feats = meta.get("features")
    if (not isinstance(feats, list) or type(meta.get("split_ms")) is not int or not 0 < meta["split_ms"] <= frozen):
        return None
    core = [f for f in feats if f not in ta.OPTIONAL]
    if not ta.assist.one_model_inputs_match(core) or feats != core + [f for f in ta.OPTIONAL if f in feats]:
        return None
    try:
        text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
        return (text, feats) if "\r" not in text and manifest.digest([text, feats]) == cid else None
    except (OSError, ValueError):
        return None


def _b379_adaptive_source(train, digest, rule, now):
    if not _b379_sha(digest, 16):
        return None
    try:
        import adaptive_exit

        if manifest.sha256(Path(adaptive_exit.__file__)) not in (
                B379_INSTALLED_ADAPTIVE, B380_RANKED_ADAPTIVE, B380_FREE_CALENDAR_ADAPTIVE):
            return None
    except (OSError, ImportError):
        return None
    models = train.parent.parent / "models"
    pin = evidence._frozen(models).get(digest) or {}
    frozen = pin.get("freeze_time")
    archive = train / "selector" / ADAPTIVE_HOME / f"{digest}.json"
    if (pin.get("name") != "adaptive_exit.json" or type(frozen) is not int or not 0 < frozen <= now
            or evidence.file_hash(archive) != digest or evidence.set_aside(train, models, digest, now)):
        return None
    body = read(archive)
    cells = body.get("cells")
    if not isinstance(cells, dict) or any(not isinstance(v, str) or v not in VARIANTS for v in cells.values()):
        return None
    choices = set(cells.values())
    if ((not cells and set(body) != {"cells", "variants"}) or body.get("variants") != exit_recipes(choices)
            or rule not in VARIANTS):
        return None
    return frozen, body


def _policy_receipt(train, cid, policy):
    if not _b379_sha(cid) or not _b379_sha(policy.get("receipt"), 16):
        return False
    path = train / "selector" / f"policy-{cid}.json"
    definition = _policy_definition(policy)
    required = set(SELECTOR_FIELDS)
    if policy.get("kind") == COMBINED:
        required.update(("kind", "selector", "selector_receipt", "adaptive", "adaptive_path"))
    if not required <= definition.keys() or manifest.digest(read(path)) != cid or manifest.digest(definition) != cid:
        return False
    pin = evidence.frozen_of(train / "selector", path)
    return bool(pin and pin.get("name") == path.name and pin.get("code_hash") == policy["receipt"]
                and pin.get("freeze_time") == policy["freeze"])


def _policy_replacement(train, policy, verified, now):
    prior = (policy.get("prospective") or {}).get("prior")
    if prior is None:
        return True
    original = verified.get(prior)
    return bool(original and _policy_receipt(train, prior, original) and original["model"] == policy["model"]
                and _valid_replacement(_policy_definition(policy), original, _policy_definition(original), now))


def _policy_looks(ledger, cid, policy, now, window):
    frozen = policy["freeze"]
    try:
        look = _legacy_look(ledger, POLICY_LOOK, cid, policy["receipt"], frozen, "no trade", now, window)
        paired = (_legacy_look(ledger, POLICY_COMPARISON, cid, policy["receipt"], frozen, policy["champion"], now,
                               window) if policy.get("champion") else None)
    except ValueError:
        return False
    end = window[1]
    if look and paired and look["manifest_id"] != paired["manifest_id"]:
        return False
    complete = look and (paired or not policy.get("champion"))
    if policy.get("look") or policy.get("comparison"):
        if (not complete or policy.get("look") != look["id"]
                or policy.get("comparison") != (paired["id"] if paired else None)
                or policy.get("test_end") != end or policy.get("mean") != look["mean_bps"]):
            return False
    elif complete:
        # The ledger may already have the exact look if the policy receipt save was interrupted.
        policy.update(look=look["id"], test_end=end, mean=look["mean_bps"])
        if paired:
            policy["comparison"] = paired["id"]
    return True


def _b379_old_policy(train, models, cid, policy, ledger, now, *, parents=None):
    model = policy.get("model")
    frozen = policy.get("freeze")
    window = _look_window(policy, frozen)
    combined = policy.get("kind") == COMBINED
    if (policy.get("schema") != B379_INSTALLED_SCHEMA or policy.get("code") != B379_INSTALLED_CODE
            or window is None or frozen > now or not _b379_sha(cid)
            or not isinstance(model, str) or Path(model).name != model or not _b379_sha(policy.get("model_hash"))
            or not _policy_receipt(train, cid, policy) or not _policy_replacement(train, policy, parents or {}, now)):
        return False
    if combined:
        if not _b379_sha(policy.get("selector")):
            return False
        parent = (parents or {}).get(policy["selector"])
        if (not parent or parent["receipt"] != policy["selector_receipt"] or parent["model"] != model
                or parent["freeze"] > frozen or any(parent[k] != policy[k] for k in SELECTOR_FIELDS)):
            return False
        digest = policy.get("adaptive")
        if policy.get("adaptive_path") != f"logs/training/selector/{ADAPTIVE_HOME}/{digest}.json":
            return False
        adaptive = _b379_adaptive_source(train, digest, policy["rule"], now)
        if adaptive is None or adaptive[0] > frozen:
            return False
    elif policy.get("kind") or not _b379_champion_source(train, policy["champion"], frozen):
        return False
    try:
        if manifest.sha256(models / model) != policy["model_hash"]:
            return False
    except OSError:
        return False
    return _policy_looks(ledger, cid, policy, now, window)


def _b379_attempt(root, digest, table, now):
    status = read(root / "state" / "auto_train.json")
    attempt = status.get("measurement") or {}
    if not isinstance(attempt, dict):
        return None
    started = attempt.get("started_s")
    dispatch = attempt.get("dispatch_id")
    log_name = Path(status["log"]).name if isinstance(status.get("log"), str) else None
    if (status.get("state") != "running" or attempt.get("scope") != "full"
            or status.get("step") not in ("strategy selector, Training only",
                                          "strategy selector, Training only (a review: ADWIN saw drift)")
            or (status.get("resume") or {}).get("done", {}).get("cow replay") is not True
            or dispatch != status.get("dispatch_id") or type(started) not in (int, float)
            or started != status.get("started_s") or attempt.get("log_id") != log_name
            or not 0 < started <= now / 1000 or not _b379_sha(digest)):
        return None
    return {"attempt_id": f"{dispatch or log_name or 'manual'}:{started}", "started_s": started,
            "source_s": now / 1000, "table_published_s": table.stat().st_mtime, "input_sha256": digest}


def _b379_ledger_scope(train, table):
    receipt = manifest.newest(train, table)
    if receipt is None:
        raise ValueError("the joined decision table has no published B151 receipt")
    got = read(receipt)
    raw = got.get("tables", {}).get(table.name, {})
    stamp = table.stat()
    published = receipt.stat().st_mtime_ns
    if raw.get("size") != stamp.st_size or stamp.st_mtime_ns > published or not _b379_sha(raw.get("sha256")):
        raise ValueError("B151 has no exact raw decision table pin")
    enriched = table.with_name(table.name.removesuffix(".csv.gz") + "_tfm.csv.gz")
    candidates = (enriched, table) if got.get("table") == enriched.name else (table, enriched)
    for candidate in candidates:
        if not candidate.is_file():
            continue
        parquet = ta._fresh_parquet(candidate)
        if parquet is not None:
            pin = got["tables"].get(parquet.name, {})
            found = parquet.stat()
            if pin.get("size") == found.st_size and found.st_mtime_ns <= published and _b379_sha(pin.get("sha256")):
                return parquet, raw["sha256"], pin["sha256"]
    raise ValueError("the decision table lacks a current B151-pinned Parquet reader artifact")


def _b379_sha(value, digits=64):
    return isinstance(value, str) and len(value) == digits and all(n in "0123456789abcdef" for n in value)


def _b379_stamp(file):
    st = file.stat(follow_symlinks=False)
    if not file.is_file() or file.is_symlink() or getattr(st, "st_file_attributes", 0) & 0x400:
        raise ValueError("the pinned research artifact is not a regular file")
    return st.st_ino, st.st_size, st.st_mtime_ns


def _b379_qualified_spans(spans):
    return [(lo, hi) for lo, hi in spans
            if hi == holdout._ms(holdout._month(holdout._index(time.strftime("%Y-%m", time.gmtime(lo / 1000))) + 1))]


def _b379_identifiers(ids, spans):
    found = ids["strategy"].to_pylist()
    symbols = ids["symbol"].to_pylist()
    times = ids["decision_ms"].to_numpy()
    allowed = np.zeros(len(times), dtype=bool)
    for lo, hi in spans:
        allowed |= (times >= lo) & (times < hi)
    return found, symbols, times, np.flatnonzero(allowed)


def _b379_open_parquet(path, expected, stack):
    """Hash the exact descriptor that subsequent Arrow reads use."""
    from hashlib import file_digest
    from os import fstat

    before = _b379_stamp(path)
    stream = stack.enter_context(path.open("rb"))
    opened = fstat(stream.fileno())
    if (before != (opened.st_ino, opened.st_size, opened.st_mtime_ns)
            or file_digest(stream, "sha256").hexdigest() != expected or _b379_stamp(path) != before):
        raise ValueError("the consumed Parquet digest differs from its B151 pin")
    stream.seek(0)
    return stream, before


def _b379_read_decisions(path, reader, spans, seed, coins=None):
    """Scan only identity columns first, then project requested signal-time columns for the bounded cohort."""
    from collections import Counter

    import pyarrow.parquet as pq

    stream, stamp = reader
    if _b379_stamp(path) != stamp:
        raise ValueError("the verified decision artifact changed before it was read")
    stream.seek(0)
    with pq.ParquetFile(stream) as table:
        names = set(table.schema_arrow.names)
        present = [name for name in READ if name in names and name != "strategy"]
        if not set(B379_COLUMNS) <= names:
            raise ValueError("published table lacks the causal selector feature schema")
        if table.num_row_groups > 512:
            raise ValueError("decision artifact exceeds the bounded research reader")
        universe = Counter()
        groups = []
        for i in range(table.num_row_groups):
            ids = table.read_row_group(i, columns=["symbol", "strategy", "decision_ms"], use_threads=False)
            found, symbols, _, eligible = _b379_identifiers(ids, spans)
            observed = Counter(symbols[j] for j in eligible if found[j] in B379_STRATEGIES and symbols[j])
            if any(not coin.isascii() or not coin.isalnum() or len(coin) > 24 for coin in observed):
                raise ValueError("unapproved coin identity in the decision table")
            universe.update(observed)
            if observed:
                groups.append((i, set(observed)))
        if coins is None:
            chosen, count = [], 0
            for coin in sorted(universe, key=lambda name: (manifest.digest(["B379", seed, name]), name)):
                if count + universe[coin] <= B379_MAX_ROWS:
                    chosen.append(coin)
                    count += universe[coin]
                if len(chosen) == B379_COHORT_LIMIT:
                    break
            coins = tuple(chosen)
        elif not 0 < len(coins) <= B379_COHORT_LIMIT or len(set(coins)) != len(coins):
            raise ValueError("frozen coin cohort is malformed")
        coin_codes = {name: j for j, name in enumerate(coins)}
        rows, dates, types, coins = [], [], [], []
        size = 0
        for i, observed in groups:
            if not observed.intersection(coin_codes):
                continue
            ids = table.read_row_group(i, columns=["symbol", "strategy", "decision_ms"], use_threads=False)
            found, symbols, times, eligible = _b379_identifiers(ids, spans)
            idx = [j for j in eligible if symbols[j] in coin_codes and found[j] in B379_STRATEGIES]
            if not len(idx):
                continue
            size += len(idx)
            if size > B379_MAX_ROWS:
                raise ValueError("decision opportunities exceed the bounded research cohort")
            projected = table.read_row_group(i, columns=present, use_threads=False).take(idx)
            x = np.full((len(idx), len(READ)), np.nan, dtype=np.float32)
            for name in present:
                x[:, READ.index(name)] = projected[name].to_numpy()
            rows.append(x)
            dates.extend(times[idx])
            types.extend(B379_CODES.index(found[j]) for j in idx)
            coins.extend(coin_codes[symbols[j]] for j in idx)
    if _b379_stamp(path) != stamp:
        raise ValueError("the published decision artifact changed during the read")
    if not rows:
        raise ValueError("no named strategy signals in the eligible decision spans")
    return (np.concatenate(rows), np.asarray(dates), np.asarray(types), np.asarray(coins), names,
            tuple(coin_codes), len(universe), manifest.digest(sorted(universe)))


def _b379_exit_choices(variants, rule):
    from engine.core.config import EXIT_RULES

    # B277 ignores the ordinary exit recipe except max_hold_minutes. Today's variants
    # all inherit the same value from the producer's shared risk settings.
    holds = {over.get("max_hold_minutes", EXIT_RULES[base].get("max_hold_minutes"))
             for name, base, over in outcomes.variants() if name in variants}
    if rule not in variants or len(holds) != 1:
        raise ValueError("the published B277 hold policies do not have a single verified native recipe")
    hold = next(iter(holds))
    native = outcomes.bt.b275_strategies.NAMES
    return {name: ([{"name": f"{name} B277 native", "hold_min": hold, "outcome_variant": rule}]
                   if name in native else
                   [{"name": variant, "hold_min": None, "outcome_variant": variant} for variant in variants])
            for name in B379_STRATEGIES}


def _b379_exit_mask(data, variants, rule):
    choices = _b379_exit_choices(variants, rule)
    by_strategy = np.zeros((len(B379_CODES), len(variants)), dtype=bool)
    for name, exits in choices.items():
        by_strategy[B379_CODES.index(name), [variants.index(item["outcome_variant"]) for item in exits]] = True
    return by_strategy[data["strat"]]


def _b379_outcomes(root, spans, variants, lookup, net, ends, cal, coins, *, rule=None, fixed=None):
    """Read completed named coin/exit/month units through the existing outcome decoder and cost model."""
    train = root / "logs" / "training"
    index = outcomes.unit_index(train)
    used = []
    missing = 0
    unjoined = set()
    seen = np.zeros(net.shape, dtype=bool)
    at = 5 + len(outcomes.bt.OUTCOME)
    hold_col = 5 + outcomes.bt.OUTCOME.index("hold_min")
    months = {time.strftime("%Y-%m", time.gmtime(lo / 1000)) for lo, _ in spans}
    size = 0
    for coin in coins:
        for j, variant in enumerate(variants):
            folder = train / outcomes.HOME / coin / outcomes.slug(variant)
            for month in sorted(months):
                files = [f for f in outcomes.unit_files(train, folder, index, pattern=f"{month}_*.csv.gz")
                         if not outcomes.partial(f)]
                if not files:
                    missing += 1
                    continue
                if len(files) != 1:
                    raise ValueError("more than one published outcome unit for a named coin, exit and month")
                file = files[0]
                stamp = _b379_stamp(file)
                size += stamp[1]
                if size > B379_MAX_UNIT_BYTES:
                    raise ValueError("outcome units exceed the bounded research cohort")
                digest = manifest.sha256(file)
                for row in outcomes._unit_rows(file):
                    if rule is not None and variant != rule and row[0] in outcomes.bt.b275_strategies.NAMES:
                        continue
                    match = lookup.get((coin, row[0], row[2]))
                    if match is None:
                        if row[0] in B379_STRATEGIES:
                            unjoined.add((coin, row[0], row[2]))
                            if len(unjoined) > B379_MAX_ROWS:
                                raise ValueError("unjoined outcomes exceed the bounded decision tape")
                        continue
                    i, side = match
                    if seen[i, j] or row[1] != side:
                        raise ValueError("duplicate or mismatched side in the published outcome")
                    seen[i, j] = True
                    hold = row[hold_col]
                    if row[4] in outcomes.UNFINISHED or not math.isfinite(hold) or not 0 <= hold <= ta.GAP / 60_000:
                        continue
                    sim = outcomes.fs.costs_of(cal, coin, dict(zip(outcomes.fs.AT, row[at:])),
                                               row[1], row[3], outcomes.COST, stop=row[4] in outcomes.rs.STOPS)
                    if sim.get("skip_reason"):
                        continue
                    net[i, j] = sim["net_sim_bps"]
                    if fixed is not None:
                        fixed[i, j] = row[3]
                    ends[i, j] = row[-1]
                if _b379_stamp(file) != stamp:
                    raise ValueError("outcome unit changed during the read")
                used.append([file.relative_to(train).as_posix(), digest])
    return used, missing, np.asarray([ms for _, _, ms in sorted(unjoined)], dtype=np.int64)


def _b379_load(root, table, spans, variants, cal=None, coins=None, *, readers, keep_fixed=False):
    path, raw_pin, parquet_pin = _b379_ledger_scope(root / "logs" / "training", table)
    stack, opened = readers
    identity = path, parquet_pin
    if identity not in opened:
        opened[identity] = _b379_open_parquet(path, parquet_pin, stack)
    if cal is None:
        latest = outcomes.fs.load(root / "logs" / "training")
        cal = {name: latest[name] for name in (*COST_INPUTS, "fee_maker_bps") if name in latest}
    cost = manifest.digest(cal)
    x, ts, strat, coin, names, scope, universe_n, universe = _b379_read_decisions(
        path, opened[identity], spans, raw_pin, coins)
    ranked = outcomes.load_scope(root)
    if ranked is not None and (set(scope) - set(ranked["ranked"])):
        raise ValueError("the primary decision cohort requires coins outside the B341 exit-outcome scope")
    side = x[:, READ.index("side")]
    if not np.isin(side, (-1, 1)).all():
        raise ValueError("published decision sides are unavailable")
    lookup = {(scope[c], B379_CODES[s], int(t)): (i, int(side[i]))
              for i, (c, s, t) in enumerate(zip(coin, strat, ts))}
    if len(lookup) != len(ts):
        raise ValueError("duplicate signal identity in the decision table")
    net = np.full((len(ts), len(variants)), np.nan, dtype=np.float32)
    fixed = np.full_like(net, np.nan) if keep_fixed else None
    ends = np.zeros(net.shape, dtype=np.int64)
    rule = ta.rule_of(table)
    exit_choices = _b379_exit_choices(variants, rule)
    args = {"fixed": fixed} if keep_fixed else {}
    units, missing, unjoined = _b379_outcomes(root, spans, variants, lookup, net, ends, cal, scope, rule=rule, **args)
    allowed = _b379_exit_mask({"strat": strat}, variants, rule)
    last = np.where(allowed, ends, 0).max(axis=1)
    complete = allowed.any(axis=1) & np.all(~allowed | np.isfinite(net), axis=1)
    complete &= labels_in_spans(ts, last, spans)
    complete = simultaneous(coin, ts, complete, np.logical_and)
    group = np.asarray([0 if n.startswith("BTC") else 1 if n.startswith("ETH") else 2 for n in scope])[coin]
    return {"X": x, "ts": ts, "strat": strat, "coin": coin, "group": group, "net": net, "end": ends,
            "last_end": simultaneous(coin, ts, last, np.maximum), "complete": complete, "spans": spans,
            "columns": names, "raw_sha256": raw_pin, "parquet_sha256": parquet_pin,
            "cost_sha256": cost, "cost_calibration": cal,
            "missing_units": missing, "unjoined_ms": unjoined, "coins": scope,
            "universe_count": universe_n, "universe_sha256": universe, **({"fixed": fixed} if keep_fixed else {}),
            "data_sha256": manifest.digest([raw_pin, parquet_pin, units, cost, spans, exit_choices, scope, universe])}


def _b379_matrix(data, mask, variants, rule):
    rows, exits = np.nonzero(mask[:, None] & _b379_exit_mask(data, variants, rule))
    x = features(data, rows, exits, data["strat"][rows])
    return rows, exits, x[:, [FEATURES.index(name) for name in B379_FEATURES]]


def _b379_training_masks(data, cut):
    val_start = earlier(data["spans"], cut)
    ts, end, complete = data["ts"], data["last_end"], data["complete"]
    fit = complete & (ts < val_start) & (end < val_start - EMBARGO)
    val = complete & (ts >= val_start) & (ts < cut) & (end < cut - EMBARGO)
    return fit, val


def _b379_first_month(frozen):
    """The producer retains complete eligible months, so avoid an unscorable partial start."""
    ready = frozen + evidence.EMBARGO_MS
    month = time.strftime("%Y-%m", time.gmtime(ready / 1000))
    start = holdout._ms(month)
    return start if start == ready else holdout._ms(holdout._month(holdout._index(month) + 1))


def _b379_reference(path, train, data, now):
    meta = read(path.with_suffix(".json"))
    names = tuple(meta.get("strategies") or ())
    feats = tuple(meta.get("features") or ())
    if (not path.is_file() or not names or any(n not in ta.STRATEGIES for n in names)
            or len(set(names)) != len(names) or not ta.assist.one_model_inputs_match(feats)
            or not set(feats) - {"strategy", *ta.HIDDEN, *ta.assist.RETIRED_INPUTS} <= data["columns"]
            or type(meta.get("split_ms")) is not int or not 0 < meta["split_ms"] <= now):
        raise ValueError("the incumbent has no exact supported strategy, ordered input and split binding")
    text = path.read_text(encoding="utf-8")
    pin = manifest.digest([text, names, feats, meta["split_ms"]])
    copy = train / "selector" / f"b379-incumbent-{pin}.txt"
    _b379_store_model(copy, text)
    hash_ = manifest.sha256(copy)
    if manifest.digest([copy.read_text(encoding="utf-8"), names, feats, meta["split_ms"]]) != pin:
        raise ValueError("the immutable incumbent snapshot differs")
    return {"id": pin, "model": copy.name, "sha256": hash_, "strategies": names,
            "features": feats, "split_ms": meta["split_ms"]}


def _b379_store_model(path, text):
    from state import atomic_output

    raw = text.encode("utf-8")
    if not path.is_file():
        with atomic_output(path) as draft:
            draft.write_bytes(raw)
    if path.read_bytes() != raw:
        raise ValueError("the immutable model's canonical bytes differ")


def _b379_fit(root, train, data, variants, rule, limit, now, kind, source, reference, previous_fit=None, trial=1):
    from hashlib import sha256

    cut = min(now, data["spans"][-1][1])
    fit, val = _b379_training_masks(data, cut)
    if min(int(fit.sum()), int(val.sum())) < LEAST:
        raise ValueError("too few complete signal-time observations in the separated fit and validation windows")
    fit, val = sample_signals(data, fit), sample_signals(data, val)
    rows, exits, x = _b379_matrix(data, fit | val, variants, rule)
    exit_choices = _b379_exit_choices(variants, rule)
    weights = None
    receipt = {}
    if kind == "loss_guided":
        from tools import loss_tests

        if not callable(getattr(loss_tests, "loss_guidance", None)):
            raise ValueError("the matching B379 loss guidance reader is unavailable")
        guidance = loss_tests.loss_guidance(root, data_manifest=data["data_sha256"], fit_cutoff_ms=now,
                                           control_exit=rule, strategies=B379_STRATEGIES,
                                           exits=variants, features=B379_FEATURES)
        val_start = earlier(data["spans"], cut)
        checked = guidance.get("rules") or []
        prior = [finding for finding in checked if finding.get("validation_windows")
                 and max(hi for _, hi in finding["validation_windows"]) + evidence.EMBARGO_MS <= val_start]
        tested = (guidance.get("counts") or {}).get("tested")
        counters = {"tested": tested} if type(tested) is int and tested >= 0 else {}
        if checked and not prior:
            return None, {**counters,
                          "validated": len(checked), "weighted_fit_rows": 0,
                          "evidence_source": guidance.get("source")}, "waiting for a later disjoint fit validation window"
        guidance = {**guidance, "rules": prior}
        codes = loss_tests.loss_situations(data["X"][rows, READ.index("btc_30d_pct")],
                                          data["X"][rows, READ.index("btc_wild")],
                                          data["X"][rows, READ.index("side")])
        strategy_names = np.asarray(B379_CODES)[data["strat"][rows]]
        exit_names = np.where(np.isin(strategy_names, tuple(outcomes.bt.b275_strategies.NAMES)),
                              "b277_native", np.asarray(variants)[exits])
        weights = loss_tests.loss_weights(
            guidance, strategy_names=strategy_names, exit_names=exit_names,
            situation_codes=codes, columns=dict(zip(B379_FEATURES, x.T)), training_mask=fit[rows],
            opportunity_ids=rows, decision_ms=data["ts"][rows], label_end_ms=data["end"][rows, exits])
        if (weights.shape != rows.shape or not np.isin(weights, (1.0, 2.0)).all()
                or not (weights[~fit[rows]] == 1).all()):
            raise ValueError("loss guidance returned invalid or non-fit weights")
        weighted = int((weights[fit[rows]] != 1).sum())
        receipt = {**counters,
                   "validated": len(checked), "eligible_findings": len(prior),
                   "weighted_fit_rows": weighted, "guidance_sha256": manifest.digest(guidance)}
        if guidance.get("source"):
            receipt["evidence_source"] = guidance["source"]
        if not weighted:
            return None, receipt, guidance.get("reason") or "no validated loss finding matched earlier eligible fit rows"
        weights = weights[fit[rows]]
    params = {**ta.PARAMS, "num_threads": 1}
    y = data["net"][rows, exits]
    arrays = (x, y, data["ts"][rows], data["coin"][rows], fit[rows], val[rows])
    array_ids = [sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for value in arrays]
    weight_id = sha256(weights.tobytes()).hexdigest() if weights is not None else None
    outcome_source = manifest.sha256(Path(outcomes.__file__))
    fit_id = manifest.digest([array_ids, weight_id, B379_FEATURES, data["coins"], exit_choices,
                              rule, limit, params, data["cost_sha256"], outcome_source])
    if fit_id == previous_fit:
        return None, receipt, "waiting for materially new eligible fit inputs after the last frozen comparison"
    booster = ta.fit_booster(x, y, fit[rows], val[rows], B379_FEATURES, params,
                             weight=weights, categorical=CATEGORICAL)
    text = booster.model_to_string(num_iteration=booster.best_iteration)
    model_id = manifest.digest(text)
    model = train / "selector" / f"b379-{model_id}.txt"
    _b379_store_model(model, text)
    frozen = max(now, int(time.time() * 1000))
    start = _b379_first_month(frozen)
    data_id = data["data_sha256"]
    definition = {"kind": kind, "version": 1, "trial": trial, "fit_cutoff_ms": cut, "frozen_ms": frozen,
                  "window_ms": [start, start + PROSPECTIVE], "source": source, "fit_data_sha256": data_id,
                  "features": B379_FEATURES, "strategies": B379_STRATEGIES, "variants": variants,
                  "exit_choices": exit_choices, "coins": data["coins"], "fit_sha256": fit_id, "fit_universe_count": data["universe_count"],
                  "fit_universe_sha256": data["universe_sha256"], "rule": rule, "limit": limit, "params": params,
                  "cost_sha256": data["cost_sha256"], "cost_calibration": data["cost_calibration"],
                  "control": reference, "model": model.name,
                  "model_sha256": manifest.sha256(model), "loss": receipt,
                  "fit": int(fit.sum()), "validation": int(val.sum()),
                  "code_sha256": manifest.sha256(Path(__file__)), "outcome_source_sha256": outcome_source}
    return {**definition, "id": manifest.digest(definition)}, receipt, None


def _b379_model(train, name, sha):
    import lightgbm

    if Path(name).name != name or not name.startswith("b379-") or not name.endswith(".txt"):
        raise ValueError("unexpected frozen research model path")
    path = train / "selector" / name
    if manifest.sha256(path) != sha:
        raise ValueError("frozen model bytes differ")
    return lightgbm.Booster(model_file=str(path))


def _b379_common(data, control, model, eligible):
    supported = {B379_CODES.index(name): i for i, name in enumerate(control["strategies"])}
    common = eligible & np.isin(data["strat"], list(supported))
    feats = control["features"]
    expected = tuple(feats)
    if (tuple(model.feature_name()) != expected
            or not set(feats) - {"strategy", *ta.HIDDEN, *ta.assist.RETIRED_INPUTS} <= data["columns"]):
        raise ValueError("incumbent feature order or same-opportunity inputs differ on the frozen window")
    rows = np.flatnonzero(common)
    if not len(rows):
        return common, np.zeros(len(eligible), dtype=bool)
    x = np.full((len(rows), len(feats)), np.nan, dtype=np.float32)
    for j, name in enumerate(feats):
        if name == "strategy":
            x[:, j] = [supported[code] for code in data["strat"][rows]]
        elif name in READ:
            x[:, j] = data["X"][rows, READ.index(name)]
    pred = model.predict(x, num_threads=1)
    if not np.isfinite(pred).all():
        raise ValueError("incumbent forecast unavailable on matched eligible rows")
    picks = np.zeros(len(eligible), dtype=bool)
    picks[rows] = pred > 0
    return common, picks


def _b379_select(data, mask, variants, rule, model, limit):
    rows, exits, x = _b379_matrix(data, mask, variants, rule)
    if tuple(model.feature_name()) != B379_FEATURES:
        raise ValueError("research model features differ from the frozen fit")
    scores = model.predict(x, num_threads=1) if len(rows) else np.empty(0)
    if not np.isfinite(scores).all():
        raise ValueError("research predictions unavailable")
    return select(data, rows, exits, scores, 0.0, limit)


def _b379_group_result(data, mask, pick):
    t, c = data["ts"], data["coin"]
    width = len(data["coins"])
    key = t * width + c
    groups = np.unique(key[mask])
    amount = np.zeros(len(groups))
    rows, exits = pick
    amount[np.searchsorted(groups, key[rows])] = data["net"][rows, exits]
    return groups // width, amount


def _b379_held(train, data, policy, source):
    start, end = policy["window_ms"]
    mask = (data["ts"] >= start) & (data["ts"] < end)
    eligible = mask & data["complete"] & (data["last_end"] < end + evidence.EMBARGO_MS)
    control = policy["control"]
    variants, rule = policy["variants"], policy["rule"]
    exit_choices = _b379_exit_choices(variants, rule)
    coverage = {name: {"eligible": int((eligible & (data["strat"] == B379_CODES.index(name))).sum()),
                       "incumbent_supported": name in control["strategies"], "exits": exit_choices[name]}
                for name in B379_STRATEGIES}
    unjoined = data.get("unjoined_ms", np.empty(0, dtype=np.int64))
    accounting = {"candidates": int(mask.sum()), "excluded": int((mask & ~eligible).sum()),
                  "unjoined_outcomes": int(((unjoined >= start) & (unjoined < end)).sum()),
                  "missing_units": data.get("missing_units", 0)}
    if accounting["excluded"] or accounting["missing_units"] or accounting["unjoined_outcomes"]:
        return None, None, coverage, accounting
    model = _b379_model(train, policy["model"], policy["model_sha256"])
    incumbent = _b379_model(train, control["model"], control["sha256"])
    common, inc = _b379_common(data, control, incumbent, eligible)
    common_groups = simultaneous(data["coin"], data["ts"], common, np.logical_or) & eligible
    limit = policy["limit"]
    mine = _b379_select(data, common_groups, variants, rule, model, limit)
    rows = np.flatnonzero(inc)
    exits = np.full(len(rows), variants.index(policy["rule"]))
    accepted = executable.view(np.zeros(len(rows), dtype=np.int8), data["coin"][rows], data["ts"][rows],
                               data["end"][rows, exits], data["X"][rows, READ.index("raw_score")], limit)
    theirs = rows[accepted], exits[accepted]
    t, a = _b379_group_result(data, common_groups, mine)
    _, b = _b379_group_result(data, common_groups, theirs)
    all_picks = _b379_select(data, eligible, variants, rule, model, limit)
    for name in B379_STRATEGIES:
        coverage[name]["selected"] = int((data["strat"][all_picks[0]] == B379_CODES.index(name)).sum())
    accounting.update(opportunities=len(t), unsupported_only=int(len(_b379_group_result(
        data, eligible & ~common_groups, (np.empty(0, int), np.empty(0, int)))[0])),
        overlapping_signals=int(common_groups.sum()) - len(t),
        challenger_abstentions_or_limits=int(len(t) - len(mine[0])),
        incumbent_abstentions_or_limits=int(len(t) - len(theirs[0])))
    if min(len(mine[0]), len(theirs[0])) < LEAST or len(np.unique(t // evidence.WEEK_MS)) < evidence.WEEKS:
        return None, None, coverage, accounting
    delta = a - b
    chance = executable.judged(t, delta, "sim", arm_trades=[len(mine[0]), len(theirs[0])])
    line = evidence.line("B379 frozen common-scope comparison", policy["id"], chance,
                         code_hash=policy["code_sha256"], freeze_time=policy["frozen_ms"], data_window=[start, end],
                         post_freeze=True, cost_column="sim", manifest_id=source["input_sha256"],
                         months=evidence.months_of(t, delta), compared_to=control["id"], exploratory=True)
    p = chance.get("p")
    # Split the research family across arms and spend 1/(trial * (trial + 1)) over each arm's cycles.
    trial = policy["trial"]
    adjusted = min(1.0, len(B379_LANES) * trial * (trial + 1) * p) if p is not None else None
    result = {"opportunity_count": len(t), "window_ms": [start, end], "cost": "net_sim_bps",
              "challenger": {"id": policy["id"], "net_bps_per_opportunity": float(a.mean())},
              "incumbent": {"id": control["id"], "net_bps_per_opportunity": float(b.mean())},
              "delta_bps_per_opportunity": float(delta.mean()), "ledger_id": line["id"],
              "research_adjusted_p": adjusted, "evidence_state": "measured", "research_trial": trial,
              "evidence_reference": "B379 private comparison receipt",
              "scope": {"coins": policy["coins"], "fit_universe_count": policy["fit_universe_count"],
                        "final_universe_count": data["universe_count"], "shared_entries": control["strategies"],
                        "challenger_entries": B379_STRATEGIES, "exit_variants": variants,
                        "exit_choices": exit_choices, "unit": "coin and decision timestamp"}}
    return result, line, coverage, accounting


def _b379_audit(train, pinned):
    policy = pinned.get("policy") or {}
    cid = policy.get("id")
    if not _b379_sha(cid):
        return None
    final = read(train / "selector" / f"b379-review-{cid}.json")
    if final.get("policy") == policy and isinstance(final.get("terminal"), dict):
        return final
    return None


def _b379_publish(train, report, *, previous=None):
    """Carry the research projection through every B165 save, including non-round passes."""
    if previous is None:
        previous = read(train / STATUS)
    history = {}
    saved = previous.get("b379_history") or {}
    for kind in B379_LANES:
        pinned = read(train / "selector" / f"b379-{kind}.json")
        final = (_b379_audit(train, pinned) or {}).get("terminal")
        if kind not in report and kind in previous:
            report[kind] = previous[kind]
        terminal = {}
        for row in [*saved.get(kind, []), previous.get(kind), report.get(kind), final]:
            if (not row or row.get("kind") != kind or row.get("state") not in ("completed", "set_aside")
                    or not (row.get("source") or {}).get("attempt_id") or not row.get("candidates")):
                continue
            terminal.setdefault(row["candidates"][0]["id"], row)
        if terminal:
            history[kind] = sorted(terminal.values(), key=lambda row: row["made_s"], reverse=True)[:2]
    if history:
        report["b379_history"] = history
    save(train / STATUS, report)


def _full_outcome_publication(published, spans):
    months = published.get("window") or []
    return (0 < len(spans) == len(months) <= outcomes.MONTHS and months == sorted(months)
            and published.get("left_out") == [] and published.get("full") == list(outcomes.FULL)
            and published.get("variants") == [name for name, *_ in outcomes.variants()]
            and type(published.get("coins")) is int and published["coins"] > 0)


def _b379_published_months(published, now):
    months = published.get("window") or []
    if not isinstance(months, list) or not all(isinstance(month, str) for month in months):
        raise ValueError("the outcome producer's month receipt is invalid")
    spans = _b379_qualified_spans([
        (holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 1)))
        for month in sorted(set(months)) if holdout._month(holdout._index(month)) == month])
    spans = [(lo, hi) for lo, hi in spans if hi <= now]
    # The retention floor needs a full six months. Formal coverage needs only
    # the complete months intersecting the decision window and its outcome tail.
    retained = len(spans) == outcomes.MONTHS and _full_outcome_publication(published, spans)
    return spans, spans[0][0] if retained else None


def _b379_pin_valid(policy):
    start, end = policy["window_ms"]
    return (type(start) is int and type(end) is int and end == start + PROSPECTIVE
            and policy["cost_sha256"] == manifest.digest(policy["cost_calibration"])
            and manifest.digest({k: v for k, v in policy.items() if k != "id"}) == policy["id"])


def _b379_retire(policy, kind, now, reason):
    candidate = {"id": policy["id"], "frozen_ms": policy["frozen_ms"], "state": "set_aside"}
    return {"schema": 1, "kind": kind, "state": "set_aside", "made_s": now / 1000, "source": policy["source"],
            "reason": reason, "candidates": [candidate]}


def _b379_finish(train, path, policy, row, line):
    final = {"policy": policy, "terminal": row, "evidence_reference": line}
    audit = train / "selector" / f"b379-review-{policy['id']}.json"
    if audit.is_file():
        final = read(audit)
        if final.get("policy") != policy:
            raise ValueError("the immutable B379 review pin changed")
    else:
        save(audit, final)
    save(path, final)
    return final["terminal"]


def _b379_report(root, table, digest, now, b165):
    from contextlib import ExitStack

    with ExitStack() as stack:
        return _b379_report_open(root, table, digest, now, b165, readers=(stack, {}))


def _b379_report_open(root, table, digest, now, b165, *, readers):
    train = root / "logs" / "training"
    attempt = _b379_attempt(root, digest, table, now)
    report = {kind: {"schema": 1, "kind": kind, "state": "waiting", "made_s": now / 1000,
                     "reason": "waiting for bound automatic selector inputs"} for kind in B379_LANES}
    if attempt is None:
        return {}
    for row in report.values():
        row["source"] = attempt.copy()
    try:
        published = read(train / outcomes.STATUS)
        spans, floor = _b379_published_months(published, now)
        limit = b165.get("position_limit")
        rule = ta.rule_of(table)
        champion = root / "models" / f"lightgbm_all_{rule}.txt"
        variants = tuple(outcomes.TODAY)
        if type(limit) is not int or limit <= 0 or rule not in variants or not set(variants) <= set(VARIANTS):
            raise ValueError("waiting for verified shared controls and supported exit variants")
        exit_choices = _b379_exit_choices(variants, rule)
        receipt_sources = {"code_sha256": manifest.sha256(Path(__file__)),
                           "outcome_source_sha256": manifest.sha256(Path(outcomes.__file__))}
    except (OSError, ValueError, ImportError) as error:
        for row in report.values():
            row["reason"] = str(error)[:200]
        return report
    paths = {kind: train / "selector" / f"b379-{kind}.json" for kind in B379_LANES}
    existing = {}
    for kind, path in paths.items():
        pinned = read(path)
        audit = _b379_audit(train, pinned)
        if audit and not pinned.get("terminal"):
            save(path, audit)
            pinned = audit
        policy = pinned.get("policy")
        if policy and not pinned.get("terminal") and _b379_pin_valid(policy):
            if policy["rule"] != rule or policy["limit"] != limit:
                reason = "the verified current replay exit or shared position cap differs from the frozen comparison"
            elif tuple(policy["variants"]) != variants or policy.get("exit_choices") != exit_choices:
                reason = "the verified current strategy exit recipes differ from the frozen comparison"
            elif any(policy.get(key) != value for key, value in receipt_sources.items()):
                reason = "the frozen research comparison belongs to a different selector or outcome source"
            elif floor is not None and policy["window_ms"][0] < floor:
                reason = "the published full outcome retention boundary has passed the frozen decision window start"
            else:
                reason = None
            if reason:
                row = _b379_retire(policy, kind, now, reason)
                _b379_finish(train, path, policy, row, None)
                pinned = read(path)
                # Record the terminal receipt in this pass while both lanes release its reservation.
                report[kind] = pinned["terminal"]
        existing[kind] = pinned
    reserved = min((entry["policy"]["window_ms"][0] for entry in existing.values()
                    if entry.get("policy") and not entry.get("terminal")), default=now)
    train_spans = [(lo, hi) for lo, hi in spans if hi <= reserved]
    data = None
    for kind, row in report.items():
        path, pinned = paths[kind], existing[kind]
        if row["state"] == "set_aside":
            continue
        if not spans or published.get("left_out") != []:
            row["reason"] = "waiting for completed outcome months without missing units"
            continue
        row["exit_variants"] = {"approved": variants, "excluded_grid_count": len(set(VARIANTS) - set(variants)),
                                "excluded_scope": "B160, B241 and B313 experimental exit grids"}
        try:
            terminal = pinned.get("terminal")
            if (terminal and terminal.get("state") == "completed"
                    and (terminal.get("source") or {}).get("attempt_id") == attempt["attempt_id"]):
                report[kind] = terminal
                continue
            prior = pinned.get("policy")
            policy = None if terminal else prior
            history = (terminal or {}).get("candidates") or pinned.get("history") or []
            if not policy:
                if not train_spans:
                    row["reason"] = "waiting for complete fit months before the reserved prospective window"
                    continue
                if data is None:
                    data = _b379_load(root, table, train_spans, variants, readers=readers)
                source = {**attempt, "table_sha256": data["raw_sha256"], "parquet_sha256": data["parquet_sha256"],
                          "data_sha256": data["data_sha256"]}
                row["source"] = source
                eligible = data["complete"]
                keys = data["ts"] * len(data["coins"]) + data["coin"]
                row["counts"] = {"candidates": len(keys), "opportunities": int(len(np.unique(keys[eligible]))),
                                 "excluded": int((~eligible).sum())}
                row["coin_scope"] = {"coins": data["coins"], "eligible_universe_count": data["universe_count"],
                                     "eligible_universe_sha256": data["universe_sha256"]}
                row["coverage"] = {name: {"eligible": int((eligible & (data["strat"] == B379_CODES.index(name))).sum()),
                                           "exits": exit_choices[name]} for name in B379_STRATEGIES}
                reference = _b379_reference(champion, train, data, now)
                policy, receipt, reason = _b379_fit(root, train, data, variants, rule, limit, now, kind, source, reference,
                                                    previous_fit=prior.get("fit_sha256") if terminal else None,
                                                    trial=prior["trial"] + 1 if terminal else 1)
                row["counts"].update({k: v for k, v in receipt.items() if type(v) is int})
                if receipt.get("evidence_source"):
                    row["evidence_source"] = receipt["evidence_source"]
                if policy is None:
                    row["reason"] = reason
                    continue
                save(path, {"policy": policy, "history": history[:1]})
            candidate = {"id": policy["id"], "frozen_ms": policy["frozen_ms"], "state": "waiting"}
            row["candidates"] = [candidate, *history[:1]]
            row["reason"] = "waiting for the frozen decision window and its complete outcome tail"
            start, end = policy["window_ms"]
            if not _b379_pin_valid(policy) or any(policy.get(key) != value for key, value in receipt_sources.items()):
                raise ValueError("frozen research policy, costs or shared controls changed")
            if now < end + evidence.EMBARGO_MS or not covered(spans, start, end + evidence.EMBARGO_MS):
                continue
            final_spans = [(lo, hi) for lo, hi in spans if start < hi and lo < end + evidence.EMBARGO_MS]
            final_data = _b379_load(root, table, final_spans, variants, policy["cost_calibration"], tuple(policy["coins"]),
                                    readers=readers)
            source = {**attempt, "table_sha256": final_data["raw_sha256"], "parquet_sha256": final_data["parquet_sha256"],
                      "data_sha256": final_data["data_sha256"]}
            held, line, coverage, counts = _b379_held(train, final_data, policy, source)
            row["source"] = source
            row["coverage"] = coverage
            row["counts"] = {**{k: v for k, v in policy["loss"].items() if type(v) is int}, **counts}
            if policy["loss"].get("evidence_source"):
                row["evidence_source"] = policy["loss"]["evidence_source"]
            if held is None:
                row["reason"] = "waiting for a complete frozen common-scope window with sufficient matched outcomes"
                continue
            candidate["state"] = "completed"
            row.update(state="completed", reason="one frozen common-scope research comparison is recorded", held_out=held)
            report[kind] = _b379_finish(train, path, policy, row, line)
        except (OSError, ValueError, ImportError) as error:
            row.update(state="blocked", reason=str(error)[:200])
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--input-hash", help="the automatic round's B151 input receipt")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--candidate", nargs="+", help="run B165 admission for these B131 definition hashes")
    mode.add_argument("--refit", action="store_true", help="reconsider the selector between full rounds")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    table = outcomes.main_table(root / "logs" / "training")
    digest = (a.input_hash or signature(root, table)) if table is not None else None
    if not digest:
        print("Strategy selector (B165): no complete outcome store yet.", flush=True)
        return int(bool(a.refit or a.candidate))
    got = run(root, table, digest, int(time.time() * 1000), candidates=a.candidate, refit=a.refit)
    reason = got.get("skipped")
    if reason == "pending look":
        print("Strategy selector (B165): pending look.", flush=True)
        return PENDING_LOOK_EXIT
    if reason == "incomplete prospective outcomes":
        print("Strategy selector (B165): outcome join incomplete; no discovery evaluation ran.", flush=True)
        return PENDING_LOOK_EXIT
    if a.candidate:
        print(f"Strategy discovery (B165): {len(a.candidate)} candidate hashes checked.", flush=True)
        return 0
    if a.input_hash and not a.refit and argv is None:
        train = root / "logs" / "training"
        try:
            now = int(time.time() * 1000)
            if _b379_attempt(root, digest, table, now):
                got.update(_b379_report(root, table, digest, now, got))
                _b379_publish(train, got)
        except Exception as error:  # noqa: BLE001 - a research failure cannot change the successful B165 stage
            print(f"B379 research status unavailable: {type(error).__name__}.", flush=True)
    print(f"Strategy selector (B165): {got['outcome_rows']:,} outcomes, {len(got['folds'])} forward months, "
          f"Training policy: {got['policy_source']}.", flush=True)
    accounting = [("Selector", got["opportunity_accounting"])]
    paired = got["reports"].get("selector minus champion")
    if paired:
        accounting.append(("Selector vs champion", paired["opportunity_accounting"]))
    for label, record in accounting:
        for window in record["windows"]:
            start = time.strftime("%Y-%m-%d", time.gmtime(window["window_ms"][0] / 1000))
            print(f"{label} opportunities from {start}: {opportunity_text(window)}.", flush=True)
    print(f"Missed winners: {got['missed_winners']['said']}.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
