"""Read mature, attributable B393 paper fills for fitting a Demo selector."""

from __future__ import annotations

import math
from pathlib import Path
import re

from engine.demo import compass_journal
from engine.decisions.assist import ONE_MODEL_INPUTS
from engine.demo import selector_observations
from engine.learning import evidence, paper_experiments
from engine.market.live_inputs import RENAMED


ACCOUNT_LABELS = {"lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost",
                  "extratrees": "ExtraTrees", "linear": "Linear", "blend": "Blend"}
FEATURES = frozenset((*ONE_MODEL_INPUTS, "btc_wild"))
FORECAST_FEATURES = ("tfm_15m_bps", "tfm_15m_width_bps")
FUNDING_RECEIPT_TIMES = ("as_of_ms", "available_ms", "known_ms", "observed_ms", "published_ms", "recorded_ms", "updated_ms")


def _time(value):
    return type(value) is int and value > 0


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _digest(value, digits):
    return isinstance(value, str) and len(value) == digits and re.fullmatch(r"[0-9a-f]+", value) is not None


def _identity(trade):
    model, mode = trade.get("selector_model"), trade.get("selector_mode")
    if not isinstance(model, str) or model not in ACCOUNT_LABELS or mode not in ("strict", "learn"):
        return None
    label = f"{ACCOUNT_LABELS[model]} selector {mode} fut 10x"
    account_id = paper_experiments.account_id({"name": label})
    version, candidate = trade.get("selector_model_version"), trade.get("selector_candidate")
    if (trade.get("account") != label or trade.get("experiment_id") != account_id
            or not _digest(version, 64) or not _digest(candidate, 20)):
        return None
    generation = trade.get("selector_generation")
    if generation is not None and not _digest(generation, 64):
        return None
    identity = {"model": version, "selector": candidate, "mode": mode, "recipe": "B393"}
    if generation is not None:
        identity["generation"] = generation
    policy = paper_experiments.definition_id(identity)
    if trade.get("policy_hash") != policy:
        return None
    return model, mode, version, candidate, policy, account_id


def _entry_snapshot(trade, decision, opened):
    signal = trade.get("inputs")
    if not isinstance(signal, dict) or signal.get("source") != "demo":
        return None
    inst, coin, strategy, side = (trade.get(k) for k in ("inst", "coin", "strategy", "side"))
    if (not isinstance(inst, str) or not isinstance(coin, str) or not re.fullmatch(r"[A-Z0-9]+", coin)
            or not re.fullmatch(rf"{coin}-[A-Z0-9_]+(?:_XPERP(?:-[0-9]+)?|-SWAP)", inst)
            or not isinstance(strategy, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", strategy)
            or side not in ("long", "short")):
        return None
    action = side.upper()
    signal_id = f"okx:{inst}:{decision}:{strategy}"
    market = RENAMED.get(coin, f"{coin}USDT")
    available = signal.get("available_ms")
    if (signal.get("coin") not in (coin, f"{coin}USDT", market) or signal.get("ts_ms") != decision
            or signal.get("inst_id") != inst or signal.get("strategy") != strategy or signal.get("action") != action
            or trade.get("signal_id") != signal_id or not _time(available) or not decision <= available <= opened):
        return None
    inputs = signal.get("inputs")
    if (not isinstance(inputs, dict) or not inputs.keys() <= FEATURES
            or not all(v is None or _finite(v) for v in inputs.values())
            or inputs.get("side") != (1 if side == "long" else -1)):
        return None
    forecast = signal.get("forecast_observation")
    if forecast is not None or any(inputs.get(name) is not None for name in FORECAST_FEATURES):
        if not isinstance(forecast, dict):
            return None
        issued, target = forecast.get("issued_ms"), forecast.get("target_ms")
        if (not _time(issued) or not _time(target) or not issued <= decision < target
                or not _digest(forecast.get("cache_sha256"), 64)):
            return None
        forecast = {k: forecast[k] for k in ("cache_sha256", "issued_ms", "target_ms")}
    return signal_id, market, inst, strategy, action, side, available, dict(inputs), forecast


def _funding(trade, cover, as_of):
    if not isinstance(cover, dict):
        return False
    lower, through, slots = (cover.get(k) for k in ("from_ms", "through_ms", "slots"))
    if not _time(lower) or not _time(through) or not lower <= through <= as_of:
        return False
    for field in FUNDING_RECEIPT_TIMES:
        if field in cover and (not _time(cover[field]) or not through <= cover[field] <= as_of):
            return False
    seen = trade.get("funding_settlements")
    if (not isinstance(slots, list) or not all(_time(t) and lower <= t <= through for t in slots)
            or not isinstance(seen, list) or not all(_time(t) for t in seen) or len(seen) != len(set(seen))):
        return False
    return paper_experiments.funding_proven(trade, {trade["inst"]: cover})


def funding_receipts(out, cutoff):
    receipts = {}
    for cover in paper_experiments.json_lines(out / selector_observations.FUNDING_FILE):
        ref, observed = cover.get("ref"), cover.get("observed_ms")
        if (isinstance(ref, str) and _time(observed) and observed <= cutoff
                and (ref not in receipts or observed < receipts[ref]["observed_ms"])):
            receipts[ref] = cover
    return receipts


def funding_cover(trade, ledger, receipts):
    inst = trade.get("inst")
    cover = receipts.get(trade.get("ref"))
    expected = inst, trade.get("opened_ms"), trade.get("closed_ms")
    if cover is not None and (cover.get("inst"), cover.get("from_ms"), cover.get("through_ms")) == expected:
        return cover
    return ledger.get(inst)


def _situation(inputs):
    # The adaptive module imports Training code, which can also use this reader.
    from engine.learning.adaptive_exit import situation

    trend, wild = inputs.get("btc_30d_pct"), inputs.get("btc_wild")
    return situation(trend * inputs["side"] if trend is not None else math.nan, wild if wild is not None else math.nan)


def _outcome(trade, side):
    net, notional, fees, funding = (trade.get(k) for k in ("net", "notional", "fees", "funding"))
    if not all(_finite(v) for v in (net, notional, fees, funding)) or notional <= 0 or fees > 0:
        return None
    net_bps, fees_bps, funding_bps = (10_000 * (v / notional) for v in (net, fees, funding))
    if not all(_finite(v) for v in (net_bps, fees_bps, funding_bps)):
        return None
    cost = trade.get("selector_live_cost_bps")
    if not _finite(cost) or cost < 0:
        cost = None
    entry, exit_price, qty = (trade.get(k) for k in ("entry", "exit", "qty"))
    gross_bps = None
    if all(v is not None for v in (entry, exit_price, qty)):
        if not all(_finite(v) and v > 0 for v in (entry, exit_price, qty)):
            return None
        gross = (1 if side == "long" else -1) * (exit_price - entry) * qty
        # keep_trades rounds realized net dollars to six decimal places.
        if not _finite(gross) or not math.isclose(net, gross + fees + funding, rel_tol=0.0, abs_tol=1e-6):
            return None
        gross_bps = 10_000 * (gross / notional)
        if not _finite(gross_bps):
            return None
    return {"net_usd": net, "net_bps": net_bps, "fees_bps": fees_bps, "funding_bps": funding_bps, "gross_bps": gross_bps,
            "selector_live_cost_bps": cost}


def _row(trade, ledger, receipts, fit_before):
    identity = _identity(trade)
    if identity is None or trade.get("mirror") or trade.get("twin_of") or trade.get("limit"):
        return None
    decision, opened, closed, processed, frozen = (trade.get(k) for k in
        ("decision_ms", "opened_ms", "closed_ms", "processed_ms", "selector_frozen_ms"))
    fill, delay = trade.get("fill_ms"), trade.get("fill_delay_ms")
    if (not all(_time(t) for t in (decision, opened, closed, processed, frozen))
            or not frozen <= decision <= opened < closed <= processed or decision % paper_experiments.MINUTE
            or not _time(fill) or fill != closed or type(delay) is not int or delay != opened - decision
            or opened - decision >= paper_experiments.MINUTE):
        return None
    matures = processed + evidence.EMBARGO_MS
    if matures >= fit_before:
        return None
    snapshot = _entry_snapshot(trade, decision, opened)
    if snapshot is None:
        return None
    signal_id, coin, inst, strategy, action, side, available, inputs, forecast = snapshot
    model, mode, version, candidate, policy, account_id = identity
    situation = _situation(inputs)
    ref = f"{account_id}:{decision}:{inst}"
    exit_id = trade.get("exit_variant")
    if (trade.get("ref") != ref or trade.get("selector_situation") != situation
            or not isinstance(exit_id, str) or not exit_id.strip() or exit_id != exit_id.strip()):
        return None
    cover = funding_cover(trade, ledger, receipts)
    if not _funding(trade, cover, fit_before):
        return None
    outcome = _outcome(trade, side)
    if outcome is None:
        return None
    outcome_available = max((matures, cover["through_ms"], *(cover.get(field, 0) for field in FUNDING_RECEIPT_TIMES)))
    if outcome_available >= fit_before:
        return None
    return {"source": "demo", "row_id": paper_experiments.definition_id({"recipe": "B393", "ref": ref}),
            "signal_id": signal_id, "coin": coin, "inst": inst, "strategy": strategy, "action": action, "side": side,
            "inputs": inputs, "forecast_observation": forecast, "decision_ms": decision, "available_ms": available,
            "opened_ms": opened, "closed_ms": closed, "processed_ms": processed, "matures_ms": matures,
            "outcome_available_ms": outcome_available,
            **outcome, "exit_variant": exit_id, "selector_model": model, "selector_mode": mode,
            "selector_model_version": version, "selector_candidate": candidate, "selector_frozen_ms": frozen,
            "selector_generation": trade.get("selector_generation"),
            "selector_expected_bps": trade["selector_expected_bps"] if _finite(trade.get("selector_expected_bps")) else None,
            "selector_observed_mfe_bps": trade["selector_observed_mfe_bps"] if _finite(trade.get("selector_observed_mfe_bps")) else None,
            "selector_situation": situation, "policy_hash": policy, "account": trade["account"], "experiment_id": account_id}


def read_rows(root, as_of_ms, *, safe_before_ms=None):
    """Return closed selector fills with labels mature strictly before both fit cutoffs."""
    if not _time(as_of_ms) or (safe_before_ms is not None and not _time(safe_before_ms)):
        raise ValueError("Demo fit cutoffs must be positive integer milliseconds")
    fit_before = min(as_of_ms, safe_before_ms) if safe_before_ms is not None else as_of_ms
    out = Path(root) / "logs" / "paper_lab"
    try:
        ledger = paper_experiments.read(out / "funding_settled.json", {})
    except (OSError, ValueError):
        ledger = {}
    if not isinstance(ledger, dict):
        ledger = {}
    found = {}
    try:
        receipts = funding_receipts(out, fit_before)
        for trade in compass_journal.read_trades(out):
            row = _row(trade, ledger, receipts, fit_before)
            if row is not None:
                row_id = row["row_id"]
                if found.setdefault(row_id, row) != row:
                    found[row_id] = None  # conflicting receipts cannot establish one outcome
    except OSError:
        return []
    return sorted((row for row in found.values() if row is not None), key=lambda row: (row["decision_ms"], row["row_id"]))
