"""Allocate Demo entry opportunities using matured net returns in the same market situation."""

from __future__ import annotations

import math
from random import Random


EXPLORATION = 0.05
PRIOR_TRADES = 4
PRIOR_STD_BPS = 25.0


def cause_expectation(model, inputs, strategy, exit_variant):
    """Return expected realized net from fitted loss and win causes when available."""
    try:
        probabilities = model.predict_proba(inputs, strategy, exit_variant)
        if not probabilities:
            return None
        means = model.metadata["class_mean_net_bps"]
        expected = math.fsum(probability * means[cause] for cause, probability in probabilities.items())
    except Exception:  # noqa: BLE001  a broken auxiliary must not stop another Demo policy
        return None
    return expected if math.isfinite(expected) else None


def fit(rows):
    """The caller supplies the fit-only, settled B393 cohort. Store sufficient statistics per model and action."""
    models = {}
    for row in rows:
        value = row["net_bps"]
        if row.get("source") != "demo" or not math.isfinite(value):
            continue
        contexts = models.setdefault(row["selector_model"], {})
        strategies = contexts.setdefault(row["selector_situation"], {})
        exits = strategies.setdefault(row["strategy"], {})
        stats = exits.setdefault(row["exit_variant"], [0, 0.0, 0.0])
        stats[0] += 1
        stats[1] += value
        stats[2] += value * value
    return models


def rank(options, state, model, situation, seed):
    """Rank eligible (expected net bps, strategy, exit) options with a contextual Thompson draw.

    The named model's edge is the prior mean. Exposure and cost gates belong to the caller, which must
    be able to leave every choice untraded. A stable decision seed preserves the draw on retry.
    """
    options = sorted(option for option in options if math.isfinite(option[0]) and option[0] > 0)
    if len(options) < 2:
        return options
    rng = Random(seed)
    if rng.random() < EXPLORATION:
        rng.shuffle(options)
        return options
    context = state.get(model, {}).get(situation, {})

    def draw(option):
        prior, strategy, exit_variant = option
        n, total, squares = context.get(strategy, {}).get(exit_variant, (0, 0.0, 0.0))
        precision = n + PRIOR_TRADES
        mean = (total + PRIOR_TRADES * prior) / precision
        prior_squares = PRIOR_TRADES * (prior * prior + PRIOR_STD_BPS * PRIOR_STD_BPS)
        variance = max(0.0, (squares + prior_squares) / precision - mean * mean)
        return rng.gauss(mean, math.sqrt(variance / precision))

    return sorted(options, key=draw, reverse=True)
