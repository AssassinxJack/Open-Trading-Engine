"""LightGBM fitting for the round selector."""

from engine.learning.compass_backend import resolve_backend
from engine.learning.train_all_strategies import LEAST, PARAMS, TooFewEligible, fit_booster

_LAST = None, None, {}


def labelled(row, roster, codes, deadline_ms, holdout_windows):
    """One settled action label as (identity, inputs, net), or None when the fit may not learn from it."""
    from engine.decisions import round_decision as decision
    from engine.learning.paired_exits import outcome_status

    opportunity = row["opportunity"]
    ms = opportunity["decision_ms"]
    if outcome_status(row, ms, deadline_ms, holdout_windows) != "eligible":
        return None
    action = row["strategy"], row["settings_id"]
    code = codes.get((*action, row["exit_variant"]))
    if code is None:
        return None
    global _LAST
    if _LAST[0] is not opportunity or _LAST[1] is not roster:   # an opportunity's rows follow each other
        _LAST = opportunity, roster, decision.signal_context(opportunity, roster) or {}
    signals = _LAST[2]
    if action not in signals or decision.accepts_settings(roster[action], signals[action]) is not True:
        return None
    market, _ = decision.market_context(opportunity)
    vector = decision.action_vector(signals[action], market, row["exit_variant"], code)
    if vector is None:
        return None
    return (ms, opportunity["opportunity_id"], code), vector, row["net_bps"]


def fit_round_booster(rows, *, cutoff_ms, validation_start_ms, roster, codes, holdout_windows=(),
                      device="cpu", allow_cpu_fallback=False):
    """Fit one LightGBM on settled action labels, purged at both boundaries. A round itself fits with fit_history.fit."""
    backend = resolve_backend(device, allow_cpu_fallback)
    import numpy as np

    from engine.decisions import round_decision as decision

    if not 0 < validation_start_ms < cutoff_ms:
        raise ValueError("the chronological validation boundary must precede the round cutoff")
    if set(codes.values()) != set(range(len(codes))):
        raise ValueError("invalid round action codes")
    prepared = {}
    for row in rows:
        ms = row["opportunity"]["decision_ms"]
        if type(ms) is not int:
            raise ValueError("invalid round decision timestamp")
        fit = ms < validation_start_ms
        got = labelled(row, roster, codes, validation_start_ms if fit else cutoff_ms, holdout_windows)
        if got is None:
            continue
        identity, vector, net = got
        receipt = fit, tuple(None if np.isnan(v) else v for v in vector), net
        if identity in prepared and prepared[identity] != receipt:
            raise ValueError("conflicting labels for a round opportunity and action")
        prepared[identity] = receipt
    order = sorted(prepared)
    training = [prepared[identity] for identity in order]
    fit = np.asarray([fit for fit, _, _ in training], dtype=bool)
    if min(int(fit.sum()), int((~fit).sum())) < LEAST:
        raise TooFewEligible("too few chronologically settled round labels for fit and validation")
    x = np.asarray([vector for _, vector, _ in training], dtype=np.float32)
    y = np.asarray([net for _, _, net in training], dtype=np.float64)
    booster = fit_booster(x, y, fit, ~fit, inputs=decision.FEATURES,
                          params=PARAMS, categorical=("round_action",), backend=backend)
    counts = {"fit_rows": int(fit.sum()), "validation_rows": int((~fit).sum()), "backend": backend.provenance}
    return booster, counts
