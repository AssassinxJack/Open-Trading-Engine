"""B135's matched comparison of frozen entry recipes for Training."""

import math
from operator import index

import numpy as np

from tools import bootstrap, evidence, executable

FIELDS = ("decision_ms", "exit_ms", "coin", "score", "net_bps")
SCREENING_TRADES = 100


def later_start(frozen_ms):
    """Earliest decision timestamp for a frozen recipe's later sample."""
    return index(frozen_ms) + max(evidence.EMBARGO_MS, 14 * evidence.DAY_MS)


def _arm(labels, start_ms, decision_end_ms, end_ms, cap):
    rows = {}
    for label in labels:
        decision, exit_ms, coin, score, net = (
            tuple(label[field] for field in FIELDS) if isinstance(label, dict) else label
        )
        decision, exit_ms = index(decision), index(exit_ms)
        if not (start_ms <= decision <= decision_end_ms and decision < exit_ms <= end_ms):
            raise ValueError("each label must open inside the decision window and close inside the declared window")
        if not isinstance(coin, str) or not coin or not math.isfinite(score) or not math.isfinite(net):
            raise ValueError("each label needs a coin, finite score and finite net bps")
        key = (decision, coin)
        if key in rows:
            raise ValueError("duplicate coin and decision time in one arm")
        rows[key] = (exit_ms, float(score), float(net))

    if not rows:
        return rows, {}
    keys = sorted(rows)  # Coin order breaks ties between equal scores at the same time.
    decision, coin = zip(*keys)
    exits, scores, net = zip(*(rows[key] for key in keys))
    ts = np.asarray(decision, dtype=np.int64)
    keep = executable.view(np.zeros_like(ts), np.asarray(coin), ts, np.asarray(exits, dtype=np.int64),
                           np.asarray(scores), cap)
    return rows, {key: value for key, value, taken in zip(keys, net, keep) if taken}


def _mean(values):
    return float(values.mean()) if len(values) else None


def _trade_stats(trades, midpoint):
    ts = np.asarray([t for t, _ in trades], dtype=np.int64)
    net = np.asarray(list(trades.values()), dtype=float)
    return {"trades": len(net), "total_bps": float(net.sum()), "mean_bps": _mean(net),
            "first_half_mean_bps": _mean(net[ts < midpoint]), "second_half_mean_bps": _mean(net[ts >= midpoint]),
            "active_weeks": len(np.unique(ts // evidence.WEEK_MS)), **bootstrap.risk_scores(ts, net)}


def _blocks(ts, fixed, candidate, size):
    starts, groups = np.unique(ts // size * size, return_inverse=True)
    return [{"start_ms": int(start), "opportunities": int(n), "control_bps": float(a),
             "candidate_bps": float(b), "delta_bps": float(b - a)}
            for start, n, a, b in zip(starts, np.bincount(groups), np.bincount(groups, fixed),
                                       np.bincount(groups, candidate))]


def _drawdown(blocks, field):
    balance = peak = drawdown = 0.0
    for block in blocks:
        balance += block[field]
        peak = max(peak, balance)
        drawdown = max(drawdown, peak - balance)
    return drawdown


def _weekly_range(weekly, field):
    stats = bootstrap.chance([week["start_ms"] for week in weekly], [week[field] for week in weekly],
                             drawdown=False, block_days=7)
    return [stats["low"], stats["high"]]


def compare(control, candidate, start_ms, end_ms, cap, status_kind="screening", *, decision_end_ms=None):
    """Compare two arms already filtered by the same frozen score cut and market universe.

    Rows are dicts or tuples in FIELDS order, with simulated costs in net_bps and no leverage. The closed
    window must be ordered. Set decision_end_ms before end_ms to reserve a label-only tail.
    The caller must enforce later_start(frozen_ms) for a later window.
    Trade means exclude abstentions. Matched totals and drawdowns sum decision-time bps in UTC days and
    fixed 7-day blocks, starting at zero. Weekly ranges resample whole matched blocks without correction.
    Known calibration means there is enough later coverage to describe the frozen cut's observed performance.
    """
    start_ms, end_ms, cap = index(start_ms), index(end_ms), index(cap)
    decision_end_ms = end_ms if decision_end_ms is None else index(decision_end_ms)
    if not start_ms <= decision_end_ms <= end_ms or cap < 0 or status_kind not in ("screening", "later"):
        raise ValueError("expected an ordered window, nonnegative cap and screening or later status kind")

    fixed_rows, fixed_taken = _arm(control, start_ms, decision_end_ms, end_ms, cap)
    candidate_rows, candidate_taken = _arm(candidate, start_ms, decision_end_ms, end_ms, cap)
    keys = sorted(fixed_rows.keys() | candidate_rows.keys())
    ts = np.asarray([t for t, _ in keys], dtype=np.int64)
    fixed = np.asarray([fixed_taken.get(key, 0.0) for key in keys])
    chosen = np.asarray([candidate_taken.get(key, 0.0) for key in keys])
    daily = _blocks(ts, fixed, chosen, evidence.DAY_MS)
    weekly = _blocks(ts, fixed, chosen, evidence.WEEK_MS)

    midpoint = (start_ms + decision_end_ms + 1) // 2
    arms = {"control": _trade_stats(fixed_taken, midpoint), "candidate": _trade_stats(candidate_taken, midpoint),
            "no_trade": _trade_stats({}, midpoint)}
    for name in ("control", "candidate"):
        arms[name]["daily_drawdown_bps"] = _drawdown(daily, f"{name}_bps")
        arms[name]["weekly_drawdown_bps"] = _drawdown(weekly, f"{name}_bps")
    arms["no_trade"].update(daily_drawdown_bps=0.0, weekly_drawdown_bps=0.0)

    against_control = against_zero = None
    if min(arms["control"]["trades"], arms["candidate"]["trades"]) < SCREENING_TRADES:
        status, reason = "insufficient", f"each arm needs {SCREENING_TRADES} executable trades"
    elif min(arms["control"]["active_weeks"], arms["candidate"]["active_weeks"]) < evidence.WEEKS:
        status, reason = "insufficient", f"each arm needs trades in {evidence.WEEKS} distinct 7-day blocks"
    else:
        against_control = _weekly_range(weekly, "delta_bps")
        against_zero = _weekly_range(weekly, "candidate_bps")
        status, reason = "inconclusive", "matched results await formal evidence"
        if against_zero[1] < 0:
            status, reason = "rejected", "the 7-day range is below no-trade"
        elif against_control[1] < 0:
            status, reason = "rejected", "the 7-day range is below the fixed control"

    delta = chosen - fixed
    return {"start_ms": start_ms, "end_ms": end_ms, "decision_end_ms": decision_end_ms,
            "midpoint_ms": midpoint, "cap": cap,
            "status_kind": status_kind, "status": status, "reason": reason,
            "calibration": "known" if status_kind == "later" and status != "insufficient" else "awaiting",
            "opportunities": len(keys), **arms, "daily": daily, "weekly": weekly,
            "matched": {"total_delta_bps": float(delta.sum()), "mean_delta_bps_per_opportunity": _mean(delta),
                        "daily_drawdown_bps": _drawdown(daily, "delta_bps"),
                        "weekly_drawdown_bps": _drawdown(weekly, "delta_bps"),
                        "vs_control_weekly_range_bps": against_control, "vs_no_trade_weekly_range_bps": against_zero}}
