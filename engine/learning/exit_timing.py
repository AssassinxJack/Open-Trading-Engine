"""B406 part C: an in-position LightGBM that may only close early or keep holding.

At each closed bar it predicts the rest of the trade after costs. A negative rest closes the trade. A positive
rest holds. The hard exchange stop is never removed, widened or moved away, and size is never raised.
"""
from __future__ import annotations

from math import isfinite

from typing import Any, Dict, Iterable, Optional, Sequence

LABELS = ("rest_bps", "final_net_bps", "mfe", "mae", "mfe_bps", "mae_bps", "mfe_final", "mae_final",
          "result", "duration", "recovery", "hold_min")
FEATURES = ("profit_bps", "held_bars", "strategy_code", "exit_code")


class ExitSafetyError(ValueError):
    """The in-position model asked for something other than hold or an early close."""


class LookAhead(ValueError):
    pass


def check_features(feature_names: Sequence[str]) -> None:
    banned = [name for name in feature_names if name in LABELS or name.startswith("final_")]
    if banned:
        raise LookAhead(f"labels are not inputs: {', '.join(banned)}")


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value)


def propose(expected_rest_bps: float, cost_bps: float = 0.0) -> Dict[str, str]:
    """Close only when the expected rest is negative after costs. Otherwise hold. No stop and no size."""
    if _finite(expected_rest_bps) and expected_rest_bps + cost_bps < 0:
        return {"action": "close", "reason": "expected rest negative after costs"}
    return {"action": "hold", "reason": "expected rest covers costs"}


def guard(position: Dict[str, Any], proposal: Dict[str, Any]) -> Dict[str, Any]:
    """Accept only hold or close. Refuse a missing stop, a wider stop, or a larger size."""
    if not isinstance(proposal, dict) or set(proposal) - {"action", "reason"} or proposal.get("action") not in ("hold", "close"):
        raise ExitSafetyError("in-position model may only hold or close early")
    stop = position.get("stop_px", position.get("stop"))
    size = position.get("sz", position.get("qty", position.get("size")))
    if not (_finite(stop) and stop > 0):
        raise ExitSafetyError("the hard stop stays; it cannot be removed")
    return {"action": proposal["action"], "reason": proposal.get("reason") or "", "stop_px": stop, "size": size}


def _wider(side: str, current: float, new: float) -> bool:
    if side in ("long", "LONG"):
        return new < current
    return new > current


def clamp_live_stop(position: Dict[str, Any], px: float, sz: float) -> tuple:
    """Does not move a trigger or change the protective quantity. A missing stored stop is left for the normal repair."""
    if px is None:
        px = position.get("stop_px", position.get("stop"))
    return px, sz


def live_order(position: Dict[str, Any], proposal: Dict[str, Any], *, picked: str, account: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Hold emits no order. Close is reduce-only for the held quantity. Never edits the protective order.
    Acts only when this account is the one the owner put on Live."""
    name = str(account.get("name") or account.get("id") or "")
    if not picked or name != picked:
        return None
    decided = guard(position, proposal)
    if decided["action"] != "close":
        return None
    qty = position.get("sz", position.get("qty"))
    if not _finite(qty) or float(qty) <= 0:
        return None
    side = "sell" if str(position.get("side")) in ("long", "LONG") else "buy"
    return {"reduce_only": True, "sz": float(qty), "side": side, "inst_id": position.get("inst")}


def apply_demo(position: Dict[str, Any], proposal: Dict[str, Any]) -> Dict[str, Any]:
    """Demo's decision for one bar. Does not change the position's stop or size."""
    decided = guard(position, proposal)
    if decided["stop_px"] != position.get("stop_px", position.get("stop")):
        raise ExitSafetyError("the hard stop moved")
    if decided["size"] != position.get("sz", position.get("qty", position.get("size"))):
        raise ExitSafetyError("size changed")
    return decided


def apply_live(position: Dict[str, Any], proposal: Dict[str, Any]) -> Dict[str, Any]:
    """Live's decision for one bar. The returned stop and size are the ones already on the position."""
    return apply_demo(position, proposal)


def dispatch_live(risk: Any, position: Dict[str, Any], proposal: Dict[str, Any], *, picked: Any,
                  account: Dict[str, Any]) -> Dict[str, Any]:
    """Bind the decision to the verified pick, persisted position and current venue remainder."""
    held = {"action": "hold", "sent": False}
    if not isinstance(picked, dict):
        return held
    binding = {key: picked.get(key) for key in ("name", "policy_id", "variant_id", "b406_bundle")}
    if not all(binding.values()) or any(account.get(key) != val for key, val in binding.items()):
        return held
    try:
        if guard(position, proposal)["action"] != "close":
            return held
    except ExitSafetyError:
        return held
    with risk._lock:
        current = risk.state.get("risk_position") or {}
        pinned = (current.get("exit_overrides") or {}).get("b406_pick")
        stop = risk.state.get("stop") or {}
        iid = risk.inst.inst_id
        if (pinned != binding or current.get("inst_id") != iid or position.get("inst") != iid
                or current.get("opened_ms") != position.get("opened_ms") or current.get("unseen")
                or risk.state.get("pending_entry") or not stop.get("confirmed") or not stop.get("algo_id")):
            return held
        live = risk.fetch_position()
        if (not live or live["side"] != current.get("side") or live["side"] != position.get("side")
                or live["sz"] != position.get("sz") or not live["sz"] > 0):
            return held
        # A confirmed id in the local book may have fired or disappeared. Let ordinary risk recover it.
        side = "sell" if live["side"] == "long" else "buy"
        algos = risk.fetch_our_stops()
        if not any(row.get("algoId") == stop["algo_id"] and row.get("side") == side
                   and float(row.get("sz") or 0) >= live["sz"] for row in algos):
            return held
        result = risk._close_remaining(live, reason="exit timing")
        return {"action": "close", "sent": result["action"] in ("close_sent", "dry_run_close"), "result": result}


def prefix(position: dict, bar: dict, cutoff: int, inputs: dict) -> dict:
    """Feature vector from a closed minute and the inputs available at its end."""
    from engine.market.input_registry import changes

    opened = position["opened_ms"]
    if type(bar.get("ts")) is not int or bar["ts"] + 60_000 != cutoff or bar["ts"] < opened:
        return {}
    entry, mark = position.get("entry_px", position.get("entry")), bar.get("c")
    if not (_finite(entry) and entry > 0 and _finite(mark) and mark > 0):
        return {}
    delta = changes(position.get("entry_inputs") or {}, inputs)
    return {"profit_bps": (mark / entry - 1) * (10_000 if position["side"] == "long" else -10_000),
            "held_bars": (cutoff - opened) / 60_000,
            "strategy_code": position.get("strategy_code"), "exit_code": position.get("exit_code"),
            **{f"d_{key}": value for key, value in delta.items()}}


def samples(trades: Iterable[Dict[str, Any]], exam: Iterable[int] = ()) -> list:
    """Use only the closed-bar prefix and the availability of its recorded inputs."""
    from engine.market.input_registry import REGISTRY

    blocked = set(exam)
    out = []
    for trade in trades:
        final, opened = trade.get("final_net_bps"), trade.get("decision_ms")
        if type(opened) is not int or not _finite(final) or opened in blocked:
            continue
        end, label = trade.get("trade_end_ms"), trade.get("label_end_ms")
        if (end is not None or label is not None) and (type(end) is not int or type(label) is not int
                or not opened < end <= label):
            continue
        for bar in trade.get("bars") or []:
            ms = bar.get("decision_ms")
            if (type(ms) is not int or ms <= opened or ms in blocked
                    or ms % 60_000 or not _finite(bar.get("profit_bps")) or bar.get("future") or bar.get("same_bar")):
                continue
            as_of = trade.get("as_of_ms")
            available = bar.get("available_ms", ms)
            if (type(available) is not int or available > ms or (as_of is not None
                    and (type(as_of) is not int or ms > as_of)) or (type(end) is int and ms >= end)):
                continue
            row = {"profit_bps": bar["profit_bps"], "held_bars": (ms - opened) / 60_000,
                   "strategy_code": trade.get("strategy_code"), "exit_code": trade.get("exit_code")}
            updates = bar.get("inputs") or {}
            for spec in REGISTRY:
                item = updates.get(spec.name)
                if (spec.live and isinstance(item, dict) and type(item.get("available_ms")) is int
                        and item["available_ms"] <= ms and _finite(item.get("delta"))):
                    row[f"d_{spec.name}"] = item["delta"]
            row.update(rest_bps=float(final) - bar["profit_bps"], decision_ms=ms, trade_start_ms=opened,
                       trade_end_ms=end, label_end_ms=label, weight=trade.get("weight", 1))
            out.append(row)
    return out


def fit(trades: Iterable[Dict[str, Any]], exam: Iterable[int] = (), rounds: int = 20) -> Dict[str, Any]:
    """Fit on replayed bars with a time split. The label column is not an input."""
    import lightgbm as lgb
    import numpy as np
    from engine.learning.exit_choice import split_rows
    from engine.market.input_registry import REGISTRY

    rows = samples(trades, exam)
    train, hold = split_rows(rows)
    if len(train) < 4 or not hold:
        from engine.learning.learned_loop import ExitDataUnavailable

        raise ExitDataUnavailable("too few separated in-position bars")
    names = [*FEATURES, *(f"d_{spec.name}" for spec in REGISTRY if spec.live)]

    def matrix(part):
        return (np.asarray([[row.get(name) if _finite(row.get(name)) else np.nan for name in names] for row in part],
                           dtype=np.float32),
                np.asarray([row["rest_bps"] for row in part], dtype=np.float32))

    x, y = matrix(train)
    booster = lgb.train(
        {"objective": "regression", "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 1,
         "verbose": -1, "seed": 7, "deterministic": True, "num_threads": 1},
        lgb.Dataset(x, y, weight=[row["weight"] for row in train], feature_name=names),
        num_boost_round=rounds,
    )
    return {"booster": booster, "features": names, "n_train": len(train), "n_rows": len(rows), "n_hold": len(hold)}


def predict_rest(model: Dict[str, Any], features: Dict[str, Any]) -> float:
    import numpy as np
    row = [float(features[name]) if _finite(features.get(name)) else np.nan for name in model["features"]]
    return float(model["booster"].predict(np.asarray([row], dtype=np.float32), num_threads=1)[0])


def decide(model: Dict[str, Any], features: Dict[str, Any], cost_bps: float = 0.0) -> Dict[str, str]:
    return propose(predict_rest(model, features), cost_bps)
