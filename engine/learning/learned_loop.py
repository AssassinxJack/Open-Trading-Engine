"""B406 closed loop: each round learns from the champion's own Demo and Live results, and only a winner is promoted.

The exam block is never a training row. A live result below the training expectation asks the next round to refit.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from math import isfinite
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

REMOVED_KINDS = {"xgb", "cat", "ert", "lin", "blend", "arf", "nn", "ppo", "sac", "rppo",
                 "xgboost", "catboost", "extratrees", "linear"}
REMOVED_NAME_MARKS = ("xgboost", "xgb-", "catboost", "cat-", "extratrees", "ert-", "linear", "lin-",
                      "blend", "arf-", "forest")
REMOVED_STEPS = ("boosters", "blend", "forest", "agents", "agent", "rppo", "sac")
ROUND_STEPS = (
    "pull market months",
    "pull own demo and live results",
    "rebuild tables",
    "retrain entry",
    "retrain exit choice",
    "retrain exit timing",
    "champion test",
    "final exam",
    "promote winner",
    "rollout",
)
DRIFT_NAME = "drift_retrain.json"
SUMMARY_NAME = "learned.json"
MISTAKE_LATE = 4.0
MISTAKE_LOSS = 2.0


class ExitDataUnavailable(ValueError):
    """The candidate can paper trade its entry model while exit evidence grows."""


class Leak(ValueError):
    """A held-out exam minute was offered to the fit."""


def is_removed_model(account: Dict[str, Any]) -> bool:
    kind = str(account.get("model_kind") or account.get("kind") or account.get("selector_model") or "").lower()
    name = str(account.get("name") or "").lower()
    if kind in REMOVED_KINDS:
        return True
    return any(mark in name for mark in REMOVED_NAME_MARKS)


def retire_removed(account: Dict[str, Any]) -> bool:
    """Drain-only. Does not set the drawdown `retiring` flag, and does not close positions or cancel here."""
    if not is_removed_model(account):
        return False
    account["drain_only"] = True
    account.pop("retiring", None)
    account["retire_reason"] = "B406 drain: no new entries; open positions run out on their own exits"
    return True


def mistake_weight(row: Dict[str, Any]) -> float:
    """Up-weight the champion's own losses, and late exits most."""
    net = row.get("net_bps")
    if not isinstance(net, (int, float)):
        return 1.0
    if net < 0 and (row.get("late_exit") or row.get("stop_triggered")):
        return MISTAKE_LATE
    if net < 0:
        return MISTAKE_LOSS
    return 1.0


def _feedback_key(row: Dict[str, Any]) -> tuple:
    code = row.get("strategy", row.get("strategy_code", -1))
    try:
        code = int(code)
    except (TypeError, ValueError):
        code = -1
    return (int(row["decision_ms"]), str(row.get("coin") or ""), str(row.get("side") or ""),
            code, str(row.get("model_version") or ""))


def align_weights(decision_ms, strategy, fit_mask, feedback: Iterable[Dict[str, Any]],
                  coin=None, side=None, version=None) -> list:
    """One weight per fit row. The key is the decision, coin, side, strategy and model version.
    Missing own trades stay at 1."""
    table = {}
    for row in feedback:
        key = _feedback_key(row)
        table[key] = max(table.get(key, 1.0), mistake_weight(row))
    weights = []
    coins = list(coin) if coin is not None else None
    sides = list(side) if side is not None else None
    versions = list(version) if version is not None else None
    for i, (ms, code, keep) in enumerate(zip(decision_ms, strategy, fit_mask)):
        if not keep:
            continue
        key = (int(ms),
               "" if coins is None else str(coins[i] or ""),
               "" if sides is None else str(sides[i] or ""),
               int(code),
               "" if versions is None else str(versions[i] or ""))
        weights.append(table.get(key, 1.0))
    return weights


def drift_open(root: Path) -> bool:
    path = Path(root) / "logs" / "training" / DRIFT_NAME
    try:
        flag = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return flag.get("retrain") is True


def write_drift(root: Path, expected_bps: float, live_bps: float, *, pin=None) -> Dict[str, Any]:
    """Live below the training expectation sets the next-boundary refit. It does not change the model now."""
    state = "drift" if live_bps < expected_bps else "ok"
    body = {"schema": 1, "bundle": pin, "retrain": state == "drift", "state": state,
            "text": (f"Live {live_bps:+.1f} bps is below the trained {expected_bps:+.1f} bps"
                     if state == "drift" else f"Live {live_bps:+.1f} bps holds the trained {expected_bps:+.1f} bps"),
            "expected_bps": expected_bps, "live_bps": live_bps}
    write(Path(root) / "logs" / "training" / DRIFT_NAME, body)
    return body


ENTRY = "entry.txt"
CHOICE = "exit_choice.txt"
TIMING = "exit_timing.txt"
ARTIFACTS = (ENTRY, "entry.json", CHOICE, TIMING)
DEMO_MIN_CLOSED = 20


def read(path: Path) -> dict:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def write(path: Path, body: dict) -> None:
    from state import atomic_write

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(body, sort_keys=True, allow_nan=False))


def _digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def bundle_home(root: Path) -> Path:
    return Path(root) / "models" / "b406"


def bundle_path(root: Path, pin: str) -> Path:
    if not isinstance(pin, str) or re.fullmatch(r"[a-f0-9]{64}", pin) is None:
        raise ValueError("invalid LightGBM bundle digest")
    return bundle_home(root) / pin


def verify_bundle(root: Path, pin: str) -> dict:
    folder = bundle_path(root, pin)
    body = read(folder / "bundle.json")
    files = body.get("files") or {}
    expected = {"entry.txt", "entry.json"} if body.get("schema") == 2 and body.get("entry_only") is True else set(ARTIFACTS)
    if set(files) != expected or _digest(body) != pin:
        raise ValueError("missing or changed LightGBM bundle manifest")
    for name in files:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != files[name]:
            raise ValueError(f"changed LightGBM artifact: {name}")
    return body


def stage_bundle(root: Path, candidate: Path, choice: dict, timing: dict, used_through_ms: Optional[int] = None) -> str:
    """Freeze the available fitted artifacts without changing any active path."""
    import os
    from tempfile import TemporaryDirectory

    home = bundle_home(root)
    home.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="stage-", dir=home) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        (folder / ENTRY).write_bytes(candidate.read_bytes())
        (folder / "entry.json").write_bytes(candidate.with_suffix(".json").read_bytes())
        if choice is None and timing is None:
            body = {"schema": 2, "entry_only": True}
            names = (ENTRY, "entry.json")
        else:
            choice["booster"].save_model(str(folder / CHOICE))
            timing["booster"].save_model(str(folder / TIMING))
            body = {"schema": 1, "exits": list(choice["exits"]), "choice_train": choice["n_train"],
                    "choice_hold": choice["n_hold"], "timing_train": timing["n_train"], "timing_hold": timing["n_hold"]}
            if type(used_through_ms) is int:
                body["used_through_ms"] = used_through_ms
            names = ARTIFACTS
        body["files"] = {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}
        pin = _digest(body)
        final = bundle_path(root, pin)
        write(folder / "bundle.json", body)
        try:
            os.rename(folder, final)
        except OSError:
            if not final.is_dir():
                raise
    verify_bundle(root, pin)
    return pin


def load_bundle(root: Path, pin: str) -> dict:
    import lightgbm as lgb

    body = verify_bundle(root, pin)
    folder = bundle_path(root, pin)
    strategies = bundle_strategies(root, pin)
    if body.get("entry_only"):
        return {"pin": pin, "entry": lgb.Booster(model_file=str(folder / ENTRY)), "strategies": strategies,
                "choice": None, "timing": None}
    parts = {name: lgb.Booster(model_file=str(folder / name)) for name in (ENTRY, CHOICE, TIMING)}
    exits = tuple(body["exits"])
    choice, timing = parts[CHOICE], parts[TIMING]
    return {"pin": pin, "entry": parts[ENTRY], "strategies": strategies,
            "choice": {"booster": choice, "features": tuple(choice.feature_name()[:-1]), "exits": exits,
                       "codes": {name: k for k, name in enumerate(exits)}},
            "timing": {"booster": timing, "features": tuple(timing.feature_name())}}


def _exit_weeks_needed(exam: dict) -> int:
    """The rolling window asks for a trade in each of its 4 weeks. The older block path still asks for 8."""
    window = exam.get("window")
    from engine.learning import exam_window

    if isinstance(window, dict) and window.get("weeks") == exam_window.WEEKS:
        return exam_window.WEEKS
    return 8


def evidence(root: Path, pin: str) -> tuple:
    folder = bundle_path(root, pin)
    manifest = verify_bundle(root, pin)
    exam, demo = read(folder / "exam.json"), read(folder / "demo.json")
    passed = (not manifest.get("entry_only") and exam.get("bundle") == pin and exam.get("entry_sha256") == manifest["files"][ENTRY]
              and exam.get("verdict") == "passed" and exam.get("exit_verdict") == "passed"
              and type(exam.get("exit_trades")) is int and type(exam.get("timing_trades")) is int
              and 0 < exam["timing_trades"] <= exam["exit_trades"]
              and type(exam.get("exit_weeks")) is int and exam["exit_weeks"] >= _exit_weeks_needed(exam)
              and _positive_metrics(exam, "entry_metric", "choice_delta_bps", "timing_delta_bps"))
    accepted = (passed and demo.get("bundle") == pin and demo.get("exam_sha256") == _digest(exam)
                and demo.get("status") == "accepted"
                and demo.get("comparison") == demo_comparison(read(folder / "demo_matches.json"), pin)
                and _demo_passed(demo["comparison"]))
    return manifest, exam if passed else {}, demo if accepted else {}


def active_bundle(root: Path) -> str | None:
    pin = read(bundle_home(root) / "active.json").get("bundle")
    try:
        _, _exam, demo = evidence(root, pin)
    except (OSError, ValueError):
        return None
    pointer = read(bundle_home(root) / "active.json")
    return pin if (demo and pointer.get("exam_sha256") == _digest(_exam)
                   and pointer.get("demo_sha256") == _digest(demo)) else None


def promote_bundle(root: Path, pin: str) -> bool:
    """Activate the exact accepted bundle with one durable pointer replacement."""
    _, exam, demo = evidence(root, pin)
    if not (exam and demo):
        return False
    write(bundle_home(root) / "active.json", {"schema": 1, "bundle": pin, "exam_sha256": _digest(exam),
                                               "demo_sha256": _digest(demo)})
    return True


def pending_bundle(root: Path) -> str | None:
    pin = read(bundle_home(root) / "pending.json").get("bundle")
    try:
        _, exam, _ = evidence(root, pin)
    except (OSError, ValueError):
        return None
    return pin if exam else None


def model_strategies(meta_path):
    from engine.learning.train_all_strategies import STRATEGIES

    meta = read(meta_path)
    names = meta.get("trained_strategies", meta.get("strategies"))
    return tuple(name for name in STRATEGIES if isinstance(names, list) and name in names)


def bundle_strategies(root, pin):
    from engine.learning.train_all_strategies import STRATEGIES

    manifest = verify_bundle(root, pin)
    path = bundle_path(root, pin) / "entry.json"
    if manifest.get("schema") == 1 and "strategies" not in read(path):
        return STRATEGIES[:10]   # B406 bundles created before per-bundle strategy metadata
    return model_strategies(path)


def candidate_bundle(root):
    pin = read(bundle_home(root) / "candidate.json").get("bundle")
    try:
        verify_bundle(root, pin)
    except (OSError, ValueError):
        return None
    return pin


def publish_candidate(root, candidate, *, partial=False):
    """Publish a fit before comparison, with a durable identity for retries and the final exam."""
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    meta_path = candidate.with_suffix(".json")
    meta = read(meta_path)
    pin = meta.get("demo_bundle")
    if pin is None:
        try:
            pin = fit_staged(root, candidate)
        except ExitDataUnavailable:
            pin = stage_bundle(root, candidate, None, None)
    manifest = verify_bundle(root, pin)
    if manifest["files"][ENTRY] != digest:
        raise ValueError("the Demo candidate and staged entry differ")
    if meta.get("demo_bundle") != pin:
        write(meta_path, {**meta, "demo_bundle": pin})
    folder = bundle_path(root, pin)
    if not (folder / "comparison.json").exists():
        write(folder / "comparison.json", {"status": "ineligible" if partial else "waiting",
                                           "reason": "Incomplete replay" if partial else None})
    write(bundle_home(root) / "candidate.json", {"bundle": pin})
    return pin, not manifest.get("entry_only")


def try_publish_candidate(root, candidate, *, partial=False):
    """A failed paper publication leaves the fit available to the ordinary exam path."""
    try:
        return publish_candidate(root, candidate, partial=partial)
    except Exception as error:  # disk, artifact or library failure must leave the round running
        print(f"Demo candidate publication deferred ({type(error).__name__}): {error}", flush=True)
        return None, False


def record_candidate_comparison(root, pin, won, complete):
    write(bundle_path(root, pin) / "comparison.json", {
        "status": "won" if won else "lost",
        "reason": None if complete else "Exit models are waiting for mature data",
    })


MATCH_ARMS = ("entry", "choice", "combined")


def _positive_metrics(row, *keys):
    return all(type(row.get(key)) in (int, float) and isfinite(row[key]) and row[key] > 0 for key in keys)


def demo_comparison(body, pin):
    """Measure all three policies on the identical, fixed cohort of completed paper fills."""
    rows = body.get("trades")
    if (body.get("bundle") != pin or not isinstance(rows, list) or len(rows) != DEMO_MIN_CLOSED
            or any(not isinstance(row, dict) or not isinstance(row.get("id"), str) or type(row.get("opened_ms")) is not int
                   or any(type(row.get(key)) not in (int, float) or not isfinite(row[key]) for key in MATCH_ARMS)
                   for row in rows)
            or len({row["id"] for row in rows}) != len(rows)):
        return {}
    entry, choice, combined = (sum(row[key] for row in rows) / len(rows) for key in MATCH_ARMS)
    return {"matched": len(rows), "hold": sum(row.get("held") is True for row in rows),
            "close": sum(row.get("timed") is True for row in rows), "entry_bps": entry,
            "choice_delta_bps": choice - entry, "timing_delta_bps": combined - choice,
            "combined_bps": combined, "matches_sha256": _digest(body)}


def _demo_passed(comparison):
    return _positive_metrics(comparison, "matched", "hold", "close", "entry_bps", "choice_delta_bps", "timing_delta_bps")


def demo_matches(root, pin, accounts):
    path = bundle_path(root, pin) / "demo_matches.json"
    body = read(path)
    if body:
        return body
    rows = sorted((trade for a in accounts if a.get("b406_bundle") == pin
                   for trade in a.get("b406_trials", {}).values()),
                  key=lambda row: (row["opened_ms"], row["id"]))[:DEMO_MIN_CLOSED]
    if len(rows) != DEMO_MIN_CLOSED or any(not all(k in row for k in MATCH_ARMS) for row in rows):
        return {}
    keys = ("id", "opened_ms", "held", "timed", *MATCH_ARMS)
    body = {"bundle": pin, "trades": [{k: row[k] for k in keys if k in row} for row in rows]}
    if demo_comparison(body, pin):
        write(path, body)
    return body


def demo_progress(root, pin, accounts):
    book = [a for a in accounts if a.get("b406_bundle") == pin]
    if not book:
        return
    path = bundle_path(root, pin) / "paper.json"
    previous = read(path)
    active = [a for a in book if not any(a.get(k) for k in ("blown", "retiring", "drain_only"))]
    metrics = {"accounts": len(active), "closed": sum(a.get("trades", 0) for a in book),
               "open": sum(len(a.get("positions", ())) for a in book),
               "net": round(sum(a.get("realized", 0) for a in book), 2)}
    if metrics != previous:
        write(path, metrics)


def demo_receipt(root: Path, pin: str, accounts: list, now: int) -> None:
    folder = bundle_path(root, pin)
    _, exam, accepted = evidence(root, pin)
    previous = read(folder / "demo.json")
    if not exam or accepted or previous.get("exam_sha256") == _digest(exam):
        return
    comparison = demo_comparison(demo_matches(root, pin, accounts), pin)
    if not comparison:
        return
    write(folder / "demo.json", {"bundle": pin, "exam_sha256": _digest(exam),
                                  "status": "accepted" if _demo_passed(comparison) else "rejected",
                                  "observed_ms": now, "comparison": comparison})


def record_prefix(path: Path, trade: dict, inst: str, side: str, cutoff: int, row: dict) -> None:
    from engine.core.log_io import append_jsonl

    path.parent.mkdir(parents=True, exist_ok=True)
    inputs = {key[2:]: {"delta": value, "available_ms": cutoff} for key, value in row.items()
              if key.startswith("d_") and type(value) in (int, float) and isfinite(value)}
    with append_jsonl(path, sync=True) as fh:
        fh.write(json.dumps({"bundle": trade["bundle"], "account": trade["account"], "inst": inst, "side": side,
                             "entry_ms": trade["decision_ms"], "decision_ms": cutoff,
                             "profit_bps": row["profit_bps"], "inputs": inputs}, allow_nan=False) + "\n")


def trade_key(trade: dict, inst: str, side: str) -> tuple:
    return trade["bundle"], trade["account"], inst, side, trade["decision_ms"]


def _paper_results(root: Path):
    from engine.learning.paper_experiments import json_lines

    lab = root / "logs" / "paper_lab"
    for trade in json_lines(lab / "trades.jsonl"):
        pin = trade.get("b406_trade")
        if isinstance(pin, dict) and trade.get("account") == pin.get("account"):
            yield {**trade, "source": "paper"}


def _live_results(root: Path):
    from engine.learning.paper_experiments import json_lines

    live = root / "logs" / "live"
    indexed = {}
    for row in json_lines(live / "b406_positions.jsonl"):
        if isinstance(row.get("venue_key"), str):
            indexed[row["venue_key"]] = row
    for closed in read(live / "closed_trades.json").get("rows") or []:
        anchor = indexed.get(closed.get("key"))
        if (not anchor or not closed.get("by_bot") or not closed.get("fully_closed")
                or closed.get("inst_id") != anchor.get("inst") or closed.get("direction") != anchor.get("side")):
            continue
        yield {**anchor, "source": "live", "opened_ms": closed["open_ms"], "closed_ms": closed["close_ms"],
               "why": closed.get("exit_reason"), "entry": closed["entry_px"], "net": closed["net"],
               "notional": closed["entry_px"] * closed["size"] * anchor["contract_value"]}


def replay_exit(entry: float, side: str, plan: dict, bars: list, cost_bps: float) -> tuple:
    """Stop-before-target wick replay. Breakeven moves from the following candle."""
    sign = 1 if side == "long" else -1
    stop = entry * (1 - sign * plan["stop"])
    target, be = (entry * (1 + sign * plan[key]) for key in ("tp", "be"))
    duration = int(plan.get("hold_min") or 1440)
    for count, bar in enumerate(bars, 1):
        favorable, adverse = (bar["h"], bar["l"]) if sign > 0 else (bar["l"], bar["h"])
        if sign * (adverse - stop) <= 0:
            fill = bar["o"] if sign * (bar["o"] - stop) < 0 else stop
        elif sign * (favorable - target) >= 0:
            fill = target
        elif count >= duration:
            fill = bar["c"]
        else:
            if sign * (favorable - be) >= 0:
                stop = entry
            continue
        return sign * (fill / entry - 1) * 10_000 - cost_bps, bar["ts"] + 60_000
    raise ValueError("the candidate exit lacks a complete replay horizon")


def pull_feedback(root: Path, now: int | None = None) -> Dict[str, Any]:
    """Publish attributed feedback and both fitted-row inputs for the next round."""
    from collections import Counter, defaultdict
    from itertools import chain
    from engine.learning import exit_choice, holdout
    from engine.demo import fill_sim
    from engine.learning.paper_experiments import json_lines
    from engine.market import binance_candles

    now = int(time.time() * 1000) if now is None else now
    root = Path(root)
    train = root / "logs" / "training"
    expected, realized = [], []
    notes = Counter()
    choices, timing, feedback = [], [], []
    prefix = defaultdict(dict)
    for part in ("paper_lab", "live"):
        for bar in json_lines(root / "logs" / part / "b406_prefix.jsonl"):
            key = (bar.get("bundle"), bar.get("account"), bar.get("inst"), bar.get("side"), bar.get("entry_ms"))
            prefix[key][bar.get("decision_ms")] = bar
    seen, verified = set(), set()
    cal = fill_sim.load(train)
    active = active_bundle(root)
    for row in chain(_paper_results(root), _live_results(root)):
        stamp = row["b406_trade"]
        decision, opened, closed = stamp["decision_ms"], row["opened_ms"], row["closed_ms"]
        reason = row.get("why")
        notes["stop_triggered_seen"] += reason in ("stop", "stop_triggered")
        if (any(type(t) is not int for t in (decision, opened, closed)) or not decision <= opened < closed <= now):
            notes["maturity_or_embargo"] += 1
            continue
        pin = stamp["bundle"]
        if pin not in verified:
            try:
                if stamp.get("legacy"):
                    model = root / "models" / "lightgbm_all_auto_bodem.txt"
                    if hashlib.sha256(model.read_bytes()).hexdigest() != pin:
                        raise ValueError("the incumbent entry artifact changed")
                else:
                    verify_bundle(root, pin)
            except (OSError, ValueError):
                notes["unavailable_pin"] += 1
                continue
            verified.add(pin)
        inst, side = row["inst"], row["side"]
        key = trade_key(stamp, inst, side)
        if (row["source"], key) in seen or side not in ("long", "short"):
            continue
        seen.add((row["source"], key))
        net, notional, entry = row["net"], row["notional"], row["entry"]
        if not (type(net) in (int, float) and isfinite(net) and notional > 0 and entry > 0):
            continue
        net_bps = net / notional * 10_000
        bars = [v for k, v in sorted(prefix.get(key, {}).items()) if opened < k < closed]
        late = net_bps < 0 and any(b["profit_bps"] > 14 for b in bars)
        coin = inst.split("-")[0]
        item = {"decision_ms": decision, "model_version": pin, "coin": coin, "side": side,
                "strategy_code": stamp["strategy_code"], "net_bps": net_bps, "late_exit": late,
                "stop_triggered": reason in ("stop", "stop_triggered"), "source": row["source"],
                "closed_ms": closed}
        weight = mistake_weight(item)
        feedback.append(item)
        if bars:
            timing.append({**item, "bars": bars, "final_net_bps": net_bps, "trade_end_ms": closed,
                           "label_end_ms": closed, "exit_code": stamp["exit_code"], "weight": weight})
        if row["source"] == "live" and pin == active:
            expected.append(stamp["expected_bps"])
            realized.append(net_bps)
        start = (opened + 59_999) // 60_000 * 60_000
        horizon = int(stamp["base_plan"].get("hold_min") or 1440)
        end = start + horizon * 60_000
        if end > now:
            continue
        candles = binance_candles.load(root / "data" / "klines", coin + "USDT", "1m", start, end)
        if len(candles) != horizon or any(b["ts"] != start + k * 60_000 for k, b in enumerate(candles)):
            notes["missing_replay_tape"] += 1
            continue
        one_way = fill_sim.real_bps(cal, "stop", coin, side)[0]
        cost = 14.0 + max(0, one_way or 0)
        for exit_name in exit_choice.VARIANTS:
            plan = exit_choice.variant_plan(stamp["base_plan"], exit_name)
            result, exit_ms = replay_exit(entry, side, plan, candles, cost)
            choices.append({**stamp["features"], **item, "exit": exit_name, "weight": weight, "net_bps": result,
                            "trade_end_ms": max(exit_ms, closed), "label_end_ms": max(end, closed)})
    counts = dict(notes, choice=len(choices), timing=len(timing), attributed=len(feedback),
                  late_exit=sum(r["late_exit"] for r in feedback), stop_triggered=sum(r["stop_triggered"] for r in feedback))
    write(train / "b406_choice_rows.json", {"rows": choices, "counts": counts})
    write(train / "b406_timing_rows.json", {"trades": timing, "counts": counts})
    from collections import Counter
    versions = Counter(row["model_version"] for row in feedback)
    write(train / "own_feedback.json", {"rows": feedback, "counts": counts, "versions": dict(versions)})
    if len(realized) >= 20:
        write_drift(root, sum(expected) / len(expected), sum(realized) / len(realized), pin=active)
    else:
        write(train / DRIFT_NAME, {"state": "unknown", "retrain": False, "text": "Fewer than 20 attributed Live closes."})
    return counts


def _exit_row_kept(row: dict, before_ms: Optional[int] = None) -> bool:
    """A paper or live exit row may train only with a finished label, known before before_ms (the exam's border)."""
    from engine.learning import holdout

    decision, end = row.get("decision_ms"), row.get("label_end_ms")
    return (type(decision) is int and type(end) is int and holdout.label_allowed(decision, end)
            and (before_ms is None or end < before_ms))


def fit_staged(root: Path, candidate: Path, before_ms: Optional[int] = None) -> str:
    """before_ms: the exam that follows starts its weeks after this, so these exits may not have learned from later."""
    from engine.learning import exit_choice, exit_timing

    train = root / "logs" / "training"
    choices = [row for row in (read(train / "b406_choice_rows.json").get("rows") or []) if _exit_row_kept(row, before_ms)]
    trades = [row for row in (read(train / "b406_timing_rows.json").get("trades") or []) if _exit_row_kept(row, before_ms)]
    if not choices or not trades:
        raise ExitDataUnavailable("no mature, attributed exit rows")
    choice = exit_choice.fit(choices, (), exit_choice.VARIANTS)
    timing = exit_timing.fit(trades)
    ends = [row[key] for row in (*choices, *trades) for key in ("decision_ms", "label_end_ms") if type(row.get(key)) is int]
    return stage_bundle(root, candidate, choice, timing, max(ends) if ends else None)


def _exam_forecasts(cfg, cache, coin, closes, start, end, get_model):
    """Fill missing quarter-hours from the same closed series used by replay's TimesFM cache."""
    from engine.decisions import assist
    from engine.learning.add_timesfm import BATCH, M15, series_for

    context = int(cfg["context"])
    todo = [bucket for bucket in range(start // M15 * M15, end, M15) if (coin, bucket) not in cache]
    ready = [(bucket, series) for bucket in todo
             if len(series := series_for(*closes, bucket, context)) >= assist.MIN_CONTEXT]
    cache.update(dict.fromkeys((coin, bucket) for bucket in todo))
    if not ready:
        return
    model = get_model()
    if model is not None:
        for i in range(0, len(ready), BATCH):
            batch = ready[i:i + BATCH]
            answers = model.predict([series for _, series in batch])
            for (bucket, _), (close, lo, hi) in zip(batch, answers):
                cache[coin, bucket] = {"close": close, "lo": min(lo, close), "hi": max(hi, close)}


def exam_exits(root: Path, table: Path, pin: str, minimum: int, score_cut: float, window) -> dict:
    """Compare choice against the entry plan, then timing against choice on the same held-out trades.
    window is the rolling exam [start, end)."""
    from bisect import bisect_left
    from collections import defaultdict

    import numpy as np
    from engine.decisions import assist
    from engine.learning import add_timesfm, exit_choice, exit_timing, holdout, train_all_strategies as entry, train_entry_model
    from engine.market import binance_candles, extra_inputs, input_registry
    from engine.strategies import model_entries
    from engine.learning.train_all_strategies import STRATEGIES
    from engine.risk.risk import atr_from_candles

    models = load_bundle(root, pin)
    X_doc = entry.read(table, (*assist.ONE_MODEL_INPUTS, "net_sim_bps"), span=window)
    candle_from, candle_to = int(window[0]) - 2 * 86_400_000, int(window[1]) + 14 * 86_400_000
    matrix, _, times, strategies = entry.arrays(X_doc)
    columns = {name: j for j, name in enumerate(X_doc["inputs"])}
    scorer = models["entry"]
    x = entry.model_matrix(matrix, columns, scorer.feature_name())
    scores = scorer.predict(x, num_threads=1)
    domain = np.isin(strategies, [STRATEGIES.index(name) for name in models.get("strategies", STRATEGIES)])
    groups = defaultdict(list)
    for k in np.flatnonzero(domain & (scores > 0) & ~(matrix[:, columns["raw_score"]] < score_cut - 1e-6)):
        groups[X_doc["coin_names"][X_doc["coin"][k]]].append(k)
    total = sum(map(len, groups.values()))
    stride = max(1, total // max(400, int(minimum) * 2))
    deltas, net, choice_diff, timing_diff, weeks = [], [], [], [], set()
    coverage = defaultdict(int)
    timed = 0
    horizon = 1440
    data = root / "data"
    sources = {**input_registry.sources(data, extra_inputs), "macro": extra_inputs.macro(data),
               "market": (extra_inputs.etf_flows(data), extra_inputs.onchain(data)),
               "btc": extra_inputs.minute_closes(data / "klines", "BTCUSDT")}
    cfg = assist.models_cfg(train_entry_model.settings())["timesfm"]
    context = int(cfg["context"])
    forecast_cache = add_timesfm.read_cache(root / "logs" / "training" / f"timesfm_cache_{context}.csv")

    def get_model():
        if "model" not in tfm:
            try:
                tfm["model"] = assist.TimesFM(cfg)
            except (OSError, ImportError, assist.ModelUnavailable):
                tfm["model"] = None
        return tfm["model"]

    tfm = {}
    for coin, picks in groups.items():
        sources["funding"] = extra_inputs.funding(data, coin)
        closes = sources["btc"] if coin == "BTCUSDT" else extra_inputs.minute_closes(data / "klines", coin)

        def snapshot(cutoff, price):
            extra = {**extra_inputs.lookup(sources, cutoff), **input_registry.snapshot(sources, cutoff, extra_inputs)}
            bucket = cutoff // add_timesfm.M15 * add_timesfm.M15
            known = forecast_cache.get((coin, bucket)) if cutoff > bucket else None
            forecast = {**known, "made_ms": bucket, "target_ms": bucket + add_timesfm.M15} if known else None
            return input_registry.position_snapshot(extra, forecast, cutoff, price)

        bars = binance_candles.load(data / "klines", coin, "1m", candle_from, candle_to)
        stamps = [b["ts"] for b in bars]
        for k in sorted(picks, key=lambda k: (times[k], strategies[k]))[::stride]:
            ms = int(times[k])
            i = bisect_left(stamps, ms)
            future = bars[i:i + horizon]
            if (i < 25 * 60 or len(future) != horizon or future[0]["ts"] != ms
                    or future[-1]["ts"] != ms + (horizon - 1) * 60_000
                    or not all(b["ts"] == ms + j * 60_000 for j, b in enumerate(future))):
                continue
            minute = i - (ms // 60_000 % 60)
            hours = [bars[j:j + 60] for j in range(minute - 24 * 60, minute, 60)]
            if any(not block or block[-1]["ts"] - block[0]["ts"] != 59 * 60_000 for block in hours):
                continue
            atr = atr_from_candles([[block[0]["ts"], block[0]["o"], max(b["h"] for b in block),
                                     min(b["l"] for b in block), block[-1]["c"], 0, 0, 0, "1"]
                                    for block in reversed(hours)], 14)
            opening = future[0]["o"]
            if not atr or not opening > 0:
                continue
            from config import EXIT_RULES
            rule = EXIT_RULES["atr_1u"]
            sign = matrix[k, columns["side"]]
            if sign not in (-1, 1):
                continue
            side = "long" if sign > 0 else "short"
            features = dict(zip(X_doc["inputs"], matrix[k].tolist()))
            base = {"stop": min(rule["atr_init_mult"] * atr / opening, 0.06),
                    "tp": rule["atr_take_profit_mult"] * atr / opening,
                    "be": rule["atr_breakeven_mult"] * atr / opening, "hold_min": horizon}
            strategy = STRATEGIES[int(strategies[k])]
            if strategy in model_entries.NAMES:
                stamp = (ms - model_entries.M1) // model_entries.BLOCK * model_entries.BLOCK
                warm = bisect_left(stamps, min(stamp - (model_entries.LENGTH + 1) * model_entries.BLOCK,
                                             ms - 25 * model_entries.HOUR))
                prefix = bars[warm:i]
                hours, _ = model_entries._complete_hours(prefix)
                action = model_entries.LONG if sign > 0 else model_entries.SHORT
                signal = model_entries.latest(prefix[-model_entries.TF:], hours, ms, (strategy,), action).get(strategy)
                if signal is None or signal["action"] != action:
                    continue
                base = signal["exit"]
            chosen = exit_choice.choose(models["choice"], features)
            frozen = exit_choice.variant_plan(base, chosen)
            baseline, _ = replay_exit(opening, side, base, future, 14)
            target, ending = replay_exit(opening, side, frozen, future, 14)
            result = target
            _exam_forecasts(cfg, forecast_cache, coin, closes, ms, ending, get_model)
            pos = {"opened_ms": ms, "entry": opening, "side": side, "strategy_code": int(strategies[k]),
                   "exit_code": models["choice"]["codes"][chosen],
                   "entry_inputs": snapshot(ms, bars[i - 1]["c"])}
            features_before_exit = [exit_timing.prefix(
                pos, bar, bar["ts"] + 60_000, snapshot(bar["ts"] + 60_000, bar["c"]))
                for bar in future if bar["ts"] + 60_000 < ending]
            for key in {key[2:] for row in features_before_exit for key in row if key.startswith("d_")}:
                coverage[key] += 1
            if features_before_exit:
                timing = models["timing"]
                arr = np.asarray([[row.get(key, np.nan) for key in timing["features"]]
                                  for row in features_before_exit], dtype=np.float32)
                close_at = np.flatnonzero(timing["booster"].predict(arr, num_threads=1) < 0)
                if len(close_at):
                    timed += 1
                    result = features_before_exit[close_at[0]]["profit_bps"] - 14
            choice_diff.append(target - baseline)
            timing_diff.append(result - target)
            deltas.append(result - baseline)
            net.append(result)
            from engine.learning import exam_window

            week = (ms - int(window[0])) // exam_window.WEEK_MS
            if 0 <= week < exam_window.WEEKS:
                weeks.add(week)
    from engine.learning import exam_window

    need_weeks = exam_window.WEEKS
    passes = (len(net) >= minimum and len(weeks) >= need_weeks and sum(net) > 0
              and sum(choice_diff) > 0 and sum(timing_diff) > 0)
    return {"exit_verdict": "passed" if passes else "failed", "exit_trades": len(net), "exit_weeks": len(weeks),
            "exit_mean_bps": sum(net) / len(net) if net else None,
            "choice_delta_bps": sum(choice_diff) / len(net) if net else None,
            "timing_delta_bps": sum(timing_diff) / len(net) if net else None,
            "timing_trades": timed, "timing_input_trades": dict(coverage),
            "combined_delta_bps": sum(deltas) / len(net) if net else None}
