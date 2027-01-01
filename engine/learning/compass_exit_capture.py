"""Capture independently witnessed native Demo exit paths for offline replay."""
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import re
from uuid import uuid4

from engine.learning import compass_exit_store as store
from engine.learning.compass_exit_path import build_sample
from engine.learning.compass_native_path import HOUR, hour_check
from engine.strategies import new_rules

MAX_QUOTES = 300_000  # 241,920 observations over fourteen days at five seconds.
MAX_BYTES = 32_000_000
LEGACY_MAX_BYTES = 512_000
DIRECTORY = "round_exit_store"
WAIT_MS = 14 * 86_400_000
STATE = "round_exit_paths"
RECEIPTS = "compass_exit_receipts"
ENTRY_FIELDS = ("ref", "inst", "strategy", "side", "opened_ms", "entry", "qty", "notional",
                "fee_in", "fee_out", "b277", "base_risk", "milk", "mirror", "twin", "basket",
                "be_done", "coin", "round_native_plan", "round_exit_plan", "base_atr", "best", "be",
                "decision_ms", "round_decision_id", "round_settings_id", "round_model_version",
                "round_bar_cutoff_ms", "policy_hash", "exit_variant")
CLOSE_FIELDS = ("exit", "net", "fill_ms", "processed_ms", "trigger_ms", "exit_source", "why")
HOURLY = {"squeeze", "meanrev_trend", "mtf_momentum", "funding_div"}
UNSUPPORTED = frozenset(new_rules.TRADED)   # hour_check knows only HOURLY's exits, so their Demo trades leave no exit evidence yet
MAX_HOUR_CHECKS = 337


def _encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _plan(position):
    return position.get("round_exit_plan") or position.get("round_native_plan")


def bind(account, receipt_dir):
    """Bind the account to the caller's explicitly selected evidence directory."""
    account[DIRECTORY] = str(receipt_dir)


def receipt_digest(receipt_dir, experiment_id, trade_ref):
    return store.lookup(receipt_dir, experiment_id, trade_ref)


def _horizon(entry):
    deadline = _plan(entry)["deadline_ms"]
    # An untimed plan gets an evidence boundary, never a time-exit rule.
    return deadline if deadline is not None else entry["opened_ms"] + WAIT_MS


def _ema_coverage_pending(path):
    entry = path["entry"]
    terminal = path.get("terminal_ms")
    step = {"ema": 60_000, "ema5": 300_000}.get(entry["strategy"])
    return (step and terminal and not path.get("ema")
            and terminal // step * step > max(entry["opened_ms"], path.get("ema_through_ms", 0)))


def _next_hour(path):
    checks = path.get("hour_checks")
    return (checks[-1]["boundary_ms"] if checks else path["entry"]["opened_ms"] // HOUR * HOUR) + HOUR


def hour_pending(path):
    entry = path["entry"]
    if path.get("invalid") or entry.get("round_exit_plan") or entry["strategy"] not in HOURLY:
        return False
    terminal = path.get("terminal_ms")
    return not terminal or (path["last"][0] == terminal and _next_hour(path) <= terminal)


def active_instruments(account):
    return {path["entry"]["inst"] for path in account.get(STATE, {}).values()
            if not path.get("invalid")
            and (not path.get("terminal_ms") or _ema_coverage_pending(path) or hour_pending(path))}


def funding_requests(account):
    requests = {}
    for path in account.get(STATE, {}).values():
        if not path.get("invalid"):
            entry = path["entry"]
            inst, opened = entry["inst"], entry["opened_ms"]
            requests[inst] = min(opened, requests.get(inst, opened))
    return requests


def record_funding(account, inst, slot_ms, cash_per_signed_coin):
    """Apply a verified settlement to every applicable path, including closed controls."""
    for path in account.get(STATE, {}).values():
        entry = path["entry"]
        if (path.get("invalid") or entry["inst"] != inst
                or not entry["opened_ms"] < slot_ms <= path.get("terminal_ms", _horizon(entry) + 90_000)):
            continue
        cash = cash_per_signed_coin * entry["qty"] * (1 if entry["side"] == "long" else -1)
        if not isfinite(cash) or not isclose(path["cash"].setdefault(str(slot_ms), cash), cash, rel_tol=1e-12):
            path["invalid"] = True


def begin(account, position, tick_size, stop_slippage_bps):
    """Freeze replay inputs on the first observation of a native hold."""
    plan = _plan(position)
    if (not plan or not position.get("round_exit_regime")
            or position.get("basket") or not tick_size
            or plan["deadline_ms"] is None and not position.get("round_exit_plan")
            or position["strategy"] == "cmom" and not position.get("round_exit_plan")
            or position.get("checked_ms", position["opened_ms"]) > position["opened_ms"]):
        return
    paths = account.setdefault(STATE, {})
    ref = position["ref"]
    if ref not in paths:
        if DIRECTORY not in account:
            raise ValueError("exit capture requires a bound evidence directory")
        paths[ref] = json.loads(_encode({
            "entry": {key: position[key] for key in ENTRY_FIELDS if key in position},
            "regime": position["round_exit_regime"], "tick_size": tick_size,
            "stop_slippage_bps": stop_slippage_bps, "path_id": uuid4().hex, "cash": {},
        }))


def tracked_ema(account, inst):
    """Yield the held and early-closed EMA entries still awaiting a terminal observation."""
    for path in account.get(STATE, {}).values():
        entry = path["entry"]
        if (not path.get("invalid") and not path.get("ema") and entry["inst"] == inst
                and entry["strategy"] in ("ema", "ema5")):
            yield entry


def _observe(path, managed, stamp, quote, rows):
    if path.get("invalid") or path.get("terminal_ms"):
        return
    previous, previous_stamp = (path["last"][:2] if "last" in path
                                else (path["entry"]["opened_ms"],) * 2)
    if managed == previous and "last" not in path:
        return
    row = [managed, stamp, list(quote)] if quote else None
    if row is not None and row == path.get("last"):
        return
    if (row is None or not previous < managed <= previous + 90_000
            or not previous_stamp <= stamp <= managed <= stamp + 10_000
            or path.get("count", 0) >= MAX_QUOTES):
        path["invalid"] = True
        return
    rows.append((path["path_id"], managed, _horizon(path["entry"]) + WAIT_MS, _encode(row)))
    path["last"] = row
    path["count"] = path.get("count", 0) + 1
    if managed >= _horizon(path["entry"]):
        path["terminal_ms"] = managed


def record_control(account, trade):
    path = account.get(STATE, {}).get(trade.get("ref"))
    if path is None:
        return
    control = {key: trade[key] for key in CLOSE_FIELDS}
    if trade["exit_source"] == "opposite_signal_quote_v1":
        control["round_cross_check"] = trade["round_cross_check"].copy()
    elif trade["exit_source"] != "quote":
        path["invalid"] = True
    if witness := trade.get("round_position_path"):
        control["position_path_sha256"] = hashlib.sha256(_encode(witness)).hexdigest()
    if "control" in path and path["control"] != control:
        path["invalid"] = True
    else:
        path["control"] = control
        path["cash"].update(trade.get("funding_events", {}))


def record_ema(account, ref, *, trigger_ms, observed_ms, execution_ms, ticker_ms, quote, control=None):
    """Record a scanner-confirmed cross when a fresh executable touch actually arrives."""
    path = account.get(STATE, {}).get(ref)
    if path is None or path.get("invalid") or path.get("terminal_ms"):
        return
    entry = path["entry"]
    if (entry["strategy"] not in ("ema", "ema5") or not quote
            or not entry["opened_ms"] < trigger_ms <= observed_ms <= ticker_ms <= execution_ms
            or execution_ms >= _horizon(entry)):
        path["invalid"] = True
        return
    rows = []
    _observe(path, execution_ms, ticker_ms, quote, rows)
    store.append(account[DIRECTORY], rows)
    if not path.get("invalid"):
        path["ema"] = {"trigger_ms": trigger_ms, "observed_ms": observed_ms}
        path["terminal_ms"] = execution_ms
        if control is not None:
            record_control(account, control)


def observe_hour(accounts, inst, *, hours, days, extra, cutoff_ms, observed_ms, native_processed_ms):
    """Observe the identical hourly inputs for held and counterfactual positions."""
    boundary = cutoff_ms // HOUR * HOUR
    for account in accounts:
        for path in account.get(STATE, {}).values():
            entry = path["entry"]
            if not hour_pending(path) or entry["inst"] != inst or entry["opened_ms"] >= boundary:
                continue
            checks = path.setdefault("hour_checks", [])
            expected = _next_hour(path)
            if boundary != expected or len(checks) >= MAX_HOUR_CHECKS:
                path["invalid"] = True
                continue
            try:
                check = hour_check(entry, hours=hours, days=days, extra=extra, cutoff_ms=cutoff_ms,
                                   observed_ms=observed_ms, native_processed_ms=native_processed_ms)
            except (ValueError, KeyError, TypeError, ArithmeticError):
                path["invalid"] = True
                continue
            checks.append(check)
            # A scanner witness can complete coverage after a quote timeout.
            # Only a still-open path can terminate on the scanner event.
            if not path.get("terminal_ms") and check["why"] is not None:
                if "last" not in path or not 0 < observed_ms - path["last"][0] <= 90_000:
                    path["invalid"] = True
                else:
                    path["terminal_ms"] = observed_ms


def record_ema_coverage(account, ref, *, through_ms):
    path = account.get(STATE, {}).get(ref)
    if path is not None:
        path["ema_through_ms"] = max(through_ms, path.get("ema_through_ms", 0))


def scan_ema(account, inst, c1, c5, cutoff, observed, prices, executable):
    """Advance the independent confirmed cursor, including early-closed holds."""
    from engine.strategies import compass_signals, opposite_exit

    for entry in tracked_ema(account, inst):
        ref = entry["ref"]
        path = account[STATE][ref]
        step, rows = (60_000, c1) if entry["strategy"] == "ema" else (300_000, c5)
        terminal = path.get("terminal_ms")
        until = min(cutoff, observed, terminal if terminal is not None else cutoff)
        if "pending_ema" not in path:
            start = (max(entry["opened_ms"], path.get("ema_through_ms", 0)) // step + 1) * step
            for boundary in range(start, until + 1, step):
                signal, ready = compass_signals.ema_signal(rows, boundary, observed, step)
                if not ready:
                    break
                record_ema_coverage(account, ref, through_ms=boundary)
                if signal and opposite_exit.closes_now(entry["opened_ms"], entry["side"], signal["action"], boundary):
                    if terminal is not None:
                        path["invalid"] = True
                    else:
                        path["pending_ema"] = {"trigger_ms": boundary, "observed_ms": observed}
                    break
        if not terminal:
            execute_pending_ema(account, ref, prices, observed, executable)


def execute_pending_ema(account, ref, prices, execution_ms, executable, control=None):
    path = account.get(STATE, {}).get(ref)
    if path is None or not (pending := path.get("pending_ema")):
        return
    inst = path["entry"]["inst"]
    quote = executable(prices, inst, execution_ms)
    ticker_ms = getattr(prices, "touches", {}).get(inst, 0)
    if quote is not None and ticker_ms >= pending["observed_ms"]:
        record_ema(account, ref, **pending, execution_ms=execution_ms, ticker_ms=ticker_ms,
                   quote=quote, control=control)


def invalidate(account):
    for path in account.get(STATE, {}).values():
        path["invalid"] = True


def resume(account):
    """Abstain on interrupted coverage. Fully witnessed checkpoints may still seal."""
    for path in account.get(STATE, {}).values():
        if not path.get("path_id") or not path.get("terminal_ms") or not path.get("control") or hour_pending(path):
            path["invalid"] = True


def observe_funding(account, accounts):
    """Value post-close settlements only from native cash witnessed on the same instrument."""
    closed_paths = [path for path in account.get(STATE, {}).values()
                    if not path.get("invalid") and "control" in path]
    if not closed_paths:
        return
    instruments = {path["entry"]["inst"] for path in closed_paths}
    witnesses = {}
    for book in accounts:
        if book.get("market") != "fut":
            continue
        for position in book["positions"]:
            if (position["inst"] not in instruments or not position.get("funding_events")
                    or not position.get("qty")):
                continue
            qty = position["qty"] * (1 if position["side"] == "long" else -1)
            for slot, cash in position["funding_events"].items():
                per_coin = cash / qty
                key = position["inst"], slot
                prior = witnesses.setdefault(key, per_coin)
                if not isfinite(per_coin) or not isclose(prior, per_coin, rel_tol=1e-12):
                    witnesses[key] = float("nan")
    for (inst, slot), per_coin in witnesses.items():
        record_funding(account, inst, int(slot), per_coin)


def observe_account(account, prices, managed_ms, calibrate, ticks):
    """Capture native management inputs before running the native exit checks."""
    positions = {p["ref"]: p for p in account.get("positions", ()) if _plan(p) and p["strategy"] not in UNSUPPORTED}
    for position in positions.values():
        if position.get("round_exit_regime") and position["ref"] not in account.get(STATE, {}):
            begin(account, position, ticks.get(position["inst"]), calibrate(position))
    rows = []
    for ref, path in account.get(STATE, {}).items():
        if position := positions.get(ref):
            path["cash"].update(position.get("funding_events", {}))
        elif "control" not in path:
            path["invalid"] = True
        if not path.get("terminal_ms") and calibrate(path["entry"]) != path["stop_slippage_bps"]:
            path["invalid"] = True
        inst = path["entry"]["inst"]
        if not path.get("terminal_ms") and ticks.get(inst) != path["tick_size"]:
            path["invalid"] = True
        _observe(path, managed_ms, getattr(prices, "touches", {}).get(inst, 0), prices.get(inst), rows)
    if rows:
        store.append(account[DIRECTORY], rows)


def _sample(body, trade_ref, expected_identity=None):
    trade, evidence = body["trade"], body["evidence"]
    if body["schema"] != 1 or trade["ref"] != trade_ref:
        raise ValueError("exit receipt identity mismatch")
    if expected_identity is not None and (
            not isinstance(expected_identity, dict)
            or any(key not in trade or _encode(trade[key]) != _encode(value)
                   for key, value in expected_identity.items())):
        raise ValueError("exit receipt trade fields differ from expected identity")
    opened = trade["opened_ms"]
    terminal = evidence.get("hour_through_ms", evidence["quotes"][-1][0])
    cover = body["funding"]
    slots = cover["slots"]
    if (not cover["from_ms"] <= opened < terminal <= cover["through_ms"] <= evidence["available_ms"]
            or slots != sorted(set(slots)) or any(type(ms) is not int or not opened < ms <= terminal for ms in slots)
            or set(evidence["funding_events"]) != {str(ms) for ms in slots}):
        raise ValueError("incomplete finalized funding")
    ema = body.get("ema")
    step = {"ema": 60_000, "ema5": 300_000}.get(trade["strategy"])
    needed = terminal // step * step if step else 0
    if ema is not None:
        managed, ticker, (_, bid, ask) = evidence["quotes"][-1]
        price = bid if trade["side"] == "long" else ask
        if (not opened < ema["trigger_ms"] <= ema["observed_ms"] <= ticker <= managed
                or evidence["forced_exit"] != [managed, "ema_cross", price]):
            raise ValueError("unverified EMA execution")
    elif evidence["forced_exit"] is not None or needed > opened and body.get("ema_through_ms", 0) < needed:
        raise ValueError("unverified EMA coverage")
    if trade["exit_source"] == "opposite_signal_quote_v1":
        if ema is None or trade["trigger_ms"] != ema["trigger_ms"]:
            raise ValueError("EMA control trigger mismatch")
        if trade["round_cross_check"]["observed_ms"] > evidence["quotes"][-1][1]:
            raise ValueError("EMA control quote predates observation")
    return build_sample(trade, **evidence)


def finish(account, receipt_dir, ledger, now):
    """Seal bounded paths only when every settled slot has witnessed position cash."""
    paths = account.get(STATE, {})
    if paths and Path(account[DIRECTORY]).resolve() != Path(receipt_dir).resolve():
        raise ValueError("exit capture directory mismatch")
    store.expire(receipt_dir, now)
    owner = account.get("experiment_id", account.get("name", ""))
    for ref, path in list(paths.items()):
        entry = path["entry"]
        opened = entry["opened_ms"]
        terminal = path.get("terminal_ms")
        pending_hour = terminal and hour_pending(path)
        if (path.get("invalid") or now > _horizon(entry) + WAIT_MS
                or (pending_hour and now >= terminal // HOUR * HOUR + HOUR)):
            if path_id := path.get("path_id"):
                store.discard(receipt_dir, path_id)
            del paths[ref]
            continue
        control = path.get("control")
        cover = ledger.get(entry["inst"])
        if not (terminal and control and cover and cover["from_ms"] <= opened
                and terminal <= cover["through_ms"] <= now):
            continue
        slots = [ms for ms in cover["slots"] if opened < ms <= terminal]
        if any(str(ms) not in path["cash"] for ms in slots):
            continue
        if _ema_coverage_pending(path) or pending_hour:
            continue
        path_id = path["path_id"]
        if receipt_digest(receipt_dir, owner, ref):
            del paths[ref]
            continue
        if not path.get("count"):
            continue
        quotes = [json.loads(row) for row in store.read_quotes(receipt_dir, path_id)]
        if len(quotes) != path["count"] or quotes[-1] != path["last"]:
            path["invalid"] = True
            continue
        ema = path.get("ema")
        available_ms = path.setdefault("available_ms", now)
        funding = path.setdefault("funding_proof", {**cover, "slots": slots})
        body = {"schema": 1, "trade": entry | control, "ema": ema,
                "ema_through_ms": path.get("ema_through_ms", 0),
                "funding": funding,
                "evidence": {"quotes": quotes, "tick_size": path["tick_size"],
                             "regime": path["regime"]["name"],
                             "regime_available_ms": path["regime"]["available_ms"], "available_ms": available_ms,
                             "funding_events": {str(ms): path["cash"][str(ms)] for ms in slots},
                             "stop_slippage_bps": path["stop_slippage_bps"], "complete": True,
                             "forced_exit": [terminal, "ema_cross", quotes[-1][2][1 if entry["side"] == "long" else 2]]
                             if ema else None}}
        if entry["strategy"] in HOURLY and not entry.get("round_exit_plan"):
            body["evidence"].update(hour_checks=path.get("hour_checks", []), hour_through_ms=terminal)
        if _plan(entry)["deadline_ms"] is None:
            body["evidence"]["evidence_through_ms"] = terminal
        raw = _encode(body)
        if len(raw) > MAX_BYTES:
            raise ValueError("exit receipt exceeds size limit")
        sample, _ = _sample(body, ref)
        if sample is not None:
            digest = store.publish(receipt_dir, owner, ref, path_id, raw)
            del paths[ref]
            yield ref, digest
        else:
            store.discard(receipt_dir, path_id)
            del paths[ref]


def load_sample(receipt_dir, digest, *, trade_ref, expected_identity=None):
    """Verify the immutable receipt and bind its raw evidence to the replay engine."""
    try:
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid exit receipt digest")
        raw = store.read_receipt(receipt_dir, digest)
        limit = MAX_BYTES
        if raw is None:
            limit = LEGACY_MAX_BYTES
            with (Path(receipt_dir) / (digest + ".json")).open("rb") as file:
                raw = file.read(limit + 1)
        if len(raw) > limit or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("exit receipt failed integrity check")
        body = json.loads(raw)
        if _encode(body) != raw:
            raise ValueError("noncanonical exit receipt")
        return _sample(body, trade_ref, expected_identity)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        return None, str(error)
