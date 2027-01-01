"""Observed market outcomes for mature Demo loss-cause targets."""

import json
import math

from engine.core.log_io import append_jsonl
from engine.learning import paper_experiments


MINUTE = 60_000
DAY = 24 * 60 * MINUTE
FORWARD_FILE = "selector_forward.jsonl"
FUNDING_FILE = "selector_funding_receipts.jsonl"


def record_mix(account, trade):
    keys = [trade.get(field) for field in ("selector_situation", "strategy", "exit_variant")]
    opened = trade.get("opened_ms")
    if not all(isinstance(key, str) and key for key in keys) or type(opened) is not int or opened <= 0:
        return
    situation, strategy, exit_id = keys
    exits = account.setdefault("selector_mix", {}).setdefault(situation, {}).setdefault(strategy, {})
    exits[exit_id] = exits.get(exit_id, 0) + 1
    window = account.setdefault("selector_mix_window", {"first_ms": opened, "last_ms": opened})
    window.update(first_ms=min(window["first_ms"], opened), last_ms=max(window["last_ms"], opened))


def restore_mix(accounts, trades):
    """Seed fill counters once from Part 1 history and any still-open positions."""
    missing = {account["name"]: account for account in accounts if account.get("selector_model")
               and ("selector_mix" not in account or account["selector_mix"] and "selector_mix_window" not in account)}
    if not missing:
        return
    for account in missing.values():
        account["selector_mix"] = {}
    seen = set()
    for trade in trades:
        account = missing.get(trade.get("account"))
        ref = trade.get("ref")
        if account and isinstance(ref, str) and ref not in seen and trade.get("selector_model") == account["selector_model"]:
            record_mix(account, trade)
            seen.add(ref)
    for account in missing.values():
        account.setdefault("selector_mix", {})
        for trade in account["positions"]:
            ref = trade.get("ref")
            if isinstance(ref, str) and ref not in seen:
                record_mix(account, trade)
                seen.add(ref)


def register(book, position, reference_price):
    """Keep the original paper opportunity's close until the forward minute is observed."""
    if not isinstance(reference_price, (float, int)) or not math.isfinite(reference_price) or reference_price <= 0:
        return
    identity = paper_experiments.definition_id({"recipe": "B393", "ref": position["ref"]})
    book.setdefault("selector_forward_pending", {})[identity] = {
        "inst": position["inst"], "side": position["side"], "decision_ms": position["decision_ms"],
        "price": reference_price,
    }


def observe_forward(book, inst, candles, observed_ms, out):
    """Book a measurement only once the exact confirming bar is available."""
    pending = book.get("selector_forward_pending") or {}
    candidates = {key: item for key, item in pending.items()
                  if item["inst"] == inst and item["decision_ms"] + DAY <= observed_ms}
    if not candidates:
        return
    by_end = {bar["ts"] + MINUTE: bar["c"] for bar in candles
              if str(bar.get("confirm", "1")) == "1" and bar["ts"] + MINUTE <= observed_ms}
    rows = []
    for key, item in candidates.items():
        target = item["decision_ms"] + DAY
        price = by_end.get(target)
        if not isinstance(price, (float, int)) or not math.isfinite(price) or price <= 0:
            if observed_ms - target > DAY:
                pending.pop(key)
            continue
        bps = (1 if item["side"] == "long" else -1) * (price / item["price"] - 1) * 10_000
        rows.append({"row_id": key, "inst": inst, "side": item["side"],
                     "fwd_1d": {"from_ms": item["decision_ms"], "through_ms": target, "observed_ms": observed_ms, "bps": bps}})
    if rows:
        with append_jsonl(out / FORWARD_FILE, sync=True) as file:
            for row in rows:
                file.write(json.dumps(row, allow_nan=False) + "\n")
        for row in rows:
            pending.pop(row["row_id"])


def observe_mark(position, price):
    """Record a lower bound on favorable excursion while the paper position is known open."""
    bps = (1 if position["side"] == "long" else -1) * (price / position["entry"] - 1) * 10_000
    if math.isfinite(bps):
        position["selector_observed_mfe_bps"] = max(position.get("selector_observed_mfe_bps", 0.0), bps)


def register_excursion(book, trades):
    """Keep short closed selector holds until all their covering minute bars have settled."""
    for trade in trades:
        if not trade.get("selector_model") or trade["closed_ms"] - trade["opened_ms"] >= 98 * MINUTE:
            continue
        key = paper_experiments.definition_id({"recipe": "B393", "ref": trade["ref"]})
        book.setdefault("selector_excursions", {})[key] = {field: trade[field] for field in
            ("inst", "side", "entry", "opened_ms", "closed_ms")}


def observe_excursion(book, inst, candles, observed_ms, out):
    """Minute extremes bound the whole hold, including any pre-entry or post-exit part of a minute."""
    pending = book.get("selector_excursions") or {}
    if not pending:
        return
    by_start = {bar["ts"]: bar for bar in candles
                if str(bar.get("confirm", "1")) == "1" and bar["ts"] + MINUTE <= observed_ms}
    witnessed = []
    for key, item in tuple(pending.items()):
        if observed_ms - item["closed_ms"] >= DAY + MINUTE:
            pending.pop(key)
            continue
        if item["inst"] != inst:
            continue
        opened, closed = item["opened_ms"], item["closed_ms"]
        start, stop = opened // MINUTE * MINUTE, (closed + MINUTE - 1) // MINUTE * MINUTE
        if observed_ms < stop:
            continue
        bars = [by_start.get(at) for at in range(start, stop, MINUTE)]
        if not bars or any(bar is None for bar in bars):
            continue
        long = item["side"] == "long"
        prices = [bar.get("h" if long else "l") for bar in bars]
        if not all(type(px) in (int, float) and math.isfinite(px) and px > 0 for px in prices):
            continue
        entry = item["entry"]
        extreme = max(prices) if long else min(prices)
        bps = max(0.0, (1 if long else -1) * (extreme / entry - 1) * 10_000)
        witnessed.append({"row_id": key, "inst": inst, "side": item["side"],
                         "mfe_upper": {"from_ms": opened, "through_ms": closed, "observed_ms": observed_ms, "bps": bps}})
    if witnessed:
        with append_jsonl(out / FORWARD_FILE, sync=True) as file:
            for row in witnessed:
                file.write(json.dumps(row, allow_nan=False) + "\n")
        for row in witnessed:
            pending.pop(row["row_id"])


def funding_receipt(trade, ledger, observed_ms):
    """Project the settled coverage to one hold, preserving when it was verified."""
    ref, inst = trade.get("ref"), trade["inst"]
    cover = ledger.get(inst)
    if not isinstance(ref, str) or not cover or cover["through_ms"] > observed_ms:
        return None
    if not paper_experiments.funding_proven(trade, ledger):
        return None
    return {"ref": ref, "inst": inst, "from_ms": trade["opened_ms"], "through_ms": trade["closed_ms"],
            "slots": trade["funding_settlements"], "observed_ms": observed_ms}


def keep_funding(out, receipts, witnessed):
    if not receipts:
        return
    with append_jsonl(out / FUNDING_FILE, sync=True) as file:
        for row in receipts.values():
            file.write(json.dumps(row, allow_nan=False) + "\n")
    witnessed.update(receipts)
