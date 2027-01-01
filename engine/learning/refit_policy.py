"""B202 eligibility for the automatic one-model challenger fit."""

import json
import math
import re
import time
from pathlib import Path

from engine.market.board_h6_archive import ARCHIVE
from log_io import jsonl_records
from tools.experience import WEEK_MS, _seek_since


SCHEMA = 1
FAST = ("buy_5", "buy_60", "trade_size_5", "tfm_15m_bps", "tfm_15m_width_bps")
DAILY = ("spx_1d_pct", "spx_5d_pct", "vix", "usd_5d_pct", "fear_greed", "us_2y", "us_10y",
         "fed_funds", "us_10y_minus_2y", "etf_btc_flow_musd", "etf_eth_flow_musd", "oc_btc_active_7d_pct", "stable_7d_pct")
ARCHIVE_ONLY = ("cb_premium_bps", "book_imb_02")
M2_VINTAGES = f"data/m2/{ARCHIVE}"


def finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _signals(path, since_ms):
    with path.open("rb") as stream:
        _seek_since(stream, since_ms)
        for row in jsonl_records(stream, path, containing=('"signal_row"',)):
            if row.get("event") == "signal_row" and not row.get("fast"):
                yield row


def live_coverage(root, now=None):
    """Count distinct recent Live signal rows, including rows with no usable inputs."""
    now_ms = int((time.time() if now is None else now) * 1000)
    since_ms = now_ms - WEEK_MS
    path = Path(root) / "logs/live/decisions.jsonl"
    known, seen = dict.fromkeys(DAILY, 0), set()
    fast_complete, readable = 0, True
    try:
        for row in _signals(path, since_ms):
            stamp = row.get("ts_ms")
            if (type(stamp) is not int or not since_ms <= stamp <= now_ms or not row.get("strategy")
                    or row.get("action") not in ("LONG", "SHORT")):
                continue
            identity = tuple(str(row.get(field) or "") for field in ("ref", "inst_id", "strategy", "action"))
            if not identity[0]:
                identity = (str(stamp), *identity[1:])
            if identity in seen:
                continue
            seen.add(identity)
            inputs = row.get("inputs")
            inputs = inputs if isinstance(inputs, dict) else {}
            fast_complete += all(finite(inputs.get(field)) for field in FAST)
            for field in DAILY:
                known[field] += finite(inputs.get(field))
    except OSError:
        readable = False
    return {"total": len(seen), "known": known, "fast_complete": fast_complete,
            "since_ms": since_ms, "through_ms": now_ms, "readable": readable}


def _series(root, table_inputs):
    try:
        result = json.loads((root / "logs/training/ablation.json").read_bytes())
        receipt = result["refit"]
        series = receipt["series"]
        if (result.get("status") == "complete" and receipt.get("schema") == SCHEMA
                and receipt.get("table_inputs") == table_inputs and isinstance(series, dict)):
            return series
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return {}


def useful(row):
    if not isinstance(row, dict):
        return False
    months, count, mean = row.get("changed_months"), row.get("n"), row.get("mean_bps")
    return (row.get("verdict") == "helps" and type(count) is int and count > 0 and finite(mean) and mean > 0
            and bool(row.get("ledger_id")) and isinstance(months, list) and bool(months)
            and all(isinstance(m, str) and re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", m) for m in months))


def plan(root, table_inputs, now=None):
    """A daily column needs both observed live majority coverage and its own matched ablation."""
    root = Path(root)
    coverage, series = live_coverage(root, now), _series(root, table_inputs)
    keep, excluded = [], {}
    for field in DAILY:
        if not coverage["readable"] or coverage["total"] == 0:
            excluded[field] = "recent Live signal coverage unavailable"
        elif 2 * coverage["known"][field] <= coverage["total"]:
            excluded[field] = "unknown on at least half the recent Live signals"
        elif not useful(series.get(field)):
            excluded[field] = "no matched after-cost benefit in months with finite value changes"
        else:
            keep.append(field)
    excluded.update(dict.fromkeys(ARCHIVE_ONLY, "archive inputs reserved for replay"))
    if not (root / M2_VINTAGES).is_file():
        excluded["m2"] = "US vintage file missing"
    excluded["gold_bid_1m_bps"] = "Research ablation only; unavailable at Live decisions"
    return {"schema": SCHEMA, "table_inputs": table_inputs, "keep_daily": keep, "coverage": coverage,
            "excluded": excluded, "evidence": {field: series[field] for field in keep}}
