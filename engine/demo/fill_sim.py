"""Slippage and fill simulator: what a trade costs, from what the bot really saw. Read-only: logs and candles only,
no key, no orders, no internet.

    .venv\\Scripts\\python.exe tools\\fill_sim.py        read the logs, show the calibration and save it in
                                                       logs\\training\\fill_calibration.json

A market order costs the taker fee (what OKX charged on Live's own fills; 5 bps while there are none), plus half the
spread, plus the depth impact of the order's size:
  half spread  the coin's own median: the order books at Live's signals (SCANNER candidate "costs"), or, with fewer than
               ENOUGH of those, every book Live's scan saw (SCOUT candidate_snapshot). It widens with how wild the last 15
               minutes were against the last day. The model widens the spread in volatile minutes.
               A coin without books pays what coins of its size pay (SIZE_STEPS), by the volume of the 24 hours before the
               decision. Old years: no books exist, so a coin with books pays today's spread, which leans dear for a coin that
               was bigger then.
  impact       square-root rule: the 1-minute range x the root of order size over the volume traded in a minute
  factor k     how Live's entry fills did against the price the order book then gave (est_entry_px)
The fill against the signal's price is also shown, but not used: it is mostly the price's own move between the signal
and the order, which the replay has already (it enters at the next minute's open).
A limit order rests at the near side of the book (as the paper lab's two limit accounts) and fills only when the price
trades THROUGH it within the wait; a touch does not count. Filled: maker fee. Not filled: the trade is missed.
Without enough measurements of its own a PC pays starter costs (starter): careful assumptions with the mark "starter" in the file.
Its own numbers replace them one by one, as soon as Live has measured them.
Live's own closed trades in the shared store (data/experience/trades.jsonl, B67)
give "real": the entry slippage per coin, side and order type against the signal's price, the exit slippage of stops and the fee per side. A number needs REAL_LEAST trades; with fewer for a coin and side the starter cost applies.
Group and all-coin medians are kept for reports. Slippage is never counted below 0 and a fee never
below the fee schedule. The replay's simulated column pays the worse of the model and the real entry slip, plus the
real stop slip on a stop; the paper lab (tools/paper_lab.py) pays them too.
shortcut: a filled limit order keeps the market trade's exit, with its better price and cheaper way in added.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
import os
import sys
import re
import statistics
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402   one safe write with the Windows retry
M1, NAN = 60_000, float("nan")
PUBLIC_FEES_BPS = (5.0, 2.0)  # OKX regular tier (taker, maker). Raise these if your account pays more.
TAKER_BPS, MAKER_BPS = PUBLIC_FEES_BPS
HALF_SPREAD_BPS, SIZE_USD = 2.0, 10.0
NO_VOLUME = "no volume known"
ENOUGH = 20            # Live fills before they may change a number
ROUND_COSTS = "OKX_ROUND_COSTS"   # the folder of the round that runs: it reads its own copy, whatever Demo's file does meanwhile
# Half-spread schedule by daily USD volume.
SIZE_STEPS = ((90e6, 1.8), (30e6, 6.1), (12e6, 11.2), (5e6, 25.0), (0.0, 28.9))
# Existing careful numbers of config "sizing": what an order keeps aside for slip, and the largest order Demo places.
STARTER_SLIP_BPS, STARTER_SIZE_USD = 20.0, 1000.0
STARTER_ROWS = {"entry": ("long|market", "short|market"), "stop": ("long", "short"), "fee": ("all",)}   # the keys of real_costs
ASSUMED = "Costs are assumed, not measured on your account."
FILE = "fill_calibration.json"
REAL_LEAST = 10        # Live trades before a real cost counts, per coin, group or all
LIMIT_LEAST = 20       # B137 follow-up: Live's resting limit entries with an end before their fill rate counts
WAITS = (1, 5)         # minutes a limit order waits, as the paper lab's limit accounts
COLUMNS = ("net_sim_bps", *(f"limit{w}_bps" for w in WAITS))   # per replayed trade; limit: empty when not filled


SAME_COIN = {"LUNA2": "LUNA"}   # Binance's name of the new Terra; Live and Demo know it by OKX's


@lru_cache(maxsize=4096)
def base(name: str) -> str:
    """The coin of "BTC-USD_UM_XPERP-310404", "BTCUSDT" or "1000PEPEUSDT": BTC, BTC, PEPE. One name per coin for its costs, on both exchanges."""
    coin = re.sub(r"^(1000+|1M(?=[A-Z]))", "", re.sub(r"(USDT|USDC)$", "", str(name).split("-")[0]))
    return SAME_COIN.get(coin, coin)


def _lines(path: Path, *any_of: str) -> Iterator[Dict[str, Any]]:
    yield from read_jsonl(path, containing=any_of)


def group(coin: str) -> str:
    c = base(coin)
    return c if c in ("BTC", "ETH") else "other coins"


def real_costs(store: Path | None) -> Dict[str, Any]:
    """Live's real costs from the shared store, per level: {"entry"|"stop"|"fee": {"<level>:<name>|<key>": {bps, n}}};
    keys: entry "<side>|<order>", stop "<side>", fee "all". Medians, each with its count."""
    live = [t for t in _lines(Path(store), '"live"') if t.get("source") == "live"] if store is not None else []
    values: Dict[str, List[tuple]] = {"entry": [], "stop": [], "fee": []}
    for t in live:
        coin = t.get("coin") or base(t.get("inst") or "")
        if t.get("slippage_bps") is not None:
            values["entry"].append((coin, f"{t.get('side')}|{t.get('order') or 'market'}", float(t["slippage_bps"])))
        if t.get("exit_slippage_bps") is not None:
            values["stop"].append((coin, str(t.get("side")), float(t["exit_slippage_bps"])))
        if t.get("fees") is not None and t.get("notional"):
            values["fee"].append((coin, "all", abs(float(t["fees"])) / float(t["notional"]) * 1e4 / 2))
    out: Dict[str, Any] = {"trades": len(live)}
    for kind, rows in values.items():
        got: Dict[str, Dict[str, Any]] = {}
        for level, name in (("coin", base), ("group", group), ("all", lambda c: "all")):
            buckets: Dict[str, List[float]] = {}
            for coin, key, v in rows:
                buckets.setdefault(f"{level}:{name(coin)}|{key}", []).append(v)
            got.update({k: {"bps": round(statistics.median(v), 3), "n": len(v)} for k, v in buckets.items()
                        if len(v) >= REAL_LEAST})
        out[kind] = got
    return out


def live_limit(rest: Dict[str, Dict[str, Any]]) -> Dict[str, list]:
    """B137 follow-up: {coin group or "all": [filled, ended]} of Live's resting limit entries that ended (filled or
    cancelled); one still resting is left out."""
    out: Dict[str, list] = {}
    for r in rest.values():
        if r.get("placed") and r.get("done") and r.get("inst"):
            for key in (group(r["inst"]), "all"):
                cell = out.setdefault(key, [0, 0])
                cell[0] += bool(r.get("filled"))
                cell[1] += 1
    return out


def limit_rate(cal: Dict[str, Any], coin: str, wait: int = 1):
    """B137 follow-up: (fill share, where it comes from) of a resting limit entry: Live's own for the coin's group,
    else Live's over all coins, else the paper lab's limit account of that wait ("paper lab rule"), else (None, None)."""
    live = cal.get("live_limit") or {}
    for key, said in ((group(coin), f"Live, {group(coin)}"), ("all", "Live, all coins")):
        filled, ended = (live.get(key) or [0, 0])
        if ended >= LIMIT_LEAST:
            return filled / ended, f"{said} ({filled} of {ended})"
    filled, placed = (cal.get("paper_limit") or {}).get(str(wait)) or [0, 0]
    return (filled / placed, f"paper lab rule ({filled} of {placed}; Live has too few)") if placed else (None, None)


def real_bps(cal: Dict[str, Any], kind: str, coin: str, key: str):
    """Only this coin and side can replace its starter number."""
    name = base(coin)
    row = cal.get("real", {}).get(kind, {}).get(f"coin:{name}|{key}")
    fee = cal.get("fee_taker_bps", TAKER_BPS)
    if name == "all" and kind == "fee":
        row = cal.get("real", {}).get("fee", {}).get("all:all|all")
    if row and row.get("n", 0) >= REAL_LEAST:
        return max(float(row["bps"]), fee if kind == "fee" else 0.0), f"coin {name}"
    if kind == "fee":
        return max(fee, TAKER_BPS), "starter"
    return STARTER_SLIP_BPS, "starter"


def calibrate(logs: Path | None) -> Dict[str, Any]:
    """The numbers of the cost model from Live's log (order books at signals, entry fills) and, for the limit fill
    rate to compare with, the paper lab's two limit accounts."""
    spreads: Dict[str, List[float]] = {}
    seen: Dict[str, List[float]] = {}   # every book of the scan, signal or not
    sizes: List[float] = []
    books: Dict[str, List[tuple]] = {}   # signal id -> (time, half spread + half the walk, the book's fill price)
    ref: Dict[str, float] = {}
    placed: Dict[str, float] = {}      # signal id -> the entry order's value
    fills: List[Dict[str, Any]] = []
    rest: Dict[str, Dict[str, Any]] = {}   # B137 follow-up: Live's resting (post_only) entries by cl_ord_id
    events = _lines(Path(logs) / "live" / "decisions.jsonl", '"spread_bps"', 'ref_px"', '"order_placed"',
                    '"fill_filled"', '"fill_canceled"') if logs is not None else ()
    for e in events:
        if e.get("module") == "EXECUTOR" and e.get("cl_ord_id"):
            if e.get("event") == "order_placed" and e.get("ord_type") == "post_only":
                rest.setdefault(e["cl_ord_id"], {})["placed"] = True
            elif e.get("event") in ("fill_filled", "fill_canceled") and e["cl_ord_id"] in rest:
                r = rest[e["cl_ord_id"]]
                r["inst"] = e.get("inst_id") or r.get("inst")
                r["filled"] = r.get("filled", False) or float(e.get("acc_fill_sz") or 0) > 0
                r["done"] = r.get("done", False) or bool(e.get("final")) or e.get("state") in ("filled", "canceled")
            if e.get("event") == "fill_canceled":
                continue
        module, event = e.get("module"), e.get("event")
        c = e.get("costs") or {}
        if event == "candidate_snapshot" and isinstance(e.get("spread_bps"), (int, float)):
            seen.setdefault(base(e.get("inst_id")), []).append(e["spread_bps"] / 2)
        elif module == "SCANNER" and event == "candidate" and isinstance(c.get("spread_bps"), (int, float)):
            spreads.setdefault(base(e.get("inst_id")), []).append(c["spread_bps"] / 2)
            if c.get("size_usd"):
                sizes.append(float(c["size_usd"]))
            if e.get("signal_id") and e.get("est_entry_px"):
                books.setdefault(e["signal_id"], []).append((e.get("ts_ms") or 0, (
                    c["spread_bps"] + max(c.get("slippage_bps") or 0.0, 0.0)) / 2, float(e["est_entry_px"])))
        elif module == "ANALYST" and (e.get("ref_px") or e.get("entry_ref_px")):
            ref.setdefault(e.get("ref"), float(e.get("entry_ref_px") or e.get("ref_px")))
        elif module == "EXECUTOR" and event == "order_placed" and e.get("gross_value"):
            placed[e.get("signal_id")] = float(e["gross_value"])
        elif module == "EXECUTOR" and event == "fill_filled":
            fills.append(e)
    slips, against_book, predicted, fees, maker = [], [], [], [], []
    for f in fills:
        sid, px = f.get("signal_id"), float(f.get("avg_px") or 0)
        d = 1 if str(f.get("side")).lower() == "buy" else -1
        if not px:
            continue
        if sid in ref:
            slips.append(d * (px / ref[sid] - 1) * 1e4)
        if sid in books:   # the book read nearest to the fill
            _ts, cost, est = min(books[sid], key=lambda b: abs(b[0] - (f.get("ts_ms") or 0)))
            against_book.append(d * (px / est - 1) * 1e4)
            predicted.append(cost)
        if placed.get(sid) and f.get("fee") is not None and str(f.get("fee_ccy", "")).startswith("USD"):
            (maker if rest.get(f.get("cl_ord_id")) else fees).append(abs(float(f["fee"])) / placed[sid] * 1e4)
    k = 1.0
    if len(against_book) >= ENOUGH and statistics.median(predicted) > 0:
        typical = statistics.median(predicted)
        k = min(max((typical + statistics.median(against_book)) / typical, 0.5), 3.0)
    samples = {coin: spreads[coin] if len(spreads.get(coin, ())) >= ENOUGH else seen.get(coin, ())
               for coin in {*spreads, *seen}}
    counts = {coin: len(v) for coin, v in samples.items() if len(v) >= ENOUGH}
    half = {coin: round(statistics.median(samples[coin]), 3) for coin in counts}
    board: Dict[str, Any] = {}
    if logs is not None:
        try:
            board = json.loads((Path(logs) / "paper_lab" / "board.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    limit = {}
    for w in WAITS:
        a = next((a for a in board.get("accounts") or [] if a.get("name") == f"breakout limit {w}min fut 10x"), None)
        if a and a.get("placed"):
            limit[str(w)] = [a.get("filled") or 0, a["placed"]]
    middle = lambda xs: round(statistics.median(xs), 3) if xs else None  # noqa: E731
    return {"made": time.strftime("%Y-%m-%d %H:%M") if logs is not None else None,
            # what OKX really charged on Live's fills; a fee is no matter of chance, so one fill is enough
            "fee_taker_bps": round(min(statistics.median(fees), 20.0), 3) if fees else TAKER_BPS, "fee_fills": len(fees),
            "fee_maker_bps": round(min(statistics.median(maker), 20.0), 3) if maker else MAKER_BPS, "k": round(k, 3),
            "half_spread_bps": half, "spread_counts": counts, "maker_fills": len(maker), "size_samples": len(sizes),
            "default_half_spread_bps": SIZE_STEPS[-1][1] if half else HALF_SPREAD_BPS,   # only where the volume is not known
            "size_usd": middle(sizes) or SIZE_USD, "books_read": sum(map(len, spreads.values())) + sum(map(len, seen.values())),
            "live_fills": len(slips), "live_vs_signal_bps": middle(slips), "fills_with_book": len(against_book),
            "live_vs_book_bps": middle(against_book), "estimate_at_fills_bps": middle(predicted),
            "paper_limit": limit,
            "real": real_costs(Path(logs).parent / "data" / "experience" / "trades.jsonl" if logs is not None else None),
            "live_limit": live_limit(rest)}   # B137 follow-up


def counted(cal: Dict[str, Any]) -> tuple:
    """How much was really measured: (order books, Live fills)."""
    return int(cal.get("books_read") or 0), int(cal.get("live_fills") or 0)


def covered(cal, coin):
    name = base(coin)
    return name in cal["half_spread_bps"] and all(
        f"coin:{name}|{key}" in cal.get("real", {}).get(kind, {}) for kind, keys in STARTER_ROWS.items() for key in keys)


def complete(cal, coins=()):
    """A closed list of coins is required to claim that all their costs were measured."""
    names = set(coins) | set(cal["half_spread_bps"])
    names.update(key[5:].split("|")[0] for kind in STARTER_ROWS for key in cal["real"][kind] if key.startswith("coin:"))
    return bool(names and cal["fee_fills"] and cal.get("maker_fills") and cal.get("size_samples")
                and cal["fills_with_book"] >= ENOUGH and cal["live_fills"] and cal["estimate_at_fills_bps"]
                and all(covered(cal, coin) for coin in names))


def reason(cal):
    return (f"This PC has {cal['books_read']:,} order books and {cal['live_fills']:,} Live fills of its own. "
            "Missing fees, spreads, impact or slippage use starter costs.")


def starter(cal=None, coins=()):
    """Keep actual measurements. Only missing costs use the starter schedule."""
    cal = dict(calibrate(None) if cal is None else cal)
    cal.pop("starter", None)
    if "spread_counts" not in cal:
        # Old starter files stored fallback rows with n=0. Only measurements survive migration.
        real = cal["real"]
        cal["real"] = {"trades": real["trades"], **{kind: {k: v for k, v in real[kind].items() if v["n"]}
                                                   for kind in STARTER_ROWS}}
        # Legacy writers saved only qualifying spreads. Maker and size counts were never recorded.
        cal.update(spread_counts=dict.fromkeys(cal["half_spread_bps"], ENOUGH), maker_fills=0, size_samples=0,
                   legacy=True)
    if not complete(cal, coins):
        cal["starter"] = reason(cal)
        cal["default_half_spread_bps"] = SIZE_STEPS[-1][1]
        if not cal.get("size_samples") and not cal.get("legacy") and cal["size_usd"] == SIZE_USD:
            cal["size_usd"] = STARTER_SIZE_USD
    return cal


def sound(cal):
    """Validate the entire stored record, including legacy files written before sample counts."""
    def number(x, low, high):
        return type(x) in (float, int) and low <= x <= high

    def count(n):
        return type(n) is int and 0 <= n < 2**63

    counts = {"books_read", "live_fills", "fee_fills", "fills_with_book"}
    fields = counts | {"made", "fee_taker_bps", "fee_maker_bps", "k", "half_spread_bps", "default_half_spread_bps",
                       "size_usd", "live_vs_signal_bps", "live_vs_book_bps", "estimate_at_fills_bps", "paper_limit", "live_limit", "real"}
    extra = {"spread_counts", "maker_fills", "size_samples"}
    if not isinstance(cal, dict) or set(cal) - {"starter"} not in (fields, fields | extra, fields | extra | {"legacy"}):
        return False
    if "legacy" in cal and cal["legacy"] is not True:
        return False
    modern = "spread_counts" in cal
    if modern:
        counts |= {"maker_fills", "size_samples"}
    if not all(count(cal[k]) for k in counts):
        return False
    if cal["made"] is not None:
        try:
            if time.strftime("%Y-%m-%d %H:%M", time.strptime(cal["made"], "%Y-%m-%d %H:%M")) != cal["made"]:
                return False
        except (ValueError, TypeError, OverflowError):
            return False
    if cal["made"] is None and (any(cal[k] for k in counts) or "starter" not in cal):
        return False
    if not (number(cal["fee_taker_bps"], 0, 100) and number(cal["fee_maker_bps"], 0, 100)
            and number(cal["k"], 0.5, 3) and number(cal["size_usd"], 0.001, 1e12)
            and number(cal["default_half_spread_bps"], 0.001, 1000)):
        return False
    half = cal["half_spread_bps"]
    if not isinstance(half, dict) or not all(isinstance(c, str) and c.strip() and number(v, 0, 1000) for c, v in half.items()):
        return False
    if cal["books_read"] < ENOUGH * len(half):
        return False
    if modern:
        samples = cal["spread_counts"]
        if not (isinstance(samples, dict) and samples.keys() == half.keys()
                and all(count(n) and ENOUGH <= n <= cal["books_read"] for n in samples.values())
                and sum(samples.values()) <= cal["books_read"] and cal["size_samples"] <= cal["books_read"]):
            return False
    for key, n in (("live_vs_signal_bps", "live_fills"), ("live_vs_book_bps", "fills_with_book"),
                   ("estimate_at_fills_bps", "fills_with_book")):
        if cal[key] is None:
            if cal[n]:
                return False
        elif not cal[n] or not number(cal[key], 0 if key == "estimate_at_fills_bps" else -1e6, 1e6):
            return False
    for kind, allowed in (("paper_limit", {str(w) for w in WAITS}), ("live_limit", {"BTC", "ETH", "other coins", "all"})):
        table = cal[kind]
        if not isinstance(table, dict) or table.keys() - allowed:
            return False
        for pair in table.values():
            if not (isinstance(pair, list) and len(pair) == 2 and all(map(count, pair)) and pair[0] <= pair[1] and pair[1]):
                return False
    real = cal["real"]
    if not isinstance(real, dict) or set(real) != {"trades", *STARTER_ROWS} or not count(real["trades"]):
        return False
    for kind, keys in STARTER_ROWS.items():
        if not isinstance(real[kind], dict):
            return False
        for name, row in real[kind].items():
            if not isinstance(name, str) or not isinstance(row, dict) or set(row) != {"bps", "n"}:
                return False
            scope, _, key = name.partition("|")
            if not re.fullmatch(r"coin:[^|\s]+|group:(BTC|ETH|other coins)|all:all", scope):
                return False
            if key not in keys and not (kind == "entry" and key in ("long|limit", "short|limit")):
                return False
            if not count(row["n"]) or not number(row["bps"], 0 if kind == "fee" else -1e6, 100 if kind == "fee" else 1e6):
                return False
            if not modern and "starter" in cal and scope == "all:all" and key in keys and row["n"] == 0:
                if row["bps"] != (cal["fee_taker_bps"] if kind == "fee" else STARTER_SLIP_BPS):
                    return False
                continue
            if not REAL_LEAST <= row["n"] <= real["trades"]:
                return False
    if not cal["fee_fills"] and cal["fee_taker_bps"] != TAKER_BPS:
        return False
    if cal["fills_with_book"] < ENOUGH and cal["k"] != 1:
        return False
    if "starter" in cal:
        if not modern:
            prefix = f"This PC has {cal['books_read']:,} order books and {cal['live_fills']:,} Live fills of its own. Assumed on the dear side: "
            return (isinstance(cal["starter"], str) and cal["starter"].startswith(prefix) and len(cal["starter"]) > len(prefix)
                    and cal["default_half_spread_bps"] == SIZE_STEPS[-1][1]
                    and all(f"all:all|{key}" in real[kind] for kind, keys in STARTER_ROWS.items() for key in keys))
        return (cal["starter"] == reason(cal)
                and cal["default_half_spread_bps"] == SIZE_STEPS[-1][1]
                and (cal["maker_fills"] > 0 or cal["fee_maker_bps"] == MAKER_BPS or cal.get("legacy") is True)
                and (cal["size_samples"] > 0 or cal["size_usd"] == STARTER_SIZE_USD or cal.get("legacy") is True))
    return complete(cal) if modern else bool(half or cal["fee_fills"] or real["trades"] or cal["live_fills"])


usable = sound


def measured(cal, coins=()):
    return sound(cal) and "starter" not in cal and complete(cal, coins)


def where(folder):
    own = os.environ.get(ROUND_COSTS)
    if own and Path(own).parent.parent.resolve() == Path(folder).resolve():
        return Path(own) / FILE
    return Path(folder) / FILE


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate cost field")
    return result


def read_costs(path):
    cal = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not sound(cal):
        raise ValueError(f"Incomplete or invalid costs in {path}")
    return cal


def pinned(folder):
    path = Path(folder) / FILE
    try:
        return read_costs(path)
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"Missing or damaged pinned costs in {path}. Restore the round's original copy.") from error


def merge(old, new):
    """Rotated logs may add evidence, but must never erase a measurement."""
    old, new = starter(old), starter(new)
    out = dict(new)
    if old.get("legacy"):
        out["legacy"] = True
        for counter, field in (("size_samples", "size_usd"), ("maker_fills", "fee_maker_bps")):
            if not new[counter]:
                out[field] = old[field]
    prior, current = old["spread_counts"], new["spread_counts"]
    out["spread_counts"] = dict(current)
    out["half_spread_bps"] = dict(new["half_spread_bps"])
    newer = (new["made"] or "") >= (old["made"] or "")
    for name, n in prior.items():
        if n >= current.get(name, 0) or not newer:
            out["spread_counts"][name] = n
            out["half_spread_bps"][name] = old["half_spread_bps"][name]
    out["books_read"] = max(old["books_read"], new["books_read"], sum(out["spread_counts"].values()))
    for counter, fields in (("fee_fills", ("fee_taker_bps",)), ("maker_fills", ("fee_maker_bps",)),
                            ("size_samples", ("size_usd",)), ("live_fills", ("live_vs_signal_bps",)),
                            ("fills_with_book", ("live_vs_book_bps", "estimate_at_fills_bps", "k"))):
        before, after = old.get(counter, 0), new.get(counter, 0)
        if before and (before >= after or not newer):
            out.update({field: old[field] for field in fields})
            out[counter] = before
        else:
            out[counter] = after
    real = out["real"] = {"trades": max(old["real"]["trades"], new["real"]["trades"])}
    for kind in STARTER_ROWS:
        real[kind] = dict(new["real"][kind])
        for name, row in old["real"][kind].items():
            if row["n"] >= real[kind].get(name, {}).get("n", 0) or not newer:
                real[kind][name] = row
    for key in ("paper_limit", "live_limit"):
        out[key] = dict(new[key])
        for name, pair in old[key].items():
            if pair[1] >= new[key].get(name, [0, 0])[1] or not newer:
                out[key][name] = pair
    if not newer:
        out["made"] = old["made"]
    return starter(out)


def shared(folder, candidate=None):
    """Serialize repair and publication so a stale writer cannot replace new measurements."""
    from engine.core import runlock

    path = Path(folder) / FILE
    lock = runlock.acquire(path.with_suffix(".lock"), attempts=20)
    if lock is None:
        raise OSError(f"Cannot lock costs in {folder}")
    try:
        try:
            old = read_costs(path)
        except FileNotFoundError:
            old = None
        except (ValueError, RecursionError):
            backup = path.with_suffix(f".damaged-{time.time_ns()}.json")
            path.rename(backup)
            print(f"Invalid costs kept at {backup}. Using fresh starter costs.", flush=True)
            old = None
            candidate = starter()
        if candidate is None:
            return old if old and "spread_counts" in old else starter(old)
        if not sound(candidate):
            raise ValueError(f"Incomplete or invalid costs. Nothing saved to {path}")
        if old is not None:
            if not any((*counted(candidate), candidate["fee_fills"], candidate.get("maker_fills"), candidate["real"]["trades"],
                        candidate["fills_with_book"], candidate["paper_limit"], candidate["live_limit"])):
                return starter(old)
            candidate = merge(old, candidate)
            if not sound(candidate):
                raise ValueError(f"Invalid combined costs. Kept {path}")
        atomic_write(path, json.dumps(candidate, indent=1, allow_nan=False))
        return candidate
    finally:
        runlock.release(lock)


def load(folder):
    folder = Path(folder)
    path = where(folder)
    if path.parent != folder or folder.parent.name == "compass" or (folder / "round.json").exists() or (
            os.environ.get(ROUND_COSTS) and folder.resolve() == Path(os.environ[ROUND_COSTS]).resolve()):
        return pinned(path.parent)
    try:
        cal = read_costs(path)
        return cal if "spread_counts" in cal else starter(cal)
    except FileNotFoundError:
        return starter()
    except (ValueError, RecursionError):
        return shared(folder)


def save(cal, folder):
    path = where(folder)
    if path.parent == Path(folder):
        shared(folder, cal)
    return path


def refresh(logs, folder):
    """Only the start of a new round may explicitly read the shared costs before its pin exists."""
    return shared(folder, starter(calibrate(logs)))


def measure(logs, folder):
    if where(folder).parent != Path(folder):
        return load(folder)
    return refresh(logs, folder)


def panel(cal):
    return {key: cal[key] for key in ("made", "fee_taker_bps", "fee_maker_bps", "books_read", "live_fills",
                                      "half_spread_bps", "starter") if key in cal}


def round_notice(root, round_id):
    if not round_id:
        return ""
    folder = Path(root) / "logs" / "training" / "compass" / round_id
    try:
        report = json.loads((folder / "report.json").read_bytes())
        if "costs_said" in report:
            return ASSUMED if ASSUMED in report["costs_said"] else ""
    except (OSError, ValueError, TypeError):
        pass
    try:
        return ASSUMED if starter(pinned(folder)).get("starter") else ""
    except ValueError:
        return ASSUMED


def assumed(root, round_id=None, account=None):
    """Live reads Demo's published snapshot and the selected model's own round."""
    if round_id and round_notice(root, round_id):
        return ASSUMED
    try:
        board = json.loads((Path(root) / "logs" / "paper_lab" / "board.json").read_bytes())
        rows = [a for a in board["accounts"] if account is None or a["name"] == account]
        if rows and all("costs_said" in a for a in rows):
            return ASSUMED if any(a["costs_said"] for a in rows) else ""
    except (OSError, ValueError, TypeError, KeyError):
        pass
    if account is not None:
        return ASSUMED
    return ASSUMED if load(Path(root) / "logs" / "training").get("starter") else ""


def describe(cal: Dict[str, Any]) -> List[str]:
    paper = ", ".join(f"{w} min {f} of {p} ({f / p:.0%})" for w, (f, p) in cal.get("paper_limit", {}).items())
    bps = lambda key: "?" if cal.get(key) is None else f"{cal[key]:+.1f}"  # noqa: E731
    charged = (f"what OKX charged on {cal['fee_fills']} Live fills" if cal.get("fee_fills")
               else "assumed: no Live fill yet")
    return [
        *([f"{ASSUMED} {cal['starter']}"] if cal.get("starter") else []),
        f"Simulated costs: taker {cal['fee_taker_bps']:g} bps ({charged}), maker {cal['fee_maker_bps']:g} bps per side; half spread "
        f"per coin from {cal['books_read']} order books ({len(cal['half_spread_bps'])} coins; another coin pays what coins of its volume pay), plus "
        f"impact for {cal['size_usd']:g} USD; factor {cal['k']:g}.",
        f"Live's entry fills: {cal.get('fills_with_book', 0)} next to the order book of that moment, middle "
        f"{bps('live_vs_book_bps')} bps worse than the book said (book cost then {bps('estimate_at_fills_bps')} bps); "
        f"against the signal's price {bps('live_vs_signal_bps')} bps over {cal.get('live_fills', 0)} (below 0: better).",
        f"Paper lab limit orders filled so far: {paper or 'none seen'}.",
        "Live's resting limit entries (B137): " + (", ".join(f"{k} {f} of {n} filled" for k, (f, n) in
                                                         (cal.get("live_limit") or {}).items()) or "none ended yet")
        + f" (a share counts from {LIMIT_LEAST}, else all coins, else the paper lab's rule).",
        f"Live's real costs (B137): {(cal.get('real') or {}).get('trades', 0)} Live trades; "
        + (", ".join(f"{kind} {len((cal.get('real') or {}).get(kind) or {})} numbers" for kind in ("entry", "stop", "fee"))
           or "none") + f" (each needs {REAL_LEAST} trades, else starter costs)."]


def half_spread(cal: Dict[str, Any], coin: str, day_usd: float) -> float:
    """The coin's own number from the order books, else that of coins of its size at that moment."""
    own = cal["half_spread_bps"].get(base(coin))
    if own is not None:
        return own
    if not (day_usd is not None and math.isfinite(day_usd) and day_usd > 0):
        return SIZE_STEPS[-1][1]
    return next((bps for least, bps in SIZE_STEPS if day_usd >= least), cal["default_half_spread_bps"])   # not known: the default


def said(cal: Dict[str, Any]) -> str:
    """The costs of a round in plain words, for whoever reads its result."""
    if cal.get("starter"):
        return f"{ASSUMED} {cal['starter']} Own Live trading on this PC replaces them, coin by coin."
    return (f"Costs: measured on {counted(cal)[0]:,} OKX order books of {len(cal['half_spread_bps'])} coins and {counted(cal)[1]:,} own fills up to "
            f"{cal.get('made') or 'an unknown day'}. No books exist of older years: their spread is an estimate, today's spread of the coin or that of "
            "coins that traded as much. Coins that were bigger then can look worse than they were.")


def widened(wild: float) -> float:
    """How much wider the spread is in a market this wild: measured on Live's scans, never narrower than usual."""
    return max(wild, 1.0) ** 0.4


def impact_inputs(cal, coin):
    # A smaller order or better execution on another coin cannot lower this coin's starter costs.
    k, size = cal["k"], cal["size_usd"]
    if not covered(cal, coin) or (not cal.get("size_samples", True) and not cal.get("legacy")) or cal.get("fills_with_book", ENOUGH) < ENOUGH:
        return max(1.0, k), max(STARTER_SIZE_USD, size)
    return k, size


def uses_starter(cal, coin):
    """Only assumptions change the volume rule, including an unseen coin on a measured desk."""
    if "volume_assumed" in cal:  # worker projection without the measurement tables
        return cal["volume_assumed"]
    return bool(cal.get("starter")) or not covered(cal, coin)


def coin_costs(cal, coin):
    """The pricing inputs a worker needs, without any other coin's measurements."""
    name = base(coin)
    half = cal["half_spread_bps"]
    out = {k: cal[k] for k in ("fee_taker_bps", "fee_maker_bps", "default_half_spread_bps")}
    out["half_spread_bps"] = {name: half[name]} if name in half else {}
    out["k"], out["size_usd"] = impact_inputs(cal, coin)
    out["starter"] = uses_starter(cal, coin)
    out["real"] = {kind: {k: rows[k] for key in keys if (k := f"coin:{name}|{key}") in rows}
                   for kind, keys in STARTER_ROWS.items() for rows in [cal.get("real", {}).get(kind, {})]}
    return out


def side_cost(cal, coin, day, wild, volume, price_range):
    k, size = impact_inputs(cal, coin)
    known = volume is not None and math.isfinite(volume) and volume > 0
    if not known and uses_starter(cal, coin):
        if day is None or not math.isfinite(day) or day <= 0:
            return NAN, NAN
        volume, known = day / 1440, True
    spread = half_spread(cal, coin, day if known else 0) * widened(wild)
    if price_range == 0 and uses_starter(cal, coin):
        price_range = spread
    impact = price_range * math.sqrt(size / volume) if known else 0.0
    return spread, k * (spread + impact)


class Costs:
    """The simulated costs on one coin's 1-minute candles. i is the decision candle: a market order goes out after it."""

    def __init__(self, cal: Dict[str, Any], coin: str, c1: List[Dict[str, Any]]):
        self.c1, self.coin, self.cal = c1, coin, cal
        self.assumed = uses_starter(cal, coin)
        self.k, self.size = impact_inputs(cal, coin)
        self.taker, self.maker = taker_fee_bps(cal, coin), cal["fee_maker_bps"]
        self.range, self.volume = [0.0], [0.0]   # running totals of the 1m range (bps) and the volume traded (USD)
        self.delayed = []
        for i, b in enumerate(c1):
            if self.assumed and "ts" in b and (known := b.get("known_ms") or b.get("available_ms") or 0) > b["ts"] + M1:
                self.delayed.append((i, known))
            self.range.append(self.range[-1] + (b["h"] - b["l"]) / b["c"] * 1e4)
            amount = (b.get("vol") or 0) * b["c"]
            self.volume.append(self.volume[-1] + (0 if self.assumed and not (math.isfinite(amount) and amount > 0) else amount))

    def _known(self, totals, lo, i):
        total, count = totals[i + 1] - totals[lo], i + 1 - lo
        if self.delayed:
            clock = self.c1[i]["ts"] + M1
            for j in range(bisect_left(self.delayed, (lo,)), len(self.delayed)):
                at, known = self.delayed[j]
                if at > i:
                    break
                if known > clock:
                    total -= totals[at + 1] - totals[at]
                    count -= 1
        return total, max(1, count)

    def _mean(self, totals: List[float], i: int, n: int) -> float:
        total, count = self._known(totals, max(0, i + 1 - n), i)
        return total / count

    def day_usd(self, i: int) -> float:
        """What traded in the 24 hours up to the close of candle i, in USD."""
        return self._mean(self.volume, i, 1440) * 1440

    def _impact(self, i):
        volume, price_range = self._mean(self.volume, i, 60), self._mean(self.range, i, 60)
        day = self.day_usd(i)
        if self.assumed:
            if self._known(self.volume, i, i)[0] <= 0:
                # Use the known turnover in the actual day, including gaps, never a later candle.
                lo = max(0, i + 1 - 1440)
                if "ts" in self.c1[i]:
                    lo = bisect_left(self.c1, self.c1[i]["ts"] - 1439 * M1, lo, i + 1, key=lambda b: b["ts"])
                total, _ = self._known(self.volume, lo, i)
                volume = total / 1440
                if total <= 0:
                    day = 0.0
            if price_range == 0:
                price_range = self._mean(self.range, i, 1440)
        return day, volume, price_range

    def _side(self, i):
        """Half the spread at the close of candle i, in bps."""
        day = self._mean(self.range, i, 1440)
        wild = math.sqrt(self._mean(self.range, i, 15) / day) if day > 0 else 1.0
        traded, volume, price_range = self._impact(i)
        return side_cost(self.cal, self.coin, traded, min(max(wild, 0.5), 3.0), volume, price_range)

    def spread(self, i: int) -> float:
        return self._side(i)[0]

    def side(self, i: int) -> float:
        """What a market order pays besides the fee: half the spread and the impact, times k."""
        return self._side(i)[1]

    def round_trip(self, i: int) -> float:
        return 2 * (self.taker + self.side(i))

    def trade(self, i: int, d: float, net_fixed: float, fixed_round_trip: float, stop: bool = False) -> Dict[str, float]:
        """One replayed trade (d: +1 long, -1 short; net_fixed: its result with the fixed costs) under simulated costs:
        entered at the market, and by a limit order of each wait (NaN when that one was not filled). B137: the entry
        pays the worse of the model and Live's real slip, a stop exit Live's real stop slip, the fee Live's real fee."""
        return costs_of(self.cal, self.coin, self.at(i), d, net_fixed, fixed_round_trip, stop)

    def at(self, i: int) -> Dict[str, float]:
        """the candle numbers of decision candle i that the costs need, without the calibration: a replayed trade
        keeps them, and its costs are worked out again under each newer calibration (costs_of) without a replay."""
        day = self._mean(self.range, i, 1440)
        wild = math.sqrt(self._mean(self.range, i, 15) / day) if day > 0 else 1.0
        traded, volume, price_range = self._impact(i)
        out = {"wild": min(max(wild, 0.5), 3.0), "range60": price_range,
               "volume60": volume, "close": self.c1[i]["c"], "open": self.c1[i + 1]["o"]}
        for wait in WAITS:   # a limit is filled when any candle of the wait passes it: the lowest low or highest high
            after = self.c1[i + 1:i + 1 + wait]
            out[f"low{wait}"] = min((b["l"] for b in after), default=NAN)
            out[f"high{wait}"] = max((b["h"] for b in after), default=NAN)
        out["day_usd"] = traded
        return out


AT = ("wild", "range60", "volume60", "close", "open", *(f"{k}{w}" for w in WAITS for k in ("low", "high")), "day_usd")


def taker_fee_bps(cal: Dict[str, Any], coin: str) -> float:
    return max(cal["fee_taker_bps"], real_bps(cal, "fee", coin, "all")[0] or 0.0)


def costs_of(cal: Dict[str, Any], coin: str, at: Dict[str, float], d: float, net_fixed: float, fixed_round_trip: float,
             stop: bool = False, *, components=False) -> Dict[str, float]:
    """Costs.trade from the candle numbers Costs.at kept, the same sums in the same order."""
    # The legacy replay also prices resting orders. An unrelated coin's tariff cannot discount either fee.
    if ((cal["fee_taker_bps"] < TAKER_BPS or cal["fee_maker_bps"] < MAKER_BPS)
            and real_bps(cal, "fee", coin, "all")[1] == "starter"):
        cal = {**cal, "fee_taker_bps": max(cal["fee_taker_bps"], TAKER_BPS),
               "fee_maker_bps": max(cal["fee_maker_bps"], MAKER_BPS)}
    spread, side = side_cost(cal, coin, at.get("day_usd"), at["wild"], at.get("volume60"), at["range60"])
    if not math.isfinite(side) and uses_starter(cal, coin):
        return {**dict.fromkeys(COLUMNS, NAN), "skip_reason": NO_VOLUME, "costs_bps": {}}
    way = "long" if d > 0 else "short"
    real_in = real_bps(cal, "entry", coin, f"{way}|market")[0]
    real_out = real_bps(cal, "stop", coin, way)[0] if stop else None
    taker = taker_fee_bps(cal, coin)
    gross = net_fixed + fixed_round_trip   # funding stays in
    out = {"net_sim_bps": gross - 2 * taker - max(side, real_in or 0.0) - side - (real_out or 0.0)}
    if components:
        spread_paid = impact_inputs(cal, coin)[0] * spread * 2
        out["costs_bps"] = {"fees": 2 * taker, "spread": spread_paid,
                            "slippage": max(side, real_in or 0.0) + side + (real_out or 0.0) - spread_paid}
    market = at["open"]
    limit = at["close"] * (1 - d * spread / 1e4)
    for wait in WAITS:
        filled = at[f"low{wait}"] < limit if d > 0 else at[f"high{wait}"] > limit
        out[f"limit{wait}_bps"] = (gross - (cal["fee_maker_bps"] + cal["fee_taker_bps"] + side)
                                   + d * (market - limit) / market * 1e4 if filled else NAN)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate the cost model from the bot's logs (read-only).")
    ap.add_argument("--logs", type=Path, default=ROOT / "logs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "training")
    a = ap.parse_args(argv)
    cal = measure(a.logs, a.out_dir)
    print("\n".join(describe(cal)), flush=True)
    print(f"In use: {a.out_dir / 'fill_calibration.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
