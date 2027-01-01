"""Append marked equity and funding evidence for each Demo version, anchoring an incomplete history at its first priced flat mark."""
from __future__ import annotations

import json
from pathlib import Path

from log_io import append_jsonl, read_jsonl

MAX_GAP_MS = 6 * 60_000   # paper_lab saves its books at least every 5 minutes while Demo runs; a longer gap is a break
BOUND = ("id", "policy_hash", "frozen_ms", "started_ms")


def path(out, cid):
    return Path(out) / "equity" / f"{cid}.jsonl"


def _binding(record):
    return {k: record.get(k) for k in BOUND}


def _append(file, row):
    file.parent.mkdir(parents=True, exist_ok=True)
    with append_jsonl(file) as fh:
        fh.write(json.dumps(row, allow_nan=False) + "\n")
        fh.flush()


def _rows(file):
    try:
        return list(read_jsonl(file, damaged={"corrupt": True}))
    except OSError:
        return []


def start(out, record, equity, trades=0):
    """Seq 0 at the version's start, written at admission right after the account and the registry were committed.
    trades: the account's closed-trade count then (a new account has none)."""
    file = path(out, record["id"])
    if file.exists():
        return False
    _append(file, {"binding": _binding(record), "anchored": True})
    _append(file, {"seq": 0, "at_ms": record["started_ms"], "equity": equity, "open": 0, "exposure": 0.0,
                   "trades": trades, "flat": True, "held": []})
    return True


def mark(out, record, acct, equity, now):
    """One mark after a durable save of the lab's books. A version without a history gets an unanchored one, and an
    unanchored history its fresh anchor at the first priced mark taken while flat."""
    file = path(out, record["id"])
    rows = _rows(file)
    if not rows:
        _append(file, {"binding": _binding(record), "anchored": False, "at_ms": now,
                       "reason": "history began after the version started"})
        rows = [{}]
    flat = not acct.get("positions") and not acct.get("orders")
    if (rows[0].get("anchored") is not True and equity is not None and flat
            and not any(r.get("anchor") is True for r in rows)):   # Only while flat
        _append(file, {"anchor": True, "at_ms": now, "equity": equity, "trades": acct.get("trades"),
                       "reason": "B240 fresh anchor: evidence starts here, from this equity"})
    row = {"seq": sum(1 for r in rows if "seq" in r), "at_ms": now, "equity": equity, "open": len(acct["positions"]),
           "exposure": sum(p["notional"] for p in acct["positions"]), "trades": acct.get("trades"),
           "held": held(acct), "flat": flat}
    capital = record.get("capital") or {"money": record.get("start_balance"), "since_ms": record.get("started_ms")}
    if any(acct.get(k) != v for k, v in capital.items()):
        row["reset"] = "the account's capital or start differs from its registry record"
    _append(file, row)


def held(acct):
    """The open positions this mark's equity holds, with the funding settlements each was charged, so
    the evaluator proves their funding from the mark itself, never from Demo's book read later."""
    return [{"inst": p.get("inst"), "opened_ms": p.get("opened_ms"),
             "funding_events": sorted(int(t) for t in p.get("funding_events") or {})}
            for p in acct.get("positions") or []]


def evidence(out, record, asof_ms=None):
    """The `account` argument of tools/demo_live_shadow.report for this version, with the problems that make it incomplete.
    This reader also serves the Live routing report."""
    rows, binding = _rows(path(out, record["id"])), _binding(record)
    head, marks = (rows[0] if rows else {}), [r for r in rows[1:] if "seq" in r]
    if asof_ms is not None:
        marks = [r for r in marks if isinstance(r.get("at_ms"), int) and r["at_ms"] <= asof_ms]
    problems = []
    if not rows:
        problems.append("no equity history")
    elif head.get("binding") != binding:
        problems.append("history belongs to another version binding")
    elif head.get("anchored") is not True:
        problems.append("history began after the version started")
    if any(r.get("corrupt") for r in rows):
        problems.append("unreadable history line")
    if any(r.get("equity") is None for r in marks):
        problems.append("a mark without a price")
    if [r["seq"] for r in marks] != list(range(len(marks))):
        problems.append("history sequence broken")
    return {"binding": binding, "experiment_id": record["id"], "source": "b179_demo", "complete": not problems,
            "net_marked": True, "cash_flows": [], "resets": [r["reset"] for r in marks if r.get("reset")],
            "marks": [{"seq": r["seq"], "at_ms": r["at_ms"], "equity": r["equity"]} for r in marks],
            "max_gap_ms": MAX_GAP_MS, "problems": problems}


def marks(out, record):
    """Every mark of this version's history (seq rows, in file order); [] when there is none."""
    return [r for r in _rows(path(out, record["id"]))[1:] if "seq" in r]


def start_of(out, record):
    """(at_ms, None) of the first evidence mark: the binding's seq 0 of an anchored history or the fresh anchor's
    mark of an unanchored one; (None, why) when there is none yet."""
    rows = _rows(path(out, record["id"]))
    if not rows:
        return None, "no equity history"
    if rows[0].get("anchored") is True:
        return record.get("started_ms"), None
    fresh = next((r for r in rows if r.get("anchor") is True), None)
    return (fresh["at_ms"], None) if fresh else (None, "history began after the version started")


def window(out, record, since_ms, asof_ms=None):
    """The `account` argument of demo_live_shadow._equity for the evidence window that starts at the mark taken at
    since_ms (start_of, or the first verified flat mark after a gap), with seq counted from 0 there. Its equity is
    the window's start ("anchor") unless the window starts at the binding. Also: closes_marked (closes from the start
    to the last mark, from the marks' trade counts) and held_marks [(at_ms, held)] of every mark, for the funding
    proof of each mark."""
    rows, binding = _rows(path(out, record["id"])), _binding(record)
    head = rows[0] if rows else {}
    every = [r for r in rows[1:] if "seq" in r]
    problems = []
    if not rows:
        problems.append("no equity history")
    elif head.get("binding") != binding:
        problems.append("history belongs to another version binding")
    if any(r.get("corrupt") for r in rows):
        problems.append("unreadable history line")
    if [r["seq"] for r in every] != list(range(len(every))):
        problems.append("history sequence broken")
    inside = [r for r in every if isinstance(r.get("at_ms"), int) and since_ms is not None and r["at_ms"] >= since_ms
              and (asof_ms is None or r["at_ms"] <= asof_ms)]
    first = inside[0] if inside else None
    if first is None or first["at_ms"] != since_ms:
        problems.append("no mark at the window's start")
    elif not (first.get("flat") is True or (head.get("anchored") is True and since_ms == record.get("started_ms"))):
        problems.append("the window's first mark is not a verified flat mark")
    if any(r.get("equity") is None for r in inside):
        problems.append("a mark without a price")
    at_binding = head.get("anchored") is True and since_ms == record.get("started_ms")
    anchor = None if at_binding or first is None else {"at_ms": first["at_ms"], "equity": first["equity"]}
    base, end = (first or {}).get("trades"), (inside[-1].get("trades") if inside else None)
    counted = all(type(t) is int for t in (base, end)) and end >= base
    return {"binding": binding, "experiment_id": record["id"], "source": "b179_demo", "complete": not problems,
            "net_marked": True, "cash_flows": [], "resets": [r["reset"] for r in inside if r.get("reset")],
            "marks": [{"seq": k, "at_ms": r["at_ms"], "equity": r["equity"]} for k, r in enumerate(inside)],
            "max_gap_ms": MAX_GAP_MS, "problems": problems, **({"anchor": anchor} if anchor else {}),
            "closes_marked": end - base if counted else None,
            "held_marks": [(r["at_ms"], r.get("held")) for r in inside]}
