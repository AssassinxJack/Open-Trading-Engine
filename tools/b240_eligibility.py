"""Report eligibility for active Demo versions and bound accounts using reconciled equity, funding, gate receipts, and exit parity; Live routing has its own report."""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from engine.demo import compass_journal
from log_io import append_jsonl, read_jsonl
from state import atomic_write
from tools import b240_gates, demo_accounts, demo_equity, demo_live_shadow as shadow, manifest, paper_experiments

FUNDING = "funding_settled.json"   # Ledger in logs/paper_lab (paper_lab.FUNDING_LEDGER)
LOOK_S = 3600   # One look per hour while a version or a normal account is active
HOME = "logs/paper_lab/b240"
REPORT = HOME + "/live_eligibility.json"   # never the installed logs/paper_lab/live_eligibility.json (Live's router)
WINDOWS = HOME + "/windows.jsonl"          # every failed evidence window, on record
GATES = ("b152", "forward", "b41")
MINUTE_MS = 60_000
ROUTE = "Live follows the one best normal account that passes this check, switching only while flat (B240 part 2)"
VERDICTS = ("qualified", "not qualified", "insufficient")


def _active(out):
    try:
        registry = paper_experiments.Registry(out)
    except (OSError, ValueError, KeyError, TypeError):
        return None, []
    return registry, [r for r in registry.latest.values() if r.get("cohort") != "legacy" and r.get("status") == "active"
                      and not paper_experiments.live_blocked(r)]   # Never-Live versions never qualify


def choose(root, now, records):
    """One look per hour while a version or a bound normal account is active in Demo."""
    out = Path(root) / "logs" / "paper_lab"
    if not _active(out)[1] and not demo_accounts.active(out):
        return None
    return {"event_id": f"b240_eligibility:{int(now) // LOOK_S}", "reason": "B240 report-only Live qualification look",
            "family": None, "action": "report", "evidence": {}, "observed_s": int(now)}


def _rows(path):
    try:
        return list(read_jsonl(path))
    except OSError:
        return []


def _check(gaps, label, fn, *args):
    try:
        return fn(*args)
    except ValueError as error:
        gaps.append(f"{label}: {error}")
    except (AttributeError, KeyError, TypeError, OverflowError, ArithmeticError):
        gaps.append(f"{label}: missing or malformed evidence")
    return None


def _technical(registry, record, binding):
    """The lab's own smoke check at admission is the technical gate (tools/paper_lab.py admit)."""
    passed = [e for e in registry.events if e.get("id") == record["id"] and e.get("status") == "active"
              and e.get("reason") == "passed smoke checks" and e.get("started_ms") == record.get("started_ms")]
    if not passed:
        return None
    return {"status": "passed", "binding": binding, "evidence_id": manifest.digest(passed[-1]), "at_ms": passed[-1]["at_ms"]}


def _mark_gaps(every, start_ms, asof_ms):
    """The earliest of a cadence break and an unpriced mark (neither masks the other)."""
    inside = [r for r in every if isinstance(r.get("at_ms"), int) and start_ms <= r["at_ms"] <= asof_ms]
    found = [(a["at_ms"], f"Demo's equity marks stopped for {(b['at_ms'] - a['at_ms']) // MINUTE_MS} minutes")
             for a, b in zip(inside, inside[1:]) if b["at_ms"] - a["at_ms"] > demo_equity.MAX_GAP_MS]
    found += [(r["at_ms"], "a mark without a price") for r in inside if r.get("equity") is None]
    return min(found) if found else (None, None)


def _funding_gaps(out, record, every, start_ms, asof_ms):
    """(the first dated funding gap in the window, why): a closed trade or a mark's positions."""
    held = [(r["at_ms"], r.get("held")) for r in every if isinstance(r.get("at_ms"), int) and start_ms <= r["at_ms"] <= asof_ms]
    return min((g for g in _funding(out, record, start_ms, asof_ms, None, held) if g[0] is not None),
               default=(None, None))


def _window(out, record, every, start_ms, asof_ms):
    """Return the current evidence window start, any reason it is unavailable, and the windows ended by gaps."""
    failed, checked = [], start_ms
    while True:
        found = [g for g in (_mark_gaps(every, checked, asof_ms), _funding_gaps(out, record, every, checked, asof_ms))
                 if g[0] is not None]
        if not found:
            return start_ms, None, failed
        at, why = min(found)
        failed.append({"start_ms": start_ms, "gap_ms": at, "why": why})
        after = (at // MINUTE_MS + 1) * MINUTE_MS
        nxt = next((r["at_ms"] for r in every if isinstance(r.get("at_ms"), int) and after <= r["at_ms"] <= asof_ms
                    and r.get("flat") is True and r.get("equity") is not None), None)
        if nxt is None:
            return None, (f"window: a gap at {at} ({why}) ended the evidence window; a new one starts at the next "
                          "verified flat mark"), failed
        start_ms, checked = nxt, nxt // MINUTE_MS * MINUTE_MS


def _keep_windows(root, record, failed):
    """Each failed window once in logs/paper_lab/b240/windows.jsonl."""
    path = Path(root) / WINDOWS
    seen = {(r.get("id"), r.get("start_ms"), r.get("gap_ms")) for r in _rows(path)}
    new = [{"id": record["id"], **w} for w in failed if (record["id"], w["start_ms"], w["gap_ms"]) not in seen]
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        with append_jsonl(path, sync=True) as fh:
            fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in new)


def _funding(out, record, start_ms, asof_ms, closes_marked, held_marks):
    """[(when or None, why)] the net equity cannot be certified yet: a closed trade or a position held at any mark whose
    funding ledger has not proven (finding 4: each mark's own positions against the settlements due through
    that mark, so a late debit cannot hide an earlier drop). The closes are the journal's unique closes in the window,
    reconciled to the count the equity marks hold (closes_marked None: not checked). dated where it
    can be (a close, a mark), so the window ends there."""
    ledger = paper_experiments.read(out / FUNDING, {})
    if record.get("source") == "account":
        trades = [t for t in paper_experiments.json_lines(out / "trades.jsonl") if t.get("account") == record.get("name")]
    else:
        trades = [t for t in compass_journal.read_trades(out)
                  if t.get("experiment_id") == record["id"]]
    # A close at the window's start is in its first mark already (the close that flattened the account)
    closed = [t for t in trades if isinstance(t.get("closed_ms"), int) and start_ms < t["closed_ms"] <= asof_ms]
    unique = {(t.get("inst"), t.get("opened_ms"), t["closed_ms"], t.get("side")): t for t in closed}
    why = []
    if len(unique) != len(closed):
        seen = set()
        twice = [t["closed_ms"] for t in closed if (k := (t.get("inst"), t.get("opened_ms"), t["closed_ms"], t.get("side")))
                 in seen or seen.add(k)]
        why.append((min(twice), f"the trade journal repeats {len(closed) - len(unique)} closes"))
    if closes_marked is None:
        pass   # the dated pass (_funding_gaps) does not count closes
    elif len(unique) != closes_marked:
        why.append((None, f"the trade journal holds {len(unique)} of the {closes_marked} closes its equity history counted"))
    if bad := [t["closed_ms"] for t in unique.values() if not paper_experiments.funding_proven(t, ledger)]:
        why.append((min(bad), f"funding of {len(bad)} closed trades not proven yet"))
    spot = ((record.get("config") or {}).get("market") or (record.get("definition") or {}).get("market")) == "spot"
    for at_ms, held in held_marks or []:
        if not isinstance(held, list):
            why.append((at_ms, f"the mark at {at_ms} does not list its open positions"))
            break
        if not spot and (bad := sum(not _open_funding(p, ledger, at_ms) for p in held)):
            why.append((at_ms, f"funding of {bad} positions held at the mark at {at_ms} not proven through that mark"))
            break
    if not held_marks:
        why.append((None, "no equity mark in the window"))
    return why


def _open_funding(p, ledger, asof_ms):
    """A held position's funding is proven to asof_ms: the ledger covers its whole hold to asof_ms (no next settlement,
    at the ledger's own spacing or one hour, can lie unseen before it) and the position was charged exactly the
    settlements due after its open and up to asof_ms."""
    cover, opened = ledger.get(p.get("inst")) if isinstance(p, dict) else None, (p or {}).get("opened_ms")
    if not isinstance(cover, dict) or not isinstance(opened, int) or cover.get("from_ms", opened + 1) > opened:
        return False
    slots = sorted(t for t in cover.get("slots") or () if isinstance(t, int))
    step = min((b - a for a, b in zip(slots, slots[1:])), default=3_600_000)
    seen = sorted(int(t) for t in p.get("funding_events") or ())
    return asof_ms - cover.get("through_ms", 0) < step and [t for t in slots if opened < t <= asof_ms] == seen


def _number(x):
    try:
        v = Decimal(str(x))
    except (InvalidOperation, ValueError):
        return None
    return v if v.is_finite() else None


def row_problem(row, current=None, now_ms=None):
    """Why a report row cannot be used as it stands, or None. Every row needs its verdict, binding, equity, gaps and
    failed-gate fields; a qualified one also (finding 5) finite numbers inside both bounds (net return above 5%, worst
    drop from a positive start below 5%), the binding Demo runs now (current) and a current cutoff (now_ms: its last
    mark at most two looks old). Readers (the dashboard) call it
    too, so a malformed, stale or hand-edited row is never shown or used as qualified."""
    if not isinstance(row, dict):
        return "not a row"
    if row.get("verdict") not in VERDICTS:
        return "no verdict"
    if not all(isinstance(row.get(k), list) and all(isinstance(x, str) for x in row[k]) for k in ("gaps", "failed")):
        return "gaps or failed gates missing"
    if not all(k in row for k in ("binding", "equity")):
        return "binding or equity field missing"
    if row["verdict"] != "qualified":
        return None
    eq, b = row["equity"], row["binding"]
    if not (isinstance(b, dict) and all(b.get(k) is not None for k in demo_equity.BOUND) and b.get("id") == row.get("id")):
        return "binding incomplete"
    if current is not None and b != current:
        return "not the binding Demo runs now"
    nums = [_number((eq or {}).get(k)) if isinstance(eq, dict) else None
            for k in ("start_equity", "net_return_pct", "worst_loss_from_start_pct")]
    if not (isinstance(eq, dict) and eq.get("profit_pass") is True and eq.get("loss_pass") is True
            and None not in nums and not isinstance(eq.get("net_return_pct"), bool)):
        return "equity not certified"
    start, ret, loss = nums
    if not (start > 0 and ret > 100 * Decimal(shadow.PROFIT.numerator) / shadow.PROFIT.denominator
            and 0 <= loss < 100 * Decimal(shadow.LOSS.numerator) / shadow.LOSS.denominator):
        return "equity outside the owner's bounds"
    asof = row.get("asof_ms")
    if type(asof) is not int or (now_ms is not None and not 0 <= now_ms - asof <= 2 * LOOK_S * 1000):
        return "its cutoff is not current"
    if row["gaps"] or row["failed"]:
        return "a qualified row with gaps or failed gates"
    return None


def _evidence(root, registry, record, now_ms):
    """Everything but the gates (the gates are judged after every look is on record)."""
    root, out = Path(root), Path(root) / "logs" / "paper_lab"
    gaps = []
    every = demo_equity.marks(out, record)
    timed = [r["at_ms"] for r in every if type(r.get("at_ms")) is int]
    asof_ms = timed[-1] if timed else now_ms
    if not timed:   # round 7, fix D: no mark, no cutoff
        gaps.append("cutoff: uncertified (no equity mark yet)")
    elif now_ms - asof_ms > demo_equity.MAX_GAP_MS:   # a stale mark certifies nothing now
        gaps.append(f"equity: the last mark is {(now_ms - asof_ms) // 60_000} minutes old (Demo's marks are not current)")
    account_kind = record.get("source") == "account"
    row = {"id": record["id"], "name": record.get("name"), "kind": record.get("kind"), "strategy": record.get("strategy"),
           "policy_hash": record.get("policy_hash"), "started_ms": record.get("started_ms"), "asof_ms": asof_ms,
           "source": record.get("source", "b179"), "binding": None, "equity": None}
    if account_kind:   # phase 1: evidence only, nothing routed
        row["route"] = ROUTE
    binding = _check(gaps, "binding", demo_accounts.binding if account_kind else shadow._binding, record, asof_ms)
    equity = None
    if binding is not None:
        row["binding"] = binding
    if binding is not None and timed:
        start_ms, why = demo_equity.start_of(out, record)
        failed_windows = []
        if start_ms is not None:
            start_ms, why, failed_windows = _window(out, record, every, start_ms, asof_ms)
            _keep_windows(root, record, failed_windows)
        row["window"] = {"start_ms": start_ms, "asof_ms": asof_ms, "failed": failed_windows}
        if start_ms is None:
            gaps.append(f"equity: {why}" if not why.startswith("window") else why)
        else:
            account = demo_equity.window(out, record, start_ms, asof_ms)
            gaps += [f"equity: {p}" for p in account["problems"]]
            unfunded = [] if account["problems"] else _funding(out, record, start_ms, asof_ms, account["closes_marked"],
                                                               account["held_marks"])
            gaps += [f"equity: {w}" for _at, w in unfunded]
            if not account["problems"] and not unfunded:
                equity = row["equity"] = _check(gaps, "equity", shadow._equity, account, record, binding, asof_ms)
                if equity is not None:
                    equity = {**equity, "start_ms": start_ms}
    return {"record": record, "row": row, "gaps": gaps, "binding": binding, "equity": equity, "asof_ms": asof_ms}


def _judge(root, registry, state, now_ms, snap):
    """The gates against one ledger snapshot (b240_gates.snapshot, taken after every look), and the verdict."""
    record, row, gaps, binding, equity, asof_ms = (state[k] for k in ("record", "row", "gaps", "binding", "equity",
                                                                      "asof_ms"))
    account_kind = record.get("source") == "account"
    receipts = {}
    if binding is not None:
        receipts = b240_gates.write(root, record, binding, now_ms, equity, asof_ms, snap)
        receipts["technical"] = (demo_accounts.technical(record, binding) if account_kind
                                 else _technical(registry, record, binding))
        missing = [n for n in ("technical", *GATES) if not receipts.get(n)]
        gaps += [f"{n} gate: {receipts['gaps'].get(n) or 'no receipt bound to this version'}" for n in missing]
        if not missing:
            _check(gaps, "gates", b240_gates.check if account_kind else shadow._gates, receipts, binding, asof_ms)
        row["shared_risk"] = "enforced at admission (B220)"
    failed = [f"{n} gate: {why}" for n, why in sorted((receipts.get("failed") or {}).items())] if binding else []
    if equity is not None:
        if not equity["profit_pass"]:
            failed.append(f"net total account return must exceed {float(shadow.PROFIT):.0%}")
        if not equity["loss_pass"]:
            failed.append("worst loss from starting equity must be below 5%")
    row["verdict"] = "not qualified" if failed else "insufficient" if gaps else "qualified"
    row["failed"], row["gaps"] = failed, gaps
    return row


def run(root, event, now):
    """Write report for this look. Report only: it never admits, and it never writes the installed report."""
    root = Path(root)
    now_ms = int(now * 1000)
    registry, active = _active(root / "logs" / "paper_lab")
    if registry is None:
        return "failed"
    accounts = demo_accounts.active(root / "logs" / "paper_lab").values()
    versions = {}
    states = [_evidence(root, registry, r, now_ms) for r in sorted([*active, *accounts], key=lambda r: r["id"])]
    for st in states:   # Every look on record first...
        if st["binding"] is not None:
            b240_gates.look(root, st["record"], st["binding"], st["equity"], st["asof_ms"])
    snap = b240_gates.snapshot(root)   # ... then one many-tests correction for every row
    for st in states:
        r = st["record"]
        row = versions[r["id"]] = _judge(root, registry, st, now_ms, snap)
        if row["verdict"] == "qualified" and (why := row_problem(row, row["binding"], now_ms)):
            row["verdict"], row["gaps"] = "insufficient", [*row["gaps"], f"report row: {why}"]
    counts = {v: sum(row["verdict"] == v for row in versions.values()) for v in VERDICTS}
    doc = {"schema": 1, "made_ms": now_ms, "report_only": True, "admits": False, "counts": counts, "versions": versions,
           "inputs": {"gates": b240_gates.HOME + "/<id>.json"}}
    (root / REPORT).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(root / REPORT, json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
    return "done"
