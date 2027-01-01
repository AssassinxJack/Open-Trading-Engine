"""One report of what Training research did and what each machine accomplished, kept apart
from the actual Live account result. Read only, from the Engine's own files; no exchange calls.

  windows    the latest completed full round and the previous seven complete UTC days (00:00 to 00:00)
  batches    research_batches.progress: each declared batch, its range and counts that add up, retries apart
  machines   per PC from the worker-attempt store (B263 proof of work): attempts, accepted unique work,
             timeouts, failures, Worker_local fallback, measured worker-hours and accepted units per measured worker-hour;
             CPU, RAM and GPU only when a heartbeat measured them, else unknown. Before the first B263 line, the
             entry-search run receipts and the round's stage receipts stand in, labelled as older receipts
  research   screens, unique recipes and recipe-coin evaluations, coins and dates covered, repeats refused, failures,
             and how many recipes reached the frozen comparison on unseen data
  candidate  one real recipe from generation to disposition: parent, exact change, coins and dates, after-cost result
             beside its unchanged control and the B248 TradingView benchmark (with its comparability), and its status
  live       B254's definition: whole-account marked equity at the 00:00 UTC day boundary, money moved in or out
             taken out, per complete day; days meeting the +1.00% objective and the compounded result, apart.
             The objective is a yardstick, never a rule; a simulated result never stands in for it
  queue      what the scheduler waits on now and since when

  .venv\\Scripts\\python.exe tools\\research_report.py [--write]
Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.learning import scheduler_store
from tools.desk_db import read_round_results
from workers.attempt_store import iter_attempts
from log_io import read_jsonl
from state import atomic_write  # noqa: E402

OUT = "logs/training/research_report.json"
DAY = 86_400
DAYS = 7
OBJECTIVE_PCT = 1.0
EDGE_S = 30 * 60       # a Live reading this close to 00:00 UTC opens or closes the day
GAP_S = 60 * 60        # a longer silence in a day's readings makes it partial
SAME_POLL_S = 30       # money_moved this soon after a Live reading came from that reading's own poll (one 10 s bills call)
MACHINES = ("worker_local", "pool_lead", "worker_peer")
ACCEPTED = ("accepted", "partial", "reused")


def _read(path):
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _lines(path):
    try:
        yield from read_jsonl(path)
    except OSError:
        return


def _num(x):
    return type(x) in (int, float)


def windows(root, now):
    day_end = int(now // DAY) * DAY
    rounds = [r for r in read_round_results(root)
              if r.get("outcome") in ("winner", "kept", "nothing") and _num(r.get("started_s")) and _num(r.get("finished_s"))]
    last = rounds[-1] if rounds else None
    return {"days": {"from_s": day_end - DAYS * DAY, "to_s": day_end, "boundary": "00:00 UTC"},
            "round": {k: last.get(k) for k in ("started_s", "finished_s", "outcome", "reason", "dispatch_id")} if last else None}


def work(root, lo, hi):
    """Per machine, from the B263 attempt lines that ended in [lo, hi). Each work id's accepted units count once."""
    rows = [r for r in iter_attempts(root, since=lo, until=hi)
            if _num(r.get("ended_s")) and lo <= r["ended_s"] < hi]
    out, seen = {}, set()
    for r in sorted(rows, key=lambda r: r["ended_s"]):
        m = out.setdefault(r.get("machine") or "unknown", {
            "attempts": 0, "accepted_units": 0, "reused_units": 0, "fallback_units": 0, "timeouts": 0, "failures": 0,
            "not_started": 0, "inputs_not_proven": 0, "seconds": 0.0, "cpu": [], "free_ram_gb": [], "gpu": [],
            "last_end_s": None, "by_kind": {}})
        m["attempts"] += 1
        m["last_end_s"] = r["ended_s"]
        outcome, units = r.get("outcome"), r.get("units") if _num(r.get("units")) else 0
        if _num(r.get("issued_s")) and r["ended_s"] >= r["issued_s"]:
            m["seconds"] += r["ended_s"] - r["issued_s"]
        if outcome == "reused":
            m["reused_units"] += units
        elif outcome in ACCEPTED and r.get("accepted"):
            # a desktop result returned twice (a retry or a late copy) counts once; Worker_local rows are its own new units
            key = (r.get("kind"), r.get("work"), r.get("part"))
            if r.get("machine") == "worker_local" or r.get("work") is None or key not in seen:
                seen.add(key)
                m["accepted_units"] += units
                m["by_kind"][r.get("kind") or "unknown"] = m["by_kind"].get(r.get("kind") or "unknown", 0) + units
                if r.get("fallback"):
                    m["fallback_units"] += units
        elif outcome in ("timeout", "deadline"):
            m["timeouts"] += 1
        elif outcome == "not started":
            m["not_started"] += 1
        elif outcome == "inputs not proven":
            m["inputs_not_proven"] += 1
        elif outcome in ("failed", "returned"):
            m["failures"] += 1
        for name, key in (("cpu", "cpu_percent"), ("free_ram_gb", "free_ram_gb"), ("gpu", "gpu_percent")):
            if _num(r.get(key)):
                m[name].append(r[key])
    for m in out.values():
        hours = m["seconds"] / 3600
        m["measured_hours"] = round(hours, 3) if m["seconds"] else None
        m["units_per_hour"] = round(m["accepted_units"] / hours, 2) if m["seconds"] else None
        for name in ("cpu", "free_ram_gb", "gpu"):
            m[name] = round(sum(m[name]) / len(m[name]), 1) if m[name] else None
    first = min((r["ended_s"] for r in iter_attempts(root, limit=1)
                 if _num(r.get("ended_s"))), default=None)
    return {"machines": out, "ledger_since_s": first}


def entry_runs(root, lo, hi):
    """Entry-search screens finished in [lo, hi), from their own receipts (these exist from before B263 too)."""
    out = []
    for path in (Path(root) / "logs" / "training" / "entry_search" / "runs").glob("*.json"):
        run = _read(path)
        if not (_num(run.get("made_s")) and lo <= run["made_s"] < hi):
            continue
        plan, workers = run.get("inputs") or {}, run.get("workers") or {}
        desk = {}
        for a in workers.get("accepted") or ():
            desk[a.get("worker")] = desk.get(a.get("worker"), 0) + len(a.get("paths") or ())
        out.append({"made_s": run["made_s"], "phase": plan.get("phase"), "markets": plan.get("markets") or [],
                    "windows": plan.get("windows") or [], "recipes": [p.get("id") for p in plan.get("proposals") or ()],
                    "worker_local_pairs": run.get("pairs_built"), "reused_pairs": run.get("pairs_reused"),
                    "desktop_pairs": desk, "desktop_deferred": workers.get("deferred"),
                    "desktop_detail": workers.get("detail") or workers.get("mode")})
    return sorted(out, key=lambda r: r["made_s"])


def research(root, lo, hi):
    runs = entry_runs(root, lo, hi)
    recipes, evaluations, coins, dates = set(), set(), set(), []
    later = set()
    for run in runs:
        for rid in run["recipes"]:
            recipes.add(rid)
            evaluations.update((rid, coin) for coin in run["markets"])
            if run["phase"] == "later":
                later.add(rid)
        coins.update(run["markets"])
        dates.extend(w for w in run["windows"] if isinstance(w, list) and len(w) == 3)
    refused = failed = 0
    for row in _lines(Path(root) / "logs" / "training" / "experiment_choice.jsonl"):
        if row.get("kind") == "entry_search" and _num(row.get("at_s")) and lo <= row["at_s"] < hi:
            refused += row.get("status") == "refused"
            failed += row.get("status") == "failed"
    # Report historical windows beyond the scheduler's recent-job view.
    # The legacy count treats a missing finish time as zero.
    try:
        jobs = scheduler_store._jobs(root, """
            SELECT id, body FROM jobs WHERE finished >= ? AND finished < ?
            UNION ALL
            SELECT id, body FROM jobs WHERE finished IS NULL AND ? <= 0 AND 0 < ?
            """, (lo, hi, lo, hi))
    except (OSError, ValueError):
        jobs = {}
    failures = sum(1 for j in jobs.values() if isinstance(j, dict) and j.get("kind") == "entry_search"
                   and (j.get("receipt") or {}).get("outcome") == "failed"
                   and lo <= ((j.get("receipt") or {}).get("finished_s") or 0) < hi)
    return {"screens": len(runs), "unique_recipes": len(recipes), "recipe_coin_evaluations": len(evaluations),
            "coins": sorted(coins), "decisions_from_ms": min((w[0] for w in dates), default=None),
            "decisions_to_ms": max((w[1] for w in dates), default=None),
            "repeats_refused": refused, "failed_screens": max(failed, failures),
            "reached_unseen_testing": len(later),
            "worker_local_pairs": sum(r["worker_local_pairs"] or 0 for r in runs),
            "desktop_pairs": {m: sum((r["desktop_pairs"] or {}).get(m, 0) for r in runs) for m in ("pool_lead", "worker_peer")},
            "runs": runs[-12:]}


def _arm(c, name):
    a = c.get(name) or {}
    return {k: a.get(k) for k in ("trades", "mean_bps", "total_bps", "first_half_mean_bps", "second_half_mean_bps")}


def _benchmark(root, markets, spans):
    from tools.channel_breakout import ADAPTATION, REFERENCE

    out = {}
    for sid in (REFERENCE, ADAPTATION):
        b = _read(Path(root) / "logs" / "training" / "research" / f"{sid}.json")
        if not b:
            out[sid] = {"status": "not computed yet"}
            continue
        w = b.get("window") or {}
        same = (b.get("universe") == markets and spans and w.get("from") == spans[0][0] and w.get("to") == spans[-1][1] - 1)
        out[sid] = {"trades": b.get("trades"), "net_bps_per_trade": b.get("net_bps_per_trade"),
                    "net_total_bps": b.get("net_total"), "coins": b.get("universe"), "window": w,
                    "comparable": bool(same),
                    "note": ("same coins and decision dates" if same else "different coins or dates: compare with care")
                    + ("; a different entry with its own stop-and-reverse exit" if sid == REFERENCE else
                       "; a different entry with the same fixed atr_1u exit, so a difference is the entry, not the exit")}
    return out


def candidate(root, studies=None):
    """One real recipe from generation to its actual disposition, the most advanced one first."""
    from tools import entry_search as es, entry_study, research_batches as rb

    train = Path(root) / "logs" / "training"
    studies = es.state(train)["studies"] if studies is None else studies
    fixed = [s for s in studies if "market_source" not in (s.get("proposal") or {}) and (s.get("comparisons") or {}).get("0.60")]
    if not fixed:
        return {"status": "no screened recipe yet"}
    reached = [s for s in fixed if s.get("later")]
    frozen = [s for s in fixed if s.get("status") == "awaiting later evidence"]
    children = [s for s in fixed if rb.generation(s["proposal"]) > 1]
    pick = (reached or frozen or children or sorted(fixed, key=lambda s: (s["comparisons"]["0.60"].get("matched") or {})
                                                     .get("total_delta_bps") or float("-inf")))[-1]
    item, screen = pick["proposal"], pick["comparisons"]["0.60"]
    by_id = {s["proposal"].get("id"): s for s in studies}
    lineage = item.get("lineage") or {}
    parent = by_id.get(lineage.get("parent_recipe"))
    run = next((r for r in entry_runs(root, 0, float("inf")) if item["id"] in r["recipes"] and r["phase"] == "screening"), {})
    markets, spans = run.get("markets") or pick.get("markets") or [], run.get("windows") or []
    later = ((pick.get("later") or {}).get("comparisons") or {}).get("0.60")
    if later:
        demo = (pick.get("later") or {}).get("demo") or {}
        disposition = ("eligible for Demo" if demo.get("status") == "eligible for Demo review" else
                       "rejected on unseen data" if later.get("status") == "rejected" else
                       "insufficient evidence on unseen data" if str(later.get("status")).startswith("insufficient") else
                       f"unseen comparison recorded: {later.get('status')}")
    elif pick.get("status") == "awaiting later evidence":
        disposition = (f"awaiting fresh data since {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime(pick['frozen_ms'] / 1000))};"
                       f" unseen decisions count from {time.strftime('%Y-%m-%d', time.gmtime(entry_study.later_start(pick['frozen_ms']) / 1000))}")
    elif screen.get("status") == "rejected":
        disposition = "rejected"
    else:
        disposition = f"insufficient evidence ({screen.get('reason')})" if str(screen.get("status")).startswith("insufficient") \
            else f"not advanced ({screen.get('status')})"
    return {"id": item["id"], "family": item["strategy"], "generation": rb.generation(item),
            "parent_recipe": lineage.get("parent_recipe"), "step_from_parent": lineage.get("step"),
            "change_from_control": {k: [item["control"].get(k), v] for k, v in item["candidate"].items()
                                    if item["control"].get(k) != v},
            "coins": markets, "decision_windows_ms": spans, "frozen_ms": pick.get("frozen_ms"),
            "after_costs": "simulated fees and slippage from the measured fill calibration plus settlement funding",
            "screen": {"status": screen.get("status"), "reason": screen.get("reason"),
                       "candidate": _arm(screen, "candidate"), "control": _arm(screen, "control"),
                       "delta_total_bps": (screen.get("matched") or {}).get("total_delta_bps")},
            "parent_screen": ({"id": parent["proposal"]["id"], "candidate": _arm(parent["comparisons"]["0.60"], "candidate"),
                               "delta_total_bps": (parent["comparisons"]["0.60"].get("matched") or {}).get("total_delta_bps"),
                               "same_dates": parent.get("markets") == pick.get("markets")}
                              if parent and (parent.get("comparisons") or {}).get("0.60") else None),
            "control": "the family's unchanged entry, same exit (atr_1u), costs, coins and dates",
            "unseen": ({"status": later.get("status"), "candidate": _arm(later, "candidate"), "control": _arm(later, "control")}
                       if later else None),
            "benchmark": _benchmark(root, markets, spans),
            "reached_unseen_testing": bool(reached),
            "disposition": disposition}


def live_days(root, lo, hi, previous=None, now=None):
    """Per complete UTC day, opening and closing marked equity, money moved and the net return. A day is kept
    as final (not re-read) once the reading window after its closing 00:00 has passed."""
    done = {d["day"]: d for d in ((previous or {}).get("days") or ()) if d.get("final")}
    days = [time.strftime("%Y-%m-%d", time.gmtime(t)) for t in range(int(lo), int(hi), DAY)]
    if all(d in done for d in days):
        rows = [done[d] for d in days]
    else:
        path = Path(root) / "logs" / "live" / "desk.sqlite"
        if not path.is_file():
            return {"status": "no Live records", "days": []}
        try:
            con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=5)
            try:
                got = con.execute("SELECT ts_ms, event, data FROM events WHERE module IN ('LOGGER', 'RISK') AND "
                                  "event IN ('equity', 'money_moved') AND ts_ms >= ? AND ts_ms < ?",
                                  (int((lo - DAY) * 1000), int((hi + DAY) * 1000))).fetchall()
            finally:
                con.close()
        except sqlite3.Error as exc:
            return {"status": f"Live records unreadable ({type(exc).__name__})", "days": []}
        marks, moved = [], []
        for ts, event, data in got:
            try:
                body = json.loads(data)
            except (TypeError, ValueError):
                continue
            if event == "equity" and _num(body.get("equity")) and body["equity"] > 0:
                marks.append((ts / 1000, float(body["equity"])))
            elif event == "money_moved" and _num(body.get("amount")):
                moved.append((ts / 1000, float(body["amount"])))
        marks.sort()
        rows = [done.get(d) or _day(marks, moved, lo + i * DAY, now) for i, d in enumerate(days)]
    measured = [d for d in rows if d["status"] == "measured"]
    growth = 1.0
    for d in measured:
        growth *= 1 + d["return_pct"] / 100
    return {"status": "ok", "definition": "whole-account marked equity, 00:00 to 00:00 UTC, money moved taken out",
            "days": rows, "measured_days": len(measured), "met_objective": sum(d["met"] for d in measured),
            "compounded_pct": round((growth - 1) * 100, 4) if measured else None,
            "objective_compounded_pct": round(((1 + OBJECTIVE_PCT / 100) ** len(measured) - 1) * 100, 4) if measured else None}


def _edge(marks, at):
    before = [m for m in marks if at - EDGE_S <= m[0] <= at]
    after = [m for m in marks if at < m[0] <= at + EDGE_S]
    return before[-1] if before else after[0] if after else None


def _holder(at, t):
    """The equity reading that already includes a transfer logged at t.
    bot.py's accounting poll logs money_moved seconds after its own reading; a scan that sees it first has no reading
    of its own, so the next reading holds it."""
    before = max((s for s in at if s <= t), default=None)
    if before is not None and t - before <= SAME_POLL_S:
        return before
    return min((s for s in at if s > t), default=float("inf"))


def _day(marks, moved, start, now=None):
    end = start + DAY
    day = time.strftime("%Y-%m-%d", time.gmtime(start))
    inside = [m for m in marks if start <= m[0] < end]
    opening, closing = _edge(marks, start), _edge(marks, end)
    stamps = [start, *(m[0] for m in inside), end]
    gap = max((b - a for a, b in zip(stamps, stamps[1:])), default=DAY)
    row = {"day": day, "readings": len(inside), "longest_gap_min": round(gap / 60),
           "final": now is None or now >= end + EDGE_S}
    if opening is None or closing is None:
        return {**row, "status": "no reading near " + ("00:00 at the start" if opening is None else "00:00 at the end"),
                "met": False}
    at = [m[0] for m in marks]
    flows = sum(a for t, a in moved if opening[0] < _holder(at, t) <= closing[0])
    net = closing[1] - opening[1] - flows
    ret = net / opening[1] * 100
    return {**row, "status": "measured" if gap <= GAP_S else f"partial (a {round(gap / 60)}-minute gap)",
            "open_equity": round(opening[1], 4), "close_equity": round(closing[1], 4), "money_moved": round(flows, 4),
            "net": round(net, 4), "return_pct": round(ret, 4), "met": gap <= GAP_S and ret >= OBJECTIVE_PCT}


def queue(root, now):
    from tools.worker_farm import controller

    try:
        poll = scheduler_store.read_poll(root)
    except (OSError, ValueError):
        poll = {}
    look = poll.get("observation") or {}
    waiting = poll.get("waiting") or {}
    try:
        machines = controller.machines(root, now)
    except (OSError, ValueError, TypeError, KeyError):
        machines = {}
    return {"reason": look.get("reason"), "since_s": waiting.get("since_s"), "observed_s": poll.get("observed_s"),
            "machines": {role: (m or {}).get("idle_reason") for role, m in machines.items()}}


def _traced(root):
    try:
        return candidate(root)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:   # one malformed study never costs the whole report
        return {"status": f"could not trace a candidate ({type(exc).__name__})"}


def build(root=ROOT, now=None, previous=None):
    from tools import research_batches

    root, now = Path(root), time.time() if now is None else now
    span = windows(root, now)
    days, rnd = span["days"], span["round"]
    round_lo, round_hi = (rnd["started_s"], rnd["finished_s"]) if rnd else (now, now)
    return {"schema": 1, "made_s": now, "windows": span,
            "batches": research_batches.progress(root, now)[-6:],
            "work": {"days": work(root, days["from_s"], days["to_s"]), "round": work(root, round_lo, round_hi)},
            "research": {"days": research(root, days["from_s"], days["to_s"]), "round": research(root, round_lo, round_hi)},
            "candidate": _traced(root),
            "live": live_days(root, days["from_s"], days["to_s"], (previous or {}).get("live"), now),
            "queue": queue(root, now)}


def write(root=ROOT, now=None):
    root = Path(root)
    report = build(root, now, _read(root / OUT))
    path = root / OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(report, allow_nan=False, default=str))
    return report


def _t(s):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(s)) if _num(s) else "unknown"


def said(report):
    """Plain lines for the Training page and the command line."""
    out = []
    for b in report.get("batches") or ():
        r, e = b["recipes"], b["evaluations"]
        out.append(f"Batch {b['id'][:8]} (generation {b['generation']}, {b['status']}): {r['total']} recipes on "
                   f"{len(b['coins'])} coins = {e['total']} recipe-coin evaluations; {r['completed']} completed, "
                   f"{r['running']} running, {r['pending']} pending, {r['failed']} failed; {b['retries']} retries."
                   + (f" Parents: {', '.join(p['strategy'] + ' ' + p['id'][:8] for p in b['parents'])}." if b["parents"] else ""))
    if not report.get("batches"):
        out.append("No declared research batch yet.")
    work_days = report["work"]["days"]
    since = work_days.get("ledger_since_s")
    machines = work_days["machines"]
    worker_local = machines.get("worker_local") or {}
    out.append(f"Last {DAYS} days: {sum((machines.get(r) or {}).get('accepted_units', 0) for r in ('pool_lead', 'worker_peer'))} accepted on "
               f"desktops; {worker_local.get('accepted_units', 0)} built on Worker_local ({worker_local.get('fallback_units', 0)} after a desktop "
               "attempt)" + ("." if since else " (attempt records start with B263; older receipts below)."))
    for role in MACHINES:
        m = work_days["machines"].get(role)
        if not m:
            out.append(f"{role.upper()}: no recorded attempts in the last {DAYS} days"
                       + ("" if since else " (attempt records start with B263)") + ".")
            continue
        rate = f"{m['units_per_hour']} accepted units per measured worker-hour" if m["units_per_hour"] is not None \
            else "worker-hours not measured"
        out.append(f"{role.upper()}: {m['attempts']} attempts, {m['accepted_units']} accepted units "
                   f"({m['fallback_units']} as fallback), {m['timeouts']} timeouts, {m['failures']} failures; {rate}; "
                   f"CPU {m['cpu'] if m['cpu'] is not None else 'unknown'}%, GPU {m['gpu'] if m['gpu'] is not None else 'unknown'}.")
    r = report["research"]["days"]
    out.append(f"Last {DAYS} days: {r['screens']} screens, {r['unique_recipes']} unique recipes, "
               f"{r['recipe_coin_evaluations']} recipe-coin evaluations on {', '.join(r['coins']) or 'no coins'}; "
               f"desktops {r['desktop_pairs']['pool_lead']} (POOL_LEAD) and {r['desktop_pairs']['worker_peer']} (Worker_peer) pairs accepted, "
               f"Worker_local built {r['worker_local_pairs']}; {r['repeats_refused']} repeats refused, {r['failed_screens']} failed screens, "
               f"{r['reached_unseen_testing']} reached unseen-data testing.")
    c = report.get("candidate") or {}
    if c.get("id"):
        out.append(f"Candidate {c['id'][:8]} ({c['family']}, generation {c['generation']}): change "
                   f"{c['change_from_control']}; {c['screen']['candidate']['trades']} trades at "
                   f"{c['screen']['candidate']['mean_bps']} bps after costs vs control {c['screen']['control']['mean_bps']}; "
                   f"{c['disposition']}." + ("" if c["reached_unseen_testing"] else
                                             " No generated candidate has reached unseen testing yet."))
    else:
        out.append(f"Candidate: {c.get('status', 'none')}.")
    live = report.get("live") or {}
    if live.get("measured_days"):
        out.append(f"Live (actual account, {live['measured_days']} measured UTC days): {live['met_objective']} met +1.00%; "
                   f"compounded {live['compounded_pct']}% against {live['objective_compounded_pct']}% for the objective.")
    else:
        out.append(f"Live: {live.get('status', 'unknown')}; no fully measured UTC day in the window.")
    q = report.get("queue") or {}
    out.append(f"Scheduler: {q.get('reason') or 'no look yet'}" + (f", since {_t(q['since_s'])}" if q.get("since_s") else "") + ".")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--write", action="store_true", help=f"also save {OUT}")
    a = ap.parse_args(argv)
    report = write(a.root) if a.write else build(a.root, previous=_read(a.root / OUT))
    print("\n".join(said(report)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
