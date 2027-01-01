"""Choose research events from observed trade and inactivity records.

The scheduler calls, every five minutes:
    choose(root, now, records) -> {event_id, reason, family, action, evidence} or None   (read only, bounded)
    run(root, event, now)      -> "done" | "skipped" | "failed"   (writes only logs/training/training_events.json)

Reasons, in this order (at most one proposal per look):
  repeated_loss   one family lost again and again in one regime: >= LOSS_MIN closed trades in LOSS_WINDOW, mean below
                  zero and >= LOSS_SHARE of them losing. Action "research".
  degrading       drift_watch's ADWIN finds a change in the family's closed results and the newer part is worse.
  new_live_close / new_demo_close  an executed close prompts review. The entry-idle check lives in demo_inactivity.
Families keep actual Live ("live:<strategy>"), actual Demo ("demo:<strategy>") apart. Hypothetical search results only appear as evidence (untested bounded candidates), never as observations. Research events carry
evidence.baseline = "b135_fixed" (the fixed reference comparison); real closed trades are only counted here, never
used as matured replay rows.

Sources, read only: Live from the experience store (data/experience/trades.jsonl: Live trades joined to their
decision-time inputs), Demo from the paper lab's own logs/paper_lab/trades.jsonl (fresh between store rebuilds), and
logs/training/evolve.json and selector_discoveries.json. A row counts only when it is closed and known at `now`
(opened <= closed <= now, a finite result); anything else is rejected and counted. Nothing reads keys or the network,
fits a model, sends an order or a notification, or touches Live.

Each event id carries its watermark (the newest close it saw), so one episode is proposed once. run() re-plans: an
event that no longer holds (a new trade arrived, a newer close exists) is a stale "skipped". A handled event (in the
audit file or in the scheduler's records) and a family still in its cooldown are never proposed again. The audit file
keeps every handled event under "events" (with observed_s), the newest receipts and the last validated result with
the sources' provenance. The scheduler holds the Training lease around run().

each research event carries evidence.cohort: the closed-loss cohort behind it (a stable cohort_id over its
trades' identities; counts of entries, exits, exit reasons, regimes, model ids where recorded; decision-time binding;
mean slippage and fees in bps; never raw inputs) and its route: B135's fixed reference, plus the Demo version for named
parity. Thin binding (fewer than LOSS_MIN or 80% of trades with a decision-time row) gives status "WAIT ..." and no
route. A routed cohort is proposed once, whichever event found it; run() keeps audit["cohorts"][cohort_id] -> event_id.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from state import atomic_write

HOUR, DAY = 3600, 86_400
ACTIVE_WINDOW = 30 * DAY
LOSS_WINDOW, LOSS_MIN, LOSS_SHARE = 7 * DAY, 10, 0.7
COOLDOWN = {"repeated_loss": 3 * DAY, "degrading": DAY, "new_live_close": 6 * HOUR,
            "new_demo_close": HOUR, "market_input_drift": 7 * DAY}
ORDER = tuple(COOLDOWN)
KEEP_EVENTS, KEEP_RECEIPTS = 500, 200
SOURCE_LIMIT, FAMILY_LIMIT = 4 << 20, 256
AUDIT = Path("logs") / "training" / "training_events.json"
SOURCES = {"live": Path("data") / "experience" / "trades.jsonl", "demo": Path("logs") / "paper_lab" / "trades.jsonl"}
LIVE_CLOSED = Path("logs/live/closed_trades.json")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _bps(t: Dict[str, Any]) -> Optional[float]:
    v = t.get("net_bps")
    if v is None and isinstance(t.get("net"), (int, float)) and isinstance(t.get("notional"), (int, float)) and t["notional"] > 0:
        v = t["net"] / t["notional"] * 1e4        # the paper lab's own rows, as experience.paper_trades computes it
    return float(v) if type(v) in (int, float) and math.isfinite(v) else None


def tail(path, size):
    """Use at most 4 MiB of each log; the first fragment and a concurrent partial final row are not observations."""
    with path.open("rb") as fh:
        skip = max(0, size - SOURCE_LIMIT)
        fh.seek(skip)
        chunk = fh.read(SOURCE_LIMIT)
    lines = chunk.split(b"\n")
    return lines[bool(skip):-1]


def _row_stamp(t: Dict[str, Any], row: Any, strategy: str) -> Optional[int]:
    """A row that names its decision (scan) time binds only to the trade it caused: the same signal ref, coin,
    strategy and side, its last closed candle before the decision, and the decision at or before the booked open.
    A row without decision_ms is older data and keeps its own ts_ms check."""
    if not isinstance(row, dict):
        return None
    if "decision_ms" not in row:
        return row.get("ts_ms")
    stamp, action = row["decision_ms"], row.get("action")
    candle, inst = row.get("candle_ms"), str(row.get("inst_id") or "")
    same = (type(stamp) is int and str(row.get("ref")) == str(t.get("ref")) == str(stamp)
            and inst.split("-")[0] == str(t.get("coin") or "") and row.get("strategy") == strategy
            and action in ("LONG", "SHORT") and action.lower() == t.get("side")
            and type(candle) is int and candle + 60_000 <= stamp)
    return stamp if same else None


def observations(root: Path, now: float) -> Dict[str, Any]:
    """Closed actual trades per family within ACTIVE_WINDOW, oldest first; future, unclosed or malformed rows rejected."""
    from tools.experience import _situation

    now_ms, since_ms = int(now * 1000), int((now - ACTIVE_WINDOW) * 1000)
    fams: Dict[str, List[Dict[str, Any]]] = {}
    rejected = {"live": 0, "demo": 0}
    provenance = {}
    seen = set()
    for kind, rel in SOURCES.items():
        path = Path(root) / rel
        try:
            st = path.stat()
        except OSError:
            continue
        provenance[rel.as_posix()] = [st.st_size, st.st_mtime_ns]
        try:
            for line in tail(path, st.st_size):
                try:
                    t = json.loads(line)
                except (ValueError, UnicodeError):
                    rejected[kind] += 1
                    continue
                if not isinstance(t, dict):
                    rejected[kind] += 1
                    continue
                if kind == "live" and t.get("source") != "live":
                    continue                      # the store also holds paper trades: Demo comes from its own log
                o, c, s = t.get("opened_ms"), t.get("closed_ms"), t.get("strategy") or (
                    str(t.get("account") or "").split(" ")[0] if kind == "demo" else None)
                if not (type(o) is int and type(c) is int and isinstance(s, str) and s and 0 < o <= c <= now_ms):
                    rejected[kind] += 1           # unclosed, future or malformed: never a label
                    continue
                if c < since_ms:
                    continue
                version = str(t.get("experiment_id") or t.get("account") or s) if kind == "demo" else ""
                identity = (kind, version, o, c, str(t.get("inst") or t.get("coin")), s, str(t.get("side")))
                if identity in seen:
                    continue
                seen.add(identity)
                row = t.get("inputs")
                stamp = t.get("decision_ms") or _row_stamp(t, row, s)
                # Legacy records without an observation timestamp retain their outcome and have unknown regime.
                regime = None
                if type(stamp) is int and 0 < stamp <= o and isinstance(row, dict):
                    try:
                        regime = _situation({**t, "strategy": s})
                    except (TypeError, ValueError, AttributeError):
                        pass
                notional = t.get("notional") if type(t.get("notional")) in (int, float) and t["notional"] > 0 else None
                fees = t.get("fees") if type(t.get("fees")) in (int, float) and math.isfinite(t["fees"]) else None
                slip = t.get("slippage_bps")
                model = t.get("model") or (row.get("model") if isinstance(row, dict) else None)
                fams.setdefault((kind, s, version), []).append(
                    {"closed_ms": c, "opened_ms": o, "bps": _bps(t), "situation": regime,
                     "id": _digest(identity)[:16], "decision_ms": stamp if regime else None,
                     "entry": str(t.get("entry") or t.get("order") or ("limit" if t.get("limit") else "market")),
                     "exit": str(t.get("exit_rule") or t.get("exit") or version or "unknown"),
                     "reason": str(t.get("exit_reason") or t.get("reason") or "unknown"),
                     "slip": slip if type(slip) in (int, float) and math.isfinite(slip) else None,
                     "fees_bps": fees / notional * 1e4 if fees is not None and notional else None,
                     "model": model if isinstance(model, str) and len(model) <= 80 else None})
        except OSError:
            rejected[kind] += 1
    for rows in fams.values():
        rows.sort(key=lambda r: r["closed_ms"])
    return {"families": fams, "rejected": rejected, "provenance": provenance}


def _untested(root: Path, strategy: str) -> int:
    """B131's bounded candidates for this strategy that the selector has not judged yet (hypothetical only)."""
    from tools.scheduler import candidate_hash

    train = Path(root) / "logs" / "training"
    seen = {candidate_hash(p.get("definition") or {}) for p in _read(train / "selector_discoveries.json").values()
            if isinstance(p, dict)}
    pop = _read(train / "evolve.json").get("population") or []
    return len({h for p in pop if isinstance(p, dict) and p.get("strategy") == strategy
                and (h := candidate_hash(p)) and h not in seen})


def _cohort(rows, kind, version) -> Dict[str, Any]:
    """The closed-loss cohort behind a research event: a stable id over its trades, counts only (no raw inputs),
    and a route to one matched B135 evaluator, or WAIT when the decision-time binding or the evidence is too thin."""
    from collections import Counter

    bound = [r for r in rows if r["decision_ms"] is not None]
    losses = [r for r in rows if r["bps"] is not None and r["bps"] < 0]
    mean = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
    models = Counter(r["model"] for r in rows if r["model"])
    out = {"cohort_id": f"b189:{_digest(sorted(r['id'] for r in rows))[:20]}", "trades": len(rows),
           # one hash per member close, so a recorded close can be checked against the cohort later
           "members": sorted(_digest(r["id"])[:20] for r in rows),
           "losses": len(losses), "first_close_ms": min(r["closed_ms"] for r in rows),
           "last_close_ms": max(r["closed_ms"] for r in rows),
           "decision_time": {"bound": len(bound), "first_ms": min((r["decision_ms"] for r in bound), default=None),
                             "last_ms": max((r["decision_ms"] for r in bound), default=None)},
           "entries": dict(Counter(r["entry"] for r in rows)), "exits": dict(Counter(r["exit"] for r in rows)),
           "exit_reasons": dict(Counter(r["reason"] for r in rows)),
           "regimes": dict(Counter(r["situation"] or "no decision row" for r in rows)),
           "costs": {"mean_slippage_bps": mean([r["slip"] for r in rows if r["slip"] is not None]),
                     "mean_fees_bps": mean([r["fees_bps"] for r in rows if r["fees_bps"] is not None])},
           "models": dict(models) if models else "WAIT: no model identity recorded at decision time",
           # B135's fixed reference for every family; a Demo family also names its own version for parity
           "route": {"evaluator": "b135_fixed", "parity": f"demo version {version}" if kind == "demo" else None}}
    if len(bound) < LOSS_MIN or len(bound) < 0.8 * len(rows):
        out["status"] = f"WAIT: {len(bound)} of {len(rows)} trades bound to a decision-time row (need {LOSS_MIN} and 80%)"
        out["route"] = None
    else:
        out["status"] = "ready"
    return out


def _event(reason, family, watermark, evidence):
    action = "research" if reason in ("repeated_loss", "degrading") and family else "review"
    scope = (reason, family, evidence.get("kind"), evidence.get("version"), evidence.get("regime"), watermark)
    eid = f"b186:{reason}:{_digest(scope)[:20]}"
    return {"event_id": eid, "reason": reason, "family": family, "action": action,
            "evidence": {"watermark_ms": watermark, **evidence}}


def proposals(root: Path, now: float) -> List[Dict[str, Any]]:
    """Every event that holds at `now`, in priority order, before handled-event and cooldown filtering."""
    from tools.drift_watch import adwin

    obs = observations(root, now)
    now_ms = int(now * 1000)
    found: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ORDER}
    for (kind, strategy, version), rows in sorted(obs["families"].items()):
        rows = rows[-FAMILY_LIMIT:]
        last = rows[-1]["closed_ms"]
        base = {"kind": kind, "version": version, "observations": "executed closes (not replay rows)",
                "rejected_rows": obs["rejected"][kind]}
        research = {**base, "baseline": "b135_fixed"}
        recent = [r for r in rows if r["closed_ms"] >= now_ms - LOSS_WINDOW * 1000 and r["bps"] is not None]
        by_regime: Dict[str, List[float]] = {}
        for r in recent:
            if r["situation"]:
                by_regime.setdefault(r["situation"], []).append(r["bps"])
        for regime, vals in sorted(by_regime.items()):
            losses = sum(v < 0 for v in vals)
            if len(vals) >= LOSS_MIN and sum(vals) < 0 and losses >= LOSS_SHARE * len(vals):
                cohort = [r for r in recent if r["situation"] == regime]
                mark = max(r["closed_ms"] for r in cohort)
                found["repeated_loss"].append(_event("repeated_loss", strategy, mark, {
                    **research, "regime": regime, "trades": len(vals), "losses": losses,
                    "mean_bps": round(sum(vals) / len(vals), 2), "window_s": LOSS_WINDOW,
                    "cohort": _cohort(cohort, kind, version)}))
        measured = [r for r in rows if r["bps"] is not None]
        vals = [r["bps"] for r in measured]
        start, dropped = adwin(vals)
        if dropped and start < len(vals):
            newer = sum(vals[start:]) / (len(vals) - start)
            if newer < dropped[0]:
                found["degrading"].append(_event("degrading", strategy, measured[start]["closed_ms"], {
                    **research, "older_mean_bps": round(dropped[0], 2), "older_trades": dropped[1],
                    "newer_mean_bps": round(newer, 2), "newer_trades": len(vals) - start, "test": "ADWIN (B28)",
                    "cohort": _cohort(measured[start:], kind, version)}))
        if kind == "demo" and last >= now_ms - LOSS_WINDOW * 1000:
            found["new_demo_close"].append(_event("new_demo_close", strategy, last, {**base, "observations_used": len(rows)}))
    raw = _read(Path(root) / LIVE_CLOSED).get("rows") or []
    recent = [row["close_ms"] for row in raw if isinstance(row, dict) and row.get("by_bot") is True
              and row.get("fully_closed") is True and type(row.get("open_ms")) is int
              and type(row.get("close_ms")) is int and 0 < row["open_ms"] <= row["close_ms"] <= now_ms
              and row["close_ms"] >= now_ms - LOSS_WINDOW * 1000]
    if recent:
        found["new_live_close"].append(_event("new_live_close", None, max(recent), {
            "kind": "live", "closed_trades": len(recent), "source": LIVE_CLOSED.as_posix(),
            "observations": "exchange-recorded closes; no decision or strategy inferred"}))
    # B167 already publishes daily, decision-time market inputs as separate series from prediction errors.
    series = _read(Path(root) / "logs/training/selector_drift.json").get("inputs")
    for name, raw_series in sorted(series.items()) if isinstance(series, dict) else ():
        if not isinstance(raw_series, list):
            continue
        points = {p[0]: p[1] for p in raw_series[-FAMILY_LIMIT:] if isinstance(p, list) and len(p) == 3
                  and type(p[0]) is int and now_ms - ACTIVE_WINDOW * 1000 <= p[0] <= now_ms
                  and type(p[1]) in (int, float) and math.isfinite(p[1]) and type(p[2]) is int and p[2] > 0}
        ordered = sorted(points)
        start, before = adwin([points[day] for day in ordered])
        if before is not None and start < len(ordered):
            after = [points[day] for day in ordered[start:]]
            found["market_input_drift"].append(_event("market_input_drift", None, ordered[start], {
                "kind": "market", "version": name, "before_mean": before[0], "after_mean": sum(after) / len(after),
                "older_days": before[1], "newer_days": len(after), "source": "B167 daily decision-time inputs"}))
    return [e for r in ORDER for e in found[r]]


def _handled(root: Path, records: Optional[Dict[str, Any]]) -> tuple:
    """Handled event ids and, for B189, cohorts already routed (one route per cohort, whatever event found it)."""
    audit = _read(Path(root) / AUDIT)
    done = set(audit.get("events") or {}) | set(audit.get("cohorts") or {})
    for job in (records or {}).values():
        if isinstance(job, dict) and job.get("state") != "failed" and isinstance(job.get("inputs"), dict):
            done |= {job["inputs"].get(k) for k in ("event_id", "cohort_id")} - {None}
    return done, audit


def _cohort_id(event) -> Optional[str]:
    cohort = event["evidence"].get("cohort")
    return cohort["cohort_id"] if isinstance(cohort, dict) and cohort.get("route") else None


def choose(root: Path, now: float, records: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """At most one small read-only proposal: the first event that is not handled and not in its family's cooldown."""
    done, audit = _handled(root, records)
    seen = [e for e in (audit.get("events") or {}).values() if isinstance(e, dict)]
    for event in proposals(root, now):
        if event["event_id"] in done or _cohort_id(event) in done:
            continue
        gap = COOLDOWN[event["reason"]]
        if any(e.get("reason") == event["reason"] and e.get("family") == event["family"]
               and e["evidence"].get("kind") == event["evidence"].get("kind")
               and e["evidence"].get("version") == event["evidence"].get("version")
               and now - float(e.get("observed_s") or 0) < gap for e in seen):
            continue
        if event["action"] == "research":
            event["evidence"]["untested_candidates"] = _untested(root, event["family"])
        return event
    return None


def run(root: Path, event: Dict[str, Any], now: float) -> str:
    """Record one handled event; idempotent. Writes only logs/training/training_events.json."""
    path = Path(root) / AUDIT
    audit = _read(path)
    audit.setdefault("schema", 1)
    events, receipts = audit.setdefault("events", {}), audit.setdefault("receipts", [])
    eid = event.get("event_id") if isinstance(event, dict) else None
    try:
        if not eid or event.get("reason") not in ORDER or eid in events:
            outcome, why = "skipped", "already handled" if eid in events else "invalid event"
        else:
            obs_prov = observations(root, now)["provenance"]
            match = next((e for e in proposals(root, now) if e["event_id"] == eid), None)
            if match is None:
                outcome, why = "skipped", "stale: no longer holds at its watermark"
            else:
                if match["action"] == "research":
                    match["evidence"]["untested_candidates"] = _untested(root, match["family"])
                events[eid] = {**match, "observed_s": now}
                if cid := _cohort_id(match):          # the input-to-result link the evaluator's receipt joins
                    audit.setdefault("cohorts", {})[cid] = {"event_id": eid, "observed_s": now}
                audit["last_valid"] = {"event_id": eid, "at_s": now, "provenance": obs_prov}
                outcome, why = "done", match["reason"]
    except Exception as e:  # noqa: BLE001  a planning error must never stop the scheduler
        outcome, why = "failed", f"{type(e).__name__}"
    receipts.append({"event_id": eid, "outcome": outcome, "why": why, "at_s": now})
    audit["receipts"] = receipts[-KEEP_RECEIPTS:]
    audit["events"] = dict(sorted(events.items(), key=lambda kv: kv[1].get("observed_s", 0))[-KEEP_EVENTS:])
    if "cohorts" in audit:
        audit["cohorts"] = dict(sorted(audit["cohorts"].items(), key=lambda kv: kv[1].get("observed_s", 0))[-KEEP_EVENTS:])
    audit["updated_s"] = now
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(audit, sort_keys=True, indent=1))
    return outcome
