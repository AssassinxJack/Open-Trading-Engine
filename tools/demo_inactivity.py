"""Why a Demo account stays a day without a trade, and when that is worth a matched search.

Reads only the paper lab's own files (logs/paper_lab) and writes only logs/training/demo_inactivity.json. It never
changes a strategy, a risk value, Live or a trade: "adjust it to make trades" is only ever an event for a matched,
separately validated search. An entry is an executed paper entry: an open position or a closed paper trade of that
account. Signals, resting orders and Training's simulated outcomes are never entries.

Scheduler interface (now is time.time in seconds, as in tools/scheduler.py):
  choose(root, now, records) -> {event_id, reason, family, action, evidence} or None
  run(root, event, now)      -> "done" | "skipped" | "failed"
  is_current(root, event, now) -> bool: same account, same frozen version, same episode, fresh evidence
note(acct, now_ms, field) is the lab's one telemetry call (tools/paper_lab.py): hourly counters saved with lab.json."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from engine.demo import compass_journal
from log_io import read_jsonl
from state import atomic_write
from tools import retrain_requests

HOUR, DAY = 3_600_000, 86_400_000     # milliseconds
IDLE_S = 86_400                       # Alert after a day without a trade.
KEEP_H = 72                           # hourly counter buckets kept per account
FRESH_MS = 15 * 60_000                # the lab saves its books at least every 5 minutes
SKEW_MS = 5 * 60_000                  # a stamp further ahead than this is not an entry
MIN_SIGNALS, VETO_SHARE = 20, 0.95    # a filter claim needs this many eligible signals and this share of them left
STALE_SHARE, STALE_MIN = 0.25, 60     # share of scanned minutes without fresh market data, over at least this many
CAP_SHARE, FAULT_SHARE, FAULT_MIN = 0.5, 0.10, 3
BENCH_S = 70 * 3600                   # a research-justified experimental version is archived after this
ARCHIVABLE = ("no genuine opportunities", "strict filter", "unexplained")   # Healthy and idle, nothing held
FAMILIES = ("breakout", "accel")      # The lab's strategies that tools/entry_signals.GRID can search; snapback and bounce
#                                       are Demo only (a test keeps this equal to that intersection)
PURE_ENTRY = ("selector", "b131")     # Frozen kinds whose gate is an entry filter; Selector policies and exit variants also change exits
COUNTS = ("obs", "stale", "sig", "veto", "cap", "fault", "rest", "approval", "execution_fault", "fill_obs")
ENDED_KEEP = 20


def note(acct, now_ms, field, n=1):
    """Count n of field (see COUNTS) in the account's hourly bucket. Bounded, never raises into the lab."""
    if n < 1:
        return
    try:
        t = acct.setdefault("tele", {"v": 1, "first_ms": now_ms, "last_ms": now_ms, "b": {}})
        t["last_ms"] = max(t.get("last_ms", 0), now_ms)
        row = t["b"].setdefault(str(now_ms // HOUR), {})
        row[field] = row.get(field, 0) + n
        for old in sorted(t["b"], key=int)[:-KEEP_H]:
            del t["b"][old]
    except (AttributeError, KeyError, TypeError, ValueError):   # shortcut: a damaged counter loses diagnostics, never a trade
        pass


def _read(path, kind):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return kind()
    return value if isinstance(value, kind) else kind()


def _lines(path):
    try:
        yield from read_jsonl(path)
    except OSError:
        return


def _ms(value, now_ms):
    """A usable epoch-ms stamp: a real int, positive, not further ahead than the clock skew allows."""
    return isinstance(value, int) and not isinstance(value, bool) and 0 < value <= now_ms + SKEW_MS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:20]


def _report_path(root):
    return Path(root) / "logs" / "training" / "demo_inactivity.json"


def _entries(lab_dir, accounts, now_ms):
    """Newest executed entry (by its opening time, never a close time) and the closed-trade count per account name, from
    open positions and the lab's trade files."""
    newest, closed, seen = {}, {}, set()
    for a in accounts:
        for p in a.get("positions") or []:
            if isinstance(p, dict) and _ms(p.get("opened_ms"), now_ms):
                newest[a["name"]] = max(newest.get(a["name"], 0), p["opened_ms"])
    for file in ("trades.jsonl", "experiment_trades.jsonl"):
        rows = compass_journal.read_trades(lab_dir) if file == "experiment_trades.jsonl" else _lines(lab_dir / file)
        for row in rows:
            name, opened = row.get("account"), row.get("opened_ms")
            key = (name, opened, str(row.get("closed_ms")), row.get("inst"))
            if isinstance(name, str) and _ms(opened, now_ms) and key not in seen:
                seen.add(key)
                newest[name] = max(newest.get(name, 0), opened)
                closed[name] = closed.get(name, 0) + 1
    return newest, closed


def _window(tele, anchor, now_ms):
    """The counters of the hourly buckets that lie wholly after the anchor and not in the future."""
    total = dict.fromkeys(COUNTS, 0)
    first, last = -(-anchor // HOUR), now_ms // HOUR
    for key, row in (tele.get("b") or {}).items() if isinstance(tele.get("b"), dict) else ():
        try:
            hour = int(key)
        except (TypeError, ValueError):
            continue
        if first <= hour <= last and isinstance(row, dict):
            for field in COUNTS:
                v = row.get(field)
                if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                    total[field] += v
    return total


def _account(a, rec, entry, closed, mark, now_ms):
    name, cid, policy = a["name"], a.get("experiment_id"), a.get("experiment_hash")
    base = {"account": name, "experiment_id": cid, "policy_hash": policy, "family": None, "strategy": a.get("strategy")}
    if a.get("strategy") in ("grid", "mirror"):
        return {**base, "class": "not signal-driven", "action": "keep",
                "reason": "grid and mirror accounts follow no entry signal"}
    tele = a["tele"] if isinstance(a.get("tele"), dict) else {}
    since = next((v for v in (a.get("since_ms"), tele.get("first_ms")) if _ms(v, now_ms)), None)
    entry = max(entry, mark)
    anchor, kind = (entry, "entry") if entry else (since, "activation")
    c = _window(tele, anchor, now_ms) if anchor else dict.fromkeys(COUNTS, 0)
    # Legacy exit-plan books had no approval/fault accounting for their fills.
    observed = c["fill_obs"] if not cid and (a.get("exit_variant") or a.get("policy")) else c["obs"]
    healthy, scanned = observed * 60, c["obs"] + c["stale"]
    idle = max(0, (now_ms - anchor) // 1000) if anchor else None
    last = tele.get("last_ms") if _ms(tele.get("last_ms"), now_ms) else None
    fresh = last is not None and now_ms - last <= FRESH_MS
    stale = scanned >= STALE_MIN and c["stale"] >= STALE_SHARE * scanned
    feed = "unknown" if not tele else "silent" if not fresh else "stale" if stale else "healthy"
    held = [p for p in a.get("positions") or [] if isinstance(p, dict)]
    ages = [now_ms - p["opened_ms"] for p in held if _ms(p.get("opened_ms"), now_ms)]
    if a.get("blown") or a.get("retiring"):
        klass, why = "inactive", "the account is blown or retiring"
    elif a.get("model_fault"):
        klass, why = "execution fault", a["model_fault"]
    elif held:   # an open position of any age is exposure, not inactivity: it is never diagnosed idle
        klass = "open exposure"
        why = f"holds {len(held)} open position(s)" + (f", the oldest for {max(ages) / HOUR:.1f} h" if ages else "") + \
              ": exposure, not inactivity"
    elif anchor is None or not tele:
        klass, why = "insufficient", "diagnostics not recorded yet: Demo has not run the B186 counters for this account"
    elif feed == "silent":
        klass, why = "paused", "Demo is not scanning: no fresh counters" + (f" for {(now_ms - last) // 60_000} min" if last else "")
    elif idle <= IDLE_S:   # more than one day, strictly
        klass, why = "recent entry", f"not more than 24 h since the last {'entry' if entry else 'activation'}"
    elif feed == "stale":
        klass, why = "stale/disconnect", f"{c['stale']} of {scanned} scanned minutes had no fresh market data"
    elif healthy <= IDLE_S:   # more than 24 h of healthy observation, strictly
        klass, why = "insufficient", f"{healthy / 3600:.1f} h of healthy observation since the {kind}, more than 24 h needed"
    elif c["execution_fault"] >= max(1, FAULT_SHARE * c["approval"]):
        klass, why = "execution fault", f"{c['execution_fault']} fill faults against {c['approval']} approvals"
    elif cid and not c["approval"] and c["fault"] >= max(1, FAULT_SHARE * (c["sig"] - c["veto"])):
        # Older frozen accounts pooled input and fill faults; their policy vetoes are recorded separately.
        klass, why = "execution fault", f"{c['fault']} legacy faults after excluding {c['veto']} policy vetoes"
    elif c["fault"] >= max(FAULT_MIN, FAULT_SHARE * c["sig"]):
        klass, why = "execution fault", f"{c['fault']} faults against {c['sig']} eligible signals"
    elif c["cap"] and c["cap"] >= CAP_SHARE * (c["sig"] + c["cap"]):
        klass, why = "caps", f"{c['cap']} of {c['sig'] + c['cap']} signals met the account's caps"
    elif not c["sig"] and not c["cap"]:
        klass, why = "no genuine opportunities", f"no signal for this strategy in {healthy / 3600:.1f} h of healthy observation"
    elif c["veto"] and c["veto"] >= VETO_SHARE * c["sig"]:
        klass, why = "strict filter", f"its own filter left {c['veto']} of {c['sig']} eligible signals in {healthy / 3600:.1f} h"
    elif c["rest"] and not entry:
        klass, why = "pending", f"{c['rest']} limit orders rested and none filled"
    else:
        klass, why = "unexplained", f"{c['sig']} eligible signals, {c['veto']} left, no entry and no recorded fault"
    gate = bool(a.get("model") or a.get("brake") or a.get("against") or a.get("trend") or a.get("evo")
                or a.get("strategy") in ("smart", "switch"))
    pure = rec.get("kind") in PURE_ENTRY if cid else gate
    family = a.get("strategy") if pure and a.get("strategy") in FAMILIES else None
    enough = c["sig"] >= MIN_SIGNALS
    action, status = "keep", "n/a"
    experimental = bool(cid) and rec.get("cohort") == "experimental" and rec.get("status") == "active"
    if klass == "strict filter":
        status = "sufficient" if enough else "insufficient"
        if not enough:
            why += f"; not enough evidence yet ({c['sig']} of {MIN_SIGNALS} signals)"
        elif not pure:
            why += "; the gate is not a pure entry filter, so no matched search"
        elif not family:
            why += "; no B135 family matches this strategy"
        elif not (experimental and healthy >= BENCH_S):   # a successor search first; an experiment gets until BENCH_S
            action = "research"
    if experimental and klass in ARCHIVABLE and action != "research":   # "adjusted or removed"
        action = "bench"
        why += "; archive this experimental version (never closes a position or relaxes a gate)"
    review = now_ms + (max(IDLE_S - healthy, 1) if healthy <= IDLE_S else IDLE_S) * 1000
    return {
        **base, "class": klass, "action": action, "reason": why, "evidence_status": status,
        "family": family if action == "research" else None, "fresh": fresh, "feed": feed,
        "episode": {"id": f"{name}|{policy or '-'}|{anchor or 'none'}", "anchor_ms": anchor, "anchor_kind": kind},
        "last_entry_ms": entry or None, "never_traded": not entry and not closed, "idle_s": idle, "healthy_s": healthy,
        "counts": c, "next_review_ms": review,
        "lineage": ({"origin": "frozen version", "kind": rec.get("kind"), "cohort": rec.get("cohort"),
                     "frozen_ms": rec.get("frozen_ms"), "started_ms": rec.get("started_ms") or since}
                    if cid else {"origin": "legacy account", "started_ms": since}),
        "paper": {"ref": "logs/paper_lab/" + ("experiment_trades.jsonl" if cid else "trades.jsonl"),
                  "state": f"{closed} closed, {len(held)} open" if entry else "no executed entry yet",
                  "closed": closed, "open": len(held), "claim": "counts only, not a result"},
    }


def diagnose(root, now):
    """{account name: diagnosis} for every Demo account of the lab, from its files only. {} when the books are unreadable."""
    now_ms, lab_dir = int(now * 1000), Path(root) / "logs" / "paper_lab"
    accounts = [a for a in _read(lab_dir / "lab.json", dict).get("accounts") or []
                if isinstance(a, dict) and isinstance(a.get("name"), str)]
    if not accounts:
        return {}
    events = _read(lab_dir / "experiments.json", dict).get("events")
    latest = {e["id"]: e for e in events if isinstance(e, dict) and isinstance(e.get("id"), str)} \
        if isinstance(events, list) else {}
    return diagnose_books(root, lab_dir, accounts, latest, now_ms)


def diagnose_books(root, lab_dir, accounts, latest, now_ms, pending_trades=()):
    """Revalidate against the actual in-memory book and any closes awaiting the journal write."""
    marks = _read(_report_path(root), dict).get("marks")
    marks = marks if isinstance(marks, dict) else {}
    newest, closed = _entries(lab_dir, accounts, now_ms)
    for trade in pending_trades:
        name, opened = trade.get("account"), trade.get("opened_ms")
        if isinstance(name, str) and _ms(opened, now_ms):
            newest[name] = max(newest.get(name, 0), opened)
    out = {}
    for a in accounts:
        mark = marks.get(f"{a['name']}|{a.get('experiment_hash') or '-'}")
        out[a["name"]] = _account(a, latest.get(a.get("experiment_id"), {}), newest.get(a["name"], 0), closed.get(a["name"], 0),
                                  min(mark, now_ms) if _ms(mark, now_ms) else 0, now_ms)
    for rec in latest.values():
        if rec.get("status") == "queued" and rec.get("cohort") != "legacy" and rec.get("name") not in out:
            out[rec["name"]] = {"account": rec["name"], "experiment_id": rec["id"], "policy_hash": rec.get("policy_hash"),
                                "family": None, "class": "pending", "action": "keep",
                                "reason": str(rec.get("reason") or "queued for admission")}
    return out


def _event(root, d, now):
    evidence = {k: d[k] for k in ("account", "experiment_id", "policy_hash", "class", "episode", "idle_s", "healthy_s", "feed",
                                  "counts", "lineage", "paper", "next_review_ms")}
    evidence["thresholds"] = {"idle_s": IDLE_S, "min_signals": MIN_SIGNALS, "veto_share": VETO_SHARE,
                              "stale_share": STALE_SHARE, "bench_s": BENCH_S}
    evidence["original"] = {"account": d["account"], "policy_hash": d["policy_hash"], "kept": True}   # nothing is mutated
    if d["action"] == "research":
        evidence.update(baseline="b135_fixed", scope={"level": "family", "family": d["family"]}, training_control={
            "baseline": "b135_fixed", "parity_with_demo_account": "not claimed: the Training control is separate",
            "report": "logs/training/entry_search.json",
            "available": (Path(root) / "logs" / "training" / "entry_search.json").is_file()})
    eid = _digest({"episode": d["episode"]["id"], "class": d["class"], "action": d["action"], "family": d["family"],
                   "review": d["healthy_s"] // IDLE_S})
    return {"event_id": eid, "reason": d["reason"], "family": d["family"], "action": d["action"], "evidence": evidence,
            "observed_s": int(now)}   # the epoch second this was seen: what the scheduler sorts events by


def archivable(root, now):
    """{experiment_id: {reason, policy_hash, episode}} of active experimental frozen versions to archive now: more
    than 24 h healthy without an executed entry, nothing held, no successor search pending. The lab checks again in memory."""
    return {d["experiment_id"]: {"reason": d["reason"], "policy_hash": d["policy_hash"], "episode": d["episode"]["id"]}
            for d in diagnose(root, now).values()
            if d["action"] == "bench" and d.get("experiment_id") and d.get("feed") == "healthy"}


def _idle(diags):
    """Accounts more than a day (strictly) since their last executed entry or activation, and holding nothing open."""
    return sorted((d["account"], d["episode"]["id"], d["class"]) for d in diags.values()
                  if d.get("idle_s") is not None and d["idle_s"] > IDLE_S and d["class"] != "open exposure")


def _seen(records, prior):
    ids = set(prior["events"]) if isinstance(prior.get("events"), dict) else set()
    for job in (records or {}).values():
        inputs = job.get("inputs") if isinstance(job, dict) and job.get("state") in ("done", "skipped") else None
        if isinstance(inputs, dict):
            inner = inputs.get("event")
            ids.add(inputs.get("event_id") or (inner.get("event_id") if isinstance(inner, dict) else None))
    return ids


def choose(root, now, records):
    """The next event worth a job, or None. Research and bench first; a keep event only records a changed or day-old diagnosis."""
    now_ms, diags = int(now * 1000), diagnose(root, now)
    prior = _read(_report_path(root), dict)
    seen = _seen(records, prior)
    todo = sorted((d for d in diags.values() if d["action"] != "keep"),
                  key=lambda d: (d["action"] != "bench", d["episode"]["anchor_ms"], d["account"]))
    for d in todo:
        event = _event(root, d, now)
        if event["event_id"] not in seen:
            return event
    idle, made = _idle(diags), prior.get("made_ms")
    if idle and (_digest(idle) != prior.get("fingerprint") or now_ms - (made if isinstance(made, int) else 0) >= DAY):
        eid = _digest({"keep": idle, "day": now_ms // DAY})
        if eid not in seen:
            return {"event_id": eid, "reason": f"{len(idle)} accounts over 24 h without an entry: diagnosis only",
                    "family": None, "action": "keep",
                    "evidence": {"kind": "diagnostics", "accounts": [{"account": n, "episode": e, "class": k} for n, e, k in idle[:100]]},
                    "observed_s": int(now)}
    return None


def is_current(root, event, now):
    """True while the event's account still runs the same frozen version in the same episode (no newer executed entry),
    the diagnosis still has the event's class and action, and the feed is healthy (fresh counters, not stale). No time limit:
    a newer entry, a new version, a changed diagnosis, a stale feed or a silent Demo is what ends it."""
    evidence = event.get("evidence") if isinstance(event, dict) else None
    evidence = evidence if isinstance(evidence, dict) else {}
    episode = evidence.get("episode") if isinstance(evidence.get("episode"), dict) else {}
    d = diagnose(root, now).get(evidence.get("account"))
    return bool(d and episode.get("id") and (d.get("episode") or {}).get("id") == episode["id"] and d.get("feed") == "healthy"
                and d["class"] == evidence.get("class") and d["action"] == event.get("action"))


def _why(old, d):
    evidence = old.get("evidence") or {}
    if d is None:
        return "account gone"
    if d.get("policy_hash") != evidence.get("policy_hash"):
        return "frozen version changed"
    if (d.get("episode") or {}).get("id") != (evidence.get("episode") or {}).get("id"):
        return "new executed entry"
    return "no longer justified"


def run(root, event, now):
    """Write the per-account diagnostics (and the durable research events) for this look. Idempotent for the same files and now."""
    now_ms = int(now * 1000)
    try:
        diags = diagnose(root, now)
        if not diags:
            return "skipped"   # unreadable or empty books: judge nothing, prune nothing
        retrain_requests.flag(root, now, diags)   # Idle accounts flagged for the next round; never raises
        path = _report_path(root)
        prior = _read(path, dict)
        marks = prior.get("marks") if isinstance(prior.get("marks"), dict) else {}
        marks = {k: v for k, v in marks.items() if isinstance(v, int)}
        for d in diags.values():
            if d.get("last_entry_ms"):
                key = f"{d['account']}|{d['policy_hash'] or '-'}"
                marks[key] = max(marks.get(key, 0), d["last_entry_ms"])
        live = {f"{d['account']}|{d['policy_hash'] or '-'}" for d in diags.values()}
        events, ended = {}, [e for e in prior.get("ended") or [] if isinstance(e, dict)]
        for eid, old in (prior.get("events") if isinstance(prior.get("events"), dict) else {}).items():
            if not isinstance(old, dict):
                continue
            evidence = old.get("evidence") or {}
            d = diags.get(evidence.get("account"))
            if d and d["action"] == "research" and d["episode"]["id"] == (evidence.get("episode") or {}).get("id"):
                events[eid] = old
            else:
                ended.append({"event_id": eid, "account": evidence.get("account"), "ended_ms": now_ms, "why": _why(old, d)})
        asked = (event or {}).get("evidence") or {}
        d = diags.get(asked.get("account"))
        if (event or {}).get("action") == "research" and d and d["action"] == "research" \
                and d["episode"]["id"] == (asked.get("episode") or {}).get("id"):   # the live evidence, not the queued copy
            fresh = _event(root, d, now)
            events = {k: v for k, v in events.items() if v["evidence"]["episode"]["id"] != d["episode"]["id"]}
            events[fresh["event_id"]] = fresh
        doc = {"schema": 1, "made_ms": now_ms, "accounts": diags, "events": events, "ended": ended[-ENDED_KEEP:],
               "marks": {k: v for k, v in marks.items() if k in live}, "fingerprint": _digest(_idle(diags))}
        doc = json.loads(json.dumps(doc))
        if prior == doc:
            return "skipped"
        atomic_write(path, json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n")
        return "done"
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return "failed"
