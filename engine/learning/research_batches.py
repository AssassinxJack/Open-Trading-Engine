"""Declared entry-search batches, their automatic next generation and exact counts.

A batch is saved before its first screen (the scheduler's look declares it): its recipes (B135 entry proposals), the
coins, the pinned data version and windows, the cost recipe, the benchmark and the code. Generation 1 is every
one-parameter change of each supported family (entry_signals.GRID), the range B135 already walks. When a batch is done,
each tested recipe that beat its unchanged control (after simulated fees, slippage and funding, enough trades, not
rejected against the control) can be a parent, the best PARENTS_PER_FAMILY per family first. Its children are its
one-step neighbours on the same grid (another setting changed, or the same one moved again), each carrying its parent
and the exact change. The control stays the family's unchanged entry, so every recipe competes against the static
control. A recipe is tested once: by id, and by its exact settings, so two parents
that reach the same settings make one recipe and a benched loser is never rediscovered. The grid is finite, so the
search ends; the queue then says it is exhausted. A data pin change carries the untested recipes into a new batch.

  progress(root)   every saved batch: pending, running, completed and failed recipes (they add up to the total),
                   the same per recipe and coin, and retries apart
Research only: nothing here reaches Demo or Live by itself (entry_search's later phase and paper_recipes decide).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from engine.learning import scheduler_store
from log_io import read_jsonl
from state import atomic_write
from tools import manifest

HOME, FILE = "entry_search", "batches.json"
PARENTS_PER_FAMILY = 2
PRIMARY = "0.60"   # entry_search judges a screen at the scanner's cut first
KEEP = 30
CHOICES = "experiment_choice.jsonl"


def _path(train):
    return Path(train) / HOME / FILE


def load(train):
    try:
        got = json.loads(_path(train).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        got = None
    return got if isinstance(got, dict) and got.get("schema") == 1 else {"schema": 1, "batches": [], "expanded": []}


def settings_key(item):
    """The recipe itself, whatever lineage reached it."""
    return manifest.digest([item.get("strategy"), item.get("candidate"), (item.get("parent") or {}).get("filters"),
                            item.get("recipe")])


def generation(item):
    return (item.get("lineage") or {}).get("generation", 1)


def tested(studies):
    ids, keys = set(), set()
    for study in studies:
        item = study.get("proposal") if isinstance(study, dict) else None
        if isinstance(item, dict) and "id" in item:
            ids.add(item["id"])
            keys.add(settings_key(item))
    return ids, keys


def _done(item, ids, keys):
    return item["id"] in ids or settings_key(item) in keys


def _data(data):
    return {k: v for k, v in data.items() if k != "manifest"}


def declaration(data, markets, spans, base, families):
    from tools import entry_signals
    from tools.channel_breakout import REFERENCE

    return {"families": list(families),
            "parameters": {f: {k: list(v) for k, v in entry_signals.GRID[f].items()} for f in families},
            "coins": list(markets), "manifest": data.get("manifest"), "data": _data(data), "windows": spans,
            "costs": {"exit_rule": base["rule"], "fixed_cost_bps": base["fixed_cost_bps"],
                      "flat_funding_bps_8h": base["flat_funding_bps_8h"], "score_cuts": base["score_cuts"],
                      "fills": "simulated fees and slippage from the measured fill calibration, settlement funding"},
            "benchmark": {"control": "each family's unchanged entry, same exit, costs, coins and dates",
                          "no_trade": "included", "tradingview": REFERENCE},
            "code": base["code"]}


def _valid(batch, data, markets, base):
    declared = batch.get("declared") or {}
    return (declared.get("data") == _data(data) and declared.get("coins") == list(markets)
            and declared.get("code") == base["code"] and all(i.get("recipe") == base for i in batch.get("items", ())))


def _interleave(groups):
    """One recipe of each family in turn, so a screen's two slots go to two families."""
    return [g[i] for i in range(max(map(len, groups), default=0)) for g in groups if i < len(g)]


def first_generation(order, population, base, ids, keys):
    from tools import entry_search as es

    groups = []
    for family in order:
        items, count = [], 0
        while (p := es.proposal(family, count, population, base)) is not None:
            count += 1
            if not _done(p, ids, keys):
                items.append(p)
        groups.append(items)
    return _interleave(groups)


def merit(study, base):
    """The parent's matched gain over its control in bps, or None when it may not be a parent.
    Exploration only, so it reads the evidence itself rather than the screen's verdict: the screen sees the 3 to 4
    newest weeks, never B135's 8 weekly blocks, so nearly every screen says "insufficient" even
    with hundreds of trades. A parent needs SCREENING_TRADES in each arm, COVER of its signals known, more after-cost
    bps than its control and no rejection; proof still comes only from the frozen later comparison on unseen data."""
    from tools import entry_search as es, entry_study

    item = study.get("proposal") or {}
    if "market_source" in item or "focus" in study or item.get("recipe") != base:
        return None
    later = (((study.get("later") or {}).get("comparisons") or {}).get(PRIMARY) or {}).get("status")
    primary = (study.get("comparisons") or {}).get(PRIMARY) or {}
    matched = primary.get("matched") or {}
    delta, band = matched.get("total_delta_bps"), matched.get("vs_control_weekly_range_bps")
    arms = [primary.get(arm) or {} for arm in ("candidate", "control")]
    seen = (primary.get("coverage") or {}).values()
    if (later == "rejected" or primary.get("status") == "rejected" or type(delta) not in (int, float) or not delta > 0
            or min(a.get("trades") or 0 for a in arms) < entry_study.SCREENING_TRADES
            or not seen or any((c.get("known") or 0) < es.COVER * (c.get("signals") or 0) for c in seen)):
        return None
    if isinstance(band, list) and len(band) == 2 and type(band[1]) in (int, float) and band[1] < 0:
        return None
    return delta


def neighbours(parent):
    """Every one-step neighbour of the parent's settings on its family's grid, nearest values first."""
    from tools import entry_search as es, entry_signals

    family, control, settings = parent["strategy"], parent["control"], parent["candidate"]
    out = []
    for name, values in entry_signals.GRID[family].items():
        for value in sorted(values, key=lambda x: (abs(x - settings[name]), x)):
            candidate = {**settings, name: value}
            if value == settings[name] or candidate == control:
                continue
            if family == "ema5" and not 1 <= candidate["fast"] < candidate["slow"]:
                continue   # entry_signals refuses it
            if not es.possible({"strategy": family, "candidate": candidate}):
                continue   # accel_signal divides by zero
            identity = {"strategy": family, "control": control, "candidate": candidate, "changed": name,
                        "parent": parent["parent"], "recipe": parent["recipe"],
                        "lineage": {"generation": generation(parent) + 1, "parent_recipe": parent["id"],
                                    "step": {name: [settings[name], value]}}}
            out.append({**identity, "id": manifest.digest(identity)[:20]})
    return out


def _batch(items, parents, declared, note=None):
    body = {"generation": max(generation(i) for i in items), "declared": declared, "parents": parents, "items": items}
    if note:
        body["note"] = note
    return {"id": manifest.digest(body)[:20], **body}


def _next(state, studies, order, population, declared, base, ids, keys):
    """(batch or None, expanded parent ids)."""
    from tools import entry_search as es

    expanded = set(state.get("expanded") or ())
    last = state["batches"][-1] if state["batches"] else None
    if last:   # the data pin moved under it: its untested recipes on this code go first
        carried = [i for i in last["items"] if not _done(i, ids, keys) and i.get("recipe") == base and es.possible(i)]
        if carried:
            return _batch(carried, last.get("parents") or [], declared, f"carried from batch {last['id']}"), expanded
    first = first_generation(order, population, base, ids, keys)
    if first:
        return _batch(first, [], declared), expanded
    ranked = {}
    for study in studies:
        delta = merit(study, base)
        if delta is not None and study["proposal"]["id"] not in expanded:
            ranked.setdefault(study["proposal"]["strategy"], []).append((delta, study["proposal"]))
    while True:
        parents = [(d, p) for family in order
                   for d, p in sorted(ranked.get(family, []), key=lambda r: -r[0])[:PARENTS_PER_FAMILY]
                   if p["id"] not in expanded]
        if not parents:
            return None, expanded
        seen, groups = set(keys), []
        for _, parent in parents:
            kids = []
            for child in neighbours(parent):
                if child["id"] not in ids and (key := settings_key(child)) not in seen:
                    seen.add(key)
                    kids.append(child)
            groups.append(kids)
        expanded |= {p["id"] for _, p in parents}
        for family in ranked:
            ranked[family] = [(d, p) for d, p in ranked[family] if p["id"] not in expanded]
        if items := _interleave(groups):
            rows = [{"id": p["id"], "strategy": p["strategy"], "generation": generation(p), "candidate": p["candidate"],
                     "beat_control_by_bps": round(d, 3)} for d, p in parents]
            return _batch(items, rows, declared), expanded


def select(train, studies, order, population, data, markets, spans, base, *, limit, declare=False, now=None):
    """Up to `limit` untested recipes of the declared batch; when it is done, the next batch, saved first when
    declare=True (the scheduler's look). declare=False plans the same recipes without writing."""
    from tools import entry_search as es

    state = load(train)
    ids, keys = tested(studies)
    last = state["batches"][-1] if state["batches"] else None
    if last and _valid(last, data, markets, base):
        left = [i for i in last["items"] if not _done(i, ids, keys) and es.possible(i)]   # never 3.0
        if left:
            return left[:limit]
    batch, expanded = _next(state, studies, order, population, declaration(data, markets, spans, base, order),
                            base, ids, keys)
    if batch is not None and declare:
        state["batches"] = [*state["batches"], {**batch, "declared_s": time.time() if now is None else now}][-KEEP:]
        state["expanded"] = sorted(expanded)
        path = _path(train)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps(state, allow_nan=False))
    return batch["items"][:limit] if batch else []


def _choices(train):
    """Per entry-search recipe: how often a screen chose it and the latest status (B170 choice receipts)."""
    attempts, latest = {}, {}
    try:
        for row in read_jsonl(Path(train) / CHOICES):
            if row.get("kind") != "entry_search":
                continue
            for pid in row.get("candidate_ids") or ():
                if row.get("status") == "chosen":
                    attempts[pid] = attempts.get(pid, 0) + 1
                latest[pid] = row.get("status")
    except OSError:
        pass
    return attempts, latest


def _entry_running(root, now):
    try:
        jobs = scheduler_store.read_jobs(root)
    except (OSError, ValueError):
        return False
    return any(isinstance(j, dict) and j.get("kind") == "entry_search" and j.get("state") == "running"
               and ((j.get("lease") or {}).get("expires_s") or 0) > now for j in jobs.values())


def progress(root, now=None):
    """Every saved batch with counts that add up: pending + running + completed + failed = total."""
    from tools import entry_search as es

    root, now = Path(root), time.time() if now is None else now
    train = root / "logs" / "training"
    stored = es.state(train)
    ids, keys = tested(stored["studies"])
    screening = {p.get("id") for p in (stored.get("screen_pending") or {}).get("proposals") or ()}
    attempts, latest = _choices(train)
    live = _entry_running(root, now)
    batches = load(train)["batches"]
    out = []
    for n, batch in enumerate(batches):
        rows, retries = dict.fromkeys(("pending", "running", "completed", "failed"), 0), 0
        for item in batch["items"]:
            pid = item["id"]
            retries += max(0, attempts.get(pid, 0) - 1)
            if _done(item, ids, keys):
                state = "completed"
            elif live and (pid in screening or latest.get(pid) == "chosen"):
                state = "running"
            elif latest.get(pid) in ("failed", "chosen"):   # chosen without a live lease: its process stopped
                state = "failed"
            else:
                state = "pending"
            rows[state] += 1
        total, coins = len(batch["items"]), len(batch["declared"]["coins"])
        status = ("complete" if rows["completed"] == total else "active" if n == len(batches) - 1
                  else "superseded (inputs changed)")
        out.append({"id": batch["id"], "generation": batch["generation"], "declared_s": batch.get("declared_s"),
                    "status": status, "note": batch.get("note"), "parents": batch.get("parents") or [],
                    "families": batch["declared"]["families"], "coins": batch["declared"]["coins"],
                    "windows": batch["declared"]["windows"], "data_version": batch["declared"]["data"].get("version"),
                    "code": batch["declared"]["code"], "costs": batch["declared"]["costs"],
                    "benchmark": batch["declared"]["benchmark"],
                    "recipes": {**rows, "total": total},
                    "evaluations": {**{k: v * coins for k, v in rows.items()}, "total": total * coins},
                    "retries": retries})
    return out
