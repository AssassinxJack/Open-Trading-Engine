"""Paper lab admission and its append-only account history."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re

from log_io import read_jsonl
from state import atomic_write
from risk import BAR_MS, FAR_BARS, choose_auto, level_tp, pick_level, stop_distances, swing_levels

DAY = 86_400_000
CONTROLS = frozenset(("live mirror", "breakout fut 10x", "accel fut 10x"))
LOSS_REASON = "net equity below 90% of starting equity"
OWNER_REASON = "deleted by the owner"
MINUTE = 60_000
ARTIFACT_ROLES = frozenset(("descriptor", "selector_descriptor", "scope", "model", "b128", "b166_meta", "b166_model",
                            "definition"))
FORBIDDEN_PATH = ("key", "secret", "token", "api", "settings")


def write(path, obj):
    atomic_write(path, json.dumps(obj, ensure_ascii=True) + "\n")


def read(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Cannot read Demo state {path} ({type(error).__name__})") from error


def json_lines(path):
    yield from read_jsonl(path)


def definition_id(definition):
    data = json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:20]


def account_id(account):
    return account.get("experiment_id") or definition_id({"legacy": account["name"]})


def candidate_record(candidate):
    definition = candidate["definition"]
    if not isinstance(definition, dict) or not re.fullmatch(r"[a-f0-9]{20}", candidate["id"]):
        raise ValueError("invalid candidate definition")
    if definition_id(definition) != candidate["id"]:
        raise ValueError("candidate definition does not match its id")
    kind, state = candidate["kind"], candidate["state"]
    priorities = {"selector": 2, "selector_b128": 2, "b128": 3, "selector_b166": 3, "b131": 4, "variant": 4}
    if kind not in priorities or state not in ("validated", "experimental"):
        raise ValueError("invalid candidate kind or state")
    if definition.get("kind") != kind or any(definition.get(k) != candidate.get(k)
                                              for k in ("strategy", "exit_variant", "universe")):
        raise ValueError("candidate fields do not match its frozen definition")
    if any(definition[k] != candidate.get(k) for k in ("inputs", "feature_names", "strategies", "variants",
                                                       "margin_bps", "domain") if k in definition):
        raise ValueError("candidate inference does not match its frozen definition")
    return {"definition": definition, "kind": kind, "strategy": candidate.get("strategy"),
            "exit_variant": candidate.get("exit_variant"), "policy_hash": definition.get("policy_hash"),
            "id": candidate["id"], "name": f"exploratory {candidate['id']}",
            "cohort": state, "priority": 1 if state == "validated" else priorities[kind],
            "frozen_ms": int(candidate["frozen_ms"]), "start_balance": 1000.0, "started_ms": None,
            "ended_ms": None, "net_result": None,
            **({"live_eligible": False, "pair": definition["pair"].get("pair_id")}
               if (definition.get("pair") or {}).get("source") == "b242d" else {})}   # B240 only, once proven


def artifact_path(root, relative, allowed):
    parts = Path(relative)
    if parts.anchor or ".." in parts.parts or any(word in part.lower() for part in parts.parts for word in FORBIDDEN_PATH):
        raise ValueError("invalid policy artifact path")
    path = (root / parts).resolve()
    if (not path.is_relative_to(root.resolve()) or not any(path.is_relative_to((root / p).resolve()) for p in allowed)
            or any(word in part.lower() for part in path.relative_to(root.resolve()).parts
                   for word in FORBIDDEN_PATH)
            or path.suffix not in (".json", ".txt")):
        raise ValueError("invalid policy artifact path")
    return path


def assets(root, candidate, allowed):
    if not isinstance(candidate.get("artifacts"), list) or not candidate["artifacts"]:
        raise ValueError("policy has no pinned artifacts")
    result = {}
    hashes = {}
    for artifact in candidate["artifacts"]:
        role = artifact["role"]
        if role not in ARTIFACT_ROLES or role in result:
            raise ValueError("invalid policy artifact role")
        path = artifact_path(root, artifact["path"], allowed)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
            raise ValueError("policy artifact hash mismatch")
        result[role] = (path.suffix, data)
        hashes[role] = artifact["sha256"]
    definition = candidate["definition"]
    expected = definition.get("artifact_hashes")
    if "scope_receipt" in definition:
        scope_hash = hashes.pop("scope", "")
        if scope_hash[:16] != definition["scope_receipt"] or json.loads(result["scope"][1]) != {
                k: v for k, v in definition.items() if k != "scope_receipt"}:
            raise ValueError("paper scope does not match its frozen definition")
    elif expected == {} and set(hashes) == {"definition"}:
        if json.loads(result["definition"][1]) != definition:
            raise ValueError("paper artifact does not match its frozen definition")
        hashes.clear()
    if expected is not None and hashes != expected:
        raise ValueError("policy artifacts do not match its frozen definition")
    return result


def freeze_files(root, out, candidate, files):
    folder = out / "frozen" / candidate["id"]
    folder.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for artifact in candidate["artifacts"]:
        role = artifact["role"]
        suffix, data = files[role]
        path = folder / f"{role}{suffix}"
        if path.exists() and path.read_bytes() != data:
            raise ValueError("stored paper experiment has different artifact bytes")
        if not path.exists():
            atomic_write(path, data)
        artifacts.append({**artifact, "path": path.relative_to(root).as_posix()})
    return {**candidate, "artifacts": artifacts}


PAIR_ARMS = ("control", "candidate")
SLIPPAGE = "embedded in the executable paper fill prices; never subtracted again"


def is_pair_arm(r):
    """An arm of a paired Demo experiment (the "pair" marker on the record or its definition). The old B190/B179
    Live path (live_eligibility, live_gates, live_routing) skips it; only B240 may consider it, through live_eligible."""
    return isinstance(r, dict) and bool(r.get("pair") or (r.get("definition") or {}).get("pair"))


def old_path_blocked(r):
    """A pair arm takes the old B190/B179 Live path (B220 router) only while proven
    (live_eligible true); B190's own gates still apply. The control and every unproven arm never do."""
    return is_pair_arm(r) and r.get("live_eligible") is not True


def research_only(record):
    """A research version (its frozen definition says "research": true) runs in Demo only: never enumerated,
    admitted or recovered for Live (B216, B220, B240)."""
    d = record.get("definition") if isinstance(record, dict) else None
    return isinstance(record, dict) and (record.get("research") is True or isinstance(d, dict) and d.get("research") is True)


def live_blocked(record):
    """The one Live-isolation check (B216 qualification, B220 admission, routing and recovery, B240's selector and
    router). True when the record, its frozen definition, its admitted candidate or that candidate's definition says
    "research": true, "demo_only": true or "live_eligible": false. A missing field is a normal record. B240 follow-one
    uses this helper only; the old B190/B179 path also uses old_path_blocked."""
    if not isinstance(record, dict):
        return False
    cand = record.get("candidate") if isinstance(record.get("candidate"), dict) else {}
    return any(isinstance(x, dict) and (x.get("research") is True or x.get("demo_only") is True
                                        or x.get("live_eligible") is False)
               for x in (record, record.get("definition"), cand, cand.get("definition")))



def pair_link(record):
    link = (record.get("definition") or {}).get("pair")
    return link if isinstance(link, dict) and link.get("arm") in PAIR_ARMS and link.get("pair_id") else None


def _amounts(trade):
    """The closed trade's times and after-cost amounts, or None when the retained row is malformed or partial."""
    times = [trade.get(k) for k in ("decision_ms", "opened_ms", "closed_ms")]
    cash = [trade.get(k) for k in ("net", "fees", "funding")]
    if (not all(type(t) is int for t in times) or not times[0] <= times[1] <= times[2]
            or not all(type(x) in (int, float) and math.isfinite(x) for x in cash)):
        return None
    return (*times, *cash)


def funding_proven(trade, ledger):
    """The trade was charged exactly the settlements a public settled-funding response proved for its whole
    hold (paper_lab.note_settled). Anything else, older rows without the list included, stays unproven."""
    seen, cover = trade.get("funding_settlements"), ledger.get(trade.get("inst"))
    if not isinstance(seen, list) or not isinstance(cover, dict):
        return False
    held = (trade["opened_ms"], trade["closed_ms"])
    if not (cover.get("from_ms", held[0] + 1) <= held[0] and cover.get("through_ms", -1) >= held[1]):
        return False
    return sorted(t for t in cover.get("slots", ()) if held[0] < t <= held[1]) == sorted(seen)


def _note_waits(inside, ledger, waits):
    for t, _ in inside:
        if not isinstance(t.get("inst"), str):   # no instrument: no public lookup; the close stays unproven
            continue
        cover = ledger.get(t["inst"])
        if (waits is not None and isinstance(t.get("funding_settlements"), list) and not funding_proven(t, ledger)
                and (cover is None or (cover["through_ms"] < t["closed_ms"] and cover["from_ms"] <= t["opened_ms"]))):
            waits[t["inst"]] = min(waits.get(t["inst"], t["opened_ms"]), t["opened_ms"])


def _matched_evidence(eligible, blockers, ledger):
    """Report exact prospective matches without changing the existing qualification consumer."""
    indexed, duplicate, missing, unfunded = {}, {}, {}, {}
    for arm, rows in eligible.items():
        by_id, dup = {}, set()
        missing[arm] = 0
        for trade, amounts in rows:
            signal, inst = trade.get("signal_id"), trade.get("inst")
            if not isinstance(signal, str) or not signal or not isinstance(inst, str) or not inst:
                missing[arm] += 1
                continue
            if signal in by_id:
                dup.add(signal)
            by_id[signal] = trade, amounts
        duplicate[arm] = len(dup)
        indexed[arm] = {signal: row for signal, row in by_id.items() if signal not in dup}
        unfunded[arm] = sum(not funding_proven(trade, ledger) for trade, _ in indexed[arm].values())
    base, candidate = [indexed.get(arm, {}) for arm in PAIR_ARMS]
    same = sorted(set(base) & set(candidate))
    matched = [s for s in same if (base[s][1][0], base[s][0]["inst"]) == (candidate[s][1][0], candidate[s][0]["inst"])
               and funding_proven(base[s][0], ledger) and funding_proven(candidate[s][0], ledger)]
    missed = {arm: len(indexed.get(arm, {})) - len(matched) for arm in PAIR_ARMS}
    complete = bool(matched) and not (blockers or any(missed.values()) or any(duplicate.values())
                                      or any(missing.values()) or any(unfunded.values()))
    out = {"matched": len(matched), "unmatched": missed, "duplicate_ids": duplicate, "missing_ids": missing,
           "unproven_funding": unfunded, "status": "recorded" if complete else "wait", "costs": {}}
    effects = []
    for arm, index in zip(PAIR_ARMS, (base, candidate)):
        if matched:
            out["costs"][arm] = {field: round(sum(index[s][1][column] for s in matched), 6)
                                  for field, column in (("net", 3), ("fees", 4), ("funding", 5))}
    for s in matched:
        effects.append(candidate[s][1][3] - base[s][1][3])
    out["observed_delta_net"] = round(sum(effects), 6) if effects else None
    out["worst_matched_net_delta"] = round(min(effects), 6) if effects else None
    out["dependency"] = (None if complete else "Exact, uniquely matched Demo decisions with mature closes and settled costs")
    return out


def pair_reports(latest, trades, now, ledger=None, open_positions=None, waits=None):
    """One paired prospective Demo view per loss-linked control and candidate. Descriptive only: no paired
    stats gate exists, so a complete pair is exploratory, and anything missing keeps the pair insufficient.
    open_positions: {experiment_id: open position decision times} from the lab book.
    waits: filled with {inst: earliest open} for closes whose funding can still be proven by a later realized settlement;
    a close the ledger already passed without its charge, or that opened before the proven span, never asks again."""
    pairs = {}
    for record in latest.values():
        if link := pair_link(record):
            pairs.setdefault(link["pair_id"], {"link": link, "arms": {}})["arms"][link["arm"]] = record
    if not pairs:
        return []
    ledger, open_positions = ledger or {}, open_positions or {}
    arms_by_id = {r["id"]: (pid, r) for pid, pair in pairs.items() for r in pair["arms"].values()}
    rows = {}
    for trade in trades:
        if isinstance(trade, dict) and (hit := arms_by_id.get(trade.get("experiment_id"))) is not None:
            rows.setdefault(hit[0], {}).setdefault(hit[1]["id"], []).append(trade)
    out = []
    for pid, pair in sorted(pairs.items()):
        link, arms = pair["link"], pair["arms"]
        starts = [arms[arm].get("pair_start_ms") for arm in PAIR_ARMS if arm in arms]   # the shared first decision minute
        start = (max(*starts, *(arms[arm]["frozen_ms"] for arm in PAIR_ARMS), link.get("evaluated_through_ms") or 0)
                 if len(starts) == 2 and None not in starts else None)
        declared = start + link["window_ms"] if start is not None and isinstance(link.get("window_ms"), int) else None
        reasons = [f"{arm} arm {arms[arm]['status'] if arm in arms else 'absent'}" for arm in PAIR_ARMS
                   if arm not in arms or (arms[arm]["status"] != "active"
                                         and not (arms[arm]["status"] == "retired" and declared is not None
                                                  and (arms[arm].get("ended_ms") or 0) >= declared))]
        bound = [{k: v for k, v in r["definition"]["pair"].items() if k != "arm"} for r in arms.values()]
        if (any(b != bound[0] for b in bound) or definition_id({k: v for k, v in bound[0].items() if k != "pair_id"}) != pid
                or any(r.get("policy_hash") != link.get(arm) for arm, r in arms.items())):   # = the recipe's param_hash
            reasons.append("pair binding does not match its frozen recipes")
        end = min([now, *([declared] if declared else []), *(r["ended_ms"] for r in arms.values() if r.get("ended_ms"))])
        report = {"pair_id": pid, "research": link.get("source") == "b250", "event_id": link.get("event_id"), "cohort_id": link.get("cohort_id"),
                  "evaluator_run": link.get("evaluator_run"), "evidence": link.get("evidence"), "recipes": {arm: link.get(arm) for arm in PAIR_ARMS},
                  "window": [start, declared], "observed_through_ms": end, "slippage": SLIPPAGE, "arms": {}}
        if start is None:
            reasons.append("both arms have not started; no common window yet")
        elif declared is None:
            reasons.append("no declared common window")
        elif end < declared:
            reasons.append("declared common window still open; first checkpoint at its end")
        kept, audit_rows = {}, {}   # closed in-window trades, first for the existing gate and then for reporting
        for arm in PAIR_ARMS:
            if arm not in arms:
                continue
            record, got = arms[arm], rows.get(pid, {}).get(arms[arm]["id"], [])
            parsed = [(t, _amounts(t)) for t in got]
            bad = sum(amounts is None for _, amounts in parsed)
            unbound = sum(amounts is not None and t.get("policy_hash") != record.get("policy_hash") for t, amounts in parsed)
            matched = [(t, a) for t, a in parsed if a is not None and t.get("policy_hash") == record.get("policy_hash")
                       and start is not None and start <= a[0] < end]
            inside = [(t, a) for t, a in matched if a[2] <= end]
            late = len(matched) - len(inside)
            pending = sum(start <= t < end for t in open_positions.get(record["id"], ())
                          if start is not None and type(t) is int)
            row = {"id": record["id"], "status": record["status"], "started_ms": record.get("started_ms"),
                   "closed_trades": len(inside), "unmatched_trades": len(got) - len(matched) - bad - unbound,
                   "malformed_trades": bad, "unbound_trades": unbound,
                   "funding_unproven": sum(not funding_proven(t, ledger) for t, _ in inside),
                   "open_positions": pending, "closed_after_window": late,
                   **{k: round(sum(a[i] for _, a in inside), 6) for i, k in ((3, "net"), (4, "fees"), (5, "funding"))}}
            report["arms"][arm] = row
            kept[arm] = {t.get("signal_id"): a for t, a in inside if t.get("signal_id")}
            audit_rows[arm] = inside
            _note_waits(inside, ledger, waits)
            if start is not None and not row["closed_trades"]:
                reasons.append(f"{arm} has no closed trades in the common window; a difference against zero is not scored")
            if bad:
                reasons.append(f"{arm}: {bad} retained closes are malformed or partial")
            if unbound:
                reasons.append(f"{arm}: {unbound} closes do not carry this arm's frozen policy hash")
            if row["funding_unproven"]:
                reasons.append(f"{arm}: {row['funding_unproven']} trades lack proven settled-funding coverage")
            if row["open_positions"]:
                reasons.append(f"{arm}: {row['open_positions']} positions still open; their outcomes are censored")
            if late:
                reasons.append(f"{arm}: {late} in-window decisions closed after the cutoff; their outcomes are censored")
            if row["unmatched_trades"]:
                reasons.append(f"{arm}: {row['unmatched_trades']} trades outside the common window are left out")
        blocking = [r for r in reasons if "left out" not in r]
        if link.get("source") == "b242d" and len(kept) == 2:   # an exit comparison only on trades both entered
            same = sorted(set(kept["control"]) & set(kept["candidate"]))
            report["matched"] = {"decisions": same, "fills": {arm: [kept[arm][s][1] for s in same] for arm in kept},
                                 "unmatched": {arm: len(kept[arm]) - len(same) for arm in kept},
                                 "decision_ms": [kept["candidate"][s][0] for s in same],
                                 "net": {arm: [kept[arm][s][3] for s in same] for arm in kept}}
            if same:
                delta = round(sum(kept["candidate"][s][3] - kept["control"][s][3] for s in same), 6)
                report["difference_net" if not blocking else "provisional_difference_net"] = delta
            else:
                reasons.append("no trade entered by both arms yet: no exit comparison")
                blocking.append(reasons[-1])
        elif len(report["arms"]) == 2 and all(row["closed_trades"] for row in report["arms"].values()):
            delta = round(report["arms"]["candidate"]["net"] - report["arms"]["control"]["net"], 6)
            # Proven after-cost only when nothing blocks; otherwise it is an observed, provisional figure
            report["difference_net" if not blocking else "provisional_difference_net"] = delta
        report.update(status="insufficient" if blocking else "exploratory", reasons=reasons)
        if link.get("source") == "b242d":
            exact = report["matched_evidence"] = _matched_evidence(audit_rows, blocking, ledger)
            report["audit"] = {"schema": 1, "id": f"demo_pair:{pid}", "title": "Forward paired Demo",
                               "source_s": end / 1000, "source_kind": "forward_demo", "status": exact["status"],
                               "reason": (blocking[0] if blocking else "Matched closed trades are observational. "
                                          "Exact opportunity receipts are incomplete." if exact["dependency"]
                                          else "Matched closes and each arm's own after-cost cash flows are recorded."),
                               "owner": "Demo", "dependency": exact["dependency"],
                               "pins": {"pair": pid, **report["recipes"], "window": report["window"]},
                               "facts": {"matched": {"value": exact["matched"], "unit": "trades"},
                                         "observed_net_delta": {"value": exact["observed_delta_net"], "unit": "usd"}}}
        out.append(report)
    return out


def runtime():
    return importlib.import_module("policy_runtime")


def completed(rows, cutoff, step, count):
    """Consecutive, fully closed UTC bars ending at the eligible decision boundary."""
    end = cutoff // step * step
    expected = list(range(end - count * step, end, step))
    past = [b for b in rows if expected[0] <= b["ts"] < end and b.get("confirm", "1") == "1"]
    if [b["ts"] for b in past] != expected:
        raise ValueError("required closed candles are missing or stale")
    return past


def swing_bar_count(cutoff, step, start_ms):
    """Replay uses up to 300 older swing bars. A verified start bounds the available history."""
    if start_ms is None:
        return 300
    return min(300, max(1, cutoff // step - start_ms // step))


def exit_plan(side, entry, cutoff, recipe, bars, atr):
    """Outcome rule planning from completed bars, at the executable paper entry price."""
    period = int(recipe["atr_period"])

    def atr_for(bar):
        return atr(completed(bars.get(bar, ()), cutoff, BAR_MS[bar], period + 1), period)

    cfg = recipe
    if cfg["atr_bar"] == "auto":
        rule, frozen_atr = choose_auto(entry, cfg, atr_for)
        if rule is None:
            raise ValueError("no executable ATR for the automatic exit")
        cfg = {**cfg, **rule}
    else:
        frozen_atr = atr_for(cfg["atr_bar"])
    if not frozen_atr or not math.isfinite(frozen_atr) or frozen_atr <= 0:
        raise ValueError("no executable ATR for the exit")
    level = None
    if look := int(cfg.get("sr_lookback") or 0):
        past = completed(bars.get(cfg["atr_bar"], ()), cutoff, BAR_MS[cfg["atr_bar"]], look)
        level = min(b["l"] for b in past) if side == "short" else max(b["h"] for b in past)
        if swing := int(cfg.get("sr_swing") or 0):
            older = []
            for bar, step in FAR_BARS.items():
                start_ms = bars.get("swing_start_ms", {}).get(bar, bars.get("listed_ms"))
                count = swing_bar_count(cutoff, step, start_ms)
                history = completed(bars.get(bar, ()), cutoff, step, count)
                older.extend(swing_levels(side, [[b[k] for k in ("ts", "o", "h", "l", "c")] for b in history], swing))
            level = pick_level(side, entry, cfg, frozen_atr, [level, *older]) or level
    d = stop_distances(entry, entry, cfg, frozen_atr)
    target = level_tp(side, entry, cfg, frozen_atr, level) or d["tp"]
    return cfg, frozen_atr, d["init"], target, d["be"]


class Registry:
    def __init__(self, out):
        self.out = out
        self.path = out / "experiments.json"
        doc = read(self.path, {"schema": 1, "events": []})
        if doc["schema"] != 1 or not isinstance(doc["events"], list):
            raise ValueError("invalid paper experiment registry")
        self.events = doc["events"]
        self.latest = {event["id"]: event for event in self.events}

    def record(self, record, status, now, reason, **fields):
        event = {**record, **fields, "status": status, "at_ms": now, "reason": reason}
        events = [*self.events, event]
        write(self.path, {"schema": 1, "events": events})
        self.events = events
        self.latest[event["id"]] = event
        return event

    def register(self, account, now):
        cid = account_id(account)
        if account["name"] not in CONTROLS and cid not in self.latest:
            self.record({"id": cid, "name": account["name"], "cohort": "legacy", "kind": "legacy",
                         "strategy": account["strategy"], "exit_variant": account.get("bar") or "own",
                         "policy_hash": None, "start_balance": account["money"],
                         "started_ms": account.get("since_ms") or now, "ended_ms": None, "net_result": None},
                        "active", now, "existing paper account")

    def wait(self, record, now, reason):
        if self.latest[record["id"]]["reason"] != reason:
            self.record(record, "queued", now, reason)

    def archive_dir(self, cid, generation=None):
        """A re-admitted account's later generations archive beside the first, never over it."""
        return self.out / "archive" / cid / (f"generation-{generation}" if (generation or 1) > 1 else "")

    def retired(self):
        """Every retired generation (the last retired event of each id and generation), earlier ones included."""
        return list({(e["id"], e.get("generation") or 1): e for e in self.events if e["status"] == "retired"}.values())

    def archive(self, record, now, board, positions, history, batch):
        folder = self.archive_dir(record["id"], record.get("generation"))
        reason = record.get("retire_reason") or LOSS_REASON   # an inactivity archive keeps its own reason
        metadata = {**record, "status": "retired", "ended_ms": now, "reason": reason,
                    "net_result": board["value"] - record["start_balance"]}
        write(folder / "board.json", board)
        write(folder / "positions.json", positions)
        write(folder / "trades.json", [*history, *batch])
        write(folder / "closing_trades.json", batch)
        write(folder / "metadata.json", metadata)  # commit marker, written after every archive member
        self.record(metadata, "retired", now, reason)

    def recover(self, now):
        """A committed archive wins over an older registry or account book."""
        for cid, record in list(self.latest.items()):
            if not record.get("retirement_pending") or record["status"] == "retired":
                continue
            metadata = read(self.archive_dir(cid, record.get("generation")) / "metadata.json", None)
            if metadata is not None:
                self.record(metadata, "retired", now, metadata.get("reason") or LOSS_REASON)

    def summary(self):
        active = [{"id": r["id"], "name": r["name"], "label": "exploratory"}
                  for r in self.latest.values() if r["cohort"] != "legacy" and r["status"] == "active"]
        archived = [{"id": r["id"], "name": r["name"], "net_result": r["net_result"]}
                    for r in self.retired()]
        return {"active": active, "archived_count": len(archived), "archived": archived}
