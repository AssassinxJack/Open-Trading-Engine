"""Track admitted Demo versions for Live routes and retire a route when its account falls below the permitted equity threshold."""
from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import runlock
from config import DEFAULTS, EXIT_RULES
from state import atomic_write
from tools import live_admissions, live_shadow, manifest, paper_experiments

ROOT = Path(__file__).resolve().parents[1]
REPORT = "logs/paper_lab/live_eligibility.json"
LAB = "logs/paper_lab/lab.json"
GATES = "logs/paper_lab/live_gates"
LOOK_S = 300                   # The report is read at most this often
REMOVE_AT = Decimal("-0.05")   # Maximum equity drop from admission before retirement.
MATCH_MS = 300_000             # an unbound close (a resting entry) is the routed one when it opened within 5 minutes after
SKEW_MS = 60_000               # ... or this much before the routing minute (local clock against OKX's cTime)
CANDLES = live_shadow.CANDLES
# The default minimum score is the initial Live routing threshold. A lower frozen cut needs evidence from its Demo account.
LIVE_MIN_FROZEN_CUT = DEFAULTS["analyst"]["min_score"]


def live_wait(candidate, evidence=None):
    """Why this frozen version may not trade Live yet (a breakout version frozen under
    LIVE_MIN_FROZEN_CUT), else None. A entry recipe is frozen at 0.60 (paper_lab.experiment_recipes).
    The route waits for positive evidence from its own Demo account.
    evidence: the report row of this exact version (logs/paper_lab/live_eligibility.json, the row Live admission
    reads): at least one closed Demo trade ("closed_trades") and a whole-account net return above zero
    ("equity"["net_return_pct"]: marked equity, after fees, slippage and funding). Missing or unreadable: it waits."""
    definition = (candidate or {}).get("definition") or {}
    analyst = (definition.get("signal_recipe") or {}).get("analyst") or {}
    cut = analyst.get("min_score")
    if definition.get("entry_recipe") or not isinstance(cut, (int, float)) or cut >= LIVE_MIN_FROZEN_CUT:
        return None
    row = evidence if isinstance(evidence, dict) else {}
    closed = row.get("closed_trades")
    net = (row.get("equity") or {}).get("net_return_pct") if isinstance(row.get("equity"), dict) else None
    why = f"frozen at {cut:.2f}: waits until it made profit in Demo (B297: "
    if type(closed) is not int or type(net) not in (int, float):
        return why + "no readable Demo result yet)"
    if closed <= 0:
        return why + "no closed Demo trade yet)"
    if not net > 0:   # also NaN
        return why + f"its Demo account is at {net:+.2f}% after costs)"
    return None


def _json(path):
    try:
        body = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


class LiveRouter:
    def __init__(self, root=ROOT, stream=None, log=None, clock=time.time, volumes=None, volumes_at=None):
        self.root = Path(root)
        self.stream = stream               # () -> Live's MarketStream or None
        self.log = log or (lambda event, **kw: None)
        self.clock = clock
        self.volumes_at = volumes_at
        self.volumes = volumes
        self.versions = {}                 # the registry as last read: version id -> record
        self._bundles = {}                 # version id -> the lab's decoded bundle
        self.decisions = None              # paper_lab.Opportunities on logs/live/decisions.jsonl, made at first use
        self._looked = None
        self._said = set()                 # (version id, reason) already logged, so a waiting version logs once

    @property
    def path(self):
        return self.root / live_admissions.REGISTRY

    def active(self):
        return {vid: r for vid, r in self.versions.items()   # A blocked record never routes, even when cached
                if not r.get("removed_ms") and not r.get("paused_ms") and vid in self._bundles
                and not (paper_experiments.old_path_blocked(r) or paper_experiments.live_blocked(r))
                and not (paper_experiments.old_path_blocked(self._bundles[vid])
                         or paper_experiments.live_blocked(self._bundles[vid]))}

    def held(self):
        return {vid: len(r.get("open") or {}) for vid, r in self.versions.items()}

    def _once(self, event, vid, reason):
        if (vid, reason) not in self._said:
            self._said.add((vid, reason))
            self.log(event, version_id=vid, reason=reason)

    def _update(self, change):
        """change(versions) -> True when it changed them; written under registry lock. A damaged registry is
        never overwritten: it raises, and the caller logs it and routes nothing."""
        lock = runlock.acquire(self.path.with_suffix(".lock"))
        if lock is None:
            return False
        try:
            versions = live_admissions.admitted(self.root)
            changed = change(versions)
            if changed:
                atomic_write(self.path, json.dumps({"schema": 1, "versions": versions}, sort_keys=True, allow_nan=False))
            self.versions = versions
            return changed
        finally:
            runlock.release(lock)

    def _bundle(self, lab, vid, record, evidence=None):
        """Return the evidence row bound to the policy, or None while it is missing."""
        if vid not in self._bundles:
            candidate = record.get("candidate")
            if not isinstance(candidate, dict):
                raise ValueError("the admission has no frozen candidate to route")
            from tools import paper_experiments
            if paper_experiments.live_blocked(record):
                raise ValueError("a research or Demo-only version never trades Live (B250)")
            if paper_experiments.is_pair_arm(candidate):   # Admission and recovery alike, only while proven
                try:
                    now = paper_experiments.Registry((self.root / LAB).parent).latest.get(vid) or {}
                except (OSError, ValueError, KeyError, TypeError):
                    now = {"live_eligible": False}   # unreadable: not proven
                # only the registry's current flag counts, never a snapshot's: no record or unreadable is not proven
                if paper_experiments.old_path_blocked({**candidate, **now, "live_eligible": now.get("live_eligible") is True}):
                    raise ValueError("a paired Demo arm is routed only while proven (live_eligible true)")
            wait = live_wait(candidate, evidence)
            if wait:
                raise ValueError(wait)
            bundle = lab.load_experiment(candidate)
            if (not (candidate.get("definition") or {}).get("entry_recipe")
                    and list(candidate.get("universe") or [candidate.get("strategy") or "breakout"]) != ["breakout"]):
                raise ValueError("Live routing reads the lab's breakout signals only: an accel version stays in Demo (B289)")
            exits = {r.get("exit_rule") for r in bundle["recipes"].values()}
            if not exits or not exits <= EXIT_RULES.keys():
                raise ValueError("a frozen exit is not an exit rule Live's risk manager runs")
            self._bundles[vid] = bundle
        return self._bundles[vid]

    # ------------------------------------------------------------------ admission and exams
    def look(self, now_s, equity):
        """At most every LOOK_S: admit what the report qualifies, remove what failed its next exam. equity() is read
        only for an admission."""
        if self._looked is not None and now_s - self._looked < LOOK_S:
            return
        self._looked = now_s
        now_ms = int(now_s * 1000)
        report = _json(self.root / REPORT)
        if report is not None and (report.get("schema") != 1 or not isinstance(report.get("versions"), dict)):
            report = None
        if report is None and not self.versions and not self.path.exists():
            return   # nothing admitted and nothing to judge: Live as before, no file touched
        lab = live_shadow._lab()
        try:
            books = lab.experiments.read(self.root / LAB, None) if report else None
            accounts = {a.get("experiment_id"): a for a in (books or {}).get("accounts") or []}
        except (OSError, ValueError, AttributeError):   # Demo's book being rewritten: admit at a later look
            accounts = None

        def change(versions):
            changed = False
            for vid, record in versions.items():
                if record.get("removed_ms") or not report or report.get("made_ms", 0) <= record.get("admitted_ms", 0):
                    continue
                why = self._exam(vid, record, report)
                if why:
                    self._remove(record, vid, now_ms, why)
                    changed = True
            for vid, row in sorted((report or {}).get("versions", {}).items() if accounts is not None else ()):
                if vid in versions or row.get("verdict") != "qualified" or row.get("gaps") or row.get("failed"):
                    continue
                acct = accounts.get(vid) or {}
                candidate = acct.get("experiment")
                if any(paper_experiments.old_path_blocked(r) or paper_experiments.live_blocked(r)
                       for r in ({"candidate": candidate}, row)):
                    self._once("live_admission_wait", vid, "a research or Demo-only version never trades Live (B250)")
                    continue
                if not candidate or acct.get("experiment_hash") != row.get("policy_hash"):
                    self._once("live_admission_wait", vid, "Demo no longer runs this exact frozen version")
                    continue
                record = {"binding": {"id": vid, "policy_hash": row["policy_hash"], "frozen_ms": candidate.get("frozen_ms"),
                                      "started_ms": row.get("started_ms")}, "candidate": candidate}
                try:
                    self._bundles.pop(vid, None)
                    bundle = self._bundle(lab, vid, record, row)
                    eq = float(equity() or 0)
                except Exception as error:  # noqa: BLE001  it waits; Live trades on
                    self._bundles.pop(vid, None)
                    self._once("live_admission_wait", vid, f"{type(error).__name__}: {error}"[:200])
                    continue
                if not eq > 0:
                    self._once("live_admission_wait", vid, "the Live account equity is unreadable")
                    continue
                record.update(admitted_ms=now_ms, equity_at_admission=eq, net_closed=0.0, closed=0, open={},
                              exit_recipes_sha256=manifest.digest(bundle["recipes"]),
                              eligibility={"made_ms": report.get("made_ms"), "evidence_id": manifest.digest(row)})
                versions[vid] = record
                changed = True
                self.log("live_version_admitted", version_id=vid, policy_hash=row["policy_hash"], equity=eq,
                         reason="qualified by B190 (B216 report): net return above 10%, worst drop below 5%, every gate",
                         message=f"version {vid} admitted to Live at equity {eq:.2f}")
            return changed

        self._update(change)
        for vid, record in self.versions.items():   # after a restart: decode each active version once
            if not record.get("removed_ms") and vid not in self._bundles:
                row = ((report or {}).get("versions") or {}).get(vid)
                bound = row if isinstance(row, dict) and row.get("policy_hash") == record["binding"]["policy_hash"] else None
                try:
                    self._bundle(lab, vid, record, bound)
                except Exception as error:  # noqa: BLE001  that version sits out, as in the lab
                    self._once("live_version_unavailable", vid, f"{type(error).__name__}: {error}"[:200])

    def _exam(self, vid, record, report):
        row = report["versions"].get(vid)
        if row is None:
            return "failed its next exam: Demo no longer runs this version"
        if row.get("policy_hash") != record["binding"]["policy_hash"]:
            return "failed its next exam: Demo runs another policy under this id"
        if row.get("verdict") == "not qualified":
            return "failed its next exam: " + "; ".join(row.get("failed") or ["not qualified"])
        gates = _json(self.root / GATES / f"{vid}.json") or {}
        bad = sorted(k for k, g in gates.items() if isinstance(g, dict) and g.get("status") == "failed")
        return f"failed its next exam: {', '.join(bad)} gate failed" if bad else None

    def _remove(self, record, vid, now_ms, why):
        record.update(removed_ms=now_ms, removed_why=why)
        self.log("live_version_removed", version_id=vid, reason=why,
                 message=f"version {vid} removed from Live: {why} (open positions keep their exit and stop)")

    # ------------------------------------------------------------------ the minute round
    def decide(self, markets, cutoff, extra, now_ms=None):
        """Each active version's trade decisions on Live's markets at this minute, by the lab's own code. A version
        that fails sits this minute out, as in the lab. Returns routed candidates, best first. now_ms: Live's clock at
        this decision (skip a signal older than one candle as stale); None decides at the cutoff."""
        active = self.active()
        if not active:
            return []
        lab = live_shadow._lab()
        stream = self.stream() if self.stream else None
        bars = []
        for inst in markets:
            rows = stream.candles(inst, "1m", CANDLES, cutoff + 59_999) if stream is not None else None
            if rows is not None:
                bars.append(({"fut": inst}, lab.closed_candles(rows)))
        inputs = SimpleNamespace(extra=extra)
        volumes = (lambda ids: self.volumes_at(ids, cutoff)) if self.volumes_at is not None else self.volumes
        by_strategy, out = {}, []
        if self.decisions is None:
            self.decisions = lab.Opportunities(self.root / "logs" / "live" / "decisions.jsonl")
        for vid, record in sorted(active.items()):
            bundle = self._bundles[vid]
            candidate = bundle["candidate"]
            if not lab.frozen_signals_hold(candidate):   # Loaded before the lab's cut changed: sits out
                self._once("live_route_version_skipped", vid, "its frozen signal settings (score cut) differ from the lab's")
                continue
            try:
                if (candidate.get("definition") or {}).get("entry_recipe"):
                    offered = lab.recipe_signals(live_shadow._Notes(), candidate, bars, cutoff)
                else:
                    offered, _ = live_shadow.version_offers(lab, candidate, bars, cutoff, inputs, volumes,
                                                            by_strategy)
                decided = cutoff if now_ms is None else now_ms
                decisions = lab.version_decisions(bundle, offered, decided) if offered else []
            except Exception as error:  # noqa: BLE001
                self.log("live_route_version_skipped", version_id=vid, decision_ms=cutoff, reason=f"{error}"[:200])
                continue
            limit = (candidate.get("definition") or {}).get("position_limit")
            for coin in offered.keys() - {d["coin"] for d in decisions}:
                self.decisions.record(vid, offered[coin][1], False, "required decision-time inputs unavailable",
                                      decided_ms=decided)
            for d in decisions:
                _market, signal = offered[d["coin"]]
                if d["action"] != "trade":
                    self.decisions.record(vid, signal, False, f"policy: {d.get('why') or 'no trade'}", decided_ms=decided)
                    continue
                score = d.get("score_bps")
                out.append({"version_id": vid, "inst_id": signal["inst_id"], "coin": d["coin"], "action": signal["action"],
                            "strategy": signal["strategy"], "score": signal["score"],
                            "rank": signal["score"] if score is None else score, "exit": d["exit"],
                            "exit_cfg": {**bundle["recipes"][d["exit"]], "name": d["exit"], "version_id": vid},
                            "signal_id": f"{lab.signal_id(signal)}:{vid}", "candle_ts": cutoff - 60_000,
                            "position_limit": limit, "why": d.get("why"), "signal": signal, "decided_ms": decided})
        return sorted(out, key=lambda c: (c["rank"] is None, -(c["rank"] or 0), c["coin"], c["version_id"]))   # no score: last

    def entered(self, c, took, why, order_ms=None, fill_ms=None):
        """What became of a routed trade after Live's checks and executor: ENTER, or SKIP with Live's reason. Only
        the opportunity's first look is written. Never raises."""
        try:
            self.decisions.record(c["version_id"], c["signal"], took, why, decided_ms=c["decided_ms"], exit=c["exit"],
                                  order_ms=order_ms, fill_ms=fill_ms)
        except Exception as error:  # noqa: BLE001  a record never touches Live's trading
            self.log("live_route_record_failed", version_id=c.get("version_id"), reason=f"{error}"[:200])

    def opened(self, vid, inst_id, at_ms, signal_id, pos_key=None):
        """pos_key: OKX's instId|posId|cTime of the filled position (trade_history.pos_key); its close is matched by it."""
        def change(versions):
            versions[vid].setdefault("open", {})[inst_id] = {"opened_ms": at_ms, "signal_id": signal_id, "pos_key": pos_key}
            return True
        self._update(change)

    def reconcile(self, positions):
        """At Live's start: an open position a version opened whose registry line was never written (the
        bot stopped between the fill and that write) is booked to its version again, so its frozen position limit and
        its result count. positions: inst_id -> {"signal_id", "version_id", "opened_ms", "pos_key"}; the version is
        the one named in the entry's signal id (its clOrdId comes from it), else in its frozen exit."""
        if not positions or not self.path.exists():
            return

        def change(versions):
            changed = False
            for inst, p in sorted(positions.items()):
                sid = str(p.get("signal_id") or "")
                vid = next((v for v in versions if sid.endswith(f":{v}")), None) or p.get("version_id")
                record = versions.get(vid)
                if not record or "equity_at_admission" not in record or inst in (record.get("open") or {}):
                    continue
                if paper_experiments.old_path_blocked(record) or paper_experiments.live_blocked(record):   # An ordinary recovered position, its stop kept
                    self.log("live_route_reconcile_refused", version_id=vid, inst_id=inst,
                             reason="a research or Demo-only version never holds a Live position (B250)")
                    continue
                record.setdefault("open", {})[inst] = {"opened_ms": int(p.get("opened_ms") or 0), "signal_id": sid or None,
                                                       "pos_key": p.get("pos_key")}
                changed = True
                self.log("live_route_reconciled", version_id=vid, inst_id=inst,
                         message=f"open position {inst} booked to version {vid} again after a restart")
            return changed
        self._update(change)

    # ------------------------------------------------------------------ results and removal
    def settle(self, rows, unrealized, now_ms):
        """From Live's closed-trades sync: books each routed position's OKX net to its version and removes a version
        whose own result (closed net + open P&L) is 5% or more below its equity at admission. unrealized: OKX's open
        positions, None when they could not be read. A version with an open position OKX gave no mark for is never
        judged on a guess: it takes no new trade (paused_ms) until every mark is back, and is removed only on a real
        result (or a failed exam)."""
        marks = {u.get("inst_id"): u for u in unrealized or ()}
        if not any(r.get("open") or not r.get("removed_ms") for r in self.versions.values()):
            return

        def change(versions):
            changed = False
            for vid, record in versions.items():
                if "equity_at_admission" not in record:
                    continue
                still = record.setdefault("open", {})
                for inst, o in list(still.items()):
                    done = [r for r in rows if r.get("fully_closed") and r.get("net") is not None]
                    if o.get("pos_key"):   # OKX's own position id
                        row = next((r for r in done if r.get("key") == o["pos_key"]), None)
                    else:   # a resting entry, never bound: the first close on its coin opened from its routing minute
                        row = min((r for r in done if r.get("inst_id") == inst
                                   and -SKEW_MS <= int(r.get("open_ms") or 0) - int(o["opened_ms"]) <= MATCH_MS),
                                  key=lambda r: int(r.get("open_ms") or 0), default=None)
                    if row is not None:
                        record["net_closed"] = float(Decimal(str(record.get("net_closed") or 0)) + Decimal(str(row["net"])))
                        record["closed"] = int(record.get("closed") or 0) + 1
                        del still[inst]
                        changed = True
                if record.get("removed_ms"):
                    continue
                seen = [(marks.get(inst) or {}).get("upl") for inst in still]
                if None in seen:
                    if not record.get("paused_ms"):
                        record["paused_ms"], changed = now_ms, True
                        self.log("live_version_paused", version_id=vid,
                                 reason="OKX gave no mark for an open position: no new trade until it does")
                    continue
                if record.pop("paused_ms", None):
                    changed = True
                    self.log("live_version_resumed", version_id=vid, reason="every open position has a mark again")
                result = Decimal(str(record.get("net_closed") or 0)) + sum((Decimal(str(u)) for u in seen), Decimal(0))
                if result <= REMOVE_AT * Decimal(str(record["equity_at_admission"])):
                    self._remove(record, vid, now_ms, f"its own Live result {float(result):+.2f} is 5% or more below "
                                                      f"its equity at admission {record['equity_at_admission']:.2f}")
                    changed = True
            return changed

        self._update(change)
