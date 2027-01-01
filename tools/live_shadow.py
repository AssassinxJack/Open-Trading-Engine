"""Live's shadow log. Once per Live minute round, after Live has decided, it records what every frozen version
Demo runs (the accounts in logs/paper_lab/lab.json) would decide on Live's markets at that minute, next to what
Live itself did. It calls the lab's own decision code (paper_lab.breakout_signals, recipe_signals, version_decisions),
never a copy, with Live's own decision-time inputs (its ModelHub reader) and its own market stream's 1m candles, read
the way the lab reads them (paper_lab.closed_candles). No order, no position and nothing Live reads back: it runs on
its own thread, at most one round at a time, after Live's entries, and any fault is caught and logged.

logs/live/shadow_decisions.jsonl, append only. One "shadow_decision" line per version and market where the version or
Live had a signal:
  ts_ms, decision_ms        when written; the decision minute (the lab's cutoff: candles closed before it)
  signal_id                 okx:<inst_id>:<decision_ms>:<strategy>, the same source id as paper_lab.signal_id
                            (None when the version has no signal there)
  inst_id, coin, binding    binding = {id, policy_hash, frozen_ms, start_ms} of the Demo version
  kind, status              DECIDED, NO_SIGNAL (its code saw no signal), MISSING (inputs or candles missing, the lab's
                            own reason in `reason`) or ERROR (the whole version failed this minute, as in the lab)
  strategy, side, score     the version's signal
  action, exit              "trade" with its frozen exit, or "skip" (never executed: shadow only)
  policy_action, policy_exit, score_bps, why    the frozen runtime's answer as the lab logs it
  inputs, inputs_hash       its decision-time inputs; hash = manifest.digest({inputs, score, coin}) as evidence
  missing_inputs            input names that were unknown (None) at decision time
  age                       {candle_ms: decision_ms - last closed candle start, observed_ms: ts_ms - decision_ms,
                            signal_to_decision_ms: the clock at the decision - the signal's close}
  live                      Live's own qualified signals on that market this round: signal_id, strategy, action,
                            score and outcome (what became of it, as Live's signal_row says)
One "shadow_round" line per round: every version's status and the coins it evaluated without error (coverage),
and how many rounds were dropped while an earlier one was still running.
Not applied here, as in the lab before its account step: an account's own caps (positions, cooldown). Per-input ages
are not known: Live's reader drops a figure once it is older than its freshness limit (it is then None)."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

from log_io import append_jsonl

ROOT = Path(__file__).resolve().parents[1]
MINUTE_MS = 60_000
CANDLES = 100        # the lab's 1m request size (paper_lab.scan)
MAX_VERSIONS = 16    # Keeps at most 12 active
MAX_MARKETS = 60
BUDGET_S = 20.0      # one round's work stops here; the versions not reached are written as BUDGET
RELOAD_S = 300.0     # Demo's books are read again at most this often


def _lab():
    """The lab's module. Importing it puts tools/ first on the path; Live keeps its own order, with tools/ last, so
    nothing Live imports later resolves to a tools/ file of the same name."""
    first = "tools.paper_lab" not in sys.modules
    saved = list(sys.path)
    from tools import paper_lab
    if first:
        sys.path[:] = saved + [p for p in sys.path if p not in saved]
    return paper_lab


class _Notes:
    """Takes the lab's skip lines instead of Demo's log: the first reason per market."""

    def __init__(self):
        self.why = {}

    def log(self, *_args, inst_id=None, reason=None, **_kw):
        if inst_id is not None and reason:
            self.why.setdefault(inst_id, reason)


def source_id(inst_id, decision_ms, strategy):
    return f"okx:{inst_id}:{decision_ms}:{strategy}"


def version_offers(lab, candidate, bars, cutoff, inputs, volumes, by_strategy):
    """Offer the same strategy-specific signals as Demo. Each strategy is read once per round."""
    strategies = candidate.get("universe") or [candidate.get("strategy") or "breakout"]
    for strategy in strategies:
        if strategy not in by_strategy:
            notes = _Notes()
            vols = volumes([m["fut"] for m, _ in bars]) if strategy == "accel" and volumes else None
            offered = lab.breakout_signals(notes, bars, cutoff, inputs, strategy, vols)
            by_strategy[strategy] = offered, notes.why
    if len(strategies) == 1:
        return by_strategy[strategies[0]]
    signals = {s: by_strategy[s][0] for s in strategies}
    why = dict(by_strategy[strategies[0]][1])
    for strategy in strategies[1:]:
        why = {inst: reason for inst, reason in why.items() if inst in by_strategy[strategy][1]}
    return lab.version_signals(candidate, signals), why


class LiveShadow:
    def __init__(self, extra, stream=None, root=ROOT, out=None, log=None, clock=time.time, volumes=None, volumes_at=None):
        self._extra = extra          # Live's decision-time inputs: (inst_id, ts) -> dict
        self.volumes_at = volumes_at
        self.volumes = volumes       # Live's Binance minute volumes, used by accel
        self.stream = stream         # () -> Live's MarketStream or None
        self.root = Path(root)
        self.out = Path(out) if out else self.root / "logs" / "live" / "shadow_decisions.jsonl"
        self.log = log or (lambda event, **kw: None)
        self.clock = clock
        self._versions, self._books = {}, (None, -RELOAD_S)
        self._thread, self._last = None, None
        self.dropped = 0

    def extra(self, inst_id, ts):   # the lab's inputs interface (LiveInputs.extra)
        return self._extra(inst_id, ts)

    def submit(self, rows, snaps, outcomes, now, cutoff=None):
        """From Live's minute round after its own entries: start this round on its own thread. Never raises or
        waits; a round that comes while the previous one still runs is dropped and counted. cutoff: the
        round's own minute, pinned when its scan started (default: now's)."""
        try:
            cutoff = now // MINUTE_MS * MINUTE_MS if cutoff is None else cutoff
            if cutoff == self._last:
                return False   # one look per minute, as the lab
            if self._thread is not None and self._thread.is_alive():
                self.dropped += 1
                return False
            self._last = cutoff
            job = {"cutoff": cutoff, "now": now, "markets": list(snaps)[:MAX_MARKETS], "live": {}}
            for r in rows:
                job["live"].setdefault(r.get("inst_id"), []).append(
                    {"signal_id": r.get("signal_id"), "strategy": r.get("strategy"), "action": r.get("action"),
                     "score": r.get("score"), "outcome": outcomes.get(r.get("signal_id"))})
            self._thread = threading.Thread(target=self._run, args=(job,), name="live-shadow", daemon=True)
            self._thread.start()
            return True
        except Exception as error:  # noqa: BLE001  the shadow never touches Live's trading
            self._fail(error)
            return False

    def _run(self, job):
        try:
            self.record(job)
        except Exception as error:  # noqa: BLE001
            self._fail(error)

    def _fail(self, error):
        try:
            self.log("live_shadow_failed", error=f"{type(error).__name__}: {error}"[:200])
        except Exception:  # noqa: BLE001
            pass

    def versions(self, lab):
        """Demo's active frozen versions: {id: (binding, bundle)}, decoded by the lab's own loader."""
        path = self.root / "logs" / "paper_lab" / "lab.json"
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime == self._books[0] or self.clock() - self._books[1] < RELOAD_S:
            return self._versions
        try:
            books = lab.experiments.read(path, None) or {}
        except (OSError, ValueError) as error:   # a book being rewritten: keep the last set
            self._fail(error)
            return self._versions
        found = {}
        for acct in books.get("accounts") or []:
            cid, candidate = acct.get("experiment_id"), acct.get("experiment")
            if not cid or not candidate or len(found) >= MAX_VERSIONS:
                continue
            old = self._versions.get(cid)
            if old and old[0]["policy_hash"] == acct.get("experiment_hash"):
                found[cid] = old
                continue
            try:
                bundle = lab.load_experiment(candidate)
            except Exception as error:  # noqa: BLE001  as the lab: that version sits out
                self.log("live_shadow_version_unavailable", experiment_id=cid, reason=f"{error}"[:200])
                continue
            found[cid] = ({"id": cid, "policy_hash": acct.get("experiment_hash"), "frozen_ms": candidate["frozen_ms"],
                           "start_ms": max(candidate["frozen_ms"], acct.get("pair_start_ms", 0))}, bundle)
        self._versions, self._books = found, (mtime, self.clock())
        return found

    def bars(self, lab, markets, now_ms):
        stream = self.stream() if self.stream else None
        out, why = [], {}
        for inst in markets:
            rows = stream.candles(inst, "1m", CANDLES, now_ms) if stream is not None else None
            if rows is None:
                why[inst] = "Live's market stream has no complete 1m candles for this minute"
                continue
            out.append(({"fut": inst}, lab.closed_candles(rows)))
        return out, why

    def record(self, job):
        """One round: the lines it wrote."""
        from tools import manifest
        lab = _lab()
        started, cutoff = self.clock(), job["cutoff"]
        volumes = (lambda ids: self.volumes_at(ids, cutoff)) if self.volumes_at is not None else self.volumes
        versions = self.versions(lab)
        bars, no_bars = self.bars(lab, job["markets"], cutoff + MINUTE_MS - 1)
        last = {m["fut"]: c1[-1]["ts"] if c1 else None for m, c1 in bars}
        by_strategy = {}
        lines, coverage = [], {}
        for cid, (binding, bundle) in versions.items():
            if cutoff < binding["start_ms"]:
                coverage[cid] = {"status": "NOT_YET"}
                continue
            if self.clock() - started > BUDGET_S:
                coverage[cid] = {"status": "BUDGET"}
                continue
            candidate = bundle["candidate"]
            recipe = (candidate.get("definition") or {}).get("entry_recipe")
            try:
                if recipe:
                    notes, evaluated = _Notes(), set()
                    offered = lab.recipe_signals(notes, candidate, bars, cutoff, evaluated)
                    why = {**no_bars, **notes.why}
                    own = set(candidate["definition"].get("markets") or ())
                else:
                    offered, missing = version_offers(lab, candidate, bars, cutoff, self, volumes, by_strategy)
                    why, own = {**no_bars, **missing}, None
                    evaluated = {m["fut"].split("-")[0] + "USDT" for m, _ in bars} - {
                        i.split("-")[0] + "USDT" for i in missing}
                decided = job.get("now", cutoff)   # Live's clock at its round; older than one candle is "stale"
                decisions = {d["coin"]: d for d in lab.version_decisions(bundle, offered, decided)} if offered else {}
            except Exception as error:  # noqa: BLE001  as the lab: the whole version skips this minute
                coverage[cid] = {"status": "ERROR", "reason": f"{error}"[:200]}
                lines.append({"event": "shadow_decision", "decision_ms": cutoff, "binding": binding,
                              "kind": candidate.get("kind"), "status": "ERROR", "reason": f"{error}"[:200]})
                continue
            coverage[cid] = {"status": "OK", "evaluated": sorted(evaluated)}
            for inst in job["markets"]:
                coin = inst.split("-")[0] + "USDT"
                signal = (offered.get(coin) or (None, None))[1]
                live = job["live"].get(inst) or []
                if signal is None and not live:
                    continue
                line = {"event": "shadow_decision", "decision_ms": cutoff, "inst_id": inst, "coin": coin,
                        "binding": binding, "kind": candidate.get("kind"), "signal_id": None, "action": "skip",
                        "exit": None, "live": live,
                        "age": {"candle_ms": cutoff - last[inst] if last.get(inst) is not None else None}}
                if signal is None:
                    reason = why.get(inst) or ("not one of its frozen markets" if own is not None and coin not in own
                                               else None)
                    line.update(status="MISSING" if inst in why else "NO_SIGNAL", reason=reason)
                else:
                    d = decisions.get(coin)
                    inputs = signal.get("inputs") or {}
                    line["age"]["signal_to_decision_ms"] = decided - signal["ts_ms"]
                    line.update(signal_id=source_id(inst, cutoff, signal["strategy"]), strategy=signal["strategy"],
                                side=str(signal["action"]).lower(), score=signal["score"], inputs=inputs,
                                inputs_hash=manifest.digest({"inputs": inputs, "score": signal["score"], "coin": coin}),
                                missing_inputs=sorted(k for k, v in inputs.items() if v is None))
                    if d is None:
                        line.update(status="MISSING", reason="required decision-time inputs unavailable")
                    else:
                        trade = d["action"] == "trade"
                        line.update(status="DECIDED", action="trade" if trade else "skip",
                                    exit=d.get("exit") if trade else None, policy_action=d["action"],
                                    policy_exit=d.get("exit"), score_bps=d.get("score_bps"), why=d.get("why"))
                lines.append(line)
        now = int(self.clock() * 1000)
        for line in lines:
            line["ts_ms"] = now
            if "age" in line:
                line["age"]["observed_ms"] = now - cutoff
        lines.append({"event": "shadow_round", "ts_ms": now, "decision_ms": cutoff, "markets": len(job["markets"]),
                      "no_candles": sorted(no_bars), "versions": coverage, "dropped_rounds": self.dropped})
        self.out.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(line, allow_nan=False, default=str) + "\n" for line in lines)
        with append_jsonl(self.out) as fh:
            fh.write(text)
        return lines
