"""The final exam before a model may go to the paper test, on weeks no model learned from (tools/holdout.py).

    .venv\\Scripts\\python.exe tools\\final_exam.py

Who may take it: the one model in place (models/lightgbm_all_<rule>.txt, the only kind the round can promote) when
  - its champion test was won against the champion (or, without one, against every breakout), and
  - the walk-forward test of its table puts its recipe above zero per trade and above every breakout (a model tuned
    by Optuna, B30, has the walk-forward of its own settings in its .json), and
  - it learned only from trades decided before the block began, and
  - it never took the exam: a model takes it once, and its .json keeps the result ("final_exam").
Otherwise it says "no candidate" and why, and reads no trade of the block.
a challenger (XGBoost, CatBoost, the newest forest run) sits it too, once, when it won its champion test against
the one model in place (without one: every breakout), learned only before the block and has its answers for the block
(<name>.exam.npy, made in the agent's Python with its other answers), and its own walk-forward (xgb, cat, arf in
walk_forward.json) passes the same bar as the one model's: one bar for every model. Its champion in the exam is the
one model in place. The tuned model needs nothing of its own: it sits it as the one model, once it
took the place.
The exam: the trades of its table that lie in the block, after costs, the model's picks against those of the champion
before it (the newest dated lightgbm_all_<rule>_<date>.txt; without one, every breakout) and every breakout. It passes
with at least ct.MIN_PART trades of its own, above zero per trade, and better than the champion per trade.
Only pass or fail may be used: nothing tunes, trains or chooses on these numbers, or the block is spent.
B152 (the Analyst's B152-ledger.md): only the frozen candidate in models/candidate sits it, once per hash, and only
after tools/evidence.ready says its trades after the freeze are credible positive on both cost rows, against zero and
against the champion (no walk-forward point gate). The one model in place and the challengers no longer sit it: the
period was seen during design; B279 below replaced "one more sitting, then it is spent". The sitting is labelled like
every ledger line, on the fixed and the simulated costs (7-day blocks); the candidate takes the place only when it
passed and both rows are credible positive (B145's promote), else it is set aside.
Every champion-test winner sits it. A winner that finds the slot taken
is frozen into models/candidate/queue; when the slot is free, the first frozen moves up (advance). A queued one past
the timeout after its own freeze, or whose pinned rules no longer match (a champion promoted since), leaves to
afgevallen with its reason. Each sitting faces q < Q / m on its ledger rows, m = earlier sittings + 1 (evidence.exam_m).
Current exam:
the 16-week prospective wait and the fixed August-October block are no longer the exam. The LightGBM candidate and the
champion sit the newest four complete weeks that neither learned, tuned or chose on, with the 14-day gap after the last
used decision. The window is reserved inside the round. On the production path a pass goes through the b406 bundle
(exit exam, pending.json, Demo acceptance, promote_bundle). The older path still uses B145 promote. Both stay Demo.
Live is not written. No unseen window, or too few trades in it, is "no exam this round" and is not a pass.
Writes logs/training/final_exam.json (the dashboard reads it), a report, and the model's own entry.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from tools.frozen_round import ROUND_ID_ENV  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import PROMOTION_JOURNAL, atomic_output, atomic_write  # noqa: E402
import boosters  # noqa: E402   B114: the challengers' names and their answers for the block
import champion_test as ct  # noqa: E402
import executable  # noqa: E402   B150: the view its trades are read in
import holdout  # noqa: E402
import manifest  # noqa: E402   B151: the manifest of the table a model sat on
import train_all_strategies as ta  # noqa: E402
import learning_round as lr  # noqa: E402   B145: where a new champion waits for this exam, and the move
import evidence  # noqa: E402   ledger lines; B412 no longer waits on the 16-week prospective gate
from engine.learning import exam_window  # noqa: E402   B412: the reserved rolling window

PROMOTED = 12   # main's exit code when a waiting model passed and took the champion's place
NO_EXAM = "no exam this round"   # not a pass, and not a reason to retire the candidate


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def previous_champion(models: Path, rule: str) -> Optional[Path]:
    """The champion before the one in place: the newest lightgbm_all_<rule>_<date>.txt the learning round kept."""
    found = sorted(f for f in Path(models).glob(f"lightgbm_all_{rule}_*.txt")
                   if re.fullmatch(rf"lightgbm_all_{re.escape(rule)}_\d{{8}}-\d{{4}}", f.stem) and f.with_suffix(".json").exists())
    return found[-1] if found else None


def candidate(models: Path, out_dir: Path, rule: str) -> Tuple[Optional[Path], str]:
    """(the model that may take the exam, None if none; why not, or its table's name). B145: a model waiting in
    models/candidate (it won its champion test this round) comes first; else the one model in place."""
    place = Path(models) / f"lightgbm_all_{rule}.txt"
    slot = lr.waiting_path(models, place)
    if slot.exists():
        meta = _read(slot.with_suffix(".json"))   # no walk-forward point gate; its evidence after the freeze is
        why = f"{slot.name} waits without its .json" if not meta else _unfit(slot.name, meta, rule, out_dir, need_table=False)
        return (None, why) if why else (slot, str(meta["table"]))
    meta = _read(place.with_suffix(".json"))
    if not place.exists() or not meta:
        return None, f"there is no one model for the exit rule {rule}"
    why = _unfit(place.name, meta, rule, out_dir) or _unwalked(meta, "lightgbm", out_dir)
    return (None, why) if why else (place, str(meta["table"]))


def _unwalked(meta: Dict[str, Any], kind: str, out_dir: Path) -> Optional[str]:
    """Why the walk-forward test of its table does not let this kind of model (lightgbm, xgb, cat, arf) sit the exam,
    or None: it must be above zero per trade and above every breakout."""
    wf = meta.get("walk_forward") or _read(Path(out_dir) / "walk_forward.json")
    one, every = ((wf.get("models") or {}).get(k) or {} for k in (kind, "breakout"))
    if wf.get("table") != meta.get("table") or one.get("net_bps") is None:
        return "no walk-forward test was run on its table"
    if one["net_bps"] <= 0 or (every.get("net_bps") is not None and one["net_bps"] <= every["net_bps"]):
        return "its walk-forward test was not above zero and above every breakout"
    return None


def _unfit(name: str, meta: Dict[str, Any], rule: str, out_dir: Path, need_table: bool = True) -> Optional[str]:
    """Why this model may not sit the exam (it sat it, it did not win its champion test, it learned after the block
    began, its table is gone), or None."""
    if meta.get("final_exam"):
        was = meta["final_exam"]
        return f"{name} took it on {was.get('made')}: {'passed' if was.get('passed') else 'failed'}"
    won, place = (meta.get("champion_test") or {}).get("won") or {}, f"lightgbm_all_{rule}.txt"
    if not won.get("entry.txt", won.get(place, won.get("breakout"))):   # without a champion: every breakout
        return f"{name} did not win its champion test"
    # the exam is the rolling window. A model may sit when it records how far its decisions were used.
    if exam_window.last_used_ms(meta) is None:
        return "it does not record how far its decisions were used"
    if need_table and not (Path(out_dir) / str(meta.get("table"))).exists():
        return f"its table {meta.get('table')} is not in {out_dir}"
    return None


def challengers(models: Path, rule: str) -> List[Path]:
    """The answers of XGBoost, CatBoost and the newest forest run that were trained (their .json is there)."""
    arf = sorted(Path(models, "arf").glob(f"arf_{rule}_[0-9]*.json"), key=lambda f: (f.stat().st_mtime, f.name))[-1:]
    found = [*(Path(models) / "challengers" / f"{k}_{rule}.json" for k in boosters.LIBRARIES), *arf]
    return [m.with_suffix(".npy") for m in found if m.exists()]


def _mean(x) -> Optional[float]:
    return round(float(x.mean()), 2) if len(x) else None


def _both_costs(net, sim, pick, champ_mask, rules, result: Dict[str, Any]) -> Dict[str, Any]:
    """Both cost rows, on the same window. Too few trades in the window is not a pass and not a fail."""
    import numpy as np
    net, sim = np.asarray(net, dtype=float), np.asarray(sim, dtype=float)
    pick, champ_mask = np.asarray(pick, dtype=bool), np.asarray(champ_mask, dtype=bool)
    need = int(rules["min_part"])
    fixed_rows = int(np.isfinite(net).sum()) if len(net) else 0
    sim_rows = int(np.isfinite(sim).sum()) if len(sim) else 0
    if fixed_rows < need or sim_rows < need:
        result.update(exam_possible=False, passed=False,
                      why=(f"the unseen window has {fixed_rows} fixed-cost trades and {sim_rows} simulated-cost trades; "
                           f"an exam needs at least {need} of each"))
        return result

    def rows(y, mask):
        ok = mask & np.isfinite(y)
        return y[ok]

    mine_f, champ_f = rows(net, pick), rows(net, champ_mask)
    mine_s, champ_s = rows(sim, pick), rows(sim, champ_mask)
    fa, fb, sa, sb = _mean(mine_f), _mean(champ_f), _mean(mine_s), _mean(champ_s)
    if fb is None or sb is None:
        result.update(exam_possible=False, passed=False,
                      why="the champion took no trades in the window, so there is no score to beat")
        return result
    passed = (len(mine_f) >= need and len(mine_s) >= need and fa is not None and sa is not None
              and fa > 0 and sa > 0 and fa > fb and sa > sb)
    result.update(exam_possible=True, passed=bool(passed), per_trade_bps=fa, champion_per_trade_bps=fb,
                  sim_per_trade_bps=sa, champion_sim_per_trade_bps=sb, taken=int(len(mine_f)),
                  sim_taken=int(len(mine_s)), champion_taken=int(len(champ_f)))
    return result


def exam(table: Path, model: Path, champion: Optional[Path], rules, window) -> Dict[str, Any]:
    """One sitting on the rolling window."""
    rules = rules or evidence.exam_rules(champion)
    players = [str(model), *([str(champion)] if champion else [])]
    data = ta.read(table, (*ct.inputs_for(players), "net_sim_bps", "raw_score"), span=window)
    X, net, ts, strat = ta.arrays(data)
    import numpy as np
    cut = evidence.score_cut(rules)   # the cut the candidate was frozen under (0.60 before B293)
    ok = ~(X[:, -1] - ta.CUT_PENALTY < cut - 1e-6)   # a row without a raw score: the replay took it, it stays
    high = ta.high_band(X[ok, -1:], ["raw_score"])
    sim, X, net, ts, strat = X[ok, -2], X[ok, :-2], net[ok], ts[ok], strat[ok]
    if not len(net):
        pick = np.zeros(0, dtype=bool)
    else:
        pick = ct.picks(str(model), X, strat)
    breakout = ct.picks("breakout", X, strat) if len(net) else np.zeros(0, dtype=bool)
    champ_mask = ct.picks(str(champion), X, strat) if champion and len(net) else breakout
    mine, every = net[pick], net[breakout] if len(net) else net
    theirs = net[champ_mask] if len(net) else every
    a, b = _mean(mine), _mean(theirs)
    passed = len(mine) >= rules["min_part"] and a is not None and a > 0 and (b is None or a > b)
    result = {"made": time.strftime("%Y-%m-%d %H:%M"), "table": Path(table).name,
              "block": exam_window.said(window), "exam_possible": True,
            "trades": int(len(net)), "taken": int(len(mine)), "per_trade_bps": a, "score_cut": cut,
            "bands": ta.bands(mine, high[pick]),
            "champion": champion.name if champion else "breakout", "champion_taken": int(len(theirs)),
            "champion_per_trade_bps": b, "breakout_taken": int(len(every)), "breakout_per_trade_bps": _mean(every),
            "passed": bool(passed), "min_part": rules["min_part"], "chance": ct.bootstrap.chance(ts[pick], mine),   # a report, not the pass rule
            "chance7": {cost: {**ct.bootstrap.chance(ts[ok], y[ok], drawdown=False, block_days=rules["block_days"],
                                                    draws=rules["draws"], seed=rules["seed"]),   # the ledger's
                               "months": evidence.months_of(ts[ok], y[ok], rules["month_least"])}                           # rows of it
                        for cost, y in (("fixed", net), ("sim", sim)) if cost in rules["costs"] for ok in [pick & ~np.isnan(y)]}}
    return _both_costs(net, sim, pick, champ_mask, rules, result)


def report(model: Path, r: Dict[str, Any]) -> str:
    pct = lambda bps: "no trades" if bps is None else f"{bps / 100:+.2f}% per trade"  # noqa: E731
    return "\n".join([
        f"FINAL EXAM (B41), made {r['made']}",
        f"Model: {model.name}, on its table {r['table']}.",
        f"The exam weeks: {r['block']}: {r['trades']} trades no model learned from and no choice was made on.",
        executable.RAW_VIEW,
        "",
        f"  the model takes      {r['taken']:>7} trades, {pct(r['per_trade_bps'])}",
        f"  the champion         {r['champion_taken']:>7} trades, {pct(r['champion_per_trade_bps'])} ({r['champion']})",
        f"  every breakout       {r['breakout_taken']:>7} trades, {pct(r['breakout_per_trade_bps'])}",
        f"  B293: judged at the score cut it was frozen under ({r.get('score_cut', 0.60):.2f} after costs); the model's "
        f"{ta.bands_said(r.get('bands'))}",
        "",
        f"  POINT CHECK (a detail, not the decision): {'passed' if r['passed'] else 'failed'} (at least {r['min_part']} "
        "trades, above zero, and better than the champion before it); B152's two ledger labels decide, below",
        "",
        "NOTES",
        "  - A model takes this exam once. Use its recorded verdict: tuning or choosing on these numbers spends the block.",
        "  - Passing moves nothing. Whether the model goes to the paper test is your call. This is not investment advice.",
        ""])


def _status(out_dir: Path, status: Dict[str, Any]) -> None:
    atomic_write(Path(out_dir) / "final_exam.json", json.dumps(status, indent=1))


def _queue_timeout(models: Path, model: Path, now: int) -> Optional[str]:
    """Why this frozen model has waited past 12 weeks after its data end, or None."""
    fz = evidence.frozen_of(Path(models), model) or {}
    stamps = [stamp for stamp in (exam_window.last_used_ms(_read(model.with_suffix(".json"))), fz.get("freeze_time"))
              if type(stamp) is int]
    ended = max(stamps) if stamps else now
    if now - ended >= exam_window.QUEUE_WEEKS * exam_window.WEEK_MS:
        return (f"queue timeout: no exam within {exam_window.QUEUE_WEEKS} weeks of the later of its data end and its freeze "
                f"({exam_window.QUEUE_WEEKS} weeks covers the 8.0-8.9 week wait and about 3 weeks of margin)")
    return None


def advance(models: Path, place: Path, now_ms: Optional[int] = None,
            train: Optional[Path] = None, table: Optional[Path] = None, *, control=None) -> List[Dict[str, str]]:
    """Queued winners past the timeout after their own freeze leave; then, while the slot is free, the first
    frozen moves up, unless its pinned rules no longer match (it leaves with that reason). Returns who left."""
    slot, left = lr.waiting_path(models, place), []
    control = place if control is None else control
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    late_slot = _queue_timeout(models, slot, now) if slot.exists() else None
    if late_slot:
        left.append(set_aside(slot, Path(models), late_slot))
    for f in lr.queued(models, place):
        fz = evidence.frozen_of(Path(models), f) or {}
        weeks = (fz.get("rules") or {}).get("timeout_weeks", evidence.TIMEOUT_WEEKS)
        late = _queue_timeout(models, f, now)
        if late:
            why = late
        elif "prospective" in fz:
            # the 16-week prospective wait is gone. A queued winner moves up when the slot is free.
            # Its pinned control still has to match. The queue timeout above is what stops the queue growing.
            why = None if slot.exists() else evidence.exam_rule_error(fz, control, f)
        elif now - int(fz.get("freeze_time", now)) > weeks * evidence.WEEK_MS:
            why = f"inconclusive, timed out in the exam queue ({weeks} weeks after its freeze)"
        elif slot.exists():
            why = None
        else:
            why = evidence.exam_rule_error(fz, control, f) if fz else "not frozen"
        if why:
            left.append(set_aside(f, Path(models), why))
        elif not slot.exists():
            lr._move(f, slot)
        if not any(f.parent.iterdir()):
            f.parent.rmdir()
    return left


def _queue_said(models: Path, place: Path, out_dir: Path, left: List[Dict[str, str]]) -> Dict[str, Any]:
    """What the training page shows: who waits, and the next sitting's bar."""
    m = evidence.exam_m(out_dir)
    return {"queued": len(lr.queued(Path(models), place)), "next_exam_m": m, "next_exam_q": round(evidence.Q / m, 6),
            **({"queue_left": left} if left else {})}


def _window_for(out_dir, table, slot, champion, models):
    """The reserved window when it is still unseen for both models, else (None, why)."""
    if table is None or not Path(table).is_file():
        return None, "no trade table for this round"
    reserve = exam_window.read_reserve(out_dir)
    if type(reserve.get("start_ms")) is not int or type(reserve.get("end_ms")) is not int:
        return None, reserve.get("why") or "this round reserved no unseen exam window"
    if exam_window.raw_table(str(reserve.get("table") or "")) != exam_window.raw_table(Path(table).name):
        return None, "the reserved exam window belongs to another table"
    start, end = int(reserve["start_ms"]), int(reserve["end_ms"])
    if end - start != exam_window.WEEKS * exam_window.WEEK_MS:
        return None, "the reserved exam window is not 4 complete weeks"
    digest = evidence.file_hash(slot) if slot is not None and Path(slot).is_file() else None
    sat = [row for row in exam_window.history_rows(out_dir) if digest and row.get("model") == digest]
    if sat and (int(sat[-1].get("start_ms") or 0), int(sat[-1].get("end_ms") or 0)) != (start, end):
        sat_window = (int(sat[-1]["start_ms"]), int(sat[-1]["end_ms"]))
        return None, f"it sat {exam_window.said(sat_window)}, but the sitting did not finish; one window per model"
    if not sat and exam_window.history_end(out_dir) > start:
        return None, "these weeks were already used for an exam"
    for model in (slot, champion):
        if model is None or not Path(model).is_file():
            continue
        used = exam_window.last_used_ms(_read(Path(model).with_suffix(".json")))
        if used is None:
            return None, (f"{Path(model).name} does not record how far its decisions were used "
                          "(no used_through_ms and no period.to), so the exam cannot prove the window was unseen")
        if used + exam_window.GAP_MS > start:
            return None, f"{Path(model).name} was used inside the 14-day gap before the exam window"
    overlap = exam_window.artifact_overlap(out_dir, models, start, Path(table).name)
    if overlap:
        return None, overlap
    from engine.learning import learned_loop
    root = Path(models).parent
    pin = learned_loop.active_bundle(root)
    if pin:
        used = learned_loop.verify_bundle(root, pin).get("used_through_ms")
        if type(used) is int and used + exam_window.GAP_MS > start:
            return None, "the champion's exit models were fitted inside the 14-day gap before the exam window"
    return (start, end), None


def _window_status(start: int, end: int) -> Dict[str, Any]:
    return {"start_ms": start, "end_ms": end, "weeks": exam_window.WEEKS, "gap_ms": exam_window.GAP_MS,
            "text": exam_window.said((start, end))}


def run(models: Path, out_dir: Path, rule: str, *, round_id: str | None = None, b406=False) -> Dict[str, Any]:
    """The exam if there is a candidate; returns (and writes) the status the dashboard shows."""
    made = time.strftime("%Y-%m-%d %H:%M")
    place = Path(models) / f"lightgbm_all_{rule}.txt"
    slot = lr.waiting_path(models, place)
    journal = Path(out_dir) / PROMOTION_JOURNAL
    if journal.exists():
        pending = json.loads(journal.read_text(encoding="utf-8"))
        if not pending["committed"]:
            return _complete_promotion(slot, place, journal, pending)
        if round_id is not None and pending["round"] == round_id:
            _status(out_dir, pending["result"])
            return pending["result"]
    from engine.learning import learned_loop
    root = Path(models).parent
    if b406 and (pin := learned_loop.pending_bundle(root)):
        learned_loop.demo_receipt(root, pin, [], int(time.time() * 1000))
        manifest_pin, exam_pin, demo_pin = learned_loop.evidence(root, pin)
        demo_result = learned_loop.read(learned_loop.bundle_path(root, pin) / "demo.json")
        slot_pin = learned_loop.read(slot.with_suffix(".json")).get("demo_bundle")
        pending_slot = (slot.exists() and slot_pin in (None, pin)
                        and manifest.sha256(slot) == manifest_pin["files"][learned_loop.ENTRY])
        if demo_result.get("bundle") == pin and demo_result.get("status") == "rejected" and (
                demo_result.get("exam_sha256") == learned_loop._digest(exam_pin)):
            if pending_slot:
                rejected = set_aside(slot, Path(models), "same-bundle Demo acceptance failed")
            else:
                rejected = {"why": "same-bundle Demo acceptance failed"}
            (learned_loop.bundle_home(root) / "pending.json").unlink(missing_ok=True)
            status = {"made": made, "verdict": "failed", "bundle": pin, "set_aside": rejected,
                      "why": rejected["why"]}
            _status(out_dir, status)
            return status
        if demo_pin and learned_loop.promote_bundle(root, pin):
            if pending_slot:
                set_aside(slot, Path(models), "retained in the published bundle")
            (learned_loop.bundle_home(root) / "pending.json").unlink(missing_ok=True)
            status = {**exam_pin, "promotion": {"model": learned_loop.ENTRY, "bundle": pin, "backup": None}}
            _status(out_dir, status)
            return status
        # The verified bundle owns its paper trial. Free the exam slot for queued fits,
        # including recovery if the round stopped after writing the pending pointer.
        if pending_slot:
            set_aside(slot, Path(models), "exam passed; retained in the published bundle")
        if not slot.exists() and not lr.queued(Path(models), place):
            status = {"made": made, "verdict": "no candidate", "waiting": pin,
                      "why": "Waiting for same-bundle Demo acceptance"}
            _status(out_dir, status)
            return status
    table = ta.newest_table(Path(out_dir))
    now = int(time.time() * 1000)
    active = learned_loop.active_bundle(root) if b406 else None
    control = learned_loop.bundle_path(root, active) / learned_loop.ENTRY if active else place
    left = advance(Path(models), place, now, out_dir, table, **({"control": control} if active else {}))
    model, why = candidate(models, out_dir, rule)
    if slot.exists():   # the champion test's winner sits the exam against the champion in place; B152: only
        late = evidence.pin_late(Path(models), slot, control, Path(out_dir))   # a legacy freeze, never blocked forever
        if late:
            print(f"  Final exam: {late[1]}", flush=True)
        if late and late[0] == "rejected":
            status = {"made": made, "verdict": "no candidate", "why": late[1], "set_aside": set_aside(slot, Path(models), late[1])}
            status["challengers"] = [{"model": a.name, "verdict": "no candidate",
                                      "why": "B152: a challenger sits it only as a frozen candidate"} for a in challengers(models, rule)]
            status.update(_queue_said(models, place, out_dir, left))
            _status(out_dir, status)
            return status
        freeze = evidence.frozen_of(Path(models), slot)
        rule_error = evidence.exam_rule_error(freeze, control, slot)
        rules_of = (freeze or {}).get("rules")
        control_rule = rules_of.get("control") if isinstance(rules_of, dict) else None
        pinned = control_rule.get("model_sha256") if isinstance(control_rule, dict) else None
        binding = {} if not rule_error else {   # the frozen hash, the control it froze (None: unknown) and the
            "rules_sha256": freeze.get("rules_sha256"), "code_hash": freeze.get("code_hash"),   # champion seen now
            "freeze_time": freeze.get("freeze_time"),
            "control_frozen": pinned if isinstance(pinned, str) and re.fullmatch(r"[a-f0-9]{64}", pinned) else None,
            "control_observed": evidence.file_hash(control) if control.exists() else None}
        window = window_why = None
        if model is not None and not rule_error:
            window, window_why = _window_for(out_dir, table, slot, control if control.exists() else None, models)
        if rule_error:
            status = {"made": made, "verdict": "blocked", "model": slot.name, "why": rule_error, **binding}
        elif model is None and table is not None:
            status = {"made": made, "verdict": "no candidate", "why": why, **binding}
            status["set_aside"] = set_aside(slot, Path(models), status["why"])
        elif window is None and window_why and "one window per model" in window_why:
            status = {"made": made, "verdict": "failed", "model": slot.name, "why": window_why,
                      "set_aside": set_aside(slot, Path(models), window_why)}
        elif model is None or window is None:
            status = {"made": made, "verdict": NO_EXAM, "model": slot.name,
                      "why": window_why or "no trade table for this round"}
        else:
            h = evidence.file_hash(slot)
            rules = (freeze or {}).get("rules") or evidence.exam_rules(control)
            earlier = evidence.read(out_dir)
            # A previous process may have recorded the sitting before saving the model verdict.
            m = next((row["exam_m"] for row in earlier if row.get("what") == "final exam"
                      and row.get("code_hash") == h and type(row.get("exam_m")) is int and row["exam_m"] > 0),
                     None) or evidence.exam_m(out_dir)
            pin, unseen_from = None, window[0] - exam_window.GAP_MS
            if b406:
                entry_digest = manifest.sha256(model)
                marker = learned_loop.bundle_home(root) / f"staged-{entry_digest}.json"
                published = learned_loop.read(model.with_suffix(".json")).get("demo_bundle")
                pin = learned_loop.read(marker).get("bundle")
                if published and not learned_loop.verify_bundle(root, published).get("entry_only"):
                    pin = published
                if pin is not None:
                    try:
                        used = learned_loop.verify_bundle(root, pin).get("used_through_ms")
                        if type(used) is not int or used >= unseen_from:
                            pin = None
                    except (OSError, ValueError):
                        pin = None
                if pin is None:
                    try:
                        pin = learned_loop.fit_staged(root, model, unseen_from)
                    except learned_loop.ExitDataUnavailable as error:
                        status = {"made": made, "verdict": NO_EXAM, "waiting": h, "why": str(error)}
                        _status(out_dir, status)
                        return status
                    except (OSError, ValueError, TypeError) as error:
                        status = {"made": made, "verdict": "no candidate", "waiting": h, "why": str(error)}
                        _status(out_dir, status)
                        return status
                    learned_loop.write(marker, {"bundle": pin})
                staged = learned_loop.verify_bundle(root, pin)
                if staged["files"][learned_loop.ENTRY] != entry_digest:
                    raise ValueError("the staged entry and exam candidate differ")
            start, end = window
            scored = Path(table) if table is not None else Path(out_dir) / why
            status = {"made": made, "window": _window_status(start, end),
                      **_sit(model, scored, control if control.exists() else None, out_dir, rules, window)}
            warnings = exam_window.overlap_warnings(out_dir, models, Path(table).name) if table is not None else []
            if warnings:
                status["overlap_warning"] = "; ".join(warnings)
            status["rules_sha256"] = (freeze or {}).get("rules_sha256")
            status["exam_m"], status["exam_q"] = m, round(rules["q"] / m, 6)
            chance = status.pop("chance7")
            sat = status.pop("result", {})
            if not sat.get("exam_possible", True):
                status.update(verdict=NO_EXAM, why=sat.get("why") or "the window cannot be scored", model=slot.name)
            else:
                # Record the sitting before the ledger write. A later stop must not let this hash sit another window.
                exam_window.mark_examined(out_dir, start, end, Path(table).name if table is not None else "", h)
                rows = [
                    {**evidence.line("final exam", slot.name, chance[cost], code_hash=h, exam_sat=True,
                                     cost_column=cost, post_freeze=False, months=chance[cost].get("months"),
                                     data_window=[start, end]), "exam_rules": rules, "exam_m": m}
                    for cost in rules["costs"]]
                evidence.append(out_dir, rows)   # before any promote or set-aside: a held lock leaves both in place
                took = bool(sat.get("passed"))
                status["verdict"] = "passed" if took else "failed"
                if not pin:
                    ct.keep_in_meta(str(slot), {**sat, "passed": took, "verdict": status["verdict"],
                                               "rules_sha256": status["rules_sha256"], "exam_m": m,
                                               "window": status["window"]}, key="final_exam")
                conclusion = ("PASSED: it takes the champion's place for Demo. Live is unchanged."
                              if took else "FAILED: it is set aside. Live is unchanged.")
                detail = report(slot, sat) + manifest.line(out_dir, scored) if sat else ""
                atomic_write(Path(status["report"]),
                             f"{detail}\nB412: both cost rows on {status['window']['text']}. {conclusion}\n")
                if took and pin:
                    exits = learned_loop.exam_exits(root, scored, pin, rules["min_part"],
                                                   evidence.score_cut(rules), window=window)
                    status.update(exits, bundle=pin, entry_sha256=entry_digest, entry_metric=sat.get("per_trade_bps"))
                    learned_loop.write(learned_loop.bundle_path(root, pin) / "exam.json", status)
                    if exits["exit_verdict"] == "passed":
                        learned_loop.demo_receipt(root, pin, [], now)
                        learned_loop.write(learned_loop.bundle_home(root) / "pending.json", {"bundle": pin})
                        set_aside(slot, Path(models), "exam passed; retained in the published bundle")
                        status["waiting"] = pin
                        status["why"] = "Exam passed; waiting for same-bundle Demo acceptance"
                    else:
                        status["verdict"] = "failed"
                        status["set_aside"] = set_aside(slot, Path(models), "the combined exit exam failed")
                elif took:
                    status.update(_queue_said(models, place, out_dir, left))
                    status.pop("waiting", None)
                    status["challengers"] = [{"model": a.name, "verdict": "no candidate",
                                              "why": "B152: a challenger sits it only as a frozen candidate"}
                                             for a in challengers(models, rule)]
                    return promote(slot, place, journal, status, round_id)
                else:
                    if pin:
                        status.update(bundle=pin, entry_sha256=entry_digest)
                        learned_loop.write(learned_loop.bundle_path(root, pin) / "exam.json", status)
                    status["set_aside"] = set_aside(slot, Path(models),
                                                   "the rolling exam: not above zero on both cost rows and better than the champion")
    else:
        status = {"made": made, "verdict": "no candidate",
                  "why": "no frozen LightGBM candidate is waiting for the rolling exam"}
    status.update(_queue_said(models, place, out_dir, left))
    status["challengers"] = [{"model": a.name, "verdict": "no candidate",   # B114's sittings end with B152
                              "why": "B152: a challenger sits it only as a frozen candidate"} for a in challengers(models, rule)]
    _status(out_dir, status)
    return status


def promote(slot: Path, place: Path, journal: Path, status: dict, round_id: str | None) -> dict:
    """Keep the original champion readable and retain both generations until the promotion can be recovered."""
    backup = None
    if place.exists():
        dated = time.strftime("%Y%m%d-%H%M", time.localtime(place.stat().st_mtime))
        backup = f"{place.stem}_{dated}{place.suffix}"
    result = {**status, "promotion": {"made": time.strftime("%Y-%m-%d %H:%M"), "model": place.name, "backup": backup}}
    data = {"round": round_id, "committed": False, "result": result,
            "old": [_published_hash(path) for path in (place, place.with_suffix(".json"))],
            "new": [manifest.sha256(path) for path in (slot, slot.with_suffix(".json"))]}
    atomic_write(journal, json.dumps(data))
    return _complete_promotion(slot, place, journal, data)


def _published_hash(path):
    try:
        return manifest.sha256(path)
    except FileNotFoundError:
        return None


def _complete_promotion(slot: Path, place: Path, journal: Path, data: dict) -> dict:
    result = data["result"]
    promotion = result["promotion"]
    backup = promotion["backup"]
    if promotion["model"] != place.name or (backup and not re.fullmatch(
            rf"{re.escape(place.stem)}_\d{{8}}-\d{{4}}{re.escape(place.suffix)}", backup)):
        raise ValueError("The promotion journal names another model")

    def publish(source, target, sha):
        if _published_hash(target) == sha:
            return
        if manifest.sha256(source) != sha:
            raise ValueError("A model in the promotion journal changed")
        with atomic_output(target) as draft:
            shutil.copy2(source, draft)

    if backup:
        archive = place.with_name(backup)
        for source, target, sha in zip((place, place.with_suffix(".json")),
                                       (archive, archive.with_suffix(".json")), data["old"]):
            if sha is not None:
                publish(source, target, sha)
    for source, target, sha in zip((slot, slot.with_suffix(".json")), (place, place.with_suffix(".json")), data["new"]):
        publish(source, target, sha)
    slot.unlink(missing_ok=True)
    slot.with_suffix(".json").unlink(missing_ok=True)
    _status(journal.parent, result)
    atomic_write(journal, json.dumps({**data, "committed": True}))
    return result


def set_aside(slot: Path, models: Path, why: str) -> Dict[str, str]:
    """A waiting model that failed or could not sit the exam goes where the round's losers go; the champion stays."""
    queue = f"_q{slot.parent.name}" if slot.parent.parent.name == "queue" else ""   # queued ones never collide
    to = models / "afgevallen" / f"{slot.stem}_exam{queue}_{time.strftime('%Y%m%d-%H%M')}{slot.suffix}"
    lr._move(slot, to)
    return {"model": to.name, "why": why}


def _sit(model: Path, table: Path, champion: Optional[Path], out_dir: Path, rules=None,
         window=None) -> Dict[str, Any]:
    """Measure the sample and stage the result for a decision in run()."""
    result = exam(table, model, champion, rules, window=window)
    rep = Path(out_dir) / f"final_exam_{model.stem}_{time.strftime('%Y%m%d-%H%M')}.txt"
    return {"verdict": "passed" if result["passed"] else "failed", "model": model.name, "report": str(rep),
            "chance7": result["chance7"], "result": result}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The final exam on weeks no model learned from (read-only for the bots).")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--b406", action="store_true")
    ap.add_argument("--round-id", default=os.environ.get(ROUND_ID_ENV))
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir))
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 1
    try:
        got = run(Path(a.models), Path(a.out_dir), ta.rule_of(table), round_id=a.round_id, b406=a.b406)
    except ValueError as e:
        print(f"  The exam could not run: {e}", flush=True)
        _status(Path(a.out_dir), {"made": time.strftime("%Y-%m-%d %H:%M"), "verdict": "not run", "why": str(e)})
        return 1
    print(f"Final exam: {got['verdict']}" + (f" ({got['why']})" if got.get("why") else f", {got['model']}"), flush=True)
    if got.get("promotion"):
        print(f"B145: it passed and takes the champion's place; the champion before it is kept as "
              f"{got['promotion']['backup']}. Live's veto uses it only after the owner approves this version.", flush=True)
        return PROMOTED
    if got.get("set_aside"):
        print(f"B145: the waiting model is set aside ({got['set_aside']['why']}); the champion stays.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
