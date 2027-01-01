"""The bench rule for the training round.

A challenger that lost its test 4 rounds in a row is benched: it runs only every 4th round instead of every round
(an every-other-round step too: every 4th, not every 8th). One win brings it back to its normal cadence by itself.
Nothing is ever deleted. Its results come from the round's own records, read again every time:
  logs/training/champion_tests.jsonl        XGBoost, CatBoost, ExtraTrees, linear, lgbw, the forest, Optuna's tuned one
                                            (tools/champion_test.py): won or lost against the champion in place
  logs/training/lgbr_*_<YYYYMMDD-HHMM>.txt  lgbr's own recent test against lgbw (tools/boosters.py, B130)
  models/rl/*.json, models/afgevallen/rl/*.json, models/rl/latest.json   each agent against taking every signal
A result that is not known (no champion in place, no trades, a test that did not run) is never a loss: it is left out.
Never benched (not in KINDS): the learning round with the champion and its test, the replay, the final exam, the
walk-forward of the champion, the checks and the reports. Demo, Live and every bot file are untouched.
state/bench.json keeps per kind whether it is benched and how many rounds it sat out, and the last lines said.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from tools.desk_db import read_round_results
from engine.learning import training_store  # noqa: E402
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402

LOSSES = 4   # lost this many known tests in a row: benched
EVERY = 4    # a benched kind runs every 4th round
KINDS = {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "the linear baseline",
         "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades",
         "arf": "the Adaptive Random Forest", "tune": "Optuna tuning of the one model",
         "ppo": "the PPO agent", "rppo": "Recurrent PPO", "sac": "SAC"}
BOOSTERS = ("xgb", "cat", "ert", "lin", "lgbw", "lgbr")   # one step, tools/boosters.py --train --skip
AGENTS = ("ppo", "rppo", "sac")
TEST = {"lgbr": "its recent test against lgbw", **{a: "its test against taking every signal" for a in AGENTS}}
KEEP = 40    # lines kept in the state file
Result = Tuple[str, Optional[bool]]   # ("YYYY-MM-DD HH:MM", won / lost / None: not known)


def state_file(root: Path) -> Path:
    return Path(root) / "state" / "bench.json"


def _json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _kind(name: str, label: str) -> Optional[str]:
    if label == "tuned":
        return "tune"
    return next((k for k in ("xgb", "cat", "ert", "lin", "lgbw", "arf") if name.startswith(k + "_")), None)


def _t(made: str) -> float:
    """A record's "YYYY-MM-DD HH:MM" (local time) in seconds; 0 when it does not read."""
    try:
        return time.mktime(time.strptime(str(made)[:16], "%Y-%m-%d %H:%M"))
    except (ValueError, OverflowError):
        return 0.0


def _rounds(root: Path) -> List[tuple]:
    """(start, end) of every round of the automatic training and of the one running now."""
    out = []
    for r in read_round_results(root):
        try:
            out.append((float(r["started_s"]), float(r["finished_s"])))
        except (ValueError, KeyError, TypeError):
            continue
    # A full display budget can push these out of the summary; {} is no round, unreadable raises.
    st, _ = training_store.read_fields(Path(root) / "state" / "auto_train.json", (("state",), ("started_s",)))
    if st.get("state") == "running" and st.get("started_s"):
        out.append((float(st["started_s"]), float("inf")))
    return out


def results(root: Path) -> Dict[str, List[Result]]:
    """Per kind one result per round, oldest first: a kind judged twice in one round (a reused table, a round that went
    on after a stop) counts once, the last; separate rounds count separately, also on the same table. A record outside
    every round (a run by hand) counts per table, or per time when it has none."""
    root, recs = Path(root), []   # (kind, made, won or None, table)
    train = root / "logs" / "training"
    try:
        rows = list(read_jsonl(train / "champion_tests.jsonl"))
    except OSError:
        rows = []
    for t in rows:
        kind = _kind(str(t.get("challenger") or ""), str(t.get("label") or ""))
        if kind:   # the one model of the learning round itself is the champion's own test: never benched
            won = t.get("won") or {}
            champ = next((v for c, v in won.items() if str(c).startswith("lightgbm_all")), None)
            recs.append((kind, str(t.get("made") or ""), None if champ is None else bool(champ), t.get("table")))
    for f in train.glob("lgbr_*_[0-9]*-[0-9]*.txt"):   # "  beats: True" and its "  p: ..." when it was judged
        m = re.search(r"_(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)\.txt$", f.name)
        text = f.read_text(encoding="utf-8", errors="replace") if m else ""
        beats = re.search(r"^\s*beats:\s*(True|False)\s*$", text, re.M)
        if m:
            recs.append(("lgbr", f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}",
                         beats[1] == "True" if beats and re.search(r"^\s*p:", text, re.M) else None, None))
    models = root / "models"
    for f in [*(models / "rl").glob("*.json"), *(models / "afgevallen" / "rl").glob("*.json")]:
        got = _json(f)
        for v in (got.values() if f.name == "latest.json" else [got]):
            if isinstance(v, dict) and v.get("made") and str(v.get("algo") or "ppo") in AGENTS:
                known = v.get("check") != "failed" and v.get("agent_pct") is not None and int(v.get("trades") or 0) > 0
                recs.append((str(v.get("algo") or "ppo"), str(v["made"]), bool(v.get("better")) if known else None, None))
    rounds, per = _rounds(root), {}
    for kind, made, won, table in recs:
        at = _t(made)
        rid = next((k for k, (a, b) in enumerate(rounds) if a <= at <= b), None)
        key = (kind, ("round", rid) if rid is not None else ("by hand", table or made))
        if key not in per or made >= per[key][0]:
            per[key] = (made, won)
    out: Dict[str, List[Result]] = {k: [] for k in KINDS}
    for (kind, _where), r in per.items():
        out[kind].append(r)
    return {k: sorted(v, key=lambda r: r[0]) for k, v in out.items()}


def lost_in_a_row(got: List[Result]) -> int:
    """Known losses at the end, counting back to the last win; unknown results are skipped, never a loss."""
    n = 0
    for _when, won in reversed(got):
        if won is None:
            continue
        if won:
            break
        n += 1
    return n


def _said(kind: str, benched: bool, when: str, last: str) -> str:
    test = TEST.get(kind, "the champion test")
    if benched:
        if kind in AGENTS:
            return (f"{when} {KINDS[kind]} lost {test} {LOSSES} rounds in a row (last {last}). "
                    "It stays on the agents' monthly cadence with new data.")
        return (f"{when} {KINDS[kind]} benched: it lost {test} {LOSSES} rounds in a row (last {last}). It runs every "
                f"{EVERY}th round now; one win brings it back to its normal cadence. Nothing is deleted.")
    return f"{when} {KINDS[kind]} back to its normal cadence: it won {test} ({last})."


def refresh(root: Path, now: Optional[float] = None) -> Dict[str, Any]:
    """Reads the records again, benches or returns each kind, and says each change in one line. Returns the state."""
    now = time.time() if now is None else now
    st = _json(state_file(root)) or {}
    kinds, lines = st.setdefault("kinds", {}), st.setdefault("lines", [])
    when = time.strftime("%d-%m %H:%M", time.localtime(now))
    try:
        got_all = results(root)
    except (OSError, ValueError, sqlite3.Error):
        return st   # The round state is unreadable: decide and save nothing until it reads again.
    for kind, got in got_all.items():
        k = kinds.setdefault(kind, {"benched": False, "sat_out": 0})
        if not got and not k.get("benched"):
            kinds.pop(kind)   # never tested: nothing to keep
            continue
        lost = lost_in_a_row(got)
        k["lost_in_a_row"] = lost
        known = [(w, won) for w, won in got if won is not None]
        k["last_test"] = known[-1][0] if known else None
        if k.get("benched") and not (known and known[-1][1] and _t(known[-1][0]) > float(k.get("since_s") or 0)):
            continue   # benched until a win newer than the bench: gone, older or unknown records never bring it back
        if (lost >= LOSSES) != bool(k.get("benched")):
            k.update(benched=lost >= LOSSES, sat_out=0, since_s=now)
            lines.append(_said(kind, k["benched"], when, k["last_test"] or "?"))
    st.update(lines=lines[-KEEP:], updated_s=now)
    save(root, st)
    return st


def plan(root: Path, now: Optional[float] = None, round_id: str = "") -> Dict[str, List[str]]:
    """Once a round: "skip", the benched kinds that sit this round out, and "runs", the benched kinds whose round this
    is (they run even when their step's every-other-round cadence would skip it). A benched kind sits out EVERY - 1
    rounds, then runs on the next; every round counts, so an every-other-round step benched runs every 4th, not 8th.
    round_id: the same round asking again (it went on after a stop) gets the same answer, counted once."""
    st = _json(state_file(root)) or {}
    if round_id and st.get("planned_for") == round_id and isinstance(st.get("plan"), dict):
        return st["plan"]
    st = refresh(root, now)
    skip, runs = [], []
    for kind, k in st["kinds"].items():
        if kind in AGENTS or not k.get("benched"):
            continue
        if int(k.get("sat_out") or 0) >= EVERY - 1:
            k["sat_out"] = 0
            runs.append(kind)
        else:
            k["sat_out"] = int(k.get("sat_out") or 0) + 1
            skip.append(kind)
    st.update(planned_for=round_id, plan={"skip": sorted(skip), "runs": sorted(runs)})
    save(root, st)
    return st["plan"]


def save(root: Path, st: Dict[str, Any]) -> None:
    p = state_file(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(p, json.dumps(st, indent=1))


def page(root: Path) -> Dict[str, Any]:
    """For the Training page and the ledger: who is benched, when it runs next, and the lines said."""
    st = _json(state_file(root)) or {}
    rows = []
    for kind, k in (st.get("kinds") or {}).items():
        if kind in KINDS and k.get("benched"):
            left = EVERY - 1 - int(k.get("sat_out") or 0)
            nxt = "a monthly round or after an agent win, with new data" if kind in AGENTS else (
                "the next round" if left <= 0 else f"in {left + 1} rounds")
            rows.append({"kind": kind, "said": KINDS[kind], "lost_in_a_row": k.get("lost_in_a_row"), "last": k.get("last_test"),
                         "since": time.strftime("%d-%m %H:%M", time.localtime(k["since_s"])) if k.get("since_s") else None,
                         "next": nxt})
    return {"benched": rows, "lines": list(st.get("lines") or [])}
