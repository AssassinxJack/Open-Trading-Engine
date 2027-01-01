"""the training page. Every training round and test on one page, with the models side by side, made only from the
JSON the other steps write. It reads files and never starts, trains or changes anything. The dashboard's /training
page and /api/training show it (dashboard_server.py builds it fresh on every look; the files are small).

Read (any may be missing: its section is then empty, never an error):
  logs/training/rounds.jsonl          every job of the automatic training, with its steps (auto_train.py, )
  logs/training/compass/*/            completed Compass rounds and their experimental Demo publication receipts
  logs/training/champion_tests.jsonl  every champion test, each player's numbers (tools/champion_test.py, )
  logs/training/walk_forward.json     month by month (tools/walk_forward.py)
  logs/training/final_exam.json       the final exam (tools/final_exam.py)
  logs/training/ledger.json           each row's state in the learning ledger (tools/ledger.py)
  models/lightgbm_all_*.json          the one model in place and its older copies: which was champion when
  models/rl/*.json, models/afgevallen/rl/*.json, models/rl/latest.json   the agents' test months (tools/train_agent.py)
  models/tuned/params_<rule>.json     Optuna's tries (tools/tune.py)
  logs/training/adaptation.json       the adaptation test (tools/adaptation.py, ), shown as it is
  logs/training/experience.json       the shared experience: real costs and the real-trade check (tools/experience.py, )
  logs/training/random_entry.json     accel against random entries (tools/random_entry.py, )
  logs/training/bootstrap.json        the chance test's rows with risk scores (tools/bootstrap.py)
  logs/training/input_months.json     a monthly score per model input (tools/input_months.py, )
  logs/training/situation_map.json    every column against four results, per strategy, situation and coins
  logs/training/fragility.json        the fragility check (tools/fragility.py, )
  logs/training/loss_review.json      why the losers lost, the engine's ideas and their tests (tools/loss_review.py, )
  logs/training/evolve.json           the strategy search: 40 candidates a round and the proven ones (tools/evolve.py, )
  logs/training/switch.json           the situation switch: per situation and coin group trade or stay out
  logs/training/outcomes.json         the outcome table cache: reused coin-months, rows, peak memory, seconds (, shown by )
  logs/training/replay_store.json     the replay store's parity word, on that same line when the file has it
  logs/training/worker_farm/*.json    the distributed stages, queue and worker receipts
  logs/training/work_attempts.sqlite3 worker attempts, with pending legacy JSONL history
  logs/training/learning_hours/*.json the latest scheduler poll and retained job receipts per UTC hour
  state/jobs.json                     scheduler job records
  state/b189_activation.json          verified activation time and source for the  audit
  state/auto_train.json               the round that runs now (its trail and the measured step times)
Rounds from before rounds.jsonl existed are listed by their report files only. Not investment advice.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import re
import stat
import sys
import time
from collections import Counter
from functools import lru_cache
from itertools import islice
from pathlib import Path
from sqlite3 import Error as SQLiteError
from threading import Lock
from typing import Any, Callable, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402

from log_io import jsonl_records, read_jsonl
from dashboard import training_findings
from engine.learning import compass_windows
from engine.learning.training_store import database_path, read_summary
from engine.learning.scheduler_store import jobs_migrated, poll_jobs, read_job
from tools.desk_db import read_round_results
from workers.attempt_store import LEGACY, iter_attempts

WF_NAMES = {"breakout": "breakout", "lightgbm": "one model", "frozen": "one model, frozen", "xgb": "XGBoost",
            "cat": "CatBoost", "ert": "ExtraTrees", "lin": "linear baseline", "arf": "forest", "lgbw": "one model, recent weighted", "lgbr": "one model + real trades"}   # ert, lin
CROWD_RULE = "rule:breakout:sterk tegen de massa in (minstens 3 van de 4 andersom)"   # champion_test's "massa"
BEST: Dict[str, Callable] = {"trades": max, "per_trade_bps": max, "half1": max, "half2": max, "wf_above": max, "p": min}
TRIES = 12      # Optuna's latest tries shown
MIN_PART = 50   # as champion_test.MIN_PART: fewer trades, and a player gets no p, no range and no "best" mark
FILES = re.compile(r"^(?:[\w.\-]+\.(txt|log|json)|proposals\.md)$")   # plain names in logs/training
REPORT_STEPS = {"boosters", "forest", "walk-forward", "adaptation", "random entries", "input months",
                "situation map", "loss review", "strategy search", "situation switch", "fragility", "cow replay", "cow milker",
                "executable view"}
ROUND_STEPS = REPORT_STEPS | {"learning round", "tune", "final exam", "agents", "checks"}
# a step the round leaves out when every kind in it is benched; it never reaches the done list
BENCH_STEPS = {"boosters": ("xgb", "cat", "ert", "lin", "lgbw", "lgbr"), "forest": ("arf",), "tune": ("tune",),
               "agents": ("ppo", "rppo", "sac")}
ROUND_LOG = re.compile(r"auto_train_\d{8}-\d{4}(?:\d{2})?\.log")
COMPASS_ID = re.compile(r"[a-f0-9]{32}")
COMPASS_LOG = re.compile(r"auto_train_([a-f0-9]{32})\.log")
COMPASS_ARCHIVES = "refresh complete monthly archives"
COMPASS_HISTORY = 12
COMPASS_SCAN = 512
COMPASS_REPORT_BYTES = 16 * 1024 * 1024
REPLAY_BEGIN = re.compile(r"^Naspelen met uitstapregel (\w+):", re.M)
AGENT_LABELS = ("the PPO agent,", "Recurrent PPO,", "SAC,")


PATH_DIRS = r"(?:(?<!\w)[A-Za-z]:|\\\\|//)[^\s:*?\"<>|]*[\\/]"   # same as tools/scheduler.py: drive or UNC path up to its file name (no spaces)


def _read_object(path: Path) -> Optional[Dict[str, Any]]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else None
    except (OSError, ValueError):
        return None


def _read(path: Path) -> Dict[str, Any]:
    return _read_object(path) or {}


def claude_view(root: Path) -> dict:
    """The operator choice and Claude's register, with the most recent finished result for each idea."""
    from engine.learning import compass_round, discovery, inventor, strategy_choices
    from engine.learning.engine_model import folds_of

    root = Path(root)
    month = time.strftime("%Y-%m", time.gmtime())
    view = {"on": strategy_choices.claude_on(root), "hmm_on": strategy_choices.training_on(root, strategy_choices.HMM), "month": month, "used": None,
            "defaults": {"on": strategy_choices.training_default(strategy_choices.CLAUDE),
                         "hmm_on": strategy_choices.training_default(strategy_choices.HMM)},
            "budget": discovery.BUDGET, "last": None, "ideas": [], "problem": None}
    try:
        records = discovery.register(root)
        used = sum(len(row["ideas"]) for row in records if row["month"] == month)
        ideas = [one for row in reversed(records) for one in row["ideas"] if "row" in one]
        rows = [{"name": one["name"], "day": time.strftime("%Y-%m-%d", time.gmtime(one["row"]["ai_ms"] / 1000)),
                 **{key: one["row"].get(key) for key in ("why", "long", "short", "params", "nearest")},
                 "result": None, "hindsight": False} for one in ideas]
        asked = next((row for row in reversed(records) if "asked_ms" in row), None)
        answer = next((row["ai"] for row in reversed(records) if row.get("ai") is not None
                       and (row["round"] == asked["round"] if asked else row["ai"].get("why") != "Claude is switched off by the owner")), None)
        if asked or answer is not None:
            ai = answer or {}
            why = ai.get("why")
            if not (why or ai.get("model") or ai.get("answer")):
                round_ideas = _read(compass_round.directory(root, asked["round"]) / discovery.FOUND) if asked else {}
                why = round_ideas.get("off") or (round_ideas.get("ai") or {}).get("why") or "No answer recorded."
            view["last"] = {"asked_ms": asked and asked["asked_ms"], "why": why, "took_s": ai.get("took_s"), "model": ai.get("model")}
        view.update(used=used, ideas=rows)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
        view["problem"] = f"{discovery.HOME.as_posix()} could not be read. {error}"[:280]
        return view

    if not ideas:
        return view
    oldest = min(one["row"]["ai_ms"] for one in ideas)
    finished = []
    for path in (root / compass_round.HOME).glob("*/completed.json"):
        done = _read(path)
        at = done.get("completed_ms")
        if "engine" in done and type(at) is int and at >= oldest:
            finished.append((at, path.parent))
    waiting = list(zip(ideas, rows))
    for at, folder in sorted(finished, reverse=True):
        found = _read(folder / discovery.FOUND)
        if found.get("off"):
            continue
        refused = found.get("refused") or {}
        trials = found.get("trials")
        if isinstance(trials, list) and not ({one["name"] for one, _ in waiting} &
                                             ({row.get("row") for row in trials} | refused.keys())):
            continue
        results = discovery.became(folder)
        border = _read(folder / "round.json").get("border_ms")
        first = folds_of(border)[0][0] if _time_number(border) else None
        for one, row in waiting:
            name, written = one["name"], one["row"]["ai_ms"]
            if written > at:
                continue
            result = results.get(name)
            if result is None and str(refused.get(name, "")).startswith("the same as "):
                result = "double"
            if result in inventor.FELL:
                row.update(result=result, hindsight=first is not None and
                           time.strftime("%Y-%m-%d", time.gmtime(first / 1000)) < row["day"])
        waiting = [(one, row) for one, row in waiting if row["result"] is None]
        if not waiting:
            break
    return view


def _lines(path: Path) -> List[Dict[str, Any]]:
    """The JSON lines of a file, oldest first; a line that does not read is left out."""
    try:
        return list(read_jsonl(path))
    except OSError:
        return []


def _local(s: Optional[float]) -> Optional[str]:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(s)) if s else None


def _file(train: Path, path: Any) -> Optional[str]:
    """A report's name when it lies in logs/training (the page links it), else None."""
    name = Path(str(path or "")).name
    return name if name and FILES.match(name) and (train / name).is_file() else None


def training_summary_state(path: Path) -> Dict[str, Any]:
    try:
        return read_summary(path)
    except (OSError, ValueError, SQLiteError):
        return {}


def checkpoint_version(path: Path):
    """Version the authoritative checkpoint, including uncheckpointed WAL commits."""
    database = database_path(path)
    stamps = []
    for source in (database, database.with_name(database.name + "-wal"), path):
        try:
            st = source.stat()
            stamps.append((st.st_mtime_ns, st.st_size, st.st_ctime_ns, st.st_ino))
        except OSError:
            stamps.append(None)
    return tuple(stamps)


def checkpoint_time(version):
    database, wal, legacy = version
    if database:
        return max(database[0], wal[0] if wal else 0) / 1e9
    return legacy[0] / 1e9 if legacy else None


def _from_db(root: Path, table: str, file_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """the database's rows (data/desk.db) where it holds them all, else the file's."""
    try:
        try:
            from tools import desk_db
        except ImportError:
            import desk_db
        return desk_db.rows_or_file(root, table, file_rows)
    except Exception:  # noqa: BLE001
        return file_rows


def rule_of(table: str) -> str:
    m = re.match(r"trades_(.+?)_\d{8}-\d{4}", table or "")
    return m.group(1) if m else "auto_bodem"


# ---------- 1. rounds ----------
def _time_number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def _forecast_evidence(replay: str, modified: float) -> Optional[Dict[str, Any]]:
    """Use only the latest TimesFM invocation or its explicit outcome in the current log."""
    starts = list(re.finditer(
        r"^(?:Stap 2 van 5: TimesFM voor de nieuwe kwartieren|TimesFM bij trades_[A-Za-z0-9_-]+\.csv\.gz:)",
        replay, re.M,
    ))
    tail = replay[starts[-1].start():] if starts else replay
    checkpoints = list(re.finditer(r"^Stap ([345]) van 5:", tail, re.M))
    phase = tail[:checkpoints[0].start()] if checkpoints else tail
    completed = re.search(r"^  Klaar: (\d+) van (\d+) trades hebben nu een voorspelling van TimesFM\.", phase, re.M)
    skipped = re.search(r"^2\. Naspelen: overgeslagen, de tabel\b", phase, re.M)
    stopped = re.search(r"^  Gestopt\. De voorspellingen tot nu toe zijn bewaard", phase, re.M)
    failed = re.search(r"^GESTOPT: TimesFM toevoegen is niet gelukt\.", phase, re.M)
    outcomes = [(match.start(), state) for match, state in
                ((completed, "completed"), (skipped, "skipped"), (stopped, "interrupted"), (failed, "failed")) if match]
    if not starts and not (completed or skipped or failed or stopped):
        return None
    state = max(outcomes)[1] if outcomes else "superseded" if checkpoints else "running"
    detail: Dict[str, Any] = {"what": "forecasts", "state": state, "log_updated_s": modified}
    if checkpoints:
        steps = {"3": "3 of 5: training", "4": "4 of 5: champion test", "5": "5 of 5: verdict"}
        detail["next_step"] = steps[checkpoints[-1][1]]
        if re.search(r"^GESTOPT:", tail[checkpoints[-1].end():], re.M):
            detail["next_step"] = "Learning round failed"
    table = re.search(r"^TimesFM bij (trades_[A-Za-z0-9_-]+\.csv\.gz): ([A-Za-z0-9_, -]+)\. Dit duurt", phase, re.M)
    if table:
        detail.update(table=table[1], strategies=[s.strip() for s in table[2].split(",") if s.strip()])
    planned = re.search(r"^  (\d+) kwartieren nodig, (\d+) nog te voorspellen\.", phase, re.M)
    if planned:
        detail.update(required=int(planned[1]), outstanding_at_start=int(planned[2]))
    updates = {}
    for sym, made, total in re.findall(r"^  ([A-Z0-9]+): (\d+) van (\d+) voorspeld;", phase, re.M):
        if int(made) <= int(total):
            updates[sym] = {"coin": sym, "done": int(made), "total": int(total)}
            detail.update(last_reported_coin=sym, done=int(made), total=int(total))
    if updates:
        detail["coin_progress"] = list(updates.values())
    refusals = re.findall(r"^  B382: ([A-Za-z0-9_.-]{1,63})'s TimesFM answers differ from POOL_LEAD's "
                          r"\(([A-Z0-9]+)\); POOL_LEAD makes the rest of its batches\.$", phase, re.M)
    if refusals:
        detail["worker_refusals"] = [{"worker": worker, "coin": coin} for worker, coin in dict.fromkeys(refusals)]
    usage = re.search(r"^  B382: (\d+) TimesFM batches came from ([A-Za-z0-9_., -]+), (\d+) were made on POOL_LEAD "
                      r"\((\d+) checked bit for bit(?:, answers of [A-Za-z0-9_., -]+ dropped)?\)\.$", phase, re.M)
    if usage:
        detail["worker_usage"] = {"used": int(usage[1]), "workers": usage[2],
                                  "computed_on_pool_lead": int(usage[3]), "checked": int(usage[4])}
    if state == "completed" and completed:
        detail.update(trades_with_forecasts=int(completed[1]), trades_total=int(completed[2]))
    return detail


def _replay_checkpoint(out: Path, started: float, replay: str, detail: Dict[str, Any],
                       until: Optional[float] = None) -> None:
    if "total" in detail and detail["done"] == detail["total"]:
        detail.update(replay_stage="parts_complete", active_coins=[])
    samples = re.findall(r"^  Parity ([A-Z0-9]+) from (\d{4}-\d{2}): (the same|DIFFERENT).*$", replay, re.M)
    announced = re.search(r"^  Parity check against the old replay: (.+)$", replay, re.M)
    planned = re.findall(r"([A-Z0-9]+) from (\d{4}-\d{2})", announced[1]) if announced else []
    if planned or samples:
        results = {(coin, window): "matched" if result == "the same" else "different"
                   for coin, window, result in samples}
        detail["replay_stage"] = "parity"
        detail["parity_plan"] = bool(planned)
        detail["parity"] = [{"coin": coin, "window": window, "result": results.get((coin, window), "pending")}
                            for coin, window in dict.fromkeys([*planned, *results])]

    checkpoint = _read(out / "replay_store.json")
    name, made = checkpoint.get("table"), checkpoint.get("made_s")
    if not isinstance(name, str) or not re.fullmatch(r"trades_[A-Za-z0-9_-]+\.csv\.gz", name):
        return
    if not _time_number(made) or not started <= made <= (until or float("inf")):
        return
    table = out / name
    try:
        # The key is published only after the joined table and the parity decision are saved.
        keyed = table.with_name(name + ".key").stat().st_mtime
        if not made <= keyed <= (until or float("inf")) or table.stat().st_mtime < started:
            return
        detail.update(replay_stage="coverage_pending", table=name, table_bytes=table.stat().st_size)
        coverage = table.with_name(name + ".fill.json")
        if keyed <= coverage.stat().st_mtime <= (until or float("inf")):
            rows = _read(coverage).get("rows")
            if type(rows) is int and rows >= 0:
                detail.update(replay_stage="rule_report_pending", coverage_rows=rows)
    except OSError:
        pass
    if detail.get("replay_stage") in ("coverage_pending", "rule_report_pending"):
        saved = re.search(r"^  Rapport in gewone taal: .*?((?:compass_)?regeltest_[A-Za-z0-9_-]+\.txt)\s*$", replay, re.M)
        if saved:
            detail.update(replay_stage="rule_report_saved", rule_report=saved[1])


def _replay_coins(train: Path, started: float, log: Any, rule: str, parallel: bool,
                  *, until: Optional[float] = None) -> Optional[Dict[str, Any]]:
    #  publishes the actual markets and names each completed part after it is written.
    out = train / "cow_milker" if rule == "cow_milker" else train
    fresh = []
    for path in (out / "replay_parts").glob("*/coins.json"):
        try:
            if not started <= path.stat().st_mtime <= (until or float("inf")):
                continue   # a resumed replay's old manifest is handled by its log below
            markets = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(markets, list) and markets and all(isinstance(s, str) for s in markets):
                coins = set(markets)
                parts = {p.name.removesuffix(".csv.gz") for p in path.parent.glob("*.csv.gz")}
                fresh.append({"done": len(parts & coins), "total": len(coins), "what": "coins"})
        except (OSError, ValueError):
            continue
    parts = fresh[0] if len(fresh) == 1 else None

    name = Path(log).name if isinstance(log, str) else ""
    if not ROUND_LOG.fullmatch(name):
        return parts
    main = train / name
    logs = train.glob(f"{main.stem}_lane-[0-9].log") if parallel else (main,)
    for path in logs:
        try:
            if path.resolve().parent != train.resolve():
                continue
            modified = path.stat().st_mtime
            if not started <= modified <= (until + 2 if until is not None else float("inf")):
                continue
            with path.open("rb") as fh:
                length = fh.seek(0, 2)
                fh.seek(max(0, length - 256 * 1024))
                data = fh.read(256 * 1024).decode("utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        attempts = list(re.finditer(r"^Stap (?:1 van 5: nieuwe koersen|2 van 5: naspelen)", data, re.M))
        if attempts:
            data = data[attempts[-1].start():]
        starts = list(REPLAY_BEGIN.finditer(data))
        if starts and starts[-1][1] != rule:
            continue
        replay = data[starts[-1].end():] if starts else data
        forecast = _forecast_evidence(replay, modified) if rule == "auto_bodem" and not parallel else None
        if not starts and not forecast and not re.search(r"^  Parity ", replay, re.M):
            continue
        resume = re.search(r"Verder waar het stopte: (\d+) van (\d+) munten", replay)
        count = re.search(r"^\s*(\d+) (?:munten|coins)\b", replay, re.M)
        if count is None and starts:
            plans = list(re.finditer(r"^  Replay: (\d+) coins \(B156:", data[:starts[-1].start()], re.M))
            count = plans[-1] if plans else None
        done, total = tuple(map(int, resume.groups())) if resume else (0, int(count[1]) if count else 0)
        # A parity failure starts a fresh pass in the same step, with the same markets.
        prior = replay
        fallback = ("PARITY: the store's trades differ" in replay
                    or "Parity failed; rebuilding the table with the old replay." in replay)
        if fallback:
            done, replay = 0, re.split(
                r"PARITY: the store's trades differ|Parity failed; rebuilding the table with the old replay\.", replay)[-1]
        work_log = REPLAY_END.split(replay, maxsplit=1)[0]
        completed = [match[1] for line in work_log.splitlines()
                     if (match := re.match(r"^  ([A-Z0-9]+) done:", line)) and not OUTCOME_DONE.fullmatch(line)]
        done += len(set(completed))
        detail = parts.copy() if parts and not fallback else {"what": "coins"}
        if (not parts or fallback) and total > 0 and done <= total:
            detail.update(done=done, total=total)
        if completed:
            detail["last_completed_coin"] = completed[-1]
        if fallback:
            detail.update(fallback="Full reference replay after a parity difference", pass_id="fallback")
        elif resume:
            detail.update(reused_coins=int(resume[1]), pass_id="resume")
        if "total" in detail and detail["done"] < detail["total"]:
            started_coins = {}
            markers = r"^  (?:B360: ([A-Z0-9]+) starts\s*$|([A-Z0-9]+)(?: done:| left out\b|: (?:it failed|the worker died)))"
            for admitted, ended in re.findall(markers, work_log, re.M):
                if admitted:
                    started_coins[admitted] = None
                elif ended:
                    started_coins.pop(ended, None)
            if started_coins:
                detail["started_coins"] = list(started_coins)
        _replay_checkpoint(out, started, prior, detail, until)
        if len(detail) > 1:
            detail["log_updated_s"] = modified
        else:
            detail = {}
        if forecast is not None:
            detail["forecast"] = forecast
        if detail:
            return detail
    if parts:
        _replay_checkpoint(out, started, "", parts, until)
    return parts


def _step_start(status):
    trail = status.get("trail")
    if not isinstance(trail, list):
        return None
    return next((row[1] for row in reversed(trail) if isinstance(row, list) and len(row) == 2
                 and row[0] == status.get("step") and _time_number(row[1])), None)


def _benched_steps(root: Path, status: Dict[str, Any]) -> set[str]:
    """the steps this round leaves out because every kind in them sits it out (state/bench.json), read only
    when the bench plan was made for this round (the same id auto_train.py gives it); otherwise none."""
    bench = _read(root / "state" / "bench.json")
    resume = status.get("resume") if isinstance(status.get("resume"), dict) else {}
    plan = bench.get("plan") if isinstance(bench, dict) and bench.get("planned_for") == str(
        resume.get("id") or status.get("started_s")) else None
    skip = set(plan.get("skip") or ()) if isinstance(plan, dict) else set()
    return {s for s, kinds in BENCH_STEPS.items() if all(k in skip for k in kinds)}


def _step_share(st: Dict[str, Any], active: str, shown: Any, now: float) -> float:
    """how far the running step is, 0 to 0.9: the learning round's finished sub-steps ("2 of 5:..." = 1/5), or
    the time spent in the step against its last measured duration, whichever is more; capped below the step's end.
    The download and replay counters are left out: they restart on a retry, so the bar would jump back."""
    sub = re.match(r"(\d+) of (\d+):", shown) if isinstance(shown, str) else None
    share = (int(sub[1]) - 1) / int(sub[2]) if sub and 0 < int(sub[1]) <= int(sub[2]) else 0.0
    pair = (st.get("timings") or {}).get(active) if isinstance(st.get("timings"), dict) else None
    begin = _step_start(st)
    if begin is not None and isinstance(pair, list) and len(pair) == 2 and all(_time_number(t) for t in pair) \
            and pair[1] > pair[0]:
        share = max(share, (now - begin) / (pair[1] - pair[0]))
    return max(0.0, min(0.9, share))


def _compass_progress(status, now):
    step = status["step"]
    if step != COMPASS_ARCHIVES:
        return {"eta_reason": "Training has no measured work rate for this stage."}
    sample = _compass_object(status.get("compass_progress"))
    done, total = sample.get("done"), sample.get("total")
    began, updated = sample.get("started_s"), sample.get("updated_s")
    stage_s = _step_start(status)
    if (type(done) is not int or type(total) is not int or not 0 <= done <= total or total <= 0
            or not (_time_number(began) and _time_number(updated))
            or not status["started_s"] <= began <= updated <= now + 2
            or (stage_s is not None and updated < stage_s)):
        return {"eta_reason": "Waiting for archive file counts from this attempt."}
    progress = {"inner": {"done": done, "total": total, "what": "archive files processed", "updated_s": updated}}
    if done == total:
        return {**progress, "eta_reason": "All archive files were processed. Waiting for the stage result."}
    if now - updated >= 180:
        return {**progress, "eta_reason": "The archive file count has not updated recently."}
    if done == 0 or updated <= began:
        return {**progress, "eta_reason": "Waiting for a measured archive processing rate."}
    return {**progress, "eta_min": int((updated - began) * ((total - done) / done) // 60)}


def round_progress(root: Path, status: Optional[Dict[str, Any]] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """Progress through the existing round checkpoints, from state and replay files only."""
    root = Path(root)
    st = training_summary_state(root / "state" / "auto_train.json") if status is None else status
    progress = dict(pct=None, step_no=None, step_total=None, step=None, inner=None, eta_min=None, elapsed_min=None,
                    round_pin=None)
    step, started, reason = st.get("step"), st.get("started_s"), st.get("reason")
    compass_id = _compass_status_id(st)
    if ((st.get("state") != "running" and not (compass_id and st.get("state") == "publishing"))
            or not isinstance(step, str) or not _time_number(started)):
        return progress
    pin = st.get("round_pin")
    if isinstance(pin, str) and re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", pin):
        progress["round_pin"] = pin
    clock = time.time() if now is None else now
    progress["elapsed_min"] = max(0, int((clock - started) // 60))
    progress["step"] = step
    if compass_id:
        return {**progress, "compass_id": compass_id, **_compass_progress(st, clock)}

    resume = st.get("resume")
    done = resume.get("done") if isinstance(resume, dict) else None
    active = step
    if step == "learning round" and isinstance(done, dict) and step not in done:
        child_path = root / "state" / "auto_train_round.json"
        try:
            child = _read(child_path) if child_path.stat().st_mtime >= started else {}
        except OSError:
            child = {}
        outcome = child.get("outcome")
        if outcome == "failed":
            progress["step"] = "Learning round failed"
        elif outcome in ("kept", "winner", "nothing", "paused"):
            progress["step"] = "Learning round paused" if outcome == "paused" else "between steps"
        elif isinstance(child.get("step"), str):
            progress["step"] = child["step"]
    shown = progress["step"]
    if step.startswith("every strategy replayed with the Cow Milker exit"):
        active = "cow replay"
    elif step.startswith("Optuna tuning"):
        active = "tune"
    elif step.startswith("final exam"):
        active = "final exam"
    elif step.startswith("CryptoQuant's exchange flows"):
        active = "cryptoquant"

    parallel = step.startswith("challengers and reports (")
    cow_lane = parallel and isinstance(done, dict) and "strategy search" in done and "cow replay" not in done
    if active == "cow replay" or cow_lane:
        rule, label = "cow_milker", "Cow Milker replay"
    elif progress["step"].startswith("2 of 5: replaying") or (step == "learning round" and "timesfm" in progress["step"].casefold()):
        rule, label = "auto_bodem", "replay"
    else:
        rule, label = None, None
    if rule and (not isinstance(done, dict) or active not in done):
        detail = _replay_coins(root / "logs" / "training", started, st.get("log"), rule, parallel)
        forecast = detail.pop("forecast", None) if detail else None
        progress["inner"] = detail or None
        if forecast is not None:
            state = forecast["state"]
            labels = {"running": "TimesFM forecasts", "completed": "TimesFM completed", "skipped": "TimesFM skipped",
                      "interrupted": "TimesFM interrupted", "failed": "TimesFM failed", "superseded": "Later checkpoint logged"}
            if state == "running" and shown.startswith("2 of 5: replaying"):
                forecast["checkpoint_mismatch"] = True
            progress.update(step=forecast.get("next_step", labels[state]), forecast=forecast,
                            inner=forecast if state == "running" and "next_step" not in forecast else None)
            if detail:
                progress["replay"] = detail
        elif not parallel or detail is not None:
            if "timesfm" not in progress["step"].casefold():
                progress["step"] = label

    if reason not in ("code", "candles", "week", "agent") or (step != "starting" and not isinstance(done, dict)):
        return progress
    plan = ({"agents", "checks"} if reason == "agent" else ROUND_STEPS) - _benched_steps(root, st)
    resolved = set() if step == "starting" else set(done)
    if reason != "agent" and (active == "cryptoquant" or "cryptoquant" in resolved):
        plan.add("cryptoquant")   # account for the step only when reading a legacy round.
    if {"agent", "rppo", "sac"} <= resolved:   # rounds from before  grouped them
        resolved.add("agents")
    if active in ("tune", "final exam") or {"tune", "final exam"} & resolved:
        resolved.update(REPORT_STEPS)
    if active == "final exam" or "final exam" in resolved:
        resolved.add("tune")
    if step.startswith(AGENT_LABELS):   # individual labels only appear after the reports in a sequential round
        resolved.update(ROUND_STEPS - {"agents", "checks"})
    if step.startswith("checks (they only warn)"):
        resolved.update(plan - {"checks"})

    completed = len(plan & resolved)
    share = 0.0
    # a side-by-side step can say how many of its jobs are done. Count that share in the one percentage.
    # A missing field leaves the percentage as finished steps only (the step name still shows).
    job = st.get("progress") if parallel and active not in resolved else None
    if isinstance(job, dict):
        planned_jobs, done_jobs = job.get("planned"), job.get("done")
        if isinstance(planned_jobs, int) and planned_jobs > 0 and isinstance(done_jobs, int) and done_jobs >= 0:
            done_jobs = min(done_jobs, planned_jobs)
            if progress["inner"] is None:
                progress["inner"] = {"done": done_jobs, "total": planned_jobs, "what": str(job.get("what") or "jobs")}
            if done_jobs < planned_jobs:
                share = done_jobs / planned_jobs
    elif not parallel and active in plan and active not in resolved:
        share = _step_share(st, active, shown, clock)
    if share:
        progress["pct"] = min(99, int(100 * (completed + share) / len(plan)))
    else:
        progress["pct"] = 100 * completed // len(plan)
    progress.update(step_no=min(completed + 1, len(plan)), step_total=len(plan))
    if active in resolved:
        progress["step"] = "between steps"
    return progress


# Legacy rounds do not publish one complete plan. These match the evidence that each writer actually emits.
ROUND_MARKERS = {
    "download": r"^(?:Stap 1 van 5: nieuwe koersen|1 of 5: new prices|1\. Nieuwe koersen:)",
    "manifest": r"^   Manifest:",
    "download new": r"^  \w+: new in the replay, its history",
    "download daily": r"^1\. B312:",
    "download archive": r"^(?:B156: .*Binance.s archive|1\. B156:|B311:)",
    "download interest": r"^1\. B339:",
    "replay": r"^(?:Stap 2 van 5: naspelen|2 of 5: replaying|Naspelen met uitstapregel auto_bodem:)",
    "parity": r"^  Parity (?:check against|[A-Z0-9]+ from)|^  PARITY:",
    "replay table": r"^2\. Naspelen:",
    "forecast": r"^(?:Stap 2 van 5: TimesFM|TimesFM bij )",
    "parquet": r"^  (?:Parquet copy:|No Parquet copy)",
    "fit": r"^(?:Stap 3 van 5:|3 of 5: training|3\. (?:One model|Trainen):)",
    "test": r"^(?:Stap 4 van 5:|4 of 5: champion test|4\. De toets)",
    "verdict": r"^(?:5 of 5: verdict|UITSLAG:)",
    "parallel": r"^challengers and reports",
    "boosters": r"^XGBoost and CatBoost", "blend": r"^LightGBM, XGBoost and their blend",
    "forest": r"^Adaptive Random Forest", "walk-forward": r"^walk-forward test",
    "adaptation": r"^adaptation test", "random entries": r"^accel against random entries",
    "input months": r"^a monthly score", "attribution": r"^profit attribution",
    "situation map": r"^the situation map", "loss review": r"^the loss review",
    "strategy search": r"^the strategy search", "situation switch": r"^the situation switch",
    "fragility": r"^the fragility check", "executable view": r"^Live's executable view",
    "cow replay": r"^the outcome table: every signal with every exit variant",
    "cow milker": r"^(?:Cow Milker against|Cow Milker \(B126\) on )",
    "cow settings": r"^the Cow settings", "adaptive exit": r"^the adaptive exit",
    "in-position": r"^the in-position exit", "opposite exit": r"^close on an opposite signal",
    "demo exits": r"^Demo's own exits", "b241 exits": r"^B241 exits",
    "agents": r"^the PPO agent,(?! Recurrent PPO and SAC:)", "agent": r"^the PPO agent,(?! Recurrent PPO and SAC:)",
    "rppo": r"^Recurrent PPO,", "sac": r"^SAC,",
    "strategy selector": r"^strategy selector", "selector drift": r"^ADWIN on the selector",
    "tune": r"^Optuna tuning", "factorial": r"^entry and exit together",
    "final exam": r"^final exam,", "checks": r"^checks \(they only warn\)",
}
ROUND_MARKERS = {stage: re.compile(pattern, re.M | re.I) for stage, pattern in ROUND_MARKERS.items()}
# Training's named steps, in the round's checkpoint order. Parallel work can finish in a different order.
ROUND_OUTLINE = (
    "learning round", "bench", "agents", "walk-forward", "adaptation", "boosters", "blend", "input months",
    "attribution", "situation map", "loss review", "random entries", "strategy search", "situation switch",
    "fragility", "executable view", "cow replay", "cow milker", "cow settings", "adaptive exit", "in-position",
    "opposite exit", "demo exits", "b241 exits", "strategy selector", "tune", "selector drift", "factorial", "round close",
)
OUTLINE_CHILDREN = {
    "learning round": ("download", "replay", "forecast", "fit", "test", "verdict"),
    "walk-forward": ("forest",),
    "round close": ("final exam", "checks"),
}
INNER_TIMINGS = {"download": "download", "replay": "replay", "timesfm": "forecast", "train": "fit", "test": "test"}
CLOSING_ERRORS = {
    "bootstrap": "The chance test could not run", "demo feedback": "The Demo comparison report could not be written",
    "evidence": "The evidence ledger could not be written", "checks": "The checks could not run",
    "experience": "The shared experience could not be built", "model register": "The model register could not be written",
    "bench refresh": "The bench rule could not be updated", "ledger": "The learning ledger could not be written",
    "prune": "The old trade tables could not be tidied", "cycle": "The round summary (B242d) could not be written",
}


def _round_log(path: Path, train: Path, started: float, limit: float, generation=None) -> tuple[str, Optional[float]]:
    """Read only the prefix and recent activity of an attempt's named log."""
    try:
        if path.resolve().parent != train.resolve():
            return "", None
        with path.open("rb") as file:
            info = os.fstat(file.fileno())
            touched = info.st_mtime
            if generation is not None and _file_generation(info) != generation:
                return "", None
            if not started - 1 <= touched <= limit + 2:
                return "", None
            window = 128 * 1024
            if file.seek(0, 2) <= 2 * window:
                file.seek(0)
                data = file.read(2 * window)
            else:
                file.seek(0)
                prefix = file.read(window).rsplit(b"\n", 1)[0]
                file.seek(-window, 2)
                suffix = file.read(window).split(b"\n", 1)[-1]
                data = prefix + b"\n\n" + suffix
        final = path.stat()
        if _file_generation(final) != _file_generation(info) or final.st_mtime_ns != info.st_mtime_ns:
            return "", None
        return data.decode("utf-8", errors="replace").replace("\r", "\n"), touched
    except (OSError, ValueError):
        return "", None




AGENT_SKIP = re.compile(r"^the PPO agent, Recurrent PPO and SAC: (.+)$", re.M)
TUNE_CADENCE_SKIP = re.compile(r"^Optuna tuning of the one model: not this round \(every other round, B140e\)", re.M)
STRATEGY_RECEIPT = re.compile(r"^Strategy search \(B131\) on trades_[\w.-]+\.csv\.gz:.*$", re.M)
OUTCOME_EVENT = re.compile(
    r" {2}(?:B360: (?P<start>[A-Z0-9]{2,40}) (?P<admission>starts|waits for commit memory)|"
    r"(?P<coin>[A-Z0-9]{2,40}) (?P<result>done: replayed (?P<replayed>\d{1,12}), reused (?P<reused>\d{1,12})"
    r"|left out(?=[:, ])))"
    r"| {2}(?P<failure>[A-Z0-9]{2,40}): (?:(?:it failed: (?P<error>[A-Za-z_][\w]{0,59}))|the worker died)")
OUTCOME_BOUNDARY = re.compile(
    r"^Outcome table \(B164a\):.*$|^Cow table \(B164a\):.*$|^The outcome table did not finish;.*$", re.M)
OUTCOME_SUCCESSORS = ("cow milker", "cow settings", "adaptive exit", "in-position", "opposite exit", "demo exits", "b241 exits")
OUTCOME_PROGRESS_DIR = r"exit-progress-[a-z0-9_]{6,32}"
OUTCOME_PLAN = re.compile(rf"^  Exit outcomes queued: (\d{{1,6}}) coins\.(?: Progress: ({OUTCOME_PROGRESS_DIR})\.)?$", re.M)
OUTCOME_START = re.compile(r"  (?:B299: \d+ coins side by side at the start, not \d+:.*|"
                           r"B360: [A-Z0-9]{2,40} (?:starts|waits for commit memory.*))")
OUTCOME_DONE = re.compile(r"  ([A-Z0-9]{2,40}) done: replayed (\d{1,12}), reused (\d{1,12})"
                          r"(?:, peak_(?:ws|private)_mb \d+(?:\.\d+)?)*")
OUTCOME_MEMORY = re.compile(r" \((\d+(?:\.\d+)? GB commit memory free, \d+ running, "
                            r"\d+(?:\.\d+)? GB kept free, \d+(?:\.\d+)? GB a worker)\)")
BOOSTER_SKIP = re.compile(r"^(?:CatBoost(?: \([\w.-]+\.cbm\))?|XGBoost(?: \([\w.-]+\.ubj\))?"
                          r"|xgb_[\w.-]+\.ubj) sits out: [^\r\n]{1,300}", re.M)


def _exit_lane_report(lane: str, stamp: Optional[float], *, allow_legacy=True) -> Optional[Dict[str, Any]]:
    """An explicit outcome stage, or the older lane that continued from the matching  receipt."""
    if marker := ROUND_MARKERS["cow replay"].search(lane):
        return _exit_log_report(lane[marker.start():], stamp)
    if not allow_legacy:
        return None
    receipt = STRATEGY_RECEIPT.search(lane)
    if not receipt or STRATEGY_RECEIPT.search(lane, receipt.end()):
        return None
    return _exit_log_report(lane[receipt.end():], stamp)


def _exit_log_report(tail: str, stamp: Optional[float], *, explicit=False) -> Optional[Dict[str, Any]]:
    first = next((line for line in tail.splitlines() if line.strip()), "")
    opening_plan = OUTCOME_PLAN.fullmatch(first)
    matched_start = (explicit or ROUND_MARKERS["cow replay"].match(first) or opening_plan
                     or OUTCOME_START.fullmatch(first) or OUTCOME_DONE.fullmatch(first))
    following = [(match.start(), name) for name in OUTCOME_SUCCESSORS
                 if (match := ROUND_MARKERS[name].search(tail))]
    next_at, next_stage = min(following, default=(len(tail), None))
    segment = tail[:next_at]
    boundaries = list(OUTCOME_BOUNDARY.finditer(segment))
    first_end = boundaries[0].start() if boundaries else len(segment)
    # A distinctive terminal report survives startup chatter. Shared coin lines need the corroborated start.
    scoped = matched_start and not REPLAY_BEGIN.search(segment[:first_end])
    plans = list(OUTCOME_PLAN.finditer(segment, 0, first_end)) if scoped else []
    if len(plans) > 1:
        scoped = False
    plan = plans[0] if scoped and plans else None
    events = list(OUTCOME_EVENT.finditer(segment, 0, first_end)) if scoped else []
    if not events and not boundaries and not (plan and scoped):
        return None
    result: Dict[str, Any] = {"next_stage": next_stage, "observed_s": stamp}
    if plan and scoped:
        total = int(plan[1])
        completed = {event["coin"] for event in events if event["replayed"] is not None
                     and (int(event["replayed"]) or int(event["reused"]))}
        progress = _work_progress({"done": len(completed), "total": total}, "coins")
        if progress:
            result["progress"] = progress
            if plan[2]:
                result["outcome_progress_dir"] = plan[2]
        elif total == 0 and not events:
            result["detail"] = {"queued_coins": 0}
    if events:
        coins = {}
        for event in events:
            coin = event["start"] or event["coin"] or event["failure"]
            previous = coins.setdefault(coin, {"coin": coin, "failed_attempts": 0, "exception": None})
            if event["failure"]:
                previous["failed_attempts"] += 1
                if event["error"]:
                    previous["exception"] = event["error"]
                    suffix = segment[event.end():event.end() + 320].split("\n", 1)[0]
                    next_event = OUTCOME_EVENT.search(suffix)
                    message = (suffix[:next_event.start()] if next_event else suffix).removeprefix(": ").strip()
                    errors = previous.setdefault("failure_reports", [])
                    if len(errors) < 10:
                        errors.append(event["error"] + (f": {re.sub(PATH_DIRS, '', message)}" if message else ""))
                else:
                    errors = previous.setdefault("failure_reports", [])
                    if len(errors) < 10:
                        errors.append("The worker died")
            if event["admission"] == "waits for commit memory" and (memory := OUTCOME_MEMORY.match(segment, event.end())):
                waits = previous.setdefault("memory_waits", [])
                if len(waits) < 10:
                    waits.append(memory[1])
            returned = event["replayed"] is not None
            replayed, reused = (int(event["replayed"]), int(event["reused"])) if returned else (0, 0)
            state = (("completed" if replayed or reused else "no outcome units") if returned
                     else "left out" if event["result"] else "attempt failed" if event["failure"]
                     else "started" if event["admission"] == "starts" else "waiting for memory")
            previous["state"] = state
            previous.pop("replayed", None)
            previous.pop("reused", None)
            if returned:
                previous.update(replayed=replayed, reused=reused)
        event = events[-1]
        kind = ("start logged" if event["admission"] == "starts" else
                ("completion logged" if replayed or reused else "no outcome units recorded") if returned
                else "failure logged" if event["failure"] else "left out logged" if event["result"] else "waiting for memory")
        result["detail"] = {"last_logged_coin": event["start"] or event["coin"] or event["failure"],
                            "coin_event": kind,
                            "coin_status": list(coins.values()),
                            # A later write has no bearing on the time of this earlier, untimestamped line.
                            "coin_report_s": stamp if not tail[event.end():].strip() else None}
        if first.startswith("  B299:"):
            result["detail"]["memory_start"] = first.removeprefix("  B299: ")[:300]
    if boundaries:
        boundary = boundaries[-1][0]
        summary = next((found[0] for found in reversed(boundaries) if found[0].startswith("Outcome table (B164a):")), "")
        cow = next((found[0] for found in reversed(boundaries) if found[0].startswith("Cow table (B164a):")), "")
        result["outcome"] = " · ".join(dict.fromkeys(line[:320] for line in (summary, cow, boundary) if line))
        if boundary.startswith(("The outcome table did not finish;", "Cow table (B164a): not written")):
            result["state"] = "failed"
        elif re.fullmatch(r"Cow table \(B164a\): [\d,]+ rows from trades_[\w.-]+\.csv\.gz\.", boundary):
            result["state"] = "finished"
        elif next_stage:
            result["state"] = "resolved"
    return result


def exit_coin_work(root: Path, stage: Dict[str, Any], owner: dict, processes: dict, checked_s: float) -> Dict[str, Any]:
    """Use only the queue named by the matched lane and workers of its verified process."""
    name = stage.get("outcome_progress_dir")
    if not isinstance(name, str) or not re.fullmatch(OUTCOME_PROGRESS_DIR, name):
        return {}
    directory = root / "logs" / "training" / name

    def receipt(file: str, limit: int) -> dict:
        path = directory / file
        try:
            if path.resolve().parent != directory:
                return {}
            with path.open("rb") as source:
                data = source.read(limit + 1)
            value = json.loads(data) if len(data) <= limit else None
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError, RecursionError):
            return {}

    plan = receipt("plan.json", 64 * 1024)
    coins = plan.get("coins")
    if (plan.get("owner") != owner["pid"] or not isinstance(coins, list) or not 0 < len(coins) <= 1024
            or len(coins) != (stage.get("progress") or {}).get("total")
            or any(not isinstance(coin, str) or not re.fullmatch(r"[A-Z0-9]{2,40}", coin) for coin in coins)
            or len(set(coins)) != len(coins)):
        return {}
    logged = {row.get("coin") for event in (stage.get("exit_history") or {}).get("events", [])
              if isinstance(row := event.get("row"), dict) and (row.get("replayed") or row.get("reused"))}
    now = time.time()
    work = []
    for coin in coins:
        data = receipt(f"{coin}.json", 2048)
        begun, pid, state = data.get("started_s"), data.get("pid"), data.get("state")
        row = {"coin": coin, "state": "finished" if coin in logged else "unreported"}
        if (data.get("coin") == coin and type(pid) is int and pid > 0 and _time_number(begun)
                and owner["started"] <= begun <= now + 2):
            worker = processes.get(pid) or {}
            born = worker.get("started")
            is_active = (state == "running" and _time_number(born) and owner["started"] <= born <= begun <= checked_s + 2
                         and (pid == owner["pid"] or worker.get("parent") == owner["pid"]))
            progress = _work_progress(data, "outcome checks")
            if state == "finished" and data.get("done") == data.get("total") and (
                    progress or type(data.get("total")) is int and data["total"] == 0):
                row["state"] = "finished"
            elif row["state"] != "finished":
                row["state"] = "running" if is_active else "last reported"
            if progress and (row["state"] != "finished" or progress["done"] == progress["total"]):
                row["progress"] = progress
        work.append(row)
    return {"done": sum(row["state"] == "finished" for row in work), "total": len(work),
            "unit": "coins", "checked_s": checked_s, "coins": work}


MEASUREMENT_ID = ("run_id", "dispatch_id", "attempt", "log_id", "started_s", "resume_id", "origin")
MEASUREMENT_NAMES = {
    "downloads": "download", "new coin downloads": "download new", "daily inputs": "download daily",
    "archive inputs": "download archive", "open-interest backfill": "download interest",
    "replay parity": "parity", "table join": "replay table", "replay coverage": "replay coverage",
    "timesfm": "forecast", "primary fit": "fit", "champion comparison": "test", "inner verdict": "verdict",
    "challengers and reports": "parallel", "ppo": "agent", "demo_feedback": "demo feedback",
    "model_register": "model register", "prune_tables": "prune",
}
MEASUREMENT_STATES = {
    "running": "running", "active": "running", "starting": "waiting", "waiting": "waiting", "queued": "waiting",
    "completed": "finished", "finished": "finished", "succeeded": "finished", "done": "finished",
    "skipped": "skipped", "not scheduled": "skipped", "not_scheduled": "skipped", "failed": "failed",
    "paused": "paused", "stopped": "stopped", "interrupted": "stopped", "deferred": "deferred",
    "resolved": "resolved", "partial": "partial",
    "reused": "reused", "resumed": "reused", "recorded": "recorded", "unavailable": "unknown",
}
STAGE_ID = re.compile(r"[a-z][a-z0-9 _-]{0,63}", re.I)
LANE_ID = re.compile(r"[1-9]\d{0,2}|agents")


def _stage_id(value):
    return isinstance(value, str) and STAGE_ID.fullmatch(value) and value not in {"learning round", "starting"}


def _measurements(attempt: Dict[str, Any], child: Dict[str, Any], log_name: str,
                  started: float, limit: float) -> tuple[Dict[str, Any], Dict[str, Any]]:
    def valid(item):
        return (isinstance(item, dict) and type(item.get("schema")) is int and item["schema"] == 1
                and all(key in item for key in MEASUREMENT_ID)
                and isinstance(item["run_id"], str) and bool(item["run_id"])
                and type(item.get("ordinal")) is int and item["ordinal"] >= 0
                and _time_number(item.get("source_s")) and started <= item["source_s"] <= limit + 2
                and isinstance(item.get("stages"), dict))

    parent = attempt.get("measurement")
    if not valid(parent) or parent.get("scope") not in {"full", "agent"}:
        return {}, {}
    sequence = parent["attempt"]
    if (parent["started_s"] != started or parent["dispatch_id"] != attempt.get("dispatch_id")
            or parent["log_id"] != (log_name or None) or parent["origin"] != attempt.get("origin")
            or sequence is not None and (type(sequence) is not int or sequence <= 0)):
        return {}, {}
    resume = attempt.get("resume")
    if isinstance(resume, dict) and "id" in resume and parent["resume_id"] != resume["id"]:
        return {}, {}

    def matching(item):
        return (valid(item) and item.get("scope") == "learning" and item.get("bound") is True
                and all(item[key] == parent[key] for key in MEASUREMENT_ID))

    candidates = [m for m in (parent.get("child"), child.get("measurement")) if matching(m)]
    return parent, max(candidates, key=lambda m: m["ordinal"]) if candidates else {}


def _merge_measured_stages(marks: dict, envelope: Dict[str, Any], running: bool,
                           started: float, limit: float) -> Optional[str]:
    active = None
    latest_ordinal = -1
    for key, entry in (envelope.get("stages") or {}).items():
        name = MEASUREMENT_NAMES.get(key, key)
        if not _stage_id(name) or name.startswith("lane ") or not isinstance(entry, dict) or entry.get("stage") != key:
            continue
        state = MEASUREMENT_STATES.get(str(entry.get("state")))
        stamp, ordinal = entry.get("source_s"), entry.get("ordinal")
        if not state or not _time_number(stamp) or not started <= stamp <= limit + 2 or type(ordinal) is not int or ordinal < 0:
            continue
        if not running and state == "waiting" and not _time_number(entry.get("started_s")):
            continue
        previous = marks.get(name) or {}
        # A legacy log's last-write time does not negate an explicit same-attempt completion.
        terminal = state in {"finished", "skipped", "failed", "paused", "stopped", "reused", "resolved", "partial", "deferred"}
        if not terminal and previous.get("state") in {"finished", "skipped", "failed", "stopped"} and stamp <= (previous.get("observed_s") or 0):
            continue
        if not terminal and previous.get("state") == "running" and stamp < (previous.get("observed_s") or 0) and state != "running":
            continue
        if state == "running" and not running:
            state = "recorded"
        row = {**previous, "state": state, "observed_s": stamp, "source_kind": "measurement"}
        parent, lane = entry.get("parent"), entry.get("lane")
        row["ordinal"] = ordinal
        row["writer_scope"] = envelope.get("scope")
        if isinstance(parent, str) and STAGE_ID.fullmatch(parent):
            row["parent"] = MEASUREMENT_NAMES.get(parent, parent)
        if isinstance(lane, str) and LANE_ID.fullmatch(lane):
            row["lane"] = lane
        start, end = entry.get("started_s"), entry.get("finished_s")
        if _time_number(start) and started <= start <= stamp + 2:
            row["started_s"] = start
        if _time_number(end) and started <= end <= stamp + 2:
            row["finished_s"] = end
        if _time_number(start) and _time_number(end) and started <= start <= end <= stamp + 2:
            row["duration_s"] = end - start
        outcome = entry.get("outcome")
        if name == "promotion" and state == "finished" and outcome != "promoted":
            row["state"] = "recorded"
        outcome_labels = {"awaiting_exam": "Awaiting the final exam", "promoted": "Candidate promoted",
                          "no_promotion": "No model was promoted", "chain_resolved": "Chain resolved"}
        if isinstance(outcome, str):
            outcome = outcome_labels.get(outcome, outcome)
        why = entry.get("reason")
        if isinstance(outcome, str) or isinstance(why, str):
            row["outcome"] = " · ".join(dict.fromkeys(x[:300] for x in (outcome, why) if isinstance(x, str) and x))
        counts = entry.get("progress")
        if isinstance(counts, dict):
            unit, kind, pass_id = counts.get("unit"), counts.get("kind"), counts.get("pass_id")
            if (isinstance(unit, str) and unit and len(unit) <= 64 and
                    kind in ("resolved", "successful", "matched") and pass_id == envelope["run_id"] + ":" + key):
                work = _work_progress(counts, unit)
                if work:
                    row["progress"] = {**work, "kind": kind, "pass_id": pass_id}
        if state in {"failed", "partial", "skipped", "stopped"} and previous.get("state") not in (None, state):
            row.pop("summary", None)
        if isinstance(outcome, str) and outcome in outcome_labels.values():
            row["result_summary"] = outcome
        marks[name] = row
        if state == "running" and ordinal > latest_ordinal:
            active, latest_ordinal = name, ordinal
    return active


def _merge_stage_graph(marks, envelope, live):
    graph = envelope.get("graph")
    if not isinstance(graph, dict) or type(graph.get("schema")) is not int or graph["schema"] != 1:
        return []
    scopes, nodes = graph.get("scopes"), graph.get("nodes")
    if not isinstance(scopes, dict) or not isinstance(nodes, dict) or len(scopes) > 24 or len(nodes) > 256:
        return []
    plans = {scope: item for scope, item in scopes.items() if isinstance(scope, str) and STAGE_ID.fullmatch(scope)
             and isinstance(item, dict) and item.get("state") in ("open", "complete")
             and type(item.get("revision")) is int and item["revision"] >= 0}
    admissions = {"pending": "waiting", "admitted": "waiting", "skipped": "skipped", "reused": "reused", "blocked": "blocked"}
    for ordinal, (key, node) in enumerate(nodes.items()):
        name = MEASUREMENT_NAMES.get(key, key)
        if not _stage_id(name) or name.startswith("lane ") or not isinstance(node, dict) or node.get("stage") != key:
            continue
        scope, admission = node.get("scope"), node.get("admission")
        if not isinstance(scope, str) or scope not in plans or not isinstance(admission, str) or admission not in admissions:
            continue
        planned = admission in ("pending", "admitted")
        if planned and name not in marks and not live:
            continue
        row = marks.setdefault(name, {"state": admissions[admission], "source_kind": "admission", "planned": planned})
        reason = node.get("reason")
        row["admission"] = {"state": admission, "scope": scope,
                            "reason": reason[:300] if isinstance(reason, str) else None}
        parent, lane = node.get("parent"), node.get("lane")
        if isinstance(parent, str) and _stage_id(parent) and parent != key:
            row.setdefault("parent", MEASUREMENT_NAMES.get(parent, parent))
        if isinstance(lane, str) and LANE_ID.fullmatch(lane):
            row.setdefault("lane", lane)
            row.setdefault("lane_order", ordinal)
        dependencies = node.get("depends_on")
        if isinstance(dependencies, list) and len(dependencies) <= 24:
            row["depends_on"] = [{"stage": MEASUREMENT_NAMES.get(dep["stage"], dep["stage"]), "condition": dep["condition"]}
                                 for dep in dependencies if isinstance(dep, dict) and _stage_id(dep.get("stage"))
                                 and dep["stage"] != key and dep.get("condition") in ("after", "succeeded")]
    return [{"scope": scope, "writer": envelope.get("scope"), "state": plan["state"], "revision": plan["revision"]}
            for scope, plan in plans.items()]


def _measurement_activity(marks, envelopes, started, limit, gaps, cursors=None, positions=None):
    """Use writer IDs for receipts carried across polls and saved history."""
    receipts, covered = [], set()
    for envelope in envelopes:
        stream = envelope.get("receipts")
        if not isinstance(stream, dict) or type(stream.get("schema")) is not int or stream["schema"] != 1:
            continue
        stream_id, first, after, events = (stream.get(k) for k in ("stream_id", "first_ordinal", "next_ordinal", "events"))
        key = f"{envelope.get('scope', 'Training').capitalize()} receipts"
        if (not isinstance(stream_id, str) or not re.fullmatch(r"[\w:.-]{1,160}", stream_id)
                or type(first) is not int or type(after) is not int or first < 0 or first > after
                or not isinstance(events, list) or len(events) > 512 or len(events) != after - first):
            gaps[key] = "The retained measurement receipt stream is incomplete."
            continue
        cursor = (cursors or {}).get(stream_id, 1)
        if type(cursor) is not int or cursor < 0:
            cursor = 1
        if cursor < first:
            gaps[key] = "Earlier receipts are outside the writer's retained window."
        if positions is not None:
            positions[stream_id] = max(after, cursor)
        for ordinal, event in enumerate(events, first):
            if not isinstance(event, dict) or type(event.get("ordinal")) is not int or event["ordinal"] != ordinal:
                gaps[key] = "Some measurement receipts could not be verified."
                continue
            name, kind, stamp = event.get("stage"), event.get("kind"), event.get("source_s")
            if not _stage_id(name) or kind not in ("admission", "boundary") or not _time_number(stamp) or not started <= stamp <= limit + 2:
                continue
            stage = MEASUREMENT_NAMES.get(name, name)
            state = MEASUREMENT_STATES.get(str(event.get("state")))
            if not state:
                state = {"blocked": "blocked", "pending": "waiting", "admitted": "waiting"}.get(str(event.get("state")), "recorded")
            reason = event.get("reason") or event.get("outcome")
            if kind == "boundary":
                covered.add((stage, state))
            if ordinal < cursor:
                continue
            receipts.append({"id": f"measurement:{envelope['run_id']}:{stream_id}:{ordinal}", "kind": "stage",
                             "stage": stage, "state": state, "source_s": stamp,
                             "text": reason[:300] if isinstance(reason, str) else None})
    return [*receipts, *(event for event in _stage_events(marks) if (event["stage"], event["state"]) not in covered)]


def _research_plan(envelope):
    plan = envelope.get("plan")
    if not isinstance(plan, dict) or plan.get("scope") != "challengers and reports" or plan.get("complete") is not True:
        return None
    chains = plan.get("chains")
    if not isinstance(chains, list) or len(chains) > 40:
        return None
    admitted, names = {}, set()
    for chain in chains:
        if not isinstance(chain, dict):
            return None
        lane, steps = chain.get("lane"), chain.get("stages")
        if (not isinstance(lane, str) or not re.fullmatch(r"[1-9]\d{0,2}", lane) or lane in admitted
                or not isinstance(steps, list) or not steps):
            return None
        ordered = []
        for key in steps:
            if not isinstance(key, str):
                return None
            name = MEASUREMENT_NAMES.get(key, key)
            if not _stage_id(name) or name == "parallel" or name.startswith("lane ") or name in names:
                return None
            names.add(name)
            ordered.append(name)
        admitted[lane] = ordered
    return admitted


def _research_status(marks, envelope, admitted, done, started, active):
    row = marks.get("parallel")
    if row is None:
        return
    member_names = {name for steps in (admitted or {}).values() for name in steps}
    member_names.update(REPORT_STEPS | set(OUTCOME_SUCCESSORS) | {"blend"})
    lane_rows = envelope.get("stages", {})
    finished = [name for name, stage in marks.items() if name in member_names and stage.get("state") == "finished"
                and (done.get(name) is True or type(done.get(name)) is int and done[name] == 0
                     or stage.get("source_kind") == "measurement")]
    working = [{"step": name, "lane": stage.get("lane")} for name, stage in marks.items()
               if name in member_names and (stage.get("state") == "running" or name == active)]
    row["research"] = {"finished_steps": finished, "active_steps": working, "admitted": admitted is not None}
    if not admitted or envelope.get("truncated"):
        return
    terminal = {}
    for lane, steps in admitted.items():
        name = f"lane {lane}"
        record = lane_rows.get(name)
        if record is None:
            continue
        if (not isinstance(record, dict) or record.get("stage") != name or record.get("lane") != lane
                or record.get("parent") != "challengers and reports" or not _time_number(record.get("source_s"))
                or not started <= record["source_s"] <= envelope["source_s"] + 2):
            return
        state = record.get("state")
        if state in {"succeeded", "resolved", "failed", "paused", "interrupted"}:
            if any(item["step"] in steps for item in working):
                return
            terminal[lane] = state
    group = lane_rows.get("challengers and reports", {})
    reported = group.get("progress") if isinstance(group, dict) else None
    if not isinstance(reported, dict) and not terminal:
        return
    if isinstance(reported, dict) and (reported.get("done"), reported.get("total"), reported.get("kind"),
                                      reported.get("unit"), reported.get("pass_id")) != (
            len(terminal), len(admitted), "resolved", "chains", envelope["run_id"] + ":challengers and reports"):
        return
    row["research"].update(progress=_work_progress({"done": len(terminal), "total": len(admitted)}, "chains resolved"),
                           successful=sum(state == "succeeded" for state in terminal.values()),
                           failed=sum(state == "failed" for state in terminal.values()),
                           source_s=envelope["source_s"])


MODEL_NAME = r"[\w.-]+\.txt"
MODEL_TABLE = r"trades_[\w.-]+\.csv\.gz"
MANIFEST_NAME = r"manifest_(\d{8}-\d{4})\.json"
WINDOW = r"(\d{4}-\d{2}-\d{2}) tot (\d{4}-\d{2}-\d{2})"
REPORT_RECEIPTS = {
    "boosters": r"^CHALLENGER [^\n]+(?:\n  kept [^\n]+)?",
    "blend": r"^B270 blend \(report only, nothing promoted\):[^\n]+",
    "walk-forward": r"^Walk-forward on [^\n]+",
    "adaptation": r"^2\. SITUATION CHOICE [^\n]+",
    "random entries": r"^Random-entry test \(B83\)[^\n]*",
    "input months": r"^Monthly input scores \(B84\)[^\n]*",
    "attribution": r"^PROFIT ATTRIBUTION \(B153\)[^\n]*\n(?:\n)?Table [^\n]*",
    "situation map": r"^Situation map \(B104\) on [^\n]+",
    "loss review": r"^Loss review \(B125\) on [^\n]+",
    "strategy search": r"^Strategy search \(B131\) on [^\n]+",
    "situation switch": r"^Situation switch \(B133\)[^\n]*",
    "fragility": r"^Fragility (?:check )?\(B87\)[^\n]*",
    "executable view": r"^Executable view \(B150\):[^\n]+",
    "cow milker": r"^Cow Milker \(B126\) on [^\n]+",
    "cow settings": r"^Cow settings test \(B160\):[^\n]+",
    "adaptive exit": r"^Adaptive exit \(B128\):[^\n]+",
    "in-position": r"^In-position challenger:[^\n]+",
    "opposite exit": r"^B237 opposite-signal close against keep[^\n]+",
    "final exam": r"^Final exam:[^\n]+",
    "evidence": r"^Evidence ledger \(B152\):[^\n]+",
}


def _primary_log(log):
    latest = re.split(r"^(?:Stap 1 van 5:|Going on after a stop;)", log, flags=re.M)[-1]
    return re.split(r"^----- lane ", latest, maxsplit=1, flags=re.M)[0]


def _model_phases(core, train, started, limit, log_name):
    """Use ordered primary-stage receipts. The challenger basename alone is shared across attempts."""
    starts = list(re.finditer(r"^(?:Stap 3 van 5:|3\. One model:)", core, re.M))
    primary = core[starts[-1].start():] if starts else core
    fit_log, _, rest = primary.partition("Stap 4 van 5:")
    if not rest and "\n4. De toets," in fit_log:
        fit_log, _, rest = fit_log.partition("\n4. De toets,")
        rest = "4. De toets," + rest
    test_log, _, vote_log = rest.partition("\nUITSLAG:")
    if not rest:
        vote_log = ""
    if vote_log:
        vote_log = vote_log.split("  De rapporten van de stappen", 1)[0]
    rows = {}

    def set_report(stage, summary=None, state=None, detail=None, source=None):
        rows[stage] = {k: v for k, v in {"summary": summary, "state": state, "detail": detail, "source_file": source or log_name}.items() if v}

    fit_done = re.search(rf"^3\. Trainen: .* op ({MODEL_TABLE})\.", fit_log, re.M)
    read_table = re.search(rf"^Tabel lezen: ({MODEL_TABLE})\b", fit_log, re.M)
    model = re.search(rf"^  (?:Model )?[Oo]pgeslagen: [^\n]*?({MODEL_NAME})\s*$", fit_log, re.M)
    table = (fit_done or read_table)[1] if fit_done or read_table else None
    model_name = model[1] if model else None
    identity = {k: v for k, v in {"model": model_name, "table": table}.items() if v}
    fit = identity.copy()
    loaded = re.search(r"^  (\d+) trades (?:van|across) (\d+) (?:munten gelezen|markets loaded) in \d+s\.", fit_log, re.M)
    if loaded:
        fit["loaded_trades"], fit["coins"] = map(int, loaded.groups())
    sample = re.search(rf"^Geleerd van {WINDOW}: (\d+) trades, plus (\d+) om op tijd te stoppen", fit_log, re.M)
    if sample:
        fit.update(fit_window=f"{sample[1]} to {sample[2]}", fit_trades=int(sample[3]), validation_trades=int(sample[4]))
    held_out = re.search(rf"^Getest van {WINDOW}: (\d+) trades", fit_log, re.M)
    if held_out:
        fit.update(fit_test_window=f"{held_out[1]} to {held_out[2]}", fit_test_trades=int(held_out[3]))
    missing = re.search(r"^B202: (\d+) test trades lack a fast input:", fit_log, re.M)
    if missing:
        fit["missing_fit_inputs"] = int(missing[1])
    fit_source = re.search(r"^  Rapport in gewone taal: [^\n]*?[\\/]?(een_model_[\w.-]+\.txt)\s*$", fit_log, re.M)
    fit_name = fit_source[1] if fit_source else None
    if fit_name and not _round_log(train / fit_name, train, started, limit)[0]:
        fit_name = None
    if fit_done:
        set_report("fit", "LightGBM challenger fitted", "finished", fit, fit_name)
    elif "Testing the existing fit." in fit_log:
        set_report("fit", "Reused the saved challenger fit", "reused", fit)
    elif "3. One model: too few rows" in fit_log:
        set_report("fit", "Too few eligible rows to fit a challenger", "skipped", fit)
    elif re.search(r"^3\. One model: .*unchanged", fit_log, re.M):
        set_report("fit", "Previously judged inputs were unchanged", "skipped", fit)
    elif "GESTOPT: het trainen is niet gelukt." in fit_log:
        set_report("fit", "Challenger fitting failed", "failed", fit)
    elif fit:
        set_report("fit", detail=fit)

    comparisons = []
    incumbent = None
    verdict_lines = re.findall(r"^     (.+?): (gewonnen|verloren)\s*$", test_log, re.M)
    for name, result in verdict_lines:
        if name.startswith("elke breakout"):
            key, label = "breakout", "Breakout baseline"
        elif name.startswith("de massa-regel"):
            key, label = "massa", "Crowd-rule baseline"
        elif re.fullmatch(rf"de kampioen {MODEL_NAME}", name):
            key = incumbent = name.removeprefix("de kampioen ")
            label = "Incumbent"
        else:
            continue
        comparisons.append({"key": key, "name": label, "outcome": "Challenger won" if result == "gewonnen" else "Challenger lost"})
    bands = {}
    if "B293 SCORE BANDS" in test_log:
        for key, pct, n in re.findall(r"^\s+([\w.-]+): score bands: [^\n]*\bboth ([+-]?\d+(?:\.\d+)?)% \((\d+)\)", test_log, re.M):
            bands[key] = {"return_pct": pct+"%", "trades": int(n)}
    for opponent in comparisons:
        opponent.update(bands.get(opponent["key"], {}))
    report = _primary_test_report(train, fit_log, started, limit, table, model_name)
    test = {**identity, "incumbent": incumbent, "comparisons": comparisons, "challenger": bands.get("challenger")}
    if bands:
        test["basis"] = "Historical replay, mean after costs per qualifying trade across the reported score bands."
    if report:
        name, saved = report
        window = re.search(rf"^Testtijd: {WINDOW}, in (\d+) gelijke delen: (\d+) trades ", saved, re.M)
        if window:
            test.update(test_window=f"{window[1]} to {window[2]}", test_periods=int(window[3]), test_pool=int(window[4]))
        for opponent in comparisons:
            section_title = {"breakout": "elke breakout ", "massa": "de massa-regel "}.get(opponent["key"])
            if section_title is None:
                section_title = f"het model {opponent['key']}"
            section = re.search(rf"^TEGEN: {re.escape(section_title)}"
                                + (r"\n" if opponent["key"] == incumbent else r"[^\n]*\n")
                                + r"(.*?)(?=^TEGEN:|^ON THE STRICTER|\Z)", saved, re.M | re.S)
            gates = _comparison_gates(section[1]) if section else []
            if gates:
                opponent["gates"] = gates
    if comparisons:
        won = sum(item["outcome"] == "Challenger won" for item in comparisons)
        summary = "Challenger lost all reported comparisons" if won == 0 else f"Challenger won {won} of {len(comparisons)} reported comparisons"
        set_report("test", summary, "finished", test, report[0] if report else None)
    elif "GESTOPT: de toets kon niet draaien:" in test_log:
        set_report("test", "Champion comparison could not run", "failed", identity)
    elif rest and identity:
        set_report("test", detail=identity)

    if vote_log:
        verdict = vote_log.splitlines()[0].strip()
        decision = {**identity, "incumbent": incumbent}
        summary = None
        if "Er is geen eerder model: het nieuwe model komt op de plek, om mee te kijken." in vote_log:
            summary = "First model placed for observation"
        elif verdict == "DE KAMPIOEN BLIJFT":
            summary = "Incumbent kept"
            if "Het nieuwe model is verplaatst naar " in vote_log:
                decision["disposition"] = "The challenger was moved to rejected models."
        elif verdict == "DE UITDAGER WINT DE TOETS":
            summary = "Challenger won the comparison"
            if "for the final exam" in vote_log or "it sits the exam after" in vote_log:
                decision["disposition"] = "Candidate frozen for the final exam. The incumbent stays in place."
        elif verdict == "DE UITDAGER WINT":
            summary = "Challenger selected"
        elif verdict.startswith("REPORT ONLY, missing coins:"):
            summary = "Report only"
            decision["disposition"] = "The replay omitted coins. No model was replaced by this comparison."
        if re.search(r"^  In Live verandert niets:", vote_log, re.M):
            decision["live_effect"] = "This decision did not change Live."
        if summary:
            set_report("verdict", summary, "finished", decision)
    return rows



def _comparison_gates(section):
    """Translate only explicit gates from the matched saved champion test."""
    gates = []
    windows = re.search(r"^  1\. Beter in minstens (\d+) van de (\d+) delen: (ja|nee) \((\d+)\)", section, re.M)
    if windows:
        gates.append(f"Periods won: {windows[4]} of {windows[2]} (needed {windows[1]}).")
    count = re.search(r"^  2\. Genoeg eigen trades \(minstens (\d+)\): (ja|nee) \((\d+)\)", section, re.M)
    if count:
        gates.append(f"Challenger trades: {int(count[3]):,} (minimum {int(count[1]):,}).")
    weakest = re.search(r"^  3\. Slechtste deel niet slechter dan dat van de kampioen: (ja|nee) \(([+-]?\d+(?:\.\d+)?%) tegen ([+-]?\d+(?:\.\d+)?%)\)", section, re.M)
    if weakest:
        gates.append(f"Weakest period: {weakest[2]} versus {weakest[3]} ({'passed' if weakest[1] == 'ja' else 'failed'}).")
    positive = re.search(r"^  4\. Zelf winst na kosten over de hele testtijd: (ja|nee) \(([+-]?\d+(?:\.\d+)?%) per trade\)", section, re.M)
    if positive:
        gates.append(f"Positive after costs: {positive[2]} per trade ({'passed' if positive[1] == 'ja' else 'failed'}).")
    return gates

def _primary_test_report(train, fit_log, started, limit, table, model):
    """A pinned report must agree on manifest, table and challenger within the same attempt."""
    manifest = re.search(r"^   Manifest: (manifest_(\d{8}-\d{4})\.json)\.", fit_log, re.M)
    if not (manifest and table and model):
        return None
    name = f"toets_{Path(model).stem}_{manifest[2]}.txt"
    report, _ = _round_log(train / name, train, started, limit)
    if (re.search(rf"^Tabel: {re.escape(table)}\.", report, re.M)
            and re.search(rf"^Uitdager: het model {re.escape(model)} \(", report, re.M)
            and re.search(rf"^Manifest \(B151\): {re.escape(manifest[1])}:", report, re.M)):
        return name, report
    return None


def _input_manifest(train: Path, name: str, table: str, started: float, limit: float) -> dict:
    """Project safe counts from the exact same-attempt manifest named in the log."""
    identity = re.fullmatch(MANIFEST_NAME, name)
    if not identity or not re.fullmatch(MODEL_TABLE, table):
        return {}
    path = train / name
    try:
        if path.is_symlink() or path.resolve().parent != train.resolve():
            return {}
        before = path.stat()
        budget = 256 * 1024
        if before.st_size > budget or not started - 1 <= before.st_mtime <= limit + 2:
            return {}
        with path.open("rb") as file:
            raw = file.read(budget + 1)
        after = path.stat()
        if len(raw) > budget or (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return {}
        saved = json.loads(raw)
        if not isinstance(saved, dict) or saved.get("stamp") != identity[1] or saved.get("table") != table:
            return {}
        recorded = time.mktime(time.strptime(saved.get("made", ""), "%Y-%m-%d %H:%M"))
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        return {}
    # The writer records a local minute and then saves the file. The rounded time may precede the start.
    if not started - 60 <= recorded <= limit or not 0 <= before.st_mtime - recorded < 120:
        return {}
    tables = saved.get("tables")
    if not isinstance(tables, dict) or not isinstance(tables.get(table), dict):
        return {}
    result = {"report": name, "table": table, "recorded_s": recorded}
    audit = saved.get("audit")
    if isinstance(audit, dict) and audit.get("schema") == 1 and audit.get("id") == "round-recovery-provenance":
        pins = audit.get("pins") if isinstance(audit.get("pins"), dict) else {}
        runtime = pins.get("runtime") if isinstance(pins.get("runtime"), dict) else {}
        mode = runtime.get("mode")
        if mode in ("frozen", "fallback", "unknown"):
            result["runtime_provenance"] = mode
        digest = pins.get("table_sha256")
        if isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest):
            result["table_sha256"] = digest
        for field in ("reason", "dependency"):
            if isinstance(audit.get(field), str):
                result[f"provenance_{field}"] = audit[field][:300]
    data = saved.get("data") if isinstance(saved.get("data"), dict) else {}
    coins, month = data.get("coins"), data.get("cut_off")

    def month_code(value):
        return isinstance(value, str) and re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", value)

    if isinstance(coins, dict) and coins and month_code(month) and all(
        isinstance(span, list) and len(span) == 2 and all(month_code(at) for at in span) and span[0] <= span[1]
        for span in coins.values()
    ) and max(span[1] for span in coins.values()) == month:
        result.update(archive_coins=len(coins), archive_through=month)
    for key, entries in (("input_groups", data.get("inputs")), ("table_files", tables), ("model_files", saved.get("models"))):
        if isinstance(entries, dict) and all(isinstance(item, dict) for item in entries.values()):
            result[key] = len(entries)
    return result


REPLAY_WINDOW = 2_000_000  # The existing report route makes the same raw excerpt available.
REPLAY_INCREMENT = 128 * 1024
REPLAY_RECEIPT_LIMIT = 4096
LOG_ANCHOR_BYTES = 256
DOWNLOAD_INVOCATION = re.compile(r"^(\d+) munten, ([a-zA-Z0-9, ]+), t/m (\d{4}-\d{2}) -> ")
DOWNLOAD_NEW_COIN = re.compile(r"^  ([A-Z0-9]{2,40}): new in the replay, its history from (\d{4}-\d{2})")
DOWNLOAD_DATASETS = r"(?:1m|4h|1d|metrics|fundingRate)"
DOWNLOAD_RESULT = re.compile(
    rf"^([A-Z0-9]{{2,40}}) ({DOWNLOAD_DATASETS})( daily)?: 100% - (\d+) nieuw, (\d+) had ik al, "
    r"(\d+) bestaan niet bij de beurs, (\d+) mislukt(?:, (\d+) voor de volgende keer)?"
)
DOWNLOAD_COUNT = re.compile(rf"^([A-Z0-9]{{2,40}}) ({DOWNLOAD_DATASETS})( daily)?:\s*\d+% \((\d+) van (\d+)\)$")
DOWNLOAD_FUNDING = re.compile(r"^([A-Z0-9]{2,40}) funding (\d{4}-\d{2}): (month file|provisional history|history FAILED)")
DOWNLOAD_RECEIPT_LIMIT = 8192
REPLAY_RESULT = re.compile(r"^  ([A-Z0-9]{2,40})(?: done: ?(.*)| (left out|deferred)\b.*|: (it failed:|the worker died).*)")
TRADE_COUNT = re.compile(r"([a-z][a-z0-9_]{0,40}) (\d{1,12})")
REPLAY_END = re.compile(r"^(?:  Parity |  Alle trades bewaard:|2\. Naspelen:|Stap [345] van 5:|Stap 2 van 5: TimesFM|----- lane )")
SAVED_REPORT = re.compile(r"^ *(?:Rapport in gewone taal:|Manifest:|Toets in gewone taal:)[^\n]*?([\w.-]+\.(?:txt|json))\.?\s*$")


def _file_generation(info):
    return info.st_dev, info.st_ino, getattr(info, "st_birthtime_ns", None)


class _DownloadReceipts:
    """Keep the coin and dataset results the downloader printed in this attempt."""

    def __init__(self):
        self.started = False
        self.active = None
        self.new_coin = None
        self.runs = []
        self.row_count = 0
        self.limited = False

    def line(self, line):
        if line.startswith("Stap 1 van 5: nieuwe koersen"):
            self.started = True
        if not self.started:
            return
        if line.startswith(("Stap 2 van 5:", "1. Nieuwe koersen:")):
            self.finish()
            self.started = False
            return
        if match := DOWNLOAD_NEW_COIN.match(line):
            self.new_coin = match.groups()
        if match := DOWNLOAD_INVOCATION.match(line):
            self.finish()
            if len(self.runs) >= 512:
                self.limited = True
                return
            admitted, datasets, month = match.groups()
            self.active = {
                "admitted": int(admitted), "datasets": datasets.split(", "), "through": month,
                "new": self.new_coin, "daily": False, "ended": False, "rows": {},
            }
            self.runs.append(self.active)
            self.new_coin = None
        if self.active is None:
            return
        if match := DOWNLOAD_RESULT.match(line):
            coin, dataset, daily, *values = match.groups()
            outcomes = dict(zip(("downloaded", "existing", "exchange_missing", "failed", "deferred"),
                                (int(value or 0) for value in values)))
            total = sum(outcomes.values())
            self.record(coin, dataset, daily, done=total, total=total, outcome=outcomes)
        elif match := DOWNLOAD_COUNT.match(line):
            coin, dataset, daily, done, total = match.groups()
            if int(done) <= int(total):
                self.record(coin, dataset, daily, done=int(done), total=int(total))
        elif match := DOWNLOAD_FUNDING.match(line):
            coin, month, outcome = match.groups()
            self.active["daily"] = True
            self.record(coin, "provisional funding", False, month=month, result={
                "month file": "Monthly archive already present", "provisional history": "Provisional history saved",
                "history FAILED": "History download failed",
            }[outcome])

    def finish(self):
        if self.active is not None:
            self.active["ended"] = True
            self.active = None

    def record(self, coin, dataset, daily, **result):
        self.active["daily"] |= bool(daily)
        key = coin, dataset, bool(daily)
        rows = self.active["rows"]
        if key not in rows:
            if self.row_count >= DOWNLOAD_RECEIPT_LIMIT:
                self.limited = True
                return
            self.row_count += 1
        if not rows.get(key, {}).get("outcome") or "outcome" in result:
            rows[key] = {"coin": coin, "dataset": dataset, "daily": bool(daily), **result}

    def snapshot(self):
        result = {}
        for run in self.runs:
            rows = list(run["rows"].values())
            if not rows:
                continue
            observed = {}
            for row in rows:
                if "outcome" in row and not row["daily"]:
                    observed.setdefault(row["coin"], set()).add(row["dataset"])
            datasets = set(run["datasets"])
            confirmed_days = {row["coin"] for row in rows if row["dataset"] == "provisional funding"}
            settled = sum(datasets <= found and (not run["daily"] or coin in confirmed_days)
                          for coin, found in observed.items()) if datasets else 0
            group = "download new" if run["new"] else "download daily" if run["daily"] else "monthly inputs"
            result.setdefault(group, []).append({
                "through": run["through"], "start": run["new"][1] if run["new"] else None,
                "admitted": run["admitted"], "settled": settled, "ended": run["ended"], "rows": rows,
            })
        return result


class _AttemptLog:
    """Keep the last observed log cursor and bounded, attributable receipts for this attempt."""

    def __init__(self, event_limit=REPLAY_RECEIPT_LIMIT):
        self.lock = Lock()
        self.cursor = 0
        self.incomplete = False
        self.omitted_events = self.omitted_coins = 0
        self.pass_key = None
        self.planned = None
        self.resumed = None
        self.started_replay = False
        self.in_replay = False
        self.fallback = False
        self.need_line_start = False
        self.joined = False
        self.outcome_scope = None
        self.outcome_lane = None
        self.events = {}
        self.coins = {}
        self.event_limit = event_limit
        self.generation = None
        self.high_water = 0
        self.anchor = b""
        self.gap = None
        self.log_s = None
        self.excerpt = b""
        self.outcome_unscoped = False
        self.downloads = _DownloadReceipts()

    def _add(self, event, key):
        if key in self.events:
            return
        if len(self.events) >= self.event_limit:
            self.events.pop(next(iter(self.events)))
            self.omitted_events += 1
        self.events[key] = {"id": key, **event}

    def _outcome_line(self, line, offset, source):
        if STRATEGY_RECEIPT.fullmatch(line):
            self.outcome_scope = "pending"
            return
        if ROUND_MARKERS["cow replay"].match(line):
            self.outcome_scope = "explicit"
            return
        if self.outcome_scope and (REPLAY_BEGIN.match(line) or OUTCOME_BOUNDARY.match(line) or any(
                ROUND_MARKERS[step].match(line) for step in OUTCOME_SUCCESSORS)):
            self.outcome_scope = None
        completion = OUTCOME_DONE.fullmatch(line)
        if self.outcome_scope == "pending" and line.strip():
            self.outcome_scope = "strategy" if OUTCOME_PLAN.fullmatch(line) or OUTCOME_START.fullmatch(line) or completion else None
        if completion:
            if self.outcome_scope is None:
                self.outcome_unscoped = True
                return
            coin, replayed, reused = completion.groups()
            counts = {"replayed": int(replayed), "reused": int(reused)}
            lane = self.outcome_lane
            key = f"exit:{lane or 'main'}:{coin}:{counts['replayed']}:{counts['reused']}"
            self._add({"kind": "exit_coin", "stage": "cow replay", "scope": self.outcome_scope,
                       "row": {"coin": coin, **counts, "lane": lane},
                       "offset": offset, "log_s": source}, key)

    def _line(self, line, offset, source, primary):
        if primary and re.match(r"^(?:Stap 1 van 5:|Going on after a stop;)", line) and not self.joined:
            self.events.clear()
            self.coins.clear()
            self.omitted_events = self.omitted_coins = 0
            self.pass_key = self.planned = self.resumed = None
            self.started_replay = self.in_replay = False
            self.fallback = False
            self.joined = False
            self.outcome_scope = None
            self.downloads = _DownloadReceipts()
        if primary and not self.joined:
            self.downloads.line(line)
        if header := re.fullmatch(r"----- lane ([1-9]\d{0,2}|agents) -----", line):
            self.joined = True
            self.outcome_lane = header[1]
            self.outcome_scope = None
        elif self.outcome_lane != "agents":
            self._outcome_line(line, offset, source)
        if primary and not self.joined and (begin := REPLAY_BEGIN.match(line)):
            self.started_replay = self.in_replay = begin[1] == "auto_bodem"
            self.pass_key, self.resumed = (str(offset), None) if self.in_replay else (None, None)
            self.fallback = False
        if primary and not self.joined and (plan := re.fullmatch(r"  Replay: (\d+) coins \(B156:[^\n]*", line)):
            self.planned = int(plan[1])
        if primary and not self.joined and self.started_replay and re.match(r"^  (?:PARITY: the store's trades differ|Parity failed; rebuilding)", line):
            self.pass_key, self.resumed, self.in_replay = str(offset), None, True
            self.fallback = True
        elif self.in_replay and REPLAY_END.match(line):
            self.in_replay = False
        if primary and self.in_replay:
            resumed = re.match(r"^  Verder waar het stopte: (\d+) van (\d+) munten", line)
            if resumed:
                self.resumed, self.planned = map(int, resumed.groups())
            elif (count := re.match(r"^ +(\d+) (?:munten|coins)\b", line)) and self.planned is None:
                self.planned = int(count[1])
            match = REPLAY_RESULT.match(line) if not OUTCOME_DONE.fullmatch(line) else None
            if match:
                symbol, output, left_out, _ = match.groups()
                state = "finished" if output is not None else left_out or "attempt failed"
                counts = dict((item[1], int(item[2])) for token in (output or "").split(", ")
                              if (item := TRADE_COUNT.fullmatch(token)))
                key = f"replay:{self.pass_key}:{offset}"
                row = {"id": key, "coin": symbol, "state": state, "counts": counts, "pass": self.pass_key, "order": offset,
                       "fallback": self.fallback}
                if len(self.coins) >= REPLAY_RECEIPT_LIMIT:
                    self.coins.pop(next(iter(self.coins)))
                    self.omitted_coins += 1
                self.coins[key] = row
                self._add({"kind": "coin", "row": row, "offset": offset, "log_s": source}, key)
                return
        if saved := SAVED_REPORT.match(line):
            name = saved[1]
            if name.startswith(("regeltest_", "een_model_", "toets_", "manifest_", "leerronde_")):
                self._add({"kind": "report", "text": name, "offset": offset, "log_s": source}, "report:" + name)
        for stage, pattern in ACTIVITY_RECEIPTS.items():
            if stage in {"fit", "test", "verdict"} and (not primary or self.joined):
                continue
            if pattern.match(line):
                digest = hashlib.sha256(line.strip().encode()).hexdigest()[:20]
                event = {"kind": "stage", "stage": stage, "offset": offset, "log_s": source}
                if stage in {"final exam", "evidence"}:
                    event["text"] = re.sub(PATH_DIRS, "", line.strip())[:360]
                self._add(event, f"log:{stage}:{digest}")

    def _snapshot(self, through=False):
        result = {"cursor": self.cursor, "events": list(self.events.values()), "coins": list(self.coins.values()),
                "pass": self.pass_key, "planned": self.planned, "resumed": self.resumed,
                "incomplete": self.incomplete or bool(self.gap), "omitted": self.omitted_coins,
                "omitted_events": self.omitted_events, "more": not self.gap and self.high_water > self.cursor,
                "log_s": self.log_s, "generation": self.generation, "gap": self.gap,
                "excerpt": self.excerpt, "outcome_unscoped": self.outcome_unscoped}
        if through:
            result.update(downloads=self.downloads.snapshot(), downloads_limited=self.downloads.limited)
        return result

    def _disconnect(self, reason, through):
        self.gap = reason
        return self._snapshot(through)

    def read(self, path, started, limit, primary, through, lane=None):
        with self.lock:
            if self.gap:
                return self._snapshot(through)
            try:
                with path.open("rb") as file:
                    info = os.fstat(file.fileno())
                    generation = _file_generation(info)
                    if self.generation is not None and self.generation != generation:
                        return self._disconnect("Log replaced within this attempt.", through)
                    if not stat.S_ISREG(info.st_mode) or not started - 1 <= info.st_mtime <= limit + 2:
                        return {}
                    if info.st_size < self.high_water:
                        return self._disconnect("Log truncated within this attempt.", through)
                    if self.anchor:
                        file.seek(self.cursor-len(self.anchor))
                        if file.read(len(self.anchor)) != self.anchor:
                            return self._disconnect("Previously read log bytes changed within this attempt.", through)
                    window = REPLAY_WINDOW if primary else 2 * REPLAY_INCREMENT
                    clipped = self.cursor == 0 and info.st_size > window
                    offset = info.st_size - window if clipped else self.cursor
                    size = window if through else REPLAY_INCREMENT
                    file.seek(offset)
                    chunk = file.read(min(size, info.st_size - offset))
                    final = os.fstat(file.fileno())
                    try:
                        current = path.stat()
                    except FileNotFoundError:
                        # The scheduler can unlink a lane while moving it into the main log.
                        return self._snapshot(through) if lane and self.generation is not None else {}
                    if _file_generation(current) != generation:
                        return self._disconnect("Log replaced during the read.", through)
                    if min(current.st_size, final.st_size) < info.st_size:
                        return self._disconnect("Log truncated during the read.", through)
                    if final.st_size == info.st_size and final.st_mtime_ns != info.st_mtime_ns:
                        return self._disconnect("Log changed during the read.", through)
                    skip = 0
                    need_line_start = self.need_line_start or clipped
                    if need_line_start:
                        boundary = chunk.find(b"\n") + 1
                        need_line_start = not boundary
                        skip = boundary or len(chunk)
                    complete = chunk.rfind(b"\n", skip) + 1
                    overlong = not complete and len(chunk) == size
                    consumed = max(skip, complete, len(chunk) if overlong else 0)
                    cursor = offset + consumed
                    prior_anchor = self.anchor if offset == self.cursor else b""
                    anchor = (prior_anchor + chunk[:consumed])[-LOG_ANCHOR_BYTES:]
                if self.generation is None and not primary:
                    self.outcome_lane = lane
                self.generation = generation
                self.high_water = info.st_size
                self.log_s = info.st_mtime
                self.incomplete |= clipped or overlong
                self.need_line_start = need_line_start or overlong
                if not primary:
                    self.excerpt = (self.excerpt + chunk[skip:complete])[-window:]
                order = offset + skip
                for raw in chunk[skip:complete].splitlines(keepends=True):
                    self._line(raw.decode("utf-8", errors="replace").rstrip("\r\n"), order, info.st_mtime, primary)
                    order += len(raw)
                self.cursor, self.anchor = cursor, anchor
            except (OSError, ValueError):
                return {}
            return self._snapshot(through)


ACTIVITY_RECEIPTS = {stage: re.compile(pattern) for stage, pattern in REPORT_RECEIPTS.items()}
ACTIVITY_RECEIPTS.update({"attribution": re.compile(r"^PROFIT ATTRIBUTION \(B153\)"),
                          "fit": re.compile(r"^3\. Trainen:"),
                          "test": re.compile(r"^4\. De toets"),
                          "verdict": re.compile(r"^UITSLAG:")})


@lru_cache(maxsize=8)
def _attempt_log(path, attempt):
    return _AttemptLog()


@lru_cache(maxsize=24)
def _lane_log(path, attempt):
    return _AttemptLog(event_limit=256)


def _log_activity(train, name, started, limit, *, attempt, through=False):
    if not isinstance(name, str) or not ROUND_LOG.fullmatch(name):
        return {}
    path = train / name
    try:
        if path.is_symlink() or path.resolve().parent != train.resolve():
            return {}
    except (OSError, ValueError):
        return {}
    return _attempt_log(path, attempt).read(path, started, limit, True, through)


def _lane_activity(train, path, lane, started, limit, attempt, *, through=False):
    try:
        if path.is_symlink() or path.resolve().parent != train.resolve():
            return {}
    except (OSError, ValueError):
        return {}
    return _lane_log(path, attempt).read(path, started, limit, False, through, lane)


def _search_checkpoint(status, parallel_start, limit):
    resume = status.get("resume")
    done = resume.get("done") if isinstance(resume, dict) else None
    timings = status.get("timings")
    search = timings.get("strategy search") if isinstance(timings, dict) else None
    if (_time_number(parallel_start) and isinstance(done, dict) and done.get("strategy search") is True
            and isinstance(search, list) and len(search) == 2 and all(_time_number(t) for t in search)
            and parallel_start <= search[0] <= search[1] <= limit):
        return search[1]
    return None


def _journal_events(journal, cursor=0):
    for event in journal.get("events", ()):
        if event["offset"] >= cursor:
            yield {**event, "baseline": True} if journal.get("gap") else event


def _joined_activity(journal, train, name, attempt, gaps, cursor=0):
    """A copied lane cannot make a rejected generation authoritative again."""
    for event in _journal_events(journal, cursor):
        lane = event["row"].get("lane") if event["kind"] == "exit_coin" else None
        if lane is not None:
            path = train / f"{Path(name).stem}_lane-{lane}.log"
            original = _lane_log(path, attempt)
            with original.lock:
                if original.gap:
                    gaps[f"Chain {lane}"] = original.gap
                    known = original.events.get(event["id"])
                    if known:
                        yield {**known, "baseline": True}
                    continue
        yield event


def _attempt_id(attempt, log_name):
    return f"{attempt.get('dispatch_id') or log_name or 'manual'}:{attempt['started_s']}"


def _coin_history(journal):
    latest = {row["coin"]: row for row in journal.get("coins", ()) if row["pass"] == journal.get("pass")}
    done = sum(row["state"] == "finished" for row in latest.values())
    return {**{key: journal.get(key) for key in ("coins", "pass", "planned", "resumed", "incomplete", "omitted", "more", "log_s", "gap")},
            "listed": done}


def _outcome_publications(train, detail, now):
    """Observe committed files for the reported coin without scanning the outcome store."""
    coin, source = detail.get("last_logged_coin"), detail.get("coin_report_s")
    if (detail.get("coin_event") != "start logged" or not isinstance(coin, str)
            or not re.fullmatch(r"[A-Z0-9]{2,40}", coin) or not _time_number(source)):
        return {}
    folder = train / "outcome_store" / coin
    pattern = re.compile(r"(\d{4}-(?:0[1-9]|1[0-2]))_\d+_[0-9a-f]{20}\.csv\.gz")
    newest, months, published, inspected, limited = None, set(), 0, 0, False
    try:
        resolved = folder.resolve(strict=True)
        if not resolved.is_relative_to(train.resolve()) or folder.is_symlink():
            return {}
        with os.scandir(folder) as variants:
            for index, variant in enumerate(variants):
                if index >= 64 or inspected >= 1024:
                    limited = True
                    break
                if not variant.is_dir(follow_symlinks=False) or Path(variant.path).resolve().parent != resolved:
                    continue
                with os.scandir(variant.path) as files:
                    for entry in files:
                        inspected += 1
                        if inspected > 1024:
                            limited = True
                            break
                        match = pattern.fullmatch(entry.name)
                        if not match or not entry.is_file(follow_symlinks=False):
                            continue
                        updated = entry.stat(follow_symlinks=False).st_mtime
                        if source <= updated <= now + 2:
                            published += 1
                            months.add(match[1])
                            newest = max(newest or updated, updated)
    except OSError:
        return {}
    return {"coin": coin, "published": published, "months": sorted(months), "latest_s": newest,
            "since_s": source, "limited": limited} if published else {}


def _download_stages(marks, journal, live):
    for stage, invocations in journal.get("downloads", {}).items():
        latest = invocations[-1]
        row = marks.setdefault(stage, {})
        row.update(download_history=invocations, download_limited=journal.get("downloads_limited", False),
                   source_kind="log", observed_s=journal.get("log_s"))
        row.setdefault("state", "running" if live and not latest["ended"] else "recorded")
        if len(invocations) == 1 and not journal.get("gap"):
            work = _work_progress({"done": latest["settled"], "total": latest["admitted"]},
                                  "coins with all dataset results recorded")
            if work:
                row.setdefault("progress", work)


def _stage_events(marks):
    for stage, row in marks.items():
        state = row.get("state")
        if not _stage_id(stage) or row.get("planned") or state not in {
            "running", "finished", "failed", "skipped", "reused", "deferred", "resolved", "partial", "paused", "stopped"
        }:
            continue
        ordinal = row.get("ordinal")
        key = f"stage:{stage}:{state}" + (f":{ordinal}" if ordinal is not None else "")
        yield {"id": key, "kind": "stage", "stage": stage, "state": state,
               "text": row.get("summary") or row.get("result_summary"),
               "source_s": (row.get("finished_s") or row.get("started_s") or row.get("observed_s"))
               if row.get("source_kind") in {"checkpoint", "measurement"} else None,
               "log_s": row.get("observed_s") if row.get("source_kind") == "log" else None}


def training_activity(root, prior, cursor, paused=False, lane_cursors=None, pause_observed_s=None, receipt_cursors=None):
    """Fast GET: same-attempt log deltas and the latest small writer snapshot, without building Training."""
    status = training_summary_state(root / "state" / "auto_train.json")
    started = status.get("started_s")
    if status.get("state") != "running" or not _time_number(started):
        return {"attempt": None, "events": [], "paused": paused}
    now = time.time()
    name = Path(str(status.get("log") or "")).name
    identity = _attempt_id(status, name)
    if prior != identity:
        cursor = 0
        lane_cursors = None
        receipt_cursors = None
    train = root / "logs" / "training"
    journal = _log_activity(train, name, started, now, attempt=identity)
    gaps = {"Round": journal["gap"]} if journal.get("gap") else {}
    fresh_events = list(_joined_activity(journal, train, name, identity, gaps, cursor))
    child = _read(root / "state" / "auto_train_round.json") if status.get("step") == "learning round" else {}
    parent, inner = _measurements(status, child, name, started, now)
    receipt_positions = {}
    if parent:
        marks = {}
        _merge_measured_stages(marks, parent, True, started, now)
        _merge_measured_stages(marks, inner, True, started, now)
        fresh_events.extend(_measurement_activity(marks, (parent, inner), started, now, gaps, receipt_cursors, receipt_positions))
    lane_positions = {}
    scope_unavailable = bool(journal.get("outcome_unscoped"))
    source = journal.get("log_s") if not journal.get("gap") else None
    measured_times = [item["source_s"] for item in (parent, inner) if item]
    if measured_times:
        source = max(source or 0, *measured_times)
    lane_start = _step_start(status)
    if (ROUND_LOG.fullmatch(name) and str(status.get("step") or "").startswith("challengers and reports (")
            and _time_number(lane_start) and started <= lane_start <= now):
        prefix = Path(name).stem + "_lane-"
        search_finished = _search_checkpoint(status, lane_start, now)
        for path in train.glob(f"{prefix}*.log"):
            lane = path.stem.removeprefix(prefix)
            if not LANE_ID.fullmatch(lane) or len(lane_positions) >= 20:
                continue
            journal_lane = _lane_activity(train, path, lane, lane_start, now, identity)
            if not journal_lane:
                continue
            if journal_lane.get("gap"):
                gaps[f"Chain {lane}"] = journal_lane["gap"]
            after = (lane_cursors or {}).get(lane)
            after = after if type(after) is int and after >= 0 else 0
            exit_matched = search_finished is not None and journal_lane["log_s"] >= search_finished - 1
            for event in _journal_events(journal_lane, after):
                if event["kind"] == "exit_coin" and not exit_matched and event["scope"] != "explicit":
                    scope_unavailable = True
                    continue
                fresh_events.append({**event, "baseline": after == 0 or bool(event.get("baseline"))})
            scope_unavailable |= journal_lane["outcome_unscoped"]
            lane_positions[lane] = journal_lane["cursor"]
            if not journal_lane.get("gap") and journal_lane.get("log_s") is not None:
                source = max(source or 0, journal_lane["log_s"])
    result = {"attempt": identity, "cursor": journal.get("cursor", cursor),
              "events": list({event["id"]: event for event in fresh_events}.values()),
              "paused": paused, "log_s": source, "lane_cursors": lane_positions,
              "receipt_cursors": receipt_positions,
              "pause_observed_s": pause_observed_s, "activity_gaps": gaps, "exit_scope_unavailable": scope_unavailable,
              "omitted_events": journal.get("omitted_events", 0)}
    if journal.get("coins") or journal.get("gap"):
        # A delta includes the counters and pass, with row additions delivered as events.
        history = _coin_history(journal)
        history.pop("coins")
        result["replay_history"] = {**history, "starts": cursor == 0}
    return result


STEP_REPORTS = {
    "walk-forward": "walk_forward.json", "adaptation": "adaptation.json", "input months": "input_months.json",
    "attribution": "attribution.json", "situation map": "situation_map.json", "loss review": "loss_review.json",
    "random entries": "random_entry.json", "strategy search": "evolve.json", "situation switch": "switch.json",
    "fragility": "fragility.json", "cow replay": "outcomes.json", "cow milker": "cow_milker.json",
    "adaptive exit": "adaptive_exit.json", "in-position": "inposition.json", "opposite exit": "opposite_exit.json",
    "demo exits": "demo_exits.json", "b241 exits": "b241_exits.json", "strategy selector": "strategy_selector.json", "tune": "tune.json",
    "selector drift": "selector_drift.json", "factorial": "factorial.json", "final exam": "final_exam.json",
    "bootstrap": "bootstrap.json", "demo feedback": "demo_feedback.json", "evidence": "evidence.json",
    "experience": "experience.json", "cycle": "cycle.json", "ledger": "ledger.json",
    "executable view": "executable.json", "blend": "blend.json", "replay": "replay_store.json", "prune": "prune.json",
}
REPORT_TEXT = {"cow milker": "cow_milker_*.txt", "adaptive exit": "adaptive_exit_*.txt"}
REPORT_EXTRAS = {"b241 exits": ("b241_exits.txt",), "evidence": ("evidence.txt",),
                 "bootstrap": ("bootstrap.txt", "proposals.md"), "demo feedback": ("demo_feedback.txt",)}
BOOSTER_TITLES = {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "Linear baseline",
                  "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades"}


def _booster_progress(log):
    plan = list(re.finditer(r"^  Booster fits queued: ([a-z, ]+)\.$", log, re.M))
    if not plan:
        return None
    queued = set(plan[-1][1].split(", "))
    if not queued or not queued <= BOOSTER_TITLES.keys():
        return None
    work = log[plan[-1].end():]
    finished = 0
    for kind in queued:
        title = re.escape(BOOSTER_TITLES[kind])
        outcome = r": .*; B242b: trained$" if kind == "lgbr" else r" \S+ trained on trades_[\w.-]+\.csv\.gz$"
        finished += bool(re.search(rf"^  {title}{outcome}", work, re.M))
    return {"done": finished, "total": len(queued), "unit": "fits"}


def _step_report(train, name, begin, end, *, earlier=False):
    if not isinstance(name, str) or not FILES.fullmatch(name) or re.search(r"key|secret|token|api|settings", name, re.I):
        return None
    path = train / name
    try:
        info = path.stat()
        if (path.resolve().parent == train.resolve() and not path.is_symlink() and stat.S_ISREG(info.st_mode)
                and info.st_size > 0 and (earlier or begin - 1 <= info.st_mtime) and info.st_mtime <= end + 2):
            return {"name": name, "recorded_s": info.st_mtime, "earlier": info.st_mtime < begin - 1}
    except OSError:
        pass
    return None


def _step_reports(train, marks, started, limit, learning_report, round_log=None):
    if learning_report:
        for stage in ("learning round", "download", "replay", "forecast", "fit", "test", "verdict"):
            if stage in marks or stage == "learning round":
                marks.setdefault(stage, {}).setdefault("reports", []).append(learning_report)
    for stage, row in marks.items():
        begin = row.get("started_s") or started
        end = row.get("finished_s") or limit
        if stage in STEP_REPORTS and row.get("state") in {"finished", "failed", "resolved", "recorded", "reused"}:
            report = _step_report(train, STEP_REPORTS[stage], begin, end, earlier=row["state"] == "reused")
            if stage in REPORT_TEXT and row["state"] != "reused":
                texts = (_step_report(train, p.name, begin, end) for p in train.glob(REPORT_TEXT[stage]))
                if saved_text := max(filter(None, texts), key=lambda r: r["recorded_s"], default=None):
                    row.setdefault("reports", []).append(saved_text)
            if report:
                if row["state"] == "reused" and report["recorded_s"] < started:
                    report["earlier"] = True
                row.setdefault("reports", []).append(report)
        names = REPORT_EXTRAS.get(stage, ())
        if stage == "checks":
            names = tuple(p.name for p in train.glob("signal_trace_*.txt"))
        for name in names:
            if report := _step_report(train, name, begin, end):
                row.setdefault("reports", []).append(report)
        source = row.get("source_file")
        if source and all(r["name"] != source for r in row.get("reports", ())):
            if report := _step_report(train, source, started, limit, earlier=row.get("state") == "reused"):
                row.setdefault("reports", []).append(report)
        if round_log and not row.get("reports") and row.get("state") in {"finished", "failed", "resolved", "recorded", "reused", "skipped"}:
            if report := _step_report(train, round_log, started, limit):
                row["reports"] = [report]


def _saved_stage_report(train, row, name):
    if any(report["name"] == name for report in row.get("reports", ())):
        return _read(train / name)
    return {}


def _findings_json(train, report):
    path = train / report["name"]
    try:
        version = path.stat()
        if (path.resolve().parent != train.resolve() or path.is_symlink() or
                version.st_mtime != report["recorded_s"] or version.st_size > 4 * 1024 * 1024):
            return {}
        data = _read_object(path)
        if data and (after := path.stat()).st_mtime_ns == version.st_mtime_ns and after.st_size == version.st_size:
            return data
    except OSError:
        pass
    return {}


def _findings_for_steps(train, stages, started, limit, learning_report):
    for stage, row in stages.items():
        name = STEP_REPORTS.get(stage)
        receipt = next((report for report in row.get("reports", ()) if report["name"] == name), None)
        if stage == "strategy selector" and row.get("state") == "skipped" and receipt is None:
            receipt = _step_report(train, name, started, started - 3, earlier=True)
        if stage == "cow settings":
            closing = stages.get("cycle", {})
            receipt = next((report for report in closing.get("reports", ()) if report["name"] == "cycle.json" and
                            not report.get("earlier") and report["recorded_s"] >= (row.get("finished_s") or started) - 1), None)
        if not receipt or not (data := _findings_json(train, receipt)):
            continue
        controls = extra = None
        if stage == "loss review":
            extra = _step_report(train, "loss_tests.json", receipt["recorded_s"] - 3, receipt["recorded_s"] + 2)
            if extra and (candidate := _findings_json(train, extra)).get("table") == data.get("table") and candidate.get("made") == data.get("made"):
                controls = candidate
            else:
                extra = None
        if finding := training_findings.project(stage, data, receipt, controls=controls, summary=row.get("summary")):
            if extra:
                finding["related"] = [extra]
            row.setdefault("findings", []).append(finding)

    stage = stages.get("test") or {}
    table = (stage.get("detail") or {}).get("table")
    if not table or stage.get("state") not in {"finished", "reused"}:
        return
    # A JSONL journal is not a downloadable report. Its safe name is fixed here.
    path = train / "champion_tests.jsonl"
    try:
        version = path.stat()
        if path.resolve().parent != train.resolve() or path.is_symlink() or version.st_size > 4 * 1024 * 1024:
            return
        records = _lines(path)
        if path.stat().st_mtime_ns != version.st_mtime_ns:
            return
    except OSError:
        return
    begin = min(started, (learning_report or {}).get("recorded_s") or started,
                stage.get("started_s") or started)
    latest = {}
    report_times = {}
    for record in records:
        if record.get("table") != table or not isinstance(record.get("challenger"), str):
            continue
        try:
            made = record["made"]
            if not isinstance(made, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d(?::\d\d)?", made):
                continue
            stamp = time.mktime(time.strptime(made[:16], "%Y-%m-%d %H:%M"))
        except (ValueError, OSError, OverflowError, KeyError):
            continue
        if begin - 60 <= stamp <= limit:
            key = record["challenger"]
            if stamp >= report_times.get(key, 0):
                latest[key], report_times[key] = record, stamp
    if not latest:
        return
    newest = max(report_times.values())
    source = {"name": path.name, "link": False, "recorded_s": newest, "earlier": newest < started}
    if finding := training_findings.champion_tests(latest.values(), source):
        stage.setdefault("findings", []).append(finding)
    boosters = stages.get("boosters") or {}
    chosen = [record for record in latest.values() if _kind(record) in BOOSTER_TITLES]
    if chosen and boosters.get("state") in {"finished", "reused"}:
        if finding := training_findings.champion_tests(chosen, source):
            boosters.setdefault("findings", []).append(finding)


def training_replay_findings(root, view):
    train = root / "logs" / "training"
    results = {}
    for stage in ("loss review", "situation map"):
        row = (view.get("stages") or {}).get(stage) or {}
        receipt = next((finding["source"] for finding in row.get("findings", ())
                        if finding["source"]["name"] == STEP_REPORTS[stage]), None)
        if receipt:
            data = _findings_json(train, receipt)
            results[stage] = training_findings.replay_tables(stage, data, receipt, train)
    return {"attempt": view.get("id"), "results": results}


def _earlier_fit_and_forecast(train, marks, series, history, attempt):
    start = series["learning_started_s"]
    if start >= attempt["started_s"] or not attempt.get("dispatch_id"):
        return
    prior = next((row for row in history if row["started_s"] == start and
                  row.get("dispatch_id") == attempt["dispatch_id"]), None)
    if not prior:
        return
    end = prior["finished_s"]
    log_name = re.split(r"[\\/]", str(prior.get("log") or ""))[-1]
    if not ROUND_LOG.fullmatch(log_name) or not (receipt := _step_report(train, log_name, start, end)):
        return
    log, _ = _round_log(train / log_name, train, start, end)
    fit = marks.get("fit") or {}
    table = (fit.get("detail") or {}).get("table")
    if not isinstance(table, str) or not re.fullmatch(MODEL_TABLE, table):
        return
    receipt["earlier"] = True
    forecast = marks.get("forecast") or {}
    if forecast.get("state") == "reused":
        evidence = _forecast_evidence(log, receipt["recorded_s"]) or {}
        if (evidence.get("table") == table.replace("_tfm.csv.gz", ".csv.gz") and
                (finding := training_findings.earlier_forecast(log, receipt))):
            forecast.setdefault("findings", []).append(finding)
    stem = re.escape(table.removeprefix("trades_").removesuffix(".csv.gz"))
    report_name = re.search(rf"^  Rapport in gewone taal: [^\n]*[\\/](een_model_{stem}_\d{{8}}-\d{{4}}\.txt)$", log, re.M)
    if fit.get("state") == "reused" and report_name and (receipt := _step_report(train, report_name[1], start, end)):
        fit_log, _ = _round_log(train / report_name[1], train, start, end)
        receipt["earlier"] = True
        if finding := training_findings.fit_report(fit_log, receipt):
            fit.setdefault("findings", []).append(finding)


def _bench_roster(root, row, history, attempt, limit):
    """Recover a terminal roster only when its saved plan id belongs to the timed bench's round."""
    begin, finish = row.get("started_s"), row.get("finished_s")
    if not (_time_number(begin) and _time_number(finish) and begin <= finish <= limit):
        return None
    saved = _read(root / "state" / "bench.json")
    try:
        plan_id = float(saved.get("planned_for"))
    except (TypeError, ValueError, OverflowError):
        return None
    plan = saved.get("plan")
    if not isinstance(plan, dict) or not all(isinstance(plan.get(key), list) for key in ("skip", "runs")):
        return None
    for candidate in (*history, attempt):
        start, end = candidate.get("started_s"), candidate.get("finished_s", limit)
        if _time_number(start) and _time_number(end) and 0 < start <= plan_id <= begin <= finish <= end:
            return plan
    return None


def _demo_feedback_result(report):
    accounts, flagged = report.get("accounts"), report.get("flagged")
    if (not isinstance(accounts, list) or not isinstance(flagged, list)
            or not all(isinstance(row, dict) and isinstance(row.get("account"), str) and row["account"] for row in accounts)
            or not all(isinstance(name, str) and name for name in flagged)):
        return None
    return (len(accounts), "Flagged: " + ", ".join(flagged) if flagged else "No accounts flagged")


REUSED_RESULTS = {
    "input months": (("inputs scored", "inputs"), ("months covered", "months")),
    "attribution": (("trades in attribution", "trades"), ("attribution stages", "stages"),
                    ("gate comparisons", "gates"), ("exit comparisons", "exits")),
    "situation map": (("input tests", "tests"), ("held after the chance guard", "holds"), ("paired tests", "pair_tests")),
    "loss review": (("losing trades", "losers"), ("trades reviewed", "trades"), ("new ideas", "new_ideas")),
    "strategy search": (("candidates", "population"), ("tested on unseen trades", "tested"), ("in the proven registry", "proven")),
    "situation switch": (("cells evaluated", "cells"), ("allowed", "allowed")),
    "executable view": (("trades in executable comparison", "trades"), ("coins", "coins"), ("position cap", "max_positions")),
    "adaptation": (), "fragility": (),
}


def _reused_result(stage, saved):
    if stage == "adaptation":
        sections = [saved.get(name) for name in ("frozen", "situations", "paper")]
        return " · ".join(section["said"] for section in sections if isinstance(section, dict) and isinstance(section.get("said"), str))
    if stage == "fragility":
        champion = saved.get("champion")
        if isinstance(champion, dict) and isinstance(verdict := champion.get("verdict"), str) and verdict:
            return f"Champion threshold: {verdict}"
    parts = []
    for label, key in REUSED_RESULTS.get(stage, ()):
        value = saved.get(key)
        if isinstance(value, (list, dict)):
            value = len(value)
        if type(value) is int and value >= 0:
            parts.append(f"{value:,} {label}")
    return " · ".join(parts)


def _reused_source_round(row, saved, history, started):
    made = saved.get("made")
    if not isinstance(made, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d(?::\d\d)?", made):
        return
    try:
        stamp = time.mktime(time.strptime(made[:16], "%Y-%m-%d %H:%M"))
    except (ValueError, OverflowError, OSError):
        return
    if stamp >= started:
        return
    row["saved_result_s"] = stamp
    rounds = [prior["started_s"] for prior in history if _time_number(prior.get("started_s"))
              and _time_number(prior.get("finished_s")) and prior["started_s"] <= stamp < prior["finished_s"] <= started]
    if len(rounds) == 1:
        row["source_round_s"] = rounds[0]


def _round_attempt_series(root, attempt, history, learning_report, marks, live):
    """Relate the resumed learning output to its recorded attempts and scheduler ordinal."""
    dispatch = attempt.get("dispatch_id")
    started = attempt["started_s"]
    earlier = learning_report and learning_report["earlier"]
    source = learning_report["recorded_s"] if learning_report else started
    by_start = {row["started_s"]: row for row in history if dispatch and row.get("dispatch_id") == dispatch
                and _time_number(row.get("started_s")) and row["started_s"] <= started
                and _time_number(row.get("finished_s")) and row["finished_s"] >= row["started_s"]}
    by_start[started] = attempt
    series = sorted(by_start)
    learning_round = next((begin for begin in reversed(series) if begin <= source + 60
                           and source <= (by_start[begin].get("finished_s") or started)), started) if earlier else started
    job = read_job(root, dispatch) if dispatch else None
    ordinal = job.get("attempts") if isinstance(job, dict) else None
    stamp = (job.get("start_receipt") or {}).get("started_s") if isinstance(job, dict) and isinstance(job.get("start_receipt"), dict) else None
    verified = type(ordinal) is int and ordinal == len(series) and _time_number(stamp) and abs(stamp - started) <= 5
    if verified:
        verified = all(by_start[a]["finished_s"] <= b for a, b in zip(series, series[1:]))
    for row in marks.values():
        if row.get("state") != "reused":
            continue
        begin, finish = row.get("started_s"), row.get("finished_s")
        observed = next((a for a in reversed(series[:-1]) if _time_number(begin) and _time_number(finish)
                         and a <= begin <= finish <= by_start[a]["finished_s"]), None)
        prior = row.get("source_round_s") or observed
        if prior is None and earlier and row.get("observed_s") == source and learning_round < started:
            prior = learning_round
        if prior in by_start and prior < started:
            row.setdefault("source_round_s", prior)
            if verified:
                row["source_attempt"] = series.index(prior) + 1
            row.setdefault("saved_result_s", row.get("finished_s") or source)
    work_s = sum(by_start[a]["finished_s"] - a for a in series) if verified and not live else None
    return {"learning_started_s": learning_round, "attempt_no": ordinal if verified else None,
            "first_dispatch_s": series[0] if verified else None, "total_attempt_s": work_s}


def _exit_config_results(train, row, stage, started, limit):
    report = next((rec for rec in row.get("reports", ()) if Path(rec["name"]).match(REPORT_TEXT[stage])), None)
    if not report:
        return []
    text, _ = _round_log(train / report["name"], train, row.get("started_s") or started, row.get("finished_s") or limit)
    if stage == "cow milker":
        results = text.split("\nNOTES", 1)[0].splitlines()
        return [line.strip() for line in results if re.match(r"(?:Settings: \{|ESTIMATE on |FULL REPLAY|  [\w ]+\s+\d+ trades: per trade |  trades_.*made )", line)]
    lines = [line for line in text.splitlines() if line.strip()]
    results = re.findall(r"^VERDICT, [^\n]+", text, re.M)
    for index, line in enumerate(lines):
        if line.startswith("WINDOW TEST:"):
            results.append(line)
            for candidate in lines[index+1:]:
                if not re.fullmatch(r"  (?!look: ).+: [+-]?\d+(?:\.\d+)? bps/trade", candidate):
                    break
                results.append(candidate.strip())
            break
    return results


def _stage_details(train, marks, log, primary, started, limit, clean_log, history=()):
    def counts(stage, done, total, unit):
        work = _work_progress({"done": done, "total": total}, unit)
        if work and stage in marks:
            marks[stage].setdefault("progress", work)

    outcome = marks.get("cow replay") or {}
    coins = (outcome.get("detail") or {}).get("coin_status") or []
    # A complete legacy segment starts at the outcome checkpoint and ends at its own publication.
    summary = outcome.get("outcome") or ""
    if clean_log and summary.startswith("Outcome table (B164a):") and " · Cow table (B164a):" in summary and coins:
        left = re.search(r"; left out: ([A-Z0-9, ]+)(?: · |$)", summary)
        published = re.search(r"^Outcome table \(B164a\): ([\d,]+) coin-months replayed, ([\d,]+) reused", summary)
        totals = tuple(sum(coin.get(key, 0) for coin in coins) for key in ("replayed", "reused"))
        terminal = {row["coin"] for row in coins if row["state"] in {"completed", "no outcome units", "left out"}}
        missing = {row["coin"] for row in coins if row["state"] == "left out"}
        if (len(terminal) == len(coins) and missing == (set(left[1].split(", ")) if left else set())
                and published and totals == tuple(int(n.replace(",", "")) for n in published.groups())):
            counts("cow replay", sum(row["state"] == "completed" for row in coins), len(coins), "reported coins")
            if outcome.get("progress", {}).get("unit") == "reported coins":
                outcome.setdefault("result_lines", []).append("Percentage uses reconciled coin receipts. The original plan total was not recorded.")
    if (outcome.get("state") in {"finished", "failed", "resolved"} and (work := outcome.get("progress")) and coins):
        left_out = sum(coin["state"] == "left out" for coin in coins)
        no_units = sum(coin["state"] == "no outcome units" for coin in coins)
        if work["done"] + left_out + no_units <= work["total"]:
            work.update(left_out=left_out, no_units=no_units)
    if outcome and _step_report(train, "worker_farm.json", outcome.get("started_s") or started,
                                outcome.get("finished_s") or limit):
        farm = _read(train / "worker_farm.json")
        if farm.get("kind") == "outcomes" and farm.get("mode") == "local" and isinstance(farm.get("detail"), str):
            lines = outcome.setdefault("result_lines", [])
            lines.append("Local outcome processing · " + farm["detail"][:240])
            if farm["detail"].startswith("Worker desktops failed ("):
                local = os.environ.get("COMPUTERNAME") or "This PC"
                if "release" not in farm:
                    lines.append("Build exit outcomes · checking the desktop worker profile before release selection or part assignment.")
                    lines.append(f"The desktops did not take outcome work in this attempt. {local} processed the outcome work locally.")
                else:
                    lines.append("Build exit outcomes · planning or dispatching desktop parts. The receipt gives no part ID.")
                    lines.append(f"{local} handled remaining outcome work locally after the desktop error.")
                lines.append("The original error message was not saved.")
    if marks.get("download", {}).get("state") == "reused":
        marks["download"]["result_lines"] = re.findall(r"^1\. (B(?:156|312|339): [^\n]+)", primary, re.M)
    if learning := marks.get("learning round"):
        verdict = marks.get("verdict") or {}
        if learning.get("state") == "reused" and isinstance(verdict.get("summary"), str):
            learning.setdefault("summary", "Saved learning result · " + verdict["summary"])
    if replay := marks.get("replay"):
        if parity := re.search(r"parity with the old replay: ([^\n]+)", primary):
            replay.setdefault("result_lines", []).append("Primary replay parity: " + parity[1])
    for stage, pattern in (("boosters", r"^CHALLENGER [^\n]+"), ("blend", r"^B270 blend [^\n]+")):
        if stage in marks and (lines := re.findall(pattern, primary, re.M)):
            marks[stage]["result_lines"] = lines
            if stage == "boosters":
                marks[stage].setdefault("summary", f"{len(lines)} saved challenger results.")
            else:
                marks[stage].setdefault("summary", lines[0])
    if "boosters" in marks:
        notices = BOOSTER_SKIP.findall(log)
        if notices:
            marks["boosters"].setdefault("result_lines", []).extend(dict.fromkeys(notices))
    for stage in ("cow milker", "adaptive exit"):
        if stage in marks and (results := _exit_config_results(train, marks[stage], stage, started, limit)):
            marks[stage]["result_lines"] = results
    for stage, regex, unit in (
        ("cow settings", r"^Cow settings test \(B160\): ([\d,]+) variants", "variants reported"),
        ("replay", r"^   Replay: ([\d,]+) of ([\d,]+) coin-months reused, ([\d,]+) replayed", "coin-months"),
        ("bench", r"^  Bench decisions recorded: (\d+)\.", "admission decisions"),
    ):
        if match := re.search(regex, primary if stage == "replay" else log, re.M):
            found = [int(value.replace(",", "")) for value in match.groups()]
            counts(stage, found[0] + found[2] if len(found) == 3 else found[0], found[1] if len(found) == 3 else found[0], unit)
            if stage == "replay" and stage in marks:
                marks[stage]["summary"] = f"Primary replay: {found[2]:,} coin-months replayed, {found[0]:,} reused."
    if "test" in marks:
        comparisons = (marks["test"].get("detail") or {}).get("comparisons") or ()
        if marks["test"].get("state") in {"finished", "reused"}:
            counts("test", len(comparisons), len(comparisons), "comparisons reported")
    walk = marks.get("walk-forward") or {}
    report = _saved_stage_report(train, walk, "walk_forward.json")
    if isinstance(months := report.get("months"), dict) and months:
        measured = sum(isinstance(cells, dict) and bool(cells) for cells in months.values())
        counts("walk-forward", measured, len(months), "folds reported")
        models = report.get("models")
        model = models.get("lightgbm") if isinstance(models, dict) else None
        if isinstance(model, dict) and type(model.get("months_above")) is int and type(model.get("months_tested")) is int:
            walk.setdefault("summary", f"LightGBM above zero in {model['months_above']} of {model['months_tested']} folds.")
    position = marks.get("in-position") or {}
    report = _saved_stage_report(train, position, "inposition.json")
    test = report.get("test")
    if isinstance(test, dict) and all(type(test.get(key)) in (int, float) and math.isfinite(test[key])
                                      for key in ("base_mean_bps", "challenger_mean_bps", "mean_gain_bps")):
        position["result_lines"] = [f"Fixed-cost test: base {test['base_mean_bps']:+.2f}, challenger "
                                    f"{test['challenger_mean_bps']:+.2f}, difference {test['mean_gain_bps']:+.2f} bps/trade."]
    demo = marks.get("demo exits") or {}
    report = _saved_stage_report(train, demo, "demo_exits.json")
    tests = report.get("tests")
    accounts, answered, results = set(), {}, []
    for test in tests if isinstance(tests, list) else ():
        names = test.get("accounts") if isinstance(test, dict) else None
        if not isinstance(names, list):
            continue
        names = [name for name in names if isinstance(name, str) and name]
        accounts.update(names)
        result = test.get("answer")
        if names and isinstance(result, str) and result:
            answered.update(dict.fromkeys(names, result))
            explanation = test.get("why") or test.get("said")
            results.append(f"{', '.join(names)} · {result}" + (f" · {explanation}" if isinstance(explanation, str) else ""))
    if accounts:
        counts("demo exits", len(answered), len(accounts), "accounts reported")
        demo["summary"] = " · ".join(f"{number} {result.lower()}" for result, number in Counter(answered.values()).items())
        demo["result_lines"] = results
    b241 = marks.get("b241 exits") or {}
    if any(report["name"] == "b241_exits.txt" for report in b241.get("reports", ())):
        text, _ = _round_log(train / "b241_exits.txt", train, started, limit)
        results = re.findall(r"^6  EXIT, B241, paired on [^\n]+", text, re.M)
        if results:
            b241["summary"] = f"{len(results)} paired exit results · {sum('CREDIBLE POSITIVE' in line for line in results)} credible positive."
            b241["result_lines"] = results
            counts("b241 exits", len(results), len(results), "paired results reported")
    opposite = marks.get("opposite exit") or {}
    report = _saved_stage_report(train, opposite, "opposite_exit.json")
    if isinstance(variants := report.get("variants"), dict) and variants:
        results = re.findall(r"^  [\w-]+: history [^\n]+", log, re.M)
        opposite["result_lines"] = results
        counts("opposite exit", len(variants), len(variants), "variants reported")
    for stage in OUTCOME_SUCCESSORS:
        row = marks.get(stage) or {}
        begin, end = row.get("started_s"), row.get("finished_s")
        if (row.get("state") == "recorded" and _time_number(begin) and _time_number(end)
                and started <= begin < end <= limit and (row.get("summary") or row.get("result_lines"))):
            row["state"] = "finished"
    feedback = marks.get("demo feedback") or {}
    report = _saved_stage_report(train, feedback, "demo_feedback.json")
    if result := _demo_feedback_result(report):
        accounts, summary = result
        feedback["summary"] = f"Demo results beside Training · {accounts:,} accounts reported · {summary}"
        counts("demo feedback", accounts, accounts, "accounts reported")
    for stage, key in (("bootstrap", "rows"), ("evidence", "this_round")):
        row = marks.get(stage) or {}
        saved = _saved_stage_report(train, row, STEP_REPORTS[stage])
        values = saved.get(key)
        if isinstance(values, (dict, list)) and values:
            if row.get("state") == "recorded":
                row["state"] = "finished"
            if stage == "bootstrap":
                row.setdefault("summary", f"{len(values):,} chance-test results published. See the report for the trial results and risk ranges.")
    cycle = marks.get("cycle") or {}
    report = _saved_stage_report(train, cycle, "cycle.json")
    if cycle and isinstance(said := report.get("said"), str) and said:
        cycle.setdefault("summary", said[:360])
    exam = marks.get("final exam") or {}
    report = _saved_stage_report(train, exam, "final_exam.json")
    if isinstance(verdict := report.get("verdict"), str) and verdict:
        why = re.sub(PATH_DIRS, "", str(report.get("why") or ""))[:450]
        exam["summary"] = f"Final exam: {verdict}" + (f" · {why}" if why else "")
        if verdict in ("no candidate", "no exam this round"):
            exam.update(state="deferred" if report.get("waiting") or verdict == "no exam this round" else "skipped",
                        skip_reason=why or "No candidate",
                        no_work_due=report.get("queued") == 0 or verdict == "no exam this round")
            if report.get("queued") == 0:
                exam["result_lines"] = ["No exam candidates were queued."]
        if pin := re.search(r"^  Final exam: B278: today.s exam rules pinned late \([^)]+\)$", log, re.M):
            exam.setdefault("result_lines", []).append(pin[0].strip())
    checks = marks.get("checks") or {}
    check_results = list(dict.fromkeys(re.findall(r"^  (?:ok |RED) +[CU]\d+ [^\n]+", log, re.M)))
    plans = list(re.finditer(r"^  Scheduled checks queued: ([CU]\d+(?:, [CU]\d+)*)\.$", log, re.M))
    if checks and plans:
        plan = plans[-1]
        expected = set(plan[1].split(", "))
        receipts = dict(re.findall(r"^  Scheduled check ([CU]\d+) recorded: ([^\n]+)", log[plan.end():], re.M))
        observed = {check: detail for check, detail in receipts.items() if check in expected}
        counts("checks", len(observed), len(expected), "checks reported")
        check_results = [f"{check} · {detail}" for check, detail in observed.items()] + check_results
    if checks and check_results:
        checks["result_lines"] = check_results
        warnings = dict.fromkeys(re.findall(r"^  RED +([CU]\d+) ", "\n".join(check_results), re.M))
        if warnings:
            checks["summary"] = f"{', '.join(code + ' RED' for code in warnings)} (warn-only)"
    begin = checks.get("started_s")
    if checks.get("state") == "finished" and check_results and _time_number(begin):
        folder = train.parent / "checks"
        receipt = _step_report(folder, "checks.json", begin, checks.get("finished_s") or limit)
        if receipt and isinstance(saved := _read(folder / receipt["name"]).get("checks"), dict):
            at = (saved.get("C24") or {}).get("when_s") if isinstance(saved.get("C24"), dict) else None
            finished = receipt["recorded_s"]
            if _time_number(at) and begin <= at <= min(begin + 60, finished):
                codes = set(re.findall(r"^  (?:ok |RED) +([CU]\d+) ", "\n".join(check_results), re.M))
                same_run = {code: result for code, result in saved.items() if isinstance(result, dict)
                            and result.get("when_s") == at and type(result.get("ok")) is bool
                            and isinstance(result.get("name"), str) and isinstance(result.get("line"), str)}
                if same_run and same_run.keys() == codes:
                    checks.setdefault("finished_s", finished)
                    checks.setdefault("duration_s", finished - begin)
                    counts("checks", len(same_run), len(same_run), "checks reported")
                    checks["result_lines"] = [
                        f"{code} {'OK' if result['ok'] else 'RED (warn-only)'} · {result['name']}: {result['line']}"
                        for code, result in same_run.items()
                    ]
                    warnings = [f"{code} RED" for code, result in same_run.items() if not result["ok"]]
                    checks["summary"] = f"{len(same_run)} checks reported · " + (
                        f"{', '.join(warnings)} (warn-only)" if warnings else "All OK · warn-only")
    for stage in (*REUSED_RESULTS, "random entries", "blend"):
        row = marks.get(stage) or {}
        if row.get("state") == "reused" and not row.get("summary"):
            saved = _saved_stage_report(train, row, STEP_REPORTS[stage])
            _reused_source_round(row, saved, history, started)
            if row.get("saved_result_s") or any(rec.get("earlier") for rec in row.get("reports", ()) if rec["name"] == STEP_REPORTS[stage]):
                said = saved.get("said") or saved.get("summary") or _reused_result(stage, saved)
                if isinstance(said, str) and said:
                    row["summary"] = said[:360]


def _round_outline(attempt, child, done, marks, active, live):
    agent_only = attempt.get("reason") == "agent"
    steps = ("agents", "round close") if agent_only else ROUND_OUTLINE
    children = {"round close": ("checks",)} if agent_only else OUTLINE_CHILDREN
    slots = (*steps, *(name for group in children.values() for name in group))
    projected = {name: {"state": "upcoming" if live else "unknown"} for name in slots}
    if "final exam" in slots:
        projected["final exam"] = {"state": "conditional"}
    bench = done.get("bench") if isinstance(done.get("bench"), dict) else {}
    benched = bench.get("skip")
    admitted = bench.get("runs")
    if isinstance(benched, list) and "arf" in benched and "forest" in slots:
        projected["forest"] = {"state": "skipped", "skip_reason": "Benched for this round"}
    if done.get("agents") == "skipped" or not marks.get("agents"):
        projected["agents"] = {"state": "skipped", "skip_reason": "Benched"}
    cadence = attempt.get("cadence")
    tune = cadence.get("tune") if isinstance(cadence, dict) else None
    if ("tune" in steps and isinstance(tune, dict) and _time_number(tune.get("last_s"))
            and 0 < tune["last_s"] < attempt["started_s"] and not tune.get("skipped")
            and not (isinstance(admitted, list) and "tune" in admitted)):
        projected["tune"] = {"state": "skipped", "skip_reason": "Every other round"}
    if not agent_only and (child.get("outcome") in {"kept", "winner", "nothing"} or "learning round" in done):
        learning = marks.get("learning round") or {}
        projected["learning round"] = {"state": "finished" if learning.get("started_s") else "reused"}
        if learning.get("state") == "recorded":
            learning["state"] = projected["learning round"]["state"]
        for stage in children["learning round"]:
            projected[stage] = {"state": "unknown"}
    if live and active:
        for parent, substeps in children.items():
            if active in substeps or parent == "learning round" and attempt.get("step") == "learning round":
                projected[parent] = {"state": "running"}
    elif not live and marks.get("checks"):
        projected["round close"] = {"state": "finished" if marks["checks"].get("state") == "finished" else "recorded"}
    for stage in ("agents", "tune", "forest"):
        row = marks.get(stage) or {}
        if row.get("state") == "skipped":
            reason = row.get("outcome") or (row.get("admission") or {}).get("reason") or projected.get(stage, {}).get("skip_reason")
            if isinstance(reason, str) and reason:
                row["skip_reason"] = reason.rstrip(".")
    return {"steps": steps, "children": children, "rows": projected}


def _eta_work(units, unit):
    return {"units": units, "unit": unit}


ETA_UNITS = {
    "replay": "coin-months", "forecast": "quarter-hours", "cow replay": "coin-months",
    "boosters": "fits", "walk-forward": "fold fits", "fit": "fits", "test": "comparison runs",
    "download new": "coin downloads", "download daily": "coins with all dataset results recorded",
    "monthly inputs": "coins with all dataset results recorded", "download archive": "file requests resolved",
    "checks": "checks reported", "strategy search": "variants", "opposite exit": "variants reported",
    "b241 exits": "paired results reported", "demo exits": "accounts reported", "bench": "admission decisions",
}
ETA_DISPATCH = {"replay": "replay", "outcomes": "cow replay", "timesfm_forecast": "forecast",
                "booster_fit": "boosters", "walk_forward_fold": "walk-forward"}
ETA_SINGLE_PART = {"booster_fit": 2, "walk_forward_fold": 1}
ETA_REPORTS = {"adaptation", "blend", "input months", "attribution", "situation map", "loss review",
               "situation switch", "fragility", "executable view", "selector drift"}


def _primary_eta_work(primary, *, completed):
    work = {}
    if completed:
        replay = re.search(r"^ +Replay: ([\d,]+) of ([\d,]+) coin-months reused, ([\d,]+) replayed", primary, re.M)
        if replay:
            reused, total, fresh = (int(value.replace(",", "")) for value in replay.groups())
            if reused == 0 and total == fresh > 0:
                work["replay"] = _eta_work(fresh, "coin-months")
    else:
        plans = re.findall(r"^(?:B345 )?replay planned [^\n]+? (\d+) scanned, (\d+) cache hits, (\d+) misses\.", primary, re.M)
        if not plans:
            kept = re.findall(r"^Full replay \(B342\): (\d+) of (\d+) units kept from this month", primary, re.M)
            plans = [(total, done, str(int(total) - int(done))) for done, total in kept if int(done) <= int(total)]
        if plans:
            total, hits, fresh = map(int, plans[-1])
            if total == hits + fresh and fresh > 0:
                work["replay"] = _eta_work(fresh, "coin-months")
    forecast = _forecast_evidence(primary, 0) or {}
    fresh, total = forecast.get("outstanding_at_start"), forecast.get("required")
    if fresh and total and 0 < fresh <= total:
        if not completed and forecast.get("state") == "running":
            work["forecast"] = _eta_work(fresh, "quarter-hours")
        elif completed and forecast.get("state") == "completed" and fresh == total:
            work["forecast"] = _eta_work(fresh, "quarter-hours")
    return work


def _eta_stage_work(marks, primary, started, admitted):
    work = _primary_eta_work(primary, completed=False)
    for stage, row in marks.items():
        counts = row.get("progress") or {}
        if (_time_number(row.get("observed_s")) and row["observed_s"] >= started and ETA_UNITS.get(stage)
                and counts.get("unit") == ETA_UNITS[stage] and type(counts.get("total")) is int and counts["total"] > 0):
            work.setdefault(stage, _eta_work(counts["total"], counts["unit"]))
        if stage in ETA_REPORTS and (row.get("admission") or {}).get("state") == "admitted":
            work.setdefault(stage, _eta_work(1, "report runs"))
        if stage in {"fit", "test"} and (row.get("admission") or {}).get("state") == "admitted":
            work.setdefault(stage, _eta_work(1, ETA_UNITS[stage]))
    for steps in (admitted or {}).values():
        for stage in ETA_REPORTS.intersection(steps):
            work.setdefault(stage, _eta_work(1, "report runs"))
    return work


def _eta_replay_from_inputs(root, attempt, resume):
    """Count the current ranked history with the same unit planner used by the replay log."""
    frozen = resume.get("frozen_copy")
    if (resume.get("replay_plan") != "full" or not _time_number(resume.get("id")) or not isinstance(frozen, str)
            or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", frozen) or attempt.get("round_pin") != frozen):
        return None
    checkpoint = _read(root / "state" / "auto_train_round.checkpoint.json")
    ranking = checkpoint.get("outcome_rank")
    if checkpoint.get("next") != "replay" or not isinstance(ranking, dict):
        return None
    origin = ranking.get("origin")
    ranked, extras = ranking.get("ranked"), ranking.get("primary_extra")
    if (not isinstance(origin, dict) or origin.get("round_s") != resume.get("id")
            or origin.get("started_s") != attempt.get("started_s")
            or origin.get("attempt_id") != f"{attempt.get('dispatch_id')}:{attempt['started_s']}"
            or not isinstance(ranked, list) or not ranked or not isinstance(extras, list)):
        return None
    roster = ranked + extras
    if len(roster) > 400 or not all(isinstance(coin, str) and re.fullmatch(r"[A-Z0-9]{2,30}", coin) for coin in roster):
        return None
    from engine.learning import frozen_round, learning_round

    klines = frozen_round.home(root) / frozen / "data" / "klines"
    if not klines.is_dir():
        return None
    try:
        counts = learning_round.kept_said(root / "logs" / "training", klines, resume["id"], roster)
        return _primary_eta_work(counts, completed=False).get("replay")
    except (OSError, ValueError):
        return None


def _eta_machine_samples(root, start, end):
    """Work and elapsed time per accepted unit, keyed by machine role."""
    seen, samples = set(), {}
    for row in iter_attempts(root, since=start, until=end, outcome="accepted", newest=True):
        if row.get("accepted") is not True:
            continue
        begin, finish = row.get("issued_s"), row.get("ended_s")
        machine, attempt = row.get("machine"), row.get("attempt")
        kind = row.get("kind")
        if (not isinstance(kind, str) or not isinstance(machine, str) or not re.fullmatch(r"[\w.-]{1,63}", machine)
                or not isinstance(attempt, str) or attempt in seen or not _time_number(begin) or not _time_number(finish)
                or not start <= begin < finish <= end):
            continue
        stage = ETA_DISPATCH.get(kind)
        if not stage:
            continue
        seen.add(attempt)
        sample = samples.setdefault(stage, {}).setdefault(machine, [])
        if len(sample) < 24:
            # Forecast acceptance receipts can omit the number of quarter-hours. A dispatched part is still one part.
            units = row.get("units")
            unit_size = None
            if type(units) is int and units > 0:
                if kind in {"replay", "outcomes"}:
                    unit_size = units
                elif units == ETA_SINGLE_PART.get(kind):
                    unit_size = 1
            sample.append({"started_s": begin, "finished_s": finish, "seconds": finish - begin, "units": unit_size})
    return samples


@lru_cache(maxsize=64)
def _eta_round_log(path, begin, end, size, modified_ns):
    log, _ = _round_log(path, path.parent, begin, end)
    prefixes = ("GESTOPT:", "Going on after a stop;", "Stap 1 van 5:", "Stap 2 van 5:", "Stap 3 van 5:",
                "TimesFM bij ", "Verder waar het stopte:", "Replay:", "Outcome table (B164a):", "Cow table (B164a):",
                "The checks could not run", "Klaar:", "Gestopt.", "2. Naspelen:", "----- lane ")
    return "\n".join(line for line in log.splitlines() if line.lstrip().startswith(prefixes)
                     or " kwartieren nodig, " in line or "attempt stuck" in line.lower() or "round hung" in line.lower())


def _clean_eta_timings(train, history, started, replay_plan, *, collect_rates=False):
    """Keep same-attempt times from completed rounds and require full-work receipts for rates."""
    timings = {}

    def remember(stage, seconds, work, begin, end):
        baseline = {"seconds": seconds, "source_round_s": begin, **work}
        prior = timings.setdefault(stage, baseline)
        if not collect_rates or not work:
            return
        samples = prior.setdefault("samples", [])
        if len(samples) >= 5:
            return
        machines = (_eta_machine_samples(train.parents[1], begin, end).get(stage, {})
                    if stage in ETA_DISPATCH.values() else {})
        samples.append({"seconds": seconds, "source_round_s": begin, **work, "machines": machines})

    for saved in history:
        begin, end = saved["started_s"], saved["finished_s"]
        if end > started or saved.get("outcome") not in {"kept", "winner", "nothing"} or saved.get("message"):
            continue
        source = saved.get("timings_s")
        if not isinstance(source, dict):
            continue
        inputs = saved.get("learning_inputs") or {}
        compatible = isinstance(inputs, dict) and (not replay_plan or inputs.get("replay_plan") == replay_plan)
        measurement = saved.get("measurement")
        stages = measurement.get("stages") if isinstance(measurement, dict) else None
        # A legacy outer attempt can finish after an individual report fails.
        log_name = re.split(r"[\\/]", str(saved.get("log") or ""))[-1]
        log = ""
        if ROUND_LOG.fullmatch(log_name):
            path = train / log_name
            try:
                stamp = path.stat()
                log = _eta_round_log(path, begin, end, stamp.st_size, stamp.st_mtime_ns)
            except OSError:
                pass
        if re.search(r"^GESTOPT:|\b(?:attempt stuck|round hung)\b", log, re.M | re.I):
            continue
        resumed = re.search(r"^Going on after a stop; already done: ([^\n]+)", log, re.M)
        carried = set(resumed[1].strip().split(", ")) if resumed else set()
        provenance = {"source_round_s": begin}
        for stage, seconds in source.items():
            if (stage in carried or (not collect_rates and stage in timings) or stage in INNER_TIMINGS.values()
                    or not _time_number(seconds) or not 0 < seconds <= end - begin):
                continue
            measured = stages.get(stage) if isinstance(stages, dict) else None
            if isinstance(measured, dict) and measured.get("state") in {"failed", "interrupted", "paused", "skipped", "partial", "running"}:
                continue
            work = {}
            if stage == "cow replay":
                outcome = re.search(r"^Outcome table \(B164a\): (\d+) coin-months replayed, (\d+) reused,[^\n]*$", log, re.M)
                if (not outcome or int(outcome[2]) or not int(outcome[1]) or "left out" in outcome[0]
                        or not re.search(r"^Cow table \(B164a\): [\d,]+ rows\b", log, re.M)
                        or re.search(r"^Cow table \(B164a\): not written", log, re.M | re.I)):
                    continue
                work = _eta_work(int(outcome[1]), "coin-months")
            if stage == "learning round":
                primary = _primary_log(log)
                if re.search(r"^ +Verder waar het stopte:", primary, re.M):
                    continue
                work_by_step = _primary_eta_work(primary, completed=True)
                inner = inputs.get("timings_s") if isinstance(inputs, dict) else None
                if isinstance(inner, dict):
                    known = {name: inner[key] for key, name in INNER_TIMINGS.items() if _time_number(inner.get(key))
                             and 0 < inner[key] <= seconds}
                    if sum(known.values()) <= seconds + 1:
                        for name, duration in known.items():
                            if name in work_by_step:
                                remember(name, duration, work_by_step[name], begin, end)
                            elif name in {"fit", "test"} and compatible and "replay" in work_by_step:
                                remember(name, duration, _eta_work(1, ETA_UNITS[name]), begin, end)
                continue
            if isinstance(measured, dict):
                counts = measured.get("progress") or {}
                if (ETA_UNITS.get(stage) and counts.get("unit") == ETA_UNITS[stage] and type(counts.get("total")) is int
                        and counts["total"] > 0 and counts.get("done") == counts["total"]
                        and measured.get("state") == "succeeded"):
                    work = _eta_work(counts["total"], counts["unit"])
                elif stage in ETA_REPORTS and measured.get("state") == "succeeded":
                    work = _eta_work(1, "report runs")
            remember(stage, seconds, work, begin, end)
        if "round close" not in timings:
            closing = [entry[1] for entry in saved.get("steps") or () if isinstance(entry, (tuple, list)) and len(entry) == 2
                       and isinstance(entry[0], str) and entry[0].startswith(("final exam,", "checks (they only warn)"))
                       and _time_number(entry[1]) and begin <= entry[1] < end]
            if closing and not re.search(r"^The checks could not run", log, re.M):
                timings["round close"] = {"seconds": end - min(closing), **provenance}
    return timings


def _failed_round(attempt):
    # Hide failed rounds and keep paused rounds visible.
    return _attempt_outcome(attempt) in ("failed", "stopped", "deferred")


def _attempt_outcome(attempt):
    outcome = attempt.get("outcome")
    if outcome == "failed":
        message = str(attempt.get("message") or "")
        if message == "paused by you":
            return "paused"
        if re.search(r"\b(?:shutdown|stopped|stop request|interrupted)\b", message, re.I):
            return "stopped"
    return outcome


def _round_history_outcome(attempt):
    outcome = _attempt_outcome(attempt)
    return "paused" if outcome == "paused" else attempt.get("outcome")


def _recovery_mark(attempt, resume, done, timings, resumed, outcome):
    pin, round_id = resume.get("frozen_copy"), resume.get("id")
    if (not isinstance(pin, str) or not re.fullmatch(r"\d{8}-\d{6}-[a-f0-9]{8}", pin)
            or attempt.get("round_pin") != pin or not _time_number(round_id) or not isinstance(timings, dict)):
        return None
    if resumed and round_id < attempt["started_s"]:
        eligible = resumed[1].strip().split(", ")
        boundary = attempt["started_s"]
    elif outcome == "paused" and resume.get("pause_checkpoint") is True:
        eligible = done
        boundary = attempt["finished_s"]
    else:
        return None
    marks = []
    for stage in eligible:
        result, pair = done.get(stage), timings.get(stage)
        if (result is None or result is False or result == "skipped" or not isinstance(pair, list)
                or len(pair) != 2 or not all(_time_number(t) for t in pair)):
            continue
        if type(result) is int and result not in {"tune": (0, 10, 11), "final exam": (0, 12)}.get(stage, (0,)):
            continue
        if round_id <= pair[0] <= pair[1] <= boundary:
            marks.append((pair[1], stage))
    if marks:
        saved_s, stage = max(marks)
        return {"stage": stage, "saved_s": saved_s, "frozen_copy": pin}
    return None


def _round_evidence(root: Path, status: Dict[str, Any], history: list, legs: Dict[str, Any],
                    now: float) -> Optional[Dict[str, Any]]:
    """One current or last attempt, with its named step outline and bounded evidence."""
    publishing = status.get("state") == "publishing" and bool(_compass_status_id(status))
    live = (status.get("state") == "running" or publishing) and _time_number(status.get("started_s")) and not any(
        old.get("dispatch_id") == status.get("dispatch_id") and old.get("started_s") == status["started_s"]
        for old in history[:2])
    verdict = status.get("verdict") if isinstance(status.get("verdict"), dict) else {}
    finished = history[0] if history else {}
    if not live and _time_number(status.get("started_s")) and status.get("state") in {"winner", "kept", "nothing", "failed", "paused"}:
        # The state can become terminal before the next historical read; the verdict may also be from an older job.
        if (status["started_s"] > (finished.get("started_s") or 0)
                and verdict.get("outcome") == status["state"] and _time_number(verdict.get("finished_s"))
                and verdict["finished_s"] >= status["started_s"]):
            finished = {**status, **verdict, "steps": status.get("trail")}
    attempt = status if live else finished
    started, ended = attempt.get("started_s"), attempt.get("finished_s") if not live else None
    if not _time_number(started) or (not live and (not _time_number(ended) or ended < started)):
        return None
    compass_id = _compass_status_id(attempt) if live else _compass_log_id(attempt.get("log"))
    if compass_id:
        return _compass_round_evidence(attempt, compass_id, live, started, ended, now)

    resume = status.get("resume") if isinstance(status.get("resume"), dict) else {}
    same_status = status.get("started_s") == started and status.get("dispatch_id") == attempt.get("dispatch_id")
    done = resume.get("done") if same_status and isinstance(resume.get("done"), dict) else {}
    train = root / "logs" / "training"
    log_name = Path(str(attempt.get("log") or "")).name
    identity = _attempt_id(attempt, log_name)
    limit = ended if ended is not None else now
    journal = _log_activity(train, log_name, started, limit, attempt=identity, through=True)
    gaps = {"Round": journal["gap"]} if journal.get("gap") else {}
    lane_events = []
    exit_scope_unavailable = bool(journal.get("outcome_unscoped"))
    log, log_time = "", None
    if journal.get("generation") and not journal.get("gap"):
        log, log_time = _round_log(train / log_name, train, started, limit, journal["generation"])
    primary_log = _primary_log(log)
    pins = set(re.findall(r'(?m)^\s*File "[^"\n]*[\\/]round-code[\\/]'
                          r'(\d{8}-\d{6}-[a-f0-9]{8})[\\/]', primary_log))
    marks = {}

    def set_stage(stage, state=None, **facts):
        row = marks.setdefault(stage, {})
        if state is not None:
            row["state"] = state
        row.update({name: value for name, value in facts.items() if value is not None})
        return row

    def read_markers(content, stamp):
        for stage, pattern in ROUND_MARKERS.items():
            source = primary_log if stage in ("fit", "test", "verdict") and content is log else content
            found = list(pattern.finditer(source))
            if found:
                line = source[found[-1].start():].splitlines()[0][:320]
                order = (content.find(source) + found[-1].start()) if content is log else None
                set_stage(stage, "recorded", task=line, observed_s=stamp, source_kind="log", log_order=order)

    def read_report_receipts(content, stamp, source_name=log_name, lane_id=None):
        for stage, pattern in REPORT_RECEIPTS.items():
            found = re.findall(pattern, content, re.M)
            if not found:
                continue
            lines = found if stage in {"boosters", "walk-forward"} else found[-1:]
            summary = " ".join(line.replace("\n", " ").replace("massa:", "crowd rule:")
                               .replace(";", " · ") for line in lines)[:1000]
            row = set_stage(stage, summary=summary, observed_s=stamp, source_kind="log", source_file=source_name, lane=lane_id)
            if not row.get("state"):
                row["state"] = "recorded"
        if work := _booster_progress(content):
            set_stage("boosters", fit_progress=work)

    outer = attempt.get("trail") if live else attempt.get("steps")
    parallel_start = next((at for entry in reversed(outer or []) if isinstance(entry, (tuple, list)) and len(entry) == 2
                           for label, at in (entry,) if isinstance(label, str) and ROUND_MARKERS["parallel"].search(label)
                           and _time_number(at) and started <= at <= limit), None)
    search_finished = _search_checkpoint(status, parallel_start, limit)
    exit_reports = []
    agent_skip = AGENT_SKIP.search(log)
    # Live lanes are not copied into the main log until the join. Keep each lane's last reported task separate.
    for index in ("agents", *map(str, range(1, 21))) if log_name and log_time and (live or parallel_start is not None) else ():
        lane_name = f"{Path(log_name).stem}_lane-{index}.log"
        observation = _lane_activity(train, train / lane_name, index, parallel_start or started, limit, identity, through=True)
        if not observation:
            continue
        stamp = observation["log_s"]
        exit_matched = stamp is not None and parallel_start is not None and stamp >= parallel_start and (
            not live or search_finished is not None and stamp >= search_finished - 1)
        exit_scope_unavailable |= observation["outcome_unscoped"]
        for event in _journal_events(observation):
            if event["kind"] == "exit_coin" and not exit_matched and event["scope"] != "explicit":
                exit_scope_unavailable = True
                continue
            lane_events.append(event)
        if observation.get("gap"):
            gaps[f"Chain {index}"] = observation["gap"]
            continue
        lane = observation["excerpt"].decode("utf-8", errors="replace").replace("\r", "\n")
        if not lane:
            continue
        if index == "agents":
            agent_skip = AGENT_SKIP.search(lane) or agent_skip
        elif parallel_start is not None and stamp is not None and stamp >= parallel_start:
            if report := _exit_lane_report(lane, stamp, allow_legacy=exit_matched):
                exit_reports.append({**report, "lane": index})
        if parallel_start is not None and stamp >= parallel_start:
            read_report_receipts(lane, stamp, lane_name, index)
        if not live:
            continue
        read_markers(lane, stamp)
        members = ("agent", "rppo", "sac") if index == "agents" else (
            "boosters", "blend", "forest", "walk-forward", "adaptation", "random entries", "input months",
            "attribution", "situation map", "loss review", "strategy search", "situation switch", "fragility",
            "executable view", "cow replay", *OUTCOME_SUCCESSORS)
        admissions = [(match.start(), name) for name in members for match in ROUND_MARKERS[name].finditer(lane)]
        if admissions and index == "agents" and "agents" not in done:
            set_stage("agents", "running", observed_s=stamp)
        if admissions and (index == "agents" or str(status.get("step")).startswith("challengers and reports")):
            name = max(admissions)[1]
            if name not in done:
                set_stage(name, "running", observed_s=stamp, lane=index)
    if not exit_reports and parallel_start is not None and (not live or search_finished is not None):
        # A joined log has no independent lane write time, and cannot confirm current execution.
        for segment in re.split(r"^----- lane \d+ -----$", log, flags=re.M)[1:]:
            if report := _exit_lane_report(segment, None):
                exit_reports.append(report)
    read_markers(log, log_time)
    read_report_receipts(log, log_time)

    # Read a standalone download progress file only with a matching subsection and exact displayed count
    # already in the round log. This file is also used by manual downloads.
    if live and status.get("step") == "learning round" and log_time and "1. Nieuwe koersen:" not in log:
        download = _read(root / "state" / "download.json")
        measured = _work_progress(download, "file requests resolved")
        begin, updated = download.get("started_ms"), download.get("updated_ms")
        label = download.get("label")
        if measured and isinstance(label, str) and label and _time_number(begin) and _time_number(updated):
            evidence = re.findall(rf"^{re.escape(label)}:\s*\d+% \((\d+) van (\d+)\)", log, re.M)
            if (evidence and started <= begin/1000 <= updated/1000 <= log_time + 2 and log_time-updated/1000 <= 5
                    and tuple(map(int, evidence[-1])) == (measured["done"], measured["total"])):
                key = "download archive" if label == "B156 archive" else "download"
                set_stage(key, task=label, progress=measured, observed_s=updated/1000)

    last_outer = None
    for entry in outer or ():
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            continue
        label, stamp = entry
        if not isinstance(label, str) or not _time_number(stamp) or not started <= stamp <= (ended or now):
            continue
        matched = False
        for stage, pattern in ROUND_MARKERS.items():
            if pattern.search(label):
                matched = True
                set_stage(stage, task=label, started_s=stamp, observed_s=stamp, source_kind="checkpoint")
                last_outer = stage
        if not matched and _stage_id(label) and label not in marks:
            set_stage(label, "recorded", started_s=stamp, observed_s=stamp, source_kind="checkpoint")
    legacy_timings = status.get("timings") if same_status else attempt.get("timings_s")
    for stage, timing in legacy_timings.items() if isinstance(legacy_timings, dict) else ():
        if (isinstance(timing, list) and len(timing) == 2 and all(_time_number(t) for t in timing)
                and 0 <= timing[0] <= timing[1] <= limit):
            current = started <= timing[0]
            if current or timing[1] <= started and (stage in done or not live and stage in marks):
                set_stage(stage, marks.get(stage, {}).get("state") or ("recorded" if current else "reused"),
                          started_s=timing[0], finished_s=timing[1], duration_s=timing[1]-timing[0])
        elif not live and _time_number(timing) and 0 <= timing <= ended-started:
            set_stage(stage, marks.get(stage, {}).get("state") or "recorded", duration_s=timing)
    for stage, result in done.items():
        if stage == "learning round":
            continue
        row = marks.get(stage, {})
        if result == "skipped":
            state = "skipped"
        elif result is False or type(result) is int and result not in {
            "tune": (0, 10, 11), "final exam": (0, 12),
        }.get(stage, (0,)):
            state = "failed"
        elif stage == "final exam" and type(result) is int and result == 0:
            state = "resolved"
        elif (not row and stage != "bench") or row.get("state") == "reused":
            state = "reused"
        else:
            state = "finished" if result is True or type(result) is int else "recorded"
        outcome = ({10: "Won the tuning comparison", 11: "Champion kept", 12: "Candidate promoted"}.get(result)
                   if state == "finished" and type(result) is int else None)
        set_stage(stage, state, outcome=outcome, result_summary=outcome)
        if stage == "final exam" and type(result) is int and result == 12:
            set_stage("promotion", "finished", outcome="Candidate promoted",
                      observed_s=row.get("finished_s"), source_kind="checkpoint", result_summary="Candidate promoted")
    resumed = re.match(r"^ already done: ([^\n]*)", primary_log)
    if resumed:
        for stage in resumed[1].strip().split(", "):
            if stage in ROUND_OUTLINE and stage not in done and stage not in marks:
                if stage == "agents":
                    set_stage(stage, "skipped", skip_reason="Benched")
                else:
                    set_stage(stage, "reused")
            timing = legacy_timings.get(stage) if isinstance(legacy_timings, dict) else None
            if (marks.get(stage, {}).get("state") == "reused" and isinstance(timing, list) and len(timing) == 2
                    and all(_time_number(t) for t in timing) and 0 < timing[0] <= timing[1] < started):
                set_stage(stage, started_s=timing[0], finished_s=timing[1], duration_s=timing[1]-timing[0])

    child, child_stamp = {}, None
    if live and status.get("step") == "learning round" and "learning round" not in done:
        child_path = root / "state" / "auto_train_round.json"
        linked = next((stamp for label, stamp in reversed(status.get("trail") or [])
                       if label == "learning round" and _time_number(stamp)), started)
        try:
            stamp = child_path.stat().st_mtime
            if linked <= stamp <= now + 2:
                candidate = _read(child_path)
                if child_path.stat().st_mtime == stamp:
                    child, child_stamp = candidate, stamp
        except OSError:
            pass
    elif isinstance(done.get("learning round"), dict):
        child = done["learning round"].get("got") or {}
    if not isinstance(child, dict):
        child = {}
    learning_name = re.split(r"[\\/]", str(child.get("report") or attempt.get("report") or ""))[-1]
    learning_report = (_step_report(train, learning_name, started, limit, earlier=True)
                       if re.fullmatch(r"leerronde_[\w.-]+\.txt", learning_name) else None)
    model_log, model_start, model_source = primary_log, started, log_name
    if learning_report and not ROUND_MARKERS["fit"].search(primary_log):
        saved, stamp = _round_log(train / learning_name, train, learning_report["recorded_s"], limit)
        if saved and stamp is not None:
            model_log, model_start, model_source = saved, stamp, learning_name
            if made := re.search(r"^LEERRONDE, gemaakt op (\d{4}-\d\d-\d\d \d\d:\d\d)$", saved, re.M):
                try:
                    model_start = time.mktime(time.strptime(made[1], "%Y-%m-%d %H:%M"))
                except (ValueError, OverflowError, OSError):
                    pass
            if model_start < started or resumed and "learning round" in resumed[1].split(", "):
                learning_report.update(earlier=True, recorded_s=model_start)

    learning_inputs = attempt.get("learning_inputs")
    learning_inputs = learning_inputs if isinstance(learning_inputs, dict) else {}
    inner = child.get("timings_s") or learning_inputs.get("timings_s") or {}
    for key, duration in inner.items() if isinstance(inner, dict) else ():
        stage = INNER_TIMINGS.get(key)
        if stage and _time_number(duration) and duration >= 0:
            set_stage(stage, duration_s=duration)
            if (stage in {"replay", "forecast"} and not marks[stage].get("state") and (
                    child.get("outcome") in {"kept", "winner", "nothing"} or bool(learning_report and learning_report["earlier"]))):
                set_stage(stage, "reused", summary="Timing carried forward from the saved learning checkpoint.")
    for stage, failure in CLOSING_ERRORS.items():
        if failure in log:
            set_stage(stage, "failed", outcome=failure, summary=failure, observed_s=log_time)

    mid = child.get("step") if isinstance(child.get("step"), str) else ""
    inner_order = ["download", "replay", "forecast", "fit", "test", "verdict"]
    latest_inner = next((n for n in inner_order if ROUND_MARKERS[n].search(mid)), None)
    if child.get("outcome") in {"kept", "winner", "nothing"}:
        set_stage("verdict", "finished", outcome=child["outcome"], observed_s=child_stamp)
    for stage in ("download", "fit", "test", "verdict"):
        row = marks.get(stage, {})
        if stage == "verdict" and str(row.get("task", "")).startswith("UITSLAG:"):
            set_stage(stage, "finished", outcome=row["task"].removeprefix("UITSLAG: "))
        elif stage in ("download", "fit", "test") and row.get("duration_s") is not None and (
                child.get("outcome") in {"kept", "winner", "nothing"}
                or latest_inner and inner_order.index(latest_inner) > inner_order.index(stage)):
            set_stage(stage, "finished")
    archive_counts = list(re.finditer(r"^B156 archive:\s*\d+% \((\d+) van (\d+)\)", log, re.M))
    if archive_counts:
        completed, planned = map(int, archive_counts[-1].groups())
        counts = _work_progress({"done": completed, "total": planned}, "file requests resolved")
        set_stage("download archive", progress=counts, observed_s=log_time)
    candles = re.search(r"^1\. Nieuwe koersen: (.*?)(?:t/m (\d{4}-\d{2})\.|$)", model_log, re.M)
    if candles:
        summary = "No new monthly candles" if "geen nieuwe maand" in candles[1] else "Candle input refresh recorded"
        if candles[2]:
            summary += f" · latest month {candles[2]}"
        set_stage("download", "finished", summary=summary, observed_s=model_start if model_source != log_name else log_time,
                  source_file=model_source)
    cap = re.search(r"^B311:.*?(\d+) of (\d+) files wait for the next run", log, re.M)
    if cap:
        deferred, requested = map(int, cap.groups())
        if 0 < deferred <= requested:
            explanation = f"Archive cap reached. {deferred:,} of {requested:,} file requests wait for the next run."
            work = _work_progress({"done": requested - deferred, "total": requested}, "file requests not deferred")
            set_stage("download archive", "deferred", observed_s=log_time, summary=explanation, outcome=explanation, progress=work)
    if model_log:
        for stage, report in _model_phases(model_log, train, model_start, limit, model_source).items():
            set_stage(stage, **report)
    manifest_names = re.findall(rf"^   Manifest: ({MANIFEST_NAME})\.", primary_log, re.M)
    if manifest_names:
        name, _ = manifest_names[-1]
        table = marks.get("fit", {}).get("detail", {}).get("table") or Path(str(child.get("table") or "")).name
        detail = _input_manifest(train, name, table, started, limit)
        summary = "Training input manifest saved" if detail else "The log names a manifest. Matching saved details are unavailable."
        set_stage("manifest", "finished", summary=summary, detail=detail or {"report": name}, source_file=log_name)
    daily = re.search(r"^1\. B312: the replay also reads (\d{4}-\d\d)'s whole UTC days: (\d+) coins, up to day (\d+)\.", log, re.M)
    if daily:
        set_stage("download daily", summary=f"Replay includes whole UTC days through {daily[1]}-{int(daily[3]):02} for {int(daily[2]):,} coins.")
    interest = re.search(r"^1\. B339: open-interest \(metrics\) back-fill: (\d+) coins finished this round, (\d+) wait for a later round, (\d+) have no metrics history at Binance", log, re.M)
    if interest:
        complete, pending, no_history = map(int, interest.groups())
        work = _work_progress({"done": complete + no_history, "total": complete + pending + no_history}, "coin histories resolved")
        set_stage("download interest", "deferred" if pending else "finished",
                  summary=f"Open interest: {complete:,} coins finished, {pending:,} deferred, {no_history:,} without Binance metrics history.",
                  progress=work)
    parquet = re.search(r"^  Parquet copy: ([\w.-]+\.parquet)\s*$", log, re.M)
    if parquet:
        set_stage("parquet", "finished", summary="Parquet copy saved", detail={"table": parquet[1]})
    for stage in ("download daily", "download archive", "download interest", "parquet"):
        row = marks.get(stage, {})
        line = str(row.get("task", ""))
        if any(s in line.lower() for s in ("testing the existing fit", "no parquet copy")):
            set_stage(stage, "reused" if stage == "fit" else "skipped", outcome=line)
        elif any(s in line.lower() for s in ("too few rows", "did not run", "nothing fetched", "not downloaded")):
            set_stage(stage, "skipped", outcome=line)
        elif stage == "parquet" and "Parquet copy:" in line:
            set_stage(stage, "finished", outcome=line)

    replay = (legs.get("replay") or (legs.get("inner") if (legs.get("inner") or {}).get("what") == "coins"
                                     and legs.get("step") == "replay" else None)) if live else None
    forecast = legs.get("forecast") if live else None
    if journal.get("gap"):
        replay = forecast = None
    if log_time and (not replay or not forecast):
        details = _replay_coins(train, started, log_name, "auto_bodem", False, until=ended or now) or {}
        saved_forecast = details.pop("forecast", None)
        replay = replay or details
        forecast = forecast or saved_forecast
    if replay:
        set_stage("replay", detail=replay, observed_s=replay.get("log_updated_s"), source_kind="log",
                  progress=_work_progress(replay, "coins", rate=True))
        if replay.get("parity"):
            parity = replay["parity"]
            checked = sum(row["result"] != "pending" for row in parity)
            set_stage("parity", detail={"parity": parity}, observed_s=replay.get("log_updated_s"))
            if replay.get("parity_plan"):
                set_stage("parity", progress={"done": checked, "total": len(parity), "unit": "samples checked"})
            if any(row["result"] == "different" for row in parity):
                set_stage("parity", "failed", summary="Parity differed. Replay required a fallback pass.")
            elif replay.get("parity_plan") and checked == len(parity):
                set_stage("parity", "finished", summary="All planned parity samples matched.")
        if replay.get("rule_report"):
            set_stage("replay", "finished")
            set_stage("replay table", "finished", detail=replay, observed_s=replay.get("log_updated_s"), source_kind="log")
            set_stage("rule report", "finished", summary="Rule-test report saved", source_file=replay["rule_report"],
                      observed_s=replay.get("log_updated_s"), source_kind="log")
            if replay.get("coverage_rows") is not None:
                set_stage("replay coverage", "finished", summary=f"{replay['coverage_rows']:,} coverage rows recorded",
                          observed_s=replay.get("log_updated_s"), source_kind="log")
        elif replay.get("table"):
            set_stage("replay table", "recorded", detail=replay, observed_s=replay.get("log_updated_s"))
    reused = re.search(rf"^Al nagespeeld met deze code en deze koersen: ({MODEL_TABLE}); niet opnieuw\.", primary_log, re.M)
    if reused and not REPLAY_BEGIN.search(primary_log):
        row = set_stage("replay", "reused", summary="A matching saved replay table was reused.",
                        detail={"table": reused[1]}, observed_s=log_time, source_kind="log", source_file=log_name)
        row.pop("progress", None)
    if forecast:
        if forecast.get("state") == "running" and (mid.startswith(("3 of 5", "4 of 5", "5 of 5"))
                or child.get("outcome") is not None or not live):
            forecast = {**forecast, "state": "superseded"}
            forecast.pop("checkpoint_mismatch", None)
        state = {"completed": "finished", "skipped": "skipped", "failed": "failed",
                 "interrupted": "stopped", "superseded": "recorded"}.get(forecast.get("state"), "recorded")
        set_stage("forecast", state, detail=forecast, observed_s=forecast.get("log_updated_s"), source_kind="log",
                  progress=_work_progress(forecast, "quarter-hour slots processed", rate=True))

    saved_lane = status.get("progress")
    legacy_chains = None
    if live and last_outer == "parallel" and isinstance(saved_lane, dict):
        legacy_chains = _work_progress({"done": saved_lane.get("done"), "total": saved_lane.get("planned")}, "chains resolved")
        if legacy_chains:
            set_stage("parallel", progress=legacy_chains)
    # The outcome table and rule replay have different workloads. Do not copy the latter's coin denominator.
    outcome_focus = None
    sequential = live and ROUND_MARKERS["cow replay"].match(str(status.get("step") or ""))
    if not exit_reports and primary_log:
        openings = list(ROUND_MARKERS["cow replay"].finditer(primary_log))
        first_step = next((entry[0] for entry in outer or () if isinstance(entry, (tuple, list)) and len(entry) == 2
                           and isinstance(entry[0], str) and entry[0] != "starting"), "")
        resumed_outcomes = (ROUND_MARKERS["cow replay"].match(first_step) or sequential and "strategy search" in done)
        if openings:
            line_end = primary_log.find("\n", openings[-1].end())
            tail = primary_log[line_end + 1:] if line_end >= 0 else ""
        elif resumed_outcomes and primary_log.startswith(" already done:"):
            tail = primary_log.partition("\n")[2]
        else:
            tail = ""
        if tail and (report := _exit_log_report(tail, log_time, explicit=True)):
            exit_reports.append(report)
    if len(exit_reports) == 1:
        observation = exit_reports[0]
        stamp = observation["observed_s"]
        next_stage = observation["next_stage"]
        result = done.get("cow replay")
        state = ("failed" if result is False or observation.get("state") == "failed" else "finished" if result is True
                 else observation.get("state", "recorded"))
        in_lane = live and stamp is not None and last_outer == "parallel" and str(status.get("step") or "").startswith("challengers and reports (")
        if in_lane and next_stage and next_stage not in done:
            outcome_focus = next_stage
            set_stage(next_stage, "running", observed_s=stamp, source_kind="log", lane=observation.get("lane"))
        elif (in_lane or sequential) and "cow replay" not in done and not next_stage and not observation.get("outcome"):
            state, outcome_focus = "running", "cow replay"
        set_stage("cow replay", state, detail=observation.get("detail"), outcome=observation.get("outcome"), summary=observation.get("outcome"),
                  task="Build the outcome table for exit variants", observed_s=stamp, source_kind="log", lane=observation.get("lane"),
                  source_file=f"{Path(log_name).stem}_lane-{observation['lane']}.log" if observation.get("lane") and stamp else log_name,
                  progress=observation.get("progress"), outcome_progress_dir=observation.get("outcome_progress_dir"))

    active = None
    if live:
        if status.get("step") == "learning round":
            active = latest_inner if not child.get("outcome") else None
            log_later = next((stage for stage in reversed(inner_order) if stage not in ("forecast", "replay", "download")
                              and ROUND_MARKERS[stage].search(primary_log)), None)
            if active and log_later and inner_order.index(log_later) > inner_order.index(active):
                active = log_later
            if active in (None, "replay") and forecast and forecast.get("state") == "running" and not forecast.get("next_step"):
                if active == "replay":
                    forecast["checkpoint_mismatch"] = True
                active = "forecast"
            if active == "download":
                substep = next((name for name in ("download interest", "download archive")
                                if marks.get(name, {}).get("state") == "recorded"), None)
                if substep == "download archive" and not marks.get("download interest"):
                    active = substep
            if active == "replay" and marks.get("parity", {}).get("state") == "recorded":
                active = "parity"
            elif active == "replay" and marks.get("replay table", {}).get("state") == "recorded":
                active = "replay table"
            if active == "replay" and forecast and forecast.get("state") in {"completed", "skipped", "failed", "interrupted"}:
                active = None
            if child.get("outcome") == "failed":
                failure = forecast and forecast.get("state") == "failed"
                failed_step = "forecast" if failure else log_later or next(
                    (n for n in ("replay", "download") if n in marks), None)
                if failed_step:
                    set_stage(failed_step, "failed", outcome=child.get("message"), observed_s=child_stamp)
        elif status.get("step") != "starting":
            active = outcome_focus or last_outer
        if active and marks.get(active, {}).get("state") in {"finished", "reused", "skipped", "failed", "stopped"}:
            active = None
        if active and active != outcome_focus:
            set_stage(active, "running", observed_s=max(t for t in (child_stamp, log_time, marks.get(active, {}).get("started_s"), started)
                                                       if t is not None))
    else:
        actual = attempt.get("outcome")
        if actual == "failed":
            # Use explicit failure context only. A parent record alone cannot prove which parallel child stopped.
            named = next((n for n in ("forecast", "fit", "test", "replay", "download", "final exam", "checks")
                          if marks.get(n, {}).get("state") == "failed"), None)
            if named:
                set_stage(named, outcome=attempt.get("message") or marks[named].get("outcome"))
        if actual == "nothing" and "Niets nieuws te leren:" in log:
            set_stage("fit", "skipped", outcome="The round recorded no new inputs to learn from.", observed_s=log_time)

    parent, inner_measurement = _measurements(attempt, child, log_name, started, ended or now)
    admitted = _research_plan(parent)
    if admitted is not None:
        width = parent.get("lane_width")
        set_stage("parallel", admitted_chains=len(admitted), lane_width=width if type(width) is int and width > 0 else None)
    outer_active = _merge_measured_stages(marks, parent, live, started, ended or now)
    inner_active = _merge_measured_stages(marks, inner_measurement, live and not child.get("outcome")
                                         and status.get("step") == "learning round", started, ended or now)
    plan_scopes = (_merge_stage_graph(marks, parent, live) +
                   _merge_stage_graph(marks, inner_measurement, live and status.get("step") == "learning round"))
    if live:
        if active and marks.get(active, {}).get("state") != "running":
            active = None
        if outer_active not in (None, "parallel") and (active in (None, "parallel") or active == outcome_focus
                and (marks[outer_active].get("observed_s") or 0) >= (marks[active].get("observed_s") or 0)):
            active = outer_active
        active = inner_active or active or outer_active
        for lane, steps in (admitted or {}).items():
            lane_receipt = parent["stages"].get(f"lane {lane}")
            if isinstance(lane_receipt, dict) and lane_receipt.get("state") in {"succeeded", "resolved", "failed", "paused", "interrupted"}:
                continue
            for index, name in enumerate(steps):
                if name not in marks:
                    set_stage(name, "waiting", planned=True, parent="parallel", lane=lane, after=steps[index - 1] if index else None,
                              lane_order=index, source_kind="admission")
                else:
                    set_stage(name, lane_order=index)

    agent_stage = marks.get("agents", {})
    if agent_skip and agent_stage.get("state") not in {"running", "finished"}:
        set_stage("agents", "skipped", outcome=agent_skip[1].strip())
    if TUNE_CADENCE_SKIP.search(primary_log):
        set_stage("tune", "skipped", skip_reason="Every other round", source_file=log_name)
    agents_admitted = any(
        marks.get(name, {}).get("state") in {"running", "waiting", "finished", "failed", "paused", "recorded", "reused"}
        for name in ("agent", "rppo", "sac"))
    agents_not_admitted = marks.get("agents", {}).get("state") == "skipped" and not agents_admitted
    if live and legacy_chains and marks["parallel"].get("progress") == legacy_chains:
        # Old finally blocks can count the agent lane as one of the research chains.
        marks["parallel"]["legacy_progress_unverified"] = True

    admission = done.get("bench")
    if admission is None and same_status and not live and "bench" in marks:
        admission = _bench_roster(root, marks["bench"], history, attempt, limit)
    if isinstance(admission, dict):
        labels = {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "Linear baseline",
                  "lgbw": "Recent-weighted LightGBM", "lgbr": "LightGBM with real trades", "arf": "Adaptive Random Forest",
                  "tune": "Optuna", "ppo": "PPO", "rppo": "Recurrent PPO", "sac": "SAC"}
        for key, title in (("skip", "Benched"), ("runs", "Admitted for this round")):
            models = admission.get(key)
            if isinstance(models, list):
                known = [labels[k] for k in models if isinstance(k, str) and k in labels]
                if known:
                    set_stage("bench", "recorded", summary="Challenger admission was checked for this attempt.",
                              **{key+"_models": f"{title} · " + ", ".join(known)})
    _research_status(marks, parent, admitted, done, started, active)
    _download_stages(marks, journal, live)
    outcome_row = marks.get("cow replay") or {}
    if live and active == "cow replay" and not journal.get("gap") and not gaps.get(f"Chain {outcome_row.get('lane')}"):
        if observed := _outcome_publications(train, outcome_row.get("detail") or {}, now):
            outcome_row["outcome_publications"] = observed

    attempt_outcome = _attempt_outcome(attempt)
    if not live and attempt_outcome in {"stopped", "paused"} and last_outer and marks.get(last_outer, {}).get("state") in (None, "recorded"):
        set_stage(last_outer, attempt_outcome, outcome=attempt.get("message"), observed_s=ended)
    if journal.get("coins") or journal.get("gap"):
        row = marks.setdefault("replay", {"state": "recorded"})
        row["coin_history"] = _coin_history(journal)
        row.setdefault("source_file", log_name)
    joined = _joined_activity(journal, train, log_name, identity, gaps)
    receipt_positions = {}
    measurements = _measurement_activity(marks, (parent, inner_measurement), started, limit, gaps, positions=receipt_positions)
    events = {event["id"]: event for event in (*joined, *lane_events, *measurements)}
    outcomes = [event for event in events.values() if event["kind"] == "exit_coin"]
    if outcomes or exit_scope_unavailable and "cow replay" in marks:
        row = marks.setdefault("cow replay", {"state": "recorded"})
        row["exit_history"] = {"events": outcomes, "scope_unavailable": exit_scope_unavailable}
    if learning_report and learning_report["earlier"]:
        origin = learning_report["recorded_s"]
        for stage in ("learning round", "download", "replay", "forecast", "fit", "test", "verdict"):
            row = marks.get(stage)
            if row and row.get("state") in {"finished", "reused", "recorded"}:
                set_stage(stage, "reused", observed_s=origin)
        for stage in ("boosters", "blend"):
            if marks.get(stage, {}).get("state") == "reused":
                marks[stage].setdefault("reports", []).append(learning_report)
    if resumed and "bench" in resumed[1].split(", ") and "bench" in marks:
        set_stage("bench", "reused", summary="Challenger admission was carried forward from the saved checkpoint.")
    if forest_skip := re.search(r"^Adaptive Random Forest sits out: ([^\n]+)", log, re.M):
        if (marks.get("forest") or {}).get("state") in {None, "recorded", "skipped"}:
            set_stage("forest", "skipped", skip_reason=forest_skip[1], source_file=log_name)
    forest = marks.get("forest") or {}
    if forest.get("state") == "skipped" and _time_number(forest.get("finished_s")) and forest["finished_s"] < started:
        forest["earlier_timing"] = {key: forest.pop(key) for key in ("started_s", "finished_s", "duration_s") if key in forest}
    if (marks.get("cow replay") or {}).get("state") == "failed" and (
            done.get("cow replay") is False or "The outcome table did not finish" in log) and (
            not live or "final exam" in marks or "checks" in marks):
        for stage in ("strategy selector", "selector drift", "factorial"):
            if stage not in done and (marks.get(stage) or {}).get("state") in {None, "blocked", "waiting", "skipped"}:
                set_stage(stage, "skipped", skip_reason="The outcome table did not finish", source_file=log_name)
    for stage in ("bootstrap", "demo feedback", "evidence", "experience", "cycle"):
        if stage not in marks and _step_report(train, STEP_REPORTS[stage], started, limit):
            set_stage(stage, "finished")
    if not live and attempt_outcome in {"kept", "winner", "nothing"} and "checks" in marks and not CLOSING_ERRORS["checks"] in log:
        set_stage("checks", "finished", summary="Scheduled checks finished", source_file=log_name)
    for stage, pattern in (
            ("experience", r"^Shared experience: [^\n]+"),
            ("model register", r"^([\d,]+ models); written to [^\n]+register\.json$"),
            ("ledger", r"^(Learning ledger: [^\n]+?)(?: [A-Z]:[\\/]|$)"),
            ("prune", r"^Dry run: nothing was deleted or moved\.$"),
    ):
        if receipt := re.search(pattern, primary_log, re.M):
            if marks.get(stage, {}).get("state") != "failed":
                set_stage(stage, "finished", summary=receipt[1] if receipt.lastindex else receipt[0], source_file=log_name)
    closing_starts = [marks.get(key, {}).get("started_s") for key in ("final exam", "bootstrap", "checks")]
    closing_start = min((stamp for stamp in closing_starts if _time_number(stamp) and started <= stamp <= limit), default=None)
    if closing_start is not None:
        verdict_label = {"kept": "Champion kept", "winner": "Winner recorded", "nothing": "No new verdict"}.get(attempt_outcome)
        set_stage("round close", "finished" if not live and verdict_label else None,
                  started_s=closing_start, finished_s=ended, duration_s=ended-closing_start if ended else None,
                  summary=verdict_label if not live else "Closing checks and reports for this round.", source_file=log_name)
    _step_reports(train, marks, started, limit, learning_report, log_name if log_time else None)
    _stage_details(train, marks, primary_log, model_log, started, limit, not gaps and journal.get("cursor", 0) <= 256 * 1024, history)
    _findings_for_steps(train, marks, started, limit, learning_report)
    if counts := (marks.get("boosters") or {}).pop("fit_progress", None):
        marks["boosters"]["progress"] = counts
    if isinstance(admission, dict):
        decisions = {model for key in ("skip", "runs") if isinstance(admission.get(key), list)
                     for model in admission[key] if isinstance(model, str)}
        if decisions:
            marks.setdefault("bench", {"state": "recorded"}).setdefault(
                "progress", {"done": len(decisions), "total": len(decisions), "unit": "admission decisions"})
    outline = _round_outline(attempt, child, done, marks, active, live)
    series = _round_attempt_series(root, attempt, history, learning_report, marks, live)
    _earlier_fit_and_forecast(train, marks, series, history, attempt)
    eta_history = _clean_eta_timings(train, history, started, resume.get("replay_plan"), collect_rates=True) if live else {}
    eta_work = _eta_stage_work(marks, primary_log, started, admitted) if live else {}
    if live and active == "replay" and "replay" not in eta_work:
        if replay_work := _eta_replay_from_inputs(root, attempt, resume):
            eta_work["replay"] = replay_work
    recovery = _recovery_mark({**attempt, "round_pin": status.get("round_pin")}, resume, done, legacy_timings,
                              resumed if live else None, attempt_outcome) if same_status else None
    return {"id": identity, "dispatch_id": attempt.get("dispatch_id"),
            "state": "running" if live else "last", "active": active, "started_s": started, "finished_s": ended,
            "recovery": recovery,
            **series,
            "source_s": max([started, *(x for x in (child_stamp, log_time, ended, parent.get("source_s"),
                                                     inner_measurement.get("source_s")) if _time_number(x))]),
            "outcome": attempt_outcome, "reason": attempt.get("reason"),
            "local_host": os.environ.get("COMPUTERNAME"),
            "logged_round_pin": next(iter(pins)) if len(pins) == 1 else None,
            "message": attempt.get("message") or (child.get("message") if child.get("outcome") == "failed" else None),
            "replay_plan": resume.get("replay_plan") if live else learning_inputs.get("replay_plan"),
            "stages": marks, "step_outline": outline,
            "eta_history": eta_history, "eta_work": eta_work,
            "eta_chains": list((admitted or {}).values()),
            "eta_lanes": (marks.get("parallel") or {}).get("lane_width"),
            "eta_agents_beside": admitted is not None and parent["plan"].get("agent_parallel") is True,
            "eta_machine_samples": _eta_machine_samples(root, started, now) if live else {},
            "agents_admitted": agents_admitted, "agents_not_admitted": agents_not_admitted,
            "plan_scope": "research" if admitted is not None else None, "plan_scopes": plan_scopes,
            "activity": list(events.values()), "activity_gaps": gaps,
            "activity_cursor": journal.get("cursor", 0), "receipt_cursors": receipt_positions,
            "activity_omitted": journal.get("omitted_events", 0)}


def _work_progress(counts: Dict[str, Any], unit: str, *, rate: bool = False) -> Optional[Dict[str, Any]]:
    done, total = counts.get("done"), counts.get("total")
    if type(done) is int and type(total) is int and 0 <= done <= total and total > 0:
        return {"done": done, "total": total, "unit": unit, "rate": rate}
    return None


def _compass_log_id(value):
    match = COMPASS_LOG.fullmatch(re.split(r"[/\\]", value)[-1]) if isinstance(value, str) else None
    return match[1] if match else None


def _compass_object(value):
    return value if isinstance(value, dict) else {}


def _compass_status_id(status):
    current = _compass_object(status.get("resume")).get("compass_id")
    if isinstance(current, str) and COMPASS_ID.fullmatch(current):
        return current
    return None if _retired(status) else _compass_log_id(status.get("log"))


def current_training(root):
    """The authoritative checkpoint and whether its writer belongs to the current attempt."""
    import runlock
    from engine.learning.auto_train import lock_file

    try:
        status = read_summary(root / "state" / "auto_train.json")
        lock = lock_file(root)
        active = (status.get("state") in ("running", "publishing") and _time_number(status.get("started_s"))
                  and lock.exists() and runlock.is_locked(lock))
        measure = _compass_object(status.get("measurement"))
        if active and (measure or status.get("dispatch_id")):
            active = (measure.get("started_s") == status["started_s"]
                      and measure.get("dispatch_id") == status.get("dispatch_id"))
            if active and status.get("dispatch_id"):
                from engine.learning.scheduler import _round_status_matches

                job = read_job(root, status["dispatch_id"]) or {}
                active = (job.get("state") == "running" and
                          _round_status_matches(status["dispatch_id"], job.get("attempts"), status))
        return status, bool(active)
    except (OSError, ValueError, TypeError, SQLiteError):
        return None, False


def _retired(status):
    # A deferred round that waits keeps its resume; a retired one lost it, and only its log still names it.
    return status.get("state") == "deferred" and not status.get("resume")


def _compass_round_evidence(attempt, compass_id, live, started, ended, now):
    limit = now if live else ended
    name = f"auto_train_{compass_id}.log"
    parent, inner = _measurements(attempt, {}, name, started, limit)
    marks, gaps, positions = {}, {}, {}
    _merge_measured_stages(marks, parent, live, started, limit)
    active = attempt.get("step") if live else None
    publishing = live and attempt.get("state") == "publishing"
    for row in attempt.get("trail" if live else "steps") or ():
        if (isinstance(row, list) and len(row) == 2 and _stage_id(row[0])
                and _time_number(row[1]) and started <= row[1] <= limit):
            marks.setdefault(row[0], {"state": "recorded", "started_s": row[1], "source_kind": "checkpoint"})
    if _stage_id(active):
        marks.setdefault(active, {"state": "running", "started_s": parent.get("source_s", started),
                                  "source_kind": "checkpoint"})["state"] = "running"
    return {"id": _attempt_id(attempt, name), "compass_id": compass_id, "dispatch_id": attempt.get("dispatch_id"),
            "state": "publishing" if publishing else "running" if live else "last", "active": active,
            "started_s": started, "finished_s": ended, "source_s": max(started, parent.get("source_s", 0), ended or 0),
            "outcome": _attempt_outcome(attempt), "reason": attempt.get("reason"), "message": attempt.get("message"),
            "stages": marks, "activity": _measurement_activity(marks, (parent, inner), started, limit, gaps,
                                                                  positions=positions),
            "activity_gaps": gaps, "receipt_cursors": positions}


def _compass_fields(value, *names):
    """Project display scalars only, keeping bulky validation and model artefacts off the wire."""
    value = _compass_object(value)
    out = {}
    for name in names:
        item = value.get(name)
        if isinstance(item, str):
            out[name[:100]] = item[:1000]
        elif type(item) in (int, float) and -1e20 < item < 1e20:
            out[name[:100]] = item
        elif type(item) is bool:
            out[name[:100]] = item
    return out


def _compass_scalars(value):
    return _compass_fields(value, *islice(_compass_object(value), 24))


def _compass_list(value):
    return value if isinstance(value, list) else []


def _compass_receipt(path, limit=4096, *, checksum=None):
    """Read an ordinary, in-place receipt through a fixed name and reject torn or replaced files."""
    before = path.lstat()
    if path.resolve(strict=True) != path or not stat.S_ISREG(before.st_mode) or before.st_size > limit:
        raise ValueError("unsafe Compass receipt")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if not os.path.samestat(before, opened) or opened.st_nlink != 1 or path.resolve(strict=True) != path:
            raise ValueError("replaced Compass receipt")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())
    if (len(raw) > limit or len(raw) != before.st_size or before.st_mtime_ns != after.st_mtime_ns
            or (checksum is not None and hashlib.sha256(raw).hexdigest() != checksum)):
        raise ValueError("Compass receipt did not match")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("invalid Compass receipt")
    return data


def _compass_performance(perf):
    totals = ("trades", "net_bps", "drawdown_bps")
    return {**_compass_fields(perf, "verdict", "opportunities", "pending_model_outcomes", "pending_reference_outcomes"),
            **{arm: _compass_fields(perf.get(arm), *totals) for arm in ("model", "fixed_reference")},
            "paired": _compass_fields(perf.get("paired_net_delta_bps"), "n", "blocks", "low", "high"),
            "halves": [_compass_fields(half, "ahead_bps", "weeks") for half in perf.get("halves") or ()],
            "by_market": [{"market": name[:100], **_compass_fields(scores, "seen", *totals)}
                          for name, scores in islice(_compass_object(perf.get("by_market")).items(), 24)]}


def _compass_count(value):
    return type(value) is int and 0 <= value < 10**12


def _compass_evaluation(report):
    fields = ("start_ms", "stop_ms", "opportunities", "settled_model", "settled_reference",
              "paired_blocks", "minimum_blocks")
    context = _compass_fields(report.get("evaluation_context"), *fields)
    if (all(_compass_count(context.get(k)) for k in fields[2:]) and context["minimum_blocks"] > 0
            and all(type(context.get(k)) is int for k in fields[:2])
            and 0 < context["start_ms"] < context["stop_ms"] <= report["data_cutoff_ms"]):
        return context


def _compass_followup(folder, report, reports):
    """Match the producer's fixed receipt and join its snapshots to visible frozen rounds."""
    summary = report["heldout_followup"]
    fields = ("scored_rounds", "newly_settled", "legacy_pending_rounds")
    if (not isinstance(summary, dict) or summary.get("receipt") != "heldout-updates.json"
            or not isinstance(summary.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", summary["sha256"])
            or not all(_compass_count(summary.get(k)) for k in fields)):
        raise ValueError("invalid Compass follow-up summary")
    receipt = _compass_receipt(folder / "heldout-updates.json", COMPASS_REPORT_BYTES, checksum=summary["sha256"])
    source = {key: report[key] for key in ("round_id", "data_cutoff_ms", "archive_cutoff_ms", "pins", "primary")}
    archive = source["archive_cutoff_ms"]
    entries, legacy = receipt.get("rounds"), receipt.get("legacy_without_frozen_arms")
    if (type(receipt.get("schema")) is not int or receipt["schema"] != 1 or receipt.get("source") != source
            or type(archive) is not int or not 0 < archive <= report["completed_ms"]
            or not isinstance(entries, list) or len(entries) != summary["scored_rounds"]
            or not isinstance(legacy, list) or len(legacy) != summary["legacy_pending_rounds"]):
        raise ValueError("invalid Compass follow-up source")

    seen, updates, total = set(), {}, 0
    for entry in entries:
        rid, pin = entry["round_id"], entry["baseline_sha256"]
        rows, perf = entry["settlements"], entry["performance"]
        if (not isinstance(rid, str) or not COMPASS_ID.fullmatch(rid) or rid == folder.name or rid in seen
                or not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{64}", pin)
                or not isinstance(rows, list) or not rows
                or perf.get("verdict") not in compass_windows.VERDICTS
                or not all(_compass_count(perf.get(k)) for k in
                           ("opportunities", "pending_model_outcomes", "pending_reference_outcomes"))):
            raise ValueError("invalid Compass settlement round")
        actions = set()
        for row in rows:
            action = row["action"]
            if (not isinstance(action, list) or len(action) != 4 or not all(isinstance(part, str) for part in action)
                    or tuple(action) in actions):
                raise ValueError("invalid Compass settlement action")
            actions.add(tuple(action))
        seen.add(rid)
        total += len(rows)
        if rid in reports:
            prior = reports[rid]
            if (prior.get("heldout_scoring_sha256") != pin or prior["completed_ms"] >= source["data_cutoff_ms"]
                    or prior["opportunities"] != perf["opportunities"]):
                raise ValueError("Compass follow-up does not match the original evaluation")
            updates[rid] = {"round_id": folder.name, "completed_ms": report["completed_ms"], "archive_cutoff_ms": archive,
                            "newly_settled": len(rows), "performance": _compass_performance(perf)}
    for rid in legacy:
        if (not isinstance(rid, str) or not COMPASS_ID.fullmatch(rid) or rid == folder.name or rid in seen
                or (rid in reports and (reports[rid].get("heldout_scoring_sha256")
                                        or reports[rid]["completed_ms"] >= source["data_cutoff_ms"]))):
            raise ValueError("invalid legacy Compass follow-up")
        seen.add(rid)
    if total != summary["newly_settled"]:
        raise ValueError("Compass settlement count does not match")
    return {key: summary[key] for key in fields}, updates, legacy


def _paired_summary(report):
    exam = _compass_object(report.get("exam"))
    paired = _compass_object(exam.get("paired"))
    if not paired:
        return None

    def balances(value):
        return {arm: _compass_fields(_compass_object(value).get(arm), "cash_usd", "equity_usd", "net_usd",
                                     "marked_net_usd", "drawdown_usd", "month_drawdown_usd",
                                     "posted_fees_usd", "posted_funding_usd", "funding_pending", "trades")
                for arm in ("A", "B")}

    gaps, months = _compass_object(paired.get("gaps")), []
    for month, value in islice(_compass_object(paired.get("months")).items(), 12):
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month):
            continue
        row = _compass_object(value)
        policy = _compass_fields(row.get("policies"), "A", "B", "B_cutoff_ms", "B_fit_rows", "B_validation_rows")
        months.append({"month": month, "complete": row.get("status") == "complete", "policy": policy,
                       "accounts": balances(row["accounts"]) if row.get("status") == "complete" and "accounts" in row else None})
    months.sort(key=lambda row: row["month"])
    first = next((row["month"] for row in months if not row["complete"]), None)
    reason = gaps.get(first) or gaps.get("inputs") or gaps.get("incumbent")
    if isinstance(reason, dict):
        reason = "; ".join(f"{coin}: {why}" for coin, why in islice(reason.items(), 5))
    window = _compass_list(paired.get("window"))
    from engine.learning import comparison_costs

    return {**_compass_fields(paired, "status", "seed"), "simulation": comparison_costs.is_simulation(report),
            "window": window if len(window) == 2 and all(type(t) is int and 0 < t <= 253402300799000 for t in window) else [],
            "months": months, "complete_months": sum(row["complete"] for row in months),
            "refits": sum(bool(row["policy"].get("B_cutoff_ms")) for row in months[1:]),
            "first_missing": first, "first_missing_reason": reason[:1000] if isinstance(reason, str) else None,
            "gaps": _compass_fields(gaps, "inputs", "incumbent", "funding", "closing"),
            "final": balances(paired["final"]) if paired.get("final") else None,
            "parity": _compass_fields(paired.get("demo_parity"), "status", "reason"),
            "promotion": _compass_fields(exam.get("verdict"), "replaces", "said"),
            "selection": _compass_fields(paired.get("selection"), "winner", "candidate", "benchmark")}


@lru_cache(maxsize=24)
def _verified_simulation(folder, stamps):
    from engine.learning import compass_round

    return compass_round.completed(folder)


def verified_simulation_completion(folder, marker):
    """Reuse the engine's completion check for the unchanged, fixed set of simulation receipts."""
    from engine.learning import compass_feedback, compass_round, paired_preparation, strategy_choices

    required = {*compass_round.REQUIRED_RECEIPTS, compass_round.TEACHING, paired_preparation.SCOPE, strategy_choices.RECEIPT}
    if set(marker.get("required_sha256") or ()) != required:
        raise ValueError("Unexpected simulation receipt names")
    receipts = required | {*compass_round.PRODUCER_RECEIPTS, *compass_round.PAPER_FILES, "producer-data",
                           "completed.json", "report.json", "policy.json", "position-shadow.json", "exit-shadow.json",
                           compass_feedback.BASELINE, compass_feedback.UPDATES}
    stamps = []
    for name in sorted(receipts):
        path = folder / name
        try:
            stamp = path.lstat()
        except FileNotFoundError:
            stamps.append(None)
            continue
        if path.resolve(strict=True) != path.absolute():
            raise ValueError("Aliased simulation receipt")
        stamps.append((stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_ino))
    checked = _verified_simulation(folder, tuple(stamps))
    return bool(checked and checked.get("report_sha256") == marker.get("report_sha256"))


def _compass_evidence(folder, marker, failed_attempts):
    identity, finished = folder.name, marker["completed_ms"]
    report = _compass_receipt(folder / "report.json", COMPASS_REPORT_BYTES, checksum=marker["report_sha256"])
    perf = _compass_object(report.get("performance"))
    if (report.get("round_id") != identity or report.get("completed_ms") != finished
            or report.get("data_cutoff_ms") != marker["data_cutoff_ms"]
            or report.get("status", "completed") != "completed"
            or not isinstance(report.get("model_version"), str) or not report["model_version"]
            or perf.get("verdict") not in compass_windows.VERDICTS):
        raise ValueError("Compass evidence does not match completion")

    from engine.learning import comparison_costs

    paired = _paired_summary(report)
    simulation = comparison_costs.is_simulation(report) or comparison_costs.is_simulation(marker)
    if simulation and not verified_simulation_completion(folder, marker):
        raise ValueError("Simulation completion could not be verified")
    paper = {"state": "no handoff" if simulation or (marker.get("no_demo") and not marker.get("engine")) or marker.get("demo_waits") else "pending"}
    try:
        if simulation:
            raise FileNotFoundError
        receipt = _compass_receipt(folder / "paper.json")
        if (receipt.get("round_id") != identity or receipt.get("completed_ms") != finished
                or receipt.get("account_id") != report.get("paper_account_id", receipt.get("account_id"))
                or not all(isinstance(receipt.get(k), str) and receipt[k].strip() for k in ("account_id", "account"))):
            raise ValueError("Compass Demo receipt does not match completion")
        paper = {"state": "published", **_compass_fields(receipt, "account", "account_id")}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, RecursionError):
        paper = {"state": "unavailable"}

    exam_status = None
    if marker.get("engine"):
        from engine.learning.engine_exam import demo_label

        verdict = _compass_object(report.get("engine_exam")).get("verdict")
        levels = _compass_object(_compass_object(report.get("approved")).get("levels"))
        if verdict:
            exam_status = demo_label(verdict, any(levels.values()))

    try:
        from dashboard.compass_steps import refit_said

        refit = refit_said(_compass_receipt(folder / "refit.json"))[:600]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):   # most rounds: no passed exam, so no such step
        refit = None
    tuning = _compass_object(report.get("tuning"))
    evaluation = _compass_object(tuning.get("evaluation"))
    actions = []
    for action in _compass_list(report.get("actions"))[:24]:
        row = _compass_fields(action, "strategy", "settings_id", "control_exit")
        if isinstance(row.get("strategy"), str):
            result = _compass_object(evaluation.get(row["strategy"]))
            actions.append({**row, "parameters": _compass_scalars(action.get("parameters")),
                            "evaluation": _compass_fields(result, "status", "reason", "reused")})
    losses = _compass_object(report.get("loss_tests"))
    findings = _compass_list(losses.get("findings"))
    applied = _compass_list(report.get("applied_exit_findings"))
    findings_fields = ("strategy", "regime", "kind", "control_exit", "alternative_exit")
    computation = _compass_object(report.get("computation"))
    outcomes = _compass_object(computation.get("outcomes"))
    skipped = _compass_object(outcomes.get("skipped_rows"))
    skipped_count = sum(count for row in skipped.values() if type(count := _compass_object(row).get("skipped")) is int
                        and 0 <= count < 10**12)
    provenance = {key: report[key] for key in ("round_id", "data_cutoff_ms", "completed_ms", "archive_cutoff_ms",
                                               "pins", "primary", "heldout_scoring_sha256", "heldout_followup")
                  if key in report}
    provenance["opportunities"] = perf.get("opportunities")
    return provenance, {**_compass_fields(report, "round_id", "completed_ms", "data_cutoff_ms", "elapsed_s", "model_version",
                              "fit_rows", "validation_rows", "next", "prior_round_id", "heldout_source_reused", "costs_said"),
            "plain_words": [line[:600] for line in _compass_list(report.get("plain_words"))[:48] if isinstance(line, str)],
            "paper": paper, "exam_status": exam_status, "paired": paired, "refit": refit, "actions": actions, "failed_attempts": failed_attempts,
            "changed_strategies": [name[:100] for name in _compass_list(report.get("changed_strategies"))[:24]
                                   if isinstance(name, str)] if "changed_strategies" in report else None,
            "performance": _compass_performance(perf), "evaluation_context": _compass_evaluation(report),
            "tuning": {**_compass_fields(tuning, "trial_count", "reused"), "excluded": _compass_scalars(tuning.get("excluded"))},
            "loss_tests": {**_compass_fields(losses, "status", "reason", "trial_count"),
                           "findings": [_compass_fields(row, *findings_fields, "verdict", "reason", "pairs") for row in findings[:48]],
                           "applied": [_compass_fields(row, *findings_fields) for row in applied[:48]],
                           "applied_count": len(applied) if "applied_exit_findings" in report else None,
                           "omitted": max(0, len(findings) - 48)},
            "demo_feedback": _compass_fields(report.get("demo_feedback"), "eligible_at_data_cutoff", "eligible_for_fit",
                                             "excluded_after_data_freeze"),
            "computation": {kind: {**_compass_fields(computation.get(kind), "reused", "replayed", "coins_resumed",
                                                    "failed", "seconds", "fallback"),
                                   "local_backends": _compass_fields(_compass_object(computation.get(kind)).get("local_backends"),
                                       "rust_prefilter", "numba_prefilter", "python_prefilter", "unfiltered", "parquet_reads",
                                       "gzip_reads")} for kind in ("replay", "outcomes")},
            "skipped_outcome_rows": skipped_count if isinstance(outcomes.get("skipped_rows"), dict) else None}


def _compass_rounds(root, status, history):
    """Use durable completion, even if the scheduler's history or Demo hand-off is still catching up."""
    current = _compass_status_id(status)
    attempts = [(identity, row) for row in history[:COMPASS_SCAN] if (identity := _compass_log_id(row.get("log")))]
    claimed = {identity for identity, row in attempts if row.get("outcome") == "completed"}
    failures = Counter(identity for identity, row in attempts if _failed_round(row))
    home = root.resolve() / "logs" / "training" / "compass"
    ids = dict.fromkeys([current, *(identity for identity, _ in attempts[:COMPASS_HISTORY])])
    ids.pop(None, None)
    limited = False
    try:
        if home.resolve(strict=True) == home:
            with os.scandir(home) as entries:
                for entry in islice(entries, COMPASS_SCAN):
                    if COMPASS_ID.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                        ids[entry.name] = None
                limited = next(entries, None) is not None
    except (OSError, RuntimeError):
        pass

    markers = {}
    unavailable = set()
    for identity in ids:
        try:
            marker = _compass_receipt(home / identity / "completed.json")
            start, end = marker.get("data_cutoff_ms"), marker.get("completed_ms")
            checksum = marker.get("report_sha256")
            if (type(marker.get("schema")) is not int or marker["schema"] != 1 or marker.get("round_id") != identity
                    or type(start) is not int or type(end) is not int or not 0 < start <= end <= 253402300799000
                    or not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum)):
                raise ValueError("invalid Compass completion")
            markers[identity] = marker
        except FileNotFoundError:
            if identity in claimed or (identity == current and status.get("state") in ("completed", "publishing")):
                unavailable.add(identity)
        except (OSError, ValueError, RecursionError):
            unavailable.add(identity)
    recent = sorted(markers, key=lambda rid: (markers[rid]["completed_ms"], rid), reverse=True)
    reports, rounds = {}, {}
    selected = recent[:COMPASS_HISTORY]
    if current in markers and current not in selected:
        selected.append(current)
    for identity in selected:
        try:
            reports[identity], rounds[identity] = _compass_evidence(home / identity, markers[identity], failures[identity])
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            unavailable.add(identity)
    # Match the producer's snapshot order. Each update already includes prior settlements.
    for identity in sorted(reports, key=lambda rid: (reports[rid]["data_cutoff_ms"], rid)):
        if reports[identity].get("heldout_followup") is None:
            continue
        try:
            summary, updates, legacy = _compass_followup(home / identity, reports[identity], reports)
        except (OSError, ValueError, RecursionError, KeyError, TypeError, AttributeError):
            rounds[identity]["heldout_followup"] = {"unavailable": True}
            continue
        rounds[identity]["heldout_followup"] = summary
        for rid, update in updates.items():
            rounds[rid]["heldout_update"] = update
        for rid in legacy:
            if rid in rounds:
                rounds[rid]["heldout_legacy_pending"] = True
    rounds = sorted(rounds.values(), key=lambda row: (row["completed_ms"], row["round_id"]), reverse=True)
    if not (current or rounds or unavailable or ids or _retired(status)):
        return None
    active = blocker = None
    if _retired(status):
        blocker = {**_compass_fields(status.get("verdict"), "message"), "state": "retired"}
    if current:
        active = {"round_id": current, **_compass_fields(status, "state", "step")}
        if active.get("state") in ("failed", "paused", "stopped", "deferred"):
            details = _compass_fields(status.get("verdict"), "message")
            if _attempt_outcome({**details, "outcome": active["state"]}) == "paused":
                active.update(state="paused", **details)
            else:
                from engine.learning.auto_train import next_try

                blocker = {**details, "state": active["state"], "retry_s": next_try(status)}
                active = None
    return {"current": active, "blocker": blocker, "rounds": rounds, "unavailable": len(unavailable),
            "limited": limited or len(recent) > COMPASS_HISTORY}


def rounds(root: Path) -> Dict[str, Any]:
    train = root / "logs" / "training"
    out = []
    status_path = root / "state" / "auto_train.json"
    version = checkpoint_version(status_path)
    st = training_summary_state(status_path)
    state = st.get("state")
    if state == "running" or (state == "publishing" and _compass_status_id(st) and _time_number(st.get("started_s"))):
        out.append({"started": _local(st.get("started_s")), "finished": None, "minutes": None, "reason": st.get("reason"),
                    "verdict": state, "message": st.get("step"), "steps": _steps(st.get("trail") or [], None),
                    "files": [f for f in (_file(train, st.get("log")),) if f]})
    seen = set()
    history = sorted(read_round_results(root),
                     key=lambda r: r.get("started_s") or 0, reverse=True)
    compass = _compass_rounds(root, st, history)
    current_compass = (compass or {}).get("current") or {}
    compass_verified = {row["round_id"] for row in (compass or {}).get("rounds", [])}
    if out and current_compass:
        out[0]["compass_id"] = current_compass["round_id"]
    for r in history:
        a, b = r.get("started_s"), r.get("finished_s")
        files = [f for f in (_file(train, r.get("report")), _file(train, r.get("log"))) if f]
        seen.update(files)
        identity = _compass_log_id(r.get("log"))
        verdict = _round_history_outcome(r)
        if _failed_round(r) or (identity and verdict == "completed"):
            continue  # Failed rounds are hidden; a completed Compass round is listed once, from its durable receipt.
        compass_attempt = {"compass_id": identity} if identity else {}
        out.append({"started": _local(a), "finished": _local(b), "minutes": round((b - a) / 60) if a and b else None,
                    "reason": r.get("reason"), "verdict": verdict, "message": r.get("message"),
                    "steps": _steps(r.get("steps") or [], b), "files": files, **compass_attempt})
    older = []
    for pattern in ("leerronde*.txt", "auto_train_*.log"):
        for path in train.glob(pattern):
            if path.name in seen or _compass_log_id(path.name):
                continue
            try:
                older.append((path.stat().st_mtime, path.name))
            except FileNotFoundError:
                continue  # Retention can remove a history entry while this request is reading it.
    older.sort(reverse=True)
    now = time.time()
    progress = round_progress(root, st, now)
    terminal_attempts = [r for r in history if _time_number(r.get("started_s")) and _time_number(r.get("finished_s"))
                         and r["started_s"] <= r["finished_s"]]
    shown = [row for row in terminal_attempts if not _failed_round(row)]
    status_result = {"outcome": state, "message": _compass_object(st.get("verdict")).get("message")}
    attempt_notice = None
    if state in ("deferred", "failed", "stopped"):
        from engine.learning.auto_train import next_try

        attempt_notice = {**status_result, "retry_s": next_try(st) if not _retired(st) else None}
    waiting = _compass_status_id(st) if state == "deferred" else None
    ended = _compass_object(st.get("verdict")).get("finished_s")
    if waiting and _time_number(st.get("started_s")) and _time_number(ended) and st["started_s"] <= ended:
        # Not a failed round: the current one, waiting for data. Its steps say what is missing.
        from engine.learning.auto_train import next_try

        view = _compass_round_evidence({**st, "finished_s": ended, "outcome": state, "steps": st.get("trail"),
                                        "message": status_result["message"]}, waiting, False, st["started_s"], ended, now)
        view["waiting"] = {"retry_s": next_try(st), "data": str(status_result["message"]).startswith("Compass waiting for admissible evidence")}
    else:
        view = _round_evidence(root, {} if _failed_round(status_result) else st, shown, progress, now)
    if view and view.get("compass_id") and view.get("outcome") == "completed":
        view["outcome"] = "compass completed" if view["compass_id"] in compass_verified else "completion unconfirmed"
    if view and not _retired(st) and _failed_round(status_result) and _time_number(st.get("started_s")) and st["started_s"] > view["started_s"]:
        # The attempt shown is an older one: failed and waiting attempts are hidden, so say what the newest one does.
        from engine.learning.auto_train import next_try

        view["later_attempt"] = {"state": _attempt_outcome(status_result), "started_s": st["started_s"],
                                 "message": status_result["message"], "retry_s": next_try(st),
                                 "same_round": bool(view.get("compass_id")) and _compass_status_id(st) == view.get("compass_id")}
    if view and view["state"] == "running" and checkpoint_version(status_path) == version:
        checkpoint = checkpoint_time(version)
        if checkpoint is not None and view["started_s"] <= checkpoint <= now + 2:
            view["source_s"] = max(view["source_s"], checkpoint)
            # Keep the existing scheduler estimate fixed to this attempt's saved checkpoint, including when it gets stale.
            if not view.get("compass_id"):
                prior = round_progress(root, st, min(now, checkpoint))
                view["estimate"] = {"as_of_s": checkpoint,
                                    **{key: prior[key] for key in ("pct", "step_no", "step_total")}}
    previous_activity = None
    for saved in shown[:2]:
        name = Path(str(saved.get("log") or "")).name
        identity = _attempt_id(saved, name)
        if view and identity == view["id"]:
            continue
        journal = _log_activity(train, name, saved["started_s"], saved["finished_s"], attempt=identity, through=True)
        gaps = {"Round": journal["gap"]} if journal.get("gap") else {}
        parent, child = _measurements(saved, {}, name, saved["started_s"], saved["finished_s"])
        reports = _measurement_activity({}, (parent, child), saved["started_s"], saved["finished_s"], gaps)
        if journal.get("events") or reports:
            events = [*_joined_activity(journal, train, name, identity, gaps), *reports]
            previous_activity = {"id": identity, "events": events, "omitted": journal.get("omitted_events", 0), "gaps": gaps}
            break
    return {"rounds": out, "older": [{"date": _local(t), "file": n} for t, n in older[:40]],
            "progress": progress, "round_process": view, "round_process_s": now, "previous_activity": previous_activity,
            "compass": compass, "attempt_notice": attempt_notice}


def _steps(trail: List[list], end: Optional[float]) -> List[Dict[str, Any]]:
    """[name, started] pairs: each step with how long it took (until the next one, or the end)."""
    out = []
    for k, (name, at) in enumerate(trail):
        until = trail[k + 1][1] if k + 1 < len(trail) else end
        out.append({"step": name, "at": _local(at), "minutes": round((until - at) / 60) if until and at else None})
    return out


# ---------- 2. the models side by side ----------
def _row(name: str, kind: str, p: Dict[str, Any], **more: Any) -> Dict[str, Any]:
    chance, halves = p.get("chance") or {}, (p.get("halves") or [None, None]) + [None, None]
    few = (p.get("n") or 0) < MIN_PART   # the chance test of a handful of trades says nothing (one trade gives p 0)
    return {"name": name, "kind": kind, "champion": False, "trades": p.get("n"), "per_trade_bps": p.get("per_trade_bps"),
            "half1": halves[0], "half2": halves[1], "p": None if few else chance.get("p"),
            "low": None if few else chance.get("low"), "high": None if few else chance.get("high"), "too_few": few,
            "wf": None, "wf_above": None, "exam": None, "ledger": None, "note": None, "best": [], **more}


def _kind(t: Dict[str, Any]) -> str:
    if t.get("label"):
        return t["label"]
    name = str(t.get("challenger") or "")
    return next((k for k in ("xgb", "cat", "ert", "lin", "lgbw", "lgbr", "arf") if name.startswith(k)), "one" if name.startswith("lightgbm_all") else name)


def comparison(root: Path) -> Dict[str, Any]:
    """The newest table's champion tests: the challengers and, on the same trades, the one model in place, every
    breakout and the crowd rule; and the agents. Best value per column marked by BEST, never by hand."""
    train, models = root / "logs" / "training", root / "models"
    tests = _lines(train / "champion_tests.jsonl")
    if not tests:
        return {"table": None, "rows": [], "columns": list(BEST)}
    table = tests[-1].get("table")
    rule = rule_of(table)
    place = f"lightgbm_all_{rule}.txt"
    wf = _read(train / "walk_forward.json")
    walked = (wf.get("models") or {}) if wf.get("table") == table else {}
    states = {r.get("id"): r.get("state") for r in _from_db(root, "ledger_rows", [
        r for r in _read(train / "ledger.json").get("rows") or [] if isinstance(r, dict)]) if isinstance(r, dict)}
    meta = _read(models / place.replace(".txt", ".json"))
    won_in = meta.get("champion_test") or {}
    names = {"one": "one model, new try", "tuned": "one model, tuned (Optuna)", "xgb": "XGBoost", "cat": "CatBoost",
             "ert": "ExtraTrees", "lin": "Linear baseline", "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades", "arf": "Adaptive Random Forest"}
    ledger = {"one": None, "tuned": None, "xgb": "model:xgb", "cat": "model:cat", "ert": "model:ert", "lin": "model:lin",
              "lgbw": "model:lgbw", "lgbr": "model:lgbr", "arf": "model:arf"}
    rows: Dict[str, Dict[str, Any]] = {}
    champion = None
    for t in (t for t in tests if t.get("table") == table):
        kind, players = _kind(t), t.get("players") or {}
        rows[kind] = _row(names.get(kind, kind), kind, players.get("challenger") or {}, ledger=states.get(ledger.get(kind)),
                          note=f"champion test {t.get('made')}: " + ", ".join(
                              f"{'beat' if v else 'lost to'} {k}" for k, v in (t.get("won") or {}).items()))
        wins = [won for won in (t.get("won") or {}).values() if type(won) is bool]
        if wins:
            rows[kind]["test_verdict"] = "Won all comparisons" if all(wins) else f"Lost {wins.count(False)} of {len(wins)} comparisons"
        if kind in ("one", "tuned") and (won_in.get("table"), won_in.get("from_ms"), won_in.get("to_ms")) == (
                t.get("table"), t.get("from_ms"), t.get("to_ms")) and (kind == "tuned") == bool(meta.get("tuned")):
            champion = kind   # this challenger took the place
        if kind == "one":   # the champions it met, on the same trades
            for k, label, lid in (("breakout", "every breakout signal", "rule:breakout:alle trades"),
                                  ("massa", "crowd rule (breakout, 3 of 4 accounts the other way)", CROWD_RULE),
                                  (place, "one model in place before this test", "model:one")):
                if k in players:
                    rows[k] = _row(label, "rule" if k in ("breakout", "massa") else "one", players[k], ledger=states.get(lid))
    champion = champion or (place if place in rows else None)
    if champion in rows:
        rows[champion].update(champion=True, ledger=states.get("model:one"))
    for key, w in (("breakout", walked.get("breakout")), ("one", walked.get("lightgbm")), (place, walked.get("lightgbm")),
                   *((k, walked.get(k)) for k in ("xgb", "cat", "ert", "lin", "lgbw", "arf"))):
        if key in rows and w:
            rows[key].update(wf=f"{w.get('months_above')} of {w.get('months_tested')}", wf_above=w.get("months_above"))
    exam = meta.get("final_exam") or {}
    if (champion in rows and isinstance(exam, dict) and exam.get("table") == table
            and exam.get("verdict") in ("passed", "failed")):
        rows[champion]["exam"] = exam["verdict"]
    arf = sorted((models / "arf").glob(f"arf_{rule}_[0-9]*.json"), key=lambda f: (f.stat().st_mtime, f.name))[-1:]
    for kind, file in (*((k, models / "challengers" / f"{k}_{rule}.json") for k in ("xgb", "cat", "ert", "lin", "lgbw", "lgbr")), *(("arf", f) for f in arf)):
        sat = _read(file).get("final_exam") or {}
        if kind in rows and sat.get("table") == table and isinstance(sat.get("passed"), bool):
            rows[kind]["exam"] = "passed" if sat["passed"] else "failed"
    for key, v in sorted(_read(models / "rl" / "latest.json").items()):
        if isinstance(v, dict):
            rows[f"agent:{key}"] = _row(f"{v.get('agent') or 'PPO'} agent on {v.get('coin') or key}", "agent",
                                        {"n": v.get("trades")}, ledger=states.get(f"agent:{key}"), note=_agent_said(v))
    out = list(rows.values())
    # the agents' test month is another test, and a player with too few trades proves nothing: neither is marked
    same = [r for r in out if r["kind"] != "agent" and not r["too_few"]]
    for col, pick in BEST.items():   # the best value of each column, on every row that has it
        vals = [r[col] for r in same if r[col] is not None]
        if vals:
            best = pick(vals)
            for r in same:
                if r[col] == best:
                    r["best"].append(col)
    status = _read(train / "final_exam.json")
    latest_exam = {field: re.sub(PATH_DIRS, "", status[field])[:300] for field in ("made", "model", "verdict", "why")
                   if isinstance(status.get(field), str)}
    if (champion in rows and latest_exam.get("verdict") == "no candidate"
            and place in (status.get("model"), status.get("waiting"))):
        rows[champion].update(exam="no candidate", exam_why=latest_exam.get("why"))
    return {"table": table, "rule": rule, "made": tests[-1].get("made"), "rows": out, "columns": list(BEST),
            "latest_exam": latest_exam}


def _agent_said(v: Dict[str, Any]) -> str:
    if v.get("check") == "failed":
        return "the known-answer check failed: no verdict"
    if v.get("agent_pct") is None:
        return "no test month yet"
    return (f"test month {v.get('test_month')}: {float(v['agent_pct']):+.2f}% against take/hold "
            f"{float(v.get('baseline_pct') or 0):+.2f}%")


# ---------- 3. walk-forward ----------
def walk_forward(root: Path) -> Dict[str, Any]:
    wf = _read(root / "logs" / "training" / "walk_forward.json")
    months = wf.get("months") or {}
    kinds = [k for k in WF_NAMES if k in (wf.get("models") or {})]
    return {"made": wf.get("made"), "table": wf.get("table"), "months": list(months),
            "series": [{"kind": k, "name": WF_NAMES[k], **{f: (wf["models"][k] or {}).get(f) for f in
                                                           ("n", "net_bps", "months_above", "months_tested")},
                        "points": [{"month": m, "n": (v.get(k) or {}).get("n"), "net_bps": (v.get(k) or {}).get("net_bps")}
                                   for m, v in months.items()]} for k in kinds]}


# ---------- 4. champion history ----------
def _local(when: Any) -> Any:
    """"2026-11-27 05:46 UTC" (the trainer's time) in local time, as every other time on the page."""
    if not isinstance(when, str) or not when.endswith(" UTC"):
        return when
    try:
        import calendar
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(calendar.timegm(time.strptime(when[:-4], "%Y-%m-%d %H:%M"))))
    except ValueError:
        return when


def champions(root: Path) -> Dict[str, Any]:
    """Each one model that held the place (the one there now and its kept copies), from when it won; and the
    champion's result in every champion test since, over time."""
    models, held = root / "models", []
    for f in sorted(models.glob("lightgbm_all_*.json")):
        meta = _read(f)
        ct = meta.get("champion_test") or {}
        dated = re.search(r"_(\d{8}-\d{4})$", f.stem) or f.stem.endswith("_vorige")   # the one before is not now
        held.append({"model": f.with_suffix(".txt").name, "now": not dated, "won": ct.get("made"),
                     "trained": _local(meta.get("trained_at")), "per_trade_bps": (ct.get("per_trade_bps") or {}).get("challenger"),
                     "trades": (ct.get("n") or {}).get("challenger"), "tuned": bool(meta.get("tuned"))})
    held.sort(key=lambda h: (h["won"] or h["trained"] or ""))
    for k, h in enumerate(held):
        h["until"] = held[k + 1]["won"] if k + 1 < len(held) else None
    series = []
    for t in _lines(root / "logs" / "training" / "champion_tests.jsonl"):
        p = (t.get("players") or {}).get(f"lightgbm_all_{rule_of(t.get('table'))}.txt")
        if p and p.get("per_trade_bps") is not None:
            series.append({"made": t.get("made"), "per_trade_bps": p["per_trade_bps"], "trades": p.get("n"),
                           "test": _kind(t)})
    return {"held": held[::-1], "series": series}


# ---------- 5. agents ----------
def agents(root: Path) -> List[Dict[str, Any]]:
    models, found = root / "models", {}
    runs = [_read(f) for place in ("rl", "afgevallen/rl") for f in (models / place).glob("*.json") if f.name != "latest.json"]
    runs += [v for v in _read(models / "rl" / "latest.json").values() if isinstance(v, dict)]
    for v in runs:
        if not v.get("made"):
            continue
        key = (v.get("made"), v.get("algo") or v.get("agent"), v.get("coin"))
        found[key] = {"made": v.get("made"), "agent": v.get("agent") or (v.get("algo") or "ppo").upper(),
                      "coin": v.get("coin"), "test_month": v.get("test_month"), "trades": v.get("trades"),
                      "baseline_trades": v.get("baseline_trades"), "agent_pct": v.get("agent_pct"),
                      "baseline_pct": v.get("baseline_pct"), "better": v.get("better"), "check": v.get("check")}
    return sorted(found.values(), key=lambda r: r["made"], reverse=True)


# ---------- 6. tuning ----------
def tuning(root: Path) -> Dict[str, Any]:
    models = root / "models"
    tuned = sorted((models / "tuned").glob("params_*.json"), key=lambda f: f.stat().st_mtime)
    if not tuned:
        return {"made": None, "tries": [], "best": None, "champion": None}
    got = _read(tuned[-1])
    tries = [{"try": k + 1, **t} for k, t in enumerate(got.get("trials") or []) if isinstance(t, dict)]
    rule = tuned[-1].stem.removeprefix("params_")
    mine = _read(models / f"lightgbm_all_{rule}.json").get("params") or {}
    best = got.get("params") or {}
    return {"made": got.get("made"), "table": got.get("table"), "tries": tries[-TRIES:], "count": len(tries),
            "best": {"net_bps": got.get("net_bps"), "trades": got.get("trades"), "usable": got.get("usable")},
            "settings": [{"name": k, "best": best.get(k), "champion": mine.get(k)}
                         for k in sorted(set(best) | set(mine)) if k != "objective"]}


# ---------- round speed, step by step ----------
TARGET_MIN = 240   # a normal round takes at most 4 hours
GATE_ROUNDS = 3    # gate: this many normal rounds in a row within the target
FIRST_BUILD = "first build of the outcome table"   # the one-time long build; a round whose steps say so is no normal round
SHOWN = 5          # the last finished rounds in the table (the one that runs now comes on top)
SIDE = re.compile(r" \(\d+ side by side in \d+ lanes\)$")   # the label of steps run side by side changes with the lanes


def _by_step(trail: Any, end: float) -> Dict[str, float]:
    """Minutes per step of one round's trail: a step lasts until the next one starts, the last until `end`. A step that
    comes twice (a round that went on after a stop) adds up; "starting" is no step."""
    rows = [t for t in trail if isinstance(t, list) and len(t) == 2 and isinstance(t[0], str) and _time_number(t[1])] \
        if isinstance(trail, list) else []
    out: Dict[str, float] = {}
    for k, (name, at) in enumerate(rows):
        until = rows[k + 1][1] if k + 1 < len(rows) else end
        name = SIDE.sub("", name)
        if name != "starting" and until >= at:
            out[name] = round(out.get(name, 0.0) + (until - at) / 60, 1)
    return out


def _measured(root: Path, st: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The steps' own start and end times (state/auto_train.json "timings", ), slowest first. A step the round has
    not reached yet still holds its time from the round before: said so. Skipped, benched  and kept-from-before-
    a-stop steps are named as such."""
    timings = st.get("timings") if isinstance(st.get("timings"), dict) else {}
    running, started = st.get("state") == "running", st.get("started_s")
    resume = st.get("resume") if running and isinstance(st.get("resume"), dict) else {}
    done = resume.get("done") if isinstance(resume.get("done"), dict) else {}
    benched = _benched_steps(root, st) if running else set()
    try:
        import auto_train   # the desk's root is on the path for the dashboard and the tools
        skipped = auto_train.SKIPPED
    except Exception:  # noqa: BLE001
        skipped = "skipped"
    rows = []
    for step in set(timings) | set(done) | benched:
        pair = timings.get(step)
        ok = isinstance(pair, list) and len(pair) == 2 and all(_time_number(t) for t in pair) and pair[0] <= pair[1]
        if step in benched and step not in done:
            state = "benched"
        elif done.get(step) == skipped:
            state = "skipped"
        elif running and step not in done:
            state = "from the round before"   # not reached yet: its old time stays until it runs again
        elif running and ok and _time_number(started) and pair[0] < started:
            state = "kept from before the stop"   # done by an earlier run of this round: not run again
        else:
            state = ""
        rows.append({"step": step, "minutes": round((pair[1] - pair[0]) / 60, 1) if ok else None,
                     "measured": _local(pair[1]) if ok else None, "state": state})
    return sorted(rows, key=lambda r: (r["minutes"] is None, -(r["minutes"] or 0), r["step"]))


NOT_MEASURED = "not yet measured"   # a missing file or field; never a made-up number


def _number(value: Any) -> Optional[float]:
    """A measured number. A bool, a word or a missing field is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _plain(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10f}".rstrip("0").rstrip(".")


def _first_build(root: Path) -> bool:
    """True when the newest outcome-table step said it was the one-time first build."""
    trails: List[Any] = []
    status = training_summary_state(root / "state" / "auto_train.json")
    if isinstance(status.get("trail"), list):
        trails.append(status["trail"])
    for row in reversed(read_round_results(root)):
        if isinstance(row.get("steps"), list):
            trails.append(row["steps"])
    for trail in trails:
        for item in trail:
            name = item[0] if isinstance(item, (list, tuple)) and item and isinstance(item[0], str) else None
            if name and "outcome table" in name:
                return FIRST_BUILD in name
    return False


def _row_count(got: Dict[str, Any]) -> Optional[float]:
    """A row count when the file gives one: its own "rows", else the Cow table's. Never a sum we made up."""
    n = _number(got.get("rows"))
    if n is not None:
        return n
    cow = got.get("cow_table")
    if isinstance(cow, dict):
        return _number(cow.get("rows"))
    return None


def _parity_word(root: Path) -> Optional[str]:
    """replay_store.json's parity word, or None when the file or the field is not there."""
    path = root / "logs" / "training" / "replay_store.json"
    if not path.is_file():
        return None
    got = _read(path)
    rows = got.get("parity") if "parity" in got else None
    if not isinstance(rows, list) or not rows:
        return None
    if not all(isinstance(row, dict) and isinstance(row.get("same"), bool) for row in rows):
        return None
    return "the same" if all(row["same"] for row in rows) else "a difference"


def outcome_cache(root: Path) -> Dict[str, Any]:
    """one read-only line for the Round speed card, from logs/training/outcomes.json  and, when it is
    there, replay_store.json's parity word. A missing file or field stays 'not yet measured'."""
    root = Path(root)
    got = _read(root / "logs" / "training" / "outcomes.json")
    memory = got.get("memory") if isinstance(got.get("memory"), dict) else {}
    replayed, reused = _number(got.get("replayed")), _number(got.get("reused"))
    per_worker, workers = _number(memory.get("per_worker_peak_ws_mb")), _number(memory.get("workers"))
    summed, seconds = _number(memory.get("sum_ws_mb")), _number(got.get("seconds"))
    rows_n = _row_count(got)
    measured = rows_n is not None or any(key in got for key in ("replayed", "reused", "seconds", "memory"))
    if not measured:
        detail = NOT_MEASURED
    else:
        ratio = NOT_MEASURED if replayed is None or reused is None else f"{_plain(reused)} of {_plain(replayed + reused)} reused"
        peak = f"{NOT_MEASURED} per worker" if per_worker is None else f"{_plain(per_worker)} MB per worker"
        if summed is None and workers is None:
            across = NOT_MEASURED
        elif summed is None:
            across = f"{NOT_MEASURED} for {_plain(workers)} workers"
        elif workers is None:
            across = f"{_plain(summed)} MB for {NOT_MEASURED} workers"
        else:
            across = f"{_plain(summed)} MB for {_plain(workers)} workers"
        clock = NOT_MEASURED if seconds is None else f"{_plain(seconds)} seconds"
        parts = [ratio]
        if rows_n is not None:   # only when the file counted rows; a missing count is left out, not guessed
            parts.append(f"{_plain(rows_n)} rows")
        parts.extend((peak, across, clock))
        detail = ", ".join(parts)
    first = _first_build(root)
    if first:
        detail = f"{detail}, first build"
    word = _parity_word(root)
    store = root / "logs" / "training" / "replay_store.json"
    if word:
        detail = f"{detail}, parity {word}"
    elif measured or store.is_file():
        detail = f"{detail}, parity {NOT_MEASURED}"
    return {"detail": detail, "first_build": first, "parity": word}


def step_times(root: Path, now: Optional[float] = None) -> Dict[str, Any]:
    """minutes per step of the last 5 finished rounds and the one that runs, side by side, with each round's total
    against the 4-hour target, and the latest measured time of every step. Read only: rounds.jsonl (the trail of each
    round, ) and state/auto_train.json; a missing file leaves the part empty."""
    root, now = Path(root), time.time() if now is None else now
    st = training_summary_state(root / "state" / "auto_train.json")
    done = sorted((r for r in read_round_results(root)
                   if _time_number(r.get("started_s")) and _time_number(r.get("finished_s")) and not _failed_round(r)),
                  key=lambda r: r["started_s"])[-SHOWN:]
    cols = [{"started": _local(r["started_s"]), "outcome": _round_history_outcome(r), "running": False,
             "total": round((r["finished_s"] - r["started_s"]) / 60, 1), "by": _by_step(r.get("steps"), r["finished_s"])}
            for r in done]
    if st.get("state") == "running" and _time_number(st.get("started_s")):
        trail = st.get("trail") if isinstance(st.get("trail"), list) else []
        last = trail[-1] if trail and isinstance(trail[-1], list) and trail[-1] and isinstance(trail[-1][0], str) else None
        cols.append({"started": _local(st["started_s"]), "outcome": "running", "running": True,
                     "total": round((now - st["started_s"]) / 60, 1), "by": _by_step(trail, now),
                     "active": SIDE.sub("", last[0]) if last else None})
    for c in cols:
        c["first_build"] = any(FIRST_BUILD in n for n in c["by"])
    names: List[str] = []
    for c in reversed(cols):   # the newest round's steps in their order, then what only older rounds ran
        names += [n for n in c["by"] if n not in names]
    streak = 0
    for c in reversed(cols):   # the gate counts normal rounds only: a stopped one, or the one-time first build, neither passes nor breaks it
        if c["outcome"] in ("kept", "winner") and not c["first_build"]:
            if c["total"] > TARGET_MIN:
                break
            streak += 1
    return {"target_min": TARGET_MIN, "gate": {"need": GATE_ROUNDS, "ok": min(streak, GATE_ROUNDS)},
            "rounds": [{k: c[k] for k in ("started", "outcome", "running", "total", "first_build") if k in c} | {"within": c["total"] <= TARGET_MIN}
                       for c in cols],
            "steps": [{"step": n, "minutes": [c["by"].get(n) for c in cols],
                       "active": [c.get("active") == n for c in cols]} for n in names],
            "measured": _measured(root, st),
            "cache": outcome_cache(root)}   # reused coin-months, peak memory, seconds; read only


def _forecast_verdicts(root, now):
    from tools.worker_farm import controller

    sf = controller.sf
    found = {}
    for row in iter_attempts(root, until=now + 60, forecast_only=True):
        at, worker, job, attempt = (row.get(field) for field in ("ended_s", "machine", "work", "attempt"))
        verdict = row.get("outcome")
        if (row.get("kind") == "timesfm_forecast" and row.get("verification") == controller.FORECAST_VERIFICATION
                and verdict in ("accepted", "refused") and row.get("accepted") is (verdict == "accepted")
                and _time_number(at) and at <= now + 60 and sf.worker_name(worker)
                and isinstance(job, str) and re.fullmatch(r"[0-9a-f]{64}", job)
                and isinstance(attempt, str) and re.fullmatch(r"[0-9a-f]{32}", attempt)):
            key = (worker, job, attempt)
            if at >= (found.get(key) or {}).get("ended_s", 0):
                found[key] = row
    return found


def _worker_result_kind(sf, share, job):
    try:
        request = sf.read(sf.beneath(share, f"control/{job}.json"))["request"]
        return request.get("kind") if sf.digest(request) == job else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def _forecast_transfer(kind, entry):
    detail = entry.get("detail")
    return kind == "timesfm_forecast" or (kind is None and isinstance(detail, dict) and {"chunks", "host"} <= detail.keys())


def _worker_results(root: Path, stages: List[Dict[str, Any]], now: float, reading=None,
                    forecasts=None) -> Dict[str, Dict[str, Any]]:
    """, read only: per PC its newest accepted part (stage receipts, accepted/<job>) and, for POOL_LEAD and Worker_peer, the
    failure receipts their own outbox still holds from the last 24 h. failed None: no readable source. Times, kinds,
    releases, exception names and known stages only: never payloads or paths. A heartbeat is never counted as work."""
    from tools.worker_farm import controller

    sf = controller.sf
    farm, _refused = reading or controller.validated(root)   # only a profile accepted on this PC
    remote = tuple(farm["peers"]) if farm else ()
    out = {role: {"accepted": None, "failed": None, "partial": False, "last_failure": None}
           for role in dict.fromkeys(("worker_local", "pool_lead", "worker_peer", *remote))}
    forecasts = _forecast_verdicts(root, now) if forecasts is None else forecasts

    def word(value, pattern=r"[\w-]{1,80}"):
        return value if isinstance(value, str) and re.fullmatch(pattern, value) else None

    def accepted(role, at, kind, release):
        if role in out and _time_number(at) and at > ((out[role]["accepted"] or {}).get("at") or 0):
            out[role]["accepted"] = {"at": at, "kind": word(kind), "release": word(release)}

    for stage in stages:
        for part in stage.get("accepted") or []:
            if part.get("reused") is False and stage.get("stage") != "timesfm_forecast":
                accepted(part.get("worker"), part.get("accepted_s"), stage.get("stage"), stage.get("release"))
    for (role, _job, _attempt), verdict in forecasts.items():
        if verdict["accepted"]:
            accepted(role, verdict["ended_s"], "timesfm_forecast", verdict.get("release"))
    if not farm or not farm["enabled"]:
        return out
    spool = farm["share"]

    found = []
    try:
        jobs = [p.name for p in sf.beneath(spool, "accepted").iterdir() if re.fullmatch(r"[0-9a-f]{64}", p.name)]
    except (OSError, ValueError):
        jobs = []
    for job in jobs:
        try:
            path = sf.beneath(spool, f"accepted/{job}/{sf.RECEIPT}")   # refuses links and junctions
            info = path.lstat()
        except (OSError, ValueError):
            continue
        if stat.S_ISREG(info.st_mode):
            found.append((info.st_mtime, job, path))
    # shortcut: lists every accepted record on each page read; index them if the spool grows past thousands
    need = set(remote)
    for at, job, path in sorted(found, reverse=True)[:300]:
        try:
            entry = sf.read(path)
            role = entry.get("worker")
            if role not in need or entry.get("job") != job or entry.get("state") != "done" or entry.get("origin") != "worker":
                continue
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        kind = _worker_result_kind(sf, spool, job)
        if _forecast_transfer(kind, entry):
            continue   # the dispatch's post-check verdict is the forecast evidence
        need.discard(role)
        accepted(role, at, kind, entry.get("release"))
        if not need:
            break
    for role in remote:
        try:
            outbox = sf.lane(spool, role, "outbox")
            names = [p.name for p in outbox.iterdir() if re.fullmatch(r"[0-9a-f]{32}\.done", p.name)]
        except (OSError, ValueError):
            continue   # no readable outbox: unknown, not zero
        row, recent = out[role], []
        row["failed"] = 0
        for name in names:
            try:
                path = sf.beneath(outbox, f"{name}/{sf.RECEIPT}")   # refuses links and junctions
                info = path.lstat()
            except (OSError, ValueError):
                row["partial"] = True
                continue
            if stat.S_ISREG(info.st_mode) and now - 86400 <= info.st_mtime <= now + 60:
                recent.append((info.st_mtime, name[:32], path))
        recent.sort(reverse=True)
        row["partial"] |= len(recent) > 200
        for at, attempt, path in recent[:200]:   # one folder per attempt, so none is counted twice
            try:
                receipt = sf.read(path)
                if receipt.get("state") != "failed":
                    continue
                job = sf.version(receipt.get("job"))
                request = sf.read(sf.beneath(spool, f"control/{job}.json"))["request"]
                if (receipt.get("origin") != "worker" or receipt.get("worker") != role
                        or receipt.get("attempt") != attempt or sf.digest(request) != job):
                    raise ValueError("not this attempt's own record")
                failure = receipt.get("failure") or {}
                message = failure.get("message") if isinstance(failure.get("message"), str) else ""
                if message.startswith("Worker lease stopped at a checkpoint"):
                    continue   # a planned checkpoint stop, not a failure
                reason = failure.get("exception")
                if not (isinstance(reason, str) and re.fullmatch(r"[A-Za-z_]\w{0,79}", reason, re.ASCII)):
                    reason = "reason not recorded"
                elif message.strip():
                    reason += ": " + re.sub(PATH_DIRS, "", " ".join(message.split()))[:80]   # what failed, file names only
                if type(failure.get("winerror")) is int:
                    reason += f" (Windows error {failure['winerror']})"
                step = failure.get("stage")
                if (request.get("kind") == "entry_search" and isinstance(step, str)
                        and step in getattr(sf, "ENTRY_FAILURE_STAGES", ())):   # list, absent before it
                    reason += f" at {step.replace('_', ' ')}"
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                row["partial"] = True
                continue
            row["failed"] += 1
            if row["last_failure"] is None:
                row["last_failure"] = {"at": at, "reason": reason, "kind": word(request.get("kind")),
                                       "release": word(request.get("release"))}
    for (role, _job, _attempt), verdict in forecasts.items():
        at = verdict["ended_s"]
        if role not in out or verdict["accepted"] or not now - 86400 <= at <= now + 60:
            continue
        row = out[role]
        row["partial"] |= row["failed"] is None
        row["failed"] = (row["failed"] or 0) + 1
        if at > ((row["last_failure"] or {}).get("at") or 0):
            reason = verdict.get("reason")
            row["last_failure"] = {"at": at, "kind": "timesfm_forecast", "release": word(verdict.get("release")),
                                   "reason": re.sub(PATH_DIRS, "", reason)[:100] if isinstance(reason, str) else "Forecast refused"}
    return out


def _route(wake: Dict[str, Any]) -> str:
    """how a Prefect-routed worker's runner starts, and what Prefect was last asked (readiness)."""
    at = wake.get("at")
    when = time.strftime("%H:%M", time.localtime(at)) if _time_number(at) else None
    if not when:
        return "started by Prefect: no session asked yet"
    if wake.get("error"):
        return f"started by Prefect: the session asked at {when} failed: {str(wake['error'])[:120]}"
    return f"started by Prefect: session asked at {when}"


def training_workers(root: Path) -> Dict[str, Any]:
    from tools.worker_farm import controller

    reading = controller.validated(root)   # one reading for the view; also its live leases
    view = controller.training_status(root, reading)
    replay = _read(root / controller.STATUS)
    view["replay"] = ({field: replay.get(field) for field in
                       ("made", "scanned_units", "cache_hits", "cache_misses", "compatible_peers", "detail")}
                      if replay.get("kind") == "replay" else None)
    # the controller's validated membership, never the raw file
    farm, view["profile_refused"] = reading
    pool = farm and farm["schema"] == controller.POOL_SCHEMA
    view["legacy_enabled"] = farm["enabled"] if farm and not pool else None
    enrolled = dict(farm["peers"]) if farm and farm["enabled"] else {}
    wake = controller.prefect_ready(root, reading)
    train = training_summary_state(root / "state" / "auto_train.json")
    running = train.get("state") == "running"
    own = view["coordinator"] = controller.roles(root, reading)[0]   # the profile's coordinator (Worker_local: schema 1)
    view["machines"] = [{"role": own, "state": "coordinator" if running else "idle",
                          "task": train.get("step") if running else None}]
    for role in sorted(farm["peers"]) if farm else ():
        host = enrolled.get(role)
        host = host if isinstance(host, str) else None
        view["machines"].append({"role": role, "host": host, "state": "enrolled" if host else "unenrolled",
                                 **({"route": _route(wake[role])} if role in wake and host else {})})
    try:   # each PC's release and why it is idle
        pcs = controller.machines(root, reading=reading)
        for m in view["machines"]:
            m.update(pcs.get(m["role"]) or {})
    except (OSError, ValueError, TypeError, KeyError):
        pass
    view["registered_release"] = farm["release"].name if farm and farm["enabled"] else None
    forecasts = {}
    try:
        now = time.time()
        forecasts = _forecast_verdicts(root, now)
        view["results"] = _worker_results(root, view["stages"], now, reading, forecasts)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        view["results"] = None   # the page says not recorded yet
    if pool:
        view["pool"] = training_pool(root, farm, train, view, forecasts)
    elif (enrollment := training_enrollment(root)) is not None:
        view["enrollment"] = enrollment
    return view


def training_enrollment(root):
    from tools.worker_farm import controller, spool

    try:
        scope = controller.staged_enrollment(root)
        if scope is None:
            return None
        service = spool.get(spool.beneath(scope, spool.POOL_LISTENER)) or {}
        last_contact = service.get("last_contact_s") if service.get("enrollment_only") is True else None
        state = controller.pool_state(scope)
        now = time.time()
        devices = []
        fields = ("name", "host", "requested_at", "expires_at", "confirmed_at")
        for fingerprint, item in state["devices"].items():
            status = item["status"]
            expires = item.get("expires_at")
            if status == "pending" and _time_number(expires) and expires <= now:
                status = "expired"
            elif status == "approved" and _time_number(item.get("confirmed_at")):
                status = "paired"
            devices.append({**{field: item.get(field) for field in fields}, "fingerprint": fingerprint, "status": status})
        return {"last_contact_s": last_contact, "enroll_until": state["enroll_until"], "devices": devices}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"last_contact_s": None, "enroll_until": None, "devices": []}


def _pool_connection(controller, at, now):
    if not _time_number(at):
        return "unseen"
    if controller._within(at, now, 15):
        return "online"
    return "stale" if controller._within(at, now, controller.STEAL_S) else "offline"


def training_pool(root, farm, train, view, forecasts):
    from tools.worker_farm import controller, spool

    from workers import update as worker_update

    now = time.time()
    state = controller.pool_state(root)
    ticket = _read(root / controller.POOL_SESSION)
    try:
        update = worker_update.said(root, farm)
    except (OSError, ValueError, TypeError, KeyError):
        update = {"text": None, "pcs": {}}   # the profile's release cannot be read: the pool's own state says so
    attempts = controller._attempt_tally(root, now, tail=None)

    def result_status(outbox, role):
        observed = _read(outbox / "pool-result.json")
        if not observed:
            return None
        visible = {field: observed.get(field) for field in
                   ("state", "attempt", "bytes_received", "bytes_total", "updated_s", "returned_s")}
        visible["accepted_s"] = None
        if observed.get("state") == "returned":
            try:
                job = spool.version(observed["job"])
                path = spool.beneath(farm["share"], f"accepted/{job}/{spool.RECEIPT}")
                accepted = _read(path)
                if (accepted.get("job"), accepted.get("attempt"), accepted.get("worker")) == (
                        job, observed["attempt"], role):
                    kind = _worker_result_kind(spool, farm["share"], job)
                    if _forecast_transfer(kind, accepted):
                        verdict = forecasts.get((role, job, observed["attempt"]))
                        if verdict is not None and verdict["accepted"]:
                            visible.update(state="accepted", accepted_s=verdict["ended_s"])
                        else:
                            visible["state"] = "refused" if verdict else "received"
                    else:
                        visible.update(state="accepted", accepted_s=path.stat().st_mtime)
            except (OSError, ValueError, TypeError, KeyError):
                pass
        return visible

    devices = []
    for fingerprint, item in state["devices"].items():
        if item["status"] not in ("approved", "pending"):
            continue
        role = item["lane"]
        row = {field: item[field] for field in ("name", "host", "cores", "ram_gb", "status", "mode", "power")}
        row.update(fingerprint=fingerprint, role=role, requested_at=item.get("requested_at"),
                   why=update["pcs"].get(role))
        if item["status"] == "approved":
            beat = controller._read_beat(farm["share"], role)
            outbox = spool.lane(farm["share"], role, "outbox")
            inbox = spool.lane(farm["share"], role, "inbox")
            running = 0
            for path in inbox.glob("*.json"):
                try:
                    running += controller._live_lease(farm["share"], role, path, now) is not None
                except (OSError, ValueError, TypeError, KeyError):
                    continue
            at = beat.get("at")
            data = _read(outbox / "pool-sync.json")
            try:
                slots = controller.room(beat) if beat.get("eligible") is True else 0
            except (TypeError, ValueError, OverflowError):
                slots = 0
            if type(beat.get("slots")) is int:
                slots = max(0, min(slots, beat["slots"]))
            row.update(online=controller._within(at, now, controller.STEAL_S),
                       connection=_pool_connection(controller, at, now), last_contact_s=at,
                       eligible=beat.get("eligible") if type(beat.get("eligible")) is bool else None,
                       slots=slots,
                       release=beat.get("release"), reason=beat.get("reason"),
                       cpu_percent=beat.get("cpu_percent"), free_ram_gb=beat.get("free_ram_gb"),
                       gpu_percent=beat.get("gpu_percent"), running=running,
                       done_24h=attempts.get(role, {}).get("jobs_24h", {}).get("accepted", 0),
                       reused_24h=attempts.get(role, {}).get("jobs_24h", {}).get("reused", 0),
                       data={field: data[field] for field in
                             ("state", "missing_files", "missing_bytes", "eta_seconds", "groups", "started_s",
                              "updated_s", "verified_s", "transferred_bytes", "missing_paths") if field in data},
                       result=result_status(outbox, role))
        devices.append(row)
    long_local = [s["stage"] for s in view["stages"] if s.get("elapsed_s", 0) >= 1200
                  and s.get("queue", {}).get("total", 0) <= 1 and not s.get("consumed", {}).get("remote")]
    started = _step_start(train)
    if (train.get("state") == "running" and _time_number(started) and now - started >= 1200
            and not any(s.get("current") and not s.get("finished") and s.get("queue", {}).get("total", 0) > 1
                        for s in view["stages"]) and isinstance(train.get("step"), str)):
        long_local.append(train["step"])
    listener = _read(root / spool.POOL_LISTENER)
    service_at = listener.get("last_contact_s")
    current = bool(ticket and ticket.get("generation") == controller._pool_generation(root, farm, ticket.get("release")))
    return {"enabled": farm["enabled"], "enroll_until": state["enroll_until"], "devices": devices, "update": update["text"],
            "checked_s": now, "heartbeat_ttl_s": controller.STEAL_S,
            "service": {"state": _pool_connection(controller, service_at, now), "last_contact_s": service_at, "port": listener.get("port")},
            "prefect": {**{field: ticket.get(field) for field in ("flow_run", "granted", "error", "at")},
                        "current": current},
            "not_split_yet": sorted(set(long_local))}


def _audit_attempt(job: Any, attempt_field: str) -> Optional[tuple[str, int]]:
    job_id = job.get("id") if isinstance(job, dict) else None
    attempt = job.get(attempt_field) if job_id else None
    if isinstance(job_id, str) and type(attempt) is int and attempt > 0:
        return job_id, attempt
    return None


def _manual_rounds(root):
    history = read_round_results(root)
    current = training_summary_state(root / "state" / "auto_train.json")
    return (row for row in (*history, current) if row.get("origin") == "manual")


def _finished_parts_24h(root, start, end):
    """Count fresh  parts from retained stage receipts, before the display's row cap."""
    from tools.worker_farm.controller import STAGES

    pcs = ("worker_local", "pool_lead", "worker_peer")
    attempts = {}
    for path in (root / STAGES).glob("*.json"):
        if any(word in path.name.casefold() for word in ("key", "secret", "token", "api", "settings")):
            continue
        receipt = _read(path)
        if receipt.get("schema") != 1 or receipt.get("stage") != path.stem:
            continue
        parts = receipt.get("accepted")
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict) or part.get("reused") is not False:
                continue
            role, attempt, stamp = (part.get(field) for field in ("worker", "attempt", "accepted_s"))
            if (role in pcs and isinstance(attempt, str) and attempt and type(part.get("part")) is int
                    and part["part"] > 0 and _time_number(stamp) and start <= stamp <= end):
                attempts.setdefault(attempt, set()).add(role)
    counts = dict.fromkeys(pcs, 0)
    for roles in attempts.values():
        if len(roles) == 1:
            counts[next(iter(roles))] += 1
    return {role: count or None for role, count in counts.items()} if any(counts.values()) else None


def learning_24h(root: Path, now: Optional[float] = None) -> Dict[str, Any]:
    """Rolling counts from retained starts, independent of the  activation day."""
    now = time.time() if now is None else now
    start = now - 86400
    counts = dict.fromkeys(("scheduler", "owner_force", "retry", "manual", "worker", "unknown"), 0)
    seen = {}
    sampled = False

    def observe(identity, receipt, as_of):
        if identity is None or not isinstance(receipt, dict):
            return
        stamp = receipt.get("started_s")
        if not (_time_number(stamp) and start <= stamp <= as_of):
            return
        origin = receipt.get("origin")
        origins = seen.setdefault(identity, set())
        if isinstance(origin, str) and origin in counts and origin != "unknown":
            origins.add(origin)

    for job in poll_jobs(root, start).values():
        if (identity := _audit_attempt(job, "attempts")) is None:
            continue
        observe(identity, job.get("start_receipt"), now)
        receipt = job.get("receipt")
        if isinstance(receipt, dict) and receipt.get("outcome") in ("done", "skipped", "failed"):
            finished = receipt.get("finished_s")
            if _time_number(finished) and finished <= now:
                observe(identity, receipt, finished)
                reservations = job.get("starts")
                if "origin" not in receipt and receipt["outcome"] != "failed" and isinstance(reservations, list) and reservations:
                    observe(identity, {"started_s": reservations[-1]}, finished)
        elif job.get("state") == "running" and "start_receipt" not in job:
            observe(identity, {"started_s": job.get("updated_s")}, now)

    folder = root / "logs" / "training" / "learning_hours"
    first, last = int(start // 3600) * 3600, int(now // 3600) * 3600
    for hour in range(first, last + 3600, 3600):
        snapshot = _read(folder / f"{hour}.json")
        observed, starts = snapshot.get("observed_s"), snapshot.get("starts")
        if not (snapshot.get("schema") == 1 and snapshot.get("hour_s") == hour and _time_number(observed)
                and hour <= observed < hour + 3600 and observed <= now):
            continue
        if isinstance(starts, list):
            sampled |= start <= observed
            for job in starts:
                observe(_audit_attempt(job, "attempt"), job, observed)
        completed = snapshot.get("completed")
        for job in completed if isinstance(completed, list) else ():
            identity = _audit_attempt(job, "attempt")
            if identity is not None and isinstance(receipt := job.get("receipt"), dict):
                finished = receipt.get("finished_s")
                if _time_number(finished) and finished <= observed:
                    observe(identity, receipt, finished)

    for row in _manual_rounds(root):
        observe((f"manual:{row.get('started_s')}", 1), row, now)

    for origins in seen.values():
        counts[next(iter(origins)) if len(origins) == 1 else "unknown"] += 1
    counts["worker"] = None   #  timestamps acceptance, not the worker's actual start.
    finished = _finished_parts_24h(root, start, now)
    return {"start_s": start, "end_s": now, "starts_by_origin": counts if sampled or seen else None,
            "finished_by_pc": finished, "evidence_status": "partial" if sampled or seen or finished else "unavailable"}


def learning_audit(root: Path, now: Optional[float] = None) -> Dict[str, Any]:
    """Audit the first day of retained  evidence. Hourly snapshots replace earlier polls."""
    hour_s, expected = 3600, 24
    view = {"status": "partial", "start_s": None, "end_s": None, "activation_source": None,
            "observed_hours": 0, "expected_hours": expected, "closing_poll_s": None,
            "starts": dict.fromkeys(("automatic", "owner", "unknown"), 0), "manual_starts": 0,
            "finished": 0, "waits": [], "missing": []}
    missing = view["missing"]
    now = time.time() if now is None else now
    activation = _read(root / "state" / "b189_activation.json")
    start, source = activation.get("activated_s"), activation.get("source")
    if not (_time_number(start) and 0 < start <= now and isinstance(source, str) and source.strip()):
        missing.append("Verified scheduler activation time and source are missing.")
        return view
    end = start + expected * hour_s
    view.update(start_s=start, end_s=end, activation_source=source.strip())

    def in_window(stamp):
        return _time_number(stamp) and start <= stamp < end and stamp <= now

    starts, finished, waits, job_waits, hours = {}, set(), {}, {}, set()
    manual = set()
    has_job_waits = False

    def started(key, origin):
        origins = starts.setdefault(key, set())
        if origin == "owner_force":
            origins.add("owner")
        elif origin in ("automatic", "scheduler", "retry", "worker"):
            origins.add("automatic")

    def explicit_start(key, receipt, observed):
        if isinstance(receipt, dict) and in_window(receipt.get("started_s")) and receipt["started_s"] <= observed:
            started(key, receipt.get("origin"))

    def terminal(receipt):
        return isinstance(receipt, dict) and receipt.get("outcome") in ("done", "skipped", "failed")

    for row in _manual_rounds(root):
        if in_window(row.get("started_s")):
            key = (f"manual:{row['started_s']}", 1)
            manual.add(key)
            if in_window(row.get("finished_s")) and row["started_s"] <= row["finished_s"]:
                finished.add(key)

    # Current records can prove a worker start or corroborate its latest reservation with a terminal receipt.
    # A queued reservation or a failed receipt alone does not establish that work started.
    jobs = poll_jobs(root, start)
    if not jobs and not jobs_migrated(root) and _read_object(root / "state" / "jobs.json") is None:
        missing.append("Scheduler job records are unavailable. Counts use retained hourly evidence.")
    for job in (jobs or {}).values():
        if (key := _audit_attempt(job, "attempts")) is None:
            continue
        receipt = job.get("receipt")
        explicit_start(key, job.get("start_receipt"), now)
        if job.get("state") == "running" and "origin" not in job and in_window(job.get("updated_s")):
            started(key, job.get("source"))
        if job.get("state") in ("done", "skipped", "failed") and terminal(receipt) and in_window(receipt.get("finished_s")):
            finished.add(key)
            explicit_start(key, receipt, receipt["finished_s"])
            reservations = job.get("starts")
            if ("origin" not in receipt and receipt["outcome"] in ("done", "skipped")
                    and isinstance(reservations, list) and reservations
                    and in_window(reservations[-1]) and reservations[-1] <= receipt["finished_s"]):
                started(key, receipt.get("source", job.get("source")))

    folder = root / "logs" / "training" / "learning_hours"
    invalid = 0
    first_hour, final_hour = int(start // hour_s) * hour_s, int(end // hour_s) * hour_s
    receipt_hours = list(range(first_hour, final_hour + hour_s, hour_s))
    if now >= final_hour + hour_s:
        receipt_hours.extend(sorted(int(path.stem) for path in folder.glob("*.json")
                                    if path.stem.isascii() and path.stem.isdecimal()
                                    and final_hour < int(path.stem) <= now))
    for hour in receipt_hours:
        path = folder / f"{hour}.json"
        snapshot = _read(path)
        observed, poll, completed = (snapshot.get(field) for field in ("observed_s", "observation", "completed"))
        reason = poll.get("reason") if isinstance(poll, dict) else None
        if not (snapshot.get("schema") == 1 and snapshot.get("hour_s") == hour and _time_number(observed)
                and hour <= observed < hour + hour_s and observed <= now and isinstance(poll, dict)
                and isinstance(reason, str) and reason.strip() and isinstance(completed, list)):
            invalid += hour <= final_hour and path.is_file()
            continue
        for job in completed:
            if (key := _audit_attempt(job, "attempt")) is not None:
                receipt = job.get("receipt")
                if terminal(receipt) and _time_number(receipt.get("finished_s")) and receipt["finished_s"] <= observed:
                    explicit_start(key, receipt, receipt["finished_s"])
                    if in_window(receipt["finished_s"]):
                        finished.add(key)
        if isinstance(snapshot.get("starts"), list):
            for job in snapshot["starts"]:
                if (key := _audit_attempt(job, "attempt")) is not None:
                    explicit_start(key, job, observed)
        if isinstance(snapshot.get("ready_waits"), list) and observed >= start:
            has_job_waits = True
            for row in snapshot["ready_waits"]:
                if not isinstance(row, dict):
                    continue
                job_id, why, first, last, dispatch = (row.get(field) for field in
                    ("job_id", "reason", "ready_since_s", "last_s", "dispatch_s"))
                if not (isinstance(job_id, str) and job_id and isinstance(why, str) and why
                        and in_window(first) and in_window(last) and first <= last <= observed):
                    continue
                linked = in_window(dispatch) and last <= dispatch <= observed
                elapsed = dispatch - first if linked and not row.get("eligibility_interrupted") else None
                job_waits[(job_id, first, why)] = {"job_id": job_id, "reason": why, "first_s": first, "last_s": last,
                                                  "dispatch_s": dispatch if linked else None, "delay_s": elapsed}
        if observed >= end:
            view["closing_poll_s"] = observed
            break
        if not in_window(observed):
            continue
        hours.add(int((observed - start) // hour_s))
        launched = poll.get("launched")
        if (key := _audit_attempt(launched, "attempt")) is not None and "origin" not in launched:
            # Legacy polls had no child start receipt.
            started(key, launched.get("source", "automatic"))
        elif not launched:
            row = waits.setdefault(reason, {"reason": reason, "first_s": observed, "last_s": observed, "delay_s": None})
            row["last_s"] = observed

    for origins in starts.values():
        view["starts"][next(iter(origins)) if len(origins) == 1 else "unknown"] += 1
    view.update(observed_hours=len(hours), finished=len(finished), manual_starts=len(manual),
                waits=list(job_waits.values() if has_job_waits else waits.values()),
                evidence_note="Counts use retained records. Job waits link the first observed readiness to dispatch. "
                              "Readiness between polls or while Training held the lock is unobserved.")
    if has_job_waits:
        view["poll_waits"] = list(waits.values())
    if invalid:
        missing.append(f"{invalid} hourly receipts are unreadable or outside their recorded hour.")
    if len(hours) < expected:
        missing.append(f"{expected - len(hours)} activation-hour slots lack a retained poll.")
    if now < end:
        missing.append("The first 24 hours are still in progress.")
    elif view["closing_poll_s"] is None:
        missing.append("A retained poll at or after the 24-hour boundary is missing.")
    if not missing:
        view["status"] = "complete"
    if waits and not has_job_waits:
        missing.append("Eligible delay is unavailable because the receipts do not link eligibility to a specific dispatch.")
    return view


def _summary_workers(root, worker_farm):
    """Keep the Home worker bar current without rebuilding the saved farm results."""
    from tools.worker_farm import controller, spool

    now = time.time()
    status, active = current_training(root)
    own = worker_farm.get("coordinator")
    machines = [{**entry, "response_s": now, "state": "coordinator" if active else "idle" if status is not None else "unavailable",
                 "task": status.get("step") if active else None}
                if entry["role"] == own else entry for entry in worker_farm.get("machines", ())]
    worker_farm = {**worker_farm, "machines": machines, "heartbeat_ttl_s": controller.STEAL_S}
    pool = worker_farm.get("pool")
    if not pool:
        return worker_farm
    reading = controller.validated(root)
    farm, _ = reading
    if not farm or farm["schema"] != controller.POOL_SCHEMA:
        return {**worker_farm, "pool": {**pool, "checked_s": now, "devices": [
            {**row, "last_contact_s": None, "running": None} for row in pool["devices"]]}}
    share, peers = farm["share"], farm["peers"]
    leases = controller._leased(share, peers, now)
    stages = controller.training_status(root, reading, leases=leases)["stages"]
    active = {r["dispatch"] for r in stages if r.get("current") and not r.get("finished") and r.get("dispatch")}
    devices = []
    for row in pool["devices"]:
        role = row["role"]
        if row["status"] == "approved" and role in peers:
            beat = controller._read_beat(share, role)
            at = beat.get("at")
            work = [(kind, dispatch, count) for (worker, kind, _, dispatch), count in leases.items() if worker == role]
            sync = _read(spool.lane(share, role, "outbox") / "pool-sync.json")
            try:
                slots = controller.room(beat) if beat.get("eligible") is True else 0
                if type(beat.get("slots")) is int:
                    slots = max(0, min(slots, beat["slots"]))
            except (TypeError, ValueError, OverflowError):
                slots = 0
            row = {**row, "last_contact_s": at, "release": beat.get("release"),
                   "online": controller._within(at, now, controller.STEAL_S),
                   "connection": _pool_connection(controller, at, now),
                   "slots": slots, "eligible": beat.get("eligible") is True,
                   "running": sum(count for _, _, count in work), "work": sorted({kind for kind, _, _ in work}),
                   "current_units": sum(count for _, dispatch, count in work if dispatch in active),
                   "data": {**(row.get("data") or {}), "state": sync.get("state")}}
        elif row["status"] == "approved":
            row = {**row, "last_contact_s": None, "running": None, "current_units": None}
        devices.append(row)
    listener = _read(root / spool.POOL_LISTENER)
    service_at = listener.get("last_contact_s")
    service = {**(pool.get("service") or {}), "last_contact_s": service_at,
               "state": _pool_connection(controller, service_at, now)}
    return {**worker_farm, "stages": stages, "pool": {**pool, "checked_s": now, "devices": devices, "service": service}}


def training_summary(root: Path, worker_farm: Dict[str, Any], *, fresh_workers=False) -> Dict[str, Any]:
    """The fields Live and Demo show from Training, independent of the full report."""
    return {"worker_farm": _summary_workers(root, worker_farm) if fresh_workers else worker_farm,
            "version_trace": _version_trace(root),   # freeze -> offer -> admission -> first ENTER/SKIP
            "replay_store": _read(root / "logs" / "training" / "replay_store.json")}


def _selector_mix_counts(situations, counts):
    if not isinstance(situations, dict):
        return
    for situation, strategies in situations.items():
        if not isinstance(strategies, dict):
            continue
        for strategy, exits in strategies.items():
            if not isinstance(exits, dict):
                continue
            for exit_id, count in exits.items():
                if type(count) is int and count > 0:
                    key = situation, strategy, exit_id
                    counts[key] = counts.get(key, 0) + count


def demo_selector_learning(root: Path) -> Dict[str, Any]:
    """Join current paper account totals to the Training round's mature evidence."""
    board = _read(root / "logs" / "paper_lab" / "board.json")
    report = _read(root / "logs" / "training" / "demo_selector_learning.json")
    if not report and isinstance(board.get("selector_learning"), dict):
        report = board["selector_learning"]
    accounts, current, windows = {}, {}, {}
    board_rows = board.get("accounts")
    for row in board_rows if isinstance(board_rows, list) else ():
        if not isinstance(row, dict) or row.get("selector_mode") not in ("strict", "learn"):
            continue
        name, model = row.get("name"), row.get("selector_model")
        if not isinstance(name, str) or not isinstance(model, str):
            continue
        accounts[name] = {"name": name, "model": model, "mode": row["selector_mode"],
                          "trades": row.get("trades"), "net_usd": _number(row.get("net_closed")),
                          "wait": row.get("selector_wait"), "since_ms": row.get("since_ms")}
        if isinstance(row.get("selector_mix"), dict):
            _selector_mix_counts(row["selector_mix"], current.setdefault(name, {}))
            stated = row.get("selector_mix_window")
            if isinstance(stated, dict):
                windows[name] = (stated.get("first_ms"), stated.get("last_ms"))
    mature = {}
    versions = report.get("paper_results")
    for version in versions if isinstance(versions, list) else ():
        if not isinstance(version, dict) or not isinstance(name := version.get("account"), str):
            continue
        if name not in accounts:
            accounts[name] = {"name": name, "model": version.get("model"), "mode": version.get("mode")}
        _selector_mix_counts(version.get("situations"), mature.setdefault(name, {}))
        first, last = version.get("first_ms"), version.get("last_ms")
        if name not in current and type(first) is int and type(last) is int and 0 < first <= last:
            previous = windows.get(name, (first, last))
            windows[name] = (min(first, previous[0]), max(last, previous[1]))
    counts = report.get("accounts_added")
    rounds = report.get("recent_rounds")
    history = [row for row in rounds if isinstance(row, dict) and isinstance(row.get("accounts_added"), dict)
               and isinstance(row.get("round"), str) and type(row.get("as_of_ms")) is int] if isinstance(rounds, list) else []
    for name, account in accounts.items():
        added = counts.get(name, 0) if isinstance(counts, dict) else 0
        account["rows_added"] = added if report.get("state") == "published" else None
        account["fit_state"] = report.get("state")
        since = account.get("since_ms")
        account["learning_history"] = [{"round": row["round"], "as_of_ms": row["as_of_ms"],
                                        "state": row.get("state"),
                                        "rows_added": row["accounts_added"].get(name, 0) if row.get("state") == "published" else None}
                                       for row in history
                                       if type(since) is not int or row["as_of_ms"] >= since]
        account["mix_is_mature"] = name not in current
        mix = current.get(name, mature.get(name, {}))
        totals = {}
        for (situation, _strategy, _exit), n in mix.items():
            totals[situation] = totals.get(situation, 0) + n
        account["mix_window"] = windows.get(name)
        account["mix"] = [{"situation": k[0], "strategy": k[1], "exit": k[2], "trades": n, "situation_trades": totals[k[0]]}
                          for k, n in sorted(mix.items(), key=lambda item: (item[0][0], -item[1], item[0]))]
    if not accounts and not report:
        return {}
    return {"accounts": sorted(accounts.values(), key=lambda row: (str(row.get("model") or ""), str(row.get("mode") or ""))),
            "round": report.get("round"), "as_of_ms": report.get("as_of_ms"), "reason": report.get("reason"),
            "state": report.get("state"), "promotion": report.get("promotion"), "loss_causes": report.get("loss_causes"),
            "mature_trades": report.get("mature_trades"), "replacements": report.get("replacement_lineage")}


RESEARCH_EVIDENCE_FILES = (
    ("logs/training/training_input_coverage.json", "Training input coverage"),
    ("logs/training/factorial.json", "Entry and exit comparison"),
    ("logs/training/attribution.json", "Research attribution"),
    ("logs/training/cycle.json", "Paired Demo and trials"),
    ("logs/training/demo_feedback.json", "Demo feedback"),
    ("logs/training/selector_drift.json", "Selector drift"),
    ("logs/checks/checks.json", "Drift observation and calibration"),
)


def _evidence_pins(pins):
    out = {}
    if not isinstance(pins, dict):
        return out
    for key, value in list(pins.items())[:24]:
        entries = value.items() if isinstance(value, dict) else [("", value)]
        for field, pin in list(entries)[:12]:
            if isinstance(pin, str) or type(pin) in (int, float) and -1e20 < pin < 1e20:
                name = f"{key} · {field}" if field else str(key)
                out[name[:100]] = str(pin)[:180]
            if len(out) >= 24:
                return out
    return out


def research_evidence(root: Path, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Project only structured, dated measurements and reasons from named saved reports."""
    now = time.time() if now is None else now
    rows = []
    for location, title in RESEARCH_EVIDENCE_FILES:
        path = root / location
        try:
            path.resolve().relative_to(root.resolve())
            exists = path.is_file() and not path.is_symlink()
            bounded = exists and path.stat().st_size <= 2 * 1024 * 1024
        except (OSError, ValueError):
            exists = bounded = False
        report = _read(path) if bounded else {}
        audit = report.get("audit")
        if path.name == "checks.json":
            checks = report.get("checks")
            drift = checks.get("C18") if isinstance(checks, dict) else None
            audit = drift.get("audit") if isinstance(drift, dict) else None
        entries = [audit] if isinstance(audit, dict) else audit if isinstance(audit, list) and len(audit) <= 64 else []
        found = set()
        for item in entries:
            if not isinstance(item, dict) or type(item.get("schema")) is not int or item["schema"] != 1:
                continue
            ident, status, seen = (item.get(k) for k in ("id", "status", "source_s"))
            if (not _stage_id(ident) or ident in found or status not in ("recorded", "wait", "unverified", "failed")
                    or seen is not None and (not _time_number(seen) or not 0 < seen <= now + 2)
                    or status == "recorded" and seen is None):
                continue
            found.add(ident)
            row = {key: value[:360] for key in ("title", "reason", "dependency", "source_kind", "owner")
                   if isinstance(value := item.get(key), str) and value.strip()}
            row.update(id=f"{path.stem}:{ident}", report=path.name, title=row.get("title", title), status=status, source_s=seen)
            facts = item.get("facts")
            if isinstance(facts, dict):
                facts = [{**fact, "name": name} for name, fact in list(facts.items())[:64] if isinstance(fact, dict)]
            row["facts"] = [{"name": fact["name"][:120], "unit": fact["unit"][:60], "value": fact["value"]}
                            for fact in facts[:64] if isinstance(fact, dict) and isinstance(fact.get("name"), str)
                            and isinstance(fact.get("unit"), str) and type(fact.get("value")) in (int, float)
                            and -1e20 < fact["value"] < 1e20] if isinstance(facts, list) else []
            row["pins"] = _evidence_pins(item.get("pins"))
            if path.name == "factorial.json" and status != "failed" and isinstance(report.get("arms"), list):
                for arm in report["arms"][:4]:
                    stress = arm.get("stress") if isinstance(arm, dict) else None
                    value = stress.get("net_bps_per_opportunity") if isinstance(stress, dict) else None
                    if isinstance(arm, dict) and isinstance(arm.get("name"), str) and type(value) in (int, float) and -1e20 < value < 1e20:
                        row["facts"].append({"name": f"Observed {arm['name'][:100]}", "value": value, "unit": "net bps per opportunity"})
            if item.get("freshness") in ("fresh", "stale", "unknown"):
                row["freshness"] = item["freshness"]
            rows.append(row)
        if not found:
            why = ("No dated structured evidence in the saved report." if report else
                   "The saved evidence report could not be verified." if exists else "The evidence report has yet to be saved.")
            row = {"id": path.stem, "title": title, "status": "wait", "reason": why,
                   "dependency": "A matching report from the scheduled evidence stage.", "report": path.name}
            if report and path.parent.name == "training" and (saved := _step_report(path.parent, path.name, 0, now)):
                row.update(source_s=saved["recorded_s"], source_kind="Saved report", saved_report=path.name)
                if path.name == "demo_feedback.json" and isinstance(report.get("made"), str) and (result := _demo_feedback_result(report)):
                    accounts, summary = result
                    row.update(status="recorded", reason=f"{accounts:,} accounts reported. {summary}.",
                               scope_note="Structured research evidence is assessed separately.")
                    row.pop("dependency", None)
            rows.append(row)
    rows.extend(_worker_timing_evidence(root, now))
    return rows


def _worker_timing_evidence(root: Path, now: float) -> List[Dict[str, Any]]:
    path = Path(LEGACY)
    latest = {}
    try:
        for row in iter_attempts(root, since=now - 86400, until=now, outcome="accepted"):
            machine, timing = row.get("machine"), row.get("timing")
            if (not isinstance(machine, str) or not re.fullmatch(r"[\w.-]{1,48}", machine)
                    or row.get("outcome") != "accepted" or row.get("accepted") is not True or not isinstance(timing, dict)):
                continue
            ended, elapsed, compute, overhead = (timing.get(k) for k in
                ("accepted_s", "lease_to_accept_s", "worker_compute_s", "mixed_overhead_s"))
            if (all(_time_number(value) for value in (ended, elapsed, compute, overhead))
                    and 0 <= now - ended <= 86400 and math.isclose(elapsed, compute + overhead, abs_tol=.01)
                    and ended > latest.get(machine, {}).get("source_s", 0)):
                latest[machine] = {"id": f"worker-timing:{machine}", "title": f"Accepted worker timing · {machine}",
                    "status": "recorded", "source_s": ended, "source_kind": "Accepted remote work receipt", "report": path.name,
                    "reason": "One measured result. Mixed overhead includes queue, transfer and collection.",
                    "facts": [{"name": label, "unit": "s", "value": value} for label, value in
                              (("Issue to acceptance", elapsed), ("Worker compute", compute), ("Mixed overhead", overhead))]}
    except OSError:
        pass
    return list(latest.values()) or [{"id": "worker-timing", "title": "Accepted worker timing", "status": "wait", "report": path.name,
        "reason": "No recent accepted remote result with a verified issue and compute time was found in the receipt window.",
        "dependency": "A matched worker result from an authorized scheduled round."}]


def build(root: Path = ROOT, *, worker_farm: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The whole page, from the files as they are now."""
    from engine.learning.learning_round import TOP_COINS

    root = Path(root)
    selector = _read(root / "logs" / "training" / "strategy_selector.json")
    accounting = selector.get("opportunity_accounting")
    checked_s = time.time()
    sources = {}
    saved = {}
    train = root / "logs" / "training"
    for field in ("adaptation", "experience", "random_entry", "bootstrap", "input_months",
                  "situation_map", "fragility", "loss_review", "evolve", "switch", "cycle"):
        path = train / f"{field}.json"
        try:
            stamp = path.stat()
            payload = _read_object(path)
            if payload is None or path.stat().st_mtime_ns != stamp.st_mtime_ns:
                raise ValueError("Unreadable or changing result")
        except FileNotFoundError:
            sources[field] = {"state": "missing"}
        except (OSError, ValueError):
            sources[field] = {"state": "unavailable"}
        else:
            sources[field] = {"state": "saved", "recorded_s": stamp.st_mtime}
            saved[field] = payload
    cycle = saved.get("cycle") or {}
    return {"made": time.strftime("%Y-%m-%d %H:%M", time.localtime(checked_s)), "checked_s": checked_s,
            "result_sources": sources, "ranked_coin_limit": TOP_COINS,
            **rounds(root), "without_account": _without_account(root, checked_s), "comparison": comparison(root),
            "walk_forward": walk_forward(root), "champions": champions(root), "agents": agents(root),
            "tuning": tuning(root), "adaptation": saved.get("adaptation", {}),
            "experience": saved.get("experience", {}), "random_entry": saved.get("random_entry", {}),
            "risk": [r for r in (saved.get("bootstrap") or {}).get("rows") or []
                     if isinstance(r, dict) and r.get("losing_streak") is not None],
            **{field: saved.get(field, {}) for field in ("input_months", "situation_map", "fragility", "loss_review", "evolve", "switch")},
            **training_summary(root, training_workers(root) if worker_farm is None else worker_farm),
            "learning_audit": learning_audit(root),   # first-day scheduler evidence
            "research_evidence": research_evidence(root),
            "demo_selector_learning": demo_selector_learning(root),
            "learning_24h": learning_24h(root),   # rolling observed starts and PC completions
            "step_times": step_times(root),   # minutes per step, the last rounds, the 4-hour target
            "selector_opportunities": accounting.get("said") if isinstance(accounting, dict) else None,
            "selector_opportunities_s": (_step_report(train, "strategy_selector.json", 0, checked_s) or {}).get("recorded_s"),
            "cycle": cycle.get("said"), "cycle_s": sources["cycle"].get("recorded_s"),
            "research": (cycle.get("research") or {}).get("lines"),
            "accountability": _accountability(root),   # research batches, work per PC, Live days apart
            "schedule": _schedule(root),   # the steps that run every other round or weekly: last and next
            "bench": _bench(root)}   # the benched challengers and the lines said (the schedule card lists them)


def _without_account(root: Path, now: float) -> List[Dict[str, Any]]:
    """Report unfinished Demo account creation for completed training work."""
    from engine.demo import places

    return [{"round_id": ident, "completed_s": at and at / 1000, "why": why, "fault": fault} for ident, at, why, fault in places.without_account(root, now * 1000)]


def _version_trace(root: Path) -> str:
    try:
        from tools import version_trace
        return version_trace.said(_read(root / "logs" / "paper_lab" / "version_trace.json"))
    except Exception:  # noqa: BLE001  the page shows the rest
        return "Version trace unavailable"


def _accountability(root):
    """the plain lines of the saved research report (written hourly and after a finished job), or None."""
    report = _read(root / "logs" / "training" / "research_report.json")
    if not report:
        return None
    from tools import research_report

    try:
        return {"made_s": report.get("made_s"), "lines": research_report.said(report)}
    except (KeyError, TypeError, ValueError, AttributeError):
        return {"made_s": report.get("made_s"), "lines": ["Research report: the saved file could not be read."]}


def _bench(root: Path) -> Dict[str, Any]:
    try:
        from tools import bench
        return bench.page(root)
    except Exception:  # noqa: BLE001  the page shows the rest
        return {"benched": [], "lines": []}


def _schedule(root: Path) -> List[Dict[str, Any]]:
    try:
        import auto_train   # the desk's root is on the path for the dashboard and the tools
        return auto_train.schedule(root)
    except Exception:  # noqa: BLE001  the page shows the rest
        return []
