"""The Training page's Live view: the simulated trades a round has written, added up per strategy, coin and month.

A round writes ``logs/training/outcome_store/<coin>/<exit>/<YYYY-MM>_...csv.gz``: thousands of files, gigabytes. A poll
never opens them. One background thread, alive only while somebody looks, reads one coin-month at a time, rests as long
as the read took, and keeps the totals in ``logs/training/live_view_history/<round id>.json.gz``. A page opened later, or
after a restart, starts from that file.

A trade is counted once: its profit after costs is the mean over the exits read for it (``net_bps``, fixed costs already
off). Results are in dollars with $100 in every trade. Which files belong to the running round: see ``_wanted``.
Later rounds replace files, so an old round without totals and without files has nothing to show and is not listed.
"""
from __future__ import annotations

import gzip
import json
import logging
import math
import os
import re
import threading
import time
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from dashboard.compass_steps import _receipt
from dashboard.engine_view import _at, _count, _cut, _date, _fields, _number, _text, _window, adds_up, exam_progress, fits, is_its_report, live_exam_result, six_markets
from dashboard.training_page import _attempt_outcome, _compass_log_id, _compass_status_id, _failed_round, current_training
from engine.learning import compass_windows
from state import atomic_write
from tools.desk_db import read_round_results

STORE = Path("logs") / "training" / "outcome_store"
HISTORY_DIR = Path("logs") / "training" / "live_view_history"
ROUND_ID = re.compile(r"[0-9]{1,16}\Z")
COIN = re.compile(r"[A-Z0-9]{2,32}\Z")
STRAT = re.compile(r"[A-Za-z0-9_]{1,40}\Z")
FILE_NAME = re.compile(r"([0-9]{4}-[0-9]{2})_([0-9]+)_[A-Za-z0-9]+\.csv\.gz\Z")
READ_ERRORS = (EOFError, zlib.error, OSError, ValueError)
LOOKING_S = 60    # the reader stops this long after the last poll
QUIET_S = 60      # a coin-month that is still being written waits
SAVE_S = 60
RESCAN_S = 20

_lock = threading.Lock()
_totals: Dict[str, Dict[str, Any]] = {}   # round id -> {"units": {"COIN/YYYY-MM": [stamp, {strategy: [bps, trades, wins]}]}, "found", "rev"}
_views: Dict[str, tuple] = {}
_reader: Optional[threading.Thread] = None
_asked_at = 0.0
_reader_error = False


def reset() -> None:
    """Drop the memory and stop the reader. Tests call this; the running server does not."""
    global _asked_at, _reader_error
    _asked_at = 0.0
    _reader_error = False
    if _reader is not None:
        _reader.join(10)
    with _lock:
        _totals.clear()
        _views.clear()


def _clean_round_id(round_id: Optional[str]) -> str:
    text = str(round_id or "").strip()
    return text if ROUND_ID.fullmatch(text) else "live"


def _ended_s(status: Dict[str, Any], started: float) -> Optional[float]:
    """When the round's own records say it ended; None when no record holds an end."""
    finished = (status.get("verdict") or {}).get("finished_s")
    if isinstance(finished, (int, float)) and finished >= started:
        return float(finished)
    ends = [pair[1] for pair in (status.get("timings") or {}).values()
            if isinstance(pair, list) and len(pair) >= 2 and isinstance(pair[1], (int, float))]
    return float(max(ends)) if ends else None


def _rounds(root: Path) -> tuple:
    """A current writer's replay and dated retained attempts."""
    checkpoint, active = current_training(root)
    status = checkpoint or {}
    rows, started = [], status.get("started_s")
    resume = status.get("resume") if isinstance(status.get("resume"), dict) else {}
    first = resume.get("id")
    running_compass = None
    if isinstance(started, (int, float)):
        attempt = {"outcome": status.get("state"), "message": (status.get("verdict") or {}).get("message")}
        end = _ended_s(status, started) if status.get("state") in ("completed", "paused", "winner", "kept", "nothing") else None
        if active or end is not None and not _failed_round(attempt):
            begin = float(first) if isinstance(first, (int, float)) else float(started)
            compass = _compass_status_id(status)
            running_compass = compass if active else None
            rows.append({"id": str(int(begin)), "started_s": begin, "ended_s": None if active else end, "compass": compass,
                         "state": _attempt_outcome(attempt)})
    for row in sorted(read_round_results(root), key=lambda r: r.get("started_s") or 0, reverse=True):
        a, b = row.get("started_s"), row.get("finished_s")
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a) or str(int(a)) in {r["id"] for r in rows}:
            continue
        told = row if isinstance(row.get("outcome"), str) else row["verdict"] if isinstance(row.get("verdict"), dict) else {}
        compass = _compass_log_id(row.get("log"))
        if _failed_round(told) or any(row["compass"] and row["compass"] == compass and a == started for row in rows):
            continue   # the operator: failed rounds never show on the dashboard
        if running_compass and compass == running_compass:
            continue   # the paused attempt of the round that is running again
        rows.append({"id": str(int(a)), "started_s": float(a), "ended_s": float(b), "compass": compass,
                     "state": _attempt_outcome(told)})
    return checkpoint, rows


def _held(root: Path, rid: str) -> Dict[str, Any]:
    """The totals of one round, from memory or its saved file."""
    held = _totals.get(rid)
    if held is None:
        units = {}
        try:
            with gzip.open(root / HISTORY_DIR / f"{rid}.json.gz", "rt", encoding="utf-8") as fh:
                units = json.load(fh).get("units") or {}
        except READ_ERRORS:
            pass   # none saved yet, or the older kind of file without totals
        held = _totals.setdefault(rid, {"units": units, "found": len(units) or None, "rev": 0})
    return held


def _scan(home: Path) -> Dict[str, list]:
    """{"COIN/YYYY-MM": [(written_s, size, exit, start, path)]} of the whole store: names and times only."""
    found = defaultdict(list)
    for coin in os.scandir(home):
        if not COIN.fullmatch(coin.name) or not coin.is_dir():
            continue
        for kind in os.scandir(coin.path):
            if not kind.is_dir():
                continue
            for f in os.scandir(kind.path):
                name = FILE_NAME.fullmatch(f.name)
                if name:
                    st = f.stat()
                    found[f"{coin.name}/{name[1]}"].append((st.st_mtime, st.st_size, kind.name, name[2], f.path))
    return found


def _own(root: Path, compass: Optional[str]) -> Optional[tuple]:
    """What a round says is its own: (the exits it reads, the files its finished months name, its finished old
    coin-months). None: no plan. A reused file keeps the write time of the round that made it."""
    folder = root / "logs" / "training" / "compass" / (compass or "none")

    def read(path):
        try:
            return json.loads(path.read_bytes())
        except (OSError, ValueError):
            return {}
    plan = read(folder / "outcome-plan.json")
    named = {name.split("/", 1)[1] for path in folder.glob("outcome-????-??.json")
             for name in read(path).get("publication", {}).get("units", ())}
    parts = {name.split("/", 1)[1].split("_")[0] for name in read(folder / "fit-history.json").get("parts", ())}
    return ({unit.split("/")[2] for units in plan.values() for unit in units}, named, parts) if plan else None


def _wanted(found: Dict[str, list], row: Dict[str, Any], own: Optional[tuple]) -> Dict[str, tuple]:
    """This round's files per coin-month, with a stamp that changes when they do: of the exits it reads, what was written
    while it ran and what it says it reused. An older round without a plan: all that was written while it ran."""
    end, (exits, named, parts) = row["ended_s"] or float("inf"), own or ((), (), ())
    if own is None and row["ended_s"] is None:
        return {}
    out = {}
    for unit, files in found.items():
        newest = {}   # a file made again under a new key replaces the one before; the one the round names goes first
        for told, f in sorted((f"{unit.split('/')[0]}/{f[2]}/{Path(f[4]).name}" in named, f) for f in files
                              if f[0] <= end and (own is None or f[2] in exits)):
            if told or unit in parts or f[0] >= row["started_s"]:
                newest[f[2:4]] = f
        if newest:
            mine = list(newest.values())
            out[unit] = ([len(mine), sum(f[1] for f in mine), int(max(f[0] for f in mine))], [f[4] for f in mine])
    return out


def _read(paths: List[str]) -> Dict[str, list]:
    """{strategy: [sum of bps, trades, trades that earned]} of one coin-month, every trade once."""
    trades: Dict[tuple, list] = {}
    for path in paths:
        with open(path, "rb") as fh:
            data = gzip.decompress(fh.read())
        for line in data.split(b"\n"):
            part = line.split(b",", 4)
            if len(part) < 4 or line[:1] == b"#":
                continue
            net = float(part[3])
            if math.isfinite(net):
                slot = trades.setdefault((part[0], part[1], part[2]), [0.0, 0])
                slot[0] += net
                slot[1] += 1
    out: Dict[str, list] = {}
    for (strategy, _side, _at), (total, count) in trades.items():
        row = out.setdefault(strategy.decode(), [0.0, 0, 0])
        row[0] += total / count
        row[1] += 1
        row[2] += total > 0
    return {name: [round(row[0], 2), *row[1:]] for name, row in out.items() if STRAT.fullmatch(name)}


def _save(root: Path, rid: str, held: Dict[str, Any]) -> None:
    body = json.dumps({"round_id": rid, "units": held["units"]}, separators=(",", ":")).encode()
    atomic_write(root / HISTORY_DIR / f"{rid}.json.gz", gzip.compress(body, 6, mtime=0))


def _pass(root: Path) -> bool:
    """Read what is new, the newest round first. False when an old round was left half-way, to look at the running one again."""
    start = time.monotonic()
    found, done = _scan(root / STORE) if (root / STORE).is_dir() else {}, True
    for row in _rounds(root)[1]:
        if _engine_round(_folder(root, row["compass"])):
            continue
        own = _own(root, row["compass"])
        wanted = _wanted(found, row, own)
        with _lock:
            held = _held(root, row["id"])
        expected = set(wanted) | {
            f"{coin}/{name[:7]}" for coin, _exit, name in (path.split("/") for path in (own[1] if own else ()))}
        missing = set()
        if own and row["ended_s"] is None:
            present = {"/".join(Path(path).parts[-3:]) for _, paths in wanted.values() for path in paths}
            missing = {f"{coin}/{name[:7]}" for coin, _exit, name in (path.split("/") for path in own[1] - present)}
        with _lock:
            held["wanted"] = expected
            held["found"] = len(held["units"].keys() | expected)
            held["missing"] = missing | (expected - wanted.keys() - held["units"].keys())
            bad = held.setdefault("bad", {})
        if row["ended_s"]:   # what was saved while it ran stays: a later round may have replaced some of its files
            wanted = {unit: got for unit, got in wanted.items() if unit not in held["units"] or got[0][0] > held["units"][unit][0][0]}
        todo = sorted(((stamp[2], unit) for unit, (stamp, _) in wanted.items()
                       if stamp not in (held["units"].get(unit, [None])[0], bad.get(unit))), reverse=True)
        saved_at, changed = time.monotonic(), False
        for written, unit in todo:
            if time.monotonic() - _asked_at > LOOKING_S:
                break
            if row["ended_s"] and time.monotonic() - start > SAVE_S:
                done = False
                break
            if time.time() - written < QUIET_S:
                continue
            began, (stamp, paths) = time.perf_counter(), wanted[unit]
            try:
                got = _read(paths)
            except READ_ERRORS:
                with _lock:
                    bad[unit] = stamp   # replaced or damaged: skipped until it changes
                continue
            with _lock:
                bad.pop(unit, None)
                held["units"][unit] = [stamp, got]
                held["rev"] += 1
            changed = True
            if time.monotonic() - saved_at > SAVE_S:
                _save(root, row["id"], held)
                saved_at, changed = time.monotonic(), False
            time.sleep(time.perf_counter() - began)   # half of one core at most: a round may be running
        if changed:
            _save(root, row["id"], held)
    return done


def _run(root: Path) -> None:
    global _reader_error
    while time.monotonic() - _asked_at < LOOKING_S:
        try:
            done = _pass(root)
            _reader_error = False
            if not done:
                continue
        except Exception:  # noqa: BLE001  the page keeps what it has; the next look tries again
            _reader_error = True
            logging.getLogger(__name__).exception("Live view could not read the round")
        wake = time.monotonic() + RESCAN_S
        while time.monotonic() < wake and time.monotonic() - _asked_at < LOOKING_S:
            time.sleep(0.2)


def _look(root: Path) -> None:
    """Somebody looks: keep the reader going."""
    global _reader, _asked_at
    _asked_at = time.monotonic()
    if (_reader is None or not _reader.is_alive()):
        _reader = threading.Thread(target=_run, args=(root,), name="live-view", daemon=True)
        _reader.start()


def _label(row: Dict[str, Any]) -> str:
    when = datetime.fromtimestamp(row["started_s"], timezone.utc).strftime("%d %b %Y %H:%M UTC")
    return f"{when} · {row['state']}" if row["state"] else when


def _exam(root: Path, compass: Optional[str]) -> Optional[tuple]:
    """(first, last) month of the verdict, or of the planned fixed exam while it runs."""
    folder = root / "logs" / "training" / "compass" / (compass or "none")
    exam = _receipt(folder, "report.json").get("exam")
    window = exam.get("window") if isinstance(exam, dict) else None
    try:
        if not window:
            windows = _receipt(folder, "inputs.json").get("windows")
            window = compass_windows.fixed(windows["evaluation"])
        lo, end = window   # the end is the first moment after it
        first, last = (datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m") for ms in (lo, end - 1))
    except (KeyError, TypeError, ValueError, OSError, OverflowError):
        return None
    return first, last


EXAM_NOW = "sit the final exam"
ARMS = {"model": "The new model", "best": "The best model before it", "reference": "Every signal, without a model",   # a round of the old kind
        "challenger": "The new model", "incumbent": "The old champion", "fixed": "Never changed", "take every approved signal": "Every approved signal, without a model"}
REPLAY_ARMS = {"challenger": "New model", "incumbent": "Old champion", "fixed": ARMS["fixed"]}


@lru_cache(maxsize=4)
def _picked(path: Path, stamp: tuple, version: str, end_ms=None) -> List[list]:
    """[strategy, trades, won, dollars with $100 in each] of the trades an engine model really made in its exam, from the log of closed trades."""
    rows = {}
    try:
        with path.open("rb") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    if row["source"] != "exam" or row["model_version"] != version:
                        continue
                    if end_ms is not None and not (_at(row.get("booked_ms")) and row["booked_ms"] < end_ms and _count(row.get("row"))):
                        continue
                    if _text(row["strategy"]) and _number(row["net_bps"]):
                        rows[row["row" if end_ms is not None else "id"]] = [row["strategy"], row["net_bps"]]
                except (ValueError, KeyError, TypeError, RecursionError):
                    continue   # a line cut off by a crash
    except OSError:
        return []
    out: Dict[str, list] = {}
    for name, net in rows.values():
        cell = out.setdefault(name, [name, 0, 0, 0.0])
        cell[1], cell[2], cell[3] = cell[1] + 1, cell[2] + (net > 0), cell[3] + net / 100
    return list(out.values())


def _folder(root, compass):
    return Path(root) / "logs" / "training" / "compass" / (compass or "none")


def _engine_round(folder):
    return (_receipt(folder, "round.json").get("engine") == 1
            or (folder / "exam.json").is_file())


def _exam_report(folder):
    return _receipt(folder, "report.json") or (live_exam_result(folder) if (folder / "exam.json").exists() else {})


def model_exam(root: Path, compass: Optional[str], status: Optional[Dict[str, Any]] = None, *, report=None) -> Dict[str, Any]:
    """what the model itself did in the exam, month by month, beside the same months without it. status: of a round that still runs.
    unit: "account" is $1,000 with Demo's sizes and limits, "each" is $100 in every trade."""
    folder = _folder(root, compass)
    if report is None:
        report = _exam_report(folder)
    unread = {"arms": [], "said": "The exam result of this round could not be read."}
    if not report and (folder / "exam.json").exists():
        return unread
    engine, arms = "engine_exam" in report, []
    exam = report.get("engine_exam" if engine else "exam", {})
    if not isinstance(exam, dict):
        return unread
    accounts = exam.get("arms", {})
    if not isinstance(accounts, dict):
        return unread
    extra = {"markets": six_markets(exam.get("adaptive"))} if engine and ("adaptive" in exam or "fixed" in accounts) else {}
    late_trades = 0
    try:
        for key, name in ARMS.items():
            if key not in accounts:
                continue
            account = accounts[key]
            months = account.get("by_month" if engine else "months")
            apart = account.get("late_apart", False)
            if type(apart) is not bool or engine and (key == "fixed" or months is not None or apart) and (not isinstance(months, dict) or not months):
                return {**unread, **extra}
            if not months:
                continue
            cells = {}
            for m, row in sorted(months.items()):
                cell = _cut(row) if engine else _fields(row, net_bps=_number, trades=_count)
                if not cell or not _date(m, "%Y-%m"):
                    return {**unread, **extra}
                cells[m] = (cell["net_usd"] if engine else cell["net_bps"] / 100, cell["trades"])
            late = _cut(account.get("closed_after_the_year")) if engine else None
            if engine and (apart or "closed_after_the_year" in account) and late is None:
                return {**unread, **extra}
            if late and late["trades"] and not apart:   # older reports include late closes in the last month
                last = max(cells)
                cells[last] = (cells[last][0] + late["net_usd"], cells[last][1] + late["trades"])
                if key == "challenger":
                    late_trades = late["trades"]
            total, points = 0.0, []
            for value, _trades in cells.values():
                total += value
                if not _number(total):
                    return {**unread, **extra}
                points.append(round(total, 2))
            arms.append({"key": "model" if key == "challenger" else key, "name": name, "months": list(cells), "points": points, "value": points[-1],
                         "trades": sum(cell[1] for cell in cells.values()), "monthly": [[round(cell[0], 2), cell[1]] for cell in cells.values()]})
        if arms and arms[0]["key"] == "model":
            picked = []
            if engine:
                won = accounts["challenger"].get("won")
                window = exam.get("window")
                if accounts["challenger"].get("late_apart") is True:
                    # The round's own ledger carries the time the result was known. The shared log only has exit time.
                    log, end_ms = folder / "exam-trades.jsonl", window[1] if _window(window) else None
                else:
                    log, end_ms = Path(root) / "logs" / "training" / "engine" / "closed_trades.jsonl", None
                if log.is_file() and (end_ms is not None or accounts["challenger"].get("late_apart") is not True):
                    stamp = log.stat()
                    picked = _picked(log, (stamp.st_mtime_ns, stamp.st_size), report["model_version"], end_ms)
            else:
                picked = [[name, row["trades"], row["won"], row["net_bps"] / 100] for name, row in (exam.get("strategies") or {}).items()]
                won = sum(row[2] for row in picked) if picked and sum(row[1] for row in picked) == arms[0]["trades"] else None
            verdict = exam.get("verdict", {})
            said = verdict.get("said", "")
            if not isinstance(said, str) or won is not None and (not _count(won) or won > arms[0]["trades"]):
                return {**unread, **extra}
            return {"arms": arms, "unit": "account" if engine else "each", "won": won, "agrees": fits(exam) if engine and is_its_report(folder) else None,
                    "late": late_trades, "said": said, **extra,
                    "picked": sorted(([name, trades, good, round(value, 2)] for name, trades, good, value in picked), key=lambda row: -row[3])}
    except (KeyError, TypeError, AttributeError, OSError, ValueError, OverflowError):
        return {**unread, **extra}
    if status is None:
        return {**unread, **extra} if engine else {"arms": [], "said": "This round has no exam result of a model."}
    got = status.get("compass_progress") or {}
    done, total = got.get("done"), got.get("total")
    if status.get("step") == EXAM_NOW:
        progress = exam_progress(Path(root), folder, status.get("started_s"))
        if progress is not None:
            if status.get("state") == "paused" and progress.get("progress"):
                progress = {**progress, "said": progress["said"].replace("Exam running", "Exam paused", 1)}
            return {"arms": [], **progress}
        if (status.get("resume") or {}).get("engine"):
            return {"arms": [], "said": "Waiting for the first exam progress from this attempt."}
        share = f": {100 * done // total}% done" if got.get("step") == EXAM_NOW and type(done) is int and type(total) is int and 0 <= done <= total and total else ""
        return {"arms": [], "said": f"The model sits the exam now{share}. Its result is written once, when the whole exam is done."}
    return {"arms": [], "said": "This round has no exam result yet. Choose an earlier round to see one."}


def _exam_read(held: Dict[str, Any], exam: tuple) -> bool:
    """Every coin-month of the exam that is on disk or that the round names as its own is in the totals.
    Not before the reader has listed them."""
    def inside(units):
        return {unit for unit in units if exam[0] <= unit.split("/")[1] <= exam[1]}
    done = inside(held["units"])
    return (bool(done) and "wanted" in held and inside(held["wanted"]) <= done
            and not inside(set(held.get("bad", {})) | held.get("missing", set())))


def _series(name, by_month, order, exam, *, replay=False):
    divisor = 100 if replay else 1
    total, points = 0.0, []
    for month in order:
        total += by_month.get(month, (0.0,))[0] / divisor
        points.append(round(total, 2) if month in by_month or points and points[-1] is not None else None)
    trades, wins = (sum(cell[i] for cell in by_month.values()) for i in (1, 2))
    monthly = [[by_month[m][0] / divisor, *by_month[m][1:2 if replay else 3]] if m in by_month else None for m in order]
    out = {"name": name, "value": points[-1], "trades": trades, "wins": wins, "points": points, "monthly": monthly}
    if exam:
        for part, cells in (("practice", [cell for m, cell in by_month.items() if m < exam[0]]),
                            ("exam", [cell for m, cell in by_month.items() if m >= exam[0]])):
            out[part] = [round(math.fsum(cell[0] for cell in cells) / divisor, 2),
                         sum(cell[1] for cell in cells), sum(cell[2] for cell in cells)] if cells else None
    return out


def _lines(units: Dict[str, list], strategy: str, coin: str, exam: Optional[tuple] = None) -> Dict[str, Any]:
    """One line per strategy, or per coin of the chosen strategy: the running sum over the trades' own months, worst first.
    Monthly display cells are [net dollars, recorded trades] or None, in month order.
    With an exam also [profit, trades, wins] of the months before it and of its own months; later months are left out."""
    sums: Dict[str, Dict[str, list]] = {}
    coins, strategies, months = set(), set(), set()
    for unit, (_stamp, got) in units.items():
        name, month = unit.split("/")
        coins.add(name)
        strategies.update(got)
        if coin and name != coin or exam and month > exam[1]:
            continue
        for strat in (strategy,) if strategy else got:
            if strat in got:
                months.add(month)
                cell = sums.setdefault(name if strategy else strat, {}).setdefault(month, [0.0, 0, 0])
                for i, value in enumerate(got[strat]):
                    cell[i] += value
    order = sorted(months)
    lines = [_series(name, cells, order, exam, replay=True) for name, cells in sums.items()]
    if exam:
        for line in lines:
            for part in ("practice", "exam"):
                line[part] = line[part] or [0.0, 0, 0]
    lines.sort(key=lambda line: (line["value"], line["name"]))
    return {"months": order, "lines": lines, "coins": sorted(coins), "strategies": sorted(strategies)}


def _practice(folder, first):
    rows = _receipt(folder / "sweep", "practice-months.json")
    return {name: {month: cell for month, cell in by_month.items()
                   if _date(month, "%Y-%m") and month < first and isinstance(cell, list) and len(cell) == 3
                   and _number(cell[0]) and all(type(n) is int for n in cell[1:]) and 0 <= cell[2] <= cell[1]}
            for name, by_month in rows.items() if isinstance(by_month, dict)}


def _engine_replay(root, folder, report, model, strategy, coin):
    """Only recorded practice outcomes and actual closed exam trades, in their own series."""
    from engine.learning.engine_exam import LATE, months_of

    final = report.get("engine_exam")
    final = final if isinstance(final, dict) else {}
    progress = model.get("progress") or {}
    if final:
        progress = exam_progress(root, folder, None) or {}
        progress = progress.get("progress") or {}
    recorded = _receipt(folder, "round.json")
    window = final.get("window") or [recorded.get("border_ms"), recorded.get("exam_end_ms")]
    months = months_of(window) if _window(window) else progress.get("months", [])
    exam = {"from": months[0], "to": months[-1], "read": bool(final)} if months else None
    practice = _practice(folder, exam["from"]) if exam else {}
    choices, coins = set(practice), set()
    series = {name: (cells, "practice", name) for name, cells in practice.items()
              if cells and not coin and (not strategy or strategy == name)}
    by_strategy, late = False, False
    accounts = final.get("arms")
    for arm, name in REPLAY_ARMS.items():
        details = (progress.get("arms") or {}).get(arm, {})
        account = accounts.get(arm) if isinstance(accounts, dict) else None
        totals = details
        if final:
            if not isinstance(account, dict) or adds_up(account, window) is not True:
                continue
            totals = account["by_month"] if account.get("late_apart") is True else {**account["by_month"], LATE: account["closed_after_the_year"]}
        if (account.get("late_apart") is True if isinstance(account, dict) else progress.get("late_apart")):
            details = {m: row for m, row in details.items() if m != LATE}
            if not final:
                totals = details
        if final:
            if details.keys() != totals.keys() or any(
                not math.isclose(details[m]["net_usd"], totals[m]["net_usd"], abs_tol=1e-7)
                or any(details[m][k] != totals[m][k] for k in ("trades", "won")) for m in totals
            ):
                details = {}
        if not totals:
            continue
        by_strategy |= bool(details)
        groups = {}
        for m, row in details.items():
            for strat, cell in row["strategies"].items():
                choices.add(strat)
                symbols = cell.get("coins", {})
                if not strategy or strategy == strat:
                    coins.update(symbols)
                    if not coin or coin in symbols:
                        groups.setdefault(strat, {})[m] = symbols[coin] if coin else cell
        if not strategy:
            shown = {} if coin else totals
            if coin:
                for m in totals:
                    cells = [cells[m] for cells in groups.values() if m in cells]
                    if cells:
                        shown[m] = {"net_usd": math.fsum(c["net_usd"] for c in cells),
                                    **{k: sum(c[k] for c in cells) for k in ("trades", "won")}}
            if shown:
                series[name] = (shown, arm, "")
        quiet = dict.fromkeys(details, {"net_usd": 0.0, "trades": 0, "won": 0})
        for strat, cells in groups.items():
            series[f"{strat} · {name}"] = ({**quiet, **cells}, arm, strat)
    order = sorted({m for cells, _, _ in series.values() for m in cells if m != LATE} | set(months))
    lines = []
    for name, (cells, kind, strat) in series.items():
        if kind != "practice":
            cells = {m: [cell[k] for k in ("net_usd", "trades", "won")] for m, cell in cells.items()}
            if tail := cells.pop(LATE, None):
                last = months[-1]
                cells[last] = [a + b for a, b in zip(cells.get(last, (0, 0, 0)), tail)]
                late |= bool(tail[1])
        lines.append({**_series(name, cells, order, (exam["from"], exam["to"])), "kind": kind, "strategy": strat})
    return {"exam": exam, "engine": True, "months": order, "lines": lines, "strategies": sorted(choices),
            "coins": sorted(c for c in coins if COIN.fullmatch(c)), "practice_recorded": bool(practice), "strategy_exam_recorded": by_strategy,
            "late": late, "exam_checked": fits(final) is True if final else True}


def live_training(root: Path, round_id: Optional[str] = None, strategy: str = "", coin: str = "") -> Dict[str, Any]:
    """One poll. It opens no trade file."""
    root, wanted = Path(root), _clean_round_id(round_id)
    strategy = strategy if STRAT.fullmatch(strategy or "") else ""
    coin = coin if COIN.fullmatch(coin or "") else ""
    status, rows = _rounds(root)
    _look(root)
    now = rows[0] if rows and rows[0]["ended_s"] is None else None
    status_note = ("Checkpoint could not be verified. Select a dated replay if available." if status is None else
                   "No current round verified. Select a dated replay if available.")
    with _lock:
        old = [row for row in rows if row is not now and (_engine_round(_folder(root, row["compass"])) or _held(root, row["id"])["found"])]
        row = now if wanted == "live" else next((r for r in old if r["id"] == wanted), None)
        folder = _folder(root, row["compass"]) if row else None
        report = _exam_report(folder) if folder else {}
        checkpoint = status if row and status and (row is now or status.get("state") == "paused"
                     and row["compass"] and row["compass"] == _compass_status_id(status)) else None
        model = model_exam(root, row["compass"], checkpoint, report=report) if row else None
        view = {"available": bool(row), "round_id": wanted, "state": row["state"] if row else None,
                "note": "" if row else status_note if wanted == "live" else "Nothing of this round is saved.",
                "step": (status or {}).get("step") if row is now and now else None,
                "rounds": [{"id": "live", "label": "This round"}, *({"id": r["id"], "label": _label(r)} for r in old)],
                "strategy": strategy, "coin": coin, "months": [], "lines": [], "coins": [], "strategies": [],
                "read": 0, "found": 0, "old_years_open": False, "exam": None, "model": model}
        if row is None:
            return view
        if "engine_exam" in report or ((checkpoint or {}).get("resume") or {}).get("engine") or _engine_round(folder):
            return {**view, **_engine_replay(root, folder, report, model, strategy, coin), "started_s": row["started_s"]}
        held = _held(root, row["id"])
        exam = _exam(root, row["compass"])
        gaps = set(held.get("bad", {})) | held.get("missing", set())
        exam_read = _exam_read(held, exam) if exam else False
        key = row["id"], held["rev"], strategy, coin, exam, exam_read
        if _views.get(wanted, (None,))[0] != key:
            _views[wanted] = key, {**_lines(held["units"], strategy, coin, exam),
                                   "exam": exam and {"from": exam[0], "to": exam[1], "read": exam_read}}
        open_years = bool(row is now and row.get("compass")
                          and not (root / "logs" / "training" / "compass" / row["compass"] / "fit-history.json").exists())
        return {**view, **_views[wanted][1], "started_s": row["started_s"], "read": len(held["units"]), "found": held["found"],
                "old_years_open": open_years, "reader_error": _reader_error, "gaps": len(gaps)}
