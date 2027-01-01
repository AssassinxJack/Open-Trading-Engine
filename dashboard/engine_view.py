"""Read the latest round's evidence and the champion's published Demo policy for Home."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

from engine.core import exam_lock
from engine.core.log_io import read_jsonl
from engine.decisions import approved, engine_policy
from engine.demo import compass_journal
from tools.paths import BOT

ROUNDS = Path("logs/training/compass")
CLOSED = Path("logs/training/engine/closed_trades.jsonl")
ROUND_ID = re.compile(r"[a-f0-9]{32}")
ACCOUNT_ID = re.compile(r"[a-f0-9]{20}")
DAY_MS = 86_400_000
TWINS = {"trend_short", "ema5"}   # the second row of a pair that is one strategy (STRATEGIES.md): 172 rows, 170 strategies
_POLICY_READ = Lock()


def _accounts():
    """Imported when Home asks: the dashboard itself starts without trading code."""
    from engine.demo import round_accounts

    return round_accounts


def _markets():
    from engine.learning.lessons import MARKETS   # as above

    return MARKETS


def _stamp(path: Path) -> Optional[tuple]:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_mtime_ns, st.st_ctime_ns, st.st_size


def _quiet_stamp(path: Path) -> Optional[tuple]:
    try:
        return _stamp(path)
    except OSError:
        return ()


@lru_cache(maxsize=16)
def _json(path: Path, stamp: Optional[tuple]) -> Any:
    """The file as it stands, kept until it changes. None when it is not there or not whole."""
    try:
        return json.loads(path.read_bytes()) if stamp else None
    except (OSError, ValueError, RecursionError):
        return None


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = _json(path, _stamp(path))
    except OSError:
        got = None
    return got if isinstance(got, dict) else {}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return type(value) is int and abs(value) <= 2**53 - 1 or type(value) is float and math.isfinite(value)


def _count(value):
    return type(value) is int and 0 <= value <= 2**53 - 1


def _at(value):
    return _count(value) and 0 < value <= 253_402_300_799_999


def _date(value, pattern):
    if not _text(value):
        return False
    try:
        return datetime.strptime(value, pattern).strftime(pattern) == value
    except ValueError:
        return False


def _day(value):
    return value if value is None or _date(value, "%Y-%m-%d") else False


def _fields(record, **checks):
    if not isinstance(record, dict) or any(key not in record or not check(record[key]) for key, check in checks.items()):
        return None
    return {key: record[key] for key in checks}


def _rows(rows, read):
    return [read(row) for row in rows] if isinstance(rows, list) else None


@lru_cache(maxsize=256)
def _old_kind(path: Path, stamp: Optional[tuple], sha: Any) -> bool:
    """Whether a round without an engine mark is really one from before this engine: its report is there, whole, the one its marker names, and
    names no engine. Such reports are megabytes: looked through once per file, never parsed or kept."""
    try:
        data = path.read_bytes() if stamp else b""
        if sha is None:
            json.loads(data)   # without a digest only this says that it is whole
    except (OSError, ValueError, RecursionError):
        return False
    return (bool(data) and re.search(rb'"engine"\s*:|"engine_exam"\s*:', data) is None
            and (sha is None or hashlib.sha256(data).hexdigest() == sha))


def adds_up(arm, window=None) -> Optional[bool]:
    """Whether the months of an exam account make its own total, in older reports together with its late closes. None: one of them can not be read, or a month of the
    window is gone."""
    if not isinstance(arm, dict) or not isinstance(arm.get("by_month"), dict) or type(arm.get("late_apart", False)) is not bool:
        return None
    if window is not None:
        first = datetime.fromtimestamp(window[0] / 1000, timezone.utc) if _window(window) else None
        if first is None or arm["by_month"].keys() != {f"{first.year + (first.month + n - 1) // 12}-{(first.month + n - 1) % 12 + 1:02}" for n in range(12)}:
            return None
    total, parts = _cut(arm), [_cut(row) for row in (*arm["by_month"].values(), arm.get("closed_after_the_year"))]
    if total is None or None in parts:
        return None
    if arm.get("late_apart") is True:   # what closed after the year counts for nothing
        parts.pop()
    try:
        net = math.fsum(row["net_usd"] for row in parts)
    except OverflowError:
        return None
    return (abs(net - total["net_usd"]) < 0.01
            and all(sum(row[name] for row in parts) == total[name] for name in ("trades", "won")))


def fits(exam) -> Optional[bool]:
    """Whether the figures of an exam agree: every account adds up over all months, and a win is one that earned and failed no gate.
    None: not all of it can be read, or a win names no gate at all. The one answer for Home and for Training's Live view."""
    arms, verdict = exam.get("arms"), exam.get("verdict")
    if not isinstance(arms, dict) or not isinstance(verdict, dict):
        return None
    said = [adds_up(arm, exam.get("window") or ()) for arm in arms.values()]
    if verdict.get("champion") == "challenger" or verdict.get("promotes") is True:
        mine, gates = _cut(arms.get("challenger")), verdict.get("gates")
        said.append(None if mine is None else mine["net_usd"] > 0)
        said += [g["passed"] if isinstance(g, dict) and type(g.get("passed")) is bool else None for g in gates] if isinstance(gates, list) and gates else [None]
    return False if False in said else None if None in said or not arms else True


@lru_cache(maxsize=16)
def _digest(path: Path, stamp: tuple) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def is_its_report(folder: Path) -> bool:
    """Whether report.json is the very file this round was completed with, by the digest in completed.json."""
    said, path = _read(folder / "completed.json").get("report_sha256"), folder / "report.json"
    stamp = _quiet_stamp(path)
    return _text(said) and bool(stamp) and _digest(path, stamp) == said


def _engine_rounds(root):
    done, unconfirmed, unreadable, legacy = [], [], [], set()
    try:
        with os.scandir(root / ROUNDS) as entries:
            folders = [Path(entry.path) for entry in entries if ROUND_ID.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False)]
    except FileNotFoundError:
        return done, unconfirmed, unreadable, legacy
    for folder in folders:
        marker = folder / "completed.json"
        try:
            stamp = _stamp(marker)
        except OSError:
            stamp = ()
        record = _json(marker, stamp) if stamp else None
        if isinstance(record, dict) and record.get("round_id") == folder.name and _at(record.get("completed_ms")):
            if type(record.get("engine")) is int and record["engine"] == 1:
                done.append((record["completed_ms"], folder))
                continue
        if (isinstance(record, dict) and record.get("round_id") == folder.name and "engine" not in record and _at(record.get("completed_ms"))
                and _old_kind(folder / "report.json", _quiet_stamp(folder / "report.json"), record.get("report_sha256"))):
            legacy.add(folder.name)
            continue
        report = _read(folder / "report.json")
        reported = report.get("round_id") == folder.name and type(report.get("engine")) is int and report["engine"] == 1 and _at(report.get("completed_ms"))
        if reported:
            unconfirmed.append((report["completed_ms"], folder))
        if stamp is not None or reported:
            unreadable.append(folder.name)
    return done, unconfirmed, sorted(unreadable), legacy


def _line(line):
    out = _fields(line, strategy=_text, settings_id=_text, exit=_text, family=_text,
                  params=lambda p: isinstance(p, dict) and all(_text(k) and _number(v) for k, v in p.items()),
                  level=lambda v: v in approved.LEVELS,
                  scope=lambda s: _fields(s, market=lambda v: v in (approved.ALL, *_markets()),
                                          coins=lambda v: v in (approved.EVERY_COIN, approved.BUSIEST)) is not None)
    if out is None:
        return None
    out["scope"] = {k: out["scope"][k] for k in ("market", "coins")}
    said = line["evidence"] if isinstance(line.get("evidence"), dict) else {}
    out["luck"] = p if _number(p := said.get("p")) and 0 < p < 1 else None   # lists of before 462 stored 1 for every chance that could not pass
    out["judged_in"] = approved.ALL if said.get("judged_in") == approved.ALL else None
    spec = line.get("spec")
    about = _fields(spec, name=_text, side=lambda v: v in ("long", "short", "both"), stop=_text)
    if about is None or not isinstance(spec.get("exits"), list):
        return None
    matches = [row for row in spec["exits"] if isinstance(row, dict) and row.get("id") == out["exit"]]
    if len(matches) != 1:
        return None
    leave = matches[0]
    if spec.get("path") == "own":
        return {**out, **about, "own_exit": True} if leave.keys() == {"id"} else None
    exit_plan = _fields(leave, target=lambda v: v is None or _text(v), trail=lambda v: v is None or _text(v),
                        hold=lambda v: _count(v) and v > 0, leave_long=lambda v: v is None or _text(v), leave_short=lambda v: v is None or _text(v))
    if exit_plan is None:
        return None
    return {**out, **about, "target": exit_plan["target"], "trail": exit_plan["trail"], "hold": exit_plan["hold"],
            "leave": bool(exit_plan["leave_long"] or exit_plan["leave_short"])}


def _lines(body):
    return _rows(body.get("lines"), _line) if isinstance(body, dict) else None


def _window(value):
    if not isinstance(value, list) or len(value) != 2 or not all(_at(at) for at in value):
        return False
    first, end = (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=at) for at in value)
    starts = all(dt == dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0) for dt in (first, end))
    return starts and end.year == first.year + 1 and end.month == first.month


def _cut(row):
    out = _fields(row, net_usd=_number, trades=_count, won=_count)
    return out if out and out["won"] <= out["trades"] else None


def six_markets(adaptive):
    markets = _markets()
    head = _fields(adaptive, months=lambda v: isinstance(v, list) and bool(v), story=lambda v: isinstance(v, list),
                   days_left_out=lambda v: isinstance(v, list))
    if head is None:
        return None
    month = _fields(head["months"][-1], border_ms=_at, from_ms=_at, lines=lambda v: isinstance(v, list),
                    threshold=lambda v: v is None or isinstance(v, dict))
    if month is None:
        return None
    lines = _rows(month["lines"], lambda row: _fields(row, strategy=_text, settings_id=_text, exit=_text, level=_text,
                  market=lambda v: v in (*markets, approved.ALL), coins=_text, why=lambda v: v is None or _text(v)))
    story = _rows(head["story"], lambda row: _fields(row, what=lambda v: v in ("alarm", "back"), at_ms=_at, pair=_text, line=_text))
    if None in lines or None in story:
        return None
    return {"markets": {market: [line for line in lines if line["market"] in (market, approved.ALL)] for market in markets},
            "alarms": sum(row["what"] == "alarm" for row in story), "returns": sum(row["what"] == "back" for row in story)}


def _progress_cut(row, parts="strategies"):
    total = _cut(row)
    if total is None or not isinstance(row.get(parts), dict):
        return None
    cells = {name: (_progress_cut(cell, "coins") if parts == "strategies" and isinstance(cell, dict) and "coins" in cell
                    else _cut(cell)) for name, cell in row[parts].items() if _text(name)}
    if (len(cells) != len(row[parts]) or any(cell is None for cell in cells.values())
            or any(sum(cell[key] for cell in cells.values()) != total[key] for key in ("trades", "won"))
            or not math.isclose(math.fsum(cell["net_usd"] for cell in cells.values()), total["net_usd"], abs_tol=1e-7)):
        return None
    return {**total, parts: cells}


def exam_progress(root, folder, started_s):
    from engine.learning.engine_exam import LATE, OPENED, PROGRESS, months_of

    path = folder / PROGRESS
    stamp = _quiet_stamp(path)
    if stamp is None:
        return None
    out = _json(path, stamp)
    unread = {"said": "Exam progress could not be read."}
    old = {"said": "Exam progress is from an earlier opening. Waiting for this attempt."}
    if not isinstance(out, dict):
        return unread
    try:
        locked = exam_lock.read(folder / exam_lock.NAME)
    except (OSError, RecursionError, ValueError):
        return unread
    if not _window(locked["window"]):
        return unread
    if any(out.get(key) != locked[key] for key in ("window", "round_id", "lock")):
        return old
    opened = _json(root / OPENED, _quiet_stamp(root / OPENED))
    if not isinstance(opened, list) or not _at(out.get("opened_ms")):
        return unread
    current = next((row.get("opened_ms") for row in opened if isinstance(row, dict)
                    and all(row.get(key) == out[key] for key in ("window", "round_id", "lock"))), None)
    if not isinstance(current, list) or not current or not _at(current[-1]):
        return unread
    if current[-1] != out["opened_ms"] or _number(started_s) and out["opened_ms"] < int(started_s * 1000):
        return old
    months = months_of(locked["window"])
    raw, arms = out.get("arms"), {}
    if not isinstance(raw, dict):
        return unread
    late_apart = "fixed" in raw   # the older progress format has only two arms
    for arm in ("challenger", "incumbent", "fixed") if late_apart else ("challenger", "incumbent"):
        cells = raw.get(arm)
        if not isinstance(cells, dict) or set(cells) != set([*months, LATE][:len(cells)]):
            return unread
        try:
            arms[arm] = {key: _progress_cut(cell) for key, cell in cells.items()}
        except OverflowError:
            return unread
        if any(cell is None for cell in arms[arm].values()):
            return unread
    month = min(len(months), max(len(cells) for cells in arms.values()) + 1)
    return {"said": f"Exam running, month {month} of {len(months)}, not the final verdict",
            "progress": {"round_id": folder.name, "months": months, "arms": arms, "late_apart": late_apart}}


def live_exam_result(folder):
    """The verdict can be sealed while training still has work before report.json."""
    from engine.learning.manifest import digest

    exam = _read(folder / "exam.json")
    try:
        if exam and exam.get("seal") == digest({key: value for key, value in exam.items() if key != "seal"}):
            frozen = exam_lock.read(folder / exam_lock.NAME)
            if frozen["window"] == exam.get("window") and exam.get("sealed_with", {}).get(exam_lock.NAME) == hashlib.sha256((folder / exam_lock.NAME).read_bytes()).hexdigest():
                return {"engine_exam": exam, "model_version": frozen["model_version"]}
    except (OSError, ValueError, TypeError, AttributeError, RecursionError):
        pass
    return {}


def _arm(arm):
    if not isinstance(arm, dict):
        return None
    total = _fields(arm, net_usd=_number, trades=_count, won=_count, start_usd=_number, average_day_pct=_number,
                    drawdown=lambda v: _number(v) and v >= 0, share_won=lambda v: v is None or _number(v) and 0 <= v <= 1)
    if total and (not _cut(total) or (total["share_won"] is None) != (total["trades"] == 0)):
        total = None
    months = arm.get("by_month")
    return {"total": total, "by_month": {k: _cut(v) for k, v in months.items()} if isinstance(months, dict) else None,
            "closed_after_the_year": _cut(arm.get("closed_after_the_year"))}


def _exam(exam):
    if not isinstance(exam, dict):
        return None
    raw = exam.get("verdict")
    verdict = _fields(raw, champion=lambda v: v in ("challenger", "incumbent", None), said=_text)
    if verdict is not None:
        verdict["gates"] = _rows(raw.get("gates"), lambda g: _fields(g, gate=_text, passed=lambda v: type(v) is bool, value=_text))
    arms, window, judged = exam.get("arms"), exam.get("window"), _fields(exam.get("scan_judged"), moments=_count)
    return {"agrees": fits(exam), "window": window if _window(window) else None, "label": exam["label"] if _text(exam.get("label")) else None, "verdict": verdict,
            "judged": judged["moments"] if judged else None,
            "incumbent_said": exam["incumbent_said"] if _text(exam.get("incumbent_said")) else None,
            "signals": _fields(exam.get("signals"), refused=_count, moments_with_signal=_count, refused_would_have_lost=_count,
                               refused_would_have_won=_count, loss_avoided_bps=_number, profit_missed_bps=_number),
            "arms": {k: _arm(v) for k, v in arms.items()} if isinstance(arms, dict) and arms else None}


def _leans(rows):
    return _rows(rows, lambda x: _fields(x, input=_text, share=lambda v: _number(v) and 0 <= v <= 1, rising=lambda v: type(v) is bool))


def _threshold(record):
    """{} when it is not there or not possible: None is an answer of its own, no entry at all."""
    value = record.get("threshold_bps") if isinstance(record, dict) and "threshold_bps" in record else ""
    return {"threshold_bps": value} if value in (None, engine_policy.COSTS) or _number(value) and value >= 0 else {}


def _round(at, folder, *, confirmed):
    report = _read(folder / "report.json")
    if report.get("round_id") != folder.name or report.get("completed_ms", at) != at or report.get("status", "completed") != "completed":
        report = {}
    try:
        lock = exam_lock.read(folder / exam_lock.NAME)
        locked = lock["window"] if _window(lock["window"]) else None
    except (OSError, RecursionError):
        locked = None
    days = report.get("first_day_learned")
    if isinstance(days, dict):
        days = {feed: {k: _day(row[k]) for k in ("trades", "scan") if k in row} if isinstance(row, dict) else {} for feed, row in days.items()}
    said, fit = report.get("five_lines"), report.get("fit_rows")
    listed = _read(folder / "sweep" / "approved.json")
    return {"round_id": folder.name, "completed_ms": at if confirmed else None, "reported_ms": at,
            "costs": _costs(folder / "fill_calibration.json", compact=True, notice=report.get("costs_said")),
            "lines": _lines(listed) if listed.get("round_id", folder.name) == folder.name else None, "locked": locked,
            # The verdict and the newer fit are shown from their own fields.
            "said": _rows(said[:-2], lambda row: row if _text(row) else None) if isinstance(said, list) and len(said) > 2 else None,
            "sweep": _fields(report.get("sweep"), strategies=_count, settings=_count, earned=_count),
            "scan": _fields(report.get("scan"), moments=_count, rules_today=_count),
            "leans_on": _leans(report.get("leans_on")), **_threshold(report.get("development")),
            "fit_rows": fit if _count(fit) else None, "first_day": days if isinstance(days, dict) else None,
            "today": _fields(report.get("today"), goes=lambda v: type(v) is bool, said=_text), "exam": _exam(report.get("engine_exam"))}


@lru_cache(maxsize=2)
def _published(path, stamp):
    """Keep the Home fields per file stamp. The verified model texts are only held while reading."""
    try:
        receipt = _accounts().read(path)
        policy = receipt["policy"]
        schema = policy.get("schema")
        if type(schema) is int and schema == 1 and policy.get("lineage") == "lightgbm":
            return policy["round_id"], None  # a verified Compass account from before this engine
        if (type(schema) is not int or schema != engine_policy.SCHEMA or policy.get("lineage") != "lightgbm"
                or not _at(receipt.get("completed_ms")) or not _at(policy.get("cutoff_ms")) or policy["cutoff_ms"] > receipt["completed_ms"]
                or not _text(policy.get("model_text"))):
            return None, None
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None, None
    features, first, fit = policy.get("features"), policy.get("first_days"), policy.get("fit_rows")
    out = {"lines": _lines(policy.get("approved")), "fit_rows": fit if _count(fit) else None,
           "features": _rows(features, lambda x: x if _text(x) else None),
           "leans_on": _leans(policy.get("leans_on")),
           "first_day": {feed: _day(day) for feed, day in first.items()} if isinstance(first, dict) else None,
           "recipe": _fields(policy.get("recipe"), trees=_count, num_leaves=_count, min_data_in_leaf=_count, learning_rate=_number)}
    return policy["round_id"], {**out, **_threshold(policy)}


def _champion(root, lab, legacy):
    path = root / ROUNDS / "best.json"
    try:
        stamp = _stamp(path)
        best = _json(path, stamp)
        if stamp is None or best == {}:
            return None, None, False
    except OSError:
        return None, None, True
    row = _fields(best, round_id=lambda v: _text(v) and ROUND_ID.fullmatch(v), since_ms=_at,
                  demo_account=lambda v: _text(v) and ACCOUNT_ID.fullmatch(v))
    if row is None:
        return None, None, True
    if row["demo_account"] != _accounts()._account_id(row["round_id"]):
        return None, None, row["round_id"] not in legacy
    try:
        path = lab.resolve() / _accounts().HOME.name / f"{row['demo_account']}.json"
        with _POLICY_READ:
            stamp = _stamp(path)
            ident, policy = _published(path, stamp) if stamp else (None, None)
    except OSError:
        ident, policy = None, None
    if ident == row["round_id"] and policy is None or ident is None and row["round_id"] in legacy:
        return None, None, False
    return row, policy if ident == row["round_id"] else None, False


def _decision(row):
    head = _fields(row, symbol=_text, decision_id=_text, bar_cutoff_ms=_at,
                   fill=lambda v: v in ("paper", "unfilled", "skip"), scores=lambda v: isinstance(v, list),
                   selected=lambda v: v is None or isinstance(v, dict), skip_reason=lambda v: v is None or _text(v))
    if head is None:
        return None
    head["scores"] = _rows(head["scores"], lambda s: _fields(s, strategy=_text, score_bps=lambda v: v is None or _number(v))
                           if isinstance(s, dict) and s.get("action") != "no trade"
                           else _fields(s, action=lambda v: v == "no trade", score_bps=lambda v: _number(v) and v == 0))
    if head["selected"] is None:
        return head if head["fill"] == "skip" and head["skip_reason"] else None
    head["selected"] = _fields(head["selected"], strategy=_text, exit=_text, side=lambda v: type(v) is int and v in (-1, 1),
                               score_bps=_number, expected_cost_bps=_number, level=lambda v: v in approved.LEVELS)
    if head["selected"] is None or head["fill"] == "skip" or head["fill"] == "unfilled" and not _text(row.get("not_opened")):
        return None
    return {**head, "not_opened": row["not_opened"] if head["fill"] == "unfilled" else None}


def _decisions(lab, account):
    base = lab / compass_journal.DB_NAME
    fallback = lab / "decisions" / f"{account}.jsonl"
    rows, bad, hour = {}, 0, None

    def keep(row, identity, bar):
        nonlocal bad
        got = _decision(row)
        if got is None or got["decision_id"] != identity or got["bar_cutoff_ms"] != bar:
            bad += 1
        elif identity in rows and got != rows[identity]:
            rows[identity] = None
            bad += 1
        else:
            rows[identity] = got

    try:
        sqlite, recovered = _stamp(base), _stamp(fallback)
        if not (sqlite or recovered):
            return {"state": "no_journal"}
        if recovered:
            for row in read_jsonl(fallback, damaged={}):
                bar = row.get("bar_cutoff_ms")
                if _at(bar):
                    hour = max(hour or bar, bar)
                keep(row, row.get("decision_id"), bar)
        if sqlite:
            with closing(sqlite3.connect(base.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.2)) as db:
                db.execute("BEGIN")
                last = db.execute("SELECT bar FROM decisions WHERE account = ? ORDER BY bar DESC LIMIT 1", (account,)).fetchone()
                if last and not _at(last[0]):
                    return {"state": "unreadable"}
                if last:
                    newest = last[0]
                    hour = max(hour or newest, newest)
                    for ident, bar, payload in db.execute("SELECT decision, bar, payload FROM decisions WHERE account = ? AND (bar > ? OR bar IS NULL)",
                                                         (account, hour - DAY_MS)):
                        try:
                            keep(json.loads(payload), ident, bar)
                        except (ValueError, TypeError, RecursionError):
                            bad += 1
    except (OSError, sqlite3.Error):
        return {"state": "unreadable"}
    if hour is None:
        return {"state": "unreadable" if bad else "no_decisions"}
    latest, chosen, refused, why = [], [], [], Counter()
    for row in rows.values():
        if row is None or row["bar_cutoff_ms"] <= hour - DAY_MS:
            continue
        why[row["skip_reason"] or ("taken" if row["fill"] == "paper" else "chosen, but not opened")] += 1
        if row["bar_cutoff_ms"] != hour:
            continue
        latest.append(row)
        bad += row["scores"].count(None)
        if row["selected"]:
            chosen.append({**row["selected"], "coin": row["symbol"], "opened": row["fill"] == "paper", "why": row.get("not_opened")})
        elif best := max((s for s in row["scores"] if s and "strategy" in s and _number(s["score_bps"])),
                         key=lambda s: s["score_bps"], default=None):
            refused.append({"coin": row["symbol"], **best})
    return {"state": "decisions", "hour_ms": hour, "unreadable_rows": bad, "judged": len(latest),
            "with_signal": sum(bool(row["scores"]) for row in latest), "chosen": chosen,
            "refused": sorted(refused, key=lambda row: -row["score_bps"])[:20], "day": why.most_common()}


@lru_cache(maxsize=2)
def _losses(path: Path, stamp: Optional[tuple]) -> Optional[Dict[str, Any]]:
    """The engine's closed Demo trades, and the causes of the losses among them."""
    if not stamp:
        return None
    rows, bad = {}, 0
    try:
        with path.open("rb") as lines:
            for line in lines:
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not _text(row.get("source")):
                        bad += 1
                    elif row["source"] == "demo":
                        cut = _fields(row, id=_text, net_bps=_number)
                        if cut is None or row.get("cause") is not None and not _text(row["cause"]):
                            bad += 1
                        else:
                            rows[cut["id"]] = cut["net_bps"], row.get("cause")
                except (ValueError, RecursionError):
                    bad += 1
    except OSError:
        return None
    return {"trades": len(rows), "losses": sum(net < 0 for net, _ in rows.values()), "unreadable_rows": bad,
            "causes": Counter(cause for net, cause in rows.values() if net < 0 and cause).most_common()}


def _costs(path, *, compact=False, notice=None):
    from engine.demo import fill_sim

    if compact:
        try:
            got = fill_sim.pinned(path.parent)
        except ValueError:
            got = {}
        if notice and fill_sim.ASSUMED in notice:
            got["starter"] = fill_sim.ASSUMED
    else:
        got = _read(path.parents[1] / "paper_lab" / "board.json").get("costs")
        if not isinstance(got, dict):
            got = fill_sim.load(path.parent)
    checks = {"made": lambda v: _date(v, "%Y-%m-%d %H:%M"), "fee_taker_bps": _number, "books_read": _count, "live_fills": _count}
    if not compact:
        checks.update(fee_maker_bps=_number)
    out = {k: got[k] if k in got and check(got[k]) else None for k, check in checks.items()}
    if _text(got.get("starter")):
        out["starter"] = got["starter"]
    if compact:
        return out
    spread = got.get("half_spread_bps")
    out["half_spread_bps"] = {k: v if _number(v) else None for k, v in sorted(spread.items())} if isinstance(spread, dict) else None
    return out


def catalog() -> Dict[str, Any]:
    """The strategies the training tests, as the catalogue in this build has them."""
    from engine.strategies import catalog as book

    def strategy(row):
        out = _fields(row, id=_text, name=_text, family=_text, why=_text, bar=_text,
                      needs=lambda v: isinstance(v, list) and all(_text(x) for x in v))
        if out is None:
            return None
        exits = _rows(row.get("exits"), lambda x: _fields(x, id=_text))
        if not exits or not all(exits):
            return None
        try:
            count = len(book.settings(row))
        except (KeyError, TypeError):
            return None
        return {**out, "exits": [x["id"] for x in exits], "settings": count}

    rows = _rows(_read(book.PATH).get("strategies"), strategy)
    whole = rows and all(rows)
    return {"strategies": rows, "count": sum(row["id"] not in TWINS for row in rows) if whole else None,
            "settings": sum(row["settings"] for row in rows) if whole else None}


def recipe() -> Dict[str, Any]:
    """The model's own fixed settings, as the code has them. {} where the code can not be loaded."""
    try:
        from engine.learning import engine_model as model
    except ImportError:
        return {}
    return {"trees": model.TREES, "leaves": model.RECIPE["num_leaves"], "learning_rate": model.RECIPE["learning_rate"], "least_in_leaf": model.RECIPE["min_data_in_leaf"],
            "least_accepted": model.LEAST_ACCEPTED}


@lru_cache(maxsize=1)
def _sizes() -> Dict[str, Any]:
    """How many strategies the training tests and how many inputs the model gets, as this build has them."""
    names = _read(BOT / "engine" / "market" / "feature_names.json")
    inputs = sum(len(x) for x in names.values()) if all(isinstance(x, list) and all(_text(n) for n in x) for x in names.values()) else None
    return {"strategies": catalog()["count"], "inputs": inputs or None}


def view(root: Path, lab: Path) -> Dict[str, Any]:
    root, lab = Path(root), Path(lab)
    done, unconfirmed, unreadable, legacy = _engine_rounds(root)
    latest = max((*done, *unconfirmed), default=None)
    confirmed = latest in done and is_its_report(latest[1])
    if latest in done and not confirmed:
        unreadable = sorted((*unreadable, latest[1].name))
    champion, policy, champion_unreadable = _champion(root, lab, legacy)
    try:
        stamp = _stamp(root / CLOSED)
        none_yet = stamp is None and champion is None and not champion_unreadable   # a missing file proves zero only while nobody of this engine trades
        closes = {"trades": 0, "losses": 0, "unreadable_rows": 0, "causes": []} if none_yet else _losses(root / CLOSED, stamp)
    except OSError:
        closes = None
    return {**_sizes(), "round": _round(*latest, confirmed=confirmed) if latest else None, "rounds": len(done), "unreadable_rounds": unreadable,
            "champion": champion, "champion_unreadable": champion_unreadable, "demo_policy": policy,
            "decisions": _decisions(lab, champion["demo_account"]) if champion else None, "closed": closes,
            "costs": _costs(root / "logs" / "training" / "fill_calibration.json"), "recipe": recipe()}
