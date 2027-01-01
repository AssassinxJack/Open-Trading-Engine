"""The rolling final exam's window. One exam, the newest four complete UTC weeks.

A week starts Monday 00:00 UTC. It is complete when the table's newest decision is at or after the next Monday.
The window is those four weeks only when they start at least ta.GAP (14 days) after every model's last used
decision and after the previous exam, and when the table continues at least 14 days past the window's end, so
every scored trade has had time to close.

A report only: it keeps no week away from any learner and holds no round back. The round writes the
window it would use to logs/training/exam_reserve.json. Models that already learned from it get no exam. A scored exam
is appended to exam_windows.json.
"""
from __future__ import annotations

import calendar
import csv
import gzip
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
GAP_MS = 14 * DAY_MS          # train_all_strategies.GAP: a replayed trade runs 14 days at most
WEEKS = 4
# The shortest wait from a model's data end to a window it can sit is 56-62 days (8.0-8.9 weeks):
# 14 days so the window's trades can close, then 4 complete weeks, plus up to a week of Monday alignment.
# 12 weeks leaves about 3 weeks of margin. After that, a queued model and the model in the slot both leave.
QUEUE_WEEKS = 12
RESERVE = "exam_reserve.json"
HISTORY = "exam_windows.json"


def monday_ms(ms: int) -> int:
    """Monday 00:00 UTC of the week that holds `ms`."""
    y, m, d = time.gmtime(int(ms) / 1000)[:3]
    midnight = calendar.timegm((y, m, d, 0, 0, 0)) * 1000
    return midnight - calendar.weekday(y, m, d) * DAY_MS


def complete_end(data_end_ms: int) -> int:
    """The exclusive end of the newest week that is over and covered by data ending at `data_end_ms`."""
    start = monday_ms(data_end_ms)
    if int(data_end_ms) == start:
        return start
    nxt = start + WEEK_MS
    return nxt if int(data_end_ms) >= nxt else start


def _day(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(int(ms) / 1000))


def said(window: Tuple[int, int]) -> str:
    start, end = window
    return (f"decisions from {_day(start)} up to (not including) {_day(end)} "
            f"({WEEKS} complete weeks, {GAP_MS // DAY_MS}-day gap)")


def select_window(data_end_ms: Optional[int], last_used_ms: int, examined_end_ms: int = 0) -> Optional[Tuple[int, int]]:
    """The newest four complete weeks that start after learning and after the last exam.
    None when those four weeks do not exist yet. That is not a pass."""
    if data_end_ms is None:
        return None
    # The last decision in the window must have GAP_MS of later candles, or its trade may still be open.
    end = complete_end(int(data_end_ms) - GAP_MS)
    start = end - WEEKS * WEEK_MS
    earliest = max(int(last_used_ms) + GAP_MS, int(examined_end_ms or 0))
    if int(data_end_ms) < end + GAP_MS or start < earliest:
        return None
    return start, end


def last_used_ms(meta: Any) -> Optional[int]:
    """The latest decision this model records using, or None when it does not say (not proof of a gap).

    used_through_ms is written at fit. An older file has period.to, the UTC day of its newest decision:
    the next midnight is a safe end. split_ms is the start of the test, not the end, so it is not used.
    """
    if not isinstance(meta, dict):
        return None
    used = meta.get("used_through_ms")
    if type(used) is int:
        return used
    period = meta.get("period")
    day = period.get("to") if isinstance(period, dict) else None
    if isinstance(day, str) and len(day) >= 10:
        try:
            y, m, d = (int(part) for part in day[:10].split("-"))
            return calendar.timegm((y, m, d, 0, 0, 0)) * 1000 + DAY_MS
        except ValueError:
            return None
    return None


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: Path, payload: Dict[str, Any]) -> None:
    from state import atomic_write
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(payload, indent=1))


def read_reserve(folder: Path) -> Dict[str, Any]:
    return _read(Path(folder) / RESERVE)


def history_end(folder: Path) -> int:
    windows = _read(Path(folder) / HISTORY).get("windows") or []
    ends = [int(row["end_ms"]) for row in windows if isinstance(row, dict) and type(row.get("end_ms")) is int]
    return max(ends, default=0)


def raw_table(name: str) -> str:
    """The replay table's own name. The TimesFM copy adds _tfm, and the Parquet copy uses .parquet."""
    name = Path(name).name
    if name.endswith(".parquet"):
        name = name[: -len(".parquet")] + ".csv.gz"
    return name[: -len("_tfm.csv.gz")] + ".csv.gz" if name.endswith("_tfm.csv.gz") else name


def table_end(path: Path) -> int:
    """The newest decision in the table, including weeks training is not allowed to learn from."""
    path = Path(path)
    parquet = path.with_name(path.name.removesuffix(".csv.gz") + ".parquet")
    try:
        fresh = parquet.is_file() and parquet.stat().st_mtime >= path.stat().st_mtime
    except OSError:
        fresh = False
    if fresh:
        import pyarrow.parquet as pq
        newest = None
        with pq.ParquetFile(parquet) as pf:
            for batch in pf.iter_batches(65_536, columns=["decision_ms"]):
                column = batch.column(0).to_numpy(zero_copy_only=False)
                if len(column):
                    got = int(column.max())
                    newest = got if newest is None else max(newest, got)
        if newest is None:
            raise ValueError(f"{path.name} has no decisions")
        return newest
    newest = None
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd, [])
        at = header.index("decision_ms")
        for row in rd:
            if not row[at]:
                continue
            got = int(float(row[at]))
            newest = got if newest is None else max(newest, got)
    if newest is None:
        raise ValueError(f"{path.name} has no decisions")
    return newest


def _rule(name: str) -> str:
    import re
    found = re.match(r"trades_(.+?)_\d{8}-\d{4}", name)
    return found.group(1) if found else "onbekend"


def write_reserve(out_dir: Path, table: Path, models: Path) -> Dict[str, Any]:
    """Reserve this round's window beside the table, before fit, walk-forward, Optuna or the selector."""
    table, out_dir = Path(table), Path(out_dir)
    data_end = table_end(table)
    meta = _read(Path(models) / f"lightgbm_all_{_rule(table.name)}.json")
    used = last_used_ms(meta)
    window = select_window(data_end, 0 if used is None else used, history_end(out_dir))
    payload: Dict[str, Any] = {"table": table.name, "data_end_ms": data_end,
                               "champion_used_through_ms": used, "weeks": WEEKS, "gap_ms": GAP_MS}
    if window is None:
        payload["why"] = ("no unseen window of 4 complete weeks after the last used decision, "
                          "and the last exam")
    else:
        start, end = window
        payload.update(start_ms=start, end_ms=end, text=said(window))
    _write(out_dir / RESERVE, payload)
    return payload


def reserve_or_skip(out_dir: Path, table: Path, models: Path) -> Dict[str, Any]:
    """Write the reserve, or a no-exam reserve when the table cannot be read. The round goes on."""
    import gzip
    import zlib
    try:
        return write_reserve(out_dir, table, models)
    except (gzip.BadGzipFile, EOFError, zlib.error, IndexError, OSError, ValueError) as error:
        payload = {"table": Path(table).name,
                   "why": f"the table could not be read ({type(error).__name__}); no exam this round"}
        _write(Path(out_dir) / RESERVE, payload)
        return payload


def history_rows(folder: Path) -> List[Dict[str, Any]]:
    return [row for row in (_read(Path(folder) / HISTORY).get("windows") or []) if isinstance(row, dict)]


def mark_examined(out_dir: Path, start: int, end: int, table: str, model: str) -> None:
    path = Path(out_dir) / HISTORY
    windows = history_rows(out_dir)
    row = {"start_ms": int(start), "end_ms": int(end), "table": table, "model": model}
    if windows and all(windows[-1].get(key) == row[key] for key in ("start_ms", "end_ms", "model")):
        return
    windows.append(row)
    _write(path, {"windows": windows})


def _same_table(recorded, table: str) -> bool:
    return isinstance(recorded, str) and raw_table(recorded) == raw_table(table)


def artifact_overlap(out_dir: Path, models: Path, start: int, table: str) -> Optional[str]:
    """Why a recorded learner reached the gap or the window, or None."""
    out_dir, models = Path(out_dir), Path(models)
    wf = _read(out_dir / "walk_forward.json")
    if _same_table(wf.get("table"), table) and type(wf.get("used_through_ms")) is int and wf["used_through_ms"] + GAP_MS > start:
        return "walk-forward used a decision inside the 14-day gap before the exam window"
    tuned = models / "tuned"
    if tuned.is_dir():
        for path in tuned.glob("params_*.json"):
            got = _read(path)
            if _same_table(got.get("table"), table) and type(got.get("read_until_ms")) is int and got["read_until_ms"] > start - GAP_MS:
                return "Optuna read a decision inside the 14-day gap before the exam window"
    selector = _read(out_dir / "strategy_selector.json")
    if (_same_table(selector.get("table"), table) and type(selector.get("used_through_ms")) is int
            and selector["used_through_ms"] + GAP_MS > start):
        return "the selector used a decision inside the 14-day gap before the exam window"
    return None


def overlap_warnings(out_dir: Path, models: Path, table: str) -> List[str]:
    """Old reports that name this table but do not say how far they read. A warning, not a block."""
    out_dir, models, found = Path(out_dir), Path(models), []
    wf = _read(out_dir / "walk_forward.json")
    if _same_table(wf.get("table"), table) and type(wf.get("used_through_ms")) is not int:
        found.append("walk-forward has no used_through_ms, so its overlap with the exam window was not checked")
    tuned = models / "tuned"
    if tuned.is_dir():
        for path in tuned.glob("params_*.json"):
            got = _read(path)
            if _same_table(got.get("table"), table) and type(got.get("read_until_ms")) is not int:
                found.append(f"{path.name} has no read_until_ms, so Optuna's overlap with the exam window was not checked")
    selector = _read(out_dir / "strategy_selector.json")
    if _same_table(selector.get("table"), table) and type(selector.get("used_through_ms")) is not int:
        found.append("the selector has no used_through_ms, so its overlap with the exam window was not checked")
    return found
