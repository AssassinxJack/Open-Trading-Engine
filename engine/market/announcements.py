"""Scheduled US announcements (announcements.csv): how many minutes a moment lies before and after each kind.
The bot's LightGBM inputs and the trainer both read this one calendar, so they see the same thing. Read-only, no
network: the file ships with the bot and is extended by hand or by an update.
shortcut: the time of a late release (shutdown of late 2025) is taken as 08:30 New York like every other one, and
whether a figure beat or missed the forecast is not known here.
"""
from __future__ import annotations

import bisect
import calendar
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402

KINDS = ("cpi", "jobs", "pce", "fed")    # inflation, jobs report, personal income and outlays (PCE), Fed rate decision
CAP_MIN = 1440.0                         # a day: anything further away counts as "nothing near"
FILE = ROOT / "announcements.csv"
del ROOT
_calendar: Optional[Dict[str, List[int]]] = None


def load(path: Path = FILE) -> Dict[str, List[int]]:
    """kind -> announcement times in ms, oldest first. A missing file or a bad line never raises: that kind (or
    that line) is simply unknown."""
    out: Dict[str, List[int]] = {k: [] for k in KINDS}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            when, kind = line.strip().split(",")
            out[kind.strip().lower()].append(calendar.timegm(time.strptime(when.strip(), "%Y-%m-%dT%H:%MZ")) * 1000)
        except (ValueError, KeyError):   # comment, empty line, unknown kind
            continue
    return {k: sorted(v) for k, v in out.items()}


def current() -> Dict[str, List[int]]:
    global _calendar
    if _calendar is None:
        _calendar = load()
    return _calendar


def around(ts_ms: int, cal: Optional[Dict[str, List[int]]] = None) -> List[float]:
    """Per kind, in KINDS order: minutes until its next announcement and minutes since its last one, capped at
    CAP_MIN. Both are NaN (unknown) when the file has no later announcement of that kind: past its last date the
    calendar cannot tell whether one was just published."""
    cal = current() if cal is None else cal
    out: List[float] = []
    for k in KINDS:
        times = cal.get(k) or []
        i = bisect.bisect_right(times, ts_ms)   # times[i] is the first one after ts_ms
        if i == len(times):
            out += [float("nan"), float("nan")]
        else:
            out += [min((times[i] - ts_ms) / 60_000, CAP_MIN),
                    min((ts_ms - times[i - 1]) / 60_000, CAP_MIN) if i else float("nan")]
    return out


def known_until(cal: Optional[Dict[str, List[int]]] = None) -> int:
    """The moment (ms) after which at least one kind is unknown; 0 when a kind has no dates at all."""
    cal = current() if cal is None else cal
    return min((cal[k][-1] if cal.get(k) else 0) for k in KINDS)
