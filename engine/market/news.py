"""News per hour from GDELT, as rule-test columns, from the analyst's stream (U20) as it grows.

Two sources, the first that is there: data/news/gdelt_hourly_crypto_econ.csv, the analyst's finished file (one row an
hour: crypto, economy and rates counts with their average tone), or while the stream still runs its work file,
data/news/_work/files.jsonl (one line per 15-minute GKG file: counts and the sum of their tones), summed by hour.
An hour counts from its end (hour H from H+1:00 UTC: the analyst's rule, its last file is stamped HH:45). Hours past
the newest whole streamed hour are unknown, so the columns fill in round by round as the stream goes on. An hour
inside the stream without any file is unknown too (GDELT misses some).
Columns (as they are, not in the trade's direction; the situation map judges them):
  news_crypto_1h, news_crypto_24h   crypto articles in the newest hour, and an hour on average over the last 24,
                                    each over the hourly typical of the 720 hours before those 24
  news_crypto_tone_24h              their average tone over the last 24 hours (GDELT's tone: below 0 is negative)
  news_econ_1h, news_econ_24h, news_econ_tone_24h   the same for the economy
Read-only; nothing here fetches anything.
"""
from __future__ import annotations

import calendar
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HOUR = 3_600_000
TYPICAL, DAY_HOURS, LEAST = 720, 24, 12   # hours of the typical; of the window; present hours the window needs
COLUMNS = ("news_crypto_1h", "news_crypto_24h", "news_crypto_tone_24h", "news_econ_1h", "news_econ_24h",
           "news_econ_tone_24h")
NAN = float("nan")


def _hour_ms(stamp: str) -> int:
    """'2020-01-01 13:00' or '20200101134500' (a GKG file) -> the hour's start in ms."""
    s = stamp.replace("-", "").replace(" ", "").replace(":", "").replace("T", "")
    return calendar.timegm((int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]), 0, 0)) * 1000


def _from_csv(path: Path) -> Dict[int, List[float]]:
    """{hour ms: [crypto, crypto tone sum, econ, econ tone sum, files]} of the analyst's finished file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    head = lines[0].split(",")
    at = [head.index(c) for c in ("hour_utc", "files_present", "crypto_articles", "crypto_tone_avg", "econ_articles",
                                  "econ_tone_avg")]
    out = {}
    for line in lines[1:]:
        p = line.split(",")
        if len(p) > max(at):
            c, e = float(p[at[2]] or 0), float(p[at[4]] or 0)
            out[_hour_ms(p[at[0]])] = [c, c * float(p[at[3]] or 0), e, e * float(p[at[5]] or 0), float(p[at[1]] or 0)]
    return out


def _from_work(path: Path) -> Dict[int, List[float]]:
    """The same, summed by hour from the stream's per-file lines (their tones are sums already)."""
    out: Dict[int, List[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            h = _hour_ms(str(r["file"])[:14])
        except (ValueError, KeyError, TypeError):
            continue   # a line being written
        got = out.setdefault(h, [0.0] * 5)
        for k, key in enumerate(("crypto", "crypto_tone", "econ", "econ_tone")):
            got[k] += float(r.get(key) or 0)
        got[4] += 1
    return out


def hours(data: Path, *, before: Optional[int] = None) -> Dict[str, Any]:
    """{"first", "last": the newest whole hour, "sums": running sums per hour from first (present, crypto, crypto tone,
    econ, econ tone), "source"}; {} without either file. Running sums: each trade's columns cost a few steps."""
    folder = Path(data) / "news"
    try:
        hourly = folder / "gdelt_hourly_crypto_econ.csv"
        finished = hourly.exists()
        if finished:
            rows, source = _from_csv(hourly), "the analyst's finished file"
        else:
            rows, source = _from_work(folder / "_work" / "files.jsonl"), "the stream so far"
        if before is not None:   # a future file cannot make an earlier partial hour count in a past replay
            rows = {at: row for at, row in rows.items() if at < before}
        whole = max(rows, default=None)
        if not finished and whole is not None and rows[whole][4] < 4:
            whole -= HOUR
    except (OSError, ValueError, IndexError):
        return {}
    if whole is None or not rows or whole < min(rows):
        return {}
    first = min(rows)
    sums = [[0.0] * 5]
    for k in range((whole - first) // HOUR + 1):
        r = rows.get(first + k * HOUR)
        step = [1.0, *r[:4]] if r and r[4] > 0 else [0.0] * 5
        sums.append([a + b for a, b in zip(sums[-1], step)])
    return {"first": first, "last": whole, "sums": sums, "source": source}


def values(n: Dict[str, Any], ts: int) -> Tuple[float, ...]:
    """The six COLUMNS at decision ts, from the hours out by then (hour H from H+1:00); NaN where unknown."""
    nan = (NAN,) * len(COLUMNS)
    if not n:
        return nan
    newest = (ts - HOUR) // HOUR * HOUR
    i = (newest - n["first"]) // HOUR + 1   # running-sum place just after the newest hour
    if newest > n["last"] or i - DAY_HOURS - TYPICAL < 0:
        return nan
    s = n["sums"]
    win = lambda a, b, k: s[b][k] - s[a][k]  # noqa: E731
    now, day, before = (i - 1, i), (i - DAY_HOURS, i), (i - DAY_HOURS - TYPICAL, i - DAY_HOURS)
    out: List[float] = []
    for count, tone in ((1, 2), (3, 4)):
        have = win(*before, 0)
        typical = win(*before, count) / have if have >= TYPICAL // 2 else 0.0
        seen, total = win(*day, 0), win(*day, count)
        out += [win(*now, count) / typical if win(*now, 0) and typical > 0 else NAN,
                total / seen / typical if seen >= LEAST and typical > 0 else NAN,
                win(*day, tone) / total if seen >= LEAST and total > 0 else NAN]
    return tuple(out)


def archive_ends(path: Path, header: bool) -> Tuple[str, str]:
    """Read the first data line and the last newline-terminated line of an archive."""
    with open(path, "rb") as fh:
        head = fh.read(4096).decode("utf-8", "replace").splitlines()
        offset = fh.seek(max(0, fh.seek(0, 2) - 4096))
        end = fh.read()
    k = 1 if header else 0
    tail = end.decode("utf-8", "replace").split("\n")[1 if offset else k:-1]
    return (head[k] if len(head) > k else ""), next((line for line in reversed(tail) if line.strip()), "")


def progress(data: Path) -> Optional[str]:
    """For the engine map, cheaply: how far the news goes, e.g. 'the stream so far: 2020-01-01 00:00 to 2020-01-06
    13:00 UTC'."""
    folder = Path(data) / "news"
    day = lambda s: time.strftime("%Y-%m-%d %H:00", time.gmtime(_hour_ms(s) / 1000))  # noqa: E731
    try:
        if (folder / "gdelt_hourly_crypto_econ.csv").exists():
            first, last = (line.split(",")[0] for line in archive_ends(folder / "gdelt_hourly_crypto_econ.csv", True))
            said = "the analyst's finished file"
        else:
            first, last = (str(json.loads(line).get("file", ""))[:14] for line in
                           archive_ends(folder / "_work" / "files.jsonl", False))
            said = "the stream so far"
        return f"{said}: {day(first)} to {day(last)} UTC"
    except (OSError, ValueError, IndexError):
        return None
