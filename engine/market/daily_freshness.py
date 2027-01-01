"""Calendar and publication status for the desk's US daily inputs. Read only."""
import calendar
from functools import lru_cache
import math
from pathlib import Path
import time

from live_inputs import macro_schedule
from tools import extra_inputs as xi

ETF_LABELS = {"btc": "ETF flows BTC (Farside)", "eth": "ETF flows ETH (Farside)"}
MACRO_LABELS = {"spx": "S&P 500", "vix": "VIX", "usd": "US dollar",
                "us_2y": "US 2-year yield", "us_10y": "US 10-year yield", "fed_funds": "Fed funds"}
# Only Training reads these files (Demo and Live ask the sites themselves); refresh_daily adds to them once a day.
TRAINING_FILES = {"Fear & Greed": "FEARGREED.csv", "Coinbase": "COINBASE_BTCUSD.csv", "DVOL": "DVOL_BTC.csv"}


def etf_schedule(now: int) -> tuple:
    """Alert at noon UTC on an open session. This does not change B107's lookup cutoff."""
    today = now // xi.DAY * xi.DAY
    if not xi.has_row("spx", today):
        return "closed", None, None
    day = today - xi.DAY
    while not xi.has_row("spx", day):
        day -= xi.DAY
    deadline = today + xi.ETF_AFTER
    return ("waiting" if now < deadline else "due"), day, deadline


def _stamp(path: Path) -> tuple | None:
    try:
        st = path.stat()
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


@lru_cache(maxsize=8)
def _etf_rows(data: Path, stamps: tuple) -> dict:
    try:
        return xi.etf_flows(data)
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=48)
def _macro_rows(path: Path, stamp: tuple) -> dict:
    # Only the newest handful of daily observations can be due now.
    try:
        with path.open("rb") as stream:
            header = stream.readline().decode("utf-8-sig")
            if stamp[0] > stream.tell() + 4096:
                stream.seek(stamp[0] - 4096)
                stream.readline()
            rows = xi.day_series([header, *stream.read().decode("utf-8").splitlines()])
    except (OSError, ValueError):
        return {}
    return dict(zip(rows[1], rows[2])) if rows else {}


def _newest(path: Path) -> int:
    """The last row's day or hour in ms, 0 without one."""
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 200))
            cell = stream.read().decode("utf-8").splitlines()[-1].split(",")[0]
        return int(cell) if cell.isdigit() else calendar.timegm(time.strptime(cell, "%Y-%m-%d")) * 1000
    except (OSError, ValueError, IndexError):
        return 0


def _status(schedule: tuple, available: bool) -> dict:
    state, day, deadline = schedule
    if state == "due":
        state = "current" if available else "late"
    if state == "closed":
        message = "closed, as expected"
    elif state == "waiting":
        message = "awaiting scheduled publication"
    else:
        date = time.strftime("%Y-%m-%d", time.gmtime(day / 1000))
        message = f"current through {date}" if state == "current" else f"late, expected {date}"
    return {"status": state, "expected_day_ms": day, "publication_ms": deadline, "message": message}


def statuses(data: Path, now: int) -> dict:
    """Use expected observations, rather than file age or a closed-day zero, to judge daily feeds."""
    etf = etf_schedule(now)
    phase, day, _ = etf
    files = tuple(data / "etf" / f"farside_{coin}_flows.csv" for coin in ETF_LABELS)
    flows = _etf_rows(data, tuple(_stamp(path) for path in files)) if phase == "due" else {}
    out = {}
    for coin, label in ETF_LABELS.items():
        days, values, seen = flows.get(coin, ((), (), ()))
        available = any(d == day and math.isfinite(v) and t <= now for d, v, t in zip(days, values, seen))
        out[label] = _status(etf, available)
    for code, series in xi.MACRO.items():
        if series not in MACRO_LABELS:
            continue
        schedule = macro_schedule(series, now)
        phase, day, _ = schedule
        found = {}
        if phase == "due":
            # Match the order of the normal macro reader when both names exist.
            for path in sorted((data / "macro" / f"{code}.csv", data / "macro" / f"FRED_{code}.csv")):
                if (stamp := _stamp(path)) is not None:
                    found = _macro_rows(path, stamp)
        out[MACRO_LABELS[series]] = _status(schedule, math.isfinite(found.get(day, math.nan)))
    yesterday = now // xi.DAY * xi.DAY - xi.DAY
    for label, name in TRAINING_FILES.items():
        out[label] = _status(("due", yesterday, None), _newest(data / "macro" / name) >= yesterday)
    return out
