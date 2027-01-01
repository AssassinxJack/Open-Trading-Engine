"""Extra model inputs for the trainer, read from files the user downloaded (read-only, no network):

  BTC          <klines>/BTCUSDT/1m/...            what bitcoin did in the last 15 and 60 minutes
  funding      <data>/fundingRate/<SYM>/<SYM>-fundingRate-YYYY-MM.zip      (data.binance.vision, futures/um/monthly)
  metrics      <data>/metrics/<SYM>/<SYM>-metrics-YYYY-MM-DD.zip           (futures/um/daily: open interest, long/short)
  macro        <data>/macro/*.csv                 FRED day series SP500, VIXCLS and DTWEXBGS (fredgraph.csv?id=...)
                                                  and FEARGREED, the crypto Fear & Greed index (download_binance.py);
                                                  FRED's DGS2, DGS10 and DFF, the US rates (the analyst's U20);
                                                  BTC_DOMINANCE.csv, CoinPaprika's print, known from its fetch time (research only)
  m2           <data>/m2/                         B173: US Board H.6 vintages, the euro area, Japan and
                                                  the ECB's month-average rates (m2, m2_values)
  gold         <data>/dashboard_feeds/dukascopy*.zip   XAUUSD UTC bid candles, for training ablation

Every value is taken from before the decision moment, so nothing leaks from the future. Anything missing, stale or
unreadable is NaN: the model then simply does not have that input for that trade.
The bot reads BTC, funding, open interest and the account ratio live (live_inputs.py computes them the same way),
and counts each macro observation from its public release time, using the same function as training.
"""
from __future__ import annotations

import bisect
import calendar
import csv
import datetime
import functools
import hashlib
import io
import logging
import math
import os
import re
import time
import zipfile
import zlib
from array import array
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.market import board_h6_archive, gold_extension as gx
from engine.market.gold_extension import GOLD_ARCHIVE, GOLD_BID_PREFIX, GOLD_OVERLAY

try:
    import binance_candles as bc
except ModuleNotFoundError:   # imported as tools.extra_inputs (live_inputs.py, in the bot)
    from tools import binance_candles as bc

M1, DAY = 60_000, 86_400_000
GOLD_FEATURE = "gold_bid_1m_bps"
_GOLD_BID_MONTH = gx.BID_MONTH
_ZIP_READ_ERRORS = (OSError, ValueError, OverflowError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error)
PROVISIONAL = "-provisional.zip"   # <symbol>-fundingRate-<YYYY-MM>-provisional.zip
NAN = float("nan")
log = logging.getLogger(__name__)
FETCHED = "fetched_ms"   # when refresh_daily first fetched a day row; rows from before B226 have none (legacy)
MACRO = {"SP500": "spx", "VIXCLS": "vix", "DTWEXBGS": "usd", "FEARGREED": "fng",
         "DGS2": "us_2y", "DGS10": "us_10y", "DFF": "fed_funds"}   # the rates, in percent as FRED gives them
RATES = ("us_2y", "us_10y", "fed_funds")
# older than this counts as unknown; macro from when the row was published: the dollar comes once a week, a day later
# after a holiday Monday
FRESH = {"funding": 3 * DAY, "metrics": 15 * M1, "macro": 10 * DAY}
# A metrics row with file time T is the figure Binance's API labels T + 5 minutes and publishes about 2 minutes after
# that label. Both replay and Live may use the row from T + 7 minutes onward.
PUBLISHED_AFTER = 7 * M1
METRIC_MS = 5 * M1
METRIC_ZIP_LIMIT = 16 * 1024**2
METRIC_FIELDS = (0, 1, 2, 6)
METRIC_COLUMNS = ("create_time", "symbol", "sum_open_interest", "count_long_short_ratio")
RESEARCH_METRICS = {
    "binance_top_account_ratio": "count_toptrader_long_short_ratio",
    "binance_top_position_ratio": "sum_toptrader_long_short_ratio",
    "binance_taker_buy_sell_ratio": "sum_taker_long_short_vol_ratio",
}


def _lines(path: Path) -> List[str]:
    """The first file inside a zip as text lines; a damaged or half-downloaded zip is reported and gives none."""
    try:
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            return io.TextIOWrapper(fh, encoding="utf-8-sig").read().splitlines()
    except _ZIP_READ_ERRORS + (IndexError,) as e:
        print(f"  SKIPPED, corrupt or incomplete: {path.name} ({type(e).__name__})", flush=True)
        return []


def _folder(data: Path, name: str) -> Path:
    """<data>/<name>, or the same folder one level deeper (a download that landed in data/New folder/<name>)."""
    direct = Path(data) / name
    if direct.is_dir() and any(direct.iterdir()):
        return direct
    return next((p for p in sorted(Path(data).glob(f"*/{name}")) if p.is_dir()), direct)


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return NAN


def gold(data: Path):
    path = Path(data).resolve() / GOLD_ARCHIVE
    try:
        with path.open("rb") as file:
            base = path, gx.archive_stamp(file)
    except OSError:
        return None
    try:
        overlay = gx.load(data, base)
    except gx.READ_ERRORS as exc:
        log.warning("Gold bid extension unavailable (%s)", type(exc).__name__)
        overlay = None
    return (*base, overlay)


def _read_gold_month(archive, year, month, member):
    try:
        start = calendar.timegm((year, month, 1, 0, 0, 0)) * 1000
        values = array("f", [NAN]) * (calendar.monthrange(year, month)[1] * 1440)
        info = archive.getinfo(member)
        if info.file_size > 4_000_000:
            raise ValueError("invalid bid month member")
        with archive.open(info) as stream:
            if stream.readline().rstrip() != b"timestamp,open,high,low,close":
                raise ValueError("unexpected bid candle columns")
            last = -1
            for line in stream:
                stamp, o, h, l, c = line.split(b",")
                minute, remainder = divmod(int(stamp) - start, M1)
                if remainder or not last < minute < len(values):
                    raise ValueError("invalid bid candle timestamp")
                last = minute
                op, high, low, close = map(float, (o, h, l, c))
                # Flat minutes are indistinguishable from carried quotes in the calendar-filled history.
                if 0 < low < high < math.inf and low <= min(op, close) <= max(op, close) <= high:
                    values[minute] = (close / op - 1) * 10_000
    except _ZIP_READ_ERRORS as exc:
        log.warning("Gold bid month %04d-%02d unavailable (%s)", year, month, type(exc).__name__)
        return None
    return start, values


@functools.lru_cache(maxsize=96)  # About 16 MiB per process, enough for a replay from 2020 through 2027.
def _gold_month(source, year, month):
    member = f"{GOLD_BID_PREFIX}{year:04d}_{month:02d}.csv"
    try:
        with source[0].open("rb") as file, zipfile.ZipFile(file) as archive:
            if gx.archive_stamp(file) == source[1] and archive.namelist().count(member) == 1:
                parsed = _read_gold_month(archive, year, month, member)
                if gx.archive_stamp(file) == source[1]:
                    return parsed
    except _ZIP_READ_ERRORS as exc:
        log.warning("Gold bid month %04d-%02d unavailable (%s)", year, month, type(exc).__name__)


@functools.lru_cache(maxsize=4)
def _gold_archive_months(path, stamp):
    usable, unavailable = [], []
    with path.open("rb") as file, zipfile.ZipFile(file) as archive:
        if gx.archive_stamp(file) != stamp:
            raise OSError("gold archive changed before validation")
        for member, count in sorted(Counter(archive.namelist()).items()):
            if match := _GOLD_BID_MONTH.fullmatch(member):
                year, month = match.groups()
                parsed = _read_gold_month(archive, int(year), int(month), member) if count == 1 else None
                months = usable if parsed is not None and any(map(math.isfinite, parsed[1])) else unavailable
                months.append(f"{year}-{month}")
        if gx.archive_stamp(file) != stamp:
            raise OSError("gold archive changed during validation")
    return tuple(usable), tuple(unavailable)


def gold_archive_months(data: Path):
    """Bid months with finite input and bid months with unusable data, by archive identity."""
    source = gold(data)
    if source is None:
        return (), ()
    try:
        usable, unavailable = _gold_archive_months(*source[:2])
        if not gx.same_archive(*source[:2]):
            return (), ()
    except _ZIP_READ_ERRORS:
        return (), ()
    extension_months = {time.strftime("%Y-%m", time.gmtime(stamp // 1000))
                        for stamp, (_, hi, lo, _) in (source[2][1].items() if source[2] else ())
                        if hi > lo}
    return tuple(sorted(set(usable) | extension_months)), unavailable


def gold_archive_usable(data: Path) -> bool:
    usable, unavailable = gold_archive_months(data)
    return bool(usable) and not unavailable


def gold_value(source, ts):
    """Use exactly the last completed UTC minute. Missing or flat bars have no value."""
    if source is None or ts < M1:
        return None
    if not gx.same_archive(*source[:2]):
        return NAN
    opened = (ts // M1 - 1) * M1
    if source[2] and opened > source[2][0]["base"]["last_open_ms"]:
        bar = source[2][1].get(opened)
        if bar:
            op, hi, lo, close = bar
            if hi > lo:
                return (close / op - 1) * 10_000
        return NAN
    year, month = time.gmtime(opened // 1000)[:2]
    cached = _gold_month(source[:2], year, month)
    if cached:
        start, values = cached
        return float(values[(opened - start) // M1])


CLOSES_SINCE = "OKX_CLOSES_SINCE_MS"


def minute_closes(klines: Path, symbol: str = "BTCUSDT", since: int = 0) -> Tuple[int, array]:
    """(first minute in ms, close per minute; NaN where a candle is missing) for all of a coin's 1m files, or those that begin at `since` or later.
    CLOSES_SINCE does the same for a whole process that needs late months only (engine_incumbent): all years of Bitcoin take 13 seconds a time."""
    since = since or int(os.environ.get(CLOSES_SINCE, 0))
    fs = [one for one in bc.files(klines, symbol, "1m") if one[0] >= since]
    t0, out = (fs[0][0] if fs else 0), array("d")
    on, off = bc.window(klines, symbol)   # outside it NaN, as a missing candle
    for _, f in fs:
        for b in bc.read_zip(f):
            k = (b["ts"] - t0) // M1
            if k >= len(out):
                out.extend([NAN] * (k + 1 - len(out)))
            if k >= 0 and on <= b["ts"] < off:
                out[k] = b["c"]
    return t0, out


def funding(data: Path, symbol: str) -> Tuple[List[int], List[float], List[float]]:
    """(settlement times ms, rate in bps, stated interval hours or NaN), oldest first. Rows: calc_time,
    funding_interval_hours, last_funding_rate. The hours let train_entry_model.paid_funding see a missing settlement.
    a month's provisional file (download_binance --daily, Binance's fundingRate history) is read only with
    DAILY=1 and only while that month has no month file; B312 rounds set DAILY=1, so Training reads it. Its hours are
    inferred, the gap before each row with 8 on the first row (download_binance.provisional_funding), not the next
    interval an archive month file states, so a missing slot in it is not always found. B366: that first row takes
    the last archive row's stated interval when the boundary gap matches it within a second (inferred continuity,
    never a measured interval), else its cadence is unknown (NaN). Exam settlements cannot establish post-exam cadence."""
    rows, firsts = [], set()
    found = sorted((_folder(data, "fundingRate") / symbol).glob(f"{symbol}-fundingRate-*.zip"))
    official = {f.name for f in found if not f.name.endswith(PROVISIONAL)}
    daily = os.environ.get(bc.DAILY) == "1"
    for f in found:
        prov = f.name.endswith(PROVISIONAL)
        if prov and (not daily or f.name.replace(PROVISIONAL, ".zip") in official):
            continue
        got = [(int(p[0]), _num(p[-1]) * 1e4, _num(p[1]) if len(p) > 2 else NAN, prov)
               for p in (line.split(",") for line in _lines(f)) if p[0].isdigit() and len(p) > 1]
        if prov and got:
            firsts.add(min(got)[0])
        rows += got
    rows.sort()
    for k, (t, bps, _, prov) in enumerate(rows):
        if prov and t in firsts:
            prev = k - 1
            pt, _, ph, pprov = rows[prev] if prev >= 0 else (0, 0.0, NAN, True)
            rows[k] = (t, bps, ph if not pprov and ph > 0 and abs(t - pt - ph * 3_600_000) <= 1_000 else NAN, prov)
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def _when(s: str) -> int:
    """'2022-01-13 00:05:00' (UTC) or a millisecond number -> ms."""
    if s.isdigit():
        return int(s)
    stamp = datetime.datetime.fromisoformat(s)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=datetime.timezone.utc)
    return int(stamp.timestamp() * 1000)


def metric_files(data: Path, symbol: str, span=None) -> List[Path]:
    """A coin's metrics files, limited to overlapping daily or monthly archives when a span is given."""
    files = sorted((_folder(data, "metrics") / symbol).glob(f"{symbol}-metrics-*.zip"))
    if span is None:
        return files
    first, last = (time.strftime("%Y-%m-%d", time.gmtime(max(0, ms) / 1000)) for ms in span)
    return [f for f in files if len(period := f.stem.removeprefix(f"{symbol}-metrics-")) in (7, 10)
            and first[:len(period)] <= period <= last[:len(period)]]


def metric_window(data, symbol):
    """The symbol's witnessed window, or an empty window when the evidence is missing or invalid."""
    folder = Path(data) / "klines"
    try:
        window = _metric_listings(folder, metric_file_stamp(folder / bc.LISTINGS)).get(symbol)
    except OSError:
        window = bc.listed(folder).get(symbol)
    if (not isinstance(window, (list, tuple)) or len(window) != 2
            or any(type(ms) is not int for ms in window) or not 0 <= window[0] < window[1]):
        return 0, 0
    return tuple(window)


def metric_file_stamp(path):
    with path.open("rb") as file:
        stamp = gx.archive_stamp(file)
    if stamp[-1] <= 0:
        raise OSError(f"{path.name}: no file change time")
    return stamp


@functools.lru_cache(maxsize=4)
def _metric_listings(folder, stamp):
    rows = bc.listed(folder)
    if metric_file_stamp(folder / bc.LISTINGS) != stamp:
        raise OSError("Binance listings changed during the read")
    return rows


def _metric_zip(path):
    with path.open("rb") as raw:
        size = os.fstat(raw.fileno()).st_size
        if size > METRIC_ZIP_LIMIT:
            raise ValueError(f"{path.name}: metrics archive too large")
        content = raw.read(size + 1)
    if len(content) != size:
        raise OSError(f"{path.name}: metrics archive changed during reading")
    return content


@functools.lru_cache(maxsize=8192)
def _metric_digest(path, stamp):
    digest = hashlib.sha256(_metric_zip(path)).hexdigest()
    if metric_file_stamp(path) != stamp:
        raise OSError(f"{path.name}: metrics archive changed during hashing")
    return digest


def metric_digest(path):
    """Hash a bounded ZIP, reusing the digest only with a verified change stamp."""
    try:
        stamp = metric_file_stamp(path)
    except OSError:
        return hashlib.sha256(_metric_zip(path)).hexdigest()
    return _metric_digest(path, stamp)


def _metric_rows(data, symbol, span, window, columns, fields, minimum, pins=None):
    on, off = window
    if on >= off:
        return {}
    rows = {}
    files = metric_files(data, symbol, span) if pins is None else [data / name for name in pins]
    for f in files:
        if pins is not None:
            content = _metric_zip(f)
            if hashlib.sha256(content).hexdigest() != pins[f.relative_to(data).as_posix()]:
                raise OSError(f"{f.name}: metrics archive changed before reading")
        period = f.stem.removeprefix(f"{symbol}-metrics-")
        try:
            day = _when(f"{period} 00:00:00") if len(period) == 10 else None
            if pins is None:
                content = _metric_zip(f)
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                member = archive.infolist()[0]
                if member.file_size > METRIC_ZIP_LIMIT:
                    raise ValueError("metrics CSV too large")
                with archive.open(member) as stream:
                    records = list(csv.reader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        except _ZIP_READ_ERRORS + (IndexError, csv.Error) as error:
            print(f"  Skipped Binance metrics {f.name} ({type(error).__name__})", flush=True)
            continue
        indices = fields
        for row in records:
            if "create_time" in row:
                indices = tuple(row.index(key) if key in row else None for key in columns)
                continue
            try:
                t, sym, *raw = (row[i] if i is not None else "" for i in indices)
                if sym != symbol:
                    continue
                at = _when(t)
                if not on <= at < off or at % METRIC_MS or (day is not None and not day <= at < day + DAY):
                    continue
                values = tuple(value if minimum <= value < math.inf else NAN for value in map(_num, raw))
                rows[at] = (NAN,) * len(raw) if at in rows else values
            except (ValueError, OverflowError, IndexError):
                continue
    return rows


def metrics(data: Path, symbol: str, span=None, *, expected_window=None, pins=None) -> Tuple[List[int], List[float], List[float]]:
    """(times ms, open interest in coins, long/short account ratio) every 5 minutes, oldest first. span: metric_files."""
    window = metric_window(data, symbol)
    if expected_window is not None and window != tuple(expected_window):
        if pins is not None:
            raise OSError(f"{symbol}: listing changed before reading Binance metrics")
        return [], [], []
    rows = _metric_rows(data, symbol, span, window, METRIC_COLUMNS, METRIC_FIELDS, math.nextafter(0, 1), pins)
    if metric_window(data, symbol) != window:
        if pins is not None:
            raise OSError(f"{symbol}: listing changed while reading Binance metrics")
        return [], [], []
    times = sorted(rows)
    return times, [rows[at][0] for at in times], [rows[at][1] for at in times]


def metric_research(data, symbol, published_ms, span=None):
    """Research observations, with an independent publication witness for each Binance sample time."""
    if not published_ms:
        return (), {}
    rows = _metric_rows(data, symbol, span, metric_window(data, symbol),
                        (*METRIC_COLUMNS[:2], *RESEARCH_METRICS.values()),
                        (0, 1, None, None, None), 0)
    dated = {at: (max(ready, at + METRIC_MS), values) for at, values in rows.items()
             if type(ready := published_ms.get(at)) is int and ready >= at}
    return sorted(dated), dated


def metric_research_values(series, ts):
    times, dated = series or ((), {})
    closed = ts - METRIC_MS
    for index in range(bisect.bisect_right(times, closed) - 1, -1, -1):
        at = times[index]
        if closed - at > FRESH["metrics"]:
            break
        ready, values = dated[at]
        if ready <= ts:
            return dict(zip(RESEARCH_METRICS, values))
    return {}


# published: the time of day a row counts from. B72: S&P and VIX from 16:30
SPX_AT, USD_AT = 16 * 3_600_000 + 30 * M1, 21 * 3_600_000 + 30 * M1
RATES_AT = 22 * 3_600_000   # B106: day X's rate is on FRED on X+1 at about 4:15 PM Eastern
CLOSED = ("2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09")   # NYSE's one-off closures (a storm, state funerals)


def _nth(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """The n-th weekday (Monday 0) of a month; n = -1: the last."""
    if n < 0:
        d = datetime.date(year + month // 12, month % 12 + 1, 1) - datetime.timedelta(days=1)
        return d - datetime.timedelta(days=(d.weekday() - weekday) % 7)
    d = datetime.date(year, month, 1)
    return d + datetime.timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))


def _easter(year: int) -> datetime.date:
    """Easter Sunday (the Gregorian rule of Meeus, Jones and Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    l_ = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month, day = divmod(h + l_ - 7 * m + 114, 31)
    return datetime.date(year, month, day + 1)


def _observed(d: datetime.date, saturday: bool = True) -> Optional[datetime.date]:
    """A fixed-date holiday on a Saturday is kept the Friday before (saturday=False: not at all), on a Sunday the
    Monday after."""
    if d.weekday() == 5:
        return d - datetime.timedelta(days=1) if saturday else None
    return d + datetime.timedelta(days=1) if d.weekday() == 6 else d


@functools.lru_cache(maxsize=None)
def holidays(kind: str, year: int) -> frozenset:
    """The US weekdays of a year without a FRED row, as day starts in ms UTC. "nyse": the stock exchange is
    closed (spx, vix); "fed": a federal holiday (usd, the Fed's H.10)."""
    D, before = datetime.date, datetime.timedelta(days=2)
    days = {_nth(year, 1, 0, 3), _nth(year, 2, 0, 3), _nth(year, 5, 0, -1), _nth(year, 9, 0, 1), _nth(year, 11, 3, 4),
            _observed(D(year, 7, 4)), _observed(D(year, 12, 25))}
    if kind == "nyse":   # Good Friday; a New Year's Day on a Saturday leaves Friday 31 December open
        days |= {_easter(year) - before, _observed(D(year, 1, 1), saturday=False), *map(D.fromisoformat, CLOSED)}
        days |= {_observed(D(year, 6, 19))} if year >= 2022 else set()
    else:                # Columbus Day and Veterans Day too; New Year's Day on a Saturday: Friday 31 December
        days |= {_nth(year, 10, 0, 2), _observed(D(year, 11, 11)), _observed(D(year, 1, 1)), _observed(D(year + 1, 1, 1))}
        days |= {_observed(D(year, 6, 19))} if year >= 2021 else set()
    return frozenset(calendar.timegm(d.timetuple()) * 1000 for d in days if d and d.year == year)


def _wday(day_ms: int) -> int:
    """Monday 0 .. Sunday 6, by day arithmetic: time.gmtime fails on Windows before 1970 (1 Jan 1970 was a Thursday)."""
    return (day_ms // DAY + 3) % 7


def _closed(kind: str, day_ms: int) -> bool:
    year = (datetime.date(1970, 1, 1) + datetime.timedelta(days=day_ms // DAY)).year
    return _wday(day_ms) >= 5 or day_ms // DAY * DAY in holidays(kind, year)


def has_row(name: str, day_ms: int) -> bool:
    """Whether this day gets a row: Fear & Greed every day; FRED's series on weekdays that are no holiday for
    them (Live does not wait for a row that never comes). B106: Fed funds has a row every day, the yields on the
    Fed's working days."""
    return name in ("fng", "fed_funds") or not _closed("fed" if name in ("usd", *RATES) else "nyse", day_ms)


def published(name: str, day_ms: int) -> int:
    """Return when a daily observation becomes available to training and Live.
      spx, vix  from 16:30 UTC on the next day the NYSE is open (Friday's close: Monday; Wednesday's before
                Thanksgiving: Friday)
      usd       from 21:30 UTC on the Monday after its week: the Fed's H.10 gives a whole week on that Monday (on the
                Tuesday when that Monday is a federal holiday)
      fng       from 00:00 UTC of its own day, when alternative.me publishes it
      us_2y, us_10y, fed_funds  B106: from 22:00 UTC on the next Fed working day (X+1, or Monday for a Friday or a
                weekend row of Fed funds)
    the NYSE and federal holidays are counted (holidays); before, training counted a row a day early over them."""
    if name == "fng":
        return day_ms
    if name in RATES:
        d = day_ms + DAY
        while _closed("fed", d):
            d += DAY
        return d + RATES_AT
    if name == "usd":
        d = day_ms + (7 - _wday(day_ms)) * DAY
        while _closed("fed", d):
            d += DAY
        return d + USD_AT
    d = day_ms + DAY
    while _closed("nyse", d):
        d += DAY
    return d + SPX_AT


def day_series(lines: List[str]) -> Optional[Tuple[str, List[int], List[float], List[int]]]:
    """(short name, day starts in ms UTC, values, when each row counts from) of a FRED day file's lines, or of Fear &
    Greed in the same shape; None for another file. The series is known by the second word of the header row; days
    without a value are left out."""
    name = MACRO.get(lines[0].split(",")[-1].strip().upper()) if lines else None
    if not name:
        return None
    days, vals = [], []
    for line in lines[1:]:
        p = line.split(",")
        v = _num(p[-1])
        if len(p) > 1 and len(p[0]) == 10 and not math.isnan(v):
            try:
                days.append(calendar.timegm((int(p[0][0:4]), int(p[0][5:7]), int(p[0][8:10]), 0, 0, 0)) * 1000)
            except ValueError:
                continue
            vals.append(v)
    return name, days, vals, [published(name, d) for d in days]


def macro(data: Path) -> Dict[str, Tuple[List[int], List[float], List[int]]]:
    """The day series in data/macro by short name (spx, vix, usd, fng): (day starts, values, when each counts from),
    whatever the files are called."""
    out: Dict[str, Tuple[List[int], List[float], List[int]]] = {}
    for f in sorted(_folder(data, "macro").glob("*.csv")):
        try:
            got = day_series(f.read_text(encoding="utf-8-sig").splitlines())
        except (OSError, UnicodeDecodeError, ValueError, IndexError) as e:
            log.warning("macro file %s not read (%s: %s)", f.name, type(e).__name__, e)   # say why, never drop silently
            continue
        if got:
            out[got[0]] = got[1:]
    return out


def macro_values(series: Dict[str, Tuple[List[int], List[float], List[int]]], ts: int) -> Dict[str, float]:
    """spx_1d_pct, spx_5d_pct, vix, usd_5d_pct and fear_greed at decision moment ts, from the newest row published by
    then (published). The trainer (lookup) and the bot (live_inputs.lookup) both call this one."""
    out: Dict[str, float] = {}
    for key, (_days, vals, counts) in series.items():
        i = bisect.bisect_right(counts, ts) - 1
        if i < 0 or ts - counts[i] > FRESH["macro"]:
            continue
        if key == "fng":
            out["fear_greed"] = vals[i]   # 0 = extreme fear, 100 = extreme greed
        elif key == "vix":
            out["vix"] = vals[i]
        elif key == "usd" and i >= 5:
            out["usd_5d_pct"] = _pct(vals[i], vals[i - 5])
        elif key == "spx" and i >= 5:
            out["spx_1d_pct"], out["spx_5d_pct"] = _pct(vals[i], vals[i - 1]), _pct(vals[i], vals[i - 5])
        elif key in RATES:   # the level, in percent
            out[key] = vals[i]
    if "us_10y" in out and "us_2y" in out:
        out["us_10y_minus_2y"] = out["us_10y"] - out["us_2y"]   # below zero: the curve is inverted
    return out


HOUR = 3_600_000


def hourly(path: Path) -> Tuple[List[int], List[float]]:
    """(hour start ms, close) of a file written by download_binance --coinbase or --dvol; empty when there is none."""
    try:
        rows = [line.split(",") for line in Path(path).read_text(encoding="utf-8").splitlines()[1:] if line]
    except OSError:
        return [], []
    return [int(r[0]) for r in rows], [float(r[1]) for r in rows]


def book_depth(data: Path, symbol: str) -> Tuple[array, array, array]:
    """(snapshot ms, bid/ask imbalance within 0.2%, within 1%) of every bookDepth file of one coin, oldest first.
    A file holds a snapshot every 30 s of the notional within -5 ... +5% of the price, cumulative per side
    (negative: bids). Imbalance = (bids - asks) / (bids + asks): above 0 more buyers than sellers near the price.
    only the 0.2% and 1% rows are kept, and one snapshot a minute, its last: a decision at a whole minute takes
    the last snapshot before it, so the values are the same, at about a quarter of the time and half the memory."""
    times, i02, i1 = array("q"), array("d"), array("d")
    for f in sorted((Path(data) / "bookDepth" / symbol).glob(f"{symbol}-bookDepth-????-??-??.zip")):
        day = calendar.timegm(time.strptime(f.name[-14:-4], "%Y-%m-%d")) * 1000
        if day < int(os.environ.get(CLOSES_SINCE, 0)):   # as minute_closes: a process that needs late months only
            continue
        snap: Dict[float, float] = {}
        last = None
        for line in _lines(f)[1:] + ["end,0,0,0"]:   # the sentinel closes the day's last snapshot
            t, pct, _depth, notional = line.split(",")
            if t != last and snap:
                hh, mm, ss = last[-8:].split(":")
                at = day + (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 1000
                v02, v1 = ((b - a) / (b + a) if b + a > 0 else NAN for b, a in   # by number: 1, 1.00 or 0.2
                           ((snap.get(-k, 0.0), snap.get(k, 0.0)) for k in (0.2, 1.0)))
                if times and times[-1] // M1 == at // M1:   # the same minute: its later snapshot wins
                    times[-1], i02[-1], i1[-1] = at, v02, v1
                else:
                    times.append(at)
                    i02.append(v02)
                    i1.append(v1)
                snap = {}
            last = t
            p = _num(pct)
            if abs(p) in (0.2, 1.0):   # the rows the two inputs use
                snap[p] = _num(notional)
    return times, i02, i1


BOOK_FRESH = 2 * M1   # a snapshot older than this at the decision counts as unknown (a gap in Binance's file)


def book_values(book: Tuple[Any, Any, Any], ts: int) -> Tuple[float, float]:
    """(imbalance within 0.2%, within 1%) of the last snapshot taken before decision moment ts, unsigned."""
    times, i02, i1 = book
    i = bisect.bisect_left(times, ts) - 1   # strictly before ts: a snapshot at the decision moment is not yet used
    return (i02[i], i1[i]) if i >= 0 and ts - times[i] <= BOOK_FRESH else (NAN, NAN)


def daily_series(path: Path) -> Tuple[List[int], List[float], List[int]]:
    """Closed UTC days, their values and first-fetch times. Legacy rows have a zero fetch time."""
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return [], [], []
    days, values, fetched = [], [], []
    for line in filter(None, lines[1:]):
        day, value, *stamps = line.split(",")
        stamp = stamps[0].strip() if stamps else ""
        if stamp and not stamp.isdecimal():
            continue
        days.append(int(day))
        values.append(float(value))
        fetched.append(_seen(stamp))
    return days, values, fetched


def stable_supply(data: Path) -> Tuple[List[int], List[float], List[int]]:
    """USDT plus USDC, available once both supplies for the day are known."""
    (days, values, fetched), usdc = (daily_series(Path(data) / "macro" / f"STABLE_{c}.csv") for c in ("USDT", "USDC"))
    other = {d: (v, t) for d, v, t in zip(*usdc)}
    both = [(d, v + other[d][0], max(t, other[d][1])) for d, v, t in zip(days, values, fetched) if d in other]
    return tuple(map(list, zip(*both))) if both else ([], [], [])


def candidates(data: Path, symbol: str) -> Dict[str, Any]:
    """The candidate inputs of the rule test (B47, B49) for one coin, from what download_binance put in data."""
    prem = Path(data) / "premium"
    return {"premium": minute_closes(prem, symbol) if (prem / symbol / "1m").is_dir() else (0, array("d")),
            "coinbase": hourly(Path(data) / "macro" / "COINBASE_BTCUSD.csv"), "dvol": hourly(Path(data) / "macro" / "DVOL_BTC.csv"),
            "book": book_depth(data, symbol), "stable": stable_supply(data),
            "bybit": daily_series(Path(data) / "bybit" / f"{symbol}_ratio_1d.csv")}


DAY_FRESH = 3 * DAY   # a day's row older than this counts as unknown
DOM_FRESH = 3 * DAY   # a dominance print older than this counts as unknown
CZ_AFTER = 3_600_000   # a Coinalyze day row counts from an hour after its day ended (its publish time unknown)
ETF_AFTER, ETF_FRESH = 12 * 3_600_000, 5 * DAY   # B107 (analyst, U20): day X's flows from X+1 12:00 UTC; long weekends
OPTIONS_FRESH = 2 * 3_600_000   # an hourly snapshot older than this counts as unknown
CHAIN_AFTER = 12 * 3_600_000    # B110 (analyst, U20): day X's on-chain row from X+1 12:00 UTC (Coin Metrics "flash")
WHALE_HOURS, WHALE_TYPICAL = (1, 6, 24), 720   # the sums asked for; the hours a coin's typical size is taken over


def whales(data: Path, coins: Tuple[str, ...]) -> Dict[str, Any]:
    """The owner's Whale Alert export (data/Whale_alert/whale_hourly_flows.csv, analyst U22) for these coins:
    {"span": (first hour ms, last hour ms), coin: (running sum of net US$ to exchanges, of its size)}, one place per
    hour of the export's span; an hour without a post counts as 0 there. Empty without the file."""
    try:
        lines = (Path(data) / "Whale_alert" / "whale_hourly_flows.csv").read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    hour = lambda s: calendar.timegm((int(s[:4]), int(s[5:7]), int(s[8:10]), int(s[11:13]), 0, 0)) * 1000  # noqa: E731
    rows = [line.split(",") for line in lines[1:] if line.count(",") >= 6]
    if not rows:
        return {}
    first, last = hour(rows[0][0]), max(hour(r[0]) for r in rows)
    n = (last - first) // 3_600_000 + 1
    out: Dict[str, Any] = {"span": (first, last)}
    for coin in dict.fromkeys(coins):
        net = [0.0] * n
        for r in rows:
            if r[1] == coin:
                net[(hour(r[0]) - first) // 3_600_000] += _num(r[6]) if _num(r[6]) == _num(r[6]) else 0.0
        cum, size = [0.0], [0.0]
        for v in net:
            cum.append(cum[-1] + v)
            size.append(size[-1] + abs(v))
        out[coin] = (cum, size)
    return out


def whale_values(w: Dict[str, Any], coin: str, ts: int) -> Tuple[float, ...]:
    """The coin's net US$ to exchanges over the last 1, 6 and 24 hours usable at decision ts (hour H from H+1:00),
    each over that many hours of its typical size (its mean hourly size over the WHALE_TYPICAL hours before the 24),
    unsigned (above 0: towards exchanges). NaN outside the export or without a typical size."""
    nan = (NAN,) * len(WHALE_HOURS)
    if coin not in w:
        return nan
    first, last_hour = w["span"]
    newest = (ts - 3_600_000) // 3_600_000 * 3_600_000   # the newest hour out by ts
    i = (newest - first) // 3_600_000 + 1                # running-sum place just after it
    back = max(WHALE_HOURS) + WHALE_TYPICAL
    if newest > last_hour or i - back < 0:
        return nan
    cum, size = w[coin]
    typical = (size[i - max(WHALE_HOURS)] - size[i - back]) / WHALE_TYPICAL
    return tuple((cum[i] - cum[i - k]) / (typical * k) for k in WHALE_HOURS) if typical > 0 else nan


def _seen(cell: str) -> int:
    """A row's first-fetch time in ms; 0 (known from the start, as before B226) when the cell is blank."""
    return int(cell) if cell.strip().isdecimal() else 0


def onchain(data: Path) -> Dict[str, Tuple[List[int], List[List[float]], List[int]]]:
    """{"btc", "eth"}: (day starts ms, [active addresses, coins into exchanges, coins out of them], first-fetch ms) of
    the analyst's Coin Metrics file (data/onchain/coinmetrics_btc_eth_daily.csv). B226: the first-fetch time is 0 for a
    legacy row; a value counts only from it (onchain_values)."""
    out: Dict[str, Tuple[List[int], List[List[float]], List[int]]] = {"btc": ([], [], []), "eth": ([], [], [])}
    try:
        lines = (Path(data) / "onchain" / "coinmetrics_btc_eth_daily.csv").read_text(encoding="utf-8").splitlines()
        head = lines[0].split(",")
        at = [head.index(c) for c in ("asset", "time", "AdrActCnt", "FlowInExNtv", "FlowOutExNtv")]
    except (OSError, IndexError, ValueError):
        return out
    fe = head.index(FETCHED) if FETCHED in head else None
    for line in lines[1:]:
        p = line.split(",")
        if len(p) > max(at) and p[at[0]] in out and len(p[at[1]]) >= 10:
            try:
                day = datetime.date.fromisoformat(p[at[1]][:10])
            except ValueError:
                continue
            days, vals, seen = out[p[at[0]]]
            days.append(calendar.timegm(day.timetuple()) * 1000)
            vals.append([_num(p[k]) for k in at[2:]])
            fetched = p[fe].strip() if fe is not None and len(p) > fe else ""
            seen.append((_seen(fetched) or 10**16) if fetched else 0)
    for coin, (days, vals, seen) in out.items():
        rows = sorted(zip(days, vals, seen), key=lambda row: row[0])
        out[coin] = tuple([row[i] for row in rows] for i in range(3))
    return out


def onchain_values(chain: Dict[str, Tuple[List[int], List[List[float]], List[int]]], ts: int) -> Tuple[float, float, float]:
    """(BTC's and ETH's net flow out of exchanges as a share of the day's flows in and out, -1 to 1; BTC's active
    addresses against 7 days before, in percent), from the newest day out by decision ts (CHAIN_AFTER after its day),
    unsigned; NaN when none is fresh (DAY_FRESH). B226: and only once that row was first fetched (seen <= ts): the
    value Live had at ts, not a later correction."""
    out = []
    for coin in ("btc", "eth"):
        days, vals, seen = chain.get(coin) or ([], [], [])
        i = bisect.bisect_right(days, ts - DAY - CHAIN_AFTER) - 1
        ok = (i >= 0 and ts - days[i] - DAY - CHAIN_AFTER <= DAY_FRESH and vals[i][1] + vals[i][2] > 0
              and seen[i] <= ts)
        out.append((vals[i][2] - vals[i][1]) / (vals[i][1] + vals[i][2]) if ok else NAN)
        if coin == "btc":
            j = bisect.bisect_right(days, days[i] - 7 * DAY) - 1 if ok else -1   # days are in order, as for i
            back = vals[j][0] if j >= 0 and days[j] == days[i] - 7 * DAY and seen[j] <= ts else NAN
            active = (vals[i][0] / back - 1) * 100 if 0 < back < math.inf and 0 <= vals[i][0] < math.inf else NAN
    return out[0], out[1], active


def options(data: Path, currency: str = "BTC") -> Tuple[List[int], List[List[float]]]:
    """(snapshot ms, [put_call_oi, atm_iv, skew_iv]) of tools/collect_options.py's file."""
    try:
        lines = (Path(data) / "options" / f"{currency}_hourly.csv").read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], []
    rows = [line.split(",") for line in lines[1:] if line]
    return [int(r[0]) for r in rows], [[_num(r[1]), _num(r[3]), _num(r[4])] for r in rows]


def options_values(opts: Tuple[List[int], List[List[float]]], ts: int) -> Tuple[float, float, float]:
    """(put/call open interest, ATM IV, skew) of the newest snapshot taken before decision ts, as they are; a
    snapshot counts from its own minute. NaN when none is fresh."""
    times, vals = opts
    i = bisect.bisect_left(times, ts) - 1
    return tuple(vals[i]) if i >= 0 and ts - times[i] <= OPTIONS_FRESH else (NAN, NAN, NAN)


def etf_unpublished(p: List[str], at: int, day_ms: int) -> bool:
    """Farside's row of an OPEN market day whose flows are not in: a Total of 0.0 while half or more of the fund cells
    are empty (the newest day before the funds have reported). Unknown, not a zero flow. A day the NYSE was shut (the
    holiday calendar, _closed) is never unpublished: nothing was created or redeemed, so its flow is a real 0 (Farside shows
    those days all empty). A real zero day on an open day has its funds filled (at most 2 of 11 are empty there: funds that
    did not exist yet), so it stays 0.
    The half-empty cutoff is specific to the source table format."""
    cells = p[1:at]
    return (bool(cells) and _num(p[at]) == 0 and 2 * sum(1 for c in cells if not c.strip()) >= len(cells)
            and not _closed("nyse", day_ms))


def etf_flows(data: Path) -> Dict[str, Tuple[List[int], List[float], List[int]]]:
    """{"btc", "eth"}: (US trading day starts ms, total spot ETF flow in US$ millions, first-fetch ms) of the analyst's
    Farside files (data/etf/farside_<coin>_flows.csv, the "Total" column); a day without a total is left out. B171a: an
    open-market day Farside has not filled in (etf_unpublished) stays in the list with NaN: unknown, so the reader says
    unknown and does not fall back to an older day or to 0. A NYSE holiday keeps its 0 (no flow happened); the missing values
    follow the holiday calendar. B226: the first-fetch time (0 for a legacy row) gates the value in etf_values. Training and
    Live both read the files through this."""
    out: Dict[str, Tuple[List[int], List[float], List[int]]] = {}
    for coin in ("btc", "eth"):
        days, vals, seen = [], [], []
        try:
            lines = (Path(data) / "etf" / f"farside_{coin}_flows.csv").read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            lines = []
        head = lines[0].split(",") if lines else []
        at = head.index("Total") if "Total" in head else None
        fe = head.index(FETCHED) if FETCHED in head else None
        for line in lines[1:] if at is not None else ():
            p = line.split(",")
            v = _num(p[at]) if len(p) > at else NAN
            if v == v and len(p[0]) == 10:
                day = calendar.timegm((int(p[0][:4]), int(p[0][5:7]), int(p[0][8:10]), 0, 0, 0)) * 1000
                days.append(day)
                vals.append(NAN if etf_unpublished(p, at, day) else v)
                seen.append(_seen(p[fe]) if fe is not None and len(p) > fe else 0)
        out[coin] = (days, vals, seen)
    return out


def btc_dominance(data: Path) -> Tuple[List[int], List[float]]:
    """(fetched_utc_ms, btc_dominance_pct) of data/macro/BTC_DOMINANCE.csv, sorted by timestamp.
    One CoinPaprika print a UTC day, appended by the daily refresh. The file stays in write order: two responses can
    cross midnight and land out of order, and the lookup bisects, so the pairs are sorted here. Empty without the file."""
    try:
        lines = (Path(data) / "macro" / "BTC_DOMINANCE.csv").read_text(encoding="utf-8").splitlines()
    except OSError:
        return [], []
    pairs = []
    for line in lines[1:]:
        p = line.split(",")
        if len(p) < 3:
            continue
        try:
            ms = int(p[0])
        except ValueError:
            continue
        v = _num(p[2])
        if v == v:
            pairs.append((ms, v))
    pairs.sort()
    return [ms for ms, _ in pairs], [v for _, v in pairs]


def btc_dominance_values(series: Tuple[List[int], List[float]], ts: int) -> float:
    """The newest print whose fetched_utc_ms is at or before decision ts, as it is. A row counts only from the
    moment it was fetched, never earlier. NaN before the first row and when that print is older than DOM_FRESH (3 days;
    a print exactly 3 days old still counts)."""
    times, vals = series if series else ([], [])
    i = bisect.bisect_right(times, ts) - 1
    if i < 0 or ts - times[i] > DOM_FRESH:
        return NAN
    return vals[i]


def etf_values(flows: Dict[str, Tuple[List[int], List[float], List[int]]], ts: int) -> Tuple[float, float]:
    """(BTC's, ETH's) spot ETF flow of the newest day out by decision ts, unsigned; NaN when none is fresh. B226: NaN
    too while that day's row was not yet first fetched (seen > ts): no later look-back to an older day."""
    out = []
    for coin in ("btc", "eth"):
        days, vals, seen = flows.get(coin) or ([], [], [])
        i = bisect.bisect_right(days, ts - DAY - ETF_AFTER) - 1
        ok = i >= 0 and ts - days[i] - DAY - ETF_AFTER <= ETF_FRESH and seen[i] <= ts
        out.append(vals[i] if ok else NAN)
    return out[0], out[1]


# ---------- B173: M2 money supply (US year-on-year is a champion input; the other three stay table columns) ----------
# US: the Board's dated H.6 Table 1 releases are eligible on the following UTC day.
# ECB and BoJ revisions count from their recorded first-seen time. Missing values stay unknown.
M2_FX_LAG_DAYS = 3     # the ECB's month average is final at the month's end; three days of slack
M2_FRESH = 75 * DAY    # a month first released longer ago than this counts as unknown (releases come every month)
M2_KEEP = 15           # months a snapshot keeps: the newest, the one a year before it, and slack for a lagging member
M2_FILES = {"us": board_h6_archive.ARCHIVE, "ea": "ea_m2.csv", "jp": "jp_m2.csv", "fx": "fx_ecb_month.csv"}


def month_index(s: str) -> int:
    """'2026-10' or '2026-10-01' -> a count of months, so a year back is 12 less."""
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def month_end(index: int) -> int:
    """The first moment after the month, ms UTC."""
    n = index + 1
    return calendar.timegm((n // 12, n % 12 + 1, 1, 0, 0, 0)) * 1000


def _csv_rows(path: Path) -> List[List[str]]:
    try:
        return [line.split(",") for line in path.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    except (OSError, UnicodeError):
        return []


def _series(snapshots: List[Tuple[int, Dict[int, float]]]) -> Dict[str, Any]:
    """snapshots: (known from ms, {month index: value}) in any order; each keeps its newest M2_KEEP months. 'first': when a
    month first appeared in any of them."""
    times, states, first = [], [], {}
    for t, st in sorted(snapshots, key=lambda s: s[0]):
        keep = dict(sorted(st.items())[-M2_KEEP:])
        times.append(t)
        states.append(keep)
        for m in keep:
            first.setdefault(m, t)
    return {"times": times, "states": states, "first": first}


def _updates(rows: List[List[str]]) -> Dict[str, Any]:
    """The euro area's or Japan's file (month, value, seen ms, previous value): each row is an update from the time we saw
    it; a row without that time is skipped."""
    events = []
    for r in rows:
        try:
            m, v = month_index(r[0]), float(r[1])
        except (ValueError, IndexError):
            continue
        seen = r[2].strip() if len(r) > 2 else ""
        if seen.isdigit():
            events.append((int(seen), m, v))
    events.sort()
    cur, snaps = {}, []
    for t, m, v in events:
        cur[m] = v
        snaps.append((t, dict(cur)))
    return _series(snaps)


def us_m2_archive(folder: Path) -> dict:
    """Load complete Board release snapshots and keep an empty state at every eligible gap."""
    try:
        releases = board_h6_archive.read_archive(folder / M2_FILES["us"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {day: {month_index(month): value for month, value in release["months"].items() if value is not None}
            for day, release in releases.items()}


def us_m2_series(vintages):
    if not vintages:
        return None
    series = _series([(int(board_h6_archive.eligible_at(datetime.date.fromisoformat(day)).timestamp()) * 1000, rows)
                      for day, rows in vintages.items()])
    series["observation_fresh"] = True
    return series


def m2(data: Path, *, training=False) -> Dict[str, Any]:
    """Load M2 and FX series from data/m2. Both values of the legacy training flag use the same release clock."""
    folder, out = Path(data) / "m2", {}
    out["us"] = us_m2_series(us_m2_archive(folder))
    for k in ("ea", "jp"):
        s = _updates(_csv_rows(folder / M2_FILES[k]))
        out[k] = s if s["times"] else None
    out["fx"] = {}
    for r in _csv_rows(folder / M2_FILES["fx"]):   # month, US$ per euro, yen per euro (month averages)
        try:
            out["fx"][month_index(r[0])] = (float(r[1]), float(r[2]))
        except (ValueError, IndexError):
            continue
    return out


def _m2_at(series: Optional[Dict[str, Any]], ts: int) -> Optional[Tuple[Dict[int, float], int]]:
    """(the months known at ts, the newest of them), None when nothing is known or the newest was released too long ago."""
    if not series:
        return None
    i = bisect.bisect_right(series["times"], ts) - 1
    if i < 0 or not series["states"][i]:
        return None
    state = series["states"][i]
    newest = max(state)
    if series.get("observation_fresh") and ts - month_end(newest) > M2_FRESH:
        return None
    return (state, newest) if ts - series["first"][newest] <= M2_FRESH else None


def _m2_usd(fx: Dict[int, Tuple[float, float]], got: Dict[str, Any], month: int, ts: int) -> float:
    """The three economies' M2 of one month in billions of US$ at that month's average rates (US$ bn; euro million; yen
    100 million); NaN when a figure or the rate is not known at ts."""
    rate = fx.get(month)
    try:
        us, ea, jp = (got[k][0][month] for k in ("us", "ea", "jp"))
    except KeyError:
        return NAN
    if rate is None or month_end(month) + M2_FX_LAG_DAYS * DAY > ts:
        return NAN
    usd_eur, jpy_eur = rate
    return us + ea / 1e3 * usd_eur + jp * 0.1 / (jpy_eur / usd_eur)


def m2_values(m: Optional[Dict[str, Any]], ts: int) -> Tuple[float, float, float, float]:
    """Year-on-year % of US M2, euro-area M2 and Japan's M2 (each in its own money) and of the three added up in US$
    at month-average rates, as known at decision ts. A figure counts only from its release (m2 above); the global sum
    only for a month all three have published (the newest of the slowest). NaN: nothing known, too old, or a member
    missing. As they are, never in the trade's direction."""
    m = m or {}
    got = {k: _m2_at(m.get(k), ts) for k in ("us", "ea", "jp")}
    own = []
    for k in ("us", "ea", "jp"):
        g = got[k]
        base = g[0].get(g[1] - 12) if g else None
        change = (g[0][g[1]] / base - 1) * 100 if base else NAN
        own.append(change if math.isfinite(change) else NAN)
    glob = NAN
    if all(got.values()):
        month = min(g[1] for g in got.values())
        now, then = _m2_usd(m.get("fx") or {}, got, month, ts), _m2_usd(m.get("fx") or {}, got, month - 12, ts)
        glob = (now / then - 1) * 100 if now == now and then == then and then else NAN
    return own[0], own[1], own[2], glob


def coinalyze(data: Path, symbol: str) -> Tuple[List[int], List[List[float]]]:
    """(day starts ms, [oi_usd, funding_pct, liq_long_usd, liq_short_usd]) of tools/coinalyze.py's daily file."""
    try:
        rows = [line.split(",") for line in (Path(data) / "coinalyze" / f"{symbol}_daily.csv").read_text(
            encoding="utf-8").splitlines()[1:] if line]
    except OSError:
        return [], []
    return [int(r[0]) for r in rows], [[_num(v) for v in r[1:5]] for r in rows]


def coinalyze_values(cz: Tuple[List[int], List[List[float]]], ts: int) -> Tuple[float, float, float]:
    """(open interest over 1 day in percent, funding in bps, long minus short liquidations in percent of the open
    interest) from the newest day row out by decision ts (CZ_AFTER after its day), unsigned; NaN when none is fresh."""
    days, vals = cz
    i = bisect.bisect_right(days, ts - DAY - CZ_AFTER) - 1
    if i < 0 or ts - days[i] - DAY > DAY_FRESH or not vals[i][0] > 0:
        return NAN, NAN, NAN
    oi, funding, longs, shorts = vals[i]
    before = vals[i - 1][0] if i > 0 and days[i] - days[i - 1] == DAY else NAN
    return ((oi / before - 1) * 100 if before == before and before > 0 else NAN, funding * 100,
            (longs - shorts) / oi * 100)


def day_row(days: List[int], ts: int) -> int:
    """The index of the last day row stamped before decision ts's UTC day began, so a day's value counts from the
    next UTC day on (as the US day series in lookup); -1 when there is none or it is older than DAY_FRESH. The bot
    reads the same (live_inputs.day_row; a test holds the two equal)."""
    today = ts // DAY * DAY
    i = bisect.bisect_left(days, today) - 1
    return i if i >= 0 and today - days[i] <= DAY_FRESH else -1


def daily_value(series: tuple, day: int, ts: int) -> Optional[float]:
    """Value on an exact date once the day is closed and the observation has been fetched."""
    if not series or ts // DAY <= day // DAY:
        return None
    days, values, *fetched = series
    i = bisect.bisect_left(days, day)
    if i < len(days) and days[i] == day and (not fetched or fetched[0][i] <= ts):
        return values[i]
    return None


def _fresh_daily(series: tuple, ts: int) -> Tuple[int, Optional[float]]:
    if not series:
        return 0, None
    days = series[0]
    oldest = ts // DAY * DAY - DAY_FRESH
    i = day_row(days, ts)
    while i >= 0 and days[i] >= oldest:
        day = days[i]
        value = daily_value(series, day, ts)
        if value is not None:
            return day, value
        i -= 1
    return 0, None


def crowd_values(cand: Dict[str, Any], ts: int) -> Tuple[float, float]:
    """(stable_7d_pct, by_long) at decision moment ts, unsigned. stable_7d_pct: USDT and USDC in circulation, the
    previous day's row against the row 7 days before it, in percent. by_long: the previous day's share of Bybit's
    accounts long minus a half. Both ends of the supply comparison must already be known."""
    stable = cand.get("stable") or ()
    day, supply = _fresh_daily(stable, ts)
    back = daily_value(stable, day - 7 * DAY, ts) if supply is not None else None
    _, long_share = _fresh_daily(cand.get("bybit") or (), ts)
    return (supply / back - 1) * 100 if supply is not None and back else NAN, long_share - 0.5 if long_share is not None else NAN


def candidate_values(cand: Dict[str, Any], btc: Tuple[int, Any], ts: int) -> Tuple[float, float, float]:
    """(premium bps, Coinbase premium bps, DVOL) at decision moment ts, unsigned, from closed candles only: the 1m
    premium candle that closed at ts, and the last whole hour before ts (older than two hours: unknown)."""
    t0, p = cand["premium"]
    k = (ts - t0) // M1 - 1
    prem = p[k] * 1e4 if 0 <= k < len(p) and p[k] == p[k] else NAN
    out = [prem]
    for key in ("coinbase", "dvol"):
        times, vals = cand[key]
        i = bisect.bisect_right(times, ts - HOUR) - 1   # the hour that ended at or before ts
        v = vals[i] if i >= 0 and ts - times[i] <= 3 * HOUR else NAN
        if key == "coinbase" and v == v:   # against Binance's BTC at the end of that same hour
            b0, c = btc or (0, ())
            j = (times[i] + HOUR - b0) // M1 - 1
            v = (v / c[j] - 1) * 1e4 if 0 <= j < len(c) and c[j] > 0 else NAN
        out.append(v)
    return tuple(out)


def _last(times: List[int], ts: int, fresh: int) -> int:
    """Index of the last row at or before ts, or -1 when there is none or it is older than `fresh`."""
    i = bisect.bisect_right(times, ts) - 1
    return i if i >= 0 and ts - times[i] <= fresh else -1


def _pct(a: float, b: float) -> float:
    return (a / b - 1) * 100 if b and b > 0 and not math.isnan(a) else NAN


def lookup(src: Dict[str, Any], ts: int) -> Dict[str, float]:
    """The assist.EXTRA values at decision moment ts (ms), unsigned: assist.features turns the directional ones
    towards the trade. src: {"btc": minute_closes, "funding": funding, "metrics": metrics, "macro": macro}; any may miss."""
    out: Dict[str, float] = {}
    t0, c = src.get("btc") or (0, ())
    k = (ts - t0) // M1 - 1   # the candle that closed at the decision moment
    for name, back in (("btc_15_bps", 15), ("btc_60_bps", 60)):
        if 0 <= k - back and k < len(c) and c[k - back] > 0:   # NaN fails the comparison and stays unknown
            out[name] = (c[k] / c[k - back] - 1) * 1e4
    times, rates = (src.get("funding") or ((), ()))[:2]
    i = _last(times, ts, FRESH["funding"])
    if i >= 0:
        out["funding_bps"] = rates[i]
    times, oi, ls = src.get("metrics") or ((), (), ())
    i = bisect.bisect_right(times, ts - PUBLISHED_AFTER) - 1   # eligible at publication, fresh from the feed label
    if i >= 0 and ts - (times[i] + METRIC_MS) <= FRESH["metrics"]:
        for name, back in (("oi_1h_pct", 60 * M1), ("oi_24h_pct", DAY)):
            j = _last(times, times[i] - back, FRESH["metrics"])   # back from the figure's own time, as the bot does
            if j >= 0:
                out[name] = _pct(oi[i], oi[j])
        if ls[i] > 0:
            out["long_short"] = math.log(ls[i])   # above 0: more accounts long than short
    out.update(macro_values(src.get("macro") or {}, ts))   # each row from when it was published
    return out
