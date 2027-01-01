"""Read-only gold history and an atomic overlay from the Dukascopy minute chart."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile
import zlib

from engine.core.state import atomic_output, atomic_write

M1, DAY = 60_000, 86_400_000
GOLD_ARCHIVE = "dashboard_feeds/dukascopy.zip"
GOLD_OVERLAY = "dashboard_feeds/dukascopy-bid-extension.zip"
RETRY_DEADLINE = "dashboard_feeds/dukascopy-retry-after.txt"
GOLD_BID_PREFIX = "Market-Data-Lab-main/xauusd/bid/m1/xauusd_bid_m1_"
BID_MONTH = re.compile(re.escape(GOLD_BID_PREFIX) + r"([0-9]{4})_(0[1-9]|1[0-2])\.csv")
COLUMNS = ("timestamp", "open", "high", "low", "close")
CSV = "xauusd_bid_m1_extension.csv"
ENDPOINT = "https://jetta.dukascopy.com/v1/candles/minute/XAU-USD/BID"
STAGE_HASHES = {
    "validation.json": "06ca9100104cccfb5ad17edcd3d0d8d38d71677158be003b803503fe1d47e545",
    "gaps.csv": "52b971044140f308234f781832e0fb48a4de7dfc95caadf2b223b97269454048",
    "source-responses.json": "ba97782c1a3350802c5f5810141c9810c40aa2591778f725bff1b08228ccd5eb",
}
READ_ERRORS = (OSError, ValueError, EOFError, BadZipFile, ArithmeticError, KeyError, TypeError, RuntimeError, zlib.error)
ONE_DAY = timedelta(days=1)
OVERLAY_LIMIT = 256_000_000


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _utc_ms(day):
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp()) * 1000


def _day(stamp):
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).date()


def utc(stamp):
    return datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _url(day):
    return f"{ENDPOINT}/{day.year}/{day.month}/{day.day}"


def _prices(row):
    op, hi, lo, cl = row
    if not 0 < lo <= min(op, cl) <= max(op, cl) <= hi:
        raise ValueError("invalid gold OHLC")
    return row


def _rows(raw):
    lines = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
    if tuple(next(lines, ())) != COLUMNS:
        raise ValueError("unexpected gold CSV columns")
    rows = {}
    last = -1
    for stamp, *values in lines:
        stamp = int(stamp)
        if stamp % M1 or stamp <= last:
            raise ValueError("unsorted, duplicate or unaligned gold timestamp")
        ticks = [Decimal(value) * 1000 for value in values]
        if len(ticks) != 4 or any(not v.is_finite() or v != int(v) for v in ticks):
            raise ValueError("invalid gold price scale")
        rows[stamp] = _prices(tuple(map(int, ticks)))
        last = stamp
    return rows


def _csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for stamp, prices in rows.items():
        writer.writerow((stamp, *(f"{p // 1000}.{p % 1000:03d}" for p in prices)))
    return stream.getvalue().encode("ascii")


def _decode(raw, day):
    payload = json.loads(raw)
    start = _utc_ms(day)
    arrays = [payload[key] for key in ("times", "opens", "highs", "lows", "closes", "volumes")]
    if (payload["timestamp"] != start or payload["shift"] != M1 or payload["multiplier"] != 0.001
            or any(not isinstance(seq, list) or len(seq) > 1440 for seq in arrays)
            or len({len(seq) for seq in arrays}) != 1):
        raise ValueError("invalid Dukascopy minute envelope")
    initial = [payload[key] for key in COLUMNS[1:]]
    if not arrays[0]:
        if any(value is not None for value in initial):
            raise ValueError("invalid empty Dukascopy day")
        return {}, 0
    if any(type(v) not in (int, float) or not math.isfinite(v) or
           not math.isclose(v * 1000, round(v * 1000), abs_tol=1e-6, rel_tol=0) for v in initial):
        raise ValueError("invalid Dukascopy initial price")
    prices = list(_prices(tuple(round(v * 1000) for v in initial)))
    stamp, rows = start, {}
    for i, (delta, *values, volume) in enumerate(zip(*arrays, strict=True)):
        if (type(delta) is not int or delta < 0 or (i and delta == 0)
                or any(type(v) is not int for v in values) or (not i and any(values))
                or type(volume) not in (int, float) or not math.isfinite(volume) or volume < 0):
            raise ValueError("invalid Dukascopy minute delta or volume")
        stamp += delta * M1
        if stamp >= start + DAY:
            raise ValueError("Dukascopy candle outside requested UTC date")
        prices = [price + change for price, change in zip(prices, values)]
        valid = _prices(tuple(prices))
        if volume > 0:
            rows[stamp] = valid
    return rows, len(arrays[0])


@lru_cache(maxsize=1)
def _file_basic_info():
    import ctypes
    from ctypes import wintypes

    get_info = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    get_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    return get_info


def archive_stamp(file):
    stat = os.fstat(file.fileno())
    changed = stat.st_ctime_ns
    if os.name == "nt":
        # Windows stat reports creation time as ctime. FileBasicInfo includes the NTFS change time.
        import ctypes
        import msvcrt

        info = (ctypes.c_longlong * 5)()
        if not _file_basic_info()(msvcrt.get_osfhandle(file.fileno()), 0, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        changed = info[3]
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, changed


def same_archive(path, stamp):
    try:
        with path.open("rb") as file:
            return archive_stamp(file) == stamp
    except OSError:
        return False


@lru_cache(maxsize=4)
def _archive(path, stamp):
    with path.open("rb") as file, ZipFile(file) as archive:
        if archive_stamp(file) != stamp:
            raise OSError("gold archive replaced")
        counts = Counter(name for name in archive.namelist() if BID_MONTH.fullmatch(name))
        member = max(counts, default="")
        if not member or counts[member] != 1 or archive.getinfo(member).file_size > 4_000_000:
            raise ValueError("invalid gold archive boundary member")
        raw = archive.read(member)
        rows = _rows(raw)
        month = member.removeprefix(GOLD_BID_PREFIX)[:7].replace("_", "-")
        if not rows or any(not _day(t).isoformat().startswith(month) for t in (min(rows), max(rows))):
            raise ValueError("invalid gold archive boundary month")
        file.seek(0)
        anchor = {"archive_sha256": hashlib.file_digest(file, "sha256").hexdigest(), "member": member,
                  "member_sha256": _sha(raw), "last_open_ms": max(rows)}
        if archive_stamp(file) != stamp:
            raise OSError("gold archive changed during verification")
    return anchor, rows


def _base(data):
    path = data.resolve() / GOLD_ARCHIVE
    with path.open("rb") as file:
        stamp = archive_stamp(file)
    return _archive(path, stamp)


@lru_cache(maxsize=4)
def _read(path, stamp):
    with path.open("rb") as file, ZipFile(file) as archive:
        if (archive_stamp(file) != stamp or sorted(archive.namelist()) != ["receipt.json", CSV]
                or sum(item.file_size for item in archive.infolist()) > OVERLAY_LIMIT):
            raise ValueError("invalid gold overlay")
        receipt = json.loads(archive.read("receipt.json"))
        raw = archive.read(CSV)
        if archive_stamp(file) != stamp:
            raise OSError("gold overlay changed during read")
    if receipt["schema"] != 1 or receipt["source"] != ENDPOINT or receipt["csv_sha256"] != _sha(raw):
        raise ValueError("invalid gold overlay provenance")
    rows = _rows(raw)
    checked = date.fromisoformat(receipt["checked_through_utc"])
    if not isinstance(receipt["days"], dict) or max(receipt["days"], default=None) != checked.isoformat():
        raise ValueError("invalid gold overlay date cursor")
    if rows and (next(iter(rows)) <= receipt["base"]["last_open_ms"] or next(reversed(rows)) >= _utc_ms(checked + ONE_DAY)):
        raise ValueError("gold overlay overlaps archive or exceeds verified dates")
    return receipt, rows


def load(data, base_source=None, *, now=None):
    """Load one validated generation. A missing overlay leaves the archive usable."""
    path = Path(data).resolve() / GOLD_OVERLAY
    try:
        with path.open("rb") as file:
            stamp = archive_stamp(file)
    except FileNotFoundError:
        return None
    receipt, rows = _read(path, stamp)
    anchor = _archive(*base_source)[0] if base_source else _base(Path(data))[0]
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    if receipt["base"] != anchor or date.fromisoformat(receipt["checked_through_utc"]) >= now.date():
        raise ValueError("gold overlay archive mismatch or future UTC date")
    return receipt, rows


def _publish(data, receipt, rows):
    path = data / GOLD_OVERLAY
    raw = _csv(dict(sorted(rows.items())))
    receipt = {**receipt, "schema": 1, "source": ENDPOINT, "csv_sha256": _sha(raw)}
    metadata = json.dumps(receipt, sort_keys=True, allow_nan=False).encode("ascii")
    if len(raw) + len(metadata) > OVERLAY_LIMIT:
        raise ValueError("gold overlay exceeds size limit")
    with atomic_output(path) as draft:
        with ZipFile(draft, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr(CSV, raw)
            archive.writestr("receipt.json", metadata)
        if _base(data)[0] != receipt["base"]:
            raise OSError("gold archive replaced during publication")


def _verified(path, digest):
    raw = path.read_bytes()
    if _sha(raw) != digest:
        raise ValueError(f"gold staging checksum mismatch for {path.name}")
    return raw


def import_stage(data, stage):
    """Verify the pinned QA bundle offline and initialize one overlay."""
    data, stage = Path(data).resolve(), Path(stage)
    from engine.core import runlock

    fd = runlock.acquire((data / GOLD_OVERLAY).with_suffix(".lock"))
    if fd is None:
        raise OSError("gold update already running")
    try:
        anchor, base = _base(data)
        manifest = json.loads(_verified(stage / "validation.json", STAGE_HASHES["validation.json"]))
        overlap = manifest["historical_overlap"]
        ext = manifest["extension"]
        if (anchor["archive_sha256"] != overlap["archive_sha256_before_and_after"]
                or anchor["member_sha256"] != overlap["member_sha256"] or anchor["member"] != overlap["zip_member"]):
            raise ValueError("gold stage requires the verified base archive")
        staged = _rows(_verified(stage / CSV, ext["sha256"]))
        responses = json.loads(_verified(stage / "source-responses.json", STAGE_HASHES["source-responses.json"]))
        gaps = _verified(stage / "gaps.csv", STAGE_HASHES["gaps.csv"]).decode("ascii")
        recorded_gaps = list(csv.DictReader(io.StringIO(gaps)))
        days, verified = {}, {}
        cutoff = _utc_ms(datetime.now(timezone.utc).date())
        for record in responses:
            day = date.fromisoformat(record["date_utc"])
            raw = _verified(stage / "dukascopy-raw" / f"{day}.json", record["sha256"])
            candles, count = _decode(raw, day)
            if (record["url"] != _url(day) or count != record["source_records"]
                    or not any(a["status"] == 200 and a["body_bytes"] == len(raw) for a in record["attempts"])
                    or _utc_ms(day) >= cutoff):
                raise ValueError("invalid gold stage response provenance")
            verified.update(candles)
            days[day.isoformat()] = {"url": _url(day), "sha256": record["sha256"], "source_records": count,
                                     "rows": len(candles), "attempts": record["attempts"]}
        tail = anchor["last_open_ms"]
        if ({t: v for t, v in verified.items() if t <= tail} != base
                or len(base) != overlap["matching_timestamps_and_ohlc"]
                or {t: v for t, v in verified.items() if t > tail} != staged
                or len(staged) != ext["rows"] or min(staged) != tail + M1
                or utc(min(staged)) != ext["first_utc"] or utc(max(staged)) != ext["last_utc"]):
            raise ValueError("gold stage fails archive overlap or extension bounds")
        existing = load(data)
        if existing:
            if all(existing[1].get(t) == v for t, v in staged.items()):
                return
            raise ValueError("gold stage conflicts with a published overlay")
        _publish(data, {"base": anchor, "checked_through_utc": max(days), "days": days,
                        "stage": {"checksums": {**STAGE_HASHES, CSV: ext["sha256"]}, "gaps": recorded_gaps,
                                  "overlap_rows": len(base)}}, staged)
    finally:
        runlock.release(fd)


class _RetryAfter(ValueError):
    def __init__(self, status, until):
        super().__init__(f"Dukascopy returned HTTP {status}")
        self.until = until


_HTTP_CLOCK = r"[0-9]{2}:[0-9]{2}:[0-9]{2}"
_HTTP_WDAY = r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)"
_HTTP_DATE = re.compile(
    rf"(?:{_HTTP_WDAY}, [0-9]{{2}} [A-Za-z]{{3}} [0-9]{{4}} {_HTTP_CLOCK} GMT|"
    r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    rf"[0-9]{{2}}-[A-Za-z]{{3}}-(?P<short_year>[0-9]{{2}}) {_HTTP_CLOCK} GMT|"
    rf"{_HTTP_WDAY} [A-Za-z]{{3}} (?: [0-9]|[0-9]{{2}}) {_HTTP_CLOCK} [0-9]{{4}})"
)


def _retry_after(header, now):
    value = (header or "").strip(" \t")
    if value.isascii() and value.isdecimal():
        try:
            return now + timedelta(seconds=int(value.lstrip("0") or "0"))
        except (OverflowError, ValueError):
            return datetime.max.replace(tzinfo=timezone.utc)
    match = _HTTP_DATE.fullmatch(value)
    if match:
        try:
            if match["short_year"]:
                # HTTP interprets a two-digit year as at most 50 years in the future.
                limit = now.year + 50
                year = limit - (limit - int(match["short_year"])) % 100
                start, end = match.span("short_year")
                value = f"{value[:start]}{year:04d}{value[end:]}"
            until = parsedate_to_datetime(value).replace(tzinfo=timezone.utc)
            if match["short_year"] and until.year == limit and (
                    until.month, until.day, until.time()) > (now.month, now.day, now.time()):
                until = until.replace(year=until.year - 100)
            return until
        except ValueError:
            pass
    return None


def next_attempt(data, *, now=None):
    """Return the active server deadline from disk, including after a restart."""
    try:
        until = datetime.fromisoformat((Path(data) / RETRY_DEADLINE).read_text(encoding="ascii"))
    except FileNotFoundError:
        return None
    now = datetime.now(timezone.utc) if now is None else now
    return until if until > now else None


def _download(day):
    import requests

    chart = "https://chart.dukascopy.com"
    with requests.get(_url(day), headers={"Accept": "application/json", "Origin": chart, "Referer": chart + "/"},
                      allow_redirects=False, stream=True, timeout=(10, 30)) as response:
        if response.status_code != 200:
            now = datetime.now(timezone.utc)
            until = _retry_after(response.headers.get("Retry-After"), now)
            if until is not None and until > now:
                raise _RetryAfter(response.status_code, until)
            raise ValueError(f"Dukascopy returned HTTP {response.status_code}")
        raw = response.raw.read(1_000_001, decode_content=True)
        if len(raw) > 1_000_000:
            raise ValueError("oversized Dukascopy day")
        return raw


def refresh(data, *, now=None, fetch=None):
    """Append completed UTC days, or return the active deadline when deferred.

    A failed or deferred batch leaves the previous generation intact.
    """
    from engine.core import runlock

    data = Path(data).resolve()
    now = datetime.now(timezone.utc) if now is None else now.astimezone(timezone.utc)
    last_day = now.date() - ONE_DAY
    fd = runlock.acquire((data / GOLD_OVERLAY).with_suffix(".lock"))
    if fd is None:
        raise OSError("gold update already running")
    try:
        retry_at = next_attempt(data, now=now)
        if retry_at is not None:
            return retry_at
        anchor, base = _base(data)
        tail = anchor["last_open_ms"]
        boundary = _day(tail)
        if boundary > last_day:
            raise ValueError("gold archive boundary UTC date has not closed")
        existing = load(data, now=now)
        receipt, published = existing or ({"base": anchor, "days": {}}, {})
        rows, days = dict(published), dict(receipt["days"])
        # Recheck the latest processed day when advancing. A successful empty day can advance the
        # download cursor, but coverage ends at the last actual candle.
        first_day = date.fromisoformat(receipt.get("checked_through_utc", boundary.isoformat()))
        if existing and first_day == last_day:
            return
        end = min(first_day + timedelta(days=7), last_day)
        known = {}
        for stamp, price in rows.items():
            known.setdefault(_day(stamp), {})[stamp] = price
        for offset in range((end - first_day).days + 1):
            day = first_day + timedelta(days=offset)
            if fetch is None and offset:
                time.sleep(20)
            try:
                raw = (fetch or _download)(day)
                candles, count = _decode(raw, day)
            except READ_ERRORS as exc:
                if isinstance(exc, _RetryAfter):
                    atomic_write(data / RETRY_DEADLINE, exc.until.isoformat())
                raise ValueError(f"{day}: {exc}") from exc
            if day == boundary:
                start = _utc_ms(day)
                if ({t: v for t, v in candles.items() if t <= tail}
                        != {t: v for t, v in base.items() if t >= start}):
                    raise ValueError("Dukascopy archive boundary overlap differs")
            if any(candles.get(t) != v for t, v in known.get(day, {}).items()):
                raise ValueError("Dukascopy previously published minute differs")
            rows.update((t, v) for t, v in candles.items() if t > tail)
            key = day.isoformat()
            # Preserve the staged response record when a later download confirms its bytes.
            record = {"url": _url(day), "sha256": _sha(raw), "source_records": count, "rows": len(candles),
                      "retrieved_utc": datetime.now(timezone.utc).isoformat()}
            if key not in days or days[key]["sha256"] != record["sha256"]:
                days[key] = record
        _publish(data, {**receipt, "days": days, "checked_through_utc": end.isoformat()}, rows)
    finally:
        runlock.release(fd)


def coverage(snapshot):
    receipt, rows = snapshot
    first = next(iter(rows), None)
    last = next(reversed(rows), None)
    tail = receipt["base"]["last_open_ms"]
    staged = receipt.get("stage", {}).get("gaps", ())
    classified = {(gap["first_missing_utc"], gap["last_missing_utc"]): gap["classification"] for gap in staged}
    gaps = []
    previous = tail
    for stamp in rows:
        if stamp - previous > M1:
            start, end = utc(previous + M1), utc(stamp - M1)
            gaps.append({"first_missing_utc": start, "last_missing_utc": end,
                         "minutes": (stamp - previous) // M1 - 1,
                         "classification": classified.get((start, end), "unknown")})
        previous = stamp
    return {"start": utc(first) if first is not None else None, "end": utc(last) if last is not None else None,
            "rows": len(rows), "base_bid_end_utc": utc(tail), "effective_bid_end_utc": utc(last if last is not None else tail),
            "checked_through_utc": receipt["checked_through_utc"], "gaps": gaps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import the verified QA gold overlay offline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    import_stage(args.data, args.stage)
