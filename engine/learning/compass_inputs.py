"""Prepare official Binance month archives before a new Compass round has a data cutoff."""
from __future__ import annotations

import csv
import hashlib
from itertools import chain
import io
import json
import math
import os
import re
import time
import zipfile
import zlib
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

from engine.core.state import durable_replace
from engine.market import binance_candles as bc, download_binance as binance, extra_inputs as xi
from tools.paths import BOT


UTC = timezone.utc
BAR_MS = {"1m": binance.M1, "4h": 240 * binance.M1, "1d": binance.DAY}
METRIC_MS = xi.METRIC_MS
HOUR_MS = 60 * binance.M1
SYMBOL = re.compile(r"[A-Z0-9]+USDT")
PENDING = "compass-pending.json"


def _month(now):
    if now is None:
        now = time.time()
    if isinstance(now, datetime):
        if now.utcoffset() is None:
            raise ValueError("Compass requires a timezone-aware clock")
        now = now.astimezone(UTC)
    else:
        now = datetime.fromtimestamp(now, UTC)
    close = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # Binance's monthly archive schedule starts on the first Monday of the following month.
    # Individual files can arrive later. Their coverage must still be verified.
    publication = close + timedelta(days=(-close.weekday()) % 7)
    deferred = None
    if now < publication:
        last_day = close - timedelta(days=1)
        deferred = last_day.strftime("%Y-%m")
        close = last_day.replace(day=1)
    return (close - timedelta(days=1)).strftime("%Y-%m"), close, deferred, publication


def _windows(klines, symbols, month, lo, hi):
    listing_state = "missing_listing"
    try:
        dates = json.loads((klines / bc.LISTINGS).read_text(encoding="utf-8"))
        if not isinstance(dates, dict):
            raise ValueError("Invalid Compass listings")
    except FileNotFoundError:
        dates = {}
    except (OSError, ValueError):
        dates, listing_state = {}, "invalid_listing"
    if symbols is None:
        symbols = set(binance.SYMBOLS)
        # A missing target-month file is exactly what we need to repair for a previously active coin.
        for path in klines.glob("*/1m/*-1m-????-??.zip"):
            if path.name[-11:-4] <= month and SYMBOL.fullmatch(path.parent.parent.name):
                symbols.add(path.parent.parent.name)
    elif isinstance(symbols, str):
        raise ValueError("Compass symbols must be an iterable of Binance USDT symbols")
    windows, inactive, excluded = {}, [], {}
    for symbol in sorted(set(symbols)):
        if not SYMBOL.fullmatch(symbol):
            raise ValueError(f"Invalid Compass symbol {symbol!r}")
        if symbol not in dates:
            excluded[symbol] = listing_state
            continue
        span = dates[symbol]
        if (not isinstance(span, list) or len(span) != 2 or any(type(ms) is not int for ms in span)
                or not 0 <= span[0] < span[1]):
            excluded[symbol] = "invalid_listing"
            continue
        on, off = span
        stop = min(hi, off)
        if max(lo, on) < stop:
            windows[symbol] = [on, stop]
        else:
            inactive.append(symbol)
    return windows, inactive, excluded


def _targets(data, symbol, month, start, stop):
    for kind in (*bc.DAY_BARS, binance.FUNDING):
        yield kind, month, archive_folder(data, symbol, kind)
    metrics = archive_folder(data, symbol, binance.METRICS)
    for day in binance.days(month, month):
        at = _day_ms(day)
        if at < stop and at + binance.DAY > start:
            yield binance.METRICS, day, metrics


def archive_folder(data, symbol, kind):
    return (data / "klines" / symbol / kind if kind in BAR_MS else xi._folder(data, kind) / symbol)


def _day_ms(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp() * 1000)


def _archive_args(symbol, kind, period, lo, hi, on, off):
    if kind == binance.METRICS:
        lo = _day_ms(period)
        hi = lo + binance.DAY
    return symbol, kind, lo, hi, max(lo, on), min(hi, off)


def _rows(reader, symbol, kind):
    """Yield timestamp, next settlement cadence (funding only), and required finite values."""
    metric_fields = xi.METRIC_FIELDS
    for row in reader:
        if kind == binance.METRICS:
            if "create_time" in row:
                metric_fields = tuple(row.index(key) for key in xi.METRIC_COLUMNS)
                continue
            t, sym, oi, ratio = (row[i] for i in metric_fields)
            if sym != symbol:
                raise ValueError("Metrics symbol does not match the archive")
            yield xi._when(t), 0, (float(oi), float(ratio))
        elif kind == binance.FUNDING:
            if row and row[0] == "calc_time":
                continue
            at, interval, rate = row
            yield int(at), float(interval) * HOUR_MS, (float(rate),)
        else:
            if row and row[0] == "open_time":
                continue
            at = int(row[0])
            prices = tuple(map(float, row[1:6]))
            if kind == "1d":
                quote_volume = float(row[7]) if len(row) > 7 else math.nan
                if not 0 <= quote_volume < math.inf:
                    prices = (*prices[:4], math.nan)
            activity = tuple(map(float, row[8:10])) if len(row) >= 10 else ()
            yield at // 1000 if at > 10**14 else at, 0, prices + activity


def _complete(reader, symbol, kind, lo, hi, start, stop):
    bar_ms = BAR_MS.get(kind)
    first_bar = -(-start // bar_ms) * bar_ms if bar_ms else None
    next_bar = first_bar
    first = previous = last_available = None
    cadence = 0
    rows = _rows(reader, symbol, kind)
    if kind == binance.METRICS:
        rows = sorted(rows, key=lambda row: row[0])
    for at, interval, values in rows:
        if not lo <= at < hi:
            return False
        if not start <= at < stop:
            continue  # Binance sometimes pads the archive outside the symbol's listing window.
        if not all(map(math.isfinite, values)) or (previous is not None and at <= previous):
            return False
        if bar_ms:
            if first is None and at > next_bar and start > lo and at % bar_ms == 0:
                next_bar = at   # its listing month: trade can start later than the announced time
            if at != next_bar or len(values) not in (5, 7):
                return False
            opened, high, low, closed, *activity = values
            if not 0 < low <= min(opened, closed) <= max(opened, closed) <= high or min(activity) < 0:
                return False
            next_bar += bar_ms
        elif kind == binance.FUNDING:
            # A hole or interval switch is no fault here: paid_funding refuses each trade that crosses a missing settlement.
            if not 0 < interval <= 8 * HOUR_MS:
                return False
            if previous is None and at - start > 8 * HOUR_MS + 1000:
                return False
        elif at % METRIC_MS or min(values) <= 0 or (previous is not None and at - previous > xi.FRESH["metrics"]):
            return False
        if first is None:
            first = at
        if kind != binance.METRICS or at + xi.PUBLISHED_AFTER < stop:
            last_available = at
        previous, cadence = at, interval

    if bar_ms:
        return next_bar >= stop and next_bar > first_bar
    if first is None:
        return False
    if kind == binance.FUNDING:
        return stop - previous <= 8 * HOUR_MS + 1000   # as at the start: a switch or hole can fall on the month end
    freshness = xi.FRESH["metrics"]
    return (first - start <= freshness and stop - previous <= freshness
            and last_available is not None and stop - last_available <= METRIC_MS + freshness)


def _archive(path, symbol, kind, lo, hi, start, stop):
    try:
        with path.open("rb") as raw:
            opened = os.fstat(raw.fileno())
            if kind == binance.METRICS and opened.st_size > 64 << 20:
                return "invalid", None
            content = raw.read()
            current = path.stat()
            if ((opened.st_ino, opened.st_size, opened.st_mtime_ns) !=
                    (current.st_ino, current.st_size, current.st_mtime_ns)
                    or opened.st_ctime_ns != os.fstat(raw.fileno()).st_ctime_ns):
                return "invalid", None
        # Validate and hash the same snapshot, even if the source is written in place.
        if kind == binance.METRICS and _daily_metrics(content, path, symbol, lo, hi, start, stop):
            return "available", hashlib.sha256(content).hexdigest()
        with zipfile.ZipFile(io.BytesIO(content)) as z, z.open(z.namelist()[0]) as member:
            reader = csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig"))
            if not _complete(reader, symbol, kind, lo, hi, start, stop):
                return "incomplete", None
        return "available", hashlib.sha256(content).hexdigest()
    except FileNotFoundError:
        return "missing", None
    except (OSError, ValueError, OverflowError, IndexError, RuntimeError, EOFError, csv.Error, zipfile.BadZipFile,
            zlib.error):
        return "invalid", None


def _daily_metrics(content, path, symbol, lo, hi, start, stop):
    # Sparse days with Binance's full schema need a sample inside the listing window.
    # Legacy files with a reduced schema still use the full-coverage validator.
    from dashboard.data_input import Bad, _check_rows

    spec = {"target": path, "symbol": symbol, "kind": binance.METRICS, "start": lo, "end": hi}
    try:
        return bool(_check_rows(io.BytesIO(content), spec, metric_window=(start, stop)))
    except Bad:
        return False


@contextmanager
def _checked_open(opener, check, url):
    check()
    with opener(url) as response:
        def read(*args):
            check()
            return response.read(*args)

        yield SimpleNamespace(headers=getattr(response, "headers", {}), read=read)


def _pending_contract(row, coin, span):
    return (row.get("symbol") == coin and row.get("status") == "PENDING_TRADING"
            and row.get("quoteAsset") == "USDT" and row.get("contractType") == "PERPETUAL"
            and [row.get("onboardDate"), row.get("deliveryDate")] == span and span[1] == binance.NO_DELIVERY)


def _traded_locally(klines, coin):
    return (any((klines / coin).glob(f"*/{coin}-*.zip"))
            or any((klines.parent / binance.FUNDING / coin).glob(f"{coin}-*.zip"))
            or any((klines.parent / "cmom_daily" / coin).glob("????-??.json")))


def _archive_prefixes(coin):
    return [f"data/futures/um/{cadence}/klines/{coin}/" for cadence in ("monthly", "daily")]


def pending_pins(klines, listing, through):
    """Read provider exclusions in the original or staged input tree."""
    pins = {}
    for path in klines.glob(f"*/{PENDING}"):
        coin = path.parent.name
        if coin not in listing or _traded_locally(klines, coin):
            continue
        try:
            raw = path.read_bytes()
            proof = json.loads(raw)
            stamp = proof["observed_ms"]
            row = proof["contract"]
            if (type(stamp) is int and stamp >= through and isinstance(row, dict)
                    and _pending_contract(row, coin, listing[coin]) and proof["empty_prefixes"] == _archive_prefixes(coin)):
                pins[coin] = (path, hashlib.sha256(raw).hexdigest())
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return pins


def pending_contracts(opener, check):
    """Use exchange status only to identify contracts that have never opened."""
    try:
        with _checked_open(opener, check, binance.FAPI_INFO) as response:
            rows = json.load(response)["symbols"]
        contracts = {row["symbol"]: row for row in rows}
        return contracts if len(contracts) == len(rows) else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def record_pending(klines, coin, span, row, through, opener, check):
    """Require both empty official candle indexes and the original pending listing span."""
    observed_ms = int(time.time() * 1000)
    if (observed_ms < through or not _pending_contract(row, coin, span) or _traded_locally(klines, coin)):
        return None
    prefixes = _archive_prefixes(coin)
    try:
        for prefix in prefixes:
            url = f"{binance.ARCHIVE}?list-type=2&max-keys=1&prefix={prefix}"
            with _checked_open(opener, check, url) as response:
                index = ElementTree.fromstring(response.read())
            if (index.findtext("{*}Name") != "data.binance.vision" or index.findtext("{*}Prefix") != prefix
                    or index.findtext("{*}KeyCount") != "0" or index.findtext("{*}IsTruncated") != "false"
                    or index.find("{*}Contents") is not None):
                return None
    except (OSError, ElementTree.ParseError):
        return None
    if _traded_locally(klines, coin):
        return None
    contract = {field: row[field] for field in ("symbol", "status", "quoteAsset", "contractType", "onboardDate",
                                                "deliveryDate")}
    raw = json.dumps({"contract": contract, "empty_prefixes": prefixes, "observed_ms": observed_ms},
                     sort_keys=True).encode("utf-8")
    path = klines / coin / PENDING
    path.parent.mkdir(parents=True, exist_ok=True)

    def authorized():
        check()
        return not _traded_locally(klines, coin)

    with TemporaryDirectory(dir=path.parent, prefix=".compass-") as temp:
        candidate = Path(temp) / path.name
        candidate.write_bytes(raw)
        if not durable_replace(candidate, path, in_time=authorized):
            return None
    return path, hashlib.sha256(raw).hexdigest()


def first_day(klines, coin, month, on):
    """The first daily candle of a coin's listing month, when it comes a day or more after the announced date."""
    path = klines / coin / "1d" / f"{coin}-1d-{month}.zip"
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as member:
        first = min(at for at, _, _ in _rows(csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig")), coin, "1d") if at >= on)
    return first if first - on >= binance.DAY else None


def source_answers(opener, check, month):
    """Does the archive give a file that is surely there? Then the line is not down."""
    try:
        with _checked_open(opener, check, binance.file_url("um", "BTCUSDT", "1d", month) + ".CHECKSUM") as response:
            return bool(re.match(rb"[a-f0-9]{64}\b", response.read()))
    except OSError:
        return False


def _last_volume(path, coin):
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as member:
        rows = _rows(csv.reader(io.TextIOWrapper(member, encoding="utf-8-sig")), coin, "1m")
        return max((at + binance.M1 for at, _, values in rows if values[4] > 0), default=None)


def last_trade(opener, check, klines, coin, month, on, off, states):
    """The end of the last traded minute of a coin that stopped inside this month, or before it, earlier than its listed end.
    After a delisting Binance writes flat candles without volume, or no more files. states: what the exchange says of each
    contract, None when nobody knows. The answer is None when it did not stop: it still trades or never began, or its days
    have a hole. OSError when the source does not answer."""
    if states is not None and states.get(coin) in ("TRADING", "PENDING_TRADING"):
        return None

    def day_file(day, folder):
        """That day's end of trade: None without volume or without a file."""
        path = Path(folder) / f"{coin}-{day}.zip"
        got = binance.download(lambda url: _checked_open(opener, check, url), binance.daily_url("um", coin, "1m", day), path)
        if got not in ("ok", "missing"):
            raise OSError(f"{got} day file of {coin} for {day}")
        try:
            return _last_volume(path, coin) if got == "ok" else None
        except (ValueError, IndexError, zipfile.BadZipFile, zlib.error) as error:
            raise OSError(f"unreadable day file of {coin} for {day}") from error

    lo = bc.month_ms(month)
    hi = bc.month_ms(datetime.fromtimestamp(lo / 1000 + 32 * 86400, UTC).strftime("%Y-%m"))
    path = klines / coin / "1m" / f"{coin}-1m-{month}.zip"
    if _archive(path, coin, "1m", lo, hi, max(lo, on), min(hi, off))[0] == "available":
        end = _last_volume(path, coin) or lo
        if end > hi - binance.DAY:   # traded on the month's last day: did it stop there, or later?
            following = datetime.fromtimestamp(hi / 1000, UTC).strftime("%Y-%m-%d")
            later = path.with_name(f"{coin}-1m-{following[:7]}.zip")
            try:
                traded_on = later.is_file() and _last_volume(later, coin) is not None
            except (ValueError, IndexError, zipfile.BadZipFile, zlib.error):
                traded_on = False   # a damaged file here says nothing: ask the source
            with TemporaryDirectory() as temp:
                if traded_on or day_file(following, temp) is not None:
                    return None
        return end if on < end < off else None
    prefix = f"data/futures/um/daily/klines/{coin}/1m/{coin}-1m-"
    try:
        with _checked_open(opener, check, f"{binance.ARCHIVE}?list-type=2&prefix={prefix}&start-after={prefix}{month}") as response:
            index = ElementTree.fromstring(response.read())
        if (index.findtext("{*}Name") != "data.binance.vision" or index.findtext("{*}Prefix") != prefix
                or index.findtext("{*}IsTruncated") not in ("true", "false")):
            raise OSError(f"another answer than the file list of {coin}")
        if index.findtext("{*}IsTruncated") == "true":
            return None   # hundreds of later days: it did not stop
        days = sorted(key[len(prefix):-4] for key in (e.text or "" for e in index.iterfind("{*}Contents/{*}Key")) if key.endswith(".zip"))
        if not days:
            return lo if on < lo < off else None
        first, last = max(lo, on) // binance.DAY * binance.DAY, _day_ms(days[-1])
        if days[-1][:7] > month or [_day_ms(day) for day in days] != list(range(first, last + 1, binance.DAY)):
            return None
        with TemporaryDirectory() as temp:
            end = next((at for day in reversed(days) if (at := day_file(day, temp)) is not None), lo)
    except (ValueError, IndexError, ElementTree.ParseError, zipfile.BadZipFile, zlib.error) as error:
        raise OSError(f"unreadable answer about {coin}: {error}") from error
    return end if on < end < off else None


def _from_daily(opener, candidate, args):
    """Assemble the same closed candles from individually checksummed Binance daily files."""
    symbol, kind, _, _, start, stop = args
    interval = BAR_MS[kind]
    first = -(-start // interval) * interval
    if first >= stop:
        return "incomplete"
    checksums = {}
    with zipfile.ZipFile(candidate, "w", zipfile.ZIP_DEFLATED) as merged:
        with merged.open(candidate.stem + ".csv", "w") as output:
            for lo in range(first // binance.DAY * binance.DAY, stop, binance.DAY):
                hi = lo + binance.DAY
                if -(-max(lo, start) // interval) * interval >= min(hi, stop):
                    continue
                day = datetime.fromtimestamp(lo / 1000, UTC).strftime("%Y-%m-%d")
                url = binance.daily_url("um", symbol, kind, day)
                daily = candidate.with_name(url.rsplit("/", 1)[1])
                result = binance.download(opener, url, daily)
                if result != "ok":
                    return result
                state, digest = _archive(daily, symbol, kind, lo, hi, max(lo, start), min(hi, stop))
                if digest is None:
                    return state
                checksums[daily.name] = digest
                with zipfile.ZipFile(daily) as archive, archive.open(archive.namelist()[0]) as member:
                    first_line = member.readline()
                    for line in chain(() if first_line.startswith((b"open_time,", b"\xef\xbb\xbfopen_time,"))
                                      else (first_line.removeprefix(b"\xef\xbb\xbf"),), member):
                        output.write(line.rstrip(b"\r\n") + b"\n")
                daily.unlink()
        merged.comment = json.dumps(checksums, sort_keys=True).encode("ascii")
    return "ok"


def _fetch(opener, check, url, path, archive_args):
    def checked_open(address):
        return _checked_open(opener, check, address)

    def authorized():
        check()
        return True

    # Validate in a sibling directory so an interrupted or incomplete provider file never replaces local data.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent, prefix=".compass-") as temp:
            candidate = Path(temp) / path.name
            result = binance.download(checked_open, url, candidate)
            state, digest = _archive(candidate, *archive_args) if result == "ok" else (result, None)
            if archive_args[1] in BAR_MS and state in ("missing", "incomplete", "wrong_checksum"):
                result = _from_daily(checked_open, candidate, archive_args)
                state, digest = _archive(candidate, *archive_args) if result == "ok" else (result, None)
            if digest:
                durable_replace(candidate, path, in_time=authorized)
                return "downloaded", digest
            return state, None
    except OSError:
        return "write_failed", None


def prepare_compass_inputs(*, symbols=None, now=None, allow_download=False, data_root=None, check=None, opener=None,
                           progress=None):
    """Return a JSON receipt for the latest eligible closed month. Call under the Training lock, before freezing."""
    data = Path(data_root) if data_root is not None else BOT / "data"
    check = check or (lambda: None)
    opener = opener or binance.http_open
    month, close, deferred, publication = _month(now)
    lo, hi = bc.month_ms(month), int(close.timestamp() * 1000)
    windows, inactive, excluded = _windows(data / "klines", symbols, month, lo, hi)
    targets = {symbol: list(_targets(data, symbol, month, max(lo, on), stop))
               for symbol, (on, stop) in windows.items()}
    total, done = sum(map(len, targets.values())), 0
    if progress is not None:
        progress(done, total)
    archives, details, eligible = {}, {}, {}
    disk_full = False
    for symbol, (on, stop) in windows.items():
        details[symbol] = statuses = {}
        pins = {}
        required_complete = True
        for kind, period, folder in targets[symbol]:
            check()
            url = binance.file_url("um", symbol, kind, period)
            path = folder / url.rsplit("/", 1)[1]
            args = _archive_args(symbol, kind, period, lo, hi, on, stop)
            state, digest = _archive(path, *args)
            local = state
            # Optional observations must never delay readiness on provider requests.
            required = kind != binance.METRICS
            if required and digest is None and allow_download:
                if disk_full:
                    state = "deferred_disk_full"
                else:
                    state, digest = _fetch(opener, check, url, path, args)
                    disk_full = state == "full"
            name = path.relative_to(data).as_posix()
            statuses[name] = {"local": local, "status": state}
            if digest:
                pins[name] = digest
            elif required:
                required_complete = False
            done += 1
            if progress is not None:
                progress(done, total)
        if required_complete:
            eligible[symbol] = windows[symbol]
            archives.update(pins)
        else:
            excluded[symbol] = "required_archives"

    check()
    ready = bool(eligible)
    return {"status": "ready" if ready else "retry" if allow_download and windows else "missing",
            "target_month": month, "data_cutoff": close.isoformat() if ready else None,
            "data_cutoff_ms": hi if ready else None, "deferred_month": deferred,
            "deferred_until": publication.isoformat() if deferred else None,
            "symbols": list(eligible), "inactive_symbols": inactive, "listing_windows": eligible,
            "excluded_symbols": excluded,
            "per_symbol": details, "archives": archives}


def verify_compass_inputs(receipt, *, data_root=None):
    """Check the frozen target-month files with no downloads or month/universe re-selection."""
    current = revalidate_compass_inputs(receipt, data_root=data_root)
    return current is not None and current == receipt["archives"]


def revalidate_compass_inputs(receipt, *, data_root=None):
    """Read complete archives from exactly the intake receipt's scope."""
    data = (Path(data_root) if data_root is not None else BOT / "data").resolve()
    archives = receipt.get("archives")
    if receipt.get("status") != "ready" or not isinstance(archives, dict) or not archives:
        return None
    try:
        month = receipt["target_month"]
        opened = datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
        closed = (opened + timedelta(days=32)).replace(day=1)
        lo, hi = int(opened.timestamp() * 1000), int(closed.timestamp() * 1000)
        if (type(receipt["data_cutoff_ms"]) is not int or receipt["data_cutoff_ms"] != hi
                or receipt["data_cutoff"] != closed.isoformat()):
            return None
        windows, _, _ = _windows(data / "klines", receipt["symbols"], month, lo, hi)
        if not windows or list(windows) != receipt["symbols"] or windows != receipt["listing_windows"]:
            return None
        verified = {}
        for symbol, (on, stop) in windows.items():
            for kind, period, folder in _targets(data, symbol, month, max(lo, on), stop):
                name = binance.file_url("um", symbol, kind, period).rsplit("/", 1)[1]
                path = folder / name
                name = path.relative_to(data).as_posix()
                if kind == binance.METRICS and name not in archives:
                    continue
                if not archives.get(name) or not path.resolve().is_relative_to(data):
                    return None
                args = _archive_args(symbol, kind, period, lo, hi, on, stop)
                _, digest = _archive(path, *args)
                if digest is None:
                    return None
                verified[name] = digest
        return verified if verified.keys() == archives.keys() else None
    except (KeyError, OSError, OverflowError, TypeError, ValueError):
        return None
