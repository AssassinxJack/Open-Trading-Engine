"""The Market Data Engine's inbox and its list of missing historical files. Nothing here asks the internet anything.

the operator puts files in data/incoming/files and presses Load new files. Each file is copied to a draft, checked there (name, coin,
columns, dates, order, repeated times, checksum) and only then given its name in the folder its own reader looks in. An
existing file is never overwritten: Windows itself refuses the rename. A loaded file leaves the inbox; a refused or known one
stays there with the reason.
A loaded file counts from the next round only. While a round is open (running, paused, stopped or waiting to try again) it
waits in data/incoming/waiting, which no training code reads. The last look at the round and the rename happen while this
process holds Training's own lock, so no round can begin between them.
The inbox is one folder deeper than data/incoming on purpose: extra_inputs._folder takes data/*/fundingRate when
data/fundingRate is empty, so a folder dropped straight into data/incoming could hide the real history. Then nothing loads.
"""
from __future__ import annotations

import calendar
import hashlib
import io
import math
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
import zlib
from itertools import islice
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import auto_train
import runlock
from dashboard import gear_store
from engine.learning import compass_inputs, training_store
from engine.market import binance_candles as bc
from engine.market import download_binance as db
from engine.market import extra_inputs as xi

INCOMING = Path("data") / "incoming"
INBOX, WAITING, PREMIUM = INCOMING / "files", INCOMING / "waiting", "premium-index"
SCAN_S = 300              # the month lists are read again after this long
MOST_ROWS = 300           # missing-file lines sent to the page
BIG, MOST_LINES, MOST_FILES = 64 << 20, 500_000, 2000   # per file: bytes (also unpacked) and lines; files per press
CANDLE = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"
METRIC = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
          "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio")
HEADS = {"fundingRate": "calc_time,funding_interval_hours,last_funding_rate", "metrics": METRIC,
         "bookDepth": "timestamp,percentage,depth,notional"}
NAME = re.compile(r"([A-Z0-9]{1,30}USDT)-(" + "|".join((*db.INTERVALS, *HEADS)) + r")-(\d{4}-(?:0[1-9]|1[0-2]))(-\d{2})?\.zip")
# files the operator supplies himself: name -> (folder in data, first columns in the order the reader takes them, or names it looks up;
# the columns that name one row; the time column)
OWNER = {"whale_hourly_flows.csv": ("Whale_alert", ("hour_utc", "coin", "to_exchange_usd", "to_exchange_posts", "from_exchange_usd",
                                                    "from_exchange_posts", "net_to_exchange_usd"), ("hour_utc", "coin")),
         "coinmetrics_btc_eth_daily.csv": ("onchain", ("asset", "time", "AdrActCnt", "FlowInExNtv", "FlowOutExNtv"), ("time", "asset")),
         "gdelt_hourly_crypto_econ.csv": ("news", ("hour_utc", "files_present", "crypto_articles", "crypto_tone_avg",
                                                   "econ_articles", "econ_tone_avg"), ("hour_utc",))}
SIZE_MS = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
# what the card shows per source; a link in training code is shown, never edited here
SOURCES = (
    ("OKX Demo and Live", "see the links and keys below", "settings.json", True),
    ("Binance archive: candles, funding, open interest, premium, order book", db.BASE, "engine/market/download_binance.py · BASE", False),
    ("Coinbase BTC-USD, hourly", "https://api.exchange.coinbase.com", "engine/market/download_binance.py · CB_URL", False),
    ("DefiLlama stablecoins, daily", "https://stablecoins.llama.fi", "engine/market/download_binance.py · LLAMA_URL", False),
    ("Bybit account ratio, daily", "https://api.bybit.com", "engine/market/download_binance.py · BYBIT_URL", False),
    ("Deribit DVOL, hourly", "https://www.deribit.com", "engine/market/download_binance.py · DVOL_URL", False),
    ("Fear & Greed, daily", db.FNG_URL, "engine/market/download_binance.py · FNG_URL", False),
    ("Liquidations, OKX and Binance", "Start and stop: Liquidations on Home", "engine/market/collect_liquidations.py", False),
    ("Coinalyze, daily", "https://api.coinalyze.net/v1", "engine/market/coinalyze.py · URL (link and key: Details, Data sources)", False),
    ("Deribit options, hourly", "https://www.deribit.com", "engine/market/collect_options.py · URL", False),
    ("ETF flows, Coin Metrics, CoinPaprika, ECB and BOJ M2", "one link each", "engine/market/refresh_daily.py", False),
    ("Gold and US M2", "Update now and the daily switch: Training page, Market downloads", "engine/market/dashboard_feeds.py", False),
    ("Whale Alert, on-chain and news", "your own files, through the inbox", ", ".join(OWNER), False),
)


class Bad(ValueError):
    """Why a file is not loaded, in plain words."""


def round_state(root: Path) -> str:
    """"open": a round runs, or an unfinished one goes on; unreadable counts as open. "waiting": open too, but it stands still
    until its missing files are there. "none": no round is open."""
    lock = auto_train.lock_file(root)
    return "open" if lock.exists() and runlock.is_locked(lock) else _saved_round(root)


def _saved_round(root: Path) -> str:
    try:
        status = training_store.read_summary(auto_train.status_file(root))
    except FileNotFoundError:
        return "none"
    except Exception:  # noqa: BLE001  a round that cannot be ruled out holds the files back
        return "open"
    if status.get("state") in ("running", "publishing"):
        return "open"
    if not status.get("resume"):
        return "none"
    return "waiting" if status.get("state") == "deferred" else "open"


# ---------- one file ----------
def _utc(text: str) -> int:
    """'2026-12-17 23:55:00', '2026-12-17 23:00' or '2026-12-17T00:00:00.000Z' -> ms."""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d):?(\d\d)?(?::(\d\d))?)?", text)
    if not m:
        raise Bad(f"{text[:30]!r} is not a time")
    return calendar.timegm((*(int(x or 0) for x in m.groups()),)) * 1000


def _period(month: str, day: Optional[str]) -> Tuple[int, int]:
    start = bc.month_ms(month)
    if day:
        start += (int(day[1:]) - 1) * bc.DAY_MS
        if time.strftime("%Y-%m-%d", time.gmtime(start / 1000)) != month + day:
            raise Bad(f"{month}{day} is not a date")
        return start, start + bc.DAY_MS
    y, m = map(int, month.split("-"))
    return start, bc.month_ms(f"{y + m // 12}-{m % 12 + 1:02d}")


def _place(root: Path, name: str, premium: bool, now: Optional[float] = None) -> Dict[str, Any]:
    """Where a file with this name belongs and what it must hold, from the name alone. Bad says why it has no place."""
    data = Path(root) / "data"
    if name in OWNER and not premium:
        return {"target": data / OWNER[name][0] / name, "owner": name}
    m = NAME.fullmatch(name)
    if not m:
        raise Bad("the name is not one this desk knows (for example BTCUSDT-1m-2026-11.zip)")
    symbol, kind, month, day = m.groups()
    if premium and kind != "1m":
        raise Bad("the premium-index folder takes 1m files only")
    if (kind in ("metrics", "bookDepth")) != bool(day) and (kind in HEADS or premium):
        raise Bad("this kind of file comes per day" if not day else "this kind of file comes per month")
    start, end = _period(month, day)
    if end > (time.time() if now is None else now) * 1000:
        raise Bad("this period is not over yet")
    klines = data / "klines"
    # each reader's own folder: funding and open interest are looked up, the rest is read straight from data
    home = data / "premium" if premium else xi._folder(data, kind) if kind in ("fundingRate", "metrics") else data / "bookDepth" if kind in HEADS else klines
    if symbol not in bc.listed(klines) and not (klines / symbol).is_dir() and not (home / symbol).is_dir():
        raise Bad(f"{symbol} is not a coin this desk knows")
    return {"target": home / symbol / ("" if kind in HEADS else kind) / name, "symbol": symbol, "kind": kind, "month": month, "day": day,
            "start": start, "end": end, "premium": premium}


def _lines(path: Path | io.BytesIO, stem: Optional[str]) -> Iterator[List[str]]:
    """The rows of a zip with exactly one CSV, or of a plain CSV, one by one: never the whole file in memory."""
    try:
        if stem is None:
            with Path(path).open(encoding="utf-8-sig") as fh:
                yield from _rows(fh)
            return
        with zipfile.ZipFile(path) as z:
            inside = z.infolist()
            if len(inside) != 1 or inside[0].filename != stem + ".csv":
                raise Bad(f"the zip must hold exactly one file, {stem}.csv")
            if inside[0].file_size > BIG:
                raise Bad("the file inside the zip is far too large")
            with z.open(inside[0]) as raw:
                yield from _rows(io.TextIOWrapper(raw, encoding="utf-8"))
    except UnicodeDecodeError:
        raise Bad("this is not a readable CSV file") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, RuntimeError, EOFError, zlib.error):
        raise Bad("this is not a whole, readable zip") from None


def _rows(fh) -> Iterator[List[str]]:
    for n, line in enumerate(fh):
        if n >= MOST_LINES:
            raise Bad(f"the file has more than {MOST_LINES:,} lines")
        if line.strip():
            yield line.rstrip("\r\n").split(",")


def _number(text: str) -> float:
    try:
        got = float(text)
    except ValueError:
        raise Bad(f"{text[:20]!r} is not a number") from None
    if not math.isfinite(got):
        raise Bad(f"{text[:20]!r} is not a number")
    return got


def _check_rows(path: Path | io.BytesIO, spec: Dict[str, Any], *, metric_window=None) -> int:
    kind, symbol, start, end = spec["kind"], spec["symbol"], spec["start"], spec["end"]
    head, rows = HEADS.get(kind, CANDLE).split(","), _lines(path, spec["target"].name[:-4])
    first = next(rows, None)
    if first != head:
        if kind in HEADS:
            raise Bad("the column names are not Binance's: " + ", ".join(head[:4]) + " ...")
        rows = (row for part in (iter([first] if first else []), rows) for row in part)   # old candle files have no names
    # 3d, 1w and 1mo candles open on days of their own, so only the shorter ones are held to the clock
    step = int(kind[:-1]) * SIZE_MS[kind[-1]] if kind == "1d" or kind[-1] in "mh" and kind[:-1].isdigit() else None
    seen, last, count = set(), None, 0
    for n, row in enumerate(rows, 2):
        if len(row) != len(head):
            raise Bad(f"line {n} has {len(row)} columns, {len(head)} expected")
        if kind in ("metrics", "bookDepth"):
            try:
                ts = xi._when(row[0]) if kind == "metrics" else _utc(row[0])
            except (ValueError, OverflowError, OSError):
                raise Bad(f"line {n} has an invalid time") from None
            if kind == "metrics" and row[1] != symbol:
                raise Bad(f"line {n} is about {row[1][:20]}, not {symbol}")
            # Binance leaves some metrics cells empty; the readers skip those
            values = [_number(x) for x in row[2 if kind == "metrics" else 1:] if kind != "metrics" or x.strip('" ')]
        else:
            if not re.fullmatch(r"\d{12,17}", row[0]):
                raise Bad(f"line {n} does not start with a time in milliseconds")
            ts = int(row[0])
            if ts > 10 ** 14:
                raise Bad("this is a spot file; Training uses the futures (um) files")
            values = [_number(x) for x in row[1:]]
            if kind == "fundingRate":
                pass
            elif spec["premium"]:
                if values[4]:
                    raise Bad("this is a candle file, not a premium index file: put it in the inbox itself")
            else:
                o, h, low, c, vol, *_, trades, _tb, _tq, _ignore = values
                if vol == 0 and trades > 0:
                    raise Bad("this is a premium index file: put it in the folder premium-index")
                if not 0 < low <= min(o, c) <= max(o, c) <= h or vol < 0:
                    raise Bad(f"line {n} has impossible prices")
            if step and (ts - start) % step:
                raise Bad(f"line {n} does not start on a whole {kind} candle")
        if not start <= ts < end:
            raise Bad(f"line {n} is outside the {'day' if end - start == bc.DAY_MS else 'month'} in the file name")
        if last is not None and ts < last and kind != "metrics":   # Binance's own metrics files are unordered and their readers sort them
            raise Bad(f"line {n} is out of order")
        if kind != "metrics" and ts != last:
            seen.clear()
        key = values[0] if kind == "bookDepth" else ts   # an order book has one row per level and time
        if key in seen:
            raise Bad(f"line {n} repeats a time")
        seen.add(key)
        last = ts
        if metric_window is None or (metric_window[0] <= ts < metric_window[1] and ts % xi.METRIC_MS == 0):
            count += 1
    if not count:
        raise Bad("the file has no rows" if metric_window is None else "no five-minute sample in the listing window")
    return count


def _check_owner(path: Path, name: str) -> int:
    folder, needed, keys = OWNER[name]
    rows = _lines(path, None)
    head = next(rows, [])
    if folder == "Whale_alert" and tuple(head[:len(needed)]) != needed:   # its reader goes by place, not by name
        raise Bad("the first columns must be, in this order: " + ", ".join(needed))
    if any(c not in head for c in needed):
        raise Bad("the first line must name the columns " + ", ".join(needed))
    at, numbers = [head.index(c) for c in keys], [head.index(c) for c in needed if c not in keys]
    seen, now, count = set(), time.time() * 1000, 0
    for n, row in enumerate(rows, 2):
        if len(row) != len(head):
            raise Bad(f"line {n} has {len(row)} columns, {len(head)} expected")
        if _utc(row[at[0]]) > now:
            raise Bad(f"line {n} lies in the future")
        for k in numbers:
            if row[k].strip():   # an empty cell is unknown to the reader, a word would be too, without anybody noticing
                _number(row[k])
        key = tuple(row[k] for k in at)
        if key in seen:
            raise Bad(f"line {n} repeats a time")
        seen.add(key)
        count += 1
    if not count:
        raise Bad("the file has no rows")
    return count


def _proof(file: Path, digest: str, needed: bool) -> None:
    """Binance's own.CHECKSUM beside the file names the file and its hash. Candles, funding, premium and order books do not
    name their coin inside, so without it nothing tells a wrongly named file from a right one."""
    beside = file.with_name(file.name + ".CHECKSUM")
    if not beside.is_file():
        if needed:
            raise Bad(f"the rows do not say which coin they are. Put Binance's own file {beside.name} beside it")
        return
    with beside.open("rb") as fh:
        words = fh.read(1024).decode("utf-8", "replace").split()
    if len(words) != 2 or words[0].lower() != digest or words[1].lstrip("*") != file.name:
        raise Bad("it does not match the checksum file beside it")


def check(path: Path, spec: Dict[str, Any]) -> int:
    return _check_owner(path, spec["owner"]) if "owner" in spec else _check_rows(path, spec)


def _note(root: Path, spec: Dict[str, Any], path: Path) -> Optional[str]:
    """What training's own readers still need before a loaded file counts."""
    if "owner" in spec or spec["premium"]:
        return None
    listed, kind = bc.listed(Path(root) / "data" / "klines").get(spec["symbol"]), spec["kind"]
    if kind in bc.DAY_BARS and spec["day"]:
        return "a day counts only with its 1m, 4h and 1d files here and no earlier day of the month missing"
    if kind not in (*bc.DAY_BARS, "fundingRate"):
        return None
    if not listed:
        return "Compass leaves this coin out: no listing date is known for it"
    args = compass_inputs._archive_args(spec["symbol"], kind, spec["month"], spec["start"], spec["end"], *listed)
    return None if compass_inputs._archive(path, *args)[1] else "Compass will not take it: by its own rule the month is not whole"


# ---------- what is missing ----------
def _ranges(months: List[str]) -> str:
    """2023-04, 2023-05, 2023-06 -> "2023-04 to 2023-06"."""
    out: List[List[str]] = []
    for month in months:
        if out and list(db.months(out[-1][1], month))[1:2] == [month]:
            out[-1][1] = month
        else:
            out.append([month, month])
    return ", ".join(a if a == b else f"{a} to {b}" for a, b in out)


def _gaps(name: str, base: Path, sub: str, daily: bool, listed, last: str) -> Dict[str, Any]:
    """Per coin the periods without a file, from the file names alone. Candles start at the coin's listing (2020 at the
    earliest), everything else and a coin without a known listing at its first file here. The end is the last full month,
    the coin's delisting, or without a known listing its last file."""
    rows, coins = [], 0
    try:
        folders = sorted(p for p in base.iterdir() if p.is_dir())
    except OSError:
        return {"source": name, "folder": str(base), "coins": 0, "rows": [], "total": 0, "note": "the folder is not there"}
    for folder in folders:
        found = {m[1] for f in _names(folder / sub if sub else folder) if (m := db_date(f))}
        dates = listed.get(folder.name)
        if not found and not (dates and name == "candles"):
            continue
        whole = {x for x in found if len(x) == 7}
        first = max("2020-01", _month(dates[0])) if dates and name == "candles" else min(found)[:7]
        end = min(last, _month(dates[1]) if dates else max(found)[:7])
        coins += 1
        if daily:   # a month counts as missing when one of its days is
            want = [d for d in db.days(first, end) if d >= min(found)]
            gone = [d for d in want if d not in found]
            months = sorted({d[:7] for d in gone})
        else:
            gone = months = [m for m in db.months(first, end) if m not in whole] if first <= end else []
        if gone:
            rows.append({"coin": folder.name, "count": len(gone), "said": _ranges(months)})
    rows.sort(key=lambda r: (-r["count"], r["coin"]))
    return {"source": name, "sub": sub, "unit": "days" if daily else "months", "coins": coins, "total": sum(r["count"] for r in rows),
            "more": max(0, len(rows) - MOST_ROWS), "rows": rows[:MOST_ROWS]}


def _month(ms: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(ms / 1000))


db_date = re.compile(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$").search


def _names(folder: Path) -> List[str]:
    try:
        return [f.name for f in folder.iterdir()]
    except OSError:
        return []


def missing(root: Path, now: Optional[float] = None) -> List[Dict[str, Any]]:
    data = Path(root) / "data"
    listed, last = bc.listed(data / "klines"), db.last_full_month(now)
    return [*(_gaps("candles", data / "klines", iv, False, listed, last) for iv in bc.DAY_BARS),
            _gaps("funding", xi._folder(data, "fundingRate"), "", False, listed, last),
            _gaps("open interest", xi._folder(data, "metrics"), "", True, listed, last),
            _gaps("premium index", data / "premium", "1m", False, listed, last),
            _gaps("order book depth", xi._folder(data, "bookDepth"), "", True, listed, last)]


# ---------- the inbox ----------
def _plain(root: Path, path: Path) -> None:
    """No link or junction on the way: it could lead a file out of, or into, another folder."""
    for part in (path, *path.parents):
        if part == root:
            return
        if part.is_symlink() or part.is_junction():
            raise Bad(f"{part.relative_to(root).as_posix()} is a link to another folder; files are not moved through links")
    raise Bad("the place lies outside the desk's folder")


def _digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def shadows(root: Path) -> List[str]:
    """Folders that stand straight in data/incoming: a reader could take data/incoming/<name> for its own data/*/<name>."""
    try:
        return [f.name for f in (Path(root) / INCOMING).iterdir() if f.is_dir() and f.name not in (INBOX.name, WAITING.name)]
    except OSError:
        return []


class DataInput:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._busy: Optional[str] = None
        self._last: Optional[Dict[str, Any]] = None
        self._missing: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        self._settled: Dict[Path, Tuple[int, int]] = {}   # waiting files that cannot move in: not checked again until they change

    def _files(self) -> List[Tuple[Path, bool]]:
        """What lies in the inbox, and loose files straight in data/incoming. Looked up, never changed."""
        inbox, incoming = self.root / INBOX, self.root / INCOMING
        found = [*(inbox.rglob("*") if inbox.is_dir() and not inbox.is_junction() else ()), *(incoming.iterdir() if incoming.is_dir() else ())]
        return [(f, f.is_relative_to(inbox / PREMIUM)) for f in sorted(islice((f for f in found if f.is_file() and not f.name.upper().endswith(".CHECKSUM")), MOST_FILES))]

    def _waiting(self) -> List[Path]:
        folder = self.root / WAITING
        return sorted(islice((f for f in folder.rglob("*") if f.suffix in (".zip", ".csv") and f.is_file()), MOST_FILES)) if folder.is_dir() else []

    def view(self) -> Dict[str, Any]:
        if self._missing is None or time.time() - self._missing[0] > SCAN_S:
            self.start("scan")
        with self._lock:
            busy, last, gone = self._busy, self._last, self._missing
        return {"busy": busy, "last": last, "inbox": str(self.root / INBOX), "files": [f.name for f, _ in self._files()][:100],
                "waiting": [f.name for f in self._waiting()][:100], "round": round_state(self.root), "shadows": shadows(self.root),
                "missing_s": gone and gone[0], "missing": gone and gone[1],
                "sources": [dict(zip(("name", "link", "where", "editable"), row)) for row in SOURCES]}

    def start(self, what: str, who: str = "dashboard") -> bool:
        """load, or scan: in the background, one at a time."""
        with self._lock:
            if self._busy:
                return False
            self._busy = what
        threading.Thread(target=self._run, args=(what, who), name="data-input", daemon=True).start()
        return True

    def _run(self, what: str, who: str) -> None:
        try:
            if what == "load":
                self.load(who)
            got = time.time(), missing(self.root)
            with self._lock:
                self._missing = got
        except Exception as error:  # noqa: BLE001  shown on the card; the page keeps working
            with self._lock:
                self._last = {"at_s": time.time(), "said": f"Stopped: {type(error).__name__}. The change log shows what was loaded before that.", "files": []}
        finally:
            with self._lock:
                self._busy = None

    def load(self, who: str = "dashboard") -> Dict[str, Any]:
        """Check and move in everything in the inbox."""
        self._settled.clear()
        return self._take(self._files(), who)

    def place_waiting(self) -> Optional[Dict[str, Any]]:
        """After a round: what waited moves in, checked again. None while a round is open or nothing new waits."""
        files = [f for f in self._waiting() if self._settled.get(f) != self._stamp(f)]
        if not files or round_state(self.root) != "none":
            return None
        return self._take([(f, "premium" in f.relative_to(self.root / WAITING).parts[:1]) for f in files], "dashboard")

    @staticmethod
    def _stamp(file: Path) -> Optional[Tuple[int, int]]:
        try:
            st = file.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _take(self, files, who: str) -> Dict[str, Any]:
        wrong = shadows(self.root)
        if wrong:
            done = {"at_s": time.time(), "files": [], "said": f"Nothing was loaded. Move the folder {wrong[0]} out of data/incoming first: "
                    "Training could read it instead of the real history."}
        else:
            rows = [self._one(file, premium, who) for file, premium in files]
            count = {state: sum(r["state"] == state for r in rows) for state in ("loaded", "waiting", "known", "refused")}
            said = ", ".join(f"{n} {word}" for n, word in ((count["loaded"], "loaded"), (count["waiting"], "checked, waiting for the open round to end"),
                                                           (count["known"], "already here"), (count["refused"], "refused")) if n)
            done = {"at_s": time.time(), "said": said or "The inbox is empty.", "files": rows[:200]}
        with self._lock:
            self._last = done
        return done

    def _one(self, file: Path, premium: bool, who: str) -> Dict[str, Any]:
        row, waits = {"name": file.name, "state": "refused"}, file.is_relative_to(self.root / WAITING)
        draft = self.root / WAITING / f".{uuid.uuid4().hex}.draft"
        try:
            _plain(self.root, file)
            before = self._stamp(file)
            if before is None or before[1] > BIG:
                raise Bad("the file is far too large")
            spec = _place(self.root, file.name, premium)
            target = spec["target"]
            _plain(self.root, target)
            _plain(self.root, draft)
            draft.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, draft)   # what is checked is exactly what gets the name
            digest = _digest(draft)
            if target.exists():
                if target.stat().st_size != before[1] or _digest(target) != digest:
                    raise Bad("a different file with this name is already here; it is never replaced")
                if waits:
                    self._settled[file] = before
                return {**row, "state": "known", "why": "the same file is already here; you can remove this one"}
            _proof(file, digest, "owner" not in spec and spec["kind"] != "metrics")
            count, note = check(draft, spec), _note(self.root, spec, draft)
            with draft.open("r+b") as fh:
                os.fsync(fh.fileno())
            goal = self._commit(draft, file, target, digest, who)
            if goal is None:
                return {**row, "state": "waiting"}
            left = "" if self._stamp(file) == before and self._drop(file, waits) else "the copy in the inbox could not be removed; you can delete it"
            return {**row, "state": "loaded" if goal == target else "waiting", "rows": count, "to": goal.relative_to(self.root).parent.as_posix(),
                    "why": " · ".join(x for x in (note, left) if x) or None}
        except Bad as error:
            if waits and file.exists():
                self._settled[file] = self._stamp(file)
            return {**row, "why": str(error)}
        except OSError as error:
            return {**row, "why": f"it could not be read or moved ({type(error).__name__}); it may still be copying"}
        finally:
            draft.unlink(missing_ok=True)

    def _commit(self, draft: Path, file: Path, target: Path, digest: str, who: str) -> Optional[Path]:
        """The short part under the locks: look at the round a last time and give the draft its name. None: it already waits."""
        download = runlock.acquire(self.root / "state" / "download.lock", attempts=5)   # the downloader's own lock
        training = runlock.acquire(auto_train.lock_file(self.root))   # held: no round can begin before the file has its name
        try:
            if download is None:
                raise Bad("a download is running; press Load new files again after it")
            hold = training is None or _saved_round(self.root) != "none"
            goal = self.root / WAITING / target.relative_to(self.root / "data") if hold else target
            if goal == file:
                return None
            goal.parent.mkdir(parents=True, exist_ok=True)
            _plain(self.root, goal)
            with gear_store.logged(self.root, who, "market_data", "load_files", None, f"{file.name} · {'waiting for the open round' if hold else 'loaded'}", "action"):
                try:
                    os.rename(draft, goal)   # shortcut: only Windows refuses when the name exists, and the desk runs on Windows
                except FileExistsError:
                    raise Bad("a file with this name came in at the same moment or already waits; it is never replaced") from None
            if hold:
                goal.with_name(goal.name + ".CHECKSUM").write_text(f"{digest}  {goal.name}\n", encoding="utf-8")   # checked again when it moves in
            return goal
        finally:
            runlock.release(download)
            runlock.release(training)

    @staticmethod
    def _drop(file: Path, waits: bool) -> bool:
        try:
            file.unlink()
            if waits:   # our own note beside a waiting file
                file.with_name(file.name + ".CHECKSUM").unlink(missing_ok=True)
            return True
        except OSError:
            return False

    def watch(self, stop) -> None:
        """Moves waiting files in soon after a round ends, before the next one can start (that look comes 10 s later)."""
        while not stop.wait(5):
            try:
                self.place_waiting()
            except Exception as error:  # noqa: BLE001  they keep waiting; the next look tries again
                print(f"Waiting data files could not be moved in ({type(error).__name__})", flush=True)
