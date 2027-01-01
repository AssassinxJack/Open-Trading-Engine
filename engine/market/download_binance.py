"""Download Binance's public market data (data.binance.vision) for training. Read-only: no key, no account.

  .venv\\Scripts\\python.exe tools\\download_binance.py                      candles of the default coins since 2020
  ... --trades-start 2025-11                                               and every single trade since that month
  ... --symbols BTCUSDT,ETHUSDT --start 2022-01 --market spot
  ... --interval "" --metrics                                              only open interest, into data/metrics
  ... --interval 1m,4h,1d --candles-out data\\klines --funding           new months into folders that are there already

One zip per coin and month lands in data/binance/<market>/<symbol>/<interval or aggTrades>/ and stays zipped (a
trainer reads the CSV inside it). A file is only kept when it matches Binance's own SHA-256 checksum, and a file that
is already there is skipped, so a stopped run continues where it was.
  candles   open time, open, high, low, close, volume, close time, quote volume, number of trades,
            taker buy volume, taker buy quote volume, ignore
  aggTrades trade id, price, quantity, first trade id, last trade id, time, is the buyer the maker
Times are milliseconds; spot files from 2025-01 on use microseconds.
Use --keep-free-gb to reserve disk space and --limit-mb-s to cap transfer speed. The large aggTrades archives
are downloaded only when --trades-start is specified.
  metrics   create time, symbol, open interest, open interest value, top trader long/short ratios, long/short
            account ratio, taker buy/sell volume ratio; every 5 minutes, one file per day (about 12 KB)
  --fear-greed   the crypto Fear & Greed index (alternative.me, one number 0-100 per day since 2018), written as
            data/macro/FEARGREED.csv next to the FRED day files; fetched whole each time, it is one small request
  --okx     OKX's own history of the same coins' perpetuals: 1m candles (from about July 2023) and funding rates
            (from about 2022), one zip per coin and month in data/okx/candlesticks/<COIN>-USDT/1m/ and
            data/okx/fundingrates/<COIN>-USDT/. OKX's public list (market-data-history, no key) hands out the
            links; there is no checksum, so a file is kept when it is a sound zip. OKX only publishes 1m files, so
            5m, 15m, 1h, 4h, 1d and 1w are built from them into .../<COIN>-USDT/<bar>/ with the same columns:
            instrument_name, open, high, low, close, vol (contracts), vol_ccy, vol_quote, open_time (ms), confirm.
            OKX's 1m files run per month in Hong Kong time (UTC+8); the built candles open on UTC boundaries like
            Binance's (a day at 00:00 UTC, a week on Monday) and sit in the file of their opening month in UTC.
            Nothing reads these files yet: they are for comparing OKX with Binance.
Candidate inputs for the rule test, each only when asked:
  --premium   Binance's premium index (futures against the index, a fraction), 1m candles per coin and month in
              data/premium/<SYMBOL>/1m/, the same form as the candles
  --coinbase  Coinbase's BTC-USD hourly closes into data/macro/COINBASE_BTCUSD.csv (hour start ms, close): about
              200 small requests since 2020; the rule test holds them against Binance's BTC for the Coinbase premium
  --book      Binance's order book depth (bookDepth): every 30 s the bids and asks within 0.2, 1, 2 ... 5% of the
              price, one file per coin and day from 2023 in data/bookDepth/<SYMBOL>/ (about 9 GB for 15 coins)
  --dvol      Deribit's DVOL (BTC's expected volatility) hourly closes into data/macro/DVOL_BTC.csv, from 2021 on
  --stablecoins  B49: the USDT and USDC in circulation, one row a day (DefiLlama, two small requests, no key), into
              data/macro/STABLE_USDT.csv and STABLE_USDC.csv (day_ms,supply_usd,fetched_ms); fetched whole each time
  --bybit     B49: Bybit's share of accounts long per coin, one row a day (account-ratio, 190 days a request, no key),
              into data/bybit/<SYMBOL>_ratio_1d.csv (day_ms,buy_ratio,fetched_ms); a coin Bybit does not list is passed over
Every folder shows its own percentage while it downloads; --workers files are fetched at the same time.
while it runs it holds state/download.lock and keeps state/download.json up to date (what it downloads, files
done of all, how it ended), and what it prints also goes to logs/download_console.log: the dashboard's Programs line
shows both. A second download started meanwhile runs too, but leaves both files to the first.
Without --daily: full months only (the running month has no monthly file, and metrics stop with the last full month).
  --daily   B170b: --end defaults to the running month, and each candle month
            that has no month file (the running month, or last month until Binance publishes it) gets Binance's daily
            files instead, up to yesterday (UTC), in the same folder: <symbol>-<interval>-YYYY-MM-DD.zip. A whole month
            always wins: once its month file is there, that month's daily files are deleted. Metrics are daily files
            anyway. With --funding, a month without its funding file gets Binance's public funding history (fapi
            fundingRate, no key) as <symbol>-fundingRate-<month>-provisional.zip in the month file's form, written
            whole each run and deleted once the month file comes (the real funding known at decision
            time, as Live has it). Only a process with DAILY=1 reads the daily and provisional files
            (binance_candles, extra_inputs.funding); the round does not.
  --survivors  B156: every USDT perpetual in Binance's public archive (data.binance.vision's
            own file list), also the delisted ones and those never watched, gets its 1m, 4h and 1d candles and its
            funding of every month the archive has from --start on, into --candles-out and --funding-out; first a
            size estimate, and nothing at all when the disk would keep less than --keep-free-gb (the round: 5 GB, B300).
            Binance's list is read again for the listing and delisting dates (listings.json); a coin the list no
            longer names gets them from its own candles: its first and last traded minute.
  --max-minutes  B311: with --survivors, no new archive file is started after this many minutes; what
            came is kept (each file is whole or not there) and the next run fetches only the rest (the round: 30).
            The cap covers the whole step: the archive's list (looked at per coin) and each file (before and while it
            comes; a half file is removed).
            B360 review, one deadline policy (past()): it is looked at before a file is handed to the pool, before
            each try, before each archive page (and each retry of one), after the .CHECKSUM and before the payload, on
            every chunk and at the end of the file before it gets its name. B360 final: also after a list's last page
            and, once the file is checked and flushed, right before each rename try. A file is either whole and checked
            and gets its name by one atomic rename before the deadline, or deferred: its .part goes, it counts as late
            and the next run asks for it again. A listing cut by the deadline fetches nothing (a half list is no plan).
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import binance_candles as bc  # noqa: E402
import runlock  # noqa: E402   B74: the bots' own lock, so the dashboard sees a download that runs
from tools.frozen_round import TrainingPaused  # noqa: E402
from state import atomic_write, durable_replace  # noqa: E402
STATUS_ROOT = ROOT   # where state/download.json and logs/download_console.log go (tests use their own folder)
BASE = "https://data.binance.vision/data"
MARKETS = {"um": "futures/um", "spot": "spot"}   # um: USDT perpetual futures, the closest to the bot's markets
INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "3d", "1w", "1mo")
TRADES, METRICS, FUNDING, PREMIUM, BOOK = "aggTrades", "metrics", "fundingRate", "premiumIndexKlines", "bookDepth"
BOOK_FROM = "2023-01"   # Binance's bookDepth files begin 1 Jan 2023
CB_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600&start={}&end={}"   # 300 a time
STABLES = {"USDT": 1, "USDC": 2}   # DefiLlama's ids
LLAMA_URL = "https://stablecoins.llama.fi/stablecoincharts/all?stablecoin={}"
BYBIT_URL = ("https://api.bybit.com/v5/market/account-ratio?category=linear&symbol={}&period=1d&startTime={}"
             "&endTime={}&limit=500")
BYBIT_DAYS = 190   # days asked per request (one row a day, at most 500 a request)
DVOL_URL = ("https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&resolution=3600"
            "&start_timestamp={}&end_timestamp={}")   # the newest 1000 of the range, and where the rest continues
FNG_URL = "https://api.alternative.me/fng/?limit=0"   # limit=0: every day since February 2018
OKX_URL = "https://eea.okx.com/api/v5/public/market-data-history"   # public, no key; the host the bots use too
OKX_KINDS = {"candlesticks": "2", "fundingrates": "3"}   # the list's module number per kind of file
M1, DAY = 60_000, 86_400_000
# built from the 1m files, each from the one before: (name, size ms, shift ms); a week opens on Monday (1970-01-05)
OKX_BARS = (("5m", 5 * M1, 0), ("15m", 15 * M1, 0), ("1h", 60 * M1, 0), ("4h", 240 * M1, 0), ("1d", DAY, 0),
            ("1w", 7 * DAY, 4 * DAY))
OKX_COLUMNS = ("open_time", "open", "high", "low", "close", "vol", "vol_ccy", "vol_quote")
QUEUED = 2   # files handed to the download pool at a time, per worker (B156's ~29 GB archive: tens of thousands)


class Late(Exception):
    """The B311 deadline passed while the archive was listed (a page is never asked for past it)."""


def past(stop_at: Optional[float]) -> bool:
    """The one deadline test (time.monotonic), wherever the download step looks at its cap."""
    TrainingPaused.check()
    return stop_at is not None and time.monotonic() >= stop_at


SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "ZECUSDT", "HYPEUSDT", "NEARUSDT", "INJUSDT", "SUIUSDT",
           "TAOUSDT", "LINKUSDT", "AVAXUSDT", "BCHUSDT", "ENAUSDT", "DOGEUSDT")


FAPI_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"   # public; every symbol with its listing date
NO_DELIVERY = 4_133_404_800_000   # the delivery date Binance gives a perpetual that has none (25-12-2100)


def training_coins(klines: Path) -> List[str]:
    """The coins Training replays: the fixed list and every coin with 1m candles here, none delisted more than a
    month ago. tools/learning_round.new_coins builds its list on this and the paper lab trades the same coins,
    so the two cannot drift apart."""
    have = {d.name for d in Path(klines).glob("*") if (d / "1m").is_dir()}
    dates, gone = bc.listed(Path(klines)), time.time() * 1000 - bc.MONTH_MS
    return sorted(s for s in {*SYMBOLS, *have} if (dates.get(s) or (0, 10 ** 15))[1] > gone)


def live_coins(root: Path) -> List[str]:
    """The Binance symbols of the coins Live scans now (logs/live/watchlist.json, its newest scan), named as
    live_inputs.symbol names them (PEPE as 1000PEPEUSDT); none without the file."""
    try:
        rows = json.loads((Path(root) / "logs" / "live" / "watchlist.json").read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError, AttributeError):
        return []
    from live_inputs import RENAMED   # the bot's one table of Binance's other names
    bases = {str(r.get("inst_id") or "").split("-")[0] for r in rows if isinstance(r, dict)}
    return sorted(RENAMED.get(b, b + "USDT") for b in bases if b)


def listings(opener: Callable[[str], Any] = None, folder: Optional[Path] = None) -> Dict[str, str]:
    """{symbol: its listing month} of every USDT perpetual Binance trades now (exchangeInfo's onboardDate).
    folder (the klines folder): listings.json there keeps [listed, delivery] ms of every USDT perpetual the list
    names, also the delisted ones (delivery in the past); a symbol the list names no more keeps its dates."""
    with (opener or http_open)(FAPI_INFO) as r:
        got = json.load(r)
    perps = [s for s in got.get("symbols") or []
             if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("onboardDate")]
    if folder is not None and perps:
        dates = {s["symbol"]: [int(s["onboardDate"]), int(s.get("deliveryDate") or NO_DELIVERY)] for s in perps}
        try:
            atomic_write(Path(folder) / bc.LISTINGS, json.dumps({**bc.listed(folder), **dates}))
        except OSError as e:   # the new coins still come; the dates saved before stay
            print(f"  Binance's listing dates could not be saved ({type(e).__name__}).", flush=True)
    return {s["symbol"]: time.strftime("%Y-%m", time.gmtime(int(s["onboardDate"]) / 1000)) for s in perps
            if s.get("status") == "TRADING"}


ARCHIVE = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"   # the archive's own file list, public
ARCHIVE_KLINES = "data/futures/um/monthly/klines/"
SURVIVOR_BARS = ("1m", "4h", "1d")   # what the replay reads of a coin
EXTRA_SHARE = 1.02   # Allow space for larger intervals and funding alongside 1-minute data.


def archive_list(opener: Callable[[str], Any], prefix: str, folders: bool = False,
                 sleep=time.sleep, stop_at: Optional[float] = None) -> Tuple[List[Tuple[str, int]], List[str]]:
    """(name, bytes) of every file in Binance's public archive under prefix and, with folders, the folders right
    under it; a page at a time (1000 a page) with a short pause after each, a page that fails asked again after 2, 4
    and 8 s. B360 review: past stop_at no page (nor a retry of one) is asked for: Late."""
    files: List[Tuple[str, int]] = []
    dirs: List[str] = []
    marker, tag = "", (lambda e: e.tag.rsplit("}", 1)[-1])
    while True:
        url = (f"{ARCHIVE}?prefix={urllib.parse.quote(prefix)}" + "&delimiter=/" * folders
               + (f"&marker={urllib.parse.quote(marker)}" if marker else ""))
        for k in range(4):
            if past(stop_at):
                raise Late(prefix)
            try:
                with opener(url) as r:
                    root = ET.fromstring(r.read())
                sleep(0.1)   # gentle on the archive: about 700 lists a run
                break
            except OSError:
                if k == 3:
                    raise
                sleep(2 * 2 ** k)
        for e in root:
            got = {tag(c): c.text or "" for c in e}
            if tag(e) == "Contents":
                files.append((got.get("Key", ""), int(got.get("Size") or 0)))
            elif tag(e) == "CommonPrefixes":
                dirs.append(got.get("Prefix", ""))
        top = {tag(e): e.text or "" for e in root if not len(e)}
        marker = top.get("NextMarker") or (files[-1][0] if files else dirs[-1] if dirs else "")
        if top.get("IsTruncated") != "true" or not marker:
            if past(stop_at):   # the last page came past the cap: the list is cut, as any later page is
                raise Late(prefix)
            return files, dirs


def archive_perps(opener: Callable[[str], Any], sleep=time.sleep, stop_at: Optional[float] = None) -> List[str]:
    """Every USDT perpetual the archive has candles of, also the delisted ones (dated futures are passed over)."""
    _, dirs = archive_list(opener, ARCHIVE_KLINES, folders=True, sleep=sleep, stop_at=stop_at)
    names = (d[len(ARCHIVE_KLINES):].strip("/") for d in dirs if d.startswith(ARCHIVE_KLINES))
    return sorted(n for n in names if n.endswith("USDT") and "_" not in n)


def survivors_plan(opener: Callable[[str], Any], candles: Path, funding: Path, start: str, end: str,
                   symbols: Optional[List[str]] = None, sleep=time.sleep, stop_at: Optional[float] = None) -> Dict[str, Any]:
    """What the archive has from start to end that is not here yet: {"files": [(url, file)], "bytes": the size
    estimate, "coins": {symbol: [its first, its last month in the archive]}}. Files already here are never asked for
    again, so a stopped download goes on where it was. A coin whose list keeps failing is passed over this run.
    past stop_at (time.monotonic) no coin's list is asked for any more; "cut" is True then. B360 review: nor a
    page of one (also of the list of coins), so a long list never runs past the cap."""
    plan: Dict[str, Any] = {"files": [], "bytes": 0, "coins": {}, "cut": False}
    try:
        coins = symbols if symbols is not None else archive_perps(opener, sleep, stop_at)
    except Late:
        coins, plan["cut"] = [], True
    for sym in coins:
        if past(stop_at):
            plan["cut"] = True
            break
        try:
            got, _ = archive_list(opener, f"{ARCHIVE_KLINES}{sym}/1m/", sleep=sleep, stop_at=stop_at)
        except Late:
            plan["cut"] = True
            break
        except (OSError, ET.ParseError) as e:
            print(f"B156: {sym}: its archive list could not be read ({type(e).__name__}); passed over this run.", flush=True)
            continue
        sizes = {n[-11:-4]: b for n, b in got if n.endswith(".zip") and n.rsplit("/", 1)[-1][:-11] == f"{sym}-1m-"
                 and start <= n[-11:-4] <= end}
        if not sizes:
            continue
        plan["coins"][sym] = [min(sizes), max(sizes)]
        where = [(iv, Path(candles) / sym / iv) for iv in SURVIVOR_BARS] + [(FUNDING, Path(funding) / sym)]
        for month in sorted(sizes):
            for kind, folder in where:
                url = file_url("um", sym, kind, month)
                dest = folder / url.rsplit("/", 1)[1]
                if not dest.exists():
                    plan["files"].append((url, dest))
                    plan["bytes"] += round(sizes[month] * EXTRA_SHARE) if kind == "1m" else 0
    return plan


def archive_dates(folder: Path, coins: Dict[str, List[str]]) -> Dict[str, List[int]]:
    """[listed, delisted) ms of the archive's coins that have no dates in listings.json (Binance's list no longer
    names them, so they are gone), from their own candles: the last run of months that traded, from its first traded
    minute to the minute after its last. A ticker used twice is dated by its last life only. A coin with a month file
    missing here stays unknown. shortcut: lives are told apart by whole empty months, not by a gap inside one month."""
    known, out = bc.listed(folder), {}
    for sym, (first, last) in coins.items():
        if sym in known:
            continue
        run: List[Dict[str, Any]] = []
        for m in reversed(list(months(first, last))):   # newest first, back to the first month that did not trade
            f = Path(folder) / sym / "1m" / f"{sym}-1m-{m}.zip"
            if not f.exists():
                run = []
                break
            traded = [c for c in bc.read_zip(f) if c["vol"] > 0]
            if not traded and run:
                break
            run = traded + run
        if run:
            out[sym] = [run[0]["ts"], run[-1]["ts"] + M1]
    return out


def months(start: str, end: str) -> Iterator[str]:
    """Every month from start to end, both "YYYY-MM" and both included."""
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield f"{y}-{m:02d}"
        y, m = (y, m + 1) if m < 12 else (y + 1, 1)


def last_full_month(now: float | None = None) -> str:
    t = time.gmtime(now if now is not None else time.time())
    return f"{t.tm_year}-{t.tm_mon - 1:02d}" if t.tm_mon > 1 else f"{t.tm_year - 1}-12"


def days(start: str, end: str) -> Iterator[str]:
    """Every day of the months start to end, "YYYY-MM-DD"."""
    for month in months(start, end):
        y, m = map(int, month.split("-"))
        for d in range(1, calendar.monthrange(y, m)[1] + 1):
            yield f"{month}-{d:02d}"


def file_url(market: str, symbol: str, kind: str, month: str) -> str:
    """kind: a candle interval such as 1m, aggTrades, or metrics (then `month` is a day: one file per day)."""
    if kind == METRICS:   # open interest and long/short ratios every 5 minutes; futures only
        return f"{BASE}/futures/um/daily/{METRICS}/{symbol}/{symbol}-{METRICS}-{month}.zip"
    if kind == FUNDING:   # the funding rate of every eight hours, one file per month; futures only
        return f"{BASE}/futures/um/monthly/{FUNDING}/{symbol}/{symbol}-{FUNDING}-{month}.zip"
    if kind == BOOK:   # the order book's depth around the price every 30 s, one file per day (about 0.56 MB)
        return f"{BASE}/futures/um/daily/{BOOK}/{symbol}/{symbol}-{BOOK}-{month}.zip"
    if kind == PREMIUM:   # the premium index as 1m candles, one file per month; futures only
        return f"{BASE}/futures/um/monthly/{PREMIUM}/{symbol}/1m/{symbol}-1m-{month}.zip"
    if kind == TRADES:
        return f"{BASE}/{MARKETS[market]}/monthly/{TRADES}/{symbol}/{symbol}-{TRADES}-{month}.zip"
    return f"{BASE}/{MARKETS[market]}/monthly/klines/{symbol}/{kind}/{symbol}-{kind}-{month}.zip"


def daily_url(market: str, symbol: str, interval: str, day: str) -> str:
    """One day's candles, "YYYY-MM-DD"; the same columns as the month files."""
    return f"{BASE}/{MARKETS[market]}/daily/klines/{symbol}/{interval}/{symbol}-{interval}-{day}.zip"


FAPI_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate?symbol={}&startTime={}&endTime={}&limit=1000"   # public
PROVISIONAL = "-provisional.zip"   # the running month's funding until Binance publishes its month file


def funding_history(opener: Callable[[str], Any], symbol: str, start_ms: int, end_ms: int, sleep=time.sleep) -> List[tuple]:
    """Binance's settled funding rates in [start_ms, end_ms) from its public history (no key), oldest first, as
    (time on the minute, rate as Binance writes it). The API's time can run a few ms past the settlement the month file
    names, hence the minute."""
    out, t = [], start_ms
    while t < end_ms:
        got = _json(opener, FAPI_FUNDING.format(symbol, t, end_ms - 1), sleep=sleep)
        if not isinstance(got, list):
            raise ValueError(f"no funding history for {symbol}")
        out += [(int(r["fundingTime"]) // M1 * M1, str(r["fundingRate"])) for r in got
                if start_ms <= int(r["fundingTime"]) < end_ms]
        if len(got) < 1000:
            break
        t = int(got[-1]["fundingTime"]) + 1
    return out


def provisional_funding(opener: Callable[[str], Any], folder: Path, symbol: str, month: str, now_ms: int) -> str:
    """The month's funding so far in the month file's form, as <symbol>-fundingRate-<month>-provisional.zip,
    written whole each time; once the month file is there the provisional file goes (a whole month wins)."""
    folder = Path(folder)
    official, prov = folder / f"{symbol}-fundingRate-{month}.zip", folder / f"{symbol}-fundingRate-{month}{PROVISIONAL}"
    if official.exists():
        prov.unlink(missing_ok=True)
        return "have"
    try:
        rows = funding_history(opener, symbol, bc.month_ms(month), now_ms)
    except (OSError, ValueError, KeyError, TypeError):
        return "failed"
    lines = ["calc_time,funding_interval_hours,last_funding_rate"] + [
        f"{t},{round((t - rows[k - 1][0]) / 3_600_000) if k else 8},{r}" for k, (t, r) in enumerate(rows)]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = prov.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr(prov.name.replace(".zip", ".csv"), "\n".join(lines) + "\n")
    durable_replace(tmp, prov)
    return "ok"


def daily_targets(folder: Path, market: str, symbol: str, interval: str, month: str, today: str) -> List[Tuple[str, Path]]:
    """(url, file) of each day of `month` before `today` when the month file is not there; when it is, the month's
    daily files are deleted (a whole month wins) and there is nothing to fetch."""
    folder = Path(folder)
    if (folder / f"{symbol}-{interval}-{month}.zip").exists():
        for f in folder.glob(f"{symbol}-{interval}-{month}-??.zip"):
            f.unlink(missing_ok=True)
        return []
    return [(daily_url(market, symbol, interval, d), folder / f"{symbol}-{interval}-{d}.zip")
            for d in days(month, month) if d < today]


def http_open(url: str, *, timeout: float = 60) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "candle-downloader/1.0"}), timeout=timeout)


def _sound_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def download(opener: Callable[[str], Any], url: str, dest: Path, keep_free_gb: float = 5.0, limit_mb_s: float = 0.0,
             tries: int = 3, pause: float = 2.0, checksum: bool = True, stop_at: Optional[float] = None) -> str:
    """One file, streamed to disk. Returns have (already there), ok (downloaded and checked), missing (Binance has no
    such file: the coin was not listed yet), full (it would leave less than keep_free_gb on the disk), wrong_checksum
    (the last try brought the file, but not with its published checksum) or failed (network error after every try). Only a complete, checked file gets its real name.
    checksum=False (OKX publishes none): the file is kept when it is a sound zip.
    late = past stop_at (time.monotonic) before or while it came; the half file is removed, the next run asks again.
    also after the checksum (no payload is asked for past the cap) and at the file's end, before its name:
    a file is whole and named before the cap or deferred (late), never named after it. B360 final: and once more after
    the file is checked and flushed, right before each rename try (state.durable_replace's in_time)."""
    if dest.exists():
        return "have"
    tmp = dest.with_suffix(".part")
    for n in range(tries):
        result = "failed"
        if past(stop_at):   # before every try, so a retry never starts past the cap
            return "late"
        try:
            if checksum:
                with opener(url + ".CHECKSUM") as r:
                    want = r.read().decode().split()[0].lower()
                if past(stop_at):
                    return "late"
            with opener(url) as r:
                size = int(getattr(r, "headers", {}).get("Content-Length") or 0)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(dest.parent).free - size < keep_free_gb * 1e9:
                    return "full"
                digest, t0, done = hashlib.sha256(), time.time(), 0
                with tmp.open("wb") as f:
                    while chunk := r.read(1 << 20):
                        if past(stop_at):
                            return "late"   # finally removes the half file
                        f.write(chunk)
                        digest.update(chunk)
                        done += len(chunk)
                        if limit_mb_s > 0:   # leave room on the line for the bots
                            time.sleep(max(0.0, done / (limit_mb_s * 1e6) - (time.time() - t0)))
            if past(stop_at):   # the whole file came, but past the cap: deferred, never named late
                return "late"
            if digest.hexdigest() == want if checksum else _sound_zip(tmp):
                # the cap is asked again after the check and the flush, right before each rename try
                return "ok" if durable_replace(tmp, dest, in_time=lambda: not past(stop_at)) else "late"
            result = "wrong_checksum" if checksum else "failed"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
        except (OSError, ValueError, IndexError):
            pass
        finally:
            tmp.unlink(missing_ok=True)
        if n + 1 < tries:
            time.sleep(pause * (n + 1))
    return result


def fear_greed(opener: Callable[[str], Any], dest: Path) -> int:
    """Write the crypto Fear & Greed index as a day file shaped like the FRED ones (date, value). Returns the number
    of days written; 0 = the site could not be read and nothing on disk was touched."""
    try:
        with opener(FNG_URL) as r:
            rows = sorted((int(d["timestamp"]), int(d["value"])) for d in json.load(r)["data"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0
    if rows:
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(dest, "observation_date,FEARGREED\n" + "".join(
            f"{time.strftime('%Y-%m-%d', time.gmtime(t))},{v}\n" for t, v in rows))
    return len(rows)


def _json(opener: Callable[[str], Any], url: str, tries: int = 4, pause_s: float = 2.0, sleep=time.sleep) -> Any:
    """One answer, asked again after 2, 4 and 8 s when it fails (a site that throttles); the last failure is raised."""
    for k in range(tries):
        try:
            with opener(url) as r:
                return json.load(r)
        except (OSError, ValueError):
            if k == tries - 1:
                raise
            sleep(pause_s * 2 ** k)


def save_hourly(dest: Path, rows: Dict[int, float], complete: bool, header: str = "hour_ms,close") -> Tuple[bool, str]:
    """Add {hour start ms: close} to the two-column file, oldest first: the hours already there stay, so a file never
    shrinks (a later start month, or a fetch that broke off). Returns (complete, the line to print)."""
    until = time.strftime("%Y-%m-%d %H:00 UTC", time.gmtime(max(rows) / 1000)) if rows else "nothing"
    if rows:
        old = dest.read_text(encoding="utf-8").splitlines()[1:] if dest.exists() else []
        merged = {int(t): float(v) for t, v in (x.split(",") for x in old if x)} | rows
        dest.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(dest, header + "\n" + "".join(f"{t},{v}\n" for t, v in sorted(merged.items())))
    if complete and rows:
        return True, f"{dest.stem}: {len(rows)} hours saved in {dest.parent}, up to {until}"
    return False, f"{dest.stem}: INCOMPLETE, the site stopped answering; got hours up to {until}  <-- start again"


def coinbase(opener: Callable[[str], Any], start_ms: int, end_ms: int, pause_s: float = 0.4,
             sleep=time.sleep) -> Tuple[Dict[int, float], bool]:
    """Coinbase's BTC-USD hourly closes from start_ms on, 300 hours a request: ({hour ms: close}, all came).
    An hour that had not ended five minutes before end_ms is left out: it is still forming, or Coinbase may still
    change it (B56; the bot waits as long, live_inputs.CB_SETTLE_S)."""
    rows: Dict[int, float] = {}
    done = lambda ok: ({t: v for t, v in rows.items() if t + 3_900_000 <= end_ms}, ok)  # noqa: E731
    iso = lambda ms: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))  # noqa: E731
    for t in range(start_ms, end_ms, 300 * 3_600_000):
        try:
            got = _json(opener, CB_URL.format(iso(t), iso(min(t + 299 * 3_600_000, end_ms))), sleep=sleep)
            rows.update({int(c[0]) * 1000: float(c[4]) for c in got})   # [time s, low, high, open, close, vol]
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return done(False)
        sleep(pause_s)
    return done(True)


def stablecoin_rows(got) -> Dict[int, float]:
    return {int(r["date"]) * 1000: float(r["totalCirculatingUSD"]["peggedUSD"]) for r in got
            if (r.get("totalCirculatingUSD") or {}).get("peggedUSD") is not None}


def save_b49(dest: Path, column: str, rows: Dict[int, float], complete: bool, upper: float) -> Tuple[bool, str]:
    from tools.extra_inputs import DAY
    from tools.refresh_daily import keep_b49

    fetched = int(time.time() * 1000)
    today = fetched // DAY * DAY
    said = keep_b49(dest, column, rows, 0, today, upper, fetched)
    return complete and bool(rows), f"{dest.stem}: {said}" + ("" if complete else " (incomplete response)")


def bybit_rows(got) -> Dict[int, float]:
    return {int(r["timestamp"]): float(r["buyRatio"]) for r in got["result"].get("list") or []}


def stablecoin(opener: Callable[[str], Any], cid: int, sleep=time.sleep) -> Tuple[Dict[int, float], bool]:
    """One stablecoin's circulating supply in dollars per day: ({day ms: usd}, it came)."""
    try:
        got = _json(opener, LLAMA_URL.format(cid), sleep=sleep)
        return stablecoin_rows(got), True
    except (OSError, ValueError, KeyError, TypeError):
        return {}, False


def bybit_ratio(opener: Callable[[str], Any], symbol: str, start_ms: int, end_ms: int, pause_s: float = 0.2,
                sleep=time.sleep) -> Tuple[Optional[Dict[int, float]], bool]:
    """Bybit's share of accounts long, one row a day: ({day ms: buy share}, all came); None when Bybit does not
    list the coin."""
    rows: Dict[int, float] = {}
    for t in range(start_ms, end_ms, BYBIT_DAYS * 86_400_000):
        try:
            got = _json(opener, BYBIT_URL.format(symbol, t, min(t + BYBIT_DAYS * 86_400_000, end_ms)), sleep=sleep)
            if got.get("retCode") != 0:   # e.g. 10001, a symbol Bybit does not have
                return (None, True) if not rows else (rows, False)
            rows.update(bybit_rows(got))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return rows, False
        sleep(pause_s)
    return rows, True


def dvol(opener: Callable[[str], Any], start_ms: int, end_ms: int, pause_s: float = 0.4,
         sleep=time.sleep) -> Tuple[Dict[int, float], bool]:
    """Deribit's BTC DVOL hourly closes since start_ms, newest first a thousand at a time: ({hour ms: close}, all came)."""
    rows: Dict[int, float] = {}
    while end_ms > start_ms:
        try:
            res = _json(opener, DVOL_URL.format(start_ms, end_ms), sleep=sleep)["result"]
            rows.update({int(d[0]): float(d[4]) for d in res.get("data") or []})   # [time ms, open, high, low, close]
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return rows, False
        if not res.get("continuation") or not res.get("data"):
            break
        end_ms = int(res["continuation"])
        sleep(pause_s)
    return rows, True


def okx_listing(opener: Callable[[str], Any], module: str, families: List[str], start: str, end: str,
                pause: float = 1.1, tries: int = 4) -> Tuple[List[Tuple[str, str, str]], List[str]]:
    """(coin family, file name, url) of every monthly file OKX lists for these perpetuals from month start to end,
    and why each list request that kept failing failed. Months before OKX's data starts simply come back empty.
    Batch requests to avoid listing and rate limits, with a longer wait before retrying a refused request."""
    def ms(month: str) -> int:
        y, m = map(int, month.split("-"))
        return calendar.timegm((y, m, 1, 0, 0, 0)) * 1000
    span, found, failed = list(months(start, end)), [], []
    for i in range(0, len(span), 10):
        for j in range(0, len(families), 5):
            url = (f"{OKX_URL}?module={module}&instType=SWAP&instFamilyList={','.join(families[j:j + 5])}"
                   f"&dateAggrType=monthly&begin={ms(span[i])}&end={ms(span[i:i + 10][-1])}")
            for n in range(tries):
                time.sleep(pause * (1 + 3 * n))
                try:
                    try:
                        with opener(url) as r:
                            reply = json.load(r)
                    except urllib.error.HTTPError as e:   # OKX explains a refusal in the body
                        reply = json.load(e)
                    if reply.get("code") != "0":
                        raise ValueError(f"code {reply.get('code')} {reply.get('msg')}".strip())
                    for d in reply["data"][0]["details"]:
                        for f in d["groupDetails"]:
                            u = urllib.parse.urlsplit(f["url"])
                            name = u.path.rsplit("/", 1)[-1]
                            # the reply names the files: take only OKX's own https links to a plainly named zip
                            if (u.scheme == "https" and (u.hostname or "").endswith(".okx.com") and name.endswith(".zip")
                                    and d["instFamily"] in families and name.startswith(d["instFamily"])):
                                found.append((d["instFamily"], name, f["url"]))
                    break
                except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                    why = f"{type(e).__name__}: {e}"
            else:
                failed.append(why)
    return found, failed


def _number(s: str) -> float:
    try:
        return float(s)
    except ValueError:   # OKX writes None where it has no value
        return float("nan")


def _okx_candles(files: List[Path]) -> Iterator[tuple]:
    """(open time ms, open, high, low, close, vol, vol_ccy, vol_quote) of OKX's 1m files, oldest first."""
    for f in files:
        try:
            with zipfile.ZipFile(f) as z, z.open(z.namelist()[0]) as fh:
                rows = csv.reader(io.TextIOWrapper(fh, encoding="utf-8"))
                head = next(rows)
                at = [head.index(k) for k in OKX_COLUMNS]   # the header names the columns
                bars = sorted((int(r[at[0]]), *(_number(r[i]) for i in at[1:])) for r in rows if r)
        except (zipfile.BadZipFile, OSError, ValueError, IndexError, StopIteration, UnicodeDecodeError) as e:
            print(f"\n  SKIPPED, unreadable: {f.name} ({type(e).__name__})", flush=True)
            continue
        yield from bars


def _bigger(bars: Iterator[tuple], size: int, src: int, shift: int) -> Iterator[tuple]:
    """Merge candles of src ms into candles of size ms that open on UTC multiples of size (+shift). The last one
    is left out while its time is not over yet in the data, and so is the first when the data starts inside it."""
    cur, last, whole = None, 0, False
    for b in bars:
        start, last = (b[0] - shift) // size * size + shift, b[0]
        if cur is None or cur[0] != start:
            if cur and whole:
                yield tuple(cur)
            whole = cur is not None or b[0] == start
            cur = [start, *b[1:]]
        else:
            cur[2], cur[3], cur[4] = max(cur[2], b[2]), min(cur[3], b[3]), b[4]
            cur[5], cur[6], cur[7] = cur[5] + b[5], cur[6] + b[6], cur[7] + b[7]
    if cur and whole and last + src >= cur[0] + size:
        yield tuple(cur)


def _saved(bars: Iterator[tuple], folder: Path, inst: str, bar: str) -> Iterator[tuple]:
    """Pass the candles on while writing them into folder, one zip per UTC month of their opening time."""
    def write(month: str, lines: List[str]) -> None:
        stem = f"{inst}-candlesticks-{bar}-{month}"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / (stem + ".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(stem + ".csv", "instrument_name,open,high,low,close,vol,vol_ccy,vol_quote,open_time,confirm\n"
                       + "".join(lines))
        durable_replace(tmp, folder / (stem + ".zip"))
    month, lines = "", []
    for b in bars:
        m = time.strftime("%Y-%m", time.gmtime(b[0] / 1000))
        if m != month:
            if lines:
                write(month, lines)
            month, lines = m, []
        ohlc, vols = ",".join(repr(v) for v in b[1:5]), ",".join("None" if v != v else repr(v) for v in b[5:8])
        lines.append(f"{inst},{ohlc},{vols},{b[0]},1\n")
        yield b
    if lines:
        write(month, lines)


def okx_resample(folder: Path, inst: str) -> int:
    """Build OKX_BARS from the 1m zips in folder/1m into folder/<bar>/. Returns the number of 1m files read; 0 =
    nothing to do, the built candles are as new as the 1m files."""
    files, done = sorted((folder / "1m").glob("*.zip")), folder / "built.txt"   # written last: a stopped run starts over
    if not files or (done.exists() and max(f.stat().st_mtime for f in files) <= done.stat().st_mtime):
        return 0
    stream, src = _okx_candles(files), M1
    for bar, size, shift in OKX_BARS:   # one pass: every size feeds the next, a month in memory at most
        stream, src = _saved(_bigger(stream, size, src, shift), folder / bar, inst, bar), size
    for _ in stream:
        pass
    atomic_write(done, f"{', '.join(b[0] for b in OKX_BARS)} built from {len(files)} 1m files\n")
    return len(files)


class Progress:
    """State/download.json for the dashboard: what is downloaded and how many files of all are done, written
    atomically at most every 2 s and at the end. path None: another download owns the file, nothing is written."""

    def __init__(self, path: Optional[Path]):
        self.path, self.last = path, 0.0
        self.st: Dict[str, Any] = {"pid": os.getpid(), "state": "running", "started_ms": int(time.time() * 1000),
                                   "what": "", "label": "", "done": 0, "total": 0}

    def write(self, force: bool = False, **kw: Any) -> None:
        self.st.update(kw)
        if self.path is None or not (force or time.time() - self.last >= 2):
            return
        self.last = time.time()
        try:
            atomic_write(self.path, json.dumps({**self.st, "updated_ms": int(time.time() * 1000)}))
        except OSError:
            pass   # the page shows the one before


class _Tee:
    """What the download prints, also into its console log (a percentage rewritten on one line: a line each)."""

    def __init__(self, out: Any, log: Any):
        self.out, self.log = out, log

    def write(self, s: str) -> int:
        self.out.write(s)
        self.log.write(s.replace("\r", "\n"))
        return len(s)

    def flush(self) -> None:
        self.out.flush()
        self.log.flush()


PROGRESS = Progress(None)


def survivors(opener: Callable[[str], Any], a: argparse.Namespace, candles: Path, end: str, fetch,
              count: Dict[str, int]) -> bool:
    """The --survivors part of a run; False only when the disk filled up meanwhile. A list that cannot be read
    or too little room for the whole estimate downloads nothing and says why (the run counts it as failed)."""
    PROGRESS.write(force=True, label="B156: Binance's archive")
    stop_at = time.monotonic() + a.max_minutes * 60 if a.max_minutes > 0 else None   # the whole step, list included
    candles.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(candles).free < a.keep_free_gb * 1e9:   # under the reserve already: no list of ~700 coins
        print(f"B156: NOT downloaded and not listed: C: has {shutil.disk_usage(candles).free / 1e9:.0f} GB free, under "
              f"the {a.keep_free_gb:.0f} GB that stays free. The replay keeps the coins it has.", flush=True)
        count["failed"] += 1
        return True
    try:
        named = listings(opener, folder=candles)   # the dates of every perpetual Binance's list names, saved
    except Exception as e:  # noqa: BLE001  the coins still come; none gets dates from its candles then
        named = None
        print(f"B156: Binance's list could not be read ({type(e).__name__}); no dates from candles this run.", flush=True)
    try:
        plan = survivors_plan(opener, candles, Path(a.funding_out), a.start, end, stop_at=stop_at)
    except Exception as e:  # noqa: BLE001  the archive's list: try again next run
        print(f"B156: Binance's archive list could not be read ({type(e).__name__}: {e})  <-- restart to retry", flush=True)
        count["failed"] += 1
        return True
    free = shutil.disk_usage(candles).free
    print(f"B156: {len(plan['coins'])} USDT perpetuals in Binance's archive; {len(plan['files'])} files to fetch, about "
          f"{plan['bytes'] / 1e9:.1f} GB; {free / 1e9:.0f} GB free, at least {a.keep_free_gb:.0f} GB stays free.",
          flush=True)
    if free - plan["bytes"] < a.keep_free_gb * 1e9:
        print(f"B156: NOT downloaded: it needs about {(plan['bytes'] + a.keep_free_gb * 1e9 - free) / 1e9:.0f} GB more "
              "free space. The replay keeps the coins it has.", flush=True)
        count["failed"] += 1
        return True
    if plan["cut"]:   # the list itself took the time: nothing is fetched on a half list
        print(f"B311: the {a.max_minutes:g} minute cap was reached while the archive was listed "
              f"({len(plan['coins'])} coins listed); nothing fetched this run, the next run lists again.", flush=True)
        count["failed"] += 1
        return True
    PROGRESS.write(total=PROGRESS.st["total"] + len(plan["files"]))
    late = count["late"]
    if plan["files"] and not fetch("B156 archive", plan["files"], stop_at=stop_at):
        return False
    if count["late"] > late:   # checked before and while each file comes
        print(f"B311: the {a.max_minutes:g} minute cap is reached: {count['late'] - late} of {len(plan['files'])} "
              "files wait for the next run; every file here is whole.", flush=True)
        count["failed"] += 1   # not whole yet: the round says so and goes on
        return True
    if named is not None:
        dated = archive_dates(candles, plan["coins"])
        if dated:
            atomic_write(candles / bc.LISTINGS, json.dumps({**bc.listed(candles), **dated}))
            print(f"B156: listing and delisting dates from their own candles for {len(dated)} coins Binance's list "
                  "no longer names.", flush=True)
    return True


def main(argv=None, opener: Callable[[str], Any] = http_open) -> int:
    """The download, with its lock, status file and console log for the dashboard."""
    global PROGRESS
    root = Path(STATUS_ROOT)
    lock = runlock.acquire(root / "state" / "download.lock", attempts=5)   # the page probes it for a moment only
    PROGRESS = Progress(root / "state" / "download.json" if lock is not None else None)
    out, log, code = sys.stdout, None, 3
    if lock is not None:
        (root / "logs").mkdir(parents=True, exist_ok=True)
        log = open(root / "logs" / "download_console.log", "w", encoding="utf-8")   # this run's lines only
        sys.stdout = _Tee(out, log)
    PROGRESS.write(force=True)
    try:
        code = _main(argv, opener)
        return code
    finally:
        sys.stdout = out
        if log is not None:
            log.close()
        PROGRESS.write(force=True, state={0: "done", 1: "failed", 2: "disk full"}.get(code, "stopped"), exit=code,
                       finished_ms=int(time.time() * 1000))
        runlock.release(lock)


def _main(argv=None, opener: Callable[[str], Any] = http_open) -> int:
    ap = argparse.ArgumentParser(description="Download Binance's public monthly market data (read-only).")
    ap.add_argument("--symbols", default=",".join(SYMBOLS), help="comma list of Binance symbols, e.g. BTCUSDT,ETHUSDT")
    ap.add_argument("--market", choices=tuple(MARKETS), default="um", help="um = USDT perpetual futures (default), spot")
    ap.add_argument("--interval", default="1m,5m,15m,1h,4h,1d,1w", help="comma list out of: " + " ".join(INTERVALS))
    ap.add_argument("--start", default="2020-01", help="first month of the candles, YYYY-MM")
    ap.add_argument("--trades-start", default="", help="also download every single trade (aggTrades) from this month "
                                                       "on, YYYY-MM; about 5 GB per month for the default coins")
    ap.add_argument("--end", default="", help="last month, YYYY-MM (default: the last full month; with --daily the running one)")
    ap.add_argument("--daily", action="store_true", help="B170b: daily candle files for each month without a month file, "
                                                          "up to yesterday (UTC); a month file deletes its daily files")
    ap.add_argument("--keep-free-gb", type=float, default=5.0, help="stop before the disk has less than this free")
    # Downloads are uncapped unless a bandwidth limit is configured.
    ap.add_argument("--limit-mb-s", type=float, default=0.0, help="top download speed in MB per second, 0 = no limit")
    ap.add_argument("--out", default=str(ROOT / "data" / "binance"))
    ap.add_argument("--candles-out", default="", help="put the candle files straight into this folder as <symbol>/<interval>/ "
                                                       "(the layout of data/klines) instead of --out/<market>/")
    ap.add_argument("--funding", action="store_true", help="also download the funding rates (futures): one file per coin and "
                                                         "month from --start on, into --funding-out")
    ap.add_argument("--funding-out", default=str(ROOT / "data" / "fundingRate"))
    ap.add_argument("--metrics", action="store_true",
                    help="also download open interest and long/short ratios (futures metrics): one small file per coin "
                         "and day from --start on, into --metrics-out, where the trainer reads them")
    ap.add_argument("--metrics-out", default=str(ROOT / "data" / "metrics"))
    ap.add_argument("--workers", type=int, default=12, help="files downloaded at the same time")
    ap.add_argument("--fear-greed", action="store_true", help="also fetch the crypto Fear & Greed index into --macro-out")
    ap.add_argument("--macro-out", default=str(ROOT / "data" / "macro"))
    ap.add_argument("--premium", action="store_true", help="also download Binance's premium index (1m) into --premium-out")
    ap.add_argument("--premium-out", default=str(ROOT / "data" / "premium"))
    ap.add_argument("--book", action="store_true", help="also download Binance's order book depth (bookDepth, from "
                    "2023, one file per coin and day, about 9 GB for 15 coins) into --book-out")
    ap.add_argument("--book-out", default=str(ROOT / "data" / "bookDepth"))
    ap.add_argument("--coinbase", action="store_true", help="also fetch Coinbase's BTC-USD hourly closes into --macro-out")
    ap.add_argument("--dvol", action="store_true", help="also fetch Deribit's BTC DVOL (hourly) into --macro-out")
    ap.add_argument("--stablecoins", action="store_true", help="also fetch USDT and USDC in circulation (daily, "
                                                               "DefiLlama) into --macro-out (B49)")
    ap.add_argument("--bybit", action="store_true", help="also fetch Bybit's share of accounts long per coin (daily) "
                                                         "into --bybit-out (B49)")
    ap.add_argument("--bybit-out", default=str(ROOT / "data" / "bybit"))
    ap.add_argument("--okx", action="store_true", help="also download OKX's own 1m candles and funding rates of the "
                                                       "same coins' perpetuals from --start on, into --okx-out")
    ap.add_argument("--okx-out", default=str(ROOT / "data" / "okx"))
    ap.add_argument("--max-minutes", type=float, default=0.0, help="B311: --survivors stops starting new archive files "
                    "after this many minutes (0 = no cap); what came is kept and the next run goes on. B339: the same "
                    "cap for the per-coin files (the round's metrics back-fill); a file left for later makes the exit 1")
    ap.add_argument("--survivors", action="store_true", help="B156: every USDT perpetual in Binance's archive, also the "
                    "delisted ones, with its 1m/4h/1d candles and funding into --candles-out and --funding-out")
    a = ap.parse_args(argv)
    symbols = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    intervals = [i.strip() for i in a.interval.split(",") if i.strip()]
    bad = [i for i in intervals if i not in INTERVALS]
    if bad:
        ap.error(f"unknown interval {bad[0]}; choose from {' '.join(INTERVALS)}")
    today = time.strftime("%Y-%m-%d", time.gmtime())
    end, out = a.end or (today[:7] if a.daily else last_full_month()), Path(a.out)
    if (a.metrics or a.funding) and a.market != "um":
        ap.error("--metrics and --funding exist for the futures market (um) only")
    # per kind: its file periods and the folder a coin's files go to
    candles = Path(a.candles_out) if a.candles_out else out / a.market
    kinds = [(iv, list(months(a.start, end)), lambda sym, iv=iv: candles / sym / iv) for iv in intervals]
    if a.trades_start:
        kinds.append((TRADES, list(months(a.trades_start, end)), lambda sym: out / a.market / sym / TRADES))
    if a.metrics:
        kinds.append((METRICS, [d for d in days(a.start, end) if d < today], lambda sym: Path(a.metrics_out) / sym))
    if a.funding:
        kinds.append((FUNDING, list(months(a.start, end)), lambda sym: Path(a.funding_out) / sym))
    if a.book:
        kinds.append((BOOK, list(days(max(a.start, BOOK_FROM), end)), lambda sym: Path(a.book_out) / sym))
    if a.premium:
        kinds.append((PREMIUM, list(months(a.start, end)), lambda sym: Path(a.premium_out) / sym / "1m"))
    count = {"have": 0, "ok": 0, "missing": 0, "failed": 0, "late": 0}
    stop_at = time.monotonic() + a.max_minutes * 60 if a.max_minutes > 0 and kinds else None   # per-coin files
    extras = [n for n, on in (("Coinbase", a.coinbase), ("DVOL", a.dvol), ("stablecoins", a.stablecoins),
                              ("Bybit ratio", a.bybit), ("Fear & Greed", a.fear_greed), ("OKX", a.okx)) if on]
    what = [f"{', '.join(k for k, _, _ in kinds)} of {len(symbols)} coin{'s' * (len(symbols) != 1)}"] if kinds else []
    PROGRESS.write(force=True, what="; ".join(what + ([", ".join(extras)] if extras else [])),
                   total=len(symbols) * sum(len(p) for _k, p, _f in kinds))
    for flag, name, fn, first in ((a.coinbase, "COINBASE_BTCUSD", coinbase, "2020-01"), (a.dvol, "DVOL_BTC", dvol, "2021-01")):
        if flag:
            PROGRESS.write(force=True, label=name)
            rows, done = fn(opener, calendar.timegm(time.strptime(max(a.start, first), "%Y-%m")) * 1000, int(time.time() * 1000))
            ok, said = save_hourly(Path(a.macro_out) / f"{name}.csv", rows, done)
            count["failed"] += not ok
            print(said, flush=True)
    if a.stablecoins:
        for name, cid in STABLES.items():
            rows, done = stablecoin(opener, cid)
            ok, said = save_b49(Path(a.macro_out) / f"STABLE_{name}.csv", "supply_usd", rows, done, float("inf"))
            count["failed"] += not ok
            print(said, flush=True)
    if a.bybit:
        for sym in symbols:
            rows, done = bybit_ratio(opener, sym, calendar.timegm(time.strptime(a.start, "%Y-%m")) * 1000,
                                     int(time.time() * 1000))
            if rows is None:
                print(f"{sym}: Bybit does not list it; passed over", flush=True)
                continue
            ok, said = save_b49(Path(a.bybit_out) / f"{sym}_ratio_1d.csv", "buy_ratio", rows, done, 1)
            count["failed"] += not ok
            print(said, flush=True)
    if a.fear_greed:
        n = fear_greed(opener, Path(a.macro_out) / "FEARGREED.csv")
        count["failed"] += not n
        print(f"Fear & Greed Index: saved {n} days to {a.macro_out}" if n else
              "Fear & Greed Index: the source returned no usable response  <-- restart to retry", flush=True)
    if kinds:
        print(f"{len(symbols)} markets, {', '.join(k for k, _, _ in kinds)}, through {end} -> {out}"
              + (f" and {a.metrics_out}" if a.metrics else ""))
    # many small files at once; one at a time when the speed is capped, or the cap would count per file
    width = 1 if a.limit_mb_s > 0 else max(1, a.workers)
    with ThreadPoolExecutor(max_workers=width) as pool:
        def fetch(label: str, targets: List[Tuple[str, Path]], checksum: bool = True, stop_at=None) -> bool:
            """One folder's files with its own percentage line. False = stopped because the disk would get full.
            at most QUEUED x the workers' files are handed to the pool at a time. Once one comes back late, or
            the cap has passed (looked at before each hand-out and as each file comes back), no file is handed out any
            more; each one left counts as download() would have answered it: have when it is here, else late."""
            got, shown, total, todo, running = dict.fromkeys(count, 0), -1, len(targets), iter(targets), set()
            n, capped = 0, False

            def tally(r: str) -> None:
                nonlocal n, shown
                n += 1
                r = "failed" if r == "wrong_checksum" else r
                got[r] += 1
                count[r] += 1
                PROGRESS.write(done=PROGRESS.st["done"] + 1, label=label)
                if n * 100 // total != shown:   # the folder's progress, rewritten on one line
                    shown = n * 100 // total
                    print(f"\r{label}: {shown:3d}% ({n} of {total})", end="", flush=True)
            while True:
                while len(running) < QUEUED * width and (nxt := next(todo, None)) is not None:
                    if capped or (capped := past(stop_at)):   # the cap is reached; no new file starts
                        tally("have" if nxt[1].exists() else "late")
                        continue
                    running.add(pool.submit(download, opener, nxt[0], nxt[1], a.keep_free_gb, a.limit_mb_s,
                                            checksum=checksum, stop_at=stop_at))
                if not running:
                    break
                ready, running = wait(running, return_when=FIRST_COMPLETED)
                for job in ready:
                    r = job.result()
                    if r == "full":
                        for j in running:
                            j.cancel()
                        print(f"\nStopped at {label}: free disk space would fall below {a.keep_free_gb:.0f} GB. "
                              "Free up space and restart to resume.")
                        return False
                    capped = capped or r == "late" or past(stop_at)   # as each file comes back too
                    tally(r)
            print(f"\r{label}: 100% - {got['ok']} new, {got['have']} already present, {got['missing']} unavailable from "
                  f"the exchange, {got['failed']} failed" + (f", {got['late']} deferred to the next run" * bool(got["late"]))
                  + ("  <-- restart to retry those files" * bool(got["failed"])),
                  flush=True)
            return True

        for sym in symbols:
            for kind, periods, folder in kinds:
                urls = [file_url(a.market, sym, kind, p) for p in periods]
                if not fetch(f"{sym} {kind}", [(u, folder(sym) / u.rsplit("/", 1)[1]) for u in urls], stop_at=stop_at):
                    return 2
                if a.daily and kind in intervals:   # after the month files, so a month file that came wins
                    targets = [t for p in periods for t in daily_targets(folder(sym), a.market, sym, kind, p, today)]
                    PROGRESS.write(total=PROGRESS.st["total"] + len(targets))
                    if targets and not fetch(f"{sym} {kind} daily", targets):
                        return 2
                if a.daily and kind == FUNDING:   # the running month's funding, until its month file comes
                    for p in periods:
                        got = provisional_funding(opener, folder(sym), sym, p, int(time.time() * 1000))
                        count[got] += 1
                        print(f"{sym} funding {p}: " + {"have": "month file", "ok": "provisional history",
                                                         "failed": "history FAILED  <-- restart to retry"}[got], flush=True)
        if a.okx:
            families = [s[:-4] + "-USDT" for s in symbols if s.endswith("USDT")]   # BTCUSDT -> BTC-USDT
            print(f"OKX: 1-minute candles and funding for {len(families)} markets -> {a.okx_out}", flush=True)
            for kind, module in OKX_KINDS.items():
                print(f"OKX {kind}: listing files (about 90 seconds) ...", flush=True)
                found, bad = okx_listing(opener, module, families, a.start, end)
                count["failed"] += len(bad)
                if bad:
                    print(f"OKX {kind}: {len(bad)} attempts to list OKX files failed ({bad[-1]})"
                          "  <-- restart to retry", flush=True)
                for fam in families:
                    folder = Path(a.okx_out) / kind / fam
                    sub = "1m" if kind == "candlesticks" else ""   # OKX publishes 1m only; the rest is built below
                    targets = [(u, folder / sub / name) for f, name, u in found if f == fam]
                    PROGRESS.write(total=PROGRESS.st["total"] + len(targets))
                    if not targets:
                        print(f"OKX {fam} {kind}: OKX listed no files", flush=True)
                    elif not fetch(f"OKX {fam} {kind}", targets, checksum=False):
                        return 2
                    if sub and any((folder / sub).glob("*.zip")):
                        print(f"OKX {fam}: {', '.join(b[0] for b in OKX_BARS)} from 1-minute candles ...", end="", flush=True)
                        n = okx_resample(folder, fam + "-SWAP")
                        print(f" complete, {n} months downloaded" if n else " already present", flush=True)
        if a.survivors and not survivors(opener, a, candles, end, fetch, count):
            return 2
    out = Path(a.candles_out) if a.candles_out else out
    size = sum(f.stat().st_size for f in out.rglob("*.zip")) / 1e9 if out.exists() else 0.0
    print(f"\nDone: {count['ok']} new, {count['have']} already present, {count['missing']} unavailable, "
          f"{count['failed']} failed. Folder: {out} ({size:.1f} GB)")
    return 1 if count["failed"] or count["late"] else 0   # a file left for the next run is not whole yet


if __name__ == "__main__":
    sys.exit(main())
