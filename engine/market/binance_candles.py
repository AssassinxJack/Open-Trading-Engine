"""Read the candle zips that tools/download_binance.py saved, as the candles the bot and the backtest use
(ts in milliseconds, o, h, l, c, vol), plus n (number of trades) and tb (taker buy volume) for the model's
buy-pressure inputs. Read-only, no network.
a coin is read only while Binance traded it (listings.json beside the coin folders, from Binance's own list).
Outside that the month files can hold flat, empty candles, also of an older coin with the same name (LIT, PUMP).
the daily files (download_binance --daily) are read only in a process with DAILY=1 in its environment (the
current-month append, tools/outcomes.append_current, and B312's round replay), and only for a month that has no month
file yet: a whole month always wins. B312: a month's days count from day 1 on and stop at the first day without its 1m,
4h and 1d files (late or 404 at Binance): the days after it wait, so the candles never have a hole. Every other reader
sees the month files alone, as before.
a load that reaches a delisting already past ends at the coin's last traded minute (volume above 0) and comes back
as Delisted: a trade still open there settles at that last real price (backtest._replay_exit names it "delisted").
"""
from __future__ import annotations

import calendar
import hashlib
import io
import json
import os
import re
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

MONTH_MS = 32 * 86_400_000   # a month file never reaches further than this from its first millisecond
LISTINGS = "listings.json"   # {symbol: [listed ms, delivery ms]} (tools/download_binance.listings)
DAILY, DAY_MS = "DAILY", 86_400_000   # the environment switch that adds the daily files (module text)
DAY_BARS = ("1m", "4h", "1d")   # a day is read only when all three of its files are here


def listed(folder: Path) -> Dict[str, List[int]]:
    """The saved listing and delivery dates; none without the file."""
    try:
        got = json.loads((Path(folder) / LISTINGS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


class Delisted(list):
    """A coin's candles up to its delisting, ending at its last traded minute."""
    delisted = True


def universe(listed: Dict[str, List[int]], month: str) -> List[str]:
    """The symbols Binance listed at some time in the month "YYYY-MM": listed before its end, delisted after its
    start (listings.json's dates); never one before its listing or after its delisting."""
    y, m = map(int, month.split("-"))
    lo, hi = month_ms(month), month_ms(f"{y + m // 12}-{m % 12 + 1:02d}")
    return sorted(s for s, (on, off) in listed.items() if on < hi and off > lo)


def window(folder: Path, symbol: str) -> Tuple[int, int]:
    """[from, to) ms in which Binance traded the symbol; everything when it is not known."""
    on, off = listed(folder).get(symbol) or (0, 10 ** 15)
    return on, off


def month_ms(month: str) -> int:
    y, m = map(int, month.split("-"))
    return calendar.timegm((y, m, 1, 0, 0, 0)) * 1000


def files(folder: Path, symbol: str, interval: str) -> List[Tuple[int, Path]]:
    """(first millisecond of its month, zip) for every downloaded month of one coin, oldest first. Works on the
    downloader's folder and on a copy of the site's klines folder; checksum files are passed over, and daily files too
    unless DAILY=1: then also (first millisecond of its day, zip) for each day of a month without a month file."""
    found = [(re.search(r"-(\d{4}-\d{2})\.zip$", f.name), f)
             for f in (Path(folder) / symbol / interval).glob(f"{symbol}-{interval}-*.zip")]
    out = sorted((month_ms(m.group(1)), f) for m, f in found if m)
    if os.environ.get(DAILY) == "1":
        whole = {start for start, _ in out}
        days = ((re.search(r"-(\d{4}-\d{2})-(\d{2})\.zip$", f.name), f) for _, f in found)
        days = sorted((month_ms(m.group(1)) + (int(m.group(2)) - 1) * DAY_MS, month_ms(m.group(1)), m.group(0)[1:], f)
                      for m, f in days if m and month_ms(m.group(1)) not in whole)
        due, now = {}, time.time() * 1000   # per month the day it needs next: from day 1 on, each finished
        for start, lo, name, f in days:     # (UTC) and with its 1m, 4h and 1d, never a hole
            if due.get(lo, lo) == start and start + DAY_MS <= now and all((Path(folder) / symbol / iv / f"{symbol}-{iv}-{name}").exists()
                                                for iv in DAY_BARS):
                due[lo] = start + DAY_MS
                out.append((start, f))
        out.sort()
    return out


KEEP = 0      # how many parsed files a replay of month after month keeps, by content: fit_history sets it in its own worker
_KEPT: Dict[str, List[Dict[str, Any]]] = {}


def read_zip(path: Path) -> List[Dict[str, Any]]:
    """_read_zip, or with KEEP the same candles again when the bytes are the same. Their dicts are shared: read only."""
    if not KEEP:
        return _read_zip(path)
    try:
        raw = path.read() if hasattr(path, "read") else path.read_bytes()
    except OSError:
        return _read_zip(path)
    sha = hashlib.sha256(raw).hexdigest()
    rows = _KEPT.pop(sha, None)
    if rows is None:
        stream = io.BytesIO(raw)
        stream.name = path.name
        rows = _read_zip(stream)
    _KEPT[sha] = rows   # the newest last
    while len(_KEPT) > KEEP:
        del _KEPT[next(iter(_KEPT))]
    return list(rows)


def _read_zip(path: Path) -> List[Dict[str, Any]]:
    """A file that is damaged or only half downloaded (files copied by hand are not checksum-checked) is reported
    and skipped: one bad month must not stop a run of hours."""
    out = []
    try:
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as fh:
            for line in io.TextIOWrapper(fh, encoding="utf-8"):
                f = line.split(",")
                if not f[0].isdigit():   # futures files start with a header row
                    continue
                ts = int(f[0])
                b = {"ts": ts // 1000 if ts > 10 ** 14 else ts,   # spot files from 2025 on are in microseconds
                     "o": float(f[1]), "h": float(f[2]), "l": float(f[3]), "c": float(f[4]), "vol": float(f[5])}
                if len(f) > 9:   # number of trades and taker buy volume: the model's buy-pressure inputs
                    b["n"], b["tb"] = float(f[8]), float(f[9])
                out.append(b)
    except (zipfile.BadZipFile, OSError, ValueError, IndexError) as e:
        print(f"  SKIPPED, corrupt or incomplete: {path.name} ({type(e).__name__})", flush=True)
        return []
    return out


def load(folder: Path, symbol: str, interval: str, lo_ms: int, hi_ms: int) -> List[Dict[str, Any]]:
    """Candles with lo_ms <= ts < hi_ms, oldest first; only the month files that can hold them are opened.
    and only inside the symbol's window. B156: up to a delisting already past, they end at the last traded
    minute (the flat, empty candles after it go) and come back as Delisted."""
    on, off = window(folder, symbol)
    ended = hi_ms >= off <= time.time() * 1000
    lo_ms, hi_ms = max(lo_ms, on), min(hi_ms, off)
    out: List[Dict[str, Any]] = []
    for start, f in files(folder, symbol, interval):
        if start < hi_ms and start + MONTH_MS > lo_ms:
            out += [b for b in read_zip(f) if lo_ms <= b["ts"] < hi_ms]
    if ended:
        while out and not out[-1]["vol"] > 0:
            out.pop()
        return Delisted(out)
    return out
