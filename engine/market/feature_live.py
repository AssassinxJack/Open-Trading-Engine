"""What features.live() needs now. Only sources that simply answer: no login, no key, no robot check, no payment.

    fetch_top(symbols, h)       from h - 17 minutes: the large accounts' two ratios, one request a second
    refresh()                   at h - 10 minutes: the market-wide feeds that are due (python -B -m engine.market.feature_live); every feed's
                                `delay` in features.py is made for that moment
    ahead = before_hour(symbols, h, hours)     at h - 2.5 minutes: order books, open interest, account ratio, funding, and all tables up to h - 1 hour
    after_hour(ahead)           8 seconds after the hour: only the candle and the premium of the hour that ended, then the tables of h

Day series go into the store itself through market_wide's own jobs, which only add. What only exists for Demo (hours after the archive's end, the
week's calendar, the desk's own files) goes to Market-Data/_live in the same shape; features.Source puts it behind the store and into its holes.
Every live row keeps `seen_ms`, when we first had it; a row that came later than its rule says counts from then on. Each feed of a coin goes
on from its own last row, so one that failed is asked again. A source that fails is named in _live/state.json; its feed grows stale by itself.
"""
from __future__ import annotations

import csv
import datetime as dt
import html
import json
import math
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from engine.core import runlock
from engine.core.state import atomic_write, durable_replace
from engine.market import feature_hours as fh
from engine.market import market_store as store
from engine.market import market_wide as wide
from engine.market import source_links
from engine.market.features import LIVE, Ahead, Source
from engine.market.live_inputs import API, BINANCE_SHARE as OURS, BOOK_LEVELS, Share, imbalance
from engine.market.refresh_daily import FARSIDE, farside_rows

M1, HOUR, DAY = 60_000, 3_600_000, 86_400_000
NEW_YORK = ZoneInfo("America/New_York")
BOOK_COINS = ("AVAX", "BCH", "BTC", "DOGE", "ENA", "ETH", "HYPE", "INJ", "LINK", "NEAR", "SOL", "SUI", "TAO", "XRP", "ZEC")   # the coins with a book in training
now_ms = lambda: int(time.time() * 1000)   # noqa: E731
LIVE_FILES = threading.Lock()


def _aside(path: Path, before: Any) -> None:
    with LIVE_FILES:
        try:
            now = path.stat()
            if (now.st_ino, now.st_mtime_ns, now.st_size) != (before.st_ino, before.st_mtime_ns, before.st_size):
                return
            bad = path.with_suffix(path.suffix + ".bad")
            if bad.exists():
                path.unlink()
            else:
                path.rename(bad)
        except FileNotFoundError:
            pass


def _read_live(path: Path, read: Callable) -> Any:
    try:
        before = path.stat()
    except FileNotFoundError:
        return None
    try:
        return read(path)
    except FileNotFoundError:
        return None
    except PermissionError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        _aside(path, before)
        return None


def _read_json(path: Path, valid: Callable) -> Optional[dict]:
    def read(p: Path) -> dict:
        data = json.loads(p.read_bytes())
        if not isinstance(data, dict) or not valid(data):
            raise ValueError(f"{p.name}: invalid cache")
        return data

    return _read_live(path, read)


def _parquet(path: Path, columns: Optional[List[str]] = None) -> Optional[pa.Table]:
    return _read_live(path, lambda p: pq.read_table(p, columns=columns, partitioning=None))


def _put(t: pa.Table, kind: str, name: str, interval: Optional[str] = None, add: bool = True, source: str = "live", late: int = 0) -> None:
    """late: the feed's `delay`: a row we had by its rule + delay counts from its rule on, a later one from when we had it."""
    if len(t):
        now, seen = now_ms(), {}
        if not add and "seen_ms" not in t.column_names:   # written whole: what was there before keeps its first moment
            base = store.folder(kind, name, interval, LIVE)

            def seen_rows(path: Path) -> Optional[pa.Table]:
                if "seen_ms" in pq.read_schema(path).names:
                    return pq.read_table(path, columns=["ts_ms", "seen_ms"], partitioning=None)
                return None

            for p in sorted(base.glob("*.parquet")) if interval else [base / f"{name}.parquet"]:
                old = _read_live(p, seen_rows)
                if old is not None:
                    seen.update(zip(old["ts_ms"].to_pylist(), old["seen_ms"].to_pylist()))
        if "seen_ms" not in t.column_names:
            first = np.array([seen.get(x, now) for x in t["ts_ms"].to_pylist()], np.int64)
            known = np.maximum(t["known_ms"].to_numpy(), first - late)
            t = t.set_column(t.column_names.index("known_ms"), "known_ms", pa.array(known)).append_column("seen_ms", pa.array(first))
        def write() -> None:
            store.write(t, kind, name, interval=interval, owner="live", symbol=name, source=source, address=source, terms="live rows for Demo", add=add, may_shrink=not add, root=LIVE)

        try:
            write()
        except (OSError, ValueError):
            base = store.folder(kind, name, interval, LIVE)
            paths = sorted(base.glob("*.parquet")) if interval else [base / f"{name}.parquet"]
            damaged = [p for p in paths if p.exists() and _parquet(p) is None]
            if not damaged:
                raise
            write()


# ---- market-wide ------------------------------------------------------------------------------------------------

def yahoo_hours() -> None:
    """Gold, silver, S&P 500 and Nasdaq 100 by the hour. Yahoo is some ten minutes late: only bars that ended 15 minutes ago."""
    for sym, kind, name in (("GC=F", "gold", "yahoo_gold"), ("SI=F", "silver", "yahoo_silver"), ("ES=F", "shares", "yahoo_spx"), ("NQ=F", "shares", "yahoo_ndx")):
        got = wide.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(sym)}?range=60d&interval=60m", 0.5).json()["chart"]["result"][0]
        close = got["indicators"]["quote"][0]["close"]
        rows = [(t * 1000, float(v)) for t, v in zip(got["timestamp"], close) if v is not None and t % 3600 == 0 and t * 1000 + HOUR + 15 * M1 <= now_ms()]
        _put(wide.table(rows, lambda t: t + HOUR, ["close"]), kind, name, "1h", late=15 * M1)


def feargreed() -> None:
    new = not (wide.ROOT / "sentiment/alternative_fear_greed.parquet").exists()   # the whole history once, then the last days
    got = wide.get(f"https://api.alternative.me/fng/?limit={0 if new else 30}").json()["data"]
    rows = [(int(r["timestamp"]) * 1000 - DAY, float(r["value"]), int(r["timestamp"]) * 1000) for r in got]
    wide.put(wide.table(rows, lambda t: t + DAY + HOUR, ["value", "stamp_ms"]), "sentiment", "alternative_fear_greed", "FEARGREED", "alternative.me",
             "https://api.alternative.me/fng/?limit=0", "free, name the source", store.info(wide.ROOT / "sentiment/alternative_fear_greed.parquet").get("note", ""), step_ms=DAY)


def etf_flows() -> None:
    """Farside's page. A day waits until its biggest fund and as many funds as the day before have told, at most three days; a day that was stored
    half is replaced. A later correction does not change what counted: it is written down in etf_corrections.jsonl. A new PC takes the page's whole
    history once: those days count from day_late, as nobody here saw them come in, with the numbers of today."""
    for coin, big in (("btc", "ibit_musd"), ("eth", "etha_musd")):
        name, now = f"farside_{coin}_flows", now_ms()
        head, body = farside_rows(wide.get(FARSIDE[coin]).text)
        cols = [f"{c.lower()}_musd" for c in head[1:]]
        if big not in cols or "total_musd" not in cols:
            raise ValueError("Farside's table has other columns")
        file = wide.ROOT / "etf" / f"{name}.parquet"
        new_pc = not file.exists()
        old = pa.table({"ts_ms": pa.array([], pa.int64()), "known_ms": pa.array([], pa.int64())}) if new_pc else store.read("etf", name, root=wide.ROOT)
        have, changed = {r["ts_ms"]: r for r in old.to_pylist()}, []
        funds = [c for c in cols if c != "total_musd"]
        usual = next(({c for c in funds if have[t].get(c) is not None} for t in sorted(have, reverse=True) if have[t][big] is not None), set())   # who told the newest whole day
        for r in body:
            t, row = wide.ms(r[0]), dict(zip(cols, map(wide.num, r[1:])))
            closed = all(v is None for k, v in row.items() if k != "total_musd")
            seen = have.get(t)
            half = seen is not None and seen[big] is None and any(v is not None for k, v in seen.items() if k.endswith("_musd") and k != "total_musd")
            told = row[big] is not None and (all(row[c] is not None for c in usual) or t < now - 4 * DAY)
            if seen is not None and not half and row["total_musd"] is not None and seen["total_musd"] is not None and abs(row["total_musd"] - seen["total_musd"]) > 0.05:
                changed.append({"seen_ms": now, "coin": coin, "day_ms": t, "was": seen["total_musd"], "now": row["total_musd"]})
            if new_pc:
                if t < now - 4 * DAY:   # the newest days come with the next hours, whole
                    have[t] = {"ts_ms": t, "known_ms": wide.day_late(t), **row}
            elif (seen is None or half) and (told or (closed and t < now - 4 * DAY)):
                have[t] = {"ts_ms": t, "known_ms": max(wide.day_late(t), now), **row}   # known when it was whole, not when it was first there
        book = LIVE / "etf_corrections.jsonl"
        known_now = _read_live(book, lambda p: {(x["coin"], x["day_ms"], x["now"]) for x in map(json.loads, p.read_bytes().splitlines())}) or set()
        changed = [x for x in changed if (x["coin"], x["day_ms"], x["now"]) not in known_now]
        if changed:
            book.parent.mkdir(parents=True, exist_ok=True)
            with book.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(x) + "\n" for x in changed)
        names = old.column_names + [c for c in cols if c not in old.column_names]
        new = pa.table({c: pa.array([have[t].get(c) for t in sorted(have)], pa.int64() if c.endswith("_ms") else pa.float64()) for c in names})
        known = np.maximum.accumulate(new["known_ms"].to_numpy())
        about = dict(owner="b", symbol=coin.upper(), source="farside", address=FARSIDE[coin], terms="free page, for own use", note=wide.ETF_NOTE) if new_pc else store.info(file)
        store.write(new.set_column(1, "known_ms", pa.array(known)), "etf", name, interval=None, root=wide.ROOT, **{k: about[k] for k in ("owner", "symbol", "source", "address", "terms", "note")})


NUMBERS = {"Non-Farm Employment Change": ("CES0000000001", "k"), "Unemployment Rate": ("LNS14000000", "level"), "Average Hourly Earnings m/m": ("CES0500000003", "pct1"),
           "CPI m/m": ("CUSR0000SA0", "pct1"), "Core CPI m/m": ("CUSR0000SA0L1E", "pct1"), "CPI y/y": ("CUUR0000SA0", "pct12"), "Core CPI y/y": ("CUUR0000SA0L1E", "pct12")}


def bls_number(how: str, v: Dict[str, float], month: str) -> str:
    """What the headline says, from the series: v is {'2026-11': value}."""
    at = lambda k: v[wide.before(month, k)]   # noqa: E731
    return {"k": lambda: f"{at(0) - at(1):.0f}K", "level": lambda: f"{at(0):.1f}%", "pct1": lambda: f"{(at(0) / at(1) - 1) * 100:.1f}%", "pct12": lambda: f"{(at(0) / at(12) - 1) * 100:.1f}%"}[how]()


def week() -> None:
    """The calendar of this week with its forecasts; the week's jobs and price numbers from the statistics office itself, once they are out.
    Forex Factory's open file never tells the published number."""
    path = LIVE / "calendar" / "week.parquet"
    old = _read_live(path, lambda p: pq.read_table(p, partitioning=None).to_pylist()) or []
    now, rows = now_ms(), {(r["ts_ms"], r["currency"], r["name"]): r for r in old}
    page = wide.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json").json()
    versions, last, changed, lines = path.with_name("versions.jsonl"), None, False, []
    try:
        with versions.open("rb") as file:
            lines = list(file)
    except FileNotFoundError:
        pass
    for i, line in enumerate(lines):
        try:
            text = line.decode("utf-8")
        except UnicodeDecodeError:
            lines[i] = b"\n"
            changed = True
            continue
        try:
            saved = json.loads(text)
            if type(saved["seen_ms"]) is int and isinstance(saved["page"], list):
                last = saved["page"]
        except (ValueError, KeyError, TypeError):
            continue
    if last != page:   # every version with the moment we saw it
        separator = b"\n" if lines and not lines[-1].endswith(b"\n") else b""
        line = separator + (json.dumps({"seen_ms": now, "page": page}, ensure_ascii=False) + "\n").encode()
        if changed:
            lines.append(line)
        else:
            versions.parent.mkdir(parents=True, exist_ok=True)
            with versions.open("ab") as file:
                file.write(line)
    if changed:
        atomic_write(versions, b"".join(lines))
    for e in page:
        t = int(dt.datetime.fromisoformat(e["date"]).timestamp() * 1000)
        key = (t, e["country"], e["title"])
        was = rows.get(key, {})
        if was and t <= now:   # the forecast that counts is the last one before the release
            e = {**e, "forecast": was.get("forecast") or ""}
        for k in [k for k in rows if k[1:] == key[1:] and k[0] > now and k[0] != t and abs(k[0] - t) < 5 * DAY]:
            del rows[k]   # moved to another time
        rows[key] = dict(ts_ms=t, known_ms=was.get("known_ms", t + 5 * M1), currency=e["country"], impact=e["impact"].lower(), name=e["title"], actual=was.get("actual"),
                         forecast=e["forecast"] or was.get("forecast"), previous=e["previous"] or None, about=was.get("about"))
    due = [r for r in rows.values() if r["currency"] == "USD" and r["name"] in NUMBERS and not r["actual"] and r["ts_ms"] < now < r["ts_ms"] + 7 * DAY]
    if due:
        series = sorted({NUMBERS[r["name"]][0] for r in due})
        year = time.gmtime().tm_year
        got = wide.get("https://api.bls.gov/publicAPI/v1/timeseries/data/", method="POST", json={"seriesid": series, "startyear": str(year - 2), "endyear": str(year)}).json()
        values = {s["seriesID"]: {f"{x['year']}-{x['period'][1:]}": wide.num(x["value"]) for x in s["data"] if x["period"] != "M13"} for s in got["Results"]["series"]}
        look = path.with_name("bls_newest.json")   # {series: the newest month there was at an earlier look}
        newest = _read_json(look, lambda v: all(isinstance(m, str) and (not m or re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", m)) for m in v.values())) or {}
        for r in due:
            code, how = NUMBERS[r["name"]]
            told = {m for m, v in values.get(code, {}).items() if v is not None}
            last = max((x["about"] for x in rows.values() if x["name"] == r["name"] and x.get("about") and x["ts_ms"] < r["ts_ms"]), default="")
            month, before = max(told, default=""), newest.get(code, "")   # normally the month before the release, later after a government that was shut
            newest[code] = max(month, before)
            # a release brings a month that was not there: later than that of the release before, or, when that one is not known, than what an earlier look
            # found. At a first look only the usual month is surely new; an older one can be the last release's, with its number revised since.
            if not month or month <= last or not last and month < wide.before(time.strftime("%Y-%m", time.gmtime(r["ts_ms"] / 1000)), 1) and not "" < before < month:
                continue   # not out yet: stays empty and is asked again
            try:
                r["actual"], r["known_ms"], r["about"] = bls_number(how, values[code], month), max(now, r["ts_ms"] + 5 * M1), month
            except (KeyError, TypeError):
                continue
        atomic_write(look, json.dumps(newest))
    rows = sorted(rows.values(), key=lambda r: (r["ts_ms"], r["currency"], r["name"]))
    t = pa.table({"ts_ms": pa.array([r["ts_ms"] for r in rows], pa.int64()), "known_ms": pa.array([r["known_ms"] for r in rows], pa.int64()), "seq": wide.numbered([r["ts_ms"] for r in rows]),
                  **{c: pa.array([r.get(c) for r in rows], pa.string()) for c in ("currency", "impact", "name", "actual", "forecast", "previous", "about")}})
    _put(t, "calendar", "week", add=False, source="faireconomy.media, bls.gov")


KINDS = {}   # {label: exchange | named | unknown}, as the archive has it


def whale_row(at: int, text: str, msg_id: int, kinds: Dict[str, str]) -> Optional[dict]:
    """One message as the archive's table has it. kinds: what kind each name is."""
    m = re.search(r"([\d,.]+)\s+[#$](\w+)\s+\(([\d,.]+) USD\)\s+(.*)", text.replace("\n", " "))
    if not m:
        return None
    rest = re.sub(r"\s*(Details|Tx|Transaction).*$", "", m[4]).strip()
    row = dict(ts_ms=at, coin=m[2].upper(), kind="transfer", from_type=None, to_type=None, direction="other", msg_id=msg_id, amount=wide.num(m[1]), usd=wide.num(m[3]))
    for word in ("minted", "burned"):
        if rest.startswith(word):
            return {**row, "kind": word, "direction": word}
    if "stolen" in rest:
        return {**row, "kind": "stolen", "direction": "stolen"}
    way = re.match(r"(?:transferred|moved)?\s*from (.+?) to (.+)$", rest)
    if not way:   # "a dormant address has woken up", news: the archive does not count them either
        return None
    a, b = (kinds.get(x.strip().strip("#").lower(), "unknown" if "unknown" in x else "named") for x in way.groups())
    way = {(True, True): "exchange_to_exchange", (True, False): "from_exchange", (False, True): "to_exchange"}.get((a == "exchange", b == "exchange"), "other")
    return {**row, "from_type": a, "to_type": b, "direction": way}


def whale_kinds() -> Dict[str, str]:
    global KINDS
    if not KINDS:
        t = store.read("whale", "whale_alert_transfers", columns=["from_label", "from_type", "to_label", "to_type"], root=wide.ROOT)
        kinds = {}
        for a, b in (("from_label", "from_type"), ("to_label", "to_type")):
            kinds.update({str(k).lower(): v for k, v in zip(t[a].to_pylist(), t[b].to_pylist()) if k and v})
        KINDS = kinds
    return KINDS


def whales() -> None:
    """The channel's public page, back to the last message on hand (20 a page)."""
    path = LIVE / "whale" / "whale_alert_transfers.parquet"
    archive = store.read("whale", "whale_alert_transfers", columns=["ts_ms", "msg_id"], root=wide.ROOT)
    live = _parquet(path)
    have = [archive] + ([live] if live is not None else [])
    last, rows, url = max(int(t["msg_id"].to_numpy().max()) for t in have if len(t)), {}, "https://t.me/s/whale_alert_io"
    for _ in range(400):   # shortcut: at most 8,000 messages in one go, about three months; more than the archive ever lagged
        page = wide.get(url, 0.7).text
        posts = re.split(r'data-post="whale_alert_io/', page)[1:]
        for post in posts:
            n = int(re.match(r"\d+", post)[0])
            text, at = re.search(r'tgme_widget_message_text[^>]*>(.*?)</div>', post, re.S), re.findall(r'<time[^>]*datetime="([^"]+)"', post)
            if n > last and text and at:
                plain = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", text[1])))
                row = whale_row(int(dt.datetime.fromisoformat(at[-1]).timestamp() * 1000), plain, n, whale_kinds())
                if row:
                    rows[n] = row
        first = min((int(re.match(r"\d+", p)[0]) for p in posts), default=0)
        if first <= last + 1 or not posts:
            break
        url = f"https://t.me/s/whale_alert_io?before={first}"
    else:
        raise ValueError("the channel's gap is longer than one go")
    old = live.to_pylist() if live is not None else []
    t = wide.events(old + list(rows.values()), lambda t: t + M1, ["coin", "kind", "from_type", "to_type", "direction"], ["msg_id", "amount", "usd"])
    _put(t, "whale", "whale_alert_transfers", add=False, source="t.me/s/whale_alert_io", late=10 * M1)


def news() -> None:
    """GDELT's newest files, at most a week back; the running stream's own files and its folder are not touched."""
    from engine.market import market_news as gdelt
    step = gdelt.STEP
    end = (now_ms() // 1000 - 300) // step * step
    path = LIVE / "news" / "gdelt_15m.parquet"
    live = _parquet(path)
    have = set(live["ts_ms"].to_pylist()) if live is not None else set()
    main = store.read("news", "gdelt_15m", columns=["ts_ms"], root=wide.ROOT)["ts_ms"][-1].as_py()
    todo = [s for s in range(max(end - 8 * 86_400, main // 1000 + 2 * step), end + step, step) if (s - step) * 1000 not in have]
    todo = todo[::-1][:192]   # the newest first, two days in one go; the rest at the next
    rows = []
    with ThreadPoolExecutor(3) as pool:
        for s, r in zip(todo, pool.map(lambda s: _gdelt(gdelt, time.strftime("%Y%m%d%H%M%S", time.gmtime(s))), todo)):
            if r:
                rows.append(((s - step) * 1000, *(float(r[k]) for k in gdelt.KEYS)))
    if rows:
        t = wide.table(rows, lambda t: t + 2 * step * 1000, list(gdelt.KEYS))
        _put(t, "news", "gdelt_15m", source="gdelt")


def _gdelt(gdelt: Any, stamp: str) -> Optional[dict]:
    r = source_links.get(gdelt.URL.format(stamp), timeout=(10, 60), headers={"User-Agent": "market-data-store/1.0"})
    return gdelt.count(r.content) if r.status_code == 200 else None


def coinbase() -> None:
    got = wide.get("https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600", 0.5).json()   # the last 300 hours
    rows = [(r[0] * 1000, float(r[4])) for r in got if r[0] * 1000 + HOUR + 5 * M1 <= now_ms()]
    _put(wide.table(rows, lambda t: t + HOUR, ["close"]), "candles", "coinbase_BTC-USD", "1h", late=10 * M1)


def margin() -> None:
    for coin in ("BTC", "ETH"):
        for side in ("long", "short"):
            got = wide.get(f"https://api-pub.bitfinex.com/v2/stats1/pos.size:1m:t{coin}USD:{side}/hist?limit=10000&sort=-1", 2.5).json()
            _put(wide.table([(int(t), float(v)) for t, v in got if v is not None], lambda t: t + M1, ["coins"]), "open_interest", f"bitfinex_{coin}USD-margin-{side}", "1m", late=15 * M1)


def _csv(path: Path) -> List[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(line.replace("\0", "") for line in f))


def desk_files() -> None:
    """What the desk's own collectors keep: options, forced closes, Coinalyze's days, Bybit's days."""
    def add(rows: List[tuple], known: Callable, names: List[str], *where: str, late: int = 0) -> None:
        if rows:
            _put(wide.table(rows, known, names), *where, late=late)

    for coin in ("BTC", "ETH"):
        names = ["put_call_oi", "put_call_volume", "atm_iv", "skew_iv"]
        add([(int(r["ms"]), *(wide.num(r[n]) for n in names)) for r in _csv(wide.DESK / "options" / f"{coin}_hourly.csv")][-2000:], lambda t: t, names, "options", f"deribit_{coin}", "event", late=15 * M1)
    today = now_ms() // DAY * DAY
    names = ["oi_usd", "funding_pct", "liq_long_usd", "liq_short_usd"]
    for path in (wide.DESK / "coinalyze").glob("*_daily.csv"):
        rows = [(int(r["ms"]), *(wide.num(r[n]) for n in names)) for r in _csv(path)[-60:]]
        add([r for r in rows if r[0] < today], lambda t: t + DAY, names, "open_interest", f"coinalyze_{path.stem.rsplit('_', 1)[0]}", "1d", late=2 * HOUR)
    for path in (wide.DESK / "bybit").glob("*_ratio_1d.csv"):
        add([(int(r["day_ms"]), wide.num(r["buy_ratio"])) for r in _csv(path)[-60:] if int(r["day_ms"]) < today], lambda t: t + DAY, ["buy_ratio"], "open_interest", f"bybit_{path.name.split('_')[0]}", "1d", late=12 * HOUR)
    parts = [r for day in (today - DAY, today) for p in [wide.DESK / "liquidations" / f"binance_{time.strftime('%Y-%m-%d', time.gmtime(day / 1000))}.csv"] if p.exists() for r in _csv(p)]
    rows = sorted((r for r in parts if (r.get("ts_ms") or "").isdigit()), key=lambda r: int(r["ts_ms"]))   # one without a size stays: its sum is then unknown
    if rows:
        ts = [int(r["ts_ms"]) for r in rows]
        _put(pa.table({"ts_ms": pa.array(ts, pa.int64()), "known_ms": pa.array(ts, pa.int64()), "seq": wide.numbered(ts), "inst": [r["inst"] for r in rows], "side": [r["side"] for r in rows],
                       "price": pa.array([wide.num(r["price"]) for r in rows], pa.float64()), "size": pa.array([wide.num(r["size"]) for r in rows], pa.float64())}), "liquidations", "binance_all", "event", add=False, late=15 * M1)


# job: (what, every so many hours, not before this hour UTC of the day; None: any time)
JOBS: Dict[str, Tuple[Callable[[], None], float, Optional[int]]] = {
    "yahoo_hours": (yahoo_hours, 1, None), "coinbase": (coinbase, 1, None), "week": (week, 1, None), "whales": (whales, 1, None), "dvol": (wide.dvol, 1, None), "margin": (margin, 1, None),
    "desk_files": (desk_files, 1, None), "news": (news, 1, None),
    "feargreed": (feargreed, 24, 0), "coinmarketcap": (wide.coinmarketcap, 24, 0), "yahoo": (wide.yahoo, 24, 0), "cboe": (wide.cboe, 1, None), "etf_flows": (etf_flows, 1, None),
    "network": (wide.network, 1, None), "caps": (wide.market_cap, 24, 11), "treasury": (wide.treasury, 1, None), "fed_funds": (wide.fed_funds, 24, 21), "dollar": (wide.dollar, 24, 21),
    "m2_us": (wide.m2_us, 24, 21), "m2_euro": (wide.m2_euro, 24, 10), "m2_asia": (wide.m2_asia, 24, 1), "worldbank": (wide.worldbank, 24, 15), "fomc": (wide.fomc_planned, 24, 3)}


def due(name: str, last: float, now: float) -> bool:
    _, every, hour = JOBS[name]
    if hour is None:
        return now // 3600 >= last // 3600 + every
    start = now // 86_400 * 86_400 + hour * 3600   # today's moment, else yesterday's
    return last < (start if now >= start else start - 86_400)


def refresh(only: Sequence[str] = (), now: Optional[float] = None) -> Dict[str, str]:
    """Every feed that is due, one after the other. {name: what went wrong}."""
    lock = runlock.acquire(LIVE / "refresh.lock", attempts=600, pause_s=0.5)   # Update on the Data sources panel writes the same files
    if lock is None:
        return {"refresh": "another update of the same files still runs"}
    try:
        return _refresh(only, now)
    finally:
        runlock.release(lock)


def _refresh(only: Sequence[str], now: Optional[float]) -> Dict[str, str]:
    path = LIVE / "state.json"
    book = _read_json(path, lambda v: all(isinstance(x, dict) and type(x.get("done")) in (float, int) and np.isfinite(x["done"]) for x in v.values())) or {}
    wrong = {}
    for name, (job, _, _) in JOBS.items():
        one, at = book.setdefault(name, {"done": 0.0}), time.time() if now is None else now
        if only and name not in only or not only and not due(name, one["done"], at):
            continue
        try:
            job()
            one.update(done=at, wrong=None, seconds=round(time.time() - at, 1) if now is None else None)
        except Exception as e:  # noqa: BLE001  one source that fails is named, the others go on
            wrong[name] = one["wrong"] = f"{type(e).__name__}: {str(e)[:200]}"
            one["failed"] = at
        atomic_write(path, json.dumps(book, indent=1))
    return wrong


# ---- the coins ----------------------------------------------------------------------------------------------------

class Binance:
    """Public live_inputs requests and two large-account ratios share a rate limit.
    The one gate of every reader here, passed at the moment of sending: never more than MINE of weight in a minute together, a quarter
    of the limit; the five-minute figures have a limit of their own, 1,000 requests in five minutes, and get FIGURES of it. The rest is for the old accounts.
    Binance tells in each answer how much this address used in the minute, by every program on this PC: above TOP all wait for the next minute, and
    after a refusal (429, 418) none of them asks anything for ten minutes, also when it was the old accounts' reader that got it.
    pace: requests a second of this reader. until: from this moment (now_ms) on it asks nothing more, and does not wait for a turn that comes after it."""
    TOP, MINE, FIGURES, ALL_FIGURES = 1_900, 600, 400, 900
    weight = staticmethod(Share.weight)

    def __init__(self, get: Optional[Callable[..., Any]] = None, pace: float = 50.0, clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 until: Optional[int] = None):
        self._get, self._gap, self._next, self._clock, self._sleep, self.until, self.asked = get or partial(source_links.get, send=self._send), 1 / pace, 0.0, clock, sleep, until, 0
        self.share = OURS if clock is time.time else Share()

    @property
    def refused(self) -> str:
        return "Binance says too many requests: nothing is asked for ten minutes" if self._clock() < self.share.quiet else ""

    def _turn(self, path: str, cost: int) -> int:
        """Takes the next place for this request and returns its minute."""
        share, figures = self.share, path.startswith("/futures/data/")
        while True:
            with share.lock:
                if self.refused:
                    raise ConnectionError(self.refused)
                now = self._clock()
                share.roll(now)
                at = self._next
                if share.used + cost > self.MINE or share.total + cost > self.TOP:
                    at = max(at, (now // 60 + 1) * 60.0)
                figure_at = 0.0
                if figures:
                    for book, limit in ((share.asked, self.FIGURES), (share.figures, self.ALL_FIGURES)):
                        if len(book) >= limit:
                            figure_at = max(figure_at, book[-limit] + 300.01)
                    at = max(at, figure_at)
                if at <= now and (self.until is None or now_ms() < self.until):
                    share.sent(now, cost, figures, engine=True)
                    self._next = now + self._gap
                    self.asked += 1
                    return int(share.minute)
            if self.until is not None and (now_ms() + max(at - now, 0) * 1000 >= self.until or figure_at - now > 20):
                raise ConnectionError("too late for this hour")
            self._sleep(at - now)

    def _send(self, _method: str, url: str, **kw: Any) -> Any:
        """The last look at the clock and the shared pause: a changed link is looked up by name first, and that can take longer than there was left."""
        if self.until is not None and now_ms() >= self.until:
            raise ConnectionError("too late for this hour")
        if self.refused:   # for the first link too: a refusal that came since the turn has just begun the pause, and dropping what was not sent yet is what the pause is for
            raise ConnectionError(self.refused)
        return requests.get(url, **kw)

    def __call__(self, path: str, **params: Any) -> list:
        minute = self._turn(path, self.weight(path, int(params.get("limit", 500))))
        r = self._get(API + path, params=params, timeout=6)
        self.share.reply(self._clock, minute, r)
        if r.status_code in (418, 429):
            raise ConnectionError(self.refused)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 400:
            got = r.json()
            if isinstance(got, dict) and got.get("code") == -1121:
                return []   # a coin it does not list
        raise ConnectionError(f"Binance answers {r.status_code}")

    def since(self, path: str, stamp: Callable[[Any], int], start: int, end: int, limit: int, step: int, **params: Any) -> list:
        """Every row from start to end, never more asked than can be there: a small question weighs less."""
        out = []
        while start <= end:
            want = int(min(limit, (end - start) // step + 2))
            got = self(path, startTime=start, endTime=end, limit=want, **params)
            out += got
            if len(got) < want:
                break
            start = stamp(got[-1]) + 1
        return out


RATIOS = {"openInterestHist": {"sumOpenInterest": "open_interest", "sumOpenInterestValue": "open_interest_usd"}, "globalLongShortAccountRatio": {"longShortRatio": "accounts_long_short"}}
TOP = {"topLongShortAccountRatio": {"longShortRatio": "top_accounts_long_short"}, "topLongShortPositionRatio": {"longShortRatio": "top_positions_long_short"}}
BACK = 9 * DAY   # the longest average of a five-minute figure is a week


def _keep(path: Path, t: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path.with_suffix(".part"), compression="zstd")
    with LIVE_FILES:
        durable_replace(path.with_suffix(".part"), path)


PAGE = 498 * fh.M5   # what one question brings


def _kept_figures(folder: str, symbol: str) -> Tuple[Dict[int, dict], Dict[str, int]]:
    """({label: its figures}, book). book: from_<kind> to <kind> are the labels that were asked."""
    path = LIVE / folder / f"{symbol}.parquet"
    def read(p: Path) -> Tuple[Dict[int, dict], Dict[str, int]]:
        t = pq.read_table(p, partitioning=None)
        book = json.loads((t.schema.metadata or {}).get(b"asked", b"{}"))
        if not isinstance(book, dict) or any(type(v) is not int for v in book.values()):
            raise ValueError(f"{p.name}: invalid figure history")
        return {r.pop("ts_ms"): r for r in t.to_pylist()}, book

    return _read_live(path, read) or ({}, {})


def _keep_figures(folder: str, symbol: str, what: Dict[str, dict], rows: Dict[int, dict], book: Dict[str, int], since: int) -> None:
    ts, kinds = sorted(t for t in rows if t > since), [list(fields.values()) for fields in what.values()]
    t = pa.table({"ts_ms": pa.array(ts, pa.int64()), **{n: pa.array([rows[t].get(n) for t in ts], pa.float64()) for names in kinds for n in names},
                  **{f"{x}_{names[0]}": pa.array([rows[t].get(f"{x}_{names[0]}") for t in ts], pa.int64()) for names in kinds for x in ("known", "seen")}})
    _keep(LIVE / folder / f"{symbol}.parquet", t.replace_schema_metadata({"asked": json.dumps(book)}))


def _figures(ask: Binance, folder: str, symbol: str, what: Dict[str, dict], last: int, back: int, archive: int = 0) -> None:
    """The newest five-minute figures up to `last`, one question a kind: from its first label on that is not there yet, so one that was skipped is
    asked again as long as this question reaches it. What one kind gave is kept when the other fails; what lies further back is warm()'s.
    seen_: when we first had a figure. known_: from when it counts: that same moment when we had asked for it before, in vain; its rule when this was the
    first time we asked, so what is made up for hours in which Demo was off stands as in the archive."""
    (rows, book), failed, now, late = _kept_figures(folder, symbol), None, now_ms(), fh.TOP_LATE if folder == "top" else fh.METRIC_LATE
    for where, fields in what.items():
        main = next(iter(fields.values()))
        have = {t for t, r in rows.items() if r.get(main) is not None}
        asked = range(book.get(f"from_{main}", min(have, default=last + 1)), book.get(main, 0) + 1)
        first = max(max(have, default=archive) + fh.M5, last - back, last - PAGE)
        if not have or first > max(have) + fh.M5:
            book[f"from_{main}"] = first
        first = next((t for t in range(max(last - PAGE, min(have, default=last)), first, fh.M5) if t not in have and t > archive), first)
        try:
            for r in ask.since(f"/futures/data/{where}", lambda r: int(r["timestamp"]), first, last, 500, fh.M5, symbol=symbol, period="5m"):
                t = int(r["timestamp"])
                if t not in have:
                    rows.setdefault(t, {}).update({n: float(r[f]) for f, n in fields.items()}, **{f"known_{main}": max(t + late, now) if t in asked else t + late, f"seen_{main}": now})
        except Exception as e:  # noqa: BLE001  the other kind is still asked, and kept
            failed = failed or e
        book[main] = max(last, book.get(main, 0))
    _keep_figures(folder, symbol, what, rows, book, last - BACK - DAY)
    if failed:
        raise failed


def _warm(ask: Binance, symbol: str, archive: int, last: int) -> bool:
    """One question a kind further back, to nine days ago or the archive's end. True: there is more to ask."""
    _, newer = _kept_figures("figures", symbol)
    (rows, book), more, changed, edge = _kept_figures("older", symbol), False, False, max(archive, last - BACK) + fh.M5
    for where, fields in RATIOS.items():
        main = next(iter(fields.values()))
        key = f"from_{main}"
        until = newer.get(key, 0)
        if until <= book.get(main, 0):
            until = min(until, book.get(key, until))
        if until <= edge:
            continue
        first = max(edge, until - PAGE)
        for r in ask.since(f"/futures/data/{where}", lambda r: int(r["timestamp"]), first, until - fh.M5, 500, fh.M5, symbol=symbol, period="5m"):
            t = int(r["timestamp"])
            if rows.get(t, {}).get(main) is None:
                rows.setdefault(t, {}).update({n: float(r[f]) for f, n in fields.items()}, **{f"known_{main}": t + fh.METRIC_LATE, f"seen_{main}": now_ms()})
        book[key], book[main], more, changed = first, max(until, book.get(main, 0)), more or first > edge, True
    if changed:
        _keep_figures("older", symbol, RATIOS, rows, book, last - BACK - DAY)
    return more


def warm(symbols: Sequence[str], until: int, *, ask: Optional[Binance] = None, src: Optional[Source] = None) -> Dict[str, str]:
    """During the hour, quietly: the nine days behind the newest figures, one question a second. A coin that is whole costs nothing."""
    ask, src, wrong, left = ask or Binance(pace=1.0, until=until), src or Source(), {}, list(symbols)
    while left and not ask.refused and now_ms() < until:
        more: List[str] = []
        got = _each(left, lambda s: more.append(s) if _warm(ask, s, _figures_end(src, s), now_ms() // fh.M5 * fh.M5) else None, ask, 1)
        wrong, left = {**wrong, **got}, more
    return wrong


def _each(symbols: Sequence[str], work: Callable[[str], Any], ask: Binance, threads: int) -> Dict[str, str]:
    wrong: Dict[str, str] = {}

    def one(symbol: str) -> None:
        if ask.refused:
            wrong[symbol] = ask.refused
            return
        try:
            said = work(symbol)
            if isinstance(said, str):
                wrong[symbol] = said
        except Exception as e:  # noqa: BLE001  this coin only
            wrong[symbol] = f"{type(e).__name__}: {str(e)[:200]}"

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, dict.fromkeys(symbols)))
    return wrong


def fetch_top(symbols: Sequence[str], decision: int, *, ask: Optional[Binance] = None) -> Dict[str, str]:
    """The figure of 20 minutes before the hour, as training takes it: one request a second, so 17 minutes are enough for 500 coins. At the
    first refusal it stops for this hour. The first time it reaches 41 hours back: one request. {coin: what went wrong}. Then the day of minutes
    behind each coin's costs, so that after the hour only the newest are asked."""
    ask = ask or Binance(pace=1.0)
    wrong = _each(symbols, lambda s: _figures(ask, "top", s, TOP, decision - fh.TOP_LATE, 498 * fh.M5), ask, 1)
    return {**_each(symbols, lambda s: _minutes(ask, s, now_ms())[1], ask, 1), **wrong}


MINUTE_CACHE: Dict[str, Tuple[Dict[int, dict], Dict[int, int]]] = {}
FOLLOWED_MINUTES: Dict[str, Tuple[Dict[int, dict], Dict[int, int]]] = {}
FOLLOWED_LOOK: Dict[str, int] = {}
MINUTE_LOCK = threading.Lock()


def _minutes(ask: Binance, symbol: str, until: int, budget: int = 3, *, back: int = DAY, followed: bool = False) -> Tuple[int, Optional[str]]:
    """Fetch missing stretches and publish the candles and misses together."""
    cache = FOLLOWED_MINUTES if followed else MINUTE_CACHE
    kept, tried = cache.get(symbol, ({}, {}))
    end = until // M1 * M1
    stretches: List[List[int]] = []
    for t in range(end - back, end, M1):
        if t in kept:
            continue
        if not stretches or stretches[-1][-1] != t - M1 or followed and (end - t) % DAY == 0:      # a day at a time
            stretches.append([])
        stretches[-1].append(t)
    stretches.sort(key=lambda stretch: (min(tried.get(t, 0) for t in stretch), -stretch[-1]))
    failure = None
    for stretch in stretches[:budget]:
        first, last = stretch[0], stretch[-1]
        try:
            rows = ask.since("/fapi/v1/klines", lambda r: int(r[0]), first, last + M1 - 1, 1441 if followed else 499, M1, symbol=symbol, interval="1m")
            received = now_ms()
            got = {int(r[0]): {"ts": int(r[0]), **{key: float(r[i]) for key, i in (("o", 1), ("h", 2), ("l", 3), ("c", 4), ("vol", 5))},
                               "usd": float(r[7]) if len(r) > 7 else math.nan, "bought": float(r[9]) if len(r) > 9 else math.nan, "received_ms": received}
                   for r in rows
                   if first <= int(r[0]) <= last and int(r[0]) % M1 == 0}
        except Exception as error:  # noqa: BLE001  a failed request says nothing about which minutes exist
            failure = f"{type(error).__name__}: {str(error)[:200]}"
            continue
        with MINUTE_LOCK:
            current, misses = cache.get(symbol, ({}, {}))
            since = max(end, max(current, default=0) + M1, max(misses, default=0) + M1) - back
            current = {t: r for t, r in {**got, **current}.items() if t >= since}
            misses = {t: n for t, n in misses.items() if t >= since and t not in current}
            for t in stretch:
                if t >= since and t not in current:
                    misses[t] = misses.get(t, 0) + 1
            cache[symbol] = current, misses
    return min(budget, len(stretches)), failure


def _cost_minutes(symbol: str, end: int) -> List[dict]:
    kept, tried = MINUTE_CACHE.get(symbol, ({}, {}))
    window = range(end - DAY, end, M1)
    if end - M1 not in kept or any(t not in kept and tried.get(t, 0) < 2 for t in window):
        return []
    return [{k: v for k, v in kept[t].items() if k in ("ts", "o", "h", "l", "c", "vol", "usd")} for t in window if t in kept]


def minutes(symbols: Sequence[str], until: int, *, ask: Optional[Binance] = None) -> Dict[str, List[dict]]:
    """{coin: its minutes of the last day up to `until`}. A coin whose answer failed, or left out a minute for the first time, is not there: without its
    costs the model has no answer on it. Then it is asked once more."""
    ask, end = ask or Binance(), until // M1 * M1
    spent = {}

    def first(symbol: str) -> Optional[str]:
        spent[symbol], failure = _minutes(ask, symbol, until)
        return failure

    _each(symbols, first, ask, 24)
    left = [s for s in symbols if spent.get(s, 0) < 3 and not _cost_minutes(s, end)]
    _each(left, lambda s: _minutes(ask, s, until, 3 - spent.get(s, 0))[1], ask, 24)
    return {s: rows for s in symbols if (rows := _cost_minutes(s, end))}


class Followed(dict):
    """{coin: (ts, columns, dollars, when it left)} as the store has them: a candle counts from its close. received: {coin: when the answer with each of them came in}, which is
    another thing. A coin without minutes is None: its signals stay, without a result."""

    def __init__(self, *args, **more):
        super().__init__(*args, **more)
        self.received = {}

    def __missing__(self, _):
        return None


def followed_minutes(since: Dict[str, int], look: int, *, ask: Binance) -> dict:
    """The minutes and payments behind the followed signals of these coins, each from this moment on (since), for the daily look: at most three days a coin at one look. A coin of which two whole days of answers hold no trade is gone, as the store tells it."""
    from engine.backtest import bars as rules   # one function for history and here: when a coin left

    src = Source(upto=look)
    out, paid = Followed(), {}

    def one(symbol: str) -> Optional[str]:
        first = since[symbol]
        with MINUTE_LOCK:
            kept, tried = FOLLOWED_MINUTES.get(symbol, ({}, {}))
            hours = MINUTE_CACHE.get(symbol, ({}, {}))[0]
            FOLLOWED_MINUTES[symbol] = {t: r for t, r in {**hours, **kept}.items() if first <= t < look}, {t: n for t, n in tried.items() if t >= first}
        wrong = None
        if FOLLOWED_LOOK.get(symbol) != look:
            _, wrong = _minutes(ask, symbol, look, 3, back=look - first, followed=True)
            FOLLOWED_LOOK[symbol] = look
        kept, tried = FOLLOWED_MINUTES[symbol]
        rows = [kept[t] for t in sorted(kept)]
        if rows:
            def column(name, kind=float):
                return np.array([row[name] for row in rows], dtype=kind)

            traded = [row for row in rows if row["vol"] > 0]
            gone = rules.departure(traded[-1]["ts"], traded[-1]["ts"] + M1, look) if traded else 0
            if gone and not all(t in kept or t in tried for t in range(traded[-1]["ts"] + M1, gone, M1)):      # nobody was asked about some of them
                gone = 0
            rows = [row for row in rows if not gone or row["ts"] <= traded[-1]["ts"]]
            out[symbol] = (column("ts", np.int64), np.array([column(name) for name in ("o", "h", "l", "c", "vol", "bought")]),
                           column("usd"), gone)
            out.received[symbol] = column("received_ms", np.int64)
            name = f"binance-um_{symbol}"
            f = src.rows("funding", name, ["rate", "interval_hours"], "event")
            paid[symbol] = (f[0] // M1 * M1, f[2]["rate"] * 1e4, f[2]["interval_hours"], f[0]) if f else (
                np.empty(0, np.int64), np.empty(0), np.empty(0), np.empty(0, np.int64))
        return wrong

    _each(sorted(since), one, ask, 8)
    out["funding"] = paid
    return out


def opens(pairs: Sequence[Tuple[str, int]], *, ask: Binance) -> Dict[Tuple[str, int], float]:
    """The exchange open at each requested minute, with one retry for a missing answer."""
    by_coin: Dict[str, List[int]] = {}
    found: Dict[Tuple[str, int], float] = {}
    for symbol, minute in dict.fromkeys(pairs):
        by_coin.setdefault(symbol, []).append(minute)

    def read(symbol: str) -> None:
        for minute in by_coin[symbol]:
            if (symbol, minute) in found:
                continue
            try:
                rows = ask("/fapi/v1/klines", symbol=symbol, interval="1m", startTime=minute, limit=1)
                for row in rows:
                    if int(row[0]) == minute and np.isfinite(price := float(row[1])) and price > 0:
                        found[symbol, minute] = price
                        break
            except Exception:  # noqa: BLE001  the other minutes still have their own answers
                continue

    _each(by_coin, read, ask, 24)
    _each([s for s, times in by_coin.items() if any((s, t) not in found for t in times)], read, ask, 24)
    return found


def fetch_figures(symbols: Sequence[str], decision: int, *, ask: Optional[Binance] = None, src: Optional[Source] = None) -> Dict[str, str]:
    """Before the hour, all that is already known then: the order books, open interest and the account ratio of h - 10 minutes, and funding that was
    paid before the hour. 140 coins take about a minute at six requests a second."""
    ask, src = ask or Binance(pace=6.0), src or Source()
    books = [s for s in dict.fromkeys(symbols) if fh.base_of(s)[0] in BOOK_COINS]
    wrong = _each(books, lambda s: _book(ask, s, decision), ask, 3)
    return {**wrong, **_each(symbols, lambda s: _coin_figures(ask, s, decision, src), ask, 3)}


def _figures_end(src: Source, symbol: str) -> int:
    """The archive's newest five-minute figure of a coin."""
    archive = src.hours / f"{symbol}.parquet"
    if not archive.exists():
        return 0
    t = pq.read_table(archive, columns=["metrics_at", "oi", "crowd"], partitioning=None)
    ok = np.isfinite(t["oi"].to_numpy()) & np.isfinite(t["crowd"].to_numpy())
    return int(np.nanmax(t["metrics_at"].to_numpy()[ok])) if ok.any() else 0


def _coin_figures(ask: Binance, symbol: str, decision: int, src: Source) -> None:
    _payments(ask, symbol, decision, src)
    _figures(ask, "figures", symbol, RATIOS, decision - fh.METRIC_LATE, BACK, _figures_end(src, symbol))


def _payments(ask: Binance, symbol: str, decision: int, src: Source) -> None:
    f = src.rows("funding", f"binance-um_{symbol}", ["rate", "interval_hours"], "event")
    if f and f[0][-1] + (f[2]["interval_hours"][-1] or 1) * HOUR > decision - HOUR + M1 and f[0][-1] > decision - 9 * HOUR:
        return   # the next payment is not due before this hour
    rows = ask("/fapi/v1/fundingRate", symbol=symbol, startTime=int(f[0][-1]) + M1 if f else decision - 32 * DAY, endTime=decision - 1, limit=1000)
    if rows:
        rate = {int(r["fundingTime"]): float(r["fundingRate"]) for r in rows}
        ts = np.array(sorted(rate), np.int64)
        gap = np.clip(np.round((ts - np.r_[f[0][-1] if f else ts[0] - 8 * HOUR, ts[:-1]]) / HOUR), 1, 8)
        _put(pa.table({"ts_ms": ts, "known_ms": ts, "interval_hours": pa.array(gap.astype(np.int64)), "rate": [rate[int(t)] for t in ts]}), "funding", f"binance-um_{symbol}", "event", late=HOUR)


def _book(ask: Binance, symbol: str, decision: int) -> Optional[str]:
    """One snapshot, with the moment it was really taken. Training takes the last one of at least a minute before the hour, so this one too."""
    book = ask("/fapi/v1/depth", symbol=symbol, limit=BOOK_LEVELS)
    if not book:
        return "no order book"
    near, one = imbalance(book["bids"], book["asks"])
    _keep(LIVE / "book" / f"{symbol}.parquet", pa.table({"at_ms": [now_ms()], "book_imb_02": [float(near)], "book_imb_1": [float(one)]}))
    return None


def _fill(out: Dict[str, np.ndarray], got: Dict[str, np.ndarray], names: Sequence[str]) -> None:
    for n in names:
        if n in got:
            out[n] = np.where(np.isfinite(out[n]), out[n], got[n])


def _coin(src: Source, symbol: str) -> Optional[Dict[str, np.ndarray]]:
    """A coin's hours; a live file that Source.coin could not read (it names it and goes on with the archive) is set aside."""
    got, path = src.coin(symbol), src.live / "hours" / f"{symbol}.parquet"
    if src.live == LIVE and src.wrong.pop("/".join(path.parts[-3:]), None):
        _parquet(path, list(fh.COLUMNS))
    return got


def asked_since(decision: int) -> int:
    """From which hour on fetch_coin asks for candles that miss in between: the last four days always (the same one question, under 100 rows), four times
    a day all days in which a line can still be open."""
    return decision - (15 * DAY if decision // HOUR % 6 == 0 else 96 * HOUR)


def fetch_coin(ask: Binance, symbol: str, decision: int, src: Source) -> Optional[str]:
    """The hours after the archive's end, up to the decision, in the shape of feature_hours: the candles and premium asked here, the rest from
    what fetch_top and fetch_figures brought. The hour that ended must be whole in the answer, else nothing is written and it is asked again."""
    have = _coin(src, symbol)
    path = LIVE / "hours" / f"{symbol}.parquet"
    ends = src.archive_end(symbol)
    tail = {k: v[(have["ts_ms"] >= decision - 40 * DAY) | (have["ts_ms"] > ends)] for k, v in have.items()} if have is not None else None
    start = max(int(tail["ts_ms"][-1]) + HOUR if tail is not None and len(tail["ts_ms"]) else 0, decision - 62 * DAY if have is None else 0)   # a new coin: the whole month before, by which the busiest are chosen; behind an archive that ended long ago every hour is asked, 499 at once
    if tail is not None and len(tail["ts_ms"]):
        every = np.arange(max(int(tail["ts_ms"][0]), asked_since(decision) if path.exists() else decision - 15 * DAY), start, HOUR)
        lost = every[~np.isin(every, tail["ts_ms"])]
        start = int(lost[0]) if len(lost) else start
    said = None
    if start < decision:
        k = [r for r in ask.since("/fapi/v1/klines", lambda r: int(r[0]), start, decision - 1, 499, HOUR, symbol=symbol, interval="1h") if int(r[0]) + HOUR <= decision and float(r[4]) > 0]
        if (not k or int(k[-1][0]) != decision - HOUR) and (tail is None or decision - HOUR not in tail["ts_ms"]):
            said = "the hour that ended is not in the answer"
        k = [r for r in k if tail is None or int(r[0]) not in tail["ts_ms"]]
        if k:
            a = np.array([[float(x) for x in r[:11]] for r in k])
            new = dict(ts_ms=a[:, 0].astype(np.int64), minutes=np.full(len(a), 60), source=np.zeros(len(a), int), series=np.zeros(len(a), int), open=a[:, 1], high=a[:, 2], low=a[:, 3],
                       close=a[:, 4], volume=a[:, 5], bought=a[:, 9], usd=a[:, 7], trades=a[:, 8], bought_usd=a[:, 10])
            new = {c: new.get(c, np.full(len(a), np.nan)) for c in fh.COLUMNS}
            if tail is not None and len(tail["ts_ms"]):
                new["series"] = tail["series"][np.maximum(fh.newest(tail["ts_ms"], new["ts_ms"]), 0)]
                order = np.argsort(np.concatenate([tail["ts_ms"], new["ts_ms"]]), kind="stable")
                new = {c: np.concatenate([tail[c], new[c]])[order] for c in fh.COLUMNS}
            tail = new
    if tail is None or not len(tail["ts_ms"]):
        return said or "no candles"
    recent = tail["ts_ms"] >= decision - BACK
    holes = tail["ts_ms"][recent & ~np.isfinite(tail["premium"]) & (tail["source"] == 0)]
    if decision // HOUR % 6:   # an old hole that stays open is asked again four times a day, not every hour
        holes = holes[holes >= decision - 6 * HOUR] if len(holes) and holes[-1] >= decision - 6 * HOUR and path.exists() else holes[:0] if path.exists() else holes
    if len(holes):
        p = ask.since("/fapi/v1/premiumIndexKlines", lambda r: int(r[0]), int(holes[0]), decision - 1, 499, HOUR, symbol=symbol, interval="1h")
        p = [r for r in p if int(r[0]) + HOUR <= decision]
        if p:   # the close of the hour is the close of its last minute
            got = {"ts_ms": tail["ts_ms"]}
            fh.add_premium(got, np.array([int(r[0]) + HOUR - M1 for r in p]), np.array([float(r[4]) for r in p]))
            got["premium_at"] = np.where(np.isfinite(got["premium"]), got["premium_at"], np.nan)
            _fill(tail, got, ("premium", "premium_at"))
    for folder, what, seen in (("figures", RATIOS, "metrics_at"), ("older", RATIOS, "metrics_at"), ("top", TOP, "top_at")):
        f = LIVE / folder / f"{symbol}.parquet"
        t = _parquet(f)
        for names in [list(fields.values()) for fields in what.values()] if t is not None else []:   # each kind with its own moments
            part = t.filter(t[names[0]].is_valid())
            m, got = {c: part[c].to_numpy(zero_copy_only=False) for c in ("ts_ms", *names)}, {"ts_ms": tail["ts_ms"]}
            if f"known_{names[0]}" in t.column_names:
                m["known_ms"] = part[f"known_{names[0]}"].fill_null(0).to_numpy()
            fh.add_metrics(got, m)
            main = fh.METRIC[names[0]]
            tail[seen] = np.where(~np.isfinite(tail[main]) & np.isfinite(got[main]) & ~(tail[seen] > got[seen]), got[seen], tail[seen])
            _fill(tail, got, [fh.METRIC[n] for n in names])
    f = LIVE / "book" / f"{symbol}.parquet"
    b = _read_live(f, lambda p: pq.read_table(p, columns=["at_ms", "book_imb_02", "book_imb_1"], partitioning=None).to_pylist()[0])
    if b is not None:
        if b["at_ms"] + M1 <= decision and decision - b["at_ms"] <= fh.BOOK_FRESH and tail["ts_ms"][-1] == decision - HOUR:
            for c, v in (("book_imb_02", b["book_imb_02"]), ("book_imb_1", b["book_imb_1"]), ("book_at", float(b["at_ms"]))):
                tail[c] = np.r_[tail[c][:-1], v]
    keep = (tail["ts_ms"] > ends) | (tail["ts_ms"] >= decision - BACK)
    _keep(path, fh.table({c: v[keep] for c, v in tail.items()}))
    return said


def fetch_coins(symbols: Sequence[str], decision: int, *, ask: Optional[Binance] = None, src: Optional[Source] = None) -> Dict[str, str]:
    """Bitcoin and Ether are always read too: the market table is made from them. A coin whose hour was not whole is asked once more at the end.
    {coin: what went wrong}."""
    ask, src = ask or Binance(), src or Source()
    names = list(dict.fromkeys(["BTCUSDT", "ETHUSDT", *symbols]))
    wrong = _each(names, lambda s: fetch_coin(ask, s, decision, src), ask, 24)
    if wrong and not ask.refused:   # its `until` stops this one when the minute of the decision is over
        wrong = _each(list(wrong), lambda s: fetch_coin(ask, s, decision, src), ask, 24)
    return wrong


def before_hour(symbols: Sequence[str], decision: int, hours: int = 9600, *, ask: Optional[Binance] = None, src: Optional[Source] = None) -> Ahead:
    """The figures of the hour that is coming, and every table that can be made before it. ahead.told: {coin: what went wrong}."""
    src, ask = src or Source(upto=decision), ask or Binance(pace=6.0, until=decision)
    names = list(dict.fromkeys(["BTCUSDT", "ETHUSDT", *symbols]))
    told = fetch_figures(names, decision, ask=ask, src=src)
    minutes(names, now_ms(), ask=ask)
    ends = {s: h["ts_ms"][-1] for s in names if (h := _coin(src, s)) is not None}
    if behind := [s for s in names if ends.get(s, 0) < decision - 2 * HOUR]:   # the hours in which Demo was off: now, not in the minute of the decision
        fetch_coins(behind, decision - HOUR, ask=ask, src=src)
    src._kept.clear()   # the payments that just came in must be seen
    ahead = Ahead(names, decision, hours, source=src)
    ahead.told, ahead.asked = told, set(symbols)
    return ahead


def after_hour(ahead: Ahead, *, ask: Optional[Binance] = None) -> Tuple[pa.Table, pa.Table, dict, Dict[str, np.ndarray], Dict[str, str]]:
    """(market, coins, bars, features of all hours, {coin: what went wrong})."""
    wrong = fetch_coins(ahead.names, ahead.at, ask=ask, src=ahead.src)
    ahead.unread = set(wrong)   # whose candles this reading did not get, whatever was said of them before the hour
    return (*ahead.finish(), {**ahead.told, **wrong})


# OKX's name of a coin, where the letters alone would give another coin's contract. A coin with a new name is a new coin.
OTHER_CONTRACT = {"LUNA": "LUNA2USDT"}   # OKX lists the new Terra; Binance's LUNAUSDT was the old one and ended on 13 May 2022


def contract(inst_id: str, at_ms: Optional[int] = None, root: Optional[Path] = None) -> Optional[Tuple[str, int]]:
    """(Binance's perpetual, coins in one of its units) for an OKX instrument at that moment: ('1000PEPEUSDT', 1000) for PEPE-USDT-SWAP. Only a contract
    that traded in the week before counts; None: Binance has none, or two fit and nobody can say which. Without a moment: in the last week of its own day
    candles, because the store is not brought up to date for every coin on the same day; a file that stopped two months before Bitcoin's is a dead coin's."""
    coin, root = inst_id.split("-")[0].upper(), root or wide.ROOT
    days = lambda name: sorted((root / "candles" / "1d" / f"binance-um_{name}").glob("*.parquet"))   # noqa: E731
    read = lambda paths: pa.concat_tables([pq.read_table(p, columns=["ts_ms", "volume"], partitioning=None) for p in paths])   # noqa: E731
    newest, found = None, []
    for name in [OTHER_CONTRACT[coin]] if coin in OTHER_CONTRACT else [f"{x}{coin}USDT" for x in ("", "1000", "1000000", "1M")]:
        files = days(name)
        if not files:
            continue
        t = read(files[-2:] if at_ms is None else files)
        ts, traded = t["ts_ms"].to_numpy(), t["volume"].to_numpy(zero_copy_only=False) > 0
        ends = at_ms
        if at_ms is None:
            newest = newest or int(read(days("BTCUSDT")[-1:])["ts_ms"][-1].as_py())
            ends = int(ts[-1])
            if newest - ends > 62 * DAY:
                continue
        if (traded & (ts <= ends) & (ts > ends - 7 * DAY)).any() and fh.kind_of(name, root) == "COIN":
            found.append((name, fh.base_of(name)[1]))
    return found[0] if len(found) == 1 else None


def busiest(moment: int, alive: int = 70, ask: Optional[Binance] = None) -> Tuple[List[str], bool, Dict[str, str]]:
    """Monthly dollar rank through the requested number of active coins, whether it is complete, and any unreadable coins."""
    from engine.backtest.bars import SKIP

    now = np.datetime64(int(moment), "ms").astype("datetime64[M]")
    first, last = (int(x.astype("datetime64[ms]").astype(np.int64)) for x in (now - np.timedelta64(1, "M"), now))
    stop, at, ask = last - DAY, moment // HOUR * HOUR, ask or Binance()
    path = LIVE / "busiest" / f"{now}.json"
    usd = _read_json(path, lambda v: all(type(x) in (int, float) and np.isfinite(x) and x >= 0 for x in v.values()))
    bad: Dict[str, str] = {}
    save = usd is None

    def check_bad() -> None:
        if len(bad) > 5:
            raise ConnectionError(f"the busiest coins are not known: {len(bad)} without an answer, first {next(iter(bad.items()))}"[:240])

    if usd is None:
        usd = {}
        year = str(np.datetime64(first, "ms").astype("datetime64[Y]"))

        def monthly(symbol: str) -> None:
            daily = wide.ROOT / "candles" / "1d" / f"binance-um_{symbol}" / f"{year}.parquet"
            saved, unreadable = {}, False
            try:
                table = pq.read_table(daily, columns=["ts_ms", "quote_volume"], partitioning=None)
                saved = {t: v for t, v in zip(table["ts_ms"].to_pylist(), table["quote_volume"].to_pylist())
                         if first <= t < stop and v is not None and np.isfinite(v) and v >= 0}
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError):
                unreadable = True
            if len(saved) != (stop - first) // DAY:
                rows = ask("/fapi/v1/klines", symbol=symbol, interval="1d", startTime=first, endTime=stop - 1, limit=31)
                if unreadable and not rows:
                    raise ValueError(f"{daily.name} is unreadable and the exchange returned no day candles")
                saved.update((int(r[0]), float(r[7])) for r in rows if first <= int(r[0]) < stop)
            if any(not np.isfinite(v) or v < 0 for v in saved.values()):
                raise ValueError("invalid daily dollar volume")
            usd[symbol] = sum(saved.values())

        bad = _each([s for s in fh.symbols(wide.ROOT, spot=False) if s not in SKIP], monthly, ask, 8)
        check_bad()
    ranked = [s for s in sorted(usd, key=lambda s: (-usd[s], s)) if usd[s] > 0]
    names, active = [], 0
    whole = True
    for symbol in ranked:
        if active >= alive:
            whole = False
            break
        try:
            rows = ask("/fapi/v1/klines", symbol=symbol, interval="1h", startTime=at - DAY, endTime=at - 1, limit=24)
            volume = [float(r[7]) for r in rows if at - DAY <= int(r[0]) < at]
            if any(not np.isfinite(v) or v < 0 for v in volume):
                raise ValueError("invalid hourly dollar volume")
            active += any(v > 0 for v in volume)
        except Exception as error:  # noqa: BLE001  continue ranking the other coins
            bad[symbol] = f"{type(error).__name__}: {str(error)[:200]}"
            check_bad()
            continue
        names.append(symbol)
    if save and not bad:
        atomic_write(path, json.dumps(usd))
    return names, whole, bad


if __name__ == "__main__":
    bad = refresh(sys.argv[1:])
    print(json.dumps(bad or "all well", indent=1))
    sys.exit(bool(bad))
