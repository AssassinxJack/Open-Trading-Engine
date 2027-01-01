"""B448: the market-wide history of the data store: gold, oil, dollar, rates, shares, VIX, M2, ETF, fear and
greed, stablecoins, network, market value, DVOL, calendar. Reads the desk's files, fetches the rest from free public
sources, writes with market_store. Nothing of the desk imports this.

    python -B -m engine.market.market_wide [job ...]     without a name: every job; it can run again and adds only what is new

known_ms is the publication, never the day the number is about. Where the real moment is unknown it is a late estimate
and the file's note says so. A revised series keeps in the store the value it had when it was first stored.
"""
from __future__ import annotations

import calendar
import csv
import datetime as dt
import io
import json
import math
import re
import struct
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.json as pajson
import requests

from engine.market import board_h6
from engine.market import market_store as store
from engine.market import source_links
from engine.market.board_h6_table import extract_release
from engine.market.extra_inputs import published
from tools.paths import folder as desk_folder

DESK = desk_folder("data")
ROOT = store.ROOT
M1, HOUR, DAY = 60_000, 3_600_000, 86_400_000
FIRST = 1_356_998_400_000   # 1 January 2013
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
CM = "https://community-api.coinmetrics.io/v4/"
CM_TERMS = "Coin Metrics community data, CC BY-NC 4.0 (not commercial), name the source"
US_TERMS = "US government, public domain"
FRED_TERMS = "FRED, free for own use, name the source"
LATE = "known_ms is a late estimate"
ETF_NOTE = (f"net flow in millions of US$, per fund and total; empty: no number or no fund yet. {LATE}: 12:00 UTC the next day, "
            "or when the desk first saw it if later")
TETHER = ". DefiLlama counts far too little USDT before April 2020 (about 1% of it in 2018): use coinmetrics_usdt for those years"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "market-data-store/1.0"   # a plain client name, nothing about the owner


def get(url, wait=2.0, method="GET", **kw):
    """One polite request. Only a busy server (5xx) is asked once more; a refusal ends the job."""
    for again in (True, False):
        time.sleep(wait)
        r = source_links.request(method, url, send=SESSION.request, timeout=90, **kw)
        if r.status_code < 500 or not again:
            break
        time.sleep(30)
    if r.status_code != 200:
        raise OSError(f"HTTP {r.status_code} from {url[:90]}")
    return r


def ms(day):
    """'2014-01-31' or '2014-01' as its first moment, UTC."""
    return calendar.timegm((int(day[:4]), int(day[5:7]), int(day[8:10] or 1), 0, 0, 0)) * 1000


def month_end(ts):
    d = dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=ts)
    return calendar.timegm((d.year + d.month // 12, d.month % 12 + 1, 1, 0, 0, 0)) * 1000


def num(cell):
    try:
        return float(str(cell).replace(",", ""))
    except ValueError:
        return None


def table(rows, known, names):
    """rows: (ts_ms, value, ...). known: ts_ms -> known_ms, or None when the second item of a row is known_ms."""
    rows = sorted(rows, key=lambda r: r[0])
    ts = [r[0] for r in rows]
    cols = {"ts_ms": pa.array(ts, pa.int64()),
            "known_ms": pa.array([known(t) for t in ts] if known else [r[1] for r in rows], pa.int64())}
    for i, name in enumerate(names, 1 if known else 2):
        cols[name] = pa.array([r[i] for r in rows], pa.int64() if name.endswith("_ms") else pa.float64())
    return pa.table(cols)


def put(t, kind, name, symbol, source, address, terms, note="", interval=None, add=True, **kw):
    t = t.filter(pc.greater_equal(t["ts_ms"], FIRST))
    if not len(t):
        raise ValueError(f"{kind}/{name}: no rows")
    store.write(t, kind, name, interval=interval, owner="b", symbol=symbol, source=source, address=address, terms=terms,
                note=note, add=add, root=ROOT, **kw)
    if kind != "market_cap":
        print(f"  {kind}/{name}: {len(t)} rows offered", flush=True)


def trim():
    """Take the rows before FIRST out of the files that are there, and the files that hold nothing else."""
    for path in sorted(ROOT.rglob("*.parquet")):
        about = store.info(path) if path.parent != ROOT else {}
        if about.get("owner") != "b":
            continue
        t = store.pq.read_table(path, partitioning=None).replace_schema_metadata(None)
        keep = t.filter(pc.greater_equal(t["ts_ms"], FIRST))
        if not len(keep):
            path.unlink()
        elif len(keep) < len(t):
            args = {k: about[k] for k in ("symbol", "source", "address", "terms", "note", "step_ms", "sparse", "inputs", "owner")}
            store.write(keep, about["kind"], path.stem, interval=None, may_shrink=True, root=ROOT, **args)


def lines(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def day_late(ts):
    return ts + DAY + 12 * HOUR


# ---- what the desk has -------------------------------------------------------------------------------------------

def desk_macro():
    for file, short, kind, what in (("DTWEXBGS", "usd", "dollar", "broad dollar index"), ("FRED_DFF", "fed_funds", "rates", "Fed funds"),
                                    ("FRED_DGS2", "us_2y", "rates", "2 years"), ("FRED_DGS10", "us_10y", "rates", "10 years"),
                                    ("SP500", "spx", "shares", "S&P 500 close"), ("VIXCLS", "vix", "vix", "VIX close")):
        series = file.removeprefix("FRED_")
        rows = [(ms(r["observation_date"]), num(r[series])) for r in lines(DESK / "macro" / f"{file}.csv")]
        put(table(rows, lambda t: published(short, t), ["value"]), kind, f"fred_{series.lower()}", series, "fred", FRED + series, FRED_TERMS,
            f"{what}. known_ms: the desk's rule for FRED's publication. Empty value: no row that day at the source."
            + (" Before 2019 calculated back by the Fed." if short == "usd" else ""))
    # the source stamps day D at its first minute and that number is about the day before: ts_ms is that day before
    rows = [(ms(r["observation_date"]) - DAY, num(r["FEARGREED"]), ms(r["observation_date"]))
            for r in lines(DESK / "macro" / "FEARGREED.csv")]
    put(table(rows, lambda t: t + DAY + HOUR, ["value", "stamp_ms"]), "sentiment", "alternative_fear_greed", "FEARGREED",
        "alternative.me", "https://api.alternative.me/fng/?limit=0", "free, name the source",
        "stamp_ms is the day the source gives; it comes out at 00:00 UTC of that day, so ts_ms is the day before. known_ms: an hour later",
        step_ms=DAY)
    rows = [(int(r["fetched_utc_ms"]), num(r["btc_dominance_pct"])) for r in lines(DESK / "macro" / "BTC_DOMINANCE.csv")]
    put(table(rows, lambda t: t, ["btc_dominance_pct"]), "market_cap", "coinpaprika_btc_dominance", "BTC", "coinpaprika",
        "https://api.coinpaprika.com/v1/global", "free for own use", "ts_ms and known_ms: the moment the desk asked, once a day")


def seen(cell):
    return int(cell) if (cell or "").strip().isdecimal() else 0


def desk_daily():
    for coin in ("USDT", "USDC"):
        rows = [(int(r["day_ms"]), max(day_late(int(r["day_ms"])), seen(r["fetched_ms"])), num(r["supply_usd"]))
                for r in lines(DESK / "macro" / f"STABLE_{coin}.csv")]
        put(table(rows, None, ["supply_usd"]), "stablecoins", f"defillama_{coin.lower()}", coin, "defillama",
            "https://stablecoins.llama.fi/stablecoincharts/all", "free, public",
            f"{LATE}: 12 hours after the day, or when the desk first saw it if later" + (TETHER if coin == "USDT" else ""), step_ms=DAY)
    for coin in ("btc", "eth"):
        body = lines(DESK / "etf" / f"farside_{coin}_flows.csv")
        funds = [c for c in body[0] if c not in ("date", "fetched_ms")]
        rows = [(ms(r["date"]), max(day_late(ms(r["date"])), seen(r["fetched_ms"])), *(num(r[c]) for c in funds)) for r in body]
        put(table(rows, None, [f"{c.lower()}_musd" for c in funds]), "etf", f"farside_{coin}_flows", coin.upper(), "farside",
            f"https://farside.co.uk/{'bitcoin' if coin == 'btc' else 'ethereum'}-etf-flow-all-data/", "free page, for own use",
            ETF_NOTE)
    head = ["AdrActCnt", "FlowInExNtv", "FlowOutExNtv", "TxCnt"]
    body = lines(DESK / "onchain" / "coinmetrics_btc_eth_daily.csv")
    for coin in ("btc", "eth"):
        rows = [(ms(r["time"]), max(day_late(ms(r["time"])), seen(r["fetched_ms"])), *(num(r[c]) for c in head))
                for r in body if r["asset"] == coin]
        put(table(rows, None, head), "network", f"desk_coinmetrics_{coin}", coin.upper(), "coinmetrics", CM, CM_TERMS,
            f"earlier historical observations may include revisions. {LATE}", step_ms=DAY)
    for path in sorted((DESK / "onchain").glob("blockchain_*.csv")):
        name = path.stem.removeprefix("blockchain_")
        rows = [(ms(r["date"]), num(r[name])) for r in lines(path)]
        put(table(rows, day_late, [name]), "network", f"desk_blockchain_{name}", "BTC", "blockchain.com",
            f"https://api.blockchain.info/charts/{name.replace('_', '-')}", "free, public",
            f"thinned by the source: about one row in four days. {LATE}: 12 hours after the day")
    names = ["binance_btc_usd", "binance_eth_usd"]
    rows = [(ms(r["date"]), *(num(r[c]) for c in names)) for r in lines(DESK / "onchain" / "defillama_binance_cex_balances.csv")]
    put(table(rows, day_late, names), "network", "defillama_binance_wallets", "BTC ETH", "defillama", "https://api.llama.fi",
        "free, public", f"{LATE}: 12 hours after the day", step_ms=DAY)


def desk_m2():
    for file, name, source, col, unit, days in (("ea_m2.csv", "desk_euro_area", "ecb", "m2_meur", "millions of euro", 35),
                                                ("jp_m2.csv", "desk_japan", "boj", "m2_100m_yen", "100 million yen", 20)):
        first, last = {}, {}
        for r in lines(DESK / "m2" / file):
            first.setdefault(r["observation_month"], r)
            last[r["observation_month"]] = r
        rows = [(ms(m), num(r[col]), int(r["seen_ms"]), num(last[m][col]), int(last[m]["seen_ms"])) for m, r in first.items()]
        put(table(rows, lambda t: month_end(t) + days * DAY, [col, "seen_ms", f"{col}_latest", "latest_seen_ms"]), "m2", name,
            "M2", source, f"the desk's data/m2/{file}", "free, name the source",
            f"{unit}. Revised later: seen_ms records when revised values were observed, not when initial values were published. {LATE}: {days} days after the month")
    rows = [(ms(r["observation_month"]), num(r["usd_per_eur"]), num(r["jpy_per_eur"])) for r in lines(DESK / "m2" / "fx_ecb_month.csv")]
    put(table(rows, lambda t: month_end(t) + 3 * DAY, ["usd_per_eur", "jpy_per_eur"]), "dollar", "ecb_month_average", "EUR", "ecb",
        "https://data-api.ecb.europa.eu/service/data/EXR", "free, name the source", "average of the month")
    for file, what, week in (("M2SL", "seasonally adjusted, month", False), ("M2NS", "not adjusted, month", False),
                             ("WM2NS", "not adjusted, week", True), ("M2", "seasonally adjusted, week, ended 2021", True)):
        rows = [(ms(r["observation_date"]), num(r[f"{file}_20261219"])) for r in lines(DESK / "dashboard_feeds" / f"{file}.csv")]
        put(table(rows, (lambda t: t + 60 * DAY) if week else (lambda t: month_end(t) + 35 * DAY), ["m2_busd"]), "m2",
            f"fred_us_{file.lower()}", file, "fred", FRED + file, FRED_TERMS,
            f"billions of US$, {what}. The source can revise historical values. {LATE}: "
            + ("60 days after the week began" if week else "35 days after the month"))


# ---- gold by the minute ------------------------------------------------------------------------------------------

def filled(t):
    """The source fills a minute without trade with the last close: open, high, low and close are all that close."""
    c = t["close"].combine_chunks()
    before = pa.concat_arrays([pa.nulls(1, c.type), c[:-1]])
    same = pc.and_(pc.equal(t["high"], t["low"]), pc.and_(pc.equal(t["open"], t["close"]), pc.equal(c, before)))
    return t.append_column("filled", pc.fill_null(same, False).cast(pa.int8()))


def candles(t, step=M1):
    return t.add_column(1, "known_ms", pc.add(t["ts_ms"], step))


def broker_ms(stamps):
    """The Hugging Face file has a broker's clock. Measured against Dukascopy's minutes, 2010 to 2025: Central European
    time until 8 May 2011, Eastern European time after it, both with Europe's summer time."""
    out, cache = [], {}
    for s in stamps:
        h = s[:13]
        if h not in cache:
            zone = ZoneInfo("Europe/Athens" if h >= "2011.05.08" else "Europe/Berlin")
            cache[h] = int(dt.datetime(int(h[:4]), int(h[5:7]), int(h[8:10]), int(h[11:13]), tzinfo=zone).timestamp()) * 1000
        out.append(cache[h] + int(s[14:16]) * M1)
    return pa.array(out, pa.int64())


def gold():
    feeds = DESK / "dashboard_feeds"
    schema = pa.schema([("ts_ms", pa.int64()), *((c, pa.float64()) for c in ("open", "high", "low", "close"))])
    with zipfile.ZipFile(feeds / "dukascopy.zip") as z:
        for side in ("bid", "ask"):
            raw = [z.read(n) for n in sorted(z.namelist()) if re.search(rf"/{side}/m1/xauusd_{side}_m1_\d{{4}}_\d\d\.csv$", n)]
            if side == "bid":
                with zipfile.ZipFile(feeds / "dukascopy-bid-extension.zip") as more:
                    raw.append(more.read("xauusd_bid_m1_extension.csv"))
            parts = [pacsv.read_csv(io.BytesIO(r)) for r in raw]
            t = pa.concat_tables([p.rename_columns(["ts_ms", *p.column_names[1:]]).select(schema.names).cast(schema) for p in parts])
            put(candles(filled(t)), "gold", f"dukascopy_XAUUSD_{side}", "XAUUSD", "dukascopy", "https://www.dukascopy.com (desk copy)",
                "Dukascopy history, free for own use",
                "filled 1: the source repeats the last close, no trade (weekends too), up to 19 Oct 2026; after that such minutes are left out",
                interval="1m", step_ms=M1, sparse=True)
    t = pajson.read_json(feeds / "gold.jsonl", read_options=pajson.ReadOptions(block_size=1 << 26),
                         parse_options=pajson.ParseOptions(explicit_schema=pa.schema([("Date", pa.string())])))
    t = t.filter(pc.greater_equal(t["Date"], "2010.01.04"))
    t = pa.table({"ts_ms": broker_ms(t["Date"].to_pylist()),
                  **{c.lower(): t[c].cast(pa.float64()) for c in ("Open", "High", "Low", "Close", "Volume")}})
    put(candles(t), "gold", "huggingface_XAUUSD", "XAUUSD", "huggingface", "Hugging Face public gold candles", "check the dataset's terms",
        "broker clock turned into UTC, measured against Dukascopy",
        interval="1m", step_ms=M1, sparse=True)
    with zipfile.ZipFile(feeds / "sepaul.zip") as z:
        for tag, file, minutes in (("1m", "m1", 1), ("5m", "m5", 5), ("10m", "m10", 10), ("15m", "m15", 15), ("30m", "m30", 30), ("1h", "h1", 60)):
            t = pacsv.read_csv(io.BytesIO(z.read(f"xauusd_{file}.csv")))
            t = pa.table({"ts_ms": pc.multiply(t["time"].cast(pa.timestamp("s")).cast(pa.int64()), 1000),
                          **{c: t[c].cast(pa.float64()) for c in t.column_names[1:]}})
            put(candles(t, minutes * M1), "gold", "sepaul_XAUUSD", "XAUUSD", "sepaul", "desk copy sepaul.zip", "check the dataset's terms",
                "clock is UTC, measured against Dukascopy", interval=tag, step_ms=minutes * M1, sparse=True)


# ---- shares, rates, dollar, oil, silver --------------------------------------------------------------------------

def us_day(text):
    """'12/28/2026' in ms."""
    return ms(f"{text[6:]}-{text[:2]}-{text[3:5]}")


def cboe():
    for sym, kind in (("SPX", "shares"), ("VIX", "vix")):
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"
        body = list(csv.reader(io.StringIO(get(url).text)))
        names = ["close"] if len(body[0]) == 2 else [c.lower() for c in body[0][1:]]
        put(table([(us_day(r[0]), *map(num, r[1:])) for r in body[1:] if r], lambda t: t + DAY, names), kind, f"cboe_{sym.lower()}", sym,
            "cboe", url, "public file, own use", "known_ms: midnight UTC after the close in New York")


def treasury():
    base = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
    got, names, now = {}, [], time.gmtime().tm_year
    done = (ROOT / "rates" / "treasury_curve.parquet").exists()
    for year in range(now if done else 2013, now + 1):
        try:
            text = get(f"{base}{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv").text
        except OSError as error:
            if year < now or "HTTP 404" not in str(error):
                raise
            continue   # the first days of January: this year has no file yet
        for r in csv.DictReader(io.StringIO(text)):
            day = us_day(r.pop("Date"))
            got[day] = {"y_" + k.lower().replace(" ", "").replace(".", "_"): num(v) for k, v in r.items()}
            names += [k for k in got[day] if k not in names]
    if not got:
        return
    if done:
        names = [c for c in store.read("rates", "treasury_curve", root=ROOT).column_names if c not in ("ts_ms", "known_ms")]
    put(table([(t, *(r.get(c) for c in names)) for t, r in got.items()], lambda t: published("us_10y", t), names), "rates", "treasury_curve",
        "US yields", "us_treasury", base, US_TERMS, f"percent a year per term. {LATE}: 22:00 UTC the next working day")


def fed_funds():
    base, rows = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json", []
    for year in range(2013, time.gmtime().tm_year + 1):
        rows += [(ms(r["effectiveDate"]), *(num(r.get(k)) for k in ("percentRate", "targetRateFrom", "targetRateTo")))
                 for r in get(f"{base}?startDate={year}-01-01&endDate={year}-12-31").json()["refRates"]]
    put(table(rows, lambda t: published("fed_funds", t), ["rate", "target_low", "target_high"]), "rates", "nyfed_fed_funds", "EFFR",
        "newyorkfed", base, "New York Fed, free, name the source", f"{LATE}: 22:00 UTC the next working day")


def dollar():
    url = "https://www.federalreserve.gov/releases/h10/summary/jrxwtfb_nb.htm"
    months = {m.upper(): i for i, m in enumerate(calendar.month_abbr) if m}
    page = lambda u: [(ms(f"{19 if int(y) > 90 else 20}{y}-{months[m]:02d}-{int(d):02d}"), num(v)) for d, m, y, v in   # noqa: E731
                      re.findall(r"(\d{1,2})-([A-Z]{3})-(\d\d)\s*</th>\s*<td[^>]*>\s*([^<]*?)\s*</td>", get(u).text)]
    rows = page(url)
    put(table(rows, lambda t: published("usd", t), ["value"]), "dollar", "fed_broad_index", "DTWEXBGS", "federalreserve", url, US_TERMS,
        f"broad dollar index. Before 2019 calculated back by the Fed. {LATE}: Monday 21:30 UTC after its week")
    if not (ROOT / "dollar" / "fed_broad_index_goods.parquet").exists():   # it ended on 25 January 2019
        old = "https://www.federalreserve.gov/releases/h10/summary/indexb_b.htm"
        put(table(page(old), lambda t: published("usd", t), ["value"]), "dollar", "fed_broad_index_goods", "DTWEXB", "federalreserve", old, US_TERMS,
            f"the broad dollar index as the Fed published it until 28 January 2019 (weights of goods trade only). {LATE}: Monday 21:30 UTC after its week")
    url = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
    with zipfile.ZipFile(io.BytesIO(get(url).content)) as z:
        body = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode())))
    cur = ["USD", "JPY", "CNY", "GBP", "CHF"]
    put(table([(ms(r["Date"]), *(num(r[c]) for c in cur)) for r in body], lambda t: t + DAY, [f"{c.lower()}_per_eur" for c in cur]),
        "dollar", "ecb_reference_rates", "EUR", "ecb", url, "ECB, free, name the source", "set in the afternoon; known_ms: midnight UTC after it")


def biff(b):
    """{(sheet, row, column): number} of an old Excel file (BIFF8); only the numbers, that is all the oil files need."""
    def u(f, o):
        return struct.unpack_from("<" + f, b, o)

    size, fat = 1 << u("H", 30)[0], []
    for s in u("109I", 76):
        if s < 0xFFFFFFFA:
            fat += u(f"{size // 4}I", 512 + s * size)

    def chain(s):
        out = b""
        while s < 0xFFFFFFFA:
            out, s = out + b[512 + s * size:512 + (s + 1) * size], fat[s]
        return out

    def packed(v):
        x = (v >> 2) - (1 << 30 if v >> 31 else 0) if v & 2 else struct.unpack("<d", struct.pack("<Q", (v & ~3) << 32))[0]
        return x / 100 if v & 1 else x

    names, book = chain(u("I", 48)[0]), b""
    for i in range(0, len(names), 128):
        if names[i:i + max(struct.unpack_from("<H", names, i + 64)[0] - 2, 0)].decode("utf-16le", "ignore") == "Workbook":
            book = chain(struct.unpack_from("<I", names, i + 116)[0])
    out, i, sheet_no = {}, 0, -2
    while i + 4 <= len(book):
        kind, n = struct.unpack_from("<HH", book, i)
        r, i = book[i + 4:i + 4 + n], i + 4 + n
        if kind == 0x809:
            sheet_no += 1
        elif kind == 0x203:
            row, col, _, v = struct.unpack("<HHHd", r)
            out[sheet_no, row, col] = v
        elif kind == 0x27E:
            row, col, _, v = struct.unpack("<HHHI", r)
            out[sheet_no, row, col] = packed(v)
        elif kind == 0xBD:
            row, col = struct.unpack_from("<HH", r)
            for k in range((n - 6) // 6):
                out[sheet_no, row, col + k] = packed(struct.unpack_from("<I", r, 6 + 6 * k)[0])
    return out


def oil():
    for code, name in (("RWTCd", "wti"), ("RBRTEd", "brent")):
        url = f"https://www.eia.gov/dnav/pet/hist_xls/{code}.xls"
        c = biff(get(url).content)
        rows = [((int(v) - 25_569) * DAY, c.get((1, r, 1))) for (s, r, col), v in c.items() if s == 1 and col == 0]
        put(table(rows, lambda t: t + 8 * DAY, ["usd_per_barrel"]), "oil", f"eia_{name}", name.upper(), "eia", url, US_TERMS,
            f"spot price of the day. {LATE}: 8 days, the source comes out once a week")


def sheet(raw, i):
    """The rows of sheet i of an .xlsx as {column letter: text}."""
    ns, out = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}", []
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        words = ["".join(t.text or "" for t in s.iter(ns + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        for row in ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml")).iter(ns + "row"):
            cells = {}
            for c in row.iter(ns + "c"):
                v = c.find(ns + "v")
                if v is not None:
                    cells[re.sub(r"\d", "", c.get("r"))] = words[int(v.text)] if c.get("t") == "s" else v.text
            out.append(cells)
    return out


def worldbank():
    page = get("https://www.worldbank.org/en/research/commodity-markets").text
    url = re.search(r"https://[^\" ]+CMO-Historical-Data-Monthly\.xlsx", page)[0]
    body = sheet(get(url).content, 2)
    want = {"Gold": "gold_usd_oz", "Silver": "silver_usd_oz", "Platinum": "platinum_usd_oz", "Copper": "copper_usd_t",
            "Crude oil, Brent": "brent_usd_bbl", "Crude oil, WTI": "wti_usd_bbl", "Natural gas, US": "gas_us_usd_mmbtu"}
    cols = {v.strip(): c for c, v in next(r for r in body if "Gold" in r.values()).items()}
    rows = [(ms(r["A"].replace("M", "-")), *(num(r.get(cols[w])) for w in want)) for r in body if re.fullmatch(r"\d{4}M\d\d", r.get("A", ""))]
    put(table(rows, lambda t: month_end(t) + 7 * DAY, list(want.values())), "commodities", "worldbank_month", "Pink Sheet", "worldbank", url,
        "CC BY 4.0", f"average of the month. May be revised later. {LATE}: 7 days after the month")


# ---- M2 ----------------------------------------------------------------------------------------------------------

LAGS = 24


def before(month, k):
    n = int(month[:4]) * 12 + int(month[5:7]) - 1 - k
    return f"{n // 12}-{n % 12 + 1:02d}"


def vintages(releases):
    """releases: [(moment, known_ms, {month 'YYYY-MM': value})] in order, each the whole table as it stood then.
    Gives (one row per release: its newest month and the 24 before it, one row per month: its first published value).
    A month that was already out at the first release has no first value here and is left out."""
    wide, first, old = [], {}, None
    for at, known, levels in releases:
        have = {m: v for m, v in levels.items() if v is not None}
        top = max(have)
        wide.append((at, known, ms(top), *(have.get(before(top, k)) for k in range(LAGS + 1))))
        for month in have if old else ():
            if month > old:
                first.setdefault(month, (ms(month), known, have[month]))
        old = max(old or top, top)
    return wide, list(first.values())


def put_vintages(releases, name, source, address, terms, unit, note):
    wide, first = vintages(releases)
    put(table(wide, None, ["month_ms", *(f"m2_{k}" for k in range(LAGS + 1))]), "m2", f"{name}_releases", "M2", source, address, terms,
        f"{unit}. One row per release, as it was published then: month_ms the newest month, m2_0 its value, m2_12 the value a year "
        f"before in the same release. {note}")
    put(table(first, None, ["m2"]), "m2", f"{name}_first", "M2", source, address, terms,
        f"{unit}. Per month the first published value, never revised. {note}")


H6 = "https://www.federalreserve.gov/releases/h6/"


def h6_months(body, day):
    """The desk's reader, also for the pages before 2019, whose units stand inside the title of table 1."""
    if b"tableunit" not in body and re.search(rb'id="t1tg1".{0,400}?Money Stock Measures\.\s+Billions of dollars\.', body, re.S):
        body = body.replace(b'<table id="t1tg1"', b'<span class="tableunit">Money Stock Measures. Billions of dollars.</span><table id="t1tg1"', 1)
    return {f"{o.month:%Y-%m}": None if o.value is None else float(o.value) for o in extract_release(body, day)}


def m2_us():
    got = {}
    if (ROOT / "m2" / "us_releases.parquet").exists():
        for r in store.read("m2", "us_releases", root=ROOT).to_pylist():
            top = time.strftime("%Y-%m", time.gmtime(r["month_ms"] / 1000))
            got[time.strftime("%Y-%m-%d", time.gmtime(r["ts_ms"] / 1000))] = {before(top, k): r[f"m2_{k}"] for k in range(LAGS + 1)}
    file = DESK / "m2" / "us_board_h6.json"
    if not file.exists():   # a new PC
        try:
            board_h6.refresh(DESK)
        except (RuntimeError, ValueError) as e:   # what did come in is saved; the daily update takes the rest
            if not file.exists():
                raise
            print(f"  {e}", flush=True)
    desk = json.loads(file.read_text(encoding="utf-8"))["releases"]
    got.update({d: r["months"] for d, r in desk.items() if r["months"]})
    thursday = dt.date(2014, 1, 2)
    while thursday.isoformat() < min(desk):   # before the desk's releases: one page a week, only the weeks not in the store
        near = [thursday + dt.timedelta(days=k) for k in (0, 1, -1)]   # a holiday moves it to Friday or Wednesday
        if not any(d.isoformat() in got for d in near):
            for day in near:
                time.sleep(2)
                r = SESSION.get(f"{H6}{day:%Y%m%d}/", timeout=90)
                if r.status_code == 200:
                    for said in near:   # twice the page names another day than its address: the later one counts
                        try:
                            got[max(day, said).isoformat()] = h6_months(r.content, said)
                            break
                        except ValueError as e:
                            print(f"  H.6 page of {day}: {e}", flush=True)
                    break
                if r.status_code != 404:
                    raise OSError(f"HTTP {r.status_code} from the Fed at {day}")
            else:
                print(f"  no H.6 page in the week of {thursday}", flush=True)
        thursday += dt.timedelta(days=7)
    put_vintages([(ms(d), ms(d) + DAY, got[d]) for d in sorted(got)], "us", "federalreserve", H6, US_TERMS, "billions of US$, seasonally adjusted",
                 "ts_ms of a release: its day; known_ms: midnight UTC after it")


def m2_euro():
    base = "https://data-api.ecb.europa.eu/service/data/"
    url = base + "RTD/M.S0.Y.M_M2_V_NC.E?startPeriod=2010-01&includeHistory=true"   # a release shows 24 months back
    tree = ET.fromstring(get(url, headers={"Accept": "application/vnd.sdmx.genericdata+xml;version=2.1"}).content)
    g, steps = "{http://www.sdmx.org/resources/sdmxml/schemas/v2_1/data/generic}", []
    for ds in tree.iter("{http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message}DataSet"):
        obs = {}
        for o in ds.iter(g + "Obs"):
            v = o.find(g + "ObsValue")
            obs[o.find(g + "ObsDimension").get("value")] = None if v is None else num(v.get("value"))
        gone = ds.get("action") == "Delete"
        at = dt.datetime.fromisoformat(ds.get("validToDate" if gone else "validFromDate"))
        steps.append((int(at.timestamp() * 1000), gone, obs))
    state, releases = {}, {}
    for at, gone, obs in sorted(steps, key=lambda s: (s[0], not s[1])):
        state = {m: v for m, v in state.items() if m not in obs} if gone else {**state, **obs}
        releases[at] = state
    put_vintages([(at, at, s) for at, s in releases.items() if any(v is not None for v in s.values())], "euro_area", "ecb", url,
                 "ECB real-time database, free, name the source", "millions of euro",
                 "ts_ms of a release and known_ms: the moment the ECB froze its database, some days after the press release. Ends in June 2025")
    url = base + "BSI/M.U2.Y.V.M20.X.1.U2.2300.Z01.E?format=csvdata&detail=dataonly&startPeriod=2013-01"
    rows = [(ms(r["TIME_PERIOD"]), num(r["OBS_VALUE"])) for r in csv.DictReader(io.StringIO(get(url).text))]
    put(table(rows, lambda t: month_end(t) + 35 * DAY, ["m2"]), "m2", "euro_area_latest", "M2", "ecb", url, "ECB, free, name the source",
        f"millions of euro, adjusted. Revised later: the value on the day it was fetched. {LATE}: 35 days after the month")
    put_seen("euro_area", {time.strftime("%Y-%m", time.gmtime(t / 1000)): v for t, v in rows if v is not None}, "ecb", url, "ECB, free, name the source", "millions of euro")


def put_seen(name, months, source, address, terms, unit):
    """What one fetch told, as one publication: the newest month and the months a quarter and a year before it, all from this same answer. A row is
    added when a new month is there; known_ms is the moment we saw it."""
    path, top = ROOT / "m2" / f"{name}_seen.parquet", max(months)
    if path.exists() and store.read("m2", f"{name}_seen", root=ROOT)["month_ms"][-1].as_py() >= ms(top):
        return
    now = int(time.time() * 1000)
    put(table([(now, now, ms(top), *(months.get(before(top, k)) for k in (0, 3, 12)))], None, ["month_ms", "m2_0", "m2_3", "m2_12"]), "m2", f"{name}_seen", "M2", source, address, terms,
        f"{unit}. One row per new month, all its numbers out of the same answer; ts_ms and known_ms: when it was first seen here")


def m2_asia():
    url = "https://www.stat-search.boj.or.jp/api/v1/getDataCode?format=csv&lang=en&db=MD02&code=MAM1NAM2M2MO&startDate=201301"
    rows = [(ms(f"{r[6][:4]}-{r[6][4:]}"), num(r[7])) for r in csv.reader(io.StringIO(get(url).text)) if r and r[0] == "MAM1NAM2M2MO"]
    put(table([r for r in rows if r[1] is not None], lambda t: month_end(t) + 20 * DAY, ["m2"]), "m2", "japan_latest", "M2", "boj", url,
        "Bank of Japan, free, name the source",
        f"100 million yen, month average, not adjusted. Revised later: the value on the day it was fetched. {LATE}: 20 days after the month")
    put_seen("japan", {time.strftime("%Y-%m", time.gmtime(t / 1000)): v for t, v in rows if v is not None}, "boj", url, "Bank of Japan, free, name the source", "100 million yen")
    for code, name, unit in (("IMF/IFS/M.CN.35L___XDC", "china_imf", "millions of yuan"), ("NBS/M_A0D01/A0D0101", "china_nbs", "100 million yuan")):
        url = f"https://api.db.nomics.world/v22/series/{code}?observations=1"
        d = get(url).json()["series"]["docs"][0]
        rows = [(ms(p), num(v)) for p, v in zip(d["period"], d["value"], strict=True) if num(v) is not None]
        put(table(rows, lambda t: month_end(t) + 25 * DAY, ["m2"]), "m2", name, "M2", code.split("/")[0].lower(), url,
            "DBnomics, free, name the source",
            f"{unit}, end of month. Revised later. {LATE}: 25 days after the month, when China's central bank has published")


# ---- crypto as a whole -------------------------------------------------------------------------------------------

def cm_series(**params):
    """{asset: {day ms: {metric: value}}} of every page."""
    out = {}
    got = get(CM + "timeseries/asset-metrics", 1.0, params={"frequency": "1d", "page_size": 10000, "paging_from": "start", **params}).json()
    while True:
        for r in got["data"]:
            out.setdefault(r["asset"], {})[ms(r["time"])] = {k: num(v) for k, v in r.items() if k not in ("asset", "time") and "-status" not in k}
        if "next_page_url" not in got:
            return out
        got = get(got["next_page_url"], 1.0).json()


def cm_catalog(**query):
    """{asset: [its free day metrics]}"""
    return {a["asset"]: [m["metric"] for m in a["metrics"] if any(f["frequency"] == "1d" for f in m["frequencies"])]
            for a in get(CM + "catalog-v2/asset-metrics", params={"page_size": 10000, **query}).json()["data"]}


def network():
    for coin, metrics in cm_catalog(assets="btc,eth").items():
        names = sorted(m for m in metrics if not m.startswith(("ReferenceRate", "Asset")))
        days = cm_series(assets=coin, metrics=",".join(names))[coin]
        put(table([(t, *(r.get(n) for n in names)) for t, r in days.items()], day_late, names), "network", f"coinmetrics_{coin}", coin.upper(),
            "coinmetrics", CM, CM_TERMS,
            f"every free day measure of the source. Calculated back and revised by the source. {LATE}: 12 hours after the day", step_ms=DAY)
    for coin, days in cm_series(assets="usdt,usdc", metrics="SplyCur").items():
        put(table([(t, r["SplyCur"]) for t, r in days.items()], day_late, ["supply"]), "stablecoins", f"coinmetrics_{coin}", coin.upper(),
            "coinmetrics", CM, CM_TERMS, f"coins in circulation. {LATE}: 12 hours after the day", step_ms=DAY)


def blockchain():
    for chart in ("n-transactions", "n-unique-addresses", "hash-rate", "miners-revenue", "estimated-transaction-volume-usd", "market-cap"):
        url = f"https://api.blockchain.info/charts/{chart}?timespan=all&format=csv&sampled=false"
        rows = {ms(r[0]): num(r[1]) for r in csv.reader(io.StringIO(get(url, 5.0).text)) if len(r) == 2}
        name = chart.replace("-", "_")
        put(table(list(rows.items()), day_late, [name]), "network", f"blockchain_{name}", "BTC", "blockchain.com", url,
            "free, public", f"{LATE}: 12 hours after the day", step_ms=DAY)


def market_cap():
    cols = {"CapMrktCurUSD": "market_cap_usd", "CapMrktEstUSD": "market_cap_estimate_usd"}
    have = {p.stem.removeprefix("coinmetrics_"): p.stem for p in (ROOT / "market_cap").glob("coinmetrics_*.parquet")}
    newest = max((store.read("market_cap", n, columns=["ts_ms"], root=ROOT)["ts_ms"][-1].as_py() for n in have.values()), default=0)
    got = {}
    for metric, col in cols.items():
        assets = sorted(cm_catalog(metrics=metric))
        since = {"start_time": time.strftime("%Y-%m-%d", time.gmtime(max(newest / 1000 - 3 * 86_400, 0)))}
        for group, more in (([a for a in assets if a not in have], {}), ([a for a in assets if a in have], since)):
            for i in range(0, len(group), 50):
                for a, days in cm_series(assets=",".join(group[i:i + 50]), metrics=metric, **more).items():
                    for t, r in days.items():
                        got.setdefault(a, {}).setdefault(t, {})[col] = r[metric]
    for a, days in got.items():
        put(table([(t, *(r.get(c) for c in cols.values())) for t, r in days.items()], day_late, list(cols.values())),
            "market_cap", f"coinmetrics_{a}", a.upper(), "coinmetrics", CM, CM_TERMS,
            f"US$; the estimate uses the supply the project itself reports. Calculated back by the source. {LATE}: 12 hours after the day", step_ms=DAY)
    print(f"  market_cap: {len(got)} coins", flush=True)


def stablecoins():
    url, today = "https://stablecoins.llama.fi/stablecoincharts/all", int(time.time()) * 1000 // DAY * DAY
    rows = [(int(r["date"]) * 1000, num(r["totalCirculatingUSD"].get("peggedUSD"))) for r in get(url).json()]
    put(table([r for r in rows if r[0] < today], day_late, ["supply_usd"]), "stablecoins", "defillama_all_usd", "all", "defillama", url,
        "free, public", f"all dollar coins together. Calculated back by the source. {LATE}: 12 hours after the day{TETHER}", step_ms=DAY)


def dvol():
    base, now = "https://www.deribit.com/api/v2/public/get_volatility_index_data", int(time.time() * 1000)
    for coin in ("BTC", "ETH"):
        at, rows = 1_616_544_000_000, {}   # 24 March 2021, the first hour there is
        if (ROOT / "dvol" / "1h" / f"deribit_{coin}").is_dir():
            at = store.read("dvol", f"deribit_{coin}", "1h", columns=["ts_ms"], root=ROOT)["ts_ms"][-1].as_py()
        while at < now:
            to = at + 900 * HOUR
            for r in get(f"{base}?currency={coin}&resolution=3600&start_timestamp={at}&end_timestamp={to}", 1.0).json()["result"]["data"]:
                if r[0] + HOUR <= now:
                    rows[r[0]] = r
            at = to
        put(table(list(rows.values()), lambda t: t + HOUR, ["open", "high", "low", "close"]), "dvol", f"deribit_{coin}", coin, "deribit", base,
            "public interface, free", interval="1h", step_ms=HOUR)


def grayscale():
    tags = {"NetAssetValuePerShare": "nav_per_share_usd", "SharesOutstanding": "shares", "InvestmentOwnedBalanceContracts": "coins",
            "AssetsNet": "net_assets_usd"}
    for cik, coin in (("0001588489", "BTC"), ("0001725210", "ETH")):
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        facts, days = get(url).json()["facts"]["us-gaap"], {}
        for tag, col in tags.items():
            for r in sorted((r for unit in facts[tag]["units"].values() for r in unit), key=lambda r: r["filed"]):
                days.setdefault(r["end"], {}).setdefault(col, (r["filed"], float(r["val"])))
        rows = [(ms(end), max(ms(f) for f, _ in d.values()) + DAY, *(d.get(c, (0, None))[1] for c in tags.values())) for end, d in days.items()]
        put(table(rows, None, list(tags.values())), "etf", f"sec_grayscale_{coin.lower()}", coin, "sec", url, US_TERMS,
            "per end of quarter, the first filed value (a share split changes the count of shares). known_ms: midnight UTC after the last of these filings")


# ---- calendar and economic numbers -------------------------------------------------------------------------------

def fomc_planned():
    """The Fed's planned meetings, times only: the statement comes at 14:00 in New York on the last day. announced_ms: its calendar of a year is out
    before 1 December of the year before. A meeting of one day or a vote without one was not planned."""
    url = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
    months, rows = {m: i for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}, set()
    for part in re.split(r"(?=\b20\d\d FOMC Meetings)", get(url).text)[1:]:
        for month, days in re.findall(r'fomc-meeting__month[^>]*><strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<', part, re.S):
            m = re.fullmatch(r"\s*(\d+)-(\d+)\*?\s*", days)
            if m:
                at = dt.datetime(int(part[:4]), months[month.split("/")[-1].strip()[:3]], int(m[2]), 14, tzinfo=ZoneInfo("America/New_York"))
                rows.add((int(at.timestamp()) * 1000, ms(f"{int(part[:4]) - 1}-12-01")))
    planned = table(rows, lambda t: t, ["announced_ms"])
    if len(planned) and (ROOT / "calendar" / "fomc_planned.parquet").exists():
        old = store.read("calendar", "fomc_planned", end_ms=planned["ts_ms"][0].as_py(), root=ROOT)
        planned = pa.concat_tables([old, planned])
    put(planned, "calendar", "fomc_planned", "FOMC", "federalreserve", url, US_TERMS,
        "planned meetings, the moment of the statement. announced_ms: 1 December of the year before, by then the calendar of that year was out", add=False, may_shrink=True)


def calendars():
    base, days, now = "https://www.federalreserve.gov", {}, time.gmtime().tm_year
    for page in [f"fomchistorical{y}" for y in range(2014, now - 5)] + ["fomccalendars"]:
        try:
            text = get(f"{base}/monetarypolicy/{page}.htm").text
        except OSError as error:
            if page != f"fomchistorical{now - 6}" or "HTTP 404" not in str(error):
                raise
            continue   # made in the course of the year; until then that year still stands on fomccalendars
        for path, d in re.findall(r'href="(?:https://www\.federalreserve\.gov)?(/newsevents/press[^"]*?(\d{8})a1?\.htm)"', text):
            if "monetary" in path:
                days.setdefault(d, path)
    done, rows = set(), []
    if (ROOT / "calendar" / "fed_statements.parquet").exists():
        done = {time.strftime("%Y%m%d", time.gmtime(t / 1000 - 6 * 3600)) for t in store.read("calendar", "fed_statements", root=ROOT)["ts_ms"].to_pylist()}
    for d, path in sorted(days.items()):
        if d not in done:
            said = re.search(r"For release at (\d+):(\d\d) ([ap])\.?m", get(base + path).text, re.I)
            h, m = (int(said[1]) % 12 + 12 * (said[3].lower() == "p"), int(said[2])) if said else (14, 0)
            at = dt.datetime(int(d[:4]), int(d[4:6]), int(d[6:]), h, m, tzinfo=ZoneInfo("America/New_York"))
            rows.append((int(at.timestamp()) * 1000, float(bool(said))))
    if rows:
        put(table(rows, lambda t: t, ["time_on_page"]), "calendar", "fed_statements", "FOMC", "federalreserve",
            base + "/monetarypolicy/fomccalendars.htm", US_TERMS,
            "the moment of each statement of the Fed. time_on_page 0: the page names no time, 14:00 New York taken. The date itself was known long before")
    url, now_ms = "https://apps.bea.gov/API/signup/release_dates.json", int(time.time() * 1000)
    got = get(url).json()
    for key, name in (("Gross Domestic Product", "bea_gdp"), ("Personal Income and Outlays", "bea_income_and_pce")):
        at = {int(dt.datetime.fromisoformat(s).timestamp() * 1000) for s in got[key]["release_dates"]}
        put(table([(t,) for t in at if t <= now_ms], lambda t: t, []), "calendar", name, key, "bea", url, US_TERMS,
            "moments of release; the source starts in 2025")


def jobs_known(t):
    # the government was shut: the numbers of September and October 2025 came on 20 Nov and 16 Dec 2025
    return month_end(t) + (55 if t in (ms("2025-09"), ms("2025-10")) else 40) * DAY


def economy():
    base, late = "https://www.philadelphiafed.org", f"{LATE}: 40 days after the month (55 for September and October 2025)"
    for page, file, name, unit in (("employ", "employ_level", "jobs", "change of jobs in a month, thousands"),
                                   ("pcpi", "pcpi", "cpi", "consumer prices, change in a month as a percentage a year")):
        text = get(f"{base}/surveys-and-data/real-time-data-research/{page}").text
        link = base + re.search(rf'href="([^"]*{file}_first_second_third\.xlsx[^"]*)"', text)[1].replace("&amp;", "&")
        rows = [(ms(r["A"].replace(":", "-")), num(r.get("B"))) for r in sheet(get(link).content, 2) if re.fullmatch(r"\d{4}:\d\d", r.get("A", ""))]
        put(table(rows, jobs_known, ["first_release"]), "economy", f"philadelphiafed_us_{name}_first", page.upper(), "philadelphiafed",
            link.split("?")[0], "Philadelphia Fed, free, name the source", f"{unit}, as first published. {late}")
    url, got = "https://api.bls.gov/publicAPI/v1/timeseries/data/", {}
    series = {"CUUR0000SA0": "cpi", "CUSR0000SA0L1E": "cpi_core", "LNS14000000": "unemployment", "CES0000000001": "jobs"}
    for a in range(2013, time.gmtime().tm_year + 1, 10):
        for s in get(url, method="POST", json={"seriesid": list(series), "startyear": str(a), "endyear": str(a + 9)}).json()["Results"]["series"]:
            got.setdefault(s["seriesID"], []).extend((ms(f"{r['year']}-{r['period'][1:]}"), num(r["value"])) for r in s["data"] if r["period"] != "M13")
    for code, rows in got.items():
        put(table(rows, jobs_known, ["value"]), "economy", f"bls_us_{series[code]}", code, "bls", url, US_TERMS,
            ("Not adjusted for the season, not revised. " if code == "CUUR0000SA0" else "Revised later: the value on the day it was fetched. ") + late)


# ---- Additional data sources

YAHOO = {   # kind: symbols; the name in the store is the symbol without its marks
    "etf": "GLD IAU GLDM SLV SPY QQQ DIA IWM VTI TLT UUP USO BITO IBIT FBTC BITB ARKB TBIT BTCO EZBC BRRR HODL BTCW MSBT GBTC BTC "
           "ETHA ETHB FETH ETHW TETH ETHV QETH EZET MSSE ETHE ETH",
    "shares": "^IXIC ^NDX ^GSPC ^DJI ^RUT ES=F NQ=F", "dollar": "DX-Y.NYB", "commodities": "GC=F SI=F CL=F BZ=F"}


def yahoo():
    base, end = "https://query1.finance.yahoo.com/v8/finance/chart/", int(time.time()) // 86_400 * 86_400
    new_york, names = ZoneInfo("America/New_York"), ["open", "high", "low", "close", "volume"]
    for kind, symbols in YAHOO.items():
        for sym in symbols.split():
            url = f"{base}{requests.utils.quote(sym)}?period1={FIRST // 1000}&period2={end}&interval=1d&events=div%2Csplit"
            got = get(url).json()["chart"]["result"][0]
            q, days = got["indicators"]["quote"][0], {}
            for i, t in enumerate(got["timestamp"]):
                if q["close"][i] is not None:   # a day without a price is a hole
                    at = dt.datetime.fromtimestamp(t, new_york)
                    days[ms(at.strftime("%Y-%m-%d"))] = (*(None if q[n][i] is None else float(q[n][i]) for n in names),
                                                         got["indicators"]["adjclose"][0]["adjclose"][i])
            cuts = [(ms(f"{dt.datetime.fromtimestamp(x['date'], new_york):%Y-%m-%d}"), x["numerator"] / x["denominator"]) for x in got.get("events", {}).get("splits", {}).values()]
            days = {t: (*v, v[3] * math.prod(k for at, k in cuts if t < at)) for t, v in days.items()}   # the close as it stood in the paper that day
            splits = [f"{dt.datetime.fromtimestamp(x['date'], new_york):%Y-%m-%d} {x['splitRatio']}" for x in got.get("events", {}).get("splits", {}).values()]
            name = "yahoo_" + {"DX-Y.NYB": "dollar_index", "GC=F": "gold_future", "SI=F": "silver_future", "CL=F": "wti_future", "BZ=F": "brent_future",
                               "ES=F": "sp500_future", "NQ=F": "nasdaq100_future"}.get(sym, sym.strip("^").lower())
            # whole, not added to: after a split or a dividend the source gives the old days other numbers
            put(table([(t, *r) for t, r in days.items()], lambda t: t + DAY, [*names, "adj_close", "close_traded"]), kind, name, sym, "yahoo", base + sym,
                "public chart data", f"{got['meta'].get('longName') or got['meta'].get('shortName')}, day of trade in New York; known_ms: midnight UTC after it. "
                f"Prices before a split are divided by it (splits: {', '.join(sorted(splits)) or 'none'}); adj_close also takes off dividends and changes later; "
                "close_traded is the price as it was traded that day"
                + (". The front month: it jumps when the source goes to the next contract" if sym.endswith("=F") else ""), add=False)


def coinmarketcap():
    url, rows, at = "https://api.coinmarketcap.com/data-api/v3/global-metrics/quotes/historical", {}, ms("2013-04-29") // 1000
    fields = {"totalMarketCap": "total_market_cap_usd", "altcoinMarketCap": "altcoin_market_cap_usd", "totalVolume24H": "volume_24h_usd"}
    while at < time.time():
        to = min(at + 360 * 86_400, int(time.time()) // 86_400 * 86_400)
        for r in get(f"{url}?interval=1d&count=400&timeStart={at}&timeEnd={to}").json()["data"]["quotes"]:
            t = int(dt.datetime.fromisoformat(r["timestamp"]).timestamp() * 1000)
            total, alt, usd = (num(r["quote"][0].get(k)) for k in fields)
            # a 0 is an empty cell of the source: five days of Bitcoin's share (the other two columns give it), Ether's before Oct 2020, the volume of 2013
            rows[t] = (num(r["btcDominance"]) or (1 - alt / total) * 100, num(r["ethDominance"]) or None, total, alt, usd or None)
        at = to + 86_400
    put(table([(t, *r) for t, r in rows.items()], lambda t: t + HOUR, ["btc_dominance_pct", "eth_dominance_pct", *fields.values()]), "market_cap",
        "coinmarketcap_total", "all", "coinmarketcap", url, "public chart data",
        "the state at ts_ms (00:00 UTC), one a day. Calculated back by the source: coins may have been added or taken out later. "
        f"{LATE}: an hour later")


def oanda():
    for kind, folder, sym in (("silver", "OANDA_XAGUSD_Silver", "XAGUSD"), ("shares", "OANDA_NAS100USD_US-Nas-100", "NAS100USD"),
                              ("shares", "OANDA_SPX500USD_US-SPX-500", "SPX500USD")):
        base = f"https://huggingface.co/datasets/bunqi/{folder}"
        paths, url = [], f"https://huggingface.co/api/datasets/bunqi/{folder}/tree/main?recursive=true&limit=1000"
        while url:
            r = get(url, 0.5)
            paths += [x["path"] for x in r.json() if x["path"].endswith(".parquet")]
            url = r.links.get("next", {}).get("url")
        for tag, part, step in (("1m", "1/", M1), ("1d", "D/", None)):
            have = sorted((ROOT / kind / tag / f"oanda_{sym}").glob("*.parquet"))
            last = time.strftime("%Y-%m", time.gmtime(store.pq.read_table(have[-1], columns=["ts_ms"], partitioning=None)["ts_ms"][-1].as_py() / 1000)) if have else ""
            parts = []
            for p in sorted(p for p in paths if p.startswith(part)):
                if p.split("_to_")[1][:7] >= max(last, "2013"):
                    t = store.pq.read_table(io.BytesIO(get(f"{base}/resolve/main/{p}", 0.3).content))
                    if len(t):
                        parts.append(t.select(["time", "open", "high", "low", "close", "volume"]).cast(pa.schema(
                            [("time", pa.int64()), *((c, pa.float64()) for c in ("open", "high", "low", "close", "volume"))])))
            t = pa.concat_tables(parts).sort_by("time")
            t = t.set_column(0, "ts_ms", pc.multiply(t["time"], 1000))
            put(candles(t, step or DAY), kind, f"oanda_{sym}", sym, "oanda", base, "open data set on Hugging Face",
                "prices of a broker (OANDA), copied by others; volume counts price changes", interval=tag, step_ms=step, sparse=True)


def numbered(ts):
    """0, 1, 2 ... for events at the same moment, ts in order."""
    out, last, n = [], None, 0
    for t in ts:
        n = n + 1 if t == last else 0
        out.append(n)
        last = t
    return pa.array(out, pa.int64())


def events(rows, known, words=(), numbers=()):
    """A table of events: rows are dicts with ts_ms, in order; seq numbers those at the same moment."""
    rows = sorted(rows, key=lambda r: r["ts_ms"])
    ts = [r["ts_ms"] for r in rows]
    return pa.table({"ts_ms": pa.array(ts, pa.int64()), "known_ms": pa.array([known(t) for t in ts], pa.int64()), "seq": numbered(ts),
                     **{w: pa.array([None if r[w] in (None, "") else str(r[w]) for r in rows], pa.string()) for w in words},
                     **{n: pa.array([None if r[n] is None else r[n] for r in rows], pa.int64() if n.endswith(("_ms", "_id")) else pa.float64()) for n in numbers}})


EDITED = "known_ms: a minute after the message, or after its last change: what stood there before the change is gone"


def edited_later(t):
    return t.set_column(1, "known_ms", pc.max_element_wise(t["known_ms"], pc.add(t["edited_ms"], M1)))


def whale():
    folder = DESK / "Whale_alert"
    body = json.loads((folder / "Whale_alert april 2019 to November 2026.json").read_text(encoding="utf-8"))["messages"]
    sent = {m["id"]: m for m in body}
    edited = {i: int(m["edited_unixtime"]) * 1000 if "edited_unixtime" in m else None for i, m in sent.items()}
    source = "Whale Alert Telegram export supplied by the user."
    late = "edited_ms: changed by the sender later, so the text may not be what stood there at first"
    rows = [dict(ts_ms=int(m["date_unixtime"]) * 1000, msg_id=i, type=m["type"], edited_ms=edited[i],
                 text="".join(x if isinstance(x, str) else x["text"] for x in m["text"])) for i, m in sent.items()]
    args = dict(symbol="all", source="whale_alert", address="https://t.me/whale_alert_io", terms="local export", add=False)
    put(edited_later(events(rows, lambda t: t + M1, ["type", "text"], ["msg_id", "edited_ms"])), "whale", "whale_alert_messages",
        note=f"{source}. Every message. {late}. {EDITED}", **args)
    words, numbers = ["coin", "kind", "from_label", "from_type", "to_label", "to_type", "direction"], ["msg_id", "amount", "usd", "edited_ms"]
    rows = [{**r, "ts_ms": int(r["date_unixtime"]) * 1000, "msg_id": int(r["msg_id"]), "amount": num(r["amount"]), "usd": num(r["usd"]),
             "edited_ms": edited[int(r["msg_id"])]} for r in lines(folder / "whale_posts.csv")]
    put(edited_later(events(rows, lambda t: t + M1, words, numbers)), "whale", "whale_alert_transfers",
        note=f"{source}. Transfers, issuance, burns and thefts extracted from messages using a fixed exchange list. "
             f"Source USD amounts can be unreliable. {late}. {EDITED}", **args)
    names = ["to_exchange_usd", "to_exchange_posts", "from_exchange_usd", "from_exchange_posts", "net_to_exchange_usd"]
    rows = [{"ts_ms": ms(r["hour_utc"]) + int(r["hour_utc"][11:13]) * HOUR, "coin": r["coin"], **{n: num(r[n]) for n in names}}
            for r in lines(folder / "whale_hourly_flows.csv")]
    put(events(rows, lambda t: t + HOUR, ["coin"], names), "whale", "whale_alert_hourly_flows",
        note=f"{source}. Per hour and coin, only hours with a message; added up by an agent of the desk. known_ms: the end of the hour", **args)


def okx_rest():
    book = json.loads((DESK / "okx_listings_history.json").read_text(encoding="utf-8"))
    args = dict(source="okx", add=False)
    rows = [{**r, "ts_ms": int(r["list_ms"])} for r in book["instruments"] if r.get("list_ms")]
    put(events(rows, lambda t: t, ["inst_id", "state"]), "listings", "okx_swaps", symbol="all", address="OKX instrument list as the desk read it",
        terms="public", note="ts_ms: the moment of listing. Only markets still on the list when the desk built the file: the ones that are gone are missing, "
                             "which makes history look better than it was", **args)
    rows = [{**r, "ts_ms": int(r["p_ms"]), "coins": ",".join(map(str, r["coins"]))} for r in book["announcements"]]
    put(events(rows, lambda t: t, ["title", "coins", "url"], ["delist_ms"]), "listings", "okx_delist_announcements", symbol="all",
        address="OKX announcements as the desk read them", terms="public", note="only the pages the service still gave, not whole; delist_ms: the day it names", **args)
    for coin in ("BTC", "ETH"):
        path = DESK / f"okx_history/trades/{coin}-USD/{coin}-USD-futureschain-trades-2026-10.zip"
        with zipfile.ZipFile(path) as z:
            t = pacsv.read_csv(io.BytesIO(z.read(z.namelist()[0]))).sort_by([("created_time", "ascending"), ("trade_id", "ascending")])
        t = pa.table({"ts_ms": t["created_time"], "known_ms": t["created_time"], "seq": numbered(t["created_time"].to_pylist()),
                      **{c: t[c] for c in ("instrument_name", "trade_id", "side")}, **{c: t[c].cast(pa.float64()) for c in ("price", "size")}})
        put(t, "trades", f"okx_{coin}-USD_futures", symbol=f"{coin}-USD", address="OKX market data history (desk copy)", terms="OKX public history files",
            note="every trade of the dated futures, October 2026 only; size in contracts", **args)


def hour_repair(rows):
    """The source has a few releases exactly an hour before their usual hour in New York (CPI y/y on 10 March 2021 and 2022): a number would be
    known before it came out. Only for a name that is on one hour at least nine times in ten; the row then gets that hour."""
    zone, hours = ZoneInfo("America/New_York"), {}
    clock = lambda e: dt.datetime.fromtimestamp(e["ts_ms"] / 1000, zone).strftime("%H:%M")   # noqa: E731
    for e in rows:
        if e["currency"] == "USD" and not e["time_masked"] and e["actual"]:
            hours.setdefault(e["name"], []).append(e)
    done = 0
    for mine in hours.values():
        said = [clock(e) for e in mine]
        usual = max(set(said), key=said.count)
        if len(mine) >= 20 and said.count(usual) >= 0.9 * len(mine):
            for e, at in zip(mine, said):
                if (int(usual[:2]) * 60 + int(usual[3:])) - (int(at[:2]) * 60 + int(at[3:])) == 60:
                    e["ts_ms"] += HOUR
                    done += 1
    print(f"  calendar: {done} releases stood an hour too early", flush=True)


def exports():
    """What came through Firecrawl: its exports lie as they came in _sources."""
    ops = [o for p in sorted((ROOT / "_sources").glob("firecrawl-*.json")) for o in json.loads(p.read_text(encoding="utf-8"))["ops"] if o["status"] == "completed"]
    data = [(o["input"], o["result"]["results"][0]["data"]) for o in ops]
    first = {"PAYEMS": ("us_jobs", "thousands of jobs"), "CPIAUCSL": ("us_cpi", "consumer prices, 1982-84 = 100"),
             "CPILFESL": ("us_cpi_core", "consumer prices without food and energy"), "UNRATE": ("us_unemployment", "percent")}
    calendar_rows = {}
    for ask, d in data:
        if ask["provider"] == "forexfactory-com":
            calendar_rows.update({e["event_id"]: e for e in d["events"]})
        elif ask["provider"] == "coinglass-com" and d.get("total_points"):
            names = [s["exchange"] for s in d["series"]] if "open_interest" in ask["tool"] else []
            if names:
                rows = [(t, *(s["values"][i] for s in d["series"])) for i, t in enumerate(d["timestamps_ms"]) if t % DAY == 0]
                put(table([(t, *(None if v is None else float(v) for v in r)) for t, *r in rows], lambda t: t + DAY, [f"{n.lower().replace(' ', '_')}_usd" for n in names]),
                    "open_interest", "coinglass_BTC_by_exchange", "BTC", "coinglass", "https://www.coinglass.com/open-interest/BTC", "Imported public series",
                    f"open interest per exchange in US$, a point a day; the service gives only the last 1,000 days. {LATE}: a day later", step_ms=DAY)
        elif ask["provider"] == "fred":
            sid, obs = ask["args"]["series_id"], d["observations"]
            args = dict(source="fred", address=f"https://fred.stlouisfed.org/series/{sid}")
            if sid in first:
                name, unit = first[sid]
                rows = [(ms(o["date"]), ms(o["realtime_start"]) + DAY, num(o["value"])) for o in obs]
                put(table(rows, None, ["value"]), "economy", f"fred_{name}_first", sid, terms="Imported public series",
                    note=f"{unit}, as first published, never revised. known_ms: midnight UTC after the real day of publication", **args)
            else:
                kind, short = {"NASDAQCOM": ("shares", "spx"), "SP500": ("shares", "spx"), "VIXCLS": ("vix", "vix"), "DTWEXBGS": ("dollar", "usd"),
                               "DFF": ("rates", "fed_funds"), "DGS2": ("rates", "us_2y"), "DGS10": ("rates", "us_10y")}[sid]
                old = store.info(ROOT / kind / f"fred_{sid.lower()}.parquet")
                put(table([(ms(o["date"]), num(o["value"])) for o in obs], lambda t: published(short, t), ["value"]), kind, f"fred_{sid.lower()}", sid,
                    terms="Imported public series" if not old else old["terms"] + "; supplemented from an imported public series",
                    note=old.get("note") or "Nasdaq Composite close. known_ms: the desk's rule for FRED's publication. Empty value: closed day", **args)
    if calendar_rows:
        rows = [{**e, "ts_ms": int(e["dateline"]) * 1000, "time_hidden": float(e["time_masked"])} for e in calendar_rows.values()]
        hour_repair(rows)
        rows = sorted(rows, key=lambda e: (e["ts_ms"], e["event_id"]))
        put(events(rows, lambda t: t + 5 * M1, ["currency", "impact", "name", "actual", "forecast", "previous", "revision", "time_label"], ["event_id", "time_hidden"]),
            "calendar", "forexfactory_events", symbol="all", source="forexfactory", address="https://www.forexfactory.com/calendar", terms="Imported public calendar",
            note="economic events of nine currencies with the forecast and the published number; time_hidden 1: the page gives no hour (All Day, Tentative). "
                 "previous and revision are the numbers of the month before as told at that release. "
                 "known_ms: 5 minutes after the event; the event itself was announced long before, the forecast some days", add=False)


JOBS = (trim, desk_macro, desk_daily, desk_m2, gold, cboe, treasury, fed_funds, dollar, oil, worldbank, m2_us, m2_euro, m2_asia, network, blockchain,
        market_cap, stablecoins, dvol, grayscale, fomc_planned, calendars, economy, yahoo, coinmarketcap, oanda, whale, okx_rest, exports)


def main(names):
    failed = []
    for job in JOBS:
        if names and job.__name__ not in names:
            continue
        print(job.__name__, flush=True)
        try:
            job()
        except Exception as e:  # noqa: BLE001  one source that fails is named, the others go on
            failed.append(job.__name__)
            print(f"  FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"catalogue: {len(store.catalogue('b', ROOT))} files; failed: {failed or 'none'}", flush=True)
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
