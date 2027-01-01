"""the Data sources part of the Market Data Engine's panel. What every live source last brought, its link and key, and per source
of the One Data Store which years are here.

Read only from records: the desk's own files, Demo's log and signal rows, and the store's own list. Nothing here asks the internet
except Test, and nothing starts by itself. No trading account, key or order link is read or changed here: OKX has one address for
prices and orders, so its row is shown only.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zipfile import ZipFile

import requests

import runlock
from dashboard import data as desk
from dashboard import data_input, data_jobs, gear_store
from dashboard.gear_store import Refused
from engine.market import source_links as links

HOUR, DAY = 3_600_000, 86_400_000
SHOWN = 8            # rows of a source's only file; three of each when it has more
KEPT_S = 4           # one reading serves every open page
PASSED_S = 600       # a passed test lets you save for this long
MOST = 600_000       # bytes of an answer that Test reads
AGENT = {"User-Agent": "market-data-store/1.0"}   # as market_wide.SESSION; FRED does not answer this name, and its reader does not give it
ONE_ADDRESS = "Shown only. Live uses one OKX address for prices and for orders, so it is not changed here."
STREAM = "Shown only. This is a price stream (wss) in the collector's own code; only https links are changed here."
CHECKED = "Shown only. The archive of the Fed's official releases accepts the Fed's own address and nothing else."
IN_TRAINING = "Shown only. This address is part of the training code; a change would start a new round."
PC_ONLY = "A link or key is changed only on the desk PC itself: this connection is not encrypted."

# wait: the receipt limit, old: the observation limit, both in hours. Daily market data allows for holidays and monthly data for
# publication after month-end. Each file uses old unless file_age gives its own limit. A receipt four times too late has stopped.
# jobs: of feature_live. files: their newest rows are shown; "store:" and "live:" lie in Market-Data and
# its _live, "desk:" in the desk's data. also: a file the desk's daily look writes. proof: an input of Demo's signals that is empty
# when the source did not answer in the last hours. used: inputs that are kept for days, so they are shown and prove nothing.
LIVE: Dict[str, Dict[str, Any]] = {
    "okx": dict(name="OKX", what="Live prices of every coin Demo watches, and what the scanner makes of them.", wait=5 / 60,
                fixed=ONE_ADDRESS, at="https://eea.okx.com"),
    "binance": dict(name="Binance futures", what="Funding, open interest, the crowd and who buys, per coin at every signal.", wait=0.5,
                    signals=("buy_5", "funding_bps", "oi_1h_pct", "long_short", "btc_24h_pct")),
    "book": dict(name="Order book (Binance)", what="More buyers or more sellers close to the price, per coin at every signal.", wait=0.5, link="binance",
                 signals=("book_imb_02", "book_imb_1")),
    "liquidations": dict(name="Forced closes (Binance and OKX)", what="Positions the exchanges closed by force.", wait=2, old=2,
                         fixed=STREAM, at="wss://fstream.binance.com and wss://wseea.okx.com",
                         files=("desk:liquidations/binance_*.csv", "desk:liquidations/okx_*.csv")),
    "yahoo": dict(name="Gold, silver, S&P 500, Nasdaq (Yahoo)", what="Prices per hour, some fifteen minutes late.", wait=3, old=100, jobs=("yahoo_hours",),
                  files=("live:gold/1h/yahoo_gold/*.parquet", "live:silver/1h/yahoo_silver/*.parquet",
                         "live:shares/1h/yahoo_spx/*.parquet", "live:shares/1h/yahoo_ndx/*.parquet")),
    "gold": dict(name="Gold per minute (Dukascopy)", what="For training only. Completed days are downloaded daily.", wait=60, old=100,
                 fixed=IN_TRAINING, at="https://jetta.dukascopy.com"),
    "farside": dict(name="ETF flows (Farside)", what="Money into and out of the Bitcoin and Ether funds, per day.", wait=30, old=150, jobs=("etf_flows",),
                    files=("store:etf/farside_btc_flows.parquet", "store:etf/farside_eth_flows.parquet"),
                    also="desk:etf/farside_btc_flows.csv", used=("etf_btc_flow_musd", "etf_eth_flow_musd")),
    "cboe": dict(name="VIX and S&P 500 (Cboe)", what="Day closes from the exchange itself.", wait=3, old=150, jobs=("cboe",),
                 files=("store:vix/cboe_vix.parquet", "store:shares/cboe_spx.parquet")),
    "fred": dict(name="US day figures (FRED)", what="S&P 500, VIX, dollar, rates. These files are for training; Demo asks FRED itself and keeps no file.",
                 wait=100, old=150, file_age={"desk:macro/DTWEXBGS.csv": 14 * 24},
                 files=tuple(f"desk:macro/{n}.csv" for n in ("VIXCLS", "SP500", "DTWEXBGS", "FRED_DGS2", "FRED_DGS10", "FRED_DFF")),
                 used=("vix", "spx_1d_pct", "usd_5d_pct", "us_2y", "us_10y", "fed_funds")),
    "treasury": dict(name="US rates (Treasury)", what="The yield of every term, per day.", wait=3, old=150, jobs=("treasury",),
                     files=("store:rates/treasury_curve.parquet",)),
    "newyorkfed": dict(name="Fed funds rate (New York Fed)", what="The rate and the Fed's target, per day.", wait=30, old=150, jobs=("fed_funds",),
                       files=("store:rates/nyfed_fed_funds.parquet",)),
    "fed": dict(name="Dollar and US M2 (Federal Reserve)", what="The broad dollar index, the money supply and the Fed's meetings.", wait=30, old=14 * 24,
                jobs=("dollar", "m2_us", "fomc"), fixed=CHECKED, at="https://www.federalreserve.gov",
                files=("store:dollar/fed_broad_index.parquet", "store:m2/us_releases.parquet", "store:calendar/fomc_planned.parquet"),
                file_age={"store:m2/us_releases.parquet": 45 * 24, "store:calendar/fomc_planned.parquet": 60 * 24}, used=("m2_us_yoy_pct",)),
    "ecb": dict(name="Euro area M2 (ECB)", what="The money supply, per month.", wait=30, old=100 * 24, jobs=("m2_euro",), files=("store:m2/euro_area_latest.parquet",)),
    "boj": dict(name="Japan M2 (Bank of Japan)", what="The money supply, per month.", wait=30, old=75 * 24, jobs=("m2_asia",), files=("store:m2/japan_latest.parquet",)),
    "worldbank": dict(name="Raw materials (World Bank)", what="Prices per month.", wait=30, old=75 * 24, jobs=("worldbank",),
                      files=("store:commodities/worldbank_month.parquet",)),
    "feargreed": dict(name="Fear and greed (alternative.me)", what="One number a day.", wait=30, old=60, jobs=("feargreed",),
                      files=("store:sentiment/alternative_fear_greed.parquet",), also="desk:macro/FEARGREED.csv", used=("fear_greed",)),
    "coinbase": dict(name="Coinbase", what="Bitcoin's price per hour, to see whether Americans pay more.", wait=3, old=4, jobs=("coinbase",),
                     file_age={"desk:macro/COINBASE_BTCUSD.csv": 30},   # hourly candles, but the desk CSV is refreshed daily
                     files=("live:candles/1h/coinbase_BTC-USD/*.parquet", "desk:macro/COINBASE_BTCUSD.csv"), also="desk:macro/COINBASE_BTCUSD.csv",
                     proof="cb_premium_bps", used=("cb_premium_bps",)),
    "deribit": dict(name="Options (Deribit)", what="How much movement option traders expect.", wait=3, old=4, jobs=("dvol",),
                    files=("desk:options/BTC_hourly.csv", "desk:options/ETH_hourly.csv",
                           "store:dvol/1h/deribit_BTC/*.parquet", "store:dvol/1h/deribit_ETH/*.parquet"),
                    also="desk:options/BTC_hourly.csv", used=("dvol",)),
    "bitfinex": dict(name="Margin positions (Bitfinex)", what="Bitcoin and Ether held long and short on margin.", wait=3, old=4, jobs=("margin",),
                     files=tuple(f"live:open_interest/1m/bitfinex_{coin}USD-margin-{side}/*.parquet" for coin in ("BTC", "ETH") for side in ("long", "short"))),
    "bybit": dict(name="Bybit accounts long", what="The share of accounts that are long, per day.", wait=30, old=60,
                  files=("desk:bybit/BTCUSDT_ratio_1d.csv", "desk:bybit/ETHUSDT_ratio_1d.csv"), used=("by_long",)),
    "coinalyze": dict(name="Coinalyze", what="Open interest and forced closes of Binance, Bybit and OKX together, fetched once a day.", wait=30, old=30,
                      files=("desk:coinalyze/BTCUSDT_5min.csv", "desk:coinalyze/BTCUSDT_daily.csv"),
                      file_age={"desk:coinalyze/BTCUSDT_daily.csv": 60}),
    "coinmetrics": dict(name="On-chain figures (Coin Metrics)", what="Bitcoin's own network, per day.", wait=30, old=80, jobs=("network", "caps"),
                        files=("store:network/coinmetrics_btc.parquet",), also="desk:onchain/coinmetrics_btc_eth_daily.csv", used=("oc_btc_active_7d_pct",)),
    "coinmarketcap": dict(name="Market value (CoinMarketCap)", what="All coins together and Bitcoin's share, per day.", wait=30, old=60, jobs=("coinmarketcap",),
                          files=("store:market_cap/coinmarketcap_total.parquet",)),
    "coinpaprika": dict(name="Bitcoin's share (CoinPaprika)", what="Once a day.", wait=30, old=60, files=("desk:macro/BTC_DOMINANCE.csv",)),
    "defillama": dict(name="Stablecoins (DefiLlama)", what="Dollars in USDT and USDC, per day.", wait=30, old=60,
                      files=("desk:macro/STABLE_USDT.csv", "desk:macro/STABLE_USDC.csv"), used=("stable_7d_pct",)),
    "calendar": dict(name="Economic calendar (Forex Factory)", what="This week's events with their forecasts.", wait=3, old=8 * 24, jobs=("week",),
                     files=("live:calendar/week.parquet",)),
    "whales": dict(name="Whale Alert", what="Large transfers, from the public channel.", wait=3, old=24, jobs=("whales",),
                   files=("live:whale/whale_alert_transfers.parquet",)),
    "gdelt": dict(name="News (GDELT)", what="How many articles and their tone, per quarter of an hour.", wait=3, old=6, jobs=("news",),
                  files=("live:news/gdelt_15m.parquet",))}

YEAR = time.gmtime().tm_year - 1
# source: a question its own reader asks, and what must be in the answer: that the address speaks this source's language
SAMPLE = {
    "binance": ("/fapi/v1/klines?symbol=BTCUSDT&interval=1m&limit=2", r"\A\s*\[\s*\["),
    "coinbase": ("/products/BTC-USD/candles?granularity=3600", r"\A\s*\[\s*\["),
    "deribit": ("/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option", r'"mark_iv"'),
    "yahoo": ("/v8/finance/chart/GC%3DF?range=5d&interval=60m", r'"timestamp"'),
    "farside": ("/bitcoin-etf-flow-all-data/", r"IBIT"),
    "cboe": ("/api/global/us_indices/daily_prices/VIX_History.csv", r"\A\W*DATE,OPEN"),
    "treasury": (f"/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{YEAR}/all?type=daily_treasury_yield_curve"
                 f"&field_tdr_date_value={YEAR}&page&_format=csv", r"10 Yr"),
    "newyorkfed": (f"/api/rates/unsecured/effr/search.json?startDate={YEAR}-12-01&endDate={YEAR}-12-31", r'"percentRate"'),
    "fred": (f"/graph/fredgraph.csv?id=VIXCLS&cosd={YEAR}-12-01", r"VIXCLS"),
    "ecb": (f"/service/data/EXR/M.USD.EUR.SP00.A?format=csvdata&startPeriod={YEAR}-10&detail=dataonly", r"OBS_VALUE"),
    "boj": (f"/api/v1/getDataCode?format=csv&lang=en&db=MD02&code=MAM1NAM2M2MO&startDate={YEAR}01", r"SERIES_CODE"),
    "feargreed": ("/fng/?limit=2", r'"value_classification"'),
    "coinmarketcap": (f"/data-api/v3/global-metrics/quotes/historical?interval=1d&count=2&timeStart={YEAR}-12-01&timeEnd={YEAR}-12-03", r'"btcDominance"'),
    "coinmetrics": ("/v4/timeseries/asset-metrics?assets=btc&metrics=AdrActCnt&page_size=2", r'"AdrActCnt"'),
    "defillama": ("/stablecoincharts/all?stablecoin=1", r'"totalCirculating'),
    "bybit": ("/v5/market/account-ratio?category=linear&symbol=BTCUSDT&period=1d&limit=2", r'"buyRatio"'),
    "bitfinex": ("/v2/stats1/pos.size:1m:tBTCUSD:long/hist?limit=2&sort=-1", r"\A\s*\[\s*\["),
    "coinalyze": ("/future-markets", r'"base_asset"'),
    "coinpaprika": ("/v1/global", r'"bitcoin_dominance_percentage"'),
    "calendar": ("/ff_calendar_thisweek.json", r'"forecast"'),
    "whales": ("/s/whale_alert_io", r'data-post="whale_alert_io/'),
    "gdelt": ("/gdeltv2/lastupdate.txt", r"\.gkg\.csv\.zip"),
    "worldbank": ("/en/research/commodity-markets", r"CMO-Historical-Data-Monthly")}

OLD_NAMES = {
    "binance-um": "Binance futures", "binance-spot": "Binance spot", "binance-cm": "Binance coin futures", "binance-option": "Binance options",
    "binance": "Binance forced closes, as the desk kept them", "okx-live": "OKX, as the desk read it", "okx": "OKX",
    "bitcoincharts": "Early Bitcoin exchanges (bitcoincharts)", "alternative.me": "Fear and greed (alternative.me)", "bea": "US release dates (BEA)",
    "blockchain.com": "Blockchain.com", "bls": "US jobs and prices (BLS)", "boj": "Bank of Japan", "coinmarketcap": "CoinMarketCap", "coinmetrics": "Coin Metrics",
    "coinpaprika": "CoinPaprika", "defillama": "DefiLlama", "dukascopy": "Gold (Dukascopy)", "huggingface": "Gold (Hugging Face)", "sepaul": "Gold (Sepaul)",
    "ecb": "European Central Bank", "eia": "Oil (EIA)", "farside": "ETF flows (Farside)", "federalreserve": "Federal Reserve",
    "forexfactory": "Economic calendar (Forex Factory)", "fred": "FRED", "gdelt": "News (GDELT)", "imf": "China M2 (IMF)", "nbs": "China M2 (NBS)",
    "newyorkfed": "New York Fed", "oanda": "S&P 500, Nasdaq, silver (Oanda)", "philadelphiafed": "Philadelphia Fed", "sec": "Grayscale funds (SEC)",
    "us_treasury": "US Treasury", "whale_alert": "Whale Alert", "worldbank": "World Bank"}
KINDS = {"candles": "Prices", "open_interest": "Open interest and crowd", "premium": "Futures against spot", "book_depth": "Order book", "book_live": "Order book, live",
         "liquidations": "Forced closes", "dvol": "Expected movement (DVOL)", "m2": "Money supply (M2)", "etf": "ETF", "vix": "VIX", "whale": "Large transfers",
         "network": "On-chain", "economy": "US economy", "sentiment": "Fear and greed"}
ACTIONS = {"source_test": {"source", "link", "key"}, "source_save": {"source", "link", "key"}, "source_back": {"source"}, "source_clear": {"source"},
           "open_folder": {"source", "kind"}, "data_job": {"what", "source"}}


def old_name(source: str) -> str:
    return OLD_NAMES.get(source) or (source.removesuffix("-cdd").capitalize() + (" (CryptoDataDownload)" if source.endswith("-cdd") else ""))


# ---------- the newest rows of a file ----------
TIMES = ("ts_ms", "ms", "day_ms", "date", "time", "observation_date")
TEXT_FILES = {"store:calendar/fomc_planned.parquet", "live:calendar/week.parquet", "live:news/gdelt_15m.parquet"}


def _number(v: Any) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)[:60]
    return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) >= 1000 else f"{v:.5g}"


FIRST = ("total_musd", "close", "usd", "forecast", "btc_dominance_pct")   # the number a reader looks for, before the others


def _words(row: Dict[str, Any], when: str, *, text: bool) -> str:
    """Up to four values, with evidence of a numeric observation or a text entry."""
    got, observed = [], False
    for k, v in row.items():
        if k == when or k in TIMES or k.endswith("_ms") or k in ("seq", "msg_id") or v is None or (isinstance(v, str) and v.strip() in ("", ".")):
            continue
        number = desk._f(v)
        if number is not None and not math.isfinite(number):
            continue
        observed |= (number is not None and not isinstance(v, bool)) or (text and isinstance(v, str))
        got.append((k, v))
    if not observed:
        return "Fed statement scheduled" if text and row.get("announced_ms") else ""
    got.sort(key=lambda item: FIRST.index(item[0]) if item[0] in FIRST else 9)
    return " · ".join(f"{k.replace('_', ' ')} {_number(v)}" for k, v in got[:4])


def _parquet_rows(path: Path) -> List[Dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    file = pq.ParquetFile(pa.BufferReader(path.read_bytes()))   # read at once: a file that is held open can not be replaced
    if not file.num_row_groups:
        return []
    last = file.read_row_group(file.num_row_groups - 1)
    return last.slice(max(0, len(last) - 40)).to_pylist()


def _csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("rb") as fh:
        head = fh.readline().decode("utf-8-sig", "replace").strip().split(",")
        start = fh.tell()
        at = max(start, fh.seek(0, 2) - 8192)
        fh.seek(at)
        lines = fh.read().decode("utf-8", "replace").splitlines()[1 if at > start else 0:]
    return [dict(zip(head, cells)) for line in lines if len(cells := line.split(",")) == len(head)][-40:]


_FILES: Dict[Tuple[Path, bool], Tuple[Tuple[int, int], List[Tuple[int, str]]]] = {}


def _tail(path: Path, *, text: bool) -> List[Tuple[int, str]]:
    """Newest dated rows, oldest first. An unusable row has empty words."""
    st = path.stat()
    mark, kept = (st.st_mtime_ns, st.st_size), _FILES.get((path, text))
    if not kept or kept[0] != mark:
        out = []
        for row in (_parquet_rows if path.suffix == ".parquet" else _csv_rows)(path):
            column = next((c for c in TIMES if c in row), next(iter(row), ""))
            when = row.get(column)
            at = when if isinstance(when, int) else desk._date_ms(str(when)[:10] if "-" in str(when) else str(when))
            if at is not None:
                out.append((at, _words(row, column, text=text)))
        kept = _FILES[path, text] = mark, sorted(out)
    return kept[1]


# What a signal row calls it: (plain words, how the number is turned into something to read)
SAID = {"buy_5": ("bought in 5 min %", lambda v: (v + 0.5) * 100), "funding_bps": ("funding bps", None), "oi_1h_pct": ("open interest 1 h %", None),
        "long_short": ("longs per short", math.exp), "btc_24h_pct": ("Bitcoin 24 h %", None), "book_imb_02": ("more buyers than sellers within 0.2%, %", lambda v: v * 100),
        "book_imb_1": ("within 1%, %", lambda v: v * 100), "etf_btc_flow_musd": ("Bitcoin funds, million $", None), "etf_eth_flow_musd": ("Ether funds, million $", None),
        "vix": ("VIX", None), "spx_1d_pct": ("S&P 500 1 day %", None), "usd_5d_pct": ("dollar 5 days %", None), "us_2y": ("US 2 years %", None), "us_10y": ("US 10 years %", None),
        "fed_funds": ("Fed funds %", None), "m2_us_yoy_pct": ("US M2 in a year %", None), "fear_greed": ("fear and greed", None), "cb_premium_bps": ("Coinbase above Binance, bps", None),
        "dvol": ("expected movement (DVOL)", None), "by_long": ("accounts long %", lambda v: (v + 0.5) * 100), "oc_btc_active_7d_pct": ("active addresses 7 days %", None),
        "stable_7d_pct": ("USDT and USDC 7 days %", None)}
# a signal row holds these as the trade sees them: for a SHORT the sign is turned (assist.signal_inputs), so it is turned back here
@lru_cache(maxsize=1)
def _turned() -> frozenset:
    import assist   # here: the dashboard's start loads no trading code

    return frozenset((*assist.SIGNED, *assist.MARKET, "buy_5", "btc_24h_pct", "cb_premium_bps", "book_imb_02", "book_imb_1")) - {*assist.MARKET_AS_IS}


def _input(event: Dict[str, Any], key: str) -> Optional[float]:
    got = desk._f(event.get(key))
    got = got if got is not None else desk._f((event.get("inputs") or {}).get(key))
    if got is None or not math.isfinite(got):
        return None
    got, read = -got if key in _turned() and event.get("action") == "SHORT" else got, SAID[key][1]
    return read(got) if read else got


def _inputs(event: Dict[str, Any], keys: Tuple[str, ...]) -> str:
    return " · ".join(f"{SAID[k][0]} {_number(v)}" for k in keys if (v := _input(event, k)) is not None)


def _state(spec: Dict[str, Any], now: int, received: Optional[int], newest: Optional[int]) -> Tuple[str, str]:
    """working, late, stopped or unknown, and why. A source that answers with old numbers does not work."""
    if not received:
        return "unknown", "Nothing of this source is recorded yet."
    wait = spec["wait"] * HOUR
    if now - received > wait:
        return "stopped" if now - received > 4 * wait else "late", f"Nothing came in for {desk._span(now - received)}; normally at most {desk._span(int(wait))}."
    if spec.get("old") and newest and now - newest > spec["old"] * HOUR:
        return "late", f"It answers, but its newest number is {desk._span(now - newest)} old."
    return "working", ""


class DataSources:
    def __init__(self, root: Path, get=requests.get, popen=subprocess.Popen, look=None):
        self.root, self._get, self._popen, self._look = Path(root), get, popen, look
        self._lock = threading.Lock()
        self._kept: Optional[Tuple[float, List[Dict[str, Any]]]] = None
        self._passed: Dict[str, Tuple[bytes, float]] = {}
        self._book: Optional[Tuple[tuple, List[Dict[str, Any]], Dict[str, Any]]] = None

    @property
    def market(self) -> Path:
        named = os.environ.get("OKX_MARKET_DATA")   # as market_store.place
        return Path(named) if named else self.root.resolve().parent / "Market-Data"

    # ---------- what the page shows ----------
    def view(self, *, local: bool) -> Dict[str, Any]:
        now = int(time.time() * 1000)
        with self._lock:
            if self._kept is None or time.monotonic() - self._kept[0] > KEPT_S:
                self._kept = time.monotonic(), self._live(now)
            rows = self._kept[1]
        changed, damaged = links.current(self.root)
        if damaged:
            damaged += ". Readers keep the last good links and keys they saw, or their defaults. The file is checked again on the next read."
        live = gear_store.live_running(self.root)
        return {"now_ms": now, "local": local, "damaged": damaged, "old": self.old(), "job": self.job(), "refused": self.job_refused(),
                "live": [{**row, "settings": self._settings(row["id"], changed, damaged, local, live)} for row in rows]}

    def _live(self, now: int) -> List[Dict[str, Any]]:
        lab, out = self.root / "logs" / "paper_lab", []
        signals, book = desk._tail_jsonl(lab / "signal_rows.jsonl", 2000), desk._read_json(self.market / "_live" / "state.json")
        for sid, spec in LIVE.items():
            file_why, failed = "", False
            try:
                if sid == "okx":
                    received, newest, feed, why = self._okx(lab)
                elif sid == "gold":
                    received, newest, feed, why = self._gold()
                    if newest is None:
                        file_why = "No Dukascopy price is recorded."
                else:
                    received, newest, feed, why, file_why = self._one(spec, signals, book, now)
                failed = bool(why)
            except Exception as error:  # noqa: BLE001  a record that can not be read is said on its own row
                received, newest, feed, why = None, None, [], f"Its record could not be read ({type(error).__name__})."
            state, said = _state(spec, now, received, newest if not spec.get("files") else None)
            if failed or (file_why and state == "working"):
                state = "late"
            out.append({"id": sid, "name": spec["name"], "what": spec["what"], "state": state, "received_ms": received, "newest_ms": newest,
                        "why": " ".join(x for x in (said, file_why, why) if x), "failed": failed, "feed": feed})
        return out

    def _okx(self, lab: Path) -> tuple:
        events = desk._tail_jsonl(lab / "logs" / "demo" / "decisions.jsonl")
        scan, feed = desk._scanner(events), []
        signals = [w for w in scan["watchlist"] if w["qualified"]]
        snap = next((e for e in reversed(events) if e.get("module") == "SCOUT" and e.get("event") == "snapshot"), {})
        if desk._f(snap.get("mark")) is not None:
            feed.append({"ts": snap.get("ts_ms"), "name": "Price", "text": f"{snap.get('inst_id') or ''} mark {_number(snap['mark'])}".strip()})
        if scan["scan_ts_ms"]:
            feed.append({"ts": scan["scan_ts_ms"], "name": "Scan", "text": f"{scan.get('scanned') or len(scan['watchlist'])} coins read, {len(signals)} signals"})
        feed += [{"ts": w["ts_ms"], "name": "Signal", "text": " · ".join(str(w[k]) for k in ("inst_id", "action", "strategy", "reason") if w[k])} for w in signals[:20]]
        return scan["scan_ts_ms"], None, feed, ""

    def _gold(self) -> tuple:
        from engine.market import dashboard_feeds, gold_extension

        saved = dashboard_feeds._saved_status(self.root)
        newest = None
        try:
            with ZipFile(self.root / "data" / gold_extension.GOLD_OVERLAY) as archive:
                receipt = json.loads(archive.read("receipt.json"))
            day = max((d for d, r in receipt["days"].items() if r["rows"]), default=None)
            newest = max(receipt["base"]["last_open_ms"], (desk._date_ms(day) or 0) if day else 0)
        except FileNotFoundError:
            pass
        return int((saved.get("gold_updated_s") or 0) * 1000) or None, newest, [], str(saved.get("gold_error") or "")[:200]

    def _file(self, name: str) -> Optional[Path]:
        where, _, rest = name.partition(":")
        base = {"store": self.market, "live": self.market / "_live", "desk": self.root / "data"}[where]
        return max(base.glob(rest), default=None, key=lambda p: p.name)

    def _one(self, spec: Dict[str, Any], signals: List[Dict[str, Any]], book: Dict[str, Any], now: int) -> tuple:
        feed, came, newest, why, file_why = [], [], None, "", []
        keys = spec.get("signals") or ()   # read all the time and kept in no file: a signal that knew the number is the record
        for e in [e for e in signals if keys and _input(e, keys[0]) is not None][-SHOWN:]:
            came.append(e["ts_ms"])
            feed.append({"ts": e["ts_ms"], "name": desk._SHORT(e.get("inst_id")), "text": _inputs(e, keys)})
        files, wrote = spec.get("files", ()), []
        for name in files:
            text = name in TEXT_FILES
            path = self._file(name)
            target = path or Path(name.partition(":")[2])
            label = (target.parent.name if target.stem.isdigit() or target.stem == "*" else
                     re.sub(r"_(?:\d{4}-\d\d-\d\d|\*)$", "", target.stem)).replace("_", " ")
            try:
                tail = _tail(path, text=text) if path else []
                wrote.append(path.stat().st_mtime_ns // 10**6 if path else 0)
            except (OSError, ValueError):
                wrote.append(0)
                file_why.append(f"{label} could not be read.")
                continue
            rows = [(at, said) for at, said in tail if said]
            if not rows or rows[-1][0] != tail[-1][0]:
                file_why.append(f"{label} has no {'observations' if text else 'finite numbers'} in its newest rows.")
            if not rows:
                continue
            last = rows[-1][0]
            newest = max(newest or last, last)
            limit = spec.get("file_age", {}).get(name, spec["old"]) * HOUR
            if now - last > limit:
                file_why.append(f"{label} is {desk._span(now - last)} old. Normally at most {desk._span(limit)}.")
            feed += [{"ts": t, "day": t % DAY == 0, "name": label, "text": said} for t, said in rows[-(SHOWN if len(files) == 1 else 3):]]
        jobs = [book.get(j) or {} for j in spec.get("jobs", ())]
        job_done = int(min((j.get("done") or 0 for j in jobs), default=0) * 1000) or None
        if job_done:   # the one that is longest ago: a half source is not a working one
            came.append(job_done)
        elif files and all(wrote):
            came.append(min(wrote))
        if "also" in spec and (path := self._file(spec["also"])):
            came.append(path.stat().st_mtime_ns // 10**6)
        if "proof" in spec:
            came += [e["ts_ms"] for e in signals if _input(e, spec["proof"]) is not None][-1:]
        for j in sorted(jobs, key=lambda j: j.get("failed") or 0, reverse=True):
            failed, done = j.get("failed") or 0, j.get("done") or 0
            if failed and (failed > done or (failed == done and j.get("wrong"))):
                why = f"The last try failed at {desk._hm(int(failed * 1000))}: {str(j.get('wrong') or 'no details recorded')[:160]}"
                break
        for e in signals[-1:] if spec.get("used") else ():
            if said := _inputs(e, spec["used"]):
                feed.append({"ts": e["ts_ms"], "name": "Used at the last signal", "text": said})
        return job_done if why else max(came, default=None), newest, sorted(feed, key=lambda f: -(f["ts"] or 0))[:20], why, " ".join(file_why)

    def _settings(self, sid: str, changed: Dict[str, Any], damaged: str, local: bool, live: bool) -> Dict[str, Any]:
        spec = LIVE[sid]
        if "fixed" in spec:
            return {"link": spec["at"], "why": spec["fixed"]}
        source = spec.get("link", sid)
        entry = changed.get(source) or {}
        now, before = entry.get("now") or {}, entry.get("before") or {}
        link = now.get("link") or links.LINKS[source]
        out = {"source": source, "link": link, "changed": link != links.LINKS[source], "why": "",
               "back": (before.get("link") or links.LINKS[source]) if "before" in entry else None}
        if source in links.FIRST_KEY:
            key = links.key_for(now, self.root / links.FIRST_KEY[source])
            out["key"] = {"set": bool(key), "last4": key[-4:] if local and len(key) >= 12 else ""}
        out["why"] = (f"It uses the link of {LIVE[source]['name']}. Change it there." if source != sid else damaged or
                      (PC_ONLY if not local else gear_store._STOP_LIVE if live else ""))
        return out

    # ---------- link and key ----------
    def _wanted(self, source: Any, link: Any, key: Any) -> Tuple[str, str, bool]:
        """(link, key, is this what is used already), checked. A key that was not typed is only used for the link it belongs to."""
        if not isinstance(source, str) or source not in SAMPLE:
            raise Refused("This source has no link that can be changed here.")
        try:
            pair = (links.saved(self.root).get(source) or {}).get("now") or {}
            now = pair.get("link") or links.LINKS[source]
            own = links.key_for(pair, self.root / links.FIRST_KEY[source]) if source in links.FIRST_KEY else ""
            to = links.checked(link, **({"look": self._look} if self._look else {}))
        except links.Unsafe as error:
            raise Refused(f"{LIVE[source]['name']}: {error}.") from None
        if key and source not in links.FIRST_KEY:
            raise Refused("This source uses no key.")
        if key:
            gear_store.check({"type": "secret", "label": "The key"}, key)
        elif source in links.FIRST_KEY:
            if to != now:
                raise Refused("A new link needs its key typed again: the saved key is never sent to another address.")
            if not own:
                raise Refused("Type the key first.")
            key = own
        return to, key or "", to == now and (key or "") == own

    @staticmethod
    def _mark(link: str, key: str) -> bytes:
        return hashlib.sha256(json.dumps([link, key]).encode()).digest()

    def test(self, source: Any, link: Any, key: Any) -> str:
        """One question to the typed address, as the source's own reader asks it. The answer itself is never shown."""
        to, key, _ = self._wanted(source, link, key)
        self._passed.pop(source, None)
        (path, needle), code, body = SAMPLE[source], 0, b""
        try:
            with self._get(to + path, headers={**(AGENT if source != "fred" else {}), **({"api_key": key} if key else {})}, timeout=(5, 20),
                           allow_redirects=to == links.LINKS[source] and not key, stream=True) as answer:
                code = answer.status_code
                for part in answer.iter_content(65_536) if code == 200 else ():
                    body += part
                    if len(body) > MOST:
                        break
        except requests.RequestException as error:   # the kind only: its text can hold the request
            raise Refused(f"The test failed: no good answer ({type(error).__name__}).", 409) from None
        if 300 <= code < 400:
            raise Refused("The test failed: this address sends you on to another one. Type the address it really has.", 409)
        if code in (401, 403) and key:
            raise Refused(f"The test failed: the source refused the key (HTTP {code}).", 409)
        if code != 200:
            raise Refused(f"The test failed: HTTP {code}.", 409)
        if not re.search(needle, body.decode("utf-8", "replace")):
            raise Refused(f"The test failed: it answers, but not with the numbers of {LIVE[source]['name']}.", 409)
        self._passed[source] = self._mark(to, key), time.monotonic()
        return "The test passed."

    def save(self, source: Any, link: Any, key: Any, who: str) -> str:
        to, key, same = self._wanted(source, link, key)
        if same:
            raise Refused("Nothing changed: this is what is used already.", 409)
        mark, at = self._passed.get(source, (b"", 0.0))
        if mark != self._mark(to, key) or time.monotonic() - at > PASSED_S:
            raise Refused("Press Test first. Save works only for exactly the link and key that passed.", 409)
        new = {"link": to, "key": key} if key else {"link": to} if to != links.LINKS[source] else None
        self._write(source, who, lambda entry: {"now": new, "before": entry.get("now")})
        self._passed.pop(source, None)
        return "Saved. The next question to this source uses it. Put back brings the old one."

    def back(self, source: Any, who: str) -> str:
        if not isinstance(source, str) or source not in SAMPLE:
            raise Refused("Unknown source.")

        def swap(entry: Dict[str, Any]) -> Dict[str, Any]:
            if "before" not in entry:
                raise Refused("There is nothing to put back.", 409)
            return {"now": entry["before"], "before": entry.get("now")}
        self._write(source, who, swap)
        return "The link and key from before are used again."

    def clear(self, source: Any, who: str) -> str:
        if not isinstance(source, str) or source not in links.FIRST_KEY:
            raise Refused("This source uses no key.")

        def without_key(entry: Dict[str, Any]) -> Dict[str, Any]:
            now = entry.get("now")
            if now and not now["key"]:
                raise Refused("The key is already cleared.", 409)
            return {"now": {"link": now["link"] if now else links.LINKS[source], "key": ""}, "before": now}

        self._write(source, who, without_key)
        self._passed.pop(source, None)
        return "The Coinalyze key was cleared."

    def _write(self, source: str, who: str, change) -> None:
        """The pair of now and the pair before it, in one file and one move. The log gets the links, never a key."""
        file = links.place(self.root)
        with gear_store._lock, gear_store._live_stopped(self.root):
            try:
                saved = links.saved(self.root)
                before = file.read_bytes() if file.exists() else None
            except links.Unsafe as error:
                raise Refused(f"{error}, so nothing was changed. Rename that file first.", 409) from None
            except OSError:
                raise Refused("The link file could not be read. Try again when it is available.", 409) from None
            entry = change(saved.get(source) or {})

            def name(pair: Optional[dict]) -> str:
                if source in links.FIRST_KEY and pair and not pair["key"]:
                    return "cleared"
                return ((pair or {}).get("link") or links.LINKS[source]) + (" with its key" if source in links.FIRST_KEY else "")

            with gear_store.logged(self.root, who, "market_data", f"source.{source}", name(entry["before"]), name(entry["now"]), "action"):
                gear_store._replace(file, json.dumps({**saved, source: entry}, indent=1) + "\n", before)

    # ---------- old data ----------
    def _catalogue(self) -> Tuple[tuple, List[Dict[str, Any]], Dict[str, Any]]:
        """The store's own list, made from the files themselves (market_store.catalogue): one line per coin or series, and the sum per source."""
        import pyarrow.parquet as pq

        files = sorted(self.market.glob("catalog-*.parquet"))
        mark = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
        with self._lock:
            if self._book is None or self._book[0] != mark:
                want = ["path", "kind", "symbol", "source", "interval", "first_ms", "last_ms", "holes", "missing_before", "sparse", "bytes"]
                lines: Dict[tuple, Dict[str, Any]] = {}
                for r in (r for f in files for r in pq.read_table(io.BytesIO(f.read_bytes()), columns=want).to_pylist()):
                    folder, _, stem = r["path"].removesuffix(".parquet").rpartition("/")
                    name = folder.rpartition("/")[2] if r["interval"] else stem
                    line = lines.setdefault((r["source"], r["kind"], r["interval"] or "", name), {
                        "symbol": r["symbol"] if r["interval"] else name, "first": None, "last": None, "gaps": None, "sparse": False, "bytes": 0})
                    line["first"] = min((x for x in (line["first"], r["first_ms"]) if x is not None), default=None)
                    line["last"] = max((x for x in (line["last"], r["last_ms"]) if x is not None), default=None)
                    for gap in (r["holes"], r["missing_before"]):
                        line["gaps"] = line["gaps"] if gap is None else (line["gaps"] or 0) + max(0, gap)
                    line["sparse"] |= bool(r["sparse"])
                    line["bytes"] += r["bytes"]
                rows = [{"source": s, "kind": k, "interval": i, **line} for (s, k, i, _), line in sorted(lines.items())]
                self._book = mark, rows, self._sum(rows, mark)
            return self._book

    def _sum(self, rows: List[Dict[str, Any]], mark: tuple) -> Dict[str, Any]:
        out: Dict[str, Dict[str, Any]] = {}
        for x in rows:
            one = out.setdefault(x["source"], {"source": x["source"], "name": old_name(x["source"]), "first": None, "last": None, "kinds": {}, **data_jobs.offer(x["source"])})
            kind = one["kinds"].setdefault(f"{x['kind']}/{x['interval']}", {
                "id": f"{x['kind']}/{x['interval']}", "name": KINDS.get(x["kind"]) or x["kind"].replace("_", " ").capitalize(), "interval": x["interval"],
                "count": 0, "first": None, "last": None})
            kind["count"] += 1
            for box in (one, kind):
                box["first"] = min((v for v in (box["first"], x["first"]) if v is not None), default=None)
                box["last"] = max((v for v in (box["last"], x["last"]) if v is not None), default=None)
        bitcoin = [{"name": out[x["source"]]["name"], **{k: x[k] for k in ("symbol", "interval", "first", "last")}} for x in rows
                   if x["kind"] == "candles" and x["interval"] in ("1m", "1h") and re.fullmatch(r"(?:BTC|XBT)[-_]?USDT?", x["symbol"] or "")]
        first = ("binance-um", "binance-spot")
        return {"sources": sorted(({**one, "kinds": list(one["kinds"].values())} for one in out.values()),
                                  key=lambda s: (first.index(s["source"]) if s["source"] in first else 9, s["name"].lower())),
                "bitcoin": sorted(bitcoin, key=lambda b: (b["first"] or 0, b["name"])), "folder": str(self.market),
                "made_ms": max((m[1] for m in mark), default=0) // 10**6 or None, "why": "" if mark else "There is no market history on this PC yet. The First setup page (/setup) has the button that gets it."}

    def old(self) -> Dict[str, Any]:
        """Per source what is here, from which year to which year. And Bitcoin per exchange: no exchange has all its years."""
        try:
            return self._catalogue()[2]
        except Exception as error:  # noqa: BLE001  the live part stays
            return {"sources": [], "bitcoin": [], "folder": str(self.market), "made_ms": None, "why": f"The list of the old data could not be read ({type(error).__name__})."}

    def series(self, source: Any) -> Dict[str, Any]:
        """Every coin or series of one source, Bitcoin and Ether first: [name, first, last, periods missing in between (null: no fixed step),
        whether only days without a row are named, because the source leaves out periods without a trade]."""
        rows: Dict[str, List[list]] = {}
        for x in self._catalogue()[1]:
            if x["source"] == source:
                rows.setdefault(f"{x['kind']}/{x['interval']}", []).append([x["symbol"], x["first"], x["last"], x["gaps"], x["sparse"]])
        rank = lambda r: next((i for i, c in enumerate(("BTCUSD", "XBTUSD", "BTC", "ETHUSD")) if str(r[0]).startswith(c)), 9)  # noqa: E731
        return {"rows": {kind: sorted(some, key=lambda r: (rank(r), str(r[0]))) for kind, some in rows.items()}}

    def folder(self, source: Any, kind: Any) -> Path:
        """The folder of one kind of one source, both by their name in the list. Never a path from the page."""
        got = next((x for x in self._catalogue()[1] if x["source"] == source and f"{x['kind']}/{x['interval']}" == kind), None)
        path = (self.market / got["kind"] / got["interval"]).resolve() if got else None
        if path is None or not path.is_relative_to(self.market.resolve()) or not path.is_dir():
            raise Refused("This folder is not in the list.", 404)
        return path

    # ---------- verify, update, download ----------
    def job(self) -> Dict[str, Any]:
        got = desk._read_json(self.root / "state" / "data_job.json")
        if got.get("state") == "running" and time.time() - (got.get("started_s") or 0) > 30 and not runlock.is_locked(self.root / "state" / "data_job.lock"):
            return {**got, "state": "stopped", "said": "It ended before it was ready. What came in before that is whole and is kept."}
        return got

    def here(self) -> Dict[str, Any]:
        """What the store really holds, from its own list: coins with futures candles and their newest day, the other sources, the size."""
        rows = self._catalogue()[1]
        coins = [x for x in rows if (x["source"], x["kind"], x["interval"]) == ("binance-um", "candles", "1m")]
        return {"coins": len(coins), "newest_ms": max((x["last"] for x in coins if x["last"]), default=None),
                "others": len({x["source"] for x in rows} - {"binance-um"}), "gb": sum(x["bytes"] for x in rows) // 10**9}

    def job_refused(self) -> str:
        if self.job().get("state") == "running":
            return "One job at a time: another one runs now."
        if data_input.round_state(self.root) != "none":
            return "A training round is open. The old data stays as it is until that round is over."
        return ""

    def start(self, what: Any, source: Any, who: str) -> str:
        first = (what, source) == ("download", data_jobs.FIRST)   # the setup page's button: there is no list yet
        if not first and (what not in ("verify", "update", "download") or source not in {x["source"] for x in self._catalogue()[1]}):
            raise Refused("Unknown job.")
        if not first and (why := data_jobs.offer(source).get(f"no_{what}")):
            raise Refused(why, 409)
        name, state, log = "Market history" if first else old_name(source), self.root / "state" / "data_job.json", self.root / "logs" / "data_job.log"
        kw: Dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS} if os.name == "nt" else {"start_new_session": True}
        with self._lock:
            if why := self.job_refused():
                raise Refused(why, 409)
            with gear_store.logged(self.root, who, "market_data", f"data.{what}", None, source, "action"):
                state.parent.mkdir(parents=True, exist_ok=True)
                log.parent.mkdir(parents=True, exist_ok=True)
                gear_store.atomic_write(state, json.dumps({"state": "running", "what": what, "source": source, "name": name, "started_s": time.time(), "said": "Starting",
                                                             "first": desk._read_json(state).get("first")}))
                with log.open("wb") as out:   # this job's lines only
                    self._popen([sys.executable, "-u", "-B", "-m", "dashboard.data_jobs", what, source, "--root", str(self.root)], cwd=str(self.root),
                                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8", "OKX_MARKET_DATA": str(self.market)}, **kw)
        return f"{what.capitalize()} of {name} started. It works at the lowest priority."

    def act(self, body: Dict[str, Any], *, who: str, local: bool) -> str:
        """One press on the panel. The server has checked the page's token, and the PIN of another device."""
        action = body["action"]
        if body.keys() != ACTIONS[action] | {"card", "action"}:
            raise Refused("Invalid request.")
        if action == "data_job":
            return self.start(body["what"], body["source"], who)
        if not local:
            raise Refused("The folder opens only on the desk PC itself." if action == "open_folder" else PC_ONLY, 403)
        if action == "open_folder":
            os.startfile(self.folder(body["source"], body["kind"]))
            return "The folder is open on this PC."
        if gear_store.live_running(self.root):
            raise Refused(gear_store._STOP_LIVE, 409)
        if action == "source_back":
            return self.back(body["source"], who)
        if action == "source_clear":
            return self.clear(body["source"], who)
        return self.test(body["source"], body["link"], body["key"]) if action == "source_test" else self.save(body["source"], body["link"], body["key"], who)
