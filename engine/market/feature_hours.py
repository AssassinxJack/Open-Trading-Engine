"""One row an hour per coin, made from the store's minutes: the raw numbers behind the coin features. features.build() calls make().

Row `ts_ms` is the hour that opens there; everything in it is known at ts_ms + 1 hour, the decision. Before the perpetual existed an hour
comes from a spot exchange: the first of SOURCES that was trading the coin at that moment, with its own prices (`source` says which;
prices in the unit of the contract, 1000PEPE = 1,000 PEPE). Nothing later than the hour decides which one, and no price is ever changed
by a later one. When the next source's price does not fit the last one's at the hand-over, `series` counts up: that is another coin
with the same letters, or a price not to be trusted, and nothing may look back over it.
"""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from engine.core.state import durable_replace
from engine.market import market_store as store, time_gate

M1, M5, HOUR, DAY = 60_000, 300_000, 3_600_000, 86_400_000
HOURS = store.ROOT / "_features" / "hours"          # up to the border of the exam, made from nothing that lies after it
HOURS_EXAM = HOURS.with_name("hours-exam")           # up to the end of the months a LOCK.json opened; made only with that lock
PRICE = ("open", "high", "low", "close")
SUMS = ("volume", "bought", "usd", "trades", "bought_usd")
METRIC = {"open_interest": "oi", "open_interest_usd": "oi_usd", "accounts_long_short": "crowd",
          "top_accounts_long_short": "top_accounts", "top_positions_long_short": "top_positions"}
TOP = ("top_accounts", "top_positions")
METRIC_LATE = 10 * M1   # part of the files label a figure five minutes early: every one counts as measured five minutes after its label, known five later
METRIC_FRESH, BOOK_FRESH = METRIC_LATE + 15 * M1, 5 * M1
TOP_LATE = 20 * M1   # Demo may ask these two only once a second: it begins 17 minutes before the hour, so training looks 20 minutes back as well
OTHER_NAME = {"kraken": {"BTC": "XBT", "DOGE": "XDG"}, "bitfinex": {"DASH": "DSH"}}
# exchange and quote: the number in column `source` is the place in this list, so it names one folder of minutes, the same for features and labels.
# Bitfinex before Kraken: counted on 14 coins before 2020, 2,285 hours are lost that way, 21,830 the other way round
SOURCES = (("binance-um", "USDT"), ("binance-spot", "USDT"), ("bitstamp", "USD"), ("bitfinex", "USD"), ("kraken", "USD"), ("kraken", "USDT"), ("bitfinex", "USDT"))
SPARSE = 2           # from this source on a minute without a trade has no row
AGREE = 0.05         # two sources are the same coin when their closes of the hand-over hour differ less than this
ALIVE = 7 * DAY      # a spot exchange without a trade for so long does not count as trading the coin
SPOT_ENDS = 1_577_836_800_000   # 1 January 2020: from here on only perpetuals are decided on; before it every coin with a dollar price
NO_COIN = {"USDT", "USDC", "BUSD", "TUSD", "PAX", "USDP", "USDS", "USDSB", "DAI", "FDUSD", "GUSD", "EUR", "GBP", "AUD", "CHF", "CAD", "JPY", "BGBP"}   # money, not a coin to trade
COLUMNS = ("ts_ms", "minutes", "source", "series", *PRICE, *SUMS, "premium", "premium_at", *METRIC.values(), "metrics_at", "top_at",
           "book_imb_02", "book_imb_1", "book_imb_5", "book_at")


def base_of(symbol: str) -> tuple:
    """('PEPE', 1000) of 1000PEPEUSDT."""
    coin = re.sub(r"(USDT|USDC|BUSD|USD)$", "", symbol)
    m = re.match(r"(1000000|1000|1M)(?=[A-Z])", coin)
    return (coin[m.end():], {"1M": 1_000_000}.get(m[0]) or int(m[0])) if m else (coin, 1)


METAL = {"PAXGUSDT", "XAUTUSDT"}   # gold in a token: the exchange calls it a coin
KINDS: Dict[str, str] = json.loads(Path(__file__).with_name("kinds.json").read_text(encoding="utf-8"))   # Binance's public perpetual contract types.


def kind_of(symbol: str, root: Path = store.ROOT) -> str:
    """Use Binance contract classifications, with a metal override and a legacy fallback for older unlisted contracts."""
    if symbol in METAL:
        return "METAL"
    newer = root / "listings" / "binance_kinds.json"
    if kind := (_kinds(newer, newer.stat().st_mtime_ns) if newer.is_file() else KINDS).get(symbol):
        return kind
    first = min((p.stem for p in (root / "candles" / "1m" / f"binance-um_{symbol}").glob("*.parquet")), default="0")
    return "COIN" if first < "2026" else "unknown"


@lru_cache(maxsize=2)
def _kinds(path: Path, _stamp: int) -> Dict[str, str]:
    return {**KINDS, **json.loads(path.read_text(encoding="utf-8"))}


def symbols(root: Path = store.ROOT, spot: bool = True) -> List[str]:
    """What is learned from, judged and traded, for the scan, the strategies, the exam, Demo and Live alike. Only crypto : no shares, funds, metals or currencies in a
    token, and no contract of an unknown kind (features.build names those). The dollar perpetuals (USDT), dead ones too; not the dated futures, and not the same coin once more against BUSD, USDC or bitcoin.
    spot: also every coin that had a dollar price on a spot exchange before 2020 and never got a perpetual, or nobody could have known which would."""
    names = [p.name.split("_", 1)[1] for p in (root / "candles" / "1m").glob("binance-um_*")]
    futures = {s for s in names if s.endswith("USDT") and "_" not in s and kind_of(s, root) == "COIN"}
    if not spot:
        return sorted(futures)
    have, more = {base_of(s)[0] for s in futures}, set()
    for source, quote in SOURCES[1:]:
        own = {v: k for k, v in OTHER_NAME.get(source, {}).items()}
        for path in (root / "candles" / "1m").glob(f"{source}_*"):
            pair = path.name.split("_", 1)[1]
            coin = own.get(pair[:-len(quote)], pair[:-len(quote)]) if re.fullmatch(f"[^_]+{quote}", pair) else ""
            if coin and coin not in have and coin not in NO_COIN and any(int(f.stem) < 2020 for f in path.glob("*.parquet")):
                more.add(f"{coin}USDT")
    return sorted(futures | more)


def series_of(symbol: str, source: int, root: Path = store.ROOT) -> Optional[str]:
    """The folder under candles/1m with the minutes behind the hours of this source, None when there is none."""
    if source == 0:
        return f"binance-um_{symbol}"
    (name, quote), coin = SOURCES[source], base_of(symbol)[0]
    folder = f"{name}_{OTHER_NAME.get(name, {}).get(coin, coin)}{quote}"
    return folder if (root / "candles" / "1m" / folder).is_dir() else None


def years(kind: str, interval: str, name: str, root: Path, until: Optional[int] = None) -> List[Path]:
    """The year files of a series; with `until` not those that only begin after it."""
    last = store.time.gmtime((until - 1) / 1000).tm_year if until else 9999
    return sorted(p for p in (root / kind / interval / name).glob("*.parquet") if int(p.stem) <= last)


def numbers(paths: List[Path], columns: List[str], until: Optional[int] = None, late: int = 0, wrong: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
    """The rows of these files through the time gate, as arrays; {} when there are none."""
    t = time_gate.rows(paths, columns, until, late, wrong)
    return {} if t is None else {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}


def bars(paths: List[Path], source: int, until: Optional[int] = None, wrong: Optional[Dict[str, str]] = None) -> Dict[str, np.ndarray]:
    """Minute files added up to hours. An hour without one minute has no row. A minute that was first known after its hour had ended is not in
    that hour: the hour is then not whole."""
    parts = []
    for path in paths:
        m = numbers([path], [*PRICE, "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume"], until, M1, wrong)
        if not m:
            continue
        ok = (m["close"] > 0) & (m["low"] > 0) & (m["high"] >= m["low"]) & (m["known_ms"] <= (m["ts_ms"] // HOUR + 1) * HOUR)
        m = {k: v[ok] for k, v in m.items()}
        if not len(m["ts_ms"]):
            continue
        hour = m["ts_ms"] // HOUR
        at = np.flatnonzero(np.r_[True, hour[1:] != hour[:-1]])
        end = np.r_[at[1:], len(hour)] - 1
        usd = m["quote_volume"].astype(float)
        usd = np.where(np.isfinite(usd), usd, m["volume"] * m["close"])
        add = lambda v: np.add.reduceat(v.astype(float), at)   # noqa: E731, B023
        parts.append(dict(ts_ms=hour[at] * HOUR, minutes=end - at + 1, source=np.full(len(at), source), open=m["open"][at],
                          high=np.maximum.reduceat(m["high"], at), low=np.minimum.reduceat(m["low"], at), close=m["close"][end], volume=add(m["volume"]),
                          bought=add(m["taker_buy_volume"]), usd=add(usd), trades=add(m["trades"]), bought_usd=add(m["taker_buy_quote_volume"])))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else {}


def believable(old: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """The small exchanges have single hours at another coin's price (Kraken: Bitcoin at 3,990 in November 2013). An hour is left out when its
    close is more than twice or less than half the middle one of the five hours before it. After three such hours it is the price."""
    close = old["close"]
    before = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(5, np.nan), close], 5)[:-1]
    enough = np.isfinite(before).sum(axis=1) >= 3
    level = np.full(len(close), np.nan)
    level[enough] = np.nanmedian(before[enough], axis=1)
    with np.errstate(invalid="ignore"):
        keep = ~(np.abs(np.log(close / level)) > np.log(2))
    return {k: v[keep] for k, v in old.items()}


def spot_hours(symbol: str, root: Path, end: int, wrong: Optional[Dict[str, str]] = None) -> Dict[int, Dict[str, np.ndarray]]:
    """{source: its hours before `end`} of every spot exchange that had the coin."""
    out, times = {}, base_of(symbol)[1]
    for n in range(1, len(SOURCES)):
        folder = series_of(symbol, n, root)
        old = bars(years("candles", "1m", folder, root, end), n, end, wrong) if folder else {}
        if old:
            old = believable(old) if n >= SPARSE else old
            out[n] = {k: v * times if k in PRICE else v for k, v in old.items()}
    return out


def before_futures(future: Dict[str, np.ndarray], spot: Dict[int, Dict[str, np.ndarray]]) -> Tuple[Dict[str, np.ndarray], int]:
    """The hours of the spot exchanges, each hour from the first in SOURCES that was trading then, and the perpetual's behind them. The spot hours
    may reach into the perpetual's first one: only to compare the two prices there. And how many hours the chosen exchange missed."""
    parts, seen, lost = [future] if future else [], spot, 0
    if future:
        spot = {n: {k: x[v["ts_ms"] < future["ts_ms"][0]] for k, x in v.items()} for n, v in spot.items()}
        spot = {n: v for n, v in spot.items() if len(v["ts_ms"])}
    if spot:
        T = np.unique(np.concatenate([v["ts_ms"] for v in spot.values()]))
        choice = np.zeros(len(T), int)
        for n in sorted(spot):
            row = newest(spot[n]["ts_ms"], T)
            choice[(choice == 0) & (row >= 0) & (T - spot[n]["ts_ms"][np.maximum(row, 0)] <= ALIVE)] = n
        lost = len(T)   # hours in which another exchange had a price but the chosen one did not: counted, not filled
        for n, v in spot.items():
            lost -= int(np.isin(v["ts_ms"], T[choice == n]).sum())
            mine = np.isin(v["ts_ms"], T[choice == n])
            parts.append({k: x[mine] for k, x in v.items()})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(out["ts_ms"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    broken = np.zeros(len(order), int)
    for i in np.flatnonzero(np.diff(out["source"])) + 1:
        old, at = seen[int(out["source"][i - 1])] if out["source"][i - 1] else future, out["ts_ms"][i]
        row = int(newest(old["ts_ms"], np.array([at]))[0])   # both closes of this hour, else the last close before it against the new open
        price = out["close"][i] if old["ts_ms"][row] == at else out["open"][i]
        broken[i] = at - old["ts_ms"][row] > DAY or abs(old["close"][row] / price - 1) > AGREE
    out["series"] = np.cumsum(broken)
    return out, lost


def newest(ts: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Index of the newest row with ts <= at, -1 when there is none."""
    return np.searchsorted(ts, at, "right") - 1


def pick(row: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.where(row >= 0, values[np.maximum(row, 0)], np.nan) if len(values) else np.full(len(row), np.nan)


def add_metrics(out: Dict[str, np.ndarray], m: Dict[str, np.ndarray]) -> None:
    """The newest five-minute figure known at the decision (its label + METRIC_LATE), at most METRIC_FRESH old."""
    at = out["ts_ms"] + HOUR
    for late, seen, names in ((METRIC_LATE, "metrics_at", [n for n, s in METRIC.items() if s not in TOP]), (TOP_LATE, "top_at", [n for n, s in METRIC.items() if s in TOP])):
        if not any(n in m for n in names):
            continue
        row = time_gate.as_of(np.maximum(m["ts_ms"] + late, m.get("known_ms", 0)), at)
        out[seen] = pick(row, m["ts_ms"].astype(float))
        fresh = at - out[seen] <= late + METRIC_FRESH - METRIC_LATE
        for name in names:
            v = pick(row, m[name].astype(float)) if name in m else np.full(len(at), np.nan)
            out[METRIC[name]] = np.where(fresh & (v > 0), v, np.nan)   # 0 is an empty answer of the source


def add_premium(out: Dict[str, np.ndarray], ts: np.ndarray, close: np.ndarray, known: Optional[np.ndarray] = None) -> None:
    """The premium index of the last minute of the hour."""
    row = time_gate.as_of(ts + M1 if known is None else np.maximum(ts + M1, known), out["ts_ms"] + HOUR)
    out["premium_at"] = pick(row, ts.astype(float))
    out["premium"] = np.where(out["ts_ms"] + HOUR - out["premium_at"] <= 5 * M1, pick(row, close.astype(float)), np.nan)


def add_book(out: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> None:
    at = out["ts_ms"] + HOUR
    row = time_gate.as_of(np.maximum(b["ts_ms"] + M1, b["known_ms"]), at)
    out["book_at"] = pick(row, b["ts_ms"].astype(float))
    fresh = at - out["book_at"] <= BOOK_FRESH
    for short, far in (("book_imb_02", "0_2"), ("book_imb_1", "1"), ("book_imb_5", "5")):
        if f"notional_m{far}" in b:
            bid, ask = (pick(row, b[f"notional_{s}{far}"]) for s in "mp")
            with np.errstate(all="ignore"):
                out[short] = np.where(fresh & (bid + ask > 0), (bid - ask) / (bid + ask), np.nan)


def inputs(symbol: str, root: Path, until: Optional[int] = None) -> List[Path]:
    spot = [p for n in range(1, len(SOURCES)) if (folder := series_of(symbol, n, root)) for p in years("candles", "1m", folder, root, until)]
    name = f"binance-um_{symbol}"
    return [*spot, *(p for kind, interval in (("candles", "1m"), ("open_interest", "5m"), ("premium", "1m"), ("book_depth", "30s")) for p in years(kind, interval, name, root, until))]


def mark(symbol: str, root: Path, until: Optional[int] = None) -> str:
    """What the hours were made from, so an unchanged coin is not made again. Only sizes and times of the files: never part of an identity."""
    said = "|".join([str(until), *(f"{p.relative_to(root).as_posix()}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in inputs(symbol, root, until))])
    return hashlib.sha256((said + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()


def content(t: pa.Table) -> str:
    """One digest of a table: its columns, their kinds and every value in order. The same numbers give the same digest, whenever the file was made."""
    h = hashlib.sha256(f"{len(t)}".encode())
    for name in t.column_names:
        column = t[name]
        if pa.types.is_dictionary(column.type):
            column = column.cast(column.type.value_type)
        h.update(f"|{name}:{column.type}:{column.null_count}|".encode())
        h.update(column.to_numpy().tobytes() if not pa.types.is_string(column.type) else json.dumps(column.to_pylist()).encode())
    return h.hexdigest()


def hours_content(path: Path) -> str:
    return ((pq.read_schema(path).metadata or {}).get(b"content", b"") if path.exists() else b"").decode()


def table(out: Dict[str, np.ndarray]) -> pa.Table:
    n = len(out["ts_ms"])
    whole = {"ts_ms": pa.int64(), "minutes": pa.int16(), "source": pa.int8(), "series": pa.int16()}
    out = {"series": np.zeros(n, int), **out}
    return pa.table({c: pa.array(out.get(c, np.full(n, np.nan)), whole.get(c, pa.float64()), from_pandas=False) for c in COLUMNS})


def make(symbol: str, root: Path = store.ROOT, folder: Path = HOURS, until: Optional[int] = None) -> str:
    """until: no row that is about, or known, after it is read, also not out of a year file that goes on behind it."""
    path, said = folder / f"{symbol}.parquet", mark(symbol, root, until)
    if path.exists() and (pq.read_schema(path).metadata or {}).get(b"mark") == said.encode():
        return "same"
    name = f"binance-um_{symbol}"
    files = lambda kind, interval: years(kind, interval, name, root, until)   # noqa: E731
    wrong: Dict[str, str] = {}   # a year file that can not be read is left out by name, the others go on
    future, minute = bars(files("candles", "1m"), 0, until, wrong), None
    if future:
        begin = next(b for f in files("candles", "1m") if (b := numbers([f], ["volume"], until, M1, wrong)))
        minute = int(begin["ts_ms"][np.argmax(begin["volume"] > 0)])
    first = int(future["ts_ms"][0]) if future else None
    spot = spot_hours(symbol, root, min(first + HOUR, until or first + HOUR) if future else SPOT_ENDS, wrong)
    if not future and not spot:
        path.unlink(missing_ok=True)
        if wrong:
            raise OSError(f"not one file of candles can be read: {json.dumps(wrong)[:300]}")
        return "no candles"
    out, lost = before_futures(future, spot)
    metrics = numbers(files("open_interest", "5m"), list(METRIC), until, METRIC_LATE, wrong)
    if metrics:
        add_metrics(out, metrics)
    premium = numbers(files("premium", "1m"), ["close"], until, M1, wrong)
    if premium:
        add_premium(out, premium["ts_ms"], premium["close"], premium["known_ms"])
    book = numbers(files("book_depth", "30s"), [*(f"notional_{s}{f}" for f in ("0_2", "1", "5") for s in "mp")], until, M1, wrong)
    if book:
        add_book(out, book)
    t = table(out)
    about = dict(symbol=symbol, perpetual_from_ms=first, first_minute_ms=minute, spot_hours_lost=lost, left_out=wrong)
    t = t.replace_schema_metadata({"mark": said, "content": content(t), "about": json.dumps(about)})
    folder.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    pq.write_table(t, tmp, compression="zstd")
    durable_replace(tmp, path)
    return f"{len(t)} hours"
