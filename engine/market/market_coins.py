"""Everything per coin into the data store (engine/market/market_store.py): what the desk has is converted, what
is missing comes from free public sources. Every step may run again and does only what is new.

    python -B -m engine.market.market_coins [--minutes N] <step> [<step> ...]        steps: see STEPS at the bottom

The desk's folder is only read. Binance comes only from its public files (data.binance.vision), never from its trading
interface. No key, no account. Temporary files go to WORK and are removed when their part is done.
A line per series that could not be taken goes to WORK/trouble.jsonl: nothing is left out in silence.
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import urllib3

from engine.market import market_store as store
from engine.market.download_binance import FAPI_INFO, archive_list, http_open
from engine.core.state import atomic_write
from tools import paths

DESK = paths.folder("data")
OLD_SPOT = store.ROOT.parent / "Data-2017-2019" / "spot"
WORK = store.ROOT / "_coins" / "work"
ARCHIVE = "https://data.binance.vision/"
MIN, HOUR, DAY = 60_000, 3_600_000, 86_400_000
STEP = {"1m": MIN, "5m": 5 * MIN, "1h": HOUR, "4h": 4 * HOUR, "1d": DAY}
FROM = 1_388_534_400_000   # 1 January 2014
EMPTY = ["", "None", "null", "NULL", "nan", "NaN"]   # what the sources write for no value
BINANCE_TERMS = "Binance public data, free, own use"
SETTLED_S = 600   # a desk file changed in the last ten minutes may still be written: next run
THREADS = 20
POOL = urllib3.PoolManager(maxsize=THREADS, headers={"User-Agent": "candle-downloader/1.0"})   # keeps its lines open
UNTIL = [float("inf")]   # no new piece of work is started after this moment (--minutes); the next run goes on
_lock = threading.Lock()


def late() -> bool:
    """Time to stop: --minutes are over, or somebody made the file WORK/stop."""
    return time.monotonic() > UNTIL[0] or (WORK / "stop").exists()


def trouble(what: str, why: Any) -> None:
    with _lock, (WORK / "trouble.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "what": what, "why": str(why)[:300]},
                           ensure_ascii=False) + "\n")


def table_of(ts: Any, known: Any, **columns: Any) -> pa.Table:
    return pa.table({"ts_ms": pa.array(ts, pa.int64()), "known_ms": pa.array(known, pa.int64()), **columns})


def in_order(table: pa.Table) -> Tuple[pa.Table, int, int]:
    """Sorted by time, one row per time: (table, equal rows dropped, rows dropped that said something else). Of two
    rows that differ the one that came later in the source stays."""
    table = table.append_column("_n", pa.array(np.arange(len(table)))).sort_by([("ts_ms", "ascending"), ("_n", "ascending")])
    table, ts = table.drop(["_n"]).combine_chunks(), table["ts_ms"].to_numpy()
    twice = np.flatnonzero(ts[1:] == ts[:-1])
    if not len(twice):
        return table, 0, 0
    a, b = table.take(pa.array(twice)), table.take(pa.array(twice + 1))
    differs = np.zeros(len(twice), bool)
    for x, y in zip(a.columns, b.columns):
        differs |= ~pc.fill_null(pc.or_kleene(pc.equal(x, y), pc.and_(pc.is_null(x), pc.is_null(y))), False).to_numpy()
    keep = np.ones(len(ts), bool)
    keep[twice] = False
    return table.filter(pa.array(keep)), int((~differs).sum()), int(differs.sum())


# ---- Binance's files: how each kind is read; each gives (table, rows in the file) ------------------------------------

def rows_in(raw: bytes) -> Tuple[int, bool]:
    """(rows, has a header) counted from the bytes, apart from the reader."""
    head = bool(raw) and not raw[:1].isdigit()
    return raw.count(b"\n") + (not raw.endswith(b"\n") and bool(raw)) - head, head


def read_plain(raw: bytes, names: List[str], types: Dict[str, pa.DataType]) -> pa.Table:
    n, head = rows_in(raw)
    if not n:
        return pa.table({c: pa.array([], types.get(c, pa.float64())) for c in names})
    got = pacsv.read_csv(io.BytesIO(raw), read_options=pacsv.ReadOptions(column_names=names, skip_rows=int(head)),
                         convert_options=pacsv.ConvertOptions(null_values=EMPTY, column_types={c: types.get(c, pa.float64()) for c in names}))
    if len(got) != n:
        raise ValueError(f"{len(got)} rows read of {n}")
    return got


KLINE = ["ts_ms", "open", "high", "low", "close", "volume", "end", "quote_volume", "trades", "taker_buy_volume",
         "taker_buy_quote_volume", "ignore"]


def klines(raw: bytes, step: int) -> pa.Table:
    t = read_plain(raw, KLINE, {"ts_ms": pa.int64(), "end": pa.int64(), "trades": pa.int64(), "ignore": pa.string()})
    ts, end = t["ts_ms"].to_numpy(), t["end"].to_numpy()
    ts, end = (np.where(x > 10**14, x // 1000, x) for x in (ts, end))   # spot files count in microseconds since 2025
    return table_of(ts, np.maximum(ts + step, end + 1), **{c: t[c] for c in KLINE[1:6] + KLINE[7:11]})


def premium(raw: bytes, step: int) -> pa.Table:
    return klines(raw, step).select(["ts_ms", "known_ms", "open", "high", "low", "close", "trades"])


def funding(raw: bytes, step: Optional[int]) -> pa.Table:
    t = read_plain(raw, ["ts_ms", "interval_hours", "rate"], {"ts_ms": pa.int64(), "interval_hours": pa.int64()})
    return table_of(t["ts_ms"], t["ts_ms"], interval_hours=t["interval_hours"], rate=t["rate"])


def when(column: pa.ChunkedArray) -> np.ndarray:
    return pc.strptime(column, format="%Y-%m-%d %H:%M:%S", unit="ms").cast(pa.int64()).to_numpy()


METRIC = ["open_interest", "open_interest_usd", "top_accounts_long_short", "top_positions_long_short",
          "accounts_long_short", "taker_buy_sell_volume"]


def metrics(raw: bytes, step: int) -> pa.Table:
    t = read_plain(raw, ["time", "symbol", *METRIC], {"time": pa.string(), "symbol": pa.string()})
    ts = when(t["time"])
    return table_of(ts, ts + step, **{c: t[c] for c in METRIC})


def book_depth(raw: bytes, step: int) -> pa.Table:
    """One row per moment, a column per distance from the price: depth_m5 is up to 5% below, depth_p0_2 0.2% above."""
    t = read_plain(raw, ["time", "percentage", "depth", "notional"], {"time": pa.string()})
    ts, place = np.unique(when(t["time"]), return_inverse=True)
    far, columns = t["percentage"].to_numpy(), {}
    for p in np.unique(far):
        at = np.flatnonzero(far == p)
        if len(np.unique(place[at])) != len(at):
            raise ValueError(f"two rows for {p}% at one moment")
        for c in ("depth", "notional"):
            cell = np.full(len(ts), np.nan)
            cell[place[at]] = t[c].to_numpy()[at]
            columns[f"{c}_{'m' if p < 0 else 'p'}{abs(p):g}".replace(".", "_")] = pa.array(cell)
    return table_of(ts, ts + step, **columns)


def forced_closes(raw: bytes, step: Optional[int]) -> pa.Table:
    names = ["ts_ms", "order_side", "order_type", "time_in_force", "quantity", "price", "average_price", "status", "last_filled", "filled"]
    t = read_plain(raw, names, {"ts_ms": pa.int64(), **{c: pa.string() for c in ("order_side", "order_type", "time_in_force", "status")}})
    return table_of(t["ts_ms"], t["ts_ms"], **{c: t[c] for c in names[1:]})


def option_hours(raw: bytes, step: int) -> pa.Table:
    words = ("date", "hour", "symbol", "underlying", "type", "strike")
    names = raw.split(b"\n", 1)[0].decode().strip().split(",")
    if tuple(names[:6]) != words:
        raise ValueError("other columns than expected")
    t = read_plain(raw, names, {c: pa.string() for c in words})
    ts = when(pc.binary_join_element_wise(t["date"], pc.binary_join_element_wise(t["hour"], "00", "00", ":"), " "))
    return table_of(ts, ts + step, **{c: t[c] for c in names[2:]})


def vol_index(raw: bytes, step: int) -> pa.Table:
    t = read_plain(raw, ["ts_ms", "symbol", "base", "quote", "index"], {"ts_ms": pa.int64(), **{c: pa.string() for c in ("symbol", "base", "quote")}})
    return table_of(t["ts_ms"], pc.add(t["ts_ms"], step), index=t["index"])


# name: (kind, interval, source, step, reader, folder of the archive, files are per day, desk folders, note)
_UM, _CM = "data/futures/um/", "data/futures/cm/"
SAMPLE = "known_ms estimated: one step after the time in the file"
BINANCE: Dict[str, tuple] = {
    "um-1m": ("candles", "1m", "binance-um", MIN, klines, _UM + "monthly/klines/{}/1m/", False, ("klines/{}/1m", "binance/um/{}/1m"), ""),
    "um-1d": ("candles", "1d", "binance-um", DAY, klines, _UM + "monthly/klines/{}/1d/", False, ("klines/{}/1d", "binance/um/{}/1d"), ""),
    "um-4h": ("candles", "4h", "binance-um", 4 * HOUR, klines, "", False, ("klines/{}/4h", "binance/um/{}/4h"), ""),
    "spot-1m": ("candles", "1m", "binance-spot", MIN, klines, "data/spot/monthly/klines/{}/1m/", False, ("OLD/{}/1m",), ""),
    "spot-1d": ("candles", "1d", "binance-spot", DAY, klines, "data/spot/monthly/klines/{}/1d/", False, ("OLD/{}/1d",), ""),
    "spot-4h": ("candles", "4h", "binance-spot", 4 * HOUR, klines, "", False, ("OLD/{}/4h",), ""),
    "cm-1m": ("candles", "1m", "binance-cm", MIN, klines, _CM + "monthly/klines/{}/1m/", False, (), ""),
    "cm-1d": ("candles", "1d", "binance-cm", DAY, klines, _CM + "monthly/klines/{}/1d/", False, (), ""),
    "um-premium": ("premium", "1m", "binance-um", MIN, premium, _UM + "monthly/premiumIndexKlines/{}/1m/", False, ("premium/{}/1m",), ""),
    "cm-premium": ("premium", "1m", "binance-cm", MIN, premium, _CM + "monthly/premiumIndexKlines/{}/1m/", False, (), ""),
    "um-funding": ("funding", "event", "binance-um", None, funding, _UM + "monthly/fundingRate/{}/", False, ("New folder/fundingRate/{}",), "ts_ms is the settlement"),
    "cm-funding": ("funding", "event", "binance-cm", None, funding, _CM + "monthly/fundingRate/{}/", False, (), "ts_ms is the settlement"),
    "um-metrics": ("open_interest", "5m", "binance-um", 5 * MIN, metrics, _UM + "daily/metrics/{}/", True, ("metrics/{}", "metrics/metrics/{}"), SAMPLE),
    "cm-metrics": ("open_interest", "5m", "binance-cm", 5 * MIN, metrics, _CM + "daily/metrics/{}/", True, (), SAMPLE),
    "um-book": ("book_depth", "30s", "binance-um", MIN, book_depth, _UM + "daily/bookDepth/{}/", True, ("bookDepth/{}",),
                "about two samples a minute; a hole is more than a minute; known_ms estimated: one minute later"),
}
BINANCE.update({
    "cm-liquidations": ("liquidations", "event", "binance-cm", None, forced_closes, _CM + "daily/liquidationSnapshot/{}/", True, (),
                        "Binance's own file writes many rows twice: kept as they are, numbered in seq; order_side SELL closes a long"),
    "option-hours": ("options", "1h", "binance-option", HOUR, option_hours, "data/option/daily/EOHSummary/{}/", True, (),
                     "every contract, every hour, numbered in seq"),
    "option-index": ("options", "1s", "binance-option", 1000, vol_index, "data/option/daily/BVOLIndex/{}/", True, (), "known_ms estimated: one second later"),
})
EVENTS = ("cm-liquidations", "option-hours")   # many rows for one moment
NAME = re.compile(r"-(\d{4})-(\d\d)(?:-(\d\d))?(-provisional)?\.zip$")


def listed(name: str) -> Dict[str, Dict[str, int]]:
    """{symbol: {file: size}} of the archive, asked once a day at most (kept in WORK)."""
    prefix, _, tail = BINANCE[name][5].partition("{}/")
    if not prefix:
        return {}
    kept = WORK / f"list-{name}-{time.strftime('%Y%m%d', time.gmtime())}.json"
    if kept.exists():
        return json.loads(kept.read_text(encoding="utf-8"))
    symbols = [d[len(prefix):].strip("/") for d in archive_list(http_open, prefix, folders=True)[1] if d != prefix]
    with ThreadPoolExecutor(6) as pool:
        got = pool.map(lambda s: archive_list(http_open, f"{prefix}{s}/{tail}")[0], symbols)
        out = {s: {k.rsplit("/", 1)[1]: b for k, b in files if k.endswith(".zip")} for s, files in zip(symbols, got)}
    kept.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


DOLLARS = ("USDT", "USDC", "BUSD", "TUSD", "FDUSD", "USD")   # only pairs against a dollar, in this order


def coin_and_dollar(symbol: str) -> Tuple[str, str]:
    """BTCFDUSD: (BTC, FDUSD); a pair against anything else, a dated future or a settled contract: (symbol, "")."""
    end = next((d for d in sorted(DOLLARS, key=len, reverse=True) if symbol.endswith(d) and symbol != d), "")
    return (symbol[:-len(end)], end) if end else (symbol, "")


def leveraged(coin: str, coins: Any) -> bool:
    """UP, DOWN, BULL and BEAR tokens come two by two: JUP and SYRUP are coins, BTCUP has its BTCDOWN."""
    return any(coin.endswith(a) and coin[:-len(a)] + b in coins for a, b in
               (("UP", "DOWN"), ("DOWN", "UP"), ("BULL", "BEAR"), ("BEAR", "BULL")))


def wanted(there: Dict[str, Dict[str, int]], spot: bool) -> Dict[str, Dict[str, int]]:
    """From the archive, keep dollar-quoted pairs and exclude leveraged tokens. For each coin's dollar pairs
    the first of DOLLARS, a later one only for the months the earlier ones do not cover whole."""
    pairs: Dict[str, Dict[str, str]] = {}
    for symbol in there:
        coin, dollar = coin_and_dollar(symbol)
        if dollar:
            pairs.setdefault(coin, {})[dollar] = symbol
    out = {} if spot else {s: f for s, f in there.items() if "_" in s or s.endswith("SETTLED")}   # a contract of its own
    month = lambda n: tuple(map(int, NAME.search(n).group(1, 2)))   # noqa: E731
    beside = lambda m, k: divmod(m[0] * 12 + m[1] - 1 + k, 12)   # noqa: E731
    newest = max((month(n) for files in there.values() for n in files if NAME.search(n)), default=(0, 0))
    for coin, by in pairs.items():
        if spot and leveraged(coin, pairs):
            continue
        covered: set = set()
        for dollar in DOLLARS:
            files = {n: b for n, b in there.get(by.get(dollar, ""), {}).items() if NAME.search(n)}
            keep = {n: b for n, b in files.items() if month(n) not in covered}
            if keep:
                out[by[dollar]] = keep
            months = {month(n) for n in files}
            for m in months:   # the first and the last month of a pair are not whole: another pair may fill them
                (y0, m0), (y1, m1) = beside(m, -1), beside(m, 1)
                if (y0, m0 + 1) in months and ((y1, m1 + 1) in months or m == newest):
                    covered.add(m)
    return out


def on_desk(name: str) -> Dict[str, Dict[str, Path]]:
    """{symbol: {file: path}} of what the desk has."""
    out: Dict[str, Dict[str, Path]] = {}
    for pattern in BINANCE[name][7]:
        head, _, tail = pattern.partition("/{}")
        base = OLD_SPOT if head == "OLD" else DESK / head
        for coin in sorted(base.iterdir()) if base.is_dir() else ():
            place = coin / tail.strip("/")
            for f in place.glob("*.zip") if place.is_dir() else ():
                if NAME.search(f.name) and f.name.startswith(coin.name + "-"):
                    out.setdefault(coin.name, {}).setdefault(f.name, f)
    return out


def year_plan(desk: Dict[str, Path], there: Dict[str, int], per_day: bool) -> Dict[str, Dict[str, Tuple[Any, int]]]:
    """{year: {file: (path on the desk or None, size)}}. A whole month beats its days and its provisional file."""
    files: Dict[str, Tuple[Any, int]] = {n: (None, b) for n, b in there.items() if NAME.search(n)}
    for n, p in desk.items():
        s = p.stat()
        if time.time() - s.st_mtime > SETTLED_S:
            files[n] = (p, s.st_size)
    whole = {NAME.search(n).group(1, 2) for n in files if NAME.search(n).group(3, 4) == (None, None)}
    out: Dict[str, Dict[str, Tuple[Any, int]]] = {}
    for n in sorted(files):
        y, m, day, early = NAME.search(n).groups()
        if per_day or not (day or early) or (y, m) not in whole:
            out.setdefault(y, {})[n] = files[n]
            if per_day and (m, day) == ("12", "31"):   # a day may close with the first moment of the next year
                out.setdefault(str(int(y) + 1), {})[n] = files[n]
    return {y: out[y] for y in sorted(out)}


def fetched(url: str, size: int) -> bytes:
    """One archive file, checked against the MD5 the archive sends with it, else against its published SHA-256."""
    for k in range(5):
        try:
            got = POOL.request("GET", url, timeout=60, retries=False)
            if got.status != 200:
                raise OSError(got.status)
            raw, md5 = got.data, got.headers.get("ETag", "").strip('"')
            if hashlib.md5(raw).hexdigest() == md5:   # the archive's own mark of the file, in the same answer
                return raw
            want = POOL.request("GET", url + ".CHECKSUM", timeout=60, retries=False).data.decode().split()[0].lower()
            if hashlib.sha256(raw).hexdigest() == want:
                return raw
            error: Exception = OSError("not its published checksum")
        except (OSError, IndexError, urllib3.exceptions.HTTPError) as e:
            error = e
        time.sleep(5 * 2 ** k)
    raise OSError(f"{url}: {error}")


def binance_year(name: str, symbol: str, year: str, files: Dict[str, Tuple[Any, int]]) -> str:
    kind, interval, source, step, reader, folder, _, _, note = BINANCE[name]
    series = f"{source}_{symbol}"
    mark = lambda names: hashlib.sha256(json.dumps([[n, files[n][1]] for n in names]).encode()).hexdigest()   # noqa: E731
    if store.info(store.folder(kind, series, interval) / f"{year}.parquet").get("inputs") == mark(files):
        return "have"
    parts, good, count = [], [], 0
    for n, (path, size) in files.items():
        try:
            raw = path.read_bytes() if path else fetched(ARCHIVE + folder.format(urllib.parse.quote(symbol)) + urllib.parse.quote(n), size)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                part = reader(z.read(z.infolist()[0]), step)
        except (OSError, ValueError, IndexError, zipfile.BadZipFile, pa.ArrowInvalid) as e:
            trouble(f"{name} {symbol} {n}", e)   # the file is left out and named; the others go on
            continue
        count += len(part)
        parts.append(part)
        good.append(n)
    if not count:
        return "empty"
    table, same, other = pa.concat_tables(parts, promote_options="default"), 0, 0
    if name in EVENTS:
        table = table.take(pc.sort_indices(table["ts_ms"])).combine_chunks()   # stable: the source's order stays
        table = table.append_column("seq", numbered(table["ts_ms"].to_numpy()))
    else:
        table, same, other = in_order(table)
    if len(table) + same + other != count:
        raise ValueError(f"{series} {year}: rows lost")
    outside = pc.sum(pc.not_equal(pc.year(table["ts_ms"].cast(pa.timestamp("ms"))), int(year))).as_py() or 0
    if outside:
        table = table.filter(pc.equal(pc.year(table["ts_ms"].cast(pa.timestamp("ms"))), int(year)))
    if not len(table):
        return "empty"
    said = "; ".join(x for x in (note, f"{same} equal double rows dropped" if same else "",
                                 f"{other} double times with other values: the later row kept" if other else "",
                                 f"{outside} rows of another year left out" if outside else "") if x)
    store.write(table, kind, series, interval=interval, owner="a", symbol=symbol, source=source, step_ms=step,
                address=ARCHIVE + (folder or f"data/ (desk: {BINANCE[name][7][0]})").format(symbol), terms=BINANCE_TERMS,
                note=said, inputs=mark(good), may_shrink=len(good) == len(files))   # a file that failed is tried again
    proof(kind, interval, series, year, count, same + other + outside, table)
    return "new"


def proof(kind: str, interval: str, series: str, year: str, rows: int, dropped: int, table: pa.Table) -> None:
    """What the source said, kept apart from the store, so the last check compares two different things."""
    sums = {c: float(np.nansum(table[c].to_numpy().astype(float))) for c in table.column_names
            if not pa.types.is_string(table.schema.field(c).type)}
    with _lock, (WORK / "proof.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"path": f"{kind}/{interval}/{series}/{year}.parquet", "source_rows": rows,
                            "dropped": dropped, "rows": len(table), "sums": sums}, ensure_ascii=False) + "\n")


def binance(name: str, only: Optional[Callable[[str], bool]] = None, download: bool = True, threads: int = THREADS) -> None:
    desk, there = on_desk(name), wanted(listed(name), name.startswith("spot")) if download else {}
    jobs = [(s, y, f) for s in sorted(set(desk) | set(there)) if only is None or only(s)
            for y, f in year_plan(desk.get(s, {}), there.get(s, {}), BINANCE[name][6]).items()]
    jobs.sort(key=lambda j: (j[1], j[0]))   # the oldest years first
    done: Dict[str, int] = {}

    def one(job):
        if late():
            return
        try:
            got = binance_year(name, *job)
        except (OSError, ValueError, pa.ArrowException) as e:
            if "60 GB" in str(e):
                raise
            trouble(f"{name} {job[0]} {job[1]}", e)
            got = "failed"
        with _lock:
            done[got] = done.get(got, 0) + 1
            if sum(done.values()) % 200 == 0:
                print(f"{time.strftime('%H:%M:%S')} {name}: {sum(done.values())} of {len(jobs)} {done}", flush=True)
    with ThreadPoolExecutor(threads) as pool:
        for _ in pool.map(one, jobs):
            pass
    print(f"{time.strftime('%H:%M:%S')} {name}: {'stopped in time' if late() else 'ready'}, {len(jobs)} year files {done}", flush=True)


def kinds() -> None:
    """What every perpetual of Binance is made of, in its own words (feature_hours.kind_of). A contract that its list names no more keeps its kind."""
    path = store.ROOT / "listings" / "binance_kinds.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    with http_open(FAPI_INFO) as r:
        new = {s["symbol"]: s["underlyingType"] for s in json.load(r)["symbols"] if s.get("contractType") in ("PERPETUAL", "TRADIFI_PERPETUAL") and s.get("underlyingType")}
    if len(new) < 300:
        raise ValueError(f"Binance's list names only {len(new)} perpetuals")
    atomic_write(path, json.dumps({**old, **new}, ensure_ascii=False, sort_keys=True))
    print(f"{len(new)} perpetuals, {sum(kind != 'COIN' for kind in new.values())} of them no coin", flush=True)


# ---- What only the desk has -----------------------------------------------------------------------------------------

def put(table: pa.Table, kind: str, interval: str, source: str, symbol: str, *, step: Optional[int], address: str,
        terms: str, note: str = "", inputs: str = "", add: bool = False, sparse: bool = False) -> None:
    """One whole series: in order, written per year, with its proof."""
    if not len(table):
        return
    rows = len(table)
    table, same, other = in_order(table) if "seq" not in table.column_names else (table, 0, 0)
    said = "; ".join(x for x in (note, f"{same} equal double rows dropped" if same else "",
                                 f"{other} double times with other values: the later row kept" if other else "") if x)
    series = f"{source}_{symbol}"
    done = store.write(table, kind, series, interval=interval, owner="a", symbol=symbol, source=source, step_ms=step,
                       address=address, terms=terms, note=said, inputs=inputs, add=add, sparse=sparse, may_shrink=not add)
    if not add:
        years = pc.year(table["ts_ms"].cast(pa.timestamp("ms")))
        for path in done:
            part = table.filter(pc.equal(years, int(path.stem)))
            proof(kind, interval, series, path.stem, len(part), 0, part)
        with _lock, (WORK / "proof-series.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"series": f"{kind}/{interval}/{series}", "source_rows": rows, "dropped": same + other,
                                "rows": len(table)}, ensure_ascii=False) + "\n")


WORDS = ("inst", "side", "coin", "instrument_name", "symbol")
WHOLE = ("ts_ms", "ms", "day_ms", "fetched_ms", "expiry_ms", "open_time", "funding_time", "confirm")


def csv_table(raw: bytes) -> pa.Table:
    """A CSV with a header; every column a number, but the names."""
    head = raw.split(b"\n", 1)[0].decode().strip().split(",")
    kinds = {c: pa.string() if c in WORDS else pa.int64() if c in WHOLE else pa.float64() for c in head}
    got = pacsv.read_csv(io.BytesIO(raw), convert_options=pacsv.ConvertOptions(null_values=EMPTY, column_types=kinds))
    if len(got) != rows_in(raw)[0]:
        raise ValueError("rows lost while reading")
    return got


def day_files(files: List[Path]) -> pa.Table:
    """The desk's day files under each other. A power cut can leave a run of zero bytes in one: named and left out."""
    parts = []
    for f in files:
        raw = f.read_bytes()
        if b"\0" in raw:
            trouble(f"{f.parent.name}/{f.name}", f"{raw.count(bytes(1))} zero bytes in the desk's file, left out")
            raw = raw.replace(b"\0", b"")
        parts.append(csv_table(raw))
    return pa.concat_tables(parts)


def numbered(ts: np.ndarray) -> pa.Array:
    """0, 1, 2 ... for events in the same millisecond (ts in order)."""
    first = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
    return pa.array(np.arange(len(ts)) - np.repeat(first, np.diff(np.r_[first, len(ts)])), pa.int64())


def desk_rest() -> None:
    """OKX candles and funding, Coinalyze, Bybit's ratio, forced closes, the live book, Deribit's options."""
    own, okx_files = "collected by the desk, own use", dict(address="OKX market data history", terms="OKX public history files")

    def safe(what: str, work: Callable[[], None]) -> None:
        try:
            work()
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, pa.ArrowException) as e:
            trouble(f"desk {what}", e)

    def unzip(files: List[Path]) -> pa.Table:
        parts = []
        for f in files:
            with zipfile.ZipFile(f) as z:
                parts.append(csv_table(z.read(z.infolist()[0])))
        return pa.concat_tables(parts, promote_options="default")

    def okx_candles(t: pa.Table, symbol: str) -> None:
        t = t.filter(pc.equal(t["confirm"], 1))
        put(table_of(t["open_time"], pc.add(t["open_time"], MIN), open=t["open"], high=t["high"], low=t["low"],
                     close=t["close"], volume=t["vol"], volume_ccy=t["vol_ccy"], quote_volume=t["vol_quote"]),
            "candles", "1m", "okx", symbol, step=MIN, **okx_files, note="volume in contracts; unconfirmed rows left out")

    for coin in sorted((DESK / "okx/candlesticks").iterdir()):
        safe(coin.name, lambda: okx_candles(unzip(sorted((coin / "1m").glob("*.zip"))), f"{coin.name}-SWAP"))
    for coin in sorted((DESK / "okx/fundingrates").iterdir()):
        def fund() -> None:
            t = unzip(sorted(coin.glob("*.zip")))
            put(table_of(t["funding_time"], t["funding_time"], rate=t["funding_rate"]), "funding", "event", "okx",
                f"{coin.name}-SWAP", step=None, **okx_files, note="ts_ms is the settlement")
        safe(f"funding {coin.name}", fund)
    for f in sorted((DESK / "okx_history/xperp/1m").glob("*.csv")):
        safe(f.name, lambda: okx_candles(csv_table(f.read_bytes()), f.stem[:-8]))
    for f in sorted((DESK / "okx_history/candlesticks").rglob("*.zip")):
        def chain() -> None:
            t = unzip([f])
            for name in sorted(pc.unique(t["instrument_name"]).to_pylist()):
                okx_candles(t.filter(pc.equal(t["instrument_name"], name)), name)
        safe(f.name, chain)
    for f in sorted([*(DESK / "candles").glob("*.json"), *(DESK / "candles_live").glob("*.json")]):
        def seen() -> None:
            symbol, bar = f.stem.rsplit("_", 1)
            rows = [r for r in json.loads(f.read_bytes()) if str(r["confirm"]) == "1"]
            step, ts = STEP[bar.lower()], [int(r["ts"]) for r in rows]
            names = (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("quote_volume", "vol"))
            put(table_of(ts, [t + step for t in ts], **{n: pa.array([float(r[k]) for r in rows]) for n, k in names}),
                "candles", bar.lower(), "okx-live", symbol, step=step, address="OKX public candles as the desk read them",
                terms=own, add=True, note="the desk keeps only its last weeks; quote_volume is what the desk names vol")
        safe(f"{f.parent.name}/{f.name}", seen)
    for f in sorted((DESK / "coinalyze").glob("*.csv")):
        def alyze() -> None:
            symbol, bar = f.stem.rsplit("_", 1)
            bar = {"daily": "1d", "1hour": "1h", "5min": "5m"}[bar]
            t = csv_table(f.read_bytes())
            put(table_of(t["ms"], pc.add(t["ms"], STEP[bar]),
                         **{c: t[c] for c in ("oi_usd", "funding_pct", "liq_long_usd", "liq_short_usd")}),
                "open_interest", bar, "coinalyze", symbol, step=STEP[bar], address="https://api.coinalyze.net/v1",
                terms=own, note="Binance, Bybit and OKX added up")
        safe(f"coinalyze {f.name}", alyze)
    for f in sorted((DESK / "bybit").glob("*_ratio_1d.csv")):
        def ratio() -> None:
            t = csv_table(f.read_bytes())
            put(table_of(t["day_ms"], pc.add(t["day_ms"], DAY), buy_ratio=t["buy_ratio"], fetched_ms=t["fetched_ms"]),
                "open_interest", "1d", "bybit", f.name.split("_")[0], step=DAY, terms=own,
                address="https://api.bybit.com/v5/market/account-ratio",
                note="share of accounts that are long; known_ms estimated: the end of the day")
        safe(f"bybit {f.name}", ratio)
    for name in ("binance", "okx"):
        def forced() -> None:
            files = sorted((DESK / "liquidations").glob(f"{name}_*.csv"))
            t = day_files(files).sort_by("ts_ms").combine_chunks()
            put(table_of(t["ts_ms"], t["ts_ms"], seq=numbered(t["ts_ms"].to_numpy()),
                         **{c: t[c] for c in ("inst", "side", "price", "size")}),
                "liquidations", "event", name, "all", step=None, address=f"{name} public stream", terms=own,
                note="side: the position that was closed; size: Binance coins (coin futures: contracts), OKX contracts; "
                     "Binance sends at most one a second per coin")
        safe(f"liquidations {name}", forced)
    for coin in sorted((DESK / "live_book").iterdir()):
        def book() -> None:
            t = day_files(sorted(coin.glob("*.csv")))
            put(table_of(t["ms"], t["ms"], book_imb_02=t["book_imb_02"], book_imb_1=t["book_imb_1"]), "book_live",
                "event", "okx", coin.name, step=None, address="OKX public book as the desk read it", terms=own)
        safe(f"live_book {coin.name}", book)
    for f in sorted((DESK / "options").glob("*_hourly.csv")):
        def option() -> None:
            t = csv_table(f.read_bytes())
            put(table_of(t["ms"], t["ms"], **{c: t[c] for c in t.column_names if c != "ms"}), "options", "event",
                "deribit", f.name.split("_")[0], step=None, terms=own, note="one snapshot an hour, at its own minute",
                address="https://www.deribit.com/api/v2/public/get_book_summary_by_currency")
        safe(f"options {f.name}", option)


# ---- The old exchanges: Kraken's files, and public candles asked page by page ----------------------------------------

def kraken(folder: Path) -> None:
    """Kraken's own history files (1 minute, only minutes with a trade): the whole file and the quarters after it."""
    books = [zipfile.ZipFile(p) for p in [*folder.glob("Kraken_OHLCVT_Full.zip"), *sorted(folder.glob("Kraken_OHLCVT_2*.zip"))]]
    pairs: Dict[str, List[tuple]] = {}
    for b in books:
        for n in b.namelist():
            if n.endswith("_1.csv"):
                pairs.setdefault(n.rsplit("/", 1)[-1][:-6], []).append((b, n))
    names = ["ts_ms", "open", "high", "low", "close", "volume", "trades"]

    def one(pair: str) -> None:
        mark = json.dumps([[Path(b.filename).name, b.getinfo(n).file_size] for b, n in pairs[pair]])
        try:
            if any(store.info(p).get("inputs") == mark for p in store.folder("candles", f"kraken_{pair}", "1m").glob("*.parquet")):
                return
            parts = []
            for b, n in pairs[pair]:
                with _lock:
                    raw = b.read(n)
                parts.append(read_plain(raw, names, {"ts_ms": pa.int64(), "trades": pa.int64()}))
            t = pa.concat_tables(parts)
            ts = pc.multiply(t["ts_ms"], 1000)
            put(table_of(ts, pc.add(ts, MIN), **{c: t[c] for c in names[1:]}), "candles", "1m", "kraken", pair, step=MIN,
                sparse=True, address="https://support.kraken.com/articles/360047124832",
                terms="Kraken's free history files, own use", note="only minutes with a trade", inputs=mark)
        except (OSError, ValueError, zipfile.BadZipFile, pa.ArrowException) as e:
            trouble(f"kraken {pair}", e)
    with ThreadPoolExecutor(2) as pool:
        for k, _ in enumerate(pool.map(one, sorted(pairs))):
            if k % 100 == 99:
                print(f"{time.strftime('%H:%M:%S')} kraken: {k + 1} of {len(pairs)} pairs", flush=True)


class Refused(Exception):
    """The source said no: this source stops, nothing is tried around it."""


class Ask:
    """GET with a pause between requests; waits when the source says it is too much, and stops at a refusal."""

    def __init__(self, every_s: float):
        self.every, self.next = every_s, 0.0

    def __call__(self, url: str, whole: bool = False) -> Any:
        for k in range(6):
            time.sleep(max(0.0, self.next - time.monotonic()))
            self.next = time.monotonic() + self.every
            try:
                with http_open(url) as r:
                    raw = r.read()
                if not raw:
                    raise ValueError("no such market")
                return raw if whole else json.loads(raw)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 451):
                    raise Refused(f"{e.code} {url}")
                if e.code not in (400, 429) and e.code < 500 or e.code == 400 and k == 2:   # Poloniex says 400 now and then
                    raise ValueError(f"{e.code} {url} {e.read()[:100]!r}")
                wait = int(e.headers.get("Retry-After") or 0) or (10 if e.code == 400 else 60) * (k + 1)
            except OSError:
                wait = 15 * (k + 1)
            time.sleep(min(wait, 600))
        raise Refused(f"no answer after six tries: {url}")


def follow(kind: str, interval: str, source: str, symbol: str, first: int, last: Optional[int],
           pages: Callable[[int, int], Iterator[pa.Table]], *, step: int, **about: Any) -> int:
    """Go on where the store stopped: pages(from, to) gives tables in order; written per 200,000 rows."""
    files = sorted(store.folder(kind, f"{source}_{symbol}", interval).glob("*.parquet"))
    if files:
        have = store.pq.read_table(files[-1], columns=["ts_ms"], partitioning=None)["ts_ms"]
        first = max(first, have[-1].as_py() + step)
    end = min(last or 2**62, int(time.time() * 1000) - 5 * MIN - step)   # only periods that are over
    kept: List[pa.Table] = []
    new = 0

    def save() -> None:
        if kept:
            put(pa.concat_tables(kept), kind, interval, source, symbol, step=step, add=True, **about)
        kept.clear()
    for page in pages(first, end) if first <= end else ():
        page = page.filter(pc.and_(pc.greater_equal(page["ts_ms"], first), pc.less_equal(page["ts_ms"], end)))
        if len(page):
            kept.append(page)
            new += len(page)
        if late():
            break
        if sum(map(len, kept)) >= 200_000:
            save()
    save()
    return new


def candles(rows: List[tuple], step: int, extra: Tuple[str, ...] = ()) -> pa.Table:
    """rows of (ts_ms, open, high, low, close, volume, ...extra)."""
    names = ("open", "high", "low", "close", "volume", *extra)
    ts = [int(r[0]) for r in rows]
    return table_of(ts, [t + step for t in ts],
                    **{n: pa.array([float(r[i + 1]) for r in rows], pa.float64()) for i, n in enumerate(names)})


def each(source: str, symbols: List[str], work: Callable[[str], int]) -> None:
    for s in symbols:
        if late():
            print(f"{source}: stopped in time before {s}", flush=True)
            return
        try:
            print(f"{time.strftime('%H:%M:%S')} {source} {s}: {work(s)} new rows", flush=True)
        except Refused as e:
            trouble(source, f"stopped: {e}")
            print(f"{source} refused: {e}", flush=True)
            return
        except (ValueError, KeyError, IndexError, TypeError, pa.ArrowException) as e:
            trouble(f"{source} {s}", e)


def first_day(get: Callable[[int], List[tuple]], days: int) -> Optional[int]:
    """The first day with a trade, looked for from 2014 on; get(from) gives daily rows."""
    for at in range(FROM, int(time.time() * 1000), days * DAY):
        found = next((r[0] for r in get(at) if float(r[5]) > 0), None)
        if found is not None:
            return found
    return None


def windows(get: Callable[[int], List[tuple]], step: int, size: int, extra: Tuple[str, ...] = ()) -> Callable[[int, int], Iterator[pa.Table]]:
    """pages for follow() from a source that is asked per window of size periods."""
    def pages(at: int, end: int) -> Iterator[pa.Table]:
        while at <= end:
            rows = get(at)
            if rows:
                yield candles(rows, step, extra)
            at += size * step
    return pages


def bitstamp() -> None:
    ask = Ask(0.25)   # they allow 400 a second and 10,000 in ten minutes

    def work(symbol: str) -> int:
        def get(start: int, step: int = MIN) -> List[tuple]:
            got = ask(f"https://www.bitstamp.net/api/v2/ohlc/{symbol}/?step={step // 1000}&limit=1000&start={start // 1000}")
            return [(int(r["timestamp"]) * 1000, r["open"], r["high"], r["low"], r["close"], r["volume"]) for r in got["data"]["ohlc"]]
        first = first_day(lambda at: get(at, DAY), 1000)
        return 0 if first is None else follow(
            "candles", "1m", "bitstamp", symbol.upper(), first, None, windows(get, MIN, 1000), step=MIN, sparse=True,
            address="https://www.bitstamp.net/api/v2/ohlc/", terms="Bitstamp public data, own use",
            note="Bitstamp itself writes minutes without a trade, with volume 0")
    each("bitstamp", ["btcusd", "ethusd", "xrpusd", "ltcusd", "bchusd"], work)


OLD_BITFINEX = ("DRK DSH IOT BCH BTG QTM EDO SAN AVT DAT QSH YYW GNT SNT BAT ZRX TNB SPK MNA FUN AID SNG REP ELF NEO OMG EOS ETC "
                "XMR ZEC RRT BCC BCU BSV BAB FTT SRM LEO RCN RLC TRX XLM XVG VET MKR DGB CTX CNN BOX NEC ODE GTX HOT IOS POA").split()


def bitfinex() -> None:
    ask, api = Ask(2.6), "https://api-pub.bitfinex.com/v2/"   # 30 a minute are allowed
    pairs = [p for p in ask(api + "conf/pub:list:pair:exchange")[0] if p.endswith("USD")]
    pairs += [f"{c}USD" if len(c) == 3 else f"{c}:USD" for c in [*OLD_BITFINEX, *ask(api + "conf/pub:list:currency")[0]]]
    first = ["BTCUSD", "LTCUSD", "ETHUSD", "DRKUSD", "XRPUSD", "ETCUSD", "XMRUSD", "ZECUSD", "DSHUSD"]
    skip = re.compile(r"TEST|F0|2\d{3}|^(EUR|GBP|JPY|USD|CALCPB|CMTPL|CH100|CMSTR)")
    names = [p for p in dict.fromkeys([*first, *pairs]) if not skip.search(p)]

    def pages_of(what: str, table: Callable[[list], pa.Table]) -> Callable[[int, int], Iterator[pa.Table]]:
        def pages(at: int, end: int) -> Iterator[pa.Table]:
            while at <= end:
                rows = ask(f"{api}{what}/hist?limit=10000&sort=1&start={at}&end={end}")
                if not rows:
                    return
                yield table(rows)
                at = rows[-1][0] + 1
        return pages

    def work(symbol: str) -> int:   # theirs: open close high low
        table = lambda rows: candles([(r[0], r[1], r[3], r[4], r[2], r[5]) for r in rows], MIN)   # noqa: E731
        return follow("candles", "1m", "bitfinex", symbol.replace(":", "-"), FROM, None,
                      pages_of(f"candles/trade:1m:t{symbol}", table), step=MIN, sparse=True,
                      address=f"{api}candles/trade:1m:t{symbol}/hist", terms="Bitfinex public data, own use",
                      note="only minutes with a trade")

    def held(name: str) -> int:
        symbol, side = name.split()

        def table(rows: list) -> pa.Table:
            ts = [r[0] for r in rows]
            coins = pa.array([None if r[1] is None else float(r[1]) for r in rows], pa.float64())
            return table_of(ts, [t + MIN for t in ts], coins=coins)
        return follow("open_interest", "1m", "bitfinex", f"{symbol}-margin-{side}", FROM, None,
                      pages_of(f"stats1/pos.size:1m:t{symbol}:{side}", table), step=MIN, address=api + "stats1/pos.size",
                      terms="Bitfinex public data, own use",
                      note="open margin positions in coins; known_ms estimated: one minute later")
    each("bitfinex", names[:9], work)
    each("bitfinex positions", [f"{s} {side}" for s in ("BTCUSD", "ETHUSD", "LTCUSD", "XRPUSD") for side in ("long", "short")], held)
    each("bitfinex", names[9:], work)


def coinbase() -> None:
    ask, api = Ask(0.25), "https://api.exchange.coinbase.com/products"   # 10 a second are allowed
    pairs = sorted(p["id"] for p in ask(api) if p["quote_currency"] == "USD")
    iso = lambda ms: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))   # noqa: E731

    def series(symbol: str, bar: str) -> int:
        def get(at: int, step: int = STEP[bar]) -> List[tuple]:   # theirs: time low high open close volume, newest first
            got = ask(f"{api}/{symbol}/candles?granularity={step // 1000}&start={iso(at)}&end={iso(at + 299 * step)}")
            return [(r[0] * 1000, r[3], r[2], r[1], r[4], r[5]) for r in reversed(got)]
        first = first_day(lambda at: get(at, DAY), 300)
        return 0 if first is None else follow(
            "candles", bar, "coinbase", symbol, first, None, windows(get, STEP[bar], 300), step=STEP[bar], sparse=True,
            address=f"{api}/{symbol}/candles", terms="Coinbase public market data, own use, not to be passed on",
            note="only periods with a trade")
    each("coinbase 1h", pairs, lambda s: series(s, "1h"))
    each("coinbase 1m", ["BTC-USD", "ETH-USD", "LTC-USD"], lambda s: series(s, "1m"))


def poloniex() -> None:
    ask, api = Ask(0.2), "https://api.poloniex.com/markets"
    pairs = sorted(m["symbol"] for m in ask(api) if m["symbol"].endswith("_USDT")
                   and int(m["visibleStartTime"] or 0) < 1_661_990_400_000)   # moved over from the old exchange in 2022

    def series(symbol: str, bar: str, last: Optional[int]) -> int:
        name = {MIN * 5: "MINUTE_5", HOUR: "HOUR_1", DAY: "DAY_1"}

        def get(at: int, step: int = STEP[bar]) -> List[tuple]:   # theirs: low high open close amount quantity ...
            got = ask(f"{api}/{symbol}/candles?interval={name[step]}&startTime={at}&endTime={at + 499 * step}&limit=500")
            return sorted((int(r[12]), r[2], r[1], r[0], r[3], r[5], r[4]) for r in got)
        first = first_day(lambda at: get(at, DAY), 500)
        return 0 if first is None else follow(
            "candles", bar, "poloniex", symbol, first, last, windows(get, STEP[bar], 500, ("quote_volume",)),
            step=STEP[bar], sparse=True, address=f"{api}/{symbol}/candles", terms="Poloniex public data, own use",
            note="Poloniex itself writes periods without a trade; only markets it still lists")
    each("poloniex 1h", pairs, lambda s: series(s, "1h", None))
    each("poloniex 5m", pairs, lambda s: series(s, "5m", 1_577_836_799_999))   # to the end of 2019


def sizes() -> None:
    """How big each kind is at Binance and how much of it the desk has, before anything is fetched."""
    for name in BINANCE:
        everything, desk = listed(name), on_desk(name)
        there = wanted(everything, name.startswith("spot"))
        month = [f"{y}-{m}" for files in there.values() for y, m, *_ in (NAME.search(n).groups() for n in files if NAME.search(n))]
        want = {s: {n: b for n, b in files.items() if n not in desk.get(s, {})} for s, files in there.items()}
        print(name, "symbols", len(there), "from", min(month, default="-"), "files", len(month), "GB",
              round(sum(sum(f.values()) for f in there.values()) / 1e9, 2), "of", round(sum(sum(f.values()) for f in everything.values()) / 1e9, 2), "| desk symbols", len(desk), "| to fetch files",
              sum(map(len, want.values())), "GB", round(sum(sum(f.values()) for f in want.values()) / 1e9, 2), flush=True)


CDD = "https://www.cryptodatadownload.com/cdd/"


def cdd_table(raw: bytes, step: int) -> pa.Table:
    """A CryptoDataDownload file: the address, the column names, then the rows, newest first."""
    head, _, body = raw.replace(b"\r", b"").partition(b"\n")
    if b"unix" not in head.lower():
        head, _, body = body.partition(b"\n")
    names = [re.sub(r"\W+", "_", c.strip().lower()) for c in head.decode().split(",")]
    if names[0] != "unix" or "close" not in names:
        raise ValueError(f"other columns than expected: {names[:8]}")
    t = read_plain(body, names, {"date": pa.string(), "symbol": pa.string(), "tic": pa.string()})
    unix = t["unix"].to_numpy()
    ts = np.where(unix < 1e11, unix * 1000, unix).round().astype("int64")   # seconds in some files, milliseconds in others
    said = pc.utf8_slice_codeunits(pc.utf8_replace_slice(t["date"], 10, 11, " "), 0, 10).to_numpy(zero_copy_only=False)
    if (ts.astype("datetime64[ms]").astype("datetime64[D]").astype(str) != said).any():
        raise ValueError("unix and date name another day")
    return table_of(ts, ts + step, **{c: t[c] for c in names if c not in ("unix", "date", "symbol", "tic")})


def gone_exchanges() -> None:
    """Exchanges and markets that are gone, or that no longer give their old coins, as CryptoDataDownload kept them."""
    ask, bars = Ask(1.0), {"day": "1d", "hour": "1h"}
    for exchange in ("poloniex", "bittrex", "ftx", "exmo", "gemini"):
        have = [(f, *f["symbol"].split("/")) for f in ask(f"https://api.cryptodatadownload.com/v1/data/ohlc/{exchange}/available")["data"]
                if f["timeframe"] in bars and f["file"].startswith(CDD) and f["symbol"].count("/") == 1]
        coins = {coin for _, coin, _ in have}
        files = {f["file"].rsplit("/", 1)[1]: bars[f["timeframe"]] for f, coin, other in have
                 if other in DOLLARS and not leveraged(coin, coins)}

        def one(name: str) -> int:
            symbol, bar = name.rsplit("_", 1)[0].split("_", 1)[1], files[name]
            if any(store.info(p).get("inputs") == name for p in store.folder("candles", f"{exchange}-cdd_{symbol}", bar).glob("*.parquet")):
                return 0   # shortcut: a file is taken once; these markets are closed or have a better source for new days
            t = cdd_table(ask(CDD + urllib.parse.quote(name), whole=True), STEP[bar])
            put(t, "candles", bar, f"{exchange}-cdd", symbol, step=STEP[bar], address=CDD + name, inputs=name, sparse=True,
                terms="CryptoDataDownload, free", note="as CryptoDataDownload kept it")
            return len(t)
        each(f"cdd {exchange}", sorted(files), one)


def minutes_of(trades: Iterator[pa.RecordBatch]) -> Tuple[pa.Table, int]:
    """1 minute candles from trades (unix seconds, price, amount) in the order of the file: (table, trades read)."""
    parts, count = [], 0

    def merged(tables: List[pa.Table]) -> pa.Table:
        t = pa.concat_tables(tables)
        got = pa.TableGroupBy(t, "ts_ms", use_threads=False).aggregate(
            [("open", "first"), ("high", "max"), ("low", "min"), ("close", "last"), ("volume", "sum"), ("trades", "sum")])
        return got.select(["ts_ms", "open_first", "high_max", "low_min", "close_last", "volume_sum", "trades_sum"]).rename_columns(t.column_names)
    for b in trades:
        count += len(b)
        ts = pa.array(b.column(0).to_numpy().astype("int64") // 60 * MIN)
        parts.append(merged([pa.table({"ts_ms": ts, "open": b.column(1), "high": b.column(1), "low": b.column(1), "close": b.column(1),
                                       "volume": b.column(2), "trades": pa.array(np.ones(len(b), "int64"))})]))
    if not parts:
        return pa.table({"ts_ms": pa.array([], pa.int64())}), 0
    t = merged(parts).sort_by("ts_ms")
    if pc.sum(t["trades"]).as_py() != count:
        raise ValueError("trades lost")
    return table_of(t["ts_ms"], pc.add(t["ts_ms"], MIN), **{c: t[c] for c in t.column_names[1:]}), count


def bitcoincharts() -> None:
    """Every bitcoin trade of the old exchanges against the dollar (Mt.Gox, BTC-e) until 2016 and later, from the files of
    Bitcoincharts that the Web Archive kept: of each file its biggest copy, as 1 minute candles."""
    ask, web = Ask(5.0), "https://web.archive.org/"
    raw = ask(web + "cdx/search/cdx?url=api.bitcoincharts.com/v1/csv/*&output=text&fl=timestamp,original,length&filter=statuscode:200&limit=20000", whole=True)
    best: Dict[str, Tuple[int, str]] = {}
    for line in raw.decode().splitlines():
        at, url, size = line.split(" ")
        if url.endswith(".csv.gz"):
            name = url.rsplit("/", 1)[1][:-7]
            best[name] = max(best.get(name, (0, "")), (int(size), f"{web}web/{at}id_/{url}"))
    names = pacsv.ReadOptions(column_names=["unix", "price", "amount"], block_size=1 << 24)
    kinds = pacsv.ConvertOptions(column_types={"unix": pa.float64(), "price": pa.float64(), "amount": pa.float64()})

    def one(name: str) -> int:
        size, url = best[name]
        if any(store.info(p).get("inputs") == url for p in store.folder("candles", f"bitcoincharts_{name}", "1m").glob("*.parquet")):
            return 0
        kept = WORK / f"{name}.csv.gz"
        try:
            time.sleep(5)
            with http_open(url) as r, kept.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if abs(kept.stat().st_size - size) > 5000:   # the archive's length counts the headers too
                raise ValueError(f"{kept.stat().st_size} bytes came of {size}")
            with pa.input_stream(str(kept), compression="gzip") as stream:
                table, count = minutes_of(pacsv.open_csv(stream, read_options=names, convert_options=kinds))
            put(table, "candles", "1m", "bitcoincharts", name, step=MIN, sparse=True, address=url, inputs=url, terms="Bitcoincharts, free, by the Web Archive",
                note=f"bitcoin at that exchange; candles made here from its {count} trades; only minutes with a trade")
            return len(table)
        except OSError as e:   # one file less, not the end of the source
            raise ValueError(e)
        finally:
            kept.unlink(missing_ok=True)
    ours = ("bitstampUSD", "bitfinexUSD", "coinbaseUSD", "krakenUSD")   # those come from the exchanges themselves
    each("bitcoincharts", sorted((n for n in best if n.endswith("USD") and n not in ours), key=lambda n: -best[n][0]), one)


def exchanges() -> None:
    """The four exchanges that are asked page by page, next to each other: each has its own pace."""
    with ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(f) for f in (bitstamp, bitfinex, coinbase, poloniex)]:
            try:
                job.result()
            except (Refused, OSError, ValueError, KeyError) as e:
                trouble("exchanges", e)


STEPS: Dict[str, Callable[[], None]] = {
    "exchanges": exchanges, "kinds": kinds,
    "sizes": sizes,
    **{f"desk:{n}": (lambda n=n: binance(n, download=False)) for n in BINANCE if BINANCE[n][7]},
    **{n: (lambda n=n: binance(n)) for n in BINANCE if BINANCE[n][5]},
    "desk": desk_rest, "kraken": lambda: kraken(WORK.parent / "kraken"), "bitstamp": bitstamp, "bitfinex": bitfinex,
    "coinbase": coinbase, "poloniex": poloniex, "gone": gone_exchanges, "bitcoincharts": bitcoincharts, "catalogue": lambda: print(store.catalogue("a").num_rows, "files"),
}


def main(argv: List[str]) -> int:
    if argv[:1] == ["--minutes"]:
        UNTIL[0], argv = time.monotonic() + 60 * float(argv[1]), argv[2:]
    if not argv or any(a not in STEPS for a in argv):
        print("steps:", " ".join(STEPS))
        return 2
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    if not kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x40):   # idle
        raise OSError("idle priority was not given")
    pa.set_cpu_count(2)
    WORK.mkdir(parents=True, exist_ok=True)
    for a in argv:
        if late():
            break
        print(f"{time.strftime('%H:%M:%S')} {a}", flush=True)
        STEPS[a]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
