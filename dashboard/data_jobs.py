"""one job on the old data, started by a button of the Data sources panel: verify, update or download one source of the store.

    python -m dashboard.data_jobs verify|update|download <source> --root <desk>

It only runs what  already has (market_coins, market_wide, feature_live, market_store.catalogue), one after the other, at the
lowest priority, and says in state/data_job.json where it is. It stops by itself between two files when a training round opens.
Nothing is ever written over by less: a file whose new answer misses a row or a number that is here stays as it is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import threading
import time
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

BINANCE = ("binance-um", "binance-spot", "binance-cm", "binance-option")
ASKED = ("bitstamp", "bitfinex", "coinbase", "poloniex")   # page by page, on from the last row that is here
STEP_SECONDS = 240   # start before minute 40, finish before Demo's market-wide reads at minute 50
# source: the programs that bring its newest rows. coins: market_coins, wide: market_wide, live: feature_live
UPDATE: Dict[str, Tuple[Tuple[str, str], ...]] = {
    **{s: (("coins", "binance"),) for s in BINANCE},
    **{s: (("coins", s),) for s in ASKED},
    **{s: (("coins", "desk_rest"),) for s in ("binance", "bybit", "coinalyze", "okx", "okx-live")},
    "deribit": (("coins", "desk_rest"), ("wide", "dvol")),
    "alternative.me": (("live", "feargreed"),),
    "bea": (("wide", "calendars"),),
    "blockchain.com": (("wide", "blockchain"),),
    "bls": (("wide", "economy"),),
    "boj": (("wide", "m2_asia"),),
    "cboe": (("wide", "cboe"),),
    "coinmarketcap": (("wide", "coinmarketcap"),),
    "coinmetrics": (("wide", "network"), ("wide", "market_cap")),
    "coinpaprika": (("wide", "desk_daily"),),
    "defillama": (("wide", "stablecoins"), ("wide", "desk_daily")),
    "ecb": (("wide", "m2_euro"), ("wide", "dollar")),
    "eia": (("wide", "oil"),),
    "farside": (("live", "etf_flows"),),
    "federalreserve": (("wide", "dollar"), ("wide", "m2_us"), ("live", "fomc"), ("wide", "calendars")),
    "fred": (("wide", "desk_macro"),),
    "newyorkfed": (("wide", "fed_funds"),),
    "philadelphiafed": (("wide", "economy"),),
    "sec": (("wide", "grayscale"),),
    "us_treasury": (("wide", "treasury"),),
    "worldbank": (("wide", "worldbank"),),
    "yahoo": (("wide", "yahoo"),)}
NO_UPDATE = {
    "kraken": "Kraken gives its history as files that are downloaded by hand.",
    "bitcoincharts": "These exchanges are gone; nothing new comes.",
    "whale_alert": "This is your own export. New messages come in by themselves, see Whale Alert above.",
    "gdelt": "The news history has its own program that runs by itself.",
    "dukascopy": "Update now for gold stands on the Training page, Market downloads."}

# A PC without any history: every free program above that can begin with nothing, then Binance's futures, then a start for Training
FIRST = "first"
FIRST_SECONDS = 1800   # a whole history takes longer than an update, and there is no Demo yet that waits for it
FIRST_STEPS = (*dict.fromkeys(step for steps in UPDATE.values() for step in steps
                              if step[0] != "coins" and not step[1].startswith("desk_")), ("coins", "binance"))


def offer(source: str) -> Dict[str, str]:
    """Why Update or Download can not be pressed for this source; nothing when it can."""
    out, gone = {}, source.endswith("-cdd")
    if gone:
        out["no_update"] = "A file of CryptoDataDownload is taken once. Download brings the ones that are missing here."
    elif source not in UPDATE:
        out["no_update"] = NO_UPDATE.get(source, "There is no free program on the desk that brings new rows of this source.")
    if source in ASKED or source == "deribit":
        out["no_download"] = "Update goes on from the last row that is here. There is no program that fetches older years again."
    elif source not in BINANCE and not gone:
        out["no_download"] = ("Update takes what the source gives and adds what is missing here." if source in UPDATE
                              else "There is no free program on the desk that downloads this source.")
    return out


class Stopped(Exception):
    pass


def _stamp(path: Path) -> Optional[Tuple[int, int]]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


def keeper(real: Callable[..., Any], stop: Callable[[], bool], store: Any) -> Callable[..., Any]:
    """market_store.write that never loses what is here: every time stays, and no column gets fewer numbers."""
    import pyarrow.compute as pc

    def filled(column: Any) -> int:
        empty = pc.sum(pc.is_nan(column)).as_py() or 0 if store.pa.types.is_floating(column.type) else 0
        return len(column) - column.null_count - empty

    def write(table: Any, kind: str, name: str, *, interval: Any, add: bool = False, root: Path = store.ROOT,
              publish=None, **kw: Any) -> Any:
        if stop():
            raise Stopped
        base = store.folder(kind, name, interval, root)
        paths = sorted(base.glob("*.parquet")) if interval else [base / f"{name}.parquet"]
        stamps = {path: _stamp(path) for path in paths} if publish else {}
        for path in () if add else paths:
            part = table.filter(pc.equal(pc.year(table["ts_ms"].cast(store.pa.timestamp("ms"))), int(path.stem))) if interval else table
            if not path.exists() or interval and not len(part):
                continue
            old = store.pq.read_table(path, partitioning=None)
            if "seq" in old.column_names and "seq" in part.column_names:
                indices = {(t, seq): i for i, (t, seq) in enumerate(zip(part["ts_ms"].to_pylist(), part["seq"].to_pylist()))}
                at = store.pa.array([indices.get(key) for key in zip(old["ts_ms"].to_pylist(), old["seq"].to_pylist())], store.pa.int64())
            else:
                at = pc.index_in(old["ts_ms"], value_set=part["ts_ms"].combine_chunks())
            if at.null_count or len(part) < len(old) or any(c not in part.column_names or filled(part[c]) < filled(old[c]) for c in old.column_names):
                raise ValueError(f"{kind}/{name}: kept what is here, the new answer misses rows or numbers")
            for col in old.column_names:
                before, after = old[col], part[col]
                if col == "seq" or col.endswith("_ms") or not (store.pa.types.is_floating(before.type) or store.pa.types.is_integer(before.type)):
                    continue
                compared = pc.take(after, at)
                seen = pc.is_valid(before)
                present = pc.is_valid(compared)
                if store.pa.types.is_floating(before.type):
                    seen = pc.and_(seen, pc.fill_null(pc.invert(pc.is_nan(before)), False))
                if store.pa.types.is_floating(compared.type):
                    present = pc.and_(present, pc.fill_null(pc.invert(pc.is_nan(compared)), False))
                if pc.any(pc.and_(seen, pc.invert(present))).as_py():
                    raise ValueError(f"{kind}/{name}: kept what is here, the new answer misses numbers in {col}")
                changed = pc.sum(pc.and_(seen, pc.not_equal(before, compared))).as_py() or 0
                if changed >= 3 and changed * 10 > filled(before):
                    raise ValueError(f"{kind}/{name}: kept what is here, {changed} old values changed in {col}")
        # Only the final rename differs, and only in this job's own process: market_store.py is in the training code list, a change there would start a round.
        move = store.durable_replace
        if publish:
            store.durable_replace = lambda draft, path: publish(draft, path, stamps.get(path))
        try:
            return real(table, kind, name, interval=interval, add=add, root=root, **{**kw, "may_shrink": False})
        finally:
            store.durable_replace = move
    return write


class Job:
    def __init__(self, root: Path, what: str, source: str):
        from dashboard import data_input
        from engine.core.state import atomic_write

        self.file, self._write = Path(root) / "state" / "data_job.json", atomic_write
        self._open = lambda: data_input.round_state(root) != "none"
        self._seen, self._said, self.bad = (0.0, False), 0.0, 0
        try:
            started = json.loads(self.file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            started = {}
        self.book: Dict[str, Any] = {"name": source, "started_s": time.time(), **started, "state": "running", "what": what, "source": source,
                                     "said": "Starting", "done": 0, "total": None, "wrong": []}

    def tell(self, said: str = "", *, now: bool = False, **more: Any) -> None:
        self.book.update(more, **({"said": said} if said else {}))
        if now or time.time() - self._said > 1:
            self._said = time.time()
            self._write(self.file, json.dumps(self.book, ensure_ascii=False))

    def wrong(self, text: str) -> None:
        self.bad += 1
        self.book["wrong"] = [*self.book["wrong"], text[:300]][-30:]
        print("WRONG", text, flush=True)

    def stop(self) -> bool:
        """A training round opened: the store stays as it is from here."""
        if time.time() - self._seen[0] > 2:
            self._seen = time.time(), self._open()
        return self._seen[1]


def _rows(store: Any, source: str) -> List[Dict[str, Any]]:
    if not any(store.ROOT.glob("catalog-*.parquet")):   # a new PC
        return []
    return [r for r in store.catalog(store.ROOT).to_pylist() if source in (FIRST, r["source"])]


def verify(job: Job, store: Any, source: str) -> str:
    """Every file against the store's own list: there, readable, the same to the last bit, times in order. Reads only."""
    rows = _rows(store, source)
    total, done, newer, files = sum(r["bytes"] for r in rows), 0, 0, 0
    for n, r in enumerate(rows, 1):
        if job.stop():
            raise Stopped
        job.tell(f"File {n:,} of {len(rows):,}: {r['path']}", done=done, total=total)
        path, bad = store.ROOT / r["path"], []
        try:
            written = path.stat().st_mtime_ns != r["mtime_ns"]
            with path.open("rb") as f:
                same = hashlib.file_digest(f, "sha256").hexdigest() == r["sha256"]
            names = [c for c in ("ts_ms", "known_ms", "seq") if c in store.pq.read_schema(path).names]
            bad = store.problems(store.pq.read_table(path, columns=names, partitioning=None), r["step_ms"])
            if not same and not written:
                bad.append("not what the list says, while nobody wrote it")
            newer += written and not same
        except Exception as error:  # noqa: BLE001  this file is named, the others go on
            bad = [f"can not be read ({type(error).__name__})"]
        files += bool(bad)
        for text in bad:
            job.wrong(f"{r['path']}: {text}")
        done += r["bytes"]
    job.tell(done=total, total=total)
    return f"{len(rows):,} files checked, {files or 'none'} wrong" + (f"; {newer:,} were written after the list was made" if newer else "")


def _binance(job: Job, coins: Any, source: str, known: Optional[set]) -> None:
    year, seen = coins.binance_year, [0]

    def one(kind: str, symbol: str, y: str, files: Any) -> str:
        seen[0] += 1
        job.tell(f"{kind} {symbol} {y}: {seen[0]:,} year files looked at")
        return year(kind, symbol, y, files)
    coins.binance_year = one
    try:
        for kind in [k for k, v in coins.BINANCE.items() if v[2] == source]:
            if not job.stop():
                coins.binance(kind, only=known.__contains__ if known is not None else None, threads=4)
    finally:
        coins.binance_year = year


def _wide(job: Job, head: str, where: str, name: str) -> None:
    from engine.core import runlock
    from engine.core.state import durable_replace
    from engine.market import feature_live, market_wide

    lockfile = feature_live.LIVE / "refresh.lock"
    while (time.gmtime().tm_min >= 40 or runlock.is_locked(lockfile)) and not job.stop():
        job.tell(f"{head}: waits until the hour has passed, Demo reads its sources now")
        time.sleep(5)
    deadline = time.monotonic() + (FIRST_SECONDS if job.book["source"] == FIRST else STEP_SECONDS)
    store, get, direct_get = market_wide.store, market_wide.get, market_wide.SESSION.get
    write = store.write

    def remaining() -> float:
        if job.stop():
            raise Stopped
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(f"{name}: Update reached its time limit")
        return left

    def request(send: Callable[..., Any], *args: Any, **kw: Any) -> Any:
        left = remaining()
        reply = Future()

        def ask() -> None:
            try:
                reply.set_result(send(*args, **kw))
            except Exception as error:
                reply.set_exception(error)

        # A stuck HTTP read can only return a response. It has no writer and dies with this job's own process.
        threading.Thread(target=ask, daemon=True).start()
        try:
            return reply.result(timeout=left)
        except TimeoutError:
            raise TimeoutError(f"{name}: Update reached its time limit") from None

    def publish(draft: Path, path: Path, before: Optional[Tuple[int, int]]) -> None:
        lock = None

        def ready() -> bool:
            nonlocal lock
            remaining()
            lock = runlock.acquire(lockfile)
            if lock is None or _stamp(path) != before:
                raise OSError(f"{path.name}: Demo has priority, kept the current file")
            return True

        try:
            # Flush before taking the lock. Only the final rename gets one attempt under it.
            durable_replace(draft, path, tries=1, in_time=ready)
        finally:
            runlock.release(lock)

    try:
        remaining()
        market_wide.get = partial(request, get)
        market_wide.SESSION.get = partial(request, direct_get)
        store.write = partial(write, publish=publish)
        (feature_live.JOBS[name][0] if where == "live" else getattr(market_wide, name))()
        remaining()
    except (Stopped, TimeoutError):
        raise
    except Exception as error:  # noqa: BLE001  one program that fails is named, the others go on
        job.wrong(f"{name}: {type(error).__name__}: {error}")
    finally:
        store.write = write
        market_wide.get = get
        market_wide.SESSION.get = direct_get


def bitcoin_whole(data: Path) -> bool:
    """Every month file of Bitcoin since 2020 that a training starts from. The newest month may still miss: Binance needs some days."""
    now = time.gmtime()
    last = now.tm_year * 12 + now.tm_mon - 3   # the month before the last full one
    return all((data / "klines" / "BTCUSDT" / step / f"BTCUSDT-{step}-{m // 12}-{m % 12 + 1:02}.zip").is_file()
               for step in ("1m", "4h", "1d") for m in range(2020 * 12, last + 1))


def _candles(job: Job) -> None:
    """Bitcoin's month files, whole or not at all: a training round can start from these, and gets every other coin itself."""
    from engine.market import download_binance

    data = job.file.parents[1] / "data"
    if bitcoin_whole(data) or job.stop():
        return
    job.tell("Bitcoin's month files, from which a training can start", now=True)
    part = data / "klines.part"
    if download_binance.main(["--symbols", "BTCUSDT", "--interval", "1m,4h,1d", "--candles-out", str(part), "--workers", "3",
                              "--metrics", "--metrics-out", str(data / "metrics"), "--funding", "--funding-out", str(data / "fundingRate")]):
        raise OSError("Bitcoin's month files are not whole yet. Press the button again, it goes on where it was")
    for file in sorted((part / "BTCUSDT").rglob("*.*"), key=lambda f: f.parent.name == "1m"):   # 1m last: a training can start from those
        to = data / "klines" / file.relative_to(part)
        to.parent.mkdir(parents=True, exist_ok=True)
        file.replace(to)
    shutil.rmtree(part, ignore_errors=True)


def fetch(job: Job, store: Any, what: str, source: str) -> str:
    from engine.market import market_coins as coins

    write = store.write
    before = {r["path"]: r["rows"] for r in _rows(store, source)}
    steps = (("coins", "gone_exchanges"),) if source.endswith("-cdd") else FIRST_STEPS if source == FIRST else UPDATE[source]
    ours = not coins.WORK.parent.exists()
    coins.WORK.mkdir(parents=True, exist_ok=True)
    note = coins.trouble
    coins.late, coins.trouble = job.stop, lambda who, why: (note(who, why), job.wrong(f"{who}: {why}"))
    store.pa.set_cpu_count(2)
    store.write = keeper(write, job.stop, store)
    try:
        for n, (where, name) in enumerate(steps, 1):
            head = f"Step {n} of {len(steps)}"
            job.tell(f"{head}: {name.replace('_', ' ')}", now=True)
            if where != "coins":
                try:
                    _wide(job, head, where, name)
                except TimeoutError as error:
                    if source != FIRST:
                        raise
                    job.wrong(str(error))   # one slow free source never holds up the rest of a first download
            elif name == "binance":   # Update: the coins that are here. Download: every coin and year in the archive
                _binance(job, coins, "binance-um" if source == FIRST else source, None if what == "download" else {p.split("/")[-2].partition("_")[2] for p in before})
            else:
                getattr(coins, name)()
        if job.stop():
            raise Stopped
        if source == FIRST:
            _candles(job)
    finally:   # what did come in is whole, so the list is made again in any case
        store.write = write
        job.tell("Making the list of all files again", now=True)
        for owner in sorted({"a" if where == "coins" else "b" for where, _ in steps}):
            store.catalogue(owner, store.ROOT)
        if ours:
            shutil.rmtree(coins.WORK.parent, ignore_errors=True)
    after = {r["path"]: r["rows"] for r in _rows(store, source)}
    grew = {p: n - before.get(p, 0) for p, n in after.items() if n != before.get(p)}
    return f"{sum(grew.values()):,} new rows in {len(grew):,} files" + (f"; {job.bad:,} parts went wrong" if job.bad else "")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="One job on the old data: verify, update or download one source.")
    ap.add_argument("what", choices=("verify", "update", "download"))
    ap.add_argument("source")
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    from engine.core import runlock
    from engine.market import market_store as store

    lock = runlock.acquire(a.root / "state" / "data_job.lock", attempts=5)   # the page looks at it for a moment only
    if lock is None:
        print("another job runs", flush=True)
        return 1
    try:
        job = Job(a.root, a.what, a.source)
        job.tell(now=True)
        try:
            said, state = verify(job, store, a.source) if a.what == "verify" else fetch(job, store, a.what, a.source), "done"
            if a.source == FIRST:
                job.book["first"] = {"ended_s": time.time(), "wrong": job.bad}   # kept by every later job
        except Stopped:
            said, state = "Stopped: a training round opened. What came in before that is whole and is kept.", "stopped"
        except Exception as error:  # noqa: BLE001  said on the panel
            said, state = f"Stopped: {type(error).__name__}: {str(error)[:200]}", "failed"
        job.tell(said, now=True, state=state, ended_s=time.time())
        print(said, flush=True)
        return int(state != "done")
    finally:
        runlock.release(lock)


if __name__ == "__main__":
    sys.exit(main())
