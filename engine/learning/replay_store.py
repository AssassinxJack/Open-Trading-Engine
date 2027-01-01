"""The replay keeps its trades per coin, per strategy and per month (a unit), each under a key of everything that
can change them; the next replay reuses every unit whose key is the same and replays the affected periods.

A unit's key (unit_key) holds:
  - the code that makes the trades (TRADE_CODE: the strategies, the exits and risk.py's stops (milk_stop), the replay,
    the cost model's candle numbers, the candle reader), auto_train.fingerprint-style;
  - the settings the replay uses (analyst and risk, as tools/train_entry_model.settings gives them), the exit rule, the
    fixed costs and the flat funding, the strategy, and whether Numba's pre-filter ran;
  - where the coin's period of the replay starts (its year of candles, tools/train_entry_model.year_spans: the EMA and
    trend lines run from there), the period's input cutoff, and the unit's span;
  - every 1m candle file from the period warm-up through its exit tail and every 4h and 1d file up to then
    (name, size, time and SHA-256 of archive bytes);
  - the coin's funding and open-interest rows, including the lookback and publication lag;
  - B155: when Binance listed and delisted the coin (binance_candles.window: no candle outside it is read).
The inputs (tools/rule_test.joined) and the simulated costs (fill_sim.costs_of) are not in a unit: they are joined in
their own step, so a new data day or a newer calibration needs no replay.
A unit is written whole or not at all (as .new, then renamed); one under an older key of the same month is deleted then.
The local replay can reuse an atomic Parquet copy of each unit. Its metadata pins the gzip bytes used by workers.
Read-only on the candles: no key, no orders, no internet.
"""
from __future__ import annotations

import bisect
import calendar
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import time
import zlib
from array import array
from contextlib import contextmanager
from functools import cache, lru_cache
from itertools import batched
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from state import atomic_output, read_json_object  # noqa: E402
import backtest as bt  # noqa: E402
from tools.paths import PROVEN_EQUAL, TRADE_CODE, code_bytes  # noqa: E402  B351: owned there; never hash a move shim
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import fill_sim as fs  # noqa: E402
import holdout  # noqa: E402
import train_entry_model as tm  # noqa: E402

M1, DAY, NAN = 60_000, 86_400_000, float("nan")
PAD = 2 * DAY   # past the 14 days a trade may run (bt.HORIZONS) and the day of fwd_1d_bps
FORWARD = {"fwd_5m_bps": 5, "fwd_1h_bps": 60, "fwd_1d_bps": 1440}   # the coin's moves after the decision
STOPS = ("stop", "stop_gap", "trailing_stop")   # exits that pay Live's real stop slip
HOME = "replay_store"          # in --out-dir: <coin>/<strategy>/<YYYY-MM>_<from ms>_<key>.csv.gz
STATUS = "replay_store.json"   # in --out-dir, beside the tables: what the last replay reused and replayed
WEEK_S = 7 * 86_400            # rotate the second parity sample every week


def full_due(status, now: float, code: str) -> bool:
    """The first full replay in a local calendar month, or the first under changed replay code."""
    last = status.get("full_s")
    return (not last or status.get("full_code") != code
            or time.localtime(last)[:2] != time.localtime(now)[:2])


def replay_code(root: Path = ROOT) -> str:
    return fingerprint(root, (*TRADE_CODE, "tools/rule_test.py"))


def ahead(c1, i: int, minutes: int) -> float:
    """The coin's move in bps from the decision candle's close to the close `minutes` later: a result, for the
    situation map only; NaN past the candles or over a gap in them."""
    j = i + minutes
    ok = j < len(c1) and c1[j]["ts"] == c1[i]["ts"] + minutes * M1 and c1[i]["c"] > 0
    return (c1[j]["c"] / c1[i]["c"] - 1) * 1e4 if ok else NAN


def chunk_trades(sym: str, c1, far, src, span, s, strategies, cost: float, funding: float, cal,
                 only: Optional[Dict[str, list]] = None) -> Iterator[tuple]:
    """Per strategy (name, its trades) of one coin's chunk of candles, without the inputs: what only the candles,
    the code, the settings and the coin's funding decide. Each trade keeps assist.features' candle part, its result,
    its moves ahead and the candle numbers of its costs (fill_sim.Costs.at); rule_test.joined adds the rest.
    only: per strategy the spans [from, to) of decision times to replay; without it the whole chunk."""
    lean = len(tm.assist.FEATURES) - len(tm.assist.EXTRA)
    c1 = bt.Tape(c1)
    costs = fs.Costs(cal, sym, c1)
    an = tm.AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in tm.AnalystConfig.__dataclass_fields__})
    c5 = bt.to_5m(c1)   # one pass over the candles for every strategy
    sigs = bt.signals_each(c1, c5, an, tm.AccelConfig(), an.min_score, cost, sym, list(strategies), only, src, far)
    for name in strategies:
        t = time.time()
        one = {**s, "analyst": {**s["analyst"], "strategies": [name]}}
        known = (lambda ms, src=src: bt.b275_strategies._known(src, ms)) if name in bt.b275_strategies.NAMES else None
        rows = tm.build_dataset({sym: c1}, one, cost, funding, far={sym: far}, span=span,
                                funding_rows=(src or {}).get("funding"),   # its own hours' funding
                                sigs=sigs[name], c5=c5, known=known)
        print(f"  {sym} from {time.strftime('%Y-%m', time.gmtime(span[0] / 1000))}: {name} {len(rows)} trades "
              f"in {time.time() - t:.0f}s ({tm.funding_said(rows)})", flush=True)
        yield name, [{"decision_ms": r["decision_ms"], "label_end_ms": r["label_end_ms"],
                      "net_bps": r["net_bps"], "reason": str(r.get("reason") or ""),
                      "x": r["x"][:lean], "ahead": [ahead(c1, r["i"], m) for m in FORWARD.values()],
                      "outcome": [r.get(k, NAN) for k in bt.OUTCOME], "at": costs.at(r["i"])} for r in rows]


# ---------- the units and their keys ----------
def units(lo: int, hi: int) -> List[Tuple[str, int, int]]:
    """The calendar months of decision times in [lo, hi): (YYYY-MM, from, to), each cut to the period."""
    out, a = [], lo
    while a < hi:
        y, m = time.gmtime(a / 1000)[:2]
        end = calendar.timegm((y + m // 12, m % 12 + 1, 1, 0, 0, 0)) * 1000
        out.append((f"{y}-{m:02d}", a, min(end, hi)))
        a = min(end, hi)
    return out


def fingerprint(root: Path = ROOT, names: Optional[tuple] = None) -> str:
    from tools.frozen_round import code_root   # a frozen job hashes the code it runs

    h, root = hashlib.sha256(), code_root(root)
    for name in names or TRADE_CODE:
        try:
            data = code_bytes(root, name).replace(b"\r\n", b"\n")
        except OSError:
            data = b"missing"
        h.update(name.encode() + b"\0" + data + b"\0")
    return PROVEN_EQUAL.get(h.hexdigest(), h.hexdigest())


def base_key(s: Dict[str, Any], rule: str, cost: float, funding: float, engine: str = "", *, trade_code=None) -> str:
    """What every unit of this replay shares: the code, the settings that make trades (never the keys: only analyst and
    risk), the exit rule, the fixed costs and the flat funding."""
    made = {"analyst": s.get("analyst"), "risk": s.get("risk")}
    what = [trade_code or fingerprint(), json.dumps(made, sort_keys=True, default=str), rule, repr(float(cost)), repr(float(funding)),
            engine]
    return hashlib.sha256(json.dumps(what).encode("utf-8")).hexdigest()


def input_stamp(path: Path, *, content=False) -> list:
    """Hash the actual ZIP bytes, including payload damage invisible in the central directory."""
    st = path.stat()
    stamp = [st.st_size, st.st_mtime_ns]
    if content or path.suffix == ".zip":
        def identity(stat):
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
            after = path.stat()
            if identity(os.fstat(fh.fileno())) != identity(st) or identity(after) != identity(st) or after.st_ctime_ns != st.st_ctime_ns:
                raise OSError(f"Replay archive changed during hashing: {path.name}")
        stamp.append(digest)
    return stamp


def _sig(files, lo: int, hi: int, stamps=None) -> list:
    stamps = {} if stamps is None else stamps
    out = []
    for start, f in files:
        if lo <= start <= hi:
            if f not in stamps:
                stamps[f] = input_stamp(f)
            out.append([f.name, *stamps[f]])
    return out


def funding_sig(rows, lo: int, hi: int, *, first_decision: Optional[int] = None) -> list:
    """What tm.paid_funding reads of the funding file for trades decided and closed in [lo, hi]: its first row, how far
    it covers (capped at hi), and the rows in between with their stated interval hours (which find a missing one)."""
    times, rates, *hours = rows or ((), ())
    if not times or times[0] > hi:
        return [None, None, [], []]
    cover = times[-1] + (times[-1] - times[-2]) if len(times) >= 2 else None
    i, j = bisect.bisect_left(times, lo - xi.FRESH["funding"]), bisect.bisect_right(times, hi)
    first = times[0] if first_decision is None else max(first_decision, times[0])
    return [first, min(cover, hi) if cover is not None else None,
            list(times[i:j]), list(rates[i:j]), *(list(h[i:j]) for h in hours)]


def market_files(folder: Path, sym: str) -> dict:
    btc = [] if sym == "BTCUSDT" else bc.files(folder, "BTCUSDT", "4h")   # tm.far_levels reads BTC's 4H too
    btc += [(start, f.parent.parent / bar / f.name.replace("-4h-", f"-{bar}-")) for start, f in btc
            if re.search(r"-\d{4}-\d{2}-\d{2}\.zip$", f.name) for bar in ("1m", "1d")]   # a day file counts only with these
    return {"1m": bc.files(folder, sym, "1m"), "far": bc.files(folder, sym, "4h") + bc.files(folder, sym, "1d") + btc,
            "listed": bc.window(folder, sym)}


def market_paths(folder, data, sym, files, lo=0, hi=float("inf"), *, funding_through=0):
    """Source files for the unit inputs. lo and hi include the caller's candle warm-up and tail."""
    paths = [p for start, p in files["1m"] if lo <= start <= hi]
    paths += [p for start, p in files["far"] if start <= hi]
    listing = folder / bc.LISTINGS
    if listing.is_file():
        paths.append(listing)
    if data is not None:
        for dataset in ("fundingRate", "metrics"):
            for path in sorted((xi._folder(data, dataset) / sym).glob(f"{sym}-{dataset}-*.zip")):
                month = re.match(r"\d{4}-\d{2}", path.name.removeprefix(f"{sym}-{dataset}-"))
                start = bc.month_ms(month[0]) if month else None
                if start is None or start <= hi + (2 * DAY if dataset == "fundingRate" else 0):
                    paths.append(path)
                elif dataset == "fundingRate" and start <= funding_through:
                    paths.append(path)
    return paths


def signal_sources(data, sym, span=None):
    return {"funding": xi.funding(data, sym), "metrics": metrics(data, sym, span)} if data is not None else {}


def metrics(data, sym, span=None, *, expected_window=None):
    """extra_inputs.metrics, kept for the next month of the same coin while no file changed. Read only. span (from, to):
    enough for decisions in it, with the day and the publication lag they look back."""
    span = span and (span[0] - 3 * DAY, span[1])
    window = xi.metric_window(data, sym)
    if window == (0, 0) or (expected_window is not None and window != tuple(expected_window)):
        return [], [], []
    try:
        return _metrics(data, sym, span, window, _metric_stamps(data, sym, span))
    except OSError:
        # A concurrent removal or unavailable change stamp disables caching for this read.
        return xi.metrics(data, sym, span, expected_window=window)


def _metric_stamps(data, sym, span):
    return tuple((path, xi.metric_file_stamp(path)) for path in xi.metric_files(data, sym, span))


@lru_cache(maxsize=1)
def _metrics(data, sym, span, window, stamps):
    series = xi.metrics(data, sym, span, expected_window=window)
    if xi.metric_window(data, sym) != window or _metric_stamps(data, sym, span) != stamps:
        raise OSError("Binance metrics changed during the read")
    return series


def candle_window(period):
    return period[0] - tm.WARM, period[1] + tm.TAIL


def period_trade_units(folder, sym, period, src, recipe, strategies, cost, funding, cal, todo, *, far_levels=None):
    """Keep the original period context while collecting only one strategy's monthly rows at a time."""
    wanted = {name: {unit for strategy, unit in todo if strategy == name} for name in strategies}
    names = [name for name in strategies if wanted[name]]
    us = units(*period)
    only = None if len(todo) == len(strategies) * len(us) else {
        name: [(u[1], u[2]) for u in us if u in wanted[name]] for name in names}
    c1 = bc.load(folder, sym, "1m", *candle_window(period))
    if len(c1) > bt.WINDOW + 2:
        far = far_levels() if far_levels is not None else tm.far_levels(folder, sym)
        runs = chunk_trades(sym, c1, far, src, period, recipe, names, cost, funding, cal, only)
    else:
        runs = ((name, []) for name in names)
    starts = [u[1] for u in us]
    for name, trades in runs:
        by_unit = {u: [] for u in us if u in wanted[name]}
        for trade in trades:
            i = bisect.bisect_right(starts, trade["decision_ms"]) - 1
            if i < 0 or trade["decision_ms"] >= us[i][2]:
                raise ValueError(f"{sym} {name}: decision outside the replay period")
            if us[i] in by_unit:
                by_unit[us[i]].append(trade)
        yield name, by_unit


def funding_successor(rows, end):
    times = (rows or ((),))[0]
    index = bisect.bisect_right(times, end)
    return times[index] if 0 < index < len(times) else 0


def period_paths(folder, data, sym, files, periods, src):
    windows = [candle_window(period) for period in periods]
    lo = min(start for start, _ in windows) - bc.MONTH_MS
    hi = max(end for _, end in windows) + PAD
    successor = max(funding_successor(src.get("funding"), end) for _, end in windows)
    return market_paths(folder, data, sym, files, lo, hi, funding_through=successor)


def unit_inputs(period, units, files, src, *, stamps=None):
    """A bar-count exit can reach anywhere in the loaded period when candles are sparse."""
    lo, _ = period
    start, end = candle_window(period)
    stamps = {} if stamps is None else stamps
    times, oi, ratio = src.get("metrics") or ((), (), ())
    i = bisect.bisect_left(times, start - DAY - xi.PUBLISHED_AFTER - 2 * xi.FRESH["metrics"])
    j = bisect.bisect_right(times, end - xi.PUBLISHED_AFTER, lo=i)
    metrics = [hashlib.sha256(array(kind, col[i:j])).hexdigest() for kind, col in (("q", times), ("d", oi), ("d", ratio))]
    funding = src.get("funding")
    ft, _, *hours = funding or ((), ())
    prev, after = bisect.bisect_left(ft, start - xi.FRESH["funding"]) - 1, bisect.bisect_right(ft, end)
    # The funding gap check reads both neighbors to infer cadence, even if a settlement is outside the trade.
    boundary = [(ft[k], hours[0][k] if hours else None) for k in (prev, after) if after and 0 <= k < len(ft)]
    shared = [end, _sig(files["1m"], start - bc.MONTH_MS, end, stamps), _sig(files["far"], 0, end, stamps),
              # funding_extreme looks 90 settlements back
              funding_sig(funding, start - 90 * DAY, end, first_decision=lo), min(2, len(ft)) if after else 0,
              boundary, files.get("listed"), metrics]
    return dict.fromkeys(units, [hashlib.sha256(json.dumps(shared).encode("utf-8")).hexdigest()])


def unit_key(base: str, name: str, period: Tuple[int, int], unit: Tuple[str, int, int], files: Dict[str, list],
             funding_rows, metrics=None, inputs=None, *, cmom_rows=()) -> str:
    if inputs is None:
        inputs = unit_inputs(period, (unit,), files, {"funding": funding_rows, "metrics": metrics})[unit]
    what = [base, name, period[0], list(unit), *inputs]
    if name in ("cmom", "outcomes"):
        rows = [row for row in cmom_rows if unit[1] <= row[0] < unit[2]]
        if rows:
            what.append(rows)
    return hashlib.sha256(json.dumps(what).encode("utf-8")).hexdigest()[:20]


# ---------- a unit on disk ----------
def unit_path(home: Path, sym: str, name: str, unit: Tuple[str, int, int], key: str) -> Path:
    return Path(home) / sym / name / f"{unit[0]}_{unit[1]}_{key}.csv.gz"


def write_unit(path: Path, trades: List[Dict[str, Any]], *, span=None) -> None:
    """Every number as repr, so it reads back as exactly the same float."""
    with atomic_output(path) as tmp:
        with tmp.open("wb") as raw, gzip.GzipFile(filename=path.name + ".new", fileobj=raw, mode="wb", mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as fh:
            for t in trades:
                if "," in t["reason"]:
                    raise ValueError(f"an exit reason with a comma cannot be kept: {t['reason']!r}")
                fh.write(",".join([str(int(t["decision_ms"])), repr(float(t["net_bps"])), t["reason"],
                                   *(repr(float(v)) for v in (*t["x"], *t["ahead"], *t["outcome"])),
                                   *(repr(float(t["at"][k])) for k in fs.AT), str(t["label_end_ms"])]) + "\n")
        if span is not None:
            validate_unit(tmp, span)
    for old in path.parent.glob(f"{unit_name(path)}_*.csv.gz"):   # the same month under an older key
        if old.name != path.name:
            _remove_unit(old)


def _remove_unit(path: Path) -> None:
    from train_all_strategies import parquet_of

    path.unlink(missing_ok=True)
    try:
        parquet_of(path).unlink(missing_ok=True)
    except OSError as error:
        logging.getLogger(__name__).warning("Could not prune replay partition %s (%s)", path, type(error).__name__)


def unit_name(path: Path) -> str:
    return "_".join(path.name.split("_")[:2])   # YYYY-MM_<from ms>


@contextmanager
def gzip_text(path: Path):
    with path.open("rb") as raw:
        if raw.read(2) != b"\x1f\x8b":   # gzip accepts a zero-length stream as EOF
            raise gzip.BadGzipFile("missing gzip header")
        raw.seek(0)
        with gzip.open(raw, "rt", encoding="utf-8", newline="\n") as fh:
            yield fh


def gzip_ready(path: Path) -> bool:
    try:
        with gzip_text(path) as fh:
            for _ in fh:
                pass
        return True
    except FileNotFoundError:
        return False
    except (OSError, EOFError, ValueError, zlib.error) as error:
        logging.getLogger(__name__).warning("Rebuilding damaged gzip part %s (%s)", path, type(error).__name__)
        return False


def _unit_rows(path: Path) -> Iterator[Dict[str, Any]]:
    lean = len(tm.assist.FEATURES) - len(tm.assist.EXTRA)
    k1 = lean + len(FORWARD)
    k2 = k1 + len(bt.OUTCOME)
    with gzip_text(path) as fh:
        for line in fh:
            p = line.rstrip("\n").split(",")
            if not line.endswith("\n") or len(p) != 4 + k2 + len(fs.AT):
                raise ValueError("incomplete replay row")
            decision, end = int(p[0]), int(p[-1])
            if not holdout.label_allowed(decision, end):
                raise ValueError("replay label ends before its decision")
            num = [float(v) for v in p[3:-1]]   # in write_unit's order: x, ahead, outcome, at
            yield {"decision_ms": decision, "label_end_ms": end, "net_bps": float(p[1]), "reason": p[2], "x": num[:lean],
                   "ahead": num[lean:k1], "outcome": num[k1:k2], "at": dict(zip(fs.AT, num[k2:]))}


def validate_unit(path: Path, span=None) -> None:
    """Verify all rows and the gzip checksum without retaining them."""
    for row in _unit_rows(path):
        if span is not None and not span[0] <= row["decision_ms"] < span[1]:
            raise ValueError(f"{path.name}: decision outside its replay partition")


def _partition_schema(pa, path: Path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    f64 = pa.float64()
    element = pa.field("element", f64)
    lean = len(tm.assist.FEATURES) - len(tm.assist.EXTRA)
    return pa.schema([
        ("decision_ms", pa.int64()), ("label_end_ms", pa.int64()), ("net_bps", f64), ("reason", pa.string()),
        ("x", pa.list_(element, lean)), ("ahead", pa.list_(element, len(FORWARD))),
        ("outcome", pa.list_(element, len(bt.OUTCOME))), ("at", pa.struct([(k, f64) for k in fs.AT])),
    ], metadata={b"replay_unit": path.name.encode(), b"gzip_sha256": digest.encode()})


PARQUET_BATCH = 4096
PARQUET_MIN_GZIP_BYTES = 64 * 1024


def _partition_batches(pq, path: Path, schema):
    with pq.ParquetFile(path, page_checksum_verification=True) as part:
        if not part.schema_arrow.equals(schema, check_metadata=True):
            raise ValueError("stale or incompatible replay partition")
        for batch in part.iter_batches(batch_size=PARQUET_BATCH, use_threads=False):
            batch.validate(full=True)
            if not holdout.label_allowed(batch["decision_ms"].to_numpy(), batch["label_end_ms"].to_numpy()).all():
                raise ValueError("replay partition label ends before its decision")
            yield batch


def _parquet_unit(path: Path, *, repair=False, load=False):
    from train_all_strategies import _pyarrow, parquet_of

    out = parquet_of(path)
    if not out.is_file():
        try:
            # Small gzip units are cheaper to parse than to promote to Parquet.
            if not repair or path.stat().st_size < PARQUET_MIN_GZIP_BYTES:
                return None
        except OSError:
            return None
    pa = _pyarrow()
    if pa is None:
        return None
    import pyarrow.parquet as pq

    try:
        schema = _partition_schema(pa, path)
    except OSError:
        return None
    try:
        batches = _partition_batches(pq, out, schema)
        if load:
            rows = [row for batch in batches for row in batch.to_pylist()]
            bt.record_replay_backend("parquet_hits")
            return rows
        for _ in batches:
            pass
        return True
    except FileNotFoundError:
        pass
    except (OSError, TypeError, ValueError, pa.ArrowException) as error:
        logging.getLogger(__name__).warning("Ignoring replay partition %s (%s)", out, type(error).__name__)
    if not repair:
        return None
    # ponytail: keep gzip as the worker interchange and recovery source. The local cache adds disk usage.
    try:
        with atomic_output(out) as tmp:
            with pq.ParquetWriter(tmp, schema, write_page_checksum=True) as writer:
                for rows in batched(_unit_rows(path), PARQUET_BATCH):
                    writer.write_batch(pa.RecordBatch.from_pylist(list(rows), schema=schema))
            batches = _partition_batches(pq, tmp, schema)
            rows = []
            for batch in batches:
                if load:
                    rows.extend(batch.to_pylist())
            if not _partition_schema(pa, path).equals(schema, check_metadata=True):
                raise ValueError("replay unit changed during Parquet write")
        bt.record_replay_backend("parquet_builds")
        return rows if load else True
    except (OSError, EOFError, TypeError, ValueError, zlib.error, pa.ArrowException) as error:
        logging.getLogger(__name__).warning("Could not save replay partition %s (%s)", out, type(error).__name__)
        return None


def read_unit(path: Path, *, cache=False) -> List[Dict[str, Any]]:
    part = _parquet_unit(path, repair=True, load=True) if cache else None
    if part is None:
        rows = list(_unit_rows(path))
        bt.record_replay_backend("gzip_reads")
        return rows
    bt.record_replay_backend("parquet_reads")
    return part


def unit_ready(path: Path, *, cache=False) -> bool:
    try:
        if cache and _parquet_unit(path) is not None:
            return True
        # Validate gzip CRC and every row without keeping a year's units in memory.
        validate_unit(path)
        return True
    except FileNotFoundError:
        return False
    except (OSError, EOFError, ValueError, zlib.error) as error:
        logging.getLogger(__name__).warning("Rebuilding damaged replay unit %s (%s)", path, type(error).__name__)
        return False


# ---------- one coin ----------
def coin_trades(folder: Path, sym: str, start_ms: int, s, rule: str, strategies, cost: float, funding: float, src, cal,
                home: Optional[Path] = None, full: bool = False, engine: str = "", period: Optional[int] = None,
                tally: Optional[Dict[str, int]] = None, fresh_since: Optional[float] = None) -> Iterator[tuple]:
    """(name, trades) per period and strategy, in the order the replay always wrote them. home: the store; without it
    every unit is replayed and nothing is kept. full: reuse nothing (the weekly safety net); the coin's old units go.
    period: only the period that starts there (the parity sample). tally: counts reused and replayed units."""
    folder = Path(folder)
    tally = tally if tally is not None else {}
    files = market_files(folder, sym)
    base, src = base_key(s, rule, cost, funding, engine), src or {}
    far_levels = cache(lambda: tm.far_levels(folder, sym))
    if home is not None and full and fresh_since is None:
        shutil.rmtree(Path(home) / sym, ignore_errors=True)
    elif home is not None and full:   # this round's own full-replay units (a desktop's or ours) stay; older ones go
        for old in (Path(home) / sym).rglob("*.csv.gz") if (Path(home) / sym).is_dir() else ():
            if old.stat().st_mtime < fresh_since:
                _remove_unit(old)
    stamps = {}
    for lo, hi in tm.year_spans(folder, sym, start_ms):
        if period is not None and lo != period:
            continue
        us = units(lo, hi)
        signatures = unit_inputs((lo, hi), us, files, src, stamps=stamps)
        keys = {(n, u): unit_key(base, n, (lo, hi), u, files, None, None, signatures[u],
                                cmom_rows=src.get("cmom_rows", ()))
                for u in us for n in strategies}
        todo = [k for k, key in keys.items() if home is None or not unit_path(home, sym, *k, key).is_file()]
        if todo:
            for name, by_unit in period_trade_units(folder, sym, (lo, hi), src, s, strategies, cost, funding, cal,
                                                    todo, far_levels=far_levels):
                if home is None:
                    yield name, [t for u in us for t in by_unit[u]]
                    continue
                for u, trades in by_unit.items():
                    path = unit_path(home, sym, name, u, keys[name, u])
                    write_unit(path, trades, span=u[1:])
                del by_unit, trades
        tally["replayed"] = tally.get("replayed", 0) + len(todo)
        tally["reused"] = tally.get("reused", 0) + len(keys) - len(todo)
        if home is not None:
            for name in strategies:
                rows = {}
                damaged = []
                for u in us:
                    path = unit_path(home, sym, name, u, keys[name, u])
                    try:
                        rows[u] = read_unit(path, cache=True)
                    except (OSError, EOFError, ValueError, zlib.error) as error:
                        logging.getLogger(__name__).warning("Rebuilding damaged replay unit %s (%s)", path, type(error).__name__)
                        damaged.append((name, u))
                if damaged:
                    for _, by_unit in period_trade_units(folder, sym, (lo, hi), src, s, strategies, cost, funding,
                                                          cal, damaged, far_levels=far_levels):
                        for u, trades in by_unit.items():
                            path = unit_path(home, sym, name, u, keys[name, u])
                            write_unit(path, trades, span=u[1:])
                            rows[u] = read_unit(path, cache=True)
                    tally["replayed"] += len(damaged)
                    tally["reused"] -= len(damaged)
                yield name, [trade for u in us for trade in rows[u]]


def said(st: Dict[str, Any]) -> str:
    """One plain line about the last replay, for the round's report and the Training page."""
    if not st:
        return ""
    n = int(st.get("reused") or 0) + int(st.get("replayed") or 0)
    checks = ", ".join(f"{p.get('coin')} from {p.get('from')}" for p in st.get("parity") or [])
    if st.get("fallback"):
        bad = ", ".join(f"{p.get('coin')} from {p.get('from')}" for p in st.get("parity") or [] if not p.get("same"))
        return (f"Replay: the parity check found a difference ({bad or 'a sample did not run'}): every coin was replayed "
                "the old way and the store was cleared.")
    return (f"Replay: {st.get('reused') or 0} of {n} coin-months reused, {st.get('replayed') or 0} replayed"
            + (" (full replay for the month or changed code: nothing reused)" if st.get("full") else "")
            + (f"; parity with the old replay: the same on {checks}" if checks else "") + ".")


def read_status(out: Path) -> Dict[str, Any]:
    return read_json_object(Path(out) / STATUS, default={})
