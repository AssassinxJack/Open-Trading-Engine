"""One LightGBM over the trades of every strategy: what does a trade like this earn after costs?

    .venv\\Scripts\\python.exe tools\\train_all_strategies.py                  the newest logs\\training\\trades_*.csv.gz
    .venv\\Scripts\\python.exe tools\\train_all_strategies.py --table <file>
    .venv\\Scripts\\python.exe tools\\train_all_strategies.py --wild          a try with how wild BTC is

--wild, off by default, adds the table's btc_wild as one more input and writes models/lightgbm_wild_<rule>.txt.
The bot does not know it as a model input and never loads that file. BTC's move over 30 days (btc_30d_pct, B25) is
one of the inputs. If an older table lacks the column, the model sees "unknown".

Reads the table the rule test keeps (tools/rule_test.py: every strategy's replayed trades, each with what was known
at the decision). Inputs: what the bot also has live at a decision (assist.FEATURES without assist.NOT_LIVE, because
a model must not lean on what Live cannot give it), BTC's move over 4 and 24 hours, which strategy gave the signal,
and TimesFM's forecast when the table has it (tools/add_timesfm.py). Target: the trade's net result in bps after
costs and funding, so the model answers "expected result", not "chance of profit".
Time split as the entry trainer: the first 60% of the period learns (its last fifth stops the boosting), the last
40% is held out. The table's exit times are not used, so the GAP before each border is left out of the learning.
Writes models/lightgbm_all_<rule>.txt and .json, and a plain-language report in logs/training. The bot only lets
this model watch (assist.py logs what it expects); it never decides. Read-only: no key, no orders, no internet.
tools/train_nn.py trains a small neural network on the same inputs and split, and tools/champion_test.py holds a
new model against the current one.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT, SHORT_TABLE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_output, atomic_write  # noqa: E402
import holdout  # noqa: E402
import rule_test as rt  # noqa: E402
import train_entry_model as tm  # noqa: E402
import train_report  # noqa: E402
from train_entry_model import assist  # noqa: E402

NAN = float("nan")
# Codes 0-5 stay frozen. Every name in rule_test.STRATEGIES is included after them, and a new name there joins
# the champion without another edit here. ema stays code 5.
FROZEN_STRATEGIES = ("breakout", "accel", "trend_long", "trend_short", "ema5", "ema")


def strategy_names() -> Tuple[str, ...]:
    names = list(FROZEN_STRATEGIES)
    for name in rt.STRATEGIES:
        if name not in names:
            names.append(name)
    return tuple(names)


STRATEGIES = strategy_names()
# The model's inputs in order, the same list the bot builds at a live decision (assist.ONE_MODEL_INPUTS; a test holds
# the two equal). New inputs go at the END: a model trained before they existed knows the first ones.
INPUTS = assist.ONE_MODEL_INPUTS
OPTIONS = {"wild": "btc_wild"}   # --wild: tried only when asked
OPTIONAL = tuple(OPTIONS.values())   # after INPUTS, in this order; champion_test knows them, the bot does not
HIDDEN = assist.NOT_LIVE   # in the table, but unknown to the bot at a live decision: the model never sees them
HALF_LIFE_DAYS = 180   # a learning trade this many days older than the newest one counts half
DAY_MS = 86_400_000
GAP = tm.TAIL              # a replayed trade runs 14 days at most (backtest.HORIZONS)
PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 2000,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 10.0,
          "seed": 7, "deterministic": True, "num_threads": 3, "verbose": -1}
STRICT = (0.5, 0.2, 0.05, 0.01)   # "the best half, fifth, ... according to the model"
NAMES = {**train_report.NAMES, "btc_4h_pct": "beweging van BTC over 4 uur, in de richting van de trade",
         "btc_24h_pct": "beweging van BTC over 24 uur, in de richting van de trade",
         "strategy": "welke strategie het signaal gaf",
         "tfm_15m_bps": "wat TimesFM verwacht van het volgende kwartier, in de richting van de trade",
         "tfm_15m_width_bps": "hoe onzeker TimesFM over dat kwartier is",
         "btc_30d_pct": "BTC's move over 30 days, in the trade's direction",
         "cb_premium_bps": "BTC's Coinbase premium (last whole hour), in the trade's direction",
         "book_imb_02": "the order book within 0.2% of the price, in the trade's direction",
         "stable_7d_pct": "stablecoin supply (USDT + USDC) over 7 days",
         "by_long": "share of Bybit's accounts long, minus 0.5",
         "us_2y": "US 2-year yield (%)", "us_10y": "US 10-year yield (%)", "fed_funds": "US Fed funds rate (%)",
         "us_10y_minus_2y": "US 10-year minus 2-year yield (below 0: inverted)",
         "btc_wild": "how wild BTC is against its own 30-day normal"}


PARQUET_ROWS = 200_000   # rows per part of the Parquet copy, so writing it never holds the whole table


def model_matrix(X, columns, features, rows=None):
    """Select a saved model's columns, filling retired slots with NaN."""
    import numpy as np

    indices = [None if name in assist.RETIRED_INPUTS else columns[name] for name in features]
    if None not in indices:
        return X[:, indices] if rows is None else X[np.ix_(rows, indices)]
    missing = np.full(len(X) if rows is None else len(rows), NAN, dtype=X.dtype)
    selected = slice(None) if rows is None else rows
    return np.column_stack([missing if i is None else X[selected, i] for i in indices])


def parquet_of(path: Path) -> Path:
    """The Parquet copy beside a trades_....csv.gz (the csv.gz stays, the copy is only faster to read)."""
    return Path(path).with_name(Path(path).name.removesuffix(".csv.gz") + ".parquet")


def _pyarrow():
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401
        return pyarrow
    except ImportError:   # not installed yet (B140c needs the owner's install): the csv.gz is read as before
        return None


def _arrow_parquet(path, tmp, schema):
    import pyarrow as pa
    import pyarrow.csv as arrow_csv
    import pyarrow.parquet as pq

    # Decision times historically go through int(float(cell)), including decimal/exponent input.
    types = dict(zip(schema.names, schema.types))
    types["decision_ms"] = pa.string()
    with gzip.open(path, "rb") as source, arrow_csv.open_csv(
        source,
        read_options=arrow_csv.ReadOptions(block_size=16 << 20),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True, ignore_empty_lines=False),
        convert_options=arrow_csv.ConvertOptions(column_types=types, null_values=[""]),
    ) as reader, pq.ParquetWriter(tmp, schema, write_page_checksum=True) as writer:
        if reader.schema.names != schema.names:
            raise ValueError("CSV header differs from the Parquet schema")
        batches, buffered = [], 0
        for batch in reader:
            times = pa.array([int(float(cell.as_py())) for cell in batch.column(2)], pa.int64())
            cols = [batch.column(0), batch.column(1), times]
            cols.extend(c.fill_null(NAN) if c.null_count else c for c in batch.columns[3:])
            batches.append(pa.RecordBatch.from_arrays(cols, schema=schema))
            buffered += batch.num_rows
            if buffered >= PARQUET_ROWS:
                table = pa.Table.from_batches(batches, schema=schema)
                complete = buffered - buffered % PARQUET_ROWS
                writer.write_table(table.slice(0, complete), row_group_size=PARQUET_ROWS)
                batches = table.slice(complete).to_batches()
                buffered -= complete
                del table
        if batches:
            writer.write_table(pa.Table.from_batches(batches, schema=schema))


def _legacy_parquet(rows, tmp, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with pq.ParquetWriter(tmp, schema, write_page_checksum=True) as writer:
        while batch := [r for _, r in zip(range(PARQUET_ROWS), rows)]:
            if any(len(row) != len(schema) for row in batch):
                raise ValueError("CSV row differs from the Parquet schema")
            cols = list(zip(*batch))
            writer.write_table(pa.table([
                pa.array(cols[0], pa.string()), pa.array(cols[1], pa.string()),
                pa.array([int(float(v)) for v in cols[2]], pa.int64()),
                *(pa.array([float(v) if v else NAN for v in c], pa.float64()) for c in cols[3:]),
            ], schema=schema))


def write_parquet(path: Path, *, destination: Path | None = None) -> Path | None:
    """Atomically publish a bounded-memory Parquet copy, or leave the CSV as the reader."""
    pa = _pyarrow()
    if pa is None:
        return None
    path = Path(path)
    out = parquet_of(path) if destination is None else destination
    try:
        before = path.stat()
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            rows = csv.reader(fh)
            head = next(rows, [])
            if head[:3] != ["strategy", "symbol", "decision_ms"]:
                return None
            schema = pa.schema([("strategy", pa.string()), ("symbol", pa.string()), ("decision_ms", pa.int64()),
                                *((n, pa.float64()) for n in head[3:])])
            with atomic_output(out) as tmp:
                try:
                    _arrow_parquet(path, tmp, schema)
                except (ValueError, pa.ArrowNotImplementedError):
                    # Legacy Python numeric spellings (e.g. underscores) and CSV dialect edge cases.
                    _legacy_parquet(rows, tmp, schema)
                after = path.stat()
                if (not os.path.samestat(before, after)
                        or (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size)):
                    raise OSError("CSV changed during Parquet conversion")
    except (OSError, EOFError, ValueError, OverflowError, csv.Error, zlib.error):
        return None
    return out


def _fresh_parquet(path: Path) -> Path | None:
    """Use an existing copy if its footer is readable and it is current."""
    pa = _pyarrow()
    if pa is None:
        return None
    import pyarrow.parquet as pq

    p = parquet_of(path)
    try:
        if p.stat().st_mtime_ns >= Path(path).stat().st_mtime_ns:
            pq.read_metadata(p)
            return p
    except (OSError, pa.ArrowInvalid):
        pass
    return None


READ_ROWS = 65_536   # rows per Parquet batch read; only one batch's columns are held beside the result


def _labels(col):
    """A text column as (its distinct values, each row's place in them), never one Python string per row. A
    missing cell is None, as to_pylist() gave it."""
    import pyarrow as pa
    col = col if pa.types.is_dictionary(col.type) else col.dictionary_encode()
    values, ix = col.dictionary.to_pylist(), col.indices
    if ix.null_count:
        ix = ix.fill_null(len(values))
        values.append(None)
    return values, ix.to_numpy(zero_copy_only=False)


def _apart_mask(ts, ends, span):
    """Rows left out of this read: no finished label, or outside span [start, end)."""
    import numpy as np
    ts = np.asarray(ts)
    unsafe = ~np.isfinite(ends) | ~holdout.label_allowed(ts, ends)
    if span is not None:
        start, end = span
        return unsafe | (ts < start) | ~holdout.label_before(ts, ends, end)
    return unsafe


def _left_out(t, end, span) -> bool:
    if not math.isfinite(end) or not holdout.label_allowed(t, end):
        return True
    if span is not None:
        start, stop = span
        return t < start or end >= stop
    return False


def _read_parquet(p: Path, inputs: Sequence[str], target: str | None, other: bool = False,
                  span=None) -> Dict[str, Any]:
    """read() from the Parquet copy: the same arrays, in the same order (a test holds the two equal).
    in batches of READ_ROWS: first the columns that choose the rows (time, result, strategy, coin), then each
    input column on its own, straight into the result's one matrix, sized once (no whole Arrow columns or table, no
    Python string per row, no copy of the matrix)."""
    import numpy as np
    import pyarrow.parquet as pq
    code = {s: k for k, s in enumerate(STRATEGIES)}
    out_strat, out_ts, out_end, out_net, out_coin = array("b"), array("q"), array("q"), array("f"), array("H")
    coin_code: Dict[str, int] = {}
    keeps, apart = [], 0
    put = lambda out, a: out.frombytes(memoryview(a).cast("B"))  # noqa: E731  no bytes copy of a
    with pq.ParquetFile(p, read_dictionary=["strategy", "symbol"], page_checksum_verification=True) as pf:
        names = set(pf.schema_arrow.names)
        if target is not None and target not in names:
            raise ValueError(f"this table has no {target} column: run the rule test again first")
        take = [n for n in inputs if n not in HIDDEN and n != "strategy" and n in names]
        for b in pf.iter_batches(READ_ROWS, columns=["strategy", "symbol", "decision_ms",
                                                     *(["label_end_ms"] if "label_end_ms" in names else []),
                                                     *([target] if target is not None else [])]):
            ts = b.column("decision_ms").to_numpy(zero_copy_only=False)
            ends = b.column("label_end_ms").to_numpy(zero_copy_only=False) if "label_end_ms" in names else np.full(len(ts), np.nan)
            result = b.column(target).to_numpy(zero_copy_only=False) if target is not None else np.full(len(ts), np.nan)
            keep = ~np.isnan(result) if target is not None else np.ones(len(ts), dtype=bool)
            apart_mask = _apart_mask(ts, ends, span)
            apart += int((keep & apart_mask).sum())
            keep &= ~apart_mask
            names_s, six = _labels(b.column("strategy"))
            if not other:   # B275 names are not agent inputs; a caller passes other=True to keep them
                keep &= np.array([s in code for s in names_s], dtype=bool)[six]
            keeps.append(keep)
            six = six[keep]
            put(out_strat, np.array([code.get(s, len(STRATEGIES)) for s in names_s], dtype=np.int8)[six])
            put(out_ts, ts[keep].astype(np.int64))
            put(out_end, ends[keep].astype(np.int64))
            put(out_net, result[keep].astype(np.float32))
            names_c, cix = _labels(b.column("symbol"))
            cix = cix[keep]
            seen, first = np.unique(cix, return_index=True)
            for k in seen[np.argsort(first)]:   # each coin's number in the order the kept rows first name it
                coin_code.setdefault(names_c[k], len(coin_code))
            put(out_coin, np.array([coin_code.get(c, 0) for c in names_c], dtype=np.uint16)[cix])
        n, width = len(out_ts), len(inputs)
        out_x = array("f", [NAN]) * (n * width)   # the one matrix, NaN (unknown) until a column is written
        x = np.frombuffer(out_x, dtype=np.float32).reshape(n, width)
        keep_all = np.concatenate(keeps) if keeps else np.zeros(0, dtype=bool)
        for name in dict.fromkeys(take) if n else ():   # one column at a time: its chunk and one batch beside x
            slots = [k for k, want in enumerate(inputs) if want == name]
            at = row = 0
            for b in pf.iter_batches(READ_ROWS, columns=[name]):
                keep = keep_all[row:row + len(b)]
                row, got = row + len(b), int(keep.sum())
                values = b.column(0).to_numpy(zero_copy_only=False)[keep].astype(np.float32)
                for k in slots:
                    x[at:at + got, k] = values
                at += got
        for k, name in enumerate(inputs):
            if name == "strategy":
                x[:, k] = np.frombuffer(out_strat, dtype=np.int8).astype(np.float32)
        del x   # the view holds out_x's buffer: out_x could not grow while it lives
    return {"strategy": out_strat, "ts": out_ts, "label_end_ms": out_end, "net": out_net, "x": out_x, "coins": sorted(set(coin_code)),
            "inputs": tuple(inputs), "kept_apart": apart, "coin": out_coin, "coin_names": list(coin_code)}


_PRIMARY_READS = ContextVar("primary_table_reads", default=None)


@contextmanager
def observe_primary_reads(table):
    """Observe only a primary fit or judge's reads of its requested table."""
    observed = []
    token = _PRIMARY_READS.set((Path(table), observed) if table is not None else None)
    try:
        yield observed
    finally:
        _PRIMARY_READS.reset(token)


def _observe_reader(path, parquet, observed, inputs, target, other, span=None):
    reader = parquet or Path(path)
    with reader.open("rb") as stream:
        def identity(st):
            return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

        before = os.fstat(stream.fileno())
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        if parquet is not None:
            data = _read_parquet(stream, inputs, target, other, span)
        else:
            with gzip.open(stream, "rt", encoding="utf-8", newline="") as fh:
                data = _read_csv(csv.reader(fh), inputs, target, other, span)
        after = os.fstat(stream.fileno())
        try:
            named = identity(reader.stat())
        except OSError:
            named = None
        if identity(before) == identity(after) == named and before.st_ctime_ns == after.st_ctime_ns:
            observed.append({"table": Path(path).name, "reader": reader.name,
                             "pin": {"size": before.st_size, "sha256": digest}})
        else:
            observed.append(None)
    return data


def read(path: Path, inputs: Sequence[str] = INPUTS, target: str | None = "net_bps",
         other: bool = False, span=None) -> Dict[str, Any]:
    """The table as flat arrays: per trade its strategy number, coin, decision time, net result and inputs.
    target: the net result column (net_sim_bps: under the simulated costs, B33), or None for features only.
    A strategy outside the frozen six (the four B275 names) is left out too, unless other=True.
    span: only decisions in [start, end) whose label ended before its end (the rolling exam, B412).
    "kept_apart" counts the trades left out: no finished label, or outside span.
    from the table's Parquet copy when there is a fresh one (write_parquet), else from the csv.gz as before."""
    p = _fresh_parquet(path)
    tracking = _PRIMARY_READS.get()
    if tracking is not None and Path(path) == tracking[0]:
        try:
            return _observe_reader(path, p, tracking[1], inputs, target, other, span)
        except DAMAGE:
            tracking[1].append(None)
            if p is not None:
                raise
            # Ordinary B310 salvage may still run, but earns no primary-reader proof.
    if p is not None:
        return _read_parquet(p, inputs, target, other, span)
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
            return _read_csv(csv.reader(fh), inputs, target, other, span)
    except DAMAGE as error:   # a damaged or half-written file: read again, its whole gzip members only
        print(f"B310: {Path(path).name} is damaged ({type(error).__name__}: {error}); read again without the damaged part",
              flush=True)
    skipped = {"members": 0, "good": 0, "lines": 0, "why": "none"}
    try:
        got = _read_csv(csv.reader(whole_members(path, skipped)), inputs, target, other, span)
    except gzip.BadGzipFile as error:   # the header member itself: the file is skipped, the round goes on
        skipped.update(members="all", why=str(error))
        got = _read_csv(iter([["strategy", "symbol", "decision_ms", *([] if target is None else [target])]]),
                        inputs, target, other, span)
    lost = ("every line (the file is skipped)" if skipped["members"] == "all" else
            f"about {round(skipped['lines'] * skipped['members'] / max(skipped['good'], 1)):,} lines")
    problem = (f"damaged table {Path(path).name}: {skipped['members']} gzip member(s) left out, {lost} lost; "
               f"{len(got['ts'])} trades read ({skipped['why']})")
    print(f"B310: {problem}", flush=True)
    note_damage(path, problem)
    return {**got, "damaged_members": skipped["members"], "problem": problem}


DAMAGE_FILE = "damaged_tables.json"


def note_damage(path: Path, problem: str) -> None:
    """The damage beside the table (logs/training/damaged_tables.json), keyed by file, size and time, so the
    round's report names it while that very file is the one in use; a rebuilt file is no longer named.
    shortcut: two processes noting at the same moment may lose one line; a lock if that is ever seen."""
    from state import atomic_output, atomic_write, durable_replace
    path = Path(path)
    book = path.parent / DAMAGE_FILE
    try:
        known = json.loads(book.read_text(encoding="utf-8")) if book.is_file() else {}
        st = path.stat()
        known[path.name] = {"size": st.st_size, "mtime": st.st_mtime, "problem": problem}
        atomic_write(book, json.dumps(known, indent=1, sort_keys=True))
    except (OSError, ValueError, TypeError) as error:
        print(f"B310: the damage note was not written ({type(error).__name__})", flush=True)


def damage_problems(folder: Path) -> List[str]:
    """The named problem lines of the damaged tables in this folder that are still the files on disk."""
    try:
        known = json.loads((Path(folder) / DAMAGE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for name, rec in sorted(known.items() if isinstance(known, dict) else ()):
        f = Path(folder) / name
        try:
            if f.is_file() and f.stat().st_size == rec["size"] and f.stat().st_mtime == rec["mtime"]:
                out.append(f"PROBLEM: {rec['problem']}")
        except (OSError, KeyError, TypeError):
            continue
    return out


DAMAGE = (gzip.BadGzipFile, EOFError, zlib.error)
MAGIC = b"\x1f\x8b\x08"


def whole_members(path: Path, skipped: Dict[str, Any], chunk: int = 1 << 24):
    """The text lines of every gzip member whose checksum holds, one member at a time (only one member is held in
    memory). A member that fails is left out whole (its rows are unknown) and counted in skipped; the reader goes on at
    the next member header. A damaged first member (it holds the header line) raises: nothing can be read."""
    first = True
    with open(path, "rb") as f:
        buf = f.read(chunk)
        while buf:
            d, parts = zlib.decompressobj(31), []
            try:
                while not d.eof:
                    if not buf:
                        buf = f.read(chunk)
                        if not buf:
                            raise EOFError("the last member ends early (half-written)")
                    parts.append(d.decompress(buf))
                    buf = d.unused_data if d.eof else b""
                text = b"".join(parts).decode("utf-8")
            except (zlib.error, EOFError, UnicodeDecodeError) as error:
                if first:
                    raise gzip.BadGzipFile(f"{Path(path).name}: its first gzip member is damaged ({error})") from error
                skipped["members"] += 1
                if skipped["why"] == "none":
                    skipped["why"] = f"{type(error).__name__}: {error}"
                while (i := buf.find(MAGIC, 1)) < 0:   # the next member header (a false match fails and is skipped too)
                    more = f.read(chunk)
                    if not more:
                        return
                    buf = buf[-2:] + more
                buf = buf[i:]
                continue
            first = False
            parts.clear()
            lines = text.splitlines(keepends=True)
            skipped["good"] = skipped.get("good", 0) + 1
            skipped["lines"] = skipped.get("lines", 0) + len(lines)
            yield from lines
            if not buf:
                buf = f.read(chunk)


def _read_csv(rd, inputs, target, other, span=None) -> Dict[str, Any]:
    code = {s: k for k, s in enumerate(STRATEGIES)}
    at = inputs.index("strategy")
    strat, ts, net, x, coins = array("b"), array("q"), array("f"), array("f"), set()
    ends = array("q")
    coin, coin_code = array("H"), {}   # each trade's coin, as its place in "coin_names"
    apart = 0
    col = {n: j for j, n in enumerate(next(rd, []))}
    # a column the table lacks is unknown too; the strategy's own column holds its name, its number goes in below
    take = [None if n in HIDDEN or n == "strategy" else col.get(n) for n in inputs]
    if target is not None and target not in col:
        raise ValueError(f"this table has no {target} column: run the rule test again first")
    when, ending, result = col["decision_ms"], col.get("label_end_ms"), col.get(target)
    for row in rd:
        if result is not None and not row[result]:
            continue
        t = int(float(row[when]))
        end = float(row[ending]) if ending is not None and ending < len(row) and row[ending] else NAN
        if _left_out(t, end, span):
            apart += 1
            continue
        if not other and row[0] not in code:   # B275 names stay out unless the caller asks
            continue
        s = code.get(row[0], len(STRATEGIES))
        strat.append(s)
        coins.add(row[1])
        coin.append(coin_code.setdefault(row[1], len(coin_code)))
        ts.append(t)
        ends.append(int(end))
        net.append(float(row[result]) if result is not None else NAN)
        vals = [float(row[j]) if j is not None and row[j] else NAN for j in take]
        vals[at] = float(s)
        x.extend(vals)
    return {"strategy": strat, "ts": ts, "label_end_ms": ends, "net": net, "x": x, "coins": sorted(coins), "inputs": tuple(inputs),
            "kept_apart": apart, "coin": coin, "coin_names": list(coin_code)}


def arrays(data: Dict[str, Any]) -> Tuple[Any, Any, Any, Any]:
    """(inputs, net result, decision times, strategy numbers) as numpy views on what read() returned."""
    import numpy as np
    n = len(data["ts"])
    return (np.frombuffer(data["x"], dtype=np.float32).reshape(n, len(data["inputs"])), np.frombuffer(data["net"], dtype=np.float32),
            np.frombuffer(data["ts"], dtype=np.int64), np.frombuffer(data["strategy"], dtype=np.int8))


LEAST = 100   # the fewest trades a part may hold
TOO_FEW = 3   # main()'s exit code when too few eligible rows remain; the learning round keeps the champion


class TooFewEligible(ValueError):
    """Too few rows with every fast input known to fit and stop on: the champion stays."""


def split(ts, gap: int = GAP, least: int = LEAST, *, label_ends=None) -> Tuple[Any, Any, Any, int]:
    """Masks (fit, validation, test) over decision times and the border between learning and testing. A trade decided
    within `gap` before a border may have closed after it, so it is in none of the parts on the learning side.
    Fewer than `least` trades in a part: ValueError, there is nothing to learn or to judge."""
    t0, t1 = int(ts.min()), int(ts.max())
    cut = t0 + int((t1 - t0) * tm.SPLIT)
    vcut = t0 + int((cut - t0) * (1 - tm.VALID))
    fit, val, test = ts < vcut - gap, (ts >= vcut) & (ts < cut - gap), ts >= cut
    if label_ends is not None:
        import numpy as np
        ends = np.asarray(label_ends)
        fit &= holdout.label_before(ts, ends, vcut - gap)
        val &= holdout.label_before(ts, ends, cut - gap)
    if min(fit.sum(), val.sum(), test.sum()) < least:
        raise ValueError(f"te weinig trades om te leren en te testen (leren {fit.sum()}, stoppen {val.sum()}, testen {test.sum()})")
    return fit, val, test, cut


def simple_rule(X, strat):
    """The rule test's best simple rule: a breakout while at least 3 of 4 accounts stand the other way."""
    return (strat == STRATEGIES.index("breakout")) & (X[:, INPUTS.index("long_short")] <= -math.log(3))


def _stat(net) -> str:
    n = len(net)
    return f"{(net > 0).sum() / n:4.0%} winst, {net.mean() / 100:+.2f}% per trade ({n})" if n else "geen trades"


# the table holds every signal from Training's cut (tm.TRAIN_MIN_SCORE, 0.30) up; each judged result also shows
# the band below the old cut (tm.OLD_MIN_SCORE, 0.60) and the one above it, both after the replay's fixed cost penalty
# (0.01 a bp of rule_test's 2 x (5 fee + 2 slip) bps), so the numbers say which cut is better.
CUT_PENALTY = 0.01 * 2 * (5.0 + 2.0)
BANDS = (f"{tm.TRAIN_MIN_SCORE:.2f}-{tm.OLD_MIN_SCORE:.2f}", f"{tm.OLD_MIN_SCORE:.2f}+", "both")


def high_band(X, inputs: Sequence[str]):
    """Per row: its score after the cost penalty is at or above the old cut (the 0.60+ band)."""
    return X[:, list(inputs).index("raw_score")] - CUT_PENALTY >= tm.OLD_MIN_SCORE - 1e-6


def bands(net, high) -> Dict[str, Dict[str, Any]]:
    """{band: {n, per_trade_bps}} for the low band, the high band and both together (net and high: the same rows)."""
    import numpy as np
    net, high = np.asarray(net, dtype=float), np.asarray(high, dtype=bool)
    out = {}
    for name, x in zip(BANDS, (net[~high], net[high], net)):
        out[name] = {"n": int(len(x)), "per_trade_bps": round(float(x.mean()), 2) if len(x) else None}
    return out


def bands_said(b: Dict[str, Dict[str, Any]] | None) -> str:
    """One plain line: each band's result a trade and its count."""
    if not b:
        return "score bands: not measured"
    cell = lambda v: "no trades" if v["per_trade_bps"] is None else f"{v['per_trade_bps'] / 100:+.2f}% ({v['n']})"  # noqa: E731
    return "score bands: " + ", ".join(f"{name} {cell(b[name])}" for name in BANDS if name in b)


def _day(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def judge(data: Dict[str, Any], title: str, p_val, p_test, leans_on: Sequence[str] = (),
          known=None) -> Tuple[Dict[str, Any], str]:
    """(meta, plain-language report) for any model that gave an expected net result per trade: p_val for the
    validation trades, p_test for the held-out ones. Everything it says is about trades the model never saw.
    known: per row, every fast input known. The fit and stop counts are then the eligible rows, and a test
    trade without it is unknown: the model never chooses it, whatever it predicted."""
    import numpy as np
    X, y, ts, strat = arrays(data)
    fit, val, test, cut = split(ts, label_ends=data.get("label_end_ms"))
    p, net, when, who = np.array(p_test, dtype=float), y[test], ts[test], strat[test]
    unknown = 0
    if known is not None:
        fit, val = fit & known, val & known
        p[~known[test]] = np.nan   # NaN is never > 0 nor above a cut: never chosen
        unknown = int((~known[test]).sum())
    half = int(when.min()) + (int(when.max()) - int(when.min())) // 2
    yes = p > 0
    high = high_band(X, data["inputs"])[test]
    a, b = net[yes & (when < half)], net[yes & (when >= half)]
    good = len(a) and len(b) and a.mean() > 0 and b.mean() > 0
    verdict = "nee" if not good else "JA" if min(len(a), len(b)) >= rt.MIN_TRADES else "te weinig trades"
    simple = simple_rule(X, strat)[test]
    tfm = X[:, INPUTS.index("tfm_15m_bps")][test]
    known_tfm = float((tfm == tfm).mean())   # the share of test trades with a forecast (NaN is not equal to itself)
    names = [s for k, s in enumerate(STRATEGIES) if (strat == k).any()]
    years = np.array([time.gmtime(int(t) / 1000).tm_year for t in when])
    meta = {"trained_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "features": list(data["inputs"]),
            "hidden_inputs": list(HIDDEN), "strategies": list(STRATEGIES), "uses_timesfm": known_tfm > 0,
            "coins": data["coins"], "period": {"from": _day(int(ts.min())), "to": _day(int(ts.max()))},
            "split_ms": cut, "gap_days": GAP // tm.DAY,
            "used_through_ms": int(max(data.get("label_end_ms", ts))) if len(ts) else None,
            "n_fit": int(fit.sum()), "n_valid": int(val.sum()),
            "n_test": int(test.sum()), **({"n_test_unknown_fast": unknown} if known is not None else {}),
            "held_out": {"avg_net_bps_all": round(float(net.mean()), 2), "n_expected_positive": int(yes.sum()),
                         "avg_net_bps_expected_positive": round(float(net[yes].mean()), 2) if yes.any() else None,
                         "positive_in_both_halves": verdict,
                         "bands": {"all": bands(net, high), "expected_positive": bands(net[yes], high[yes])}}}
    lines = [
        f"{title}, generated at {time.strftime('%Y-%m-%d %H:%M')}",
        f"Munten ({len(data['coins'])}): {', '.join(data['coins'])}. Strategies: {', '.join(names)}.",
        f"Geleerd van {_day(int(ts.min()))} tot {_day(cut)}: {int(fit.sum())} trades, plus {int(val.sum())} om op tijd te stoppen met leren.",
        f"Getest van {_day(cut)} tot {_day(int(ts.max()))}: {int(test.sum())} trades die het model nooit heeft gezien.",
        *([f"B202: {unknown} test trades lack a fast input: unknown, never chosen by the model."] if known is not None else []),
        "The model estimates each trade's result after costs using only data the bot has at the time.",
        f"TimesFM input: {'available for ' + format(known_tfm, '.0%') + ' of test trades' if known_tfm else 'absent from this table'}.",
        "",
        "1. RESULTS (test period)",
        f"  All trades:                              {_stat(net)}",
        f"  Trades the model expects to be profitable:  {_stat(net[yes])}",
        f"      B293 {bands_said(bands(net[yes], high[yes]))}",
        f"      (all test trades: {bands_said(bands(net, high))})",
        f"      first half: {_stat(a):<40} second half: {_stat(b)}",
        f"  Winst na kosten in beide helften, met minstens {rt.MIN_TRADES} trades per helft: {verdict}",
        f"  Reference rule (breakout when at least 3 of 4 accounts are positioned the other way): {_stat(net[simple])}",
        "",
        "2. RESULTS AT STRICTER MODEL THRESHOLDS",
        *(f"  top {share:>4.0%} by model score:  {_stat(net[p >= np.quantile(p_val, 1 - share)])}" for share in STRICT),
        "  (Thresholds were set before the test period.)",
        "",
        "3. BY STRATEGY (test period): all trades and trades the model expects to be profitable",
        *(f"  {s:<12} all: {_stat(net[who == k]):<40} selected: {_stat(net[yes & (who == k)])}"
          for k, s in enumerate(STRATEGIES) if (who == k).any()),
        "",
        "4. BY YEAR (test period)",
        *(f"  {yr}         all: {_stat(net[years == yr]):<40} selected: {_stat(net[yes & (years == yr)])}" for yr in sorted(set(years.tolist()))),
        "",
        "5. TOP MODEL INPUTS",
        *([f"  {k}. {NAMES.get(f, f)}" for k, f in enumerate(leans_on, 1)]
          or ["  No input ranking is available."]),
        "",
        "NOTES",
        "  - Replay enters on the next candle and uses fixed costs. Actual trades can differ.",
        "  - Replay uses every signal for each strategy. The bot limits concurrent positions.",
        "  - The model observes by default. It can influence decisions after the champion test and Demo,",
        "    and requires your explicit approval for Live.",
        "  - This is not financial advice.",
        ""]
    return meta, "\n".join(lines)


def recent_weight(ts, fit, half_life_days: float = HALF_LIFE_DAYS):
    """Per learning trade 0.5 ** (its age before the newest learning trade / the half-life)."""
    age = (ts[fit].max() - ts[fit]) / (half_life_days * DAY_MS)
    return 0.5 ** age


def fit_booster(X, y, fit, val, inputs: Sequence[str] = INPUTS, params: Dict[str, Any] | None = None, weight=None,
                categorical: Sequence[str] = ("strategy",), *, backend=None):
    """The one model's recipe: learn the fit trades, stop boosting on the val trades. weight: per fit trade."""
    import lightgbm as lgb
    dfit = lgb.Dataset(X[fit], y[fit], weight=weight, feature_name=list(inputs),
                       categorical_feature=[inputs.index(name) for name in categorical])
    dval = lgb.Dataset(X[val], y[val], reference=dfit)
    train_model = lgb.train if backend is None else backend.train
    return train_model(params or PARAMS, dfit, num_boost_round=600, valid_sets=[dval],
                       callbacks=[lgb.early_stopping(40, verbose=False)])


def apply_plan(X, inputs: Sequence[str], fit, val, test, plan: Dict[str, Any]):
    """The refit policy's plan on the one model's rows, in place. Daily columns the plan does not keep and the
    archive-only columns become unknown (NaN) in their own slots, so the input order stays the bot's. A row missing
    any fast input is unknown: it is left out of fitting and of the early stop, never chosen by its outcome; the
    chronological split stays as it was. Returns (fit, val, known, record)."""
    import numpy as np
    from tools import refit_policy as rp
    names = list(inputs)
    missing = [n for n in (*rp.FAST, *rp.ARCHIVE_ONLY) if n not in names]
    if missing:
        raise ValueError(f"the refit plan names inputs this table lacks: {', '.join(missing)}")
    keep = list(plan["keep_daily"])
    masked = [n for n in names if (n in rp.DAILY and n not in keep) or n in rp.ARCHIVE_ONLY]
    for n in masked:
        X[:, names.index(n)] = NAN
    known_each = {n: np.isfinite(X[:, names.index(n)]) for n in rp.FAST}
    known = np.logical_and.reduce(list(known_each.values()))
    parts = {"fit": fit, "val": val, "test": test}
    record = {"policy_version": plan.get("version", plan["schema"]), "keep_daily": keep, "masked": masked,
              "excluded": plan.get("excluded", {}), "coverage": plan.get("coverage"),
              "scope": "Training-only challenger; the existing champion test and promotion gates decide",
              "rationale": "rows without every fast input are unknown; excluded daily and archive-only inputs are unknown",
              "missing_fast": {part: int((m & ~known).sum()) for part, m in parts.items()},
              "missing_fast_by_input": {n: int((~k).sum()) for n, k in known_each.items()},
              "eligible": {"fit": int((fit & known).sum()), "val": int((val & known).sum())}}
    if min(record["eligible"].values()) < LEAST:
        raise TooFewEligible(f"too few rows with every fast input known (fit {record['eligible']['fit']}, "
                             f"stop {record['eligible']['val']}, need {LEAST} each): the champion stays")
    return fit & known, val & known, known, record


def train(data: Dict[str, Any], params: Dict[str, Any] | None = None,
          plan: Dict[str, Any] | None = None) -> Tuple[Any, Dict[str, Any], str]:
    """(booster, meta, report) of the LightGBM model. plan: the refit policy's plan, see apply_plan."""
    X, y, ts, _strat = arrays(data)
    fit, val, test, _cut = split(ts, label_ends=data.get("label_end_ms"))
    inputs = data["inputs"]
    refit, known = None, None
    if plan is not None:
        fit, val, known, refit = apply_plan(X, inputs, fit, val, test, plan)
    weight = None
    if data.get("own_feedback"):
        from engine.learning.learned_loop import align_weights
        from engine.learning import holdout
        coins = [data["coin_names"][code].removesuffix("USDT") for code in data["coin"]]
        direction = X[:, inputs.index("side")]
        sides = ["long" if value == 1 else "short" if value == -1 else "" for value in direction]
        versions = [data["feedback_version"]] * len(ts)
        weight = recent_weight(ts, fit) * align_weights(ts, _strat, fit, data["own_feedback"],
                                                       coin=coins, side=sides, version=versions)

    booster = fit_booster(X, y, fit, val, inputs, params, weight=weight)
    gain = sorted(zip(booster.feature_importance("gain"), inputs), reverse=True)
    meta, report = judge(data, "LIGHTGBM MODEL ACROSS ALL STRATEGIES", booster.predict(X[val]), booster.predict(X[test]),
                         [f for g, f in gain[:8] if g > 0], known)
    meta = {"model": "LightGBM regression: expected net result (bps) of a strategy signal after costs and funding",
            "params": params or PARAMS, "best_iteration": booster.best_iteration, **meta,
            "trained_strategies": [STRATEGIES[int(code)] for code in sorted(set(_strat[fit]))
                                   if 0 <= code < len(STRATEGIES)],
            "importance_gain": {f: round(float(g), 1) for g, f in gain}, **({"refit": refit} if refit else {})}
    return booster, meta, report


def rule_of(table: Path) -> str:
    """The exit rule in a table's name: trades_<rule>_<date>-<time>[_anything].csv.gz."""
    m = re.match(r"trades_(.+?)_\d{8}-\d{4}", Path(table).name)
    return m.group(1) if m else "onbekend"


def whole(f: Path) -> bool:
    """A table the replay finished: its .key beside it (tools/rule_test.py writes it once the table is whole), or
    the TimesFM copy (tools/add_timesfm.py, _tfm) of such a table. A half table of a replay that died has none."""
    f = Path(f)
    base = f.name.removesuffix("_tfm.csv.gz") + ".csv.gz" if f.name.endswith("_tfm.csv.gz") else f.name
    return (f.parent / (base + ".key")).is_file()


def newest_table(out_dir: Path, table: str = "") -> Path | None:
    """The trades table to use: the one named, else the newest finished one in out_dir (whole: B70; a table from
    before B64 has no .key and is not taken either, the next replay makes one). Never a Compass round's short table."""
    if table:
        return Path(table) if Path(table).exists() else None
    tables = sorted((f for f in Path(out_dir).glob("trades_*.csv.gz") if f.stat().st_size > 0 and whole(f)
                     and not f.name.endswith(SHORT_TABLE)),
                    key=lambda f: f.stat().st_mtime)
    return tables[-1] if tables else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="One LightGBM over every strategy's replayed trades (read-only).")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--out", default="", help="write the model here instead of models/lightgbm_all_<rule>.txt")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"), help="where the tables are and the report goes")
    ap.add_argument("--wild", action="store_true", help="a try with how wild BTC is as one more input (B38)")
    ap.add_argument("--costs", choices=("fixed", "sim"), default="fixed",
                    help="learn from the fixed costs (default) or the simulated ones (B33); sim never gets the bot's name")
    ap.add_argument("--refit-plan", default="", help="B202: the refit policy's plan, inline JSON from the learning round")
    a = ap.parse_args(argv)
    plan = None
    if a.refit_plan:
        try:
            plan = json.loads(a.refit_plan)
        except ValueError as e:
            print(f"  The refit plan cannot be read ({type(e).__name__}).", flush=True)
            return 1
        if not isinstance(plan, dict) or plan.get("schema") != 1 or not isinstance(plan.get("keep_daily"), list):
            print("  The refit plan is not schema 1 with a keep_daily list.", flush=True)
            return 1
    chosen = [name for name in OPTIONS if getattr(a, name)]
    sim = a.costs == "sim"
    extra, tag = tuple(OPTIONS[n] for n in chosen), "_".join([*chosen, *(["sim"] if sim else [])])
    if tag and a.out and Path(a.out).name.startswith("lightgbm_all"):
        print(f"  --{tag}: this model may not get the name of the bot's model (lightgbm_all_...).", flush=True)
        return 1
    out_dir = Path(a.out_dir)
    table = newest_table(out_dir, a.table)
    if table is None:
        print(f"No trade table found in {out_dir}. Run \"Test strategies on Binance.bat\" first.", flush=True)
        return 1
    name = table.name.removeprefix("trades_").removesuffix(".csv.gz")   # <rule>_<date>
    print(f"Reading {table.name}. This may take a few minutes.", flush=True)
    t = time.time()
    try:
        data = read(table, (*INPUTS, *extra), "net_sim_bps" if sim else "net_bps")
    except ValueError as e:
        print(f"  Failed: {e}", flush=True)
        return 1
    from engine.learning import learned_loop
    feedback = learned_loop.read(out_dir / "own_feedback.json").get("rows") or []
    if feedback:
        root = out_dir.parent.parent
        version = learned_loop.active_bundle(root)
        incumbent = root / "models" / "lightgbm_all_auto_bodem.txt"
        if version is None and incumbent.is_file():
            from hashlib import sha256
            version = sha256(incumbent.read_bytes()).hexdigest()
        data["own_feedback"] = [row for row in feedback if row.get("model_version") == version]
        data["feedback_version"] = version
    width = len(data["inputs"])
    for k, column in enumerate(extra, len(INPUTS)):
        if not any(v == v for v in data["x"][k::width]):
            print(f"  this table has no {column} values. Run the rule test again first.", flush=True)
            return 1
    print(f"  {len(data['ts'])} trades across {len(data['coins'])} markets loaded in {time.time() - t:.0f}s. Training ...", flush=True)
    try:
        booster, meta, report = train(data, plan=plan)
    except TooFewEligible as e:
        print(f"  {e}", flush=True)
        return TOO_FEW
    except ValueError as e:
        print(f"  Failed: {e}", flush=True)
        return 1
    out = Path(a.out) if a.out else ROOT / "models" / f"lightgbm_{tag or 'all'}_{rule_of(table)}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    tm.keep_old(out)   # keep the model in place until the replacement is durable
    with atomic_output(out) as draft:
        booster.save_model(str(draft), num_iteration=booster.best_iteration)
    from engine.learning import holdout
    import numpy as np
    atomic_write(out.with_suffix(".json"), json.dumps({**meta, "table": table.name, "costs": a.costs}, indent=1))
    rep = out_dir / f"een_model_{name}{'_' + tag if tag else ''}_{time.strftime('%Y%m%d-%H%M')}.txt"
    atomic_write(rep, report)
    print("\n" + report.split("\n2. ")[0], flush=True)
    print(f"  Model saved: {out}\n  Rapport in gewone taal: {rep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
