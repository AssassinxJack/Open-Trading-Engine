"""The one data store, <desk>/Market-Data. Every kind of history as Parquet, one way to write it,
check it, list it and read it. Nothing of the desk imports this.

    <kind>/<interval>/<name>/<year>.parquet     candles, funding, ...: name is <source>_<symbol>
    <kind>/<name>.parquet                       one series (interval None)
    catalog-<owner>.parquet, holes-<owner>.parquet

ts_ms is the start of the period (an event: its moment), known_ms the first moment anybody could know the row; both
UTC milliseconds. What a file is (source, address, terms) stays in the file itself, so the catalogue is always made
from the disk and can not disagree with it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.core.state import durable_replace
from tools.paths import desk


def place() -> Path:
    """OKX_MARKET_DATA, for a test desk that stands elsewhere; else beside the bot folder. A frozen round copy lies in round-code, so there
    the bot folder it was made from counts, as in frozen_round.settings_file."""
    named, origin = os.environ.get("OKX_MARKET_DATA"), os.environ.get("OKX_FROZEN_FROM")
    return Path(named) if named else (desk(Path(origin)) if origin else desk()) / "Market-Data"


ROOT = place()
KEEP_FREE = 60 * 10**9
DAY_MS = 86_400_000
LIST_HOLES = 100_000   # shortcut: of one file at most this many holes are listed by name; the count is always whole
_META = b"store"


def problems(table: pa.Table, step_ms: Optional[int] = None) -> List[str]:
    """What is wrong with a table: double times, wrong order, off the step, known too early, empty times."""
    out = []
    if "ts_ms" not in table.column_names or "known_ms" not in table.column_names:
        return ["ts_ms or known_ms is missing"]
    ts, known = table["ts_ms"].combine_chunks(), table["known_ms"].combine_chunks()
    if ts.type != pa.int64() or known.type != pa.int64():
        return ["ts_ms and known_ms must be int64"]
    if ts.null_count or known.null_count:
        return ["empty ts_ms or known_ms"]
    if len(ts) > 1:
        gap = pc.subtract(ts[1:], ts[:-1])
        same = pc.equal(gap, 0)
        if "seq" in table.column_names:   # events: more than one in the same millisecond are numbered 0, 1, 2 ...
            seq = table["seq"].combine_chunks()
            same = pc.and_(same, pc.less_equal(pc.subtract(seq[1:], seq[:-1]), 0))
        if pc.any(same).as_py():
            out.append("double times")
        if pc.any(pc.less(gap, 0)).as_py():
            out.append("wrong order")
    if len(ts) and pc.any(pc.less(known, pc.add(ts, step_ms or 0))).as_py():
        out.append("known_ms before the end of the period")
    if len(set(table.column_names)) != len(table.column_names):
        out.append("double column names")
    return out


def holes(ts: pa.Array, step_ms: int) -> List[tuple]:
    """(first missing ts, next ts there is, number missing) between the first and the last row."""
    if len(ts) < 2:
        return []
    gap = pc.subtract(ts[1:], ts[:-1])
    at = pc.indices_nonzero(pc.greater(gap, step_ms)).to_pylist()
    return [(a + step_ms, b, (b - a - 1) // step_ms) for a, b in ((ts[i].as_py(), ts[i + 1].as_py()) for i in at)]


def info(path: Path) -> Dict[str, Any]:
    """What was written into the file: kind, symbol, source, inputs, ... {} when there is no such file."""
    if not Path(path).exists():
        return {}
    return json.loads((pq.read_schema(path).metadata or {}).get(_META, b"{}"))


def folder(kind: str, name: str, interval: Optional[str], root: Path = ROOT) -> Path:
    for part in (kind, name, interval or "x"):
        if not part or re.search(r'[<>:"/\\|?*\x00-\x1f]|^\.|[. ]$', part):
            raise ValueError(f"not a safe name: {part!r}")
    return Path(root) / kind / interval / name if interval else Path(root) / kind


def _series_types(table: pa.Table, kind: str, name: str) -> pa.Table:
    if (kind, name) == ("news", "gdelt_15m"):
        # News counts can be integers in the archive and fractional in a feed.
        for column in ("articles", "crypto", "econ", "rates"):
            index = table.schema.get_field_index(column)
            if index >= 0 and table[index].type != pa.float64():
                table = table.set_column(index, column, table[index].cast(pa.float64()))
    return table


def write(table: pa.Table, kind: str, name: str, *, interval: Optional[str], owner: str, symbol: str, source: str,
          address: str, terms: str, step_ms: Optional[int] = None, sparse: bool = False, note: str = "",
          inputs: str = "", add: bool = False, may_shrink: bool = False, root: Path = ROOT) -> List[Path]:
    """Write one series, sorted and without double times or it is refused. Each year file is read back and compared
    before it takes its name.
    step_ms: the fixed step, for the holes; None for a month, an event or anything irregular.
    sparse: the source leaves out periods without a trade, so only holes of a day or more are listed by name.
    note: what a reader must know (known_ms estimated, revised later, ...). inputs: your own mark to skip unchanged work.
    seq: a column that numbers events in the same millisecond; only then may a time come twice.
    add: keep the rows that are there and add only new times. Without it the years in the table are replaced, and a
    year that would lose rows is refused unless may_shrink."""
    bad = problems(table, step_ms) + (["add does not work with seq"] if add and "seq" in table.column_names else [])
    if bad:
        raise ValueError(f"{kind}/{name}: {', '.join(bad)}")
    base = folder(kind, name, interval, root)
    base.mkdir(parents=True, exist_ok=True)
    if interval:
        years = pc.year(table["ts_ms"].cast(pa.timestamp("ms")))
        parts = {str(y): table.filter(pc.equal(years, y)) for y in sorted(pc.unique(years).to_pylist())}
    else:
        parts = {name: table}
    done = []
    for stem, part in parts.items():
        path = base / f"{stem}.parquet"
        if path.exists() and (add or not may_shrink):
            if add:
                old = pq.read_table(path, partitioning=None).replace_schema_metadata(None)
                new = part.filter(pc.invert(pc.is_in(part["ts_ms"], value_set=old["ts_ms"].combine_chunks())))
                if not len(new):
                    continue
                old = _series_types(old, kind, name)
                new = _series_types(new, kind, name)
                part = pa.concat_tables([old, new.select(old.column_names).cast(old.schema)]).sort_by("ts_ms")
            elif pq.read_metadata(path).num_rows > len(part):
                raise ValueError(f"{path}: {len(part)} rows would replace {pq.read_metadata(path).num_rows}")
        meta = dict(kind=kind, symbol=symbol, source=source, interval=interval or "", owner=owner, address=address,
                    terms=terms, note=note, step_ms=step_ms, sparse=sparse, inputs=inputs,
                    fetched=time.strftime("%Y-%m-%d", time.gmtime()))
        part = part.combine_chunks().replace_schema_metadata({_META: json.dumps(meta, ensure_ascii=False).encode()})
        if shutil.disk_usage(base).free - part.nbytes < KEEP_FREE:
            raise OSError("less than 60 GB would stay free: stopped")
        tmp = path.with_suffix(f".{os.getpid()}.part")
        try:
            floats = [f.name for f in part.schema if pa.types.is_floating(f.type)]
            whole = [f.name for f in part.schema if pa.types.is_integer(f.type)]
            words = [f.name for f in part.schema if f.name not in floats and f.name not in whole]
            pq.write_table(part, tmp, compression="zstd", compression_level=9, row_group_size=131_072,
                           use_dictionary=words, column_encoding={c: "DELTA_BINARY_PACKED" for c in whole})
            if not _same(pq.read_table(tmp, partitioning=None), part):
                raise OSError(f"{path}: what was read back is not what was written")
            durable_replace(tmp, path)   # waits a little when a virus scanner holds the file
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except PermissionError:   # still held by the scanner: a .part is never read, and is not a reason to fail
                pass
        done.append(path)
    return done


def _same(a: pa.Table, b: pa.Table) -> bool:
    """Equal to the last bit; an empty number (NaN) equals an empty number."""
    if a.schema != b.schema or len(a) != len(b):
        return False
    for x, y in zip(a.columns, b.columns):
        if pa.types.is_floating(x.type):
            if not pc.all(pc.or_kleene(pc.equal(x, y), pc.and_(pc.is_nan(x), pc.is_nan(y))), min_count=0).as_py():
                return False
            if x.null_count != y.null_count:
                return False
        elif not x.equals(y):
            return False
    return True


def catalogue(owner: str, root: Path = ROOT) -> pa.Table:
    """Make catalog-<owner>.parquet and holes-<owner>.parquet from the files on disk. A file with the same size and
    time as in the last catalogue is not read again."""
    root = Path(root)
    book, lost = root / f"catalog-{owner}.parquet", root / f"holes-{owner}.parquet"
    old = {r["path"]: r for r in pq.read_table(book, partitioning=None).to_pylist()} if book.exists() else {}
    old_holes: Dict[str, list] = {}
    for r in pq.read_table(lost, partitioning=None).to_pylist() if lost.exists() else []:
        old_holes.setdefault(r["path"], []).append(r)
    rows, gone, last = [], [], {}
    for path in sorted(root.rglob("*.parquet")):
        if path.parent == root:
            continue
        rel, stat = path.relative_to(root).as_posix(), path.stat()
        row = old.get(rel)
        if not row or (row["bytes"], row["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
            about = info(path)
            if about.get("owner") != owner:
                continue
            ts = pq.read_table(path, columns=["ts_ms"], partitioning=None)["ts_ms"].combine_chunks()
            step = about["step_ms"]
            found = holes(ts, step) if step else []
            named = [h for h in found if not about["sparse"] or h[1] - h[0] >= DAY_MS]
            old_holes[rel] = [dict(path=rel, from_ms=a, to_ms=b, missing=n) for a, b, n in named[:LIST_HOLES]]
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            row = dict(path=rel, **{k: about[k] for k in ("kind", "symbol", "source", "interval")},
                       first_ms=ts[0].as_py() if len(ts) else None, last_ms=ts[-1].as_py() if len(ts) else None,
                       rows=len(ts), step_ms=step, holes=sum(h[2] for h in found) if step else None,
                       missing_before=None, sparse=about["sparse"], sha256=digest, address=about["address"],
                       terms=about["terms"], note=about["note"], fetched=about["fetched"], bytes=stat.st_size,
                       mtime_ns=stat.st_mtime_ns)
        row["missing_before"] = None   # periods missing between the year file before this one and this one
        before = last.get(path.parent)
        if row["interval"] and row["step_ms"] and before is not None and row["first_ms"] is not None:
            row["missing_before"] = (row["first_ms"] - before - 1) // row["step_ms"]
        if row["interval"]:
            last[path.parent] = row["last_ms"]
        rows.append(row)
        gone += old_holes.get(rel, [])
    text, num = pa.string(), pa.int64()
    schema = pa.schema([("path", text), ("kind", text), ("symbol", text), ("source", text), ("interval", text),
                        ("first_ms", num), ("last_ms", num), ("rows", num), ("step_ms", num), ("holes", num),
                        ("missing_before", num), ("sparse", pa.bool_()), ("sha256", text), ("address", text),
                        ("terms", text), ("note", text), ("fetched", text), ("bytes", num), ("mtime_ns", num)])
    for path, table in ((lost, pa.Table.from_pylist(gone, schema=pa.schema(
            [("path", text), ("from_ms", num), ("to_ms", num), ("missing", num)]))),
                        (book, pa.Table.from_pylist(rows, schema=schema))):
        tmp = path.with_suffix(f".{os.getpid()}.part")
        pq.write_table(table, tmp, compression="zstd")
        durable_replace(tmp, path)
    return table


def catalog(root: Path = ROOT) -> pa.Table:
    """Everything there is: the catalogues of all owners as one table."""
    return pa.concat_tables([pq.read_table(p, partitioning=None) for p in sorted(Path(root).glob("catalog-*.parquet"))])


def read(kind: str, name: str, interval: Optional[str] = None, start_ms: Optional[int] = None,
         end_ms: Optional[int] = None, columns: Optional[List[str]] = None, known_by_ms: Optional[int] = None,
         root: Path = ROOT) -> pa.Table:
    """The rows of one series with start_ms <= ts_ms < end_ms. known_by_ms: only what was known at that moment."""
    base = folder(kind, name, interval, root)
    paths = sorted(base.glob("*.parquet")) if interval else [base / f"{name}.parquet"]
    if interval:
        year = lambda ms: time.gmtime(ms / 1000).tm_year   # noqa: E731
        paths = [p for p in paths if (start_ms is None or int(p.stem) >= year(start_ms))
                 and (end_ms is None or int(p.stem) <= year(end_ms))]
    if not paths:
        if not base.is_dir():
            raise FileNotFoundError(base)
        paths, end_ms = sorted(base.glob("*.parquet"))[:1], -2**62   # a series without rows in this time
    want = None
    for column, op, value in (("ts_ms", pc.greater_equal, start_ms), ("ts_ms", pc.less, end_ms),
                              ("known_ms", pc.less_equal, known_by_ms)):
        if value is not None:
            test = op(pc.field(column), value)
            want = test if want is None else want & test
    return pa.concat_tables([_series_types(pq.read_table(p, columns=columns, filters=want, partitioning=None)
                                           .replace_schema_metadata(None), kind, name) for p in paths])
