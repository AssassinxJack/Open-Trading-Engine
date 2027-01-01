"""The one gate for time. Every row of every source that a feature is made from comes through rows(); nothing else opens a file of the store.

A row counts from the LATER of its source's own rule (`late` after its own time) and its `known_ms`: a rule never makes a late row early.
until: a row that is about, or known, after this moment does not exist, not in a value, not in a count. The files are asked with that condition,
so such a row never reaches Python. as_of() then says for a decision which row was the newest one known at that time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


# the columns of the store that may hold words; every other one holds numbers
TEXT = frozenset("currency impact name actual forecast previous revision time_label about title coins url inst_id state instrument_name side coin type text kind from_label from_type "
                 "to_label to_type direction symbol underlying strike order_side order_type time_in_force status inst".split())


def _open(path: Path, columns: Optional[List[str]], condition) -> pa.Table:
    """The only place where a file is opened (the tests change rows here)."""
    return pq.read_table(path, columns=columns, filters=condition, partitioning=None)


def _whole(t: pa.Table) -> pa.Table:
    """The table, when each column holds what belongs in it; a file with prices as text is as bad as a broken one."""
    for f in t.schema:
        word, number = pa.types.is_string(f.type) or pa.types.is_large_string(f.type), pa.types.is_integer(f.type) or pa.types.is_floating(f.type) or pa.types.is_boolean(f.type)
        if not (pa.types.is_null(f.type) or number or word and f.name in TEXT):
            raise pa.ArrowTypeError(f"column {f.name} is {f.type}")
    for c in ("ts_ms", "known_ms"):
        if c not in t.column_names or not pa.types.is_integer(t[c].type) or t[c].null_count:
            raise pa.ArrowInvalid(f"no whole column {c}")
    return t


def rows(paths: Sequence[Path], columns: Optional[Sequence[str]] = None, until: Optional[int] = None, late: int = 0, wrong: Optional[Dict[str, str]] = None,
         seen: str = "known_ms") -> Optional[pa.Table]:
    """The rows of these files under each other, `known_ms` put right; None when there are none. A column a file does not have is empty.
    wrong: a file that can not be read is left out and named here; without it the fault goes up.
    seen="announced_ms": for planned times: a row exists from its announcement on, also when its time lies after `until`; ask no other column of it.
    seen="ts_ms": for messages that we saw at once but whose text was changed later: the row stays, its text is empty until the change."""
    parts = []
    planned = seen == "announced_ms"
    condition = None if until is None else pc.field(seen) <= until if planned else (pc.field("ts_ms") <= until) & (pc.field(seen) <= until)
    for path in paths:
        try:
            have = pq.read_schema(path).names
            t = _whole(_open(path, None if columns is None else list(dict.fromkeys(["ts_ms", "known_ms", *(c for c in columns if c in have)])), condition))
        except (OSError, pa.ArrowException) as e:
            if wrong is None:
                raise
            wrong["/".join(Path(path).parts[-3:])] = f"{type(e).__name__}: {str(e)[:120]}"
            continue
        t = t.replace_schema_metadata(None)
        known = np.maximum(t["known_ms"].to_numpy(), t["ts_ms"].to_numpy() + late)
        t = t.set_column(t.column_names.index("known_ms"), "known_ms", pa.array(known))
        if until is not None and not planned:
            if seen == "known_ms":
                t = t.filter(pa.array(known <= until))
            else:
                hide = pa.array(known > until)
                for c in t.column_names:
                    if c not in ("ts_ms", "known_ms", "seq"):
                        t = t.set_column(t.column_names.index(c), c, pc.if_else(hide, pa.scalar(None, t[c].type), t[c]))
        if len(t):
            parts.append(t)
    if not parts:
        return None
    t = pa.concat_tables(parts, promote_options="permissive")
    for c in columns or ():
        if c not in t.column_names:
            t = t.append_column(c, pa.nulls(len(t), pa.float64()))
    return t


def as_of(known: np.ndarray, at: np.ndarray) -> np.ndarray:
    """For each moment the place of the newest row (the rows stand in order of their own time) that was known by then, -1 when there is none. A late
    row neither counts early nor hides a newer one."""
    order = np.argsort(known, kind="stable")
    best = np.maximum.accumulate(order) if len(order) else order
    place = np.searchsorted(known[order], at, "right") - 1
    return np.where(place >= 0, best[np.maximum(place, 0)], -1) if len(order) else np.full(len(at), -1)
