"""Causal Compass position histories from caller-pinned replay and closed Demo evidence."""

from bisect import bisect_left
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from engine.learning import exit_timing, holdout

MINUTE_MS = 60_000
FEATURES = ("profit_bps", "prefix_mfe_bps", "giveback_bps", "trend_bps",
            "volatility_bps", "held_bars", "direction")
SCHEMA = pa.schema([
    ("position_id", pa.string()), ("source", pa.string()), ("opened_ms", pa.int64()),
    ("decision_ms", pa.int64()), ("label_end_ms", pa.int64()), ("incremental_net_bps", pa.float64()),
    *((name, pa.float64()) for name in FEATURES),
])


_finite = exit_timing._finite


def _net(fill, entry, direction):
    price, cost, funding = fill.get("price"), fill.get("cost_bps"), fill.get("funding_bps")
    if not all(map(_finite, (price, cost, funding))) or price <= 0 or cost < 0:
        raise ValueError("execution needs a positive price, nonnegative cost and signed funding")
    return direction * (price / entry - 1) * 10_000 - cost + funding


def observations(position):
    """Yield rows from ordered, contiguous minute OHLC after entry through as_of_ms.

    Bars use start timestamps. An entry-minute fragment is excluded. A closed
    bar can trigger a decision once available, during the following minute.
    Close candidates must execute from that decision through the same minute,
    strictly before the realized close. Fills use
    executable prices including slippage, costs excluding slippage and funding,
    and cumulative signed funding P&L on entry notional. Stable closed evidence
    needs exit_fill, closed_ms, label_end_ms and close_fills or hypothetical quote_labels.
    An open or immature position yields features with null targets.
    """
    identity, source = position["position_id"], position["source"]
    opened, asof = position["opened_ms"], position["as_of_ms"]
    entry, side = position["entry_px"], position["side"]
    if (not isinstance(identity, str) or not identity or source not in ("replay", "demo")
            or type(opened) is not int or type(asof) is not int or asof < opened
            or not _finite(entry) or entry <= 0 or side not in ("long", "short")):
        raise ValueError("invalid position identity, timestamps, entry or side")
    direction = 1 if side == "long" else -1
    closed, settled = position.get("closed_ms"), position.get("label_end_ms")
    if closed is not None and (type(closed) is not int or closed <= opened):
        raise ValueError("invalid position close")
    if settled is not None and (type(settled) is not int or closed is None or settled < closed):
        raise ValueError("invalid settlement timestamp")
    exit_net = None
    fills, fill_times = [], []
    if settled is not None and settled <= asof and position.get("exit_fill") is not None:
        exit_fill = position["exit_fill"]
        if exit_fill["ts"] != closed:
            raise ValueError("exit fill timestamp must equal the position close")
        exit_net = _net(exit_fill, entry, direction)
        settled = max(settled, exit_fill.get("available_ms", closed))
        fills = list(position.get("quote_labels", position.get("close_fills", ())))
        fill_times = [fill["ts"] for fill in fills]
        if (any(type(ts) is not int for ts in fill_times)
                or any(a >= b for a, b in zip(fill_times, fill_times[1:]))):
            raise ValueError("close candidates must be strictly ordered")

    next_bar = -(-opened // MINUTE_MS) * MINUTE_MS
    mfe, trend, variance, previous = 0.0, 0.0, 0.0, None
    for bar in position["bars"]:
        ts = bar["ts"]
        if ts < opened:
            continue
        bar_end = ts + MINUTE_MS
        minute_end = bar_end + MINUTE_MS
        decision = max(bar_end, bar.get("available_ms", bar_end))
        if decision > asof or (closed is not None and decision >= closed):
            break
        if ts != next_bar or decision >= minute_end:
            break  # A missing prefix cannot support a since-entry excursion.
        next_bar += MINUTE_MS
        mark, high, low = bar["c"], bar["h"], bar["l"]
        if not all(map(_finite, (mark, high, low))) or not 0 < low <= mark <= high:
            raise ValueError("invalid closed candle")
        gain = direction * (mark / entry - 1) * 10_000
        favorable = high if direction > 0 else low
        mfe = max(mfe, direction * (favorable / entry - 1) * 10_000)
        if previous is not None:
            move = (mark / previous - 1) * 10_000
            trend = 0.8 * trend + 0.2 * direction * move
            variance = 0.8 * variance + 0.2 * move ** 2
        previous = mark

        maturity, target = None, None
        index = bisect_left(fill_times, decision)
        if exit_net is not None and index < len(fills) and fill_times[index] < min(minute_end, closed):
            fill = fills[index]
            ready = max(settled, fill.get("available_ms", fill["ts"]))
            if ready <= asof:
                maturity, target = ready, exit_net - _net(fill, entry, direction)
        yield dict(position_id=identity, source=source, opened_ms=opened, decision_ms=decision,
                   label_end_ms=maturity, incremental_net_bps=target, profit_bps=gain,
                   prefix_mfe_bps=mfe, giveback_bps=mfe - gain, trend_bps=trend,
                   volatility_bps=variance ** 0.5, held_bars=(decision - opened) / MINUTE_MS,
                   direction=float(direction))


def position_history(cache_dir, pin, load_positions):
    """Cache closed-position histories. Pin source revisions, scope and as-of cutoffs.

    Demo wins over replay for the same canonical position when both can label it.
    Conflicting versions within one source require upstream reconciliation.
    """
    if not isinstance(pin, str) or not pin:
        raise ValueError("position history requires an immutable input pin")
    folder = Path(cache_dir)
    key = sha256(f"compass-position-v2\0{pin}".encode()).hexdigest()
    path = folder / f"{key}.parquet"
    if path.is_file():
        table = pq.ParquetFile(path, page_checksum_verification=True).read()
        if table.schema != SCHEMA or (table.schema.metadata or {}).get(b"pin") != pin.encode():
            raise ValueError("position history cache does not match pin or schema")
        return table

    sources = {}
    for position in load_positions():
        rows = list(observations(position))
        if any(row["label_end_ms"] is not None for row in rows):
            key = position["position_id"], position["source"]
            if sources.setdefault(key, rows) != rows:
                raise ValueError(f"conflicting position evidence for {key}")
    # Select the entire position once to avoid mixing realized exit paths.
    selected = {}
    for (identity, source), rows in sources.items():
        if identity not in selected or source == "demo":
            selected[identity] = rows
    table = pa.Table.from_pylist(
        [row for identity in sorted(selected) for row in selected[identity]], schema=SCHEMA,
    ).replace_schema_metadata({b"pin": pin.encode()})
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        pq.write_table(table, temporary, compression="zstd", write_page_checksum=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return table


def split(rows, fit_cutoff_ms, evaluation_asof_ms):
    """Return disjoint whole-position Arrow tables, each position with a finished label."""
    if type(fit_cutoff_ms) is not int or type(evaluation_asof_ms) is not int or evaluation_asof_ms <= fit_cutoff_ms:
        raise ValueError("evaluation cutoff must follow fit cutoff")
    labeled = rows.filter(pc.and_(pc.is_valid(rows["label_end_ms"]), pc.is_valid(rows["incremental_net_bps"])))
    grouped = labeled.group_by("position_id").aggregate([
        ("opened_ms", "min"), ("opened_ms", "max"), ("label_end_ms", "max"),
    ])
    opened, last_open, mature = (grouped[key].to_numpy() for key in
                                 ("opened_ms_min", "opened_ms_max", "label_end_ms_max"))
    eligible = (opened == last_open) & holdout.label_allowed(opened, mature)
    identities = grouped["position_id"]
    train = identities.filter(eligible & (mature < fit_cutoff_ms))
    evaluation = identities.filter(eligible & (opened >= fit_cutoff_ms) & (mature < evaluation_asof_ms))
    return tuple(labeled.filter(pc.is_in(labeled["position_id"], value_set=ids)) for ids in (train, evaluation))


def fit(train_rows, rounds=20):
    """Train the second model from split training rows only. Return None for sparse evidence."""
    import numpy as np

    if len(train_rows) < 4 or pc.count_distinct(train_rows["position_id"]).as_py() < 2:
        return None
    import lightgbm as lgb

    from engine.learning.compass_backend import resolve_backend

    backend = resolve_backend(device="cpu", allow_cpu_fallback=False)
    features = list(FEATURES)
    exit_timing.check_features(features)
    x = np.column_stack([train_rows[name].to_numpy() for name in features])
    y = train_rows["incremental_net_bps"].to_numpy()
    _, inverse, counts = np.unique(train_rows["position_id"].to_numpy(), return_inverse=True, return_counts=True)
    booster = backend.train(
        {"objective": "regression", "learning_rate": 0.1, "num_leaves": 7, "min_data_in_leaf": 2,
         "verbosity": -1, "seed": 7, "deterministic": True, "force_col_wise": True, "num_threads": 1},
        lgb.Dataset(x, label=y, feature_name=features, weight=1 / counts[inverse]),
        num_boost_round=rounds,
    )
    return {"booster": booster, "features": features, "backend": backend.provenance, "n_train": len(train_rows)}


def propose(model, features, position, *, protect_stop_px=None):
    """Suggest an action. Protection is caller-supplied and must strictly tighten."""
    standby = {"action": "hold", "reason": "position evidence or protection unavailable"}
    if model is None or not all(_finite(features.get(name)) for name in FEATURES):
        return standby
    try:
        current = exit_timing.guard(position, {"action": "hold"})["stop_px"]
    except exit_timing.ExitSafetyError:
        return standby
    if position.get("side") not in ("long", "short"):
        return standby
    prediction = exit_timing.predict_rest(model, features)
    if not _finite(prediction):
        return standby
    action = exit_timing.propose(prediction)
    if action["action"] == "close":
        return action
    mark = position.get("mark_px")
    if _finite(mark) and _finite(protect_stop_px) and protect_stop_px > 0:
        long = position["side"] == "long"
        if (current < protect_stop_px < mark) if long else (mark < protect_stop_px < current):
            return {"action": "protect", "stop_px": protect_stop_px, "reason": "tighten existing protection"}
    return action
