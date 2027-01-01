"""Read the small column projection needed for two Training report tables."""

from collections import defaultdict
from functools import lru_cache
import math
import re


def _stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


def replay_findings(train, report, recorded_s):
    name = report.get("table")
    if not isinstance(name, str) or not re.fullmatch(r"trades_[\w.-]+\.csv\.gz", name):
        return None
    if re.search(r"key|secret|token|api|settings", name, re.I):
        return None
    raw = train / name
    parquet = train / (name.removesuffix(".csv.gz") + ".parquet")
    try:
        if any(path.is_symlink() or path.resolve().parent != train.resolve() for path in (raw, parquet)):
            return None
        raw_stamp, parquet_stamp = _stamp(raw), _stamp(parquet)
        if raw_stamp[1] > parquet_stamp[1] or parquet_stamp[1] / 1e9 > recorded_s + 2:
            return None
        data = _aggregate(raw, raw_stamp, parquet, parquet_stamp)
    except (ImportError, OSError, TypeError, ValueError):
        return None
    if not data or data["trades"] != report.get("trades"):
        return None
    if "losers" in report and (data["losers"] != report["losers"] or
            not isinstance(report.get("loss_bps"), (int, float)) or
            not math.isclose(data["loss_bps"], report["loss_bps"], rel_tol=1e-5, abs_tol=.2)):
        return None
    return data


@lru_cache(maxsize=4)
def _aggregate(raw, raw_stamp, parquet, parquet_stamp):
    import numpy as np
    from pyarrow.parquet import ParquetFile

    from engine.learning import adaptation, train_all_strategies as training

    strategies = training.STRATEGIES
    losing = defaultdict(int)
    loss_by_coin = defaultdict(float)
    strat_count = np.zeros(len(strategies), dtype=np.int64)
    strat_loss = np.zeros(len(strategies), dtype=np.float64)
    cell_count = np.zeros(7 * len(strategies), dtype=np.int64)
    cell_net = np.zeros_like(cell_count, dtype=np.float64)
    columns = ["strategy", "symbol", "decision_ms", "net_bps", "side", "btc_30d_pct", "btc_wild"]
    with ParquetFile(parquet, read_dictionary=["strategy", "symbol"]) as source:
        if not set(columns[:4]).issubset(source.schema_arrow.names):
            return None
        present = [column for column in columns if column in source.schema_arrow.names]
        for batch in source.iter_batches(columns=present, batch_size=65_536, use_threads=False):
            def floats(name):
                return (batch.column(name).to_numpy(zero_copy_only=False).astype(np.float32)
                        if name in present else np.full(batch.num_rows, np.nan, dtype=np.float32))

            names, codes = training._labels(batch.column("strategy"))
            indices = np.array([strategies.index(name) if name in strategies else -1 for name in names])[codes]
            net = floats("net_bps")
            when = batch.column("decision_ms").to_numpy(zero_copy_only=False)
            keep = (indices >= 0) & np.isfinite(net)
            losses = keep & (net < 0)
            strat_count += np.bincount(indices[losses], minlength=len(strategies))
            strat_loss += np.bincount(indices[losses], weights=-net[losses], minlength=len(strategies))
            names, coins = training._labels(batch.column("symbol"))
            counts = np.bincount(coins[losses], minlength=len(names))
            amounts = np.bincount(coins[losses], weights=-net[losses], minlength=len(names))
            for name, count, amount in zip(names, counts, amounts):
                if name and count:
                    losing[name] += int(count)
                    loss_by_coin[name] += float(amount)
            trend, wild = floats("btc_30d_pct") * floats("side"), floats("btc_wild")
            market = np.where(np.isnan(trend) | np.isnan(wild), 6,
                              np.where(trend > adaptation.UP, 0, np.where(trend < adaptation.DOWN, 1, 2)) * 2
                              + (wild >= adaptation.WILD_AT))
            groups = market[keep] * len(strategies) + indices[keep]
            cell_count += np.bincount(groups, minlength=len(cell_count))
            cell_net += np.bincount(groups, weights=net[keep], minlength=len(cell_net))
    if _stamp(raw) != raw_stamp or _stamp(parquet) != parquet_stamp:
        return None
    situations = {}
    for cell in range(7):
        label = f"{adaptation.TRENDS[cell // 2]}, {adaptation.MOODS[cell % 2]}" if cell < 6 else "Situation unknown"
        values = [(strategy, int(cell_count[i]), float(cell_net[i])) for j, strategy in enumerate(strategies)
                  if cell_count[i := cell * len(strategies) + j]]
        if values:
            situations[label] = values
    return {"trades": int(cell_count.sum()), "losers": int(strat_count.sum()), "loss_bps": float(strat_loss.sum()),
            "situations": situations,
            "loss_by_coin": [(name, losing[name], amount) for name, amount in loss_by_coin.items()],
            "loss_by_strategy": [(name, int(count), float(loss)) for name, count, loss in zip(strategies, strat_count, strat_loss) if count]}
