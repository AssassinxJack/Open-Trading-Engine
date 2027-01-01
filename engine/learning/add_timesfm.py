"""Adds TimesFM's forecast to the rule test's table, so that the model over all strategies can learn from it (the
inputs tfm_15m_bps and tfm_15m_width_bps of assist.ONE_MODEL_INPUTS).

    .venv\\Scripts\\python.exe tools\\add_timesfm.py --binance-dir data\\klines

For every trade it asks TimesFM what the bot would have had at that decision: the forecast of the close of the
15-minute candle running then, made from the 15-minute closes before it (the bot's own context length, and no
forecast from fewer than assist.MIN_CONTEXT). The two numbers are computed by assist.forecast_inputs, the function
the bot uses at a live decision. A decision in the first minute after a quarter-hour gets none: the bot's forecast
for the new candle is not ready that fast.
One forecast per coin and quarter-hour serves every chosen trade in it. Forecasts are kept in
timesfm_cache_<context>.csv in --out-dir as they are made: a run that was stopped goes on where it was, and the
table of a later rule test finds them again. HEAVY: hours on the processor; it prints an estimate after the first
batch. Read-only on the candles and the table: no key, no orders, no internet.
Writes trades_<same name>_tfm.csv.gz next to the table. The trainers take the newest table, so they find it.
shortcut: Binance's candles, while the bot forecasts OKX's; and only --strategies get a forecast (default breakout
and accel, the two the model picks from). Trades of other strategies keep "unknown", also in a quarter-hour that
has a forecast: "known" would tell them that a chosen strategy traded there, possibly later.
shortcut: the kept forecasts assume the same candles and the same TimesFM, delete the file after changing either.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.frozen_round import TrainingPaused  # noqa: E402
from tools.paths import BOT as ROOT, SHORT_TABLE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import append_csv  # noqa: E402
from state import durable_replace  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from train_all_strategies import assist, rt, tm  # noqa: E402
from train_entry_model import bc, xi  # noqa: E402

M1, M15, BATCH = 60_000, 900_000, 64
COLUMNS = ("tfm_15m_bps", "tfm_15m_width_bps")   # the table's last two columns; the model reads them by name
assert set(COLUMNS) <= set(ta.INPUTS)
Forecast = Optional[Dict[str, float]]


def series_for(t0: int, closes, bucket: int, context: int) -> List[float]:
    """The 15-minute closes up to the candle that closed at `bucket`, oldest first: at most `context`, without a gap.
    A 15-minute candle's close is the close of its last minute."""
    out, k = [], (bucket - M1 - t0) // M1
    while len(out) < context and 0 <= k < len(closes) and closes[k] == closes[k]:   # NaN: a missing minute ends it
        out.append(closes[k])
        k -= 15
    return out[::-1]


def read_cache(path: Path) -> Dict[Tuple[str, int], Forecast]:
    """The forecasts made so far; None for a quarter-hour that had too little history."""
    out: Dict[Tuple[str, int], Forecast] = {}
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            skipped = 0
            for row in csv.reader(fh):
                try:
                    sym, ts, close, lo, hi = row
                    out[(sym, int(ts))] = ({"close": float(close), "lo": float(lo), "hi": float(hi)} if close else None)
                except ValueError:
                    skipped += 1
            if skipped:
                print(f"{path}: rebuilding {skipped} damaged forecast cache record(s)", flush=True)
    return out


def forecast_checkpoint(cache_path: Path) -> None:
    if TrainingPaused.requested():
        if cache_path.exists():
            with cache_path.open("r+b") as durable:
                os.fsync(durable.fileno())
        raise TrainingPaused()


def make(cache, cache_path, sym, chunk, t0, closes, context, forecaster) -> None:
    """The forecasts of these quarter-hours of one coin, into the cache and its file."""
    ready = [(b, s) for b, s in ((b, series_for(t0, closes, b, context)) for b in chunk) if len(s) >= assist.MIN_CONTEXT]
    answers = forecaster.predict([s for _b, s in ready]) if ready else []
    got = {b: {"close": med, "lo": min(lo, med), "hi": max(hi, med)}   # as the bot stores it (ModelHub.refresh)
           for (b, _s), (med, lo, hi) in zip(ready, answers)}
    with append_csv(cache_path) as out:
        for b in chunk:
            cache[(sym, b)] = got.get(b)
            out.write(f"{sym},{b}," + (",".join(f"{got[b][k]:.10g}" for k in ("close", "lo", "hi")) if b in got else ",,") + "\n")


def forecast_all(table: Path, folder: Path, strategies: set, start_ms: int, context: int, cache_path: Path,
                 forecaster: Any = None) -> Dict[Tuple[str, int], Forecast]:
    """Every forecast the chosen trades need, made in batches and written to the cache file as they come."""
    wanted: Dict[str, set] = {}
    with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        when = next(rd).index("decision_ms")
        for index, row in enumerate(rd):
            if index % 65536 == 0:
                forecast_checkpoint(cache_path)
            ts = int(float(row[when]))
            if row[0] in strategies and ts >= start_ms and ts % M15:
                wanted.setdefault(row[1], set()).add(ts // M15 * M15)
    cache = read_cache(cache_path)
    todo = {sym: sorted(b for b in buckets if (sym, b) not in cache) for sym, buckets in wanted.items()}
    total, done, t = sum(map(len, todo.values())), 0, time.time()
    print(f"  {sum(map(len, wanted.values()))} kwartieren nodig, {total} nog te voorspellen.", flush=True)
    if not total:
        return cache
    if forecaster is None:
        forecaster = assist.TimesFM(assist.models_cfg(tm.settings())["timesfm"])
    for sym, buckets in todo.items():
        if not buckets:
            continue
        t0, closes = xi.minute_closes(folder, sym)
        for i in range(0, len(buckets), BATCH):
            forecast_checkpoint(cache_path)
            chunk = buckets[i:i + BATCH]
            make(cache, cache_path, sym, chunk, t0, closes, context, forecaster)
            done += len(chunk)
            if done == len(chunk) or done // BATCH % 50 == 0:
                left = (total - done) * (time.time() - t) / done / 3600
                print(f"  {sym}: {done} van {total} voorspeld; nog ongeveer {left:.1f} uur", flush=True)
    return cache


def write_table(table: Path, out: Path, folder: Path, cache: Dict[Tuple[str, int], Forecast], strategies: set) -> Tuple[int, int]:
    """The table again with the two TimesFM columns filled for the chosen strategies' trades where a forecast exists.
    Returns (trades, with a forecast)."""
    n = known = 0
    sym, t0, closes = "", 0, ()
    with gzip.open(table, "rt", encoding="utf-8", newline="") as src, gzip.open(out, "wt", encoding="utf-8", newline="") as dst:
        rd, w = csv.reader(src), csv.writer(dst)
        head = next(rd)
        keep = [j for j, name in enumerate(head) if name not in COLUMNS]   # a table that had them gets them anew
        when, side = head.index("decision_ms"), head.index("side")
        w.writerow([head[j] for j in keep] + list(COLUMNS))
        for row in rd:
            if row[1] != sym:   # the table holds one coin after the other: one coin's minutes in memory at a time
                sym = row[1]
                t0, closes = xi.minute_closes(folder, sym) if any(s == sym for s, _b in cache) else (0, ())
            ts = int(float(row[when]))
            fc = cache.get((sym, ts // M15 * M15)) if ts % M15 and row[0] in strategies else None
            k = (ts - M1 - t0) // M1
            ref = closes[k] if fc and 0 <= k < len(closes) else float("nan")
            cells = assist.forecast_inputs(float(row[side] or "nan"), ref, fc) if ref == ref else (float("nan"),) * 2
            n, known = n + 1, known + (cells[0] == cells[0])
            w.writerow([row[j] for j in keep] + [rt._cell(v) for v in cells])
    return n, known


def main(argv=None, forecaster: Any = None) -> int:
    ap = argparse.ArgumentParser(description="Add TimesFM's forecast to the rule test's table (read-only, heavy).")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--binance-dir", default=str(ROOT / "data" / "klines"), help="the folder with <SYMBOL>/1m/...zip, as the replay reads it")
    ap.add_argument("--strategies", default="breakout,accel", help="comma list: the trades that get a forecast, or alle")
    ap.add_argument("--from", dest="start", default="", metavar="YYYY-MM", help="only trades decided from this month on")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    a = ap.parse_args(argv)
    plain = sorted((f for f in Path(a.out_dir).glob("trades_*.csv.gz") if f.stat().st_size and not f.name.endswith(("_tfm.csv.gz", SHORT_TABLE))
                    and ta.whole(f)), key=lambda f: f.stat().st_mtime)   # not its own table, nor a half one
    table = ta.newest_table(Path(a.out_dir), a.table) if a.table else plain[-1] if plain else None
    if table is None:
        print(f"No trade table found in {a.out_dir}. Run \"Test strategies on Binance.bat\" first.", flush=True)
        return 1
    strategies = set(ta.STRATEGIES) if a.strategies.strip().lower() == "alle" else {s.strip() for s in a.strategies.split(",") if s.strip()}
    context = int(assist.models_cfg(tm.settings())["timesfm"].get("context", 256))
    out = table.with_name(table.name.removesuffix(".csv.gz") + "_tfm.csv.gz")
    print(f"TimesFM bij {table.name}: {', '.join(sorted(strategies))}. This can take hours. A stopped run can resume later.", flush=True)
    try:
        cache = forecast_all(table, Path(a.binance_dir), strategies, bc.month_ms(a.start) if a.start else 0, context,
                             Path(a.out_dir) / f"timesfm_cache_{context}.csv", forecaster)
    except KeyboardInterrupt:
        print("\n  Stopped. Forecasts are saved. Restart to resume.", flush=True)
        return 1
    forecast_checkpoint(Path(a.out_dir) / f"timesfm_cache_{context}.csv")
    whole = out.with_name(out.name + ".new")   # a stopped run never leaves half a table for the trainers
    n, known = write_table(table, whole, Path(a.binance_dir), cache, strategies)
    durable_replace(whole, out)
    print(f"  TimesFM forecasts are available for {known} of {n} trades.\n  New table: {out}", flush=True)
    print("  Run \"Train LightGBM on all strategies.bat\" to train on this table.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
