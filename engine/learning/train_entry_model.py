"""Train the LightGBM entry model: the chance that a setup the desk's own strategy proposes ends profitable
after fees, spread, slippage and funding. Read-only (public OKX candles, cached in data/candles), no key, no orders.

    .venv\\Scripts\\python.exe tools\\train_entry_model.py            # the markets of the latest backtest, 60 days
    .venv\\Scripts\\python.exe tools\\train_entry_model.py --binance 2020-01    # years of downloaded Binance candles

Target: every signal of the bot's strategy (backtest.signals, the bot's min_score and cost penalty) is replayed on
its own with the bot's real exit rules (backtest.replay: next bar's open, stop, trailing, costs, funding). Label 1
when the trade's net result after costs is above zero.
Time split: the first 60% of the period trains (only trades that also CLOSED before the split, so no label leaks
from the test period), the last 40% is held out. Inside training, the last 20% stops the boosting early.
Features: assist.FEATURES (returns, relative volume, volatility, range position, side, the strategy's score,
announcements, hour and weekday). With --binance also buy pressure from the candle files, BTC's move, funding, open
interest, long/short ratio and US day series (tools/extra_inputs.py); on OKX candles those stay unknown.
The model never learns from what the bot does not have live (assist.NOT_LIVE): those columns are hidden from it, and
the model metadata records them as hidden_inputs.
Writes models/lightgbm_entry.txt and models/lightgbm_entry.json (dates, features, parameters, held-out results). A model
already there is first copied, with its .json, to a name with its own date.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from state import atomic_output, atomic_write  # noqa: E402
import backtest as bt  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import holdout  # noqa: E402
import train_report  # noqa: E402
import assist  # noqa: E402
from download_binance import SYMBOLS  # noqa: E402
from analyst import AnalystConfig  # noqa: E402
from config import DEFAULTS, EXIT_KEYS, EXIT_RULES, apply_env, load_settings  # noqa: E402
from scanner_analyst import AccelConfig  # noqa: E402

M1 = 60_000
# Training's score cut after the
# cost penalty, Live's rule since B228 (bot.LIVE_MIN_SCORE; tests/test_b293_cut.py holds the two equal). Training only:
# config.DEFAULTS and settings.json keep theirs, so Live and Demo never move with it. OLD_MIN_SCORE: the cut before.
TRAIN_MIN_SCORE, OLD_MIN_SCORE = 0.30, 0.60
SPLIT, VALID = 0.6, 0.2
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 40,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "seed": 7, "deterministic": True, "num_threads": 3, "verbose": -1}


def settings(rule: str = "") -> Dict[str, Any]:
    """settings.json (or the defaults) with one exit rule (default: Live's in settings.json), which labels the trades."""
    from frozen_round import settings_file   # a frozen round reads the bot folder's settings, never a copy
    path = settings_file(ROOT)
    base = load_settings(path, use_env=False) if path.exists() else DEFAULTS
    if rule:
        base = {**base, "exit_rule": {**(base.get("exit_rule") or {}), "live": rule}}
    s = apply_env(base, "live")
    return {**s, "analyst": {**s["analyst"], "min_score": TRAIN_MIN_SCORE}}   # Training's own cut, Live's rule


def load_market_candles(markets: List[str], days: int) -> Dict[str, List[Dict[str, Any]]]:
    """Cached candles when present (data/candles), else fetched from OKX's public history (a few minutes each)."""
    cache = ROOT / "data" / "candles"
    out, get = {}, None
    for m in markets:
        f = cache / f"{m}_1m.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))
            out[m] = [b for b in c if b["ts"] >= c[-1]["ts"] - days * 86_400_000]
            continue
        if get is None:
            from okx_client import OkxClient
            client = OkxClient(env="live", read_only=True)   # public market data only
            get = lambda path, p: client.get(path, p)  # noqa: E731
        print(f"  fetching candles for {m} ...", flush=True)
        out[m] = bt.load_candles(get, m, days, cache)
    return out


def default_markets(n: int = 8) -> List[str]:
    runs = sorted((ROOT / "logs" / "backtest").glob("backtest_*.json"), key=lambda f: f.stat().st_mtime)
    for f in reversed(runs):
        ms = json.loads(f.read_text(encoding="utf-8")).get("markets") or []
        if len(ms) >= n:
            return ms
    from okx_client import OkxClient
    client = OkxClient(env="live", read_only=True)
    return bt.busiest_markets(lambda path, p: client.get(path, p), n)


H1 = 3_600_000
DUE_TOL = 1_000   # Binance stamps a settlement a few ms after its hour: within a second of a missing one, unknown


def _unknown(times, hours, entry_ms: int, exit_ms: int, i: int, j: int) -> bool:
    """A settlement the file's own funding_interval_hours expected in (entry, exit] has no row, or a row involved
    states no interval. A row's hours are the interval to the next settlement.
    The settlement row k stated is missing when the next row comes over half the finer stated grid after it;
    after that first slot, unsure of the cadence, the finer grid's slots are missing too."""
    for k in range(i - 1, j):
        a, ha = times[k], hours[k]
        if not ha > 0:
            return True
        if k + 1 == len(times):   # past the last row: the next one is due one stated interval later
            return exit_ms + DUE_TOL >= a + ha * H1
        b, hb = times[k + 1], hours[k + 1]
        step = min(ha, hb) * H1 if hb > 0 else ha * H1
        first = a + ha * H1
        if b - first > step / 2:
            slot = first if entry_ms - DUE_TOL < first else first + ((entry_ms - DUE_TOL - first) // step + 1) * step
            if slot < b - step / 2 and slot <= exit_ms + DUE_TOL:
                return True
    return False


def paid_funding(rows: tuple | None, side: str, entry_ms: int, exit_ms: int) -> float | None:
    """The funding a trade paid, in bps of its size (+ paid, - received), from its coin's own settlements in
    (entry, exit] (extra_inputs.funding: times, rates in bps, stated interval hours); a long pays a positive rate, a
    short receives it. None when the file does not cover the trade, a due settlement is missing or its rate is
    damaged (NaN): the flat funding_bps_8h is used then. Rows without stated hours keep the old last-gap coverage."""
    times, rates, *hours = rows or ((), ())
    if len(times) < 2 or entry_ms < times[0] or (not hours and exit_ms > times[-1] + (times[-1] - times[-2])):
        return None
    i, j = bisect.bisect_right(times, entry_ms), bisect.bisect_right(times, exit_ms)
    got = rates[i:j]
    if any(r != r for r in got) or (hours and _unknown(times, hours[0], entry_ms, exit_ms, i, j)):
        return None
    return sum(got) * (1 if side == "long" else -1)


def replay_signal(c1, c5, sg: Dict[str, Any], s: Dict[str, Any], cost_bps: float, funding_bps_8h: float, far=None,
                  funding_rows: tuple | None = None, known=None, *, incomplete_ok=False, capture_plan=False, hourly=None, native_results=None,
                  made=None) -> tuple:
    """(the replayed trade, the funding it paid from the file or None): backtest.replay with the bot's exit rule,
    then B82: its own hours' funding in place of the flat rate the replay charged, where the file covers it.
    known: B277, funding and open interest at a minute, for those four strategies' own exits. made: backtest.replay_signals's."""
    detail = {"capture_plan": capture_plan} if capture_plan else {}
    if hourly is not None:
        detail["hourly"] = hourly
    if native_results is not None:
        detail["native_results"] = native_results
    t = bt.replay(c1, c5, sg, s["risk"], cost_bps, funding_bps_8h,
                  far=far, known=known, **({"made": made} if made else {}), **detail)
    if t is None:   # no own exit, so no engine-exit fallback
        return None, None
    if incomplete_ok and not complete_outcome(t):
        return t, None    # the outcome builder records the refused row with its coin and variant
    paid = paid_funding(funding_rows, t["side"], t["entry_ts"], t["exit_ts"])
    if paid is not None:
        flat = funding_bps_8h * (t["exit_ts"] - t["entry_ts"]) / 3_600_000 / 8
        t["net_bps"] = round(t["net_bps"] + flat - paid, 2)
    return t, paid


def complete_outcome(trade) -> bool:
    """Can an outcome row be priced and stored without guessing its direction, exit, time or labels?"""
    if not isinstance(trade, dict) or trade.get("side") not in ("long", "short") or not trade.get("reason"):
        return False
    values = (trade.get(name) for name in ("entry_ts", "exit_ts", "net_bps", *bt.OUTCOME))
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)


def label_end(trade) -> int:
    # Replay timestamps name candle opens. Its outcome includes the OHLC of the actual exit candle.
    return int(trade["exit_ts"]) + M1


def funding_said(rows: List[Dict[str, Any]]) -> str:
    """Which funding the rows paid, for the progress line."""
    n = sum(r.get("funding") == "file" for r in rows)
    return f"funding: {n} from the file, {len(rows) - n} flat"


def build_dataset(candles: Dict[str, List[Dict[str, Any]]], s: Dict[str, Any], cost_bps: float,
                  funding_bps_8h: float, far: Dict[str, Any] | None = None, span: tuple | None = None,
                  extra=None, funding_rows: tuple | None = None, only: list | None = None, sigs: list | None = None,
                  c5: list | None = None, known=None) -> List[Dict[str, Any]]:
    """One row per strategy signal: features at the decision candle and the replayed trade's result.
    far: per market its 4H/1D history for the older bottoms/tops (bt._exit_plan). span: keep only signals decided
    in [from, to) ms; the candles around it are warm-up and room for the trade to finish.
    extra(decision_ms) -> the assist.EXTRA values of that moment (extra_inputs.lookup).
    funding_rows: B82, the coin's funding settlements (extra_inputs.funding); each row says which funding it paid
    ("funding": "file", or "flat" at funding_bps_8h where the file is missing or does not cover the trade).
    only: B140a, the spans [from, to) of decision times whose signals are looked at (backtest.signals); the rest of the
    candles still warm up and finish the trades, so these rows are the same as without it.
    sigs, c5: B140d, the one market's signals and 5m candles made already (backtest.signals_each), not made again."""
    an_fields = AnalystConfig.__dataclass_fields__
    an = AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in an_fields})
    strategies = tuple(s["analyst"].get("strategies") or ("breakout",))
    rows = []
    for m, c1 in candles.items():
        c5 = bt.to_5m(c1) if c5 is None else c5
        hourly = None
        found = bt.signals(c1, an, AccelConfig(), an.min_score, cost_bps, m, strategies, only=only) if sigs is None else sigs
        for sg, made in zip(found, bt.replay_signals(c1, c5, found, s["risk"], cost_bps, funding_bps_8h, (far or {}).get(m))):
            i = sg["i"]
            if span and not span[0] <= c1[i]["ts"] + M1 < span[1]:
                continue
            x = assist.features(c1[max(0, i - assist.HISTORY + 1):i + 1], sg["action"], sg["raw"],
                                extra(c1[i]["ts"] + M1) if extra else None)
            if x is None:
                continue
            native = sg.get("strategy") in bt.b275_strategies.NAMES
            if native and hourly is None:
                hourly = bt.b275_strategies.replay_hours(c1)
            detail = {"hourly": hourly} if native else {"made": made} if made else {}
            t, paid = replay_signal(c1, c5, sg, s, cost_bps, funding_bps_8h, (far or {}).get(m), funding_rows, known,
                                    **detail)
            if t is None or not holdout.label_allowed(c1[i]["ts"] + M1, label_end(t)):
                continue
            rows.append({"inst_id": m, "i": i, "decision_ms": c1[i]["ts"] + M1, "exit_ts": t["exit_ts"], "x": x,
                         "label_end_ms": label_end(t),
                         "y": int(t["net_bps"] > 0), "net_bps": t["net_bps"], "signal": sg,
                         "funding": "flat" if paid is None else "file", "reason": t.get("reason"),
                         **{k: t[k] for k in bt.OUTCOME}})   # how the trade went, for the rule test's table
    return sorted(rows, key=lambda r: r["decision_ms"])


DAY = 86_400_000
YEAR, WARM, TAIL = 365 * DAY, 10 * DAY, 14 * DAY   # sr_lookback reads 7 days back; a replay runs 14 days at most (bt.HORIZONS)


def far_levels(folder: Path, symbol: str, through_ms: int = 10 ** 15) -> Dict[str, Any]:
    """A coin's whole 4H and 1D history as (start times, risk.swing_levels rows), for the older bottoms and tops, and
    BTC's 4H beside it (residual_btc).
    shortcut: Binance's day candle starts at 00:00 UTC, OKX's "1D" at 16:00 UTC, so a daily swing low can sit one
    candle off; build the days from the 1h files with that offset if it ever matters."""
    out = {}
    for bar, coin, interval in (("4H", symbol, "4h"), ("1D", symbol, "1d"), ("BTC", "BTCUSDT", "4h")):
        if bar == "BTC" and (symbol == coin or not out):
            continue
        rows = [[b["ts"], b["o"], b["h"], b["l"], b["c"]] for b in bc.load(folder, coin, interval, 0, through_ms)]
        if rows:
            out[bar] = ([r[0] for r in rows], rows)
    return out


def binance_markets(folder: Path, symbols: str) -> List[str]:
    """The coins to read from a Binance folder: a comma list, alle for every coin there, nothing for the bot's own.
    A whole copy of the site holds hundreds of coins, hence the bot's own as the default."""
    have = sorted(d.name for d in folder.glob("*") if (d / "1m").is_dir())
    if symbols.strip().lower() == "alle":
        return have
    return [x.strip().upper() for x in symbols.split(",") if x.strip()] or [x for x in SYMBOLS if x in have] or have


def year_spans(folder: Path, sym: str, start_ms: int) -> List[tuple]:
    """Binance_years' periods (from, to) of one coin, without reading a candle."""
    fs = bc.files(folder, sym, "1m")
    if not fs:
        return []
    first, end = max(start_ms, fs[0][0]), fs[-1][0] + bc.MONTH_MS
    return [(lo, min(lo + YEAR, end)) for lo in range(first, end, YEAR)]


def sources(folder: Path, sym: str, data: Path | None, shared: Dict[str, Any] | None = None) -> Dict[str, Any] | None:
    """The extra sources binance_years gives one coin (None without a data folder). shared: BTC's closes and the
    day series, loaded once (shared_sources)."""
    if data is None:
        return None
    src = {**(shared if shared is not None else shared_sources(folder, data)), "funding": xi.funding(data, sym),
           "metrics": xi.metrics(data, sym)}
    print(f"  {sym}: read {len(src['funding'][0])} funding rows and {len(src['metrics'][0])} open interest rows", flush=True)
    return src


def shared_sources(folder: Path, data: Path) -> Dict[str, Any]:
    print("  Loading Bitcoin prices and daily market series ...", flush=True)
    shared = {"btc": xi.minute_closes(folder), "macro": xi.macro(data)}
    print("  Daily series (S&P 500, VIX, dollar, Fear & Greed): " + (", ".join(f"{k} {len(v[0])} days" for k, v in shared["macro"].items())
                                                     or f"no files in {Path(data) / 'macro'}"), flush=True)
    return shared


def binance_years(folder: Path, symbols: List[str], start_ms: int, data: Path | None = None):
    """The downloaded Binance 1m files, one coin and one year at a time so that years of candles never sit in memory
    together. Yields (coin, its candles with warm-up before and room to finish after, its 4H/1D history, the extra
    sources or None, (from, to) of the year itself). data: the folder with fundingRate, metrics and macro
    (extra_inputs); without it those model inputs stay unknown."""
    shared = shared_sources(folder, data) if data is not None else {}
    for sym in symbols:
        spans = year_spans(folder, sym, start_ms)
        if not spans:
            print(f"  {sym}: skipped, no one-minute candles in {folder}.", flush=True)
            continue
        far = far_levels(folder, sym)
        if not far:
            print(f"  {sym}: no 4h or daily candles, so older swing levels are unavailable", flush=True)
        src = sources(folder, sym, data, shared)
        for lo, hi in spans:
            c1 = bc.load(folder, sym, "1m", lo - WARM, hi + TAIL)
            if len(c1) > bt.WINDOW + 2:
                yield sym, c1, far, src, (lo, hi)
            del c1


def binance_rows(folder: Path, symbols: List[str], start_ms: int, s: Dict[str, Any], cost_bps: float,
                 funding_bps_8h: float, data: Path | None = None) -> List[Dict[str, Any]]:
    """build_dataset over the downloaded Binance 1m files (binance_years), oldest decision first."""
    rows: List[Dict[str, Any]] = []
    for sym, c1, far, src, span in binance_years(folder, symbols, start_ms, data):
        t = time.time()
        got = build_dataset({sym: c1}, s, cost_bps, funding_bps_8h, far={sym: far}, span=span,
                            extra=(lambda ts, src=src: xi.lookup(src, ts)) if src else None,
                            funding_rows=(src or {}).get("funding"))
        del c1   # before the next year is read
        rows += got
        print(f"  {sym} from {time.strftime('%Y-%m', time.gmtime(span[0] / 1000))}: {len(got)} signals in "
              f"{time.time() - t:.0f}s ({funding_said(got)})", flush=True)
    return sorted(rows, key=lambda r: r["decision_ms"])


def auc(y: List[int], p: List[float]) -> float | None:
    """Chance that a random profitable trade scores above a random losing one (0.5 = no skill)."""
    pos = sum(y)
    neg = len(y) - pos
    if not pos or not neg:
        return None
    ranks, order = [0.0] * len(p), sorted(range(len(p)), key=lambda k: p[k])
    k = 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and p[order[j + 1]] == p[order[k]]:
            j += 1
        for t in range(k, j + 1):
            ranks[order[t]] = (k + j) / 2 + 1
        k = j + 1
    return round((sum(r for r, yy in zip(ranks, y) if yy) - pos * (pos + 1) / 2) / (pos * neg), 4)


def logloss(y: List[int], p: List[float]) -> float:
    eps = 1e-6
    return round(-sum(yy * math.log(max(pp, eps)) + (1 - yy) * math.log(max(1 - pp, eps)) for yy, pp in zip(y, p))
                 / len(y), 4)


def held_out_report(rows: List[Dict[str, Any]], p: List[float], base_rate: float) -> Dict[str, Any]:
    y = [r["y"] for r in rows]
    third = sorted(range(len(p)), key=lambda k: p[k])
    lo, hi = third[:len(p) // 3], third[-(len(p) // 3):]
    avg = lambda ks: round(sum(rows[k]["net_bps"] for k in ks) / len(ks), 1) if ks else None  # noqa: E731
    # per side: a model that only learned "shorts won in this period" shows skill overall but none within a side
    by_side = {}
    for name, sign in (("LONG", 1.0), ("SHORT", -1.0)):
        ks = [k for k, r in enumerate(rows) if r["x"][0] == sign]
        if ks:
            by_side[name] = {"n": len(ks), "profitable_share": round(sum(y[k] for k in ks) / len(ks), 3),
                             "avg_net_bps": avg(ks), "auc_within_side": auc([y[k] for k in ks], [p[k] for k in ks])}
    return {"n": len(rows), "profitable_share": round(sum(y) / len(y), 3), "auc": auc(y, p),
            "logloss_model": logloss(y, p), "logloss_base_rate": logloss(y, [base_rate] * len(y)),
            "avg_net_bps_all": avg(list(range(len(p)))), "avg_net_bps_lowest_third": avg(lo),
            "avg_net_bps_highest_third": avg(hi), "share_p_ge_50pct": round(sum(x >= 0.5 for x in p) / len(p), 3),
            "by_side": by_side}


def train(rows: List[Dict[str, Any]], t0: int, t1: int) -> tuple:
    import lightgbm as lgb
    import numpy as np
    cut = t0 + int((t1 - t0) * SPLIT)
    vcut = t0 + int((cut - t0) * (1 - VALID))
    fit = [r for r in rows if holdout.label_before(r["decision_ms"], label_end(r), vcut)]
    val = [r for r in rows if vcut <= r["decision_ms"] and holdout.label_before(r["decision_ms"], label_end(r), cut)]
    test = [r for r in rows if r["decision_ms"] >= cut]
    hide = [assist.FEATURES.index(f) for f in assist.NOT_LIVE]

    def X(rs):   # what the bot does not have live is "unknown" to the model, as in train_all_strategies
        m = np.asarray([r["x"] for r in rs], dtype=float).reshape(len(rs), len(assist.FEATURES))
        m[:, hide] = np.nan
        return m

    Y = lambda rs: np.asarray([r["y"] for r in rs], dtype=float)  # noqa: E731
    dfit = lgb.Dataset(X(fit), Y(fit), feature_name=list(assist.FEATURES))
    dval = lgb.Dataset(X(val), Y(val), reference=dfit)
    booster = lgb.train(PARAMS, dfit, num_boost_round=600, valid_sets=[dval],
                        callbacks=[lgb.early_stopping(40, verbose=False)])
    base = sum(r["y"] for r in fit) / len(fit)
    p_val = booster.predict(X(val)).tolist()
    p_test = booster.predict(X(test)).tolist()
    meta = {"split_ms": cut, "valid_from_ms": vcut, "n_fit": len(fit), "n_valid": len(val), "n_test": len(test),
            "best_iteration": booster.best_iteration, "base_rate_fit": round(base, 4),
            "hidden_inputs": list(assist.NOT_LIVE),
            "validation": held_out_report(val, p_val, base), "held_out": held_out_report(test, p_test, base),
            "importance_gain": {f: round(float(g), 1) for f, g in
                                zip(assist.FEATURES, booster.feature_importance("gain"))}}
    return booster, meta, test, p_test


def keep_old(out: Path) -> None:
    """The model in place and its .json stay as a copy with the model's date in the name (B15 does the same for the
    model over all strategies). A copy, so the file the bot reads is there until the new one is written over it."""
    if not out.exists():
        return
    stamp = time.strftime("%Y%m%d-%H%M", time.localtime(out.stat().st_mtime))
    for old in (out, out.with_suffix(".json")):
        if old.exists():
            with atomic_output(old.with_name(f"{old.stem}_{stamp}{old.suffix}")) as draft:
                shutil.copy2(old, draft)
    print(f"  The previous model is kept as {out.stem}_{stamp}{out.suffix}", flush=True)


def train_rule(rule: str, candles: Dict[str, List[Dict[str, Any]]], markets: List[str], cost: float,
               a: argparse.Namespace, out: Path, source=None) -> Dict[str, Any]:
    """Label every signal with one exit rule, train, and write the model and its .json next to it.
    source(settings) -> rows replaces the OKX candles (binance_rows over the downloaded files)."""
    s = settings(rule)
    print(f"\n[{s['risk']['exit_rule']}] replaying signals for {len(markets)} markets ...", flush=True)
    t = time.time()
    if source:
        rows = source(s)
    else:
        t0 = min(c[0]["ts"] for c in candles.values())
        t1 = max(c[-1]["ts"] for c in candles.values())
        rows = build_dataset(candles, s, cost, a.funding_bps_8h)
    print(f"  {len(rows)} signals in {time.time() - t:.0f}s", flush=True)
    found = len(rows)
    rows = [r for r in rows if holdout.label_allowed(r["decision_ms"], label_end(r))]
    if len(rows) < found:
        print(f"  {found - len(rows)} signals without a finished label, not used", flush=True)
    if source:
        if not rows:
            raise ValueError("no signals found in the Binance data")
        t0, t1 = rows[0]["decision_ms"], rows[-1]["decision_ms"]
    booster, meta, test, p_test = train(rows, t0, t1)
    iso = lambda ms: time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ms / 1000))  # noqa: E731
    meta = {"model": "LightGBM binary: chance a strategy signal ends profitable after costs and funding",
            "trained_at": iso(time.time() * 1000), "features": list(assist.FEATURES), "params": PARAMS,
            "source": "Binance USDT futures candles (data.binance.vision)" if source else "OKX candles",
            "markets": markets, "days": round((t1 - t0) / DAY) if source else a.days, "period": {"from": iso(t0), "to": iso(t1)},
            "train": {"from": iso(t0), "to": iso(meta["split_ms"])}, "test": {"from": iso(meta["split_ms"]), "to": iso(t1)},
            "cost_bps_round_trip": cost, "funding_bps_8h": a.funding_bps_8h,
            "strategies": list(s["analyst"].get("strategies") or ["breakout"]), "min_score": s["analyst"]["min_score"],
            "exit_rules": {k: s["risk"].get(k) for k in EXIT_KEYS},
            **meta}
    out.parent.mkdir(parents=True, exist_ok=True)
    keep_old(out)   # if the copy fails, nothing is written over
    with atomic_output(out) as draft:
        booster.save_model(str(draft), num_iteration=booster.best_iteration)
    atomic_write(out.with_suffix(".json"), json.dumps(meta, indent=1))
    h = meta["held_out"]
    print(f"  Training {meta['train']['from']} -> {meta['train']['to']} ({meta['n_fit']} + {meta['n_valid']} signals), "
          f"test {meta['test']['from']} -> {meta['test']['to']} ({h['n']} signals)")
    print(f"  Test: AUC {h['auc']} (0.5 = chance), profitable {h['profitable_share']:.0%}, "
          f"average net {h['avg_net_bps_all']} bps; lowest third {h['avg_net_bps_lowest_third']}, "
          f"highest third {h['avg_net_bps_highest_third']} bps")
    for side, v in h["by_side"].items():   # skill inside one direction: not just "shorts won in this period"
        print(f"    {side}: {v['n']} signals, profitable {v['profitable_share']:.0%}, AUC for this direction "
              f"{v['auc_within_side']}")
    print(f"  Saved: {out}", flush=True)
    name = s["risk"]["exit_rule"]
    # dated, so an earlier run's report stays to compare with (for example before and after new model inputs)
    rep = (out.with_name(f"{out.stem}_rapport.txt") if a.out
           else ROOT / "logs" / "training" / f"rapport_{name}_{time.strftime('%Y%m%d-%H%M')}.txt")
    try:   # the model is saved; a report that fails must not undo hours of training
        rep.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(rep, train_report.build(name, meta, rows, test, p_test))
        print(f"  Rapport in gewone taal: {rep}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  Report failed ({type(e).__name__}: {e}). The model was saved.", flush=True)
    return h


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train the LightGBM entry model on replayed desk trades (read-only).")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--markets", default="", help="comma list of instIds (default: the latest backtest's markets)")
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--funding-bps-8h", type=float, default=1.0)
    ap.add_argument("--rule", choices=(*EXIT_RULES, "alle"), default="",
                    help="the exit rule that labels the trades, or alle: one model per rule. Each is written to "
                         "models/lightgbm_entry_<rule>.txt, which the bot loads for that rule (default: Live's rule "
                         "in settings.json)")
    ap.add_argument("--out", default="", help="write one model here instead (Setup's shared fallback model)")
    ap.add_argument("--binance", default="", metavar="YYYY-MM",
                    help="train on the candle files of tools/download_binance.py from this month on, instead of OKX's "
                         "last --days: years of history, one coin and one year at a time")
    ap.add_argument("--binance-dir", default=str(ROOT / "data" / "binance" / "um"),
                    help="the folder with <SYMBOL>/<interval>/<SYMBOL>-<interval>-YYYY-MM.zip: the downloader's "
                         "data/binance/um, or the klines folder of a copy of the site (data/futures/um/monthly/klines)")
    ap.add_argument("--extra-dir", default=str(ROOT / "data"),
                    help="with --binance: the folder that holds fundingRate/, metrics/ and macro/ (tools/extra_inputs.py); "
                         "whatever is missing there stays unknown to the model")
    ap.add_argument("--symbols", default="", help="with --binance: comma list of coins, or alle for every coin in the "
                                                  "folder (default: the bot's coins that are in the folder)")
    a = ap.parse_args(argv)
    rules = list(EXIT_RULES) if a.rule == "alle" else [a.rule or settings()["risk"]["exit_rule"]]
    if a.out and len(rules) > 1:
        ap.error("--out takes one rule")
    cost = 2 * (a.fee_bps + a.slip_bps)
    candles, source = {}, None
    if a.binance:
        folder = Path(a.binance_dir)
        markets = binance_markets(folder, a.symbols)
        if not markets:
            ap.error(f"no markets with 1-minute candles in {folder}. Expected subfolders such as BTCUSDT\\1m")
        source = lambda s: binance_rows(folder, markets, bc.month_ms(a.binance), s, cost, a.funding_bps_8h,  # noqa: E731
                                        Path(a.extra_dir))
    else:
        markets = [x.strip() for x in a.markets.split(",") if x.strip()] or default_markets()
        candles = load_market_candles(markets, a.days)
    model_file = assist.models_cfg(settings())["lightgbm"]["model_file"]
    done, failed = {}, []
    for rule in rules:
        out = Path(a.out) if a.out else assist.model_path(model_file, rule)
        try:
            done[rule] = train_rule(rule, candles, markets, cost, a, out, source)
        except Exception as e:  # noqa: BLE001  one rule failing keeps the others (and the old model of this one)
            failed.append(rule)
            print(f"  [{rule}] failed, keeping the previous model: {type(e).__name__}: {e}", flush=True)
    if len(rules) > 1:
        print("\nSummary (test weeks):")
        for rule, h in done.items():
            print(f"  {rule:8} AUC {h['auc']}  lowest third {h['avg_net_bps_lowest_third']} bps, "
                  f"highest third {h['avg_net_bps_highest_third']} bps")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
