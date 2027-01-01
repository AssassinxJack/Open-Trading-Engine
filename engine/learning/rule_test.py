"""Many strategies and many simple rules side by side on years of downloaded Binance candles. Read-only: no key, no
orders, no internet.

    .venv\\Scripts\\python.exe tools\\rule_test.py --binance-dir data\\klines        replay, keep every trade, report
    .venv\\Scripts\\python.exe tools\\rule_test.py --table logs\\training\\trades_....csv.gz    report again, no replay

Step 1 (hours): every signal of every strategy in --strategies is replayed exactly as the trainer replays the bot's
(train_entry_model.build_dataset: the bot's entry, its exit rule, costs and funding). One strategy at a time, because
backtest.signals keeps only the best signal per candle: together they would hide each other. Every trade goes into
one table, logs/training/trades_<rule>_<date>.csv.gz, with what was known at the decision (assist.FEATURES) and
BTC's move over the last 4 and 24 hours. --workers replays that many coins at the same time.
Step 2 (seconds): every rule in RULES is a yes/no question about what was known at the decision. Each strategy with
each rule is counted in the first 60% of the months and in the last 40%, and per year. A rule tells something only
when it is positive after costs in both parts on enough trades; with this many combinations some pass by luck.
A new rule needs step 2 only: add it to RULES and run with --table.
Point in time: a coin is replayed only from the day Binance listed it to the day it delisted it
(binance_candles.window). The report says per month how many coins had trades, beside the number of perpetuals Binance
had then. the round downloads every USDT perpetual in Binance's archive, also the delisted ones, so each month
holds the coins Binance listed then; a trade still open at a delisting settles at the last real price ("delisted").
Not replayed: snapback and bounce (exits of their own, not in tools/backtest.py); the paper lab runs them live.
Costs: net_bps keeps the fixed fee and slippage. Beside it, net_sim_bps and limit1_bps/limit5_bps hold the same
trade under the simulated costs of tools/fill_sim.py (market order, and a limit order of 1 or 5 minutes; empty: not
filled), calibrated from the bot's logs at the start of the replay. The report shows them side by side per strategy.
--costs sim judges the rules on net_sim_bps instead; the default is fixed.
Resume: a replay that was stopped goes on where it was. Each coin's part is written whole or not at
all (as .new, then renamed) into --out-dir/replay_parts/<key>/, with the calibration the replay uses; a later run
under the same key (replay_key: the code, the newest candle month and this run's choices) replays only the coins still
missing, and the joined table is byte for byte the one an uninterrupted run makes. Another key starts from zero and
deletes the old parts; the parts go once the table is joined. A finished table keeps its key next to it (.key), and a
replay asked for again under that key uses that table instead of hours of the same work. The table itself is written
as .new and renamed when whole, so a stopped replay never leaves half a table for the trainers to find.
"""
from __future__ import annotations

import argparse
import calendar
import contextlib
import csv
import functools
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import zlib
from array import array
from bisect import bisect_left
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT, SHORT_TABLE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import fill_sim as fs  # noqa: E402
import holdout  # noqa: E402
import news  # noqa: E402
import replay_store as rs  # noqa: E402
import train_entry_model as tm  # noqa: E402
from config import EXIT_RULES  # noqa: E402
from tools.frozen_round import TrainingPaused  # noqa: E402
from state import atomic_write, durable_replace  # noqa: E402
from train_entry_model import assist, bc, xi  # noqa: E402

M1, DAY, NAN = 60_000, 86_400_000, float("nan")
STRATEGIES = ("breakout", "accel", "trend_long", "trend_short", "ema5",
              "squeeze", "funding_div", "meanrev_trend", "mtf_momentum", "ema", *tm.bt.model_entries.NAMES)
CONTEXT = {"btc_4h_pct": 240, "btc_24h_pct": 1440}   # BTC's move over these minutes up to the decision, in the trade's direction
# candidate inputs, known before the decision; the two premiums in the trade's direction, DVOL as it is
# and the order book: bid/ask imbalance within 0.2% (who leans on the next ticks) and within 1% (the wider
# wall), in the trade's direction: above 0 more depth on the side that pushes the trade's way
# BTC's move over 30 days (B25, from U13: breakout and accel fare better with it than against it), apart from CONTEXT
# because the one model's inputs follow CONTEXT. BTC's closes are loaded once for the whole history
# (train_entry_model.binance_years), so 30 days back also reaches into the year before a year's part.
TREND = {"btc_30d_pct": 30 * 1440}
# USDT and USDC in circulation over 7 days, and the share of Bybit's accounts long minus a half; both as they
# are (not in the trade's direction): the report judges every column per side
CANDIDATES = ("premium_bps", "cb_premium_bps", "dvol", "book_imb_02", "book_imb_1", "stable_7d_pct", "by_long")
# Coinalyze over Binance, Bybit and OKX, the day before (extra_inputs.coinalyze_values): open interest over a day
# as it is, funding in the trade's direction (as funding_bps), and the liquidations of the other side minus those of
# the trade's side, in percent of the open interest (above 0: the other side was squeezed).
# Live does not read them: training and report columns only.
COINALYZE = ("cz_oi_1d_pct", "cz_funding_bps", "cz_liq_net_pct")
# the US spot ETF flows of BTC and of ETH, the newest day out (extra_inputs.etf_values), in US$ millions in
# the trade's direction. Live does not read them: training and report columns only.
ETF = ("etf_btc_flow_musd", "etf_eth_flow_musd")
# BTC options on Deribit, the newest hourly snapshot before the decision (extra_inputs.options_values), with
# missing values before the start of collection. Training and report columns only.
OPTIONS = ("opt_put_call_oi", "opt_atm_iv", "opt_skew_iv")
# Coin Metrics, the day before (extra_inputs.onchain_values): BTC's and ETH's net flow out of exchanges as a
# share of the day's flows, in the trade's direction (coins leaving exchanges is with a long), and BTC's active
# addresses against a week before, as it is. Training and report columns only.
ONCHAIN = ("oc_btc_exch_out_share", "oc_eth_exch_out_share", "oc_btc_active_7d_pct")
# Whale Alert: net US$ to exchanges over the last 1, 6 and 24 hours, the trade's coin and
# BTC, over the coin's typical size (extra_inputs.whale_values), in the trade's direction: coins going to exchanges
# count against a long. Training and report columns only.
WHALES = ("whale_coin_1h", "whale_coin_6h", "whale_coin_24h", "whale_btc_1h", "whale_btc_6h", "whale_btc_24h")
# news per hour (GDELT, the analyst's stream; tools/news.py), as they are. Training and report columns only.
NEWS = news.COLUMNS
# CoinPaprika's BTC dominance, the print fetched that day (extra_inputs.btc_dominance_values), as it is.
# Research and the ablation only. Not a model input until a fair test supports it and the owner says so.
BTC_DOM = ("btc_dom_pct",)
# M2 money supply, year on year in percent as known at the decision (extra_inputs.m2_values): the US, the euro area and
# Japan each in its own money, and the three added up in US$ at month-average rates. As they are. B406: US M2 year on
# year is a champion input (input_registry). The other three stay table columns.
M2 = ("m2_us_yoy_pct", "m2_ea_yoy_pct", "m2_jp_yoy_pct", "m2_global_usd_yoy_pct")
# how wild BTC is against its own normal (btc_wild, below): a size, not in the trade's direction
HOUR, WILD_NEW, WILD_OLD = 3_600_000, 24, 720   # hours: the last day against the 30 days before it
WILD_AT = 1.5      # the two rules' cut, a first guess: the bot has no threshold
# Last come the columns that tell how the trade went (backtest.OUTCOME): the furthest the price ran against it and
# with it, when, and how long it was held. They are results, like net_bps: a rule or a model must never ask for them.
# so are the coin's moves after the decision, in bps towards the trade, for the situation map's horizons.
FORWARD = rs.FORWARD   # {"fwd_5m_bps": 5, "fwd_1h_bps": 60, "fwd_1d_bps": 1440}
ahead = rs.ahead
_BASE_COLUMNS = ("strategy", "symbol", "decision_ms", "net_bps", *assist.FEATURES, *CONTEXT, *TREND, *CANDIDATES, "btc_wild",
           *assist.RATES, *COINALYZE, *ETF, *OPTIONS, *ONCHAIN, *WHALES, *NEWS, *BTC_DOM, *M2, *fs.COLUMNS, *FORWARD,
           *tm.bt.OUTCOME, "label_end_ms")
from engine.market.input_registry import table_names as _registry_columns  # noqa: E402  B406: a new registry input joins the table
COLUMNS = (*_BASE_COLUMNS, *[name for name in _registry_columns() if name not in _BASE_COLUMNS])
PARTS = "replay_parts"   # in --out-dir, one folder per replay key (auto_train.replay_progress reads it too)
PLUS_BPS = 50      # the report counts the losers that stood at least this far in profit on the way
MIN_TRADES = 300   # in each part, before a rule's result counts
Row = Dict[str, float]
Counts = Dict[Tuple[str, str, str], list]


def _against_crowd(r: Row) -> bool:
    return r["long_short"] < 0


def _crowd_against(share: float) -> Callable[[Row], bool]:
    """Yes when at least this share of the accounts stands the other way (long_short: log of long/short, in the trade's direction)."""
    edge = -math.log(share / (1 - share))
    return lambda r: r["long_short"] <= edge


def _btc_brake(r: Row) -> bool:   # the paper lab's "btc brake" account; BTC unknown: no long, as there
    return r["side"] < 0 or r["btc_4h_pct"] > 0


def _no_news(r: Row) -> bool:
    return all(r[f] > 60 for f in assist.FEATURES if f.endswith("_min"))


# The answer to an unknown value (NaN) is no, for a rule and for its opposite: such a trade counts in neither.
RULES: Tuple[Tuple[str, Callable[[Row], bool]], ...] = (
    ("alle trades", lambda r: True),
    ("alleen longs", lambda r: r["side"] > 0),
    ("alleen shorts", lambda r: r["side"] < 0),
    ("tegen de massa in (de meeste accounts staan andersom)", _against_crowd),
    ("sterk tegen de massa in (minstens 3 van de 4 andersom)", _crowd_against(0.75)),
    ("zeer sterk tegen de massa in (minstens 4 van de 5)", _crowd_against(0.80)),
    ("met de massa mee", lambda r: r["long_short"] > 0),
    ("met BTC mee over het laatste uur", lambda r: r["btc_60_bps"] > 0),
    ("met BTC mee over 4 uur", lambda r: r["btc_4h_pct"] > 0),
    ("tegen BTC in over 4 uur", lambda r: r["btc_4h_pct"] < 0),
    ("met BTC mee over 24 uur", lambda r: r["btc_24h_pct"] > 0),
    ("with BTC over 30 days", lambda r: r.get("btc_30d_pct", NAN) > 0),   # .get: a table from before B25 lacks it
    ("against BTC over 30 days", lambda r: r.get("btc_30d_pct", NAN) < 0),
    ("BTC-rem: geen long als BTC lager staat dan 4 uur geleden", _btc_brake),
    ("S&P 500 van de laatste beursdag in jouw richting", lambda r: r["spx_1d_pct"] > 0),
    ("S&P 500 van de laatste beursdag tegen jouw richting", lambda r: r["spx_1d_pct"] < 0),
    ("funding in jouw voordeel (de andere kant betaalt)", lambda r: r["funding_bps"] < 0),
    ("jouw kant betaalt funding", lambda r: r["funding_bps"] > 0),
    ("open interest gestegen in 24 uur", lambda r: r["oi_24h_pct"] > 0),
    ("open interest gedaald in 24 uur", lambda r: r["oi_24h_pct"] < 0),
    ("koopdruk van het laatste uur in jouw richting", lambda r: r["buy_60"] > 0),
    ("grote angst (Fear & Greed onder 25)", lambda r: r["fear_greed"] < 25),
    ("hebzucht (Fear & Greed boven 60)", lambda r: r["fear_greed"] > 60),
    ("niet in het weekend", lambda r: r["weekday"] < 5),
    ("alleen in het weekend", lambda r: r["weekday"] >= 5),
    ("geen aankondiging binnen een uur", _no_news),
    ("tegen de massa in + BTC-rem", lambda r: _against_crowd(r) and _btc_brake(r)),
    ("tegen de massa in + met BTC mee over 4 uur", lambda r: _against_crowd(r) and r["btc_4h_pct"] > 0),
    ("against the crowd + with BTC over 30 days", lambda r: _against_crowd(r) and r.get("btc_30d_pct", NAN) > 0),
    ("against the crowd + against BTC over 30 days", lambda r: _against_crowd(r) and r.get("btc_30d_pct", NAN) < 0),
    ("tegen de massa in + niet in het weekend", lambda r: _against_crowd(r) and r["weekday"] < 5),
    (f"wild market: BTC over {WILD_AT}x its normal", lambda r: r.get("btc_wild", NAN) > WILD_AT),
    (f"not wild: BTC at most {WILD_AT}x its normal", lambda r: r.get("btc_wild", NAN) <= WILD_AT),
)


# ---------- step 1: replay and keep every trade ----------
def btc_move(src, ts: int, minutes: int) -> float:
    """BTC's move in percent over the minutes up to decision moment ts (the candle extra_inputs.lookup uses)."""
    t0, c = (src or {}).get("btc") or (0, ())
    k = (ts - t0) // M1 - 1
    return (c[k] / c[k - minutes] - 1) * 100 if 0 <= k - minutes and k < len(c) and c[k - minutes] > 0 else NAN


def btc_wild(src, ts: int, memo: dict) -> float:
    """BTC's average hourly move (close to close) over the last 24 full hours before decision moment ts, divided by
    that of the 30 days before them. 1 is as usual, 2 twice as wild. NaN without enough hours. memo: per full hour.
    The bot works out the same number from Binance's 1h candles (live_inputs.wild; a test holds the two equal)."""
    end = ts // HOUR * HOUR   # the last full hour ends here
    if end not in memo:
        t0, c = (src or {}).get("btc") or (0, ())
        ks = ((end - j * HOUR - t0) // M1 - 1 for j in range(WILD_NEW + WILD_OLD, -1, -1))   # each hour's last minute
        closes = [c[k] if 0 <= k < len(c) else NAN for k in ks]
        moves = [abs(b / a - 1) if a > 0 and b > 0 else NAN for a, b in zip(closes, closes[1:])]
        old, new = ([m for m in part if m == m] for part in (moves[:-WILD_NEW], moves[-WILD_NEW:]))
        enough = closes[-1] > 0 and len(new) >= WILD_NEW * 3 // 4 and len(old) >= WILD_OLD * 3 // 4 and sum(old) > 0
        memo[end] = sum(new) / len(new) / (sum(old) / len(old)) if enough else NAN
    return memo[end]


def _cell(v: float) -> str:
    return "" if v != v else f"{v:.6g}"   # unknown (NaN) is an empty cell


def exit_codes(pool) -> str:
    """The worker's exit code for crash diagnostics, read from a private executor attribute.

    On Windows, 0xC0000005 is an access violation and 0xC00000FD is a stack overflow.
    On POSIX, -15 means SIGTERM, as when the executor stops other workers after a crash.
    """
    try:
        codes = [p.exitcode for p in (getattr(pool, "_processes", None) or {}).values() if p.exitcode is not None]
    except Exception:  # noqa: BLE001
        codes = []
    return ", ".join(f"0x{c & 0xFFFFFFFF:08X}" if c > 255 else str(c) for c in codes) or "unknown"


def coin_inputs(data, sym: str, *, news_before=None) -> Dict[str, object]:
    """The downloaded sources one coin's input columns read (none without a data folder)."""
    base = sym[:-4] if sym.endswith("USDT") else sym
    if not data:
        return {"base": base, "cand": None, "cz": ([], []), "etf": {}, "opts": ([], []), "chain": {},
                "whale": {}, "hours": {}, "dom": ([], []), "m2": {}}
    d = Path(data)
    from engine.market.input_registry import sources

    return {"base": base, "cand": xi.candidates(d, sym), "cz": xi.coinalyze(d, sym), "etf": xi.etf_flows(d),   # B108, B107
            "opts": xi.options(d), "chain": xi.onchain(d),   # B109, B110
            "whale": xi.whales(d, (base, "BTC")), "hours": news.hours(d, before=news_before),
            "dom": xi.btc_dominance(d),
            **sources(d, xi, training=True)}


def btc_join_archives(folder, read_rows):
    """Bounds from pinned bytes. minute_closes also accepts bars outside the named archive period."""
    for lo, path in bc.files(folder, "BTCUSDT", "1m"):
        date = path.stem.removeprefix("BTCUSDT-1m-")
        daily = len(date) == 10
        hi = lo + bc.DAY_MS if daily else holdout._ms(holdout._month(holdout._index(date) + 1))
        bounded = all(lo <= bar["ts"] < hi for bar in read_rows(path))
        yield lo, hi, path, date[:7] if daily else None, bounded


def btc_join_paths(archives, spans):
    """BTC close files for the decision spans, including the daily prefixes that activate them."""
    # Wildness reaches furthest today, with hour rounding. Also cover trend, lookup and Coinbase premium.
    back = max(*CONTEXT.values(), *TREND.values(), 180) * M1
    windows = [(min(lo // HOUR * HOUR - (WILD_NEW + WILD_OLD) * HOUR, lo // M1 * M1 - back) - M1,
                (hi - 1) // M1 * M1) for lo, hi in spans]
    scoped = all(bounded for _, _, _, _, bounded in archives)
    needed_days, paths = {}, set()
    for lo, hi, path, month, _ in archives:
        if not scoped or any(lo < end and start < hi for start, end in windows):
            paths.add(path)
            if month is not None:
                needed_days[month] = lo
    for lo, _, path, month, _ in archives:
        if month in needed_days and lo <= needed_days[month]:
            paths.add(path)
    return paths


def joined_input_paths(folder: Path, data: Path | None, coin: str, *, btc_paths=None) -> set[Path]:
    """Files read by the trade replay and its decision-time feature join."""
    paths = set(rs.market_paths(folder, data, coin, rs.market_files(folder, coin)))
    if data is None:
        return paths
    paths.update((path for _, path in bc.files(folder, "BTCUSDT", "1m")) if btc_paths is None else btc_paths)
    premium = data / "premium"
    if (premium / coin / "1m").is_dir():
        paths.add(premium / bc.LISTINGS)
        paths.update(path for _, path in bc.files(premium, coin, "1m"))
    paths.update((data / "bookDepth" / coin).glob(f"{coin}-bookDepth-????-??-??.zip"))
    paths.update(xi._folder(data, "macro").glob("*.csv"))
    paths.update(data / name for name in (
        "macro/COINBASE_BTCUSD.csv", "macro/DVOL_BTC.csv", "macro/STABLE_USDT.csv",
        "macro/STABLE_USDC.csv", "macro/BTC_DOMINANCE.csv", "options/BTC_hourly.csv",
        "onchain/coinmetrics_btc_eth_daily.csv", "etf/farside_btc_flows.csv", "etf/farside_eth_flows.csv",
        "Whale_alert/whale_hourly_flows.csv", f"bybit/{coin}_ratio_1d.csv", f"coinalyze/{coin}_daily.csv",
    ))
    paths.update(data / "m2" / name for name in xi.M2_FILES.values())
    from engine.market.input_registry import JOINED_MARKET_FILES, REGISTRY
    paths.update(data / path for spec in REGISTRY for path in spec.files)
    paths.update(data / path for path in JOINED_MARKET_FILES)
    hourly = data / "news" / "gdelt_hourly_crypto_econ.csv"
    paths.add(hourly if hourly.is_file() else data / "news" / "_work" / "files.jsonl")
    if btc_paths is not None:
        # A daily bar needs its three files even when a monthly file supersedes a companion interval.
        paths.update({p.parent.parent / bar / p.name.replace(f"-{p.parent.name}-", f"-{bar}-", 1)
                      for p in paths if p.parent.name in bc.DAY_BARS
                      and len(p.stem.removeprefix(f"{p.parent.parent.name}-{p.parent.name}-")) == len("YYYY-MM-DD")
                      for bar in bc.DAY_BARS})
    return {path for path in paths if path.is_file()}


def joined(sym: str, name: str, t: Dict[str, object], ctx: Dict[str, object], src, wild: dict, cal, cost: float) -> list | None:
    """One table row: a trade of replay_store.chunk_trades with every input column at its decision moment and
    its costs under this calibration, cell for cell what the replay wrote before B140 (replay_coin_old)."""
    d, ms = t["x"][0], t["decision_ms"]   # d: +1 long, -1 short
    ex = xi.lookup(src, ms) if src else {}
    x = [*t["x"], *((d if k in assist.SIGNED else 1.0) * float(ex.get(k, NAN)) for k in assist.EXTRA)]   # as features()
    cand = ctx["cand"]
    c = ((*xi.candidate_values(cand, (src or {}).get("btc"), ms), *xi.book_values(cand["book"], ms),
          *xi.crowd_values(cand, ms)) if cand else (NAN,) * len(CANDIDATES))
    sim = fs.costs_of(cal, sym, t["at"], d, t["net_bps"], cost, stop=t["reason"] in rs.STOPS)
    if sim.get("skip_reason"):
        return None
    rates = xi.macro_values((src or {}).get("macro") or {}, ms)   # from publication
    base = [name, sym, ms, _cell(t["net_bps"]), *map(_cell, x),
            *(_cell(d * btc_move(src, ms, m)) for m in (*CONTEXT.values(), *TREND.values())),
            *(_cell(v * s) for v, s in zip(c, (d, d, 1, d, d, 1, 1))),
            _cell(btc_wild(src, ms, wild)),
            *(_cell(rates.get(k, NAN)) for k in assist.RATES),
            *(_cell(v * s) for v, s in zip(xi.coinalyze_values(ctx["cz"], ms), (1, d, -d))),
            *(_cell(d * v) for v in xi.etf_values(ctx["etf"], ms)),
            *map(_cell, xi.options_values(ctx["opts"], ms)),
            *(_cell(v * s) for v, s in zip(xi.onchain_values(ctx["chain"], ms), (d, d, 1))),
            *(_cell(-d * v) for c in (ctx["base"], "BTC") for v in xi.whale_values(ctx["whale"], c, ms)),
            *map(_cell, news.values(ctx["hours"], ms)),
            _cell(xi.btc_dominance_values(ctx["dom"], ms)),   # as it is, research only
            *map(_cell, xi.m2_values(ctx["m2"], ms)),   # as they are
            *(_cell(sim[k]) for k in fs.COLUMNS),
            *(_cell(d * a) for a in t["ahead"]),
            *map(_cell, t["outcome"]), t["label_end_ms"]]
    return registered_row(base, d, ms, src, ctx)


def registered_row(base, direction, ms, src, ctx):
    from engine.market import input_registry

    sources = {**ctx, **(src or {}), "market": (ctx["etf"], ctx["chain"])}
    data = dict(zip(_BASE_COLUMNS, base, strict=True))
    values = input_registry.snapshot(sources, ms, xi)
    for spec in input_registry.REGISTRY:
        if spec.table and spec.name in values:
            data[spec.name] = _cell(values[spec.name] * (direction if spec.sign == "direction" else 1))
    return [data.get(column, "") for column in COLUMNS]


def _part(part) -> tuple:
    """A coin's part of the table, written whole or not at all: (the file being written, its csv writer)."""
    tmp = Path(part).with_name(Path(part).name + ".new")
    raw = open(tmp, "wb")
    # no time and no name in the gzip header: the same trades give the same bytes, also in a run that resumed
    gz = gzip.GzipFile(fileobj=raw, mode="wb", mtime=0)
    fh = io.TextIOWrapper(gz, encoding="utf-8", newline="")
    return tmp, (raw, gz, fh), csv.writer(fh)


def wanted_units(folder: Path, sym: str, start_ms: int, months) -> list:
    """[(period, every month of it, those that are wanted)]: the full replay's own periods, so its units fit both."""
    out = []
    for lo, hi in tm.year_spans(folder, sym, start_ms):
        units = rs.units(lo, hi)
        if wanted := [u for u in units if months is None or u[0] in months]:
            out.append(((lo, hi), units, wanted))
    return out


def month_trades(folder: Path, sym: str, start_ms: int, s, rule: str, strategies, cost: float, funding: float, src, cal,
                 home: Path, months, period: Optional[int], tally: Dict[str, int]) -> Iterator[tuple]:
    """replay_store.coin_trades for these months only, from and into the same store under the same keys.
    Here, not there: replay_store is part of every unit's key, so a change there replays everything once."""
    files, base = rs.market_files(folder, sym), rs.base_key(s, rule, cost, funding, engine())
    far, stamps = functools.cache(lambda: tm.far_levels(folder, sym)), {}
    for span, units, wanted in wanted_units(folder, sym, start_ms, months):
        if period is not None and span[0] != period:
            continue
        signatures = rs.unit_inputs(span, units, files, src, stamps=stamps)
        paths = {(n, u): rs.unit_path(home, sym, n, u, rs.unit_key(base, n, span, u, files, None, None, signatures[u],
                                                                   cmom_rows=src.get("cmom_rows", ())))
                 for u in wanted for n in strategies}

        def make(todo):
            for n, by_unit in rs.period_trade_units(folder, sym, span, src, s, strategies, cost, funding, cal, todo,
                                                    far_levels=far):
                for u, trades in by_unit.items():
                    rs.write_unit(paths[n, u], trades, span=u[1:])

        todo = [unit for unit, path in paths.items() if not path.is_file()]
        if todo:
            make(todo)
        damaged = 0
        for n in strategies:   # one strategy's rows in memory at a time
            rows = []
            for u in wanted:
                try:
                    rows += rs.read_unit(paths[n, u], cache=True)
                except (OSError, EOFError, ValueError, zlib.error):
                    make([(n, u)])
                    damaged += 1
                    rows += rs.read_unit(paths[n, u], cache=True)
            yield n, rows
        tally["replayed"] = tally.get("replayed", 0) + len(todo) + damaged
        tally["reused"] = tally.get("reused", 0) + len(paths) - len(todo) - damaged


def replay_coin(job: tuple) -> Tuple[str, Dict[str, int]]:
    """One coin: its trades per period and strategy from the store, replaying only the units it lacks (B140a,
    replay_store.coin_trades), each trade joined with its inputs and costs (joined, B140b), written to this coin's part
    of the table. job[-2]: {"store": folder or None, "full": reuse nothing, "period": only that period (parity),
    "months": only these}."""
    folder, sym, start_ms, rule, strategies, cost, funding, data, cal, opts, part = job   # part stays last
    s, counts, tally = tm.settings(rule), dict.fromkeys(strategies, 0), {}
    ctx, wild = replay_coin_inputs(data, sym, opts), {}   # wild: BTC's, so the same for every coin and strategy
    spans = tm.year_spans(Path(folder), sym, start_ms)
    src = tm.sources(Path(folder), sym, Path(data) if data else None) if spans else None
    src = {**(src or {}), "cmom_rows": opts.get("cmom_rows", ())}
    check_ranked_join(data, ctx, src, opts)
    if opts.get("months") is not None:
        made = month_trades(Path(folder), sym, start_ms, s, rule, strategies, cost, funding, src, cal, Path(opts["store"]),
                            opts["months"], opts.get("period"), tally)
    else:
        made = rs.coin_trades(Path(folder), sym, start_ms, s, rule, strategies, cost, funding, src, cal, opts.get("store"),
                              bool(opts.get("full")), engine(), opts.get("period"), tally, opts.get("since"))
    tmp, handles, w = _part(part)
    with handles[0], handles[1], handles[2], tm.bt.replay_backends() as backends:
        for name, trades in made:
            TrainingPaused.check()   # replay_store has published the completed units
            for t in trades:
                row = joined(sym, name, t, ctx, src, wild, cal, cost)
                if row is None:
                    counts[fs.NO_VOLUME] = counts.get(fs.NO_VOLUME, 0) + 1
                    continue
                w.writerow(row)
                counts[name] += 1
    check_gold_archive(ctx, opts)
    durable_replace(tmp, part)
    return sym, {**counts, **({"units": tally, "backends": dict(backends)} if opts.get("store") else {})}


_NEW_PATH = replay_coin   # the parity sample's new side, whatever a test puts in replay_coin's place


def engine() -> str:
    """B140d's pre-filter (Numba or plain Python) is part of every unit's key: a first run with Numba replays once."""
    return tm.bt.engine()


def replay_coin_old(job: tuple) -> Tuple[str, Dict[str, int]]:
    """Before B140: one coin, every strategy replayed on its own with its inputs and costs in one go. Kept as the
    yardstick the new path is checked against (B140: tests and the round's parity sample), and the round's way back
    when the two differ. job as replay_coin's; of its options only "period" (only that period, for parity) and "months" count."""
    folder, sym, start_ms, rule, strategies, cost, funding, data, cal, *more, part = job   # part stays last
    options = more[0] if more else {}
    period, months = options.get("period"), options.get("months")
    s, counts = tm.settings(rule), dict.fromkeys(strategies, 0)
    ctx = replay_coin_inputs(data, sym, options)
    cand, cz, etf, opts, chain, base, whale, hours, dom, m2 = (
        ctx[k] for k in ("cand", "cz", "etf", "opts", "chain", "base", "whale", "hours", "dom", "m2"))
    wild: Dict[int, float] = {}   # BTC's, so the same for every coin and strategy
    tmp = Path(part).with_name(Path(part).name + ".new")   # the part is whole or not there at all
    # no time and no name in the gzip header: the same trades give the same bytes, also in a run that resumed
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        check_ranked_join(data, ctx, None, options)
        for _sym, c1, far, src, span in tm.binance_years(Path(folder), [sym], start_ms, Path(data) if data else None):
            if period is not None and span[0] != period:
                continue
            wanted = None if months is None else [u for u in rs.units(*span) if u[0] in months]
            if wanted == []:
                continue
            check_ranked_metrics(src, options)
            extra = (lambda ts, src=src: xi.lookup(src, ts)) if src else None
            costs = fs.Costs(cal, sym, c1)
            src = {**(src or {}), "cmom_rows": options.get("cmom_rows", ())}
            want_new = [n for n in strategies if n in (*tm.bt.b275_strategies.NAMES, *tm.bt.model_entries.NAMES)]
            fresh = {}
            if want_new:   # Entries with a shared signal pass keep one implementation.
                an = tm.AnalystConfig(**{k: v for k, v in s["analyst"].items()
                                         if k in tm.AnalystConfig.__dataclass_fields__})
                c5_all = tm.bt.to_5m(c1)
                fresh = tm.bt.signals_each(c1, c5_all, an, tm.AccelConfig(), an.min_score, cost, sym,
                                           want_new, None, src, far)
            for name in strategies:
                t = time.time()
                one = {**s, "analyst": {**s["analyst"], "strategies": [name]}}
                known = own = None
                if name in tm.bt.b275_strategies.NAMES:   # the same funding read as the stored path
                    known = lambda ms, src=src: tm.bt.b275_strategies._known(src, ms)  # noqa: E731
                own = fresh.get(name)
                rows = tm.build_dataset({sym: c1}, one, cost, funding, far={sym: far}, span=span, extra=extra,
                                        funding_rows=(src or {}).get("funding"), known=known,
                                        sigs=own)   # its own hours' funding
                if wanted is not None:
                    rows = [r for r in rows if any(lo <= r["decision_ms"] < hi for _month, lo, hi in wanted)]
                for r in rows:
                    d = r["x"][0]   # +1 long, -1 short
                    c = ((*xi.candidate_values(cand, (src or {}).get("btc"), r["decision_ms"]),
                          *xi.book_values(cand["book"], r["decision_ms"]),
                          *xi.crowd_values(cand, r["decision_ms"])) if cand else (NAN,) * len(CANDIDATES))
                    sim = costs.trade(r["i"], d, r["net_bps"], cost,
                                      stop=str(r.get("reason") or "") in ("stop", "stop_gap", "trailing_stop"))
                    if sim.get("skip_reason"):
                        counts[fs.NO_VOLUME] = counts.get(fs.NO_VOLUME, 0) + 1
                        continue
                    rates = xi.macro_values((src or {}).get("macro") or {}, r["decision_ms"])   # from publication
                    row = [name, sym, r["decision_ms"], _cell(r["net_bps"]), *map(_cell, r["x"]),
                                *(_cell(d * btc_move(src, r["decision_ms"], m)) for m in (*CONTEXT.values(), *TREND.values())),
                                *(_cell(v * s) for v, s in zip(c, (d, d, 1, d, d, 1, 1))),
                                _cell(btc_wild(src, r["decision_ms"], wild)),
                                *(_cell(rates.get(k, NAN)) for k in assist.RATES),
                                *(_cell(v * s) for v, s in zip(xi.coinalyze_values(cz, r["decision_ms"]), (1, d, -d))),
                                *(_cell(d * v) for v in xi.etf_values(etf, r["decision_ms"])),
                                *map(_cell, xi.options_values(opts, r["decision_ms"])),
                                *(_cell(v * s) for v, s in zip(xi.onchain_values(chain, r["decision_ms"]), (d, d, 1))),
                                *(_cell(-d * v) for c in (base, "BTC") for v in xi.whale_values(whale, c, r["decision_ms"])),
                                *map(_cell, news.values(hours, r["decision_ms"])),
                                _cell(xi.btc_dominance_values(dom, r["decision_ms"])),
                                *map(_cell, xi.m2_values(m2, r["decision_ms"])),
                                *(_cell(sim[k]) for k in fs.COLUMNS),
                                *(_cell(d * ahead(c1, r["i"], m)) for m in FORWARD.values()),
                                *(_cell(r.get(k, NAN)) for k in tm.bt.OUTCOME), r["label_end_ms"]]
                    w.writerow(registered_row(row, d, r["decision_ms"], src, ctx))
                    counts[name] += 1
                print(f"  {sym} from {time.strftime('%Y-%m', time.gmtime(span[0] / 1000))}: {name} {len(rows)} trades "
                      f"in {time.time() - t:.0f}s ({tm.funding_said(rows)})", flush=True)
            del c1   # before the next year is read
    check_gold_archive(ctx, options)
    durable_replace(tmp, part)
    return sym, counts


def market_input_pins(data, window=None):
    """Content pins for the live-updated archives used by local table joins."""
    from engine.market.input_registry import JOINED_MARKET_FILES

    pins = {}
    if data is not None:
        data = Path(data)
        if window is not None:
            return {data: dated_market_inputs(data, *window)}
        for name in JOINED_MARKET_FILES:
            path = data / name
            if path.is_file():
                pins[path] = rs.input_stamp(path, content=True)
    return pins


def _day_ms(cell: bytes) -> int | None:
    """The moment a cell names, in ms or as a day; None for anything else."""
    text = cell.decode("utf-8", "replace").strip()
    if len(text) == 13 and text.isdecimal():
        return int(text)
    if re.fullmatch(r"\d{4}-\d{2}", text):
        text += "-01"
    try:
        return calendar.timegm(time.strptime(text[:10], "%Y-%m-%d")) * 1000
    except ValueError:
        return None


def rows_until(path: Path, end_ms: int) -> str:
    """The content of a dated text file as decisions before end_ms can see it. The hourly feeds add rows and write the whole file again: a row
    dated later decides nothing. A row without a date counts, whatever it says."""
    said = hashlib.sha256()
    for line in path.read_bytes().splitlines(keepends=True):
        if (at := next((at for cell in line.split(b",", 2)[:2] if (at := _day_ms(cell)) is not None), None)) is None or at < end_ms:
            said.update(line)
    return said.hexdigest()


class ReplayInputsChanged(OSError):
    pass


def dated_market_inputs(data, first, end, ctx=None):
    """The shared inputs a decision in these months can see, even if the archives have since grown."""
    from engine.learning.manifest import digest

    pins = {}
    m2 = xi.m2(data) if ctx is None else ctx["m2"]
    for key in ("us", "ea", "jp"):
        src = m2[key]
        if src and (i := bisect_left(src["times"], end)):
            pins[data / "m2" / xi.M2_FILES[key]] = digest([src["times"][:i], src["states"][:i]])
    if fx := {m: v for m, v in m2["fx"].items() if xi.month_end(m) + xi.M2_FX_LAG_DAYS * DAY < end}:
        pins[data / "m2" / xi.M2_FILES["fx"]] = digest(fx)

    gold = xi.gold(data) if ctx is None else ctx["gold"]
    if gold:
        # A decision uses the previous completed minute, including at a month boundary.
        months = hashlib.sha256()
        available = False
        overlay = gold[2]
        for month, lo, hi in rs.units(first - M1, end - M1):
            y, m = map(int, month.split("-"))
            if base := xi._gold_month(gold[:2], y, m):
                at, values = base
                cut = min(hi, overlay[0]["base"]["last_open_ms"] + M1) if overlay else hi
                used = values[(lo - at) // M1:max(lo - at, cut - at) // M1]
                if any(map(math.isfinite, used)):
                    months.update(month.encode() + used.tobytes())
                    available = True
        extension = [(ts, c / o) for ts, (o, h, l, c) in (overlay[1].items() if overlay else ())
                     if first - M1 <= ts < end - M1 and h > l]
        if available or extension:
            pins[data / xi.GOLD_ARCHIVE] = months.hexdigest(), digest(extension)
        if not xi.gx.same_archive(*gold[:2]):
            raise ReplayInputsChanged("gold archive changed while checking replay inputs")
    options = data / "options" / "BTC_hourly.csv"
    times, values = xi.options(data) if ctx is None else ctx["opts"]
    if i := bisect_left(times, end):
        pins[options] = digest([times[:i], values[:i]])
    return digest({path.relative_to(data).as_posix(): pin for path, pin in pins.items()})


def month_window(months):
    first, last = min(months), max(months)
    start = bc.month_ms(last)
    return bc.month_ms(first), rs.units(start, start + 32 * DAY)[0][2]


def replay_coin_inputs(data, sym, opts):
    if months := opts.get("months"):
        return coin_inputs(data, sym, news_before=month_window(months)[1] - HOUR)
    return coin_inputs(data, sym)


def news_pin(hours):
    from engine.learning.manifest import digest

    return digest([hours.get("first"), hours.get("sums")])


def metrics_bounds(months):
    lo, hi = month_window(months)
    return lo - tm.WARM - DAY - xi.PUBLISHED_AFTER - 2 * xi.FRESH["metrics"], hi - xi.PUBLISHED_AFTER


def metrics_pin(series, lo, hi):
    times = series[0]
    a, b = bisect_left(times, lo), bisect_left(times, hi)
    return [hashlib.sha256(array(kind, col[a:b])).hexdigest() for kind, col in zip("qdd", series)]


@functools.lru_cache(maxsize=2048)
def scoped_metrics_pin(data, sym, lo, hi, listing, stamps):
    return metrics_pin(rs._metrics(data, sym, (lo, hi), listing, stamps), lo, hi)


def check_ranked_metrics(src, opts):
    if src is not None and (expected := opts.get("metrics_pin")):
        if metrics_pin(src.get("metrics", ([], [], [])), *metrics_bounds(opts["months"])) != expected:
            raise ReplayInputsChanged("Binance metrics changed during replay")


def check_ranked_join(data, ctx, src, opts):
    if pinned := opts.get("joined_pin"):
        window, expected = pinned
        if dated_market_inputs(Path(data), *window, ctx) != expected or news_pin(ctx["hours"]) != opts.get("news_pin"):
            raise ReplayInputsChanged("joined inputs changed during replay")
        check_ranked_metrics(src, opts)


def check_gold_archive(ctx, opts):
    if opts.get("joined_pin") and (gold := ctx.get("gold")) and not xi.gx.same_archive(*gold[:2]):
        raise ReplayInputsChanged("gold archive changed during replay")


def ranked_input_pins(folder, data, months, *, daily=None):
    """Pins for feeds the desk rewrites while it works. Keep settlement inputs through the replay's exit tail."""
    from engine.learning.manifest import digest

    all_months = [month for asked in months.values() for month in asked]
    if not all_months:
        return {}
    first, end = month_window(all_months)
    pins = market_input_pins(data, (first, end))
    daily = os.environ.get(bc.DAILY) == "1" if daily is None else daily
    plans = {**months, "BTCUSDT": all_months}
    listings = bc.listed(folder)
    for listing in (folder / bc.LISTINGS, data / "premium" / bc.LISTINGS) if data is not None else (folder / bc.LISTINGS,):
        known = listings if listing.parent == folder else bc.listed(listing.parent)
        cuts = {}
        for sym, asked in plans.items():
            if not asked:
                continue
            _, last = month_window(asked)
            on, off = known.get(sym) or (0, 10**15)
            floor = min((at for kind in ("1m", "4h", "1d") for at, path in bc.files(listing.parent, sym, kind)
                         if at < last and (daily or not re.search(r"-\d{4}-\d{2}-\d{2}\.zip$", path.name))), default=last)
            cuts[sym] = max(floor, min(on, last + tm.TAIL)), max(floor, min(off, last + tm.TAIL))
        pins[listing] = digest(cuts)
    if data is None:
        return pins

    for sym, asked in months.items():
        TrainingPaused.check()
        if not asked:
            continue
        _, hi = month_window(asked)
        news_cutoff = data / "news" / str(hi)
        if news_cutoff not in pins:
            pins[news_cutoff] = news_pin(news.hours(data, before=hi - HOUR))
        begin, end = metrics_bounds(asked)
        listing = xi.metric_window(data, sym)
        pins[data / "metrics" / sym] = (scoped_metrics_pin(data, sym, begin, end, listing, rs._metric_stamps(data, sym, (begin, end)))
                                       if listing != (0, 0) else metrics_pin(([], [], []), begin, end))

        funding = xi._folder(data, "fundingRate") / sym
        prefix = f"{sym}-fundingRate-"
        names = {path.name for path in funding.glob(f"{prefix}*.zip")}
        rows = []
        for name in sorted(names):
            if name.endswith(xi.PROVISIONAL) and (not daily or name.replace(xi.PROVISIONAL, ".zip") in names):
                continue
            at = _day_ms(name[len(prefix):len(prefix) + 7].encode())
            if at is None or at < hi + tm.TAIL:
                rows.extend((name.endswith(xi.PROVISIONAL), line) for line in xi._lines(funding / name)
                            if (stamp := line.split(",", 1)[0]).isdigit() and int(stamp) < hi + tm.TAIL)
        pins[data / "fundingRate" / sym] = digest(rows)
    return pins


def replay_input_pins(a):
    data = Path(a.extra_dir) if a.extra_dir else None
    months = getattr(a, "months", None)
    return market_input_pins(data) if months is None else ranked_input_pins(Path(a.binance_dir), data, months)


def replay_key(a: argparse.Namespace, strategies: List[str], markets: List[str], market_pins=None) -> str:
    """What a replay's table depends on. Parts and a finished table are reused only under the same key. The files are read once per run:
    all of them, some 40 GB, so it says how far it is."""
    import auto_train   # only here: this file is imported by many tools that never replay
    folder = Path(a.binance_dir)
    data = Path(a.extra_dir) if a.extra_dir else None
    paths = {path for sym in markets for path in joined_input_paths(folder, data, sym)}
    market_pins = replay_input_pins(a) if market_pins is None else market_pins
    months = getattr(a, "months", None)
    last = max((month for asked in months.values() for month in asked), default=None) if months else None
    end = month_window([last])[1] if last else None
    if end is not None and data is not None:
        from engine.market.input_registry import JOINED_MARKET_FILES

        scoped = {data / name for name in (*JOINED_MARKET_FILES, "options/BTC_hourly.csv", *(f"m2/{name}" for name in xi.M2_FILES.values()))}
        folders = (data / "news", xi._folder(data, "metrics"), xi._folder(data, "fundingRate"))
        paths = {path for path in paths - scoped if path.name != bc.LISTINGS and not (
            any(path.is_relative_to(folder) for folder in folders)
            or path.is_relative_to(data / "bookDepth") and (_day_ms(path.stem[-10:].encode()) or 0) >= end)}
    elif end is not None:
        paths = {path for path in paths if path.name != bc.LISTINGS}
    paths, files = sorted(paths | market_pins.keys()), []

    def stamp(path):
        return [str(path), (market_pins[path] if path in market_pins else
                            rows_until(path, end) if end and path.suffix == ".csv" else rs.input_stamp(path))]
    with ThreadPoolExecutor(4) as pool:   # hundreds of thousands of small files: most of the time is waiting for the disk
        for number in range(0, len(paths), 20_000):
            TrainingPaused.check()
            print(f"  Checksums of the files it reads: {number:,} of {len(paths):,}", flush=True)
            files.extend(pool.map(stamp, paths[number:number + 20_000]))
    recipe = tm.settings(a.rule)
    calibration = {name: value for name, value in getattr(a, "cal", {}).items() if name != "made"}
    what = [auto_train.fingerprint(ROOT), rs.replay_code(), rs.fingerprint(ROOT, ("tools/news.py",)),
            files, recipe["analyst"], recipe["risk"], calibration, a.rule, list(strategies), list(markets),
            a.binance, a.fee_bps, a.slip_bps, a.funding_bps_8h, os.environ.get(bc.DAILY),
            *([a.months] if getattr(a, "months", None) is not None else [])]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def made_under(out: Path, key: str) -> Path | None:
    """A finished table of this key in out, or None."""
    tables = sorted(Path(out).glob("trades_*.csv.gz"), key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    return next((t for t in tables
                 if t.with_name(t.name + ".key").is_file() and t.with_name(t.name + ".key").read_text().strip() == key), None)


def replay_args(a, strategies):
    return (str(Path(a.binance_dir)), bc.month_ms(a.binance), a.rule, strategies,
            2 * (a.fee_bps + a.slip_bps), a.funding_bps_8h, a.extra_dir, a.cal)


def verify_saved_calibration(folder: Path, expected: str) -> dict:
    """An explicit replay pin requires the saved calibration to exist and match."""
    from engine.learning.manifest import digest

    path = fs.where(folder)
    try:
        calibration = fs.read_costs(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"missing or invalid replay calibration in {folder}") from exc
    if digest(calibration) != expected:
        raise ValueError(f"saved replay calibration changed in {folder}")
    return calibration


def replay_code() -> str:
    return rs.replay_code(ROOT)


def replay_schedule(a, status) -> tuple[float, str, bool]:
    code = replay_code()
    if mode := getattr(a, "round_replay", None):
        return a.round_start, code, mode == "full"
    started = time.time()
    return started, code, getattr(a, "full_replay", False) or rs.full_due(status, started, code)


def build_table(a: argparse.Namespace, strategies: List[str], table: Path, old_way: bool = False) -> List[str]:
    """Replays every coin into the table. Returns the coins that failed: those are not in it. B64: coins already
    replayed under the same key (a run that was stopped) are taken from their parts, with the calibration they used.
    each coin reuses the months its store (out-dir/replay_store) holds under the same key. The first replay
    of the month or under new replay code reuses nothing. Then the parity sample replays a period or two the old way:
    when they differ, the store goes and every coin is replayed the old way (old_way), and replay_store.json says so."""
    folder = Path(a.binance_dir)
    markets = tm.binance_markets(folder, a.symbols)
    if not markets:
        raise SystemExit(f"no markets with 1-minute candles in {folder}. Expected folders such as BTCUSDT\\1m")
    store, said = table.parent / rs.HOME, rs.read_status(table.parent)
    started, code, planned_full = getattr(a, "replay_schedule", None) or replay_schedule(a, said)
    months = getattr(a, "months", None)
    full = planned_full and not old_way
    ready, a.key_made = getattr(a, "key_made", None), None
    market_pins = ready[0] if ready else replay_input_pins(a)
    key, home = ready[1] if ready else replay_key(a, strategies, markets, market_pins), table.parent / PARTS
    partial = f"{key}-full-{time.strftime('%Y%m', time.localtime(started))}" if full else key
    for old in (home.iterdir() if home.is_dir() else ()):
        if old.name != partial:   # a full replay cannot resume parts that reused the store
            shutil.rmtree(old, ignore_errors=True)
    parts = home / partial

    def check_inputs():
        if replay_input_pins(a) != market_pins:
            if months is not None:
                shutil.rmtree(parts, ignore_errors=True)   # coins written during a change may have read different inputs
            raise OSError("Replay inputs changed while making the table. Retry with the new inputs.")

    done = {p.name.removesuffix(".csv.gz") for p in parts.glob("*.csv.gz") if rs.gzip_ready(p)} & set(markets) if parts.is_dir() else set()
    fixed_calibration = getattr(a, "fixed_calibration", None)
    if done:
        print(f"  Verder waar het stopte: {len(done)} van {len(markets)} munten waren al nagespeeld.", flush=True)
    else:
        if fixed_calibration is not None and (parts / "fill_calibration.json").exists():
            verify_saved_calibration(parts, fixed_calibration)
        shutil.rmtree(parts, ignore_errors=True)
        if fixed_calibration is None:
            fs.save(a.cal, parts)
        else:
            atomic_write(parts / "fill_calibration.json", json.dumps(a.cal))
        if months is not None:   # what the dashboard weighs the coins by; before coins.json, which it looks for
            atomic_write(parts / "months.json", json.dumps({
                sym: sum(len(wanted) for _p, _u, wanted in wanted_units(folder, sym, bc.month_ms(a.binance), months.get(sym, ())))
                for sym in markets}))
        atomic_write((parts / "coins.json"), json.dumps(markets))
    # The saved form keeps a resumed run on the same numbers. Explicit pins disallow the legacy fallback.
    a.cal = fs.pinned(parts) if fixed_calibration is None else verify_saved_calibration(parts, fixed_calibration)
    if fixed_calibration is None:
        fs.save(a.cal, table.parent)
    opts = {"store": None if old_way else str(store), "full": full,
            **({"since": started} if full else {})}   # this round's units count; B299: a retried coin keeps them
    base = replay_args(a, strategies)
    ranks = tm.bt.model_entries.cmom_decisions(folder, markets, base[1]) if "cmom" in strategies else {}
    data = Path(a.extra_dir) if a.extra_dir else None
    scoped = data in market_pins
    if scoped:
        opts["joined_pin"] = (month_window([m for asked in months.values() for m in asked]), market_pins[data])

    def pins_of(sym):
        if not scoped or not (asked := months.get(sym)):
            return {"joined_pin": None} if scoped else {}
        end = month_window(asked)[1]
        return {"metrics_pin": market_pins[data / "metrics" / sym], "news_pin": market_pins[data / "news" / str(end)]}

    jobs = {sym: (base[0], sym, *base[1:], {**opts, "cmom_rows": ranks.get(sym, ()), **_only(months, sym), **pins_of(sym)},
                  str(parts / f"{sym}.csv.gz")) for sym in markets if sym not in done}
    why: Dict[str, str] = {}
    fn = replay_coin_old if old_way else None
    counts, skipped = replay_all(jobs, a.workers, table.parent / FAULTS, fn, why)
    if months is not None and (retry := {sym: jobs[sym] for sym in skipped if why.get(sym, "").startswith(DEFERRAL)}):
        for sym in retry:
            del why[sym]
        finished, still_out = replay_all(retry, a.workers, table.parent / FAULTS, fn, why)
        counts.update(finished)
        skipped = [sym for sym in skipped if sym not in retry or sym in still_out]
    check_inputs()
    if changed := [sym for sym in skipped if "ReplayInputsChanged:" in why.get(sym, "")]:
        raise ReplayInputsChanged("Replay inputs changed while reading " + ", ".join(changed))
    whole = table.with_name(table.name + ".new")
    with open(whole, "wb") as out:
        out.write(gzip.compress((",".join(COLUMNS) + "\n").encode("utf-8"), mtime=0))
        for sym in markets:
            if sym not in skipped:   # every replayed coin's part is whole (written .new, then renamed)
                with open(parts / f"{sym}.csv.gz", "rb") as part:
                    shutil.copyfileobj(part, out)   # gzip parts may simply follow each other in one file
    table.with_name(table.name + ".key").unlink(missing_ok=True)
    durable_replace(whole, table)
    left_out = table.parent / LEFT_OUT
    if skipped:   # not whole: no .key (B70: no trainer takes it); the parts stay, so the next run replays only these
        deferred = [sym for sym in skipped if why.get(sym, "").startswith(DEFERRAL)]   # never failures
        atomic_write(left_out, json.dumps({"table": table.name, "coins": skipped, "why": why, "deferred": deferred,
                                           "made": time.strftime("%Y-%m-%d %H:%M")}))
        if len(deferred) == len(skipped):   # only deferrals, so the replay is deferred (main: DEFERRED),
            raise MemoryShort(f"{', '.join(deferred)} {why[deferred[0]]}")   # also when no coin made a trade
        return skipped
    left_out.unlink(missing_ok=True)
    tally = {k: sum(c.get("units", {}).get(k, 0) for c in counts.values()) for k in ("reused", "replayed")}
    backends = Counter()
    for coin in counts.values():
        backends.update(coin.get("backends", {}))
    checked = [] if old_way else parity(base, markets, store, table.parent, a.workers, **_these(months))
    check_inputs()
    passed_full = full and bool(checked) and all(p["same"] for p in checked)
    status = {"made": time.strftime("%Y-%m-%d %H:%M"), "made_s": time.time(), "table": table.name, **tally,
              "market_inputs": {path.relative_to(Path(a.extra_dir)).as_posix() if a.extra_dir and path.is_relative_to(Path(a.extra_dir))
                                else path.as_posix(): stamp for path, stamp in market_pins.items()},
              "coins_resumed": len(done), "full": full, "full_s": started if passed_full else said.get("full_s"),
              "full_code": code if passed_full else said.get("full_code"),
              "parity": checked if not old_way else said.get("parity", []), "fallback": old_way,
              "local_backends": dict(backends), fs.NO_VOLUME: sum(c.get(fs.NO_VOLUME, 0) for c in counts.values())}
    if not all(p["same"] for p in checked):   # never a table from a path that differs: the old way, every coin
        print("  PARITY: the store's trades differ from the old replay on " + ", ".join(
            f"{p['coin']} from {p['from']}" for p in checked if not p["same"]) + ". Everything is replayed the old way.",
              flush=True)
        status["full_code"] = None
        atomic_write(table.parent / rs.STATUS, json.dumps({**status, "fallback": True,
                                                           "said": rs.said({**status, "fallback": True})}))
        shutil.rmtree(store, ignore_errors=True)
        shutil.rmtree(parts, ignore_errors=True)
        return build_table(a, strategies, table, old_way=True)
    atomic_write(table.parent / rs.STATUS, json.dumps({**status, "said": rs.said(status)}))
    atomic_write(table.with_name(table.name + ".key"), key)   # only a whole table has its key
    shutil.rmtree(parts, ignore_errors=True)
    if getattr(a, "table_only", False):
        return skipped
    try:   # the dashboard's "% filled"; a failure here never undoes the table
        count_filled(table)
    except (OSError, ValueError, EOFError, csv.Error) as e:
        print(f"  % filled not counted: {type(e).__name__}: {e}", flush=True)
    return skipped


def recheck_table(a, strategies, markets, table: Path, market_pins=None) -> bool:
    """An unchanged table still gets the same parity check, without joining all of its rows again."""
    out = table.parent
    report = rs.read_status(out)
    pins = replay_input_pins(a) if market_pins is None else market_pins
    checked = parity(replay_args(a, strategies), markets, out / rs.HOME, out, a.workers, **_these(getattr(a, "months", None)))
    if replay_input_pins(a) != pins:
        raise OSError("Replay inputs changed during parity. Retry with the new inputs.")
    same = all(p["same"] for p in checked)
    units = int(report.get("reused") or 0) + int(report.get("replayed") or 0)
    report.update(table=table.name, parity=checked, fallback=not same, full=False, reused=units, replayed=0, local_backends={})
    if not same:
        report["full_code"] = None
    atomic_write(out / rs.STATUS, json.dumps({**report, "said": rs.said(report)}))
    return same


def _only(months, sym: str) -> dict:
    return {} if months is None else {"months": months.get(sym, [])}


def _these(months) -> dict:
    return {} if months is None else {"months": months}


def parity_sample(folder: Path, markets: List[str], start_ms: int, week: int | None = None, months=None) -> List[tuple]:
    """(coin, period start) to check against the old replay: BTC's newest period, where every new month lands,
    and one more that turns with the week over the coins and their periods. months: only periods this replay made."""
    if months is not None:
        markets = [sym for sym in markets if wanted_units(folder, sym, start_ms, months.get(sym, ()))]
        if not markets:
            return []
    week = int(time.time() // rs.WEEK_S) if week is None else week
    first = "BTCUSDT" if "BTCUSDT" in markets else markets[0]

    def spans_of(sym):
        return [span for span, _units, _wanted in wanted_units(folder, sym, start_ms, None if months is None else months[sym])]

    spans = spans_of(first)
    out = [(first, spans[-1][0])] if spans else []
    other = markets[week % len(markets)]
    spans = spans_of(other)
    if spans and (other, spans[week % len(spans)][0]) not in out:
        out.append((other, spans[week % len(spans)][0]))
    return out


def _parity_one(job: tuple) -> Dict[str, object]:
    """One sample: the coin's period from the store (joined as the table is) and replayed the old way, then compared."""
    base, sym, lo, store, home, *ranks = job
    got = []
    for way, fn, opts in (("new", _NEW_PATH, {"store": store, "period": lo}), ("old", replay_coin_old, {"period": lo})):
        part = Path(home) / way / f"{sym}.csv.gz"
        part.parent.mkdir(parents=True, exist_ok=True)
        fn((base[0], sym, *base[1:], {**opts, "cmom_rows": ranks[0] if ranks else (), **(ranks[1] if len(ranks) > 1 else {})},
            str(part)))
        with gzip.open(part, "rb") as fh:
            got.append(fh.read())
    return {"coin": sym, "from": time.strftime("%Y-%m", time.gmtime(lo / 1000)), "rows": got[1].count(b"\n"),
            "same": got[0] == got[1]}


def _failed(job: tuple, e: Exception) -> Dict[str, object]:
    return {"coin": job[1], "from": time.strftime("%Y-%m", time.gmtime(job[2] / 1000)), "same": False,
            "error": f"{type(e).__name__}: {e}"[:200]}


def parity(base: tuple, markets: List[str], store: Path, out: Path, workers: int, *, months=None) -> List[Dict[str, object]]:
    """The parity sample, side by side; a sample that fails to run counts as a difference (the safe way)."""
    home = Path(out) / "replay_parity"
    shutil.rmtree(home, ignore_errors=True)
    ranks = tm.bt.model_entries.cmom_decisions(Path(base[0]), markets, base[1]) if "cmom" in base[3] else {}
    jobs = [(base, sym, lo, str(store), str(home / sym / str(lo)), ranks.get(sym, ()), _only(months, sym))
            for sym, lo in parity_sample(Path(base[0]), markets, base[1], **_these(months))]
    print("  Parity check against the old replay: " + ", ".join(
        f"{j[1]} from {time.strftime('%Y-%m', time.gmtime(j[2] / 1000))}" for j in jobs), flush=True)
    checked = []
    if workers <= 1 or not jobs:
        for j in jobs:
            try:
                with ADMISSION.slot(j[1]):   # as replay_all's serial path
                    checked.append(_parity_one(j))
            except MemoryShort:   # a sample that never started is no difference: the store stays
                raise
            except Exception as e:  # noqa: BLE001
                checked.append(_failed(j, e))
    else:
        with ThreadPoolExecutor(min(workers, len(jobs))) as pool:
            futures = [(j, pool.submit(_isolated_worker, _parity_one, j, j[1], Path(out) / FAULTS)) for j in jobs]
            for j, f in futures:
                try:
                    checked.append(f.result())
                except MemoryShort:
                    raise
                except Exception as e:  # noqa: BLE001
                    checked.append(_failed(j, e))
    for r in checked:
        print(f"  Parity {r['coin']} from {r['from']}: " + ("the same" if r["same"] else f"DIFFERENT {r.get('error') or ''}"),
              flush=True)
    shutil.rmtree(home, ignore_errors=True)
    return checked


RETRIES = 2                          # a coin whose worker died goes again this often, each time in a fresh process
FAULTS = "replay_faults.log"         # where a dying worker writes the Python line it crashed on (in --out-dir)
LEFT_OUT = "replay_left_out.json"    # the coins the last replay left out, for the round's verdict
_FAULT_FILE = None
WORKER_GB = 1.5                      # commit memory one replay worker may take
RESERVE_GB = 4.0                     # left free for Live, Demo and the dashboard (as the worker farm's RAM reserve)
DEFERRED = 4                         # main()'s exit when a start was deferred for memory (nothing discarded)
DEFERRAL = "was deferred: "          # replay_all's reason for a coin whose start was deferred (MemoryShort)
WORKER_DIED = "its worker died"


def free_commit_gb() -> Optional[float]:
    """The commit memory Windows can still give (RAM plus pagefile not yet promised), in GB; None when unknown."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class Status(ctypes.Structure):   # MEMORYSTATUSEX
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in (
                "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended_free"))]
        s = Status()
        s.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return None
        return s.page_free / 2 ** 30
    except (OSError, ValueError, AttributeError):
        return None


def fit_workers(workers: int, free_gb: Optional[float], windows: bool = os.name == "nt") -> int:
    """Limit concurrent replays to available commit memory.
    B360: the admission gate checks this before every
    start: 0 when not even one fits, so on Windows nothing starts under RESERVE_GB + WORKER_GB (5.5 GB) free, nor on a
    reading that failed; elsewhere there is no such reading by design."""
    if free_gb is None:
        return 0 if windows else workers
    return max(0, min(workers, int((free_gb - RESERVE_GB) // WORKER_GB)))


SETTLE_S = 120.0   # a just-started worker's commit may not show in a reading yet: it counts at WORKER_GB this long
POLL_S = 5.0       # a waiting start reads the memory again this often, or at once when a worker ends
DEFER_S = 900.0    # no room this long while no worker here can end and free some: the start is deferred


class MemoryShort(RuntimeError):
    """A start deferred: the commit memory stayed short for DEFER_S with no worker here left to free it."""


class Admission:
    """One gate for every local replay and parity worker start in this process, each retry included. B360 review:
    every start, the first one too, needs fit_workers' room in a fresh reading (on Windows 5.5 GB free, never on a
    reading that failed), and the workers it admitted within SETTLE_S count at their full WORKER_GB, so two starts never
    spend the same reading and nothing is oversubscribed. Waiting starts go first come, first served, woken when a worker
    ends or every POLL_S (no spinning); a thread that holds a slot is not queued behind its own work. While a worker
    here runs that can end, a start waits for it (the ramp follows the memory); once none can, a start that finds no
    room for DEFER_S is deferred (MemoryShort), and so is every start waiting behind it: no hang."""

    def __init__(self, windows: bool = os.name == "nt"):
        self.windows, self.cond, self.queue, self.running = windows, threading.Condition(), deque(), {}
        self.waiting, self.short_since = set(), None   # threads waiting to start; since when nothing fits nor can end

    def room(self) -> Tuple[bool, str]:
        """Under cond: one more worker fits in a fresh reading, beyond those that may not show in it yet."""
        free, now = free_commit_gb(), time.monotonic()
        fresh = sum(now - t < SETTLE_S for _owner, t in self.running.values())
        return (fit_workers(fresh + 1, free, self.windows) > fresh,
                "the commit memory could not be read" if free is None else f"{free:.1f} GB commit memory free")

    def room_for(self, handed: int) -> bool:
        """B360 review, the coordinator's local ramp (controller.dispatch): one more local start may be handed out now,
        when the `handed` ones before it all run (none waits here or is still on its way) and the memory holds one more."""
        with self.cond:
            return len(self.running) >= handed and not self.queue and self.room()[0]

    @contextlib.contextmanager
    def slot(self, sym: str):
        ticket, waited, me = object(), False, threading.get_ident()
        with self.cond:
            self.queue.append(ticket)
            self.waiting.add(me)
            try:
                while True:
                    TrainingPaused.check()
                    holds_slot = any(o == me for o, _t in self.running.values())
                    if self.queue[0] is ticket or holds_slot:
                        ok, said = self.room()
                        if ok:
                            break
                        if any(o not in self.waiting for o, _t in self.running.values()):
                            self.short_since = None   # a worker here can still end and free memory: wait for it
                        elif self.short_since is None:
                            self.short_since = time.monotonic()
                        # Defer the nested request first so its outer slot can finish and release memory.
                        elif (not self.running or holds_slot) and time.monotonic() - self.short_since >= DEFER_S:
                            raise MemoryShort(f"{said} for {DEFER_S:g} s, under the {RESERVE_GB + WORKER_GB:g} GB "
                                              f"a start needs ({RESERVE_GB:g} GB kept free), with no worker here to end")
                        if not waited:
                            print(f"  B360: {sym} waits for commit memory ({said}, {len(self.running)} running, "
                                  f"{RESERVE_GB:g} GB kept free, {WORKER_GB:g} GB a worker)", flush=True)
                            waited = True
                    self.cond.wait(POLL_S)
            finally:
                self.queue.remove(ticket)
                self.waiting.discard(me)
                self.cond.notify_all()
            self.short_since = None
            self.running[ticket] = (me, time.monotonic())
        if waited or not holds_slot:   # every coin's own start, live (a nested request is no new start)
            print(f"  B360: {sym} starts", flush=True)
        try:
            yield
        finally:
            with self.cond:
                del self.running[ticket]
                self.cond.notify_all()


ADMISSION = Admission()


def _faults(path: str) -> None:
    """B80, in each replay worker: a crash (an access violation in Python itself) writes its Python line here."""
    global _FAULT_FILE
    import faulthandler
    _FAULT_FILE = open(path, "a", encoding="utf-8")
    faulthandler.enable(file=_FAULT_FILE)


def _isolated_worker(fn, job: tuple, sym: str, faults: Path):
    """One job per child, so a native crash can break only that job's executor. B264: a job that raises gets
    the same fresh tries because transient faults can also surface as exceptions."""
    for attempt in range(1 + RETRIES):   # every try is a new start: admitted again, then the slot is let go
        with ADMISSION.slot(sym), ProcessPoolExecutor(1, initializer=_faults, initargs=(str(faults),)) as pool:
            try:
                return pool.submit(fn, job).result()
            except BrokenProcessPool:
                print(f"  {sym}: the worker died (exit code {exit_codes(pool)}; its line: {faults.name})", flush=True)
                if attempt == RETRIES:
                    raise
            except Exception as e:  # noqa: BLE001
                print(f"  {sym}: it failed: {type(e).__name__}: {e}{e.__cause__ or ''}", flush=True)   # cause: the child's traceback
                if attempt == RETRIES:
                    raise
        print(f"  {sym}: retrying in a fresh worker ({attempt + 1}/{RETRIES}).", flush=True)


def replay_all(jobs: Dict[str, tuple], workers: int, faults: Path, fn=None,
               why: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, Dict[str, int]], List[str]]:
    """Return counts per coin and the coins left out. Retry a dead or failing worker without interrupting other coins.
    why: filled with the reason for each coin left out (B264: the round's verdict names it)."""
    fn = fn or replay_coin
    done: Dict[str, Dict[str, int]] = {}
    failed: List[str] = []
    why = {} if why is None else why

    def finished(sym: str, counts: Dict[str, int]) -> None:
        done[sym] = counts
        print(f"  {sym} done: " + ", ".join(f"{k} {n}" for k, n in counts.items() if k not in ("units", "backends")), flush=True)

    def own_error(sym: str, e: Exception, times: str = "") -> None:   # a deferred start says so
        why[sym] = (f"{DEFERRAL}{e}" if isinstance(e, (MemoryShort, MemoryError))
                    else f"{WORKER_DIED}: {e}" if isinstance(e, BrokenProcessPool)
                    else f"failed{times}: {type(e).__name__}: {e}")[:300]
        print(f"  {sym} left out, it {why[sym]}", flush=True)
        failed.append(sym)
    if workers <= 1 or not jobs:
        for sym, job in jobs.items():
            try:
                with ADMISSION.slot(sym):   # in this process, after any worker another thread started here
                    got = fn(job)[1]
                finished(sym, got)
            except Exception as e:  # noqa: BLE001  one coin failing must not undo hours of the others
                own_error(sym, e)
        return done, failed
    free = free_commit_gb()
    if (fit := fit_workers(workers, free)) < workers:   # stays isolated: one coin per child, also at 1
        said = "the commit memory could not be read" if free is None else f"{free:.1f} GB commit memory free"
        print(f"  B299: {fit} coins side by side at the start, not {workers}: {said}; B360: more start as commit memory "
              f"frees (each start needs {RESERVE_GB + WORKER_GB:g} GB free)", flush=True)
    with ThreadPoolExecutor(min(workers, len(jobs))) as pool:   # ADMISSION gates each start, retries too
        futures = {pool.submit(_isolated_worker, fn, job, sym, faults): sym for sym, job in jobs.items()}
        for future in as_completed(futures):   # each coin's line the moment it ends, not in submission order
            sym = futures[future]
            try:
                finished(sym, future.result()[1])
            except BrokenProcessPool:
                why[sym] = f"{WORKER_DIED} {1 + RETRIES} times (crash lines in {faults.name})"
                print(f"  {sym} left out: its worker died {1 + RETRIES} times", flush=True)
                failed.append(sym)
            except Exception as e:  # noqa: BLE001
                own_error(sym, e, f" {1 + RETRIES} times")
    return {sym: done[sym] for sym in jobs if sym in done}, [sym for sym in jobs if sym in failed]   # the jobs' order


FILL = ("funding_bps", "oi_1h_pct", "long_short", "premium_bps", "book_imb_02", "by_long", "stable_7d_pct", "spx_1d_pct",
        "vix", "usd_5d_pct", "fear_greed", "cb_premium_bps", "dvol", xi.GOLD_FEATURE, M2[0])


def count_filled(table: Path, columns: Iterable[str] = FILL) -> Dict[str, object]:
    """Per column the share of the table's rows with a value (%), kept next to it as <table>.fill.json for the
    dashboard's data coverage. One pass over the whole table, once per replay (about a minute for 300 MB)."""
    with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd)
        at = [(c, head.index(c)) for c in columns if c in head]
        n, got = 0, [0] * len(at)
        for row in rd:
            n += 1
            for k, (_c, j) in enumerate(at):
                if j < len(row) and row[j]:
                    got[k] += 1
    out = {"rows": n, "filled": {c: round(100 * g / n, 1) if n else 0.0 for (c, _j), g in zip(at, got)}}
    atomic_write(table.with_name(table.name + ".fill.json"), json.dumps(out))
    return out


# ---------- step 2: every rule on every strategy ----------
def read_table(path: Path) -> Iterator[Tuple[str, str, Row]]:
    """(strategy, coin, {column: number}) per trade; an empty cell is unknown (NaN)."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        names = next(rd, [])[2:]
        for row in rd:
            yield row[0], row[1], {n: float(v) if v else NAN for n, v in zip(names, row[2:])}


def count(rows: Iterable[Tuple[str, str, Row]], coins: set | None = None, moves: dict | None = None,
          costs: dict | None = None, universe: dict | None = None) -> Counts:
    """{(strategy, rule, month "YYYY-MM"): [trades, winners, summed net bps]}, a trade under every rule it answers yes to.
    coins: a set that collects every coin seen, so that the report can name what it is about.
    moves: collects {(strategy, won): (mae_bps values, mfe_bps values)} of the trades whose table has them.
    costs: collects per strategy [trades, summed fixed, summed simulated, then filled and summed per limit wait].
    universe: B155, collects {month "YYYY-MM": the coins with a trade in it}."""
    out: Counts = {}
    months: Dict[int, str] = {}
    for strategy, sym, r in rows:
        if coins is not None:
            coins.add(sym)
        sim = r.get("net_sim_bps", NAN)
        if costs is not None and sim == sim:
            c = costs.setdefault(strategy, [0, 0.0, 0.0, *([0, 0.0] * len(fs.WAITS))])
            c[0] += 1
            c[1] += r.get("fixed_bps", r["net_bps"])
            c[2] += sim
            for k, wait in enumerate(fs.WAITS):
                v = r.get(f"limit{wait}_bps", NAN)
                if v == v:
                    c[3 + 2 * k] += 1
                    c[4 + 2 * k] += v
        if moves is not None and r.get("mae_bps", NAN) == r.get("mae_bps", NAN):   # known: an older table has none
            against, with_ = moves.setdefault((strategy, r["net_bps"] > 0), (array("f"), array("f")))
            against.append(r["mae_bps"])
            with_.append(r["mfe_bps"])
        day = int(r["decision_ms"]) // DAY
        month = months.get(day) or months.setdefault(day, time.strftime("%Y-%m", time.gmtime(day * 86_400)))
        if universe is not None:
            universe.setdefault(month, set()).add(sym)
        net = r["net_bps"]
        for rule, yes in RULES:
            if yes(r):
                c = out.setdefault((strategy, rule, month), [0, 0, 0.0])
                c[0] += 1
                c[1] += net > 0
                c[2] += net
    return out


def _stat(c: list) -> str:
    return f"{c[1] / c[0]:4.0%} winst, {c[2] / c[0] / 100:+.2f}% per trade ({c[0]})" if c[0] else "geen trades"


def _moves(moves: dict, found: List[str]) -> List[str]:
    """Per strategy: how far the middle winner and the middle loser ran against and with the trade."""
    mid = lambda xs: sorted(xs)[len(xs) // 2] / 100  # noqa: E731
    out = []
    for s in found:
        for won, label in ((True, "winners"), (False, "losers")):
            against, with_ = moves.get((s, won)) or ((), ())
            if not len(against):
                continue
            line = (f"  {s if won else '':<12} {label:<10} ({len(against)}): up to {mid(against):.2f}% against the position, "
                    f"up to {mid(with_):.2f}% with the position")
            if not won:
                line += f"; {sum(v >= PLUS_BPS for v in with_) / len(with_):.0%} reached at least {PLUS_BPS / 100:.2f}% in gains during the trade"
            out.append(line)
    return out


def _costs(costs: dict, about: List[str], judged: str) -> List[str]:
    """Per strategy: the same trades with the fixed costs, the simulated ones, and as limit orders."""
    out = ["4. COSTS: FIXED AGAINST SIMULATED (B33). Per strategy, every trade, result per trade after costs.",
           f"  The rules above are judged on the {judged} costs.",
           f"  {'strategy':<12}{'trades':>8}{'fixed':>9}{'simulated':>11}"
           + "".join(f"   | {w} min: filled  per fill per signal" for w in fs.WAITS)]
    for s, c in sorted(costs.items()):
        n = c[0]
        line = f"  {s:<12}{n:>8}{c[1] / n / 100:>+8.2f}%{c[2] / n / 100:>+10.2f}%"
        for k in range(len(fs.WAITS)):
            filled, total = c[3 + 2 * k], c[4 + 2 * k]
            line += f"   | {filled / n:>13.0%} {total / filled / 100 if filled else 0:>+8.2f}% {total / n / 100:>+9.2f}%"
        out.append(line)
    return [*out, "  A limit order that is not filled is a missed trade: it counts as 0 per signal.",
            *(f"  {x}" for x in about),
            "  shortcut: a filled limit order keeps the market trade's exit; a limit order is simulated for the way in only.",
            ""]


def _universe(universe: dict, listed: dict, now_ms: float) -> List[str]:
    """Month by month, the coins in the replay beside the USDT perpetuals Binance had then (listings.json)."""
    gone = [off for _on, off in listed.values() if off < now_ms]
    out = ["COINS PER MONTH (B155). In the replay: coins with at least one trade that month, each only while Binance",
           "  traded it. A listed coin without a signal that month is not counted."]
    if listed:
        since = time.strftime("%Y-%m", time.gmtime(min(gone) / 1000)) if gone else ""
        out += ["  Binance perps: its USDT perpetuals of that month (listings.json). B156: the round downloads every one",
                "  in Binance's archive, also the delisted ones; a gap here is a coin not downloaded yet."
                + (f" The list names no delisting before {since}: earlier months had more." if since else "")]
    else:
        out += ["  Binance's listing dates are not saved yet, so there is nothing to hold these numbers against."]
    for month, coins in sorted(universe.items()):
        line = f"  {month}: {len(coins)} coins in the replay"
        if listed:
            then = [listed[s][1] for s in bc.universe(listed, month)]
            line += f" of {len(then)} Binance perps then; {sum(off < now_ms for off in then)} delisted since"
        out.append(line)
    return out


def report(counts: Counts, source: str, min_trades: int = MIN_TRADES, coins: Iterable[str] = (), skipped: Iterable[str] = (),
           moves: dict | None = None, costs: dict | None = None, about: Iterable[str] = (), judged: str = "fixed",
           universe: dict | None = None, listed: dict | None = None) -> str:
    """The plain-language report. The numbers are facts about replayed trades, not advice.
    coins: the coins in the table; skipped: the coins this run lost. Both are named, so 10 of 15 never looks like all.
    moves: what count() collected about how far the price ran during each trade; none for an older table."""
    coins, skipped = sorted(coins), list(skipped)
    months = sorted({m for _s, _r, m in counts})
    cut = months[int(len(months) * tm.SPLIT)]   # the first 60% of the months, as the trainer splits its period
    by: Dict[Tuple[str, str], Dict[str, list]] = {}
    for (s, rule, m), c in counts.items():
        by.setdefault((s, rule), {})[m] = c
    found = sorted({s for s, _r in by}, key=lambda s: (STRATEGIES.index(s) if s in STRATEGIES else len(STRATEGIES), s))

    def total(s: str, rule: str, keep: Callable[[str], bool]) -> list:
        cs = [c for m, c in by.get((s, rule), {}).items() if keep(m)]
        return [sum(c[k] for c in cs) for k in range(3)]

    passed, table = [], []
    for s in found:
        table.append(f"  {s}")
        for rule, _yes in RULES:
            a, b = total(s, rule, lambda m: m < cut), total(s, rule, lambda m: m >= cut)
            good = a[0] and b[0] and a[2] > 0 and b[2] > 0
            verdict = "nee" if not good else "JA" if min(a[0], b[0]) >= min_trades else "te weinig trades"
            table.append(f"    {rule:<58} eerste deel: {_stat(a):<40} laatste deel: {_stat(b):<40} {verdict}")
            if verdict == "JA":
                years = [(y, total(s, rule, lambda m, y=y: m[:4] == y)) for y in sorted({m[:4] for m in by[(s, rule)]})]
                passed += [f"  {s} | {rule}", f"      eerste deel: {_stat(a)}     laatste deel: {_stat(b)}",
                           "      by year: " + " · ".join(f"{y} {c[2] / c[0] / 100:+.2f}% ({c[0]})" for y, c in years)]
    n = len(found) * len(RULES)
    return "\n".join([
        f"RULE TEST: strategies and rules side by side, generated at {time.strftime('%Y-%m-%d %H:%M')}",
        f"Source: {source}. Months: {months[0]} through {months[-1]}. First part: before {cut}. Last part: from {cut}.",
        *([f"Munten ({len(coins)}): {', '.join(coins)}."] if coins else []),
        *([f"Skipped after an error and excluded from this report: {', '.join(skipped)}."] if skipped else []),
        "Each strategy is replayed separately using the bot's entries and exits, including costs and funding.",
        "A rule asks a yes/no question at entry. A trade counts for the rule only if the answer",
        "is known and the answer is yes.",
        "",
        f"1. PROFITABLE AFTER COSTS IN BOTH PARTS (at least {min_trades} trades per part)",
        *(passed or ["  No strategy and rule combination earned a profit after costs in both parts."]),
        f"  Tested {len(found)} strategies with {len(RULES)} rules each, for {n} combinations. Some can pass by chance.",
        "  Results are more credible with more trades and more consistency across years.",
        "",
        "2. ALL COMBINATIONS",
        *table,
        "",
        *(["3. PRICE MOVEMENT DURING TRADES (from entry, before costs, median for each group)",
           *_moves(moves, found),
           "  These values are known after the trade and are never inputs to a rule or model.",
           ""] if moves else []),
        *(_costs(costs, list(about), judged) if costs else []),
        *([*_universe(universe, listed or {}, time.time() * 1000), ""] if universe else []),
        "NOTES",
        "  - Replay enters on the next candle and uses fixed costs. Actual trades can differ.",
        "  - Replay uses every signal for each strategy. The bot limits concurrent positions.",
        "  - A rule that does well here can be tested in Demo.",
        "  - Snapback and bounce are evaluated in Demo.",
        "  - This is not financial advice.",
        ""])


def main(argv=None) -> int:
    try:
        return _main(argv)
    except MemoryShort as e:   # deferred, not failed: no table, store or part was given up
        print(f"  B360: the replay is deferred: {e}. Nothing was discarded; the next try goes on from here.", flush=True)
        return DEFERRED


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strategies and rules side by side on downloaded Binance candles (read-only).")
    ap.add_argument("--binance", default="2020-01", metavar="YYYY-MM", help="replay from this month on")
    ap.add_argument("--binance-dir", default=str(ROOT / "data" / "klines"),
                    help="the folder with <SYMBOL>/<interval>/<SYMBOL>-<interval>-YYYY-MM.zip, as the trainer reads it")
    ap.add_argument("--extra-dir", default=str(ROOT / "data"), help="the folder that holds fundingRate/, metrics/ and macro/")
    ap.add_argument("--symbols", default="", help="comma list of coins, or alle (default: the bot's coins in the folder)")
    ap.add_argument("--strategies", default=",".join(STRATEGIES), help=f"comma list out of {', '.join((*STRATEGIES, 'ema'))}")
    ap.add_argument("--rule", choices=tuple(EXIT_RULES), default="auto_bodem", help="the exit rule every trade is replayed with")
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--funding-bps-8h", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=1, help="coins replayed at the same time (each takes a processor core)")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of an earlier run: skip the replay, only count the rules")
    ap.add_argument("--costs", choices=("fixed", "sim"), default="fixed",
                    help="judge the rules on the fixed costs, or on the simulated ones (tools/fill_sim.py)")
    ap.add_argument("--logs", default=str(ROOT / "logs"), help="the bot's logs, to calibrate the simulated costs (read only)")
    ap.add_argument("--fixed-calibration", metavar="SHA256", help="require this digest of the saved measured costs")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--full-replay", action="store_true", help="reuse no month of the store (also due monthly or after changed code)")
    ap.add_argument("--check-parity", action="store_true", help="check the store even when the table can be reused")
    ap.add_argument("--round-replay", choices=("full", "reuse"), help="the automatic round's checkpointed replay choice")
    ap.add_argument("--round-start", type=float, help="the automatic round's original start time")
    ap.add_argument("--compass-inputs-sha256", help=argparse.SUPPRESS)
    ap.add_argument("--table-only", action="store_true", help="only the table, without the report over its rules")
    ap.add_argument("--ranking", type=Path, help=argparse.SUPPRESS)   # a Compass round's ranking.json: only its coin-months
    a = ap.parse_args(argv)
    a.months = None
    if a.ranking is not None:
        if a.round_replay != "reuse":
            ap.error("--ranking needs --round-replay reuse")
        a.months = {}
        for month, row in sorted(json.loads(a.ranking.read_text(encoding="utf-8"))["months"].items()):
            for sym in row["coins"]:
                a.months.setdefault(sym, []).append(month)
    if bool(a.round_replay) != (a.round_start is not None):
        ap.error("--round-replay and --round-start travel together")
    if not a.table:
        a.strategies = [x.strip() for x in a.strategies.split(",") if x.strip()]
        if not a.strategies or set(a.strategies) - {*STRATEGIES, "ema"}:
            ap.error(f"--strategies: kies uit {', '.join((*STRATEGIES, 'ema'))}")
    if a.fixed_calibration is not None:
        if a.table:
            ap.error("--fixed-calibration applies only when producing a replay table")
        a.cal = verify_saved_calibration(Path(a.out_dir), a.fixed_calibration)
    if a.compass_inputs_sha256 is not None:
        if a.round_replay != "reuse" or a.table or not a.fixed_calibration:
            ap.error("Compass producer routing requires a round replay with pinned calibration")
        from tools.worker_farm.parity_work import producer_routes

        with producer_routes(ROOT, sys.modules[__name__], Path(a.binance_dir), Path(a.extra_dir),
                             Path(a.out_dir), a.compass_inputs_sha256, a.fixed_calibration):
            return _run(a)
    return _run(a)


def _run(a):
    out, stamp = Path(a.out_dir), time.strftime("%Y%m%d-%H%M")
    out.mkdir(parents=True, exist_ok=True)
    skipped: List[str] = []
    about: List[str] = []
    if a.table:
        table = Path(a.table)
        name = f"{table.name.removeprefix('trades_').removesuffix('.csv.gz')}_{stamp}"
    else:
        strategies = a.strategies
        name = f"{a.rule}_{stamp}"
        table = out / f"trades_{name}{'.csv.gz' if a.months is None else SHORT_TABLE}"
        markets = tm.binance_markets(Path(a.binance_dir), a.symbols)
        previous = rs.read_status(out)
        a.replay_schedule = started, code, full = replay_schedule(a, previous)
        if a.fixed_calibration is None:
            a.cal = fs.measure(Path(a.logs), out)
        full_done = a.round_replay and previous.get("full_s") == started and previous.get("full_code") == code
        reuse = markets and (not full or full_done)
        pins = replay_input_pins(a) if reuse else None
        a.key_made = (pins, replay_key(a, strategies, markets, pins)) if reuse else None   # build_table takes it: 40 GB are read once
        made = made_under(out, a.key_made[1]) if reuse else None
        if full and made and made.name != previous.get("table"):
            made = None   # the checkpoint must prove this round's own full replay finished
        # shortcut: the report of a reused table does not name the coins its replay skipped; keep them in .key if needed
        if made:   # replayed before with this code, these candles and these choices (a round that was stopped)
            if a.fixed_calibration is not None:
                verify_saved_calibration(out, a.fixed_calibration)
            if a.check_parity:
                if recheck_table(a, strategies, markets, made, pins):
                    return 0
                print("  Parity failed; rebuilding the table with the old replay.", flush=True)
                made.with_name(made.name + ".key").unlink(missing_ok=True)
                shutil.rmtree(out / rs.HOME, ignore_errors=True)
                skipped = build_table(a, strategies, table, old_way=True)
            else:
                if replay_input_pins(a) != pins:
                    raise OSError("Replay inputs changed while checking the saved table. Retry with the new inputs.")
                table = made
                if a.months is not None:
                    atomic_write(out / rs.STATUS, json.dumps({**previous, "table": table.name}))
                print(f"Al nagespeeld met deze code en deze koersen: {table.name}; niet opnieuw.", flush=True)
            about = fs.describe(a.cal)
        else:
            print(f"Naspelen met uitstapregel {a.rule}: {', '.join(strategies)}. Per munt en per jaar, {a.workers} tegelijk.", flush=True)
            skipped = build_table(a, strategies, table)
            about = fs.describe(a.cal)
            print(f"  Alle trades bewaard: {table}", flush=True)
        if a.table_only:
            return 3 if skipped else 0
    coins: set = set()
    moves: dict = {}
    costs: dict = {}
    universe: dict = {}
    rows = read_table(table)
    if a.table:
        about = fs.describe(fs.load(out)) if (out / "fill_calibration.json").exists() else []
    if a.costs == "sim":   # every rule counted on the simulated result; a trade without one is left out
        rows = ((s, sym, {**r, "fixed_bps": r["net_bps"], "net_bps": r["net_sim_bps"]}) for s, sym, r in rows
                if r.get("net_sim_bps", NAN) == r.get("net_sim_bps", NAN))
    counts = count(rows, coins, moves, costs, universe)
    if not counts:
        print(f"  The file {table} has no trades. No report was created.", flush=True)
        if skipped and json.loads((table.parent / LEFT_OUT).read_text(encoding="utf-8")).get("deferred"):
            return 3   # B360 retry: a coin deferred for memory still owes its trades: the round retries the left-out coins
        return 1
    # The ledger of rules reads the newest regeltest_*: a few months must not look like the whole history there.
    rep = out / f"{'' if a.months is None else 'compass_'}regeltest_{name}.txt"
    atomic_write(rep, report(counts, table.name, coins=coins, skipped=skipped, moves=moves, costs=costs, about=about,
                          judged="simulated" if a.costs == "sim" else "fixed", universe=universe,
                          listed=bc.listed(Path(a.binance_dir))))
    print(f"  Rapport in gewone taal: {rep}", flush=True)
    if skipped:   # the table is not whole (no .key); the round stops and its next try replays only these
        print(f"  LEFT OUT: {', '.join(skipped)}. The report is about the rest; the table counts as not whole.", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
