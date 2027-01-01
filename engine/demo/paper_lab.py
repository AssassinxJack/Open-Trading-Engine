"""Paper lab: every strategy side by side on OKX's live prices, each with its own $1000 of pretend money.
Read-only: public market data, no key, no account, no orders. OKX Demo Trading is not used.

  .venv\\Scripts\\python.exe tools\\paper_lab.py           carry on where it was
  ... --fresh                                              initialize a new lab only if no history exists

This is what "Demo" on the dashboard starts and stops (dashboard_server.BotControl): it holds Demo's run lock and
leaves when the dashboard asks.

The accounts (new_accounts):
  breakout, accel, snapback, bounce   the bot's own signals (analyst.py, scanner_analyst.py), each three times:
                                      futures with 10x leverage, futures without, and spot (long only, no leverage)
  grid                                on the busiest coin: spot, and futures with 3x (tools/grid_paper.py)
  smart                               futures 10x; it sees every signal of the four above and takes it or leaves it
  breakout, accel on 15m and on 5m    futures 10x: the same signals on the bot's faster exit rules
  breakout btc brake                  futures 10x: the breakout, but no long while BTC stands lower than BRAKE_HOURS ago
  breakout crowd 3of4 and 4of5        futures 10x: the breakout, only while that share of Binance's accounts stands the
                                      other way (crowd_says)
  breakout, accel crowd trend         futures 10x: only while 3 of 4 of Binance's accounts stand the other way AND
                                      the trade goes with BTC's 30-day trend (trend_says): a long while BTC rose more than
                                      TREND_UP, a short while it fell more than TREND_DOWN.
  breakout model, accel model         futures 10x: the twin of "breakout fut 10x" / "accel fut 10x" (same signals, exits and
                                      size) that takes a signal only when the one model the bot uses (models/
                                      lightgbm_all_<rule>.txt) expects more than 0 bps after costs (model_says). Judge each
                                      against its twin. B280: the same twins for up to three newest loadable
                                      challengers (candidate, candidate/queue, XGBoost), named
                                      "<strategy> <folder>-<file hash> fut 10x (unproven)". Same signals, exits, size and leverage.
                                      one more twin pair "<strategy> blend-<hash> fut 10x (unproven)" scores
                                      B270's blend, the average of the champion's and XGBoost's bps, beside the cap.
                                      a pair "champion-<hash>" for the champion file itself, and every model
                                      pair also with " auto_bodem" (the exit the models learned, frozen at the fill
                                      as the replay plans it); the 1-hour ATR ones stay.
                                      also every challenger Training trains (lgbw, lgbr, CatBoost, ExtraTrees,
                                      linear), beside the cap; a missing package or file sits out and board.json's
                                      models_sitting_out says why. The Adaptive Random Forest always sits out.
                                      They never qualify for Live. A missing file stops new trades; open ones keep
                                      their normal exits. A model Demo cannot read sits out with a logged reason.
                                      shortcut: the model learned from trades closed by the exit rule
                                      auto_bodem; the lab closes them with its 1-hour ATR rule (B289's auto_bodem
                                      twins test the other). TimesFM is Live's own
                                      forecast (B72, live_forecast: unknown while Live does not run or does not watch
                                      that market); every other input comes from the bot's own reader with Live's
                                      sources (live_inputs.LiveInputs, public, no key; new_inputs).
  ... · opposite close                 B238: twins of "live mirror", "accel cow loose fut 10x" and "accel 5m fut 10x" that
                                      copy their entries and also close at the first qualifying opposite signal (B237's
                                      rule); each against its control in opposite_twins.json (twin_step, twin_report)
  breakout, accel limit 1min and 5min futures 10x: that signal, entered with a limit order that rests at the bid (a
                                      sell: at the ask) for that long, instead of a market order (rest_order). Watching
                                      only: Live has no limit orders.
Markets: the MARKETS busiest crypto X-Perps that also trade on spot against USDC. Few on purpose: the Live bot asks
OKX from the same address, and this must not get in its way.

A signal is read once a minute from the closed 1-minute candles of the futures market. Whoever takes it buys at the
ask (sells at the bid) of its own market. Size: MARGIN_PCT of the account as margin, times the leverage, as the bot
sizes. Exits: breakout and accel use the bot's ATR rules (config.EXIT_RULES, the stop at most 6% away): the 1-hour
rule (stop 3 ATR, stop to entry after 1.5, profit at 3), and on their own accounts the 15-minute rule (3, 2, 8) and
the 5-minute rule (4, 3, 8). Not the bot's "auto" choice between them, and not its bottom/top target. Snapback and
bounce bring their own stop, target and time limit. A stop fills at the price seen (worse than
the stop when the price jumped), a target at the target. Fees: FEE per side; a limit order that filled pays
MAKER_FEE on its way in, and leaves like every other position, at the market.

Learning (the smart account): when a signal comes, the lab asks OKX how many accounts are long against short for that
coin (and where that stands in the coin's own last 30 days) and which side of the order book is heavier. Those two
words, with the strategy and the direction, are the "situation". Every closed trade of a strategy's futures-10x
account is added to its situation's score. Smart takes a signal while its situation has fewer than LEARN_MIN trades,
and after that only when those trades averaged a profit after costs.
first it asks the shared store (tools/experience.py: Live's and the paper lab's closed trades together, per
situation in words made from Binance's crowd and order book, data/experience/learn.json). With LEARN_MIN trades or more
there it follows their average, pooled or each source weighed equally (SHARED), and says how many came from each;
else its own table as above. Paper only: nothing here changes Live.

What the dashboard's Demo page shows comes from logs/paper_lab, which it reads as Demo's desk folder:
  board.json                     the scoreboard, every open position and what was learned (dashboard_data._paper_lab)
  logs/demo/decisions.jsonl      every look at the market and every trade, told as the six bots tell it
  logs/demo/closed_trades.json   the last 300 closed trades
  trades.jsonl                   ordinary closes (B32/B67), with net_after_funding when applicable
  experiment_trades.jsonl        exploratory and retirement closes, with settlement-inclusive net
  signal_rows.jsonl              every signal with the whole row of inputs, as Live's signal_row (job 7, keep_row)
Futures funding uses public realized rates and historical mark prices at settlement.
shortcut: the spot fee is OKX's list price (0.1%); put the real one in FEE when it is known.
Prices are sampled every 5 seconds. After a longer gap, closed minute candles recover missed exits where available.
shortcut: a resting limit order counts as filled only once the market went through its price (fill_orders); a real one
also fills on a touch, so the true share is higher. To upgrade: read OKX's public trades while an order rests, which
costs requests from the address Live uses.
shortcut: MAKER_FEE is OKX's list price for a regular user (0.02%), not checked for the owner's contract kind.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
import logging
import math
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from functools import partial
from pathlib import Path

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from engine.risk import limits  # noqa: E402
from engine.demo import account_removal, compass_journal, places, round_accounts, selector_allocation, selector_models, selector_observations  # noqa: E402
from engine.learning import demo_selector_replacement  # noqa: E402
import grid_paper as grid  # noqa: E402
import paper_book  # noqa: E402
import paper_experiments as experiments  # noqa: E402
import demo_inactivity as inactivity  # noqa: E402  B186: per-account counters for "a day without a trade" (a side effect on the account only)
import demo_equity  # noqa: E402  B190: marked equity history of each B179 experimental version
import version_trace  # noqa: E402  B233: freeze -> offer -> admission -> first ENTER/SKIP per version
import fill_sim as fs  # noqa: E402  B137: Live's real slippage and fees (logs/training/fill_calibration.json)
import desk_db  # noqa: E402  B138: data/desk.db, written beside the files
from log_io import append_jsonl, flush_jsonl, read_jsonl  # noqa: E402
from state import PROMOTION_JOURNAL, atomic_write, settled_pair  # noqa: E402
import runlock  # noqa: E402  the bots' own "one per environment" lock and stop request; it reads no settings
from analyst import LONG, NO_TRADE, SHORT, Analyst, AnalystConfig  # noqa: E402
from risk import BAR_MS, FAR_BARS, compute_required_stop, milk_stop, time_exit_due  # noqa: E402
import live_mirror  # noqa: E402  B147: Live's own decisions, read from Live's log, and the pairs table
from config import DEFAULTS, EXIT_RULES  # noqa: E402  the bot's own stop and target distances per candle size; reads no settings
from stream import MarketStream  # noqa: E402  B158: prices and 1m candles from OKX's public stream
from okx_client import OkxError, public_get  # noqa: E402  B157: the same request spacing as Live, across both
from crowd import lookup as binance_crowd  # noqa: E402  Binance's public account ratio, as the bot observes it; no key
from logger import DeskLogger  # noqa: E402  the bots' own log writer, so the dashboard reads the lab like a bot
from adaptation import DOWN, MOODS, TRENDS, UP, WILD_AT  # noqa: E402  B131: the situations' bands
from live_inputs import DECIDE_AT_S, SOURCES, LiveInputs  # noqa: E402  Binance's public figures for the one model, as the bot reads them
import assist  # noqa: E402  one_model_vector and for_model: the one model gets what the bot would give it
import experience  # noqa: E402  B67: the shared store's situation words
from scanner_analyst import (AccelConfig, BounceConfig, SnapbackConfig, accel_candles, accel_signal, bounce_signal,  # noqa: E402
                             snapback_signal)
import b275_strategies  # noqa: E402  B275: the four new strategies, same functions as the replay
import adaptive_exit  # noqa: E402  B283: the frozen exit pick, the same function as the replay
import opposite_exit  # noqa: E402  B283: the first opposite signal, the same function as the replay
import three_level  # noqa: E402  B310: the three-level model's own account, its static control, its self-adjustment
import outcomes as outcome_table  # noqa: E402  B283: the adaptive account applies the chosen variant's risk settings
import backtest as bt  # noqa: E402  B289: the replay's own ema crosses
from scanner_analyst import trend_long_signals, trend_short_signals  # noqa: E402  B289: the replay's trend entries
from engine.strategies import model_entries, new_rules  # noqa: E402
import cmom  # noqa: E402  B292: the replay's own CMOM ranking, legs and weights

OUT = ROOT / "logs" / "paper_lab"
HOST = "https://eea.okx.com"   # public, no key; the host the bots use too
MONEY = 1000.0
ROUND_LEVERAGE = 10
MARKETS = 6
POLL_S = 5.0
MINUTE_MS, EXIT_GAP_MS, GAP_CANDLE_LIMIT = 60_000, 90_000, 300
MIRROR = "live mirror"   # the account that repeats Live's own decisions (tools/live_mirror.py)
LIVE_LOG = ROOT / "logs" / "live" / "decisions.jsonl"   # read only, never written
LIVE_CLOSED = ROOT / "logs" / "live" / "closed_trades.json"   # Live's own closed trades, for the pairs table
TWIN, OPPOSITE = " · opposite close", "opposite signal"   # the twins' name ending and their extra exit
TWINS = (MIRROR, "accel cow loose fut 10x", "accel 5m fut 10x")   # Accounts with opposite-signal twins.
TWIN_KEEP = 5000               # episodes kept per twin for the table; the totals count every one
SCAN_AT_S = DECIDE_AT_S        # seconds into the minute, the same moment as Live (live_inputs.DECIDE_AT_S); the
#                                OKX requests of both are spaced by one shared pacer (okx_client, B157)
FEE = {"fut": fs.TAKER_BPS / 1e4, "spot": 0.001}   # per side
MAKER_FEE = fs.MAKER_BPS / 1e4             # the way in of a futures limit order that rested
MARGIN_PCT = 0.08 / 3          # of the account per position, as the bot: 8% at 3x
MIN_SCORE = 0.30               # the Live bot wants 0.60 after costs; lower here so the lab gets enough trades to learn from
LEARN_MIN = 20                 # trades in a situation before smart trusts their average
SHARED = "pooled"              # the shared store's sources pooled; "equal" weighs Live's and paper's averages the same
COOLDOWN_MS = 300_000          # after an exit, per account and coin, as the bot
GRID_STEP_PCT, GRID_SLOTS = 0.5, 20
SIGNALS = ("breakout", "accel", "snapback", "bounce")
REPLAY_ONLY = ("trend_long", "trend_short", "ema5", "ema")   # Training's other strategies; each trades only on its own account
FIVE_MS = 300_000
ATR_RULES = {"1H": "atr_1u", "15m": "atr_15m", "5m": "atr_5m"}   # candle size -> the bot's exit rule of that size
MAX_STOP = 0.06                # no stop further away than this, as the bot
BRAKE_HOURS = 4                # the "btc brake" account takes no long while BTC stands lower than this many hours ago
MODEL_RULE = "auto_bodem"      # shortcut: the exit rule Live runs with, by hand: the lab reads no settings; follow Live
SELECTOR_ACCOUNTS = {"lightgbm": "LightGBM"}   # new selector accounts are the champion only
CROWD_FRESH_MS = 15 * 60_000   # an older crowd number counts as unknown, as in the replay (extra_inputs.FRESH)
# U13's trend, BTC over its last 30 full UTC days; its borders were fixed on the replay's first part and not moved
TREND_DAYS, TREND_UP, TREND_DOWN = 30, 0.129, -0.043
DAY_MS = 86_400_000
EXPERIMENT_STRATEGIES = frozenset(("breakout", "accel"))   # the strategy search offers accel versions too
REPLACEMENT_STRATEGIES = demo_selector_replacement.STRATEGIES
TRAINING_WINDOW = bt.WINDOW               # read from the replay and the outcome table, never copied
OUTCOME_COST_BPS = outcome_table.COST    # the cut itself: experiment_analyst(), config.DEFAULTS like Training
CELL_INPUTS = frozenset(("side", "btc_30d_pct", "btc_wild"))
EXPERIMENT_INPUTS = frozenset((*assist.ONE_MODEL_INPUTS, "btc_wild", "exit_variant", "coin_group"))
RESTART_MARK_S = 10 * 3600     # the dashboard reads the last 20,000 log lines and needs the run's first line among them
now_ms, save = grid.now_ms, grid.save


# ---------- OKX's public market data ----------
def get(path, **params):
    """One public request, spaced with Live's through okx_client.public_get (B157: one bucket per endpoint across
    both processes, a cooldown after 50011). A refusal stays a ValueError, as every caller here expects."""
    def fetch():
        req = urllib.request.Request(HOST + path + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "Mozilla/5.0"})
        body = json.load(urllib.request.urlopen(req, timeout=10))
        if body.get("code") != "0":
            raise OkxError(str(body.get("code")), body.get("msg") or "OKX refused", path=path)
        return body["data"]
    try:
        return public_get(path, fetch)
    except OkxError as exc:
        raise ValueError(exc.msg or "OKX refused") from exc


def pick_markets():
    """The busiest crypto X-Perps that also trade on spot against USDC: [{"coin", "fut", "spot"}]."""
    crypto = xperp_ticks()
    spot = {d["instId"] for d in get("/api/v5/market/tickers", instType="SPOT")}
    rows = sorted((d for d in get("/api/v5/market/tickers", instType="FUTURES") if d["instId"] in crypto),
                  key=lambda d: -float(d.get("volCcy24h") or 0) * float(d.get("last") or 0))
    coins = [(d["instId"].split("-")[0], d["instId"]) for d in rows]
    return [{"coin": c, "fut": inst, "spot": f"{c}-USDC", "tick": crypto[inst]} for c, inst in coins
            if f"{c}-USDC" in spot][:MARKETS]


def xperp_ticks():
    """{instId: tick size} of OKX's live crypto X-perps. B413: Demo puts a B277 stop on the same tick grid Live's
    order needs (live_copy.on_grid)."""
    return {d["instId"]: float(d["tickSz"]) if _finite(d.get("tickSz")) else None
            for d in get("/api/v5/public/instruments", instType="FUTURES")
            if d.get("ruleType") == "xperp" and str(d.get("instCategory")) == "1" and d.get("state") == "live"}


def xperps():
    """{coin: {"coin", "fut", "spot"}} of OKX's live crypto X-perps (as pick_markets reads them), the busiest when a
    coin has more than one, with its USDC spot pair or None (the spot accounts then leave that coin out)."""
    crypto = xperp_ticks()
    spot = {d["instId"] for d in get("/api/v5/market/tickers", instType="SPOT")}
    rows = sorted((d for d in get("/api/v5/market/tickers", instType="FUTURES") if d["instId"] in crypto),
                  key=lambda d: -float(d.get("volCcy24h") or 0) * float(d.get("last") or 0))
    out = {}
    for d in rows:
        c = d["instId"].split("-")[0]
        out.setdefault(c, {"coin": c, "fut": d["instId"], "spot": f"{c}-USDC" if f"{c}-USDC" in spot else None,
                           "tick": crypto[d["instId"]]})
    return out


def demo_markets(saved, held=()):
    """Demo trades Training's coins (download_binance.training_coins, the list learning_round keeps the replay on),
    each on its OKX X-perp: the saved markets first, in their order (the grid trades the first), then the new ones by
    name. A saved coin Training dropped stays only while an account holds it. Returns (markets, [why a Training coin
    has no Demo market]). No candles folder here (a test, the dev copy) or OKX's list unreadable: the saved markets."""
    import download_binance
    from live_inputs import RENAMED
    back, klines = {v: k for k, v in RENAMED.items()}, ROOT / "data" / "klines"
    coins = sorted({back.get(s, s[:-4]) for s in download_binance.training_coins(klines)
                    if s.endswith("USDT")}) if klines.is_dir() else []
    if not coins:
        return saved, []
    try:
        found = xperps()
    except Exception as error:  # noqa: BLE001  busy or offline: the saved coins this run
        return saved, [f"OKX's list of markets could not be read ({type(error).__name__}): Demo keeps its saved coins"]
    keep = [m for m in saved if m["coin"] in coins or m["coin"] in held]
    for m in keep:   # a saved market learns its tick size
        if (found.get(m["coin"]) or {}).get("fut") == m["fut"] and found[m["coin"]].get("tick"):
            m["tick"] = found[m["coin"]]["tick"]
    have = {m["coin"] for m in keep}
    return (keep + [found[c] for c in coins if c in found and c not in have],
            [f"{c}: OKX has no X-perp for it" for c in coins if c not in found and c not in have])


LIVE_COINS = set()   # set by load_books; a close on one of these also counts in the account's live_coins


def count_live(a, coin, net):
    """The account's result on Live's coins alone, beside its result on every coin."""
    if coin in LIVE_COINS:
        live = a.setdefault("live_coins", {"trades": 0, "wins": 0, "net": 0.0})
        live.update(trades=live["trades"] + 1, wins=live["wins"] + (net > 0), net=live["net"] + net)


STREAM = None   # the lab's MarketStream while run() runs; None: every price and candle is asked for
STREAM_BARS = ("1m", "5m")   # ema5's 5m candles come from the stream too (one REST read to seed each market)


class Quotes(dict):
    """Keep the original paper marks and track which prices have a fresh executable touch."""
    def __init__(self):
        super().__init__()
        self.touches = {}

    def add(self, iid, row):
        last, bid, ask = (float(row.get(k) or 0) for k in ("last", "bidPx", "askPx"))
        if last > 0:
            self[iid] = (last, bid if row.get("bidPx") else last, ask if row.get("askPx") else last)
            if 0 < bid <= ask < math.inf and math.isfinite(last):
                try:
                    self.touches[iid] = int(row.get("ts") or 0)
                except (TypeError, ValueError):
                    pass


def executable_quote(px, inst, now):
    stamp = getattr(px, "touches", {}).get(inst, 0)
    return px.get(inst) if 0 <= now - stamp <= 2 * POLL_S * 1000 and stamp else None


def prices(markets):
    """{instId: (last, bid, ask)} for the lab's futures and spot markets: from the stream when it has every
    one of them, else in two requests."""
    want, out = {m[k] for m in markets for k in ("fut", "spot")} - {None}, Quotes()
    if STREAM is not None and want:
        STREAM.watch(want)   # the lab's markets and the Live Mirror's coins; the same set again changes nothing
    got = STREAM.rows("tickers", sorted(want)) if STREAM is not None and want else None
    if got is not None:
        for iid, d in got.items():
            out.add(iid, d)
        return out
    for kind in ("FUTURES", "SPOT"):
        for d in get("/api/v5/market/tickers", instType=kind):
            if d["instId"] in want:
                out.add(d["instId"], d)
    return out


def candles(inst, bar, limit):
    """Closed candles, oldest first. B158: 1m candles from the stream when it can vouch for them; a request seeds it."""
    streamed = STREAM is not None and bar in STREAM_BARS   # 5m too, as Live's own scan
    rows = STREAM.candles(inst, bar, int(limit)) if streamed else None
    if rows is None:
        rows = get("/api/v5/market/candles", instId=inst, bar=bar, limit=limit)
        if streamed:
            STREAM.seed(inst, bar, rows)
    return closed_candles(rows)


def closed_candles(rows):
    return sorted(({"ts": int(r[0]), "o": float(r[1]), "h": float(r[2]), "l": float(r[3]), "c": float(r[4]),
                    "vol": float(r[5]), "base_volume": r[6], "confirm": "1"} for r in rows if r[8] == "1"),
                  key=lambda b: b["ts"])


def keep_history(cache, inst, names, cutoff, minutes, hours, inputs=None):
    """The closed bars some entries need beyond a normal pass: this UTC day's minutes or the last 1,440, and more hours than
    a pass reads. Kept once per coin for every account, from what the pass read anyway; fetch_history gets the rest.
    inputs: the LiveInputs that must keep what an entry reads beside candles."""
    kept, late, wanted = (cache.setdefault(key, {}) for key in ("entry_bars", "entry_late", "entry_wanted"))
    if inputs is not None:
        inputs.entry_needs = frozenset(model_entries.OUTSIDE[name] for name in names if name in model_entries.OUTSIDE)
    back = max((model_entries.HOURS_BACK.get(name, 0) for name in names), default=0)
    for step, start, rows in (
            (MINUTE_MS, model_entries.minutes_from(names, cutoff), minutes),
            (BAR_MS["1H"], (cutoff // BAR_MS["1H"] - back) * BAR_MS["1H"] if back >= BAR_READS[0][3] else None, hours)):
        if start is not None and rows:
            key = inst, step
            found = {b["ts"]: b for part in (late.pop(key, ()), kept.get(key, ()), rows) for b in part if b["ts"] >= start}
            kept[key] = [found[ts] for ts in sorted(found)]
            wanted.pop(key, None)
            if len(found) <= (rows[-1]["ts"] - start) // step:
                wanted[key] = start, rows[-1]["ts"]


def entry_history(cache, inst, inputs=None):
    """older(kind, start, end) for compass_signals, from what is kept. It never asks OKX or Binance: without those bars the
    entry that needs them sits the minute out."""
    kept, quarter = cache.get("entry_bars", {}), model_entries.rules.QUARTER

    def older(kind, start, end):
        if isinstance(kind, str):
            return inputs.entry_rows(kind, inst, start, end) if inputs is not None else []
        rows = [b for b in kept.get((inst, MINUTE_MS if kind == quarter else kind), ()) if start <= b["ts"] < end]
        return model_entries.rules.quarters(rows) if kind == quarter else rows
    if inputs is not None:   # the strategies on whole hours, days and weeks, from the hours LiveInputs.own_hour read
        older.fresh = lambda names, cutoff, price: inputs.own_signals(inst, names, cutoff, price)
    return older


def fetch_history(cache, fetch=get):
    """After the decisions, on its own thread: ask OKX for the bars keep_history misses (after a restart or a long gap).
    The next pass picks them up. Demo and Live use this one reader; it is public and holds no key."""
    asked, late, running = cache.setdefault("entry_asked", {}), cache.setdefault("entry_late", {}), cache.get("entry_thread")
    wanted = {key: span for key, span in cache.get("entry_wanted", {}).items() if now_ms() - asked.get(key, 0) >= FAST_RETRY_MS}
    if not wanted or running and running.is_alive():
        return

    def run():
        for (inst, step), (start, end) in wanted.items():
            asked[inst, step], rows = now_ms(), []
            try:
                while end > start and (page := closed_candles(fetch("/api/v5/market/candles", instId=inst, after=end, limit=300,
                                                                    bar="1m" if step == MINUTE_MS else "1H"))) and page[0]["ts"] < end:
                    rows, end = page + rows, page[0]["ts"]
            except Exception:  # noqa: BLE001  busy or a dropped line: what came counts, the rest is asked again later
                pass
            late[inst, step] = rows
    cache["entry_thread"] = threading.Thread(target=run, name="entry-history", daemon=True)
    cache["entry_thread"].start()


_REAL = (prices, candles)   # the stream serves only these two


def crowd(coin):
    """Accounts long against accounts short on OKX for this coin, and the share of the last 30 days' hours in which
    that number was lower: (ratio, rank)."""
    vals = [float(r[1]) for r in get("/api/v5/rubik/stat/contracts/long-short-account-ratio", ccy=coin, period="1H")]
    return vals[0], sum(1 for v in vals if v < vals[0]) / len(vals)   # newest first


def book(inst):
    """The buyers' share of what rests in the 20 nearest prices on each side of the order book."""
    d = get("/api/v5/market/books", instId=inst, sz=20)[0]
    bids, asks = sum(float(r[1]) for r in d["bids"]), sum(float(r[1]) for r in d["asks"])
    return bids / (bids + asks) if bids + asks else None


def situation(m, cache, now):
    """Two words for the moment a signal comes, asked on the spot: where the crowd stands and which side of the order
    book is heavier. Returns (crowd word, book word, a line for the log)."""
    seen = cache.get(m["coin"])
    if not seen or now - seen[0] > 600_000:   # the crowd number moves slowly and OKX limits how often it is asked
        try:
            seen = (now, *crowd(m["coin"]))
        except Exception:  # noqa: BLE001  OKX keeps it for the larger coins only: the lab goes on without it
            seen = (now, None, None)
        cache[m["coin"]] = seen
    _at, ratio, rank = seen
    cw = "crowd unknown" if rank is None else "few longs" if rank < 1 / 3 else "usual longs" if rank < 2 / 3 else "many longs"
    try:
        share = book(m["fut"])
    except Exception:  # noqa: BLE001
        share = None
    bw = "book unknown" if share is None else "more sellers" if share < 0.45 else "balanced" if share <= 0.55 else "more buyers"
    return cw, bw, ((f"long/short {ratio:.2f} ({cw})" if ratio else cw)
                    + (f", buyers hold {share:.0%} of the order book ({bw})" if share is not None else f", {bw}"))


# ---------- signals ----------
def atr(bars, n=14):
    pairs = list(zip(bars[-n - 1:-1], bars[-n:]))
    if len(pairs) < n:
        return None
    return sum(max(b["h"] - b["l"], abs(b["h"] - p["c"]), abs(b["l"] - p["c"])) for p, b in pairs) / n


def to_5m(c1):
    """Whole five-minute candles out of the one-minute ones."""
    out = []
    for b in c1:
        start = b["ts"] - b["ts"] % 300_000
        if out and out[-1]["ts"] == start:
            last = out[-1]
            last.update(h=max(last["h"], b["h"]), l=min(last["l"], b["l"]), c=b["c"], vol=last["vol"] + b["vol"], n=last["n"] + 1)
        else:
            out.append({"ts": start, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "vol": b["vol"], "n": 1})
    return [b for b in out if b["n"] == 5]


def atr_exits(bars, px):
    """The bot's ATR exit rule per candle size (config.EXIT_RULES), as distances from this price: {"1H": exit, ...}.
    A size without enough candles is left out."""
    out = {}
    for bar, rule in ATR_RULES.items():
        a, r = atr(bars.get(bar) or []), EXIT_RULES[rule]
        if a and px:
            out[bar] = {"stop": min(r["atr_init_mult"] * a / px, MAX_STOP), "tp": r["atr_take_profit_mult"] * a / px,
                        "be": r["atr_breakeven_mult"] * a / px, "hold_min": None}
    return out


def read_signals(inst, c1, bars, now, vol=None, extra=None):
    """What each strategy makes of this minute: {strategy: {"action", "score", "reason", "exit"}}. exit holds the stop,
    target and stop-to-entry distances as fractions of the entry price, and the time limit in minutes (or None).
    bars: the closed 1H and 15m candles. A signal without exits of its own (breakout, accel) also gets "exits": one
    per candle size, for the accounts that run it on another size than the hour. vol: Binance's 1-minute
    volume by minute, which accel reads on Live and in training; None keeps the candles' own volume."""
    c5, c1h = to_5m(c1), bars.get("1H") or []
    p = Analyst(AnalystConfig(min_score=MIN_SCORE)).evaluate({"inst_id": inst, "ts": now, "candles": c1})
    out = {"breakout": {"action": p.action, "score": p.score, "reason": p.reason,
                        "raw_score": (p.components or {}).get("technical_score", p.score)},   # the one model's raw_score
           "accel": accel_signal(c1 if vol is None else accel_candles(c1, {"binance_vol_1m": vol}), c5, None, AccelConfig()),
           "snapback": snapback_signal(c1, SnapbackConfig()),
           "bounce": bounce_signal(c1, BounceConfig(), min(b["l"] for b in c1h[-24:]) if len(c1h) >= 24 else None)}
    out.update(b275_strategies.latest(bars.get("1H") or [], bars.get("1D") or [], extra))
    out.update(replay_only_signals(c1, bars.get("5m") or [], now))
    by_size = atr_exits({**bars, "5m": c5}, c1[-1]["c"] if c1 else 0)
    for s in out.values():
        own = (s.get("components") or {}).get("exit")
        if own:
            s["exit"] = {"stop": own["initial_stop_pct"], "tp": own["take_profit_pct"], "be": own["breakeven_trigger_pct"],
                         "hold_min": own["max_hold_minutes"]}
        elif "1H" in by_size:
            s["exit"], s["exits"] = by_size["1H"], by_size
    return out


def replay_only_signals(c1, c5, now):
    """Trend_long, trend_short (the replay's trend_signals on the 1m closes, at OUTCOME_COST_BPS) and ema5 (the
    replay's EMA 9/21 cross on closed 5m bars, warm-up bt.WINDOW bars). A signal only on the bar that just closed.
    ema5 also carries cross_close: Training closes an ema5 trade at the close of the bar where the opposite cross shows."""
    cutoff = now // MINUTE_MS * MINUTE_MS
    out = {}
    last = len(c1) - 1
    for name, find, action in (("trend_long", trend_long_signals, LONG), ("trend_short", trend_short_signals, SHORT)):
        hit = last >= 0 and c1[last]["ts"] + MINUTE_MS == cutoff and last in find(c1, OUTCOME_COST_BPS)
        out[name] = {"action": action if hit else NO_TRADE, "score": 1.0 if hit else 0.0, "raw_score": 1.0 if hit else 0.0,
                     "reason": f"{name}: the 5m trend qualified" if hit else f"{name}: no new trend"}
    cross_1m = bt.ema_crosses(c1).get(last) if c1 and c1[-1]["ts"] + MINUTE_MS == cutoff else None
    out["ema"] = {"action": cross_1m or NO_TRADE, "score": bt.EMA_SCORE if cross_1m else 0.0,
                  "raw_score": bt.EMA_SCORE if cross_1m else 0.0, "reason": "1m EMA 9/21 cross"}
    closed = [b for b in c5 if b["ts"] + FIVE_MS <= cutoff]
    cross = bt.ema_crosses(closed).get(len(closed) - 1) if closed and closed[-1]["ts"] + FIVE_MS == cutoff else None
    out["ema5"] = {"action": cross or NO_TRADE, "score": bt.EMA_SCORE if cross else 0.0,
                   "raw_score": bt.EMA_SCORE if cross else 0.0,
                   "reason": f"ema5: EMA 9/21 crossed {'up' if cross == LONG else 'down'}" if cross else "ema5: no cross",
                   **({"cross_close": float(closed[-1]["c"])} if cross else {})}
    return out


def _read(inst, c1, bars, now, vol, extra):
    """extra is the B275 funding read. A stand-in that does not take it is called without it, so older tests keep working."""
    try:
        takes = "extra" in inspect.signature(read_signals).parameters
    except (TypeError, ValueError):
        takes = False
    if takes:
        return read_signals(inst, c1, bars, now, vol, extra=extra)
    return read_signals(inst, c1, bars, now, vol)


def exit_for(a, sig):
    """The exits this account trades the signal with: its own candle size where the signal has one."""
    return (sig.get("exits") or {}).get(a.get("bar") or "1H") if "exits" in sig else sig.get("exit")


# ---------- the accounts ----------
def new_accounts():
    acc = [{"name": f"{s} {label}", "strategy": s, "market": market, "lev": lev} for s in SIGNALS
           for label, market, lev in (("fut 10x", "fut", 10), ("fut 1x", "fut", 1), ("spot", "spot", 1))]
    acc += [{"name": "grid spot", "strategy": "grid", "market": "spot", "lev": 1},
            {"name": "grid fut 3x", "strategy": "grid", "market": "fut", "lev": 3},
            {"name": "smart fut 10x", "strategy": "smart", "market": "fut", "lev": 10}]
    # Compare faster exit rules on the same signals.
    acc += [{"name": f"{s} {bar} fut 10x", "strategy": s, "market": "fut", "lev": 10, "bar": bar}
            for s in ("breakout", "accel") for bar in ("15m", "5m")]
    # Compare a breakout variant that avoids longs when BTC is falling.
    acc += [{"name": "breakout btc brake fut 10x", "strategy": "breakout", "market": "fut", "lev": 10, "brake": True}]
    # Replay breakouts only when the crowd stands strongly against the trade.
    acc += [{"name": f"breakout crowd {label} fut 10x", "strategy": "breakout", "market": "fut", "lev": 10, "against": share}
            for label, share in (("3of4", 0.75), ("4of5", 0.80))]
    # Combine the crowd filter with the 30-day BTC trend.
    acc += [{"name": f"{s} crowd trend fut 10x", "strategy": s, "market": "fut", "lev": 10, "against": 0.75, "trend": True}
            for s in ("breakout", "accel")]
    # the breakout entered with a resting limit order: how often does it fill, and what does a trade bring then, against
    # Compare with the baseline breakout account. Exits still fill at market.
    # The model-filtered twin takes signals with positive expected results.
    acc += [{"name": f"{s} model fut 10x", "strategy": s, "market": "fut", "lev": 10, "model": True, "taken": 0, "left": 0}
            for s in ("breakout", "accel")]
    # same twins, a different model file. At most three challengers, newest file first.
    picked, skipped = discover_challengers(ROOT / "models")
    # each one also with auto_bodem, the exit every model learned (its replay labels); the 1-hour ATR ones stay
    for spec in picked:
        pin = {"model_path": spec["path"], "model_kind": spec["kind"], "model_hash": spec["hash"],
               **({"champion_path": spec["champion"], "champion_hash": spec["champion_hash"]} if spec.get("champion") else {})}
        try:
            pin.update(freeze_model_account(pin))
            loaded, why = load_challenger(challenger_spec(pin))
        except (OSError, ValueError, LookupError) as error:
            loaded, why = None, f"{MODEL_ARTIFACT_CHANGED} ({type(error).__name__})"
        if loaded is None:
            skipped.append(f"{spec['tag']} sits out: {why}")
            continue
        acc += [{"name": f"{s} {spec['tag']}{twin} fut 10x (unproven)", "strategy": s, "market": "fut", "lev": 10,
                 "model": True, "unproven": True, "challenger": True, "taken": 0, "left": 0,
                 **pin, **({"exit_variant": MODEL_RULE} if twin else {})}
                for s in spec.get("strategies", ("breakout", "accel"))
                for twin in (("", f" {MODEL_RULE}") if s in ("breakout", "accel") else ("",))]
        # Run the champion breakout with the plain hourly exit.
        acc += [{**a, "name": f"breakout {spec['tag']} atr_1u fut 10x (exit test)", "exit_variant": "atr_1u", "exit_test": True}
                for a in acc if spec["tag"].startswith("champion-") and a["name"] == f"breakout {spec['tag']} {MODEL_RULE} fut 10x (unproven)"]
        # The model judges every signal of its strategies in one account,
        # one position per coin, so Live can copy exactly that. The hourly B275 four and CMOM have exits of their own.
        plays = [s for s in spec.get("strategies", ("breakout", "accel")) if s not in b275_strategies.NAMES and s != "cmom"]
        acc += [{"name": f"all {spec['tag']} {MODEL_RULE} fut 10x (unproven)", "strategy": "all", "strategies": plays, "market": "fut",
                 "lev": 10, "model": True, "unproven": True, "challenger": True, "taken": 0, "left": 0, **pin, "exit_variant": MODEL_RULE}]
    SAT_OUT[:] = skipped
    for reason in skipped:
        print(reason, flush=True)
    acc += [{"name": f"{s} limit {label} fut 10x", "strategy": s, "market": "fut", "lev": 10, "wait_ms": ms,
             "orders": [], "placed": 0, "filled": 0} for s in ("breakout", "accel")
            for label, ms in (("1min", 60_000), ("5min", 300_000))]
    # Cow Milker adds a lock and giveback to the exits on the same signals,
    # and breakout and accel with a tighter and a looser setting; every account above stays as it is
    cow = {k: EXIT_RULES["cow_milker"][k] for k in ("milk_cost_bps", "milk_trigger_bps", "milk_lock_bps", "milk_giveback")}
    acc += [{"name": f"{s} cow fut 10x", "strategy": s, "market": "fut", "lev": 10, "milk": dict(cow)} for s in SIGNALS]
    acc += [{"name": f"{s} cow {label} fut 10x", "strategy": s, "market": "fut", "lev": 10, "milk": {**cow, **more}}
            for s in ("breakout", "accel") for label, more in (
                ("tight", {"milk_trigger_bps": 5.0, "milk_lock_bps": 3.0, "milk_giveback": 0.35}),
                ("loose", {"milk_trigger_bps": 30.0, "milk_lock_bps": 10.0, "milk_giveback": 0.6}))]
    # The tight Cow Milker exit caps the first stop distance at 0.5%, with its own lock and trail.
    tight = EXIT_RULES["cow_milker_tight"]
    acc += [{"name": "cow milker tight loss", "strategy": "breakout", "market": "fut", "lev": 10,
             "milk": {k: tight[k] for k in cow}, "stop_cap": tight["first_stop_cap_pct"]}]
    acc += [{"name": "switch fut 10x", "strategy": "switch", "market": "fut", "lev": 10}]   # the situation switch
    # one Demo account each, same market, leverage and hour exit as "breakout fut 10x". Not a Live choice.
    acc += [{"name": f"{s} fut 10x", "strategy": s, "market": "fut", "lev": 10, "bar": "1H"} for s in b275_strategies.NAMES]
    # added accounts only. Every account above keeps its name. These never qualify for Live.
    if adaptive_exit.DEMO_ACCOUNT.get("on"):
        acc.append(dict(adaptive_exit.DEMO_ACCOUNT))
    acc.append({"name": "breakout opposite signal fut 10x (unproven)", "strategy": "breakout", "market": "fut",
                "lev": 10, "unproven": True, "opposite": True})
    # Training's other strategies (ema5 closes at the next opposite cross, as the replay), and the opposite-signal
    # close for every other two-sided strategy Training tests it on. Size and leverage as "breakout fut 10x".
    acc += [{"name": f"{s} fut 10x (unproven)", "strategy": s, "market": "fut", "lev": 10, "bar": "1H", "unproven": True,
             **({"opposite": True} if s == "ema5" else {})} for s in REPLAY_ONLY if s != "ema"]
    acc += [{"name": f"{s} opposite signal fut 10x (unproven)", "strategy": s, "market": "fut", "lev": 10, "bar": "1H",
             "unproven": True, "opposite": True} for s in ("accel", *b275_strategies.NAMES)]
    # B249's weekly CMOM basket on Demo's coins (Training's list), its own account; size: see cmom_step
    acc += [{"name": CMOM_ACCOUNT, "strategy": "cmom", "market": "fut", "lev": 10, "unproven": True}]
    acc += [{"name": MIRROR, "strategy": "mirror", "market": "fut", "lev": 1}]   # repeats Live's own decisions
    by = {a["name"]: a for a in acc}   # each twin copies its control's entries and trades no signal of its own
    acc += [{**{k: by[c][k] for k in ("strategy", "market", "lev", "bar") if k in by[c]}, "name": c + TWIN, "twin_of": c}
            for c in TWINS]
    # Live-eligible through Put on Live only; Live then replays these accounts' own published decisions
    acc += [{"name": f"{name} selector {mode} fut 10x", "strategy": "model_selector", "market": "fut", "lev": 10,
             "selector_model": model, "selector_mode": mode, "unproven": True}
            for model, name in SELECTOR_ACCOUNTS.items() for mode in ("strict", "learn")]
    for a in acc:
        a.setdefault("bar", "1H" if a["strategy"] in ("breakout", "accel", "smart", "switch", "all", *b275_strategies.NAMES,
                                                     *REPLAY_ONLY) else None)
        a.update(empty_account())
    return acc


def played(a):
    """The strategies whose signals this account trades: its own one, or the list of an account with all of a model's."""
    return a.get("strategies") or (a.get("strategy"),)


def empty_account():
    return dict(money=MONEY, realized=0.0, trades=0, wins=0, peak=MONEY, worst=0.0,
                positions=[], cooldown={}, grid=None, blown=False)


def where(coin, sig, c1, extra, inst):
    """(the one model's input row as Live builds it, plus btc_wild; the coin group; the market situation as
    the replay table names it, None when unknown), or None with too few candles."""
    v = assist.one_model_vector(c1, sig["action"], float(sig.get("raw_score") or sig.get("score") or 0), extra,
                                live_forecast(inst, now_ms())) if c1 else None
    if v is None:
        return None
    row = dict(zip(assist.ONE_MODEL_INPUTS, v))
    row["btc_wild"] = extra.get("btc_wild")
    group = "BTC" if coin.startswith("BTC") else "ETH" if coin.startswith("ETH") else "other coins"
    trend, wild = row.get("btc_30d_pct"), row.get("btc_wild")
    if trend is None or wild is None or trend != trend or wild != wild:
        return row, group, None
    trend *= row["side"]   # the market's own move, as the table's situation (tools/loss_review.load)
    return row, group, f"{TRENDS[0 if trend > UP else 1 if trend < DOWN else 2]}, {MOODS[int(wild >= WILD_AT)]}"


def evo_says(evo, coin, sig, c1, extra, inst):
    """Why an evo account leaves this signal (its situation, coin group or a filter), or None to take it. The row
    is the one model's own inputs as Live builds them (the replay table's columns); an unknown input skips nothing."""
    got = where(coin, sig, c1, extra, inst)
    if got is None:
        return "too few minutes of candles for its inputs"
    row, group, name = got
    if evo.get("coins", "all coins") not in ("all coins", group):
        return f"only on {evo['coins']}"
    if evo.get("situation", "all markets") != "all markets":
        if name is None:
            return "its market situation is unknown"
        if name != evo["situation"]:
            return f"only in {evo['situation']} markets"
    for col, side, cut in evo.get("filters") or []:
        x = row.get(col)
        if x is not None and x == x and ((x >= cut) if side == "top" else (x <= cut)):
            return f"{col} is in its {side} part"
    return None


SWITCH = ROOT / "logs" / "training" / "switch.json"   # written by tools/switch.py each round


def switch_table(path=None):
    """{"<situation>|<coin group>": {"strategy", "exit"}} the switch allows; empty when missing or bad."""
    try:
        got = json.loads(Path(path or SWITCH).read_text(encoding="utf-8")).get("allowed") or {}
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def switch_says(table, strategy, coin, sig, c1, extra, inst):
    """(why the switch account leaves this signal or None, the cell's exit)."""
    got = where(coin, sig, c1, extra, inst)
    if got is None:
        return "too few minutes of candles for its inputs", None
    _row, group, name = got
    if name is None:
        return "the market situation is unknown", None
    cell = table.get(f"{name}|{group}")
    if not cell:
        return f"the switch stays out of {name} markets on {group}", None
    if cell.get("strategy") != strategy:
        return f"the switch trades {cell.get('strategy')} in {name} markets on {group}", None
    return None, cell.get("exit")


def _sign(p):
    return 1 if p["side"] == "long" else -1


def position_funding(p, now):
    return sum(amount for ts, amount in p.get("funding_events", {}).items() if int(ts) <= now)


def equity(a, px, now):
    """Net liquidation estimate, or unknown while an open instrument has no mark."""
    if a["strategy"] == "grid":
        g = a["grid"]
        if not g or not any(g["held"]):
            return a["money"] + a["realized"]
        if g["inst"] not in px:
            return None
        funding = sum(position_funding(p, now) for p in g.get("funding_slots", {}).values())
        return (a["money"] + a["lev"] * (g["cash"] + sum(g["held"]) * px[g["inst"]][0] * (1 - g["fee"])
                - a["money"]) + g.get("funding_closed", 0.0) + funding)
    if any(p["inst"] not in px for p in a["positions"]):
        return None
    return a["money"] + a["realized"] + sum(
        _sign(p) * p["qty"] * (px[p["inst"]][0] - p["entry"]) + position_funding(p, now)
        - p["notional"] * p.get("fee_in", FEE[a["market"]]) - p["qty"] * px[p["inst"]][0] * p.get("fee_out", FEE[a["market"]])
        for p in a["positions"])


def value(a, px):
    worth = equity(a, px, now_ms())
    return a.get("last_equity", a["money"] + a["realized"]) if worth is None else worth


def refresh_switches(L, lab, cache):
    """The owner's Demo switches, read before each decision. An account Live follows keeps out what was off when the owner
    approved it, so Demo and Live go on deciding the same. Unreadable choices: nothing new opens until they are readable."""
    from engine.learning import strategy_choices
    from tools import live_copy

    try:
        if lab.get("switches_known") and not strategy_choices.established(ROOT):
            raise ValueError("the saved choices are gone")
        off, approved = strategy_choices.demo_off(ROOT), live_copy.approved_off(ROOT)
        cache["off_model"] = strategy_choices.demo_off(ROOT, "model")
        lab["switches_known"], why = strategy_choices.established(ROOT), None
    except (OSError, ValueError) as error:
        off = cache["off_model"] = frozenset(strategy_choices.REGISTRY)
        approved, why = {}, f"the strategy switches cannot be read: {error}"[:200]
    if (why, off) != cache.get("switches_said", (None, frozenset())):
        cache["switches_said"] = why, off
        L.log("RISK", "strategy_switches", reason=why or "off for new Demo entries: " + (", ".join(sorted(off)) or "none"))
    cache["off"], lab["strategies_off"], lab["switches_unreadable"] = off, sorted(off), why
    cache["off_live"] = {a["name"]: held for a in lab["accounts"] if approved
                         and (held := approved.get(live_copy.approval_key(a)))}


def switched_off(cache, a):
    """The strategies this account may open nothing new with. Its open positions keep their exits."""
    return cache.get("off_model" if a.get("round_id") else "off", frozenset()) | cache.get("off_live", {}).get(a.get("name"), frozenset())


def eligible(a, m, sig, px, now):
    return (not a["blown"] and not a.get("retiring") and not a.get("drain_only") and not (a.get("round_id") and a.get("loss_limit_hit")) and m[a["market"]] in px and (a["market"] != "spot" or sig["action"] == LONG)   # spot cannot go short
            and all(p["coin"] != m["coin"] for p in a["positions"] + a.get("orders", []))
            and now >= a["cooldown"].get(m["coin"], 0) and not full(a, "long" if sig.get("action") == LONG else "short"))


def full(a, side):
    """Return the shared risk limit that prevents another Demo entry on this side, or None."""
    resting = [{LONG: "long", SHORT: "short"}.get((o.get("sig") or {}).get("action")) for o in a.get("orders") or ()]
    return limits.refusal([p.get("side") for p in a["positions"]] + resting, side, limits.MAX_OPEN)


def brake_says(lab, hours, px, now):
    """Why the brake account leaves a long now, or None when it may take it. It leaves it while BTC stands lower than
    at the last full hour at least BRAKE_HOURS ago, and also while that cannot be told. hours: scan's cache of the
    larger candles per coin."""
    btc = next((m["fut"] for m in lab["markets"] if m["coin"] == "BTC"), None)
    c1h = (hours.get("BTC") or (0, {}))[1].get("1H") or []
    then = next((b["c"] for b in reversed(c1h) if b["ts"] + 3_600_000 <= now - BRAKE_HOURS * 3_600_000), None)
    if btc not in px or not then:
        return "BTC's direction is not known"
    return f"BTC stands {1 - px[btc][0] / then:.1%} lower than {BRAKE_HOURS} hours ago" if px[btc][0] < then else None


def crowd_says(share, action, m, cache, now):
    """Why a "crowd" account leaves a signal now, or None when it may take it. It takes one only while at least `share`
    of Binance's accounts stand the other way (the number the rule test counted and the bot observes per signal), and
    leaves it while that cannot be told. cache: per coin (asked at, Binance's row)."""
    seen = cache.get(m["coin"])
    if not seen or now - seen[0] > 300_000:   # Binance renews the number every five minutes
        try:
            seen = (now, binance_crowd(m["fut"]))
        except Exception:  # noqa: BLE001  Binance busy or unreachable: these accounts sit the signal out
            seen = (now, None)
        cache[m["coin"]] = seen
    row = seen[1]
    if not row or now - row["data_ms"] > CROWD_FRESH_MS:
        return "where Binance's accounts stand is not known"
    longs = row["ratio"] / (1 + row["ratio"])
    other = longs if action == SHORT else 1 - longs
    return None if other >= share else f"{other:.0%} of Binance's accounts stand the other way, fewer than {share:.0%}"


def btc_trend(cache, now):
    """BTC's move over its last TREND_DAYS full UTC days (the close of the last full day against the close TREND_DAYS
    days before it), from OKX's public BTC-USDC day candles, asked once an hour and on each new day. None when it
    cannot be told. cache: (asked at, the day candles)."""
    seen = cache.get("btc_days")
    if not seen or now - seen[0] > 3_600_000 or seen[0] // DAY_MS != now // DAY_MS:
        try:
            seen = (now, candles("BTC-USDC", "1Dutc", TREND_DAYS + 5))   # closed candles only
        except Exception:  # noqa: BLE001  OKX busy or unreachable: the trend is not known for now
            seen = (now, (seen or (0, []))[1])
        cache["btc_days"] = seen
    close = {b["ts"]: b["c"] for b in seen[1]}
    last = now // DAY_MS * DAY_MS - DAY_MS   # the day that ended last
    then = close.get(last - TREND_DAYS * DAY_MS)
    return close[last] / then - 1 if last in close and then else None


def trend_says(action, cache, now):
    """Why a "crowd trend" account leaves a signal now, or None when it goes with BTC's 30-day trend (U13's three
    kinds: rising above TREND_UP, falling below TREND_DOWN, sideways in between), and it leaves it while that cannot be
    told."""
    move = btc_trend(cache, now)
    if move is None:
        return "BTC's trend over 30 days is not known"
    if (action == LONG and move > TREND_UP) or (action == SHORT and move < TREND_DOWN):
        return None
    kind = "rising" if move > TREND_UP else "falling" if move < TREND_DOWN else "sideways"
    return f"BTC moved {move:+.1%} in 30 days ({kind}): this {'long' if action == LONG else 'short'} does not go with it"


CHALLENGER_CAP = 3   # newest loadable challenger files only; the champion file is never one of them
CHALLENGER_DIRS = ("candidate", "candidate/queue")   # tuned is settings only; uitdager is empty before Demo sees it
# every challenger Training's boosters.py writes (models/challengers/<prefix>_<rule>.<ext>), beside the cap
TRAINING_MODELS = ()   # CatBoost, ExtraTrees, the linear baseline and the other LightGBM challengers are not admitted
SAT_OUT = []   # why a model has no Demo account, set by new_accounts(); board.json carries it to the page


class Linear:
    """Training's ridge baseline (boosters.fit_linear's .npz), answered by boosters.linear_predict itself."""

    def __init__(self, mu, sd, w):
        self.mu, self.sd, self.w = mu, sd, w

    def num_feature(self):   # assist.for_model keeps the shape it learned
        return len(self.mu)

    def predict(self, rows):
        import boosters
        return boosters.linear_predict(rows, self.mu, self.sd, self.w)


def discover_challengers(models):
    """([spec], [reason]) of loadable challenger files, newest first, at most CHALLENGER_CAP.
    A spec is {tag, path, kind} with path relative to the repo root. B285: the B270 blend (the champion
    lightgbm_all_<rule>.txt and xgb_<rule>.ubj, their average) is one more spec beside the cap, kind "blend",
    with champion and champion_hash. Files under afgevallen are rejected."""
    models = Path(models)
    found, reasons, blends, champions = [], [], [], []
    root = models.parent
    from engine.learning.learned_loop import active_bundle

    champ = models / f"lightgbm_all_{MODEL_RULE}.txt"
    if champ.is_file() and not active_bundle(root):   # a fresh twin pair of the champion itself, named by its file's hash
        rel = champ.relative_to(root).as_posix()
        got, why = load_challenger({"path": rel, "kind": "lgb"}, root)
        if got is None:
            reasons.append(f"the champion {champ.name} sits out: {why}")
        else:
            code = hashlib.sha256(champ.read_bytes()).hexdigest()[:8]
            from engine.learning.train_all_strategies import STRATEGIES

            champions.append({"tag": f"champion-{code}", "path": rel, "kind": "lgb", "hash": code,
                              "strategies": tuple(name for name in STRATEGIES if name in got[1])})
    trained = []
    for prefix, ext, kind, title in TRAINING_MODELS:
        path = models / "challengers" / f"{prefix}_{MODEL_RULE}.{ext}"
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        got, why = load_challenger({"path": rel, "kind": kind}, root)
        if got is None:
            reasons.append(f"{title} ({path.name}) sits out: {why}")
            continue
        code = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        trained.append({"tag": f"{prefix}-{code}", "path": rel, "kind": kind, "hash": code})
    if any((models / "arf").glob(f"arf_{MODEL_RULE}_*.pkl")):
        reasons.append("Adaptive Random Forest sits out: Training keeps no average win and loss with the forest, so "
                       "Demo cannot turn its chance into bps the way Training does (and river is not in the bot's Python)")
    rows = []
    for folder in ():   # candidate and queue challengers are not admitted
        base = models / folder
        if not base.is_dir():
            continue
        for path in base.glob("*.txt"):
            if "afgevallen" in path.parts or not path.with_suffix(".json").is_file():
                continue
            rows.append((path.stat().st_mtime, path, "lgb", folder.replace("/", "-")))
    chal = models / "challengers"
    if chal.is_dir():
        for path in ():   # XGBoost and the blend are not admitted
            if path.with_suffix(".json").is_file():
                rows.append((path.stat().st_mtime, path, "xgb", "xgb"))
    rows.sort(key=lambda row: (-row[0], row[1].name))
    skipped_load = 0
    for _mtime, path, kind, folder in rows:
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()
        loaded, why = load_challenger({"path": rel, "kind": kind}, root)
        if loaded is None:
            skipped_load += 1
            reasons.append(f"{path.name} sits out: {why}")
            continue
        champ = models / f"lightgbm_all_{path.stem[len('xgb_'):]}.txt" if kind == "xgb" else None
        if champ is not None:   # the blend Training's B270 judges, the same two files
            spec = {"path": rel, "kind": "blend", "champion": champ.relative_to(root).as_posix()}
            got, why = load_challenger(spec, root)
            if got is None:
                reasons.append(f"B270 blend sits out: {why}")
            else:
                pair = champ.read_bytes() + path.read_bytes()
                blends.append({**spec, "tag": f"blend-{hashlib.sha256(pair).hexdigest()[:8]}",
                               "hash": hashlib.sha256(path.read_bytes()).hexdigest()[:8],
                               "champion_hash": hashlib.sha256(champ.read_bytes()).hexdigest()[:8]})
        if len(found) >= CHALLENGER_CAP:
            continue
        code = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        found.append({"tag": f"{folder}-{code}", "path": rel, "kind": kind, "hash": code})
    extra = len(rows) - skipped_load - len(found)
    if extra > 0:
        reasons.append(f"{extra} older challenger file{'s' if extra != 1 else ''} sit out (cap {CHALLENGER_CAP})")
    return champions + found + trained + blends, reasons


MODEL_ARTIFACT_CHANGED = "model artifact changed"
MODEL_RETRY_MS = 60_000


def model_legs(account):
    yield "model", account.get("model_path"), account.get("model_hash")
    if account.get("model_kind") == "blend":
        yield "champion", account.get("champion_path"), account.get("champion_hash")


def model_pair(relative):
    if not relative:
        raise FileNotFoundError("missing pinned path")
    path = ROOT / relative
    if not path.resolve().is_relative_to((ROOT / "models").resolve()):
        raise ValueError("model path is outside the model directory")
    return path, path.read_bytes(), path.with_suffix(".json").read_bytes()


def freeze_model_account(account):
    """Pin the exact existing model and metadata into a Demo-owned content-addressed directory."""
    selected = {}
    for leg, relative, short in model_legs(account):
        path, model, meta = model_pair(relative)
        if path.parent == ROOT / "models" and path.name.startswith("lightgbm_all_"):
            _, model, meta = settled_pair(lambda: model_pair(relative), path, ROOT / "logs" / "training" / PROMOTION_JOURNAL)
        elif (path.with_suffix(".json").stat().st_mtime_ns < path.stat().st_mtime_ns
              or model_pair(relative)[1:] != (model, meta)):
            raise ValueError("the model publication changed during the pin")
        digest, metadata = (hashlib.sha256(raw).hexdigest() for raw in (model, meta))
        if not short or short != digest[:8]:
            raise ValueError(MODEL_ARTIFACT_CHANGED)
        if account.get(f"{leg}_metadata_sha256") not in (None, metadata):
            raise ValueError(MODEL_ARTIFACT_CHANGED)
        version = hashlib.sha256(f"{digest}:{metadata}".encode("ascii")).hexdigest()
        dest = ROOT / "models" / "demo-pins" / version / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        for file, raw in ((dest, model), (dest.with_suffix(".json"), meta)):
            try:
                existing = file.read_bytes()
            except FileNotFoundError:
                atomic_write(file, raw)
            else:
                if existing != raw:
                    raise ValueError(MODEL_ARTIFACT_CHANGED)
        selected.update({f"{leg}_path": dest.relative_to(ROOT).as_posix(), f"{leg}_artifact_sha256": digest,
                         f"{leg}_metadata_sha256": metadata})
    return selected


def challenger_spec(account):
    return {"path": account["model_path"], "kind": account.get("model_kind") or "lgb",
            "champion": account.get("champion_path")}


def model_account_load(account, now, cache):
    """Share pin verification and the native loader across accounts using the same legs."""
    pins = cache.setdefault("model_pin_checks", {})
    for leg, relative, short in model_legs(account):
        if relative not in pins:
            try:
                _, model, meta = model_pair(relative)
                pins[relative] = tuple(hashlib.sha256(raw).hexdigest() for raw in (model, meta))
            except (OSError, ValueError):
                pins[relative] = "", ""
        digest, metadata = pins[relative]
        if (not digest or short != digest[:8] or account.get(f"{leg}_artifact_sha256", digest) != digest
                or account.get(f"{leg}_metadata_sha256", metadata) != metadata):
            return None, MODEL_ARTIFACT_CHANGED
    spec = challenger_spec(account)
    slot = (spec["path"], spec["kind"], spec["champion"])
    held = cache.setdefault("challengers", {})
    loaded, checked = held.get(slot, ((None, None), -MODEL_RETRY_MS))
    if loaded[0] is None and now - checked >= MODEL_RETRY_MS:
        try:
            loaded = load_challenger(spec)
        except Exception as error:  # noqa: BLE001  retry in the running Demo interpreter
            loaded = None, f"the model failed: {type(error).__name__}"
        held[slot] = loaded, now
    return loaded


def model_facts(account):
    """The model a new account starts with, from that model's own files. What they do not say is left out."""
    from engine.learning import learned_loop

    if account.get("round_id"):
        manifest = round_accounts.read(ROOT / round_accounts.HOME / f"{account['experiment_id']}.json")
        return {"name": "Compass LightGBM", "version": manifest["policy"]["model_version"], "trained_ms": manifest["completed_ms"],
                "data_to_ms": manifest["policy"]["cutoff_ms"], "round": manifest["round_id"]}
    if account.get("selector_model"):
        policy = account["selector_policy"]
        return {"name": SELECTOR_ACCOUNTS.get(account["selector_model"], account["selector_model"]), "version": policy["model_version"],
                "round": policy.get("generation")}
    if account.get("experiment_id"):
        return {"name": "frozen policy", "version": account.get("experiment_hash")}
    if pin := account.get("b406_bundle"):
        version, meta = pin, learned_loop.read(learned_loop.bundle_path(ROOT, pin) / "entry.json")
    elif account.get("model"):
        relative = account.get("model_path") or f"models/lightgbm_all_{MODEL_RULE}.txt"
        _, model, raw = settled_pair(lambda: model_pair(relative), ROOT / relative, ROOT / "logs" / "training" / PROMOTION_JOURNAL)
        version, meta = hashlib.sha256(model).hexdigest(), json.loads(raw)
    else:
        return {"name": None}
    return {"name": "LightGBM", "version": version, "trained": meta.get("trained_at"), "data_from": meta.get("period", {}).get("from"),
            "data_to_ms": meta.get("split_ms"), "round": meta.get("table")}


def refresh_account_models(L, lab, now, cache):
    for account in lab["accounts"]:   # an account of before this record keeps "not recorded": its first model is not known
        if "model_facts" not in account and account.get("since_ms", 0) >= lab.get("facts_since_ms", now + 1):
            try:
                account["model_facts"] = model_facts(account)
            except (OSError, ValueError, KeyError, TypeError, LookupError):
                pass   # not there yet: asked again in a minute
    cache["model_pin_checks"] = {}
    cache["account_models_ms"] = now
    needs_champion = any(a.get("model") and not a.get("challenger") for a in lab["accounts"])
    if needs_champion and not (cache.get("model") or (None,))[0] and now >= cache.get("model_retry_ms", 0):
        cache["model"] = load_model()
        cache["model_retry_ms"] = now + MODEL_RETRY_MS
    for account in lab["accounts"]:
        if not account.get("model") or account.get("blown") or account.get("retiring"):
            continue
        if account.get("challenger") and not account.get("model_artifact_sha256"):
            try:
                account.update(freeze_model_account(account))
            except (OSError, ValueError, LookupError):
                pass
        if account.get("challenger"):
            model, why = (model_account_load(account, now, cache) if account.get("model_artifact_sha256")
                          else (None, MODEL_ARTIFACT_CHANGED))
        else:
            model, why = cache.get("model", (None, "no model loaded"))
        previous = account.get("model_fault")
        if model is not None:
            if previous:
                account.pop("model_fault")
                L.log("RISK", "paper_account_fault_cleared", account=account["name"], fault=previous)
            account.pop("model_closed", None)
            continue
        fault = MODEL_ARTIFACT_CHANGED if why == MODEL_ARTIFACT_CHANGED else "model load failed"
        account["model_fault"] = fault
        inactivity.note(account, now, "fault")
        if previous != fault or now >= cache.setdefault("model_fault_logged", {}).get(account["name"], 0):
            cache.setdefault("model_fault_logged", {})[account["name"]] = now + 300_000
            L.log("RISK", "paper_account_fault", account=account["name"], fault=fault, reason=why)


def load_challenger(spec, root=None):
    """((booster, strategies, file name, kind), None) or (None, why). No install: a missing library sits out.
    B285 kind "blend": booster is (champion, XGBoost), each a loaded tuple; strategies are those both know."""
    if spec["kind"] == "blend":
        if not spec.get("champion"):
            return None, "the blend has no champion file"
        champ, why = load_challenger({"path": spec["champion"], "kind": "lgb"}, root)
        xgb_part, why_x = load_challenger({"path": spec["path"], "kind": "xgb"}, root) if champ else (None, None)
        if champ is None or xgb_part is None:
            return None, why or why_x
        both = tuple(s for s in champ[1] if s in xgb_part[1])
        return ((champ, xgb_part), both, f"{champ[2]} + {xgb_part[2]}", "blend"), None
    path = Path(root or ROOT) / spec["path"]
    side = path.with_suffix(".json")
    if not path.is_file():
        return None, f"rejected: {path.name} is gone"
    if not side.is_file():
        return None, f"no model file {side.name}"
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
        feats = tuple(meta.get("features") or ())
        if not feats:
            return None, "not trained this round (its .json names no inputs)"
        if not assist.one_model_inputs_match(feats):
            return None, "the model belongs to other inputs"
        strategies = tuple(meta.get("strategies") or ())
        if spec["kind"] == "xgb":
            import xgboost as xgb
            booster = xgb.Booster()
            booster.load_model(str(path))
        elif spec["kind"] == "cat":
            import catboost
            booster = catboost.CatBoostRegressor()
            booster.load_model(str(path))
        elif spec["kind"] == "lin":
            import numpy as np
            with np.load(path) as z:
                booster = Linear(z["mu"], z["sd"], z["w"])
        else:
            import lightgbm as lgb
            booster = lgb.Booster(model_file=str(path))
        return (booster, strategies, path.name, spec["kind"]), None
    except ModuleNotFoundError as e:
        return None, f"{e.name} is not installed; this account sits out"
    except Exception as e:  # noqa: BLE001
        return None, f"the model could not be read ({type(e).__name__})"


def load_model(rule=MODEL_RULE):
    """((booster, its strategies, file name), None) for the one model the bot uses, checked as the bot checks it
    (assist.ModelHub._load_one_model), or (None, why it cannot be used)."""
    f = ROOT / "models" / f"lightgbm_all_{rule}.txt"
    if not f.exists() or not f.with_suffix(".json").exists():
        return None, f"no model file {f.name}"
    try:   # the model and its .json from one promotion generation
        return settled_pair(lambda: _load_model(f), f, ROOT / "logs" / "training" / PROMOTION_JOURNAL)
    except LookupError:
        return None, "the champion is being replaced"


def _load_model(f):
    try:
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        feats = tuple(meta.get("features") or ())
        if not assist.one_model_inputs_match(feats):
            return None, "the model belongs to other inputs"
        import lightgbm as lgb
        return (lgb.Booster(model_file=str(f)), tuple(meta.get("strategies") or ()), f.name, "lgb",
                hashlib.sha256(f.read_bytes()).hexdigest()), None
    except Exception as e:  # noqa: BLE001  a model that cannot be read: the model accounts sit out, the rest goes on
        return None, f"the model could not be read ({type(e).__name__})"


FORECASTS = ROOT / "state" / "live_state_forecasts.json"   # Live's TimesFM forecasts (assist.ModelHub writes it)


def live_forecast(inst, now):
    """Live's TimesFM forecast of the running 15-minute candle of this market, as Live's hub gives it to its one
    model (assist.ModelHub._vector), or None: Live not running, the market not watched there, or that candle over.
    Read only: Live writes the file."""
    try:
        fc = ((json.loads(Path(FORECASTS).read_text(encoding="utf-8")).get("forecasts") or {}).get(inst) or {}).get("15m")
    except (OSError, ValueError, AttributeError):
        return None
    return fc if isinstance(fc, dict) and not fc.get("error") and fc.get("made_ms", 0) <= now < fc.get("target_ms", 0) else None


def new_inputs():
    """Job 7: the same reader and sources as Live's (bot.py), so a model account gets what Live would give the model.
    keep=None: only Live writes the data folder."""
    return LiveInputs(**SOURCES)


def keep_row(sid, inst, strategy, sig, c1, model, inputs, path=None, db=None, decision_ms=None):
    """Job 7: one line per signal with the whole row of inputs, as Live's signal_row (assist.signal_inputs), in its
    own file. Logging only: a fault here never stops a signal. B129: returns the line (None on a fault), so the
    position keeps its own inputs. B198 decision_ms: the scan time the decision and its booked open use (its ref);
    ts_ms stays the later moment the line was written."""
    try:
        extra = inputs.extra(inst, c1[-1]["ts"] + 60_000) if inputs is not None and c1 else {}
        raw = float(sig.get("raw_score") or sig.get("score") or 0)
        v = assist.one_model_vector(c1, sig["action"], raw, extra, live_forecast(inst, now_ms())) if c1 else None
        found = (model or (None,))[0]
        if v is not None and found and strategy in found[1]:
            v[assist.ONE_MODEL_INPUTS.index("strategy")] = float(found[1].index(strategy))
        line = {"ts_ms": now_ms(), "module": "ANALYST", "event": "signal_row", "ref": sid, "inst_id": inst,
                "action": sig["action"], "score": sig.get("score"), **assist.signal_inputs(v, extra, sig["action"]),
                "raw_score": raw, "strategy": strategy, "candle_ms": c1[-1]["ts"] if c1 else None,
                "model": {"file": found[2]} if found else None,
                **({"decision_ms": decision_ms} if decision_ms is not None else {})}
        import okx_listings  # the same listing fields Live writes on its signal_row
        line.update(okx_listings.for_signal(
            inst, line["ts_ms"], lambda path, params: get(path, **(params or {})),
            ROOT / "data" / okx_listings.HISTORY_NAME))
        path = Path(path or OUT / "signal_rows.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        with append_jsonl(path) as fh:
            fh.write(json.dumps(line) + "\n")
        if db is not None:
            db.put("signal_rows", [desk_db.signal_row(line, "paper")])
        return line
    except Exception:  # noqa: BLE001
        return None


def model_says(model, strategy, inst, sig, c1, inputs=None):
    """(expected bps after costs, None) of the one model for this signal, or (None, why it cannot answer)."""
    found, why = model
    if found is None:
        return None, why
    booster, strategies, _name = found[:3]
    if strategy not in strategies:
        return None, f"the model does not know {strategy}"
    if (found[3] if len(found) > 3 else "lgb") == "blend":   # B270's C = (A + B) / 2, tools/blend.average
        got = [model_says((part, None), strategy, inst, sig, c1, inputs) for part in booster]
        why = next((w for b, w in got if b is None), None)
        return (None, why) if why else ((got[0][0] + got[1][0]) / 2, None)
    frozen = sig.get("selector_vector")
    if frozen is None:
        extra = inputs.extra(inst, c1[-1]["ts"] + 60_000) if inputs is not None and c1 else {}
        v = assist.one_model_vector(c1, sig["action"], float(sig.get("raw_score") or sig.get("score") or 0), extra,
                                    live_forecast(inst, now_ms()))
    else:
        v = list(frozen)
    if v is None:
        return None, f"too few minutes of candles (the model needs {assist.HISTORY})"
    v[assist.ONE_MODEL_INPUTS.index("strategy")] = float(strategies.index(strategy))
    import numpy as np
    row = np.asarray([assist.for_model(booster, v)], dtype=float)
    kind = found[3] if len(found) > 3 else "lgb"
    if kind == "xgb":
        import xgboost as xgb
        best = getattr(booster, "best_iteration", None)   # Training scores the early-stopping best trees only
        rng = (0, int(best) + 1) if best is not None else (0, 0)
        data = xgb.DMatrix(row, nthread=1) if frozen is not None else xgb.DMatrix(row)
        return float(booster.predict(data, iteration_range=rng)[0]), None
    if frozen is not None and kind == "lgb":
        return float(booster.predict(row, num_threads=1)[0]), None
    if frozen is not None and kind == "cat":
        return float(booster.predict(row, thread_count=1)[0]), None
    return float(booster.predict(row)[0]), None


CAL_EVERY_S = 3600   # the calibration is read again once an hour (the round writes it)
_CAL = {"at": 0.0, "cal": fs.starter()}


def real_cal(folder=None):
    """The round's calibration with Live's real costs; the starter costs when there is none."""
    if folder is not None or time.time() - _CAL["at"] >= CAL_EVERY_S:
        try:
            got = fs.load(Path(folder or ROOT / "logs" / "training"))
            _CAL["cal"] = fs.merge(_CAL["cal"], got) if _CAL["at"] else got
        except OSError:   # unreadable: keep the current prices
            pass
        _CAL["at"] = time.time()
    return _CAL["cal"]


def live_keeps(a, o, cal=None) -> bool:
    """B137 follow-up: whether a limit order the lab's rule fills is kept: for the share of Live's own fill rate against
    the lab's own (fill_sim.limit_rate), the same for the same order every time (by its id); always when Live has too
    few or fills at least as often."""
    import zlib
    cal = real_cal() if cal is None else cal
    wait = max(1, int(a.get("wait_ms") or 60_000) // 60_000)
    live, said = fs.limit_rate(cal, o.get("coin") or "", wait)
    filled, placed = (cal.get("paper_limit") or {}).get(str(wait)) or [0, 0]
    if live is None or not said.startswith("Live") or not placed or not filled:
        return True
    keep = min(1.0, live / (filled / placed))
    return zlib.crc32(str(o.get("oid")).encode()) % 10_000 < keep * 10_000


def strict_fee(a, cal):
    """The fee per side: the schedule, or Live's real fee when that is higher (futures only)."""
    real = fs.real_bps(cal, "fee", "all", "all")[0] if a["market"] == "fut" else None
    return max(FEE[a["market"]], (real or 0.0) / 1e4)


def open_position(a, m, strategy, sig, key, px, now, limit=None, ref=None, ref_px=None, plan=None, deadline=None, *, execution=None):
    """A paper market order: a buy fills at the ask, a sell at the bid, of the account's own market. With `limit` it is
    a limit order that filled: at that price, for the maker fee. ref and ref_px: the signal's scan and the last
    price then, for the shared store's join and slippage."""
    inst, sign, e = m[a["market"]], 1 if sig["action"] == LONG else -1, sig.get("exit")
    side = "long" if sign > 0 else "short"
    if a.get("stop_cap"):   # the nearer of the signal's stop and the cap
        e = {**e, "stop": min(e["stop"], a["stop_cap"])}
    entry = limit or px[inst][2 if sign > 0 else 1]
    if execution is None:
        cal = real_cal()
        slip = None if limit else fs.real_bps(cal, "entry", m["coin"], f"{side}|market")[0]
        fee_out = strict_fee(a, cal)
        fee_in = MAKER_FEE if limit else fee_out
    else:
        slip, fee_in, fee_out = execution
    if slip:   # never better than the signal's price plus Live's real slip (the touch alone is too kind)
        worse = (ref_px or px[inst][0]) * (1 + sign * slip / 1e4)
        entry = max(entry, worse) if sign > 0 else min(entry, worse)
    rule, frozen_atr = None, None
    own = sig.get("b277_plan")
    if own and e is None:
        e = {"stop": abs(entry - own["stop"]) / entry, "tp": 0, "be": 0, "hold_min": None}
    if plan is not None:
        rule, frozen_atr, init, tp, be = plan(side, entry)
        e = {"stop": init / entry, "tp": tp / entry, "be": be / entry, "hold_min": rule.get("max_hold_minutes")}
    notional = (a["money"] + a["realized"]) * MARGIN_PCT * a["lev"]
    p = {"coin": m["coin"], "inst": inst, "side": side, "entry": entry, "qty": notional / entry,
         "notional": notional, "stop": entry * (1 - sign * e["stop"]),
         "tp": entry * (1 + sign * e["tp"]) if plan is None or e["tp"] else None,
         "be": entry * (1 + sign * e["be"]), "be_done": False, "deadline": now + e["hold_min"] * 60_000 if e["hold_min"] else None,
         "opened_ms": now, "strategy": strategy, "key": key, "score": sig.get("score"),
         "fee_in": fee_in, "fee_out": fee_out, "ref": ref or str(now),
         "ref_px": ref_px or px[inst][0], "limit": bool(limit),
         "milk": a.get("milk"), "best": entry,   # the Cow Milker accounts' lock and giveback
         "inputs": sig.get("row")}   # the decision's input row, kept with the order (no later join)
    if rule is not None:
        p.update(base_risk=rule, base_atr=frozen_atr)
    if sig.get("b406_trade"):
        p["b406_trade"] = sig["b406_trade"]
    if own:
        p["stop"] = own["stop"]
        p["tp"] = own["tp"]
        p["b277"] = True
        p["deadline"] = own.get("until") or (now // 60_000 * 60_000) + b275_strategies.MAX_HOLD_MINUTES * 60_000
        p["first_stop"] = own["stop"]   # a moved stop is counted from it
    if deadline is not None and now_ms() >= deadline:
        raise TimeoutError("decision-minute deadline missed")
    a["positions"].append(p)
    if trade := p.get("b406_trade"):
        if a.get("b406_bundle") == trade["bundle"] and trade.get("base_plan"):
            b406_start_trial(a, p, trade["base_plan"])
    return p


def rest_order(L, a, m, strategy, sig, key, px, now):
    """A paper limit order instead of a market order: a buy rests at the bid, a sell at the ask, for the account's wait."""
    inst, long = m[a["market"]], sig["action"] == LONG
    o = {"coin": m["coin"], "inst": inst, "m": m, "strategy": strategy, "key": key, "px": px[inst][1 if long else 2],
         "last0": px[inst][0], "until": now + a["wait_ms"], "oid": f"paper-{now}-{a['name'].replace(' ', '-')}-{m['coin']}",
         "ref": str(now),   # the scan it came from
         "sig": {"action": sig["action"], "score": sig.get("score"), "exit": sig["exit"], "row": sig.get("row")}}
    a["orders"].append(o)
    a["placed"] += 1
    L.log("EXECUTOR", "order_placed", ref=o["oid"], ord_id=o["oid"], cl_ord_id=None, inst_id=inst,
          reason=f"{a['name']}: paper limit {'buy' if long else 'sell'} at {o['px']:,.6g}, waits {a['wait_ms'] // 60_000} min, nothing sent to OKX")


def fill_orders(L, a, px, now, off=()):
    """The account's resting limit orders: one fills, at its own price, once the market went through that price (for a
    buy: the ask came down to it, or a trade since it was placed printed below it), and leaves unfilled when its wait is
    over. A touch is not enough here: the lab cannot see its place in the queue. Returns how many filled.
    off: strategies switched off since it was placed: the order leaves, unfilled."""
    if a.get("retiring") or a.get("drain_only"):
        return 0
    filled = 0
    for o in list(a.get("orders") or ()):
        if o["strategy"] in off:
            L.log("EXECUTOR", "order_canceled", ref=o["oid"], ord_id=o["oid"], cl_ord_id=None, inst_id=o["inst"],
                  reason=f"{a['name']}: {o['strategy']} is switched off for Demo")
            a["orders"].remove(o)
            continue
        if o["inst"] not in px:
            continue
        (last, bid, ask), sign = px[o["inst"]], 1 if o["sig"]["action"] == LONG else -1
        through = sign * (o["px"] - (ask if sign > 0 else bid)) >= 0 or (sign * (o["px"] - last) > 0 and last != o["last0"])
        if through and not live_keeps(a, o):   # B137 follow-up: Live fills fewer of its resting entries: missed
            through = False
            o["until"] = min(o["until"], now)   # it leaves the book now, unfilled
        if through and now < o["until"] + 60_000:   # not after the lab stood still: the order had long left the book by then
            p = open_position(a, o["m"], o["strategy"], o["sig"], o["key"], px, now, limit=o["px"], ref=o.get("ref"),
                              ref_px=o.get("last0"))
            a["filled"] += 1
            filled += 1
            L.log("EXECUTOR", "fill_filled", ref=o["oid"], inst_id=o["inst"], state="filled", acc_fill_sz=round(p["qty"], 8), avg_px=o["px"])
            print(f"{time.strftime('%H:%M:%S')}  {a['name']}: limiet gevuld, {p['side'].upper()} {o['inst']} op {o['px']:,.6g}")
        elif now >= o["until"]:
            L.log("EXECUTOR", "order_canceled", ref=o["oid"], ord_id=o["oid"], cl_ord_id=None, inst_id=o["inst"],
                  reason=f"{a['name']}: paper limit at {o['px']:,.6g} not filled in {a['wait_ms'] // 60_000} min")
            print(f"{time.strftime('%H:%M:%S')}  {a['name']}: limit order unfilled, {o['inst']} op {o['px']:,.6g}")
        else:
            continue
        a["orders"].remove(o)
    return filled


EXIT_TIMES = ("trigger_ms", "processed_ms", "fill_ms", "exit_source")
EXPERIMENT_TRADE_FIELDS = ("experiment_id", "policy_hash", "exit_variant", "decision_ms", "fill_delay_ms", "signal_id",
                           "adaptive_window_start_ms", "adaptive_window_end_ms", "adaptive_quote_ms",
                           "selector_model", "selector_mode", "selector_model_version", "selector_candidate", "selector_generation",
                           "selector_frozen_ms", "selector_situation", "selector_live_cost_bps",
                           "selector_cost_calibration", "selector_expected_bps", "selector_observed_mfe_bps",
                           "replacement_origin", "round_decision_id", "round_model_version", "round_settings_id",
                           "round_bar_cutoff_ms", "round_native_plan", "round_exit_plan", "round_position_path")


def close(a, p, fill, why, now, *, trigger_ms=None, processed_ms=None, exit_source="quote"):
    gross = _sign(p) * p["qty"] * (fill - p["entry"])
    fees = p["notional"] * p.get("fee_in", FEE[a["market"]]) + p["qty"] * fill * p.get("fee_out", FEE[a["market"]])
    funding = position_funding(p, now)
    net = gross - fees + funding
    a["positions"].remove(p)
    if a.get("b406_bundle") and (p.get("b406_trade") or {}).get("bundle") == a["b406_bundle"]:
        stats = a.setdefault("b406_stats", {})
        stats["closed"] = stats.get("closed", 0) + 1
        stats["net"] = stats.get("net", 0.0) + net
        if trial := a.get("b406_trials", {}).get(p.get("b406_trial")):
            trial.update(combined=net / p["notional"] * 10_000, timed=why == "exit timing")
    a["realized"] += net
    a["trades"] += 1
    a["wins"] += net > 0
    per = a.setdefault("per_trade", {"n": 0, "sum": 0.0, "sq": 0.0})   # the spread, for "clearly above zero"
    per.update(n=per["n"] + 1, sum=per["sum"] + net, sq=per["sq"] + net ** 2)
    a["cooldown"][p["coin"]] = now + COOLDOWN_MS
    count_live(a, p["coin"], net)
    return {**p, "account": a["name"], "exit": fill, "why": why, "gross": gross, "fees": -fees, "funding": funding, "net": net,
            "closed_ms": now, "fill_ms": now, "trigger_ms": now if trigger_ms is None else trigger_ms,
            "processed_ms": now if processed_ms is None else processed_ms, "exit_source": exit_source}


def _gap_start(p, now):
    last = max(p.get("checked_ms", p["opened_ms"]), p["opened_ms"])
    if now - last > EXIT_GAP_MS:
        return (last + MINUTE_MS - 1) // MINUTE_MS * MINUTE_MS
    return None


def gap_candles(accounts, px, now, log):
    """Fetch once per open instrument on recovery, only when at least one full minute was missed."""
    end, starts = now // MINUTE_MS * MINUTE_MS, {}
    for a in accounts:
        for p in (*a["positions"], *b406_control_positions(a)):
            if p.get("mirror") or p.get("twin") or p.get("basket"):   # no stop to check
                continue
            inst, start = p["inst"], _gap_start(p, now)
            if inst in px and start is not None and start < end:
                starts[inst] = min(start, starts.get(inst, start))
    out = {}
    for i, (inst, start) in enumerate(starts.items()):
        if i:
            time.sleep(0.05)  # Match the scanner's pause between public requests.
        limit = min(GAP_CANDLE_LIMIT, (end - start) // MINUTE_MS + 1)
        try:
            out[inst] = {b["ts"]: b for b in candles(inst, "1m", limit) if start <= b["ts"] < end}
        except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
            log.error("RISK", f"{inst}: missed candles unavailable ({type(e).__name__})")
    return out


def _manage_exit(a, p, bar, at, processed_ms, source, stop_cost=None):
    sign = _sign(p)
    favorable, adverse = (bar["h"], bar["l"]) if sign > 0 else (bar["l"], bar["h"])
    stop, target, opening = p["stop"], p["tp"], bar["o"]
    if sign * (adverse - stop) <= 0:
        # Check the stop already in force first. Use the open if it is through the stop.
        gapped = sign * (opening - stop) < 0
        fill = opening if gapped else stop
        slip = (max(0.0, fs.real_bps(real_cal(), "stop", p["coin"], p["side"])[0] or 0.0)
                if stop_cost is None else stop_cost(p))
        why = "milk stop" if p.get("milked") else "stop at entry" if p["be_done"] else "stop"
        when = bar["ts"] if p.get("b277") else (bar["ts"] if gapped else at)
        return close(a, p, fill * (1 - sign * slip / 1e4), why, when,
                     processed_ms=processed_ms, exit_source=source)
    if target is not None and sign * (favorable - target) >= 0:
        fill_at = bar["ts"] if sign * (opening - target) >= 0 or p.get("b277") else at
        return close(a, p, target, "take profit", fill_at, processed_ms=processed_ms, exit_source=source)
    if rule := p.get("base_risk"):
        p["best"] = max(p["best"], favorable) if sign > 0 else min(p["best"], favorable)
        next_stop = compute_required_stop(p["side"], p["entry"], p["best"], rule, p["stop"], atr=p["base_atr"])
        p["stop"] = next_stop["required"]
        p["milked"] = p.get("milked", False) or next_stop["binding"] == "milk"
        p["be_done"] = p["stop"] == p["entry"]
        if time_exit_due(p["opened_ms"], at, rule, next_stop["trail_active"]):
            return close(a, p, bar["c"], "time limit", at, trigger_ms=p["deadline"], processed_ms=processed_ms,
                         exit_source=source)
        return None
    if p["deadline"] and at >= p["deadline"]:
        # B277 closes at this bar's close and time, the same as the replay's 14-day end.
        # The name stays "time limit": the risk log only knows that name and "take profit".
        when = bar["ts"] if p.get("b277") else at
        return close(a, p, bar["c"], "time limit", when, trigger_ms=p["deadline"], processed_ms=processed_ms,
                     exit_source=source)
    if p.get("b277"):
        from engine.strategies import new_rules as own

        if p["strategy"] in own.MOVING:   # only ever closer, and from the next bar on
            p["best"] = max(p["best"], favorable) if sign > 0 else min(p["best"], favorable)
            p["stop"] = float(own.next_stop(p["strategy"], p["side"], p["entry"], p["first_stop"], stop, p["best"]))
    # A stop tightened by this bar applies to the next bar. OHLC cannot tell which extreme came first.
    if not p.get("b277") and not p["be_done"] and sign * (favorable - p["be"]) >= 0:
        p["stop"], p["be_done"] = p["entry"], True
    if p.get("milk"):
        p["best"] = max(p.get("best") or p["entry"], favorable) if sign > 0 else min(p.get("best") or p["entry"], favorable)
        milk = milk_stop(p["side"], p["entry"], p["best"], p["milk"])
        if milk is not None and sign * (milk - p["stop"]) > 0:
            p["stop"], p["milked"] = milk, True
    return None


def manage(a, px, now, missed=None, *, processed_ms=None, missing_minutes=None, stop_cost=None, positions=None):
    """Manage stops on the current quote and any consecutive, fully missed candles before it."""
    processed_ms = now if processed_ms is None else processed_ms
    end, out = now // MINUTE_MS * MINUTE_MS, []
    for p in list(a["positions"] if positions is None else positions):
        inst = p["inst"]
        if inst not in px or p.get("mirror") or p.get("twin") or p.get("basket"):   # a mirror position closes when Live's does, never by
            # itself; B238: a twin's closes with its control's or at the first opposite signal (twin_step); B292: a basket
            # position only at the weekly rebalance (cmom_step), as the replay: no stop, no target
            continue
        start = _gap_start(p, now)
        trade = None
        if start is not None:
            bars = (missed or {}).get(inst, {})
            for ts in range(start, end, MINUTE_MS):
                if ts not in bars:
                    if missing_minutes is not None:
                        missing_minutes.add((inst, ts))
                    break  # an earlier exit may have happened in the missing bar
                # With no timestamp inside an OHLC bar, use its closing boundary for an intrabar touch.
                trade = _manage_exit(a, p, bars[ts], ts + MINUTE_MS, processed_ms, "missed_candle", stop_cost)
                if trade:
                    break
        if trade is None:
            last = px[inst][0]
            quote = {"ts": now, "o": last, "h": last, "l": last, "c": last}
            trade = _manage_exit(a, p, quote, now, processed_ms, "quote_after_gap" if start is not None else "quote", stop_cost)
        if trade:
            out.append(trade)
        else:
            p["checked_ms"] = now
    return out


def grid_sale(a, coin, t, now, why):
    g, lev = a["grid"], a["lev"]
    fees = (g["slot_usd"] + t["qty"] * t["px"]) * g["fee"]
    position = g.get("funding_slots", {}).pop(str(t["slot"]), {})
    funding = position_funding(position, now)
    g["funding_closed"] = g.get("funding_closed", 0.0) + funding
    net = t["profit"] * lev + funding
    a["realized"], a["trades"] = lev * g["profit"] + g["funding_closed"], g["sells"]
    a["wins"] += net > 0
    count_live(a, coin, net)
    return {"account": a["name"], "strategy": "grid", "coin": coin, "inst": g["inst"], "side": "long",
            "entry": t["entry_px"], "exit": t["px"], "qty": t["qty"] * lev, "opened_ms": t["opened_ms"], "closed_ms": now,
            "why": why, "gross": (t["profit"] + fees) * lev, "fees": -fees * lev, "funding": funding, "net": net, "key": None}


def run_grid(a, m, px, now):
    """Steps a grid account; returns its sales as closed trades in the form of the others."""
    inst = m[a["market"]]
    if a["blown"] or a.get("retiring") or inst not in px:
        return []
    if a["grid"] is None:
        a["grid"] = grid.new_grid(inst, px[inst][0], a["money"], GRID_STEP_PCT, GRID_SLOTS, FEE[a["market"]])
        return []
    return [grid_sale(a, m["coin"], t, now, "grid line") for t in grid.step(a["grid"], px[inst][0])
            if t["side"] == "sell"]


def _finite(text):
    try:
        return math.isfinite(float(text))
    except (TypeError, ValueError):
        return False


def funding_rates(inst, since, marks, settled=None):
    """Public settled funding, valued at the one-minute mark candle opening at settlement. B196: `settled` gets the span
    this same response proves, from its oldest listed settlement to its newest realized one, and every listed settlement
    in that span (an unrealized one too, so a trade cannot be proven without it). No realized row proves nothing."""
    events = {}
    rows = get("/api/v5/public/funding-rate-history", instId=inst, limit=100)
    if settled is not None:
        listed = [int(row["fundingTime"]) for row in rows]
        realized = [t for t, row in zip(listed, rows) if _finite(row.get("realizedRate"))]
        if realized:
            settled.update(from_ms=min(listed), through_ms=max(realized),
                           slots=sorted(t for t in listed if t <= max(realized)))
    for row in rows:
        ts = int(row["fundingTime"])
        if ts <= since or row.get("realizedRate") in ("", None):
            continue
        rate = float(row["realizedRate"])
        if not math.isfinite(rate):
            continue
        if not rate:
            events[ts] = 0.0
            continue
        if ts not in marks:
            prices = get("/api/v5/market/history-mark-price-candles", instId=inst, bar="1m", after=ts + 60_000, limit=1)
            exact = next((float(c[1]) for c in prices if int(c[0]) == ts), None)
            if exact is None or not math.isfinite(exact) or exact <= 0:
                continue
            marks[ts] = exact
        events[ts] = rate * marks[ts]
    return events


FUNDING_LEDGER = "funding_settled.json"
LEDGER_KEEP_MS = 200 * 86_400_000   # longer than B179's 16-week paired window
FUNDING_WAITS = 8   # closed-trade instruments the funding worker may still look up after their positions closed
SELECTOR_FUNDING_WAIT_MS = 14 * 86_400_000


def note_settled(path, inst, settled):
    """What one settled-funding response proves: every settlement of inst in [from_ms, through_ms]. Overlapping
    proofs join; a gap starts a new interval, so nothing before it counts as proven."""
    if not all(k in settled for k in ("from_ms", "through_ms", "slots")):
        return
    ledger = experiments.read(path, {})
    old, lo, hi, slots = ledger.get(inst), settled["from_ms"], settled["through_ms"], set(settled["slots"])
    if old and old["from_ms"] <= hi and old["through_ms"] >= lo:
        lo, hi, slots = min(lo, old["from_ms"]), max(hi, old["through_ms"]), slots | set(old["slots"])
    lo = max(lo, hi - LEDGER_KEEP_MS)
    ledger[inst] = {"from_ms": lo, "through_ms": hi, "slots": sorted(t for t in slots if t >= lo)}
    experiments.write(path, ledger)


def selector_funding_waits(trades, ledger, now, *, witnessed=(), receipts=None):
    """Keep requesting settlement coverage for recent selector closes after the position is gone."""
    waits = {}
    for trade in trades:
        inst, opened, closed = (trade.get(key) for key in ("inst", "opened_ms", "closed_ms"))
        if (not (trade.get("selector_model") or trade.get("replacement_origin") or trade.get("round_model_version"))
                or not isinstance(trade.get("funding_settlements"), list)
                or not isinstance(inst, str) or type(opened) is not int or type(closed) is not int
                or not now - SELECTOR_FUNDING_WAIT_MS < closed <= now or opened >= closed):
            continue
        cover = ledger.get(inst)
        if cover is None or cover["from_ms"] <= opened and cover["through_ms"] < closed:
            waits[inst] = min(waits.get(inst, opened), opened)
        elif receipts is not None and isinstance(trade.get("ref"), str) and trade["ref"] not in witnessed:
            if receipt := selector_observations.funding_receipt(trade, ledger, now):
                receipts.setdefault(receipt["ref"], receipt)
    return dict(sorted(waits.items(), key=lambda item: item[1])[:FUNDING_WAITS])


class Funding:
    """One public request worker for all paper accounts, outside the quote and exit loop."""
    def __init__(self, ledger=None):
        self.ledger = ledger
        self.closed = {}   # {inst: since_ms} of closed paper trades still waiting for a realized settlement
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="paper-funding")
        self.pending = None
        self.events = {}
        self.next_at = {}
        self.marks = {}

    @staticmethod
    def positions(accounts):
        for a in accounts:
            if a["market"] != "fut":
                continue
            yield from a["positions"]
            yield from b406_control_positions(a)
            g = a["grid"]
            if g:
                slots = g.setdefault("funding_slots", {})
                for i, qty in enumerate(g["held"]):
                    if qty:
                        yield slots.setdefault(str(i), {"inst": g["inst"], "opened_ms": g["opened"][i],
                                                        "side": "long", "qty": qty * a["lev"]})

    def update(self, accounts, now, log):
        if self.pending and self.pending[1].done():
            inst, job, settled = self.pending
            self.pending = None
            try:
                self.events[inst] = job.result()
                if self.ledger is not None:
                    note_settled(self.ledger, inst, settled)
            except Exception as error:
                log.error("RISK", f"{inst}: paper funding unavailable ({type(error).__name__})")
        earliest = {}
        for p in self.positions(accounts):
            inst, since = p["inst"], p["opened_ms"]
            earliest[inst] = min(earliest.get(inst, since), since)
            for ts, cash_per_coin in self.events.get(inst, {}).items():
                if since < ts <= now:
                    p.setdefault("funding_events", {}).setdefault(str(ts), -_sign(p) * p["qty"] * cash_per_coin)
        from engine.learning import compass_exit_capture as capture

        for account in accounts:
            try:
                for inst, since in capture.funding_requests(account).items():
                    earliest[inst] = min(earliest.get(inst, since), since)
                    for ts, cash_per_coin in self.events.get(inst, {}).items():
                        if since < ts <= now:
                            capture.record_funding(account, inst, ts, cash_per_coin)
            except (TypeError, ValueError, KeyError) as error:
                log.error("RISK", f"paper exit capture funding unavailable ({type(error).__name__})")
        if not self.pending:
            due = [inst for inst in earliest if now >= self.next_at.get(inst, 0)]
            if not due and self.ledger is not None:   # open positions first; then closes still waiting for proof
                earliest = self.closed
                due = [inst for inst in earliest if now >= self.next_at.get(inst, 0)]
            if due:
                inst = min(due, key=lambda i: self.next_at.get(i, 0))
                self.next_at[inst] = now + 60_000
                settled = {}
                self.pending = (inst, self.worker.submit(funding_rates, inst, earliest[inst],
                                                         self.marks.setdefault(inst, {}), settled), settled)

    def stop(self):
        self.worker.shutdown(wait=False, cancel_futures=True)


def shared_table(cache):
    """The shared store's per-situation table (data/experience/learn.json), read again when it changed."""
    f = ROOT / "data" / "experience" / "learn.json"
    try:
        at = f.stat().st_mtime
    except OSError:
        return {}
    if (cache.get("shared") or (None,))[0] != at:
        try:
            cache["shared"] = (at, json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return {}
    return cache["shared"][1]


def shared_takes(table, key, weight=None):
    """(takes it, why) from the shared store, Live's and the paper lab's trades together, or None while it knows
    fewer than LEARN_MIN trades in this situation. weight: "pooled" (every trade counts once) or "equal" (each
    source's own average counts the same)."""
    return experience.takes(table, key, LEARN_MIN, weight or SHARED)   # the one rule, Live's smart filter too


def smart_takes(learn, key):
    n, total = learn.get(key, (0, 0.0))
    if n < LEARN_MIN:
        return True, f"still learning: {n} of {LEARN_MIN} trades seen in this situation"
    return total / n > 0, f"{n} trades in this situation averaged {total / n:+.2f}% after costs"


def learn_from(learn, trades):
    """A strategy's futures-10x account takes every signal: its closed trades are what the lab learns from."""
    for t in trades:
        if t.get("key") and t["account"] == f"{t['strategy']} fut 10x":
            n, total = learn.get(t["key"], (0, 0.0))
            learn[t["key"]] = [n + 1, total + t["net"] / t["notional"] * 100]


# ---------- B147: the Live Mirror ----------
def mirror_markets(lab):
    """The markets the mirror needs prices for: Live's coins it holds or waits to open."""
    insts = {p["inst"] for a in lab["accounts"] if a["name"] == MIRROR for p in a["positions"]}
    insts |= {i["inst"] for i in (lab.get("mirror") or {}).get("pending") or [] if i["do"] == "open"}
    return [{"coin": i.split("-")[0], "fut": i, "spot": None} for i in sorted(insts)]


def mirror_step(L, lab, px, now, log_path=None, signals=None):
    """Read Live's new decisions and repeat them on paper: open once Live's entry filled, at Live's share of its equity,
    with the lab's strict fills; close once Live's position went flat, at the touch. An entry is given up (logged) when
    it is older than live_mirror.WAIT_MS before it gets a price, so a Demo restart never opens Live's old trades late.
    signals: a list Live's qualifying signals of this read are added to, for the twins.
    Returns (the trades it closed, how many it opened)."""
    a = next((x for x in lab["accounts"] if x["name"] == MIRROR), None)
    if a is None or a["blown"]:
        return [], 0
    st = lab.setdefault("mirror", {"since_ms": now, "pending": [], "closed": []})
    events, st["pos"] = live_mirror.read_new(log_path or LIVE_LOG, st.get("pos"))
    if signals is not None:
        signals += live_signals(events)
    out, waiting, opened = [], [], 0
    for i in (st.get("pending") or []) + live_mirror.feed(st, events):
        held = next((p for p in a["positions"] if p["inst"] == i["inst"]), None)
        if i["do"] == "close":
            if held is None:   # never opened here: its waiting entry goes too
                waiting = [w for w in waiting if not (w["do"] == "open" and w["inst"] == i["inst"])]
            elif i["inst"] not in px:
                waiting.append(i)   # no price this time: closed at the next one
            else:
                fill = px[i["inst"]][1 if _sign(held) > 0 else 2]   # a market close: a long sells at the bid
                t = close(a, held, fill, "Live closed", now, trigger_ms=i["ts"], processed_ms=now, exit_source="live_mirror")
                out.append(t)
                st["closed"] = (st.get("closed") or [])[-(live_mirror.STORE - 1):] + [{
                    **{k: t.get(k) for k in ("inst", "side", "opened_ms", "closed_ms", "entry", "exit", "notional", "fees", "net")},
                    "live_notional": held["mirror"].get("live_notional"), "live_ms": held["mirror"].get("live_ms")}]
            continue
        if held:
            continue   # Live holds one position per coin: the first one stands
        if now - i["ts"] > live_mirror.WAIT_MS:   # no price in time, or Demo was not running then
            L.log("RISK", "veto", inst_id=i["inst"], reason=f"{MIRROR}: Live's {i['side']} of {i['inst']} is not repeated: "
                  "more than 5 minutes after Live's fill")
            continue
        if i["inst"] not in px:
            waiting.append(i)
            continue
        m = {"coin": i["inst"].split("-")[0], "fut": i["inst"], "spot": None}
        sig = {"action": LONG if i["side"] == "long" else SHORT, "exit": {"stop": 0.0, "tp": 0.0, "be": 0.0, "hold_min": None}}
        p = open_position(a, m, "mirror", sig, f"mirror|{i['side']}|live|live", px, now, ref=i.get("signal_id"))
        p["notional"] = (a["money"] + a["realized"]) * i["share"]   # Live's share of its own equity (its cap ladder)
        p.update(qty=p["notional"] / p["entry"], stop=None, tp=None, be=None, be_done=True,   # Live's own stop is on OKX
                 mirror={"signal_id": i.get("signal_id"), "live_px": i.get("live_px"), "live_notional": i.get("live_notional"),
                         "live_ms": i["ts"]})   # when Live's entry filled: the pairs join on it, not on the paper open
        opened += 1
        L.log("EXECUTOR", "order_placed", ref=f"paper-{now}-mirror-{m['coin']}", ord_id=None, cl_ord_id=None, inst_id=i["inst"],
              reason=f"{MIRROR}: paper {i['side']} as Live, {i['share']:.1%} of the account, nothing sent to OKX")
    st["pending"] = waiting
    return out, opened


def mirror_table(lab, path=None, out=None):
    """The pairs table, Live against the mirror, from Live's own closed trades (logs/paper_lab/mirror.json)."""
    st = lab.get("mirror")
    if not st:
        return None
    try:
        live = json.loads(Path(path or LIVE_CLOSED).read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError, AttributeError):
        live = []
    got = live_mirror.table(st.get("closed") or [], live, int(st.get("since_ms") or 0))
    save({**got, "made": now_ms(), "said": live_mirror.said(got)}, Path(out or OUT / "mirror.json"))
    return got


# ---------- B238: opposite-close twins ----------
# A twin copies its control's entries exactly (the same price, fees and stop; size: the same share of its own money) and
# differs only by the exit: it also closes at the first qualifying opposite signal (B237's rule: the same coin and
# strategy, the other side, a signal the control would have taken as an entry), at the touch, as every paper market
# close. Until then its position closes when the control's does, at the control's fill. After an opposite close it
# stays flat until the control is flat. One episode per control position, however many opposite signals come inside.
# Exploratory paper only: nothing here reaches Live.
def live_signals(events):
    """Live's qualifying signals in its log (its scan's qualified LONG/SHORT rows), in the form the twins read.
    shortcut: "qualified" is Live's cut and filters; Live's later model and smart-filter checks are not applied here."""
    return [{"inst": e["inst_id"], "strategy": e.get("strategy"), "side": "long" if e["action"] == LONG else "short",
             "ts": int(e.get("ts_ms") or 0), "signal_id": e.get("signal_id")}
            for e in events if e.get("module") == "SCANNER" and e.get("event") == "candidate" and e.get("qualified") is True
            and e.get("action") in (LONG, SHORT) and e.get("inst_id")]


def _twin_book(t):
    book = t.setdefault("twin_book", {})
    for k, v in (("open", {}), ("episodes", []), ("strategies", {}), ("n", 0), ("acted", 0), ("signals", 0), ("diff_bps", 0.0)):
        book.setdefault(k, v)
    return book


def _twin_close(t, q, fill, why, at, **times):
    trade = close(t, q, fill, why, at, **times)
    trade["twin_of"] = t["twin_of"]
    return trade


def twin_step(lab, px, now, closed, signals):
    """Every twin after this pass's closes, opens and signals. closed: the pass's closed trades so far; signals: Live's
    (live_signals) and the lab's own (scan) qualifying signals of this pass. Returns (the twins' closed trades, opens)."""
    out, opened = [], 0
    by = {a["name"]: a for a in lab["accounts"]}
    for t in [a for a in lab["accounts"] if a.get("twin_of")]:
        c, book = by.get(t["twin_of"]), _twin_book(t)
        if c is None:
            continue
        mirror = c["name"] == MIRROR
        if mirror:   # which strategy each Live entry came from, by its signal id
            book["strategies"].update({s["signal_id"]: s["strategy"] for s in signals if s.get("signal_id")})
            for k in list(book["strategies"])[:-300]:
                book["strategies"].pop(k)
        held = {(p["twin"]["key"]): p for p in t["positions"] if p.get("twin")}
        ends = {f"{x['inst']}|{x['opened_ms']}": x for x in closed if x["account"] == c["name"]}
        for s in sorted(signals, key=lambda s: s["ts"]):   # the first qualifying one closes; every one is counted
            if ("sig" in s) == mirror:   # Live's signals for the mirror's twin, the lab's own for the others
                continue
            for key, ep in book["open"].items():
                end = ends.get(key)
                if (ep["inst"] != s["inst"] or ep["strategy"] != s["strategy"] or ep["side"] == s["side"]
                        or s["ts"] <= ep["decided_ms"] or (end and s["ts"] >= end["trigger_ms"])
                        or (not mirror and not exit_for(c, s["sig"]))):
                    continue
                ep["signals"] += 1
                q = held.get(key)
                if q is not None and q["inst"] in px:   # shortcut: no price now: the next opposite signal closes it
                    out.append(_twin_close(t, q, px[q["inst"]][1 if _sign(q) > 0 else 2], OPPOSITE, now,
                                           trigger_ms=s["ts"], processed_ms=now, exit_source="opposite_signal"))
                    ep.update(acted=True, twin=out[-1]["net"], twin_notional=q["notional"], twin_exit_ms=now)
                    del held[key]
        alive = {f"{p['inst']}|{p['opened_ms']}" for p in c["positions"]}
        for key in [k for k in book["open"] if k in ends or k not in alive]:   # the control is flat: the episode ends
            ep, x, q = book["open"].pop(key), ends.get(key), held.pop(key, None)
            if q is not None:
                if x is not None:   # the same exit as the control, at its fill and time
                    got = _twin_close(t, q, x["exit"], x["why"], x["closed_ms"], trigger_ms=x["trigger_ms"],
                                      processed_ms=x["processed_ms"], exit_source=x["exit_source"])
                elif q["inst"] in px:   # the control left without a close of its own (archived): leave at the touch
                    got = _twin_close(t, q, px[q["inst"]][1 if _sign(q) > 0 else 2], "control gone", now)
                else:
                    held[key] = q   # no price: it waits for one, the episode with it
                    book["open"][key] = ep
                    continue
                out.append(got)
                ep.update(twin=got["net"], twin_notional=q["notional"])
            if x is not None and "twin" in ep:   # a twin archived on its own loss limit has no result here
                ep.update(control=x["net"], control_notional=x["notional"], closed_ms=x["closed_ms"],
                          diff_bps=round((ep["twin"] / ep["twin_notional"] - x["net"] / x["notional"]) * 1e4, 4))
                book.update(n=book["n"] + 1, acted=book["acted"] + ep["acted"], signals=book["signals"] + ep["signals"],
                            diff_bps=book["diff_bps"] + ep["diff_bps"])
            book["episodes"] = book["episodes"][-(TWIN_KEEP - 1):] + [ep]
        if t["blown"] or t.get("retiring"):
            continue
        for p in c["positions"]:   # the control's new entries, copied once each
            key = f"{p['inst']}|{p['opened_ms']}"
            if key in book["open"] or p["opened_ms"] < t.get("since_ms", 0):
                continue
            base = c["money"] + c["realized"]
            q = {k: deepcopy(v) for k, v in p.items() if k not in ("mirror", "funding_events", "checked_ms", "replay_episode")}
            q["notional"] = p["notional"] / base * (t["money"] + t["realized"]) if base > 0 else 0.0
            q["qty"] = q["notional"] / q["entry"]
            strategy = book["strategies"].get(p.get("ref")) if mirror else p["strategy"]
            q["twin"] = {"key": key, "of": c["name"]}
            t["positions"].append(q)
            book["open"][key] = {"inst": p["inst"], "side": p["side"], "strategy": strategy, "opened_ms": p["opened_ms"],
                                 "decided_ms": int((p.get("mirror") or {}).get("live_ms") or p["opened_ms"]),
                                 "entry": p["entry"], "signals": 0, "acted": False}
            opened += 1
    return out, opened


def twin_report(lab, px, now, out=None):
    """Each twin against its control (logs/paper_lab/opposite_twins.json): episodes, how many closed early, the net
    difference per episode in bps of each one's own size, both accounts' net return and worst drop below their start, and
    the comparison threshold (B229: more than 5% net with the worst drop under 5%). Exploratory: never to Live by itself."""
    from demo_live_shadow import LOSS, PROFIT
    rows = []
    for t in [a for a in lab["accounts"] if a.get("twin_of")]:
        c = next((a for a in lab["accounts"] if a["name"] == t["twin_of"]), None)
        book = _twin_book(t)
        if c is not None and "control_start" not in book:   # the control is judged from the twin's start
            book["control_start"] = book["control_low"] = value(c, px)
        side = {}
        for who, a, start in (("twin", t, t["money"]), ("control", c, book.get("control_start"))):
            worth = equity(a, px, now) if a is not None else None
            low_key = "low" if who == "twin" else "control_low"
            if worth is not None:
                book[low_key] = min(book.get(low_key, start), worth)
            low = book.get(low_key, start)
            side[who] = None if a is None or not start else {
                "net_pct": round((value(a, px) / start - 1) * 100, 3), "worst_drop_pct": round(max(0.0, 1 - low / start) * 100, 3)}
        n = book.get("n", 0)
        tw, co = side["twin"], side["control"]
        meets = bool(tw and co and tw["net_pct"] > float(PROFIT) * 100 and tw["worst_drop_pct"] < float(LOSS) * 100
                     and tw["net_pct"] > co["net_pct"])
        rows.append({"twin": t["name"], "control": t["twin_of"], "label": "exploratory", "since_ms": t.get("since_ms"),
                     "episodes": n, "closed_early": book.get("acted", 0), "opposite_signals": book.get("signals", 0),
                     "open_episodes": len(book.get("open") or {}),
                     "diff_mean_bps": round(book.get("diff_bps", 0.0) / n, 2) if n else None,
                     "accounts": side, "meets_bar": meets,
                     "said": (f"{n} episodes, {book.get('acted', 0)} closed early; twin minus control "
                              f"{book.get('diff_bps', 0.0) / n:+.1f} bps an episode" if n else "no finished episode yet")
                             + ("; meets the bar (exploratory, never to Live by itself)" if meets else ""),
                     "last": (book.get("episodes") or [])[-50:]})
    got = {"made": now, "rule": "close at the first qualifying opposite signal: the same coin and strategy, the other side, "
                                "a signal the control would have taken (B237); otherwise the control's exit",
           "bar": f"net above {float(PROFIT):.0%} and worst drop under {float(LOSS):.0%} (B229), and above its control",
           "twins": rows}
    save(got, Path(out or OUT / "opposite_twins.json"))
    return got


# ---------- what the dashboard's Demo page reads ----------
def _row(a, inst, side, qty, entry, mark, stop, tp, be, opened, fee_in, now, fee_out=None, funding=0.0):
    sign = 1 if side == "long" else -1
    pct = lambda v: (v / entry - 1) * sign if v else None   # noqa: E731
    upl = sign * qty * (mark - entry)
    return {"inst_id": inst, "side": side, "sz": qty, "entry_px": entry, "mark_px": mark, "stop_px": stop, "stop_pct": pct(stop),
            "stop_confirmed": True, "be_px": be, "be_pct": pct(be), "tp_px": tp, "tp_pct": pct(tp), "tp_on_okx": False,
            "liq_px": None, "upl": upl, "net": upl + funding - fee_in - qty * mark * (FEE[a["market"]] if fee_out is None else fee_out),
            "funding": funding, "ccy": "USD", "opened_ms": opened,
            "mark_ts_ms": now, "move": pct(mark), "exit_rule": a["name"], "paper": True}


def board(lab, px, now):
    """Everything the Demo page shows that is not in the bot-style log: the scoreboard, the open positions (in the
    form of dashboard_data._market_positions) and what was learned."""
    accounts, positions = [], []
    cal = fs.starter(real_cal(), [m["coin"] for m in lab["markets"]])
    for a in lab["accounts"]:
        a["costs_said"] = fs.ASSUMED if cal.get("starter") else fs.round_notice(ROOT, a.get("round_id"))
        g = a["grid"]
        held = [(i, qty) for i, qty in enumerate(g["held"]) if qty] if g else []
        accounts.append({"name": a["name"], "costs_said": a["costs_said"], "strategy": a["strategy"], "market": "futures" if a["market"] == "fut" else "spot",
                         "exit": {"1H": "1 hour", "15m": "15 min", "5m": "5 min"}.get(a["bar"], "grid lines" if a["strategy"] == "grid" else "Live's own" if a["strategy"] == "mirror" else "weekly CMOM rebalance" if a["strategy"] == "cmom" else "its own")
                         + (" + Cow Milker" if a.get("milk") else "")   # an evo (or cow) account's lock shows
                         + (f", first stop max {a['stop_cap']:.1%}" if a.get("stop_cap") else "")
                         + (", per cell" if a["strategy"] == "switch" else "")   # the switch's cell picks the exit
                         + (" · frozen adaptive exit" if a.get("policy") else "")
                         + (f" · {a['exit_variant']} exit frozen at the fill" if a.get("exit_variant") else "")
                         + (" or the first opposite signal" if a.get("opposite") else ""),
                         **({"exit_test": True} if a.get("exit_test") else {}),
                         "full": full(a, "long") or full(a, "short"),
                         **({"strategies": a["strategies"]} if a.get("strategies") else {}),
                         "lev": a["lev"], "money": a["money"], "value": value(a, px), "open": len(held) if g else len(a["positions"]),
                         "trades": a["trades"], "wins": a["wins"], "net_closed": a["realized"], "worst": a["worst"], "blown": a["blown"],
                         "placed": a.get("placed"), "filled": a.get("filled"),
                         **({"model_fault": a["model_fault"]} if a.get("model_fault") else {}),
                         "taken": a.get("taken"), "left": a.get("left"),
                         "since_ms": a.get("since_ms"), "per_trade": a.get("per_trade"), "earlier": a.get("earlier"),
                         "live_coins": a.get("live_coins"),   # the same account on Live's coins alone
                         "drain_only": bool(a.get("drain_only")),
                         "experiment_id": a.get("experiment_id"), "control": a["name"] in experiments.CONTROLS,
                         **({"selector_model": a["selector_model"], "selector_mode": a.get("selector_mode"),
                             "challenger_tag": SELECTOR_ACCOUNTS.get(a["selector_model"], a["selector_model"]),
                             "selector_policy": a.get("selector_policy"), "selector_wait": a.get("selector_wait"),
                             "selector_mix": a.get("selector_mix"),
                             "selector_mix_window": a.get("selector_mix_window"),
                             "selector_unscored": list(b275_strategies.NAMES), "taken": a.get("taken", 0),
                             "left": a.get("left", 0), "live_eligible": not experiments.live_blocked(a),
                             "exit": f"Model + selector · {a.get('selector_wait') or a.get('selector_mode') or 'draining'}"
                                     + (f" · Frozen margin {a['selector_policy']['margin_bps']:.2f} bps"
                                        if a.get("selector_mode") == "strict" and "margin_bps" in (a.get("selector_policy") or {}) else "")
                                     + f" · No scores for {', '.join(b275_strategies.NAMES)}; ARF calibration unavailable"}
                            if a.get("selector_model") else {}),
                         "three_level": a.get("three_level"), "adapt": three_level.shown(a),
                         "loss_limit_hit": a.get("loss_limit_hit", False),
                         "model_facts": a.get("model_facts"),
                         "removing": bool(a.get("removed_by_owner")), "removal_refused": a.get("removal_refused"),
                         **({"round_id": a["round_id"], "model_version": a["round_model_version"],
                             "live_eligible": False, "exit": "Pinned round exits"} if a.get("round_id") else {}),
                         **({"adaptive_said": said} if (said := "Lost 10%: opens no new trades." if a.get("round_id") and a.get("loss_limit_hit") else a.get("adaptive_said")) else {}),
                         "label": "experimental" if a.get("round_id") else "unproven" if a.get("unproven") else
                         "exploratory" if a.get("experiment_id") or a.get("twin_of") else None})
        if held and g["inst"] in px:   # a grid is one line: all its slots together, sold next at its nearest line
            qty = sum(q for _i, q in held)
            positions.append(_row(a, g["inst"], "long", qty * a["lev"], len(held) * g["slot_usd"] * (1 - g["fee"]) / qty,
                                  px[g["inst"]][0], None, min(g["lines"][i + 1] for i, _q in held), None,
                                  min(g["opened"][i] for i, _q in held), len(held) * g["slot_usd"] * g["fee"] * a["lev"], now,
                                  g["fee"], sum(position_funding(p, now) for p in g.get("funding_slots", {}).values())))
        positions += [_row(a, p["inst"], p["side"], p["qty"], p["entry"], px[p["inst"]][0], p["stop"], p["tp"], p["be"],
                           p["opened_ms"], p["notional"] * p.get("fee_in", FEE[a["market"]]), now,
                           p.get("fee_out"), position_funding(p, now)) for p in a["positions"] if p["inst"] in px]
    exits = {r["name"]: r["exit"] for r in accounts}
    for r, a in zip(accounts, lab["accounts"]):   # the control's exit, or the first opposite signal
        if a.get("twin_of"):
            r.update(exit=f"{exits.get(a['twin_of'], 'its control')} or the first opposite signal", twin_of=a["twin_of"])
    learned = []
    for key, (n, total) in sorted(lab["learn"].items(), key=lambda kv: -kv[1][0]):
        strategy, side, cw, bw = key.split("|")
        learned.append({"strategy": strategy, "side": side, "crowd": cw, "book": bw, "n": n, "avg": total / n,
                        "smart": "learning" if n < LEARN_MIN else "takes" if total > 0 else "skips"})
    return {"start_ms": lab["start_ms"], "last_ms": now, "costs": fs.panel(cal), "coins": [m["coin"] for m in lab["markets"]], "learn_min": LEARN_MIN,
            "limits": {"since_ms": lab.get("limits_since_ms"), "open": limits.MAX_OPEN, "one_way": limits.MAX_ONE_WAY},
            "strict_since_ms": lab.get("strict_since_ms"),   # fills calibrated on Live's real costs from then on
            "strategies_off": lab.get("strategies_off"),   # what this Demo keeps out of new entries now
            "switches_unreadable": lab.get("switches_unreadable"),
            "accounts": accounts, "positions": positions, "learned": learned, "models_sitting_out": list(SAT_OUT),
            "live_coins": lab.get("live_coins"), "coins_left_out": lab.get("coins_left_out"),
            "money": sum(a["money"] for a in lab["accounts"]), "value": sum(r["value"] for r in accounts)}


def note_closed(lab, trades=()):
    """The page's Closed trades, in the form of the bot's closed_trades.json: newest first, the last 300."""
    path = OUT / "logs" / "demo" / "closed_trades.json"
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        rows = []
    present = {row.get("key") for row in rows}
    for t in trades:
        key = t.get("archive_trade_id") or f"{t['closed_ms']}-{t['account']}-{t['inst']}"
        if (t.get("archive_trade_id") or t.get("round_decision_id")) and key in present:
            continue
        present.add(key)
        rows.insert(0, {"key": key, "inst_id": t["inst"], "direction": t["side"],
                        "open_ms": t["opened_ms"], "close_ms": t["closed_ms"], "entry_px": t["entry"], "exit_px": t["exit"],
                        "size": t["qty"], "gross": t["gross"], "fees": t["fees"], "funding": t.get("funding", 0.0),
                        "net": t["net"], "ccy": "USD",
                        "fully_closed": True, "by_bot": True, "closed_by": "bot", "exit_rule": t["account"],
                        **{k: t[k] for k in (*EXIT_TIMES, *EXPERIMENT_TRADE_FIELDS) if k in t}})
    rows.sort(key=lambda t: t.get("close_ms") or 0, reverse=True)
    totals = lab["accounts"] + lab.get("retired_totals", [])
    n = sum(a["trades"] for a in totals)
    total = {"ccy": "USD", "net_closed": sum(a["realized"] for a in totals), "trades_closed": n,
             "net_partial": 0.0, "trades_partial": 0, "missing": 0}
    save({"paper": True, "rows": rows[:300], "totals": [total] if n else [], "unrealized": [], "synced_ms": now_ms()}, path)


def keep_trades(trades, path=None):
    """Keep actual paper P&L without changing B67's existing experience input."""
    groups = {}
    for trade in trades:
        research = trade.get("experiment_id") or trade.get("why") == experiments.LOSS_REASON
        file = Path(path) if path is not None else OUT / ("experiment_trades.jsonl" if research else "trades.jsonl")
        groups.setdefault(file, []).append(trade)
    for file, records in groups.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        with append_jsonl(file, sync=True) as fh:
            for trade in records:
                row = _trade_row(trade, ordinary=path is None and file.name == "trades.jsonl")
                fh.write(json.dumps(row) + "\n")


def _trade_row(t, *, ordinary=False):
    more = ("why", "b406_trade", "strategy", "coin", "inst", "side", "entry", "exit", "qty", "notional", "fees", "funding", "ref", "ref_px",
            "limit", "inputs", "mirror", "twin_of", "archive_trade_id", *EXIT_TIMES, *EXPERIMENT_TRADE_FIELDS)
    net = t["net"]
    row = {"account": t["account"], "opened_ms": t["opened_ms"], "closed_ms": t["closed_ms"],
           "net": round(net, 6), **{k: t[k] for k in more if k in t}}
    # which settlements this trade was charged, for the coverage proof (B240: every trade, so a
    # normal Demo account's funding can be proven too; spot simply lists none)
    if t.get("experiment_id") or t.get("inst"):
        row["funding_settlements"] = sorted(int(ts) for ts in t.get("funding_events", {}))
    if ordinary and t.get("funding"):
        row.update(net=round(net - t["funding"], 6), net_after_funding=round(net, 6))
    if (t.get("round_decision_id") and (t.get("round_exit_plan") or t.get("round_native_plan"))
            and {"fee_in", "fee_out"} <= t.keys()):
        row.update(round_exit_net=t["net"], fee_in=t["fee_in"], fee_out=t["fee_out"])
        if t.get("round_exit_regime"):
            row["round_exit_regime"] = t["round_exit_regime"]
    if "round_position_path" in row:
        row["funding_events"] = t.get("funding_events", {})
    return row


def flush_round_journal(lab):
    """Publish the book's committed decision and close batch, also after a crash mid-flush."""
    pending = lab.get("round_pending", {})
    if not pending:
        return
    try:
        compass_journal.save_batch(
            OUT, pending.get("decisions", {}),
            [_trade_row(trade) for trade in pending.get("closes", ())],
        )
    except (OSError, sqlite3.Error):
        logging.getLogger(__name__).exception("Compass SQLite journal unavailable, recovering to JSONL")
    else:
        lab.pop("round_pending", None)
        return
    try:
        _flush_legacy_round_journal(pending)
    except OSError:
        logging.getLogger(__name__).exception("Compass evidence pending in paper book, JSONL recovery failed")
        pending["recover"] = True
        return
    lab.pop("round_pending", None)


def _flush_legacy_round_journal(pending):
    for cid, rows in pending.get("decisions", {}).items():
        path = OUT / "decisions" / f"{cid}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        # The book is the sole writer for these IDs. Only the latest committed batch can need recovery.
        written = {row.get("decision_id") for row in read_jsonl(path)} if pending.get("recover") else set()
        with append_jsonl(path, sync=True) as fh:
            for row in rows:
                if row["decision_id"] not in written:
                    fh.write(round_accounts.encoded(row).decode() + "\n")
    if trades := pending.get("closes"):
        refs = {t["ref"] for t in trades}
        written = {t.get("ref") for t in read_jsonl(OUT / "experiment_trades.jsonl", containing=tuple(refs))
                   if t.get("ref") in refs}
        keep_trades([t for t in trades if t["ref"] not in written])


def paper_history():
    for file in ("trades.jsonl", "experiment_trades.jsonl"):
        for trade in (compass_journal.read_trades(OUT) if file == "experiment_trades.jsonl"
                      else experiments.json_lines(OUT / file)):
            if "net_after_funding" in trade:
                trade["net"] = trade["net_after_funding"]
            yield trade


def log_start(L, lab):
    L.log("RUNNER", "start", mode="demo", env="demo", inst_id=lab["markets"][0]["fut"], multi_market=True, leverage=1,
          exit_rule="paper lab", paper=True, accounts=len(lab["accounts"]), markets=[m["coin"] for m in lab["markets"]])


def log_exit(L, t):
    """An exit is Risk's work, as in the bot; the paper order and its fill are the Executor's."""
    oid, said = f"paper-{t['closed_ms']}-{t['account'].replace(' ', '-')}", f"{t['account']}: {t['why']} at {t['exit']:,.6g}"
    L.log("RISK", {"take profit": "take_profit", "time limit": "time_exit", "grid line": "take_profit",
                   "Live closed": "position_flat", OPPOSITE: "position_flat",
                   "control gone": "position_flat"}.get(t["why"], "stop_hit"),   # the mirror closes with Live
          ref=oid, inst_id=t["inst"], reason=said, px=round(t["exit"], 8), **{k: t[k] for k in EXIT_TIMES if k in t})
    L.log("EXECUTOR", "order_close_placed", ref=oid, ord_id=oid, cl_ord_id=None, inst_id=t["inst"], reason="paper order, nothing sent to OKX")
    L.log("EXECUTOR", "fill_filled", ref=oid, inst_id=t["inst"], state="filled", acc_fill_sz=round(t["qty"], 8), avg_px=round(t["exit"], 8))
    L.position_closed(t["inst"], t["gross"], reason=f"{t['account']}: {t['side']} {t['entry']:,.6g} -> {t['exit']:,.6g}, net {t['net']:+.2f} USD")
    L.fees += t["fees"]
    L.log("LOGGER", "fee", ref=oid, fee=round(t["fees"], 6), ccy="USD", ord_id=oid)


def exit_history(inst, cutoff, recipe, cache, *, read=None, public=None):
    """Fetch each needed closed timeframe once per market and boundary."""
    read = candles if read is None else read
    public = get if public is None else public
    bars = [r["atr_bar"] for r in recipe["auto_rules"]] if recipe["atr_bar"] == "auto" else [recipe["atr_bar"]]
    sizes = {bar: max(int(recipe["atr_period"]) + 1, int(recipe.get("sr_lookback") or 0)) for bar in bars}
    sizes.update({bar: 300 for bar in FAR_BARS} if recipe.get("sr_swing") else {})
    listing_key = (inst, "listed_ms")
    out = {}
    for bar, count in sizes.items():
        swing = bar in FAR_BARS
        step = BAR_MS[bar] if bar in BAR_MS else FAR_BARS[bar]
        boundary = cutoff // step * step
        key = (inst, bar)
        start_key = (inst, bar, "swing_start_ms")
        start_ms = cache.get(start_key, cache.get(listing_key))
        if swing:
            count = experiments.swing_bar_count(cutoff, step, start_ms)
        if key not in cache or cache[key][0] != boundary or len(cache[key][1]) < count:
            venue_bar = "1Dutc" if bar == "1D" else bar
            # The current open bar can occupy one of the returned slots.
            rows = read(inst, venue_bar, min(300, count + 1))
            if swing:
                rows = [row for row in rows if row["ts"] < boundary]
                if 0 < len(rows) < count:
                    more = public("/api/v5/market/history-candles", instId=inst, bar=venue_bar,
                               after=rows[0]["ts"], limit=count - len(rows))
                    rows = closed_candles(more) + rows
                    if len(rows) < count and listing_key not in cache:
                        instruments = public("/api/v5/public/instruments", instType="FUTURES", instId=inst)
                        listed_ms = next((int(item["listTime"]) for item in instruments
                                          if item["instId"] == inst and item.get("listTime")), None)
                        if listed_ms and listed_ms < cutoff:
                            cache[listing_key] = listed_ms
                    listed_ms = cache.get(listing_key)
                    if listed_ms is not None:
                        if not more:
                            # An empty older page proves where this timeframe starts trading.
                            start_ms = max(listed_ms, rows[0]["ts"])
                        elif start_ms is None:
                            start_ms = listed_ms
                        count = experiments.swing_bar_count(cutoff, step, start_ms)
                # Cache only complete windows so stale venue responses can recover on the next scan.
                rows = experiments.completed(rows, cutoff, step, count)
                if start_ms is not None:
                    cache[start_key] = start_ms
            cache[key] = boundary, rows
        out[bar] = cache[key][1]
        if swing and start_ms is not None:
            out.setdefault("swing_start_ms", {})[bar] = start_ms
    if listing_key in cache:
        out["listed_ms"] = cache[listing_key]
    return out


def execution_fault(L, acct, now, reason, **details):
    inactivity.note(acct, now, "execution_fault")
    L.log("RISK", "paper_execution_fault", account=acct["name"], reason=reason, **details)


class TargetCohortUnavailable(RuntimeError):
    """Re-score without the alternate if the actual fill cannot prove target-only execution."""


def round_target_plan(side, fill, cutoff, recipes, history):
    from engine.learning import exit_evidence

    control, alternate = (experiments.exit_plan(side, fill, cutoff, recipes[name], history, atr)
                          for name in (exit_evidence.CONTROL, exit_evidence.ALTERNATE))
    terms = exit_evidence.plan_terms(side, fill, control)
    if terms and terms == exit_evidence.plan_terms(side, fill, alternate):
        return alternate
    raise TargetCohortUnavailable("the automatic exit differs in ATR or protection")


def execute_experiment(L, acct, market, strategy, sig, vid, recipe, cutoff, px, cache, *, round_manifest=None):
    """Execute the chosen action with the existing paper size, costs and fill path."""
    from engine.learning.strategy_registry import NATIVE_EXITS, native as is_native

    inst = market["fut"]
    selector = acct.get("selector_policy") if acct.get("selector_model") else None
    replacement = acct.get("replacement_policy") if acct.get("strategy") == "model_replacement" else None
    experiment_id = experiments.account_id(acct) if selector else acct["experiment_id"]
    policy_hash = selector["version"] if selector else acct["experiment_hash"]
    limit = (round_manifest["position_limit"] if round_manifest else selector["position_limit"] if selector
             else replacement["position_limit"] if replacement
             else acct["experiment"]["definition"]["position_limit"])
    ref = f"{experiment_id}:{cutoff}:{inst}"
    now = now_ms()
    inactivity.note(acct, cutoff, "approval")

    def deadline_missed(at):
        if cutoff <= at < cutoff + MINUTE_MS:
            return False
        execution_fault(L, acct, cutoff, "decision-minute deadline missed", fault="deadline_miss",
                        ref=ref, inst_id=inst, decision_ms=cutoff, deadline_ms=cutoff + MINUTE_MS, observed_ms=at)
        return True

    if deadline_missed(now):
        return None
    if not eligible(acct, market, sig, px, now) or (limit is not None and len(acct["positions"]) >= limit):
        L.log("RISK", "veto", ref=ref, inst_id=inst, reason=full(acct, "long" if sig.get("action") == LONG else "short") or "paper exposure or cooldown limit")
        inactivity.note(acct, cutoff, "cap")
        return None
    try:
        native = round_manifest is not None and is_native(vid)
        native_plan = sig["plans"].get(vid) if "plans" in sig else sig.get("b277_plan")   # the plan of the chosen setting
        if round_manifest is not None:
            if (recipe != round_manifest["exit_recipes"].get(vid) or native != (strategy in NATIVE_EXITS)
                    or native != bool(native_plan) or native != is_native(recipe.get("exit_rule") or "")):
                raise ValueError("chosen round exit does not match the pinned plan")
            if native:
                if recipe.get("max_hold_minutes") != b275_strategies.MAX_HOLD_MINUTES:
                    raise ValueError("chosen native exit does not match the pinned deadline")
                sig = {**sig, "exit": None, "b277_plan": native_plan}
        history = None if native else exit_history(inst, cutoff, recipe, cache)
        now = now_ms()
        if deadline_missed(now):
            return None
        if not executable_quote(px, inst, now):
            px = prices([market])
            now = now_ms()
        if deadline_missed(now):
            return None
        if not executable_quote(px, inst, now):
            raise ValueError("no fresh bid/ask in the decision minute")
        plan = None if native else lambda side, fill: experiments.exit_plan(side, fill, cutoff, recipe, history, atr)
        if round_manifest and vid == "auto_bodem":
            def plan(side, fill):
                try:
                    return round_target_plan(side, fill, cutoff, round_manifest["exit_recipes"], history)
                except (ValueError, KeyError, TypeError) as error:
                    raise TargetCohortUnavailable("the fill lacks executable target evidence") from error
        p = open_position(acct, market, strategy, sig, None, px, now, ref=ref, plan=plan, deadline=cutoff + MINUTE_MS)
    except (OSError, ValueError, TypeError, KeyError) as error:
        if not deadline_missed(now_ms()):
            execution_fault(L, acct, cutoff, str(error), fault="fill_input", ref=ref,
                            inst_id=inst, decision_ms=cutoff)
        return None
    p.update(experiment_id=experiment_id, exit_variant=vid, decision_ms=cutoff, fill_delay_ms=now - cutoff,
             policy_hash=policy_hash)
    if native:
        p["round_native_plan"] = {**native_plan, "stop": p["stop"], "tp": p["tp"], "deadline_ms": p["deadline"],
                                  "recipe_sha256": round_accounts.digest(recipe)}
    elif round_manifest is not None:
        p["round_exit_plan"] = {"stop": p["stop"], "tp": p["tp"], "deadline_ms": p["deadline"],
                                "recipe_sha256": round_accounts.digest(recipe)}
    L.log("EXECUTOR", "fill_filled", ref=ref, inst_id=inst, state="filled", avg_px=p["entry"], acc_fill_sz=round(p["qty"], 8),
          experiment_id=p["experiment_id"], policy_hash=p["policy_hash"], exit_variant=vid,
          decision_ms=cutoff, fill_delay_ms=p["fill_delay_ms"], reason="paper experiment fill, nothing sent to OKX")
    return p


def adaptive_check(L, acct, p, px, now, decide):
    """Check only the current decision boundary, after the base exit has had precedence."""
    if p.get("adaptive_disabled"):
        return None
    anchor = (p["opened_ms"] + MINUTE_MS - 1) // MINUTE_MS * MINUTE_MS
    boundary = now // MINUTE_MS * MINUTE_MS
    checked = p.get("adaptive_checked", 0)
    minutes = (boundary - anchor) // MINUTE_MS
    next_check = checked + 15
    if minutes < next_check or next_check > 360:
        return None
    inst = p["inst"]
    def stale_quote():
        if p.get("adaptive_stale_ms") != boundary:
            p["adaptive_stale_ms"] = boundary
            L.log("RISK", "paper_adaptive_skipped", inst_id=inst, ref=p["ref"], decision_ms=boundary,
                  reason="no fresh executable bid/ask; base exit remains in force")

    try:
        if minutes != next_check:
            raise ValueError("adaptive check missed its decision minute")
        if not executable_quote(px, inst, now):
            stale_quote()
            return None
        back = p.get("adaptive_bars", [])
        new = experiments.completed(candles(inst, "1m", 20), boundary, MINUTE_MS, 15)
        bars = [*back, *new]
        if [b["ts"] for b in bars] != list(range(anchor, boundary, MINUTE_MS)):
            raise ValueError("adaptive closed-minute gap")
        acted = decide(p, bars, minutes)
        fill_ms = now_ms()
        quote = executable_quote(px, inst, fill_ms)
        if not quote or fill_ms // MINUTE_MS * MINUTE_MS != boundary:
            stale_quote()
            return None
    except (OSError, ValueError, TypeError, KeyError) as error:
        p["adaptive_disabled"] = True
        L.log("RISK", "paper_adaptive_skipped", inst_id=inst, ref=p["ref"], reason=str(error))
        return None
    p.update(adaptive_checked=minutes, adaptive_bars=bars)
    L.log("RISK", "paper_adaptive_decision", inst_id=inst, ref=p["ref"], action="close" if acted else "hold",
          policy_hash=p["policy_hash"], decision_ms=boundary, window_start_ms=anchor, window_end_ms=boundary,
          quote_ms=px.touches[inst], check_minutes=minutes)
    if acted:
        trade = close(acct, p, quote[1 if _sign(p) > 0 else 2], "in-position policy", fill_ms, trigger_ms=boundary,
                      exit_source="paper_adaptive_quote")
        return {**trade, "adaptive_window_start_ms": anchor, "adaptive_window_end_ms": boundary,
                "adaptive_quote_ms": px.touches[inst]}
    return None


def manage_experiment(L, acct, px, now, missed, processed_ms, missing_minutes, decide=None):
    closed = manage(acct, px, now, missed, processed_ms=processed_ms, missing_minutes=missing_minutes)
    if decide:
        for p in list(acct["positions"]):
            if p.get("exit_variant") == "cow_milker":
                trade = adaptive_check(L, acct, p, px, now, decide)
                if trade:
                    closed.append(trade)
    return closed


def experiment_analyst():
    """The analyst settings Training's outcome table freezes into every version (strategy_selector.signal_recipe):
    train_entry_model.settings("cow_milker"), so the experiment slots follow Training's own cut (B293: 0.30). Demo's
    normal accounts keep MIN_SCORE. A version frozen with other settings is refused by experiment_recipes()."""
    import train_entry_model as tm
    an = tm.settings("cow_milker")["analyst"]
    return AnalystConfig(**{k: v for k, v in an.items() if k in AnalystConfig.__dataclass_fields__})


def frozen_signals_hold(candidate):
    """A breakout or accel version gets the lab's signals only while the lab's signal settings (its score
    cut included) are the ones frozen into it. experiment_recipes() refuses a different freeze at load; this asks again
    at every decision, for a version loaded before the settings changed (Demo and Live routing alike). A B135 entry
    recipe brings its own frozen cut; no frozen analyst here means the loader already checked it."""
    definition = candidate.get("definition") or {}
    analyst = (definition.get("signal_recipe") or {}).get("analyst")
    if definition.get("entry_recipe") or analyst is None:
        return True
    try:
        return asdict(AnalystConfig(**analyst)) == asdict(experiment_analyst())
    except TypeError:
        return False


def _forecast_observation(forecast, cutoff):
    """Pin the exact cache record the decision already read, when its timestamps cover the cutoff."""
    if not isinstance(forecast, dict):
        return None
    issued, target = forecast.get("made_ms"), forecast.get("target_ms")
    values = [forecast.get(name) for name in ("lo", "close", "hi")]
    if (type(issued) is not int or type(target) is not int or not 0 < issued <= cutoff < target
            or not all(type(v) in (int, float) and math.isfinite(v) for v in values)
            or not values[0] <= values[1] <= values[2]):
        return None
    try:
        body = json.dumps(forecast, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError):
        return None
    return {"cache_sha256": hashlib.sha256(body).hexdigest(), "issued_ms": issued, "target_ms": target}


def experiment_signal(inst, c1, cutoff, inputs, strategy="breakout", vol=None):
    """The breakout (or, B289, accel) signal and cost gate used by the outcomes table. accel reads Binance's 1-minute
    volume (vol, by minute) and the last two whole 5m bars, as the replay's signals_each."""
    closed = experiments.completed(c1, cutoff, MINUTE_MS, TRAINING_WINDOW)
    probe = round_native_signal(inst, closed, strategy, vol, experiment_analyst())
    if probe is None:
        return None
    action, raw, afterward = probe
    extra = inputs.extra(inst, cutoff)   # point in time: the trainer's publish rules at the cutoff
    forecast = live_forecast(inst, cutoff)
    vector = assist.one_model_vector(closed, action, raw, extra, forecast)
    if vector is None:
        raise ValueError(f"{strategy} decision-time features unavailable")
    row = {k: float(v) if math.isfinite(v) else None for k, v in zip(assist.ONE_MODEL_INPUTS, vector)}
    wild = extra.get("btc_wild")
    row["btc_wild"] = float(wild) if isinstance(wild, (int, float)) and math.isfinite(wild) else None
    made = forecast.get("made_ms") if forecast else 0
    observed = closed[-1].get("available_ms")
    # The nominal close is insufficient evidence of when the confirmed candle was received.
    available = max(closed[-1]["ts"] + MINUTE_MS, made, observed) if type(made) is int and type(observed) is int else None
    signal = {"coin": inst.split("-")[0] + "USDT", "strategy": strategy, "inputs": row, "action": action,
              "score": round(afterward, 4), "ts_ms": cutoff, "inst_id": inst, "available_ms": available}
    if receipt := _forecast_observation(forecast, cutoff):
        signal["forecast_observation"] = receipt
    return signal


def round_native_signal(inst, closed, strategy, vol, cfg, cost_bps=OUTCOME_COST_BPS):
    if strategy == "accel":
        got = accel_signal(closed if vol is None else accel_candles(closed, {"binance_vol_1m": vol}),
                           to_5m(closed)[-2:], None, AccelConfig())
        action, raw = got["action"], got["score"]
    else:
        signal = Analyst(cfg)._evaluate({"inst_id": inst, "ts": closed[-1]["ts"], "candles": closed})
        action, raw = signal.action, signal.score
    if action not in (LONG, SHORT):
        return None
    afterward = raw - 0.01 * cost_bps
    return (action, raw, afterward) if afterward >= cfg.min_score else None


def load_selector_base(now, candidate_id=None, *, frozen_candidate=None):
    offered = (frozen_candidate,) if frozen_candidate is not None else experiments.read(
        ROOT / "logs" / "training" / "demo_candidates.json", {}).get("candidates", ())
    candidates = [c for c in offered if c.get("kind") == "selector"
                  and (candidate_id is None or c.get("id") == candidate_id)
                  and type(c.get("frozen_ms")) is int and c["frozen_ms"] <= now]
    candidate = max(candidates, key=lambda c: (c["frozen_ms"], c["id"]))
    allowed = ("logs/training/selector",)
    for spec in candidate.get("artifacts", ()):
        path = experiments.artifact_path(ROOT, spec["path"], allowed)
        if "login" in spec["path"].lower() or "login" in path.relative_to(ROOT.resolve()).as_posix().lower():
            raise ValueError("invalid policy artifact path")
    files = experiments.assets(ROOT, candidate, allowed)
    bundle = load_experiment(candidate, files)
    if (bundle["model"]["descriptor"]["rule"] != MODEL_RULE or MODEL_RULE not in candidate["variants"]
            or not isinstance(candidate["margin_bps"], (int, float)) or not math.isfinite(candidate["margin_bps"])):
        raise ValueError("selector reference exit or margin differs from the paper model contract")
    return {**bundle, "model": {**bundle["model"], "predict": partial(bundle["model"]["predict"], num_threads=1)}}


def selector_account_policies(lab, run, why=None):
    bundle, models = run["bundle"], run["models"]
    for acct in lab["accounts"]:
        if not (model_id := acct.get("selector_model")):
            continue
        if model_id not in models:
            from engine.learning.learned_loop import retire_removed
            acct["selector_model"] = model_id
            retire_removed(acct)
            acct["selector_policy"] = None
            acct["selector_wait"] = "removed model family; drain only"
            continue
        model = models[model_id]
        acct["selector_wait"] = model.reason or why
        acct["selector_policy"] = None
        if bundle is None or not model.available:
            continue
        identity = model.identity
        if acct["selector_mode"] == "learn" and identity.get("label_cost", "fixed") != "fixed":
            acct["selector_wait"] = "The model's reference cost needs calibration"
            continue
        candidate = bundle["candidate"]
        strategies = sorted(set(model.strategies) & set(candidate["strategies"]))
        if not strategies:
            acct["selector_wait"] = "The model and selector share no strategy codes"
            continue
        definition = {"model": identity["version"], "selector": candidate["id"],
                      "mode": acct["selector_mode"], "recipe": "B393"}
        generation = {"generation": run["generation"]} if run.get("generation") else {}
        version = experiments.definition_id({**definition, **generation})
        acct["selector_policy"] = {"version": version, "model_version": identity["version"],
                                   "candidate": candidate["id"], "frozen_ms": run.get("frozen_ms", candidate["frozen_ms"]),
                                   "margin_bps": selector_models.STRICT_MARGIN_BPS, "strategies": strategies,
                                   "position_limit": candidate["definition"]["position_limit"],
                                   **generation}


def refresh_model_selectors(L, lab, now, run):
    """Keep the last verified Demo snapshot until the whole new generation can replace it."""
    if "baseline_models" not in run:
        return run
    if (now >= run.get("dependency_retry_ms", now + 1)
            and any(model.reason and "is not installed" in model.reason for model in run["baseline_models"].values())):
        previous = run
        refreshed = load_model_selectors(lab, now, L=L)
        if refreshed.get("generation") == previous.get("generation") or not previous.get("generation"):
            return refreshed
        run["dependency_retry_ms"] = now + 300_000
        selector_account_policies(lab, run)
    try:
        raw = selector_models.read_generation_pin(ROOT)
    except FileNotFoundError:
        return run
    except (OSError, ValueError, RuntimeError) as error:
        if L is not None and run.get("pin_read_error") != type(error):
            L.log("RISK", "paper_selector_refresh_skipped", reason=type(error).__name__)
        run["pin_read_error"] = type(error)
        return run
    run.pop("pin_read_error", None)
    try:
        if raw == run.get("pin"):
            return run
        pin = selector_models.parse_generation(raw)
        cutoff = now // MINUTE_MS * MINUTE_MS
        if pin["frozen_ms"] > cutoff:
            return run
        if pin["version"] == run.get("generation") or pin["frozen_ms"] < run.get("frozen_ms", 0):
            raise ValueError("stale or changed Demo generation")
        base_id = pin["selector"]["base_candidate"]
        base = run["base_bundle"]
        if base is None or base["candidate"]["id"] != base_id:
            from engine.learning import demo_selector_evidence

            plan = demo_selector_evidence.load_plan(ROOT, pin["version"])
            if plan is None:
                base = load_selector_base(pin["frozen_ms"], base_id)
            else:
                if plan["generation_manifest"] != pin:
                    raise ValueError("the Demo generation differs from its prospective declaration")
                base = load_selector_base(pin["frozen_ms"], base_id, frozen_candidate=plan["closure"]["base_candidate"])
        candidate = base["candidate"]
        if candidate["frozen_ms"] > pin["frozen_ms"]:
            raise ValueError("the Demo generation predates its base candidate")
        models = selector_models.load_generation_models(ROOT, MODEL_RULE, pin, run["baseline_models"],
                                                         load_challenger=load_challenger, score_model=model_says)
        predict = selector_models.generation_predictor(ROOT, pin, candidate["feature_names"])
        loss_model = selector_models.generation_loss_model(ROOT, pin)
        if selector_models.read_generation_pin(ROOT) != raw:
            return run
    except Exception as error:  # noqa: BLE001  a broken publication does not disrupt any paper account
        if L is not None and raw != run.get("rejected_pin"):
            L.log("RISK", "paper_selector_refresh_skipped", reason=str(error) if isinstance(error, ValueError)
                  else type(error).__name__)
        run["rejected_pin"] = raw
        return run

    bundle = {**base, "model": {**base["model"], "predict": partial(predict, num_threads=1)}}
    updated = {**run, "bundle": bundle, "base_bundle": base, "models": models, "pin": raw,
               "generation": pin["version"], "frozen_ms": pin["frozen_ms"], "allocation": pin.get("allocation"),
               "loss_model": loss_model, "blend_adjustment_bps": pin.get("blend_adjustment_bps", 0.0),
               "rejected_pin": None}
    selector_account_policies(lab, updated)
    if L is not None:
        L.log("RISK", "paper_selector_refreshed", selector_generation=pin["version"],
              selector_candidate=base_id, selector_frozen_ms=pin["frozen_ms"])
    return updated


def load_model_selectors(lab, now, L=None):
    """Start with the Part 1 models, then adopt the current Demo generation if it verifies."""
    bundle, why = None, None
    try:
        bundle = load_selector_base(now)
    except Exception as error:  # noqa: BLE001  a missing frozen bundle only pauses these accounts
        why = f"Frozen selector unavailable ({type(error).__name__})"
    models = selector_models.discover_selector_models(ROOT / "models", MODEL_RULE, load_challenger=load_challenger,
                                                       score_model=model_says, settle_champion=settled_pair)
    run = {"bundle": bundle, "base_bundle": bundle, "models": models, "baseline_models": models}
    selector_account_policies(lab, run, why)
    run["dependency_retry_ms"] = now + 300_000
    if L is not None:
        for name, model in models.items():
            if model.reason and "is not installed" in model.reason:
                L.log("RISK", "paper_model_admission_wait", model=name, reason=model.reason)
    return refresh_model_selectors(L, lab, now, run)


def selector_offers(L, market, c1, signals, cutoff, inputs, vol):
    """Every available directional strategy gets its own causal row, including coincident signals."""
    if inputs is None:
        return []
    inst = market["fut"]
    try:
        closed = experiments.completed(c1, cutoff, MINUTE_MS, TRAINING_WINDOW)
        extra, forecast = inputs.extra(inst, cutoff), live_forecast(inst, cutoff)
    except (OSError, ValueError, TypeError, KeyError) as error:
        L.log("RISK", "paper_selector_skipped", inst_id=inst, decision_ms=cutoff, reason=str(error))
        return []
    offers = []
    for strategy in sorted(EXPERIMENT_STRATEGIES):
        try:
            signal = experiment_signal(inst, c1, cutoff, inputs, strategy, vol)
        except (OSError, ValueError, TypeError, KeyError) as error:
            L.log("RISK", "paper_selector_skipped", inst_id=inst, decision_ms=cutoff, strategy=strategy, reason=str(error))
            continue
        if signal is not None:
            offers.append((market, signal, closed))
    cross = bt.ema_crosses(c1).get(len(c1) - 1)
    if cross:
        signals = {**signals, "ema": {"action": cross, "raw_score": bt.EMA_SCORE, "score": bt.EMA_SCORE}}
    for strategy, sig in signals.items():
        if strategy in EXPERIMENT_STRATEGIES or sig.get("action") not in (LONG, SHORT):
            continue
        raw = float(sig.get("raw_score", sig["score"]))
        vector = assist.one_model_vector(closed, sig["action"], raw, extra, forecast)
        if vector is None:
            continue
        row = {k: float(v) if math.isfinite(v) else None for k, v in zip(assist.ONE_MODEL_INPUTS, vector)}
        wild = extra.get("btc_wild")
        row["btc_wild"] = float(wild) if isinstance(wild, (int, float)) and math.isfinite(wild) else None
        signal = {"coin": market["coin"], "strategy": strategy, "inputs": row, "action": sig["action"],
                  "score": sig["score"], "ts_ms": cutoff, "inst_id": inst, "available_ms": closed[-1].get("available_ms")}
        if receipt := _forecast_observation(forecast, cutoff):
            signal["forecast_observation"] = receipt
        offers.append((market, signal, closed))
    return offers


def selector_live_cost(cal, coin, action):
    """Observed round-trip execution budget, using the coin's book and B137 median fallback levels."""
    try:
        spread = (cal.get("half_spread_bps") or {}).get(fs.base(coin))
        if spread is None:
            spread = fs.SIZE_STEPS[-1][1]   # no volume here: the dearest step
        side = "long" if action == LONG else "short"
        entry, _ = fs.real_bps(cal, "entry", coin, f"{side}|market")
        fee, _ = fs.real_bps(cal, "fee", coin, "all")
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in (spread, entry, fee)):
        return None
    return 2 * max(fee, FEE["fut"] * 10_000) + max(spread, entry) + spread


def selector_situation(signal):
    values = signal["inputs"]
    trend, side, wild = (values.get(n) for n in ("btc_30d_pct", "side", "btc_wild"))
    return adaptive_exit.situation(trend * side if trend is not None and side is not None else math.nan,
                                   wild if wild is not None else math.nan)


def scan_replacements(L, lab, offers, px, now, cache):
    cutoff = now // MINUTE_MS * MINUTE_MS
    opened = 0
    origins = {experiments.account_id(acct) for acct in lab["accounts"]}
    for acct in lab["accounts"]:
        policy = acct.get("replacement_policy")
        if (not policy or acct.get("replacement_disabled") or acct.get("replacement_waiting") or acct["strategy"] != "model_replacement"
                or acct.get("retiring") or acct.get("blown") or acct.get("replacement_origin") in origins
                or cutoff < max(acct["since_ms"], policy["frozen_ms"])):
            continue
        recipe = policy["signal_recipe"]
        if (recipe["window"] != TRAINING_WINDOW or recipe["cost_bps"] != OUTCOME_COST_BPS
                or not frozen_signals_hold({"definition": {"signal_recipe": recipe}})):
            continue
        choice = policy["selected"]
        if choice["strategy"] in switched_off(cache, acct):
            continue
        for market, signal, _bars in offers:
            if (signal["strategy"] != choice["strategy"] or signal["ts_ms"] != cutoff
                    or not eligible(acct, market, signal, px, now)):
                continue
            inactivity.note(acct, now, "sig")
            raw = signal["inputs"].get("raw_score")
            context = choice["selector_situation"]
            if (not isinstance(raw, (int, float)) or not math.isfinite(raw)
                    or raw < choice["score_cutoff"] + OUTCOME_COST_BPS / 100
                    or (context is not None and selector_situation(signal) != context)):
                inactivity.note(acct, now, "veto")
                continue
            row = {**signal, "source": "demo", "available_ms": max(now_ms(), signal.get("available_ms") or 0)}
            pos = execute_experiment(L, acct, market, choice["strategy"], {**signal, "row": row}, choice["exit_variant"],
                                     policy["exit_recipe"], cutoff, px, cache.setdefault("experiment_history", {}))
            if pos is not None:
                pos["signal_id"] = signal_id(signal)
                pos["replacement_origin"] = acct.get("replacement_origin")
                if "selector_refs" in cache:   # scan publishes it if the owner put it on Live, as an experiment's
                    cache["selector_refs"][acct["name"], pos["inst"]] = {
                        **replay_trade(pos, acct, cutoff, signal.get("score"), raw, exit_variant=choice["exit_variant"]), "position": pos}
                opened += 1
    return opened


def allocated_selector_choice(options, allocation, model, cutoff, inst, version):
    contexts = {action: selector_situation(choice[2]) for action, choice in options.items()}
    situations = set(contexts.values())
    if len(situations) == 1:
        situation = next(iter(situations))
    else:
        # Opposite-side signals can have different situations on the same coin. Give each action its own fit stats.
        eligible_stats = {}
        model_stats = allocation.get(model, {})
        for (strategy, exit_variant), context in contexts.items():
            stats = model_stats.get(context, {}).get(strategy, {}).get(exit_variant)
            if stats is not None:
                eligible_stats.setdefault(strategy, {})[exit_variant] = stats
        situation = None
        allocation = {model: {situation: eligible_stats}}
    priced = [(choice[0], strategy, exit_variant) for (strategy, exit_variant), choice in options.items()]
    seed = f"{model}|{cutoff}|{inst}|{version}"
    _edge, strategy, exit_variant = selector_allocation.rank(priced, allocation, model, situation, seed)[0]
    return options[strategy, exit_variant]


def scan_model_selectors(L, lab, offers, px, now, cache):
    """Rank strategy/exit pairs per model, with the frozen selector's no-trade margin and the B150 cap."""
    run = cache.get("model_selectors") or {}
    bundle = run.get("bundle")
    if bundle is None or not offers:
        return 0
    candidate, recipes = bundle["candidate"], bundle["recipes"]
    cutoff = now // MINUTE_MS * MINUTE_MS
    if cutoff < run.get("frozen_ms", candidate["frozen_ms"]) or not frozen_signals_hold(candidate):
        return 0
    runtime = experiments.runtime()
    edges = []
    cal = real_cal()
    for market, signal, c1 in offers:
        strategy = signal["strategy"]
        if strategy not in candidate["strategies"] or signal["ts_ms"] != cutoff:
            continue
        try:
            signal = {**signal, "available_ms": max(now_ms(), signal.get("available_ms") or 0)}
            if c1:
                signal["reference_close"] = c1[-1].get("c")
            # Use the frozen strategy codes with intact artifacts. The original breakout-only catalog scope is
            # still enforced for its own experimental account; this is a distinct, paper-only policy.
            scores = runtime._scores(bundle["model"], signal)
            reference = next(score for score, vid in scores if vid == MODEL_RULE)
            priced = [(s, v) for s, v in scores if v in recipes and math.isfinite(s)]
            best, vid = max(priced, key=lambda t: t[0])
            cost = selector_live_cost(cal, market["coin"], signal["action"])
        except Exception as error:  # noqa: BLE001  an inference error must never interrupt the ordinary lab
            L.log("RISK", "paper_selector_skipped", inst_id=signal["inst_id"], decision_ms=cutoff, reason=type(error).__name__)
            continue
        vector = [signal["inputs"].get(k) for k in assist.ONE_MODEL_INPUTS]
        frozen = {**signal, "selector_vector": [math.nan if v is None else v for v in vector]}
        edges.append((market, signal, c1, frozen, (best, vid), priced, reference, cost))
    opened = 0
    model_scores, cause_scores = {}, {}
    for acct in lab["accounts"]:
        model_id, policy = acct.get("selector_model"), acct.get("selector_policy")
        if not model_id or not policy or acct.get("blown") or acct.get("retiring"):
            continue
        model, mode = run["models"][model_id], acct["selector_mode"]
        generation = {"selector_generation": policy["generation"]} if policy.get("generation") else {}
        allocation = run.get("allocation") if mode == "learn" else None
        loss_model = run.get("loss_model") if mode == "learn" else None
        options = {}
        choices = {}
        offered, blocked, off = {}, set(), switched_off(cache, acct)
        for market, signal, c1, frozen, best, priced, reference, cost in edges:
            strategy, inst = signal["strategy"], signal["inst_id"]
            if strategy in off or strategy not in model.strategies or not eligible(acct, market, signal, px, now):
                continue
            reasons = offered.setdefault(inst, set())
            if not math.isfinite(reference):
                blocked.add(inst)
                reasons.add("The selector reference score was unavailable")
                continue
            if mode == "strict" and best[0] <= policy["margin_bps"]:
                reasons.add(f"The selector score did not exceed the frozen {policy['margin_bps']:.2f} bps margin")
                continue
            if mode == "learn" and cost is None:
                blocked.add(inst)
                reasons.add("The coin's execution cost calibration was unavailable")
                continue
            key = model_id, inst, strategy
            if key not in model_scores:
                model_scores[key] = model.score(strategy, inst, frozen, c1, cache.get("inputs"))[0]
            bps = model_scores[key]
            if bps is None:
                blocked.add(inst)
                reasons.add("The model abstained")
                continue
            if model_id == "blend" and mode == "learn":
                bps += run.get("blend_adjustment_bps", 0.0)
            # The original models learn auto_bodem. New paper fits learn the return of the executed policy.
            anchor = best[0] if getattr(model, "label_target", None) == "demo_policy_return" else reference
            for exit_score, vid in priced if allocation is not None else (best,):
                edge = bps + exit_score - anchor
                if mode == "learn":
                    # Replace the named models' fixed label cost with the observed round-trip cost.
                    edge += OUTCOME_COST_BPS - cost
                    if loss_model is not None:
                        action_key = inst, strategy, vid
                        if action_key not in cause_scores:
                            cause_scores[action_key] = selector_allocation.cause_expectation(
                                loss_model, signal["inputs"], strategy, vid)
                        if (cause_net := cause_scores[action_key]) is not None:
                            edge = (edge + cause_net) / 2
                if not math.isfinite(edge) or edge <= 0:
                    reasons.add("The model and selector found no positive edge after costs")
                    continue
                choice = edge, market, signal, vid, cost
                if allocation is None:
                    if inst not in choices or edge > choices[inst][0]:
                        choices[inst] = choice
                    continue
                actions = options.setdefault(inst, {})
                action = strategy, vid
                if action not in actions or edge > actions[action][0]:
                    actions[action] = choice
        for inst, available in options.items():
            choices[inst] = allocated_selector_choice(available, allocation, model_id, cutoff, inst, policy["generation"])
        skipped = offered.keys() - choices.keys()
        inactivity.note(acct, now, "sig", len(offered))
        inactivity.note(acct, now, "veto", len(skipped - blocked))
        inactivity.note(acct, now, "fault", len(skipped & blocked))
        acct["left"] = acct.get("left", 0) + len(skipped)
        for inst in sorted(skipped):
            L.log("RISK", "paper_selector_decision", account=acct["name"], inst_id=inst, decision_ms=cutoff,
                  policy_hash=policy["version"], action="no trade", reason="; ".join(sorted(offered[inst])), **generation)
        for edge, market, signal, vid, cost in sorted(choices.values(), key=lambda pick: (-pick[0], pick[1]["coin"])):
            inst = signal["inst_id"]
            situation = selector_situation(signal)
            row = {**signal, "source": "demo"}
            position = execute_experiment(L, acct, market, signal["strategy"], {**signal, "row": row}, vid,
                                          recipes[vid], cutoff, px, cache.setdefault("experiment_history", {}))
            L.log("RISK", "paper_selector_decision", account=acct["name"], inst_id=inst, decision_ms=cutoff,
                  policy_hash=policy["version"], action="trade" if position else "no trade", strategy=signal["strategy"],
                  exit_variant=vid, expected_bps=edge, situation=situation, **generation,
                  **({} if position else {"reason": "The choice did not pass the paper fill or exposure check"}))
            if position is None:
                continue
            position.update(selector_model=model_id, selector_mode=mode, selector_model_version=policy["model_version"],
                            selector_candidate=candidate["id"], selector_frozen_ms=policy["frozen_ms"],
                            selector_situation=situation, selector_live_cost_bps=cost,
                            selector_cost_calibration=cal.get("made"), selector_expected_bps=edge, signal_id=signal_id(signal),
                            **generation)
            selector_observations.record_mix(acct, position)
            selector_observations.register(lab, position, signal.get("reference_close"))
            if position.get("base_risk") and position.get("base_atr"):   # Live runs this same frozen exit
                exit_at = frozen_exit(position, acct, cutoff)
                cache.setdefault("selector_refs", {})[acct["name"], inst] = {
                    "inputs": {"side": position["side"], "strategy": signal["strategy"], "exit_variant": vid,
                               "expected_bps": float(edge), "cost_bps": cost, "cost_calibration": cal.get("made"),
                               "policy": policy["version"], "plan": exit_at},
                    "candidate": {"inst_id": inst, "side": position["side"], "action": "trade", "score": signal["score"],
                                  "raw_score": signal["inputs"].get("raw_score"), "strategy": signal["strategy"],
                                  "decision_ms": cutoff, "exit_at": exit_at, "rank": float(edge)},
                    "position": position}   # named for Live once published (replay_episode)
            acct["taken"] = acct.get("taken", 0) + 1
            opened += 1
    return opened


def experiment_decisions(bundle, signals):
    """The same decoded actions and missing-input abstentions as the frozen Training runtime."""
    return experiments.runtime().entry(bundle["model"], signals)


def breakout_signals(L, market_bars, cutoff, inputs, strategy="breakout", vols=None):
    """The breakout signals offered to every version without its own entry recipe at this cutoff, by coin. B217: the
    lab's accounts and Live's shadow log (tools/live_shadow.py) both call this, so they read the same signal.
    strategy="accel" gives the accel ones (vols: Binance's minute volume by instrument)."""
    signals = {}
    for market, c1 in market_bars:
        inst = market["fut"]
        try:
            signal = (experiment_signal(inst, c1, cutoff, inputs) if strategy == "breakout"
                      else experiment_signal(inst, c1, cutoff, inputs, strategy, (vols or {}).get(inst)))
        except (OSError, ValueError, TypeError, KeyError) as error:
            L.log("RISK", "paper_experiment_skipped", inst_id=inst, decision_ms=cutoff, reason=str(error))
            continue
        if signal is not None:
            signals[signal["coin"]] = market, signal
    return signals


STALE_MS = MINUTE_MS   # one candle; every signal offered to a version is decided on a 1m close (completed, history)


def stale(signal, decided_ms):
    """Older than one candle of its timeframe when decided (its close, ts_ms, lies more than one candle back)."""
    return decided_ms - signal["ts_ms"] > STALE_MS


def version_decisions(bundle, offered, decided_ms=None):
    """One frozen version's decisions on the signals offered to it (coin -> (market, signal)). Raises ValueError when
    a chosen exit is not executable in the lab. B217: the lab's accounts and Live's shadow log both call this.
    given decided_ms (the clock when deciding), a stale signal is never shown to the policy: it comes back as a
    "no trade" with why "stale"."""
    fresh = offered if decided_ms is None else {c: v for c, v in offered.items() if not stale(v[1], decided_ms)}
    decisions = experiment_decisions(bundle, [s for _, s in fresh.values()]) if fresh else []
    for d in decisions:
        signal = offered[d["coin"]][1]
        if d["action"] == "trade" and (d["strategy"] != signal["strategy"] or d.get("exit") not in bundle["recipes"]):
            raise ValueError("exit not executable in the lab")
    for coin in sorted(offered.keys() - fresh.keys()):
        decisions.append({"coin": coin, "strategy": offered[coin][1]["strategy"], "action": "no trade", "exit": None,
                          "score_bps": None, "margin_bps": None,
                          "why": f"stale: older than one candle ({STALE_MS // 1000} s) at decision"})
    return decisions


class Opportunities:
    """Exactly one ENTER (strategy, exit) or SKIP (reason) line per version and opportunity (its signal_id), at
    the first time it is decided; a later look at the same opportunity writes nothing. Latencies are kept apart:
    signal_to_decision_ms = decision clock - the signal's close; order_to_fill_ms = fill - order, on a filled ENTER."""

    def __init__(self, path, keep=50_000):
        self.path, self.keep, self.seen = Path(path), keep, {}

    def record(self, version_id, signal, entered, reason=None, *, decided_ms, exit=None, order_ms=None, fill_ms=None):
        key = (version_id, signal_id(signal))
        if key in self.seen:
            return None
        self.seen[key] = None
        if len(self.seen) > self.keep:   # shortcut: memory only, a restart may repeat its last minute; a file index if that matters
            self.seen.pop(next(iter(self.seen)))
        side = signal.get("action")
        row = {"event": "decision", "version_id": version_id, "signal_id": key[1], "inst_id": signal["inst_id"],
               "coin": signal.get("coin"), "strategy": signal["strategy"], "side": str(side).lower() if side is not None else None,
               "decision": "ENTER" if entered else "SKIP", "exit": exit if entered else None,
               "reason": None if entered else (reason or "no reason given"), "signal_ms": signal["ts_ms"],
               "decided_ms": decided_ms, "signal_to_decision_ms": decided_ms - signal["ts_ms"],
               "order_ms": order_ms, "fill_ms": fill_ms,
               "order_to_fill_ms": fill_ms - order_ms if entered and order_ms is not None and fill_ms is not None else None}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with append_jsonl(self.path) as fh:
                fh.write(json.dumps(row, allow_nan=False, default=str) + "\n")
        except (OSError, ValueError):
            row["written"] = False   # a record never stops a decision; the caller's own log still has it
        return row


def recipe_signals(L, candidate, market_bars, cutoff, evaluated=None):
    from tools import paper_recipes

    definition = candidate["definition"]
    recipe = definition["entry_recipe"]
    found = {}
    for market, c1 in market_bars:
        inst = market["fut"]
        coin = inst.split("-")[0] + "USDT"
        if coin not in definition["markets"]:
            continue
        try:
            signal = paper_recipes.decide(recipe, inst, c1, cutoff)
        except ValueError as error:
            L.log("RISK", "paper_experiment_skipped", inst_id=inst, decision_ms=cutoff,
                  experiment_id=candidate["id"], reason=str(error))
            continue
        if evaluated is not None:   # this coin's frozen recipe was evaluated: a signal or a valid no-signal
            evaluated.add(coin)
        if signal is not None:
            found[coin] = (market, {**signal, "coin": coin, "inputs": {}, "recipe_candidate": candidate["id"]})
    return found


def pair_opportunity(L, lab, trials, by_recipe, evaluated, cutoff):
    """One audit line for each pair's first shared decision minute: the coins both arms' frozen recipes were
    evaluated on without error at the same cutoff, and which of them each arm signalled (an empty list is a valid
    no-signal). Without a shared evaluated coin it waits for a later minute. It changes no decision."""
    due = {}
    for acct in lab["accounts"]:
        bundle = trials.get(acct.get("experiment_id"))
        link = experiments.pair_link({"definition": bundle["candidate"].get("definition")}) if bundle else None
        if link and cutoff >= acct.get("pair_start_ms", cutoff + 1) and "pair_opportunity_ms" not in acct:
            due.setdefault(link["pair_id"], {})[link["arm"]] = acct
    for pid, arms in due.items():
        shared = (set.intersection(*(evaluated.get(a["experiment_id"], set()) for a in arms.values()))
                  if len(arms) == 2 else set())
        if not shared:
            continue
        L.log("RISK", "paper_pair_first_opportunity", pair_id=pid, decision_ms=cutoff, markets=sorted(shared),
              arms={arm: {"experiment_id": a["experiment_id"],
                          "signals": sorted(shared & set(by_recipe.get(a["experiment_id"], {})))}
                    for arm, a in arms.items()})
        for acct in arms.values():
            acct["pair_opportunity_ms"] = cutoff


def scan_experiments(L, lab, market_bars, px, now, cache):
    trials = cache.get("experiment_bundles", {})
    if not trials and not cache.get("collect_experiment_signals"):
        return 0
    cutoff = now // MINUTE_MS * MINUTE_MS
    by_strategy = {s: breakout_signals(L, market_bars, cutoff, cache["inputs"], s, cache.get("accel_vols"))
                   for s in sorted(EXPERIMENT_STRATEGIES)}
    signals = {f"{s}:{coin}": got for s, rows in by_strategy.items() for coin, got in rows.items()}   # for the log
    candidates = {**cache.get("queued_recipes", {}), **{cid: b["candidate"] for cid, b in trials.items()}}
    evaluated = {cid: set() for cid in candidates}
    by_recipe = {cid: recipe_signals(L, candidate, market_bars, cutoff, evaluated[cid]) for cid, candidate in candidates.items()
                 if candidate.get("definition", {}).get("entry_recipe") and cutoff >= candidate["frozen_ms"]}
    def research_records():
        pair_opportunity(L, lab, trials, by_recipe, evaluated, cutoff)
        if signals or any(by_recipe.values()):
            with append_jsonl(OUT / "experiment_signals.jsonl") as file:
                for batch in (signals, *by_recipe.values()):
                    for _, signal in batch.values():
                        file.write(json.dumps(signal, allow_nan=False) + "\n")

    if "after_quote_entries" in cache:
        cache["after_quote_entries"].append(research_records)
    else:
        research_records()
    if not signals and not any(by_recipe.values()):
        return 0
    opened = 0
    for acct in lab["accounts"]:
        bundle = trials.get(acct.get("experiment_id"))
        if (bundle is None or cutoff < max(bundle["candidate"]["frozen_ms"], acct.get("pair_start_ms", 0))
                or not frozen_signals_hold(bundle["candidate"]) or acct.get("three_level_old")):   # an older pair only exits
            continue
        cid, policy_hash = acct["experiment_id"], acct["experiment_hash"]
        offered = (by_recipe.get(cid, {}) if bundle["candidate"].get("definition", {}).get("entry_recipe")
                   else version_signals(bundle["candidate"], by_strategy))
        if off := switched_off(cache, acct):
            kept = {coin: row for coin, row in offered.items() if row[1]["strategy"] not in off}
            inactivity.note(acct, now, "cap", len(offered) - len(kept))
            offered = kept
        eligible_rows = {coin: (m, s) for coin, (m, s) in offered.items() if eligible(acct, m, s, px, now)}
        inactivity.note(acct, now, "cap", len(offered) - len(eligible_rows))   # signals its caps kept out
        inactivity.note(acct, now, "sig", len(eligible_rows))
        log = cache.setdefault("opportunities", Opportunities(OUT / "opportunities.jsonl"))
        decided = now   # the lab's own clock for this minute, as eligible() and the caps use it

        def note(signal, entered, reason=None, **kw):   # one line per opportunity; the version's first goes to B233's trace
            row = log.record(cid, signal, entered, reason, decided_ms=decided, **kw)
            if row is not None and "first_decision" not in acct:
                acct["first_decision"] = {k: row[k] for k in ("signal_id", "decision", "exit", "reason", "decided_ms")}

        for coin in offered.keys() - eligible_rows.keys():
            note(offered[coin][1], False, "account limit: positions, cooldown or a held market")
        if not eligible_rows:
            continue
        try:
            decisions = version_decisions(bundle, eligible_rows, decided)
            if acct.get("three_level"):   # its own learned margin and exit; the control takes the model's entries
                decisions = three_level_decisions(acct, bundle, eligible_rows, decisions, cache, cutoff, decided)
            for coin in eligible_rows.keys() - {d["coin"] for d in decisions}:
                L.log("RISK", "paper_experiment_skipped", inst_id=eligible_rows[coin][1]["inst_id"], decision_ms=cutoff,
                      reason="required decision-time inputs unavailable", experiment_id=cid)
                inactivity.note(acct, now, "fault")
                note(eligible_rows[coin][1], False, "required decision-time inputs unavailable")
            choices = []
            for decision in decisions:
                m, signal = eligible_rows[decision["coin"]]
                inst = signal["inst_id"]
                action, vid = decision["action"], decision.get("exit")
                L.log("RISK", "paper_experiment_decision", inst_id=inst, decision_ms=cutoff, **decision,
                      experiment_id=cid, policy_hash=policy_hash)
                if action == "trade":
                    score = decision["score_bps"]
                    choices.append((signal["score"] if score is None else score, decision["coin"], vid, m, signal))
                else:
                    inactivity.note(acct, now, "veto")   # the frozen policy itself left this signal
                    note(signal, False, f"policy: {decision.get('why') or 'no trade'}")
            done = {}
            for _score, _coin, vid, m, signal in sorted(choices, key=lambda x: (-x[0], x[1])):
                order = now_ms()
                p = execute_experiment(L, acct, m, signal["strategy"], {**signal, "row": signal},
                                       vid, bundle["recipes"][vid], cutoff, px, cache["experiment_history"])
                if p is not None and "selector_refs" in cache:   # scan publishes it if the owner put it on Live
                    cache["selector_refs"][acct["name"], p["inst"]] = {**replay_trade(   # score: the signal's own
                        p, acct, cutoff, signal.get("score"), signal.get("raw_score"), _score, exit_variant=vid),
                        "position": p}   # (Live's 0-1 cut); its edge in bps orders the entries, as B409
                if p is not None:
                    opened += 1
                    done[signal["coin"]] = (vid, p)
                    note(signal, True, exit=vid, order_ms=order, fill_ms=now_ms())   # paper: filled at the quote on the spot
                else:
                    note(signal, False, "not executable now: no quote or exit plan")
            if acct.get("three_level"):   # no B179 registry version; the close carries the signal to its pair
                for coin, (_vid, p) in done.items():
                    p["signal_id"] = signal_id(eligible_rows[coin][1])
            else:
                evidence = partial(record_decisions, L, acct, bundle, eligible_rows, decisions, done)
                if "after_quote_entries" in cache:
                    cache["after_quote_entries"].append(evidence)
                else:
                    evidence()
        except (OSError, ValueError, TypeError, KeyError) as error:
            L.log("RISK", "paper_experiment_skipped", decision_ms=cutoff, reason=str(error), experiment_id=cid)
            inactivity.note(acct, now, "fault")
            for _m, signal in eligible_rows.values():
                note(signal, False, f"version fault: {error}"[:200])
    return opened


def three_level_decisions(acct, bundle, offered, decisions, cache, cutoff, now):
    """The model's decisions with its learned margin and exit (tools/three_level.py); its control gets the model's
    very entries of this minute with the fixed exit. A control whose model did not decide this minute takes nothing."""
    seen = cache.setdefault("three_level_minute", {})
    if acct["three_level"] == "control":
        mine = seen.get(acct.get("pair_of"))
        if not mine or mine[0] != cutoff:
            return [{**d, "action": "no trade", "exit": None, "why": "its model did not decide this minute"} for d in decisions]
        return [d for d in three_level.control(mine[1]) if d["coin"] in offered]
    model = bundle["model"]

    def b128_exit(strategy, coin):
        signal = offered[coin][1]
        return experiments.runtime().b128_exit(model["b128"], strategy, coin, signal["inputs"]) if model.get("b128") else None

    got = three_level.decide(acct, decisions, b128_exit)
    got = [d for d in got if d["action"] != "trade" or d["exit"] in bundle["recipes"]]
    three_level.idle(acct, got, now)
    seen[acct["name"]] = (cutoff, got)
    return got


def ensure_three_level(L, lab, now, candidates, signals, queued_recipes):
    """Run a separate Demo account for the newest three-level model and its static control.
    The pair does not count toward the experiment caps.
    An older pair takes no new entry and goes once it is flat. A version the lab cannot run is said once, never forced."""
    newest = three_level.newest(candidates)
    if newest is None:
        return None
    cid = newest["id"]
    pair = [a for a in lab["accounts"] if a.get("three_level") and a.get("three_level_id") == cid]
    for a in lab["accounts"]:
        if a.get("three_level") and a.get("three_level_id") != cid:
            a["three_level_old"] = True
    lab["accounts"] = [a for a in lab["accounts"] if not (a.get("three_level_old") and not a["positions"]
                                                          and not a.get("orders"))]
    if pair:
        return cid
    try:
        record = experiments.candidate_record(newest)
    except (KeyError, TypeError, ValueError) as error:
        L.log("RISK", "three_level_skipped", experiment_id=cid, reason=f"not a valid version: {error}")
        return None
    got = smoke(record, newest, signals, queued_recipes)
    if got[0] != "ok":
        if lab.get("three_level_wait") != [cid, got[1]]:
            lab["three_level_wait"] = [cid, got[1]]
            L.log("RISK", "three_level_skipped", experiment_id=cid, reason=got[1])
        return None
    names = three_level.names(cid)
    for role in ("model", "control"):
        lab["accounts"].append({**empty_account(), "name": names[role], "strategy": "selector", "market": "fut", "lev": 10,
                                "bar": None, "since_ms": now, "experiment": got[1], "experiment_id": f"3L:{cid}:{role}",
                                "experiment_hash": record["policy_hash"], "three_level": role, "three_level_id": cid,
                                "unproven": True, "model": role == "model",
                                **({"adapt": three_level.fresh_state()} if role == "model" else {"pair_of": names["model"]})})
    paper_book.save(OUT / "lab.json", lab)
    L.log("RISK", "three_level_started", experiment_id=cid, accounts=list(names.values()))
    return cid


def version_signals(candidate, by_strategy):
    """The signals of the version's own strategies, by coin; when two strategies fire on one coin, the higher
    score after costs, as the replay's signals() keeps the best signal per bar."""
    out = {}
    for s in candidate.get("universe") or [candidate.get("strategy") or "breakout"]:
        for coin, (m, signal) in by_strategy.get(s, {}).items():
            if coin not in out or signal["score"] > out[coin][1]["score"]:
                out[coin] = m, signal
    return out


def signal_id(signal):
    """The source identity of one B179 opportunity: OKX's closed 1m candles of this market before this cutoff."""
    return f"okx:{signal['inst_id']}:{signal['ts_ms']}:{signal['strategy']}"


def record_decisions(L, acct, bundle, offered, decisions, done):
    """One row per eligible opportunity of a B179 version, trade or skip, through tools/demo_live_evidence. What it
    cannot certify (availability, inference, inputs) is kept as an explicit WAIT row; nothing is inferred later."""
    from tools import demo_live_evidence

    binding = {"id": acct["experiment_id"], "policy_hash": acct["experiment_hash"],
               "frozen_ms": bundle["candidate"]["frozen_ms"], "started_ms": acct.get("since_ms")}
    by_coin = {d["coin"]: d for d in decisions}
    rows = []
    for coin, (_m, signal) in offered.items():
        sid = signal_id(signal)
        vid, p = done.get(coin, (None, None))
        if p is not None:
            p["signal_id"] = sid   # the close carries it to experiment_trades.jsonl
        try:
            if coin not in by_coin:
                raise ValueError("required decision-time inputs unavailable")
            row = demo_live_evidence.decision_record(
                bundle=bundle["model"], binding=binding, signal_id=sid, signal=signal, decision=by_coin[coin],
                availability_ms=signal.get("available_ms"), observed_ms=now_ms(),
                regime=demo_live_evidence.decision_regime(signal["inputs"]),
                action="trade" if p is not None else "skip", exit_id=vid if p is not None else None)
            row["status"] = "RECORDED"
            if receipt := signal.get("forecast_observation"):
                row["forecast_observation"] = receipt
        except (ValueError, KeyError, TypeError) as error:
            row = {"status": "WAIT", "binding": binding, "signal_id": sid, "decision_ms": signal.get("ts_ms"),
                   "action": "trade" if p is not None else "skip", "reason": str(error)}
        rows.append(row)
    try:
        path = OUT / "decisions" / f"{acct['experiment_id']}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with append_jsonl(path) as fh:
            fh.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    except (OSError, ValueError) as error:
        L.error("RISK", f"decision evidence of {acct['name']} not written ({type(error).__name__})")


def b166_decision(bundle, p, bars, minutes):
    opens, highs, lows, closes = ([b[k] for b in bars] for k in ("o", "h", "l", "c"))
    result = experiments.runtime().b166_check(bundle["model"], opens, highs, lows, closes, _sign(p), p["strategy"],
                                               entry_px=p["entry"])
    if result["action"] not in ("hold", "leave"):
        raise ValueError("unknown adaptive exit action")
    return result["action"] == "leave"


def stamp_adaptive(p, inst, cutoff, extra, policy, cache):
    """Freeze the policy's exit on this fill. The pick is adaptive_exit.pick. The bars are exit_history, the same
    closed bars the replay uses, not the scan's own candle dict."""
    sign = 1 if p["side"] == "long" else -1
    vid = adaptive_exit.pick(policy, p["strategy"], p["coin"], sign, (extra or {}).get("btc_30d_pct"),
                             (extra or {}).get("btc_wild"))
    return stamp_variant(p, inst, cutoff, vid, cache)


def stamp_variant(p, inst, cutoff, vid, cache):
    """Freeze one outcome-table exit variant on this fill (B283's adaptive pick, or B289's fixed auto_bodem twins):
    outcome_table.rules()[vid] planned by experiments.exit_plan on exit_history's closed bars, as the replay."""
    recipe = outcome_table.rules()[vid]
    history = exit_history(inst, cutoff, recipe, cache)
    entry, sign = p["entry"], _sign(p)
    cfg, frozen_atr, init, tp, be = experiments.exit_plan(p["side"], entry, cutoff, recipe, history, atr)
    # exit_plan returns distances; management reads the position's levels as prices.
    p.update(stop=entry - sign * init, tp=entry + sign * tp if tp else None, be=entry + sign * be,
             base_risk=cfg, base_atr=frozen_atr, exit_variant=vid, milk=None)
    hold = cfg.get("max_hold_minutes")
    p["deadline"] = p["opened_ms"] + int(hold) * 60_000 if hold else None
    return vid


def frozen_exit(p, a, cutoff):
    """The exit Demo froze on this paper trade, as Live's VersionRisk runs it from its own fill
    (tools/live_copy.plan): a frozen rule with its ATR and the target Demo froze (its bodem level included) as ATRs, so
    Live reads no level; the B277 hour's own stop, target and deadline; else stop, target and stop-to-entry as fractions
    of the fill, the time limit and the trade's own Cow lock."""
    entry = p["entry"]
    if p.get("base_risk") and p.get("base_atr"):
        target = abs(p["tp"] - entry) if p.get("tp") is not None else 0.0
        return {**p["base_risk"], "frozen_atr": p["base_atr"], "sr_lookback": 0,
                "atr_take_profit_mult": target / p["base_atr"]}
    if p.get("b277"):
        return {"exact_b277": {"strategy": p["strategy"], "side": p["side"], "cutoff_ms": cutoff, "stop": p["stop"],
                               "target": p["tp"], "opposite": bool(a.get("opposite")), "deadline_ms": p["deadline"]}}
    return {"stop": abs(entry - p["stop"]) / entry, "tp": abs(p["tp"] - entry) / entry if p.get("tp") is not None else 0.0,
            "be": abs(p["be"] - entry) / entry, "milk": p.get("milk"),
            "hold_min": (p["deadline"] - p["opened_ms"]) / MINUTE_MS if p.get("deadline") else 0}


PRICE_EXITS = ("stop", "stop at entry", "milk stop", "take profit", "time limit")   # Live's own monitor runs these


def live_closes(trades):
    """What Live must hear of these closed trades: the replayed ones Demo closed for a non-price reason. Demo's books
    keep them (lab["live_closes"]) until they are published, so a stop in between loses none."""
    return [{"replay_episode": t["replay_episode"], "why": t["why"], "closed_ms": int(t["closed_ms"])} for t in trades
            if isinstance(t.get("replay_episode"), dict) and t.get("why") not in PRICE_EXITS]


def publish_closes(trades, now):
    """A replayed trade Demo closed for any other reason (its 10% loss limit, an opposite signal; B417: a B277
    hour exit) is published, so Live closes the very same position early (bot._replay_closes; Part C: close only, its
    exchange stop stays until the close fills). Kept two days, the newest 500. The same close again is not a new one."""
    from engine.learning import learned_loop
    from tools import live_copy

    new = [{"episode": t["replay_episode"], "why": t["why"], "closed_ms": t["closed_ms"]} for t in live_closes(trades)]
    if not new:
        return
    path = OUT / live_copy.CLOSES_FILE
    old = [c for c in learned_loop.read(path).get("closes") or ()
           if isinstance(c, dict) and type(c.get("closed_ms")) is int and now - c["closed_ms"] < 2 * DAY_MS]
    by_id = {c.get("id"): c for c in old + [{**c, "id": live_copy._digest(c)} for c in new]}
    learned_loop.write(path, {"closes": sorted(by_id.values(), key=lambda c: c["closed_ms"])[-500:]})


def publish_for_live(L, frames, closes, now):
    """After Demo's durable save: its non-price closes of replayed trades (publish_closes), then this minute's
    reference. B417: in this order, so Live, which reads the closes once this minute's reference is there
    (bot.cycle), closes in the same minute as Demo. Returns the closes that are still to be published."""
    if closes:
        try:
            publish_closes(closes, now)
            closes = []
        except (OSError, ValueError, TypeError) as error:
            L.log("RISK", "b413_close_wait", reason=type(error).__name__)
    if frames:
        try:
            b406_publish_reference(L, frames, now_ms())
        except (OSError, ValueError, TypeError) as error:
            L.log("RISK", "b406_reference_wait", reason=type(error).__name__)
    return closes


def replay_trade(p, a, cutoff, score, raw_score, rank=None, **inputs):
    """One Demo trade of an account the owner put on Live, in the B409 reference shape scan publishes per market."""
    plan = frozen_exit(p, a, cutoff)
    return {"inputs": {"side": p["side"], "strategy": p["strategy"], "plan": plan, **inputs},
            "candidate": {"inst_id": p["inst"], "side": p["side"], "action": "trade", "score": score,
                          "raw_score": raw_score, "strategy": p["strategy"], "decision_ms": cutoff, "exit_at": plan,
                          **({} if rank is None else {"rank": rank})}}


def account_decision(L, a, strategy, sig, m, c1, lab, px, now, cache, judged, key):
    """A normal account's own decision on a signal it may take (its caps already passed): its filters in their
    order (model, smart, brake, switch, evo, trend, crowd). Returns (why it leaves it, the veto line, None) or
    (None, None, the switch cell's Cow exit or None) when it takes it. Demo's scan calls it, and phase 2 lets Live call
    this one function for the account it follows, so both decide alike. judged: [this signal's one-model answer],
    shared by the model accounts; key: the smart account's situation words."""
    sid, side = str(now), "long" if sig["action"] == LONG else "short"
    if a.get("policy") and not cache.get("adaptive_policy"):
        return "no frozen adaptive exit policy", f"{a['name']} leaves this {side}: no frozen adaptive exit policy", None
    if a.get("model"):   # only when the one model expects a profit after costs
        if a.get("challenger"):   # its own file, never the champion's shared answer
            if cache.get("account_models_ms") != now:
                cache["model_pin_checks"] = {}
            loaded = model_account_load(a, now, cache)
            try:
                bps, why = model_says(loaded, strategy, m["fut"], sig, c1, cache.get("inputs"))
            except Exception as error:  # noqa: BLE001
                bps, why = None, f"the model failed: {type(error).__name__}"
        elif judged[0] is None:   # once per signal; its expectation is written for the drift watch
            try:   # a model that fails costs only the model accounts this signal; the others go on
                judged[0] = model_says(cache.get("model") or (None, "no model loaded"), strategy, m["fut"], sig,
                                       c1, cache.get("inputs"))
            except Exception as e:  # noqa: BLE001
                judged[0] = (None, f"the model failed: {type(e).__name__}")
            L.log("ANALYST", "model_decision", ref=sid, inst_id=m["fut"], action=sig["action"],
                  one_model={"mode": "paper", "strategy": strategy, "problem": judged[0][1],
                             "expected_bps": None if judged[0][0] is None else round(judged[0][0], 2)})
            bps, why = judged[0]
        else:
            bps, why = judged[0]
        why = why or (None if bps > 0 else f"the model expects {bps:+.1f} bps after costs")
        a["left" if why else "taken"] = a.get("left" if why else "taken", 0) + 1
        if why:
            return why, f"{a['name']} leaves this {side}: {why}", None
    if a["strategy"] == "smart":   # the shared store first, Live's and paper trades; else its own words
        inputs = cache.get("inputs")
        extra = inputs.extra(m["fut"], c1[-1]["ts"] + 60_000) if inputs is not None and c1 else {}
        shared = shared_takes(shared_table(cache), experience.situation_key(
            strategy, side, extra.get("long_short"), extra.get("book_imb_02")))
        yes, why = shared or smart_takes(lab["learn"], key)
        if not yes:
            return why, f"smart leaves this {strategy} signal: {why}", None
    why = brake_says(lab, cache["hours"], px, now) if a.get("brake") and sig["action"] == LONG else None
    milk = None
    if not why and a["strategy"] == "switch":
        inputs = cache.get("inputs")
        why, cell_exit = switch_says(cache.setdefault("switch", switch_table()), strategy, m["coin"], sig, c1,
                                     inputs.extra(m["fut"], c1[-1]["ts"] + 60_000) if inputs is not None and c1 else {},
                                     m["fut"])
        milk = {k: EXIT_RULES["cow_milker"][k] for k in ("milk_cost_bps", "milk_trigger_bps", "milk_lock_bps",
                                                          "milk_giveback")} if cell_exit == "cow" else None
    if not why and a.get("evo"):
        inputs = cache.get("inputs")
        why = evo_says(a["evo"], m["coin"], sig, c1,
                       inputs.extra(m["fut"], c1[-1]["ts"] + 60_000) if inputs is not None and c1 else {}, m["fut"])
    if not why and a.get("trend"):   # before the crowd, which asks Binance
        why = trend_says(sig["action"], cache, now)
    if not why and a.get("against"):
        why = crowd_says(a["against"], sig["action"], m, cache.setdefault("binance", {}), now)
    if why:
        return why, f"{a['name']} leaves this {side}: {why}", None
    if a.get("model") and not a.get("challenger") and not a.get("b406_bundle"):
        incumbent = (cache.get("model") or (None,))[0]
        if incumbent and len(incumbent) >= 5 and c1:
            from engine.learning.train_all_strategies import strategy_names
            from engine.market.input_registry import position_snapshot

            cutoff = c1[-1]["ts"] + MINUTE_MS
            inputs = cache.get("inputs")
            extra = inputs.extra(m["fut"], cutoff) if inputs is not None else {}
            raw_score = float(sig.get("raw_score") or sig.get("score") or 0)
            forecast = live_forecast(m["fut"], cutoff)
            vector = assist.one_model_vector(c1, sig["action"], raw_score, extra, forecast)
            if vector is not None:
                code = strategy_names().index(strategy)
                vector[assist.ONE_MODEL_INPUTS.index("strategy")] = code
                plan = exit_for(a, sig)
                if plan is not None:
                    return None, None, {**plan, "schema": "b406-observe", "b406_trade": {
                        "legacy": True, "bundle": incumbent[4], "account": a["name"], "decision_ms": cutoff,
                        "strategy_code": code, "exit_id": "auto_bodem", "exit_code": 0, "base_plan": plan,
                        "entry_inputs": position_snapshot(extra, forecast, cutoff, c1[-1]["c"]),
                        "features": {k: v for k, v in zip(assist.ONE_MODEL_INPUTS, vector) if math.isfinite(v)},
                        "expected_bps": bps}}
    if pin := a.get("b406_bundle"):
        from engine.learning import exit_choice, learned_loop

        try:
            root = cache.get("b406_root", ROOT)
            model = cached_b406(cache, root, pin)
            if "strategies" in model and strategy not in model["strategies"]:
                return "bundle veto", f"{a['name']} has no fitted {strategy} code", None
            cutoff = c1[-1]["ts"] + MINUTE_MS
            inputs = cache.get("inputs")
            extra = inputs.extra(m["fut"], cutoff) if inputs is not None else {}
            raw_score = float(sig.get("raw_score") or sig.get("score") or 0)
            forecast = live_forecast(m["fut"], cutoff)
            vector = assist.one_model_vector(c1, sig["action"], raw_score, extra, forecast)
            if vector is None:
                raise ValueError("the bundle needs a complete candle prefix")
            from engine.learning.train_all_strategies import strategy_names
            vector[assist.ONE_MODEL_INPUTS.index("strategy")] = strategy_names().index(strategy)
            features = dict(zip(assist.ONE_MODEL_INPUTS, vector))
            expected = float(model["entry"].predict([assist.for_model(model["entry"], vector)], num_threads=1)[0])
            if not math.isfinite(expected) or expected <= 0:
                return "bundle veto", f"{a['name']} leaves this signal after the entry score", None
            base = exit_for(a, sig)
            if model["choice"] is None:   # entry-only paper candidate
                return None, None, {**base, "hold_min": base.get("hold_min") or 1440, "schema": "b407-entry"}
            plan = exit_choice.entry_plan(model["choice"], features, base=base)
            from engine.market.input_registry import position_snapshot
            plan["b406_trade"] = {"bundle": pin, "account": a["name"], "decision_ms": cutoff,
                                  "strategy_code": features["strategy"], "exit_id": plan["exit_id"],
                                  "exit_code": model["choice"]["codes"][plan["exit_id"]],
                                  "entry_inputs": position_snapshot(extra, forecast, cutoff, c1[-1]["c"]),
                                  "features": {k: v for k, v in features.items() if math.isfinite(v)},
                                  "expected_bps": expected, "base_plan": base}
            return None, None, plan
        except (OSError, ValueError, TypeError, KeyError) as error:
            return "the model failed", f"{a['name']} leaves this signal ({error})", None
    return None, None, milk


def own_hours(lab, cache, inputs):
    """Every minute, which strategies may trade and what is held of them: LiveInputs reads their hours on its own thread, nothing waits here."""
    from engine.decisions.round_decision import own_exits

    wanted = {}
    for manifest, _ in cache.get("round_accounts", {}).values():
        for name, some in own_exits(manifest["policy"]).items():
            wanted[name] = sorted({*wanted.get(name, ()), *some})
    held = {(p["inst"], p["strategy"]) for a in lab["accounts"] for p in a.get("positions") or () if p.get("b277") and not p.get("engine") and p["strategy"] in new_rules.TRADED}
    if inputs is not None and (wanted or held or cache.get("own_said")):   # and once more when nothing is left
        cache["own_said"] = bool(wanted or held)
        inputs.own_held(held)
        inputs.own_need([m["fut"] for m in lab["markets"]], wanted)


def _b277_hour_exits(L, lab, m, hours, days, extra, now, inputs=None, late=None):
    """A closed hour can leave one of the four strategies. The stop still rides on the position. B443: the new ones ask inputs. Returns whether one of
    them still waits for its hour; then it is asked again a minute later, with late = the newest closed minute, at whose close it leaves."""
    waits = False
    hours = [b for b in hours if str(b.get("confirm", "1")) == "1"]
    days = [b for b in days if str(b.get("confirm", "1")) == "1"]
    if not hours:
        return waits
    closed_at = int(hours[-1]["ts"]) + 3_600_000
    exit_ts, fill = (closed_at - 60_000, float(hours[-1]["c"])) if late is None else (int(late["ts"]), float(late["c"]))
    for a in lab["accounts"]:
        if a.get("strategy") not in b275_strategies.NAMES and not a.get("round_id"):
            continue
        for p in list(a.get("positions") or ()):
            if p.get("coin") != m["coin"] or not p.get("b277") or p.get("engine") or p["opened_ms"] >= closed_at:
                continue
            if late is not None and p["strategy"] not in new_rules.TRADED:
                continue
            if p["strategy"] in new_rules.TRADED:
                try:
                    why = inputs.own_exit(p["inst"], p["strategy"], p["exit_variant"], p["side"], p["opened_ms"], closed_at)
                except (AttributeError, KeyError, ValueError) as error:   # the stop stays in force
                    L.log("RISK", "own_exit_wait", ref=p.get("ref"), inst_id=p["inst"], reason=f"{type(error).__name__}: {error}"[:200])
                    why, waits = None, True
            else:
                why = b275_strategies.bar_exit(p["strategy"] if a.get("round_id") else a["strategy"],
                                             p["side"], hours, days, extra)
            if why:
                trade = close(a, p, fill, why, exit_ts, processed_ms=now if a.get("round_id") else None)
                if a.get("round_id"):
                    lab.setdefault("round_native_closes", []).append(trade)
                if p.get("replay_episode"):   # Live closes the same trade (publish_closes); not in the trade files
                    lab.setdefault("replay_hour_closes", []).append(trade)
                L.log("EXECUTOR", "position_closed", ref=p.get("ref"), inst_id=p["inst"], reason=f"{a['name']}: {why}")
    return waits


BAR_READS = (("1H", "1H", 3_600_000, 120), ("15m", "15m", 900_000, 40), ("1D", "1Dutc", 86_400_000, 40))
FAST_RETRY_MS = 600_000   # a bar OKX has not confirmed yet is asked every minute for this long, then every 10 min


def larger_bars(m, cutoff, cache, now, read=None):
    """(asked at, {"1H", "15m", "1D": closed candles}) of this market, in cache["hours"]. A size is asked again
    only when a bar of it closed since its last answer (every minute until OKX confirms it, for ten minutes; after that
    every ten minutes), so no decision sees an older closed candle than with the old ten-minute refresh, and 33 markets
    do not ask 99 times every ten minutes. A refused 1H or 15m read raises (the market sits the minute out, as before);
    a refused day read leaves the day bars empty (mtf_momentum sits it out, as before)."""
    read = candles if read is None else read
    asked = cache.setdefault("bars_asked", {})
    old = cache["hours"].get(m["coin"])
    raw = dict(old[1]) if old else {}
    for key, okx_bar, size, limit in BAR_READS:
        rows = raw.get(key)
        closed_at = cutoff // size * size   # the newest bar of this size ended here
        if rows is not None and rows and rows[-1]["ts"] + size >= closed_at:
            continue
        wait = 50_000 if cutoff - closed_at < FAST_RETRY_MS else FAST_RETRY_MS
        if rows is not None and now - asked.get((m["coin"], key), 0) < wait:
            continue
        asked[(m["coin"], key)] = now
        if key == "1D":
            try:
                raw[key] = read(m["fut"], okx_bar, limit)
            except Exception:  # noqa: BLE001  B275: a refusal leaves mtf_momentum out this minute
                raw[key] = []
        else:
            raw[key] = read(m["fut"], okx_bar, limit)
    cache["hours"][m["coin"]] = (now, raw)
    return cache["hours"][m["coin"]]


def ema5_bars(m, cutoff, cache, lab, *, needed=False):
    """300 closed 5m candles for ema5 (enough for the replay's warm-up), asked again only until the bar that closed
    at the latest 5m boundary is there; B296: from the stream (a REST read only to seed it). The caller requests it for pinned Compass rosters."""
    if not needed and not any("ema5" in played(a) for a in lab["accounts"]):
        return []
    held = cache.setdefault("ema5", {})
    rows = held.get(m["coin"]) or []
    boundary = cutoff // FIVE_MS * FIVE_MS
    if not rows or rows[-1]["ts"] + FIVE_MS < boundary:
        try:
            rows = held[m["coin"]] = candles(m["fut"], "5m", 300)
        except Exception:  # noqa: BLE001  busy or a dropped line: ema5 sits this minute out
            return []
    return [b for b in rows if b["ts"] + FIVE_MS <= cutoff]


CMOM_ACCOUNT = "cmom fut 10x (unproven)"


def cmom_ready(lab, cache, week, *, require_all=False):
    """Check that the rebalance day's predecessor is confirmed, including every market for the model."""
    for m in lab["markets"]:
        got = cache.get("hours", {}).get(m["coin"])
        rows = got[1].get("1D") if got else None
        if require_all:
            if not rows or not any(b["ts"] == week - DAY_MS and str(b.get("confirm", "1")) == "1" for b in rows):
                return False
        elif rows and rows[-1]["ts"] + DAY_MS < week:
            return False
    return True


def cmom_weights(lab, cache, week):
    """({coin: signed weight}, coins ranked) at the Monday 00:00 UTC rebalance `week`, as tools/cmom.py: the
    return of the 21 closed UTC days before it (OKX's 1Dutc candles the scan already holds), top 30% long and bottom
    30% short, equal weight, gross 0.5 a side; {} when a leg has fewer than three coins (a flat week)."""
    scores = {}
    for m in lab["markets"]:
        got = cache.get("hours", {}).get(m["coin"])
        days = {b["ts"]: (b["o"], b["c"], b["vol"]) for b in ((got[1].get("1D") or []) if got else [])
                if b["ts"] + DAY_MS <= week}
        score = cmom.momentum(days, week)
        if score is not None and math.isfinite(score):
            scores[m["coin"]] = score
    legs = cmom.legs(scores)
    return (cmom.matched(*legs) if legs else {}), len(scores)


def model_cmom_sides(lab, cache, cutoff):
    """Rank the full confirmed cohort at the minute used by the replay."""
    week = cutoff - cmom.DELAY
    if (week - cmom.MONDAY) % cmom.WEEK or not cmom_ready(lab, cache, week, require_all=True):
        return {}
    weights, _ = cmom_weights(lab, cache, week)
    return {coin: LONG if weight > 0 else SHORT for coin, weight in weights.items()}


def model_entry_account(account):
    return bool(account.get("b406_bundle") or account.get("model"))


def cmom_step(L, lab, px, now, cache):
    """Once a week, from Monday 00:01 UTC, resize the CMOM account's basket to its targets at the touch (a buy at
    the ask, a sell at the bid, the account's fee), trading only the change, as the replay does; a coin that leaves its
    leg or flips side closes. Size: the basket's gross is what one "breakout fut 10x" position holds (MARGIN_PCT of the
    marked equity, times the leverage), split over the coins by weight (0.5 long and 0.5 short). Waits a minute while a
    price or the equity is unknown, and up to 30 minutes for OKX to confirm Sunday's day candle. Only inside the replay's
    hour (cmom.MAX_WAIT): a rebalance hour Demo missed (it was not running) is logged and the basket waits for the next
    Monday, so it never enters mid-week on a stale ranking. Returns opens."""
    a = next((x for x in lab["accounts"] if x["name"] == CMOM_ACCOUNT), None)
    week = cmom.mondays(now - cmom.WEEK + 1, now + 1)[0]   # the latest Monday 00:00 UTC
    if a is None or a.get("blown") or a.get("retiring") or a.get("cmom_week") == week or now < week + cmom.DELAY:
        return 0
    if now >= week + cmom.DELAY + cmom.MAX_WAIT:
        new = "cmom_week" not in a   # a new account starts at the next Monday, as the replay starts on one
        a["cmom_week"], a["cmom_missed"] = week, None if new else week
        if new:
            return 0
        L.log("RISK", "veto", ref=str(now), inst_id="basket",
              reason=f"{a['name']}: this Monday's rebalance hour passed while Demo was not running; next Monday")
        return 0
    if not cmom_ready(lab, cache, week) and now < week + cmom.MAX_WAIT // 2:
        return 0
    weights, ranked = cmom_weights(lab, cache, week)
    off = "cmom" in switched_off(cache, a)   # then the basket only shrinks and closes as it would
    by, held = {m["coin"]: m for m in lab["markets"]}, {p["coin"]: p for p in a["positions"]}
    worth = equity(a, px, now)
    if worth is None or any(by[c]["fut"] not in px for c in weights):
        return 0
    cal = real_cal()
    gross, fee, opened = worth * MARGIN_PCT * a["lev"], strict_fee(a, cal), 0
    closed = lab.setdefault("b283_closed", [])

    def taker(inst, coin, buy):   # review fix: the way in as open_position: never better than Live's real slip
        touch, slip = px[inst][2 if buy else 1], fs.real_bps(cal, "entry", coin, f"{'long' if buy else 'short'}|market")[0]
        if not slip:
            return touch
        worse = px[inst][0] * (1 + (1 if buy else -1) * slip / 1e4)
        return max(touch, worse) if buy else min(touch, worse)

    for coin in sorted({*weights, *held}):
        target, p = gross * weights.get(coin, 0.0), held.get(coin)   # signed notional
        inst = p["inst"] if p else by[coin]["fut"]
        bid, ask = px[inst][1], px[inst][2]
        if p and (not target or (target > 0) != (p["side"] == "long")):
            closed.append(close(a, p, bid if p["side"] == "long" else ask, "cmom rebalance", now))
            p = None
        if not target or off and p is None:
            continue
        if p is None:
            entry = taker(inst, coin, target > 0)
            a["positions"].append({"coin": coin, "inst": inst, "side": "long" if target > 0 else "short", "entry": entry,
                                   "qty": abs(target) / entry, "notional": abs(target), "stop": None, "tp": None,
                                   "be": None, "be_done": False, "deadline": None, "opened_ms": now, "strategy": "cmom",
                                   "key": "cmom", "score": weights[coin], "fee_in": fee, "fee_out": fee, "ref": str(now),
                                   "ref_px": px[inst][0], "limit": False, "basket": True, "inputs": None})
            opened += 1
            continue
        change = abs(target) - p["qty"] * px[inst][0]   # at the mark, as the replay's drifted weight
        if abs(change) < 1e-6 * gross or off and change > 0:
            continue
        if change > 0:   # more of the same side, entered as a new position is: the spread and slip in the price, and
            fill = taker(inst, coin, p["side"] == "long")   # this week's fee on the added part (close() books fee_in
            dq = change / fill                                # on the whole notional)
            add = dq * fill
            p.update(entry=(p["notional"] + add) / (p["qty"] + dq), qty=p["qty"] + dq, notional=p["notional"] + add,
                     fee_in=(p["notional"] * p["fee_in"] + add * fee) / (p["notional"] + add))
        else:            # less: that part closes, with its share of the funding so far
            fill = bid if p["side"] == "long" else ask
            share = -change / fill / p["qty"]
            if share >= 1:   # the price moved past the target's whole size: close it all
                closed.append(close(a, p, fill, "cmom rebalance", now))
                continue
            part = {**p, "qty": p["qty"] * share, "notional": p["notional"] * share,
                    "funding_events": {k: v * share for k, v in (p.get("funding_events") or {}).items()}}
            p.update(qty=p["qty"] - part["qty"], notional=p["notional"] - part["notional"],
                     funding_events={k: v * (1 - share) for k, v in (p.get("funding_events") or {}).items()})
            a["positions"].append(part)
            closed.append(close(a, part, fill, "cmom rebalance", now))
    a["cmom_week"] = week
    a["cmom_last"] = {"week_ms": week, "ranked": ranked, "long": sorted(c for c, w in weights.items() if w > 0),
                      "short": sorted(c for c, w in weights.items() if w < 0), "gross": gross}
    L.log("RISK", "approve", ref=str(now), inst_id="basket",
          reason=(f"{a['name']}: week {time.strftime('%Y-%m-%d', time.gmtime(week / 1000))}, {ranked} coins ranked, "
                  + (f"long {', '.join(a['cmom_last']['long'])}; short {', '.join(a['cmom_last']['short'])}" if weights
                     else "under three coins a leg: flat")))
    return opened


def cached_b406(cache, root, pin):
    from engine.learning import learned_loop

    models = cache.setdefault("b406_models", {})
    if pin not in models:
        models[pin] = learned_loop.load_bundle(root, pin)
    return models[pin]


def b406_start_trial(account, position, base):
    """Track the original and choice-only exits from the exact combined-policy fill."""
    from engine.learning.exit_choice import variant_plan
    from engine.learning.learned_loop import DEMO_MIN_CLOSED

    trials = account.setdefault("b406_trials", {})
    if len(trials) >= DEMO_MIN_CLOSED:
        return
    key = f"{position['inst']}:{position['side']}:{position['opened_ms']}"
    if key in trials:
        return
    chosen = {k: v for k, v in position.items() if k != "b406_trade"}
    base = variant_plan(base, "auto_bodem")
    entry, sign = chosen["entry"], _sign(chosen)
    baseline = {**chosen, "stop": entry * (1 - sign * base["stop"]),
                "tp": entry * (1 + sign * base["tp"]), "be": entry * (1 + sign * base["be"]),
                "deadline": chosen["opened_ms"] + base["hold_min"] * MINUTE_MS}
    position["b406_trial"] = key
    trials[key] = {"id": f"{account['name']}:{key}", "opened_ms": position["opened_ms"],
                   "arms": {"entry": baseline, "choice": chosen}}


def b406_control_positions(account):
    for trial in account.get("b406_trials", {}).values():
        yield from trial["arms"].values()


def b406_check_controls(account, px, now, missed=None, *, processed_ms=None, missing_minutes=None):
    """Use Demo's ordinary protection, funding and fill costs on arms with timing disabled."""
    for trial in account.get("b406_trials", {}).values():
        for label, p in list(trial["arms"].items()):
            if p["inst"] not in px:
                continue
            shadow = dict(empty_account(), positions=[p], market=account["market"], name=account["name"])
            trades = manage(shadow, px, now, missed, processed_ms=processed_ms, missing_minutes=missing_minutes)
            if trades:
                trial[label] = trades[0]["net"] / p["notional"] * 10_000
                del trial["arms"][label]


def b406_accounts(lab, registry, now):
    from engine.learning import learned_loop
    from tools import live_copy

    active = learned_loop.active_bundle(ROOT)
    candidate = learned_loop.candidate_bundle(ROOT)
    pending = learned_loop.pending_bundle(ROOT)
    pins = set(filter(None, (active, candidate, pending)))
    known = {(a.get("b406_bundle"), a["strategy"]): a for a in lab["accounts"]}
    refs = live_copy.retained_references(ROOT).values()
    added = []
    for pin in sorted(pins):
        for strategy in learned_loop.bundle_strategies(ROOT, pin):
            if (pin, strategy) in known or strategy in model_entries.RESEARCHED:   # those trade in Compass rounds only
                continue
            name = base = f"{strategy} LightGBM {pin[:16]} fut 10x"
            if any(r.get("status") == "retired" and r.get("retire_reason") == experiments.OWNER_REASON
                   and str(r.get("name")).startswith(base) for r in registry.latest.values()):
                continue   # the owner deleted it: no new generation of it
            account = dict(empty_account(), name=name, strategy=strategy, market="fut", lev=10, bar="1H",
                           since_ms=now, b406_bundle=pin, demo_only=pin != active)
            generation = 1
            while experiments.account_id(account) in registry.latest:
                generation += 1
                account["name"] = f"{base} (generation {generation})"
            if places.free(ROOT, [*lab["accounts"], *added], account):
                added.append(account)

    for account in lab["accounts"]:
        pin = account.get("b406_bundle")
        if not pin:
            learned_loop.retire_removed(account)
            if active and account.get("challenger") and account.get("model_kind") == "lgb":
                account.update(drain_only=True, retire_reason=live_copy.BUNDLE_SUPERSEDED)
            continue
        if "entry_only" not in account and (manifest := learned_loop.read(learned_loop.bundle_path(ROOT, pin) / "bundle.json")):
            account["entry_only"] = manifest.get("entry_only") is True   # Live then replays its plain exits (live_copy.replayed)
        retained = any(live_copy.reference_matches(account, cfg) for cfg in refs)
        if retained or pin in pins:
            account["demo_only"] = not (retained or pin == active)
            b406_keep_reference(account, registry, now)
        else:
            account.update(drain_only=True, retire_reason=live_copy.BUNDLE_SUPERSEDED)
    if added:
        lab["accounts"].extend(added)
        paper_book.save(OUT / "lab.json", lab)
        for account in added:
            registry.register(account, now)


def b406_keep_reference(account, registry, now):
    """Undo only a supersession drain for an exact retained reference."""
    from tools.live_copy import BUNDLE_SUPERSEDED

    if account.get("retire_reason") != BUNDLE_SUPERSEDED:
        return
    record = registry.latest.get(experiments.account_id(account), {})
    if record.get("retirement_pending") and record.get("retire_reason") == BUNDLE_SUPERSEDED:
        registry.record(record, "active", now, "retained Live Demo reference",
                        retirement_pending=False, retire_reason=None)
        account.pop("retiring", None)
    account.pop("drain_only", None)
    account.pop("retire_reason", None)


def b406_exits(L, lab, m, c1, extra, px, cutoff, now, cache, frame=None):
    from engine.learning import exit_timing, learned_loop
    from engine.market.input_registry import position_snapshot
    from tools import live_copy

    if not any(a.get("b406_bundle") or a.get("model") for a in lab["accounts"]):
        return
    inputs = position_snapshot(extra, live_forecast(m["fut"], cutoff), cutoff, c1[-1]["c"])
    for a in lab["accounts"]:
        for p in list(a["positions"]):
            trade = p.get("b406_trade")
            if not trade or p["inst"] != m["fut"] or p.get("b406_checked", 0) >= cutoff:
                continue
            try:
                row = exit_timing.prefix({**trade, **p}, c1[-1], cutoff, inputs)
                quote = executable_quote(px, p["inst"], now)
                if not row or not quote:
                    continue
                learned_loop.record_prefix(OUT / "b406_prefix.jsonl", trade, p["inst"], p["side"], cutoff, row)
                p["b406_checked"] = cutoff
                if trade.get("legacy"):
                    continue
                model = cached_b406(cache, ROOT, trade["bundle"])["timing"]
                decision = exit_timing.apply_demo(p, exit_timing.decide(model, row))
                stats = a.setdefault("b406_stats", {})
                action = decision["action"]
                stats[action] = stats.get(action, 0) + 1
                if action == "hold" and (trial := a.get("b406_trials", {}).get(p.get("b406_trial"))):
                    trial["held"] = True
                if action == "close":
                    fill = quote[1 if p["side"] == "long" else 2]
                    lab.setdefault("b283_closed", []).append(close(a, p, fill, "exit timing", now))
                reference = frame["accounts"].get(a["name"]) if frame else None
                if reference is not None:
                    episode = live_copy.timing_key(p["side"], trade["decision_ms"])
                    reference["timing"][episode] = live_copy.reference_record(
                        frame, reference["binding"], action, row, episode)
            except (OSError, ValueError, TypeError, KeyError) as error:
                L.log("RISK", "b406_exit_wait", inst_id=p["inst"], reason=f"{type(error).__name__}: {error}"[:200])


NEWER_MODEL = "a newer model took its place"


def came_back(registry, record, path):
    """Restore a retired engine round account only when its archive confirms it never traded.
    Accounts with fills need a complete book, and test rounds are excluded."""
    from engine.decisions import engine_policy

    if record.get("status") != "retired" or record.get("retire_reason") != NEWER_MODEL:
        return False
    try:
        if not engine_policy.is_engine(round_accounts.read(path)["policy"]):
            return False
        row = experiments.read(registry.archive_dir(record["id"], record.get("generation")) / "board.json", {})
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return row.get("trades") == 0 and row.get("value") == record["start_balance"] == MONEY


def sync_round_accounts(L, lab, registry, cache, now):
    """Admit published accounts in Demo's single book writer, independently of legacy slots."""
    from engine.decisions import engine_policy, strategy_selector
    from engine.learning import engine_round
    from engine.learning.strategy_registry import native

    runs, wrong = cache.setdefault("round_accounts", {}), {}

    def recover():
        found = {}

        def said(ident, error):
            found[ident] = f"{type(error).__name__}: {error}"[:300]
            L.log("RISK", "paper_round_publication_wait", round_id=ident, reason=found[ident])
        engine_round.recover_demo(ROOT, said)
        cache["round_publication_faults"] = found
    present = {a.get("experiment_id"): a for a in lab["accounts"] if a.get("round_id")}
    try:
        if not ENGINE_PUBLICATION.busy():
            ENGINE_PUBLICATION.submit(recover)
        paths, done = round_accounts.manifests(ROOT), cache.setdefault("rounds_done", {})
        for path in paths:
            try:
                if path.stem not in done and (at := round_accounts.read(path)["completed_ms"]) <= now:
                    done[path.stem] = at
            except (OSError, ValueError, KeyError, TypeError):
                pass   # said below, or not a round that can stand anywhere
        for path in sorted(paths, key=lambda path: done.get(path.stem, now)):   # the oldest first
            cid, ident = path.stem, path.stem
            record = registry.latest.get(cid, {})
            back = came_back(registry, record, path)
            if cid in runs or cid in cache.get("engine_accounts", ()) or record.get("status") == "retired" and not back:   # its record is the proof that it had its account
                continue
            try:
                manifest = round_accounts.read(path)
                ident = manifest["round_id"]
                if manifest["completed_ms"] > now:
                    continue
                policy = manifest["policy"]
                own = {eid: recipe for eid, recipe in manifest["exit_recipes"].items() if native(eid)}
                if own != strategy_selector.exit_recipes(own):
                    raise ValueError("paper round native planner differs from its frozen recipe")
                acct = present.get(cid)
                if acct is not None and (acct["experiment_hash"] != manifest["policy_hash"]
                                        or acct["round_model_version"] != policy["model_version"]):
                    raise ValueError("paper book differs from its immutable round")
                one_engine = engine_policy.is_engine(policy)
                runtime = engine_policy.load(policy) if one_engine else strategy_selector.load_round(policy)
                if acct is None:
                    acct = {**empty_account(), "name": manifest["account"], "strategy": "round_selector",
                            "market": "fut", "lev": ROUND_LEVERAGE, "bar": None, "since_ms": record["started_ms"] if back else now, "round_id": manifest["round_id"],
                            "experiment_id": cid, "experiment_hash": manifest["policy_hash"], "demo_only": True,
                            "live_eligible": False, "round_model_version": policy["model_version"]}
                    if any(other["name"] == acct["name"] for other in lab["accounts"]):
                        raise ValueError("paper round account name already exists")
                    paper_book.save(OUT / "lab.json", {**lab, "accounts": [*lab["accounts"], acct]})   # on disk first: when that fails nothing here has changed
                    lab["accounts"].append(acct)
                if policy.get("adaptive"):
                    acct["adaptive_said"] = manifest["account"].partition(" · ")[2]
                if not record:
                    paper_book.save(OUT / "lab.json", lab)
                    registry.record({"id": cid, "name": acct["name"], "kind": "round_selector", "cohort": "experimental",
                                     "strategy": acct["strategy"], "policy_hash": acct["experiment_hash"],
                                     "frozen_ms": policy["cutoff_ms"], "started_ms": acct["since_ms"],
                                     "start_balance": acct["money"], "demo_only": True, "live_eligible": False},
                                    "active", now, "completed training round")
                elif back:
                    registry.record(record, "active", now, "every finished round keeps its account: it is back", retirement_pending=False,
                                    retire_reason=None, ended_ms=None, net_result=None, generation=(record.get("generation") or 1) + 1)
                shadow = manifest.get("position_shadow")
                if shadow and shadow["status"] == "fitted":
                    from engine.learning.compass_position_round import load_shadow

                    try:
                        model = load_shadow(shadow)
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
                        L.log("RISK", "paper_round_position_shadow_unavailable", experiment_id=cid,
                              reason=type(error).__name__)
                    else:
                        cache.setdefault("round_position_models", {})[manifest["policy_hash"]] = model
                (cache.setdefault("engine_accounts", {}) if one_engine else runs)[cid] = manifest, runtime
            except (OSError, ValueError, KeyError, TypeError, ImportError, paper_book.BookError) as error:
                L.log("RISK", "paper_round_unavailable", experiment_id=cid, reason=type(error).__name__)
                wrong[ident] = f"{type(error).__name__}: {error}"[:300]
    except (OSError, ValueError) as error:
        L.log("RISK", "paper_round_directory_unavailable", reason=type(error).__name__)
        wrong["all rounds"] = f"{type(error).__name__}: {error}"[:300]
    stands = {"stands": sorted(cid for cid, record in registry.latest.items() if record.get("kind") == "round_selector"),   # written down after the book was saved
              "waits": {**cache.get("round_publication_faults", {}), **wrong}}
    if cache.get("round_places") != stands:
        try:
            atomic_write(ROOT / places.ROUNDS, json.dumps(stands))
            cache["round_places"] = stands
        except OSError as error:
            L.log("RISK", "paper_round_places_not_written", reason=type(error).__name__)
    make_room(lab, now)


def make_room(lab, now):
    """Retire the old champion account after the new one runs and its own positions are flat.
    Accounts from training rounds and accounts running or approved for Live are protected."""
    champion = places.champion(ROOT)
    champion_runs = places.best_round(ROOT) is None and any(places.place(a) == "best" and a.get("model_hash") == champion and a["since_ms"] < now
                                                            for a in places.active(lab["accounts"]))
    for a in lab["accounts"]:
        lost = places.place(a) == "best" and champion_runs and a.get("model_hash") != champion
        if lost and not a.get("drain_only") and not account_removal.blocked(ROOT, lab["accounts"], a):
            a.update(drain_only=True, retire_reason=NEWER_MODEL)


class Readers:
    """submit() as a pool has it, on daemon threads: a Demo that stops never waits for a reader (as fetch_history)."""

    def __init__(self, at_once):
        self.free, self.jobs = threading.Semaphore(at_once), []

    def busy(self):
        self.jobs = [job for job in self.jobs if not job.done()]
        return bool(self.jobs)

    def submit(self, call, *args):
        job = Future()
        self.busy()
        self.jobs.append(job)

        def run():
            with self.free:
                try:
                    job.set_result(call(*args))
                except BaseException as error:  # noqa: BLE001  it belongs to whoever asks for the result
                    job.set_exception(error)
        threading.Thread(target=run, name="paper-engine", daemon=True).start()
        return job


ENGINE_READER, ENGINE_FEEDS, ENGINE_LOG = Readers(1), Readers(2), Readers(1)   # ENGINE_FEEDS: the slow readers that work before the hour
ADAPTIVE = Readers(1)   # everything of the books of accounts that go on learning: loading, checking, the month, the daily look and the hour's decision
ENGINE_PUBLICATION = Readers(1)   # hashing a completed exam must never hold up Demo's loop


def engine_names(insts, moment):
    """({OKX instrument: (Binance's living contract, how many coins one unit of it holds)}, the coins the exam ranks among the busiest or None,
    {what could not be read: why}). A coin without a living contract is not there."""
    from engine.backtest.bars import LISTED
    from engine.market import feature_live

    names, busiest, bad = {}, None, {}
    for inst in insts:
        try:
            if got := feature_live.contract(inst):
                names[inst] = got
        except Exception as error:  # noqa: BLE001  this coin only
            bad[inst] = f"{type(error).__name__}: {error}"[:200]
    try:   # read beside Demo's own coins, so that "30 busiest" and every rank mean the same here as in the exam; twenty more, for coins without a trade today
        ranked, whole, left_out = feature_live.busiest(moment, LISTED + 20)
        busiest = tuple(ranked), bool(whole), left_out
    except Exception as error:  # noqa: BLE001
        bad["the busiest coins"] = f"{type(error).__name__}: {error}"[:200]
    return names, busiest, bad


def engine_ahead(symbols, hour, lines, until):
    """On the reader's thread: the figures of that hour and every table that can be made without its last candle. until: then it asks nothing more."""
    from engine.backtest import engine
    from engine.market import feature_live

    return feature_live.before_hour(symbols, hour, max(9_600, engine.hours_needed(lines)), ask=feature_live.Binance(pace=6.0, until=until))


LEAVE_HOURS = 15 * 24   # the longest a line of the catalogue holds, and a day: further back no exit is looked for


def engine_leaves(lines, held, bars, hours, cutoff):
    """{(coin, opened): (why the position leaves or None, at which hour, up to which hour it was looked at, the hour whose candle is not there)}. Every whole
    hour that was not looked at yet, in their order; at an hour without its candle the looking stops, or a later exit would take the place of an earlier one.
    p["passed"]: an hour that several answers left out; the exam has no candle there either and goes on."""
    from engine.backtest import engine

    out = {(p["symbol"], p["entry_ms"]): (None, None, p["judged_ms"], None) for p in held}
    todo, step = list(held), 3_600_000
    for ms in range(min([p["judged_ms"] for p in held], default=cutoff) // step * step + step, cutoff + 1, step):
        for p in [p for p in todo if p["judged_ms"] < ms]:
            key = p["symbol"], p["entry_ms"]
            try:
                there = p["symbol"] in bars["symbols"] and 0 < (k := (ms - bars["t0"]) // step) <= bars["C"].shape[1] and math.isfinite(bars["C"][bars["symbols"].index(p["symbol"])][k - 1])
                own = p.get("exit_line")
                why = engine.leaves([own], [{**p, "line": 0}], bars, hours, ms)[0] if there and own else engine.leaves(lines, [p], bars, hours, ms)[0] if there else None
            except Exception:  # noqa: BLE001  this position only; its stop, target and end go on
                there, why = False, None
            if there or ms == p.get("passed") or ms <= cutoff - LEAVE_HOURS * step:
                out[key] = why, ms if why else None, ms, None
            else:
                out[key] = None, None, out[key][2], ms
            if why or out[key][3]:
                todo.remove(p)
    return out


def ranks_known(bars, busiest, cutoff):
    """Whether the coins read now fill the exam's lists of the busiest: those from the top down hold as many that traded in the last 24 hours as the longest
    list has places, or they are the whole ranking. Else a coin further down would be on the exam's list and is not read here."""
    from engine.backtest.bars import LISTED

    names, whole = busiest[:2]
    place = {name: k for k, name in enumerate(bars["symbols"])}
    end = (cutoff - bars["t0"]) // 3_600_000
    return whole or sum(bool((bars["Q"][place[name], max(end - 24, 0):end] > 0).any()) for name in names if name in place) >= LISTED


def engine_inputs(symbols, cutoff, asked, ahead=None, busiest=((), True), *, portfolio_inputs=False):
    """On its own thread: the live feature row of every coin, and per account the lines that fire and the positions that leave.
    asked: {account: (its lines, its open positions)}. ahead: engine_ahead's job for this hour. Without it no line fires, and all is read now for the
    positions alone. The expected costs need the last day of minutes of a coin that fires."""
    from engine.backtest import engine
    from engine.market import feature_live

    try:
        ready = ahead and ahead.result()
    except Exception:  # noqa: BLE001  engine_feeds says why
        ready = None
    entries = hasattr(ready, "finish")
    if not entries:
        if not any(held for _, held in asked.values()):
            raise RuntimeError("no figures were made before this hour")
        lines = [line for lines, _ in asked.values() for line in lines]
        lines += [p["exit_line"] for _, held in asked.values() for p in held if p.get("exit_line")]
        ready = engine_ahead(symbols, cutoff, lines, None)
    ask = feature_live.Binance(until=cutoff + 50_000 if entries else None)
    market, coins, bars, hours, wrong = feature_live.after_hour(ready, ask=ask)
    # an hour is only counted as left out when this coin was really answered and that hour was in the question: anything else says nothing about its candle
    unread = getattr(ready, "unread", ())
    leaving = {who: {key: (*got[:3], None) if key[0] in unread or got[3] and got[3] - 3_600_000 < feature_live.asked_since(cutoff) else got
                     for key, got in engine_leaves(lines, held, bars, hours, cutoff).items()}
               for who, (lines, held) in asked.items()}
    if entries and not ranks_known(bars, busiest, cutoff):
        entries, wrong = False, {**wrong, "the busiest coins": "too few of them traded today to know the exam's ranking: no new trades in this hour"}
    risk = ((bars, hours),) if portfolio_inputs else ()
    if not entries:
        return market, coins, wrong, {who: ([], {key: (*got, None) for key, got in leaving[who].items()}) for who in asked}, False, *risk
    names = {name for lines, _ in asked.values() for fire in engine.fires(lines, bars, hours, cutoff) if isinstance(name := fire.get("symbol"), str)}
    bare = {(p["symbol"], p["decision_ms"]) for _, held in asked.values() for p in held if p["exam_entry"] is None}   # opened before the exam's price was there
    candles = feature_live.minutes(sorted(names), cutoff, ask=ask)   # without its costs a coin is "missing data" for the model, the others go on
    opens = feature_live.opens(sorted({(name, cutoff) for name in names} | bare), ask=ask)   # what the exam would enter at
    return market, coins, wrong, {who: ([{**fire, "open": opens.get((str(fire.get("symbol")), cutoff))} for fire in engine.fires(lines, bars, hours, cutoff, candles=candles, cal=real_cal())],
                                        {key: (*got, opens.get((key[0], when.get(key)))) for key, got in leaving[who].items()})
                                  for who, (lines, held) in asked.items() for when in [{(p["symbol"], p["entry_ms"]): p["decision_ms"] for p in held}]}, True, *risk


def engine_feeds(L, lab, cutoff, cache, symbols, lines):
    """Before the hour: the nine days behind the figures quietly until 20 minutes before it, the large accounts' ratios from 17 minutes, all other feeds from
    10 minutes, the coins' own figures and all tables but the last hour from 4 minutes before it."""
    ahead = cutoff // 3_600_000 * 3_600_000 + 3_600_000
    jobs = cache.setdefault("engine_feeds", {})
    for name, start, end in (("warm", 55, 22), ("top", 17, 0), ("feeds", 10, 0), ("ahead", 4, 0)):
        hour, job = jobs.get(name, (None, None))
        if job is not None and job.done():
            jobs[name] = hour, None
            wrong = job.exception() or (getattr(job.result(), "told", "half an answer") if name == "ahead" else job.result())
            if wrong:
                L.log("RISK", "engine_feeds_wait", feed=name, reason=(f"{type(wrong).__name__}: {wrong}" if not isinstance(wrong, dict) else
                                                                    f"{len(wrong)} without an answer, first {next(iter(wrong.items()))}")[:200])
        if hour != ahead and end * 60_000 <= ahead - cutoff <= start * 60_000 and (job is None or job.done()):
            from engine.market import feature_live

            if name == "ahead":
                jobs[name] = cache["engine_ahead"] = ahead, ENGINE_READER.submit(engine_ahead, symbols, ahead, lines, ahead)
            else:
                jobs[name] = ahead, ENGINE_FEEDS.submit(*{"warm": (feature_live.warm, symbols, ahead - 20 * 60_000), "top": (feature_live.fetch_top, symbols, ahead),
                                                          "feeds": (feature_live.refresh,)}[name])


def engine_pass(L, lab, cutoff, px, cache):
    """scan_engine_accounts, and no fault in it ever stops the loop that watches every account's stops."""
    opened = 0
    try:
        opened = scan_engine_accounts(L, lab, cutoff, px, cache)
    except Exception as error:  # noqa: BLE001
        if cache.get("engine_fault") != cutoff:   # once a minute is enough
            cache["engine_fault"] = cutoff
            L.log("RISK", "engine_pass_fault", reason=f"{type(error).__name__}: {error}"[:200])
    for said in engine_mend(lab, now_ms()):   # the book is saved after this, and one damaged position would refuse it for every account
        L.log("RISK", "engine_position_not_whole", reason=said)
    return opened


def log_engine_trades(L, lab, closed, cache):
    """The next round learns from these; written twice a trade stands there once. One that is not whole is named and left out, a file that can
    not be written now is tried again a minute later. It is written on a thread of its own, the book keeps what waits: nothing here stops Demo."""
    waiting, good = lab.get("engine_unlogged"), []
    waiting = waiting if isinstance(waiting, list) else []
    try:
        from engine.learning import trade_log

        for row in [*waiting, *(trade for trade in closed if trade.get("engine"))]:   # a saved row of an older Demo can miss its id, a damaged one more
            try:
                row = trade_log.whole(row) or trade_log.whole(trade_log.row_of(engine_trade(row, coins_of(row, cache)) if "engine" in row else row))
                if row is None:
                    raise ValueError("the next round could not read it")
                good.append(row)
            except Exception as error:  # noqa: BLE001  this one only
                L.log("RISK", "engine_trade_not_whole", inst_id=str(row.get("inst", row.get("symbol")) if isinstance(row, dict) else row)[:60], reason=f"{type(error).__name__}: {error}"[:200])
        waiting = lab["engine_unlogged"] = good
        ids, job = cache.get("engine_logging") or ((), None)
        if job is not None and job.done():
            cache["engine_logging"] = None
            if job.exception():
                cache["engine_log_again"] = now_ms() + 60_000
                L.log("RISK", "engine_trade_log_wait", reason=f"{type(job.exception()).__name__}: {job.exception()}"[:200])
            else:
                waiting = lab["engine_unlogged"] = [row for row in waiting if row["id"] not in ids]
        if waiting and not cache.get("engine_logging") and now_ms() >= cache.get("engine_log_again", 0):
            cache["engine_logging"] = {row["id"] for row in waiting}, ENGINE_LOG.submit(trade_log.log, ROOT, list(waiting))
    except Exception as error:  # noqa: BLE001
        L.log("RISK", "engine_trade_log_wait", reason=f"{type(error).__name__}: {error}"[:200])


ENGINE_FOREIGN = ("mirror", "twin", "basket", "base_risk", "milk", "milked", "selector_model", "b406_trade", "round_cross_check", "held_until_ms")   # never of an engine position; they switch exits


def _amount(x, least=0.0, most=1e15):
    return type(x) in (int, float) and math.isfinite(x) and least < x < most


def _savable(x):
    """The same without numbers that are none: they can not be saved."""
    if isinstance(x, dict):
        return {str(k): _savable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_savable(v) for v in x]
    x = x.item() if hasattr(x, "item") and getattr(x, "ndim", 0) == 0 else x   # numpy's own kinds
    return x if x is None or isinstance(x, (str, bool, int)) or isinstance(x, float) and math.isfinite(x) else None


def _moment(x, now):
    return type(x) is int and 1_400_000_000_000 < x <= now + MINUTE_MS


def engine_mend(lab, now):
    """What was damaged in the saved positions of the engine's accounts, before anything of a pass reads them: so every reader of the book, also those of the
    other accounts, sees whole positions. What the position itself still tells is put back, its saved stop and target first; what it does not is said. A
    position without its instrument, side or price can not be watched by anybody: it is set aside in the account, not deleted. Returns what there is to say."""
    said = []
    for acct in lab.get("accounts") or ():
        mine = acct.get("positions") if isinstance(acct, dict) else None
        if not isinstance(mine, list) or not any(isinstance(p, dict) and "engine" in p for p in mine):   # the books of the old accounts are not touched
            continue
        good = []
        for p in mine:
            try:
                lost = _mend(acct, p, now)
            except Exception as error:  # noqa: BLE001  a kind of damage nobody thought of: aside, the others go on
                lost = f"{type(error).__name__}: {error}"
            if lost is None or isinstance(lost, list):
                good.append(p)
                said += [f"{acct.get('name')}: {p['inst']}: {what}" for what in lost or ()]
            else:
                acct.setdefault("engine_broken", []).append(p)
                said.append(f"{acct.get('name')}: a position was set aside, nobody can watch it: {lost}"[:300])
        if len(good) != len(mine):
            acct["positions"] = good
    return said


def _mend(acct, p, now):
    """None or what was put right; a text: this can not be put right."""
    if not isinstance(p, dict) or "engine" not in p:
        return None if isinstance(p, dict) else "it is no position"
    try:
        json.dumps(p, allow_nan=False)
    except (ValueError, TypeError):
        p.update({name: _savable(x) for name, x in p.items()})
    inst, stop = p.get("inst"), next((p.get(x) for x in ("first_stop", "stop") if _amount(p.get(x))), None)
    inst = next((x for x in (inst, str(p.get("ref")).split(":")[-1]) if isinstance(x, str) and "-" in x), None)
    entry = p.get("entry") if _amount(p.get("entry")) else p["notional"] / p["qty"] if _amount(p.get("notional")) and _amount(p.get("qty")) else None
    side = p.get("side") if p.get("side") in ("long", "short") else ("long" if stop < entry else "short") if stop and entry else None   # its first stop lies on the losing side
    if inst is None or side is None or entry is None:
        return "its instrument, side or price is gone"
    size = next((x for x in (p.get("notional"), p["qty"] * entry if _amount(p.get("qty")) else None) if _amount(x)), None)
    if size is None:
        return "its size is gone"
    was, sign, fee, own = [], 1 if side == "long" else -1, FEE[acct["market"]], p["engine"]
    def put(name, good, value):   # noqa: E306
        if not good:
            was.append(f"{name} was {str(p.get(name, 'not there'))[:40]}")
            if value is None and name not in ("tp", "deadline"):
                p.pop(name, None)
            else:
                p[name] = value
    put("inst", p.get("inst") == inst, inst)
    put("side", p.get("side") == side, side)
    put("entry", _amount(p.get("entry")), entry)
    put("notional", _amount(p.get("notional")), size)
    put("qty", _amount(p.get("qty")), size / p["entry"])
    put("coin", isinstance(p.get("coin"), str) and p["coin"], p["inst"].split("-")[0])
    if not _amount(p.get("stop")) and not _amount(p.get("first_stop")):
        p["deadline"] = 1   # nobody knows its stop any more: it leaves at the next quote
    put("stop", _amount(p.get("stop")), p["first_stop"] if _amount(p.get("first_stop")) else p["entry"] * (1 - sign * .06))
    put("first_stop", _amount(p.get("first_stop")), p["stop"])
    put("tp", "tp" in p and (p["tp"] is None or _amount(p["tp"])), None)
    put("deadline", "deadline" in p and (p["deadline"] is None or type(p["deadline"]) is int and p["deadline"] > 0), None if _notes(p, now) else 1)
    put("decision_ms", _moment(p.get("decision_ms"), now), p["opened_ms"] // 3_600_000 * 3_600_000 if _moment(p.get("opened_ms"), now) else now // 3_600_000 * 3_600_000)
    put("opened_ms", _moment(p.get("opened_ms"), now), p["decision_ms"])
    for name in ("checked_ms", "round_bar_cutoff_ms"):
        put(name, name not in p or _moment(p[name], now), None)
    for name in ("fee_in", "fee_out"):
        put(name, _amount(p.get(name), -1e-9, .01), fee)
    put("be", _amount(p.get("be")), p["entry"])
    put("best", _amount(p.get("best")), p["entry"])
    put("be_done", p.get("be_done") is False, False)
    put("b277", p.get("b277") is True, True)
    put("limit", type(p.get("limit")) is bool, False)
    put("ref_px", _amount(p.get("ref_px")), p["entry"])
    put("ref", isinstance(p.get("ref"), str) and p["ref"], f"{acct.get('experiment_id')}:{p['decision_ms']}:{p['inst']}")
    for name in ("strategy", "exit_variant", "policy_hash", "experiment_id", "round_decision_id", "round_model_version", "round_settings_id"):
        put(name, isinstance(p.get(name), str) and p[name], "not known")
    for name in ("key", "score", "inputs"):
        put(name, p.get(name) is None or name == "score" and _amount(p[name], -1e15), None)
        p.setdefault(name, None)
    paid = p.get("funding_events", {})
    put("funding_events", isinstance(paid, dict) and all(str(ts).isdigit() and _amount(x, -1e15) for ts, x in paid.items()),
        {ts: x for ts, x in paid.items() if str(ts).isdigit() and _amount(x, -1e15)} if isinstance(paid, dict) else {})
    for name in ENGINE_FOREIGN:
        put(name, not p.get(name), None)
    if isinstance(own, dict):
        hit = own.get("hit")
        for name, good in (("judged_ms", _moment(own.get("judged_ms", p["decision_ms"]), now)), ("leave", isinstance(own.get("leave", "x"), str) and own.get("leave", "x")),
                           ("wait", "wait" not in own or isinstance(own["wait"], list) and len(own["wait"]) == 2 and all(type(x) is int for x in own["wait"]) and own["wait"][1] <= now + 300_000),
                           ("hit", hit is None or isinstance(hit, dict) and _amount(hit.get("exit")) and isinstance(hit.get("why"), str) and all(_moment(hit.get(x), now) for x in ("fill_ms", "processed_ms"))
                            and type(hit.get("trigger_ms")) is int and isinstance(hit.get("exit_source"), str)),
                           ("lost", "lost" not in own or isinstance(own["lost"], list) and len(own["lost"]) == 2 and all(type(x) is int for x in own["lost"])),
                           ("passed", type(own.get("passed", 0)) is int), ("exam_entry", own.get("exam_entry") is None or _amount(own["exam_entry"])),
                           ("high", "high" not in own or _amount(own["high"])), ("low", "low" not in own or _amount(own["low"]))):
            if not good:
                was.append(f"its {name} was {str(own.pop(name))[:40]}")
    if not _notes(p, now) and not p.get("engine_said"):
        p["engine_said"] = True
        was.append("its own exit can not be judged; stop, target and end go on")
    return was


def _notes(p, now):
    """Whether what the line's own exit needs is whole."""
    own = p.get("engine")
    return (isinstance(own, dict) and isinstance(own.get("symbol"), str) and bool(own["symbol"]) and type(own.get("line")) is int and own["line"] >= 0
            and _amount(own.get("units", 1)) and _moment(own.get("judged_ms", p.get("decision_ms")), now))


def engine_held(acct):
    """The engine's positions whose own notes are whole."""
    return [p for p in acct["positions"] if p.get("engine") and _notes(p, now_ms())]


def judged(p):
    return p["engine"].get("judged_ms", p.get("decision_ms"))


def engine_quotes(L, acct, px, now, missed, processed, missing_minutes, answers):
    """What the quotes do to each position of an engine account, one guard around each: a fault is said and leaves that position its saved stop and target."""
    closed = []
    for p in list(acct["positions"]):
        try:
            trade = _engine_quote(acct, p, px, now, missed, processed, missing_minutes, answers)
        except Exception as error:  # noqa: BLE001
            if not p.get("engine_fault"):
                p["engine_fault"] = True
                L.log("RISK", "engine_position_fault", account=acct["name"], inst_id=str(p.get("inst")), reason=f"{type(error).__name__}: {error}"[:200])
            trade = None
            try:
                if any(p is one for one in acct["positions"]) and (quote := executable_quote(px, p["inst"], now_ms())):
                    sign, fill = (1, quote[1]) if p["side"] == "long" else (-1, quote[2])
                    why = "stop" if sign * (quote[0] - p["stop"]) <= 0 else "take profit" if _amount(p.get("tp")) and sign * (quote[0] - p["tp"]) >= 0 else None
                    trade = why and close(acct, p, fill, why, now)
            except Exception:  # noqa: BLE001  said above; the next pass mends it or sets it aside (engine_mend)
                pass
        if trade:
            closed.append(trade)
    return closed


def _engine_quote(acct, p, px, now, missed, processed, missing_minutes, answers):
    """The order of the exam at a whole hour: first the exit of the line itself, then stop and target. The line's answer comes seconds later, after a start some
    minutes, so what the quotes and the missed candles do meanwhile is written down with its price and moment. It counts when it came before the first
    hour that was not judged yet, or when the line does not leave, or when no answer comes in time. answers: whether the line is judged at all."""
    own, waits = p["engine"] if isinstance(p.get("engine"), dict) else {}, False     # what was written down counts also when nobody judges the line any more
    if own and answers and _notes(p, now) and (first := judged(p) + 3_600_000) <= now:
        hour = now // 3_600_000 * 3_600_000
        if "wait" not in own or own["wait"][0] != hour:
            own["wait"] = [hour, hour + MINUTE_MS if first == hour and now - hour < MINUTE_MS else now + 5 * MINUTE_MS]
        waits = now < own["wait"][1]
    if waits and "hit" not in own:
        twin = deepcopy(p)
        got = manage({**deepcopy({k: v for k, v in acct.items() if k != "positions"}), "positions": [twin]}, px, now, missed, processed_ms=processed)
        if got:
            own["hit"] = {name: got[0][name] for name in ("exit", "why", "fill_ms", "trigger_ms", "processed_ms", "exit_source")}
    if hit := own.get("hit"):
        if waits and hit["fill_ms"] >= judged(p) + 3_600_000:
            return None
        del own["hit"]
        return close(acct, p, hit["exit"], hit["why"], hit["fill_ms"], trigger_ms=hit["trigger_ms"], processed_ms=hit["processed_ms"], exit_source=hit["exit_source"])
    if waits:
        return None
    return next(iter(manage(acct, px, now, missed, processed_ms=processed, missing_minutes=missing_minutes, positions=[p])), None)


def engine_answer(p, got, now):
    """The reader's answer on one position: how far its line was judged, and whether and at which hour it leaves."""
    own, (why, at, upto, lost, entry) = p["engine"], got
    own["judged_ms"] = max(judged(p), upto)
    if own.get("exam_entry") is None and _amount(entry):
        own["exam_entry"] = entry / own.get("units", 1)
    if lost is None:
        own.pop("lost", None)
    else:
        own["lost"] = [lost, own["lost"][1] + 1 if own.get("lost", [0])[0] == lost else 1]
        if own["lost"][1] >= 3:   # three answers without that candle: Binance has none
            own["passed"] = lost
    if why and not (own.get("hit") and own["hit"]["fill_ms"] < at):   # a stop or target of before that hour came first
        own.pop("hit", None)
        own["leave"] = why


def adaptive_hours(L, accounts, runs, cutoff, cache):
    """{account: what its book says of this hour, or None}. The books themselves are only touched on their own thread: from ten minutes before an hour it is made ready for it,
    and between two hours the daily look is worked out. Here only what is finished is taken over."""
    from engine.demo import adaptive_book

    slots, out = cache.setdefault("adaptive_hours", {}), {}
    hour, minute = cutoff // 3_600_000 * 3_600_000, cutoff % 3_600_000 // MINUTE_MS
    coming = (cutoff + 10 * MINUTE_MS) // 3_600_000 * 3_600_000
    for acct in accounts:
        cid = acct["experiment_id"]
        manifest, _ = runs[cid]
        if not manifest["policy"].get("adaptive"):
            continue
        slot = slots.setdefault(cid, {"book": None, "view": None, "again": 0, "looked": None})
        what, job = slot.get("job") or (None, None)
        if what in ("prepare", "look") and job.done():
            slot["job"] = None
            try:
                slot["book"], slot["view"] = job.result()
                for key, day in slot["view"]["missed"] if what == "look" else ():
                    L.log("RISK", "engine_shadow_day_left_out", account=acct["name"], line=key, day_ms=day * DAY_MS)
            except Exception as error:  # noqa: BLE001  one account's book does not touch any exit
                slot["book"] = None      # read again from what was saved last
                L.log("RISK", "engine_adaptive_look_wait" if what == "look" else "engine_adaptive_wait", account=acct["name"], reason=f"{type(error).__name__}: {error}"[:200])
                if what == "prepare":
                    slot.update(view=None, again=now_ms() + 10 * MINUTE_MS)
                    acct["adaptive_said"] = adaptive_book.TORN
        view = out[cid] = slot["view"]
        waits = view is not None and (view["looked_ms"] is None or view["looked_ms"] < adaptive_book.last_look(cutoff))
        if view is not None:
            exam = manifest["account"].partition(" · ")[2]
            day = lambda ms: time.strftime("%d %b %Y", time.gmtime(ms / 1000))   # noqa: E731
            acct["adaptive_said"] = (adaptive_book.NOT_YET if waits else f"{exam} It is using the model from {day(view['border_ms'])} while it waits for the next month." if view["border_ms"]
                                     else f"{exam} It may trade from {day(view['from_ms'])}." if view["from_ms"] else "Its first monthly model is missing, so it opens no new trades.")
        if slot.get("job"):
            continue
        folder = ROOT / adaptive_book.HOME / cid
        if (view is None or view["hour"] < coming) and now_ms() >= slot["again"]:
            slot["job"] = "prepare", ADAPTIVE.submit(adaptive_book.prepare, slot["book"], folder, manifest["policy"], coming)
        elif waits and slot["book"] and 1 <= minute <= 35 and slot["looked"] != hour and not cache.get("engine_work"):
            slot.update(looked=hour, job=("look", ADAPTIVE.submit(adaptive_book.daily_look, slot["book"], cutoff, cache.get("engine_symbols", ()), real_cal(), cache.get("adaptive_bars"), hour + 48 * MINUTE_MS)))
    return out


def adaptive_decide(book, manifest, view, fires, market, coins, markets, account, bars):
    """On the books' thread: the hour of one account. Returns (its rows, [(row, market, signal, what the position keeps, features)] to open, the policy of the month)."""
    from engine.decisions import engine_policy
    from engine.demo import adaptive_book

    policy = book.months[view["border_ms"]]["policy"]
    features = engine_policy.live_rows(market, coins, policy["features"], **({"hmm_months": policy["hmm_months"]} if "hmm_months" in policy else {}))
    names = sorted(markets)
    got, picks = adaptive_book.decide(book, view["hour"], view["border_ms"], fires, features, names, account, (bars["t0"], {coin: k for k, coin in enumerate(bars["symbols"])}, bars["C"]))
    rows = [_savable({**row, "policy_hash": manifest["policy_hash"], "inst": markets[name][0]["fut"], "bar_cutoff_ms": view["hour"], "observed_ms": now_ms(), "fill": "skip"}) for name, row in zip(names, got)]
    for place, _, action, _ in picks:
        rows[place].update(selected=_savable(action), fill="unfilled")
    return rows, [(rows[place], markets[names[place]][0], fire, keep, features[names[place]]) for place, fire, _, keep in picks], policy


def adaptive_ask(acct, manifest, slot, fires, market, coins, markets, bars):
    """Hand this hour to the books' thread, with the account as it is now."""
    held = []
    for p in acct["positions"]:
        own = p["engine"]
        if not _amount(own["sigma"]) or not _amount(own["hold_ms"]):
            raise ValueError("the saved position's risk is damaged")
        held.append({**{name: own[name] for name in ("symbol", "key", "hold_ms", "from_ms", "sigma")}, "side": _sign(p), "strategy": p["strategy"], "usd": p["notional"]})
    now = now_ms()
    account = {"cash": acct["money"] + acct["realized"], "held": held, "share": MARGIN_PCT * acct["lev"],
               "closed": None if acct.get("loss_limit_hit") else {symbol for symbol, (m, _) in markets.items() if now < acct["cooldown"].get(m["coin"], 0)}}
    slot["job"] = "decide", ADAPTIVE.submit(adaptive_decide, slot["book"], manifest, slot["view"], fires, market, coins, markets, account, bars)


def adaptive_open(L, accounts, runs, px, cache):
    """Open what the books' thread chose, while its decision minute lasts."""
    opened = 0
    for acct in accounts:
        slot = cache["adaptive_hours"].get(acct["experiment_id"]) or {}
        what, job = slot.get("job") or (None, None)
        if what != "decide" or not job.done():
            continue
        slot["job"], manifest = None, runs[acct["experiment_id"]][0]
        try:
            rows, picks, policy = job.result()
            cache.setdefault("round_decisions", {}).setdefault(manifest["account_id"], []).extend(rows)
            for row, m, fire, keep, features in picks:
                why = ("the account opens nothing any more" if any(acct.get(name) for name in ("blown", "retiring", "drain_only", "loss_limit_hit"))
                       else engine_entry(L, acct, m, row, fire, policy, features, slot["view"]["hour"], px, adaptive=keep))
                if why is None:
                    opened, row["fill"] = opened + 1, "paper"
                else:
                    row["not_opened"] = why
        except Exception as error:  # noqa: BLE001  one account's fault opens nothing more for it this hour; its book is read again
            slot.update(book=None, view=None, again=now_ms() + 10 * MINUTE_MS)
            acct["adaptive_said"] = "Its decision could not be completed, so it opens no new trades."
            L.log("RISK", "engine_decision_wait", account=acct["name"], reason=f"{type(error).__name__}: {error}"[:200])
    return opened


def scan_engine_accounts(L, lab, cutoff, px, cache):
    """At the start of every hour the One Engine model judges every coin, with the exam's own decision code, on the live feature table.
    What it takes goes through the approved list once more here, at the hand-off. A fault means no trade this hour, never a stopped Demo."""
    runs = cache.get("engine_accounts") or {}
    accounts = [a for a in lab["accounts"] if a.get("experiment_id") in runs]
    if not accounts:
        return 0
    held = {a["experiment_id"]: engine_held(a) for a in accounts}
    for p in (p for mine in held.values() for p in mine if p["inst"] in px):   # best and worst price so far: the cause of a loss asks for them
        own, last = p["engine"], px[p["inst"]][0]
        if type(own.get("high")) in (int, float) and type(own.get("low")) in (int, float):
            own.update(high=max(own["high"], last), low=min(own["low"], last))
    book = cache.setdefault("engine_names", {"key": None, "job": None, "names": {}, "busiest": None, "again": 0})
    key = (cutoff + 1_200_000) // DAY_MS, sorted(m["fut"] for m in lab["markets"])   # looked up on a reader's thread for each new day, and when a market is added
    if book["job"] is None and (book["key"] != key or 0 < book["again"] <= cutoff):
        book.update(key=key, again=0, job=ENGINE_FEEDS.submit(engine_names, key[1], cutoff + 1_200_000))
    if book["job"] is not None and book["job"].done():
        job, book["job"] = book["job"], None
        try:
            names, busiest, bad = job.result()
            left_out = dict(busiest[2]) if busiest else {}
            names = {inst: (str(name), units / 1) for inst, (name, units) in names.items()}
            book.update(names={**{inst: was for inst, was in book["names"].items() if inst in bad}, **names}, busiest=busiest)
        except Exception as error:  # noqa: BLE001
            bad, left_out = {"the names": f"{type(error).__name__}: {error}"}, {}
        if left_out and not bad:   # the ranking goes on without these; they are not read again every ten minutes
            book["again"] = cutoff + 6 * 3_600_000
            L.log("RISK", "engine_feeds_wait", feed="ranking", reason=f"{len(left_out)} left out of the busiest coins, first {next(iter(left_out.items()))}"[:200])
        if bad:
            book["again"] = cutoff + 600_000
            L.log("RISK", "engine_feeds_wait", feed="names", reason=f"{len(bad)} not read, asked again in ten minutes, first {next(iter(bad.items()))}"[:200])
    markets = {book["names"][m["fut"]][0]: (m, book["names"][m["fut"]][1]) for m in lab["markets"] if m["fut"] in book["names"]}
    symbols = sorted({*markets, *(book["busiest"] or ((),))[0]})
    adaptive, opened = {}, 0
    if any(runs[a["experiment_id"]][0]["policy"].get("adaptive") for a in accounts):
        cache["engine_symbols"] = tuple(symbols)
        adaptive = adaptive_hours(L, accounts, runs, cutoff, cache)
        opened = adaptive_open(L, accounts, runs, px, cache)

    def lines_of(who):
        if who in adaptive:
            return adaptive[who]["lines"] if adaptive[who] else []
        return runs[who][0]["policy"]["approved"]["lines"]

    lines = [line for who in held for line in lines_of(who)] + [p["engine"]["exit_line"] for mine in held.values() for p in mine if p["engine"].get("exit_line")]
    if markets:
        engine_feeds(L, lab, cutoff, cache, symbols, lines)
    hour = cutoff // 3_600_000 * 3_600_000
    if markets and not cache.get("engine_work"):   # read on its own thread: the stops never wait for it
        new, (made, ahead) = cache.get("engine_hour") != hour, cache.get("engine_ahead") or (None, None)
        entries = new and cutoff == hour == made and book["busiest"] is not None
        behind = any(judged(p) < hour for mine in held.values() for p in mine)
        if new:
            cache["engine_hour"] = hour
            if not entries:
                L.log("RISK", "engine_hour_skipped", cutoff_ms=hour, reason="no figures were made before this hour: no new trades in it, exits are caught up" if made != hour or cutoff != hour
                      else "it is not known which coins are the busiest: no new trades in this hour, exits are caught up")
        if entries or behind and (new or now_ms() >= cache.get("engine_again", 0) and cutoff - hour < 50 * MINUTE_MS):
            cache["engine_again"] = now_ms() + (300_000 if new else 1_800_000)   # an exit that could not be judged is looked at again, not in the way of the next hour
            read = partial(engine_inputs, portfolio_inputs=True) if adaptive else engine_inputs
            for who, view in adaptive.items():
                cache["adaptive_hours"][who]["asked"] = view      # a signal names its line by its place in this list
            cache["engine_work"] = hour, ENGINE_READER.submit(read, symbols, hour, {
                who: (lines_of(who),
                      [{"symbol": p["engine"]["symbol"], "line": p["engine"]["line"], "side": 1 if p["side"] == "long" else -1, "entry_ms": p["opened_ms"],
                        "entry_px": p["entry"] * p["engine"].get("units", 1), "judged_ms": judged(p), "passed": p["engine"].get("passed"),
                        "decision_ms": p["decision_ms"], "exam_entry": p["engine"].get("exam_entry"),
                        **({"exit_line": p["engine"]["exit_line"]} if p["engine"].get("exit_line") else {})} for p in mine]) for who, mine in held.items()},
                ahead if entries else None, book["busiest"] or ((), False))
    hour, work = cache.get("engine_work") or (None, None)
    market = coins = None
    answers, entries, cutoff = {}, False, hour   # late inputs still close what must be closed; engine_entry opens nothing after the decision minute
    if work is not None and work.done():
        cache["engine_work"] = None
        try:
            market, coins, wrong, answers, entries, *risk_inputs = work.result()
            if risk_inputs:
                cache["adaptive_bars"] = cutoff, *risk_inputs[0]
            if wrong:   # these coins have no signal or a part of their inputs is missing; the others go on
                L.log("RISK", "engine_feeds_wait", feed="hour", reason=f"{len(wrong)} not whole, first {next(iter(wrong.items()))}"[:200])
        except Exception as error:  # noqa: BLE001  without its inputs the model decides nothing
            answers, entries = {}, False
            L.log("RISK", "engine_decision_wait", cutoff_ms=cutoff, reason=f"{type(error).__name__}: {error}"[:200])
    from engine.decisions import approved, engine_policy

    for acct in accounts:
        manifest, runtime = runs[acct["experiment_id"]]
        policy = manifest["policy"]
        lines = lines_of(acct["experiment_id"])
        try:
            fired, leaving = answers.get(acct["experiment_id"], ([], {}))   # an account of this last minute waits for the next hour
            for p in held[acct["experiment_id"]]:
                own = p["engine"]
                try:
                    if got := leaving.get((own["symbol"], p["opened_ms"])):
                        engine_answer(p, got, now_ms())
                except (ValueError, TypeError, KeyError) as error:   # half an answer on this one
                    L.log("RISK", "engine_decision_wait", account=acct["name"], inst_id=p["inst"], reason=f"{type(error).__name__}: {error}"[:200])
                if own.get("leave") and (quote := executable_quote(px, p["inst"], now_ms())):
                    lab.setdefault("round_native_closes", []).append(close(acct, p, quote[1 if p["side"] == "long" else 2], own["leave"], now_ms()))
            if not entries:
                continue
            slot = cache["adaptive_hours"][acct["experiment_id"]] if policy.get("adaptive") else None
            if slot and (not (view := slot["view"]) or view["hour"] != cutoff or not view["border_ms"] or view is not slot.get("asked") or slot.get("job") or not cutoff <= now_ms() < cutoff + MINUTE_MS):
                continue
            rows = cache.setdefault("round_decisions", {}).setdefault(manifest["account_id"], [])
            if acct.get("blown") or acct.get("retiring") or acct.get("drain_only"):
                continue
            features_of = (engine_policy.live_rows(market, coins, policy["features"], **({"hmm_months": policy["hmm_months"]} if "hmm_months" in policy else {}))
                           if slot is None else None)
            fires = {}
            for fire in fired:   # Binance's price of one unit, in OKX's price of one coin
                try:
                    fire = _savable(fire)
                    units, line = markets[fire["symbol"]][1], lines[fire["line"]]
                    if not (all(_amount(fire[name]) for name in ("stop", "stop_distance")) and all(fire[name] is None or _amount(fire[name]) for name in ("target", "target_distance"))
                            and fire["side"] in (1, -1) and type(fire["until_ms"]) is int):
                        raise ValueError("a number of it is not whole")
                    fire = {**fire, **{name: fire[name] / units for name in ("stop", "target", "stop_distance", "target_distance", "open") if _amount(fire.get(name))}, "units": units}
                    fires.setdefault(fire["symbol"], []).append({**{name: line[name] for name in ("strategy", "settings_id", "exit")}, **fire, "off": switched_off(cache, acct)})
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    if not isinstance(fire, dict) or not isinstance(fire.get("symbol"), str) or fire["symbol"] in markets:   # a coin that is only read for the ranking is no signal here
                        L.log("RISK", "engine_signal_not_whole", account=acct["name"], inst_id=str(fire)[:80], reason=f"{type(error).__name__}: {error}"[:200])
            if slot:
                adaptive_ask(acct, manifest, slot, fires, market, coins, markets, risk_inputs[0][0])
                continue
            wanted = []
            for coin, (m, _) in sorted(markets.items(), key=lambda got: got[0]):
                mine = fires.get(coin, [])
                try:
                    row = engine_policy.decide(runtime, {"symbol": coin, "decision_ms": cutoff, "features": features_of.get(coin), "fires": mine,
                                                         "market": mine[0]["market"] if mine else None, "busy30": mine[0]["busy30"] if mine else None})
                    fire = row["selected"] and next(fire for fire in mine if approved.key(fire) == approved.key(row["selected"]) and fire["side"] == row["selected"]["side"])
                except Exception as error:  # noqa: BLE001  this coin only
                    L.log("RISK", "engine_signal_not_whole", account=acct["name"], inst_id=m["fut"], reason=f"{type(error).__name__}: {error}"[:200])
                    continue
                row = _savable({**row, "policy_hash": manifest["policy_hash"], "inst": m["fut"], "bar_cutoff_ms": cutoff, "observed_ms": now_ms(),
                               "fill": "unfilled" if row["selected"] else "skip"})
                rows.append(row)
                if fire:
                    wanted.append((row, m, fire))
            for row, m, fire in sorted(wanted, key=lambda got: (-got[0]["selected"]["score_bps"], got[0]["symbol"])):
                if (why := engine_entry(L, acct, m, row, fire, policy, features_of[row["symbol"]], cutoff, px)) is None:
                    opened, row["fill"] = opened + 1, "paper"
                else:
                    row["not_opened"] = why
        except Exception as error:  # noqa: BLE001  one account's fault opens nothing more for it this hour
            if policy.get("adaptive"):
                acct["adaptive_said"] = "Its decision could not be completed, so it opens no new trades."
            L.log("RISK", "engine_decision_wait", account=acct["name"], cutoff_ms=cutoff, reason=f"{type(error).__name__}: {error}"[:200])
    return opened


def engine_entry(L, acct, m, row, fire, policy, features, cutoff, px, *, adaptive=None):
    """The hand-off from decision to paper order. None when it stands, else why not."""
    from engine.decisions import approved

    choice, now, inst = row["selected"], now_ms(), m["fut"]
    if why := approved.refusal(policy["approved"], {**choice, "off": fire["off"]}, fire["market"], fire["busy30"]):
        return why
    sig = {"action": LONG if choice["side"] == 1 else SHORT, "score": choice["score_bps"], "exit": None,
           "b277_plan": {"stop": fire["stop"], "tp": fire["target"], "until": fire["until_ms"]}}
    quote = executable_quote(px, inst, now)
    if not cutoff <= now < cutoff + MINUTE_MS or quote is None:
        return "no fresh price in the decision minute"
    if not eligible(acct, m, sig, px, now):
        return full(acct, "long" if choice["side"] == 1 else "short") or "the coin has a position or just closed one"
    if not 0 < fire["stop_distance"] / quote[0] <= 0.06:
        return "the stop is not between 0% and 6% away"
    said = {name: float(v) if math.isfinite(v) else None for name, v in zip(policy["features"], features)}   # before there is a position: a fault here opens nothing
    p = open_position(acct, m, choice["strategy"], sig, None, px, now, ref=f"{acct['experiment_id']}:{cutoff}:{inst}", deadline=cutoff + MINUTE_MS)
    stop = p["entry"] - choice["side"] * fire["stop_distance"]   # the backtest counts both from the fill, not from the last close
    p.update(stop=stop, first_stop=stop, tp=None if fire["target_distance"] is None else p["entry"] + choice["side"] * fire["target_distance"])
    p.update(experiment_id=acct["experiment_id"], exit_variant=choice["exit"], decision_ms=cutoff, policy_hash=row["policy_hash"],
             round_decision_id=row["decision_id"], round_model_version=row["model_version"], round_settings_id=choice["settings_id"],
             engine={"line": fire["line"], "units": fire["units"], "level": choice["level"], "market": fire["market"], "busy30": fire["busy30"], "symbol": row["symbol"],
                     "expected_cost_bps": choice["expected_cost_bps"], "high": p["entry"], "low": p["entry"], "judged_ms": cutoff,
                     "exam_entry": fire.get("open"),
                     "features": said, **(adaptive or {})})
    L.log("EXECUTOR", "fill_filled", ref=p["ref"], inst_id=inst, state="filled", avg_px=p["entry"], acc_fill_sz=round(p["qty"], 8),
          decision_ms=cutoff, reason=f"{choice['strategy']} ({choice['level']}), paper fill, nothing sent to OKX")
    try:   # for Live (REVIEW-LIVE-BUTTON 3): without it Live opens nothing, and Demo goes on
        row["terms"] = {"ref": p["ref"], "side": p["side"], "entry": p["entry"], "stop": p["first_stop"], "target": p["tp"], "deadline_ms": p["deadline"], "opened_ms": p["opened_ms"],
                        "units": fire.get("units", 1), "market": fire["market"], "busy30": fire["busy30"]}
    except Exception as error:  # noqa: BLE001
        L.log("RISK", "engine_terms_not_written", inst_id=inst, reason=f"{type(error).__name__}: {error}"[:200])
    return None


def coins_of(t, cache):
    """The coins group of the line behind a closed trade, from the list of its account: the position itself does not keep it. None when that list is gone."""
    try:
        line = cache["engine_accounts"][t["experiment_id"]][0]["policy"]["approved"]["lines"][t["engine"]["line"]]
        return line["scope"]["coins"] if (line["strategy"], line["settings_id"], line["exit"]) == (t["strategy"], t["round_settings_id"], t["exit_variant"]) else None
    except (KeyError, IndexError, TypeError):
        return None


def engine_trade(t, coins=None):
    """A closed Demo position as the row the next round learns from (engine/learning/trade_log.py)."""
    coins = t["engine"].get("coins", coins)
    own, sign, per = t["engine"], _sign(t), 10_000 / t["notional"]
    high, low = max(own["high"], t["exit"]), min(own["low"], t["exit"])
    best, worst = (high, low) if sign > 0 else (low, high)
    return {**{name: own[name] for name in ("level", "market", "busy30", "symbol", "expected_cost_bps", "features")}, "strategy": t["strategy"],
            **({"coins": coins, "received_ms": max(t["closed_ms"], t["processed_ms"])} if coins else {}),
            "settings_id": t["round_settings_id"], "exit": t["exit_variant"], "side": sign, "decision_ms": t["decision_ms"], "entry_ms": t["opened_ms"],
            "exit_ms": t["closed_ms"], "costs": {"fees_bps": -t["fees"] * per, "funding_bps": -t["funding"] * per}, "costs_said": "spread and slippage are inside the two prices",
            "exam": {"entry": own.get("exam_entry"), "costs_bps": own["expected_cost_bps"]}, "gross_bps": t["gross"] * per,
            "net_bps": t["net"] * per, "mfe_bps": sign * (best / t["entry"] - 1) * 10_000, "mae_bps": sign * (worst / t["entry"] - 1) * 10_000,
            "reason": t["why"], "source": "demo", "model_version": t["round_model_version"]}


def compass_opportunity(acct, manifest, m, c1, hours, extra, cutoff, at, vol, px, *,
                        eligible_for, cmom_rank, five, days, older):
    from engine.learning.compass_cmom import proven_side
    from engine.market.live_inputs import symbol
    from engine.strategies import compass_signals as entry
    from tools import live_copy

    inst = m["fut"]
    recipe = manifest["signal_recipe"]
    if recipe["entry_contract"] != entry.VERSION:
        raise ValueError("unknown Compass entry contract")
    actions = manifest["policy"]["actions"]
    names = {spec["strategy"] for spec in actions}
    closed = entry.minute_prefix(c1, cutoff, at, names, recipe["window"])
    side = proven_side(cmom_rank, symbol(inst), cutoff) if "cmom" in names and cutoff <= at < cutoff + MINUTE_MS else None
    cmom_side = LONG if side == 1 else SHORT if side == -1 else False if cmom_rank else None
    hits, missing = entry.signals(inst, closed, hours, days, five, extra, cutoff, at, names, recipe,
                                  volume=vol, cmom_side=cmom_side, **({"older": older} if older else {}))
    market, vectors, liquidity = entry.features(closed, extra, hits)
    opportunity = {"opportunity_id": f"okx:{inst}:{cutoff}", "decision_ms": at,
                   "market": {"available_ms": at, **market}, "signals": []}
    orders = {}
    for spec in actions:
        name = spec["strategy"]
        if name not in vectors:
            continue
        hit = hits[name]
        order = {"action": hit["action"], "score": hit["raw_score"]}
        allowed = (eligible_for(order) if eligible_for is not None else
                   eligible(acct, m, order, px, at) and len(acct["positions"]) < manifest["position_limit"])
        if "b277_plan" in hit:
            allowed = allowed and bool(hit["b277_plan"])
        if plan := hit.get("b277_plan"):
            direction = "long" if order["action"] == LONG else "short"
            stop, tp = live_copy.on_grid(direction, plan["stop"], plan["tp"], m.get("tick"))
            order["b277_plan"] = {**plan, "stop": stop, "tp": tp}
        if "plans" in hit:   # a plan per setting, each on the grid
            grid = {eid: live_copy.on_grid(direction, got["stop"], got["tp"], m.get("tick")) for eid, got in hit["plans"].items()}
            order["plans"] = {eid: {**hit["plans"][eid], "stop": stop, "tp": tp} for eid, (stop, tp) in grid.items()}
        order["exit"] = hit.get("exit")
        opportunity["signals"].append(entry.action_signal(spec, vectors[name], at, liquidity, recipe["cost_bps"], allowed, hit.get("plans")))
        orders[name, spec["settings_id"]] = order
    if not orders and (missing or hits):
        opportunity["signals"] = None
    return opportunity, orders


def round_opportunity(acct, manifest, m, c1, hours, extra, native, cutoff, at, vol, px, *,
                      eligible_for=None, cmom_rank=None, five=(), days=(), off=(), older=None):
    """off: strategies the owner switched off. They are not offered to the model at all, so nothing reads as a veto."""
    if any(spec["strategy"] in off for spec in manifest["policy"]["actions"]):
        manifest = {**manifest, "policy": {**manifest["policy"], "actions": [
            spec for spec in manifest["policy"]["actions"] if spec["strategy"] not in off]}}
    if manifest["signal_recipe"].get("entry_contract"):
        return compass_opportunity(acct, manifest, m, c1, hours, extra, cutoff, at, vol, px,
                                   eligible_for=eligible_for, cmom_rank=cmom_rank, five=five, days=days, older=older)

    from engine.learning.compass_cmom import proven_side
    from engine.learning.strategy_registry import NATIVE_EXIT, market_features
    from engine.market.live_inputs import symbol
    from tools import live_copy

    inst = m["fut"]
    opportunity = {"opportunity_id": f"okx:{inst}:{cutoff}", "decision_ms": at,
                   "market": {"available_ms": at, **{k: (extra or {}).get(k) for k in ("btc_30d_pct", "btc_wild")}},
                   "signals": None}
    recipe = manifest["signal_recipe"]
    try:
        closed = experiments.completed(c1, cutoff, MINUTE_MS, recipe["window"])
    except ValueError:
        return opportunity, {}
    if extra is None or any(type(b.get("available_ms")) is int and b["available_ms"] > at for b in closed):
        return opportunity, {}
    forecast = live_forecast(inst, cutoff)
    if not _forecast_observation(forecast, cutoff):
        forecast = None
    cfg = AnalystConfig(**recipe["analyst"])
    extra = {k: v for k, v in extra.items() if v is not None}
    # OKX swaps report contracts in vol and the base asset quantity in volCcy (base_volume).
    volume_bars = [{**b, "vol": float(b.get("base_volume", b["vol"]) or "nan")} for b in closed[-60:]]
    span, volume = market_features(volume_bars)
    signals, orders = [], {}
    opportunity["signals"] = signals
    hour = b275_strategies.HOUR
    closed_hours = [b for b in hours if b["ts"] + hour <= cutoff and str(b.get("confirm", "1")) == "1"
                    and not (type(b.get("available_ms")) is int and b["available_ms"] > at)]
    for spec in manifest["policy"]["actions"]:
        strategy, settings_id = spec["strategy"], spec["settings_id"]
        hourly = strategy in b275_strategies.NAMES
        if hourly and (cutoff % hour or not closed_hours or closed_hours[-1]["ts"] + hour != cutoff
                       or NATIVE_EXIT not in spec["allowed_exits"]):
            continue
        sig = native.get(strategy) or {}
        action, raw = sig.get("action"), sig.get("raw_score", sig.get("score"))
        if strategy == "cmom" and (not cutoff <= at < cutoff + MINUTE_MS
                                   or action not in (LONG, SHORT)
                                   or proven_side(cmom_rank, symbol(inst), cutoff) != (1 if action == LONG else -1)):
            continue
        if strategy in EXPERIMENT_STRATEGIES:
            probe = round_native_signal(inst, closed, strategy, vol, cfg, recipe["cost_bps"])
            if probe is None:
                continue
            action, raw, _score = probe
        if action not in (LONG, SHORT) or raw is None or raw - 0.01 * recipe["cost_bps"] < cfg.min_score:
            continue
        vector = assist.one_model_vector(closed, action, raw, extra, forecast)
        if vector is None:
            if strategy == "cmom":
                continue
            opportunity["signals"] = None
            return opportunity, {}
        inputs = {k: float(v) if math.isfinite(v) else None for k, v in zip(assist.ONE_MODEL_INPUTS, vector)}
        order = {"action": action, "score": raw}
        allowed = (eligible_for(order) if eligible_for is not None else
                   eligible(acct, m, order, px, at) and len(acct["positions"]) < manifest["position_limit"])
        if hourly:
            side = "long" if action == LONG else "short"
            plan = b275_strategies.plan(strategy, side, closed_hours)
            if plan:
                stop, tp = live_copy.on_grid(side, plan["stop"], plan["tp"], m.get("tick"))
                order["b277_plan"] = {**plan, "stop": stop, "tp": tp}
            allowed = allowed and bool(plan)
        order["exit"] = sig.get("exit")
        exits = [exit_id for exit_id in spec["allowed_exits"] if (exit_id == NATIVE_EXIT) == hourly]
        signals.append({"strategy": strategy, "settings_id": settings_id, "available_ms": at, "inputs": inputs,
                        "eligible": allowed, "cost_bps": dict.fromkeys(exits, recipe["cost_bps"]),
                        "range_bps": span if math.isfinite(span) else None,
                        "dollar_volume": volume if math.isfinite(volume) else None})
        orders[strategy, settings_id] = order
    return opportunity, orders


def round_target_signals(runtime, opportunity, orders, recipes, quote, cutoff, history_for):
    """Admit the alternate only when this touch and closed history prove equal protection."""
    from engine.decisions.round_decision import market_context
    from engine.learning import exit_evidence
    from engine.learning.exit_choice import round_exits

    if not quote or not {exit_evidence.CONTROL, exit_evidence.ALTERNATE} <= recipes.keys():
        return []
    snapshot, roster, _, _ = runtime
    _, regime = market_context(opportunity)
    cohort = exit_evidence.recipe_cohort(recipes)
    admitted = []
    for signal in opportunity["signals"] or ():
        key = signal["strategy"], signal["settings_id"]
        if not signal["eligible"] or exit_evidence.ALTERNATE not in round_exits(
                roster[key], regime, snapshot["exit_findings"], snapshot["cutoff_ms"], cohort):
            continue
        side = "long" if orders[key]["action"] == LONG else "short"
        try:
            bars = history_for(recipes[exit_evidence.ALTERNATE])
            round_target_plan(side, quote[2 if side == "long" else 1], cutoff, recipes, bars)
        except (OSError, ValueError, KeyError, TypeError, TargetCohortUnavailable):
            continue
        signal["exit_cohort"] = cohort
        admitted.append(signal)
    return admitted


def scan_round_accounts(L, lab, m, c1, hours, extra, native, cutoff, vol, px, cache, *,
                        cmom_rank=None, cmom_abstention=None, five=(), days=()):
    from engine.decisions.strategy_selector import demo_decision
    from engine.learning import exit_evidence

    opened, at = 0, now_ms()
    for acct in lab["accounts"]:
        found = cache.get("round_accounts", {}).get(acct.get("experiment_id"))
        if (not found or acct.get("blown") or acct.get("retiring") or cutoff < acct["since_ms"]
                or acct.get("round_last_cutoff", {}).get(m["fut"], 0) >= cutoff):
            continue
        manifest, runtime = found
        off = switched_off(cache, acct)
        try:
            opportunity, orders = round_opportunity(acct, manifest, m, c1, hours, extra, native, cutoff, at, vol, px,
                                                    cmom_rank=cmom_rank, five=five, days=days, off=off,
                                                    older=entry_history(cache, m["fut"], cache.get("inputs")))
            recipes = manifest["exit_recipes"]
            history = cache.setdefault("experiment_history", {})
            target_signals = round_target_signals(
                runtime, opportunity, orders, recipes, executable_quote(px, m["fut"], at), cutoff,
                lambda recipe: exit_history(m["fut"], cutoff, recipe, history))
            position = None
            row = demo_decision(runtime, opportunity)
            while choice := row["selected"]:
                strategy, settings_id, vid = (choice[k] for k in ("strategy", "settings_id", "exit_variant"))
                sig = orders[strategy, settings_id]
                try:
                    position = execute_experiment(L, acct, m, strategy, sig, vid, recipes[vid], cutoff, px,
                                                  history, round_manifest=manifest)
                except TargetCohortUnavailable:
                    for signal in target_signals:
                        signal.pop("exit_cohort", None)
                    if vid != exit_evidence.ALTERNATE or not target_signals:
                        raise
                    target_signals.clear()
                    row = demo_decision(runtime, opportunity)
                    continue
                if position is not None:
                    position.update(round_decision_id=row["decision_id"], round_model_version=row["model_version"],
                                    round_settings_id=settings_id, round_bar_cutoff_ms=cutoff, decision_ms=at)
                    from engine.decisions.round_decision import market_context

                    market_context_at_entry, regime = market_context(opportunity)
                    available = market_context_at_entry["available_ms"]
                    if (regime != "situation unknown" and type(available) is int
                            and available <= at and market_context_at_entry["btc_30d_pct"] is not None
                            and market_context_at_entry["btc_wild"] is not None):
                        position["round_exit_regime"] = {"name": regime, "available_ms": available}
                    if position.get("round_native_plan") is not None:
                        row["round_native_plan"] = position["round_native_plan"]
                    if position.get("round_exit_plan") is not None:
                        row["round_exit_plan"] = position["round_exit_plan"]
                    opened += 1
                break
            if any(strategy == "cmom" for strategy, _ in runtime[1]):
                if any(strategy == "cmom" for strategy, _ in orders):
                    row["cmom_rank"] = cmom_rank
                elif cmom_abstention or cmom_rank:
                    row["cmom_abstention"] = cmom_abstention or (
                        "outside the live CMOM decision minute" if at >= cutoff + MINUTE_MS
                        else "no eligible CMOM signal for this market in the proven weekly rank")
            if left := sorted({s for s, _ in runtime[1]} & off):
                row["owner_off"] = left   # not offered: the owner's switch, never the model or a risk rule
            row.update(policy_hash=manifest["policy_hash"], inst=m["fut"], bar_cutoff_ms=cutoff, observed_ms=now_ms(),
                       fill="paper" if position is not None else "unfilled" if row["selected"] else "skip")
            cache.setdefault("round_decisions", {}).setdefault(manifest["account_id"], []).append(row)
            acct.setdefault("round_last_cutoff", {})[m["fut"]] = cutoff
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            L.log("RISK", "paper_round_decision_wait", account=acct["name"], inst_id=m["fut"], reason=type(error).__name__)
    return opened


def record_round_position_path(L, lab, inst, bars, cutoff, px, runs, models, observed):
    """Record confirmed minutes and quote-only hypothetical close prices."""
    if not bars or bars[-1]["ts"] + MINUTE_MS != cutoff:
        return
    bar = bars[-1]
    if str(bar.get("confirm")) != "1" or not cutoff <= observed < cutoff + MINUTE_MS:
        return
    quote = executable_quote(px, inst, observed)
    stamp = getattr(px, "touches", {}).get(inst, 0)
    for account in lab["accounts"]:
        found = runs.get(account.get("experiment_id"))
        if not found or not found[0]["signal_recipe"].get("entry_contract"):
            continue
        for position in account["positions"]:
            if position["inst"] != inst or not position.get("round_decision_id") or bar["ts"] < position["opened_ms"]:
                continue
            path = position.setdefault("round_position_path", {"schema": 1, "bars": [], "touches": []})
            if path["bars"] and path["bars"][-1]["ts"] >= bar["ts"]:
                continue
            path["bars"].append({**{key: bar[key] for key in ("ts", "o", "h", "l", "c")},
                                 "available_ms": observed, "confirm": "1"})
            if quote is not None and cutoff <= stamp <= observed:
                price = quote[1 if position["side"] == "long" else 2]
                cost = (position["fee_in"] + price / position["entry"] * position["fee_out"]) * 10_000
                path["touches"].append({"basis": "hypothetical_quote", "ts": observed, "price": price, "cost_bps": cost,
                                         "bar_cutoff_ms": cutoff, "quote_ms": stamp, "bid": quote[1], "ask": quote[2],
                                         "fee_in": position["fee_in"], "fee_out": position["fee_out"]})
                if model := models.get(found[0]["policy_hash"]):
                    from engine.learning.compass_position import observations, propose

                    shadow = found[0]["position_shadow"]
                    prefix = {"position_id": position["round_decision_id"], "source": "demo",
                              "opened_ms": position["opened_ms"], "entry_px": position["entry"],
                              "side": position["side"], "as_of_ms": observed, "bars": path["bars"]}
                    try:
                        feature = None
                        for feature in observations(prefix):
                            pass
                        if feature and feature["decision_ms"] == observed:
                            proposal = propose(model, feature, position)
                            path["touches"][-1]["shadow"] = {**proposal, "version": shadow["version"]}
                    except (ValueError, KeyError, TypeError, RuntimeError) as error:
                        L.log("RISK", "paper_round_position_shadow_wait", inst_id=inst,
                              reason=type(error).__name__)


def fill_round_cross(acct, position, px, now):
    check = position.get("round_cross_check") or {}
    trigger = check.get("trigger_ms")
    if trigger is None:
        return None
    inst = position["inst"]
    quote = executable_quote(px, inst, now)
    if quote is None or px.touches[inst] < check["observed_ms"]:
        return None
    fill = quote[1 if position["side"] == "long" else 2]
    return close(acct, position, fill, "ema_cross", now, trigger_ms=trigger,
                 processed_ms=now, exit_source="opposite_signal_quote_v1")


def round_cross_exits(lab, inst, c1, c5, cutoff, *, px, runs=None, L=None):
    """Deliver confirmed crosses for held round EMA positions at executable paper quotes."""
    from engine.decisions.compass_live import check_held_cross
    from engine.learning import compass_exit_capture as capture

    observed = now_ms()
    for acct in lab["accounts"]:
        if not acct.get("round_id"):
            continue
        found = (runs or {}).get(acct.get("experiment_id"))
        versioned = bool(found and found[0]["signal_recipe"].get("entry_contract"))
        native_closes = []
        for p in list(acct["positions"]):
            strategy = p["strategy"]
            if strategy not in ("ema", "ema5") or p["inst"] != inst:
                continue
            cursor = p.get("round_cross_check") or {}
            checked = cursor.get("checked_ms", 0)
            if cursor.get("trigger_ms") is None:
                through, trigger = check_held_cross(p, strategy, c1 if strategy == "ema" else c5,
                                                    cutoff, observed, versioned=versioned, checked=checked)
                if through != checked:
                    p["round_cross_check"] = {"checked_ms": through, "trigger_ms": trigger,
                                              "observed_ms": observed}
            if trade := fill_round_cross(acct, p, px, now_ms()):
                lab.setdefault("round_native_closes", []).append(trade)
                native_closes.append(trade)
        if versioned and acct.get(capture.STATE):
            try:
                for trade in native_closes:
                    capture.record_control(acct, trade)
                    capture.execute_pending_ema(acct, trade["ref"], px, trade["fill_ms"],
                                                executable_quote, control=trade)
                capture.scan_ema(acct, inst, c1, c5, cutoff, observed, px, executable_quote)
            except (OSError, ValueError, KeyError, TypeError) as error:
                capture.invalidate(acct)
                if L is not None:
                    L.log("RISK", "paper_round_exit_capture_wait", inst_id=inst, account=acct["name"],
                          reason=type(error).__name__)


def capture_markets(lab):
    """Quote and candle subscriptions for evidence outside the entry universe."""
    from engine.learning import compass_exit_capture as capture

    listed = {m["fut"] for m in lab["markets"]}
    observed = {inst for account in lab["accounts"] for inst in capture.active_instruments(account)}
    return [{"coin": inst.split("-")[0], "fut": inst, "spot": None}
            for inst in sorted(observed - listed)]


def scan_capture(L, lab, px, now, cutoff, cache):
    from engine.learning import compass_exit_capture as capture

    markets = capture_markets(lab)
    inputs = cache.get("inputs")
    evidence = cache.setdefault("capture_bars", {})
    live = {m["fut"] for m in markets}
    for inst in evidence.keys() - live:
        del evidence[inst]
    for market in markets:
        inst = market["fut"]
        accounts = [a for a in lab["accounts"] if inst in capture.active_instruments(a)]
        bars = evidence.setdefault(inst, {"hours": {}})
        try:
            ema = {entry["strategy"] for a in accounts for entry in capture.tracked_ema(a, inst)}
            if ema:
                c1 = candles(inst, "1m", 300) if "ema" in ema else ()
                c5 = ema5_bars(market, cutoff, bars, lab, needed=True) if "ema5" in ema else ()
                observed = now_ms()
                for account in accounts:
                    try:
                        capture.scan_ema(account, inst, c1, c5, cutoff, observed, px, executable_quote)
                    except OSError as error:
                        for path in account.get(capture.STATE, {}).values():
                            if path["entry"]["inst"] == inst:
                                path["invalid"] = True
                        L.log("RISK", "paper_round_exit_capture_wait", inst_id=inst, account=account["name"],
                              reason=type(error).__name__)
            boundary = cutoff // 3_600_000 * 3_600_000
            if bars.get("acted") != boundary and any(
                path["entry"]["inst"] == inst and capture.hour_pending(path)
                for a in accounts for path in a.get(capture.STATE, {}).values()
            ):
                rows = larger_bars(market, cutoff, bars, now)[1]
                hours = [b for b in rows["1H"] if b["ts"] + 3_600_000 <= cutoff
                         and str(b.get("confirm", "1")) == "1"]
                if hours and hours[-1]["ts"] + 3_600_000 == boundary:
                    days = [b for b in rows.get("1D", ()) if b["ts"] + DAY_MS <= cutoff]
                    extra = inputs.extra(inst, cutoff) if inputs is not None else None
                    capture.observe_hour(accounts, inst, hours=hours, days=days, extra=extra,
                                         cutoff_ms=cutoff, observed_ms=now_ms(), native_processed_ms=now)
                    bars["acted"] = boundary
        except (OSError, ValueError, TypeError, KeyError) as error:
            L.log("RISK", "paper_round_exit_capture_wait", inst_id=inst, reason=type(error).__name__)


def scan(L, lab, px, now, cache):
    """Once a minute: read every strategy's signal on every market, let the accounts that want it take it. Returns
    the number of positions opened and limit orders rested."""
    sid, found, opened = str(now), 0, 0
    cutoff = now // 60_000 * 60_000   # this pass's minute; a candle that closes during the pass waits for the next
    from tools import live_copy
    refresh_switches(L, lab, cache)

    retained = live_copy.retained_references(ROOT).values()
    references = {a["name"]: cfg for a in lab["accounts"] for cfg in retained if live_copy.reference_active(a, cfg)}
    frames = cache["b406_frames"] = {}
    cache["selector_refs"] = {}   # this minute's selector and experiment trades, for an approved account
    inputs, futs = cache.get("inputs"), [m["fut"] for m in lab["markets"]]
    if inputs is not None:   # one input snapshot for the whole pass and Binance's accel volume, as Live
        inputs.freeze(cutoff, futs + [m["fut"] for m in capture_markets(lab)])
    volumes_at = getattr(inputs, "decision_volumes", None)
    vols = (volumes_at(futs, cutoff) if volumes_at is not None
            else inputs.minute_volumes(futs) if inputs is not None else None)
    cache["accel_vols"] = vols   # the experiment lab's accel reads the same Binance volume
    if any(a.get("policy") for a in lab["accounts"]):
        path = ROOT / "models" / adaptive_exit.POLICY
        try:
            raw = path.read_bytes()
        except OSError:
            raw = b""
        digest = hashlib.sha256(raw).hexdigest()[:16]
        if cache.get("adaptive_hash") != digest:
            cache["adaptive_hash"] = digest
            cache["adaptive_policy"] = adaptive_exit.load_policy(ROOT)
    experimental, selector_signals, healthy, market_rows = [], [], False, []
    if cache.get("account_models_ms") != now:
        refresh_account_models(L, lab, now, cache)
    if "model_selectors" in cache:
        cache["model_selectors"] = refresh_model_selectors(L, lab, now, cache["model_selectors"])
    selector_ready = ((cache.get("model_selectors") or {}).get("bundle") is not None
                      or any(a.get("replacement_policy") and not a.get("replacement_disabled") and not a.get("replacement_waiting")
                             for a in lab["accounts"]))
    lead = lab["markets"][0]["fut"]
    if lead in px:
        L.log("SCOUT", "snapshot", ref=sid, inst_id=lead, mark_px=px[lead][0], bid_px=px[lead][1], ask_px=px[lead][2])
    L.log("SCOUT", "scan_complete", ref=sid, scanned=len(lab["markets"]))
    entry_names = {s for a in lab["accounts"] if model_entry_account(a) for s in played(a)}
    extended = entry_names.intersection(model_entries.NAMES)
    active_rounds = cache.get("round_accounts", {})

    round_names = {a["strategy"] for manifest, _ in active_rounds.values() for a in manifest["policy"]["actions"]}
    compass_names = {a["strategy"] for manifest, _ in active_rounds.values() if manifest["signal_recipe"].get("entry_contract")
                     for a in manifest["policy"]["actions"]}
    round_extended = round_names.intersection(model_entries.NAMES)
    large_prefix = "channel_breakout" in extended or "channel_breakout" in round_extended
    minute_count = 300 if "ema" in compass_names else 250 if large_prefix else 100

    def scan_market(m):
        try:
            raw_c1 = candles(m["fut"], "1m", minute_count)
            hours = larger_bars(m, cutoff, cache, now)
            five = ema5_bars(m, cutoff, cache, lab, needed="ema5" in round_names)
            return m, raw_c1, hours, five, None
        except Exception as error:  # noqa: BLE001  one market's read cannot interrupt others
            return m, (), None, (), type(error).__name__

    def prepare(rows):
        nonlocal healthy
        span = {**BAR_MS, "1D": 86_400_000}
        for m, raw_c1, hours, five, error in rows:
            if error is not None:
                L.candidate(sid, m["fut"], "all", NO_TRADE, None, f"no candles from OKX ({error})", False)
                if active_rounds:
                    scan_round_accounts(L, lab, m, (), (), None, {}, cutoff, None, px, cache)
                continue
            c1 = [b for b in raw_c1 if b["ts"] + MINUTE_MS <= cutoff]
            forming = next((b for b in raw_c1 if b["ts"] == cutoff), None)
            next_open = float(forming["o"]) if forming and forming.get("o") else None
            available = bool(c1) and now - c1[-1]["ts"] < 180_000
            fresh = available and c1[-1]["ts"] != cache["seen"].get(m["coin"])
            healthy = healthy or available
            if c1:
                cache["seen"][m["coin"]] = c1[-1]["ts"]
            if fresh:
                experimental.append((m, c1[-100:]))
            bars = {bar: [b for b in cs if b["ts"] + span.get(bar, BAR_MS["1H"]) <= cutoff]
                    for bar, cs in hours[1].items()}
            bars["5m"] = five
            extra = inputs.extra(m["fut"], c1[-1]["ts"] + MINUTE_MS) if inputs is not None and c1 else None
            vol = None if vols is None else vols.get(m["fut"]) or {}
            scanned = _read(m["fut"], c1[-100:], bars, now, vol, extra)
            if fresh and selector_ready:
                selector_signals.extend(selector_offers(L, m, c1[-100:], scanned, cutoff, inputs, vol))
            market_rows.append((m, c1, bars, extra, scanned, fresh, next_open))

    if candles is _REAL[1] and len(futs) > 1:
        with ThreadPoolExecutor(max_workers=8) as pool:
            prepare(pool.map(scan_market, lab["markets"]))
    else:
        prepare(map(scan_market, lab["markets"]))

    own_hours(lab, cache, inputs)
    sides = model_cmom_sides(lab, cache, cutoff) if "cmom" in extended else {}
    cmom_rank = cmom_abstention = None
    if "cmom" in round_extended:
        from engine.learning.compass_cmom import demo_rank
        from engine.market.live_inputs import symbol

        cmom_rank, cmom_abstention = demo_rank(ROOT, cutoff, now_ms())

    cache["after_quote_entries"] = []
    try:
        opened += scan_experiments(L, lab, experimental, px, now, cache)
        opened += scan_model_selectors(L, lab, selector_signals, px, now, cache)
        opened += scan_replacements(L, lab, selector_signals, px, now, cache)
    finally:
        deferred = cache.pop("after_quote_entries")

    if inputs is not None and any(a.get("b406_bundle") or a.get("model") for a in lab["accounts"]):
        from engine.market.input_registry import position_snapshot, write_freshness
        measurements = [position_snapshot(extra, live_forecast(m["fut"], cutoff), cutoff, bars[-1]["c"])
                        for m, bars, _, extra, _, fresh, _ in market_rows if fresh]
        write_freshness(OUT / "b406_inputs.json", cutoff, measurements)

    for m, c1, bars, extra, scanned, fresh, next_open in market_rows:
        frame = None
        if (references and fresh and c1[-1]["ts"] == cutoff - MINUTE_MS
                and str(c1[-1].get("confirm", "1")) == "1"):
            frame = live_copy.reference_frame(m["fut"], cutoff, c1[-1],
                                              {name: {"binding": live_copy.binding(cfg), "timing": {}, "entry": None}
                                               for name, cfg in references.items()})
            for name, ref in frame["accounts"].items():   # Live replays exactly this decision
                if made := cache["selector_refs"].get((name, m["fut"])):
                    record = live_copy.reference_record(frame, ref["binding"], "trade", made["inputs"])
                    ref["entry"] = {**record, "candidate": {**made["candidate"], "signal_id": record["id"]}}
                    if (held := made.get("position")) is not None:   # a later non-price close reaches Live
                        held["replay_episode"] = live_copy.episode(ref["binding"], m["fut"], held["side"], cutoff)
        if fresh:
            try:
                selector_observations.observe_forward(lab, m["fut"], c1, now_ms(), OUT)
                selector_observations.observe_excursion(lab, m["fut"], c1, now_ms(), OUT)
            except OSError as error:
                L.log("RISK", "paper_selector_observation_wait", inst_id=m["fut"], reason=type(error).__name__)
        words = None
        # act once per hour, and only once OKX has confirmed the hour that just ended.
        hour_id = cutoff // 3_600_000
        closed_hours = [b for b in (bars.get("1H") or []) if str(b.get("confirm", "1")) == "1"]
        just_ended = hour_id * 3_600_000 - 3_600_000
        acted = cache.setdefault("b275_acted", {})
        hour_ready = (fresh and bool(closed_hours) and int(closed_hours[-1]["ts"]) == just_ended
                      and acted.get(m["coin"]) != hour_id)
        if hour_ready:
            acted[m["coin"]] = hour_id
            days = bars.get("1D") or []
            from engine.learning import compass_exit_capture as capture

            try:
                capture.observe_hour(lab["accounts"], m["fut"], hours=closed_hours, days=days, extra=extra,
                                     cutoff_ms=cutoff, observed_ms=now_ms(), native_processed_ms=now)
            except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as error:
                for acct in lab["accounts"]:
                    capture.invalidate(acct)
                L.log("RISK", "paper_round_hour_exit_capture_wait", inst_id=m["fut"], reason=type(error).__name__)
        own_waits = cache.setdefault("own_exit_waits", {})   # {coin: the hour one of its positions still waits for}
        if hour_ready or fresh and own_waits.get(m["coin"]) == hour_id:
            from engine.learning import compass_exit_capture as capture

            prior_closes = len(lab.get("round_native_closes", ()))
            waits = _b277_hour_exits(L, lab, m, closed_hours, bars.get("1D") or [], extra, now, inputs, None if hour_ready else c1[-1])
            own_waits[m["coin"]] = hour_id if waits else None
            if hourly_closes := lab.get("round_native_closes", ())[prior_closes:]:
                accounts = {acct["name"]: acct for acct in lab["accounts"] if acct.get(capture.STATE)}
                for trade in hourly_closes:
                    if acct := accounts.get(trade["account"]):
                        try:
                            capture.record_control(acct, trade)
                        except (ValueError, KeyError, TypeError) as error:
                            capture.invalidate(acct)
                            L.log("RISK", "paper_round_hour_exit_capture_wait",
                                  inst_id=m["fut"], reason=type(error).__name__)
        if fresh:
            b406_exits(L, lab, m, c1, extra, px, cutoff, now, cache, frame)
        wanted = extended | round_extended
        entries = model_entries.latest(c1, closed_hours, cutoff, wanted, sides.get(m["coin"])) if wanted and fresh else {}
        if active_rounds:
            keep_history(cache, m["fut"], compass_names, cutoff, c1, closed_hours, inputs)
            if fresh:
                cross_at = now_ms()
                record_round_position_path(L, lab, m["fut"], c1, cutoff, px, active_rounds,
                                           cache.get("round_position_models", {}), cross_at)
            round_cross_exits(lab, m["fut"], c1, bars["5m"], cutoff, px=px, runs=active_rounds, L=L)
            round_entries = {name: sig for name, sig in {**scanned, **entries}.items() if name != "cmom"}
            if fresh and cmom_rank is not None:
                side = cmom_rank["sides"].get(symbol(m["fut"]))
                if side in (1, -1):
                    round_entries.update(model_entries.latest(c1, closed_hours, cutoff, ("cmom",),
                                                              LONG if side == 1 else SHORT))
            opened += scan_round_accounts(L, lab, m, c1, closed_hours, extra, round_entries, cutoff,
                                          None if vols is None else vols.get(m["fut"]) or {}, px, cache,
                                          cmom_rank=cmom_rank, cmom_abstention=cmom_abstention,
                                          five=bars["5m"], days=bars.get("1D", ()))
        decisions = [(name, sig, False) for name, sig in scanned.items()]
        decisions.extend((name, sig, True) for name, sig in entries.items() if name in extended)
        c1 = c1[-100:]   # the longer prefix is only for the channel signal
        for strategy, sig, model_signal in decisions:
            trade = fresh and opposite_exit.signal_counts(sig["action"], "exit" in sig, c1[-1]["ts"], now)   # B309 fix
            plan = None
            if strategy in b275_strategies.NAMES:
                if not hour_ready:
                    trade = False
                else:
                    side = "long" if sig["action"] == LONG else "short"
                    plan = b275_strategies.plan(strategy, side, closed_hours)
                    trade = trade and plan is not None
                    if plan is not None:   # on the tick grid Live's order needs, toward the entry (Live does the same)
                        plan["stop"], plan["tp"] = live_copy.on_grid(side, plan["stop"], plan["tp"], m.get("tick"))
            signal_ref = f"{sid}-model" if model_signal and strategy in scanned else sid
            if signal_ref == sid:
                L.candidate(sid, m["fut"], strategy, sig["action"], sig.get("score"), sig.get("reason", ""), trade)
            else:
                L.log("SCANNER", "model_candidate", ref=signal_ref, scan_id=sid, inst_id=m["fut"],
                      strategy=strategy, action=sig["action"], score=sig.get("score"),
                      reason=sig.get("reason", ""), qualified=trade)
            if trade:
                for a in lab["accounts"]:
                    if not a.get("opposite") or a.get("strategy") != strategy:
                        continue
                    if strategy in extended and model_entry_account(a) != model_signal:
                        continue
                    for p in list(a["positions"]):
                        if p["coin"] != m["coin"]:
                            continue
                        if not opposite_exit.closes_now(p["opened_ms"], p["side"], sig["action"], now):   # Live asks the same
                            continue
                        # Training closes at the opposite signal's open (the next minute's open).
                        fill = sig.get("cross_close") or sig.get("open", next_open)   # ema5 at the cross bar's close
                        if fill is None:
                            continue
                        closed = close(a, p, fill, OPPOSITE, now, trigger_ms=now, processed_ms=now,
                                       exit_source="opposite_signal")
                        L.log("EXECUTOR", "position_closed", ref=p.get("ref"), inst_id=p["inst"],
                              reason=f"{a['name']}: opposite signal")
                        lab.setdefault("b283_closed", []).append(closed)
            if not trade:
                continue
            found += 1
            if not model_signal and (seen := cache.get("twin_signals")) is not None:   # what the controls' twins may close on
                seen.append({"inst": m["fut"], "strategy": strategy, "side": "long" if sig["action"] == LONG else "short",
                             "ts": now, "sig": sig})
            if plan is not None:
                sig = {**sig, "b277_plan": plan}
            sig = {**sig, "row": keep_row(signal_ref, m["fut"], strategy, sig, c1, cache.get("model"), cache.get("inputs"),
                                          db=cache.get("db"), decision_ms=now)}
            takers = []
            for a in lab["accounts"]:
                if strategy in extended and model_entry_account(a) != model_signal:
                    continue
                follows = ((strategy,) if strategy in (*b275_strategies.NAMES, *REPLAY_ONLY, "channel_breakout", "cmom")   # smart and switch
                           else (strategy, "smart", "switch"))                                # keep what they saw
                if (not a.get("experiment_id") and not a.get("twin_of") and not a.get("model_fault")
                        and (a["strategy"] in follows or strategy in a.get("strategies", ())) and a["name"] != CMOM_ACCOUNT and exit_for(a, sig)):
                    if strategy in switched_off(cache, a):
                        inactivity.note(a, now, "cap")   # Capacity limits do not count as a lack of signals.
                        continue
                    ok = eligible(a, m, sig, px, now)
                    inactivity.note(a, now, "sig" if ok else "cap")   # a genuine signal reached it, or its caps kept it out
                    if ok:
                        takers.append(a)
                    elif (why := full(a, "long" if sig["action"] == LONG else "short")) and cache.setdefault("limit_said", {}).get(a["name"]) != why:
                        cache["limit_said"][a["name"]] = why   # once per change, not once per signal
                        L.log("RISK", "veto", ref=signal_ref, inst_id=m["fut"], reason=f"{a['name']}: {why}")
            if not takers:
                continue
            words = words or situation(m, cache["crowd"], now)   # asked on the spot, once per market and minute
            key = f"{strategy}|{'long' if sig['action'] == LONG else 'short'}|{words[0]}|{words[1]}"
            L.log("ANALYST", "signal", ref=signal_ref, inst_id=m["fut"], action=sig["action"], score=sig.get("score"), strategy=strategy,
                  reason=f"{strategy}: {sig.get('reason', '')} · {words[2]}")
            took, judged, learned_plans = [], [None], {}
            for a in takers:
                why, line, milk = account_decision(L, a, strategy, sig, m, c1, lab, px, now, cache, judged, key)
                if line:
                    fault = why.startswith(("the model failed", "no frozen adaptive", "too few minutes",
                                            "Missing or stale", "BTC's trend over 30 days is not known"))
                    inactivity.note(a, now, "fault" if fault else "veto")
                    if fault:
                        L.log("RISK", "paper_account_fault", ref=sid, inst_id=m["fut"], account=a["name"], reason=line)
                    else:
                        L.log("RISK", "veto", ref=sid, inst_id=m["fut"], reason=line)
                    continue
                inactivity.note(a, now, "approval")
                if a.get("wait_ms"):   # this account rests a limit order; it holds a position only once that fills
                    rest_order(L, a, m, strategy, {**sig, "exit": exit_for(a, sig)}, key, px, now)
                    inactivity.note(a, now, "rest")
                    opened += 1
                    continue
                learned = isinstance(milk, dict) and milk.get("schema") == "b406-exit"
                entry_only = isinstance(milk, dict) and milk.get("schema") == "b407-entry"
                opening = {**sig, "exit": exit_for(a, sig)}
                if learned or entry_only:
                    opening.update(exit=milk, b277_plan=None)
                if learned:
                    opening["b406_trade"] = milk["b406_trade"]
                took.append((a, open_position(a, m, strategy, opening, key, px, now, ref=signal_ref)))
                if learned:
                    stats = a.setdefault("b406_stats", {})
                    stats["positions"] = stats.get("positions", 0) + 1
                    learned_plans[a["name"]] = milk
                elif isinstance(milk, dict) and milk.get("schema") == "b406-observe":
                    took[-1][1]["b406_trade"] = milk["b406_trade"]
                elif milk and not entry_only:
                    took[-1][1]["milk"] = milk
                if a.get("policy") or a.get("exit_variant"):
                    try:
                        if a.get("policy"):
                            stamp_adaptive(took[-1][1], m["fut"], cutoff, extra, cache.get("adaptive_policy"),
                                           cache.setdefault("exit_bars", {}))
                        else:   # the auto_bodem twins
                            stamp_variant(took[-1][1], m["fut"], cutoff, a["exit_variant"], cache.setdefault("exit_bars", {}))
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        a["positions"].remove(took[-1][1])
                        took.pop()
                        L.log("RISK", "veto", ref=sid, inst_id=m["fut"], reason=f"{a['name']} left the fill — {error}")
            if took:
                L.log("RISK", "approve", ref=sid, inst_id=m["fut"], reason="taken by " + ", ".join(a["name"] for a, _p in took))
            for a, p in took:
                reference = frame["accounts"].get(a["name"]) if frame else None
                exit_at = learned_plans.get(a["name"])
                if reference is not None and exit_at and (trade := p.get("b406_trade")) and trade["decision_ms"] == cutoff:
                    record = live_copy.reference_record(
                        frame, reference["binding"], "trade",
                        {"features": trade["features"], "market": trade["entry_inputs"], "side": p["side"],
                         "plan": {k: v for k, v in exit_at.items() if k != "b406_trade"}})
                    trade["parity_id"] = record["id"]
                    reference["entry"] = {**record, "candidate": {
                        "signal_id": record["id"], "inst_id": p["inst"], "side": p["side"], "action": "trade",
                        "score": sig.get("score"), "raw_score": sig.get("raw_score"), "strategy": strategy,
                        "decision_ms": cutoff, "exit_at": exit_at}}
                elif reference is not None and references[a["name"]]["bundle_account"].get("replay"):
                    try:   # a malformed trade never stops Demo's scan: Live then holds this minute
                        made = replay_trade(p, a, cutoff, sig.get("score"), sig.get("raw_score"))
                        record = live_copy.reference_record(frame, reference["binding"], "trade", made["inputs"])
                        reference["entry"] = {**record, "candidate": {**made["candidate"], "signal_id": record["id"]}}
                        p["replay_episode"] = live_copy.episode(reference["binding"], p["inst"], p["side"], cutoff)
                    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
                        L.log("RISK", "b413_reference_wait", inst_id=p["inst"], account=a["name"],
                              reason=f"{type(error).__name__}: {error}"[:200])
                oid = f"paper-{now}-{a['name'].replace(' ', '-')}-{m['coin']}"
                L.log("EXECUTOR", "order_placed", ref=oid, ord_id=oid, cl_ord_id=None, inst_id=p["inst"],
                      reason=f"{a['name']}: paper {p['side']}, nothing sent to OKX")
                L.log("EXECUTOR", "fill_filled", ref=oid, inst_id=p["inst"], state="filled", acc_fill_sz=round(p["qty"], 8), avg_px=p["entry"])
                print(f"{time.strftime('%H:%M:%S')}  {a['name']}: {p['side'].upper()} {p['inst']} op {p['entry']:,.6g}")
            opened += len(took)
        if frame:
            for ref in frame["accounts"].values():
                if ref["entry"] is None:
                    ref["entry"] = live_copy.reference_record(frame, ref["binding"], "hold", {})
            frames[m["fut"]] = frame
    for a in lab["accounts"]:   # one scanned minute for every account still trading: healthy, or without fresh data
        if not a.get("blown") and not a.get("retiring"):
            inactivity.note(a, now, "obs" if healthy else "stale")
            if healthy and not a.get("experiment_id") and (a.get("exit_variant") or a.get("policy")):
                inactivity.note(a, now, "fill_obs")
    opened += cmom_step(L, lab, px, now, cache)   # after every market's day candles of this pass
    L.scan_done(sid, len(lab["markets"]), found)
    if not found:
        L.log("RUNNER", "cycle", stage="scan", scan_id=sid, qualified=0)
    for write in deferred:
        write()
    scan_capture(L, lab, px, now, cutoff, cache)
    fetch_history(cache)
    return opened


def b406_publish_reference(L, frames, published):
    from engine.learning import learned_loop
    from tools.live_copy import MINUTE_MS, REFERENCE_FILE

    cutoff = next(iter(frames.values()))["cutoff_ms"]
    if not cutoff <= published < cutoff + MINUTE_MS:
        return
    learned_loop.write(OUT / REFERENCE_FILE, {"cutoff_ms": cutoff, "published_ms": published, "frames": frames})
    for frame in frames.values():
        for ref in frame["accounts"].values():
            records = ([ref["entry"]] if ref["entry"] else []) + list(ref["timing"].values())
            for record in records:
                L.log("RISK", "b406_parity", environment="demo", **{k: v for k, v in record.items()
                                                                   if k != "candidate"})


def load_books(registry, now, fresh=False):
    books = OUT / "lab.json"
    mended = []
    lab, saved_ms, pending = paper_book.load(books, lambda book: mended.extend(engine_mend(book, now)))   # one damaged engine holding never stops the start
    if lab is None:
        history = ("board.json", "trades.jsonl", "experiment_trades.jsonl", compass_journal.DB_NAME, "signal_rows.jsonl",
                   "experiment_signals.jsonl", "logs", "archive", "frozen", "lab.tmp")
        if registry.events or any((OUT / name).exists() for name in history) or any(OUT.glob("lab.json.*.new")):
            raise RuntimeError("paper lab books are missing while history exists")
        lab = {"start_ms": now, "markets": pick_markets(), "accounts": [], "learn": {}, "peak": 0.0}
    elif fresh:
        raise RuntimeError("paper lab already has books; resume without --fresh")
    lab["engine_mended"] = mended + engine_mend(lab, now)   # before anything reads a saved position
    registry.recover(now)
    lab.setdefault("facts_since_ms", now)
    # Training's coins
    held = {x["coin"] for a in lab["accounts"] for x in [*a.get("positions", []), *a.get("orders", [])]}
    lab["markets"], lab["coins_left_out"] = demo_markets(lab["markets"], held)
    # Live copies the Demo market list, so the Live-market view covers every trade in the account.
    LIVE_COINS.clear()
    LIVE_COINS.update(m["coin"] for m in lab["markets"])
    changed, lab["live_coins"] = lab.get("live_coins") != sorted(LIVE_COINS), sorted(LIVE_COINS)
    for a in lab["accounts"]:
        if changed or "live_coins" not in a:
            a["live_coins"] = {"trades": a.get("trades", 0), "wins": a.get("wins", 0), "net": a.get("realized", 0.0)}
    known = {x["name"]: x for x in lab["accounts"]}
    saved_ms = now if saved_ms is None else saved_ms
    for template in new_accounts():
        name = template["name"]
        loaded = known.get(name)
        if loaded is None:
            if places.free(ROOT, known.values(), template):
                known[name] = {**template, "since_ms": now}
        else:
            loaded.setdefault("bar", template["bar"])
            if template.get("selector_model"):   # a saved selector account loses its old Demo-only marker
                loaded.pop("demo_only", None)
                loaded.pop("live_eligible", None)
    lab["accounts"] = []
    for acct in known.values():
        record = registry.latest.get(experiments.account_id(acct), {})
        if record.get("status") == "retired":
            continue
        if acct.get("replacement_policy"):
            origin = registry.latest.get(acct.get("replacement_origin"), {})
            acct["replacement_waiting"] = origin.get("status") == "active"
            acct["replacement_disabled"] = (record.get("kind") != "model_replacement"
                                             or acct["replacement_policy"] != record.get("replacement_policy"))
        if acct.get("experiment_id") and not acct.get("three_level") and not acct.get("round_id"):
            if record.get("status") == "queued":  # account book committed before the admission event
                record = registry.record(record, "active", acct["since_ms"], "passed smoke checks",
                                         started_ms=acct["since_ms"], policy=acct["experiment"],
                                         **({"pair_start_ms": acct["pair_start_ms"]} if "pair_start_ms" in acct else {}))
            elif record.get("status") != "active":
                raise RuntimeError("paper experiment is missing its registry record")
        if acct.get("challenger") and not acct.get("model_artifact_sha256"):
            try:
                acct.update(freeze_model_account(acct))
            except (OSError, ValueError, LookupError):
                acct["model_fault"] = MODEL_ARTIFACT_CHANGED
        acct.setdefault("bar", "1H" if acct["strategy"] in ("breakout", "accel") else None)
        acct.setdefault("since_ms", lab["start_ms"])
        replacement_pending = record.get("replacement_request") and str(record.get("retire_reason", "")).startswith(INACTIVE)
        successor = registry.latest.get(record.get("replacement_successor"), {})
        successor_started = (successor.get("status") == "active" and successor.get("name") in known
                             and successor.get("replacement_origin") == experiments.account_id(acct))
        acct["retiring"] = bool(record.get("retirement_pending")
                                and (not replacement_pending or successor_started and idle_replacements_enabled()))
        from engine.learning.learned_loop import retire_removed
        retire_removed(acct)   # removed-model accounts take no new trades; open positions are not closed here
        if record.get("earlier"):
            acct["earlier"] = record["earlier"]   # its retired generations' result, for every Live offer and rank
        for position in acct["positions"]:
            position.setdefault("checked_ms", saved_ms)
        lab["accounts"].append(acct)
    present = {experiments.account_id(acct) for acct in lab["accounts"]}
    if any(r["status"] == "active" and r["id"] not in present for r in registry.latest.values()):
        raise RuntimeError("active paper experiment is missing its account book")
    paper_book.save(books, lab, pending=pending)
    for acct in lab["accounts"]:
        if not acct.get("round_id"):
            registry.register(acct, now)
    return lab


def retry_model_admission(L, lab, registry, now, cache):
    if (now < cache.get("model_admission_retry_ms", 0)
            or not (any(" sits out: " in why for why in SAT_OUT) or (ROOT / places.ASKED).exists()
                    or cache.get("champion") != places.champion(ROOT))):
        return
    cache["champion"] = places.champion(ROOT)
    cache["model_admission_retry_ms"] = now + 300_000
    known = {a["name"] for a in lab["accounts"]}
    added = []
    for template in new_accounts():
        if not template.get("challenger") or template["name"] in known:
            continue
        if not places.free(ROOT, [*lab["accounts"], *added], template):
            continue
        base, generation = template["name"], 1
        while template["strategy"] == "all" and experiments.account_id(template) in registry.latest:   # asked for again after a delete
            template["name"] = f"{base} (generation {(generation := generation + 1)})"
        record = registry.latest.get(experiments.account_id(template), {})
        if record.get("status") != "retired":
            added.append({**template, "since_ms": now, "bar": "1H"})
    if any(a["strategy"] == "all" for a in (*lab["accounts"], *added)):
        (ROOT / places.ASKED).unlink(missing_ok=True)
    if added:
        paper_book.save(OUT / "lab.json", {**lab, "accounts": [*lab["accounts"], *added]})
        lab["accounts"].extend(added)
        for acct in added:
            registry.register(acct, now)
            L.log("RUNNER", "paper_model_admitted", account=acct["name"])
    for reason in SAT_OUT:
        L.log("RISK", "paper_model_admission_wait", reason=reason)


def experiment_recipes(candidate):
    from outcomes import variants

    definitions = {name: {**DEFAULTS["risk"], **EXIT_RULES[base], **over, "exit_rule": base} for name, base, over in variants()}
    reachable = candidate.get("reachable_exits")
    if (candidate.get("lab_executable") is False or not isinstance(reachable, list) or not reachable
            or any(name not in definitions for name in reachable)):
        raise ValueError("exit not executable in the lab")
    definition = candidate["definition"]
    entry = definition.get("entry_recipe")
    strategies = candidate.get("universe") or [candidate.get("strategy")]
    supported = {"breakout", "accel"} if entry else EXPERIMENT_STRATEGIES
    if not isinstance(strategies, list) or set(strategies) - supported:
        raise ValueError("strategy signal recipe not executable in the lab")
    if any(key not in EXPERIMENT_INPUTS for key in candidate["inputs"]):
        raise ValueError("policy inputs are not available in the lab")
    if candidate["kind"] in ("selector_b128", "b128") and set(candidate.get("domain") or ()) != CELL_INPUTS:
        raise ValueError("frozen B128 input domain differs from the lab")
    limit = definition.get("position_limit")
    if type(limit) is not int or limit <= 0:
        raise ValueError("a positive integer B150 position limit must be frozen")
    if entry:
        from tools import paper_recipes

        if (paper_recipes.check(entry) != "b135" or candidate["kind"] != "variant"
                or entry["strategy"] != candidate["strategy"] or reachable != [paper_recipes.EXIT]
                or entry["cutoff"] != 0.60 or entry["cost_bps"] != OUTCOME_COST_BPS
                or not isinstance(definition.get("markets"), list) or not definition["markets"]
                or any(not isinstance(coin, str) or not coin.endswith("USDT") for coin in definition["markets"])):
            raise ValueError("frozen entry recipe differs from the paper contract")
    else:
        signal = definition.get("signal_recipe")
        if not isinstance(signal, dict):
            raise ValueError("the breakout signal recipe is not frozen")
        analyst = signal.get("analyst")
        if (signal.get("window") != TRAINING_WINDOW or signal.get("cost_bps") != OUTCOME_COST_BPS
                or not isinstance(analyst, dict) or set(analyst) - AnalystConfig.__dataclass_fields__.keys()
                or asdict(AnalystConfig(**analyst)) != asdict(experiment_analyst())):
            raise ValueError("frozen breakout signal recipe differs from the lab")
    pinned = definition.get("exit_recipes")
    if not isinstance(pinned, dict) or set(pinned) != set(reachable):
        raise ValueError("exit recipe is not frozen")
    recipes = {}
    exit_keys = ("exit_rule", "stop_mode", "initial_stop_pct", "time_exit_skip_if_trailing", "max_hold_minutes",
                 "atr_bar", "atr_period", "atr_init_mult", "atr_breakeven_mult", "atr_take_profit_mult",
                 "atr_trail_activation_mult", "atr_trail_mult", "auto_rules", "sr_lookback", "sr_swing", "sr_tp_atr",
                 "sr_min_pct", "milk_cost_bps", "milk_trigger_bps", "milk_lock_bps", "milk_giveback", "first_stop_cap_pct")
    for name in reachable:
        expected = definitions[name]
        # Compare the values the exit calculator consumes. Exposure is pinned separately by B150.
        if not isinstance(pinned[name], dict) or any(expected.get(k) != pinned[name].get(k) for k in exit_keys):
            raise ValueError("frozen exit recipe differs from the lab")
        recipes[name] = {k: pinned[name][k] for k in exit_keys if k in pinned[name]}
    return recipes


def load_experiment(candidate, files=None):
    experiments.candidate_record(candidate)
    recipes = experiment_recipes(candidate)
    if files is None:
        files = experiments.assets(ROOT, candidate, ("logs/paper_lab/frozen",))
    model = experiments.runtime().decode_candidate(candidate, {role: data for role, (_, data) in files.items()})
    if candidate["kind"] in ("selector_b128", "b128"):
        strategies = candidate.get("universe") or [candidate["strategy"]]
        cells = model["b128"].get("cells", {})
        reachable = {vid for key, vid in cells.items() if key == "all" or key.split("|")[0] in strategies}
        if not (reachable | {"auto_bodem"}) <= recipes.keys():
            raise ValueError("B128 can select an exit that was not frozen for the lab")
    elif candidate["kind"] in ("selector", "selector_b166"):
        if not set(candidate["variants"]) <= recipes.keys():
            raise ValueError("the selector can select an exit that was not frozen for the lab")
        if candidate["kind"] == "selector_b166" and "cow_milker" not in recipes:
            raise ValueError("B166 base exit not executable in the lab")
    return {"candidate": candidate, "recipes": recipes, "model": model}


def load_active_experiments(L, lab, registry=None, now=None):
    """The frozen versions' bundles. With registry: a version the lab now refuses for good (its frozen recipe differs
    from Training's, e.g. frozen at the 0.60 cut before B293) is marked to retire with that reason, so retire() archives
    it once it is flat and its slot is free for new versions; it never trades again."""
    bundles = {}
    for acct in lab["accounts"]:
        candidate = acct.get("experiment")
        if candidate:
            try:
                bundles[acct["experiment_id"]] = load_experiment(candidate)
            except Exception as error:
                L.log("RISK", "paper_experiment_skipped", experiment_id=acct["experiment_id"],
                      reason=f"frozen policy unavailable — {error}")
                record = (registry.latest.get(acct["experiment_id"]) or {}) if registry is not None else {}
                if (isinstance(error, ValueError) and record.get("status") == "active" and not acct.get("retiring")
                        and acct["name"] not in experiments.CONTROLS):
                    why = f"refused by the lab: {error}"
                    registry.record(record, "active", now, why, retirement_pending=True, retire_reason=why)
                    acct["retiring"] = True
    return bundles


def pair_wait(slots):   # the existing B179 caps and priority order, never waived for a pair
    return (f"WAIT: existing B179 capacity: {max(slots, 0)} of the 2 starts this pair needs are free "
            "(12 active, 2 a UTC day, unchanged priority order)")


def experiment_slots(registry, now):
    started = [r for r in registry.latest.values() if r["cohort"] != "legacy" and r.get("kind") != "round_selector"
               and r["started_ms"] is not None]
    return min(12 - sum(r["status"] == "active" for r in started),
               2 - sum(r["started_ms"] // experiments.DAY == now // experiments.DAY for r in started))


def smoke(record, candidate, signals, queued_recipes):
    """One queued version's smoke checks: ("ok", frozen, bundle), ("wait", reason) or ("reject", reason)."""
    try:
        experiment_recipes(candidate)
        files = experiments.assets(ROOT, candidate, ("models", "logs/training"))
        entry = candidate["definition"].get("entry_recipe")
        kinds = candidate.get("universe") or [candidate.get("strategy") or "breakout"]   # only its own strategies' signals
        own = [s for s in signals if s.get("recipe_candidate") == (record["id"] if entry else None)
               and (not entry or s["ts_ms"] >= candidate["frozen_ms"])
               and (entry or s.get("strategy", "breakout") in kinds)]
        if not own:
            if entry and queued_recipes is not None and len(queued_recipes) < 4:
                queued_recipes[record["id"]] = candidate
            return ("wait", "no eligible signal matching the frozen recipe in the last UTC 24 hours" if entry
                    else f"no eligible {'/'.join(kinds)} signals logged in the last UTC 24 hours")
        frozen = experiments.freeze_files(ROOT, OUT, candidate, files)
        bundle = load_experiment(frozen, files)
        domain = candidate.get("domain") or ()
        covered = [s for s in own if all(isinstance(s["inputs"].get(k), (int, float))
                   and math.isfinite(s["inputs"][k]) for k in domain)]
        decisions = [d for signal in covered for d in experiment_decisions(bundle, [signal])]
        if not decisions:
            return "wait", "required causal inputs unavailable in the last day's signals"
        if any(d["action"] == "trade" and d.get("exit") not in bundle["recipes"] for d in decisions):
            raise ValueError("exit not executable in the lab")
    except ModuleNotFoundError:
        return "wait", "shared B178 inference runtime is unavailable"   # B178 runtime not installed beside the lab yet
    except Exception as error:
        return "reject", (str(error) if isinstance(error, ValueError)
                          else f"policy artifact or dry evaluation failed ({type(error).__name__})")
    return "ok", frozen, bundle


class _Quiet:   # admit() without a logger (the tests): three-level lines go nowhere
    def log(self, *a, **k):
        pass

    error = log


def admit(lab, registry, now, bundles, queued_recipes=None, L=None):
    L3 = _Quiet() if L is None else L
    if queued_recipes is not None:
        queued_recipes.clear()
    try:
        doc = experiments.read(ROOT / "logs" / "training" / "demo_candidates.json", {})
        candidates = doc.get("candidates", []) if doc.get("schema") == 2 else []
    except (OSError, ValueError, AttributeError):
        return
    if not isinstance(candidates, list):
        return
    try:
        recipes = experiments.read(ROOT / "logs" / "training" / "recipe_demo_candidates.json", {})
        if recipes.get("schema") == 2 and isinstance(recipes.get("candidates"), list):
            candidates = [*candidates, *(r for r in recipes["candidates"] if isinstance(r, dict)
                                         and isinstance(r.get("definition"), dict) and r["definition"].get("entry_recipe"))]
    except (OSError, ValueError, AttributeError):
        pass
    try:   # the round's credible winners, each as a pair with its control on the same entries (tools/cycle.py)
        cycle = experiments.read(ROOT / "logs" / "training" / "cycle_demo_candidates.json", {})
        if cycle.get("schema") == 2 and isinstance(cycle.get("candidates"), list):
            candidates = [*candidates, *(r for r in cycle["candidates"] if isinstance(r, dict)
                                         and isinstance(r.get("definition"), dict) and r["definition"].get("pair"))]
    except (OSError, ValueError, AttributeError):
        pass
    queue = {}
    for candidate in candidates:
        try:
            record = experiments.candidate_record(candidate)
        except (KeyError, TypeError, ValueError):
            continue
        cid = record["id"]
        previous = registry.latest.get(cid)
        if previous is None:
            registry.record(record, "queued", now, "awaiting smoke checks and capacity")
        if registry.latest[cid]["status"] == "queued":
            if (acct := next((a for a in lab["accounts"] if a.get("experiment_id") == cid), None)) is not None:
                # the lab saved this account before its receipt; finish the receipt, never start it twice
                registry.record(record, "active", now, "passed smoke checks", started_ms=acct["since_ms"],
                                policy=acct["experiment"],
                                **({"pair_start_ms": acct["pair_start_ms"]} if "pair_start_ms" in acct else {}))
                continue
            queue[cid] = (record, candidate)
    try:   # the three-level model's own pair, outside the caps; a failure never stops the other versions
        signals = [s for s in experiments.json_lines(OUT / "experiment_signals.jsonl")
                   if isinstance(s.get("ts_ms"), int) and now - experiments.DAY <= s["ts_ms"] <= now]
        cid = ensure_three_level(L3, lab, now, candidates, signals, queued_recipes if queued_recipes is not None else {})
        for a in lab["accounts"]:
            if a.get("three_level") and a.get("three_level_id") == cid and a["experiment_id"] not in bundles:
                bundles[a["experiment_id"]] = load_experiment(a["experiment"])
    except paper_book.BookError:
        raise
    except Exception as error:  # noqa: BLE001
        L3.log("RISK", "three_level_skipped", reason=f"{type(error).__name__}: {error}"[:200])
    slots = experiment_slots(registry, now)
    if not queue or slots <= 0:
        return bool(queue)
    signals = [s for s in experiments.json_lines(OUT / "experiment_signals.jsonl")
               if isinstance(s.get("ts_ms"), int) and now - experiments.DAY <= s["ts_ms"] <= now]
    pairs = {}
    for record, candidate in queue.values():
        if link := experiments.pair_link(record):
            pairs.setdefault(link["pair_id"], {})[link["arm"]] = (record, candidate)

    def start(rows, first=None):
        """Both arms of a pair go into one lab write, so they share one start and one first decision minute."""
        extra = {"pair_start_ms": first} if first is not None else {}
        for record, frozen, _ in rows:
            lab["accounts"].append({**empty_account(), "name": record["name"], "strategy": record["strategy"] or "selector",
                                    "market": "fut", "lev": 10, "bar": None, "since_ms": now, "experiment": frozen,
                                    "experiment_id": record["id"], "experiment_hash": record["policy_hash"], **extra})
        paper_book.save(OUT / "lab.json", lab)
        for record, frozen, bundle in rows:
            registry.record(record, "active", now, "passed smoke checks", started_ms=now, policy=frozen, **extra)
            acct = next(a for a in reversed(lab["accounts"]) if a.get("experiment_id") == record["id"])
            demo_equity.start(OUT, registry.latest[record["id"]], equity(acct, {}, now))   # seq 0, after the commit
            bundles[record["id"]] = bundle

    handled = set()
    for record, candidate in sorted(queue.values(), key=lambda pair: (pair[0]["priority"], pair[0]["frozen_ms"], pair[0]["id"])):
        if record["id"] in handled:
            continue
        link = experiments.pair_link(record)
        if link is None and record["definition"].get("pair") is not None:   # never admitted as a single account
            registry.record(record, "rejected", now, "malformed pair link: a paired version never starts alone")
            continue
        if link is None:
            got = smoke(record, candidate, signals, queued_recipes)
            if got[0] == "wait":
                registry.wait(record, now, got[1])
                continue
            if got[0] == "reject":
                registry.record(record, "rejected", now, got[1])
                continue
            start([(record, got[1], got[2])])
            slots -= 1
        else:
            members = pairs[link["pair_id"]]
            handled |= {r["id"] for r, _ in members.values()}
            if len(members) < 2:
                other = "candidate" if link["arm"] == "control" else "control"
                peer = next((r for r in registry.latest.values() if (k := experiments.pair_link(r))
                             and k["pair_id"] == link["pair_id"] and k["arm"] == other), None)
                status = "not offered" if peer is None or peer["status"] == "queued" else peer["status"]
                if status in ("rejected", "retired"):
                    registry.record(record, "rejected", now, f"paired {other} arm {status}; one arm has no same-window pair")
                else:
                    registry.wait(record, now, f"WAIT: paired {other} arm {status}")
                continue
            from tools import paper_recipes
            from functools import partial
            from tools.cycle import evidence_ok as cycle_evidence_ok

            bound = [{k: v for k, v in experiments.pair_link(r).items() if k != "arm"} for r, _ in members.values()]
            if (bound[0] != bound[1]
                    or experiments.definition_id({k: v for k, v in bound[0].items() if k != "pair_id"}) != link["pair_id"]
                    or any(r["policy_hash"] != link.get(arm) for arm, (r, _) in members.items())
                    or not (partial(cycle_evidence_ok, now_ms=now) if link.get("source") in ("b242d", "b250")   # B242d, B250
                            else paper_recipes.evidence_ok)(
                        ROOT, link.get("evidence") or {}, link, {arm: r["definition"] for arm, (r, _) in members.items()})):
                for r, _ in members.values():
                    registry.record(r, "rejected", now, "the pair's binding or evaluator evidence is missing or was replaced")
                continue
            if slots < 2:
                for r, _ in members.values():
                    registry.wait(r, now, pair_wait(slots))
                continue
            got = {arm: smoke(r, c, signals, queued_recipes) for arm, (r, c) in members.items()}
            bad = [(arm, g[1]) for arm, g in got.items() if g[0] != "ok"]
            if bad:
                state = "rejected" if any(got[arm][0] == "reject" for arm, _ in bad) else "queued"
                why = "; ".join(f"{arm}: {reason}" for arm, reason in bad)
                for r, _ in members.values():
                    if state == "rejected":
                        registry.record(r, "rejected", now, f"paired smoke check failed ({why})")
                    else:
                        registry.wait(r, now, f"WAIT: {why}")
                continue
            # Both arms act first on the next whole minute, never on a decision older than their common start
            start([(members[arm][0], got[arm][1], got[arm][2]) for arm in experiments.PAIR_ARMS],
                  (now // MINUTE_MS + 1) * MINUTE_MS)
            slots -= 2
        if slots <= 0:
            break
    return bool(queue)


def equity_marks(L, lab, registry, px, now):
    """One marked equity row per active B179 experimental version, called right after the books were saved. A failed
    write is logged and shows as a gap the evaluator refuses."""
    for acct in lab["accounts"]:
        record = registry.latest.get(acct.get("experiment_id") or "")
        if record and record.get("cohort") != "legacy" and record.get("status") == "active":
            try:
                demo_equity.mark(OUT, record, acct, equity(acct, px, now), now)
            except (OSError, ValueError) as error:
                L.error("RISK", f"equity history of {acct['name']} not written ({type(error).__name__})")
    try:   # the normal accounts Live can run: bound once per config, then one mark per save
        from tools import demo_accounts
        demo_accounts.mark(OUT, lab, px, now, equity, lambda a: decision_rules(lab, a))
    except (OSError, ValueError, TypeError, KeyError) as error:
        L.error("RISK", f"B240 account equity history not written ({type(error).__name__}: {error})"[:300])


def decision_rules(lab, a):
    """What besides an account's own config decides its trades and their costs, so a change in any of
    them binds a new version (tools/demo_accounts): the one model's file (or "no model"), the decision clock, the fees,
    the slippage and fill rule (B137's strict fills from their start) and the funding mode."""
    model = "no model"
    if a.get("model"):
        try:
            model = hashlib.sha256((ROOT / "models" / f"lightgbm_all_{MODEL_RULE}.txt").read_bytes()).hexdigest()[:16]
        except OSError:
            model = "model file missing"
    return {"model": model, "decision_clock_s": SCAN_AT_S, "fee": FEE[a["market"]], "maker_fee": MAKER_FEE,
            "fills": "B137 strict fills: Live's real slip and fees (fill_sim)", "strict_since_ms": lab.get("strict_since_ms"),
            "funding": "B196 settled funding (funding_settled.json)", "min_score": MIN_SCORE, "max_stop": MAX_STOP,
            "margin_pct": MARGIN_PCT, "cooldown_ms": COOLDOWN_MS, "brake_hours": BRAKE_HOURS,   # review 8; Live copies
            "accel": asdict(AccelConfig())}                                                  # MARGIN_PCT as its size


def loss_limit(acct, px, now):
    net = equity(acct, px, now)
    if net is not None:
        acct["last_equity"] = net
        acct["loss_limit_hit"] = net < acct["money"] * 0.90 or bool(acct.get("round_id") and acct.get("loss_limit_hit"))   # a training's account stays stopped
    return acct.get("loss_limit_hit")


def retirement_check(acct, registry, px, now):
    if (loss_limit(acct, px, now) and not acct.get("round_id") and acct["name"] not in experiments.CONTROLS and not acct.get("retiring")
            and not acct.get("three_level")):   # no registry version; its loss shows on the board
        record = registry.latest[experiments.account_id(acct)]
        registry.record(record, "active", now, experiments.LOSS_REASON, retirement_pending=True)
        acct["retiring"] = True
    return bool(acct.get("retiring"))


INACTIVE = "no executed entry for more than 24 h of healthy Demo observation"
IDLE_LOOK_MS = 15 * 60_000   # the diagnosis reads the trade files, so it is asked at most every 15 minutes


def idle_replacements_enabled():
    path = OUT / "idle_replacements.json"
    try:
        if path.resolve() != path.absolute():
            return False
        flag = experiments.read(path, {})
    except (OSError, ValueError):
        return False
    return isinstance(flag, dict) and flag.get("schema") == 1 and flag.get("enabled") is True


def idle_retirement_exemptions(lab, registry):
    """Protect Live sources and all controls, including accounts selectable during a handoff."""
    from tools import demo_accounts, live_copy

    accounts = {acct["name"]: acct for acct in lab["accounts"]}
    names = set(experiments.CONTROLS) | set(TWINS)
    names.update(acct["twin_of"] for acct in accounts.values() if acct.get("twin_of"))
    names.update(ref["name"] for ref in live_copy.retained_references(ROOT).values())
    try:
        live_state = experiments.read(ROOT / "state" / "live_state.json", {})
        current = live_state.get("b240_follow") or {}
        for selected in (current, *(experiments.read(ROOT / "state" / name, {}) for name in ("live_last_start.json", "live_next.json"))):
            name = selected.get("account") or selected.get("name")
            if isinstance(name, str):
                names.add(name)
    except (OSError, ValueError, AttributeError):
        return set(accounts) | names
    for name, acct in accounts.items():
        record = registry.latest.get(experiments.account_id(acct), {})
        pair = experiments.pair_link(record) or {}
        can_follow = (demo_accounts.normal(acct) and not experiments.live_blocked(acct)
                      and not experiments.live_blocked(record) and demo_accounts.route_rule(demo_accounts.config(acct))[0] is not None)
        # the B323 copy set as before (B417: replayed now); an account the owner put on Live is kept by its reference
        can_copy = live_copy.own_data(acct, accounts.get(acct.get("twin_of")))
        if (can_follow or can_copy or acct["strategy"] == "mirror" or acct.get("mirror") or acct.get("control")
                or pair.get("arm") == "control" or record.get("cohort") == "validated" or record.get("live_eligible") is True):
            names.add(name)
    return names


def replacement_request(lab, acct, record, diagnosis, now):
    model_adjusted = record.get("kind") == "model_replacement" and record.get("cohort") == "experimental"
    legacy = record.get("cohort") == "legacy" and not acct.get("experiment_id")
    pending = record.get("retirement_pending") and (record.get("replacement_successor")
                                                    or not str(record.get("retire_reason", "")).startswith(INACTIVE))
    if (record.get("strategy") not in REPLACEMENT_STRATEGIES or acct.get("market") != "fut" or acct.get("wait_ms")
            or acct.get("selector_model") or acct.get("model_fault") or not (model_adjusted or legacy)
            or record.get("status") != "active" or pending
            or diagnosis.get("class") not in inactivity.ARCHIVABLE or diagnosis.get("healthy_s", 0) <= inactivity.IDLE_S):
        return None
    previous = record.get("replacement_policy") if model_adjusted else None
    previous_choice = None
    if model_adjusted:
        if not isinstance(previous, dict) or previous != acct.get("replacement_policy"):
            return None
        selected = previous.get("selected")
        if not isinstance(selected, dict) or not isinstance(previous_choice := selected.get("id"), str):
            return None
    last_entry = diagnosis.get("last_entry_ms")
    assessed = demo_selector_replacement.retirement_eligibility(acct, now, last_entry_ms=last_entry,
                                                               healthy_feed=diagnosis.get("feed") == "healthy")
    cash = acct["money"] + acct["realized"]
    if (not assessed["eligible"] or type(acct.get("lev")) is not int or acct["lev"] <= 0
            or not math.isfinite(cash) or cash <= 0):
        return None
    body = {"origin_id": record["id"], "origin_name": acct["name"], "origin_generation": record.get("generation") or 1,
            "book_started_ms": lab["start_ms"], "activated_ms": acct["since_ms"], "last_entry_ms": last_entry,
            "idle_since_ms": assessed["idle_since_ms"], "strategy": record["strategy"], "market": acct["market"],
            "lev": acct["lev"], "start_balance": cash, "trades": acct["trades"], "cooldown": dict(acct.get("cooldown") or {})}
    if previous_choice:
        body.update(previous_choice=previous_choice, base_name=record.get("base_name", acct["name"]))
    return {**body, "request_id": experiments.definition_id(body)}


def archive_idle(lab, registry, now, cache, *, include_replacements=False, L=None):
    """Archive idle B189 experiments and request model adjustments for eligible B393 accounts."""
    if now - cache.get("idle_look_ms", 0) < IDLE_LOOK_MS:
        return 0
    cache["idle_look_ms"] = now
    exempt = idle_retirement_exemptions(lab, registry)
    try:
        diagnoses = inactivity.diagnose_books(ROOT, OUT, lab["accounts"], registry.latest, now)
        idle = {d["experiment_id"]: {"reason": d["reason"], "policy_hash": d["policy_hash"], "episode": d["episode"]["id"]}
                for d in diagnoses.values() if d["action"] == "bench" and d.get("experiment_id") and d.get("feed") == "healthy"}
    except Exception:  # noqa: BLE001  a diagnosis that cannot be read archives nothing
        return 0
    marked = 0
    for acct in lab["accounts"]:
        if acct["name"] in exempt or acct.get("round_id"):
            continue
        record = registry.latest.get(experiments.account_id(acct), {})
        if include_replacements and (diagnosis := diagnoses.get(acct["name"])):
            if (record.get("replacement_request") and diagnosis.get("class") == "execution fault"
                    and not record.get("retirement_pending")):
                registry.record(record, "active", now, diagnosis["reason"], replacement_request=None,
                                replacement_suspended={"request": record["replacement_request"],
                                                       "reason": diagnosis["reason"], "at_ms": now})
                if L is not None:
                    L.log("RISK", "paper_replacement_suspended", account=acct["name"], reason=diagnosis["reason"])
                continue
            request = replacement_request(lab, acct, record, diagnosis, now)
            if request and request != record.get("replacement_request"):
                registry.record(record, "active", now, diagnosis["reason"], replacement_request=request,
                                replacement_requested_ms=now, replacement_idle_reason=diagnosis["reason"],
                                retirement_pending=False, retire_reason=None)
                if L is not None:
                    L.log("RISK", "paper_replacement_requested", account=acct["name"],
                          reason=diagnosis["reason"], request_id=request["request_id"])
                marked += 1
        why = idle.get(acct.get("experiment_id"))
        if (not why or record.get("kind") == "model_replacement" or acct.get("model_fault")
                or acct.get("retiring") or acct["positions"] or acct.get("orders")
                or record.get("status") != "active" or record.get("cohort") != "experimental"
                or why["policy_hash"] != acct.get("experiment_hash") or why["policy_hash"] != record.get("policy_hash")):
            continue
        registry.record(record, "active", now, why["reason"], retirement_pending=True,
                        retire_reason=f"{INACTIVE}: {why['reason']}", idle_episode=why["episode"])
        acct["retiring"] = True
        marked += 1
    return marked


def replacement_origin(registry, origin_id, proposal, lab, cutoff, exempt, diagnoses, now):
    if not re.fullmatch(r"[a-f0-9]{20}", origin_id):
        return None
    origin = registry.latest.get(origin_id) or {}
    request = origin.get("replacement_request")
    requested = origin.get("replacement_requested_ms")
    if (origin.get("status") != "active" or origin.get("retirement_pending") or not isinstance(request, dict)
            or type(requested) is not int or origin["name"] in exempt
            or request.get("origin_id") != origin_id or request.get("origin_name") != origin["name"]
            or request.get("origin_generation") != (origin.get("generation") or 1)
            or request.get("book_started_ms") != lab["start_ms"]
            or request.get("market") != "fut" or request.get("strategy") not in REPLACEMENT_STRATEGIES
            or request.get("strategy") != origin.get("strategy")
            or type(request.get("lev")) is not int or request["lev"] <= 0
            or type(request.get("start_balance")) not in (float, int) or not math.isfinite(request["start_balance"])
            or request["start_balance"] <= 0
            or not isinstance(request.get("cooldown"), dict) or type(request.get("trades")) is not int
            or type(proposal.get("frozen_ms")) is not int or not requested <= proposal["frozen_ms"] <= cutoff):
        return None
    definition = {k: v for k, v in request.items() if k != "request_id"}
    if request.get("request_id") != proposal.get("request_id") or request["request_id"] != experiments.definition_id(definition):
        return None
    acct = next((a for a in lab["accounts"] if experiments.account_id(a) == origin_id), None)
    if (acct is None or acct.get("retiring") or acct.get("blown") or acct["positions"] or acct.get("orders") or acct["grid"]
            or (acct["since_ms"], acct["lev"], acct["trades"], acct["money"] + acct["realized"], acct["cooldown"])
            != (request["activated_ms"], request["lev"], request["trades"], request["start_balance"], request["cooldown"])):
        return None
    if replacement_request(lab, acct, origin, diagnoses.get(acct["name"], {}), now) != request:
        return None
    return acct, request


def replacement_offer(proposal, audits, request, bases):
    selected, search_id, base_id = (proposal.get(k) for k in ("selected", "search_id", "base_candidate"))
    if (not isinstance(search_id, str) or not re.fullmatch(r"[a-f0-9]{20}", search_id)
            or not isinstance(base_id, str) or not re.fullmatch(r"[a-f0-9]{20}", base_id)
            or selected not in demo_selector_replacement.definitions(request["strategy"])):
        return None
    if selected["id"] == request.get("previous_choice"):
        return None
    audit = audits.get(search_id)
    if (not isinstance(audit, dict) or audit.get("status") != "selected" or audit.get("origin") != request["origin_id"]
            or audit.get("request_id") != request["request_id"] or not isinstance(audit.get("selected"), dict)):
        return None
    receipt = audit["selected"]
    amounts = ("measured_net_bps", "modeled_net_bps")
    if (receipt.get("status") != "positive" or receipt.get("definition") != selected or receipt.get("id") != selected["id"]
            or type(proposal.get("matched")) is not int or proposal["matched"] < demo_selector_replacement.MIN_MATCHED
            or any(proposal.get(name) != receipt.get(name) for name in (*amounts, "matched"))
            or any(type(proposal[name]) not in (int, float) or not math.isfinite(proposal[name]) or proposal[name] <= 0
                   for name in amounts)):
        return None
    if base_id not in bases:
        bases[base_id] = load_selector_base(proposal["frozen_ms"], base_id)
    base = bases[base_id]
    if (base["candidate"]["frozen_ms"] > proposal["frozen_ms"] or selected["exit_variant"] not in base["recipes"]
            or selected["strategy"] not in base["candidate"]["strategies"]):
        return None
    definition = base["candidate"]["definition"]
    signal_recipe = definition["signal_recipe"]
    if (signal_recipe["window"] != TRAINING_WINDOW or signal_recipe["cost_bps"] != OUTCOME_COST_BPS
            or not frozen_signals_hold(base["candidate"])):
        return None
    return {**{k: proposal[k] for k in ("selected", "request_id", "base_candidate", "frozen_ms", "search_id", *amounts, "matched")},
            "signal_recipe": definition["signal_recipe"], "exit_recipe": base["recipes"][selected["exit_variant"]],
            "position_limit": None}   # The retired legacy account had a per-coin gate and no global position cap.


def finish_replacement(L, lab, registry, now, origin, successor, px, closed):
    record = registry.latest[experiments.account_id(origin)]
    if origin["name"] in idle_retirement_exemptions(lab, registry):
        return False
    reason = f"{INACTIVE}: {record['replacement_idle_reason']}"
    registry.record(record, "active", now, reason, retirement_pending=True, retire_reason=reason,
                    replacement_successor=successor["id"])
    origin["retiring"] = True
    if not retire(lab, origin, registry, px, now, closed, L=L):
        return False
    for candidate in lab["accounts"]:
        if candidate.get("experiment_id") == successor["id"]:
            candidate.pop("replacement_waiting", None)
            break
    L.log("RISK", "paper_replacement_started", experiment_id=successor["id"], replacement_origin=record["id"],
          selector_candidate=successor["replacement_policy"]["base_candidate"], search_id=successor["replacement_policy"]["search_id"])
    return True


def admit_replacements(L, lab, registry, now, *, px=None, closed=None, cache=None):
    cutoff = now // MINUTE_MS * MINUTE_MS
    if not any(r.get("status") == "active" and r.get("replacement_request") for r in registry.latest.values()):
        return 0
    enabled = idle_replacements_enabled()
    px = {} if px is None else px
    closed = [] if closed is None else closed
    exempt = idle_retirement_exemptions(lab, registry)
    admitted = 0
    diagnoses = None

    def current_origin(origin_id, proposal):
        nonlocal diagnoses
        if diagnoses is None:
            diagnoses = inactivity.diagnose_books(ROOT, OUT, lab["accounts"], registry.latest, now, closed)
        return replacement_origin(registry, origin_id, proposal, lab, cutoff, exempt, diagnoses, now)

    if enabled:
        for successor in tuple(lab["accounts"]):
            if not successor.get("replacement_origin") or successor.get("replacement_disabled"):
                continue
            record = registry.latest.get(successor["experiment_id"], {})
            if record.get("status") == "queued" and record.get("replacement_policy") == successor.get("replacement_policy"):
                record = registry.record(record, "active", successor["since_ms"], "verified model-adjusted Demo replacement",
                                         started_ms=successor["since_ms"])
            if record.get("status") == "active":
                if registry.latest.get(successor["replacement_origin"], {}).get("status") == "active":
                    successor["replacement_waiting"] = True
                existing = current_origin(successor["replacement_origin"], record["replacement_policy"])
                if existing and finish_replacement(L, lab, registry, now, existing[0], record, px, closed):
                    admitted += 1
    slots = experiment_slots(registry, now)
    if slots <= 0:
        return admitted
    try:
        doc = experiments.read(ROOT / "logs" / "training" / "demo_selector_replacements.json", {})
    except (OSError, ValueError):
        return admitted
    if (not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("candidates"), dict)
            or not isinstance(doc.get("audits"), dict)):
        return admitted
    bases = {}
    logged = cache.setdefault("replacement_dry_run", {}) if cache is not None else {}
    for origin_id, proposal in sorted(doc["candidates"].items()):
        if slots <= 0:
            break
        if not isinstance(proposal, dict):
            continue
        try:
            checked = current_origin(origin_id, proposal)
            if checked is None:
                continue
            origin, request = checked
            policy = replacement_offer(proposal, doc["audits"], request, bases)
        except Exception as error:  # noqa: BLE001  a broken offer must never stop the paper lab
            L.log("RISK", "paper_replacement_offer_unavailable", origin_id=origin_id, reason=type(error).__name__)
            continue
        if policy is None or not demo_selector_replacement.budget_available(registry.latest.values(), request["strategy"], now):
            continue
        if not enabled:
            if logged.get(origin_id) != policy["search_id"]:
                L.log("RISK", "paper_replacement_would_start", account=origin["name"], replacement_origin=origin_id,
                      strategy=request["strategy"], search_id=policy["search_id"])
                logged[origin_id] = policy["search_id"]
            continue
        lineage = {"replacement_origin": origin_id, "replacement_request_id": request["request_id"]}
        account_id = experiments.definition_id({**lineage, "recipe": "B393-replacement"})
        previous = registry.latest.get(account_id)
        if previous is not None and (previous["status"] != "queued" or previous.get("replacement_policy") != policy):
            continue
        base_name = request.get("base_name", request["origin_name"])
        name = f"{base_name} · model-adjusted {account_id[:8]}"
        policy_hash = experiments.definition_id(policy)
        record = {**lineage, "id": account_id, "name": name, "base_name": base_name,
                  "kind": "model_replacement", "cohort": "experimental",
                  "strategy": request["strategy"], "exit_variant": policy["selected"]["exit_variant"], "policy_hash": policy_hash,
                  "start_balance": request["start_balance"], "frozen_ms": policy["frozen_ms"], "started_ms": None,
                  "ended_ms": None, "net_result": None, "replacement_policy": policy, "live_eligible": False}
        if previous is None:
            registry.record(record, "queued", now, "verified model-adjusted Demo replacement")
        successor = {**empty_account(), "name": name, "strategy": "model_replacement", "bar": None,
                     "market": request["market"], "lev": request["lev"], "since_ms": now,
                     "money": request["start_balance"], "peak": request["start_balance"],
                     "cooldown": dict(request["cooldown"]), "exit_variant": record["exit_variant"],
                     "experiment_id": account_id, "experiment_hash": policy_hash, "experiment": None,
                     "replacement_policy": policy, "replacement_origin": origin_id, "replacement_waiting": True,
                     "demo_only": True, "live_eligible": False, "unproven": True}
        paper_book.save(OUT / "lab.json", {**lab, "accounts": [*lab["accounts"], successor]})
        lab["accounts"].append(successor)
        active = registry.record(record, "active", now, "verified model-adjusted Demo replacement", started_ms=now)
        slots -= 1
        if finish_replacement(L, lab, registry, now, origin, active, px, closed):
            admitted += 1
    return admitted


def is_engine(acct, cache):
    """An account of the One Engine, also while its model is not loaded."""
    return acct.get("experiment_id") in (cache.get("engine_accounts") or {}) or any("engine" in p for p in acct.get("positions") or ())


def quote_accounts(L, lab, registry, px, seen, missed, processed, missing_minutes, cache, now):
    """Every account's stops and ends at this quote: the old accounts first, and no fault of an engine account reaches them or stops the pass."""
    closed, opened = [], 0
    for acct in sorted(lab["accounts"], key=lambda a: is_engine(a, cache)):
        got = []
        try:
            opened += quote_account(L, lab, acct, registry, px, seen, missed, processed, missing_minutes, cache, now, got)[1]
        except Exception as error:  # noqa: BLE001
            if not is_engine(acct, cache):
                raise
            if cache.get("engine_quote_fault") != now // MINUTE_MS:
                cache["engine_quote_fault"] = now // MINUTE_MS
                L.log("RISK", "engine_pass_fault", account=acct.get("name"), reason=f"{type(error).__name__}: {error}"[:200])
            try:   # whatever it was: its stops and targets are still asked
                got += engine_quotes(L, acct, px, seen, missed, processed, missing_minutes, False)
            except Exception:  # noqa: BLE001  said above
                pass
        closed += got   # also what it had closed before the fault
    return closed, opened


def quote_account(L, lab, acct, registry, px, seen, missed, processed, missing_minutes, cache, now, closed=None):
    """One quote for one account. Drain-only accounts cancel resting entries and never use the drawdown close."""
    closed, opened = [] if closed is None else closed, 0
    if acct.get("strategy") == "grid":
        if not retirement_check(acct, registry, px, seen):
            closed += run_grid(acct, lab["markets"][0], px, now)
        elif acct.get("removed_by_owner"):
            retire(lab, acct, registry, px, seen, closed, L=L)
        return closed, opened
    bundle = (cache.get("experiment_bundles") or {}).get(acct.get("experiment_id"))
    decide = None
    if not acct.get("retiring") and bundle and bundle["candidate"]["kind"] == "selector_b166":
        decide = lambda p, bars, minutes: b166_decision(bundle, p, bars, minutes)  # noqa: E731
    capture = None
    if acct.get("round_id"):
        from engine.learning import compass_exit_capture as capture

        try:
            capture.bind(acct, OUT / capture.RECEIPTS)
            if acct["name"] not in cache.setdefault("round_exit_capture_seen", set()):
                capture.resume(acct)
                cache["round_exit_capture_seen"].add(acct["name"])
            ticks = {market["fut"]: market.get("tick") for market in lab["markets"]}
            for path in acct.get(capture.STATE, {}).values():
                ticks.setdefault(path["entry"]["inst"], path["tick_size"])
            capture.observe_account(acct, px, seen,
                                    lambda p: max(0.0, fs.real_bps(real_cal(), "stop", p["coin"], p["side"])[0] or 0.0),
                                    ticks)
        except (OSError, ValueError, TypeError, KeyError) as error:
            capture.invalidate(acct)
            L.log("RISK", "paper_round_exit_capture_wait", account=acct["name"], reason=type(error).__name__)
    if is_engine(acct, cache):
        closed += engine_quotes(L, acct, px, seen, missed, processed, missing_minutes, acct.get("experiment_id") in (cache.get("engine_accounts") or {}))
    else:
        closed += manage_experiment(L, acct, px, seen, missed, processed, missing_minutes, decide)
    b406_check_controls(acct, px, seen, missed, processed_ms=processed, missing_minutes=missing_minutes)
    for position in list(acct.get("positions") or []):
        if acct.get("round_id") and (trade := fill_round_cross(acct, position, px, now_ms())):
            closed.append(trade)
            continue
        if position.get("selector_model") and (quote := executable_quote(px, position["inst"], seen)):
            selector_observations.observe_mark(position, quote[0])
    if capture and acct.get(capture.STATE):
        try:
            forced = {}
            for trade in closed:
                capture.record_control(acct, trade)
                if trade["exit_source"] == "opposite_signal_quote_v1":
                    forced[trade["ref"]] = trade
            for ref in acct[capture.STATE]:
                trade = forced.get(ref)
                capture.execute_pending_ema(acct, ref, px, trade["fill_ms"] if trade else now_ms(),
                                            executable_quote, control=trade)
            if cache.get("round_exit_funding_seen") != seen:
                cache["round_exit_funding_ledger"] = experiments.read(OUT / FUNDING_LEDGER, {})
                cache["round_exit_funding_seen"] = seen
            for _ in capture.finish(acct, OUT / capture.RECEIPTS, cache["round_exit_funding_ledger"], now_ms()):
                pass
        except (OSError, ValueError, TypeError, KeyError) as error:
            L.log("RISK", "paper_round_exit_capture_wait", account=acct["name"], reason=type(error).__name__)
    if acct.get("drain_only"):
        if acct.get("b406_bundle"):
            from tools import live_copy

            if any(live_copy.reference_matches(acct, cfg) for cfg in live_copy.retained_references(ROOT).values()):
                b406_keep_reference(acct, registry, now)
    if acct.get("drain_only") and not acct.get("removed_by_owner"):
        if drain_removed(lab, acct, registry, px, seen, closed, L=L):
            cache.get("experiment_bundles", {}).pop(acct.get("experiment_id"), None)
        return closed, opened
    if retirement_check(acct, registry, px, seen):
        if retire(lab, acct, registry, px, seen, closed, L=L):
            cache.get("experiment_bundles", {}).pop(acct.get("experiment_id"), None)
    else:
        opened += fill_orders(L, acct, px, now, switched_off(cache, acct))
    return closed, opened


def drain_removed(lab, acct, registry, px, now, closed, *, L=None):
    """Cancel entry orders, keep ordinary exits and archive only after the account is flat."""
    orders = acct.get("orders") or []
    for order in orders:
        order["retirement_canceled"] = True
        order["state"] = "canceled"
        if L is not None:
            L.log("EXECUTOR", "order_canceled", ref=order.get("oid"), ord_id=order.get("oid"),
                  inst_id=order.get("inst"), state="canceled", account=acct["name"],
                  reason="B406 drain: resting entry cancelled")
    acct["orders"] = []
    record = registry.latest[experiments.account_id(acct)]
    reason = acct["retire_reason"]
    if not record.get("retirement_pending") or record.get("retire_reason") != reason:
        record = registry.record(record, "active", now, reason, retirement_pending=True, retire_reason=reason)
    if acct.get("positions") or any((acct.get("grid") or {}).get("held", [])):
        return False
    batch = [trade for trade in closed if trade["account"] == acct["name"]]
    return archive_account(lab, acct, registry, record, px, now, closed,
                           {"positions": [], "orders": orders, "grid": acct.get("grid")}, batch)


def apply_removals(L, lab, registry, now):
    """Mark accounts marked for removal. retire() closes and archives them in this same pass, or as soon as
    their markets have a price; a restart in between goes on with it, because the registry has it."""
    try:
        asked = {(r["name"], r["since_ms"]): r["asked_ms"] for r in account_removal.requests(ROOT)}
    except (OSError, ValueError) as error:
        asked = {}
        L.log("RISK", "paper_removal_wait", reason=f"{type(error).__name__}: {error}"[:200])
    for acct in lab["accounts"]:
        asked_ms = asked.get((acct["name"], acct.get("since_ms")))
        if asked_ms is None or acct.get("removed_by_owner") or acct.get("removal_refused_ms") == asked_ms:
            continue   # refused stays refused: it is not deleted later, by surprise, without a new request
        record = registry.latest.get(experiments.account_id(acct))
        if record is None:   # a comparison account was never in the registry (paper_experiments.CONTROLS)
            record = registry.record({"id": experiments.account_id(acct), "name": acct["name"], "cohort": "legacy", "kind": "legacy",
                                      "strategy": acct["strategy"], "exit_variant": acct.get("bar") or "own", "policy_hash": None,
                                      "start_balance": acct["money"], "started_ms": acct["since_ms"], "ended_ms": None,
                                      "net_result": None}, "active", now, "existing paper account")
        why = account_removal.blocked(ROOT, lab["accounts"], acct) or (
            None if record and record.get("status") == "active" else "Demo has no record of it yet. Try again in a minute.")
        if why:
            L.log("RISK", "paper_removal_refused", account=acct["name"], reason=why)
            acct.update(removal_refused=why, removal_refused_ms=asked_ms)
            continue
        registry.record(record, "active", now, experiments.OWNER_REASON, retirement_pending=True, retire_reason=experiments.OWNER_REASON)
        acct.pop("removal_refused", None)
        acct.update(removed_by_owner=True, retiring=True)
        L.log("RISK", "paper_removal", account=acct["name"], reason=experiments.OWNER_REASON)


def retire(lab, acct, registry, px, now, closed, *, L=None):
    if acct.get("drain_only") and not acct.get("removed_by_owner"):
        return drain_removed(lab, acct, registry, px, now, closed, L=L)
    cid = experiments.account_id(acct)
    record = registry.latest[cid]
    reason = record.get("retire_reason") or experiments.LOSS_REASON
    if reason.startswith(INACTIVE):
        if acct["positions"] or acct.get("orders"):
            return False
        active = {**acct, "retiring": False}
        diagnoses = inactivity.diagnose_books(ROOT, OUT, [active], registry.latest, now, closed)
        diagnosis = diagnoses.get(acct["name"], {})
        if record.get("replacement_successor"):
            request_record = {**record, "retirement_pending": False}
            request = record.get("replacement_request")
            valid = bool(request and idle_replacements_enabled()
                         and replacement_request(lab, active, request_record, diagnosis, now) == request)
        else:
            valid = (diagnosis.get("action") == "bench" and diagnosis.get("feed") == "healthy"
                     and (diagnosis.get("episode") or {}).get("id") == record.get("idle_episode")
                     and acct.get("experiment_hash") == record.get("policy_hash"))
        if not valid or acct["name"] in idle_retirement_exemptions(lab, registry):
            registry.record(record, "active", now, "idle retirement no longer justified",
                            retirement_pending=False, retire_reason=None, replacement_successor=None)
            acct["retiring"] = False
            if L is not None:
                L.log("RISK", "paper_idle_retirement_cleared", account=acct["name"], reason=diagnosis.get("reason"))
            return False
    if acct.get("orders") and L is None:
        return False
    positions = deepcopy({k: acct.get(k) for k in ("positions", "orders", "grid")})
    g = acct["grid"]
    def touch(inst):
        return (executable_quote(px, inst, now) if isinstance(px, Quotes) else px.get(inst)) or (0, 0, 0)

    fills = [(p, touch(p["inst"])[1 if _sign(p) > 0 else 2]) for p in acct["positions"]]
    bid = touch(g["inst"])[1] if g and any(g["held"]) else None
    if any(not (math.isfinite(fill) and fill > 0) for _, fill in fills) or (bid is not None and not (math.isfinite(bid) and bid > 0)):
        return False
    batch = [t for t in closed if t["account"] == acct["name"]]
    batch.extend(close(acct, p, fill, reason, now) for p, fill in fills)   # Loss limit or a removal request.
    if bid is not None:
        coin = g["inst"].split("-")[0]
        batch.extend(grid_sale(acct, coin, grid._sell(g, i, bid), now, reason)
                     for i, qty in enumerate(g["held"]) if qty)
    for order in acct.get("orders") or []:
        if not order.get("retirement_canceled"):
            L.log("EXECUTOR", "order_canceled", ref=order["oid"], ord_id=order["oid"], inst_id=order["inst"],
                  state="canceled", account=acct["name"], reason=reason)
            order["retirement_canceled"] = True
    return archive_account(lab, acct, registry, record, px, now, closed, positions, batch)


def archive_account(lab, acct, registry, record, px, now, closed, positions, batch):
    cid = record["id"]
    gen = record.get("generation") or 1   # a re-admitted account's closes get their own ids
    for i, trade in enumerate(batch):
        trade["archive_trade_id"] = f"{cid}:{i}" if gen == 1 else f"{cid}:g{gen}:{i}"
    row = board({**lab, "accounts": [acct], "learn": {}}, px, now)["accounts"][0]
    history = [t for t in paper_history() if t.get("account") == acct["name"]]
    registry.archive(record, now, row, positions, history, batch)
    acct.pop("orders", None)
    lab["accounts"].remove(acct)
    closed[:] = [t for t in closed if t["account"] != acct["name"]] + batch
    return True


def archived_trades(lab, registry, *, recover=False):
    records = registry.retired()   # earlier generations of a re-admitted account stay in the totals
    folder = {id(r): registry.archive_dir(r["id"], r.get("generation")) for r in records}
    lab["retired_totals"] = [{"realized": r["net_result"], "trades": row["trades"]}
                             for r in records if (row := experiments.read(folder[id(r)] / "board.json", None))]
    applied = lab.setdefault("archive_learned", [])
    for r in records:
        key = r["id"] if (r.get("generation") or 1) == 1 else f"{r['id']}:g{r['generation']}"
        if key not in applied:
            batch = experiments.read(folder[id(r)] / "closing_trades.json", [])
            learn_from(lab["learn"], batch)
            applied.append(key)
    if recover and records:
        written = {row["archive_trade_id"] for row in paper_history() if "archive_trade_id" in row}
        batches = [t for r in records for t in experiments.read(folder[id(r)] / "closing_trades.json", [])]
        missing = [t for t in batches if t["archive_trade_id"] not in written]
        keep_trades([t for t in missing if not t.get("round_decision_id")])
        if compass := [t for t in missing if t.get("round_decision_id")]:
            flush_round_journal({"round_pending": {"closes": compass, "recover": True}})
        return batches
    return []


def main():
    ap = argparse.ArgumentParser(description="Paper lab: every strategy side by side on OKX's live prices. No key, no orders.")
    ap.add_argument("--fresh", action="store_true", help="initialize only if the lab has no books or history")
    a = ap.parse_args()
    # Demo on the dashboard is this lab: it holds Demo's lock (the Demo light and button) and obeys its Stop
    lock = runlock.acquire(runlock.lock_path("demo", ROOT), attempts=5)
    if lock is None:
        print("A Demo session is already running.")
        return
    pid, stop = runlock.pid_path("demo", ROOT), runlock.stop_request_path("demo", ROOT)
    try:
        atomic_write(pid, str(os.getpid()))
        stop.unlink(missing_ok=True)   # a request left for an earlier run
        shutdown = threading.Event()
        with runlock.stop_signals(shutdown):
            run(a, stop, shutdown=shutdown)
    finally:
        pid.unlink(missing_ok=True)
        if not (ENGINE_READER.busy() or ENGINE_FEEDS.busy() or ENGINE_LOG.busy() or ADAPTIVE.busy()):   # else the end of this process, which follows at once, lets go of the lock:
            runlock.release(lock)                                                                         # no new Demo writes beside a reader that still runs


def run(a, stop, *, shutdown=None):
    shutdown = shutdown if shutdown is not None else threading.Event()
    books = OUT / "lab.json"
    registry = experiments.Registry(OUT)
    lab = load_books(registry, now_ms(), a.fresh)
    mended = lab.pop("engine_mended", [])
    recovered = archived_trades(lab, registry, recover=True)
    lab.setdefault("live_closes", []).extend(live_closes(   # an account closed whole just before a stop
        [t for t in recovered if now_ms() - t["closed_ms"] < 2 * DAY_MS]))
    if lab.get("round_pending"):
        recovered.extend(lab["round_pending"].get("closes", ()))
        lab["round_pending"]["recover"] = True
        flush_round_journal(lab)
    selector_observations.restore_mix(lab["accounts"], compass_journal.read_trades(OUT))
    print("Markets: " + ", ".join(m["coin"] for m in lab["markets"]) + ". Demo orders are simulated locally.", flush=True)
    lab.setdefault("limits_since_ms", now_ms())   # Apply the shared limits to all accounts from this point.
    lab.setdefault("strict_since_ms", now_ms())   # the stricter fills start here; results before it are not mixed
    L = DeskLogger(OUT / "logs" / "demo", echo=False)
    L.equity_peak = lab["peak"]
    cache = {"hours": {}, "seen": {}, "crowd": {}, "model": load_model(), "inputs": new_inputs(),
             "db": desk_db.Writer(ROOT, log=lambda said: L.error("LOGGER", said))}   # never waits, never raises
    cache.update(experiment_bundles=load_active_experiments(L, lab, registry, now_ms()), experiment_history={})
    cache["model_selectors"] = load_model_selectors(lab, now_ms(), L=L)
    sync_round_accounts(L, lab, registry, cache, now_ms())
    if isinstance(cache["inputs"], LiveInputs):
        cache["inputs"].log = lambda event, **info: L.log("SCOUT", event, **info)
    cache["inputs"].watch([m["fut"] for m in lab["markets"]])
    cache["inputs"].start()
    global STREAM
    url = (DEFAULTS["runtime"].get("ws_public_url") or {}).get("live")   # public market data, the host Live reads
    funding = Funding(OUT / FUNDING_LEDGER) if (prices, candles) == _REAL else None
    if url and funding is not None:   # a lab whose prices or candles are made up (a test) never goes online
        STREAM = MarketStream(url, L, bars=STREAM_BARS, public=("tickers",))   # prices() says which markets
        STREAM.start()
    print("Model used for the model accounts: " + (cache["model"][0][2] if cache["model"][0] else cache["model"][1]), flush=True)
    try:
        log_start(L, lab)
        for said in mended:
            L.log("RISK", "engine_position_not_whole", reason=said)
        for reason in SAT_OUT:
            L.log("RISK", "paper_model_admission_wait", reason=reason)
        cache.update(model_admission_retry_ms=now_ms() + 300_000, champion=places.champion(ROOT))
        refresh_account_models(L, lab, now_ms(), cache)
        refresh_switches(L, lab, cache)   # before a resting order of an earlier run can fill
        note_closed(lab, recovered)
        minute, marked, equity_at = 0, time.time(), 0.0
        while not (shutdown.is_set() or stop.exists()):
            now = now_ms()
            for said in engine_mend(lab, now):
                L.log("RISK", "engine_position_not_whole", reason=said)
            from engine.learning import compass_exit_capture as capture

            for acct in lab["accounts"]:
                if acct.get("round_id"):
                    try:
                        capture.bind(acct, OUT / capture.RECEIPTS)
                    except (OSError, ValueError, TypeError, KeyError) as error:
                        L.log("RISK", "paper_round_exit_capture_wait", account=acct["name"],
                              reason=type(error).__name__)
            evidence_markets = capture_markets(lab)
            evidence_ids = tuple(m["fut"] for m in evidence_markets)
            if evidence_ids != cache.get("capture_input_ids", ()):
                cache["inputs"].watch([m["fut"] for m in lab["markets"]] + list(evidence_ids))
                cache["capture_input_ids"] = evidence_ids
            try:
                px = prices(lab["markets"] + mirror_markets(lab) + evidence_markets)
            except Exception as e:  # noqa: BLE001  busy or a dropped line: the books stay as they are, ask again
                print(f"{time.strftime('%H:%M:%S')}  prices unavailable ({type(e).__name__}), retrying shortly", flush=True)
                L.error("SCOUT", f"no prices from OKX ({type(e).__name__}), asking again")
                time.sleep(30)
                continue
            seen = now_ms()
            if funding is not None:
                funding.update(lab["accounts"], seen, L)
            missed = gap_candles(lab["accounts"], px, seen, L)
            processed = now_ms()
            missing_minutes = set()
            previous = len(lab["accounts"])
            apply_removals(L, lab, registry, now)
            closed, opened = quote_accounts(L, lab, registry, px, seen, missed, processed, missing_minutes, cache, now)
            lab["live_closes"].extend(live_closes(closed))   # before any other save of this pass
            retired = len(lab["accounts"]) < previous
            if retired:
                archived_trades(lab, registry)
            signals = cache["twin_signals"] = []   # this pass's qualifying signals, Live's and the lab's own
            got, n = mirror_step(L, lab, px, now, signals=signals)
            closed, opened = closed + got, opened + n
            for inst, ts in sorted(missing_minutes):
                minute_utc = time.strftime("%Y-%m-%d %H:%M", time.gmtime(ts / 1000))
                L.log("RISK", "missed_exit_candle", inst_id=inst, candle_ms=ts,
                      reason=f"{inst} {minute_utc} UTC: stop check fell back to the current quote")
            opened += engine_pass(L, lab, now // 60_000 * 60_000, px, cache)   # every pass, it decides once an hour
            if now // 60_000 != minute and now % 60_000 >= SCAN_AT_S * 1000:
                minute = now // 60_000
                if time.time() - marked >= RESTART_MARK_S:
                    log_start(L, lab)
                    marked = time.time()
                refresh_account_models(L, lab, now, cache)
                # Restricted account slots disable experimental admission, replacement and idle retirement.
                b406_accounts(lab, registry, now)
                sync_round_accounts(L, lab, registry, cache, now)
                opened += scan(L, lab, px, now, cache)   # += keeps the fills and the mirror's opens counted
                closed += lab.pop("round_native_closes", [])
                try:
                    retry_model_admission(L, lab, registry, now, cache)
                except (OSError, ValueError) as error:
                    L.log("RISK", "paper_model_admission_wait", reason=type(error).__name__)
                try:
                    summary = experiments.read(ROOT / "logs" / "training" / "demo_selector_learning.json", {})
                    if isinstance(summary, dict) and summary.get("schema") == 1:
                        cache["selector_learning"] = summary
                except (OSError, ValueError):
                    pass
                closed += lab.pop("b283_closed", [])   # opposite-signal closes reach the trade files; B292: rebalances
                try:   # after admission and the first decisions of this minute
                    version_trace.write(ROOT, OUT, lab["accounts"], registry.latest, now)
                except Exception as error:  # noqa: BLE001  a trace never stops Demo
                    L.error("RISK", f"version trace not written ({type(error).__name__})")
                mirror_table(lab)   # once a minute, Live against the mirror
                twin_report(lab, px, now)   # each twin against its control
                cache["db"].put("trades", [desk_db.paper_trade_row({**p, "account": a["name"]}, "open")   # once a
                                           for a in lab["accounts"] for p in a["positions"]],          # minute, the open
                                drop=("id LIKE 'paper-open:%'", ()))                                   # positions as now
            got, n = twin_step(lab, px, now, closed, signals)   # after every close and open of this pass
            closed, opened = closed + got, opened + n
            for t in closed:
                log_exit(L, t)
                print(f"{time.strftime('%H:%M:%S')}  {t['account']}: dicht ({t['why']}) {t['inst']} op {t['exit']:,.6g}, netto ${t['net']:+,.2f}")
            learn_from(lab["learn"], [t for t in closed if "archive_trade_id" not in t])
            try:   # the three-level model learns from its own closed trades (and its control's, on the same entries)
                three_level.learn(lab, closed, now)
            except Exception as error:  # noqa: BLE001  learning never stops Demo
                L.error("RISK", f"three-level learning skipped ({type(error).__name__})")
            round_closed = [t for t in closed if t.get("round_decision_id")]
            log_engine_trades(L, lab, round_closed, cache)
            keep_trades([t for t in closed if not t.get("round_decision_id")])
            selector_observations.register_excursion(lab, closed)
            if closed:
                cache["db"].put("trades", [desk_db.paper_trade_row(t) for t in closed])
            for acct in lab["accounts"]:
                worth = value(acct, px)
                acct["blown"] = acct["blown"] or worth <= 0   # nothing left: this account stops
                acct["peak"] = max(acct["peak"], worth)
                acct["worst"] = max(acct["worst"], 1 - worth / acct["peak"])
            view = board(lab, px, now)
            if "selector_learning" in cache:
                view["selector_learning"] = cache["selector_learning"]
            if closed or retired or now - cache.get("pairs_ms", 0) >= 300_000:   # read the trades on change only
                try:
                    waits = {}
                    ledger = experiments.read(OUT / FUNDING_LEDGER, {})
                    cache["pairs"] = experiments.pair_reports(
                        registry.latest, compass_journal.read_trades(OUT), now, ledger,
                        {a["experiment_id"]: [p.get("decision_ms", p["opened_ms"]) for p in a["positions"]]
                         for a in lab["accounts"] if a.get("experiment_id")}, waits)
                    if funding is not None:
                        pending = dict(sorted(waits.items(), key=lambda item: item[1])[:FUNDING_WAITS])
                        if "selector_funding_witnessed" not in cache:
                            cache["selector_funding_witnessed"] = {row["ref"] for row in
                                experiments.json_lines(OUT / selector_observations.FUNDING_FILE)
                                if isinstance(row.get("ref"), str)}
                        witnessed, receipts = cache["selector_funding_witnessed"], {}
                        requested = selector_funding_waits(compass_journal.read_trades(OUT), ledger, now,
                                                          witnessed=witnessed, receipts=receipts)
                        for inst, opened in requested.items():
                            pending[inst] = min(pending.get(inst, opened), opened)
                        funding.closed = pending
                        selector_observations.keep_funding(OUT, receipts, witnessed)
                except Exception as error:  # noqa: BLE001  a report never stops Demo; it says it is unavailable
                    cache["pairs"] = [{"status": "insufficient", "reasons": [f"pair report unavailable ({type(error).__name__})"]}]
                try:   # A pair winner must be proven before it qualifies for Live.
                    from tools import cycle
                    cycle.refresh_eligible(ROOT, registry, lab["accounts"], cache["pairs"], now,
                                           lambda **kw: L.log("RISK", "b242_live_eligibility", **kw))
                except Exception as error:  # noqa: BLE001  never stops Demo; nothing stays eligible on a fault
                    why = f"{type(error).__name__}: {error}"[:200]
                    L.log("RISK", "b242_live_eligibility_unavailable", reason=why)
                    try:
                        cycle.revoke(registry, now, f"the eligibility check failed ({why})")
                    except Exception:  # noqa: BLE001  B240's own fresh-binding gate still stands
                        pass
                cache["pairs_ms"] = now
            view["experiments"] = {**registry.summary(), "pairs": cache["pairs"]}
            save(view, OUT / "board.json")
            frames = cache.pop("b406_frames", {})
            hour_closes = lab.pop("replay_hour_closes", [])   # published only (_b277_hour_exits)
            round_decisions = cache.pop("round_decisions", {})
            lab["live_closes"].extend(live_closes(closed + hour_closes))   # published once each, by its id
            if (retired or closed or opened or frames or hour_closes or round_decisions or lab["live_closes"]
                    or time.time() - equity_at >= 300):
                L.equity(view["value"])
                lab["peak"], equity_at = L.equity_peak, time.time()
                if round_closed or round_decisions:
                    pending = lab.setdefault("round_pending", {"closes": [], "decisions": {}})
                    pending["closes"].extend(round_closed)
                    for cid, rows in round_decisions.items():
                        pending["decisions"].setdefault(cid, []).extend(rows)
                paper_book.save(books, lab)
                flush_round_journal(lab)
                lab["live_closes"] = publish_for_live(L, frames, lab["live_closes"], now)
                from engine.learning import learned_loop
                if candidate := learned_loop.candidate_bundle(ROOT):
                    learned_loop.demo_progress(ROOT, candidate, lab["accounts"])
                    learned_loop.demo_matches(ROOT, candidate, lab["accounts"])
                if pin := learned_loop.pending_bundle(ROOT):
                    learned_loop.demo_receipt(ROOT, pin, lab["accounts"], now)
                equity_marks(L, lab, registry, px, now)   # after the durable save
                if closed or retired:
                    note_closed(lab, closed)
                best = max((r for r in view["accounts"] if not r["control"]), key=lambda r: r["value"], default=None)
                best_text = f"{best['name']} ${best['value']:,.2f}" if best else "none"
                print(f"{time.strftime('%H:%M:%S')}  totaal ${view['value']:,.2f} van ${view['money']:,.0f} | {len(view['positions'])} open | "
                      f"{sum(r['trades'] for r in view['accounts'])} closed | best: {best_text}", flush=True)
            time.sleep(POLL_S)
        reason = "signal" if shutdown.is_set() else "dashboard"
        stop.unlink(missing_ok=True)
        paper_book.save(books, lab)
        L.log("RUNNER", "stopped", reason=reason)
        print("Stopped from the dashboard. State saved for the next start.")
    finally:
        cache["inputs"].stop()
        if funding is not None:
            funding.stop()
        if STREAM is not None:
            STREAM.stop()
            STREAM = None
        L.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. State saved for the next start.")
    except Exception:  # noqa: BLE001  said as Python says it, then the same end
        traceback.print_exc()
        code = 1
    flush_jsonl()   # everything is saved: no reader may keep this process alive beside a new Demo
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
