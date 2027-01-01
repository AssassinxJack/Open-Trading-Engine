"""The model inputs the trainer reads from downloaded files (assist.LIVE_EXTRA, tools/extra_inputs.py), kept fresh
for the bot from the same public sources, Binance's (and Coinbase's, below): BTC's last day, and per coin the last settled funding rate, the
open interest of the last day and the long/short account ratio. Market data only: no key, never the OKX account.

It runs on a thread of its own. An entry only reads what is already there (extra) and never waits; a value that is
missing or too old is left out, and the model then sees "unknown" for it, as in training.
Trade flow (B55: buy_5, buy_60, trade_size_5) comes from Binance's own 1-minute candles, because training computes it
from those (OKX's candles have no number of trades and no bought volume). A second thread reads every watched coin's
last candles once a minute, from FLOW_AFTER_S after the minute closed (Binance still changes it for some seconds). A
decision whose 61 minutes are not all in yet gets "unknown": so it is for the fast pass, whose deciding candle is
still running, and for a round that decides before the read is in. Nothing waits for it.
Order book depth (B55: book_imb_02, book_imb_1, the rule test's columns; only written in the signal_row line): the same
second thread reads one coin's book at a time from Binance's public /fapi/v1/depth, every watched coin about once per
BOOK_EVERY_S, spread out (book=True: the bot and the paper lab). Training takes them from
Binance's bookDepth files; a live book is another snapshot of the same market, so close, not the same number.
Book history (Live only when keep is set): every snapshot is added as ms,book_imb_02,book_imb_1 (empty: unknown) to
keep/live_book/<coin>/<UTC day>.csv, about 1.5 MB a day for 50 coins; a write that fails is skipped. Training does
not read live_book yet: the past book comes from Binance's bookDepth files.
Live and Demo share Binance request weight. For hourly strategy reads, use reported request weight and stay below OWN_TOP.
shortcut: the 1000 levels Binance gives do not reach 1% from the price for BTC and ETH: book_imb_1 stays unknown
there. Training's book is Binance's bookDepth, so a book from another exchange is never written into that column.
premium_bps is Binance's public 1m premium-index candle that closed at the decision, times 10,000, the same
candle tools/extra_inputs.candidate_values uses. Every watched coin is read in the background just after the minute
turns, never on the signal path. dvol is Deribit's public BTC DVOL close of the last whole hour (the same series
for every coin: training reads only DVOL_BTC). A missing, failed or too-old read stays unknown.
Coinbase premium (B56: cb_premium_bps, a rule-test column, only written in the signal_row line; coinbase=True):
Coinbase's public BTC-USD hourly close (no key) against Binance's BTC at the end of that hour, the same for every coin,
as tools/extra_inputs.candidate_values computes it. One request an hour, CB_SETTLE_S after the hour ended (Coinbase
still changed a finished hour 293 s after it); until then the decisions of that hour stay unknown.
The US day series and Fear & Greed (macro=True in Live and Demo): FRED's SP500, VIXCLS
and DTWEXBGS, and since B106 the rates DGS2, DGS10 and DFF (fredgraph.csv, public, no key) and alternative.me's Fear &
Greed, every MACRO_EVERY_S, the same sources
as the trainer's data/macro. Each row counts from when it was published, with the trainer's own functions
(tools/extra_inputs.published and macro_values), so Live gives the model what training saw for that moment. A row the
rule expects but the source does not have yet is logged once as macro_late (Live then uses the row before); every new
row is logged once when first seen (macro_row), to check the publish hours. With keep (Live's data folder) each new
FRED row is added to its day file in keep/macro, so the training tables grow; Fear & Greed's file the learning round
refreshes.
Once a day (B49, daily=True: the bot and the paper lab; only written in the signal_row line): USDT and USDC in circulation from
DefiLlama (stable_7d_pct) and the share of Bybit's accounts long per coin (by_long), both public, as the rule test reads
them from the downloaded day files (tools/extra_inputs.crowd_values). A day's row counts from the next UTC day on.
Also read: BTC's move over 30 days (btc_30d_pct, B25: the one model's last input) and how wild BTC
is against its own normal (btc_wild, B38: only written in the signal_row line and shown on the dashboard). Nothing
is blocked on them.
shortcut: Binance's figures for a coin OKX trades, because the model was trained on Binance's; a coin Binance names
differently (1000PEPE) is read under that name (RENAMED, symbol; B72: all its figures, not only the flow and book).
Binance publishes a 5-minute figure about two minutes after its own time; the
trainer waits just as long before it uses a row of its files (extra_inputs.PUBLISHED_AFTER). So each coin is read just
after that moment (next_read): then Live holds the figure the replay uses, not the one before it.
shortcut: a figure published after READ_AFTER_S can reach Live a step late. A second ask for the account ratio
twenty seconds on would catch it, at one request more per late figure: add it when requests have room.
shortcut: the coins due in one round are read one after another, three asks each and 0.2 s between coins: with many
coins the round takes well over a minute, and the last of them still hold the figure before for that long. Spread the
coins over the minutes after READ_AFTER_S when that matters.
"""
from __future__ import annotations

import bisect
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

from engine.market import source_links
from log_io import append_csv
from tools import extra_inputs as xi
from tools.paths import folder

API = "https://fapi.binance.com"
M1, DAY = 60_000, 86_400_000
FRESH = {"funding": 3 * DAY, "metrics": 15 * M1}   # as tools/extra_inputs.FRESH: older than this counts as unknown
STEP_S = 300         # Binance makes the account ratio and the open interest every five minutes, on the clock,
READ_AFTER_S = 130   # and the replay counts on each from two minutes after its own time: a coin is read 10 s later
UNLISTED_S = 3600    # a coin Binance does not list is asked again after this
LIMITED_S = 600      # after "too many requests" nothing is asked for this long
OWN_RETRY_S = 30     # an hour that is not in is asked again after this
OWN_MINUTE = 200     # the most weight its reads take a minute in one program, so Live and Demo together stay under the limit
OWN_TOP = 2000       # its reads wait for the next minute when this address would pass this weight (Binance allows 2400), counting what
DESK_A_SECOND = 25   # the older reads still ask in the rest of the minute: 140 Demo coins, a book of 20 about every 0.8 s
BTC_KEEP = 1500      # minutes of BTC kept: its move over 24 hours needs 1441; also the most Binance gives in one answer
BTC_LAG = 2          # shortcut: BTC's newest candle may be this many minutes behind the decision, because it is read
                     # once a minute on another thread; further behind counts as unknown
BACK_30D = 30 * DAY  # btc_30d_pct: the candle this long before the decision's, as tools/rule_test.TREND
OLD_RETRY_S = 600    # after asking for the candles of 30 days ago, no new ask for this long
HOUR, WILD_NEW, WILD_OLD = 3_600_000, 24, 720   # btc_wild: the last day's hourly moves against the 30 days before
HOURS_KEEP = WILD_NEW + WILD_OLD + 16   # 1h candles asked for: enough for it, with room
BTC_HOURS, SETTLEMENTS, FLOW_HOURS = 900, 90, 47   # what the entries of LiveInputs.entry_needs look back on
HOURS_RETRY_S = 60   # after asking for them, no new ask for this long
FLOW_MINUTES = 61    # assist.HISTORY: the candles buy_5, buy_60 and trade_size_5 come from (a test holds them equal)
FLOW_AFTER_S = 10    # a minute is used from this long after it closed: Binance still changed it for up to 6 s
# Live (bot.py) and Demo (tools/paper_lab.py) decide this many seconds
# after each 1m candle closed, so both decide on the same candles with the trade flow already read (FLOW_AFTER_S + reads)
DECIDE_AT_S = 35
assert DECIDE_AT_S > FLOW_AFTER_S
VOLUME_BUDGET_S = 3.0   # minute_volumes never takes longer; the round's entries must still go out in its minute
VOLUME_QUIET_S = 30     # after Binance ran over that budget, nothing is asked for this long
ACCEL_MINUTES = 66   # accel's baseline (60) and its two windows of 3; read right before each scan (weight 1 a coin)
FLOW_AT_ONCE = 6     # coins read at the same time: all are in some seconds later, and a round decides about 20 s on
RENAMED = {"PEPE": "1000PEPEUSDT"}   # Binance's futures name, where it is not the coin + USDT; ratios do not change
BOOK_LEVELS = 1000   # the most /fapi/v1/depth gives per side (weight 20 a call). A band it does not reach stays unknown.
DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"   # public BTC DVOL, as the downloader
PREMIUM_KEEP = 15    # closed 1m premium candles kept per coin
DVOL_EVERY_S = 3600
BOOK_EVERY_S = 100   # each coin's book about this often: a decision then has one under 2 minutes old
BOOK_FRESH_MS = 120_000   # as tools/extra_inputs.BOOK_FRESH: an older snapshot counts as unknown
BOOK_BANDS = (("book_imb_02", 0.002), ("book_imb_1", 0.01))   # within this share of the mid price
CB_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"   # as tools/download_binance.CB_URL; public
CB_SETTLE_S = 300    # a finished hour is read this long after it ended, as the downloader leaves it out until then
LLAMA_URL = "https://stablecoins.llama.fi/stablecoincharts/all"   # B49, as tools/download_binance.LLAMA_URL; public
STABLES = (1, 2)     # USDT, USDC
BYBIT_RATIO_URL = "https://api.bybit.com/v5/market/account-ratio"   # B49, as tools/download_binance.BYBIT_URL
DAY_FRESH = 3 * DAY  # as tools/extra_inputs.DAY_FRESH
DAILY_AFTER_S = 600  # a day's rows are asked for this long after the UTC day began, once
BYBIT_AT_ONCE = 8    # coins asked per round of the thread, so the day's asks are spread over a minute or two
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"   # item 4: where data/macro's day files come from; public
FRED = ("SP500", "VIXCLS", "DTWEXBGS", "DGS2", "DGS10", "DFF")   # the US rates too
FNG_URL = "https://api.alternative.me/fng/"   # as tools/download_binance.FNG_URL
MACRO_EVERY_S = 1800  # asked every half hour, two minutes past: the rows count from 00:00, 16:30 and 21:30 UTC
MACRO_DAYS = 40       # days asked for: enough for the moves over 5 rows, and a small answer
DATA = folder("data")   # the day files tools/refresh_daily.py keeps
MARKET_EVERY_S = 3600   # the day files are read again once an hour (they change once a day)
SOURCES = {"book": True, "coinbase": True, "daily": True, "macro": True, "market": True}   # job 7: Live (bot.py) and the paper lab


def symbol(inst_id: str) -> str:
    """Binance's futures symbol for the coin of an OKX instrument, for every Binance read (also crowd.py)."""
    base = inst_id.split("-")[0]
    return RENAMED.get(base, base + "USDT")


def next_read(now: float) -> float:
    """The first moment after `now` (seconds) that lies READ_AFTER_S past one of Binance's five-minute marks. Read at
    any other moment, a coin could hold the figure before for up to five minutes. Still one read per five minutes."""
    return ((now - READ_AFTER_S) // STEP_S + 1) * STEP_S + READ_AFTER_S


def wild(hours: Dict[int, float], ts: int) -> float:
    """B38, as tools/rule_test.btc_wild computes it from files: BTC's average hourly move (close to close) over the last
    24 full hours before ts, divided by that of the 30 days before them. hours: {hour's open ms: close}. NaN without
    the last hour or enough others."""
    end = ts // HOUR * HOUR   # the last full hour ends here
    closes = [hours.get(end - j * HOUR, math.nan) for j in range(WILD_NEW + WILD_OLD + 1, 0, -1)]
    moves = [abs(b / a - 1) if a > 0 and b > 0 else math.nan for a, b in zip(closes, closes[1:])]
    old, new = ([m for m in part if m == m] for part in (moves[:-WILD_NEW], moves[-WILD_NEW:]))
    if not (closes[-1] > 0 and len(new) >= WILD_NEW * 3 // 4 and len(old) >= WILD_OLD * 3 // 4 and sum(old) > 0):
        return math.nan
    return sum(new) / len(new) / (sum(old) / len(old))


def flow(minutes: List[Tuple[float, float, float]]) -> Dict[str, float]:
    """Buy_5 and buy_60 (the share of the volume that was bought, minus a half) and trade_size_5 (the average
    trade of the last 5 minutes against that of all of them), unsigned, as assist.features computes them from Binance's
    candles in training. minutes: (volume, bought volume, number of trades) of FLOW_MINUTES minutes, oldest first."""
    v, bought, n = ([m[k] for m in minutes] for k in (0, 1, 2))
    out = {name: sum(bought[-k:]) / sum(v[-k:]) - 0.5
           for name, k in (("buy_5", 5), ("buy_60", FLOW_MINUTES)) if sum(v[-k:]) > 0}
    size = lambda k: sum(v[-k:]) / sum(n[-k:]) if sum(n[-k:]) > 0 else math.nan  # noqa: E731
    if size(FLOW_MINUTES) > 0 and size(5) == size(5):
        out["trade_size_5"] = size(5) / size(FLOW_MINUTES)
    return out


def imbalance(bids: List[list], asks: List[list], limit: int = BOOK_LEVELS) -> Tuple[float, float]:
    """(book_imb_02, book_imb_1) of one order book, as tools/extra_inputs.book_depth computes them from Binance's
    bookDepth files: (bids - asks) / (bids + asks) in money within 0.2% and 1% of the mid price, unsigned. NaN for a
    band the book does not cover: a side that gave all `limit` levels and still ends inside it.
    bids, asks: [price, quantity] pairs, the best price first."""
    b, a = ([(float(p), float(q)) for p, q in side] for side in (bids, asks))
    if not b or not a:
        return math.nan, math.nan
    mid = (b[0][0] + a[0][0]) / 2
    out = []
    for _name, band in BOOK_BANDS:
        low, high = mid * (1 - band), mid * (1 + band)
        cut = (len(b) >= limit and b[-1][0] > low) or (len(a) >= limit and a[-1][0] < high)
        bought, sold = sum(p * q for p, q in b if p >= low), sum(p * q for p, q in a if p <= high)
        out.append(math.nan if cut or bought + sold <= 0 else (bought - sold) / (bought + sold))
    return out[0], out[1]


def day_row(days: List[int], ts: int) -> int:
    """B49, as tools/extra_inputs.day_row: the last day row stamped before ts's UTC day began, -1 when none is fresh."""
    today = ts // DAY * DAY
    i = bisect.bisect_left(days, today) - 1
    return i if i >= 0 and today - days[i] <= DAY_FRESH else -1


def _date(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def expected(name: str, ms: int) -> int:
    """Item 4: the day of the newest row the publish rule counts at ms (tools/extra_inputs.published), only days that
    get a row (B72: no weekend, no US holiday for FRED's series); 0 when none in the last ten days."""
    today = ms // DAY * DAY
    for k in range(11):
        d = today - k * DAY
        if xi.has_row(name, d) and xi.published(name, d) <= ms:
            return d
    return 0


def macro_closed(name: str, ms: int) -> bool:
    """The publication desk's calendar. Fed funds may have weekend observations."""
    if name == "fng":
        return False
    return not xi.has_row("usd" if name in ("usd", *xi.RATES) else "spx", ms)


def macro_schedule(name: str, ms: int) -> tuple:
    if macro_closed(name, ms):
        return "closed", None, None
    day = expected(name, ms // DAY * DAY + DAY - 1)
    if not day:
        return "waiting", None, None
    deadline = xi.published(name, day)
    return ("waiting" if ms < deadline else "due"), day, deadline


def next_day(now: float) -> float:
    """When the next UTC day's rows are asked for (seconds)."""
    return (now // 86_400 + 1) * 86_400 + DAILY_AFTER_S


def premium_at(minutes: Dict[int, float], ts: int) -> float:
    """The premium-index candle that closed at ts, in bps, as tools/extra_inputs.candidate_values. NaN when that
    candle was not read. A close of 0 is a real zero premium, not a failed read."""
    v = (minutes or {}).get(ts // M1 * M1 - M1, math.nan)
    return v * 1e4 if v == v else math.nan


def dvol_at(hours: Dict[int, float], ts: int) -> float:
    """Deribit BTC DVOL of the last whole hour at or before ts, as candidate_values (older than that window:
    unknown). The same series for every coin, because training reads only DVOL_BTC."""
    times = sorted(hours or ())
    i = bisect.bisect_right(times, ts - HOUR) - 1
    if i >= 0 and ts - times[i] <= 3 * HOUR:
        v = hours[times[i]]
        return v if v == v else math.nan
    return math.nan


def cb_premium(hours: Dict[int, float], upto: int, btc: Any, ts: int) -> float:
    """Coinbase's BTC-USD close of the last full hour at or before ts against Binance's BTCUSDT close at the end of
    that hour, in bps and unsigned, as tools/extra_inputs.candidate_values computes it from files (an hour that started
    more than 3 hours ago counts as unknown). NaN until the hour that ended last is among those read (upto: the start of
    the newest). hours: {start ms: Coinbase close}; btc: (first minute ms, Binance close per minute)."""
    at = max((t for t in hours if t <= ts - HOUR), default=0)
    t0, c = btc or (0, ())
    k = (at + HOUR - t0) // M1 - 1
    if upto < ts // HOUR * HOUR - HOUR or not at or ts - at > 3 * HOUR or not (0 <= k < len(c) and c[k] > 0):
        return math.nan
    return (hours[at] / c[k] - 1) * 1e4


class _Limited(Exception):
    """Binance answered "too many requests" (429) or blocked this address for a while (418)."""


class Share:
    """Binance's pause and the requests sent from this address by the readers in this process."""

    def __init__(self):
        self.lock = threading.Lock()
        self.asked, self.figures = deque(), deque()
        self.minute, self.used, self.total, self.quiet = -1, 0, 0, 0.0

    @staticmethod
    def weight(path: str, limit: int) -> int:
        if path.endswith("depth"):
            return 2 if limit <= 50 else 5 if limit <= 100 else 10 if limit <= 500 else 20
        return (1 if limit < 100 else 2 if limit < 500 else 5 if limit <= 1000 else 10) if path.endswith("lines") else 1

    def roll(self, now: float) -> None:
        if self.minute != now // 60:
            self.minute, self.used, self.total = now // 60, 0, 0
        for book in (self.asked, self.figures):
            while book and book[0] <= now - 300:
                book.popleft()

    def sent(self, now: float, cost: int, figures: bool, *, engine: bool = False) -> None:
        self.total += cost
        if figures:
            self.figures.append(now)
        if engine:
            self.used += cost
            if figures:
                self.asked.append(now)

    def reply(self, clock: Callable[[], float], minute: int, response: Any) -> Optional[int]:
        used = (getattr(response, "headers", None) or {}).get("X-MBX-USED-WEIGHT-1M")
        try:
            weight = int(used) if used is not None else None
        except (ValueError, TypeError):
            weight = None
        with self.lock:
            now = clock()
            if getattr(response, "status_code", 200) in (418, 429):
                self.quiet = max(self.quiet, now + LIMITED_S)
            if weight is not None and minute == now // 60:
                self.roll(now)
                self.total = max(self.total, weight)
                return weight
        return None


BINANCE_SHARE = Share()


def _last(times: List[int], ts: int, fresh: int) -> int:
    """Index of the last row at or before ts, or -1 when there is none or it is older than `fresh`."""
    i = bisect.bisect_right(times, ts) - 1
    return i if i >= 0 and ts - times[i] <= fresh else -1


def lookup(src: Dict[str, Any], ts: int) -> Dict[str, float]:
    """The values at decision moment ts (ms), unsigned, computed as tools/extra_inputs.lookup computes them from
    files (tests/test_live_inputs.py holds the two against each other). src: {"btc": (first minute ms, close per
    minute), "btc_old": {minute ms: close} around 30 days ago, "btc_hours": {hour ms: close} of the last month,
    "funding": (times, bps), "oi": (times, coins), "crowd": (time, long/short ratio),
    "flow": {minute ms: (volume, bought volume, trades)} of this coin,
    "book": ((snapshot ms, book_imb_02, book_imb_1), oldest first),
    "premium": {minute open ms: premium-index close} of this coin,
    "premium_ms": {minute open ms: when that candle was read}, "dvol": {hour start ms: BTC DVOL close},
    "cb": ({hour start ms: Coinbase close}, the newest hour's start),
    "stable": (day ms list, USDT + USDC), "bybit": (day ms list, buy share) of this coin,
    "macro": the day series as tools/extra_inputs.macro gives them}; any may miss."""
    out: Dict[str, float] = xi.macro_values(src.get("macro") or {}, ts)   # item 4: the trainer's own function
    from engine.market.input_registry import snapshot
    out.update(snapshot(src, ts, xi, live=True))
    got = src.get("flow") or {}
    minutes = [got.get(ts - k * M1) for k in range(FLOW_MINUTES, 0, -1)]   # every minute up to the decision
    if None not in minutes:
        out.update(flow(minutes))
    seen = [s for s in src.get("book") or () if s[0] < ts]   # taken before the decision, as in training
    if seen and ts - seen[-1][0] <= BOOK_FRESH_MS:
        for (name, _band), v in zip(BOOK_BANDS, seen[-1][1:]):
            if v == v:
                out[name] = v
                out[name + "_ms"] = seen[-1][0]   # when that book was read
    v = premium_at(src.get("premium"), ts)
    if v == v:
        out["premium_bps"] = v
        read = (src.get("premium_ms") or {}).get(ts // M1 * M1 - M1)
        if read:
            out["premium_bps_ms"] = read   # when the candle was read, not the decision minute
    v = dvol_at(src.get("dvol"), ts)
    if v == v:
        out["dvol"] = v
        out["dvol_ms"] = max(t for t in src["dvol"] if t <= ts - HOUR) + HOUR
    days, vals = src.get("stable") or ([], [])
    i = day_row(days, ts)
    back = dict(zip(days, vals)).get(days[i] - 7 * DAY) if i >= 0 else None
    if i >= 0 and back:
        out["stable_7d_pct"] = (vals[i] / back - 1) * 100
    days, vals = src.get("bybit") or ([], [])
    i = day_row(days, ts)
    if i >= 0:
        out["by_long"] = vals[i] - 0.5
    if src.get("cb"):
        v = cb_premium(*src["cb"], src.get("btc"), ts)
        if v == v:
            out["cb_premium_bps"] = v
    t0, c = src.get("btc") or (0, ())
    k = (ts - t0) // M1 - 1   # the candle that closed at the decision moment
    if 0 < k - (len(c) - 1) <= BTC_LAG:
        k = len(c) - 1
    for name, back in (("btc_15_bps", 15), ("btc_60_bps", 60)):
        if 0 <= k - back and k < len(c) and c[k - back] > 0:
            out[name] = (c[k] / c[k - back] - 1) * 1e4
    for name, back in (("btc_4h_pct", 240), ("btc_24h_pct", 1440)):   # for the model over all strategies, as
        if 0 <= k - back and k < len(c) and c[k - back] > 0:          # tools/rule_test.btc_move writes them
            out[name] = (c[k] / c[k - back] - 1) * 100
    if 0 <= k < len(c):
        then = (src.get("btc_old") or {}).get(t0 + k * M1 - BACK_30D)
        if then and then > 0:
            out["btc_30d_pct"] = (c[k] / then - 1) * 100
    if src.get("btc_hours"):
        v = wild(src["btc_hours"], ts)
        if v == v:
            out["btc_wild"] = v
    times, rates = (src.get("funding") or ((), ()))[:2]   # the trainer's rows also carry stated interval hours
    i = _last(times, ts, FRESH["funding"])
    if i >= 0:
        out["funding_bps"] = rates[i]
    times, oi = src.get("oi") or ((), ())
    i = _last(times, ts, FRESH["metrics"])
    if i >= 0:
        for name, back in (("oi_1h_pct", 60 * M1), ("oi_24h_pct", DAY)):
            j = _last(times, times[i] - back, FRESH["metrics"])   # back from the figure's own time, as the trainer does
            if j >= 0 and oi[j] > 0:
                out[name] = (oi[i] / oi[j] - 1) * 100
    at, ratio = src.get("crowd") or (0, 0.0)
    if ratio > 0 and 0 <= ts - at <= FRESH["metrics"]:
        out["long_short"] = math.log(ratio)   # above 0: more accounts long than short
    return out


class LiveInputs:
    """Reads the sources for the watched coins in the background; extra() answers from what was read."""

    def __init__(self, get: Callable[..., Any] = source_links.get, clock: Callable[[], float] = time.time,
                 log: Optional[Callable[..., None]] = None, book: bool = False, coinbase: bool = False,
                 daily: bool = False, macro: bool = False, keep: Optional[Path] = None, market: bool = False,
                 data: Path = DATA):
        self._get, self._clock, self.log = get, clock, log
        self._binance = BINANCE_SHARE if clock is time.time else Share()
        self.book = book   # read the order books too, for the signal_row lines
        self.coinbase = coinbase   # and Coinbase's hourly closes, for the same lines
        self._cb: Optional[Tuple[Dict[int, float], int]] = None   # ({hour start ms: close}, the newest start)
        self._cb_next = 0.0
        self.daily = daily   # and once a day the stablecoins and Bybit's long share, for the same lines
        self._stable: Tuple[List[int], List[float]] = ([], [])
        self._stable_next = 0.0
        self._bybit: Dict[str, Tuple[List[int], List[float]]] = {}
        self._bybit_next: Dict[str, float] = {}
        self.macro, self.keep = macro, keep   # item 4: the US day series and Fear & Greed; keep: Live's data folder
        self._macro: Dict[str, tuple] = {}
        self._macro_next = 0.0
        self._macro_told: set = set()
        self.market, self._data = market, Path(data)   # the ETF and Coin Metrics day files
        self._market: Optional[tuple] = None
        self._registry_sources: dict = {}
        self._market_next = 0.0
        self._lock = threading.Lock()
        self._own, self._own_wanted, self._own_coins, self._own_held = None, {}, [], {}   # its reader, what may trade where, what is held
        self._own_hour, self._own_next, self._own_idle, self._own_cb_quiet, self._own_told = 0, 0.0, 0.0, 0.0, None
        self._own_used = 0, 0   # (minute, weight) of its reads alone
        self._used = 0, 0   # (minute, weight): what Binance says this address used in it, by every program on this PC
        self._watch: List[str] = []
        self._btc: Tuple[int, List[float]] = (0, [])
        self._old: Dict[int, float] = {}   # BTC's closes around 30 days ago
        self._old_next = 0.0
        self._hours: Dict[int, float] = {}   # BTC's hourly closes of the last month
        self._hours_next = 0.0
        self._coins: Dict[str, Dict[str, Any]] = {}   # OKX instrument -> its sources and "next": when to read again
        self._flow: Dict[str, Dict[int, Tuple[float, float, float]]] = {}   # OKX instrument -> its last minutes
        self._volume_cache: Dict[str, Dict[int, float]] = {}
        self._volume_unlisted: Dict[str, float] = {}
        self._volume_attempted: Dict[str, float] = {}
        self._volume_frozen: Dict[int, Dict[str, Dict[int, float]]] = {}
        self._flow_turn = 0
        self._volume_quiet_until = 0.0
        self.entry_needs: frozenset = frozenset()   # "btc", "flow", "funding": what a switched-on entry reads through entry_rows
        self._flow_hours: Dict[str, Dict[int, Tuple[float, float]]] = {}   # OKX instrument -> {hour ms: (volume, bought)}
        self._flow_hours_next: Dict[str, float] = {}
        self._flow_done: Dict[str, int] = {}   # OKX instrument -> the minute mark it was last read at
        self._books: Dict[str, tuple] = {}   # OKX instrument -> its last few (ms, book_imb_02, book_imb_1)
        self._premium: Dict[str, Dict[int, float]] = {}   # OKX instrument -> closed premium candles
        self._premium_ms: Dict[str, Dict[int, int]] = {}   # the same candles -> when they were read
        self._premium_done: Dict[str, int] = {}   # OKX instrument -> the minute mark last asked
        self._dvol: Dict[int, float] = {}   # hour start ms -> BTC DVOL close
        self._dvol_next = 0.0
        self._book_next: Dict[str, float] = {}   # OKX instrument -> when its book is due again
        self._book_asked = 0.0
        self._quiet_until = 0.0
        self._told: Dict[str, float] = {}   # per source, so one failing source never hides another's line
        self.errors: Dict[str, int] = {}    # failed reads per source this run, for the stop recap
        self._frozen: Dict[int, tuple] = {}   # decision moment ms -> (frozen at ms, {inst_id: values})
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def watch(self, inst_ids) -> None:
        with self._lock:
            self._watch = list(dict.fromkeys(i for i in inst_ids if i))

    def freeze(self, ts: int, inst_ids) -> Dict[str, Dict[str, float]]:
        """Every listed coin's values at decision moment ts, read once at the decision slot. From now on extra()
        at ts answers from this snapshot (an unlisted coin: nothing), never with what arrived later."""
        got = {i: self._lookup(i, ts) for i in inst_ids}
        with self._lock:
            self._frozen[ts] = (int(self._clock() * 1000), got)
            for old in sorted(self._frozen)[:-3]:   # the shadow may still read the minute before
                del self._frozen[old]
        return got

    def extra(self, inst_id: str, ts: int) -> Dict[str, float]:
        """What is known for this coin at decision moment ts; never waits and never goes online. B244: a frozen
        moment answers from its snapshot."""
        with self._lock:
            if ts in self._frozen and inst_id in self._frozen[ts][1]:   # else (a coin added later): point in time
                return dict(self._frozen[ts][1][inst_id])
        return self._lookup(inst_id, ts)

    def _lookup(self, inst_id: str, ts: int) -> Dict[str, float]:
        with self._lock:
            src = {"btc": self._btc, "btc_old": self._old, "btc_hours": self._hours, "flow": self._flow.get(inst_id),
                   "book": self._books.get(inst_id), "premium": self._premium.get(inst_id),
                   "premium_ms": self._premium_ms.get(inst_id), "dvol": self._dvol,
                   "cb": self._cb, "stable": self._stable,
                   "bybit": self._bybit.get(inst_id), "macro": self._macro, "market": self._market,
                   **self._registry_sources,
                   **(self._coins.get(inst_id) or {})}
        return lookup(src, ts)

    def entry_rows(self, kind: str, inst_id: str, start: int, end: int) -> List[Dict[str, float]]:
        """What the researched entries read beside OKX's candles, rows with start <= ts < end, as model_entries.reader gives
        it to the replay. Only what the reading threads already hold: never waits, never goes online."""
        with self._lock:
            if kind == "btc":   # 4h closes, from BTC's hourly ones
                rows = [{"ts": ts - 3 * HOUR, "c": c} for ts, c in self._hours.items() if ts % (4 * HOUR) == 3 * HOUR]
            elif kind == "flow":
                rows = [{"ts": ts, "vol": vol, "tb": tb} for ts, (vol, tb) in self._flow_hours.get(inst_id, {}).items()]
            else:
                rows = [{"ts": ts, "rate": rate} for ts, rate in zip(*(self._coins.get(inst_id) or {}).get(kind, ((), ())))]
        return sorted((r for r in rows if start <= r["ts"] < end), key=lambda r: r["ts"])

    # ---------- B443: the strategies with rules on whole hours, days and weeks (engine/strategies/new_rules.py)
    # Its reads have a thread of their own (_run_own): a decision, an exit and the older inputs never wait for them.
    def _own_reader(self):
        with self._lock:
            if self._own is None:
                from engine.market import new_inputs

                self._own = new_inputs.Live(self._data, new_inputs.home(self._data), self._own_rows, self._own_coinbase, clock=self._clock)
            return self._own

    def _own_rows(self, path: str, **params: Any) -> Optional[list]:
        """_rows with a place in Binance's minute: it waits while this address is close to its limit or its own share is used, and "too many requests" starts the quiet time of
        every read here."""
        weight = 1 if params.get("limit", 0) < 100 or not path.endswith("lines") else 2 if params["limit"] < 500 else 5
        while True:
            now = self._clock()
            if now < max(self._quiet_until, self._binance.quiet) or self._stop.is_set():
                raise _Limited(path)
            minute = int(now // 60)
            with self._lock:
                used = self._used[1] if self._used[0] == minute else 0
                own = self._own_used[1] if self._own_used[0] == minute else 0
                if own + weight <= OWN_MINUTE and used + weight + DESK_A_SECOND * (60 - now % 60) <= OWN_TOP:
                    self._used, self._own_used = (minute, used + weight), (minute, own + weight)
                    break
            self._stop.wait(0.25)
        try:
            return self._rows(path, **params)
        except _Limited:
            self._quiet_until = max(self._quiet_until, self._clock() + LIMITED_S)
            raise

    def _own_coinbase(self) -> list:
        """Coinbase's limit says nothing about Binance: its own pause."""
        now = self._clock()
        if now < self._own_cb_quiet:
            raise _Limited(CB_URL)
        r = self._get(CB_URL, params={"granularity": 3600}, timeout=4)
        if getattr(r, "status_code", 200) in (418, 429):
            self._own_cb_quiet = self._cb_next = now + LIMITED_S
            raise _Limited(CB_URL)
        return r.json()

    def own_need(self, inst_ids, wanted) -> None:
        """The markets and the strategies {name: its settings} that may trade. Said every minute; the thread reads them just after each hour."""
        with self._lock:
            self._own_coins, self._own_wanted = [symbol(i) for i in inst_ids], wanted

    def own_held(self, held) -> None:
        """The open positions of these strategies, (instrument, strategy): read first, and again until their hour is in."""
        got: Dict[str, set] = {}
        for inst_id, name in held:
            got.setdefault(symbol(inst_id), set()).add(name)
        with self._lock:
            self._own_held = got

    def refresh_own(self) -> None:
        """One look of the thread: what the closed hour still misses; between two hours the coins that were never read and Sunday's list."""
        now = self._clock()
        cutoff, since = int(now) // 3600 * HOUR, now % 3600
        with self._lock:
            wanted, coins, held = self._own_wanted, self._own_coins, self._own_held
        if now < self._quiet_until or since < FLOW_AFTER_S or not (wanted or held):
            return
        from engine.strategies import new_rules

        reader = self._own_reader()

        def due(names):
            needs = {coin: new_rules.reads(coin, {*some, *wanted}) for coin, some in names.items()}
            return {coin: need for coin, need in needs.items() if need is not None and reader.missing(coin, cutoff) & {"hours", *need}}

        if cutoff != self._own_hour or now >= self._own_next:
            first = cutoff != self._own_hour
            self._own_hour, self._own_next = cutoff, now + OWN_RETRY_S
            if some := due(held):
                reader.refresh(list(some), cutoff, some)
            if first and since < 60 and "max_day_momentum" in wanted and (why := reader.list_week(cutoff)):
                self._note("max_day_momentum_silent", decision_ms=cutoff, reason=f"no list this week: {why}")
            if since < 60 and (some := due(dict.fromkeys(coins, ()))):      # later nobody decides on this hour any more
                reader.refresh(list(some), cutoff, some)
            left = sorted({**due(held), **(due(dict.fromkeys(coins, ())) if since < 60 else {})})
            if left and (cutoff, left) != self._own_told:
                self._own_told = cutoff, left
                self._note("own_hours_incomplete", decision_ms=cutoff, late=left, failed=sorted(map(str, reader.failed))[:20])
        elif wanted and 120 <= since <= 3480 and now >= self._own_idle:
            self._own_idle = now + 5
            never = [coin for coin in coins if new_rules.reads(coin, wanted) is not None]
            if reader.warm(never, cutoff, {coin: new_rules.reads(coin, wanted) for coin in never}) is None and "max_day_momentum" in wanted:
                from engine.market import new_inputs

                if why := reader.choose_week(new_inputs.still_ranked(self._data, int(now * 1000)), int(now * 1000)):
                    self._note("own_week_wait", reason=f"asked again in ten minutes: {why}")

    def own_signals(self, inst_id: str, names, cutoff: int, price: float):
        """({strategy: (side, {setting: plan})}, the strategies whose inputs are not all there) at this closed hour. price: this exchange's close."""
        from engine.strategies import new_rules

        wanted = {name: self._own_wanted[name] for name in sorted(names) if name in self._own_wanted}
        coin = self._own_reader().coin(symbol(inst_id), cutoff) if wanted else None
        if coin is None:
            return {}, set(wanted)
        found, unknown = {}, set()
        for name, exits in wanted.items():
            for exit_id in exits:
                entry, known = new_rules.latest(name, coin, new_rules.settings_of(name, exit_id))
                if entry is not None:
                    found.setdefault(name, {})[exit_id] = entry
                elif not known:
                    unknown.add(name)
        return new_rules.hits(coin, found, price), unknown - found.keys()

    def own_exit(self, inst_id: str, strategy: str, exit_id: str, side: str, opened_ms: int, cutoff: int) -> Optional[str]:
        """Why this closed hour ends the position, or None. Raises when the hour is not in: the caller waits, the stop stays in force."""
        from engine.strategies import new_rules

        reader, name = self._own_reader(), symbol(inst_id)
        coin = reader.coin(name, cutoff)
        if coin is None:
            raise ValueError("the just-ended hour is not in for this strategy's exit")
        why = new_rules.bar_exit(strategy, side, coin, opened_ms, new_rules.settings_of(strategy, exit_id))
        if why is None and strategy in new_rules.EXIT_READS and (gone := sorted(reader.missing(name, cutoff) & {*new_rules.READS[strategy]})):
            raise ValueError(f"no {' and no '.join(gone)} for the just-ended hour of this strategy's exit")
        return why

    def _keep_flow_hours(self, inst_id: str, minutes: Dict[int, Tuple[float, float, float]], now: float) -> None:
        """Volume and bought volume per whole hour, out of the minutes just read. Hours from before the start, or a gap, take
        one request; a failed one is tried again after ten minutes."""
        last = int((now - FLOW_AFTER_S) * 1000) // HOUR * HOUR - HOUR
        kept = {ts: row for ts, row in self._flow_hours.get(inst_id, {}).items() if ts > last - (FLOW_HOURS + 1) * HOUR}
        part = [minutes.get(last + k * M1) for k in range(60)]
        if None not in part:
            kept[last] = sum(p[0] for p in part), sum(p[1] for p in part)
        with self._lock:
            self._flow_hours[inst_id] = kept
        if (all(last - k * HOUR in kept for k in range(FLOW_HOURS)) or now < self._flow_hours_next.get(inst_id, 0)):
            return
        self._flow_hours_next[inst_id] = now + 600
        rows = self._rows("/fapi/v1/klines", symbol=symbol(inst_id), interval="1h", limit=FLOW_HOURS + 2) or []
        with self._lock:
            self._flow_hours[inst_id] = {**{int(r[0]): (float(r[5]), float(r[9])) for r in rows if int(r[0]) <= last}, **kept}

    def _looked_up(self) -> None:
        """Another reader may have got the refusal during the lookup of a changed link. The first link has no lookup and goes as ever."""
        if self._clock() < self._binance.quiet:
            raise _Limited(API)

    def _json(self, path: str, **params: Any) -> Any:
        share = self._binance
        with share.lock:
            now = self._clock()
            if now < share.quiet:
                raise _Limited(path)
            share.roll(now)
            minute = int(share.minute)
            share.sent(now, share.weight(path, int(params.get("limit", 500))), path.startswith("/futures/data/"))
        r = self._get(API + path, params=params, timeout=4, **({"looked_up": self._looked_up} if self._get is source_links.get else {}))
        used = share.reply(self._clock, minute, r)
        if getattr(r, "status_code", 200) in (418, 429):
            raise _Limited(path)
        if used is not None:
            with self._lock:
                self._used = minute, max(used, self._used[1] if self._used[0] == minute else 0)
        return r.json()

    def _rows(self, path: str, **params: Any) -> Optional[list]:
        rows = self._json(path, **params)
        return rows if isinstance(rows, list) else None   # e.g. {"code": -1121, "msg": "Invalid symbol."}

    def _read_btc(self, now: float) -> None:
        t0, kept = self._btc
        missing = (int(now * 1000) // M1 * M1 - (t0 + len(kept) * M1)) // M1   # closed minutes not in yet
        if kept and missing <= 0:
            return
        # the first time a whole day, after that only the new minutes (plus the running one and one of overlap)
        limit = BTC_KEEP if not kept or missing + 2 >= BTC_KEEP else missing + 2
        rows = self._rows("/fapi/v1/klines", symbol="BTCUSDT", interval="1m", limit=limit) or []
        done = [r for r in rows if int(r[6]) < now * 1000]   # without the minute that is still running
        if not done or int(done[-1][0]) - int(done[0][0]) != (len(done) - 1) * M1:
            return   # nothing closed, or a gap: a list index must be a minute
        first, new = int(done[0][0]), [float(r[4]) for r in done]
        if not kept or limit == BTC_KEEP:   # the first answer, or a whole day read again after a long pause
            t0, merged = first, new
        elif t0 <= first <= t0 + len(kept) * M1:   # it continues or overlaps what is kept: splice it on
            merged = kept[:(first - t0) // M1] + new
            t0, merged = t0 + max(0, len(merged) - BTC_KEEP) * M1, merged[-BTC_KEEP:]
        else:   # a hole between what is kept and this answer: drop it all, the next round reads the whole day again
            t0, merged = 0, []
        with self._lock:
            self._btc = (t0, merged)

    def _read_old(self, now: float) -> None:
        """BTC's 1m closes from just before 30 days ago on: about a day of them in one request, so one ask a day."""
        want = (int(now * 1000) // M1 - 1) * M1 - BACK_30D   # 30 days before the candle that closed last
        if self._old and min(self._old) <= want - BTC_LAG * M1 and want < max(self._old):
            return
        if now < self._old_next:
            return
        self._old_next = now + OLD_RETRY_S
        rows = self._rows("/fapi/v1/klines", symbol="BTCUSDT", interval="1m", startTime=want - 10 * M1,
                          limit=BTC_KEEP) or []
        got = {int(r[0]): float(r[4]) for r in rows}
        with self._lock:
            self._old = got

    def _read_hours(self, now: float) -> None:
        """BTC's 1h closes of the last month, asked again once an hour has closed: one request."""
        if int(now * 1000) // HOUR * HOUR - HOUR in self._hours or now < self._hours_next:
            return
        self._hours_next = now + HOURS_RETRY_S
        rows = self._rows("/fapi/v1/klines", symbol="BTCUSDT", interval="1h",
                          limit=BTC_HOURS if "btc" in self.entry_needs else HOURS_KEEP) or []
        got = {int(r[0]): float(r[4]) for r in rows if int(r[6]) < now * 1000}   # without the hour still running
        if got:
            with self._lock:
                self._hours = got

    def _read_coinbase(self, now: float) -> None:
        """Coinbase's last hourly candles, asked once an hour has ended CB_SETTLE_S ago. Its own pause after "too
        many requests": Coinbase's limit says nothing about Binance. Never raises."""
        newest = (int(now) - CB_SETTLE_S) // 3600 * HOUR - HOUR   # the start of the newest hour that is settled
        if not self.coinbase or now < self._cb_next or (self._cb and self._cb[1] >= newest):
            return
        self._cb_next = now + HOURS_RETRY_S
        try:
            r = self._get(CB_URL, params={"granularity": 3600}, timeout=4)
            if getattr(r, "status_code", 200) == 429:
                self._cb_next = now + LIMITED_S
                raise OSError("too many requests")
            rows = r.json()   # [[time s, low, high, open, close, volume], ...], newest first, the running hour too
            hours = {int(x[0]) * 1000: float(x[4]) for x in rows if int(x[0]) + 3600 + CB_SETTLE_S <= now}
            if hours:
                with self._lock:
                    self._cb = (hours, max(hours))
        except Exception as e:  # noqa: BLE001  logged only; asked again later
            self._tell(now, e, "Coinbase")

    def _read_market(self, now: float) -> None:
        """The ETF and Coin Metrics day files from disk, once an hour; a missing file is
        empty (its inputs NaN)."""
        if not self.market or now < self._market_next:
            return
        self._market_next = now + MARKET_EVERY_S
        try:
            got = (xi.etf_flows(self._data), xi.onchain(self._data))
            from engine.market.input_registry import sources
            extra = sources(self._data, xi)
            with self._lock:
                self._market = got
                self._registry_sources = extra
        except Exception as e:  # noqa: BLE001
            self._tell(now, e, "day files")

    def _read_daily(self, now: float) -> None:
        """Once a day the stablecoins, and a few coins' Bybit long share per call. Errors wait an hour and are
        logged; Binance's reads go on whatever happens here."""
        if not self.daily:
            return
        if now >= self._stable_next:
            self._stable_next = now + 3600
            try:
                total: Dict[int, float] = {}
                for k, cid in enumerate(STABLES):
                    rows = self._get(LLAMA_URL, params={"stablecoin": cid}, timeout=10).json()
                    got = {int(r["date"]) * 1000: float(r["totalCirculatingUSD"]["peggedUSD"]) for r in rows
                           if (r.get("totalCirculatingUSD") or {}).get("peggedUSD") is not None}
                    total = got if not k else {t: v + got[t] for t, v in total.items() if t in got}
                with self._lock:
                    self._stable = (sorted(total), [total[t] for t in sorted(total)])
                self._stable_next = next_day(now)
            except Exception as e:  # noqa: BLE001
                self._tell(now, e, "DefiLlama")
        with self._lock:
            due = [i for i in self._watch if now >= self._bybit_next.get(i, 0)][:BYBIT_AT_ONCE]
        for inst_id in due:
            self._bybit_next[inst_id] = now + 3600
            try:
                got = self._get(BYBIT_RATIO_URL, params={"category": "linear", "symbol": symbol(inst_id), "period": "1d",
                                                        "limit": 10}, timeout=4).json()
                if got.get("retCode") != 0:   # a coin Bybit does not list: asked again the next day
                    self._bybit_next[inst_id] = next_day(now)
                    continue
                rows = sorted((int(r["timestamp"]), float(r["buyRatio"])) for r in got["result"].get("list") or [])
                with self._lock:
                    self._bybit[inst_id] = ([t for t, _v in rows], [v for _t, v in rows])
                self._bybit_next[inst_id] = next_day(now)
            except Exception as e:  # noqa: BLE001
                self._tell(now, e, "Bybit")

    def _read_coin(self, inst_id: str, now: float) -> None:
        sym = symbol(inst_id)   # Binance's own name (1000PEPEUSDT); the account ratio, funding and OI change are
        #                         ratios, so 1000 coins a unit changes none of them
        got: Dict[str, Any] = {"next": next_read(now)}
        crowd = self._rows("/futures/data/globalLongShortAccountRatio", symbol=sym, period="5m", limit=1)
        if crowd is None:   # Binance does not list this coin
            got["next"] = now + UNLISTED_S
        else:
            if crowd:
                got["crowd"] = (int(crowd[-1]["timestamp"]), float(crowd[-1]["longShortRatio"]))
            oi = sorted((int(r["timestamp"]), float(r["sumOpenInterest"])) for r in
                        self._rows("/futures/data/openInterestHist", symbol=sym, period="5m", limit=290) or [])
            got["oi"] = ([t for t, _v in oi], [v for _t, v in oi])
            fr = sorted((int(r["fundingTime"]), float(r["fundingRate"]) * 1e4) for r in
                        self._rows("/fapi/v1/fundingRate", symbol=sym,
                                   limit=SETTLEMENTS if "funding" in self.entry_needs else 3) or [])
            got["funding"] = ([t for t, _v in fr], [v for _t, v in fr])
        with self._lock:
            self._coins[inst_id] = got

    def _read_macro(self, now: float) -> None:
        """Item 4: FRED's three day series and Fear & Greed; a source that fails is asked again in half an hour, the
        others are kept."""
        if not self.macro or now < self._macro_next:
            return
        self._macro_next = (now // MACRO_EVERY_S + 1) * MACRO_EVERY_S + 120
        since = time.strftime("%Y-%m-%d", time.gmtime(now - MACRO_DAYS * 86_400))
        got: Dict[str, tuple] = {}
        for series in (*FRED, "FEARGREED"):
            try:
                if series == "FEARGREED":   # in the shape of the downloader's file
                    rows = sorted(self._get(FNG_URL, params={"limit": MACRO_DAYS}, timeout=10).json()["data"],
                                  key=lambda r: int(r["timestamp"]))
                    lines = ["observation_date,FEARGREED", *(f"{_date(int(r['timestamp']) * 1000)},{r['value']}" for r in rows)]
                else:
                    lines = self._get(FRED_URL, params={"id": series, "cosd": since}, timeout=10).text.splitlines()
                one = xi.day_series(lines)
                if one is None or not one[1]:
                    raise ValueError(f"no {series} rows in the answer")
                got[one[0]] = one[1:]
                if self.keep is not None and series in FRED:
                    self._keep(series, one[1], one[2])
            except Exception as e:  # noqa: BLE001  that series only
                self._tell(now, e, "FRED" if series in FRED else "alternative.me")
        with self._lock:
            old, self._macro = self._macro, {**self._macro, **got}
        ms = int(now * 1000)
        for name, (days, _vals, counts) in got.items():
            if old.get(name) and days[-1] > old[name][0][-1]:
                self._note("macro_row", series=name, day=_date(days[-1]))   # when a new row is first seen
            phase, want, _ = macro_schedule(name, ms)
            i = bisect.bisect_right(counts, ms) - 1
            if phase == "due" and (i < 0 or days[i] < want) and (name, want) not in self._macro_told:
                self._macro_told.add((name, want))
                self._note("macro_late", series=name, day=_date(want), using=_date(days[i]) if i >= 0 else None)

    def _keep(self, series: str, days: List[int], vals: List[float]) -> None:
        """Adds the rows newer than the file's last one to keep/macro/<series>.csv, in FRED's own shape (B106: or to the
        file already there for it, as the analyst's FRED_DGS2.csv, so one file per series grows)."""
        if not days:
            return
        f = next(iter(sorted((Path(self.keep) / "macro").glob(f"*{series}.csv"))), Path(self.keep) / "macro" / f"{series}.csv")
        with append_csv(f, newline="\n") as fh:
            fh.seek(0)
            lines = fh.read().splitlines()
            last = lines[-1].split(",")[0] if len(lines) > 1 else ""
            new = "".join(f"{_date(d)},{v:.10g}\n" for d, v in zip(days, vals) if _date(d) > last)
            if new:
                fh.write(("" if lines else f"observation_date,{series}\n") + new)

    def _keep_book(self, inst_id: str, snap: tuple) -> None:
        """Job 7: one book snapshot added to keep/live_book/<coin>/<UTC day>.csv. A write that fails is skipped."""
        try:
            f = Path(self.keep) / "live_book" / inst_id.split("-")[0] / f"{_date(snap[0])}.csv"
            f.parent.mkdir(parents=True, exist_ok=True)
            with append_csv(f, newline="\n") as fh:
                head = "ms,book_imb_02,book_imb_1\n" if not fh.tell() else ""
                fh.write(head + ",".join([str(snap[0]), *("" if v != v else f"{v:.6g}" for v in snap[1:])]) + "\n")
        except Exception:  # noqa: BLE001  history only: the bot never notices
            pass

    def _note(self, event: str, **data: Any) -> None:
        if self.log is not None:
            try:
                self.log(event, **data)
            except Exception:  # noqa: BLE001
                pass

    def _tell(self, now: float, e: Exception, source: str = "Binance") -> None:
        self.errors[source] = self.errors.get(source, 0) + 1
        if self.log is not None and now - self._told.get(source, 0.0) >= 300:   # at most one line per source in 5 min
            self._told[source] = now
            try:
                self.log("live_inputs_error", message=f"model inputs from {source} not read: {type(e).__name__}: {e}"[:200])
            except Exception:  # noqa: BLE001
                pass

    def refresh(self) -> int:
        """One round: BTC's last candles, then every watched coin that is due. Returns how many coins were tried.
        Never raises: whatever goes wrong is logged and tried again later; figures that are not renewed age out."""
        now, n = self._clock(), 0
        if now < self._quiet_until:
            return 0
        try:
            self._read_btc(now)
            for read in (self._read_old, self._read_hours, self._read_coinbase, self._read_daily, self._read_macro,
                         self._read_market):   # last, from disk
                try:
                    read(now)
                except _Limited:
                    raise
                except Exception as e:  # noqa: BLE001  logged-only figures: the model's own inputs still get read
                    self._tell(now, e)
            with self._lock:
                due = [i for i in self._watch if now >= (self._coins.get(i) or {}).get("next", 0)]
            for inst_id in due:
                if n and self._stop.wait(0.2):   # about ten requests a second at most
                    break
                n += 1
                try:
                    self._read_coin(inst_id, now)
                except _Limited:
                    raise
                except Exception as e:  # noqa: BLE001  this coin only: the others still get their turn
                    with self._lock:
                        self._coins[inst_id] = {**(self._coins.get(inst_id) or {}), "next": now + 60}
                    self._tell(now, e)
        except Exception as e:  # noqa: BLE001  model inputs must never hurt the bot
            if isinstance(e, _Limited):
                self._quiet_until = now + LIMITED_S
            self._tell(now, e)
        return n

    def _read_flow(self, inst_id: str, now: float, mark: int) -> None:
        """One coin's last candles; only minutes that closed FLOW_AFTER_S or more before `now` are kept."""
        if now < self._quiet_until or self._stop.is_set():
            return
        try:
            rows = self._rows("/fapi/v1/klines", symbol=symbol(inst_id), interval="1m", limit=FLOW_MINUTES + 2)
            got = {int(r[0]): (float(r[5]), float(r[9]), float(r[8])) for r in rows or []
                   if int(r[6]) + FLOW_AFTER_S * 1000 <= now * 1000}
            with self._lock:
                self._flow[inst_id] = got
                self._remember_volumes(inst_id, rows, now)
                self._flow_done[inst_id] = mark + (0 if rows is not None else UNLISTED_S // 60)
            if rows and "flow" in self.entry_needs:
                self._keep_flow_hours(inst_id, got, now)
        except Exception as e:  # noqa: BLE001  this coin only: asked again a minute later
            if isinstance(e, _Limited):
                self._quiet_until = now + LIMITED_S
            with self._lock:
                self._flow_done[inst_id] = mark
            self._tell(now, e)

    @staticmethod
    def _closed_volumes(rows, end):
        for row in rows or ():
            try:
                minute, close, volume = int(row[0]), int(row[6]), float(row[5])
            except (TypeError, ValueError, IndexError):
                continue
            if (minute % M1 == 0 and close == minute + M1 - 1
                    and end - 2 * ACCEL_MINUTES * M1 <= minute < end and 0 <= volume < math.inf):
                yield minute, volume

    def _remember_volumes(self, inst_id, rows, now):
        """Keep verified, settled Binance minutes, including the overlap from the preceding flow reads."""
        volumes = self._volume_cache.setdefault(inst_id, {})
        end = int((now - FLOW_AFTER_S) * 1000) // M1 * M1
        for minute, volume in self._closed_volumes(rows, end):
            volumes.setdefault(minute, volume)
        self._volume_cache[inst_id] = {minute: volume for minute, volume in volumes.items()
                                       if minute >= end - 2 * ACCEL_MINUTES * M1}

    def minute_volumes(self, inst_ids: List[str], *, cutoff: Optional[int] = None) -> Dict[str, Dict[int, float]]:
        """Return verified Binance volume for the pinned decision minute, with a bounded fallback for cache gaps."""
        now = self._clock()
        pinned = cutoff is not None
        window = ACCEL_MINUTES + (not pinned)
        cutoff = int(now * 1000) // M1 * M1 if cutoff is None else cutoff
        wanted = range(cutoff - window * M1, cutoff, M1)

        def covered(i):
            volumes = self._volume_cache.get(i, {})
            return {minute: volumes[minute] for minute in wanted if minute in volumes}

        def complete(row):
            return all(minute in row for minute in range(cutoff - ACCEL_MINUTES * M1, cutoff, M1))

        inst_ids = list(dict.fromkeys(inst_ids))
        with self._lock:
            frozen = self._volume_frozen.get(cutoff, {}) if pinned else {}
            unresolved = [i for i in inst_ids if i not in frozen]
            got = {i: row for i in unresolved if complete(row := covered(i))}
            unlisted = [i for i in unresolved if self._volume_unlisted.get(i, 0) > now]
            pending = sorted((i for i in unresolved if i not in got and i not in unlisted),
                             key=lambda i: self._volume_attempted.get(i, 0))

        def one(inst_id):
            with self._lock:
                self._volume_attempted[inst_id] = self._clock()
            try:
                rows = self._json("/fapi/v1/klines", symbol=symbol(inst_id), interval="1m",
                                  limit=ACCEL_MINUTES + 2, endTime=cutoff - 1)
                with self._lock:
                    if isinstance(rows, dict) and str(rows.get("code")) == "-1121":
                        self._volume_unlisted[inst_id] = now + UNLISTED_S
                        return "symbol", {}
                    if not isinstance(rows, list):
                        return "error", {}
                    self._remember_volumes(inst_id, rows, now)
                # An early scan can use a closed kline for this decision; the flow cache still waits for settlement.
                closed = min(cutoff, int(now * 1000) // M1 * M1)
                early = dict(self._closed_volumes(rows, closed)) if now * 1000 < cutoff + FLOW_AFTER_S * 1000 else {}
                return "read", early
            except (TimeoutError, requests.exceptions.Timeout):
                return "timeout", {}
            except Exception as error:  # noqa: BLE001  one coin's read cannot stop the scan
                if isinstance(error, _Limited):
                    self._quiet_until = max(self._quiet_until, now + LIMITED_S)
                self._tell(now, error)
                return "error", {}

        failures = {"timeout": [], "coverage": [], "symbol": unlisted, "error": []}
        if pending and now >= max(self._quiet_until, self._volume_quiet_until):
            pool = ThreadPoolExecutor(FLOW_AT_ONCE)
            work = {pool.submit(one, i): i for i in pending}
            done, late = wait(work, timeout=VOLUME_BUDGET_S)
            pool.shutdown(wait=False, cancel_futures=True)
            if late:
                self._volume_quiet_until = self._clock() + VOLUME_QUIET_S
            failures["timeout"].extend(work[f] for f in late)
            for future in done:
                i = work[future]
                status, early = future.result()
                if status != "read":
                    failures[status].append(i)
                    continue
                with self._lock:
                    row = covered(i)
                for minute in wanted:
                    if minute in early:
                        row.setdefault(minute, early[minute])
                if not complete(row):
                    failures["coverage"].append(i)
                if row:
                    got[i] = row
        elif pending:
            failures["coverage"].extend(pending)
        for cause, instruments in failures.items():
            if instruments:
                self._note(f"accel_volume_{cause}", decision_ms=cutoff, instruments=sorted(instruments),
                           covered=sum(complete(row) for row in got.values()), requested=len(inst_ids))
        if not pinned:
            return got
        with self._lock:
            frozen = self._volume_frozen.setdefault(cutoff, {})
            for i in unresolved:
                frozen.setdefault(i, got.get(i, {}))
            for old in sorted(self._volume_frozen)[:-3]:
                del self._volume_frozen[old]
            return {i: dict(frozen[i]) for i in inst_ids if frozen.get(i)}

    def decision_volumes(self, inst_ids, cutoff):
        return self.minute_volumes(inst_ids, cutoff=cutoff)

    def refresh_flow(self) -> int:
        """Once a minute, FLOW_AFTER_S after it closed, the last candles of every watched coin. Returns how many
        coins were due. Never raises."""
        now = self._clock()
        mark = int((now - FLOW_AFTER_S) // 60)   # goes up FLOW_AFTER_S after each minute closes
        if now < self._quiet_until:
            return 0
        with self._lock:
            due = [i for i in self._watch if self._flow_done.get(i, 0) < mark]
            if len(due) > FLOW_AT_ONCE:
                turn = self._flow_turn % len(due)
                due = due[turn:] + due[:turn]
                self._flow_turn += FLOW_AT_ONCE
        if due:
            with ThreadPoolExecutor(FLOW_AT_ONCE) as pool:
                list(pool.map(lambda inst_id: self._read_flow(inst_id, now, mark), due))
        return len(due)

    def refresh_book(self) -> int:
        """At most one coin's order book per call, the one waiting longest, and not sooner after the last ask than
        spreads every watched coin over BOOK_EVERY_S. Returns how many were asked. Never raises."""
        now = self._clock()
        if not self.book or now < self._quiet_until:
            return 0
        with self._lock:
            watch = list(self._watch)
        due = [i for i in watch if now >= self._book_next.get(i, 0)]
        if not due or now - self._book_asked < 0.8 * BOOK_EVERY_S / len(watch):
            return 0
        inst_id = min(due, key=lambda i: self._book_next.get(i, 0))
        self._book_asked, self._book_next[inst_id] = now, now + BOOK_EVERY_S
        try:
            got = self._json("/fapi/v1/depth", symbol=symbol(inst_id), limit=BOOK_LEVELS)
            if "bids" not in got:   # Binance has no book for this coin
                self._book_next[inst_id] = now + UNLISTED_S
                return 1
            at = int(got.get("T") or now * 1000)   # the book's own time
            snap = (at, *imbalance(got["bids"], got["asks"]))   # book_imb_1 stays unknown when 1000 levels miss 1%
            with self._lock:   # a few are kept: the newest may be later than the decision that asks
                self._books[inst_id] = (*self._books.get(inst_id, ()), snap)[-3:]
            if self.keep is not None:
                self._keep_book(inst_id, snap)
        except Exception as e:  # noqa: BLE001  this coin only: asked again when it is due
            if isinstance(e, _Limited):
                self._quiet_until = now + LIMITED_S
            self._tell(now, e)
        return 1

    def refresh_side(self) -> int:
        """Just after each minute turns, every watched coin's closed premium candle, plus BTC DVOL when the
        hour is due. Background only: extra() never calls this. Never raises. A failed read stores nothing (not 0)."""
        now = self._clock()
        if now < self._quiet_until:
            return 0
        n = 0
        try:
            if now >= self._dvol_next:
                self._dvol_next = now + DVOL_EVERY_S
                try:
                    self._read_dvol(now)
                except _Limited:
                    raise
                except Exception as e:  # noqa: BLE001  DVOL stays unknown; the premium read still runs
                    self._tell(now, e, "Deribit")
                n += 1
            mark = int((now - FLOW_AFTER_S) // 60)   # the minute that has been closed for FLOW_AFTER_S
            with self._lock:
                due = [i for i in self._watch if self._premium_done.get(i, 0) < mark]
            if due:
                with ThreadPoolExecutor(FLOW_AT_ONCE) as pool:
                    list(pool.map(lambda inst_id: self._read_premium(inst_id, now, mark), due))
                n += len(due)
        except Exception as e:  # noqa: BLE001
            if isinstance(e, _Limited):
                self._quiet_until = now + LIMITED_S
            self._tell(now, e)
        return n

    def _read_premium(self, inst_id: str, now: float, mark: int) -> None:
        try:
            rows = self._rows("/fapi/v1/premiumIndexKlines", symbol=symbol(inst_id), interval="1m", limit=5)
        except Exception as e:  # noqa: BLE001  this coin only: asked again next minute
            if isinstance(e, _Limited):
                self._quiet_until = now + LIMITED_S
            with self._lock:
                self._premium_done[inst_id] = mark
            self._tell(now, e)
            return
        if rows is None:   # Binance does not list the coin
            with self._lock:
                self._premium_done[inst_id] = mark + UNLISTED_S // 60
            return
        closed = int(now * 1000)
        read = closed
        got = {int(r[0]): float(r[4]) for r in rows if int(r[6]) < closed}
        with self._lock:
            self._premium_done[inst_id] = mark
            kept = {**self._premium.get(inst_id, {}), **got}
            times = {**self._premium_ms.get(inst_id, {}), **{t: read for t in got}}
            floor = closed - PREMIUM_KEEP * M1
            self._premium[inst_id] = {t: v for t, v in kept.items() if t >= floor}
            self._premium_ms[inst_id] = {t: ms for t, ms in times.items() if t >= floor}

    def _read_dvol(self, now: float) -> None:
        end = int(now * 1000)
        r = self._get(DVOL_URL, params={"currency": "BTC", "resolution": "3600",
                                        "start_timestamp": end - 6 * HOUR, "end_timestamp": end}, timeout=8)
        if getattr(r, "status_code", 200) >= 400:
            raise OSError(f"DVOL {getattr(r, 'status_code', 0)}")
        data = ((r.json() or {}).get("result") or {}).get("data") or []
        got = {int(d[0]): float(d[4]) for d in data if int(d[0]) + HOUR <= end}   # [time, open, high, low, close]
        if got:
            with self._lock:
                self._dvol.update(got)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="live-inputs", daemon=True)
            self._thread.start()
            threading.Thread(target=self._run_flow, name="live-flow", daemon=True).start()
            threading.Thread(target=self._run_own, name="live-own", daemon=True).start()

    def _run_own(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh_own()
            except Exception as e:  # noqa: BLE001  the strategies on whole hours wait; nothing else does
                self._own_idle = self._clock() + LIMITED_S
                self._tell(self._clock(), e, "own hours")
            self._stop.wait(1)

    def _run_flow(self) -> None:
        while not self._stop.is_set():
            try:
                self.refresh_flow()
                self.refresh_book()
                self.refresh_side()
            except Exception as e:  # noqa: BLE001  model inputs must never hurt the bot
                self._tell(self._clock(), e)
            self._stop.wait(0.5)

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.refresh()
            self._stop.wait(5)
