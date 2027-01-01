"""The 21 new strategies, written once for Training, Demo and Live (rules: STRATEGIES.md, in our own words).

A rule reads one Coin (closed bars on a clock without holes, NaN where something is missing) and returns its entries. An entry
at hour bar k is decided at the close of that bar and uses nothing after it. Over a whole history a rule gives every entry at
once; live the same function gets the last NEED[name] hours and only an entry on the newest bar counts (latest). Every look back
is bounded for that reason: averages with a memory (EMA, Wilder) start afresh a fixed number of bars back.

    entries(name, coin, settings)     -> every entry of the history: records k, side, gap, pct, level, target, until
    latest(name, coin, settings)      -> (the entry at the newest closed hour or None, were its inputs all there)
    plan(coin, entry, price)          -> stop, target and last moment, from the close of the decision hour, as b275_strategies.plan
    bar_exit(name, side, coin, opened_ms, settings)   why the newest closed hour ends the trade, or None: asks only what the position itself holds
    next_stop(name, side, entry, first, stop, best)   the stop from the next minute on; never further away than `stop`
    walk(name, side, coin, bars, signal_i, ...)       one trade on 1-minute bars, the same answer as b275_strategies.walk
A missing input gives no entry. It never becomes zero or an older value.
"""
import datetime
import math

import numpy as np

from engine.market import extra_inputs as xi

M1, HOUR, DAY = 60_000, 3_600_000, 86_400_000
NAN = float("nan")
MAX_HOLD = 14 * DAY          # b275_strategies.MAX_HOLD_MINUTES
ENTRY = np.dtype([("k", "i8"), ("side", "i8"), ("gap", "f8"), ("pct", "f8"), ("level", "f8"), ("target", "f8"), ("until", "i8")])
# A contract that replaced an older one (new name or another multiple). Written from memory, no list is on disk: check before Demo.
REPLACED = frozenset(f"{c}USDT" for c in (
    "1000BTTC", "1000LUNC", "LUNA2", "T", "COMBO", "DODOX", "BEAMX", "RAYSOL", "RENDER", "POL", "G", "KAIA", "S", "D", "HEI",
    "FORM", "VIC", "AAVE"))

# {strategy: {number: (start value, values to try)}}. strategies.json holds the same; a test compares them.
TABLE = {
    "new_listing_fade": {"wait": (24, (6, 12, 24, 48, 72)), "low": (24, (6, 12, 24, 48)), "latest": (168, (72, 120, 168, 336)),
                         "stop": (25, (10, 15, 20, 25, 35)), "hold": (14, (3, 5, 7, 10, 14))},
    "atr_momentum_6h": {"back": (28, (8, 12, 20, 28, 40, 60)), "move": (10, (5, 8, 10, 15, 20, 30)), "trail": (2.5, (1.5, 2.0, 2.5, 3.0, 3.5)),
                        "stop": (4.0, (3.0, 4.0, 5.0, 6.0))},
    "max_day_momentum": {"days": (7, (5, 7, 10, 14, 21)), "coins": (3, (2, 3, 4, 5)), "hold": (7, (3, 5, 7, 10, 14)), "stop": (3.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "daily_ladder": {"high": (5, (3, 5, 10, 15, 20)), "stop": (1.5, (1.0, 1.5, 2.0, 2.5, 3.0)), "exit": (20, (10, 15, 20, 30)),
                     "trend": ("50/200", ("20/100", "30/120", "50/150", "50/200"))},
    "flush_rebound": {"sds": (2.0, (1.5, 2.0, 2.5, 3.0)), "funding": (0.01, (0.0, 0.005, 0.01, 0.02, 0.03)), "hold": (14, (1, 2, 3, 5, 7, 10, 14)),
                      "stop": (3.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "coinbase_extreme": {"sds": (2.0, (1.5, 1.75, 2.0, 2.5)), "run": (14, (5, 7, 10, 14, 21)), "hold": (14, (3, 5, 7, 10, 14)),
                         "stop": (2.5, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "crowded_carry_break": {"percentile": (95, (80, 85, 90, 95, 98)), "funding": (0.03, (0.01, 0.02, 0.03, 0.05)), "low": (5, (3, 5, 7, 10, 15)),
                            "armed": (10, (5, 7, 10, 14, 21)), "stop": (3.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "negative_funding_hold": {"days": (30, (7, 10, 14, 21, 30, 45)), "level": (0.0, (-0.01, -0.005, -0.002, 0.0)), "hold": (14, (5, 7, 10, 14)),
                              "stop": (3.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "leverage_buildup_fade": {"sds": (2.0, (1.5, 2.0, 2.5, 3.0)), "hold": (14, (2, 3, 5, 7, 10, 14)), "high": (5, (3, 5, 7, 10)),
                              "stop": (3.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "premium_stretch": {"sds": (3.0, (2.0, 2.5, 3.0, 4.0, 5.0)), "gap": (0.1, (0.05, 0.1, 0.15, 0.2, 0.3)), "hours": (8, (1, 4, 8, 24)),
                        "hold": (72, (8, 24, 48, 72, 120))},
    "coinbase_trend": {"ema": (120, (50, 80, 120, 200, 300)), "short": (120, (24, 48, 72, 120, 168)), "normal": (1440, (360, 720, 1440, 2160)),
                       "stop": (2.5, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "holiday_drift": {"high": (10, (3, 5, 10, 15, 20)), "before": (1, (1, 2, 3, 4, 5)), "after": (1, (1, 2, 3, 5)), "stop": (2.5, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "monday_asia_trend": {"looks": ("24-72-168-336", ("24-72-168-336", "12-24-72-168", "72-168-336-672", "168-336-504-672")), "shift": (0, (-2, -1, 0, 1, 2)),
                          "hold": (24, (8, 12, 24, 36, 48)), "stop": (1.0, (0.5, 0.75, 1.0, 1.5, 2.0))},
    "night_at_high": {"high": (10, (5, 10, 15, 20, 50)), "days": ("Fri-Mon-Tue", ("Fri", "Fri-Mon", "Fri-Mon-Tue", "every trading day")),
                      "leave": ("10:00", ("04:00", "08:00", "09:30", "10:00", "12:00")), "stop": (1.5, (1.0, 1.5, 2.0, 2.5))},
    "shock_day_follow": {"k": ("2/1.5", ("1.5/1", "2/1.5", "2.5/2", "3/2.5")), "days": (50, (20, 30, 50, 100)), "latest": (20, (12, 16, 18, 20)),
                         "after": (0, (0, 8, 16, 24)), "stop": (1.0, (0.5, 0.75, 1.0, 1.5))},
    "base_break": {"fall": (5, (3, 4, 5, 7, 10)), "side": (24, (12, 24, 36, 48)), "bounce": (5, (3, 5, 7, 10)), "stop": (8, (4, 6, 8, 10, 12)),
                   "hold": (168, (24, 48, 72, 120, 168))},
    "volume_climax": {"sds": (3.0, (2.0, 2.5, 3.0, 4.0)), "range": (2.0, (1.5, 2.0, 2.5, 3.0)), "bars": (50, (20, 30, 50, 100, 150)),
                      "hold": (120, (24, 48, 72, 120, 168))},
    "quiet_range_fade": {"adx": (20, (15, 18, 20, 25, 30)), "sds": (2.0, (1.5, 2.0, 2.5, 3.0)), "width": (1.0, (0.8, 0.9, 1.0, 1.2)),
                         "way": (1.0, (0.5, 1.0, 1.5, 2.0)), "stop": (1.5, (1.0, 1.5, 2.0, 2.5, 3.5))},
    "spent_pump_short": {"fall": (15, (8, 10, 15, 20, 25)), "rise": (10, (10, 20, 30, 50)), "volume": (5, (3, 5, 8, 12)), "stop": (25, (8, 12, 15, 20, 25)),
                         "hold": (11, (6, 11, 24, 48, 72))},
    "month_turn": {"before": (1, (1, 2, 3, 4)), "hold": (4, (2, 3, 4, 5, 7)), "stop": (2.0, (1.5, 2.0, 2.5, 3.0, 4.0))},
    "funding_breakout": {"high": (24, (12, 24, 48, 72)), "funding": (-0.10, (-0.05, -0.10, -0.20, -0.50)), "hold": (24, (8, 24, 48, 72))},
}
NAMES = tuple(TABLE)
# The coins a rule is for, where it is not every coin.
ONLY = {**dict.fromkeys(("coinbase_extreme", "coinbase_trend", "night_at_high"), ("BTCUSDT",)), **dict.fromkeys(("holiday_drift", "month_turn"), ("BTCUSDT", "ETHUSDT"))}
# Days of hour bars a decision reads, with every value to try.
NEED = {"new_listing_fade": 21, "atr_momentum_6h": 40, "max_day_momentum": 32, "daily_ladder": 403, "flush_rebound": 385, "coinbase_extreme": 390,
        "crowded_carry_break": 480, "negative_funding_hold": 415, "leverage_buildup_fade": 385, "premium_stretch": 34, "coinbase_trend": 200, "holiday_drift": 45,
        "monday_asia_trend": 30, "night_at_high": 80, "shock_day_follow": 103, "base_break": 36, "volume_climax": 30, "quiet_range_fade": 25,
        "spent_pump_short": 34, "month_turn": 17, "funding_breakout": 6}


# What a rule reads beside whole hours. The names are those of new_inputs.Live, which asks only for these.
READS = {"new_listing_fade": ("funding",), "flush_rebound": ("open interest", "funding"), "leverage_buildup_fade": ("open interest",), "crowded_carry_break": ("funding",),
         "negative_funding_hold": ("funding",), "funding_breakout": ("funding",), "premium_stretch": ("premium",), "spent_pump_short": ("open interest", "quarters"),
         "coinbase_extreme": ("premium", "coinbase"), "coinbase_trend": ("premium", "coinbase")}
EXIT_READS = ("negative_funding_hold", "funding_breakout", "premium_stretch", "coinbase_extreme", "coinbase_trend")      # those whose hourly exit reads them too


def reads(coin, names):
    """What these rules need of this coin, or None: none of them trades it."""
    mine = [name for name in names if coin in ONLY.get(name, (coin,))]
    return {figure for name in mine for figure in READS.get(name, ())} if mine else None


def start(name):
    return {number: first for number, (first, _) in TABLE[name].items()}


def choices(name):
    """The start values, then one number changed at a time."""
    base = start(name)
    return [base, *({**base, number: value} for number, (first, values) in TABLE[name].items() for value in values if value != first)]


# Not in a round, not in Demo, not in Live. The rule stays here with its tests.
KEPT_OUT = {"new_listing_fade": "Demo trades OKX's own list: a new contract comes there later or never, and the list of renamed contracts has no source"}
TRADED = tuple(name for name in NAMES if name not in KEPT_OUT)
OWN_EXIT = "b443"      # the exit of a strategy with its start values; "b443:high=3" is the strategy with that one number changed


def exit_of(name, settings):
    """A setting under the name of its exit: the actions, saved parts and the winners list know a strategy and an exit, and need nothing else."""
    changed = [f"{number}={value}" for number, value in settings.items() if value != TABLE[name][number][0]]
    return ":".join((OWN_EXIT, *changed))


def exits(name):
    return tuple(exit_of(name, settings) for settings in choices(name))


def own(exit_id):
    return exit_id == OWN_EXIT or exit_id.startswith(OWN_EXIT + ":")


def settings_of(name, exit_id):
    """The settings behind an exit. An exit this strategy does not have is an error, never the start values."""
    return dict(zip(exits(name), choices(name)))[exit_id]


# ------------------------------------------------------------------ sums over the past
def rolling(f, x, n):
    """f of the last n values, this one included; NaN while they are not all there."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        view = np.lib.stride_tricks.sliding_window_view(x, n)
        for i in range(0, len(view), 8192):
            out[n - 1 + i:n - 1 + i + 8192] = f(view[i:i + 8192], axis=1)
    return out


def shift(x, n=1, fill=np.nan):
    out = np.full(len(x), fill, x.dtype if fill is not np.nan else float)
    out[n:] = x[:-n] if n else x
    return out


def highest(x, n):
    return shift(rolling(np.max, x, n))      # of the n before


def lowest(x, n):
    return shift(rolling(np.min, x, n))


def ever(x, n):
    """True when any of the n before was true."""
    c = np.r_[0, np.cumsum(x)]
    at = np.arange(len(x))
    return c[at] > c[np.maximum(at - n, 0)]


def smooth(x, n, share, window):
    """A running average that starts with the plain average of the first n of its last `window` values, then takes `share` of each new one."""
    weights = share * (1 - share) ** np.arange(window)
    weights[window - n:] = (1 - share) ** (window - n) / n
    out = np.full(len(x), np.nan)
    if len(x) >= window:
        out[window - 1:] = np.convolve(x, weights, "valid")
    return out


def ema(x, n):
    return smooth(x, n, 2 / (n + 1), 2 * n)


def wilder(x, n, window):
    return smooth(x, n, 1 / n, window)


def past(x, n, least):
    """(average, standard deviation, function for a percentile) of the known ones among the n values before; NaN under `least` of them."""
    view = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(n, np.nan), x], n)[:-1]
    good = np.isfinite(view).sum(1) >= least

    def of(f):
        out = np.full(len(x), np.nan)
        if good.any():
            out[good] = f(view[good])
        return out
    return of(lambda v: np.nanmean(v, 1)), of(lambda v: np.nanstd(v, 1)), lambda q: of(lambda v: np.nanpercentile(v, q, axis=1))


def fresh(now, known):
    """It fires once: true now, known and not true at the bar before."""
    return now & shift(known & ~now, 1, False)


# ------------------------------------------------------------------ one coin
class Coin:
    """start: ms of the first hour, a UTC midnight. hours: [n, 6] open, high, low, close, volume in coins, value in dollars; a row is NaN
    unless all its 60 minutes are there. Per hour bar, known at its close: pay (rates settled in that hour, bps), pay8 (the same per 8 hours),
    span (hours those rates cover), oi (open interest in coins), premium (fraction) and coinbase (price). c15: closes of quarters.
    first_ms: the first minute of the contract, None: unknown.
    picks: from ranks(), for max_day_momentum, None: unknown."""

    def __init__(self, name, start, hours, *, c15=None, pay=None, pay8=None, span=None, oi=None, premium=None, coinbase=None, first_ms=None, picks=None):
        assert start % DAY == 0
        rest = -len(hours) % 24
        blank = np.full(len(hours), np.nan)

        def whole(x):
            return np.r_[blank if x is None else x, np.full(rest, np.nan)]
        self.name, self.start, self.closed, self.first_ms, self.picks, self._kept = name, start, len(hours), first_ms, picks, {}
        self.o, self.h, self.l, self.c, self.v, self.q = np.vstack([hours, np.full((rest, 6), np.nan)]).T.copy()
        self.pay, self.pay8, self.span, self.oi, self.premium, self.coinbase = map(whole, (pay, pay8, span, oi, premium, coinbase))
        self.c15 = np.r_[np.full(4 * len(hours), np.nan) if c15 is None else c15, np.full(4 * rest, np.nan)]
        self.n = len(self.c)

    def keep(self, key, make):
        if key not in self._kept:
            self._kept[key] = make()
        return self._kept[key]

    def bars(self, size):
        """(open, high, low, close, volume) of whole bars of `size` hours."""
        cut = lambda x: x.reshape(-1, size)   # noqa: E731
        return self.keep(("bars", size), lambda: (cut(self.o)[:, 0], cut(self.h).max(1), cut(self.l).min(1), cut(self.c)[:, -1], cut(self.v).sum(1)))

    def atr(self, size, n):
        def make():
            _, h, l, c, _ = self.bars(size)   # noqa: E741
            was = shift(c)
            return rolling(np.mean, np.maximum(h - l, np.maximum(abs(h - was), abs(l - was))), n)
        return self.keep(("atr", size, n), make)

    def day_atr(self, k):
        """ATR(14) of the last whole day at the close of hour bar k."""
        day = (np.asarray(k) + 1) // 24 - 1
        return np.where(day >= 0, self.atr(24, 14)[np.maximum(day, 0)], np.nan)

    def funding(self):
        """The last settled rate in bps per 8 hours; unknown when it is more than 9 hours old."""
        def make():
            at = np.where(np.isfinite(self.pay8), np.arange(self.n), -10**9)
            at = np.maximum.accumulate(at)
            return np.where(np.arange(self.n) - at <= 9, self.pay8[np.maximum(at, 0)], np.nan)
        return self.keep("funding", make)

    def funding_days(self, days):
        """Per day close the average rate in bps per 8 hours over the days before it; unknown when a settlement is missing."""
        def make():
            paid = np.nan_to_num(self.pay).reshape(-1, 24).sum(1)
            span = np.nan_to_num(self.span).reshape(-1, 24).sum(1)
            return np.where(rolling(np.sum, span, days) >= days * 24 - 8, rolling(np.sum, paid, days) / (days * 3), np.nan)
        return self.keep(("funding_days", days), make)

    def oi_day(self):
        """Per day close ln(open interest / 24 hours ago) and the average and deviation of the 365 before it."""
        def make():
            now = self.oi[23::24]
            change = np.log(now / shift(now))
            return change, *past(change, 365, 180)[:2]
        return self.keep("oi_day", make)

    def gap(self):
        """Coinbase's price against the spot price behind the perpetual, one hour late: Coinbase settles an hour about five minutes after its end."""
        return self.keep("gap", lambda: shift(np.log(self.coinbase * (1 + self.premium) / self.c)))

    def gap_mean(self, n):
        """The average gap of the last n hours; 22 of every 24 must be there."""
        def make():
            g = self.gap()
            have = rolling(np.sum, np.isfinite(g).astype(float), n)
            return np.where(have >= n * 22 / 24, rolling(np.sum, np.nan_to_num(g), n) / np.maximum(have, 1), np.nan)
        return self.keep(("gap_mean", n), make)

    def stretch(self, hours):
        """premium_stretch: (average premium of the last hours, how many deviations that is from the 720 hours before; 684 must be there)."""
        def make():
            now = rolling(np.mean, self.premium, hours)
            z = np.full(self.n, np.nan)
            view = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(720, np.nan), self.premium], 720)
            for i in range(hours - 1, self.n, 8192):
                k = np.arange(i, min(i + 8192, self.n))
                w = view[k - hours + 1]          # ends just before the averaged hours
                bad = np.isnan(w)
                k, w, bad = (x[np.isfinite(now[k]) & (bad.sum(1) <= 36)] for x in (k, w, bad))
                if len(k):
                    many = 720 - bad.sum(1)
                    mean = np.where(bad, 0, w).sum(1) / many
                    sd = np.sqrt(np.where(bad, 0, (w - mean[:, None]) ** 2).sum(1) / many)
                    z[k] = np.where(sd > 1e-12, (now[k] - mean) / np.where(sd > 1e-12, sd, 1), np.nan)
            return now, z
        return self.keep(("stretch", hours), make)

    def time(self, k):
        """The moment hour bar k closes."""
        return self.start + (np.asarray(k, np.int64) + 1) * HOUR


def made(coin, size, long, short, hold, *, gap=np.nan, pct=np.nan, level=np.nan, target=np.nan):
    """Entries from flags per bar of `size` hours. hold: hours, or the moment itself per bar (ms). gap in price, pct in % of the fill."""
    at = np.flatnonzero(long != short)
    out = np.zeros(len(at), ENTRY)
    out["k"], out["side"] = (at + 1) * size - 1, np.where(long[at], 1, -1)
    for field, value in (("gap", gap), ("pct", pct), ("level", level), ("target", target)):
        out[field] = value[at] if np.ndim(value) else value
    now = coin.time(out["k"])
    out["until"] = np.minimum(hold[at] if np.ndim(hold) else now + round(hold * HOUR), now + MAX_HOLD)
    stop = np.isfinite(out["gap"]) & (out["gap"] > 0) | np.isfinite(out["pct"]) | np.isfinite(out["level"])
    return out[stop & (out["until"] > now)]


def marked(coin, k, side, until, gap):
    """Entries at single hour bars."""
    long, short, end, room = np.zeros(coin.n, bool), np.zeros(coin.n, bool), np.zeros(coin.n, np.int64), np.full(coin.n, np.nan)
    k, side = np.asarray(k, int), np.asarray(side)
    long[k[side > 0]], short[k[side < 0]] = True, True
    end[k], room[k] = until, gap
    return made(coin, 1, long, short, end, gap=room)


NONE = np.zeros(0, ENTRY)


# ------------------------------------------------------------------ New York's clock
def new_york(day, hour, minute=0):
    """That New York time on that date, in ms UTC. Its clock goes forward on March's second Sunday, back on November's first."""
    summer = xi._nth(day.year, 3, 6, 2) <= day < xi._nth(day.year, 11, 6, 1)
    return round((datetime.datetime(day.year, day.month, day.day, tzinfo=datetime.timezone.utc).timestamp() + (hour + (4 if summer else 5)) * 3600 + minute * 60) * 1000)


def date_of(ms):
    return datetime.date(1970, 1, 1) + datetime.timedelta(days=int(ms // DAY))


def closed_day(day):
    """A weekday on which the stock exchange is closed by its normal calendar: one-off closures are not in it."""
    stamp = (day - datetime.date(1970, 1, 1)).days * DAY
    return day.weekday() < 5 and stamp in xi.holidays("nyse", day.year) and day.isoformat() not in xi.CLOSED


def trading_days(first, last):
    return [d for i in range((last - first).days + 1) if (d := first + datetime.timedelta(days=i)).weekday() < 5 and not closed_day(d)]


def afternoons(coin):
    """(trading days, hour bar that closes at 16:00 in New York, its close). Bars outside the coin's hours: -1 and NaN."""
    def make():
        days = trading_days(date_of(coin.start), date_of(coin.start + coin.n * HOUR) + datetime.timedelta(days=30))   # the calendar goes on after today
        k = np.array([(new_york(d, 16) - coin.start) // HOUR - 1 for d in days])
        inside = (k >= 0) & (k < coin.n)
        return days, np.where(inside, k, -1), np.where(inside, coin.c[np.clip(k, 0, coin.n - 1)], np.nan)
    return coin.keep("afternoons", make)


# ------------------------------------------------------------------ the entries
def new_listing_fade(x, wait, low, latest, stop, hold):
    """First break of the low after the first day of a new contract; never again for that coin. Unknown funding: no signal."""
    if x.first_ms is None or x.name in REPLACED:
        return NONE
    number = np.arange(x.n) - -(-(x.first_ms - x.start) // HOUR) + 1      # the first full hour is bar 1
    hit = np.flatnonzero((number > wait) & (number <= latest) & (x.c < lowest(x.l, low)))[:1]
    flag = np.zeros(x.n, bool)
    flag[hit[x.funding()[hit] >= -10]] = True
    return made(x, 1, ~flag & False, flag, hold * 24, pct=stop)


def atr_momentum_6h(x, back, move, trail, stop):
    _, _, _, c, _ = x.bars(6)
    m = (c / shift(c, back) - 1) * 100
    known = np.isfinite(m)
    return made(x, 6, fresh(m >= move, known), fresh(m <= -move, known), 14 * 24, gap=stop * x.atr(6, 14))


def max_day_momentum(x, days, coins, hold, stop):
    """picks: {(days, coins): [(moment, side)]} from ranks(): one coin alone cannot be ranked."""
    got = [((ms - x.start) // HOUR - 1, side) for ms, side in (x.picks or {}).get((days, coins), ())]
    got = [(k, side) for k, side in got if 0 <= k < x.n]
    if not got:
        return NONE
    k, side = np.array(got).T
    return marked(x, k, side, x.time(k) + hold * DAY, stop * x.day_atr(k))


def daily_ladder(x, high, stop, exit, trend):
    _, h, _, c, _ = x.bars(24)
    fast, slow = (x.keep(("ema", 24, n), lambda n=n: ema(c, n)) for n in map(int, trend.split("/")))
    top = highest(h, high)
    return made(x, 24, fresh((fast > slow) & (c > fast) & (c > top), np.isfinite(fast + slow + c + top)), np.zeros(len(c), bool), 14 * 24,
                gap=stop * x.atr(24, 14))


def day_return(x):
    c = x.bars(24)[3]
    return c / shift(c) - 1


def flush_rebound(x, sds, funding, hold, stop):
    """'No such day in the 7 days before': no day on which all of it was true."""
    d, mean, sd = x.oi_day()
    hit = (sd > 0) & (d < mean - sds * sd) & (day_return(x) < 0) & (shift(x.funding_days(7)) > funding * 100)
    return made(x, 24, hit & ~ever(hit, 7), np.zeros(len(d), bool), hold * 24, gap=stop * x.atr(24, 14))


def leverage_buildup_fade(x, sds, hold, high, stop):
    d, mean, sd = x.oi_day()
    hit = (sd > 0) & (d > mean + sds * sd) & (day_return(x) >= 0)
    return made(x, 24, np.zeros(len(d), bool), hit & ~ever(hit, 7), hold * 24, gap=stop * x.atr(24, 14))


def coinbase_sides(x, sds, run):
    v = x.gap_mean(24)[23::24]
    mean, sd, _ = x.keep("gap_past", lambda: past(v, 365, 180))
    z = np.where(sd > 1e-12, (v - mean) / np.where(sd > 1e-12, sd, 1), np.nan)
    up, down = z >= sds, z <= -sds
    flip = (v < 0) & (shift(rolling(np.sum, (v > 0).astype(float), run)) == run)
    return up & ~ever(up, 7), down & ~ever(down, 7) | flip


def coinbase_extreme(x, sds, run, hold, stop):
    long, short = coinbase_sides(x, sds, run)
    return made(x, 24, long, short, hold * 24, gap=stop * x.atr(24, 14))


def crowded_carry_break(x, percentile, funding, low, armed, stop):
    """Armed on the days after a hot day, not on that day itself. One arming looks back 90 days at most."""
    f = x.funding_days(7)
    _, _, _, c, _ = x.bars(24)
    line = x.keep(("hot", percentile), lambda: x.keep("funding_past", lambda: past(f, 365, 180))[2](percentile))
    hot, cool = (f > line) & (f >= funding * 100), f <= line
    broke, flag = c < lowest(x.bars(24)[2], low), np.zeros(len(c), bool)
    for t in np.flatnonzero(broke):
        days = np.flatnonzero(hot[max(0, t - armed):t])
        if not len(days):
            continue
        e = max(0, t - armed) + days[-1]
        begin = max(0, t - 90)
        rest = np.flatnonzero(cool[begin:e])
        begin += rest[-1] + 1 if len(rest) else 0
        first = begin + np.flatnonzero(hot[begin:e + 1])[0]
        flag[t] = not any(hot[max(first, u - armed):u].any() for u in first + 1 + np.flatnonzero(broke[first + 1:t]))
    return made(x, 24, np.zeros(len(c), bool), flag, 14 * 24, gap=stop * x.atr(24, 14))


def since(true, known, most):
    """How many bars in a row it has been true (0 = the first), -1 when it is not, or when no known 'not true' bar starts the row within `most`."""
    at = np.arange(len(true))
    last = np.maximum.accumulate(np.where(~true, at, -1))
    ok = true & (last >= 0) & (at - last <= most)
    ok &= known[np.maximum(last, 0)]
    return np.where(ok, at - last - 1, -1)


def negative_funding_hold(x, days, level, hold, stop):
    f = x.funding_days(days)
    row = since(f < level * 100, np.isfinite(f), 364)
    return made(x, 24, (row >= 0) & (row % hold == 0), np.zeros(len(f), bool), hold * 24, gap=stop * x.atr(24, 14))


def premium_stretch(x, sds, gap, hours, hold):
    now, z = x.stretch(hours)
    was = shift(x.premium)
    long = (z <= -sds) & (now <= -gap / 100) & (x.premium > was)
    short = (z >= sds) & (now >= gap / 100) & (x.premium < was)
    return made(x, 1, long & ~ever(long, 24), short & ~ever(short, 24), hold, gap=1.5 * x.day_atr(np.arange(x.n)))


def american(x, average, short, normal):
    """(both true, both known) per 4-hour close."""
    c = x.bars(4)[3]
    line = x.keep(("ema", 4, average), lambda: ema(c, average))
    a, b = x.gap_mean(short)[3::4], x.gap_mean(normal)[3::4]
    return (c > line) & (a > b), np.isfinite(c + line + a + b)


def coinbase_trend(x, ema, short, normal, stop):
    true, known = american(x, ema, short, normal)
    row = since(true, known, 504)
    return made(x, 4, (row >= 0) & (row % 84 == 0), np.zeros(len(true), bool), 14 * 24, gap=stop * x.day_atr(np.arange(3, x.n, 4)))


def holiday_drift(x, high, before, after, stop):
    days, k, price = afternoons(x)
    at, got = {d: i for i, d in enumerate(days)}, []
    for i, day in enumerate(days[:-1]):
        gone = [day + datetime.timedelta(days=n) for n in range(1, (days[i + 1] - day).days)]
        enter, leave = i - before + 1, i + after
        if any(map(closed_day, gone)) and enter >= high and leave < len(days) and k[enter] >= 0 and price[enter] > price[enter - high:enter].max():
            got.append((k[enter], new_york(days[leave], 16)))
    if not got:
        return NONE
    k, until = np.array(got).T
    _, one = np.unique(k, return_index=True)
    return marked(x, k[one], np.ones(len(one)), until[one], stop * x.day_atr(k[one]))


def night_at_high(x, high, days, leave, stop):
    dates, k, price = afternoons(x)
    want = {"Fri": (4,), "Fri-Mon": (4, 0), "Fri-Mon-Tue": (4, 0, 1), "every trading day": range(5)}[days]
    hour, minute = map(int, leave.split(":"))
    got = [(k[i], new_york(dates[i + 1], hour, minute)) for i in range(high - 1, len(dates) - 1)
           if dates[i].weekday() in want and k[i] >= 0 and price[i] >= price[i - high + 1:i + 1].max()]
    if not got:
        return NONE
    k, until = np.array(got).T
    return marked(x, k, np.ones(len(k)), until, stop * x.day_atr(k))


def monday_asia_trend(x, looks, shift, hold, stop):
    moments = np.arange(x.start + (4 - x.start // DAY) % 7 * DAY, x.start + x.n * HOUR + DAY, 7 * DAY) + shift * HOUR   # day 4 after 1 January 1970 is a Monday
    k = (moments - x.start) // HOUR - 1
    looks = list(map(int, looks.split("-")))
    k = k[(k >= max(looks)) & (k < x.n)]
    q = sum(np.sign(x.c[k] / x.c[k - n] - 1) for n in looks) / len(looks)
    side = np.where(q >= 0.5, 1, np.where(q <= -0.5, -1, 0))
    return marked(x, k[side != 0], side[side != 0], x.time(k[side != 0]) + hold * HOUR, stop * x.day_atr(k[side != 0]))


def shock_day_follow(x, k, days, latest, after, stop):
    """A day with a missing hour before the signal gives none: an earlier signal cannot be ruled out."""
    many = float(k.split("/")[x.name != "BTCUSDT"])
    ret = day_return(x)
    mean, sd = shift(rolling(np.mean, ret, days)), shift(rolling(np.std, ret, days))
    r = x.c.reshape(-1, 24)[:, :latest] / shift(x.bars(24)[3])[:, None] - 1     # bar h closes at h + 1 o'clock
    up, down = r > (mean + many * sd)[:, None], r < (mean - many * sd)[:, None]
    hit = up | down
    day = np.flatnonzero(hit.any(1) & (sd > 0))
    hour = hit[day].argmax(1)
    whole = np.array([np.isfinite(r[d, :h + 1]).all() for d, h in zip(day, hour)], bool)
    day, hour = day[whole], hour[whole]
    at = day * 24 + hour
    return marked(x, at, np.where(up[day, hour], 1, -1), x.start + (day + 1) * DAY + after * HOUR, stop * x.day_atr(at))


def base_break(x, fall, side, bounce, stop, hold):
    """Each base is judged once, at the first close that is `fall`% under it; it lives 720 hours after its low."""
    n, low = side, x.l
    ahead = np.full(x.n, np.nan), np.full(x.n, np.nan)      # the lowest low and highest high of the n bars after; used only from n bars later on
    ahead[0][:-n], ahead[1][:-n] = rolling(np.min, low, n)[n:], rolling(np.max, x.h, n)[n:]
    bases = np.flatnonzero((low < lowest(low, n)) & (low < ahead[0]) & (ahead[1] >= low * (1 + bounce / 100)))
    drop, level = x.c / shift(x.c, 24) - 1, {}
    for i in bases:
        a, b = i + n, min(i + 720, x.n - 1)
        under = x.c[a:b + 1] <= low[i] * (1 - fall / 100)
        j = a + under.argmax() if under.any() else None
        if j is not None and drop[j] <= -0.05:
            level[j] = min(level.get(j, np.inf), low[i])
    flag, target = np.zeros(x.n, bool), np.full(x.n, np.nan)
    for j, price in level.items():
        flag[j], target[j] = True, price
    return made(x, 1, flag, ~flag & False, hold, pct=stop, target=target)


def volume_climax(x, sds, range, bars, hold):
    o, h, l, c, v = x.bars(4)   # noqa: E741
    line, wide = x.keep(("ema", 4, 50), lambda: ema(c, 50)), h - l
    mean, sd, usual = (shift(rolling(f, y, bars)) for f, y in ((np.mean, v), (np.std, v), (np.mean, wide)))
    big = (sd > 0) & (v >= mean + sds * sd) & (wide >= range * usual) & (wide > 0)
    low, high = big & (c <= l + wide / 3) & (c < line), big & (c >= h - wide / 3) & (c > line)
    long = shift(low, 1, False) & (l >= shift(l)) & (c > o)
    short = shift(high, 1, False) & (h <= shift(h)) & (c < o)
    room = 0.25 * x.atr(4, 14)
    return made(x, 4, long, short, hold, level=np.where(long, shift(l) - room, shift(h) + room))


def adx(x):
    """ADX(14) of 4-hour bars from the last 100: 50 for the directions, 50 for their average."""
    def make():
        _, h, l, c, _ = x.bars(4)   # noqa: E741
        up, down, was = h - shift(h), shift(l) - l, shift(c)
        unknown = np.where(np.isnan(up + down), np.nan, 0)
        true, plus, minus = (wilder(y, 14, 50) for y in (np.maximum(h - l, np.maximum(abs(h - was), abs(l - was))),
                                                       np.where((up > down) & (up > 0), up, 0) + unknown, np.where((down > up) & (down > 0), down, 0) + unknown))
        with np.errstate(invalid="ignore", divide="ignore"):
            strength = np.where(plus + minus > 0, 100 * abs(plus - minus) / (plus + minus), 0) + (true + plus) * 0
        return wilder(strength, 14, 50)
    return x.keep("adx", make)


def band(x):
    c = x.bars(4)[3]
    return x.keep("band", lambda: (rolling(np.mean, c, 20), rolling(np.std, c, 20)))


def quiet_range_fade(x, adx, sds, width, way, stop):
    c = x.bars(4)[3]
    mid, sd = band(x)
    lower, upper, wide = mid - sds * sd, mid + sds * sd, 2 * sds * sd / mid
    quiet = (globals()["adx"](x) <= adx) & (wide <= width * shift(rolling(np.mean, wide, 50)))
    long = quiet & shift(c < lower, 1, False) & (c > lower) & (c < mid) & (mid >= c * (1 + way / 100))
    short = quiet & shift(c > upper, 1, False) & (c < upper) & (c > mid) & (mid <= c * (1 - way / 100))
    return made(x, 4, long, short, 5 * 24, gap=stop * x.atr(4, 14))


def quarter_rsi(x):
    """RSI(14) of quarters at each hour's close, from the last 140 moves."""
    def make():
        move = x.c15 - shift(x.c15)
        gain, loss = wilder(np.maximum(move, 0), 14, 140), wilder(np.maximum(-move, 0), 14, 140)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(loss > 0, 100 - 100 / (1 + gain / loss), np.where(gain > 0, 100, 50) + 0 * loss)[3::4]
    return x.keep("rsi15", make)


def spent_pump_short(x, fall, rise, volume, stop, hold):
    """'Not within 24 hours of an earlier signal': it may not have been true in the 24 hours before."""
    top, last2 = rolling(np.max, x.h, 48), rolling(np.max, x.h, 2)
    day = rolling(np.sum, x.v, 24)
    usual = shift(rolling(np.sum, x.v, 720), 24) / 30
    hit = ((x.c >= shift(x.c, 24) * (1 + rise / 100)) & (day >= volume * usual) & (usual > 0) & (x.c <= top * (1 - fall / 100)) & (last2 < top)
           & (x.v <= 0.3 * rolling(np.max, x.v, 48)) & (x.oi >= shift(x.oi, 24) * 1.05) & (quarter_rsi(x) >= 35))
    return made(x, 1, ~hit & False, hit & ~ever(hit, 24), hold, pct=stop)


def month_turn(x, before, hold, stop):
    days = [date_of(x.start + i * DAY) for i in range(x.n // 24 + 1)]
    k = np.array([i * 24 - 1 for i, d in enumerate(days) if i and (d + datetime.timedelta(days=before)).day == 1], int)
    return marked(x, k, np.ones(len(k)), x.time(k) + hold * DAY, stop * x.day_atr(k)) if len(k) else NONE


def funding_breakout(x, high, funding, hold):
    top, paid = highest(x.h, high), x.funding()
    now = (x.c > top) & (paid <= funding * 100)
    return made(x, 1, fresh(now, np.isfinite(x.c + top + paid)), np.zeros(x.n, bool), hold, gap=3 * x.atr(1, 14))


RULES = {name: globals()[name] for name in NAMES}


def entries(name, coin, settings=None):
    """Every entry of this coin's history, oldest first. An entry on a bar that is not closed yet cannot exist."""
    if coin.name not in ONLY.get(name, (coin.name,)):
        return NONE
    with np.errstate(invalid="ignore", divide="ignore"):
        got = RULES[name](coin, **(settings or start(name)))
    return got[got["k"] < coin.closed]


# Hours between two decisions; 1 for the rules with moments of their own.
STEP = {**dict.fromkeys(NAMES, 1), **dict.fromkeys(("daily_ladder", "flush_rebound", "leverage_buildup_fade", "coinbase_extreme", "crowded_carry_break",
                                                  "negative_funding_hold", "month_turn", "max_day_momentum"), 24),
        "atr_momentum_6h": 6, **dict.fromkeys(("coinbase_trend", "volume_climax", "quiet_range_fade"), 4)}


def known(name, x, s):
    """Was everything the rule reads for the newest closed hour there? False: the caller must not read 'no entry' as 'no signal'."""
    k = x.closed - 1
    if k < 0 or (k + 1) % STEP[name] or x.name not in ONLY.get(name, (x.name,)):
        return k >= 0
    at, j = (k + 1) // STEP[name] - 1, (k + 1) // 24 - 1
    if j < 0 and name != "funding_breakout":
        return False
    day, back = float(x.day_atr(k)), lambda n: x.c[k - n] if k >= n else NAN
    if name == "new_listing_fade":
        if x.first_ms is None:
            return False
        number = k + 1 - -(-(x.first_ms - x.start) // HOUR)
        return not s["wait"] < number <= s["latest"] or bool(np.isfinite(x.c[k] + x.funding()[k] + (lowest(x.l, s["low"])[k] if number > s["low"] else 0)))
    if name == "max_day_momentum":
        return x.picks is not None and np.isfinite(day)
    if name in ("flush_rebound", "leverage_buildup_fade"):
        got = [day_return(x)[at], day, *(v[at] for v in x.oi_day())] + ([shift(x.funding_days(7))[at]] if name == "flush_rebound" else [])
    elif name == "atr_momentum_6h":
        c = x.bars(6)[3]
        got = [c[at], c[at - s["back"] - 1] if at > s["back"] else NAN, x.atr(6, 14)[at]]
    elif name == "daily_ladder":
        c = x.bars(24)[3]
        got = [c[at], day, *(x.keep(("ema", 24, n), lambda n=n: ema(c, n))[at] for n in map(int, s["trend"].split("/")))]
    elif name == "coinbase_extreme":
        v = x.gap_mean(24)[23::24]
        got = [v[at], day, x.keep("gap_past", lambda: past(v, 365, 180))[0][at]]
    elif name == "crowded_carry_break":
        got = [x.funding_days(7)[at], x.keep("funding_past", lambda: past(x.funding_days(7), 365, 180))[0][at], lowest(x.bars(24)[2], s["low"])[at], x.c[k], day]
    elif name == "negative_funding_hold":
        got = [x.funding_days(s["days"])[at], day]
    elif name == "premium_stretch":
        got = [x.stretch(s["hours"])[1][k], x.premium[k - 1], day]
    elif name == "coinbase_trend":
        return bool(american(x, s["ema"], s["short"], s["normal"])[1][at]) and np.isfinite(day)
    elif name == "monday_asia_trend":
        got = [x.c[k], day, *(back(int(n)) for n in s["looks"].split("-"))]
    elif name == "shock_day_follow":
        got = [x.c[k], day, back(24 * (s["days"] + 2))]
    elif name == "base_break":
        got = [x.c[k], back(24), back(743)]
    elif name == "volume_climax":
        got = [x.c[k], x.atr(4, 14)[at], ema(x.bars(4)[3], 50)[at], x.bars(4)[4][at - s["bars"] - 1] if at > s["bars"] else NAN]
    elif name == "quiet_range_fade":
        got = [x.c[k], x.atr(4, 14)[at], adx(x)[at], shift(band(x)[0], 50)[at]]
    elif name == "spent_pump_short":
        got = [x.c[k], x.oi[k], x.oi[k - 24] if k >= 24 else NAN, quarter_rsi(x)[k], shift(rolling(np.sum, x.v, 720), 24)[k]]
    elif name == "funding_breakout":
        got = [highest(x.h, s["high"])[k], x.c[k], x.funding()[k], x.atr(1, 14)[k]]
    else:                                    # holiday_drift, night_at_high, month_turn
        got = [x.c[k], day]
    return bool(np.isfinite(got).all())


def latest(name, coin, settings=None):
    """(the entry at the newest closed hour or None, known): what Demo and Live ask, and exactly what Training's entries() gives for that hour."""
    s = settings or start(name)
    got = entries(name, coin, s)
    if len(got) and got[-1]["k"] == coin.closed - 1:
        return got[-1], True
    with np.errstate(invalid="ignore", divide="ignore"):
        return None, bool(known(name, coin, s))


def signals(coin, wanted, lo, hi):
    """{decision ms: {strategy: {exit: entry}}} of every entry decided in [lo, hi). wanted: {strategy: its exits}."""
    out = {}
    for name, some in wanted.items():
        for exit_id in some:
            got = entries(name, coin, settings_of(name, exit_id))
            when = coin.time(got["k"])
            for i in np.flatnonzero((when >= lo) & (when < hi)):
                out.setdefault(int(when[i]), {}).setdefault(name, {})[exit_id] = got[i]
    return out


def hits(coin, found, price):
    """{strategy: (side, {exit: plan})} of one decision. price: the close of that hour on the exchange that trades it. Settings of one strategy that disagree on
    the side: the start values decide, without them the side of most, and the others give nothing."""
    out = {}
    for name, by_exit in found.items():
        sides = [int(e["side"]) for e in by_exit.values()]
        side = int(by_exit[OWN_EXIT]["side"]) if OWN_EXIT in by_exit else 1 if sum(sides) >= 0 else -1
        plans = {exit_id: made_plan for exit_id, e in by_exit.items() if e["side"] == side and (made_plan := plan(coin, e, price))}
        if plans:
            out[name] = side, plans
    return out


def ranks(closes, value, first_day, pools, days, count):
    """max_day_momentum: {coin number: [(moment, side)]}. closes, value: [coin, day] close and dollars traded of whole UTC days from day number
    first_day on. pools: {moment: the coin numbers of that month's list}. A moment sees only days that ended before it."""
    out = {}
    for ms, pool in pools.items():
        day, pool = int(ms // DAY) - first_day, np.asarray(pool, int)
        if day < 31:
            continue
        c = closes[pool, day - 31:day]
        whole = np.isfinite(c).all(1)      # 30 full days and the close before them
        pool, c = pool[whole], c[whole]
        if len(pool) < 30:
            continue
        best = (c[:, -days:] / c[:, -days - 1:-1] - 1).max(1)
        traded = np.nansum(value[pool, day - 7:day], axis=1)
        order = np.lexsort((-traded, -best))
        low = np.lexsort((-traded, best))[:count]
        for side, some in ((1, order[:count]), (-1, low)):
            for i in some:
                out.setdefault(int(pool[i]), []).append((int(ms), side))
    return out


# ------------------------------------------------------------------ the exits
def spread(x, size, flags):
    out = np.zeros(x.n, bool)
    out[size - 1::size] = flags
    return out


def leaves(name, x, s):
    """(a long leaves, a short leaves) at the close of every hour bar, or None: this strategy has no such exit."""
    never = np.zeros(x.n, bool)
    with np.errstate(invalid="ignore"):
        if name == "new_listing_fade":
            return never, x.c > highest(x.h, 72)
        if name == "daily_ladder":
            c = x.bars(24)[3]
            return spread(x, 24, c < x.keep(("ema", 24, s["exit"]), lambda: ema(c, s["exit"]))), never
        if name in ("crowded_carry_break", "leverage_buildup_fade"):
            _, h, _, c, _ = x.bars(24)
            return never, spread(x, 24, c > highest(h, s.get("high", 5)))
        if name == "coinbase_extreme":
            long, short = coinbase_sides(x, s["sds"], s["run"])
            return spread(x, 24, short & ~long), spread(x, 24, long & ~short)
        if name == "negative_funding_hold":
            return spread(x, 24, x.funding_days(s["days"]) >= s["level"] * 100), never
        if name == "premium_stretch":
            z = x.stretch(s["hours"])[1]
            return z > -0.5, z < 0.5
        if name == "coinbase_trend":
            true, known = american(x, s["ema"], s["short"], s["normal"])
            return spread(x, 4, known & ~true), never
        if name == "volume_climax":
            c = x.bars(4)[3]
            line = x.keep(("ema", 4, 50), lambda: ema(c, 50))
            return spread(x, 4, c > line), spread(x, 4, c < line)
        if name == "quiet_range_fade":
            c, mid, loud = x.bars(4)[3], band(x)[0], adx(x) > 25
            return spread(x, 4, (c >= mid) | loud), spread(x, 4, (c <= mid) | loud)
        if name == "funding_breakout":
            return x.pay8 >= 0, never
    return None


def left_at(name, x, k, side, s, last, flags=None):
    """The first hour bar after k, up to `last`, whose close ends this trade, or None. Demo asks it with last = the newest bar.
    flags: leaves(name, x, s), when made already."""
    last = min(last, x.closed - 1)
    if name == "atr_momentum_6h":      # the trail starts at the close of the entry's own bar
        c, room = x.bars(6)[3][k // 6:(last + 1) // 6], s["trail"] * x.atr(6, 14)[k // 6:(last + 1) // 6]
        if len(c) < 2:
            return None
        line = np.fmax.accumulate(side * c - room)
        out = np.flatnonzero(side * c[1:] < line[:-1])
        return (k // 6 + 1 + out[0] + 1) * 6 - 1 if len(out) else None
    if name == "spent_pump_short":      # one look, an hour after the entry
        return k + 1 if k + 1 <= last and x.c[k + 1] > x.c[k] * (1 - 0.0075) else None
    flags = leaves(name, x, s) if flags is None else flags
    if flags is None:
        return None
    row = flags[side < 0][k + 1:last + 1]
    at = row.argmax() if len(row) else 0
    return k + 1 + at if len(row) and row[at] else None


def plan(coin, entry, price=None):
    """{"stop", "tp", "atr", "ref", "until"} from the close of the decision hour. None: no trade, because that close is already
    beyond the stop or the swing is larger than the price itself.
    price: the close of the same hour on the exchange that trades it (another unit or a slightly other price): the levels move with it in proportion."""
    side, ref = int(entry["side"]), float(coin.c[entry["k"]])
    if entry["level"] == entry["level"]:
        stop = float(entry["level"])
    else:
        stop = ref - side * float(entry["gap"] if entry["gap"] == entry["gap"] else ref * entry["pct"] / 100)
    target = float(entry["target"]) if entry["target"] == entry["target"] else None
    if stop <= 0 or side * (ref - stop) <= 0 or target is not None and side * (target - ref) <= 0:
        return None
    unit = 1.0 if price is None else price / ref
    return {"stop": stop * unit, "tp": None if target is None else target * unit, "atr": abs(ref - stop) * unit, "ref": ref * unit, "until": int(entry["until"])}


def bar_exit(name, side, coin, opened_ms, settings=None):
    """Why the newest closed hour ends this trade, or None. side: "long" or "short", as in b275_strategies. It looks at every close since the entry, so a
    close that was missed while the desk was off still counts at the next one."""
    k = (opened_ms - coin.start) // HOUR - 1
    if not 0 <= k < coin.closed - 1:
        return None
    s = settings or start(name)
    return None if left_at(name, coin, k, 1 if side == "long" else -1, s, coin.closed - 1) is None else REASON[name]


REASON = {"new_listing_fade": "72-hour high", "atr_momentum_6h": "trailing line", "daily_ladder": "under the average", "crowded_carry_break": "new high",
          "leverage_buildup_fade": "new high", "coinbase_extreme": "opposite signal", "negative_funding_hold": "funding positive", "premium_stretch": "gap closed",
          "coinbase_trend": "trend or gap gone", "volume_climax": "back at the average", "quiet_range_fade": "middle or trend", "funding_breakout": "funding positive",
          "spent_pump_short": "no fall in the first hour"}
MOVING = ("daily_ladder", "spent_pump_short")


def next_stop(name, side, entry, first, stop, best):
    """The stop from the next minute on. first: the stop at the entry. stop: the one in force. best: the best price since the entry, this minute included.
    It only comes closer: `stop` itself is the furthest it can be. Arrays may be given for best and stop."""
    if name == "daily_ladder" and side == "long":       # one step of the first risk up for each step reached
        step = entry - first
        if step <= 0:      # filled at its first stop: no steps to count
            return stop
        return np.maximum(stop, entry + (np.floor((best - entry) / step + 1e-9) - 1) * step)
    if name == "spent_pump_short" and side == "short":
        return np.where(best <= entry * 0.96, np.minimum(stop, best + 0.005 * entry), stop)
    return stop


def columns(bars):
    """1-minute candles as arrays, from a Tape or a list of them."""
    got = getattr(bars, "columns", None)
    return got or {key: np.array([b[key] for b in bars], np.int64 if key == "ts" else float) for key in ("ts", "o", "h", "l", "c")}


def walk(name, side, coin, bars, signal_i, max_minutes=MAX_HOLD // M1, settings=None, *, entry=None, flags=None):
    """One trade from the open of the minute after signal_i, the same rules and the same dict as b275_strategies.walk: stop before target in one minute, through
    the stop at the open; an hour's close and the time limit fill at the close of that last minute. The moved stop counts from the next minute on.
    bars: columns(). entry: the entry of that hour, flags: leaves(name, coin, s), both when made already."""
    s = settings or start(name)
    ts, o, h, l, c = (bars[key] for key in ("ts", "o", "h", "l", "c"))   # noqa: E741
    k = (int(ts[signal_i]) + M1 - coin.start) // HOUR - 1
    if entry is None:
        entry = next((e for e in entries(name, coin, s) if e["k"] == k), None)
    a = signal_i + 1
    if entry is None or int(coin.time(k)) != ts[signal_i] + M1 or a >= len(ts) or max_minutes < 1 or (side == "long") != (entry["side"] > 0):
        return None
    levels = plan(coin, entry)
    if levels is None or o[a] <= 0:
        return None
    sign, px, stop, tp = int(entry["side"]), float(o[a]), levels["stop"], levels["tp"]
    until = min(levels["until"], int(ts[a]) + max_minutes * M1)
    end, why = int(np.searchsorted(ts, until - M1)), "time_exit"           # the first minute that closes at or after the limit
    out = left_at(name, coin, k, sign, s, (until - coin.start) // HOUR - 1, flags)
    if out is not None and (at := int(np.searchsorted(ts, int(coin.time(out)) - M1))) <= end and at < len(ts):
        end, why = at, REASON[name]
    if end >= len(ts):
        end, why = len(ts) - 1, "open_at_end"
    if end < a:
        return None
    opens, worst, good = o[a:end + 1], *((l[a:end + 1], h[a:end + 1]) if sign > 0 else (h[a:end + 1], l[a:end + 1]))
    line = np.full(len(opens), stop)
    if name in MOVING:
        best = (np.maximum if sign > 0 else np.minimum).accumulate(np.r_[px, good[:-1]])
        line = next_stop(name, side, px, stop, line, best) if sign * (px - stop) > 0 else line
    hit = sign * (worst - line) <= 0
    won = sign * (good - tp) >= 0 if tp is not None else np.zeros(len(opens), bool)
    any_ = np.flatnonzero(hit | won)
    if len(any_):
        i = int(any_[0])
        level = float(line[i]) if hit[i] else tp
        beyond = sign * (opens[i] - level) < 0 if hit[i] else sign * (opens[i] - level) >= 0
        price, why, end = float(opens[i]) if beyond else level, ("stop_gap" if beyond else "stop") if hit[i] else "take_profit", a + i
    else:
        price = float(c[end])
    return {"exit_i": end, "exit_ts": int(ts[end]), "exit_px": price, "reason": why, "gross_ret": (price / px - 1.0) * sign, "side": side, "stop": stop, "tp": tp}


def settled(times, rates, hours):
    """Settlements as a Coin wants them: (hour of settlement in ms, rate in bps, rate per 8 hours, hours it covers). The hours are those since the settlement
    before; after a missing one the stated interval."""
    times, rates, hours = np.asarray(times, np.int64), np.asarray(rates, float), np.asarray(hours, float)
    gap = np.round(np.diff(times, prepend=times[:1] - 8 * HOUR) / HOUR)
    stated = np.where((hours >= 1) & (hours <= 8), hours, 8)
    gap = np.where((gap >= 1) & (gap <= 8), gap, stated)
    if len(gap):
        gap[0] = stated[0]
    return times // HOUR * HOUR, rates, rates * 8 / gap, gap
