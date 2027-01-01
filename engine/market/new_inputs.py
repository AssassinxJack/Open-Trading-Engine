"""What the 21 new strategies read (new_rules.Coin), for Training from the saved Binance files and for Demo and Live from the same files plus
Binance's public answers after them. One clock, one unit, one publication rule for both, so the same hour gives the same signal.

    history(data, coin, until_ms, cache)      -> Coin from the files, nothing at or after until_ms
    Live(data, cache, rows, coinbase)         -> .refresh(coins, cutoff) reads what is missing, .coin(coin, cutoff) gives the Coin; .failed names what did not come
    week_lists(klines, coins, moments)        -> the picks of max_day_momentum from daily candles
rows(path, **params) is LiveInputs._rows (public market data, no key), coinbase() gives [[seconds, low, high, open, close, volume], ...].
A read that fails, or an hour that is not in yet, leaves NaN: the rule then gives nothing for it.
"""
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import numpy as np

from engine.market import binance_candles as bc, extra_inputs as xi
from engine.strategies import new_rules as nr
from engine.strategies.new_rules import DAY, HOUR, M1

FIELDS = ("hours", "c15", "oi", "premium")      # per hour, and c15 four times an hour
BAD_ZIP = (OSError, ValueError, IndexError, EOFError, RuntimeError, zipfile.BadZipFile, zipfile.zlib.error)
SKIP = frozenset(("BTCDOMUSDT", "DEFIUSDT", "USDCUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT"))      # indexes and a dollar coin
LATE_OI = 20 * M1                               # an open interest figure older than this at the hour is unknown
PAGE = 1000
LIST_COINS, LIST_LEAST = 50, 30


def home(data):
    """Where the hours read from the files are kept, for every reader on this PC. data: the desk's own folder, never a round's frozen copy of it."""
    return Path(data) / "new_inputs"


def _keep(path, write):
    """Keep what was worked out, write(open file), for the next reader. Several processes may do this for one file at the same moment, and Windows then refuses
    all but one: theirs holds the same, so mine goes. A disk that refuses costs only the time to work it out again."""
    draft = path.with_name(f"{path.name}.{uuid4().hex}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(draft, "wb") as out:
            write(out)
        draft.replace(path)
    except OSError:
        try:
            draft.unlink(missing_ok=True)
        except OSError:
            pass


# ------------------------------------------------------------------ the files
def _numbers(path, columns, until):
    """A kline archive as numbers, only rows that start before `until`."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    if not raw[:1].isdigit():
        raw = raw[raw.index(b"\n") + 1:]
    text = raw.replace(b"\r", b"").strip().replace(b"\n", b",")
    a = np.fromstring(text, sep=",").reshape(-1, columns) if text else np.zeros((0, columns))
    if len(a) and a[0, 0] > 1e14:
        a[:, 0] //= 1000
    return a[a[:, 0] < until]


def _month(start, size, minutes, metrics, premium):
    """One coin-month on its hours: whole hours, closes of quarters, open interest known at each close, the premium at each close."""
    out = {"hours": np.full((size, 6), np.nan), "c15": np.full(size * 4, np.nan), "oi": np.full(size, np.nan), "premium": np.full(size, np.nan)}
    first, whole = -1, True
    dense = np.full((size * 60, 6), np.nan)

    def numbers(paths):
        nonlocal whole
        for path in paths:
            try:
                yield _numbers(path, 12, start + size * HOUR)
            except BAD_ZIP as error:
                whole = False
                print(f"  Skipped {path.name} ({type(error).__name__})", flush=True)
    for a in numbers(minutes):
        a = a[(a[:, 0] >= start) & (a[:, 0] % M1 == 0)]
        dense[((a[:, 0] - start) // M1).astype(int)] = a[:, [1, 2, 3, 4, 5, 7]]
    traded = np.flatnonzero(dense[:, 4] > 0)
    if len(traded):
        first = start + int(np.flatnonzero(np.isfinite(dense[:, 0]))[0]) * M1
        if traded[-1] < size * 60 - 1440:
            dense[traded[-1] + 1:] = np.nan      # flat candles after a coin's last trade
        h = dense.reshape(size, 60, 6)
        hours = np.column_stack([h[:, 0, 0], h[:, :, 1].max(1), h[:, :, 2].min(1), h[:, -1, 3], h[:, :, 4].sum(1), h[:, :, 5].sum(1)])
        hours[np.isnan(hours).any(1)] = np.nan
        q = dense[:, 3].reshape(-1, 15)
        out["hours"], out["c15"] = hours, np.where(np.isnan(q).any(1), np.nan, q[:, -1])
    out["oi"] = _known_oi(*metrics, start, size)
    for a in numbers(premium):
        a = a[(a[:, 0] >= start) & (a[:, 0] % HOUR == HOUR - M1)]      # the close of an hour is the close of its last minute
        out["premium"][((a[:, 0] - start) // HOUR).astype(int)] = a[:, 4]
    return {**out, "first": first}, whole


def _known_oi(times, values, start, size):
    """Per hour bar the newest open interest published by its close. times: the file's own time; it is out xi.PUBLISHED_AFTER later."""
    out, times, values = np.full(size, np.nan), np.asarray(times, np.int64), np.asarray(values, float)
    if len(times):
        close = start + np.arange(1, size + 1) * HOUR
        at = np.searchsorted(times, close - xi.PUBLISHED_AFTER, side="right") - 1
        good = (at >= 0) & (close - times[np.maximum(at, 0)] <= LATE_OI)
        out[good] = values[at[good]]
    return out


def _months(lo, hi):
    a, b = (np.datetime64(int(ms), "ms").astype("datetime64[M]") for ms in (lo, hi - 1))
    return [str(m) for m in np.arange(a, b + np.timedelta64(1, "M"))]


def _span(month):
    return bc.month_ms(month), int((np.datetime64(month, "M") + np.timedelta64(1, "M")).astype("datetime64[ms]").astype(int))


def month(data, coin, name, cache):
    """_month from the files, kept in cache/<coin>/<month>.npz until one of the files changes. A damaged file or month is named and left out."""
    data = Path(data)
    lo, hi = _span(name)
    minutes = [f for start, f in bc.files(data / "klines", coin, "1m") if lo <= start < hi]
    on = bc.listed(data / "klines").get(coin, (0, 0))[0]           # a round's frozen files hold no figures from before the listing
    metrics = xi.metric_files(data, coin, (max(lo, on), hi - 1))
    before = xi.metric_files(data, coin, (max(lo - DAY, on), lo - 1))       # its last figures are the first hour's
    premium = [f for f in (data / "premium" / coin / "1m").glob(f"{coin}-1m-{name}.zip")]
    stamp = json.dumps([[f.name, (st := f.stat()).st_size, st.st_mtime_ns] for f in (*minutes, *before, *metrics, *premium)])
    path = Path(cache) / coin / f"{name}.npz"
    try:
        with np.load(path) as kept:
            if str(kept["stamp"]) == stamp:
                return {key: kept[key] for key in (*FIELDS, "first")}
    except BAD_ZIP + (KeyError,):
        pass
    rows = xi._metric_rows(data, coin, (max(lo - DAY, on), hi - 1), (0, 10**15), xi.METRIC_COLUMNS, xi.METRIC_FIELDS, np.nextafter(0, 1))
    times = sorted(rows)
    got, whole = _month(lo, (hi - lo) // HOUR, minutes, (times, [rows[t][0] for t in times]), premium)
    if whole:
        _keep(path, lambda out: np.savez_compressed(out, stamp=stamp, **got))
    return got


def _coinbase(data, start, size, until):
    out = np.full(size, np.nan)
    for ts, close in zip(*xi.hourly(Path(data) / "macro" / "COINBASE_BTCUSD.csv")):
        k = (ts - start) // HOUR
        if 0 <= k < size and ts + HOUR <= until:
            out[k] = close
    return out


def _paid(times, rates, hours, start, size):
    """pay, pay8 and span of a Coin from settlements in time order."""
    at, rate, per8, span = nr.settled(times, rates, hours)
    pay, eight, covers = (np.full(size, np.nan) for _ in range(3))
    good = (at >= start) & (at < start + size * HOUR) & np.isfinite(rate)
    k = ((at[good] - start) // HOUR).astype(int)
    pay[k], eight[k], covers[k] = rate[good], per8[good], span[good]
    return {"pay": pay, "pay8": eight, "span": covers}


def first_minute(data, coin, found):
    """The contract's first minute, or None when the files cannot tell: they must start with it, not years later."""
    listed = bc.listed(Path(data) / "klines").get(coin)
    days = min((f.stem[-7:] for f in (Path(data) / "klines" / coin / "1d").glob(f"{coin}-1d-????-??.zip")), default="9999-12")
    own = str(np.datetime64(int(found), "ms").astype("datetime64[M]"))
    return found if days >= own and (listed is None or listed[0] >= found - DAY) else None


def _start(data, coin, until, days):
    """The UTC midnight to begin at: the first minute file's month, or `days` back."""
    files = bc.files(Path(data) / "klines", coin, "1m")
    if not files:
        return None
    return max(files[0][0], (until // DAY - days) * DAY) if days else files[0][0]


def arrays(data, coin, until, cache, days=None):
    """(start, {field: per hour}, first minute or None, funding rows) up to until. None: there are no minutes at all."""
    start = _start(data, coin, until, days)
    if start is None or start >= until:
        return None
    size = (until - start) // HOUR
    out = {key: np.full((size, 6) if key == "hours" else size * (4 if key == "c15" else 1), np.nan) for key in FIELDS}
    first = -1
    for name in _months(start, until):
        lo, _ = _span(name)
        got = month(data, coin, name, cache)
        k = (lo - start) // HOUR
        for key in FIELDS:
            n = 4 if key == "c15" else 1
            a = got[key][max(0, -k) * n:]
            at = max(0, k) * n
            a = a[:len(out[key]) - at]
            out[key][at:at + len(a)] = a
        if first < 0:
            first = int(got["first"])
    if days and first >= 0:      # the start of the files, not of this window
        files = bc.files(Path(data) / "klines", coin, "1m")
        first = int(month(data, coin, str(np.datetime64(files[0][0], "ms").astype("datetime64[M]")), cache)["first"])
    rows = [r for r in zip(*xi.funding(Path(data), coin)) if r[0] < until]
    return start, out, first_minute(data, coin, first) if first >= 0 else None, rows


def _coin(coin, start, got, first, funding, coinbase, picks):
    size = len(got["hours"])
    if first is not None and first >= start + size * HOUR:
        first = None
    return nr.Coin(coin, start, got["hours"], c15=got["c15"], oi=got["oi"], premium=got["premium"], coinbase=coinbase, first_ms=first, picks=picks,
                   **_paid(*(zip(*funding) if funding else ((), (), ())), start, size))


def history(data, coin, until, cache, picks=None, days=None):
    """Training's Coin: the history whose hours closed by `until`, whole or its last `days`, or None."""
    got = arrays(data, coin, until, cache, days)
    if got is None:
        return None
    start, out, first, funding = got
    return _coin(coin, start, out, first, funding, _coinbase(data, start, len(out["oi"]), until) if coin == "BTCUSDT" else None, picks)


# ------------------------------------------------------------------ the weekly lists of max_day_momentum
def ranked_coins(data):
    """The coins the lists are made of: the desk's own list of Binance contracts."""
    return sorted(coin for coin in bc.listed(Path(data) / "klines") if coin not in SKIP)


def still_ranked(data, now):
    """Of those, the coins next Monday's list can still hold: listed now, or until some time in the calendar month it ranks."""
    monday = np.datetime64((now // DAY + (4 - now // DAY) % 7) * DAY, "ms").astype("datetime64[M]")
    since = int((monday - np.timedelta64(1, "M")).astype("datetime64[ms]").astype(int))
    listed = bc.listed(Path(data) / "klines")
    return [coin for coin in ranked_coins(data) if listed[coin][1] > since]


@lru_cache(maxsize=128)
def month_lists(data, name, cache):
    """week_lists of one calendar month, kept in cache/_weeks until one of the daily files it reads changes."""
    klines, (lo, hi), coins = Path(data) / "klines", _span(name), ranked_coins(data)
    near = [m for m in _months(lo - 66 * DAY, hi)]
    files = [f for coin in coins for m in near if (f := klines / coin / "1d" / f"{coin}-1d-{m}.zip").exists()]
    stamp = hashlib.sha256(json.dumps([coins, [[f.name, (st := f.stat()).st_size, st.st_mtime_ns] for f in files]]).encode()).hexdigest()
    path = Path(cache) / "_weeks" / f"{name}.json"
    try:
        kept = json.loads(path.read_text())
        if kept["stamp"] == stamp:
            return {coin: {(row[0], row[1]): [tuple(r) for r in row[2]] for row in rows} for coin, rows in kept["lists"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    got = {coin: picks for coin, picks in (week_lists(klines, coins, lo, hi) or {}).items() if any(picks.values())}
    _keep(path, lambda out: out.write(json.dumps({"stamp": stamp, "lists": {coin: [[*pair, rows] for pair, rows in picks.items()] for coin, picks in got.items()}}).encode()))
    return got


def stamps(data, coin, name, cache):
    """What the entries of one coin-month are made of, for the name of its saved part: the coin's month files over the whole look back and the month the trades
    end in (premium files that arrive later change it), its rows of the weekly lists, and Coinbase's hours for BTC. The daily files of a running month are not
    in it: they grow every night."""
    data, (lo, hi) = Path(data), _span(name)
    near = _months(lo - (max(nr.NEED.values()) + 31) * DAY, hi + DAY)
    folders = {"klines": data / "klines" / coin / "1m", "premium": data / "premium" / coin / "1m", "metrics": xi._folder(data, "metrics") / coin,
               "funding": xi._folder(data, "fundingRate") / coin}
    out = {key: sorted([f.name, (st := f.stat()).st_size, st.st_mtime_ns] for f in folder.glob("*.zip") if any(f"-{m}" in f.name if key == "metrics" and m <= name else f.name.endswith(f"-{m}.zip") for m in near))
           for key, folder in folders.items()}
    out["lists"] = sorted([*pair, rows] for pair, rows in month_lists(data, name, cache).get(coin, {}).items())
    if coin == "BTCUSDT":
        first = lo - max(nr.NEED.values()) * DAY
        out["coinbase"] = hashlib.sha256(np.nan_to_num(_coinbase(data, first, (hi + 31 * DAY - first) // HOUR, hi + 31 * DAY)).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def pairs():
    s = nr.TABLE["max_day_momentum"]
    return sorted({(days, s["coins"][0]) for days in s["days"][1]} | {(s["days"][0], n) for n in s["coins"][1]})


def month_top(value, days, moment):
    """The LIST_COINS most traded coins of the calendar month before `moment`, without the very last day, so that Demo can make the choice a day
    ahead. value: [coin, day] dollars, days: their first ms."""
    now = np.datetime64(int(moment), "ms").astype("datetime64[M]")
    use = days.astype("datetime64[ms]").astype("datetime64[M]") == now - np.timedelta64(1, "M")
    use &= days < moment - DAY
    traded = np.nansum(value[:, use], axis=1)
    return [int(i) for i in np.argsort(-traded, kind="stable")[:LIST_COINS] if traded[i] > 0]


def lists(coins, days, close, value, moments):
    """{coin: {(days, coins a side): [(moment, side)]}} for every coin in `coins`, an empty list where it was not picked. None instead when no list could be made."""
    pools = {int(ms): top for ms in moments if len(top := month_top(value, days, ms)) >= LIST_LEAST}
    if not pools:
        return None
    out = {coin: {pair: [] for pair in pairs()} for coin in coins}
    for pair in pairs():
        for i, rows in nr.ranks(close, value, int(days[0] // DAY), pools, *pair).items():
            out[coins[i]][pair] = rows
    return out


def mondays(lo, hi):
    first = (lo // DAY + (4 - lo // DAY) % 7) * DAY
    first += 7 * DAY if first < lo else 0
    return list(range(first, hi, 7 * DAY))


def week_lists(klines, coins, lo, hi):
    """Training: the picks of every Monday in [lo, hi), from the saved daily candles; a list sees only days that ended before it."""
    coins = [c for c in coins if c not in SKIP]
    begin = (lo // DAY - 64) * DAY
    days = np.arange(begin, hi, DAY)
    close, value = np.full((len(coins), len(days)), np.nan), np.full((len(coins), len(days)), np.nan)
    for i, coin in enumerate(coins):
        for start, f in bc.files(klines, coin, "1d"):
            if start < hi and start >= begin - 31 * DAY:
                try:
                    a = _numbers(f, 12, hi)
                except BAD_ZIP as error:
                    print(f"  Skipped {f.name} ({type(error).__name__})", flush=True)
                    continue
                a = a[(a[:, 0] >= begin) & (a[:, 5] > 0)]
                k = ((a[:, 0] - begin) // DAY).astype(int)
                close[i, k], value[i, k] = a[:, 4], a[:, 7]
    return lists(coins, days, close, value, mondays(lo, hi))


# ------------------------------------------------------------------ Demo and Live
class Live:
    """The same Coins, kept up to the last closed hour. One reader for Demo and Live; it holds no key and never touches an account."""

    def __init__(self, data, cache, rows, coinbase=lambda: [], *, days=max(nr.NEED.values()) + 15, budget_s=10.0, at_once=12, clock=time.time):
        self.data, self.cache, self.rows, self.coinbase, self.days, self.budget_s, self.at_once, self.clock = (
            Path(data), Path(cache), rows, coinbase, days, budget_s, at_once, clock)
        self.kept, self.failed, self.week, self.chosen = {}, {}, None, (0, [])
        self.busy, self.choosing, self.week_next = {}, (0, {}), 0.0      # {coin: its running read}, (Monday, {coin: its days}) so far, the next ask after a failure

    def _seed(self, coin, cutoff):
        """From the files, once per coin and process: everything they hold up to the cutoff."""
        got = arrays(self.data, coin, cutoff, self.cache, self.days)
        if got is None:       # no files: a coin that came after the last download
            start = (cutoff // DAY - self.days) * DAY
            size = (cutoff - start) // HOUR
            got = start, {"hours": np.full((size, 6), np.nan), "c15": np.full(size * 4, np.nan), "oi": np.full(size, np.nan), "premium": np.full(size, np.nan)}, None, []
        start, out, first, funding = got
        out["coinbase"] = _coinbase(self.data, start, len(out["oi"]), cutoff) if coin == "BTCUSDT" else np.full(len(out["oi"]), np.nan)
        return {"start": start, "first": first, "funding": {r[0]: r for r in funding}, **out}

    def _grow(self, kept, cutoff):
        """Room up to the cutoff, and nothing older than `days`."""
        add = (cutoff - kept["start"]) // HOUR - len(kept["oi"])
        cut = max(0, (cutoff // DAY - self.days) * DAY - kept["start"]) // HOUR
        for key in (*FIELDS, "coinbase"):
            n = 4 if key == "c15" else 1
            blank = np.full((add * n, 6) if key == "hours" else add * n, np.nan)
            kept[key] = np.concatenate([kept[key], blank])[cut * n:]
        kept["start"] += cut * HOUR

    def _klines(self, path, coin, step, lo, hi):
        """Closed candles with lo <= start < hi, page after page. Binance also gives the running candle, with the time at which it will
        close: a candle counts a second after that time."""
        out, now = [], self.clock() * 1000
        while lo < hi:
            limit = min(PAGE, -(-(hi - lo) // step))      # only the rows needed: under 100 rows weigh 1, 1000 weigh 5
            page = self.rows(path, symbol=coin, interval={HOUR: "1h", 15 * M1: "15m", DAY: "1d"}[step], startTime=lo, endTime=hi - 1, limit=limit) or []
            good = [r for r in page if int(r[0]) % step == 0 and lo <= int(r[0]) < hi and int(r[6]) == int(r[0]) + step - 1 <= now - 1000]
            out += good
            if len(page) < limit or not good:
                break
            lo = int(good[-1][0]) + step
        return out

    def _read(self, coin, cutoff, need=None):
        """What is missing after the last known hour, for one coin, on a copy: coin() sees the hour whole or not at all. A figure whose read failed is
        unknown for this hour, not the one before it."""
        old = self.kept.get(coin)
        kept = {**{k: v.copy() if hasattr(v, "copy") else v for k, v in old.items()}} if old else self._seed(coin, cutoff)
        kept["unread"] = set()
        self._grow(kept, cutoff)
        start, size = kept["start"], len(kept["oi"])
        if not size:
            return kept

        def after(x):      # from the hour after the last known one
            row = np.flatnonzero(np.isfinite(x))
            return start + (int(row[-1]) + 1 if len(row) else 0) * HOUR

        asks = []

        def hours():
            lo = after(kept["hours"][:, 3])
            for r in self._klines("/fapi/v1/klines", coin, HOUR, lo, cutoff) if lo < cutoff else ():
                row = [float(r[i]) for i in (1, 2, 3, 4, 5, 7)]
                if all(np.isfinite(row)) and min(row[:4]) > 0 and row[4] >= 0:      # an hour without a trade counts, as in the files
                    kept["hours"][(int(r[0]) - start) // HOUR] = row
                    if lo == start and kept["first"] is None and "asked" not in kept and int(r[0]) > start:      # its history begins inside the window: a new contract
                        kept["first"] = int(self.rows("/fapi/v1/klines", symbol=coin, interval="1m", startTime=int(r[0]), limit=1)[0][0])
                        if kept["first"] > int(r[0]):
                            kept["hours"][(int(r[0]) - start) // HOUR] = np.nan      # not a whole hour
                    kept["asked"] = True
            traded = np.flatnonzero(kept["hours"][:, 4] > 0)
            if len(traded) and size - 1 - traded[-1] >= 24:      # flat candles after a coin's last trade, as _month
                kept["hours"][traded[-1] + 1:] = np.nan

        def quarters():
            lo = max(after(kept["c15"][3::4]), cutoff - 40 * HOUR)
            for r in self._klines("/fapi/v1/klines", coin, 15 * M1, lo, cutoff) if lo < cutoff else ():
                kept["c15"][(int(r[0]) - start) // (15 * M1)] = float(r[4])

        def funding():
            last = max(kept["funding"], default=start)
            while True:
                page = self.rows("/fapi/v1/fundingRate", symbol=coin, startTime=last + 1, endTime=cutoff - 1, limit=PAGE) or []
                for r in page:
                    kept["funding"][int(r["fundingTime"])] = (int(r["fundingTime"]), float(r["fundingRate"]) * 1e4, np.nan)
                if len(page) < PAGE:
                    return
                last = max(int(r["fundingTime"]) for r in page)

        def interest():      # its label is five minutes after the file's time
            lo, rows = max(after(kept["oi"]) - HOUR, cutoff - 29 * DAY), {}
            while lo < cutoff:
                page = self.rows("/futures/data/openInterestHist", symbol=coin, period="5m", startTime=lo, endTime=min(cutoff, lo + 499 * xi.METRIC_MS), limit=500) or []
                rows.update({int(r["timestamp"]) - xi.METRIC_MS: float(r["sumOpenInterest"]) for r in page})
                lo += 500 * xi.METRIC_MS
            times = sorted(t for t in rows if rows[t] > 0)
            new = _known_oi(times, [rows[t] for t in times], start, size)
            kept["oi"] = np.where(np.isfinite(kept["oi"]), kept["oi"], new)

        def premium():
            lo = after(kept["premium"])
            if coin != "BTCUSDT":
                lo = max(lo, (cutoff // HOUR - 40 * 24) * HOUR)
            for r in self._klines("/fapi/v1/premiumIndexKlines", coin, HOUR, lo, cutoff) if lo < cutoff else ():
                kept["premium"][(int(r[0]) - start) // HOUR] = float(r[4])
            if not np.isfinite(kept["premium"][-1]):
                raise ValueError("the last hour is not in")

        asks += [("hours", hours), ("quarters", quarters), ("funding", funding), ("open interest", interest), ("premium", premium)]
        if coin == "BTCUSDT":
            def dollars():
                for r in self.coinbase() or []:
                    ts = int(r[0]) * 1000
                    if start <= ts <= cutoff - 2 * HOUR:      # the hour that ended just now is not settled yet, and gap() does not read it
                        kept["coinbase"][(ts - start) // HOUR] = float(r[4])
                if not np.isfinite(kept["coinbase"][-2]):
                    raise ValueError("the last settled hour is not in")
            asks.append(("coinbase", dollars))
        for what, ask in asks:
            if what != "hours" and need is not None and what not in need:
                kept["unread"].add(what)      # not asked is not known
                continue
            try:
                ask()
                self.failed.pop((coin, what), None)
            except Exception as error:  # noqa: BLE001  one figure of one coin cannot stop the others; without it the rule stays silent
                self.failed[coin, what] = type(error).__name__
                kept["unread"].add(what)
        self.kept[coin] = kept
        return kept

    def warm(self, coins, cutoff, needs=None):
        """Away from a decision: one coin that was never read, from its files. After a restart the coins come in one by one; the first time ever a coin takes some
        seconds, later a fraction of one."""
        coin = next((c for c in coins if c not in self.kept), None)
        if coin is not None:
            self._read(coin, cutoff, needs and needs[coin])
        return coin

    def refresh(self, coins, cutoff, needs=None):
        """Read every coin up to this closed hour, the first ones first, at most budget_s long; returns the coins that are not ready. They come in when they are,
        and until then coin() leaves them out. A coin whose read of before still hangs is not asked twice.
        needs: {coin: the figures beside hours its rules read}; None: everything."""
        assert cutoff % HOUR == 0
        pool = ThreadPoolExecutor(self.at_once)
        work = {pool.submit(self._read, coin, cutoff, None if needs is None else needs[coin]): coin for coin in dict.fromkeys(coins) if coin not in self.busy or self.busy[coin].done()}
        self.busy.update({coin: job for job, coin in work.items()})
        done, late = wait(work, timeout=self.budget_s)
        pool.shutdown(wait=False, cancel_futures=True)
        for job in done:
            if job.exception() is not None:
                self.failed[work[job], "files"] = type(job.exception()).__name__
        return sorted({*coins} - {work[job] for job in done})

    def _daily(self, coins, days, until):
        """Closed daily candles of these coins, or None when one of them did not answer: a list without one of its coins would be another list."""
        close, value = np.full((len(coins), len(days)), np.nan), np.full((len(coins), len(days)), np.nan)

        def one(i):
            for r in self._klines("/fapi/v1/klines", coins[i], DAY, int(days[0]), until):
                if float(r[5]) > 0:
                    k = (int(r[0]) - int(days[0])) // DAY
                    close[i, k], value[i, k] = float(r[4]), float(r[7])
        pool = ThreadPoolExecutor(self.at_once)
        jobs = [pool.submit(one, i) for i in range(len(coins))]
        done, late = wait(jobs, timeout=max(1.0, len(coins) / 50) * self.budget_s)
        pool.shutdown(wait=False, cancel_futures=True)
        return None if late or any(job.exception() for job in done) else (close, value)

    def choose_week(self, coins, now, batch=10):
        """On Sunday, away from a decision: the most traded coins next Monday's list is made of. A few coins a call, so that Binance never gets them all at
        once. Returns why it stopped: then nothing is asked for ten minutes, and what is in stays."""
        monday = (now // (7 * DAY) * 7 + 4 + 7 * (now % (7 * DAY) >= 4 * DAY)) * DAY
        if now < monday - DAY or self.chosen[0] == monday or now < self.week_next:
            return None
        if self.choosing[0] != monday:
            self.choosing = monday, {}
        days, got = np.arange(monday - 64 * DAY, monday, DAY), self.choosing[1]
        coins = [c for c in coins if c not in SKIP]
        for coin in [c for c in coins if c not in got][:batch]:
            try:
                got[coin] = [((int(r[0]) - int(days[0])) // DAY, float(r[7])) for r in self._klines("/fapi/v1/klines", coin, DAY, int(days[0]), monday - DAY) if float(r[5]) > 0]
            except Exception as error:  # noqa: BLE001  a list without one of its coins would be another list
                self.week_next = now + 600_000
                self.failed["week", "coins"] = said = f"{coin} did not answer ({type(error).__name__})"
                return said
        if all(c in got for c in coins):
            value = np.full((len(coins), len(days)), np.nan)
            for i, coin in enumerate(coins):
                for k, dollars in got[coin]:
                    value[i, k] = dollars
            self.chosen, self.choosing = (monday, [coins[i] for i in sorted(month_top(value, days, monday))]), (0, {})
            self.failed.pop(("week", "coins"), None)
        return None

    def list_week(self, cutoff):
        """Monday 00:00 UTC, once: the lists of max_day_momentum from the coins chosen on Sunday. Returns why there is none: the strategy then stays silent
        this week."""
        if cutoff % (7 * DAY) != 4 * DAY or self.week and self.week[0] == cutoff:
            return None
        coins, days, got = self.chosen[1], np.arange(cutoff - 64 * DAY, cutoff, DAY), None
        if self.chosen[0] == cutoff and coins:
            got = self._daily(coins, days, cutoff)
        self.week = cutoff, None if got is None else lists(coins, days, *got, [cutoff])
        if self.week[1] is not None:
            self.failed.pop(("week", "list"), None)
            return None
        self.failed["week", "list"] = said = ("no coins were chosen on Sunday" if self.chosen[0] != cutoff else "not every coin answered" if got is None else "too few coins")
        return said

    def missing(self, coin, cutoff):
        """What is not in of this closed hour: {"hours"}, or the other figures that were not asked or did not come."""
        kept = self.kept.get(coin)
        if not kept or kept["start"] + len(kept["oi"]) * HOUR != cutoff or not np.isfinite(kept["hours"][-1, 3]):
            return {"hours"}
        return kept["unread"]

    def coin(self, coin, cutoff):
        """The Coin at this closed hour, or None when its last hour is not in."""
        if "hours" in self.missing(coin, cutoff):
            return None
        kept = self.kept[coin]
        picks = None
        if self.week and self.week[1] and cutoff - self.week[0] < 7 * DAY:
            picks = self.week[1].get(coin, {})
        elif cutoff % (7 * DAY) != 4 * DAY:
            picks = {}
        unread, got = kept["unread"], {key: kept[key].copy() for key in FIELDS}
        for what, key in (("open interest", "oi"), ("premium", "premium"), ("quarters", "c15")):
            if what in unread:
                got[key][:] = np.nan
        return _coin(coin, kept["start"], got, kept["first"], [] if "funding" in unread else sorted(kept["funding"].values()),
                     None if "coinbase" in unread else kept["coinbase"].copy(), picks)
