"""Backtest of the desk's real rules on months of OKX 1m candles (read-only, public data, no key, no orders).

    .venv\\Scripts\\python.exe tools\\backtest.py                 # 60 days, the 8 busiest live crypto X-Perps
    .venv\\Scripts\\python.exe tools\\backtest.py --days 90 --markets 12

Signals: the same two strategies the bot ranks (15-bar breakout, volume acceleration), scored after costs with
the bot's own min_score. Not in the bot, test only: --strategies ema / ema5 = EMA 9/21 cross on 1m / 5m bars, closed
at the next opposite cross (or earlier by the stop rules). The optional trend_short experiment requires the
last 5m step and at least one of the previous two to be down (trend_long: up, the mirror), with a net 15m drop of at least twice the round-trip cost. It enters once per
qualifying stretch and closes within 30 minutes. Entry at the NEXT bar's open (no look-ahead). Exits: risk.simulate_exit, the bot's own
stop/trailing/time-exit rules, for a few exit variants the bot already supports as settings. At most one position
per market (5 min cooldown after an exit) and at most risk.max_positions at once across markets.
Costs: taker fee + slippage per side, plus funding per 8 h held. Results are split into the first and second half
of the period: a variant that only wins in one half is luck, not an edge.
Candles are cached in data/candles/ so a rerun is fast.
"""
from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import math
import sys
import sysconfig
import time
from array import array
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT, REPLAY_PREFILTER_DLL_SHA256, REPLAY_PREFILTER_DLL_SIZE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402

from analyst import LONG, SHORT, Analyst, AnalystConfig  # noqa: E402
from config import DEFAULTS, EXIT_RULES, load_settings  # noqa: E402
from filter import ScanFilterConfig  # noqa: E402
from risk import (FAR_BARS, atr_from_candles, choose_auto, level_tp, pick_level, simulate_exit,  # noqa: E402
                  stop_distances, swing_levels)
from scanner_analyst import AccelConfig, ScanConfig, accel_signal, trend_long_signals, trend_short_signals  # noqa: E402
from engine.strategies import model_entries
import b275_strategies  # noqa: E402  B275: squeeze, funding_div, meanrev_trend, mtf_momentum

M1, M5 = 60_000, 300_000
WINDOW = 70                 # bars a signal may look back (accel needs 66)
HORIZONS = (360, 2880, 20160)   # exit search windows: 6 h, 2 d, 14 d of 1m bars


def _rule_name(name: str, r: Dict[str, Any]) -> str:
    if r.get("stop_mode") != "atr":
        return f"{name}: stop 6%, instap-stop +0,5%, winst +2%"
    if r.get("atr_bar") == "auto":
        return f"{name}: per trade de traagste candles waarvan de stop binnen 6% past"
    return (f"{name}: stop {r['atr_init_mult']:g}x, instap {r['atr_breakeven_mult']:g}x, "
            f"winst {r['atr_take_profit_mult']:g}x ATR {r['atr_bar']}")


VARIANTS = {   # each builds on settings.json "risk"; first the exit rules the bot offers (config.EXIT_RULES)
    **{_rule_name(n, r): dict(r) for n, r in EXIT_RULES.items()},
    "Baseline: 6% stop, trail from +12%": {"breakeven_trigger_pct": 0, "take_profit_pct": 0},
    "kort: stop 0,6%, max 15 min": {"initial_stop_pct": 0.006, "trail_activation_pct": 1.0, "max_hold_minutes": 15},
    # From +1%, trail 0.5% behind the best price.
    "doel 1-2%: stop 0,75%, meeschuiven na +1%": {"initial_stop_pct": 0.0075, "trail_activation_pct": 0.01,
                                                   "trail_distance_pct": 0.005},
    # at 10x: -1% price = -10% of the margin, +2% price = +20%
    "stop 1%, winst pakken op +2%": {"initial_stop_pct": 0.01, "trail_activation_pct": 1.0, "take_profit_pct": 0.02},
}


# ---------------------------------------------------------------- data
def fetch_1m(get, inst_id: str, days: int, sleep=time.sleep) -> List[Dict[str, Any]]:
    """Confirmed 1m candles for the last `days`, oldest first. get(path, params) -> OKX rows."""
    start = int(time.time() * 1000) - days * 86_400_000
    out: Dict[int, Dict[str, Any]] = {}
    after = None
    while True:
        p = {"instId": inst_id, "bar": "1m", "limit": "100"}
        if after:
            p["after"] = after
        rows = get("/api/v5/market/history-candles", p) or []
        if not rows:
            break
        for r in rows:
            if str(r[8]) == "1":
                out[int(r[0])] = {"ts": int(r[0]), "o": float(r[1]), "h": float(r[2]), "l": float(r[3]),
                                  "c": float(r[4]), "vol": float(r[7] or r[5]), "confirm": "1"}
        after = rows[-1][0]
        if int(after) <= start:
            break
        sleep(0.11)   # OKX: 20 requests / 2 s for history-candles
    return [out[t] for t in sorted(out) if t >= start]


def load_candles(get, inst_id: str, days: int, cache: Path) -> List[Dict[str, Any]]:
    f = cache / f"{inst_id}_1m.json"
    now = int(time.time() * 1000)
    if f.exists():
        c = json.loads(f.read_text(encoding="utf-8"))
        if c and c[0]["ts"] <= now - days * 86_400_000 + 3_600_000 and c[-1]["ts"] >= now - 6 * 3_600_000:
            return [x for x in c if x["ts"] >= now - days * 86_400_000]
    c = fetch_1m(get, inst_id, days)
    cache.mkdir(parents=True, exist_ok=True)
    atomic_write(f, json.dumps(c))
    return c


def busiest_markets(get, n: int) -> List[str]:
    """Live crypto X-Perps by 24 h USD volume, BTC first."""
    inst = {d["instId"]: d for d in get("/api/v5/public/instruments", {"instType": "FUTURES"}) or []
            if d.get("ruleType") == "xperp" and str(d.get("instCategory")) == "1" and d.get("state") == "live"}
    vol = {}
    for t in get("/api/v5/market/tickers", {"instType": "FUTURES"}) or []:
        if t.get("instId") in inst:
            vol[t["instId"]] = float(t.get("volCcy24h") or 0) * float(t.get("last") or 0)
    ids = sorted(vol, key=lambda i: -vol[i])
    btc = [i for i in ids if i.startswith("BTC-")][:1]
    return (btc + [i for i in ids if i not in btc])[:n]


class Tape(list):
    """A replay's candles with their columns beside them, so work on every minute is one pass over a column. It is still
    the list, and everything that reads a list gives the same with it. Never add candles to one: make a new one."""

    def __init__(self, bars):
        super().__init__(bars)
        self.delisted = getattr(bars, "delisted", False)
        self._made = {}

    @cached_property
    def columns(self):
        """ts, o, h, l, c, vol as arrays; None unless every candle is plain: whole minutes in order, confirmed, known at its
        close, finite prices above zero. Without them each caller goes its old way."""
        import numpy as np

        if (not self or {type(b["ts"]) for b in self} != {int} or {str(b.get("confirm", "1")) for b in self} != {"1"}
                or any("available_ms" in b or "base_volume" in b for b in self)
                or any({type(b[k]) for b in self} != {float} for k in ("o", "h", "l", "c", "vol"))):
            return None
        out = {"ts": np.array([b["ts"] for b in self], dtype=np.int64),
               **{k: np.array([b[k] for b in self]) for k in ("o", "h", "l", "c", "vol")}}
        if ((out["ts"] % M1).any() or (np.diff(out["ts"]) <= 0).any() or not np.isfinite(out["vol"]).all()
                or not all((np.isfinite(out[k]) & (out[k] > 0)).all() for k in ("o", "h", "l", "c"))):
            return None
        return out

    def bars(self, ms):
        """(start times, to_bars(self, ms), minutes in each), made once."""
        def make():
            rows, counts = to_bars(self, ms), Counter(b["ts"] // ms * ms for b in self)
            return [b["ts"] for b in rows], rows, [counts[b["ts"]] for b in rows]
        return self.once(ms, make)

    def once(self, key, make):
        if key not in self._made:
            self._made[key] = make()
        return self._made[key]

    def atr(self, ms, end, period, whole=False):
        """atr_from_candles of the period + 1 bars before end; whole: None unless each has all its minutes."""
        def make():
            starts, rows, counts = self.bars(ms)
            lo, hi = bisect.bisect_left(starts, end - (period + 1) * ms), bisect.bisect_left(starts, end)
            if whole and not (hi - lo == period + 1 and all(n == ms // M1 for n in counts[lo:hi])):
                return None
            return atr_from_candles(rows[lo:hi], period)
        return self.once((ms, end, period, whole), make)


def columns(c1):
    return c1.columns if type(c1) is Tape else None


def _before(a, n):
    """Per row the n values up to and with it, one row per value; rows with fewer are not in it."""
    from numpy.lib.stride_tricks import sliding_window_view

    return sliding_window_view(a, n)


def _rolling(a, n, best):
    """best (max or min) of the n values up to and with each one; NaN, which no comparison passes, for the first n - 1."""
    import numpy as np

    out = np.full(len(a), np.nan)
    if len(a) >= n:
        out[n - 1:] = getattr(_before(a, n), best)(axis=1)
    return out


def _back(a, n):
    """The value n rows earlier, NaN for the first n."""
    import numpy as np

    return np.concatenate([np.full(min(n, len(a)), np.nan), a[:max(0, len(a) - n)]])


def accel_maybe(col, cfg):
    """False where accel_signal surely gives nothing: its volume does not rise or its move is too small (the same sums)."""
    import numpy as np

    v, c, k, out = col["vol"], col["c"], cfg.accel_bars, np.ones(len(col["c"]), dtype=bool)
    for i in range(k - 1):
        out &= _back(v, i) >= _back(v, i + 1)
    return out & (np.abs(c / _back(c, k) - 1) >= cfg.min_move_pct)


def range_maybe(col, an):
    """False where the breakout rule surely says its range is too wide (Analyst._evaluate, the same sums)."""
    hi, lo = (_back(_rolling(col[k], int(an.range_bars), best), 1) for k, best in (("h", "max"), ("l", "min")))
    return ~((hi - lo) / ((hi + lo) / 2) > an.max_range_pct)


def snap_maybe(col, cfg):
    """False where snapback_signal surely gives nothing: no fast move, or its extreme is not in the last bars and turning."""
    h, low, o, c = (col[k] for k in ("h", "l", "o", "c"))
    hi, lo = _rolling(h, cfg.move_bars, "max"), _rolling(low, cfg.move_bars, "min")
    return ((hi - lo) / hi >= cfg.min_move_pct) & (((_rolling(low, cfg.turn_bars, "min") == lo) & (c > o))
                                                  | ((_rolling(h, cfg.turn_bars, "max") == hi) & (c < o)))


def ema_maybe(closes, first, last, count, fast=9, slow=21, start=WINDOW):
    """For the bars first..last - 1: does ema_crosses of the count bars up to and with it cross on that last bar? The same
    sums as ema_crosses, one step for all bars at once. True as well where there are fewer bars."""
    import numpy as np

    out = np.ones(max(0, last - first), dtype=bool)
    for lo in range(max(first, count - 1), last, 4096):   # as many as fit the processor's cache
        hi = min(lo + 4096, last)
        at = lo - count + 1
        ef = closes[at:at + hi - lo].copy()
        es, up = ef.copy(), np.zeros(hi - lo, dtype=bool)
        for k in range(1, count):
            c, was = closes[at + k:at + k + hi - lo], up
            ef = ef + 2 / (fast + 1) * (c - ef)
            es = es + 2 / (slow + 1) * (c - es)
            up = ef > es
        out[lo - first:hi - first] = (up != was) & (count - 1 >= start)
    return out


# ---------------------------------------------------------------- signals
def to_5m(c1: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return to_bars(c1, M5)


def to_bars(c1: List[Dict[str, Any]], ms: int) -> List[Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for b in c1:
        k = b["ts"] // ms * ms
        x = out.get(k)
        if x is None:
            out[k] = dict(b, ts=k)
        else:
            x.update(h=max(x["h"], b["h"]), l=min(x["l"], b["l"]), c=b["c"], vol=x["vol"] + b["vol"])
    return [out[k] for k in sorted(out)]


def ema_crosses(bars: List[Dict[str, Any]], fast: int = 9, slow: int = 21, start: int = WINDOW) -> Dict[int, str]:
    """{bar index: LONG/SHORT} where EMA(fast) of the closes crosses EMA(slow); each EMA uses only bars up to it."""
    out: Dict[int, str] = {}
    ef = es = prev = None
    for k, b in enumerate(bars):
        ef = b["c"] if ef is None else ef + 2 / (fast + 1) * (b["c"] - ef)
        es = b["c"] if es is None else es + 2 / (slow + 1) * (b["c"] - es)
        up = ef > es
        if prev is not None and up != prev and k >= start:   # before `start` the EMAs are still warming up
            out[k] = LONG if up else SHORT
        prev = up
    return out


EMA_SCORE = 1.0   # shortcut: an EMA cross has no strength score, so test it on its own (--strategies ema)


def ema_signals(c1: List[Dict[str, Any]], c5: List[Dict[str, Any]], strategies) -> Dict[int, list]:
    """{1m bar index: [(strategy, action, score, exit index)]} for EMA 9/21 crosses on 1m ("ema") and 5m ("ema5").
    The exit index is the bar of the next (opposite) cross: the trade ends there unless a stop hits first."""
    ts1 = [b["ts"] for b in c1]
    out: Dict[int, list] = {}
    for name, bars in (("ema", c1), ("ema5", c5)):
        if name not in strategies:
            continue
        # a 5m cross is known at the close of the last 1m bar inside that 5m bar
        to_1m = (lambda k: k) if bars is c1 else (lambda k: bisect.bisect_left(ts1, c5[k]["ts"] + M5) - 1)
        xs = [(to_1m(k), a) for k, a in sorted(ema_crosses(bars).items())]
        for n, (i, a) in enumerate(xs):
            out.setdefault(i, []).append((name, a, EMA_SCORE, xs[n + 1][0] if n + 1 < len(xs) else None))
    return out


def signals(c1: List[Dict[str, Any]], an: AnalystConfig, accel: AccelConfig, min_score: float,
            cost_bps: float, inst_id: str = "x", strategies=("breakout", "accel"), only=None) -> List[Dict[str, Any]]:
    """Best qualifying signal per bar, using only bars up to and including that bar (an EMA signal also carries
    the bar of its own exit cross). only: B140a, the spans [from, to) of decision times (a bar's close) to look at;
    each bar's signal depends on that bar alone (the EMA and trend lines run over every bar as before)."""
    c5 = to_5m(c1)
    starts5 = [b["ts"] for b in c5]
    breakout = Analyst(an)
    ema = ema_signals(c1, c5, strategies)
    trend_shorts = trend_short_signals(c1, cost_bps) if "trend_short" in strategies else set()
    trend_longs = trend_long_signals(c1, cost_bps) if "trend_long" in strategies else set()
    out = []
    for i in range(WINDOW, len(c1) - 1):
        if only is not None and not any(a <= c1[i]["ts"] + M1 < b for a, b in only):
            continue
        win = c1[i - WINDOW + 1:i + 1]
        closed5 = bisect.bisect_right(starts5, c1[i]["ts"] + M1 - M5)   # 5m bars that ended by this bar's close
        cands = list(ema.get(i, []))
        if i in trend_shorts and c1[i + 1]["ts"] == c1[i]["ts"] + M1:
            # Binary setup like the EMA test; the score is not an estimated probability.
            cands.append(("trend_short", SHORT, 1.0, None))
        if i in trend_longs and c1[i + 1]["ts"] == c1[i]["ts"] + M1:
            cands.append(("trend_long", LONG, 1.0, None))
        if "breakout" in strategies:
            bp = breakout._evaluate({"inst_id": inst_id, "ts": c1[i]["ts"], "candles": win})
            cands.append(("breakout", bp.action, bp.score, None))
        if "accel" in strategies:
            # shortcut: no relative strength vs BTC (neutral 0.5), it only moves accel scores by +/-0.05
            ac = accel_signal(win, c5[max(0, closed5 - 2):closed5], None, accel)
            cands.append(("accel", ac["action"], ac["score"], None))
        best = None
        for name, act, raw, exit_i in cands:
            net = raw - 0.01 * cost_bps          # the scanner's cost penalty: 0.01 score point per bp
            if act in (LONG, SHORT) and net >= min_score and (best is None or net > best["score"]):
                best = {"i": i, "action": act, "strategy": name, "score": round(net, 4), "raw": raw, "c5_end": closed5}
                if exit_i is not None:
                    best["exit_i"] = exit_i
        if best:
            out.append(best)
    return out



_REPLAY_BACKENDS = ContextVar("replay_backends", default=None)


@contextmanager
def replay_backends():
    counts = Counter()
    token = _REPLAY_BACKENDS.set(counts)
    try:
        yield counts
    finally:
        _REPLAY_BACKENDS.reset(token)


def record_replay_backend(name):
    counts = _REPLAY_BACKENDS.get()
    if counts is not None:
        counts[name] += 1


def breakout_maybe(c1: List[Dict[str, Any]], an: AnalystConfig) -> Optional[List[bool]]:
    """Per bar, False where the breakout strategy surely gives no signal (its close stays within the range of
    the range_bars bars before it, widened by the buffer and a hair more), so signals_each skips the bot's evaluation
    there; True where it may (the evaluation decides, as always). Rust runs the loop when built, with the existing
    Numba and Python fallbacks. None when it cannot be sure: candles not strictly in time order, or a window
    the bot would cut (the evaluation then runs on every bar, as before B140d)."""
    rb, need = int(an.range_bars), max(int(an.range_bars), int(an.volume_lookback)) + 1
    if need > WINDOW or rb < 1 or any(c1[k]["ts"] <= c1[k - 1]["ts"] for k in range(1, len(c1))) \
            or any(str(b.get("confirm", "1")) != "1" for b in c1):
        record_replay_backend("unfiltered")
        return None
    buf = float(an.breakout_buffer_pct)
    h, low, c = ([float(b[k]) for b in c1] for k in ("h", "l", "c"))
    native = _rust_prefilter()
    if native is not None and c:
        doubles = ctypes.c_double * len(c)
        cols = [doubles.from_buffer(array("d", col)) for col in (h, low, c)]
        out = bytearray(len(c))
        flags = (ctypes.c_ubyte * len(c)).from_buffer(out)
        if native(*cols, flags, len(c), rb, buf, HAIR):
            record_replay_backend("rust_prefilter")
            return list(map(bool, out))
    fast = _numba_maybe()
    if fast is not None:
        import numpy as np
        out = np.ones(len(c), dtype=np.bool_)
        try:
            fast(np.array(h), np.array(low), np.array(c), rb, buf, out)
            record_replay_backend("numba_prefilter")
            return out.tolist()
        except Exception:  # noqa: BLE001  Numba could not compile it here: plain Python from now on
            _NUMBA[0] = None
    result = _maybe(h, low, c, rb, buf)
    record_replay_backend("python_prefilter")
    return result


HAIR = 1e-9   # the pre-filter's margin: wider than any rounding, so it never drops a bar the evaluation would take


def _rust():
    """The pinned library of replay_prefilter.rs, or None: then Numba and Python do its work, and the log says so."""
    lib = _load_rust()
    if lib is None:
        print("  replay_prefilter.dll is missing or not the pinned one: the replay runs in Python, slower, same results", flush=True)
    return lib


def _load_rust():
    if sys.platform != "win32" or sysconfig.get_platform() != "win-amd64":
        return None

    import _winapi

    path = Path(__file__).absolute().with_name("replay_prefilter.dll")
    try:
        if path.resolve(strict=True) != path:
            return None
        source = path.with_suffix(".rs").read_bytes()
        # Share reads only while checking and mapping the DLL, so it cannot be overwritten or renamed between them.
        handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 1, 0, _winapi.OPEN_EXISTING, 0, 0)
        try:
            data, error = _winapi.ReadFile(handle, REPLAY_PREFILTER_DLL_SIZE + 1)
            if error or hashlib.sha256(data).hexdigest() != REPLAY_PREFILTER_DLL_SHA256:
                return None
            lib = ctypes.CDLL(str(path), winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        finally:
            _winapi.CloseHandle(handle)
        identity = lib.replay_prefilter_source_v1
        identity.argtypes, identity.restype = [], ctypes.c_char_p
        if (identity() or b"").replace(b"\r\n", b"\n") != source.replace(b"\r\n", b"\n"):
            return None
        run = lib.replay_prefilter_v1
        run.argtypes = [ctypes.POINTER(ctypes.c_double)] * 3 + [
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_double, ctypes.c_double]
        run.restype = ctypes.c_bool
        lib.replay_exit_v1.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        lib.replay_exit_v1.restype = ctypes.c_int64
        lib.replay_trades_v1.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 2 + [ctypes.c_void_p] * 2 + [ctypes.c_size_t]
        lib.replay_trades_v1.restype = ctypes.c_bool
        return lib
    except (OSError, AttributeError):
        return None


@lru_cache(maxsize=1)
def _rust_prefilter():
    return (lib := _rust()) and lib.replay_prefilter_v1


@lru_cache(maxsize=1)
def _rust_exit():
    return (lib := _rust()) and lib.replay_exit_v1


@lru_cache(maxsize=1)
def _rust_trades():
    return (lib := _rust()) and lib.replay_trades_v1


def _maybe(h, low, c, rb: int, buf: float) -> List[bool]:
    out = [True] * len(c)
    for i in range(rb, len(c)):
        hi, lo = max(h[i - rb:i]), min(low[i - rb:i])
        out[i] = c[i] > hi * (1 + buf) * (1 - HAIR) or c[i] < lo * (1 - buf) * (1 + HAIR)
    return out


_NUMBA: list = []


def _numba_maybe():
    """The pre-filter compiled by Numba, cached in data/numba_cache inside the desk's folder; None without Numba."""
    if not _NUMBA:
        try:
            import os
            os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / "data" / "numba_cache"))
            from numba import njit
            _NUMBA.append(njit(cache=True)(_maybe_arrays))
        except Exception:  # noqa: BLE001  not installed, or it cannot compile here: plain Python
            _NUMBA.append(None)
    return _NUMBA[0]


def _maybe_arrays(h, low, c, rb, buf, out):
    for i in range(rb, len(c)):
        hi, lo = h[i - rb], low[i - rb]
        for k in range(i - rb + 1, i):
            hi = max(hi, h[k])
            lo = min(lo, low[k])
        out[i] = c[i] > hi * (1 + buf) * (1 - HAIR) or c[i] < lo * (1 - buf) * (1 + HAIR)


def engine() -> str:
    """Keep the B140 worker/cache backend label portable across systems with the optional Rust library."""
    return "numba" if _numba_maybe() is not None else "python"


def signals_each(c1: List[Dict[str, Any]], c5: List[Dict[str, Any]], an: AnalystConfig, accel: AccelConfig,
                 min_score: float, cost_bps: float, inst_id: str, strategies, only=None, src=None, far=None) -> Dict[str, List[Dict[str, Any]]]:
    """Signals() for each strategy on its own, in one pass over the candles: {strategy: its signals}, each list
    the same as signals(c1, ..., (strategy,)) gives. only: per strategy its spans [from, to) of decision times, or None for every bar. The breakout evaluation is skipped where breakout_maybe is sure it gives nothing.
    src: the replay's funding and metrics, read with the same point-in-time rule as the other inputs.
    far: the coin's 4H and 1D history (tm.far_levels), for an entry that looks back further than c1."""
    extended = [name for name in strategies if name in model_entries.NAMES]
    primary = [name for name in strategies if name not in model_entries.NAMES]
    col = columns(c1)
    out = model_entries.historical(c1, c5, extended, only, (src or {}).get("cmom_rows"),
                                   WINDOW, min_score, cost_bps, far, (src or {}).get("funding"),
                                   snap=snap_maybe(col, model_entries.SNAPBACK).tolist() if col and "snapback" in extended else None)
    if not primary:
        return out
    strategies = primary
    starts5 = [b["ts"] for b in c5]
    breakout = Analyst(an)
    ema = ema_signals(c1, c5, strategies)
    trend = {name: (trend_short_signals if name == "trend_short" else trend_long_signals)(c1, cost_bps)
             for name in ("trend_short", "trend_long") if name in strategies}
    spans = [span for name in strategies for span in only.get(name, ())] if only is not None else None
    fresh = b275_strategies.index_signals(c1, strategies, src, spans)
    maybe = breakout_maybe(c1, an) if "breakout" in strategies else None
    if maybe is not None and col:
        maybe = (range_maybe(col, an) & maybe).tolist()
    accel_may = accel_maybe(col, accel).tolist() if col and "accel" in strategies else None
    events = {*ema, *(i for found in (*trend.values(), *fresh.values()) for i in found)}
    out.update({name: [] for name in strategies})
    for i in range(WINDOW, len(c1) - 1):
        if not ("breakout" in strategies and (maybe is None or maybe[i])
                or "accel" in strategies and (accel_may is None or accel_may[i]) or i in events):
            continue
        decided = c1[i]["ts"] + M1
        names = [n for n in strategies if only is None or any(a <= decided < b for a, b in only.get(n, ()))]
        if not names:
            continue
        win = c1[i - WINDOW + 1:i + 1]
        closed5 = bisect.bisect_right(starts5, c1[i]["ts"] + M1 - M5)
        for name in names:
            cands = [e for e in ema.get(i, []) if e[0] == name]
            if name in trend and i in trend[name] and c1[i + 1]["ts"] == c1[i]["ts"] + M1:
                cands.append((name, SHORT if name == "trend_short" else LONG, 1.0, None))
            if name == "breakout" and (maybe is None or maybe[i]):
                bp = breakout._evaluate({"inst_id": inst_id, "ts": c1[i]["ts"], "candles": win})
                cands.append(("breakout", bp.action, bp.score, None))
            if name == "accel" and (accel_may is None or accel_may[i]):
                ac = accel_signal(win, c5[max(0, closed5 - 2):closed5], None, accel)
                cands.append(("accel", ac["action"], ac["score"], None))
            if name in fresh and i in fresh[name]:
                cands.append((name, fresh[name][i], b275_strategies.SCORE, None))
            best = None
            for nm, act, raw, exit_i in cands:
                net = raw - 0.01 * cost_bps          # the scanner's cost penalty: 0.01 score point per bp
                if act in (LONG, SHORT) and net >= min_score and (best is None or net > best["score"]):
                    best = {"i": i, "action": act, "strategy": nm, "score": round(net, 4), "raw": raw, "c5_end": closed5}
                    if exit_i is not None:
                        best["exit_i"] = exit_i
            if best:
                out[name].append(best)
    return out


def experiment_signals(c1: List[Dict[str, Any]], an: AnalystConfig, cost_bps: float, inst_id: str,
                       *, atr_score: bool = False, delay_minutes: int = 0) -> List[Dict[str, Any]]:
    """Breakout comparison using confirmed candles and the next (or delayed) minute open as the quote.

    The open is an execution proxy. Spread, order-book depth and fill delays inside a minute are unavailable.
    The score uses the signal candle, and the separate extension filter uses the proxy entry price.
    """
    if cost_bps < 0 or not math.isfinite(cost_bps):
        raise ValueError("expected a finite, nonnegative cost in basis points")
    if not isinstance(delay_minutes, int) or delay_minutes < 0:
        raise ValueError("delay must be a nonnegative whole number of minutes")
    scan, flt = ScanConfig(), ScanFilterConfig()
    if cost_bps > min(scan.max_cost_bps, flt.max_round_trip_cost_bps):
        return []
    breakout = Analyst(replace(an, min_score=0.0))
    needed = max(an.range_bars, an.volume_lookback, flt.atr_period) + 1
    starts5 = sorted({b["ts"] // M5 * M5 for b in c1})
    result = []
    for i in range(needed - 1, len(c1) - 1 - delay_minutes):
        bar, prev = c1[i], c1[i - 1]
        close = bar["c"]
        # An inside close against even the immediately preceding bar cannot break the larger range.
        if prev["l"] <= close <= prev["h"]:
            continue
        entry_i = i + 1 + delay_minutes
        entry = c1[entry_i]
        if entry["ts"] != bar["ts"] + (1 + delay_minutes) * M1:
            continue
        win = c1[i + 1 - needed:i + 1]
        if bar["ts"] - win[0]["ts"] != (needed - 1) * M1:
            continue
        if any(str(b.get("confirm", "1")) != "1" for b in c1[i + 1 - needed:entry_i + 1]):
            continue
        proposal = breakout.evaluate({"inst_id": inst_id, "ts": bar["ts"], "candles": win})
        if not proposal.is_trade:
            continue
        atr_1m = atr_from_candles(win, flt.atr_period)
        if not atr_1m:
            continue
        direction = 1 if proposal.action == LONG else -1
        edge = proposal.components["range_high" if direction == 1 else "range_low"]
        signal_distance = direction * (close - edge)
        entry_distance = direction * (entry["o"] - edge)
        entry_extension_bps = entry_distance / edge * 1e4
        if entry_extension_bps > flt.max_extension_bps or entry_distance / atr_1m > flt.max_extension_atr:
            continue
        raw = proposal.score
        if atr_score:
            earlier = win[-1 - an.volume_lookback:-1]
            avg_volume = sum(b["vol"] for b in earlier) / an.volume_lookback
            rel_volume = bar["vol"] / avg_volume if avg_volume > 0 else 0.0
            volume_component = min(1.0, max(0.0, (rel_volume - 1.0) / 2.0))
            candle_range = bar["h"] - bar["l"]
            strength = (close - bar["l"]) / candle_range if candle_range > 0 else 0.5
            close_component = strength if direction == 1 else 1.0 - strength
            raw = round(min(1.0, max(0.0,
                an.w_breakout * min(1.0, signal_distance / atr_1m)
                + an.w_volume * volume_component + an.w_close_strength * close_component
            )), 4)
        score = raw - scan.cost_penalty_per_bps * cost_bps
        if score >= an.min_score:
            result.append({"i": i, "entry_i": entry_i, "action": proposal.action, "strategy": "breakout",
                           "score": round(score, 4), "raw": raw, "ref_px": edge, "signal_close": close,
                           "atr_1m": atr_1m, "signal_extension_bps": signal_distance / edge * 1e4,
                           "entry_extension_bps": entry_extension_bps,
                           "c5_end": bisect.bisect_right(starts5, entry["ts"] - M5)})
    return result


# ---------------------------------------------------------------- trades
BAR_MS = {"1m": M1, "5m": M5, "15m": 900_000, "1H": 3_600_000}


def atr_at(c1: List[Dict[str, Any]], c5: List[Dict[str, Any]], s: Dict[str, Any], risk_cfg: Dict[str, Any]):
    """The ATR the bot reads at entry: the last atr_period COMPLETED atr_bar candles (5m or 1H)."""
    period, bar = int(risk_cfg.get("atr_period", 14)), str(risk_cfg.get("atr_bar", "5m"))
    if bar == "5m":
        return atr_from_candles(c5[max(0, s["c5_end"] - period - 1):s["c5_end"]], period)
    ms = BAR_MS.get(bar)
    if not ms:
        raise ValueError(f"atr_bar {bar!r}: the backtest knows {', '.join(BAR_MS)}")
    cur = c1[s["i"] + 1]["ts"] // ms * ms          # the candle the entry falls in is not complete yet
    if columns(c1):
        return c1.atr(ms, cur, period)
    lo = bisect.bisect_left(c1, cur - (period + 1) * ms, key=lambda b: b["ts"])
    hi = bisect.bisect_left(c1, cur, key=lambda b: b["ts"])
    return atr_from_candles(to_bars(c1[lo:hi], ms), period)


def _completed_window(c1: List[Dict[str, Any]], entry_ts: int, step: int, count: int) -> List[Dict[str, Any]]:
    """An exact consecutive window, ending before the higher-timeframe candle containing entry."""
    last = entry_ts // step * step
    first = last - count * step
    lo = bisect.bisect_left(c1, first, key=lambda b: b["ts"])
    hi = bisect.bisect_left(c1, last, key=lambda b: b["ts"])
    if hi - lo != count * (step // M1):
        return []
    rows = c1[lo:hi]
    if any(b["ts"] != first + i * M1 or str(b.get("confirm", "1")) != "1" for i, b in enumerate(rows)):
        return []
    return rows


def _trade_risk(risk_cfg, trend):
    """The exit settings of a trade; a trend trade closes within 30 minutes."""
    hold_limit = float(risk_cfg.get("max_hold_minutes", 0) or 0)
    return ({**risk_cfg, "max_hold_minutes": min(hold_limit, 30) if hold_limit > 0 else 30,
             "time_exit_skip_if_trailing": False} if trend else risk_cfg)


def _exit_plan(c1, c5, s, risk_cfg, entry_i, *, require_complete=False, far=None):
    """far: {"4H": (start times, rows), "1D": ...} with the coin's whole history as risk.swing_levels rows
    [ts, o, h, l, c], oldest first. With it and sr_swing the older bottoms/tops count as in risk._read_level;
    without it (60 days of OKX candles do not reach 300 daily candles back) only the sr_lookback level does."""
    entry = c1[entry_i]
    trade_risk = _trade_risk(risk_cfg, s["strategy"] in ("trend_short", "trend_long"))

    def atr_for(bar):
        if not require_complete:
            return atr_at(c1, c5, s, {**risk_cfg, "atr_bar": bar})
        period = int(risk_cfg.get("atr_period", 14))
        step = BAR_MS[bar]
        if columns(c1):
            return c1.atr(step, entry["ts"] // step * step, period, whole=True)
        rows = _completed_window(c1, entry["ts"], step, period + 1)
        return atr_from_candles(to_bars(rows, step), period)

    bar = risk_cfg.get("atr_bar", "5m")
    if not require_complete or risk_cfg.get("stop_mode") == "atr":
        if bar == "auto":
            rule, atr = choose_auto(entry["o"], risk_cfg, atr_for)
            trade_risk = {**trade_risk, **(rule or {})}
        else:
            atr = atr_for(bar)
    else:
        atr = None

    level, look, ms = None, int(trade_risk.get("sr_lookback", 0) or 0), BAR_MS.get(trade_risk.get("atr_bar"))
    if look and ms:
        if require_complete:
            past = _completed_window(c1, entry["ts"], ms, look)
        else:
            cur = entry["ts"] // ms * ms
            lo, hi = (bisect.bisect_left(c1, at, key=lambda b: b["ts"]) for at in (cur - look * ms, cur))
            if (col := columns(c1)) and hi > lo:
                past, level = (), float(col["l"][lo:hi].min() if s["action"] == SHORT else col["h"][lo:hi].max())
            else:
                past = c1[lo:hi]
        if past:
            level = min(b["l"] for b in past) if s["action"] == SHORT else max(b["h"] for b in past)
        if far and trade_risk.get("sr_swing"):
            side, older = "short" if s["action"] == SHORT else "long", []
            for fbar, fms in FAR_BARS.items():
                starts, rows = far.get(fbar) or ((), ())
                done = bisect.bisect_right(starts, entry["ts"] - fms)   # candles closed before the entry
                k = int(trade_risk["sr_swing"])
                find = lambda: swing_levels(side, rows[max(0, done - 300):done], k)   # noqa: E731,B023  used at once
                older += c1.once(("swing", fbar, id(rows), done, side, k), find) if type(c1) is Tape else find()
            best = pick_level(side, entry["o"], trade_risk, atr, [level] + older)
            level = level if best is None else best
    return trade_risk, atr, level


OUTCOME = ("mae_bps", "mfe_bps", "mae_min", "mfe_min", "hold_min")   # how a trade went: never a model input


def excursion(c1: List[Dict[str, Any]], entry_i: int, exit_ts: int, side: str) -> Dict[str, float]:
    """How far the price went against a trade (mae) and with it (mfe) between entry and exit, in bps of the entry
    price and never below zero, and how many minutes after the entry each extreme came.
    shortcut: the exit candle counts whole, also the part after the exit; use finer prices if that minute matters."""
    px = c1[entry_i]["o"]
    d = 1 if side == "long" else -1
    best = worst = px
    best_i = worst_i = entry_i
    if col := columns(c1):
        end = int(col["ts"].searchsorted(exit_ts, side="right"))
        if end > entry_i:
            high, low = col["h"][entry_i:end], col["l"][entry_i:end]
            top, bottom = int(high.argmax()), int(low.argmin())   # the first bar of each extreme, as the loop keeps it
            up = (float(high[top]), entry_i + top) if high[top] > px else (px, entry_i)
            down = (float(low[bottom]), entry_i + bottom) if low[bottom] < px else (px, entry_i)
            (best, best_i), (worst, worst_i) = (up, down) if d == 1 else (down, up)
    else:
        for i in range(entry_i, len(c1)):
            b = c1[i]
            if b["ts"] > exit_ts:
                break
            with_px, against_px = (b["h"], b["l"]) if d == 1 else (b["l"], b["h"])
            if d * (with_px - best) > 0:
                best, best_i = with_px, i
            if d * (against_px - worst) < 0:
                worst, worst_i = against_px, i
    return _extremes(c1, entry_i, d, best, best_i, worst, worst_i)


def _extremes(c1, entry_i, d, best, best_i, worst, worst_i):
    px = c1[entry_i]["o"]
    minutes = lambda i: (c1[i]["ts"] - c1[entry_i]["ts"]) / M1  # noqa: E731
    return {"mae_bps": round(d * (px - worst) / px * 1e4, 2), "mfe_bps": round(d * (best - px) / px * 1e4, 2),
            "mae_min": minutes(worst_i), "mfe_min": minutes(best_i)}


class _ExitPlan(ctypes.Structure):
    _fields_ = [(name, ctypes.c_double) for name in ("entry", "entry_ts", "init", "act", "trail", "be", "tp", "hold",
                                                     "milk_at", "milk_lock", "milk_keep")] + [
                (name, ctypes.c_bool) for name in ("long", "trail_share", "milk", "skip_trailing")]


EXITS = {0: "open_at_end", 1: "stop_gap", 2: "stop", 3: "trailing_stop", 4: "take_profit", 5: "time_exit"}


def exit_of(side, c1, start, end, cfg, atr, level):
    """simulate_exit of c1[start:end], entered at the open of the first: in Rust over the columns of a Tape, else as before."""
    e = c1[start]
    col, run = columns(c1), _rust_exit()
    end = min(end, len(c1))
    if col and run and (atr is None or type(atr) is float):
        px, long = e["o"], side == "long"
        d = stop_distances(px, px, cfg, atr)
        tp = level_tp(side, px, cfg, atr, level) or d["tp"]
        hold, trigger = float(cfg.get("max_hold_minutes", 0) or 0), cfg.get("milk_trigger_bps")
        lock = at = keep = 0.0
        if trigger is not None:   # risk.milk_stop
            cost = float(cfg.get("milk_cost_bps", 14.0))
            at = px * (cost + float(trigger)) / 1e4
            lock = px * (1 + (1 if long else -1) * (cost + float(cfg.get("milk_lock_bps", 0.0))) / 1e4)
            keep = 1 - float(cfg.get("milk_giveback", 0.5))
        share = d["mode"] != "atr"
        numbers = (px, e["ts"], d["init"], d["act"], float(cfg["trail_distance_pct"]) if share else d["trail"], d["be"], tp,
                   hold * 60_000, at, lock, keep)
        if all(map(math.isfinite, numbers)):
            plan = _ExitPlan(*numbers, long, share, trigger is not None, bool(cfg.get("time_exit_skip_if_trailing", True)))
            stop = ctypes.c_double()
            held, why = divmod(run(col["ts"].ctypes.data + 8 * start, *(col[k].ctypes.data + 8 * start for k in ("o", "h", "l")),
                                   end - start, ctypes.byref(plan), ctypes.byref(stop)), 8)
            if held > 0:
                bar, reason, sign = c1[start + held - 1], EXITS[why], 1 if long else -1
                if reason == "take_profit":
                    out, gross = px + tp if long else px - tp, tp / px
                else:
                    out = stop.value if reason in ("stop", "trailing_stop") else bar["o" if reason == "stop_gap" else "c"]
                    gross = (out / px - 1) * sign
                return {"exit_px": out, "exit_ts": bar["ts"], "reason": reason, "bars_held": held, "gross_ret": gross,
                        "stop_mode": d["mode"]}
    return simulate_exit(side, e["o"], e["ts"], c1[start:end], cfg, atr=atr, level=level)


def _replay_exit(c1, s, entry_i, trade_risk, atr, level, cost_bps, funding_bps_8h, *, until_data_end=False):
    side = "long" if s["action"] == LONG else "short"
    r, end = None, s.get("exit_i")   # the strategy's own exit bar (EMA: the next cross), if it has one
    horizons = HORIZONS
    if until_data_end and len(c1) - entry_i > HORIZONS[-1]:
        horizons = (*HORIZONS, len(c1) - entry_i)
    for h in horizons:
        last = entry_i + h if end is None else min(entry_i + h, end + 1)
        r = exit_of(side, c1, entry_i, last, trade_risk, atr, level)
        if r["reason"] == "open_at_end" and end is not None and last == end + 1:
            r["reason"] = "ema_cross"   # closed at the close of the bar where the opposite cross shows
        if r["reason"] != "open_at_end" or last >= len(c1):
            break
    return {**_trade(c1, s, entry_i, r["exit_ts"], r["reason"], r["gross_ret"], cost_bps, funding_bps_8h),
            **excursion(c1, entry_i, r["exit_ts"], side)}


def _trade(c1, s, entry_i, exit_ts, reason, gross_ret, cost_bps, funding_bps_8h):
    entry_ts = c1[entry_i]["ts"]
    if reason == "open_at_end" and getattr(c1, "delisted", False) and exit_ts == c1[-1]["ts"]:
        reason = "delisted"   # settled at the last real price (binance_candles.Delisted), a result
    hold_h = (exit_ts - entry_ts) / 3_600_000
    net = gross_ret * 1e4 - cost_bps - funding_bps_8h * hold_h / 8   # funding counted as a cost both ways
    return {"entry_ts": entry_ts, "exit_ts": exit_ts, "side": "long" if s["action"] == LONG else "short", "strategy": s["strategy"],
            "reason": reason, "gross_bps": round(gross_ret * 1e4, 2), "net_bps": round(net, 2),
            "hold_min": round(hold_h * 60, 1)}


class _Bars(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("ts", "o", "h", "l", "c")] + [("len", ctypes.c_size_t)]


class _Rule(ctypes.Structure):
    _fields_ = [("bars", _Bars)] + [(name, ctypes.c_int64) for name in ("bar_ms", "period", "look", "swing")] + [
        ("atr", ctypes.c_double * 5), ("pct", ctypes.c_double * 5)] + [
        (name, ctypes.c_double) for name in ("widest", "cap", "sr_atr", "sr_near", "hold")] + [
        ("milk", ctypes.c_double * 3)] + [(name, ctypes.c_bool) for name in ("by_atr", "five", "skip_trailing")]


OWN_EXIT = 6   # replay_trades_v1: the bar of the strategy's own exit


def _bars_of(c1, rows):
    """(_Bars, its columns) of a list of candles, dicts or [ts, o, h, l, c], made once per Tape; None unless plain."""
    def make():
        import numpy as np

        keys = ("ts", "o", "h", "l", "c") if rows and isinstance(rows[0], dict) else range(5)
        ts, *prices = [np.array([row[k] for row in rows], dtype=np.int64 if k in ("ts", 0) else np.float64) for k in keys]
        if (np.diff(ts) <= 0).any() or not all(np.isfinite(p).all() for p in prices):
            return None
        return _Bars(*(a.ctypes.data for a in (ts, *prices)), len(ts)), (ts, prices, rows)   # rows: so that its id stays its own
    return c1.once(("columns", id(rows)), make)


def _rule(cfg, bars):
    """One exit setting in numbers for replay_trades_v1: the defaults of stop_distances, level_tp and milk_stop."""
    inf, trigger = float("inf"), cfg.get("milk_trigger_bps")
    cost = float(cfg.get("milk_cost_bps", 14.0))
    return _Rule(
        bars or _Bars(), BAR_MS.get(cfg.get("atr_bar"), 0), int(cfg.get("atr_period", 14)), int(cfg.get("sr_lookback", 0) or 0),
        int(cfg.get("sr_swing") or 0),
        (ctypes.c_double * 5)(float(cfg.get("atr_init_mult", 2.0)), float(cfg.get("atr_trail_activation_mult", 3.0)),
                              float(cfg.get("atr_trail_mult", 2.0)), float(cfg.get("atr_breakeven_mult", 0) or 0),
                              float(cfg.get("atr_take_profit_mult", 0) or 0)),
        (ctypes.c_double * 5)(float(cfg["initial_stop_pct"]), float(cfg["trail_activation_pct"]), float(cfg["trail_distance_pct"]),
                              float(cfg.get("breakeven_trigger_pct", 0) or 0), float(cfg.get("take_profit_pct", 0) or 0)),
        float(cfg.get("initial_stop_pct") or inf), float(cfg.get("first_stop_cap_pct") or inf), float(cfg.get("sr_tp_atr", 0.5)),
        float(cfg.get("sr_min_pct", 0) or 0), float(cfg.get("max_hold_minutes", 0) or 0) * 60_000,
        (ctypes.c_double * 3)(*(float("nan"), 0, 0) if trigger is None else (
            cost + float(trigger), cost + float(cfg.get("milk_lock_bps", 0.0)), float(cfg.get("milk_giveback", 0.5)))),
        str(cfg.get("stop_mode", "pct")).lower() == "atr", cfg.get("atr_bar") == "5m", bool(cfg.get("time_exit_skip_if_trailing", True)))


def replay_signals(c1, c5, sigs, risk_cfg, cost_bps, funding_bps_8h, far=None):
    """Per signal (its trade, its plan) as replay works them out, all in one Rust call; None: ask replay (a strategy with an
    exit of its own, candles that are not plain, no library)."""
    out, run = [None] * len(sigs), _rust_trades()
    if not sigs or not columns(c1) or not run:
        return out
    import numpy as np

    own, col = {}, columns(c1)
    for n, s in enumerate(sigs):
        if s.get("strategy") not in b275_strategies.NAMES and "c5_end" in s:
            own.setdefault(s["strategy"] in ("trend_short", "trend_long"), []).append(n)
    history = [_bars_of(c1, (far or {}).get(bar, ((), ()))[1]) for bar in FAR_BARS]
    if None in history:
        return out
    tape = _Bars(*(col[k].ctypes.data for k in ("ts", "o", "h", "l", "c")), len(c1))
    for trend, places in own.items():
        base = _trade_risk(risk_cfg, trend)
        cfgs = [base] + ([{**base, **rule} for rule in risk_cfg.get("auto_rules") or ()] if base.get("atr_bar", "5m") == "auto" else [])
        rules = []
        for cfg in cfgs:
            bar = cfg.get("atr_bar", "5m")
            try:
                bars = None if bar == "auto" else _bars_of(c1, c5 if bar == "5m" else c1.bars(BAR_MS[bar])[1])
                if bar != "auto" and bars is None:
                    return out
                rules.append(_rule({**cfg, "atr_bar": bar}, bars and bars[0]))
            except (KeyError, TypeError, ValueError):   # not a whole exit setting: replay says what is wrong with it
                return out
        if any(rule.bar_ms < 1 or rule.period < 1 for rule in rules[1:] or rules):   # Rust cannot refuse: a fault there ends the process
            return out
        asked = np.array([(sigs[n]["i"] + 1, -1 if sigs[n].get("exit_i") is None else sigs[n]["exit_i"], sigs[n]["c5_end"],
                           sigs[n]["action"] == LONG) for n in places], dtype=np.int64)
        got = np.zeros(len(places), dtype=[(k, "i8") for k in ("why", "held", "rule", "best_at", "worst_at")]
                       + [(k, "f8") for k in ("gross", "best", "worst", "atr", "level")])
        if not run(ctypes.byref(tape), (_Bars * 2)(*(bars[0] for bars in history)), (_Rule * len(rules))(*rules), len(rules),
                   HORIZONS[-1], asked.ctypes.data, got.ctypes.data, len(places)):
            return out
        for n, (why, held, rule, best_i, worst_i, gross, best, worst, atr, level) in zip(places, got.tolist()):
            if why < 0:
                continue
            entry_i, long = sigs[n]["i"] + 1, sigs[n]["action"] == LONG
            reason = "ema_cross" if why == OWN_EXIT else EXITS[why]
            trade = _trade(c1, sigs[n], entry_i, c1[entry_i + held - 1]["ts"], reason, gross, cost_bps, funding_bps_8h)
            trade.update(_extremes(c1, entry_i, 1 if long else -1, best, best_i, worst, worst_i))
            out[n] = trade, (cfgs[rule], None if atr != atr else atr, None if level != level else level)
    return out


def replay(c1: List[Dict[str, Any]], c5: List[Dict[str, Any]], s: Dict[str, Any], risk_cfg: Dict[str, Any],
           cost_bps: float, funding_bps_8h: float, far=None, known=None, *, capture_plan=False, hourly=None, native_results=None,
           made=None) -> Dict[str, Any]:
    """One signal's trade with the bot's exit rules: entry at the next bar's open, costs and funding included.
    far: the coin's 4H and 1D history for the older bottoms/tops (see _exit_plan).
    squeeze, funding_div, meanrev_trend and mtf_momentum use their own exits. known(ms) supplies the
    funding and open interest already known at that minute. Other strategies ignore it.
    native_results belongs to one signal with fixed inputs and costs. made: what replay_signals gave for this signal."""
    entry_i = s["i"] + 1
    if s.get("strategy") in b275_strategies.NAMES:
        hold = float(risk_cfg.get("max_hold_minutes", 0) or 0)
        cap = int(hold) if hold > 0 else b275_strategies.MAX_HOLD_MINUTES
        key = cap, hold > 0
        if native_results is not None and key in native_results:
            cached = native_results[key]
            return None if cached is None else cached.copy()
        trade = b275_strategies.replay_exit(c1, s, entry_i, cost_bps, funding_bps_8h, cap, known, hold > 0,
                                           hourly=hourly)
        if trade is None:
            ts = c1[s["i"]]["ts"] if 0 <= s["i"] < len(c1) else None
            print(f"B277: skip {s.get('strategy')} at {ts}: no own exit", flush=True)
            if native_results is not None:
                native_results[key] = None
            return None
        result = {**trade, **excursion(c1, entry_i, trade["exit_ts"], trade["side"])}
        if native_results is not None:
            native_results[key] = result.copy()
        return result
    if made is not None:
        trade, (trade_risk, atr, level) = made
    else:
        trade_risk, atr, level = _exit_plan(c1, c5, s, risk_cfg, entry_i, far=far)
        trade = _replay_exit(c1, s, entry_i, trade_risk, atr, level, cost_bps, funding_bps_8h)
    if capture_plan:
        from engine.learning.exit_evidence import plan_terms

        entry = c1[entry_i]
        side, price = trade["side"], entry["o"]
        terms = stop_distances(price, price, trade_risk, atr)
        target = level_tp(side, price, trade_risk, atr, level) or terms["tp"]
        proof = plan_terms(side, price, (trade_risk, atr, terms["init"], target, terms["be"]))
        fill = [entry["ts"], price, side, "next minute open"]
        status = "ineligible"
        if proof and s.get("exit_i") is None and entry["ts"] == c1[s["i"]]["ts"] + M1:
            count = max(int(trade_risk.get("atr_period", 14)) + 1, int(trade_risk.get("sr_lookback") or 0))
            step = BAR_MS["1H"]
            boundary = entry["ts"] // step * step
            start = bisect.bisect_left(c1, boundary - count * step, key=lambda b: b["ts"])
            end = bisect.bisect_left(c1, boundary, key=lambda b: b["ts"])
            if end - start == count * (step // M1) and capture_plan(start, end):
                status = "resolved"
            else:
                status = "missing history"
        exit_i = bisect.bisect_right(c1, trade["exit_ts"], key=lambda b: b["ts"])
        trade["exit_evidence"] = {"entry": fill, "protection": proof, "target": target, "plan_status": status,
                                  "complete_exit_path": capture_plan(entry_i, exit_i)}
    return trade


def experiment_trade(c1, c5, s, risk_cfg, cost_bps, funding_bps_8h, *,
                     min_target_multiple=0.0, estimated_cost_bps=None):
    """Replay a simulated entry. The optional target filter uses only the plan knowable at entry."""
    entry_i = s["entry_i"]
    entry_px = c1[entry_i]["o"]
    trade_risk, atr, level = _exit_plan(c1, c5, s, risk_cfg, entry_i, require_complete=True)
    if risk_cfg.get("stop_mode") == "atr" and not atr:
        return None
    side = "long" if s["action"] == LONG else "short"
    target_level = level_tp(side, entry_px, trade_risk, atr, level)
    target = target_level if target_level is not None else stop_distances(entry_px, entry_px, trade_risk, atr)["tp"]
    target_bps = target / entry_px * 1e4
    planned_cost = cost_bps if estimated_cost_bps is None else estimated_cost_bps
    minimum = min_target_multiple * planned_cost
    if min_target_multiple and (target <= 0 or target_bps < minimum and not math.isclose(target_bps, minimum)):
        return None
    trade = _replay_exit(c1, s, entry_i, trade_risk, atr, level, cost_bps, funding_bps_8h, until_data_end=True)
    return dict(trade, entry_px=entry_px, target_bps=target_bps,
                selected_atr_bar=trade_risk.get("atr_bar") if atr else None, bodem_used=target_level is not None)


def chronological(candles: Dict[str, List[Dict[str, Any]]], sigs: Dict[str, List[Dict[str, Any]]],
                  risk_cfg: Dict[str, Any], cost_bps: float, funding_bps_8h: float, max_positions: int,
                  cooldown_s: float = 300) -> List[Dict[str, Any]]:
    """All markets' signals in time order, the way the bot takes them: within one entry minute the best score
    first (a signal's rank_score if a model changed it, else its score; then instId, like bot.cycle). A signal
    enters when its market has no open trade and is past the cooldown after its last exit, and fewer than
    max_positions trades are open. One refused for lack of room starts nothing, no trade and no cooldown, so that
    market's next signal can still enter once a place is free."""
    c5 = {m: to_5m(c) for m, c in candles.items()}
    idx = {m: {b["ts"]: n for n, b in enumerate(c)} for m, c in candles.items()}
    queue = sorted((candles[m][s["i"] + 1]["ts"], -s.get("rank_score", s["score"]), m, n)
                   for m, ss in sigs.items() for n, s in enumerate(ss))
    taken: List[Dict[str, Any]] = []
    free: Dict[str, int] = {}
    for ts, _, m, n in queue:
        s, c1 = sigs[m][n], candles[m]
        if ts < free.get(m, 0) or sum(1 for t in taken if t["exit_ts"] > ts) >= max_positions:
            continue
        t = replay(c1, c5[m], s, risk_cfg, cost_bps, funding_bps_8h)
        if t is None:
            continue
        t = dict(t, inst_id=m)
        taken.append(t)
        exit_i = idx[m].get(t["exit_ts"], s["i"] + 1)
        free[m] = c1[min(exit_i, len(c1) - 1)]["ts"] + M1 + cooldown_s * 1000
    return taken


def market_trades(c1: List[Dict[str, Any]], sigs: List[Dict[str, Any]], risk_cfg: Dict[str, Any],
                  cost_bps: float, funding_bps_8h: float, cooldown_s: float = 300) -> List[Dict[str, Any]]:
    """One market on its own: one position at a time; entry at the next bar's open."""
    return chronological({"": c1}, {"": sigs}, risk_cfg, cost_bps, funding_bps_8h, 1 << 30, cooldown_s)


def summarize(trades: List[Dict[str, Any]], cap_pct: float, t0: int, t1: int) -> Dict[str, Any]:
    n = len(trades)
    mid = (t0 + t1) // 2
    eq, peak, dd = 0.0, 0.0, 0.0
    for t in sorted(trades, key=lambda t: t["exit_ts"]):
        eq += t["net_bps"] / 1e4 * cap_pct * 100
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    pct = lambda ts: round(sum(t["net_bps"] for t in ts) / 1e4 * cap_pct * 100, 2)  # noqa: E731
    return {"trades": n, "per_day": round(n / max((t1 - t0) / 86_400_000, 1e-9), 2),
            "win_rate": round(sum(t["net_bps"] > 0 for t in trades) / n, 3) if n else None,
            "avg_net_bps": round(sum(t["net_bps"] for t in trades) / n, 1) if n else None,
            "total_pct": pct(trades), "first_half_pct": pct([t for t in trades if t["entry_ts"] < mid]),
            "second_half_pct": pct([t for t in trades if t["entry_ts"] >= mid]), "max_drawdown_pct": round(dd, 2),
            "avg_hold_min": round(sum(t["hold_min"] for t in trades) / n, 1) if n else None,
            "by_strategy_pct": {s: pct([t for t in trades if t["strategy"] == s])
                                for s in sorted({t["strategy"] for t in trades})}}


def run(candles: Dict[str, List[Dict[str, Any]]], s: Dict[str, Any], cost_bps: float, funding_bps_8h: float,
        strategies=("breakout", "accel")) -> Dict[str, Any]:
    an_fields = AnalystConfig.__dataclass_fields__
    an = AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in an_fields})
    sigs = {m: signals(c, an, AccelConfig(), an.min_score, cost_bps, m, strategies) for m, c in candles.items()}
    t0 = min(c[0]["ts"] for c in candles.values() if c)
    t1 = max(c[-1]["ts"] for c in candles.values() if c)
    cap = float(s["executor"].get("max_position_pct_of_equity", 0.08))
    out = {}
    for name, over in VARIANTS.items():
        cfg = {**s["risk"], **over}
        out[name] = summarize(chronological(candles, sigs, cfg, cost_bps, funding_bps_8h,
                                            int(s["risk"].get("max_positions", 3))), cap, t0, t1)
    return {"signals": {m: len(v) for m, v in sigs.items()}, "from_ms": t0, "to_ms": t1, "variants": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Backtest the desk's rules on OKX history (read-only).")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--markets", type=int, default=8)
    ap.add_argument("--fee-bps", type=float, default=5.0, help="taker fee per side (OKX: 0.05%%)")
    ap.add_argument("--slip-bps", type=float, default=2.0, help="spread + slippage per side")
    ap.add_argument("--funding-bps-8h", type=float, default=1.0, help="funding per 8 h held (0.01%%)")
    ap.add_argument("--strategies", default="breakout,accel",
                    help="comma list: breakout, accel, ema (1m), ema5 (5m), trend_short / trend_long (15m down- / uptrend, 30m exit)")
    ap.add_argument("--min-score", type=float, default=None, help="test another analyst.min_score (bot: 0.60)")
    a = ap.parse_args(argv)
    strategies = tuple(x.strip() for x in a.strategies.split(",") if x.strip())
    from okx_client import OkxClient
    client = OkxClient(env="live", read_only=True)   # public market data only: no key, no orders
    get = lambda path, p: client.get(path, p)  # noqa: E731
    from frozen_round import settings_file   # a frozen round reads the bot folder's settings, never a copy
    path = settings_file(ROOT)
    s = load_settings(path, use_env=False) if path.exists() else DEFAULTS
    if a.min_score is not None:
        s = {**s, "analyst": {**s["analyst"], "min_score": a.min_score}}
    cost =2 * (a.fee_bps + a.slip_bps)
    markets = busiest_markets(get, a.markets)
    candles = {}
    for n, m in enumerate(markets, 1):
        print(f"[{n}/{len(markets)}] fetching candles for {m} ...", flush=True)
        candles[m] = load_candles(get, m, a.days, ROOT / "data" / "candles")
    print("Calculating signals and trades ...", flush=True)
    res = run(candles, s, cost, a.funding_bps_8h, strategies)
    res.update(days=a.days, markets=markets, cost_bps_round_trip=cost, funding_bps_8h=a.funding_bps_8h,
               strategies=list(strategies))
    out = ROOT / "logs" / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"backtest_{time.strftime('%Y%m%d_%H%M%S')}.json"   # seconds: two runs in one minute both kept
    atomic_write(f, json.dumps(res, indent=1))
    print(f"\nStrategies: {', '.join(strategies)}. {a.days} days, {len(markets)} markets, costs {cost:g} bps per trade + funding. "
          f"Position size 8% of equity, up to {s['risk'].get('max_positions', 3)} at once.\n")
    print(f"{'Variant':36} {'trades':>6} {'/day':>5} {'win%':>6} {'bps/tr':>7} {'total%':>8} "
          f"{'1st half':>8} {'2nd half':>8} {'drawdown':>8} {'hold min':>8}")
    for name, v in res["variants"].items():
        wr = f"{v['win_rate'] * 100:.0f}" if v["win_rate"] is not None else "-"
        print(f"{name:36} {v['trades']:>6} {v['per_day']:>5} {wr:>6} {str(v['avg_net_bps']):>7} {v['total_pct']:>8} "
              f"{v['first_half_pct']:>8} {v['second_half_pct']:>8} {v['max_drawdown_pct']:>8} {str(v['avg_hold_min']):>8}")
    print(f"\nSaved: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
