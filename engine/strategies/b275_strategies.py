"""Four strategies, written here (no copied chart script). Replay and Demo call the same functions.

A signal at a bar uses only candles and funding/open-interest figures closed at that bar. Replay builds
hour and day bars from 1-minute candles. Demo uses the hour and day candles the paper lab already asks
OKX for. Missing funding or open interest means funding_div stays out. B277: these four use their own
exits (plan + bar_exit + walk), the same in the replay and on the Demo accounts. Size and leverage stay
the paper account's. This file does not change Live or any other strategy.

squeeze         Bollinger (20, 2) inside Keltner (20, 1.5 ATR) on the hour, then the first hour that
                leaves the squeeze, in the direction of the 20-bar slope of close minus the midline.
funding_div     Fade a new 20-hour high when open interest falls and funding is at least +3 bps
                (shorts pay the other way), or a new 20-hour low when open interest rises and funding
                is at most -3 bps.
meanrev_trend   RSI(14) at 30/70, or a close outside the Bollinger band, only with the 4-hour EMA(20) slope.
mtf_momentum    Day EMA(20) slope plus a 1-hour EMA 9/21 cross in that same direction.

B277 exits, fixed at the entry hour from that hour's close and ATR(14), then checked on 1-minute bars
(stop before target in the same minute). A signal exit waits for a later closed hour:
squeeze         stop 2.0 x ATR; no target; leave when the 20-bar momentum slope fades or flips sign.
meanrev_trend   stop 1.5 x ATR; leave when the hour crosses the Bollinger midline, or the 4h EMA slope flips.
mtf_momentum    stop 2.0 x ATR; leave on the opposite 1h EMA 9/21 cross, or when the daily EMA slope flips.
funding_div     stop 1.0 x ATR past the entry hour's low (long) or high (short); target 2.0 x ATR from the
                close; also leave when the opposite funding_div signal fires.
"""
from __future__ import annotations

import math
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from analyst import LONG, NO_TRADE, SHORT  # noqa: E402

del ROOT

NAMES = ("squeeze", "funding_div", "meanrev_trend", "mtf_momentum")
MAX_HOLD_MINUTES = 14 * 24 * 60   # the replay's longest window; Demo uses the same cap
M1, HOUR, H4, DAY = 60_000, 3_600_000, 14_400_000, 86_400_000
BB_N, BB_K, KC_ATR = 20, 2.0, 1.5
RSI_N, RSI_LOW, RSI_HIGH = 14, 30.0, 70.0
FAST, SLOW, TREND_N = 9, 21, 20
FUND_N, FUND_EXTREME_BPS = 20, 3.0
SCORE = 1.0


def _num(v) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def _sma(xs: List[float], n: int) -> Optional[float]:
    if len(xs) < n:
        return None
    return sum(xs[-n:]) / n


def _pstdev(xs: List[float], n: int) -> Optional[float]:
    if len(xs) < n:
        return None
    w = xs[-n:]
    m = sum(w) / n
    return math.sqrt(sum((x - m) ** 2 for x in w) / n)


def _atr(bars: List[dict], n: int) -> Optional[float]:
    if len(bars) < n + 1:
        return None
    total = 0.0
    for i in range(len(bars) - n, len(bars)):
        prev = float(bars[i - 1]["c"])
        total += max(float(bars[i]["h"]) - float(bars[i]["l"]), abs(float(bars[i]["h"]) - prev),
                     abs(float(bars[i]["l"]) - prev))
    return total / n


def _ema_last_two(closes: List[float], n: int):
    """(previous EMA, last EMA) once `n` seeds exist, or (None, None)."""
    if len(closes) < n + 1:
        return None, None
    k = 2 / (n + 1)
    e = sum(closes[:n]) / n
    prev = e
    for x in closes[n:]:
        prev, e = e, x * k + e * (1 - k)
    return prev, e


def _slope(ys: List[float]) -> float:
    n = len(ys)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    return num / den if den else 0.0


def _rsi(closes: List[float], n: int = RSI_N) -> Optional[float]:
    if len(closes) < n + 1:
        return None
    gain = loss = 0.0
    for i in range(len(closes) - n, len(closes)):
        d = closes[i] - closes[i - 1]
        gain += max(d, 0.0)
        loss += max(-d, 0.0)
    if loss == 0:
        return 100.0
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def _bands(bars: List[dict]):
    bars = bars[-BB_N - 1:]   # all it reads; a replay hands over a whole year
    closes = [float(b["c"]) for b in bars]
    mid, sd, a = _sma(closes, BB_N), _pstdev(closes, BB_N), _atr(bars, BB_N)
    if mid is None or sd is None or a is None:
        return None
    return mid, mid + BB_K * sd, mid - BB_K * sd, mid + KC_ATR * a, mid - KC_ATR * a


def _squeezed(bars: List[dict]) -> Optional[bool]:
    got = _bands(bars)
    if got is None:
        return None
    _mid, bb_u, bb_l, kc_u, kc_l = got
    return bb_u < kc_u and bb_l > kc_l


def squeeze_side(hours: List[dict]) -> Optional[str]:
    """First hour after a squeeze ends. hours: completed hour bars, oldest first, through this hour."""
    if len(hours) < BB_N + 1:
        return None
    was, now = _squeezed(hours[:-1]), _squeezed(hours)
    if was is not True or now is not False:
        return None
    slope = _momentum(hours)
    if slope > 0:
        return "long"
    if slope < 0:
        return "short"
    return None


def funding_div_side(hours: List[dict], funding_bps, oi_1h_pct) -> Optional[str]:
    """Fade a new N-hour extreme when open interest disagrees and funding is extreme with the crowd."""
    fund, oi = _num(funding_bps), _num(oi_1h_pct)
    if fund is None or oi is None or len(hours) < FUND_N:
        return None
    closes = [float(b["c"]) for b in hours]
    last, prev = closes[-1], closes[-FUND_N:-1]
    if last > max(prev) and oi < 0 and fund >= FUND_EXTREME_BPS:
        return "short"
    if last < min(prev) and oi > 0 and fund <= -FUND_EXTREME_BPS:
        return "long"
    return None


def _grouped(hours: List[dict], step: int, need: int) -> List[dict]:
    """Completed step-bars made only from finished hour bars. A bucket needs `need` hours."""
    buckets: Dict[int, dict] = {}
    order: List[int] = []
    for b in hours:
        start = int(b["ts"]) // step * step
        g = buckets.get(start)
        if g is None:
            buckets[start] = {"ts": start, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "n": 1}
            order.append(start)
        else:
            g["h"] = max(float(g["h"]), float(b["h"]))
            g["l"] = min(float(g["l"]), float(b["l"]))
            g["c"] = b["c"]
            g["n"] += 1
    return [buckets[s] for s in order if buckets[s]["n"] >= need and int(buckets[s]["ts"]) + step <= int(hours[-1]["ts"]) + HOUR]


def _trend_up(bars: List[dict]) -> Optional[bool]:
    closes = [float(b["c"]) for b in bars]
    prev, last = _ema_last_two(closes, TREND_N)
    if prev is None or last is None or last == prev:
        return None
    return last > prev


def meanrev_side(hours: List[dict], fours: Optional[List[dict]] = None) -> Optional[str]:
    """RSI or Bollinger extreme, only in the direction of the 4-hour EMA(20) slope. fours: its 4-hour bars, when made already."""
    if len(hours) < BB_N + 1:
        return None
    trend = _trend_up(_grouped(hours, H4, 4) if fours is None else fours)
    if trend is None:
        return None
    closes = [float(b["c"]) for b in hours]
    rsi = _rsi(closes)
    bands = _bands(hours)
    low = (rsi is not None and rsi <= RSI_LOW) or (bands is not None and closes[-1] <= bands[2])
    high = (rsi is not None and rsi >= RSI_HIGH) or (bands is not None and closes[-1] >= bands[1])
    if trend and low and not high:
        return "long"
    if not trend and high and not low:
        return "short"
    return None


def _crossed(closes: List[float]) -> Optional[str]:
    """1-hour EMA 9/21 cross on the last close: 'up' or 'down'. None when there is no fresh cross."""
    if len(closes) < SLOW + 1:
        return None
    prev_f, fast = _ema_last_two(closes, FAST)
    prev_s, slow = _ema_last_two(closes, SLOW)
    if None in (prev_f, fast, prev_s, slow):
        return None
    if prev_f <= prev_s and fast > slow:
        return "up"
    if prev_f >= prev_s and fast < slow:
        return "down"
    return None


def mtf_side(hours: List[dict], days: List[dict]) -> Optional[str]:
    """Daily EMA(20) slope and a 1-hour EMA cross in that direction. No exit of its own."""
    trend = _trend_up(days)
    cross = _crossed([float(b["c"]) for b in hours])
    if trend is True and cross == "up":
        return "long"
    if trend is False and cross == "down":
        return "short"
    return None


def _pack(side: Optional[str], reason: str) -> dict:
    action = {"long": LONG, "short": SHORT}.get(side or "", NO_TRADE)
    return {"action": action, "score": SCORE if action in (LONG, SHORT) else 0.0, "reason": reason}


def latest(hours: List[dict], days: List[dict], extra: Optional[dict] = None) -> Dict[str, dict]:
    """Demo: one read of the closed hour and day bars. extra holds funding_bps and oi_1h_pct already known."""
    extra = extra or {}
    hours = [b for b in hours if str(b.get("confirm", "1")) == "1"]
    days = [b for b in days if str(b.get("confirm", "1")) == "1"]
    return {
        "squeeze": _pack(squeeze_side(hours), "bollinger left the keltner channel"),
        "funding_div": _pack(funding_div_side(hours, extra.get("funding_bps"), extra.get("oi_1h_pct")),
                             "price and open interest diverged with extreme funding"),
        "meanrev_trend": _pack(meanrev_side(hours), "rsi or bollinger extreme with the 4-hour trend"),
        "mtf_momentum": _pack(mtf_side(hours, days), "daily trend and a 1-hour ema cross"),
    }


def _complete_hours(c1: List[dict]):
    """Completed clock hours inside c1, and the 1m index of each hour's last bar. Gaps are left out."""
    buckets: Dict[int, dict] = {}
    order: List[int] = []
    for i, b in enumerate(c1):
        if str(b.get("confirm", "1")) != "1":
            continue
        start = int(b["ts"]) // HOUR * HOUR
        g = buckets.get(start)
        if g is None:
            buckets[start] = {"ts": start, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "n": 1,
                              "end": i, "confirm": "1"}
            order.append(start)
        else:
            g["h"] = max(float(g["h"]), float(b["h"]))
            g["l"] = min(float(g["l"]), float(b["l"]))
            g["c"] = b["c"]
            g["n"] += 1
            g["end"] = i
    hours, ends = [], []
    for start in order:
        g = buckets[start]
        if g["n"] == 60 and int(c1[g["end"]]["ts"]) + M1 == start + HOUR:
            hours.append(g)
            ends.append(g["end"])
    return hours, ends


def _days_from_hours(hours: List[dict]) -> List[dict]:
    return _grouped(hours, DAY, 24) if hours else []


def replay_hours(c1: List[dict]):
    """Index completed hours once for an immutable replay candle window."""
    hours, ends = _complete_hours(c1)
    return hours, {end: k for k, end in enumerate(ends, 1)}


def _known(src, decision_ms: int) -> dict:
    if not src:
        return {}
    import extra_inputs
    return extra_inputs.lookup(src, decision_ms)


def _momentum(hours: List[dict]) -> Optional[float]:
    """20-bar slope of close minus the Bollinger midline. None until that window exists."""
    if len(hours) < BB_N:
        return None
    hours = hours[1 - 2 * BB_N:]   # BB_N midlines, the oldest over the BB_N - 1 hours before it
    closes = [float(b["c"]) for b in hours]
    resid = []
    for i in range(BB_N - 1, len(hours)):
        mid = _sma(closes[:i + 1], BB_N)
        if mid is None:
            return None
        resid.append(closes[i] - mid)
    if len(resid) < 2:
        return None
    return _slope(resid)


def plan(name: str, side: str, hours: List[dict]) -> Optional[dict]:
    """Stop and target prices fixed from the last closed hour. None when ATR(14) is not ready."""
    if name not in NAMES or side not in ("long", "short") or _atr(hours, 14) is None:
        return None
    atr = _atr(hours, 14)
    if atr is None or atr <= 0:
        return None
    bar = hours[-1]
    close = float(bar["c"])
    sign = 1.0 if side == "long" else -1.0
    if name == "funding_div":
        extreme = float(bar["l"] if side == "long" else bar["h"])
        stop = extreme - sign * 1.0 * atr
        tp = close + sign * 2.0 * atr
    else:
        mult = 1.5 if name == "meanrev_trend" else 2.0
        stop, tp = close - sign * mult * atr, None
    return {"stop": stop, "tp": tp, "atr": atr, "ref": close}


def bar_exit(name: str, side: str, hours: List[dict], days: Optional[List[dict]] = None,
             extra: Optional[dict] = None) -> Optional[str]:
    """Why this closed hour leaves the trade, or None. Uses only hours and days through this hour."""
    days, extra = days or [], extra or {}
    if name == "squeeze":
        if len(hours) < BB_N + 1:
            return None
        prev, now = _momentum(hours[:-1]), _momentum(hours)
        if prev is None or now is None or prev == 0:
            return None
        if (prev > 0 and now <= 0) or (prev < 0 and now >= 0):
            return "momentum flip"
        if abs(now) < abs(prev):
            return "momentum fade"
        return None
    if name == "meanrev_trend":
        if len(hours) >= BB_N + 1:
            before, after = _bands(hours[:-1]), _bands(hours)
            if before is not None and after is not None:
                prev_c, now_c = float(hours[-2]["c"]), float(hours[-1]["c"])
                crossed = (prev_c <= before[0] and now_c > after[0]) if side == "long" else (
                    prev_c >= before[0] and now_c < after[0])
                if crossed:
                    return "midline"
        trend = _trend_up(_grouped(hours, H4, 4))
        if (side == "long" and trend is False) or (side == "short" and trend is True):
            return "trend flip"
        return None
    if name == "mtf_momentum":
        cross = _crossed([float(b["c"]) for b in hours])
        if (side == "long" and cross == "down") or (side == "short" and cross == "up"):
            return "opposite cross"
        trend = _trend_up(days)
        if (side == "long" and trend is False) or (side == "short" and trend is True):
            return "daily flip"
        return None
    if name == "funding_div":
        opp = funding_div_side(hours, extra.get("funding_bps"), extra.get("oi_1h_pct"))
        if opp and opp != side:
            return "opposite signal"
    return None


def walk(name: str, side: str, c1: List[dict], signal_i: int, max_minutes: int, known=None,
         time_exit: bool = False, *, hourly=None) -> Optional[dict]:
    """One trade from the next minute after signal_i. Stop and target on each 1-minute bar (stop first);
    a signal exit fills at the close of a later completed hour. Bars after the exit are not read."""
    hours, end_at = replay_hours(c1) if hourly is None else hourly
    k = end_at.get(signal_i)
    if k is None or signal_i + 1 >= len(c1) or max_minutes < 1:
        return None
    levels = plan(name, side, hours[:k])
    if levels is None:
        return None
    entry_i = signal_i + 1
    entry = c1[entry_i]
    entry_px = float(entry["o"])
    if entry_px <= 0:
        return None
    sign = 1.0 if side == "long" else -1.0
    stop, tp = levels["stop"], levels["tp"]
    last_i = min(len(c1) - 1, entry_i + max_minutes - 1)

    def hit(i, px, reason):
        gross = (px / entry_px - 1.0) * sign
        return {"exit_i": i, "exit_ts": int(c1[i]["ts"]), "exit_px": px, "reason": reason,
                "gross_ret": gross, "side": side, "stop": stop, "tp": tp}

    for i in range(entry_i, last_i + 1):
        b = c1[i]
        o, h, l, c = (float(b[key]) for key in ("o", "h", "l", "c"))
        adverse, favor = (l, h) if side == "long" else (h, l)
        if sign * (adverse - stop) <= 0:
            gapped = sign * (o - stop) < 0
            return hit(i, o if gapped else stop, "stop_gap" if gapped else "stop")
        if tp is not None and sign * (favor - tp) >= 0:
            through = sign * (o - tp) >= 0
            return hit(i, o if through else tp, "take_profit")
        if i in end_at and i > signal_i:
            window = hours[:end_at[i]]
            extra = known(int(b["ts"]) + M1) if known else {}
            days = _days_from_hours(window) if name == "mtf_momentum" else None
            why = bar_exit(name, side, window, days, extra)
            if why:
                return hit(i, c, why)
        if time_exit and int(b["ts"]) + M1 - int(entry["ts"]) >= max_minutes * M1:
            return hit(i, c, "time_exit")
    b = c1[last_i]
    return hit(last_i, float(b["c"]), "open_at_end")


def replay_exit(c1, s, entry_i: int, cost_bps: float, funding_bps_8h: float, max_minutes: int,
                known=None, time_exit: bool = False, *, hourly=None) -> Optional[dict]:
    """The replay's trade dict for one B277 signal. Costs match backtest._replay_exit."""
    side = "long" if s["action"] == LONG else "short"
    hit = walk(s["strategy"], side, c1, s["i"], max_minutes, known, time_exit, hourly=hourly)
    if hit is None or entry_i >= len(c1):
        return None
    e = c1[entry_i]
    hold_h = (hit["exit_ts"] - e["ts"]) / 3_600_000
    net = hit["gross_ret"] * 1e4 - cost_bps - funding_bps_8h * hold_h / 8
    return {"entry_ts": e["ts"], "exit_ts": hit["exit_ts"], "exit_px": hit["exit_px"], "side": side,
            "strategy": s["strategy"], "reason": hit["reason"], "gross_bps": round(hit["gross_ret"] * 1e4, 2),
            "net_bps": round(net, 2), "hold_min": round(hold_h * 60, 1), "exit_i": hit["exit_i"]}


def index_signals(c1: List[dict], strategies, src=None, spans=None) -> Dict[str, Dict[int, str]]:
    """Replay: {strategy: {1m index: LONG or SHORT}} at the close of each completed hour. Later bars are not read.
    spans: only the decision times in one of these [from, to)."""
    want = [n for n in NAMES if n in strategies]
    out = {n: {} for n in want}
    if not want:
        return out
    hours, ends = _complete_hours(c1)
    # Whole bars of 4 hours and of days are the same in every window that holds them.
    fours, days = _grouped(hours, H4, 4) if hours else [], _days_from_hours(hours)

    def ended(rows, step):
        return rows[:bisect_right(rows, hours[k]["ts"] + HOUR - step, key=lambda b: b["ts"])]

    for k, i in enumerate(ends):
        if i >= len(c1) - 1:
            continue
        decision = int(c1[i]["ts"]) + M1
        if spans is not None and not any(a <= decision < b for a, b in spans):
            continue
        window = hours[:k + 1]
        if "squeeze" in out:
            side = squeeze_side(window)
            if side:
                out["squeeze"][i] = LONG if side == "long" else SHORT
        if "funding_div" in out:
            known = _known(src, decision)
            side = funding_div_side(window, known.get("funding_bps"), known.get("oi_1h_pct"))
            if side:
                out["funding_div"][i] = LONG if side == "long" else SHORT
        if "meanrev_trend" in out:
            side = meanrev_side(window, ended(fours, H4))
            if side:
                out["meanrev_trend"][i] = LONG if side == "long" else SHORT
        if "mtf_momentum" in out:
            side = mtf_side(window, ended(days, DAY))
            if side:
                out["mtf_momentum"][i] = LONG if side == "long" else SHORT
    return out
