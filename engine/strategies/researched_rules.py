"""The rules of the researched entries of dashboard/strategy_research.json 03 and 06 to 20, restated in our own words.

Pure functions of closed bars, oldest first and without gaps, ending at the decision. Each returns LONG, SHORT or None.
model_entries fetches the bars and is the only caller, for the replay, Demo and Live alike.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from math import log, sqrt

from analyst import LONG, SHORT

M1, QUARTER, HOUR, BLOCK, DAY = 60_000, 900_000, 3_600_000, 14_400_000, 86_400_000
KAMA_N, KAMA_FAST, KAMA_SLOW, KAMA_ER = 14, 2 / 3, 2 / 31, 0.3
BETA_BARS, SUM_BARS, STRENGTH = 180, 42, 1.5     # residual_btc: 4h bars of the regression and of the sum, and the threshold
HORIZONS, SIGMA_DAYS, MOMENTUM = (7, 14, 28), 30, 0.5   # tsmom_1d
FLOW_BARS = 24                                    # taker_divergence: 1h bars of the high or low and of the rolling flow
SETTLEMENTS, FEWEST, EXTREME = 90, 60, 2.5        # funding_extreme
PIVOT_LEFT, PIVOT_RIGHT = 4, 2                    # pivot_fade_4h
RSI_LEFT, RSI_RIGHT, RSI_NEAR, RSI_FAR = 5, 3, 5, 60   # rsi_divergence; 5 to the left is the source's own starting value


def _sign(up, down):
    """Both or neither: no signal."""
    return LONG if up and not down else SHORT if down and not up else None


def _sigma(xs):
    mean = sum(xs) / len(xs)
    return sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))


def rsi(closes, n):
    """Wilder's RSI at every close, None for the first n."""
    out, gain, loss = [None] * n, 0.0, 0.0
    for i in range(1, len(closes)):
        move = closes[i] - closes[i - 1]
        up, down = max(move, 0.0), max(-move, 0.0)
        if i <= n:
            gain, loss = gain + up / n, loss + down / n
        else:
            gain, loss = (gain * (n - 1) + up) / n, (loss * (n - 1) + down) / n
        if i >= n:
            out.append(100 - 100 / (1 + gain / loss) if loss else 100.0 if gain else 50.0)
    return out


def quarters(minutes):
    """Whole 15m bars of these minutes, with the volume sums the rolling VWAP needs."""
    out, count = [], 0
    for b in minutes:
        start = b["ts"] // QUARTER * QUARTER
        if not out or out[-1]["ts"] != start:
            if out and count != 15:
                out.pop()
            out.append({"ts": start, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "v": 0.0, "pv": 0.0, "ppv": 0.0})
            count = 0
        bar, price = out[-1], (b["h"] + b["l"] + b["c"]) / 3
        bar["h"], bar["l"], bar["c"] = max(bar["h"], b["h"]), min(bar["l"], b["l"]), b["c"]
        bar["v"] += b["vol"]
        bar["pv"] += b["vol"] * price
        bar["ppv"] += b["vol"] * price * price
        count += 1
    return out[:-1] if out and count != 15 else out


def taker_hours(minutes):
    """Whole hours of volume and bought volume. An hour with a minute that does not say what was bought is left out."""
    sums = {}
    for b in minutes:
        if b.get("tb") is not None:
            row = sums.setdefault(b["ts"] // HOUR * HOUR, [0, 0.0, 0.0])
            row[0], row[1], row[2] = row[0] + 1, row[1] + b["vol"], row[2] + b["tb"]
    return [{"ts": ts, "vol": vol, "tb": tb} for ts, (n, vol, tb) in sums.items() if n == 60]


# ---------- one size of bar, nothing else ----------
def kama_side(hours):
    """06: KAMA turns, with an efficiency ratio of at least 0.3 and the close on the same side of KAMA."""
    c = [b["c"] for b in hours]
    path = [abs(b - a) for a, b in zip(c, c[1:])]

    def ratio(i):
        walked = sum(path[i - KAMA_N:i])
        return abs(c[i] - c[i - KAMA_N]) / walked if walked else 0.0

    if ratio(len(c) - 1) < KAMA_ER:
        return None
    line = [c[KAMA_N - 1]]
    for i in range(KAMA_N, len(c)):
        share = (ratio(i) * (KAMA_FAST - KAMA_SLOW) + KAMA_SLOW) ** 2
        line.append(share * c[i] + (1 - share) * line[-1])
    before, last, now = line[-3:]
    return _sign(now > last <= before and c[-1] > now, now < last >= before and c[-1] < now)


def streak_side(blocks):
    """07: the third close in a row above (below) the one before it, not the fourth."""
    moves = [b["c"] - a["c"] for a, b in zip(blocks, blocks[1:])]
    return _sign(min(moves[1:]) > 0 >= moves[0], max(moves[1:]) < 0 <= moves[0])


def momentum_side(days):
    """09: the mean of the 7, 14 and 28 day returns, each over its own expected size, crosses 0.5."""
    c = [b["c"] for b in days]

    def score(end):
        sigma = _sigma([log(c[i] / c[i - 1]) for i in range(end - SIGMA_DAYS + 1, end + 1)])
        return sum(log(c[end] / c[end - h]) / (sigma * sqrt(h)) for h in HORIZONS) / len(HORIZONS) if sigma else 0.0

    was, now = score(len(c) - 2), score(len(c) - 1)
    return _sign(was <= MOMENTUM < now, was >= -MOMENTUM > now)


def pullback_side(hours):
    """11: RSI(2) drops under 10 above the 200-hour mean, or rises over 90 under it."""
    c = [b["c"] for b in hours]
    (was, now), mean = rsi(c, 2)[-2:], sum(c[-200:]) / 200
    return _sign(now < 10 <= was and c[-1] > mean, now > 90 >= was and c[-1] < mean)


def cloud_side(blocks):
    """14: the first close beyond the cloud, which was computed 26 bars earlier, with both confirmations."""
    c, last = [b["c"] for b in blocks], len(blocks) - 1

    def middle(n, end):
        part = blocks[end - n + 1:end + 1]
        return (max(b["h"] for b in part) + min(b["l"] for b in part)) / 2

    def cloud(k):
        return (middle(9, k - 26) + middle(26, k - 26)) / 2, middle(52, k - 26)

    (now, was), turn, base = (cloud(last), cloud(last - 1)), middle(9, last), middle(26, last)
    return _sign(c[-1] > max(now) and c[-2] <= max(was) and turn > base and c[-1] > c[-27],
                 c[-1] < min(now) and c[-2] >= min(was) and turn < base and c[-1] < c[-27])


def outside_side(blocks):
    """16: a bar beyond both ends of the one before it, in the direction of its own body."""
    a, b = blocks
    wide = b["h"] > a["h"] and b["l"] < a["l"]
    return _sign(wide and b["c"] > b["o"], wide and b["c"] < b["o"])


def pivot_side(blocks):
    """18: against a high above the 4 bars before and the 2 after it, only once those 2 have closed. Mirrored for a low."""
    p, rest = blocks[PIVOT_LEFT], blocks[:PIVOT_LEFT] + blocks[PIVOT_LEFT + 1:]
    return _sign(p["l"] < min(b["l"] for b in rest), p["h"] > max(b["h"] for b in rest))


def divergence_side(hours):
    """20: price makes a lower low, RSI(14) a higher low, on the pivot confirmed now and the RSI pivot before it."""
    line, new = rsi([b["c"] for b in hours], 14), len(hours) - 1 - RSI_RIGHT

    def pivot(p, sign):
        rest = line[p - RSI_LEFT:p] + line[p + 1:p + 1 + RSI_RIGHT]
        return all(sign * line[p] < sign * x for x in rest)

    def found(sign, price, extreme):
        if not pivot(new, sign):
            return False
        old = next((p for p in range(new - 1, new - RSI_FAR - 1, -1) if pivot(p, sign)), new)
        return (new - old >= RSI_NEAR and sign * line[old] < sign * extreme and sign * line[new] > sign * line[old]
                and sign * hours[new][price] < sign * hours[old][price])

    return _sign(found(1, "l", 30), found(-1, "h", 70))


# ---------- rules that need something beside their bars ----------
def strength_side(blocks, btc):
    """08: what 42 bars moved beyond their share of BTC's moves, over its own expected size, crosses 1.5."""
    def moves(rows):
        return [b["c"] / a["c"] - 1 for a, b in zip(rows, rows[1:])]

    y, x, n = moves(blocks), moves(btc), BETA_BARS
    sx, sy = sum(x[:n]), sum(y[:n])
    sxx, sxy = sum(v * v for v in x[:n]), sum(a * b for a, b in zip(x, y[:n]))
    left = []
    for i in range(n - 1, len(x)):
        if i >= n:
            a, b = x[i - n], y[i - n]
            sx, sy = sx + x[i] - a, sy + y[i] - b
            sxx, sxy = sxx + x[i] * x[i] - a * a, sxy + x[i] * y[i] - a * b
        spread = n * sxx - sx * sx
        if spread <= 0:
            return None
        left.append(y[i] - (n * sxy - sx * sy) / spread * x[i])

    def score(part):
        sigma = _sigma(part)
        return sum(part) / (sigma * sqrt(SUM_BARS)) if sigma else 0.0

    was, now = score(left[:-1]), score(left[1:])
    return _sign(was <= STRENGTH < now, was >= -STRENGTH > now)


def flow_extreme(hours):
    """12: LONG at a new 24-hour closing low, SHORT at a new high, with the hour that held it before. None between."""
    *old, last = hours[-FLOW_BARS:]
    high, low = (max(old, key=lambda b: (b["c"], b["ts"])), min(old, key=lambda b: (b["c"], -b["ts"])))
    return (SHORT, high["ts"]) if last["c"] > high["c"] else (LONG, low["ts"]) if last["c"] < low["c"] else None


def flow_side(side, before, flows):
    """12: only when the net bought share of 24 hours is less extreme now than it was at that earlier hour."""
    def share(end):
        part = flows[end - FLOW_BARS:end]
        volume = sum(b["vol"] for b in part)
        return (2 * sum(b["tb"] for b in part) - volume) / volume if volume > 0 else None

    now, then = share(len(flows)), share((before - flows[0]["ts"]) // HOUR + 1)
    if now is None or then is None:
        return None
    return side if (now < then if side == SHORT else now > then) else None


def funding_side(hours, rows):
    """15: against the settlement that was just published when it stands 2.5 deviations out and price went along."""
    gaps = {round((b["ts"] - a["ts"]) / HOUR) for a, b in zip(rows, rows[1:])}
    rates = [r["rate"] for r in rows]   # one interval in the whole window, so the rate per hour gives the same z
    sigma, moved = _sigma(rates), hours[-1]["c"] - hours[0]["c"]
    if len(gaps) != 1 or not sigma:
        return None
    z = (rates[-1] - sum(rates) / len(rates)) / sigma
    return _sign(z <= -EXTREME and moved < 0, z >= EXTREME and moved > 0)


def fade_side(bars, high, low, close):
    """10: the first 15m bar today that goes through Camarilla S3 (R3) and closes back, unless one closed beyond S4 (R4)."""
    reach = 1.1 * (high - low)
    s3, s4, r3, r4 = close - reach / 4, close - reach / 2, close + reach / 4, close + reach / 2

    def side(b):
        return _sign(b["l"] < s3 < b["c"], b["h"] > r3 > b["c"])

    now, before = side(bars[-1]), bars[:-1]
    if now is None or any(b["c"] < s4 if now == LONG else b["c"] > r4 for b in before):
        return None
    return None if any(side(b) == now for b in before) else now


def vwap_side(bars, cost_bps):
    """13: the last 15m bar went through the 24-hour VWAP -/+ 2 deviations and closed back; not when 2 deviations are
    less than three round trips of cost."""
    volume = sum(b["v"] for b in bars)
    if not volume > 0:
        return None
    mean = sum(b["pv"] for b in bars) / volume
    band, last = 2 * sqrt(max(sum(b["ppv"] for b in bars) / volume - mean * mean, 0.0)), bars[-1]
    if band / mean < 3 * cost_bps / 1e4:
        return None
    return _sign(last["l"] < mean - band < last["c"], last["h"] > mean + band > last["c"])


def inside_levels(days):
    """03: yesterday's high and low when it was the narrowest of 7 days and inside the day before; else ()."""
    (*_, before, last), width = days, [b["h"] - b["l"] for b in days]
    ready = width[-1] < min(width[:-1]) and last["h"] < before["h"] and last["l"] > before["l"]
    return (last["h"], last["l"]) if ready else ()


def weekend(ms):
    """19: is this Friday 16:00 in New York? Its clock goes forward on the second Sunday of March, back on the first of November."""
    at = datetime.fromtimestamp(ms / 1000, timezone.utc)
    if at.weekday() != 4 or ms % HOUR:
        return False
    second, first = (d + timedelta(days=6 - d.weekday()) for d in (date(at.year, 3, 8), date(at.year, 11, 1)))
    return at.hour == (20 if second <= at.date() < first else 21)
