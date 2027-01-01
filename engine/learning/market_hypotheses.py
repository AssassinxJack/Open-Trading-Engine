"""Four original, causal entry-signal hypotheses adapted from public TradingView ideas (no Pine copied).

signals(c1, family, variant) -> [{"i": final 1m row, "action": LONG|SHORT}, ...], sorted by i.
c1 = validated 1m rows (ts/o/h/l/c/vol/confirm). A signal is known at the close of row i, so only bars that closed
at or before it are used; the next row i+1 must be adjacent and confirmed (it is the next-open quote). Partial,
gap or unconfirmed bars never make a signal, and indicators restart after a gap. No costs, scores or trading here.
GRID lists each predeclared (family, variant) with its source URLs and baseline family for the paired replay."""
import math
import sys
from pathlib import Path

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT)]
from analyst import LONG, SHORT  # noqa: E402

M1, H1, H2 = 60_000, 3_600_000, 7_200_000
TV = "https://www.tradingview.com/script/"
GRID = {
    "range_bb_rsi": {"urls": [TV + "A3xy7WD4-Maiko-Range-Scalper-Sideways-BB-RSI-v4-clean/"], "baseline": "mean_reversion",
                     "variants": ["base", "adx_low", "range1h"]},
    "squeeze_release": {"urls": [TV + "e9D83CQS-Fenix-Wyckoff-Squeeze-BTC-30m/"], "baseline": "breakout",
                        "variants": ["base", "bias2h"]},
    "trend_rsi_pullback": {"urls": [TV + "RAIkCOKJ-RSI-Mean-Reversion-Strategy/"], "baseline": "ema5",
                           "variants": ["m5_long", "m5_short", "m15_long", "m15_short"]},
    "donchian_breakout": {"urls": [TV + "tuC7aGNI/", TV + "aGjVN33a-QZ-Trend-Crypto-Edition-v1-1a-Donchian-EMA-ATR-Liquidity-F/"],
                          "baseline": "breakout", "variants": ["base", "atr05", "ema200", "adx20"]},
}


def pairs():
    return [(f, v) for f, g in GRID.items() for v in g["variants"]]


def _bars(c1, tf, check=None):
    """Complete, consecutive, confirmed tf-minute bars; `seg` changes after a missing bar. e = row index of its last minute."""
    if any(b["ts"] <= a["ts"] for a, b in zip(c1, c1[1:])):
        raise ValueError("c1 must be strictly increasing in ts")
    m, out, i, seg, last = tf * M1, [], 0, 0, None
    while i < len(c1):
        if check:
            check()
        t0 = c1[i]["ts"] // m * m
        j = i
        while j < len(c1) and c1[j]["ts"] < t0 + m:
            j += 1
        rows = c1[i:j]
        if len(rows) == tf and rows[0]["ts"] == t0 and all(str(r.get("confirm", "1")) == "1" for r in rows):
            seg += last is not None and last != t0 - m
            out.append({"t0": t0, "o": rows[0]["o"], "h": max(r["h"] for r in rows), "l": min(r["l"] for r in rows),
                        "c": rows[-1]["c"], "e": j - 1, "seg": seg})
            last = t0
        i = j
    return out


def _wilder(x, n):
    out, f = [None] * len(x), next((k for k, v in enumerate(x) if v is not None), None)
    if f is None or len(x) < f + n:
        return out
    out[f + n - 1] = a = sum(x[f:f + n]) / n
    for k in range(f + n, len(x)):
        out[k] = a = (a * (n - 1) + x[k]) / n
    return out


def _ema(x, n):
    out = [None] * len(x)
    if len(x) < n:
        return out
    out[n - 1] = a = sum(x[:n]) / n
    for k in range(n, len(x)):
        out[k] = a = a + (x[k] - a) * 2 / (n + 1)
    return out


def _ind(bs, check=None, bb=False, rsi=False, ema=(), atr=(), adx=False):
    """Indicators per bar, restarted in every segment: {name: list}."""
    res = {}
    for s in sorted({b["seg"] for b in bs}):
        if check:
            check()
        seg = [b for b in bs if b["seg"] == s]
        c, n, d = [b["c"] for b in seg], len(seg), {}
        tr = [seg[0]["h"] - seg[0]["l"]] + [max(b["h"] - b["l"], abs(b["h"] - a["c"]), abs(b["l"] - a["c"]))
                                            for a, b in zip(seg, seg[1:])]
        if bb:
            d["mid"] = [sum(c[k - 19:k + 1]) / 20 if k >= 19 else None for k in range(n)]
            d["sd"] = [math.sqrt(sum((v - d["mid"][k]) ** 2 for v in c[k - 19:k + 1]) / 20) if k >= 19 else None
                       for k in range(n)]
        if rsi:
            up = [None] + [max(c[k] - c[k - 1], 0.0) for k in range(1, n)]
            dn = [None] + [max(c[k - 1] - c[k], 0.0) for k in range(1, n)]
            au, ad = _wilder(up, 14), _wilder(dn, 14)
            d["rsi"] = [None if u is None else 100.0 if w == 0 else 100 - 100 / (1 + u / w) for u, w in zip(au, ad)]
        for p in ema:
            d[f"ema{p}"] = _ema(c, p)
        for p in atr:
            d[f"atr{p}"] = _wilder(tr, p)
        if adx:
            pdm = [None] + [max(seg[k]["h"] - seg[k - 1]["h"], 0.0) if seg[k]["h"] - seg[k - 1]["h"] > seg[k - 1]["l"] - seg[k]["l"] else 0.0
                            for k in range(1, n)]
            ndm = [None] + [max(seg[k - 1]["l"] - seg[k]["l"], 0.0) if seg[k - 1]["l"] - seg[k]["l"] > seg[k]["h"] - seg[k - 1]["h"] else 0.0
                            for k in range(1, n)]
            st, sp, sn = _wilder([None] + tr[1:], 14), _wilder(pdm, 14), _wilder(ndm, 14)
            dx = [None if t is None or t == 0 else 100 * abs(p - q) / (p + q) if p + q else 0.0
                  for t, p, q in zip(st, sp, sn)]
            d["adx"] = _wilder(dx, 14)
        for k, v in d.items():
            res.setdefault(k, []).extend(v)
    return res


def _next_ok(c1, i):
    return i + 1 < len(c1) and c1[i + 1]["ts"] == c1[i]["ts"] + M1 and str(c1[i + 1].get("confirm", "1")) == "1"


def _prior(bars, tf_min, t_end):
    """The last completed bar of that timeframe ending at or before t_end, or None."""
    t0 = t_end // (tf_min * M1) * (tf_min * M1) - tf_min * M1
    return next((b for b in bars if b["t0"] == t0), None) if bars else None


def _bar_signals(c1, family, variant, check):
    tf = {"range_bb_rsi": 5, "squeeze_release": 30, "trend_rsi_pullback": 5 if variant[:2] == "m5" else 15}[family]
    bs = _bars(c1, tf, check)
    if family == "range_bb_rsi":
        ind = _ind(bs, check, bb=True, rsi=True, adx=True)
        hour = _bars(c1, 60, check) if variant == "range1h" else None
    elif family == "squeeze_release":
        ind = _ind(bs, check, bb=True, ema=(20,), atr=(20,))
        h2 = _bars(c1, 120, check) if variant == "bias2h" else None
        h2i = _ind(h2, check, ema=(20,)) if h2 else {}
    else:
        ind = _ind(bs, check, rsi=True, ema=(100,))
    out = []
    for k in range(1, len(bs)):
        if check:
            check()
        b, a = bs[k], bs[k - 1]
        if a["seg"] != b["seg"] or not _next_ok(c1, b["e"]):
            continue
        g = lambda name, j=k: ind[name][j]  # noqa: E731
        act = None
        if family == "range_bb_rsi":
            if None in (g("mid"), g("mid", k - 1), g("rsi", k - 1), g("adx")):
                continue
            lo, up, plo, pup = (g("mid") - 2 * g("sd"), g("mid") + 2 * g("sd"),
                                g("mid", k - 1) - 2 * g("sd", k - 1), g("mid", k - 1) + 2 * g("sd", k - 1))
            if a["c"] < plo and g("rsi", k - 1) < 30 and b["c"] >= lo:
                act = LONG
            elif a["c"] > pup and g("rsi", k - 1) > 70 and b["c"] <= up:
                act = SHORT
            if variant == "adx_low" and not g("adx") < 20:
                act = None
            if hour is not None:
                p = _prior(hour, 60, b["t0"])
                if p is None or not p["l"] <= b["c"] <= p["h"]:
                    act = None
        elif family == "squeeze_release":
            if None in (g("mid"), g("mid", k - 1), g("ema20"), g("ema20", k - 1), g("atr20"), g("atr20", k - 1)):
                continue
            sq = lambda j: (g("mid", j) + 2 * g("sd", j) < g("ema20", j) + 1.5 * g("atr20", j)  # noqa: E731
                            and g("mid", j) - 2 * g("sd", j) > g("ema20", j) - 1.5 * g("atr20", j))
            if sq(k - 1) and not sq(k):
                act = LONG if b["c"] > g("ema20") else SHORT if b["c"] < g("ema20") else None
            if act and h2 is not None:
                p = _prior(h2, 120, b["t0"] + tf * M1)   # the 2h bar that closed by this bar's end
                e = h2i["ema20"][h2.index(p)] if p else None
                if e is None or p["c"] == e or (act == LONG) != (p["c"] > e):
                    act = None
        else:
            if None in (g("ema100"), g("rsi"), g("rsi", k - 1), g("ema100", k - 1)):
                continue
            long_ = lambda j: bs[j]["c"] > g("ema100", j) and g("rsi", j) < 40  # noqa: E731
            short = lambda j: bs[j]["c"] < g("ema100", j) and g("rsi", j) > 60  # noqa: E731
            if variant.endswith("long") and long_(k) and not long_(k - 1):
                act = LONG
            elif variant.endswith("short") and short(k) and not short(k - 1):
                act = SHORT
        if act:
            out.append({"i": b["e"], "action": act})
    return out


def _donchian(c1, variant, check, n=30):
    """Decided at the close of a 4h bar: its close beyond the high/low of the n strictly previous bars (long, short apart)."""
    bs = _bars(c1, 240, check)
    ind = _ind(bs, check, ema=(200,), atr=(14,), adx=True)
    out = []
    for k in range(n, len(bs)):
        if check:
            check()
        b = bs[k]
        if bs[k - n]["seg"] != b["seg"] or not _next_ok(c1, b["e"]) or None in (ind["atr14"][k], ind["ema200"][k], ind["adx"][k]):
            continue
        d = 0.5 * ind["atr14"][k] if variant == "atr05" else 0.0
        if b["c"] > max(x["h"] for x in bs[k - n:k]) + d:
            act = LONG
        elif b["c"] < min(x["l"] for x in bs[k - n:k]) - d:
            act = SHORT
        else:
            continue
        if (variant == "adx20" and not ind["adx"][k] > 20) or (
                variant == "ema200" and (act == LONG) != (b["c"] > ind["ema200"][k])):
            continue
        out.append({"i": b["e"], "action": act})
    return out


def signals(c1, family, variant, check=None):
    """check: optional no-argument callable invoked once per bar/segment; it may raise to stop a long run."""
    if variant not in GRID[family]["variants"]:
        raise ValueError(f"unknown variant {family}/{variant}")
    return _donchian(c1, variant, check) if family == "donchian_breakout" else _bar_signals(c1, family, variant, check)
