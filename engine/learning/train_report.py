"""Plain-language report of one training run: how the strategy itself did, what the model adds
on trades it never saw, and which patterns show in both the learning and the test period.
The numbers are facts about replayed trades, not advice. A pattern that shows in one period only is probably chance,
which is why every table puts the two periods side by side.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List

import assist

NAMES = {
    "side": "direction (long or short)",
    "raw_score": "breakout score before costs",
    "ret_1_bps": "price move over the last minute, in the trade direction",
    "ret_5_bps": "price move over the last 5 minutes, in the trade direction",
    "ret_15_bps": "price move over the last 15 minutes, in the trade direction",
    "ret_60_bps": "price move over the last hour, in the trade direction",
    "vol_15_bps": "15-minute price volatility",
    "vol_60_bps": "hourly price volatility",
    "relvol_1": "last-minute volume relative to the preceding 15 minutes",
    "relvol_5": "5-minute volume relative to the preceding hour",
    "range_15_bps": "15-minute high-to-low range",
    "close_pos_15": "where the close falls in the 15-minute range (in the trade direction)",
}
KINDS = {"cpi": "CPI release", "jobs": "jobs report", "pce": "PCE release", "fed": "Fed rate decision"}
NAMES.update({f"{k}_{w}_min": f"minutes {'to the next' if w == 'to' else 'since the last'} {name} (up to one day)"
              for k, name in KINDS.items() for w in ("to", "since")})
NAMES.update({
    "hour_utc": "hour of day (UTC)", "weekday": "weekday",
    "buy_5": "buying pressure over the last 5 minutes, in the trade direction",
    "buy_60": "buying pressure over the last hour, in the trade direction",
    "trade_size_5": "average order size over the last 5 minutes relative to the preceding hour",
    "btc_15_bps": "15-minute BTC move, in the trade direction",
    "btc_60_bps": "hourly BTC move, in the trade direction",
    "funding_bps": "funding (positive when your side pays)",
    "oi_1h_pct": "hourly open interest change",
    "oi_24h_pct": "24-hour open interest change",
    "long_short": "long/short account ratio (positive when most accounts are on your side)",
    "spx_1d_pct": "S&P 500 move on the last trading day, in the trade direction",
    "spx_5d_pct": "S&P 500 move over the last 5 trading days, in the trade direction",
    "vix": "VIX on the last trading day",
    "usd_5d_pct": "dollar move over the last 5 trading days, in the trade direction",
    "fear_greed": "daily Crypto Fear & Greed Index (0 = extreme fear, 100 = extreme greed)",
})
SOURCES = {"buying pressure": "buy_5", "BTC": "btc_15_bps", "funding": "funding_bps", "open interest": "oi_1h_pct",
           "long/short": "long_short", "S&P 500": "spx_1d_pct", "VIX": "vix", "US dollar": "usd_5d_pct",
           "Fear & Greed": "fear_greed"}
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
Row = Dict[str, Any]


def _avg(rs: List[Row]) -> float:
    """Average net result per trade in percent (0.0 for an empty group)."""
    return sum(r["net_bps"] for r in rs) / len(rs) / 100 if rs else 0.0


def _stat(rs: List[Row]) -> str:
    if not rs:
        return "no trades"
    return f"{sum(r['y'] for r in rs) / len(rs):4.0%} wins, {_avg(rs):+.2f}% per trade ({len(rs)})"


def _table(title: str, fit: List[Row], test: List[Row], key: Callable[[Row], Any], label: Callable[[Any], str] = str) -> List[str]:
    """One line per group: that group in the learning period next to the same group in the test period."""
    out = [title]
    for g in sorted({key(r) for r in fit + test}):
        out.append(f"  {label(g):<10} fit: {_stat([r for r in fit if key(r) == g]):<40} test: {_stat([r for r in test if key(r) == g])}")
    return out


def _known(rows: List[Row]) -> str:
    """Per downloaded source: the share of trades for which the model really had it. 0% = those files were not read."""
    share = lambda j: sum(len(r["x"]) > j and not math.isnan(r["x"][j]) for r in rows) / max(1, len(rows))  # noqa: E731
    return ", ".join(f"{label} {share(assist.FEATURES.index(f)):.0%}" for label, f in SOURCES.items())


def _features(fit: List[Row], test: List[Row]) -> List[str]:
    """Per model input: the trades with its lowest third of values against those with its highest third."""
    out = []
    for j, name in enumerate(assist.FEATURES):
        if name in ("side", "hour_utc", "weekday"):
            continue   # these have their own tables
        vals = sorted(r["x"][j] for r in fit if len(r["x"]) > j and not math.isnan(r["x"][j]))
        if len(vals) < 30 or vals[len(vals) // 3] == vals[2 * len(vals) // 3]:
            continue
        lo, hi = vals[len(vals) // 3], vals[2 * len(vals) // 3]   # the learning period sets the borders for both
        fl, fh = [r for r in fit if r["x"][j] <= lo], [r for r in fit if r["x"][j] >= hi]
        tl, th = [r for r in test if r["x"][j] <= lo], [r for r in test if r["x"][j] >= hi]
        d_fit, d_test = _avg(fh) - _avg(fl), _avg(th) - _avg(tl)
        holds = "yes" if tl and th and d_fit * d_test > 0 else "no"
        out += [f"  {NAMES.get(name, name)}",
                f"      low   fit: {_stat(fl):<40} test: {_stat(tl)}",
                f"      high  fit: {_stat(fh):<40} test: {_stat(th)}",
                f"      High values performed {'better' if d_fit > 0 else 'worse'} during fitting. Pattern held in the test period: {holds}"]
    return out or ["  too few trades to compare"]


def _announcements(fit: List[Row], test: List[Row]) -> List[str]:
    """The strategy's trades shortly before and after each kind of announcement, against the trades far from any."""
    idx = {k: assist.FEATURES.index(f"{k}_to_min") for k in KINDS}   # the minutes since follow right after
    windows = (("hour before", lambda to, since: to <= 60), ("hour after", lambda to, since: since <= 60),
               ("1 to 6 hours after", lambda to, since: 60 < since <= 360))   # NaN (unknown) is in no window
    pick = lambda rs, j, f: [r for r in rs if len(r["x"]) > j + 1 and f(r["x"][j], r["x"][j + 1])]  # noqa: E731
    out = []
    for k, name in KINDS.items():
        out.append(f"  {name}")
        out += [f"      {label:<17} fit: {_stat(pick(fit, idx[k], f)):<40} test: {_stat(pick(test, idx[k], f))}"
                for label, f in windows]
    far = lambda rs: [r for r in rs if not any(len(r["x"]) > j + 1 and (r["x"][j] <= 360 or r["x"][j + 1] <= 360)  # noqa: E731
                                               for j in idx.values())]
    out.append(f"  no release within 6 hours   fit: {_stat(far(fit)):<40} test: {_stat(far(test))}")
    for label, sign in (("long", 1.0), ("short", -1.0)):
        side = lambda rs: [r for r in rs if r["x"][0] == sign  # noqa: E731
                           and any(len(r["x"]) > j + 1 and r["x"][j + 1] <= 60 for j in idx.values())]
        out.append(f"  {label} in the hour after a release   fit: {_stat(side(fit)):<40} test: {_stat(side(test))}")
    return out


def _model(meta: Dict[str, Any], test: List[Row], p_test: List[float]) -> List[str]:
    if len(test) < 3:
        return ["  too few test trades to assess the model"]
    order = sorted(range(len(test)), key=lambda k: p_test[k])
    n = len(test) // 3
    low, mid, high = ([test[k] for k in ks] for ks in (order[:n], order[n:len(test) - n], order[-n:]))
    held = meta.get("held_out") or {}
    sides = held.get("by_side") or {}
    out = ["  Test trades grouped by the model’s estimated chance of a profitable entry:",
           f"    lowest third    {_stat(low)}", f"    middle third  {_stat(mid)}", f"    highest third    {_stat(high)}",
           f"  AUC (0.50 = chance): overall {held.get('auc')}"
           + "".join(f", within {s.lower()}s {v.get('auc_within_side')}" for s, v in sides.items()),
           f"  The model assigned a probability of 50% or higher to {held.get('share_p_ge_50pct', 0):.0%} of entries. "
           "Assist mode lowers the score of the remaining entries."]
    inside = [v.get("auc_within_side") for v in sides.values() if v.get("auc_within_side") is not None]
    if _avg(high) <= _avg(low):
        out.append("  Verdict: No. The highest-ranked entries performed no better than the lowest on the test period.")
    elif inside and min(inside) < 0.52:
        out.append("  Verdict: Partial. Ranking within a side is barely better than chance. "
                   "The model relies mainly on the stronger side in this period.")
    else:
        out.append("  Verdict: Yes. The model ranks entries within both long and short trades.")
    return out


def build(rule: str, meta: Dict[str, Any], rows: List[Row], test: List[Row], p_test: List[float]) -> str:
    """rows: every replayed signal (train_entry_model.build_dataset); test, p_test: the held-out trades and the
    model's chance for each; meta: the model's .json."""
    split = meta.get("split_ms") or 0
    fit = [r for r in rows if r["decision_ms"] < split]
    day = lambda ms: time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))  # noqa: E731
    utc = lambda r: time.gmtime(r["decision_ms"] / 1000)  # noqa: E731
    gain = meta.get("importance_gain") or {}
    total = sum(gain.values()) or 1.0
    out = [f"LightGBM report for exit rule {rule}, generated at {time.strftime('%Y-%m-%d %H:%M')}",
           f"Source: {meta.get('source', '?')}. Markets: {len(meta.get('markets') or [])}. "
           f"Period: {(meta.get('period') or {}).get('from', '?')} to {(meta.get('period') or {}).get('to', '?')}.",
           f"Replayed entries: {len(rows)}. Fit period through {day(split)}: {len(fit)}. Test period afterward: {len(test)}.",
           "The replay applies the bot’s entry and exit rules, costs and funding.",
           "", "1. STRATEGY WITHOUT THE MODEL",
           f"  fit period   {_stat(fit)}", f"  test period  {_stat(test)}",
           *_table("  By direction:", fit, test, lambda r: r["x"][0], lambda g: "long" if g > 0 else "short"),
           "", "2. MODEL PERFORMANCE ON HELD-OUT TRADES", *_model(meta, test, p_test),
           "", "3. FEATURE IMPORTANCE",
           *([f"  {g / total:4.0%}  {NAMES.get(f, f)}" for f, g in sorted(gain.items(), key=lambda kv: -kv[1])] or ["  unknown"]),
           f"  Share of trades where each downloaded input was available: {_known(rows)}",
           "  A value of 0% means the files were missing or unreadable.",
           *(["  Hidden from the model, because the bot does not have them live: buy pressure, S&P 500, VIX, dollar and "
              "Fear & Greed. Section 4 still shows them, but the model did not learn from them."]
             if meta.get("hidden_inputs") else []),
           "", "4. VERBANDEN PER GEGEVEN (lowest third tegen highest third van de waarden)", *_features(fit, test),
           "", "5. TIME BEFORE AND AFTER RELEASES",
           *_announcements(fit, test),
           "", "6. BY MARKET, YEAR, HOUR AND WEEKDAY",
           *_table("  By market:", fit, test, lambda r: r["inst_id"]),
           *_table("  By year:", fit, test, lambda r: utc(r).tm_year),
           *_table("  By hour (UTC):", fit, test, lambda r: utc(r).tm_hour,
                   lambda g: f"{g:02d}:00"),
           *_table("  Per weekday:", fit, test, lambda r: utc(r).tm_wday, lambda g: WEEKDAYS[g]),
           "", "NOTES",
           "  - The replay uses next-candle entries and fixed costs.",
           "  - A pattern must point in the same direction in the fit and test periods.",
           "  - When many groups are compared, some differences can occur by chance.",
           "  - This is not investment advice."]
    return "\n".join(out) + "\n"
