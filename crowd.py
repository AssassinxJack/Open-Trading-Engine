"""Log market context beside entry signals without delaying or affecting orders.

Crowd and open interest come from Binance and Coinalyze. The S&P 500 uses the OKX mark price,
and M2 uses the latest available Federal Reserve release. Coinalyze is skipped without a local
coinalyze_key.txt file. Each symbol counts toward Coinalyze's request limit.
"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
OI_URL = "https://api.coinalyze.net/v1"
KEY_FILE = Path(__file__).resolve().parent / "coinalyze_key.txt"
VENUES = ("A", "6", "H", "3")   # Coinalyze's codes for Binance, Bybit, Hyperliquid, OKX
_markets: Optional[List[Dict[str, Any]]] = None   # Coinalyze's stable-margined perpetuals, read once per run
SPX_URL = "https://eea.okx.com/api/v5/market/mark-price-candles"   # public; the mark price moves without trades too
SPX_ID = "US500-USD_UM_XPERP-311107"   # shortcut: OKX's name for it today; if OKX renames it this becomes "unavailable"
_m2_read = 0.0   # when M2 was last looked up


def lookup(inst_id: str, get: Callable[..., Any] = requests.get) -> Optional[Dict[str, float]]:
    """Binance's latest 5-minute row for the coin of an OKX instrument, or None when Binance does not list it."""
    from live_inputs import symbol   # The contract multiplier cancels out in the ratio.
    rows = get(URL, params={"symbol": symbol(inst_id), "period": "5m", "limit": 1}, timeout=4).json()
    if not isinstance(rows, list) or not rows:
        return None
    r = rows[-1]
    return {"ratio": float(r["longShortRatio"]), "long_pct": round(float(r["longAccount"]) * 100, 1),
            "data_ms": int(r["timestamp"])}


def _symbols(base: str, key: str, get: Callable[..., Any]) -> List[str]:
    """The coin's perpetual on each of VENUES (USDT-quoted when there is a choice), in Coinalyze's spelling."""
    global _markets
    if _markets is None:
        rows = get(OI_URL + "/future-markets", headers={"api_key": key}, timeout=10).json()
        if not isinstance(rows, list):
            raise RuntimeError(str(rows)[:120])
        _markets = [m for m in rows if m.get("is_perpetual") and m.get("margined") == "STABLE"]
    out = []
    for venue in VENUES:
        own = sorted((m for m in _markets if m.get("exchange") == venue and m.get("base_asset") == base),
                     key=lambda m: m.get("quote_asset") != "USDT")
        out += [own[0]["symbol"]] if own else []
    return out


def open_interest(inst_id: str, key: str, get: Callable[..., Any] = requests.get,
                  now: Optional[float] = None) -> Optional[Dict[str, float]]:
    """Open interest in USD summed over VENUES and its change over 1 and 24 hours, or None when no venue lists the
    coin. A venue whose figures are stale or do not reach back a day is left out of all three sums."""
    symbols = _symbols(inst_id.split("-")[0], key, get)
    if not symbols:
        return None
    now = int(now or time.time())
    rows = get(OI_URL + "/open-interest-history", headers={"api_key": key}, timeout=6,
               params={"symbols": ",".join(symbols), "interval": "5min", "from": now - 25 * 3600, "to": now,
                       "convert_to_usd": "true"}).json()
    if not isinstance(rows, list):   # e.g. {"message": "Too Many Requests ..."}
        raise RuntimeError(str(rows)[:120])
    total, venues = [0.0, 0.0, 0.0], 0
    for r in rows:
        h = r.get("history") or []
        if not h or now - h[-1]["t"] > 900:
            continue
        back = [next((p["c"] for p in reversed(h) if p["t"] <= h[-1]["t"] - s), None) for s in (0, 3600, 86_400)]
        if None in back or min(back) <= 0:
            continue
        total, venues = [a + b for a, b in zip(total, back)], venues + 1
    if not venues:
        return None
    return {"oi_usd": round(total[0]), "oi_1h_pct": round((total[0] / total[1] - 1) * 100, 2),
            "oi_24h_pct": round((total[0] / total[2] - 1) * 100, 2), "venues": venues}


def sp500(get: Callable[..., Any] = requests.get) -> Dict[str, float]:
    """The S&P 500 now and its change over the last 15 and 60 minutes, from one-minute prices (newest first)."""
    rows = get(SPX_URL, params={"instId": SPX_ID, "bar": "1m", "limit": 61}, timeout=4).json()
    rows = rows.get("data") if isinstance(rows, dict) else None
    if not rows or len(rows) < 61:
        raise RuntimeError("no S&P 500 prices from OKX")
    now, m15, h1 = (float(rows[i][4]) for i in (0, 15, 60))
    return {"spx": now, "spx_15m_pct": round((now / m15 - 1) * 100, 3), "spx_1h_pct": round((now / h1 - 1) * 100, 3)}


def m2(now: Optional[float] = None, *, data: Optional[Path] = None) -> Dict[str, Any]:
    """Report the latest eligible Board H.6 level and changes within the same vintage."""
    from tools import extra_inputs as xi
    from tools.paths import BOT

    if now is None:
        now = time.time()
    data = BOT / "data" if data is None else data
    got = xi._m2_at(xi.us_m2_series(xi.us_m2_archive(data / "m2")), int(now * 1000))
    if got is None:
        raise LookupError("no fresh eligible Board H.6 M2 vintage")
    values, latest = got
    year, month = divmod(latest, 12)
    out = {"month": f"{year:04d}-{month + 1:02d}", "m2_usd_bn": values[latest]}
    for months in (1, 3, 12):
        out[f"m2_{months}m_pct"] = round((values[latest] / values[latest - months] - 1) * 100, 2)
    return out


def _key() -> str:
    try:
        return KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _quietly(logger: Any, event: str, signal_id: str, inst_id: str, step: Callable[[], None]) -> None:
    """Run one observation; whatever goes wrong becomes a log line and never reaches the caller."""
    try:
        step()
    except Exception as e:  # noqa: BLE001  an observation must never hurt the bot
        try:
            logger.log("ANALYST", event, ref=signal_id, inst_id=inst_id, error=f"{type(e).__name__}: {e}"[:200])
        except Exception:  # noqa: BLE001
            pass


def observe(logger: Any, signal_id: str, inst_id: str, action: str, get: Callable[..., Any] = requests.get) -> None:
    """Log the crowd and the open interest next to one signal."""
    def crowd() -> None:
        c = lookup(inst_id, get)
        if c is None or c["ratio"] <= 0:
            raise LookupError("Binance does not list this coin")
        with_trade = (c["ratio"] > 1) == (action == "LONG")
        logger.log("ANALYST", "crowd_observed", ref=signal_id, inst_id=inst_id, action=action, **c,
                   # the same number the model gets (assist "long_short"): above 0 = most accounts on this side
                   long_short=round(math.log(c["ratio"]) * (1 if action == "LONG" else -1), 4), with_trade=with_trade,
                   message=(f"{c['long_pct']:.0f}% of Binance accounts long: the crowd is "
                            f"{'with' if with_trade else 'against'} this {action} (observation only)"))

    def interest() -> None:
        o = open_interest(inst_id, key, get)
        if o is None:
            raise LookupError("no fresh open interest for this coin on Coinalyze")
        logger.log("ANALYST", "oi_observed", ref=signal_id, inst_id=inst_id, action=action, **o,
                   message=(f"open interest ${o['oi_usd'] / 1e6:,.0f}m on {o['venues']} exchanges: {o['oi_1h_pct']:+.1f}% "
                            f"in 1h, {o['oi_24h_pct']:+.1f}% in 24h, at this {action} (observation only)"))

    def money() -> None:
        f = m2()
        logger.log("ANALYST", "m2_observed", ref=signal_id, **f,
                   message=(f"US M2 ${f['m2_usd_bn']:,.0f}bn ({f['month']}): {f['m2_1m_pct']:+.1f}% in 1 month, "
                            f"{f['m2_3m_pct']:+.1f}% in 3 months, {f['m2_12m_pct']:+.1f}% in 12 months (observation only)"))

    def stocks() -> None:
        f = sp500(get)
        up = f["spx_15m_pct"] > 0
        side = "flat" if not f["spx_15m_pct"] else "with" if up == (action == "LONG") else "against"
        logger.log("ANALYST", "spx_observed", ref=signal_id, inst_id=inst_id, action=action, **f,
                   with_trade=None if side == "flat" else side == "with",
                   message=(f"S&P 500 {f['spx']:,.1f}: {f['spx_15m_pct']:+.2f}% in 15 min, {f['spx_1h_pct']:+.2f}% in 1 hour: "
                            f"{side}{'' if side == 'flat' else ' this ' + action} (observation only)"))

    _quietly(logger, "crowd_unavailable", signal_id, inst_id, crowd)
    key = _key()
    if key:
        _quietly(logger, "oi_unavailable", signal_id, inst_id, interest)
    _quietly(logger, "spx_unavailable", signal_id, inst_id, stocks)
    global _m2_read
    if time.time() - _m2_read > 86_400:   # a failed lookup also waits a day: the figure can always be read back later
        _m2_read = time.time()
        _quietly(logger, "m2_unavailable", signal_id, inst_id, money)


def watch(logger: Any, signal_id: str, inst_id: str, action: str) -> None:
    threading.Thread(target=observe, args=(logger, signal_id, inst_id, action), name="crowd", daemon=True).start()
