"""Model assist for the desk's entry candidates, set per environment in settings.json "models".

  LightGBM   chance that a long/short setup the strategy already proposed ends profitable after fees, spread,
             slippage and funding. Trained by tools/train_entry_model.py on the desk's own entry and exit rules,
             replayed on earlier OKX candles.
  TimesFM    TimesFM 3.0 forecast of the next candle's close, on the candle size of the exit rule (1m / 5m / 15m /
             1H; vast: 15m; auto: each size it can choose, and per trade the one Risk will pick). Refreshed once
             per completed candle in a background thread, cached per OKX instrument and candle size, this
             environment only.

Each model is "off", "observe" (computed, shown and logged, never changes a decision) or "assist" (its contribution,
capped at max_influence, is added to the candidate's score). Models only adjust candidates the strategy already
proposed: they can drop or re-rank one, never create one. Filter, cost checks, Risk, sizing and stops still decide.
A missing, stale or failed model result counts as zero: the base decision stands and the reason is logged.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time
from pathlib import Path

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from state import atomic_write
from typing import Any, Dict, List, Optional

import announcements
from engine.market.input_registry import as_is_names, names as registry_names, signed_names
from risk import atr_from_candles, choose_auto

def hf_home(root: Path, env: Any = os.environ) -> None:
    """Hugging Face's cache for TimesFM in models/hf-cache,
    before any of its packages load, but only once Setup has put it there: until then the old place stays, so a bot
    started before the next Setup never downloads it again. A value set already (Setup sets the same) is kept."""
    folder = Path(root) / "models" / "hf-cache"
    if folder.is_dir():
        env.setdefault("HF_HOME", str(folder))


hf_home(ROOT)
MODES = ("off", "observe", "assist")
MODELS = ("lightgbm", "timesfm")
M1, M15 = 60_000, 900_000
BAR_MS = {"1m": M1, "5m": 300_000, "15m": M15, "1H": 3_600_000}   # OKX candle sizes the exit rules use
HISTORY = 61       # confirmed 1m candles the LightGBM features need, ending at the decision candle
FEATURES = ("side", "raw_score", "ret_1_bps", "ret_5_bps", "ret_15_bps", "ret_60_bps", "vol_15_bps", "vol_60_bps",
            "relvol_1", "relvol_5", "range_15_bps", "close_pos_15",
            # minutes to and since each kind of US announcement (announcements.around). New inputs go at the END:
            # a model trained before they existed keeps working on the first ones it knows (for_model).
            *(f"{k}_{w}_min" for k in announcements.KINDS for w in ("to", "since")),
            "hour_utc", "weekday",
            # from Binance candles (taker buy volume and number of trades); OKX candles have neither, so the bot
            # reads Binance's for them (live_inputs.py, B55)
            "buy_5", "buy_60", "trade_size_5")
# Match the training inputs from Binance, FRED and Alternative.me using their public availability times.
LIVE_EXTRA = ("btc_15_bps", "btc_60_bps", "funding_bps", "oi_1h_pct", "oi_24h_pct", "long_short")
EXTRA = (*LIVE_EXTRA, *registry_names("macro"))
SIGNED = ("btc_15_bps", "btc_60_bps", "funding_bps", "long_short", *signed_names("macro"))
FEATURES += EXTRA
NOT_LIVE: tuple = ()   # Inputs to hide from training if unavailable in Live.
# The inputs of the model over all strategies (tools/train_all_strategies.py), in order: FEATURES, BTC's move over 4
# and 24 hours in the trade's direction (percent), the strategy's number, and TimesFM's forecast of the next 15-minute
# close (towards the trade, in bps of the reference price) with the half-width of its range, and BTC's move over 30
# days in the trade's direction (B25, percent; live_inputs.py reads it as the rule test does), then four of the rule
# test's columns that Live reads at the decision as the table has them: the Coinbase premium and the order book
# within 0.2% in the trade's direction, stablecoin supply over 7 days and Bybit's long share as they are. B271 reads
# premium_bps, dvol and book_imb_1 live for the signal row only. They stay off this list until a round proves them.
# the US rates (FRED's 2- and 10-year yields and Fed funds, in percent) and the 10-year minus the 2-year,
# each from 22:00 UTC on the Fed's next working day (tools/extra_inputs.published), in training and in Live.
# New ones go at the END.
RATES = ("us_2y", "us_10y", "fed_funds", "us_10y_minus_2y")
# the strongest daily signals of the situation map that Live can read at the decision, each with its publish rule
# (tools/extra_inputs: ETF flows B107, Coin Metrics B110): the flows in the trade's direction as the
# rule test writes them, BTC's active addresses as they are. Live and Demo read them from the same day files
# (live_inputs.py, market=True); a file missing or stale gives NaN.
MARKET = registry_names("market")
MARKET_AS_IS = as_is_names("market")
TAIL = registry_names("tail")
TAIL_AS_IS = as_is_names("tail")
ONE_MODEL_INPUTS = (*FEATURES, "btc_4h_pct", "btc_24h_pct", "strategy", "tfm_15m_bps", "tfm_15m_width_bps", "btc_30d_pct",
                    "cb_premium_bps", "book_imb_02", "stable_7d_pct", "by_long", *RATES, *MARKET, *TAIL)
RETIRED_INPUTS = ("cq_btc_exch_out_share", "cq_eth_exch_out_share")   # legacy model metadata only
MIN_CONTEXT = 64   # completed candles TimesFM needs at least


class ModelUnavailable(Exception):
    """A model result that cannot be used; the message is shown on the dashboard."""


def models_cfg(settings: Dict[str, Any]) -> Dict[str, Any]:
    from config import DEFAULTS
    return {**DEFAULTS["models"], **(settings.get("models") or {})}


def modes_for(settings: Dict[str, Any], env: str) -> Dict[str, str]:
    """This environment's mode per model. Anything unknown counts as observe, which never changes a decision.
    on Live the owner's switch on the Live page (live_mode) wins over settings."""
    m = models_cfg(settings).get(env) or {}
    out = {}
    for k in MODELS:
        v = str(m.get(k, "observe")).strip().lower()
        out[k] = v if v in MODES else "observe"
        if env == "live" and live_mode(k):
            out[k] = live_mode(k)
    return out


# the owner's switches on the Live page (state/live_switches.json: the dashboard writes it, the bot reads it at
# every decision) and the bot's own guard (state/live_guard.json: the bot writes it). A model in assist whose last
# GUARD_MIN or more assist trades averaged below GUARD_MEAN_PCT, or on a day the daily loss limit was hit, counts as
# observe from then on, until the owner switches it on again.
SWITCHED = ("lightgbm", "timesfm", "one_model")
# B75: only the one model may veto. The breakout model is unsuitable for accel entries.
ASSISTABLE = ("one_model",)
GUARD_MIN, GUARD_MEAN_PCT = 20, -0.2
_files: Dict[str, Any] = {}


def switches_path(root: Optional[Path] = None) -> Path:
    return Path(root or ROOT) / "state" / "live_switches.json"


def model_version(path: Path) -> Optional[str]:
    """a model file's version, the first 12 hex digits of its sha256; None when it cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return None


def version_approved(name: Optional[str], version: Optional[str], root: Optional[Path] = None) -> bool:
    """whether the owner approved this version of the one model (state/live_switches.json, written by the
    dashboard when he approves the champion in place on the Live page). A new champion's veto waits for it."""
    sw = (read_small(switches_path(root)).get("models") or {}).get("one_model") or {}
    return bool(name and version) and (sw.get("approved") or {}).get(name) == version


def guard_path(root: Optional[Path] = None) -> Path:
    return Path(root or ROOT) / "state" / "live_guard.json"


def read_small(p: Path) -> Dict[str, Any]:
    """A small JSON file, read again only when it changed (the bot asks at every decision); {} when missing."""
    try:
        st = p.stat()
    except OSError:
        return {}
    kept = _files.get(str(p))
    if kept and kept[0] == (st.st_size, st.st_mtime_ns):
        return kept[1]
    try:
        got = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):   # half written: the last good one
        return kept[1] if kept else {}
    got = got if isinstance(got, dict) else {}
    _files[str(p)] = ((st.st_size, st.st_mtime_ns), got)
    return got


def live_mode(model: str, root: Optional[Path] = None) -> Optional[str]:
    """The old Live model switches are retired. Live uses the model selected when it starts."""
    return None


GUARDED = (*SWITCHED, "smart_filter")   # the smart filter has the same guard as a model in assist


def _switched_on(name: str, root: Optional[Path] = None) -> Optional[int]:
    """Since when this guarded switch is on (ms). B287: the switches are retired (live_mode): always None, so a saved
    assist or smart filter "on" never acts and the guard has nothing to book."""
    return None


def _stopped(name: str, since: int, root: Optional[Path] = None) -> bool:
    """Whether the guard stopped this switch after it was turned on."""
    off = (read_small(guard_path(root)).get("off") or {}).get(name) or {}
    return bool(off) and int(off.get("at_ms") or 0) >= since


def smart_filter_since(root: Optional[Path] = None) -> Optional[int]:
    """since when the owner's smart filter for Live is on (ms), or None while it is off or its guard stopped it."""
    since = _switched_on("smart_filter", root)
    return None if since is None or _stopped("smart_filter", since, root) else since


def smart_filter(strategy: str, side: str, extra: Dict[str, Any], root: Optional[Path] = None) -> tuple:
    """(takes it, why) for a Live signal, the paper lab's smart account's rule (experience.smart_takes) fed by the
    shared store (data/experience/learn.json, B67): it takes while the signal's situation (strategy, side, Binance's
    crowd and book at the signal, experience.situation_key) is still learning (fewer than 20 trades), after that only
    where those trades averaged a profit. No store yet: every situation is still learning, so nothing is left out."""
    from tools import experience
    key = experience.situation_key(strategy, side.lower(), extra.get("long_short"), extra.get("book_imb_02"))
    return experience.smart_takes(read_small(Path(root or ROOT) / "data" / "experience" / "learn.json"), key)


def _guard_write(g: Dict[str, Any], root: Optional[Path]) -> None:
    from state import atomic_write
    atomic_write(guard_path(root), json.dumps(g, indent=1))


def guard_open(inst_id: str, at_ms: int, models: List[str], notional: float, root: Optional[Path] = None) -> None:
    """Live entered this market with these models in assist; its result is booked when it closes."""
    g = dict(read_small(guard_path(root)))
    g["open"] = {**(g.get("open") or {}), inst_id: {"opened_ms": at_ms, "models": models, "notional": notional}}
    _guard_write(g, root)


def guard_settle(rows: List[Dict[str, Any]], now_ms: int, root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """books each closed Live trade (trade_history rows) to the models that were in assist at its entry, and
    turns a model back to observe when its assist trades since it was switched on reached GUARD_MIN with a mean below
    GUARD_MEAN_PCT. Returns what it turned back: [{model, why}]."""
    g = dict(read_small(guard_path(root)))
    open_, results, off = dict(g.get("open") or {}), dict(g.get("results") or {}), dict(g.get("off") or {})
    changed = False
    for r in rows:
        o = open_.get(r.get("inst_id"))
        if not o or not r.get("fully_closed") or r.get("net") is None or not o.get("notional") \
                or abs(int(r.get("open_ms") or 0) - int(o["opened_ms"])) > 300_000:
            continue
        pct = round(float(r["net"]) / float(o["notional"]) * 100, 4)
        for m in o["models"]:
            results[m] = (results.get(m) or [])[-499:] + [[int(r.get("close_ms") or now_ms), pct]]
        del open_[r["inst_id"]]
        changed = True
    turned = []
    for m in GUARDED:   # the smart filter too
        since = _switched_on(m, root)
        if since is None or int((off.get(m) or {}).get("at_ms") or -1) >= since:
            continue
        mine = [p for t, p in results.get(m) or [] if t >= since]
        if len(mine) >= GUARD_MIN and statistics.mean(mine) < GUARD_MEAN_PCT:
            why = f"{len(mine)} assist trades averaged {statistics.mean(mine):+.2f}% (limit {GUARD_MEAN_PCT}%)"
            off[m], changed = {"at_ms": now_ms, "why": why}, True
            turned.append({"model": m, "why": why})
    if changed:
        _guard_write({**g, "open": open_, "results": results, "off": off}, root)
    return turned


def guard_stop_all(why: str, now_ms: int, root: Optional[Path] = None) -> List[str]:
    """every model in assist back to observe (the daily loss limit was hit). Returns the models it turned."""
    g = dict(read_small(guard_path(root)))
    off = dict(g.get("off") or {})
    turned = [m for m in SWITCHED if live_mode(m, root) == "assist"] + (["smart_filter"] if smart_filter_since(root) is not None else [])
    for m in turned:
        off[m] = {"at_ms": now_ms, "why": why}
    if turned:
        _guard_write({**g, "off": off}, root)
    return turned


def max_influence(settings: Dict[str, Any], model: str) -> float:
    return abs(float((models_cfg(settings).get(model) or {}).get("max_influence", 0.0)))


def forecast_bars(settings: Dict[str, Any]) -> List[str]:
    """TimesFM looks one candle ahead on the exit rule's candle size; vast has none: 15m; auto: each it can pick."""
    risk = settings.get("risk") or {}
    if str(risk.get("stop_mode", "pct")).lower() != "atr":
        return ["15m"]
    if risk.get("atr_bar") == "auto":
        return [r["atr_bar"] for r in risk.get("auto_rules") or () if r.get("atr_bar") in BAR_MS] or ["15m"]
    return [risk["atr_bar"]] if risk.get("atr_bar") in BAR_MS else ["15m"]


def trade_bar(hub, settings: Dict[str, Any], inst_id: str, ref_px: Optional[float]) -> str:
    """The candle size this trade's exit rule will use. auto: chosen as Risk will after the fill (risk.choose_auto),
    from the ATRs of the candles TimesFM read; no ATR yet: the first size auto tries."""
    bars, risk = forecast_bars(settings), settings.get("risk") or {}
    if risk.get("atr_bar") != "auto" or hub is None or not ref_px:
        return bars[0]

    def atr(bar: str) -> Optional[float]:
        try:
            return (hub.forecast(inst_id, bar) or {}).get("atr")
        except ModelUnavailable:
            return None
    rule, _ = choose_auto(float(ref_px), risk, atr)
    return (rule or {}).get("atr_bar") or bars[0]


# ---------------------------------------------------------------- LightGBM features (bot and training share these)
def pstdev(xs: List[float]) -> float:
    """statistics.pstdev of floats, the same float: its exact fractions as whole numbers over one power of two."""
    try:
        pairs = [x.as_integer_ratio() for x in xs]
        over = max(den for _, den in pairs)
        ints = [num * (over // den) for num, den in pairs]
        n, total = len(ints), sum(ints)
        return statistics._float_sqrt_of_frac(n * sum(i * i for i in ints) - total * total, (n * over) ** 2)
    except (AttributeError, OverflowError, ValueError):   # not finite, or another Python: as before
        return statistics.pstdev(xs)


def features(c1: List[Dict[str, Any]], side: str, raw_score: float,
             extra: Optional[Dict[str, float]] = None) -> Optional[List[float]]:
    """From the last HISTORY confirmed, contiguous 1m candles (oldest first), ending at the decision candle.
    Directional values are signed so that positive means 'in the trade's direction'. None if history is short.
    extra: the EXTRA values by name, unsigned (tools/extra_inputs.lookup); a missing one is NaN (unknown). For candles
    without taker volume and trade count (OKX's) it may hold buy_5, buy_60 and trade_size_5 (live_inputs.flow)."""
    w = c1[-HISTORY:]
    if len(w) < HISTORY or w[-1]["ts"] - w[0]["ts"] != (HISTORY - 1) * M1:
        return None
    c = [float(b["c"]) for b in w]
    if min(c) <= 0:
        return None
    d = 1.0 if side == "LONG" else -1.0
    r = [math.log(c[j] / c[j - 1]) * 1e4 for j in range(1, len(c))]
    v = [float(b.get("vol") or 0.0) for b in w]
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    base1, base5 = mean(v[-16:-1]), mean(v[:-5])
    hi, lo = max(b["h"] for b in w[-15:]), min(b["l"] for b in w[-15:])
    pos = (c[-1] - lo) / (hi - lo) if hi > lo else 0.5
    nan = float("nan")
    when = time.gmtime((w[-1]["ts"] + M1) / 1000)   # the moment of the decision: the candle's close
    tb, n = [b.get("tb") for b in w], [b.get("n") for b in w]   # taker buy volume, number of trades
    known = None not in tb and None not in n
    buy = lambda k: d * (sum(tb[-k:]) / sum(v[-k:]) - 0.5) if known and sum(v[-k:]) > 0 else nan  # noqa: E731
    size = lambda k: sum(v[-k:]) / sum(n[-k:]) if known and sum(n[-k:]) > 0 else nan  # noqa: E731
    ex = extra or {}
    if known:   # Binance's candles (training): who pushed harder (above 0: with the trade), and big orders
        trade_flow = (buy(5), buy(HISTORY), size(5) / size(HISTORY) if size(HISTORY) > 0 else nan)
    else:       # OKX's candles (the bot): Binance's numbers, read beside them
        trade_flow = (d * float(ex.get("buy_5", nan)), d * float(ex.get("buy_60", nan)),
                      float(ex.get("trade_size_5", nan)))
    return [d, float(raw_score), *(d * (c[-1] / c[-1 - k] - 1) * 1e4 for k in (1, 5, 15, 60)),
            pstdev(r[-15:]), pstdev(r),
            v[-1] / base1 if base1 > 0 else nan, mean(v[-5:]) / base5 if base5 > 0 else nan,
            (hi - lo) / c[-1] * 1e4, pos if d > 0 else 1 - pos,
            *announcements.around(w[-1]["ts"] + M1),
            float(when.tm_hour), float(when.tm_wday),
            *trade_flow,
            *((d if k in SIGNED else 1.0) * float(ex.get(k, nan)) for k in EXTRA)]


def one_model_vector(candles: List[Dict[str, Any]], side: str, raw_score: float, extra: Dict[str, float],
                     forecast: Optional[Dict[str, Any]] = None) -> Optional[List[float]]:
    """ONE_MODEL_INPUTS for one candidate, as tools/train_all_strategies.py reads them from the rule test's table.
    The strategy's place holds NaN: the hub fills in the number the loaded model gave that strategy.
    forecast: TimesFM's current 15-minute forecast for this market, or None (unknown)."""
    f = features(candles, side, raw_score, extra)
    if f is None:
        return None
    d, nan = (1.0 if side == "LONG" else -1.0), float("nan")
    return [*f, d * float(extra.get("btc_4h_pct", nan)), d * float(extra.get("btc_24h_pct", nan)), nan,
            *forecast_inputs(d, float(candles[-1]["c"]), forecast), d * float(extra.get("btc_30d_pct", nan)),
            *(d * float(extra.get(k, nan)) for k in ("cb_premium_bps", "book_imb_02")),   # signed as rule_test
            *(float(extra.get(k, nan)) for k in ("stable_7d_pct", "by_long", *RATES)),   # as they are
            *((1.0 if k in MARKET_AS_IS else d) * float(extra.get(k, nan)) for k in MARKET),
            *((1.0 if k in TAIL_AS_IS else d) * float(extra.get(k, nan)) for k in TAIL)]


def forecast_inputs(d: float, ref_px: float, forecast: Optional[Dict[str, Any]]) -> tuple:
    """(tfm_15m_bps, tfm_15m_width_bps): TimesFM's forecast of the running 15-minute candle's close towards the trade
    (d: +1 long, -1 short) in bps of the reference price, and half the width of its range. Unknown: NaN.
    The bot and tools/add_timesfm.py both use this, so the model gets the same numbers live as in its table."""
    if not forecast or not ref_px or ref_px <= 0:
        return float("nan"), float("nan")
    return d * (forecast["close"] / ref_px - 1) * 1e4, (forecast["hi"] - forecast["lo"]) / 2 / ref_px * 1e4


REASONS = 3   # the inputs named per answer of the one model


def top_reasons(booster: Any, feats: List[float], k: int = REASONS) -> List[Dict[str, Any]]:
    """the k inputs that moved the one model's answer most, from LightGBM's own SHAP values (pred_contrib, no
    other software): [{"input", "bps"}], biggest first. bps: how far that input moved the expectation away from the
    model's average answer; all of them together with that average make the answer."""
    import numpy as np
    x = for_model(booster, feats)
    c = booster.predict(np.asarray([x], dtype=float), pred_contrib=True)[0][:-1]   # the last one is the average
    order = sorted(range(min(len(c), len(ONE_MODEL_INPUTS))), key=lambda j: -abs(float(c[j])))[:k]
    return [{"input": ONE_MODEL_INPUTS[j], "bps": round(float(c[j]), 2)} for j in order if c[j]]


def for_model(booster: Any, feats: List[float]) -> List[float]:
    """Keep the original shape of a frozen model. Retired slots always receive missing values."""
    n = getattr(booster, "num_feature", None)
    if not callable(n):
        return feats
    size = n()
    if len(feats) == len(ONE_MODEL_INPUTS) and len(feats) < size <= len(feats) + len(RETIRED_INPUTS):
        return feats + [float("nan")] * (size - len(feats))
    return feats[:size]


def one_model_inputs_match(features) -> bool:
    supported = (*ONE_MODEL_INPUTS, *RETIRED_INPUTS)
    return bool(features) and tuple(features) == supported[:len(features)]


def to_15m(c1: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Completed 15m candles, each built from exactly 15 confirmed, contiguous 1m candles."""
    groups: Dict[int, List[Dict[str, Any]]] = {}
    for b in c1:
        if str(b.get("confirm", "1")) == "1":
            groups.setdefault(b["ts"] // M15 * M15, []).append(b)
    return [{"ts": k, "o": g[0]["o"], "h": max(b["h"] for b in g), "l": min(b["l"] for b in g), "c": g[-1]["c"]}
            for k, g in sorted(groups.items()) if [b["ts"] for b in g] == [k + j * M1 for j in range(15)]]


def contiguous_tail(bars: List[Dict[str, Any]], step: int, n: int) -> List[Dict[str, Any]]:
    """The last bars without a gap, at most n."""
    out = bars[-1:]
    for b in reversed(bars[:-1]):
        if len(out) >= n or out[0]["ts"] - b["ts"] != step:
            break
        out.insert(0, b)
    return out


# ---------------------------------------------------------------- contributions and the decision
def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def lightgbm_part(p: float, cap: float) -> float:
    """50% chance of profit is neutral; 25% or less gives the full negative weight, 75% or more the full positive."""
    return cap * _clamp((p - 0.5) / 0.25)


def timesfm_part(side: str, ref_px: float, fc: Dict[str, Any], cap: float) -> float:
    """Forecast move in the trade's direction, in half-widths of the 80% range: a forecast inside its own noise
    moves the score little, a confident one up to the cap."""
    d = 1 if side == "LONG" else -1
    half = (fc["hi"] - fc["lo"]) / 2 / ref_px
    return cap * _clamp(d * (fc["close"] / ref_px - 1) / half) if half > 0 else 0.0


def _lightgbm(hub, inst_id, candles, side, raw_score, cap):
    if hub is None:
        raise ModelUnavailable("models not started yet")
    extra: Dict[str, float] = {}
    try:   # what the hub already read for this coin (LIVE_EXTRA); none or a failure: unknown, the model still answers
        extra = hub.extra(inst_id, candles[-1]["ts"] + M1) if candles and hasattr(hub, "extra") else {}
    except Exception:  # noqa: BLE001
        pass
    f = features(candles, side, raw_score, extra)
    if f is None:
        raise ModelUnavailable(f"too few contiguous 1m candles (needed: {HISTORY})")
    p = hub.lightgbm_p(f)
    if not 0.0 <= p <= 1.0:
        raise ModelUnavailable(f"invalid result {p}")
    # the inputs are logged with the answer, unsigned, so that a later training can learn from Live's own signals
    used = {k: round(v, 4) for k, v in extra.items() if k in LIVE_EXTRA}
    return {"p": round(p, 4), **({"inputs": used} if used else {})}, lightgbm_part(p, cap)


def _timesfm(hub, inst_id, side, ref_px, now_ms, cap, bar):
    if hub is None:
        raise ModelUnavailable("models not started yet")
    fc = hub.forecast(inst_id, bar)
    if fc is None:
        raise ModelUnavailable(f"no {bar} forecast for this market yet")
    if fc.get("error"):
        raise ModelUnavailable(fc["error"])
    if now_ms >= fc["target_ms"]:
        raise ModelUnavailable("forecast outdated: the target time has passed")
    if not ref_px:
        raise ModelUnavailable("no current price")
    info = {k: fc[k] for k in ("close", "lo", "hi", "target_ms", "made_ms")}
    info.update(age_s=round((now_ms - fc["made_ms"]) / 1000), bar=bar)
    return info, timesfm_part(side, ref_px, fc, cap)


def evaluate(hub, settings: Dict[str, Any], env: str, inst_id: str, side: str, base_score: float,
             raw_score: float, min_score: float, candles: List[Dict[str, Any]], now_ms: int,
             strategy: str = "breakout") -> Dict[str, Any]:
    """Both models on one candidate. candles: confirmed 1m candles, oldest first, ending at the decision candle
    (its close is the reference price). Returns the record the desk logs; "decision" is enter or skip.
    strategy: which strategy proposed it, for the model over all strategies. That model only watches: what it
    expects is logged under "one_model" and is never part of the score or the decision."""
    modes = modes_for(settings, env)
    ref_px = candles[-1]["c"] if candles else None
    final = float(base_score)
    rec: Dict[str, Any] = {"inst_id": inst_id, "action": side, "env": env, "base_score": round(float(base_score), 4),
                           "min_score": min_score, "ref_px": ref_px}
    for name in MODELS:
        mode = modes[name]
        if mode == "off":
            rec[name] = {"mode": "off"}
            continue
        cap = max_influence(settings, name)
        try:
            info, part = (_lightgbm(hub, inst_id, candles, side, raw_score, cap) if name == "lightgbm"
                          else _timesfm(hub, inst_id, side, ref_px, now_ms, cap,
                                        trade_bar(hub, settings, inst_id, ref_px)))
            problem = None
        except ModelUnavailable as e:
            info, part, problem = {}, 0.0, str(e)
        except Exception as e:  # noqa: BLE001  a model bug never blocks the base decision
            info, part, problem = {}, 0.0, f"error: {type(e).__name__}: {e}"
        applied = mode == "assist" and problem is None
        if applied:
            final += part
        rec[name] = {"mode": mode, **info, "contribution": round(part, 4), "applied": applied, "problem": problem}
    one = live_mode("one_model") if env == "live" else None   # the owner's switch for the one model
    if (modes["lightgbm"] != "off" or one == "assist") and hasattr(hub, "expects"):   # `final` is not touched here
        try:
            seen = hub.expects(inst_id, candles, side, raw_score, strategy, now_ms)
            if seen is not None:   # None: no such model was trained, so there is nothing to log
                rec["one_model"] = {"mode": "observe", **seen, "problem": None}
        except ModelUnavailable as e:
            rec["one_model"] = {"mode": "observe", "problem": str(e)}
        except Exception as e:  # noqa: BLE001  a model bug never blocks the base decision
            rec["one_model"] = {"mode": "observe", "problem": f"error: {type(e).__name__}: {e}"}
    veto = None
    if one == "assist" and "one_model" in rec and not version_approved(rec["one_model"].get("file"),
                                                                       rec["one_model"].get("version")):
        rec["one_model"]["approval"] = "new champion waiting for approval"   # it only watches until then
        one = "observe"
    if one == "assist" and "one_model" in rec:   # a veto only, the paper model accounts' rule (model_says)
        om = rec["one_model"]
        om.update(mode="assist", applied=om.get("problem") is None and om.get("expected_bps") is not None)
        if om["applied"] and om["expected_bps"] <= 0:
            veto = f"the one model expects {om['expected_bps']:+.1f} bps after costs"
    final = _clamp(final, 0.0, 1.0)
    rec.update(final_score=round(final, 4), decision="enter" if final >= min_score and not veto else "skip",
               **({"veto": veto} if veto else {}))
    return rec


# ---------------------------------------------------------------- TimesFM on the CPU
def model_path(model_file: str, rule: Optional[str] = None) -> Path:
    """models/lightgbm_entry.txt, or for one exit rule models/lightgbm_entry_<rule>.txt (Train LightGBM.bat)."""
    f = Path(model_file)
    f = f if f.is_absolute() else ROOT / f
    return f.with_name(f"{f.stem}_{rule}{f.suffix}") if rule else f


class TimesFM:
    """TimesFM 3.0 from its local folder (models/timesfm-3.0-pytorch, filled by Setup). Never downloads at runtime."""

    def __init__(self, cfg: Dict[str, Any]):
        folder = timesfm_dir(cfg)
        if not (folder / "model.safetensors").exists():
            raise ModelUnavailable("TimesFM weights are missing: run Setup OKX Desk")
        import numpy as np
        import torch
        from timesfm3 import TimesFM3Forecaster
        torch.set_num_threads(max(1, int(cfg.get("threads", 3))))   # leaves CPU for the other bot and the dashboard
        self.np = np
        self.model = TimesFM3Forecaster.from_pretrained(str(folder), device="cpu", per_core_batch_size=32)

    def predict(self, series: List[List[float]]) -> List[tuple]:
        """Next value of each series: (median, 10% quantile, 90% quantile)."""
        out = self.model.predict_batch([self.np.asarray(s, dtype=self.np.float32) for s in series], horizon=1,
                                       return_quantiles=True)
        return [(float(o.forecast[0]), float(o.quantiles[0][0]), float(o.quantiles[0][-1])) for o in out]


def timesfm_dir(cfg: Dict[str, Any]) -> Path:
    """Plain files (no cache links, so one copy on any Windows PC): models/<repo name>."""
    return ROOT / "models" / str(cfg["checkpoint"]).split("/")[-1]


WATCHED_SIGNAL_INPUTS = ("tfm_15m_bps", "tfm_15m_width_bps", *MARKET[:2])


def missing_signal_inputs(inputs: Dict[str, Any]) -> List[str]:
    return [name for name in WATCHED_SIGNAL_INPUTS
            if type(inputs.get(name)) not in (int, float) or not -math.inf < inputs[name] < math.inf]


def signal_inputs(v: Optional[List[float]], extra: Dict[str, float], side: str) -> Dict[str, Any]:
    """the inputs of one signal as Live's signal_row line and the paper lab's (job 7) write them: every name of
    ONE_MODEL_INPUTS as the one model would get it (v, signed; unknown is None). btc_30d_pct (B25, in the trade's
    direction; also the one model's last input), btc_wild (B38, a size), the order book's book_imb_02 and book_imb_1 and the Coinbase premium cb_premium_bps, the last three in the trade's direction as the rule test
    writes them, stand next to the inputs; so do stable_7d_pct and by_long, as they are, not in the trade's
    direction. premium_bps (B271, in the trade's direction) and dvol (as it is) are logged the same way, with the
    read time of each. They are not one-model inputs. extra: what live_inputs read for that moment."""
    btc30, wild = extra.get("btc_30d_pct"), extra.get("btc_wild")
    column = {k: None if extra.get(k) is None else round(extra[k] if side == "LONG" else -extra[k], 6)
              for k in ("book_imb_02", "book_imb_1", "cb_premium_bps", "premium_bps")}   # the rule test's columns
    column["dvol"] = None if extra.get("dvol") is None else round(extra["dvol"], 6)   # not signed
    for name in ("book_imb_1", "premium_bps", "dvol"):   # when the value was read; None when the value is unknown
        ms = extra.get(name + "_ms")
        column[name + "_ms"] = None if column[name] is None or ms is None else int(ms)
    inputs = {k: (round(x, 6) if x == x else None) for k, x in zip(ONE_MODEL_INPUTS, v or [float("nan")] * len(ONE_MODEL_INPUTS))}
    missing = missing_signal_inputs(inputs)
    for name in missing:
        inputs[name] = None
    return {"btc_30d_pct": None if btc30 is None else round(btc30 if side == "LONG" else -btc30, 6),
            "btc_wild": None if wild is None else round(wild, 4),   # logging only, nothing is blocked on it
            **column,                                                # logging only
            **{k: None if extra.get(k) is None else round(extra[k], 6) for k in ("stable_7d_pct", "by_long")},
            "inputs": inputs, **({"missing_inputs": missing} if missing else {})}


class ModelHub:
    """Loads the enabled models and refreshes TimesFM forecasts in its own thread, outside the trade and risk
    loops. Entry decisions only read its lock-protected cache, so a slow or failed model never delays an entry.
    The cache is also written to state/<env>_state_forecasts.json for the dashboard."""

    RETRY_S = 30.0     # an instrument whose candle is not confirmed yet or failed is tried again after this

    def __init__(self, settings: Dict[str, Any], env: str, state_file: Path, logger=None, client=None,
                 clock=time.time, tfm_factory=None, lgbm_factory=None, inputs=None, one_factory=None):
        self.env, self.settings, self.logger, self.clock = env, settings, logger, clock
        self.modes = modes_for(settings, env)
        # live_inputs.LiveInputs on the real exchange; without it LIVE_EXTRA stays unknown to the model
        self.inputs = inputs if self.modes["lightgbm"] != "off" else None
        if self.inputs is not None:
            self.inputs.log = self._log
        self.cfg = models_cfg(settings)
        self.path = Path(state_file).with_name(Path(state_file).stem + "_forecasts.json")
        self.client = client
        self._tfm_factory = tfm_factory or (lambda: TimesFM(self.cfg["timesfm"]))
        self._lgbm_factory = lgbm_factory or self._load_booster
        self._one_factory = one_factory or self._load_one_model
        self._one: Optional[tuple] = None   # the model over all strategies: (booster, its strategies, uses TimesFM)
        self._one_tried = False
        self._one_info: Optional[Dict[str, Any]] = None   # its file name and trained_at, for the signal_row lines
        self._lgbm_note = ""   # set when the model file was trained on another exit rule than this run uses
        self._lock = threading.Lock()
        self._watch: List[str] = []
        self.bars = forecast_bars(settings)
        if "15m" not in self.bars:
            self.bars.append("15m")   # Live and Demo signal rows need this even without a TimesFM-trained model
        self._forecasts: Dict[str, Dict[str, Dict[str, Any]]] = {}   # inst_id -> candle size -> forecast
        self._tried: Dict[str, tuple] = {}
        self._booster = None
        self._tfm = None
        self.status = {m: "off" if self.modes[m] == "off" else "loading" for m in MODELS}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ---- read side (signal loop)
    def watch(self, inst_ids) -> None:
        with self._lock:
            self._watch = list(dict.fromkeys(i for i in inst_ids if i))
        if self.inputs is not None:
            self.inputs.watch(self._watch)

    def extra(self, inst_id: str, ts: int) -> Dict[str, float]:
        """The LIVE_EXTRA values already read for this coin at decision moment ts; never waits."""
        return self.inputs.extra(inst_id, ts) if self.inputs is not None else {}

    def expects(self, inst_id: str, candles: List[Dict[str, Any]], side: str, raw_score: float, strategy: str,
                now_ms: int) -> Optional[Dict[str, Any]]:
        """What the model over all strategies expects of this candidate, in bps after costs, with the inputs it got
        beyond LightGBM's. None when no such model is loaded. Observation only: evaluate() logs it."""
        one = self._one
        if one is None:
            return None
        booster, strategies, _uses_tfm = one
        if strategy not in strategies:
            raise ModelUnavailable(f"it does not know the strategy {strategy}")
        v = self._vector(inst_id, candles, side, raw_score, strategy, now_ms)
        if v is None:
            raise ModelUnavailable(f"too few contiguous 1m candles (needed: {HISTORY})")
        import numpy as np
        x = float(booster.predict(np.asarray([for_model(booster, v)], dtype=float))[0])
        own = {k: round(val, 4) for k, val in zip(ONE_MODEL_INPUTS[len(FEATURES):], v[len(FEATURES):])
               if val == val and k != "strategy"}   # unsigned values are in LightGBM's "inputs"; these are signed
        why = self._reasons(booster, v)
        return {"expected_bps": round(x, 2), "strategy": strategy, **({"inputs": own} if own else {}),
                **({"why": why} if why else {}),
                **{k: v for k, v in (self._one_info or {}).items() if k in ("file", "version") and v}}   # which spoke

    @staticmethod
    def _reasons(booster: Any, v: List[float]) -> List[Dict[str, Any]]:
        """top_reasons, or none when this model cannot tell (logging only: it never stops an answer)."""
        try:
            return top_reasons(booster, v)
        except Exception:  # noqa: BLE001
            return []

    def _vector(self, inst_id: str, candles: List[Dict[str, Any]], side: str, raw_score: float, strategy: str,
                now_ms: int, *, record_forecast: bool = False) -> Optional[List[float]]:
        """ONE_MODEL_INPUTS of one candidate as the one model gets them, the strategy as that model's number (NaN
        when no model is loaded or it does not know it). None with too few candles."""
        strategies, uses_tfm = (self._one[1], self._one[2]) if self._one is not None else ((), True)
        fc = None
        if uses_tfm or record_forecast:   # the forecast of the 15-minute candle that is running now
            with self._lock:
                fc = (self._forecasts.get(inst_id) or {}).get("15m")
            if not fc or fc.get("error") or now_ms >= fc.get("target_ms", 0):
                fc = None
        extra = self.extra(inst_id, candles[-1]["ts"] + M1) if candles else {}
        v = one_model_vector(candles, side, raw_score, extra, fc)
        if v is not None and strategy in strategies:
            v[ONE_MODEL_INPUTS.index("strategy")] = float(strategies.index(strategy))
        return v

    def row(self, inst_id: str, candles: List[Dict[str, Any]], side: str, raw_score: float, strategy: str,
            now_ms: int) -> Dict[str, Any]:
        """the whole row of inputs of one signal (signal_inputs), with raw_score, the strategy, the decision
        candle's time and which model it was. Also when LightGBM is off or no model is loaded: then the inputs it
        cannot read stay None. Logging only. one_model_why: the inputs that pushed the one model's answer most,
        when it is loaded and knows the strategy."""
        v = self._vector(inst_id, candles, side, raw_score, strategy, now_ms, record_forecast=True)
        extra = self.extra(inst_id, candles[-1]["ts"] + M1) if candles else {}
        inputs = signal_inputs(v, extra, side)
        if v and self._one and not self._one[2]:
            for name in ("tfm_15m_bps", "tfm_15m_width_bps"):
                v[ONE_MODEL_INPUTS.index(name)] = float("nan")   # explain the input the incumbent actually saw
        return {**inputs,
                "one_model_why": self._reasons(self._one[0], v) if v and self._one and strategy in self._one[1] else [],
                "raw_score": raw_score, "strategy": strategy, "candle_ms": candles[-1]["ts"] if candles else None,
                "model": self._one_info, **({} if v else {"problem": f"too few contiguous 1m candles (needed: {HISTORY})"})}

    def lightgbm_p(self, feats: List[float]) -> float:
        b = self._booster
        if b is None:
            raise ModelUnavailable(self.status["lightgbm"])
        import numpy as np
        return float(b.predict(np.asarray([for_model(b, feats)], dtype=float))[0])

    def forecast(self, inst_id: str, bar: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            fc = (self._forecasts.get(inst_id) or {}).get(bar or self.bars[0])
        if fc is None and self._tfm is None:
            raise ModelUnavailable(self.status["timesfm"])
        return dict(fc) if fc else None

    # ---- worker
    def start(self) -> None:
        if self._thread is None and any(m != "off" for m in self.modes.values()):
            self._thread = threading.Thread(target=self._run, name="model-hub", daemon=True)
            self._thread.start()
        if self.inputs is not None:
            self.inputs.start()
        self._write()

    def stop(self) -> None:
        self._stop.set()
        if self.inputs is not None:
            self.inputs.stop()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _log(self, event: str, **data: Any) -> None:
        if self.logger is not None:
            self.logger.log("ANALYST", event, **data)

    def _load_booster(self):
        cfg = self.cfg["lightgbm"]
        f = model_path(cfg["model_file"], (self.settings.get("risk") or {}).get("exit_rule"))
        if not f.exists():
            f = model_path(cfg["model_file"])   # no model for this rule (yet): the shared one, with a warning below
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8")) if f.with_suffix(".json").exists() else {}
        feats = tuple(meta.get("features") or ())
        if feats != FEATURES[:len(feats)]:   # an older model (fewer inputs, the same first ones) is fine
            raise ModelUnavailable("the model file belongs to other features: run Setup again")
        if not f.exists():
            raise ModelUnavailable("the model file is missing: run Setup OKX Desk")
        from config import EXIT_KEYS
        risk = self.settings.get("risk") or {}
        trained = meta.get("exit_rules") or {}
        notes = []
        if meta and any(trained.get(k) != risk.get(k) for k in EXIT_KEYS):   # its labels assumed other exits
            notes.append(f"trained on exit rule {trained.get('exit_rule') or 'old'}, the bot uses "
                         f"{risk.get('exit_rule')}: train LightGBM again")
        if feats and len(feats) < len(FEATURES):
            notes.append("trained before the newest inputs existed: train again to use them")
        elif feats and announcements.known_until() < self.clock() * 1000 + 14 * 86_400_000:
            end = announcements.known_until()   # past it the model gets "unknown" for at least one kind
            notes.append("announcement calendar " + (time.strftime("ends %Y-%m-%d", time.gmtime(end / 1000)) if end
                                                     else "is missing") + ": ask for an update of announcements.csv")
        self._lgbm_note = "; ".join(notes)
        import lightgbm as lgb
        return lgb.Booster(model_file=str(f))

    def _load_one_model(self) -> Optional[tuple]:
        """models/lightgbm_all_<exit rule>.txt (tools/train_all_strategies.py), or None when none was trained."""
        f = model_path("models/lightgbm_all.txt", (self.settings.get("risk") or {}).get("exit_rule"))
        if not f.exists() or not f.with_suffix(".json").exists():
            return None
        meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        feats = tuple(meta.get("features") or ())
        if not one_model_inputs_match(feats):
            raise ModelUnavailable("it belongs to other inputs: train it again")
        if not set(NOT_LIVE) <= set(meta.get("hidden_inputs") or ()):
            raise ModelUnavailable("it was trained on inputs the bot does not have live: train it again")
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(f))
        self._one_info = {"file": f.name, "trained_at": meta.get("trained_at"),   # only a model that loaded is named
                          "version": model_version(f)}   # the version the owner approves
        codes = tuple(meta.get("strategies") or ())
        trained = meta.get("trained_strategies")
        if isinstance(trained, list):
            supported = set(trained)
            codes = tuple(name if name in supported else None for name in codes)
        return booster, codes, bool(meta.get("uses_timesfm"))

    def load(self) -> None:
        for name, factory, attr in (("lightgbm", self._lgbm_factory, "_booster"), ("timesfm", self._tfm_factory, "_tfm")):
            if self.modes[name] == "off" or getattr(self, attr) is not None:
                continue
            try:
                setattr(self, attr, factory())
                self.status[name] = "loaded" + (f" · {self._lgbm_note}" if name == "lightgbm" and self._lgbm_note else "")
            except ModuleNotFoundError as e:
                self.status[name] = f"not installed ({e.name}): run Setup OKX Desk"
            except ModelUnavailable as e:
                self.status[name] = str(e)
            except Exception as e:  # noqa: BLE001
                self.status[name] = f"loading failed: {type(e).__name__}: {e}"[:300]
            self._log("model_status", model=name, mode=self.modes[name], status=self.status[name])
        if self.modes["lightgbm"] != "off" and not self._one_tried:   # the model over all strategies: it only watches
            self._one_tried = True
            try:
                self._one = self._one_factory()
                status = "loaded" if self._one is not None else None   # none trained: nothing to report
            except ModuleNotFoundError as e:
                status = f"not installed ({e.name}): run Setup OKX Desk"
            except ModelUnavailable as e:
                status = str(e)
            except Exception as e:  # noqa: BLE001
                status = f"loading failed: {type(e).__name__}: {e}"[:300]
            if status:
                self.status["one_model"] = status
                self._log("model_status", model="one_model", mode="observe", status=status)

    def _run(self) -> None:
        self.load()
        self._write()
        while self._tfm is not None and not self._stop.is_set():
            try:
                self.refresh()
            except Exception as e:  # noqa: BLE001  keep forecasting; the next candle is a new try
                self._log("timesfm_error", message=f"{type(e).__name__}: {e}")
            self._stop.wait(5)

    def _candles(self, inst_id: str, bar: str) -> tuple:
        """(completed candles oldest first, their ATR) for one candle size."""
        if self.client is None:
            from okx_client import OkxClient
            self.client = OkxClient(env=self.env, read_only=True,   # public market data; Demo sends its header
                                    base_url=(self.settings.get("okx") or {}).get("base_url", "https://eea.okx.com"))
        rows = self.client.get("/api/v5/market/candles", {"instId": inst_id, "bar": bar, "limit": "300"}) or []
        bars = [{"ts": int(r[0]), "c": float(r[4])} for r in rows if len(r) > 8 and str(r[8]) == "1"]
        return (sorted(bars, key=lambda b: b["ts"]),
                atr_from_candles(rows, int((self.settings.get("risk") or {}).get("atr_period", 14))))

    def _set(self, iid: str, bar: str, fc: Dict[str, Any]) -> None:
        with self._lock:
            self._forecasts.setdefault(iid, {})[bar] = {"inst_id": iid, "env": self.env, "bar": bar, **fc}

    def refresh(self, now_ms: Optional[int] = None) -> int:
        """Forecast every watched instrument and candle size whose latest completed candle has no forecast yet."""
        now = now_ms if now_ms is not None else int(self.clock() * 1000)
        ctx = int(self.cfg["timesfm"].get("context", 256))
        ready, series, n = [], [], 0
        for bar in self.bars:
            step = BAR_MS[bar]
            close = now // step * step                             # the latest candle of this size closed now
            with self._lock:
                todo = [i for i in self._watch
                        if ((self._forecasts.get(i) or {}).get(bar) or {}).get("candle_close_ms") != close
                        and not (self._tried.get((i, bar), (None,))[0] == close
                                 and now - self._tried[(i, bar)][1] < self.RETRY_S * 1000)]
            for iid in todo:
                if n and self._stop.wait(0.1):   # at most ~10 requests/s next to the scanner's own (OKX: 40 per 2 s)
                    break
                n += 1
                self._tried[(iid, bar)] = (close, now)
                try:
                    candles, atr = self._candles(iid, bar)
                except Exception as e:  # noqa: BLE001
                    self._set(iid, bar, {"error": f"{bar} candles not read: {type(e).__name__}"})
                    continue
                bars = contiguous_tail(candles, step, ctx) if candles else []
                if not bars or bars[-1]["ts"] + step != close:
                    continue                                       # OKX has not confirmed that candle yet
                if len(bars) < MIN_CONTEXT:
                    self._set(iid, bar, {"error": f"too few contiguous {bar} candles ({len(bars)}/{MIN_CONTEXT})",
                                         "atr": atr})
                    continue
                ready.append((iid, bar, close, bars, atr))
                series.append([b["c"] for b in bars])
        if not ready:
            return 0
        preds = self._tfm.predict(series)
        made = int(self.clock() * 1000)
        for (iid, bar, close, bars, atr), (med, lo, hi) in zip(ready, preds):
            self._set(iid, bar, {"close": med, "lo": min(lo, med), "hi": max(hi, med), "last_close": bars[-1]["c"],
                                 "candle_close_ms": close, "target_ms": close + BAR_MS[bar], "made_ms": made,
                                 "context": len(bars), "atr": atr})
        self._write()
        iid, bar = ready[0][:2]
        first = self._forecasts[iid][bar]
        self._log("timesfm_forecast", inst_id=iid, bar=bar, close=first["close"], lo=first["lo"], hi=first["hi"],
                  target_ms=first["target_ms"], markets=len(ready))
        return len(ready)

    def _write(self) -> None:
        with self._lock:
            body = {"env": self.env, "written_ms": int(self.clock() * 1000), "modes": self.modes,
                    "status": dict(self.status), "forecasts": dict(self._forecasts)}
        try:
            atomic_write(self.path, json.dumps(body))
        except OSError:
            pass   # the dashboard just shows the previous file
