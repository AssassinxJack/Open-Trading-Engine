"""Analyst module: turns a Filter-approved market snapshot into a proposal.

Output is LONG, SHORT or NO_TRADE with a score in [0, 1] and a reason.
The base signal is a deterministic range breakout on confirmed candles, so the
same snapshot always yields the same proposal. Grok sentiment is optional and
can only nudge the score; it never touches size, stops, or any risk setting.
If sentiment is enabled and its answer is missing or invalid, no entry is
proposed.

Handoff in:  snapshot dict from Scout (via Filter) with keys
    inst_id (str), ts (int ms, snapshot time), mark_px (float),
    candles: list of OKX candle rows [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
             (any order; unconfirmed rows are ignored) or dicts with the same names.
Handoff out: Proposal (dataclass, .to_dict() for Logger / Executor).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

LONG, SHORT, NO_TRADE = "LONG", "SHORT", "NO_TRADE"


@dataclass
class AnalystConfig:
    range_bars: int = 15            # confirmed 1m bars that form the range (15 = 15-minute range)
    breakout_buffer_pct: float = 0.0005   # close must clear range edge by this fraction
    volume_lookback: int = 15       # bars for average volume (same window as range by default)
    min_score: float = 0.60         # below this -> NO_TRADE
    max_range_pct: float = 0.03     # ranges wider than 3% are treated as noise, not a base
    # score weights (sum to 1.0 for the technical part)
    w_breakout: float = 0.45
    w_volume: float = 0.35
    w_close_strength: float = 0.20
    # optional sentiment
    sentiment_enabled: bool = False
    sentiment_weight: float = 0.15  # max +/- adjustment to score
    sentiment_timeout_s: float = 10.0


@dataclass
class Proposal:
    signal_id: str
    inst_id: str
    action: str
    score: float
    reason: str
    snapshot_ts: int
    candle_ts: int
    created_ts: int
    entry_ref_px: Optional[float] = None
    components: dict = field(default_factory=dict)
    sentiment: Optional[dict] = None

    @property
    def is_trade(self) -> bool:
        return self.action in (LONG, SHORT)

    def to_dict(self) -> dict:
        return asdict(self)


def _norm_candles(rows: list) -> list[dict]:
    out = []
    for r in rows or []:
        if isinstance(r, dict):
            d = r
            confirm = str(d.get("confirm", "1"))
            vals = (d["ts"], d["o"], d["h"], d["l"], d["c"], d.get("vol", 0))
        else:
            confirm = str(r[8]) if len(r) > 8 else "1"
            vals = (r[0], r[1], r[2], r[3], r[4], r[5] if len(r) > 5 else 0)
        if confirm != "1":
            continue
        ts, o, h, l, c, v = vals
        out.append({"ts": int(ts), "o": float(o), "h": float(h), "l": float(l),
                    "c": float(c), "vol": float(v)})
    out.sort(key=lambda x: x["ts"])
    return out


def _signal_id(inst_id: str, candle_ts: int, action: str) -> str:
    raw = f"{inst_id}|{candle_ts}|{action}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class Analyst:
    def __init__(self, config: AnalystConfig | None = None,
                 sentiment_provider: Optional[Callable[[str, dict], Any]] = None,
                 log: Optional[Callable[[str, dict], None]] = None):
        self.cfg = config or AnalystConfig()
        self.sentiment_provider = sentiment_provider
        self.log = log or (lambda event, data: None)

    # ---- public entry point -------------------------------------------------
    def evaluate(self, snapshot: dict) -> Proposal:
        p = self._evaluate(snapshot)
        self.log("analyst.proposal", p.to_dict())
        return p

    # ---- internals ----------------------------------------------------------
    def _no_trade(self, snap, candle_ts, reason, components=None, score=0.0, sentiment=None):
        inst = snap.get("inst_id", "?")
        return Proposal(_signal_id(inst, candle_ts, NO_TRADE), inst, NO_TRADE,
                        round(score, 4), reason, int(snap.get("ts", 0)), candle_ts,
                        int(time.time() * 1000), None, components or {}, sentiment)

    def _evaluate(self, snap: dict) -> Proposal:
        cfg = self.cfg
        candles = _norm_candles(snap.get("candles", []))
        need = max(cfg.range_bars, cfg.volume_lookback) + 1
        if len(candles) < need:
            return self._no_trade(snap, candles[-1]["ts"] if candles else 0,
                                  f"not enough confirmed candles ({len(candles)}/{need})")

        last = candles[-1]                       # the bar that may break out
        base = candles[-1 - cfg.range_bars:-1]   # the range before it
        hi = max(b["h"] for b in base)
        lo = min(b["l"] for b in base)
        mid = (hi + lo) / 2
        width = hi - lo
        if width <= 0 or mid <= 0:
            return self._no_trade(snap, last["ts"], "flat or invalid range")
        width_pct = width / mid
        if width_pct > cfg.max_range_pct:
            return self._no_trade(snap, last["ts"],
                                  f"range {width_pct:.2%} wider than {cfg.max_range_pct:.2%}")

        up_edge = hi * (1 + cfg.breakout_buffer_pct)
        dn_edge = lo * (1 - cfg.breakout_buffer_pct)
        if last["c"] > up_edge:
            action, dist = LONG, last["c"] - hi
        elif last["c"] < dn_edge:
            action, dist = SHORT, lo - last["c"]
        else:
            return self._no_trade(snap, last["ts"],
                                  f"close {last['c']} inside range [{lo}, {hi}]")

        # components, each in [0, 1]
        breakout = _clamp(dist / width)                              # 1 range-width beyond = full
        vols = [b["vol"] for b in candles[-1 - cfg.volume_lookback:-1]]
        avg_vol = sum(vols) / len(vols) if vols else 0
        vol_ratio = last["vol"] / avg_vol if avg_vol > 0 else 0
        volume = _clamp((vol_ratio - 1.0) / 2.0)                    # 1x avg = 0, 3x avg = 1
        bar_rng = last["h"] - last["l"]
        if bar_rng > 0:
            pos = (last["c"] - last["l"]) / bar_rng
            close_strength = pos if action == LONG else 1 - pos
        else:
            close_strength = 0.5
        tech = (cfg.w_breakout * breakout + cfg.w_volume * volume
                + cfg.w_close_strength * close_strength)
        comps = {"range_high": hi, "range_low": lo, "range_pct": round(width_pct, 6),
                 "breakout": round(breakout, 4), "volume_ratio": round(vol_ratio, 4),
                 "volume": round(volume, 4), "close_strength": round(close_strength, 4),
                 "technical_score": round(tech, 4)}

        score = tech
        sent = None
        if cfg.sentiment_enabled:
            sent, err = self._get_sentiment(snap, action, comps)
            if err:
                return self._no_trade(snap, last["ts"], f"sentiment enabled but {err}; entry skipped",
                                      comps, tech, {"error": err})
            # value in [-1, 1]; positive agrees with the proposed direction
            agree = sent["value"] if action == LONG else -sent["value"]
            score = tech + cfg.sentiment_weight * agree
            comps["sentiment_adj"] = round(cfg.sentiment_weight * agree, 4)
        score = _clamp(score)

        if score < cfg.min_score:
            return self._no_trade(snap, last["ts"],
                                  f"{action} breakout scored {score:.2f} < {cfg.min_score:.2f}",
                                  comps, score, sent)
        reason = (f"{action}: close {last['c']} broke {'above' if action == LONG else 'below'} "
                  f"{cfg.range_bars}-bar range [{lo}, {hi}], volume {vol_ratio:.2f}x avg")
        return Proposal(_signal_id(snap.get("inst_id", "?"), last["ts"], action),
                        snap.get("inst_id", "?"), action, round(score, 4), reason,
                        int(snap.get("ts", 0)), last["ts"], int(time.time() * 1000),
                        last["c"], comps, sent)

    def _get_sentiment(self, snap, action, comps):
        if self.sentiment_provider is None:
            return None, "no sentiment provider configured"
        try:
            raw = self.sentiment_provider(snap.get("inst_id", ""), comps)
        except Exception as e:  # network, timeout, auth...
            return None, f"sentiment call failed ({type(e).__name__})"
        return parse_sentiment(raw)


def parse_sentiment(raw: Any):
    """Accept {"sentiment": float in [-1,1], "rationale": str} as dict or JSON text."""
    if raw is None or raw == "":
        return None, "sentiment response missing"
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        v = float(data["sentiment"])
    except Exception:
        return None, "sentiment response invalid"
    if not math.isfinite(v) or v < -1 or v > 1:
        return None, "sentiment value out of range"
    return {"value": v, "rationale": str(data.get("rationale", ""))[:300]}, None


def grok_sentiment_provider(api_key: str, model: str = "grok-3", timeout_s: float = 10.0,
                            base_url: str = "https://api.x.ai/v1"):
    """Returns a provider callable for Analyst. The key is held in the closure, never logged."""
    import requests

    def provider(inst_id: str, comps: dict):
        body = {
            "model": model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You rate short-term BTC market sentiment from recent X posts and news. "
                 "Reply only with JSON: {\"sentiment\": number from -1 (bearish) to 1 (bullish), \"rationale\": short string}."},
                {"role": "user", "content": f"Instrument {inst_id}. Current BTC sentiment for the next hour?"},
            ],
        }
        r = requests.post(f"{base_url}/chat/completions", json=body, timeout=timeout_s,
                          headers={"Authorization": f"Bearer {api_key}"})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    return provider
