"""Multi-market Analyst for the scanner: compares two signals per candidate and ranks them.

Strategies
  breakout     the desk's existing 15-bar range breakout (reuses analyst.Analyst unchanged)
  accel        an earlier entry: volume accelerating over the last bars AND price accelerating
               in the same direction, optionally confirmed by the last closed 5m bar and by
               relative strength versus BTC.

Scan mode only proposes; it never sizes or orders. Filter's verdict and cost estimate are
inputs: a candidate Filter rejected is never ranked as qualifying, and a score must clear
min_score AFTER the cost penalty.

Candidate handoff in (dict):
  inst_id, snapshot (MarketSnapshot.to_dict() or dict with ts + 1m candles),
  candles_5m (optional, OKX rows or dicts), rs_vs_btc (optional float, e.g. 1h return diff),
  filter: {approved: bool, reasons: [str], est_cost_bps: float (round trip, fees+spread+slippage),
           funding_bps: float (optional, expected over hold)}
Out: rank(...) -> {"ts", "qualified": [...], "rejected": [...], "decision": "NO_TRADE" | best inst}
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional

from analyst import Analyst, AnalystConfig, _norm_candles, _signal_id, _clamp, LONG, SHORT, NO_TRADE

WATCHLIST = "watchlist.json"   # the last scan's whole watchlist (in the desk's log folder), for the page


def trend_short_signals(c1: list[dict], cost_bps: float) -> set[int]:
    """First qualifying close in each falling stretch, using four complete, consecutive 5m bars."""
    return trend_signals(c1, cost_bps, SHORT)


def trend_long_signals(c1: list[dict], cost_bps: float) -> set[int]:
    """Mirror of trend_short_signals: first qualifying close in each rising stretch."""
    return trend_signals(c1, cost_bps, LONG)


def trend_signals(c1: list[dict], cost_bps: float, side: str) -> set[int]:
    """Last 5m step and at least one of the two before it in the trend's direction, net move over the four
    closes at least twice the round-trip cost. Only the first close of each qualifying stretch is returned."""
    sign = 1 if side == LONG else -1
    minute = 60_000
    entries = set()
    previous_qualified = False
    for i in range(19, len(c1)):
        if (c1[i]["ts"] + minute) % (5 * minute):
            continue
        window = c1[i - 19:i + 1]
        start = window[0]["ts"]
        if any(b["ts"] != start + j * minute or str(b.get("confirm", "1")) != "1"
               for j, b in enumerate(window)):
            previous_qualified = False
            continue
        first, second, third, last = (window[j]["c"] for j in (4, 9, 14, 19))
        trending = sign * (last - third) > 0 and (sign * (third - second) > 0 or sign * (second - first) > 0)
        move = sign * (last - first)
        qualified = trending and min(first, last) > 0 and move > 0 and move * 1e4 >= 2 * cost_bps * first
        if qualified and not previous_qualified:
            entries.add(i)
        previous_qualified = qualified
    return entries


@dataclass
class AccelConfig:
    accel_bars: int = 3            # recent window
    baseline_bars: int = 60        # contract's own volume baseline (median, excludes recent window)
    min_vol_ratio: float = 1.5     # recent mean volume / baseline
    min_move_pct: float = 0.0015   # recent window move must be at least this
    require_5m_confirm: bool = True
    w_volume: float = 0.40
    w_price: float = 0.35
    w_confirm: float = 0.15        # 5m bar agrees
    w_rs: float = 0.10             # relative strength vs BTC agrees


@dataclass
class SnapbackConfig:
    """Fade a fast, large move once it turns."""
    move_bars: int = 30             # the move: high to low (or low to high) inside this many 1m candles
    min_move_pct: float = 0.02      # ... of at least this size
    turn_bars: int = 3              # its extreme is at most this many candles old
    max_retraced: float = 1 / 3     # too late once this part of the move is already back
    target_frac: float = 0.5        # the profit is taken where half of the move is back
    min_target_pct: float = 0.006   # ... if that is at least this far from the entry (costs), at most:
    max_target_pct: float = 0.02
    stop_buffer_frac: float = 0.25  # the stop: this part of the move beyond its extreme, at least:
    min_stop_pct: float = 0.005
    max_hold_minutes: int = 60      # it snaps back soon or not at all


@dataclass
class BounceConfig:
    """Buy when the bottom of the last day holds: the price dips under
    the lowest low of the last 24 full hours and closes back above it within minutes.
    This setup is long-only."""
    sweep_bars: int = 15            # the dip under the bottom started at most this many 1m candles ago
    stop_buffer_pct: float = 0.001  # the stop: this far under the low of the dip, at least:
    min_stop_pct: float = 0.004
    max_stop_pct: float = 0.02      # a deeper dip is no trade: its stop would be too far away
    target_r: float = 2.0           # profit is taken at this many times the stop distance, at most:
    max_target_pct: float = 0.04
    max_hold_minutes: int = 180
    score: float = 0.80             # every bounce scores the same; costs then decide (ScanConfig.min_score)


@dataclass
class ScanConfig:
    min_score: float = 0.60
    cost_penalty_per_bps: float = 0.01   # score points removed per bp of round-trip cost
    max_cost_bps: float = 25.0           # never qualify above this
    breakout: AnalystConfig = field(default_factory=AnalystConfig)
    accel: AccelConfig = field(default_factory=AccelConfig)
    snapback: SnapbackConfig = field(default_factory=SnapbackConfig)
    bounce: BounceConfig = field(default_factory=BounceConfig)
    strategies: tuple = ("breakout", "accel")   # which ones may qualify; the desk sets this from analyst.strategies


def bounce_signal(c1m: list[dict], cfg: BounceConfig, day_low: float | None) -> dict:
    """LONG at the first 1m candle that closes back above day_low after a dip under it. day_low: the lowest low of
    the last 24 full 1H candles (bot.MultiDesk._day_low puts it in the snapshot). components["exit"] holds this
    trade's own stop, target and time limit (risk.RiskManager._exit_cfg)."""
    k = cfg.sweep_bars
    if not day_low or len(c1m) < k + 2:
        return {"action": NO_TRADE, "score": 0.0, "reason": "no day low or too few confirmed 1m candles"}
    last, prev = c1m[-1], c1m[-2]
    px, low = last["c"], min(c["l"] for c in c1m[-k:])
    comps = {"day_low": day_low, "dip_low": low}
    # back above the bottom on this very candle (it closed under it before, or only its wick went under), and the
    # dip is young: k candles ago the price was still above the bottom
    if not (min(last["l"], prev["c"]) < day_low < px and c1m[-k - 1]["c"] > day_low):
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"close {px} is not the first one back above the day low {day_low}"}
    stop = (px - low) / px + cfg.stop_buffer_pct
    if stop > cfg.max_stop_pct:
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"dip under the day low {day_low} needs a stop of {stop:.2%}, above {cfg.max_stop_pct:.2%}"}
    stop = max(stop, cfg.min_stop_pct)
    target = min(cfg.target_r * stop, cfg.max_target_pct)
    comps["exit"] = {"name": "bounce", "stop_mode": "pct", "initial_stop_pct": round(stop, 5),
                     "take_profit_pct": round(target, 5), "breakeven_trigger_pct": round(stop, 5),
                     "max_hold_minutes": cfg.max_hold_minutes, "time_exit_skip_if_trailing": False, "sr_lookback": 0}
    return {"action": LONG, "score": cfg.score, "components": comps,
            "reason": f"LONG: dipped to {low} under the day low {day_low} and closed back above it; "
                      f"target +{target:.2%}, stop -{stop:.2%}, at most {cfg.max_hold_minutes} min"}


def snapback_signal(c1m: list[dict], cfg: SnapbackConfig) -> dict:
    """After a fall: LONG at the first candle that closes up near the low; after a rise the mirror, SHORT.
    components["exit"] holds this trade's own stop, target and time limit (risk.RiskManager._exit_cfg)."""
    k = cfg.move_bars
    if len(c1m) < k:
        return {"action": NO_TRADE, "score": 0.0, "reason": f"not enough confirmed 1m candles ({len(c1m)}/{k})"}
    win = c1m[-k:]
    hi_i, lo_i = max(range(k), key=lambda i: win[i]["h"]), min(range(k), key=lambda i: win[i]["l"])
    hi, lo, last = win[hi_i]["h"], win[lo_i]["l"], win[-1]
    px, size = last["c"], hi - lo
    if lo <= 0 or px <= 0 or hi_i == lo_i or size / hi < cfg.min_move_pct:
        return {"action": NO_TRADE, "score": 0.0,
                "reason": f"no fast move ({size / hi if hi > 0 else 0:.2%} in {k} min, needs {cfg.min_move_pct:.2%})"}
    action, sign, ext, ext_i = (LONG, 1, lo, lo_i) if hi_i < lo_i else (SHORT, -1, hi, hi_i)
    back, age = sign * (px - ext) / size, k - 1 - ext_i      # the part that is already back; candles since the extreme
    comps = {"move_pct": round(size / hi * 100, 3), "extreme": ext, "extreme_age_bars": age, "retraced": round(back, 3)}
    if age >= cfg.turn_bars or sign * (last["c"] - last["o"]) <= 0 or back > cfg.max_retraced:
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"move of {size / hi:.2%} is not turning now (extreme {age} candles old, {back:.0%} back)"}
    target = min(sign * (ext + sign * cfg.target_frac * size - px) / px, cfg.max_target_pct)
    if target < cfg.min_target_pct:
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"snap-back target {target:.2%} is under {cfg.min_target_pct:.2%}"}
    stop = max((sign * (px - ext) + cfg.stop_buffer_frac * size) / px, cfg.min_stop_pct)
    comps["exit"] = {"name": "snapback", "stop_mode": "pct", "initial_stop_pct": round(stop, 5),
                     "take_profit_pct": round(target, 5), "breakeven_trigger_pct": round(target / 2, 5),
                     "max_hold_minutes": cfg.max_hold_minutes, "time_exit_skip_if_trailing": False, "sr_lookback": 0}
    score = _clamp(0.75 + 0.25 * (size / hi / cfg.min_move_pct - 1))   # the larger the move, the stronger
    return {"action": action, "score": round(score, 4), "components": comps,
            "reason": f"{action}: {'fall' if sign > 0 else 'rise'} of {size / hi:.2%} in {k} min is turning; "
                      f"target +{target:.2%}, stop -{stop:.2%}, at most {cfg.max_hold_minutes} min"}


def accel_candles(c1m: list[dict], snap: dict) -> list[dict]:
    """On Live accel reads Binance's 1-minute volume (the bot puts it in the snapshot as "binance_vol_1m"), as the
    replay does; OKX's volume is missing for most of Live's coins. A minute without it is unknown (None). Without that
    key (the paper lab, a test) the candles' own volume stays."""
    got = snap.get("binance_vol_1m")
    return c1m if got is None else [{**c, "vol": got.get(c["ts"])} for c in c1m]


def accel_signal(c1m: list[dict], c5m: list[dict], rs: Optional[float], cfg: AccelConfig) -> dict:
    k = cfg.accel_bars
    need = cfg.baseline_bars + 2 * k
    if len(c1m) < need:
        return {"action": NO_TRADE, "score": 0.0, "reason": f"not enough confirmed 1m candles ({len(c1m)}/{need})"}
    if any(b["vol"] is None for b in c1m[-k - cfg.baseline_bars:]):   # a minute without Binance's volume
        return {"action": NO_TRADE, "score": 0.0, "reason": "no volume baseline"}
    recent = c1m[-k:]
    prior = c1m[-2 * k:-k]
    base = [b["vol"] for b in c1m[-k - cfg.baseline_bars:-k]]
    med = statistics.median(base)
    if med <= 0:
        return {"action": NO_TRADE, "score": 0.0, "reason": "zero volume baseline"}
    vol_ratio = sum(b["vol"] for b in recent) / k / med
    vol_rising = all(recent[i]["vol"] >= recent[i - 1]["vol"] for i in range(1, k))
    r_recent = recent[-1]["c"] / prior[-1]["c"] - 1
    r_prior = prior[-1]["c"] / c1m[-2 * k - 1]["c"] - 1
    comps = {"vol_ratio": round(vol_ratio, 3), "vol_rising": vol_rising,
             "move_recent_pct": round(r_recent * 100, 4), "move_prior_pct": round(r_prior * 100, 4)}
    if vol_ratio < cfg.min_vol_ratio or not vol_rising:
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"volume not accelerating ({vol_ratio:.2f}x baseline, rising={vol_rising})"}
    if abs(r_recent) < cfg.min_move_pct or abs(r_recent) <= abs(r_prior) or (r_prior and r_prior * r_recent < 0 and abs(r_prior) > cfg.min_move_pct):
        return {"action": NO_TRADE, "score": 0.0, "components": comps,
                "reason": f"price not accelerating ({r_recent:+.3%} vs prior {r_prior:+.3%})"}
    action = LONG if r_recent > 0 else SHORT
    sign = 1 if action == LONG else -1
    confirm = 0.5
    if c5m:
        last5 = c5m[-1]
        confirm = 1.0 if sign * (last5["c"] - last5["o"]) > 0 else 0.0
        if cfg.require_5m_confirm and confirm == 0.0:
            return {"action": NO_TRADE, "score": 0.0, "components": comps,
                    "reason": f"{action} accel not confirmed by last closed 5m bar"}
    rs_s = 0.5 if rs is None else (1.0 if sign * rs > 0 else 0.0)
    v = _clamp((vol_ratio - cfg.min_vol_ratio) / (3.0 - cfg.min_vol_ratio) * 0.7 + 0.3)
    p = _clamp(abs(r_recent) / (3 * cfg.min_move_pct))
    score = cfg.w_volume * v + cfg.w_price * p + cfg.w_confirm * confirm + cfg.w_rs * rs_s
    comps.update(confirm_5m=confirm, rs_agree=rs_s, technical_score=round(score, 4))
    return {"action": action, "score": round(_clamp(score), 4), "components": comps,
            "reason": f"{action}: volume {vol_ratio:.2f}x and rising, price {r_recent:+.3%} vs prior {r_prior:+.3%}"}


def _rs(cand: dict):
    if cand.get("rs_vs_btc") is not None:
        return cand["rs_vs_btc"]
    return ((cand.get("snapshot") or {}).get("features") or cand.get("features") or {}).get("rs_vs_btc_15m")


def _filter_dict(res) -> dict:
    """ScanFilter FilterResult -> the dict rank() reads. Funding is already inside Filter's total."""
    d = res.to_dict() if hasattr(res, "to_dict") else dict(res)
    m = d.get("metrics") or {}
    return {"approved": bool(d.get("approved")), "reasons": d.get("reasons") or [],
            "metrics": {k: m.get(k) for k in ("est_entry_px", "atr_1m", "extension_atr", "extension_bps")},
            "est_cost_bps": m.get("round_trip_cost_bps"), "funding_bps": 0.0,
            "costs": {"fee_bps": m.get("fee_bps"), "spread_bps": m.get("spread_cost_bps"),
                      "slippage_bps": m.get("slippage_bps"), "funding_bps": m.get("funding_cost_bps"),
                      "total_bps": m.get("round_trip_cost_bps"), "size_usd": m.get("notional_usd")}}


class ScannerAnalyst:
    def __init__(self, cfg: ScanConfig | None = None, log=None):
        self.cfg = cfg or ScanConfig()
        self.breakout = Analyst(self.cfg.breakout)
        self.log = log or (lambda event, data: None)

    def _score_candidate(self, cand: dict) -> list[dict]:
        snap = cand.get("snapshot") or {}
        inst = cand.get("inst_id") or snap.get("inst_id", "?")
        snap = {**snap, "inst_id": inst}
        c1m = _norm_candles(snap.get("candles", []))
        c5m = _norm_candles(cand.get("candles_5m", []))
        candle_ts = c1m[-1]["ts"] if c1m else 0
        out = []
        bp = self.breakout._evaluate(snap)
        results = {"breakout": {"action": bp.action, "score": bp.score, "reason": bp.reason,
                                "components": bp.components},
                   "accel": accel_signal(accel_candles(c1m, snap), c5m, _rs(cand), self.cfg.accel),
                   "snapback": snapback_signal(c1m, self.cfg.snapback),
                   "bounce": bounce_signal(c1m, self.cfg.bounce, snap.get("day_low"))}
        for name, r in results.items():
            if name not in self.cfg.strategies:
                continue
            flt = (cand.get("filter_by_strategy") or {}).get(name) or cand.get("filter") or {}
            cost = flt.get("est_cost_bps")
            funding = float(flt.get("funding_bps") or 0.0)
            row = {"inst_id": inst, "strategy": name, "action": r["action"],
                   "raw_score": r["score"], "reason": r["reason"], "candle_ts": candle_ts,
                   "ts": int(time.time() * 1000), "est_cost_bps": cost, "funding_bps": funding,
                   "components": r.get("components", {})}
            if r["action"] == NO_TRADE:
                row.update(score=r["score"], qualified=False)
            elif not flt.get("approved", False):
                row.update(score=0.0, qualified=False,
                           reason="filter rejected: " + "; ".join(flt.get("reasons") or ["no filter verdict"]))
            elif cost is None:
                row.update(score=0.0, qualified=False, reason="no cost estimate from Filter; cannot judge after costs")
            else:
                # funding counts against you when it's paid in the trade's direction
                fund_cost = funding if r["action"] == LONG else -funding if r["action"] == SHORT else 0.0
                total = cost + max(fund_cost, 0.0)
                net = _clamp(r["score"] - self.cfg.cost_penalty_per_bps * total)
                row["score"] = round(net, 4)
                row["total_cost_bps"] = round(total, 2)
                ok = r["action"] in (LONG, SHORT) and net >= self.cfg.min_score and total <= self.cfg.max_cost_bps
                row["qualified"] = ok
                if r["action"] in (LONG, SHORT) and not ok:
                    why = (f"cost {total:.1f} bps above cap {self.cfg.max_cost_bps}" if total > self.cfg.max_cost_bps
                           else f"score {r['score']:.2f} minus costs = {net:.2f} < {self.cfg.min_score}")
                    row["reason"] = f"{r['reason']}; {why}"
            row["signal_id"] = _signal_id(inst, candle_ts, f"{name}:{row['action']}")
            out.append(row)
        return out

    def scan_pass(self, candidates: list[dict], scan_filter, size_for, taker_fee_rate=None,
                  logger=None, scan_id: str | None = None) -> dict:
        """Full Analyst step for one scanner pass.
        candidates: Scout's MarketScanner.scan()["candidates"] (snapshot dicts with candles_5m/features).
        scan_filter: filter.ScanFilter; size_for(snapshot_dict) -> contracts, or (contracts, reason).
          Return 0/None (optionally with a reason) when the minimum order doesn't fit even the highest cap;
          the market is then rejected with that reason (default code MIN_ORDER_ABOVE_CAP) and never ranked.
        Each strategy's side is checked by ScanFilter at the intended size, then ranked after costs."""
        prepared = []
        for snap in candidates:
            snap = snap if isinstance(snap, dict) else snap.to_dict()
            c1m = _norm_candles(snap.get("candles", []))
            c5m = _norm_candles(snap.get("candles_5m", []))
            by = {}
            bp = self.breakout._evaluate(snap)
            ac = accel_signal(accel_candles(c1m, snap), c5m, _rs({"snapshot": snap}), self.cfg.accel)
            for name, act, ref in (("breakout", bp.action, bp.components.get("range_high") if bp.action == LONG
                                    else bp.components.get("range_low")),
                                   ("accel", ac["action"], c1m[-1]["c"] if c1m else None),
                                   ("snapback", snapback_signal(c1m, self.cfg.snapback)["action"],
                                    c1m[-1]["c"] if c1m else None),
                                   ("bounce", bounce_signal(c1m, self.cfg.bounce, snap.get("day_low"))["action"],
                                    c1m[-1]["c"] if c1m else None)):
                if act in (LONG, SHORT) and name in self.cfg.strategies:
                    try:
                        sz = size_for(snap)
                        why = None
                        if isinstance(sz, tuple):          # (contracts, reason) from the cap ladder
                            sz, why = sz
                        if not sz or sz <= 0:
                            by[name] = {"approved": False, "reasons": [why or "MIN_ORDER_ABOVE_CAP: minimum order does not fit the cap"]}
                            continue
                        by[name] = _filter_dict(scan_filter.check_candidate(snap, act, sz, ref, taker_fee_rate))
                    except Exception as e:
                        by[name] = {"approved": False, "reasons": [f"FILTER_ERROR: {type(e).__name__}"]}
            prepared.append({"inst_id": snap.get("inst_id"), "snapshot": snap, "candles_5m": snap.get("candles_5m", []),
                             "filter_by_strategy": by})
        res = self.rank(prepared)
        if logger is not None:
            sid = scan_id or (candidates[0].get("scan_id") if candidates and isinstance(candidates[0], dict) else None) or str(res["ts"])
            fl = {p["inst_id"]: p["filter_by_strategy"] for p in prepared}
            snaps = {p["inst_id"]: p["snapshot"] for p in prepared}
            watch = []
            for n, r in enumerate(res["qualified"] + res["rejected"]):
                f = fl.get(r["inst_id"], {}).get(r["strategy"], {})
                codes = [x.split(":")[0] for x in f.get("reasons", [])]
                watch.append({"ts_ms": r["ts"], "inst_id": r["inst_id"], "strategy": r["strategy"], "action": r["action"],
                              "score": r["score"], "reason": r["reason"], "qualified": r["qualified"],
                              "rank": n + 1 if r["qualified"] else None, "costs": f.get("costs") or {},
                              "reject_codes": codes})
                if r["action"] not in (LONG, SHORT):   # a NO_TRADE row only in the page's watchlist file
                    continue
                snap, comps, fm = snaps.get(r["inst_id"]) or {}, r.get("components") or {}, f.get("metrics") or {}
                c1 = _norm_candles(snap.get("candles", []))
                # enough to replay the decision later: which candle, its close, the broken edge, the ATR the
                # filter used, how old the book was, the expected fill and every reason on its own
                logger.candidate(sid, r["inst_id"], r["strategy"], r["action"], r["score"], r["reason"], r["qualified"],
                                 costs=f.get("costs"), reject_codes=codes or None,
                                 rank=n + 1 if r["qualified"] else None, raw_score=r["raw_score"],
                                 signal_id=r["signal_id"], candle_ts=r["candle_ts"],
                                 close=c1[-1]["c"] if c1 else None,
                                 edge=comps.get("range_high") if r["action"] == LONG else
                                 comps.get("range_low") if r["action"] == SHORT else None,
                                 atr_1m=fm.get("atr_1m"), extension_atr=fm.get("extension_atr"),
                                 book_ts=snap.get("book_ts"), est_entry_px=fm.get("est_entry_px"),
                                 reasons=f.get("reasons") or [])
            logger.scan_done(sid, len(prepared), len({r["inst_id"] for r in res["qualified"]}), decision=res["decision"])
            if getattr(logger, "dir", None) is not None:   # the last scan's whole watchlist, for the page
                try:
                    from state import atomic_write
                    atomic_write(Path(logger.dir) / WATCHLIST, json.dumps({"scan_id": sid, "rows": watch}, default=str))
                except OSError:
                    pass   # the page shows the scan's signal rows from the log
        return res

    def rank(self, candidates: list[dict]) -> dict:
        rows = [r for c in candidates for r in self._score_candidate(c)]
        q = sorted([r for r in rows if r["qualified"]], key=lambda r: (-r["score"], r["inst_id"]))
        rej = [r for r in rows if not r["qualified"]]
        res = {"ts": int(time.time() * 1000), "qualified": q, "rejected": rej,
               "decision": q[0]["inst_id"] + " " + q[0]["action"] + " via " + q[0]["strategy"] if q else NO_TRADE}
        self.log("analyst.scan", {"decision": res["decision"], "qualified": len(q), "rejected": len(rej)})
        for r in rows:
            self.log("analyst.candidate", r)
        return res


# ---------------------------------------------------------------- out-of-sample evaluation
def _signal_at(strategy: str, c1m: list[dict], i: int, params: dict) -> str:
    window = c1m[max(0, i - 130):i + 1]
    if strategy == "breakout":
        cfg = AnalystConfig(**params)
        return Analyst(cfg)._evaluate({"inst_id": "x", "ts": 0, "candles": window}).action
    cfg = AccelConfig(require_5m_confirm=False, **params)
    r = accel_signal(window, [], None, cfg)
    return r["action"] if r["score"] >= 0.6 else NO_TRADE


_SIG_CACHE: dict = {}


def _cached_signal(strategy, c1m, i, params):
    key = (id(c1m), len(c1m), strategy, tuple(sorted(params.items())), i)
    if key not in _SIG_CACHE:
        if len(_SIG_CACHE) > 2_000_000:
            _SIG_CACHE.clear()
        _SIG_CACHE[key] = _signal_at(strategy, c1m, i, params)
    return _SIG_CACHE[key]


def simulate(strategy, c1m, start, end, params, cost_bps, hold_bars=15, stop_pct=0.006):
    """One position at a time; enter next bar open, exit at stop (high/low) or after hold_bars close."""
    trades, i = [], max(start, 80)
    while i < end - 1:
        a = _cached_signal(strategy, c1m, i, params)
        if a == NO_TRADE:
            i += 1; continue
        e = c1m[i + 1]["o"]; sgn = 1 if a == LONG else -1
        stop = e * (1 - sgn * stop_pct)
        j, exit_px = i + 1, None
        while j < min(i + 1 + hold_bars, end):
            b = c1m[j]
            if (sgn == 1 and b["l"] <= stop) or (sgn == -1 and b["h"] >= stop):
                exit_px = stop; break
            j += 1
        if exit_px is None:
            j = min(j, end - 1); exit_px = c1m[j]["c"]
        gross = sgn * (exit_px / e - 1) * 1e4
        trades.append({"ts": c1m[i]["ts"], "side": a, "gross_bps": round(gross, 2), "net_bps": round(gross - cost_bps, 2)})
        i = j + 1
    n = len(trades)
    net = [t["net_bps"] for t in trades]
    return {"trades": n, "win_rate": round(sum(x > 0 for x in net) / n, 3) if n else None,
            "avg_net_bps": round(sum(net) / n, 2) if n else None, "total_net_bps": round(sum(net), 2),
            "list": trades}


GRIDS = {"breakout": [{"range_bars": r, "breakout_buffer_pct": b} for r in (15, 30) for b in (0.0005, 0.001)],
         "accel": [{"min_vol_ratio": v, "min_move_pct": m} for v in (1.5, 2.0) for m in (0.0015, 0.003)]}


def walk_forward(c1m: list[dict], cost_bps: float, split: float = 0.6, **sim_kw) -> dict:
    """Tune each strategy's small grid on the first `split` of the data, report only the untouched rest."""
    cut = int(len(c1m) * split)
    out = {}
    for strat, grid in GRIDS.items():
        best = max(grid, key=lambda p: simulate(strat, c1m, 0, cut, p, cost_bps, **sim_kw)["total_net_bps"])
        tune = simulate(strat, c1m, 0, cut, best, cost_bps, **sim_kw)
        hold = simulate(strat, c1m, cut, len(c1m), best, cost_bps, **sim_kw)
        out[strat] = {"params": best, "tune": {k: v for k, v in tune.items() if k != "list"},
                      "holdout": {k: v for k, v in hold.items() if k != "list"}}
    out["split_ts"] = c1m[cut]["ts"] if c1m else None
    return out
