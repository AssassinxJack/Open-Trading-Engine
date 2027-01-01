"""Filter module: deterministic market-quality gate for one OKX BTC contract.

Replaces the PDF's Solana rug checks with BTC market checks. PDF rule kept:
if a condition cannot be verified, REJECT rather than assume it is fine.
No network calls and no credentials: a pure function of (snapshot, config, clock).

Handoff in: Scout's MarketSnapshot (dataclass) or its .to_dict(). Fields used:
    snapshot_id, inst_id, taken_at_ms (or ts), instrument (InstrumentSpec / its dict),
    instrument_validated, last_px, mark_px, mark_ts, bid_px, ask_px, bid_sz, ask_sz,
    book_ts, bids/asks [[px, sz_contracts, ...]], vol_24h_ccy (already USD, per Scout),
    ticker_ts, candles (Candle or dict, oldest -> newest), errors.
    Any missing field => rejection with a reason.
Handoff out: FilterResult. approved -> Analyst gets snapshot.to_dict();
every decision (reasons + metrics) -> Logger.filter_result().
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

MODULE = "FILTER"


@dataclass
class FilterConfig:
    max_data_age_s: float = 15.0          # snapshot / mark / ticker / book freshness
    max_candle_age_s: float = 180.0       # newest candle (open ts) must be this recent
    max_future_skew_s: float = 5.0        # timestamps further in the future = bad clock/data
    max_spread_bps: float = 10.0          # (ask - bid) / mid
    max_mark_mid_dev_bps: float = 50.0    # mark price vs book mid
    min_24h_volume_usd: float = 10_000_000.0
    depth_band_bps: float = 25.0          # count book depth within +/- this band of mid
    min_depth_usd_per_side: float = 1_000.0
    min_candles: int = 30

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "FilterConfig":
        d = d or {}
        return cls(**{k: type(getattr(cls, k))(v) for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FilterResult:
    snapshot_id: str
    inst_id: str
    approved: bool
    reasons: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    checked_at_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _candle(r: Any) -> Optional[tuple]:
    try:
        if isinstance(r, dict):
            return tuple(_f(r.get(k)) for k in ("ts", "o", "h", "l", "c", "vol"))
        return tuple(_f(r[i]) for i in range(6))
    except (IndexError, TypeError):
        return None


def contract_usd(inst: dict, px: float) -> Optional[float]:
    """Gross USD value of one contract. linear: ctVal*ctMult*px (BTC face); inverse: ctVal*ctMult (USD face)."""
    ct_val, ct_mult = _f(inst.get("ct_val")), _f(inst.get("ct_mult")) or 1.0
    if not ct_val or ct_val <= 0:
        return None
    return ct_val * ct_mult if inst.get("ct_type") == "inverse" else ct_val * ct_mult * px


def _as_dict(x: Any) -> dict:
    if x is None:
        return {}
    if isinstance(x, dict):
        return x
    if hasattr(x, "to_dict"):
        return x.to_dict()
    try:
        return asdict(x)
    except TypeError:
        return {}


class Filter:
    def __init__(self, config: FilterConfig | dict | None = None,
                 clock: Callable[[], int] = lambda: int(time.time() * 1000)):
        self.cfg = config if isinstance(config, FilterConfig) else FilterConfig.from_dict(config)
        self.clock = clock

    def check(self, snap: dict) -> FilterResult:
        c, now = self.cfg, self.clock()
        snap = _as_dict(snap)
        R: list = []
        M: dict = {}
        inst_id = snap.get("inst_id") or ""

        for e in snap.get("errors") or []:
            R.append(f"SCOUT_ERROR: {e}")

        # 1. instrument availability
        inst = _as_dict(snap.get("instrument"))
        if not inst_id:
            R.append("DATA_MISSING: inst_id")
        if not inst:
            R.append("INSTRUMENT_MISSING: no instrument spec")
        else:
            if inst.get("inst_id") != inst_id:
                R.append(f"INSTRUMENT_MISMATCH: spec {inst.get('inst_id')} != {inst_id}")
            if inst.get("state") != "live":
                R.append(f"INSTRUMENT_UNAVAILABLE: state={inst.get('state')!r}")
            exp = _f(inst.get("exp_time"))
            if exp and exp <= now:
                R.append("INSTRUMENT_EXPIRED")
            if not (_f(inst.get("min_sz")) or 0) > 0 or contract_usd(inst, 1.0) is None:
                R.append("INSTRUMENT_SPEC_INVALID: ctVal/minSz missing")
        if snap.get("instrument_validated") is not True:
            R.append("INSTRUMENT_NOT_VALIDATED: not confirmed on the demo account")

        # 2. missing prices
        g = lambda k: _f(snap.get(k))  # noqa: E731
        mark, last, bid, ask, bid_sz, ask_sz = (g(k) for k in
                                                ("mark_px", "last_px", "bid_px", "ask_px", "bid_sz", "ask_sz"))
        for name, v in (("mark_px", mark), ("last_px", last), ("bid_px", bid), ("ask_px", ask),
                        ("bid_sz", bid_sz), ("ask_sz", ask_sz)):
            if v is None or v <= 0:
                R.append(f"DATA_MISSING: {name}")

        # 3. staleness (missing timestamp is unverifiable => reject)
        for name, ts in (("snapshot", snap.get("taken_at_ms", snap.get("ts"))), ("mark", snap.get("mark_ts")),
                         ("ticker", snap.get("ticker_ts")), ("book", snap.get("book_ts"))):
            t = _f(ts)
            if t is None:
                R.append(f"DATA_MISSING: {name} timestamp")
                continue
            age = (now - t) / 1000
            M[f"{name}_age_s"] = round(age, 3)
            if age > c.max_data_age_s:
                R.append(f"STALE_DATA: {name} {age:.1f}s old > {c.max_data_age_s:g}s")
            elif age < -c.max_future_skew_s:
                R.append(f"CLOCK_SKEW: {name} {-age:.1f}s in the future")

        # 4. candles
        rows = [_candle(_as_dict(r) if not isinstance(r, (list, tuple)) else r) for r in snap.get("candles") or []]
        if any(r is None or any(v is None for v in r) for r in rows):
            R.append("CANDLE_INVALID: unparseable row")
        rows = sorted(r for r in rows if r and all(v is not None for v in r))
        M["candles"] = len(rows)
        if len(rows) < c.min_candles:
            R.append(f"INSUFFICIENT_CANDLES: {len(rows)} < {c.min_candles}")
        if len({r[0] for r in rows}) != len(rows):
            R.append("CANDLE_INVALID: duplicate timestamps")
        for ts, o, h, l, cl, v in rows:
            if min(o, h, l, cl) <= 0 or h < max(o, cl, l) or l > min(o, cl, h) or v < 0:
                R.append(f"CANDLE_INVALID: inconsistent OHLCV at ts={int(ts)}")
                break
        if rows:
            age = (now - rows[-1][0]) / 1000
            M["last_candle_age_s"] = round(age, 1)
            if age > c.max_candle_age_s:
                R.append(f"STALE_CANDLES: newest candle {age:.0f}s old > {c.max_candle_age_s:g}s")

        # 5. book sanity, spread, mark divergence
        if bid and ask and bid > 0 and ask > 0:
            mid = (bid + ask) / 2
            M["mid_px"] = mid
            if bid >= ask:
                R.append(f"CROSSED_BOOK: bid {bid} >= ask {ask}")
            else:
                sp = (ask - bid) / mid * 1e4
                M["spread_bps"] = round(sp, 3)
                if sp > c.max_spread_bps:
                    R.append(f"EXCESSIVE_SPREAD: {sp:.2f}bps > {c.max_spread_bps:g}bps")
            if mark and mark > 0:
                dev = abs(mark - mid) / mid * 1e4
                M["mark_mid_dev_bps"] = round(dev, 3)
                if dev > c.max_mark_mid_dev_bps:
                    R.append(f"MARK_DIVERGENCE: {dev:.1f}bps > {c.max_mark_mid_dev_bps:g}bps")

            # 6. liquidity
            if inst:
                vol_usd = _f(snap.get("vol_24h_usd", snap.get("vol_24h_ccy")))  # Scout converts to USD
                if vol_usd is None:
                    R.append("DATA_MISSING: 24h volume")
                else:
                    M["vol_24h_usd"] = round(vol_usd, 2)
                    if vol_usd < c.min_24h_volume_usd:
                        R.append(f"INSUFFICIENT_LIQUIDITY: 24h volume ${vol_usd:,.0f} < ${c.min_24h_volume_usd:,.0f}")
                band = c.depth_band_bps / 1e4
                for side, levels, ok in (("bid", snap.get("bids"), lambda p: p >= mid * (1 - band)),
                                         ("ask", snap.get("asks"), lambda p: p <= mid * (1 + band))):
                    if not levels:
                        R.append(f"DATA_MISSING: book {side}s")
                        continue
                    usd = 0.0
                    for lv in levels:
                        p, s = (_f(lv[0]), _f(lv[1])) if len(lv) > 1 else (None, None)
                        if p and s and p > 0 and s > 0 and ok(p):
                            usd += s * (contract_usd(inst, p) or 0)
                    M[f"{side}_depth_usd"] = round(usd, 2)
                    if usd < c.min_depth_usd_per_side:
                        R.append(f"INSUFFICIENT_LIQUIDITY: {side} depth ${usd:,.0f} within "
                                 f"{c.depth_band_bps:g}bps < ${c.min_depth_usd_per_side:,.0f}")
                min_sz = _f(inst.get("min_sz")) or 0
                for side, sz in (("bid", bid_sz), ("ask", ask_sz)):
                    if sz is not None and 0 < sz < min_sz:
                        R.append(f"INSUFFICIENT_LIQUIDITY: top {side} size {sz} < minSz {min_sz}")

        R = list(dict.fromkeys(R))
        sid = snap.get("snapshot_id") or f"{inst_id}|{snap.get('ts')}"
        return FilterResult(sid, inst_id, not R, R, M, now)

    def run(self, snap: Any, to_analyst: Callable[[dict, FilterResult], Any], logger: Any) -> FilterResult:
        """Explicit handoff: every decision -> Logger; only approved snapshots -> Analyst.
        logger: Logger instance (uses .filter_result) or a callable(module, event, data)."""
        res = self.check(snap)
        if hasattr(logger, "filter_result"):
            logger.filter_result(res.to_dict())
        else:
            logger(MODULE, "approved" if res.approved else "rejected", res.to_dict())
        if res.approved:
            to_analyst(_as_dict(snap), res)
        return res


# =====================================================================================
# Multi-market scanner gate (candidates from Scout's X-Perp scan). BTC check() unchanged.
# =====================================================================================

@dataclass
class ScanFilterConfig:
    # market-quality thresholds for candidates (alts trade wider/thinner than BTC)
    max_data_age_s: float = 15.0
    max_candle_age_s: float = 180.0
    max_future_skew_s: float = 5.0
    max_spread_bps: float = 15.0
    max_mark_mid_dev_bps: float = 75.0
    min_24h_volume_usd: float = 1_000_000.0
    depth_band_bps: float = 50.0
    min_depth_usd_per_side: float = 5_000.0
    min_candles: int = 30
    # size-aware checks
    depth_multiple: float = 3.0           # in-band depth on the entry side must be >= this x order notional
    taker_fee_rate: float = 0.0005        # per side; pass the account's real rate from /account/trade-fee
    hold_minutes: float = 60.0            # expected hold used for the funding estimate
    max_round_trip_cost_bps: float = 25.0 # fees + spread + slippage (entry and exit) + funding paid
    require_funding: bool = True          # funding is relevant for X-Perps; unknown funding => reject
    # overextension: how far the expected fill is beyond the breakout / entry reference
    max_extension_bps: float = 60.0
    max_extension_atr: float = 1.0        # in ATR(atr_period) of confirmed 1m candles
    atr_period: int = 14
    require_crypto: bool = True           # instCategory must be "1" (OKX: 1 = crypto)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ScanFilterConfig":
        d = d or {}
        out = {}
        for k, v in d.items():
            if k in cls.__dataclass_fields__:
                t = type(getattr(cls, k))
                out[k] = (str(v).lower() in ("1", "true", "yes")) if t is bool and isinstance(v, str) else t(v)
        return cls(**out)

    def base(self) -> FilterConfig:
        return FilterConfig(**{k: getattr(self, k) for k in FilterConfig.__dataclass_fields__})


def walk_book(levels: Any, size: float) -> Optional[tuple]:
    """Average fill price for `size` contracts walking levels best-first. None if the book can't fill it."""
    left, cost = size, 0.0
    for lv in levels or []:
        p, s = (_f(lv[0]), _f(lv[1])) if len(lv) > 1 else (None, None)
        if not p or not s or p <= 0 or s <= 0:
            continue
        take = min(left, s)
        cost += take * p
        left -= take
        if left <= 1e-12:
            return cost / size, p          # (avg px, worst px touched)
    return None


def atr(rows: list, period: int) -> Optional[float]:
    """Wilder-free simple ATR on sorted (ts,o,h,l,c,vol) rows."""
    if len(rows) < period + 1:
        return None
    trs = [max(h - l, abs(h - pc), abs(l - pc)) for (_, _, h, l, _, _), (_, _, _, _, pc, _) in
           zip(rows[1:], rows[:-1])]
    return sum(trs[-period:]) / period


def funding_cost_bps(funding: dict, side: str, now: int, hold_ms: float) -> Optional[tuple]:
    """Funding paid over the hold, in bps of notional (credits are ignored: forecasts can flip).
    OKX: positive fundingRate => longs pay at fundingTime; interval = nextFundingTime - fundingTime."""
    rate, t1, t2 = _f(funding.get("fundingRate")), _f(funding.get("fundingTime")), _f(funding.get("nextFundingTime"))
    if rate is None or t1 is None:
        return None
    interval = (t2 - t1) if t2 and t2 > t1 else 8 * 3600_000
    end = now + hold_ms
    n = 0 if t1 > end else 1 + int((end - t1) // interval)
    signed = rate * 1e4 * n * (1 if side == "LONG" else -1)
    return max(0.0, signed), n, rate


def _side(side: str) -> str:
    s = (side or "").upper()
    return {"BUY": "LONG", "SELL": "SHORT"}.get(s, s)


class ScanFilter:
    """FILTER for scanner candidates. check_candidate(snapshot, side, size_contracts, entry_ref_px)."""

    def __init__(self, config: ScanFilterConfig | dict | None = None,
                 clock: Callable[[], int] = lambda: int(time.time() * 1000)):
        self.cfg = config if isinstance(config, ScanFilterConfig) else ScanFilterConfig.from_dict(config)
        self.clock = clock
        self._base = Filter(self.cfg.base(), clock=clock)

    def check_candidate(self, snap: Any, side: str, size_contracts: float,
                        entry_ref_px: Optional[float] = None, taker_fee_rate: Optional[float] = None) -> FilterResult:
        c, now = self.cfg, self.clock()
        d = _as_dict(snap)
        base = self._base.check(d)
        R, M = list(base.reasons), dict(base.metrics)
        side = _side(side)
        M.update(side=side, size_contracts=size_contracts)
        inst = _as_dict(d.get("instrument"))

        if side not in ("LONG", "SHORT"):
            R.append(f"BAD_SIDE: {side!r}")
        cat = d.get("inst_category", inst.get("inst_category"))
        if c.require_crypto and str(cat) != "1":
            R.append(f"NOT_CRYPTO: instCategory={cat!r} (need '1')" if cat not in (None, "")
                     else "DATA_MISSING: inst_category")
        rule = inst.get("rule_type") or d.get("rule_type")
        M["rule_type"] = rule

        size = _f(size_contracts) or 0.0
        min_sz, lot = _f(inst.get("min_sz")) or 0.0, _f(inst.get("lot_sz")) or 0.0
        if size <= 0:
            R.append("SIZE_INVALID: intended size <= 0")
        elif min_sz and size < min_sz:
            R.append(f"BELOW_MIN_SIZE: {size} < minSz {min_sz}")
        elif lot and abs(round(size / lot) * lot - size) > lot * 1e-6:
            R.append(f"SIZE_NOT_LOT_MULTIPLE: {size} vs lotSz {lot}")

        bid, ask = _f(d.get("bid_px")), _f(d.get("ask_px"))
        if side in ("LONG", "SHORT") and size > 0 and inst and bid and ask and ask > bid:
            mid = (bid + ask) / 2
            entry_lv, exit_lv = (d.get("asks"), d.get("bids")) if side == "LONG" else (d.get("bids"), d.get("asks"))
            sgn = 1 if side == "LONG" else -1
            ent, ext = walk_book(entry_lv, size), walk_book(exit_lv, size)
            notional = size * (contract_usd(inst, mid) or 0)
            M["notional_usd"] = round(notional, 2)
            if ent is None or ext is None:
                R.append(f"INSUFFICIENT_DEPTH_FOR_SIZE: book can't fill {size} contracts "
                         f"({'entry' if ent is None else 'exit'} side)")
            else:
                ent_px, exit_px = ent[0], ext[0]
                entry_bps = sgn * (ent_px - mid) / mid * 1e4     # half spread + impact
                exit_bps = sgn * (mid - exit_px) / mid * 1e4
                fee = c.taker_fee_rate if taker_fee_rate is None else float(taker_fee_rate)
                fee_bps = 2 * abs(fee) * 1e4
                fund_bps = 0.0
                f = d.get("funding")
                fr = funding_cost_bps(_as_dict(f), side, now, c.hold_minutes * 60_000) if f else None
                if fr is None:
                    M["funding"] = "unknown"
                    if c.require_funding:
                        R.append("FUNDING_UNKNOWN: no fundingRate/fundingTime for this contract")
                else:
                    fund_bps, n, rate = fr
                    M.update(funding_rate=rate, funding_events_in_hold=n)
                total = entry_bps + exit_bps + fee_bps + fund_bps
                M.update(est_entry_px=round(ent_px, 10), est_exit_px=round(exit_px, 10),
                         entry_cost_bps=round(entry_bps, 3), exit_cost_bps=round(exit_bps, 3),
                         spread_cost_bps=round((ask - bid) / mid * 1e4, 3),
                         slippage_bps=round(entry_bps + exit_bps - (ask - bid) / mid * 1e4, 3),
                         fee_bps=round(fee_bps, 3), funding_cost_bps=round(fund_bps, 3),
                         round_trip_cost_bps=round(total, 3),
                         round_trip_cost_usd=round(notional * total / 1e4, 4))
                if total > c.max_round_trip_cost_bps:
                    R.append(f"COSTS_TOO_HIGH: round trip {total:.1f}bps > {c.max_round_trip_cost_bps:g}bps")
                # depth multiple on the entry side
                band = c.depth_band_bps / 1e4
                inb = (lambda p: p <= mid * (1 + band)) if side == "LONG" else (lambda p: p >= mid * (1 - band))
                dep = sum(_f(lv[1]) * contract_usd(inst, _f(lv[0])) for lv in entry_lv or []
                          if len(lv) > 1 and _f(lv[0]) and _f(lv[1]) and inb(_f(lv[0])))
                M["entry_side_depth_usd"] = round(dep, 2)
                if notional and dep < c.depth_multiple * notional:
                    R.append(f"THIN_BOOK_FOR_SIZE: entry-side depth ${dep:,.0f} < "
                             f"{c.depth_multiple:g}x order ${notional:,.0f}")
                # overextension from the breakout / entry reference
                ref = _f(entry_ref_px)
                if ref and ref > 0:
                    ext_bps = sgn * (ent_px - ref) / ref * 1e4
                    M["extension_bps"] = round(ext_bps, 2)
                    rows = sorted(r for r in (_candle(_as_dict(x) if not isinstance(x, (list, tuple)) else x)
                                              for x in d.get("candles") or [])
                                  if r and all(v is not None for v in r))
                    a = atr(rows, c.atr_period)
                    if a:
                        M["atr_1m"] = a
                        M["extension_atr"] = round(sgn * (ent_px - ref) / a, 3)
                    if ext_bps > c.max_extension_bps:
                        R.append(f"OVEREXTENDED: fill {ext_bps:.0f}bps past entry ref > {c.max_extension_bps:g}bps")
                    elif a and sgn * (ent_px - ref) / a > c.max_extension_atr:
                        R.append(f"OVEREXTENDED: fill {sgn * (ent_px - ref) / a:.2f} ATR past entry ref "
                                 f"> {c.max_extension_atr:g} ATR")

        R = list(dict.fromkeys(R))
        return FilterResult(base.snapshot_id, base.inst_id, not R, R, M, now)

    def run(self, candidates: list, to_analyst: Callable[[dict, FilterResult], Any], logger: Any) -> list:
        """candidates: [{"snapshot": snap, "side": ..., "size_contracts": ..., "entry_ref_px": ...}, ...]
        Every result -> Logger (module FILTER, event candidate_approved / candidate_rejected);
        only approved ones -> Analyst. Returns all results."""
        out = []
        for cand in candidates:
            res = self.check_candidate(cand.get("snapshot"), cand.get("side", ""), cand.get("size_contracts", 0),
                                       cand.get("entry_ref_px"), cand.get("taker_fee_rate"))
            ev = "candidate_approved" if res.approved else "candidate_rejected"
            if hasattr(logger, "log"):
                logger.log(MODULE, ev, ref=res.snapshot_id, inst_id=res.inst_id,
                           reasons=res.reasons, metrics=res.metrics)
            elif callable(logger):
                logger(MODULE, ev, res.to_dict())
            if res.approved:
                to_analyst(_as_dict(cand.get("snapshot")), res)
            out.append(res)
        return out
