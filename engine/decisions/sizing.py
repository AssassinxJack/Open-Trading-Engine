"""Position sizing with a cap ladder and a separate margin check (EXECUTOR and the scan tool use it).

Sizing rules:
  1. The cap is a share of current trading equity (equity in the contract's settlement currency).
     Start with the existing 8% cap and size normally inside it.
  2. Only when a valid signal fails *solely* because OKX's minimum order is bigger than the cap,
     try 20%, then at most 30%. At the first cap where the minimum order fits, use exactly the
     smallest valid quantity (minSz), never more.
  3. Leverage is never raised here. Stop-loss and liquidation rules are untouched (RISK).
  4. Before sending, the total position value must be inside the cap that was used, and the
     available margin must cover initial margin + fees for a round trip + a slippage buffer +
     a safety buffer. Otherwise the market is skipped with a reason.

    value_per_contract = ctVal * ctMult * price   (linear)
                       = ctVal * ctMult           (inverse)
    initial_margin     = gross_value / leverage
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

DEFAULT_LADDER = (0.08, 0.20, 0.30)


def _g(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def contract_value(spec: Any, price: float) -> float:
    ct_val, ct_mult = _f(_g(spec, "ct_val")), _f(_g(spec, "ct_mult"), 1.0) or 1.0
    if _g(spec, "ct_type", "linear") == "inverse":
        return ct_val * ct_mult
    return ct_val * ct_mult * price


def min_order_value(spec: Any, price: float) -> float:
    return _f(_g(spec, "min_sz")) * contract_value(spec, price)


def _round_lots(x: float, lot: float) -> float:
    return round(math.floor(x / lot + 1e-9) * lot, 10)


def plan_size(equity: float, price: float, spec: Any, ladder: Iterable[float] = DEFAULT_LADDER,
              leverage: float = 1.0, available_margin: Optional[float] = None, taker_fee_rate: float = 0.0005,
              slippage_buffer_bps: float = 20.0, margin_buffer_pct: float = 0.10,
              fee_round_trips: float = 1.0, max_value: float = 0.0) -> Dict[str, Any]:
    """Return a sizing plan. plan["sz"] == 0 means skip, with plan["reason"] and plan["code"].
    max_value > 0 (Demo only): the position value never goes above it, whatever the equity; the
    caps and the margin check stay as they are, so it can only make an order smaller."""
    ladder = [float(c) for c in ladder] or [0.08]
    lot, min_sz = _f(_g(spec, "lot_sz")), _f(_g(spec, "min_sz"))
    per_ct = contract_value(spec, price) if price > 0 else 0.0
    out: Dict[str, Any] = {"sz": 0.0, "cap_pct": None, "cap_value": None, "gross_value": 0.0, "equity": equity,
                           "price": price, "per_contract": per_ct, "min_sz": min_sz,
                           "min_order_value": min_sz * per_ct, "ladder": ladder, "raised": False,
                           "leverage": leverage, "fits": {}, "code": "", "reason": ""}
    if price <= 0 or per_ct <= 0 or lot <= 0 or min_sz <= 0:
        out.update(code="SPEC_UNAVAILABLE", reason="instrument spec or price unavailable")
        return out
    if equity <= 0:
        out.update(code="NO_EQUITY", reason="no trading equity in the settlement currency")
        return out
    for c in ladder:
        out["fits"][f"{c:.0%}"] = out["min_order_value"] <= equity * c + 1e-12
    if max_value > 0 and out["min_order_value"] > max_value + 1e-12:
        out.update(code="MIN_ORDER_ABOVE_MAX_CAP",
                   reason=(f"minimum order {min_sz:g} ct = {out['min_order_value']:.2f} is above the order limit "
                           f"{max_value:.2f}"))
        return out

    chosen = None
    base = ladder[0]
    cap = equity * base
    sz = _round_lots((min(cap, max_value) if max_value > 0 else cap) / per_ct, lot)
    max_mkt = _f(_g(spec, "max_mkt_sz"))
    if max_mkt > 0 and sz > max_mkt:
        sz = _round_lots(max_mkt, lot)
    if sz >= min_sz - 1e-12:
        chosen = (base, cap, sz)
    else:
        for c in ladder[1:]:
            if out["min_order_value"] <= equity * c + 1e-12:
                chosen = (c, equity * c, min_sz)          # smallest valid quantity only
                out["raised"] = True
                break
    if chosen is None:
        out.update(code="MIN_ORDER_ABOVE_MAX_CAP",
                   reason=(f"minimum order {min_sz:g} ct = {out['min_order_value']:.2f} is above the "
                           f"{ladder[-1]:.0%} cap ({equity * ladder[-1]:.2f}) of equity {equity:.2f}"))
        return out
    c, cap, sz = chosen
    gross = sz * per_ct
    out.update(cap_pct=c, cap_value=cap, gross_value=gross)
    if gross > cap + 1e-9:  # defensive: never send above the cap that was used
        out.update(sz=0.0, code="ABOVE_CAP", reason=f"position value {gross:.2f} is above the {c:.0%} cap {cap:.2f}")
        return out

    lev = max(float(leverage or 1.0), 1.0)
    need = gross / lev + gross * taker_fee_rate * 2 * fee_round_trips + gross * slippage_buffer_bps / 1e4
    need *= 1 + margin_buffer_pct
    out["margin_needed"] = need
    out["available_margin"] = available_margin
    if available_margin is not None and available_margin + 1e-12 < need:
        out.update(code="INSUFFICIENT_MARGIN",
                   reason=(f"available margin {available_margin:.2f} is below {need:.2f} needed "
                           f"(margin at {lev:g}x, fees, slippage buffer and {margin_buffer_pct:.0%} safety buffer)"))
        return out
    out["sz"] = sz
    out["code"] = "OK_RAISED_CAP" if out["raised"] else "OK"
    out["reason"] = (f"{sz:g} ct = {gross:.2f} inside the {c:.0%} cap {cap:.2f}" +
                     (f" and the order limit {max_value:.2f}" if 0 < max_value < cap else "") +
                     (" (cap raised only because the minimum order did not fit 8%; smallest valid size used)"
                      if out["raised"] else ""))
    return out


def settlement_currency(inst_id: str, listed_currency: str, account_config: dict) -> str:
    if "-USD_UM_" in inst_id:
        selected = account_config.get("settleCcy")
        if selected in ("USD", "USDC", "USDG"):
            return selected
    return listed_currency


def settle_balance(balance_rows: list, settle_ccy: str) -> Dict[str, Optional[float]]:
    """Trading equity and available margin for one settlement currency from GET /api/v5/account/balance."""
    row = (balance_rows or [{}])[0] or {}
    for d in row.get("details") or []:
        if str(d.get("ccy", "")).upper() == str(settle_ccy or "").upper():
            eq = _f(d.get("eq"))
            avail = d.get("availEq") if d.get("availEq") not in (None, "") else d.get("availBal")
            return {"equity": eq, "available": _f(avail), "ccy": d.get("ccy"), "total_eq_usd": _f(row.get("totalEq"))}
    return {"equity": 0.0, "available": 0.0, "ccy": settle_ccy, "total_eq_usd": _f(row.get("totalEq"))}
