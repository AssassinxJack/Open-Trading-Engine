"""EXECUTOR: the only module that opens positions.

Opens ONE position at a time, and only when FILTER, ANALYST and RISK have all approved the
SAME fresh signal. Sizing treats the PDF's 8% rule as a cap on GROSS position value:

    gross_value(sz) = sz * ctVal * ctMult * price        (linear, e.g. BTC-USDT-SWAP)
                    = sz * ctVal * ctMult                (inverse, value already in USD)
    sz = floor(0.08 * equity / value_per_contract / lotSz) * lotSz

Leverage only changes margin, never gross value, so higher leverage never raises the size.
If even minSz is above the cap the trade is skipped.

Duplicate protection (survives restarts):
  * clOrdId is derived from the signal id, so a re-sent request is rejected by OKX (51016);
  * the pending entry is written to the state file BEFORE the POST, and every used signal id
    is remembered; on restart `reconcile()` looks the clOrdId up on OKX instead of re-placing.

Every confirmed fill (partials included, cumulative accFillSz) is handed to RISK through the
`on_fill` callback and logged.

OKX endpoints (https://my.okx.com/docs-v5/en/): GET /api/v5/account/config, GET
/api/v5/account/balance, GET /api/v5/account/positions, POST /api/v5/account/set-leverage,
POST /api/v5/trade/order, GET /api/v5/trade/order, POST /api/v5/trade/cancel-order.
Exits (stop and emergency close) belong to RISK.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional

try:
    from .okx_client import OkxError
    from .risk import ALGO_PREFIX, compute_required_stop, round_to_tick
    from .sizing import plan_size, settle_balance
except ImportError:  # flat layout (py bot.py)
    from okx_client import OkxError
    from risk import ALGO_PREFIX, compute_required_stop, round_to_tick
    from sizing import plan_size, settle_balance

TERMINAL_STATES = ("filled", "canceled", "mmp_canceled")
# the owner's entry choice at Live's Start. A limit entry is a post-only order at the best bid (a sell: the best
# ask), as the paper lab's limit accounts rest; after this long, what did not fill is cancelled. It rests outside the
# scan: it stays the market's pending_entry, and settle_pending follows it (the risk monitor every pass, the scan).
# The stop guarantee comes from RISK, not from OKX's attached stop: every fill, also a part, reaches RISK at once
# (on_fill) and RISK puts a stop on the filled size; a position RISK finds without a stop gets one in the same pass.
WORST_FILL = 0.005   # a market order can fill this far from the price it was judged on (the spread limit); beyond it RISK pulls the stop in after the fill
ENTRY_REST_S = {"limit1": 60.0, "limit5": 300.0}
ENTRY_CHOICES = ("market", *ENTRY_REST_S)
CANCEL_RETRY_S = 30.0   # a cancel that failed (network) is sent again while OKX still shows the order
# an entry OKX says it does not know is released only on OKX's own books: at least ABSENT_LOOKS "not found"
# answers over ABSENT_S, then no fill with its clOrdId and not among the open orders. A timer and one miss are not enough.
ABSENT_LOOKS, ABSENT_S = 3, 300
FILLS_DAYS, HISTORY_DAYS = 3, 90   # OKX: /trade/fills holds about 3 days, /trade/fills-history 3 months
PAGE = 100                         # OKX's largest page; a full page means there may be more
LONG, SHORT = "LONG", "SHORT"


@dataclass
class FillReport:
    """EXECUTOR -> RISK handoff for every confirmed (possibly partial) fill."""
    inst_id: str
    ord_id: str
    cl_ord_id: str
    signal_id: str
    side: str            # buy / sell
    pos_side: str        # long / short: direction of the position being opened
    acc_fill_sz: float   # cumulative filled contracts on this entry order
    new_fill_sz: float   # contracts filled since the previous report
    avg_px: float
    state: str           # partially_filled / filled / canceled
    fee: float = 0.0     # cumulative, OKX sign convention (negative = paid)
    fee_ccy: str = ""
    final: bool = False  # True when the entry order reached a terminal state
    pos_side_param: str = "net"   # OKX's posSide of the position (long/short in hedge mode), before OKX lists it
    fill_time: str = ""   # OKX's own time of the order's latest fill (ms)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExecResult:
    status: str          # placed / skipped / duplicate / rejected / error
    reason: str
    cl_ord_id: str = ""
    ord_id: str = ""
    sz: float = 0.0
    filled: float = 0.0


def _g(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _order_id(value: Any) -> str:
    # Older pending intents may contain the string produced by str(None) on submission.
    return "" if value in (None, "None") else str(value)


def exact_stop_problem(plan, side, price, tick, risk_cfg):
    """Reject an exact-level intent if the current price, stop cap or exchange grid would change it."""
    if not isinstance(plan, dict) or plan.get("side") != side or side not in ("long", "short"):
        return "the exact protected plan does not match the order side"
    pin = plan.get("policy_id")
    cutoff, deadline = plan.get("cutoff_ms"), plan.get("deadline_ms")
    if (not isinstance(pin, str) or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin)
            or type(cutoff) is not int or type(deadline) is not int or not 0 < cutoff < deadline):
        return "the exact exit policy or deadline is missing"
    stop, target = _f(plan.get("stop"), math.nan), plan.get("target")
    sign = 1 if side == "long" else -1
    dist = sign * (price - stop)
    if not all(math.isfinite(x) and x > 0 for x in (price, tick, stop, dist)):
        return "the exact stop is absent, unrepresentable or on the wrong side of the price"
    cap = min(_f(risk_cfg.get("initial_stop_pct")), _f(risk_cfg.get("first_stop_cap_pct") or 1))
    if dist / price > cap:
        return "the exact stop exceeds the current Live stop cap"
    if not math.isclose(round_to_tick(stop, tick, side), stop, rel_tol=0, abs_tol=tick * 1e-8):
        return "the exact stop is not on the exchange tick grid"
    if target is not None:
        target = _f(target, math.nan)
        if not math.isfinite(target) or target <= 0 or sign * (target - price) <= 0:
            return "the exact target is not on the profitable side of the price"
        if not math.isclose(round_to_tick(target, tick, side), target, rel_tol=0, abs_tol=tick * 1e-8):
            return "the exact target is not on the exchange tick grid"
    return None


def cl_ord_id_for(signal_id: str, prefix: str = "ex") -> str:
    """Deterministic, OKX-legal client order id (alphanumeric, <= 32 chars)."""
    h = hashlib.sha256(signal_id.encode()).hexdigest()[:24]
    return (prefix + h)[:32]


def size_contracts(equity: float, price: float, spec: Any, cap_pct: float) -> tuple[float, float, float, str]:
    """Returns (sz, gross_value, cap_value, reason). sz == 0 means skip."""
    cap = max(0.0, equity) * cap_pct
    ct_type = _g(spec, "ct_type", "linear")
    ct_val, ct_mult = _f(_g(spec, "ct_val")), _f(_g(spec, "ct_mult"), 1.0) or 1.0
    lot, min_sz = _f(_g(spec, "lot_sz")), _f(_g(spec, "min_sz"))
    if price <= 0 or ct_val <= 0 or lot <= 0 or min_sz <= 0:
        return 0.0, 0.0, cap, "instrument spec or price unavailable"
    per_ct = ct_val * ct_mult if ct_type == "inverse" else ct_val * ct_mult * price
    lots = math.floor((cap / per_ct) / lot + 1e-9)
    sz = round(lots * lot, 10)
    max_mkt = _f(_g(spec, "max_mkt_sz"))
    if max_mkt > 0 and sz > max_mkt:
        sz = round(math.floor(max_mkt / lot + 1e-9) * lot, 10)
    if sz < min_sz - 1e-12:
        return 0.0, min_sz * per_ct, cap, (f"minimum order {min_sz} ct = {min_sz * per_ct:.2f} gross "
                                           f"exceeds {cap_pct:.0%} cap {cap:.2f}")
    return sz, sz * per_ct, cap, "ok"


class Executor:
    MODULE = "EXECUTOR"

    def __init__(self, client, settings: Dict[str, Any], logger=None, state=None,
                 on_fill: Optional[Callable[[FillReport], None]] = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self.client = client
        inst, ex = settings["instrument"], settings.get("executor", {})
        self.inst_id: str = inst["inst_id"]
        self.inst_type: str = inst.get("inst_type", "SWAP").upper()
        self.td_mode: str = inst.get("td_mode", "cross")
        self.leverage = inst.get("leverage", 3)
        self.cap_pct = float(ex.get("max_position_pct_of_equity", 0.08))
        sz_cfg = settings.get("sizing", {}) or {}
        ladder = [float(c) for c in (sz_cfg.get("cap_ladder") or [self.cap_pct, 0.20, 0.30])]
        ladder[0] = self.cap_pct                      # the existing cap always comes first
        self.cap_ladder = [c for c in ladder if c <= 0.30 + 1e-12] or [self.cap_pct]   # hard ceiling 30%
        self.slippage_buffer_bps = float(sz_cfg.get("slippage_buffer_bps", 20.0))
        self.margin_buffer_pct = float(sz_cfg.get("margin_buffer_pct", 0.10))
        self.fee_round_trips = float(sz_cfg.get("fee_buffer_round_trips", 1.0))
        # Demo only: practice money is far more than Live's, so its orders are held to a size the books can fill
        self.max_order_value = float(sz_cfg.get("demo_max_order_usd") or 0) if settings.get("env") == "demo" else 0.0
        self.taker_fee_rate = float(ex.get("taker_fee_rate", 0.0005))
        self.max_signal_age_s = float(ex.get("max_signal_age_s", 20))
        self.fill_poll_s = float(ex.get("fill_poll_s", 1.0))
        self.fill_timeout_s = float(ex.get("fill_timeout_s", 30))
        self.entry = str(ex.get("entry") or "market")   # market, limit1 or limit5 (the choice at Start)
        self.risk_cfg = settings.get("risk") or {}
        self.logger, self.state, self.on_fill = logger, state, on_fill
        self.clock, self.sleep = clock, sleep
        self.pos_mode: Optional[str] = None   # net_mode / long_short_mode
        self._reported: Dict[str, float] = {}
        self._settle_lock = threading.RLock()   # the risk monitor and the scan both follow a resting entry
        self._final_sent: set = set()
        self.lookups = 0
        self._logged: Dict[str, tuple] = {}   # the fill reports already logged (cid -> (acc, final))
        self.cap: Optional[int] = None   # the desk's limit on self.lookups for one follow-up (None: no limit)

    # ------------------------------------------------------------------ helpers
    def _log(self, event: str, **data: Any) -> None:
        if self.logger is not None:
            self.logger.log(self.MODULE, event, ref=data.get("cl_ord_id") or data.get("signal_id"), **data)

    def _order_log(self, action: str, ord_id: str = "", cl_ord_id: str = "", **data: Any) -> None:
        if self.logger is not None and hasattr(self.logger, "order"):
            self.logger.order(action, ord_id or None, cl_ord_id or None, **data)
        else:
            self._log(f"order_{action}", ord_id=ord_id, cl_ord_id=cl_ord_id, **data)

    def _now_ms(self) -> int:
        return int(self.clock() * 1000)

    def _used(self) -> List[str]:
        return list(self.state.get("used_signal_ids", []) or []) if self.state else []

    def _mark_used(self, signal_id: str) -> None:
        if self.state is not None:
            used = self._used()
            if signal_id not in used:
                used.append(signal_id)
            self.state.set("used_signal_ids", used[-500:])

    # ------------------------------------------------------------------ account
    def load_account_config(self) -> str:
        rows = self.client.get("/api/v5/account/config", {}, auth=True)
        self.pos_mode = (rows[0].get("posMode") if rows else None) or "net_mode"
        return self.pos_mode

    def ensure_leverage(self) -> None:
        """Set the configured leverage (the dashboard's 3x / 5x / 10x) for this contract and margin mode, up or
        down. Live first reads OKX and leaves a contract alone that is already at exactly that leverage."""
        if getattr(self.client, "env", "demo") == "live":
            rows = self.client.get("/api/v5/account/leverage-info",
                                   {"instId": self.inst_id, "mgnMode": self.td_mode}, auth=True) or []
            if rows and all(_f(r.get("lever")) == float(self.leverage) for r in rows):
                return
        sides = ["long", "short"] if (self.td_mode == "isolated" and self.pos_mode == "long_short_mode") else [None]
        for ps in sides:
            body = {"instId": self.inst_id, "lever": str(self.leverage), "mgnMode": self.td_mode}
            if ps:
                body["posSide"] = ps
            self.client.post("/api/v5/account/set-leverage", body)
        self._log("leverage_set", inst_id=self.inst_id, lever=self.leverage, mgn_mode=self.td_mode)

    def equity_usd(self) -> float:
        rows = self.client.get("/api/v5/account/balance", {}, auth=True)
        return _f(rows[0].get("totalEq")) if rows else 0.0

    def account_funds(self, spec: Any, rows: Optional[List[Any]] = None) -> Dict[str, Any]:
        """Trading equity and available margin in the contract's settlement currency. When OKX returns no
        per-currency details (older fake exchanges), totalEq is used and the margin check is skipped.
        rows: an already fetched GET /api/v5/account/balance answer (one call per scan for many markets)."""
        rows = rows if rows is not None else self.client.get("/api/v5/account/balance", {}, auth=True)
        if getattr(self.client, "env", None) == "live" or (rows and (rows[0] or {}).get("details")):
            return settle_balance(rows, _g(spec, "settle_ccy", ""))
        return {"equity": _f(rows[0].get("totalEq")) if rows else 0.0, "available": None,
                "ccy": _g(spec, "settle_ccy", ""), "total_eq_usd": _f(rows[0].get("totalEq")) if rows else 0.0}

    def plan(self, spec: Any, price: float, funds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        funds = funds or self.account_funds(spec)
        p = plan_size(funds["equity"], price, spec, self.cap_ladder, leverage=float(self.leverage or 1),
                      available_margin=funds.get("available"), taker_fee_rate=self.taker_fee_rate,
                      slippage_buffer_bps=self.slippage_buffer_bps, margin_buffer_pct=self.margin_buffer_pct,
                      fee_round_trips=self.fee_round_trips, max_value=self.max_order_value)
        p["settle_ccy"] = funds.get("ccy")
        return p

    def attached_stop_px(self, pos_side: str, price: float, spec: Any) -> Optional[str]:
        """Initial stop for the entry order by RISK's own rule (entry -/+ initial distance, rounded toward the
        protective side). None when the risk settings or the price cannot produce one."""
        tick = _f(_g(spec, "tick_sz"))
        try:
            px = compute_required_stop(pos_side, price, price, self.risk_cfg, tick=tick)["required"]
        except (KeyError, TypeError, ValueError):
            return None
        if not price or price <= 0 or px <= 0:
            return None
        return format(Decimal(str(px)).quantize(Decimal(str(tick))), "f") if tick > 0 else f"{px:g}"

    def own_attached_stop(self, pos_side, price, spec, pct):
        """The trade's own first stop from the price of now, and from the worst fill reckoned with (WORST_FILL) still inside the desk's limit.
        After the fill RISK sets it from the real price; it only ever comes closer."""
        limit = min(_f(self.risk_cfg.get("initial_stop_pct")), _f(self.risk_cfg.get("first_stop_cap_pct") or 1))
        if not (type(pct) is float and 0 < pct <= limit):
            return None, "the trade's own stop is not inside the desk's limit"
        sign = 1 if pos_side == "long" else -1
        away = min(pct, sign * (1 - (1 + sign * WORST_FILL) * (1 - sign * limit)))
        tick = _f(_g(spec, "tick_sz"))
        px = round_to_tick(price * (1 - sign * away), tick, pos_side)
        return (format(Decimal(str(px)).quantize(Decimal(str(tick))), "f") if tick > 0 else f"{px:g}"), None

    def exact_attached_stop(self, signal, cid, pos_side, price, spec):
        """Only an already persisted, order-scoped B277 intent can supply an absolute attached stop."""
        plan = (_g(signal, "components") or {}).get("exit") or {}
        exact = plan.get("exact_b277")
        saved = self.state.get("next_exit") if self.state is not None else None
        basis = plan.get("compass_target_basis")
        saved_plan = (saved or {}).get("cfg") or {}
        if (basis or plan.get("compass_exit") == "auto_bodem"
                or saved_plan.get("compass_target_basis") and saved.get("cl_ord_id") == cid):
            if (not basis or not saved or saved.get("cl_ord_id") != cid or saved_plan != plan
                    or getattr(self.state, "save_error", None) or self.entry != "market" or basis["side"] != pos_side):
                return None, "the Compass target evidence is not saved for this market entry"
        if exact is None and not (saved and saved.get("cl_ord_id") == cid
                                  and (saved.get("cfg") or {}).get("exact_b277") is not None):
            if own := plan.get("attach_stop_pct"):   # the trade's own stop goes along, so it stands there also when this PC dies now
                return self.own_attached_stop(pos_side, price, spec, own)
            return self.attached_stop_px(pos_side, price, spec), None
        if (not saved or saved.get("cl_ord_id") != cid or saved.get("cfg") != plan
                or getattr(self.state, "save_error", None) or self.entry != "market"):
            return None, "the exact protected entry intent is not saved or is not market entry"
        problem = exact_stop_problem(exact, pos_side, price, _f(_g(spec, "tick_sz")), self.risk_cfg)
        if problem:
            return None, problem
        return format(Decimal(str(exact["stop"])), "f"), None

    def open_positions(self) -> List[Dict[str, Any]]:
        rows = self.client.get("/api/v5/account/positions",
                               {"instType": self.inst_type, "instId": self.inst_id}, auth=True)
        return [r for r in rows or [] if abs(_f(r.get("pos"))) > 0]

    def has_open_position(self) -> bool:
        return bool(self.open_positions())

    # ------------------------------------------------------------------ gate
    def check_approvals(self, signal: Any, approvals: Dict[str, Any]) -> Optional[str]:
        """Returns None if FILTER, ANALYST and RISK all approved this exact, fresh signal."""
        sid, snap_ts = _g(signal, "signal_id"), _g(signal, "snapshot_ts")
        action = _g(signal, "action")
        if action not in (LONG, SHORT):
            return f"signal action {action} is not a trade"
        now = self._now_ms()
        created = _g(signal, "created_ts") or _g(signal, "created_at_ms") or 0
        for label, ts in (("signal", created), ("snapshot", snap_ts or 0)):
            if not ts or now - int(ts) > self.max_signal_age_s * 1000:
                return f"{label} is stale or missing timestamp (max {self.max_signal_age_s:.0f}s)"
        for mod in ("FILTER", "ANALYST", "RISK"):
            a = approvals.get(mod)
            if a is None:
                return f"missing {mod} approval"
            if not _g(a, "approved"):
                return f"{mod} did not approve: {_g(a, 'reason', '')}"
            if _g(a, "signal_id") != sid:
                return f"{mod} approval refers to a different signal"
            if _g(a, "snapshot_ts") is not None and _g(a, "snapshot_ts") != snap_ts:
                return f"{mod} approval refers to a different snapshot"
            at = _g(a, "at_ms") or 0
            if not at or now - int(at) > self.max_signal_age_s * 1000:
                return f"{mod} approval is stale"
        return None

    # ------------------------------------------------------------------ entry
    def try_enter(self, signal: Any, approvals: Dict[str, Any], spec: Any, price: float,
                  *, still: Optional[Callable[[], Optional[str]]] = None, deadline_ms: Optional[int] = None) -> ExecResult:
        """still (B449, an engine model's trade): asked after everything else, right before sending: why not, or None. deadline_ms: not sent from then on."""
        sid = str(_g(signal, "signal_id"))
        cid = cl_ord_id_for(sid)
        why = self.check_approvals(signal, approvals)
        if why:
            self._order_log("skipped", cl_ord_id=cid, signal_id=sid, reason=why)
            return ExecResult("skipped", why, cid)
        if sid in self._used():
            self._order_log("duplicate_skipped", cl_ord_id=cid, signal_id=sid, reason="signal already used")
            return ExecResult("duplicate", "signal already used", cid)
        if self.state is not None and self.state.get("pending_entry"):
            r = "an entry order is still being reconciled"
            self._order_log("duplicate_skipped", cl_ord_id=cid, signal_id=sid, reason=r)
            return ExecResult("duplicate", r, cid)
        if self.state is not None and self.state.get("close_order"):
            r = "an exit is in progress"
            self._order_log("skipped", cl_ord_id=cid, signal_id=sid, reason=r)
            return ExecResult("skipped", r, cid)
        if self.has_open_position():
            r = "one position already open"
            self._order_log("skipped", cl_ord_id=cid, signal_id=sid, reason=r)
            return ExecResult("skipped", r, cid)

        plan = self.plan(spec, price)
        equity, sz, gross, cap = plan["equity"], plan["sz"], plan["gross_value"], plan["cap_value"]
        if sz <= 0:
            self._mark_used(sid)
            self._order_log("skipped_min_size" if plan["code"] == "MIN_ORDER_ABOVE_MAX_CAP" else "skipped_sizing",
                            cl_ord_id=cid, signal_id=sid, reason=plan["reason"], code=plan["code"],
                            equity=equity, cap=cap, min_gross=plan["min_order_value"],
                            available_margin=plan.get("available_margin"), margin_needed=plan.get("margin_needed"))
            return ExecResult("skipped", plan["reason"], cid)
        if plan["raised"]:
            self._log("cap_raised", cl_ord_id=cid, signal_id=sid, cap_pct=plan["cap_pct"], sz=sz,
                      gross_value=gross, reason=plan["reason"])

        if self.pos_mode is None:
            self.load_account_config()
        action = _g(signal, "action")
        side = "buy" if action == LONG else "sell"
        pos_side = "long" if action == LONG else "short"
        rest = ENTRY_REST_S.get(self.entry)
        px = None
        if rest:   # at the best bid (a sell: the best ask), as OKX gives it right now
            try:
                px = ((self.client.get("/api/v5/market/ticker", {"instId": self.inst_id}) or [{}])[0]
                      .get("bidPx" if side == "buy" else "askPx"))
            except Exception:  # noqa: BLE001  no price: no limit entry, never a market order in its place
                px = None
            if not _f(px):
                why_px = "no best bid/ask for the limit entry"
                self._order_log("skipped", cl_ord_id=cid, signal_id=sid, reason=why_px)
                return ExecResult("skipped", why_px, cid)
        body = {"instId": self.inst_id, "tdMode": self.td_mode, "side": side, "ordType": "post_only" if rest else "market",
                "sz": f"{sz:g}", "clOrdId": cid, "tag": "sixroledesk", **({"px": str(px)} if rest else {})}
        if self.pos_mode == "long_short_mode":
            body["posSide"] = pos_side
        stop_px, exact_problem = self.exact_attached_stop(signal, cid, pos_side, price, spec)
        if exact_problem:
            self._order_log("rejected", cl_ord_id=cid, signal_id=sid, reason=exact_problem)
            return ExecResult("rejected", exact_problem, cid, sz=sz)
        edge = [price] + ([_f(px)] if rest else [])   # the reference price and the limit's own price
        trig = _f(stop_px, math.nan)   # round 3: none, 0, NaN, not a number or the wrong side: never an order
        if not (math.isfinite(trig) and trig > 0 and (trig < min(edge) if side == "buy" else trig > max(edge))):
            # never an entry without its exchange stop on the protective side of the price
            why_stop = "no exchange stop can be attached to the entry"
            self._order_log("rejected", cl_ord_id=cid, signal_id=sid, reason=why_stop, stop_px=stop_px)
            return ExecResult("rejected", why_stop, cid, sz=sz)
        # OKX places this stop itself the moment the entry fills, so a crash right after sending can never
        # leave the position unprotected. RISK adopts it (same rskstop prefix) and trails it as usual.
        body["attachAlgoOrds"] = [{"attachAlgoClOrdId": (ALGO_PREFIX + cid[2:])[:32], "slTriggerPx": stop_px,
                                   "slOrdPx": "-1", "slTriggerPxType": "mark"}]

        # Persist intent BEFORE sending so a crash mid-request can never cause a second order.
        if self.state is not None:
            self.state.set("pending_entry", {"cl_ord_id": cid, "signal_id": sid, "side": side,
                                             "pos_side": pos_side, "sz": sz, "placed_ms": self._now_ms(),
                                             **({"rest_until_ms": self._now_ms() + int(rest * 1000)} if rest else {})})
            if getattr(self.state, "save_error", None):   # intent not on disk: a crash could repeat it, so no order
                self.state.set("pending_entry", None)
                self._order_log("rejected", cl_ord_id=cid, signal_id=sid, error=f"state not saved: {self.state.save_error}")
                return ExecResult("rejected", f"state file cannot be saved ({self.state.save_error})", cid, sz=sz)
        try:   # whatever fails after this point, the intent stays followed (see _followed)
            self._mark_used(sid)
            why = still() if still else None
            if why is None and deadline_ms is not None and self._now_ms() >= deadline_ms:
                why = "the round ran past its minute"
            if why:
                self.state.set("pending_entry", None)
                self._order_log("skipped", cl_ord_id=cid, signal_id=sid, reason=why)
                return ExecResult("expired", why, cid)
            try:
                data = self.client.post("/api/v5/trade/order", body, **({"exp_time_ms": deadline_ms} if deadline_ms is not None else {}))
            except OkxError as e:
                if e.s_code == "51016":   # clOrdId already exists: the earlier request did reach OKX
                    self._order_log("duplicate_skipped", cl_ord_id=cid, signal_id=sid, reason="OKX 51016")
                    return self._resting(cid, sz) if rest else self._track(cid, sid, side, pos_side, sz)
                if e.outcome_unknown:   # no verdict (a proxy's 502, OKX 50001/50004/50013/50026): followed
                    self._order_log("unknown", cl_ord_id=cid, signal_id=sid, error=str(e))
                    return self._resting(cid, sz) if rest else self._track(cid, sid, side, pos_side, sz)
                if self.state is not None:
                    self.state.set("pending_entry", None)
                self._order_log("rejected", cl_ord_id=cid, signal_id=sid, error=str(e))
                return ExecResult("rejected", str(e), cid, sz=sz)
            except Exception as e:  # noqa: BLE001  network: outcome unknown, keep pending for reconcile
                self._order_log("unknown", cl_ord_id=cid, signal_id=sid, error=f"{type(e).__name__}: {e}")
                return self._resting(cid, sz) if rest else self._track(cid, sid, side, pos_side, sz)

            ord_id = _order_id(data[0].get("ordId")) if data else ""
            pend = self.state.get("pending_entry") if self.state is not None else None
            if pend and pend.get("cl_ord_id") == cid and ord_id:   # round 3: OKX's own id is kept with the intent
                self.state.set("pending_entry", {**pend, "ord_id": ord_id})
            self._order_log("placed", ord_id=ord_id, cl_ord_id=cid, signal_id=sid, side=side, pos_side=pos_side,
                            sz=sz, gross_value=gross, cap=cap, cap_pct=plan["cap_pct"], equity=equity,
                            score=_g(signal, "score"), ord_type=body["ordType"], **({"px": body["px"], "rest_s": rest} if rest else {}))
            return self._resting(cid, sz, ord_id) if rest else self._track(cid, sid, side, pos_side, sz)
        finally:
            self._followed(cid)

    def _resting(self, cid: str, sz: float, ord_id: str = "") -> ExecResult:
        """A limit entry's first look, then back to the scan; settle_pending follows it from here."""
        st = self.settle_pending() or "unknown"
        return ExecResult("placed", f"resting on the book ({st})", cid, ord_id, sz, self._reported.get(cid, 0.0))

    def settle_pending(self) -> Optional[str]:
        """Follows a resting limit entry outside the scan; the risk monitor calls it every pass, the scan before it
        decides. It reads the order, hands every (partial) fill to RISK at once (on_fill), cancels the order once its
        time is up (once; a cancel that races a fill fails at OKX, and the next look books the fill), and clears it
        when OKX calls it done. Returns the order's state, or None when no limit entry rests.
        it also follows a market entry whose outcome was unknown (unknown_ms): due at once, so one OKX shows
        still open is cancelled (with the same retry); it stays pending, holding its slot, until OKX ends it.
        A settled Compass fill without an average stays pending for one fill timeout to recover the price."""
        with self._settle_lock:
            pend = self.state.get("pending_entry") if self.state is not None else None
            if not pend or not (pend.get("rest_until_ms") or pend.get("unknown_ms") or pend.get("average_until_ms")):
                return None
            average_until = pend.get("average_until_ms")
            if average_until and self._now_ms() >= average_until:
                self.state.set("pending_entry", None)
                return "cleared"  # An earlier validated terminal row already settled the size.
            if not self._room():   # the desk's lookup budget for this pass is used up
                return "unknown"
            cid = pend["cl_ord_id"]
            try:
                o = self._query(cid)
            except Exception as e:  # noqa: BLE001  asked again at the next pass
                self._log("fill_poll_error", cl_ord_id=cid, error=f"{type(e).__name__}: {e}")
                return "unknown"
            if o is None:
                return "unknown" if average_until else self._not_found(pend)
            accepted, _ = self._emit(o, cid, pend["signal_id"], pend["side"], pend["pos_side"])
            if not accepted:
                return "unknown"
            st = o.get("state", "")
            if st in TERMINAL_STATES:
                return st
            pend = self.state.get("pending_entry")  # Keep the validated ID and any reset absence evidence.
            now = self._now_ms()   # its time is up: cancel, and again every CANCEL_RETRY_S while OKX still shows it
            due = int(pend.get("rest_until_ms") or 0)
            if now >= due and now - int(pend.get("cancel_ms") or 0) >= CANCEL_RETRY_S * 1000:
                why = pend.get("cancel_why") or (
                    f"limit entry not filled within {(due - int(pend['placed_ms'])) / 1000:g} s" if due
                    else "an entry whose outcome was unknown is still open")
                try:
                    self.client.post("/api/v5/trade/cancel-order", {"instId": self.inst_id, "clOrdId": cid})
                    self._order_log("canceled", ord_id=o.get("ordId", ""), cl_ord_id=cid, reason=why)
                except Exception as e:  # noqa: BLE001  it may have filled first: the next look tells
                    self._log("cancel_failed", cl_ord_id=cid, error=str(e))
                self.state.set("pending_entry", {**pend, "cancel_ms": now})
            return st

    def _not_found(self, pend: Dict[str, Any]) -> str:
        """OKX does not know the order. B245 round 2: one answer (also after a minute) is no evidence: its order and
        position reads can lag. Released (never re-sent) only after ABSENT_LOOKS such answers over ABSENT_S, when OKX's
        fills show none for its clOrdId and its open orders do not list it; until then the intent, its slot and every
        stop stay."""
        now, cid = self._now_ms(), pend["cl_ord_id"]
        misses, since = int(pend.get("misses") or 0) + 1, int(pend.get("missing_ms") or now)
        if (misses >= ABSENT_LOOKS and now - since >= ABSENT_S * 1000
                and self._absent(cid, int(pend.get("placed_ms") or 0), _order_id(pend.get("ord_id")))):
            self.state.set("pending_entry", None)
            self._order_log("reconciled", cl_ord_id=cid, result="entry not on OKX's books; cleared, not re-sent")
            return "cleared"
        self.state.set("pending_entry", {**pend, "misses": misses, "missing_ms": since})
        return "unknown"

    def _absent(self, cid: str, placed_ms: int, ord_id: str = "") -> bool:
        """OKX's own books show the order nowhere: no fill with its clOrdId since it was placed and not among the open
        orders. B245 round 3: only a complete answer counts: every page read (until one is not full), from
        /trade/fills-history once the order is older than /trade/fills keeps; else no proof, the order stays held."""
        age_days = (self._now_ms() - placed_ms) / 86_400_000
        if age_days >= HISTORY_DAYS - 1:   # older than OKX keeps fills: absence cannot be proven
            return False
        fills = "/api/v5/trade/fills" if age_days < FILLS_DAYS - 0.5 else "/api/v5/trade/fills-history"
        q = {"instType": self.inst_type, "instId": self.inst_id}
        try:
            done = self._pages(fills, {**q, "begin": str(placed_ms - 60_000)}, "billId")
            still = None if done is None else self._pages("/api/v5/trade/orders-pending", q, "ordId")
        except Exception as e:  # noqa: BLE001  no answer: no evidence, kept
            self._log("fill_poll_error", cl_ord_id=cid, error=f"{type(e).__name__}: {e}")
            return False
        return still is not None and not any(r.get("clOrdId") == cid or (ord_id and r.get("ordId") == ord_id)
                                             for r in done + still)

    def _pages(self, path: str, q: Dict[str, Any], key: str) -> Optional[List[Dict[str, Any]]]:
        """Every row of an OKX list, newest first, page by page (after = the last row's key). None when the lookup
        budget or a missing key stops it before the last page: then the answer is not complete."""
        rows: List[Dict[str, Any]] = []
        after = None
        while self._room():
            self.lookups += 1
            page = self.client.get(path, {**q, "limit": str(PAGE), **({"after": after} if after else {})},
                                   auth=True) or []
            rows += page
            if len(page) < PAGE:
                return rows
            after = page[-1].get(key)
            if not after:
                return None
        return None

    def _room(self, n: int = 1) -> bool:
        return self.cap is None or self.lookups + n <= self.cap

    def cancel_resting(self, why: str) -> Optional[str]:
        """Ends a resting limit entry now (a restart, the bot stops, new entries are blocked): its time is up
        at once, so settle_pending cancels it, and a second look books what filled before the cancel. B245: an entry
        whose outcome is unknown is followed (and cancelled when still open) the same way."""
        with self._settle_lock:
            pend = self.state.get("pending_entry") if self.state is not None else None
            if pend and pend.get("average_until_ms"):
                return self.settle_pending()
            if not pend or not (pend.get("rest_until_ms") or pend.get("unknown_ms")):
                return None
            if int(pend.get("rest_until_ms") or 0) > self._now_ms():
                self.state.set("pending_entry", {**pend, "rest_until_ms": self._now_ms(), "cancel_why": why})
            st = self.settle_pending()
            return st if st is None or st in TERMINAL_STATES else self.settle_pending()

    # ------------------------------------------------------------------ fills
    def _query(self, cid: str) -> Optional[Dict[str, Any]]:
        self.lookups += 1   # the desk bounds its order follow-ups per pass by these
        try:
            rows = self.client.get("/api/v5/trade/order", {"instId": self.inst_id, "clOrdId": cid}, auth=True)
            return rows[0] if rows else None
        except OkxError as e:
            if e.code == "51603" or e.s_code == "51603":
                return None
            raise

    def _emit(self, o: Dict[str, Any], expected_cid: str, sid: str, side: str,
              pos_side: str) -> tuple[bool, Optional[FillReport]]:
        """Validate the observation before handing off any fill or settling the pending intent."""
        cid = o.get("clOrdId", "")
        inst, oid = o.get("instId", self.inst_id), _order_id(o.get("ordId"))
        st = o.get("state", "")
        raw_acc = o.get("accFillSz")
        if raw_acc is not None and type(raw_acc) not in (str, int, float):
            return False, None
        try:
            acc = _f(raw_acc or 0, math.nan)
        except OverflowError:
            return False, None
        hedge_mode = self.pos_mode == "long_short_mode"
        exchange_side = o.get("posSide")
        if (cid != expected_cid or inst != self.inst_id or o.get("side") not in (None, "", side)
                or exchange_side not in (None, "", "net", pos_side) or (hedge_mode and exchange_side == "net")
                or not math.isfinite(acc) or acc < 0 or (st == "filled" and acc == 0)):
            return False, None
        avg = _f(o.get("avgPx"))
        prev = self._reported.get(cid, 0.0)
        final = st in TERMINAL_STATES
        pend, known = {}, {}
        average_update = needs_average = False
        average_until = booked_average = floor = 0
        if self.state is not None:
            pend = self.state.get("pending_entry") or {}
            known = self.state.get("position") or {}
            known = known if known.get("cl_ord_id") == cid else {}
            prev = max(prev, _f(known.get("filled_sz")))
            nxt = self.state.get("next_exit") or {}
            rp = self.state.get("risk_position") or {}
            own = rp.get("exit_overrides") or {}
            booked = own.get("compass_entry") or {}
            if pend and (cid, sid, side, pos_side) != (pend.get("cl_ord_id"), pend.get("signal_id"),
                                                       pend.get("side"), pend.get("pos_side")):
                return False, None
            booked = booked if booked.get("cl_ord_id") == cid else {}
            if booked and not pend:
                return False, None
            # Risk's receipt of this order (saved before the executor records the handoff) binds its ID and size.
            held = rp if rp.get("entry_cl_ord_id") == cid else {}
            if held and (held.get("inst_id") not in (None, "", inst) or held.get("side") not in (None, "", pos_side)):
                return False, None
            ids = (_order_id(pend.get("ord_id")), _order_id(known.get("entry_ord_id")),
                   _order_id(booked.get("ord_id")), _order_id(held.get("entry_ord_id")))
            if oid and any(order_id and order_id != oid for order_id in ids):
                return False, None
            if not oid and acc > 0 and any(ids):   # a fill row without the known exchange ID proves nothing
                return False, None
            floor = _f(held.get("fill_sz"))
            planned = nxt.get("cl_ord_id") == cid and (nxt.get("cfg") or {}).get("compass_target_basis")
            average_until = pend.get("average_until_ms", 0)
            if pend and (planned or booked or average_until):
                prev = max(prev, booked.get("sz", 0))  # Risk saves its receipt before the executor saves the handoff.
                if not oid and (acc > 0 or any(ids)):
                    return False, None
                avg = avg if math.isfinite(avg) and avg > 0 else 0.0
                target = own.get("compass_target_fill") or {}
                if target.get("ord_id") == oid and target.get("sz") == acc:
                    booked_average = target.get("avg_px", 0.0)
                if average_until and booked_average and booked_average != known.get("avg_px", 0):
                    avg = booked_average  # Risk saved the correction before the executor finished its handoff.
                needs_average = final and acc > 0 and not avg
                average_update = acc > 0 and avg > 0 and (not booked_average or (final and avg != booked_average))
        if acc < max(prev, floor) or (average_until and (not final or acc != prev)):
            return False, None

        fr = None
        # A row Risk already booked is handed over again (new size 0) until the executor's own record has it.
        if acc > prev or average_update or (final and not average_until and cid not in self._final_sent):
            fr = FillReport(inst_id=inst, ord_id=oid, cl_ord_id=cid, signal_id=sid, side=side, pos_side=pos_side,
                            acc_fill_sz=acc, new_fill_sz=max(0.0, acc - max(prev, floor)), avg_px=avg, state=st,
                            fee=_f(o.get("fee")), fee_ccy=o.get("feeCcy", ""), final=final,
                            pos_side_param=pos_side if hedge_mode else "net", fill_time=o.get("fillTime") or "")
            if (not average_until and self.logger is not None and hasattr(self.logger, "fill")
                    and self._logged.get(cid) != (acc, final)):
                self.logger.fill(fr)   # Once, including when Risk's handoff raises and is retried.
                self._logged[cid] = (acc, final)
            if self.on_fill:   # Risk saves its position before the executor records the handoff.
                if oid and pend.get("ord_id") == "None":
                    # Risk matches the fill against the pending intent before consuming its exit plan.
                    pend = {**pend, "ord_id": oid}
                    self.state.set("pending_entry", pend)
                self.on_fill(fr)
            self._reported[cid] = acc
            if final:
                self._final_sent.add(cid)
        if self.state is not None:
            changes = {}
            if fr or (final and pend and not needs_average):
                changes["position"] = None if final and acc <= 0 else {
                    "inst_id": inst, "pos_side": pos_side, "entry_ord_id": oid or known.get("entry_ord_id", ""),
                    "cl_ord_id": cid, "filled_sz": acc, "avg_px": avg or booked_average, "signal_id": sid}
            if pend:
                next_pending = {k: v for k, v in pend.items() if k not in ("misses", "missing_ms")}
                if oid:
                    next_pending["ord_id"] = oid
                if final:
                    if needs_average:
                        now = self._now_ms()
                        next_pending.update(average_until_ms=average_until or now + int(self.fill_timeout_s * 1000),
                                            unknown_ms=pend.get("unknown_ms") or now)
                    else:
                        next_pending = None
                if next_pending != pend:
                    changes["pending_entry"] = next_pending
            if changes:
                self.state.update(**changes)
        return True, fr

    def _track(self, cid: str, sid: str, side: str, pos_side: str, sz: float,
               first: Optional[Dict[str, Any]] = None) -> ExecResult:
        with self._settle_lock:
            try:
                return self._follow(cid, sid, side, pos_side, sz, first)
            finally:   # a fill handoff that raised still leaves the entry followed
                self._followed(cid)

    def _followed(self, cid: str) -> None:
        """Once the synchronous part ends without a definitive outcome (no answer, not found yet, still open after
        its cancel, or any error, also a failed log write after submitting), the intent stays and holds its slot;
        settle_pending follows it until OKX's books resolve it."""
        pend = self.state.get("pending_entry") if self.state is not None else None
        if pend and pend.get("cl_ord_id") == cid and not (pend.get("rest_until_ms") or pend.get("unknown_ms")):
            self.state.set("pending_entry", {**pend, "unknown_ms": self._now_ms()})

    def _follow(self, cid: str, sid: str, side: str, pos_side: str, sz: float,
                first: Optional[Dict[str, Any]] = None) -> ExecResult:
        deadline = self.clock() + self.fill_timeout_s
        canceled = False
        last: Optional[Dict[str, Any]] = None
        while True:
            try:
                o = first if first is not None else self._query(cid)
                first = None
            except Exception as e:  # noqa: BLE001
                self._log("fill_poll_error", cl_ord_id=cid, error=f"{type(e).__name__}: {e}")
                o = None
            if o is not None:
                accepted, _ = self._emit(o, cid, sid, side, pos_side)
                if not accepted:
                    return ExecResult("unknown", "entry order response did not match the pending order", cid,
                                      sz=sz, filled=self._reported.get(cid, 0.0))
                last = o
                if o.get("state") in TERMINAL_STATES:
                    break
            elif self.clock() >= deadline:
                break  # never reached OKX
            if self.clock() >= deadline and not canceled and o is not None:
                try:
                    self.client.post("/api/v5/trade/cancel-order", {"instId": self.inst_id, "clOrdId": cid})
                    self._order_log("canceled", ord_id=o.get("ordId", ""), cl_ord_id=cid, reason="fill timeout")
                except Exception as e:  # noqa: BLE001
                    self._log("cancel_failed", cl_ord_id=cid, error=str(e))
                canceled = True
                deadline = self.clock() + self.fill_timeout_s
            elif self.clock() >= deadline and canceled:
                break
            self.sleep(self.fill_poll_s)

        filled = _f(last.get("accFillSz")) if last else 0.0
        if last is None:
            self._order_log("unknown", cl_ord_id=cid, signal_id=sid, reason="no answer about the order; kept pending")
            return ExecResult("unknown", "entry order not confirmed by OKX: kept pending until OKX answers", cid, sz=sz)
        return ExecResult("placed", last.get("state", ""), cid, _order_id(last.get("ordId")), sz, filled)

    # ------------------------------------------------------------------ restart
    def reconcile(self) -> Dict[str, Any]:
        """Called once at start-up, before any new signal. Never places an entry."""
        out: Dict[str, Any] = {"pending_entry": None, "positions": []}
        pend = self.state.get("pending_entry") if self.state is not None else None
        if pend:
            cid = pend["cl_ord_id"]
            self._mark_used(pend["signal_id"])
            if pend.get("average_until_ms"):
                out["pending_entry"] = self.settle_pending()
            elif pend.get("rest_until_ms"):
                out["pending_entry"] = self.cancel_resting("the bot restarted")
            else:
                try:
                    o: Any = self._query(cid)
                except Exception as e:  # noqa: BLE001  B245: no answer is no verdict: kept, followed by settle_pending
                    self._log("fill_poll_error", cl_ord_id=cid, error=f"{type(e).__name__}: {e}")
                    o = "unanswered"
                if o is None or o == "unanswered":
                    self._followed(cid)
                    out["pending_entry"] = "unknown" if o else self._not_found(self.state.get("pending_entry"))
                    self._order_log("reconciled", cl_ord_id=cid, result=out["pending_entry"])
                else:
                    self._order_log("reconciled", ord_id=o.get("ordId", ""), cl_ord_id=cid, state=o.get("state"),
                                    acc_fill_sz=o.get("accFillSz"))
                    r = self._track(cid, pend["signal_id"], pend["side"], pend["pos_side"], pend.get("sz", 0), first=o)
                    out["pending_entry"] = r.reason
        out["positions"] = self.open_positions()
        self._log("reconcile_done", pending=out["pending_entry"], open_positions=len(out["positions"]))
        return out
