"""RISK module (owned by Risk).

Responsibilities
  * Pre-trade veto of entry signals (Executor must get an approved Approval for the same signal_id).
  * Independent monitor loop (own thread) that protects the open position with ONE exchange-side,
    mark-price-triggered, close-only stop-market algo order on OKX and trails it.
  * Restart reconciliation of fills and existing stops, without placing duplicate orders.

Stop rule (all distances editable in settings["risk"], relative to the contract price):
  LONG : required = max(initial_stop, active_trailing_stop, previous_confirmed_stop, liqPx + buffer)
  SHORT: required = min(initial_stop, active_trailing_stop, previous_confirmed_stop, liqPx - buffer)
  initial  = entry * (1 -/+ initial_stop_pct)
  trailing activates once the mark has moved trail_activation_pct in favour of the entry;
  trailing = best_mark * (1 -/+ trail_distance_pct)
  breakeven = entry once the best mark has moved breakeven_trigger_pct in favour (0 = off)
Take profit: once the stop is in place, Risk also puts the target on OKX as a reduce-only, mark-triggered market
take-profit algo (rsktp...), so it is taken while the bot is off too. Backup: when the mark is past the target and
that order has not fired, Risk sends a reduce-only market close. The OKX stop stays in place until the position
is flat; then any take-profit order of ours left on OKX is cancelled.
The stop is only ever tightened, amended in place (amend-algos), then re-read from OKX to confirm.
If an amendment fails, the last confirmed stop stays active and nothing in state changes.
If the mark is already past the required stop, Risk checks for an exit in progress and then sends a
reduce-only market close for whatever exposure is left.

Uses the shared okx_client.OkxClient: client.get(path, params, auth=True) / client.post(path, body),
which always send x-simulated-trading: 1 and raise OkxError on a non-zero code or failed sCode.
Logger: logger.log(module, event, ref=None, **data) (logger.DeskLogger). Signals/fills may be dicts or objects.
"""
from __future__ import annotations

import itertools
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Any, Callable, Dict, List, Optional, Tuple

from okx_client import OkxError, ReadOnlyViolation


# Authority a close order loses when its lifetime starts over; its order evidence is kept (_position_lifetime).
PRIOR_DROPPED = ("close_request", "position", "partial_position", "protective", "reason", "refused_retry",
                 "ambiguity_retry", "settled", "retry_at_ms")


PRIOR_SETTLED = ("canceled", "mmp_canceled", "filled", "rejected", "absent", "no_position")


class StopListAmbiguous(ValueError):
    """The stop list answered, but not unambiguously: evidence against cached coverage, not just an outage."""


def now_ms() -> int:
    return int(time.time() * 1000)


def _g(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict or a dataclass/object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@dataclass
class RiskApproval:
    module: str
    signal_id: str
    approved: bool
    reason: str
    at_ms: int = field(default_factory=now_ms)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

MODULE = "RISK"
ALGO_PREFIX = "rskstop"   # our stop algoClOrdId prefix (alphanumeric, <=32 chars)
CLOSE_PREFIX = "rskclose"
TP_PREFIX = "rsktp"       # our take-profit algoClOrdId prefix (not a stop: never adopted as one)
# Take-profit orders trigger on the last trade. Stops use the mark price to avoid triggering on a single unusual trade.
TP_TRIGGER = "last"
TP_RETRY_S = 60           # a refused take-profit order is retried after this, not every monitor pass
FILL_PAGES = 10          # pages of OKX's fills read to prove a hidden fill closed (else its stop stays)
FLAT_RECHECK_S = 0.5      # pause before OKX is asked a second time whether a guarded position is really gone
TECH_PAUSE_S = 60         # no new position on any market while a technical fault is younger than this
# the log lines that pause new positions, and what the veto then says. OKX's busy codes count only on the
# account's and the orders' addresses: on /public/ and /market/ they cost a price or a funding rate, which the bot
# works around (and Binance's or Coinalyze's errors never name OKX).
FAULTS = {"position_read_failed": "positions could not be read",
          "stop_place_unconfirmed": "a new stop was not confirmed",
          "stop_confirm_failed": "a new stop could not be confirmed",
          "stop_amend_unconfirmed": "a moved stop was not confirmed",
          "stop_lookup_failed": "the stops on OKX could not be looked up"}
BUSY_CODES = {"50001": "unavailable", "50004": "timed out", "50011": "too many requests", "50013": "busy"}
OKX_ERROR = re.compile(r"OKX /api/v5/(\S+?)(?:\?\S*)? code=(\d+)")   # how okx_client.OkxError reads

LIVE_ALGO_STATES = {"live", "partially_effective", "pause"}


class _LogShim:
    def __init__(self, fn: Any):
        self.log = fn


class _NullLogger:
    def log(self, module: str, event: str, **fields: Any) -> None:  # pragma: no cover
        pass


def _f(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def round_to_tick(px: float, tick: float, side: str) -> float:
    """Round a stop price onto the tick grid toward the *protective* side:
    long stops round up (closer to price), short stops round down."""
    if not tick:
        return px
    d, t = Decimal(str(px)), Decimal(str(tick))
    q = (d / t).to_integral_value(rounding=ROUND_CEILING if side == "long" else ROUND_FLOOR)
    return float(q * t)


def stop_distances(entry_px: float, best_px: float, cfg: Dict[str, Any], atr: Optional[float] = None) -> Dict[str, Any]:
    """Distances in PRICE units for the configured stop_mode.
    pct (default, original PDF rules): entry*initial_stop_pct, activation entry*trail_activation_pct,
                                       trailing best*trail_distance_pct.
    atr: atr_init_mult*ATR, atr_trail_activation_mult*ATR, atr_trail_mult*ATR (ATR frozen at entry, of the
         atr_bar candles: 5m or 1H).
    be / tp: the move in favour that sets the stop to the entry price / takes the profit; pct mode
    breakeven_trigger_pct / take_profit_pct of the entry, atr mode atr_breakeven_mult / atr_take_profit_mult * ATR.
    0 turns either off. If atr mode is selected but no ATR is available, falls back to pct and says so.
    first_stop_cap_pct (B160 cow_milker_tight): the first stop is never further from the entry than that."""
    mode = str(cfg.get("stop_mode", "pct")).lower()
    cap = entry_px * float(cfg.get("first_stop_cap_pct") or float("inf"))
    if mode == "atr" and atr and atr > 0:
        # never wider than the pct stop: the entry order's attached stop is that one, and a stop only tightens
        return {"mode": "atr", "init": min(float(cfg.get("atr_init_mult", 2.0)) * atr,
                                           entry_px * float(cfg.get("initial_stop_pct") or float("inf")), cap),
                "act": float(cfg.get("atr_trail_activation_mult", 3.0)) * atr,
                "trail": float(cfg.get("atr_trail_mult", 2.0)) * atr,
                "be": float(cfg.get("atr_breakeven_mult", 0) or 0) * atr,
                "tp": float(cfg.get("atr_take_profit_mult", 0) or 0) * atr}
    return {"mode": "pct" if mode == "pct" else "pct_fallback", "init": min(entry_px * float(cfg["initial_stop_pct"]), cap),
            "act": entry_px * float(cfg["trail_activation_pct"]), "trail": best_px * float(cfg["trail_distance_pct"]),
            "be": entry_px * float(cfg.get("breakeven_trigger_pct", 0) or 0),
            "tp": entry_px * float(cfg.get("take_profit_pct", 0) or 0)}


BAR_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1H": 3_600_000}


def level_tp(side: str, entry_px: float, cfg: Dict[str, Any], atr: Optional[float],
              level: Optional[float]) -> Optional[float]:
    """The *_bodem exit rules: `level` is the lowest low (short) / highest high (long) of the last sr_lookback
    candles before the entry. The profit is taken sr_tp_atr * ATR before it, if that lies between the stop-to-entry
    point and the rule's own target. With sr_min_pct a level too close for that counts as well: the profit is then
    taken at the level itself, if that is at least sr_min_pct of the entry away.
    Returns that take-profit distance, else None (the rule's own target)."""
    if level is None or not atr:
        return None
    d = stop_distances(entry_px, entry_px, cfg, atr)
    if d["mode"] != "atr":
        return None
    gap = entry_px - level if side == "short" else level - entry_px
    t = gap - float(cfg.get("sr_tp_atr", 0.5)) * atr
    if d["be"] <= t < d["tp"]:
        return t
    near = float(cfg.get("sr_min_pct", 0) or 0) * entry_px
    return gap if near and t < d["be"] and near <= gap < d["tp"] else None


FAR_BARS = {"4H": 14_400_000, "1D": 86_400_000}   # sr_swing: 300 candles of each, about 7 weeks and 10 months back


def swing_levels(side: str, rows: List[Any], k: int) -> List[float]:
    """Bottoms (short) / tops (long) in candles: a low / high beyond that of the k candles on either side."""
    s, col = (-1, 3) if side == "short" else (1, 2)
    v = [s * float(r[col]) for r in sorted(rows, key=lambda r: int(r[0]))]
    return [s * v[i] for i in range(k, len(v) - k) if v[i] > max(v[i - k:i] + v[i + 1:i + k + 1])]


def pick_level(side: str, entry_px: float, cfg: Dict[str, Any], atr: Optional[float],
               levels: List[Optional[float]]) -> Optional[float]:
    """The nearest of `levels` that level_tp can use (the first one the price would meet), else None."""
    ok = [lv for lv in levels if level_tp(side, entry_px, cfg, atr, lv) is not None]
    return min(ok, key=lambda lv: abs(lv - entry_px)) if ok else None


def milk_stop(side: str, entry_px: float, best_px: float, cfg: Dict[str, Any]) -> Optional[float]:
    """B126 Cow Milker: None until the best price is costs + milk_trigger_bps past the entry; then the higher (long) /
    lower (short) of the lock, entry + costs + milk_lock_bps, and the trail that gives back at most milk_giveback of the
    best gain. The trail never falls below the lock. Without milk_trigger_bps in cfg: None (every other rule)."""
    trig = cfg.get("milk_trigger_bps")
    if trig is None or not entry_px:
        return None
    s = 1 if side == "long" else -1
    cost = float(cfg.get("milk_cost_bps", 14.0))
    if s * (best_px - entry_px) < entry_px * (cost + float(trig)) / 1e4:
        return None
    lock = entry_px * (1 + s * (cost + float(cfg.get("milk_lock_bps", 0.0))) / 1e4)
    trail = entry_px + (best_px - entry_px) * (1 - float(cfg.get("milk_giveback", 0.5)))
    return max(lock, trail) if s > 0 else min(lock, trail)


def compute_required_stop(side: str, entry_px: float, best_px: float, cfg: Dict[str, Any],
                          prev_confirmed: Optional[float] = None, liq_px: Optional[float] = None,
                          tick: float = 0.0, atr: Optional[float] = None,
                          liq_buffer: Optional[float] = None) -> Dict[str, Any]:
    """Pure stop calculation. best_px = highest mark since entry (long) / lowest mark (short).
    liq_buffer is in price units; when None, cfg["liq_buffer_px"] is used."""
    d = stop_distances(entry_px, best_px, cfg, atr)
    buf = float(cfg.get("liq_buffer_px", 0.0)) if liq_buffer is None else float(liq_buffer)
    be = d["be"]   # once the best price got this far: stop to the entry
    comps: Dict[str, Optional[float]] = {}
    if side == "long":
        comps["initial"] = entry_px - d["init"]
        active = best_px >= entry_px + d["act"]
        comps["trailing"] = best_px - d["trail"] if active else None
        comps["breakeven"] = entry_px if be > 0 and best_px >= entry_px + be else None
        comps["milk"] = milk_stop(side, entry_px, best_px, cfg)   # only tightens, with the others
        comps["previous"] = prev_confirmed
        comps["liq_floor"] = (liq_px + buf) if liq_px else None
        req = max(v for v in comps.values() if v is not None)
    elif side == "short":
        comps["initial"] = entry_px + d["init"]
        active = best_px <= entry_px - d["act"]
        comps["trailing"] = best_px + d["trail"] if active else None
        comps["breakeven"] = entry_px if be > 0 and best_px <= entry_px - be else None
        comps["milk"] = milk_stop(side, entry_px, best_px, cfg)
        comps["previous"] = prev_confirmed
        comps["liq_floor"] = (liq_px - buf) if liq_px else None
        req = min(v for v in comps.values() if v is not None)
    else:
        raise ValueError(f"bad side {side}")
    req = round_to_tick(req, tick, side)
    binding = min(comps, key=lambda k: abs(comps[k] - req) if comps[k] is not None else float("inf"))
    return {"required": req, "trail_active": active, "binding": binding, "components": comps,
            "stop_mode": d["mode"], "liq_buffer": buf}


def atr_from_candles(rows: List[Any], period: int = 14) -> Optional[float]:
    """Wilder-free simple ATR over the last `period` CONFIRMED candles.
    rows: OKX candle rows [ts, o, h, l, c, vol, ..., confirm] (any order) or dicts with ts/h/l/c/confirm."""
    bars = []
    for r in rows or []:
        if isinstance(r, dict):
            ts, h, l, c, cf = r.get("ts"), r.get("h"), r.get("l"), r.get("c"), r.get("confirm", r.get("confirmed", "1"))
        else:
            ts, h, l, c = r[0], r[2], r[3], r[4]
            cf = r[8] if len(r) > 8 else "1"
        if str(cf) in ("0", "False", "false"):
            continue
        bars.append((int(float(ts)), float(h), float(l), float(c)))
    bars.sort()
    if len(bars) < period + 1:
        return None
    trs = []
    for (_, h, l, _c), (_, _h0, _l0, pc) in zip(bars[1:], bars[:-1]):
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    return sum(trs[-period:]) / period


def choose_auto(entry_px: float, cfg: Dict[str, Any], atr_for) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """The auto exit rule: of cfg["auto_rules"] (slowest candles first) the first whose ATR stop fits inside
    initial_stop_pct, so that cap never clips it; when none fits, the last one with an ATR. atr_for(bar) -> ATR or
    None. (None, None) when no ATR could be read: the position keeps the pct rules."""
    cap = entry_px * float(cfg.get("initial_stop_pct") or float("inf"))
    pick: Tuple[Optional[Dict[str, Any]], Optional[float]] = (None, None)
    for rule in cfg.get("auto_rules") or ():
        atr = atr_for(rule["atr_bar"])
        if atr and atr > 0:
            pick = (rule, float(atr))
            if float(rule["atr_init_mult"]) * atr <= cap:
                break
    return pick


def time_exit_due(opened_ms: Optional[int], now: int, cfg: Dict[str, Any], trail_active: bool) -> bool:
    """max_hold_minutes <= 0 disables. With time_exit_skip_if_trailing (default True) a trailing winner is left
    to its trailing stop."""
    mins = float(cfg.get("max_hold_minutes", 0) or 0)
    if mins <= 0 or opened_ms is None:
        return False
    if trail_active and cfg.get("time_exit_skip_if_trailing", True):
        return False
    return now - int(opened_ms) >= mins * 60_000


def simulate_exit(side: str, entry_px: float, entry_ts: int, candles: List[Any], cfg: Dict[str, Any],
                  atr: Optional[float] = None, liq_px: Optional[float] = None, tick: float = 0.0,
                  level: Optional[float] = None) -> Dict[str, Any]:
    """Offline replay of Risk's exit rules on candles AFTER entry (for comparing stop variants on held-out data).
    Conservative bar handling: the stop from the previous bar is checked against this bar's adverse extreme
    first (fill at the stop, or at the open if it gapped through), then the favourable extreme updates best_px.
    A time exit fills at the close of the bar where it becomes due. Costs are left to the caller.
    level: the *_bodem rules, see level_tp (the target moves to just before it)."""
    bars = []
    for r in candles or []:
        if isinstance(r, dict):
            b = (int(float(r["ts"])), float(r["o"]), float(r["h"]), float(r["l"]), float(r["c"]))
        else:
            b = (int(float(r[0])), float(r[1]), float(r[2]), float(r[3]), float(r[4]))
        if b[0] >= entry_ts:
            bars.append(b)
    bars.sort()
    best, stop = entry_px, None
    calc = compute_required_stop(side, entry_px, best, cfg, None, liq_px, tick, atr)
    stop, trail = calc["required"], calc["trail_active"]
    tp_lv = level_tp(side, entry_px, cfg, atr, level)
    # Replay speed, same results: the target never depends on best_px, and without tick rounding a bar that leaves
    # best_px unchanged gives the same stop again (the max/min of the same parts and that stop). Only when every input
    # is a plain value (_plain: reading it runs no other code, so each bar reads it the same); else every bar as before.
    plain = _plain((side, entry_px, entry_ts, atr, liq_px, tick, level, cfg))
    tp0 = (tp_lv or stop_distances(entry_px, entry_px, cfg, atr)["tp"]) if plain else None
    step, same = _bar_ms(bars), plain and not tick and _plain_parts(calc)
    for i, (ts, o, h, l, c) in enumerate(bars):
        adverse = l if side == "long" else h
        if stop_breached(side, adverse, stop):
            gap = stop_breached(side, o, stop)
            px = o if gap else stop
            return {"exit_px": px, "exit_ts": ts, "reason": "stop_gap" if gap else ("trailing_stop" if trail else "stop"),
                    "bars_held": i + 1, "gross_ret": (px / entry_px - 1) * (1 if side == "long" else -1),
                    "stop_mode": calc["stop_mode"]}
        # optional fixed take-profit (backtest only, the live bot has none): after the stop, so a bar that touches
        # both counts as a loss; filled at the target price
        tp = tp0 if plain else (tp_lv or stop_distances(entry_px, best, cfg, atr)["tp"])
        target = entry_px + tp if side == "long" else entry_px - tp
        if tp > 0 and ((h >= target) if side == "long" else (l <= target)):
            return {"exit_px": target, "exit_ts": ts, "reason": "take_profit", "bars_held": i + 1,
                    "gross_ret": tp / entry_px, "stop_mode": calc["stop_mode"]}
        last, best = best, (max(best, h) if side == "long" else min(best, l))
        if not (same and best is last):
            calc = compute_required_stop(side, entry_px, best, cfg, stop, liq_px, tick, atr)
            stop, trail = calc["required"], calc["trail_active"]
            same = plain and not tick and _plain_parts(calc)
        if time_exit_due(entry_ts, ts + step, cfg, trail):
            return {"exit_px": c, "exit_ts": ts, "reason": "time_exit", "bars_held": i + 1,
                    "gross_ret": (c / entry_px - 1) * (1 if side == "long" else -1), "stop_mode": calc["stop_mode"]}
    if not bars:
        return {"exit_px": None, "exit_ts": None, "reason": "no_data", "bars_held": 0, "gross_ret": 0.0,
                "stop_mode": calc["stop_mode"]}
    ts, _o, _h, _l, c = bars[-1]
    return {"exit_px": c, "exit_ts": ts, "reason": "open_at_end", "bars_held": len(bars),
            "gross_ret": (c / entry_px - 1) * (1 if side == "long" else -1), "stop_mode": calc["stop_mode"]}


def _plain(v: Any, depth: int = 5) -> bool:
    """None, bool, int, float, str, or a dict/list/tuple of them (not nested deeper than depth): no __float__,
    __bool__, __eq__ or other code of its own runs when it is read. Only `is` checks: a foreign type's own __eq__
    (even on its metaclass) never runs here."""
    t = type(v)
    if t is dict:
        return depth > 0 and all(_plain(k, depth - 1) and _plain(x, depth - 1) for k, x in v.items())
    if t is list or t is tuple:
        return depth > 0 and all(_plain(x, depth - 1) for x in v)
    return v is None or t is bool or t is int or t is float or t is str


def _plain_parts(calc: Dict[str, Any]) -> bool:
    """Every stop part is None or a plain, non-NaN number, so max/min of them is exact and order-safe."""
    return all(v is None or ((type(v) is int or type(v) is float) and v == v) for v in calc["components"].values())


def _bar_ms(bars: List[tuple]) -> int:
    return (bars[1][0] - bars[0][0]) if len(bars) > 1 else 60_000


def stop_breached(side: str, mark: float, stop: float) -> bool:
    return mark <= stop if side == "long" else mark >= stop


def track_equity(desk_state: Any, equity: float, moved: float = 0.0) -> Dict[str, float]:
    """Desk-wide equity peak (drawdown limit) and the equity at the first reading of each UTC day (daily loss
    limit). The runner calls this every accounting poll, so the day start is at most one poll late.
    moved: money transferred into (+) or out of (-) the account since the last reading (bot.Desk._moved). Peak and
    day start shift along with it, so a transfer is neither profit nor loss."""
    day = time.strftime("%Y-%m-%d", time.gmtime())
    upd: Dict[str, Any] = {}
    peak = max(float(desk_state.get("equity_peak") or 0) + moved, equity)
    if peak != desk_state.get("equity_peak"):
        upd["equity_peak"] = peak
    start = float(desk_state.get("day_start_equity") or 0) + moved
    if desk_state.get("day") != day or start <= 0:
        upd.update(day=day, day_start_equity=equity)
    elif moved:
        upd["day_start_equity"] = start
    if upd:
        desk_state.update(**upd)
    return {"peak": peak, "day_start": float(desk_state.get("day_start_equity") or equity), "day": day}


def entry_block(t: Dict[str, float], equity: float, cfg: Dict[str, Any]) -> Optional[str]:
    """The desk-wide loss limit that stops new entries at this equity, or None. t: track_equity's answer."""
    dd = 1 - equity / t["peak"]
    if dd + 1e-9 >= float(cfg.get("max_drawdown_pct", 1.0)):   # 1e-9: exactly 20% must count
        return (f"account drawdown {dd:.2%} >= limit {float(cfg['max_drawdown_pct']):.2%} "
                f"(equity {equity:.2f}, highest {t['peak']:.2f})")
    day_lim = float(cfg.get("max_daily_loss_pct", 0) or 0)
    day_loss = 1 - equity / t["day_start"]
    if day_lim > 0 and day_loss + 1e-9 >= day_lim:
        return f"loss today {day_loss:.2%} >= daily limit {day_lim:.2%} (resets 00:00 UTC)"
    return None


def technical_fault(rec: Dict[str, Any]) -> Optional[str]:
    """What a log line says went wrong, in a few words, when it is a fault that pauses new positions, else
    None. A verdict (veto, approve) is never a fault itself, so the pause's own vetoes cannot keep it going."""
    ev = rec.get("event")
    if ev in ("veto", "approve"):
        return None
    if ev in FAULTS:
        return FAULTS[ev]
    if ev == "orphan_stops_cancelled" and rec.get("during_entry"):
        return "a stop was removed during an entry"
    text = " ".join(str(rec[k]) for k in ("error", "message", "reason") if rec.get(k))
    if ev == "monitor_error" and ("positions read failed" in text or "/api/v5/account/positions" in text):
        return "positions could not be read"
    for path, code in OKX_ERROR.findall(text):
        if code == "50102":
            return "the clock is out of step with OKX (50102)"
        if code in BUSY_CODES and path.startswith(("account/", "trade/")):
            return f"OKX {BUSY_CODES[code]} on {path} ({code})"
    return None


class TechPause:
    """Desk-wide: no new position on any market for TECH_PAUSE_S after a technical fault. The logger hands it
    every line (note), pre_trade_check asks it before each entry (reason). It closes nothing, touches no stop and
    never holds up the monitor: it only answers."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._last: Optional[Tuple[float, str]] = None   # (when, what): the newest fault

    def note(self, rec: Dict[str, Any]) -> None:
        what = technical_fault(rec)
        if what:
            self._last = (self._clock(), what)

    def reason(self) -> Optional[str]:
        last = self._last
        age = self._clock() - last[0] if last else TECH_PAUSE_S
        return f"technical pause: {last[1]} {age:.0f}s ago" if last and age < TECH_PAUSE_S else None


@dataclass
class _Inst:
    inst_id: str
    inst_type: str
    tick_sz: float


class RiskManager:
    def __init__(self, client: Any, settings: Dict[str, Any], state: Any, instrument: Any,
                 logger: Any = None, dry_run: bool = False, desk_state: Any = None, pause: Any = None):
        """instrument: Scout's InstrumentSpec or the raw OKX instrument dict (instId, instType, tickSz).
        state: this market's state file. desk_state: the desk-wide file for the drawdown peak and the daily
        loss limit (several markets share it); defaults to state for the one-market desk.
        pause: the desk's TechPause, shared by every market; None: no technical pause."""
        self.client = client
        self.settings = settings
        self.cfg = settings["risk"]
        self.state = state
        self.desk_state = desk_state if desk_state is not None else state
        self.pause = pause
        self.inst = _Inst(_g(instrument, "inst_id") or _g(instrument, "instId"),
                          _g(instrument, "inst_type") or _g(instrument, "instType") or "SWAP",
                          float(_g(instrument, "tick_sz") or _g(instrument, "tickSz") or 0))
        self.log = (logger or _NullLogger()).log
        self.dry_run = dry_run
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._last_close: Optional[Dict[str, Any]] = None
        self._local_close: Optional[Tuple[Any, ...]] = None
        self._save_err_logged: Optional[str] = None
        self._fresh_read = False   # OKX refused a close with 51169: read this market's own position next pass
        self._held_logged = False   # "flat answer, stop kept" is logged once per wait, not every pass
        # the multi-market desk's markets with an entry out or a fill not yet listed (counted for max_positions)
        self.reserved: Optional[Callable[[], Any]] = None

    def take_fresh_read(self) -> bool:
        """True once after OKX said this market has no position to close (51169): its next pass reads its own
        position instead of the account's list, which can still show it."""
        with self._lock:
            fresh, self._fresh_read = self._fresh_read, False
        return fresh

    # ------------------------------------------------------------------ helpers
    def _ev(self, event: str, **fields: Any) -> None:
        self.log(MODULE, event, **dict(fields, inst_id=self.inst.inst_id))

    def _td_mode(self) -> str:
        return self.settings.get("instrument", {}).get("td_mode", "cross")

    def _sz_str(self, sz: float) -> str:
        return format(Decimal(str(sz)).normalize(), "f")

    def _px_str(self, px: float) -> str:
        return format(Decimal(str(px)).quantize(Decimal(str(self.inst.tick_sz))) if self.inst.tick_sz else Decimal(str(px)), "f")

    def fetch_position(self, rows: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        """Live position from OKX: {side, sz, entry_px, liq_px, mark_px, pos_side_param}. rows: the account's
        position rows when the caller has just read them all, so this market does not ask OKX again."""
        if rows is None:
            rows = self.client.get("/api/v5/account/positions", auth=True, params={"instType": self.inst.inst_type, "instId": self.inst.inst_id})
        for r in rows or []:
            if r.get("instId") != self.inst.inst_id:
                continue
            pos = _f(r.get("pos"), 0.0) or 0.0
            if pos == 0:
                continue
            ps = r.get("posSide") or "net"
            side = ps if ps in ("long", "short") else ("long" if pos > 0 else "short")
            created = str(r.get("cTime") or "")
            return {"side": side, "sz": abs(pos), "entry_px": _f(r.get("avgPx")), "liq_px": _f(r.get("liqPx")),
                    "mark_px": _f(r.get("markPx")), "pos_side_param": ps, "mgn_mode": r.get("mgnMode"),
                    "upl": _f(r.get("upl")), "fee": _f(r.get("fee")), "funding_fee": _f(r.get("fundingFee")),
                    "ccy": r.get("ccy"), "pos_id": str(r.get("posId") or ""), "u_time": self._stamp(r.get("uTime")),
                    "pos_ctime": created if created.isascii() and created.isdecimal() and int(created) > 0 else ""}
        return None

    def liq_buffer(self, ref_px: Optional[float]) -> float:
        """Buffer in price units for THIS contract. Per-instrument override wins; liq_buffer_px applies only to the
        desk's configured base contract; every other contract uses liq_buffer_pct of price (a BTC-sized price
        buffer on a $0.10 altcoin would put the stop above the market)."""
        by = self.cfg.get("liq_buffer_px_by_inst") or {}
        if self.inst.inst_id in by:
            return float(by[self.inst.inst_id])
        base = self.settings.get("instrument", {}).get("inst_id")
        if base == self.inst.inst_id or not ref_px:
            return float(self.cfg.get("liq_buffer_px", 0.0)) if base == self.inst.inst_id else 0.0
        return float(self.cfg.get("liq_buffer_pct", 0.005)) * float(ref_px)

    def fetch_atr(self, bar: Optional[str] = None) -> Optional[float]:
        period = int(self.cfg.get("atr_period", 14))
        rows = self.client.get("/api/v5/market/candles", auth=False,
                               params={"instId": self.inst.inst_id, "bar": bar or self.cfg.get("atr_bar", "5m"),
                                       "limit": str(period + 5)})
        return atr_from_candles(rows, period)

    def fetch_level(self, side: str, bar: str, before_ms: int, n: int) -> Optional[float]:
        """Bodem rules: lowest low (short) / highest high (long) of the last n `bar` candles closed before before_ms."""
        done = self._candles_before(bar, BAR_MS[bar], before_ms, n)
        if not done:
            return None
        return min(float(r[3]) for r in done) if side == "short" else max(float(r[2]) for r in done)

    def _candles_before(self, bar: str, ms: int, before_ms: int, n: int) -> List[Any]:
        """The last n `bar` candles (of ms each) closed before before_ms, oldest first."""
        rows = self.client.get("/api/v5/market/candles", auth=False,   # after = candles older than this time
                               params={"instId": self.inst.inst_id, "bar": bar, "after": str(before_ms),
                                       "limit": str(min(n + 2, 300))})
        return sorted((r for r in rows or [] if int(r[0]) + ms <= before_ms), key=lambda r: int(r[0]))[-n:]

    def _read_level(self, pos: Dict[str, Any], cfg: Dict[str, Any]) -> None:
        """Once per position (candle size and lookback): the bottom/top of the bodem rules, or None (normal rule).
        With sr_swing also the older bottoms/tops of FAR_BARS; the nearest one that level_tp can use counts."""
        bar, lv, n, far = pos.get("atr_bar"), None, int(cfg["sr_lookback"]), []
        side, before = pos["side"], int(pos.get("opened_ms") or 0)
        if bar in BAR_MS and not before:   # a pass before the fill gave the open time: read it on a later pass
            return
        if bar in BAR_MS:
            try:
                lv = self.fetch_level(side, bar, before, n)
            except Exception as e:  # noqa: BLE001
                self._ev("level_read_failed", bar=bar, error=str(e))
            for fbar, ms in (FAR_BARS.items() if cfg.get("sr_swing") else ()):
                try:
                    far += swing_levels(side, self._candles_before(fbar, ms, before, 300), int(cfg["sr_swing"]))
                except Exception as e:  # noqa: BLE001
                    self._ev("level_read_failed", bar=fbar, error=str(e))
            best = pick_level(side, pos["entry_px"], cfg, pos.get("atr"), [lv] + far)
            lv = lv if best is None else best
        pos.update(sr_level=lv, sr_bar=bar, sr_n=n, sr_swing=cfg.get("sr_swing"))
        t = level_tp(pos["side"], pos["entry_px"], cfg, pos.get("atr"), lv)
        word, sgn = ("bottom", -1) if pos["side"] == "short" else ("top", 1)
        self._ev("level_chosen", level=lv, tp_dist=t, bar=bar, candles=n, older_levels=len(far),
                 message=(f"{word} {lv:g}: take profit at {pos['entry_px'] + sgn * t:g}" if t is not None
                          else f"{word} {lv}: not used (not between stop-to-entry and the target), the normal rule applies"))

    def _read_atr(self, bar: Optional[str] = None, quiet: bool = False) -> Optional[float]:
        """The position's ATR, or None: then this position keeps the pct rules (logged unless quiet)."""
        atr = None
        try:
            atr = self.fetch_atr(bar)
        except Exception as e:  # noqa: BLE001
            self._ev("atr_read_failed", bar=bar, error=str(e))
        if not atr and not quiet:
            self._ev("atr_unavailable", fallback="pct")
        return float(atr) if atr else None

    def _exit_cfg(self, pos: Dict[str, Any]) -> Dict[str, Any]:
        """This position's exit settings. Its ATR is read once per candle size (also for a position taken over or
        opened under another rule); auto chooses the candle size once, at the first pass."""
        cfg = self.cfg
        own = pos.get("exit_overrides")
        if own:   # an entry with its own exits (snapback); its stop is never wider than the desk's
            pos["exit_rule"] = own.get("name") or "own"
            return {**cfg, **own, "initial_stop_pct": min(float(own.get("initial_stop_pct") or 1),
                                                          float(cfg["initial_stop_pct"]))}
        pos["exit_rule"] = cfg.get("exit_rule")
        if str(cfg.get("stop_mode", "pct")).lower() != "atr":
            return cfg
        bar = cfg.get("atr_bar", "5m")
        if bar == "auto":
            if "auto_rule" not in pos:
                rule, atr = choose_auto(pos["entry_px"], cfg, lambda b: self._read_atr(b, quiet=True))
                pos.update(auto_rule=rule, atr=atr, atr_bar=(rule or {}).get("atr_bar"))
                name = (rule or {}).get("name")
                self._ev("exit_rule_chosen", rule=name, atr=atr, entry_px=pos["entry_px"],
                         message=f"auto chose {name}" if name else "auto: no ATR readable, fixed rule")
            rule = pos["auto_rule"] or {}
            pos["exit_rule"] = f"auto{'_bodem' if cfg.get('sr_lookback') else ''}:{rule.get('name') or 'vast'}"
            return {**cfg, **rule}
        pos.pop("auto_rule", None)
        if "atr" not in pos or pos.get("atr_bar", bar) != bar:
            pos["atr"], pos["atr_bar"] = self._read_atr(), bar
        return cfg

    def fetch_open_positions(self) -> List[Dict[str, Any]]:
        """Desk-wide: every non-zero position of this instrument type on the account (manual ones included)."""
        rows = self.client.get("/api/v5/account/positions", auth=True, params={"instType": self.inst.inst_type})
        return [{"inst_id": r.get("instId"), "pos": r.get("pos"), "pos_side": r.get("posSide")}
                for r in rows or [] if (_f(r.get("pos"), 0.0) or 0.0) != 0]

    def for_instrument(self, instrument: Any) -> "RiskManager":
        """A manager for another contract sharing this desk's client, state, logger and settings."""
        return RiskManager(self.client, self.settings, self.state, instrument,
                           logger=_LogShim(self.log), dry_run=self.dry_run, desk_state=self.desk_state)

    def fetch_mark(self) -> Optional[float]:
        rows = self.client.get("/api/v5/public/mark-price", auth=False, params={"instType": self.inst.inst_type, "instId": self.inst.inst_id})
        return _f(rows[0].get("markPx")) if rows else None

    def _pending_algos(self) -> List[Dict[str, Any]]:
        rows = self.client.get("/api/v5/trade/orders-algo-pending", auth=True, params={"ordType": "conditional", "instType": self.inst.inst_type,
                                           "instId": self.inst.inst_id})
        if (not isinstance(rows, list) or any(not isinstance(r, dict) or not isinstance(r.get("algoId"), str)
                                              or not r["algoId"] or r["algoId"] != r["algoId"].strip() for r in rows)
                or len({r["algoId"] for r in rows}) != len(rows)):
            # Malformed or repeated IDs: no stop is selected, confirmed or cancelled by such a list.
            raise StopListAmbiguous("invalid pending algos response")
        return [r for r in rows if r.get("instId") == self.inst.inst_id]

    def fetch_our_tps(self, rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        return [r for r in (self._pending_algos() if rows is None else rows)
                if str(r.get("algoClOrdId", "")).startswith(TP_PREFIX)]

    def fetch_our_stops(self, rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        out = []
        for r in self._pending_algos() if rows is None else rows:
            ours = str(r.get("algoClOrdId", "")).startswith(ALGO_PREFIX)
            sl_only = _f(r.get("slTriggerPx")) and not _f(r.get("tpTriggerPx"))
            if ours or (sl_only and str(r.get("reduceOnly")).lower() == "true"):
                out.append(r)
        return out

    def read_algo(self, algo_id: str) -> Optional[Dict[str, Any]]:
        return self._one_algo(self.client.get("/api/v5/trade/order-algo", auth=True, params={"algoId": algo_id}),
                              algo_id)

    @staticmethod
    def _one_algo(rows, algo_id):
        # The one row of this order: other orders' rows are ignored, none is None, two of it are not one answer.
        if rows is None:
            return None
        if not isinstance(rows, list):
            raise ValueError("invalid algo order response")
        same = [r for r in rows if isinstance(r, dict) and str(r.get("algoId")) == str(algo_id)]
        if len(same) > 1:
            raise ValueError("repeated algo order in the response")
        return same[0] if same else None

    def _own_stop_row(self, row, algo_id, side, ps, cl_id=None):
        # A row that is this stop of this position: its id (and client id when both are known), market, conditional
        # type, closing side and posSide, and a known state. Anything else is no evidence at all.
        return (isinstance(row, dict) and str(row.get("algoId")) == str(algo_id)
                and row.get("instId") == self.inst.inst_id and row.get("ordType") in (None, "conditional")
                and row.get("side") == ("sell" if side == "long" else "buy") and self._algo_closes(row, side, ps)
                and not (cl_id and row.get("algoClOrdId") not in (None, cl_id))
                and isinstance(row.get("state"), str)
                and row["state"] in ("live", "effective", "partially_effective", "canceled", "order_failed"))

    def pending_close_orders(self) -> List[Dict[str, Any]]:
        rows = self.client.get("/api/v5/trade/orders-pending", auth=True, params={"instType": self.inst.inst_type, "instId": self.inst.inst_id})
        if not isinstance(rows, list) or any(
            not isinstance(r, dict) or not isinstance(r.get("ordId"), str) or not r["ordId"].strip()
            for r in rows
        ):
            error = ValueError("invalid pending orders response")
            error.rows = rows   # a malformed row can still name our own close
            raise error
        return [r for r in rows if r.get("instId", self.inst.inst_id) == self.inst.inst_id
                and (str(r.get("reduceOnly")).lower() == "true"
                     or str(r.get("clOrdId", "")).startswith(CLOSE_PREFIX)
                     or (r.get("posSide"), r.get("side")) in (("long", "sell"), ("short", "buy")))]

    # ------------------------------------------------------------------ pre-trade veto
    def pre_trade_check(self, signal: Any, equity: Optional[float] = None) -> RiskApproval:
        sid, action = _g(signal, "signal_id"), _g(signal, "action")

        def veto(reason: str) -> RiskApproval:
            self._ev("veto", signal_id=sid, action=action, reason=reason)
            return RiskApproval(MODULE, sid, False, reason)

        with self._lock:
            if action not in ("LONG", "SHORT"):
                return veto(f"action {action} is not an entry")
            why = self.pause.reason() if self.pause is not None else None
            if why:   # a technical fault on this or another market, moments ago
                return veto(why)
            if self.state.get("position") or self.state.get("risk_position") or self.state.get("pending_entry"):
                return veto("a position or entry is already open/in progress")
            if self.state.get("close_order"):
                return veto("an exit is still in progress")
            cool = float(self.cfg.get("cooldown_after_exit_s", 0)) * 1000
            if now_ms() - int(self.state.get("last_exit_ms") or 0) < cool:
                return veto("cooldown after last exit")
            try:
                live = self.fetch_position()
            except Exception as e:  # cannot verify -> reject
                return veto(f"cannot verify exchange position: {e}")
            if live:
                return veto(f"exchange already shows an open {live['side']} position of {live['sz']}")
            sig_inst = _g(signal, "inst_id")
            if sig_inst and sig_inst != self.inst.inst_id:
                return veto(f"signal is for {sig_inst} but this Risk manager guards {self.inst.inst_id}")
            try:
                others = self.fetch_open_positions()
            except Exception as e:
                return veto(f"cannot verify desk-wide positions: {e}")
            max_pos = max(int(self.cfg.get("max_positions", 1) or 1), 1)
            # one unit, markets (two hedge sides of one market are one), plus every market with an entry out or
            # a fill not yet listed
            held = list(dict.fromkeys(str(o["inst_id"]) for o in others))
            held += sorted(set(self.reserved() if self.reserved else ()) - set(held))
            if len(held) >= max_pos:
                return veto(f"desk already has an open position on {', '.join(held)} (max {max_pos} at once)")
            if equity is not None and not (math.isfinite(equity) and equity > 0):
                return veto(f"desk equity cannot be verified ({equity})")   # else the loss limits go unchecked
            lev = float(self.settings.get("instrument", {}).get("leverage", 1) or 1)
            ref = float(_g(signal, "ref_px") or _g(signal, "price") or _g(signal, "mark_px") or 0.0)
            if ref <= 0:
                return veto("signal has no reference price for stop sizing")
            # Rough isolated-margin liquidation distance ~ 1/leverage minus maintenance margin.
            mmr = float(self.cfg.get("assumed_mmr", 0.005))
            liq_dist = 1.0 / lev - mmr
            atr = _g(signal, "atr")
            init_dist = stop_distances(ref, ref, self.cfg, float(atr) if atr else None)["init"]
            need = (init_dist + self.liq_buffer(ref)) / ref
            if liq_dist <= need:
                return veto(f"leverage {lev}x puts liquidation (~{liq_dist:.2%}) inside stop+buffer ({need:.2%})")
            if equity is not None and equity > 0:
                why = entry_block(track_equity(self.desk_state, equity), equity, self.cfg)
                if why:
                    return veto(why)
            self._ev("approve", signal_id=sid, action=action, score=_g(signal, "score"))
            return RiskApproval(MODULE, sid, True, "risk checks passed")

    # ------------------------------------------------------------------ fills from Executor
    def on_fill(self, fill: Any) -> None:
        """Executor hands every confirmed (partial) fill here. Exchange position is the source of truth."""
        with self._lock:
            acc = float(_g(fill, "acc_fill_sz") or _g(fill, "accFillSz") or 0)
            avg = float(_g(fill, "avg_px") or _g(fill, "avgPx") or 0)
            ord_id = _g(fill, "ord_id") or _g(fill, "ordId")
            self._ev("fill_received", ord_id=ord_id, cl_ord_id=_g(fill, "cl_ord_id"), acc_fill_sz=acc,
                     avg_px=avg, state=_g(fill, "state"), fee=_g(fill, "fee"))
            if acc <= 0:
                return
            pos, changes = dict(self.state.get("risk_position") or {}), {}
            booked_before = dict(pos)
            nxt, cid = self.state.get("next_exit"), _g(fill, "cl_ord_id")
            live = None
            try:
                live = self.fetch_position()
            except Exception as e:
                self._ev("position_read_failed", error=str(e))
            if live:
                pos = self._position_lifetime(pos, live)
            if (not pos.get("pos_ctime") and cid and (nxt or {}).get("cl_ord_id") == cid
                    and pos.get("entry_cl_ord_id") != cid):
                booked_at = now_ms()
                pos = {"opened_ms": booked_at, "awaiting_identity_ms": booked_at,
                       "pos_id": (live or {}).get("pos_id")}
                changes.update(close_asked=None, close_order=None, compass_cross_check=None, protective_close_refusal=None)
            if self._book_fill_exit(pos, fill, nxt):
                changes["next_exit"] = None
            side = live["side"] if live else _g(fill, "pos_side")
            sz = live["sz"] if live else acc
            entry = (live or {}).get("entry_px") or avg
            booked = (pos.get("exit_overrides") or {}).get("compass_entry") or {}
            if not entry and booked.get("ord_id") == ord_id and booked.get("cl_ord_id") == cid and booked.get("sz") == acc:
                entry = pos.get("entry_px")  # Keep the known stop basis while the position read lags a fill without avgPx.
            best = pos.get("best_px") or entry
            pos.update({"side": side, "sz": sz, "entry_px": entry, "best_px": best, "inst_id": self.inst.inst_id,
                        "entry_ord_id": ord_id, "entry_cl_ord_id": cid, "opened_ms": pos.get("opened_ms") or now_ms(),
                        "pos_side_param": (live or {}).get("pos_side_param", pos.get("pos_side_param")
                                                           or _g(fill, "pos_side_param") or "net")})
            if live:
                pos.pop("unseen", None)
            elif acc > float(pos.get("fill_sz") or 0) + 1e-12:   # a new fill OKX does not list yet: its stop is
                pos["unseen"] = True   # kept until OKX does, or its close is known (a repeated report keeps the state)
            pos["fill_sz"] = max(acc, float(pos.get("fill_sz") or 0))
            # Only new exposure of this lifetime's own entry (more of the booked order, or the planned next one) lifts a
            # size bound seen at the close boundary; a repeated, corrected or older order's report does not.
            own = (ord_id and ord_id == booked_before.get("entry_ord_id") and cid == booked_before.get("entry_cl_ord_id")
                   and acc > float(booked_before.get("fill_sz") or 0) + 1e-12)
            if own or (cid and (nxt or {}).get("cl_ord_id") == cid and cid != booked_before.get("entry_cl_ord_id")):
                pos.pop("boundary_shrink", None)
            self.state.update(risk_position=pos, **changes)   # one write: position, side, size, entry, its exit plan
            self.protect(live)

    def _book_fill_exit(self, pos: Dict[str, Any], fill: Any, nxt: Optional[Dict[str, Any]]) -> bool:
        """Bind the plan to its own order. Keep pre-B245 plans without a client order ID compatible."""
        cid = _g(fill, "cl_ord_id")
        if nxt and cid and nxt.get("cl_ord_id") in (cid, None):
            pos["exit_overrides"] = nxt["cfg"]
            return True
        return False

    # ------------------------------------------------------------------ core loop
    def protect(self, live: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """One monitoring pass. Safe to call at any time; idempotent."""
        with self._lock:
            try:
                return self._protect(live)
            finally:
                err = getattr(self.state, "save_error", None)
                if err != self._save_err_logged:   # a disk problem is logged when it starts and when it ends
                    self._ev("state_save_failed" if err else "state_save_recovered", error=err,
                             message="state file not saved; the bot keeps working and checks OKX every pass"
                             if err else "state file saved again")
                    self._save_err_logged = err

    def guard(self) -> None:
        """A hidden fill's stop from our own fill alone, with no positions read (the multi-market desk
        calls it while OKX's position list cannot be read)."""
        with self._lock:
            if (self.state.get("risk_position") or {}).get("unseen"):
                self._guard_fill(self.state.get("stop"))

    @staticmethod
    def _close_identity(pos: Dict[str, Any]) -> Dict[str, Any]:
        fields = ("side", "opened_ms", "pos_id", "pos_ctime")
        return {k: pos[k] for k in fields} if all(pos.get(k) for k in fields) else {}

    def _exit_binding(self, pos: Dict[str, Any], **basis: Any) -> Dict[str, Any]:
        # Binds a direct exit to its position lifetime and rule basis, so a verified partial cancel can retry.
        identity = self._close_identity(pos)
        return {**identity, "direct_exit": basis} if identity else {}

    @staticmethod
    def _retry_authority(request, prior, identity):
        # A settled cancel carries no authority. The current request must be bound to this lifetime: the same rule
        # must ask exactly as before, and a different rule that applies now is an independent exit.
        def rule(r):
            return tuple(sorted(r["direct_exit"])) if r.get("direct_exit") else tuple(
                k for k in ("b277", "compass", "replay") if r.get(k)) or ("opposite",)

        def bound(r):
            return isinstance(r, dict) and all(r.get(k) == v for k, v in identity.items())

        return bool(identity) and bound(request) and (prior is None or bound(prior) and (
            request == prior or rule(request) != rule(prior)))

    def _position_lifetime(self, pos: Dict[str, Any], live: Dict[str, Any]) -> Dict[str, Any]:
        fields = ("side", "pos_id", "pos_ctime", "pos_side_param")
        observed = {k: live[k] for k in fields if live.get(k)}
        created = int(live.get("pos_ctime") or 0)
        awaiting = pos.get("awaiting_identity_ms", 0)
        booked = (awaiting and pos.get("entry_cl_ord_id") and pos.get("side") == live["side"]
                  and 0 <= awaiting - created <= float(self.cfg.get("dedupe_window_s", 60)) * 1000)
        legacy = (pos and not pos.get("pos_ctime")
                  and (created or (live.get("pos_id") and not pos.get("pos_id") and not awaiting))
                  and pos.get("opened_ms") != created and not booked)
        if legacy or any(pos.get(k) and pos[k] != v for k, v in observed.items()):
            # A new or unprovable lifetime inherits no close authority, only the exchange time before which a
            # position row cannot yet show an earlier close's fill on this market.
            stale = max(int(pos.get("stale_before_ms") or 0), *(int((self.state.get(k) or {}).get("fill_floor_ms") or 0)
                                                                for k in ("close_order", "protective_close_refusal")))
            # The latest earlier close keeps its order evidence (no request, lifetime or retry authority) so it can
            # still be reconciled; legacy = the identity only arrived late, so it may be this very position.
            old = self.state.get("close_order") or self.state.get("protective_close_refusal") or {}
            prior = ({k: v for k, v in old.items() if k not in PRIOR_DROPPED} if old.get("cl_ord_id")
                     else pos.get("prior_close"))
            if prior:   # its own side stays as evidence; a proven replacement is never the same position
                prior = dict(prior, same_possible=bool(legacy), side=prior.get("side") or pos.get("side"),
                             pos_side_param=prior.get("pos_side_param") or pos.get("pos_side_param"))
            pos = {"opened_ms": created or now_ms(), **observed, **({"stale_before_ms": stale} if stale else {}),
                   **({"prior_close": prior} if prior else {})}
            self.state.update(risk_position=pos, close_asked=None, close_order=None, compass_cross_check=None,
                              stop=None, tp=None, protective_close_refusal=None)
            return pos
        updated = {**pos, **observed}
        updated.setdefault("opened_ms", created or now_ms())
        if created:
            updated.pop("awaiting_identity_ms", None)
        return updated

    def _discretionary_close_position(self) -> Optional[Dict[str, Any]]:
        # Keep cached protection on a lookup failure. Require fresh exchange evidence before closing.
        if not self._stop_lookup_ok:
            return None
        stop = self.state.get("stop") or {}
        if not stop.get("confirmed") or not stop.get("algo_id"):
            return None
        try:
            live = self.fetch_position()
        except Exception as e:
            self._ev("exit_check_failed", error=str(e))
            return None
        if live:
            pos = self.state.get("risk_position") or {}
            identity = self._close_identity(pos)
            if (self._position_lifetime(pos, live) == pos and identity
                    and all(live.get(k) == identity[k] for k in ("side", "pos_id", "pos_ctime")) and self._confirm(
                        stop["algo_id"], stop["px"], live["sz"], live=live)):
                return live
        return None

    stop_trigger_grace_cap_s = math.inf

    _EXPOSURE = ("side", "sz", "entry_px", "pos_side_param", "pos_id", "pos_ctime")

    def _same_exposure(self, rows):
        return (all(rows) and math.isfinite(rows[0]["sz"]) and rows[0]["sz"] > 0
                and all(r.get(k) == rows[0].get(k) for r in rows for k in self._EXPOSURE))

    @staticmethod
    def _reads_gap(rows):
        # Why these position reads, in order, cannot show that nothing happened between them (None when they can).
        if not all(rows):
            return "a position read was empty"
        if not all(r.get("pos_id") and r.get("pos_ctime") for r in rows):
            return "a position read had no full identity"
        if not all(r.get("u_time") for r in rows):
            return "a position read had no exchange time"
        if any(b["u_time"] < a["u_time"] for a, b in zip(rows, rows[1:])):
            return "a position read was older than an earlier one"
        return None

    def _fresh_exposure(self, live):
        # A fresh read shows the same lifetime, side, size, entry and posSide as this pass's snapshot. Shortcut: the
        # read and the submission are not atomic (the close is reduce-only; a later change is seen by the next pass).
        return self._same_exposure([live, self.fetch_position()])

    def _followed_stop(self, stop, live):
        # The followed stop through read_algo (LiveRisk adds its history and keeps a fired one's attribution):
        # "fired", "live" or "ended" with its row, or None when no valid answer names its state.
        aid = stop["algo_id"]
        if ((self.state.get("risk_position") or {}).get("triggered_stop") or {}).get("algo_id") == aid:
            return "fired", {}
        try:
            row = self.read_algo(aid)
        except Exception as e:  # noqa: BLE001  unreadable: no evidence either way
            self._ev("algo_read_failed", algo_id=aid, error=str(e))
            return None, {}
        if not self._own_stop_row(row, aid, live["side"], live.get("pos_side_param"), stop.get("algo_cl_ord_id")):
            return None, {}
        return {"effective": "fired", "partially_effective": "fired", "live": "live"}.get(row["state"], "ended"), row

    def _outage_stop_check(self, pos, live, timer):
        # Shared by the timer and a breach while the stop list is unreadable. A fired stop gets its grace (saved, so it
        # holds through a restart) instead of an overlapping close. A live stop at full size and at (or tighter than)
        # the kept floor is coverage again: it ends the timer and the pass goes on (a breach still closes). An unknown
        # state is no evidence of absence or of a fire: the close then rests only on independent evidence, no working
        # reduce-only order (read before) and a fresh unchanged position (read last); a stop that fired and filled
        # changes the position. shortcut: a fire whose order is not listed yet between those reads is not seen; the
        # close is reduce-only.
        stop = self.state.get("stop") or {}
        aid = stop.get("algo_id")
        if not aid or ((pos.get("fired_algo_grace") or {}).get("stop") or {}).get("algo_id") == aid:
            return None
        seen, row = self._followed_stop(stop, live)
        self._slow_lookup, self._unknown_stop = True, seen is None   # see _close_remaining's last checks
        if seen == "fired":
            grace = dict(pos.get("fired_algo_grace") or {}, stop={"algo_id": aid, "since_ms": now_ms()})
            self.state.update(risk_position=dict(self.state.get("risk_position") or pos, fired_algo_grace=grace),
                              stop=dict(stop, confirmed=False))
            self._ev("exit_in_progress", by="okx_order_fired", algo_ids=[aid], remaining=live["sz"])
            return {"action": "exit_in_progress"}
        if seen is None:
            self._ev("stop_state_unknown", algo_id=aid, remaining=live["sz"])
            return None
        floor, px = (self.state.get("risk_position") or pos).get("stop_floor_px"), _f(row.get("slTriggerPx"))
        if (timer and seen == "live" and self._usable_stop(row, live["side"], live.get("pos_side_param"))
                and abs(_f(row["sz"]) - live["sz"]) <= 1e-12 and floor is not None
                and (px >= floor if live["side"] == "long" else px <= floor)):
            if not self._fresh_exposure(live):
                return {"action": "position_changed"}
            held = dict(self.state.get("risk_position") or pos)
            held.pop("unprotected_since_ms", None)
            self.state.update(risk_position=dict(held, stop_floor_px=px),
                              stop=self._covering(dict(stop, px=px, sz=_f(row["sz"])), live["sz"]))
            self._ev("protection_restored", algo_id=aid, trigger_px=px)
            return {"action": "hold", "restored": True}
        return None

    def _same_fired_stop_exposure(self, pos, live):
        identity = self._close_identity(pos)
        if not identity or not math.isfinite(live["sz"]) or live["sz"] <= 0:
            return False
        fresh = self.fetch_position()
        return fresh and all(fresh.get(k) == live.get(k) == identity[k]
                             for k in ("side", "pos_id", "pos_ctime")) and all(
            fresh.get(k) == live.get(k) for k in ("sz", "entry_px", "pos_side_param"))

    def _protect(self, live: Optional[Dict[str, Any]]) -> Dict[str, Any]:
            self._stop_lookup_ok = False
            self._stop_unverified = False   # set by a duplicate cleanup that could not confirm the kept stop after it
            if (self.state.get("risk_position") or {}).get("unseen"):   # our own fill first, so
                self._guard_fill(self.state.get("stop"))                # a failed positions read never blocks its stop
                if self._stop_unverified:   # it cancelled a duplicate: decide nothing on the older snapshot
                    return {"action": "exit_check_failed"}
            if live is None:
                live = self.fetch_position()
            stop = self.state.get("stop")
            if not live and (stop or self.state.get("risk_position")):
                live = self._second_look()
            if not live:
                return self._handle_flat(stop)   # it keeps the stop while an entry or a fresh fill is unresolved
            self._held_logged = False
            existing = self.state.get("risk_position") or {}
            pos = self._anchor_shrink(self._position_lifetime(existing, live), live)
            if pos != existing:
                self.state.set("risk_position", pos)
            stop = self.state.get("stop")
            opened = pos.get("opened_ms") or 0
            # what OKX really has, once per pass: a stop or take-profit order of ours that is gone is set again
            try:
                rows: Optional[List[Dict[str, Any]]] = self._pending_algos()
                self._stop_lookup_ok = True
            except Exception as e:  # noqa: BLE001  cannot check now: keep what we had, check again next pass
                rows = None
                self._ev("stop_lookup_failed", error=str(e))
                list_ambiguous = isinstance(e, StopListAmbiguous)
                cached = self.state.get("stop")
                if cached and (list_ambiguous or (cached.get("confirmed")
                                                  and abs(float(cached.get("sz") or 0) - live["sz"]) > 1e-12)):
                    # an ambiguous list, or a cached size the position no longer has: not coverage any more
                    self.state.set("stop", self._covering(cached, None, unverified=True))
                    stop = self.state.get("stop")   # no hold, TP or amend on it until a clean list
            else:
                list_ambiguous = False
            tighter = max if live["side"] == "long" else min
            cached_px, floor = (stop or {}).get("px"), pos.get("stop_floor_px")
            if cached_px:
                floor = tighter(floor, cached_px) if floor else cached_px
                if pos.get("stop_floor_px") != floor:
                    pos["stop_floor_px"] = floor
                    self.state.set("risk_position", pos)
            prior = pos.get("fired_algo_grace") or {}
            fired_stop = prior.get("stop") or {}
            recovering = rows is None and fired_stop.get("algo_id") and isinstance(fired_stop.get("since_ms"), int)
            current_stop = ambiguous = False
            if rows is not None:
                # The verified trigger remains authoritative if the pending list briefly lags.
                if fired_stop.get("algo_id"):
                    rows = [r for r in rows if r.get("algoId") != fired_stop["algo_id"]]
                pending = {r.get("algoId"): r for r in rows}
                for key in ("stop", "tp"):
                    cached = self.state.get(key) or {}
                    row = pending.get(cached.get("algo_id"))
                    if row is not None and not self._algo_closes(row, live["side"], live.get("pos_side_param")):
                        self.state.set(key, None)
                stop = self.state.get("stop")
                # An unverified stop is not claimed, but is still followed: gone (fired, with its grace) or back.
                held = {"stop": stop if stop and (stop.get("confirmed") or stop.get("unverified_ms")
                                                   or stop.get("algo_id") == fired_stop.get("algo_id")) else None,
                        "tp": self.state.get("tp")}
                gone = {key: algo["algo_id"] for key, algo in held.items()
                        if algo and algo.get("algo_id") and algo["algo_id"] not in pending}
                fired = {}
                now = now_ms()
                retry_s = float(self.cfg.get("close_retry_s", 5))
                waiting = []
                for key, aid in gone.items():
                    receipt = prior.get(key) or {}
                    if receipt.get("algo_id") == aid and isinstance(receipt.get("since_ms"), int):
                        since = receipt["since_ms"]
                    elif self._algo_fired(aid, (held.get(key) or {}).get("algo_cl_ord_id")):
                        since = now
                    else:
                        continue
                    fired[key] = {"algo_id": aid, "since_ms": since}
                    limit = min(retry_s, self.stop_trigger_grace_cap_s) if key == "stop" else retry_s
                    if now - since < limit * 1000:
                        waiting.append(aid)
                # LiveRisk may have saved attribution while reading the algo.
                ledger = (self.state.get("risk_position") or {}).get("triggered_stop")
                if ledger:
                    pos["triggered_stop"] = ledger
                if waiting and len(waiting) == len(fired):
                    pos["fired_algo_grace"] = fired
                    if "stop" in fired:
                        self.state.update(risk_position=pos, stop=dict(stop, confirmed=False))
                    else:
                        self.state.set("risk_position", pos)
                    self._ev("exit_in_progress", by="okx_order_fired", algo_ids=waiting, remaining=live["sz"])
                    return {"action": "exit_in_progress"}
                had_grace = pos.pop("fired_algo_grace", None) is not None
                if gone:
                    self.state.update(risk_position=pos, **dict.fromkeys(gone))
                    self._ev("protection_missing", algo_ids=list(gone.values()),
                             message="the stop or take-profit order is no longer on OKX: the bot places it again")
                    if "stop" in gone:
                        stop = None
                elif had_grace:
                    self.state.set("risk_position", pos)
            elif recovering:
                limit = min(float(self.cfg.get("close_retry_s", 5)), self.stop_trigger_grace_cap_s)
                if now_ms() - fired_stop["since_ms"] < limit * 1000:
                    if stop and stop["algo_id"] == fired_stop["algo_id"] and stop.get("confirmed"):
                        self.state.set("stop", dict(stop, confirmed=False))
                    return {"action": "exit_check_failed"}
                if stop and stop["algo_id"] == fired_stop["algo_id"]:
                    stop = None
                    self.state.set("stop", None)
                elif stop:
                    observed = self._confirm(stop["algo_id"], None, None, live=live)
                    ledger = (self.state.get("risk_position") or {}).get("triggered_stop")
                    if ledger:
                        pos["triggered_stop"] = ledger
                    if observed:
                        stop = self._covering(dict(stop, **observed), live["sz"])
                        current_stop = True
                        self.state.set("stop", stop)
                    else:
                        self.state.set("stop", dict(stop, confirmed=False))
                        stop = None
            # no stop yet (e.g. OKX created it from the entry's attached stop-loss), or OKX gave an id we could not
            # confirm (it may have been cancelled at once): only a stop OKX lists as pending counts
            if rows is not None:
                if stop and (stop.get("confirmed") or stop.get("unverified_ms")):
                    row = pending.get(stop["algo_id"])
                    if row and self._usable_stop(row, live["side"], live.get("pos_side_param")):
                        current_stop = True
                        observed = self._covering(dict(stop, px=_f(row["slTriggerPx"]), sz=_f(row["sz"])), live["sz"])
                        if stop != observed:
                            self.state.set("stop", observed)
                        stop = observed
                    else:
                        stop = None
                        self.state.set("stop", None)
                if not current_stop:
                    stop = self._adopt_stops(live["side"], self.fetch_our_stops(rows),
                                             live.get("pos_side_param"), size=live["sz"])
                    current_stop = stop is not None
                    if self._stop_unverified:
                        return {"action": "exit_check_failed"}   # nothing more on a list that changed under us
            elif not recovering and ((stop or {}).get("unverified_ms") or list_ambiguous):
                ambiguous = True   # no adoption, placement, amend or TP until a readable list; a breach still closes
            elif not recovering and (not stop or not stop.get("confirmed")):
                stop = self._adopt_stops(live["side"], ps=live.get("pos_side_param"), size=live["sz"])
                current_stop = stop is not None
                if self._stop_unverified:
                    return {"action": "exit_check_failed"}
            if current_stop:
                floor = tighter(floor, stop["px"]) if floor else stop["px"]
                pos["stop_floor_px"] = floor
            protected = current_stop and abs(stop["sz"] - live["sz"]) <= 1e-12 and stop["px"] == floor
            uncovered = (rows is not None or not stop or current_stop) and not protected and not ambiguous
            # Known undercoverage (a followed stop smaller than the position, or behind the kept price floor) keeps its
            # emergency timer through unreadable lists; a generic outage alone does not start it.
            behind = stop and (float(stop.get("sz") or 0) < live["sz"] - 1e-12 or stop.get("px") != floor)
            short = behind and (ambiguous or (rows is None and not recovering and pos.get("unprotected_since_ms")))
            if protected and rows is not None and now_ms() - int(opened) < float(self.cfg.get("dedupe_window_s", 60)) * 1000:
                if self._cancel_extra_stops(stop, rows, live):   # our own stop raced the attached one: keep one
                    return {"action": "exit_check_failed"}   # the kept stop is not verified: no action on stale coverage
            pos.update({"side": live["side"], "sz": live["sz"],
                        "entry_px": live["entry_px"] or pos.get("entry_px"),
                        "pos_side_param": live["pos_side_param"]})
            pos.pop("unseen", None)   # OKX lists it now
            if protected:
                pos.pop("unprotected_since_ms", None)
            elif uncovered or short:
                pos.setdefault("unprotected_since_ms", now_ms())
            if short:
                self.state.set("risk_position", pos)
                timed_out = self._uncovered_exit(pos, live)
                if timed_out:
                    return timed_out
            mark = None
            try:
                mark = self.fetch_mark()
            except Exception as e:
                self._ev("mark_read_failed", error=str(e))
            mark = mark or live.get("mark_px")
            if not mark or not pos.get("entry_px"):
                self.state.set("risk_position", pos)
                self._ev("cannot_evaluate", reason="missing mark or entry price")
                if uncovered:
                    prior = pos.get("required_stop_px")
                    req = tighter(prior, floor) if prior and floor else prior or floor
                    if stop or req:
                        repaired = self._repair_coverage(pos, live, stop, req, {"binding": pos.get("stop_binding")})
                        if repaired["action"] in ("placed", "amended", "dry_run"):
                            return repaired
                    return self._uncovered_exit(pos, live) or {"action": "none"}
                return {"action": "none"}
            cfg = self._exit_cfg(pos)
            side = pos["side"]
            best = pos.get("best_px") or pos["entry_px"]
            best = max(best, mark) if side == "long" else min(best, mark)
            pos["best_px"] = best
            level = None
            if cfg.get("sr_lookback"):   # *_bodem rules: take the profit just before an earlier bottom/top
                if ("sr_level" not in pos or pos.get("sr_bar") != pos.get("atr_bar")   # sr_swing: a position from
                        or pos.get("sr_n") != int(cfg["sr_lookback"])                  # before that search reads again
                        or pos.get("sr_swing") != cfg.get("sr_swing")):
                    self._read_level(pos, cfg)
                level = pos.get("sr_level")
            tp_lv = level_tp(side, pos["entry_px"], cfg, pos.get("atr"), level)

            prev = stop.get("px") if stop else None
            calc = compute_required_stop(side, pos["entry_px"], best, cfg, floor, live.get("liq_px"),
                                         self.inst.tick_sz, atr=pos.get("atr"),
                                         liq_buffer=self.liq_buffer(pos["entry_px"]))
            req = calc["required"]
            dist, sgn = stop_distances(pos["entry_px"], best, cfg, pos.get("atr")), (1 if side == "long" else -1)
            if tp_lv:
                dist["tp"] = tp_lv   # also moves the TP order on OKX (_sync_tp below)
            own = pos.get("exit_overrides") or {}
            same_side = (own.get("compass_target_basis") or {}).get("side") == side
            booked, target = own.get("compass_entry") or {}, own.get("compass_target_fill") or {}
            fill_target = (target.get("px") if same_side and target.get("sz") == booked.get("sz")
                           and target.get("ord_id") == booked.get("ord_id") else None)
            target_px = fill_target if fill_target is not None else (
                pos["entry_px"] + sgn * dist["tp"] if dist["tp"] else None)
            pos.update({"be_px": pos["entry_px"] + sgn * dist["be"] if dist["be"] else None,   # for the dashboard
                        "tp_px": target_px,
                        "sr_px": level, "sr_used": tp_lv is not None,
                        "upl": live.get("upl"), "fee": live.get("fee"), "funding_fee": live.get("funding_fee"),
                        "ccy": live.get("ccy")})
            pos.update({"liq_px": live.get("liq_px"), "mark_px": mark, "mark_ts_ms": now_ms(),
                        "required_stop_px": req, "stop_binding": calc["binding"],
                        "trail_active": calc["trail_active"], "stop_mode": calc["stop_mode"],
                        "liq_buffer_px": calc["liq_buffer"], "inst_id": self.inst.inst_id})
            self.state.set("risk_position", pos)

            if stop_breached(side, mark, req):
                self._ev("stop_breached", mark=mark, required=req, confirmed=prev, binding=calc["binding"])
                intent = self.state.get("close_order") or self.state.get("protective_close_refusal")
                repair_first = uncovered and intent and (live["sz"] != intent["sz"] or intent.get("growth"))
                if repair_first:
                    repaired = self._repair_coverage(pos, live, stop, req, calc)
                    if repaired["action"] in ("placed", "amended", "dry_run"):
                        return {"action": "exit_in_progress"}
                close = self._close_remaining(live, reason=f"mark {mark} past required stop {req}",
                                              protective=True, uncovered=uncovered)
                if uncovered and not repair_first and close["action"] in (
                    "exit_in_progress", "exit_check_failed", "close_failed"
                ):
                    self._repair_coverage(pos, live, stop, req, calc)
                return close

            tp_px = round_to_tick(target_px, self.inst.tick_sz, side) if target_px is not None else None
            tp = (sgn * (fill_target - pos["entry_px"]) if fill_target else dist["tp"]) / pos["entry_px"]
            has_tp = fill_target is not None or tp > 0
            gain = (mark / pos["entry_px"] - 1) * sgn

            def reached_at(px):
                return sgn * (px - fill_target) >= 0 if fill_target else tp > 0 and (px / pos["entry_px"] - 1) * sgn >= tp

            def still_reached():   # a retry re-reads the mark after its order and position reads
                px = self.fetch_mark()
                return bool(px) and reached_at(px)

            reached = reached_at(mark)
            if uncovered:
                repaired = self._repair_coverage(pos, live, stop, req, calc)
                if repaired["action"] not in ("placed", "amended", "dry_run"):
                    return self._uncovered_exit(pos, live) or repaired
                kept = self.state.get("stop") or {}
                if (repaired["action"] != "dry_run" and rows is not None and kept.get("confirmed")
                        and abs(kept["sz"] - live["sz"]) <= 1e-12
                        and now_ms() - int(opened) < float(self.cfg.get("dedupe_window_s", 60)) * 1000
                        and self._cancel_extra_stops(kept, rows, live)):
                    return {"action": "exit_check_failed"}   # the kept stop is not verified: no TP or report on it
                if has_tp and not recovering:
                    self._sync_tp(live, tp_px, rows)
                return repaired

            if recovering:
                if (req > prev if side == "long" else req < prev) and abs(req - prev) >= max(
                    float(self.cfg.get("min_amend_ticks", 1)) * (self.inst.tick_sz or 0), 1e-12
                ):
                    return self._repair_coverage(pos, live, stop, req, calc)
                return {"action": "hold", "required": req, "confirmed": prev}

            closing = None
            if reached and protected:
                if self._okx_tp_state() in ("effective", "partially_effective"):
                    self._ev("exit_in_progress", by="okx_take_profit", remaining=live["sz"])
                    return {"action": "exit_in_progress"}
                self._ev("take_profit", mark=mark, entry_px=pos["entry_px"], gain_pct=round(gain * 100, 3),
                         message=f"profit taken: price {gain:+.2%} (target +{tp:.2%})")
                closing = self._close_remaining(live, reason=f"take profit {gain:+.2%} (target +{tp:.2%})",
                                                close_request=self._exit_binding(pos, take_profit=tp_px),
                                                recheck=still_reached)
            elif protected and time_exit_due(pos.get("opened_ms"), now_ms(), cfg, calc["trail_active"]):
                self._ev("time_exit", opened_ms=pos.get("opened_ms"), max_hold_minutes=cfg.get("max_hold_minutes"),
                         mark=mark)
                closing = self._close_remaining(live, reason=f"time exit after {cfg.get('max_hold_minutes')} min",
                                                close_request=self._exit_binding(pos, max_hold_minutes=cfg.get("max_hold_minutes")))
            # A deferred close still moves the exchange stop to the required level below.
            if closing and closing["action"] not in ("exit_in_progress", "exit_check_failed", "close_failed", "hold"):
                return closing

            if ambiguous:
                return {"action": "exit_check_failed"}
            min_move = float(self.cfg.get("min_amend_ticks", 1)) * (self.inst.tick_sz or 0)
            tighter = req > prev if side == "long" else req < prev
            if tighter and abs(req - prev) >= max(min_move, 1e-12):
                ok = self._amend(stop, new_px=req, calc=calc, live=live)
                res = {"action": "amended" if ok else "amend_failed", "required": req,
                       "confirmed": self.state.get("stop", {}).get("px")}
            else:
                res = {"action": "hold", "required": req, "confirmed": prev}
            if closing and closing["action"] != "hold":
                return closing
            if has_tp:   # the stop first, then the take-profit order on OKX
                self._sync_tp(live, tp_px, rows)
            return res

    _DURABLE = ("prior_close", "boundary_shrink", "triggered_stop", "fired_algo_grace")

    def _repair_coverage(self, pos, live, stop, req, calc):
        # This pass's record of the position may predate evidence saved during the pass (the earlier close's
        # bounds, a size bound, a fire): those come from the stored record of the same lifetime, never from pos.
        stored = self.state.get("risk_position") or {}
        if any(stored.get(k) and pos.get(k) and stored[k] != pos[k] for k in ("side", "pos_id", "pos_ctime")):
            return {"action": "position_changed"}   # a new lifetime was saved meanwhile: nothing carried over
        for key in self._DURABLE:
            if key in stored:
                pos[key] = stored[key]
            else:
                pos.pop(key, None)
        fired = (pos.get("fired_algo_grace") or {}).get("stop")
        if fired and not self._stop_lookup_ok:
            try:
                if not self._same_fired_stop_exposure(pos, live):
                    return {"action": "position_changed"}
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
            if not stop and not self.dry_run:
                if req is None or fired.get("replacement_attempted") or self.state.get("stop"):
                    return {"action": "exit_check_failed"}
                # Persist before submission: a timeout or crash can hide an accepted replacement.
                fired["replacement_attempted"] = True
                self.state.set("risk_position", pos)
        if stop:
            best = max if live["side"] == "long" else min
            px = best(req, stop["px"]) if req is not None else stop["px"]
            amended = self._amend(stop, new_px=px if px != stop["px"] else None, new_sz=live["sz"],
                                  calc=calc, live=live)
            res = {"action": "amended" if amended else "amend_failed", "required": req,
                   "confirmed": (self.state.get("stop") or {}).get("px")}
        else:
            res = self._place_stop(pos, live["sz"], req, calc)
        if res["action"] in ("placed", "amended", "dry_run"):
            if res.get("confirmed") is not None:
                pos["stop_floor_px"] = res["confirmed"]
            pos.pop("unprotected_since_ms", None)
            self.state.set("risk_position", pos)
        return res

    def _uncovered_exit(self, pos, live):
        since = pos["unprotected_since_ms"]
        limit_s = float(self.cfg.get("unprotected_close_s", 20))
        elapsed = (now_ms() - since) / 1000
        if elapsed >= limit_s:
            self._ev("unprotected_close", seconds=round(elapsed, 1), limit_s=limit_s)
            done = self._close_remaining(live, reason=f"no stop could be placed for {limit_s:g}s",
                                         protective=True, uncovered=True, timer=True)
            if not done.get("restored"):
                return done
            pos.pop("unprotected_since_ms", None)   # coverage again: the pass goes on with it (a breach still closes)
            pos["stop_floor_px"] = (self.state.get("risk_position") or {}).get("stop_floor_px", pos.get("stop_floor_px"))
        return None

    def _sync_tp(self, live: Dict[str, Any], px: float, rows: Optional[List[Dict[str, Any]]] = None) -> None:
        """The take-profit as an order on OKX (reduce-only, triggered by TP_TRIGGER, market), so it is also taken
        while this bot is off. Replaced when entry or size changed, or when it still triggers on another price than
        TP_TRIGGER (a legacy order); a refusal is retried after TP_RETRY_S, and the bot-side check
        in protect() still closes at the same target."""
        tp, sz, half = self.state.get("tp") or {}, live["sz"], (self.inst.tick_sz or 1e-9) / 2
        if (tp.get("algo_id") and tp.get("type") == TP_TRIGGER and abs(float(tp["px"]) - px) < half
                and abs(float(tp["sz"]) - sz) < 1e-12):
            return
        if self.dry_run or now_ms() - int(tp.get("failed_ms") or 0) < TP_RETRY_S * 1000:
            return
        try:   # already on OKX with this price and size (e.g. a restart with an old state file): keep that one
            ours = [r for r in self.fetch_our_tps(rows)
                    if self._algo_closes(r, live["side"], live.get("pos_side_param"))]
            same = [t for t in ours if abs((_f(t.get("tpTriggerPx")) or 0) - px) < half
                    and abs((_f(t.get("sz")) or 0) - sz) < 1e-12 and t.get("tpTriggerPxType") == TP_TRIGGER][:1]
        except Exception as e:  # noqa: BLE001
            ours, same = None, []
            self._ev("take_profit_read_failed", error=str(e))
        if same:
            self._cancel_stops([t for t in ours if t is not same[0]], "take_profit_orders_replaced")
            self.state.set("tp", {"algo_id": same[0]["algoId"], "algo_cl_ord_id": same[0].get("algoClOrdId"),
                                  "px": px, "sz": sz, "at_ms": now_ms(), "type": TP_TRIGGER})
            self._ev("take_profit_order_adopted", algo_id=same[0]["algoId"], trigger_px=px, sz=sz)
            return
        cl = f"{TP_PREFIX}{now_ms()}"[:32]
        body = {"instId": self.inst.inst_id, "tdMode": self._td_mode(),
                "side": "sell" if live["side"] == "long" else "buy", "ordType": "conditional",
                "sz": self._sz_str(sz), "reduceOnly": True, "algoClOrdId": cl,
                "tpTriggerPx": self._px_str(px), "tpOrdPx": "-1", "tpTriggerPxType": TP_TRIGGER}
        if live.get("pos_side_param") in ("long", "short"):
            body["posSide"] = live["pos_side_param"]
            body.pop("reduceOnly")  # long/short mode: closing side is implied
        try:
            self._cancel_stops(ours or [], "take_profit_orders_replaced")
            res = self.client.post("/api/v5/trade/order-algo", body)
            r = res[0] if res else {}
            if str(r.get("sCode", "0")) != "0" or not r.get("algoId"):
                raise RuntimeError(f"sCode={r.get('sCode')} sMsg={r.get('sMsg')}")
        except Exception as e:
            self.state.set("tp", {"failed_ms": now_ms()})
            self._ev("take_profit_order_failed", error=str(e), trigger_px=px, sz=sz,
                     message=f"OKX refused the take-profit order, retry in {TP_RETRY_S}s; the bot takes the profit itself")
            return
        self.state.set("tp", {"algo_id": r["algoId"], "algo_cl_ord_id": cl, "px": px, "sz": sz, "at_ms": now_ms(),
                              "type": TP_TRIGGER})
        self._ev("take_profit_order_placed", algo_id=r["algoId"], trigger_px=px, sz=sz, trigger_type=TP_TRIGGER,
                 message=f"take-profit order on OKX at {self._px_str(px)}")

    def _okx_tp_state(self) -> Optional[str]:
        """State of our take-profit order on OKX (effective = it fired), or None."""
        aid = (self.state.get("tp") or {}).get("algo_id")
        if not aid:
            return None
        try:
            return (self.read_algo(aid) or {}).get("state")
        except Exception as e:
            self._ev("take_profit_read_failed", algo_id=aid, error=str(e))
            return None

    def _algo_fired(self, algo_id: str, cl_id: Optional[str] = None) -> bool:
        try:
            return self._owned_fire(algo_id, cl_id)
        except Exception as e:  # noqa: BLE001  unknown: set protection again rather than wait
            self._ev("algo_read_failed", algo_id=algo_id, error=str(e))
            return False

    def _owned_fire(self, algo_id, cl_id=None):
        # A fire counts only for this position's own order (_own_stop_row); a fire already validated and kept
        # (triggered_stop) stays valid through replacement and restart. A read failure raises.
        held = self.state.get("risk_position") or {}
        if (held.get("triggered_stop") or {}).get("algo_id") == algo_id:
            return True
        row = self.read_algo(algo_id)
        return (bool(row) and row.get("state") in ("effective", "partially_effective")
                and self._own_stop_row(row, algo_id, held.get("side"), held.get("pos_side_param"), cl_id))

    def _place_stop(self, pos: Dict[str, Any], sz: float, px: float, calc: Dict[str, Any]) -> Dict[str, Any]:
        cl = f"{ALGO_PREFIX}{now_ms()}"[:32]
        body = {"instId": self.inst.inst_id, "tdMode": self._td_mode(),
                "side": "sell" if pos["side"] == "long" else "buy", "ordType": "conditional",
                "sz": self._sz_str(sz), "reduceOnly": True, "algoClOrdId": cl,
                "slTriggerPx": self._px_str(px), "slOrdPx": "-1", "slTriggerPxType": "mark"}
        if pos.get("pos_side_param") in ("long", "short"):
            body["posSide"] = pos["pos_side_param"]
            body.pop("reduceOnly")  # long/short mode: closing side is implied
        if self.dry_run:
            self._ev("stop_place_dry_run", body=body)
            return {"action": "dry_run", "required": px}
        try:
            rows = self.client.post("/api/v5/trade/order-algo", body)
            r = rows[0] if rows else {}
            if str(r.get("sCode", "0")) != "0" or not r.get("algoId"):
                raise RuntimeError(f"sCode={r.get('sCode')} sMsg={r.get('sMsg')}")
        except Exception as e:
            self._ev("stop_place_failed", error=str(e), trigger_px=px, sz=sz)
            # unprotected position: if this keeps failing the next pass retries; nothing else to keep.
            return {"action": "place_failed", "required": px}
        confirmed = self._confirm(r["algoId"], px, sz, live=pos)
        if not confirmed:
            self._ev("stop_place_unconfirmed", algo_id=r["algoId"])
            self.state.set("stop", {"algo_id": r["algoId"], "algo_cl_ord_id": cl, "px": px, "sz": sz,
                                    "confirmed": False})
            return {"action": "placed_unconfirmed", "required": px}
        self.state.set("stop", {"algo_id": r["algoId"], "algo_cl_ord_id": cl, "px": confirmed["px"],
                                "sz": confirmed["sz"], "confirmed": True, "at_ms": now_ms()})
        self._ev("stop_placed", algo_id=r["algoId"], trigger_px=confirmed["px"], sz=confirmed["sz"],
                 binding=calc["binding"], trigger_type="mark")
        return {"action": "placed", "required": px, "confirmed": confirmed["px"]}

    def _confirm(self, algo_id: str, px: Optional[float], sz: Optional[float],
                 *, live: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, float]]:
        try:
            a = self.read_algo(algo_id)
        except Exception as e:
            self._ev("stop_confirm_failed", algo_id=algo_id, error=str(e))
            return None
        if (not isinstance(a, dict) or a.get("state") not in LIVE_ALGO_STATES
                or a.get("algoId", algo_id) != algo_id):
            return None
        if live is not None and (a.get("algoId") != algo_id
                                 or not self._usable_stop(a, live["side"], live.get("pos_side_param"))):
            return None
        got_px, got_sz = _f(a.get("slTriggerPx")), _f(a.get("sz"))
        if not all(v is not None and math.isfinite(v) and v > 0 for v in (got_px, got_sz)):
            return None
        if px is not None and abs(got_px - px) > (self.inst.tick_sz or 1e-9) / 2:
            return None
        if sz is not None and abs(got_sz - sz) > 1e-12:
            return None
        if a.get("slTriggerPxType") not in (None, "", "mark"):
            return None
        return {"px": got_px, "sz": got_sz}

    def _amend(self, stop: Dict[str, Any], new_px: Optional[float] = None, new_sz: Optional[float] = None,
               calc: Optional[Dict[str, Any]] = None, *, live: Optional[Dict[str, Any]] = None) -> bool:
        body: Dict[str, Any] = {"instId": self.inst.inst_id, "algoId": stop["algo_id"], "cxlOnFail": False}
        if new_px is not None:
            body.update({"newSlTriggerPx": self._px_str(new_px), "newSlOrdPx": "-1", "newSlTriggerPxType": "mark"})
        if new_sz is not None:
            body["newSz"] = self._sz_str(new_sz)
        if self.dry_run:
            self._ev("stop_amend_dry_run", body=body)
            return False
        try:
            rows = self.client.post("/api/v5/trade/amend-algos", body)
            r = rows[0] if rows else {}
            if str(r.get("sCode", "0")) != "0":
                raise RuntimeError(f"sCode={r.get('sCode')} sMsg={r.get('sMsg')}")
        except Exception as e:
            self._ev("stop_amend_failed", algo_id=stop["algo_id"], error=str(e), wanted_px=new_px, wanted_sz=new_sz,
                     kept_px=stop.get("px"), kept_sz=stop.get("sz"))
            self.state.set("stop", self._covering(stop, None, unverified=True))   # it may be gone: followed next pass
            return False
        px = stop["px"] if live is not None and new_px is None else new_px
        confirmed = self._confirm(stop["algo_id"], px, live["sz"] if live is not None else new_sz, live=live)
        if not confirmed:
            self._ev("stop_amend_unconfirmed", algo_id=stop["algo_id"], wanted_px=new_px, wanted_sz=new_sz,
                     kept_px=stop.get("px"))
            self.state.set("stop", self._covering(stop, None, unverified=True))
            return False
        upd = dict(stop)
        if new_px is not None:
            upd["px"] = confirmed["px"]
        if new_sz is not None:
            upd["sz"] = confirmed["sz"]
        upd.update({"confirmed": True, "at_ms": now_ms()})
        upd.pop("unverified_ms", None)   # confirmed at the live size just now
        self.state.set("stop", upd)
        self._ev("stop_amended", algo_id=stop["algo_id"], old_px=stop.get("px"), new_px=upd["px"],
                 old_sz=stop.get("sz"), new_sz=upd["sz"], binding=(calc or {}).get("binding"))
        return True

    def _close_remaining(self, live: Dict[str, Any], reason: str, *, protective: bool = False,
                         uncovered: bool = False, close_request: Optional[Dict[str, Any]] = None, timer: bool = False,
                         recheck: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
        # 1) exit already in progress? (our close order, any reduce-only order, or stop already triggered)
        self._slow_lookup = self._unknown_stop = False
        self._position_reads = [live]   # every read this attempt rests on, starting with the pass's own snapshot
        co = self.state.get("close_order")
        if protective and not co:
            co = self.state.get("protective_close_refusal")
        blocked = self._reconcile_prior_close(live)
        if blocked:
            return blocked
        try:
            pend = self._working_closes(co, live)
        except Exception as e:
            self._ev("exit_check_failed", error=str(e))
            return {"action": "exit_check_failed"}
        if pend:
            self._ev("exit_in_progress", orders=[p.get("ordId") for p in pend], remaining=live["sz"])
            return {"action": "exit_in_progress"}
        pos = self.state.get("risk_position") or {}
        if protective and not self._stop_lookup_ok:
            try:
                checked = self._outage_stop_check(pos, live, timer)
                if checked:
                    return checked
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
        if protective and not self._stop_lookup_ok and (pos.get("fired_algo_grace") or {}).get("stop"):
            try:
                if not self._same_fired_stop_exposure(pos, live):
                    return {"action": "position_changed"}
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
        ambiguity_retry, filled = False, None
        partial, known = (co or {}).get("partial_position"), self._close_identity(pos)
        # A close sent with an incomplete identity ("position": {}) that is still kept was never cleared by a
        # lifetime restart, so the cTime it was sent under is the one listed now: bind it once the identity is
        # complete. A legacy close (no "position" key, as B420 writes it) is never bound this way.
        if (co and "position" in co and not co["position"] and known and co == self.state.get("close_order")
                and (partial is None or (partial.get("pos_ctime") and all(known.get(k) == v for k, v in partial.items())))):
            co = dict(co, position=known)
            self.state.set("close_order", co)
        if co:
            age = now_ms() - max(int(co.get("at_ms", 0)), int(co.get("retry_at_ms", 0)))
            retry_due = age >= float(self.cfg.get("close_retry_s", 5)) * 1000
            seen, order = self._close_seen(co, live) if retry_due else ("recent", {})
            order_id = order.get("ordId")
            previous = co.get("exchange_state")
            cancellations = ("canceled", "mmp_canceled")
            terminal_states = (*cancellations, "rejected")
            refusal = co.get("refused_retry") or {}
            # A confirmed cancellation followed by a definitely refused retry stays settled through a lookup outage.
            # A legacy order carries no lifetime: its refusal is bound to the lifetime it was sent for.
            cached = (protective and uncovered and seen in ("absent", "unavailable", "invalid") and co.get("ord_id")
                      and previous in cancellations and refusal.get("position")
                      and refusal["position"] == (co.get("position") or self._close_identity(pos)))
            if cached:
                seen = previous
            if previous not in ("filled", "no_position"):
                updated = co
                if seen in ("live", "partially_filled", "filled", *terminal_states):
                    updated = dict(co, exchange_state=seen, ord_id=co.get("ord_id") or order_id,
                                   **self._order_evidence(co, order))
                elif seen == "conflicting_fill":
                    # Preserve the uncertainty across restart without recording a terminal fill.
                    updated = dict(co, conflicting_fill=True)
                elif seen == "contradicting" or (seen == "invalid_amounts" and previous in terminal_states):
                    # The exchange named this order without settling it: no cached settlement survives that.
                    updated = dict(co, exchange_state="contradicting")
                if updated != co:
                    self.state.set("close_order", updated)
                co = updated
            terminal = retry_due and (co.get("exchange_state") == "rejected"
                                      or (seen in cancellations and co.get("exchange_state") == seen))
            was_protective = co.get("protective", str(co.get("reason", "")).startswith(
                ("mark ", "no stop could be placed for ")))
            stale = age >= float(self.cfg.get("close_stale_s", 30)) * 1000
            # Keep the existing stale deadline when the lookup cannot corroborate a refusal.
            if (seen in ("invalid_amounts", "conflicting_fill", "contradicting")
                    or (co.get("conflicting_fill") and not (
                        protective and seen in cancellations and order_id and order_id == co.get("ord_id")))
                    or (previous == "rejected" and seen in ("unavailable", "invalid") and not stale)):
                terminal = False
            # Allow the original bounded retry with a working stop. Without full coverage,
            # recheck the exchange each retry window even if an earlier intent was voluntary.
            ambiguity_retry = (protective and (uncovered or (was_protective and not co.get("ambiguity_retry")))
                               and not co.get("conflicting_fill")
                               and not co.get("ord_id") and not co.get("exchange_state")
                               and (seen == "absent" or (stale and seen == "unavailable")
                                    or (uncovered and stale and seen == "invalid")))
            growth = co.get("growth") or {}
            filled_residual = (
                protective and uncovered and retry_due and seen == "filled"
                and co.get("exchange_state") == "filled" and order_id and order_id == co.get("ord_id")
                and growth.get("ord_id") == order_id and self._close_fill(order, co) == co["sz"]
                and math.isclose(live["sz"], growth["size"] - (co["sz"] - growth["filled"]),
                                 rel_tol=0, abs_tol=1e-12)
            )
            if not (terminal or ambiguity_retry or filled_residual):
                self._ev("exit_in_progress", ord_id=co.get("ord_id"), cl_ord_id=co.get("cl_ord_id"),
                         okx_state=seen, remaining=live["sz"])
                return {"action": "exit_in_progress"}
            try:
                # The rule is checked again first, so every read that authorizes the retry follows it.
                if recheck and not recheck():
                    return {"action": "hold"}
                fresh = self.fetch_position()
                self._position_reads.append(fresh)
                gap = self._unknown_stop and self._reads_gap(self._position_reads)
                if gap:   # missing or stale evidence: no lifetime decision (and no bound cleared) on this read
                    self._ev("position_evidence_missing", reason=gap, remaining=live["sz"])
                    return {"action": "exit_check_failed"}
                pos = self.state.get("risk_position") or {}
                if fresh and self._position_lifetime(pos, fresh) != pos:
                    return {"action": "position_changed"}
                identity = self._close_identity(pos)
                same = identity and co.get("position", identity) == identity and fresh and all(
                    fresh.get(k) == live.get(k) == identity[k] for k in ("side", "pos_id", "pos_ctime"))
                # Legacy position rows without identifiers can only match a local attempt with unchanged exposure.
                local = (not identity and fresh and fresh.get("entry_px")
                         and not any(p.get(k) for p in (pos, live, fresh) for k in ("pos_id", "pos_ctime"))
                         and all(self._local_close == (co.get("cl_ord_id"), p["side"], p.get("pos_side_param"),
                                                       p.get("entry_px")) for p in (live, fresh))
                         and fresh["sz"] == co["sz"])
                if not (same or local) or fresh["sz"] != live["sz"] or self._working_closes(co, live):
                    return {"action": "exit_in_progress"}
                # Exchange times only: a position row older than the close's last fill cannot show its residual, and
                # one from the fill's own millisecond cannot show more than that residual.
                floor, shown = int(co.get("fill_floor_ms") or 0), fresh.get("u_time")
                beyond = co.get("max_fill") is not None and fresh["sz"] > co["sz"] - co["max_fill"] + 1e-12
                # A row without its own time cannot show more than the residual once the fill's time is known.
                if (shown and (shown < floor or (shown == floor and beyond))) or (not shown and floor and beyond):
                    return {"action": "exit_in_progress"}
                legacy_cancel = seen in cancellations and not co.get("position")
                if legacy_cancel:
                    # The old order only establishes settlement. The protective close rests on the
                    # corroborated current lifetime and size, never on the old request or its ownership.
                    # Its fill must explain the reduction; exposure above that residual is later growth.
                    # Exposure below it counts only after a read on this lifetime showed exactly that residual.
                    filled = self._close_fill(order, co) if order else refusal.get("filled")
                    exact = (same and order_id and order_id == co.get("ord_id") and filled is not None
                             and math.isclose(fresh["sz"], co["sz"] - filled, rel_tol=0, abs_tol=1e-12))
                    if exact and co.get("settled") != {"position": identity, "filled": filled}:
                        co = dict(co, settled={"position": identity, "filled": filled})
                        self.state.set("close_order", co)
                    if not (protective and uncovered and same and (order_id and order_id == co.get("ord_id") or cached)
                            and filled is not None and math.isfinite(fresh["sz"]) and 0 < fresh["sz"]
                            and (fresh["sz"] >= co["sz"] - filled - 1e-12
                                 or co.get("settled") == {"position": identity, "filled": filled})
                            and fresh.get("pos_side_param") == live.get("pos_side_param") == pos.get("pos_side_param")):
                        return {"action": "exit_in_progress"}
                if filled_residual:
                    if not (same and co.get("position") == identity):
                        return {"action": "exit_in_progress"}
                elif not legacy_cancel and fresh["sz"] != co["sz"] and not (
                    (protective or self._retry_authority(close_request, co.get("close_request"), identity))
                    and same and co.get("position") == identity
                    and 0 < fresh["sz"] < co["sz"]
                    and seen in ("canceled", "mmp_canceled") and order_id and order_id == co.get("ord_id")
                    and (filled := self._close_fill(order, co)) is not None
                    and math.isclose(fresh["sz"], co["sz"] - filled, rel_tol=0, abs_tol=1e-12)
                    and self._stop_lookup_ok
                    and (stop := self.state.get("stop")) and stop.get("confirmed") and stop.get("algo_id")
                    and self._confirm(stop["algo_id"], stop["px"], fresh["sz"], live=fresh)
                ) and not (
                    math.isfinite(fresh["sz"]) and fresh["sz"] > 0 and protective and uncovered and same
                    and co.get("position") == identity
                    and (seen in terminal_states or (seen == "absent" and (
                        ambiguity_retry or (previous == "rejected" and not co.get("ord_id"))
                    )))
                ):
                    return {"action": "exit_in_progress"}
                live = fresh
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
        blocked = self._prior_close_boundary(live)
        if blocked:
            return blocked
        if self._slow_lookup and not co:
            # The stop's own lookups ran after this attempt's pending read (a retry reads it again above): a close
            # or a fired stop's order listed meanwhile is seen here, right before the final position read.
            try:
                if self._working_closes(co, live):
                    self._ev("exit_in_progress", by="order_listed_during_stop_lookup", remaining=live["sz"])
                    return {"action": "exit_in_progress"}
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
        if protective:   # its size comes from this pass's snapshot: checked again last, before the submission
            try:
                fresh = self.fetch_position()
                self._position_reads.append(fresh)
                # The stop's state unknown: this attempt rests on the position alone, so every read of it (the pass's
                # own, a retry's, the earlier close's boundary read and this last one) must show one exposure.
                # shortcut: identical reads around an unseen fill, and an order listed after this read, cannot be told
                # apart; the close is reduce-only.
                rows = self._position_reads if self._unknown_stop else [live, fresh]
                if not self._same_exposure(rows):
                    return {"action": "position_changed"}   # flat, changed or unreadable: not the snapshot's size
                gap = self._unknown_stop and self._reads_gap(rows)
                if gap:
                    self._ev("position_evidence_missing", reason=gap, remaining=live["sz"])
                    return {"action": "exit_check_failed"}
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
                return {"action": "exit_check_failed"}
        # 2) close whatever is left
        cl = CLOSE_PREFIX + os.urandom(12).hex()
        body = {"instId": self.inst.inst_id, "tdMode": self._td_mode(),
                "side": "sell" if live["side"] == "long" else "buy", "ordType": "market",
                "sz": self._sz_str(live["sz"]), "reduceOnly": True, "clOrdId": cl}
        if live.get("pos_side_param") in ("long", "short"):
            body["posSide"] = live["pos_side_param"]
            body.pop("reduceOnly")
        if self.dry_run:
            self._ev("close_dry_run", body=body, reason=reason)
            return {"action": "dry_run_close"}
        held = self.state.get("risk_position") or {}
        sent = {"ord_id": None, "cl_ord_id": cl, "sz": live["sz"], "at_ms": now_ms(),
                "protective": protective, "ambiguity_retry": ambiguity_retry,
                "position": self._close_identity(held),
                "reason": reason}   # why, for the trade's exit reason (position_flat close_reason)
        if not sent["position"]:   # what is known of the lifetime, to bind the close once the rest is listed
            sent["partial_position"] = {k: held[k] for k in ("side", "opened_ms", "pos_id", "pos_ctime") if held.get(k)}
        if close_request:
            sent["close_request"] = close_request
        # Before sending: a lost reply is looked up by this clOrdId.
        self.state.update(close_order=sent, protective_close_refusal=None)
        previous_local = self._local_close
        self._local_close = (cl, live["side"], live.get("pos_side_param"), live.get("entry_px"))
        try:
            rows = self.client.post("/api/v5/trade/order", body)
            r = self._close_row(rows, sent, submission=True)
            if r is None or "sCode" not in r:
                raise RuntimeError("invalid close response")
            if str(r["sCode"]) != "0":
                raise OkxError("item", str(r.get("sMsg", "")), rows)
            if not isinstance(r.get("ordId"), str) or not r["ordId"].strip():
                raise RuntimeError("close response had no order ID")
        except Exception as e:
            code = ""
            if isinstance(e, OkxError) and not e.outcome_unknown:
                if e.data:
                    if self._close_row(e.data, sent) is not None:
                        code = e.s_code
                elif e.code == "auth" or (len(e.code) == 5 and e.code.isascii() and e.code.isdecimal()):
                    code = e.code
            refused = (isinstance(e, ReadOnlyViolation) or code == "auth"
                       or (len(code) == 5 and code.isascii() and code.isdecimal() and code != "00000"))
            if code == "51169":
                self.state.set("close_order", dict(sent, exchange_state="no_position") if uncovered else None)
                self._fresh_read = True   # the account's list lags: the next pass reads this market itself
                self._ev("close_failed", error=str(e), reason=reason, sz=live["sz"], outcome="no_position",
                         message="OKX has no position to close: the next pass reads this market's own position")
                return {"action": "already_flat"}   # Avoid submitting a close for a position already verified as flat.
            # OKX said no (sCode / OKX error code) or it never left the PC: nothing open. Otherwise (timeout,
            # HTTP error) it may have gone through: keep the record, the next pass asks OKX
            if refused:
                if co and co.get("exchange_state") != "rejected":
                    self.state.set("close_order", dict(co, retry_at_ms=sent["at_ms"],
                                                       ambiguity_retry=ambiguity_retry or co.get("ambiguity_retry", False),
                                                       refused_retry={"cl_ord_id": cl, "position": sent["position"],
                                                                      "filled": filled}))
                    self._local_close = previous_local
                elif protective and not uncovered:
                    self.state.update(close_order=None, protective_close_refusal=dict(sent, exchange_state="rejected"))
                elif uncovered:
                    self.state.set("close_order", dict(sent, exchange_state="rejected"))
                else:
                    self.state.set("close_order", None)
            self._ev("close_failed", error=str(e), reason=reason, sz=live["sz"],
                     outcome="refused" if refused else "unknown")
            return {"action": "close_failed"}
        self.state.set("close_order", dict(sent, ord_id=r.get("ordId")))
        self._ev("close_sent", ord_id=r.get("ordId"), cl_ord_id=cl, sz=live["sz"], reason=reason)
        return {"action": "close_sent", "ord_id": r.get("ordId")}

    def _close_row(self, rows: Any, co: Dict[str, Any], *, submission: bool = False) -> Optional[Dict[str, Any]]:
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            return None
        row = rows[0]
        expected = {"clOrdId": co.get("cl_ord_id"), "ordId": co.get("ord_id"), "instId": self.inst.inst_id}
        if any(key in row and (not isinstance(row[key], str) or (value and row[key] != value))
               for key, value in expected.items()):
            return None
        if not submission and not any(expected[k] and row.get(k) == expected[k] for k in ("clOrdId", "ordId")):
            return None
        return row

    @staticmethod
    def _close_amount(value):
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            return None
        try:
            amount = _f(value)
        except OverflowError:
            return None
        return amount if amount is not None and math.isfinite(amount) else None

    def _close_fill(self, order, co):
        size = self._close_amount(order.get("sz"))
        filled = self._close_amount(order.get("accFillSz"))
        if size == co["sz"] and filled is not None and 0 <= filled <= size:
            return filled
        return None

    def _observe_working_close(self, co, order, live):
        if co.get("exchange_state") in ("filled", "no_position"):
            return
        # A working row of this order outweighs a cached cancellation, refusal or contradiction, across restarts.
        updated = co if co.get("exchange_state") in ("live", "partially_filled") else dict(co, exchange_state="live")
        updated = {**updated, **self._order_evidence(co, order)}
        identity = co.get("position")
        filled = self._close_fill(order, co)
        # A pre-close position snapshot cannot show more than the size sent in that close.
        if (identity and order.get("state") == "partially_filled" and filled is not None
                and 0 < filled < co["sz"] < live["sz"] and math.isfinite(live["sz"])):
            try:
                fresh = self.fetch_position()
                if fresh and fresh["sz"] == live["sz"] and all(
                    fresh.get(k) == live.get(k) == identity[k] for k in ("side", "pos_id", "pos_ctime")
                ):
                    oid = order["ordId"]
                    updated = dict(updated, exchange_state="partially_filled", ord_id=oid,
                                   growth={"ord_id": oid, "size": fresh["sz"], "filled": filled})
            except Exception as e:
                self._ev("exit_check_failed", error=str(e))
        if updated != co:
            self.state.set("close_order", updated)

    @staticmethod
    def _names(rows, co):
        return isinstance(rows, list) and any(isinstance(r, dict) and any(
            co.get(k) and r.get(n) == co[k] for k, n in (("cl_ord_id", "clOrdId"), ("ord_id", "ordId"))) for r in rows)

    def _working_closes(self, co, live):
        # Pending reduce-only orders. A row of this close is recorded as working, a malformed one as contradicting.
        open_close = co and co.get("exchange_state") not in ("filled", "no_position")
        try:
            pend = self.pending_close_orders()
        except ValueError as e:
            self._note_prior(getattr(e, "rows", None), live)
            if open_close and self._names(getattr(e, "rows", None), co) and co.get("exchange_state") != "contradicting":
                self.state.set("close_order", dict(co, exchange_state="contradicting"))
            raise
        self._note_prior(pend, live)
        if open_close and pend:
            order = next((r for r in pend if self._close_row([r], co) is not None), None)
            if order and self._order_state(co, order, live) in ("live", "partially_filled"):
                self._observe_working_close(co, order, live)
            elif self._names(pend, co) and co.get("exchange_state") != "contradicting":
                self.state.set("close_order", dict(co, exchange_state="contradicting"))
        return pend

    @staticmethod
    def _stamp(value):
        text = value if isinstance(value, str) else ""
        if not (text.isascii() and text.isdecimal()):
            return None
        try:
            return int(text) or None
        except ValueError:
            return None

    @staticmethod
    def _created(co):
        # Earlier releases kept only the inferred floor cTime + 1 (no fill_time_exact): it still names the creation time.
        floor = co.get("fill_floor_ms")
        return co.get("order_ctime") or (int(floor) - 1 if floor and not co.get("fill_time_exact") else None)

    def _impossible_times(self, co, order):
        # One order has one creation time, and nothing of it (fill, update) happens before that time.
        created, known = self._stamp(order.get("cTime")), self._created(co)
        if (order.get("cTime") not in (None, "") and not created) or (created and known and created != known):
            return True
        created = created or known
        if co.get("fill_time_exact") and (self._stamp(order.get("fillTime")) or math.inf) < co["fill_floor_ms"]:
            return True   # a reported fill time never moves back
        if (self._stamp(order.get("fillTime")) or 0) > (self._stamp(order.get("uTime")) or math.inf):
            return True   # a fill is an update of the order: never after its last update
        return bool(created) and any((self._stamp(order.get(k)) or created) < created for k in ("fillTime", "uTime"))

    def _order_evidence(self, co, order):
        # Exchange times of this order only: its newest update, and the earliest position update that can show its fill.
        out = {}
        updated = self._stamp(order.get("uTime"))
        if updated and updated > int(co.get("order_utime") or 0):
            out["order_utime"] = updated
        fill_ms, created = self._stamp(order.get("fillTime")), self._stamp(order.get("cTime")) or self._created(co)
        if created and not co.get("order_ctime"):
            out["order_ctime"] = created
        known, exact = int(co.get("fill_floor_ms") or 0), co.get("fill_time_exact")
        if (self._close_amount(order.get("accFillSz")) or 0) > 0:
            if fill_ms and (not exact or fill_ms > known):   # a reported fill time replaces the inferred cTime + 1
                out.update(fill_floor_ms=fill_ms, fill_time_exact=True)
            elif not fill_ms and not exact and created and created + 1 > known:
                out["fill_floor_ms"] = created + 1
        filled = self._close_fill(order, co)
        if filled and filled > (co.get("max_fill") or 0):   # a cumulative fill never shrinks
            out["max_fill"] = filled
        return out

    def _close_seen(self, co: Dict[str, Any], live: Optional[Dict[str, Any]] = None) -> Tuple[str, Dict[str, Any]]:
        """Distinguish a missing order, an unavailable lookup, an invalid reply and a reply that names this order
        without matching it (contradicting: it never counts as an outage)."""
        try:
            rows = self.client.get("/api/v5/trade/order", auth=True,
                                   params={"instId": self.inst.inst_id, "clOrdId": co.get("cl_ord_id")})
        except OkxError as e:
            if e.code == "51603" and not e.data:
                return "absent", {}
            if e.s_code == "51603" and self._close_row(e.data, co) is not None:
                return "absent", {}
            self._ev("exit_check_failed", error=str(e))
            return ("unavailable" if getattr(e, "outcome_unknown", False) else "invalid"), {}
        except Exception as e:  # noqa: BLE001
            self._ev("exit_check_failed", error=str(e))
            return ("unavailable" if isinstance(e, OSError) else "invalid"), {}
        if rows == []:
            return "absent", {}
        row = self._close_row(rows, co)
        if row is None:
            return ("contradicting" if self._names(rows, co) else "invalid"), {}
        return self._order_state(co, row, live), row

    def _lower_bounds(self, co, row, side):
        # This order's own row, coherent in itself (sCode, state and amount, side and posSide, readable and possible
        # times) whatever its age against answers already accepted: its cumulative fill and fill time only grow, so
        # they stay as lower bounds. A missing size is tolerated for a bound (never for settlement).
        loose = {k: v for k, v in co.items() if k not in ("order_utime", "max_fill")}
        if co.get("fill_time_exact"):   # an exact fill time is no creation time
            loose = {k: v for k, v in loose.items() if k not in ("fill_floor_ms", "fill_time_exact")}
        filled = self._close_amount(row.get("accFillSz")) if isinstance(row, dict) else None
        if (filled is None or not 0 < filled <= co["sz"] or not (isinstance(row.get("ordId"), str) and row["ordId"].strip())
                or self._close_row([row], loose) is None
                or self._order_state(loose, dict(row, sz=row.get("sz", str(co["sz"]))), side)
                not in ("live", "partially_filled", "filled", "canceled", "mmp_canceled")):
            return {}
        out = {"max_fill": filled} if filled > (co.get("max_fill") or 0) else {}
        fill_ms = self._stamp(row.get("fillTime"))
        if fill_ms and fill_ms > int(co.get("fill_floor_ms") or 0):
            out.update(fill_floor_ms=fill_ms, fill_time_exact=True)
        return out

    def _order_state(self, co, row, live=None):
        # Shared by detail and pending rows: the row's state, or why it cannot be this order (side, size, amount,
        # times). Ownership (_close_row) is checked by the caller.
        seen, order_id = row.get("state"), row.get("ordId")
        live = live or {}
        closing = {"long": "sell", "short": "buy"}.get(live.get("side"))
        updated = self._stamp(row.get("uTime"))
        if (row.get("sCode", "0") not in ("0", 0, "")
                or ("ordId" in row and not order_id.strip())
                or any(row.get(k) not in (None, "") and not self._stamp(row.get(k)) for k in ("cTime", "uTime", "fillTime"))
                or seen not in ("live", "partially_filled", "filled", "canceled", "mmp_canceled", "rejected")
                or (closing and row.get("side") not in (None, closing))
                or row.get("posSide") not in (None, "", live.get("pos_side_param", row.get("posSide")))
                or self._impossible_times(co, row)
                or (updated and updated < int(co.get("order_utime") or 0))):   # older than an earlier observation
            return "contradicting"
        size = co["sz"]
        invalid_amount = "conflicting_fill" if seen == "filled" else "invalid_amounts"
        if "sz" in row and self._close_amount(row["sz"]) != size:
            return invalid_amount
        if seen in ("canceled", "mmp_canceled") and "accFillSz" not in row:
            return invalid_amount   # a cancellation without its fill settles nothing
        if seen == "rejected" and (co.get("max_fill") or 0) > 0:
            return invalid_amount   # a rejected order never filled, and this one is known to have
        if "accFillSz" in row:
            filled = self._close_amount(row["accFillSz"])
            growth = co.get("growth") or {}
            minimum = max(growth["filled"] if order_id and growth.get("ord_id") == order_id else 0,
                          co.get("max_fill") or 0)
            if (filled is None or not minimum <= filled <= size
                    or (seen == "filled" and filled != size)
                    or (seen in ("canceled", "mmp_canceled") and filled == size)
                    or (seen == "rejected" and filled != 0)
                    or (seen == "partially_filled" and not 0 < filled < size)
                    or (seen == "live" and filled > 0)):   # a live order has no fill yet
                return invalid_amount
        return seen

    def _classify_exit(self, stop: Optional[Dict[str, Any]]) -> str:
        """Who closed the position: risk_close (our reduce-only market order), stop_triggered (our OKX stop
        algo reports effective), tp_triggered (our OKX take-profit order fired), or manual_or_external (closed
        in the OKX app / by anything else)."""
        self._last_close = self.state.get("close_order")
        if self._last_close:
            return "risk_close"
        if stop and stop.get("algo_id"):
            try:
                if self._owned_fire(stop["algo_id"], stop.get("algo_cl_ord_id")):
                    return "stop_triggered"
            except Exception as e:
                self._ev("exit_classify_failed", error=str(e))
                return "unknown"
        if self._okx_tp_state() in ("effective", "partially_effective"):
            return "tp_triggered"
        return "manual_or_external"

    def _cancel_stops(self, stops: List[Dict[str, Any]], event: str) -> None:
        if not stops or self.dry_run:
            return
        try:
            self.client.post("/api/v5/trade/cancel-algos", [{"instId": self.inst.inst_id, "algoId": s["algoId"]} for s in stops])
            self._ev(event, algo_ids=[s["algoId"] for s in stops])
        except Exception as e:
            self._ev("duplicate_cancel_failed", error=str(e))

    @staticmethod
    def _algo_closes(algo: Dict[str, Any], side: str, ps: Optional[str]) -> bool:
        close = "sell" if side == "long" else "buy"
        return (algo.get("side") in (None, "", close)
                and (algo.get("posSide") or "net") == (ps or "net")
                and (ps in ("long", "short") or str(algo.get("reduceOnly")).lower() != "false"))

    def _usable_stop(self, row, side, ps):
        px, size = _f(row.get("slTriggerPx")), _f(row.get("sz"))
        return (row.get("algoId") and row.get("instId") == self.inst.inst_id and row.get("state") == "live"
                and row.get("side") == ("sell" if side == "long" else "buy")
                and self._algo_closes(row, side, ps)
                and (ps in ("long", "short") or str(row.get("reduceOnly")).lower() == "true")
                and row.get("slTriggerPxType") in (None, "", "mark")
                and row.get("slOrdPx") in (None, "", "-1")
                and all(v is not None and math.isfinite(v) and v > 0 for v in (px, size)))

    def _adopt_stops(self, side: str, stops: Optional[List[Dict[str, Any]]] = None,
                     ps: Optional[str] = None, *, size: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Take over a stop that already exists on OKX (attached to the entry order, or left from before a
        restart): keep the most protective one, cancel the rest. Returns the adopted stop or None."""
        if stops is None:
            try:
                stops = self.fetch_our_stops()
            except Exception as e:
                self._ev("stop_lookup_failed", error=str(e))
                return None
        if not stops:
            return None
        ids = [s.get("algoId") for s in stops]
        # A malformed or repeated algoId makes the list ambiguous: nothing is cancelled by it.
        repeated = not all(isinstance(i, str) and i for i in ids) or len(ids) != len(set(ids))
        # only a stop that closes this position (its closing side, and its posSide in hedge mode); a stop
        # left from an old opposite position is never kept in its place
        stops = [s for s in stops if self._usable_stop(s, side, ps)]
        if not stops:
            return None
        key = (lambda s: _f(s.get("slTriggerPx"), 0)) if side == "long" else (lambda s: -_f(s.get("slTriggerPx"), 0))
        stops = sorted(stops, key=key, reverse=True)
        keep = stops[0]
        if not isinstance(keep["algoId"], str) or ids.count(keep["algoId"]) > 1:
            self._ev("stop_adoption_deferred", algo_id=keep["algoId"], reason="repeated algoId in the stop list")
            return None
        st = self._covering({"algo_id": keep["algoId"], "algo_cl_ord_id": keep.get("algoClOrdId"),
                             "px": _f(keep.get("slTriggerPx")), "sz": _f(keep.get("sz")), "at_ms": now_ms()}, size)
        self.state.set("stop", st)   # recorded first: if it vanishes, the next pass reconciles it (fired grace included)
        self._ev("stop_adopted", algo_id=st["algo_id"], trigger_px=st["px"], sz=st["sz"])
        if not repeated and not self.dry_run and (size is None or abs(float(keep["sz"]) - size) <= 1e-12):
            doomed = [s for s in stops[1:] if str(s.get("algoClOrdId", "")).startswith(ALGO_PREFIX)
                      and s.get("slTriggerPxType") == keep.get("slTriggerPxType")]
            if doomed and not self._cleanup_waiting():
                self._keep_floor(side, st["px"])   # the adopted price stays the floor even if the stop moves
                self._cleanup_started()
                self._cancel_stops(doomed, "duplicate_stops_cancelled")
                self._verify_kept(st, side, ps, size, [s["algoId"] for s in doomed])
                self._stop_unverified = True   # the position may have changed meanwhile: decide again next pass
        return self.state.get("stop") or st

    def _cancel_extra_stops(self, stop: Dict[str, Any], rows: Optional[List[Dict[str, Any]]],
                            live: Dict[str, Any]) -> bool:
        """Only our own (rskstop...) duplicates are cancelled; a stop you placed yourself is left alone. Nothing is
        read unless the pass's list shows a possible duplicate. Then both are judged in a fresh list: the kept stop
        must be listed once, live, usable and full size, and a duplicate goes only if it uses the same trigger price
        type and is not tighter. After any cancel the kept stop is verified again. Returns True when the kept stop
        is not verified (list unreadable or ambiguous, stop gone, undersized or repriced): the caller then takes no
        further action this pass. Shortcut: the list and the cancel are not atomic; a change after the final read
        is found on the next pass."""
        side, ps, sign = live["side"], live.get("pos_side_param"), (1 if live["side"] == "long" else -1)
        if (self.dry_run or self._cleanup_waiting()
                or not any(r.get("algoId") != stop.get("algo_id") and self._usable_stop(r, side, ps)
                           and str(r.get("algoClOrdId", "")).startswith(ALGO_PREFIX) for r in rows or [])):
            return False
        try:
            ours = self.fetch_our_stops()
        except Exception as e:
            self._ev("stop_lookup_failed", error=str(e))
            return self._unverified(stop)
        keeper = [s for s in ours if s.get("algoId") == stop.get("algo_id")]
        ids = [s.get("algoId") for s in ours]
        if (len(ids) != len(set(ids)) or len(keeper) != 1 or not self._usable_stop(keeper[0], side, ps)
                or abs(_f(keeper[0]["sz"]) - live["sz"]) > 1e-12):
            self._ev("duplicate_cleanup_deferred", algo_id=stop.get("algo_id"))
            return self._unverified(stop)
        if _f(keeper[0]["slTriggerPx"]) != stop.get("px"):   # repriced since the pass's list: recorded as listed
            self.state.set("stop", dict(self.state.get("stop") or stop, px=_f(keeper[0]["slTriggerPx"])))
            self._ev("duplicate_cleanup_deferred", algo_id=stop.get("algo_id"))
            self._stop_unverified = True
            return True
        keeper, px = keeper[0], stop["px"]
        extra = [s for s in ours if s.get("algoId") != keeper["algoId"] and str(s.get("algoClOrdId", "")).startswith(ALGO_PREFIX)
                 and self._usable_stop(s, side, ps) and s.get("slTriggerPxType") == keeper.get("slTriggerPxType")
                 and sign * (px - _f(s["slTriggerPx"])) >= 0]
        if not extra:
            return False
        self._keep_floor(side, px)
        self._cleanup_started()
        self._cancel_stops(extra, "duplicate_stops_cancelled")
        self._verify_kept(stop, side, ps, live["sz"], [s["algoId"] for s in extra])
        return True   # after a cancel the rest of the pass waits for fresh position and stop reads

    @staticmethod
    def _covering(stop, size, *, unverified=False):
        # confirmed means verified full-size protection, as every reader of the state takes it. A partial,
        # unreadable or unconfirmed stop keeps its ID with unverified_ms, so it is still followed (gone, fired with
        # its grace, back, or resized) without ever being reported as coverage.
        full = not unverified and (size is None or abs(float(stop.get("sz") or 0) - size) <= 1e-12)
        out = dict(stop, confirmed=full)
        if full:
            out.pop("unverified_ms", None)
        else:
            out.setdefault("unverified_ms", now_ms())
        return out

    def _keep_floor(self, side, px):
        pos = self.state.get("risk_position") or {}
        floor = pos.get("stop_floor_px")
        best = (max if side == "long" else min)(floor, px) if floor else px
        if pos and best != floor:
            self.state.set("risk_position", dict(pos, stop_floor_px=best))

    def _cleanup_waiting(self):
        return now_ms() < int((self.state.get("risk_position") or {}).get("cleanup_retry_ms") or 0)

    def _cleanup_started(self):
        # Recorded before the cancel, so a crash, a refusal or an unreadable check afterwards cannot make every
        # following pass a cleanup pass; only a clean list without the duplicate clears it.
        # The kept stop is not claimed as coverage from here until it is verified again (a crash in between, or a
        # fire of the keeper, leaves it followed but never confirmed).
        pos, stop = self.state.get("risk_position") or {}, self.state.get("stop")
        changes = {"stop": self._covering(stop, None, unverified=True)} if stop else {}
        if pos:
            wait = float(self.cfg.get("close_retry_s", 5)) * 1000
            changes["risk_position"] = dict(pos, cleanup_retry_ms=now_ms() + wait)
        self.state.update(**changes)

    def _verify_kept(self, stop, side, ps, size, doomed=()):
        # After any cancel attempt (also an ambiguous reply): the kept stop must still be listed once, usable, at
        # full size and at its price. A changed price is recorded as listed; anything else leaves the record for
        # the next pass's reconciliation (gone, fired with its grace, or repaired) and makes this pass stop.
        # A duplicate still listed (cancel refused or not applied) is only tried again after close_retry_s, so the
        # passes in between protect, resize and take profit as usual.
        try:
            listed = self.fetch_our_stops()
            found = [s for s in listed if s.get("algoId") == stop.get("algo_id")]
        except Exception as e:
            self._ev("stop_lookup_failed", error=str(e))
            listed, found = None, None
        pos = self.state.get("risk_position") or {}
        if listed is not None and pos.get("cleanup_retry_ms") and not any(s.get("algoId") in doomed for s in listed):
            self.state.set("risk_position", {k: v for k, v in pos.items() if k != "cleanup_retry_ms"})   # resolved
        if (found and len(found) == 1 and self._usable_stop(found[0], side, ps)
                and (size is None or abs(_f(found[0]["sz"]) - size) <= 1e-12)):
            px = _f(found[0]["slTriggerPx"])
            if px == stop.get("px"):
                self.state.set("stop", self._covering(dict(self.state.get("stop") or stop), size))   # verified again
                return True
            # repriced: never the old price; listed once at full size, so verified at the listed one unless that is
            # behind the kept floor (then it is followed, not claimed: no take-profit or hold on it)
            floor = (self.state.get("risk_position") or {}).get("stop_floor_px")
            behind = floor is not None and (px < floor if side == "long" else px > floor)
            self.state.set("stop", self._covering(dict(self.state.get("stop") or stop, px=px), size, unverified=behind))
            self._stop_unverified = True
        else:
            self._unverified(stop)
        self._ev("stop_unverified_after_cleanup", algo_id=stop.get("algo_id"))
        return False

    def _unverified(self, stop):
        # Absent, undersized, ambiguous or unreadable: never claimed as coverage (confirmed False), but the marker
        # keeps the order followed so the next pass sees it return, fire (with its grace) or vanish.
        self.state.set("stop", dict(self.state.get("stop") or stop, confirmed=False, unverified_ms=now_ms()))
        self._stop_unverified = True
        return True

    def _reconcile_prior_close(self, live):
        # An earlier lifetime's close grants nothing, but its own order may still fill. Before every new close it is
        # looked up again (a cached settlement is never permanent) and the pending list is checked for it; each
        # answer is saved at once, so evidence survives a later failed read or a restart. Working, contradicting or
        # incoherent evidence withdraws a settlement; fills and times only ever grow. The position is checked at the
        # submission boundary (_prior_close_boundary), after every other read of the attempt.
        prior = (self.state.get("risk_position") or {}).get("prior_close")
        if not prior:
            return None
        side = self._prior_side(prior, live)
        seen, order = self._close_seen(prior, side)
        self._absorb_prior(seen, order, side)
        try:
            self._note_prior(self.pending_close_orders(), live)
        except Exception as e:
            self._note_prior(getattr(e, "rows", None), live)   # a malformed response's rows still count
            self._ev("exit_check_failed", error=str(e))
            return {"action": "exit_check_failed"}
        if (self._prior() or {}).get("exchange_state") not in PRIOR_SETTLED:
            self._ev("exit_in_progress", reason="an earlier lifetime's close may still fill", remaining=live["sz"])
            return {"action": "exit_in_progress"}
        return None

    def _prior(self):
        return (self.state.get("risk_position") or {}).get("prior_close")

    @staticmethod
    def _prior_side(prior, live):
        return {"side": prior.get("side") or live["side"], "pos_side_param": prior.get("pos_side_param")}

    def _absorb_prior(self, seen, order, side):
        # One lookup answer about the earlier close, saved immediately. Only rows naming that very order count.
        held = self.state.get("risk_position") or {}
        prior = held.get("prior_close")
        if not prior:
            return
        complete = order and "sz" in order and "accFillSz" in order and self._close_fill(order, prior) is not None
        # A terminal answer settles only when newer than any contradiction and any credible working sighting (a tie
        # cannot show which came last).
        bars = [b for b in (prior.get("contradicted_after"), prior.get("working_utime")) if b is not None]
        stamp = self._stamp((order or {}).get("uTime"))
        stale = bool(bars) and (stamp or 0) <= max(bars)
        bounds = self._lower_bounds(prior, order, side) if order else {}   # as on a pending read
        if seen in ("live", "partially_filled") and not (stamp and "accFillSz" in order and "sz" in order):
            # working, but without its own time, amount or size: it withdraws a settlement and adds nothing but its
            # lower bounds; only a terminal answer newer than everything known settles it again
            prior = dict(prior, exchange_state=seen, **bounds, **self._sighted(prior))
        elif seen in ("live", "partially_filled"):
            prior = dict(prior, exchange_state=seen, ord_id=prior.get("ord_id") or order.get("ordId"),
                         **self._order_evidence(prior, order),
                         **({"working_utime": stamp} if stamp > int(prior.get("working_utime") or 0) else {}))
        elif seen in ("filled", "canceled", "mmp_canceled", "rejected") and stale:
            prior = dict(prior, **bounds)
            if prior.get("exchange_state") not in ("live", "partially_filled"):   # working evidence is kept as is
                prior = dict(prior, exchange_state="contradicting")
        elif seen in ("filled", "canceled", "mmp_canceled") and complete:
            prior = {k: v for k, v in dict(prior, exchange_state=seen, ord_id=prior.get("ord_id") or order.get("ordId"),
                                           **self._order_evidence(prior, order)).items() if k != "contradicted_after"}
        elif seen == "rejected":
            prior = {k: v for k, v in dict(prior, exchange_state=seen, ord_id=prior.get("ord_id") or order.get("ordId")).items()
                     if k != "contradicted_after"}
        elif seen in ("filled", "canceled", "mmp_canceled", "contradicting", "invalid_amounts", "conflicting_fill",
                      "invalid"):   # incoherent, unrelated or contradicting: no settlement (an outage keeps it)
            # an unrelated answer (no row of this order) only withdraws: the matching answer may settle it again
            prior = dict(prior, exchange_state="contradicting", **bounds,
                         **(self._sighted(prior) if seen != "invalid" else {}))
        elif (seen == "absent" and not prior.get("ord_id") and prior.get("exchange_state") in (None, "absent")
              and now_ms() - int(prior.get("at_ms", 0)) >= float(self.cfg.get("close_stale_s", 30)) * 1000):
            prior = dict(prior, exchange_state="absent")   # never reached the exchange, never seen working
        if prior != held["prior_close"]:
            self.state.set("risk_position", dict(held, prior_close=prior))

    @staticmethod
    def _sighted(prior):
        # The earlier close was named by an answer that settles nothing: only a terminal answer newer than everything
        # known settles it again, and only a position row newer than the newest accepted answer can size a retry
        # (the untrusted answer's own times are never used).
        known = int(prior.get("order_utime") or 0)
        return {"contradicted_after": max(known, int(prior.get("contradicted_after") or 0)),
                "sighted_ms": max(known, int(prior.get("sighted_ms") or 0))}

    def _note_prior(self, pend, live):
        # Every pending row naming the earlier close counts, in any order and also from a malformed response. A row
        # that is not exactly that order's working row (no ordId, other id, side, size, amount or times) withdraws its
        # settlement and adds nothing. Valid rows add their fill and times only when they agree with each other (one
        # order, one creation time, fills growing with time); each fact only grows, so row order does not matter.
        held = self.state.get("risk_position") or {}
        prior = held.get("prior_close")
        named = [r for r in pend if prior and self._names([r], prior)] if isinstance(pend, list) else []
        if not named:
            return
        side = self._prior_side(prior, live)

        def readable(r):   # every time it reports is a time (a malformed one is no evidence of anything)
            return all(r.get(k) in (None, "") or self._stamp(r.get(k)) for k in ("cTime", "uTime", "fillTime"))

        def working(r, known):
            return (isinstance(r.get("ordId"), str) and r["ordId"].strip() and "accFillSz" in r and "sz" in r
                    and readable(r) and self._stamp(r.get("uTime")) and self._close_row([r], known) is not None
                    and self._order_state(known, r, side) in ("live", "partially_filled"))

        valid = [r for r in named if working(r, prior)]
        fill = lambda r: self._close_fill(r, prior) or 0
        # Older than evidence already accepted, otherwise exactly this order, and showing no more than that evidence
        # (fill, fill time): a stale listing. It withdraws the settlement for this pass only; the same terminal
        # answer, read again once it is gone, settles again. More fill or a later fill time from an older row is a
        # contradiction. An exact fill time is never taken as a creation time (only an inferred cTime + 1 is).
        unbound = {k: v for k, v in prior.items() if k not in ("order_utime", "max_fill")}
        if prior.get("fill_time_exact"):
            unbound = {k: v for k, v in unbound.items() if k not in ("fill_floor_ms", "fill_time_exact")}
        floor = int(prior["fill_floor_ms"]) if prior.get("fill_time_exact") else math.inf
        stale = [r for r in named if r not in valid and working(r, unbound)
                 and self._stamp(r["uTime"]) < int(prior.get("order_utime") or 0)
                 and fill(r) <= (prior.get("max_fill") or 0) + 1e-12
                 and (not fill(r) or (self._stamp(r.get("fillTime")) or 0) <= floor)]
        coherent = (len({r["ordId"] for r in valid}) <= 1 and len({r.get("cTime") for r in valid} - {None, ""}) <= 1
                    and all((self._stamp(a.get(k)) or 0) <= (self._stamp(b.get(k)) or math.inf)
                            for a, b in itertools.permutations(valid, 2) if fill(a) < fill(b)
                            for k in ("fillTime", "uTime")))
        update = {"exchange_state": "live" if coherent and len(valid) == len(named) else "contradicting"}
        seen_working = max((self._stamp(r.get("uTime")) or 0 for r in valid), default=0)
        if seen_working > int(prior.get("working_utime") or 0):   # every valid row, in any order or agreement
            update["working_utime"] = seen_working
        if not coherent or any(r not in valid and r not in stale for r in named):
            # a contradiction, or a working listing without its own time or amount (see _sighted)
            update.update(self._sighted(prior))
        if coherent and valid:
            update["ord_id"] = prior.get("ord_id") or valid[0]["ordId"]
            for r in valid:
                update.update(self._order_evidence({**prior, **update}, r))
        # A cumulative fill only grows: this order's own coherent row carries its fill and fill time as lower bounds
        # even when it conflicts with an accepted answer (_lower_bounds), so a later report of less or of an earlier
        # fill time, whatever its update time, settles nothing. Rows that disagree with each other: amount only.
        # shortcut: a false but coherent high fill blocks the retry until a terminal answer shows at least it; the
        # exchange stop is still repaired meanwhile.
        for r in named:
            if (r in valid and coherent) or r in stale:
                continue
            found = self._lower_bounds({**prior, **update}, r, side)
            if r in valid:
                found.pop("fill_floor_ms", None), found.pop("fill_time_exact", None)
            update.update(found)
        prior = dict(prior, **update)
        if prior != held["prior_close"]:
            self.state.set("risk_position", dict(held, prior_close=prior))

    def _anchor_shrink(self, held, row):
        # A size bound seen without any exchange time gets one from a timed row of this lifetime at exactly that
        # size: from then on only a strictly newer larger row counts as growth. Elapsed time, repeats or a larger
        # timed row alone never do (they cannot be told apart from stale data).
        shrink = held.get("boundary_shrink") or {}
        if (shrink and shrink.get("after") is None and row and row.get("u_time")
                and all(row.get(k) == held.get(k) for k in ("side", "pos_id", "pos_ctime") if held.get(k))
                and abs(row["sz"] - shrink["sz"]) <= 1e-12):
            held = dict(held, boundary_shrink=dict(shrink, after=row["u_time"]))
            self.state.set("risk_position", held)
        return held

    def _prior_close_boundary(self, live):
        # At the submission boundary, after every other read of this attempt: the position must still be the one
        # this close was sized for, and the earlier close's evidence bounds the row. Shortcut: the read and the
        # submission are not atomic; a change after this read is seen by the next pass (and the close is
        # reduce-only).
        prior = self._prior()
        if not prior:
            return None
        try:
            fresh = self.fetch_position()
        except Exception as e:
            self._ev("exit_check_failed", error=str(e))
            return {"action": "exit_check_failed"}
        if isinstance(getattr(self, "_position_reads", None), list):
            self._position_reads.append(fresh)
        held = self.state.get("risk_position") or {}
        held = self._anchor_shrink(held, fresh)
        shrink = held.get("boundary_shrink") or {}
        same = fresh and all(fresh.get(k) == live.get(k) for k in ("side", "pos_id", "pos_ctime", "pos_side_param"))
        if same and fresh["sz"] < live["sz"] - 1e-12:
            # A smaller size seen for this lifetime is kept with the newest exchange time known then: a larger size
            # later counts only from a row that is newer (or after our own new fill), never from an equal, older or
            # untimed one. A weaker (larger) reduction replaces a kept bound only from a newer row.
            newer = fresh.get("u_time") and shrink.get("after") and fresh["u_time"] > shrink["after"]
            if not shrink or fresh["sz"] <= shrink["sz"] + 1e-12 or newer:
                times = [t for t in (fresh.get("u_time"), live.get("u_time"), shrink.get("after")) if t]
                self.state.set("risk_position", dict(held, boundary_shrink={
                    "sz": fresh["sz"], "after": max(times, default=None)}))
            return {"action": "position_changed"}
        if not fresh or not same or fresh["sz"] != live["sz"]:
            return {"action": "position_changed"}
        if shrink and fresh["sz"] > shrink["sz"] + 1e-12:
            if not (fresh.get("u_time") and shrink.get("after") and fresh["u_time"] > shrink["after"]):
                reason = ("a larger size than this lifetime was last seen at, and that sighting had no exchange time "
                          "(waiting for a timed row at the reduced size, our own new fill or a new lifetime)"
                          if not shrink.get("after") else
                          "a larger size than this lifetime was last seen at, from no newer row")
                self._ev("exit_in_progress", reason=reason, remaining=live["sz"])
                return {"action": "exit_in_progress"}
        floor = max(int(held.get("stale_before_ms") or 0), int(prior.get("fill_floor_ms") or 0))
        shown = fresh.get("u_time")
        if prior.get("sighted_ms") and (not shown or shown <= prior["sighted_ms"]):
            self._ev("exit_in_progress", reason="the position row is not newer than the earlier close's last answer",
                     remaining=live["sz"])
            return {"action": "exit_in_progress"}
        beyond = (prior.get("same_possible") and prior.get("max_fill") is not None
                  and fresh["sz"] > prior["sz"] - prior["max_fill"] + 1e-12)
        if (shown and shown < floor) or (beyond and (not shown or shown == floor)):
            self._ev("exit_in_progress", reason="the position row predates an earlier close's fill", remaining=live["sz"])
            return {"action": "exit_in_progress"}
        if shrink and fresh["sz"] > shrink["sz"] + 1e-12:
            held = dict(held)
            held.pop("boundary_shrink")
            self.state.set("risk_position", held)   # growth shown by a row that passed every time bound
        return None

    def _second_look(self) -> Optional[Dict[str, Any]]:
        """OKX answered "no position" while this bot still guards one. A single answer can be wrong or late (right
        after a fill, or a hiccup at OKX) and acting on it removes the stop and the take-profit order. So OKX is
        asked once more after a short pause: only two empty answers in a row count as flat."""
        time.sleep(FLAT_RECHECK_S)
        live = self.fetch_position()
        if live:
            self._ev("flat_answer_ignored", sz=live["sz"],
                     message="OKX briefly reported no position; the stop and take-profit order were kept")
        return live

    def _entry_in_flight(self) -> bool:
        """Keep an entry's attached stop while its order is unresolved, even if OKX has yet to list the position.

        The executor clears pending_entry only after OKX gives a definitive answer because an unresolved entry can still fill."""
        return bool(self.state.get("pending_entry"))

    def _fill_unseen(self, stop: Optional[Dict[str, Any]]) -> bool:
        """A fill RISK booked that OKX has never listed as a position (its list can lag a fill). Its stop is kept
        until OKX lists the position, or OKX's fills show exits that account for the whole filled size (a stop, a
        take-profit, our close or a close by hand alike). A fired or partly fired algo alone proves nothing."""
        rp = self.state.get("risk_position") or {}
        if not rp.get("unseen"):
            return False
        cid = rp.get("entry_cl_ord_id")
        opened = int(rp.get("opened_ms") or 0)
        age_days = (now_ms() - opened) / 86_400_000
        if age_days >= 89:   # older than OKX keeps fills: never proven, the stop stays
            return True
        # round 4: every page since its entry (OKX: /trade/fills about 3 days, then /trade/fills-history)
        path = "/api/v5/trade/fills" if age_days < 2.5 else "/api/v5/trade/fills-history"
        fills: List[Dict[str, Any]] = []
        after = None
        try:
            for _ in range(FILL_PAGES):
                page = self.client.get(path, auth=True, params={
                    "instType": self.inst.inst_type, "instId": self.inst.inst_id, "limit": "100",
                    "begin": str(opened - 60_000), **({"after": after} if after else {})}) or []
                fills += page
                if len(page) < 100:
                    break
                after = page[-1].get("billId")
                if not after:
                    return True
            else:
                return True   # more pages than read: not complete, the stop stays
        except Exception as e:  # noqa: BLE001  unknown: keep the stop
            self._ev("fills_read_failed", error=str(e))
            return True
        close = "sell" if rp.get("side") == "long" else "buy"
        ps = rp.get("pos_side_param") or "net"   # round 3: in hedge mode a sell that opens the short is no exit
        seen, entered, open_sz = set(), 0.0, 0.0
        for f in sorted(fills, key=lambda f: int(f.get("ts") or 0)):   # round 3: each execution once, in time order
            key = f.get("tradeId") or f.get("billId") or (f.get("ordId"), f.get("ts"), f.get("fillSz"))
            if key in seen:
                continue
            seen.add(key)
            sz = _f(f.get("fillSz"), 0.0) or 0.0
            if cid and f.get("clOrdId") == cid:
                entered += sz
                open_sz += sz
            elif entered and f.get("side") == close and (f.get("posSide") or "net") == ps:
                open_sz = max(0.0, open_sz - sz)
        # closed only when OKX's books show the whole filled size entered and all of it out again
        return not (entered >= float(rp.get("sz") or 0) - 1e-12 and open_sz <= 1e-12)

    def _guard_fill(self, stop: Optional[Dict[str, Any]]) -> None:
        """A confirmed fill OKX does not list yet keeps a stop for its filled size (OKX attaches the
        entry's stop only once the order filled completely): ours on OKX is adopted and sized, else one is placed by
        the entry's own first-stop rule, through the usual reduce-only stop."""
        rp = self.state.get("risk_position") or {}
        sz = float(rp.get("sz") or 0)
        if sz <= 0 or not rp.get("side") or not rp.get("entry_px"):
            return
        ps = rp.get("pos_side_param") or "net"
        try:   # round 3: what OKX lists every pass, live and on this position's own side, never the cached stop alone
            ours = [o for o in self.fetch_our_stops() if self._usable_stop(o, rp["side"], ps)]
        except Exception as e:  # noqa: BLE001  asked again next pass
            self._ev("stop_lookup_failed", error=str(e))
            return
        if any(o.get("algoId") == (stop or {}).get("algo_id") and abs((_f(o.get("sz")) or 0) - sz) < 1e-12
               for o in ours):
            return
        self.state.set("stop", None)
        if ours:   # the entry's attached stop counts: adopted (one kept), never doubled
            st = self._adopt_stops(rp["side"], ours, ps, size=sz)
            if st and abs(float(st.get("sz") or 0) - sz) > 1e-12:
                self._amend(st, new_sz=sz, live=rp)
            return
        calc = compute_required_stop(rp["side"], rp["entry_px"], rp["entry_px"], self.cfg, tick=self.inst.tick_sz)
        self._place_stop(rp, sz, calc["required"], calc)   # refused (51169: no position yet): retried next pass

    def _handle_flat(self, stop: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if self._entry_in_flight() or self._fill_unseen(stop):
            # the position list can lag the fill: keep the entry's stop, also at a restart
            if not self._held_logged:
                self._ev("flat_during_entry", message="OKX lists no position while an entry order or a fresh fill is "
                         "not resolved: its stop is kept and checked again next pass")
                self._held_logged = True
            return {"action": "entry_pending"}
        self._held_logged = False
        had = bool(self.state.get("risk_position"))
        closed_by = self._classify_exit(stop) if (had or stop or self.state.get("close_order")) else None
        # cancel any orphaned stops and take-profit orders of ours (position gone: stopped out, closed, never filled)
        try:
            rows = self._pending_algos()
            orphans = self.fetch_our_stops(rows) + self.fetch_our_tps(rows)
        except Exception as e:
            self._ev("orphan_check_failed", error=str(e))
            orphans = []
        if orphans and not self.dry_run:
            try:
                self.client.post("/api/v5/trade/cancel-algos", [{"instId": self.inst.inst_id, "algoId": o["algoId"]} for o in orphans])
                self._ev("orphan_stops_cancelled", algo_ids=[o["algoId"] for o in orphans],
                         during_entry=bool(self.state.get("pending_entry")))   # B44 should make this never true
            except Exception as e:
                self._ev("orphan_cancel_failed", error=str(e))
        if had or stop or self.state.get("close_order") or self.state.get("protective_close_refusal"):
            rp = self.state.get("risk_position") or {}
            self.state.update(position=None, risk_position=None, stop=None, tp=None, close_order=None,
                              close_asked=None, compass_cross_check=None, protective_close_refusal=None,
                              last_exit_ms=now_ms())
            if rp.get("exit_rule"):   # for the dashboard: the exit rule each closed trade ran under
                self.desk_state.set("closed_rules", (self.desk_state.get("closed_rules") or [])[-199:] + [
                    {"inst_id": self.inst.inst_id, "opened_ms": rp.get("opened_ms"), "closed_ms": now_ms(),
                     "exit_rule": rp["exit_rule"]}])
            self._ev("position_flat", previous_stop=(stop or {}).get("px"), closed_by=closed_by,
                     side=rp.get("side"), entry_px=rp.get("entry_px"), opened_ms=rp.get("opened_ms"),
                     exit_rule=rp.get("exit_rule"),
                     close_ord_id=(self._last_close or {}).get("ord_id"), stop_algo_id=(stop or {}).get("algo_id"),
                     close_reason=(self._last_close or {}).get("reason") if closed_by == "risk_close" else None)
            return {"action": "flat", "closed_by": closed_by}
        return {"action": "flat"}

    # ------------------------------------------------------------------ restart
    def reconcile(self) -> Dict[str, Any]:
        """Run once at startup before the signal loop. Never places a second stop or close."""
        with self._lock:
            if (self.state.get("risk_position") or {}).get("unseen"):   # before any positions read
                self._guard_fill(self.state.get("stop"))
            live = self.fetch_position()
            if not live and (self.state.get("stop") or self.state.get("risk_position")):
                live = self._second_look()
            self._ev("reconcile_start", position=live)
            # pending_entry is the executor's; its reconcile resolves it (cleared only on OKX's definitive answer)
            if not live:
                res = self._handle_flat(self.state.get("stop"))
                return {"position": None, **res}
            pos = self._position_lifetime(self.state.get("risk_position") or {}, live)
            pos.setdefault("opened_ms", now_ms())
            pos.update({"side": live["side"], "sz": live["sz"], "entry_px": live["entry_px"],
                        "pos_side_param": live["pos_side_param"]})
            pos.setdefault("best_px", live["entry_px"])
            pos.pop("unseen", None)
            self.state.set("risk_position", pos)
            res = self.protect(live)
            self._ev("reconcile_done", result=res)
            return {"position": live, **res}

    # ------------------------------------------------------------------ thread
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="risk-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _run(self) -> None:
        interval = float(self.cfg.get("monitor_interval_s", 2.0))
        while not self._stop_evt.is_set():
            try:
                self.protect()
            except Exception as e:
                self._ev("monitor_error", error=str(e))
            self._stop_evt.wait(interval)
