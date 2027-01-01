"""Offline, paired exit research for Compass. No execution or exchange dependencies.

Feed post-entry prices in observed order, including candle opens and timestamped
intrabar observations. OHLC alone cannot establish that order. A mark is a price
observation, not a guarantee of liquidity. Pass original rule events as forced
exits and attach the independently produced original fill for parity checking.
"""
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException, ROUND_CEILING, ROUND_FLOOR, localcontext
from math import isclose, isfinite
from statistics import median

from engine.learning import compass_compute, holdout


# Bounds for enabled knobs as multiples of their original distances. For a
# disabled knob the anchor is the median initial stop distance of training entries.
TIGHT = (0.65, 1.15)
STANDARD = (0.75, 1.30)
WIDE = (0.85, 1.50)
# Trailing, break-even activation, profit target.
BOUNDS = {
    "breakout": (STANDARD, STANDARD, WIDE),
    "accel": (TIGHT, TIGHT, WIDE),
    "trend_long": (TIGHT, STANDARD, STANDARD),
    "trend_short": (TIGHT, STANDARD, STANDARD),
    "ema5": (TIGHT, TIGHT, STANDARD),
    "squeeze": (WIDE, STANDARD, WIDE),
    "funding_div": (TIGHT, STANDARD, TIGHT),
    "meanrev_trend": (TIGHT, TIGHT, TIGHT),
    "mtf_momentum": (WIDE, WIDE, WIDE),
    "ema": (STANDARD, STANDARD, WIDE),
    "channel_breakout": (WIDE, STANDARD, WIDE),
    "cmom": (STANDARD, WIDE, WIDE),
    "snapback": (TIGHT, TIGHT, STANDARD),
    "bounce": (STANDARD, TIGHT, TIGHT),
}
# the researched entries: the bounds of the engine strategy each is compared with (STRATEGIES.md, section 7, B3)
BOUNDS |= {name: BOUNDS[like] for name, like in (("vol_breakout", "breakout"), ("turtle_soup", "channel_breakout"),
                                                 ("supertrend_4h", "mtf_momentum"), ("vix_fix", "bounce"),
                                                 # section 5, "Overlap", for the ones section 7 does not name
                                                 ("nr7_breakout", "breakout"), ("kama_trend", "mtf_momentum"),
                                                 ("streak_4h", "mtf_momentum"), ("residual_btc", "cmom"),
                                                 ("tsmom_1d", "cmom"), ("camarilla_fade", "meanrev_trend"),
                                                 ("rsi2_pullback", "meanrev_trend"), ("taker_divergence", "funding_div"),
                                                 ("vwap_reclaim", "meanrev_trend"), ("ichimoku_4h", "mtf_momentum"),
                                                 ("funding_extreme", "funding_div"), ("outside_bar_4h", "breakout"),
                                                 ("session_breakout", "breakout"), ("pivot_fade_4h", "channel_breakout"),
                                                 ("weekend_long", "cmom"), ("rsi_divergence", "meanrev_trend"))}
KNOBS = ("trail_bps", "break_even_bps", "target_bps")
WEEK_MS = 7 * 86_400_000


@dataclass(frozen=True)
class ExitRules:
    """Positive entry-relative distances in bps. None disables a knob."""
    trail_bps: float | None
    break_even_bps: float | None
    target_bps: float | None

    def __post_init__(self):
        if any(value is not None and (not isfinite(value) or not 0 < value < 10_000)
               for value in (self.trail_bps, self.break_even_bps, self.target_bps)):
            raise ValueError("exit distances must be positive and below 10000 bps")


@dataclass(frozen=True)
class NativeDemoCostsV1:
    """Cash fee rates and stop calibration captured independently of the exit."""
    qty: float
    notional: float
    fee_in: float
    fee_out: float
    stop_slippage_bps: float

    def __post_init__(self):
        if (any(not isfinite(x) or x <= 0 for x in (self.qty, self.notional))
                or any(not isfinite(x) or not 0 <= x < 1 for x in (self.fee_in, self.fee_out))
                or not isfinite(self.stop_slippage_bps)
                or not 0 <= self.stop_slippage_bps < 10_000):
            raise ValueError("invalid native Demo costs")


@dataclass(frozen=True)
class OrdinaryDemoProtection:
    rule: dict
    atr: float
    target: float | None
    best: float


@dataclass(frozen=True)
class Entry:
    entry_id: str
    strategy: str
    regime: str
    regime_available_ms: int
    entry_ms: int
    price: float
    side: int
    tick_size: float
    stop_price: float
    timeout_ms: int | None
    control: ExitRules
    fee_bps: float
    spread_bps: float
    slippage_bps: float
    native_costs: NativeDemoCostsV1 | None = None
    ordinary_protection: OrdinaryDemoProtection | None = None

    def __post_init__(self):
        if (not self.entry_id or not self.regime or self.strategy not in BOUNDS
                or self.side not in (-1, 1)
                or not 0 <= self.regime_available_ms <= self.entry_ms
                or (self.timeout_ms is not None and self.timeout_ms <= self.entry_ms)
                or any(not isfinite(p) or p <= 0 for p in (self.price, self.tick_size, self.stop_price))
                or self.side * (self.price - self.stop_price) <= 0
                or any(not isfinite(c) or not 0 <= c < 10_000
                       for c in (self.fee_bps, self.spread_bps, self.slippage_bps))):
            raise ValueError("invalid entry, regime timing, protection or costs")
        if self.native_costs is not None and (
                self.fee_bps or self.spread_bps or self.slippage_bps
                or not isclose(self.native_costs.qty * self.price, self.native_costs.notional, rel_tol=1e-12)):
            raise ValueError("inconsistent native Demo notional or mixed cost conventions")


@dataclass(frozen=True)
class Mark:
    ms: int
    price: float
    funding_bps: float = 0.0
    force_exit: bool = False
    funding_cash: float = 0.0
    accounting_ms: int | None = None


@dataclass(frozen=True)
class Fill:
    ms: int
    price: float
    reason: str
    net_bps: float
    stop_detail: str | None = None
    accounting_ms: int | None = None


@dataclass(frozen=True)
class Sample:
    entry: Entry
    marks: tuple[Mark, ...]
    original: Fill | None = None
    available_ms: int | None = None
    evidence_through_ms: int | None = None


@dataclass(frozen=True)
class ExitState:
    peak: float
    stop: float
    funding_bps: float = 0.0
    last_ms: int | None = None
    closed: bool = False
    funding_cash: float = 0.0
    milked: bool = False


@dataclass(frozen=True)
class Fit:
    strategy: str
    regime: str
    holdout_start_ms: int
    holdout_end_ms: int
    reason: str
    rules: ExitRules | None = None
    knob: str | None = None
    train_pairs: int = 0
    holdout_pairs: int = 0
    trials: int = 0
    mean_delta_bps: float | None = None
    lower_delta_bps: float | None = None
    ordinary_factor: float | None = None


def _tick(price, tick_size, *, up):
    tick = Decimal(str(tick_size))
    steps = Decimal(str(price)) / tick
    return float(steps.to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR) * tick)


def _target(entry, rules, basis):
    return _tick(basis * (10_000 + entry.side * Decimal(str(rules.target_bps))),
                 entry.tick_size, up=entry.side == 1)


def exit_decision(entry: Entry, rules: ExitRules, state: ExitState, mark: Mark):
    """Advance the local shadow stop. Apply funding before exits at the same mark.

    Native quote marks carry ticker last. A native forced mark represents a
    separate EMA execution observation and carries its executable bid or ask.
    Native slippage applies only to stops, without fill tick rounding.
    Legacy fills retain fixed bps costs and adverse market-fill rounding.
    Equal timestamps preserve caller order. Submit each funding event once.
    """
    if (state.closed or mark.ms < max(entry.entry_ms, state.last_ms or 0)
            or not isfinite(mark.price) or mark.price <= 0 or not isfinite(mark.funding_bps)
            or (mark.accounting_ms is not None and (
                not entry.native_costs or not mark.force_exit
                or not entry.entry_ms < mark.accounting_ms < mark.ms))):
        raise ValueError("invalid or out-of-order mark")
    costs = entry.native_costs
    if not isfinite(mark.funding_cash) or (mark.funding_bps if costs else mark.funding_cash):
        raise ValueError("invalid or mixed funding conventions")
    funding_cash = state.funding_cash + mark.funding_cash
    px, side = entry.price, entry.side
    basis = Decimal(str(px)) / 10_000
    long = side == 1
    stop = max(state.stop, entry.stop_price) if long else min(state.stop, entry.stop_price)
    funding = state.funding_bps + side * mark.funding_bps
    reason = None
    if costs and mark.force_exit:
        reason = "forced"
    elif side * (mark.price - stop) <= 0:
        reason = "stop"
    elif mark.force_exit:
        reason = "forced"
    elif not costs and entry.timeout_ms is not None and mark.ms >= entry.timeout_ms:
        reason = "timeout"
    protection = entry.ordinary_protection
    target = None
    if protection and rules.target_bps == entry.control.target_bps:
        target = protection.target
    elif rules.target_bps is not None:
        target = _target(entry, rules, basis)
    if reason is None and target is not None and side * (mark.price - target) >= 0:
        reason = "target"

    peak = max(state.peak, mark.price) if long else min(state.peak, mark.price)
    if protection and reason is None:
        from engine.risk.risk import compute_required_stop, time_exit_due

        cfg = protection.rule.copy()
        for knob, key in (("trail_bps", "atr_trail_mult"), ("break_even_bps", "atr_breakeven_mult")):
            distance = getattr(rules, knob)
            if distance != getattr(entry.control, knob):
                if distance is None and knob == "trail_bps":
                    raise ValueError("ordinary Demo requires a trailing distance")
                cfg[key] = (distance or 0) * px / (10_000 * protection.atr)
        next_stop = compute_required_stop("long" if long else "short", px, peak, cfg, stop,
                                          atr=protection.atr)
        if entry.timeout_ms is not None and time_exit_due(entry.entry_ms, mark.ms, cfg, next_stop["trail_active"]):
            reason = "timeout"
        else:
            return ExitState(peak, next_stop["required"], funding, mark.ms, funding_cash=funding_cash,
                             milked=state.milked or next_stop["binding"] == "milk"), None

    if (not protection and reason is None and entry.timeout_ms is not None
            and mark.ms >= entry.timeout_ms):
        reason = "timeout"
    if reason:
        if costs:
            price = target if reason == "target" else mark.price
            if reason == "stop":
                price *= 1 - side * costs.stop_slippage_bps / 10_000
            gross = side * costs.qty * (price - px)
            fees = costs.notional * costs.fee_in + costs.qty * price * costs.fee_out
            net = (gross - fees + funding_cash) / costs.notional * 10_000
        else:
            price = target if reason == "target" else _tick(
                Decimal(str(mark.price)) * (1 - side * Decimal(str(entry.slippage_bps)) / 10_000),
                entry.tick_size, up=not long)
            net = side * (price - px) / px * 10_000 - entry.fee_bps - entry.spread_bps - funding
        if price <= 0:
            raise ValueError("market exit below smallest executable tick")
        detail = None
        if protection and reason == "stop":
            detail = "milk stop" if state.milked else "stop at entry" if stop == px else "stop"
        return (ExitState(state.peak, stop, funding, mark.ms, True, funding_cash),
                Fill(mark.ms, price, reason, net, detail, mark.accounting_ms))

    if rules.break_even_bps is not None:
        activation = _tick(basis * (10_000 + side * Decimal(str(rules.break_even_bps))),
                           entry.tick_size, up=long)
        if side * (peak - activation) >= 0:
            level = _tick(px, entry.tick_size, up=not long)
            stop = max(stop, level) if long else min(stop, level)
    if rules.trail_bps is not None:
        # Distances are fixed at entry, including per-entry ATR-derived control distances.
        trail = _tick(Decimal(str(peak)) - side * basis * Decimal(str(rules.trail_bps)),
                      entry.tick_size, up=not long)
        stop = max(stop, trail) if long else min(stop, trail)
    return ExitState(peak, stop, funding, mark.ms, funding_cash=funding_cash), None


class PendingExit(ValueError):
    """The replay is still open at the last witnessed observation."""


def replay_exit(sample: Sample, rules: ExitRules | None = None) -> Fill:
    """Replay the supplied ordered path. Require a witnessed exit."""
    entry = sample.entry
    protection = entry.ordinary_protection
    state = ExitState(protection.best if protection else entry.price, entry.stop_price)
    rules = entry.control if rules is None else rules
    # Fixed native stops can skip the quote walk. Python still rounds the target
    # and applies exit priority, slippage, fees and accounting at the selected mark.
    if (type(sample.marks) is tuple and len(sample.marks) >= 256
            and type(entry) is Entry and type(rules) is ExitRules
            and entry.native_costs and protection is None
            and rules.trail_bps is None and rules.break_even_bps is None
            and type(entry.entry_ms) is int and 0 <= entry.entry_ms < 2**53
            and (entry.timeout_ms is None or (
                type(entry.timeout_ms) is int and entry.timeout_ms < 2**53))
            and type(entry.side) is int and type(entry.stop_price) is float
            and type(entry.price) in (float, int) and type(entry.tick_size) in (float, int)
            and type(rules.target_bps) in (float, int, type(None))
            and compass_compute._exit_kernel() is not None):
        target = float("nan")
        if rules.target_bps is not None:
            try:
                with localcontext():
                    target = _target(entry, rules, Decimal(str(entry.price)) / 10_000)
            except DecimalException:
                target = None
        result = None if target is None else compass_compute.fixed_exit(
            sample.marks, Mark, entry.entry_ms,
            float("inf") if entry.timeout_ms is None else entry.timeout_ms,
            entry.stop_price, target, entry.side == 1)
        if result is not None:
            index, funding = result
            if index < len(sample.marks):
                _, fill = exit_decision(entry, rules, replace(state, funding_cash=funding),
                                        sample.marks[index])
                if fill is not None:
                    return fill
    for mark in sample.marks:
        state, fill = exit_decision(entry, rules, state, mark)
        if fill is not None:
            return fill
    raise PendingExit("path ended before exit")


def _control_fill(sample):
    """Require witnessed coverage and independently verified control parity."""
    entry = sample.entry
    marks = sample.marks
    if (sample.original is None or sample.available_ms is None or not marks
            or sample.available_ms < marks[-1].ms
            or (sample.evidence_through_ms is not None and (
                type(sample.evidence_through_ms) is not int or sample.evidence_through_ms != marks[-1].ms))
            or (entry.timeout_ms is None and sample.evidence_through_ms is None)
            or (entry.timeout_ms is not None and not (
                marks[-1].force_exit or marks[-1].ms >= entry.timeout_ms))
            or any(mark.ms < entry.entry_ms or not isfinite(mark.price) or mark.price <= 0
                   or not isfinite(mark.funding_bps) or not isfinite(mark.funding_cash)
                   or (mark.funding_bps if entry.native_costs else mark.funding_cash) for mark in marks)
            or any(a.ms > b.ms for a, b in zip(marks, marks[1:]))):
        raise ValueError("missing original or incomplete path")
    original, control = sample.original, replay_exit(sample)
    if (original.ms != control.ms or original.accounting_ms != control.accounting_ms
            or original.reason != control.reason or original.stop_detail != control.stop_detail
            or not isclose(original.price, control.price, rel_tol=0, abs_tol=1e-8)
            or not isclose(original.net_bps, control.net_bps, rel_tol=0, abs_tol=0.01)):
        raise ValueError("original control parity failed")
    return control


def _relative_distance(entry, knob, factor):
    incumbent = getattr(entry.control, knob)
    if incumbent is None:
        incumbent = abs(entry.price - entry.stop_price) / entry.price * 10_000
    return min(9999.0, incumbent * factor)


def demo_exit_rules(entry: Entry, fit: Fit | None, *, mode: str) -> ExitRules:
    """Only apply the tested knob to post-validation entries in the Demo cohort."""
    if (mode == "demo" and fit and fit.rules and fit.reason == "validated"
            and fit.knob in KNOBS and (entry.strategy, entry.regime) == (fit.strategy, fit.regime)
            and entry.entry_ms >= fit.holdout_end_ms):
        distance = getattr(fit.rules, fit.knob)
        if entry.ordinary_protection:
            if fit.ordinary_factor is None:
                return entry.control
            distance = _relative_distance(entry, fit.knob, fit.ordinary_factor)
        return replace(entry.control, **{fit.knob: distance})
    return entry.control


def optimize_exits(samples, *, strategy, regime, holdout_start_ms, holdout_end_ms,
                   trials=32, seed=0) -> Fit:
    """Select one knob using training only, then evaluate once on the frozen window.

    Bind a fresh validation window per research run. Sample availability must
    cover the complete outcome path and original result. End bounds are exclusive.
    """
    if (strategy not in BOUNDS or not regime or not 0 < holdout_start_ms < holdout_end_ms
            or type(trials) is not int or not 1 <= trials <= 64
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("invalid cohort, split, trial budget or seed")
    fit = Fit(strategy, regime, holdout_start_ms, holdout_end_ms, "insufficient pairs")
    train, validation, seen = [], [], set()
    for sample in sorted(samples, key=lambda row: (row.entry.entry_ms, row.entry.entry_id)):
        entry = sample.entry
        if (entry.strategy, entry.regime) != (strategy, regime) or entry.entry_ms >= holdout_end_ms:
            continue
        if entry.entry_id in seen:
            return replace(fit, reason="duplicate entry")
        seen.add(entry.entry_id)
        boundary = holdout_start_ms if entry.entry_ms < holdout_start_ms else holdout_end_ms
        if entry.timeout_ms is not None and entry.timeout_ms >= boundary:
            continue
        if sample.available_ms is None:
            return replace(fit, reason="missing availability")
        if boundary == holdout_end_ms and sample.available_ms >= boundary:
            return replace(fit, reason="unfinished holdout outcome")
        if sample.available_ms >= boundary:
            continue
        (train if boundary == holdout_start_ms else validation).append(sample)
    fit = replace(fit, train_pairs=len(train), holdout_pairs=len(validation))
    if (len(train) < 30 or len(validation) < 30
            or len({s.entry.entry_ms // WEEK_MS for s in validation}) < 8):
        return fit

    try:
        base_train = [_control_fill(s) for s in train]
    except ValueError as exc:
        return replace(fit, reason=str(exc))

    try:
        import optuna
    except ImportError:
        return replace(fit, reason="Optuna unavailable")
    from engine.learning.bootstrap import chance
    from engine.learning.factorial import worst_drawdown

    stop_anchor = median(abs(s.entry.price - s.entry.stop_price) / s.entry.price * 10_000 for s in train)
    anchors = {knob: median([v for s in train if (v := getattr(s.entry.control, knob)) is not None]
                            or [stop_anchor]) for knob in KNOBS}

    def alternative(sample, knob, value, factor):
        if sample.entry.ordinary_protection:
            value = _relative_distance(sample.entry, knob, factor)
        return replay_exit(sample, replace(sample.entry.control, **{knob: value}))

    def objective(trial):
        knob = trial.suggest_categorical("knob", KNOBS)
        lo, hi = BOUNDS[strategy][KNOBS.index(knob)]
        factor = trial.suggest_float(knob, lo, hi)
        value = min(9999.0, anchors[knob] * factor)
        trial.set_user_attr("value_bps", value)
        return sum(alternative(s, knob, value, factor).net_bps - base.net_bps
                   for s, base in zip(train, base_train)) / len(train)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    for knob in ("target_bps", "trail_bps", "break_even_bps")[:trials]:
        study.enqueue_trial({"knob": knob, knob: BOUNDS[strategy][KNOBS.index(knob)][0]})
    try:
        study.optimize(objective, n_trials=trials, n_jobs=1)
    except ValueError as exc:
        return replace(fit, reason=str(exc))
    fit = replace(fit, trials=len(study.trials))
    if study.best_value <= 0:
        return replace(fit, reason="no training improvement")

    best = study.best_trial
    knob, value = best.params["knob"], best.user_attrs["value_bps"]
    factor = best.params[knob]
    try:
        controls = [_control_fill(s) for s in validation]
        variants = [alternative(s, knob, value, factor) for s in validation]
    except ValueError as exc:
        return replace(fit, reason=str(exc))
    deltas = [v.net_bps - c.net_bps for c, v in zip(controls, variants)]
    result = chance([s.entry.entry_ms for s in validation], deltas, drawdown=False, block_days=7)
    control_dd = worst_drawdown(f.net_bps for f in sorted(controls, key=lambda f: f.ms))
    variant_dd = worst_drawdown(f.net_bps for f in sorted(variants, key=lambda f: f.ms))
    fit = replace(fit, mean_delta_bps=result["mean"], lower_delta_bps=result["low"])
    if result["low"] <= 0 or variant_dd > control_dd + 1e-8:
        return replace(fit, reason="holdout did not pass paired return and drawdown gates")
    return replace(fit, reason="validated", knob=knob, ordinary_factor=factor,
                   rules=replace(ExitRules(None, None, None), **{knob: value}))
