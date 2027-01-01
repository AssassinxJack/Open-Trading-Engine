use std::{collections::VecDeque, ffi::c_char, slice};

#[no_mangle]
pub extern "C" fn replay_prefilter_source_v1() -> *const c_char {
    concat!(include_str!("replay_prefilter.rs"), "\0").as_ptr().cast()
}

/// # Safety
/// The caller supplies three readable buffers and a separate writable buffer,
/// each with `len` elements, valid and exclusively owned for this call.
#[no_mangle]
pub unsafe extern "C" fn replay_prefilter_v1(
    high: *const f64,
    low: *const f64,
    close: *const f64,
    out: *mut u8,
    len: usize,
    lookback: usize,
    buffer: f64,
    margin: f64,
) -> bool {
    if lookback == 0 || !buffer.is_finite() {
        return false;
    }
    let high = unsafe { slice::from_raw_parts(high, len) };
    let low = unsafe { slice::from_raw_parts(low, len) };
    let close = unsafe { slice::from_raw_parts(close, len) };
    let out = unsafe { slice::from_raw_parts_mut(out, len) };
    let mut highs = VecDeque::<usize>::new();
    let mut lows = VecDeque::<usize>::new();
    for i in 0..len {
        if !(high[i].is_finite() && low[i].is_finite() && close[i].is_finite()) {
            return false; // Preserve the reference's nonfinite comparison semantics.
        }
        out[i] = if i < lookback {
            1
        } else {
            let upper = high[highs[0]] * (1.0 + buffer) * (1.0 - margin);
            let lower = low[lows[0]] * (1.0 - buffer) * (1.0 + margin);
            if highs.front() == Some(&(i - lookback)) {
                highs.pop_front();
            }
            if lows.front() == Some(&(i - lookback)) {
                lows.pop_front();
            }
            u8::from(close[i] > upper || close[i] < lower)
        };
        while highs.back().is_some_and(|&j| high[j] < high[i]) {
            highs.pop_back();
        }
        highs.push_back(i);
        while lows.back().is_some_and(|&j| low[j] > low[i]) {
            lows.pop_back();
        }
        lows.push_back(i);
    }
    true
}

/// One exit plan of risk.simulate_exit, worked out once at the entry. Lengths are in price, times in ms.
#[repr(C)]
pub struct ExitPlan {
    entry: f64,
    entry_ts: f64,
    init: f64,
    act: f64,
    trail: f64,      // a distance, or with trail_share a part of the best price
    be: f64,         // 0 or less: off
    tp: f64,         // 0 or less: off
    hold: f64,       // 0 or less: off
    milk_at: f64,    // the best gain from which the lock counts
    milk_lock: f64,  // a price
    milk_keep: f64,  // the part of the best gain that is kept
    long: bool,
    trail_share: bool,
    milk: bool,
    skip_trailing: bool,
}

/// risk.simulate_exit bar by bar, the same sums in the same order. Returns 8 * bars held + the reason:
/// 0 open at the end, 1 stop gap, 2 stop, 3 trailing stop, 4 take profit, 5 time exit; -1: no answer. `stop` gets the stop then.
///
/// # Safety
/// The caller supplies four readable columns of `len` elements, a plan and a writable stop, all valid for this call.
#[no_mangle]
pub unsafe extern "C" fn replay_exit_v1(
    ts: *const i64,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    len: usize,
    plan: *const ExitPlan,
    stop: *mut f64,
) -> i64 {
    if len == 0 {
        return -1;
    }
    let (ts, open, high, low) = unsafe {
        (slice::from_raw_parts(ts, len), slice::from_raw_parts(open, len),
         slice::from_raw_parts(high, len), slice::from_raw_parts(low, len))
    };
    walk(ts, open, high, low, unsafe { &*plan }, unsafe { &mut *stop })
}

fn walk(ts: &[i64], open: &[f64], high: &[f64], low: &[f64], p: &ExitPlan, stop: &mut f64) -> i64 {
    let len = ts.len();
    let sign = if p.long { 1.0 } else { -1.0 };
    let tighter = |a: f64, b: f64| if (p.long && b > a) || (!p.long && b < a) { b } else { a };
    let required = |best: f64, previous: Option<f64>| {
        let mut stop = if p.long { p.entry - p.init } else { p.entry + p.init };
        let trailing = if p.long { best >= p.entry + p.act } else { best <= p.entry - p.act };
        if trailing {
            let trail = if p.trail_share { best * p.trail } else { p.trail };
            stop = tighter(stop, if p.long { best - trail } else { best + trail });
        }
        if p.be > 0.0 && if p.long { best >= p.entry + p.be } else { best <= p.entry - p.be } {
            stop = tighter(stop, p.entry);
        }
        if p.milk && sign * (best - p.entry) >= p.milk_at {
            stop = tighter(stop, tighter(p.milk_lock, p.entry + (best - p.entry) * p.milk_keep));
        }
        (previous.map_or(stop, |previous| tighter(stop, previous)), trailing)
    };
    let step = if len > 1 { ts[1] - ts[0] } else { 60_000 };
    let target = if p.long { p.entry + p.tp } else { p.entry - p.tp };
    let mut best = p.entry;
    let (mut level, mut trailing) = required(best, None);
    let breached = |price: f64, level: f64| if p.long { price <= level } else { price >= level };
    for i in 0..len {
        let held = 8 * (i as i64 + 1);
        if breached(if p.long { low[i] } else { high[i] }, level) {
            *stop = level;
            return held + if breached(open[i], level) { 1 } else if trailing { 3 } else { 2 };
        }
        if p.tp > 0.0 && if p.long { high[i] >= target } else { low[i] <= target } {
            return held + 4;
        }
        let reached = if p.long { high[i] } else { low[i] };
        if (p.long && reached > best) || (!p.long && reached < best) {
            best = reached;
            (level, trailing) = required(best, Some(level));
        }
        if p.hold > 0.0 && !(trailing && p.skip_trailing) && (ts[i] + step) as f64 - p.entry_ts >= p.hold {
            return held + 5;
        }
    }
    8 * len as i64
}

/// Candles as columns, oldest first.
#[repr(C)]
pub struct Bars {
    ts: *const i64,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    len: usize,
}

struct View<'a> {
    ts: &'a [i64],
    open: &'a [f64],
    high: &'a [f64],
    low: &'a [f64],
    close: &'a [f64],
}

impl Bars {
    unsafe fn view(&self) -> View<'_> {
        if self.len == 0 {
            return View { ts: &[], open: &[], high: &[], low: &[], close: &[] };
        }
        unsafe {
            View {
                ts: slice::from_raw_parts(self.ts, self.len),
                open: slice::from_raw_parts(self.open, self.len),
                high: slice::from_raw_parts(self.high, self.len),
                low: slice::from_raw_parts(self.low, self.len),
                close: slice::from_raw_parts(self.close, self.len),
            }
        }
    }
}

/// One exit rule in numbers (backtest._rule). A share of the price that is not set is infinite, a multiple or a target 0.
#[repr(C)]
pub struct Rule {
    bars: Bars, // the rule's own candle size; none: no ATR
    bar_ms: i64,
    period: i64,
    look: i64,
    swing: i64,
    atr: [f64; 5], // first stop, start of the trail, trail, break-even, target: times the ATR
    pct: [f64; 5], // the same as a share of the price, for a rule without an ATR
    widest: f64,   // initial_stop_pct
    cap: f64,      // first_stop_cap_pct
    sr_atr: f64,
    sr_near: f64,
    hold: f64, // ms
    milk: [f64; 3], // the lock counts from, locks at, gives back; NaN first: no lock
    by_atr: bool,
    five: bool, // 5m: the bars before the signal's c5_end, also over a gap
    skip_trailing: bool,
}

#[repr(C)]
pub struct Signal {
    entry: i64,
    end: i64, // the bar of the strategy's own exit, or -1
    c5_end: i64,
    long: i64,
}

/// why: walk's reason, 6 the strategy's own exit, -1 no answer. atr and level are NaN when there is none.
#[repr(C)]
pub struct Trade {
    why: i64,
    held: i64,
    rule: i64,
    best_at: i64,
    worst_at: i64,
    gross: f64,
    best: f64,
    worst: f64,
    atr: f64,
    level: f64,
}

/// Python's sum() of floats (compensated since 3.12).
fn total(values: impl Iterator<Item = f64>) -> f64 {
    let (mut hi, mut lo) = (0.0f64, 0.0f64);
    for x in values {
        let t = hi + x;
        lo += if hi.abs() >= x.abs() { (hi - t) + x } else { (x - t) + hi };
        hi = t;
    }
    if lo != 0.0 && lo.is_finite() { hi + lo } else { hi }
}

/// risk.atr_from_candles of bars[from..to]; None: too few.
fn atr_of(bars: &View, from: usize, to: usize, period: usize) -> Option<f64> {
    if to < from + period + 1 {
        return None;
    }
    Some(total((to - period..to).map(|i| {
        let before = bars.close[i - 1];
        (bars.high[i] - bars.low[i]).max((bars.high[i] - before).abs()).max((bars.low[i] - before).abs())
    })) / period as f64)
}

/// The rule's distances for this price: first stop, start of the trail, trail, break-even, target (risk.stop_distances).
fn distances(rule: &Rule, price: f64, atr: Option<f64>) -> [f64; 5] {
    match atr {
        Some(atr) if rule.by_atr && atr > 0.0 => {
            let mut d = rule.atr.map(|times| times * atr);
            d[0] = d[0].min(price * rule.widest).min(price * rule.cap);
            d
        }
        _ => {
            let mut d = rule.pct.map(|share| price * share);
            d[0] = d[0].min(price * rule.cap);
            d
        }
    }
}

/// risk.level_tp
fn level_target(rule: &Rule, d: &[f64; 5], price: f64, long: bool, atr: Option<f64>, level: f64) -> Option<f64> {
    let atr = atr.filter(|&atr| rule.by_atr && atr > 0.0)?;
    let gap = if long { level - price } else { price - level };
    let t = gap - rule.sr_atr * atr;
    if d[3] <= t && t < d[4] {
        return Some(t);
    }
    let near = rule.sr_near * price;
    (near != 0.0 && t < d[3] && near <= gap && gap < d[4]).then_some(gap)
}

/// risk.swing_levels of the last 300 candles before `done`.
fn swings(bars: &View, done: usize, long: bool, k: usize) -> Vec<f64> {
    let v: Vec<f64> = (done.saturating_sub(300)..done).map(|i| if long { bars.high[i] } else { -bars.low[i] }).collect();
    (k..v.len().saturating_sub(k))
        .filter(|&i| v[i - k..i].iter().chain(&v[i + 1..i + k + 1]).all(|&other| v[i] > other))
        .map(|i| if long { v[i] } else { -v[i] })
        .collect()
}

/// backtest.replay up to its rounding, for many signals under one exit setting: plan, exit and extremes of each trade.
/// rules: the setting itself, then what its auto_rules make of it (slowest candles first).
///
/// # Safety
/// The caller supplies plain columns (finite prices above 0, times in order), `rules` rules, two far histories, `count`
/// signals and room for `count` trades, all valid for this call.
#[no_mangle]
pub unsafe extern "C" fn replay_trades_v1(
    bars: *const Bars,
    far: *const Bars, // 4H and 1D
    rules: *const Rule,
    rule_count: usize,
    horizon: usize,
    signals: *const Signal,
    trades: *mut Trade,
    count: usize,
) -> bool {
    if count == 0 || rule_count == 0 {
        return count == 0;
    }
    let c1 = unsafe { (*bars).view() };
    let far = unsafe { slice::from_raw_parts(far, 2) };
    let far = [(unsafe { far[0].view() }, 14_400_000i64), (unsafe { far[1].view() }, 86_400_000i64)];
    let rules = unsafe { slice::from_raw_parts(rules, rule_count) };
    let sized: Vec<View> = rules.iter().map(|rule| unsafe { rule.bars.view() }).collect();
    let signals = unsafe { slice::from_raw_parts(signals, count) };
    let trades = unsafe { slice::from_raw_parts_mut(trades, count) };
    let mut kept: [(usize, usize, Vec<f64>); 4] = std::array::from_fn(|_| (usize::MAX, 0, Vec::new()));
    for (signal, trade) in signals.iter().zip(trades) {
        *trade = Trade { why: -1, held: 0, rule: 0, best_at: 0, worst_at: 0, gross: 0.0, best: 0.0, worst: 0.0,
                         atr: f64::NAN, level: f64::NAN };
        if signal.entry < 0 || signal.entry as usize >= c1.ts.len() || signal.end >= 0 && signal.end < signal.entry {
            continue;
        }
        let (entry, long) = (signal.entry as usize, signal.long != 0);
        let (price, entered) = (c1.open[entry], c1.ts[entry]);
        let atr_for = |n: usize| {
            let (rule, own) = (&rules[n], &sized[n]);
            let period = rule.period as usize;
            if rule.five {
                let to = (signal.c5_end.max(0) as usize).min(own.ts.len());
                return atr_of(own, to.saturating_sub(period + 1), to, period);
            }
            let end = entered.div_euclid(rule.bar_ms) * rule.bar_ms;
            let from = own.ts.partition_point(|&t| t < end - (rule.period + 1) * rule.bar_ms);
            atr_of(own, from, own.ts.partition_point(|&t| t < end), period)
        };
        let (mut picked, mut atr) = (0, None);
        if rule_count == 1 {
            atr = atr_for(0);
        } else {
            for n in 1..rule_count {   // risk.choose_auto
                if let Some(value) = atr_for(n).filter(|&value| value > 0.0) {
                    (picked, atr) = (n, Some(value));
                    if rules[n].atr[0] * value <= price * rules[0].widest {
                        break;
                    }
                }
            }
        }
        let rule = &rules[picked];
        let d = distances(rule, price, atr);
        let mut level = None;
        if rule.look > 0 && rule.bar_ms > 0 {
            let end = entered.div_euclid(rule.bar_ms) * rule.bar_ms;
            let (from, to) = (c1.ts.partition_point(|&t| t < end - rule.look * rule.bar_ms), c1.ts.partition_point(|&t| t < end));
            level = if long { c1.high[from..to].iter().copied().reduce(f64::max) }
                    else { c1.low[from..to].iter().copied().reduce(f64::min) };
            if rule.swing > 0 {
                let mut nearest: Option<(f64, f64)> = None;
                let mut offer = |at: f64| {
                    let away = (at - price).abs();
                    if level_target(rule, &d, price, long, atr, at).is_some() && nearest.is_none_or(|(least, _)| away < least) {
                        nearest = Some((away, at));
                    }
                };
                level.into_iter().for_each(&mut offer);
                for (n, (own, ms)) in far.iter().enumerate() {
                    let done = own.ts.partition_point(|&t| t <= entered - ms);
                    let slot = &mut kept[2 * n + long as usize];
                    if (slot.0, slot.1) != (done, rule.swing as usize) {
                        *slot = (done, rule.swing as usize, swings(own, done, long, rule.swing as usize));
                    }
                    slot.2.iter().copied().for_each(&mut offer);
                }
                level = nearest.map(|(_, at)| at).or(level);
            }
        }
        let target = level.and_then(|at| level_target(rule, &d, price, long, atr, at)).filter(|&t| t != 0.0).unwrap_or(d[4]);
        let share = !(rule.by_atr && atr.is_some_and(|atr| atr > 0.0));
        let sign = if long { 1.0 } else { -1.0 };
        let [from, lock, back] = rule.milk;
        let milk = !from.is_nan();
        let plan = ExitPlan {
            entry: price, entry_ts: entered as f64, init: d[0], act: d[1], trail: if share { rule.pct[2] } else { d[2] },
            be: d[3], tp: target, hold: rule.hold,
            milk_at: if milk { price * from / 1e4 } else { 0.0 },
            milk_lock: if milk { price * (1.0 + sign * lock / 1e4) } else { 0.0 },
            milk_keep: if milk { 1.0 - back } else { 0.0 },
            long, trail_share: share, milk, skip_trailing: rule.skip_trailing,
        };
        if ![plan.init, plan.act, plan.trail, plan.be, plan.tp, plan.hold, plan.milk_at, plan.milk_lock, plan.milk_keep]
            .iter().all(|number| number.is_finite()) {
            continue;
        }
        let own_end = if signal.end >= 0 { signal.end as usize + 1 } else { usize::MAX };
        let last = (entry + horizon).min(own_end);
        let until = last.min(c1.ts.len());
        let mut stop = 0.0;
        let got = walk(&c1.ts[entry..until], &c1.open[entry..until], &c1.high[entry..until], &c1.low[entry..until], &plan, &mut stop);
        let (held, why) = ((got / 8) as usize, got % 8);
        let at = entry + held - 1;
        let out = match why { 1 => c1.open[at], 2 | 3 => stop, _ => c1.close[at] };
        let (mut top, mut bottom) = (entry, entry);
        for i in entry..=at {
            if c1.high[i] > c1.high[top] { top = i; }
            if c1.low[i] < c1.low[bottom] { bottom = i; }
        }
        let up = if c1.high[top] > price { (c1.high[top], top) } else { (price, entry) };
        let down = if c1.low[bottom] < price { (c1.low[bottom], bottom) } else { (price, entry) };
        let (best, worst) = if long { (up, down) } else { (down, up) };
        *trade = Trade {
            why: if why == 0 && last == own_end { 6 } else { why },
            held: held as i64, rule: picked as i64, best_at: best.1 as i64, worst_at: worst.1 as i64,
            gross: if why == 4 { target / price } else { (out / price - 1.0) * sign },
            best: best.0, worst: worst.0, atr: atr.unwrap_or(f64::NAN), level: level.unwrap_or(f64::NAN),
        };
    }
    true
}
