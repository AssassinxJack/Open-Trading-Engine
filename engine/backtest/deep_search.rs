// Replay the older strategies across all parameter combinations for one market's historical candles in a single native call.
// The result of an entry depends only on coin, minute, side and exit, so it is worked out once and each setting only looks it up.
// The trades are replay_trades_v1's own; the signals restate the Python rules with their numbers as arguments, the same sums in the same order.
include!("../learning/replay_prefilter.rs");

use std::{cell::RefCell, collections::HashMap, panic, rc::Rc};

const M1: i64 = 60_000;
const M5: i64 = 300_000;
const QUARTER: i64 = 900_000;
const HOUR: i64 = 3_600_000;
const BLOCK: i64 = 14_400_000;
const DAY: i64 = 86_400_000;
const WEEK: i64 = 7 * DAY;
const WINDOW: usize = 70; // backtest.WINDOW
const HISTORY: usize = 61; // assist.HISTORY: unbroken minutes the model's inputs need
const HORIZON: usize = 20_160; // backtest.HORIZONS[-1]
const TREND: i64 = 1; // how a trade ends beside its exit rule; 0: the rule alone
const CROSS5: i64 = 2;
const CROSS1: i64 = 3;

#[repr(C)]
pub struct Setting {
    kind: i64,
    ending: i64,
    p: [f64; 8],
}

/// One signal of the proof: net and known per exit rule, known 0 when there is no finished result.
#[repr(C)]
pub struct Row {
    setting: i64,
    i: i64,
    long: i64,
    raw: f64,
    net: [f64; 2],
    known: [i64; 2],
}

#[repr(C)]
pub struct Job {
    bars: Bars,
    vol: *const f64,
    bought: *const f64, // NaN: not said
    four: Bars,         // the coin's 4h and 1d candles that ended before the first minute
    day: Bars,
    btc: Bars, // BTC's 4h candles
    funding_ts: *const i64,
    funding_bps: *const f64,
    funding_hours: *const f64,
    funding_len: usize,
    rules: *const Rule, // per exit: the rule, and the rule of a trend trade; their candles are made here
    exits: usize,       // at most 2
    settings: *const Setting,
    count: usize,
    lo: i64,
    hi: i64,
    first_week: i64,
    weeks: usize,
    cost: f64,
    flat: f64,
    cutoff: f64,
    half: f64, // the coin's own half spread; NaN: by its volume
    half_default: f64,
    steps: *const [f64; 2],
    step_count: usize,
    k: f64,
    size: f64,
    taker: f64,
    real_in: [f64; 2], // long, short
    real_out: [f64; 2],
    delisted: i64,
    pow: extern "C" fn(f64, f64) -> f64, // Python's own, so that the last bit is the same
    log: extern "C" fn(f64) -> f64,
    net: *mut f64, // count x exits x weeks
    trades: *mut i64,
    known: *mut i64,
    rows: *mut Row, // proof only, else null
    room: usize,
    sweep: *const Sweep, // null: every signal counts, in net, trades and known; else one position per coin and line, in its book
    funding_known: *const i64, // sweep only: when each payment was known
    dollars: *const f64, // quote volume, when supplied
    minute_known: *const i64, // nonstandard minute receipts
    candle_holes: *const [i64; 2],
    holes_len: usize,
    assumed: i64,
}

/// As part, to write in. No pointer is looked at when there is nothing behind it.
unsafe fn part_mut<'a, T>(at: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 { &mut [] } else { unsafe { slice::from_raw_parts_mut(at, len) } }
}

unsafe fn part<'a, T>(at: *const T, len: usize) -> &'a [T] {
    if len == 0 { &[] } else { unsafe { slice::from_raw_parts(at, len) } }
}

/// Python's round(x, digits).
fn rounded(x: f64, digits: i32) -> f64 {
    let p = [1.0, 10.0, 100.0, 1e3, 1e4][digits as usize];
    let y = x * p;
    if y.abs() < 1e9 && ((y - y.floor()) - 0.5).abs() > 1e-5 {
        return y.round() / p;
    }
    format!("{:.*}", digits as usize, x).parse().unwrap()
}

fn clamp(x: f64) -> f64 {
    x.min(1.0).max(0.0)
}

#[derive(Clone, Copy)]
struct Bar {
    ts: i64,
    o: f64,
    h: f64,
    l: f64,
    c: f64,
    end: usize, // its last minute
    run: usize, // unbroken bars up to it
}

struct Quarter {
    bar: Bar,
    v: f64,
    pv: f64,
    ppv: f64,
}

type Hit = (usize, bool, f64); // minute, long, raw score

struct Ctx<'a> {
    ts: &'a [i64],
    o: &'a [f64],
    h: &'a [f64],
    l: &'a [f64],
    c: &'a [f64],
    v: &'a [f64],
    bought: &'a [f64],
    run: Vec<usize>,
    five: Vec<Bar>, // also broken ones, as backtest.to_5m
    five_done: Vec<u32>,
    hours: Vec<Bar>, // whole ones
    blocks: Vec<Bar>,
    days: Vec<Bar>,
    quarters: Vec<Quarter>,
    job: &'a Job,
    rolled: RefCell<HashMap<(bool, usize), Rc<Vec<f64>>>>,
    kept: RefCell<HashMap<(i64, usize), Rc<RefCell<Vec<f64>>>>>,
}

fn grouped(ts: &[i64], o: &[f64], h: &[f64], l: &[f64], c: &[f64], step: i64) -> (Vec<Bar>, Vec<usize>) {
    let (mut out, mut minutes): (Vec<Bar>, Vec<usize>) = (Vec::new(), Vec::new());
    for i in 0..ts.len() {
        let start = ts[i].div_euclid(step) * step;
        match out.last_mut() {
            Some(b) if b.ts == start => {
                b.h = b.h.max(h[i]);
                b.l = b.l.min(l[i]);
                b.c = c[i];
                b.end = i;
                *minutes.last_mut().unwrap() += 1;
            }
            _ => {
                out.push(Bar { ts: start, o: o[i], h: h[i], l: l[i], c: c[i], end: i, run: 1 });
                minutes.push(1);
            }
        }
    }
    (out, minutes)
}

fn runs(mut bars: Vec<Bar>, step: i64) -> Vec<Bar> {
    for k in 1..bars.len() {
        bars[k].run = if bars[k].ts == bars[k - 1].ts + step { bars[k - 1].run + 1 } else { 1 };
    }
    bars
}

fn whole((bars, minutes): (Vec<Bar>, Vec<usize>), step: i64) -> Vec<Bar> {
    runs(bars.into_iter().zip(minutes).filter(|x| x.1 as i64 == step / M1).map(|x| x.0).collect(), step)
}

/// The candle file's bars from before the first minute, then the ones made of whole hours.
fn with_older(older: View, hours: &[Bar], step: i64) -> Vec<Bar> {
    let mut out: Vec<Bar> = (0..older.ts.len())
        .map(|i| Bar { ts: older.ts[i], o: older.open[i], h: older.high[i], l: older.low[i], c: older.close[i], end: usize::MAX, run: 1 })
        .collect();
    let mut k = 0;
    while k < hours.len() {
        let start = hours[k].ts.div_euclid(step) * step;
        let mut j = k;
        let mut b = Bar { ts: start, ..hours[k] };
        while j < hours.len() && hours[j].ts < start + step {
            b = Bar { h: b.h.max(hours[j].h), l: b.l.min(hours[j].l), c: hours[j].c, end: hours[j].end, ..b };
            j += 1;
        }
        if (j - k) as i64 == step / HOUR {
            out.push(b);
        }
        k = j;
    }
    runs(out, step)
}

impl<'a> Ctx<'a> {
    unsafe fn new(job: &'a Job) -> Self {
        let bars = unsafe { job.bars.view() };
        let (ts, o, h, l, c, n) = (bars.ts, bars.open, bars.high, bars.low, bars.close, bars.ts.len());
        let mut run = vec![1usize; n];
        for i in 1..n {
            if ts[i] == ts[i - 1] + M1 { run[i] = run[i - 1] + 1; }
        }
        let v = unsafe { part(job.vol, n) };
        let five = grouped(ts, o, h, l, c, M5).0;
        let (mut five_done, mut k) = (vec![0u32; n], 0);
        for i in 0..n {
            while k < five.len() && five[k].ts <= ts[i] + M1 - M5 { k += 1; }
            five_done[i] = k as u32;
        }
        let hours = whole(grouped(ts, o, h, l, c, HOUR), HOUR);
        let quarters = whole(grouped(ts, o, h, l, c, QUARTER), QUARTER).into_iter().map(|bar| {
            let (mut v_, mut pv, mut ppv) = (0.0, 0.0, 0.0);
            for i in bar.end - 14..=bar.end {
                let price = (h[i] + l[i] + c[i]) / 3.0;
                v_ += v[i];
                pv += v[i] * price;
                ppv += v[i] * price * price;
            }
            Quarter { bar, v: v_, pv, ppv }
        }).collect();
        let blocks = with_older(unsafe { job.four.view() }, &hours, BLOCK);
        let days = with_older(unsafe { job.day.view() }, &hours, DAY);
        Ctx { ts, o, h, l, c, v, bought: unsafe { part(job.bought, n) }, run, five, five_done, hours, blocks, days, quarters, job,
              rolled: RefCell::new(HashMap::new()), kept: RefCell::new(HashMap::new()) }
    }

    /// Per minute the highest high (lowest low) of the n minutes before it.
    fn before(&self, high: bool, n: usize) -> Rc<Vec<f64>> {
        self.rolled.borrow_mut().entry((high, n)).or_insert_with(|| {
            let (x, mut q, mut out) = (if high { self.h } else { self.l }, VecDeque::<usize>::new(), vec![f64::NAN; self.ts.len()]);
            for i in 0..x.len() {
                if i >= n {
                    out[i] = x[q[0]];
                    if q[0] == i - n { q.pop_front(); }
                }
                while q.back().is_some_and(|&j| if high { x[j] <= x[i] } else { x[j] >= x[i] }) { q.pop_back(); }
                q.push_back(i);
            }
            Rc::new(out)
        }).clone()
    }

    /// Numbers that settings of one rule share, worked out at their first use; NaN: not yet.
    fn kept(&self, kind: i64, key: usize, len: usize) -> Rc<RefCell<Vec<f64>>> {
        self.kept.borrow_mut().entry((kind, key)).or_insert_with(|| Rc::new(RefCell::new(vec![f64::NAN; len]))).clone()
    }

    /// Decided inside the asked time, with the next minute there to enter at.
    fn judged(&self, i: usize) -> bool {
        let ms = self.ts[i] + M1;
        i >= WINDOW && i + 1 < self.ts.len() && self.ts[i + 1] == ms && self.job.lo <= ms && ms < self.job.hi
    }

    fn hour_done(&self, i: usize) -> Option<usize> {
        let k = self.hours.partition_point(|b| b.end <= i);
        (k > 0 && self.hours[k - 1].ts == (self.ts[i] + M1).div_euclid(HOUR) * HOUR - HOUR).then(|| k - 1)
    }

    /// model_entries._atr_signal: 15 unbroken closed hours that moved at all.
    fn ready(&self, i: usize) -> bool {
        self.hour_done(i).is_some_and(|k| self.hours[k].run >= 15
            && (k - 13..=k).any(|j| self.hours[j].h > self.hours[j].l || self.hours[j].c != self.hours[j - 1].c
                                    || self.hours[j].h != self.hours[j - 1].c))
    }

    fn give(&self, out: &mut Vec<Hit>, i: usize, side: Option<bool>) {
        if let Some(long) = side {
            if self.judged(i) && self.ready(i) { out.push((i, long, 1.0)); }
        }
    }

    /// Every closed bar of this size with `count` unbroken ones up to it.
    fn each(&self, bars: &[Bar], count: usize, out: &mut Vec<Hit>, rule: impl Fn(&[Bar]) -> Option<bool>) {
        for k in count.max(1) - 1..bars.len() {
            if bars[k].run >= count && bars[k].end != usize::MAX && self.judged(bars[k].end) {
                self.give(out, bars[k].end, rule(&bars[k + 1 - count..=k]));
            }
        }
    }

    fn sigma(&self, xs: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mean = total(xs.iter().copied()) / n;
        (total(xs.iter().map(|x| (self.job.pow)(x - mean, 2.0))) / n).sqrt()
    }
}

fn sign(up: bool, down: bool) -> Option<bool> {
    if up == down { None } else { Some(up) }
}

fn top(bars: &[Bar]) -> f64 {
    bars.iter().map(|b| b.h).fold(f64::NEG_INFINITY, f64::max)
}

fn bottom(bars: &[Bar]) -> f64 {
    bars.iter().map(|b| b.l).fold(f64::INFINITY, f64::min)
}

/// backtest.ema_crosses: (bar, up) from bar 70 on.
fn crosses(closes: impl Iterator<Item = f64>, fast: f64, slow: f64) -> Vec<(usize, bool)> {
    let (mut out, mut ef, mut es, mut prev) = (Vec::new(), 0.0, 0.0, false);
    let (kf, ks) = (2.0 / (fast + 1.0), 2.0 / (slow + 1.0));
    for (k, c) in closes.enumerate() {
        if k == 0 {
            (ef, es) = (c, c);
        } else {
            ef += kf * (c - ef);
            es += ks * (c - es);
        }
        let up = ef > es;
        if k >= WINDOW && up != prev { out.push((k, up)); }
        prev = up;
    }
    out
}

fn crosses5(x: &Ctx, fast: f64, slow: f64) -> Vec<(usize, bool)> {
    crosses(x.five.iter().map(|b| b.c), fast, slow).into_iter()
        .map(|(k, up)| (x.five[k], up))
        .filter(|(b, _)| x.ts[b.end] == b.ts + M5 - M1 && x.run[b.end] >= 10)   // this bar and the one before it are whole
        .map(|(b, up)| (b.end, up)).collect()
}

/// Wilder's RSI at every close of the window; NaN for the first n.
fn rsi(bars: &[Bar], n: usize, line: &mut Vec<f64>) {
    line.clear();
    line.resize(bars.len(), f64::NAN);
    let (mut gain, mut loss, m) = (0.0f64, 0.0f64, n as f64);
    for i in 1..bars.len() {
        let moved = bars[i].c - bars[i - 1].c;
        let (up, down) = (moved.max(0.0), (-moved).max(0.0));
        if i <= n {
            (gain, loss) = (gain + up / m, loss + down / m);
        } else {
            (gain, loss) = ((gain * (m - 1.0) + up) / m, (loss * (m - 1.0) + down) / m);
        }
        if i >= n { line[i] = if loss != 0.0 { 100.0 - 100.0 / (1.0 + gain / loss) } else if gain != 0.0 { 100.0 } else { 50.0 }; }
    }
}

/// The first close of a day's part beyond a level, once per side. part: from the day's start, in ms.
fn day_break(x: &Ctx, from: i64, until: i64, out: &mut Vec<Hit>, levels: impl Fn(i64, usize) -> Option<(f64, f64)>) {
    let mut day = (x.job.lo - M1).div_euclid(DAY) * DAY;
    while day < x.job.hi {
        let first = x.ts.partition_point(|&t| t < day);
        let (mut known, mut crossed) = (None, [false; 2]);
        let mut i = first;
        while i < x.ts.len() && x.ts[i] == day + (i - first) as i64 * M1 && x.ts[i] < day + until {
            if x.ts[i] >= day + from {
                if x.ts[i] == day + from {
                    known = levels(day, i);
                    if known.is_none() { break; }
                }
                let (up, down) = known.unwrap();
                let side = if x.c[i] > up { Some(true) } else if x.c[i] < down { Some(false) } else { None };
                if let Some(long) = side.filter(|&long| !crossed[long as usize]) {
                    crossed[long as usize] = true;
                    if !(x.h[i] > up && x.l[i] < down) { x.give(out, i, side); }
                }
            }
            i += 1;
        }
        day += DAY;
    }
}

/// The whole hours of [from, to), all of them or none.
fn hours_of<'a>(x: &'a Ctx, from: i64, to: i64) -> Option<&'a [Bar]> {
    let (a, b) = (x.hours.partition_point(|b| b.ts < from), x.hours.partition_point(|b| b.ts < to));
    ((b - a) as i64 == (to - from) / HOUR).then(|| &x.hours[a..b])
}

/// Friday 16:00 in New York.
fn weekend(ms: i64) -> bool {
    let days = ms.div_euclid(DAY);
    if ms % HOUR != 0 || (days + 3).rem_euclid(7) != 4 { return false; }
    let start = |year: i64| (year - 1970) * 365 + (year - 1969) / 4;   // right from 1970 to 2099
    let mut year = 1970 + days / 365;
    while start(year) > days { year -= 1; }
    let leap = (year % 4 == 0) as i64;
    let sunday = |day: i64| day + 6 - (day + 3).rem_euclid(7);
    let (second, first) = (sunday(start(year) + 66 + leap), sunday(start(year) + 304 + leap));
    ms.rem_euclid(DAY) / HOUR == if second <= days && days < first { 20 } else { 21 }
}

/// Decimals of the shortest text that reads back as this price.
fn places(x: f64) -> usize {
    let said = format!("{x}");
    said.split_once('.').map_or(0, |(_, part)| part.trim_end_matches('0').len())
}

/// The strategy's signals with these numbers. A new strategy is one arm here and one row in deep_search.TABLE.
fn signals(x: &Ctx, kind: i64, p: &[f64; 8], out: &mut Vec<Hit>) -> bool {
    let (n, job) = (x.ts.len(), x.job);
    let int = |k: usize| p[k] as usize;
    match kind {
        0 => {   // breakout: range bars, buffer, volume bars, widest range | weights
            let (rb, vb) = (int(0), int(2));
            if rb.max(vb) + 1 > WINDOW || rb == 0 || vb == 0 { return false; }
            let (high, low) = (x.before(true, rb), x.before(false, rb));
            for i in WINDOW..n.saturating_sub(1) {
                let (hi, lo, c) = (high[i], low[i], x.c[i]);
                let long = c > hi * (1.0 + p[1]);
                if !long && !(c < lo * (1.0 - p[1])) { continue; }
                let (width, mid) = (hi - lo, (hi + lo) / 2.0);
                if width <= 0.0 || width / mid > p[3] { continue; }
                let dist = if long { c - hi } else { lo - c };
                let mean = total(x.v[i - vb..i].iter().copied()) / vb as f64;
                let ratio = if mean > 0.0 { x.v[i] / mean } else { 0.0 };
                let span = x.h[i] - x.l[i];
                let at = if span > 0.0 { (c - x.l[i]) / span } else { 0.5 };
                let strength = if long || span <= 0.0 { at } else { 1.0 - at };
                let score = clamp(p[4] * clamp(dist / width) + p[5] * clamp((ratio - 1.0) / 2.0) + p[6] * strength);
                if score >= job.cutoff { out.push((i, long, rounded(score, 4))); }
            }
        }
        1 => {   // accel: bars, baseline bars, volume ratio, move
            let (k, base, m) = (int(0), int(1), p[3]);
            if base + 2 * k > WINDOW || k == 0 || base == 0 || p[2] >= 3.0 { return false; }
            let (mut sorted, medians) = (Vec::with_capacity(base), x.kept(1, k * 100 + base, n));
            let mut medians = medians.borrow_mut();
            for i in WINDOW..n.saturating_sub(1) {
                let recent = x.c[i] / x.c[i - k] - 1.0;
                if recent.abs() < m || (1..k).any(|j| x.v[i + 1 - j] < x.v[i - j]) { continue; }
                let prior = x.c[i - k] / x.c[i - 2 * k] - 1.0;
                if recent.abs() <= prior.abs() || prior != 0.0 && prior * recent < 0.0 && prior.abs() > m { continue; }
                if medians[i].is_nan() {
                    sorted.clear();
                    sorted.extend_from_slice(&x.v[i + 1 - k - base..i + 1 - k]);
                    sorted.sort_unstable_by(f64::total_cmp);
                    medians[i] = if base % 2 == 1 { sorted[base / 2] } else { (sorted[base / 2 - 1] + sorted[base / 2]) / 2.0 };
                }
                let middle = medians[i];
                if middle <= 0.0 { continue; }
                let ratio = total(x.v[i + 1 - k..=i].iter().copied()) / k as f64 / middle;
                if ratio < p[2] { continue; }
                let long = recent > 0.0;
                let mut confirm = 0.5;
                if x.five_done[i] > 0 {
                    let last = x.five[x.five_done[i] as usize - 1];
                    if !(if long { last.c - last.o > 0.0 } else { last.c - last.o < 0.0 }) { continue; }
                    confirm = 1.0;
                }
                let volume = clamp((ratio - p[2]) / (3.0 - p[2]) * 0.7 + 0.3);
                let price = clamp(recent.abs() / (3.0 * m));
                out.push((i, long, rounded(clamp(0.40 * volume + 0.35 * price + 0.15 * confirm + 0.10 * 0.5), 4)));
            }
        }
        2 => {   // trend: least move in round trips of cost | side
            let (s, cost, mut was) = (p[1], job.cost * p[0] / 2.0, false);
            for i in 19..n {
                if (x.ts[i] + M1) % M5 != 0 { continue; }
                if x.run[i] < 20 { was = false; continue; }
                let (a, b, c, d) = (x.c[i - 15], x.c[i - 10], x.c[i - 5], x.c[i]);
                let moved = s * (d - a);
                let now = s * (d - c) > 0.0 && (s * (c - b) > 0.0 || s * (b - a) > 0.0) && moved > 0.0 && moved * 1e4 >= 2.0 * cost * a;
                if now && !was && x.judged(i) { out.push((i, s > 0.0, 1.0)); }
                was = now;
            }
        }
        3 | 4 => {   // ema5, ema: fast, slow
            if !(1.0 <= p[0] && p[0] < p[1]) { return false; }
            let found = if kind == 3 { crosses5(x, p[0], p[1]) } else { crosses(x.c.iter().copied(), p[0], p[1]) };
            out.extend(found.into_iter().filter(|&(i, _)| if kind == 3 { x.judged(i) } else { i + 1 < n }).map(|(i, up)| (i, up, 1.0)));
        }
        5 => {   // channel_breakout: 4h bars
            let length = int(0);
            for k in length + 1..=x.blocks.len() {
                let last = x.blocks[k - 1];
                if last.run < length + 1 || x.blocks[k - 1 - length].end == usize::MAX { continue; }   // only bars made of the minutes
                let (recent, block) = (&x.blocks[k - length..k], last.ts + BLOCK);
                let first = x.ts.partition_point(|&t| t < block);
                if block + BLOCK <= job.lo || block >= job.hi || first >= n || x.ts[first] != block { continue; }
                let most = recent.iter().flat_map(|b| [b.o, b.h, b.l, b.c]).map(places).max().unwrap_or(0).min(8);
                let tick = (job.pow)(10.0, -(most as f64));
                let (up, down) = (top(recent) + tick, bottom(recent) - tick);
                let (mut hi, mut lo) = (f64::NEG_INFINITY, f64::INFINITY);
                for i in first..n.min(first + 240) {
                    if x.ts[i] != block + (i - first) as i64 * M1 { break; }
                    x.give(out, i, sign(x.h[i] >= up && hi < up, x.l[i] <= down && lo > down));
                    (hi, lo) = (hi.max(x.h[i]), lo.min(x.l[i]));
                }
            }
        }
        6 => {   // snapback: bars, move, turn bars, part back, target part, least target
            let k = int(0);
            if k < 2 { return false; }
            let (high, low, places) = (x.before(true, k), x.before(false, k), x.kept(6, k, 2 * n));
            let mut places = places.borrow_mut();
            for i in WINDOW.max(k)..n {
                if x.run[i] < k || !x.judged(i) || (high[i + 1] - low[i + 1]) / high[i + 1] < p[1] { continue; }
                let (from, c, o) = (i + 1 - k, x.c[i], x.o[i]);
                if c == o { continue; }
                if places[2 * i].is_nan() {   // the first highest and the first lowest minute
                    places[2 * i] = (from..=i).find(|&j| x.h[j] == high[i + 1]).unwrap() as f64;
                    places[2 * i + 1] = (from..=i).find(|&j| x.l[j] == low[i + 1]).unwrap() as f64;
                }
                let (hi, lo) = (places[2 * i] as usize, places[2 * i + 1] as usize);
                let size = x.h[hi] - x.l[lo];
                if hi == lo || size / x.h[hi] < p[1] { continue; }
                let long = hi < lo;
                let (s, ext, at) = if long { (1.0, x.l[lo], lo) } else { (-1.0, x.h[hi], hi) };
                if (i - at) as f64 >= p[2] || s * (c - o) <= 0.0 || s * (c - ext) / size > p[3] { continue; }
                if s * (ext + s * p[4] * size - c) / c < p[5] { continue; }
                out.push((i, long, rounded(clamp(0.75 + 0.25 * (size / x.h[hi] / p[1] - 1.0)), 4)));
            }
        }
        7 => {   // bounce: dip bars, deepest stop, hours of the low | stop buffer, score
            let (k, back) = (int(0), int(2));
            let low: Vec<f64> = (0..x.hours.len()).map(|j| if x.hours[j].run >= back { bottom(&x.hours[j + 1 - back..=j]) } else { f64::NAN }).collect();
            let mut done = 0;
            for i in WINDOW..n {
                while done < x.hours.len() && x.hours[done].end <= i { done += 1; }
                if done == 0 || x.hours[done - 1].ts != (x.ts[i] + M1).div_euclid(HOUR) * HOUR - HOUR { continue; }
                let (floor, c) = (low[done - 1], x.c[i]);
                if !(x.l[i].min(x.c[i - 1]) < floor && floor < c) || x.run[i] < k + 2 || !(x.c[i - k] > floor) || !x.judged(i) { continue; }
                let dip = x.l[i + 1 - k..=i].iter().copied().fold(f64::INFINITY, f64::min);
                if (c - dip) / c + p[3] <= p[1] { out.push((i, true, p[4])); }
            }
        }
        8 => day_break(x, 0, DAY, out, |day, i| {   // vol_breakout: part of yesterday's range
            let prior = hours_of(x, day - DAY, day)?;
            let span = top(prior) - bottom(prior);
            (span > 0.0).then(|| (x.o[i] + p[0] * span, x.o[i] - p[0] * span))
        }),
        9 => day_break(x, 0, DAY, out, |day, _| {   // nr7_breakout: days
            let hours = hours_of(x, day - p[0] as i64 * DAY, day)?;
            let days: Vec<(f64, f64)> = hours.chunks(24).map(|d| (top(d), bottom(d))).collect();
            let ((last, before), width) = ((days[days.len() - 1], days[days.len() - 2]), |d: &(f64, f64)| d.0 - d.1);
            let narrow = days[..days.len() - 1].iter().all(|d| width(&last) < width(d));
            (narrow && last.0 < before.0 && last.1 > before.1).then_some(last)
        }),
        10 => day_break(x, p[1] as i64 * HOUR, p[0] as i64 * HOUR, out, |day, _| {   // session_breakout: last hour, hours of the range
            hours_of(x, day, day + p[1] as i64 * HOUR).map(|b| (top(b), bottom(b)))
        }),
        11 => x.each(&x.blocks, int(0) + 2, out, |b| {   // turtle_soup: 4h bars
            let (before, last, prior) = (b[b.len() - 2], b[b.len() - 1], &b[..b.len() - 2]);
            let (low, high) = (bottom(prior), top(prior));
            if before.l < low && before.c <= low && last.c > low { return Some(true); }
            (before.h > high && before.c >= high && last.c < high).then_some(false)
        }),
        12 => x.each(&x.blocks, 120, out, |b| {   // supertrend_4h: ATR bars, factor
            let (n, m) = (int(0), p[0]);
            let range = |i: usize| if i == 0 { b[0].h - b[0].l } else { b[i].h.max(b[i - 1].c) - b[i].l.min(b[i - 1].c) };
            let mut atr = total((0..n).map(range)) / m;
            let (mut above, mut below) = (0.0, 0.0);
            let (mut was, mut up) = (false, false);
            for i in n - 1..b.len() {
                if i >= n { atr = (atr * (m - 1.0) + range(i)) / m; }
                let middle = (b[i].h + b[i].l) / 2.0;
                let (upper, lower) = (middle + p[1] * atr, middle - p[1] * atr);
                if i == n - 1 { (above, below) = (upper, lower); continue; }
                let close = b[i - 1].c;
                if upper < above || close > above { above = upper; }
                if lower > below || close < below { below = lower; }
                (was, up) = (up, if up { b[i].c >= below } else { b[i].c > above });
            }
            (up != was).then_some(up)
        }),
        13 => {   // vix_fix: high bars, band bars, range bars, share, deviations
            let (high, band, range) = (int(0), int(1), int(2));
            let (first, h) = (high + range - 1, &x.hours);
            if band > range { return false; }
            let mut fix = vec![f64::NAN; h.len()];
            let mut spike = vec![false; h.len()];
            for k in 0..h.len() {
                if h[k].run < high { continue; }
                let most = h[k + 1 - high..=k].iter().map(|b| b.c).fold(f64::NEG_INFINITY, f64::max);
                fix[k] = (most - h[k].l) / most * 100.0;
                if h[k].run < first { continue; }
                let part = &fix[k + 1 - band..=k];
                let mean = total(part.iter().copied()) / p[1];
                let deviation = (job.pow)(total(part.iter().map(|v| (job.pow)(v - mean, 2.0))) / p[1], 0.5);
                spike[k] = fix[k] >= mean + p[4] * deviation
                    || fix[k] >= p[3] * fix[k + 1 - range..=k].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            }
            let calm = |k: usize| !spike[k] && h[k].c > h[k - 1].c;
            for k in first + 20..h.len() {
                if h[k].run < first + 21 || !calm(k) { continue; }
                let before = (k - 21..k).rev().find(|&j| spike[j] || calm(j));
                x.give(out, h[k].end, before.filter(|&j| spike[j]).map(|_| true));
            }
        }
        14 => {   // kama_trend: bars, efficiency | fast, slow
            let (m, h) = (int(0), &x.hours);
            let ratio: Vec<f64> = (0..h.len()).map(|i| {
                if h[i].run <= m { return 0.0; }
                let walked = total((i - m..i).map(|j| (h[j + 1].c - h[j].c).abs()));
                if walked != 0.0 { (h[i].c - h[i - m].c).abs() / walked } else { 0.0 }
            }).collect();
            for k in 239..h.len() {
                if h[k].run < 240 || ratio[k] < p[1] || !x.judged(h[k].end) { continue; }
                let from = k - 239;
                let mut line = [0.0, 0.0, h[from + m - 1].c];
                for i in from + m..=k {
                    let share = (job.pow)(ratio[i] * (p[2] - p[3]) + p[3], 2.0);
                    line = [line[1], line[2], share * h[i].c + (1.0 - share) * line[2]];
                }
                let [before, last, now] = line;
                x.give(out, h[k].end, sign(now > last && last <= before && h[k].c > now, now < last && last >= before && h[k].c < now));
            }
        }
        15 => x.each(&x.blocks, int(0) + 2, out, |b| {   // streak_4h: closes in a row
            let moved = |i: usize| b[i + 1].c - b[i].c;
            sign((1..b.len() - 1).all(|i| moved(i) > 0.0) && moved(0) <= 0.0, (1..b.len() - 1).all(|i| moved(i) < 0.0) && moved(0) >= 0.0)
        }),
        16 => {   // residual_btc: regression bars, sum bars, threshold
            let (n, m) = (int(0), int(1));
            let btc = unsafe { job.btc.view() };
            x.each(&x.blocks, n + m + 1, out, |b| {
                let from = btc.ts.partition_point(|&t| t < b[0].ts);
                let to = btc.ts.partition_point(|&t| t < b[b.len() - 1].ts + BLOCK);
                if to - from != b.len() || b.iter().zip(&btc.ts[from..to]).any(|(b, &t)| b.ts != t) { return None; }
                let y: Vec<f64> = b.windows(2).map(|w| w[1].c / w[0].c - 1.0).collect();
                let v: Vec<f64> = btc.close[from..to].windows(2).map(|w| w[1] / w[0] - 1.0).collect();
                let (mut sx, mut sy) = (total(v[..n].iter().copied()), total(y[..n].iter().copied()));
                let mut sxx = total(v[..n].iter().map(|a| a * a));
                let mut sxy = total(v[..n].iter().zip(&y).map(|(a, b)| a * b));
                let (mut left, count) = (Vec::with_capacity(m + 1), n as f64);
                for i in n - 1..v.len() {
                    if i >= n {
                        let (a, b) = (v[i - n], y[i - n]);
                        (sx, sy) = (sx + v[i] - a, sy + y[i] - b);
                        (sxx, sxy) = (sxx + v[i] * v[i] - a * a, sxy + v[i] * y[i] - a * b);
                    }
                    let spread = count * sxx - sx * sx;
                    if spread <= 0.0 { return None; }
                    left.push(y[i] - (count * sxy - sx * sy) / spread * v[i]);
                }
                let score = |part: &[f64]| {
                    let sigma = x.sigma(part);
                    if sigma != 0.0 { total(part.iter().copied()) / (sigma * p[1].sqrt()) } else { 0.0 }
                };
                let (was, now) = (score(&left[..m]), score(&left[1..]));
                sign(was <= p[2] && p[2] < now, was >= -p[2] && -p[2] > now)
            })
        }
        17 => x.each(&x.days, int(1).max(28) + 2, out, |b| {   // tsmom_1d: threshold, days of the deviation
            let score = |end: usize| {
                let moves: Vec<f64> = (end + 1 - int(1)..=end).map(|i| (job.log)(b[i].c / b[i - 1].c)).collect();
                let sigma = x.sigma(&moves);
                if sigma == 0.0 { return 0.0; }
                total([7usize, 14, 28].iter().map(|&h| (job.log)(b[end].c / b[end - h].c) / (sigma * (h as f64).sqrt()))) / 3.0
            };
            let (was, now) = (score(b.len() - 2), score(b.len() - 1));
            sign(was <= p[0] && p[0] < now, was >= -p[0] && -p[0] > now)
        }),
        18 => {   // camarilla_fade: reach
            let q = &x.quarters;
            for k in 0..q.len() {
                let (b, cutoff) = (q[k].bar, q[k].bar.ts + QUARTER);
                let day = (cutoff - 1).div_euclid(DAY) * DAY;
                let count = ((cutoff - day) / QUARTER) as usize;
                if b.run < count || !x.judged(b.end) { continue; }
                let Some(prior) = hours_of(x, day - DAY, day) else { continue };
                let (close, reach) = (prior[23].c, p[0] * (top(prior) - bottom(prior)));
                let (s3, s4, r3, r4) = (close - reach / 4.0, close - reach / 2.0, close + reach / 4.0, close + reach / 2.0);
                let side = |b: &Bar| sign(b.l < s3 && s3 < b.c, b.h > r3 && r3 > b.c);
                let Some(now) = side(&b) else { continue };
                let spoiled = q[k + 1 - count..k].iter().any(|b| (if now { b.bar.c < s4 } else { b.bar.c > r4 }) || side(&b.bar) == Some(now));
                x.give(out, b.end, (!spoiled).then_some(now));
            }
        }
        19 => {   // rsi2_pullback: RSI bars, low, hours of the mean
            let (m, mut line) = (int(2), Vec::new());
            for k in m + 9..x.hours.len() {
                if x.hours[k].run < m + 10 || !x.judged(x.hours[k].end) { continue; }
                let b = &x.hours[k - m - 9..=k];
                rsi(b, int(0), &mut line);
                let (was, now, c) = (line[m + 8], line[m + 9], x.hours[k].c);
                let (low, high) = (now < p[1] && p[1] <= was, now > 100.0 - p[1] && 100.0 - p[1] >= was);
                if !low && !high { continue; }
                let mean = total(b[10..].iter().map(|b| b.c)) / p[2];
                x.give(out, x.hours[k].end, sign(low && c > mean, high && c < mean));
            }
        }
        20 => {   // taker_divergence: hours
            let (m, h) = (int(0), &x.hours);
            let flows: Vec<Option<(f64, f64)>> = h.iter().map(|b| {
                let span = b.end - 59..=b.end;
                (!x.bought[span.clone()].iter().any(|v| v.is_nan()))
                    .then(|| (x.v[span.clone()].iter().fold(0.0, |a, v| a + v), x.bought[span].iter().fold(0.0, |a, v| a + v)))
            }).collect();
            for k in 2 * m - 2..h.len() {
                if h[k].run < 2 * m - 1 || !x.judged(h[k].end) { continue; }
                let old = &h[k + 1 - m..k];
                let (mut hi, mut lo) = (0, 0);
                for j in 0..old.len() {
                    if old[j].c >= old[hi].c { hi = j; }
                    if old[j].c <= old[lo].c { lo = j; }
                }
                let (long, before) = if h[k].c > old[hi].c { (false, hi) } else if h[k].c < old[lo].c { (true, lo) } else { continue };
                if flows[k + 2 - 2 * m..=k].iter().any(Option::is_none) { continue; }
                let share = |end: usize| {
                    let part = &flows[end + 1 - m..=end];
                    let volume = total(part.iter().map(|f| f.unwrap().0));
                    (volume > 0.0).then(|| (2.0 * total(part.iter().map(|f| f.unwrap().1)) - volume) / volume)
                };
                if let (Some(now), Some(then)) = (share(k), share(k + 1 - m + before)) {
                    x.give(out, h[k].end, (if long { now > then } else { now < then }).then_some(long));
                }
            }
        }
        21 => {   // vwap_reclaim: deviations, least width in round trips of cost
            let q = &x.quarters;
            for k in 95..q.len() {
                let b = q[k].bar;
                if b.run < 96 || !x.judged(b.end) { continue; }
                let part = &q[k - 95..=k];
                let volume = total(part.iter().map(|b| b.v));
                if !(volume > 0.0) { continue; }
                let mean = total(part.iter().map(|b| b.pv)) / volume;
                let band = p[0] * (total(part.iter().map(|b| b.ppv)) / volume - mean * mean).max(0.0).sqrt();
                if band / mean < p[1] * job.cost / 1e4 { continue; }
                x.give(out, b.end, sign(b.l < mean - band && mean - band < b.c, b.h > mean + band && mean + band > b.c));
            }
        }
        22 => x.each(&x.blocks, int(1) + int(2) + 1, out, |b| {   // ichimoku_4h: turn, base, far
            let last = b.len() - 1;
            let middle = |n: usize, end: usize| (top(&b[end + 1 - n..=end]) + bottom(&b[end + 1 - n..=end])) / 2.0;
            let (fast, slow, far) = (int(0), int(1), int(2));
            let cloud = |k: usize| if k + 1 < slow + far { (f64::NAN, f64::NAN) } else {
                ((middle(fast, k - slow) + middle(slow, k - slow)) / 2.0, middle(far, k - slow)) };
            let (now, was, turn, base) = (cloud(last), cloud(last - 1), middle(fast, last), middle(slow, last));
            let (c, before, then) = (b[last].c, b[last - 1].c, b[last - slow].c);
            sign(c > now.0.max(now.1) && before <= was.0.max(was.1) && turn > base && c > then,
                 c < now.0.min(now.1) && before >= was.0.min(was.1) && turn < base && c < then)
        }),
        23 => {   // funding_extreme: deviations, settlements
            let (ts, bps) = unsafe { (part(job.funding_ts, job.funding_len), part(job.funding_bps, job.funding_len)) };
            for b in &x.hours {
                let cutoff = b.ts + HOUR;
                if b.run < 25 || !x.judged(b.end) { continue; }
                let to = ts.partition_point(|&t| t < cutoff);
                let from = ts.partition_point(|&t| t < cutoff - 100 * DAY).max(to.saturating_sub(int(1)));
                if to == from || ts[to - 1] < cutoff - HOUR || (to - from) * 3 < int(1) * 2 { continue; }
                let gap = |a: i64, b: i64| ((b - a) as f64 / HOUR as f64).round_ties_even();
                if ts[from..to].windows(2).any(|w| gap(w[0], w[1]) != gap(ts[from], ts[from + 1])) { continue; }
                let rates = &bps[from..to];
                let sigma = x.sigma(rates);
                if sigma == 0.0 { continue; }
                let z = (rates[rates.len() - 1] - total(rates.iter().copied()) / rates.len() as f64) / sigma;
                let first = x.hours.partition_point(|h| h.ts < b.ts - 24 * HOUR);
                let moved = b.c - x.hours[first].c;
                x.give(out, b.end, sign(z <= -p[0] && moved < 0.0, z >= p[0] && moved > 0.0));
            }
        }
        24 => x.each(&x.blocks, 2, out, |b| {   // outside_bar_4h
            let outside = b[1].h > b[0].h && b[1].l < b[0].l;
            sign(outside && b[1].c > b[1].o, outside && b[1].c < b[1].o)
        }),
        25 => x.each(&x.blocks, int(0) + 1 + int(1), out, |b| {   // pivot_fade_4h: bars before, bars after
            let at = int(0);
            let rest = || b.iter().enumerate().filter(|&(i, _)| i != at).map(|(_, b)| b);
            sign(rest().all(|r| b[at].l < r.l), rest().all(|r| b[at].h > r.h))
        }),
        26 => x.each(&x.hours, 120, out, |b| weekend(b[119].ts + HOUR).then_some(true)),   // weekend_long
        27 => {   // rsi_divergence: RSI bars, before, after, least apart, most apart, low
            let (left, right, near, far) = (int(1), int(2), int(3), int(4));
            const TAIL: usize = 80;
            if left + right + 1 + far > TAIL || int(0) > 240 - TAIL { return false; }
            let (tails, whole) = (x.kept(27, int(0), TAIL * x.hours.len()), RefCell::new(Vec::new()));
            x.each(&x.hours, 240, out, |b| {
                let (mut tails, mut whole, new) = (tails.borrow_mut(), whole.borrow_mut(), TAIL - 1 - right);
                let at = TAIL * x.hours.partition_point(|h| h.ts < b[239].ts);
                if tails[at].is_nan() {
                    rsi(b, int(0), &mut whole);
                    tails[at..at + TAIL].copy_from_slice(&whole[240 - TAIL..]);
                }
                let (line, b) = (&tails[at..at + TAIL], &b[240 - TAIL..]);
                let pivot = |p: usize, s: f64| (p - left..p).chain(p + 1..=p + right).all(|j| s * line[p] < s * line[j]);
                let found = |s: f64, price: fn(&Bar) -> f64, extreme: f64| {
                    if !pivot(new, s) { return false; }
                    let old = (new - far..new).rev().find(|&p| pivot(p, s)).unwrap_or(new);
                    new - old >= near && s * line[old] < s * extreme && s * line[new] > s * line[old] && s * price(&b[new]) < s * price(&b[old])
                };
                sign(found(1.0, |b| b.l, p[5]), found(-1.0, |b| b.h, 100.0 - p[5]))
            })
        }
        _ => return false,
    }
    true
}

/// train_entry_model.paid_funding; None: not covered, then the flat rate stays.
fn paid(ts: &[i64], bps: &[f64], hours: &[f64], long: bool, entry: i64, exit: i64) -> Option<f64> {
    if ts.len() < 2 || entry < ts[0] { return None; }
    let (i, j) = (ts.partition_point(|&t| t <= entry), ts.partition_point(|&t| t <= exit));
    if bps[i..j].iter().any(|r| r.is_nan()) { return None; }
    let (due, hour) = (1_000.0, HOUR as f64);
    for k in i - 1..j {
        let (a, ha) = (ts[k] as f64, hours[k]);
        if !(ha > 0.0) { return None; }
        if k + 1 == ts.len() {
            if exit as f64 + due >= a + ha * hour { return None; }
            break;
        }
        let (b, hb) = (ts[k + 1] as f64, hours[k + 1]);
        let step = (if hb > 0.0 { ha.min(hb) } else { ha }) * hour;
        let first = a + ha * hour;
        if b - first > step / 2.0 {
            let from = entry as f64 - due;
            let slot = if from < first { first } else { first + (((from - first) / step).floor() + 1.0) * step };
            if slot < b - step / 2.0 && slot <= exit as f64 + due { return None; }
        }
    }
    Some(total(bps[i..j].iter().copied()) * if long { 1.0 } else { -1.0 })
}

/// The results of entries, each worked out once per way of ending.
struct Ending {
    slot: Vec<u32>, // 2 x minute + long
    asked: Vec<(u32, bool)>,
    done: usize,
    net: Vec<f64>, // per entry and exit
    known: Vec<i64>,
    taken: Vec<Option<Outcome>>, // sweep only, per entry and exit; asked: known is 1
    crosses: Vec<(usize, bool)>,
}

struct Prices {
    range: Vec<f64>,
    volume: Vec<f64>,
    dollars: Vec<f64>,
    delayed: Vec<(usize, i64)>,
}

impl Prices {
    fn new(h: &[f64], l: &[f64], c: &[f64], v: &[f64], quote: &[f64], delayed: &[(usize, i64)], assumed: bool) -> Self {
        let n = c.len();
        let mut prices = Prices { range: vec![0.0; n + 1], volume: vec![0.0; n + 1], dollars: vec![0.0; if quote.is_empty() { 0 } else { n + 1 }], delayed: delayed.to_vec() };
        for i in 0..n {
            prices.range[i + 1] = prices.range[i] + (h[i] - l[i]) / c[i] * 1e4;
            let estimated = v[i] * c[i];
            let estimated = if assumed && !(estimated.is_finite() && estimated > 0.0) { 0.0 } else { estimated };
            prices.volume[i + 1] = prices.volume[i] + estimated;
            if !quote.is_empty() {
                prices.dollars[i + 1] = prices.dollars[i] + if quote[i].is_finite() { quote[i] } else { estimated };
            }
        }
        prices
    }

    fn known_sum(&self, sums: &[f64], lo: usize, hi: usize, clock: i64) -> (f64, usize) {
        let start = self.delayed.partition_point(|&(i, _)| i < lo);
        let (mut value, mut count) = (sums[hi] - sums[lo], hi - lo);
        for &(i, k) in self.delayed[start..].iter().take_while(|&&(i, _)| i < hi) {
            if k > clock {
                value -= sums[i + 1] - sums[i];
                count -= 1;
            }
        }
        (value, count)
    }

    // A silent decision minute uses the preceding day's known turnover per minute.
    // Use timestamps so a hole never brings older candles into the day.
    fn impact_volume(&self, job: &Job, i: usize) -> f64 {
        let clock = unsafe { *job.bars.ts.add(i) } + M1;
        if job.assumed != 0 && !(self.known_sum(&self.volume, i, i + 1, clock).0 > 0.0) {
            let ts = unsafe { part(job.bars.ts, i + 1) };
            let lo = ts.partition_point(|&t| t < clock - DAY);
            return self.known_sum(&self.volume, lo, i + 1, clock).0 / 1440.0;
        }
        let (total, count) = self.known_sum(&self.volume, (i + 1).saturating_sub(60), i + 1, clock);
        total / count.max(1) as f64
    }

    /// Half the spread and one side of a market order after minute i, as fill_sim.costs_of.
    fn side(&self, job: &Job, i: usize) -> (f64, f64) {
        let mean = |sums: &[f64], n: usize| {
            let lo = (i + 1).saturating_sub(n);
            let clock = if self.delayed.is_empty() { 0 } else { (unsafe { *job.bars.ts.add(i) }) + M1 };
            let (total, count) = self.known_sum(sums, lo, i + 1, clock);
            total / count.max(1) as f64
        };
        let day = mean(&self.range, 1440);
        let wild = (if day > 0.0 { (mean(&self.range, 15) / day).sqrt() } else { 1.0 }).max(0.5).min(3.0);
        let volume = self.impact_volume(job, i);
        let known = volume.is_finite() && volume > 0.0;
        if job.assumed != 0 && !known { return (f64::NAN, f64::NAN); }
        let half = if !job.half.is_nan() { job.half } else {
            let traded = mean(&self.volume, 1440) * 1440.0;
            unsafe { part(job.steps, job.step_count) }.iter().find(|s| traded >= s[0]).map_or(job.half_default, |s| s[1])
        };
        let spread = half * (job.pow)(wild.max(1.0), 0.4);
        let range = mean(&self.range, 60);
        let range = if job.assumed != 0 && range == 0.0 { day } else { range };
        let range = if job.assumed != 0 && range == 0.0 { spread } else { range };
        let impact = if known { range * (job.size / volume).sqrt() } else { 0.0 };
        (spread, job.k * (spread + impact))
    }

    /// fill_sim.costs_of: the round trip without the fees, and a stop's extra slip.
    fn net(&self, job: &Job, i: usize, long: bool, stopped: bool, fixed: f64) -> f64 {
        let (side, way) = (self.side(job, i).1, !long as usize);
        fixed + job.cost - 2.0 * job.taker - side.max(job.real_in[way]) - side - (if stopped { job.real_out[way] } else { 0.0 })
    }
}

unsafe fn work(job: &Job) -> i64 {
    let x = unsafe { Ctx::new(job) };
    let n = x.ts.len();
    let (fund_ts, fund_bps, fund_hours) = unsafe {
        (part(job.funding_ts, job.funding_len), part(job.funding_bps, job.funding_len), part(job.funding_hours, job.funding_len)) };
    let settings = unsafe { part(job.settings, job.count) };
    let sweep = unsafe { job.sweep.as_ref() };
    let fund = unsafe { funding_of(job) };
    let steps = sweep.map(|_| Steps::new(Tape { ts: x.ts, o: x.o, h: x.h, l: x.l, c: x.c }, job));
    let cells = if sweep.is_some() { 0 } else { job.count * job.exits * job.weeks };
    let (net, trades, known) = unsafe {
        (part_mut(job.net, cells), part_mut(job.trades, cells), part_mut(job.known, cells)) };
    let prices = Prices::new(x.h, x.l, x.c, x.v, unsafe { part(job.dollars, if job.dollars.is_null() || sweep.is_none() { 0 } else { n }) },
                             steps.as_ref().map_or(&[], |s| s.delayed.as_slice()), job.assumed != 0);
    // The candles of each exit rule, also broken ones, as backtest.Tape.bars.
    let mut sized = Vec::new();
    for e in 0..2 * job.exits {
        let mut rule = unsafe { std::ptr::read(job.rules.add(e)) };
        let bars = grouped(x.ts, x.o, x.h, x.l, x.c, rule.bar_ms).0;
        let ts: Vec<i64> = bars.iter().map(|b| b.ts).collect();
        let col: [Vec<f64>; 4] = [|b: &Bar| b.o, |b: &Bar| b.h, |b: &Bar| b.l, |b: &Bar| b.c].map(|get| bars.iter().map(get).collect());
        rule.bars = Bars { ts: ts.as_ptr(), open: col[0].as_ptr(), high: col[1].as_ptr(), low: col[2].as_ptr(), close: col[3].as_ptr(), len: ts.len() };
        sized.push((rule, ts, col));
    }
    let none = || Bars { ts: std::ptr::null(), open: std::ptr::null(), high: std::ptr::null(), low: std::ptr::null(), close: std::ptr::null(), len: 0 };
    let far = [none(), none()];
    let mut endings: [Option<Ending>; 4] = [None, None, None, None];
    let (mut hits, mut told) = (Vec::<Hit>::new(), 0usize);
    let mut from = 0;
    while from < settings.len() {   // one strategy at a time
        let kind = (settings[from].kind, settings[from].ending);
        let to = from + settings[from..].iter().take_while(|s| (s.kind, s.ending) == kind).count();
        let way = kind.1 as usize;
        if way > 3 { return -2 - from as i64; }
        let mut end = endings[way].take().unwrap_or_else(|| Ending {
            slot: vec![u32::MAX; 2 * n], asked: Vec::new(), done: 0, net: Vec::new(), known: Vec::new(), taken: Vec::new(),
            crosses: match kind.1 { CROSS5 => crosses5(&x, 9.0, 21.0), CROSS1 => crosses(x.c.iter().copied(), 9.0, 21.0), _ => Vec::new() },
        });
        let mut found: Vec<Vec<(u32, f64)>> = Vec::with_capacity(to - from);
        for (s, setting) in settings[from..to].iter().enumerate() {
            hits.clear();
            if !signals(&x, setting.kind, &setting.p, &mut hits) { return -2 - (from + s) as i64; }
            hits.retain(|&(i, _, raw)| x.run[i] >= HISTORY && i >= WINDOW && i + 1 < n && raw - 0.01 * job.cost >= job.cutoff
                && job.lo <= x.ts[i] + M1 && x.ts[i] + M1 < job.hi);
            found.push(hits.iter().map(|&(i, long, raw)| {
                let slot = &mut end.slot[2 * i + long as usize];
                if *slot == u32::MAX {
                    *slot = end.asked.len() as u32;
                    end.asked.push((i as u32, long));
                }
                (*slot, raw)
            }).collect());
        }
        if let (Some(sweep), Some(steps)) = (sweep, &steps) {
            end.known.resize(end.asked.len() * job.exits, 0);
            end.taken.resize(end.asked.len() * job.exits, None);
            for (s, found) in found.iter_mut().enumerate() {
                found.sort_by_key(|&(slot, _)| end.asked[slot as usize].0);
                for e in 0..job.exits {
                    let mut line = unsafe { sweep.line(((from + s) * job.exits + e) as i64) };
                    for &(slot, _) in found.iter() {
                        let (i, long) = (end.asked[slot as usize].0 as usize, end.asked[slot as usize].1);
                        let ms = x.ts[i] + M1;
                        let Some(open) = line.open(ms) else { continue };
                        if x.ts[i + 1] != ms { line.count(open, NO_PRICE); continue; }   // the next minute is not there to enter at
                        let at = slot as usize * job.exits + e;
                        if end.known[at] == 0 {   // its result is only worked out when somebody takes it
                            end.known[at] = 1;
                            let after = end.crosses.partition_point(|c| c.0 <= i);
                            let own = end.crosses[after..].iter().find(|c| c.1 != long).map_or(-1, |c| c.0 as i64);
                            end.taken[at] = steps.trade(&sized[2 * e + (kind.1 == TREND) as usize].0, i + 1, own, long, job.delisted)
                                .and_then(|t| outcome(job, &prices, steps, &fund, i, long, t));
                        }
                        let got = end.taken[at].as_ref();
                        let stop_bps = got.map_or(0.0, |t| t.stop_bps / x.c[i] * 1e4);
                        line.take(ms, long, stop_bps, open, got, steps, &prices, job, i);
                    }
                }
            }
            endings[way] = Some(end);
            from = to;
            continue;
        }
        let fresh: Vec<Signal> = end.asked[end.done..].iter().map(|&(i, long)| {
            let i = i as usize;
            let after = end.crosses.partition_point(|c| c.0 <= i);
            let own = end.crosses[after..].iter().find(|c| c.1 != long).map_or(-1, |c| c.0 as i64);
            Signal { entry: i as i64 + 1, end: own, c5_end: x.five_done[i] as i64, long: long as i64 }
        }).collect();
        end.net.resize(end.asked.len() * job.exits, f64::NAN);
        end.known.resize(end.asked.len() * job.exits, 0);
        for e in 0..job.exits {
            let mut made: Vec<Trade> = Vec::with_capacity(fresh.len());
            let rule = &sized[2 * e + (kind.1 == TREND) as usize].0;
            let ok = unsafe { replay_trades_v1(&job.bars, far.as_ptr(), rule, 1, HORIZON, fresh.as_ptr(), made.as_mut_ptr(), fresh.len()) };
            if !ok { return -1; }
            unsafe { made.set_len(fresh.len()) };
            for (k, (s, t)) in fresh.iter().zip(&made).enumerate() {
                if t.why < 0 { continue; }
                let (entry, exit) = (s.entry as usize, s.entry as usize + t.held as usize - 1);
                if t.why == 0 && !(job.delisted != 0 && exit == n - 1) { continue; }   // still open: not a result
                let (start, stop) = (x.ts[entry], x.ts[exit]);
                let hold = (stop - start) as f64 / 3_600_000.0;
                let mut fixed = rounded(t.gross * 1e4 - job.cost - job.flat * hold / 8.0, 2);
                if let Some(paid) = paid(fund_ts, fund_bps, fund_hours, s.long != 0, start, stop) {
                    fixed = rounded(fixed + job.flat * (stop - start) as f64 / 3_600_000.0 / 8.0 - paid, 2);
                }
                let at = (end.done + k) * job.exits + e;
                end.net[at] = prices.net(job, entry - 1, s.long != 0, (1..=3).contains(&t.why), fixed);
                if job.assumed != 0 && !end.net[at].is_finite() { continue; }
                end.known[at] = (stop + M1).max(fund_ts.get(fund_ts.partition_point(|&t| t <= stop)).copied().unwrap_or(0));
            }
        }
        end.done = end.asked.len();
        for (s, found) in found.iter().enumerate() {
            for &(slot, raw) in found {
                let (i, long) = end.asked[slot as usize];
                let week = (x.ts[i as usize] + M1).div_euclid(WEEK) - job.first_week;
                if week < 0 || week as usize >= job.weeks { return -1; }
                let mut row = Row { setting: (from + s) as i64, i: i as i64, long: long as i64, raw, net: [f64::NAN; 2], known: [0; 2] };
                for e in 0..job.exits {
                    let at = slot as usize * job.exits + e;
                    (row.net[e], row.known[e]) = (end.net[at], end.known[at]);
                    if end.known[at] == 0 { continue; }
                    let cell = ((from + s) * job.exits + e) * job.weeks + week as usize;
                    net[cell] += end.net[at];
                    trades[cell] += 1;
                    known[cell] = known[cell].max(end.known[at]);
                }
                if !job.rows.is_null() {
                    if told < job.room { unsafe { job.rows.add(told).write(row) }; }
                    told += 1;
                }
            }
        }
        endings[way] = Some(end);
        from = to;
    }
    told as i64
}

/// 0 or the number of proof rows; -1 the engine stopped on this coin; -2 - n: setting n is not one this rule knows.
///
/// # Safety
/// The caller supplies plain columns (whole minutes in order, finite prices above 0) and room as Job says, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn deep_search_v1(job: *const Job) -> i64 {
    panic::catch_unwind(panic::AssertUnwindSafe(|| unsafe { work(&*job) })).unwrap_or(-1)
}
