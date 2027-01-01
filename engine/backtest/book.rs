// Replay signals as trades with one position per market and strategy line, intraminute stops, separate costs, and aggregated outcomes.
// Sums are whole numbers of a millionth of a basis point: the order in which threads and coins come does not change one bit of them.
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

const SCOPES: usize = 14; // all markets and six, for all coins; then the same for the 30 busiest
const FIELDS: usize = 9; // trades, won, gross, fees, spread, slippage, funding, last known_ms, trades whose funding is the flat rate
const STEP: usize = 64; // minutes in a block of Steps
const LONGEST: i64 = 14 * DAY;
const EMBARGO: i64 = 15 * DAY;
const GONE: i64 = 2 * DAY;
const WIDEST: f64 = 0.06; // validate at the decision close and cap again at the fill
// Why there is no trade:
const TOO_WIDE: i64 = -1; // the stop, or it or the target is unknown
const NO_PRICE: i64 = -2; // the minute of the entry or the one before it is not there
const NO_VOLUME: i64 = -6; // no turnover known in the last day for assumed costs
const NOT_TRADED: i64 = -3; // nothing in the hour before, so no costs can be told
const DELISTED: i64 = 8; // the coin left the exchange: the perpetual is settled at its last price
const COUNTS: usize = 7; // no volume known (6). // signals without a result (0), refused for the three reasons above (1 to 3), closed by the delisting (4), out later than asked (5)
const LATE: i64 = HOUR; // the minute of an exit is not there: the next open within an hour, else no result

/// What one coin adds to the book. It only goes in when the whole coin went well: engine_book_v1.
#[derive(Default)]
pub struct Delta {
    cells: Vec<(usize, [i64; FIELDS])>, // where: row x scope x bucket
    days: Vec<(usize, u64)>,            // where: row x scope x word
    coins: Vec<(usize, u64)>,           // where: row x scope x part x word
    counts: [i64; COUNTS],
    late: Vec<[i64; 12]>, // row, coin, decision, receipt, scope bits, won, costs, and flat
}

/// Row x scope x bucket x field; row x scope x bits of the days with a trade; row x scope x part of a half-year x bits of the coins with a trade.
#[repr(C)]
pub struct Sweep {
    delta: *mut Delta, // null: no book
    buckets: usize,
    day_words: usize,
    parts: usize,
    coin_words: usize,
    t0: i64,                // a UTC midnight; what follows is per day or minute since then
    bucket_of: *const u16,
    part_of: *const u16,
    market: *const u8,      // per minute 0 to 5, else unknown
    busy: *const u8,        // per hour: this coin is one of the 30 busiest for a decision then
    lo: i64,                // decisions from lo to before hi, inside the arrays above
    hi: i64,
    coin: i64,
    first_row: i64,         // the row of setting 0 with exit 0
    until: *mut i64,        // row x scope: open until; carried from one call to the next. null: only this call
    emit: *const u8,        // per row: 1 the trades that were taken, 2 every signal; null: none
    out: *mut Vec<Out>,
}

unsafe impl Sync for Sweep {}

/// A trade as the trades table wants it. mask: the scopes in which it was taken; may: those it belongs to.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Out {
    row: i64,
    coin: i64,
    decision_ms: i64,
    side: i64,
    entry_ms: i64,
    exit_ms: i64,
    known_ms: i64,
    why: i64, // below 0: no trade; 0 no data to its end, 1 stop gap, 2 stop, 3 trailing stop, 4 target, 5 time, 6 the strategy's own exit, 7 trail at a close, 8 delisted
    mask: i64,
    may: i64,
    flat: i64, // 1: its funding is not known, the desk's flat rate stands in
    late: i64, // 1: the minute it should leave in was not there, it left at the next open
    gross: f64,
    fees: f64,
    spread: f64,
    slippage: f64,
    funding: f64,
    net: f64,
    stop_bps: f64,
    best: f64, // mfe and mae in bps, before costs
    worst: f64,
    expected: f64, // the costs that are known at the decision
    day_usd: f64,
}

#[derive(Clone, Copy)]
struct Outcome {
    why: i64,
    entry: usize,
    exit: usize,
    entry_ms: i64,
    exit_ms: i64,
    known: i64,
    parts: [i64; 5], // gross, fees, spread, slippage, funding in millionths of a bp; net is what is left
    stop_bps: f64,
    level: f64, // the price it left at
    flat: bool,
    late: bool,
}

const fn nothing(why: i64) -> Outcome { Outcome { why, entry: 0, exit: 0, entry_ms: 0, exit_ms: 0, known: 0, parts: [0; 5], stop_bps: 0.0, level: 0.0, flat: false, late: false } }

impl Outcome {
    fn net(&self) -> i64 { self.parts[0] - self.parts[1] - self.parts[2] - self.parts[3] - self.parts[4] }
}

struct Tape<'a> { ts: &'a [i64], o: &'a [f64], h: &'a [f64], l: &'a [f64], c: &'a [f64] }

/// A trade before its costs.
struct Walked { why: i64, held: usize, gross: f64, stop: f64, level: f64 }

/// The minutes in blocks with their highest and lowest price: a block in which nothing can happen is passed over whole.
struct Steps<'a> {
    x: Tape<'a>,
    high: Vec<f64>,
    low: Vec<f64>,
    holes: Vec<usize>, // the first minute after more than a day without any
    delayed: Vec<(usize, i64)>,
    unreadable: &'a [[i64; 2]],
}

impl<'a> Steps<'a> {
    fn new(x: Tape<'a>, job: &Job) -> Self {
        let known = unsafe { part(job.minute_known, if job.minute_known.is_null() { 0 } else { x.ts.len() }) };
        Steps {
            unreadable: unsafe { part(job.candle_holes, job.holes_len) },
            delayed: known.iter().zip(x.ts).enumerate().filter_map(|(i, (&k, &t))| (k > t + M1).then_some((i, k))).collect(),
            high: x.h.chunks_exact(STEP).map(|p| p.iter().copied().fold(f64::NEG_INFINITY, f64::max)).collect(),
            low: x.l.chunks_exact(STEP).map(|p| p.iter().copied().fold(f64::INFINITY, f64::min)).collect(),
            holes: (1..x.ts.len()).filter(|&i| x.ts[i] - x.ts[i - 1] > DAY).collect(),
            x,
        }
    }

    /// The minutes from `entry` on that can be trusted: up to a hole of more than a day.
    fn end(&self, entry: usize) -> usize {
        self.holes.get(self.holes.partition_point(|&h| h <= entry)).copied().unwrap_or(self.x.ts.len())
    }

    fn receipt(&self, first: usize, last: usize, observed: i64) -> i64 {
        let from = self.delayed.partition_point(|&(i, _)| i < first);
        self.delayed[from..].iter().take_while(|&&(i, _)| i <= last).fold(observed, |seen, &(_, k)| seen.max(k))
    }

    fn departed(&self, end: usize, notice: i64) -> bool {
        if end == self.x.ts.len() { return notice != 0; }
        let last = self.x.ts[end - 1];
        self.x.ts[end] - last >= GONE && !self.unreadable.iter().any(|&[start, stop]| start <= last + GONE && stop > last)
    }

    /// replay_trades_v1 for one signal under one rule without older levels, the same numbers, blocks passed over where nothing changes.
    fn trade(&self, rule: &Rule, entry: usize, own_end: i64, long: bool, notice: i64) -> Option<Walked> {
        let (x, bars) = (&self.x, unsafe { rule.bars.view() });
        let (price, entered) = (x.o[entry], x.ts[entry]);
        let end = entered.div_euclid(rule.bar_ms) * rule.bar_ms;
        let from = bars.ts.partition_point(|&t| t < end - (rule.period + 1) * rule.bar_ms);
        let atr = atr_of(&bars, from, bars.ts.partition_point(|&t| t < end), rule.period as usize);
        let reference = x.c[entry - 1];
        let stop = distances(rule, reference, atr)[0];
        let mut d = distances(rule, price, atr);
        if !(stop > 0.0 && stop <= WIDEST * reference) { return None; }
        d[0] = stop.min(WIDEST * price);
        let share = !(rule.by_atr && atr.is_some_and(|atr| atr > 0.0));
        let trail = if share { rule.pct[2] } else { d[2] };
        if ![d[0], d[1], trail, d[3], d[4], rule.hold].iter().all(|v| v.is_finite()) || rule.look > 0 || !rule.milk[0].is_nan() || rule.five { return None; }
        let own_end = if own_end >= 0 { own_end as usize + 1 } else { usize::MAX };
        let last = (entry + HORIZON).min(own_end);
        let (len, hole) = (x.ts.len(), self.end(entry));
        let until = last.min(hole);
        let s = if long { 1.0 } else { -1.0 };
        let tighter = |a: f64, b: f64| if (long && b > a) || (!long && b < a) { b } else { a };
        let required = |best: f64, previous: Option<f64>| {
            let mut stop = if long { price - d[0] } else { price + d[0] };
            let trailing = if long { best >= price + d[1] } else { best <= price - d[1] };
            if trailing {
                let trail = if share { best * trail } else { trail };
                stop = tighter(stop, if long { best - trail } else { best + trail });
            }
            if d[3] > 0.0 && if long { best >= price + d[3] } else { best <= price - d[3] } { stop = tighter(stop, price); }
            (previous.map_or(stop, |previous| tighter(stop, previous)), trailing)
        };
        let step = if until - entry > 1 { x.ts[entry + 1] - x.ts[entry] } else { M1 };
        let target = if long { price + d[4] } else { price - d[4] };
        let breached = |p: f64, level: f64| if long { p <= level } else { p >= level };
        let reaches = |hi: f64, lo: f64| d[4] > 0.0 && if long { hi >= target } else { lo <= target };
        let late = |i: usize, trailing: bool| rule.hold > 0.0 && !(trailing && rule.skip_trailing) && (x.ts[i] + step) as f64 - entered as f64 >= rule.hold;
        let (mut best, mut i, mut why) = (price, entry, 0);
        let (mut level, mut trailing) = required(best, None);
        while i < until {
            if i % STEP == 0 && i + STEP <= until {
                let (hi, lo) = (self.high[i / STEP], self.low[i / STEP]);
                let further = if long { hi > best } else { lo < best };
                if !further && !breached(if long { lo } else { hi }, level) && !reaches(hi, lo) && !late(i + STEP - 1, trailing) { i += STEP; continue; }
            }
            if breached(if long { x.l[i] } else { x.h[i] }, level) {
                why = if breached(x.o[i], level) { 1 } else if trailing { 3 } else { 2 };
                break;
            }
            if reaches(x.h[i], x.l[i]) { why = 4; break; }
            let reached = if long { x.h[i] } else { x.l[i] };
            if (long && reached > best) || (!long && reached < best) {
                best = reached;
                (level, trailing) = required(best, Some(level));
            }
            if late(i, trailing) { why = 5; break; }
            i += 1;
        }
        let at = i.min(until - 1);
        if why == 0 {
            if last == own_end { if until < own_end { return None; } why = 6; }
            else if until == hole && self.departed(until, notice) { why = DELISTED; }
            else if until < len && until == hole { return None; }
        }
        let out = match why { 1 => x.o[at], 2 | 3 => level, _ => x.c[at] };
        let gross = if why == 4 { d[4] / price } else { (out / price - 1.0) * s };
        Some(Walked { why, held: at + 1 - entry, gross, stop, level: if why == 4 { target } else { out } })
    }

    /// (minute, price, why, whether the minute of the exit was missing) with a stop and a target that stay where they are, out at the open of the
    /// minute at end_ms (`why_end` is that reason). None: no data to its end.
    fn fixed(&self, entry: usize, long: bool, stop: f64, target: f64, end_ms: i64, why_end: i64, notice: i64) -> Option<(usize, f64, i64, bool)> {
        let (x, until) = (&self.x, self.end(entry));
        let price = x.o[entry];
        let (level, aim) = if long { (price - stop, price + target) } else { (price + stop, price - target) };
        let mut i = entry;
        while i < until {
            if i % STEP == 0 && i + STEP <= until && x.ts[i + STEP - 1] < end_ms {
                let (hi, lo) = (self.high[i / STEP], self.low[i / STEP]);
                if if long { lo > level && hi < aim } else { hi < level && lo > aim } { i += STEP; continue; }
            }
            if x.ts[i] >= end_ms { return (x.ts[i] - end_ms <= LATE).then(|| (i, x.o[i], why_end, x.ts[i] > end_ms)); }
            if if long { x.o[i] <= level } else { x.o[i] >= level } { return Some((i, x.o[i], 1, false)); }
            if if long { x.l[i] <= level } else { x.h[i] >= level } { return Some((i, level, 2, false)); }
            if if long { x.h[i] >= aim } else { x.l[i] <= aim } { return Some((i, aim, 4, false)); }
            i += 1;
        }
        self.departed(until, notice).then(|| (until - 1, x.c[until - 1], DELISTED, false))
    }
}

/// Times, rates in bps, hours each covers, when each was known.
struct Funding<'a> { ts: &'a [i64], bps: &'a [f64], hours: &'a [f64], known: &'a [i64] }

fn millionths(x: f64) -> i64 { (x * 1e6).round() as i64 }

/// What a trade that entered after minute i costs, and when its result is known. left_ms: the last moment it was held; a payment of that minute was
/// still paid, our order comes after it, as at the entry. The way in costs the larger of the modelled side and the slip that was measured, and so
/// does the way out on a stop: a measured slip runs from the trigger to the fill and has the spread in it already. (fill_sim adds the two up;
/// it stays as it is for the older rounds.)
fn priced(job: &Job, prices: &Prices, ts: &[i64], fund: &Funding, i: usize, left_ms: i64, long: bool, stopped: bool, gross: f64) -> (i64, [i64; 5], bool) {
    let start = ts[i + 1];
    let b = fund.ts.partition_point(|&t| t <= left_ms);
    let paid = paid(&fund.ts[..b], &fund.bps[..b], &fund.hours[..b], long, start, left_ms);
    let funding = paid.unwrap_or(job.flat * (left_ms - start) as f64 / 3_600_000.0 / 8.0);
    let ((half, side), way) = (prices.side(job, i), !long as usize);
    let spread = 2.0 * job.k * half;
    let slippage = side.max(job.real_in[way]) + (if stopped { side.max(job.real_out[way]) } else { side }) - spread;
    let known = if paid.is_none() { left_ms } else {
        let a = fund.ts.partition_point(|&t| t <= start);
        fund.known[a.saturating_sub(1).min(b.saturating_sub(2))..b].iter().copied().fold(left_ms, i64::max)
    };
    (known, [gross * 1e4, 2.0 * job.taker, spread, slippage, funding].map(millionths), paid.is_none())
}

fn volume_refusal(job: &Job, prices: &Prices, i: usize) -> Option<Outcome> {
    let volume = prices.impact_volume(job, i);
    if job.assumed != 0 {
        (!(volume.is_finite() && volume > 0.0)).then(|| nothing(NO_VOLUME))
    } else {
        (!(volume > 0.0)).then(|| nothing(NOT_TRADED))
    }
}

fn outcome(job: &Job, prices: &Prices, steps: &Steps, fund: &Funding, i: usize, long: bool, t: Walked) -> Option<Outcome> {
    let ts = steps.x.ts;
    let exit = i + t.held;
    if t.why == 0 && !(job.delisted != 0 && exit == ts.len() - 1) { return None; }   // still open: not a result
    if let Some(reason) = volume_refusal(job, prices, i) { return Some(reason); }
    let why = if t.why == 0 { DELISTED } else { t.why };
    let left = ts[exit] + if why == DELISTED { M1 } else { 0 };
    let (known, parts, flat) = priced(job, prices, ts, fund, i, left, long, (1..=3).contains(&t.why), t.gross);
    let observed = steps.receipt(exit, exit, observed_exit(job, ts, exit, why, ts[exit] + M1));
    Some(Outcome { why, entry: i + 1, exit, entry_ms: ts[i + 1], exit_ms: observed, known: steps.receipt(i, exit, known.max(observed)), parts,
                   stop_bps: t.stop, level: t.level, flat, late: false })
}

/// One strategy, setting and exit on one coin, in all its scopes.
struct Line<'a> {
    sweep: &'a Sweep,
    row: i64,
    until: [i64; SCOPES],
    kept: *mut i64,
    emit: u8,
    cell: [(usize, [i64; FIELDS]); SCOPES], // the bucket each scope is in, and what it made there so far
    day: [(usize, u64); SCOPES],
}

impl Drop for Line<'_> {
    fn drop(&mut self) {
        for s in 0..SCOPES { self.flush(s); }
        if !self.kept.is_null() { unsafe { slice::from_raw_parts_mut(self.kept, SCOPES) }.copy_from_slice(&self.until); }
    }
}

impl Sweep {
    /// j: the row counted from first_row.
    unsafe fn line(&self, j: i64) -> Line<'_> {
        let kept = if self.until.is_null() { self.until } else { unsafe { self.until.add(j as usize * SCOPES) } };
        let mut until = [0; SCOPES];
        if !kept.is_null() { until.copy_from_slice(unsafe { slice::from_raw_parts(kept, SCOPES) }); }
        let emit = if self.emit.is_null() { 0 } else { unsafe { *self.emit.add((self.first_row + j) as usize) } };
        Line { sweep: self, row: self.first_row + j, until, kept, emit, cell: [(0, [0; FIELDS]); SCOPES], day: [(0, 0); SCOPES] }
    }

    /// The scopes a decision belongs to, as bits.
    fn scopes(&self, ms: i64) -> u32 {
        let since = ms - self.t0;
        let market = unsafe { *self.market.add((since / M1) as usize) };
        let mine = 1 | if market < 6 { 2 << market } else { 0 };
        mine | if unsafe { *self.busy.add((since / HOUR) as usize) } != 0 { mine << 7 } else { 0 }
    }
}

impl Line<'_> {
    /// One more signal that could have been taken went this way (COUNTS).
    fn count(&self, open: (u32, u32), why: i64) {
        let place = match why { DELISTED => 4, 5.. => 5, why => -why as usize };
        if open.1 != 0 && !self.sweep.delta.is_null() { unsafe { (*self.sweep.delta).counts[place] += 1 }; }
    }

    fn flush(&mut self, s: usize) {
        let (Some(delta), sweep, line) = (unsafe { self.sweep.delta.as_mut() }, self.sweep, self.row as usize * SCOPES + s) else { return };
        let ((bucket, sums), (word, bits)) = (std::mem::replace(&mut self.cell[s], (0, [0; FIELDS])), std::mem::replace(&mut self.day[s], (0, 0)));
        if sums[0] > 0 { delta.cells.push((line * sweep.buckets + bucket, sums)); }
        if bits != 0 { delta.days.push((line * sweep.day_words + word, bits)); }
    }

    /// (the scopes this decision belongs to, those with no position open). None: nobody wants it.
    fn open(&self, ms: i64) -> Option<(u32, u32)> {
        if ms < self.sweep.lo || ms >= self.sweep.hi { return None; }
        let may = self.sweep.scopes(ms);
        let (mut free, mut left) = (0, may);
        while left != 0 {
            let s = left.trailing_zeros();
            if self.until[s as usize] <= ms { free |= 1 << s; }
            left &= left - 1;
        }
        (free != 0 || self.emit == 2).then_some((may, free))
    }

    fn take(&mut self, ms: i64, long: bool, stop_bps: f64, (may, free): (u32, u32), got: Option<&Outcome>, steps: &Steps, prices: &Prices, job: &Job, i: usize) {
        // Even when the exit is unresolved, a refusal known at entry cannot become a loss.
        let missing = if job.assumed != 0 && got.is_none() { volume_refusal(job, prices, i) } else { None };
        let got = got.or(missing.as_ref());
        let refused = got.is_some_and(|t| t.why < 0);
        let until = got.map_or(ms + LONGEST, |t| t.exit_ms);
        let sweep = self.sweep;
        match got {
            None => self.count((may, free), 0),
            Some(t) if refused || t.why == DELISTED => self.count((may, free), t.why),
            Some(t) if t.late => self.count((may, free), 5),
            _ => {}
        }
        let mut left = if refused { 0 } else { free };
        let day = ((ms - sweep.t0) / DAY) as usize;
        let deferred = got.filter(|t| t.known >= sweep.t0 + (day as i64 + 1) * DAY + EMBARGO);
        if left != 0 && !sweep.delta.is_null() {
            if let Some(t) = deferred {
                let [gross, fees, spread, slip, fund] = t.parts;
                unsafe { (*sweep.delta).late.push([self.row, sweep.coin, ms, t.known, left as i64,
                          (t.net() > 0) as i64, gross, fees, spread, slip, fund, t.flat as i64]) };
            }
        }
        while left != 0 {
            let s = left.trailing_zeros() as usize;
            left &= left - 1;
            self.until[s] = until;
            let Some(t) = got else { continue };
            if sweep.delta.is_null() || deferred.is_some() { continue; }
            let (bucket, part) = unsafe { (*sweep.bucket_of.add(day) as usize, *sweep.part_of.add(day) as usize) };
            if self.cell[s].0 != bucket || self.day[s].0 != day / 64 { self.flush(s); }
            (self.cell[s].0, self.day[s].0) = (bucket, day / 64);
            if self.cell[s].1[0] == 0 {   // once a bucket is enough: a bucket lies in one part
                let coin = sweep.coin as usize;
                unsafe { (*sweep.delta).coins.push((((self.row as usize * SCOPES + s) * sweep.parts + part) * sweep.coin_words + coin / 64, 1 << (coin % 64))) };
            }
            self.day[s].1 |= 1 << (day % 64);
            let sums = &mut self.cell[s].1;
            sums[0] += 1;
            sums[1] += (t.net() > 0) as i64;
            for (sum, v) in sums[2..7].iter_mut().zip(t.parts) { *sum += v; }
            sums[7] = sums[7].max(t.known);
            sums[8] += t.flat as i64;
        }
        if self.emit == 2 || self.emit == 1 && free != 0 {
            let mut told = tell(ms, long, stop_bps, got, steps, prices, job, i);
            (told.row, told.coin, told.may, told.mask) = (self.row, sweep.coin, may as i64, if refused || got.is_none() { 0 } else { free as i64 });
            unsafe { (*sweep.out).push(told) };
        }
    }
}

/// stop_bps: how far the stop was meant to be, for a signal without a result.
fn tell(ms: i64, long: bool, stop_bps: f64, got: Option<&Outcome>, steps: &Steps, prices: &Prices, job: &Job, i: usize) -> Out {
    let (x, t) = (&steps.x, got.copied().unwrap_or(nothing(0)));
    let (side, way) = (prices.side(job, i).1, !long as usize);
    let part = t.parts.map(|v| v as f64 / 1e6);
    let mut told = Out { row: 0, coin: 0, decision_ms: ms, side: if long { 1 } else { -1 }, entry_ms: t.entry_ms, exit_ms: t.exit_ms, known_ms: t.known,
                         why: if got.is_none() { 0 } else { t.why }, mask: 0, may: 0, flat: t.flat as i64, late: t.late as i64, gross: part[0], fees: part[1], spread: part[2], slippage: part[3],
                         funding: part[4], net: t.net() as f64 / 1e6, stop_bps, best: 0.0, worst: 0.0,
                         expected: 2.0 * job.taker + side.max(job.real_in[way]) + side,
                         day_usd: {
                             let lo = x.ts[..=i].partition_point(|&ts| ts < ms - DAY);
                             let volume = if prices.dollars.is_empty() { &prices.volume } else { &prices.dollars };
                             prices.known_sum(volume, lo, i + 1, ms).0
                         } };
    if t.why > 0 {
        let price = x.o[t.entry];
        // The minute of the exit counts only with the price it left at: what came first inside that minute is not known.
        let (mut hi, mut lo) = (price.max(t.level), price.min(t.level));
        for j in t.entry..t.exit { hi = hi.max(x.h[j]); lo = lo.min(x.l[j]); }
        let (up, down) = ((hi / price - 1.0) * 1e4, (1.0 - lo / price) * 1e4);
        (told.best, told.worst) = if long { (up, -down) } else { (down, -up) };
    }
    told
}

/// The entry in the minute that starts at ms, when the minute before it is there too.
fn entry_at(ts: &[i64], ms: i64) -> Option<usize> {
    let a = ts.partition_point(|&t| t < ms);
    (a > 0 && a < ts.len() && ts[a] == ms && ts[a - 1] == ms - M1).then_some(a)
}

fn observed_exit(job: &Job, ts: &[i64], exit: usize, why: i64, ordinary: i64) -> i64 {
    if why != DELISTED { ordinary }
    else if exit + 1 == ts.len() && job.delisted > 1 { job.delisted }
    else { ts[exit] + GONE }
}

fn enter(job: &Job, prices: &Prices, steps: &Steps, fund: &Funding, a: usize, long: bool, stop: f64, target: f64, end: (i64, i64)) -> Option<Outcome> {
    let (x, price) = (&steps.x, steps.x.o[a]);
    let stop = stop.min(WIDEST * price);
    if let Some(reason) = volume_refusal(job, prices, a - 1) { return Some(reason); }
    let (exit, level, why, late) = steps.fixed(a, long, stop, target, end.0, end.1, job.delisted)?;
    let gross = if why == 4 { target / price } else { (level / price - 1.0) * if long { 1.0 } else { -1.0 } };
    let left = x.ts[exit] + if why == DELISTED { M1 } else { 0 };
    let (known, parts, flat) = priced(job, prices, x.ts, fund, a - 1, left, long, why <= 2, gross);
    let observed = observed_exit(job, x.ts, exit, why, if (5..=7).contains(&why) { x.ts[exit] } else { x.ts[exit] + M1 });
    let free = steps.receipt(exit, exit, observed);
    Some(Outcome { why, entry: a, exit, entry_ms: x.ts[a], exit_ms: free, known: steps.receipt(a - 1, exit, known.max(free)), parts, stop_bps: stop, level, flat, late })
}

unsafe fn funding_of<'a>(job: &Job) -> Funding<'a> {
    let n = job.funding_len;
    unsafe { Funding { ts: part(job.funding_ts, n), bps: part(job.funding_bps, n), hours: part(job.funding_hours, n), known: part(job.funding_known, if job.funding_known.is_null() { 0 } else { n }) } }
}

/// The entries the world found for this coin, as trades. job: its minutes, funding and costs; the settings are not read.
unsafe fn entries(world: &World, coin: usize, job: &Job) -> Option<()> {
    let sweep = unsafe { job.sweep.as_ref()? };
    let (bars, fund) = unsafe { (job.bars.view(), funding_of(job)) };
    let steps = Steps::new(Tape { ts: bars.ts, o: bars.open, h: bars.high, l: bars.low, c: bars.close }, job);
    let prices = Prices::new(bars.high, bars.low, bars.close, unsafe { part(job.vol, bars.ts.len()) },
                             unsafe { part(job.dollars, if job.dollars.is_null() { 0 } else { bars.ts.len() }) }, &steps.delayed, job.assumed != 0);
    let mut known: HashMap<(usize, bool, u64, u64, i64, i64), Option<Outcome>> = HashMap::new();
    let mut line: Option<Line> = None;
    let found = std::mem::take(&mut *world.entries[coin].lock().unwrap());
    let mut closes_of: HashMap<i64, Vec<f64>> = HashMap::new();
    let hourly = world.hourly("C", coin);
    for e in &found {
        if line.as_ref().is_none_or(|l| l.row != e.row) { line = Some(unsafe { sweep.line(e.row - sweep.first_row) }); }
        let line = line.as_mut().unwrap();
        let Some(open) = line.open(e.ms) else { continue };
        let long = e.side > 0;
        let before = bars.ts.partition_point(|&t| t < e.ms);
        let hour = ((e.ms - world.t0) / HOUR) as usize;
        let price = hourly.get(hour - 1).copied().unwrap_or(f64::NAN);
        let valid = e.stop > 0.0 && e.stop <= WIDEST * price && e.target > 0.0 && e.trail > 0.0;
        let stop_bps = if valid { e.stop / price * 1e4 } else { 0.0 };
        let a = entry_at(bars.ts, e.ms).filter(|&a| steps.receipt(a - 1, a - 1, e.ms) <= e.ms);
        if !valid || a.is_none() {
            let why = if valid { NO_PRICE } else { TOO_WIDE };
            if before > 0 {
                line.take(e.ms, long, stop_bps, open, Some(&nothing(why)), &steps, &prices, job, before - 1);
            } else {
                line.count(open, why);
                if line.emit == 2 {
                    let told = Out { row: e.row, coin: sweep.coin, decision_ms: e.ms, side: e.side, why,
                                     may: open.0 as i64, stop_bps, expected: f64::NAN, ..unsafe { std::mem::zeroed() } };
                    unsafe { (*sweep.out).push(told) };
                }
            }
            continue
        }
        let a = a.unwrap();
        let mut end = if e.leave_ms > 0 { (e.leave_ms, 6) } else { (e.until_ms, 5) };
        if e.trail != f64::INFINITY {
            let closes = closes_of.entry(e.size).or_insert_with(|| world.closes(coin, e.size));
            let (step, s, mut best) = (e.size * HOUR, e.side as f64, bars.open[a]);
            let mut k = ((e.ms - world.t0) / step) as usize;   // the bar after the decision's
            while k < closes.len() && world.closes_at(e.size, k) < end.0 {
                if !closes[k].is_nan() {
                    if s * (closes[k] - best) > 0.0 { best = closes[k]; }
                    if s * (best - closes[k]) >= e.trail { end = (world.closes_at(e.size, k), 7); break; }
                }
                k += 1;
            }
        }
        let key = (a, long, e.stop.to_bits(), e.target.to_bits(), end.0, end.1);
        let got = known.entry(key).or_insert_with(|| enter(job, &prices, &steps, &fund, a, long, e.stop, e.target, end));
        line.take(e.ms, long, stop_bps, open, got.as_ref(), &steps, &prices, job, a - 1);
    }
    Some(())
}

/// A moment somebody names. With rules: the desk's own exit; else a stop as a share of the price and a time.
#[repr(C)]
pub struct Moment { ms: i64, side: i64, stop: f64, hold_ms: i64 }

unsafe fn moments(job: &Job, asked: &[Moment], rules: &[Rule], out: &mut [Out]) -> Option<()> {
    let (bars, fund) = unsafe { (job.bars.view(), funding_of(job)) };
    let steps = Steps::new(Tape { ts: bars.ts, o: bars.open, h: bars.high, l: bars.low, c: bars.close }, job);
    let prices = Prices::new(bars.high, bars.low, bars.close, unsafe { part(job.vol, bars.ts.len()) },
                             unsafe { part(job.dollars, if job.dollars.is_null() { 0 } else { bars.ts.len() }) }, &steps.delayed, job.assumed != 0);
    let mut own = Vec::new();   // each rule with its own candles
    for rule in rules {
        let mut rule = unsafe { std::ptr::read(rule) };
        let made = if rule.bar_ms > 0 { grouped(bars.ts, bars.open, bars.high, bars.low, bars.close, rule.bar_ms).0 } else { Vec::new() };
        let ts: Vec<i64> = made.iter().map(|b| b.ts).collect();
        let col: [Vec<f64>; 4] = [|b: &Bar| b.o, |b: &Bar| b.h, |b: &Bar| b.l, |b: &Bar| b.c].map(|get| made.iter().map(get).collect());
        rule.bars = Bars { ts: ts.as_ptr(), open: col[0].as_ptr(), high: col[1].as_ptr(), low: col[2].as_ptr(), close: col[3].as_ptr(), len: ts.len() };
        own.push((rule, ts, col));
    }
    let (plain, five): (Vec<Rule>, Vec<i64>) = (own.iter().map(|r| unsafe { std::ptr::read(&r.0) }).collect(),
        grouped(bars.ts, bars.open, bars.high, bars.low, bars.close, M5).0.iter().map(|b| b.ts).collect());
    // replay_trades_v1 cannot hand a fault back, it would end the program: a rule without the size of its candles never gets there.
    if rules.len() == 1 && rules[0].bar_ms <= 0 || rules.iter().skip(1).any(|r| r.bar_ms <= 0) { return None; }
    let far = unsafe { [std::ptr::read(&job.four), std::ptr::read(&job.day)] };
    for (m, out) in asked.iter().zip(out) {
        let long = m.side > 0;
        let mut stop_bps = if m.stop > 0.0 && m.stop <= WIDEST { m.stop * 1e4 } else { 0.0 };
        let Some(a) = entry_at(bars.ts, m.ms).filter(|&a| steps.receipt(a - 1, a - 1, m.ms) <= m.ms) else {
            *out = Out { decision_ms: m.ms, side: m.side, why: NO_PRICE, stop_bps, ..unsafe { std::mem::zeroed() } };
            continue
        };
        let got = if job.assumed != 0 && volume_refusal(job, &prices, a - 1).is_some() {
            Some(nothing(NO_VOLUME))
        } else if rules.is_empty() {
            if stop_bps > 0.0 {
                enter(job, &prices, &steps, &fund, a, long, m.stop * bars.close[a - 1], f64::INFINITY, (m.ms + m.hold_ms, 5))
            } else { Some(nothing(TOO_WIDE)) }
        } else {
            let signal = Signal { entry: a as i64, end: -1, c5_end: five.partition_point(|&t| t <= bars.ts[a - 1] + M1 - M5) as i64, long: long as i64 };
            let reference = bars.close[a - 1];
            let atr_for = |rule: &Rule| {
                let history = unsafe { rule.bars.view() };
                let k = rule.period as usize;
                if rule.five {
                    let end = (signal.c5_end.max(0) as usize).min(history.ts.len());
                    return atr_of(&history, end.saturating_sub(k + 1), end, k);
                }
                let end = m.ms.div_euclid(rule.bar_ms) * rule.bar_ms;
                let from = history.ts.partition_point(|&ts| ts < end - (rule.period + 1) * rule.bar_ms);
                atr_of(&history, from, history.ts.partition_point(|&ts| ts < end), k)
            };
            let (mut picked, mut atr) = (0, (plain.len() == 1).then(|| atr_for(&plain[0])).flatten());
            for (n, rule) in plain.iter().enumerate().skip(1) {
                if let Some(value) = atr_for(rule).filter(|v| *v > 0.0) {
                    (picked, atr) = (n, Some(value));
                    if rule.atr[0] * value <= reference * plain[0].widest { break; }
                }
            }
            let mut rule = unsafe { std::ptr::read(&plain[picked]) };
            let stop = distances(&rule, reference, atr)[0];
            if !(stop > 0.0 && stop <= WIDEST * reference) {
                Some(nothing(TOO_WIDE))
            } else {
                stop_bps = stop / reference * 1e4;
                rule.cap = (stop / bars.open[a]).min(WIDEST);
                rule.widest = f64::INFINITY;
                rule.pct[0] = rule.cap;
                let mut t = std::mem::MaybeUninit::<Trade>::uninit();
                if !unsafe { replay_trades_v1(&job.bars, far.as_ptr(), &rule, 1, HORIZON, &signal, t.as_mut_ptr(), 1) } { return None; }
                let t = unsafe { t.assume_init() };
                let held = t.held as usize;
                if t.why < 0 { Some(nothing(TOO_WIDE)) } else if a + held > steps.end(a) { None } else {
                    outcome(job, &prices, &steps, &fund, a - 1, long, Walked { why: t.why, held, gross: t.gross, stop,
                        level: bars.open[a] * (1.0 + if long { t.gross } else { -t.gross }) })
                }
            }
        };
        *out = tell(m.ms, long, stop_bps, got.as_ref(), &steps, &prices, job, a - 1);
    }
    Some(())
}

// ---------- what Python calls ----------
fn guarded(run: impl FnOnce() -> Option<()>) -> i64 { panic::catch_unwind(panic::AssertUnwindSafe(run)).ok().flatten().map_or(-1, |_| 0) }

/// # Safety
/// The caller supplies a world and a job as Job and Sweep say, valid for this call; each coin has its own job.
#[no_mangle]
pub unsafe extern "C" fn engine_entries_v1(world: *const World, coin: usize, job: *const Job) -> i64 {
    guarded(|| unsafe { entries(&*world, coin, &*job) })
}

/// # Safety
/// The caller supplies `count` moments, `rule_count` rules and room for `count` rows, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn engine_moments_v1(job: *const Job, asked: *const Moment, rules: *const Rule, rule_count: usize, out: *mut Out, count: usize) -> i64 {
    guarded(|| unsafe { moments(&*job, part(asked, count), part(rules, rule_count), part_mut(out, count)) })
}

#[no_mangle]
pub extern "C" fn engine_rows_new_v1() -> *mut Vec<Out> { Box::into_raw(Box::default()) }

/// Copies the rows to `to` (null: only their number) and answers how many there are.
///
/// # Safety
/// `rows` comes from engine_rows_new_v1 and `to` has room for all of them.
#[no_mangle]
pub unsafe extern "C" fn engine_rows_v1(rows: *const Vec<Out>, to: *mut Out) -> usize {
    let rows = unsafe { &*rows };
    if !to.is_null() { unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), to, rows.len()) }; }
    rows.len()
}

/// # Safety
/// `rows` comes from engine_rows_new_v1 and is not used again.
#[no_mangle]
pub unsafe extern "C" fn engine_rows_free_v1(rows: *mut Vec<Out>) { drop(unsafe { Box::from_raw(rows) }) }

#[no_mangle]
pub extern "C" fn engine_delta_new_v1() -> *mut Delta { Box::into_raw(Box::default()) }

/// Copies the exceptional receipts before the coin's delta is merged.
/// The caller provides a live delta and room for the rows, or null to ask for the count.
#[no_mangle]
pub unsafe extern "C" fn engine_late_v1(delta: *const Delta, out: *mut [i64; 12]) -> usize {
    let late = unsafe { &(*delta).late };
    if !out.is_null() { unsafe { std::ptr::copy_nonoverlapping(late.as_ptr(), out, late.len()) }; }
    late.len()
}

/// Merges a coin's delta and frees it. Null output arrays discard its results.
#[no_mangle]
pub unsafe extern "C" fn engine_book_v1(delta: *mut Delta, cells: *mut i64, days: *mut u64, coins: *mut u64, counts: *mut i64) {
    let delta = unsafe { Box::from_raw(delta) };
    if cells.is_null() { return; }
    let add = |at: *mut i64, v: i64| { unsafe { (*at.cast::<AtomicI64>()).fetch_add(v, Ordering::Relaxed) }; };
    for (cell, sums) in &delta.cells {
        for (f, &v) in sums.iter().enumerate() {
            let at = unsafe { cells.add(cell * FIELDS + f) };
            if f == 7 { unsafe { (*at.cast::<AtomicI64>()).fetch_max(v, Ordering::Relaxed) }; } else { add(at, v); }
        }
    }
    for (to, marks) in [(days, &delta.days), (coins, &delta.coins)] {
        for &(word, bits) in marks { unsafe { (*to.add(word).cast::<AtomicU64>()).fetch_or(bits, Ordering::Relaxed) }; }
    }
    for (k, &v) in delta.counts.iter().enumerate() { add(unsafe { counts.add(k) }, v); }
}

#[no_mangle]
pub extern "C" fn world_new_v1(t0: i64, hours: usize, coins: usize, threads: usize, btc: usize, eth: usize) -> *mut World {
    Box::into_raw(Box::new(World::new(t0, hours, coins, threads, btc, eth)))
}

/// # Safety
/// `world` comes from world_new_v1 and is not used again.
#[no_mangle]
pub unsafe extern "C" fn world_free_v1(world: *mut World) { drop(unsafe { Box::from_raw(world) }) }

unsafe fn text<'a>(at: *const c_char) -> Option<&'a str> {
    if at.is_null() { None } else { unsafe { std::ffi::CStr::from_ptr(at) }.to_str().ok() }
}

/// A column of `rows` coins (1: the same for all) on bars of `size` hours. False: it does not fit.
///
/// # Safety
/// The caller supplies a name and rows x t numbers without an infinite one, which stay where they are as long as the world is used.
#[no_mangle]
pub unsafe extern "C" fn world_column_v1(world: *mut World, name: *const c_char, size: i64, rows: usize, t: usize, values: *const f64) -> bool {
    let world = unsafe { &mut *world };
    let Some(name) = (unsafe { text(name) }) else { return false };
    if ![1, 4, 6, 24].contains(&size) || t != world.bars(size) || rows != 1 && rows != world.coins { return false; }
    if unsafe { part(values, rows * t) }.iter().any(|x| x.is_infinite()) { return false; }
    world.columns.insert((name.to_string(), size), blocks::Given { rows, t, at: values });
    true
}

/// # Safety
/// The caller supplies a first minute and the end of the last hour per coin, and coins x hours marks of the list at each decision.
#[no_mangle]
pub unsafe extern "C" fn world_coins_v1(world: *mut World, first: *const i64, last: *const i64, listed: *const u8, marks: usize) {
    let world = unsafe { &mut *world };
    world.first = unsafe { part(first, world.coins) }.to_vec();
    world.last = unsafe { part(last, world.coins) }.to_vec();
    (world.listed, world.marks) = (unsafe { part(listed, world.coins * marks) }.to_vec(), marks);
}

fn numbers(text: &str) -> Result<Vec<(String, f64)>, String> {
    text.split(';').filter(|x| !x.is_empty()).map(|x| {
        x.split_once('=').and_then(|(name, value)| Some((name.to_string(), value.parse().ok()?))).ok_or(format!("{x} is not a setting"))
    }).collect()
}

unsafe fn answer(got: Result<i64, String>, said: *mut u8, room: usize) -> i64 {
    match got {
        Ok(n) => n,
        Err(why) => {
            let n = why.len().min(room.saturating_sub(1));
            unsafe { std::ptr::copy_nonoverlapping(why.as_ptr(), said, n); *said.add(n) = 0; }
            -1
        }
    }
}

fn careful<T>(run: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    panic::catch_unwind(panic::AssertUnwindSafe(run)).unwrap_or_else(|_| Err("the engine stopped on this rule".into()))
}

/// The numbers of an expression for every coin and bar: how many rows of world.bars(size), or -1 and the reason in `said`.
///
/// # Safety
/// The caller supplies texts, room for coins x bars numbers and `room` bytes for a reason.
#[no_mangle]
pub unsafe extern "C" fn world_value_v1(world: *const World, rule: *const c_char, params: *const c_char, size: i64, out: *mut f64, said: *mut u8, room: usize) -> i64 {
    let got = careful(|| {
        let (world, rule, params) = unsafe { (&*world, text(rule).ok_or("no rule")?, numbers(text(params).unwrap_or(""))?) };
        let m = world.value(&blocks::read(rule, &params)?, size)?;
        unsafe { std::ptr::copy_nonoverlapping(m.v.as_ptr(), out, m.v.len()) };
        Ok(m.rows as i64)
    });
    unsafe { answer(got, said, room) }
}

/// words: long, short, stop, target, trail, leave_long, leave_short, hold, settings as "a=1;b=2"; null: none. only: marks per coin, when: per decision hour; null: every one.
/// Takes a rule into the plan of the world: 0, or -1 and the reason in `said`.
///
/// # Safety
/// The caller supplies nine texts or nulls, a mark per coin and per hour or nulls, and `room` bytes for a reason.
#[no_mangle]
pub unsafe extern "C" fn world_rule_v1(world: *mut World, words: *const *const c_char, size: i64, row: i64, only: *const u8, when: *const u8, lo: i64, hi: i64, said: *mut u8, room: usize) -> i64 {
    let got = careful(|| {
        let world = unsafe { &mut *world };
        let w: Vec<Option<&str>> = unsafe { part(words, 9) }.iter().map(|&at| unsafe { text(at) }).collect();
        let only = if only.is_null() { &[] } else { unsafe { part(only, world.coins) } };
        let when = if when.is_null() { &[] } else { unsafe { part(when, world.hours) } };
        let rule = blocks::Rule { size, sides: [w[0], w[1]], stop: w[2].ok_or("no stop")?, target: w[3], trail: w[4], leave: [w[5], w[6]], hold: w[7].ok_or("no hold")? };
        world.add(&rule, &numbers(w[8].unwrap_or(""))?, row, only, when, lo, hi).map(|()| 0)
    });
    unsafe { answer(got, said, room) }
}

/// Works out what the coins share, after the last rule and before the first coin. 0, or -1 and the reason in `said`.
///
/// # Safety
/// No other call uses the world now; `room` bytes for a reason.
#[no_mangle]
pub unsafe extern "C" fn world_ready_v1(world: *mut World, said: *mut u8, room: usize) -> i64 {
    let got = careful(|| { unsafe { &mut *world }.prepare(); Ok(0) });
    unsafe { answer(got, said, room) }
}

/// to null: works out the entries of a coin and keeps them, for engine_entries_v1 or for a second call; their number, or -1. Else copies them.
///
/// # Safety
/// world_ready_v1 came before, and `to` has room for all of them. Every coin may have its own thread.
#[no_mangle]
pub unsafe extern "C" fn world_entries_v1(world: *const World, coin: usize, to: *mut blocks::Entry) -> i64 {
    let world = unsafe { &*world };
    if to.is_null() {
        let Ok(made) = panic::catch_unwind(panic::AssertUnwindSafe(|| world.fire_coin(coin))) else { return -1 };
        *world.entries[coin].lock().unwrap() = made;
    }
    let found = world.entries[coin].lock().unwrap();
    if !to.is_null() { unsafe { std::ptr::copy_nonoverlapping(found.as_ptr(), to, found.len()) }; }
    found.len() as i64
}

/// Forgets the rules and the entries.
///
/// # Safety
/// No other call uses the world now.
#[no_mangle]
pub unsafe extern "C" fn world_clear_v1(world: *mut World) {
    let world = unsafe { &mut *world };
    world.plan = blocks::Plan::default();
    for e in &world.entries { *e.lock().unwrap() = Vec::new(); }
}

/// The luck check of a threshold (engine_model._luck): how many draws of whole weeks give a best cut of at least `best`, when what every cut really made is taken
/// off again unless it was a clear loss. y: the results in order of their score; week: the week of each; times: per draw how often each week was drawn; cuts: the
/// places that are a threshold. The sums run in the order of the results and of the draws, so any number of threads gives the same answer.
///
/// # Safety
/// The caller supplies arrays of the named sizes, weeks below `weeks` and cuts below `n`, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn luck_v1(y: *const f64, week: *const i64, n: usize, times: *const f64, draws: usize, weeks: usize, cuts: *const i64, m: usize, least: f64, best: f64, spread: f64, threads: usize) -> i64 {
    let (y, week, times, cuts) = unsafe { (part(y, n), part(week, n), part(times, draws * weeks), part(cuts, m)) };
    let sums = |weight: Option<&[f64]>, each: &mut dyn FnMut(usize, f64, f64)| {
        let (mut total, mut count, mut next) = (0.0, 0.0, 0);
        for i in 0..n {
            let w = weight.map_or(1.0, |w| w[week[i] as usize]);
            total += y[i] * w;
            count += w;
            if next < m && cuts[next] as usize == i { each(next, total, count); next += 1; }
        }
    };
    let mut result = -1;
    guarded(|| {
        let mut made = vec![0.0; m];
        sums(None, &mut |c, total, _| made[c] = total);
        let (mut square, mut some, made) = (vec![0.0; m], vec![vec![0.0; m]; threads], made);
        let all: Vec<&[f64]> = times.chunks_exact(weeks).collect();
        for draws in all.chunks(threads) {
            std::thread::scope(|s| for (weight, out) in draws.iter().zip(&mut some) {
                let made = &made;
                s.spawn(move || sums(Some(weight), &mut |c, total, _| { let off = total - made[c]; out[c] = off * off; }));
            });
            for out in &some[..draws.len()] { for (a, b) in square.iter_mut().zip(out) { *a += b; } }
        }
        let centre: Vec<f64> = made.iter().zip(&square).map(|(&made, square)| if made < -(square / draws as f64 * spread).sqrt() { 0.0 } else { made }).collect();
        let hits: usize = std::thread::scope(|s| {
            let work: Vec<_> = (0..threads).map(|t| { let (all, centre) = (&all, &centre); s.spawn(move || all.iter().skip(t).step_by(threads).filter(|weight| {
                let mut most = f64::NEG_INFINITY;
                sums(Some(weight), &mut |c, total, count| if count >= least { most = most.max(total - centre[c]); });
                most >= best
            }).count()) }).collect();
            work.into_iter().map(|w| w.join().unwrap()).sum()
        });
        result = hits as i64;
        Some(())
    });
    result
}

/// Which signals an account with at most `most` positions, `one_way` in one direction and one a coin takes (qualify.full_book). The arrays stand in the order in
/// which the account sees them; a signal without a result keeps its place for the longest hold.
///
/// # Safety
/// The caller supplies arrays of `n`, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn full_book_v1(ms: *const i64, coin: *const i64, side: *const i64, why: *const i64, until: *const i64, taken: *mut bool, n: usize, most: usize, one_way: usize) {
    let (ms, coin, side, why, until, taken) = unsafe { (part(ms, n), part(coin, n), part(side, n), part(why, n), part(until, n), part_mut(taken, n)) };
    let mut account = Account { open: Vec::with_capacity(most), most, one_way };
    for i in 0..n { taken[i] = account.takes(ms[i], coin[i], side[i], why[i], until[i]); }
}

struct Account { open: Vec<(i64, i64, i64)>, most: usize, one_way: usize }

impl Account {
    fn takes(&mut self, ms: i64, coin: i64, side: i64, why: i64, until: i64) -> bool {
        self.open.retain(|p| p.0 > ms);
        if why < 0 || self.open.len() >= self.most || self.open.iter().filter(|p| p.2 == side).count() >= self.one_way || self.open.iter().any(|p| p.1 == coin) { return false; }
        self.open.push((if why > 0 { until } else { ms + LONGEST }, coin, side));
        why > 0
    }
}

/// One signal as qualify.MEASURE keeps it.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct Fire { row: i32, coin: i32, ms: i64, exit_ms: i64, known_ms: i64, side: i8, why: i8, mask: u16, may: u16, entry_ms: i64, funding: f64, net: f64, day_usd: f64, stop_bps: f64, spread: f64, slippage: f64 }

impl Fire {
    /// As a sweep that ended at the border tells it, so that it keeps its place in the account. A payment that came in later is not there yet: the desk's flat rate a
    /// 8 hours stands in, as in priced. What had not closed yet is still open.
    fn stood(mut self, border: i64, own: bool, flat: f64) -> Fire {
        if self.known_ms < border { return self; }
        let millionth = |x: f64| (x * 1e6).round_ties_even() / 1e6;
        let ahead = if self.why as i64 == DELISTED { GONE - M1 } else if !own && self.why >= 5 { 0 } else { M1 }; // from the last moment it was held to its exit_ms: enter and outcome
        let paid = flat * (self.exit_ms - ahead - self.entry_ms) as f64 / HOUR as f64 / 8.0;
        self.net = millionth(self.net + self.funding - millionth(paid));
        if self.exit_ms >= border { self.why = 0; }
        self
    }
}

/// These signals as a sweep that ended at the border tells them, in their own place.
///
/// # Safety
/// The caller supplies `n` signals of its own, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn stood_v1(fires: *mut Fire, n: usize, border: i64, own: i64, flat: f64) {
    for i in 0..n { unsafe { let at = fires.add(i); at.write_unaligned(at.read_unaligned().stood(border, own != 0, flat)); } }
}

/// The order in which an account sees these signals: by hour, a full book takes the most traded coin first, an unknown volume last, then by coin. What is equal keeps its place.
///
/// # Safety
/// The caller supplies `n` signals and room for `n` places, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn served_v1(fires: *const Fire, n: usize, order: *mut i64) {
    let last = |x: f64| if x.is_nan() { u64::MAX } else { let bits = (0.0 - x).to_bits(); if bits >> 63 == 1 { !bits } else { bits | 1 << 63 } }; // as a whole number that rises when the volume falls
    let mut all: Vec<(i64, u64, i32, u32)> = (0..n).map(|i| { let f = unsafe { fires.add(i).read_unaligned() }; (f.ms, last(f.day_usd), f.coin, i as u32) }).collect();
    all.sort_unstable();
    for (to, one) in unsafe { part_mut(order, n) }.iter_mut().zip(&all) { *to = one.3 as i64; }
}

/// A fold of a line: the signals of the row it trades there, coin after coin, the order in which an account sees them (their hours ascending), and from when to when they count.
#[repr(C)]
pub struct Fold { fires: *const Fire, order: *const i64, n: usize, lo: i64, hi: i64, own: i64 }

/// What qualify.Judge.measure asks of a line.
#[repr(C)]
pub struct Measured { trades: i64, days: i64, coins: i64, taken: i64, replay_mean: f64, without_best_coin: f64 }

/// The sum of numpy for numbers next to each other: the same additions in the same order, so the same last digit.
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 { return a.iter().fold(-0.0, |sum, x| sum + x); }
    if n > 128 {
        let half = n / 2 - n / 2 % 8;
        return pairwise(&a[..half]) + pairwise(&a[half..]);
    }
    let (eights, rest) = a.split_at(n - n % 8);
    let mut r = [-0.0; 8];
    for part in eights.chunks_exact(8) { for (sum, x) in r.iter_mut().zip(part) { *sum += x; } }
    rest.iter().fold(((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])), |sum, x| sum + x)
}

/// The numbers of a line that need its single trades: its days and coins, what is left without its best coin, and the mean of what a full account takes of it. scopes:
/// the bits whose trades are its own. The folds follow each other; what is open stays open. 0, or -1: a coin or an order that can not be.
///
/// # Safety
/// The caller supplies `count` folds with arrays of their `n`, and room for the answer, valid for this call.
#[no_mangle]
pub unsafe extern "C" fn measure_v1(folds: *const Fold, count: usize, scopes: i64, border: i64, flat: f64, most: usize, one_way: usize, out: *mut Measured) -> i64 {
    guarded(|| {
        let mut account = Account { open: Vec::with_capacity(most), most, one_way };
        let (mut sum, mut some, mut took) = (-0.0, Vec::with_capacity(8192), Vec::new());
        let (mut trades, mut days, mut coins): (i64, Vec<i64>, Vec<Option<f64>>) = (0, Vec::new(), Vec::new());
        for f in unsafe { part(folds, count) } {
            let order = unsafe { part(f.order, f.n) };
            let read = |i: usize| unsafe { f.fires.add(i).read_unaligned() };
            let whole = |fire: Fire| fire.stood(border, f.own != 0, flat);
            if order.iter().any(|&i| i < 0 || i as usize >= f.n) { return None; }
            let (mut told, mut here) = (Vec::new(), Vec::new());
            for &i in &order[order.partition_point(|&i| read(i as usize).ms < f.lo)..] {
                let fire = read(i as usize);
                if fire.ms >= f.hi { break; }
                if fire.may as i64 & scopes == 0 { continue; }
                let fire = whole(fire);
                if fire.mask as i64 & scopes != 0 && fire.why > 0 { told.push((i, fire.ms, fire.coin, fire.net)); }
                if account.takes(fire.ms, fire.coin as i64, fire.side as i64, fire.why as i64, fire.exit_ms) { here.push((i, fire.net)); }
            }
            told.sort_unstable_by_key(|one| one.0);      // the sums are added up in the order of the row
            for (_, ms, coin, net) in told {
                trades += 1;
                let (day, coin) = (ms.div_euclid(DAY), usize::try_from(coin).ok()?);
                if days.last() != Some(&day) { days.push(day); }
                if coin >= coins.len() { coins.resize(coin + 1, None); }
                coins[coin] = Some(coins[coin].unwrap_or(0.0) + net);
                some.push(net);
                if some.len() == 8192 { sum += pairwise(&some); some.clear(); }   // numpy adds up a column that lies between others in pieces of this size
            }
            here.sort_unstable_by_key(|&(i, _)| i);
            took.extend(here.iter().map(|&(_, net)| net));
        }
        if !some.is_empty() { sum += pairwise(&some); }
        days.sort_unstable();
        days.dedup();
        let best = coins.iter().map(|c| c.unwrap_or(0.0)).reduce(|a, b| if a.is_nan() || a >= b { a } else { b });
        unsafe { *out = Measured { trades, days: days.len() as i64, coins: coins.iter().flatten().count() as i64, taken: took.len() as i64,
                                   replay_mean: pairwise(&took) / took.len() as f64, without_best_coin: best.map_or(f64::NAN, |best| sum - best) }; }
        Some(())
    })
}
