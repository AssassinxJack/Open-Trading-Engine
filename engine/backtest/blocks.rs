// Evaluate strategy rules across markets and bars in one native call. The same rule evaluator is used by the backtest and Demo trading.
// All rules together are one web of values: what two rules share is worked out once. It is worked out coin by coin, on short rows that stay near.
// Every block looks at a fixed number of bars and sums each window from its own start: the answer never depends on older history.
use std::{collections::HashMap, fmt, rc::Rc, sync::atomic::{AtomicUsize, Ordering}, sync::Mutex};

pub const HOUR: i64 = 3_600_000;
const DAY: i64 = 24 * HOUR;
const NAN: f64 = f64::NAN;
const LISTED_LEAST: usize = 30; // rank, breadth
const TOGETHER: usize = 256; // bars that rank and breadth gather at once

#[derive(Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Text(String),
    Name(String),
    Call(String, Vec<Expr>),
    Not(Box<Expr>),
    Minus(Box<Expr>),
    Two(&'static str, Box<Expr>, Box<Expr>),
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Expr::Num(x) => write!(f, "{x}"),
            Expr::Text(x) => write!(f, "'{x}'"),
            Expr::Name(x) => write!(f, "{x}"),
            Expr::Call(name, args) => {
                write!(f, "{name}(")?;
                for (i, a) in args.iter().enumerate() { write!(f, "{}{a}", if i > 0 { "," } else { "" })?; }
                write!(f, ")")
            }
            Expr::Not(a) => write!(f, "(not {a})"),
            Expr::Minus(a) => write!(f, "(-{a})"),
            Expr::Two(op, a, b) => write!(f, "({a} {op} {b})"),
        }
    }
}

// ---------- reading ----------
struct Reader<'a> {
    words: Vec<&'a str>,
    at: usize,
    params: &'a [(String, f64)],
}

fn words(text: &str) -> Result<Vec<&str>, String> {
    let (b, mut i, mut out) = (text.as_bytes(), 0, Vec::new());
    while i < b.len() {
        let from = i;
        match b[i] {
            c if c.is_ascii_whitespace() => { i += 1; continue; }
            c if c.is_ascii_digit() || c == b'.' => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || (b[i] == b'-' && b[i - 1] == b'e')) { i += 1; }
            }
            c if c.is_ascii_alphabetic() || c == b'_' => while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; },
            q @ (b'\'' | b'"') => {
                i += 1;
                while i < b.len() && b[i] != q { i += 1; }
                if i == b.len() { return Err("a text without an end".into()); }
                i += 1;
            }
            b'<' | b'>' | b'=' if b.get(i + 1) == Some(&b'=') => i += 2,
            b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'(' | b')' | b',' => i += 1,
            _ => return Err(format!("{text} holds a sign that is not part of the language")),
        }
        out.push(&text[from..i]);
    }
    Ok(out)
}

pub fn read(text: &str, params: &[(String, f64)]) -> Result<Expr, String> {
    let mut r = Reader { words: words(text)?, at: 0, params };
    let got = r.either()?;
    if r.at < r.words.len() { return Err(format!("{:?} was not expected in {text}", r.words[r.at])); }
    Ok(got)
}

impl Reader<'_> {
    fn next_is(&self, w: &str) -> bool { self.words.get(self.at) == Some(&w) }

    fn take(&mut self, w: &str) -> bool {
        let yes = self.next_is(w);
        self.at += yes as usize;
        yes
    }

    fn either(&mut self) -> Result<Expr, String> {
        let mut a = self.both()?;
        while self.take("or") { a = Expr::Two("or", a.into(), self.both()?.into()); }
        Ok(a)
    }

    fn both(&mut self) -> Result<Expr, String> {
        let mut a = self.denied()?;
        while self.take("and") { a = Expr::Two("and", a.into(), self.denied()?.into()); }
        Ok(a)
    }

    fn denied(&mut self) -> Result<Expr, String> {
        if self.take("not") { Ok(Expr::Not(self.denied()?.into())) } else { self.compared() }
    }

    fn compared(&mut self) -> Result<Expr, String> {
        const SIGNS: [&str; 5] = ["<=", ">=", "==", "<", ">"];
        let a = self.sum()?;
        for op in SIGNS {
            if self.take(op) {
                let b = self.sum()?;
                if SIGNS.iter().any(|op| self.next_is(op)) { return Err("two comparisons in a row".into()); }
                return Ok(Expr::Two(op, a.into(), b.into()));
            }
        }
        Ok(a)
    }

    fn sum(&mut self) -> Result<Expr, String> {
        let mut a = self.product()?;
        loop {
            let op = if self.take("+") { "+" } else if self.take("-") { "-" } else { return Ok(a) };
            a = fold(op, a, self.product()?);
        }
    }

    fn product(&mut self) -> Result<Expr, String> {
        let mut a = self.single()?;
        loop {
            let op = if self.take("*") { "*" } else if self.take("/") { "/" } else { return Ok(a) };
            a = fold(op, a, self.single()?);
        }
    }

    fn single(&mut self) -> Result<Expr, String> {
        if self.take("-") {
            return Ok(match self.single()? { Expr::Num(x) => Expr::Num(-x), a => Expr::Minus(a.into()) });
        }
        let Some(&w) = self.words.get(self.at) else { return Err("the rule stops too early".into()) };
        self.at += 1;
        let first = w.as_bytes()[0];
        if w == "(" {
            let a = self.either()?;
            return if self.take(")") { Ok(a) } else { Err("a ) is missing".into()) };
        }
        if first.is_ascii_digit() || first == b'.' { return w.parse().map(Expr::Num).map_err(|_| format!("{w} is not a number")); }
        if first == b'\'' || first == b'"' { return Ok(Expr::Text(w[1..w.len() - 1].into())); }
        if !(first.is_ascii_alphabetic() || first == b'_') || ["and", "or", "not"].contains(&w) { return Err(format!("{w:?} was not expected")); }
        if self.take("(") {
            let mut args = Vec::new();
            while !self.take(")") {
                if !args.is_empty() && !self.take(",") { return Err(format!("a comma or ) is missing in {w}(...)")); }
                args.push(self.either()?);
            }
            return Ok(Expr::Call(w.into(), args));
        }
        Ok(self.params.iter().find(|p| p.0 == w).map_or_else(|| Expr::Name(w.into()), |p| Expr::Num(p.1)))
    }
}

fn sure(x: f64) -> f64 { if x.is_finite() { x } else { NAN } }

fn arithmetic(op: &str, a: f64, b: f64) -> f64 {
    sure(match op { "+" => a + b, "-" => a - b, "*" => a * b, _ => a / b })
}

fn fold(op: &'static str, a: Expr, b: Expr) -> Expr {
    match (&a, &b) {
        (Expr::Num(x), Expr::Num(y)) => Expr::Num(arithmetic(op, *x, *y)),
        _ => Expr::Two(op, a.into(), b.into()),
    }
}

// ---------- values ----------
/// One row a coin, or one row for all coins; a row holds one number a bar.
pub struct Mat {
    pub rows: usize,
    pub t: usize,
    pub v: Vec<f64>,
}

impl Mat {
    pub fn row(&self, i: usize) -> &[f64] {
        let i = if self.rows == 1 { 0 } else { i };
        &self.v[i * self.t..(i + 1) * self.t]
    }
}

/// A column as the caller holds it, not copied: rows x t numbers, finite or NaN.
pub struct Given { pub rows: usize, pub t: usize, pub at: *const f64 }

unsafe impl Sync for Given {} // only read, and the caller keeps it as long as the world
unsafe impl Send for Given {}

impl Given {
    fn row(&self, i: usize) -> &[f64] {
        let i = if self.rows == 1 { 0 } else { i };
        assert!(i < self.rows);
        if self.t == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.at.add(i * self.t), self.t) } }
    }
}

pub struct World {
    pub t0: i64, // a UTC midnight
    pub hours: usize,
    pub coins: usize,
    pub threads: usize,
    pub btc: usize, // the number of coins: not there
    pub eth: usize,
    pub first: Vec<i64>, // first minute of the contract
    pub last: Vec<i64>,  // its last one; the largest number: it still trades
    pub listed: Vec<u8>, // coin x hour: on the list of the busiest for a decision that many hours after t0
    pub marks: usize, // hours of it
    pub columns: HashMap<(String, i64), Given>, // hourly ones, or given at another size
    pub plan: Plan,
    pub entries: Vec<Mutex<Vec<Entry>>>, // per coin, from fire_coin until they are traded
}

const EACH: usize = usize::MAX; // the coin itself; else the number of the coin that of() names
const COLUMNS: [&str; 12] = ["O", "H", "L", "C", "V", "Q", "PREM", "OI", "CROWD", "TOP", "LIQL", "LIQS"];

/// One value of the language. The same value, asked by many rules, is one node; its parts stand before it.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Node {
    op: String,
    args: Vec<usize>,
    n: usize,
    m: usize,
    x: u64, // the bits of a number
    size: i64,
    of: usize,
    wide: bool, // the same for every coin
}

/// All rules of a run as one web of values, so that nothing is worked out twice.
#[derive(Default)]
pub struct Plan {
    nodes: Vec<Node>,
    at: HashMap<Node, usize>,
    rules: Vec<Ready>,
    shared: Vec<Option<Vec<f64>>>,  // the wide nodes
    ranks: HashMap<usize, (Vec<usize>, Vec<u8>)>, // the row of each coin (none: never on the list); row x bar: place and number of coins, 0 coins: unknown
    done_after: Vec<Vec<usize>>,    // per rule the nodes no later rule asks
}

struct Ready {
    row: i64,
    size: i64,
    only: Vec<u8>,
    when: Vec<u8>,
    lo: i64,
    hi: i64,
    hold: i64,
    sides: [Option<(usize, Exits)>; 2],
}

struct Exits {
    stop: usize,
    target: Option<usize>,
    trail: Option<usize>,
    leave: Option<usize>,
}

/// What one coin has worked out so far.
struct Memo {
    values: Vec<Option<Rc<Vec<f64>>>>,
    spare: Vec<Vec<f64>>,
}

impl Memo {
    fn new(nodes: usize) -> Self { Memo { values: vec![None; nodes], spare: Vec::new() } }

    /// t numbers to write over.
    fn room(&mut self, t: usize) -> Vec<f64> {
        match self.spare.iter().rposition(|v| v.len() == t) {
            Some(i) => self.spare.swap_remove(i),
            None => vec![0.0; t],
        }
    }

    fn drop(&mut self, id: usize) {
        if let Some(v) = self.values[id].take().and_then(|v| Rc::try_unwrap(v).ok()) { self.spare.push(v); }
    }
}

/// The sum in eight lanes from the start of the window: the same window gives the same bits everywhere.
fn total(x: &[f64]) -> f64 { lanes(x, |x| x) }

fn squares(x: &[f64], mean: f64) -> f64 { lanes(x, |x| (x - mean) * (x - mean)) }

#[inline(always)]
fn lanes(x: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    let (mut lanes, whole) = ([0.0f64; 8], x.chunks_exact(8));
    let rest = whole.remainder();
    for part in whole { for j in 0..8 { lanes[j] += f(part[j]); } }
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for &v in rest { sum += f(v); }
    sum
}

/// (year, month 1 to 12) of a day number since 1970.
fn civil(days: i64) -> (i64, i64) {
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mp = (5 * (doe - (365 * yoe + yoe / 4 - yoe / 100)) + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + (m <= 2) as i64, m)
}

fn day_number(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let (era, yoe) = (y.div_euclid(400), y.rem_euclid(400));
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// The same moment on New York's clock.
fn new_york(ms: i64) -> i64 {
    let y = civil(ms.div_euclid(DAY)).0;
    let sunday = |m: i64, nth: i64| {
        let first = day_number(y, m, 1);
        first + (6 - (first + 3).rem_euclid(7)).rem_euclid(7) + 7 * (nth - 1)
    };
    let summer = ms >= sunday(3, 2) * DAY + 7 * HOUR && ms < sunday(11, 1) * DAY + 6 * HOUR;
    ms - if summer { 4 } else { 5 } * HOUR
}

fn truth(x: f64) -> Option<bool> { if x.is_nan() { None } else { Some(x != 0.0) } }

fn said(x: Option<bool>) -> f64 { x.map_or(NAN, |x| x as u8 as f64) }

/// The highest (s = 1) or lowest (s = -1) of the n values before each bar, and where it stood; the newest of equal ones.
fn extreme(x: &[f64], n: usize, s: f64, out: &mut [f64], mut places: Option<&mut Vec<usize>>) {
    let (mut q, mut head, mut known) = (Vec::<usize>::with_capacity(x.len()), 0, 0usize);
    if let Some(places) = &mut places { places.resize(x.len(), 0); }
    for i in 0..x.len() {
        out[i] = NAN;
        if i >= n {
            while head < q.len() && q[head] + n < i { head += 1; }
            if known == n {
                out[i] = x[q[head]];
                if let Some(places) = &mut places { places[i] = q[head]; }
            }
            if !x[i - n].is_nan() { known -= 1; }
        }
        if !x[i].is_nan() {
            known += 1;
            while q.len() > head && s * x[*q.last().unwrap()] <= s * x[i] { q.pop(); }
            q.push(i);
        }
    }
}

/// f of the last n values, this one included, where this one is known. f of an unknown one must be unknown.
fn last(x: &[f64], n: usize, out: &mut [f64], f: impl Fn(&[f64]) -> f64) {
    for k in 0..x.len() {
        out[k] = if k + 1 < n || x[k].is_nan() { NAN } else { sure(f(&x[k + 1 - n..=k])) };
    }
}

/// f(this one, the n values before it, how many of them are known), where enough are.
fn past(x: &[f64], n: usize, out: &mut [f64], mut f: impl FnMut(f64, &[f64], usize) -> f64) {
    let (least, mut known) = (if n < 10 { n } else { 10.max(n.div_ceil(2)) }, 0);
    for k in 0..x.len() {
        out[k] = if x[k].is_nan() || known < least { NAN } else { f(x[k], &x[k.saturating_sub(n)..k], known) };
        if k >= n && !x[k - n].is_nan() { known -= 1; }
        if !x[k].is_nan() { known += 1; }
    }
}

fn rsi(w: &[f64], n: usize) -> f64 {
    let (mut up, mut down, m) = (0.0f64, 0.0f64, n as f64);
    for i in 1..w.len() {
        let moved = w[i] - w[i - 1];
        if moved.is_nan() { return NAN; }
        let (a, b) = (moved.max(0.0), (-moved).max(0.0));
        if i <= n {
            (up, down) = (up + a, down + b);
            if i == n { (up, down) = (up / m, down / m); }
        } else {
            (up, down) = ((up * (m - 1.0) + a) / m, (down * (m - 1.0) + b) / m);
        }
    }
    if down != 0.0 { 100.0 - 100.0 / (1.0 + up / down) } else if up != 0.0 { 100.0 } else { 50.0 }
}

/// A moment at which a rule fires. leave_ms: the first later close at which its leave condition is true, 0: none within the hold.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Entry {
    pub row: i64,
    pub ms: i64, // decision
    pub side: i64,
    pub size: i64, // hours of the rule's bars, for the trail
    pub stop: f64,
    pub target: f64, // infinite: none
    pub trail: f64,  // infinite: none
    pub leave_ms: i64,
    pub until_ms: i64,
}

pub struct Rule<'a> {
    pub size: i64,
    pub sides: [Option<&'a str>; 2], // long, short
    pub stop: &'a str,
    pub target: Option<&'a str>,
    pub trail: Option<&'a str>,
    pub leave: [Option<&'a str>; 2],
    pub hold: &'a str,
}

// ---------- the web of values ----------
impl Plan {
    fn node(&mut self, node: Node) -> usize {
        if let Some(&id) = self.at.get(&node) { return id; }
        self.nodes.push(node.clone());
        self.at.insert(node, self.nodes.len() - 1);
        self.nodes.len() - 1
    }

    /// A node that is wide when all its parts are.
    fn made(&mut self, op: &str, args: Vec<usize>, n: usize, m: usize, size: i64, of: usize) -> usize {
        let wide = args.iter().all(|&a| self.nodes[a].wide);
        self.node(Node { op: op.into(), args, n, m, x: 0, size, of: if wide { of } else { EACH }, wide })
    }

    fn column(&mut self, world: &World, name: &str, size: i64, of: usize) -> Result<usize, String> {
        let from = [size, 1, 4, 6].into_iter().find(|&s| s <= size && size % s == 0 && world.columns.contains_key(&(name.to_string(), s)))
            .ok_or(format!("{name} is not known here on bars of {size}h"))?;
        let one = world.columns[&(name.to_string(), from)].rows == 1;
        Ok(self.node(Node { op: format!("column {name}"), args: vec![], n: from as usize, m: 0, x: 0, size, of: if one { EACH } else { of }, wide: one || of != EACH }))
    }

    /// The node of an expression. of: the coin that of() names; crowd: rank and breadth may stand here.
    fn read(&mut self, world: &World, e: &Expr, size: i64, of: usize, crowd: bool) -> Result<usize, String> {
        let plain = |op: &str, x: u64, of: usize, wide: bool| Node { op: op.into(), args: vec![], n: 0, m: 0, x, size, of, wide };
        Ok(match e {
            Expr::Num(x) => self.node(plain("number", x.to_bits(), EACH, true)),
            Expr::Text(x) => return Err(format!("'{x}' stands alone")),
            Expr::Name(name) if COLUMNS.contains(&name.as_str()) => self.column(world, name, size, of)?,
            Expr::Name(name) => match name.as_str() {
                "HOUR" | "WDAY" | "NYHOUR" | "NYWDAY" | "LEFT" => self.node(plain(name, 0, EACH, true)),
                "AGE" => self.node(plain("AGE", 0, of, of != EACH)),
                "DATR" => self.read(world, &read("bar('1d', atr(14))", &[])?, size, of, crowd)?,
                _ => return Err(format!("{name} is not a name of the language or a setting")),
            },
            Expr::Not(a) => {
                let a = self.read(world, a, size, of, crowd)?;
                self.made("not", vec![a], 0, 0, size, of)
            }
            Expr::Minus(a) => {
                let a = self.read(world, a, size, of, crowd)?;
                self.made("minus", vec![a], 0, 0, size, of)
            }
            Expr::Two(op, a, b) => {
                let args = vec![self.read(world, a, size, of, crowd)?, self.read(world, b, size, of, crowd)?];
                self.made(op, args, 0, 0, size, of)
            }
            Expr::Call(name, args) => self.block(world, name, args, size, of, crowd)?,
        })
    }

    fn block(&mut self, world: &World, name: &str, args: &[Expr], size: i64, of: usize, crowd: bool) -> Result<usize, String> {
        let whole = |i: usize, least: usize| match &args[i] {
            Expr::Num(x) if x.fract() == 0.0 && *x >= least as f64 && *x < 1e6 => Ok(*x as usize),
            other => Err(format!("{other} in {name} must be a whole number of {least} or more")),
        };
        let wanted = match name {
            "min" | "max" => args.len().max(1),
            "resid" => args.len().clamp(1, 2),
            "abs" | "ln" | "sqrt" | "atr" | "flow" | "fund" | "F" | "rank" | "breadth" => 1,
            "at_high" | "at_low" => 3,
            _ => 2,
        };
        if args.len() != wanted { return Err(format!("{name} takes {wanted} arguments, not {}", args.len())); }
        let (mut n, mut m, mut parts) = (0, 0, Vec::new());
        match name {
            "abs" | "ln" | "sqrt" => parts.push(self.read(world, &args[0], size, of, crowd)?),
            "min" | "max" => {
                let mut got = self.read(world, &args[0], size, of, crowd)?;
                for other in &args[1..] {
                    let other = self.read(world, other, size, of, crowd)?;
                    got = self.made(name, vec![got, other], 0, 0, size, of);
                }
                return Ok(got);
            }
            "ago" | "chg" | "highest" | "lowest" | "mean" | "sd" | "ema" | "rsi" | "slope" | "z" | "pctl" | "count" => {
                n = whole(1, match name { "ago" => 0, "slope" => 2, _ => 1 })?;
                parts.push(self.read(world, &args[0], size, of, crowd)?);
            }
            "at_high" | "at_low" | "on" => {
                if name != "on" { n = whole(2, 1)?; }
                for a in &args[..2] { parts.push(self.read(world, a, size, of, crowd)?); }
            }
            "atr" => {
                n = whole(0, 1)?;
                for c in ["H", "L", "C"] { parts.push(self.column(world, c, size, of)?); }
            }
            "flow" => {
                n = whole(0, 1)?;
                for c in ["V", "BOUGHT"] { parts.push(self.column(world, c, size, of)?); }
            }
            "fund" => {
                n = whole(0, 0)?;
                if n == 0 { return self.column(world, "PAID0", size, of); }
                for c in ["PAID", "COVERED"] { parts.push(self.column(world, c, size, of)?); }
            }
            "resid" => {
                (n, m) = (whole(0, 1)?, if args.len() == 2 { whole(1, 2)? } else { 60 });
                if world.btc >= world.coins { return Err("resid needs BTC".into()); }
                for coin in [of, world.btc] { parts.push(self.column(world, "C", size, coin)?); }
            }
            "F" => {
                let Expr::Text(column) = &args[0] else { return Err("F needs a name in quotes".into()) };
                return self.column(world, &format!("F:{column}"), size, of);
            }
            "of" => {
                let coin = match &args[0] { Expr::Text(x) if x == "BTC" => world.btc, Expr::Text(x) if x == "ETH" => world.eth, _ => return Err("of knows 'BTC' and 'ETH'".into()) };
                if of != EACH { return Err("of may not stand inside of".into()); }
                if coin >= world.coins { return Err("that coin is not here".into()); }
                return self.read(world, &args[1], size, coin, false);
            }
            "bar" => {
                n = match &args[0] { Expr::Text(x) if x == "1d" => 24, Expr::Text(x) if x == "4h" => 4, _ => return Err("bar knows '1d' and '4h'".into()) };
                if n as i64 % size != 0 { return Err(format!("bars of {n}h do not fit bars of {size}h")); }
                parts.push(self.read(world, &args[1], n as i64, of, false)?);
            }
            "rank" | "breadth" => {
                if !crowd { return Err(format!("{name} may not stand inside rank, breadth, of or bar")); }
                parts.push(self.read(world, &args[0], size, of, false)?);
                return Ok(self.node(Node { op: name.into(), args: parts, n, m, x: 0, size, of: EACH, wide: name == "breadth" }));
            }
            _ => return Err(format!("{name}(...) is not a block of the language")),
        }
        Ok(self.made(name, parts, n, m, size, of))
    }

    /// The nodes a coin works out for these roots: not what is shared, and not what lies behind a rank.
    fn needs(&self, id: usize, rule: usize, last: &mut [usize]) {
        if self.nodes[id].wide || last[id] == rule { return; }
        last[id] = rule;
        if self.nodes[id].op != "rank" { for &a in &self.nodes[id].args { self.needs(a, rule, last); } }
    }

    /// Works out what is the same for every coin, and the ranks. A part always stands before what is made of it.
    fn prepare(&mut self, world: &World) {
        self.shared = vec![None; self.nodes.len()];
        for id in 0..self.nodes.len() {
            let (crowd, wide, of, size) = (["rank", "breadth"].contains(&self.nodes[id].op.as_str()), self.nodes[id].wide, self.nodes[id].of, self.nodes[id].size);
            if crowd {
                let (rows, codes, share) = self.among(world, id);
                if wide { self.shared[id] = Some(share); } else { self.ranks.insert(id, (rows, codes)); }
            } else if wide {
                let mut out = vec![0.0; world.bars(size)];
                self.make(world, id, of, &mut Memo::new(self.nodes.len()), &mut out);
                self.shared[id] = Some(out);
            }
        }
        let mut last = vec![usize::MAX; self.nodes.len()];
        for (r, rule) in self.rules.iter().enumerate() {
            for (condition, e) in rule.sides.iter().flatten() {
                for id in [Some(*condition), Some(e.stop), e.target, e.trail, e.leave].into_iter().flatten() { self.needs(id, r, &mut last); }
            }
        }
        self.done_after = vec![Vec::new(); self.rules.len()];
        for (id, &r) in last.iter().enumerate() { if r != usize::MAX { self.done_after[r].push(id); } }
    }

    /// The numbers of a node for a coin, worked out at their first use.
    fn value(&self, world: &World, id: usize, coin: usize, memo: &mut Memo) -> Row<'_> {
        if let Some(v) = &self.shared[id] { return Row::All(v); }
        if let Some(v) = &memo.values[id] { return Row::Own(v.clone()); }
        let mut out = memo.room(world.bars(self.nodes[id].size));
        self.make(world, id, coin, memo, &mut out);
        let made = Rc::new(out);
        memo.values[id] = Some(made.clone());
        Row::Own(made)
    }

    /// Fills every number of out.
    fn make(&self, world: &World, id: usize, coin: usize, memo: &mut Memo, out: &mut [f64]) {
        let node = &self.nodes[id];
        let (n, size, t) = (node.n, node.size, out.len());
        if node.op == "rank" {
            let (rows, codes) = &self.ranks[&id];
            if rows[coin] == EACH { return out.fill(NAN); }
            let codes = &codes[2 * rows[coin] * t..2 * (rows[coin] + 1) * t];
            for k in 0..t { out[k] = if codes[2 * k + 1] == 0 { NAN } else { codes[2 * k] as f64 / codes[2 * k + 1] as f64 }; }
            return;
        }
        if let Some(name) = node.op.strip_prefix("column ") { return world.fill_column(name, n as i64, size, coin, out); }
        let args: Vec<Row> = node.args.iter().map(|&a| self.value(world, a, coin, memo)).collect();
        let x: &[f64] = args.first().map_or(&[], |a| a);
        let y: &[f64] = args.get(1).map_or(&[], |a| a);
        let compared = |a: f64, b: f64, yes: bool| if a.is_nan() || b.is_nan() { NAN } else { yes as u8 as f64 };
        macro_rules! clock { ($f:expr) => { for (k, out) in out.iter_mut().enumerate() { *out = $f(world.closes_at(size, k)) as f64; } } }
        macro_rules! one { ($f:expr) => { for (out, &x) in out.iter_mut().zip(x) { *out = $f(x); } } }
        macro_rules! two { ($f:expr) => { for ((out, &x), &y) in out.iter_mut().zip(x).zip(y) { *out = $f(x, y); } } }
        match node.op.as_str() {
            "number" => out.fill(f64::from_bits(node.x)),
            "HOUR" => clock!(|ms: i64| ms.rem_euclid(DAY) / HOUR),
            "WDAY" => clock!(|ms: i64| (ms.div_euclid(DAY) + 3).rem_euclid(7)),
            "NYHOUR" => clock!(|ms: i64| new_york(ms).rem_euclid(DAY) / HOUR),
            "NYWDAY" => clock!(|ms: i64| (new_york(ms).div_euclid(DAY) + 3).rem_euclid(7)),
            "LEFT" => clock!(|ms: i64| {
                let (y, m) = civil(ms.div_euclid(DAY));
                (day_number(y + m / 12, m % 12 + 1, 1) * DAY - ms) / DAY
            }),
            "AGE" => for (k, out) in out.iter_mut().enumerate() {
                let (ms, first) = (world.closes_at(size, k), world.first[coin]);
                *out = if ms >= first { ((ms - first) / DAY) as f64 } else { NAN };
            },
            "not" => one!(|x| said(truth(x).map(|x| !x))),
            "minus" => one!(|x: f64| -x),
            "abs" => one!(|x: f64| x.abs()),
            "ln" => one!(|x: f64| sure(x.ln())),
            "sqrt" => one!(|x: f64| sure(x.sqrt())),
            "<" => two!(|a, b| compared(a, b, a < b)),
            "<=" => two!(|a, b| compared(a, b, a <= b)),
            ">" => two!(|a, b| compared(a, b, a > b)),
            ">=" => two!(|a, b| compared(a, b, a >= b)),
            "==" => two!(|a, b| compared(a, b, a == b)),
            "and" => two!(|a, b| match (truth(a), truth(b)) { (Some(false), _) | (_, Some(false)) => 0.0, (Some(true), Some(true)) => 1.0, _ => NAN }),
            "or" => two!(|a, b| match (truth(a), truth(b)) { (Some(true), _) | (_, Some(true)) => 1.0, (Some(false), Some(false)) => 0.0, _ => NAN }),
            "+" => two!(|a: f64, b: f64| sure(a + b)),
            "-" => two!(|a: f64, b: f64| sure(a - b)),
            "*" => two!(|a: f64, b: f64| sure(a * b)),
            "/" => two!(|a: f64, b: f64| sure(a / b)),
            "min" => two!(|a: f64, b: f64| if a.is_nan() || b.is_nan() { NAN } else { a.min(b) }),
            "max" => two!(|a: f64, b: f64| if a.is_nan() || b.is_nan() { NAN } else { a.max(b) }),
            "ago" => for k in 0..t { out[k] = if k < n { NAN } else { x[k - n] }; },
            "chg" => for k in 0..t { out[k] = if k < n { NAN } else { sure(x[k] / x[k - n]) - 1.0 }; },
            "highest" => extreme(x, n, 1.0, out, None),
            "lowest" => extreme(x, n, -1.0, out, None),
            "at_high" | "at_low" => {
                let mut at = Vec::new();
                extreme(y, n, if node.op == "at_high" { 1.0 } else { -1.0 }, out, Some(&mut at));
                for k in 0..t { if !out[k].is_nan() { out[k] = x[at[k]]; } }
            }
            "mean" => last(x, n, out, |w| total(w) / n as f64),
            "sd" => last(x, n, out, |w| (squares(w, total(w) / n as f64) / n as f64).sqrt()),
            "ema" => {
                let share = 2.0 / (n as f64 + 1.0);
                last(x, 2 * n, out, |w| w[n..].iter().fold(total(&w[..n]) / n as f64, |e, x| e + share * (x - e)));
            }
            "rsi" => last(x, 10 * n + 1, out, |w| rsi(w, n)),
            "slope" => {
                let middle = (n as f64 - 1.0) / 2.0;
                let wide: f64 = (0..n).map(|i| (i as f64 - middle) * (i as f64 - middle)).sum();
                last(x, n, out, |w| w.iter().enumerate().map(|(i, x)| (i as f64 - middle) * x).sum::<f64>() / wide);
            }
            "atr" => {
                let (c, mut range) = (&args[2], memo.room(t));
                range.fill(NAN);
                for k in 1..t {
                    if !(x[k].is_nan() || y[k].is_nan() || c[k - 1].is_nan()) { range[k] = (x[k] - y[k]).max((x[k] - c[k - 1]).abs()).max((y[k] - c[k - 1]).abs()); }
                }
                last(&range, n, out, |w| total(w) / n as f64);
                memo.spare.push(range);
            }
            "z" => {
                let mut some = Vec::new();
                past(x, n, out, |now, w, known| {
                    let w = if known == w.len() { w } else {
                        some.clear();
                        some.extend(w.iter().copied().filter(|x| !x.is_nan()));
                        &some
                    };
                    let mean = total(w) / known as f64;
                    let sd = (squares(w, mean) / known as f64).sqrt();
                    if sd < 1e-12 { NAN } else { sure((now - mean) / sd) }
                });
            }
            "pctl" => past(x, n, out, |now, w, known| w.iter().map(|&x| (x < now) as u32).sum::<u32>() as f64 / known as f64),
            "count" => {
                let (mut yes, mut unknown) = (0i64, 0i64);
                for k in 0..t {
                    out[k] = if k < n || unknown > 0 { NAN } else { yes as f64 };
                    for (at, step) in [(Some(k), 1), (k.checked_sub(n), -1)] {
                        match at.map(|at| truth(x[at])) { Some(None) => unknown += step, Some(Some(true)) => yes += step, _ => {} }
                    }
                }
            }
            "on" => {
                let (mut set, mut ended) = (-1i64, -1i64);   // the newest bar that did so
                for k in 0..t {
                    let (a, b) = (truth(x[k]), truth(y[k]));
                    if b == Some(true) { ended = k as i64; } else if a == Some(true) { set = k as i64; }
                    out[k] = if a.is_none() || b.is_none() { NAN } else { (set > ended && set > k as i64 - 400) as u8 as f64 };
                }
            }
            "flow" => for k in 0..t {
                out[k] = if k + 1 < n || x[k].is_nan() { NAN } else {
                    let all = total(&x[k + 1 - n..=k]);
                    sure((2.0 * total(&y[k + 1 - n..=k]) - all) / all)
                };
            },
            "fund" => {
                let late = world.late(coin);   // hours in which a payment stands that was told later
                let (step, mut a, mut b) = (size as usize, 0, 0);
                for k in 0..t {
                    let from = (k + 1).saturating_sub(n * 24 / step);
                    let (first, last) = (from * step, (k + 1) * step - 1);
                    while b < late.len() && late[b].0 <= last { b += 1; }
                    while a < b && late[a].0 < first { a += 1; }
                    let (mut paid, mut covered) = (total(&x[from..=k]), total(&y[from..=k]));
                    if late[a..b].iter().any(|&(hour, delay)| hour + delay > last) {   // one of these was not known yet: hour by hour, without it
                        let hidden = |h: usize| late[a..b].iter().any(|&(hour, delay)| hour == h && hour + delay > last);
                        let sum = |name: &str| total(&(first..=last).filter(|&h| !hidden(h)).map(|h| world.hourly(name, coin)[h]).collect::<Vec<f64>>());
                        (paid, covered) = (sum("PAID"), sum("COVERED"));
                    }
                    out[k] = if covered >= (n * 24) as f64 - 8.0 { paid * 100.0 / (3 * n) as f64 } else { NAN };
                }
            }
            "resid" => {
                if coin == world.btc { return out.fill(NAN); }
                let w = node.m;
                let moves = |x: &[f64], mut to: Vec<f64>| {
                    for k in 0..t { to[k] = if k == 0 { NAN } else { x[k] / x[k - 1] - 1.0 }; }
                    to
                };
                let (cm, mm) = (moves(x, memo.room(t)), moves(y, memo.room(t)));
                for k in 0..t {
                    out[k] = NAN;
                    if k < n.max(w) || x[k].is_nan() || y[k].is_nan() { continue; }
                    let (a, b) = (&mm[k + 1 - w..=k], &cm[k + 1 - w..=k]);
                    let (ax, ay) = (total(a) / w as f64, total(b) / w as f64);
                    let (mut xy, mut xx) = (0.0, 0.0);
                    for (a, b) in a.iter().zip(b) { xy += (a - ax) * (b - ay); xx += (a - ax) * (a - ax); }
                    out[k] = sure(x[k] / x[k - n] - 1.0 - sure(xy / xx) * (y[k] / y[k - n] - 1.0));
                }
                memo.spare.extend([cm, mm]);
            }
            "bar" => for (k, out) in out.iter_mut().enumerate() {
                let done = (k + 1) * size as usize / n;
                *out = if done == 0 { NAN } else { x[done - 1] };
            },
            op => unreachable!("{op}"),
        }
    }

    /// (each coin's row, place and number per row and bar, or the share per bar) among the coins on the list at each bar's decision.
    fn among(&self, world: &World, id: usize) -> (Vec<usize>, Vec<u8>, Vec<f64>) {
        let (size, arg, ranked) = (self.nodes[id].size, self.nodes[id].args[0], self.nodes[id].op == "rank");
        let t = world.bars(size);
        let ever: Vec<usize> = (0..world.coins).filter(|&i| world.listed[i * world.marks..(i + 1) * world.marks].iter().any(|&m| m != 0)).collect();
        assert!(ever.len() < 256 || (0..world.marks).all(|h| ever.iter().filter(|&&i| world.listed[i * world.marks + h] != 0).count() < 256));
        let x = world.fill(ever.len(), t, |j, out| out.copy_from_slice(&self.value(world, arg, ever[j], &mut Memo::new(self.nodes.len()))));
        let (mut codes, mut share) = (vec![0u8; if ranked { 2 * ever.len() * t } else { 0 }], vec![NAN; if ranked { 0 } else { t }]);
        let (codes_at, share_at) = (codes.as_mut_ptr() as usize, share.as_mut_ptr() as usize);
        world.side_by_side(t.div_ceil(TOGETHER), |b| {   // each bar belongs to one thread
            let mut found: Vec<(f64, usize)> = Vec::new();
            for k in b * TOGETHER..t.min((b + 1) * TOGETHER) {
                let ms = world.closes_at(size, k);
                let hour = ((ms - world.t0) / HOUR) as usize;
                if hour >= world.marks { continue; }
                found.clear();
                found.extend(ever.iter().enumerate().filter(|&(_, &i)| world.listed[i * world.marks + hour] != 0)
                    .map(|(j, _)| (x.row(j)[k], j)).filter(|f| !f.0.is_nan()));
                if found.len() < LISTED_LEAST { continue; }
                if !ranked {
                    unsafe { *(share_at as *mut f64).add(k) = found.iter().filter(|f| f.0 != 0.0).count() as f64 / found.len() as f64 };
                    continue;
                }
                found.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let mut j = 0;
                while j < found.len() {
                    let end = j + found[j..].iter().take_while(|f| f.0 == found[j].0).count();
                    for f in &found[j..end] {
                        let at = 2 * (f.1 * t + k);
                        unsafe {
                            *(codes_at as *mut u8).add(at) = end as u8;
                            *(codes_at as *mut u8).add(at + 1) = found.len() as u8;
                        }
                    }
                    j = end;
                }
            }
        });
        let mut rows = vec![EACH; world.coins];
        for (j, &i) in ever.iter().enumerate() { rows[i] = j; }
        (rows, codes, share)
    }
}

enum Row<'a> { All(&'a [f64]), Own(Rc<Vec<f64>>) }

impl std::ops::Deref for Row<'_> {
    type Target = [f64];

    fn deref(&self) -> &[f64] { match self { Row::All(v) => v, Row::Own(v) => v } }
}

impl World {
    pub fn new(t0: i64, hours: usize, coins: usize, threads: usize, btc: usize, eth: usize) -> Self {
        World { t0, hours, coins, threads: threads.max(1), btc, eth, first: vec![i64::MAX; coins], last: vec![i64::MAX; coins], listed: Vec::new(),
                marks: 0, columns: HashMap::new(), plan: Plan::default(), entries: (0..coins).map(|_| Mutex::default()).collect() }
    }

    pub fn bars(&self, size: i64) -> usize { self.hours / size as usize }

    /// decision_ms of bar k: the moment it closes.
    pub fn closes_at(&self, size: i64, k: usize) -> i64 { self.t0 + (k as i64 + 1) * size * HOUR }

    pub fn trades_at(&self, coin: usize, ms: i64) -> bool { self.first[coin] <= ms && ms <= self.last[coin] }

    fn side_by_side(&self, many: usize, work: impl Fn(usize) + Sync) {
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| for _ in 0..self.threads.min(many) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= many { break; }
                work(i);
            });
        });
    }

    fn fill(&self, rows: usize, t: usize, make: impl Fn(usize, &mut [f64]) + Sync) -> Mat {
        let mut v = vec![0.0; rows * t];
        let at = v.as_mut_ptr() as usize;
        self.side_by_side(rows, |i| make(i, unsafe { std::slice::from_raw_parts_mut((at as *mut f64).add(i * t), t) }));   // each row belongs to one thread
        Mat { rows, t, v }
    }

    /// A plain column of a coin at this bar size, made of the bars of `from` hours that were given.
    fn fill_column(&self, name: &str, from: i64, size: i64, coin: usize, out: &mut [f64]) {
        let given = self.columns[&(name.to_string(), from)].row(coin);
        if from == size { return out.copy_from_slice(given); }
        let s = (size / from) as usize;
        for (part, out) in given.chunks_exact(s).zip(out) {
            let holes = || part.iter().any(|x| x.is_nan());
            *out = match name {
                "O" | "H" | "L" | "C" if holes() => NAN,
                "O" => part[0],
                "H" => part.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                "L" => part.iter().copied().fold(f64::INFINITY, f64::min),
                "V" | "Q" | "BOUGHT" | "PAID" | "COVERED" => part.iter().sum(),
                "PREM" => part.iter().sum::<f64>() / s as f64,
                _ => part[s - 1],   // what is known at the close
            };
        }
    }

    pub(crate) fn hourly(&self, name: &str, coin: usize) -> &[f64] { self.columns.get(&(name.to_string(), 1)).map_or(&[], |m| m.row(coin)) }

    /// The payments that were told late: (hour of their own time, hours until they were known).
    fn late(&self, coin: usize) -> Vec<(usize, usize)> {
        self.hourly("DELAY", coin).iter().enumerate().filter(|(_, &d)| d > 0.0).map(|(h, &d)| (h, d as usize)).collect()
    }

    /// The closes of a coin's bars, for a trail.
    pub fn closes(&self, coin: usize, size: i64) -> Vec<f64> {
        let (from, mut out) = (if self.columns.contains_key(&("C".to_string(), size)) { size } else { 1 }, vec![0.0; self.bars(size)]);
        self.fill_column("C", from, size, coin, &mut out);
        out
    }

    /// The numbers of an expression for every coin, or one row for all.
    pub fn value(&self, e: &Expr, size: i64) -> Result<Mat, String> {
        let mut plan = Plan::default();
        let root = plan.read(self, e, size, EACH, true)?;
        plan.prepare(self);
        let (rows, nodes) = (if plan.nodes[root].wide { 1 } else { self.coins }, plan.nodes.len());
        Ok(self.fill(rows, self.bars(size), |i, out| out.copy_from_slice(&plan.value(self, root, i, &mut Memo::new(nodes)))))
    }

    /// Takes a rule into the plan. only: marks per coin, when: marks per decision hour; empty: all. The decisions are those of [lo, hi).
    pub fn add(&mut self, rule: &Rule, params: &[(String, f64)], row: i64, only: &[u8], when: &[u8], lo: i64, hi: i64) -> Result<(), String> {
        let size = rule.size;
        if ![1, 4, 6, 24].contains(&size) { return Err(format!("no bars of {size}h")); }
        let hold = match read(rule.hold, params)? {
            Expr::Num(x) if x > 0.0 && x <= 336.0 => (x * HOUR as f64) as i64,
            x => return Err(format!("hold {x} must be above 0 and at most 336")),
        };
        let mut plan = std::mem::take(&mut self.plan);
        let got = self.sides(&mut plan, rule, params).map(|sides| plan.rules.push(Ready { row, size, only: only.to_vec(), when: when.to_vec(), lo, hi, hold, sides }));
        self.plan = plan;
        got
    }

    fn sides(&self, plan: &mut Plan, rule: &Rule, params: &[(String, f64)]) -> Result<[Option<(usize, Exits)>; 2], String> {
        let mut ask = |text: Option<&str>, side: f64| text.map(|text| {
            let mut own = params.to_vec();
            if side != 0.0 { own.push(("SIDE".into(), side)); }
            plan.read(self, &read(text, &own)?, rule.size, EACH, true)
        }).transpose();
        let mut sides = [None, None];
        for (s, sign) in [(0, 1.0), (1, -1.0)] {
            if let Some(condition) = ask(rule.sides[s], 0.0)? {
                sides[s] = Some((condition, Exits { stop: ask(Some(rule.stop), sign)?.unwrap(), target: ask(rule.target, sign)?, trail: ask(rule.trail, sign)?, leave: ask(rule.leave[s], 0.0)? }));
            }
        }
        Ok(sides)
    }

    /// Everything the coins share, after the last rule; then each coin can be asked by its own thread.
    pub fn prepare(&mut self) {
        let mut plan = std::mem::take(&mut self.plan);
        plan.prepare(self);
        self.plan = plan;
    }

    /// The bars at which the rules fire for one coin: rule after rule, each in the order of time.
    pub fn fire_coin(&self, coin: usize) -> Vec<Entry> {
        let (plan, mut found, mut memo) = (&self.plan, Vec::new(), Memo::new(self.plan.nodes.len()));
        for (rule, done) in plan.rules.iter().zip(&plan.done_after) {
            if rule.only.is_empty() || rule.only[coin] != 0 { self.fire(rule, coin, &mut memo, &mut found); }
            for &id in done { memo.drop(id); }
        }
        found
    }

    fn fire(&self, rule: &Ready, coin: usize, memo: &mut Memo, found: &mut Vec<Entry>) {
        let (size, plan, t) = (rule.size, &self.plan, self.bars(rule.size));
        let conditions = [0, 1].map(|s| rule.sides[s].as_ref().map(|(id, _)| plan.value(self, *id, coin, memo)));
        let now = |s: usize, k: usize| conditions[s].as_ref().map_or(NAN, |x| x[k]);
        let from = ((rule.lo - self.t0).div_euclid(size * HOUR) - 1).max(1) as usize;
        let mut exits: [Option<[Option<Row>; 3]>; 2] = [None, None];
        let mut after = [Vec::new(), Vec::new()];
        for k in from..t {
            let (long, short) = (now(0, k) == 1.0, now(1, k) == 1.0);
            if long == short { continue; }
            let (ms, s) = (self.closes_at(size, k), short as usize);
            if ms >= rule.hi { break; }
            if ms < rule.lo || !self.trades_at(coin, ms) || now(s, k - 1) != 0.0 { continue; }   // unknown a bar earlier: no signal
            if self.closes_at(size, k - 1) - size * HOUR < self.first[coin] { continue; }   // that bar was not whole yet, whatever a clock says
            if !rule.when.is_empty() && rule.when[(k + 1) * size as usize - 1] == 0 { continue; }
            if exits[s].is_none() {   // only worked out for a side that fires
                let e = &rule.sides[s].as_ref().unwrap().1;
                let mut ask = |id: Option<usize>| id.map(|id| plan.value(self, id, coin, memo));
                exits[s] = Some([ask(Some(e.stop)), ask(e.target), ask(e.trail)]);
                if let Some(leave) = ask(e.leave) {   // per bar the next one at which it is true
                    after[s] = vec![u32::MAX; t + 1];
                    for j in (0..t).rev() { after[s][j] = if leave[j] == 1.0 { j as u32 } else { after[s][j + 1] }; }
                }
            }
            let [stop, target, trail] = exits[s].as_ref().unwrap();
            let next = after[s].get(k + 1).copied().unwrap_or(u32::MAX);
            let leave_ms = if next != u32::MAX && self.closes_at(size, next as usize) <= ms + rule.hold { self.closes_at(size, next as usize) } else { 0 };
            let far = |x: &Option<Row>| x.as_ref().map_or(f64::INFINITY, |x| x[k]);
            found.push(Entry { row: rule.row, ms, side: 1 - 2 * s as i64, size, stop: far(stop), target: far(target), trail: far(trail), leave_ms, until_ms: ms + rule.hold });
        }
    }
}
