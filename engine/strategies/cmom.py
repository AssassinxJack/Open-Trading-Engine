"""Published crypto momentum (CMOM), a weekly cross-sectional portfolio replay. Research only: no Demo, no Live,
no orders, kept apart from the single-symbol recipe decisions.

Source: Liu, Tsyvinski and Wu (2019), "Common Risk Factors in Cryptocurrency", section 4 (CMOM):
"Each week, we split the coins into three three-week momentum groups: bottom 30 percent, middle 40 percent, and top
30 percent. Then, we form value-weighted portfolios ... CMOM is the return difference between the top and the bottom
momentum portfolios." The source weights are market caps. No point-in-time market cap is kept here, so the source
version (SOURCE_ID) is not run and nothing is invented for it.

Run here: the OKX adaptation ADAPTED_ID, equal weight in each leg, long and short gross matched (0.5 each):
- each Monday 00:00 UTC, the point-in-time eligible coins are ranked on the return of their past 21 fully closed UTC
  daily candles (open of the first to close of the last); ties are broken by symbol (deterministic);
- long the top 30%, short the bottom 30% (the same count, floor(30% of N)), the middle flat; fewer than MIN_LEG coins a
  leg: that week is flat and logged;
- execution at the first traded minute's open from Monday 00:01 UTC on (within MAX_WAIT), never the close used to rank;
  every rebalance resizes every position to its target weight (also down);
- a coin delisted during the week settles at its last traded minute's close;
- costs: fee and slippage per side on every unit traded, and the actual historical funding settlements while held,
  each on the position's marked value then (the last traded minute's close before the settlement).
Incremental: each week is cached (logs/training/research/<id>.cache) under a key of the code version (with the candle
and funding readers), costs, universe, DAILY, the positions handed in and the content signature (zip CRC-32s) of every
file the week reads; a round computes only new or changed weeks, a week that read a damaged file is never cached, and
the cache is written every SAVE_EVERY computed weeks so a stopped run resumes.
Eligible at a rebalance: listed (a listing row in listings.json; none: never listed), listed at least 21 days, 21
complete daily candles with finite prices, a funding settlement known in the 3 days before. A name chosen but without a traded minute within the hour stays cash
at its weight (the 30% cut is never taken from who happens to fill).

Full historical evidence only on the B156 point-in-time universe (every perpetual listed in the window, delisted ones
too, has candles here). Anything less is labelled "subset smoke test" and is never full-universe evidence.
Writes logs/training/research/<strategy_id>.json (the contract B250 reads).
Never Live: every record carries demo_only true and live_eligible false; nothing Live reads logs/training/research.
Real basket execution (not built): the paper runner would need one shared-budget account holding many coins, a
rebalance order set with partial-fill handling, and a basket close, each with the same fill and cost rules as here.
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402

SOURCE = "https://economics.yale.edu/sites/default/files/2022-10/LiuTsyvinskiWu2019%20COMMON%20RISK%20FACTORS.pdf#page=17"
SOURCE_ID = "b249_cmom_ltw2019_vw"      # the paper's value-weighted CMOM: needs point-in-time market caps
ADAPTED_ID = "b249_cmom_okx_ew"         # the OKX-perpetual adaptation: equal weight, matched long/short gross
CONTROLS = ("no-trade", "equal-weight long-only")
M1, DAY = 60_000, 86_400_000
WEEK = 7 * DAY
MONDAY = 4 * DAY                        # 1970-01-05 00:00 UTC, the first Monday
LOOKBACK = 21                           # daily candles ranked on (the paper's three weeks)
FRACTION = (3, 10)                      # 30% a leg, as a fraction so no float rounding picks the count
MIN_LEG = 3                             # fewer coins in a leg: the week is flat
DELAY = M1                              # trade from the minute after the rebalance moment
MAX_WAIT = 60 * M1                      # no traded minute within this: not executable then
BLOCK = 13                              # weeks per block in the control comparisons (a quarter)
PREV = "prev"                           # a last traded minute that lies in the month before
SAVE_EVERY = 26                         # computed weeks between progressive cache writes (a stopped run resumes)
EMPTY = 200                             # uncompressed bytes under this: an empty month (a header at most), not a failed read


def mondays(lo: int, hi: int) -> List[int]:
    """Every Monday 00:00 UTC (ms) in [lo, hi)."""
    first = lo + (MONDAY - lo) % WEEK
    return list(range(first, hi, WEEK))


def momentum(days: Dict[int, Tuple[float, float, float]], t: int) -> Optional[float]:
    """Return of the 21 fully closed daily candles (open, close, volume) before t; None when one is missing or did not
    trade (data continuity)."""
    bars = [days.get(t - (LOOKBACK - i) * DAY) for i in range(LOOKBACK)]
    if any(b is None or not b[2] > 0 for b in bars):
        return None
    if not all(math.isfinite(x) and x > 0 for b in bars for x in b[:2]):
        return math.nan   # a bad price: no score (see Coin._reason)
    return bars[-1][1] / bars[0][0] - 1


def legs(scores: Dict[str, float]) -> Optional[Tuple[List[str], List[str]]]:
    """(long, short): top and bottom 30% by score, ties broken by symbol; None when a leg would be under MIN_LEG."""
    ranked = sorted(scores, key=lambda s: (scores[s], s))
    k = len(ranked) * FRACTION[0] // FRACTION[1]
    if k < MIN_LEG:
        return None
    return ranked[-k:], ranked[:k]


def matched(long: List[str], short: List[str]) -> Dict[str, float]:
    """Equal weight in each leg, gross 0.5 long and 0.5 short."""
    return {**{s: 0.5 / len(long) for s in long}, **{s: -0.5 / len(short) for s in short}}


def _good(b: Dict[str, Any]) -> bool:
    """A traded candle with usable prices: volume, and a finite open and close above zero."""
    return b["vol"] > 0 and all(math.isfinite(b[k]) and b[k] > 0 for k in ("o", "c"))


class Coin:
    """One perpetual's point-in-time data, read only when a week that is not cached asks for it: daily candles,
    funding, and per minute month only the prices the replay uses (the fills at the rebalances, the last traded close
    before a rebalance or a funding time). A coin without a listing row is never listed; candles count only inside
    its listing window [on, off). A file that cannot be read goes in failed: weeks that read it are not cached."""

    def __init__(self, klines: Path, data: Path, sym: str, listed: Dict[str, List[int]], times: List[int]):
        self.klines, self.data, self.sym = klines, data, sym
        self.on, self.off = listed.get(sym) or (None, None)
        self.times = sorted(times)
        self.m1 = bc.files(klines, sym, "1m")
        self.d1 = bc.files(klines, sym, "1d")
        self.starts = [s for s, _ in self.m1]
        self.funds = [(bc.month_ms(f.name.split("-fundingRate-")[1][:7]), f)
                      for f in (xi._folder(data, "fundingRate") / sym).glob(f"{sym}-fundingRate-*.zip")]
        self.inputs = sorted(self.d1 + self.m1 + self.funds)
        self._starts = [s for s, _ in self.inputs]
        self._days = self._fund = None
        self._ex: Dict[int, Tuple[Dict[int, Any], Dict[int, Any], Any]] = {}
        self._why: Dict[int, Optional[str]] = {}
        self._sig: Dict[Path, List[Any]] = {}
        self._stamps: Dict[Tuple[int, int], Tuple[List[Any], List[Path]]] = {}
        self.failed: set = set()

    def inside(self, ts: int) -> bool:
        return self.on is not None and self.on <= ts < self.off

    def sig(self, f: Path) -> List[Any]:
        """A content signature read from the zip's directory alone: size, and each member's CRC-32 and length."""
        if f not in self._sig:
            try:
                with zipfile.ZipFile(f) as z:
                    self._sig[f] = [f.name, f.stat().st_size, [[i.CRC, i.file_size] for i in z.infolist()]]
            except (OSError, zipfile.BadZipFile, ValueError):   # damaged or gone: no cache holds this, and it fails
                self._sig[f] = [f.name, None, time.time_ns()]
        return self._sig[f]

    def _read(self, f: Path) -> List[Dict[str, Any]]:
        """A month file's candles; one that should hold rows but gives none is a failed read."""
        rows = bc.read_zip(f)
        if not rows and (self.sig(f)[1] is None or sum(n for _, n in self.sig(f)[2]) > EMPTY):
            self.failed.add(f)
        return rows

    @property
    def days(self) -> Dict[int, Tuple[float, float, float]]:
        if self._days is None:
            self._days = {b["ts"]: (b["o"], b["c"], b["vol"]) for _, f in self.d1 for b in self._read(f)
                          if self.inside(b["ts"])}
        return self._days

    @property
    def fund(self) -> Tuple[List[int], List[float]]:
        if self._fund is None:
            self._fund = xi.funding(self.data, self.sym)
            times = self._fund[0]
            for start, f in self.funds:   # a month file that should hold settlements but gave none: failed
                if not f.name.endswith(xi.PROVISIONAL) and bisect.bisect_left(times, start) == bisect.bisect_left(
                        times, start + bc.MONTH_MS) and (self.sig(f)[1] is None or sum(n for _, n in self.sig(f)[2]) > EMPTY):
                    self.failed.add(f)
        return self._fund

    def stamp(self, lo: int, hi: int) -> List[Any]:
        """What a week reading [lo, hi) uses of this coin: its listing dates and each file's content signature."""
        if (lo, hi) not in self._stamps:   # the three replays ask for the same weeks
            a = bisect.bisect_right(self._starts, lo - bc.MONTH_MS)
            paths = [f for start, f in self.inputs[a:bisect.bisect_left(self._starts, hi)] if start + bc.MONTH_MS > lo]
            self._stamps[lo, hi] = ([self.on, self.off] + [self.sig(f) for f in paths], paths)
        return self._stamps[lo, hi][0]

    def broke(self, lo: int, hi: int) -> bool:
        """A file this week reads failed (call after stamp)."""
        return bool(self.failed) and any(f in self.failed for f in self._stamps[lo, hi][1])

    def _month(self, k: int) -> Tuple[Dict[int, Any], Dict[int, Any], Any]:
        """(fills, lasts, tail) of minute month k: kept small, the raw month is dropped. A last marked PREV is the
        month before's tail (its last traded minute)."""
        if k not in self._ex:
            end = self.starts[k + 1] if k + 1 < len(self.starts) else self.starts[k] + bc.MONTH_MS
            bars = sorted((b for b in self._read(self.m1[k][1]) if _good(b) and self.inside(b["ts"])),
                          key=lambda b: b["ts"])
            ts = [b["ts"] for b in bars]
            want = [x for x in self.times if self.starts[k] <= x < end]
            marks = [x for x in self.fund[0] if self.starts[k] <= x < end]
            fills, lasts = {}, {}
            for x in want:
                j = bisect.bisect_left(ts, x)
                if j < len(ts) and ts[j] < x + MAX_WAIT:   # the first traded minute's open from x on
                    fills[x] = (ts[j], bars[j]["o"])
            for x in want + marks:
                j = bisect.bisect_left(ts, x)
                lasts[x] = (ts[j - 1], bars[j - 1]["c"]) if j else PREV
            self._ex[k] = (fills, lasts, (ts[-1], bars[-1]["c"]) if ts else None)
        return self._ex[k]

    def fill(self, t: int) -> Optional[Tuple[int, float]]:
        """(ts, open) of the first traded minute in [t, t + MAX_WAIT); None: not executable then."""
        k = bisect.bisect_right(self.starts, t) - 1
        return self._month(k)[0].get(t) if k >= 0 and self.inside(t) else None

    def last(self, t: int) -> Optional[Tuple[int, float]]:
        """(ts, close) of the last traded minute before t (a rebalance or a funding time), this month or the one before."""
        k = bisect.bisect_right(self.starts, t) - 1
        if k < 0:
            return None
        got = self._month(k)[1].get(t)
        return (self._month(k - 1)[2] if k else None) if got is PREV else got

    def funding(self, a: int, b: int, n: float, p_in: float) -> float:
        """Funding paid on a position of notional n (signed, at entry price p_in) held over (a, b]: each settlement on
        the position's mark value then (n times the last traded close before it over p_in); positive: longs pay."""
        times, bps = self.fund[:2]
        lo, hi = bisect.bisect_right(times, a), bisect.bisect_right(times, b)
        paid = 0.0
        for f, r in zip(times[lo:hi], bps[lo:hi]):
            mark = self.last(f)
            paid += n * (mark[1] / p_in if mark and mark[0] >= a else 1.0) * (r if math.isfinite(r) else 0.0) / 1e4
        return paid

    def why_not(self, t: int) -> Optional[str]:
        """None when eligible at rebalance t, else the first reason (kept: the controls ask again). Point in time only:
        whether it fills in the next hour is not asked here (an unfilled name stays cash at its weight)."""
        if t not in self._why:
            self._why[t] = self._reason(t)
        return self._why[t]

    def _reason(self, t: int) -> Optional[str]:
        if not self.inside(t):
            return "not listed"
        if t - self.on < LOOKBACK * DAY:
            return "listed under 21 days"
        score = momentum(self.days, t)
        if score is None:
            return "gap in daily candles"
        if not math.isfinite(score):
            return "bad daily price"
        times = self.fund[0]
        i = bisect.bisect_left(times, t) - 1
        if i < 0 or t - times[i] > xi.FRESH["funding"]:
            return "funding unknown"
        return None


Target = Callable[[Dict[str, float]], Optional[Dict[str, float]]]


def week(coins: Dict[str, Coin], t: int, nxt: int, end: bool, held: Dict[str, float], target: Target,
         side: float) -> Dict[str, Any]:
    """One rebalance at t held to nxt, from positions held (fraction of the equity at t): its row, its growth
    (equity at nxt over equity at t), its orders, and the positions it hands on (fraction of the equity at nxt).
    Everything scales with equity, so a week depends only on these and its own files: it can be cached."""
    why, scores = {}, {}
    for s, c in coins.items():
        reason = c.why_not(t)
        if reason:
            why[reason] = why.get(reason, 0) + 1
        else:
            scores[s] = momentum(c.days, t)
    want = target(scores) if scores else None
    fills = {s: coins[s].fill(t + DELAY) for s in (want or {})}
    new = {s: w for s, w in (want or {}).items() if fills[s]}   # no fill within the hour: that weight stays cash
    moved = {s: abs(new.get(s, 0.0) - held.get(s, 0.0)) for s in {*new, *held}}
    trades = sum(m > 1e-12 for m in moved.values())
    turnover = sum(moved.values())
    cost = turnover * side
    equity, pos, pnl, fund, settled = 1.0 - cost, {}, 0.0, 0.0, 0
    for s, n in new.items():
        c = coins[s]
        (t_in, p_in), out = fills[s], c.fill(nxt + DELAY)
        if out is None:   # delisted or no trade at the next rebalance: settled at its last traded minute
            out = c.last(nxt + DELAY) or (t_in, p_in)
            settled += 1
        f = c.funding(t_in, out[0], n, p_in)
        ret = out[1] / p_in - 1
        pnl += n * ret - f
        fund += f
        if out[0] < nxt + DELAY:   # not a rebalance fill: closed at the settlement, its exit paid now
            cost += abs(n * (1 + ret)) * side
            equity -= abs(n * (1 + ret)) * side
            trades += 1
        else:
            pos[s] = n * (1 + ret)
    equity += pnl
    if end:   # the end of the window: close what is left
        close = sum(abs(n) for n in pos.values()) * side
        trades += sum(abs(n) > 1e-12 for n in pos.values())
        equity, cost, pos = equity - close, cost + close, {}
    row = {"week": _day(t), "eligible": len(scores), "dropped": why,
           "long": sum(w > 0 for w in new.values()), "short": sum(w < 0 for w in new.values()),
           "unfilled": len(want or {}) - len(new),
           "flat": not want, "turnover": round(turnover, 6), "cost": round(cost, 8), "funding": round(fund, 8),
           "settled": settled, "net": round(equity - 1, 8)}
    return {"row": row, "growth": equity, "trades": trades,
            "held": {s: n / equity for s, n in pos.items()} if equity > 0 else {}}


def replay(coins: Dict[str, Coin], weeks: List[int], target: Target, fee_bps: float, slip_bps: float,
           cache: Optional[Dict[str, Any]] = None, salt: str = "",
           save: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Compounding replay over the rebalances in weeks (the last one only closes). target(scores) -> weights (fraction
    of equity, signed) or None (flat). Positions drift with price and are resized to target at each rebalance.
    With a cache ({key: week result}), a week whose key is there is not recomputed. The key holds salt (code version,
    costs, universe, which replay), the positions handed in and every file the week reads, so a changed file or an
    earlier week that changed recomputes it; a week that read a failed file is never cached. "cache" in the result is
    what this run used; save(it) runs every SAVE_EVERY computed weeks, so a stopped run resumes."""
    side = (fee_bps + slip_bps) / 1e4
    equity, held, rows, trades, computed, used = 1.0, {}, [], 0, 0, {}
    for t, nxt in zip(weeks, weeks[1:]):
        end = nxt == weeks[-1]
        key = got = None
        if cache is not None:
            lo, hi = t - (LOOKBACK + 1) * DAY - bc.MONTH_MS, nxt + DELAY + MAX_WAIT   # with the month before: PREV
            key = hashlib.sha256(json.dumps([salt, t, nxt, end, sorted(held.items()),
                                             [c.stamp(lo, hi) for _, c in sorted(coins.items())]]).encode()).hexdigest()
            got = cache.get(key)
            if not (isinstance(got, dict) and {"row", "growth", "trades", "held"} <= set(got)):   # a damaged entry
                got = None
        if got is None:
            got = week(coins, t, nxt, end, held, target, side)
            computed += 1
            if key and any(c.broke(lo, hi) for c in coins.values()):
                key = None
            if key:
                used[key] = got
            if save and computed % SAVE_EVERY == 0:
                save(used)
        elif key:
            used[key] = got
        rows.append(got["row"])
        trades += got["trades"]
        held = got["held"]
        equity *= got["growth"]
        if equity <= 0:   # wiped out: nothing left to trade
            break
    return {"rows": rows, "equity": equity, "trades": trades, "computed": computed, "cache": used}


def _day(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def drawdown(nets: List[float]) -> float:
    peak, eq, worst = 1.0, 1.0, 0.0
    for r in nets:
        eq *= 1 + r
        peak = max(peak, eq)
        worst = max(worst, 1 - eq / peak)
    return worst


def versus(main: List[Dict[str, Any]], ctrl: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Weekly after-cost net differences (strategy minus control), one per main row ("weekly", for B250's chance
    test), in total and per block of BLOCK weeks. A control wiped out earlier holds nothing after: net 0 then."""
    nets = [b["net"] for b in ctrl[:len(main)]] + [0.0] * (len(main) - len(ctrl))
    diff = [(a["week"], round(a["net"] - n, 8)) for a, n in zip(main, nets)]
    blocks = [{"from": diff[i][0], "to": diff[min(i + BLOCK, len(diff)) - 1][0], "weeks": len(diff[i:i + BLOCK]),
               "diff_total": round(sum(d for _, d in diff[i:i + BLOCK]), 8)} for i in range(0, len(diff), BLOCK)]
    return {"diff_total": round(sum(d for _, d in diff), 8), "weeks_better": sum(d > 0 for _, d in diff),
            "weeks": len(diff), "weekly": [d for _, d in diff], "blocks": blocks}


def full_universe(klines: Path, listed: Dict[str, List[int]], lo: int, hi: int) -> bool:
    """B156's point-in-time universe is here: some perpetual delisted in [lo, hi) is dated, and every perpetual listed
    in that window has daily and minute candles."""
    inside = [s for s, (on, off) in listed.items() if on < hi and off > lo]
    return (any(listed[s][1] <= time.time() * 1000 for s in inside)
            and all(bc.files(klines, s, "1d") and bc.files(klines, s, "1m") for s in inside))


def version() -> str:
    """This code and the readers it uses (a reader change can change what a file holds for the replay)."""
    h = hashlib.sha256()
    for f in (__file__, bc.__file__, xi.__file__):
        h.update(Path(f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def run(klines: Path, data: Path, out: Path, start: str = "", end: str = "", fee_bps: float = 5.0,
        slip_bps: float = 2.0, symbols: Optional[List[str]] = None) -> Dict[str, Any]:
    """Replay ADAPTED_ID and its controls over [start, end) months (default: all candles here); write the contract."""
    listed = bc.listed(klines)
    names = symbols or sorted(p.name for p in Path(klines).iterdir() if bc.files(klines, p.name, "1d"))
    ends = [(f[0][0], f[-1][0]) for f in (bc.files(klines, s, "1d") for s in names) if f]   # only the first and last month
    spans = [(a[0]["ts"], b[-1]["ts"]) for s, (m0, m1) in zip(names, ends)
             for a, b in [(bc.load(klines, s, "1d", m0, m0 + bc.MONTH_MS), bc.load(klines, s, "1d", m1, m1 + bc.MONTH_MS))]
             if a and b]
    if not spans:
        raise SystemExit("B249: no daily candles here; nothing to replay.")
    lo = bc.month_ms(start) if start else min(a for a, _ in spans) + (LOOKBACK + 1) * DAY
    hi = bc.month_ms(end) if end else max(b for _, b in spans) + DAY
    weeks = mondays(lo, hi)
    if len(weeks) < 2:
        raise SystemExit("B249: under two rebalances in the window; nothing to replay.")
    coins = {s: Coin(klines, data, s, listed, [t + DELAY for t in weeks]) for s in names}
    full = symbols is None and full_universe(klines, listed, weeks[0], weeks[-1])
    store = Path(out) / f"{ADAPTED_ID}.cache"   # not .json: B250 reads the folder's *.json reports
    try:
        cache = json.loads(store.read_text(encoding="utf-8"))
        cache = cache if isinstance(cache, dict) else {}
    except (OSError, ValueError):   # none yet or damaged: every week is computed
        cache = {}
    salt = json.dumps([version(), fee_bps, slip_bps, names, os.environ.get(bc.DAILY) == "1"])   # DAILY: provisional zips
    targets = {ADAPTED_ID: lambda sc: (lambda lg: matched(*lg) if lg else None)(legs(sc)), "no-trade": lambda sc: None,
               "equal-weight long-only": lambda sc: {s: 1 / len(sc) for s in sc}}
    Path(out).mkdir(parents=True, exist_ok=True)
    runs: Dict[str, Any] = {}
    for k, f in targets.items():
        done = {key: v for r in runs.values() for key, v in r["cache"].items()}
        runs[k] = replay(coins, weeks, f, fee_bps, slip_bps, cache, salt + k,
                         lambda used: atomic_write(store, json.dumps({**cache, **done, **used})))
    main, ctrls = runs.pop(ADAPTED_ID), runs
    rows = main["rows"]
    nets = [r["net"] for r in rows]
    report = {
        "strategy_id": ADAPTED_ID, "version": version(), "source": SOURCE,
        "state": "replay-only" if full else "subset smoke test",
        "source_variant": {"id": SOURCE_ID, "state": "not run: no point-in-time market cap is kept here"},
        # frozen: a weekly basket has no one-to-one replay/paper match yet (fills, rebalances, closes under one budget),
        # so it is never a Demo account in this release and never Live (B240 follow-one-best, B190/B179 router)
        "demo_only": True, "live_eligible": False, "built": "replay",
        "universe": {"description": ("B156 point-in-time USDT perpetuals (Binance archive, delisted ones included)" if full
                                     else f"subset of {len(coins)} coins with candles here; not the point-in-time "
                                          "universe, never full-universe evidence"),
                     "per_week": [{"week": r["week"], "eligible": r["eligible"], "dropped": r["dropped"]} for r in rows]},
        "window": {"from": _day(weeks[0]), "to": _day(weeks[-1])},
        "costs": {"fee_bps": fee_bps, "slip_bps": slip_bps, "funding": "actual"},
        "controls": list(CONTROLS), "units": "fraction of equity; weekly nets compound",
        "trades": main["trades"], "net_total": round(main["equity"] - 1, 8),
        "net_per_week": round(sum(nets) / len(nets), 8) if nets else 0.0,
        "max_drawdown": round(drawdown(nets), 8), "weeks": len(rows),
        "flat_weeks": sum(r["flat"] for r in rows), "turnover": round(sum(r["turnover"] for r in rows), 6),
        "weekly": rows, "weeks_computed": main["computed"],
        "control_diffs": {k: versus(rows, v["rows"]) for k, v in ctrls.items()},
        "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write(store, json.dumps({k: v for r in (main, *ctrls.values()) for k, v in r["cache"].items()}))
    atomic_write(Path(out) / f"{ADAPTED_ID}.json", json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--start", default="", help="first month YYYY-MM (default: all candles here)")
    ap.add_argument("--end", default="", help="month to stop before, YYYY-MM")
    ap.add_argument("--fee-bps", type=float, default=5.0, help="taker fee per side (OKX: 0.05%%)")
    ap.add_argument("--slip-bps", type=float, default=2.0, help="spread + slippage per side")
    a = ap.parse_args(argv)
    root = Path(a.root)
    r = run(root / "data" / "klines", root / "data", root / "logs" / "training" / "research", a.start, a.end,
            a.fee_bps, a.slip_bps)
    print(f"B249 {r['strategy_id']} ({r['state']}): {r['weeks']} weeks {r['window']['from']} to {r['window']['to']}, "
          f"net {r['net_total']:+.2%}, max drawdown {r['max_drawdown']:.2%}, {r['flat_weeks']} flat weeks; "
          f"{SOURCE_ID} not run (no point-in-time market cap).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
