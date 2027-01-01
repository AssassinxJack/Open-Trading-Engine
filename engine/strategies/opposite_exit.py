"""Close a trade at the first qualifying
opposite signal, against keeping it. TRAINING ONLY: nothing here reaches Live or Demo, and no exit, entry, size,
leverage or risk value changes.

    .venv\\Scripts\\python.exe tools\\opposite_exit.py

On the SAME trades of the outcome table (tools/outcomes.py, B164a), per exit Live offers (outcomes.TODAY):
  A = keep: the stored trade as the frozen exit made it (the baseline);
  B = close at the first qualifying opposite signal before A's own exit (A's exchange stop stays until then), at that
      signal's decision price (its stored fill price, the "open" column) with the round's costs: the fixed round trip
      and the funding paid (the coin's settlements, else the flat rate), and the simulated costs of fill_sim.costs_of
      with the round's calibration (a market exit: no stop slip).
A qualifying opposite signal: a row of the outcome table of the same coin, the same strategy and the same exit variant,
on the other side (the replay took it as an entry: the same signals and the same filters as the trades), decided after
the trade's decision and before its exit under A.
Episodes (one position per market, as Live): per coin and strategy, a stored trade counts only when the previous counted
one has ended under A ("its market has a position" skips the rest). Every opposite signal inside one episode is that one
episode: B acts at the first, the others are counted, never scored again. A trade whose A exit did not finish
(outcomes.UNFINISHED) is no result and is left out.
Regimes (written down for the report; a label after the fact, never a decision input): the coin's 1h closes, the move
over the 24 h before the decision and over the 24 h after it. sideways: the move after under MOVE (2%) either way;
reversal: the move before at least MOVE and the move after at least MOVE the other way; rally: every other move after of
at least MOVE. unknown: no 1h candles around it.
Judged only after the simulated costs, on the paired gain B - A of the episodes where B acted (7-day blocks,
tools/bootstrap.py), as a line in the B152 ledger (tools/evidence.py: one cumulative list, the many-tests q):
  history      episodes decided before the rule's freeze (the first run of this code): a parameter-free rule fits
               nothing, but the idea came from looking, so B152 can never call it credible (not after a freeze);
  after freeze episodes decided after it: the line that may become credible.
Verdict per exit variant, the owner's three answers:
  PROVEN        the after-freeze line is B152's "credible positive" (whole range above zero, 8+ weeks, months, q after
                the many-tests correction), at least MIN_HALF affected episodes in each half of it, no regime
                significantly worse (its range entirely below zero) and B's worst drawdown not higher than A's;
                then the rule's record is registered as a frozen candidate (models/frozen.json) for B179/B190;
  REJECTED      at least MIN_HALF affected episodes in each half and the range includes zero or is below it (the gain is
                within costs and noise), on the history or after the freeze (only in-sample);
  INSUFFICIENT  everything else, with why.
one unproven Demo breakout account closes at the first opposite signal (tools/paper_lab.py). It never qualifies
for Live. The report says so.
Writes logs/training/opposite_exit.json and models/opposite_exit/<hash>.json (the freeze). No key, no orders, no
internet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np  # noqa: E402
from state import atomic_write  # noqa: E402
import binance_candles as bc  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import extra_inputs as xi  # noqa: E402
import outcomes as oc  # noqa: E402
import train_entry_model as tm  # noqa: E402

M1, HOUR = 60_000, 3_600_000
VARIANTS = oc.TODAY            # the exits Live offers
MIN_HALF = 300                 # affected episodes in each half before PROVEN or REJECTED
MOVE = 0.02                    # the regime's move over 24 h
HOME, STATUS = "opposite_exit", "opposite_exit.json"   # models/<HOME>/<hash>.json; logs/training/<STATUS>
O = {k: 5 + j for j, k in enumerate(oc.bt.OUTCOME)}
AT0 = 5 + len(oc.bt.OUTCOME)
OPEN = AT0 + oc.fs.AT.index("open")
ENGINE = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
DEMO = ("Demo runs one unproven breakout account that closes at the first opposite signal "
        "(tools/paper_lab.py); it never qualifies for Live")


def first_opposite_ms(entry_ms: int, end_ms: int, side: int, later) -> Optional[int]:
    """The first other-side signal strictly after entry_ms and before end_ms, or None. later is (ms, side) in time
    order. Training's episodes and Demo's paper account both call this."""
    for ms, d in later:
        if int(ms) >= end_ms:
            break
        if int(ms) > entry_ms and int(d) == -side:
            return int(ms)
    return None


FRESH_MS = 180_000   # paper_lab: a minute's 1m candles count as fresh this long (B309 fix: Live uses the same)


def signal_counts(action: str, has_exit: bool, candle_ms, now_ms: int) -> bool:
    """Demo's trade condition for a strategy's signal (paper_lab), which Live's opposite run asks too: a
    LONG or SHORT with an exit, on a 1m candle younger than FRESH_MS."""
    return action in ("LONG", "SHORT") and bool(has_exit) and candle_ms is not None and now_ms - int(candle_ms) < FRESH_MS


def closes_now(opened_ms: int, held: str, action: str, now_ms: int) -> bool:
    """Demo's opposite account and Live's opposite run (bot.py) ask this alike: does a qualifying signal of
    action ("LONG"/"SHORT") at now_ms close a held ("long"/"short") position opened at opened_ms?"""
    side, sign = (1 if held == "long" else -1), (1 if action == "LONG" else -1 if action == "SHORT" else 0)
    return bool(sign) and first_opposite_ms(int(opened_ms or 0), now_ms + 1, side, [(now_ms, sign)]) is not None


# ---------- the episodes of one coin and exit variant ----------
def _sim(cal, coin: str, r: list, net: float, stop: bool) -> float:
    return oc.fs.costs_of(cal, coin, dict(zip(oc.fs.AT, r[AT0:])), r[1], net, oc.COST, stop=stop)["net_sim_bps"]


def episodes(rows: List[list], coin: str, cal: Dict[str, Any], funding=None) -> List[Dict[str, Any]]:
    """One line per episode (outcome-store rows of one coin and variant, every strategy): when it was decided, its
    strategy and side, A's and B's net after the fixed and the simulated costs, whether B acted, and how many opposite
    signals came inside it (the first closes it under B; all are one episode)."""
    by: Dict[str, List[list]] = {}
    for r in rows:
        if not np.isfinite(_sim(cal, coin, r, r[3], False)):
            continue
        by.setdefault(r[0], []).append(r)
    out = []
    for strategy in sorted(by):
        rs = sorted(by[strategy], key=lambda r: int(r[2]))
        free = None
        for k, r in enumerate(rs):
            d, ms = int(r[1]), int(r[2])
            if (free is not None and ms < free) or r[4] in oc.UNFINISHED or not r[OPEN] > 0:
                continue
            end = ms + int(round(float(r[O["hold_min"]]) * M1))
            free = end
            opp = []
            for q in rs[k + 1:]:   # rows are in time order
                if int(q[2]) >= end:
                    break
                if int(q[2]) > ms and int(q[1]) == -d and q[OPEN] > 0:
                    opp.append(q)
            at_opp = first_opposite_ms(ms, end, d, [(int(q[2]), int(q[1])) for q in opp])
            if opp and at_opp != int(opp[0][2]):
                raise RuntimeError("opposite close time disagrees with the first opposite signal")
            a_fixed = float(r[3])
            e = {"entry": ms, "strategy": strategy, "d": d, "signals": len(opp), "acted": bool(opp),
                 "a_fixed": a_fixed, "a_sim": _sim(cal, coin, r, a_fixed, r[4] in oc.rs.STOPS)}
            if opp:
                q = opp[0]
                at = int(q[2])
                paid = tm.paid_funding(funding, "long" if d == 1 else "short", ms, at) if funding is not None else None
                b = d * (float(q[OPEN]) / float(r[OPEN]) - 1) * 1e4 - oc.COST - (
                    oc.FUNDING * ((at - ms) / HOUR) / 8 if paid is None else paid)
                # shortcut: the exit's simulated costs use the entry candle's numbers (spread, impact); use the
                # opposite signal's own candle if a variant shows the two differ much
                e.update(b_fixed=b, b_sim=_sim(cal, coin, r, b, False), exit_ms=at)
            else:
                e.update(b_fixed=a_fixed, b_sim=e["a_sim"], exit_ms=end)
            out.append(e)
    return out


def regime(ts: np.ndarray, c: np.ndarray, ms: int) -> str:
    """The coin's move over the 24 h before the decision and after it, from 1h closes (see the module's text)."""
    i = int(np.searchsorted(ts, ms))   # the first hour at or after the decision; c[i - 1] is the last one before it
    if i < 25 or i + 23 >= len(c) or ts[i + 23] - ts[i - 25] != 48 * HOUR:   # shortcut: a gap gives no label
        return "unknown"
    before, after = c[i - 1] / c[i - 25] - 1, c[i + 23] / c[i - 1] - 1
    if abs(after) < MOVE:
        return "sideways"
    return "reversal" if abs(before) >= MOVE and np.sign(before) != np.sign(after) else "rally"


# ---------- the judgement ----------
def _range(entry, diff) -> Dict[str, Any]:
    c = bootstrap.chance(entry, diff, drawdown=False, block_days=7) if len(diff) else {}
    return {"n": int(len(diff)), "mean_bps": c.get("mean"), "low_bps": c.get("low"), "high_bps": c.get("high"), "p": c.get("p")}


def drawdown(x) -> float:
    """The worst fall of the running sum, in bps (zero or below)."""
    s = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    return round(float((s - np.maximum.accumulate(s)).min()), 1)


def stats(ep: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One part's numbers: episodes, the affected ones per half, the paired gain after costs, per regime, drawdowns."""
    ep = sorted(ep, key=lambda e: e["entry"])
    if not ep:
        return {"episodes": 0, "affected": 0, "halves": [0, 0]}
    entry = np.asarray([e["entry"] for e in ep], dtype=np.int64)
    acted = np.asarray([e["acted"] for e in ep], dtype=bool)
    sim = np.asarray([e["b_sim"] - e["a_sim"] for e in ep])
    fixed = np.asarray([e["b_fixed"] - e["a_fixed"] for e in ep])
    mid = (int(entry.min()) + int(entry.max())) // 2
    reg = np.asarray([e.get("regime", "unknown") for e in ep])
    return {"episodes": len(ep), "affected": int(acted.sum()),
            "signals_inside": int(sum(e["signals"] for e in ep)),   # every opposite signal, each episode once
            "halves": [int((acted & (entry <= mid)).sum()), int((acted & (entry > mid)).sum())],
            "window": [int(entry.min()), int(entry.max())],
            "gain_sim": _range(entry[acted], sim[acted]),
            "gain_fixed_mean_bps": round(float(fixed[acted].mean()), 2) if acted.any() else None,
            "regimes": {k: _range(entry[acted & (reg == k)], sim[acted & (reg == k)])
                        for k in ("rally", "reversal", "sideways", "unknown")},
            "drawdown_a_bps": drawdown([e["a_sim"] for e in ep]), "drawdown_b_bps": drawdown([e["b_sim"] for e in ep]),
            "a_mean_bps": round(float(np.mean([e["a_sim"] for e in ep])), 2),
            "b_mean_bps": round(float(np.mean([e["b_sim"] for e in ep])), 2)}


def ledger_line(variant: str, meta: Dict[str, Any], ep: List[Dict[str, Any]], post: bool) -> Optional[Dict[str, Any]]:
    hit = sorted((e for e in ep if e["acted"]), key=lambda e: e["entry"])
    if not hit:
        return None
    entry = np.asarray([e["entry"] for e in hit], dtype=np.int64)
    diff = np.asarray([e["b_sim"] - e["a_sim"] for e in hit])
    chance = bootstrap.chance(entry, diff, drawdown=False, block_days=7)
    return evidence.line(f"opposite-signal close, {'after its freeze' if post else 'history'}",
                         f"B237 opposite-signal close ({variant}, {meta['hash']})", chance, code_hash=meta["hash"],
                         freeze_time=meta["freeze_ms"], data_window=[int(entry.min()), int(entry.max())],
                         post_freeze=post, cost_column="sim", months=evidence.months_of(entry, diff),
                         compared_to=f"keep: the frozen exit {variant}")


def verdict(hist: Dict[str, Any], post: Dict[str, Any], post_label: Optional[str]) -> tuple:
    """(PROVEN / REJECTED / INSUFFICIENT, why): the owner's thresholds (see the module's text)."""
    def enough(s):
        return min(s.get("halves") or [0]) >= MIN_HALF

    def within(s):
        low = (s.get("gain_sim") or {}).get("low_bps")
        return low is not None and low <= 0
    if post_label == "credible positive" and enough(post):
        worse = [k for k, r in post["regimes"].items() if r["high_bps"] is not None and r["high_bps"] < 0]
        if worse:
            return "INSUFFICIENT", f"credible after the freeze, but significantly worse in: {', '.join(worse)}"
        if post["drawdown_b_bps"] < post["drawdown_a_bps"]:
            return "INSUFFICIENT", "credible after the freeze, but its worst drawdown is higher than keep's"
        return "PROVEN", "credible positive after the freeze, both halves, every regime, drawdown not higher"
    if enough(post) and within(post):
        return "REJECTED", "after the freeze the gain is within costs and noise (only in-sample)"
    if enough(hist) and within(hist):
        return "REJECTED", "on the history the gain is within costs and noise"
    if post_label == "credible positive":
        return "INSUFFICIENT", f"credible after the freeze, but affected episodes per half {post['halves']} (needs {MIN_HALF})"
    if not enough(post):
        return "INSUFFICIENT", (f"after the freeze {post.get('halves', [0, 0])} affected episodes per half (needs {MIN_HALF}); "
                                f"history {hist.get('halves', [0, 0])}")
    return "INSUFFICIENT", f"after the freeze: B152 says {post_label}"


# ---------- the store, the freeze and the run ----------
def units(folder: Path, shown: set, train: Path, index=None) -> List[Path]:
    """One unit per month of one coin's variant folder: the newest whole one, else the newest published partial;
    the newest outcomes.MONTHS whole months, plus the running month."""
    by: Dict[str, List[Path]] = {}
    for f in oc.unit_files(train, folder, index, shown):
        by.setdefault(f.name[:7], []).append(f)
    out, whole = [], 0
    for month in sorted(by, reverse=True):
        full = [f for f in by[month] if not oc.partial(f)]
        part = [f for f in by[month] if oc.partial(f) and f.relative_to(train).as_posix() in shown]
        if full and whole < oc.MONTHS:
            out.append(full[-1])
            whole += 1
        elif part and not full:
            out.append(part[-1])
    return sorted(out)


def freeze(root: Path, variant: str, now_ms: int) -> Dict[str, Any]:
    """The rule's record for this variant, written once under its hash with the time of its first run."""
    h = hashlib.sha256(json.dumps([ENGINE, variant, MIN_HALF, MOVE, oc.COST, oc.FUNDING]).encode("utf-8")).hexdigest()[:16]
    path = Path(root) / "models" / HOME / f"{h}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    meta = {"hash": h, "freeze_ms": int(now_ms), "variant": variant, "engine": ENGINE,
            "rule": "close at the first qualifying opposite signal (same coin, strategy and variant, other side)"}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(meta, indent=1, sort_keys=True))
    return meta


def run(root: Path, now_ms: Optional[int] = None) -> Dict[str, Any]:
    root = Path(root)
    train, now = root / "logs" / "training", int(time.time() * 1000) if now_ms is None else int(now_ms)
    home, cal, shown, index = train / oc.HOME, oc.fs.load(train), oc.published(train), oc.unit_index(train)
    made = {"made": time.strftime("%Y-%m-%d %H:%M"), "engine": ENGINE, "min_half": MIN_HALF, "move": MOVE,
            "compares": "A keep (the frozen exit) against B close at the first qualifying opposite signal",
            "qualifying": "same coin, same strategy, same exit variant, other side, a row of the outcome table, decided "
                          "after the trade's decision and before its exit under A",
            "regimes": f"1h closes, 24 h before and after the decision: sideways |after| < {MOVE:.0%}; reversal |before| "
                       f">= {MOVE:.0%} and after the other way; rally the rest",
            "demo": DEMO, "variants": {}}
    coins = oc.scope_coins(train, index, shown)
    candles, data = root / "data" / "klines", root / "data"
    found: Dict[str, List[Dict[str, Any]]] = {v: [] for v in VARIANTS}
    for coin in coins:
        funding = xi.funding(data, coin) if data.is_dir() else None
        hours = None
        for v in VARIANTS:
            files = units(home / coin / oc.slug(v), shown, train, index)
            rows = [r for f in files for r in oc._cached_unit(f)]
            if not rows:
                continue
            ep = episodes(rows, coin, cal, funding)
            if hours is None:
                lo, hi = min(int(r[2]) for r in rows) - 2 * 86_400_000, max(int(r[2]) for r in rows) + 2 * 86_400_000
                h1 = bc.load(candles, coin, "1h", lo, hi)
                hours = (np.asarray([b["ts"] for b in h1], dtype=np.int64), np.asarray([b["c"] for b in h1], dtype=float))
            for e in ep:
                e["regime"] = regime(*hours, e["entry"])
                e["coin"] = coin
            found[v] += ep
    parts, lines = {}, []
    for v in VARIANTS:
        if not found[v]:
            made["variants"][v] = {"skipped": "no stored trades of this exit"}
            continue
        meta = freeze(root, v, now)
        hist = [e for e in found[v] if e["entry"] < meta["freeze_ms"]]
        post = [e for e in found[v] if e["entry"] >= meta["freeze_ms"]]
        mine = [x for x in (ledger_line(v, meta, hist, False), ledger_line(v, meta, post, True)) if x]
        parts[v] = (meta, {"hash": meta["hash"], "freeze_ms": meta["freeze_ms"], "history": stats(hist),
                           "after_freeze": stats(post)}, mine)
        lines += mine
    if lines:
        evidence.append(train, lines)
    last = {r.get("id"): r for r in evidence.read(train)}   # a line already held with the same result is not written again
    for v, (meta, got, mine) in parts.items():
        got["ledger"] = {("after" if x["post_freeze"] else "history"): (last.get(x["id"]) or {}).get("label") for x in mine}
        got["verdict"], got["why"] = verdict(got["history"], got["after_freeze"], got["ledger"].get("after"))
        if got["verdict"] == "PROVEN":
            got["candidate"] = evidence.freeze(root / "models", root / "models" / HOME / f"{meta['hash']}.json", now, train)
        made["variants"][v] = got
    atomic_write(train / STATUS, json.dumps(made, indent=1))
    return made


def said(made: Dict[str, Any]) -> str:
    out = ["B237 opposite-signal close against keep (Training only, after simulated costs):"]
    for v, g in made["variants"].items():
        if "skipped" in g:
            out.append(f"  {v}: {g['skipped']}")
            continue
        h, p = g["history"], g["after_freeze"]
        gain = (h.get("gain_sim") or {})
        out.append(f"  {v}: history {h['episodes']} episodes, {h['affected']} closed early (halves {h['halves']}), gain "
                   f"{gain.get('mean_bps')} bps [{gain.get('low_bps')}, {gain.get('high_bps')}]; after the freeze "
                   f"{p['affected']} closed early; {g['verdict']}: {g['why']}")
    out.append(f"  {DEMO}.")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B237: close on an opposite signal against keep (training only).")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    print(said(run(Path(a.root))), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
