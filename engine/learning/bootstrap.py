"""The chance test. Is a result per trade more than luck?

    .venv\\Scripts\\python.exe tools\\bootstrap.py      writes logs\\training\\bootstrap.json and bootstrap.txt

chance(decision_ms, net) works on a list of per-trade net results and their decision times:
  - a block bootstrap: blocks of BLOCK_DAYS UTC days are drawn with replacement N times, with a fixed seed so every
    run gives the same answer. Trades close in time stay together, to preserve dependence across calendar days. Trades spread over less than SHORT_WEEKS weeks get blocks of
    SHORT_DAYS days, so there are enough blocks to draw.
  - n, the mean per trade, the 95% range of that mean, and p: the share of the draws whose mean is zero or below
  - the 95% worst drawdown: the trade order shuffled N times (Monte Carlo); the fall of the running sum from its top
The walk-forward test, the champion test and the final exam call it on the trades they took and keep its answer next
to their own numbers ("chance"). This script gathers those and adds every paper lab account, from its closed trades
(logs/paper_lab/trades.jsonl, in dollars). The automatic round runs it after the final exam. The learning ledger calls a row proved only when p < P as well.
A report only: it learns, tunes and chooses nothing. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
N, SEED, P = 10_000, 32, 0.05
# tools/executable.py states the same (it imports this file, so the words live here too)
RAW_VIEW = ("View: raw labels (every signal on its own: no cap on open positions, a second label on a coin still held "
            "counts too); Live's executable view is in executable.txt (B150).")
DAY_MS = 86_400_000
BLOCK_DAYS, SHORT_DAYS, SHORT_WEEKS = 7, 3, 26
CELLS = 2_000_000   # numbers held at once while shuffling: about 16 MB


def risk_scores(decision_ms, net) -> Dict[str, Any]:
    """B86, in the unit of `net`, the trades in time order: the share won, the profit factor (all won / all lost; None
    when nothing was lost), the longest losing streak, and worst5: the average of the worst 5% of trades (at least
    one). At 10x the streak and the tail decide when a loss limit stops Live: a positive mean with a fat tail is a trap."""
    import numpy as np
    ms, x = np.asarray(decision_ms, dtype=np.int64), np.asarray(net, dtype=float)
    if not len(x):
        return {"win_rate": None, "profit_factor": None, "losing_streak": None, "worst5": None}
    x = x[np.argsort(ms, kind="stable")]
    lost = -x[x < 0].sum()
    run = best = 0
    for v in (x < 0).tolist():
        run = run + 1 if v else 0
        best = max(best, run)
    k = max(1, math.ceil(0.05 * len(x)))
    return {"win_rate": round(float((x > 0).mean()), 4), "profit_factor": round(float(x[x > 0].sum() / lost), 3) if lost else None,
            "losing_streak": best, "worst5": round(float(np.sort(x)[:k].mean()), 4)}


def chance(decision_ms, net, draws: int = N, seed: int = SEED, drawdown: bool = True,
           block_days: int | None = None) -> Dict[str, Any]:
    """n, blocks, block_days, mean, its 95% range (low, high), p and the 95% worst drawdown, in the unit of `net`; and
    B86's risk scores. drawdown=False skips the shuffles (slow on many trades): drawdown95 is None then. block_days: this block length whatever the span (U28's verdicts use 7-day blocks); None: the rule above."""
    import numpy as np
    ms, x = np.asarray(decision_ms, dtype=np.int64), np.asarray(net, dtype=float)
    if not len(x):
        return {"n": 0, "blocks": 0, "block_days": None, "mean": None, "low": None, "high": None, "p": None, "drawdown95": None,
                **risk_scores(ms, x)}
    rng = np.random.default_rng(seed)
    size = block_days or (BLOCK_DAYS if ms.max() - ms.min() >= SHORT_WEEKS * 7 * DAY_MS else SHORT_DAYS)
    day = np.unique(ms // (size * DAY_MS), return_inverse=True)[1]
    sums, counts = np.bincount(day, x), np.bincount(day)
    means, rows = np.empty(draws), max(1, CELLS // len(sums))
    for k in range(0, draws, rows):
        pick = rng.integers(0, len(sums), size=(min(rows, draws - k), len(sums)))
        means[k:k + len(pick)] = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    falls, rows = np.empty(draws), max(1, CELLS // len(x))
    for k in range(0, draws if drawdown else 0, rows):
        run = np.cumsum(rng.permuted(np.tile(x, (min(rows, draws - k), 1)), axis=1), axis=1)
        top = np.maximum(np.maximum.accumulate(run, axis=1), 0.0)   # the running sum starts at zero
        falls[k:k + len(run)] = (top - run).max(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"n": int(len(x)), "blocks": int(len(sums)), "block_days": size, "mean": r(x.mean()), "low": r(low), "high": r(high),
            "p": r((means <= 0).mean()), "all_zero": bool(not np.any(x)), "drawdown95": r(np.percentile(falls, 95)) if drawdown else None,
            **risk_scores(ms, x)}


SPOT_ENOUGH = 300   # trades in a market situation before it can be a weak spot (rule_test.MIN_TRADES)


def situation(row: List[str], at: Dict[str, int], bands: tuple) -> int:
    """The market situation at a trade's decision, as the adaptation test names them: BTC's own move over
    30 days (rising, falling, sideways) x calm or wild; -1 where the table does not tell. bands: (UP, DOWN, WILD_AT)."""
    up, down, wild_at = bands
    try:
        trend = float(row[at["btc_30d_pct"]]) * float(row[at["side"]])   # the table holds it in the trade's direction
        wild = float(row[at["btc_wild"]])
    except (KeyError, IndexError, ValueError):
        return -1
    if trend != trend or wild != wild:   # NaN
        return -1
    return (0 if trend > up else 1 if trend < down else 2) * 2 + int(wild >= wild_at)


def weak_spot(ms, net, spots) -> Dict[str, Any] | None:
    """A strategy's market situation with the worst mean per trade over SPOT_ENOUGH or more trades, when that mean
    is a loss, with B32's chance test of it: p is how often luck alone gives no loss there. None: no losing situation."""
    import numpy as np
    from adaptation import MOODS, TRENDS
    ms, net, spots = np.asarray(ms, dtype=np.int64), np.asarray(net, dtype=float), np.asarray(spots)
    worst = min(((float(net[spots == c].mean()), int(c)) for c in np.unique(spots)
                 if c >= 0 and (spots == c).sum() >= SPOT_ENOUGH), default=None)
    if worst is None or worst[0] >= 0:
        return None
    here = spots == worst[1]
    return {"situation": f"{TRENDS[worst[1] // 2]}, {MOODS[worst[1] % 2]}", "n": int(here.sum()), "mean": round(worst[0], 2),
            "p": chance(ms[here], -net[here], drawdown=False)["p"]}


def strategies(table: Path) -> List[Dict[str, Any]]:
    """Per strategy of the replay table: its trades, mean and
    risk scores, in bps. Not the chance test itself: shuffling millions of trades 10,000 times would take hours.
    and its weak spot (weak_spot)."""
    import csv
    import gzip
    from array import array
    from adaptation import DOWN, UP, WILD_AT
    by: Dict[str, tuple] = {}
    with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd, [])
        when, result = head.index("decision_ms"), head.index("net_bps")
        at = {c: head.index(c) for c in ("btc_30d_pct", "side", "btc_wild") if c in head}
        bands = (UP, DOWN, WILD_AT)
        for row in rd:
            if not row[result]:
                continue
            t = int(float(row[when]))
            ms, net, spots = by.setdefault(row[0], (array("q"), array("d"), array("b")))
            ms.append(t)
            net.append(float(row[result]))
            spots.append(situation(row, at, bands))
    return [{"source": "strategy", "name": s, "unit": "bps", "n": len(net), "mean": round(sum(net) / len(net), 4),
             "p": None, "drawdown95": None, **risk_scores(ms, net), "weak_spot": weak_spot(ms, net, spots)}
            for s, (ms, net, spots) in sorted(by.items()) if len(net)]


def proposals(rows: List[Dict[str, Any]]) -> str:
    """Logs/training/proposals.md: one line per strategy with a weak spot, and the test that would check it."""
    out = [f"# Proposals (B88), made {time.strftime('%Y-%m-%d %H:%M')}", "",
           "Rule-based, from the newest replay table: per strategy the market situation where it lost most per trade "
           f"(at least {SPOT_ENOUGH} trades). It changes nothing: open an issue on GitHub to suggest a test. "
           "Not investment advice.", ""]
    for r in rows:
        w = r.get("weak_spot")
        if w:
            out.append(f"- {r['name']}: worst in {w['situation']} markets, {w['mean'] / 100:+.2f}% per trade over {w['n']} "
                       f"trades (chance test p {w['p']:.3f}). Test to try: {r['name']} without {w['situation']} markets, "
                       "in the rule test and then the paper lab.")
    if len(out) == 4:
        out.append("- No strategy has a losing situation with enough trades.")
    return "\n".join(out) + "\n"


def paper(path: Path) -> Dict[str, Dict[str, Any]]:
    """Per paper account: its closed trades' chance, in dollars, by the time each closed, on 7-day blocks (B315: a
    trade without a close has no result; a few days of trades are one block, never several 3-day ones)."""
    trades: Dict[str, List[tuple]] = {}
    try:
        rows = list(read_jsonl(path))
    except OSError:
        return {}
    for t in rows:
        try:
            if t.get("closed_ms") and t.get("net") is not None:
                trades.setdefault(str(t["account"]), []).append((int(t["closed_ms"]), float(t["net"])))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue   # a line cut off by a stop
    return {a: chance([m for m, _n in v], [n for _m, n in v], block_days=BLOCK_DAYS) for a, v in sorted(trades.items())}


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def gather(root: Path, rule: str) -> List[Dict[str, Any]]:
    """Every chance the other steps kept, and the paper accounts': {source, name, unit, ...chance}."""
    root = Path(root)
    models, train = root / "models", root / "logs" / "training"
    rows = []
    add = lambda source, name, got, unit="bps": got and rows.append({"source": source, "name": name, "unit": unit, **got})  # noqa: E731
    wf = _read(train / "walk_forward.json")
    for kind, v in (wf.get("models") or {}).items():
        add("walk-forward", kind, v.get("chance"))
    arf = sorted((models / "arf").glob(f"arf_{rule}_[0-9]*.json"))
    for meta in [models / f"lightgbm_all_{rule}.json", *sorted((models / "challengers").glob(f"*_{rule}.json")), *arf[-1:]]:
        got = _read(meta)
        add("champion test", meta.stem, (got.get("champion_test") or {}).get("chance"))
        add("final exam", meta.stem, (got.get("final_exam") or {}).get("chance"))
    for account, got in paper(root / "logs" / "paper_lab" / "trades.jsonl").items():
        add("paper", account, got, "USD")
    return rows


def _amount(v, unit: str) -> str:
    return "-" if v is None else f"{v:+,.2f} $" if unit == "USD" else f"{v / 100:+.2f}%"


def report(got: Dict[str, Any]) -> str:
    line = lambda a, b, c, d, e, f, g, h, i, j: f"  {a:<46}{b:>7}{c:>6}{d:>12}  {e:<23}{f:>6}  {g:<19}{h:>8}{i:>8}  {j}"  # noqa: E731
    dash = lambda v, fmt: "-" if v is None else fmt(v)  # noqa: E731
    return "\n".join([
        f"CHANCE TEST (B32), made {got['made']}",
        f"Per trade after costs. Blocks of {BLOCK_DAYS} days ({SHORT_DAYS} when the trades span under {SHORT_WEEKS} weeks) are "
        f"drawn with replacement {got['draws']:,} times (seed {got['seed']}).",
        "p = the share of those draws with a mean of zero or below: how often luck alone could give this result.",
        "Replay rows (walk-forward, champion test, final exam): " + RAW_VIEW[0].lower() + RAW_VIEW[1:],
        "Paper rows: the paper lab's own closed trades, under its own rules, on 7-day blocks by their close (B315).",
        "",
        line("what", "trades", "blocks", "per trade", "95% range of the mean", "p", "95% worst drawdown",
             "profit", "losing", "worst 5% of trades (B86)"),
        line("", "", "", "", "", "", "", "factor", "streak", ""),
        *(line(f"{r['source']}: {r['name']}"[:45], r["n"], dash(r.get("blocks"), str), _amount(r["mean"], r["unit"]),
               f"{_amount(r.get('low'), r['unit'])} to {_amount(r.get('high'), r['unit'])}" if r.get("low") is not None else "-",
               dash(r["p"], lambda v: f"{v:.3f}"), _amount(-r["drawdown95"] if r["drawdown95"] is not None else None, r["unit"]),
               dash(r.get("profit_factor"), lambda v: f"{v:.2f}"), dash(r.get("losing_streak"), str),
               _amount(r.get("worst5"), r["unit"]))
          for r in got["rows"]),
        "",
        "NOTES",
        f"  - The learning ledger calls a row proved only with p under {P} as well as its other rule.",
        "  - The drawdown is the fall of the summed results per trade, with the trades in a shuffled order; 95% of the",
        "    shuffles fell less. Paper accounts in dollars from $1000; the rest in % per trade.",
        "  - B86: profit factor = all won / all lost (- when nothing was lost); losing streak = the most losses in a row,",
        "    in time order; worst 5% = the average of the worst 5% of trades. Strategy rows: every trade of the newest",
        "    replay table, without the chance test, which would take hours on them.",
        "  - A report only: it changes nothing. This is not investment advice.",
        ""])


def run(root: Path) -> Dict[str, Any]:
    """Writes logs/training/bootstrap.json and bootstrap.txt; returns what it wrote."""
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    import train_all_strategies as ta
    train = Path(root) / "logs" / "training"
    table = ta.newest_table(train)
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "draws": N, "seed": SEED, "p_max": P,
           "rows": gather(root, ta.rule_of(table) if table else "auto_bodem") + (strategies(table) if table else [])}
    train.mkdir(parents=True, exist_ok=True)
    atomic_write(train / "bootstrap.json", json.dumps(got, indent=1))
    atomic_write(train / "proposals.md", proposals([r for r in got["rows"] if r["source"] == "strategy"]))
    atomic_write((train / "bootstrap.txt"), report(got))
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The chance test of every result the training and the paper lab kept.")
    ap.add_argument("--root", type=Path, default=ROOT)
    got = run(ap.parse_args(argv).root)
    print(report(got), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
