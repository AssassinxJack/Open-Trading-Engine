"""Live's executable
view of the replay.

    .venv\\Scripts\\python.exe tools\\executable.py      writes logs\\training\\executable.json and executable.txt

The replay table (trades_*.csv.gz) labels every signal on its own: no cap on open positions, and a second label on a
coin whose first trade is still open counts as one more trade. Live takes at most risk.max_positions at once (the value
Live ran with, from its newest start line in logs/live; config's default 3 only when Live never started), one per market,
the best score first (bot.py), and sizes each inside its cap ladder (sizing.py). Here the
same labels go through Live's rules, one strategy at a time (Live runs the strategy picked at Start), in time order:
  - executable: at its decision fewer than MAX_POS of that strategy's executable trades are still open and none is on
    its coin; at the same minute the higher raw score goes first;
  - overlap weight: 1 / the labels of the same strategy and coin whose hold overlaps it, itself included: five labels
    stacked on one move weigh one trade together; the weights added up are the effective count.
The cap ladder sets a position's size, never which label is taken or its result in bps, so it changes nothing here.
Per strategy, the raw view, the weighted mean and the executable view, each after the fixed and after the simulated
costs, with the chance test's 7-day range (tools/bootstrap.py, B32) and U28's label against zero. Only the simulated row
may say credible negative (the Analyst, B152-ledger.md Q1: the fixed costs are the kinder ones).
shortcut: Live's 0.60 score cut, its cost filters and its cooldown are not in the table's columns, so the view keeps
every label they would have left; add them when the table carries Live's final score.
A report only: it learns, tunes and chooses nothing.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402   one safe write with the Windows retry
from config import DEFAULTS  # noqa: E402
import bootstrap  # noqa: E402
import train_all_strategies as ta  # noqa: E402

MAX_POS = int(DEFAULTS["risk"]["max_positions"])   # config's default: only when Live's own value is not known
COLS = ("strategy", "symbol", "decision_ms", "hold_min", "raw_score", "net_bps", "net_sim_bps")
WEEK_MS, WEEKS = 7 * 86_400_000, 8   # U28: 8 distinct 7-day blocks before a range may say more than "inconclusive"
RAW_VIEW = bootstrap.RAW_VIEW   # what every test and report on the replay states about the labels it read


def load(table: Path) -> Dict[str, Any]:
    """The columns the view needs, as arrays, for the trades with a result, in the
    table's order: strategy (its number in ta.STRATEGIES), coin (a number), ts, hold_min, score, net, sim."""
    import numpy as np
    p, got = ta._fresh_parquet(table), None
    if p is not None:
        import pyarrow.parquet as pq
        if set(COLS) <= set(pq.read_schema(p).names):
            t = pq.read_table(p, columns=list(COLS))
            got = {c: t.column(c).to_numpy(zero_copy_only=False) for c in COLS}
    if got is None:
        rows: Dict[str, List[Any]] = {c: [] for c in COLS}
        num = lambda v: float(v) if v else math.nan  # noqa: E731
        with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh)
            col = {n: j for j, n in enumerate(next(rd, []))}
            at = [col.get(c) for c in COLS]
            for row in rd:
                for c, j in zip(COLS, at):
                    rows[c].append(row[j] if c in ("strategy", "symbol") else num(row[j]) if j is not None else math.nan)
        got = {c: np.asarray(v, dtype=object if c in ("strategy", "symbol") else float) for c, v in rows.items()}
    ts = np.asarray(got["decision_ms"], dtype=float)
    keep = ~np.isnan(np.asarray(got["net_bps"], dtype=float))
    code = {s: k for k, s in enumerate(ta.STRATEGIES)}
    names, coin = np.unique(np.asarray(got["symbol"], dtype=str)[keep], return_inverse=True)
    return {"strategy": np.asarray([code.get(str(s), len(ta.STRATEGIES)) for s in got["strategy"][keep]], dtype=np.int64),
            "coin": coin.astype(np.int64), "coins": [str(n) for n in names], "ts": ts[keep].astype(np.int64),
            "hold_min": np.asarray(got["hold_min"], dtype=float)[keep], "score": np.asarray(got["raw_score"], dtype=float)[keep],
            "net": np.asarray(got["net_bps"], dtype=float)[keep], "sim": np.asarray(got["net_sim_bps"], dtype=float)[keep]}


def ends(ts, hold_min):
    """When each label's trade closed: its decision plus its hold, at least one minute."""
    import numpy as np
    return ts + (np.maximum(np.nan_to_num(hold_min, nan=1.0), 1.0) * 60_000).astype(np.int64)


def view(strat, coin, ts, end, score, max_pos: int = MAX_POS, side=None):
    """Live's rules on the labels, each strategy on its own: a mask of the executable ones (see the module text).
    side: 1 long, -1 short, 0 not known; then also at most limits.MAX_ONE_WAY one way, where 0 counts as the same."""
    import numpy as np
    from engine.risk.limits import MAX_ONE_WAY
    side = np.zeros(len(ts), dtype=np.int8) if (free := side is None) else np.asarray(side)
    order = np.lexsort((-np.nan_to_num(score, nan=-np.inf), ts, strat))
    keep = np.zeros(len(ts), dtype=bool)
    cur, held, coins = None, [], set()
    for i, s, t, e, c, d in zip(order.tolist(), strat[order].tolist(), ts[order].tolist(), end[order].tolist(),
                                coin[order].tolist(), side[order].tolist()):
        if s != cur:
            cur, held, coins = s, [], set()
        while held and held[0][0] <= t:   # closed before this decision
            coins.discard(heapq.heappop(held)[1])
        if (len(held) < max_pos and c not in coins
                and (free or sum(d == o or not d or not o for *_, o in held) < MAX_ONE_WAY)):
            keep[i] = True
            heapq.heappush(held, (e, c, d))
            coins.add(c)
    return keep


def overlap_weight(strat, coin, ts, end):
    """1 / the labels of the same strategy and coin whose hold overlaps this one's, itself included."""
    import numpy as np
    key = strat * 1_000_000 + coin
    order = np.lexsort((ts, key))
    cut = np.flatnonzero(np.diff(key[order])) + 1
    w = np.empty(len(ts))
    for idx in np.split(order, cut):
        s, e = ts[idx], end[idx]   # s is in time order already
        n = np.searchsorted(s, e, "left") - np.searchsorted(np.sort(e), s, "right")
        w[idx] = 1.0 / np.maximum(n, 1)
    return w


def weighted_chance(ts, x, w) -> Dict[str, Any]:
    """The chance test's way (bootstrap.N draws of whole 7-day blocks, its seed), always on 7-day blocks (U28), on the
    weighted mean sum(w * x) / sum(w) of the drawn blocks; w = 1 for every trade is the plain mean. n: the weights added
    up (the effective count)."""
    import numpy as np
    block = np.unique(ts // WEEK_MS, return_inverse=True)[1]
    sx, sw = np.bincount(block, w * x), np.bincount(block, w)
    pick = np.random.default_rng(bootstrap.SEED).integers(0, len(sx), size=(bootstrap.N, len(sx)))
    means = sx[pick].sum(axis=1) / sw[pick].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    r = lambda v: round(float(v), 4)  # noqa: E731
    return {"n": round(float(w.sum()), 1), "blocks": int(len(sx)), "block_days": 7, "mean": r(sx.sum() / sw.sum()),
            "low": r(low), "high": r(high), "p": r((means <= 0).mean())}


def judged(ts, net, cost: str = "fixed", w=None, *, arm_trades=None) -> Dict[str, Any]:
    """The chance test's range on these trades and U28's label against zero, with why. cost: which costs net is after;
    w: the overlap weights (the weighted line), else every trade counts once."""
    import numpy as np
    import evidence

    ok = ~np.isnan(net)
    ts, net = ts[ok], net[ok]
    if not len(net):
        return {"n": 0, "weeks": 0, "mean": None, "low": None, "high": None, "p": None, "label": "inconclusive",
                "why": "no trades"}
    c = weighted_chance(ts, net, np.ones(len(net)) if w is None else w[ok])
    c["n"] = int(len(net)) if w is None else c["n"]
    c["all_zero"] = bool(not np.any(net))
    if arm_trades is not None:
        c["arm_trades"] = arm_trades
    label, why = evidence.label(evidence.line("executability", "", c, cost_column=cost), None)
    if why == "above zero, but not on trades after a freeze":
        why = "the range is above zero, before the cross-round correction (B152)"
    return {**c, "weeks": c["blocks"], "label": label, "why": why}


def live_max_positions(root: Path) -> Tuple[int, str]:
    """Live's own max positions and where it came from: the newest RUNNER start line of Live's log (bot.py writes the
    value it runs with there; the dashboard's /api/bots shows the same run); config's default when there is none.
    Never a settings file."""
    from dashboard_data import _last_start
    got = _last_start(Path(root) / "logs" / "live" / "decisions.jsonl").get("max_positions")
    try:
        if int(got) >= 1:
            return int(got), "Live's newest start line"
    except (TypeError, ValueError):
        pass
    return MAX_POS, "config's default: no Live start line"


def build(data: Dict[str, Any], max_pos: int = MAX_POS) -> Dict[str, Any]:
    import numpy as np
    end = ends(data["ts"], data["hold_min"])
    keep = view(data["strategy"], data["coin"], data["ts"], end, data["score"], max_pos)
    w = overlap_weight(data["strategy"], data["coin"], data["ts"], end)
    out = []
    for k, name in enumerate((*ta.STRATEGIES, "other")):
        mine = data["strategy"] == k
        if not mine.any():
            continue
        ex = mine & keep
        sim = lambda m: judged(data["ts"][m], data["sim"][m], "sim")  # noqa: E731
        out.append({"strategy": name,
                    "raw": {**judged(data["ts"][mine], data["net"][mine]), "sim": sim(mine)},
                    "weighted": {**judged(data["ts"][mine], data["net"][mine], "fixed", w[mine]),
                                 "sim": judged(data["ts"][mine], data["sim"][mine], "sim", w[mine]),
                                 "effective_n": round(float(w[mine].sum()), 1)},
                    "executable": {**judged(data["ts"][ex], data["net"][ex]), "sim": sim(ex),
                                   "share": round(float(ex.sum() / mine.sum()), 4)}})
    return {"max_positions": max_pos, "strategies": out, "trades": int(len(data["ts"])), "coins": len(data["coins"])}


def report(got: Dict[str, Any]) -> str:
    bps = lambda v: "-" if v is None else f"{v:+.1f}"  # noqa: E731
    say = lambda r: (f"{r['n']} trades, {bps(r['mean'])} bps (range {bps(r['low'])} to {bps(r['high'])}, {r['weeks']} weeks): "  # noqa: E731
                     f"{r['label']} ({r['why']})")
    lines = [f"LIVE'S EXECUTABLE VIEW OF THE REPLAY (B150), made {got['made']}",
             f"Table: {got['table']}, {got['trades']} trades on {got['coins']} coins.",
             f"Live's rules, one strategy at a time, in time order: at most {got['max_positions']} open ({got.get('max_positions_source', "config's default")}), one "
             "per coin, the higher raw score first at the same minute. The cap ladder sets sizes, not which trade is taken.",
             "Results per trade after the fixed and the simulated costs; the range is the chance test's 7-day range (B32); "
             "labels against zero (U28); only the simulated row may reject.",
             "Not in the view: Live's 0.60 score cut, its cost filters and its cooldown (the table has no column for them).", ""]
    for r in got["strategies"]:
        lines += [f"{r['strategy']}",
                  f"  raw view:        {say(r['raw'])}",
                  f"    simulated costs: {say(r['raw']['sim'])}",
                  f"  overlap-weighted: {say(r['weighted'])}; effective count {r['weighted']['effective_n']:,.0f} "
                  f"of {r['raw']['n']:,} labels",
                  f"    simulated costs: {say(r['weighted']['sim'])}",
                  f"  executable view: {say(r['executable'])}; {r['executable']['share']:.1%} of the labels",
                  f"    simulated costs: {say(r['executable']['sim'])}", ""]
    return "\n".join(lines + ["A report only: it learns, tunes and chooses nothing. This is not investment advice.", ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B150: Live's executable view of the replay table (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="", help="a trades_....csv.gz; default the newest whole one")
    a = ap.parse_args(argv)
    out = Path(a.root) / "logs" / "training"
    table = ta.newest_table(out, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    most, source = live_max_positions(a.root)
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, **build(load(table), most),
           "max_positions_source": source}
    atomic_write(out / "executable.json", json.dumps(got, indent=1))
    atomic_write(out / "executable.txt", report(got))
    print("Executable view (B150): " + "; ".join(
        f"{r['strategy']} {r['executable']['share']:.0%} of labels, "
        f"{'-' if r['executable']['mean'] is None else format(r['executable']['mean'], '+.1f')} bps"
        for r in got["strategies"]) + ". A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
