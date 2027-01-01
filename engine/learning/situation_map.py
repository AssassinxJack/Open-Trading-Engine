"""The situation map. Which input or candidate column goes with a better or a worse result, and
where: per strategy, per market situation (B65: BTC over 30 days rising, falling or sideways x calm or wild) and per
coin group (BTC, ETH, the other coins), against four results: the trade's own net result after costs, and the coin's
move 5 minutes, 1 hour and 1 day after the decision, towards the trade (rule_test.FORWARD). On the newest replay
table (train_all_strategies.read). No new replay.

One test: a column's top third against its bottom third in one place (a strategy, alone or with one situation or one
coin group) for one result: the difference of the two means in bps, and its z. Both thirds need LEAST trades.
The luck guard. With thousands of tests some look strong by chance, so Benjamini-Hochberg keeps only the tests whose
p holds at a false share of Q (the many-tests correction). For the TOP strongest of those: B32's chance test on the
difference (day blocks: trades of the same days move together, which the z ignores), and the months in which the
difference had the same sign. Pairs: the PAIRS strongest columns for the trades' own result, two at a time within a
strategy, both in their better third against both in their worse third, with the same correction.
A report only: it changes no model, rule or bot. A column that holds up here still needs a B number, the rule test and
the paper lab. Writes logs/training/situation_map.json (the training page) and a report. Not investment advice.
shortcut: the finest cells (strategy x situation x coin group at once) are not tested: most hold too few trades.

  .venv\\Scripts\\python.exe tools\\situation_map.py
"""
from __future__ import annotations

import argparse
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
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import rule_test as rt  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from adaptation import DOWN, MOODS, TRENDS, UP, WILD_AT  # noqa: E402

LEAST, MONTH_LEAST = 300, 30   # trades in each third of a test, and of a month to count its sign
Q, TOP, PAIRS, SHOWN = 0.05, 30, 8, 15
TARGETS = ("net_bps", *rt.FORWARD)
SAID = {"net_bps": "the trade's result after costs", "fwd_5m_bps": "the coin 5 min later", "fwd_1h_bps": "the coin 1 h later",
        "fwd_1d_bps": "the coin 1 day later"}
GROUPS = ("BTC", "ETH", "other coins")


def columns() -> Tuple[str, ...]:
    """Every one-model input but the strategy and the side, and the rule test's candidate columns that are no input
    (B108: Coinalyze's, B107: the ETF flows)."""
    ins = [c for c in ta.INPUTS if c not in ("strategy", "side")]
    return (*ins, *(c for c in (*rt.CANDIDATES, *rt.COINALYZE, *rt.ETF, *rt.OPTIONS, *rt.ONCHAIN, *rt.WHALES, *rt.NEWS) if c not in ins))


def load(table: Path) -> Dict[str, Any]:
    import numpy as np
    cols = columns()
    data = ta.read(table, ("strategy", "side", *cols, "btc_wild", *rt.FORWARD))
    X, net, ts, strat = ta.arrays(data)
    at = {n: k for k, n in enumerate(data["inputs"])}
    code = np.array([0 if n.startswith("BTC") else 1 if n.startswith("ETH") else 2 for n in data["coin_names"]] or [2],
                    dtype=np.int8)
    group = code[np.frombuffer(data["coin"], dtype=np.uint16)] if len(ts) else np.zeros(0, dtype=np.int8)
    trend = X[:, at["btc_30d_pct"]] * X[:, at["side"]]   # the market's own move: the table holds it towards the trade
    wild = X[:, at["btc_wild"]]
    with np.errstate(invalid="ignore"):
        sit = np.where(np.isnan(trend) | np.isnan(wild), -1,
                       np.where(trend > UP, 0, np.where(trend < DOWN, 1, 2)) * 2 + (wild >= WILD_AT))
    y = {"net_bps": net, **{k: X[:, at[k]] for k in rt.FORWARD}}
    return {"X": X, "at": at, "cols": cols, "ts": ts, "strat": strat, "group": group, "sit": sit, "y": y}


def places(d: Dict[str, Any]) -> List[Tuple[Tuple[str, str, str], Any]]:
    """(strategy, market situation, coin group) and its rows: each strategy alone, with one situation, with one group."""
    import numpy as np
    out = []
    for s, name in enumerate(ta.STRATEGIES):
        base = d["strat"] == s
        if base.sum() < 2 * LEAST:
            continue
        out.append(((name, "all markets", "all coins"), np.flatnonzero(base)))
        out += [((name, f"{TRENDS[c // 2]}, {MOODS[c % 2]}", "all coins"), np.flatnonzero(base & (d["sit"] == c)))
                for c in range(6)]
        out += [((name, "all markets", g), np.flatnonzero(base & (d["group"] == k))) for k, g in enumerate(GROUPS)]
    return [(key, rows) for key, rows in out if len(rows) >= 2 * LEAST]


def thirds(x):
    """(top third, bottom third) masks of the known values of x, or None when they cannot be told apart."""
    import numpy as np
    known = ~np.isnan(x)
    if known.sum() < 3 * LEAST:
        return None
    lo, hi = np.quantile(x[known], [1 / 3, 2 / 3])
    if lo >= hi:
        return None
    return known & (x >= hi), known & (x <= lo)


def differ(a, b) -> Dict[str, Any] | None:
    """Mean of a minus mean of b, its z and two-sided p (normal), with both sizes; None with too few in either."""
    import numpy as np
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if min(len(a), len(b)) < LEAST:
        return None
    diff = float(a.mean() - b.mean())
    se = math.sqrt(float(a.var(ddof=1)) / len(a) + float(b.var(ddof=1)) / len(b))
    z = diff / se if se > 0 else 0.0
    return {"diff_bps": round(diff, 2), "z": round(z, 2), "p": math.erfc(abs(z) / math.sqrt(2)),
            "high_bps": round(float(a.mean()), 2), "low_bps": round(float(b.mean()), 2), "n_high": len(a), "n_low": len(b)}


def holds(tests: List[Dict[str, Any]], q: float = Q) -> int:
    """Benjamini-Hochberg: how many of the tests, best p first, keep a false share of at most q. Marks them "holds"."""
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    k = max((r for r, i in enumerate(order, 1) if tests[i]["p"] <= r / len(tests) * q), default=0)
    for r, i in enumerate(order, 1):
        tests[i]["holds"] = r <= k
    return k


def guard(d: Dict[str, Any], better, worse, target: str) -> Dict[str, Any]:
    """B32's chance test of the difference with day blocks (one series whose mean is the difference), the months it had
    the same sign, and for the trade's own result the better third's own mean after costs and its chance test."""
    import numpy as np
    y, ts = d["y"][target], d["ts"]
    better, worse = better[~np.isnan(y[better])], worse[~np.isnan(y[worse])]
    n = len(better) + len(worse)
    series = np.concatenate([y[better] * n / len(better), -y[worse] * n / len(worse)])
    out = {"p_chance": bootstrap.chance(np.concatenate([ts[better], ts[worse]]), series, drawdown=False)["p"]}
    month = lambda rows: ts[rows].astype("datetime64[ms]").astype("datetime64[M]")  # noqa: E731
    mb, mw = month(better), month(worse)
    signs = []
    for m in np.unique(mb):
        a, b = y[better][mb == m], y[worse][mw == m]
        if min(len(a), len(b)) >= MONTH_LEAST:
            signs.append(a.mean() > b.mean())
    out.update(months=len(signs), same_sign=int(sum(signs)))
    if target == "net_bps":
        own = bootstrap.chance(ts[better], y[better], drawdown=False)
        out.update(better_bps=round(float(y[better].mean()), 2), p_better_above_zero=own["p"])
    return out


def run(table: Path) -> Dict[str, Any]:
    import numpy as np
    d = load(table)
    X, at, tests = d["X"], d["at"], []
    where = places(d)
    rows_of = dict(where)

    def cell(t: Dict[str, Any]) -> tuple:
        """(better third, worse third) rows of a test, worked out again: keeping every test's rows would take GBs."""
        rows = rows_of[(t["strategy"], t["situation"], t["coins"])]
        hi, lo = thirds(X[rows, at[t["column"]]])
        return (rows[hi], rows[lo]) if t["diff_bps"] > 0 else (rows[lo], rows[hi])

    for name in d["cols"]:
        k = at[name]
        for key, rows in where:
            split = thirds(X[rows, k])
            if split is None:
                continue
            hi, lo = split
            for target in TARGETS:
                got = differ(d["y"][target][rows[hi]], d["y"][target][rows[lo]])
                if got:
                    tests.append({"column": name, "strategy": key[0], "situation": key[1], "coins": key[2],
                                  "result": target, **got})
    passed = holds(tests) if tests else 0
    strong = sorted(tests, key=lambda t: -abs(t["z"]))
    survivors = [t for t in strong if t["holds"]][:TOP]
    for t in survivors:
        t.update(guard(d, *cell(t), t["result"]))
    # pairs: the strongest columns for the trade's own result, per strategy, both in their better third against both in
    # their worse third
    best = [t for t in strong if t["result"] == "net_bps" and t["situation"] == "all markets" and t["coins"] == "all coins"]
    picked: Dict[str, List[Dict[str, Any]]] = {}
    for t in best:
        if sum(len(v) for v in picked.values()) >= PAIRS:
            break
        picked.setdefault(t["strategy"], []).append(t)
    pairs = []
    for strategy, ones in picked.items():
        for i, a in enumerate(ones):
            for b in ones[i + 1:]:
                (good_a, bad_a), (good_b, bad_b) = cell(a), cell(b)   # rows in order: the overlaps are quick
                both_good = np.intersect1d(good_a, good_b, assume_unique=True)
                both_bad = np.intersect1d(bad_a, bad_b, assume_unique=True)
                got = differ(d["y"]["net_bps"][both_good], d["y"]["net_bps"][both_bad])
                if got:
                    pairs.append({"columns": [a["column"], b["column"]], "strategy": strategy, **got})
    pair_passed = holds(pairs) if pairs else 0
    clean = lambda t: {k: (round(v, 6) if k == "p" else v) for k, v in t.items()}  # noqa: E731
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, "trades": int(len(d["ts"])),
            "columns": len(d["cols"]), "tests": len(tests), "q": Q, "holds": passed, "least": LEAST,
            "strongest": [clean(t) for t in strong[:SHOWN]], "survivors": [clean(t) for t in survivors],
            "pair_tests": len(pairs), "pairs_hold": pair_passed,
            # every cell's and pair's p, before the strongest are picked, for the ledger's one many-tests list
            "p_all": [round(t["p"], 6) for t in tests], "pair_p_all": [round(t["p"], 6) for t in pairs],
            "pairs": [clean(t) for t in sorted(pairs, key=lambda t: -abs(t["z"]))[:SHOWN]]}


def report(got: Dict[str, Any]) -> str:
    pct = lambda bps: f"{bps / 100:+.2f}%"  # noqa: E731
    line = lambda t: (f"  {t['column']} in {t['strategy']}, {t['situation']}, {t['coins']}, for {SAID[t['result']]}: top third "  # noqa: E731
                      f"{pct(t['high_bps'])} against bottom third {pct(t['low_bps'])} ({t['n_high']} and {t['n_low']} trades), "
                      f"z {t['z']:+.1f}{', holds the correction' if t.get('holds') else ''}")
    out = [f"SITUATION MAP (B104), made {got['made']}, on {got['table']} ({got['trades']} trades)", "",
           f"{got['tests']} tests: {got['columns']} columns x places (a strategy, with a market situation or a coin "
           f"group) x 4 results. Each needs {got['least']} trades in its top and in its bottom third.",
           f"After the many-tests correction (Benjamini-Hochberg, false share {got['q']:.0%}) {got['holds']} hold.", ""]
    out.append("THE STRONGEST THAT HOLD, with the luck guard (B32's chance test with day blocks, and the months):")
    for t in got["survivors"]:
        own = (f"; the better third itself {pct(t['better_bps'])} after costs, chance p {t['p_better_above_zero']:.3f}"
               if "better_bps" in t else "")
        out += [line(t), f"      chance p {t['p_chance']:.3f}, same sign in {t['same_sign']} of {t['months']} months{own}"]
    if not got["survivors"]:
        out.append("  none: no column holds up once the number of tests is counted.")
    out += ["", f"PAIRS ({got['pair_tests']} tests, {got['pairs_hold']} hold the correction), both in their better third "
            "against both in their worse third, for the trade's result:"]
    out += [f"  {' + '.join(t['columns'])} in {t['strategy']}: {pct(t['high_bps'])} against {pct(t['low_bps'])} "
            f"({t['n_high']} and {t['n_low']} trades), z {t['z']:+.1f}{', holds' if t['holds'] else ''}"
            for t in got["pairs"]] or ["  none: too few trades in both thirds."]
    out += ["", "NOTES",
            "  - A difference after the decision (5 min, 1 h, 1 day) is before costs; only the trade's result is after them.",
            "  - Holding up here proves nothing by itself: it is in-sample. A column still needs the rule test and "
            "the paper lab.", "  - Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B104: the situation map on the newest replay table (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="", help="a trades_....csv.gz; default the newest whole one")
    a = ap.parse_args(argv)
    out = Path(a.root) / "logs" / "training"
    table = ta.newest_table(out, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    got = run(table)
    atomic_write(out / "situation_map.json", json.dumps(got))
    atomic_write((out / f"situation_map_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    print(f"Situation map (B104) on {table.name}: {got['tests']} tests, {got['holds']} hold the many-tests correction. "
          "A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
