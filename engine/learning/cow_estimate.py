"""Estimate the Cow Milker exit overlay on the original entries; only an exit
is added): how the cow_milker exit (config.EXIT_RULES) fares against today's, per strategy and market situation, total
net after costs. Two views, both a report only:
  estimate  every round, on the newest replay table (auto_bodem): a trade whose best point reached the lock's trigger
            ends at no less than the lock or the trail behind its best point (the same numbers as risk.milk_stop).
            Labelled "estimate": the order of the best and the worst point inside a trade is approximate, and a stop
            that close cannot always catch the best point in minute noise, so it reads too rosy.
  replay    every other round the round replays every strategy with the cow_milker exit (auto_train, logs/training/
            cow_milker/): its newest table against the main table, per strategy, with its date, so a round without it
            still shows the last one.
Writes logs/training/cow_milker.json and a report.

  .venv\\Scripts\\python.exe tools\\cow_estimate.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from config import EXIT_RULES  # noqa: E402
from situation_map import DOWN, MOODS, TRENDS, UP, WILD_AT  # noqa: E402

COW = "cow_milker"
LABEL = "estimate: the order of the best and the worst point inside a trade is approximate"


def estimate_net(net, mfe, cfg: Dict[str, Any] = EXIT_RULES[COW]):
    """Per trade: today's net, or with the lock and the trail once its best point reached the trigger (bps)."""
    import numpy as np
    cost, trig = float(cfg["milk_cost_bps"]), float(cfg["milk_trigger_bps"])
    lock, give = float(cfg["milk_lock_bps"]), float(cfg["milk_giveback"])
    with np.errstate(invalid="ignore"):
        hit = mfe >= cost + trig
    return np.where(hit, np.maximum.reduce([net, np.full(len(net), lock), (1 - give) * np.nan_to_num(mfe) - cost]), net)


def _sums(net, est, keep) -> Dict[str, Any]:
    n = int(keep.sum())
    return {"n": n, "now_total_bps": round(float(net[keep].sum()), 1), "cow_total_bps": round(float(est[keep].sum()), 1),
            "now_per_trade_bps": round(float(net[keep].mean()), 2) if n else None,
            "cow_per_trade_bps": round(float(est[keep].mean()), 2) if n else None}


def estimate(table: Path) -> Dict[str, Any]:
    import numpy as np
    data = ta.read(table, ("strategy", "side", "btc_30d_pct", "btc_wild", "mfe_bps"))
    X, net, _ts, strat = ta.arrays(data)
    at = {n: k for k, n in enumerate(data["inputs"])}
    net = net.astype(float)
    mfe = X[:, at["mfe_bps"]].astype(float)
    est = estimate_net(net, mfe)
    trend, wild = X[:, at["btc_30d_pct"]] * X[:, at["side"]], X[:, at["btc_wild"]]
    with np.errstate(invalid="ignore"):
        sit = np.where(np.isnan(trend) | np.isnan(wild), -1, np.where(trend > UP, 0, np.where(trend < DOWN, 1, 2)) * 2
                       + (wild >= WILD_AT))
    names = lambda c: f"{TRENDS[c // 2]}, {MOODS[c % 2]}" if c >= 0 else "situation unknown"  # noqa: E731
    known = ~np.isnan(mfe)
    agents = strat < len(ta.STRATEGIES)   # B275 rows are code "other"; they are not in this estimate
    net, est, strat, sit, known = net[agents], est[agents], strat[agents], sit[agents], known[agents]
    return {"label": LABEL, "table": Path(table).name, "trades": int(len(net)), "with_best_point": int(known.sum()),
            "all": _sums(net, est, np.ones(len(net), dtype=bool)),
            "by_strategy": {ta.STRATEGIES[int(s)]: _sums(net, est, strat == s) for s in np.unique(strat)},
            "by_situation": {names(int(c)): _sums(net, est, sit == c) for c in np.unique(sit)}}


def _by_strategy(table: Path) -> Dict[str, list]:
    """{strategy: [trades, net sum]} of a table."""
    out: Dict[str, list] = {}
    with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        head = next(rd, [])
        s, t, n = head.index("strategy"), head.index("decision_ms"), head.index("net_bps")
        for row in rd:
            if row[n] and row[s] in ta.STRATEGIES:
                got = out.setdefault(row[s], [0, 0.0])
                got[0] += 1
                got[1] += float(row[n])
    return out


def replay(train: Path, main: Path) -> Any:
    """Compare the published applicable Cow replay with its primary table."""
    from tools import outcomes

    if outcomes.ranked_cow_required(train):
        import numpy as np

        def load(read):
            return read(main, ("strategy",))

        primary, found, alternate, reason = outcomes.read_cow_pair(train, main, load, load_on_wait=False)
        if found is None:
            return reason

        def sums(data):
            _x, net, _ts, strat = ta.arrays(data)
            return {name: [int(mask.sum()), float(net[mask].sum(dtype=np.float64))]
                    for k, name in enumerate(ta.STRATEGIES) if (mask := strat == k).any()}

        cow, now = sums(alternate), sums(primary)
    else:
        found = ta.newest_table(train / "cow_milker")
        if found is None:
            return "no full Cow Milker replay yet: the round makes one every other round"
        cow, now = _by_strategy(found), _by_strategy(main)
    return {"table": found.name, "date": time.strftime("%Y-%m-%d", time.localtime(found.stat().st_mtime)),
            "by_strategy": {k: {"n": v[0], "cow_per_trade_bps": round(v[1] / v[0], 2) if v[0] else None,
                                "cow_total_bps": round(v[1], 1),
                                "now_per_trade_bps": round(now[k][1] / now[k][0], 2) if now.get(k, [0])[0] else None}
                            for k, v in sorted(cow.items())}}


def report(got: Dict[str, Any]) -> str:
    pct = lambda bps: "-" if bps is None else f"{bps / 100:+.2f}%"  # noqa: E731
    e = got["estimate"]
    out = [f"COW MILKER (B126), made {got['made']}: the exit cow_milker against today's, entries unchanged.",
           f"Settings: {got['settings']}", "", f"ESTIMATE on {e['table']} ({e['label']}):"]
    for name, r in [("all strategies", e["all"]), *e["by_strategy"].items()]:
        out.append(f"  {name:<16} {r['n']:>9} trades: per trade {pct(r['now_per_trade_bps'])} now, "
                   f"{pct(r['cow_per_trade_bps'])} with the lock")
    rp = got["replay"]
    out += ["", "FULL REPLAY with the cow_milker exit:"]
    if isinstance(rp, str):
        out.append(f"  {rp}.")
    else:
        out.append(f"  {rp['table']}, made {rp['date']}:")
        out += [f"  {k:<16} {v['n']:>9} trades: per trade {pct(v['cow_per_trade_bps'])} with the lock, "
                f"{pct(v['now_per_trade_bps'])} today" for k, v in rp["by_strategy"].items()]
    out += ["", "NOTES", "  - A report only: nothing changes in Live; the owner picks Cow Milker at Live's Start himself.",
            "  - Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B126: Cow Milker against today's exit (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    train = Path(a.root) / "logs" / "training"
    table = ta.newest_table(train)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    cfg = EXIT_RULES[COW]
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "settings": {k: cfg[k] for k in cfg if k.startswith("milk_")},
           "estimate": estimate(table), "replay": replay(train, table)}
    atomic_write(train / "cow_milker.json", json.dumps(got))
    atomic_write((train / f"cow_milker_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    print(f"Cow Milker (B126) on {table.name}: an estimate, and the newest full replay. A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
