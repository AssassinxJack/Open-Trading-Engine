"""Build a report comparing strategies and exits by market situation and coin group on the latest replay table."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import evolve as ev  # noqa: E402
import situation_map as sm  # noqa: E402
import train_all_strategies as ta  # noqa: E402

LEAST, CHECK_LEAST, P = 300, 30, 0.05
FILE = "switch.json"


def cell_key(situation: str, coins: str) -> str:
    return f"{situation}|{coins}"


def decide(d: Dict[str, Any], situation: str, coins: str, cut: int, cow: bool) -> Dict[str, Any]:
    """One cell: the candidates on the learn months, the pick, and its check on the newest month."""
    import numpy as np
    tried: List[Dict[str, Any]] = []
    for s in np.unique(d["strat"]):
        if not 0 <= s < len(ta.STRATEGIES):
            continue
        for exit_ in ("base", "cow") if cow else ("base",):
            m, net = ev.rows_of(d, {"strategy": ta.STRATEGIES[int(s)], "situation": situation, "coins": coins,
                                    "exit": exit_, "filters": []})
            learn, check = m & (d["ts"] < cut), m & (d["ts"] >= cut)
            if learn.sum() < LEAST:
                continue
            ts, x = d["ts"][learn], net[learn]
            mid = np.median(ts)
            halves = [float(x[ts < mid].mean()) if (ts < mid).any() else 0.0, float(x[ts >= mid].mean())]
            p = bootstrap.chance(ts, x, drawdown=False)["p"]
            tried.append({"strategy": ta.STRATEGIES[int(s)], "exit": exit_, "n": int(learn.sum()),
                          "per_trade_bps": round(float(x.mean()), 2), "halves_bps": [round(h, 2) for h in halves], "p": p,
                          "earns": bool(min(halves) > 0 and p is not None and p < P),
                          "check_n": int(check.sum()),
                          "check_bps": round(float(net[check].mean()), 2) if check.any() else None})
    good = sorted((t for t in tried if t["earns"]), key=lambda t: -t["per_trade_bps"])
    pick = good[0] if good else None
    held = bool(pick and pick["check_n"] >= CHECK_LEAST and pick["check_bps"] > 0)
    said = ("trade " + f"{pick['strategy']} with {'Cow Milker' if pick['exit'] == 'cow' else 'its own exit'}" if held else
            "stay out: " + ("nothing earned in the learn months" if not pick else
                            f"{pick['strategy']} earned there but not in the newest month" if pick["check_n"] >= CHECK_LEAST
                            else f"{pick['strategy']} earned there, too few trades in the newest month"))
    return {"situation": situation, "coins": coins, "trade": {"strategy": pick["strategy"], "exit": pick["exit"]} if held
            else None, "said": said, "pick": pick, "tried": len(tried)}


def run(table: Path, train: Path) -> Dict[str, Any]:
    import numpy as np
    d = ev.load(table, train)
    cow = bool((~np.isnan(d["net_cow"])).any())
    months = d["ts"].astype("datetime64[ms]").astype("datetime64[M]")
    newest = months.max() if len(months) else None
    cut = int(newest.astype("datetime64[ms]").astype(np.int64)) if newest is not None else 0
    cells = [decide(d, s, c, cut, cow) for s in ev.SITUATIONS for c in sm.GROUPS]
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, "check_month": str(newest), "cow_exit": cow,
            "cells": cells, "allowed": {cell_key(c["situation"], c["coins"]): c["trade"] for c in cells if c["trade"]}}


def report(got: Dict[str, Any]) -> str:
    out = [f"SITUATION SWITCH (B133), made {got['made']}, on {got['table']}; checked on {got['check_month']}", ""]
    for c in got["cells"]:
        p = c["pick"]
        extra = (f" (learn {p['n']} trades, {p['per_trade_bps'] / 100:+.2f}% a trade, p {p['p']:.3f}; newest month "
                 f"{p['check_n']} trades" + (f", {p['check_bps'] / 100:+.2f}% a trade)" if p["check_bps"] is not None else ")")) if p else ""
        out.append(f"  {c['situation']}, {c['coins']}: {c['said']}{extra}")
    out += ["", "Demo's \"switch fut 10x\" paper account trades only these cells. Live does not use it. Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the situation switch on the newest replay table.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="")
    a = ap.parse_args(argv)
    train = Path(a.root) / "logs" / "training"
    table = ta.newest_table(train, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    got = run(table, train)
    atomic_write(train / FILE, json.dumps(got))
    atomic_write((train / f"switch_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    print(f"Situation switch on {table.name}: {len(got['allowed'])} of {len(got['cells'])} cells trade.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
