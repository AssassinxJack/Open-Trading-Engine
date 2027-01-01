"""The fragility check (U18 candidate 3). Does a result hold when a setting moves a little? On the newest replay
table, no new replay.

1. Per strategy, its signal-score cut-off (the analyst's min_score, after the scan's cost penalty of 0.01 a bp):
   every trade, and the trades left at the cut-off raised 10% and 20%. The table holds only signals that passed the
   real cut-off, so a lower one cannot be tried here: those rows say so.
2. The champion (models/lightgbm_all_<rule>.txt) takes a trade when it expects more than 0 bps after costs. 10% of
   zero is zero, so its threshold moves in steps of 10% and 20% of its typical answer (the median size of its
   predictions), both ways, on the table's test part (the trades it did not learn from).
The rule: a setting whose result is above zero is FRAGILE when any neighbour with at least LEAST trades makes less
than half of it (a flipped sign included), else STABLE. A result at or below zero has nothing to keep: no verdict.
Every result is on the strict cost (net_sim_bps). Writes logs/training/fragility.json. A report only: it changes no setting, model or champion.

  .venv\\Scripts\\python.exe tools\\fragility.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import fill_sim  # noqa: E402
import train_all_strategies as ta  # noqa: E402
import train_entry_model as tm  # noqa: E402

STEPS = (-0.2, -0.1, 0.0, 0.1, 0.2)
LEAST = 100
COST = "net_sim_bps"   # the strict cost: measured on Live, unless the round had no measurements (champion.cost says "assumed" then)
COST_BPS = 14.0   # the rule test's round trip (2 x (5 fee + 2 slippage)); the scan takes 0.01 score point a bp
RULE = (f"fragile: the result is above zero and a neighbour with {LEAST}+ trades makes less than half of it; "
        "stable: every neighbour keeps at least half; no verdict at or below zero")


def judge(rows: List[Dict[str, Any]]) -> str:
    """fragile / stable / not above zero / too few trades / no neighbours, by RULE."""
    base = next(r for r in rows if r["step"] == 0.0)
    if base["n"] < LEAST:
        return "too few trades"
    if base["mean"] <= 0:
        return "not above zero"
    near = [r["mean"] for r in rows if r["step"] and r["n"] >= LEAST]
    if not near:
        return "no neighbours"
    return "fragile" if min(near) < base["mean"] / 2 else "stable"


def _row(step: float, at: float, net) -> Dict[str, Any]:
    return {"step": step, "at": round(float(at), 4), "n": int(len(net)),
            "mean": round(float(net.mean()), 2) if len(net) else None}


def score_cut(x, net, strat, inputs, min_score: float) -> List[Dict[str, Any]]:
    """Per strategy: its trades at the signal-score cut-off and at the cut-off raised 10% and 20%."""
    score = x[:, inputs.index("raw_score")] - 0.01 * COST_BPS
    out = []
    for k, name in enumerate(ta.STRATEGIES):
        mine = strat == k
        if not mine.any():
            continue
        rows = [_row(s, min_score * (1 + s), net[mine & (score >= min_score * (1 + s) - 1e-9)]) if s >= 0 else
                {"step": s, "at": round(min_score * (1 + s), 4), "n": 0, "mean": None, "said": "not in the table"}
                for s in STEPS]
        out.append({"strategy": name, "rows": rows, "verdict": judge(rows)})
    return out


def take_threshold(model: Path, data: Dict[str, Any], predict: Callable | None = None, measured: bool = False) -> Dict[str, Any] | None:
    """The champion's trades on the test part at its threshold of 0 bps and at the neighbours."""
    import numpy as np
    x, net, ts, strat = ta.arrays(data)
    try:
        _fit, _val, test, _cut = ta.split(ts)
    except ValueError:
        return None
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    feats = meta.get("features") or []
    test &= np.isin(strat, [ta.STRATEGIES.index(s) for s in meta.get("strategies") or ta.STRATEGIES if s in ta.STRATEGIES])   # it never trades one it did not learn
    if not feats or set(feats) - set(data["inputs"]):
        return None   # a model of other inputs than this table: the champion test says the same
    cols = [data["inputs"].index(f) for f in feats]
    if predict is None:
        import lightgbm as lgb
        predict = lgb.Booster(model_file=str(model)).predict
    p = np.asarray(predict(x[test][:, cols]), dtype=float)
    size = float(np.median(np.abs(p))) if len(p) else 0.0
    res = net[test]
    rows = [_row(s, s * size, res[p > s * size]) for s in STEPS]
    return {"model": model.name, "version": hashlib.sha256(model.read_bytes()).hexdigest()[:8], "cost": COST if measured else "assumed", "least": LEAST,
            "lost": bootstrap.chance(ts[test][p > 0], res[p > 0], drawdown=False)["p"] if (p > 0).any() else 1.0,   # blocks of days shuffled
            "step_bps": round(size, 3), "rows": rows, "verdict": judge(rows)}


def run(root: Path, table: Path | None = None, predict: Callable | None = None) -> Dict[str, Any] | None:
    train = Path(root) / "logs" / "training"
    table = table or ta.newest_table(train)
    if table is None:
        return None
    rule = ta.rule_of(table)
    model = Path(root) / "models" / f"lightgbm_all_{rule}.txt"
    import champion_test
    data = ta.read(table, inputs=champion_test.inputs_for([str(model)]) if model.exists() else ta.INPUTS, target=COST)
    x, net, _ts, strat = ta.arrays(data)
    min_score = float(tm.settings(rule)["analyst"]["min_score"])
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, "rule": RULE, "least": LEAST,
           "score": {"min_score": min_score, "cost_bps": COST_BPS, "strategies": score_cut(x, net, strat, data["inputs"], min_score)},
           "champion": take_threshold(model, data, predict, bool((cal := fill_sim.load(train)).get("books_read")) and not cal.get("starter")) if model.exists() else None}
    atomic_write(train / "fragility.json", json.dumps(got))
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B87: does a result hold when a setting moves 10% or 20%? (a report only)")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="")
    a = ap.parse_args(argv)
    got = run(a.root, Path(a.table) if a.table else None)
    if got is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    said = [f"{s['strategy']} {s['verdict']}" for s in got["score"]["strategies"]]
    if got["champion"]:
        said.append(f"champion {got['champion']['verdict']}")
    print(f"Fragility check (B87) on {got['table']}: {', '.join(said)}. A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
