"""Training-only report. A is the LightGBM champion, B is XGBoost, C is their average.

    .venv\\Scripts\\python.exe tools\\blend.py

A and B are scored on the same rows. C is the average of those two scores. A trade is taken only when the
score is above 0, the same cut the champion test uses. All three are judged on the unseen months after that
cut with tools/champion_test.py's four checks, and on the exam weeks with tools/final_exam.py's point
check. The report is written beside the table. Nothing here replaces the champion or writes final_exam.json.
Demo runs C as an unproven paper twin of the model accounts (tools/paper_lab.py, the same average).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import champion_test as ct  # noqa: E402
import final_exam  # noqa: E402
import train_all_strategies as ta  # noqa: E402

CUT = 0.0


def average(a, b):
    """C's score on each row, and the three take-masks (score above the champion's cut)."""
    import numpy as np
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"the champion has {len(a)} scores and XGBoost has {len(b)}")
    c = (a + b) / 2
    return c, a > CUT, b > CUT, c > CUT


def overlap(mask_a, mask_b) -> Dict[str, Any]:
    """How often A and B take the same trades, among the trades either of them takes."""
    both = int((mask_a & mask_b).sum())
    union = int((mask_a | mask_b).sum())
    return {"same": both, "either": union,
            "percent": None if union == 0 else round(100.0 * both / union, 1)}


def control_answer(taken: int, per_trade) -> str:
    """A is the control: enough trades, and its own result above zero after costs."""
    if taken < ct.MIN_TOTAL or per_trade is None:
        return "not enough evidence"
    return "proven" if per_trade > 0 else "rejected"


def challenger_answer(result: Optional[Dict[str, Any]]) -> str:
    """B or C. Proven only when champion_test.compare says it beat A. Too few trades is not a loss."""
    if result is None or not result["checks"][1]:
        return "not enough evidence"
    return "proven" if result["won"] else "rejected"


def headline(test: str, exam: Optional[str], *, challenger: bool) -> str:
    """A is the control, so its champion-test answer stands. B or C is proven only after it also passes the exam."""
    if test != "proven":
        return test
    if not challenger:
        return "proven"
    return "proven" if exam == "passed" else "not enough evidence"


def _mean(x) -> Optional[float]:
    return round(float(x.mean()), 2) if len(x) else None


def judge_window(net, ts, start: int, end: int, mask_a, mask_b, mask_c) -> Dict[str, Any]:
    """One champion-test window for A, B and C. B and C are the challengers; A is the champion they must beat."""
    b = ct.compare(net, ts, mask_b, mask_a, start, end)
    c = ct.compare(net, ts, mask_c, mask_a, start, end)
    own = _mean(net[mask_a])
    return {
        "A": {"test": control_answer(int(mask_a.sum()), own), "taken": int(mask_a.sum()), "per_trade_bps": own},
        "B": {"test": challenger_answer(b), "taken": int(mask_b.sum()), "per_trade_bps": _mean(net[mask_b]),
              "won": bool(b["won"]), "checks": [bool(x) for x in b["checks"]]},
        "C": {"test": challenger_answer(c), "taken": int(mask_c.sum()), "per_trade_bps": _mean(net[mask_c]),
              "won": bool(c["won"]), "checks": [bool(x) for x in c["checks"]]},
        "overlap": overlap(mask_a, mask_b),
    }


def _scores(path: Path, X, inputs) -> Any:
    import lightgbm as lgb
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    columns = {name: i for i, name in enumerate(inputs)}
    return lgb.Booster(model_file=str(path)).predict(ta.model_matrix(X, columns, meta.get("features") or list(inputs)))


def _read_model(path: Path) -> Dict[str, Any]:
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def prepare(table: Path, models: Path):
    """Scores and the unseen window. None when the champion or the XGBoost answers are not there."""
    import numpy as np
    rule = ta.rule_of(table)
    champion = Path(models) / f"lightgbm_all_{rule}.txt"
    answers = Path(models) / "challengers" / f"xgb_{rule}.npy"
    if not champion.exists() or not champion.with_suffix(".json").exists():
        return None, f"no LightGBM champion for {rule}"
    if not answers.exists() or not answers.with_suffix(".json").exists():
        return None, f"no XGBoost answers for {rule}"
    xgb = _read_model(answers)
    if xgb.get("table") != table.name:
        return None, "XGBoost was trained on another table"
    data = ta.read(table, (*ta.INPUTS, *ta.OPTIONAL, "net_sim_bps"))
    X, net, ts, _strat = ta.arrays(data)
    sim, X = X[:, -1], X[:, :-1]
    b = np.load(answers)
    if len(b) != len(net):
        return None, "XGBoost answers do not belong to this table"
    a = np.asarray(_scores(champion, X, data["inputs"][:-1]), dtype=float)
    _c, mask_a, mask_b, mask_c = average(a, b)
    champ = _read_model(champion)
    start = max(int(champ.get("split_ms") or 0), int(xgb.get("split_ms") or 0))
    keep = ts >= start
    if xgb.get("cost_column") == "sim":
        keep = keep & np.isfinite(sim)
        net = sim
    if int(keep.sum()) < ct.MIN_TOTAL:
        return None, f"only {int(keep.sum())} unseen trades, fewer than {ct.MIN_TOTAL}"
    net, ts = net[keep], ts[keep]
    end = int(ts.max())
    window = judge_window(net, ts, start, end, mask_a[keep], mask_b[keep], mask_c[keep])
    window.update(table=table.name, rule=rule, from_ms=int(start), to_ms=end, trades=int(len(net)),
                  champion=champion, answers=answers, data_inputs=data["inputs"][:-1])
    return window, ""


def report_text(row: Dict[str, Any]) -> str:
    ov = row["overlap"]
    pct = "no trades either model takes" if ov["percent"] is None else f"{ov['percent']}%"
    lines = [
        f"B270 BLEND, made {row['made']}. A report only. It does not replace the champion and it does not go to Live. Demo runs C as an unproven paper twin (B285).",
        f"Table {row['table']}. Unseen trades: {row['trades']}, from the later of the two models' split.",
        "Cut-off: a score above 0, the same cut the champion uses. C is the average of A's score and B's score.",
        f"A and B select the same trades on {ov['same']} of {ov['either']} trades either of them takes ({pct}).",
        "",
    ]
    names = {"A": "LightGBM champion", "B": "XGBoost", "C": "blend"}
    for key in ("A", "B", "C"):
        one = row[key]
        lines.append(f"  {key} {names[key]}: champion test {one['test']}, final exam {one['exam']}, "
                     f"answer {one['answer']} ({one['taken']} trades, {_pct(one['per_trade_bps'])})")
    lines += ["", "C is proven only when it beats A on the champion test and then passes the final exam. "
              "A win that does not sit or pass the exam is not enough evidence.",
              "This is not investment advice.", ""]
    return "\n".join(lines)


def _pct(bps) -> str:
    return "no trades" if bps is None else f"{bps / 100:+.2f}% per trade"


def run(table: Path, models: Path, out_dir: Path) -> Dict[str, Any]:
    window, why = prepare(table, models)
    made = time.strftime("%Y-%m-%d %H:%M")
    if window is None:
        blank = {"test": "not enough evidence", "taken": 0, "per_trade_bps": None}
        row = {"made": made, "table": table.name, "trades": 0, "overlap": {"same": 0, "either": 0, "percent": None},
               "A": dict(blank), "B": dict(blank), "C": dict(blank), "why": why}
    else:
        row = {"made": made, **{k: window[k] for k in ("table", "trades", "overlap", "A", "B", "C")}}
        row["why"] = ""
    exam = dict.fromkeys(("A", "B", "C"), "not sat")   # These comparisons have no separate fixed exam block.
    for key in ("A", "B", "C"):
        row[key] = {**row[key], "exam": exam.get(key, "not sat"),
                    "answer": headline(row[key]["test"], exam.get(key), challenger=key != "A")}
    text = report_text(row)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    path = Path(out_dir) / f"blend_{stamp}.txt"
    atomic_write(path, text, newline="\n")
    payload = {"made": made, "why": row.get("why") or "", "answers": {k: row[k]["answer"] for k in ("A", "B", "C")},
               "exam": {k: exam.get(k) for k in ("A", "B", "C")}, "overlap": row["overlap"],
               "report": str(path), "promoted": False}
    atomic_write((Path(out_dir) / "blend.json"), json.dumps(payload, indent=1) + "\n", newline="\n")
    return payload


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="B270: LightGBM, XGBoost and their average, a report only.")
    ap.add_argument("--table", default="")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--report", default="", help="append the answers to this round report")
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir), a.table)
    if table is None:
        print(f"  No table of trades in {a.out_dir}.", flush=True)
        return 0
    try:
        got = run(table, Path(a.models), Path(a.out_dir))
    except (OSError, ValueError) as e:
        print(f"  B270 blend did not finish ({type(e).__name__}: {e}). The round's verdict stands.", flush=True)
        return 0
    line = "B270 blend (report only, nothing promoted): " + ", ".join(
        f"{k} {got['answers'][k]}" for k in ("A", "B", "C"))
    ov = got["overlap"]
    if ov["percent"] is not None:
        line += f"; A and B overlap {ov['percent']}%"
    print(line, flush=True)
    if a.report and Path(a.report).exists():
        with open(a.report, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
