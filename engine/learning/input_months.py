"""A monthly score per model input (U17 idea C), on the newest replay table: no new replay.

Per month and per input of the one model: the rank correlation (Spearman) between the input at the decision and the
trade's net result, over the month's trades that have that input. Near 0: the input says nothing about the result
that month; a sign that holds month after month is worth more than one large month.
Writes logs/training/input_months.json for the training page.
A report only: nothing here touches the bot or the models.
shortcut: all strategies together, as the one model learns them; split per strategy if one input looks mixed.

  .venv\\Scripts\\python.exe tools\\input_months.py
"""
from __future__ import annotations

import argparse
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

LEAST = 100   # trades with the input in a month before it gets a score


def ranks(a):
    """Ranks 0..n-1, ties sharing their average rank."""
    import numpy as np
    order = a.argsort(kind="stable")
    _, first, counts = np.unique(a[order], return_index=True, return_counts=True)
    r = np.empty(len(a))
    r[order] = np.repeat(first + (counts - 1) / 2, counts)
    return r


def spearman(x, y) -> float | None:
    import numpy as np
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def score(table: Path) -> Dict[str, Any]:
    import numpy as np
    data = ta.read(table)
    x, net, ts, _strategy = ta.arrays(data)
    month = ts.astype("datetime64[ms]").astype("datetime64[M]")
    months = np.unique(month)
    rows = [(idx, net[idx]) for idx in (np.flatnonzero(month == m) for m in months)]   # each month's trades, found once
    out = []
    for k, name in enumerate(data["inputs"]):
        if name == "strategy":
            continue
        got = []
        for idx, res in rows:
            col = x[idx, k]
            keep = ~np.isnan(col)
            rho = spearman(col[keep], res[keep]) if keep.sum() >= LEAST else None
            got.append(None if rho is None else round(rho, 4))
        known = [g for g in got if g is not None]
        mean = sum(known) / len(known) if known else None
        same = sum(1 for g in known if mean and g * mean > 0)
        out.append({"input": name, "scores": got, "mean": None if mean is None else round(mean, 4),
                    "months": len(known), "same_sign": same})
    out.sort(key=lambda r: -abs(r["mean"] or 0))
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, "trades": len(ts), "months": [str(m) for m in months],
            "least": LEAST, "inputs": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B84: a monthly score per model input on the newest replay table (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="", help="a trades_....csv.gz; default the newest whole one")
    a = ap.parse_args(argv)
    out = Path(a.root) / "logs" / "training"
    table = ta.newest_table(out, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    got = score(table)
    atomic_write(out / "input_months.json", json.dumps(got))
    top = ", ".join(f"{r['input']} {r['mean']:+.3f} ({r['same_sign']} of {r['months']} months)" for r in got["inputs"][:3]
                    if r["mean"] is not None)
    print(f"Monthly input scores (B84) on {table.name}: {top or 'no input with enough trades'}. A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
