"""Compare the Cow strategy controls with risk-setting variants using simulated costs and the shared evidence ledger."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import binance_candles as bc  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import outcomes as ot  # Noqa: E402   B164a: the outcome table
import train_entry_model as tm  # noqa: E402

CAPS, TRIGGERS, KEEPS = ot.CAPS, ot.TRIGGERS, ot.KEEPS   # Grid, kept in the outcome table
STRATEGY, NAME = "breakout", "cow_settings"
WHAT = "cow settings test"
UNFINISHED = ot.UNFINISHED
SOURCE = {"auto_bodem (today's default)": "auto_bodem", "cow_milker (today)": "cow_milker"}   # the controls' rows


def variants() -> List[Tuple[str, str, Dict[str, Any]]]:
    """(name, the rule it builds on, the risk keys laid over it): the two controls first, then every combination."""
    out = [("auto_bodem (today's default)", "auto_bodem", {}), ("cow_milker (today)", "cow_milker", {})]
    out += [(f"cap {cap:.1%} · lock +{trig:g} bps · keep {keep:.0%}", "cow_milker",
             {"first_stop_cap_pct": cap, "milk_trigger_bps": trig, "milk_giveback": round(1 - keep, 2)})
            for cap in CAPS for trig in TRIGGERS for keep in KEEPS]
    return out


months = ot.months   # The outcome table's window, the same months


def due(root: Path) -> bool:
    """Every other round, as the Cow replay (auto_train.cow_due): none yet, or two learning-round reports since."""
    train = Path(root) / "logs" / "training"
    made = train / f"{NAME}.json"
    if not made.exists():
        return True
    since = made.stat().st_mtime
    return sum(f.stat().st_mtime > since for f in train.glob("leerronde_*.txt")) >= 2


def summarise(name: str, rows: List[list], days: float) -> Dict[str, Any]:
    """One variant's numbers after the simulated costs (net_fixed_bps beside them) and its 7-day chance test."""
    import numpy as np
    a = np.asarray(rows, dtype=float).reshape(-1, 4)
    ms, fixed, sim, hold = a[:, 0].astype(np.int64), a[:, 1], a[:, 2], a[:, 3]
    win, loss = sim[sim > 0], sim[sim <= 0]
    r = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 2)  # noqa: E731
    c = bootstrap.chance(ms, sim, drawdown=False, block_days=7)
    return {"name": name, "n": int(len(sim)), "win_rate": r(len(win) / len(sim)) if len(sim) else None,
            "avg_win_bps": r(win.mean()) if len(win) else None, "avg_loss_bps": r(loss.mean()) if len(loss) else None,
            "net_bps": r(sim.mean()) if len(sim) else None, "net_fixed_bps": r(fixed.mean()) if len(sim) else None,
            "per_day": r(len(sim) / days) if days else None, "hold_min_median": r(np.median(hold)) if len(sim) else None,
            "chance": {k: c.get(k) for k in ("n", "blocks", "block_days", "mean", "low", "high", "p")},
            "months": evidence.months_of(ms, sim)}


def shortlist(rows: List[Dict[str, Any]]) -> List[str]:
    """The variants whose average loss is smaller than their average win (after the simulated costs)."""
    return [x["name"] for x in rows if x["n"] and x["avg_win_bps"] is not None
            and abs(x["avg_loss_bps"] or 0.0) < x["avg_win_bps"]]


def register(train: Path, rows: List[Dict[str, Any]], window: List[str]) -> None:
    """Every variant one look in the evidence ledger (simulated costs, against zero); its label and why back on the row."""
    pinned = evidence.manifest_of(train)
    lines = [evidence.line(WHAT, x["name"], x["chance"], cost_column="sim", data_window=window, months=x["months"],
                           manifest_id=pinned) for x in rows]
    evidence.append(train, lines)
    held = {r.get("id"): r for r in evidence.read(train)}
    for x, ln in zip(rows, lines):
        got = held.get(ln["id"]) or {}
        x.update(label=got.get("label", "inconclusive"), why=got.get("why", "not in the ledger"),
                 look=got.get("look_count"), q=got.get("q"))


def report(got: Dict[str, Any]) -> str:
    num = lambda v, f="+.1f": "-" if v is None else format(v, f)  # noqa: E731
    out = [f"COW SETTINGS TEST (B160), made {got['made']}: {STRATEGY}'s signals of {', '.join(got['window'])}, "
           f"{got['days']:.0f} days, {got['coins']} coins; only the exit differs.",
           "Each signal on its own (no cap on open positions), as the round's table. Simulated costs; fixed in brackets.",
           "Labels from the evidence ledger (B152), every variant one look. A shortlist is not a pass.", ""]
    for x in got["variants"]:
        c = x["chance"]
        out.append(f"  {x['name']}: {x['n']} trades, {num(x['per_day'], '.1f')}/day, win {num(x['win_rate'], '.0%')}, "
                   f"avg win {num(x['avg_win_bps'])} bps, avg loss {num(x['avg_loss_bps'])} bps, net {num(x['net_bps'])} "
                   f"({num(x['net_fixed_bps'])}) bps/trade, 7-day range {num(c.get('low'))} to {num(c.get('high'))}: "
                   f"{x['label']} ({x['why']})")
    short = [f"  {x['name']}: net {num(x['net_bps'])} bps/trade after the simulated costs, {x['label']}"
             + (" - NET BELOW ZERO: smaller losses than wins, but it still loses after costs" if x["net_below_zero"] else "")
             for x in got["shortlist"]] or ["  none"]
    out += ["", "Coins with candles per month (a coin without a month gives no trades there): "
            + ", ".join(f"{m} {n}" for m, n in (got.get("coins_per_month") or {}).items()),
            f"Left out: {got['unfinished']} signals whose exit the candles do not reach yet (under any variant).",
            "", "SHORTLIST (average loss smaller than average win; on its own neither a pass nor a profit):", *short,
            "", "A report only: it changes no exit, entry, size or risk value. This is not investment advice.", ""]
    return "\n".join(out)


def run(root: Path, workers: int = 1, now_ms: int | None = None) -> Dict[str, Any]:   # workers: kept for the old call
    root = Path(root)
    train, folder = root / "logs" / "training", root / "data" / "klines"
    coins = tm.binance_markets(folder, "alle")
    held = {sym: {f[0] for f in bc.files(folder, sym, "1m")} for sym in coins}
    have = set().union(*held.values())   # a month counts once any coin's 1m file is there
    spans = months(int(time.time() * 1000) if now_ms is None else int(now_ms), have)
    rules = [(name, SOURCE.get(name, name)) for name, _base, _over in variants()]
    by_key: Dict[tuple, Dict[str, tuple]] = {}   # the decision (coin, ms): {variant: its row}
    from tools.worker_farm import rows_work   # outcomes.rows, its coins read on the pool workers
    for sym, name, _s, ms, fixed, sim, reason, _mfe, _mae, hold in rows_work.rows(root, [src for _n, src in rules], [STRATEGY], spans):
        by_key.setdefault((sym, ms), {})[name] = (ms, round(float(fixed), 2), round(float(sim), 2), round(float(hold), 1), reason)
    rows: Dict[str, List[list]] = {name: [] for name, _src in rules}
    unfinished = 0
    for got in by_key.values():   # a signal the candles do not finish under some variant (or not in the table yet): out of all
        if len(got) < len(rules) or any(r[4] in UNFINISHED for r in got.values()):
            unfinished += 1
            continue
        for name, src in rules:
            rows[name].append(list(got[src][:4]))
    days = sum(hi - lo for lo, hi in spans) / 86_400_000
    window = [time.strftime("%Y-%m", time.gmtime(lo / 1000)) for lo, _hi in sorted(spans)]
    cover = {m: sum(lo in h for h in held.values()) for m, (lo, _hi) in zip(window, sorted(spans))}   # coins per month
    summary = [summarise(name, rows[name], days) for name, _r in rules]
    register(train, summary, window)
    by = {x["name"]: x for x in summary}
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "window": window, "days": days, "coins": len(coins),
            "coins_per_month": cover, "unfinished": unfinished, "variants": summary,
            "shortlist": [{"name": n, "net_bps": by[n]["net_bps"], "label": by[n]["label"],   # the controls are no candidates
                           "net_below_zero": (by[n]["net_bps"] or 0.0) < 0} for n in shortlist(summary[2:])]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Cow Milker variants replayed on breakout's newest months, a report only.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--force", action="store_true", help="run even when it ran less than two rounds ago")
    a = ap.parse_args(argv)
    if not a.force and not due(a.root):
        print("Cow settings test: ran within the last two rounds; not this round.", flush=True)
        return 0
    got = run(a.root, a.workers)
    train = Path(a.root) / "logs" / "training"
    atomic_write(train / f"{NAME}.json", json.dumps(got, indent=1))
    (train / f"{NAME}_{time.strftime('%Y%m%d-%H%M')}.txt").write_text(report(got), encoding="utf-8")
    print(f"Cow settings test: {len(got['variants'])} variants, shortlist {len(got['shortlist'])}. A report only.",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
