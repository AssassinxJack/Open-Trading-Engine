"""The adaptation test. Does the learning really adapt when the market changes? A report only: it learns, chooses
and changes nothing, and nothing trades on it.

    .venv\\Scripts\\python.exe tools\\adaptation.py      writes logs\\training\\adaptation.json and adaptation.txt

  1. Frozen against learning. The walk-forward (tools/walk_forward.py) tests the one model's recipe learned again for
     every month ("lightgbm") and the same recipe learned once, before the first test month, and never again
     ("frozen"): the same months and costs. Per month each one's result per trade, and the gap in
     what its trades summed (a model that took nothing made nothing; its average would be unknown), with B32's chance
     test of that gap, paired by month (each month one block: p is the share of draws whose average gap is not above
     zero). Learning adapts when the gap is clearly above zero.
  2. Situation choice. Per market situation at the decision (BTC's move over 30 days rising above +12.9%, falling under
     -4.3% or sideways, and calm or wild, btc_wild from 1.5): which
     strategies the one model took in the walk-forward's test months and its result, against the single best
     strategy there, taking all its trades. The best one is picked after the fact, which flatters it.
  3. Paper over weeks. From the paper lab's closed trades (logs/paper_lab/trades.jsonl): the smart account against the
     best fixed account (the one with the best total; not the smart or the model accounts), per week. After a drift
     warning (check C18 red, logs/checks/checks.json; the warnings seen are kept in adaptation.json), how many days
     each took to get back above its level at the warning.
Too little data is said plainly ("2 weeks of paper: too early"). No key, no orders, no internet. Not investment advice.
"""
from __future__ import annotations

import argparse
import calendar
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry

UP, DOWN = 12.9, -4.3   # U13: BTC over 30 days, percent: rising above UP, falling under DOWN, else sideways
WILD_AT = 1.5           # btc_wild from here is wild (rule_test.WILD_AT, dashboard_data.WILD_AT)
ENOUGH = 50             # trades in a situation before it says anything (as the walk-forward's ENOUGH)
MONTHS_ENOUGH = 3       # months of walk-forward before part 1 says anything
WEEKS_ENOUGH = 4        # weeks of paper before part 3 says anything
P = 0.05                # as tools/bootstrap.P
DAY_MS, WEEK_MS = 86_400_000, 7 * 86_400_000
TRENDS, MOODS = ("rising", "falling", "sideways", "trend unknown"), ("calm", "wild", "wild unknown")


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _pct(bps: Optional[float]) -> str:
    return "no trades" if bps is None else f"{bps / 100:+.2f}%"


# ---------- 2. situations (computed by tools/walk_forward.py, which holds the table) ----------
def situations(trend, wild, net, strat, names: Iterable[str], tested, taken) -> List[Dict[str, Any]]:
    """trend: BTC's move over 30 days at each decision (percent, the market's own); wild: btc_wild; net: result per
    trade (bps); strat: strategy numbers; tested: row numbers of the test months; taken: the rows the one model took."""
    import numpy as np
    names = list(names)
    t = np.where(np.isnan(trend), 3, np.where(trend > UP, 0, np.where(trend < DOWN, 1, 2)))
    w = np.where(np.isnan(wild), 2, (wild >= WILD_AT).astype(int))
    chosen = np.zeros(len(net), dtype=bool)
    chosen[taken] = True
    out = []
    for a in range(len(TRENDS)):
        for b in range(len(MOODS)):
            here = tested[(t[tested] == a) & (w[tested] == b)]
            if not len(here):
                continue
            mine = here[chosen[here]]
            each = {names[s]: (int(len(x)), round(float(net[x].mean()), 2)) for s in np.unique(strat[here])
                    for x in [here[strat[here] == s]]}
            best = max(each.items(), key=lambda kv: (kv[1][0] >= ENOUGH, kv[1][1]))
            out.append({"situation": f"{TRENDS[a]}, {MOODS[b]}", "trades": int(len(here)),
                        "model": {"n": int(len(mine)), "net_bps": round(float(net[mine].mean()), 2) if len(mine) else None,
                                  "by_strategy": {names[s]: int((strat[mine] == s).sum()) for s in np.unique(strat[mine])}},
                        "best": {"strategy": best[0], "n": best[1][0], "net_bps": best[1][1]}})
    return out


def _situation_said(s: Dict[str, Any]) -> str:
    m, b = s["model"], s["best"]
    if m["n"] < ENOUGH or b["n"] < ENOUGH:
        return "too few trades to say"
    return "the model did better" if m["net_bps"] > b["net_bps"] else "always the best single strategy did better"


# ---------- 1. frozen against learning ----------
def _sum(cell: Dict[str, Any]) -> float:
    """A month's trades summed (bps): a model that took nothing made nothing, where its average is unknown."""
    return (cell.get("n") or 0) * (cell.get("net_bps") or 0.0)


def frozen_gap(wf: Dict[str, Any]) -> Dict[str, Any]:
    import bootstrap
    months = []
    for m, v in (wf.get("months") or {}).items():
        learn, frozen = v.get("lightgbm") or {}, v.get("frozen") or {}
        if not learn or not frozen:
            continue
        months.append({"month": m, "learning": learn, "frozen": frozen, "gap_bps": round(_sum(learn) - _sum(frozen), 2)})
    pairs = [(calendar.timegm((int(m["month"][:4]), int(m["month"][5:7]), 1, 0, 0, 0)) * 1000, m["gap_bps"])
             for m in months if m["gap_bps"] is not None]
    chance = bootstrap.chance([a for a, _b in pairs], [b for _a, b in pairs]) if len(pairs) >= 2 else None
    total = {k: (wf.get("models") or {}).get(k) for k in ("lightgbm", "frozen")}
    if len(pairs) < MONTHS_ENOUGH:
        said = f"{len(pairs)} months with both: too early to say"
    elif chance["p"] < P and chance["mean"] > 0:
        said = f"learning adapts: its trades summed {_pct(chance['mean'])} more than frozen's, on average a month (p {chance['p']:.3f})"
    elif chance["mean"] > 0:
        said = f"no clear gap: learning's trades summed {_pct(chance['mean'])} more a month on average, but p {chance['p']:.3f}"
    else:
        said = f"no sign that learning adapts: its trades summed {_pct(chance['mean'])} against frozen's, on average a month"
    return {"table": wf.get("table"), "made": wf.get("made"), "months": months, "total": total,
            "chance": chance, "paired": "by month", "said": said}


# ---------- 3. paper over weeks ----------
def _week(ms: int) -> int:
    return (ms + 3 * DAY_MS) // WEEK_MS * WEEK_MS - 3 * DAY_MS   # weeks begin on Monday (1 Jan 1970 was a Thursday)


def paper_weeks(trades: List[Dict[str, Any]], warnings: List[int], now_ms: int) -> Dict[str, Any]:
    if not trades:
        return {"said": "no paper trades yet", "weeks": [], "smart": None, "fixed": None, "warnings": []}
    total: Dict[str, float] = {}
    for t in trades:
        total[t["account"]] = total.get(t["account"], 0.0) + float(t["net"])
    smart = next((a for a in total if "smart" in a), None)
    fixed = [a for a in total if "smart" not in a and " model " not in a]
    best = max(fixed, key=lambda a: total[a]) if fixed else None
    weeks: Dict[int, Dict[str, Any]] = {}
    for t in trades:
        if t["account"] in (smart, best):
            cell = weeks.setdefault(_week(int(t["closed_ms"])), {"smart": [0.0, 0], "fixed": [0.0, 0]})
            side = cell["smart" if t["account"] == smart else "fixed"]
            side[0] += float(t["net"])
            side[1] += 1
    span = (max(weeks) - min(weeks)) // WEEK_MS + 1 if weeks else 0   # weeks from the first trade's to the last one's
    rows = [{"week": time.strftime("%Y-%m-%d", time.gmtime(k / 1000)),
             "smart": {"net": round(v["smart"][0], 2), "trades": v["smart"][1]},
             "fixed": {"net": round(v["fixed"][0], 2), "trades": v["fixed"][1]}} for k, v in sorted(weeks.items())]
    if span < WEEKS_ENOUGH:
        said = f"{span} week{'s' if span != 1 else ''} of paper: too early"
    elif smart is None or best is None:
        said = "no smart account or no fixed account in the paper lab"
    else:
        ahead = sum(r["smart"]["net"] > r["fixed"]["net"] for r in rows)
        said = (f"smart ${total[smart]:+.2f} against {best} ${total[best]:+.2f} over {span} weeks; smart did better in "
                f"{ahead} of {len(rows)} weeks")
    back = [{"warning": time.strftime("%Y-%m-%d %H:%M", time.localtime(w / 1000)),
             **{who: _recovery(trades, name, w, now_ms) for who, name in (("smart", smart), ("fixed", best)) if name}}
            for w in warnings]
    return {"said": said, "weeks": rows, "smart": smart, "fixed": best, "weeks_span": span,
            "totals": {k: round(total[k], 2) for k in (smart, best) if k}, "warnings": back}


def _recovery(trades: List[Dict[str, Any]], account: str, at: int, now_ms: int) -> str:
    """How long this account took after a warning to stand above its level at the warning again."""
    mine = sorted((int(t["closed_ms"]), float(t["net"])) for t in trades if t["account"] == account)
    level = sum(n for ms, n in mine if ms <= at)
    run, fell = level, False
    for ms, n in mine:
        if ms <= at:
            continue
        run += n
        fell = fell or run < level
        if fell and run > level:
            return f"back above in {(ms - at) / DAY_MS:.0f} days"
    if not fell:
        return "never fell below it"
    return f"not back yet ({(now_ms - at) / DAY_MS:.0f} days so far)"


# ---------- the whole report ----------
def build(root: Path = ROOT, now_ms: Optional[int] = None) -> Dict[str, Any]:
    root, now_ms = Path(root), now_ms or int(time.time() * 1000)
    train = root / "logs" / "training"
    wf, before = _read(train / "walk_forward.json"), _read(train / "adaptation.json")
    c18 = (_read(root / "logs" / "checks" / "checks.json").get("checks") or {}).get("C18") or {}
    warnings = sorted({*((before.get("paper") or {}).get("seen") or []),
                       *([int(c18["when_s"] * 1000)] if c18.get("ok") is False and c18.get("when_s") else [])})
    try:
        trades = [t for t in read_jsonl(root / "logs" / "paper_lab" / "trades.jsonl")
                  if {"account", "closed_ms", "net"} <= t.keys()]
    except OSError:
        trades = []
    sits = [{**s, "said": _situation_said(s)} for s in wf.get("situations") or []]
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "frozen": frozen_gap(wf),
            "situations": {"table": wf.get("table"), "rows": sits,
                           "said": "no walk-forward with the one model yet" if not sits else
                           f"{sum(s['said'] == 'the model did better' for s in sits)} of "
                           f"{sum(s['said'] != 'too few trades to say' for s in sits)} situations with enough trades: "
                           "the model did better than always the best single strategy"},
            "paper": {**paper_weeks(trades, warnings, now_ms), "seen": warnings}}


def report(got: Dict[str, Any]) -> str:
    f, s, p = got["frozen"], got["situations"], got["paper"]
    return "\n".join([
        f"ADAPTATION TEST (B65), made {got['made']}. A report only; not investment advice.",
        "",
        f"1. FROZEN AGAINST LEARNING ({f.get('table') or 'no walk-forward'}): {f['said']}",
        *(f"  {m['month']}  learning {_pct(m['learning'].get('net_bps'))} ({m['learning'].get('n')})  frozen "
          f"{_pct(m['frozen'].get('net_bps'))} ({m['frozen'].get('n')})  gap {_pct(m['gap_bps'])} summed" for m in f["months"]),
        "  Per trade after costs, between brackets the trades taken; the gap is in what the trades summed. The chance",
        "  test is paired by month: each month is one block.",
        "",
        f"2. SITUATION CHOICE (the walk-forward's test months): {s['said']}",
        *(f"  {r['situation']:<28} model {_pct(r['model']['net_bps'])} ({r['model']['n']}: "
          + ", ".join(f"{k} {n}" for k, n in r["model"]["by_strategy"].items()) + f")  best single {r['best']['strategy']} "
          f"{_pct(r['best']['net_bps'])} ({r['best']['n']})  {r['said']}" for r in s["rows"]),
        "  The best single strategy is picked after the fact, which flatters it.",
        "",
        f"3. PAPER OVER WEEKS: {p['said']}",
        *(f"  week of {r['week']}  smart ${r['smart']['net']:+.2f} ({r['smart']['trades']})  "
          f"{p.get('fixed')} ${r['fixed']['net']:+.2f} ({r['fixed']['trades']})" for r in p["weeks"]),
        *(f"  after the drift warning of {w['warning']}: " + "; ".join(f"{k} {v}" for k, v in w.items() if k != "warning")
          for w in p["warnings"]),
        ""])


def write(root: Path = ROOT) -> Dict[str, Any]:
    got = build(root)
    train = Path(root) / "logs" / "training"
    train.mkdir(parents=True, exist_ok=True)
    for name, text in (("adaptation.json", json.dumps(got, indent=1)), ("adaptation.txt", report(got))):
        atomic_write(train / name, text)
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The adaptation test: does the learning adapt when the market changes?")
    ap.add_argument("--root", type=Path, default=ROOT)
    got = write(ap.parse_args(argv).root)
    print(report(got), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
