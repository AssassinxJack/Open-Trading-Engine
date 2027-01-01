"""The loss review, on the newest
replay table (train_all_strategies.read). A report step of the round.

Every losing trade gets one plain cause, the first that fits, so the shares add up to 100%:
  costs only     net between -COST_BPS and 0: before costs it was about even or better (the fixed cost; funding is not
                 split out in the table)
  exit too late  its best point was at least LATE_BPS in profit, then it lost
  out too soon   held under a day, and the coin went the trade's way by more than the cost within a day of the decision
                 (fwd_1d_bps): the table has no exit reason, so this is "stop or exit", not "the stop" for sure
  bad entry      its best point stayed under EARLY_BPS: never really in profit
  wrong situation  the strategy's weak spot (B88: its worst market situation, B65's six)
  other          none of these
A cause whose columns the table does not have says "not measurable yet". Each cause: its share of the losing trades and
of the money lost, per strategy and per market situation. Beside the 100%: how many losers, and how much of the loss,
fall in their strategy's weak spot whatever their main cause.
Missed winners: the replay takes every signal, so they exist for Live only: the newest C17 report (missed_signals.py).
The fix: only a filter can be tested on this table without a new replay. The biggest loss among "wrong situation"
(skip the strategy's weak spot) and "bad entry" (skip the worse third of the situation map's strongest column for that
strategy) becomes the candidate; it is tested in-sample on the same table: trades kept and total net against all,
better in both halves, B32's chance test on the difference, the same sign in most months. "Exit too late" and "out
too soon" need a replay of other exits: proposed only, each as a ledger row. Nothing switches on by itself: a filter
that passes is "a candidate for a paper account pending approval".
(4) Market context: losers against winners on the macro and news columns (top and bottom third) and near each US
announcement (within NEAR_MIN minutes), with B32's chance test, overall, per strategy and per situation.
(5) The engine's own ideas: the situation map's search over every column per strategy, situation and coin group
turned into plain sentences from the measured shares, each with a skip-filter and its cut fixed now; the owner may add
hunches in owner_ideas.json (a bad line is skipped with a message). The NEXT round tests each on the trades it has not
seen (newer than this table): the filter test, Benjamini-Hochberg over the ideas, the chance test, the months; an idea
that holds is counted per round ("held").
(6) Why the model picked it: LightGBM's own per-trade contributions (pred_contrib) on the champion's picks; the losing
picks grouped by situation and by the inputs that pushed them up more than in the winning picks; the worst situation
becomes a skip idea, tested next round like (5).
(7) B209: every test above is a look in the one ledger (tools/evidence.py: each unseen test one look, the in-sample
ones a family), and an input not known at the decision (known_at_decision) is never an idea. Then tools/loss_tests.py
tests one exit or skip change at a time per loss cohort on the outcome table (logs/training/loss_tests.json).
A report only: no model, rule or bot changes. Writes logs/training/loss_review.json and a report. Not investment advice.

  .venv\\Scripts\\python.exe tools\\loss_review.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import announcements  # noqa: E402
import bootstrap  # noqa: E402
import situation_map as sm  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from adaptation import MOODS, TRENDS  # noqa: E402

COST_BPS = 2 * (5.0 + 2.0)        # the rule test's round trip: fee 5 and slip 2 bps a side
LATE_BPS, EARLY_BPS, DAY_MIN = 50.0, 10.0, 1440
CAUSES = ("costs only", "exit too late", "out too soon", "bad entry", "wrong situation", "other")
MONTH_LEAST, P_PASS = 30, 0.05
MARKET = ("spx_1d_pct", "spx_5d_pct", "vix", "usd_5d_pct", "fear_greed", "news_crypto_tone_24h", "news_econ_tone_24h")
NEAR_MIN, SHOWN, IDEAS, PICK_LEAST = 120, 12, 5, 100
OWNER_IDEAS = "owner_ideas.json"   # in the bot folder: [{"strategy", "column", "skip": "top"|"bottom", "situation"?, "coins"?}]
NOT_YET = "not measurable yet"
SAID_PASS = "candidate for a paper account pending approval"


def round_loss_cause(outcome):
    """Reuse the loss-review cutoffs on a linked, settled post-cost outcome."""
    from engine.decisions.round_decision import number

    net, mfe, hold, forward = (number(outcome.get(name))
                               for name in ("net_bps", "mfe_bps", "hold_min", "fwd_1d_bps"))
    if net is None or net >= 0:
        return None
    if net > -COST_BPS:
        return "costs only"
    if mfe is not None and mfe >= LATE_BPS:
        return "exit too late"
    if hold is not None and forward is not None and hold < DAY_MIN and forward > COST_BPS:
        return "out too soon"
    return "bad entry" if mfe is not None and mfe < EARLY_BPS else "other"


def known_at_decision(column: str) -> bool:
    """An input the replay's table knows at the decision (its input and candidate columns), never a forward,
    outcome or result column: a test on anything else is look-ahead and is rejected."""
    return column in sm.columns() or column in ta.OPTIONAL


def situation_name(code: int) -> str:
    return f"{TRENDS[code // 2]}, {MOODS[code % 2]}" if code >= 0 else "situation unknown"


def load(table: Path, *, reader=None, outcome_columns=()) -> Dict[str, Any]:
    import numpy as np
    inputs = ("strategy", "side", "btc_30d_pct", "btc_wild", "mfe_bps", "hold_min", "fwd_1d_bps",
              *(c for c in (*sm.columns(), *ta.OPTIONAL) if c not in ("btc_30d_pct", "btc_wild")))
    extra = tuple(c for c in outcome_columns if c not in inputs)
    data = (ta.read if reader is None else reader)(table, (*inputs, *extra))
    X, net, ts, strat = ta.arrays(data)
    at = {n: k for k, n in enumerate(data["inputs"])}
    outcome = {"outcome": {c: X[:, at[c]] for c in outcome_columns}} if outcome_columns else {}
    X = X[:, :len(inputs)]
    for c in extra:
        del at[c]
    code = np.array([0 if n.startswith("BTC") else 1 if n.startswith("ETH") else 2 for n in data["coin_names"]] or [2],
                    dtype=np.int8)
    group = code[np.frombuffer(data["coin"], dtype=np.uint16)] if len(ts) else np.zeros(0, dtype=np.int8)
    trend, wild = X[:, at["btc_30d_pct"]] * X[:, at["side"]], X[:, at["btc_wild"]]
    with np.errstate(invalid="ignore"):
        sit = np.where(np.isnan(trend) | np.isnan(wild), -1,
                       np.where(trend > sm.UP, 0, np.where(trend < sm.DOWN, 1, 2)) * 2 + (wild >= sm.WILD_AT))
    return {"X": X, "at": at, "net": net, "ts": ts, "strat": strat, "sit": sit, "group": group,
            "coin": np.frombuffer(data["coin"], dtype=np.uint16), "coin_names": data["coin_names"], **outcome}


def weak_spots(d: Dict[str, Any]) -> Dict[int, int]:
    """Each strategy's weak-spot situation code (B88's weak_spot), where it has one."""
    import numpy as np
    out = {}
    for s in np.unique(d["strat"]):
        rows = d["strat"] == s
        w = bootstrap.weak_spot(d["ts"][rows], d["net"][rows], d["sit"][rows])
        if w:
            out[int(s)] = next(c for c in range(6) if situation_name(c) == w["situation"])
    return out


def causes(d: Dict[str, Any], weak: Dict[int, int]) -> Dict[str, Any]:
    """Per losing trade its one cause (an index into CAUSES), and which causes the table can measure."""
    import numpy as np
    X, at, net = d["X"], d["at"], d["net"]
    lose = np.flatnonzero(net < 0)
    mfe, hold, fwd = (X[lose, at[k]] for k in ("mfe_bps", "hold_min", "fwd_1d_bps"))
    in_weak = np.array([weak.get(int(s)) == int(c) for s, c in zip(d["strat"][lose], d["sit"][lose])], dtype=bool)
    with np.errstate(invalid="ignore"):
        tests = [net[lose] > -COST_BPS, mfe >= LATE_BPS, (hold < DAY_MIN) & (fwd > COST_BPS), mfe < EARLY_BPS, in_weak]
    measurable = [True, bool((~np.isnan(mfe)).any()), bool((~np.isnan(fwd)).any() and (~np.isnan(hold)).any()),
                  bool((~np.isnan(mfe)).any()), bool(weak)]
    cause = np.full(len(lose), len(CAUSES) - 1)
    for k in reversed(range(len(tests))):   # the first that fits wins
        cause = np.where(tests[k], k, cause)
    return {"rows": lose, "cause": cause, "in_weak": in_weak, "measurable": measurable + [True]}


def shares(loss, cause, keep=None) -> List[Dict[str, Any]]:
    import numpy as np
    keep = np.ones(len(loss), dtype=bool) if keep is None else keep
    n, total = int(keep.sum()), float(loss[keep].sum())
    return [{"cause": name, "n": int(((cause == k) & keep).sum()),
             "share": round(float(((cause == k) & keep).sum()) / n, 4) if n else 0.0,
             "loss_share": round(float(loss[(cause == k) & keep].sum()) / total, 4) if total else 0.0}
            for k, name in enumerate(CAUSES)]


def test_filter(d: Dict[str, Any], rows, skip, label: str, who: str, in_sample: bool = True) -> Dict[str, Any]:
    """These trades (row numbers) kept by the filter against all of them."""
    import numpy as np
    kept = rows[~skip[rows]]
    net, ts = d["net"], d["ts"]
    out: Dict[str, Any] = {"filter": label, "strategy": who, "in_sample": in_sample,
                           "trades_all": int(len(rows)), "trades_kept": int(len(kept))}
    if len(kept) < sm.LEAST or len(rows) - len(kept) < 1:
        return {**out, "passed": False, "said": "too few trades kept, or nothing skipped: no test"}
    mid = np.median(ts[rows])
    halves = [float(net[kept][ts[kept] < mid].mean() - net[rows][ts[rows] < mid].mean()),
              float(net[kept][ts[kept] >= mid].mean() - net[rows][ts[rows] >= mid].mean())]
    n = len(kept) + len(rows)
    series = np.concatenate([net[kept] * n / len(kept), -net[rows] * n / len(rows)])
    c = bootstrap.chance(np.concatenate([ts[kept], ts[rows]]), series, drawdown=False)
    p = c["p"]
    month = lambda r: ts[r].astype("datetime64[ms]").astype("datetime64[M]")  # noqa: E731
    mk, ma, signs = month(kept), month(rows), []
    for m in np.unique(ma):
        a, b = net[kept][mk == m], net[rows][ma == m]
        if len(a) >= MONTH_LEAST:
            signs.append(a.mean() > b.mean())
    total_kept, total_all = float(net[kept].sum()), float(net[rows].sum())
    passed = (min(halves) > 0 and p is not None and p < P_PASS and total_kept > total_all
              and bool(signs) and sum(signs) * 3 >= 2 * len(signs))
    return {**out, "per_trade_kept_bps": round(float(net[kept].mean()), 2), "per_trade_all_bps": round(float(net[rows].mean()), 2),
            "total_kept_bps": round(total_kept, 1), "total_all_bps": round(total_all, 1),
            "halves_better_bps": [round(h, 2) for h in halves], "p": p, "months": len(signs), "months_better": int(sum(signs)),
            "passed": bool(passed), "said": SAID_PASS if passed else "does not hold up",
            "chance": {k: c.get(k) for k in ("n", "blocks", "block_days", "mean", "low", "high", "p")}}   # its ledger line


def gap_test(d: Dict[str, Any], rows, inside) -> Optional[Dict[str, Any]]:
    """The share of these rows' losers inside against the share of their winners, and B32's chance test (one series
    whose mean is the gap; p: the chance the losers are not more often inside)."""
    import numpy as np
    lose, win = rows[d["net"][rows] < 0], rows[d["net"][rows] > 0]
    if min(len(lose), len(win)) < sm.LEAST:
        return None
    x = inside.astype(float)
    n = len(lose) + len(win)
    series = np.concatenate([x[lose] * n / len(lose), -x[win] * n / len(win)])
    p = bootstrap.chance(np.concatenate([d["ts"][lose], d["ts"][win]]), series, drawdown=False)["p"]
    return {"losers": round(float(x[lose].mean()), 4), "winners": round(float(x[win].mean()), 4), "p": p,
            "n_losers": int(len(lose)), "n_winners": int(len(win))}


def market_context(d: Dict[str, Any]) -> Dict[str, Any]:
    """(4) Losers against winners in the top and bottom third of each macro and news column and near each announcement,
    over all trades, per strategy and per situation."""
    import numpy as np
    scopes = [("all", np.arange(len(d["net"])))]
    scopes += [(ta.STRATEGIES[int(s)], np.flatnonzero(d["strat"] == s)) for s in np.unique(d["strat"])]
    scopes += [(situation_name(int(c)), np.flatnonzero(d["sit"] == c)) for c in np.unique(d["sit"]) if c >= 0]
    marks, missing = [], []
    for col in MARKET:
        x = d["X"][:, d["at"][col]] if col in d["at"] else None
        split = sm.thirds(x) if x is not None else None
        if split is None:
            missing.append(col)
            continue
        marks += [(f"{col} in its top third", split[0]), (f"{col} in its bottom third", split[1])]
    for kind in announcements.KINDS:
        cols = [d["at"].get(f"{kind}_{w}_min") for w in ("to", "since")]
        if None in cols or np.isnan(d["X"][:, cols]).all():
            missing.append(f"{kind} announcements")
            continue
        with np.errstate(invalid="ignore"):
            marks.append((f"within {NEAR_MIN // 60} h of {kind.upper()}", (d["X"][:, cols] <= NEAR_MIN).any(axis=1)))
    found = []
    for where, rows in scopes:
        for label, inside in marks:
            got = gap_test(d, rows, inside)
            if got:
                found.append({"where": where, "mark": label, **got})
    found.sort(key=lambda r: r["winners"] - r["losers"])
    return {"rows": found[:SHOWN * 3], "missing": [f"{m}: {NOT_YET}" for m in missing], "tests": len(found)}


def _place(d: Dict[str, Any], idea: Dict[str, Any], picks=None):
    """The trades an idea speaks of: a strategy (or the champion's picks), maybe one situation and one coin group."""
    import numpy as np
    if idea.get("source") == "model":
        place = picks if picks is not None else np.zeros(len(d["net"]), dtype=bool)
    else:
        place = d["strat"] == ta.STRATEGIES.index(idea["strategy"])
    if idea.get("situation", "all markets") != "all markets":
        place = place & (d["sit"] == next(c for c in range(6) if situation_name(c) == idea["situation"]))
    if idea.get("coins", "all coins") != "all coins":
        place = place & (d["group"] == sm.GROUPS.index(idea["coins"]))
    return place


def _skip(d: Dict[str, Any], idea: Dict[str, Any]):
    import numpy as np
    if idea.get("source") == "model":
        return d["sit"] == next(c for c in range(6) if situation_name(c) == idea["skip_situation"])
    x = d["X"][:, d["at"][idea["column"]]]
    with np.errstate(invalid="ignore"):
        return (x >= idea["cut"]) if idea["skip"] == "top" else (x <= idea["cut"])


def make_idea(d: Dict[str, Any], strategy: str, column: str, skip: str, situation: str = "all markets",
              coins: str = "all coins", source: str = "engine") -> Optional[Dict[str, Any]]:
    """A skip-filter with its cut fixed on this table, its sentence from the measured shares, tested in-sample now."""
    import numpy as np
    idea = {"source": source, "strategy": strategy, "situation": situation, "coins": coins, "column": column, "skip": skip}
    rows = np.flatnonzero(_place(d, idea))
    split = sm.thirds(d["X"][rows, d["at"][column]])
    if split is None:
        return None
    x = d["X"][rows, d["at"][column]]
    idea["cut"] = float(x[split[0]].min() if skip == "top" else x[split[1]].max())
    got = gap_test(d, rows, _skip(d, idea))
    if got is None:
        return None
    where = "" if situation == "all markets" else f" in {situation} markets"
    where += "" if coins == "all coins" else f" on {coins}"
    idea["sentence"] = (("owner's hunch: " if source == "owner" else "") + f"{strategy} loses more when {column} is in its "
                        f"{skip} third{where}: {got['losers']:.0%} of its losers against {got['winners']:.0%} of its winners")
    idea["until_ms"] = int(d["ts"].max())
    idea["in_sample"] = test_filter(d, rows, _skip(d, idea), f"skip {strategy}{where} when {column} is in its {skip} third", strategy)
    return idea


def engine_ideas(d: Dict[str, Any], train: Path) -> List[Dict[str, Any]]:
    """(5) The situation map's strongest tests on the trade's own result (B104 searched every column per strategy,
    situation and coin group), each as a skip of its worse third."""
    try:
        smap = json.loads((Path(train) / "situation_map.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out, seen = [], set()
    for t in [*(smap.get("survivors") or []), *(smap.get("strongest") or [])]:
        key = (t.get("strategy"), t.get("situation"), t.get("coins"), t.get("column"))
        if t.get("result") != "net_bps" or key in seen or t.get("column") not in d["at"] or t.get("strategy") not in ta.STRATEGIES \
                or not known_at_decision(t["column"]):
            continue
        seen.add(key)
        idea = make_idea(d, t["strategy"], t["column"], "bottom" if t["diff_bps"] > 0 else "top", t["situation"], t["coins"])
        if idea:
            out.append(idea)
        if len(out) >= IDEAS:
            break
    return out


def owner_ideas(d: Dict[str, Any], root: Path) -> List[Dict[str, Any]]:
    """The owner's hunches (optional); a line that does not fit is skipped with a message."""
    f = Path(root) / OWNER_IDEAS
    try:
        lines = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    except ValueError as e:
        print(f"{OWNER_IDEAS}: not readable ({e}); no hunches this round", flush=True)
        return []
    out = []
    for k, h in enumerate(lines if isinstance(lines, list) else []):
        ok = (isinstance(h, dict) and h.get("strategy") in ta.STRATEGIES and h.get("column") in d["at"]
              and known_at_decision(h["column"])   # never a column known only after the decision
              and h.get("skip") in ("top", "bottom")
              and h.get("situation", "all markets") in ("all markets", *(situation_name(c) for c in range(6)))
              and h.get("coins", "all coins") in ("all coins", *sm.GROUPS))
        idea = make_idea(d, h["strategy"], h["column"], h["skip"], h.get("situation", "all markets"),
                         h.get("coins", "all coins"), "owner") if ok else None
        if idea is None:
            print(f"{OWNER_IDEAS}: line {k + 1} skipped (needs strategy, a column known at the decision, skip top or "
                  "bottom; or too few trades)", flush=True)
        else:
            out.append(idea)
    return out


def test_ideas(d: Dict[str, Any], prev: Dict[str, Any], picks) -> tuple:
    """The last round's ideas on the trades they have not seen (newer than their table): the filter test, then
    Benjamini-Hochberg over them. Ideas without new trades wait for the next round."""
    import numpy as np
    tested, waiting = [], []
    for idea in prev.get("ideas") or []:
        try:
            new = _place(d, idea, picks) & (d["ts"] > idea["until_ms"])
            skip = _skip(d, idea)
        except (KeyError, ValueError, StopIteration):
            continue   # a column or strategy this table no longer has
        if not new.any():
            waiting.append(idea)
            continue
        got = test_filter(d, np.flatnonzero(new), skip, idea["sentence"], idea["strategy"], in_sample=False)
        tested.append({**got, "source": idea["source"], "key": _key(idea)})
    with_p = [t for t in tested if t.get("p") is not None]
    if with_p:
        sm.holds(with_p, P_PASS)
    held = dict(prev.get("held") or {})
    for t in tested:
        t["passed"] = bool(t["passed"] and t.get("holds"))
        t["said"] = (f"held on unseen trades ({held.get(t['key'], 0) + 1} round(s)); " + SAID_PASS) if t["passed"] else \
            ("does not hold up on unseen trades" if "total_kept_bps" in t else t["said"])
        held[t["key"]] = held.get(t["key"], 0) + 1 if t["passed"] else 0
    return tested, waiting, held


def _key(idea: Dict[str, Any]) -> str:
    return "|".join(str(idea.get(k)) for k in ("source", "strategy", "situation", "coins", "column", "skip", "skip_situation"))


def why_picked(d: Dict[str, Any], model: Path) -> Dict[str, Any]:
    """(6) The champion's picks: per situation the share of its losing picks, and the inputs that pushed losing picks
    up more than winning ones (LightGBM's pred_contrib); the worst situation becomes a skip idea."""
    import numpy as np
    try:
        feats = json.loads(Path(model).with_suffix(".json").read_text(encoding="utf-8")).get("features") or []
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(model))
    except (OSError, ValueError, ImportError):
        return {"said": f"{NOT_YET}: no champion model ({Path(model).name})"}
    if not feats or any(f not in d["at"] for f in feats):
        return {"said": f"{NOT_YET}: the table lacks the champion's inputs"}
    Xm = d["X"][:, [d["at"][f] for f in feats]].astype(np.float64)
    pick = booster.predict(Xm) > 0
    rows = np.flatnonzero(pick)
    lose = d["net"][rows] < 0
    if lose.sum() < PICK_LEAST or (~lose).sum() < PICK_LEAST:
        return {"said": f"{NOT_YET}: too few picks", "picks": pick, "model": Path(model).name}
    contrib = booster.predict(Xm[rows], pred_contrib=True)[:, :-1]
    def pushed(mask):
        gap = contrib[mask & lose].mean(axis=0) - contrib[mask & ~lose].mean(axis=0)
        return [{"input": feats[k], "more_score": round(float(gap[k]), 5)} for k in np.argsort(-gap)[:3] if gap[k] > 0]
    sits = []
    for c in np.unique(d["sit"][rows]):
        m = d["sit"][rows] == c
        if c < 0 or (m & lose).sum() < PICK_LEAST or (m & ~lose).sum() < PICK_LEAST:
            continue
        sits.append({"situation": situation_name(int(c)), "losing_share": round(float((m & lose).sum() / lose.sum()), 4),
                     "net_bps": round(float(d["net"][rows][m].sum()), 1), "trusted": pushed(m)})
    sits.sort(key=lambda s: s["net_bps"])
    out = {"model": Path(model).name, "picks": pick, "n_picks": int(len(rows)), "losing": int(lose.sum()),
           "trusted": pushed(np.ones(len(rows), dtype=bool)), "situations": sits}
    if sits and sits[0]["net_bps"] < 0:
        w = sits[0]
        top = w["trusted"][0]["input"] if w["trusted"] else "no single input"
        idea = {"source": "model", "strategy": "the champion's picks", "situation": "all markets", "coins": "all coins",
                "column": None, "skip": "situation", "skip_situation": w["situation"], "until_ms": int(d["ts"].max()),
                "sentence": f"most losing picks in {w['situation']} markets ({w['losing_share']:.0%} of them), where the "
                            f"model trusted {top} too much"}
        idea["in_sample"] = test_filter(d, rows, _skip(d, idea), f"skip the champion's picks in {w['situation']} markets",
                                        idea["strategy"])
        out["idea"] = idea
    return out


def review(table: Path, train: Path, root: Optional[Path] = None, prev: Optional[Dict[str, Any]] = None,
           d: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import numpy as np
    root = Path(root) if root else Path(train).parents[1]
    d = load(table) if d is None else d
    weak = weak_spots(d)
    c = causes(d, weak)
    lose, cause = c["rows"], c["cause"]
    loss = -d["net"][lose]
    overall = shares(loss, cause)
    for row, ok in zip(overall, c["measurable"]):
        row["measurable"] = ok
    by_strategy = {ta.STRATEGIES[int(s)]: shares(loss, cause, d["strat"][lose] == s) for s in np.unique(d["strat"][lose])}
    by_situation = {situation_name(int(s)): shares(loss, cause, d["sit"][lose] == s) for s in np.unique(d["sit"][lose])}
    side = {"n": int(c["in_weak"].sum()), "share": round(float(c["in_weak"].mean()), 4) if len(lose) else 0.0,
            "loss_share": round(float(loss[c["in_weak"]].sum() / loss.sum()), 4) if loss.sum() else 0.0}
    fix: Optional[Dict[str, Any]] = None
    picks = [(sum(loss[(cause == CAUSES.index(k))]), k) for k in ("wrong situation", "bad entry")
             if c["measurable"][CAUSES.index(k)]]
    for _amount, k in sorted(picks, reverse=True):
        strategy_loss = {int(s): float(loss[(cause == CAUSES.index(k)) & (d["strat"][lose] == s)].sum())
                         for s in np.unique(d["strat"][lose])}
        s = max(strategy_loss, key=strategy_loss.get)
        if k == "wrong situation" and s in weak:
            fix = test_filter(d, np.flatnonzero(d["strat"] == s), d["sit"] == weak[s],
                              f"skip {ta.STRATEGIES[s]} in {situation_name(weak[s])} markets", ta.STRATEGIES[s])
        elif k == "bad entry":
            fix = column_filter(d, s, train)
        if fix:
            fix["from_cause"] = k
            break
    missed = sorted(Path(train).glob("gemist_live_*.txt"))
    model = why_picked(d, root / "models" / f"lightgbm_all_{ta.rule_of(table)}.txt")
    ideas = engine_ideas(d, train) + owner_ideas(d, root) + ([model.pop("idea")] if model.get("idea") else [])
    tested, waiting, held = test_ideas(d, prev or {}, model.pop("picks", None))
    return {"context": market_context(d), "ideas": ideas + waiting, "new_ideas": len(ideas), "tested": tested, "held": held,
            "why_picked": model, "made": time.strftime("%Y-%m-%d %H:%M"), "table": Path(table).name, "trades": int(len(d["net"])),
            "losers": int(len(lose)), "loss_bps": round(float(loss.sum()), 1), "cost_bps": COST_BPS,
            "causes": overall, "by_strategy": by_strategy, "by_situation": by_situation, "weak_spot_side": side,
            "weak_spots": {ta.STRATEGIES[s]: situation_name(c_) for s, c_ in weak.items()}, "fix": fix,
            "proposals": [{"name": "exit too late", "idea": "a replay with a closer profit take or a trailing stop once "
                           f"{LATE_BPS:.0f} bps up", "share": overall[CAUSES.index("exit too late")]["loss_share"]},
                          {"name": "out too soon", "idea": "a replay with a wider stop or a later stop to entry",
                           "share": overall[CAUSES.index("out too soon")]["loss_share"]}],
            "missed_winners": {"report": missed[-1].name} if missed else "not measurable yet: no C17 report"}


def column_filter(d: Dict[str, Any], s: int, train: Path) -> Optional[Dict[str, Any]]:
    """For "bad entry": the situation map's strongest column for this strategy's own result; skip its worse third."""
    try:
        smap = json.loads((Path(train) / "situation_map.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = ta.STRATEGIES[s]
    best = next((t for t in smap.get("survivors") or [] if t.get("strategy") == name and t.get("result") == "net_bps"
                 and t.get("situation") == "all markets" and t.get("coins") == "all coins" and t["column"] in d["at"]), None)
    if best is None:
        return None
    import numpy as np
    rows = d["strat"] == s
    x = d["X"][:, d["at"][best["column"]]]
    split = sm.thirds(x[rows])
    if split is None:
        return None
    hi, lo = split
    worse = np.zeros(len(x), dtype=bool)
    worse[np.flatnonzero(rows)[lo if best["diff_bps"] > 0 else hi]] = True
    return test_filter(d, np.flatnonzero(rows), worse, f"skip {name} in the {'bottom' if best['diff_bps'] > 0 else 'top'} "
                                                        f"third of {best['column']}", name)


def ledger_lines(got: Dict[str, Any], table: Path) -> List[Dict[str, Any]]:
    """Each idea tested on unseen trades is one ledger look; the in-sample tests (the fix, the ideas' own, the
    market context's) one family of looks. The table's net is after the fixed costs, so no line here may reject."""
    import evidence
    table = Path(table)
    parquet = ta._fresh_parquet(table)
    with (parquet.open("rb") if parquet else gzip.open(table, "rb")) as source:
        version = hashlib.file_digest(source, "sha256").hexdigest()
    common = dict(data_window=[version], compared_to="every trade of the idea's place")
    rows = [evidence.line("loss review idea (unseen)", t["key"], t.get("chance"), **common) for t in got["tested"]]
    tried = [*([got["fix"]] if got.get("fix") else []),
             *(i["in_sample"] for i in got["ideas"][:got.get("new_ideas", 0)] if "in_sample" in i)]   # waiting ones counted before
    looks = len(tried) + int(got["context"]["tests"])
    if looks:
        rows.append(evidence.line("loss review in-sample", ta.rule_of(table), None, looks=looks, data_window=[version],
                                  p_list=[*(t["p"] for t in tried if t.get("p") is not None),
                                          *(r["p"] for r in got["context"]["rows"] if r.get("p") is not None)]))
    return rows


def report(got: Dict[str, Any]) -> str:
    pct = lambda v: f"{v * 100:.0f}%"  # noqa: E731
    out = [f"LOSS REVIEW (B125), made {got['made']}, on {got['table']}",
           f"{got['losers']} of {got['trades']} trades lost, {got['loss_bps'] / 100:.1f}% in all (per-trade results added).",
           "", "WHY THEY LOST (each loser one cause, the first that fits; the shares add up to 100%):"]
    for r in got["causes"]:
        out.append(f"  {r['cause']:<16} {pct(r['share']):>5} of the losers, {pct(r['loss_share']):>5} of the loss"
                   + ("" if r.get("measurable", True) else "   (not measurable yet: the table lacks its columns)"))
    w = got["weak_spot_side"]
    out += ["", f"Beside the 100%: {w['n']} losers ({pct(w['share'])}, {pct(w['loss_share'])} of the loss) fell in their "
            "strategy's weak spot, whatever their main cause. Weak spots: "
            + (", ".join(f"{k}: {v}" for k, v in got["weak_spots"].items()) or "none"), ""]
    out.append("PER STRATEGY (share of its losers / of its loss):")
    for name, rows in got["by_strategy"].items():
        out.append(f"  {name}: " + ", ".join(f"{r['cause']} {pct(r['share'])}/{pct(r['loss_share'])}" for r in rows if r["n"]))
    f = got["fix"]
    out += ["", "THE FIX TO TEST (in-sample, on this same table):"]
    if not f:
        out.append("  none: no weak spot or column to filter on.")
    elif "total_kept_bps" not in f:
        out.append(f"  {f['filter']}: {f['said']}.")
    else:
        out += [f"  {f['filter']} (from \"{f['from_cause']}\"): keeps {f['trades_kept']} of {f['trades_all']} trades; "
                f"per trade {f['per_trade_kept_bps'] / 100:+.2f}% against {f['per_trade_all_bps'] / 100:+.2f}%; "
                f"in total {f['total_kept_bps'] / 100:+.1f}% against {f['total_all_bps'] / 100:+.1f}%.",
                f"  Better in the halves by {f['halves_better_bps'][0] / 100:+.2f}% and {f['halves_better_bps'][1] / 100:+.2f}%, "
                f"chance p {f['p']:.3f}, better in {f['months_better']} of {f['months']} months: {f['said']}."]
    out += ["", "PROPOSED, needs a replay of other exits:"]
    out += [f"  {p['name']} ({pct(p['share'])} of the loss): {p['idea']}" for p in got["proposals"]]
    out += ["", "MARKET CONTEXT (losers against winners; p: B32's chance test that the losers are not more often there):"]
    out += [f"  {r['where']}: {pct(r['losers'])} of the losers against {pct(r['winners'])} of the winners {r['mark']} "
            f"(p {r['p']:.3f})" for r in got["context"]["rows"][:SHOWN]] or ["  none to show"]
    out += [f"  {m}" for m in got["context"]["missing"]]
    out += ["", "THE ENGINE'S IDEAS (in-sample now; the next round tests each on trades it has not seen):"]
    out += [f"  - {i['sentence']}. Filter in-sample: {i['in_sample']['said']}." for i in got["ideas"]] or ["  none yet"]
    out += ["", "LAST ROUND'S IDEAS ON UNSEEN TRADES (many-tests correction over them):"]
    out += [f"  - {t['filter']}: {t['said']}" + (f" (keeps {t['trades_kept']} of {t['trades_all']}, p {t['p']:.3f})"
                                                if t.get("p") is not None else "") for t in got["tested"]] or ["  none yet"]
    w = got["why_picked"]
    out += ["", "WHY THE MODEL PICKED IT (LightGBM's own contributions on the champion's picks):"]
    if "situations" not in w:
        out.append(f"  {w['said']}")
    else:
        out.append(f"  {w['model']}: {w['n_picks']} picks, {w['losing']} lost. Inputs that pushed losing picks up more: "
                   + (", ".join(t["input"] for t in w["trusted"]) or "none"))
        out += [f"  {s['situation']}: {pct(s['losing_share'])} of the losing picks, {s['net_bps'] / 100:+.1f}% in all; trusted "
                + (", ".join(t["input"] for t in s["trusted"]) or "nothing in particular") for s in w["situations"]]
    mw = got["missed_winners"]
    out += ["", "MISSED WINNERS (Live only; the replay takes every signal): "
            + (f"see {mw['report']}" if isinstance(mw, dict) else mw),
            "", "NOTES", "  - In-sample: a filter found and tested on the same table proves nothing by itself.",
            "  - Nothing switches on by itself. Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B125: the loss review on the newest replay table (a report only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--table", default="")
    a = ap.parse_args(argv)
    train = Path(a.root) / "logs" / "training"
    table = ta.newest_table(train, a.table)
    if table is None:
        print("No replay table yet: the learning round makes one.", flush=True)
        return 0
    try:
        prev = json.loads((train / "loss_review.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}
    import evidence
    import loss_tests   # here, not at the top: a worker that imports this file never needs it
    with loss_tests._b379_load(table, Path(a.root)) as d:
        got = review(table, train, Path(a.root), prev, d)
        evidence.append(train, ledger_lines(got, table))   # B125's tests are looks on the one many-tests list
        try:   # B209's tests never cost the loss review its report
            one = loss_tests.run(Path(a.root), table, d)
            loss_tests.write(Path(a.root), one)
            print(f"Loss one-change tests (B209): {one['said']}.", flush=True)
        except Exception as e:  # noqa: BLE001
            if isinstance(e, evidence.LedgerBusy):
                raise   # its looks were not written; the step fails and runs again, nothing saved as done
            print(f"Loss one-change tests (B209) did not run: {type(e).__name__}: {e}", flush=True)
    atomic_write(train / "loss_review.json", json.dumps(got))
    atomic_write((train / f"loss_review_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    top = max(got["causes"], key=lambda r: r["loss_share"])
    print(f"Loss review (B125) on {table.name}: {got['losers']} losers; most of the loss: {top['cause']} "
          f"({top['loss_share']:.0%}). A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
