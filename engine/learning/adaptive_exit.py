"""Train an adaptive exit policy.

    .venv\\Scripts\\python.exe tools\\adaptive_exit.py      writes logs\\training\\adaptive_exit.json, a report, the ledger

The exit is chosen at entry, frozen in the trade: B128 picks the exit's parameters once per trade; it never changes an
exit while a position is open (that is B166's in-position challenger). The choice is an exit-variant id of B164a's
outcome table (outcomes.variants() names: "auto_bodem", "cow_milker", "cap 0.5% · lock +50 bps · keep 67%", ...), so
B165 scores entry x exit with the same ids (exit_id()).
From B164a's outcome table (tools/outcomes.py: every signal with the trade each exit variant makes of it, the newest
six months), it learns per cell which exit to use: the cell is the strategy, the market
situation at the decision (BTC's 30-day move in the trade's direction and BTC's wildness, as tools/cow_estimate.py) and
the coin group (situation_map.GROUPS). Only what is known when the decision is made picks the exit: MFE, MAE, the
holding time and the result are labels, never inputs (tests/test_adaptive_exit.py withholds and shuffles them).
  - B242a : the CHOICES are every exit of the outcome table (outcomes.variants(),
    by name: today's six exits, B160's Cow grid, and B241's "<rule> stop x1.5|x2" and "<rule> be x1.5|x2" once the
    table has them), with auto_bodem, today's exit, first: the static control. An exit the store holds no row of in
    the window yet is left out by name ("not_stored"); every other one is scored on IDENTICAL entries: the same
    decisions for every exit, a decision missing or unfinished under any one is left out of all. The score is the
    executable net: after the fees AND the slippage of the fill simulation (outcomes.rows' simulated column,
    fill_sim.costs_of). Some choices have a wider first stop than auto_bodem (B241 "stop x1.5|x2"): still a stop.
  - Inputs: INPUTS only, columns of the round's table known at the decision; check_inputs() refuses any label
    (LABELS: the net, the exit reason, MFE, MAE, the holding time) as look-ahead.
  - The exit at entry (this file) and the in-trade hold/close (B166, tools/inposition.py) are judged apart: each has
    its own ledger lines and its own verdict in the report, never mixed (ANSWER: proven / rejected / not enough
    evidence yet).
  - A cell picks the choice with the highest LOWER bound of its 7-day block range after the simulated costs (the chance
    test, tools/bootstrap.py), and only with MIN_N trades on MIN_WEEKS weeks; else its broader cell decides (strategy
    and situation, then strategy, then all). auto_bodem stays unless another is strictly better: keeping what we have
    is a valid answer.
  - Every fixed exit and B160's static variants are the controls; the policy and each control are looks in B152's
    ledger (the simulated row), on the window's newest month after learning on the months before it.
  - The policy learned on the whole window is written to models/adaptive_exit.json and frozen as a B152 candidate
    (models/frozen.json) once; while it is frozen it is not rewritten, and each round judges it only on trades decided
    after its freeze plus the embargo, against zero and against auto_bodem. A credible negative, or no credible
    positive within evidence.TIMEOUT_WEEKS, sets it aside: the next run learns and freezes a new one.
  - DEMO_ACCOUNT is one Demo paper account: it loads the frozen policy and picks the exit at entry with
    exit_id(). It is labelled unproven and never qualifies for Live. It does not change any other account.
It never changes Live or any exit, entry, size or risk value. Not investment advice. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write, durable_replace  # noqa: E402
import binance_candles as bc  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import outcomes as ot  # noqa: E402
import train_all_strategies as ta  # noqa: E402
import train_entry_model as tm  # noqa: E402
from situation_map import DOWN, GROUPS, MOODS, TRENDS, UP, WILD_AT  # noqa: E402

NAME, POLICY, WHAT = "adaptive_exit", "adaptive_exit.json", "adaptive exit"
MIN_N, MIN_WEEKS = 300, evidence.WEEKS
FORMAL_WEEKS = 16   # the one formal window of a frozen comparison (MIN_WEEKS still decides a cell's exit)
CONTROL = "auto_bodem"   # today's exit: the static control, always a column and always in the comparison
INPUTS = ("strategy", "side", "btc_30d_pct", "btc_wild")   # the decision-time inputs of the round's table: the cell
LABELS = frozenset(("net_bps", "net_sim_bps", "reason", *ot.bt.OUTCOME))   # how a trade went: never an input
ANSWER = {"credible positive": "proven", "credible negative": "rejected", "inconclusive": "not enough evidence yet"}
DEMO_ACCOUNT = {"name": "breakout adaptive exit fut 10x (unproven)", "strategy": "breakout", "market": "fut",
                "lev": 10, "policy": f"models/{POLICY}", "on": True, "unproven": True}   # paper lab loads this one account


def choices() -> List[str]:
    """Auto_bodem (today's, the control) first, then every other exit of the outcome table, by name, so a
    variant added there (B241's ATR ones) is a choice by itself."""
    return [CONTROL, *(n for n, _b, _o in ot.variants() if n != CONTROL)]


def check_inputs(inputs) -> Tuple[str, ...]:
    """The inputs a pick may use: refused when one is only known after the trade (look-ahead)."""
    leak = sorted(set(inputs) & LABELS)
    if leak:
        raise ValueError(f"look-ahead: {', '.join(leak)} is known only after the trade, never an input")
    return tuple(inputs)


def situation(trend: float, wild: float) -> str:
    """The market at the decision, from inputs known then (as tools/cow_estimate.py)."""
    if trend != trend or wild != wild:
        return "situation unknown"
    t = 0 if trend > UP else 1 if trend < DOWN else 2
    return f"{TRENDS[t]}, {MOODS[int(wild >= WILD_AT)]}"


def group(coin: str) -> str:
    base = coin.upper().removesuffix("USDT")
    return GROUPS[0] if base == "BTC" else GROUPS[1] if base == "ETH" else GROUPS[2]


def ladder(strategy: str, sit: str, grp: str) -> List[str]:
    """The cell and its broader cells, narrowest first."""
    return [f"{strategy}|{sit}|{grp}", f"{strategy}|{sit}", strategy, "all"]


def choose(policy: Dict[str, Any], strategy: str, sit: str, grp: str) -> str:
    """The exit the policy picks for a decision: only from what is known at the decision (its cell)."""
    cells = policy.get("cells") or {}
    return next((cells[c] for c in ladder(strategy, sit, grp) if c in cells), "auto_bodem")


def load_policy(root: Path) -> Optional[Dict[str, Any]]:
    """The frozen policy, or None. The file's hash must be in models/frozen.json, and cells must be non-empty.
    Demo calls this every scan and reloads when the file bytes change. The Demo account is not stored in the file."""
    path = Path(root) / "models" / POLICY
    try:
        raw = path.read_bytes()
        got = json.loads(raw)
        frozen = json.loads((Path(root) / "models" / "frozen.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    digest = hashlib.sha256(raw).hexdigest()[:16]
    if digest not in frozen or not isinstance(got, dict) or not got.get("cells"):
        return None
    return got


def pick(policy: Optional[Dict[str, Any]], strategy: str, coin: str, side_sign: int, btc_30d, wild) -> str:
    """The exit id at entry. Same function as the replay: exit_id from the decision-time cell only."""
    trend = float("nan") if btc_30d is None else float(btc_30d) * side_sign
    wild_v = float("nan") if wild is None else float(wild)
    return exit_id(policy or {"cells": {}}, strategy, situation(trend, wild_v), group(coin))


def exit_id(policy: Dict[str, Any], strategy: str, sit: str, grp: str) -> str:
    """B165's interface: the outcome table's exit-variant id this policy gives a decision at its entry (choose())."""
    vid = choose(policy, strategy, sit, grp)
    assert vid in {n for n, _b, _o in ot.variants()}, vid   # always an id of the outcome table
    return vid


def load(root: Path, spans, current=None) -> Dict[str, Any]:
    """The window's decisions with every variant's simulated net: {"keys": [(coin, strategy, ms)], "cell": [(strategy,
    situation, group)], "ms", "sim" (decisions x variants, NaN where missing), "names"}. A decision whose exit the
    candles do not reach yet under some variant, or missing from one, is left out of all ("left_out"): identical
    entries. A variant without a single row in the window (not replayed yet) is left out by name ("not_stored").
    current: B310, (first ms, data end, decision table) of the running month's daily append (outcomes.current_span, as
    the strategy selector reads it): its decisions join, so a frozen policy is judged on days after its freeze before
    the month's archive is whole."""
    import numpy as np
    root = Path(root)
    train = root / "logs" / "training"
    table = ot.main_table(train)
    names = [n for n, _b, _o in ot.variants()]
    keys, cell, index, known = [], [], {}, []
    ranked = ot.load_scope(root)
    admitted = set(ranked["ranked"]) if ranked else None
    excluded = set()
    spans = list(spans)
    sources = [(table, spans)] if table is not None and spans else []
    if current is not None and table is not None:
        spans.append(tuple(current[:2]))
        sources.append((current[2], [tuple(current[:2])]))
    for source, inside_of in sources:   # the decision-time inputs of each decision
        data = ta.read(source, check_inputs(INPUTS))
        X, _net, ts, strat = ta.arrays(data)
        coins = data["coin_names"]
        coin = np.frombuffer(data["coin"], dtype=np.uint16)
        inside = np.zeros(len(ts), dtype=bool)
        for lo, hi in inside_of:
            inside |= (ts >= lo) & (ts < hi)
        inside &= strat < len(ta.STRATEGIES)
        for k in np.flatnonzero(inside):
            key = (coins[coin[k]], ta.STRATEGIES[int(strat[k])], int(ts[k]))
            if admitted is not None and key[0] not in admitted:
                excluded.add(key[0])
            if key in index:
                continue
            index[key] = len(keys)
            keys.append(key)
            cell.append((key[1], situation(float(X[k, 2] * X[k, 1]), float(X[k, 3])), group(key[0])))
            known.append(bool(np.isfinite(X[k, 1:4]).all()))   # Demo's domain, every cell input known
    sim = np.full((len(keys), len(names)), np.nan, dtype=np.float64)
    bad = np.zeros(len(keys), dtype=bool)
    col = {n: j for j, n in enumerate(names)}
    for sym, name, strategy, ms, _fixed, s, reason, _mfe, _mae, _hold in ot.rows(root, names, None, spans):
        k = index.get((sym, strategy, int(ms)))   # MFE, MAE and the holding time are read past: labels never steer it
        if k is None:
            continue
        sim[k, col[name]] = s
        bad[k] |= reason in ot.UNFINISHED
    stored = ~np.isnan(sim).all(axis=0)
    stored[col[CONTROL]] = True   # the control is never dropped: without it every decision is left out
    sim = sim[:, stored]
    keep = ~bad & ~np.isnan(sim).any(axis=1)
    pick = np.flatnonzero(keep)
    return {"keys": [keys[k] for k in pick], "cell": [cell[k] for k in pick],
            "known": np.asarray([known[k] for k in pick], dtype=bool),
            "ms": np.asarray([keys[k][2] for k in pick], dtype=np.int64), "sim": sim[pick],
            "names": [n for n, s in zip(names, stored) if s], "not_stored": [n for n, s in zip(names, stored) if not s],
            "left_out": int(len(keys) - len(pick)), "scope_excluded": sorted(excluded),
            "left_ms": [keys[k][2] for k in np.flatnonzero(~keep)]}   # decisions not finished (or missing) yet


def formal_window(start: int, ms, left_ms=()) -> Tuple[int, bool]:
    """(end, formal) of the one fixed formal window [start, end) of FORMAL_WEEKS: formal only once a decision has
    reached its end and every decision inside it is finished (none left out: the slow, still open ones count)."""
    end = int(start) + FORMAL_WEEKS * evidence.WEEK_MS
    return end, len(ms) > 0 and int(max(ms)) >= end and not any(start <= int(x) < end for x in left_ms)


def _low(ms, x) -> Tuple[Optional[float], int]:
    c = bootstrap.chance(ms, x, drawdown=False, block_days=7)
    return c.get("low"), int(c.get("blocks") or 0)


def members(cell_of, mask) -> Dict[str, List[int]]:
    """Every cell of the ladder with its decisions in mask, in decision order (the order learn() scores them in)."""
    import numpy as np
    out: Dict[str, List[int]] = {}
    for k in np.flatnonzero(mask):
        for c in ladder(*cell_of[k]):
            out.setdefault(c, []).append(int(k))
    return out


def score(ms, column, pool: List[str]) -> Dict[str, Any]:
    """One cell's scores, the costly part of learn(): auto_bodem's 7-day lower bound and weeks, then each other
    choice's lower bound (none when auto_bodem has too few weeks, as learn() stops there). The bootstrap's fixed seed
    makes it the same wherever it runs, so cells can be scored on any PC and in any order."""
    base, weeks = _low(ms, column("auto_bodem"))
    lows = {"auto_bodem": base}
    if weeks >= MIN_WEEKS and base is not None:
        for v in pool[1:]:
            lows[v] = _low(ms, column(v))[0]
    return {"weeks": weeks, "lows": lows}


def learn(d: Dict[str, Any], mask, scores: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """{"cells": {cell: variant}, "why": {cell: [n, weeks, chosen low, auto_bodem low, gave up, saved]}} from the
    decisions in mask. The label is each variant's own net on every decision, so a tighter exit's early closes count
    against it; "gave up" is its average shortfall against auto_bodem where it closed worse (the cost of closing too
    early), "saved" its average gain where it closed better (bps per decision of the cell). Per
    cell with MIN_N trades on MIN_WEEKS weeks the choice with the highest 7-day lower bound; auto_bodem unless strictly
    better. Only the cell (decision-time inputs) and the simulated net (the label) are used.
    scores: B193, cells already scored (score(), possibly on a worker); every other cell is scored here."""
    import numpy as np
    col = {n: j for j, n in enumerate(d["names"])}
    pool = [c for c in choices() if c in col]
    cells, why = {}, {}
    for c, rows in members(d["cell"], mask).items():
        if len(rows) < MIN_N:
            continue
        got = (scores or {}).get(c) or score(d["ms"][rows], lambda v, rows=rows: d["sim"][rows, col[v]], pool)
        base, weeks = got["lows"]["auto_bodem"], got["weeks"]
        if weeks < MIN_WEEKS or base is None:
            continue
        best, best_low = "auto_bodem", base
        for v in pool[1:]:
            low = got["lows"][v]
            if low is not None and low > best_low:
                best, best_low = v, low
        diff = d["sim"][rows, col[best]] - d["sim"][rows, col["auto_bodem"]]
        cells[c], why[c] = best, [len(rows), weeks, best_low, base, round(float(np.maximum(-diff, 0).mean()), 2),
                                  round(float(np.maximum(diff, 0).mean()), 2)]
    return {"cells": cells, "why": why}


def _learn(root: Path, d: Dict[str, Any], below_ms: Optional[int], timings: Dict[str, Any], tag: str) -> Dict[str, Any]:
    """learn() on the decisions before below_ms (None: all), with its cells scored by B175 workers when the farm and the
    shared part dispatch are there; any part they do not return is scored here, as before."""
    import numpy as np
    started = time.monotonic()
    mask = np.ones(len(d["keys"]), dtype=bool) if below_ms is None else d["ms"] < below_ms
    scores = None
    try:
        from tools.worker_farm import adaptive_work
        scores, timings[f"{tag}_parts"] = adaptive_work.distributed_scores(root, d, below_ms)
    except Exception as e:  # noqa: BLE001  the ordinary local learn() is always the fallback
        timings[f"{tag}_parts"] = {"mode": "local", "detail": f"{type(e).__name__}: {e}"[:200]}
    got = learn(d, mask) if scores is None else learn(d, mask, scores)
    timings[f"{tag}_s"] = round(time.monotonic() - started, 2)
    return got


def apply(policy: Dict[str, Any], d: Dict[str, Any], mask):
    """The simulated net of each decision in mask under the policy's own pick."""
    import numpy as np
    col = {n: j for j, n in enumerate(d["names"])}
    rows = np.flatnonzero(mask)
    return np.asarray([d["sim"][k, col[choose(policy, *d["cell"][k])]] for k in rows], dtype=np.float64), d["ms"][rows]


def _frozen_ok(train: Path, models: Path) -> Optional[Dict[str, Any]]:
    """The frozen policy while it may still be judged (evidence.set_aside: not rejected, not timed out)."""
    p = models / POLICY
    fz = evidence.frozen_of(models, p) if p.exists() else None
    return fz if fz is not None and not evidence.set_aside(train, models, fz["code_hash"]) else None


def run(root: Path, now_ms: Optional[int] = None) -> Dict[str, Any]:
    import numpy as np
    root = Path(root)
    train, models = root / "logs" / "training", root / "models"
    scope = ot.load_scope(root)
    if scope:
        spans = [(lo, ot._after(time.strftime("%Y-%m", time.gmtime(lo / 1000)))) for lo in scope["window"]] if ot.unit_index(train) else []
    elif ot.unit_index(train) is not None:
        spans = []
    else:
        folder = root / "data" / "klines"
        have = {f[0] for sym in tm.binance_markets(folder, "alle") for f in bc.files(folder, sym, "1m")}
        spans = sorted(ot.months(int(time.time() * 1000) if now_ms is None else int(now_ms), have))
    started, timings = time.monotonic(), {}
    try:   # the running month's appended days too
        current = ot.current_span(root, [time.strftime("%Y-%m", time.gmtime(a / 1000)) for a, _b in spans])
    except (OSError, ValueError, KeyError, TypeError):
        current = None
    current = current if current and spans and current[0] >= spans[-1][1] else None
    d = load(root, spans, current)
    timings["load_s"] = round(time.monotonic() - started, 2)   # input assembly against the scoring below
    pinned, lines, out = evidence.manifest_of(train), [], {"made": time.strftime("%Y-%m-%d %H:%M"),
                                                           "window": [time.strftime("%Y-%m", time.gmtime(a / 1000)) for a, _b in spans],
                                                           "decisions": len(d["keys"]), "left_out": d["left_out"],
                                                           "scope_excluded": d.get("scope_excluded", []),
                                                           "control": CONTROL,
                                                           "candidates": [c for c in choices() if c in d["names"]],
                                                           "not_stored": d.get("not_stored", [])}
    # 1. in the window: learn on the months before its newest, judge on the newest (chronological), beside every control
    if len(spans) >= 2 and len(d["keys"]):
        cut = spans[-1][0]
        policy = _learn(root, d, cut - evidence.EMBARGO_MS, timings, "learn_window")   # a trade runs 14 days at most
        test = (d["ms"] >= cut) & (d["ms"] < spans[-1][1])   # the window's newest month, never the running one
        tested = {}
        x, t = apply(policy, d, test)
        tested["adaptive exit (policy)"] = (t, x)
        for j, n in enumerate(d["names"]):
            tested[n] = (d["ms"][test], d["sim"][test, j])
        month = [time.strftime("%Y-%m", time.gmtime(cut / 1000))]
        for n, (t, x) in tested.items():
            c = bootstrap.chance(t, x, drawdown=False, block_days=7) if len(x) else None
            lines.append(evidence.line(f"{WHAT} (window test)", n, c, cost_column="sim", data_window=month,
                                       months=evidence.months_of(t, x), manifest_id=pinned))
        t, base = tested[CONTROL]   # the policy paired against the static control on the same entries
        y = tested["adaptive exit (policy)"][1] - base
        c = bootstrap.chance(t, y, drawdown=False, block_days=7) if len(y) else None
        lines.append(evidence.line(f"{WHAT} (window test) minus {CONTROL}", "adaptive exit (policy)", c, cost_column="sim",
                                   data_window=month, months=evidence.months_of(t, y), compared_to=CONTROL,
                                   manifest_id=pinned))
        out["window_test"] = {"learned_on": out["window"][:-1], "tested_on": month, "cells": policy["cells"],
                              "net_bps": {n: (round(float(x.mean()), 2) if len(x) else None) for n, (_t, x) in tested.items()}}
    # 2. the frozen candidate: judged only after its freeze plus the embargo; a new one only when none may be judged
    fz = _frozen_ok(train, models)
    if fz is None and len(d["keys"]):
        policy = _learn(root, d, None, timings, "learn_all")
        # the file holds the policy alone (no dates, no numbers), so the same policy always has the same hash
        # The Demo account stays in code. Putting it in this file would change the frozen hash.
        body = json.dumps({"cells": policy["cells"],
                           "variants": {v: ot.rules()[v] for v in set(policy["cells"].values())}}, indent=1, sort_keys=True)
        out["learned"] = {"cells": policy["cells"], "why": policy["why"]}
        models.mkdir(parents=True, exist_ok=True)
        new = models / (POLICY + ".new")
        atomic_write(new, body)
        h = evidence.file_hash(new)   # the bytes as written: the hash the ledger and frozen.json know it by
        why = evidence.set_aside(train, models, h) if h else None
        if why:   # frozen before and set aside since (evidence.freeze refuses it too): never adopted again
            new.unlink(missing_ok=True)
            out["refused"] = f"the learned policy {h} was frozen before and set aside ({why}); it is not adopted again"
        else:
            durable_replace(new, models / POLICY)
            fz = evidence.freeze(models, models / POLICY)
            out["frozen_now"] = True
    if fz is not None:
        policy = json.loads((models / POLICY).read_text(encoding="utf-8"))
        start = int(fz["freeze_time"]) + evidence.EMBARGO_MS
        end, formal = formal_window(start, d["ms"], d.get("left_ms", ()))   # one window, never a growing one
        after = (d["ms"] >= start) & ((d["ms"] < end) if formal else True)
        lost = sorted(set((policy.get("cells") or {}).values()) - set(d["names"]))
        out["frozen"] = {"code_hash": fz["code_hash"], "freeze_time": fz["freeze_time"], "cells": policy.get("cells"),
                         "window": [start, end], "formal": formal}
        if lost:   # a frozen exit whose outcome column is not stored: no look at all, said as such
            out["frozen"]["coverage"] = f"insufficient coverage: {', '.join(lost)} not stored in the window"
        else:
            strategy = np.asarray([c[0] == DEMO_ACCOUNT["strategy"] for c in d["cell"]], dtype=bool)
            known = d.get("known", np.ones(len(d["keys"]), dtype=bool))
            # the Demo scope: the strategy, entries (every signal of it) and input domain the Demo pair runs
            for scope, mask in (("", after), (", Demo scope", after & strategy & known)):
                x, t = apply(policy, d, mask)
                base = d["sim"][mask, d["names"].index("auto_bodem")] if len(d["keys"]) else np.zeros(0)
                common = dict(code_hash=fz["code_hash"], freeze_time=int(fz["freeze_time"]), post_freeze=True,
                              cost_column="sim", manifest_id=pinned, exploratory=not formal,   # interim: on record, no look
                              data_window=[start, end] if formal else [start, int(t.max()) if len(t) else 0])
                for what, y, against in ((f"{WHAT} (frozen, after its freeze{scope})", x, "zero"),
                                         (f"{WHAT} (frozen) minus auto_bodem{scope}", x - base, "auto_bodem")):
                    c = bootstrap.chance(t, y, drawdown=False, block_days=7) if len(y) else None
                    lines.append(evidence.line(what, POLICY, c, months=evidence.months_of(t, y), compared_to=against,
                                               **common))
                if not scope:
                    out["frozen"]["trades_after"] = int(len(x))
                    if not len(x):   # say why, never a silent 0
                        last = int(d["ms"].max()) if len(d["ms"]) else None
                        out["frozen"]["why_none"] = (
                            f"its test starts {time.strftime('%Y-%m-%d', time.gmtime(start / 1000))} (freeze plus the "
                            f"{evidence.EMBARGO_MS // 86_400_000}-day embargo); the newest usable decision is "
                            + (time.strftime('%Y-%m-%d', time.gmtime(last / 1000)) if last else "none")
                            + (" (the running month's days join through the daily append)" if current else
                               "; no running-month days yet"))
    if lines:
        evidence.append(train, lines)
        held = {r.get("id"): r for r in evidence.read(train)}
        out["looks"] = [{"id": ln["id"], "code_hash": ln["code_hash"], "formal": not ln.get("exploratory"),
                         "what": ln["what"], "candidate": ln["candidate_id"], "n": ln["n_trades"], "mean_bps": ln["mean_bps"],
                         "low": ln["range_low_bps"], "high": ln["range_high_bps"],
                         "label": (held.get(ln["id"]) or {}).get("label"), "why": (held.get(ln["id"]) or {}).get("why")}
                        for ln in lines]
    # two verdicts, never mixed: the exit chosen at entry (this file) and B166's in-trade hold/close
    out["exit_at_entry"] = verdict(out.get("looks"), f"{WHAT} (frozen) minus auto_bodem")
    out["in_trade"] = in_trade(train)
    out["demo_account"] = DEMO_ACCOUNT
    timings["total_s"] = round(time.monotonic() - started, 2)
    out["timings"] = timings
    return out


def verdict(looks, what: str) -> Dict[str, Any]:
    """The exit at entry's answer: its frozen policy against the static control, after its freeze (one ledger look)."""
    lk = next((x for x in looks or [] if x["what"] == what), None)
    if lk is None:
        return {"answer": ANSWER["inconclusive"], "why": "no frozen policy judged after its freeze yet"}
    return {"answer": ANSWER.get(lk["label"], ANSWER["inconclusive"]), "why": f"{lk['label']} ({lk['why']})", "n": lk["n"]}


def in_trade(train: Path) -> Dict[str, Any]:
    """B166's own answer on holding or closing inside a trade, from its last report (logs/training/inposition.json):
    shown beside B128's, judged on its own ledger line, never mixed into B128's looks."""
    try:
        got = json.loads((Path(train) / "inposition.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"answer": ANSWER["inconclusive"], "why": "B166 has not reported yet"}
    lk = next((r for r in got.get("ledger") or [] if "after its freeze" in str(r.get("what"))), None)
    if lk is None:
        return {"answer": ANSWER["inconclusive"], "made": got.get("made"),
                "why": got.get("skipped") or "no trade after B166's freeze judged yet"}
    return {"answer": ANSWER.get(lk.get("label"), ANSWER["inconclusive"]), "made": got.get("made"),
            "why": f"{lk.get('label')} ({lk.get('why')})"}


def report(got: Dict[str, Any]) -> str:
    num = lambda v: "-" if v is None else f"{v:+.1f}"  # noqa: E731
    cands, gone = got.get("candidates") or [], got.get("not_stored") or []
    out = [f"ADAPTIVE EXIT (B128, B242a), made {got['made']}: window {', '.join(got['window']) or 'none'}, "
           f"{got['decisions']:,} decisions ({got['left_out']:,} left out: an exit the candles do not reach yet).",
           f"Picks per strategy, market situation at the decision and coin group, from {len(cands)} exits of the outcome "
           f"table on the same entries, after fees and slippage; a pick needs a higher 7-day lower bound than "
           f"{got.get('control', CONTROL)} (today's exit, the static control). MFE, MAE and the result never pick.",
           *([f"Not in the store yet, so not a choice this run: {', '.join(gone)}."] if gone else []), ""]
    for key, title in (("exit_at_entry", "VERDICT, EXIT CHOSEN AT ENTRY (B128)"), ("in_trade", "VERDICT, IN-TRADE HOLD/CLOSE (B166, judged apart)")):
        v = got.get(key)
        if v:
            out.append(f"{title}: {v['answer']}: {v['why']}" + (f" (B166 report of {v['made']})" if v.get("made") else ""))
    w = got.get("window_test")
    if w:
        out.append(f"WINDOW TEST: learned on {', '.join(w['learned_on'])}, tested on {', '.join(w['tested_on'])}:")
        out += [f"  {n}: {num(v)} bps/trade" for n, v in w["net_bps"].items()]
    for lk in got.get("looks") or []:
        out.append(f"  look: {lk['what']}: {lk['candidate']}: {lk['n']} trades, {num(lk['mean_bps'])} bps, range "
                   f"{num(lk['low'])} to {num(lk['high'])}: {lk['label']} ({lk['why']})")
    fz = got.get("frozen")
    if fz:
        out.append(f"FROZEN CANDIDATE {fz['code_hash']} ({len(fz['cells'] or {})} cells), {fz['trades_after']} trades after "
                   "its freeze and embargo so far.")
        if fz.get("why_none"):
            out.append(f"  Why none yet: {fz['why_none']}.")
    out += ["", f"Its Demo account ({DEMO_ACCOUNT['name']}) is on, labelled unproven, and never qualifies for Live. "
            "Nothing here changes Live or any other account. Not investment advice.", ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B128: the adaptive exit, learned from the outcome table, frozen and judged.")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    got = run(a.root)
    train = Path(a.root) / "logs" / "training"
    atomic_write(train / f"{NAME}.json", json.dumps(got, indent=1))
    atomic_write((train / f"{NAME}_{time.strftime('%Y%m%d-%H%M')}.txt"), report(got))
    print(f"Adaptive exit (B128): {got['decisions']:,} decisions; frozen candidate "
          f"{(got.get('frozen') or {}).get('code_hash', 'none')}. A report only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
