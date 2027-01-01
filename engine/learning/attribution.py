"""Profit attribution and ablation on the same trades.

What each part of the engine adds, measured on ONE set of replayed trades: the newest replay table, only the rows after
the champion model stopped learning (its split_ms; without a champion the table's last 40%, as every report here), so
nothing model-based is judged on rows it learned from. The
window and its n are in the report. Every number is per trade in bps, judged on the simulated costs (net_sim_bps, B137);
the fixed-cost result stands beside it as a diagnostic. Ranges are 95% from 7-day blocks (tools/bootstrap, as B32/U28).

Components
  0   no trade at all             0 bps: the baseline every stage below is judged against
  1   all signals                 before fees and slippage (fixed cost added back), and after costs
  3a  entry cut                   the STRATEGY score (raw_score) at 0.30 and at 0.60, each both ways, and 0.60 against
                                  0.30 on the trades 0.30 takes (sprint 2's open cut-off question: none is chosen)
  3b  champion veto               take when the champion's predicted net is above 0 bps (champion_test.picks)
  4   BTC brake                   the paper lab's rule (rule_test._btc_brake): no long while BTC is lower than 4 h ago
  5   forecast input              trades with a TimesFM value at the decision against those without
  6   exit                        ATR exit (this table) against Cow Milker, paired on strategy, coin and decision;
                                  and each B241 wider ATR stop or later ATR break-even minus its own base, on the
                                  same signals in the outcome table (Training only; missing rows are not a verdict)
  7   Live's chain                Live's entry cut (bot.LIVE_MIN_SCORE, B228) and the veto
A gate is judged both ways: accepted, rejected, and accepted minus rejected with its own block range.
Labels (U28 section 8.5, three answers):
  credible positive   95% range above zero, at least 8 blocks, the same sign in most months, and still below the 5%
                      chance after a Bonferroni correction over this component's look count (stricter than the
                      Benjamini-Hochberg list U28 names: it can only say inconclusive more often, never pass more)
  credible negative   95% range below zero, at least 8 blocks
  inconclusive        everything else: not enough evidence yet
The look count per component is kept in logs/training/attribution_looks.json: each run is one more look.
Not in the table, so not measured: Live's scanner filters (spread, too far past the level, minimum order) and a model
without the forecast inputs (a second training). The report says so.
shortcut: the raw table, every signal on its own, so rows of the same coin and strategy overlap in time and the
effective sample is smaller than n; switch to B150's Live-executable view when it lands (each stage says this).
A report only: it learns, tunes and chooses nothing. No key, no orders, no internet.

    .venv\\Scripts\\python.exe tools\\attribution.py [--table ...]   writes logs/training/attribution.json and .txt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from tools.frozen_round import ROUND_ID_ENV  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import champion_test as ct  # noqa: E402
import config  # noqa: E402
import executable  # noqa: E402   B150: the overlap weight, so each stage says its effective count
import train_all_strategies as ta  # noqa: E402

FIXED_COST_BPS = 2 * (5.0 + 2.0)   # rule_test's --fee-bps and --slip-bps defaults: the replay's fixed round trip
CUTS = (0.30, 0.60)
MIN_BLOCKS = 8     # U28 8.5: fewer blocks of 7 days and a range says nothing
ALPHA = bootstrap.P
VIEW = "raw replay table (every signal on its own; B150's Live-executable view not yet)"
OVERLAP = ("rows of the same coin and strategy overlap in time: the effective count (B150's overlap weight, summed) "
           "stands beside n; the gates are judged on every label, Live's portfolio view is executable.txt (B150)")
REUSED = ("The window after the champion's cut-off may have been used for selection. "
          "These results describe the champion without independently validating it.")


def _blocks(ms):
    import numpy as np
    ms = np.asarray(ms, dtype=np.int64)
    size = bootstrap.BLOCK_DAYS   # U28: 7-day blocks always, also on a short window (then fewer blocks, so inconclusive)
    return np.unique(ms // (size * bootstrap.DAY_MS), return_inverse=True)[1], size


def _months(ms):
    import numpy as np
    return np.asarray(ms, dtype="datetime64[ms]").astype("datetime64[M]").astype(np.int64)


def same_sign(ms, x, sign: float) -> Optional[float]:
    """The share of calendar months whose own mean has the sign of the whole (None without a sign)."""
    import numpy as np
    if not len(x) or sign == 0:
        return None
    m = np.unique(_months(ms), return_inverse=True)[1]
    means = np.bincount(m, x) / np.bincount(m)
    return round(float((np.sign(means) == np.sign(sign)).mean()), 3)


def stats(ms, x) -> Dict[str, Any]:
    """n, mean, its 95% range from 7-day blocks, p (share of draws at or below zero), blocks, months of the same sign."""
    import numpy as np
    ms, x = np.asarray(ms, dtype=np.int64), np.asarray(x, dtype=float)
    if not len(x):
        return {"n": 0, "mean": None, "low": None, "high": None, "p": None, "blocks": 0, "months_same": None}
    c = bootstrap.chance(ms, x, drawdown=False, block_days=bootstrap.BLOCK_DAYS)
    return {"n": c["n"], "mean": round(c["mean"], 2), "low": round(c["low"], 2), "high": round(c["high"], 2),
            "p": c["p"], "blocks": c["blocks"], "block_days": c["block_days"], "months_same": same_sign(ms, x, c["mean"])}


def gap(ms, x, acc, draws: int = bootstrap.N, seed: int = bootstrap.SEED) -> Dict[str, Any]:
    """Accepted minus rejected mean per trade: its 95% range with the same blocks of days drawn for both sides, p (share of
    draws at or below zero), blocks, and the share of months whose own difference has the same sign."""
    import numpy as np
    ms, x, acc = np.asarray(ms, dtype=np.int64), np.asarray(x, dtype=float), np.asarray(acc, dtype=bool)
    if acc.all() or not acc.any():
        return {"diff": None, "low": None, "high": None, "p": None, "blocks": 0, "months_same": None}
    day, size = _blocks(ms)
    sa, ca = np.bincount(day, x * acc), np.bincount(day, acc.astype(float))
    sr, cr = np.bincount(day, x * ~acc), np.bincount(day, (~acc).astype(float))
    rng, out = np.random.default_rng(seed), np.empty(draws)
    rows = max(1, bootstrap.CELLS // len(sa))
    for k in range(0, draws, rows):
        pick = rng.integers(0, len(sa), size=(min(rows, draws - k), len(sa)))
        with np.errstate(invalid="ignore", divide="ignore"):
            out[k:k + len(pick)] = sa[pick].sum(1) / ca[pick].sum(1) - sr[pick].sum(1) / cr[pick].sum(1)
    out = out[np.isfinite(out)]
    low, high = np.percentile(out, [2.5, 97.5]) if len(out) else (math.nan, math.nan)
    diff = float(x[acc].mean() - x[~acc].mean())
    m = np.unique(_months(ms), return_inverse=True)[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        per = np.bincount(m, x * acc) / np.bincount(m, acc.astype(float)) - np.bincount(m, x * ~acc) / np.bincount(m, (~acc).astype(float))
    per = per[np.isfinite(per)]
    r = lambda v: round(float(v), 2)  # noqa: E731
    return {"diff": r(diff), "low": r(low), "high": r(high), "p": round(float((out <= 0).mean()), 4) if len(out) else None,
            "blocks": int(len(sa)), "block_days": int(size), "months_same": round(float((np.sign(per) == np.sign(diff)).mean()), 3) if len(per) and diff else None}


def label(s: Dict[str, Any], looks: int, value: str = "mean") -> str:
    """U28's three answers for a mean (value "mean") or a difference ("diff"), corrected over this component's looks."""
    v, low, high = s.get(value), s.get("low"), s.get("high")
    if v is None or low is None or high is None or low != low or (s.get("blocks") or 0) < MIN_BLOCKS \
            or s.get("block_days", bootstrap.BLOCK_DAYS) != bootstrap.BLOCK_DAYS:   # U28: 7-day blocks only (under 26 weeks, 3)
        return "inconclusive"
    if high < 0:
        return "credible negative"
    p = s.get("p")
    if low > 0 and (s.get("months_same") or 0) > 0.5 and p is not None and p * max(1, looks) < ALPHA:
        return "credible positive"
    return "inconclusive"


def _stage(key: str, said: str, ms, sim, fixed, mask, looks: Dict[str, int], w=None) -> Dict[str, Any]:
    import numpy as np
    keep = np.isfinite(sim) & (np.ones(len(sim), bool) if mask is None else mask)
    looks[key] = looks.get(key, 0) + 1
    s = stats(ms[keep], sim[keep])
    fixed_mean = round(float(fixed[keep].mean()), 2) if keep.any() else None
    return {"key": key, "said": said, **s, "effective": None if w is None else round(float(w[keep].sum())),
            "fixed_mean": fixed_mean, "looks": looks[key], "label": label(s, looks[key])}


def _gate(key: str, said: str, ms, sim, fixed, acc, known, looks: Dict[str, int], w=None) -> Dict[str, Any]:
    """A gate judged both ways on the trades where it can be told (known) and the result is known."""
    import numpy as np
    keep = np.isfinite(sim) & (np.ones(len(sim), bool) if known is None else known)
    ms, sim, fixed, acc = ms[keep], sim[keep], fixed[keep], acc[keep]
    eff = (None, None) if w is None else (round(float(w[keep][acc].sum())), round(float(w[keep][~acc].sum())))
    looks[key] = looks.get(key, 0) + 1
    g = gap(ms, sim, acc)
    fixed_diff = round(float(fixed[acc].mean() - fixed[~acc].mean()), 2) if acc.any() and (~acc).any() else None
    return {"key": key, "said": said, "accepted": {**stats(ms[acc], sim[acc]), "effective": eff[0]},
            "rejected": {**stats(ms[~acc], sim[~acc]), "effective": eff[1]}, **g,
            "fixed_diff": fixed_diff, "looks": looks[key], "label": label(g, looks[key], "diff")}


def cow_pairs(rows: Dict[str, Any], cow: Optional[Path], looks: Dict[str, int], *, data=None) -> Optional[Dict[str, Any]]:
    """The same trades under both exits: (strategy, coin, decision) found in both tables; None without a Cow table."""
    if cow is None:
        return None
    import numpy as np
    try:
        c = data if data is not None else ta.read(cow, ("strategy",), target="net_sim_bps")
    except (OSError, ValueError) as e:   # an older Cow table without simulated costs, or a broken file
        return {"table": cow.name, "n": 0, "why": f"{type(e).__name__}: {e}"}
    names = {n: k for k, n in enumerate(rows["coin_names"])}
    cmap = np.array([names.get(n, -1) for n in c["coin_names"]], dtype=np.int64)
    coin = cmap[np.frombuffer(c["coin"], np.uint16)]
    ckey = (np.frombuffer(c["ts"], np.int64) * 4096 + coin) * 16 + np.frombuffer(c["strategy"], np.int8)
    ckey[coin < 0] = -1
    _, i, j = np.intersect1d(rows["key"], ckey, return_indices=True)
    if not len(i):
        return {"table": cow.name, "n": 0}
    atr, milk, ms = rows["sim"][i], np.frombuffer(c["net"], np.float32)[j].astype(float), rows["ts"][i]
    looks["exit"] = looks.get("exit", 0) + 1
    d = stats(ms, milk - atr)
    return {"table": cow.name, "n": int(len(i)), "atr": stats(ms, atr), "cow": stats(ms, milk), "diff": d["mean"],
            "low": d["low"], "high": d["high"], "p": d["p"], "blocks": d["blocks"], "months_same": d["months_same"],
            "looks": looks["exit"], "label": label(d, looks["exit"])}


TREND = frozenset(("trend_long", "trend_short"))
BURST = frozenset(("breakout", "accel"))


def b241_list() -> List[tuple]:
    """(variant name, the exit it builds on) for B241 only, in the outcome table's own order."""
    import outcomes as ot
    return [(name, base) for name, base, _over in ot.variants()
            if base in ot.ATR and name != base and name.startswith(base + " ")]


def _judge(rows: List[tuple], looks: Dict[str, int], key: str) -> Dict[str, Any]:
    """Variant minus base on these paired signals: the same 7-day ranges, ledger and correction as every other gate."""
    import numpy as np
    ms = np.asarray([r[0] for r in rows], dtype=np.int64)
    diff = np.asarray([r[1] for r in rows], dtype=float)
    hold = np.asarray([r[2] for r in rows], dtype=float)
    strat_names = sorted({r[3] for r in rows})
    coin_names = sorted({r[4] for r in rows})
    strat = np.asarray([strat_names.index(r[3]) for r in rows], dtype=np.int64)
    coin = np.asarray([coin_names.index(r[4]) for r in rows], dtype=np.int64)
    w = executable.overlap_weight(strat, coin, ms, executable.ends(ms, hold))
    looks[key] = looks.get(key, 0) + 1
    d = stats(ms, diff)
    eff = round(float(w.sum()))
    return {**d, "diff": d["mean"], "effective": eff, "looks": looks[key], "label": label(d, looks[key]),
            "base_net": {**stats(ms, np.asarray([r[5] for r in rows], dtype=float)), "effective": eff},
            "variant_net": {**stats(ms, np.asarray([r[6] for r in rows], dtype=float)), "effective": eff}}


def b241_exits(root: Path, looks: Dict[str, int]) -> List[Dict[str, Any]]:
    """Each B241 variant minus its own base, after simulated costs, on signals present for both.

    A variant the outcome table does not hold yet is named and not judged. The trend strategies and
    breakout/accel are the same comparison on those signals only (the loss review: trend loses by leaving too soon)."""
    from tools.worker_farm import rows_work   # outcomes.rows, its coins read on the pool workers
    pairs = b241_list()
    names = sorted({n for pair in pairs for n in pair})
    got: Dict[str, Dict[tuple, tuple]] = {n: {} for n in names}
    for coin, variant, strategy, ms, _fixed, sim, _reason, _mfe, _mae, hold in rows_work.rows(root, names):
        book = got.get(variant)
        if book is None:
            continue
        try:
            sim_f, hold_f = float(sim), float(hold)
        except (TypeError, ValueError):
            continue
        if sim_f != sim_f:   # not a number: not a result
            continue
        if hold_f != hold_f:
            hold_f = 1.0
        book[(str(coin), str(strategy), int(ms))] = (sim_f, hold_f)
    out = []
    for name, base in pairs:
        if not got[name]:
            out.append({"variant": name, "base": base, "missing": True, "said": "not in the outcome table yet"})
            continue
        if not got[base]:
            out.append({"variant": name, "base": base, "missing": True,
                        "said": f"{base} not in the outcome table yet"})
            continue
        rows = []
        for key in got[name].keys() & got[base].keys():
            coin, strategy, ms = key
            base_sim, _hold = got[base][key]
            var_sim, hold = got[name][key]
            rows.append((ms, var_sim - base_sim, hold, strategy, coin, base_sim, var_sim))
        if not rows:
            out.append({"variant": name, "base": base, "n": 0,
                        "said": "no signal found in both the variant and its base"})
            continue
        whole = _judge(rows, looks, f"b241 {name}")
        splits = {}
        for bit, group in (("trend", TREND), ("burst", BURST)):
            part = [r for r in rows if r[3] in group]
            splits[bit] = (_judge(part, looks, f"b241 {name} {bit}") if part else {"n": 0})
        out.append({**whole, "variant": name, "base": base, "missing": False,
                    "trend": splits["trend"], "burst": splits["burst"]})
    return out


def later_break_even(root: Path, table: Path | None, looks: Dict[str, int], *, window=None, calibration=None,
                    sample=None) -> List[Dict[str, Any]]:
    """B392's single BTC breakout exit hypothesis, plus the predefined x1.5 sensitivity."""
    import numpy as np
    from tools import adaptive_exit, outcomes, walk_forward
    base, primary, sensitivity = "auto_bodem", "auto_bodem be x2", "auto_bodem be x1.5"
    record = {"variant": primary, "base": base, "experiment": "BTC breakout, falling calm"}
    if table is None or ta.rule_of(table) != base:
        return [{**record, "missing": True, "said": "the round's auto_bodem replay is unavailable"}]
    start, end = window or (next(walk_forward.development_windows())[1], walk_forward.DEVELOPMENT_END_MS - ta.GAP)
    data = ta.read(table, ("strategy", "btc_30d_pct", "btc_wild", "raw_score"))
    X, _, ts, strat = ta.arrays(data)
    coins = np.frombuffer(data["coin"], dtype=np.uint16)
    if "BTCUSDT" not in data["coin_names"]:
        return [{**record, "missing": True, "said": "BTCUSDT is absent from the round replay"}]
    btc = data["coin_names"].index("BTCUSDT")
    want = ((strat == ta.STRATEGIES.index("breakout")) & (coins == btc) & (ts >= start) & (ts < end)
            & (X[:, 3] - ta.CUT_PENALTY >= ta.tm.TRAIN_MIN_SCORE - 1e-6))
    scores = {int(ts[i]): float(X[i, 3]) for i in np.flatnonzero(want)
              if adaptive_exit.situation(float(X[i, 1]), float(X[i, 2])) == "falling, calm"}
    if not scores:
        return [{**record, "missing": True, "said": "no BTC breakout decisions in the falling, calm development cell"}]
    books = {name: {} for name in (base, primary, sensitivity)}
    month = time.strftime("%Y-%m", time.gmtime(start / 1000))
    for coin, rule, strategy, ms, fixed, net, reason, _mfe, _mae, hold in outcomes.rows(
            root, tuple(books), strategies=("breakout",), spans=((ta.holdout._ms(month), end),),
            coins=("BTCUSDT",), **({"calibration": calibration} if calibration else {})):
        if coin != "BTCUSDT" or strategy != "breakout" or ms not in scores or reason in outcomes.UNFINISHED:
            continue
        if all(v is not None and math.isfinite(v) for v in (fixed, net, hold)) and hold >= 0:
            books[rule][ms] = (float(net), float(hold), float(fixed))

    def paired(name):
        control, variant = books[base], books[name]
        times = np.asarray(sorted(control.keys() & variant.keys()), dtype=np.int64)
        if not len(times):
            return {"variant": name, "missing": True, "said": "no completed matched exit outcomes"}
        duration = [max(control[ms][1], variant[ms][1]) for ms in times]
        zeros = np.zeros(len(times), dtype=np.int64)
        kept = times[executable.view(zeros, zeros, times, executable.ends(times, duration),
                                    np.asarray([scores[ms] for ms in times]), max_pos=1)]
        pairs = [(ms, variant[ms][0] - control[ms][0], max(control[ms][1], variant[ms][1]), "breakout", "BTCUSDT",
                  control[ms][0], variant[ms][0]) for ms in kept]
        if sample is not None and name == primary:
            if len(times) != len(scores):
                return {"variant": name, "missing": True, "said": "paired outcomes do not cover every eligible decision"}
            for cost, column in (("fixed", 2), ("sim", 0)):
                values = np.asarray([variant[ms][column] for ms in kept])
                sample(cost, "zero", kept, values)
                sample(cost, "auto_bodem", kept, values - np.asarray([control[ms][column] for ms in kept]),
                       [len(kept), len(kept)])
        judged = _judge(pairs, looks, f"b241 {name}")
        if judged["label"] == "credible positive" and label(judged["variant_net"], judged["looks"]) != "credible positive":
            judged["label"] = "inconclusive"
        return {**judged, "variant": name, "paired_opportunities": len(times), "missing": False}

    primary_result = {**record, **paired(primary)}
    if window is None:
        primary_result["sensitivity"] = paired(sensitivity)
    return [primary_result]


def prospective_research(root: Path, now_ms: int) -> List[Dict[str, Any]]:
    """Freeze B392 research once and hand one result per comparison to the B152 ledger after maturity."""
    import numpy as np
    from tools import evidence, fill_sim, manifest, outcomes

    train = root / "logs" / "training"
    folder = train / "b392"
    path = folder / "recipe.json"
    archived = folder / "incumbent.txt"
    status_path = train / "b392_prospective.json"
    table = ta.newest_table(train)
    manifest_name, receipt, source = evidence._prospective_source(train, table)
    watched = ("tools/attribution.py", "tools/champion_test.py", "tools/random_entry.py", "tools/outcomes.py",
               "tools/executable.py", "tools/train_entry_model.py", "tools/bootstrap.py", "tools/evidence.py")
    versions = {name: manifest.code_hash(root, name) for name in watched}
    plan = evidence._json(path)
    maturity = evidence._prospective_maturity(plan["window_ms"], evidence.EMBARGO_MS) if plan else None

    def report(status, detail):
        atomic_write(status_path, json.dumps({"status": status, "detail": detail, "window_ms": plan.get("window_ms"),
                                             "declared_ms": plan.get("declared_ms"), "matures_ms": maturity,
                                             "source": manifest_name}, indent=1))

    if not plan:
        champion = root / "models" / "lightgbm_all_auto_bodem.txt"
        if path.exists() or not source or not champion.is_file() or "BTCUSDT" not in source.get("roster", ()):
            report("waiting", "A verified auto_bodem replay and the incumbent are required to freeze the recipes.")
            return []
        meta = evidence._json(champion.with_suffix(".json"))
        if not meta.get("features") or not meta.get("split_ms") or meta.get("cost_column") == "sim":
            report("waiting", "A fixed-cost incumbent with verified input metadata is required.")
            return []
        folder.mkdir(parents=True, exist_ok=True)
        atomic_write(archived, champion.read_bytes())
        atomic_write(archived.with_suffix(".json"), json.dumps(meta))
        window = evidence._prospective_window(now_ms, evidence.EMBARGO_MS)
        maturity = evidence._prospective_maturity(window, evidence.EMBARGO_MS)
        plan = {"declared_ms": now_ms, "window_ms": window, "matures_ms": maturity,
                "roster": source["roster"], "recipe": source["recipe"], "declaration_manifest": manifest_name,
                "versions": versions, "outcomes_engine": outcomes.ENGINE, "calibration": fill_sim.load(train),
                "position_cap": executable.live_max_positions(root)[0], "score_cut": ta.tm.TRAIN_MIN_SCORE,
                "incumbent_sha256": evidence.file_hash(archived),
                "metadata_sha256": evidence.file_hash(archived.with_suffix(".json")),
                "entry": {"exit": "auto_bodem", "coin_side_cost": "measured", "match_bucket_minutes": 60,
                          "comparisons": ["zero", "champion veto", "matched random"]},
                "exit": {"candidate": "auto_bodem be x2", "control": "auto_bodem", "costs": ["fixed", "sim"],
                         "coin": "BTCUSDT", "strategy": "breakout", "situation": "falling, calm"}}
        atomic_write(path, json.dumps(plan, sort_keys=True, indent=1))
    frozen = evidence.freeze(folder, path, plan["declared_ms"], train)
    code = evidence.file_hash(path)
    if not frozen or frozen["code_hash"] != code or frozen["freeze_time"] != plan["declared_ms"]:
        report("inconclusive", "The research declaration no longer matches its frozen receipt.")
        return []
    start, stop = plan["window_ms"]
    if now_ms < maturity:
        report("waiting", "The fixed window is waiting for the maturity UTC day to close.")
        return []
    prior = [row for row in evidence.read(train) if row.get("prospective_sha256") == code]
    if len({row.get("id") for row in prior}) == 7:
        report("recorded", "The fixed comparisons are recorded in the B152 ledger.")
        return []
    if now_ms >= maturity + evidence.PROSPECTIVE_WAIT_MS:
        previous = evidence._json(status_path)
        if previous.get("status") != "not evaluable" or previous.get("declared_ms") != plan["declared_ms"]:
            report("not evaluable", evidence._prospective_not_evaluable(source, plan["roster"], maturity, now_ms))
        return []
    if not evidence._prospective_replay_ready(source, plan["roster"], start, maturity, now_ms):
        report("waiting", "Awaiting a replay covering the frozen roster through the end of the maturity UTC day.")
        return []
    problem = None
    if (source.get("recipe") != plan["recipe"] or plan["versions"] != versions
            or outcomes.ENGINE != plan["outcomes_engine"] or evidence.file_hash(archived) != plan["incumbent_sha256"]
            or evidence.file_hash(archived.with_suffix(".json")) != plan["metadata_sha256"]):
        problem = "The replay, the calibration implementation, or the incumbent differs from the frozen recipe."

    samples = {}

    def add_sample(experiment):
        def append(cost, control, ts, net, arms=None):
            if len(net):
                chance = bootstrap.chance(ts, net, drawdown=False, block_days=bootstrap.BLOCK_DAYS)
                samples[experiment, cost, control] = (chance, evidence.months_of(ts, net), arms)
        return append

    if problem is None:
        try:
            features = ct.inputs_for([str(archived)])
            with ta.observe_primary_reads(table) as seen:
                data = ta.read(table, (*features, *ct.ENTRY_FIELDS))
                comparison = later_break_even(root, table, {}, window=plan["window_ms"], calibration=plan["calibration"],
                                              sample=add_sample("BTC later break-even"))
            pins = receipt.get("tables") or {}
            if not seen or any(not item or item.get("pin") != pins.get(item.get("reader")) for item in seen):
                raise ValueError("the B151 replay bytes do not match")
            X, fixed, ts, strat = ta.arrays(data)
            index = np.frombuffer(data["coin"], dtype=np.uint16)
            keep = ((ts >= start) & (ts < stop) & np.isin(index, [i for i, coin in enumerate(data["coin_names"])
                                                                  if coin in plan["roster"]]))
            expected = ct.predicted(str(archived), X[keep, :len(features)]) if keep.any() else np.empty(0)
            ct.breakout_experiment(root, X[keep, len(features):], fixed[keep], ts[keep], strat[keep], index[keep],
                                   data["coin_names"], expected, plan["calibration"], start, stop, position_cap=plan["position_cap"],
                                   sample=add_sample("Cost-aware breakout"))
        except (OSError, ValueError, TypeError, KeyError) as error:
            samples.clear()
            problem = f"The fixed replay could not be verified ({type(error).__name__}: {error})."
    rows = []
    tests = [("Cost-aware breakout", "measured", control) for control in plan["entry"]["comparisons"]]
    tests += [("BTC later break-even", cost, control) for cost in plan["exit"]["costs"] for control in ("zero", "auto_bodem")]
    for experiment, cost, control in tests:
        chance, months, arms = samples.get((experiment, cost, control), (None, None, None))
        detail = problem or (None if chance else "No complete executable comparison in the fixed window.")
        if not chance and not problem and experiment == "BTC later break-even":
            detail = comparison[0].get("said") or detail
        row = evidence.line(f"B392 {experiment}", experiment, chance, code_hash=code, freeze_time=plan["declared_ms"],
                            data_window=plan["window_ms"], post_freeze=True, cost_column=cost, months=months,
                            manifest_id=manifest_name, compared_to=control, arm_trades=arms, family="fixed prospective")
        row.update(prospective_sha256=code, prospective_matures_ms=maturity, prospective_problem=detail)
        rows.append(row)
    report("inconclusive" if problem else "evaluated", problem or "Fixed comparisons evaluated for the B152 ledger.")
    return rows


def predicted(name: str, X):
    """The champion's predicted net per row, in bps: the number champion_test.picks compares with 0 (LightGBM .txt)."""
    return ct.predicted(name, X)


def calibration(ms, pred, fixed, sim, rule: str) -> Dict[str, Any]:
    """U31: the champion's predicted net in ten equal-count slices against the realised net on the same rows (fixed and
    simulated costs), and the rows it would take (pred > 0) against those it would skip, each with its 95% range."""
    import numpy as np
    ok = np.isfinite(pred) & np.isfinite(sim)
    ms, pred, fixed, sim = ms[ok], pred[ok], fixed[ok], sim[ok]
    if not len(pred):
        return {"rows": 0}
    cut = np.searchsorted(np.quantile(pred, np.linspace(0, 1, 11))[1:-1], pred, "right")   # 0 = the lowest tenth
    deciles = []
    for d in range(10):
        m = cut == d
        if m.any():
            deciles.append({"decile": d + 1, "n": int(m.sum()), "predicted": round(float(pred[m].mean()), 2),
                            "fixed": stats(ms[m], fixed[m]), "sim": stats(ms[m], sim[m])})
    take = pred > 0
    return {"rows": int(len(pred)), "labels": f"the {rule} exit", "note": REUSED, "deciles": deciles,
            "take": {"fixed": stats(ms[take], fixed[take]), "sim": stats(ms[take], sim[take])},
            "skip": {"fixed": stats(ms[~take], fixed[~take]), "sim": stats(ms[~take], sim[~take])}}


def _strategy_attribution(ms, strat, btc, sim, fixed, take):
    """After-cost contributions on the same eligible replay rows, with deliberate skips at zero."""
    import numpy as np

    def row(keep):
        used = keep & take
        n = int(keep.sum())
        values = np.where(take[keep], sim[keep], 0.0)
        if not n:
            return {"eligible": 0, "taken": 0, "net_bps_per_opportunity": None}
        _, days = np.unique(ms[keep] // 86_400_000, return_inverse=True)
        fixed_known = np.isfinite(fixed[used]).all()
        return {"eligible": n, "taken": int(used.sum()), "skipped": n - int(used.sum()),
                "net_bps_per_opportunity": round(float(values.mean()), 4),
                "fixed_net_bps_per_opportunity": round(float(fixed[used].sum()) / n, 4) if fixed_known else None,
                "p05_opportunity_bps": round(float(np.quantile(values, .05)), 4),
                "worst_same_day_bps": round(min(0.0, float(np.bincount(days, weights=values).min())), 4)}

    known, regime = np.isfinite(sim), np.isfinite(btc)
    return {"by_strategy": {str(name): row(known & (strat == i)) for i, name in enumerate(ta.STRATEGIES)
                            if np.any(known & (strat == i))},
            "by_btc_regime": {"positive": row(known & regime & (btc > 0)),
                              "non_positive": row(known & regime & (btc <= 0)), "missing": row(known & ~regime)},
            "missing_outcome": int((~known).sum()), "kind": "descriptive_matched_replay"}


def run(table: Path, champion: Optional[Path], cow: Optional[Path] = None,
        looks: Optional[Dict[str, int]] = None, root: Optional[Path] = None, *, focused_exit=False) -> Dict[str, Any]:
    import numpy as np
    looks = {} if looks is None else looks
    players = [str(champion)] if champion and Path(champion).exists() else []
    model_cols = ct.inputs_for(players)
    cols = (*model_cols, "net_sim_bps", "hold_min")
    from tools import outcomes

    cow_data, cow_wait = None, None
    if outcomes.ranked_cow_required(table.parent):
        data, cow, cow_data, cow_wait = outcomes.read_cow_pair(
            table.parent, table, lambda read: read(table, cols), target="net_sim_bps")
    else:
        data = ta.read(table, cols)
    X, net, ts, strat = ta.arrays(data)
    start = ct.learned_until(players[0]) if players else int(ta.split(ts)[3])
    keep = ts >= start
    if keep.sum() < ct.MIN_TOTAL:
        raise ValueError(f"only {int(keep.sum())} trades after {ta._day(start)}: too few to attribute")
    col = {n: k for k, n in enumerate(cols)}
    X, ts, strat = X[keep], ts[keep], strat[keep]
    fixed, sim = net[keep].astype(float), X[:, col["net_sim_bps"]].astype(float)
    score, side, btc4, tfm = (X[:, col[c]] for c in ("raw_score", "side", "btc_4h_pct", "tfm_15m_bps"))
    coin = np.frombuffer(data["coin"], np.uint16)[keep].astype(np.int64)
    w = executable.overlap_weight(strat.astype(np.int64), coin, ts, executable.ends(ts, X[:, col["hold_min"]]))
    out: Dict[str, Any] = {
        "made": time.strftime("%Y-%m-%d %H:%M"), "table": Path(table).name, "view": VIEW, "overlap": OVERLAP,
        "from_ms": int(start), "to_ms": int(ts.max()), "trades": int(len(ts)),
        "window": (f"after {Path(players[0]).name} stopped learning ({ta._day(start)})" if players
                   else f"the table's last 40% ({ta._day(start)} on): no champion, so no model-based stage")}
    out["stages"] = [
        {"key": "no trade", "said": "0  no trade at all (the baseline)", "n": 0, "mean": 0.0, "low": 0.0, "high": 0.0,
         "label": "baseline"},
        _stage("all, before fees", "1  all signals, before fees and slippage", ts, sim + FIXED_COST_BPS,
               fixed + FIXED_COST_BPS, None, looks, w),
        _stage("all", "1  all signals, after costs", ts, sim, fixed, None, looks, w)]
    known = np.isfinite(score)
    gates = [_gate(f"entry cut {c:.2f}", f"3a entry cut {c:.2f} (the strategy's raw_score)", ts, sim, fixed, score >= c,
                   known, looks, w) for c in CUTS]
    lo, hi = CUTS
    gates.append(_gate("entry cut 0.60 vs 0.30", f"3a entry cut {hi:.2f} against {lo:.2f}, on the trades {lo:.2f} takes",
                       ts, sim, fixed, score >= hi, known & (score >= lo), looks, w))
    veto = None
    if players:
        veto = ct.picks(players[0], X[:, :len(model_cols)], strat)
        gates.append(_gate("champion veto", f"3b champion veto: take when {Path(players[0]).name}'s predicted net is "
                           "above 0 bps", ts, sim, fixed, veto, None, looks, w))
        pred = predicted(players[0], X[:, :len(model_cols)])
        assert ((pred > 0) == veto).all(), "the veto and the predictions disagree"
        out["calibration"] = calibration(ts, pred, fixed, sim, ta.rule_of(table))
    told = (side < 0) | np.isfinite(btc4)   # a long with BTC unknown cannot be told (rule_test: neither side)
    gates.append(_gate("btc brake", "4  BTC brake: no long while BTC is lower than 4 hours ago", ts, sim, fixed,
                       (side < 0) | (btc4 > 0), told, looks, w))
    gates.append(_gate("forecast", "5  a TimesFM forecast known at the decision (with against without)", ts, sim, fixed,
                       np.isfinite(tfm), None, looks, w))
    gates[-1]["comparison_kind"] = "availability_only"
    out["gates"] = gates
    from bot import LIVE_MIN_SCORE   # Live's own cut (0.30), no longer config's 0.60; CODE is a fixed list
    live_cut = float(LIVE_MIN_SCORE)
    chain = (score >= live_cut) & (veto if veto is not None else True)
    out["stages"].append(_stage("live chain", f"7  Live's chain: entry cut {live_cut:.2f}"
                                + (" and the veto" if veto is not None else " (no champion: no veto)"),
                                ts, sim, fixed, chain, looks, w))
    out["exit"] = cow_pairs({"coin_names": data["coin_names"], "ts": ts, "sim": sim,
                             "key": (ts * 4096 + coin) * 16 + strat.astype(np.int64)}, cow, looks, data=cow_data)
    if cow_wait:
        out["cow_wait"] = cow_wait
    out["exits"] = (later_break_even(root, table, looks) if focused_exit else b241_exits(root, looks)) if root else []
    valid_chain = np.isfinite(score)
    out["attribution"] = _strategy_attribution(ts[valid_chain], strat[valid_chain], btc4[valid_chain], sim[valid_chain],
                                                fixed[valid_chain], chain[valid_chain])
    out["attribution"]["missing_entry_score"] = int((~valid_chain).sum())
    from tools import evidence

    out["audit"] = {"schema": 1, "id": "strategy_attribution", "title": "After-cost strategy attribution",
                    "source_s": Path(table).stat().st_mtime, "source_kind": "training_replay", "status": "recorded",
                    "reason": "Contributions on the shared replay window are descriptive. Forecast availability does not identify its incremental effect.",
                    "dependency": "Match a fresh B171b feature-group receipt on this exact table", "owner": "Training",
                    "pins": {"table": Path(table).name, "control": evidence.file_hash(Path(players[0])) if players else None,
                             "from_ms": int(start), "to_ms": int(ts.max()), "cost": "net_sim_bps"},
                    "facts": {"rows": {"value": int(len(ts)), "unit": "opportunities"},
                              "missing_entry_score": {"value": out["attribution"]["missing_entry_score"], "unit": "opportunities"}}}
    out["looks"] = dict(looks)
    return out


def _bps(s: Dict[str, Any]) -> str:
    if not s or not s.get("n"):
        return "no trades"
    eff = f", effective ~{s['effective']:,}" if s.get("effective") is not None else ""
    return f"{s['n']:,} trades{eff}, {s['mean']:+.1f} bps (95% {s['low']:+.1f} to {s['high']:+.1f}, {s['blocks']} blocks)"


def report(r: Dict[str, Any]) -> str:
    lines = [f"PROFIT ATTRIBUTION (B153), made {r['made']}",
             f"Table {r['table']}. Window: {r['window']}, {ta._day(r['from_ms'])} to {ta._day(r['to_ms'])}: {r['trades']:,} trades.",
             f"View: {r['view']}.", f"Note: {r['overlap']}.",
             "Per trade in bps after simulated costs (fixed costs beside it); 95% ranges from 7-day blocks.",
             "Labels (U28): credible positive / credible negative / inconclusive, corrected over each component's looks.",
             "", "THE SAME TRADES, STEP BY STEP"]
    for s in r["stages"]:
        if s["key"] == "no trade":
            lines.append(f"  {s['said']}: 0.0 bps")
            continue
        lines.append(f"  {s['said']}: {_bps(s)}; fixed costs {s['fixed_mean']:+.1f}; {s['label'].upper()} (look {s['looks']})")
    lines += ["", "EACH GATE, BOTH WAYS"]
    for g in r["gates"]:
        diff = "" if g["diff"] is None else (f": accepted minus rejected {g['diff']:+.1f} bps (95% {g['low']:+.1f} to "
                                             f"{g['high']:+.1f}, {g['blocks']} blocks; fixed costs {g['fixed_diff']:+.1f})")
        lines += [f"  {g['said']}{diff}; {g['label'].upper()} (look {g['looks']})",
                  f"      accepted {_bps(g['accepted'])}", f"      rejected {_bps(g['rejected'])}"]
    e = r.get("exit")
    lines.append("")
    if e is None:
        lines.append("6  EXIT: " + (r.get("cow_wait") or "no Cow Milker table this round: ATR against Cow Milker not measured."))
    elif not e["n"]:
        lines.append(f"6  EXIT: no trade found in both {r['table']} and {e['table']}" + (f" ({e['why']})" if e.get("why") else "") + ".")
    else:
        lines += [f"6  EXIT, paired on {e['n']:,} trades in both tables ({e['table']}): Cow Milker minus ATR "
                  f"{e['diff']:+.1f} bps (95% {e['low']:+.1f} to {e['high']:+.1f}); {e['label'].upper()} (look {e['looks']})",
                  f"      ATR {_bps(e['atr'])}", f"      Cow {_bps(e['cow'])}"]
    lines += _b241_lines(r.get("exits") or [])
    c = r.get("calibration")
    if c and c.get("rows"):
        lines += ["", f"CALIBRATION OF THE CHAMPION (U31): its predicted net against the realised net, {c['rows']:,} rows; "
                      f"labels are {c['labels']}",
                  f"  Note: {c['note']}.", "  tenth   trades   predicted   realised fixed   realised simulated (95% range)"]
        lines += [f"  {d['decile']:>5} {d['n']:>8,} {d['predicted']:>+11.1f} {d['fixed']['mean']:>+16.1f}   "
                  f"{d['sim']['mean']:+.1f} ({d['sim']['low']:+.1f} to {d['sim']['high']:+.1f})" for d in c["deciles"]]
        for k, said in (("take", "it would take (predicted > 0)"), ("skip", "it would skip")):
            lines.append(f"  {said}: simulated {_bps(c[k]['sim'])}; fixed {_bps(c[k]['fixed'])}")
    lines += ["", "NOT MEASURED HERE",
              "  - Live's scanner filters (spread, too far past the level, minimum order): not in the table.",
              "  - A model without the forecast inputs: needs a second training. Only with/without a forecast value is shown.",
              "", "NOTES",
              f"  - Every stage and gate: {r['overlap']}.",
              "  - Replayed trades, not Live fills. Nothing changes by itself. This is not investment advice.", ""]
    return "\n".join(lines)


def _b241_lines(exits: List[Dict[str, Any]]) -> List[str]:
    """One EXIT line per B241 variant, then the trend and breakout/accel split, in the report and attribution.txt."""
    if not exits:
        return []
    if exits[0].get("experiment"):
        lines = ["", "6  EXIT, B392: BTC breakout in falling, calm conditions, after simulated costs.",
                 "      One position at a time, using identical decisions and waiting for both arms to close."]
    else:
        lines = ["", "6  EXIT, B241 (Training only): each wider ATR stop or later ATR break-even minus its own base, "
                 "on the same signals in the outcome table, after simulated costs.", f"      {OVERLAP}"]
    for e in exits:
        who = f"{e['variant']} minus {e['base']}"
        if e.get("missing") or not e.get("n"):
            lines.append(f"6  EXIT, B241: {who}: {e.get('said') or 'not in the outcome table yet'}.")
            continue
        lines += [f"6  EXIT, B241, paired on {e['n']:,} signals: {who} "
                  f"{e['diff']:+.1f} bps (95% {e['low']:+.1f} to {e['high']:+.1f}, {e['blocks']} blocks, "
                  f"effective ~{e['effective']:,}); {e['label'].upper()} (look {e['looks']})",
                  f"      {e['base']} {_bps(e['base_net'])}",
                  f"      {e['variant']} {_bps(e['variant_net'])}"]
        if s := e.get("sensitivity"):
            result = s.get("said") or f"{s.get('diff', 0):+.1f} bps over {s.get('n', 0):,} paired trades"
            lines.append(f"      {s['variant']} sensitivity: {result}.")
            continue
        for bit, said in (("trend", "trend (trend_long, trend_short)"), ("burst", "breakout/accel")):
            s = e.get(bit) or {}
            if not s.get("n"):
                lines.append(f"      {said}: no trades")
            else:
                lines.append(f"      {said}, paired on {s['n']:,}: {s['diff']:+.1f} bps "
                             f"(95% {s['low']:+.1f} to {s['high']:+.1f}, {s['blocks']} blocks, "
                             f"effective ~{s['effective']:,}); {s['label'].upper()} (look {s['looks']})")
    return lines


def commit_report(folder: Path, name: str, round_id, payload=None):
    """Journal the calculated looks and their report before updating either public file."""
    path = folder / f"{name}_commit.json"
    if payload is None:
        if round_id is None or not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["round"] != round_id:
            return None
        payload = record["payload"]
    elif round_id is not None:
        atomic_write(path, json.dumps({"round": round_id, "payload": payload}))
    atomic_write(folder / "attribution_looks.json", json.dumps(payload["looks"], indent=1))
    atomic_write(folder / f"{name}.json", json.dumps(payload["report"], indent=1))
    atomic_write(folder / f"{name}.txt", payload["text"])
    return payload["text"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Profit attribution on the same replayed trades (B153). A report only.")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--table", default="", help="default: the newest replay table in logs/training")
    ap.add_argument("--round-id", default=os.environ.get(ROUND_ID_ENV))
    ap.add_argument("--focused-exit", action="store_true", help="report the B392 paired BTC exit comparison")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / "logs" / "training"
    if (recovered := commit_report(out, "attribution", a.round_id)) is not None:
        print(recovered, flush=True)
        return 0
    table = ta.newest_table(out, a.table)
    if table is None:
        print("No replay table yet: nothing to attribute.", flush=True)
        return 0
    champion = root / "models" / f"lightgbm_all_{ta.rule_of(table)}.txt"
    looks_file = out / "attribution_looks.json"
    try:
        looks = json.loads(looks_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        looks = {}
    from tools import outcomes

    proof, reason = outcomes._cow_publication(out, table)
    cow = proof if isinstance(proof, Path) else None
    got = run(table, champion if champion.exists() else None, cow, looks, root, focused_exit=a.focused_exit)
    if reason:
        got.setdefault("cow_wait", reason)
    text = report(got)
    commit_report(out, "attribution", a.round_id, {"looks": got["looks"], "report": got, "text": text})
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
