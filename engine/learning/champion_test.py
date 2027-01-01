"""Challenger against champion: does a new model beat what is there now, on trades neither of them learned from?

    .venv\\Scripts\\python.exe tools\\champion_test.py           the newest model against the two fixed rules
    .venv\\Scripts\\python.exe tools\\champion_test.py --challenger models\\nn_all_auto_bodem.pt --champion models\\lightgbm_all_auto_bodem.txt

A player picks trades out of the rule test's table (tools/rule_test.py):
  a model file   lightgbm_all_*.txt (tools/train_all_strategies.py) or nn_all_*.pt (tools/train_nn.py): the trades
                 it expects to end above zero after costs
  <name>.npy     an XGBoost or CatBoost challenger's answers for every row of this table (tools/boosters.py)
  breakout       every breakout signal
  massa          breakouts when at least three of four crowd measures oppose the trade
The test time starts where the last of the models stopped learning (its split) and is cut in PERIODS equal parts.
The challenger wins only when all four hold:
  1. a better result per trade in at least NEED of the PERIODS parts; a part in which either player has fewer than
     MIN_PART trades is nobody's
  2. at least MIN_TOTAL trades of its own
  3. its worst part is not worse than the champion's worst part
  4. its own result per trade over the whole test time is above zero after costs
Winning changes nothing by itself: which model the bot uses, and whether it may decide, stays the owner's call.
The result is also kept in the challenger's .json ("champion_test"), per strategy too, so that the drift watch and the
model register can compare like with like. B40: every test also adds one line to champion_tests.jsonl beside the table,
with each player's trades, average, halves and chance test, for the training page (tools/training_page.py).
Every model must belong to the table's exit rule (its .json names the table it learned from): a model of another rule
would be judged on trades it never meant to pick, so the test stops before it reads anything.
No key, no orders, no internet; it writes its report and that one entry.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import append_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
import bootstrap  # noqa: E402
import executable  # noqa: E402   B150: the view its trades are read in
import train_all_strategies as ta  # noqa: E402
from config import EXIT_RULES  # noqa: E402

PERIODS, NEED, MIN_PART, MIN_TOTAL = 6, 4, 50, ta.rt.MIN_TRADES
TESTS = "champion_tests.jsonl"   # one line per test, beside the table (tools/training_page.py reads it)
FIXED = {"breakout": "elke breakout (wat Live nu doet)",
         "massa": "de massa-regel (breakout als minstens 3 van de 4 accounts andersom staan)"}
ENTRY_FIELDS = ("side", "btc_30d_pct", "btc_wild", "hold_min", "net_sim_bps", "raw_score")


def learned_until(name: str) -> int:
    """The time (ms) a model stopped learning; 0 for a fixed rule, which learned nothing."""
    if name in FIXED:
        return 0
    meta = Path(name).with_suffix(".json")
    if not Path(name).exists() or not meta.exists():
        raise ValueError(f"{name}: the model file or its accompanying JSON file is missing")
    return int(json.loads(meta.read_text(encoding="utf-8"))["split_ms"])


def rule_of_model(name: str) -> str | None:
    """The exit rule a model learned under: that of the table its .json names, else the one in its file name
    (lightgbm_all_<rule>[_<date>].txt, nn_all_<rule>.pt); "onbekend" when neither tells, None for a fixed rule."""
    if name in FIXED:
        return None
    try:
        table = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8")).get("table") or ""
    except (OSError, ValueError):
        table = ""
    if table:
        return ta.rule_of(table)
    stem = Path(name).stem.removeprefix("lightgbm_all_").removeprefix("nn_all_")
    known = [r for r in EXIT_RULES if stem == r or stem.startswith(r + "_")]
    return max(known, key=len) if known else "onbekend"   # the longest: auto_bodem_vorige is auto_bodem, not auto


def same_rule(table: Path, players) -> None:
    """ValueError (the plain-language reason) when a model belongs to another exit rule than the table."""
    want = ta.rule_of(table)
    for name in players:
        got = rule_of_model(name)
        if got is not None and got != want:
            raise ValueError(f"{Path(name).name} uses exit rule {got}. Table {Path(table).name} uses {want}. "
                             "Choose a table and a model that use the same exit rule.")


def predicted(name: str, X, keep=None):
    """The fitted player's predictions in target bps, using its own input ordering."""
    feats = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8")).get("features") or []
    # an older model knows the first inputs only; one trained with optional inputs has those at the end
    core = [f for f in feats if f not in ta.OPTIONAL]
    if not ta.assist.one_model_inputs_match(core) or feats != core + [f for f in ta.OPTIONAL if f in feats]:
        raise ValueError(f"{name}: dit model hoort bij andere invoer dan deze tabel geeft")
    if name.lower().endswith(".npy"):   # a challenger's answers, made where its library is (tools/boosters.py)
        import numpy as np
        p = np.load(name)
        if keep is None or len(p) != len(keep):
            raise ValueError(f"{name}: these answers do not belong to this table")
        return p[keep]
    columns = {f: i for i, f in enumerate((*ta.INPUTS, *ta.OPTIONAL))}
    X = ta.model_matrix(X, columns, feats)
    if name.lower().endswith(".pt"):
        import train_nn
        return train_nn.predict(name, X)
    import lightgbm as lgb
    return lgb.Booster(model_file=str(name)).predict(X)


def model_domain(name, strat):
    """Use the column's stable strategy codes and the fitted model's own domain."""
    import numpy as np

    if not name.lower().endswith(".txt"):
        return True
    meta = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8"))
    names = meta.get("trained_strategies", meta.get("strategies"))
    if not isinstance(names, list):
        return True
    return np.isin(strat, [i for i, strategy in enumerate(ta.STRATEGIES) if strategy in names])


def picks(name: str, X, strat, keep=None):
    """Which of these trades the player takes (a mask). keep: which of the table's rows these trades are."""
    if name == "breakout":
        return strat == ta.STRATEGIES.index("breakout")
    if name == "massa":
        return ta.simple_rule(X, strat)
    return (predicted(name, X, keep) > 0) & model_domain(name, strat)


def measured_cost(calibration, symbol, side):
    """Two taker fees and two market legs. Use the coin's measured entry slip for the other leg if stop slip is unknown."""
    from tools import fill_sim

    coin = fill_sim.base(symbol)
    way = "long" if side > 0 else "short"
    real = calibration.get("real") or {}

    def median(kind, suffix):
        row = (real.get(kind) or {}).get(f"coin:{coin}|{suffix}") or {}
        value = row.get("bps")
        if isinstance(value, (int, float)) and math.isfinite(value) and (row.get("n") or 0) >= fill_sim.REAL_LEAST:
            return max(0.0, value)
        return None

    fee, entry, stop = median("fee", "all"), median("entry", f"{way}|market"), median("stop", way)
    if fee is None or entry is None:
        return None
    return 2 * fee + entry + (entry if stop is None else stop)


def breakout_experiment(root, fields, fixed_net, ts, strat, coins, names, expected, calibration, start, end,
                        *, position_cap=None, sample=None):
    """Judge a single veto and matched random times on the common measured-cost opportunity set."""
    import numpy as np
    from tools import adaptive_exit, attribution, random_entry

    side, trend, wild, hold, _sim, score = fields.T
    # btc_30d_pct is already signed in rule_test.joined.
    eligible = ((strat == ta.STRATEGIES.index("breakout")) & (ts >= start) & (ts < end)
                & np.isin(side, (-1, 1)))
    gross = fixed_net + attribution.FIXED_COST_BPS
    complete = eligible & np.isfinite(gross) & np.isfinite(hold) & (hold >= 0) & np.isfinite(trend) & np.isfinite(wild)
    eligible_idx = np.flatnonzero(eligible)
    excluded = defaultdict(set)
    for i in eligible_idx:
        excluded[(names[coins[i]], int(side[i]))].add(int(ts[i]))
    available = {(k, d): measured_cost(calibration, name, d) for k, name in enumerate(names) for d in (-1, 1)}
    cost = np.full(len(ts), np.nan)
    for (coin, direction), value in available.items():
        if value is not None:
            cost[complete & (coins == coin) & (side == direction)] = value
    covered = complete & np.isfinite(cost) & np.isfinite(expected)
    finish = executable.ends(ts, hold)
    maximum, maximum_source = (position_cap, "frozen position cap") if position_cap else executable.live_max_positions(root)

    def schedule(mask):
        idx = np.flatnonzero(mask)
        return idx[executable.view(strat[idx], coins[idx], ts[idx], finish[idx], score[idx], max_pos=maximum)]

    all_entries = schedule(covered)
    old_veto = schedule(covered & (expected > 0))
    cost_veto = schedule(covered & (expected + attribution.FIXED_COST_BPS > cost))
    net = gross - cost
    groups = defaultdict(list)
    for i in cost_veto:
        situation = adaptive_exit.situation(float(trend[i]), float(wild[i]))
        hour = int(ts[i]) // random_entry.MATCH_MS * random_entry.MATCH_MS
        groups[(names[coins[i]], int(side[i]), situation, hour)].append(i)
    counts = Counter({key: len(rows) for key, rows in groups.items()})
    controls = random_entry.matched_minutes(root, counts, excluded, start, end, attribution.FIXED_COST_BPS, maximum)
    matched, random_times, random_net = [], [], []
    for key, rows in groups.items():
        control = controls.get(key, ())
        kept = random.Random(f"B392:matched-veto:{key}").sample(rows, len(control))
        matched.extend(kept)
        random_times.extend(t for t, _ in control)
        random_net.extend(value + attribution.FIXED_COST_BPS - cost[i] for i, (_, value) in zip(kept, control))
    random_net = np.asarray(random_net)
    summary = {name: attribution.stats(ts[idx], net[idx]) for name, idx in
               (("unfiltered_breakout", all_entries), ("champion_veto", old_veto), ("cost_aware_veto", cost_veto),
                ("cost_aware_matched", matched))}
    summary["matched_random"] = attribution.stats(random_times, random_net)
    summary["matched_delta"] = attribution.stats(ts[matched], net[matched] - random_net)
    summary["no_trade"] = {"n": 0, "mean": 0.0, "blocks": 0}
    if sample is not None:
        active = np.union1d(cost_veto, old_veto)
        delta = np.isin(active, cost_veto).astype(int) - np.isin(active, old_veto).astype(int)
        sample("measured", "zero", ts[cost_veto], net[cost_veto])
        sample("measured", "champion veto", ts[active], net[active] * delta, [len(cost_veto), len(old_veto)])
        sample("measured", "matched random", ts[matched], net[matched] - random_net, [len(matched), len(random_times)])
    return {"status": "historical comparison" if matched else "inconclusive: no executable matched pairs",
            "from_ms": start, "to_ms_exclusive": end, "eligible": int(eligible.sum()),
            "missing_outcome_or_situation": int((eligible & ~complete).sum()),
            "missing_cost": int((complete & ~np.isfinite(cost)).sum()), "measured_cohort": int(covered.sum()),
            "unmatched_cost_aware": len(cost_veto) - len(matched), "max_positions": maximum,
            "position_cap_source": maximum_source, "exit": "auto_bodem", "match_bucket_minutes": 60,
            "measured_round_trip_bps": {f"{names[k]}:{d:+}": v for (k, d), v in available.items() if v is not None},
            "arms": summary}


def inputs_for(players) -> tuple:
    """What to read from the table: INPUTS, and the optional ones when one of the models was trained on them."""
    for name in players:
        if name not in FIXED:
            feats = json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8")).get("features") or []
            if set(feats) & set(ta.OPTIONAL):
                return (*ta.INPUTS, *ta.OPTIONAL)
    return ta.INPUTS


def compare(net, ts, challenger, champion, start: int, end: int) -> Dict[str, Any]:
    """The four checks over [start, end]. net: result per trade in bps; ts: decision times; the players' masks."""
    import numpy as np
    part = np.minimum((ts - start) * PERIODS // max(end - start, 1), PERIODS - 1)
    rows, wins, worst = [], 0, {"a": None, "b": None}
    for k in range(PERIODS):
        a, b = net[challenger & (part == k)], net[champion & (part == k)]
        enough = min(len(a), len(b)) >= MIN_PART
        better = bool(enough and a.mean() > b.mean())
        wins += better
        for key, x in (("a", a), ("b", b)):
            if len(x) >= MIN_PART:
                worst[key] = float(x.mean()) if worst[key] is None else min(worst[key], float(x.mean()))
        rows.append({"from": start + (end - start) * k // PERIODS, "to": start + (end - start) * (k + 1) // PERIODS,
                     "a": a, "b": b, "verdict": "te weinig trades" if not enough else "uitdager" if better else "kampioen"})
    a, b = net[challenger], net[champion]
    checks = [wins >= NEED, len(a) >= MIN_TOTAL,
              worst["a"] is not None and worst["b"] is not None and worst["a"] >= worst["b"],
              bool(len(a) and a.mean() > 0)]
    return {"parts": rows, "wins": wins, "worst": worst, "all": (a, b), "checks": checks, "won": all(checks)}


def strict_lines(sim, players: Dict[str, Any]) -> List[str]:
    """Each player's picks on the stricter simulated costs (net_sim_bps: Live's real slip, stop slip and fee), next
    to the plain ones above; a report only, the target stays net_bps."""
    import numpy as np
    out = ["ON THE STRICTER COSTS (B137, net_sim_bps; a report only, the test above uses the fixed costs):"]
    for name, mask in players.items():
        x = sim[mask]
        x = x[~np.isnan(x)]
        out.append(f"  {name}: {len(x)} trades, {_pct(float(x.mean())) if len(x) else 'no simulated costs in this table'}")
    return out + [""]


def entry_lines(experiment):
    if experiment is None:
        return []
    lines = [f"B392 COST-AWARE BREAKOUT VS MATCHED RANDOM: {experiment['status']}."]
    if arms := experiment.get("arms"):
        lines.append(f"  {experiment['measured_cohort']:,} comparable decisions of {experiment['eligible']:,}; "
                     f"{experiment['missing_cost']:,} lacked measured costs; "
                     f"{experiment['unmatched_cost_aware']:,} executed veto entries lacked an executable random match.")
        for name, result in arms.items():
            value = result["mean"]
            mean = f"{value:+.2f} bps" if value is not None else "unavailable"
            interval = (f"; 95% {result['low']:+.2f} to {result['high']:+.2f} bps"
                        if result.get("low") is not None and result.get("high") is not None else "")
            lines.append(f"  {name.replace('_', ' ')}: {mean} ({result['n']:,} trades, {result['blocks']} weekly blocks{interval})")
    return [*lines, ""]


def _pct(bps) -> str:
    return "onbekend" if bps is None else f"{bps / 100:+.2f}%"


def _block(champion: str, r: Dict[str, Any]) -> List[str]:
    yn = lambda ok: "ja" if ok else "nee"  # noqa: E731
    a, b = r["all"]
    return [
        f"TEGEN: {FIXED.get(champion) or 'het model ' + Path(champion).name}",
        f"  {'deel':<5}{'periode':<26}{'uitdager':<42}{'kampioen':<42}beter",
        *(f"  {k:<5}{ta._day(p['from']) + ' - ' + ta._day(p['to']):<26}{ta._stat(p['a']):<42}{ta._stat(p['b']):<42}{p['verdict']}"
          for k, p in enumerate(r["parts"], 1)),
        f"  {'':<5}{'de hele testtijd':<26}{ta._stat(a):<42}{ta._stat(b)}",
        f"  1. Beter in minstens {NEED} van de {PERIODS} delen: {yn(r['checks'][0])} ({r['wins']})",
        f"  2. Genoeg eigen trades (minstens {MIN_TOTAL}): {yn(r['checks'][1])} ({len(a)})",
        f"  3. Slechtste deel niet slechter dan dat van de kampioen: {yn(r['checks'][2])} "
        f"({_pct(r['worst']['a'])} tegen {_pct(r['worst']['b'])})",
        f"  4. Zelf winst na kosten over de hele testtijd: {yn(r['checks'][3])} "
        f"({_pct(float(a.mean()) if len(a) else None)} per trade)",
        f"  UITSLAG: {'DE UITDAGER WINT' if r['won'] else 'DE KAMPIOEN BLIJFT'}",
        ""]


def by_strategy(net, strat, mine) -> Dict[str, Dict[str, Any]]:
    """Per strategy: all its test trades and the ones the challenger takes, in the form of the trainer's held_out."""
    out = {}
    for k, name in enumerate(ta.STRATEGIES):
        every, chosen = net[strat == k], net[(strat == k) & mine]
        if len(every):
            out[name] = {"n_test": int(len(every)), "avg_net_bps_all": round(float(every.mean()), 2),
                         "n_expected_positive": int(len(chosen)),
                         "avg_net_bps_expected_positive": round(float(chosen.mean()), 2) if len(chosen) else None}
    return out


def keep_in_meta(model: str, result: Dict[str, Any], key: str = "champion_test") -> None:
    """Adds the test's result to the model's .json under `key`. Its date stays: the drift watch dates a model by this
    file."""
    meta = Path(model).with_suffix(".json")
    was = meta.stat()
    data = json.loads(meta.read_text(encoding="utf-8"))
    data[key] = result
    atomic_write(meta, json.dumps(data, indent=1))
    os.utime(meta, (was.st_atime, was.st_mtime))


def player(net, ts, mask, mid: int, high=None) -> Dict[str, Any]:
    """One player's numbers on the test trades: how many, the average, each half of the test time, and B32's
    chance test. B293: with high (the 0.60+ rows), its three score bands too."""
    x, t = net[mask], ts[mask]
    mean = lambda v: round(float(v.mean()), 2) if len(v) else None  # noqa: E731
    return {"n": int(len(x)), "per_trade_bps": mean(x), "halves": [mean(x[t < mid]), mean(x[t >= mid])],
            "chance": bootstrap.chance(t, x), **({"bands": ta.bands(x, high[mask])} if high is not None else {})}


def note(folder: Path, record: Dict[str, Any]) -> None:
    """Every champion test, one JSON line in champion_tests.jsonl beside the table, for the training page."""
    try:
        with append_jsonl(Path(folder) / TESTS) as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError:
        pass   # a report only: the test's verdict stands without it


def run(table: Path, challenger: str, champions: List[str], label: str = "", *, entry_root=None) -> Tuple[str, List[bool]]:
    """(the plain-language report, per champion whether the challenger won). label: what the training page calls the
    challenger when its file name does not say (tools/tune.py: "tuned")."""
    import numpy as np
    start = max(learned_until(n) for n in (challenger, *champions))   # also: every model file is there
    same_rule(table, (challenger, *champions))   # before the minutes of reading the table
    for name in (challenger, *champions):   # answers by row number count for their own table only
        if name.endswith(".npy") and json.loads(Path(name).with_suffix(".json").read_text(encoding="utf-8")).get(
                "table") != Path(table).name:
            raise ValueError(f"{name}: these answers do not belong to this table")
    entry_control = next((name for name in champions if name not in FIXED and name.endswith(".txt")), None)
    entry_enabled = entry_root is not None and ta.rule_of(table) == "auto_bodem"
    fields = ENTRY_FIELDS if entry_enabled and entry_control else ("net_sim_bps", "raw_score")
    data = ta.read(table, (*inputs_for((challenger, *champions)), *fields))  # extra columns are never model inputs
    X, net, ts, strat = ta.arrays(data)
    extra, X = X[:, -len(fields):], X[:, :-len(fields)]
    sim, high = extra[:, -2], ta.high_band(extra[:, -1:], ["raw_score"])
    entry_fields = extra if fields == ENTRY_FIELDS else None
    if not start:   # fixed rules only: the last 40% of the table, as every report here
        start = ta.split(ts)[3]
    keep = ts >= start
    on_sim = challenger.endswith(".npy") and json.loads(Path(challenger).with_suffix(".json").read_text(
        encoding="utf-8")).get("cost_column") == "sim"   # learned on the simulated cost, so judged on it, both sides
    if on_sim:
        keep &= np.isfinite(sim)
    if keep.sum() < MIN_TOTAL:
        raise ValueError(f"na {ta._day(start)} staan er maar {int(keep.sum())} trades in de tabel: te weinig om te toetsen")
    X, fixed, ts, strat, sim, high = X[keep], net[keep], ts[keep], strat[keep], sim[keep], high[keep]
    net = fixed
    if on_sim:
        net = sim
    end, mine = int(ts.max()), picks(challenger, X, strat, keep)
    prediction = (np.where(model_domain(entry_control, strat), predicted(entry_control, X, keep), -np.inf)
                  if entry_fields is not None else None)
    theirs = {c: prediction > 0 if c == entry_control and prediction is not None else picks(c, X, strat, keep)
              for c in champions}
    results = [(c, compare(net, ts, mine, theirs[c], start, end)) for c in champions]
    named = lambda c: c if c in FIXED else Path(c).name  # noqa: E731
    mid = start + (end - start) // 2
    players = {"challenger": player(net, ts, mine, mid, high),
               **{named(c): player(net, ts, theirs[c], mid, high) for c in champions}}
    experiment = None
    if entry_enabled:
        experiment = {"status": "inconclusive: the existing champion is unavailable"}
    if entry_fields is not None:
        from tools import evidence, fill_sim, walk_forward
        from tools.frozen_round import TrainingPaused

        try:
            calibration = fill_sim.load(Path(table).parent)
            start_entry = max(start, next(walk_forward.development_windows())[1])
            end_entry = walk_forward.DEVELOPMENT_END_MS - ta.GAP
            experiment = breakout_experiment(Path(entry_root), entry_fields[keep], fixed, ts, strat,
                                             np.frombuffer(data["coin"], dtype=np.uint16)[keep], data["coin_names"],
                                             prediction, calibration, start_entry, end_entry)
            experiment.update(incumbent=named(entry_control), incumbent_sha256=evidence.file_hash(Path(entry_control)),
                              calibration_made=calibration.get("made"))
        except TrainingPaused:
            raise
        except (OSError, ValueError, TypeError, KeyError) as error:
            experiment = {"status": f"inconclusive: {type(error).__name__}: {error}"}
    note(Path(table).parent, {"made": time.strftime("%Y-%m-%d %H:%M"), "table": Path(table).name, "from_ms": int(start),
                              "to_ms": end, "challenger": named(challenger), "label": label, "players": players,
                              **({"cost_aware_breakout": experiment} if experiment is not None else {}),
                              "won": {named(c): bool(r["won"]) for c, r in results}})
    lines = [
        f"TEST: CHALLENGER VS CHAMPION, generated at {time.strftime('%Y-%m-%d %H:%M')}",
        f"Table: {Path(table).name}. Coins ({len(data['coins'])}): {', '.join(data['coins'])}.",
        f"Test period: {ta._day(start)} to {ta._day(end)} in {PERIODS} equal parts, with {len(net)} trades unseen by either model.",
        executable.RAW_VIEW,
        f"Uitdager: {FIXED.get(challenger) or 'het model ' + Path(challenger).name + ' (de trades waarvan het winst verwacht)'}",
        "",
        *(line for c, r in results for line in _block(c, r)),
        *strict_lines(sim, {"the challenger": mine, **{named(c): theirs[c] for c in champions}}),
        *entry_lines(experiment),
        "B293 SCORE BANDS (the same test trades by their score after costs; Training takes 0.30 and up since B293):",
        *(f"  {name}: {ta.bands_said(v['bands'])}" for name, v in players.items()),
        "",
        "NOTES",
        "  - These trades were replayed. The crowd rule was found using this table. New trades",
        "    come from Demo and Live.",
        f"  - A part counts for neither model if either has fewer than {MIN_PART} trades.",
        "  - You choose which model the bot uses and whether it can influence decisions.",
        "  - This is not financial advice.",
        ""]
    if challenger not in FIXED:
        mean = lambda x: round(float(x.mean()), 2) if len(x) else None  # noqa: E731
        spread = lambda x: round(float(x.std(ddof=1)), 2) if len(x) > 1 else None  # noqa: E731
        keep_in_meta(challenger, {
            "made": time.strftime("%Y-%m-%d %H:%M"), "table": Path(table).name, "from_ms": int(start), "to_ms": end,
            "won": {named(c): bool(r["won"]) for c, r in results},
            "per_trade_bps": {"challenger": mean(net[mine]), **{named(c): mean(r["all"][1]) for c, r in results}},
            "sd_bps": {"challenger": spread(net[mine])}, "n": {"challenger": int(len(net[mine]))},
            "chance": players["challenger"]["chance"],   # the challenger's trades, by day
            "bands": players["challenger"]["bands"],
            "by_strategy": by_strategy(net, strat, mine)})
    return "\n".join(lines), [r["won"] for _c, r in results]


def newest_model(folder: Path) -> str:
    models = sorted((*Path(folder).glob("lightgbm_all_*.txt"), *Path(folder).glob("nn_all_*.pt")), key=lambda f: f.stat().st_mtime)
    return str(models[-1]) if models else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="A new model against the current one on trades neither learned from (read-only).")
    ap.add_argument("--table", default="", help="a trades_....csv.gz of the rule test (default: the newest in --out-dir)")
    ap.add_argument("--challenger", default="", help="a model file (default: the newest lightgbm_all_*.txt or nn_all_*.pt in models)")
    ap.add_argument("--champion", default="breakout,massa,lightgbm",
                    help="comma list: breakout, massa, a model file, or lightgbm for the newest lightgbm_all_*.txt "
                         "of the table's exit rule that is not the challenger (skipped when there is none)")
    ap.add_argument("--models", default=str(ROOT / "models"), help="the folder the newest model is looked up in")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"), help="where the tables are and the report goes")
    a = ap.parse_args(argv)
    table = ta.newest_table(Path(a.out_dir), a.table)
    challenger = a.challenger or newest_model(Path(a.models))
    if table is None or not challenger:
        print("Trade table or model missing. Run \"Test strategies on Binance.bat\" and "
              "\"Train LightGBM on all strategies.bat\".", flush=True)
        return 1
    champions = []
    for c in (c.strip() for c in a.champion.split(",")):
        if c == "lightgbm":   # the newest LightGBM model over all strategies that is not the challenger: the one before it
            found = sorted((f for f in Path(a.models).glob("lightgbm_all_*.txt") if f.resolve() != Path(challenger).resolve()
                            and rule_of_model(str(f)) == ta.rule_of(table)), key=lambda f: f.stat().st_mtime)
            c = str(found[-1]) if found else ""
        if c and c not in champions and (c in FIXED or Path(c).resolve() != Path(challenger).resolve()):
            champions.append(c)   # nobody is held against itself
    if not champions:
        print("  No champion model to compare.", flush=True)
        return 1
    print(f"Examining {Path(challenger).name} using {table.name}.", flush=True)
    try:
        report, won = run(table, challenger, champions)
    except ValueError as e:
        print(f"  Failed: {e}", flush=True)
        return 1
    rep = Path(a.out_dir) / f"toets_{Path(challenger).stem}_{time.strftime('%Y%m%d-%H%M')}.txt"
    atomic_write(rep, report)
    print("\n" + report, flush=True)
    print(f"  Report: {rep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
