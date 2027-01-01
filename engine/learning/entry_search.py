"""B135's bounded one-parameter search and frozen later comparison for Training."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from functools import lru_cache
import csv
import hashlib
import io
import json
import math
import re
import sys
import time
from pathlib import Path
import zipfile

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from tools.paths import bot_of, real_file  # noqa: E402

import config
from state import atomic_write
from tools import evidence, executable, holdout, manifest, outcomes, replay_store as replay
from tools import rule_test as rt
from tools import train_entry_model as tm

HOME, STATUS = "entry_search", "entry_search.json"
PARENTS, REPLAYS, MONTHS, TRIES = 2, 4, 18, 4  # reviewed B135 search envelope
STUDY_MONTHS, MARKET_LIMIT, BUDGET_S = 3, 4, 20 * 60
ALL_MARKETS = 80   # a study runs on every coin with data for the window (was MARKET_LIMIT, the first four only)   # B295: 3 whole months, so the newest edge (its last month
# keeps a 14-day label tail) can still fill evidence.WEEKS weekly blocks
SCREEN_INTERVAL = 5 * 60
CUTS = (0.60, 0.30)
RULE = "atr_1u"
COVER = 0.8
PREFERRED = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT")
MARKET_WARM = 40 * 86_400_000  # 200 complete 4h candles plus alignment and an earlier bar
LATER_MONTHS = 2   # the frozen later comparison's oldest months, as before B295
CODE = (*replay.TRADE_CODE, "tools/rule_test.py", "tools/extra_inputs.py", "tools/outcomes.py",
        "tools/entry_signals.py", "tools/entry_study.py")
# The reviewed B186/B187 execution code has the same recipe identity after a scheduling-only change.
PREVIOUS_EXECUTION = "f01eb51550a96bcb00d7d3d2322b47b689a24207b7b1e4a2fec6b5a03ce44358"
PREVIOUS_RECIPE = "f67d816b0c15d2eb25034645c13ec8ef2192aaf4d0afd5bd7242ea42a184d7eb"
# rule_test.py's worker admission gate is scheduling-only (no trade, input or cost change): the B355 recipe keeps
# its identity. B360: only scheduling changed. Other pinned code changes still give a new identity.
PAUSE_EXECUTION = "651e9410d303068a01ad66b39c383c28723d052bb07d44499b1200edf63d8078"  # cooperative replay interruption
B360_EXECUTION = "ef9f2b705ffc1e71939e346909262dd8b5675eeee96a11b0eed4f42e681ea959"
B355_RECIPE = "4a60b59d4b8cb96b799bf617a9a88977ca02f7ef893d3c9bce7d8c60c20aa931"
# B382's coin progress changes the exact execution digest, while the entry recipe and pair cache keep their identity.
B382_EXECUTION = "9143102a55e1d109daa2365428c3233fe097ba34f14ff6be0f470942626b9666"
INSTALLED_RECIPE = "3e22f026b18fb6cf605fad393c3eba6603521ce91a9052b82faa885db178d584"
FILTERABLE = tuple(rt.assist.FEATURES[:len(rt.assist.FEATURES) - len(rt.assist.EXTRA)])
FOCUS_LOOKBACKS = {"breakout": ("range_bars", "volume_lookback"),
                   "accel": ("accel_bars", "baseline_bars"), "ema5": ("fast", "slow")}
PAPER_BLOCK = ("B179 has no frozen B135 entry action or matching fixed Demo control. "
               "Keep the baseline. No Demo candidate was submitted.")


class BudgetExceeded(Exception):
    pass


# kept outside the hashed execution slice (unit_path .. check_plan), so the recipe code and every id stay
UNCOVERED = "archive does not cover the planned warm-up and label window"   # partition()'s refusal, after the coin


def possible(item):
    """Scanner_analyst.accel_signal scores with (vol - min) / (3.0 - min): accel min_vol_ratio 3.0 or more divides
    by zero (or flips the score), so no proposal, neighbour or pending screen carries it. Live and Demo keep 1.5."""
    candidate = item.get("candidate") or {}
    return not (item.get("strategy") == "accel" and candidate.get("min_vol_ratio", 0) >= 3.0)


def uncovered(root, coin, spans, warm):
    """Why the coin's 1m archive cannot hold the spans' warm-up and label window, else None. Listing dates and
    file names only; partition()'s complete() still checks every candle (a gap inside a month is caught there)."""
    folder = Path(root) / "data" / "klines"
    lo, end = spans[0][0] - warm, spans[-1][2]
    on, off = tm.bc.window(folder, coin)
    if on > lo:
        return f"listed {holdout._day(on)}, after the warm-up start {holdout._day(lo)}"
    if off < end:
        return f"delisted {holdout._day(off)}, before the label end {holdout._day(end)}"
    have = {start for start, _ in tm.bc.files(folder, coin, "1m")}
    first, last = (holdout._index(holdout._day(ms)[:7]) for ms in (lo, end - 1))
    missing = [holdout._month(m) for m in range(first, last + 1) if holdout._ms(holdout._month(m)) not in have]
    return f"no 1m archive for {', '.join(missing)}" if missing else None


def marker(unit):
    """Where a unit's "left out" record lives (beside units/, so no unit reader sees it)."""
    return Path(unit).parent.parent / "uncovered" / Path(unit).name


def covered_partition(root, coin, window, plan, cal, check):
    """Partition() for the proposals whose coin-window the candles cover; ({id: reason} for the rest, saved as
    markers so no later screen or desktop loads it again). A missing candle is never evaluated: complete() decides."""
    funding = outcomes.xi.funding(root / "data", coin)
    units = {p["id"]: unit_path(root, coin, window, p, plan["data"], funding) for p in plan["proposals"]}
    gone = {pid: read(marker(u))["reason"] for pid, u in units.items() if read(marker(u)).get("reason")}

    def rest():
        return {**plan, "proposals": [p for p in plan["proposals"] if p["id"] not in gone]}

    try:
        got, saved, made = partition(root, coin, window, rest(), cal, check)
    except ValueError as error:
        if str(error) != f"{coin} {UNCOVERED}":
            raise
        for pid, unit in units.items():
            have = read(unit)
            if pid not in gone and not ("control" in have and "candidate" in have):
                marker(unit).parent.mkdir(parents=True, exist_ok=True)
                atomic_write(marker(unit), json.dumps({"reason": str(error)}))
                gone[pid] = str(error)
        got, saved, made = partition(root, coin, window, rest(), cal, check)   # only saved units: no candle read
    return got, saved, made, gone


def read(path):
    try:
        value = path.read_text(encoding="utf-8")
        got = json.loads(value)
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def state(train):
    """Keep archived results and their phase. Old paper-publishing state is a different schema."""
    data = read(train / STATUS)
    return data if data.get("schema") == 2 else {"schema": 2, "studies": [], "counts": {}, "last_screen": 0}


def code_fingerprint(root=ROOT):
    """Pin the execution code and inputs used by Training and Demo."""
    from tools.frozen_round import code_root   # a frozen job pins the code it runs

    root = code_root(root)
    source = real_file(root / "tools" / "entry_search.py").read_text(encoding="utf-8")
    execution = source[source.index("\ndef unit_path("):source.index("\ndef check_plan(")]
    code = manifest.digest([replay.fingerprint(root, CODE), execution, COVER, FILTERABLE])
    reviewed = {PREVIOUS_EXECUTION: PREVIOUS_RECIPE, B360_EXECUTION: B355_RECIPE,
                PAUSE_EXECUTION: B355_RECIPE, B382_EXECUTION: INSTALLED_RECIPE}
    return reviewed.get(code, code)


def recipe():
    """A fixed research exit and immutable input recipe shared by control and candidate."""
    defaults = config.DEFAULTS
    requested = {**defaults, "exit_rule": {**defaults.get("exit_rule", {}), "live": RULE}}
    risk = config.apply_env(requested, "live")["risk"]
    return {"rule": RULE, "risk": risk, "code": code_fingerprint(), "fixed_cost_bps": outcomes.COST,
            "flat_funding_bps_8h": outcomes.FUNDING, "score_cuts": list(CUTS),
            "study_weeks": evidence.WEEKS}   # screened on a window that can fill the gate's weekly blocks


def market_recipe(base, *, root=ROOT):
    code = replay.fingerprint(Path(root), ("tools/market_hypotheses.py",))
    return {**base, "signal_code": code, "warm_ms": MARKET_WARM}


def snapshot(root):
    """Read the pinned whole-month sources and measured fill calibration by identity."""
    train = root / "logs" / "training"
    pin = manifest.newest(train)
    if pin is None:
        return None
    data = read(pin)
    name = data.get("table", "")
    receipt = data.get("tables", {}).get(name, {})
    if (not name.startswith("trades_") or not name.endswith(".csv.gz") or Path(name).name != name or
        not receipt.get("sha256") or not (train / name).is_file() or (train / name).stat().st_size != receipt.get("size")):
        return None
    ready = read(train / outcomes.STATUS)
    if not ready.get("window") or ready.get("left_out"):
        return None
    coins = data.get("data", {}).get("coins", {})
    safe = sorted(c for c in coins if re.fullmatch(r"[A-Z0-9]+USDT", c) and
                  not re.search(r"KEY|SECRET|TOKEN|API|SETTINGS", c))
    scope, index = outcomes.load_scope(root), outcomes.unit_index(train, ready)
    if index is not None:
        if scope is None or not index:
            return None
        markets = [c for c in scope["ranked"] if c in safe]
    else:
        markets = [c for c in PREFERRED if c in safe] + [c for c in safe if c not in PREFERRED]
    return {"manifest": pin.name, "version": receipt["sha256"],
            "calibration": manifest.digest(outcomes.fs.load(train)),
            "coins": {c: coins[c] for c in markets}}


def windows(root, data, markets, now_ms, through=0, *, first=False):
    """Select a contiguous open cohort of whole archives. All arms get the same maturity limit."""
    if not markets or any(c not in data["coins"] for c in markets):
        return []
    folder = root / "data" / "klines"
    available = []
    for coin in markets:
        lo, hi = data["coins"][coin]
        available.append({holdout._index(p.name[-11:-4]): p for _, p in tm.bc.files(folder, coin, "1m")
                          if re.fullmatch(rf"{coin}-1m-\d{{4}}-\d{{2}}\.zip", p.name)
                          and lo <= p.name[-11:-4] <= hi})
    common = set.intersection(*(set(xs) for xs in available))
    if not common:
        return []
    current = holdout._index(holdout._day(now_ms)[:7])
    common = {m for m in common if current - MONTHS <= m < current}
    if not common:
        return []
    # A decision must have a complete tail.
    archive_end = min(now_ms, holdout._ms(holdout._month(max(common) + 1)))
    eligible = []
    for month in sorted(common):
        lo, hi = (holdout._ms(holdout._month(m)) for m in (month, month + 1))
        start, stop = max(lo, through), min(hi, archive_end - tm.TAIL)
        if stop - start >= 7 * evidence.DAY_MS:
            eligible.append([start, stop, min(archive_end, stop + tm.TAIL)])
    if not eligible:
        return []
    groups = [[eligible[0]]]
    for window in eligible[1:]:
        if groups[-1][-1][1] == window[0]:
            groups[-1].append(window)
        else:
            groups.append([window])
    if first:
        return groups[0][:LATER_MONTHS]
    return enough(groups)


def covering(root, data, now_ms):
    """(markets, windows): the window of the preferred four, then every other coin whose candle archives cover
    that same window. Skip markets with later listings or gaps rather than shortening the window."""
    coins = list(data["coins"])
    anchor = [c for c in coins if c in PREFERRED] or coins[:1]
    spans = windows(root, data, anchor, now_ms)
    if not spans:
        return anchor, spans
    more = [c for c in coins if c not in anchor and windows(root, data, [*anchor, c], now_ms) == spans]
    return [*anchor, *more][:ALL_MARKETS], spans


def enough(groups):
    """The newest whole months whose decisions span evidence.WEEKS weekly blocks (the gate in entry_study.compare),
    from the newest contiguous group that has them; a group after a missing month can be too short, so an
    older group is used. None can: the newest group, as before (its screen stays "insufficient")."""
    need = evidence.WEEKS * evidence.WEEK_MS

    def newest(group):
        take = []
        for w in reversed(group[-STUDY_MONTHS:]):
            take.insert(0, w)
            if sum(stop - start for start, stop, _ in take) >= need:
                break
        return take

    for group in reversed(groups):
        span = newest(group)
        if sum(stop - start for start, stop, _ in span) >= need:
            return span
    return newest(groups[-1])


def parents(train):
    return read(train / "evolve.json").get("population") or []


def parent_for(population, family):
    """Keep a scored B131 recipe only when its filters can be calculated faithfully in both arms."""
    for p in population:
        if (p.get("strategy") != family or (p.get("score") or {}).get("fitness") is None
            or p.get("situation") != "all markets" or p.get("coins") != "all coins"):
            continue
        filters = p.get("filters") or []
        if all(len(f) == 3 and f[0] in FILTERABLE and f[1] in ("top", "bottom") for f in filters):
            return {"id": p.get("id"), "filters": filters, "source": "scored B131 parent"}
    return {"id": None, "filters": [], "source": "standard family control, no compatible scored B131 parent"}


def proposal(family, count, population, base, *, editable=None):
    from tools import entry_signals

    current = entry_signals.defaults(family, analyst=config.DEFAULTS["analyst"])
    choices = [(name, value) for name, grid in entry_signals.GRID[family].items()
               if editable is None or name in editable
               for value in sorted(grid, key=lambda x: (abs(x - current[name]), x)) if value != current[name]
               and possible({"strategy": family, "candidate": {name: value}})]
    if count >= len(choices):
        return None
    changed, value = choices[count]
    parent = parent_for(population, family)
    identity = {"strategy": family, "control": current, "candidate": {**current, changed: value},
                "changed": changed, "parent": parent, "recipe": base}
    return {**identity, "id": manifest.digest(identity)[:20]}


def market_proposal(base, tested):
    from tools import entry_signals, market_hypotheses as market

    # One new public hypothesis per ordinary B135 screen. Test one base from each family first.
    order = sorted(market.pairs(), key=lambda p: market.GRID[p[0]]["variants"].index(p[1]))
    for family, variant in order:
        spec = market.GRID[family]
        control = spec["baseline"]
        # Snapback has no faithful replay. Use the fixed EMA5 entry reference with the shared exit.
        if control == "mean_reversion":
            control = "ema5"
        reference = entry_signals.defaults(control, analyst=config.DEFAULTS["analyst"])
        if variant != "base" and "base" in spec["variants"]:
            # Each ablation uses the source family's unfiltered entries as its immediate control.
            reference = {"hypothesis": family, "variant": "base"}
        identity = {"strategy": control, "recipe": market_recipe(base), "parent": {"id": None, "filters": []},
                    "control": reference,
                    "candidate": {"hypothesis": family, "variant": variant},
                    "market_source": spec["urls"], "changed": "entry recipe"}
        item = {**identity, "id": manifest.digest(identity)[:20]}
        if item["id"] not in tested:
            return item
    return None


def focus_reason(focus):
    """Validate the scheduler's request for the fixed Training reference."""
    from tools import entry_signals

    if (not isinstance(focus, dict) or focus.get("action") != "research"
            or not isinstance(focus.get("event_id"), str) or not focus["event_id"].strip()):
        return "a durable research event is required"
    family = focus.get("family")
    if not isinstance(family, str):
        return "the family has no fixed Training control"
    if family not in rt.STRATEGIES:
        return entry_signals.BLOCKED.get(family, "the family has no fixed Training control")
    if not isinstance(focus.get("evidence"), dict) or focus["evidence"].get("baseline") != "b135_fixed":
        return "the fixed B135 Training baseline is not declared"
    if family not in FOCUS_LOOKBACKS:
        return "there is no B135 parameter to vary without changing a threshold"
    return None


def focus_served(train, event_id):
    """A completed screen is durable independently of B170's bounded job history."""
    return any(s.get("focus", {}).get("event_id") == event_id for s in state(train)["studies"])


def _data_identity(data):
    return {k: v for k, v in data.items() if k != "manifest"}


def _screen_id(plan):
    return manifest.digest([_data_identity(plan["data"]), plan["markets"], plan["windows"], plan["cap"],
                            [p["id"] for p in plan["proposals"]], (plan.get("focus") or {}).get("event_id")])


def _next_screen(stored):
    last = stored.get("last_screen_started_s", stored["last_screen"])
    return last + SCREEN_INTERVAL if last else None


def _matches_inputs(plan, data, base):
    return _data_identity(plan["data"]) == _data_identity(data) and all(
        item["recipe"] == (market_recipe(base) if "market_source" in item else base) for item in plan["proposals"])


def plan_status(root, now, *, focus=None, include_market=False, declare=False):
    """Return one bounded plan, or a wait reason and the next known clock gate. declare=True (the scheduler's look)
    saves the next B263 batch before its first screen; otherwise the look writes nothing."""
    from tools import entry_signals, entry_study

    def status(reason, plan=None, next_s=None):
        return {"plan": plan, "reason": reason, "next_s": next_s}

    root = Path(root)
    data = snapshot(root)
    if data is None:
        return status("WAIT: no complete pinned B135 source snapshot")
    train = root / "logs" / "training"
    stored = state(train)
    base = recipe()
    now_ms = int(now * 1000)
    waiting_later = []
    for prior in stored["studies"]:
        item = prior["proposal"]
        expected = market_recipe(base) if "market_source" in item else base
        if prior["status"] != "awaiting later evidence" or item["recipe"] != expected:
            continue
        earliest = entry_study.later_start(prior["frozen_ms"])
        forward = windows(root, data, prior["markets"], now_ms, earliest, first=True)
        if forward and forward[-1][1] > prior.get("later_through", 0):
            return status("mature frozen B135 comparison", {
                "phase": "later", "data": data, "markets": prior["markets"], "windows": forward,
                "proposals": [prior["proposal"]], "frozen_ms": prior["frozen_ms"], "cap": prior["cap"],
                **({"focus": prior["focus"]} if "focus" in prior else {})})
        waiting_later.append(earliest)
    tested = {s["proposal"]["id"] for s in stored["studies"]}
    if focus is not None:
        if reason := focus_reason(focus):
            return status(f"WAIT: {reason}")
        if any(s.get("focus", {}).get("event_id") == focus["event_id"] for s in stored["studies"]):
            return status("WAIT: this research event was already screened")
    pending = stored.get("screen_pending")
    if (pending and _matches_inputs(pending, data, base) and tested.isdisjoint(p["id"] for p in pending["proposals"])
            and all(map(possible, pending["proposals"]))):   # a screen with accel min_vol_ratio 3.0 is dropped
        pending_focus = pending.get("focus")
        if pending_focus is None or (focus and pending_focus["event_id"] == focus["event_id"]):
            return status("resume bounded B135 screen", pending)
    next_s = _next_screen(stored)
    if next_s is not None and now < next_s:
        return status("WAIT: five-minute B135 screen budget", next_s=next_s)
    markets, spans = covering(root, data, now_ms)
    if not spans:
        return status("WAIT: no common mature B135 candle window")
    counts = stored["counts"]
    proposals = []
    if focus is not None:
        family = focus["family"]
        count = 0
        p = proposal(family, count, [], base, editable=FOCUS_LOOKBACKS[family])
        while p is not None and p["id"] in tested:
            count += 1
            p = proposal(family, count, [], base, editable=FOCUS_LOOKBACKS[family])
        if p is not None:
            proposals.append(p)
    else:   # the declared batch's untested recipes; when it is done, the next generation
        from tools import research_batches

        supported = [name for name in entry_signals.GRID if name in rt.STRATEGIES]
        order = sorted(supported, key=lambda name: counts.get(name, 0))
        proposals = research_batches.select(train, stored["studies"], order, parents(train), data, markets, spans, base,
                                            limit=PARENTS, declare=declare, now=now)
    if include_market and focus is None and (market_item := market_proposal(base, tested)) is not None:
        proposals = [market_item, *proposals[:PARENTS - 1]]
    if not proposals:
        if waiting_later:
            return status("WAIT: only frozen comparisons awaiting new mature candles",
                          next_s=min((t / 1000 for t in waiting_later if t > now_ms), default=None))
        return status("WAIT: the approved B135 proposals for this code are exhausted")
    # the longest warm-up any recipe here reads; a coin its archive cannot hold is left out, named with its reason
    warm = max(p["recipe"].get("warm_ms", tm.WARM) for p in proposals)
    left_out = [[coin, why] for coin in markets if (why := uncovered(root, coin, spans, warm))]
    markets = [coin for coin in markets if coin not in {c for c, _ in left_out}]
    if not markets:
        return status("WAIT: no coin's archive covers the B135 window and its warm-up")
    cap, _ = executable.live_max_positions(root)
    plan = {"phase": "screening", "data": data, "markets": markets, "windows": spans, "proposals": proposals, "cap": cap,
            **({"focus": focus} if focus is not None else {}), **({"left_out": left_out} if left_out else {})}
    return status("new bounded B135 screen", {**plan, "screen_id": _screen_id(plan)})


def plan_inputs(root, now, rounds=(), *, focus=None, include_market=False):
    """Keep the original scheduler entry point. New screens require a novel proposal and the screening budget."""
    return plan_status(root, now, focus=focus, include_market=include_market)["plan"]


def unit_path(root, coin, window, item, data, funding, engine=None):
    """Keep the original store's keys and data read-only. B135 gives its own research rows their exact recipe identity."""
    lo, stop, end = window
    folder = root / "data" / "klines"
    before = lo - item["recipe"].get("warm_ms", tm.WARM)
    sig = []
    intervals = [("1m", before - tm.bc.MONTH_MS)]
    if item["recipe"]["risk"].get("sr_swing"):
        intervals.extend((("4h", 0), ("1d", 0)))
    for interval, floor in intervals:
        sig.append(replay._sig(tm.bc.files(folder, coin, interval), floor, end))
    key = manifest.digest([coin, window, item["id"], data["calibration"], sig, tm.bc.window(folder, coin),
                           replay.funding_sig(funding, before, end), engine or rt.engine()])
    return root / "logs" / "training" / HOME / "units" / f"{key}.json"


def study_signals(c1, c5, coin, window, item, params, check, *, cut):
    from tools import entry_signals

    lo, stop, _ = window
    if "market_source" in item and "hypothesis" in params:
        from tools import market_hypotheses

        signals = market_hypotheses.signals(c1, params["hypothesis"], params["variant"], check=check)
        bar_starts = [b["ts"] for b in c5]
        for signal in signals:
            decision = c1[signal["i"]]["ts"] + tm.M1
            signal.update(strategy=item["strategy"], c5_end=bisect_right(bar_starts, decision - tm.bt.M5))
        return signals
    return entry_signals.signals(c1, c5, item["strategy"], params, cut, item["recipe"]["fixed_cost_bps"], coin, lo, stop)


def rows_for(c1, c5, coin, window, item, params, funding, costs, cal, far, check):
    lo, stop, end = window
    base = item["recipe"]
    fixed_cost = base["fixed_cost_bps"]
    market_study = "market_source" in item
    signals = study_signals(c1, c5, coin, window, item, params, check, cut=min(CUTS))
    filters = item["parent"]["filters"]
    out = []
    for i, sg in enumerate(signals):
        if i % 64 == 0:
            check()
        candle = sg["i"]
        moment = c1[candle]["ts"] + tm.M1
        if not lo <= moment < stop:
            continue
        if market_study:
            # Entry-only comparison: both sides use atr_1u, even when the reference is an EMA cross.
            # Equal priority handles collisions deterministically without making up new model scores.
            if "hypothesis" not in params and sg["raw"] - fixed_cost * 0.01 < CUTS[0]:
                continue
            sg = {k: v for k, v in sg.items() if k != "exit_i"}
            score, known, passes = 0.0, True, True
        else:
            features = rt.assist.features(c1[max(0, candle - rt.assist.HISTORY + 1):candle + 1], sg["action"], sg["raw"])
            if features is None:
                continue
            values = [features[FILTERABLE.index(col)] for col, _, _ in filters]
            known = all(math.isfinite(x) for x in values)
            passes = known and all(x < f[2] if f[1] == "top" else x > f[2] for f, x in zip(filters, values))
            score = sg["raw"] - fixed_cost * 0.01
        row = {"score": score, "known": known, "traded": None}
        if market_study:
            prior = c1[max(0, candle - 60):candle + 1]
            row.update(side=sg["action"].lower(), decision_ms=moment,
                       regime="rising" if prior[-1]["c"] > prior[0]["c"] else "flat or falling")
        if passes:
            trade, _ = tm.replay_signal(c1, c5, sg, {"risk": base["risk"]}, fixed_cost,
                                        base["flat_funding_bps_8h"], far, funding)
            if trade["reason"] not in outcomes.UNFINISHED and moment <= trade["exit_ts"] < end:
                sim = outcomes.fs.costs_of(cal, coin, costs.at(candle), 1 if trade["side"] == "long" else -1,
                                           trade["net_bps"], fixed_cost, stop=trade["reason"] in replay.STOPS)
                if sim.get("skip_reason"):
                    continue
                row["traded"] = [moment, trade["exit_ts"], coin, row["score"], sim["net_sim_bps"]]
            else:
                row["unresolved"] = True
        out.append(row)
    return out


def complete(candles, start, end):
    """A missing candle cannot invent an entry, hide a stop, or substitute an exit."""
    return (len(candles) == (end - start) // tm.M1 and bool(candles)
            and all(b["ts"] == start + i * tm.M1 and str(b.get("confirm", "1")) == "1"
                    for i, b in enumerate(candles)))


def partition(root, coin, window, plan, cal, check):
    """Reuse exact B135 research partitions. Missing pairs share the same candle read."""
    funding = outcomes.xi.funding(root / "data", coin)
    loaded, todo = {}, []
    for item in plan["proposals"]:
        dst = unit_path(root, coin, window, item, plan["data"], funding)
        got = read(dst)
        if "control" in got and "candidate" in got:
            loaded[item["id"]] = got
        else:
            todo.append((item, dst))
    for warm in sorted({item["recipe"].get("warm_ms", tm.WARM) for item, _ in todo}):
        lo, _, end = window
        folder = root / "data" / "klines"
        c1 = tm.bc.load(folder, coin, "1m", lo - warm, end)
        if not complete(c1, lo - warm, end):
            raise ValueError(f"{coin} archive does not cover the planned warm-up and label window")
        c5 = tm.bt.to_5m(c1)
        costs = outcomes.fs.Costs(cal, coin, c1)
        far = tm.far_levels(folder, coin) if any(v["recipe"]["risk"].get("sr_swing") for v, _ in todo) else None
        for item, dst in todo:
            if item["recipe"].get("warm_ms", tm.WARM) != warm:
                continue
            check()
            got = {side: rows_for(c1, c5, coin, window, item, item[side], funding, costs, cal, far, check)
                   for side in ("control", "candidate")}
            dst.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(dst, json.dumps(got, allow_nan=False))
            loaded[item["id"]] = got
    return loaded, len(loaded) - len(todo), len(todo)


def judge(rows, window, cap, phase):
    from tools import entry_study

    lo, end = window[0][0], window[-1][2] - 1
    out = {}
    for cut in CUTS:
        eligible = {side: [r for r in outcomes if r["score"] >= cut] for side, outcomes in rows.items()}
        coverage = {side: {"signals": len(rr), "known": sum(r["known"] for r in rr),
                           "unresolved": sum(r.get("unresolved", False) for r in rr)} for side, rr in eligible.items()}
        selected = {side: [r["traded"] for r in rr if r["traded"] is not None] for side, rr in eligible.items()}
        report = entry_study.compare(selected["control"], selected["candidate"], lo, end, cap, status_kind=phase,
                                     decision_end_ms=window[-1][1] - 1)
        if any(c["known"] < COVER * c["signals"] or c["unresolved"] for c in coverage.values()):
            report["status"] = "insufficient coverage"
        out[f"{cut:.2f}"] = {**report, "coverage": coverage}
    return out


def judge_market(rows, window, cap, phase):
    from tools import entry_study

    start, stop, end = window[0][0], window[-1][1] - 1, window[-1][2] - 1
    labels = {side: [r["traded"] for r in rr if r["traded"] is not None] for side, rr in rows.items()}
    result = entry_study.compare(labels["control"], labels["candidate"], start, end, cap, status_kind=phase,
                                 decision_end_ms=stop)
    for arm, rr in rows.items():
        proposed, taken = entry_study._arm(labels[arm], start, stop, end, cap)
        stats = result[arm]
        stats["eligible_signals"] = len(rr)
        stats["mature_labels"] = len(proposed)
        stats["net_bps_per_eligible_signal"] = stats["total_bps"] / len(rr) if rr else None
        stats["coverage_by_side_and_regime"] = coverage = {}
        for r in rr:
            key = f"{r['side']} / {r['regime']}"
            group = coverage.setdefault(key, {"signals": 0, "trades": 0, "net_bps": 0.0})
            group["signals"] += 1
            if r["traded"] is not None:
                decision, _, coin, *_ = r["traded"]
                if (decision, coin) in taken:
                    group["trades"] += 1
                    group["net_bps"] += taken[(decision, coin)]
        if stats["mature_labels"] != stats["eligible_signals"]:
            result.update(status="insufficient coverage", reason="unfinished trades within the declared outcome window")
    result["reference_availability"] = {
        "no_trade": "included", "fixed_control": "included with same ATR exit and costs",
        "snapback": "no parity-proven paired signal replay", "lightgbm": "no matching frozen scores for these entries",
        "xgboost": "no matching frozen scores for these entries", "crowd": "no matching fixed offline crowd decisions",
    }
    return result


def market_evidence(item, comparison, plan, frozen):
    from tools import bootstrap

    start, stop = comparison["start_ms"], comparison["decision_end_ms"]
    later = plan["phase"] == "later"
    lines = []
    for control, field in (("fixed entry", "delta_bps"), ("no trade", "candidate_bps")):
        blocks = comparison["weekly"]
        test = None
        if comparison["matched"]["vs_control_weekly_range_bps"] is not None and comparison["status"] != "insufficient coverage":
            test = bootstrap.chance([row["start_ms"] for row in blocks], [row[field] for row in blocks],
                                    drawdown=False, block_days=7)
        lines.append(evidence.line("B187 paired entry", item["id"], test, code_hash=item["recipe"]["signal_code"],
                                   freeze_time=frozen, data_window=[start, stop], post_freeze=later,
                                   cost_column="sim", manifest_id=plan["data"]["version"], compared_to=control,
                                   arm_trades=([comparison[arm]["trades"] for arm in ("candidate", "control")]
                                               if control == "fixed entry" else None)))
    return lines


def advances(report):
    candidate = report["candidate"]
    halves = (candidate["first_half_mean_bps"], candidate["second_half_mean_bps"])
    return (report["status"] not in ("insufficient coverage", "rejected") and
            min(candidate["trades"], report["control"]["trades"]) >= 100
            and all(bps is not None and bps > 0 for bps in halves))


def check_plan(plan, stored):
    from tools import entry_study

    phase = plan["phase"]
    if (phase not in ("screening", "later") or not 1 <= len(plan["proposals"]) * 2 <= REPLAYS
        or not 1 <= len(plan["markets"]) <= ALL_MARKETS or not 1 <= len(plan["windows"]) <= STUDY_MONTHS):
        raise ValueError("the B135 plan exceeds the bounded study")
    focus = plan.get("focus")
    if focus is not None:
        item = plan["proposals"][0]
        if (focus_reason(focus) or len(plan["proposals"]) != 1 or item["strategy"] != focus["family"]
                or item["parent"]["id"] is not None or item["parent"]["filters"]
                or item["changed"] not in FOCUS_LOOKBACKS[focus["family"]]
                or {**item["candidate"], item["changed"]: item["control"][item["changed"]]} != item["control"]):
            raise ValueError("the B135 focus needs one fixed-control lookback comparison")
    if phase == "later":
        frozen = plan["frozen_ms"]
        if plan["windows"][0][0] < entry_study.later_start(frozen):
            raise ValueError("the B135 later window precedes the freeze embargo")
        known = any(p["status"] == "awaiting later evidence" and p["frozen_ms"] == frozen and
                    p["markets"] == plan["markets"] and p["cap"] == plan["cap"] and
                    p.get("focus") == focus and
                    [p["proposal"]] == plan["proposals"] for p in stored["studies"])
        if not known:
            raise ValueError("the B135 later plan does not match a frozen screening receipt")


def comparison_rows(rows, windows):
    """Keep same-minute closes as unresolved evidence without changing the saved replay units."""
    start, stop = windows[0][0], windows[-1][1]
    comparable, unresolved = {}, {}
    for arm, records in rows.items():
        comparable[arm], unresolved[arm] = [], 0
        for row in records:
            trade = row["traded"]
            if (isinstance(trade, (list, tuple)) and len(trade) == 5
                    and type(trade[0]) is int and type(trade[1]) is int and start <= trade[0] == trade[1] < stop):
                row = {**row, "traded": None, "unresolved": True}
                unresolved[arm] += 1
            comparable[arm].append(row)
    return comparable, unresolved


def fixed_evidence(item, compared, plan, frozen):
    """Record both controls at each existing score cut on the cumulative many-tests list."""
    from tools import bootstrap

    for cut, comparison in compared.items():
        blocks = comparison["weekly"]
        for control, field in (("fixed entry", "delta_bps"), ("no trade", "candidate_bps")):
            test = None
            if comparison["matched"]["vs_control_weekly_range_bps"] is not None and comparison["status"] != "insufficient coverage":
                test = bootstrap.chance([row["start_ms"] for row in blocks], [row[field] for row in blocks],
                                        drawdown=False, block_days=7)
            yield evidence.line("B135 paired entry", item["id"], test, code_hash=item["recipe"]["code"],
                                freeze_time=frozen, data_window=[comparison["start_ms"], comparison["decision_end_ms"]],
                                post_freeze=plan["phase"] == "later", cost_column="sim", manifest_id=plan["data"]["version"],
                                compared_to=f"{control} at {cut}", family=item["strategy"],
                                arm_trades=([comparison[arm]["trades"] for arm in ("candidate", "control")]
                                            if control == "fixed entry" else None))


def _isolated_worker_attempt(root, plan, workers, built, now, seconds, reason):
    """The pairs the Worker_local computed itself in this screen, beside any desktop leases (proof of work)."""
    if not built and reason == "result computed":
        return
    from tools.worker_farm.controller import log_attempt

    tried = bool(workers.get("accepted") or workers.get("deferred") or workers.get("failures"))
    log_attempt(root, kind="entry_search", stage="entry_search", work=manifest.digest(plan), attempt=None,
                machine="worker_local", host=None, release=workers.get("release"), issued_s=now, ended_s=now + seconds,
                # a time-budget stop keeps the pairs it saved: the retry reuses them, so they count here, once
                outcome="accepted" if reason == "result computed" else "partial", reason=reason,
                accepted=built > 0, units=built, fallback=tried,
                desktop_accepted=len(workers.get("accepted") or ()), desktop_deferred=workers.get("deferred"),
                desktop_detail=workers.get("detail"))



_FULL_UNIT = re.compile(rf"{outcomes.HOME}/([A-Z0-9]+)/([A-Za-z0-9_]+)/(\d{{4}}-(?:0[1-9]|1[0-2]))_(\d+)_([a-f0-9]{{20}})\.csv\.gz")
_M1 = 60_000
_TUNING_HOME = Path("entry_search/round_tuning/sources")


def _tuning_catalogs(train, catalog_ids=None):
    """Use full units with an exact historical publication proof, even if its status was superseded."""
    found = defaultdict(dict)
    chosen = None if catalog_ids is None else set(catalog_ids)
    for path in sorted((train / outcomes.HOME).glob("published-*.json")):
        digest = path.stem.removeprefix("published-")
        if ((chosen is not None and digest not in chosen) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or path.stat().st_size > 8 * 1024**2):
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            continue
        body = json.loads(raw)
        pins = body.get("pins")
        if (not isinstance(pins, dict) or sorted(pins) != body.get("units")
                or not re.fullmatch(r"[a-f0-9]{64}", body.get("scope_id", ""))):
            continue
        for name, pin in pins.items():
            match = _FULL_UNIT.fullmatch(name)
            if (match is None or not isinstance(pin, list)
                    or len(pin) != 4 or any(type(n) is not int for n in pin[:3])
                    or not isinstance(pin[3], str) or not re.fullmatch(r"[a-f0-9]{64}", pin[3])):
                continue
            if chosen is not None or (train / name).is_file():
                # Full-history variants can repeat in multiple monthly catalogs.
                key = (int(match[4]), name, pin[3])
                found[match[1], match[2], match[3]].setdefault(key, (name, pin, digest))
    return found


def _tuning_ranges(klines, universes):
    """Use the producer's half-open decision intervals, including splits inside a month."""
    planned = {}
    for coin in {c for months in universes.values() for rank in months.values() for c in rank["coins"]}:
        planned[coin] = defaultdict(list)
        for lo, hi in outcomes.tm.year_spans(klines, coin, outcomes.bc.month_ms(outcomes.START)):
            for month, start, end in outcomes.rs.units(lo, hi):
                planned[coin][month].append([start, end])
    ranges = {}
    for phase, months in universes.items():
        ranges[phase] = {}
        for month, rank in months.items():
            for coin in rank["coins"]:
                spans = planned[coin][month]
                if (not spans or spans[0][0] != holdout._ms(month) or spans[-1][1] != outcomes._after(month)
                        or any(start >= end for start, end in spans)
                        or any(end != start for (_, end), (start, _) in zip(spans, spans[1:]))):
                    raise ValueError(f"{phase} lacks continuous planned outcomes for {coin} in {month}")
                ranges[phase][f"{coin}/{month}"] = spans
    return ranges


def _tuning_units(catalog, train, phase, coin, variant, month, spans):
    proof = catalog.get((coin, variant, month), {})
    if (sorted(start for start, _, _ in proof) != [start for start, _ in spans]
            or any(not (train / name).is_file() for name, _, _ in proof.values())):
        raise ValueError(f"{phase} needs one unambiguous published outcome for {coin} {variant} {month} per planned range")
    return proof.values()


def _tuning_windows(months, cutoff_ms, phases):
    covered = []
    for month in sorted(set(months)):
        lo = holdout._ms(month)
        hi = holdout._ms(holdout._month(holdout._index(month) + 1))
        if hi <= cutoff_ms:
            covered.append((lo, hi))
    recent = covered[-6:]
    if len(recent) < 6 or any(recent[i][1] != recent[i + 1][0] for i in (0, 2, *range(4, len(recent) - 1))):
        raise ValueError("entry tuning needs six closed months without a gap inside an evidence phase")
    return {phase: [recent[2 * i][0], recent[-1 if phase == "evaluation" else 2 * i + 1][1]]
            for i, phase in enumerate(phases)}


def _rank_period(month):
    lo = holdout._ms(month)
    previous = holdout._month(holdout._index(month) - 1)
    prior = holdout._ms(previous)
    return previous, prior, lo


def _rank_candidates(listing, prior, lo):
    for coin, (on, off) in sorted(listing.items()):
        days = (lo - max(prior, on)) // outcomes.bc.DAY_MS
        if days >= 1 and off > lo:
            yield coin, on, off, days


def _rank_months(lo, hi):
    first = holdout._index(holdout._day(lo)[:7])
    last = holdout._index(holdout._day(hi - 1)[:7])
    return (holdout._month(i) for i in range(first, last + 1))


def _archived_rank(klines, listing, month, *, read_daily=None, verify_archive=None, left_out=()):
    """Rank the markets listed at this month's open by the preceding month's closed quote volume. left_out: coins the
    source has no whole file of; the next coin takes their place."""
    from engine.learning.learning_round import TOP_COINS

    previous, prior, lo = _rank_period(month)
    day = outcomes.bc.DAY_MS
    ranking = []
    for coin, on, off, days in _rank_candidates(listing, prior, lo):
        if coin in left_out:
            continue
        if read_daily is not None:
            start = lo - days * day
            daily = {stamp: read_daily(coin, stamp)[3] for stamp in range(start, lo, day)}
        else:
            path = klines / coin / "1d" / f"{coin}-1d-{previous}.zip"
            digest = verify_archive(coin, "1d", previous, on, off) if verify_archive is not None else None
            try:
                raw = path.read_bytes()
                if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("the verified archive changed before ranking")
                with zipfile.ZipFile(io.BytesIO(raw)) as archive, archive.open(archive.namelist()[0]) as stream:
                    daily = {}
                    for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8")):
                        if not row or not row[0].isdigit():
                            continue
                        ts = int(row[0])
                        ts = ts // 1000 if ts > 10**14 else ts
                        if max(on, prior) <= ts < lo:
                            volume = float(row[7])
                            if ts in daily or ts % day or not math.isfinite(volume) or volume < 0:
                                raise ValueError("invalid daily volume")
                            daily[ts] = volume
            except (OSError, ValueError, IndexError, zipfile.BadZipFile) as exc:
                raise ValueError(f"missing or invalid historical rank evidence for {coin} in {previous}") from exc
        if len(daily) != days:
            raise ValueError(f"incomplete historical rank evidence for {coin} in {previous}")
        values = sorted(daily.items())
        volume = sum(value for _, value in values)
        if not math.isfinite(volume):
            raise ValueError(f"nonfinite historical rank volume for {coin} in {previous}")
        ranking.append([coin, volume, manifest.digest(values)])
    coins = [coin for coin, volume, _ in sorted(ranking, key=lambda row: (-row[1], row[0]))[:TOP_COINS] if volume > 0]
    if not coins:
        raise ValueError(f"no historical universe for {month}")
    return {"coins": coins, "rank_evidence": manifest.digest(ranking), "listing": {coin: listing[coin] for coin in coins}}


def _valid_listing(listing):
    return isinstance(listing, dict) and all(
        isinstance(span, list) and len(span) == 2 and all(type(ms) is int for ms in span) and 0 <= span[0] < span[1]
        for span in listing.values())


def _rank_listing(listing, compass):
    if compass:
        from engine.market import cmom_daily

        listing = cmom_daily.listing_spans(listing, allow_unsupported=True)
    if not listing or not outcomes._coin_names(list(listing)) or not _valid_listing(listing):
        raise ValueError("entry tuning needs valid historical listing evidence")
    return listing


def _ranked_months(klines, windows, *, verify_archive=None, listing=None, compass=False, left_out=None):
    """left_out: {month: {coin: why}}, as compass_cohort found and froze it; each month names its own."""
    from_disk = listing is None
    listing = _rank_listing(outcomes.bc.listed(klines) if from_disk else listing, compass)
    if from_disk and compass:
        from engine.learning import compass_inputs

        pending = compass_inputs.pending_pins(klines, listing, max(hi for _, hi in windows.values()))
        listing = {coin: span for coin, span in listing.items() if coin not in pending}

    @lru_cache(maxsize=None)
    def rank(month):
        gone = (left_out or {}).get(month)
        got = _archived_rank(klines, listing, month, verify_archive=verify_archive, left_out=gone or ())
        return {**got, "left_out": dict(sorted(gone.items()))} if gone else got

    return {phase: {month: rank(month) for month in _rank_months(lo, hi)} for phase, (lo, hi) in windows.items()}


def _archive_months(klines):
    return {path.stem.rsplit("-1m-", 1)[1] for path in klines.glob("*/1m/*-1m-????-??.zip")
            if re.fullmatch(r"[A-Z0-9]+-1m-\d{4}-(0[1-9]|1[0-2])", path.stem)}


def _left_out(months):
    return {month: rank["left_out"] for month, rank in months.items() if "left_out" in rank}


def _round_cohort(klines, windows, *, verify_archive=None, listing=None, compass=False, left_out=None):
    ranked = _ranked_months(klines, windows, verify_archive=verify_archive, listing=listing, compass=compass, left_out=left_out)
    monthly = {month: rank for phase in ranked.values() for month, rank in phase.items()}
    return {"windows": windows, "months": monthly,
            "coins": sorted({coin for rank in monthly.values() for coin in rank["coins"]})}


def round_cohort(root, cutoff_ms):
    """Plan historical monthly cohorts before any outcome publication is created."""
    from engine.learning.strategy_tuning import PHASES

    klines = Path(root) / "data/klines"
    windows = _tuning_windows(_archive_months(klines), cutoff_ms, PHASES)
    return _round_cohort(klines, windows)


def _compass_archive_months(cohort):
    """Selected markets' monthly inputs, including decision warm-up and mature labels: (coin, file month, its listing,
    the month it is needed for)."""
    for phase, (lo, hi) in cohort["windows"].items():
        first = holdout._index(holdout._day(lo)[:7])
        last = holdout._index(holdout._day(hi - 1)[:7])
        for index in range(first, last + 1):
            month = holdout._month(index)
            for coin, (on, off) in cohort["months"][month]["listing"].items():
                # The producer publishes the ranked partition even when the phase falls after delisting.
                yield coin, month, on, off, month
                start = max(lo, holdout._ms(month), on)
                stop = min(hi, outcomes._after(month), off)
                if phase == "evaluation" and start < stop:
                    stop = min(off, hi + holdout.MARGIN)
                if start >= stop:
                    continue
                warm = max(on, start - MARKET_WARM)
                earliest = holdout._index(holdout._day(warm)[:7])
                latest = holdout._index(holdout._day(stop - 1)[:7])
                for i in range(earliest, latest + 1):
                    yield coin, holdout._month(i), on, off, month


class _TuningSource:
    def __init__(self, root, frozen, *, data_dir=None):
        self.root, self.frozen = root, frozen
        self.data = root / "data" if data_dir is None else Path(data_dir)
        self.train = root / "logs/training"
        self.windows, self.calibration = frozen["windows"], frozen["calibration"]
        for months in frozen["universes"].values():
            for rank in months.values():
                listing = rank.get("listing")
                if not _valid_listing(listing) or set(listing) != set(rank["coins"]):
                    raise ValueError("entry tuning needs valid frozen listing evidence")
        self.cost_model_id = manifest.digest([self.calibration, outcomes.COST, outcomes.FUNDING,
                                              manifest.sha256(Path(outcomes.fs.__file__))])
        # every round measures its costs anew: rounds are comparable when they price in the same way
        self.cost_rule_id = manifest.digest([outcomes.COST, outcomes.FUNDING, manifest.sha256(Path(outcomes.fs.__file__))])
        self.excluded = frozen["excluded"]
        self.units = frozen["units"]
        self.ranges = frozen.get("ranges", {})
        self.cmom = frozen.get("cmom", {})
        self.pins = {phase: manifest.digest([window, self.cost_model_id, self.excluded,
                                             frozen["universes"][phase], frozen["candles"][phase],
                                             [(name, pin[3]) for name, pin, _ in self.units[phase]],
                                             *([self.ranges[phase]] if self.ranges else []),
                                             *([self.cmom[phase]] if self.cmom else []),
                                             *([frozen["decision_inputs"]] if "decision_inputs" in frozen else [])])
                     for phase, window in self.windows.items()}
        self.exit_units = frozen.get("exit_units", {})
        self.exit_pins = {phase: manifest.digest([self.pins[phase], [(name, pin[3]) for name, pin, _ in paths]])
                          for phase, paths in self.exit_units.items()}
        self._partition_units = {}
        self._candle_phase, self._bars = None, {}

    def _listing(self, phase, coin, month):
        return self.frozen["universes"][phase].get(month, {}).get("listing", {}).get(coin, (0, 0))

    def includes(self, coin, decision_ms):
        for phase, (lo, hi) in self.windows.items():
            if lo <= decision_ms < hi:
                on, off = self._listing(phase, coin, holdout._day(decision_ms)[:7])
                return on <= decision_ms < off
        return False

    def _minutes(self, phase, coin, month):
        import numpy as np

        if phase != self._candle_phase:
            self._bars.clear()
            self._candle_phase = phase
        key = (coin, month)
        if key not in self._bars:
            prefix = f"{coin}/1m/{coin}-1m-{month}.zip"
            pins = self.frozen["candles"][phase]
            bars = []
            if prefix in pins:
                path = self.data / "klines" / prefix
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != pins[prefix]:
                    raise ValueError(f"tuning candle evidence changed for {coin} in {month}")
                blob = io.BytesIO(raw)
                blob.name = path.name
                bars = outcomes.bc.read_zip(blob)
            times = np.asarray([b["ts"] for b in bars], dtype=np.int64)
            lo, hi = holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 1))
            if np.any(times % _M1) or np.any(times[1:] <= times[:-1]) or np.any((times < lo) | (times >= hi)):
                print(f"  {coin} {month}: its minute file is not in order and is not used", flush=True)   # that month, never the round
                bars, times = [], times[:0]
            ranges = np.asarray([(b["h"] - b["l"]) / b["c"] * 1e4 if b["c"] > 0 else math.nan for b in bars])
            volumes = np.asarray([b["vol"] * b["c"] for b in bars])
            self._bars[key] = times, ranges, volumes
        return self._bars[key]

    def market_features(self, phase, coin, decision_ms):
        """The same 70 closed minutes and 60-minute base-volume calculation as the Demo signal."""
        from engine.learning import strategy_registry

        lo, hi = self.windows[phase]
        if not lo <= decision_ms < hi or decision_ms % _M1:
            return math.nan, math.nan
        on, off = self._listing(phase, coin, holdout._day(decision_ms)[:7])
        warm = outcomes.bt.WINDOW
        if not (on <= decision_ms - warm * _M1 and decision_ms < off):
            return math.nan, math.nan
        month = holdout._day(decision_ms - _M1)[:7]
        times, ranges, volumes = self._minutes(phase, coin, month)
        end = bisect_right(times, decision_ms - _M1)
        if end < warm:
            prior = holdout._month(holdout._index(month) - 1)
            previous = self._minutes(phase, coin, prior)
            tail = warm - end
            times, ranges, volumes = tuple(list(a[-tail:]) + list(b[:end])
                                            for a, b in zip(previous, (times, ranges, volumes)))
            end = len(times)
        if end < warm or times[end - warm] != decision_ms - warm * _M1 or times[end - 1] != decision_ms - _M1:
            return math.nan, math.nan
        return strategy_registry.average_features(ranges[end - 60:end], volumes[end - 60:end])

    def load(self, phase, strategies=None, *, exit_experiment=False, partition=None, coins=None):
        """Read an immutable outcome phase. Consumers purge on the recorded label end. coins: only their outcome files."""
        from engine.learning import compass_cmom, strategy_registry
        from engine.learning.strategy_tuning import Outcome

        lo, hi = self.windows[phase]
        picked = set(strategies) if strategies is not None else None
        if not exit_experiment and "cmom" not in self.excluded and (picked is None or "cmom" in picked):
            for row in compass_cmom.verified_rows(self.cmom.get(phase)):
                signal = row["signal"]
                if partition is not None and partition != (signal["symbol"], holdout._day(signal["decision_ms"])[:7]):
                    continue
                for exit_name, (end, net, reason) in row["labels"].items():
                    yield Outcome("cmom", exit_name, signal["symbol"], signal["decision_ms"], end, net,
                                  *row["liquidity"], reason, side=int(signal["side"]))
        offset = 5 + len(tm.bt.OUTCOME)
        paths = self.exit_units.get(phase, ()) if exit_experiment else self.units[phase]
        if partition is not None:
            key = phase, exit_experiment
            if key not in self._partition_units:
                # Index the frozen catalog only. Selected files still pass byte verification on every read.
                by_partition = defaultdict(list)
                for unit in paths:
                    _, coin, _, file = unit[0].split("/")
                    by_partition[coin, file[:7]].append(unit)
                self._partition_units[key] = by_partition
            paths = self._partition_units[key].get(partition, ())
        kept, features = None, {}   # one coin's features: its exits ask for the same decisions
        for name, pin, _ in paths:
            _, coin, variant, file = name.split("/")
            if coins is not None and coin not in coins:
                continue
            if coin != kept:
                kept, features = coin, {}
            month = file[:7]
            _, off = self._listing(phase, coin, month)
            if self.ranges:
                start = int(file.split("_")[1])
                end = dict(self.ranges[phase][f"{coin}/{month}"])[start]
            for r in outcomes._verified_unit_rows(self.train / name, pin):
                strategy, side, decision, fixed_net, reason = r[:5]
                if self.ranges and not start <= decision < end:
                    raise ValueError(f"outcome decision is outside the planned partition: {name}")
                if (not lo <= decision < hi or r[-1] >= off or strategy == "cmom" or strategy in self.excluded
                        or (picked is not None and strategy not in picked) or holdout._day(decision)[:7] != month):
                    continue
                if strategy in strategy_registry.NATIVE_EXITS:
                    if variant != strategy_registry.storage_exit(strategy_registry.NATIVE_EXIT):
                        continue
                    exit_name = strategy_registry.NATIVE_EXIT
                else:
                    exit_name = variant
                span = volume = math.nan
                if partition is None:
                    if decision not in features:
                        features[decision] = self.market_features(phase, coin, decision)
                    span, volume = features[decision]
                    if not (math.isfinite(span) and math.isfinite(volume)):
                        continue
                at = dict(zip(outcomes.fs.AT, r[offset:-1]))
                detail = getattr(r, "exit_evidence", None)
                if detail is not None and detail["exit_variant"] != variant:
                    raise ValueError("the outcome experiment was published under a different exit")
                priced = outcomes.fs.costs_of(self.calibration, coin, at, side, fixed_net, outcomes.COST,
                                              stop=reason in replay.STOPS, components=detail is not None)
                if priced.get("skip_reason"):
                    continue
                if detail is not None:
                    detail = {**detail, "costs_bps": {**priced["costs_bps"], "funding": detail["funding"]["bps"]},
                              "mfe_bps": r[6], "hold_min": r[offset - 1]}
                yield Outcome(strategy, exit_name, coin, decision, r[-1], priced["net_sim_bps"], span, volume, reason, detail, int(side))

    def cmom_signals(self, phase):
        from engine.learning import compass_cmom

        for row in compass_cmom.verified_rows(self.cmom.get(phase)):
            yield dict(row["signal"])

    def verify_cmom(self):
        from engine.learning import compass_cmom

        if self.cmom:
            klines = self.data / "klines"
            frozen = {month: rank for months in self.frozen["universes"].values() for month, rank in months.items()}
            universes = _ranked_months(klines, self.windows, compass=True, left_out=_left_out(frozen))
            ranks = compass_cmom.ranks(klines, self.windows, universes)
            admitted = {phase: {slot: proof for slot, proof in evidence["ranks"].items()
                                if proof.get("rule") == compass_cmom.RULE}
                        for phase, evidence in self.cmom.items()}
            if any(ranks[phase].get(slot) != proof for phase, slots in admitted.items() for slot, proof in slots.items()):
                raise ValueError("the frozen Compass CMOM weekly rank evidence changed")
            if universes != self.frozen["universes"]:
                raise ValueError("the frozen Compass CMOM monthly cohort or listing evidence changed")
            if compass_cmom.minute_pins(klines, self.windows, admitted) != {
                    phase: evidence["minute_pins"] for phase, evidence in self.cmom.items()}:
                raise ValueError("the frozen Compass CMOM minute archives changed")


def tuning_source(root, cutoff_ms, *, windows=None, pins=None, catalog_ids=None, exit_pins=None,
                  compass_cmom=False, compass_windows=False, decision_clock=False, check=lambda: None,
                  outcome_klines=None, data_dir=None, left_out=None):
    """Freeze historical outcome catalogs, rank evidence, closed candles and fixed simulated costs."""
    from engine.learning import exit_evidence, strategy_registry, strategy_tuning
    from engine.learning import compass_cmom as cmom_evidence

    root = Path(root)
    train = root / "logs" / "training"
    home = train / _TUNING_HOME
    data = root / "data" if data_dir is None else Path(data_dir)
    klines = data / "klines"
    outcome_klines = Path(outcome_klines) if outcome_klines is not None else klines
    if compass_windows:
        if windows is None:
            raise ValueError("Compass tuning requires preflighted windows")
        windows = strategy_tuning.validate_windows(windows, cutoff_ms)
    if pins is not None:
        windows = strategy_tuning.validate_windows(windows or {}, cutoff_ms)
        checkpoint = home / f"{manifest.digest([cutoff_ms, windows, pins])}.json"
        frozen = strategy_tuning.read(checkpoint)
        if frozen is None or frozen["windows"] != windows:
            raise ValueError("entry tuning phase pins do not match an original source checkpoint")
        if exit_pins:
            checkpoint = home / f"target-{manifest.digest([cutoff_ms, windows, pins, exit_pins])}.json"
            extra = strategy_tuning.read(checkpoint)
            if extra is None:
                raise ValueError("the target experiment has no original source checkpoint")
            frozen = {**frozen, "exit_units": extra}
        source = _TuningSource(root, frozen, data_dir=data)
        if source.pins != pins:
            raise ValueError("entry tuning phase pins do not match the stored source")
        if exit_pins is not None and source.exit_pins != exit_pins:
            raise ValueError("target experiment phase pins do not match the stored source")
        if not source.ranges and any(source.units.values()):
            # Before ranges were pinned, only month-open partitions were admitted.
            source.ranges = _tuning_ranges(outcome_klines, frozen["universes"])
            if any(len(spans) != 1 for phase in source.ranges.values() for spans in phase.values()):
                raise ValueError("the old source checkpoint does not pin every split outcome range")
        for phase_paths in (*source.units.values(), *source.exit_units.values()):
            for name, _, _ in phase_paths:
                if not (train / name).is_file():
                    raise ValueError(f"the frozen outcome partition is missing: {name}")
        if compass_cmom and not source.cmom:
            raise ValueError("the frozen Compass source has no CMOM rank receipts")
        if decision_clock and "decision_inputs" not in source.frozen:
            raise ValueError("the frozen Compass source has no decision clock inputs")
        source.verify_cmom()
        return source

    catalog = _tuning_catalogs(train, catalog_ids)
    if windows is None:
        windows = _tuning_windows((month for _, _, month in catalog), cutoff_ms, strategy_tuning.PHASES)
    windows = strategy_tuning.validate_windows(windows, cutoff_ms)
    variants = {strategy_registry.storage_exit(exit_name) for spec in strategy_registry.REGISTRY.values()
                for exit_name in spec.exits}
    units, candles, exit_units = {}, {}, {}
    universes = _ranked_months(klines, windows, compass=compass_windows or compass_cmom, left_out=left_out)
    ranges = _tuning_ranges(outcome_klines, universes)
    alternate = exit_evidence.ALTERNATE
    paired = compass_cmom or bool(exit_pins) or any((coin, alternate, month) in catalog for months in universes.values()
                                                  for month, rank in months.items() for coin in rank["coins"])
    for phase, months in universes.items():
        paths, extra, candles[phase] = [], [], {}
        for month, rank in months.items():
            for coin in rank["coins"]:
                spans = ranges[phase][f"{coin}/{month}"]
                for variant in sorted(variants):
                    paths.extend(_tuning_units(catalog, train, phase, coin, variant, month, spans))
                if paired:
                    extra.extend(_tuning_units(catalog, train, phase, coin, alternate, month, spans))
                for m in (holdout._month(holdout._index(month) - 1), month):
                    name = f"{coin}/1m/{coin}-1m-{m}.zip"
                    if name in candles[phase]:
                        continue
                    path = klines / name
                    if path.is_file():
                        candles[phase][name] = outcomes._exact_file(path)[3]
                    elif m == month:
                        raise ValueError(f"{phase} lacks closed-candle evidence for {coin} in {month}")
        units[phase] = sorted(paths)
        if paired:
            exit_units[phase] = sorted(extra)
    frozen = {"windows": windows, "universes": universes, "units": units, "candles": candles,
              "calibration": outcomes.fs.load(train), "ranges": ranges,
              "excluded": {"cmom": "legacy outcomes lack proof of the historical weekly rank universe"}}
    if compass_cmom:
        fresh = cmom_evidence.generate(root, windows, universes, frozen["calibration"], check=check, data_dir=data)
        frozen["cmom"] = fresh
        if any(row["labels"] for evidence in fresh.values() for row in evidence["trades"]):
            frozen["excluded"].pop("cmom")
        else:
            frozen["excluded"]["cmom"] = "no settled Compass trade with a verified weekly rank receipt"
    if decision_clock:
        from engine.decisions import strategy_selector
        from engine.learning import compass_replay

        target_recipes = strategy_selector.exit_recipes(
            {exit_evidence.CONTROL, exit_evidence.ALTERNATE, *strategy_registry.REGISTRY["ema"].exits})
        frozen["decision_inputs"] = compass_replay.freeze_inputs(root, universes, candles, cutoff_ms, target_recipes,
                                                               check=check, data_dir=data)
    source = _TuningSource(root, {**frozen, "exit_units": exit_units}, data_dir=data)
    if exit_pins is not None and source.exit_pins != exit_pins:
        raise ValueError("target experiment phase pins do not match the current source")
    source.verify_cmom()
    strategy_tuning.save(home / f"{manifest.digest([cutoff_ms, windows, source.pins])}.json", frozen)
    if source.exit_pins:
        identity = manifest.digest([cutoff_ms, windows, source.pins, source.exit_pins])
        strategy_tuning.save(home / f"target-{identity}.json", exit_units)
    return source


@lru_cache(maxsize=1)
def _tuning_code():
    from tools import bootstrap
    from engine.learning import compass_cmom, entry_study, experiment_memory, ledger, strategy_registry, strategy_tuning

    dependencies = (compass_cmom, strategy_registry, strategy_tuning, experiment_memory, evidence, entry_study, ledger, bootstrap,
                    executable, holdout, outcomes, outcomes.fs, outcomes.bc)
    return manifest.digest([replay.fingerprint(bot_of(__file__), CODE),
                            manifest.sha256(Path(__file__)),
                            *(manifest.sha256(Path(module.__file__)) for module in dependencies)])


def tune_round(root, round_id, cutoff_ms, *, cap, windows=None, source=None, **options):
    """Fit entry overlays on frozen replay results and report later performance under the existing costs."""
    from engine.learning import strategy_tuning

    root = Path(root)
    if source is None:
        if windows is not None:
            if not isinstance(windows, Mapping) or any(
                    not isinstance(span, (list, tuple)) or len(span) != 2 for span in windows.values()):
                raise ValueError("tuning windows require a pair of integer bounds per phase")
            windows = strategy_tuning.validate_windows(windows, cutoff_ms)
        if not isinstance(round_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", round_id):
            raise ValueError("tuning requires a durable round id")
        receipt = strategy_tuning.read(root / "logs/training/entry_search/round_tuning" / f"round-{round_id}.json")
        if receipt is not None:
            if windows is not None and windows != receipt["windows"]:
                raise ValueError("the round's tuning windows changed after freeze")
            source = tuning_source(root, cutoff_ms, windows=receipt["windows"], pins=receipt["pins"])
        else:
            source = tuning_source(root, cutoff_ms, windows=windows)
    return strategy_tuning.run(root / "logs" / "training", round_id, cutoff_ms, source=source, cap=cap,
                               code=_tuning_code(), **options)



def run(root, plan, now, *, clock=time.monotonic, desktop_only=False):
    """Run only under B170's existing dispatcher lease. Save one receipt per fixed study plan."""
    from tools import entry_signals

    root = Path(root)
    train = root / "logs" / "training"
    studies = state(train)
    check_plan(plan, studies)
    screening = plan["phase"] == "screening"
    if screening:
        tested = {s["proposal"]["id"] for s in studies["studies"]}
        ids = {p["id"] for p in plan["proposals"]}
        if ids <= tested or (plan.get("focus") and focus_served(train, plan["focus"]["event_id"])):
            return "done"
        if ids & tested:
            return "skipped"
        sid = _screen_id(plan)
        if plan.get("screen_id", sid) != sid:
            raise ValueError("the B135 screen identity does not match the plan")
    base, data = recipe(), snapshot(root)
    if data is None or not _matches_inputs(plan, data, base) or (not screening and data != plan["data"]):
        raise ValueError("the B135 plan changed before dispatch")
    if screening:
        pending = studies.get("screen_pending")
        if not pending or _screen_id(pending) != sid:
            ready = _next_screen(studies)
            if ready is not None and now < ready:
                return "skipped"
            studies.update(screen_pending=plan, last_screen_started_s=now)
            atomic_write(train / STATUS, json.dumps(studies, allow_nan=False))
    started = clock()

    def check():
        if clock() - started >= BUDGET_S:
            raise BudgetExceeded("time budget reached")

    worker_receipt = {"mode": "local", "detail": "no enabled worker profile"}
    if (root / "state" / "worker_farm.json").is_file():
        from tools.worker_farm.controller import warm_entry

        # desk leases start in the first half; one that still beats may finish until a minute before the budget
        worker_receipt = warm_entry(root, plan, seconds=BUDGET_S / 2, finish=BUDGET_S - 60, desktop_only=desktop_only)
    if desktop_only:
        from tools.worker_farm import entry_work

        if entry_work.plan_entry(root, plan):
            return "desktop capacity changed"   # Keep published pairs for the next poll; no local replay under pressure.
    results = {p["id"]: {"control": [], "candidate": []} for p in plan["proposals"]}
    cal = outcomes.fs.load(train)
    if manifest.digest(cal) != plan["data"]["calibration"]:   # a round may rewrite it while this runs beside
        raise ValueError("the B135 fill calibration changed before dispatch")
    reused, built = 0, 0
    gone = {p["id"]: [] for p in plan["proposals"]}   # per proposal, [coin, window start, reason] left out here
    try:
        for span in plan["windows"]:
            for coin in plan["markets"]:
                check()
                got, saved, made, why = covered_partition(root, coin, span, plan, cal, check)
                if why:   # in or out for every arm: a shorter warm-up's unit is not used when a longer one is missing
                    first = next(iter(why.values()))
                    for pid in gone:
                        gone[pid].append([coin, span[0], why.get(pid, f"left out with the screen's other arms: {first}")])
                    print(f"B135 left out {coin} from {holdout._day(span[0])} for every arm: {first}", flush=True)
                    got = {}
                reused += saved
                built += made
                for pid, arms in got.items():
                    for side, rows in arms.items():
                        results[pid][side].extend(rows)
    except BudgetExceeded:
        print(f"B135 reached its time budget. Saved {built} paired units, reused {reused}. Eligible retry resumes.", flush=True)
        _isolated_worker_attempt(root, plan, worker_receipt, built, now, BUDGET_S, "time budget reached")   # check() just saw it
        return "failed"  # the existing B170 retry backs off and reuses committed pairs
    elapsed = round(clock() - started, 3)
    _isolated_worker_attempt(root, plan, worker_receipt, built, now, elapsed, "result computed")
    phase = plan["phase"]
    report = {"made_s": now, "elapsed_s": elapsed, "inputs": plan, "pairs_reused": reused,
              "pairs_built": built, "workers": worker_receipt, "supported": sorted(entry_signals.GRID),
              "blocked": {**entry_signals.BLOCKED, "grid": "paper grid bookkeeping has no paired Training signal replay"},
              "evaluated": [], "left_out": [*plan.get("left_out", ()),
                                            *map(list, sorted({tuple(x) for xs in gone.values() for x in xs}))]}
    evidence_lines = []
    for item in plan["proposals"]:
        check()
        pid = item["id"]
        sourced = "market_source" in item
        rows, same_minute = comparison_rows(results[pid], plan["windows"])
        compared = ({"entry": judge_market(rows, plan["windows"], plan["cap"], phase)} if sourced else
                    judge(rows, plan["windows"], plan["cap"], phase))
        primary = compared["entry" if sourced else "0.60"]
        # only the coins this comparison really used; the left-out ones named apart, with their reasons
        used = [c for c in plan["markets"] if sum(g[0] == c for g in gone[pid]) < len(plan["windows"])]
        result = {"proposal": item, "markets": used, "cap": plan["cap"], "comparisons": compared}
        if plan.get("left_out") or gone[pid]:
            result["left_out"] = [*plan.get("left_out", ()), *gone[pid]]
        if any(same_minute.values()):
            result["unresolved_same_minute"] = same_minute
        if "focus" in plan:
            result.update(focus=plan["focus"], demo={"status": "blocked", "reason": PAPER_BLOCK})
        if phase == "screening":
            family = item["strategy"]
            if "focus" not in plan and not sourced:
                studies["counts"][family] = studies["counts"].get(family, 0) + 1
            finished = now + (clock() - started)
            result.update(frozen_ms=int(finished * 1000), status="awaiting later evidence" if advances(primary)
                          else primary["status"], screen_id=sid)
            studies["studies"].append(result)
            studies["last_screen"] = finished
        else:
            for prior in studies["studies"]:
                if prior["proposal"]["id"] == pid:
                    attempts = prior.get("later_attempts", 0) + 1
                    waiting = primary["status"] in ("insufficient", "insufficient coverage") and attempts < TRIES
                    result.update(frozen_ms=plan["frozen_ms"],
                                  status="awaiting later evidence" if waiting else "later comparison recorded")
                    prior.update(status=result["status"], later=result, later_attempts=attempts,
                                 later_through=plan["windows"][-1][1])
                    break
        from tools import paper_recipes

        # a routed closed-loss cohort keeps evidence -> evaluator -> exact recipe IDs, rejected results too
        if "focus" in plan and paper_recipes.loss_cohort(plan["focus"]):
            run_path = f"logs/training/{HOME}/runs/{manifest.digest(plan)}.json"
            result.update(evaluated_through_ms=plan["windows"][-1][2],
                          lineage=paper_recipes.lineage(result, run_path, phase))
        report["evaluated"].append(result)
        lines = (market_evidence(item, primary, plan, result["frozen_ms"]) if sourced else
                 list(fixed_evidence(item, compared, plan, result["frozen_ms"])))
        evidence_lines.extend(lines)
        result["evidence_ids"] = [line["id"] for line in lines]
        if sourced:
            result["adaptation"] = {"public_sources": item["market_source"], "original_implementation": True,
                                    "control": item["control"], "candidate": item["candidate"],
                                    "score_priority": "equal; static reference uses the registered 0.30 cut",
                                    "fill": "next open with identical simulated fees, slippage and settlement funding"}
            result["demo"] = {"status": "blocked", "reason": "the Demo minute feed lacks the frozen 40-day warm-up"}
    data = snapshot(root)
    if data is None or not _matches_inputs(plan, data, base) or (not screening and data != plan["data"]):
        raise ValueError("the published B135 inputs changed during the study")
    evidence.append(train, evidence_lines, int(now * 1000))
    folder = train / HOME / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    if phase == "later":
        from tools import paper_recipes

        for result in report["evaluated"]:
            if "market_source" not in result["proposal"]:
                result["demo"] = paper_recipes.publish(root, result, now + clock() - started)
    if screening:
        studies.pop("screen_pending", None)
        report.update(screen_started_s=studies["last_screen_started_s"], next_screen_s=_next_screen(studies))
    atomic_write(folder / f"{manifest.digest(plan)}.json", json.dumps(report, allow_nan=False))
    atomic_write(train / STATUS, json.dumps({**studies, "latest": report}, allow_nan=False))
    print(f"B135 {phase}: {len(report['evaluated'])} parameter comparisons, {reused} paired units reused, "
          f"{built} paired units computed, {len(report['left_out'])} coin-windows left out.", flush=True)
    return "done"
