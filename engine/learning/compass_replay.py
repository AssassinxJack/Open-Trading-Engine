"""Compass's pinned decision clock and separately witnessed trade labels."""

from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache, partial
from itertools import chain
import hashlib
import io
import json
import math
import os

from engine.decisions import round_decision
from engine.learning import compass_cmom, exit_evidence, holdout, manifest, outcomes, strategy_registry
from engine.learning.compass_producer_inputs import OKX_TICKS
from engine.learning.strategy_tuning import Outcome
from engine.market import input_registry, new_inputs
from engine.risk.risk import BAR_MS, atr_from_candles, choose_auto, round_to_tick, simulate_exit, stop_distances
from engine.strategies import compass_signals as entry, new_rules
from tools import extra_inputs as xi, rule_test as rt


EMA = {"ema", "ema5"}
OWN = frozenset(new_rules.TRADED)   # signals and results from the hours of new_inputs, never from an outcome file
RECHECK = EMA | {"mtf_momentum"} | OWN


def minute_name(coin, month):
    return f"{coin}/1m/{coin}-1m-{month}.zip"


def month_history(month):
    index = holdout._index(month)
    return [holdout._month(i) for i in range(index - 2, index + 1)]


def market_paths(data):
    files = set(xi._folder(data, "macro").glob("*.csv"))
    files.update(data / name for name in (
        "macro/COINBASE_BTCUSD.csv", "macro/STABLE_USDT.csv", "macro/STABLE_USDC.csv",
        "etf/farside_btc_flows.csv", "etf/farside_eth_flows.csv", "onchain/coinmetrics_btc_eth_daily.csv",
    ))
    files.update(data / "m2" / name for name in xi.M2_FILES.values())
    return sorted(path for path in files if path.is_file())


def aux_paths(data, coin, *, include_metrics=True):
    datasets = ("fundingRate", "metrics") if include_metrics else ("fundingRate",)
    files = list(chain.from_iterable((xi._folder(data, name) / coin).glob(f"{coin}-{name}-*.zip")
                                     for name in datasets))
    bybit = data / "bybit" / f"{coin}_ratio_1d.csv"
    if bybit.is_file():
        files.append(bybit)
    return sorted(files)


def freeze_inputs(root, universes, candles, cutoff_ms, target_recipes, *, check=lambda: None, data_dir=None, include_metrics=True):
    """Pin minute history, independent market context and funding/OI inputs before deciding."""
    data = root / "data" if data_dir is None else data_dir
    klines = data / "klines"
    digests, auxiliary = {}, {}
    for phase, months in universes.items():
        pinned = candles[phase]
        digests.update(pinned)
        for month, cohort in months.items():
            for coin in sorted({*cohort["coins"], "BTCUSDT"}):
                check()
                for prior in month_history(month):
                    name = minute_name(coin, prior)
                    path = klines / name
                    if name not in digests and path.is_file():
                        digests[name] = outcomes._exact_file(path)[3]
                    if name in digests:
                        pinned[name] = digests[name]
            for coin in cohort["coins"]:
                following = holdout._month(holdout._index(month) + 1)
                boundary = holdout._ms(following)
                off = cohort["listing"][coin][1]
                name = minute_name(coin, following)
                if boundary < min(cutoff_ms, off):
                    if name not in digests and (klines / name).is_file():
                        digests[name] = outcomes._exact_file(klines / name)[3]
                    if name in digests:
                        pinned[name] = digests[name]
                if coin not in auxiliary:
                    auxiliary[coin] = {path.relative_to(data).as_posix(): outcomes._exact_file(path)[3]
                                       for path in aux_paths(data, coin, include_metrics=include_metrics)}
    market = {path.relative_to(data).as_posix(): outcomes._exact_file(path)[3] for path in market_paths(data)}
    ticks = data / OKX_TICKS
    # max_day_momentum ranks every listed coin, and a round's frozen folder holds the daily candles of only some. So the lists themselves are frozen, made from
    # the desk's files as for the old years.
    desk = root / "data"
    lists = {month: {coin: [[*pair, rows] for pair, rows in picks.items()] for coin, picks in new_inputs.month_lists(desk, month, new_inputs.home(desk)).items()}
             for month in sorted({month for months in universes.values() for month in months})}
    return {"auxiliary": auxiliary, "market": market, "version": entry.VERSION, "week_lists": lists,
            "label_cutoff_ms": cutoff_ms, "target_recipes": target_recipes,
            "okx_ticks_sha256": outcomes._exact_file(ticks)[3] if ticks.is_file() else None,
            "daily_funding": os.environ.get(outcomes.bc.DAILY) == "1"}


def read_ticks(data, pin):
    """Read pinned effective intervals [from_ms, until_ms, tick] by OKX swap ID."""
    if pin is None:
        return {}
    raw = (data / OKX_TICKS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("the Compass OKX tick evidence changed")
    ticks = json.loads(raw)
    if not isinstance(ticks, dict):
        raise ValueError("invalid Compass OKX tick evidence")
    for inst, intervals in ticks.items():
        if not inst.endswith("-USDT-SWAP") or not isinstance(intervals, list):
            raise ValueError("invalid Compass OKX tick evidence")
        previous = 0
        for interval in intervals:
            if not isinstance(interval, list) or len(interval) != 3:
                raise ValueError("invalid Compass OKX tick interval")
            lo, hi, tick = interval
            if (type(lo) is not int or type(hi) is not int or not previous <= lo < hi
                    or type(tick) not in (int, float) or not math.isfinite(tick) or tick <= 0):
                raise ValueError("invalid Compass OKX tick interval")
            previous = hi
    return ticks


_WHOLE = set()   # the minute files this process has checked, by content


def read_minutes(root, pins, coin, month, *, data_dir=None):
    """Read only the bytes the round froze. A malformed file counts as no file: its months miss data, the round goes on."""
    name = minute_name(coin, month)
    if name not in pins:
        return []
    data = root / "data" if data_dir is None else data_dir
    raw = (data / "klines" / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pins[name]:
        raise ValueError(f"Compass minute evidence changed for {coin} in {month}")
    stream = io.BytesIO(raw)
    stream.name = name
    bars = outcomes.bc.read_zip(stream)
    if (coin, month, pins[name]) in _WHOLE:
        return bars
    lo = holdout._ms(month)
    hi = holdout._ms(holdout._month(holdout._index(month) + 1))
    prev = lo - entry.M1
    for bar in bars:
        ts = bar["ts"]
        if (not prev < ts < hi or ts % entry.M1
                or not all(math.isfinite(bar[key]) and bar[key] > 0 for key in ("o", "h", "l", "c"))
                or not math.isfinite(bar["vol"]) or bar["vol"] < 0):
            print(f"  {coin} {month}: its minute file is not whole and is not used", flush=True)
            return []
        prev = ts
    _WHOLE.add((coin, month, pins[name]))
    return bars


_READ = {}   # {kind: (data folder, pins, what was read)}: the next month has the same pins and need not read them again. Read only


class Archive:
    """Hold only one coin partition and one month of shared BTC context at a time."""

    def __init__(self, source, phase, *, history_metrics=None):
        self.source, self.phase = source, phase
        self.history_metrics = history_metrics
        self.frozen = source.frozen["decision_inputs"]
        if (self.frozen["version"] != entry.VERSION
                or self.frozen["daily_funding"] != (os.environ.get(outcomes.bc.DAILY) == "1")):
            raise ValueError("the Compass decision inputs use a different archive contract")
        self.pins = source.frozen["candles"][phase]
        self.cutoff = self.frozen.get("label_cutoff_ms", max(end for _, end in source.windows.values()))
        self.target_recipes = self.frozen.get("target_recipes", {})
        self.data = getattr(source, "data", source.root / "data")
        self.ticks = read_ticks(self.data, self.frozen.get("okx_ticks_sha256"))
        self.shared = self.checked(lambda: market_paths(self.data), self.frozen["market"], self.market_sources, "market")
        self.month = None
        self.btc = {}
        self.wild = {}
        self.wanted, self.entries = {}, None   # {new strategy: its settings}, and what own() worked out last

    def own(self, coin, start, stop):
        """(the coin's hours, {decision ms: {new strategy: {setting: entry}}}) for the decisions in [start, stop)."""
        until = self.frozen.get("own_until_ms", self.cutoff)
        key = coin, until, manifest.digest(self.wanted)
        if self.entries is None or self.entries[0] != key:
            start = min(lo for lo, _ in self.source.windows.values())
            x, found = own_history(self.data, coin, until, min(start, until - OWN_MONTHS * 31 * entry.DAY), new_inputs.home(self.source.root / "data")), {}
            if x is not None:
                x.picks = {}
                for month in self.frozen.get("week_lists", {}).values():
                    for days, coins, rows in month.get(coin, ()):
                        x.picks.setdefault((days, coins), []).extend(rows)
                found = new_rules.signals(x, self.wanted, x.start, until)
            self.entries = key, x, found, {}
        _, x, found, flags = self.entries
        return x, found, flags

    def tick(self, coin, ms):
        if coin.endswith("USDT"):
            inst = f"{coin[:-4]}-USDT-SWAP"
            return next(((inst, row) for row in self.ticks.get(inst, ())
                         if row[0] <= ms < row[1]), None)

    def checked(self, files, pins, read, kind):
        def inventory():
            return {p.relative_to(self.data).as_posix(): outcomes._exact_file(p)[3] for p in files()}
        if inventory() != pins:
            raise ValueError("the Compass auxiliary input inventory changed")
        if _READ.get(kind, ())[:2] == (self.data, pins):
            return _READ[kind][2]
        got = read()
        if inventory() != pins:
            raise ValueError("the Compass auxiliary inputs changed during their read")
        _READ[kind] = self.data, dict(pins), got
        return got

    def market_sources(self):
        return {"macro": xi.macro(self.data), "market": (xi.etf_flows(self.data), xi.onchain(self.data)),
                "m2": xi.m2(self.data), "stable": xi.stable_supply(self.data),
                "coinbase": xi.hourly(self.data / "macro/COINBASE_BTCUSD.csv")}

    def partitions(self):
        lo, hi = self.source.windows[self.phase]
        for month, cohort in sorted(self.source.frozen["universes"][self.phase].items()):
            month_start = holdout._ms(month)
            month_end = holdout._ms(holdout._month(holdout._index(month) + 1))
            for coin, (on, off) in sorted(cohort["listing"].items()):
                start = max(lo, month_start, on)
                stop = min(hi, month_end, off)
                start = (start + entry.M1 - 1) // entry.M1 * entry.M1
                if start < stop:
                    yield coin, month, start, stop, on, off

    def minutes(self, coin, month):
        return [bar for item in month_history(month)
                for bar in read_minutes(self.source.root, self.pins, coin, item, data_dir=self.data)]

    def label_minutes(self, coin, month, stop, off):
        following = holdout._month(holdout._index(month) + 1)
        limit = min(self.cutoff, off, stop + outcomes.tm.TAIL)
        if holdout._ms(following) >= limit:
            return []
        return [bar for bar in read_minutes(self.source.root, self.pins, coin, following, data_dir=self.data)
                if bar["ts"] < limit]

    def market(self, month):
        if month != self.month:
            self.month, self.wild = month, {}
            bars = self.minutes("BTCUSDT", month)
            if bars:
                start = bars[0]["ts"]
                closes = array("d", [math.nan]) * ((bars[-1]["ts"] - start) // entry.M1 + 1)
                for bar in bars:
                    closes[(bar["ts"] - start) // entry.M1] = bar["c"]
                self.btc = {"btc": (start, closes)}
            else:
                self.btc = {}
        return self.btc

    def inputs(self, coin, month, start):
        btc = self.market(month)
        aux = self.checked(
            lambda: aux_paths(self.data, coin, include_metrics=self.history_metrics is None), self.frozen["auxiliary"][coin],
            lambda: {"funding": xi.funding(self.data, coin),
                     "bybit": xi.daily_series(self.data / "bybit" / f"{coin}_ratio_1d.csv")}, "coin")
        span = holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 1))
        listing = self.source.frozen["universes"][self.phase][month]["listing"][coin]
        metrics = self.history_metrics
        if metrics is None:
            metrics = outcomes.rs.metrics(self.data, coin, span, expected_window=listing)
        src = {**btc, **aux, "metrics": metrics, **self.shared}
        self.funding = src["funding"]
        candidates = {"premium": (0, ()), "dvol": ((), ()), "coinbase": src["coinbase"],
                      "stable": src["stable"], "bybit": src["bybit"]}

        def extra(ms, *, full=False):
            values = xi.lookup(src, ms)
            values["btc_30d_pct"] = rt.btc_move(btc, ms, 43_200)
            values["btc_wild"] = rt.btc_wild(btc, ms, self.wild)
            if full:
                values.update(input_registry.snapshot(src, ms, xi, live=True))
                values["btc_4h_pct"] = rt.btc_move(btc, ms, 240)
                values["btc_24h_pct"] = rt.btc_move(btc, ms, 1440)
                values["cb_premium_bps"] = xi.candidate_values(candidates, btc.get("btc"), ms)[1]
                values["stable_7d_pct"], values["by_long"] = xi.crowd_values(candidates, ms)
            return values
        # All a minute without a signal is asked for (compass_signals.features).
        extra.market = lambda ms: {"btc_30d_pct": rt.btc_move(btc, ms, 43_200), "btc_wild": rt.btc_wild(btc, ms, self.wild)}
        return extra

    def rank(self, ms):
        return self.source.cmom.get(self.phase, {}).get("ranks", {}).get(str(ms))


@lru_cache(maxsize=1)
def own_history(data, coin, until, start, cache):
    """One coin's hours for decisions from start on. The rules look back only, so reading further on changes no entry (tests/engine/strategies/test_new_rules.py).
    cache: outside `data`, which may be a round's frozen folder."""
    return new_inputs.history(data, coin, until, cache, {}, days=-((start - until) // entry.DAY) + max(new_rules.NEED.values()))


OWN_MONTHS = 16   # the old years' jobs, at most one calendar year with the months its last trades end in, share one reading of the hours


def btc_blocks(market):
    """BTC's 4h closes out of its minute closes: only bars whose every minute is there."""
    start, closes = market.get("btc") or (0, ())
    size = entry.model_entries.BLOCK // entry.M1
    first = -(start // entry.M1) % size
    return [{"ts": start + i * entry.M1, "c": closes[i + size - 1]} for i in range(first, len(closes) - size + 1, size)
            if not any(map(math.isnan, closes[i:i + size]))]


def decision_rows(archive, names, recipe, coin, bars, start, stop, month, check):
    """One result for each eligible clock minute, including gaps and the last closed bar."""
    minutes = [bar["ts"] for bar in bars]
    need_hours = names.intersection((*entry.hourly.NAMES, *entry.model_entries.NAMES)) - {"snapback"}
    hours = entry.complete_bars(bars, entry.HOUR) if need_hours else []
    days = entry.complete_bars(bars, entry.DAY) if "mtf_momentum" in names else []
    five = entry.complete_bars(bars, entry.M5) if "ema5" in names else []
    extra_at = archive.inputs(coin, month, start)
    older = entry.model_entries.reader(entry.model_entries.replay_tables(
        names, bars, hours, getattr(archive, "funding", None),
        btc_blocks(archive.market(month)) if "residual_btc" in names else ()), bool(entry.bt.columns(bars))) if need_hours else None
    own, found = names & OWN, {}
    if own and hasattr(archive, "own"):
        x, found, _ = archive.own(coin, start, stop)
        older = older or (lambda kind, first, last: ())
        older.fresh = lambda some, ms, price: (new_rules.hits(x, {n: got for n, got in found.get(ms, {}).items() if n in some}, price), set())
    # Slice by closed time before handing the prefix to any strategy.
    dependencies = [(rows, [bar["ts"] for bar in rows], entry.runs(rows, step), step, limit)
                    for rows, step, limit in ((hours, entry.HOUR, entry.HOUR_BARS), (days, entry.DAY, entry.DAY_BARS),
                                               (five, entry.M5, entry.EMA_BARS))]

    lookback, run = entry.minute_limit(names, recipe["window"]), entry.runs(bars, entry.M1)
    watch = entry.watchlist(bars, run, hours, five, names, recipe, start, stop) if hasattr(extra_at, "market") else None
    for count, ms in enumerate(range(start, stop, entry.M1)):
        if count % 4096 == 0:
            check()
        i = bisect_left(minutes, ms)
        judged = names if watch is None or not i or minutes[i - 1] != ms - entry.M1 else watch[i - 1]
        if own and hasattr(archive, "own"):   # only where one of them has an entry
            judged = judged - own | found.get(ms, {}).keys()
        if not judged:
            yield ms, (), extra_at.market(ms), {}, set(), i < len(minutes) and minutes[i] == ms
            continue
        closed = entry.minute_prefix(entry.prefix(bars, run, i, lookback), ms, ms, names, recipe["window"])
        closed = closed if run is None else entry.Unbroken(closed)
        context = extra_at(ms)
        known = []
        for rows, times, unbroken, step, limit in dependencies:
            known.append(entry.prefix(rows, unbroken, bisect_right(times, ms - step), limit))
        proof = archive.rank(ms) if "cmom" in names and compass_cmom.monday(ms) else None
        side = compass_cmom.proven_side(proof, coin, ms)
        cmom = (entry.bt.LONG if side == 1 else entry.bt.SHORT if side == -1 else
                False if proof and proof.get("rule") == compass_cmom.RULE else None)
        hits, missing = entry.signals(coin, closed, *known, context, ms, ms, judged, recipe, cmom_side=cmom, **({"older": older} if older else {}))
        # The next minute open is an execution-label witness; the signal does not read it.
        has_open = i < len(minutes) and minutes[i] == ms
        yield ms, closed, extra_at(ms, full=True) if hits else context, hits, missing, has_open


def closed_tail(rows, times, ms, step, limit):
    end = bisect_right(times, ms - step)
    return entry.tail(rows[max(0, end - limit):end], ms, ms, step, limit)


def target_cohort(recipes, history, ms, side, reference):
    """Prove common protection at the last closed price, before a simulated fill exists."""
    memo = history.get("memo")   # plain minutes: every decision in one bar looks back on the same closed bars

    def once(key, step, make):
        if memo is None:
            return make()
        key = *key, step, ms // step
        if key not in memo:
            memo[key] = make()
        return memo[key]

    def terms(recipe):
        period = int(recipe["atr_period"])

        def atr_for(bar):
            step = BAR_MS[bar]
            return once(("atr", period), step, lambda: atr_from_candles(closed_tail(*history[step], ms, step, period + 1), period))

        if recipe["atr_bar"] == "auto":
            picked, atr = choose_auto(reference, recipe, atr_for)
            if not picked:
                return None
            recipe = {**recipe, **picked}
        else:
            atr = atr_for(recipe["atr_bar"])
        if not atr:
            return None
        step = BAR_MS[recipe["atr_bar"]]
        lookback = int(recipe.get("sr_lookback") or 0)
        if lookback and once(("bars", lookback), step, lambda: len(closed_tail(*history[step], ms, step, lookback))) < lookback:
            return None
        distances = stop_distances(reference, reference, recipe, atr)
        return exit_evidence.plan_terms(side, reference, (recipe, atr, distances["init"], distances["tp"], distances["be"]))

    control, alternate = (terms(recipes[eid]) for eid in (exit_evidence.CONTROL, exit_evidence.ALTERNATE))
    return exit_evidence.recipe_cohort(recipes) if control and control == alternate else None


def settled_label(name, eid, coin, ms, side, bars, i, j, fill, gross, reason, protection, funding, cutoff, costs):
    """Keep a verified candle close even while the post-cost result is pending."""
    at = bars[j]["ts"]
    end = at + entry.M1
    direction = "long" if side == 1 else "short"
    times, rates, hours = funding
    before = bisect_right(times, ms) - 1
    witness = bisect_right(times, at)
    span = times[max(0, before - 1):witness + 1]
    detail = {"schema": exit_evidence.NATIVE_MTF_SCHEMA if name == "mtf_momentum" else "b443-label-v1" if name in OWN else "compass-ema-label-v1",
              "entry": [ms, bars[i]["o"], direction, "next minute open"], "protection": protection,
              "closed_ms": end, "available_ms": None, "exit": [at, fill, reason],
              "gross_bps": gross, "costs_bps": None,
              "hold_min": (end - ms) / entry.M1,
              "mfe_bps": entry.bt.excursion(bars, i, at, direction)["mfe_bps"]}
    net = math.nan
    if (0 <= before < witness < len(times) and max(end, times[witness]) < cutoff
            and all(a < b for a, b in zip(span, span[1:]))
            and all(math.isfinite(rate) for rate in rates[before:witness + 1])
            and all(math.isfinite(hour) and hour > 0 for hour in hours[before:witness + 1])):
        paid = outcomes.tm.paid_funding(funding, direction, ms, at)
        if paid is not None and math.isfinite(paid):
            priced = outcomes.fs.costs_of(costs.cal, coin, costs.at(i - 1), side, gross - outcomes.COST - paid,
                                          outcomes.COST, stop=reason in outcomes.rs.STOPS, components=True)
            if priced.get("skip_reason"):
                return None
            net = priced["net_sim_bps"]
            detail.update(available_ms=max(end, times[witness]), costs_bps={**priced["costs_bps"], "funding": paid})
    return Outcome(name, eid, coin, ms, end, net, math.nan, math.nan, reason, detail, side)


def ema_label(arm, price, bars, i, j, rule, funding, cutoff, costs):
    if not rule or arm.reason in outcomes.UNFINISHED:
        return None
    ms, side = arm.decision_ms, arm.side
    direction = "long" if side == 1 else "short"
    action = entry.bt.LONG if side == 1 else entry.bt.SHORT
    signal = {"strategy": arm.strategy, "i": i - 1, "action": action}
    risk, atr, level = entry.bt._exit_plan(bars, (), signal, rule, i, require_complete=True)
    if (risk["stop_mode"] == "atr" and not atr) or (risk.get("sr_lookback") and level is None):
        return None
    trade = entry.bt.exit_of(direction, bars, i, j + 1, risk, atr, level) if (price, ms) == (bars[i]["o"], bars[i]["ts"]) else (
        simulate_exit(direction, price, ms, bars[i:j + 1], risk, atr=atr, level=level))
    why = trade["reason"]
    if why == "open_at_end" and arm.reason == "ema_cross":
        why = "ema_cross"
    if (trade["exit_ts"], why) != (bars[j]["ts"], arm.reason):
        return None
    proof = {"recipe_id": manifest.digest(rule), "atr": atr, "level": level}
    return settled_label(arm.strategy, arm.exit, arm.coin, ms, side, bars, i, j, trade["exit_px"],
                         round(trade["gross_ret"] * 1e4, 2), why, proof, funding, cutoff, costs)


def native_mtf_label(coin, ms, side, plan, bars, times, i, limit, history, funding, costs, tick, risk):
    """Price a proven bounded MTF entry on a complete native exit path."""
    from engine.execution.executor import exact_stop_problem
    from tools.live_copy import on_grid

    if tick is None or not risk or not entry.usable(bars[i], ms):
        return None
    price = bars[i]["o"]
    direction = "long" if side == 1 else "short"
    deadline = ms + entry.hourly.MAX_HOLD_MINUTES * entry.M1
    inst, interval = tick
    grid = interval[2]
    if not math.isclose(price, round_to_tick(price, grid, direction), rel_tol=0, abs_tol=grid * 1e-8):
        return None
    stop, target = on_grid(direction, plan["stop"], plan["tp"], grid)
    exact = {"policy_id": manifest.digest([entry.VERSION, risk]), "side": direction,
             "cutoff_ms": ms, "deadline_ms": deadline, "stop": stop, "target": target}
    if exact_stop_problem(exact, direction, price, grid, risk):
        return None
    last = min(limit, deadline)
    for j in range(i, bisect_left(times, last // entry.M1 * entry.M1)):
        bar = bars[j]
        end = bar["ts"] + entry.M1
        if bar["ts"] != ms + (j - i) * entry.M1 or not entry.usable(bar, end):
            return None
        adverse = bar["l"] if side == 1 else bar["h"]
        if side * (adverse - stop) <= 0:
            gapped = side * (bar["o"] - stop) < 0
            fill, reason = (bar["o"], "stop_gap") if gapped else (stop, "stop")
            break
        if end % entry.HOUR == 0:
            hours = closed_tail(*history[entry.HOUR], end, entry.HOUR, entry.HOUR_BARS)
            days = closed_tail(*history[entry.DAY], end, entry.DAY, entry.DAY_BARS)
            reason = entry.hourly.bar_exit("mtf_momentum", direction, hours, days)
            if reason:
                fill = bar["c"]
                break
        if end == deadline:
            fill, reason = bar["c"], "time_exit"
            break
    else:
        return None
    if not holdout.label_allowed(ms, end):
        return None
    gross = round(side * (fill / price - 1) * 1e4, 2)
    protection = {**plan, "stop": stop, "tp": target, "tick": interval, "inst_id": inst,
                  "deadline_ms": deadline, "policy_id": exact["policy_id"]}
    return settled_label("mtf_momentum", strategy_registry.NATIVE_EXIT, coin, ms, side, bars, i, j, fill, gross,
                         reason, protection, funding, limit, costs)


def own_label(name, eid, coin, ms, side, x, found, flags, bars, columns, i, limit, funding, costs):
    """The result of one setting of a new strategy: new_rules.walk over the same minutes, only when none of them is missing."""
    s, ts = new_rules.settings_of(name, eid), columns["ts"]
    if (name, eid) not in flags:
        flags[name, eid] = new_rules.leaves(name, x, s)
    got = new_rules.walk(name, "long" if side == 1 else "short", x, columns, i - 1, settings=s, entry=found[eid], flags=flags[name, eid]) if i else None
    if got is None or got["reason"] in outcomes.UNFINISHED:
        return None
    j, plan = got["exit_i"], new_rules.plan(x, found[eid])
    end = got["exit_ts"] + entry.M1
    if ts[j] - ts[i] != (j - i) * entry.M1 or end > limit or not holdout.label_allowed(ms, end):
        return None
    return settled_label(name, eid, coin, ms, side, bars, i, j, got["exit_px"], round(got["gross_ret"] * 1e4, 2), got["reason"],
                         {**plan, "deadline_ms": plan["until"]}, funding, limit, costs)


def inputs(source, phase, actions, recipe, records, *, check, history_metrics=None):
    if recipe["entry_contract"] != entry.VERSION:
        raise ValueError("unknown Compass entry contract")
    roster = round_decision.actions_by_id(actions)
    by_strategy = defaultdict(list)
    for (name, _), spec in roster.items():
        native = name in strategy_registry.NATIVE_EXITS
        if any(strategy_registry.native(eid) != native for eid in spec["allowed_exits"]):
            raise ValueError("invalid native Compass action")
        by_strategy[name].append(spec)
    names = set(by_strategy)
    alternate = {name for name, specs in by_strategy.items() if any(
        exit_evidence.offered(name, spec["control_exit"]) and exit_evidence.ALTERNATE in spec["allowed_exits"]
        for spec in specs)}
    basis = {"net_cost_basis": "published simulated net", "cost_model_id": source.cost_model_id}
    clock, missing_by_strategy = defaultdict(Counter), Counter()
    expected = rejected = 0
    unmatched, rejected_by_reason = Counter(), Counter()
    opportunities, joined = [], []
    archive = Archive(source, phase, history_metrics=history_metrics)
    archive.wanted = {name: sorted({eid for spec in by_strategy[name] for eid in spec["allowed_exits"]}) for name in sorted(names & OWN)}
    for coin, month, start, stop, on, off in archive.partitions():
        check()
        expected += (stop - start + entry.M1 - 1) // entry.M1
        bars = entry.bt.Tape(bar for bar in archive.minutes(coin, month) if bar["ts"] >= on)
        labels = defaultdict(dict)
        published = names - {"mtf_momentum"} - OWN
        arms = chain(source.load(phase, published, partition=(coin, month)) if published else (),
                     source.load(phase, alternate, exit_experiment=True, partition=(coin, month)) if alternate else ())
        for arm in arms:
            key = arm.decision_ms, arm.strategy
            if arm.exit in labels[key]:
                raise ValueError("duplicate published Compass arm")
            labels[key][arm.exit] = arm
        crosses, decisions = defaultdict(list), []
        history = {}
        if alternate and archive.target_recipes:
            frames = {rule["atr_bar"] for eid, risk in archive.target_recipes.items()
                      if eid in (exit_evidence.CONTROL, exit_evidence.ALTERNATE)
                      for rule in (risk["auto_rules"] if risk["atr_bar"] == "auto" else [risk])}
            for step in {BAR_MS[frame] for frame in frames}:
                rows = entry.complete_bars(bars, step)
                history[step] = rows, [row["ts"] for row in rows]
            history["memo"] = {} if entry.bt.columns(bars) else None
        for ms, closed, extra, hits, missing, has_open in decision_rows(archive, names, recipe, coin, bars,
                                                                        start, stop, month, check):
            for name in missing:
                missing_by_strategy[name] += 1
            market, vectors, liquidity = entry.features(closed, extra, hits)
            opp = {"opportunity_id": f"{coin}:{ms}", "coin": coin, "decision_ms": ms,
                   "market": {"available_ms": ms, **market}, "signals": []}
            for name in hits.keys() & EMA:
                crosses[name, hits[name]["action"]].append(ms)
            for name in sorted(vectors):
                allowed = name not in strategy_registry.NATIVE_EXITS or bool(hits[name]["b277_plan"])
                for spec in by_strategy[name]:
                    signal = entry.action_signal(spec, vectors[name], ms, liquidity, recipe["cost_bps"], allowed, hits[name].get("plans"))
                    if (allowed and history and exit_evidence.offered(name, spec["control_exit"])
                            and exit_evidence.ALTERNATE in spec["allowed_exits"]):
                        direction = "long" if vectors[name]["side"] == 1 else "short"
                        cohort = target_cohort(archive.target_recipes, history, ms, direction, closed[-1]["c"])
                        if cohort:
                            signal["exit_cohort"] = cohort
                    opp["signals"].append(signal)
            if not opp["signals"]:
                _, regime = round_decision.market_context(opp)
                reason = "missing data" if missing or hits or regime == "situation unknown" else "no signal"
                clock[regime][reason] += 1
                continue
            decisions.append((opp, has_open, hits.get("mtf_momentum")))
        if not decisions:
            continue
        if names & RECHECK:
            bars = entry.bt.Tape(chain(bars, archive.label_minutes(coin, month, stop, off)))
        bar_times = [bar["ts"] for bar in bars]
        ema_bars = {entry.M1: (bars, bar_times)}
        if "ema5" in names:
            five = entry.complete_bars(bars, entry.M5)
            ema_bars[entry.M5] = five, [row["ts"] for row in five]

        @lru_cache(maxsize=8192)
        def cross(step, cutoff):
            rows, times = ema_bars[step]
            known = bisect_right(times, cutoff - step)
            hit, _ = entry.ema_signal(rows[max(0, known - entry.EMA_BARS):known], cutoff, cutoff, step)
            return hit["action"] if hit else None

        limit = min(archive.cutoff, off - 1)
        native_history, costs = {}, None
        own_columns = new_rules.columns(bars) if names & OWN else None
        for opp, has_open, mtf_hit in decisions:
            ms = opp["decision_ms"]
            fill_index = bisect_left(bar_times, ms)
            open_price = bars[fill_index]["o"] if has_open else None
            native_arm = None
            if mtf_hit and mtf_hit["b277_plan"] and has_open and (tick := archive.tick(coin, ms)):
                if costs is None:
                    costs = outcomes.fs.Costs(source.calibration, coin, bars)
                if not native_history:
                    for step in (entry.HOUR, entry.DAY):
                        rows = entry.complete_bars(bars, step)
                        native_history[step] = rows, [row["ts"] for row in rows]
                side = 1 if mtf_hit["action"] == entry.bt.LONG else -1
                native_arm = native_mtf_label(coin, ms, side, mtf_hit["b277_plan"], bars, bar_times, fill_index,
                                              limit, native_history, archive.funding, costs, tick,
                                              archive.target_recipes.get(exit_evidence.CONTROL))
            for signal in opp["signals"]:
                name = signal["strategy"]
                spec = roster[name, signal["settings_id"]]
                side = signal["inputs"]["side"]
                usable = {}
                if name in OWN and has_open:
                    if costs is None:
                        costs = outcomes.fs.Costs(source.calibration, coin, bars)
                    x, found, flags = archive.entries[1:]
                    for eid in signal["fired"]:
                        if arm := own_label(name, eid, coin, ms, side, x, found[ms][name], flags, bars, own_columns, fill_index, limit, archive.funding, costs):
                            usable[eid] = arm
                for eid, arm in labels.get((ms, name), {}).items():
                    if eid not in spec["allowed_exits"]:
                        continue
                    reason = None
                    detail = getattr(arm, "exit_evidence", None)
                    if not signal["eligible"]:
                        reason = "unexecutable signal"
                    elif not has_open:
                        reason = "missing next-minute open"
                    elif arm.side != side:
                        reason = "side mismatch"
                    elif arm.label_end_ms <= ms:
                        reason = "invalid label close"
                    elif detail and detail["entry"] != [ms, open_price, "long" if side == 1 else "short", "next minute open"]:
                        reason = "entry witness mismatch"
                    elif name in EMA:
                        end = arm.label_end_ms
                        tail = bisect_left(bar_times, end)
                        if end > limit or not holdout.label_allowed(ms, end):
                            reason = "EMA label outside pinned settlement span"
                        elif (end % entry.M1 or tail - fill_index != (end - ms) // entry.M1
                              or not entry.usable(bars[fill_index], ms)
                              or not entry.bt.columns(bars) and any(
                                  not entry.usable(bar, bar["ts"] + entry.M1) for bar in bars[fill_index:tail])):
                            reason = "incomplete EMA label candles"
                        else:
                            step = entry.M5 if name == "ema5" else entry.M1
                            opposite = entry.bt.SHORT if side == 1 else entry.bt.LONG
                            times = crosses[name, opposite]
                            k = bisect_right(times, ms)
                            first = times[k] if k < len(times) and times[k] <= end else None
                            if first is None and end >= stop:
                                start_of_tail = (stop + step - 1) // step * step
                                first = next((at for at in range(start_of_tail, end + 1, step)
                                              if cross(step, at) == opposite), None)
                            if (arm.reason == "ema_cross" and first != end) or first is not None and first < end:
                                reason = "EMA opposite cross mismatch"
                            else:
                                rule = archive.target_recipes.get(eid)
                                if rule is not None:
                                    if costs is None:
                                        costs = outcomes.fs.Costs(source.calibration, coin, bars)
                                    arm = ema_label(arm, open_price, bars, fill_index, tail - 1, rule, archive.funding,
                                                    limit, costs)
                                else:
                                    arm = None
                                if arm is None:
                                    reason = "unverified EMA execution"
                    if reason:
                        rejected += 1
                        rejected_by_reason[reason] += 1
                    else:
                        usable[eid] = arm
                if name == "mtf_momentum" and native_arm:
                    usable[native_arm.exit] = native_arm
                cohort = signal.get("exit_cohort")
                if alt := usable.get(exit_evidence.ALTERNATE):
                    control = usable.get(exit_evidence.CONTROL)
                    if (not cohort or exit_evidence.entry_cohort(
                            control.exit_evidence if control else None, alt.exit_evidence) != cohort
                            or target_cohort(archive.target_recipes, history, ms,
                                             "long" if side == 1 else "short", open_price) != cohort):
                        del usable[exit_evidence.ALTERNATE]
                        rejected += 1
                        rejected_by_reason["unverified alternate fill protection"] += 1
                        if alt.exit_evidence and cohort:
                            joined.append(pending_record(opp, spec, alt.exit, basis,
                                                         {"entry": alt.exit_evidence["entry"]}, closed=None))
                if signal["eligible"] and spec["control_exit"] not in usable and spec["control_exit"] in signal.get("fired", (spec["control_exit"],)):
                    unmatched[name] += 1
                for eid, arm in tuple(usable.items()):
                    if name in RECHECK and arm.exit_evidence and arm.exit_evidence["available_ms"] is None:
                        joined.append(pending_record(opp, spec, eid, basis, arm.exit_evidence, closed=arm.label_end_ms))
                        del usable[eid]
                for row in records(opp, spec, spec["allowed_exits"], usable, cohort, basis):
                    if row["exit_variant"] == exit_evidence.ALTERNATE:
                        row["fill_exit_cohort"] = cohort
                    joined.append(row)
            opportunities.append(opp)
    if expected != len(opportunities) + sum(sum(counts.values()) for counts in clock.values()):
        raise ValueError("the Compass replay did not cover its frozen eligible decision clock")
    opportunities.sort(key=lambda opp: (opp["decision_ms"], opp["coin"]))
    return {"opportunities": opportunities, "rows": joined,
            "clock": {"expected": expected, "materialized": len(opportunities),
                      "compact": dict(clock), "missing_by_strategy": dict(missing_by_strategy),
                      "rejected_labels": rejected, "rejected_by_reason": dict(rejected_by_reason),
                      "unmatched_control_by_strategy": dict(unmatched)}}


def pending_record(opp, spec, eid, basis, detail, *, closed):
    return {"opportunity": opp, "source": "replay", "strategy": spec["strategy"], "settings_id": spec["settings_id"],
            "exit_variant": eid, **basis, "closed_ms": closed, "label_end_ms": closed, "available_ms": None,
            "net_bps": None, "exit_evidence": detail}


def tuning_rows(phase, actions, recipe, part, check):
    from engine.decisions import strategy_selector

    return {"rows": tuning_outcomes(inputs(part, phase, actions, recipe, strategy_selector._round_label_records, check=check)["rows"])}


def tuning_outcomes(labels):
    rows = []
    for row in labels:
        opp = row["opportunity"]
        signal = next(s for s in opp["signals"] if s["strategy"] == row["strategy"])
        detail = row["exit_evidence"]
        net = row["net_bps"] if row["net_bps"] is not None else math.nan
        rows.append(Outcome(row["strategy"], row["exit_variant"], opp["coin"], opp["decision_ms"], row["label_end_ms"],
                            net, signal["range_bps"], signal["dollar_volume"], detail["exit"][2], detail,
                            int(signal["inputs"]["side"])))
    return rows


def _tuned(coin, path):
    """One part of a phase for tuning, in a child process: a coin's outcome files, or a saved part of the exam."""
    from engine.learning import compass_round, strategy_tuning

    source, phase, registry, protected, spec_of = compass_round._SIDE
    rows = (source.load(phase, registry.keys() - RECHECK - {"cmom"}, coins={coin}) if path is None else
            tuning_outcomes(row for row in compass_round.read_part(path)["rows"]
                            if spec_of.get((row["strategy"], row["exit_variant"])) == row["settings_id"]))
    got = strategy_tuning.partition(rows, source.windows[phase], registry, protected=protected)
    source._bars.clear()
    return tuple(map(dict, got))


class TuningSource:
    """Use the same proven EMA and MTF labels for Compass tuning and reporting."""

    def __init__(self, source, recipe, check, folder=None, cpus=1):
        from engine.decisions import strategy_selector

        self.source, self.recipe, self.check, self.folder, self.cpus = source, recipe, check, folder, cpus
        self.windows, self.cost_model_id = source.windows, source.cost_model_id
        self.exam = None   # (the exam's saved parts, its roster): they hold the evaluation labels of RECHECK already
        code = manifest.sha256(__file__)
        self.pins = {phase: manifest.digest([pin, code, recipe]) for phase, pin in source.pins.items()}
        self.excluded = dict(source.excluded)
        if not source.frozen["decision_inputs"].get("okx_ticks_sha256"):
            self.excluded["mtf_momentum"] = "no pinned OKX tick evidence"
        registry = strategy_registry.REGISTRY
        names = RECHECK - self.excluded.keys()
        self.actions = strategy_selector.round_actions({name: registry[name].baseline() for name in sorted(names)},
                                                        allowed_exits={name: registry[name].exits for name in names})

    def load(self, phase):
        from engine.learning import compass_round

        yield from self.source.load(phase, strategy_registry.REGISTRY.keys() - RECHECK)
        replay = partial(tuning_rows, phase, self.actions, self.recipe)
        if self.folder is None:
            yield from replay(self.source, self.check)["rows"]
        else:
            yield from compass_round.ReplayPhase(self.folder, self.pins[phase], self.source, phase, replay, self.check,
                                                 compass_round.side_by_side(self.cpus)).rows()

    def partition(self, phase, registry, protected):
        """strategy_tuning.partition of load(phase), its files read side by side."""
        from engine.learning import compass_round, strategy_tuning

        workers = compass_round.side_by_side(self.cpus) if self.folder is not None else 1
        jobs, spec_of = [(coin, None) for coin in sorted({unit[0].split("/")[1] for unit in self.source.units[phase]})], {}
        if workers < 2 or len(jobs) < 2:
            return strategy_tuning.partition(self.load(phase), self.windows[phase], registry, protected=protected)
        if self.exam and phase == "evaluation":
            parts, roster = self.exam   # an exit's label is the same under every setting of its strategy
            spec_of = {(spec["strategy"], eid): spec["settings_id"] for spec in roster for eid in spec["allowed_exits"]
                       if spec["strategy"] in RECHECK - self.excluded.keys()}
        saved = spec_of.keys() == {(spec["strategy"], eid) for spec in self.actions for eid in spec["allowed_exits"]}
        if saved:
            jobs += [(None, path) for path in parts.paths]
        some = strategy_tuning.partition(self.source.load(phase, {"cmom"}, coins=()), self.windows[phase], registry, protected=protected)
        done = strategy_tuning.together(chain([some], compass_round.in_children(
            _tuned, jobs, workers, compass_round._side, (self.source, phase, dict(registry), protected, spec_of), self.check)))
        if saved:
            return done
        again = compass_round.ReplayPhase(self.folder, self.pins[phase], self.source, phase,
                                          partial(tuning_rows, phase, self.actions, self.recipe), self.check, workers).rows()
        return strategy_tuning.together([done, strategy_tuning.partition(again, self.windows[phase], registry, protected=protected)])
