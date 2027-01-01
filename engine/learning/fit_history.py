"""The saved old years: the only thing a round's model learns from, and the one place that says how it learns (RECIPE).

The rows are saved once per coin and month under logs/training/fit_history and read again by every later round. A round runs
from its own code copy, so it keeps the recipe it started with; it also writes it into its fit-history.json and its policy.

    .venv\\Scripts\\python.exe -m engine.learning.fit_history fetch    the old files the ranking and the rows need
"""
import hashlib
import io
import json
import math
import os
import shutil
import sys
import time
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from engine.core.state import atomic_write
from engine.learning import compass_windows, evidence, holdout, manifest

# How the model learns, for every fit alike: the exam, each month of learning on, and up to today. half_life_days: a trade that
# many days older than the newest counts half. Few small trees: signals of one day share one market move, so many rows are few
# independent observations. Larger trees risk overfitting.
# shortcut: the last stop_weeks are held back and decide nothing; learn from them too once the strict exam's cutoffs allow it.
RECIPE = {"half_life_days": 730, "stop_weeks": 8, "trees": 100, "leaves": 5, "shrink": 3000.0, "margin_bps": 0.0}
# Numbers that are the same for every coin at one moment. They change slowly, so years of rows hold only a few weeks of lessons on
# them: the trees do not split on them. Staying out in a bad market is learned with its own weekly test (lessons.py).
SHARED = ("btc_4h_pct", "btc_24h_pct", "btc_30d_pct", "market_btc_30d_pct", "btc_wild", "spx_1d_pct", "spx_5d_pct", "vix", "usd_5d_pct", "us_2y",
          "us_10y", "us_10y_minus_2y", "fed_funds", "m2_us_yoy_pct", "stable_7d_pct", "fear_greed", "cb_premium_bps", "oc_btc_active_7d_pct",
          "etf_btc_flow_musd", "etf_eth_flow_musd", "weekday", "by_long", "cpi_to_min", "cpi_since_min", "jobs_to_min", "jobs_since_min",
          "pce_to_min", "pce_since_min", "fed_to_min", "fed_since_min")
NEW = "new-"   # before the month in the name of a part with the new strategies
HOME, RECEIPT, PHASE = "fit_history", "fit-history.json", "history"
# A part holds no costs: per row the result at the fixed costs (fixed), whether a stop ended it, and the candle numbers the
# cost function reads (at). The round prices them when it loads them, with its own frozen costs (price).
FIELDS = ("x", "fixed", "stop", "at", "at_names", "coin", "ms", "end", "known", "range", "volume", "action", "actions")
ROWS = 3   # raise when _part, round_booster.labelled or the saved columns change what a row holds: it is in every part's key
SOURCE_GAP = ("missing", "incomplete", "wrong_checksum")   # the downloader's words for a file the source has not, or not whole
KEEP_FREE = 40 * 10**9 + 10**8   # fetch stops below this; a month file is far under 100 MB, so 40 GB always stays free
# Files whose change remakes every part, with the code that makes trades (tools.paths.TRADE_CODE, COMPASS_WORKER_CODE).
# This file and round_booster.py are not among them: ROWS speaks for what they do to a row.
OWN = ("engine/learning/compass_replay.py", "engine/learning/entry_search.py", "engine/learning/paired_exits.py",
       "engine/learning/compass_compute.py", "engine/strategies/compass_signals.py", "engine/decisions/strategy_selector.py")


def absent(train):
    """The files the last fetch found the source itself does not have, or not whole. Never one that failed to download."""
    try:
        states = json.loads((Path(train) / HOME / "fetch-report.json").read_bytes())["missing_at_source"]
    except (OSError, ValueError, KeyError):
        return {}
    return {name: state for name, state in states.items() if state in SOURCE_GAP}


def rank(klines, listing, month, gone):
    """Rank from the preceding month's days only. Name source gaps and exclude any coin with a bad daily archive.
    A missing file without an absence record still leaves the month's ranking unproven."""
    from engine.learning import entry_search
    from engine.market import cmom_daily

    previous, prior, lo = entry_search._rank_period(month)
    step = cmom_daily.DAY
    volumes, gaps, rejected, missing = {}, {}, set(), []
    for coin, _, _, days in entry_search._rank_candidates(listing, prior, lo):
        path = klines / coin / "1d" / f"{coin}-1d-{previous}.zip"
        try:
            if not path.exists():
                if f"klines/{coin}/1d/{path.name}" in gone:
                    gaps[coin] = "no daily file at the source"
                    volumes[coin] = {}
                else:
                    missing.append(path.name)
                continue
            rows = cmom_daily.archive_rows(path)
            start = lo - days * step
            if any(start <= stamp < lo and stamp % step for stamp in rows):
                raise ValueError("off-grid daily candle")
            daily = {}
            for stamp in range(start, lo, step):
                if rows_at := rows.get(stamp):
                    row, = rows_at
                    daily[stamp] = cmom_daily.candle(row, stamp)[3]
            if not math.isfinite(sum(daily.values())):
                raise ValueError("nonfinite daily volume total")
        except (OSError, ValueError, IndexError, OverflowError) as error:
            gaps[coin] = f"{path.name}: {error}"
            rejected.add(coin)
            continue
        volumes[coin] = daily
        if len(daily) < days:
            gaps[coin] = f"{len(daily)} of {days} days at the source"
    if missing:
        raise ValueError(f"unverified missing daily archives for the ranking of {month}: {', '.join(missing)}")

    def day(coin, stamp):
        return None, None, None, volumes[coin].get(stamp, 0.0)

    try:
        got = entry_search._archived_rank(klines, listing, month, read_daily=day, left_out=rejected)
    except ValueError as error:
        if not gaps:
            raise
        detail = " | ".join(f"{coin}: {reason}" for coin, reason in gaps.items())
        raise ValueError(f"{error}. {detail}") from error
    return {**got, "gaps": gaps} if gaps else got


def months(lo, hi, closed=()):
    """The whole months with decisions in [lo, hi) that touch no closed period."""
    out = []
    for index in range(holdout._index(holdout._day(lo)[:7]), holdout._index(holdout._day(hi - 1)[:7]) + 1) if lo < hi else ():
        a, b = holdout._ms(holdout._month(index)), holdout._ms(holdout._month(index + 1))
        if not any(a < stop and start < b for start, stop in closed):
            out.append(holdout._month(index))
    return out


@lru_cache(maxsize=4)
def code(root):
    from tools import paths, replay_store

    # The calendar and the settings file count by what a month uses of them (seen), so a new line in either remakes nothing.
    names = [name for name in paths.TRADE_CODE if name not in ("announcements.csv", "config.py")]
    return replay_store.fingerprint(root, (*names, *paths.COMPASS_WORKER_CODE, "tools/rule_test.py", "tools/outcomes.py", *OWN))


@lru_cache(maxsize=4)
def own_code(root):
    from tools import replay_store

    return replay_store.fingerprint(root, ("engine/strategies/new_rules.py", "engine/market/new_inputs.py"))


def seen(month):
    """The announcements a month's decisions and labels can see (per kind the last one before, those in it and the next one),
    and the config values trades are made with."""
    import announcements
    import config

    lo, hi = holdout._ms(month), holdout._ms(holdout._month(holdout._index(month) + 2))
    return [{kind: times[max(0, bisect_right(times, lo) - 1):bisect_right(times, hi) + 1] for kind, times in announcements.current().items()},
            config.EXIT_RULES, config.EXIT_KEYS, config.AUTO_ORDER, config.BODEM, config.DEFAULTS["analyst"], config.DEFAULTS["risk"]]


def metric_basis(data, coin, month, span):
    """Verify the saved rank's listing span and the metric ZIPs this month can read."""
    from engine.learning import outcomes

    xi = outcomes.rs.xi
    window = xi.metric_window(data, coin)
    if window == (0, 0) or not isinstance(span, (list, tuple)) or any(type(ms) is not int for ms in span) or window != tuple(span):
        raise ValueError(f"{coin}: missing, invalid or changed listing evidence")
    lo, hi = outcomes.rs.candle_window((holdout._ms(month), outcomes._after(month)))
    first, last = max(window[0], lo - 3 * xi.DAY), min(window[1] - 1, hi)
    files = xi.metric_files(data, coin, (first, last)) if first <= last else []
    return {"listing": list(window), "metrics": {p.relative_to(data).as_posix(): xi.metric_digest(p) for p in files}}


def groups(actions):
    """The actions in two parts per month: the strategies that were here before, whose saved parts stay as they are, and the new ones."""
    from engine.strategies.new_rules import TRADED

    new = [spec for spec in actions if spec["strategy"] in TRADED]
    return [(mark, some) for mark, some in (("", [spec for spec in actions if spec["strategy"] not in TRADED]), (NEW, new)) if some]


def key(root, data, coin, month, span, actions, recipe, targets, *, basis=None):
    """What one saved part is made from."""
    from engine.learning import compass_replay
    from engine.learning.compass_producer_inputs import ARCHIVE_DATE

    if basis is None:
        basis = metric_basis(data, coin, month, span)
    index = holdout._index(month)
    near = [holdout._month(i) for i in range(index - 2, index + 2)]
    paths = [data / "klines" / compass_replay.minute_name(c, m) for c in sorted({coin, "BTCUSDT"}) for m in near]
    paths += [p for p in compass_replay.aux_paths(data, coin, include_metrics=False)
              if (date := ARCHIVE_DATE.search(p.name)) and date[1] in near]
    # Keep the existing size and time shortcut for candles and funding. The metric basis uses content digests.
    files = [[p.relative_to(data).as_posix(), p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.is_file()]
    made = [code(Path(root)), seen(month), ROWS, recipe, targets, coin, month, span, actions, files, basis]
    if any(mark for mark, _ in groups(actions)):   # these look back further, and read the premium and the weekly lists too
        from engine.market import new_inputs

        made += [own_code(Path(root)), new_inputs.stamps(data, coin, month, new_inputs.home(data))]
    return manifest.digest(made)[:20]


def write(path, arrays, *, expected=None):
    import numpy as np

    buffer = io.BytesIO()
    for name in (*FIELDS, "settled_net_bps") if "settled_net_bps" in arrays else FIELDS:
        np.save(buffer, arrays[name], allow_pickle=False)
    body = buffer.getvalue()
    sha = hashlib.sha256(body)
    if expected is not None and sha.hexdigest() != expected:
        raise ValueError(f"{path.name}: rebuilt bytes differ from the frozen history")
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, sha.digest() + body)
    return sha.hexdigest()


def read(path, sha256=None, *, with_digest=False):
    """A part is its own checksum and then its columns. A damaged or replaced one is refused."""
    import numpy as np

    body = path.read_bytes()
    if hashlib.sha256(memoryview(body)[32:]).digest() != body[:32] or sha256 not in (None, body[:32].hex()):
        raise ValueError(f"a saved history part is damaged or was replaced: {path.name}")
    buffer = io.BytesIO(body[32:])
    part = {name: np.load(buffer, allow_pickle=False) for name in FIELDS}
    if buffer.tell() < len(body) - 32:
        net = np.load(buffer, allow_pickle=False)
        if net.shape != part["ms"].shape or net.dtype.kind != "f" or not np.isfinite(net).all() or buffer.read(1):
            raise ValueError(f"invalid settled labels in {path.name}")
        part["settled_net_bps"] = net
    return (part, body[:32].hex()) if with_digest else part


def _part(root, data, coin, month, span, made, actions, recipe, targets, *, history_metrics, own_until=None):
    """The old rows of one coin and month: the round's own decision replay and labels, through the fit's own row rule."""
    import numpy as np

    from engine.decisions import round_decision, strategy_selector
    from engine.learning import compass_replay, entry_search, outcomes, round_booster, strategy_registry

    train, klines = root / "logs" / "training", data / "klines"
    universes = {PHASE: {month: {"coins": [coin], "listing": {coin: span}}}}
    ranges = entry_search._tuning_ranges(klines, universes)
    starts = [start for start, _ in ranges[PHASE][f"{coin}/{month}"]]
    units = []
    for exit_name in sorted({strategy_registry.storage_exit(e) for spec in actions if spec["strategy"] not in compass_replay.OWN for e in spec["allowed_exits"]}):
        names = sorted(name for name in made if name.split("/")[1:3] == [coin, outcomes.slug(exit_name)]
                       and name.rsplit("/", 1)[1].startswith(month + "_"))
        if [int(name.rsplit("/", 1)[1].split("_")[1]) for name in names] != starts:
            raise ValueError(f"no complete {exit_name} outcomes")
        units += [(name, outcomes._exact_file(train / name), None) for name in names]
    candles = {PHASE: {}}
    # Labels may run 14 days into the next month; nothing later is read, so the part is the same in every round.
    cutoff = holdout._ms(holdout._month(holdout._index(month) + 2))
    frozen = {"windows": {PHASE: [holdout._ms(month), outcomes._after(month)]}, "universes": universes, "units": {PHASE: units},
              "candles": candles, "calibration": outcomes.fs.calibrate(None), "ranges": ranges,
              "excluded": {"cmom": "not in the long history"},
              "decision_inputs": compass_replay.freeze_inputs(root, universes, candles, cutoff, targets,
                                                              data_dir=data, include_metrics=False)}
    if own_until is not None:   # one reading of the hours for all months of this job
        frozen["decision_inputs"]["own_until_ms"] = own_until
    source = entry_search._TuningSource(root, frozen, data_dir=data)
    replay = compass_replay.inputs(source, PHASE, actions, recipe, strategy_selector._round_label_records,
                                   check=lambda: None, history_metrics=history_metrics)
    roster = round_decision.actions_by_id(actions)
    codes = strategy_selector._round_action_codes(roster)
    # What each label was priced from. A published label: its own row of the exit file. A label the replay works out
    # again (EMA, native MTF): the candles of its decision, read as the replay reads them.
    fs, offset, unit = outcomes.fs, 5 + len(outcomes.bt.OUTCOME), {}
    for name, pin, _ in units:
        for r in outcomes._verified_unit_rows(train / name, pin):
            unit[r[0], r[2], name.split("/")[2]] = r[3], r[4] in outcomes.rs.STOPS, dict(zip(fs.AT, r[offset:-1]))
    archive = compass_replay.Archive(source, PHASE, history_metrics=history_metrics)
    bars = [bar for _, _, _, stop, on, off in archive.partitions()
            for bar in [b for b in archive.minutes(coin, month) if b["ts"] >= on] + archive.label_minutes(coin, month, stop, off)]
    costs, minute = fs.Costs(frozen["calibration"], coin, bars), {bar["ts"]: i for i, bar in enumerate(bars)}
    side, rows = round_decision.FEATURES.index("side"), {}
    for row in replay["rows"]:
        if (got := round_booster.labelled(row, roster, codes, sys.maxsize, ())) is None:
            continue
        (ms, _, number), vector, net = got
        signal = next(s for s in row["opportunity"]["signals"]
                      if (s["strategy"], s["settings_id"]) == (row["strategy"], row["settings_id"]))
        if row["strategy"] in compass_replay.RECHECK:
            fixed, stopped, at = (row["gross_bps"] - outcomes.COST - row["costs_bps"]["funding"],
                                  row["exit_evidence"]["exit"][2] in outcomes.rs.STOPS, costs.at(minute[ms] - 1))
        else:
            fixed, stopped, at = unit[row["strategy"], ms, outcomes.slug(strategy_registry.storage_exit(row["exit_variant"]))]
        # The proof inside every part: these numbers give back exactly the result the round's own replay priced.
        if (ms, number) in rows or fs.costs_of(frozen["calibration"], coin, at, vector[side], fixed, outcomes.COST,
                                               stopped)["net_sim_bps"] != net:
            raise ArithmeticError(f"a {row['strategy']} label cannot be priced again from its saved numbers")
        rows[ms, number] = (vector, fixed, stopped, [at[name] for name in fs.AT], row["label_end_ms"], row["available_ms"],
                            *(np.nan if signal[name] is None else signal[name] for name in ("range_bps", "dollar_volume")))
    order = sorted(rows)
    column = lambda i, kind: np.asarray([rows[k][i] for k in order], dtype=kind)   # noqa: E731
    return {"x": column(0, np.float32).reshape(len(order), len(round_decision.FEATURES)), "fixed": column(1, np.float64),
            "stop": column(2, bool), "at": column(3, np.float64).reshape(len(order), len(fs.AT)),
            "at_names": np.asarray(fs.AT, dtype=str), "coin": np.asarray(coin),
            "ms": np.asarray([ms for ms, _ in order], dtype=np.int64), "end": column(4, np.int64),
            "known": column(5, np.int64), "range": column(6, np.float64), "volume": column(7, np.float64),
            "action": np.asarray([number for _, number in order], dtype=np.int64),
            "actions": np.asarray([list(action) for action in sorted(codes, key=codes.get)], dtype=str).reshape(len(codes), 3)}


def price(part, keep, costs):
    """The net result of these rows under the round's own frozen costs: outcomes.fs.costs_of, as the exam and Demo."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES
    from engine.learning import outcomes

    coin, names, side = str(part["coin"]), part["at_names"].tolist(), FEATURES.index("side")
    return np.asarray([outcomes.fs.costs_of(costs, coin, dict(zip(names, part["at"][i].tolist())), float(part["x"][i, side]),
                                           float(part["fixed"][i]), outcomes.COST, bool(part["stop"][i]))["net_sim_bps"]
                       for i in keep.tolist()], dtype=np.float32)


def coin(job, *, expected_basis=None):
    """One coin in its own worker: for each month that lacks a part its two exit files, then the part. A month that
    fails is named and the rest goes on: one odd month never stops a round."""
    import numpy as np

    from engine.learning import compass_replay, outcomes, strategy_registry

    root, data, sym, wanted, actions, recipe, targets, *repair = job
    frozen = repair[0] if repair else {}
    outcomes.bc.KEEP = 8   # the next month reads three of its four months again, of the coin and of BTC
    root, data = Path(root), Path(data)
    train = root / "logs" / "training"
    exits = {strategy_registry.storage_exit(e) for spec in actions for e in spec["allowed_exits"]}
    control = {(spec["strategy"], spec["control_exit"]) for spec in actions}
    tally = {"units": {}, "made": 0, "reused": 0, "left": {}, "trades": {}, "metrics_missing": []}
    own_until = holdout._ms(holdout._month(holdout._index(max(wanted)) + 2))
    # The new strategies last: their months share one reading of the coin's hours.
    for mark, actions, month, span in [(mark, some, month, span) for mark, some in groups(actions) for month, span in sorted(wanted.items())]:
        if month in tally["left"] or frozen and mark + month not in frozen:
            continue
        where = f"{month} new strategies" if mark else month   # only these are left out then
        for again in (True, True, False):
            try:
                basis = metric_basis(data, sym, month, span)
            except (OSError, ValueError) as error:
                if again and isinstance(error, OSError):
                    continue
                tally["left"][where] = f"Binance input evidence: {error}"
                break
            if expected_basis is not None and basis != expected_basis[month]:
                tally["left"][where] = "listing or metrics differ from the planned worker inputs"
                break
            try:
                part_key = key(root, data, sym, month, span, actions, recipe, targets, basis=basis)
                path = train / HOME / sym / f"{mark}{month}_{part_key}.bin"
                name = path.relative_to(train).as_posix()
                frozen_name, expected_sha = frozen.get(mark + month, (name, None))
                if name != frozen_name:
                    tally["left"][where] = f"{frozen_name}: current inputs do not match the frozen history"
                    break
                try:
                    part, sha = read(path, expected_sha, with_digest=True)
                    made_new = False
                except (OSError, ValueError, EOFError):
                    series = outcomes.rs.xi.metrics(data, sym, expected_window=basis["listing"], pins=basis["metrics"])
                    risk = {name: rule for name, rule in outcomes.rules().items() if name in exits}
                    made = () if mark else outcomes.coin((str(data / "klines"), str(data), sym, {holdout._ms(month)}, str(train / outcomes.HOME),
                                                          risk), history_metrics=series)[1]["units"]
                    part = _part(root, data, sym, month, span, made, actions, recipe, targets, history_metrics=series,
                                 **({"own_until": own_until} if mark else {}))
                    made_new = True
                if metric_basis(data, sym, month, span) != basis:
                    raise OSError("listing or metrics changed while preparing the history part")
                if made_new:
                    sha = write(path, part, expected=expected_sha)
                tally["units"][name] = sha
                tally["made" if made_new else "reused"] += 1
                if not basis["metrics"] and month not in tally["metrics_missing"]:
                    tally["metrics_missing"].append(month)
                break
            except MemoryError:
                raise   # a wait for the whole job, not a fault of this month
            except Exception as error:   # noqa: BLE001  isolate a failed coin-month
                if again and (isinstance(error, OSError) or "changed" in str(error)):
                    continue
                absent_file = type(error) is ValueError and not (data / "klines" / compass_replay.minute_name(sym, month)).is_file()
                tally["left"][where] = str(error) if absent_file else f"error: {type(error).__name__}: {error}"[:300]
                break
        if where in tally["left"]:
            continue
        for number, count in enumerate(np.bincount(part["action"], minlength=len(part["actions"])).tolist()):
            strategy, _, exit_variant = part["actions"][number].tolist()
            if (strategy, exit_variant) in control:   # one trade is one signal with the strategy's own exit
                tally["trades"][strategy] = tally["trades"].get(strategy, 0) + count
    return sym, tally


def _make(jobs, cpus, train, check, done, why, *, planned=None):
    """Every job on this PC, a batch at a time; done and why are filled as it goes."""
    from tools import rule_test

    for start in range(0, len(jobs), 2 * cpus):
        check()
        batch = dict(sorted(jobs.items())[start:start + 2 * cpus])
        done.update(rule_test.replay_all(batch, cpus, train / rule_test.FAULTS, coin, why=why)[0])
        if any(reason.startswith(rule_test.DEFERRAL) for reason in why.values()):   # short of memory is a wait
            raise MemoryError(f"the long history waits for memory, finished parts are kept: {why}")
        if planned is None:   # restore every independent part of a frozen receipt
            continue
        # One odd month is named and skipped; many are a fault that must be seen, and early: this store takes hours.
        errors = [f"{name.split()[0]} {month}: {reason}" for name, tally in sorted(done.items())
                  for month, reason in tally["left"].items() if reason.startswith("error: ")]
        errors += [f"{name} (the whole year): {reason}" for name, reason in sorted(why.items()) for _ in jobs[name][3]]
        tried = len(errors) + sum(len(tally["units"]) for tally in done.values())
        if len(errors) >= 10 and (2 * len(errors) >= tried or 20 * len(errors) > planned):
            raise RuntimeError(f"{len(errors)} of the first {tried} old coin-months failed ({planned} planned), so this is a fault "
                               f"in the code or the data and not one odd month. The round stops; finished parts are kept. First: {errors[0]}")


def _listed(klines, through):
    """The coins a ranking may choose from, as the round's own ranking reads them."""
    from engine.learning import compass_inputs, entry_search, outcomes

    try:
        listing = entry_search._rank_listing(outcomes.bc.listed(klines), True)
    except ValueError as error:
        raise compass_windows.Deferred(f"old-history ranking needs shared listing evidence ({outcomes.bc.LISTINGS}): {error}") from error
    pending = compass_inputs.pending_pins(klines, listing, through)
    return {sym: listed for sym, listed in listing.items() if sym not in pending}


def prepare(root, windows, holdout_windows, recipe, frozen=None, *, cpus, check=lambda: None):
    """Select history or restore it exactly. A frozen receipt with any unresolved parts defers its dependent work."""
    from engine.decisions import strategy_selector
    from threading import Event, Thread

    from engine.learning import exit_evidence, outcomes, strategy_registry
    from tools.worker_farm import fit_work

    root = Path(root)
    data, train = root / "data", root / "logs" / "training"
    klines = data / "klines"
    receipt = frozen
    repair = None
    if frozen and "parts" in frozen:   # a resume: the round keeps the list it froze, also when a file it left out reads well now
        repair = {}
        for name, sha in frozen["parts"].items():
            check()
            try:
                read(train / name, sha)
            except (OSError, ValueError, EOFError):
                path = Path(name)
                repair.setdefault(path.parent.name, {})[path.name.split("_")[0]] = (name, sha)
        if not repair:
            return frozen
    if receipt is None:
        span = [holdout._ms(outcomes.START), compass_windows.learning_end(windows)]
        # Every strategy the engine has, on or off: switching one on later does not remake the store. Not the weekly
        # momentum strategy: its rank proof is not kept for old weeks.
        registry = strategy_registry.REGISTRY
        names = sorted(name for name in registry if name != "cmom")
        coins, left = {}, {}
        listing, gone = _listed(klines, span[1]), absent(train)
        for month in months(*span, holdout_windows[1:]):   # [0] is the unseen week, behind the train weeks
            check()
            try:   # the round's own rule: the 50 with the most volume the month before, among the coins listed then
                ranked = rank(klines, listing, month, gone)
            except (OSError, ValueError) as error:
                left[month] = str(error)
                continue
            left.update({f"{sym} in the ranking of {month}": why for sym, why in ranked.get("gaps", {}).items()})
            for sym in ranked["coins"]:
                coins.setdefault(sym, {})[month] = ranked["listing"][sym]
        receipt = {"half_life_days": RECIPE["half_life_days"], "span": span, "coins": coins, "recipe": recipe,
                   "actions": strategy_selector.round_actions({name: registry[name].baseline() for name in names},
                                                              allowed_exits={name: registry[name].exits for name in names}),
                   "targets": strategy_selector.exit_recipes({exit_evidence.CONTROL, exit_evidence.ALTERNATE,
                                                              *registry["ema"].exits}),
                   "left_out": left}
    # One job per coin and year (about 20 minutes), a few at a time: a pause or stop is seen between the batches.
    jobs = {}
    for sym, wanted in receipt["coins"].items():
        if repair is not None:
            wanted = {month: span for month, span in wanted.items() if {month, NEW + month} & repair.get(sym, {}).keys()}
        for year in sorted({month[:4] for month in wanted}):
            job = (str(root), str(data), sym, {month: span for month, span in wanted.items() if month[:4] == year},
                   receipt["actions"], receipt["recipe"], receipt["targets"])
            jobs[f"{sym} {year}"] = job if repair is None else (*job, repair[sym])
    done, why = {}, {}
    if repair is not None:
        _make(jobs, cpus, train, check, done, why)
        restored = {name: sha for tally in done.values() for name, sha in tally["units"].items()}
        unresolved = []
        for sym, months_to_restore in sorted(repair.items()):
            for month, (name, sha) in sorted(months_to_restore.items()):
                if restored.get(name) != sha:
                    job = f"{sym} {month.removeprefix(NEW)[:4]}"
                    reason = done.get(job, {}).get("left", {}).get(f"{month.removeprefix(NEW)} new strategies" if month.startswith(NEW) else month) or why.get(job, "part was not restored")
                    unresolved.append(f"{name} ({reason})")
        if unresolved:
            raise compass_windows.Deferred("frozen history could not be restored. Fit and verdict withheld. " + " | ".join(unresolved))
        return frozen
    finished = Event()   # the PCs make parts from the far end of the list; the pass here reuses what it finds
    # The PCs have neither the premium files nor the daily files of all coins: the new strategies' parts are made here.
    pcs = Thread(target=fit_work.offer, args=(root, data, [(*job[:4], groups(job[4])[0][1], *job[5:]) for _, job in sorted(jobs.items())], finished), daemon=True)
    pcs.start()
    try:
        _make(jobs, cpus, train, check, done, why, planned=sum(len(job[3]) for job in jobs.values()))
    finally:
        finished.set()
        pcs.join()
    left = {f"{name.split()[0]} {month}": reason for name, tally in sorted(done.items()) for month, reason in tally["left"].items()}
    left.update({f"{name} (the whole year)": f"error: {reason}" for name, reason in sorted(why.items())})
    left.update({f"{name.split()[0]} {month} metrics": "no Binance metrics archives in the input window"
                 for name, tally in sorted(done.items()) for month in tally["metrics_missing"]})
    trades = {}
    for tally in done.values():
        for strategy, count in tally["trades"].items():
            trades[strategy] = trades.get(strategy, 0) + count
    saved_skips = {name: reason for name, reason in receipt["left_out"].items() if not name.endswith(" metrics")}
    return {**receipt, "left_out": {**saved_skips, **left}, "trades": dict(sorted(trades.items())),
            "parts": dict(sorted((name, sha) for tally in done.values() for name, sha in tally["units"].items()))}


def opened(receipt, train, costs, actions, until_ms, filters=None):
    """The saved years of a round, ready to learn from. Every fit of the round uses this one: each trade is priced once, with the
    round's own frozen costs, and counted once for the lessons. filters: the entry filters per strategy the winners list may choose
    from (lessons.filters_of); None: a model without a winners list."""
    from engine.learning import lessons

    return {**receipt, "home": train, "costs": costs, "nets": {}, "filters": filters, "days": lessons.book(actions, until_ms, filters)}


def taught(history, *, round_id, actions, deadline_ms, cutoff_ms, obey=True):
    """What was learned from all that was known before deadline_ms, as the exam, Demo and Live read it (strategy_selector
    .load_round): the model with the lessons proven by then, and those lessons. It decides only after cutoff_ms."""
    from engine.decisions import round_decision
    from engine.learning import lessons

    filters, listing = history.get("filters"), {}
    if filters is None:
        booster, said = fit(history, actions=actions, deadline_ms=deadline_ms)
    else:   # the list first, then a model of the trades on that list alone
        counted(history, actions=actions, deadline_ms=deadline_ms)
        got = lessons.winners(history["days"], actions, deadline_ms)
        booster, said = fit_list(history, actions=actions, deadline_ms=deadline_ms, listed=got["list"])
        listing = {"winners": {"filters": filters, "list": got["list"], "every": said["every"]}}
    learned = lessons.learn(history["days"], actions, deadline_ms)
    if listing:
        learned["winners"] = {**got, "every": said["every"], "rows": said["rows"]}
    return _frozen({"schema": 1, "lineage": "lightgbm", "round_id": round_id, "cutoff_ms": cutoff_ms, "validation_start_ms": deadline_ms - RECIPE["stop_weeks"] * evidence.WEEK_MS,
                    "margin_bps": said["margin_bps"], "actions": actions, "model_text": booster.model_to_string(),
                    "features": list(round_decision.FEATURES), "exit_findings": lessons.obeyed(learned) if obey else [],
                    **listing,
                    "fit_rows": said["rows"], "validation_rows": said["stop_rows"], "backend": said["backend"],
                    "history": {"rows": said["rows"], "half_life_days": RECIPE["half_life_days"], "trees": said["trees"],
                                "through": holdout._day(deadline_ms - 1)[:7]}}), learned


def teach_month(history, fixed, round_id, first, *, obey, settled=False):
    """Reuse the pinned policy recipe. A settled result is usable strictly before the first instant of the month."""
    return taught(history, round_id=round_id, actions=fixed["actions"], deadline_ms=first if settled else first - 1,
                  cutoff_ms=first - 1, obey=obey)[0]


def filters_in(policy):
    """The entry filters a model's winners list was chosen from: learning on renews the list from the same ones."""
    return (policy.get("winners") or {}).get("filters")


def without_lessons(policy):
    return _frozen({**{name: value for name, value in policy.items() if name != "model_version"}, "exit_findings": []})


def for_research(policy):
    """The mark goes with the model itself, so what Demo publishes can never be taken for a Live model (tools/live_models.py)."""
    return _frozen({**{name: value for name, value in policy.items() if name != "model_version"}, "research": True})


def _frozen(body):
    body = json.loads(json.dumps(body, allow_nan=False))
    return {**body, "model_version": manifest.digest(body)}


def later(root, old, ranked, until_ms, *, cpus, check=lambda: None):
    """The old years with every whole month up to until_ms behind them: the round's own months (ranked: its frozen coins) and
    those after them. The parts it makes are the ones later rounds read."""
    root = Path(root)
    klines, train = root / "data" / "klines", root / "logs" / "training"
    listing, gone, coins, behind, left = _listed(klines, until_ms), absent(train), {}, {}, dict(old["left_out"])
    ranked = {month: row for month, row in ranked.items() if holdout._ms(month) < until_ms}
    after = holdout._ms(holdout._month(holdout._index(max(ranked)) + 1)) if ranked else old["span"][1]
    for month in months(after, until_ms):
        try:
            new_rank = rank(klines, listing, month, gone)
        except (OSError, ValueError) as error:
            left[month] = str(error)
            continue
        behind[month] = new_rank["listing"]
        left.update({f"{sym} in the ranking of {month}": reason for sym, reason in new_rank.get("gaps", {}).items()})
    for sym, wanted in old["coins"].items():
        coins[sym] = {month: span for month, span in wanted.items() if month not in ranked}
    for month, listed in {**{month: row["listing"] for month, row in ranked.items()}, **behind}.items():
        for sym, span in listed.items():
            coins.setdefault(sym, {})[month] = span
    receipt = {**{name: value for name, value in old.items() if name not in ("parts", "trades")}, "coins": coins,
               "span": [old["span"][0], until_ms], "left_out": left}
    return prepare(root, None, None, None, receipt, cpus=cpus, check=check)


def refit(root, policy, old, ranked, archive_ms, costs, *, round_id, cpus, check=lambda: None):
    """A model that passed its exam, fitted once more on everything up to archive_ms with the same recipe, strategies, settings and
    exits; with lessons when it had them, and with its winners list renewed when it had one. No exam follows."""
    actions = policy["actions"]
    history = later(root, old, ranked, archive_ms, cpus=cpus, check=check)
    history = opened(history, Path(root) / "logs" / "training", costs, actions, archive_ms, filters_in(policy))
    new, learned = taught(history, round_id=round_id, actions=actions, deadline_ms=archive_ms, cutoff_ms=archive_ms,
                                       obey=bool(policy["exit_findings"]))
    if silent := {name for name, got in learned["strategies"].items() if not got["trades"]}:
        raise ValueError(f"no trade to learn from for {', '.join(sorted(silent))}, which the model may trade")
    if filters_in(policy) and not new["winners"]["list"]:
        raise ValueError("no strategy is on the winners list any more with everything known up to today")
    if not filters_in(policy) and new["fit_rows"] <= policy["fit_rows"]:   # a renewed list has its own number of trades
        raise ValueError(f"only {new['fit_rows']:,} trades up to today, while the exam's model learned from {policy['fit_rows']:,}")
    body = {name: value for name, value in new.items() if name != "model_version"}
    return _frozen({**body, "refit_of": policy["model_version"], "history": {**new["history"], "left_out": history["left_out"]}})


def select(part, roster, codes, span, deadline_ms):
    """The rows of one part a fit may learn from, and their action codes in this round: decided in span, and with a result
    that was known before deadline_ms."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES
    from engine.learning.strategy_registry import DEFAULTS, accepts

    by_strategy = {spec["strategy"]: spec for spec in roster.values()}
    if len(by_strategy) != len(roster):
        raise ValueError("the long history needs one setting per strategy")
    number, picky = [], {}
    for i, (strategy, _, exit_variant) in enumerate(part["actions"].tolist()):
        spec = by_strategy.get(strategy)
        number.append(-1 if spec is None else codes.get((strategy, spec["settings_id"], exit_variant), -1))
        if spec and (wanted := dict(DEFAULTS) | spec["parameters"]) != dict(DEFAULTS):
            picky[i] = wanted
    number = np.asarray([*number, -1])[part["action"]]
    ms, end, known = part["ms"], part["end"], part["known"]
    keep = np.flatnonzero((number >= 0) & (ms >= span[0]) & (ms < span[1]) & (ms <= end) & (end <= known) & (known < deadline_ms))
    if picky:   # without a filter every signal counts, as strategy_registry.accepts has it
        keep = keep[[(wanted := picky.get(int(part["action"][i]))) is None
                     or accepts(wanted, float(part["range"][i]), float(part["volume"][i]), float(part["x"][i, FEATURES.index("oi_1h_pct")]))
                     for i in keep.tolist()]]
    return keep.astype(np.int32), number[keep].astype(np.float32)   # held for every part: small


def priced(history, name, part, roster, codes):
    """The result of every row this round may use, after its own costs: worked out and counted for the lessons once per part."""
    import numpy as np

    from engine.decisions import round_decision, strategy_selector
    from engine.learning import lessons

    nets = history["nets"]
    if name not in nets:
        whole, _ = select(part, roster, codes, (0, sys.maxsize), sys.maxsize)
        nets[name] = np.full(len(part["ms"]), np.nan, dtype=np.float32)
        nets[name][whole] = price(part, whole, history["costs"])
        also = ()
        if history.get("filters") is not None:   # the other exits too, after the same costs, for the winners list
            wide = round_decision.actions_by_id(history["days"]["actions"])
            every, _ = select(part, wide, strategy_selector._round_action_codes(wide), (0, sys.maxsize), sys.maxsize)
            also = np.setdiff1d(every, whole)
            nets[name][also] = price(part, also, history["costs"])
        lessons.add(history["days"], part, whole, nets[name], also=also)
    return nets[name]


def counted(history, *, actions, deadline_ms):
    """Every trade of the saved years counted per strategy, market and setting, before anything is learned from them."""
    from engine.decisions import round_decision, strategy_selector

    roster = round_decision.actions_by_id([{**spec, "allowed_exits": [spec["control_exit"]]} for spec in actions])
    codes, settled = strategy_selector._round_action_codes(roster), history.get("settled", False)
    if settled:
        cutoffs = _settled_books(history, actions, deadline_ms)
    for name, sha in history["parts"].items():
        if settled:
            part = read(Path(history["home"]) / name, sha)
            _count_settled(history, history["settled_part"](name, part, cutoffs), roster, codes, cutoffs)
        elif name not in history["nets"]:
            priced(history, name, read(Path(history["home"]) / name, sha), roster, codes)


def _cutoffs(deadline_ms):
    """Where the last held-back weeks start, where the two years of proof start, and the end."""
    from engine.learning import lessons

    return deadline_ms - RECIPE["stop_weeks"] * evidence.WEEK_MS, deadline_ms - lessons.PROOF_WEEKS * evidence.WEEK_MS, deadline_ms


def _settled_books(history, actions, deadline_ms):
    from engine.learning import lessons

    if not callable(history.get("settled_part")):
        raise ValueError("settled history needs independent close and funding evidence")
    cutoffs, filters = _cutoffs(deadline_ms), history.get("filters")
    history["days"] = {**lessons.book(actions, deadline_ms, filters),
                       "discovery": lessons.book(actions, max(cutoffs[1], lessons.FIRST * lessons.DAY_MS), filters)}
    return cutoffs


def _count_settled(history, views, roster, codes, cutoffs):
    import numpy as np

    from engine.learning import lessons

    controls = {(*identity, spec["control_exit"]) for identity, spec in roster.items()}
    for book, view, cutoff in ((history["days"]["discovery"], views[1], cutoffs[1]), (history["days"], views[2], cutoffs[2])):
        whole, _ = select(view, roster, codes, (history["span"][0], cutoff), cutoff)
        lessons.add(book, view, whole, view["settled_net_bps"].astype(np.float32), controls=controls)


def inputs(x, numbers):
    """Saved rows as the fit reads them, with this round's action codes."""
    import numpy as np

    from engine.decisions.round_decision import FEATURES

    x = x.astype(np.float64)   # LightGBM 4.7 takes these batches as double only
    x[:, [i for i, name in enumerate(FEATURES) if name in SHARED]] = np.nan
    x[:, FEATURES.index("expected_cost_bps")] = np.nan   # the saved rows know the costs before they were measured, the exam and Demo the measured ones
    x[:, -1] = numbers
    return x


def beside_the_day(nets, ms, kinds, weight, *, level):
    """Each result without what all trades of its day and kind made together. What is left is what one signal did better than the others,
    the only thing a choice between signals can learn from. It is no profit yet. level: put the mean of them all back, for a model without
    a winners list; with one, round_decision.decide adds the average of the trade's own line, never that of all lines and years."""
    import numpy as np

    _, group = np.unique(ms // 86_400_000 * 100_000 + kinds, return_inverse=True)
    nets = nets.astype(np.float64)
    mean = np.bincount(group, nets * weight) / np.bincount(group, weight)
    return (nets - mean[group] + (np.average(nets, weights=weight) if level else 0.0)).astype(np.float32)


def fit_list(history, *, actions, deadline_ms, listed):
    """The one fit, on the trades of the winners list alone. A list with too little to learn from (fewer trees than teaching.TREES) is not
    thrown away: said["every"] tells why the model takes every signal on it. An empty list has nothing to learn and never trades."""
    import lightgbm as lgb
    import numpy as np

    from engine.decisions.round_decision import FEATURES
    from engine.learning import teaching
    from engine.learning.compass_backend import resolve_backend

    said = {"rows": 0, "stop_rows": 0, "margin_bps": RECIPE["margin_bps"], "backend": resolve_backend("cpu", False).provenance}
    if listed:
        booster, said = fit(history, actions=actions, deadline_ms=deadline_ms, listed=listed)
        if said["trees"] >= teaching.TREES:
            return booster, {**said, "every": None}
    nothing = lgb.Dataset(np.zeros((2, len(FEATURES))), [0.0, 0.0], feature_name=list(FEATURES))
    return lgb.train({"objective": "regression", "verbose": -1, "num_threads": 1}, nothing, num_boost_round=1), {
        **said, "trees": 0, "every": f"{said['rows']:,} trades are too few to learn which moments are better" if listed else None}


def fit(history, *, actions, deadline_ms, listed=None):
    """The one fit. Learns from the saved rows decided before deadline_ms whose result was known by then, without the last stop
    weeks. LightGBM's own dataset is filled part by part, so one part at a time is in memory beside it. listed: only the trades of
    these lines of the winners list; counted() has counted everything already."""
    import lightgbm as lgb
    import numpy as np

    from engine.decisions import round_decision, strategy_selector
    from engine.learning import lessons
    from engine.learning import train_all_strategies as ta
    from engine.learning.compass_backend import resolve_backend

    settled = history.get("settled", False)
    roster = round_decision.actions_by_id(actions)
    codes, names = strategy_selector._round_action_codes(roster), list(round_decision.FEATURES)

    class Rows(lgb.Sequence):
        batch_size, held = 65_536, (None, None)

        def __init__(self, count, load):
            self.count, self.load = count, load

        def __len__(self):
            return self.count

        def __getitem__(self, index):
            if Rows.held[0] is not self:
                Rows.held = self, self.load()
            return Rows.held[1][index]

    stop = deadline_ms - RECIPE["stop_weeks"] * evidence.WEEK_MS
    start = history["span"][0]
    if settled:
        cutoffs = _settled_books(history, actions, deadline_ms) if listed is None else _cutoffs(deadline_ms)
    learn, watch, side = ([], [], [], []), ([], [], [], []), names.index("side")
    for name, sha in history["parts"].items():
        path = Path(history["home"]) / name
        part = read(path, sha)
        if settled:
            early, _, late = views = history["settled_part"](name, part, cutoffs)
            if listed is None:
                _count_settled(history, views, roster, codes, cutoffs)
        else:
            early = late = part
            nets = priced(history, name, part, roster, codes)
        mine = None if listed is None else lessons.on_the_list(part, listed)
        for (rows, results, when, kinds), view, first, cutoff in ((learn, early, start, stop), (watch, late, stop, deadline_ms)):
            keep, numbers = select(view, roster, codes, (first, cutoff), cutoff)
            if mine is not None:
                keep, numbers = keep[mine[keep]], numbers[mine[keep]]
            if not len(keep):
                continue

            def load(path=path, sha=sha, keep=keep, numbers=numbers):
                return inputs(read(path, sha)["x"][keep], numbers)

            rows.append(Rows(len(keep), load) if rows is learn[0] else load().astype(np.float32))
            results.append(view["settled_net_bps"][keep].astype(np.float32) if settled else nets[keep])
            when.append(view["ms"][keep])
            kind = (view["x"][keep, side] > 0).astype(np.int64)   # the direction, and with a list the line too: its level is added later, once
            kinds.append(kind if listed is None else kind + 2 * (lessons.markets_of(view)[0][keep] + len(lessons.MARKETS) * numbers.astype(np.int64)))
    if not learn[0] or not watch[0] and listed is None:
        raise ValueError("the old years hold no trade to learn from, or none in the last weeks that are held back")
    stamps, backend = np.concatenate(learn[2]), resolve_backend("cpu", False)
    weight = ta.recent_weight(stamps, np.ones(len(stamps), dtype=bool), RECIPE["half_life_days"])
    try:
        results = beside_the_day(np.concatenate(learn[1]), stamps, np.concatenate(learn[3]), weight, level=listed is None)
        dfit = lgb.Dataset(learn[0], results, weight=weight, feature_name=names, categorical_feature=[names.index("round_action")])
        dstop = []   # it decides nothing, so a list without a trade in the last weeks still learns
        if watch[0]:   # whole in memory: filled part by part it would get weight zero from the first set (LightGBM 4.7)
            held_back = beside_the_day(np.concatenate(watch[1]), np.concatenate(watch[2]), np.concatenate(watch[3]), np.ones(sum(map(len, watch[1]))),
                                       level=listed is None)
            dstop = [lgb.Dataset(np.concatenate(watch[0]), held_back, reference=dfit)]
        booster = backend.train({**ta.PARAMS, "num_leaves": RECIPE["leaves"], "lambda_l2": RECIPE["shrink"]}, dfit,
                                num_boost_round=RECIPE["trees"], valid_sets=dstop)
    except Exception as error:   # LightGBM reports a full memory under its own error name: a wait, as in the store
        if "alloc" not in str(error).lower() and "memory" not in str(error).lower():
            raise
        raise MemoryError(f"the fit ran out of memory: {error}") from error
    return booster, {"rows": len(stamps), "stop_rows": int(sum(map(len, watch[1]))), "trees": booster.best_iteration or booster.num_trees(),
                     "margin_bps": RECIPE["margin_bps"], "backend": backend.provenance}


def fetch(root, *, opener=None, pause=0.5, now_ms=None):
    """Bring in the old files the ranking and the parts need, from the public Binance archive, with the round's own
    checked downloader. Only files that are not there are written; nothing is replaced. Run it again to continue."""
    from engine.learning import compass_inputs, compass_producer_inputs, compass_round, entry_search, outcomes

    binance = compass_inputs.binance
    root = Path(root)
    data = root / "data"
    klines = data / "klines"
    cutoff = holdout._ms(holdout._day(int(time.time() * 1000) if now_ms is None else now_ms)[:7])   # whole months only
    listing = entry_search._rank_listing(json.loads((klines / outcomes.bc.LISTINGS).read_bytes()), True)
    pending = compass_inputs.pending_pins(klines, listing, cutoff)
    listing = {name: span for name, span in listing.items() if name not in pending}
    # A file an unfinished round has pinned is never written, also when it is gone from disk.
    pinned = {name for folder in (root / compass_round.HOME).glob("*") if not (folder / "completed.json").exists()
              for name in (compass_round.read(folder / compass_producer_inputs.RECEIPT) or {}).get("files", {})}
    report = {"fetched": 0, "missing_at_source": {}, "months_not_ranked": {}, "ranked_with_gaps": {}, "stopped": None}
    asked = set()

    def want(sym, kind, month, on, off):
        url = binance.file_url("um", sym, kind, month)
        path = compass_inputs.archive_folder(data, sym, kind) / url.rsplit("/", 1)[1]
        name = path.relative_to(data).as_posix()
        if name in asked or name in pinned or path.exists() or outcomes._after(month) > cutoff:
            return
        asked.add(name)
        if shutil.disk_usage(data).free < KEEP_FREE:
            raise OSError("less than 40 GB free")
        state, digest = compass_inputs._fetch(opener or binance.http_open, lambda: None, url, path, compass_inputs._archive_args(
            sym, kind, month, holdout._ms(month), outcomes._after(month), on, off))
        if digest:
            report["fetched"] += 1
        else:
            report["missing_at_source"][name] = state
        time.sleep(pause)

    try:
        for month in months(holdout._ms(outcomes.START), cutoff):
            previous, prior, lo = entry_search._rank_period(month)
            for sym, on, off, _ in entry_search._rank_candidates(listing, prior, lo):
                want(sym, "1d", previous, on, off)
            try:   # skip named source gaps and bad local archives, but wait for an unverified download
                ranked = rank(klines, listing, month, {name for name, state in report["missing_at_source"].items()
                                                       if state in SOURCE_GAP})
            except ValueError as error:
                report["months_not_ranked"][month] = str(error)
                continue
            if "gaps" in ranked:
                report["ranked_with_gaps"][month] = ranked["gaps"]
            following = holdout._month(holdout._index(month) + 1)
            needs = set(entry_search._compass_archive_months({"windows": {PHASE: [lo, outcomes._after(month)]},
                                                              "months": {month: ranked}}))
            needs |= {(sym, following, on, off, month) for sym, (on, off) in ranked["listing"].items() if holdout._ms(following) < off}
            for sym, needed, on, off, _ in sorted(needs):
                for kind in (*outcomes.bc.DAY_BARS, binance.FUNDING):
                    want(sym, kind, needed, on, off)
    except OSError as error:
        report["stopped"] = str(error)
    atomic_write(root / "logs" / "training" / HOME / "fetch-report.json", json.dumps(report, indent=1, sort_keys=True))
    return report


def main(argv=None):
    import argparse

    from tools.paths import BOT

    parser = argparse.ArgumentParser(description="Fetch the old files the long history needs. Writes only new files.")
    parser.add_argument("command", choices=["fetch"])
    parser.add_argument("--root", type=Path, default=BOT)
    args = parser.parse_args(argv)
    if os.name == "nt":   # idle priority: Live, Demo and a round go first
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x40)
    from engine.core import runlock

    guard = runlock.acquire(args.root / "logs" / "training" / "fit_history.lock")   # one fetch at a time
    if guard is None:
        print("another fetch is running")
        return 1
    try:
        report = fetch(args.root)
    finally:
        runlock.release(guard)
    print(f"fetched {report['fetched']}, missing at the source {len(report['missing_at_source'])}, months that cannot "
          f"be ranked yet {len(report['months_not_ranked'])}" + (f", stopped: {report['stopped']}" if report["stopped"] else ""))
    return 1 if report["stopped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
