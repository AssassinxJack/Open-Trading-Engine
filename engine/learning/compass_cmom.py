"""Compass CMOM evidence generated from the same closed archive inputs for replay and Demo."""

from functools import lru_cache
from itertools import batched
import math
from pathlib import Path

from engine.learning import holdout, manifest
from engine.market import binance_candles as bc, cmom_daily
from engine.strategies import cmom, model_entries

RULE = "prior-closed-month-quote-volume-top-50/weekly-cmom-21d-v1"
# How many coins generate() works out at once; the round sets it. Not an argument: entry_search.py stands between the two and is
# in the key of the saved old years, which would all be made again.
CPUS = 1


class RankUnavailable(ValueError):
    pass


def monday(decision):
    week = decision - cmom.DELAY
    return (week - cmom.MONDAY) % cmom.WEEK == 0


def weekly(klines, listing, cohort, decision, read=None, *, daily=None):
    """Pin only the preceding 21 UTC days and listing eligibility at the Monday signal."""
    if not monday(decision):
        raise RankUnavailable("outside the eligible CMOM decision window")
    week = decision - cmom.DELAY
    start = week - cmom.LOOKBACK * cmom.DAY
    daily = daily or cmom_daily.ClosedDays(klines, decision, read or _daily)
    inputs, complete = {}, {}
    for coin in cohort["coins"]:
        on, off = listing[coin]
        if on > start or off <= decision:
            inputs[coin] = None
            continue
        days = []
        for stamp in range(start, week, cmom.DAY):
            try:
                o, c, volume, _ = daily(coin, stamp)
            except ValueError as error:
                raise RankUnavailable(str(error)) from error
            days.append({"ts": stamp, "o": o, "c": c, "vol": volume})
        inputs[coin] = [[b["ts"], b["o"], b["c"], b["vol"]] for b in days]
        complete[coin] = days
    sides = model_entries.cmom_sides(complete, week)
    return {"rule": RULE, "decision_ms": decision, "lookback": [start, week],
            "month": holdout._day(decision)[:7], "universe": list(cohort["coins"]),
            "universe_pin": cohort["rank_evidence"], "lookback_pin": manifest.digest(inputs),
            "sides": {coin: 1 if side == model_entries.LONG else -1 for coin, side in sides.items()}}


_daily = cmom_daily.archive_rows


def month_rank(klines, listing, decision, daily):
    from engine.learning.entry_search import _archived_rank

    listing = cmom_daily.listing_spans(listing, allow_unsupported=True)
    return _archived_rank(klines, listing, holdout._day(decision)[:7], read_daily=daily)


def _decision_rank(klines, decision, read, cohort=None, *, require_receipt=False):
    listing, coverage = cmom_daily.decision_listing(klines, decision, require_receipt=require_receipt)
    coverage = coverage or {}
    # A cached archive from another cutoff could hide a missing or corrected pinned input.
    daily = cmom_daily.ClosedDays(klines, decision, _daily if coverage else read,
                                 cached_through=coverage.get("updated_ms"),
                                 sources=coverage.get("inputs", {}).get("sources"))
    ranked = month_rank(klines, listing, decision, daily)
    proof = weekly(klines, ranked["listing"], ranked, decision, daily=daily)
    if coverage and coverage.get("rank_pin") != manifest.digest(proof):
        raise RankUnavailable("the prepared CMOM rank changed. Check the listing and candle sources")
    if cohort is not None:
        # A prepared week must agree with the historical cohort already pinned for this phase.
        if weekly(klines, cohort["listing"], cohort, decision, daily=daily) != proof:
            raise RankUnavailable("the prepared CMOM rank differs from the historical cohort")
    return proof


def ranks(klines, windows, universes=None):
    """Use exactly each decision month's historical cohort, before checking who can trade."""
    klines = Path(klines)
    read = lru_cache(maxsize=2048)(_daily)
    phases = {}
    for phase, (lo, hi) in windows.items():
        proofs = {}
        for week in cmom.mondays(lo - cmom.DELAY, hi - cmom.DELAY):
            decision = week + cmom.DELAY
            try:
                cohort = (universes[phase][holdout._day(decision)[:7]] if universes is not None
                          else None)
                if cohort is None:
                    proof = _decision_rank(klines, decision, read)
                else:
                    try:
                        proof = weekly(klines, cohort["listing"], cohort, decision, read)
                    except RankUnavailable as error:
                        if not isinstance(error.__cause__, cmom_daily.MissingDay):
                            raise
                        proof = _decision_rank(klines, decision, read, cohort)
                proofs[str(decision)] = proof
            except (OSError, ValueError, KeyError, TypeError) as error:
                proofs[str(decision)] = {"decision_ms": decision, "reason": str(error)}
        phases[phase] = proofs
    return phases


def demo_rank(root, cutoff, at):
    """Verify the rank prepared before the cutoff during the actionable Monday minute."""
    if not monday(cutoff):
        return None, None
    if not cutoff <= at < cutoff + cmom.M1:
        return None, "outside the live CMOM decision minute"
    try:
        klines = Path(root) / "data/klines"
        return _decision_rank(klines, cutoff, _daily, require_receipt=True), None
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, f"CMOM archive proof unavailable ({error})"


def proven_side(proof, coin, cutoff):
    if (isinstance(proof, dict) and proof.get("rule") == RULE and proof.get("decision_ms") == cutoff
            and monday(cutoff) and proof.get("month") == holdout._day(cutoff)[:7]
            and proof.get("lookback") == [cutoff - cmom.DELAY - cmom.LOOKBACK * cmom.DAY, cutoff - cmom.DELAY]
            and all(isinstance(proof.get(name), str) and len(proof[name]) == 64
                    for name in ("universe_pin", "lookback_pin"))
            and isinstance(proof.get("sides"), dict) and isinstance(proof.get("universe"), list)
            and coin in proof["universe"]):
        side = proof["sides"].get(coin)
        if type(side) is int and side in (-1, 1):
            return side
    return None


def demo_matches(root, proof, coin, cutoff, observed, side):
    """Revalidate a past Demo decision's own receipt before its settled label can enter a fit."""
    if side not in (-1, 1) or proven_side(proof, coin, cutoff) != side:
        return False
    expected, _ = demo_rank(root, cutoff, observed)
    return expected == proof


def minute_pins(klines, windows, proofs):
    """Pin minute archives used to generate or settle decisions, including cross-month tails."""
    from engine.learning.outcomes import _exact_file, tm

    files = lru_cache(maxsize=None)(lambda coin: bc.files(klines, coin, "1m"))
    content = lru_cache(maxsize=None)(lambda path: _exact_file(path)[3])
    phases = {}
    for phase, receipts in proofs.items():
        paths = set()
        for proof in receipts.values():
            decision = proof["decision_ms"]
            hi = min(windows[phase][1], decision + tm.TAIL + tm.M1)
            for coin in proof.get("sides", ()):
                paths.update(path for start, path in files(coin)
                             if start < hi and start + bc.MONTH_MS > decision - tm.WARM)
        phases[phase] = {path.relative_to(klines).as_posix(): content(path) for path in sorted(paths)}
    return phases


def _trades(data, coin, decision, side, hi, calibration, src, inputs, config, risks):
    """Run the existing desk CMOM entry and each of its fixed published exit variants."""
    from engine.decisions import round_decision
    from engine.learning import outcomes, strategy_registry
    from tools import rule_test as rt

    tm, bt, fs = outcomes.tm, outcomes.bt, outcomes.fs
    klines = data / "klines"
    bars = bc.load(klines, coin, "1m", decision - tm.WARM, min(hi, decision + tm.TAIL + tm.M1))
    if len(bars) <= bt.WINDOW + 2:
        return None
    c5 = bt.to_5m(bars)
    action = model_entries.LONG if side == 1 else model_entries.SHORT
    signals = model_entries.historical(bars, c5, ("cmom",), {"cmom": [(decision, decision + 1)]},
                                      [(decision, action)], bt.WINDOW, config.min_score, outcomes.COST)["cmom"]
    if not signals:
        return None
    signal, = signals
    i = signal["i"]
    # The liquidities are based on the same closed minutes used to form the signal.
    prefix = bars[i - bt.WINDOW + 1:i + 1]
    if len(prefix) != bt.WINDOW or any(b["ts"] != decision - (len(prefix) - j) * tm.M1
                                       for j, b in enumerate(prefix)):
        return None
    span, volume = strategy_registry.market_features(prefix)
    features = tm.assist.features(bars[max(0, i - tm.assist.HISTORY + 1):i + 1], action, signal["raw"])
    if features is None or not all(map(math.isfinite, (span, volume))):
        return None
    far = tm.far_levels(klines, coin, through_ms=min(hi, decision + tm.TAIL + tm.M1))
    costs = fs.Costs(calibration, coin, bars).at(i)
    # Use the normal tape's feature join while projecting only decision-time columns.
    # Its outcome fields are placeholders here. Settled arms are attached separately below.
    unknown = float("nan")
    lean = len(tm.assist.FEATURES) - len(tm.assist.EXTRA)
    row = {"x": features[:lean], "decision_ms": decision, "label_end_ms": None, "net_bps": unknown,
           "reason": "", "at": costs, "outcome": [unknown] * len(bt.OUTCOME),
           "ahead": [unknown] * len(outcomes.rs.FORWARD)}
    values = rt.joined(coin, "cmom", row, inputs, src, {}, calibration, outcomes.COST)
    if values is None:
        return None
    joined = dict(zip(rt.COLUMNS, values, strict=True))
    causal = {"strategy": "cmom", "symbol": coin, "decision_ms": decision,
              **{k: round_decision.number(float(joined[k])) if joined.get(k) else None
                 for k in (*round_decision.SIGNAL_INPUTS, "btc_wild")}}
    labels = {}
    for exit_id, risk in risks.items():
        trade, _ = tm.replay_signal(bars, c5, signal, {"risk": risk}, outcomes.COST, outcomes.FUNDING,
                                    far, src["funding"], incomplete_ok=True)
        if not tm.complete_outcome(trade):
            continue
        end = tm.label_end(trade)
        if not holdout.label_allowed(decision, end) or end >= hi or trade["reason"] in outcomes.UNFINISHED:
            continue
        reason = trade["reason"]
        net = fs.costs_of(calibration, coin, costs, side, trade["net_bps"], outcomes.COST,
                          stop=reason in outcomes.rs.STOPS)["net_sim_bps"]
        if not math.isfinite(net):
            continue
        labels[exit_id] = [end, net, reason]
    return {"signal": causal, "liquidity": [span, volume], "labels": labels}


def _coin(job):
    """One coin's picks, its sources read once: all years of its order books, minutes, funding and open interest."""
    from engine.learning import outcomes
    from tools import rule_test as rt

    data, coin, picks, calibration, shared, config, risks = job
    src, inputs = outcomes.tm.sources(data / "klines", coin, data, shared), rt.coin_inputs(data, coin)
    return coin, {"picks": len(picks), "units": [_trades(data, coin, *pick, calibration, src, inputs, config, risks) for pick in picks]}


def generate(root, windows, universes, calibration, *, check=lambda: None, data_dir=None):
    """Freeze replay evidence in the Compass source checkpoint, with its exact rank receipts."""
    from engine.learning import compass_preflight, outcomes, strategy_registry
    from tools import rule_test

    data = Path(root) / "data" if data_dir is None else Path(data_dir)
    klines = data / "klines"
    proofs = ranks(klines, windows, universes)
    minute = minute_pins(klines, windows, proofs)
    if not any(proof.get("sides") for phase in proofs.values() for proof in phase.values()):
        return {phase: {"ranks": receipts, "minute_pins": minute[phase], "trades": []}
                for phase, receipts in proofs.items()}
    config = outcomes.tm.settings("cow_milker")["analyst"]
    fields = outcomes.tm.AnalystConfig.__dataclass_fields__
    config = outcomes.tm.AnalystConfig(**{k: v for k, v in config.items() if k in fields})
    rules = outcomes.rules()
    risks = {eid: rules[strategy_registry.storage_exit(eid)] for eid in strategy_registry.REGISTRY["cmom"].exits}
    shared = outcomes.tm.shared_sources(klines, data)
    order, picks = [], {}   # every pick in the order it is saved, and per coin its own
    for phase, receipts in proofs.items():
        for proof in receipts.values():
            for coin, side in sorted(proof.get("sides", {}).items()):
                _, off = universes[phase][proof["month"]]["listing"][coin]
                order.append((phase, coin, manifest.digest(proof)))
                picks.setdefault(coin, []).append((proof["decision_ms"], side, min(windows[phase][1], off)))
    jobs = {coin: (data, coin, mine, calibration, shared, config, risks) for coin, mine in sorted(picks.items())}
    train = Path(root) / "logs" / "training"
    train.mkdir(parents=True, exist_ok=True)
    done, why = {}, {}
    for some in batched(jobs, 4 * max(1, CPUS)):   # a pause or stop is seen between the batches
        check()
        done.update(rule_test.replay_all({coin: jobs[coin] for coin in some}, CPUS, train / rule_test.FAULTS, _coin, why)[0])
        if any(reason.startswith(rule_test.DEFERRAL) for reason in why.values()):   # short of memory is a wait
            raise MemoryError(f"weekly momentum evidence: {why}")
    if why:   # after all coins, so that more than a tenth shows itself. At its third failed attempt a coin is left out of the round
        compass_preflight.crashed(RuntimeError("weekly momentum evidence"), set(jobs), list(why), why, (), root)
    rows = {coin: iter(got["units"]) for coin, got in done.items()}
    result = {phase: {"ranks": receipts, "minute_pins": minute[phase], "trades": []} for phase, receipts in proofs.items()}
    for phase, coin, pin in order:
        if row := next(rows[coin]):
            result[phase]["trades"].append({**row, "rank_pin": pin})
    return result


def verified_rows(phase):
    """A missing or mismatched receipt cannot turn a historical signal or label into evidence."""
    if not phase:
        return
    for row in phase["trades"]:
        signal = row["signal"]
        decision = signal["decision_ms"]
        proof = phase["ranks"].get(str(decision))
        side = proven_side(proof, signal["symbol"], decision)
        if (signal["strategy"] == "cmom" and side in (-1, 1) and signal["side"] == side
                and row.get("rank_pin") == manifest.digest(proof)):
            yield row
