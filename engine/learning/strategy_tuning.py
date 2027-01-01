"""Chronological, restartable tuning of settings on existing replay outcomes."""

from array import array
from collections import Counter, defaultdict, namedtuple
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import time

import runlock
from state import atomic_write
from tools import bootstrap, evidence, holdout, manifest
from engine.learning import entry_study, experiment_memory, ledger, paired_exits, strategy_registry

PHASES = ("train", "validation", "evaluation")
TRIALS = 28
CONTEXT = "all eligible markets"
UNFINISHED = ("open_at_end", "no_data")


@dataclass(frozen=True, slots=True)
class Outcome:
    strategy: str
    exit: str
    coin: str
    decision_ms: int
    label_end_ms: int
    net_bps: float
    range_bps: float
    dollar_volume: float
    reason: str
    exit_evidence: dict | None = None
    side: int | None = None


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(data, sort_keys=True, allow_nan=False))


def validate_windows(windows, cutoff_ms):
    if set(windows) != set(PHASES):
        raise ValueError("the round requires train, validation and evaluation windows")
    floor = 0
    for phase in PHASES:
        lo, hi = windows[phase]
        if type(lo) is not int or type(hi) is not int or not floor <= lo < hi <= cutoff_ms:
            raise ValueError("tuning windows must be chronological and closed")
        floor = hi
    return {phase: list(windows[phase]) for phase in PHASES}


Row = namedtuple("Row", "decision_ms label_end_ms coin net_bps range_bps dollar_volume")


class Rows:
    """The outcomes of one strategy and exit, only what tuning reads: about 50 bytes a row, where twelve exam months of
    whole outcomes would take 5 to 12 GB."""

    def __init__(self):
        self.columns = Row(array("q"), array("q"), [], array("d"), array("d"), array("d"))

    def append(self, row):
        for name, column in zip(Row._fields, self.columns):
            column.append(getattr(row, name))

    def __len__(self):
        return len(self.columns.decision_ms)

    def __iter__(self):
        return map(Row._make, zip(*self.columns))


def partition(rows, window, registry, *, protected=()):
    lo, hi = window
    groups, excluded = defaultdict(Rows), defaultdict(Counter)
    seen = defaultdict(lambda: (array("q"), []))
    for row in rows:
        if row.strategy not in registry or row.exit not in registry[row.strategy].exits:
            continue
        if not lo <= row.decision_ms < hi:
            continue
        group = (row.strategy, row.exit)
        for column, value in zip(seen[group], (row.decision_ms, row.coin)):
            column.append(value)
        if row.reason in UNFINISHED:
            excluded[group]["unfinished"] += 1
        elif not holdout.label_before(row.decision_ms, row.label_end_ms, hi):
            excluded[group]["purged at actual label end"] += 1
        elif (status := paired_exits.label_status(
                row.decision_ms, row.label_end_ms,
                row.label_end_ms if row.exit_evidence is None else row.exit_evidence.get("available_ms"),
                hi, protected)) != "eligible":
            excluded[group][status] += 1
        elif not math.isfinite(row.net_bps):
            raise ValueError("a completed frozen outcome has a nonfinite net result")
        else:
            groups[group].append(row)
    if any(len(set(zip(*columns))) < len(columns[0]) for columns in seen.values()):
        raise ValueError("a frozen outcome phase contains a duplicate opportunity and exit")
    return groups, excluded


def of_phase(source, phase, window, registry, protected):
    """partition of a whole phase; a source that can split it does so (compass_replay.TuningSource)."""
    split = getattr(source, "partition", None)
    return (split(phase, registry, protected) if split else
            partition(source.load(phase), window, registry, protected=protected))


def together(parts):
    """Partitions of rows that no two of them share, as one: in the order they come."""
    groups, excluded = defaultdict(Rows), defaultdict(Counter)
    for some, left in parts:
        for key, rows in some.items():
            for column, more in zip(groups[key].columns, rows.columns):
                column.extend(more)
        for key, counts in left.items():
            excluded[key].update(counts)
    return groups, excluded


def _arm(groups, setting):
    rows = groups.get((setting["strategy"], setting["exit"]), ())
    return [(r.decision_ms, r.label_end_ms, r.coin, 0.0, r.net_bps) for r in rows
            if strategy_registry.accepts(setting["parameters"], r.range_bps, r.dollar_volume)]


def _arms(groups, setting, baseline):
    control, candidate = _arm(groups, baseline), _arm(groups, setting)
    missing = {}
    if setting["exit"] != baseline["exit"]:
        fixed_keys = {(r[0], r[2]) for r in control}
        candidate_keys = {(r[0], r[2]) for r in candidate}
        matched = fixed_keys & candidate_keys
        missing = {"control": len(fixed_keys - matched), "candidate": len(candidate_keys - matched)}
        control = [r for r in control if (r[0], r[2]) in matched]
        candidate = [r for r in candidate if (r[0], r[2]) in matched]
    return control, candidate, missing


def _taken(rows, window, cap):
    lo, hi = window
    return entry_study._arm(rows, lo, hi - 1, hi - 1, cap)[1]


def _enough(keys):
    return (len(keys) >= entry_study.SCREENING_TRADES and
            len({decision // evidence.WEEK_MS for decision, _ in keys}) >= evidence.WEEKS)


def available(data, setting, baseline, window, cap):
    control, candidate, alternate = _arms(data[0], setting, baseline)
    fixed, chosen = _taken(control, window, cap), _taken(candidate, window, cap)
    return (_enough(fixed) and _enough(chosen) and
            (not alternate or _enough(fixed.keys() & chosen.keys())))


def compare(data, setting, baseline, window, cap):
    groups, excluded = data
    control, candidate, missing = _arms(groups, setting, baseline)
    lo, hi = window
    result = entry_study.compare(control, candidate, lo, hi - 1, cap)
    measured = _taken(candidate, window, cap)
    if missing and not _enough(_taken(control, window, cap).keys() & measured.keys()):
        result.update(status="insufficient", reason="too few matched executable exit trades or weeks")
        result["matched"].update(vs_control_weekly_range_bps=None, vs_no_trade_weekly_range_bps=None)
    # Store aggregate evidence only. Keep the existing paired weekly bootstrap.
    weeks = result.pop("weekly")
    result.pop("daily")
    if result["status"] == "inconclusive":
        result["status"], result["reason"] = "measured", "paired historical comparison"
    if result["status"] != "insufficient":
        result["matched"]["chance"] = bootstrap.chance(
            [w["start_ms"] for w in weeks], [w["delta_bps"] for w in weeks], block_days=7, drawdown=False,
            draws=bootstrap.N, seed=bootstrap.SEED)
    coverage = {}
    conditions = Counter()
    for arm, params, accepted in (("control", baseline, control), ("candidate", setting, candidate)):
        key = (params["strategy"], params["exit"])
        rows = groups.get(key, ())
        coverage[arm] = {"labeled": len(rows), "filter_passed": len(accepted), **excluded.get(key, {})}
        if missing:
            coverage[arm]["missing matched exit outcome"] = missing[arm]
        if arm == "candidate":
            conditions.update("unknown range" if not math.isfinite(r.range_bps) else
                              "below 12 bps" if r.range_bps < 12 else "at least 12 bps"
                              for r in rows if (r.decision_ms, r.coin) in measured)
    return {**result, "coverage": coverage, "market_conditions": dict(conditions)}


def _cached(cache, ident, inputs, compute):
    path = cache / f"{ident}.json"
    was = read(path)
    if was is not None:
        if was["inputs"] != inputs:
            raise ValueError("cached tuning result does not match its frozen inputs")
        return was["result"], True
    result = compute()
    save(path, {"inputs": inputs, "result": result})
    return result, False


def _trial(train, cache, trial, pins, training, validation, windows, baseline, cap, now_ms):
    inputs = {k: trial[k] for k in ("strategy", "parameters", "exit", "candidate_id")}
    inputs["pins"] = pins

    def compute():
        ledger.tuning_look(train, trial, pins, None, now_ms())
        return {phase: compare(data, trial, baseline, windows[phase], cap)
                for phase, data in (("train", training), ("validation", validation))}

    result, reused = _cached(cache, trial["trial_id"], inputs, compute)
    ledger.tuning_look(train, trial, pins, result["validation"], now_ms())
    return result, reused


def _gain(report):
    """Choose on validation lower bound only after clearing the training screen."""
    if report["status"] != "measured":
        return -math.inf
    return min(report["matched"]["vs_control_weekly_range_bps"][0],
               report["matched"]["vs_no_trade_weekly_range_bps"][0])


def run(train, round_id, cutoff_ms, *, source, cap, code, registry=strategy_registry.REGISTRY, budget=TRIALS,
        protected=(), evaluate=True, proceed=lambda: None, now_ms=lambda: time.time_ns() // 1_000_000):
    if not isinstance(round_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", round_id):
        raise ValueError("tuning requires a durable round id")
    if type(cap) is not int or cap <= 0 or type(budget) is not int or not 1 <= budget <= TRIALS:
        raise ValueError("invalid frozen capacity or trial budget")
    windows = validate_windows(source.windows, cutoff_ms)
    if set(source.pins) != set(PHASES) or not all(isinstance(pin, str) and pin for pin in source.pins.values()):
        raise ValueError("tuning requires a pinned source for every phase")
    basis = {"cap": cap, "cost_model_id": getattr(source, "cost_model_id", "provided net outcomes"),
             "bootstrap": [bootstrap.N, bootstrap.SEED, bootstrap.P, 7],
             "label_timing": paired_exits.LABEL_TIMING_VERSION}
    protected = tuple(protected)
    phase_holdouts = {
        phase: [list(span) for span in sorted({(max(lo, start), min(hi, end)) for start, end in protected
                                              if lo < end and start < hi})]
        for phase, (lo, hi) in windows.items()
    }
    identity = {"code": code, "cutoff_ms": cutoff_ms, "windows": windows, "pins": dict(source.pins),
                "protected": phase_holdouts,
                "comparison_basis": basis, "source_exclusions": dict(getattr(source, "excluded", {})),
                "references": {name: spec.baseline() for name, spec in registry.items()}, "budget": budget,
                "options": {name: list(spec.options()) for name, spec in registry.items()}}
    home = Path(train) / "entry_search" / "round_tuning"
    home.mkdir(parents=True, exist_ok=True)
    guard = runlock.acquire(home / "tuning.lock")
    if guard is None:
        raise RuntimeError("another round owns the tuning checkpoint")
    try:
        return _run(Path(train), home, round_id, cutoff_ms, source, identity, registry, evaluate, proceed, now_ms)
    finally:
        runlock.release(guard)


def _run(train, home, round_id, cutoff_ms, source, identity, registry, evaluate, proceed, now_ms):
    windows, versions, code, basis = (identity[k] for k in ("windows", "pins", "code", "comparison_basis"))
    protected = identity["protected"]
    cap = basis["cap"]
    path = home / f"round-{round_id}.json"
    cache = home / "results"
    receipt = read(path)
    if receipt is not None and receipt["inputs"] != identity:
        raise ValueError("the round's tuning inputs changed after freeze")
    if receipt and receipt["state"] == "completed":
        return receipt
    if receipt is None:
        receipt = {"round_id": round_id, "inputs": identity, "windows": windows, "pins": versions,
                   "state": "pinned"}
        save(path, receipt)
    if receipt["state"] != "selection frozen":
        proceed()
        training, validation = (of_phase(source, phase, windows[phase], registry, protected[phase])
                                for phase in ("train", "validation"))
        references = identity["references"]
        source_exclusions = identity["source_exclusions"]

        def covered(setting, baseline):
            return (available(training, setting, baseline, windows["train"], cap) and
                    available(validation, setting, baseline, windows["validation"], cap))

        eligible = {name: baseline for name, baseline in references.items()
                    if name not in source_exclusions and covered(baseline, baseline)}
        excluded = {name: source_exclusions.get(name, "insufficient executable fixed-reference trades or weeks")
                    for name in references if name not in eligible}
        trial_inputs = {"code": code, "context": CONTEXT, "comparison_basis": basis,
                        "window": windows["validation"], "train_window": windows["train"],
                        "protected": [protected["train"], protected["validation"]],
                        "inputs": versions["validation"], "train_inputs": versions["train"]}
        if "plan" not in receipt:
            options = []
            unsupported = {}
            for name, baseline in eligible.items():
                for setting in identity["options"][name]:
                    cid = experiment_memory.candidate_id(setting)
                    if not covered(setting, baseline):
                        unsupported[cid] = "insufficient executable matched trades or weeks in train/validation"
                        continue
                    tid = manifest.digest([cid, trial_inputs, baseline])
                    options.append({**setting, "trial_id": tid, "candidate_id": cid})
            prior = experiment_memory.eligible(
                train, cutoff_ms, windows["validation"][0], code=code, context=CONTEXT, basis=basis,
                references={name: experiment_memory.candidate_id(ref) for name, ref in eligible.items()})
            receipt["plan"] = experiment_memory.order(options, prior, identity["budget"])
            receipt.update(state="planned", trials={}, excluded=excluded, unsupported_candidates=unsupported,
                           prior_looks=[{"id": row["id"], "p": row["p"]} for row in prior])
            save(path, receipt)
        for trial in receipt["plan"]:
            proceed()
            tid, name = trial["trial_id"], trial["strategy"]
            if tid not in receipt["trials"]:
                baseline = identity["references"][name]
                pins = {**trial_inputs, "reference": experiment_memory.candidate_id(baseline)}
                result, reused = _trial(train, cache, trial, pins, training, validation, windows, baseline, cap, now_ms)
                receipt["trials"][tid] = {**result, "reused": reused}
                save(path, receipt)
        selected = dict(eligible)
        gains = dict.fromkeys(selected, 0.0)
        for trial in receipt["plan"]:
            name = trial["strategy"]
            result = receipt["trials"][trial["trial_id"]]
            gain = _gain(result["validation"])
            if _gain(result["train"]) > 0 and gain > gains[name]:
                selected[name] = {k: trial[k] for k in ("strategy", "parameters", "exit")}
                gains[name] = gain
        current_looks = [{"id": tid, "p": result["validation"]["matched"].get("chance", {}).get("p")}
                         for tid, result in receipt["trials"].items()]
        adjusted = evidence.bh(receipt["prior_looks"] + current_looks)
        receipt.update(state="selection frozen", selected=selected, evaluation={},
                       validation_q={tid: adjusted.get(tid) for tid in receipt["trials"]},
                       trial_count=len(receipt["plan"]), reused=sum(t["reused"] for t in receipt["trials"].values()))
        save(path, receipt)
        del training, validation
    if not evaluate:
        return receipt
    if receipt["selected"]:
        proceed()
        evaluation = of_phase(source, "evaluation", windows["evaluation"], registry, protected["evaluation"])
        for name, setting in receipt["selected"].items():
            proceed()
            if name in receipt["evaluation"]:
                continue
            reference = identity["references"][name]
            pins = {"code": code, "phase": "evaluation", "source": versions["evaluation"], "comparison_basis": basis,
                    "protected": protected["evaluation"],
                    "window": windows["evaluation"], "setting": setting, "reference": reference}
            result, reused = _cached(
                cache, manifest.digest(pins), pins,
                lambda: compare(evaluation, setting, reference, windows["evaluation"], cap))
            receipt["evaluation"][name] = {**result, "reused": reused}
            save(path, receipt)
    receipt["state"] = "completed"
    save(path, receipt)
    return receipt
