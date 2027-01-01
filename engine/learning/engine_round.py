"""One round of the One Engine (B449, B450), inside the normal training job (auto_train.compass_job): features, the scan, sweep and qualification,
the model, the lock, the lists of every month of the exam year, the exam, the report. Every step keeps its result in the round's folder, so a stopped round goes on where it was.

The round reads only what was decided before its border until its own LOCK.json is there. The border and the folds move from the second
round on (CRITERIA E2). It never touches Live; a champion goes to Demo only.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache, partial
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

from engine.core.state import atomic_output, atomic_write, durable_replace
from engine.decisions import approved as approvals
from engine.decisions import engine_policy, portfolio
from engine.learning import discovery, engine_adaptive, engine_compare, engine_exam, engine_incumbent, engine_model, manifest, strategy_choices, trade_log
from engine.learning.compass_round import HOME, PAPER_FIELDS, IdeasLost, InputsChanged, read, write_once
from engine.learning.engine_model import EMBARGO_MS, FIRST_COIN, PERPETUAL, START
from engine.market import hmm

MARK = "engine"   # in the checkpoint, round.json and completed.json of these rounds
CRITERIA = tuple(Path(f"engine/learning/engine_criteria{part}.md") for part in ("", "_4", "_5", "_7", "_9"))   # the frozen pages themselves travel with the code; a later one wins
EDGE_CRITERIA = Path("engine/learning/engine_criteria_9.md")
HMM_CRITERIA = Path("engine/learning/CRITERIA-8.md")
HMM_TRIAL = "hmm-rival"
COMPARE_CRITERIA = Path("engine/learning/engine_criteria_10.md")
CAPPED_TRIAL = "capped-rival"
CROWD, CROWD_MONTHS, COMPARED = "sweep/crowd.json", "crowd-months.json", "comparison.json"   # the basket at the border and of every later month, and what the comparisons said
TAUGHT = f"{CAPPED_TRIAL}/taught.json"   # the mark of the rows and results the round's own model learned from
COSTS_FILE = "fill_calibration.json"
SWEEP, APPROVED, PER_FOLD, SWEPT = "sweep", "sweep/approved.json", "sweep/approved_per_fold.json", "swept.json"   # swept: how many strategies and settings were done, how many earned
OPENING = "opening.json"   # what the followed signals of the folds said when the exam year began, and the model of every fold
MONTHS = "months.json"   # the lists of every later month
MARKET = "market"   # the round's own Market-Data, until it is completed
TODAY = "today.json"   # only in rounds of before 450: the champion taught up to that day
RECEIPTS_449 = ("round.json", COSTS_FILE, "features.json", "scan.json", APPROVED, PER_FOLD, "policy.json", engine_exam.LOCK, "exam-decisions.parquet", TODAY, "closed-trades.jsonl", "changes.json")
DEMO_START = "demo-start"   # what Demo goes on from
EXAM_TABLE = "features-exam.json"   # which table of the exam months this round reads
DECISIONS, RESULTS = "exam-decisions.parquet", "exam-results.parquet"   # what every arm decided, and what became of those signals
EXAM_TRADES = "exam-trades.jsonl"   # the trades the challenger made in the exam, with their inputs
WITHHELD = "comparison-withheld.json"   # why, once it is; a retry of the exam never takes the comparison up again
RECEIPTS = ("round.json", COSTS_FILE, "features.json", "scan.json", APPROVED, PER_FOLD, "policy.json", OPENING, engine_exam.LOCK, MONTHS, DECISIONS, RESULTS, "closed-trades.jsonl", "changes.json")
STAGES = ("read the feature table", "let the scan look at every moment", "test and qualify every strategy", "teach the engine model",
          "lock the exam", "wait for the old champion's entries", "make the lists of every month", "sit the final exam", "write the engine report")
SPOT_COSTS = "Costs before 2020 are estimates by today's costs of a coin of that size: nobody kept order books then. Spot moments pay no funding."
COSTS = ("fees_bps", "spread_bps", "slippage_bps", "funding_bps")


def parts(folder):
    """The other owners' code, on the round's own market files: the features, the Rust engine, the sweep."""
    own_market(folder)
    from engine.backtest import engine, qualify
    from engine.market import features

    return features, engine, qualify


def own_market(folder):
    """The round's own Market-Data: hard links to the files as they stand when it begins, some 40,000 names and no bytes. The store always puts a new file in the
    place of an old one, so what is added or repaired later never reaches this round, and what the round makes for itself touches nobody. Before the readers are
    imported: they look once where Market-Data is."""
    import importlib
    from engine.market import market_store

    global STORE
    own = (Path(folder) / MARKET).resolve()
    if market_store.ROOT == own:
        return
    if "engine.market.feature_hours" in sys.modules:
        raise RuntimeError("this process already reads another Market-Data: a round begins in its own process")
    STORE = store = market_store.place()
    if not (own / "whole").is_file():   # written last
        for old in own.parent.parent.glob(f"*/{MARKET}*"):   # of a round that was given up
            shutil.rmtree(old, ignore_errors=True)
        for here, _, names in os.walk(store):
            kind = Path(here).relative_to(store)
            if kind.parts and (not kind.parts[0].startswith("_") or kind.parts[0] == "_features") and names:
                (own / kind).mkdir(parents=True, exist_ok=True)
                for name in names:
                    if not name.endswith(".part"):
                        try:
                            os.link(os.path.join(here, name), own / kind / name)
                        except (FileNotFoundError, PermissionError) as error:   # one file less is a hole like any other
                            print(f"left out of this round: {kind / name}: {error}", flush=True)
        (own / "whole").touch()
    os.environ["OKX_MARKET_DATA"] = str(own)
    importlib.reload(market_store)


STORE = None   # where the store itself is, once the round has its own files


def give_back(folder):
    """The feature tables this round made go to the store, for Demo and the next round."""
    for path in (Path(folder) / MARKET / "_features").rglob("*") if STORE else ():
        there = STORE / path.relative_to(Path(folder) / MARKET)
        if path.is_file() and path.suffix != ".part" and not (there.exists() and path.samefile(there)):
            draft = there.with_name(f"{there.name}.{os.getpid()}.part")
            try:
                there.parent.mkdir(parents=True, exist_ok=True)
                draft.unlink(missing_ok=True)
                os.link(path, draft)
                durable_replace(draft, there)
            except OSError as error:   # held by a reader: the store keeps the older one, the round has its own
                print(f"not given back: {path.name}: {error}", flush=True)


def run(root, folder, resume, *, stage, check, clock=time.time, threads=4, progress=lambda done, total, **counts: None, keep=lambda: None):
    """resume: the job's checkpoint of this round, and keep() puts it on disk."""
    root, folder = Path(root), Path(folder)
    if (done := completed(folder)) is not None:
        return done
    beside = []   # the old champion's process, started with the first step
    try:
        return _run(root, folder, resume, beside, stage=stage, check=check, clock=clock, threads=threads, progress=progress, keep=keep)
    finally:
        for process in beside:
            engine_incumbent.end(process)


def _run(root, folder, resume, beside, *, stage, check, clock, threads, progress, keep):
    features, engine, qualify = parts(folder)
    started = read(folder / "round.json")
    if started is None:
        now = int(clock() * 1000)
        border, end, permit = engine_exam.borders(root, now)
        rival = {"round": None, "pins": [None, None]}

        def look():
            rival["pins"], rival["round"] = engine_incumbent.pins_of(root), best_round(root)
        fault = tried(look)
        started = {"compass_id": folder.name, "id": resume["id"], "code": resume["code"], MARK: 1, "frozen_copy": resume.get("frozen_copy"),
                   "data_cutoff_ms": now, "border_ms": border, "exam_end_ms": end, "earlier_lock": permit, "incumbent_round": rival["round"], "incumbent_sha256": rival["pins"][0], "incumbent_about_sha256": rival["pins"][1], "incumbent_fault": fault,
                   "demo_off": resume["demo_off"], "discovery": 1, "claude": resume.get("claude", False),
                   **({"comparison": 1} if resume.get("comparison", True) else {}),      # a round of before CRITERIA-10 has none, and goes on without
                   **({"hmm_trial": True} if resume.get("hmm_trial") else {})}   # frozen with the job, before anything read them
        freeze_costs(root, folder, features.symbols(spot=True))
        write_once(folder / "round.json", started)
    else:
        from engine.demo import fill_sim
        fill_sim.pinned(folder)
    border, end, permit = (started[name] for name in ("border_ms", "exam_end_ms", "earlier_lock"))
    window, folds, off = (border, end), engine_model.folds_of(border), frozenset(started["demo_off"])
    detail = partial(progress, detail_only=True)
    logged, bad_lines = trade_log.frozen(root, folder)
    logged = [row for row in logged if row["source"] == "demo" and row["exit_ms"] < started["data_cutoff_ms"]]

    stage(STAGES[0])
    pins = [started["incumbent_sha256"], started["incumbent_about_sha256"]]

    def again():
        if is_engine_round(root, started["incumbent_round"]):   # CRITERIA-4 rule 7: never flattered by later data, never replaced by something else
            return f"{CAN_NOT}it is a model of this engine, and its past lists, months and thresholds can not be made again yet."
        return engine_incumbent.unfit(root, pins, window)
    why_not = started["incumbent_fault"] or (read(folder / WITHHELD) or {}).get("why") or tried(again)
    if why_not is None and not (folder / "exam.json").is_file():
        engine_exam.touched(root, folder, window, int(clock() * 1000))   # written down before the old champion's process looks at the year
        why_not = tried(lambda: beside.append(engine_incumbent.begin(root, folder, window, pins)))
    book = whole_table(features, folder, "features.json", features.FOLDER, check=check, progress=partial(progress, part="feature-coins"))
    if permit and read(folder / EXAM_TABLE) is None:
        features.build(lock=permit, check=check, progress=partial(progress, part="later-feature-coins"))
    symbols = sorted(features.symbols(spot=True))   # also the coins that never got futures: only the later winners would flatter the early years
    past = partial(features.history, lock=permit)
    write_once(folder / "features.json", {"version": book["version"], "manifest": identity(book), "coins": symbols, "wrong": book.get("wrong") or {},
                                         "no_live_source": {feed: [name for name, one in book["features"].items() if one["feed"] == feed]
                                                            for feed, about in book["feeds"].items() if not about["live_source"]}})

    stage(STAGES[1])
    scan = read(folder / "scan.json")
    if scan is None:
        scan = scan_step(folder, engine, past, symbols, border, permit, folds, book, threads=threads, check=check, progress=progress, detail=detail)
    elif (folder / "scan-inputs").is_dir():
        shutil.rmtree(folder / "scan-inputs", ignore_errors=True)

    stage(STAGES[2])
    made = (folder / APPROVED).is_file() and (folder / PER_FOLD).is_file()
    if not made:
        changes, waiting = trade_log.proposals(logged, catalog(), sorted({border, *(at for first, last in folds for at in (first, *months_in(first, last)))}), EMBARGO_MS)
        write_once(folder / "changes.json", {"changes": changes, "waiting": waiting, "logged_trades": len(logged), "lines_that_are_no_row": bad_lines,
                                             "trades_without_their_place": sum("coins" not in row or "received_ms" not in row for row in logged)})
    sha, found = resume.get("ideas_sha256"), None
    if sha or made and "discovery" in started:
        try:
            found = discovery.decided(folder, sha)
        except IdeasLost:
            if not (folder / "policy.json").is_file() or sealed(folder, folder / engine_exam.LOCK) is None:
                raise      # after the exam the round finishes without them: its model gets its account
    elif not made:      # once, before the sweep: from here on it is only read
        found = discovery.none(resume["ideas_lost"]) if resume.get("ideas_lost") else discovery.step(
            root, folder.name, partial(engine.trades, test=engine.period(border, permit, border=border), border=border, lock=permit, check=check), catalog(), [*(first for first, _ in folds), border], changes, off,
            lambda: discovery.last_round(root, folder.name, started["data_cutoff_ms"]), time.strftime("%Y-%m", time.gmtime(started["data_cutoff_ms"] / 1000)), [started["code"], identity(book)], check, claude=started["claude"])
        if found["off"]:
            engine.period.kept = None      # Reset the sweep selection after discovery.
        resume["ideas_sha256"] = sha = discovery.decide(folder, found)
        keep()
    if not made:
        for kept in (folder / SWEEP).glob("*.npz"):
            if not zipfile.is_zipfile(kept):   # cut off: the sweep begins again
                kept.unlink()
        counted = {}

        def swept(done, total, **counts):
            counted.update(counts)
            progress(done, total, part="strategy-tests", **counts)

        crowd = {} if started.get("comparison") else None
        qualify.run(folder / SWEEP, end_ms=border, folds=folds, lock=permit, **discovery.tested(folder, found), scan=scan["rules"], off=off, check=check, progress=swept, detail=detail,
                    **({"crowd": crowd} if crowd is not None else {}))
        if crowd:
            set_aside(folder / CROWD, crowd[border])
        atomic_write(folder / SWEPT, json.dumps(counted))
    approved = approvals.read(folder / APPROVED)

    stage(STAGES[3])
    policy, learned = read(folder / "policy.json"), {}
    if policy is None:
        history = engine_model.Features(past, START, border)
        policy = engine_model.without_unreadable(lambda: teach(folder, approved, partial(engine.trades, every=True, border=border, lock=permit, check=check), history, logged, scan, book,
                                                               border, folds, off, threads=threads, check=check, progress=detail, **({"keep": learned} if started.get("comparison") else {})))
        write_once(folder / "policy.json", policy)
        if "got" in learned:
            set_aside(folder / TAUGHT, lambda: rows_mark(learned["got"]))
        del history
    runtime = engine_policy.load(policy)
    if policy["approved"] != approved or policy["features"] != scan["features"]:
        raise ValueError("the model was taught with another list or other inputs than this round has")
    comparison = None
    if started.get("comparison"):
        if (locked := read(folder / engine_exam.LOCK)) is not None:
            comparison = locked.get("comparison")
        else:
            trades = partial(engine.trades, every=True, border=border, lock=permit, check=through(check))
            comparison = {**crowd_pins(folder), "capped": teach_capped(folder, past, approved, trades, learned.pop("got", None), logged, scan, book, border, folds, off, threads=threads, check=check)}
    learned.clear()      # its rows go before the next model comes
    trial = None
    if started.get("hmm_trial"):
        if (locked := read(folder / engine_exam.LOCK)) is not None:
            trial = locked.get("hmm_trial")
        else:
            trades = partial(engine.trades, every=True, border=border, lock=permit, check=through(check))
            trial = teach_hmm(folder, features, past, approved, trades, logged, scan, book, border, folds, off, threads=threads, check=check)

    stage(STAGES[4])
    detail(0, 1, part="exam-lock")
    lock = engine_exam.lock(folder, window, {
        "round_id": folder.name, "model_version": policy["model_version"], "threshold_bps": policy["threshold_bps"],
        "approved_version": approved["version"], "approved_sha256": manifest.sha256(folder / APPROVED), "code": started["code"],
        "criteria_sha256": [manifest.sha256(manifest.ROOT / page) for page in CRITERIA], "opening_sha256": manifest.sha256(folder / OPENING),
        "features_version": book["version"], "features_manifest": identity(book), **({"ideas_sha256": sha} if sha else {}),
        "costs_sha256": manifest.sha256(folder / COSTS_FILE), **{name: started[name] for name in ("incumbent_sha256", "incumbent_about_sha256", "incumbent_round", "demo_off")},
        **({"hmm_trial": trial} if trial is not None else {}), **({"comparison": comparison} if comparison is not None else {})})
    detail(1, 1, part="exam-lock")

    stage(STAGES[5])
    exam = sealed(folder, lock)
    if exam is None and beside:
        ready = lambda: engine_incumbent.wait(folder, beside[-1], check=through(check), progress=progress)   # noqa: E731
        if tried(ready):   # once more: what was ready is kept
            why_not = tried(lambda: beside.append(engine_incumbent.begin(root, folder, window, pins))) or tried(ready)
            why_not = why_not and (why_not if why_not.startswith(CAN_NOT) else f"{CAN_NOT}{why_not}.")

    stage(STAGES[6])
    if exam is None:
        seen_months = engine_exam.opened(root, folder, policy=policy, approved_path=folder / APPROVED, now_ms=int(clock() * 1000))
        write_once(folder / EXAM_TABLE, {"manifest": identity(whole_table(features, folder, EXAM_TABLE, features.FOLDER / features.EXAM, lock=lock, check=check,
                                                                          progress=partial(progress, part="exam-feature-coins")))})
        if not (folder / MONTHS).is_file():
            borders = [*(at for first, last in (*folds, window) for at in months_in(first, last)), end]      # also of the folds: there both arms are shown too; the last one is for Demo
            crowd = {} if comparison is not None and end <= engine_compare.UNSEEN else None
            lists = qualify.months(folder / "months", borders, end_ms=end, border=border, folds=folds, **discovery.tested(folder, found), scan=scan["rules"], off=off, lock=lock, check=check,
                                   progress=partial(progress, part="monthly-sweep"), detail=detail, prefix=folder / SWEEP / "sweep.npz", **({"crowd": crowd} if crowd is not None else {}))
            write_once(folder / MONTHS, {"lists": [lists[at] for at in borders]})
            if crowd:
                set_aside(folder / CROWD_MONTHS, {"lists": [crowd[at] for at in borders if at in crowd]})
            shutil.rmtree(folder / "months", ignore_errors=True)
        (folder / SWEEP / "sweep.npz").unlink(missing_ok=True)
    stage(STAGES[7])
    ask, said = partial(engine.trades, every=True, lock=lock, check=check), None
    if exam is None:
        listed, whole = engine.listed_hours(end, lock, border=border), engine.whole_hours(end, lock=lock)
        table = engine_model.Features(partial(features.history, lock=lock), START, end)
        exam = engine_model.without_unreadable(lambda: sit(root, folder, policy, runtime, why_not, table, ask, engine, book, listed, whole, lock, window, seen_months, logged,
                                                           off, check=check, threads=threads, progress=progress, uncounted=found and found["off"],
                                                           **({"hmm_trial": (features, trial)} if trial is not None else {}), **({"comparison": comparison} if comparison is not None else {})))
        compare = exam.pop("comparison", None)
        seal(folder, lock, exam)
        exam = sealed(folder, lock)
        logged_now(root, folder)
        if compare:      # the exam stands: a pause or a crash from here on costs only the comparisons
            said = compared(compare)
            set_aside(folder / COMPARED, said)
        compare = None   # its tables go before the next month is made
        shutil.rmtree(folder / engine_incumbent.HOME / engine_incumbent.CLOSES, ignore_errors=True)   # 5 MB a coin, of no use any more

    stage(STAGES[8])
    missing = {}
    try:
        found = sha and discovery.decided(folder, sha)
    except IdeasLost as lost:      # what was known when the exam was sealed
        found, missing = None, {"missing": [discovery.FOUND], "missing_said": str(lost)}
    exam = {**exam, "verdict": verdict_of(missing, exam)}
    if (report := read(folder / "report.json")) is None:
        went_on = None
        if not exam["verdict"]["promotes"]:   # else this round's own model takes its place
            try:
                with opponent():
                    went_on = next_month(root, folder, started["incumbent_round"], end, features, engine, qualify, logged, lock=lock, threads=threads, check=through(check), progress=progress)
            except OpponentOut as out:
                shutil.rmtree(folder / "next-month", ignore_errors=True)
                went_on = f"The best model in Demo keeps its lists of the month before: {str(out).removeprefix(CAN_NOT)}"
            except Through as held:
                raise held.error from None
        report = tell(folder, started, scan, approved, policy, exam, int(clock() * 1000), logged_now(root, folder), went_on, found, comparison is not None and (said or compared(lambda: read(folder / COMPARED) or {"lines": [NOT_COMPARED]})))
        write_once(folder / "report.json", report)
    record = {"schema": 1, MARK: 1, "round_id": folder.name, "completed_ms": report["completed_ms"], "data_cutoff_ms": started["data_cutoff_ms"],
              "report_sha256": manifest.sha256(folder / "report.json"), "policy_sha256": manifest.sha256(folder / "policy.json"),
              "required_sha256": {name: manifest.sha256(folder / name) for name in (*RECEIPTS, "exam.json")} | ({discovery.FOUND: sha} if sha else {}), **missing}
    write_once(folder / "completed.json", record)
    shutil.rmtree(folder / MARKET, ignore_errors=True)
    return record


def sealed_with(folder, lock, *, rival=False):
    """The digests of everything exam.json was made from and with."""
    before_450 = (Path(folder) / TODAY).is_file()
    names = (engine_exam.LOCK, "policy.json", APPROVED, DECISIONS, EXAM_TRADES, "champion-examined.json") if before_450 else (engine_exam.LOCK, "policy.json", APPROVED, OPENING, MONTHS, DECISIONS, RESULTS, EXAM_TRADES)
    if rival:
        names += tuple(f"{HMM_TRIAL}/{name}" for name in ("prepared.json", "policy.json", OPENING, "hmm-months.json"))
    return {name: manifest.sha256(path) if (path := Path(folder) / name).is_file() else None for name in names}


def seal(folder, lock, exam):
    body = {**json.loads(json.dumps(engine_exam.json_figures(exam), allow_nan=False)),
            "sealed_with": sealed_with(folder, lock, rival="standard" in exam.get("hmm", {}))}
    write_once(Path(folder) / "exam.json", {**body, "seal": manifest.digest(body)})


def logged_now(root, folder):
    """The exam's trades into the log of closed trades, after the seal; why it could not be done now, or None. A busy or damaged log never touches the exam."""
    done = Path(folder) / "exam-trades-logged"
    if done.is_file():
        return None
    try:
        with open(Path(folder) / EXAM_TRADES, encoding="utf-8") as rows:
            trade_log.log(root, map(json.loads, rows))
        atomic_write(done, "")
    except Exception as error:   # noqa: BLE001
        return f"{type(error).__name__}: {error}"[:200]


def sealed(folder, lock):
    """exam.json as it was written, or None before the exam. Raises when it, or something it was made with, changed since."""
    exam = read(Path(folder) / "exam.json")
    if exam is not None:
        rival = any(name.startswith(f"{HMM_TRIAL}/") for name in exam["sealed_with"])
        if (exam.get("seal") != manifest.digest({name: value for name, value in exam.items() if name != "seal"})
                or exam["sealed_with"] != sealed_with(folder, lock, rival=rival)):
            raise ValueError("exam.json, or a file it was made with, is not what it was when the exam was written")
    return exam


def without_torn(folder):
    """A table of features or hours that can not be opened goes out of the round's own files, so that it is made again. Returns whether there was one."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    torn = 0
    for path in (Path(folder) / MARKET / "_features").rglob("*.parquet"):
        try:
            pq.read_schema(path)
        except (OSError, pa.ArrowException):
            path.unlink()
            torn += 1
    return torn > 0


def whole_table(features, folder, receipt, stored, **how):
    """The manifest of the feature table, made from the round's own files. What a stopped round had made stands there still; made again it has to have the same content."""
    if not without_torn(folder) and (saved := read(folder / receipt)):
        try:
            if identity(book := features.manifest(stored)) == saved["manifest"]:
                return book
        except (OSError, ValueError):
            pass
    features.build(**how)
    book = features.manifest(stored)
    if (saved := read(folder / receipt)) and identity(book) != saved["manifest"]:
        raise InputsChanged("the feature table of this round can not be made again as it was: its files were damaged")
    give_back(folder)
    return book


def identity(book):
    """What the feature table is, whenever and however fast it was made: the manifest without the time it took."""
    return manifest.digest({name: value for name, value in book.items() if name != "seconds"})


def freeze_costs(root, folder, coins=()):
    """The desk's costs of this moment, measured or starter, kept with the round: every step reads these (fill_sim.where)."""
    from engine.demo import fill_sim

    if (folder / COSTS_FILE).exists() or (folder / "round.json").exists():
        fill_sim.pinned(folder)
    else:
        costs = fill_sim.starter(fill_sim.refresh(root / "logs", root / "logs" / "training"), coins)
        if not fill_sim.usable(costs):
            raise ValueError("the round has no measured costs and no starter costs either: it would learn from trades that are too cheap")
        write_once(folder / COSTS_FILE, costs)


def lone_feeds(folder):
    """{feed without a live source: its features}, as this round's feature table named them."""
    return read(folder / "features.json")["no_live_source"]


def only_in_training(folder, policy):
    """{feed without a live source: how much the trade model leans on it}: learning sees its numbers; Demo, and so every judged decision, never does."""
    feeds = lone_feeds(folder)
    return {feed: math.fsum(row["share"] for row in policy["leans_on"] if row["input"] in [*names, f"{feed}__state"]) for feed, names in feeds.items()}


def feeds_of(book):
    return {name: one["feed"] for name, one in book["features"].items()}


def best_round(root):
    from engine.learning import best_model

    return best_model.read(root).get("round_id")


def is_engine_round(root, ident):
    from engine.learning.compass_round import directory

    return ident is not None and MARK in (read(directory(root, ident) / "round.json") or {})


def months_in(first, last):
    """The month borders inside a stretch of whole months."""
    out, at = [], engine_model.later(first, 1)
    while at < last:
        out.append(at)
        at = engine_model.later(at, 1)
    return out


def earlier(root, ident):
    """The policy an engine round of before 450 gave to Demo."""
    from engine.learning.compass_round import directory

    folder = directory(root, ident)
    today = read(folder / TODAY)
    # Best records written before always-Demo may already name a refit of the incumbent.
    if today is not None:
        if today["goes"]:
            return today["policy"]
        if read(folder / "exam.json")["verdict"]["promotes"]:
            return read(folder / "policy.json")


def for_demo(folder, *, verdict=None):
    """Use this round's challenger, with its checked refit when it became champion."""
    folder = Path(folder)
    if verdict is None:
        verdict = read(folder / "exam.json")["verdict"]
    if verdict["promotes"] and (today := read(folder / TODAY)) and today["goes"]:
        return today["policy"]
    return read(folder / "policy.json")


def catalog():
    from engine.strategies import catalog as rows

    return {row["id"]: row for row in rows.load()}


def crc_of(path):
    """A quick mark of a file's content, None without it."""
    try:
        with open(path, "rb") as file:
            mark = 0
            while part := file.read(1 << 24):
                mark = zlib.crc32(part, mark)
        return mark
    except FileNotFoundError:
        return None


def scan_step(folder, engine, past, symbols, border, permit, folds, book, *, threads, check, progress, detail=None):
    """Keep the same inputs and completed looks across Pause."""
    if detail:
        detail(0, 1, part="scan-inputs")
    staged = folder / "scan-inputs"
    staged.mkdir(exist_ok=True)
    rows_path, ready_path = staged / "rows.npz", staged / "ready.json"
    check()
    try:
        ready = read(ready_path)
    except ValueError:
        ready = {}
    if ready is not None and (not ready.get("files") or ready["files"] != {name: crc_of(staged / name) for name in ready["files"]}):   # damaged while the round stood still: made again
        shutil.rmtree(staged)
        staged.mkdir()
        ready = None
    if ready is None:
        history = engine_model.Features(past, FIRST_COIN, border)
        moments = partial(engine.moments, border=border, lock=permit, check=check)
        seen, scan = engine_model.stage_scan(moments, history, symbols, border, staged, feeds_of(book), check=check)
        if (period := getattr(engine, "period", None)) is not None:
            period.kept = None   # release the Rust outcome inputs before binning the scan
        del history
        x = seen["x"]
        ends = x.ends.tolist() if isinstance(x, engine_model.ScanInputs) else []
        with atomic_output(rows_path) as draft, draft.open("wb") as file:
            np.savez(file, net=seen["net"], decision_ms=seen["decision_ms"], known_ms=seen["known_ms"])
        write_once(ready_path, {"files": {path.name: crc_of(path) for path in sorted(staged.glob("*.np?"))}, "ends": ends, "scan": scan, "every": seen["every"],
                                "shared": isinstance(x, engine_model.ScanInputs) and bool(x.shared_width)})
    else:
        scan, ends = ready["scan"], ready["ends"]
        with np.load(rows_path, allow_pickle=False) as rows:
            seen = dict(rows.items())
        width = len(scan["features"])
        shared = None
        if ready.get("shared"):
            with np.load(staged / "market.npz", allow_pickle=False) as market:
                shared = market["clock"], market["values"]
        x = (engine_model.ScanInputs(ends, [staged / f"{number}.npy" for number in range(len(ends))], width,
                                     shared=shared, decisions=seen["decision_ms"])
             if ends else np.empty((0, width), np.float32))
        seen.update(x=x, every=ready["every"])

    names = scan["features"]
    looks = (*(first for first, _ in folds), None)
    if detail:
        detail(1, 1, part="scan-inputs")
        labels = [time.strftime("Before %Y-%m-%d", time.gmtime((first or border) / 1000)) for first in looks]
    try:
        rules = []
        for number, first in enumerate(looks):
            check()
            if detail:
                progress(number, len(looks), part="scan-half-years", labels=labels)
            else:
                progress(number, len(looks))
            path = folder / f"scan-look-{first or border}.json"
            rule = read(path)
            if rule is None:
                rule = {"fold_start_ms": first, "rules": engine_model.scan_rules(seen, names, first or border, threads=threads, check=check)}
                write_once(path, rule)
            rules.append(rule)
        if detail:
            progress(len(looks), len(looks), part="scan-half-years", labels=labels)
            detail(0, 1, part="scan-model")
        booster = engine_model.fit_scan(seen, names, border, threads=threads, check=check)
        scan.update(rules=rules, model_text=booster.model_to_string() if booster else None)
        write_once(folder / "scan.json", scan)
        if detail:
            detail(1, 1, part="scan-model")
    finally:
        if isinstance(x, engine_model.ScanInputs):
            x.values = None
    shutil.rmtree(staged, ignore_errors=True)
    return scan


def teach(folder, approved, trades, history, logged, scan, book, border, folds, off, *, threads, check, progress=lambda done, total, **counts: None,
          hmm_months=None, inputs_folder=None, got=None, keep=None, cap=False):
    """The trade model over the approved lines, and beside it the scan model. The threshold comes from the lists as they would have been at the
    start of every fold (CRITERIA C), never from today's list: that one was picked for doing well in these folds. keep: a dict that gets the table once everything is learned from it;
    got: that table, for the same rows again. cap: with its exceptional wins cut (CRITERIA-10 point 6)."""
    inputs_folder = inputs_folder or folder
    then = {row["fold_start_ms"]: {"lines": row["lines"]} for row in (read(inputs_folder / PER_FOLD) or {"folds": []})["folds"]}
    if approved["lines"] and sorted(then) != [first for first, _ in folds]:
        raise ValueError("the lists per fold do not belong to the folds of this round")
    lists = [then[first] for first, _ in folds if first in then]
    names = scan["features"] if hmm_months is None else [*scan["features"], *hmm.NAMES]
    out = {"model_text": None, "development": engine_model.threshold({"net_bps": []}, np.array([])), "fit_rows": 0, "known_rows": 0, "logged_rows": 0, "left_out": {}, "leans_on": [], "first_days": {}, "coins_left_out": {}}
    opening = {"kept": None, "models": [None] * len(folds)}
    if asked := lines_in(approved, *lists):
        progress(0, 1, part="examples")
        if got is None:
            got = engine_model.joined(trades, history, asked, START, border, trade_log.usable(logged, border, EMBARGO_MS))
        progress(1, 1, part="examples")
        if lists:
            progress(0, 1, part="learn-folds")
            parts = engine_model.walk_forward(got, lists, names, folds, lone=lone_feeds(inputs_folder), off=off, threads=threads, check=check, **({"cap": True} if cap else {}))
            opening["models"] = [booster and booster.model_to_string() for booster in (part.pop("booster") for part in parts)]
            walked, watch = engine_adaptive.walk(got, parts)
            watch.advance(border)
            progress(1, 1, part="learn-folds")
            progress(0, 1, part="threshold")
            opening["kept"], out["development"] = watch.kept(border), engine_adaptive.cut(walked, border)
            progress(1, 1, part="threshold")
        out["coins_left_out"] = {**history.wrong, **got["out_of_it"]}
        table = engine_model.listed(got, approved, off)
        progress(0, 1, part="final-fit")
        if booster := engine_model.fit_trades(table, names, border, threads=threads, tell=partial(taught, out, table, names, book), **({"cap": True} if cap else {})):
            out["model_text"] = booster.model_to_string()
        progress(1, 1, part="final-fit")
        if keep is not None:
            keep["got"] = got
    write_once(folder / OPENING, opening)
    return engine_policy.seal({"round_id": folder.name, "cutoff_ms": border - 1, "features": names, "approved": approved, "scan_text": scan["model_text"],
                               "adaptive": {OPENING: manifest.sha256(folder / OPENING)},
                               "threshold_bps": out["development"]["threshold_bps"] if out["model_text"] else None, **out,
                               "recipe": {**engine_model.RECIPE, "trees": engine_model.TREES},
                               **({"hmm_months": hmm_months} if hmm_months is not None else {}), **({"win_cap": engine_model.WIN_CAP} if cap else {})})


def lines_in(*lists):
    """Every different line of these lists once."""
    asked = {}
    for line in (line for one in lists for line in one["lines"]):
        asked.setdefault(engine_model.same_line(line), line)
    return list(asked.values())


def taught(out, table, names, book, booster, rows, x, known):
    """What the report says of a fitted trade model, written into out while its rows are in memory."""
    clock = engine_model.of(table, "decision_ms", rows)
    out.update(fit_rows=len(rows), known_rows=known, logged_rows=int(engine_model.of(table, "logged", rows).sum()), left_out=table["left_out"],
               leans_on=engine_model.leans_on(booster, x, clock), first_days=engine_model.first_days(x, clock, names, feeds_of(book)))


def teach_hmm(folder, source, past, approved, trades, logged, scan, book, border, folds, off, *, threads, check):
    rival = folder / HMM_TRIAL
    prepared = rival / "prepared.json"
    began = time.monotonic()
    try:
        check = through(check)
        check()
        criteria = manifest.sha256(manifest.ROOT / HMM_CRITERIA)
        rival.mkdir(exist_ok=True)
        if (saved := read(prepared)) is None:
            regime, pins = hmm.archive(source, rival, START, border)
            history = engine_model.Features(past, START, border, hmm=regime)
            policy = teach(rival, approved, trades, history, logged, scan, book, border, folds, off,
                           threads=threads, check=check, hmm_months=pins, inputs_folder=folder)
            write_once(rival / "policy.json", policy)
            trial = {"policy": manifest.sha256(rival / "policy.json"), "opening": manifest.sha256(rival / OPENING)}
            saved = {"pins": trial, "elapsed_s": time.monotonic() - began}
            write_once(prepared, saved)
        return {**saved["pins"], "criteria_sha256": criteria}
    except Through as held:
        raise held.error from None
    except Exception as error:   # noqa: BLE001 - a failed rival leaves the round's model alone
        return {"why": f"{type(error).__name__}: {error}"[:200]}


def set_aside(path, body):
    """A file that only the comparisons need. One that can not be made or written leaves them out by name, and never stops the round."""
    try:
        path.parent.mkdir(exist_ok=True)
        atomic_write(path, json.dumps(body() if callable(body) else body))
    except Exception as error:   # noqa: BLE001
        print(f"{path.name} of the comparisons was not written: {type(error).__name__}: {error}", flush=True)


def rows_mark(got):
    """A digest of the rows and results of a table that models learn from."""
    whole = {"got": got, "at": np.arange(len(got["coin"])), "line": got["source"]}
    return {"mark": engine_model.mark_of(whole, whole["at"], None)}


def crowd_pins(folder):
    """What the basket of CRITERIA-10 is and began with, for the lock."""
    try:
        return {"criteria_sha256": manifest.sha256(manifest.ROOT / COMPARE_CRITERIA), "crowd_sha256": manifest.sha256(folder / CROWD), "crowd_definition_sha256": read(folder / CROWD)["definition_sha256"]}
    except Exception as error:   # noqa: BLE001
        return {"why": f"{type(error).__name__}: {error}"[:200]}


def capped_pins(folder):
    return {name: manifest.sha256(folder / CAPPED_TRIAL / name) for name in ("policy.json", OPENING)}


def teach_capped(folder, past, approved, trades, got, logged, scan, book, border, folds, off, *, threads, check):
    """The model once more with its exceptional wins cut (CRITERIA-10 point 6), from the same table while it is still there. Any fault is named and leaves the round's model alone."""
    rival, began, mine = folder / CAPPED_TRIAL, time.monotonic(), {}
    try:
        check = through(check)
        check()
        rival.mkdir(exist_ok=True)
        if read(rival / "prepared.json") is None:
            history = engine_model.Features(past, START, border) if got is None else got["features"]
            policy = teach(rival, approved, trades, history, logged, scan, book, border, folds, off, threads=threads, check=check, inputs_folder=folder, got=got, keep=mine, cap=True)
            if mine and rows_mark(mine["got"]) != read(folder / TAUGHT):
                raise ValueError("not comparable: after a stop its rows or results are not those the round's model learned from")
            write_once(rival / "policy.json", policy)
            write_once(rival / "prepared.json", {"elapsed_s": time.monotonic() - began})
        return capped_pins(folder)
    except Through as held:
        raise held.error from None
    except Exception as error:   # noqa: BLE001
        return {"why": f"{type(error).__name__}: {error}"[:200]}


NOT_COMPARED = "Comparisons (criteria 10) were not made: the round was stopped while they ran. Its exam was sealed before them and is whole."


def compared(make):
    """The comparisons of CRITERIA-10, for the report only. They come when the exam is sealed; whatever goes wrong here is named and changes nothing."""
    try:
        return json.loads(json.dumps(engine_exam.json_figures(make()), allow_nan=False))
    except Through as held:
        raise held.error from None
    except Exception as error:   # noqa: BLE001
        return {"lines": [f"Comparisons (criteria 10) unavailable: {type(error).__name__}: {error}"[:300]]}


def comparisons(folder, pins, season, parts, watch, books, arms, refused, months, folds, grid, window, seen, trades, history, *, check, threads):
    """parts, watch: of the model that adapts. arms: what the exam said of each of its accounts. trades: the engine's, for the lines of the basket."""
    began, end, normal, check = time.monotonic(), window[1], books["challenger"], through(check)
    made, out = {}, {"arms": {}, "pairs": {}, "failed": {}, "rules": {}, "frozen": False, "elapsed_s": 0.0}

    def alone(name, step):
        try:
            check()
            step()
        except Exception as error:   # noqa: BLE001 - one comparison less
            out["failed"][name] = f"{type(error).__name__}: {error}"[:200]

    def fair(got, some):
        return [{**part, "fair": on_grid(grid, got["coins"][got["coin"][part["at"]]], got["decision_ms"][part["at"]])} for part in some]

    def by_list(name, own, some):
        some = [engine_compare.without_model(part) for part in some]
        made[name] = own.account(some, None, end)
        out["arms"][name] = engine_compare.figures(made[name], window, seen, could=engine_compare.eligible(some), stopped=own.account(some, None, end, demo_rules=True), costs_up=own.account(engine_compare.costs_up(some), None, end))

    def lists():
        by_list(engine_compare.LISTS, season, parts)
        out["pairs"]["lists against the model"] = engine_compare.paired(made[engine_compare.LISTS], normal, window)

    def capped():
        if "why" in pins["capped"]:
            raise ValueError(pins["capped"]["why"])
        if pins["capped"] != capped_pins(folder):
            raise ValueError("its files changed after the lock")
        rival = folder / CAPPED_TRIAL
        out["elapsed_s"] = read(rival / "prepared.json")["elapsed_s"]
        policy = read(rival / "policy.json")
        armed = Season(rival, policy, engine_policy.load(policy), season.got, policy["features"], season.lone, season.off, season.closes, folds, threads=threads, check=check)
        some, own = armed.year(window, months)
        some = fair(season.got, some)
        book = made[engine_compare.CAPPED] = armed.account(some, own, end)
        out["arms"][engine_compare.CAPPED] = engine_compare.figures(book, window, seen, could=engine_compare.eligible(some), stopped=armed.account(some, own, end, demo_rules=True))
        out["pairs"]["capped against the model"] = engine_compare.paired(book, normal, window)
        if engine_compare.LISTS in made:
            out["pairs"]["capped against the lists"] = engine_compare.paired(book, made[engine_compare.LISTS], window)

    def basket():
        if "why" in pins:
            raise ValueError(pins["why"])
        if pins["crowd_sha256"] != manifest.sha256(folder / CROWD) or pins["criteria_sha256"] != manifest.sha256(manifest.ROOT / COMPARE_CRITERIA):
            raise ValueError("its list or its rules changed after the lock")
        opening = read(folder / CROWD)
        later = {one["known_before_ms"]: one for one in read(folder / CROWD_MONTHS)["lists"] if window[0] < one["known_before_ms"] < end}
        if sorted(later) != months_in(*window):
            raise ValueError("a month has no list")
        later = [later[at] for at in sorted(later)]
        out["frozen"] = pins["crowd_definition_sha256"] in (manifest.ROOT / COMPARE_CRITERIA).read_text(encoding="utf-8")
        out["rules"] = {engine_exam.month_of(one["known_before_ms"]): one["rules"] for one in (opening, *later)}
        got = engine_model.joined(partial(trades, check=check), engine_model.Features(history.history, START, end), lines_in(*(one[word] for one in (opening, *later) for word in ("five", "two"))), START, end)
        for name, word in ((engine_compare.TWO, "two"), (engine_compare.FIVE, "five")):
            policy = {"approved": opening[word], "model_text": None, "development": None, "model_version": None, "no_model": True}
            own = Season(folder, policy, {"trade": None}, got, [], season.lone, season.off, season.closes, [], threads=threads, check=check)
            by_list(name, own, fair(got, own.year(window, [one[word] for one in later])[0]))
        out["pairs"]["five against two"] = engine_compare.paired(made[engine_compare.FIVE], made[engine_compare.TWO], window)
        out["left_out"] = sorted(got["out_of_it"])
    alone(engine_compare.LISTS, lists)
    alone(engine_compare.CAPPED, capped)
    if end <= engine_compare.UNSEEN:
        alone("the crowd basket", basket)
    else:
        out["waits"] = engine_compare.WAITS
    out["normal"] = {"could": engine_compare.eligible(parts), "taken": len(normal["taken"]), "same_bets": engine_compare.same_bets(normal), "refusals": engine_compare.refusals(parts, refused)}
    out["elapsed_s"] += time.monotonic() - began
    return {**out, "lines": engine_compare.lines(out, arms, money)}


def hmm_gate(on, off, window):
    lead = on["net_usd"] - off["net_usd"]
    share = engine_exam.better(on, off, window)
    if share is None:
        raise ValueError("the paired-week comparison could not be calculated")
    passed = on["net_usd"] > 0 and lead >= 1 and share >= .95 and on["drawdown"] <= off["drawdown"] and on["demo_stop_ms"] is None
    return {"lead_usd": lead, "ahead_share": share, "passed": passed}


def compare_hmm(folder, source, trial, history, season, books, months, folds, grid, window, *, check, threads):
    rival = folder / HMM_TRIAL
    first_look = "First look for the Bitcoin HMM. The round uses the model without HMM."
    began = time.monotonic()
    try:
        if "why" in trial:
            return {"said": f"{first_look} Comparison unavailable: {trial['why']}"[:300], "promotes": False}
        if trial != {"policy": manifest.sha256(rival / "policy.json"), "opening": manifest.sha256(rival / OPENING),
                     "criteria_sha256": manifest.sha256(manifest.ROOT / HMM_CRITERIA)}:
            raise ValueError("the HMM opening changed after the lock")
        policy = read(rival / "policy.json")
        check = through(check)
        check()
        _, end = window
        regime, pins = hmm.archive(source, rival, START, end, policy["hmm_months"])
        features = engine_model.Features(history.history, START, end, hmm=regime)
        got = {key: value for key, value in season.got.items() if key not in ("features", "x", "place")}
        got["features"] = features
        armed = Season(rival, policy, engine_policy.load(policy), got, policy["features"], season.lone, season.off,
                       season.closes, folds, threads=threads, check=check)
        parts, watch = armed.year(window, months)
        for part in parts:
            part["fair"] = on_grid(grid, got["coins"][got["coin"][part["at"]]], got["decision_ms"][part["at"]])
        on, on_demo = armed.account(parts, watch, end), armed.account(parts, watch, end, demo_rules=True)
        standard = hmm_gate(on, books["challenger"], window)
        demo = hmm_gate(on_demo, books["challenger under Demo's own rules"], window)
        unknown = set(on["no_stop"]) | set(on_demo["no_stop"]) | set(features.wrong)
        return {"said": first_look, "promotes": False, "standard": standard, "demo": demo, "unread": sorted(unknown),
                "status": {month: {"fit": item["fitted"], "why": item["why"]} for month, item in pins.items() if item["why"]},
                "elapsed_s": time.monotonic() - began + read(rival / "prepared.json")["elapsed_s"]}
    except Through as held:
        raise held.error from None
    except Exception as error:   # noqa: BLE001 - the round's own exam can still finish
        return {"said": f"{first_look} Comparison unavailable: {type(error).__name__}: {error}"[:300], "promotes": False}


NO_SUCH = (({"cpi_mom_pct", "cpi_surprise", "cpi_core_mom_pct", "cpi_core_surprise"}, "cpi_yoy_pct"),      # the release is there and this number is not in it: nobody published it (December 2025, after the shutdown)
           ({"whale_btc_net_cum_usd", "whale_stable_minted_7d_musd", *(f"whale_{coin}_net_{span}_musd" for coin in ("btc", "eth", "stable") for span in ("24h", "7d"))}, "whale_posts_24h"))      # features.whales: a message whose words of then nobody has


def no_such(x, names, clock):
    """[hour, number]: empty because the number does not exist, not because we lost it (CRITERIA-4 D5: "finite or explicitly unavailable at decision"). It is worked out from what the
    model reads anyway, and only says which hours count: no model ever sees it."""
    at, out = {name: i for i, name in enumerate(names)}, np.zeros(x.shape, bool)
    col = lambda name: x[:, at[name]] if name in at else np.full(len(x), np.nan)   # noqa: E731
    for mine, beside in NO_SUCH:
        out[:, [at[name] for name in mine if name in at]] = np.isfinite(col(beside))[:, None]
    quiet = np.r_[0, np.cumsum((col("liq_long_1d_musd") == 0) & (col("liq_short_1d_musd") == 0))]
    since = np.searchsorted(clock, clock - 7 * engine_model.DAY_MS, side="right")
    week = (quiet[1:] - quiet[since] == np.arange(len(x)) + 1 - since) & (clock - 7 * engine_model.DAY_MS >= clock[0] - engine_model.HOUR_MS if len(clock) else False)
    for name, none in (("bar_close_pos_1h", col("bar_range_1h_pct") == 0), ("taker_1h", col("volume_1h_ratio") == 0), ("liq_long_share_7d", week)):      # 0 divided by 0
        if name in at:
            out[:, at[name]] = none
    return out & np.isnan(x)


def common_grid(features, listed, whole, names, book, runtime, lone, window, *, check, threads, progress):
    """The exam's one set of moments, the same for every arm and made before one of them decides. listed: {coin: the hours of the year at which it could be traded, as was
    known then}, from the exchange's own files and not from the inputs: what is lost later stays in it as lost. whole: {coin: the hours whose candles were all there}.
    An hour in which a number that was there before is gone while its feed says it is fresh is skipped, for every arm alike, and stays lost in the count of its month; a number
    that does not exist (no_such) is not gone. Returns ({coin: its hours}, {coin: what the scan said and which feeds are not there, per hour}, {coin: {month: hours lost}}, {month: hours
    skipped}, {number: in how many hours it took one}, {number that never was there while its feed was fresh: in how many hours})."""
    feeds, notes, out, left, torn, empty, stood = {}, {}, {}, {}, Counter(), Counter(), set()
    for name, feed in feeds_of(book).items():
        feeds.setdefault(feed, []).append(names.index(name))
    for number, symbol in enumerate(sorted(listed)):   # every coin at every hour it can be traded, signal or not
        check()
        progress(number, len(listed))
        asked, got = listed[symbol], features.safe(symbol)
        if got is not None:
            if features.names != names:
                raise ValueError("the exam months have other inputs than the model")
            clock, _, own = got
            there = engine_model._found(features.market[0], clock)
            x, clock = np.column_stack([features.market[2][there[there >= 0]], own[there >= 0]]), clock[there >= 0]
            fair = (x[:, names.index(PERPETUAL)] == 1) & np.isin(clock, asked) & np.isin(clock, whole.get(symbol, ()))
            holes, gone, none = {}, np.zeros(len(x), bool), no_such(x, names, clock)
            for feed, mine in feeds.items():
                state = x[:, names.index(f"{feed}__state")] if f"{feed}__state" in names else np.full(len(x), np.nan)
                there = np.isfinite(x[:, mine])
                holes[feed] = ~np.isin(state, (0, 1, 2, 3)) | (state == 0) & ~there.any(axis=1)
                away = (state == 0)[:, None] & ~there & fair[:, None] & ~none[:, mine]
                lost = away & np.maximum.accumulate(there, axis=0)      # not the start of a long look back
                gone |= lost.any(axis=1)
                stood.update(names[column] for column, one in zip(mine, there.any(axis=0)) if one)
                for column, before, never in zip(mine, lost.sum(axis=0).tolist(), away.sum(axis=0).tolist()):
                    empty[names[column]] += before
                    empty[names[column], "never"] += never
            torn.update(per_month(clock[fair & gone]))
            by_month(left, symbol, asked[~np.isin(asked, clock[fair])])
            fair &= ~gone
            x, clock, holes = x[fair], clock[fair], {feed: bad[fair] for feed, bad in holes.items()}
        else:
            by_month(left, symbol, asked)
        if got is None or not len(clock):
            continue
        said = engine_policy.scan_scores(runtime, engine_policy.as_demo(x, names, lone), threads=threads)
        out[symbol], notes[symbol] = clock, (clock, np.isfinite(said).all(axis=0), said[0] > 0, said[1] > 0, holes)   # without a scan model nothing is judged
    progress(len(listed), len(listed))
    return out, notes, left, torn, {name: empty[name] for name in names if empty[name]}, {name: count for name in names if name not in stood and (count := empty[name, "never"])}


def counted(grid, notes):
    """(what the scan judged, the feeds that are not whole), on the hours that count in the end."""
    judged, holes = {"moments": 0, "long_above_0": 0, "short_above_0": 0}, set()
    for symbol, hours in grid.items():
        clock, whole, long, short, bad = notes[symbol]
        mine = np.isin(clock, hours)
        for name, which in zip(judged, (whole, long, short)):
            judged[name] += int((which & mine).sum())
        holes.update(feed for feed, rows in bad.items() if (rows & mine).any())
    return judged, holes


def per_month(hours):
    return {str(month): int(count) for month, count in zip(*np.unique(hours.astype("datetime64[ms]").astype("datetime64[M]").astype(str), return_counts=True))}


def months_left(grid, listed, window):
    """{month: [coin-hours that count, coin-hours in which a coin could be traded]}."""
    have, whole = Counter(), Counter()
    for out, coins in ((have, grid), (whole, listed)):
        for hours in coins.values():
            out.update(per_month(hours))
    return {month: [have[month], whole[month]] for month in engine_exam.months_of(window)}


def same_hours(folder, grid):
    """(the hours of this exam, written down when they are first known: a retry before the seal scores these, never others; how many of them are not there any more or new)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(folder) / "exam-hours.parquet"
    if path.is_file():
        saved = pq.read_table(path)
        saved = dict(per_coin(saved["symbol"], saved["decision_ms"].to_numpy()))
        same = {symbol: np.intersect1d(hours, saved[symbol]) for symbol, hours in grid.items() if symbol in saved}
        many = lambda one: sum(map(len, one.values()))   # noqa: E731
        return same, many(saved) + many(grid) - 2 * many(same)
    with atomic_output(path) as draft:
        pq.write_table(pa.table({"symbol": pa.array(np.repeat(np.array(list(grid), dtype=object), [len(hours) for hours in grid.values()]).tolist(), pa.string()),
                                 "decision_ms": np.concatenate([np.empty(0, np.int64), *grid.values()])}), draft)
    return grid, 0


def per_coin(symbols, values):
    """(coin, its values) for each coin, with one sort for all of them."""
    import pyarrow as pa

    codes = (symbols.combine_chunks() if isinstance(symbols, pa.ChunkedArray) else pa.array(symbols, pa.string())).dictionary_encode()
    place = codes.indices.to_numpy(zero_copy_only=False)
    order = np.argsort(place, kind="stable")
    edges = np.searchsorted(place[order], np.arange(len(codes.dictionary) + 1))
    return [(symbol, values[order[edges[number]:edges[number + 1]]]) for number, symbol in enumerate(codes.dictionary.to_pylist())]


def by_month(left, symbol, hours):
    """Adds these hours of a coin to {coin: {month: hours left out}}."""
    if len(hours):
        left[symbol] = dict(Counter(left.get(symbol, {})) + Counter(per_month(hours)))


def without(grid, unread):
    """The hours of a coin whose files the engine could not read leave the grid, for every arm: nobody has a signal there. A single trade without a result stays:
    that it can not be simulated was not known when it was decided. Returns {coin: {month: hours left out}}."""
    left = {}
    for symbol in set(unread) & grid.keys():
        by_month(left, symbol, grid[symbol])
        grid[symbol] = grid[symbol][:0]
    return left


on_grid = engine_incumbent.at_whole_hours


ACCOUNT = ["symbol", "decision_ms", "side", "entry_ms", "exit_ms", "known_ms", "reason", "net_bps", "mae_bps", "stop_bps", "expected_cost_bps", "market"]   # what an account and its summary read of a trade
PART = 1_000_000   # entries of the old champion the engine answers at a time, half a GB
CAN_NOT = "The incumbent could not sit the exam: "


class OpponentOut(Exception):
    """The comparison with the incumbent is withheld, and why. By CRITERIA D there is no champion then."""


class Through(BaseException):
    """Pause or Stop on its way out through the guard around the incumbent."""


def through(check):
    def asked():
        try:
            check()
        except Exception as error:
            held = Through()
            held.error = error
            raise held from None
    return asked


@contextmanager
def opponent():
    """Around everything of the incumbent: whatever fails there withholds the comparison, it never ends the round. A coin that can not be read any
    more is the round's own matter."""
    try:
        yield
    except (OpponentOut, engine_model.Unreadable):
        raise
    except Exception as error:   # noqa: BLE001
        raise OpponentOut(f"{CAN_NOT}{type(error).__name__}: {error}"[:300]) from None


def tried(step):
    """What step says is wrong with the incumbent, or why it failed, or None."""
    try:
        with opponent():
            return step()
    except OpponentOut as out:
        return str(out)
    except Through as held:
        raise held.error from None


def sit(*args, check, **more):
    """The exam of CRITERIA D, written down as opened (engine_exam.opened) before anything of it is read."""
    try:
        return examined(*args, check=check, **more)
    except Through as held:
        raise held.error from None


def examined(root, folder, policy, runtime, why_not, history, trades, engine, book, listed, whole, lock, window, seen_months, logged, off, *, check, threads, progress, uncounted=None, hmm_trial=None, comparison=None):
    """One exam. uncounted: why discovery was off, so that the number of trials is not known. The hours come first, then every arm of the challenger, then the old champion on the same hours; whatever goes wrong there withholds the comparison
    and touches no other arm. history: the inputs of every year up to the end of the exam."""
    display = exam_display(root, folder, lock, window=window, month_progress=partial(progress, detail_only=True))
    listed = {symbol: hours[(hours >= window[0]) & (hours < window[1])] for symbol, hours in listed.items()}      # the engine knows them since 2020
    lone, names, opening = lone_feeds(folder), policy["features"], policy["approved"]
    grid, notes, left, torn, empty, never = common_grid(history, listed, whole, names, book, runtime, lone, window, check=check, threads=threads,
                                                         progress=partial(progress, part="exam-coin-hours"))

    months = read(folder / MONTHS)["lists"]
    folds = read(folder / PER_FOLD)["folds"]
    got = engine_model.joined(trades, history, lines_in(opening, *months, *folds), START, window[1], trade_log.usable(logged, window[1], 0))
    unread = {**got["out_of_it"], **history.wrong}
    not_read = without(grid, unread)
    grid, drift = same_hours(folder, grid)
    met = got["odd"]
    odd = {what: many for what, many in {"late minutes": met.get("late minutes", 0), "late payments": met.get("late payments", 0),
                                         "files that can not be read": len({*met.get("unreadable files", ()), *unread}), "hours that differ between two tries": drift,
                                         **{f"hours without {name}, which never was there while its feed is fresh": many for name, many in never.items()}}.items() if many}      # met, named, gone on; and nobody is promoted on it
    judged, holes = counted(grid, notes)
    by_months = months_left(grid, listed, window)
    ours = months_left(grid, {symbol: hours for symbol, hours in listed.items() if np.isin(whole.get(symbol, ()), hours).any()}, window)      # beside it: without the coins that never had a candle of ours in the year

    season = Season(folder, policy, runtime, got, names, lone, off, engine.closes(window[1], lock=lock), folds, threads=threads, check=check)
    arms = {"challenger": {}, "fixed": {"monthly": False, "moving": False}, "without switching": {"moving": False}, "without the months": {"monthly": False}}   # the last two are shown only, never chosen from
    walked = {}
    for name, how in arms.items():
        walked[name] = season.year(window, months, **how)
        for part in walked[name][0]:
            part["fair"] = on_grid(grid, got["coins"][got["coin"][part["at"]]], got["decision_ms"][part["at"]])
    (adaptive, watch), (fixed, still), end = walked["challenger"], walked["fixed"], window[1]
    books = {name: season.account(*walked[name], end, **(display(name) if name in ("challenger", "fixed") else {})) for name in arms}
    books["without portfolio awareness"] = season.account(adaptive, None, end)
    books["challenger under Demo's own rules"] = season.account(adaptive, watch, end, demo_rules=True)
    books["fixed under Demo's own rules"] = season.account(fixed, still, end, demo_rules=True)
    books["take every approved signal"] = season.every(fixed[0], end)
    books["no trades"] = engine_exam.account([], end_ms=end)
    decided(folder, {**{name: (parts, books[name]) for name, (parts, _) in walked.items()}, "without portfolio awareness": (adaptive, books["without portfolio awareness"])})
    said, refused = became(folder, adaptive, books["challenger"], watch, end)

    mine = [trade for trade in books["challenger"]["taken"] if not trade["imputed"]]
    if mine:   # the inputs of the trades it really made, for the log
        table = {"got": got, "at": np.array([trade["row"] for trade in mine]), "line": np.array([trade["line"] for trade in mine])}
        for trade, x in zip(mine, engine_model.inputs(table, np.arange(len(mine)), names, lone)[:, :len(names)]):
            trade["features"] = dict(zip(names, map(float, x)))

    def conclude(blind=()):
        blind = sorted({*blind, *(symbol for one in books.values() for symbol in one.get("no_stop", ()))})
        return (engine_exam.judge(books["challenger"], books.get("incumbent"), books["fixed"], plain=books["without portfolio awareness"], inputs_complete=not (holes or blind or odd or uncounted),
                                  missing=[*sorted(holes), *([f"the count of ideas, because discovery was off ({uncounted})"] if uncounted else []), *(f"{what} ({many:,})" for what, many in odd.items()), *(f"the stop or the costs of a signal of {symbol}" for symbol in blind)], window=window, hours=by_months),
                {name: engine_exam.said_of(one, window, set(seen_months)) for name, one in books.items()})
    lost, verdict = {}, None
    if not why_not:
        try:
            with opponent():   # to its last number, before anything is written down
                word = engine_incumbent.Word(root, folder, check=through(check))
                asked, lost, note = engine_incumbent.entries(folder)
                if thin := [month for month, (have, all_) in by_months.items() if 2 * (have - lost.get(month, 0) / 60) < all_]:
                    raise OpponentOut(CAN_NOT + "too few hours are left in " + "; ".join(
                        f"{month}: of {by_months[month][1]:,} coin-hours {by_months[month][0]:,} count for every arm, and its own candles miss {lost.get(month, 0) // 60:,}" for month in thin) + ". Half is needed.")
                books["incumbent"], remark, unknown = incumbent_account(root, word, asked, note, old_champions(asked, engine.moments, lock, grid), grid, silent=met.get("silent coins") or {}, end_ms=end, **display("incumbent", "auto_bodem"))
                verdict, made = conclude(unknown)
        except OpponentOut as out:
            why_not = str(out)
    if why_not:
        books.pop("incumbent", None)
        if read(folder / WITHHELD) is None:
            write_once(folder / WITHHELD, {"why": why_not})
        (verdict, made), remark = conclude(), why_not
    bets = {name: engine_exam.open_bets(books[name], season.risk(watch), window) for name in ("challenger", "without portfolio awareness")}
    with atomic_output(folder / EXAM_TRADES) as draft:   # to the log of closed trades only when the verdict is sealed
        draft.write_text("".join(json.dumps({**trade, "source": "exam"}) + chr(10) for trade in mine), encoding="utf-8")
    trial = compare_hmm(folder, *hmm_trial, history, season, books, months, folds, grid, window, check=check, threads=threads) if hmm_trial is not None else None
    return {"window": list(window), "label": engine_exam.label_of(root, folder), "seen_months": seen_months, "verdict": verdict, "scan_judged": judged, "signals": said,
            **({"hmm": trial} if trial is not None else {}),
            "arms": made, "demo": demo_start(folder, season, adaptive, watch, months[-1], end), "refused": refused, "bets": bets, "folds": season.folds(months), "adaptive": season.told(adaptive, watch), "fixed_list": season.told(fixed, still),
            "incumbent_kind": "breakout champion", "incumbent_said": remark, "incumbent_minutes_lost": lost, "left_out": {"outside the common moments": int(sum((~part["fair"]).sum() for part in adaptive))}, "coins": len(grid),
            "coins_left_out": unread, "coin_months_left_out": left, "not_read": not_read, "hours_with_a_number_gone": dict(torn), "hours_skipped": empty, "silent_coins": sorted(met.get("silent coins") or {}), "hours_by_month_of_our_coins": ours, "met": odd,
            "not_simulated": {name: arm["not_simulated"] for name, arm in made.items() if arm["not_simulated"]}, "hours_by_month": by_months, "feeds_not_whole": sorted(holes),
            **({"comparison": partial(comparisons, folder, comparison, season, adaptive, watch, books, made, refused, months, folds, grid, window, set(seen_months), trades, history, check=check, threads=threads)}
               if comparison is not None else {})}      # not made yet: _run seals this exam first


class Season:
    """What the arms of an exam share: the followed signals, the models, and the prices behind the risk of two trades."""

    def __init__(self, folder, policy, runtime, got, names, lone, off, closes, folds, *, threads, check):
        self.folder, self.policy, self.runtime, self.got, self.names, self.lone, self.off, self.closes, self.threads, self.check = folder, policy, runtime, got, names, lone, off, closes, threads, check
        self.kept, self.risks = {}, {}
        # The folds once more, each with the list and the model of its own beginning. What still waited for its result at the border waits here too, with the prediction
        # of then: every later border asks the tests of time again.
        self.starts, self.gone, self.begin = [], [], None
        import lightgbm as lgb
        for row, text in zip(folds, read(folder / OPENING)["models"]):
            first, last = row["fold_start_ms"], row["fold_end_ms"]
            start = {"lines": row["lines"]}, lambda text=text: lgb.Booster(model_str=text) if text else None, (first, last)
            self.starts.append((*start, list(self.gone), self.begin))
            walked, watch = engine_adaptive.walk(got, self.parts(("fold", first), *start, (), False), kept=self.begin)
            watch.advance(last)
            self.gone, self.begin = [*self.gone, *walked], watch.kept(last)

    def model(self, approved):
        """The model of a month: taught on what was known 15 days before its border, once; a stopped exam reads it again when it was taught exactly these rows."""
        import lightgbm as lgb

        border, path = approved["known_before_ms"], self.folder / "month-models" / f"{approved['known_before_ms']}.json"
        if not approved["lines"] or self.policy.get("no_model"):
            return None
        table = engine_model.listed(self.got, approved, self.off)
        inputs = (read(self.folder / EXAM_TABLE) or {}).get("manifest")
        if "hmm_months" in self.policy:
            pins = read(self.folder / "hmm-months.json") or self.policy["hmm_months"]
            if self.folder.name == HMM_TRIAL:
                inputs = (read(self.folder.parent / EXAM_TABLE) or {}).get("manifest")
            inputs = [inputs, manifest.digest({month: item for month, item in pins.items() if int(month) < border})]
        cap = {"cap": True} if "win_cap" in self.policy else {}
        if cap:
            inputs = [(read(self.folder.parent / EXAM_TABLE) or {}).get("manifest"), {"win_cap": self.policy["win_cap"]}]
        taught, saved = engine_model.mark_of(table, engine_model.known_before(table, border), inputs), None
        try:
            saved = read(path)
        except ValueError:   # damaged: made again
            pass
        if saved is None or saved.get("taught") != taught or saved.get("sha256") != manifest.digest(saved.get("model_text")):
            self.check()
            booster = engine_model.fit_trades(table, self.names, border, threads=self.threads, **cap)
            text = booster and booster.model_to_string()
            saved = {"taught": taught, "model_text": text, "sha256": manifest.digest(text)}
            path.parent.mkdir(exist_ok=True)
            atomic_write(path, json.dumps(saved))
        return lgb.Booster(model_str=saved["model_text"]) if saved["model_text"] else None

    def part(self, name, approved, booster, border, first, last):
        """The signals of a list between two moments, scored once for all arms."""
        if (name, last) not in self.kept:
            self.check()
            self.kept[name, last] = engine_model.scored(self.got, approved, self.off, booster(), self.names, self.lone, first, last, threads=self.threads)
        return {**self.kept[name, last], "approved": approved, "border_ms": border, "from_ms": first, "to_ms": last}

    def parts(self, name, approved, booster, window, months, monthly):
        """An opening and the months after it, each from the day it was ready."""
        inside = [one for one in months if window[0] < one["known_before_ms"] < window[1]] if monthly else []
        starts = [window[0], *(one["known_before_ms"] + engine_adaptive.READY_MS for one in inside)]
        out = []
        for number, (one, first, last) in enumerate(zip([approved, *inside], starts, [*starts[1:], window[1]])):
            out.append(self.part(number and one["known_before_ms"] or name, one, partial(self.model, one) if number else booster, one["known_before_ms"] if number else window[0], first, last))
        return out

    def year(self, window, months, *, monthly=True, moving=True):
        parts = self.parts("opening", self.policy["approved"], lambda: self.runtime["trade"], window, months, monthly)
        return engine_adaptive.walk(self.got, parts, moving=moving, kept=self.begin, before=self.gone, threshold=self.policy["development"] if self.policy["model_text"] else None)

    def risk(self, watch):
        """One a watch: the prices are the same for all, the followed signals are its own."""
        if id(watch) not in self.risks:
            self.risks[id(watch)] = portfolio.Risk(*self.closes, watch.shadows())
        return self.risks[id(watch)]

    def account(self, parts, watch, end_ms, **more):
        """An arm's account. watch: with portfolio awareness, on what this arm followed; None: without it, the best line of each coin, the most traded coin first."""
        blind = set()

        def trades():
            for part in parts:
                self.without_costs(part, blind)
                rows = np.flatnonzero(engine_adaptive.passed(part) & part.get("fair", True))
                if watch is None:
                    rows = engine_adaptive.one_a_coin(part, rows)
                rows = rows[engine_adaptive.by_volume(self.got, part["at"][rows])]
                yield from self.with_stop(part, rows, blind)
        return {**engine_exam.account(trades(), end_ms=end_ms, risk=watch and self.risk(watch), **more), "no_stop": blind}

    def without_costs(self, part, blind):
        """A signal in the common hours whose expected costs nobody knows has no prediction: it is named, and the comparison is withheld."""
        lost = part.get("fair", True) & (part["why"] == 0) & ~np.isfinite(self.got["expected_cost_bps"][part["at"]])
        blind.update(self.got["coins"][self.got["coin"][part["at"][lost]]].tolist())

    def with_stop(self, part, rows, blind):
        """No trade without the size of its loss: a signal without a result whose stop nobody knows is named, and the comparison is withheld."""
        version = part["approved"].get("version") if "known_before_ms" in part["approved"] else self.policy["model_version"]      # a month's list names the model made with it
        for trade in engine_adaptive.details(part, rows):
            if math.isfinite(trade["net_bps"]) and trade["stop_bps"] > 0:
                yield {**trade, "model_version": version}
            else:
                blind.add(trade["symbol"])

    def every(self, part, end_ms):
        """Every signal of the opening list, one after the other."""
        blind = set()
        self.without_costs({**part, "why": np.zeros(len(part["at"]), np.int8)}, blind)
        rows = np.flatnonzero(part["fair"] & np.isfinite(self.got["expected_cost_bps"][part["at"]]))
        return {**engine_exam.account(self.with_stop(part, rows[engine_adaptive.by_volume(self.got, part["at"][rows])], blind), end_ms=end_ms), "no_stop": blind}

    def folds(self, months):
        """Both arms in every fold before the border, each starting again with 1,000 dollars: shown beside the exam, nothing is chosen from it."""
        out = []
        for approved, booster, span, gone, kept in self.starts:
            chosen, arms = engine_adaptive.cut(gone, span[0]), {}
            for name, how in (("adaptive", {}), ("fixed", {"monthly": False, "moving": False})):
                parts = self.parts(("fold", span[0]), approved, booster, span, months, how.get("monthly", True))
                walked, watch = engine_adaptive.walk(self.got, parts, moving=how.get("moving", True), kept=kept, before=gone, threshold=chosen)
                made = self.account(walked, watch, span[1])
                arms[name] = {key: made[key] for key in ("net_usd", "trades", "won", "drawdown")}
            out.append({"from_ms": span[0], "to_ms": span[1], **arms})
        return out

    @staticmethod
    def told(parts, watch):
        """What the page and the report show of an arm: per month its lists and threshold, every alarm and return, and how each line of today stands."""
        def stood(part, line):
            """Its word at the end of these months; that of an arm that never moves is the one it began with."""
            times, codes = watch.said[engine_adaptive.evidence.key_of(line)]
            return engine_adaptive.WHY[codes[max(bisect_left(times, part["to_ms" if watch.moving else "from_ms"]) - 1, 0)]]
        lines = lambda part: [{**{name: line[name] for name in ("strategy", "settings_id", "exit", "level")}, **line["scope"], "why": stood(part, line)} for line in part["approved"]["lines"]]   # noqa: E731
        return {"months": [{"border_ms": part["border_ms"], "from_ms": part["from_ms"], "lines": lines(part), "threshold": part["chosen"]} for part in parts], "story": watch.story, "days_left_out": watch.missed}


def lay_down(folder, border, policy, got, *, kept=None, start_policy=None, end_ms=None):
    """A month for Demo (engine/demo/adaptive_book.py): the sealed policy, and beside it the past signals of its lines that were known at the border."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    folder = Path(folder)
    keys = {number: engine_adaptive.evidence.key_of(line) for number, line in enumerate(got["asked"])}
    current = {engine_adaptive.evidence.key_of(line) for line in policy["approved"]["lines"]}
    seeded = set(kept["seen"]) | set(kept["state"]["lines"]) if kept is not None else set()
    clock = got["decision_ms"]
    at = np.flatnonzero(~got["logged"] & (
        (np.isin(got["source"], [n for n, key in keys.items() if key in current]) & (clock < border))
        | (np.isin(got["source"], [n for n, key in keys.items() if key in seeded]) & (clock < (end_ms or border)))))
    text = lambda values: pa.array(np.asarray(values, dtype=object).tolist(), pa.string())   # noqa: E731
    parquet = folder / f"month-{border}.parquet"
    with atomic_output(parquet) as draft:
        pq.write_table(pa.table({"line": text([keys[n] for n in got["source"][at].tolist()]), "symbol": text(got["coins"][got["coin"][at]]), "side": got["side"][at], "decision_ms": got["decision_ms"][at],
                                 "known_ms": got["known_ms"][at], "net_bps": np.where(got["failed"][at], np.nan, got["net_bps"][at]),
                                 "expected_cost_bps": got["expected_cost_bps"][at], "said": np.full(len(at), np.nan), "why": text([""] * len(at))}), draft, compression="zstd")
    if kept is not None:
        start = {"model_version": start_policy["model_version"], "kept": kept,
                 "lines": [line for n, line in enumerate(got["asked"]) if keys[n] in seeded], "end_ms": end_ms}
        start = json.loads(json.dumps(start, allow_nan=False))
        atomic_write(folder / "start.json", json.dumps({**start, "digest": manifest.digest(start)}))
    body = json.loads(json.dumps({"border_ms": border, "policy": policy, "parquet_sha256": manifest.sha256(parquet)}, allow_nan=False))
    atomic_write(folder / f"month-{border}.json", json.dumps({**body, "digest": manifest.digest(body)}))      # last: the month is there when this one is


def demo_start(folder, season, parts, watch, newest, end_ms):
    """What Demo needs to go on with the model that learned all year, now or later and without a new training (publish): the month of the exam's last day (its lists, the model and the
    threshold made with them), the past signals of its lines, and what the followed signals said at the end. Returns the digest of each file."""
    home, policy = folder / DEMO_START, season.policy
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir()
    lay_down(home, end_ms, month_of(season, parts, newest, end_ms), season.got, kept=watch.kept(end_ms), start_policy=policy, end_ms=end_ms)
    return {path.name: manifest.sha256(path) for path in sorted(home.iterdir()) if path.suffix in (".json", ".parquet")}


def month_of(season, parts, newest, end_ms):
    """The policy a model goes on with after a border: that month's lists, taught and with a threshold on what was known then."""
    booster, chosen = season.model(newest), engine_adaptive.cut([*season.gone, *parts], end_ms)
    return engine_policy.seal({**{name: value for name, value in season.policy.items() if name != "model_version"}, "cutoff_ms": end_ms - 1, "approved": newest, "model_text": booster and booster.model_to_string(),
                               "threshold_bps": chosen["threshold_bps"] if booster else None, "development": chosen})


def ranks_together(folder):
    """Whether this round was locked with the page of the edge list; an older model makes its later lists by the rules it was locked with (CRITERIA-9, point 10)."""
    return manifest.sha256(manifest.ROOT / EDGE_CRITERIA) in read(folder / engine_exam.LOCK)["criteria_sha256"]


def next_month(root, folder, ident, end_ms, features, engine, qualify, logged, *, lock, threads, check, progress):
    """The best model of this engine goes on learning in Demo by its own recipe: its rules, changes from losses, folds and switches of then, and this round's data, whose months
    this round's lock opened. One month file for its account, for the last border of this round. Says what was done, or None when there is nothing to do."""
    from engine.demo import adaptive_book, round_accounts
    from engine.learning.compass_round import directory

    if not is_engine_round(root, ident) or not ((old := directory(root, ident)) / DEMO_START).is_dir():
        return None
    home, made = Path(root) / adaptive_book.HOME / round_accounts.manifest_path(root, ident).stem, folder / "next-month"
    if not home.is_dir() or (home / f"month-{end_ms}.json").is_file():
        return None
    started, policy, folds = read(old / "round.json"), read(old / "policy.json"), read(old / PER_FOLD)["folds"]
    window, off, spans = (started["border_ms"], end_ms), frozenset(started["demo_off"]), [(row["fold_start_ms"], row["fold_end_ms"]) for row in folds]
    borders = [*(at for first, last in (*spans, window) for at in months_in(first, last)), end_ms]
    ideas = discovery.decided(old, sha) if (sha := read(old / engine_exam.LOCK).get("ideas_sha256")) else None
    lists = qualify.months(made / "months", borders, end_ms=end_ms, border=window[0], folds=spans, **discovery.tested(old, ideas), scan=read(old / "scan.json")["rules"], off=off, lock=lock, check=check, progress=progress,
                           together=ranks_together(old))
    made.mkdir(exist_ok=True)
    for source in (old / OPENING, folder / EXAM_TABLE):
        shutil.copyfile(source, made / source.name)
    if "hmm_months" in policy:
        regime, pins = hmm.archive(features, made, START, end_ms, policy["hmm_months"])
        policy = engine_policy.seal({**{key: value for key, value in policy.items() if key != "model_version"}, "hmm_months": pins})
        history = engine_model.Features(partial(features.history, lock=lock), START, end_ms, hmm=regime)
    else:
        history = engine_model.Features(partial(features.history, lock=lock), START, end_ms)

    def month():
        got = engine_model.joined(partial(engine.trades, every=True, lock=lock, check=check), history, lines_in(policy["approved"], *lists.values(), *folds), START, end_ms, trade_log.usable(logged, end_ms, 0))
        season = Season(made, policy, engine_policy.load(policy), got, policy["features"], lone_feeds(old), off, engine.closes(end_ms, lock=lock), folds, threads=threads, check=check)
        parts, _ = season.year(window, [lists[at] for at in borders])
        lay_down(home, end_ms, month_of(season, parts, lists[end_ms], end_ms), got)
    engine_model.without_unreadable(month)
    shutil.rmtree(made, ignore_errors=True)
    return f"The best model in Demo learned up to {time.strftime('%d %b %Y', time.gmtime(end_ms / 1000))} by its own recipe."


def decided(folder, arms):
    """exam-decisions.parquet: every signal of the year in every arm, as it was decided: by which list and model, with which costs and prediction, taken or not and why. No
    result stands in it. arms: {name: (its parts, its account)}."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    text = pa.dictionary(pa.int32(), pa.string())
    kinds = pa.schema([("arm", text), ("symbol", text), ("decision_ms", pa.int64()), ("line", text), ("side", pa.int8()), ("version", text), ("expected_cost_bps", pa.float32()), ("score_bps", pa.float64()),
                       ("accepted", pa.bool_()), ("became", text), ("beside", text)])
    with atomic_output(folder / DECISIONS) as draft, pq.ParquetWriter(draft, kinds, compression="zstd") as out:
        for arm, (parts, book) in arms.items():
            took = np.array([trade["row"] for trade in book["taken"]], np.int64)
            left = "no room, or another line of this coin first" if arm == "without portfolio awareness" else "its stop or costs are not known"
            for part in parts:
                got, at, ok, n = part["got"], part["at"], engine_adaptive.passed(part), len(part["at"])
                words, others, accepted = np.where(np.isnan(part["said"]), engine_adaptive.NO_MODEL, engine_adaptive.REFUSED).astype(object), np.full(n, "", object), np.isin(at, took)
                for place in np.flatnonzero(ok):
                    reason, charges = book["why"].get(int(at[place]), (None, ()))
                    words[place], others[place] = reason or left, ", ".join(f"{symbol} {charge * 1e4:.2f}" for symbol, charge in charges)
                words[accepted] = "traded"
                for code, why in enumerate(engine_adaptive.WHY):
                    if why:
                        words[part["why"] == code] = why
                words[~part["fair"]] = "outside the common moments"
                keys = [engine_adaptive.evidence.key_of(line) for line in part["approved"]["lines"]]
                coded = lambda values: pa.array(values, pa.string()).dictionary_encode()   # noqa: E731
                named = lambda places, names: pa.DictionaryArray.from_arrays(pa.array(np.asarray(places), pa.int32()), pa.array(list(names), pa.string()))   # noqa: E731
                out.write_table(pa.table([named(np.zeros(n, int), [arm]), named(got["coin"][at], got["coins"]), got["decision_ms"][at], named(part["line"], keys), got["side"][at], named(np.zeros(n, int), [part["approved"]["version"]]),
                                          got["expected_cost_bps"][at], part["said"], accepted, coded(words), coded(others)], schema=kinds))


def became(folder, parts, book, watch, end_ms):
    """exam-results.parquet: what every signal of the challenger's year came to, and when that was released. Returns (its word on each moment in counts, the refused ones by
    reason: how many, how many results were released before the end, and what those would have been; proxies, never added up as money of an account)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns, said, refused = {name: [] for name in ("symbol", "decision_ms", "line", "side", "exit_ms", "known_ms", "released_ms", "net_bps")}, Counter(), {}
    words = pq.read_table(folder / DECISIONS, columns=["became"], filters=[("arm", "=", "challenger")])["became"].to_numpy(zero_copy_only=False)
    start = 0
    for part in parts:
        got, at, ok, n = part["got"], part["at"], engine_adaptive.passed(part), len(part["at"])
        clock, keys, net = got["decision_ms"][at], [engine_adaptive.evidence.key_of(line) for line in part["approved"]["lines"]], got["net_bps"][at].astype(float)
        released = np.full(n, math.inf)
        for place, key in enumerate(keys):
            rows, seen = np.flatnonzero(part["line"] == place), watch.seen.get(key, {})
            days, back = np.unique(clock[rows] // engine_model.DAY_MS, return_inverse=True)
            released[rows] = np.array([seen.get(day, math.inf) for day in days.tolist()] or [math.inf], float)[back]
        known, mine = (released < end_ms) & np.isfinite(net), words[start:start + n]
        start += n
        best, stamp = engine_adaptive.one_a_coin(part, np.flatnonzero(part["fair"] & np.isfinite(part["said"]))), clock * 100_000 + got["coin"][at]
        said.update(engine_exam.told({"net_bps": np.where(known, net, np.nan)}, np.arange(n), best, np.isin(stamp[best], stamp[ok & part["fair"]])))
        for reason in sorted(set(mine) - {"traded", "outside the common moments"}):
            y, one = net[(mine == reason) & known], refused.setdefault(reason, Counter())
            one.update({"signals": int((mine == reason).sum()), "known": len(y), "would_have_won": int((y > 0).sum()), "would_have_lost": int((y < 0).sum()), "never_known": int(((mine == reason) & ~np.isfinite(net)).sum())})
        for name, values in (("symbol", got["coins"][got["coin"][at]]), ("decision_ms", clock), ("line", np.array(keys or [""], dtype=object)[part["line"]] if n else np.empty(0, object)), ("side", got["side"][at]),
                             ("exit_ms", got["exit_ms"][at]), ("known_ms", got["known_ms"][at]), ("released_ms", released), ("net_bps", net)):
            columns[name].append(values)
    with atomic_output(folder / RESULTS) as draft:
        pq.write_table(pa.table({name: pa.array(np.concatenate(some).tolist() if name in ("symbol", "line") else np.concatenate(some), pa.string() if name in ("symbol", "line") else None) for name, some in columns.items()}), draft, compression="zstd")
    return dict(said), {reason: dict(one) for reason, one in refused.items()}


def old_champions(asked, moments, lock, grid):
    """What became of the old champion's entries that fall in the common hours: the same engine as the challenger's."""
    import pyarrow as pa

    fair = asked.filter(on_grid(grid, asked["symbol"].to_pylist(), asked["decision_ms"].to_numpy()))
    if not len(fair):
        return fair.append_column("reason", fair["symbol"])
    parts, left, about = [], {}, {}
    for start in range(0, len(fair), PART):   # in the order asked
        got = moments(fair.slice(start, PART).select(["symbol", "decision_ms", "side"]), "auto_bodem", None, lock=lock)
        about = {**(got.schema.metadata or {}), **about}
        left.update(json.loads((got.schema.metadata or {}).get(b"left_out", b"{}")))
        parts.append(got.select(ACCOUNT))
        del got
    done = pa.concat_tables(parts).combine_chunks().replace_schema_metadata({**about, b"left_out": json.dumps(left, sort_keys=True).encode()})
    return done.append_column("sure", fair["sure"]).append_column("row", fair["row"])


def whole_answer(word):
    if word.missing:
        raise OpponentOut(f"{CAN_NOT}{word.missing:,} forecasts that decide its trades are missing.")


def exam_display(root, folder, lock, *, window=None, month_progress=None):
    progress = engine_exam.show_progress(root, folder, lock)

    def display(name, *args):
        observe = progress.arm(name, *args) if progress is not None else None
        if name != "challenger" or month_progress is None:
            return {"observe": observe} if observe else {}
        labels = engine_exam.months_of(window)
        ends = [engine_model.later(window[0], i + 1) for i in range(len(labels))]
        done = 0
        month_progress(done, len(labels), part="exam-months", labels=labels)

        def through(at):
            nonlocal done
            if observe:
                observe[1](at)
            if done < len(ends) and at >= ends[done]:
                done = bisect_right(ends, at, lo=done)
                month_progress(done, len(labels), part="exam-months")

        return {"observe": (observe[0] if observe else lambda _: None, through)}

    return display


def incumbent_account(root, word, asked, note, done, grid, *, observe=None, end_ms=math.inf, silent=None):
    """(account, remark, coins with a signal whose loss nobody knows) of the desk's old champion on the exam months: the breakout signals it scores above 0 (engine_incumbent), on the common
    moments, with the same costs and the same simulation as the challenger. Its word on a signal is asked when the account has room for it."""
    from engine.learning import champion_test
    import pyarrow as pa
    import pyarrow.compute as pc

    fair, clock = on_grid(grid, done["symbol"].to_pylist(), done["decision_ms"].to_numpy()), done["decision_ms"].to_numpy()
    whole, blind = np.empty(0, np.int64), []
    if len(done):
        number = lambda name: pc.cast(done[name], "float64").to_numpy(zero_copy_only=False)   # noqa: E731
        net, stop, lost = number("net_bps"), number("stop_bps"), pc.is_in(done["reason"], value_set=pa.array(engine_model.FAILED, pa.string())).to_numpy(zero_copy_only=False)
        quiet = np.isin(done["symbol"].to_numpy(zero_copy_only=False), list(silent or ()))      # few: only these are asked one by one
        for at in np.flatnonzero(quiet & np.isfinite(net)):      # as engine_adaptive.details
            lost[at] |= engine_adaptive.in_silence(silent, done["symbol"][at].as_py(), done["entry_ms"][at].as_py(), done["exit_ms"][at].as_py())
        known, end = stop > 0, clock + 14 * engine_model.DAY_MS + engine_model.HOUR_MS      # as engine_adaptive.details: its whole stop, when everybody could see it
        whole, blind = np.flatnonzero(fair & (np.isfinite(net) | lost & known)), sorted(set(done.filter(pa.array(fair & lost & ~known))["symbol"].to_pylist()))
        for name, values in (("net_bps", np.where(lost, np.fmin(-(stop + number("expected_cost_bps")), net), net)), ("mae_bps", np.where(lost, -stop, number("mae_bps"))), ("entry_ms", np.where(lost, clock, done["entry_ms"].to_numpy())),
                             ("exit_ms", np.where(lost, end, done["exit_ms"].to_numpy())), ("known_ms", np.where(lost, end, done["known_ms"].to_numpy()))):
            done = done.set_column(done.column_names.index(name), name, pa.array(values))
        done = done.append_column("imputed", pa.array(lost))
    names = pa.array(done["symbol"].to_pylist(), pa.string()).dictionary_encode()
    rank = np.argsort(np.argsort(np.array(names.dictionary.to_pylist() or [""], dtype=str)))[names.indices.to_numpy()]
    whole = whole[np.lexsort((rank[whole], clock[whole]))]   # row numbers in order of time, then of coin: the table itself can be 2 GB
    word.ahead(done.select(["symbol", "decision_ms", "side", "entry_ms", "exit_ms", "sure", "row"]).take(whole))
    book = engine_exam.account((trade for start in range(0, len(whole), 10_000) for trade in done.take(whole[start:start + 10_000]).to_pylist()), word=word, observe=observe, end_ms=end_ms)
    whole_answer(word)
    learned, day = champion_test.learned_until(str(root / engine_incumbent.MODEL)), lambda ms: time.strftime("%d %b %Y", time.gmtime(ms / 1000))
    return book, (f"The incumbent is the desk's old champion {note['model_sha256'][:8]}, taught up to {day(learned)}. It was chosen as the best model on later results: that flatters "
                  f"it, and only makes it harder to beat. It had {note['signals']:,} signals and could take {len(asked):,}; {len(asked) - len(done):,} of those lie outside the common moments, {int(fair.sum()) - len(whole):,} were "
                  f"refused by the desk's own rules (a stop wider than 6%). A forecast decided {word.asked:,} signals its account had room for. It decides at any minute, the engine at "
                  "the whole hour: that difference is its own and stays."), blind


def why_empty(folder):
    """The first reason of each line that did not pass, counted: a line can earn and still be too few, too lucky or too fragile."""
    import pyarrow.parquet as pq

    path = Path(folder) / SWEEP / "qualification.parquet"
    if not path.is_file() or "result" not in pq.read_schema(path).names:
        return ""
    counts = Counter(why for why in pq.read_table(path, columns=["result"])["result"].to_pylist() if why and not why.startswith("another setting"))
    return "First reasons: " + "; ".join(f"{reason} {count:,}" for reason, count in counts.most_common(5)) + "."


def money(value):
    return "not available" if value is None else f"${value:+,.2f}"


def hours_left(left):
    return f"{sum(sum(months.values()) for months in left.values()):,} in {len(left):,} coins"


def entry_said(threshold_bps, chosen):
    luck = "" if chosen["luck"] is None else f" The searched threshold of {chosen['searched_bps']:.1f} bps was found in {chosen['luck']:.0%} of the draws without any edge."
    if threshold_bps is None:
        return f"No threshold earned, so the model takes no trades.{luck}"
    if threshold_bps == engine_policy.COSTS:
        return ("Threshold not proven: the fixed one is used, the expected net result must be at least the expected costs. On made-up results without any skill that one "
                f"let trades through in about 1 of 4 tries (400 trades, -12 bps on average) and in about half when the average is 0: only the exam decides.{luck}")
    return f"Threshold proven: entry above {threshold_bps:.1f} bps expected.{luck}"


def etf_warning(policy, scan):
    if any(part["first_days"].get(feed) for part in (policy, scan) for feed in ("etf_btc", "etf_eth")):
        return ["Historical ETF flows come from today's page. Later corrections can appear before they were known."]
    return []


def tell(folder, started, scan, approved, policy, exam, completed_ms, not_logged=None, went_on=None, found=None, compared=None):
    """report.json: every number the page shows, and plain lines, the first of which says what these months can prove."""
    from engine.demo import fill_sim

    signals, chosen, arms = exam["signals"], policy["development"], exam["arms"]
    levels = [line["level"] for line in approved["lines"]]
    listed = ", ".join(f"{levels.count(level)} {level}" for level in approvals.LEVELS if level in levels) or f"no line passed, so the list is empty. {why_empty(folder)}"
    whole = sum((line.get("evidence") or {}).get("judged_in") == approvals.ALL for line in approved["lines"])
    lost = list(dict.fromkeys(f"{line['strategy']} ({line['scope']['market']}, {line['scope']['coins']})" for one in (approved, *read(folder / MONTHS)["lists"]) for line in one.get("without_replay", ())))
    changes = read(folder / "changes.json")
    waits = (f" {len(changes['waiting'])} changes from losses that closed after {time.strftime('%d %b %Y', time.gmtime(started['border_ms'] / 1000))} wait for a later round: "
             + ", ".join(row["id"] for row in changes["waiting"]) + "." if changes["waiting"] else "")
    files = read(folder / "features.json")["wrong"]   # a coin or the market with a text: out of the table; with a book: only those files are
    unread = {**{name: why for name, why in files.items() if isinstance(why, str)}, **scan["coins_left_out"], **policy["coins_left_out"], **exam["coins_left_out"]}
    adaptive, fixed, aware = exam["adaptive"], arms["fixed"], exam["verdict"]["portfolio"]
    story, bets = Counter(row["what"] for row in adaptive["story"]), exam["bets"]
    costs = fill_sim.starter(fill_sim.pinned(folder), read(folder / "features.json")["coins"])
    skipped = {"scan": scan["left_out"].get(fill_sim.NO_VOLUME, 0),
               "strategy tests": approved.get("counted", {}).get(fill_sim.NO_VOLUME, 0)}
    lines = [exam["label"], *([f"{engine_exam.FIRST_RUN[0].upper()}{engine_exam.FIRST_RUN[1:]}."] if engine_exam.FIRST_RUN else []),
             *([fill_sim.said(costs)] if costs.get("starter") else []), *etf_warning(policy, scan),
             *([f"Skipped ({fill_sim.NO_VOLUME}): {skipped['scan']:,} scan moments and {skipped['strategy tests']:,} strategy signals."]
               if any(skipped.values()) else []),
             f"Lists of the six markets when the year began: {listed}." + (" Best, not proven can be luck; on Live it trades only when the owner puts this model there, with that said beside it." if approvals.BEST in levels else "")
             + (f" {whole} of these places belong to strategies that were judged on all markets together." if whole else "")
             + (f" Without a place in a month's lists because it could not be replayed with 10 positions, 6 one way: {', '.join(lost)}." if lost else ""),
             f"Learned from {policy['fit_rows']:,} trades of these lines (an even part of {policy['known_rows']:,}), {policy['logged_rows']:,} of them from the log of closed trades. "
             + entry_said(policy["threshold_bps"], chosen) + waits,
             f"Exam: {exam['scan_judged']['moments']:,} moments judged, {signals.get('moments_with_signal', 0):,} with a signal, {signals.get('accepted', 0):,} accepted, "
             f"{signals.get('refused', 0):,} refused ({signals.get('refused_would_have_lost', 0):,} would have lost, {signals.get('refused_would_have_won', 0):,} would have won). "
             f"Of the accepted ones {arms['challenger']['trades'] + arms['challenger']['closed_after_the_year']['trades']:,} became a position.",
             f"Learning again every month: lists, model and threshold {len(adaptive['months']) - 1} times, each ready {engine_adaptive.READY_MS // engine_model.DAY_MS} days after its month began; the scan's rules and the changes from losses stayed those of the border. "
             f"Alarms: {story['alarm']:,}; back after an alarm: {story['back']:,}; days left out because a result never came: {len(adaptive['days_left_out']):,}.",
             f"The model that adapts {money(arms['challenger']['net_usd'])}, the same one kept as it was at the border {money(fixed['net_usd'])}, on $1,000 each.",
             *([f"Portfolio awareness: ${aware['net_usd']:+,.2f} and {aware['drawdown']:+.1%} drawdown against the same model without it: {'passed' if aware['passed'] else 'failed'}. In the draws net was not less in "
                f"{aware['net_not_less']:.0%}, the drawdown smaller in {aware['drawdown_smaller']:.0%}, both in {aware['both']:.0%}. Hours with four or more trades that were one bet: "
                f"{bets['challenger']['hours_with_four_as_one']:,} with it, {bets['without portfolio awareness']['hours_with_four_as_one']:,} without. {aware['said']}"] if aware else ["Portfolio awareness: the comparison was not available."]),
             *([f"Learned without these inputs, as not one number of them was there: {', '.join(none)}."] if policy["fit_rows"] and (none := [feed for feed, day in policy["first_days"].items() if not day]) else []),
             *([f"Learned from, but without a live source, so missing in Demo and in the exam: {', '.join(f'{feed} {share:.1%}' for feed, share in lone.items())} of what the model leans on."]
               if (lone := {feed: share for feed, share in only_in_training(folder, policy).items() if policy["first_days"].get(feed)}) else []),
             "Demo's rule (no new trades under 90% of the start) would have stopped: " + "; ".join(
                 f"{name} {time.strftime('%d %b %Y', time.gmtime(arm['demo_stop_ms'] / 1000)) if arm['demo_stop_ms'] else 'never'}" for name, arm in arms.items()) + ".",
             "In dollars on $1,000, closed inside the year: " + "; ".join(f"{name} {money(arm['net_usd'])} in {arm['trades']:,} trades" for name, arm in arms.items()) + ".",
             *([f"Hours left out for every arm: {hours_left(exam['coin_months_left_out'])} because their candles or inputs are not whole, "
                f"{hours_left(exam['not_read'])} because a coin could not be read."] if exam["coin_months_left_out"] or exam["not_read"] else []),
             *([f"Trades without a result, counted as a whole stop with costs: {', '.join(f'{name} {count:,}' for name, count in exam['not_simulated'].items())}."] if exam["not_simulated"] else []),
             *([f"Skipped for every arm: {sum(exam['hours_with_a_number_gone'].values()):,} hours in which a number was gone (counted as lost in their months): "
                + ", ".join(f"{name} {many:,}" for name, many in sorted(exam["hours_skipped"].items(), key=lambda one: -one[1])) + "."] if exam["hours_skipped"] else []),
             *([f"{len(exam['silent_coins'])} coins were silent for two days and came back. A trade that was open in it counts as a whole stop with costs, or as what it lost when that is more."] if exam["silent_coins"] else []),
             *([f"Met on the way, so nobody is promoted on it: {', '.join(f'{what} {many:,}' for what, many in exam['met'].items())}."] if exam["met"] else []),
             *([f"Closed Demo trades that teach nothing: {many:,}. They were written down without the coins group of their line or the moment they came in."]
               if (many := changes.get("trades_without_their_place")) else []),
             *([f"Left out because they could not be read: {', '.join(sorted(unread))}."] if unread else []),
             *([f"Read without some of its files, they are damaged: {', '.join(some)}."] if (some := sorted(name for name, why in files.items() if not isinstance(why, str))) else []),
             *([f"{exam['incumbent_said']} The comparison is withheld, so nobody is promoted."] if "incumbent" not in arms else []),
             *discovery.told(found, [(started["border_ms"], approved["lines"]), *((one["known_before_ms"], one["lines"]) for one in read(folder / MONTHS)["lists"] if one["known_before_ms"] > started["border_ms"])]),
             *([went_on] if went_on else []),
             *([exam["hmm"]["said"]] if "hmm" in exam else []),
             *(compared["lines"] if compared else []),
             *([f"The exam's trades are not in the log of closed trades yet ({not_logged}); they stand in the round's folder."] if not_logged else []),
             exam["verdict"]["said"], today := ("Passed its exam and goes to the newest-round place in Demo." if exam["verdict"]["promotes"]
                                                else "Did not pass its exam and goes to the newest-round place in Demo.")]
    bps = {name: {"trades": arm["trades"], "net_bps": None if arm["net_usd"] is None else arm["net_usd"] / arm["start_usd"] * 1e4, "drawdown_bps": None if arm["drawdown"] is None else arm["drawdown"] * 1e4} for name, arm in arms.items()}
    performance = {"verdict": "improvement" if exam["verdict"]["promotes"] else "insufficient evidence", "opportunities": exam["scan_judged"]["moments"],
                   "model": bps["challenger"], "fixed_reference": bps["fixed"]}   # the model as it was at the border, with portfolio awareness; in bps of the account, for the page's own table
    border = started["border_ms"]
    window = {"evaluation": exam["window"], "train": [START, border], "validation": [engine_model.folds_of(border)[0][0], border]}
    return {MARK: 1, "round_id": folder.name, "costs_said": fill_sim.said(costs), "status": "completed", "completed_ms": completed_ms, "elapsed_s": completed_ms / 1000 - started["id"],
            "data_cutoff_ms": started["data_cutoff_ms"], "code": started["code"], "model_version": policy["model_version"], "fit_rows": policy["fit_rows"],
            "windows": window, "approved": {"version": approved["version"], "levels": {level: levels.count(level) for level in approvals.LEVELS}},
            "scan": {"moments": scan["moments"], "with_result": scan["with_result"], "on_spot": scan["on_spot"], "per_year": scan["per_year"], "left_out": scan["left_out"],
                     "coins_left_out": unread, "files_left_out": files, "costs_said": SPOT_COSTS, "rules_today": len(scan["rules"][-1]["rules"])},
            "sweep": read(folder / SWEPT) or {}, fill_sim.NO_VOLUME: skipped, "development": chosen, "leans_on": policy["leans_on"], "only_in_training": only_in_training(folder, policy), "today": {"goes": True, "said": today},
            "first_day_learned": {feed: {"trades": policy["first_days"].get(feed), "scan": scan["first_days"].get(feed)} for feed in scan["first_days"]}, "changes_from_losses": changes, "discovery": found, **({"comparison": compared} if compared else {}), "engine_exam": exam, "performance": performance, "five_lines": lines, "plain_words": lines}


def completed(folder):
    """The record when every file is still what it was at completion, None when the round is not finished."""
    folder = Path(folder)
    record = read(folder / "completed.json")
    if record is None:
        return None
    if (record.get("schema") != 1 or record.get(MARK) != 1 or record["round_id"] != folder.name
            or record["report_sha256"] != manifest.sha256(folder / "report.json")
            or record["policy_sha256"] != manifest.sha256(folder / "policy.json")
            or not {*(RECEIPTS_449 if (folder / TODAY).is_file() else RECEIPTS), "exam.json"} <= record["required_sha256"].keys()
            or any(manifest.sha256(folder / name) != sha for name, sha in record["required_sha256"].items() if name != discovery.FOUND)):      # the ideas alone never take a finished model away
        raise ValueError("the engine round and its pinned files disagree")
    return record


def verdict_of(record, exam):
    """The verdict of a round's exam; nobody is promoted when its ideas were lost before it was completed."""
    if not record.get("missing"):
        return exam["verdict"]
    why = f"after its exam {record['missing_said']}"
    return {**exam["verdict"], "promotes": False, "champion": None, "reasons": [why, *exam["verdict"]["reasons"]], "said": f"Nobody is promoted: {why}."}


def _said(path, reader):
    """What this derived file says, or None when it is not there or torn: then it is made again from the sealed round."""
    try:
        return reader(path)
    except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
        return None


def publish(root, folder, *, settle=True):
    """Publish the completed round to Demo. Settle a passed exam before writing its paper receipt. settle: False without the training lock, then a passed round gets its account and
    nothing more: best.json, which a running round reads and writes, and the receipt after it come when the lock is free."""
    folder = Path(folder)
    record = completed(folder)
    if record is None or record.get("demo_waits") and not (folder / DEMO_START).is_dir():
        return None
    from engine.demo import round_accounts
    from engine.learning import best_model

    ident, at = record["round_id"], record["completed_ms"]
    exam = read(folder / "exam.json")
    verdict = verdict_of(record, exam)
    policy = for_demo(folder, verdict=verdict)
    if verdict["promotes"] and not policy.get("adaptive") and not policy["model_text"]:
        raise ValueError("the promoted engine policy has no trade model")
    published, saved = round_accounts.manifest_path(root, ident), _said(folder / "paper.json", read)
    old = _said(published, round_accounts.read)
    known = next((event for event in reversed((_said(Path(root) / "logs/paper_lab/experiments.json", read) or {}).get("events", [])) if event.get("id") == published.stem), None)
    again = known["policy_hash"] if known else "" if (folder / TODAY).is_file() and (published.exists() or (folder / "paper.json").exists()) else None   # None: a first one, or one of this release
    if saved and saved.get("account_id") != published.stem:
        saved = None   # of another account: damaged
    account = (old or saved or {}).get("account")
    if not verdict["promotes"] and account == f"Engine round {ident}":
        policy = earlier(root, ident)   # keep a pre-upgrade immutable account of the incumbent's refit
    if policy.get("adaptive"):
        from tempfile import TemporaryDirectory

        from engine.demo import adaptive_book

        target = Path(root) / adaptive_book.HOME / round_accounts.manifest_path(root, ident).stem
        end = exam["window"][1]
        names = ("start.json", f"month-{end}.json", f"month-{end}.parquet")

        def check_seed(home):
            if exam["demo"] != {name: manifest.sha256(home / name) for name in names}:
                raise ValueError("the Demo start differs from the sealed exam")

        if not target.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".publishing-", dir=target.parent) as draft:
                ready = Path(draft) / target.name
                ready.mkdir()
                for name in names:
                    shutil.copyfile(folder / DEMO_START / name, ready / name)
                check_seed(ready)
                book = adaptive_book.Book(ready, policy)
                if book.start["end_ms"] != end:
                    raise ValueError("the Demo start is not the end of this exam")
                book._month(end)
                try:
                    ready.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
        check_seed(target)
    label = account.partition(" · ")[2] if account else engine_exam.demo_label(verdict, bool(policy["approved"]["lines"]))
    if old is None and published.exists():
        published.replace(published.with_suffix(".torn"))   # kept to look at; the new one comes from the sealed round
    paper = round_accounts.publish(root, round_id=ident, status="completed", completed_ms=at, policy=policy, exam_label=label, again=again)
    receipt = {name: paper[name] for name in PAPER_FIELDS}
    if saved is not None:
        if saved != receipt:
            raise ValueError("the engine round and its Demo receipt disagree")
        return receipt
    if verdict["promotes"] and not settle:
        return receipt
    if verdict["promotes"]:
        best = best_model.read(root)
        if best.get("since_ms", 0) <= at and best.get("round_id") != ident and all(old["round_id"] != ident for old in best.get("before", [])):
            best_model.write(root, {"round_id": ident, "since_ms": at, "chosen_on": exam["window"],
                                    "demo_account": paper["account_id"], "learn_on": False,
                                    "before": ([{k: v for k, v in best.items() if k != "before"}] if best else []) + best.get("before", [])})
    atomic_write(folder / "paper.json", json.dumps(receipt, sort_keys=True))
    return receipt


@lru_cache(maxsize=256)
def _pair(manifest_path, receipt_path, *stamps):
    from engine.demo import round_accounts

    made, saved = _said(manifest_path, round_accounts.read), _said(receipt_path, read)
    return made is not None and saved == {name: made[name] for name in PAPER_FIELDS}


def _whole(root, folder):
    """Whether the publication and the receipt of a round are there and say the same. Read again only when one of them changed."""
    from engine.demo import round_accounts

    paths = round_accounts.manifest_path(root, folder.name), folder / "paper.json"
    try:
        return _pair(*paths, *((stat.st_mtime_ns, stat.st_size) for stat in (path.stat() for path in paths)))
    except OSError:
        return False


def recover_demo(root, report_error):
    """Retry completed engine rounds whose publication did not reach its last write, also while another round runs: it reads sealed files and writes each of its own once."""
    from engine.demo import round_accounts
    from engine.core import runlock
    from engine.learning.auto_train import lock_file

    pending = [path for path in (Path(root) / HOME).glob("*/completed.json")
               if re.fullmatch(r"[a-f0-9]{32}", path.parent.name) and ((path.parent / TODAY).is_file() or (path.parent / DEMO_START).is_dir())
               and not _whole(root, path.parent)]
    if not pending:
        return
    lock = runlock.acquire(lock_file(root))
    try:
        ready = []
        for path in pending:
            try:
                if (record := read(path)) and record.get(MARK):
                    at = record["completed_ms"]
                    if type(at) is not int:
                        raise ValueError("invalid engine completion time")
                    ready.append((at, path.parent))
            except (OSError, ValueError, KeyError, TypeError) as error:
                report_error(path.parent.name, error)
        for _, folder in sorted(ready):
            try:
                if lock is not None or _said(round_accounts.manifest_path(root, folder.name), round_accounts.read) is None:      # a passed one that has its account waits here for the lock
                    publish(root, folder, settle=lock is not None)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                report_error(folder.name, error)
    finally:
        runlock.release(lock)
