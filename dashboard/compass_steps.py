"""What each step of a Compass round is, what it does now and what it found, from the files the round writes itself.

Read only. The words in STEPS describe the training code (engine/learning/auto_train.compass_job, compass_round.run,
compass_inputs, compass_preflight.compass_cohort); tests/dashboard/test_compass_steps.py fails when a step there has no words
here. Nothing is guessed: what training does not record is named as not recorded, with where it would have to be written.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dashboard.training_page import _compass_receipt, _compass_status_id, _paired_summary, checkpoint_version
from engine.learning import training_store
from engine.learning.compass_windows import LEARN_ON_MONTHS, UNSEEN_MONTHS

SOURCE = "Binance's public archive (data.binance.vision)"
REFRESH, RECHECK, PREFLIGHT = ("refresh complete monthly archives", "revalidate monthly archive intake",
                               "preflight complete Compass windows")
MONTH = "verify exit outcomes for "   # followed by the month
# step id as training writes it -> (plain title, what it does and why)
STEPS = {
    "preparing Compass round": ("Prepare the round",
        "Opens the round on a frozen copy of the training code, so a later change on this PC cannot alter it halfway."),
    "verify paired preparation": ("Check the paired simulation inputs",
        "Verifies the approved simulation and its frozen evidence before archive intake."),
    REFRESH: ("Get last month's market files",
        "For every coin that was listed in the last closed month: checks that its candles (1m, 4h, 1d), funding and open interest "
        "files are here and whole, and downloads missing candles and funding. The round learns only from whole months."),
    RECHECK: ("Check last month's files again",
        "A paused or stopped round goes on: it reads last month's files again, because one may have changed while it stood still."),
    PREFLIGHT: ("Check all the history the round needs",
        "Chooses the training, validation and evaluation periods. Then checks that every older candle and funding file they need is "
        "here and whole, and downloads what is missing. The round goes on only when nothing is missing."),
    "verify frozen monthly archives": ("Confirm the fixed files",
        "Checks that last month's files are still exactly the ones this round was fixed to, then fixes the coins and periods."),
    "verify paired scope and evidence": ("Check the paired exam evidence",
        "Verifies the exam window, roster and pinned inputs before replay."),
    "test whether the teaching works": ("Test whether the teaching works",
        "Plants a small known profit in a part of the saved years and lets the training look for it. When it does not find it, or finds something where nothing "
        "was planted, the round ends here: nothing is learned, examined or published."),
    "verify saved teaching evidence": ("Verify the saved teaching result",
        "Rechecks the exact inputs behind a saved passing teaching result."),
    "rank historical months": ("Fix the coins per month",
        "Writes down which coins count in each past month and pins the exact files the replay may read."),
    "replay the historical market union": ("Replay the strategies on history",
        "Runs every strategy over the past candles of all chosen coins, to get the trades the model learns from."),
    "pin causal decision inputs": ("Fix what the model may see",
        "Fixes the trade table, the periods and the signal rules, so nothing from after a decision can leak into it."),
    "learn from the old years": ("Prepare the old years",
        "Works out every signal of the years before the exam once per coin and month, and keeps it for later rounds. The model learns only from these."),
    "fit one CPU LightGBM policy": ("Train the model",
        "Trains the one LightGBM model that decides which strategy, setting and exit to take."),
    "score untouched evaluation": ("Test on the unseen months",
        f"Lets the new model decide on {UNSEEN_MONTHS} months which no step of this round has learned from or chosen by."),
    "replay paired offline accounts": ("Replay the two exam accounts",
        "Two $1,000 accounts start with the same model. A keeps it and B learns again before each later exam month. "
        "Month progress is unknown until there is a receipt. A retry replays both accounts from the start."),
    "let a twin learn on, month by month": ("Compare a twin after the exam",
        f"In the {LEARN_ON_MONTHS} months after the exam a twin learns again before every month, from all that was known by then. Beside it the same model that never "
        "changes. It shows whether learning on helps, and decides nothing about which model is best."),
    "compare frozen entry settings on untouched opportunities": ("Compare with the others",
        "Compares the new model with the plain strategies and with the best model so far, per month, after costs, on the same trades."),
    "settle prior held-out outcomes": ("Finish older scores",
        "Completes the scores of earlier rounds whose last trades have closed since."),
    "teach the winner everything up to today": ("Teach the winner up to today",
        "Only after a passed exam: the same model learns once more, now from all months up to the newest whole one. It goes to Demo. The exam result stays that of the model before this step."),
    "read the feature table": ("Read the market data",
        "Fixes which version of the feature table and which coins this round uses. Only data from before 1 December 2025 is read until the exam is locked."),
    "let the scan look at every moment": ("Look at every hour of every coin",
        "Learns what entering would have made at any hour, also without a signal, and writes the patterns it finds as rules that must pass the same test."),
    "test and qualify every strategy": ("Test and qualify every strategy",
        "Runs every strategy with all its settings over the years before the exam, after all costs, and writes the approved list."),
    "teach the engine model": ("Train the model",
        "Teaches the model from the trades of the approved lines and the log of closed trades, and chooses from which expected profit on it may trade."),
    "lock the exam": ("Lock the exam",
        "Fixes the list, the model, the threshold and the pass marks in one file. Without that file the exam months stay closed."),
    "wait for the old champion's entries": ("Prepare the old champion",
        "Which signals the best model of today would have taken in the exam months, with the forecasts it needs. Its own process works on it from the first step on; "
        "here the round waits when it is not ready. No result is looked at."),
    "make the lists of every month": ("Make the lists of every month",
        "Runs every strategy once more, now up to the end of the exam year, and makes the six lists again at every month border. Each list reads only what was known at its own border."),
    "sit the final exam": ("Sit the final exam",
        "The model that learns again every month, the same model kept as it was, the old champion, every approved signal and no trades, on the same twelve months with the same costs."),
    "write the engine report": ("Write the report",
        "Writes what was accepted and refused, what each account made and why the model does or does not become champion."),
    "publishing Compass paper account": ("Start the Demo account",
        "Publishes the round's model as a new paper account in Demo. Live is not touched."),
}
DATA = {"1m": "1-minute candles", "4h": "4-hour candles", "1d": "daily candles", "fundingRate": "funding", "metrics": "open interest"}
STATE = {"available": "here already", "downloaded": "downloaded", "incomplete": "not whole", "missing": "Binance has no such file",
         "absent": "not here", "failed": "download failed", "late": "download cut off", "full": "disk almost full", "write_failed": "could not be written",
         "deferred_disk_full": "not tried, disk almost full"}
LEFT_OUT = {"required_archives": "a candle or funding file is not whole", "missing_listing": "no listing date is known on this desk",
            "invalid_listing": "the listing date is not valid", "unsupported_symbol": "the name is not one the round can use",
            "provider_pending_trading": "Binance has not started trading it"}
WHY = {"incomplete": "not whole, here or at Binance: times are missing, or change their step inside the month",
       "missing": "Binance's archive has no such file"}
ITEM = re.compile(r"(\w+) historical (\w+) archive for ([A-Z0-9]+) in (\d{4}-\d{2})")
MORE = re.compile(r"(\d+) more unresolved archives")
KIND = re.compile(r"(?:-(1m|4h|1d)-|(fundingRate)|(metrics))")
DUTCH = re.compile(r"\b(vanaf|munten|koersen|naspelen|nagespeeld|opnieuw|niet|per munt)\b", re.I)   # the replay still prints some
BIG = 64 << 20


def words(step: str) -> Tuple[str, str]:
    if step.startswith(MONTH):
        month = step[len(MONTH):]
        return f"Work out the exits for {month}", (f"Tests every exit rule on the replayed trades of {month}, on this PC and the "
                                                   "desktops, and checks each finished file before the model may use it.")
    return STEPS.get(step) or (step[:1].upper() + step[1:], "")


def _num(value: Any) -> bool:
    return type(value) in (int, float) and value == value


def _n(value: Any) -> str:
    return f"{value:,}"


def _some(items, most=12) -> str:
    items = list(items)
    return ", ".join(items[:most]) + (f" and {len(items) - most} more" if len(items) > most else "")


def _day(ms: Any) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000)) if _num(ms) else "?"


@lru_cache(maxsize=32)
def _parsed(path: str, stamp: tuple) -> Optional[Dict[str, Any]]:
    try:
        got = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return None
    return got if isinstance(got, dict) else None


def _receipt(folder: Path, name: str) -> Dict[str, Any]:
    try:
        st = (folder / name).stat()
    except OSError:
        return {}
    return (_parsed(str(folder / name), (st.st_mtime_ns, st.st_size)) or {}) if st.st_size <= BIG else {}


# ---------- last month's files ----------
@lru_cache(maxsize=2)
def _file_order(root: str, started: float) -> Tuple[Tuple[str, str, str], ...]:
    """The files the refresh step goes through, in its own order: worked out by the step's own functions."""
    from engine.learning import compass_inputs as ci

    data = Path(root) / "data"
    month, close, _deferred, _publication = ci._month(started)
    lo, hi = ci.bc.month_ms(month), int(close.timestamp() * 1000)
    windows, _inactive, _excluded = ci._windows(data / "klines", None, month, lo, hi)
    return tuple((symbol, kind, period) for symbol, (on, stop) in windows.items()
                 for kind, period, _folder in ci._targets(data, symbol, month, max(lo, on), stop))


def _refresh_now(root: Path, status: Dict[str, Any], now: float) -> Dict[str, Any]:
    progress = status.get("compass_progress") or {}
    done, total, begun, seen = (progress.get(k) for k in ("done", "total", "started_s", "updated_s"))
    out: Dict[str, Any] = {"lines": [f"Source: {SOURCE}. Files already here are only checked."]}
    if not (type(done) is int and type(total) is int and 0 <= done <= total and total):
        out["absent"] = "The step is still listing the coins; it writes its count once that is done."
        return out
    out["work"] = {"done": done, "total": total, "unit": "files checked"}
    try:
        order = _file_order(str(root), status["started_s"])
    except Exception:  # noqa: BLE001  the count is still true without the name of the file
        order = ()
    if len(order) == total and done < total:   # another length: the lists differ, so no file is named
        symbol, kind, period = order[done]
        coins = list(dict.fromkeys(row[0] for row in order))
        out["now"] = f"Worked out from the step's own list, file {_n(done + 1)} of {_n(total)}: {symbol} · {DATA.get(kind, kind)} · {period} (coin {coins.index(symbol) + 1} of {len(coins)})"
    if _num(begun) and _num(seen) and seen > begun and done:
        left = (seen - begun) / done * (total - done) / 60
        out["lines"].append(f"About {max(1, round(left))} min left at this step's own speed so far.")
        if now - seen > 120:
            out["lines"].append(f"No file was finished in the last {round((now - seen) / 60)} min: one download may be slow.")
    return out


@lru_cache(maxsize=1)
def _inventory(path: str, version: tuple) -> Dict[str, Any]:
    """The refresh step's receipt: megabytes, so it is read once per saved checkpoint."""
    got = training_store.read_status(Path(path)).get("compass_inputs")
    return got if isinstance(got, dict) else {}


def _month_files(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """The refresh step's own receipt: what was here, what came in, what is still not whole."""
    counts, open_files = Counter(), []
    for symbol, files in (receipt.get("per_symbol") or {}).items():
        for name, row in files.items():
            found = KIND.search(name)
            kind = next((x for x in found.groups() if x), "?") if found else "?"
            state = str((row or {}).get("status"))
            if kind == "metrics" and state == "missing":
                state = "absent"   # open interest is only looked at here, never asked for
            counts[kind, state] += 1
            if state not in ("available", "downloaded") and kind != "metrics":
                open_files.append((symbol, DATA.get(kind, kind), STATE.get(state, state)))
    if not counts:
        return {}
    states = sorted({state for _, state in counts}, key=lambda s: list(STATE).index(s) if s in STATE else 99)
    rows = [[DATA.get(kind, kind), *(counts[kind, s] for s in states), sum(counts[kind, s] for s in states)]
            for kind in (*DATA, "?") if any(k == kind for k, _ in counts)]
    symbols, left = receipt.get("symbols") or [], Counter((receipt.get("excluded_symbols") or {}).values())
    lines = [f"Month {receipt.get('target_month')} from {SOURCE}.",
             f"{_n(len(symbols))} coins have every candle and funding file they need."]
    for reason, n in left.most_common():
        names = [s for s, r in receipt["excluded_symbols"].items() if r == reason]
        lines.append(f"{_n(n)} left out, {LEFT_OUT.get(reason, reason)}: {_some(names, 8)}.")
    if receipt.get("inactive_symbols"):
        lines.append(f"{_n(len(receipt['inactive_symbols']))} coins were not traded that month.")
    if receipt.get("deferred_month"):
        lines.append(f"{receipt['deferred_month']} is skipped for now: Binance publishes it from {str(receipt.get('deferred_until'))[:10]}.")
    tables = [{"title": "Files of the month", "columns": ["Data", *(STATE.get(s, s) for s in states), "All"], "rows": rows}]
    if open_files:
        tables.append({"title": "Still open", "columns": ["Coin", "Data", "Why"], "rows": [list(x) for x in open_files[:60]], "total": len(open_files)})
    metrics = sum(n for (kind, s), n in counts.items() if kind == "metrics" and s not in ("available", "downloaded"))
    if metrics:
        lines.append(f"{_n(metrics)} open interest day files are missing or not whole. The step never downloads those and does not wait for them.")
    downloaded = sum(n for (_, s), n in counts.items() if s == "downloaded")
    return {"lead": f"{_n(sum(counts.values()))} files checked, {_n(downloaded)} downloaded, {_n(len(open_files))} still open",
            "lines": lines, "tables": tables}


# ---------- all the history ----------
def unresolved(message: Any) -> Dict[str, Any]:
    """The archives a waiting round names in its own message. It names five at most and gives only a number for the rest."""
    text = message if isinstance(message, str) else ""
    named = [ITEM.search(part) for part in text.split(";")]
    named = [m.groups() for m in named if m]
    if not named:
        return {}
    more = MORE.search(text)
    rest = int(more[1]) if more else 0
    return {"total": len(named) + rest, "named": len(named), "rest": rest,
            "rows": [[coin, DATA.get(kind, kind), month, WHY.get(state, STATE.get(state, state))] for state, kind, coin, month in named]}


def _touched(root: Path, since: float) -> Tuple[int, Optional[Tuple[float, str, str]]]:
    """Archive folders changed since then: the preflight makes a scratch folder in each one it looks up online."""
    from engine.market import extra_inputs as xi

    count, newest = 0, None
    data = root / "data"

    def look(folder: Path, kinds) -> None:
        nonlocal count, newest
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False) and (kinds is None or entry.name in kinds):
                        at = entry.stat().st_mtime
                        if at >= since:
                            count += 1
                            what = (at, entry.name if kinds is None else folder.name, "fundingRate" if kinds is None else entry.name)
                            newest = max(newest, what) if newest else what
        except OSError:
            pass

    look(xi._folder(data, "fundingRate"), None)
    try:
        coins = [e.path for e in os.scandir(data / "klines") if e.is_dir(follow_symlinks=False)]
    except OSError:
        coins = []
    for coin in coins:
        look(Path(coin), ("1m", "4h", "1d"))
    return count, newest


def refit_said(got: Dict[str, Any]) -> str:
    """What Demo's model is, in words: after a passed exam it learned once more, and that version sat no exam."""
    if got["status"] == "done" and got.get("model_of_round"):
        return (f"No new winner. The best model so far, of round {got['model_of_round']}, earned more by learning on in its exam, so it learned once more from "
                f"{_n(got['fit_rows'])} trades, up to and including {got['through']}, and Demo runs that version. It sat no exam of its own.")
    if got["status"] == "done":
        return (f"Demo runs this model after it learned once more from {_n(got['fit_rows'])} trades, up to and including {got['through']}. "
                "The exam result is that of the model before this step; the model in Demo sat no exam of its own.")
    return f"The winner could not learn up to today, so Demo runs the model of the exam itself. Reason: {got['reason']}."


def _windows(cohort: Dict[str, Any]) -> Dict[str, Any]:
    spans, months, coins = cohort.get("windows") or {}, cohort.get("months") or {}, cohort.get("coins") or []
    if not coins:
        return {}
    said = [f"{title} {_day(spans[key][0])} to {_day(spans[key][1])}" for key, title in
            (("train", "Training"), ("validation", "Validation"), ("evaluation", "Evaluation")) if isinstance(spans.get(key), list) and len(spans[key]) == 2]
    lines = [" · ".join(said) + "."] if said else []
    lines.append(f"{_n(len(coins))} coins over {_n(len(months))} months ({min(months)} to {max(months)})." if months else f"{_n(len(coins))} coins.")
    for reason, n in Counter((cohort.get("excluded_symbols") or {}).values()).most_common():
        lines.append(f"{_n(n)} left out, {LEFT_OUT.get(reason, reason)}.")
    lines += [f"Left out of {month}, for every model alike: {'; '.join(rank['left_out'].values())}."
              for month, rank in sorted(months.items()) if rank.get("left_out")]
    lines += [f"{note[0].upper()}{note[1:]}." for note in cohort.get("notes") or ()]
    lines += [f"Stays in {month} up to its last trade: {'; '.join(coins.values())}." for month, coins in sorted((cohort.get("stopped_trading") or {}).items())]
    return {"lead": f"{_n(len(coins))} coins, {_n(len(months))} months", "lines": lines}


def _preflight(root: Path, status: Dict[str, Any], row: Dict[str, Any], running: bool) -> Dict[str, Any]:
    if running:
        out: Dict[str, Any] = {"lines": [f"Source: {SOURCE}. It looks up only files that are missing or not whole here."],
                               "absent": "Training records no count, total or file name for this step (compass_preflight.compass_cohort keeps them in memory)."}
        count, newest = _touched(root, row.get("started_s") or time.time())
        if newest:
            out["now"] = f"Last archive folder that changed: {newest[1]} · {DATA.get(newest[2], newest[2])} at {time.strftime('%H:%M:%S', time.localtime(newest[0]))}"
            out["lines"].append(f"{_n(count)} archive folder{'s' * (count != 1)} changed since the step began, seen from the folders themselves.")
        return out
    message = (status.get("verdict") or {}).get("message")
    if status.get("state") == "deferred":
        gone = unresolved(message)
        if not gone:
            return {"lead": "waiting for data", "lines": [str(message or "Training recorded no reason.")]}
        kinds = Counter(r[1] for r in gone["rows"])
        out = {"lead": f"{_n(gone['total'])} files unresolved", "lines": [
            f"{_n(gone['total'])} files are missing or not whole. Training names {gone['named']} of them"
            + (f"; the other {_n(gone['rest'])} are only counted, without coin, data or reason." if gone["rest"] else "."),
            "The named ones: " + ", ".join(f"{n} {kind}" for kind, n in kinds.items()) + "."],
            "tables": [{"title": "Named by training", "columns": ["Coin", "Data", "Month", "Why"], "rows": gone["rows"], "total": gone["total"]}]}
        if gone["rest"]:
            out["absent"] = "Training would need to write its full list of failed files (compass_preflight.compass_cohort, failures) for the rest to be shown."
        if _num(status.get("retry_s")):
            out["lines"].append(f"The round tries again from {time.strftime('%H:%M on %d %b', time.localtime(status['retry_s']))}.")
        return out
    cohort = (status.get("resume") or {}).get("cohort")
    return _windows(cohort) if isinstance(cohort, dict) else {}


# ---------- the steps that leave a receipt in the round's folder ----------
def _receipts(root: Path, folder: Path, step: str, row: Dict[str, Any], running: bool) -> Dict[str, Any]:
    train = root / "logs" / "training"
    if step == "rank historical months":
        ranking, pins = _receipt(folder, "ranking.json"), _receipt(folder, "outcome-inputs.json")
        got = _windows(ranking)
        if got and pins.get("files"):
            got["lines"].append(f"{_n(len(pins['files']))} input files pinned.")
        return got
    if step == "replay the historical market union":
        if running:
            # the folder this step writes in is the one that changed last, and only since the step began
            newest = max(((p.parent.stat().st_mtime, p) for p in (train / "replay_parts").glob("*/coins.json")), default=(0, None))
            planned = len(json.loads(newest[1].read_text(encoding="utf-8"))) if newest[0] >= (row.get("started_s") or 0) and newest[1] else 0
            done = len(list(newest[1].parent.glob("*.csv.gz"))) if planned else 0
            return {"work": {"done": min(done, planned), "total": planned, "unit": "coins replayed"}} if planned else {
                "absent": "The replay has not written its coin list yet."}
        done = _receipt(folder, "outcome-replay.json")
        work = done.get("work") or {}
        return {"lead": f"{_n(work['replayed'])} replayed, {_n(work['reused'])} reused",
                "lines": [f"Coin-months: {_n(work['replayed'])} replayed, {_n(work['reused'])} reused from earlier rounds.", f"Trade table: {done.get('table')}."]
                } if type(work.get("replayed")) is int and type(work.get("reused")) is int else {}
    if step.startswith(MONTH):
        month = step[len(MONTH):]
        status = _receipt(folder, f"outcome-{month}.json").get("status") or {}
        live = {} if status or not running else _receipt(train, "outcomes.json")
        if live and (live.get("window") != [month] or (train / "outcomes.json").stat().st_mtime < (row.get("started_s") or 0)):
            live = {}   # the file still speaks of another month, or of this month in an earlier round
        got = status or live
        out: Dict[str, Any] = {"lines": []}
        if type(got.get("completed")) is int and type(got.get("planned")) is int and got["planned"]:
            out["work"] = {"done": got["completed"], "total": got["planned"], "unit": "coins"}
        for word, key in (("worked out", "replayed"), ("reused from earlier rounds", "reused")):
            if type(got.get(key)) is int:
                out["lines"].append(f"{_n(got[key])} result files {word}.")
        if got.get("left_out"):
            reasons = got.get("left_out_reasons") or {}
            out["lines"].append("Left out: " + _some(f"{c}{' (' + str(reasons[c]) + ')' if c in reasons else ''}" for c in got["left_out"]) + ".")
        if status and out["lines"]:
            out["lead"] = out["lines"][0].rstrip(".")
        if running:
            out["lines"].append("Parts given to the desktops are listed under Steps and computers, Training workers.")
        return out
    if step == "pin causal decision inputs":
        got = _receipt(folder, "inputs.json")
        return {"lines": [*_windows({"windows": got.get("windows"), "coins": ["x"]})["lines"][:1], f"Nothing from after {_day(got.get('fit_cutoff_ms'))} is used to train.",
                          f"Limit on open positions: {got.get('position_limit')} (from {got.get('position_limit_source')})."]} if got.get("windows") else {}
    if step in ("test whether the teaching works", "verify saved teaching evidence"):
        got = _receipt(folder, "teaching.json")
        return {"lead": "it works" if got["passed"] else "it does not work", "lines": [got["said"]]} if got.get("said") else {}
    if step == "learn from the old years":
        got = _receipt(folder, "fit-history.json")
        trades = got.get("trades") or {}
        return {"lead": f"{_n(sum(trades.values()))} trades", "lines": [f"{_n(sum(trades.values()))} trades of {_n(len(trades))} strategies in {_n(len(got.get('parts') or {}))} coin-months, "
                f"{_day(got['span'][0])} to {_day(got['span'][1])}."]} if got.get("span") else {}
    if step == "fit one CPU LightGBM policy":
        got = _receipt(folder, "policy.json")
        return {"lead": str(got["model_version"]), "lines": [f"Model {got['model_version']}, trained on {_n(got.get('fit_rows') or 0)} rows, checked on {_n(got.get('validation_rows') or 0)} rows."]} if got.get("model_version") else {}
    if step == "teach the winner everything up to today":
        got = _receipt(folder, "refit.json")
        return {"lead": "learned" if got["status"] == "done" else "not possible", "lines": [refit_said(got)]} if got.get("status") else {}
    if step == "publishing Compass paper account":
        got = _receipt(folder, "paper.json")
        return {"lead": got["account"], "lines": [f"Demo account: {got['account']}."]} if got.get("account") else {}
    if step == "replay paired offline accounts":
        if running:
            return {"now": "Replaying both accounts. Completed month and refit counts are not yet recorded."}
        marker = _compass_receipt(folder / "completed.json")
        paired = _paired_summary(_compass_receipt(folder / "report.json", 16 << 20, checksum=marker["report_sha256"]))
        if not paired:
            return {}
        first, reason = paired["first_missing"], paired["first_missing_reason"]
        return {"lines": [f"{paired['complete_months']} of {len(paired['months'])} months complete. "
                          f"{paired['refits']} monthly B refits recorded.",
                          *([f"First unavailable month {first}. {reason or 'Reason not recorded.'}"] if first else []),
                          *[f"Account {arm}: cash ${row['cash_usd']:,.2f}, equity ${row['equity_usd']:,.2f}."
                            for arm, row in (paired["final"] or {}).items() if "cash_usd" in row and "equity_usd" in row],
                          *([paired["parity"].get("reason") or "Simulation. Promotion is barred."] if paired["simulation"] else [])]}
    report = _receipt(folder, "report.json")
    if not report:
        return {} if running else {"absent": "This step writes its result with the round's report, at the end of the round."}
    if step == "score untouched evaluation":
        context = report.get("evaluation_context") or {}
        return {"lead": f"{_n(context.get('opportunities') or 0)} chances scored", "lines": [f"{_day(context.get('start_ms'))} to {_day(context.get('stop_ms'))}: {_n(context.get('opportunities') or 0)} chances, "
                f"{_n(context.get('settled_model') or 0)} trades by the model, {_n(context.get('settled_reference') or 0)} by the fixed reference.",
                f"Verdict: {(report.get('performance') or {}).get('verdict')}.", *([context["looks"]] if context.get("looks") else [])]}
    if step.startswith("compare frozen entry settings") and report.get("exam"):
        exam = report["exam"]
        arms = {exam["names"][k]: v for k, v in exam["arms"].items() if v.get("months")}
        cell = lambda row: f"{row['net_bps'] / 100:+.1f}% in {_n(row['trades'])}"  # noqa: E731
        out = exam.get("left_out")
        return {"lines": [*report.get("plain_words", ()), *([exam["verdict"]["said"]] if exam.get("verdict") else []), *(f"{exam['names'][k]}: {v['reason']}." for k, v in exam["arms"].items() if v.get("reason")),
                          *([f"{_n(out['opportunities'])} of {_n(out['of'])} chances are left out for every model alike: a trade chosen there has no result in the data."] if out else [])],
                "tables": [{"title": "Added-up result per trade after costs, and the trades", "columns": ["Month", *arms],
                            "rows": [[m, *(cell(v["months"][m]) for v in arms.values())] for m in exam["looks"]["months"]]
                            + [[name, *(cell(v["halves"][i]) for v in arms.values())] for i, name in enumerate(("First half", "Second half"))
                               if all(v.get("halves") for v in arms.values())]
                            + [["Together", *(cell(v) for v in arms.values())]]}]}
    if step.startswith("compare frozen entry settings"):
        rows = (report.get("five_way_comparison") or {}).get("variants") or {}
        return {"lines": [f"Variant {k}: {v.get('status') or 'measured'}{'. ' + v['reason'] if v.get('reason') else ''}." for k, v in rows.items() if isinstance(v, dict)]}
    if step == "settle prior held-out outcomes":
        got = report.get("heldout_followup") or {}
        return {"lines": [f"{_n(got['scored_rounds'])} earlier rounds scored."]} if type(got.get("scored_rounds")) is int else {}
    return {}


def _log_line(root: Path, compass_id: str, since: float) -> Optional[str]:
    """The last line the step's own programs printed in the round's log, when it is from this step."""
    from dashboard.data import _english

    log = root / "logs" / "training" / f"auto_train_{compass_id}.log"
    try:
        at = log.stat().st_mtime
        if at < since:
            return None
        with log.open("rb") as fh:
            fh.seek(max(0, fh.seek(0, 2) - 8192))
            lines = [x.strip() for x in fh.read().decode("utf-8", "replace").splitlines() if x.strip()]
    except OSError:
        return None
    line = next((x for x in map(_english, reversed(lines)) if not DUTCH.search(x)), None)
    return f"Last line in the round's log, {time.strftime('%H:%M:%S', time.localtime(at))}: {line[:200]}" if line else None


def describe(root: Path, view: Dict[str, Any], *, computer: Optional[str] = None, now: Optional[float] = None) -> Dict[str, Any]:
    """The Compass attempt on the page with, per recorded step: title, purpose, computer, now, lead, lines, tables, work, absent."""
    if not (view or {}).get("compass_id"):
        return view
    root, now = Path(root), time.time() if now is None else now
    try:
        path = root / "state" / "auto_train.json"
        status = training_store.read_summary(path)
    except Exception:  # noqa: BLE001  the steps' names and times are still shown
        status = {}
    mine = (status.get("started_s") == view.get("started_s")
            and status.get("dispatch_id") == view.get("dispatch_id")
            and _compass_status_id(status) == view["compass_id"])
    folder, stages = root / "logs" / "training" / "compass" / view["compass_id"], {}
    for step, row in (view.get("stages") or {}).items():
        title, purpose = words(step)
        running = view.get("state") in ("running", "publishing") and row.get("state") == "running" and view.get("process_running") is not False
        try:
            if step == "preparing Compass round":
                got = {"lines": [f"Frozen code copy: {status['round_pin']}."]} if mine and status.get("round_pin") else {}
            elif step == REFRESH and running:
                got = _refresh_now(root, status, now) if mine else {}
            elif step in (REFRESH, RECHECK, "verify frozen monthly archives"):
                receipt = _inventory(str(path), checkpoint_version(path)) if mine and not running else {}
                got = _month_files(receipt)
                if step != REFRESH and got:
                    count = len(receipt.get("archives") or ())
                    got = {"lead": f"{_n(count)} files", "lines": [f"{_n(count)} files of {receipt.get('target_month')} belong to this round."]}
            elif step == PREFLIGHT:
                got = _preflight(root, status, row, running) if mine else {}
            else:
                got = _receipts(root, folder, step, row, running)
        except Exception as error:  # noqa: BLE001  one odd file never hides the other steps
            got = {"absent": f"Its result file could not be read ({type(error).__name__})."}
        if running:
            line = _log_line(root, view["compass_id"], row.get("started_s") or now)
            if line and step not in (REFRESH, PREFLIGHT) and step not in line:   # those two print nothing while they work
                got.setdefault("lines", []).append(line)
        if not any(got.get(k) for k in ("lines", "work", "tables", "now", "absent")):
            got["absent"] = ("While this step runs, training records only when it started." if running else
                             "The details of this attempt are gone: a newer attempt has replaced its checkpoint." if not mine and step in (
                                 "preparing Compass round", REFRESH, RECHECK, PREFLIGHT, "verify frozen monthly archives") else
                             "Training recorded only when this step started and ended, not what it found.")
        stages[step] = {**row, "title": title, "purpose": purpose, "compass": {**got, "computer": computer},
                        **({"progress": got["work"]} if got.get("work") else {})}
    return {**view, "stages": stages}
