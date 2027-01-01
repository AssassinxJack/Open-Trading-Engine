"""Does the one model behave in Live as its test promised? Read-only: Live's log, the newest replay of Live's signals
(tools/missed_signals.py) and the .json beside each one model. No internet, no replay of its own, nothing in the bot.

  .venv\\Scripts\\python.exe tools\\drift_watch.py            the last 7 days of logs/live
  ... --days 14

The one model (models/lightgbm_all_<rule>.txt, tools/train_all_strategies.py) only watches in Live: for each signal
that reached the analyst, Live writes what it expects ("one_model" in its model_decision line). Each expectation is
paired with the replayed signal of the same market, side and minute in the newest logs/training/gemist_live_*.csv,
and two groups, "expects profit" and the rest, are held against what that model's own test promised for them (the
"held_out" numbers in its .json). The model of a signal is the one Live loaded last before it (its model_status
line): a model trained later only counts once the bot has restarted with it.
The report goes to logs/training/drift_<date>.txt; the last line on screen is one sentence for the standup.
shortcut: the model in use is found by the time its .json was written; a model copied in by hand is dated by the
copy. Log the model's trained_at in model_decision to upgrade.
Each signal is held against its own strategy where the champion test kept that in the model's .json
("champion_test", tools/champion_test.py), else against all strategies together.
ADWIN is a second, running check on the closed trades themselves, per strategy: Live's from
logs/live/closed_trades.json, the paper lab's from the "<strategy> fut 10x" account in its log. It only reports.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402
import live_result  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from config import EXIT_RULES  # noqa: E402

M1, HOUR, DAY = 60_000, 3_600_000, 86_400_000
ENOUGH = 30    # replayed signals per group before its average says anything: below this one big trade decides it
SURE = 2.0     # off when Live lies further from the promise than this many standard errors: about 95% not chance
WINS, REST = "model verwacht winst", "model verwacht geen winst"
OUTSIDE = "valt buiten de dagen van het naspeelbestand: speel na met evenveel dagen"
UNPLAYED = "staat niet in het naspeelbestand (herhaling terwijl een trade nog liep, of nog niet afgelopen)"
NO_TEST = "geen toetscijfers van het model dat Live toen gebruikte"
Test = Tuple[int, str, Dict[str, Any]]   # (written at ms, file name, its .json)
DELTA = 0.002     # ADWIN: how sure a change must be (the usual value of the method)
MIN_SIDE = 15     # ADWIN: trades on each side before a change counts
PAPER = ("breakout", "accel", "snapback", "bounce")   # the paper lab's signal strategies
CLOSED = re.compile(r"^(.+?): \w+ ([\d.,e+-]+) -> ([\d.,e+-]+), net ([+-][\d.]+) USD$")   # paper_lab.log_exit
Results = Dict[str, List[Tuple[int, float]]]   # per series: (closed ms, net as a share of the position), oldest first


# ---------- what was read ----------
def read_log(path: Path, since_ms: int) -> Tuple[List[Dict[str, Any]], List[int]]:
    """(the one model's expectations since since_ms, one per market and minute: {"inst", "ts", "action", "expected",
    "problem"}; every time Live loaded the one model, also before since_ms)."""
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}
    loads: List[int] = []
    for e in read_jsonl(path, containing=('"one_model"',)):
        ts, one = int(e.get("ts_ms") or 0), e.get("one_model")
        if e.get("event") == "model_status" and e.get("model") == "one_model" and e.get("status") == "loaded":
            loads.append(ts)
        elif e.get("event") == "model_decision" and isinstance(one, dict) and ts >= since_ms:
            seen.setdefault((e.get("inst_id"), ts // M1), {
                "inst": e.get("inst_id"), "ts": ts, "action": e.get("action"), "expected": one.get("expected_bps"),
                "strategy": one.get("strategy"),
                "problem": one.get("problem") or (None if isinstance(one.get("expected_bps"), (int, float))
                                                  else "geen verwachting gelogd")})
    return sorted(seen.values(), key=lambda d: d["ts"]), sorted(loads)


def newest_replay(folder: Path) -> Optional[Path]:
    found = sorted(Path(folder).glob("gemist_live_*.csv"))   # the name holds the date and time it was made
    return found[-1] if found else None


def read_replay(path: Path) -> Dict[Tuple[str, str, int], float]:
    """The replayed signals as {(market, side, minute): net result in bps after costs}."""
    with Path(path).open(encoding="utf-8", newline="") as fh:
        return {(r["inst"], r["action"], int(r["decision_ms"]) // M1): float(r["net_bps"]) for r in csv.DictReader(fh)}


def tests_of(models: Path, rule: str) -> List[Test]:
    """Every one model's test kept for this exit rule, oldest first. The rule is read from the table it learned
    from, so renamed copies (_vorige, _<date>) count too and auto never takes auto_bodem's."""
    out = []
    for f in Path(models).glob("lightgbm_all_*.json"):
        try:
            meta = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(meta.get("held_out"), dict) and ta.rule_of(meta.get("table") or "") == rule:
            out.append((int(f.stat().st_mtime * 1000), f.name, meta))
    return sorted(out, key=lambda t: t[0])


def model_at(ts: int, loads: List[int], tests: List[Test]) -> Optional[Test]:
    """The test of the model Live used at ts: the newest written before Live last loaded the model (before ts itself
    when the log holds no load), or None."""
    i = bisect.bisect_right(loads, ts)
    at = loads[i - 1] if i else ts
    known = [t for t in tests if t[0] <= at]
    return known[-1] if known else None


def promised(meta: Dict[str, Any], strategy: Optional[str] = None) -> Dict[str, Optional[float]]:
    """What the test promised per trade in bps, per group; the rest follows from all trades minus the chosen ones.
    Of this strategy alone where the champion test kept that, else of all strategies together."""
    own = ((meta.get("champion_test") or {}).get("by_strategy") or {}).get(strategy)
    h, n = (own, own.get("n_test") or 0) if own else (meta.get("held_out") or {}, meta.get("n_test") or 0)
    k, wins, every = h.get("n_expected_positive") or 0, h.get("avg_net_bps_expected_positive"), h.get("avg_net_bps_all")
    return {WINS: wins, REST: None if every is None or n <= k else (every * n - (wins or 0) * k) / (n - k)}


# ---------- the pairing and the verdict ----------
def pair(decisions: List[Dict[str, Any]], loads: List[int], rows: Dict[Tuple[str, str, int], float], tests: List[Test],
         made_ms: int) -> Tuple[Dict[str, List[Tuple[float, float]]], Counter, Counter]:
    """Each expectation with its replayed result and its test's promise: ({group: [(net, promise)]}, why the other
    expectations were not counted, which test each counted one was held against)."""
    start = min(k[2] for k in rows) * M1 if rows else made_ms
    groups: Dict[str, List[Tuple[float, float]]] = {WINS: [], REST: []}
    out, used = Counter(), Counter()
    for d in decisions:
        if d["problem"] is not None:
            continue   # no expectation: section 1 counts these
        m = d["ts"] // M1   # the replay keys on the candidate, a moment before the analyst: it may be the minute before
        net = rows.get((d["inst"], d["action"], m), rows.get((d["inst"], d["action"], m - 1)))
        if net is None:
            out[OUTSIDE if not start - M1 <= d["ts"] <= made_ms else UNPLAYED] += 1
            continue
        g, test = WINS if d["expected"] > 0 else REST, model_at(d["ts"], loads, tests)
        promise = promised(test[2], d.get("strategy"))[g] if test else None
        if promise is None:
            out[NO_TEST] += 1
            continue
        groups[g].append((net, promise))
        used[test[1]] += 1
    return groups, out, used


def stats(rows: List[Tuple[float, float]]) -> Dict[str, Any]:
    """Count, share won, average result, average promise, the margin chance alone allows, and whether Live is off."""
    n = len(rows)
    if not n:
        return {"n": 0, "off": False}
    nets = [r[0] for r in rows]
    mean, promise = sum(nets) / n, sum(r[1] for r in rows) / n
    margin = SURE * statistics.stdev(nets) / math.sqrt(n) if n > 1 else math.inf
    return {"n": n, "won": sum(x > 0 for x in nets) / n, "mean": mean, "promise": promise, "margin": margin,
            "off": n >= ENOUGH and abs(mean - promise) > margin}


def verdict(g: Dict[str, Dict[str, Any]]) -> str:
    """One line: off wins over too few, and "nothing seen" needs enough signals the model expected profit from."""
    off = [f"{name}: {s['mean'] / 100:+.2f}% per trade, de toets beloofde {s['promise'] / 100:+.2f}% "
           f"(toevalsmarge {s['margin'] / 100:.2f}%)" for name, s in g.items() if s["off"]]
    if off:
        return "wijkt af: " + "; ".join(off)
    if g[WINS]["n"] < ENOUGH:
        return (f"te weinig signalen om iets te zeggen: {g[WINS]['n']} van de {ENOUGH} nodige nagespeelde signalen "
                "waarvan het model winst verwacht")
    return "geen afwijking gezien"


# ---------- ADWIN: did the result per trade change? ----------
def adwin(values: List[float]) -> Tuple[int, Optional[Tuple[float, int]]]:
    """ADWIN by hand (Bifet and Gavalda 2007): a window of the newest results; when an older and a newer part of it lie
    further apart than chance allows, the older part is dropped. Returns (where the window starts now, the average and
    number of trades dropped at the last change, or None when it never changed).
    shortcut: the method's extra margin for values between 0 and 1 is left out (returns are not); MIN_SIDE guards."""
    sums, squares, start, dropped = [0.0], [0.0], 0, None

    def apart(i: int, end: int) -> float:   # how far the two parts of the window lie apart, weighed by their sizes
        a, b = i - start, end - i
        gap = (sums[i] - sums[start]) / a - (sums[end] - sums[i]) / b
        return gap * gap / (1 / a + 1 / b)

    for x in values:
        sums.append(sums[-1] + x)
        squares.append(squares[-1] + x * x)
        end = len(sums) - 1
        while end - start >= 2 * MIN_SIDE:
            n = end - start
            mean = (sums[end] - sums[start]) / n
            need = 2 * max((squares[end] - squares[start]) / n - mean * mean, 0.0) * math.log(2 * math.log(n) / DELTA)
            if not any(apart(i, end) > need + 1e-12 for i in range(start + MIN_SIDE, end - MIN_SIDE + 1)):   # 1e-12: rounding
                break
            cut = max(range(start + 5, end - 4), key=lambda i: apart(i, end))   # where it changed: the sharpest split
            dropped = ((sums[cut] - sums[start]) / (cut - start), cut - start)
            start = cut
    return start, dropped


def live_results(closed: Path, log: Path) -> Results:
    """Live's fully closed bot trades (OKX's own figures) per strategy. The strategy is what the run that opened the
    trade named in its start line; a run from before it named one traded breakout."""
    try:
        rows = json.loads(Path(closed).read_text(encoding="utf-8")).get("rows") or []
    except (OSError, ValueError):
        return {}
    starts: List[Tuple[int, str]] = []
    for e in read_jsonl(log, containing=('"start"',)):
        if e.get("module") == "RUNNER" and e.get("event") == "start":
            starts.append((int(e.get("ts_ms") or 0), "+".join(e.get("strategies") or ["breakout"])))
    starts.sort()
    per: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if r.get("by_bot") and r.get("close_ms"):
            i = bisect.bisect_right(starts, (r.get("open_ms") or 0, "~"))
            per.setdefault(f"Live {starts[i - 1][1] if i else 'breakout'}", []).append(r)
    return {name: sorted((t["close_ms"], t["net"]) for t in live_result.sized(group)) for name, group in per.items()}


def paper_results(log: Path) -> Results:
    """The paper lab's closed trades of each signal strategy's plain account, from its log and its archived days."""
    from tools.demo_log import records
    out: Results = {}
    wanted = {f"{s} fut 10x": f"paper {s}" for s in PAPER}
    for e in records(log, containing=('"position_closed"',)):
        try:
            m = CLOSED.match(e.get("reason") or "")
            if not m or m[1] not in wanted:
                continue
            gross, entry, exit_, net = (float(str(v).replace(",", "")) for v in (e["realized_pnl"], m[2], m[3], m[4]))
        except (ValueError, KeyError):
            continue
        move = abs(exit_ / entry - 1) if entry else 0.0
        if move and gross:   # the position's size follows from the gross result and the price move
            out.setdefault(wanted[m[1]], []).append((int(e.get("ts_ms") or 0), net * move / abs(gross)))
    return out


def adwin_lines(series: Results) -> List[str]:
    """One line per series, starting with "ADWIN " (the dashboard reads these): drift yes or no, and since when."""
    out = []
    for name, rows in sorted(series.items()):
        values = [v for _ts, v in rows]
        start, dropped = adwin(values)
        now = values[start:]
        if not now:
            continue
        mean = 100 * sum(now) / len(now)
        if dropped:
            before = 100 * dropped[0]
            out.append(f"ADWIN {name}: drift yes, since {time.strftime('%d-%m %H:%M', time.localtime(rows[start][0] / 1000))} "
                       f"({'worse' if mean < before else 'better'}: {mean:+.2f}% per trade over {len(now)} trades, "
                       f"{before:+.2f}% over the {dropped[1]} before)")
        else:
            few = "" if len(now) >= 2 * MIN_SIDE else f", fewer than the {2 * MIN_SIDE} needed to tell"
            out.append(f"ADWIN {name}: drift no ({len(now)} trades, {mean:+.2f}% per trade{few})")
    return out


# ---------- B167: the selector's prediction errors and inputs ----------
SELECTOR_DRIFT, SELECTOR_REVIEW, SELECTOR_SEEN = "selector_drift.json", "selector_review.json", "selector_drift_seen.json"
REVIEW_GAP_MS = 14 * 86_400_000   # at most one selector review flag per 14 days (the Analyst's note on B167)
# Trade-off (the Analyst, B167): a key suppressed inside the gap is still saved as seen, so a real second change within
# 14 days of a flag never raises one; it still shows as "drift yes" in selector_drift_*.txt. Deferring it instead would
# bring back the repeated-key problem the gap exists for.


def selector_series(train: Path) -> Dict[str, Results]:
    """B165's daily streams (tools/strategy_selector.drift_streams): {"errors": {name: [(day ms, mean)]}, "inputs": ...}."""
    try:
        got = json.loads((Path(train) / SELECTOR_DRIFT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"errors": {}, "inputs": {}}
    return {kind: {name: [(int(ms), float(v)) for ms, v, _n in rows] for name, rows in (got.get(kind) or {}).items()}
            for kind in ("errors", "inputs")}


def selector_check(root: Path, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """ADWIN (the same adwin()) on the selector's daily prediction errors and causal inputs. A NEW change in the
    prediction errors (one never flagged before) writes state/selector_review.json: the next round refits the selector
    once even when its inputs are unchanged (auto_train). Input drift is reported, it flags nothing on its own (BTC's
    trend moves all the time). It never touches Live, Demo, config, a model or a frozen policy's status."""
    root = Path(root)
    train, now = root / "logs" / "training", int(time.time() * 1000) if now_ms is None else int(now_ms)
    lines, new = [], []
    try:
        kept = json.loads((train / SELECTOR_SEEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    kept = kept if isinstance(kept, dict) else {"keys": kept}   # an older list of keys only
    seen, last = set(kept.get("keys") or []), int(kept.get("last_flag_ms") or 0)
    for kind, label in (("errors", "prediction error"), ("inputs", "input")):
        for name, rows in sorted(selector_series(train)[kind].items()):
            values = [v for _ms, v in rows]
            start, dropped = adwin(values)
            now_part = values[start:]
            if not now_part:
                continue
            mean = sum(now_part) / len(now_part)
            if dropped:
                since = time.strftime("%Y-%m-%d", time.gmtime(rows[start][0] / 1000))
                lines.append(f"ADWIN selector {label} {name}: drift yes, since {since} ({mean:+.2f} over {len(now_part)} "
                             f"days, {dropped[0]:+.2f} over the {dropped[1]} before)")
                key = f"{name}@{rows[start][0]}"
                if kind == "errors" and key not in seen:
                    new.append(key)
            else:
                few = "" if len(values) >= 2 * MIN_SIDE else f", fewer than the {2 * MIN_SIDE} days needed to tell"
                lines.append(f"ADWIN selector {label} {name}: drift no ({len(values)} days, {mean:+.2f}{few})")
    flag = root / "state" / SELECTOR_REVIEW
    # a cut day can move as the series grows (the same drift seen again): at most one flag per REVIEW_GAP_MS
    raised = bool(new) and not flag.exists() and now - last >= REVIEW_GAP_MS
    if raised:
        flag.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(flag, json.dumps({"since_ms": now, "by": "B167 ADWIN", "changes": new}))
    if new:
        train.mkdir(parents=True, exist_ok=True)
        atomic_write((train / SELECTOR_SEEN), json.dumps({"keys": sorted(seen | set(new)),
                                                       "last_flag_ms": now if raised else last}))
    return {"lines": lines, "new": new, "flag": flag.exists()}


# ---------- the report ----------
def _row(name: str, s: Dict[str, Any]) -> str:
    if not s["n"]:
        return f"  {name:28} {0:6d}"
    return (f"  {name:28} {s['n']:6d}   {s['won']:5.0%}   {s['mean'] / 100:+.2f}% per trade   {s['promise'] / 100:+.2f}% per trade"
            f"   {'' if s['margin'] == math.inf else format(s['margin'] / 100, '.2f') + '%'}"
            + ("" if s["n"] >= ENOUGH else "   (te weinig)"))


def report(decisions: List[Dict[str, Any]], g: Dict[str, Dict[str, Any]], out: Counter, used: Counter, now_test: Optional[Test],
           replay: Path, made_ms: int, since_ms: int, now_ms: int, line: str, changes: List[str] = ()) -> str:
    day = lambda ms: time.strftime("%d-%m %H:%M", time.localtime(ms / 1000))   # noqa: E731
    have = [d for d in decisions if d["problem"] is None]
    why = Counter(d["problem"] for d in decisions if d["problem"] is not None)
    wins = sum(d["expected"] > 0 for d in have)
    h, n_test = (now_test[2].get("held_out") or {}, now_test[2].get("n_test") or 0) if now_test else ({}, 0)
    lines = [
        f"DRIFT WATCH: HOW DOES THE MODEL COMPARE WITH ITS TEST? Generated at {time.strftime('%Y-%m-%d %H:%M')}",
        f"Live log from {day(since_ms)} to {day(now_ms)}.",
        f"Naspeelbestand: {replay.name}, generated at {day(made_ms)} ({(now_ms - made_ms) / HOUR:.0f} hours old).",
        "",
        f"OORDEEL: {line}",
        "",
        "DID THE RESULT PER TRADE CHANGE? (ADWIN: per strategy, all closed trades, after costs, as a share of the position)",
        *(changes or ["ADWIN: no closed trades found"]),
        "",
        "1. PREDICTIONS",
        f"  {len(decisions)} signals reached the analyst. The model made {len(have)} predictions and skipped {sum(why.values())} signals"
        + (", for these reasons:" if why else "."),
        *(f"  {k:6d}  {w}" for w, k in why.most_common()),
        f"  The model expected a profit for {wins} of {len(have)} signals"
        + (f" ({h.get('n_expected_positive', 0) / n_test:.0%} of test trades across all strategies)." if n_test else "."),
        "",
        "2. REPLAY RESULTS AFTER COSTS VS TEST RESULTS",
        f"  {'':28} trades   won     result             test result        margin of error",
        _row(WINS[0].upper() + WINS[1:], g[WINS]),
        _row(REST[0].upper() + REST[1:], g[REST]),
        *(["  Excluded:", *(f"  {k:6d}  {w}" for w, k in out.most_common())] if out else []),
        *(["  Compared with tests for: " + ", ".join(f"{f} ({k})" for f, k in sorted(used.items()))] if used else []),
        "",
        "3. HOW DRIFT IS ASSESSED",
        f"  - A group needs {ENOUGH} replayed signals because a single large trade can otherwise",
        "    dominate the average.",
        "  - Drift means the result differs from the test by more than the margin of error",
        "    (twice the standard deviation divided by the square root of the trade count).",
        f"  - No drift is reported when the model expects a profit on at least {ENOUGH} signals and no group drifts.",
        "  - Each signal is compared with the test of the model loaded in Live at the time.",
        "    A new model counts after the bot restarts with it.",
        "",
        "NOTES",
        "  - The results come from running \"Replay missed Live signals.bat\".",
        "  - Compared per strategy where the model's champion test kept that, else with all strategies together.",
        "  - ADWIN only reports: it changes no trading, no threshold and no model.",
        "  - The model observes in Live. This report leaves the bot and Live rules unchanged.",
        "  - This is not financial advice.",
        ""]
    return "\n".join(lines)


def drift_evidence(decisions, replay, made_ms, comparison_rows, groups, exclusions, used, since_ms, now_ms):
    """Keep observation freshness separate from C18's existing model deviation verdict."""
    observed = max((key[2] * M1 for key in comparison_rows if key[2] * M1 <= now_ms), default=None)
    fresh = since_ms <= made_ms <= now_ms and observed is not None and observed >= since_ms
    expected = sum(d["problem"] is None for d in decisions)
    matched = sum(g["n"] for g in groups.values())
    alarm = any(g["off"] for g in groups.values())
    enough = alarm or groups[WINS]["n"] >= ENOUGH
    reason = ("Replay coverage is missing or stale for the requested period." if not fresh else
              "The current replay includes too few matched outcomes for a C18 verdict." if not enough else
              "The existing C18 deviation alarm fired on this replay." if alarm else
              "The current replay passed the existing C18 deviation check.")
    return {"schema": 1, "id": "c18", "title": "C18 drift and coverage",
            "source_s": observed / 1000 if observed is not None else None, "source_kind": "training_replay",
            "status": "recorded" if fresh and enough else "wait", "reason": reason, "owner": "Training",
            "dependency": ("Wait for current replay coverage and enough matched outcomes" if not fresh or not enough else
                           "Match dated alarms to independent outcomes to measure alarm accuracy"),
            "pins": {"replay": replay.name, "replay_made_ms": made_ms, "model_tests": dict(used)},
            "facts": {"expectations": {"value": expected, "unit": "signals"},
                      "matched": {"value": matched, "unit": "signals"},
                      "unmatched": {"value": expected - matched, "unit": "signals"},
                      "source_age": {"value": (now_ms - observed) / 1000 if observed is not None else None, "unit": "s"}},
            "coverage": {"fresh": fresh, "exclusions": dict(exclusions), "from_ms": since_ms, "through_ms": observed},
            "alarm": {"observed": alarm if enough else None, "evaluated": fresh and enough, "state": "alert" if alarm else
                      "clear" if enough else "wait", "accuracy": {"status": "wait", "delay_s": None, "misses": None,
                                                                   "false_alarms": None}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Does the one model behave in Live as its test promised? (read-only)")
    ap.add_argument("--days", type=float, default=7.0, help="how far back in Live's log")
    ap.add_argument("--log", default=str(ROOT / "logs" / "live" / "decisions.jsonl"))
    ap.add_argument("--replay-dir", default=str(ROOT / "logs" / "training"), help="where gemist_live_*.csv is")
    ap.add_argument("--models", default=str(ROOT / "models"), help="where the one model's .json files are")
    ap.add_argument("--rule", choices=tuple(EXIT_RULES), default="auto_bodem", help="the exit rule Live runs with")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--closed", default=str(ROOT / "logs" / "live" / "closed_trades.json"), help="Live's closed trades")
    ap.add_argument("--paper-log", default=str(ROOT / "logs" / "paper_lab" / "logs" / "demo" / "decisions.jsonl"))
    ap.add_argument("--selector", action="store_true", help="B167: only the selector's prediction errors and inputs")
    ap.add_argument("--root", default=str(ROOT), help="B167 --selector: the desk folder")
    a = ap.parse_args(argv)
    if a.selector:   # a round step after the selector; it reads files only
        got = selector_check(Path(a.root))
        text = "\n".join(["SELECTOR DRIFT (B167, ADWIN on the selector's daily prediction errors and inputs)",
                           *(got["lines"] or ["no selector streams yet"]),
                           f"Review flag: {'set: the next round refits the selector once' if got['flag'] else 'none'}.",
                           "ADWIN only reports and flags a review: it changes no trading, no threshold and no model."]) + "\n"
        out = Path(a.root) / "logs" / "training"
        out.mkdir(parents=True, exist_ok=True)
        atomic_write((out / f"selector_drift_{time.strftime('%Y%m%d-%H%M')}.txt"), text)
        print(text, flush=True)
        return 0
    replay = newest_replay(Path(a.replay_dir))
    if replay is None:
        print(f"No replay file (gemist_live_*.csv) in {a.replay_dir}. "
              "Run \"Replay missed Live signals.bat\" and retry.", flush=True)
        return 1
    if not Path(a.log).exists():
        print(f"Live log missing: {a.log}", flush=True)
        return 1
    now = int(time.time() * 1000)
    since, made = now - int(a.days * DAY), int(replay.stat().st_mtime * 1000)
    print(f"Reading the last {a.days:g} days of the Live log ...", flush=True)
    decisions, loads = read_log(Path(a.log), since)
    tests = tests_of(Path(a.models), a.rule)
    replay_rows = read_replay(replay)
    groups, out, used = pair(decisions, loads, replay_rows, tests, made)
    g = {name: stats(rows) for name, rows in groups.items()}
    line = verdict(g)
    changes = adwin_lines({**live_results(Path(a.closed), Path(a.log)), **paper_results(Path(a.paper_log))})
    text = report(decisions, g, out, used, model_at(now, loads, tests), replay, made, since, now, line, changes)
    folder = Path(a.out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    rep = folder / f"drift_{time.strftime('%Y%m%d-%H%M')}.txt"
    audit = drift_evidence(decisions, replay, made, replay_rows, g, out, used, since, now)
    atomic_write(rep, text + "B377 evidence " + json.dumps(audit, sort_keys=True) + "\n")
    print("\n" + text, flush=True)
    print(f"  Report: {rep}", flush=True)
    print(f"Drift watch ({a.days:g} days, {sum(d['problem'] is None for d in decisions)} predictions, "
          f"{g[WINS]['n']} replayed with expected profit): {line}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
