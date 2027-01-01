"""How far a Compass round is, at every level: the declared plan (round_plan.py) filled with what the round really wrote.

Read only. Work is counted in the round's own units (coin-months, exit files, settings), never in steps. A time comes from this
round's measured pace, or from earlier rounds on the same kind of work. Without either it says "no measurement yet".
"""
from __future__ import annotations

import heapq
import json
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dashboard.compass_steps import _day, _receipt, words
from dashboard.training_page import checkpoint_version, verified_simulation_completion
from dashboard.round_plan import BOXES, ENGINE_STEPS, MONTH, STEPS, step_groups, step_names
from engine.demo import places
from engine.learning import comparison_costs, paired_preparation, training_store
from tools.desk_db import read_round_results

KEEP_S = 20          # the pages ask every few seconds: one look at the files serves them all
NONE = "no measurement yet"
REPLAY = "replay the historical market union"
LEARN, OLD_YEARS = "learn from the old years", "fit-history.json"   # the step in which the older years are worked out, and their receipt
_BINS: Dict[str, tuple] = {}     # coin folder -> (mtime, month -> [(file name, write time)])
_PLAN: Dict[tuple, Dict[str, Any]] = {}   # ranking mark -> planned coin-months
PLAN = {step: (only, receipt, parts) for step, only, receipt, parts in (*STEPS, *ENGINE_STEPS)}
Span = Tuple[float, float]   # minutes, from and to


def _fresh(path: Path) -> Optional[tuple]:
    try:
        st = path.stat()
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _born(st: os.stat_result) -> float:
    return getattr(st, "st_birthtime", st.st_ctime)


def _around(minutes: float, measured: int) -> Span:
    """A range around an estimate that narrows as more was measured: half as wide again at one or two, 5% at the end."""
    off = min(.5, max(.05, measured ** -.5 if measured > 0 else 1))
    return minutes * (1 - off), minutes * (1 + off)


# ---------- what earlier rounds took ----------
def _attempts(root: Path) -> List[Dict[str, Any]]:
    """Every recorded Compass attempt, oldest first: its round, the minutes of the steps it finished ("whole"), of all it did
    ("spent") and when each began. A process that died is only found later, so how long its last step worked is not known."""
    out = []
    for row in sorted(read_round_results(root), key=lambda r: r.get("started_s") or 0):
        ident = re.search(r"auto_train_([0-9a-f]{32})[.]log$", str(row.get("log")))
        if not ident:
            continue
        trail = [x for x in row.get("steps") or () if isinstance(x, (list, tuple)) and len(x) == 2]
        ends = [at for _name, at in trail[1:]] + [None if row.get("outcome") == "stopped" else row.get("finished_s")]
        spent: Dict[str, float] = {}
        for (name, at), end in zip(trail, ends):
            spent[name] = spent.get(name, 0) + (max(0, end - at) / 60 if end else 0)
        whole = {k: v / 60 for k, v in (row.get("timings_s") or {}).items() if isinstance(v, (int, float))}
        out.append({"round": ident[1], "whole": whole, "spent": {**whole, **spent}, "began": trail})
    return out


@lru_cache(maxsize=64)
def _exit_table(path: str, _mark: tuple) -> Optional[Tuple[float, int]]:
    """An older round's own line about its exit table: (minutes per result file, files), when it worked out 1,000 or more."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            found = [m for m in (re.match(r"Outcome table \(B164a\): (\d+) coin-months replayed, \d+ reused, in (\d+) s", x) for x in fh) if m]
    except OSError:
        return None
    n, seconds = (int(found[-1][1]), int(found[-1][2])) if found else (0, 0)
    return (seconds / 60 / n, n) if n >= 1000 else None


def _file_pace(train: Path, folder: Path) -> Tuple[List[float], str]:
    """Minutes per exit result file: this round's finished months, else the last three rounds that wrote a whole table."""
    own = []
    for path in sorted(folder.glob("outcome-????-??.json")):
        got = _receipt(folder, path.name).get("status") or {}
        if (got.get("replayed") or 0) >= 100 and got.get("seconds"):
            own.append(got["seconds"] / 60 / got["replayed"])
    if own:
        return own, f"this round's {len(own)} finished month{'s' * (len(own) > 1)}"
    logs = sorted(train.glob("auto_train_20*.log"), reverse=True)
    old = [got for p in logs if (mark := _fresh(p)) and (got := _exit_table(str(p), mark))][:3]
    return [pace for pace, _n in old], f"{len(old)} earlier round{'s' * (len(old) != 1)} ({sum(n for _p, n in old):,} result files)" if old else ""


# ---------- the round's own log, read once and then only what is new ----------
_LOGS: Dict[str, Dict[str, Any]] = {}
MARKS = (("start", re.compile(r"B360: (\w+) starts")), ("done", re.compile(r"(\w+) done:")), ("parity", re.compile(r"^\s*Parity (\w+) from")),
         ("joined", re.compile(r"^\s*(Parity check) against")), ("saved", re.compile(r"^\s*(Alle trades bewaard|Al nagespeeld)")),
         ("report", re.compile(r"^\s*(Rapport in gewone taal|Outcome table)")))


def _log(path: Path) -> Dict[str, Dict[str, List[str]]]:
    """What each step's programs printed: {step: {mark: [names]}}. A step that starts again
    keeps the coins it finished, because their results are on disk, and forgets the rest."""
    kept = _LOGS.get(str(path))
    try:
        size = path.stat().st_size
        if not kept or size < kept["at"]:
            kept = _LOGS[str(path)] = {"at": 0, "step": "", "seen": {}}
        with path.open("rb") as fh:
            fh.seek(kept["at"])
            text = fh.read(8 << 20)
        text = text[:text.rfind(b"\n") + 1]
        kept["at"] += len(text)
        for line in text.decode("utf-8", "replace").splitlines():
            if line in PLAN or line.startswith(MONTH):
                kept["step"], kept["seen"][line] = line, {k: v for k, v in kept["seen"].get(line, {}).items() if k == "done"}
                continue
            seen = kept["seen"].setdefault(kept["step"], {})
            if "PARITY:" in line or "Parity failed" in line:   # the replay throws its coins away and does them all again
                seen.clear()
            for mark, pattern in MARKS:
                if found := pattern.findall(line):   # two programs can print on one line
                    seen.setdefault(mark, []).extend(found)
    except OSError:
        return kept["seen"] if kept else {}
    return kept["seen"]


# ---------- the counted parts. Each gives {"pct", "left": Span | None, "basis", "items": [[name, state, note]], "said"} ----------
@lru_cache(maxsize=2)
def _coin_months(path: str, _mark: tuple) -> Dict[str, int]:
    """Months of 1-minute candles per coin, from the files this round pinned (12 MB, so once per round)."""
    try:
        files = json.loads(Path(path).read_bytes()).get("files") or {}
    except (OSError, ValueError):
        return {}
    return dict(Counter(p[1] for p in (name.split("/") for name in files) if len(p) > 3 and p[0] == "klines" and p[2] == "1m"))


def _shared(train: Path, since: float, identity=None) -> Optional[Dict[str, Any]]:
    """With PCs helping, every unit of every coin is made before the first coin file: how far that is. None without them."""
    try:
        plan, parts = (json.loads((train / name).read_bytes()) for name in ("worker_farm.json", "worker_farm/replay.json"))
        if plan["kind"] != "replay" or plan["made"] < int(since):
            return None
        if identity is not None and parts.get("round") != identity:
            return None
        if parts["made"] < int(since):   # planned again after a stop, nothing shared yet, or nothing left to share
            parts = {"completed": 0, "queue": {"total": 1}, "elapsed_s": 0, "finished": not plan["cache_misses"]}
        done, total = parts["completed"], parts["queue"]["total"]
        units = 1 if parts["finished"] else (plan["cache_hits"] + plan["cache_misses"] * done / total) / plan["scanned_units"]
        return {"units": units, "done": done, "total": total, "minutes": parts["elapsed_s"] / 60, "finished": parts["finished"]}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def _replay_coins(train: Path, folder: Path, log: Dict[str, List[str]], starts: List[float], begun: Optional[float], now: float,
                  identity=None) -> Dict[str, Any]:
    """Every coin's part is one file: its birth is the start, its last write the end. Coins weigh by their months. The files
    outlive a pause, so this counts the same before, during and after it. begun: only while the replay runs now."""
    if not starts:   # files of another round, given up halfway, are not this round's work
        return {}
    pins = folder / "outcome-inputs.json"
    months = _coin_months(str(pins), _fresh(pins)) if pins.exists() else {}
    home = next((p.parent for p in sorted((train / "replay_parts").glob("*/coins.json"), key=lambda p: -p.stat().st_mtime)
                 if months and set(json.loads(p.read_text(encoding="utf-8"))) <= set(months)), None)
    if home is None:
        ranked = _receipt(folder, "ranking.json").get("coins") or ()
        if ranked and set(ranked) <= set(log.get("done", ())):   # the replay removes its parts before its last work: its log still has every coin
            return {"pct": 100.0, "said": f"{len(ranked)} of {len(ranked)} coins", "items": [[c, "done", ""] for c in ranked]}
        return {"said": "The replay has not written its coin list yet."} if begun else {}
    try:   # a round that replays only its ranked months says how many per coin; one without the file replays them all
        months = json.loads((home / "months.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    coins, files = json.loads((home / "coins.json").read_text(encoding="utf-8")), {e.name: e.stat() for e in os.scandir(home)}

    def worked(st: os.stat_result, end: float) -> Span:   # a coin that was cut off begins again in its old file: it counts from that start
        return max([_born(st), *(at for at in starts if _born(st) < at < end)]), end

    took = {c: worked(st, st.st_mtime) for c in coins if (st := files.get(f"{c}.csv.gz"))}
    busy = {c: worked(st, st.st_mtime if begun is None else now) for c in coins if c not in took and (st := files.get(f"{c}.csv.gz.new"))
            and (begun is None or st.st_mtime >= begun - 1)}
    minutes = {c: (b - a) / 60 for c, (a, b) in {**took, **busy}.items()}
    whole, ready = sum(months[c] for c in coins), sum(months[c] for c in took)
    pace = sum(minutes[c] for c in took) / ready if ready else None   # minutes per coin-month
    share = {c: min(.95, minutes[c] / (pace * months[c])) if pace else 0 for c in busy}
    spent, at = 0.0, 0.0   # the time in which any coin was at work: pauses fall out by themselves
    for a, b in sorted([*took.values(), *busy.values()]):
        spent, at = spent + max(0, b - max(a, at)) / 60, max(at, b)
    if begun and not busy and len(took) == len(coins):
        spent += max(0, now - max(at, begun)) / 60   # the parts after the last coin
    out: Dict[str, Any] = {"pct": 100 * (ready + sum(share[c] * months[c] for c in busy)) / whole, "spent": spent,
                           "said": f"{len(took)} of {len(coins)} coins, {ready:,} of {whole:,} coin-months",
                           "items": [[c, "done", f"{months[c]} months in {minutes[c]:.0f} min"] if c in took else
                                     [c, "running" if begun else "waiting", f"{months[c]} months, " + (f"about {100 * share[c]:.0f}%" if pace else NONE)
                                      + ("" if begun else " when it stopped")] if c in busy else
                                     [c, "waiting", f"{months[c]} months"] for c in coins]}
    if pace and len(took) < len(coins):   # the rest in the replay's own order over as many lanes as it used so far
        side = max(len(busy), round(sum(minutes.values()) / max(spent, 1e-9)), 1)
        lanes = [max(pace * months[c] - minutes[c], .05 * pace * months[c]) for c in busy] + [0.0] * (side - len(busy))
        heapq.heapify(lanes)
        for c in coins:
            if c not in took and c not in busy:
                heapq.heappush(lanes, heapq.heappop(lanes) + pace * months[c])
        out.update(left=_around(max(lanes), len(took)), basis=f"this round's own pace: {pace:.1f} min per coin-month over {len(took)} finished coins, {side} at a time")
    if (shared := _shared(train, max(starts), identity)):
        # shortcut: joining counts as a tenth of the replay; measure it once a round with PCs has finished
        out["pct"] = 90 * shared["units"] + out["pct"] / 10
        if not shared["finished"]:
            done, total = shared["done"], shared["total"]
            out["said"] = f"{done:,} of {total:,} parts, shared by all computers. The coins are put together after that"
            if done:
                out.update(left=_around(shared["minutes"] / done * (total - done), done),
                           basis=f"this round's own pace over {done:,} parts, without putting the coins together")
    return out


@lru_cache(maxsize=2)
def _exit_plan(path: str, _mark: tuple) -> Dict[str, Dict[str, int]]:
    """{month: {coin: result files this month still has to add}}: a file an earlier month of this round makes is reused."""
    try:
        plan = json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return {}
    seen, out = set(), {}
    for month in sorted(plan):
        fresh = set(plan[month]) - seen
        seen |= fresh
        out[month] = {coin: 0 for coin in sorted({x.split("/")[1] for x in plan[month]})}
        for name in fresh:
            out[month][name.split("/")[1]] += 1
    return out


@lru_cache(maxsize=64)
def _month_coins(path: str, _mark: tuple) -> Dict[str, Any]:
    """The coins of a finished month and their exit rules, from the result files its receipt names. Read once per receipt."""
    try:
        units = [name.split("/") for name in json.loads(Path(path).read_bytes())["publication"]["units"]]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    pairs = {(unit[1], unit[2]) for unit in units if len(unit) > 3 and unit[0] == "outcome_store"}
    rules, per = len({rule for _coin, rule in pairs}), Counter(coin for coin, _rule in pairs)
    return {"items": [[coin, "done", f"{n} of {rules} exit rules"] for coin, n in sorted(per.items())]} if per else {}


def _exit_month(train: Path, folder: Path, month: str, log: Dict[str, List[str]], starts: List[float], begun: Optional[float], now: float) -> Dict[str, Any]:
    """starts: every time this round began this month. begun: only while it runs now."""
    path = folder / "outcome-plan.json"
    work = _exit_plan(str(path), _fresh(path)).get(month) if path.exists() else None
    if not work:
        return {"said": "Its files are counted once the coins per month are fixed."}
    total, done, busy, new = sum(work.values()), set(log.get("done", ())) & work.keys() if starts else set(), {}, 0
    for coin in (set(log.get("start", ())) & work.keys()) - done if starts else ():
        written = [e.stat().st_mtime for kind in (os.scandir(train / "outcome_store" / coin) if (train / "outcome_store" / coin).is_dir() else ())
                   if kind.is_dir() for e in os.scandir(kind.path) if e.name.endswith(".csv.gz")]
        busy[coin] = min(sum(at >= min(starts) for at in written), work[coin])
    ready = float(sum(work[c] for c in done) + sum(busy.values()))
    out: Dict[str, Any] = {"pct": 100 * ready / total if starts and total else None,
                           "said": f"{total:,} exit result files for {len(work)} coins" if not starts else f"{ready:,.0f} of {total:,} exit result files, {len(done)} of {len(work)} coins",
                           "items": [[c, "done" if c in done else "running" if c in busy and begun else "waiting", f"{busy[c]:,} of {n:,} files" if c in busy else f"{n:,} files"] for c, n in work.items()]}
    paces, source = _file_pace(train, folder)
    if begun and len(starts) == 1 and done and ready:   # one unbroken run: its own clock and its own files belong together
        pace, basis = (now - begun) / 60 / ready, f"this month's own pace over {len(done)} finished coins"
        low, high = _around(pace, len(done))
    elif paces:   # results that earlier rounds left behind can make it shorter; how many is only known afterwards
        low, high = (min(paces), max(paces)) if len(paces) > 1 else (.7 * paces[0], 1.5 * paces[0])
        pace, basis = (low + high) / 2, f"{source}; shorter if older results can be reused"
    else:
        return out
    return {**out, "spent": ready * pace, **({"left": (low * (total - ready), high * (total - ready)), "basis": basis} if ready < total else {})}


def _coin_bins(folder: Path) -> Dict[str, list]:
    """Blocks in this coin's folder: month -> [(file name, write time)]. Listed again only when the folder mark changed."""
    try:
        mark = folder.stat().st_mtime_ns
    except OSError:
        return {}
    kept = _BINS.get(str(folder))
    if kept and kept[0] == mark:
        return kept[1]
    months: Dict[str, list] = {}
    try:
        for entry in os.scandir(folder):
            name = entry.name
            if name.endswith(".bin") and len(name) > 11 and name[4] == "-" and name[7] == "_":
                months.setdefault(name[:7], []).append((name, entry.stat().st_mtime))
    except OSError:
        return {}
    _BINS[str(folder)] = mark, months
    return months


def _old_plan(root: Path, folder: Path) -> Dict[str, Any]:
    """Planned coin-months of the old years: the round's receipt, else the engine's own ranking."""
    receipt = _receipt(folder, OLD_YEARS)
    coins = receipt.get("coins")
    if isinstance(coins, dict) and coins:
        return coins
    ranking = folder / "ranking.json"
    mark = (str(folder), _fresh(ranking), _fresh(root / "data" / "klines"))
    if mark in _PLAN:
        return _PLAN[mark]
    coins = {}
    try:
        from engine.learning import compass_windows, fit_history, holdout, outcomes
        windows = _receipt(folder, "ranking.json").get("windows") or {}
        if not windows.get("validation"):
            return {}
        span = [holdout._ms(outcomes.START), compass_windows.learning_end(windows)]
        closed = ()
        month_list = fit_history.months(*span, closed)
        klines = root / "data" / "klines"
        listing, gone = fit_history._listed(klines, span[1]), fit_history.absent(root / "logs" / "training")
        for month in month_list:
            try:
                ranked = fit_history.rank(klines, listing, month, gone)
            except (OSError, ValueError):
                continue
            for sym in ranked.get("coins") or ():
                coins.setdefault(sym, {})[month] = (ranked.get("listing") or {}).get(sym)
    except Exception:  # noqa: BLE001  the page still shows a percentage from the steps
        coins = {}
    _PLAN.clear()
    _PLAN[mark] = coins
    return coins


def _old_years(ctx: Dict[str, Any], starts: Optional[List[float]] = None) -> Dict[str, Any]:
    """Blocks made of blocks planned. A missing plan leaves the percentage to the steps.
    Only blocks written since the first start of this step in this round count. Older blocks stay uncounted."""
    plan = _old_plan(ctx["root"], ctx["folder"])
    home = ctx["train"] / "fit_history"
    if (ctx["folder"] / OLD_YEARS).exists() and ctx["status"].get("step") != LEARN:
        return {"pct": 100.0, "said": "The old years are saved."}
    if not plan:
        return {"said": "The planned blocks of the old years are not known yet."}
    planned = sum(len(months) for months in plan.values())
    begun = [at for at in (starts or ()) if isinstance(at, (int, float))]
    since = min(begun) if begun else ((ctx["status"].get("timings") or {}).get(LEARN) or [ctx["status"].get("started_s") or 0])[0] or 0
    done, items, older = 0, [], False
    for coin, months in sorted(plan.items()):
        ready = _coin_bins(home / coin)
        n = 0
        for month in months:
            files = ready.get(month) or ()
            if any(at >= since - 1 for _name, at in files):
                n += 1
            elif files:
                older = True
        done += n
        items.append([coin, "done" if n == len(months) else "running" if n else "waiting", f"{n} of {len(months)} blocks"])
    out = {"pct": 100 * done / planned if planned else None, "said": f"{done:,} of {planned:,} blocks", "items": items}
    if older:
        out["said"] += ". About: reused blocks are not counted yet"
        out["about"] = True
    return out


def share(steps: List[Dict[str, Any]], published: bool = False) -> Dict[str, Any]:
    """The one percentage of the round. Finished steps, and inside a step the parts made of parts planned.
    Steps weigh by measured times where they exist; otherwise each step weighs the same and the number is about."""
    if published:
        return {"pct": 100, "about": False, "how": "The round is finished and the new Demo account is published."}
    rows = [r for r in steps if r.get("state") != "not needed"]
    if not rows:
        return {"pct": 0, "about": True, "how": "About, from the steps alone: no step of this round is known yet."}
    raw = []
    for row in rows:
        minutes = float(row["minutes"]) if isinstance(row.get("minutes"), (int, float)) and row["minutes"] else 0.0
        left = sum(row["left"]) / 2 if row.get("left") else 0.0
        if row["state"] == "done":
            weight = minutes
        elif left:
            weight = minutes + left
        elif row.get("pct"):
            weight = minutes / max(row["pct"] / 100, 0.01)
        else:
            weight = 0.0   # unknown size: filled below, so a growing clock cannot pull the round down
        raw.append(weight)
    known = [w for w in raw if w]
    fill = (sum(known) / len(known)) if known else 1.0
    timed = bool(known)
    about, bits, num, den, wait = not timed, [], 0.0, 0.0, 0.0
    for row, weight in zip(rows, raw):
        if row.get("left") or not weight:
            about = True
        weight = weight or fill
        if row["state"] == "done":
            frac = 1.0
        elif row.get("pct") is not None:
            frac = row["pct"] / 100
        elif row["state"] == "waiting":
            frac = 0.0
        else:
            frac = 0.0
            about = True
        if row["state"] == "waiting" and frac == 0:
            wait += weight
        num, den = num + weight * frac, den + weight
        evidence = "unknown" if row["state"] == "unknown" else f"{int(100 * frac)}%"
        bits.append(f"{row['title']}: {evidence}")
    pct = min(99, int(100 * num / den)) if den else 0
    if den and wait / den >= .08:   # big steps still wait: never near 100
        pct = min(pct, int(100 * (1 - wait / den)))
    how = ("About, from the steps alone, each step the same weight: " if not timed else
           "Weighed by measured times of the steps: ") + "; ".join(bits[:8])
    if len(bits) > 8:
        how += f"; and {len(bits) - 8} more steps"
    how += ". Inside a step, parts made of parts planned."
    return {"pct": pct, "about": about or pct < 100, "how": how}


SWEEP = "test and qualify every strategy"
SCAN = "let the scan look at every moment"
ENGINE_PARTS = {
    "feature-coins": "Work out the market numbers per coin",
    "later-feature-coins": "Work out the later market numbers per coin",
    "scan-inputs": "Collect the hours for the scan",
    "scan-half-years": "Look back from each half-year border",
    "scan-model": "Fit the scan model",
    "strategy-tests": "Test every strategy with every setting",
    "judge-costs": "Judge the strategies after costs",
    "approved-list": "Write the approved list",
    "examples": "Collect the training examples",
    "learn-folds": "Train on the earlier periods",
    "threshold": "Choose the threshold",
    "final-fit": "Fit the final model",
    "exam-lock": "Lock the model and inputs for the exam",
    "exam-feature-coins": "Work out the exam market numbers per coin",
    "monthly-sweep": "Test the strategies through the exam year",
    "judge-months": "Judge the monthly lists after costs",
    "monthly-lists": "Make the list for each month",
    "exam-coin-hours": "Check the exam hours per coin",
    "exam-months": "Replay the exam month by month",
}


def _recorded_parts(step: str, state: str, status: dict) -> list:
    progress = status.get("compass_progress") or {}
    active = progress.get("part") if progress.get("step") == step else None
    parts = []
    for key, row in (progress.get("parts") or {}).get(step, {}).items():
        if key not in ENGINE_PARTS or not isinstance(row, dict):
            continue
        done, total = row.get("done"), row.get("total")
        if type(done) is not int or type(total) is not int or not 0 <= done <= total or total == 0:
            continue
        part = {"id": key, "title": ENGINE_PARTS[key], "pct": 100 * done / total,
                "state": "done" if done == total else state if key == active else "unknown"}
        if key == "strategy-tests" and type(row.get("strategies_total")) is int:
            n = row["strategies_total"]
            part["said"] = f"{done * n:,} of {total * n:,} strategy checks across coins"
        elif key.endswith("-coins") or key in ("exam-coin-hours", "monthly-sweep"):
            part["said"] = f"{done:,} of {total:,} coins checked"
        if isinstance(labels := row.get("labels"), list) and len(labels) == total:
            part["items"] = [[label, "done" if i < done else part["state"] if i == done else "waiting", "", 100 if i < done else 0]
                             for i, label in enumerate(labels) if isinstance(label, str)]
        parts.append(part)
    return parts


def _scan_items(folder: Path) -> list:
    items = []
    for path in sorted(folder.glob("scan-look-*.json")):
        stamp = path.stem.removeprefix("scan-look-")
        if not stamp.isascii() or not stamp.isdecimal():
            continue
        try:
            ms = int(stamp)
            day = datetime.fromtimestamp(ms / 1000, timezone.utc).date().isoformat()
        except (ValueError, OverflowError, OSError):
            continue
        receipt = _receipt(folder, path.name)
        if ("fold_start_ms" in receipt and receipt["fold_start_ms"] in (None, ms)
                and isinstance(receipt.get("rules"), list)):
            items.append([f"Before {day}", "done", ""])
    return items


def _engine_part(step: str, ctx: Dict[str, Any], begun: Optional[float]) -> Dict[str, Any]:
    """what engine_round counted itself in the step at work; for the sweep also what is done, what earned and what is on the list."""
    got, folder, out = ctx["status"].get("compass_progress") or {}, ctx["folder"], {}
    live = begun and got.get("step") == step
    if live and type(got.get("done")) is int and type(got.get("total")) is int and 0 <= got["done"] <= got["total"] > 0:
        out = {"pct": 100 * got["done"] / got["total"], "said": f"{got['done']:,} of {got['total']:,}"}
    if step == SCAN and (items := _scan_items(folder)):
        out["items"] = items
    if step == SWEEP:
        counts = got if live else _receipt(folder, "swept.json")
        if all(type(counts.get(name)) is int for name in ("strategies", "strategies_total", "settings", "settings_total", "earned")):
            if out.get("pct", 0) > 0 and not (counts["strategies"] or counts["settings"]):
                out["said"] = f"{int(out['pct'])}% of the work done"
            else:
                out["said"] = (f"{counts['strategies']:,} of {counts['strategies_total']:,} strategies, {counts['settings']:,} of {counts['settings_total']:,} settings done, "
                               f"{counts['earned']:,} earned after costs")
        lines = _receipt(folder, "sweep/approved.json").get("lines")
        if isinstance(lines, list):
            out["said"] = f"{out.get('said', 'Tested')}. {len(lines)} on the approved list"
            out["items"] = [[line["strategy"], "done", f"{line['level']}: {line['scope']['market']}, {line['scope']['coins']}, {line['exit']}"] for line in lines[:40]]
    return out


def _part(name: str, step: str, ctx: Dict[str, Any], begun: Optional[float], starts: List[float]) -> Dict[str, Any]:
    root, train, folder, now, log = ctx["root"], ctx["train"], ctx["folder"], ctx["now"], ctx["log"].get(step, {})
    if name == "engine":
        return _engine_part(step, ctx, begun)
    if name == "files":
        got = ctx["status"].get("compass_progress") or {}
        done, total, a, b = (got.get(k) for k in ("done", "total", "started_s", "updated_s"))
        started = ctx["status"].get("started_s")
        if (not begun or not total or not isinstance(started, (int, float)) or not isinstance(a, (int, float))
                or not started <= a <= begun or type(done) is not int or type(total) is not int
                or not 0 <= done <= total or not isinstance(b, (int, float)) or b < a or b > now + 2):
            return {}
        return {"pct": 100 * done / total, "said": f"{done:,} of {total:,} files",
                **({"left": _around((b - a) / 60 * (total - done) / done, 100), "basis": "this step's own pace"}
                   if ctx["working"] and 0 < done < total and b > a and now - b < 180 else {})}
    if step.startswith(MONTH) and name == "coins":
        return _exit_month(train, folder, step[len(MONTH):], log, starts, begun if ctx["working"] else None, now)
    if name == "coins":   # of the replay
        status = ctx["status"]
        identity = {k: status.get(k) for k in ("started_s", "dispatch_id")}
        return _replay_coins(train, folder, log, starts, begun if ctx["working"] else None, now, identity)
    if name == "parity":
        want = len(log.get("parity", ()))
        return {"said": f"{want} samples compared"} if want else {}
    if name == "old":
        return _old_years(ctx, starts) if begun or (folder / OLD_YEARS).exists() else {}
    return {}


def _reached(step: str, log: Dict[str, List[str]], parts: List[Dict[str, Any]], folder: Path) -> int:
    """The part a running step is at. What training does not record stays at the first part that is not proven done."""
    if step == REPLAY:
        return 3 if log.get("saved") else 3 if len(log.get("parity", ())) > 1 else 2 if log.get("joined") else 1 if parts[0].get("pct", 0) >= 100 else 0
    return next((i for i, p in enumerate(parts) if (p.get("pct") or 0) < 100), len(parts) - 1)


# ---------- the whole round ----------
_SPENT: Dict[tuple, float] = {}   # minutes per step at work, as last shown
_SHOWN: Dict[tuple, Dict[str, Any]] = {}   # per attempt: the highest percentage shown and what every step was thought to take then


def _words(name: str) -> Tuple[str, str]:
    return words(name) if name != MONTH else ("Work out the exits, month by month", "")


def _steps(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The plan with this round's months in it, and any step the plan does not know at its place in time."""
    months = sorted((_receipt(ctx["folder"], "ranking.json").get("months") or {}))
    status = ctx["status"]
    seen = list(dict.fromkeys(str(x[0]) for x in status.get("trail") or ()))
    paired = (ctx["simulation"] or "verify paired scope and evidence" in (status.get("timings") or {})
              or (ctx["folder"] / paired_preparation.SCOPE).is_file())
    engine = bool((status.get("resume") or {}).get("engine")) or (ctx["folder"] / ENGINE_STEPS[0][2]).is_file()
    ids = [x for step in step_names(paired=paired, engine=engine) for x in ([MONTH + m for m in months] or [MONTH] if step == MONTH else [step])]
    for i, name in enumerate(seen):
        if name not in ids and name != MONTH:
            before = next((s for s in reversed(seen[:i]) if s in ids), None)
            ids.insert(ids.index(before) + 1 if before else 0, name)
    rows = []
    box, loop = BOXES[0][0], BOXES[0][2]
    for name in ids:
        plan = MONTH if name.startswith(MONTH) else name
        only, receipt, parts = PLAN.get(plan, (None, None, ()))
        if plan in PLAN:   # a step the plan does not know stands with the one before it
            box, loop = step_groups(plan, paired=paired)
        title, why = _words(name)
        rows.append({"id": name, "title": title, "why": why, "only": only, "known": plan in PLAN, "parts": parts, "box": box, "loop": loop, "receipt": receipt,
                     "done": bool(receipt) and (ctx["folder"] / receipt.replace("{month}", name[len(MONTH):])).exists()})
    return rows


def _why(best: Dict[str, Any], totals: Dict[str, float], again: int, titles: Dict[str, str]) -> str:
    """The true reason a percentage is lower than it was: the only place that may say so."""
    if again > best["again"]:
        return "A step started again in this attempt."
    name, more = max(((k, v - best["totals"].get(k, 0)) for k, v in totals.items()), key=lambda x: x[1])
    told = lambda m: f"{m / 60:.1f} hours" if m >= 90 else f"{m:.0f} min"  # noqa: E731
    if more >= 1 and told(totals[name]) != told(best["totals"].get(name, 0)):
        return f"\"{titles[name]}\" now looks longer: about {told(totals[name])} instead of {told(best['totals'].get(name, 0))}."
    return "The estimate of the work still to come changed."


def build(root: Path, now: Optional[float] = None, *, alive: bool = True) -> Optional[Dict[str, Any]]:
    root, now = Path(root), time.time() if now is None else now
    status = training_store.read_summary(root / "state" / "auto_train.json")
    resume = status.get("resume") or {}
    summary = status.get("compass_round") or {}
    ident = resume.get("compass_id") or (summary.get("round_id") if status.get("state") == "completed" else None)
    if not isinstance(ident, str) or not re.fullmatch(r"[0-9a-f]{32}", ident):
        return None
    train = root / "logs" / "training"
    folder, timings = train / "compass" / ident, status.get("timings") or {}
    simulation = comparison_costs.is_simulation(resume or summary)
    published = status.get("state") == "completed" and (
        verified_simulation_completion(folder, summary) if simulation else
        (summary.get("no_demo") and not summary.get("engine")) or summary.get("demo_waits")
        or (folder / "paper.json").exists() and all(waits != ident for waits, *_ in places.without_account(root, now * 1000)))   # the operator: finished when its account stands
    open_ = status.get("state") in ("running", "publishing")   # this attempt is not among the recorded ones yet
    working = open_ and alive
    measurement = status.get("measurement") or {}
    started = status.get("started_s")
    key = (str(root), ident, started, status.get("dispatch_id"), measurement.get("run_id"))
    ctx = {"root": root, "train": train, "folder": folder, "now": now, "status": status, "working": working, "simulation": simulation,
           "log": _log(train / f"auto_train_{ident}.log")}
    past = _attempts(root)
    mine = [row for row in past if row["round"] == ident]
    # a pause, a stop or a failure clears the step's name; its start without an end stays
    current = status.get("step") if open_ else next((name for name, pair in reversed(timings.items()) if len(pair) == 1), None)
    rows = _steps(ctx)
    trail = status.get("trail") or ()
    marked = dict(trail)
    positions = {row["id"]: i for i, row in enumerate(rows)}
    next_start = {(name, start): (positions.get(next_name, -1), end)
                  for (name, start), (next_name, end) in zip(trail, trail[1:])}
    stages = measurement.get("stages") or {}
    attempt_starts = Counter(name for name, _ in trail)
    again = sum(max(0, attempt_starts[row["id"]] - 1) for row in rows if row["parts"])
    at = positions.get(current)
    furthest = max([i for i, row in enumerate(rows) if row["id"] in timings or row["done"]] + ([at] if at is not None else []), default=-1)
    out, measured, gone, unknown, left_low, left_high, totals = [], 0.0, 0.0, [], 0.0, 0.0, {}
    for i, row in enumerate(rows):
        name, pair = row["id"], timings.get(row["id"]) or []
        begun = pair[0] if pair else marked.get(name, started if name == current else None)
        next_i, next_s = next_start.get((name, begun), (-1, None))
        # The trail belongs to this process. Preparation has no closing timing of its own.
        advanced = (open_ and i < next_i and begun == marked.get(name)
                    and isinstance(started, (int, float)) and started <= begun <= next_s <= now
                    and stages.get(name, {}).get("state") in (None, "running", "succeeded"))
        ended = pair[1] if len(pair) > 1 else next_s if advanced else None
        starts = [at_ for got in mine for step, at_ in got["began"] if step == name] + ([begun] if open_ and begun else [])
        ran = [got["spent"][name] for got in mine if name in got["spent"]]   # by this round's earlier attempts, a paused one included
        if simulation and name == "publishing Compass paper account":
            state = "not needed"
        elif i == at and not published:
            state = "running" if working else "interrupted" if open_ else status.get("state", "unknown")
        elif name == "refresh complete monthly archives" and not begun and at is not None and i < at:
            state = "not needed"   # This attempt passed intake without refreshing. Earlier work still counts as time spent.
        elif ended is not None or any(name in got["whole"] for got in mine) or row["done"]:
            state = "done"
        elif i < furthest or published:
            state = "not needed" if row["only"] and not pair else "unknown"
        else:
            state = "waiting"
        here_now = ((ended if ended is not None else now) - begun) / 60 if open_ and begun and (ended is not None or i == at and working) else None
        spent = sum(ran) + (here_now or 0) if ran or here_now is not None else None
        if i == at or (key, name) in _SPENT:   # what a process that died had worked is in no record: what was shown then still counts
            spent = max(spent or 0, _SPENT.get((key, name), 0))
        if i == at:
            _SPENT[key, name] = spent
        others = [got["whole"][name] for got in past if got["round"] != ident and got["whole"].get(name, 0) > .02
                  and (name != LEARN or (train / "compass" / got["round"] / OLD_YEARS).exists())]   # a round without the older years says nothing
        parts, span, basis, pct = [], None, None, 100.0 if state == "done" else None
        if state in ("running", "waiting", "paused", "deferred", "stopped", "failed", "interrupted"):
            found = [{**_part(p, name, ctx, begun if i == at else None, starts), "title": title} for p, title, _count in row["parts"]]
            here = _reached(name, ctx["log"].get(name, {}), found, folder) if i == at and found else -1
            for k, part in enumerate(found):
                part["state"] = "done" if part.get("pct") == 100 else state if k == here else "unknown" if k < here else "waiting"
                parts.append(part)
            long = any(count == "long" and part["state"] != "done" for part, (_p, _title, count) in zip(parts, row["parts"]))
            if name == LEARN and not (folder / OLD_YEARS).exists() and not (parts and parts[0].get("pct") is not None):
                long = True   # old years still to come and their planned total is not known: no time for the whole step
            counted = next((p for k, p in enumerate(parts) if p.get("left") and (here < 0 or k >= here) and not long), None)
            if by_files := next((p["spent"] for p in parts if "spent" in p), 0):   # not by this attempt's clock
                spent = _SPENT[key, name] = by_files
            if counted:   # what follows in this step has no measurement of its own: named, never added
                span, basis = counted["left"], counted["basis"]
                rest = [p["title"] for p in parts[parts.index(counted) + 1:] if not p.get("left")]
                basis += f'. Not in it, never measured: {"; ".join(rest).lower()}' if rest else ""
            elif working and name != "replay paired offline accounts" and others and (long or not any(p.get("pct") for p in parts)):
                low, high = (min(others), max(others)) if len(others) > 1 else (.7 * others[0], 1.5 * others[0])
                used = spent or 0 if i == at else 0
                span, basis = (max(0, low - used), max(.5, high - used)), f"{len(others)} earlier attempt{'s' * (len(others) > 1)}"
            tally = [(p["pct"], len(p.get("items") or ()) or 1) for p in parts if p.get("pct") is not None and not long]
            if name == LEARN and not (folder / OLD_YEARS).exists() and not (parts and parts[0].get("pct") is not None):
                tally, pct = [], None   # the old years follow and have no planned total yet: the step has no share
            if tally:   # its counted parts say how far it is, else the time spent against the time expected
                pct = min(99.0, sum(p * n for p, n in tally) / sum(n for _p, n in tally))
            elif i == at and span and spent:
                pct = min(99.0, 100 * spent / (spent + sum(span) / 2))
        elif state == "done":
            receipt = folder / f"outcome-{name[len(MONTH):]}.json"
            mark = _fresh(receipt)
            parts = [{"title": title, "state": "done"} for _p, title, _count in row["parts"]]
            if name in (SWEEP, SCAN):
                parts[0].update(_engine_part(name, ctx, None))
            if name.startswith(MONTH) and mark:
                parts[0].update(_month_coins(str(receipt), mark))
        if recorded := _recorded_parts(name, state, status):
            if name == SWEEP and parts and parts[0].get("items"):
                approved = next((p for p in recorded if p["title"] == ENGINE_PARTS["approved-list"]), None)
                if approved:
                    approved["items"] = parts[0]["items"]
            parts = recorded
        if state != "not needed":
            totals[name] = (spent or 0) + (sum(span) / 2 if span else 0)
            measured, gone = measured + totals[name], gone + (spent or 0)
            if state != "done" and not span and pct != 99.0:   # 99: all that is counted is ready, only its short last parts follow
                unknown.append(row["title"])
            if span:
                left_low, left_high = left_low + span[0], left_high + span[1]
        for part in parts:
            part.pop("spent", None)
        out.append({**{k: row[k] for k in ("id", "title", "why", "only", "known", "box", "loop")}, "state": state, "minutes": spent, "pct": pct,
                    "left": span, "basis": basis if span else None if state in ("done", "not needed") else NONE, "parts": parts})
    told = share(out, published)
    pct, about, how = told["pct"], told["about"], told["how"]
    if published and simulation:
        how = "The paired simulation round finished. No Demo handoff."
    elif not published and (not working or current == "replay paired offline accounts"):
        pct = None
    if any(part.get("about") for row in out for part in row.get("parts") or ()):
        about, how = True, how + " Reused blocks are not counted yet."
    result = {"compass_id": ident, "state": "completed" if published else "running" if working else str(status.get("state")), "at_s": now, "pct": pct,
              "about": about, "how": how,
              "left": [left_low, left_high] if left_high and working and pct is not None else None, "unknown": unknown if not published else [], "steps": out,
              "boxes": [_box(*box, out) for box in BOXES if any(row["box"] == box[0] for row in out)], "minutes": sum(r["minutes"] or 0 for r in out),
              "started_s": status.get("started_s"), "dispatch_id": status.get("dispatch_id"), "note": None}
    best = _SHOWN.get(key)
    here = next((r["id"] for r in out if r["state"] in ("running", "paused")), None)
    ids = [r["id"] for r in out]
    back = bool(best and here and best.get("step") in ids and here in ids and ids.index(here) < ids.index(best["step"]) and again <= best["again"])
    if pct is not None and best and (best["pct"] - 1 == pct or (back and pct < best["pct"])):
        result["pct"] = best["pct"]   # one point is noise; a re-check of earlier files does not undo later work
        pct = best["pct"]
    elif pct is not None and best and pct < best["pct"]:
        result["note"] = (f"It was {best['pct']}% at {time.strftime('%H:%M', time.localtime(best['at']))}. "
                          + _why(best, totals, again, {r["id"]: r["title"] for r in out}))
    elif pct is not None:
        _SHOWN.clear()
        _SHOWN[key] = {"pct": pct, "at": now, "totals": totals, "again": again, "step": here}
    return result


def _box(ident: str, title: str, _loop: str, _steps_of: tuple, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One box of the Training page: its steps added up. No percentage and no time as long as one of them was never measured."""
    own = [r for r in rows if r["box"] == ident]
    todo = [r for r in own if r["state"] not in ("done", "not needed")]
    state = next((s for s in ("running", "paused", "deferred", "stopped", "failed", "interrupted", "unknown") if any(r["state"] == s for r in todo)), None) or (
        "waiting" if todo else "done" if any(r["state"] == "done" for r in own) else "not needed")
    spent = [r["minutes"] for r in own if r["minutes"] is not None]
    left = [sum(r["left"][k] for r in todo) for k in (0, 1)] if todo and all(r["left"] for r in todo) else None
    pct = 100 if state == "done" else min(99, 100 * sum(spent) / (sum(spent) + sum(left) / 2)) if left and spent and sum(spent) + sum(left) else None
    if pct is None and len([r for r in own if r["state"] != "not needed"]) == 1 and todo:   # the box is that one step
        pct = todo[0]["pct"]
    return {"id": ident, "title": title, "state": state, "pct": pct, "minutes": sum(spent) if spent else None, "left": left,
            "steps": [i for i, r in enumerate(rows) if r["box"] == ident]}


def declared(state: str) -> Dict[str, Any]:
    """The declared steps without a round: nothing was written, so no count, no time and no saved work. Every new round is a One Engine round."""
    blank = {"state": "waiting", "pct": 0, "minutes": None, "left": None}
    rows = []
    for name in step_names(engine=True):
        only, _receipt_name, parts = PLAN[name]
        title, why = _words(name)
        box, loop = step_groups(name, paired=False)
        rows.append({"id": name, "title": title, "why": why, "only": only, "known": True, "box": box, "loop": loop, **blank, "basis": None,
                     "parts": [{"title": part, "state": "waiting", "pct": 0} for _part_id, part, _count in parts]})
    return {"compass_id": None, "state": state, "at_s": None, "pct": 0, "about": False, "how": "", "left": None, "unknown": [], "steps": rows,
            "boxes": [{**_box(*box, rows), "pct": 0} for box in BOXES if any(row["box"] == box[0] for row in rows)], "minutes": 0, "started_s": None, "dispatch_id": None, "note": None}


_KEPT: Dict[str, tuple] = {}
_LOCK = threading.Lock()


def view(root: Path, *, alive: bool = True) -> Optional[Dict[str, Any]]:
    """build, at most once per KEEP_S for all pages together. None when there is no Compass round or it cannot be read."""
    with _LOCK:
        path = root / "state" / "auto_train.json"
        version = checkpoint_version(path)
        key = alive, version
        kept = _KEPT.get(str(root))
        if not kept or time.monotonic() - kept[0] >= KEEP_S or kept[1] != key:
            try:
                got = build(root, alive=alive)
            except Exception as error:  # noqa: BLE001  the rest of the page still shows; the plan says why it is not there
                got = {"error": f"{type(error).__name__}: {error}"[:200]}
            if checkpoint_version(path) != version:
                return None
            kept = _KEPT[str(root)] = time.monotonic(), key, got
        return kept[2]


def brief(got: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The same in short, for Home."""
    if not got or got.get("error"):
        return {}
    return {"pct": got["pct"], "about": got.get("about"), "how": got.get("how"), "left": got["left"], "at_s": got["at_s"], "unknown": len(got["unknown"]), "note": got["note"],
            "title": next((r["title"] for r in got["steps"] if r["state"] in ("running", "paused")), None),
            "step_no": next((i + 1 for i, r in enumerate(got["steps"]) if r["state"] in ("running", "paused")), None), "step_total": len(got["steps"]),
            "group": next((r["loop"] for r in got["steps"] if r["state"] in ("running", "paused")), None),
            "step_left": next((r["left"] for r in got["steps"] if r["state"] == "running"), None),
            "step_pct": next((r["pct"] for r in got["steps"] if r["state"] == "running"), None)}
