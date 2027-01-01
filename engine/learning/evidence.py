"""Evaluate experiment evidence and record rejection decisions.

    .venv\\Scripts\\python.exe tools\\evidence.py      adds this round's lines and writes evidence.json and evidence.txt

One append-only ledger, logs/training/experiments.jsonl: one line per test ever run, never edited. A line's id names
what was tested (test, name, hash, cost row, unit, window, compared_to, post_freeze), never its result. The same id
with the same result is not written again (the chance test's seed is fixed); the same id with a new result is written
as that look updated ("updated", its look_count kept): one look, its newest line counts. A new id is a new look; its
look_count is its place on the one cumulative list.

Labels, always compared with zero (U28):
  credible positive  on trades decided after the candidate's freeze plus the 14-day embargo (post_freeze), the 7-day
                     block range entirely above zero, at least 8 distinct weeks, the same sign in most counted months,
                     and q < Q on one Benjamini-Hochberg list over every p-value the ledger holds, every round (a look
                     without a p counts as p = 1);
  credible negative  the 7-day block range entirely at or below zero, on at least 8 weeks, on the simulated costs only;
                     a fixed-cost row and a paper account's own fills never reject: the simulated row judges;
  inconclusive       everything else, with why. A point above zero is not a pass; beating a loser is not a pass.
A range drawn on 3-day blocks (a span under 26 weeks, tools/bootstrap.py) gets no credible label.

Frozen candidates (models/frozen.json, one entry per model hash): a champion-test winner is frozen when it enters
the candidate slot or queue (B145/B279). B392 pins one 16-week decision window, the roster, data recipe and cost
calibration. After outcomes mature, prospective() records its executable picks against zero and the incumbent on
both cost models. Missing evidence is inconclusive. ready() requires all four rows to be credible positive before
the candidate can sit the exam. Other B152 callers retain the rolling gate. The exam is sat once per candidate
hash; it is labelled like every line, on both cost rows, and promotion requires credible positive evidence from both.
Every
champion-test winner sits it, in freeze order, and each sitting faces a stricter bar: its q must be under Q / m, with m
the sittings recorded in the ledger (exam_sat lines, one per candidate hash) plus this one (exam_m). m is on the exam's
ledger rows and its report, never in the pinned rules, so every freeze's rules hash stays valid.
The gate recomputes q over the whole ledger (a line keeps the q of its append). A hash with a credible negative is not
scored again.
Each round gather() adds the other results: the chance test's rows (walk-forward, champion test, final exam, paper
accounts), each strategy against zero on the raw and on Live's executable view (B150: the no-trade baseline), and the
situation map and the strategy search as families of looks.
A report and a gate only: it trades nothing, and no exit rule, entry threshold, size or risk value is in it.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import re
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT, SHORT_TABLE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import append_jsonl, read_jsonl  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
import bootstrap  # noqa: E402
import runlock  # noqa: E402

LEDGER, FROZEN = "experiments.jsonl", "frozen.json"   # in logs/training; in models
Q, WEEKS, MONTH_LEAST, MONTHS, TIMEOUT_WEEKS = 0.05, 8, 50, 3, 26
JUDGES = ("sim",)   # the only cost row that may reject (U28 (b)); fixed is the kinder one, paper fills a third series
DAY_MS = 86_400_000
WEEK_MS, EMBARGO_MS = 7 * DAY_MS, 14 * DAY_MS   # the embargo: a replayed trade runs 14 days at most
PROSPECTIVE_MS = 16 * WEEK_MS
PROSPECTIVE_WAIT_MS = WEEK_MS   # one week for a covering replay after the maturity UTC day closes
PROSPECTIVE_TESTS = {"prospective": "zero", "prospective vs champion": "champion"}
LABELS = ("credible positive", "credible negative", "inconclusive")


# ---------- the ledger ----------
def read(train: Path) -> List[Dict[str, Any]]:
    """The ledger's lines; train: the folder that holds it (logs/training)."""
    try:
        return list(read_jsonl(Path(train) / LEDGER))
    except OSError:
        return []


def file_hash(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _exam_model(model):
    if model is None or not Path(model).is_file():
        return None
    import manifest

    model = Path(model)
    meta = _json(model.with_suffix(".json"))
    return {"model_sha256": manifest.sha256(model),
            "recipe": {field: meta.get(field) for field in ("features", "rule", "table", "split_ms")}}


def exam_rules(control=None):
    """The declared rules for a new freeze, before any result."""
    import champion_test as ct
    import holdout
    import train_entry_model as tm

    return {"schema": 1, "q": Q, "weeks": WEEKS, "months": MONTHS, "month_least": MONTH_LEAST,
            "min_part": ct.MIN_PART, "costs": ["fixed", "sim"], "judges": list(JUDGES),
            "block_days": 7, "draws": bootstrap.N, "seed": bootstrap.SEED,
            "embargo_ms": EMBARGO_MS, "timeout_weeks": TIMEOUT_WEEKS,
            "control": _exam_model(control),
            "score_cut": tm.TRAIN_MIN_SCORE}   # the score cut its trades are judged under


def score_cut(rules) -> float:
    """The score cut (after costs) a frozen candidate is judged under: its rules' own, else Training's cut before
    B293 (0.60): rules without one were pinned before the change, and a freeze keeps the cut it was made under."""
    import train_entry_model as tm
    return float((rules or {}).get("score_cut", tm.OLD_MIN_SCORE))


def rules_hash(rules):
    return hashlib.sha256(json.dumps(rules, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exam_rule_error(freeze, control, model=None):
    if not freeze:
        return None
    if "rules" not in freeze:
        if model is not None and Path(model).name.startswith("lightgbm_all_"):
            return "the candidate has no pinned exam rules"
        return None
    rules = freeze["rules"]
    if not isinstance(rules, dict) or freeze.get("rules_sha256") != rules_hash(rules):
        return "the frozen exam rule hash does not match"
    if model is not None and freeze.get("candidate") != _exam_model(model):
        return "the candidate model or its feature recipe changed after the freeze"
    today = exam_rules(control)   # a frozen score cut stays its own (the old one, or today's)
    if score_cut(rules) not in (score_cut(None), today["score_cut"]) or (
            {k: v for k, v in rules.items() if k not in ("score_cut", "window")}   # Older frozen declarations include a window.
            != {k: v for k, v in today.items() if k != "score_cut"}):
        return "the exam rules or pinned control changed after the freeze"
    return None


def weeks_of(chance: Dict[str, Any]) -> Optional[int]:
    """Distinct 7-day blocks: the chance test's own count when its blocks are 7 days, else None (not on that grid)."""
    return int(chance.get("blocks") or 0) if chance.get("block_days") == 7 else None


def months_of(ts, x, least=None) -> List[int]:
    """[months with the sign of the mean, months counted]: calendar months of decisions with at least MONTH_LEAST
    trades; a month whose mean is zero does not agree."""
    import numpy as np
    ts, x = np.asarray(ts, dtype=np.int64), np.asarray(x, dtype=float)
    if not len(x):
        return [0, 0]
    least = MONTH_LEAST if least is None else least
    sign = 1 if x.mean() > 0 else -1
    month = np.asarray(ts, dtype="datetime64[ms]").astype("datetime64[M]")
    same = counted = 0
    for m in np.unique(month):
        v = x[month == m]
        if len(v) >= least:
            counted += 1
            same += int(np.sign(v.mean()) == sign)
    return [same, counted]


def _train_cut() -> float:
    import train_entry_model as tm
    return tm.TRAIN_MIN_SCORE


def line(what: str, candidate_id: str, chance: Optional[Dict[str, Any]], *, code_hash: Optional[str] = None,
         freeze_time: Optional[int] = None, data_window: Optional[List[int]] = None, post_freeze: bool = False,
         cost_column: str = "fixed", unit: str = "bps", months: Optional[List[int]] = None, exam_sat: bool = False,
         looks: int = 1, p_list: Optional[List[float]] = None, manifest_id: str = "",
         compared_to: str = "zero", exploratory: bool = False, context: Optional[str] = None,
         family: Optional[str] = None, arm_trades: Optional[List[int]] = None) -> Dict[str, Any]:
    """One ledger line before it gets its look count, q and label (B152-ledger.md's fields, and unit, months, looks).
    exploratory: a research run of a frozen candidate in every round. It is a line in the one ledger, with its
    own trial id, so every run is on record; but it is never a B152 look: no look count, no q, label "exploratory"
    (never credible, never a rejection, never a set-aside), and it is not on the many-tests list."""
    c = chance or {}
    ran = c.get("p") is not None
    row = {"what": what, "candidate_id": candidate_id, "code_hash": code_hash, "freeze_time": freeze_time,
           "data_window": data_window, "post_freeze": bool(post_freeze), "cost_column": cost_column, "unit": unit,
           "n_trades": int(c.get("n") or 0), "n_blocks": weeks_of(c), "block_days": c.get("block_days"),
           "mean_bps": c.get("mean"), "range_low_bps": c.get("low"), "range_high_bps": c.get("high"),
           "chance_ran": ran, "p": c.get("p") if ran else None, "months": months, "compared_to": compared_to,
           "manifest_id": manifest_id or "", "exam_sat": bool(exam_sat), "looks": int(looks),
           "train_cut": _train_cut()}   # Training's score cut when the line was made; a line without it: 0.60
    if arm_trades is not None or "arm_trades" in c:
        row["arm_trades"] = arm_trades if arm_trades is not None else c["arm_trades"]
    if "all_zero" in c:
        row["all_zero"] = c["all_zero"]
    if p_list is not None:
        row["p_list"] = [round(float(p), 4) for p in p_list]
    if context:
        row["context"] = context
    if family:
        row["family"] = family
    if exploratory:
        row["exploratory"] = True
    row["id"] = hashlib.sha256(json.dumps({k: row[k] for k in ("what", "candidate_id", "code_hash", "data_window",   # what
                                                                "cost_column", "unit", "compared_to", "post_freeze",
                                                                *(("exploratory",) if exploratory else ()),
                                                                *(("context",) if context else ()))},   # was
                                          # tested, never its result: a new result under it is that look updated
                                          sort_keys=True).encode()).hexdigest()[:16]
    return row


RESULT = ("n_trades", "n_blocks", "mean_bps", "range_low_bps", "range_high_bps", "p", "months", "p_list", "looks",
          "arm_trades", "all_zero", "post_freeze", "p_low", "train_cut")   # a research look's freeze or below-zero p may change


def newest(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One line per id, the newest: a look updated is still one look. B178: exploratory lines are no looks."""
    return list({r.get("id"): r for r in rows if not r.get("exploratory") and not _stale(r)}.values())


def _stale(r: Dict[str, Any]) -> bool:
    """A research look written under an older key (before the quarter key) stays on disk as history only."""
    x = r.get("research")
    if r.get("family") != "research" or not isinstance(x, dict):
        return False
    return x.get("kind") != "block" or r.get("id") != quarter_id(x.get("strategy_id"), x.get("state"), x.get("control"),
                                                                 x.get("block"))


def pvalues(rows: Iterable[Dict[str, Any]]) -> List[Tuple[Optional[str], float]]:
    """Every p on the list: (the line's id, p) for a single look; (None, p) for a family's members, p = 1 when unknown."""
    out = []
    for r in rows:
        if r.get("looks", 1) == 1 and "p_list" not in r:
            out.append((r.get("id"), 1.0 if r.get("p") is None else float(r["p"])))
        else:
            ps = list(r.get("p_list") or [])
            out += [(None, float(p)) for p in ps] + [(None, 1.0)] * max(0, int(r.get("looks", 1)) - len(ps))
    return out


def bh(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """Benjamini-Hochberg adjusted p (q) for every single-look line, on one list with every look in `rows` (each id
    once, its newest line)."""
    ps = pvalues(newest(rows))
    q = _bh([p for _, p in ps])
    return {ps[i][0]: round(q[i], 6) for i in range(len(ps)) if ps[i][0] is not None}


def _bh(ps: List[float]) -> List[float]:
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    q, best = [0.0] * m, 1.0
    for rank in range(m, 0, -1):   # from the largest p down: the running minimum of p * m / rank
        i = order[rank - 1]
        best = min(best, ps[i] * m / rank)
        q[i] = best
    return q


def q_negative(rows: List[Dict[str, Any]], rid: str, p_low: Optional[float]) -> Optional[float]:
    """A rejection's q on the same one list: this look's p replaced by its below-zero p (p_low)."""
    if p_low is None:
        return None
    ps = pvalues(newest(rows))
    at = next((i for i, (k, _) in enumerate(ps) if k == rid), None)
    if at is None:
        ps.append((rid, 1.0))
        at = len(ps) - 1
    vals = [p for _, p in ps]
    vals[at] = float(p_low)
    return round(_bh(vals)[at], 6)


def current(train: Path) -> Dict[str, Tuple[str, str]]:
    """Every look's verdict NOW, from the whole cumulative ledger (q, and for research the below-zero q, recomputed
    every run); the verdict written at its time stays on its line."""
    rows = read(train)
    qs, out, stamps = bh(rows), {}, seen(train)
    for r in newest(rows):
        if r.get("looks", 1) != 1 or "p_list" in r:
            continue
        if r.get("family") == "research":   # its freeze recomputed from research_seen.json, every run
            x = r["research"]
            r = dict(r, q_neg=q_negative(rows, r["id"], r.get("p_low")),
                     post_freeze=arrived_live(stamps.get(r.get("candidate_id")), x.get("weeks") or []))
        out[r["id"]] = label(r, qs.get(r["id"]))
    return out


def label(r: Dict[str, Any], q: Optional[float]) -> Tuple[str, str]:
    """U28's three answers, compared with zero, with why."""
    if r.get("prospective_sha256"):
        if r.get("at_ms", 0) < r["prospective_matures_ms"]:
            return "inconclusive", "the fixed prospective window or its outcome tail is still open"
        if r.get("prospective_problem"):
            return "inconclusive", r["prospective_problem"]
    rules = r.get("exam_rules") or {}
    weeks_min, months_min = rules.get("weeks", WEEKS), rules.get("months", MONTHS)
    if r.get("exam_sat") and rules and r.get("n_trades", 0) < rules["min_part"]:
        return "inconclusive", f"only {r.get('n_trades', 0)} of {rules['min_part']} required exam trades"
    if not r.get("chance_ran"):
        return "inconclusive", "the chance test did not run"
    if not r.get("n_trades") or 0 in (r.get("arm_trades") or []):
        return "inconclusive", "no trades on at least one side"
    weeks = r.get("n_blocks")
    if weeks is None:
        return "inconclusive", "the range is on 3-day blocks (a span under 26 weeks), not 7-day"
    if weeks < weeks_min:
        return "inconclusive", f"{weeks} of {weeks_min} weeks"
    low, high = r.get("range_low_bps"), r.get("range_high_bps")
    if r.get("all_zero", low == high == 0 and r.get("mean_bps") == 0):
        return "inconclusive", "all paired results are zero"
    if high is not None and high <= 0:
        if r.get("cost_column") not in rules.get("judges", JUDGES):
            return "inconclusive", f"below zero on the {r.get('cost_column')} costs; only the simulated row may reject"
        if r.get("family") == "research" and (r.get("q_neg") is None or r["q_neg"] >= rules.get("q", Q)):
            return "inconclusive", f"below zero, but q {r.get('q_neg')} after the many-tests correction"
        return "credible negative", "the whole range at or below zero"
    if low is None or low <= 0:
        return "inconclusive", "the range includes zero"
    if not r.get("post_freeze"):
        return "inconclusive", "above zero, but not on trades after a freeze"
    same, counted = (r.get("months") or [0, 0])
    if counted < months_min or same * 2 <= counted:
        return "inconclusive", f"months: the same sign in {same} of {counted} (at least {months_min} months of {rules.get('month_least', MONTH_LEAST)}+ trades)"
    bar, m = rules.get("q", Q), 1
    if r.get("exam_sat"):   # each extra sitting of the exam faces a stricter bar
        m = max(1, int(r.get("exam_m") or 1))
        bar = bar / m
    if q is None or q >= bar:
        return "inconclusive", f"q {q} after the many-tests correction" + (f" (exam bar {round(bar, 6)}, m = {m})" if m > 1 else "")
    return "credible positive", "the whole range above zero after the freeze, every check passed"


class LedgerBusy(RuntimeError):
    """The ledger's lock stayed held, so NOTHING was written. Every caller stops before it saves a signature, look
    id, exam verdict or receipt; the same rows come again at the next run."""


def append(train: Path, rows: List[Dict[str, Any]], now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """One writer at a time, so a research job beside a round cannot give two lines the same look count."""
    if not rows:
        return []   # nothing to write: no lock needed
    guard = runlock.acquire(Path(train) / "experiments.lock", attempts=300)   # up to a minute
    if guard is None:
        raise LedgerBusy(f"{Path(train) / 'experiments.lock'} stayed held for a minute: nothing written")
    try:
        return _append(train, rows, now_ms)
    finally:
        runlock.release(guard)


def _append(train: Path, rows: List[Dict[str, Any]], now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """Writes the new lines, each with its look count, its q on the one list over the whole ledger and itself, and its
    label: an id already held with the same result is skipped, with a new result it is that look updated. Returns the
    lines written."""
    old = read(train)
    last = {r.get("id"): r for r in old}
    new = []
    at = int(time.time() * 1000) if now_ms is None else int(now_ms)
    for r in rows:
        was = last.get(r["id"])
        if r.get("prospective_sha256") and (at < r["prospective_matures_ms"] or was is not None):
            continue   # one completed look per frozen comparison and cost, even if an input is rebuilt later
        if was is not None and all(was.get(k) == r.get(k) for k in RESULT):
            continue   # the same look, the same result: never twice
        last[r["id"]] = r
        new.append(dict(r, **({"updated": True} if was is not None else {})))
    if not new:
        return []
    for r in new:
        if r.get("exploratory"):   # on record, never a look
            r.update(at_ms=at, look_count=None, q=None, label="exploratory",
                     why="an exploratory run of a frozen candidate: never a B152 look, never a claim")
    looks = [r for r in new if not r.get("exploratory")]
    qs = bh(old + looks)
    total = sum(int(r.get("looks", 1)) for r in newest(old))
    first = {r.get("id"): r.get("look_count") for r in old}
    for r in looks:
        if r["id"] in first:   # an update of a look already on the list keeps its place
            r.update(at_ms=at, look_count=first[r["id"]], q=qs.get(r["id"]))
        else:
            total += int(r.get("looks", 1))
            first[r["id"]] = total
            r.update(at_ms=at, look_count=total, q=qs.get(r["id"]))
        if r.get("family") == "research":
            r["q_neg"] = q_negative(old + looks, r["id"], r.get("p_low"))
        r["label"], r["why"] = label(r, r["q"]) if "p_list" not in r and r.get("looks", 1) == 1 else ("inconclusive", "a family of looks")
    path = Path(train) / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with append_jsonl(path, sync=True) as fh:
        fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in new))
    return new


# ---------- frozen candidates ----------
def _frozen(models: Path) -> Dict[str, Any]:
    try:
        return json.loads((Path(models) / FROZEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _prospective_readers():
    import manifest

    readers = ("tools/evidence.py", "tools/champion_test.py", "tools/train_all_strategies.py",
               "tools/executable.py", "tools/bootstrap.py")
    return {name: manifest.code_hash(ROOT, name) for name in readers}


def replay_source(sitting, table, klines, markets):
    """B392 Training receipt for the B151 table. Coverage comes from the replay's eligible candle files."""
    import binance_candles as bc
    import holdout
    import replay_store as rs
    import rule_test as rt
    import train_all_strategies as ta

    table = Path(table)
    raw = table.with_name(table.name.replace("_tfm.csv.gz", ".csv.gz"))
    calibration = rt.fs.where(table.parent)
    if not markets or not raw.is_file() or not calibration.is_file() or rs.read_status(table.parent).get("table") != raw.name:
        return None
    built_ns = raw.stat().st_mtime_ns
    built_ms = built_ns // 1_000_000
    cal = rt.fs.read_costs(calibration)
    if calibration.stat().st_mtime_ns > built_ns:
        return None
    roster = sorted(set(markets))
    coverage = {}
    for coin in roster:
        spans = []
        for start, path in bc.files(klines, coin, "1m"):
            day = re.search(r"-(\d{4}-\d{2}-\d{2})\.zip$", path.name)
            if day:
                end = start + DAY_MS
            else:
                year, month = time.gmtime(start / 1000)[:2]
                end = start + calendar.monthrange(year, month)[1] * DAY_MS
            if end > built_ms:
                continue
            # Daily candles were usable only once every companion archive was present at replay time.
            paths = [path] if not day else [path.parent.parent / interval / f"{coin}-{interval}-{day[1]}.zip"
                                            for interval in bc.DAY_BARS]
            try:
                stats = [item.stat() for item in paths]
            except OSError:
                continue   # A daily companion can disappear while the monthly archive supersedes it.
            if any(not stat.st_size or stat.st_mtime_ns > built_ns for stat in stats):
                continue
            if spans and start == spans[-1][1]:
                spans[-1][1] = end
            else:
                spans.append([start, end])
        coverage[coin] = spans
    # Keep the sample counts that determine whether each cost qualifies.
    terms = ("fee_taker_bps", "fee_maker_bps", "half_spread_bps", "default_half_spread_bps", "size_usd", "k", "real")
    if any(field not in cal for field in terms[:-1]) or not re.fullmatch(r"[a-f0-9]{64}", sitting.get("settings") or ""):
        return None
    calibration = {field: cal.get(field) for field in terms}
    calibration.update({key: cal[key] for key in ("size_samples", "fills_with_book", "legacy") if key in cal})
    calibration["real"] = {kind: rows
                           for kind, rows in (calibration["real"] or {}).items() if kind in ("fee", "entry", "stop")}
    return {"roster": roster, "coverage": coverage, "built_ms": built_ms,
            "calibration": calibration, "table_pin": (sitting.get("tables") or {}).get(table.name),
            "data_sha256": rules_hash(sitting.get("data") or {}),
            "recipe": {"replay": rt.replay_code(), "engine": rt.engine(), "rule": ta.rule_of(table),
                       "strategies": list(rt.STRATEGIES), "inputs": sitting["settings"],
                       "fixed_round_trip_bps": 14.0, "fixed_funding_bps_8h": 1.0,
                       "readers": _prospective_readers(),
                       "timesfm": table.name.endswith("_tfm.csv.gz"), "packages": sitting.get("packages")}}


def _prospective_source(train, table):
    name = manifest_of(train, table) if table is not None else ""
    receipt = _json(Path(train) / name) if name else {}
    source = receipt.get("b392_prospective")
    return name, receipt, source if isinstance(source, dict) and receipt.get("table") == Path(table).name else {}


def _prospective_window(declared_ms, embargo_ms):
    start = declared_ms + embargo_ms
    return [start, start + PROSPECTIVE_MS]


def _own_window(window_ms, declared_ms, embargo_ms):
    """Check the window against the declaration, including the saved window of a legacy declaration."""
    start, stop = _prospective_window(declared_ms, embargo_ms)
    return (isinstance(window_ms, list) and [type(ms) for ms in window_ms] == [int, int]
            and window_ms[0] >= start and window_ms[1] - window_ms[0] == stop - start)


def _prospective_maturity(window_ms, embargo_ms):
    tail = window_ms[1] + embargo_ms
    return (tail // DAY_MS + 1) * DAY_MS   # exclusive end of the UTC day containing the outcome tail


def _prospective_replay_ready(source, roster, start, maturity, now):
    built_ms = source.get("built_ms")
    coverage = source.get("coverage") or {}
    return (type(built_ms) is int and maturity <= built_ms <= now
            and set(roster) <= set(source.get("roster") or [])
            and all(any(lo <= start and hi >= maturity for lo, hi in coverage.get(coin, ())) for coin in roster))


def _prospective_not_evaluable(source, roster, maturity, now):
    built_ms = source.get("built_ms")
    if type(built_ms) is int and maturity <= built_ms <= now:
        missing = sorted(set(roster) - set(source.get("roster") or []))
        if missing:
            return f"not evaluable: coins not replayed ({', '.join(missing)})"
    return "not evaluable: no covering replay before the seven-day deadline"


def _prospective_plan(entry, source, name, declared_ms):
    import executable
    import train_all_strategies as ta

    if source.get("built_ms", 0) > declared_ms:
        source = {}
    rules = entry["rules"]
    return {"schema": 1, "declared_ms": declared_ms, "window_ms": _prospective_window(declared_ms, rules["embargo_ms"]),
            "roster": source.get("roster") or [], "recipe": source.get("recipe"), "calibration": source.get("calibration"),
            "declaration_manifest": name, "declaration_source_sha256": rules_hash(source) if source else None,
            "max_positions": executable.MAX_POS, "cut_penalty": ta.CUT_PENALTY,
            "candidate": entry["candidate"], "rules_sha256": entry["rules_sha256"], "comparisons": PROSPECTIVE_TESTS}


def _plan_error(fz):
    plan = fz.get("prospective")
    if not isinstance(plan, dict) or fz.get("prospective_sha256") != rules_hash(plan):
        return "no verified fixed prospective declaration"
    declared = plan.get("declared_ms")
    rules = fz.get("rules")
    if (not isinstance(rules, dict) or type(rules.get("embargo_ms")) is not int or type(fz.get("freeze_time")) is not int
            or type(declared) is not int or declared < fz["freeze_time"] or plan.get("schema") != 1
            or not _own_window(plan.get("window_ms"), declared, rules["embargo_ms"])
            or plan.get("candidate") != fz.get("candidate") or plan.get("rules_sha256") != fz.get("rules_sha256")
            or plan.get("comparisons") != PROSPECTIVE_TESTS):
        return "the fixed prospective declaration does not match the candidate freeze"
    return None


def _fixed_rows(lines, fz):
    plan = fz["prospective"]
    rules = fz["rules"]
    tail = _prospective_maturity(plan["window_ms"], rules["embargo_ms"])
    compared = {"prospective": "zero", "prospective vs champion":
                f"champion {rules['control']['model_sha256']}" if rules.get("control") else "champion"}
    return {(r["what"], r["cost_column"]): r for r in lines
            if r.get("code_hash") == fz["code_hash"] and r.get("freeze_time") == fz["freeze_time"]
            and r.get("prospective_sha256") == fz["prospective_sha256"] and r.get("data_window") == plan["window_ms"]
            and r.get("prospective_matures_ms") == tail and r.get("at_ms", 0) >= tail
            and r.get("what") in compared and r.get("compared_to") == compared[r["what"]]
            and r.get("cost_column") in rules["costs"] and r.get("post_freeze")}


def _fixed_ready(train, lines, fz, now):
    plan = fz["prospective"]
    window = plan["window_ms"]
    start, stop = window
    maturity = _prospective_maturity(window, fz["rules"]["embargo_ms"])
    if now < maturity:
        return "wait", f"fixed 16-week prospective test ({_utc(start)} to {_utc(stop)} UTC, exclusive stop); awaiting closed outcomes"
    rows = _fixed_rows(lines, fz)
    need = {(test, cost) for test in PROSPECTIVE_TESTS for cost in fz["rules"]["costs"]}
    if rows.keys() != need:
        if now >= maturity + PROSPECTIVE_WAIT_MS:
            source = _json(Path(train) / manifest_of(train)).get("b392_prospective")
            return "set aside", _prospective_not_evaluable(source if isinstance(source, dict) else {},
                                                            plan["roster"], maturity, now)
        return "wait", "inconclusive: the fixed prospective window has no complete ledger result"
    receipts = {r.get("prospective_result_sha256") for r in rows.values()}
    if len(receipts) != 1 or None in receipts:
        return "set aside", "inconclusive: the fixed prospective rows have different evidence receipts"
    qs = bh(lines)
    verdicts = [(test, cost, *label({**r, "exam_rules": fz["rules"]}, qs.get(r["id"]))) for (test, cost), r in rows.items()]
    for rejected in ("credible negative", "inconclusive"):
        for test, cost, verdict, why in verdicts:
            if verdict == rejected:
                return "set aside", f"{verdict}: fixed {test} ({cost} costs), {why}"
    return "sit", "credible positive in the fixed 16-week window, against zero and the frozen champion on both costs"


def _utc(ms):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(ms / 1000))


def _score_fixed(train, table, slot, place, fz, now):
    rules, plan = fz["rules"], fz["prospective"]
    start = plan["window_ms"][0]
    tail = _prospective_maturity(plan["window_ms"], rules["embargo_ms"])
    if table is None or not tail <= now < tail + PROSPECTIVE_WAIT_MS:
        return []
    if len(_fixed_rows(read(train), fz)) == len(PROSPECTIVE_TESTS) * len(rules["costs"]):
        return []
    manifest_id, receipt, source = _prospective_source(train, table)
    roster = plan["roster"]
    if not _prospective_replay_ready(source, roster, start, tail, now):
        return []   # Missing or late archive coverage does not spend the fixed look.
    problem = None
    data = None
    if not roster or not plan["recipe"] or not plan["calibration"]:
        problem = "the prospective roster or data recipe was missing at the freeze"
    elif place is None or not Path(place).is_file():
        problem = "the frozen champion is unavailable"
    elif not source.get("calibration") or source.get("recipe") != plan["recipe"] or receipt.get("table") != Path(table).name:
        problem = "the table has no verified source matching the frozen data and cost recipe"
    elif plan["recipe"].get("readers") and plan["recipe"]["readers"] != _prospective_readers():
        problem = "the prospective evaluator changed after the freeze"
    else:
        try:
            data = _fixed_trades(table, slot, place, plan, rules, receipt)
        except (OSError, ValueError, KeyError, EOFError, zlib.error, ZeroDivisionError) as error:
            problem = f"the prospective table could not be verified ({type(error).__name__})"
    rows = []
    for cost in rules["costs"]:
        for what, comparison in PROSPECTIVE_TESTS.items():
            reason = problem
            chance, monthly, arms = None, None, None
            paired = comparison == "champion"
            if data is not None:
                chance, monthly, arms, reason = _fixed_chance(*data, cost, paired, rules)
            row = line(what, Path(slot).name, chance,
                       code_hash=fz["code_hash"], freeze_time=fz["freeze_time"], data_window=plan["window_ms"],
                       post_freeze=True, cost_column=cost, months=monthly, manifest_id=manifest_id,
                       compared_to=f"champion {rules['control']['model_sha256']}" if paired and rules.get("control") else comparison,
                       arm_trades=arms, family="fixed prospective")
            row.update(id=rules_hash([row["id"], fz["prospective_sha256"]])[:16], exam_rules=rules,
                       prospective_sha256=fz["prospective_sha256"], prospective_matures_ms=tail, prospective_problem=reason)
            rows.append(row)
    result_sha256 = rules_hash(rows)
    return [{**row, "prospective_result_sha256": result_sha256} for row in rows]


def _fixed_trades(table, slot, place, plan, rules, receipt):
    import numpy as np
    import champion_test as ct
    import executable
    import train_all_strategies as ta

    players = [str(slot), str(place)]
    with ta.observe_primary_reads(table) as observed:
        data = ta.read(table, (*ct.inputs_for(players), "net_sim_bps", "raw_score", "hold_min"))
    if (len(observed) != 1 or not observed[0] or observed[0]["pin"] != receipt.get("tables", {}).get(observed[0]["reader"])):
        raise ValueError("the B151 table contents changed")
    X, fixed, ts, strat = ta.arrays(data)
    coins = np.frombuffer(data["coin"], dtype=np.uint16)
    start, stop = plan["window_ms"]
    cohort = np.isin(coins, [i for i, coin in enumerate(data["coin_names"]) if coin in plan["roster"]])
    in_window = cohort & (ts >= start) & (ts < stop)
    if not np.isfinite(X[in_window, -2:]).all():
        raise ValueError("missing executable score or holding time")
    keep = in_window & (X[:, -2] - plan["cut_penalty"] >= score_cut(rules) - 1e-6)
    X, ts, strat, coins, fixed = X[keep], ts[keep], strat[keep], coins[keep], fixed[keep]
    sim, score, hold = X[:, -3:].T
    end = executable.ends(ts, hold)
    arms = []
    for player in players:
        picks = np.flatnonzero(ct.picks(player, X[:, :-3], strat)) if len(ts) else np.empty(0, dtype=int)
        # A combined model shares its position cap across its strategies. Each arm schedules its own picks.
        selected = executable.view(np.zeros(len(picks), dtype=int), coins[picks], ts[picks], end[picks],
                                   score[picks], plan["max_positions"])
        mask = np.zeros(len(ts), dtype=bool)
        mask[picks[selected]] = True
        arms.append(mask)
    round_calibration = receipt["b392_prospective"]["calibration"]
    if plan["calibration"] != round_calibration:
        # Replay units retain the pricing geometry that was flattened away when the joined table was published.
        side = X[:, ct.inputs_for(players).index("side")]
        sim = _reprice(table.parent, ta.STRATEGIES, data["coin_names"], ts, strat, coins, side, hold,
                       fixed, sim, arms[0] | arms[1], plan, round_calibration)
    return ts, {"fixed": fixed, "sim": sim}, *arms


def _reprice(train, strategies, coin_names, ts, strat, coin, side, hold, fixed, sim, active, plan, round_calibration):
    import numpy as np
    import fill_sim as fs
    import replay_store as rs

    required = {}
    for i in np.flatnonzero(active):
        group = (coin_names[coin[i]], strategies[strat[i]], _utc(ts[i])[:7])
        required.setdefault(group, {}).setdefault((ts[i], side[i]), []).append(i)
    result = np.full(len(ts), np.nan)
    cost = plan["recipe"]["fixed_round_trip_bps"]
    for (symbol, strategy, month), rows in required.items():
        matched = set()
        for path in (Path(train) / rs.HOME / symbol / strategy).glob(f"{month}_*.csv.gz"):
            for trade in rs._unit_rows(path):
                direction = trade["x"][0]
                indexes = rows.get((trade["decision_ms"], direction))
                if not indexes or len(indexes) != 1:
                    continue   # coincident labels cannot be repriced unambiguously
                i = indexes[0]
                if not (np.isclose(fixed[i], trade["net_bps"], atol=1e-5, rtol=1e-6)
                        and np.isclose(hold[i], trade["outcome"][-1], atol=1e-5, rtol=1e-6)):
                    continue
                args = (symbol, trade["at"], direction, trade["net_bps"], cost, trade["reason"] in rs.STOPS)
                recorded = fs.costs_of(round_calibration, *args)["net_sim_bps"]
                if not np.isclose(sim[i], recorded, atol=1e-5, rtol=1e-6):
                    continue
                result[i] = np.nan if i in matched else fs.costs_of(plan["calibration"], *args)["net_sim_bps"]
                matched.add(i)
    return result


def _fixed_chance(ts, costs, mine, theirs, cost, paired, rules):
    import numpy as np

    active = (mine | theirs) if paired else mine
    arms = [int(mine.sum()), int(theirs.sum())] if paired else None
    net = costs[cost][active]
    if not np.isfinite(net).all():
        return None, None, arms, f"one or more executable outcomes are missing on {cost} costs"
    if not len(net):
        return None, None, arms, "no executable trades in the fixed window"
    if paired:
        net = net * (mine[active].astype(int) - theirs[active].astype(int))
    times = ts[active]
    chance = bootstrap.chance(times, net, drawdown=False, block_days=rules["block_days"],
                              draws=rules["draws"], seed=rules["seed"])
    return chance, months_of(times, net, rules["month_least"]), arms, None


def set_aside(train: Path, models: Path, code_hash: str, now_ms: Optional[int] = None) -> Optional[str]:
    """Why a frozen hash may never be frozen or judged again (B128 review, shared by every candidate): a credible
    negative in the ledger, or TIMEOUT_WEEKS after its freeze without a credible positive. None while it may."""
    entry = _frozen(models).get(code_hash)
    if entry is None:
        return None
    if "prospective" in entry:
        fz = {"code_hash": code_hash, **entry}
        if _plan_error(fz):
            return None
        state, reason = _fixed_ready(train, read(train), fz, int(time.time() * 1000) if now_ms is None else int(now_ms))
        return reason if state == "set aside" else None
    mine = [r for r in read(train) if r.get("code_hash") == code_hash]
    bad = [r for r in mine if r.get("label") == "credible negative" and label(r, r.get("q"))[0] == "credible negative"]
    if bad:
        return f"credible negative: {bad[0].get('what')}, {bad[0].get('cost_column')} costs"
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if now - int(entry["freeze_time"]) > TIMEOUT_WEEKS * WEEK_MS and not any(r.get("label") == "credible positive" for r in mine):
        return f"inconclusive, timed out ({TIMEOUT_WEEKS} weeks after its freeze)"
    return None


def freeze(models: Path, model: Path, now_ms: Optional[int] = None, train: Optional[Path] = None, *, control=None) -> Optional[Dict[str, Any]]:
    """Writes the candidate's hash and freeze time before its window starts; an entry, once written, stays as it is.
    A hash frozen before and set aside since (set_aside: rejected or timed out) is refused: the entry comes back with
    "refused" and its reason, and it is never frozen or judged again. train: the ledger's folder (default: the round's
    logs/training beside models/; a registry kept elsewhere, as B165's, passes its own)."""
    h = file_hash(model)
    if h is None:
        return None
    got = _frozen(models)
    train = Path(train) if train is not None else Path(models).parent / "logs" / "training"
    if h in got:
        why = set_aside(train, models, h, now_ms)
        if why:
            return {"code_hash": h, **got[h], "refused": why}
    if h not in got:
        meta_path = Path(model).with_suffix(".json")
        meta = _json(meta_path)
        got[h] = {"name": Path(model).name, "freeze_time": int(time.time() * 1000) if now_ms is None else int(now_ms),
                  "table": meta.get("table"), "trained_at": meta.get("trained_at")}
        if (Path(models) / "candidate").resolve() in Path(model).resolve().parents and Path(model).name.startswith("lightgbm_all_"):   # the slot, or a queued winner beneath it
            rules = exam_rules(control if control is not None else Path(models) / Path(model).name)
            got[h].update(candidate=_exam_model(model), rules=rules, rules_sha256=rules_hash(rules))
            name, _, source = _prospective_source(train, meta.get("table"))
            plan = _prospective_plan(got[h], source, name, got[h]["freeze_time"])
            got[h].update(prospective=plan, prospective_sha256=rules_hash(plan))
        atomic_write(Path(models) / FROZEN, json.dumps(got, indent=1, sort_keys=True))
        if "rules" in got[h] and meta_path.is_file():
            atomic_write(meta_path, json.dumps({**meta, "exam_freeze": h}, indent=1))
    return {"code_hash": h, **got[h]}


def frozen_of(models: Path, model: Path) -> Optional[Dict[str, Any]]:
    meta = _json(Path(model).with_suffix(".json"))
    anchor = meta.get("exam_freeze")
    h = anchor or file_hash(model)
    got = _frozen(models).get(h) if isinstance(h, str) else None
    if anchor and (not got or "rules" not in got):
        return {"code_hash": h, "rules": None}   # a missing pinned freeze must block an exam
    return {"code_hash": h, **got} if got else None


def pin_late(models: Path, slot: Path, place: Path, train: Path, now_ms: Optional[int] = None) -> Optional[Tuple[str, str]]:
    """A lightgbm_all_ candidate frozen before exam rules were pinned. Every sitting of the
    final exam leaves a trace: an exam_sat ledger line under its hash, a "final_exam" key in its .json, or
    a final_exam_<stem>_*.txt report. With the frozen hash still the file's hash and none of those traces since its
    freeze, the exam was never sat: today's rules are pinned once with a dated "rules_pinned_late" note
    ("pinned"). With any trace it is not provable: ("rejected", why). None: nothing to do."""
    fz = frozen_of(models, slot)
    if not fz or "rules" in fz or not Path(slot).name.startswith("lightgbm_all_"):
        return None
    h = fz["code_hash"]   # found by the file's own hash: the file is the one frozen
    since = int(fz.get("freeze_time") or 0)
    meta_path = Path(slot).with_suffix(".json")
    meta = _json(meta_path)
    reports = [p for p in Path(train).glob(f"final_exam_{Path(slot).stem}_*.txt") if p.stat().st_mtime * 1000 >= since]
    if sat(train, h) or "final_exam" in meta or reports:
        return "rejected", "legacy freeze without exam rules, and it may have sat the exam since its freeze"
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    rules = {**exam_rules(place), "score_cut": score_cut(None)}   # frozen before the change, so judged at 0.60
    got = _frozen(models)
    got[h] = {**got[h], "candidate": _exam_model(slot), "rules": rules, "rules_sha256": rules_hash(rules),
              "rules_pinned_late": {"at": now, "why": "B278: frozen before rules were pinned; no exam trace since its freeze"}}
    atomic_write(Path(models) / FROZEN, json.dumps(got, indent=1, sort_keys=True))
    if meta_path.is_file():
        atomic_write(meta_path, json.dumps({**meta, "exam_freeze": h}, indent=1))
    return "pinned", f"B278: today's exam rules pinned late ({time.strftime('%Y-%m-%d %H:%M', time.localtime(now / 1000))})"


def pin_prospective(models, slot, place, train, table, now_ms):
    """Give an older pinned candidate a newly declared window without reusing its rolling evidence."""
    if table is None:
        return
    fz = frozen_of(models, slot)
    if not fz or not fz.get("rules") or "prospective" in fz or exam_rule_error(fz, place, slot) or sat(train, fz["code_hash"]):
        return
    if (now_ms - fz["freeze_time"] > fz["rules"]["timeout_weeks"] * WEEK_MS
            or set_aside(train, models, fz["code_hash"], now_ms)):
        return
    name, _, source = _prospective_source(train, table)
    if not source:
        return
    got = _frozen(models)
    entry = got[fz["code_hash"]]
    plan = _prospective_plan(entry, source, name, now_ms)
    entry.update(prospective=plan, prospective_sha256=rules_hash(plan))
    atomic_write(Path(models) / FROZEN, json.dumps(got, indent=1, sort_keys=True))


def prospective(models: Path, slot: Path, place: Optional[Path], table: Optional[Path], *,
                train: Optional[Path] = None, now_ms: Optional[int] = None) -> List[Dict[str, Any]]:
    """The frozen candidate on the round's replayed trades decided after its freeze plus the embargo: its picks against
    zero, and its picks minus the champion's on the same trades against zero, after the fixed and the simulated costs."""
    import numpy as np
    import champion_test as ct
    import train_all_strategies as ta
    fz = frozen_of(models, slot)
    if fz is None and table is not None:
        fz = freeze(models, slot, now_ms=now_ms, train=train)
    if fz is None or exam_rule_error(fz, place, slot):
        return []
    if "prospective" in fz:
        if _plan_error(fz):
            return []
        if train is None:
            train = Path(table).parent if table is not None else Path(models).parent / "logs" / "training"
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        return _score_fixed(Path(train), table, slot, place, fz, now)
    if table is None or Path(slot).name.startswith("lightgbm_all_"):
        return []
    if any(r.get("code_hash") == fz["code_hash"] and r.get("label") == "credible negative"
           and label(r, r.get("q"))[0] == "credible negative"
           for r in read(Path(table).parent)):
        return []   # rejected once: never scored again
    rules = fz.get("rules") or exam_rules(place)
    start = int(fz["freeze_time"]) + rules["embargo_ms"]
    players = [str(slot), *([str(place)] if place is not None and Path(place).exists() else [])]
    data = ta.read(table, (*ct.inputs_for(players), "net_sim_bps", "raw_score"))
    X, net, ts, strat = ta.arrays(data)
    sim, raw, X = X[:, -2], X[:, -1], X[:, :-2]
    keep = (ts >= start) & ~(raw - ta.CUT_PENALTY < score_cut(fz.get("rules")) - 1e-6)   # its frozen cut
    X, net, ts, strat, sim = X[keep], net[keep], ts[keep], strat[keep], sim[keep]
    window = [start, int(ts.max())] if len(ts) else [start, start]
    pinned = manifest_of(Path(table).parent, table)   # the round's baseline of this table
    mine = ct.picks(str(slot), X, strat) if len(ts) else np.zeros(0, dtype=bool)
    theirs = ct.picks(str(place), X, strat) if len(ts) and len(players) > 1 else None
    rows = []
    chance_options = {"drawdown": False, "block_days": rules["block_days"],
                      "draws": rules["draws"], "seed": rules["seed"]}
    for cost, y in (("fixed", net), ("sim", sim)):
        if cost not in rules["costs"]:
            continue
        ok = ~np.isnan(y)
        x, t = y[mine & ok], ts[mine & ok]
        common = dict(code_hash=fz["code_hash"], freeze_time=int(fz["freeze_time"]), data_window=window,
                      post_freeze=True, cost_column=cost, manifest_id=pinned)
        rows.append(line("prospective", slot.name, bootstrap.chance(t, x, **chance_options) if len(x) else None,
                         months=months_of(t, x, rules["month_least"]), **common))
        if theirs is not None:   # the paired difference on every trade of the window: mine taken minus theirs taken
            d = (y * (mine.astype(float) - theirs.astype(float)))[ok]
            rows.append(line("prospective vs champion", slot.name,   # the difference against zero: the champion
                             bootstrap.chance(ts[ok], d, **chance_options) if len(d) else None,
                             months=months_of(ts[ok], d, rules["month_least"]),
                             arm_trades=[int((mine & ok).sum()), int((theirs & ok).sum())],
                             compared_to=f"champion {file_hash(place)}", **common))
    return [{**row, "exam_rules": rules} for row in rows] if "rules" in fz else rows


def ready(train: Path, models: Path, slot: Path, place: Optional[Path], now_ms: Optional[int] = None) -> Tuple[str, str]:
    """What the final exam may do with the waiting candidate: ("sit" | "set aside" | "wait", why), from its newest
    prospective lines in the ledger. Without a champion in place (place None or missing) it never sits: it waits, and
    times out after TIMEOUT_WEEKS only when its rows against zero are not credible positive."""
    fz = frozen_of(models, slot)
    if fz is None:
        return "wait", "not frozen yet"
    h, now = fz["code_hash"], int(time.time() * 1000) if now_ms is None else int(now_ms)
    if (error := exam_rule_error(fz, place, slot)) is not None:   # only a legacy freeze made before rules were
        if "prospective" in fz and not _plan_error(fz):
            state, reason = _fixed_ready(train, read(train), fz, now)
            if state == "set aside":
                return state, reason
        if "rules" not in fz and now - int(fz.get("freeze_time") or now) > TIMEOUT_WEEKS * WEEK_MS:   # pinned times out;
            # A legacy pinned binding that mismatches stays blocked until it is resolved on purpose.
            return "set aside", f"{error}; inconclusive, timed out ({TIMEOUT_WEEKS} weeks after its freeze)"
        return "wait", error
    if sat(train, h):
        return "set aside", "it sat the final exam already (once per candidate)"
    rules = fz.get("rules") or exam_rules(place)
    lines = read(train)
    if "prospective" in fz:
        if error := _plan_error(fz):
            return "wait", error
        return _fixed_ready(train, lines, fz, now)
    if Path(slot).name.startswith("lightgbm_all_"):
        if reason := set_aside(train, models, h, now):
            return "set aside", reason
        if now - fz["freeze_time"] > rules["timeout_weeks"] * WEEK_MS:
            return "set aside", "inconclusive, timed out without a fixed prospective declaration"
        return "wait", "awaiting a verifiable fixed prospective declaration"
    qs = bh(lines)   # the gate's q: over the whole ledger now, not the one at the line's append
    newest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in lines:
        if r.get("code_hash") == h and r.get("what", "").startswith("prospective"):
            got = dict(zip(("label", "why"), label({**r, "exam_rules": rules}, qs.get(r.get("id")))))
            newest[(r["what"], r["cost_column"])] = {**r, **got}
    bad = [r for r in lines if r.get("code_hash") == h and r.get("label") == "credible negative"
           and label(r, r.get("q"))[0] == "credible negative"] or \
        [r for r in newest.values() if r.get("label") == "credible negative"]   # any line ever, not only the newest
    if bad:
        return "set aside", f"credible negative: {bad[0]['what']}, {bad[0]['cost_column']} costs"
    if place is None or not Path(place).exists():   # the ledger's rule needs the comparison with the champion in place
        zero = [newest.get(("prospective", c)) for c in rules["costs"]]
        if all(r and r.get("label") == "credible positive" for r in zero):   # credible: it waits, never times out
            return "wait", "credible positive against zero; no champion in place to compare with"
        return ("set aside", f"inconclusive, timed out ({rules['timeout_weeks']} weeks after its freeze)") \
            if now - int(fz["freeze_time"]) > rules["timeout_weeks"] * WEEK_MS else ("wait", "no champion in place to compare with")
    need = {(w, c) for w in ("prospective", "prospective vs champion") for c in rules["costs"]}
    timed_out = now - int(fz["freeze_time"]) > rules["timeout_weeks"] * WEEK_MS
    if need <= set(newest) and all(newest[k].get("label") == "credible positive" for k in need):
        return "sit", "credible positive after its freeze, against zero and against the champion"   # every one sits
    if timed_out:   # the timeout is for a candidate still inconclusive; a credible one waits for a new block
        return "set aside", f"inconclusive, timed out ({rules['timeout_weeks']} weeks after its freeze)"
    waiting = [f"{k[0]} ({k[1]}): {newest[k].get('label')}, {newest[k].get('why')}" for k in sorted(need) if k in newest]
    return "wait", "; ".join(waiting) or "no trade after its freeze and the 14-day embargo yet"


def sat(train: Path, code_hash: str) -> bool:
    """Whether this candidate hash sat the final exam (B152: once per candidate)."""
    return any(r.get("exam_sat") and r.get("code_hash") == code_hash for r in read(train))


def exam_spent(train: Path) -> bool:
    """Whether the ledger records an exam sitting.
    B279: exam_m makes each extra sitting face a stricter bar."""
    return any(r.get("exam_sat") for r in read(train))


PRE_LEDGER_SITTINGS = 1   # The period was seen during design, so count one earlier look.


def exam_m(train: Path) -> int:
    """The many-tests count for the next sitting: candidates that sat the exam (distinct exam_sat hashes, plus the
    pre-ledger sitting) + 1."""
    return len({r.get("code_hash") for r in read(train) if r.get("exam_sat")}) + PRE_LEDGER_SITTINGS + 1


def manifest_of(train: Path, table: Optional[Path] = None) -> str:
    """The name of the newest manifest (of this table, when named); "" without one."""
    try:
        import manifest
        m = manifest.newest(Path(train), table)
    except (OSError, ValueError, ImportError):
        return ""
    return m.name if m else ""


# ---------- this round's other results ----------
def _json(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def gather(root: Path) -> List[Dict[str, Any]]:
    """Lines for the results this round wrote (see the module text)."""
    root = Path(root)
    train, models = root / "logs" / "training", root / "models"
    rows, pinned = [], manifest_of(root / "logs" / "training")
    table = max((f for f in train.glob("trades_*.csv.gz") if not f.name.endswith(SHORT_TABLE)),
                key=lambda f: f.stat().st_mtime, default=None)
    for r in _json(train / "bootstrap.json").get("rows") or []:   # walk-forward, champion test, final exam, paper
        what, name = str(r.get("source")), str(r.get("name"))
        model = next((p for p in (models / f"{name}.txt", models / "challengers" / f"{name}.json") if p.exists()), None)
        rows.append(line(what, name, r, code_hash=file_hash(model) if model else None, manifest_id=pinned,
                         cost_column="paper" if what == "paper" else "fixed", unit=str(r.get("unit") or "bps"),
                         context=r.get("regime"),
                         data_window=None if what == "paper" or table is None else [table.name]))   # a new table: a
                         # new look; a paper account's growing trades: its one look updated
    ex = _json(train / "executable.json")   # each strategy against zero, on both views: the no-trade baseline
    for s in ex.get("strategies") or []:
        for view in ("raw", "executable"):
            for cost, v in (("fixed", s.get(view) or {}), ("sim", (s.get(view) or {}).get("sim") or {})):
                if v.get("n"):   # two rows, never averaged; only the simulated one may reject
                    rows.append(line(f"strategy vs no trade ({view} view)", str(s["strategy"]), v, manifest_id=pinned,
                                     cost_column=cost, data_window=[ex.get("table")] if ex.get("table") else None,
                                     compared_to="no trade"))
    sm = _json(train / "situation_map.json")
    if sm.get("tests"):   # every column and pair test is a look, with its own p; an older map without that list
        ps = [*(sm.get("p_all") or []), *(sm.get("pair_p_all") or [])] or \
            [t["p"] for t in sm.get("survivors") or [] if t.get("p") is not None]   # keeps the survivors', the rest as 1
        rows.append(line("situation map", f"{sm.get('table')} {sm.get('made')}", None,
                         looks=int(sm["tests"]) + int(sm.get("pair_tests") or 0), p_list=ps))
    ev = _json(train / "evolve.json")
    tested = [t.get("unseen") or {} for t in ev.get("tested") or []]
    if tested:
        rows.append(line("strategy search", str(ev.get("made") or "evolve"), None, looks=len(tested),
                         p_list=[u["p"] for u in tested if u.get("p") is not None]))
    return rows + research(train)[0]


# ---------- B250: research results of published strategies (B248 channel breakout, B249 CMOM) ----------
# Read as their builders write them, logs/training/research/<strategy_id>.json: B248 (tools/channel_breakout.py:
# "differences" per control, weekly start_ms / candidate_bps / delta_bps) and B249 (tools/cmom.py: "weekly" rows with a
# net fraction, "control_diffs" with an optional per-week "weekly" list). A file's own freeze date, block count or p is
# never used: the chance test runs here on its weekly values.
# Looks. One formal look per calendar quarter per comparison (strategy id, state, control), made only once the data
# covers the WHOLE quarter, never keyed on the values (a late or renamed week updates that same look); the whole window
# to date is an interim line, exploratory (never a look, never a verdict). SEEN records when each strategy version and
# each of its weeks first appeared here (the run clock). A quarter is prospective only when every week in it starts
# after the version's first record plus the 14-day embargo AND arrived within ARRIVAL_MS after its own end (as it
# happened, not a backfill): a historical replay or a late dump can be rejected, never proven.
RESEARCH = "research"   # logs/training/research/<strategy_id>.json
SEEN = "research_seen.json"   # logs/training: {strategy_id@version: {"first": ms, "weeks": {start ms: first seen ms}}}
ARRIVAL_MS = 7 * 86_400_000   # a week counts only when first seen within this after its own end
PLAUSIBLE_MS = 1_704_067_200_000   # 2024-01-01: a first-seen time before this (or 0, or in the future) is unknown
STATES = ("replay-only", "subset smoke test", "shadow")
SMOKE = "subset smoke test"   # never full-universe evidence: every line exploratory
MAX_BYTES = 64 * 1024 * 1024   # a report larger than this is named and skipped
BLOCK_WEEKS = 4   # the bootstrap resamples 4-week runs: positions carry over between weeks


def _finite(v: Any, name: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{name} is not a finite number")
    return float(v)


def _ms(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"{name} is not a time in ms")
    return v


def _day_ms(s: Any, name: str) -> int:
    try:
        return calendar.timegm(time.strptime(s, "%Y-%m-%d")) * 1000
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a YYYY-MM-DD date") from None


def mbb(x: List[float]) -> Dict[str, Any]:
    """The chance test on one value a week: a circular moving-block bootstrap of the mean with BLOCK_WEEKS-week runs,
    bootstrap.N draws, bootstrap.SEED. p: share of means at or below zero; p_low: share at or above zero."""
    import numpy as np

    v = np.asarray(x, dtype=float)
    n = len(v)
    if not n:
        return {"n": 0, "blocks": 0, "block_days": 7}
    size = min(BLOCK_WEEKS, n)
    starts = np.random.default_rng(bootstrap.SEED).integers(0, n, size=(bootstrap.N, -(-n // size)))
    means = v[((starts[:, :, None] + np.arange(size)) % n).reshape(bootstrap.N, -1)[:, :n]].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    r = lambda f: round(float(f), 4)  # noqa: E731
    return {"n": n, "blocks": n, "block_days": 7, "block_weeks": size, "mean": r(v.mean()), "low": r(low),
            "high": r(high), "p": r((means <= 0).mean()), "p_low": r((means >= 0).mean()), "all_zero": not v.any()}


def _b248(doc: Dict[str, Any]) -> Dict[str, Any]:
    w = doc.get("window") or {}
    owns, controls = [], []
    for name, v in doc["differences"].items():
        weeks = v.get("weekly") if isinstance(v, dict) else None
        if not isinstance(weeks, list) or not all(isinstance(x, dict) for x in weeks):
            raise ValueError(f"differences.{name}.weekly is not a list of weeks")
        ms = [_ms(x.get("start_ms"), f"differences.{name}.weekly.start_ms") for x in weeks]
        mine = [(t, _finite(x.get("candidate_bps"), f"differences.{name}.weekly.candidate_bps")) for t, x in zip(ms, weeks)]
        owns.append(sorted(mine))
        controls.append({"control": name, "weekly": [(t, _finite(x.get("delta_bps"), f"differences.{name}.weekly.delta_bps"))
                                                     for t, x in zip(ms, weeks)]})
    same = all(o == owns[0] for o in owns)   # controls on another budget match other trades: no one no-trade series
    return {"window": [_ms(w.get("from"), "window.from"), _ms(w.get("to"), "window.to")],
            "own": owns[0] if owns and same else None, "own_why": None if same else
            "not comparable: the controls' matched candidate weeks differ (different risk budgets)",
            "controls": controls, "budget": {"cap": doc.get("cap")}}


def _b249(doc: Dict[str, Any]) -> Dict[str, Any]:
    w = doc.get("window") or {}
    rows = doc["weekly"]
    if not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError("weekly has no rows or a row that is not an object")
    ms = [_day_ms(r.get("week"), "weekly.week") for r in rows]
    own = [(t, _finite(r.get("net"), "weekly.net") * 10_000) for t, r in zip(ms, rows)]
    controls = []
    for name, v in doc["control_diffs"].items():
        if name == "no-trade":
            continue   # the baseline: one look, not two
        per = v.get("weekly") if isinstance(v, dict) else None
        if not isinstance(per, list) or len(per) != len(rows):
            controls.append({"control": name, "weekly": None})   # block totals only: interim, never a look
            continue
        vals = [x.get("diff") if isinstance(x, dict) else x for x in per]
        controls.append({"control": name, "weekly": [(t, _finite(d, f"control_diffs.{name}.weekly") * 10_000)
                                                     for t, d in zip(ms, vals)]})
    return {"window": [_day_ms(w.get("from"), "window.from"), _day_ms(w.get("to"), "window.to")], "own": own,
            "controls": controls, "budget": "same replay equity"}


def research_doc(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """(doc, None) for a valid research result, (None, why) for one that is too large, unreadable or malformed."""
    try:
        if Path(path).stat().st_size > MAX_BYTES:
            return None, f"larger than {MAX_BYTES // 2 ** 20} MB"
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, f"unreadable ({type(e).__name__})"
    try:
        if not isinstance(doc, dict):
            raise ValueError("not a JSON object")
        sid = doc.get("strategy_id")
        if not isinstance(sid, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", sid) or Path(path).stem != sid:
            raise ValueError("strategy_id is missing or is not the file's name")
        for k in ("version", "source"):
            if not isinstance(doc.get(k), str) or not doc[k].strip():
                raise ValueError(f"{k} is missing")
        if doc.get("state") not in STATES:
            raise ValueError(f"state is not one of: {', '.join(STATES)}")
        costs = doc.get("costs")
        if not isinstance(costs, dict) or not costs.get("funding"):
            raise ValueError("costs must name the OKX fees, slippage and funding")
        _finite(costs.get("fee_bps"), "costs.fee_bps")
        _finite(costs.get("slip_bps"), "costs.slip_bps")
        if isinstance(doc.get("differences"), dict):
            got = _b248(doc)
        elif isinstance(doc.get("weekly"), list) and isinstance(doc.get("control_diffs"), dict):
            got = _b249(doc)
        else:
            raise ValueError("neither B248's differences nor B249's weekly rows")
        if got["window"][0] >= got["window"][1]:
            raise ValueError("window ends before it starts")
    except ValueError as e:
        return None, str(e)
    run = doc.get("run_id") or hashlib.sha256(json.dumps([doc["version"], doc["state"], got["window"]]).encode()).hexdigest()[:16]
    return {**doc, **got, "run": run}, None


def _plausible(v: Any, now_ms: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and PLAUSIBLE_MS <= v <= now_ms + DAY_MS


def seen(train: Path, now_ms: Optional[int] = None) -> Dict[str, Dict[str, Any]]:
    """The first-seen record; an implausible time (0, before 2024, in the future) is None: unknown, never early."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    out = {}
    for k, v in _json(Path(train) / SEEN).items():
        if isinstance(v, dict):
            weeks = v.get("weeks") if isinstance(v.get("weeks"), dict) else {}
            out[k] = {"first": v["first"] if _plausible(v.get("first"), now) else None,
                      "weeks": {w: s if _plausible(s, now) else None for w, s in weeks.items()}}   # None: unknown
    return out


def _weeks(doc: Dict[str, Any]) -> set:
    return {t for series in [doc["own"] or [], *(c["weekly"] or [] for c in doc["controls"])] for t, _ in series}


def remember(train: Path, now_ms: int) -> None:
    """Record, at the run clock, each strategy version and each of its weeks the first time they appear. An implausible
    version time is stamped now (late); an implausible week time stays unknown, so that week never counts as arrived
    live. Under the ledger's lock, or LedgerBusy."""
    guard = runlock.acquire(Path(train) / "experiments.lock", attempts=300)
    if guard is None:
        raise LedgerBusy("the ledger lock stayed held: the first-seen record waits for the next run")
    try:
        known, now = seen(train, now_ms), int(now_ms)
        got = json.loads(json.dumps(known))
        for path in sorted((Path(train) / RESEARCH).glob("*.json")):
            doc, _ = research_doc(path)
            if doc is not None:
                entry = got.setdefault(f"{doc['strategy_id']}@{doc['version']}", {"first": now, "weeks": {}})
                entry["first"] = entry["first"] or now
                for w in _weeks(doc):
                    entry["weeks"].setdefault(str(w), now)
        if got != known or (Path(train) / SEEN).exists() and _json(Path(train) / SEEN) != known:
            atomic_write(Path(train) / SEEN, json.dumps(got, sort_keys=True))
    finally:
        runlock.release(guard)


def arrived_live(entry: Optional[Dict[str, Any]], weeks: List[int]) -> bool:
    """Every week starts after the version's first record plus the embargo and arrived as it happened."""
    if not entry or not weeks or not isinstance(entry.get("first"), int):
        return False
    first, arrived = entry["first"], entry["weeks"]
    return all(w >= first + EMBARGO_MS and isinstance(arrived.get(str(w)), int)
               and arrived[str(w)] <= w + WEEK_MS + ARRIVAL_MS for w in weeks)


def quarter(ms: int) -> List[int]:
    """[start, end) ms of the UTC calendar quarter holding ms: each full month in it has 4+ weekly values."""
    y, m = time.gmtime(ms / 1000)[:2]
    first = (m - 1) // 3 * 3 + 1
    return [calendar.timegm((y, first, 1, 0, 0, 0)) * 1000,
            calendar.timegm((y + (first == 10), first % 12 + 3 if first != 10 else 1, 1, 0, 0, 0)) * 1000]


def covers(weeks: List[int], block: List[int]) -> bool:
    """The week starts inside the quarter cover it: the first in its first week, the last in its last week, and no gap
    over 7 days (January and March with February missing is not a quarter)."""
    return (bool(weeks) and weeks[0] < block[0] + WEEK_MS and weeks[-1] >= block[1] - WEEK_MS
            and all(b - a <= WEEK_MS for a, b in zip(weeks, weeks[1:])))


def quarter_id(sid: Any, state: Any, control: Any, block: Any) -> str:
    return _digest(["quarter", sid, state, control, block])


def _digest(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def research_rows(doc: Dict[str, Any], frozen: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each comparison (no trade, then each control): one formal line per whole quarter, one interim line for the
    window to date. frozen: this version's first-seen record (seen()), None while it has none."""
    sid, (a, b) = doc["strategy_id"], doc["window"]
    smoke = doc["state"] == SMOKE
    keep = {k: doc.get(k) for k in ("strategy_id", "version", "source", "state", "universe", "costs", "budget",
                                    "trades", "max_drawdown", "weeks", "turnover", "run")}
    keep["window"] = [a, b]
    own = None if doc["own"] is None else sorted((t, round(x, 6)) for t, x in doc["own"])
    out = []
    for control, series in [("no trade", own)] + [(c["control"], c["weekly"]) for c in doc["controls"]]:
        series = None if series is None else sorted((t, round(x, 6)) for t, x in series)

        def one(c, ident, kind, block=None):
            inside = [t for t, _ in series or [] if block and block[0] <= t < block[1]]
            r = line(f"research ({doc['state']})", f"{sid}@{doc['version']}", c, code_hash=doc["version"],
                     freeze_time=(frozen or {}).get("first"), data_window=block or [a, b], cost_column="sim",
                     unit="bps/week",
                     months=months_of([t for t, _ in series], [x for _, x in series], least=4) if series else None,
                     post_freeze=kind == "block" and arrived_live(frozen, inside),
                     compared_to=control, family="research", exploratory=smoke or kind == "interim")
            if kind == "block":   # the months of this block only
                inside = [(t, x) for t, x in series if block[0] <= t < block[1]]
                r["months"] = months_of([t for t, _ in inside], [x for _, x in inside], least=4)
            r["id"] = ident   # what was compared, never the labels it carries
            r["p_low"] = c.get("p_low")
            r["research"] = {**keep, "control": control, "kind": kind, "block": block,
                             **({"weeks": [t for t, _ in series if block[0] <= t < block[1]]} if block else {})}
            return r

        if series is None:   # no per-week values, or not comparable: on record, never a look
            r = one({"n": 0}, _digest(["interim", sid, doc["version"], doc["state"], control, [a, b]]), "interim")
            r["research"]["why"] = doc.get("own_why") if control == "no trade" else "no per-week values"
            out.append(r)
            continue
        out.append(one(mbb([x for _, x in series]), _digest(["interim", sid, doc["version"], doc["state"], control,
                                                              [a, b], series]), "interim"))
        for block in sorted({tuple(quarter(t)) for t, _ in series}):
            block = list(block)
            if not covers([t for t, _ in series if block[0] <= t < block[1]], block):
                continue   # the data does not cover the whole quarter (yet): only in the interim line
            inside = [x for t, x in series if block[0] <= t < block[1]]
            out.append(one(mbb(inside), quarter_id(sid, doc["state"], control, block), "block", block))
    return out


def research(train: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """(ledger lines, problems) for every research result file; a bad file is named and skipped, never fatal. Two
    research strategies that list each other in the same run (same versions, state, window): that comparison once."""
    rows: List[Dict[str, Any]] = []
    problems: List[str] = []
    frozen, pairs = seen(train), set()
    for path in sorted((Path(train) / RESEARCH).glob("*.json")):
        doc, why = research_doc(path)
        if doc is None:
            problems.append(f"{path.name}: {why}")
            continue
        for r in research_rows(doc, frozen.get(f"{doc['strategy_id']}@{doc['version']}")):
            x = r["research"]
            pair = (frozenset((doc["strategy_id"], r["compared_to"])), doc["run"], x["kind"], tuple(x["block"] or ()))
            if pair not in pairs:
                pairs.add(pair)
                rows.append(r)
    return rows, problems


def summary(train: Path, new: List[Dict[str, Any]]) -> Dict[str, Any]:
    old = read(train)
    by_regime = {}
    for row in newest(old):
        family = by_regime.setdefault(row.get("family") or row.get("what") or "unrecorded family", {})
        labels = family.setdefault(row.get("context") or "unrecorded regime", {})
        label_name = row.get("label") or "unrecorded result"
        if label_name == "credible negative":
            label_name, _ = label(row, row.get("q"))
        labels[label_name] = labels.get(label_name, 0) + 1
    return {"by_regime": by_regime, "made": time.strftime("%Y-%m-%d %H:%M"), "lines": len(old), "looks_total": sum(int(r.get("looks", 1))
                                                                                     for r in newest(old)),
            "this_round": [{k: r.get(k) for k in ("what", "candidate_id", "n_trades", "n_blocks", "mean_bps", "range_low_bps",
                                                  "range_high_bps", "look_count", "q", "label", "why", "unit", "context")} for r in new],
            "labels": {k: sum(r.get("label") == k for r in new) for k in LABELS}}


def said(s: Dict[str, Any]) -> str:
    n = s.get("labels") or {}
    return (f"{s.get('looks_total', 0):,} looks so far; this round {n.get('credible positive', 0)} credible positive, "
            f"{n.get('credible negative', 0)} credible negative, {n.get('inconclusive', 0)} inconclusive")


def per_trade(v: Any, unit: Optional[str]) -> str:
    """A ledger mean in its own unit: a paper account's dollars a trade (unit "USD") are never called bps."""
    if v is None:
        return "-"
    return f"{float(v):+.2f} $ per trade" if unit == "USD" else f"{float(v):+.1f} {unit or 'bps'}"


def report(s: Dict[str, Any]) -> str:
    num = lambda v: "-" if v is None else f"{v:+.1f}"  # noqa: E731
    lines = [f"THE EVIDENCE LEDGER (B152), made {s['made']}",
             f"{s['lines']} lines in {LEDGER}, {s['looks_total']:,} looks on the one many-tests list.",
             "Every line is compared with zero. Credible positive needs trades after a freeze, a 7-day range above zero on "
             f"{WEEKS}+ weeks, most months the same sign and q < {Q}; credible negative a 7-day range at or below zero on "
             f"{WEEKS}+ weeks; everything else is inconclusive.", ""]
    for r in s["this_round"]:
        unit = r.get("unit") or "bps"   # the range in the mean's unit
        rng = (f"range {per_trade(r['range_low_bps'], unit)} to {per_trade(r['range_high_bps'], unit)}"
               if r.get("range_low_bps") is not None else "no range")
        lines.append(f"  {r['what']}: {r['candidate_id']}: {r['n_trades']} trades, {per_trade(r['mean_bps'], unit)}, "
                     f"{rng}, {r['n_blocks'] if r.get('n_blocks') is not None else '-'} weeks, "
                     f"{'exploratory' if r.get('look_count') is None else 'look ' + format(r['look_count'], ',')}, "
                     f"q {r['q'] if r['q'] is not None else '-'}: {r['label']} ({r['why']})")
    return "\n".join(lines + ["", "A report and a gate only: nothing here trades. This is not investment advice.", ""])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B152: this round's lines in the evidence ledger (append only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--research", action="store_true", help="B250: only the research result files (between rounds)")
    ap.add_argument("--b392-prospective", action="store_true", help="record the fixed Training research comparisons")
    a = ap.parse_args(argv)
    out = Path(a.root) / "logs" / "training"
    try:
        remember(out, int(time.time() * 1000))   # first-seen times, before any research line is made
        if a.research:   # the round's evidence.json stays the round's own
            rows, problems = research(out)
            new = append(out, rows)
            print(f"Evidence ledger (B250 research): {len(new)} lines written, {len(problems)} problems.", flush=True)
            return 0
        rows = gather(a.root)
        now = int(time.time() * 1000)
        if a.b392_prospective:
            from tools import attribution

            rows.extend(attribution.prospective_research(a.root, now))
        new = append(out, rows, now_ms=now)
    except LedgerBusy as e:   # nothing written: never a success
        print(f"Evidence ledger: not written ({e}); the same lines come again at the next run.", flush=True)
        return 1
    s = summary(out, new)
    atomic_write(out / "evidence.json", json.dumps(s, indent=1))
    atomic_write(out / "evidence.txt", report(s))
    print(f"Evidence ledger (B152): {said(s)}. A report and a gate only.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
