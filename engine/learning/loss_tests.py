"""Test one change at a time on the outcome table and count each test in the ledger.
For entry, exit, model input and skip rules, check that inputs were available at decision time.

A loss cohort: one strategy in one market situation (tools/loss_review.load's six) that lost money under the round's
own exit (the control) in the DISCOVER_DAYS before the outcome table's window, at least COHORT_LEAST losing
decisions. The COHORTS worst by total loss. Each cohort keeps its losing decision ids (coin|strategy|decision_ms, the
outcome table's key) and a hash over all of them.
Each change is tested alone against the static control (the round's exit unchanged, every decision taken), on the
cohort's strategy and situation in the outcome table's window, which starts after the cohort's last decision plus the
14-day embargo (unseen decisions only), after the simulated costs, per decision paired:
  exit   each other exit Live offers (outcomes.TODAY) in place of the control's: its net minus the control's;
  skip   skip the whole group: minus the control's net;
  skip   skip the group's worse third of one decision-time input, the input, side and cut chosen on the cohort's own
         discovery decisions: minus the control's net where skipped.
An input counts only when known at the decision (loss_review.known_at_decision: the table's input columns, never a
forward, outcome or result column); anything else is rejected and listed. Every test is one look in
logs/training/experiments.jsonl (tools/evidence.py), so the many-tests correction counts it, whatever its result.
Its verdict: proven (the ledger's credible positive), rejected (credible negative) or insufficient (too few decisions,
or anything the ledger calls inconclusive, with its why). The window existed before the test, so no line here is
post-freeze: a positive stays insufficient until a frozen change wins its paired Demo look.
A report and the ledger only: no exit, entry, size or risk value changes. No key, no orders, no internet.
Called by tools/loss_review.py's main(); writes logs/training/loss_tests.json.
B235 also tests historical selector margin skips, per opportunity, in the selector report.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import holdout  # noqa: E402
import loss_review as lr  # noqa: E402
import outcomes as ot  # noqa: E402
import train_all_strategies as ta  # noqa: E402

STATUS = "loss_tests.json"   # in logs/training
DISCOVER_DAYS, COHORT_LEAST, COHORTS, TEST_LEAST, MAX_IDS = 90, 30, 3, 100, 5000
DAY_MS = evidence.DAY_MS
WHAT = "loss one-change"
MISSED = "missed winner one-change"


def _sha(ids: List[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:20]


def _store(root: Path, names, spans, strategies=None) -> Dict[str, Dict[tuple, float]]:
    """{variant: {(coin, strategy, decision_ms): net after the simulated costs}}, finished trades only."""
    import math
    out: Dict[str, Dict[tuple, float]] = {n: {} for n in names}
    for coin, name, strategy, ms, _fixed, sim, reason, *_ in ot.rows(root, list(names), strategies, spans=spans):
        if reason not in ot.UNFINISHED and sim is not None and math.isfinite(sim):
            out[name][(coin, strategy, int(ms))] = float(sim)
    return out


def _ids(d: Dict[str, Any], rows) -> List[str]:
    return sorted(f"{d['coin_names'][int(d['coin'][i])]}|{ta.STRATEGIES[int(d['strat'][i])]}|{int(d['ts'][i])}" for i in rows)


def cohorts(d: Dict[str, Any], lo: int, hi: int) -> List[Dict[str, Any]]:
    """The losing groups (strategy x situation) among decisions in [lo, hi), the worst COHORTS by total loss."""
    import numpy as np
    span = (d["ts"] >= lo) & (d["ts"] < hi) & (d["sit"] >= 0)
    found = []
    for s in np.unique(d["strat"][span]):
        for c in np.unique(d["sit"][span]):
            rows = np.flatnonzero(span & (d["strat"] == s) & (d["sit"] == c))
            lose = rows[d["net"][rows] < 0]
            if len(lose) >= COHORT_LEAST and d["net"][rows].mean() < 0:
                ids = _ids(d, lose)
                found.append({"cohort_id": f"b209:{_sha(ids)}", "strategy": ta.STRATEGIES[int(s)],
                              "situation": lr.situation_name(int(c)), "discovery_ms": [int(lo), int(hi)],
                              "decisions": int(len(rows)), "losing": len(ids), "loss_bps": round(float(-d["net"][lose].sum()), 1),
                              "losing_ids_sha": _sha(ids), "losing_ids": ids[:MAX_IDS], "_code": (int(s), int(c))})
    found.sort(key=lambda k: -k["loss_bps"])
    return found[:COHORTS]


def worse_third(d: Dict[str, Any], rows) -> Optional[Dict[str, Any]]:
    """The decision-time input whose worse third (top or bottom) held the most loss among these discovery decisions,
    with its cut fixed here: a choice on the discovery decisions only, tested once on unseen ones."""
    third = best_third(d, rows, -d["net"][rows])
    if third:
        third["skip"] = third.pop("side")
    return third


def best_third(d, rows, gain):
    import numpy as np
    best = None
    best_gain = 0.0
    for col, k in d["at"].items():
        if col in ("strategy", "side") or not lr.known_at_decision(col):
            continue
        x = d["X"][rows, k]
        known = np.isfinite(x)
        if known.sum() < 3 * COHORT_LEAST:
            continue
        lo, hi = np.quantile(x[known], [1 / 3, 2 / 3])
        if lo >= hi:
            continue
        for side, cut, inside in (("top", float(hi), known & (x >= hi)), ("bottom", float(lo), known & (x <= lo))):
            total = float(gain[inside].sum())
            if total > best_gain:
                best_gain = total
                best = {"column": col, "side": side, "cut": cut, "discovery_gain_bps": round(total, 1)}
    return best


def _test(name: str, kind: str, cohort: Dict[str, Any], ts, diff, extra: Dict[str, Any], common: Dict[str, Any],
          *, what=WHAT):
    import numpy as np
    ts, diff = np.asarray(ts, dtype=np.int64), np.asarray(diff, dtype=float)
    chance = bootstrap.chance(ts, diff, drawdown=False, block_days=7) if len(diff) else None
    cut = f" ({extra['cut']!r})" if "cut" in extra else ""
    row = evidence.line(what, f"{cohort['cohort_id']} {kind}: {name}{cut}", chance,
                        months=evidence.months_of(ts, diff), context=cohort["situation"], **common)
    return {"change": name, "kind": kind, "n": int(len(diff)), "mean_bps": row["mean_bps"],
            "range_bps": [row["range_low_bps"], row["range_high_bps"]], "p": row["p"], "ledger_id": row["id"], **extra}, row


def verdict(t: Dict[str, Any], label: str, why: str) -> Dict[str, Any]:
    if t["n"] < TEST_LEAST:
        return {**t, "label": label, "verdict": "insufficient", "why": f"{t['n']} of {TEST_LEAST} unseen decisions"}
    if "entered" in t and t["entered"] < TEST_LEAST:
        return {**t, "label": label, "verdict": "insufficient",
                "why": f"{t['entered']} of {TEST_LEAST} unseen decisions would enter"}
    return {**t, "label": label, "why": why,
            "verdict": {"credible positive": "proven", "credible negative": "rejected"}.get(label, "insufficient")}


def missed_winners(d, skipped, spans, control, digest, code):
    """One entry change on matured selector margin skips, with the control exit and simulated costs held fixed.

    Earlier skipped winners propose a rule. The same later opportunities, including losers, test taking the group
    or one decision-time filter against the recorded skip (zero). This is an opportunity-level historical look.
    """
    import numpy as np
    out = {"incumbent_kept": True, "control": control, "cohorts": [], "verdict": "insufficient",
           "scope": "historical selector margin skips, per opportunity"}
    if len(spans) < 4:
        return {**out, "said": "insufficient: need discovery history and three forward windows"}, []
    test_spans = spans[-3:]
    end = test_spans[0][0] - evidence.EMBARGO_MS
    start = end - DISCOVER_DAYS * DAY_MS
    ts, closed, net = d["ts"], d["closed_ms"], d["net"]
    usable = skipped & (closed > ts) & np.isfinite(net) & (d["sit"] >= 0)
    old = usable & (ts >= start) & (closed < end)
    fresh = usable & (closed < test_spans[-1][1])
    fresh &= np.logical_or.reduce([(ts >= lo) & (ts < hi) for lo, hi in test_spans])
    found = []
    for s, sit in set(zip(d["strat"][old].tolist(), d["sit"][old].tolist())):
        group = (d["strat"] == s) & (d["sit"] == sit)
        earlier = np.flatnonzero(old & group)
        winners = earlier[net[earlier] > 0]
        if len(winners) >= COHORT_LEAST and net[earlier].mean() > 0:
            found.append((float(net[winners].sum()), s, sit, earlier, winners))
    common = dict(data_window=test_spans, cost_column="sim", manifest_id=digest, code_hash=code,
                  compared_to=f"selector margin skip (zero); challenger uses unchanged {control} exit")
    lines = []
    for _, s, sit, earlier, winners in sorted(found, key=lambda group: (-group[0], group[1], group[2]))[:COHORTS]:
        ids = _ids(d, winners)
        rows = np.flatnonzero(fresh & (d["strat"] == s) & (d["sit"] == sit))
        c = {"cohort_id": f"b234:{_sha(ids)}", "strategy": ta.STRATEGIES[s], "situation": lr.situation_name(sit),
             "discovery_ms": [int(start), int(end)], "decisions": len(earlier), "winning": len(ids),
             "winning_ids": ids[:MAX_IDS], "unseen_decisions": len(rows)}
        mine = [_test("take the group", "entry", c, ts[rows], net[rows], {"entered": len(rows)}, common, what=MISSED)]
        third = best_third(d, earlier, net[earlier])
        if third:
            side = third.pop("side")
            x = d["X"][rows, d["at"][third["column"]]]
            take = np.isfinite(x) & ((x >= third["cut"]) if side == "top" else (x <= third["cut"]))
            mine.append(_test(f"take when {third['column']} is in its {side} third", "entry", c, ts[rows],
                              np.where(take, net[rows], 0), {**third, "take": side, "entered": int(take.sum())},
                              common, what=MISSED))
        c["tests"] = [t for t, _ in mine]
        lines.extend(r for _, r in mine)
        out["cohorts"].append(c)
    if not lines:
        out["said"] = "insufficient: no missed-winner cohort with matured outcomes before the forward windows"
    return out, lines


def summarize(out, ledger, group_name):
    qs, last = evidence.bh(ledger), {r.get("id"): r for r in ledger}
    for c in out["cohorts"]:
        c["tests"] = [verdict({**t, "look_count": (last.get(t["ledger_id"]) or {}).get("look_count"),
                               "q": qs.get(t["ledger_id"])},
                              *evidence.label(last.get(t["ledger_id"]) or {}, qs.get(t["ledger_id"]))) for t in c["tests"]]
    tests = [t for c in out["cohorts"] for t in c["tests"]]
    n = {v: sum(t["verdict"] == v for t in tests) for v in ("proven", "rejected", "insufficient")}
    out.update(counts=n, said=f"{len(tests)} one-change tests on {len(out['cohorts'])} {group_name} cohorts: "
                              f"{n['proven']} proven, {n['rejected']} rejected, {n['insufficient']} insufficient")
    if "verdict" in out:
        out["verdict"] = "proven" if n["proven"] else "insufficient" if n["insufficient"] else "rejected"


def run(root: Path, table: Path, d: Optional[Dict[str, Any]] = None, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """The one-change tests of this round's loss cohorts; their lines go into the ledger. Returns what loss_tests.json
    holds."""
    import numpy as np
    root, table = Path(root), Path(table)
    train = root / "logs" / "training"
    d = lr.load(table) if d is None else d
    control = ta.rule_of(table)
    out: Dict[str, Any] = {"made": time.strftime("%Y-%m-%d %H:%M"), "table": table.name, "control": control,
                           "cohorts": [], "rejected_inputs": sorted(c for c in d["at"] if c not in ("strategy", "side")
                                                                    and not lr.known_at_decision(c))}
    if control not in ot.TODAY:
        return {**out, "said": f"insufficient: the control exit {control} is not in the outcome table"}
    months = evidence._json(train / ot.STATUS).get("window") or []
    spans = [(holdout._ms(m), holdout._ms(holdout._month(holdout._index(m) + 1))) for m in sorted(set(months))]
    if not spans:
        return {**out, "said": "insufficient: the published outcome window is unavailable"}
    base = _store(root, [control], spans)[control]
    if not base:
        return {**out, "said": "insufficient: the outcome table has no finished decision under the control exit yet"}
    # Measure 90 open calendar days before the embargo.
    end = spans[0][0] - evidence.EMBARGO_MS
    start = end - DISCOVER_DAYS * DAY_MS
    found = cohorts(d, start, end)
    if not found:
        return {**out, "said": "no loss cohort before the outcome table's window"}
    others = [v for v in ot.TODAY if v != control]
    alt = _store(root, others, spans, {c["strategy"] for c in found})
    mask = np.zeros(len(d["ts"]), dtype=bool)
    for c in found:
        mask |= (d["strat"] == c["_code"][0]) & (d["sit"] == c["_code"][1])
    late = np.flatnonzero(mask & (d["ts"] >= spans[0][0]))
    where = {(d["coin_names"][int(d["coin"][i])], ta.STRATEGIES[int(d["strat"][i])], int(d["ts"][i])): i for i in late}
    common = dict(data_window=spans, cost_column="sim", manifest_id=evidence.manifest_of(train, table),
                  compared_to=f"control: the {control} exit unchanged, every decision taken")
    lines = []
    for c in found:
        s, sit = c.pop("_code")
        keys = sorted(k for k, i in where.items() if k in base and d["strat"][i] == s and d["sit"][i] == sit)
        ts = [k[2] for k in keys]
        mine = []
        for v in others:   # exit: one other exit, nothing else changed
            got = [(k[2], alt[v][k] - base[k]) for k in keys if k in alt[v]]
            mine.append(_test(v, "exit", c, [g[0] for g in got], [g[1] for g in got], {}, common))
        mine.append(_test("skip the group", "skip", c, ts, [-base[k] for k in keys], {}, common))
        third = worse_third(d, np.flatnonzero((d["ts"] >= c["discovery_ms"][0]) & (d["ts"] < c["discovery_ms"][1])
                                             & (d["strat"] == s) & (d["sit"] == sit)))
        if third:
            x = d["X"][[where[k] for k in keys], d["at"][third["column"]]] if keys else np.zeros(0)
            with np.errstate(invalid="ignore"):
                skip = (x >= third["cut"]) if third["skip"] == "top" else (x <= third["cut"])
            mine.append(_test(f"skip when {third['column']} is in its {third['skip']} third (cut {third['cut']:.6g})",
                              "skip", c, ts, [-base[k] * bool(f) for k, f in zip(keys, skip)], third, common))
        c["unseen_decisions"] = len(keys)
        c["tests"] = [t for t, _ in mine]
        lines += [r for _, r in mine]
        out["cohorts"].append(c)
    evidence.append(train, lines, now_ms)
    summarize(out, evidence.read(train), "loss")
    return out


def write(root: Path, got: Dict[str, Any]) -> None:
    atomic_write(Path(root) / "logs" / "training" / STATUS, json.dumps(got))


# BEGIN B379 LOSS GUIDANCE
import csv
import gzip
import math
import os
import re
import sqlite3
import stat
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

from engine.learning import training_store


_LOSS_WEIGHT = 2.0
_LOSS_MANIFEST = re.compile(r"manifest_[0-9]{8}-[0-9]{4}(?:[0-9]{2})?\.json")
_LOSS_TABLE = re.compile(r"trades_[A-Za-z0-9_-]+_[0-9]{8}-[0-9]{4}(?:_[A-Za-z0-9_-]+)?\.csv\.gz")
_B379_STATE = "b379"
_B379_LIMIT = 12
_B379_COHORT_LIMIT = 12_000
_B379_COIN_LIMIT = 32
_B379_UNIT_LIMIT = 128
_B379_UNIT_BYTES = 64 << 20
_B379_UNIT_ROWS = 250_000
_B379_SIGNAL_BYTES = 256 << 20
_B379_SIGNAL_FILES = 2_048
_B379_OUTCOME_COLUMNS = ("net_sim_bps", *ot.bt.OUTCOME)
_B379_READER = ContextVar("b379_loss_decision_reader", default=None)
_B209_RUN = run
_B379_CAUSAL = frozenset(ta.INPUTS) - set(ta.HIDDEN) - {"side", "strategy", "tfm_15m_bps", "tfm_15m_width_bps"}


def _b379_digest(value, size=64):
    return isinstance(value, str) and len(value) == size and all(c in "0123456789abcdef" for c in value)


def _b379_file(path, limit):
    """Read one bounded, stable local receipt without following a file reparse point."""
    try:
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or before.st_size > limit
                or getattr(before, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            return None, None
        with path.open("rb") as file:
            data = file.read(limit + 1)
        after = path.lstat()
        if (len(data) == before.st_size and stat.S_ISREG(after.st_mode)
                and not (getattr(after, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            return data, before
    except OSError:
        pass
    return None, None


def _b379_object(data):
    try:
        got = json.loads(data) if data is not None else None
        return got if isinstance(got, dict) else {}
    except (ValueError, UnicodeError):
        return {}


_B379_FIELDS = (("state",), ("round_pin",), ("measurement",))   # Restored in full, stages included.


def _b379_status(root):
    """The authoritative checkpoint summary: SQLite once present, else a stable legacy file of any size."""
    path = root / "state" / "auto_train.json"
    files = (path, training_store.database_path(path))
    before = [_b379_stamp(p) for p in files]
    if not any(before):
        return {}
    try:
        status, source = training_store.read_fields(path, _B379_FIELDS)
    except (OSError, ValueError, sqlite3.Error):
        return {}
    if before[files.index(source)] is None or [_b379_stamp(p) for p in files] != before:
        return {}   # A write or migration during the read gives no evidence.
    return status


def _b379_times(windows):
    return (isinstance(windows, list) and bool(windows) and len(windows) <= 16
            and all(isinstance(w, list) and len(w) == 2 and all(type(t) is int for t in w)
                    and 0 < w[0] < w[1]
                    for w in windows)
            and all(left[1] <= right[0] for left, right in zip(windows, windows[1:])))


def _b379_rule(control, cohort, test):
    name = cohort.get("cohort_id")
    strategy, situation = cohort.get("strategy"), cohort.get("situation")
    discovery = cohort.get("discovery_ms")
    if (not isinstance(name, str) or not re.fullmatch(r"b209:[0-9a-f]{20}", name)
            or strategy not in ta.STRATEGIES or situation not in [lr.situation_name(i) for i in range(6)]
            or not _b379_times([discovery])):
        return None
    kind, change = test.get("kind"), test.get("change")
    rule = {"cohort_id": name, "strategy": strategy, "situation": situation, "discovery_ms": discovery,
            "control_exit": control, "kind": kind, "change": change}
    if kind == "exit" and change in ot.TODAY and change != control:
        return {**rule, "candidate_exit": change}
    if kind != "skip":
        return None
    column, side, cut = test.get("column"), test.get("skip"), test.get("cut")
    if column is None and side is None and cut is None and change == "skip the group":
        return rule
    if (isinstance(column, str) and column not in ("side", "strategy") and lr.known_at_decision(column)
            and side in ("top", "bottom") and type(cut) in (float, int) and math.isfinite(cut)
            and change == f"skip when {column} is in its {side} third (cut {cut:.6g})"):
        return {**rule, "column": column, "side": side, "cut": cut}
    return None


def loss_finding_pin(control, cohort, test, validation_windows, discovery_manifest_sha256):
    """B152 freeze identity for one B209 proposal and its predeclared validation windows."""
    rule = _b379_rule(control, cohort, test)
    if rule is None or not _b379_times(validation_windows) or not _b379_digest(discovery_manifest_sha256):
        return None
    body = ["B379/B209 frozen finding v1", rule, validation_windows, discovery_manifest_sha256]
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()[:16]


def _b379_manifest(train, name, table):
    if not isinstance(name, str) or not _LOSS_MANIFEST.fullmatch(name):
        return None
    if not isinstance(table, str) or not _LOSS_TABLE.fullmatch(table):
        return None
    raw, info = _b379_file(train / name, 4 * (1 << 20))
    data = _b379_object(raw)
    tables = data.get("tables")
    bound = tables.get(table) if isinstance(tables, dict) else None
    audit = data.get("audit")
    pins = audit.get("pins") if isinstance(audit, dict) else None
    runtime = pins.get("runtime") if isinstance(pins, dict) else None
    attempt = runtime.get("attempt") if isinstance(runtime, dict) and runtime.get("mode") == "frozen" else None
    if (not isinstance(bound, dict) or not _b379_digest(bound.get("sha256")) or not isinstance(attempt, dict)
            or not any(isinstance(attempt.get(k), str) and attempt[k] for k in ("run_id", "dispatch_id"))
            or type(attempt.get("started_s")) not in (int, float)
            or not 0 < attempt["started_s"] <= info.st_mtime):
        return None
    return {"manifest": name, "manifest_sha256": hashlib.sha256(raw).hexdigest(), "table": table,
            "table_sha256": bound["sha256"], "started_s": attempt["started_s"],
            "attempt_id": attempt.get("run_id"), "dispatch_id": attempt.get("dispatch_id"),
            "round_pin": runtime.get("pin"), "source_s": info.st_mtime}


def _b379_current_source(root, table, now, reader, stamp, status=None):
    """Use the exact B151 manifest named by the ordinary B372 primary-round receipt."""
    train = root / "logs" / "training"
    status = _b379_status(root) if status is None else status
    measured = status.get("measurement") or {}
    if not isinstance(measured, dict) or measured.get("schema") != 1 or status.get("state") != "running":
        return None
    child = measured.get("child") or {}
    if (not isinstance(child, dict) or child.get("bound") is not True
            or any(child.get(k) != measured.get(k) for k in ("run_id", "dispatch_id", "started_s"))):
        return None
    stages = child.get("stages") or {}
    line = stages.get("manifest") or {} if isinstance(stages, dict) else {}
    name = line.get("outcome") if isinstance(line, dict) and line.get("state") == "succeeded" else None
    source = _b379_manifest(train, name, table.name)
    if (source is None or not source["attempt_id"] or not source["round_pin"]
            or source["attempt_id"] != measured.get("run_id") or source["dispatch_id"] != measured.get("dispatch_id")
            or source["started_s"] != measured.get("started_s") or source["round_pin"] != status.get("round_pin")
            or source["source_s"] * 1000 > now or table.absolute().parent != train.absolute()):
        return None
    raw, _ = _b379_file(train / name, 4 << 20)
    if raw is None or hashlib.sha256(raw).hexdigest() != source["manifest_sha256"]:
        return None
    artifacts = _b379_object(raw).get("tables")
    table_stamp = _b379_stamp(table)
    for path, read in ((table, table_stamp), (reader, stamp)):
        bound = artifacts.get(path.name) if isinstance(artifacts, dict) else None
        if (read is None or not isinstance(bound, dict) or bound.get("size") != read[2]
                or not _b379_digest(bound.get("sha256")) or read[3] / 1e9 > source["source_s"]):
            return None
    damage = _b379_object(_b379_file(train / ta.DAMAGE_FILE, 1 << 20)[0]).get(table.name)
    if isinstance(damage, dict) and (damage.get("size"), damage.get("mtime")) == (table_stamp[2], table.stat().st_mtime):
        return None
    return {**source, "reader": reader.name, "reader_sha256": artifacts[reader.name]["sha256"],
            "reader_stamp": list(stamp)}


def _b379_stamp(path):
    try:
        info = path.lstat()
        if stat.S_ISREG(info.st_mode) and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return (*_b379_file_id(info), info.st_ctime_ns)
    except OSError:
        pass
    return None


def _b379_file_id(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _b379_same_reader(reader, stamp, stream):
    return _b379_stamp(reader) == stamp and _b379_file_id(os.fstat(stream.fileno())) == stamp[:4]


def _b379_salvage_csv(path, inputs, error):
    """Resume at B310's whole-member recovery after the ordinary gzip parse failed."""
    print(f"B310: {path.name} is damaged ({type(error).__name__}: {error}); read again without the damaged part",
          flush=True)
    skipped = {"members": 0, "good": 0, "lines": 0, "why": "none"}
    try:
        data = ta._read_csv(csv.reader(ta.whole_members(path, skipped)), inputs, "net_bps", False)
    except gzip.BadGzipFile as damaged_header:
        skipped.update(members="all", why=str(damaged_header))
        data = ta._read_csv(iter([["strategy", "symbol", "decision_ms", "net_bps"]]), inputs, "net_bps", False)
    lost = ("every line (the file is skipped)" if skipped["members"] == "all" else
            f"about {round(skipped['lines'] * skipped['members'] / max(skipped['good'], 1)):,} lines")
    problem = (f"damaged table {path.name}: {skipped['members']} gzip member(s) left out, {lost} lost; "
               f"{len(data['ts'])} trades read ({skipped['why']})")
    print(f"B310: {problem}", flush=True)
    ta.note_damage(path, problem)
    return data


@contextmanager
def _b379_load(table, root=None, *, now_ms=None):
    """Keep the ordinary parser's exact selected reader open for optional gated verification."""
    bound, reason = None, "The ordinary B209 decision reader could not be bound"
    with ExitStack() as opened:
        def read(path, inputs):
            nonlocal bound, reason
            parquet = ta._fresh_parquet(path)
            reader = parquet or path
            stamp = _b379_stamp(reader)
            if stamp is None:
                return ta.read(path, inputs)
            stream = opened.enter_context(reader.open("rb"))
            try:
                same = _b379_same_reader(reader, stamp, stream)
                if parquet is not None:
                    data = ta._read_parquet(stream, inputs, "net_bps")
                else:
                    with gzip.open(stream, "rt", encoding="utf-8", newline="") as file:
                        data = ta._read_csv(csv.reader(file), inputs, "net_bps", False)
                if same and _b379_same_reader(reader, stamp, stream):
                    bound = (reader, stamp, stream)
                else:
                    reason = "The selected B209 decision reader changed around the ordinary read"
                return data
            except ta.DAMAGE as error:
                if parquet is not None:
                    raise
                reason = "The ordinary B209 decision reader used the damaged gzip fallback"
                return _b379_salvage_csv(path, inputs, error)

        now = int(time.time() * 1000) if now_ms is None else now_ms
        pending = _b379_pending(Path(root) / "logs" / "training")[2] if root is not None else None
        columns = _B379_OUTCOME_COLUMNS if pending and pending["windows"][-1][1] + ta.GAP <= now else ()
        d = lr.load(table, reader=read, outcome_columns=columns)
        token = _B379_READER.set((d, bound, reason))
        try:
            yield d
        finally:
            _B379_READER.reset(token)


def _b379_verify_reader(source, bound):
    """Stream just the named, open reader, once at a prospective proof gate."""
    reader, stamp, stream = bound
    try:
        if _b379_same_reader(reader, stamp, stream):
            stream.seek(0)
            sha = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                sha.update(block)
            if _b379_same_reader(reader, stamp, stream) and sha.hexdigest() == source["reader_sha256"]:
                return True, None
            return False, "The selected B209 decision reader SHA-256 or identity differs from B151"
    except (OSError, ValueError):
        pass
    return False, "The selected B209 decision reader changed or could not be verified against B151"


def _b379_json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _b379_cost_code():
    return hashlib.sha256(Path(ot.fs.__file__).read_bytes()).hexdigest()


def _b379_windows(now):
    floor = now + evidence.EMBARGO_MS
    idx = holdout._index(time.strftime("%Y-%m", time.gmtime(floor / 1000)))
    while True:
        start = holdout._ms(holdout._month(idx))
        if start >= floor:
            return [[holdout._ms(holdout._month(i)), holdout._ms(holdout._month(i + 1))]
                    for i in range(idx, idx + 3)]
        idx += 1


def _b379_candidate(legacy, source, train, now, existing):
    cal_bytes, info = _b379_file(ot.fs.where(train), 128 << 10)
    cal = _b379_object(cal_bytes)
    if (not info or not cal or info.st_mtime * 1000 > now
            or not ot.fs.sound(cal)):
        return None, "A dated calibration snapshot is required before freezing a B209 hypothesis"
    try:
        cal_sha = _b379_json_sha(cal)
    except (ValueError, TypeError):
        return None, "The calibration snapshot contains invalid cost inputs"
    windows = _b379_windows(now)
    control = legacy["control"]
    for cohort in legacy.get("cohorts", []):
        for test in cohort["tests"]:
            rule = _b379_rule(control, cohort, test)
            if (not rule or rule["kind"] != "skip" or rule.get("column") not in _B379_CAUSAL
                    or rule["discovery_ms"][1] + ta.GAP > now):
                continue
            scope = [control, rule["strategy"], rule["situation"], rule["column"], rule["side"]]
            if scope in existing:
                continue
            seed = loss_finding_pin(control, cohort, test, windows, source["manifest_sha256"])
            cost_code = _b379_cost_code()
            pin = _b379_json_sha([seed, cal_sha, ot.ENGINE, cost_code])[:16]
            return {"pin": pin, "scope": scope, "freeze_time": now, "windows": windows, "control": control,
                    "manifest_id": source["manifest"], "table": source["table"], "discovery": source,
                    "cohort": {k: cohort[k] for k in ("cohort_id", "strategy", "situation", "discovery_ms")},
                    "test": {k: test[k] for k in ("kind", "change", "column", "skip", "cut")},
                    "calibration": cal, "calibration_sha256": cal_sha, "outcome_engine": ot.ENGINE, "cost_code": cost_code,
                    "calibration_s": info.st_mtime, "state": "pending"}, None
    return None, "No new ordinary B209 discovery predicate matches the approved causal input scope"


def _b379_capture(root, table, d, frozen, source, now):
    """Stage exact B151 reader cells. The previous outcome generation is never evidence here."""
    import numpy as np

    windows, test, cohort = frozen["windows"], frozen["test"], frozen["cohort"]
    mature = windows[-1][1] + ta.GAP
    if now < mature or source["started_s"] * 1000 < mature:
        return None, "The frozen B209 validation window or its outcome maturity buffer is still open"
    if (source["attempt_id"] == frozen["discovery"]["attempt_id"] or source["started_s"] * 1000 <= frozen["freeze_time"]
            or source["table_sha256"] == frozen["discovery"]["table_sha256"] or ta.rule_of(table) != frozen["control"]
            or not ta.whole(table)):
        return None, "A distinct later frozen B151 attempt and complete matching control are required for B209 validation"
    required = (test["column"], "side", "btc_30d_pct", "btc_wild")
    outcomes = d.get("outcome", {})
    if any(c not in d["at"] for c in required) or any(c not in outcomes for c in _B379_OUTCOME_COLUMNS):
        return None, "Required causal inputs or control outcomes are missing from the exact selected B151 reader"
    strategy = ta.STRATEGIES.index(cohort["strategy"])
    sit = next(i for i in range(6) if lr.situation_name(i) == cohort["situation"])
    ts = d["ts"]
    candidates = np.flatnonzero((ts >= windows[0][0]) & (ts < windows[-1][1]) & (d["strat"] == strategy))
    column, side, trend, wild = [d["X"][candidates, d["at"][k]] for k in required]
    contexts = loss_situations(trend, wild, side)
    selected = np.flatnonzero(contexts == sit)
    if not TEST_LEAST <= len(selected) <= _B379_COHORT_LIMIT:
        return None, "The fixed B209 validation window has too few decisions or exceeds the bounded cohort limit"
    if not np.isfinite(column[selected]).all():
        return None, "Some scoped B209 validation decisions lack their frozen predicate input"
    if np.any((contexts < 0) | ~np.isin(side, (-1, 1))):
        return None, "The selected B151 reader cannot classify every strategy decision in the fixed scope"
    rows = []
    for j in selected.tolist():
        i = int(candidates[j])
        coin = d["coin_names"][int(d["coin"][i])]
        values = [float(d["net"][i]), *(float(outcomes[c][i]) for c in _B379_OUTCOME_COLUMNS)]
        if not re.fullmatch(r"[A-Z0-9]{2,24}", coin) or not all(map(math.isfinite, values)):
            return None, "The selected B151 reader is missing an exact finite matched control outcome"
        skip = column[j] >= test["cut"] if test["skip"] == "top" else column[j] <= test["cut"]
        rows.append([coin, int(ts[i]), int(side[j]), bool(skip), float(column[j]), *values])
    if len({(r[0], r[1]) for r in rows}) != len(rows):
        return None, "The selected B151 reader contains duplicate scoped opportunity identities"
    if len({r[0] for r in rows}) > _B379_COIN_LIMIT:
        return None, "The fixed B209 validation scope exceeds the bounded coin limit"
    if not any(r[3] for r in rows):
        return None, "The frozen B209 predicate skipped no opportunities in this fixed window"
    admitted = {(r[0], _b379_month(r[1])) for r in rows}
    identities = []
    for i in candidates.tolist():
        coin, at = d["coin_names"][int(d["coin"][i])], int(ts[i])
        if (coin, _b379_month(at)) in admitted:
            identities.append([coin, at, int(d["X"][i, d["at"]["side"]])])
            if len(identities) > _B379_COHORT_LIMIT:
                return None, "The admitted B209 control scope exceeds the bounded decision limit"
    if len({(r[0], r[1]) for r in identities}) != len(identities):
        return None, "The selected B151 scope contains duplicate control signal identities"
    train = root / "logs" / "training"
    raw, info = _b379_file(ot.fs.where(train), 128 << 10)
    if not info or info.st_mtime > source["source_s"] or not ot.fs.sound(_b379_object(raw)):
        return None, "The later B151 control has no attributable contemporaneous cost calibration"
    return {"source": dict(source, reader_verified=True), "rows": sorted(rows), "signals": sorted(identities),
            "pin": frozen["pin"],
            "cost_sha256": hashlib.sha256(raw).hexdigest()}, None


def _b379_month(at):
    return time.strftime("%Y-%m", time.gmtime(at / 1000))


def _b379_pending(train):
    report = _b379_object(_b379_file(train / STATUS, 4 << 20)[0])
    state = report.get(_B379_STATE)
    records = state.get("findings") if isinstance(state, dict) else []
    if not isinstance(records, list) or len(records) > _B379_LIMIT or not all(map(_b379_keep, records)):
        return report, None, None
    pending = next((r for r in records if r["state"] in ("pending", "staged")), None)
    return report, records, pending


def _b379_outcome_source(root, request, now):
    """Require the ordinary parent to still be inside its current, measured full outcome command."""
    source = request["source"]
    train = root / "logs" / "training"
    table = train / source["table"]
    reader = train / source["reader"]
    if reader not in (table, ta.parquet_of(table)) or not _LOSS_TABLE.fullmatch(table.name):
        return None
    stamp = _b379_stamp(reader)
    status = _b379_status(root)   # One checkpoint for both the source binding and the running stage.
    current = _b379_current_source(root, table, now, reader, stamp, status)
    measurement = status.get("measurement") or {}
    stage = (measurement.get("stages") or {}).get("cow replay") or {}
    if (current is None or any(source.get(k) != v for k, v in current.items())
            or source.get("reader_verified") is not True or stage.get("state") != "running"
            or type(stage.get("started_s")) not in (int, float)
            or not source["started_s"] <= stage["started_s"] <= now / 1000):
        return None
    return stage["started_s"]


def _b379_outcome_checkpoint(root, *, now_ns=None):
    """Called immediately before the existing local B164a command, never on a reused stage."""
    now = time.time_ns() if now_ns is None else now_ns
    train = Path(root) / "logs" / "training"
    _, _, pending = _b379_pending(train)
    request = pending.get("request") if pending and pending["state"] == "pending" else None
    if not request or not _b379_verify_freeze(train, pending):
        return None
    started = _b379_outcome_source(Path(root), request, now // 1_000_000)
    if started is None:
        return None
    return {"request": _b379_json_sha(request), "stage_s": started, "started_ns": now,
            "previous_stamp": _b379_stamp(train / ot.STATUS)}


def _b379_outcome_published(root, token, *, now_ns=None):
    """Pin the local publisher at command return, before any existing desk join."""
    stamp = _b379_stamp(Path(root) / "logs" / "training" / ot.STATUS)
    return {**token, "finished_ns": time.time_ns() if now_ns is None else now_ns, "published_stamp": stamp}


def _b379_signal_scope(data, coin, io):
    """Budget the named archives before the existing key helper reads them."""
    for kind in ("fundingRate", "metrics"):
        folder = ot.xi._folder(data, kind) / coin
        files = sorted(folder.glob(f"{coin}-{kind}-*.zip"))
        official = {p.name for p in files if not p.name.endswith(ot.xi.PROVISIONAL)}
        for path in files:
            if (kind == "fundingRate" and path.name.endswith(ot.xi.PROVISIONAL)
                    and (os.environ.get(ot.bc.DAILY) != "1" or path.name.replace(ot.xi.PROVISIONAL, ".zip") in official)):
                continue
            stamp = _b379_stamp(path)
            if stamp is None:
                raise ValueError("A named B209 signal archive is unavailable")
            io["signal_archives"] += 1
            io["signal_archive_bytes"] += stamp[2]
            if io["signal_archives"] > _B379_SIGNAL_FILES or io["signal_archive_bytes"] > _B379_SIGNAL_BYTES:
                raise ValueError("The fixed B209 validation scope exceeds the bounded signal identity budget")
            yield path, stamp


def _b379_unit_scope(root, frozen, groups, io):
    """Resolve the same exact full-unit keys as outcomes.coin, only for the admitted scope."""
    from collections import defaultdict

    rs = ot.rs
    data = root / "data"
    folder = data / "klines"
    train = root / "logs" / "training"
    control = frozen["control"]
    settings = ot.tm.settings("cow_milker")
    risk = ot.rules()[control]
    recipe = {"analyst": settings["analyst"], "risk": risk}
    base = rs.base_key(recipe, control, ot.COST, ot.FUNDING,
                       f"outcomes-{ot.ENGINE}-{ot.rt.engine()}-{','.join(ot.rt.STRATEGIES)}")
    spans = defaultdict(list)
    for coin, month in groups:
        spans[coin].append(month)
    for coin, months in sorted(spans.items()):
        market = rs.market_files(folder, coin)
        io["coin_identity_reads"] += 1
        files = market["1m"]
        if not files:
            raise ValueError("A named B209 control coin has no current candle identity")
        whole = {time.strftime("%Y-%m", time.gmtime(start / 1000)) for start, _ in files}
        if not set(months) <= whole:
            raise ValueError("A named B209 control month has no current complete candle file")
        input_files = list(_b379_signal_scope(data, coin, io))
        signal = rs.signal_sources(data, coin)
        io["signal_identity_reads"] += 1
        if any(_b379_stamp(path) != stamp for path, stamp in input_files):
            raise ValueError("A named B209 signal archive changed during the identity read")
        begin = max(ot.bc.month_ms(ot.START), files[0][0])
        end = files[-1][0] + ot.bc.MONTH_MS
        stamps = {}
        for year in range(begin, end, ot.tm.YEAR):
            for unit in rs.units(year, min(year + ot.tm.YEAR, end)):
                month, lo, hi = unit
                if month not in months:
                    continue
                inputs = rs.unit_inputs((lo, hi), (unit,), market, signal, stamps=stamps)[unit]
                io["unit_identity_checks"] += 1
                if io["unit_identity_checks"] > _B379_UNIT_LIMIT:
                    raise ValueError("The fixed B209 validation scope exceeds the bounded unit limit")
                key = rs.unit_key(base, "outcomes", (lo, hi), unit, market, None, None, inputs)
                path = ot.unit_path(train / ot.HOME, coin, control, unit, key)
                inputs_sha = hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
                yield coin, month, lo, hi, path, key, inputs_sha


def _b379_measure_outcomes(root, frozen, request, published, now, published_by_ns, io):
    """Read each named full unit once, and compare the actual outcome values before frozen repricing."""
    from collections import defaultdict
    import numpy as np

    train = root / "logs" / "training"
    raw, info = _b379_file(ot.fs.where(train), 128 << 10)
    if not info or hashlib.sha256(raw).hexdigest() != request["cost_sha256"]:
        raise ValueError("The staged B151 control cost calibration changed")
    current_cost = _b379_object(raw)
    if not ot.fs.sound(current_cost) or not ot.fs.sound(frozen["calibration"]):
        raise ValueError("Incomplete cost calibration")
    strategy = frozen["cohort"]["strategy"]
    groups = defaultdict(dict)
    for coin, at, side, skip, value, fixed, sim, *metrics in request["rows"]:
        groups[coin, _b379_month(at)][at] = (side, skip, value, fixed, sim, metrics)
    declared = {(coin, at): side for coin, at, side in request["signals"]}
    windows = {_b379_month(lo) for lo, _ in frozen["windows"]}
    if (published.get("left_out") != [] or not isinstance(published.get("window"), list)
            or not windows <= set(published["window"]) or frozen["control"] not in published.get("variants", [])):
        raise ValueError("The current outcome publication does not cover the full frozen B209 validation window")
    index = ot.unit_index(train, published)
    scope = ot.load_scope(root)
    if index is not None and (not index or scope is None or {coin for coin, _ in groups} - set(scope["ranked"])):
        raise ValueError("the frozen B209 cohort requires outcomes outside the current B341 publication")
    unit_receipts, pairs, visited = [], {}, set()
    for coin, month, lo, hi, path, key, inputs in _b379_unit_scope(root, frozen, groups, io):
        if index is not None and path.relative_to(train).as_posix() not in index:
            raise ValueError("the expected B209 outcome unit key is outside the current B341 publication")
        stamp = _b379_stamp(path)
        # Exact expected full key only. Never read old, partial or alternate units.
        if stamp is None or stamp[3] > published_by_ns:
            raise ValueError("The current B209 control unit key is unavailable or uncommitted")
        if io["unit_bytes"] + stamp[2] > _B379_UNIT_BYTES:
            raise ValueError("The fixed B209 validation scope exceeds the bounded unit byte limit")
        io["unit_reads"] += 1
        io["unit_bytes"] += stamp[2]
        digest = hashlib.sha256()
        for row in ot._unit_rows(path):
            io["unit_rows"] += 1
            if io["unit_rows"] > _B379_UNIT_ROWS:
                raise ValueError("The fixed B209 validation scope exceeds the bounded unit row limit")
            digest.update(json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode() + b"\n")
            name, side, at, fixed, why = row[:5]
            if name != strategy:
                continue
            signal = (coin, at)
            if signal in visited or not lo <= at < hi or declared.get(signal) != side:
                raise ValueError("The current control unit has a duplicate or unmatched signal in the exact B151 scope")
            visited.add(signal)
            expected = groups[coin, month].get(at)
            if expected is None:
                continue
            identity = (coin, strategy, at)
            wanted_side, skip, pred, wanted_fixed, sim, metrics = expected
            size = len(ot.bt.OUTCOME)
            result = row[5:5 + size]
            fill = dict(zip(ot.fs.AT, row[5 + size:]))
            hold = result[ot.bt.OUTCOME.index("hold_min")]
            if (identity in pairs or not lo <= at < hi or side != wanted_side or not why or why in ot.UNFINISHED
                    or not 0 <= hold <= ta.GAP / 60_000 or at + max(1, hold) * 60_000 > now
                    or not holdout.label_before(at, row[-1], now)
                    or not all(map(math.isfinite, [fixed, *result, *fill.values()]))
                    or min(fill["close"], fill["open"]) <= 0):
                raise ValueError("A current B209 outcome is duplicate, incomplete or immature")
            # Match the replay's six-significant-digit cells as represented by its selected reader.
            replay_cells = np.asarray([float(ot.rt._cell(v)) for v in [fixed, *result]], dtype=np.float32)
            if replay_cells.tolist() != [wanted_fixed, *metrics]:
                raise ValueError("The current control unit has different exit outcomes from the exact B151 reader")
            stop = why in ot.rs.STOPS
            observed = ot.fs.costs_of(current_cost, coin, fill, side, fixed, ot.COST, stop=stop)["net_sim_bps"]
            if not math.isfinite(observed) or float(np.float32(float(ot.rt._cell(observed)))) != sim:
                raise ValueError("The current control unit does not reproduce the B151 simulated costs")
            net = ot.fs.costs_of(frozen["calibration"], coin, fill, side, fixed, ot.COST, stop=stop)["net_sim_bps"]
            if not math.isfinite(net):
                raise ValueError("A current control outcome cannot be repriced under the frozen B209 calibration")
            pairs[identity] = [skip, pred, net, why, result, list(fill.values())]
        if _b379_stamp(path) != stamp:
            raise ValueError("A named control outcome unit changed while it was read")
        unit_receipts.append({"path": path.relative_to(train).as_posix(), "key": key, "inputs_sha256": inputs,
                              "rows_sha256": digest.hexdigest(), "stamp": list(stamp)})
    if len(pairs) != len(request["rows"]) or visited != declared.keys():
        raise ValueError("Named current control units do not contain the full frozen B209 opportunity cohort")
    if _b379_file(ot.fs.where(train), 128 << 10)[0] != raw:
        raise ValueError("The staged B151 control cost calibration changed while validating")
    return pairs, unit_receipts


def _b379_look(frozen, source, pairs, generation):
    keys = sorted(pairs)
    rule, recipe = frozen["cohort"], frozen["test"]
    _, line = _test(recipe["change"], recipe["kind"], rule, [k[2] for k in keys],
                    [-pairs[k][2] if pairs[k][0] else 0. for k in keys], recipe, {
        "data_window": frozen["windows"], "manifest_id": source["manifest"], "post_freeze": True,
        "freeze_time": frozen["freeze_time"], "cost_column": "sim", "code_hash": frozen["pin"],
        "compared_to": f"control: the {frozen['control']} exit unchanged, every decision taken",
    })
    line.update(validation_manifest_sha256=source["manifest_sha256"], validation_reader_sha256=source["reader_sha256"],
                paired_opportunities=len(keys), opportunity_sha256=_b379_json_sha(keys),
                costs_sha256=frozen["calibration_sha256"], cost_model_sha256=frozen["cost_code"],
                outcome_status_sha256=generation["status_sha256"], outcome_generation_sha256=_b379_json_sha(generation),
                pairs_sha256=_b379_json_sha([[k, pairs[k]] for k in keys]))
    return line


def _b379_keep(record):
    """Keep immutable hypotheses in the ordinary report across a fresh set of B209 cohorts."""
    return (isinstance(record, dict) and record.get("state") in ("pending", "staged", "recorded", "blocked")
            and _b379_digest(record.get("pin"), 16) and _b379_times(record.get("windows"))
            and isinstance(record.get("test"), dict) and isinstance(record.get("cohort"), dict)
            and isinstance(record.get("scope"), list) and isinstance(record.get("discovery"), dict)
            and type(record.get("freeze_time")) is int and isinstance(record.get("calibration"), dict)
            and _b379_digest(record.get("calibration_sha256")) and isinstance(record.get("control"), str))


def _b379_verify_freeze(train, frozen):
    original = _b379_manifest(train, frozen["manifest_id"], frozen["table"])
    planned = loss_finding_pin(frozen["control"], frozen["cohort"], frozen["test"], frozen["windows"],
                               frozen["discovery"].get("manifest_sha256"))
    try:
        return (original is not None and original["manifest_sha256"] == frozen["discovery"]["manifest_sha256"]
                and frozen["discovery"].get("reader_verified") is True
                and planned is not None and frozen["outcome_engine"] == ot.ENGINE and frozen["cost_code"] == _b379_cost_code()
                and _b379_json_sha(frozen["calibration"]) == frozen["calibration_sha256"]
                and _b379_json_sha([planned, frozen["calibration_sha256"], frozen["outcome_engine"], frozen["cost_code"]])[:16]
                == frozen["pin"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _b379_private_looks(records, cutoff):
    rows = []
    for r in records:
        line = r.get("look")
        proof = r.get("correction")
        if line is None and proof is None:
            continue
        if (not isinstance(line, dict) or not isinstance(line.get("id"), str) or line.get("code_hash") != r["pin"]
                or not isinstance(proof, dict) or type(proof.get("at_ms")) is not int):
            raise ValueError("Invalid retained B379 look")
        if proof["at_ms"] < cutoff:
            rows.append({**line, **{k: proof[k] for k in ("at_ms", "look_count", "q", "q_neg", "label", "why")}})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate retained B379 look")
    return rows


def _b379_correct(line, historical, private, now):
    """Apply B152 to the union for B379 only. Never write to the ordinary ledger."""
    combined = historical + private
    if any(row["id"] == line["id"] for row in combined):
        raise ValueError("B379 look already spent or collides with the ordinary ledger")
    family = combined + [line]
    q = evidence.bh(family)[line["id"]]
    q_neg = evidence.q_negative(family, line["id"], line.get("p_low"))
    label, why = evidence.label(dict(line, q_neg=q_neg), q)
    return {"at_ms": now, "look_count": sum(r.get("looks", 1) for r in evidence.newest(family)),
            "q": q, "q_neg": q_neg, "label": label, "why": why, "ordinary_rows": len(historical),
            "ordinary_sha256": _b379_json_sha(historical), "private_sha256": _b379_json_sha(private)}


def _b379_commit(train, frozen, records):
    """Finalize the unchanged report-local look after a retry, with its original correction cohort."""
    line, source, proof = frozen.get("look"), frozen.get("validation"), frozen.get("correction")
    if (not isinstance(line, dict) or not isinstance(source, dict) or not isinstance(proof, dict)
            or not _b379_verify_freeze(train, frozen) or not _b379_valid_generation(frozen, line)):
        return "blocked", "The staged B209 validation has lost its frozen provenance"
    saved = _b379_manifest(train, source.get("manifest"), source.get("table"))
    if (saved is None or saved["manifest_sha256"] != source.get("manifest_sha256")
            or line.get("validation_manifest_sha256") != saved["manifest_sha256"] or line.get("code_hash") != frozen["pin"]
            or source.get("reader_verified") is not True or line.get("validation_reader_sha256") != source.get("reader_sha256")):
        return "blocked", "The staged B209 validation manifest changed"
    generation = frozen["outcome_generation"]
    if (list(_b379_stamp(train / ot.STATUS) or ()) != generation["status_stamp"]
            or any(list(_b379_stamp(train / u["path"]) or ()) != u["stamp"] for u in generation["units"])):
        return "blocked", "The staged B209 outcome generation or a named unit changed before commit"
    ledger, _ = _b379_ledger(train)
    if ledger is None:
        return "blocked", "The B152 ledger could not be read without dropping records"
    try:
        count, when = proof["ordinary_rows"], proof["at_ms"]
        if type(count) is not int or not 0 <= count <= len(ledger) or type(when) is not int:
            raise ValueError("Invalid B379 snapshot")
        private = _b379_private_looks([r for r in records if r is not frozen], when)
        if (line["id"] in {r["id"] for r in ledger} or proof.get("look_sha256") != _b379_json_sha(line)
                or any(proof.get(k) != v for k, v in _b379_correct(line, ledger[:count], private, when).items())):
            raise ValueError("Changed B379 snapshot")
    except (KeyError, TypeError, ValueError):
        return "blocked", "The staged report-local B152 look or its ordinary correction snapshot changed"
    frozen["test"] = {**frozen["test"], "n": line["n_trades"], "ledger_id": line["id"], "label": proof["label"],
                      "verdict": {"credible positive": "proven", "credible negative": "rejected"}.get(
                          proof["label"], "insufficient")}
    frozen["recorded_ms"] = when
    return "recorded", proof["why"]


def _b379_valid_generation(frozen, row):
    generation, source = frozen.get("outcome_generation"), frozen.get("validation")
    if not isinstance(generation, dict) or not isinstance(source, dict):
        return False
    try:
        units = generation["units"]
        return (isinstance(units, list) and 0 < len(units) <= _B379_UNIT_LIMIT
                and isinstance(generation["status_stamp"], list)
                and all(isinstance(u, dict) and isinstance(u.get("stamp"), list)
                        and _b379_digest(u.get("rows_sha256")) and _b379_digest(u.get("inputs_sha256"))
                        and _b379_digest(u.get("key"), 20) and isinstance(u.get("path"), str)
                        and re.fullmatch(r"outcome_store/[A-Z0-9]{2,24}/[A-Za-z0-9_]+/\d{4}-\d{2}_\d+_[0-9a-f]{20}\.csv\.gz",
                                         u["path"]) and u["path"].endswith(u["key"] + ".csv.gz") for u in units)
                and generation["attempt_id"] == source["attempt_id"]
                and generation["manifest_sha256"] == source["manifest_sha256"]
                and generation["reader_sha256"] == source["reader_sha256"]
                and generation["status_sha256"] == row.get("outcome_status_sha256")
                and generation["paired_opportunities"] == row.get("paired_opportunities")
                and _b379_json_sha(generation) == row.get("outcome_generation_sha256"))
    except (KeyError, TypeError, ValueError):
        return False


def _b379_outcome_finished(root, token, *, now_ms=None):
    """Spend one private B152 look only after the current ordinary full publisher succeeds."""
    root = Path(root)
    train = root / "logs" / "training"
    now = int(time.time() * 1000) if now_ms is None else now_ms
    report, records, pending = _b379_pending(train)
    request = pending.get("request") if pending and pending["state"] == "pending" else None
    if not request or _b379_json_sha(request) != token["request"]:
        return None
    state = report[_B379_STATE]
    io = dict(coin_identity_reads=0, signal_identity_reads=0, signal_archives=0, signal_archive_bytes=0,
              unit_identity_checks=0, unit_reads=0, unit_bytes=0, unit_rows=0)
    try:
        if not _b379_verify_freeze(train, pending) or _b379_outcome_source(root, request, now) != token["stage_s"]:
            raise ValueError("The exact B151 and B372 outcome attempt changed before validation")
        status_path = train / ot.STATUS
        stamp = _b379_stamp(status_path)
        raw, info = _b379_file(status_path, 1 << 20)
        if (stamp is None or stamp == token["previous_stamp"] or info is None or _b379_stamp(status_path) != stamp
                or stamp != token.get("published_stamp")
                or not token["started_ns"] <= info.st_mtime_ns <= token["finished_ns"] < (now + 1) * 1_000_000):
            raise ValueError("Waiting for a new complete outcome publication from this exact B372 command")
        pairs, units = _b379_measure_outcomes(root, pending, request, _b379_object(raw), now, token["finished_ns"], io)
        if (stamp != _b379_stamp(status_path) or _b379_outcome_source(root, request, now) != token["stage_s"]
                or any(_b379_stamp(train / u["path"]) != tuple(u["stamp"]) for u in units)):
            raise ValueError("The current B151 attempt or outcome generation changed during validation")
        source = request["source"]
        generation = {"attempt_id": source["attempt_id"], "manifest_sha256": source["manifest_sha256"],
                      "reader_sha256": source["reader_sha256"], "started_ns": token["started_ns"],
                      "finished_ns": token["finished_ns"],
                      "published_ns": info.st_mtime_ns, "status_sha256": hashlib.sha256(raw).hexdigest(),
                      "status_stamp": list(stamp),
                      "request_sha256": token["request"], "paired_opportunities": len(pairs), "units": units}
        look = _b379_look(pending, source, pairs, generation)
        ledger, _ = _b379_ledger(train)
        recorded = int(time.time() * 1000) if now_ms is None else now
        if ledger is None or any(row["at_ms"] > recorded for row in ledger):
            raise ValueError("The ordinary B152 correction snapshot could not be verified")
        proof = _b379_correct(look, ledger, _b379_private_looks(records, recorded), recorded)
    except (ArithmeticError, KeyError, OSError, TypeError, ValueError, *ta.DAMAGE) as error:
        reason = str(error) if type(error) is ValueError else f"Current B209 outcome evidence unavailable ({type(error).__name__})"
        state.update(state="waiting", reason=reason, outcome_io=io)
        write(root, report)
        return state
    pending.pop("request")
    pending.update(state="staged", validation=source, look=look, outcome_generation=generation,
                   correction=dict(proof, look_sha256=_b379_json_sha(look)))
    state["outcome_io"] = io
    write(root, report)
    pending["state"], pending["reason"] = _b379_commit(train, pending, records)
    state.update(state=pending["state"], reason=pending["reason"])
    write(root, report)
    return state


def run(root: Path, table: Path, d: Optional[Dict[str, Any]] = None, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Ordinary loss-review entry point with additive, report-only B209 preregistration and validation."""
    root, table = Path(root), Path(table)
    train = root / "logs" / "training"
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    report, records, pending = _b379_pending(train)
    observation = _B379_READER.get()
    bound, reason = None, "A named B372/B151 frozen manifest for this attempt's exact consumed table is required"
    if observation is not None and observation[0] is d:
        bound = observation[1]
        if bound is None:
            reason = observation[2]
    else:
        reason = "The ordinary B209 load did not bind the selected decision reader"
    try:
        if bound is not None and not _b379_same_reader(*bound):
            bound = None
            reason = "The selected B209 decision reader changed after the ordinary read"
        source = _b379_current_source(root, table, now, *bound[:2]) if bound else None
    except (OSError, ValueError, TypeError, KeyError):
        source = None
    request = None
    if source and pending and pending["state"] == "pending":
        if _b379_verify_freeze(train, pending):
            request, reason = _b379_capture(root, table, d, pending, source, now)
            if request is None and now - pending["windows"][-1][1] > DISCOVER_DAYS * DAY_MS:
                reason = "The B209 validation window expired without fully attributable mature coverage"
                pending["state"], pending["reason"] = "blocked", reason
        else:
            reason = "The B209 discovery input, cost snapshot or outcome version changed"
            pending["state"], pending["reason"] = "blocked", reason
    legacy = _B209_RUN(root, table, d, now_ms)
    if records is None:
        # A damaged preregistration must not be replaced with a new batch or another look.
        return {**legacy, _B379_STATE: {"schema": 1, "state": "blocked",
                                      "reason": "The stored B209 preregistration cannot be verified",
                                      "findings": (report.get(_B379_STATE) or {}).get("findings")}}
    state = {"schema": 1, "state": "waiting", "reason": reason, "findings": records}
    out = {**legacy, _B379_STATE: state}
    if request is not None:
        verified, reason = _b379_verify_reader(source, bound)
        if verified:
            pending["request"] = request
            reason = "Waiting for the current B372 outcome command to publish exact control outcomes for this B151 reader"
    if pending and pending["state"] == "staged":
        pending["state"], reason = _b379_commit(train, pending, records)
        pending["reason"] = reason
        state["state"] = pending["state"]
    elif source and pending is None:
        if len(records) >= _B379_LIMIT:
            reason = "The bounded B209 preregistration history is full"
        else:
            frozen, reason = _b379_candidate(legacy, source, train, now, [r["scope"] for r in records])
            if frozen is not None:
                verified, reason = _b379_verify_reader(source, bound)
                if verified:
                    frozen["discovery"]["reader_verified"] = True
                    records.append(frozen)
                    reason = "A B209 predicate is frozen for a future, independently attributable validation window"
    state["reason"] = reason
    return out


def _b379_ledger(train, cutoff=None):
    path = train / evidence.LEDGER
    raw, _ = _b379_file(path, 32 * (1 << 20))
    if raw is None:
        return (None if path.is_file() else []), set()
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except (ValueError, UnicodeError):
        return None, set()
    if not all(isinstance(r, dict) and type(r.get("at_ms")) is int and isinstance(r.get("id"), str) for r in rows):
        return None, set()
    if cutoff is not None:
        rows = [r for r in rows if r["at_ms"] < cutoff]
    last, ambiguous = {}, set()
    for r in rows:
        previous = last.get(r["id"])
        if previous is not None and r["at_ms"] <= previous["at_ms"]:
            ambiguous.add(r["id"])
        last[r["id"]] = r
    return rows, ambiguous


def _b379_validation(train, registry, table, rule, cohort, test, row, cutoff):
    recorded, sample, windows = row.get("at_ms"), row.get("n_trades"), row.get("data_window")
    pin = row.get("code_hash")
    frozen = registry.get(pin) if _b379_digest(pin, 16) else None
    if not isinstance(frozen, dict) or frozen.get("refused") or type(frozen.get("freeze_time")) is not int:
        return None
    freeze = frozen["freeze_time"]
    if (row.get("what") != WHAT or row.get("post_freeze") is not True or row.get("cost_column") != "sim"
            or row.get("context") != rule["situation"] or row.get("exam_sat") or row.get("exploratory")
            or row.get("exam_rules") or row.get("looks", 1) != 1 or row.get("p_list") is not None
            or row.get("candidate_id") != f"{rule['cohort_id']} {rule['kind']}: {rule['change']}"
                + (f" ({test['cut']!r})" if "cut" in test else "")
            or row.get("compared_to") != f"control: the {rule['control_exit']} exit unchanged, every decision taken"
            or row.get("freeze_time") != freeze or type(sample) is not int or sample < TEST_LEAST or sample != test.get("n")
            or type(row.get("look_count")) is not int or row["look_count"] < 1
            or type(row.get("p")) not in (int, float) or not 0 <= row["p"] <= 1
            or any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                   for k in ("mean_bps", "range_low_bps", "range_high_bps"))
            or not 0 < row["range_low_bps"] <= row["mean_bps"] <= row["range_high_bps"]
            or row.get("paired_opportunities") != sample or not _b379_digest(row.get("opportunity_sha256"))
            or not _b379_times(windows) or not rule["discovery_ms"][1] + ta.GAP <= freeze
            or not freeze + evidence.EMBARGO_MS <= windows[0][0]
            or not windows[-1][1] + ta.GAP <= recorded < cutoff
            or not windows[-1][1] + ta.GAP + evidence.EMBARGO_MS < cutoff
            or cutoff - recorded > DISCOVER_DAYS * DAY_MS):
        return None
    discovery = _b379_manifest(train, frozen.get("manifest_id"), frozen.get("table"))
    validated = _b379_manifest(train, row.get("manifest_id"), table)
    if discovery is None or validated is None:
        return None
    expected_pin = loss_finding_pin(rule["control_exit"], cohort, test, windows, discovery["manifest_sha256"])
    if "calibration_sha256" in frozen:
        if (not _b379_verify_freeze(train, frozen) or not _b379_valid_generation(frozen, row)
                or row.get("costs_sha256") != frozen["calibration_sha256"]
                or row.get("cost_model_sha256") != frozen["cost_code"]
                or not _b379_digest(row.get("pairs_sha256"))
                or any(row.get(k) != v for k, v in frozen["look"].items())
                or frozen["correction"].get("look_sha256") != _b379_json_sha(frozen["look"])
                or frozen["validation"].get("reader_verified") is not True
                or frozen["validation"].get("reader_sha256") != row.get("validation_reader_sha256")
                or discovery["attempt_id"] == validated["attempt_id"]):
            return None
        expected_pin = _b379_json_sha([expected_pin, frozen["calibration_sha256"], frozen["outcome_engine"],
                                      frozen["cost_code"]])[:16]
    if (discovery["started_s"] * 1000 > freeze
            or validated["started_s"] * 1000 > recorded or validated["started_s"] * 1000 < freeze
            or validated["manifest_sha256"] != row.get("validation_manifest_sha256")
            or expected_pin != pin):
        return None
    return {"ledger_id": row["id"], "finding_pin": pin, "frozen_ms": freeze, "recorded_ms": recorded,
            "paired_opportunities": sample, "opportunity_sha256": row["opportunity_sha256"],
            "validation_windows": windows, "discovery": discovery, "validation": validated}


def loss_guidance(root, *, data_manifest: str, fit_cutoff_ms: int, control_exit: str, strategies, exits, features) -> dict:
    """Read proven B209 guidance for a separate, fit-only research challenger. No validation or fit takes place here."""
    root = Path(root)
    train = root / "logs" / "training"
    raw, info = _b379_file(train / STATUS, 4 * (1 << 20))
    report = _b379_object(raw)
    table = report.get("table")
    source = {"table": table if isinstance(table, str) and _LOSS_TABLE.fullmatch(table) else None,
              "source_s": info.st_mtime if info else None, "sha256": hashlib.sha256(raw).hexdigest() if raw else None}
    out = {"schema": 1, "kind": "loss_guided", "state": "blocked", "reason": "B209 report unavailable or invalid",
           "made_s": time.time(), "source": source, "data_manifest": data_manifest, "fit_cutoff_ms": fit_cutoff_ms,
           "counts": {"tested": None, "validated": 0, "candidates": 0}, "rules": [], "excluded": {}}
    cohorts_ = report.get("cohorts")
    if not isinstance(cohorts_, list) or len(cohorts_) > COHORTS or not all(isinstance(c, dict) and isinstance(c.get("tests"), list)
            and len(c["tests"]) <= len(ot.TODAY) + 2 and all(isinstance(t, dict) for t in c["tests"]) for c in cohorts_):
        return out
    tested = [(c, t) for c in cohorts_ for t in c["tests"]]
    out["counts"]["tested"] = len(tested)
    legacy_claimed = [(c, t, table, False) for c, t in tested if t.get("verdict") == "proven"
                      and type(fit_cutoff_ms) is int and info.st_mtime * 1000 < fit_cutoff_ms]
    produced = report.get(_B379_STATE)
    records = produced.get("findings") if isinstance(produced, dict) else []
    records = records if isinstance(records, list) and len(records) <= _B379_LIMIT and all(map(_b379_keep, records)) else []
    proven = {r["pin"]: r for r in records if r["state"] == "recorded" and r["test"].get("verdict") == "proven"
              and isinstance(r.get("validation"), dict) and isinstance(r.get("look"), dict)
              and isinstance(r.get("correction"), dict)}
    claimed = legacy_claimed + [(r["cohort"], r["test"], r["validation"].get("table"), True)
                               for r in proven.values() if r["control"] == control_exit]
    if not claimed:
        marked = any(t.get("verdict") == "proven" for _, t in tested) or bool(proven)
        if marked:
            return {**out, "reason": "The proven B209 receipt is outside this fit cutoff or control scope"}
        reason = produced.get("reason") if isinstance(produced, dict) else None
        return {**out, "state": "waiting", "reason": reason or "No proven B209 findings are available for targeted training"}
    if (not _b379_digest(data_manifest) or control_exit not in ot.TODAY
            or legacy_claimed and control_exit != report.get("control")
            or type(fit_cutoff_ms) is not int or fit_cutoff_ms <= 0 or not source["table"]):
        return {**out, "reason": "B209 source identity, control exit or fit cutoff does not match"}

    rows, ambiguous = _b379_ledger(train, fit_cutoff_ms)
    if rows is None:
        return {**out, "reason": "B152 validation ledger is unavailable or malformed"}
    old_registry, _ = _b379_file(root / "models" / evidence.FROZEN, 4 * (1 << 20)) if legacy_claimed else (None, None)
    try:
        ordinary = _b379_current_labels(rows)
    except (KeyError, ValueError, TypeError):
        return {**out, "reason": "B152 validation ledger is unavailable or malformed"}
    private = {}, {}, {}, set()
    if proven:
        try:
            local = _b379_private_looks(records, fit_cutoff_ms)
            if {r["id"] for r in local} & {r["id"] for r in rows}:
                raise ValueError("A report-local look collides with the ordinary ledger")
            private = _b379_current_labels(rows + local, private_ids={r["id"] for r in local})
        except (KeyError, ValueError, TypeError):
            pass
    by_scope = {}
    for cohort, test, validated_table, report_local in claimed:
        q, latest, labels, rejected = private if report_local else ordinary
        registry = proven if report_local else _b379_object(old_registry)
        rule = _b379_rule(control_exit, cohort, test)
        key = test.get("ledger_id")
        proof = None
        if (rule and control_exit in exits and rule["strategy"] in strategies
                and rule.get("candidate_exit", control_exit) in exits and ("column" not in rule or rule["column"] in features)
                and isinstance(key, str) and key not in ambiguous and labels.get(key) == "credible positive"
                and latest[key].get("label") == "credible positive" and latest[key].get("code_hash") not in rejected):
            proof = _b379_validation(train, registry, validated_table, rule, cohort, test, latest[key], fit_cutoff_ms)
        if proof:
            by_scope.setdefault((rule["strategy"], rule["situation"]), []).append({**rule, **proof, "q": q[key]})
        else:
            out["excluded"]["unsupported_or_unverified"] = out["excluded"].get("unsupported_or_unverified", 0) + 1
    for matching in by_scope.values():
        if len(matching) == 1:
            out["rules"].append(matching[0])
        else:
            out["excluded"]["ambiguous_scope"] = out["excluded"].get("ambiguous_scope", 0) + len(matching)
    out["counts"]["validated"] = len(out["rules"])
    if not out["rules"]:
        return {**out, "reason": "No B209 finding matches the prior frozen B152 evidence and this fit"}
    parents = {rule["validation"]["manifest_sha256"] for rule in out["rules"]}
    if len(parents) == 1:
        source.update(out["rules"][0]["validation"])
    # This is guidance readiness. The selector records whether a challenger was actually fitted and scored.
    return {**out, "state": "completed", "reason": None, "weight": _LOSS_WEIGHT}


def _b379_current_labels(rows, private_ids=None):
    q = evidence.bh(rows)
    latest = {r["id"]: r for r in evidence.newest(rows)}
    labels = {}
    for key, row in latest.items():
        if row.get("what") == WHAT and (private_ids is None or key in private_ids):
            if private_ids is not None:
                row = dict(row, q_neg=evidence.q_negative(rows, key, row.get("p_low")))
            labels[key] = evidence.label(row, q.get(key))[0]
    return q, latest, labels, {latest[key].get("code_hash") for key in labels if labels[key] == "credible negative"}


def loss_situations(btc_30d_pct, btc_wild, side):
    """B209's six decision-time situations, with missing inputs outside every cohort."""
    import numpy as np

    signed, wild = np.asarray(btc_30d_pct) * np.asarray(side), np.asarray(btc_wild)
    known = np.isfinite(signed) & np.isfinite(wild) & np.isin(side, (-1, 1))
    return np.where(known, np.where(signed > lr.sm.UP, 0, np.where(signed < lr.sm.DOWN, 1, 2)) * 2
                    + (wild >= lr.sm.WILD_AT), -1)


def loss_weights(guidance, *, strategy_names, exit_names, situation_codes, columns, training_mask,
                 opportunity_ids, decision_ms, label_end_ms):
    """Same labels and rows as the unweighted fit, with fixed relative weight on exact, mature matches only."""
    import numpy as np

    fit = np.asarray(training_mask)
    weights = np.ones(fit.shape, dtype=np.float64)
    cutoff = guidance.get("fit_cutoff_ms")
    if (guidance.get("state") != "completed" or not guidance.get("rules") or type(cutoff) is not int
            or fit.ndim != 1 or fit.dtype != bool):
        return weights
    strategy, exit_, context, ids, decided, end = map(np.asarray, (strategy_names, exit_names, situation_codes,
                                                                  opportunity_ids, decision_ms, label_end_ms))
    if (any(x.shape != fit.shape for x in (strategy, exit_, context, ids, decided, end))
            or any(x.dtype.kind not in "iu" for x in (decided, end))
            or ids.dtype.kind not in "iu"):
        return weights
    safe = fit & (ids >= 0) & (decided > 0) & (decided < end) & (end < cutoff - evidence.EMBARGO_MS)
    for rule in guidance["rules"]:
        sit = next(i for i in range(6) if lr.situation_name(i) == rule["situation"])
        scoped = safe & (strategy == rule["strategy"]) & (context == sit)
        baseline = scoped & (exit_ == rule["control_exit"])
        if rule["kind"] == "exit":
            alternative = scoped & (exit_ == rule["candidate_exit"])
            # Each eligible pair must contain exactly one row on each exit at the same decision.
            pairs = np.stack((ids, decided), axis=1)
            left, left_n = np.unique(pairs[baseline], axis=0, return_counts=True)
            right, right_n = np.unique(pairs[alternative], axis=0, return_counts=True)
            left = {tuple(p) for p in left[left_n == 1]}
            right = {tuple(p) for p in right[right_n == 1]}
            common = left & right
            both = np.flatnonzero(baseline | alternative)
            chosen = [i for i in both if tuple(pairs[i]) in common]
            weights[chosen] = _LOSS_WEIGHT
        else:
            if "column" in rule:
                values = np.asarray(columns.get(rule["column"]))
                if values.shape != fit.shape or values.dtype.kind not in "fiu":
                    continue
                baseline &= np.isfinite(values) & (values >= rule["cut"] if rule["side"] == "top" else values <= rule["cut"])
            otherwise = np.flatnonzero(baseline)
            pairs = np.stack((ids[otherwise], decided[otherwise]), axis=1)
            _, reverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
            weights[otherwise[counts[reverse] == 1]] = _LOSS_WEIGHT
    return weights
# END B379 LOSS GUIDANCE
