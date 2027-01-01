"""Build a table of replayed outcomes for alternative exits.

    .venv\\Scripts\\python.exe tools\\outcomes.py [--workers N] [--cow-table]

Every signal of every strategy the round's replay takes (tools/rule_test.py STRATEGIES), with the trade each exit
variant (variants()) makes of it: net after the fixed costs, the candle numbers of its simulated costs (fill_sim.AT, so
the simulated net is worked out at reading time with the round's calibration, as the replay's table does), MFE, MAE,
holding time and exit reason. The row's key is the decision (coin, strategy, decision_ms): the round's table holds its
inputs. Only the exit differs between variants, so each coin-month's candles and signals are read once and only the
exits are replayed per variant (train_entry_model.replay_signal, the round's own replay).
The store (logs/training/outcome_store/<coin>/<variant>/<YYYY-MM>_<from ms>_<key>.csv.gz) keeps one file per coin,
variant and month under a key of the code, the settings, the variant and the month's files (tools/replay_store.py's
unit key): a round replays only what is new or changed. FULL variants cover every month of the history (cow_milker:
the Cow table is made from it); every other variant only the newest MONTHS complete months that
have candles (tools/cow_settings.py's window); a month that leaves the window is deleted.
--cow-table (auto_train passes it when the Cow replay is due) writes logs/training/cow_milker/trades_cow_milker_*.csv.gz
from the round's newest table with its exit columns (net_bps, the simulated costs, MFE, MAE, holding time) swapped for
cow_milker's: row for row what tools/rule_test.py --rule cow_milker writes (tests/test_outcomes.py proves it), without
replaying the inputs again. It replaces the Cow Milker replay; tools/cow_estimate.py, evolve.py, loss_review.py and
attribution.py read it as before.
A report and a store only: it changes no exit, entry, size or risk value. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zlib
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT, SHORT_TABLE  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write, durable_replace  # noqa: E402
import assist  # noqa: E402
import backtest as bt  # noqa: E402
import config as cfg  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import fill_sim as fs  # noqa: E402
import holdout  # noqa: E402
import replay_store as rs  # noqa: E402
import rule_test as rt  # noqa: E402
import train_entry_model as tm  # noqa: E402
from engine.learning import exit_evidence, training_store
from engine.learning.manifest import digest

HOME, STATUS = "outcome_store", "outcomes.json"   # in logs/training
CAPS = (0.003, 0.005, 0.01)       # the first stop at most this far from the entry
TRIGGERS = (30.0, 50.0, 100.0)    # the lock once the best price is this many bps past the costs
KEEPS = (0.50, 0.67)              # the share of the best gain the trail keeps (milk_giveback = 1 - keep)
TODAY = ("auto_bodem", "atr_1u", "atr_15m", "atr_5m", "cow_milker", "cow_milker_tight")   # the exits Live offers
ATR = ("auto_bodem", "atr_1u", "atr_15m", "atr_5m")   # the ATR exits. Cow already grids its lock
SCALES = (1.5, 2.0)               # first stop, and the ATR break-even, this many times today's
# The grid omits the Cow exits used by Demo (the hourly ATR
# exit with a lock and giveback laid over it), which the grid above does not hold; tests/test_b313.py keeps them equal
_COW = {k: cfg.EXIT_RULES["cow_milker"][k] for k in ("milk_cost_bps", "milk_trigger_bps", "milk_lock_bps", "milk_giveback")}
_TIGHT = cfg.EXIT_RULES["cow_milker_tight"]
DEMO_COW = {"Demo cow on atr_1u": dict(_COW),
            "Demo cow tight on atr_1u": {**_COW, "milk_trigger_bps": 5.0, "milk_lock_bps": 3.0, "milk_giveback": 0.35},
            "Demo cow loose on atr_1u": {**_COW, "milk_trigger_bps": 30.0, "milk_lock_bps": 10.0, "milk_giveback": 0.6},
            "Demo cow tight loss on atr_1u": {**{k: _TIGHT[k] for k in _COW}, "first_stop_cap_pct": _TIGHT["first_stop_cap_pct"]}}
FULL = ("cow_milker",)            # every month of the history; every other variant only the window's months
MONTHS = 6                        # the window: the newest complete months
COST, FUNDING = 2 * (5.0 + 2.0), 1.0   # rule_test's defaults: the fixed round trip 2 x (fee + slip), funding per 8 h
UNFINISHED = ("open_at_end", "no_data")   # backtest's exits when the candles end first: not a result
START = "2020-01"                 # rule_test's --binance default: where the round's replay starts
EVIDENCE_SOURCE = "engine/learning/exit_evidence.py"
ENGINE = rs.fingerprint(ROOT, ("tools/outcomes.py", EVIDENCE_SOURCE))[:12]


def _scaled(rule: Dict[str, Any], key: str, scale: float) -> Dict[str, Any]:
    """One copy of an ATR rule with `key` multiplied. The live rule dict is left as it is."""
    return {**rule, key: round(float(rule[key]) * scale, 4)}


def _b241(base: str, scale: float, kind: str) -> Tuple[str, str, Dict[str, Any]]:
    """A wider first stop, or a later move to the entry, on one ATR exit.

    The replay's ATR stop is atr_init_mult times the ATR, and never wider than initial_stop_pct
    (risk.stop_distances). auto also picks the candle size whose stop fits that cap (risk.choose_auto),
    so a wider stop scales the multiple and the cap together. A later break-even is a higher
    atr_breakeven_mult: in ATR mode the replay does not read breakeven_trigger_pct, so a fixed
    +50 or +100 bps wait cannot be expressed."""
    rule = cfg.EXIT_RULES[base]
    over: Dict[str, Any] = {}
    if kind == "stop":
        over["initial_stop_pct"] = round(float(cfg.DEFAULTS["risk"]["initial_stop_pct"]) * scale, 4)
        if "atr_init_mult" in rule:
            over["atr_init_mult"] = round(float(rule["atr_init_mult"]) * scale, 4)
        if rule.get("auto_rules"):
            over["auto_rules"] = [_scaled(r, "atr_init_mult", scale) for r in rule["auto_rules"]]
    else:
        if "atr_breakeven_mult" in rule:
            over["atr_breakeven_mult"] = round(float(rule["atr_breakeven_mult"]) * scale, 4)
        if rule.get("auto_rules"):
            over["auto_rules"] = [_scaled(r, "atr_breakeven_mult", scale) for r in rule["auto_rules"]]
    return (f"{base} {kind} x{scale:g}", base, over)


def variants() -> List[Tuple[str, str, Dict[str, Any]]]:
    """(name, the rule it builds on, the risk keys laid over it): today's exits, then B160's Cow settings grid,
    then B241's wider ATR stops and later ATR break-evens, then B313's Demo Cow exits."""
    out = [(r, r, {}) for r in TODAY]
    out += [(f"cap {cap:.1%} · lock +{trig:g} bps · keep {keep:.0%}", "cow_milker",
             {"first_stop_cap_pct": cap, "milk_trigger_bps": trig, "milk_giveback": round(1 - keep, 2)})
            for cap in CAPS for trig in TRIGGERS for keep in KEEPS]
    out += [_b241(base, scale, kind) for base in ATR for kind in ("stop", "be") for scale in SCALES]
    out += [(name, "atr_1u", dict(over)) for name, over in DEMO_COW.items()]
    return out


def slug(name: str) -> str:
    """A variant's folder name: letters, digits and _ only."""
    return re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_")


def months(now_ms: int, have) -> List[Tuple[int, int]]:
    """The newest MONTHS complete UTC months before now_ms that have 1m candle files (have: their first ms; a month
    without them is skipped until it arrives), newest first."""
    out, m = [], holdout._index(time.strftime("%Y-%m", time.gmtime(now_ms / 1000)))
    while len(out) < MONTHS and m > 2017 * 12:
        m -= 1
        lo, hi = holdout._ms(holdout._month(m)), holdout._ms(holdout._month(m + 1))
        if lo in have:
            out.append((lo, hi))
    return out


def rules() -> Dict[str, Dict[str, Any]]:
    """Every variant's whole risk settings (the round's settings with its exit rule, and the variant's keys over it)."""
    return {name: {**tm.settings(base)["risk"], **over} for name, base, over in variants()}


COLS = ("strategy", "d", "decision_ms", "net_bps", "reason", *bt.OUTCOME, *fs.AT, "label_end_ms")
SKIP_HEADER = "#B392 skipped rows "


class OutcomeRows(list):
    """Trade rows and the invalid replays encountered while producing them."""

    def __init__(self):
        super().__init__()
        self.skipped = Counter()

    def skip(self, reason):
        self.skipped[reason] += 1


class EvidenceRow(list):
    """Keep the original numeric row positions for every existing reader."""

    def __init__(self, values, evidence):
        super().__init__(values)
        self.exit_evidence = evidence


def unit_path(home: Path, sym: str, name: str, unit: tuple, key: str) -> Path:
    return Path(home) / sym / slug(name) / f"{unit[0]}_{unit[1]}_{key}.csv.gz"


def write_unit(path: Path, rows: List[list], replace: bool = True) -> None:
    """Every number as repr, so it reads back as exactly the same float; written whole or not at all. replace: the same
    month under an older key goes (B170b's partials keep it until their new generation is published)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="write-", dir=path.parent) as staged:
        tmp = Path(staged) / (path.name + ".new")
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
                io.TextIOWrapper(gz, encoding="utf-8", newline="\n") as fh:
            if getattr(rows, "skipped", None):
                fh.write(SKIP_HEADER + json.dumps({"reasons": rows.skipped}, sort_keys=True) + "\n")
            for r in rows:
                line = ",".join([r[0], str(int(r[1])), str(int(r[2])), repr(float(r[3])), str(r[4]),
                                 *(repr(float(v)) for v in r[5:-1]), str(r[-1])])
                if detail := getattr(r, "exit_evidence", None):
                    line += "\t" + json.dumps(detail, sort_keys=True, allow_nan=False, separators=(",", ":"))
                fh.write(line + "\n")
        # Verify the schema, cutoff and gzip checksum before publishing or pruning.
        for _ in _unit_rows(tmp):
            pass
        durable_replace(tmp, path)
        if replace:
            month, start, _ = path.name.split("_", 2)
            for old in path.parent.glob(f"{month}_{start}_*.csv.gz"):
                if old != path:
                    old.unlink(missing_ok=True)


def _parse_unit(fh, quality=None) -> Iterator[list]:
    for number, line in enumerate(fh, 1):
        if number == 1 and line.startswith(SKIP_HEADER):
            header = json.loads(line[len(SKIP_HEADER):])
            reasons = header.get("reasons") if isinstance(header, dict) else None
            if (not line.endswith("\n") or not isinstance(reasons, dict) or not reasons
                    or any(not reason or type(count) is not int or count < 1 for reason, count in reasons.items())):
                raise ValueError("bad outcome skip header")
            if quality is not None:
                quality.update(reasons=reasons)
            continue
        raw, suffix, detail = line.rstrip("\n").partition("\t")
        p = raw.split(",")
        if not line.endswith("\n") or len(p) != len(COLS):
            raise ValueError(f"line {number}: expected {len(COLS)} columns, got {len(p)}")
        try:
            decision, end = int(p[2]), int(p[-1])
            if not holdout.label_allowed(decision, end):
                raise ValueError("outcome label ends before its decision")
            row = [p[0], int(p[1]), decision, float(p[3]), p[4], *(float(v) for v in p[5:-1]), end]
            if suffix:
                receipt = json.loads(detail)
                if (not isinstance(receipt, dict) or receipt.get("schema") != exit_evidence.SCHEMA
                        or receipt.get("label_end_ms") != end or receipt.get("exit_variant") not in
                        (exit_evidence.CONTROL, exit_evidence.ALTERNATE)):
                    raise ValueError("invalid versioned target experiment evidence")
                row = EvidenceRow(row, receipt)
            yield row
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc


def _unit_rows(path: Path) -> Iterator[list]:
    with rs.gzip_text(path) as fh:
        yield from _parse_unit(fh)


def read_unit(path: Path) -> List[list]:
    return list(_unit_rows(path))


def _cached_unit(path: Path) -> List[list]:
    try:
        return read_unit(path)
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        logging.getLogger(__name__).warning("Outcome cache miss for %s: %s", path, exc)
        return []


def _unit_ready(path: Path) -> bool:
    return _unit_quality(path) is not None


def _unit_quality(path: Path) -> Optional[dict]:
    try:
        quality = {"reasons": {}}
        with rs.gzip_text(path) as fh:
            quality["rows"] = sum(1 for _ in _parse_unit(fh, quality))
        return quality
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, zlib.error) as error:
        logging.getLogger(__name__).warning("Rebuilding damaged outcome unit %s (%s)", path, type(error).__name__)
        return None


def _add_quality(variants, name, unit):
    variant = variants.setdefault(name, {"decisions": 0, "skipped": 0, "reasons": Counter()})
    skipped = sum(unit["reasons"].values())
    variant["decisions"] += unit["rows"] + skipped
    variant["skipped"] += skipped
    variant["reasons"].update(unit["reasons"])


def _report_skips(done):
    counts, left = {}, {}
    for symbol, coin in done.items():
        variants = coin.get("quality") or {}
        affected = {name: q for name, q in variants.items() if q["skipped"]}
        if not affected:
            continue
        total, skipped = (sum(q[field] for q in variants.values()) for field in ("decisions", "skipped"))
        counts[symbol] = {"decisions": total, "skipped": skipped, "variants": affected}
        problems = []
        for name, q in affected.items():
            if 100 * q["skipped"] > q["decisions"]:
                problems.append(f"{name} skipped {q['skipped']}/{q['decisions']} (>1%)")
        if problems:
            left[symbol] = "Too many bad outcome rows: " + "; ".join(problems)
        print(f"  {symbol} skipped {skipped:,}/{total:,} outcome rows: "
              f"{json.dumps(affected, sort_keys=True)}" + (f". Left out: {left[symbol]}" if problems else ""), flush=True)
    return counts, left


def _current_quality(units):
    variants = {}
    for name, path in units.items():
        unit = _unit_quality(path)
        if unit is None:
            raise ValueError(f"Unreadable {name} outcome unit")
        _add_quality(variants, name, unit)
    return variants


def peak_mb() -> Dict[str, Optional[float]]:
    """This process's peak working set and peak private bytes in MB (Windows: K32GetProcessMemoryInfo); None elsewhere."""
    if os.name != "nt":
        return {"ws": None, "private": None}
    import ctypes
    import ctypes.wintypes as wt

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [(n, ctypes.c_size_t) for n in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wt.DWORD]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return {"ws": None, "private": None}
    return {"ws": round(pmc.PeakWorkingSetSize / 1e6, 1), "private": round(pmc.PeakPagefileUsage / 1e6, 1)}


def _b277_planner_abstained(c1, signal, hours, cutoffs):
    """Disambiguate a missing trade using the native plan at the same closed-hour cutoff."""
    native = bt.b275_strategies
    i, action = signal["i"], signal["action"]
    if type(i) is not int or i not in cutoffs or i + 1 >= len(c1) or action not in (native.LONG, native.SHORT):
        return False
    cutoff = cutoffs[i]
    first = hours[cutoff - 1]["ts"]
    # The native aggregator counts confirmed bars. Also rule out duplicates or
    # a gap within the signal's hour before attributing the result to its plan.
    for offset, bar in enumerate(c1[i - 59:i + 1]):
        if bar["ts"] != first + offset * native.M1 or str(bar.get("confirm", "1")) != "1":
            return False
    successor = c1[i + 1]
    entry = float(successor["o"])
    if (successor["ts"] != first + native.HOUR or str(successor.get("confirm", "1")) != "1"
            or not math.isfinite(entry) or entry <= 0):
        return False
    side = "long" if action == native.LONG else "short"
    return native.plan(signal["strategy"], side, hours[:cutoff]) is None


def replayed(c1, an, sym: str, lo: int, hi: int, risk: Dict[str, Dict[str, Any]], cal, far,
             funding_rows, metrics=None, cmom_rows=()) -> Dict[str, List[list]]:
    """The unit rows of every signal decided in [lo, hi) of these candles, the trade replayed under each variant's risk."""
    got = {n: OutcomeRows() for n in risk}
    c1 = bt.Tape(c1)
    c5 = bt.to_5m(c1)
    src = {"funding": funding_rows, "metrics": metrics, "cmom_rows": cmom_rows}
    funding_rows = src["funding"]
    recipe_ids = {name: digest(recipe) for name, recipe in risk.items()
                  if name in (exit_evidence.CONTROL, exit_evidence.ALTERNATE)}
    funding_source = digest(repr(rs.funding_sig(funding_rows, lo, hi + tm.TAIL))) if recipe_ids else None
    gaps, unconfirmed = [], []
    if recipe_ids:
        gaps = [i for i in range(1, len(c1)) if c1[i]["ts"] != c1[i - 1]["ts"] + tm.M1]
        unconfirmed = [i for i, bar in enumerate(c1) if str(bar.get("confirm", "1")) != "1"]

    def complete(start, stop):
        return (0 <= start < stop <= len(c1)
                and bisect_left(gaps, start + 1) == bisect_left(gaps, stop)
                and bisect_left(unconfirmed, start) == bisect_left(unconfirmed, stop))
    sigs = bt.signals_each(c1, c5, an, tm.AccelConfig(), an.min_score, COST, sym, list(rt.STRATEGIES),
                           {k: [(lo, hi)] for k in rt.STRATEGIES}, src, far)
    costs = fs.Costs(cal, sym, c1)
    native = bt.b275_strategies
    hourly = None
    for strategy in rt.STRATEGIES:
        native_exit = strategy in native.NAMES
        known = (lambda ms: native._known(src, ms)) if native_exit else None
        every = {n: bt.replay_signals(c1, c5, sigs[strategy], r, COST, FUNDING, far) for n, r in risk.items()}
        for k, sg in enumerate(sigs[strategy]):
            i = sg["i"]
            ms = c1[i]["ts"] + tm.M1
            if not lo <= ms < hi:
                continue
            if bt.columns(c1) and (i < assist.HISTORY - 1 or c1[i]["ts"] - c1[i - assist.HISTORY + 1]["ts"] != (assist.HISTORY - 1) * tm.M1):
                continue   # the only ways assist.features gives None for plain candles
            if not bt.columns(c1) and assist.features(c1[max(0, i - assist.HISTORY + 1):i + 1], sg["action"], sg["raw"]) is None:
                continue   # as build_dataset: no features
            if native_exit and hourly is None:
                hourly = native.replay_hours(c1)
            # Native exits use their own rules and share the replay when their time cap is identical.
            detail = {"hourly": hourly, "native_results": {}} if native_exit else {}
            at = None
            abstained = False
            for n, r in risk.items():
                capture = {"capture_plan": complete} if n in recipe_ids and strategy in exit_evidence.STRATEGIES else {}
                result = tm.replay_signal(c1, c5, sg, {"risk": r}, COST, FUNDING, far,
                                          funding_rows, known, incomplete_ok=True, **detail, **capture,
                                          **({"made": made} if (made := every[n][k]) else {}))
                t, paid = (None, None) if result is None else result
                if t is None:
                    if native_exit and sg.get("strategy") == strategy and paid is None:
                        hold = float(r.get("max_hold_minutes", 0) or 0)
                        # As in backtest.replay, nonpositive settings use the native default cap.
                        if math.isfinite(hold) and (hold <= 0 or int(hold) >= 1):
                            if abstained or _b277_planner_abstained(c1, sg, *hourly):
                                abstained = True
                                logging.getLogger(__name__).debug(
                                    "Skipping %s %s %s at %s: native planner abstained", sym, strategy, n, ms)
                                continue
                    reason = "replay returned no trade outside the B277 abstention contract"
                elif tm.complete_outcome(t):
                    end = tm.label_end(t)
                    if not holdout.label_allowed(ms, end):
                        continue
                    if at is None:
                        at = costs.at(i)
                    row = [strategy, 1 if t["side"] == "long" else -1, ms, t["net_bps"],
                           str(t["reason"]), *(t[k] for k in bt.OUTCOME), *(at[k] for k in fs.AT), end]
                    if capture and (proof := t.get("exit_evidence")):
                        settled = t["reason"] not in UNFINISHED
                        flat = FUNDING * (t["exit_ts"] - t["entry_ts"]) / 3_600_000 / 8
                        settlements = (funding_rows or ((),))[0]
                        next_settlement = bisect_right(settlements, t["exit_ts"])
                        witnessed = settlements[next_settlement] if next_settlement < len(settlements) else end
                        row = EvidenceRow(row, {**proof, "schema": exit_evidence.SCHEMA, "recipe_id": recipe_ids[n],
                                               "exit_variant": n, "closed_ms": t["exit_ts"] if settled else None,
                                               "label_end_ms": end, "available_ms": max(end, witnessed) if settled else None,
                                               "gross_bps": t["gross_bps"], "fixed_cost_bps": COST,
                                               "funding": {"source": funding_source, "method": "flat" if paid is None else "file",
                                                           "observed_ms": witnessed, "flat_rate_bps_8h": FUNDING,
                                                           "bps": flat if paid is None else paid}})
                    got[n].append(row)
                    continue
                else:
                    reason = "incomplete trade (invalid side, reason, timestamps or outcome fields)"
                got[n].skip(reason)
                logging.getLogger(__name__).warning("Skipping %s %s %s at %s: %s", sym, strategy, n, ms, reason)
    return got


def partial(f: Path) -> bool:
    """A unit of the running month (append_current) has a key that starts with p."""
    return f.name.removesuffix(".csv.gz").split("_")[2].startswith("p")


def _scope_digest(body) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _coin_names(names):
    return (isinstance(names, list) and all(isinstance(s, str) and re.fullmatch(r"[A-Z0-9]{2,24}", s) for s in names)
            and len(names) == len(set(names)))


def _file_stamp(path):
    stat = path.stat(follow_symlinks=False)
    if path.is_symlink() or not path.is_file() or getattr(stat, "st_file_attributes", 0) & 0x400:
        raise ValueError("the published artifact is not a regular file")
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _exact_file(path):
    pin = _file_stamp(path)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if [opened.st_size, opened.st_mtime_ns, opened.st_ino] != pin:
            raise ValueError("the published artifact was replaced")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        ended = os.fstat(stream.fileno())
    if _file_stamp(path) != pin or ended.st_ctime_ns != opened.st_ctime_ns:
        raise ValueError("the published artifact changed while being verified")
    return [*pin, digest]


def _scope_basis(scope):
    return {k: scope.get(k) for k in ("rank_month", "ranked", "primary_extra", "window", "exits", "table", "table_key",
                                      "table_stamp")}


def scope_rules(scope):
    """The exits this publication works out: those its scope names (a Compass round), else every variant."""
    every = rules()
    return {name: every[name] for name in scope["exits"]} if scope.get("exits") else every


def _table_pin(table):
    st = table.stat()
    key = table.with_name(table.name + ".key").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[0-9a-f]{16}", key):
        raise ValueError("the primary replay key is missing or invalid")
    return key, [st.st_size, st.st_mtime_ns]


def scope_window(folder, ranked, now_ms):
    have = {bc.month_ms(f.name[-11:-4]) for sym in ranked
            for f in (folder / sym / "1m").glob(f"{sym}-1m-????-??.zip") if f.is_file()}
    return sorted(lo for lo, _ in months(now_ms, have))


def _verified_scope(train, report):
    scope = report.get("outcome_scope")
    if not isinstance(scope, dict):
        return None
    ranked, extras, window = (scope.get(name) for name in ("ranked", "primary_extra", "window"))
    table = scope.get("table")
    if (scope.get("schema") != 1 or not _coin_names(ranked) or not 1 <= len(ranked) <= 50
            or not _coin_names(extras) or set(ranked) & set(extras)
            or not isinstance(window, list) or not window or any(type(ms) is not int or ms <= 0 for ms in window)
            or window != sorted(set(window)) or not isinstance(table, str)
            or not re.fullmatch(r"trades_[A-Za-z0-9_-]+\.csv\.gz", table)
            or table != report.get("table") or not isinstance(scope.get("rank_month"), str)
            or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", scope["rank_month"])
            or type(scope.get("round_s")) not in (int, float) or type(scope.get("started_s")) not in (int, float)
            or not isinstance(scope.get("attempt_id"), str)
            or not scope["attempt_id"].endswith(f":{scope['started_s']}")
            or not isinstance(scope.get("origin"), dict)
            or not (scope.get("exits") is None or isinstance(scope["exits"], list) and scope["exits"]
                    and set(scope["exits"]) <= {name for name, _, _ in variants()})
            or _scope_digest({k: v for k, v in scope.items() if k != "id"}) != scope.get("id")):
        return None
    try:
        key, stamp = _table_pin(train / table)
    except (OSError, ValueError):
        return None
    return scope if key == scope.get("table_key") and stamp == scope.get("table_stamp") else None


# What load_scope and resume_publication read; a full display budget can push them out of the summary.
RANKED_FIELDS = (("state",), ("resume", "id"), ("resume", "done"), *(
    ("measurement", key) for key in ("schema", "scope", "started_s", "dispatch_id", "log_id", "resume_id")))
_ATTEMPT = ("run_id", "dispatch_id", "attempt", "log_id", "started_s", "resume_id", "origin")
# The Cow producer also needs its saved reader checkpoint and the child's B151 manifest receipt.
COW_FIELDS = (*RANKED_FIELDS, ("round_pin",), ("resume", "primary_outcome"),
              *(("measurement", key) for key in _ATTEMPT), ("measurement", "child", "bound"),
              ("measurement", "child", "stages"), *(("measurement", "child", key) for key in _ATTEMPT))
ATTEMPT_FIELDS = (("state",), *(("measurement", key) for key in _ATTEMPT))


def _ranked_job(root, fields=RANKED_FIELDS):
    """Distinguish no round from a temporarily unreadable committed round checkpoint."""
    path = Path(root) / "state" / "auto_train.json"
    for attempt in range(3):
        try:
            return training_store.read_fields(path, fields)[0]   # {} only when no checkpoint or legacy file
        except PermissionError:   # Windows can briefly deny a read beside another lane's replace
            if attempt < 2:
                time.sleep(.025)
        except (OSError, ValueError, sqlite3.Error):
            return None
    return None


def load_scope(root, *, publisher=False):
    """The B341 selection for the named, published primary replay; never infer it from rows."""
    root = Path(root)
    train = root / "logs" / "training"
    scope = _verified_scope(train, rs.read_status(train))
    job = _ranked_job(root)
    if job is None:
        return None
    if scope and job.get("state") == "running":
        measurement = job.get("measurement") or {}
        start = measurement.get("started_s")
        dispatch = measurement.get("dispatch_id") or measurement.get("log_id") or "manual"
        if scope["round_s"] != measurement.get("resume_id") or scope["attempt_id"] != f"{dispatch}:{start}":
            return None
    hold = _read(train / STATUS).get("resume_quarantine")
    if hold and (not publisher or not scope or job.get("state") != "running"
                 or (job.get("measurement") or {}).get("scope") != "full"
                 or scope["round_s"] == hold["round_s"]):
        return None
    return scope


def bind_scope(train, ranking, attempt, *, reused=None):
    """Publish a new application of a fresh or exactly applicable persisted ranking."""
    report = rs.read_status(train)
    fields = ("rank_month", "ranked", "primary_extra", "window")
    table = report.get("table")
    body = None
    reason = "The B341 ranking or its matching whole replay table is unavailable."
    if ranking and not ranking["ranked"]:
        reason = "No eligible quote-volume ranking is available for B341 exit outcomes."
    elif ranking and not ranking["window"]:
        reason = "The ranked coins have no eligible complete outcome months."
    if ranking and attempt and isinstance(table, str) and Path(table).name == table:
        if reused is not None and (reused.get("table") != table or any(reused.get(k) != ranking[k] for k in fields[:3])):
            ranking = None
            reason = "The reused primary table has no applicable verified B341 ranking."
        if ranking:
            try:
                key, stamp = _table_pin(train / table)
                if reused is not None and (key != reused.get("table_key") or stamp != reused.get("table_stamp")):
                    raise ValueError("the reused replay table has changed since its ranking was published")
                source = reused if reused is not None else ranking
                origin = reused["origin"] if reused else ranking.get("origin") or attempt.copy()
                body = {"schema": 1, **{k: source[k] for k in (*fields, "exits") if k in source}, **attempt, "origin": origin,
                        "table": table, "table_key": key, "table_stamp": stamp}
                body["id"] = _scope_digest(body)
            except (OSError, ValueError):
                body = None
    report["outcome_scope"] = body
    if attempt:
        report["outcome_scope_attempt"] = attempt
    else:
        report.pop("outcome_scope_attempt", None)
    if not _verified_scope(train, report):
        report.update(outcome_scope=None, outcome_scope_error=reason)
    else:
        report.pop("outcome_scope_error", None)
    atomic_write(train / rs.STATUS, json.dumps(report, indent=1))
    return report["outcome_scope"]


def _scope_missing(folder, scope):
    missing = {}
    listed = bc.listed(folder)
    for sym in scope["ranked"]:
        on, off = listed.get(sym, (0, 10**15))
        have = {f.name[-11:-4] for f in (folder / sym / "1m").glob(f"{sym}-1m-????-??.zip") if f.is_file()}
        months_ = [time.strftime("%Y-%m", time.gmtime(ms / 1000)) for ms in scope["window"]]
        gaps = [m for m in months_ if bc.month_ms(m) < off and _after(m) > on and m not in have]
        if gaps or not have:
            missing[sym] = gaps
    return missing


ANALYST = None   # on a worker PC, which has no settings file: the round's analyst settings (workers/fit_work.py)


def coin(job: tuple, *, history_metrics=None) -> Tuple[str, Dict[str, Any]]:
    """One coin: every unit a variant lacks, read once (candles, signals) and replayed per missing variant. job:
    (klines folder, data folder, coin, window month starts, store folder, {variant: risk})."""
    folder, data, sym, window, home, risk, *ranks = job
    cmom_rows = ranks[0] if ranks else ()
    folder, home = Path(folder), Path(home)
    # the analyst settings the round's replay uses; the exits come from `risk`
    s = {"analyst": ANALYST} if ANALYST is not None else tm.settings("cow_milker")
    an = tm.AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in tm.AnalystConfig.__dataclass_fields__})
    files = rs.market_files(folder, sym)
    whole = {time.strftime("%Y-%m", time.gmtime(start / 1000)) for start, _f in files["1m"]}
    # A daily partial or missing archive is never published as a full unit.
    planned = [(u, names) for lo, hi in tm.year_spans(folder, sym, bc.month_ms(START)) for u in rs.units(lo, hi)
               if u[0] in whole and (names := [n for n in risk if bc.month_ms(u[0]) in window
                                               or history_metrics is None and n in FULL])]
    if history_metrics is None:
        src = rs.signal_sources(Path(data) if data else None, sym,
                                rs.candle_window((planned[0][0][1], planned[-1][0][2])) if planned else (0, 0))
    else:
        src = {"funding": xi.funding(Path(data), sym), "metrics": history_metrics}
    funding_rows, metrics = src.get("funding"), src.get("metrics")
    trade_code = rs.fingerprint()
    engine = f"outcomes-{ENGINE}-{rt.engine()}-{','.join(rt.STRATEGIES)}"
    base = {n: rs.base_key({"analyst": s["analyst"], "risk": r}, n, COST, FUNDING, engine,
                           trade_code=trade_code) for n, r in risk.items()}
    tally, far, kept = {"replayed": 0, "reused": 0, "quality": {}}, None, set()
    stamps = {}
    cal = None
    for u, names in planned:
        signature = rs.unit_inputs(u[1:], (u,), files, src, stamps=stamps)[u]
        keys = {n: rs.unit_key(base[n], "outcomes", (u[1], u[2]), u, files, None, None, signature,
                               cmom_rows=cmom_rows) for n in names}
        kept |= {unit_path(home, sym, n, u, keys[n]) for n in names}
        quality = {n: _unit_quality(unit_path(home, sym, n, u, keys[n])) for n in names}
        todo = [n for n in names if quality[n] is None]
        for n in names:
            if quality[n] is not None:
                _add_quality(tally["quality"], n, quality[n])
        tally["reused"] += len(names) - len(todo)
        if not todo:
            continue
        got: Dict[str, List[list]] = {n: [] for n in todo}
        c1 = bc.load(folder, sym, "1m", *rs.candle_window(u[1:]))
        if len(c1) > bt.WINDOW + 2:   # as the replay: too few candles give no trades
            far = tm.far_levels(folder, sym) if far is None else far
            cal = fs.load(home.parent) if cal is None else cal
            got = replayed(c1, an, sym, u[1], u[2], {n: risk[n] for n in todo}, cal, far,
                           funding_rows, metrics, cmom_rows)
        del c1
        for n in todo:
            write_unit(unit_path(home, sym, n, u, keys[n]), got[n], replace=False)
            rows = got[n]
            _add_quality(tally["quality"], n, {"rows": len(rows), "reasons": getattr(rows, "skipped", {})})
        tally["replayed"] += len(todo)
    tally["units"] = sorted(f.relative_to(home.parent).as_posix() for f in kept)
    m = peak_mb()   # its worker's peak (each coin runs in a worker of its own when workers > 1: B162)
    return sym, {**tally, "peak_ws_mb": m["ws"], "peak_private_mb": m["private"]}


def publish_blocked(train, attempt, reason, *, quarantine=None, skips=None):
    train = Path(train)
    previous = _read(train / STATUS)
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "seconds": 0, "window": [], "left_out": [],
           "replayed": 0, "reused": 0, "scope": None, "phase": "blocked", "scope_error": reason}
    if attempt:
        got["scope_attempt"] = attempt
    if last := last_ranked_cow(train):
        got["last_complete_cow"] = last
    if hold := quarantine or previous.get("resume_quarantine"):
        got["resume_quarantine"] = hold
    if skips:
        got["skipped_rows"], got["left_out_reasons"] = skips
        got["left_out"] = sorted(got["left_out_reasons"])
    atomic_write(train / STATUS, json.dumps(got, indent=1))
    return got


def outcome_ranks(folder, scope):
    if "cmom" not in rt.STRATEGIES:
        return {}
    markets = sorted(set(scope["ranked"] + scope["primary_extra"]))
    return bt.model_entries.cmom_decisions(Path(folder), markets, bc.month_ms(START))


def build(root: Path, workers: int = 1, now_ms: Optional[int] = None, *, scope=None, data_dir=None) -> Dict[str, Any]:
    """Build only the published B341 cohort; retain every other generation on disk."""
    root = Path(root)
    train = root / "logs" / "training"
    data = root / "data" if data_dir is None else Path(data_dir)
    folder = data / "klines"
    bound = load_scope(root, publisher=True)
    if scope is not None and scope != bound:
        raise ValueError("The requested B341 scope is no longer current.")
    scope = bound
    previous = _read(train / STATUS)
    last_cow = _verified_cow(train, previous.get("last_complete_cow"), content=False)
    started = time.time()
    got = {"made": time.strftime("%Y-%m-%d %H:%M"), "seconds": 0, "window": [], "left_out": [],
           "replayed": 0, "reused": 0, "scope": scope, "phase": "blocked"}
    if scope is None:
        report = rs.read_status(train)
        return publish_blocked(train, report.get("outcome_scope_attempt"),
                               report.get("outcome_scope_error") or "No verified B341 exit-outcome scope.")
    try:
        primary = _exact_file(train / scope["table"])
    except FileNotFoundError:
        primary = None   # The partition builder can run alone. Round admission still requires a primary pin.
    coins, window = scope["ranked"], scope["window"]
    missing = _scope_missing(folder, scope)
    risk, home = scope_rules(scope), train / HOME
    ranks = outcome_ranks(folder, scope)
    jobs = {sym: (str(folder), str(data), sym, set(window), str(home), risk, ranks.get(sym, ()))
            for sym in coins if sym not in missing}
    why = {}
    done, failed = rt.replay_all(jobs, workers, train / rt.FAULTS, coin, **({"why": why} if data_dir is not None else {}))
    skipped_rows, left_out_reasons = _report_skips(done)
    # A round (data_dir) keeps such a coin: its bad rows are gone and named, and a choice without a result is left out of the
    # exam for every model alike. Without its units the whole round would stop.
    complete = [sym for sym in coins if sym in done and done[sym].get("units") and (data_dir is not None or sym not in left_out_reasons)]
    left = [sym for sym in coins if sym not in complete]
    peaks = sorted(((v.get("peak_ws_mb") or 0.0, v.get("peak_private_mb") or 0.0) for v in done.values()), reverse=True)
    lanes = peaks[:max(1, workers)]
    memory = {"workers": max(1, workers), "per_worker_peak_ws_mb": max((p[0] for p in peaks), default=None),
              "per_worker_peak_private_mb": max((p[1] for p in peaks), default=None),
              "sum_ws_mb": round(sum(p[0] for p in lanes), 1) if peaks else None,
              "sum_private_mb": round(sum(p[1] for p in lanes), 1) if peaks else None, "main": peak_mb()}
    universe = set(tm.binance_markets(folder, "alle"))
    excluded = sorted(universe - set(coins))
    got.update(seconds=round(time.time() - started), memory=memory, phase="partial" if left else "completed",
               window=[time.strftime("%Y-%m", time.gmtime(lo / 1000)) for lo in window], full=list(FULL),
               variants=list(risk), coins=len(coins), planned=len(coins), completed=len(complete), excluded=excluded,
               coverage_gap={"primary_extra": scope["primary_extra"]}, missing_inputs=list(missing), missing_months=missing,
               left_out=left, replayed=sum(v.get("replayed", 0) for v in done.values()),
               reused=sum(v.get("reused", 0) for v in done.values()),
               deferred=[sym for sym in left if why.get(sym, "").startswith(rt.DEFERRAL)],
               skipped_rows=skipped_rows, left_out_reasons={
                   **{sym: why.get(sym, "The local outcome worker did not complete") for sym in failed}, **left_out_reasons})
    if (load_scope(root, publisher=True) != scope or _read(train / STATUS) != previous
            or (primary is not None and _exact_file(train / scope["table"]) != primary)):
        raise ValueError("The B341 scope changed while building exit outcomes.")
    hold = previous.get("resume_quarantine")
    if hold and left:
        return publish_blocked(train, {k: scope[k] for k in ("attempt_id", "round_s", "started_s")},
                               "WAIT: the superseding ranked outcome publication is incomplete.",
                               skips=(skipped_rows, left_out_reasons) if skipped_rows else None)
    if last_cow is not None:
        got["last_complete_cow"] = last_cow
    if complete:
        exact = sorted({path for sym in complete for path in done[sym]["units"]})
        pins = {name: _exact_file(train / name) for name in exact}
        if hold:
            old = hold.get("publication") or hold["status"]
            original = old.get("scope") or {}
            prior = _catalog(train, old, original) if original else None
            raw_conflict = (scope["table"] == original.get("table")
                            and _exact_file(train / scope["table"])[3] != (hold.get("raw_sha256") or ""))
            overlap_unverified = (bool(got["reused"]) if prior is None else
                                  any(pins[name][3] != prior[name][3] for name in pins.keys() & prior.keys()))
            if raw_conflict or overlap_unverified:
                return publish_blocked(train, {k: scope[k] for k in ("attempt_id", "round_s", "started_s")},
                                       "WAIT: the superseding publication overlaps unverified held outcome inputs.")
        body = json.dumps({"scope_id": scope["id"], "units": exact, "pins": pins}, separators=(",", ":"))
        digest = hashlib.sha256(body.encode()).hexdigest()
        atomic_write(home / f"published-{digest}.json", body)
        got.update(units_sha256=digest, unit_data_sha256=_scope_digest(pins), publication_scope=scope,
                   primary_data_sha256=primary[3] if primary else None, published_s=time.time())
    atomic_write(train / STATUS, json.dumps(got, indent=1))
    return got


# ---------- B170b: the running month between rounds ----------
CURRENT, APPEND, LEDGER = "current_month", "outcome_append.json", "signals.json"   # in logs/training
INTERVALS = ("1m", "4h", "1d")    # the daily candle files the append downloads and reads
GAP = tm.TAIL                     # a replayed trade runs 14 days at most: a decision this long before the data end is matured
NOT_INPUTS = {"klines", "binance", "okx", "bookDepth", "liquidations", "candles", "candles_live", "live_book", "metrics",
              "dashboard_feeds"}


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _day(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ms / 1000))


def _after(month: str) -> int:
    return holdout._ms(holdout._month(holdout._index(month) + 1))


def open_coins(folder: Path, month: str, ranked=None) -> List[str]:
    """The coins with 1m candles that Binance traded in `month` and that have no month file of it yet."""
    lo, hi = bc.month_ms(month), _after(month)
    out = []
    for sym in tm.binance_markets(folder, "alle") if ranked is None else ranked:
        on, off = bc.window(folder, sym)
        if on < hi and off > lo and not (folder / sym / "1m" / f"{sym}-1m-{month}.zip").exists():
            out.append(sym)
    return out


def listed_before(folder: Path, sym: str, month: str, on: int) -> bool:
    """The coin traded before `month` began (the month before it has a 1m month file, or its listing date says so): it
    must have every day of the month from day 1 (a missing first day is a download not whole)."""
    before = holdout._month(holdout._index(month) - 1)
    return (Path(folder) / sym / "1m" / f"{sym}-1m-{before}.zip").exists() or 0 < on <= bc.month_ms(month)


def data_end(folder: Path, sym: str, month: str) -> int:
    """The ms after the last day of `month` whose 1m, 4h and 1d daily files all follow day 1 without a gap (the month's
    first ms: none)."""
    end, hi = bc.month_ms(month), _after(month)
    while end < hi and all((folder / sym / iv / f"{sym}-{iv}-{_day(end)}.zip").exists() for iv in INTERVALS):
        end += rs.DAY
    return end


def code_version() -> str:
    """The code a partial unit and its decision rows come from."""
    return rs.fingerprint(ROOT, (*rs.TRADE_CODE, "tools/rule_test.py", "tools/outcomes.py", "tools/extra_inputs.py",
                                 "tools/news.py", "tools/train_all_strategies.py", EVIDENCE_SOURCE))


def version(root: Path, month: str, scope=None) -> str:
    """The daily candle files, joined source pins and code the scheduler compares between looks."""
    folder = Path(root) / "data" / "klines"
    dirs = (folder.glob("*") if scope is None else (folder / sym for sym in scope["ranked"]))
    files = sorted((f.relative_to(folder).as_posix(), f.stat().st_size)
                   for coin in dirs for iv in INTERVALS for f in (coin / iv).glob(f"*-{iv}-{month}-??.zip"))
    from engine.market.input_registry import JOINED_MARKET_FILES
    from engine.market import gold_extension

    data = folder.parent
    market = []
    for name in JOINED_MARKET_FILES:
        path = data / name
        if not path.is_file():
            continue
        if name == gold_extension.GOLD_ARCHIVE:
            with path.open("rb") as file:
                stamp = gold_extension.archive_stamp(file)
        else:
            stamp = rs.input_stamp(path, content=True)
        market.append((name, *stamp))
    inputs = [files, market, code_version()]
    if scope:
        inputs.append(scope["id"])
    return hashlib.sha256(json.dumps(inputs).encode("utf-8")).hexdigest()[:20]


def inputs_version(data: Path) -> str:
    """The decision inputs' source files (every data folder but the candles and the big per-day ones): name, size and
    time. Part of each partial key, so a newer input file joins the rows again."""
    out = [[p.relative_to(data).as_posix(), *stamp] for p, stamp in rt.market_input_pins(data).items()]
    for d in sorted(Path(data).iterdir()) if Path(data).is_dir() else ():
        if d.name == "m2" and d.is_dir():
            for name in (rt.xi.M2_FILES[key] for key in ("ea", "jp", "fx")):
                f = d / name
                if f.is_file():
                    st = f.stat()
                    out.append([f.relative_to(data).as_posix(), st.st_size, st.st_mtime_ns])
        elif d.is_dir() and d.name not in NOT_INPUTS:
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    st = f.stat()
                    out.append([f.relative_to(data).as_posix(), st.st_size, st.st_mtime_ns])
    return hashlib.sha256(json.dumps(out).encode("utf-8")).hexdigest()[:20]


def append_inputs(root: Path, now_ms: int) -> Optional[Dict[str, Any]]:
    """The scheduler's cheap watermark (tools/scheduler.py plans outcomes_append from it): the month of the newest
    data day, the data end and cutoff the clock expects (Binance publishes a day after it ends) and the version on disk.
    None when nothing in that month can have matured yet, when every coin has its month file (the round takes it)."""
    root = Path(root)
    end = int(now_ms) // rs.DAY * rs.DAY   # today 00:00 UTC: the daily files go up to yesterday
    month = time.strftime("%Y-%m", time.gmtime((end - 1) / 1000))
    lo, hi = bc.month_ms(month), _after(month)
    scope = load_scope(root)
    if scope is None or end - GAP <= lo:
        return None
    pending = open_coins(root / "data" / "klines", month, scope["ranked"])
    if not pending:
        return None
    return {"month": month, "data_end_ms": end, "cutoff_ms": end - GAP, "source_version": version(root, month, scope),
            "scope_id": scope["id"], "pending": pending}


def current_coin(job: tuple) -> Tuple[str, Dict[str, Any]]:
    """One coin's running month up to the cutoff, in a process with DAILY=1: its decision rows (rule_test.joined, the
    replay's own path from the start of its period, so the inputs are cell for cell what the round will write) and its
    outcome units for every variant (as coin(): from the month's warm-up), under one key of the cutoff, the data end,
    the candle and funding files, the inputs, the calibration and the code. A key already written is reused, so a run
    that stopped goes on where it was."""
    folder, data, sym, month, end, cutoff, train, rule, risk, inputs, *ranks = job
    cmom_rows = ranks[0] if ranks else ()
    folder, data, train = Path(folder), Path(data), Path(train)
    started, lo = time.time(), bc.month_ms(month)
    files, src = rs.market_files(folder, sym), rs.signal_sources(data, sym)
    funding_rows, metrics = src["funding"], src["metrics"]
    period = next(p for p in tm.year_spans(folder, sym, bc.month_ms(START)) if p[0] <= lo < p[1])
    u = next(x for x in rs.units(*period) if x[0] == month)
    s, cal = tm.settings(rule), fs.load(train)
    key = "p" + hashlib.sha256(json.dumps([
        rs.unit_key(rs.base_key(s, rule, COST, FUNDING, rt.engine()), "current", period, u, files, funding_rows, metrics),
        {n: rs.base_key({"analyst": s["analyst"], "risk": r}, n, COST, FUNDING) for n, r in risk.items()},
        cutoff, end, inputs, json.dumps(cal, sort_keys=True), code_version(), list(rt.STRATEGIES), cmom_rows]).encode("utf-8")).hexdigest()[:19]
    part = train / CURRENT / "parts" / f"{sym}_{key}.csv.gz"
    units = {n: unit_path(train / HOME, sym, n, u, key) for n in risk}
    first = str(units[next(iter(units))])
    listed = [f.relative_to(train).as_posix() for f in units.values()]
    part_name = part.relative_to(train).as_posix()
    paths = [*listed, part_name]
    proof = part.with_name(part.name + ".proof.json")
    pins = _read(proof).get("pins")
    kept = {name for name in paths if _partial_matches(train, [name], {name: pins[name]})} if (
        isinstance(pins, dict) and set(paths) == pins.keys()) else set()
    if len(kept) == len(paths):
        return sym, {"built": 0, "reused": len(units), "part": str(part), "unit": first, "units": listed, "pins": pins,
                     "quality": _current_quality(units)}
    rows: List[list] = []
    c1 = bc.load(folder, sym, "1m", period[0] - tm.WARM, end)
    far = tm.far_levels(folder, sym)
    if len(c1) > bt.WINDOW + 2:   # as the replay: from the period's start, signals only in [month, cutoff)
        src = {**(tm.sources(folder, sym, data) or {}), "cmom_rows": cmom_rows}
        ctx, wild = rt.coin_inputs(data, sym), {}
        for name, trades in rs.chunk_trades(sym, c1, far, src, period, s, list(rt.STRATEGIES), COST, FUNDING, cal,
                                            {k: [(u[1], cutoff)] for k in rt.STRATEGIES}):
            rows += [row for t in trades if (row := rt.joined(sym, name, t, ctx, src, wild, cal, COST)) is not None]
    del c1
    c1 = bc.load(folder, sym, "1m", u[1] - tm.WARM, end)
    got: Dict[str, List[list]] = {n: [] for n in risk}
    if len(c1) > bt.WINDOW + 2:   # as coin(): from the month's warm-up
        an = tm.settings("cow_milker")["analyst"]
        an = tm.AnalystConfig(**{k: v for k, v in an.items() if k in tm.AnalystConfig.__dataclass_fields__})
        got = replayed(c1, an, sym, u[1], cutoff, risk, cal, far, funding_rows, metrics, cmom_rows)
    del c1
    for n, f in units.items():
        if f.relative_to(train).as_posix() not in kept:
            write_unit(f, got[n], replace=False)
    if part_name not in kept:
        part.parent.mkdir(parents=True, exist_ok=True)
        tmp, handles, w = rt._part(part)
        with handles[0], handles[1], handles[2]:
            w.writerows(rows)
        durable_replace(tmp, part)
    observed = _partial_pins(train, paths)
    if any(observed[name] != pins[name] for name in kept):
        raise ValueError("a verified cached partial changed while its coin was being rebuilt")
    pins = observed
    atomic_write(proof, json.dumps({"pins": pins}))   # only a whole, independently proven coin is reusable
    m = peak_mb()
    reused = len(kept.intersection(listed))
    return sym, {"built": len(units) - reused, "reused": reused, "rows": len(rows), "seconds": round(time.time() - started, 1),
                 "peak_ws_mb": m["ws"], "part": str(part), "unit": first, "units": listed, "pins": pins,
                 "quality": _current_quality(units)}


def append_current(root: Path, now_ms: Optional[int] = None, workers: int = 1, download=None) -> Dict[str, Any]:
    """B170b, the scheduler's outcomes_append job (never a session: rule 7). Downloads the running month's daily files
    (download_binance --daily), then per open coin its decision rows and partial outcome units up to the cutoff = the
    data end - 14 days (current_coin), and writes logs/training/current_month/trades_current_<month>.csv.gz (the round's
    table columns) and logs/training/outcome_append.json. Labels are counted once per signal id (coin|strategy|ms,
    current_month/signals.json). The round's own build replaces the partials once the month file is there.
    A generation switches whole: the status is unpublished first (selector_ready false), the new
    units, rows and table are written beside the published ones, then the status is published with the new units list
    and manifest, and only then the old generation is deleted. A coin left out or a download that failed publishes
    nothing and returns failed (the scheduler retries); only a publish moves last_cutoff_ms and source_version (the
    attempt's own version is tried_version). Short of the cutoff the clock expects (a late or 404 day), the run
    publishes what is whole and still returns failed, so the scheduler tries the same job again at the next look.
    A report and a store only: it changes no exit, entry, size or risk value."""
    root = Path(root)
    train, folder, data = root / "logs" / "training", root / "data" / "klines", root / "data"
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    nothing = {"units_built": 0, "units_reused": 0, "labels_added": 0, "cutoff_ms": None, "manifest": ""}
    want, scope = append_inputs(root, now_ms), load_scope(root)
    if want is None or scope is None or want["scope_id"] != scope["id"]:
        return nothing
    table = train / scope["table"]
    planned = want["pending"]
    if not planned:
        return nothing
    started, month = time.time(), want["month"]
    lo = bc.month_ms(month)
    if download is None:
        import download_binance
        download = download_binance.main
    rc = download(["--symbols", ",".join(planned), "--start", month, "--end", month, "--daily",
                   "--interval", ",".join(INTERVALS), "--candles-out", str(folder), "--workers", "3",
                   "--metrics", "--metrics-out", str(xi._folder(data, "metrics")),
                   "--funding", "--funding-out", str(xi._folder(data, "fundingRate"))])
    reach = {}   # per coin the month's days it has, and how far it counts towards the cutoff
    for sym in planned:
        on, off = bc.window(folder, sym)
        have = data_end(folder, sym, month)
        if have > lo or listed_before(folder, sym, month, on):   # a mid-month listing without day 1 waits for its month
            due = min(want["data_end_ms"], -(-off // rs.DAY) * rs.DAY)   # up to the expected end, or its delisting
            reach[sym] = (have, want["data_end_ms"] if have >= due else have)
    coins = [sym for sym in planned if sym in reach and reach[sym][0] > lo]
    missing = [sym for sym in planned if sym not in coins]
    end = min((r for _h, r in reach.values()), default=lo)   # the slowest coin holds the cutoff back: never a gap
    cutoff, old, tried = end - GAP, _read(train / APPEND), version(root, month, scope)
    short = cutoff < want["cutoff_ms"]   # a day the clock expects is not there (late at Binance, a 404): try again
    status = {**old, "made": time.strftime("%Y-%m-%d %H:%M"), "month": month, "month_lo_ms": lo, "data_end_ms": end,
              "scope_id": scope["id"], "planned": len(planned), "completed": 0, "missing_inputs": missing,
              "download_exit": rc, "tried_version": tried,   # source_version moves only with a publish
              "daily_mb": round(sum(f.stat().st_size for iv in INTERVALS
                                    for sym in planned for f in (folder / sym / iv).glob(f"*-{iv}-{month}-??.zip")) / 1e6, 1)}
    if old.get("month") != month or old.get("scope_id") != scope["id"]:
        status.pop("repair_retry", None)
        status.pop("repair_needed", None)
        status.update(selector_ready=False, matured_count=0, manifest="", units=[], last_cutoff_ms=None)
    elif repair := append_repair(train, old):
        status["repair_retry"] = repair
    if rc != 0:   # a day or a funding history is missing: nothing new is published, the scheduler tries again
        atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False, "failed": "download",
                                                 "said": "the download was not whole; tried again later"}, indent=1))
        return {**nothing, "failed": True}
    if cutoff <= lo or missing:
        atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False, "failed": "late days",
                                                 "said": "no day the cutoff needs is there yet; tried again later"}, indent=1))
        return {**nothing, "failed": True}
    if (old.get("month") == month and old.get("scope_id") == scope["id"]
            and old.get("last_cutoff_ms") == cutoff and old.get("selector_ready") and old.get("source_version") == tried
            and _append_verified(train, old)):   # the same verified inputs: nothing to add
        status.pop("repair_needed", None)
        status.pop("repair_retry", None)
        status["table_stamp"] = _file_stamp(train / status["table"])
        atomic_write(train / APPEND, json.dumps({**status, "labels_added": 0, "completed": len(coins)}, indent=1))
        return {**nothing, "cutoff_ms": cutoff, "manifest": old.get("manifest", ""), "failed": short}
    atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False, "said": "a new generation is being built"},
                                            indent=1))   # unpublished before anything beside it is written
    rule = re.match(r"trades_(.+?)_\d{8}-\d{4}", table.name)
    before = os.environ.get(bc.DAILY)
    os.environ[bc.DAILY] = "1"   # this process and its workers read the daily files
    try:
        ranks = outcome_ranks(folder, scope)
        inputs = inputs_version(data)
        jobs = {sym: (str(folder), str(data), sym, month, end, cutoff, str(train), rule.group(1) if rule else "auto_bodem",
                      rules(), inputs, ranks.get(sym, ())) for sym in coins}
        done, left = rt.replay_all(jobs, workers, train / rt.FAULTS, current_coin)
    finally:
        if before is None:
            os.environ.pop(bc.DAILY, None)
        else:
            os.environ[bc.DAILY] = before
    skipped_rows, left_out_reasons = _report_skips(done)
    left = sorted(set(left) | left_out_reasons.keys())
    status.update(skipped_rows=skipped_rows, left_out_reasons=left_out_reasons)
    changed = inputs_version(data) != inputs
    if left or set(done) != set(coins) or load_scope(root) != scope or changed:   # never publish a partial cohort
        atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False,
                                                 "failed": "decision inputs" if changed else "coins", "left_out": left,
                                                 "said": ("not published: decision inputs changed" if changed else
                                                          f"not published: {', '.join(left) or 'no coin'} left out")}, indent=1))
        return {**nothing, "failed": True}
    out = train / CURRENT
    units = sorted(u for sym in coins for u in done[sym]["units"])
    if any(not _partial_matches(train, [*done[sym]["units"], Path(done[sym]["part"]).relative_to(train).as_posix()],
                                done[sym].get("pins")) for sym in coins):
        atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False, "failed": "partial bytes",
                                                 "said": "not published: a partial artifact changed"}, indent=1))
        return {**nothing, "failed": True}
    gen = hashlib.sha256(json.dumps(units).encode("utf-8")).hexdigest()[:12]
    tab = out / f"trades_current_{month}_{gen}.csv.gz"
    tmp = tab.with_name(tab.name + ".new")
    out.mkdir(parents=True, exist_ok=True)
    try:
        with open(tmp, "wb") as fh:
            fh.write(gzip.compress((",".join(rt.COLUMNS) + "\n").encode("utf-8"), mtime=0))
            for sym in coins:
                name = Path(done[sym]["part"]).relative_to(train).as_posix()
                digest = hashlib.sha256()
                with (train / name).open("rb") as part:
                    for block in iter(lambda: part.read(1 << 20), b""):
                        fh.write(block)
                        digest.update(block)
                if digest.hexdigest() != done[sym]["pins"][name]:
                    raise ValueError("a partial decision part changed while being read")
    except (OSError, ValueError):
        tmp.unlink(missing_ok=True)
        atomic_write(train / APPEND, json.dumps({**status, "selector_ready": False, "failed": "partial bytes",
                                                 "said": "not published: a partial decision part changed"}, indent=1))
        return {**nothing, "failed": True}
    durable_replace(tmp, tab)
    ids = {f"{sym}|{r[0]}|{r[2]}" for sym in coins for r in read_unit(Path(done[sym]["unit"])) if r[4] not in UNFINISHED}
    ledger = _read(out / LEDGER)
    seen = set(ledger.get("ids") or []) if ledger.get("month") == month else set()
    table_name = tab.relative_to(train).as_posix()
    pins = {u: digest for sym in coins for u, digest in done[sym]["pins"].items() if u in done[sym]["units"]}
    pins[table_name] = _exact_file(tab)[3]
    manifest = generation(train, units, tab, table_sha=pins[table_name])
    got = {"units_built": sum(v.get("built", 0) for v in done.values()),
           "units_reused": sum(v.get("reused", 0) for v in done.values()), "labels_added": len(ids - seen),
           "cutoff_ms": cutoff, "manifest": manifest}
    atomic_write(out / LEDGER, json.dumps({"month": month, "ids": sorted(seen | ids)}))   # before publishing: never twice
    secs = [v["seconds"] for v in done.values() if "seconds" in v]
    status.pop("publication_scope_id", None)   # this generation originates in this application
    status.pop("repair_needed", None)
    status.pop("repair_retry", None)
    status["table_stamp"] = _file_stamp(tab)
    status.update(got, coins=len(coins), completed=len(coins), left_out=[], matured_count=len(ids), selector_ready=True, failed=None,
                  units=units, table=table_name, artifact_pins=pins, last_cutoff_ms=cutoff, source_version=tried,
                  seconds=round(time.time() - started), seconds_per_coin_max=round(max(secs), 1) if secs else None,
                  peak_ws_mb=max((v.get("peak_ws_mb") or 0 for v in done.values()), default=None),
                  said=f"{len(ids):,} matured outcomes of {month} decided before {_day(cutoff)} ({len(ids - seen):,} new)")
    atomic_write(train / APPEND, json.dumps(status, indent=1))   # the switch: the new generation is published
    return {**got, "failed": short}   # published as far as the days go; short of the expected cutoff: retried


def _partial_pins(train, names):
    return {name: _exact_file(train / name)[3] for name in names}


def _partial_matches(train, names, expected):
    try:
        return isinstance(expected, dict) and set(names) == expected.keys() and _partial_pins(train, names) == expected
    except (OSError, ValueError):
        return False


def generation(train: Path, units: List[str], table: Path, *, table_sha=None) -> str:
    """The existing generation ID. Exact artifact digests additionally gate reuse and reader admission."""
    return hashlib.sha256(json.dumps([sorted(units), table_sha or _exact_file(Path(table))[3]]).encode("utf-8")).hexdigest()[:20]


def _catalog(train, status, scope, *, allow_partial=False):
    published = status.get("publication_scope", scope)
    digest = status.get("units_sha256")
    left = status.get("left_out")
    if (not isinstance(published, dict) or _scope_basis(published) != _scope_basis(scope)
            or published.get("round_s") != scope.get("round_s") or published.get("origin") != scope.get("origin")
            or not _coin_names(left) or not set(left) <= set(scope["ranked"]) or (left and not allow_partial)
            or status.get("phase") != ("partial" if left else "completed")
            or status.get("planned") != len(scope["ranked"]) or status.get("completed") != len(scope["ranked"]) - len(left)
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        return None
    path = train / HOME / f"published-{digest}.json"
    try:
        if path.stat().st_size > 8 * 1024**2:
            return None
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            return None
        body = json.loads(raw)
        units, pins = body["units"], body["pins"]
        if (body["scope_id"] != published.get("id") or not isinstance(units, list) or not isinstance(pins, dict)
                or len(set(units)) != len(units) or set(units) != set(pins)
                or _scope_digest(pins) != status.get("unit_data_sha256")):
            return None
        for name in units:
            if not isinstance(name, str) or not re.fullmatch(
                    rf"{HOME}/[A-Z0-9]+/[A-Za-z0-9_]+/\d{{4}}-\d{{2}}_\d+_[a-f0-9]{{20}}\.csv\.gz", name):
                return None
        return pins if {name.split("/")[1] for name in units} == set(scope["ranked"]) - set(left) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _published_pins(train, status=None):
    """Exact published full-unit pins, or None for an older unscoped store."""
    train = Path(train)
    status = _read(train / STATUS) if status is None else status
    primary = rs.read_status(train)
    if "scope" not in status and "outcome_scope" not in primary:
        return None
    scope = load_scope(train.parent.parent)
    if scope is None or status.get("scope") != scope:
        return {}
    return _catalog(train, status, scope) or {}


def unit_index(train, status=None):
    """Exact published full-unit names. None is an older, unscoped historical store."""
    pins = _published_pins(train, status)
    return None if pins is None else set(pins)


def require_round_publication(root, round_s, *, attempt_id=None) -> Path:
    """Return the pinned primary table only when every required outcome partition is verified."""
    train = Path(root) / "logs" / "training"
    scope, status = load_scope(root), _read(train / STATUS)
    if (not scope or scope["round_s"] != round_s or status.get("scope") != scope
            or (attempt_id is not None and scope["attempt_id"] != attempt_id)):
        raise RuntimeError("The required outcome publication does not belong to this round attempt")
    pins = _catalog(train, status, scope)
    if not pins:
        raise RuntimeError(f"The required outcome publication is unavailable (phase: {status.get('phase', 'missing')})")
    table = train / scope["table"]
    try:
        if _exact_file(table)[3] != status.get("primary_data_sha256"):
            raise ValueError("the primary table differs from the published bytes")
        for name, pin in pins.items():
            if _exact_file(train / name) != pin:
                raise ValueError(f"{name} differs from the published partition")
        if load_scope(root) != scope or _read(train / STATUS) != status:
            raise ValueError("the outcome publication changed during validation")
    except (OSError, ValueError) as error:
        raise RuntimeError(f"The required outcome publication failed validation: {error}") from error
    return table


def checkpoint_publication(root):
    """Seal the native completed publication at the same boundary as the round's done flag."""
    train = Path(root) / "logs" / "training"
    scope, status = load_scope(root), _read(train / STATUS)
    if scope is None or status.get("scope") != scope or not _catalog(train, status, scope):
        return None
    try:
        table = _exact_file(train / scope["table"])
        if status.get("cow_table", {}).get("proof") and not _verified_cow(
                train, status["cow_table"], parent_pin=table, allow_partial=True):
            return None
        app = _read(train / APPEND)
        span = current_span(root, status["window"])
        partial = ({"receipt": app, "pins": {name: _exact_file(train / name) for name in [*app["units"], app["table"]]}}
                   if span and app.get("scope_id") == scope["id"] else None)
    except (OSError, ValueError, KeyError):
        return None
    body = {"status": status, "table": table, "partial": partial}
    return {**body, "id": _scope_digest(body)}


def quarantine_resume(train, attempt, checkpoint, reason):
    """Durably hide the rejected application while retaining its private proof for an exact repair."""
    train = Path(train)
    status = _read(train / STATUS)
    replay = rs.read_status(train)
    previous = status.get("scope") or {}
    source, pin = None, None
    if isinstance(checkpoint, dict) and checkpoint.get("id") == _scope_digest(
            {k: v for k, v in checkpoint.items() if k != "id"}):
        saved = checkpoint.get("status")
        original = (saved or {}).get("scope") or {}
        if original.get("round_s") == previous.get("round_s") and _scope_basis(original) == _scope_basis(previous):
            source, pin = saved, checkpoint.get("table")
    hold = status.get("resume_quarantine") or {
        "round_s": previous.get("round_s", attempt["round_s"]), "status": status,
        "replay_scope": replay.get("outcome_scope"), "publication": source,
        "raw_sha256": pin[3] if isinstance(pin, list) and len(pin) == 4 else None}
    publish_blocked(train, attempt, reason, quarantine=hold)
    replay.update(outcome_scope=None, outcome_scope_attempt=attempt, outcome_scope_error=reason)
    atomic_write(train / rs.STATUS, json.dumps(replay, indent=1))


def resume_quarantined(root):
    return bool(_read(Path(root) / "logs" / "training" / STATUS).get("resume_quarantine"))


def resume_publication(root, checkpoint, attempt, application_ids, journal):
    """Reapply a native completed cohort. Journal both exact applications before touching either public pointer."""
    root = Path(root)
    train = root / "logs" / "training"
    state = _ranked_job(root)
    if state is None:
        return False
    measured, native = state.get("measurement") or {}, state.get("resume") or {}
    start = measured.get("started_s")
    origin = measured.get("dispatch_id") or measured.get("log_id") or "manual"
    done = native.get("done") or {}
    if (state.get("state") != "running" or measured.get("schema") != 1 or measured.get("scope") != "full"
            or measured.get("resume_id") != native.get("id")
            or attempt != {"round_s": native.get("id"), "started_s": start, "attempt_id": f"{origin}:{start}"}
            or done.get("cow replay") is not True or (done.get("learning round") or {}).get("rc") != 0):
        return False
    if not isinstance(checkpoint, dict) or checkpoint.get("id") != _scope_digest({k: v for k, v in checkpoint.items() if k != "id"}):
        return False
    source = checkpoint.get("status")
    if not isinstance(source, dict) or not isinstance(source.get("scope"), dict):
        return False
    original = source["scope"]
    if not isinstance(original.get("id"), str) or original.get("round_s") != attempt["round_s"]:
        return False
    replay, status = rs.read_status(train), _read(train / STATUS)
    held = status.get("resume_quarantine")
    if held and held["round_s"] != attempt["round_s"]:
        return False
    if held:
        status = held["status"]
    accepted = {original["id"], *application_ids}
    pointer = replay.get("outcome_scope")
    if pointer is None and held:
        pointer = held["replay_scope"]
    for scope in (pointer, status.get("scope")):
        if (not _verified_scope(train, {"outcome_scope": scope, "table": replay.get("table")})
                or scope["id"] not in accepted or scope["round_s"] != attempt["round_s"]
                or scope["origin"] != original["origin"] or _scope_basis(scope) != _scope_basis(original)):
            return False
    if {**{k: v for k, v in status.items() if k != "application"}, "scope": original} != source:
        return False
    pins = _catalog(train, source, original)
    if not pins:
        return False
    partial = checkpoint["partial"]
    try:
        if (_exact_file(train / original["table"]) != checkpoint["table"]
                or any(_exact_file(train / name)[3] != pin[3] for name, pin in pins.items())):
            return False
        if (source.get("cow_table", {}).get("proof")
                and not _verified_cow(train, source["cow_table"], parent_pin=checkpoint["table"], allow_partial=True)):
            return False
        app = _read(train / APPEND)
        if partial is not None:
            saved = partial["receipt"]
            if (app.get("scope_id") not in accepted
                    or {**{k: v for k, v in app.items() if k != "publication_scope_id"}, "scope_id": saved["scope_id"]} != saved
                    or any(_exact_file(train / name)[3] != pin[3] for name, pin in partial["pins"].items())):
                return False
    except (OSError, ValueError, KeyError):
        return False

    application = {**original, **attempt}
    application.pop("id")
    application["id"] = _scope_digest(application)
    journal(sorted({pointer["id"], status["scope"]["id"], application["id"],
                    *([app["scope_id"]] if partial is not None else [])}))
    # The outcome side remains closed between pointer writes. A later attempt
    # accepts only the endpoints the native checkpoint journal knew about.
    replay.update(outcome_scope=application, outcome_scope_attempt=attempt, outcome_application=application["id"])
    replay.pop("outcome_scope_error", None)
    atomic_write(train / rs.STATUS, json.dumps(replay, indent=1))
    if partial is not None:
        atomic_write(train / APPEND, json.dumps({**app, "scope_id": application["id"],
                                               "publication_scope_id": partial["receipt"]["scope_id"]}, indent=1))
    atomic_write(train / STATUS, json.dumps({**source, "scope": application, "application": "resumed"}, indent=1))
    return load_scope(root) == application


def unit_files(train, folder, index, partials=(), pattern="*.csv.gz"):
    """Read only local files whose exact relative names belong to the requested publication."""
    return [f for f in sorted(folder.glob(pattern)) if index is None or f.relative_to(train).as_posix() in index
            or f.relative_to(train).as_posix() in partials]


def scope_coins(train, index, partials=()):
    if index is None:
        home = train / HOME
        return sorted(d.name for d in home.iterdir() if d.is_dir()) if home.is_dir() else []
    return sorted({name.split("/")[1] for name in (*index, *partials)})


def _append_matches(train, st):
    report = rs.read_status(train)
    if "outcome_scope" not in report and "scope" not in _read(train / STATUS):
        return "scope_id" not in st
    scope = load_scope(train.parent.parent)
    if scope is None or st.get("scope_id") != scope["id"]:
        return False
    if report.get("outcome_application") == scope["id"] and _read(train / STATUS).get("scope") != scope:
        return False
    month, table, names = st.get("month"), st.get("table"), st.get("units")
    if (not isinstance(month, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month)
            or not isinstance(table, str) or not re.fullmatch(rf"{CURRENT}/trades_current_{month}_[0-9a-f]{{12}}\.csv\.gz", table)
            or not isinstance(names, list) or not names):
        return False
    ranked = set(scope["ranked"])
    if any(not isinstance(name, str) or not re.fullmatch(
            rf"{HOME}/[A-Z0-9]+/[A-Za-z0-9_]+/{month}_\d+_p[0-9a-f]{{19}}\.csv\.gz", name)
           or name.split("/")[1] not in ranked for name in names):
        return False
    index = unit_index(train)
    def slot(path):
        coin, variant, label = path.split("/")[1:]
        return coin, variant, label[:7]
    return not ({slot(name) for name in names} & {slot(name) for name in index or ()})


def append_identity(st):
    """The job input receipt, excluding counters that can change without changing the generation."""
    return _scope_digest({key: st.get(key) for key in (
        "scope_id", "publication_scope_id", "month", "data_end_ms", "cutoff_ms", "last_cutoff_ms",
        "matured_count", "source_version", "manifest", "units", "table", "artifact_pins")})


def note_append_damage(train, st):
    """Request a durable repair only for the same, still-current scoped receipt."""
    if st.get("scope_id") and st.get("selector_ready") and _append_matches(train, st) and _read(train / APPEND) == st:
        atomic_write(train / APPEND, json.dumps({**st, "repair_needed": True}, indent=1))


def append_repair(train, st):
    """Cheap joined-table probe, or a request from an exact verifier of that generation."""
    retry = st.get("repair_retry")
    if not (st.get("scope_id") and (retry or st.get("selector_ready")) and _append_matches(train, st)):
        return None
    if retry:
        return retry
    try:
        table_stamp = _file_stamp(train / st["table"])
    except (OSError, ValueError):
        table_stamp = None
    if st.get("repair_needed") or table_stamp != st.get("table_stamp") or table_stamp is None:
        return _scope_digest([append_identity(st), st.get("table_stamp"), table_stamp])
    return None


def _append_verified(train, st, *, coins=None):
    if not _append_matches(train, st):
        return False
    if "scope_id" not in st:
        return True   # older unscoped consumers keep their original generation check
    names, table = st["units"], st["table"]
    pins = st.get("artifact_pins")
    artifacts = [*names, table]
    if coins is not None:
        if not isinstance(pins, dict) or set(artifacts) != pins.keys():
            return False
        artifacts = [name for name in names if name.split("/", 2)[1] in coins]
        if not artifacts:
            return False
        artifacts.append(table)
    return (_partial_matches(train, artifacts, pins if coins is None else {name: pins[name] for name in artifacts})
            and generation(train, names, train / table, table_sha=pins[table]) == st.get("manifest"))


def published(train: Path, *, coins=None) -> set:
    """Verify the current generation's receipt and the units the caller will read."""
    train = Path(train)
    st = _read(train / APPEND)
    if not st.get("selector_ready") or not _append_verified(train, st, coins=coins):
        return set()
    units = st.get("units") or []
    return set(units) if coins is None else {name for name in units if coins.intersection(name.split("/", 2)[1:2])}


def current_span(root: Path, window_months) -> Optional[Tuple[int, int, Path]]:
    """B170b, for the strategy selector: (the running month's first ms, its data end, its decision table) once the append
    is whole for it, when the month is not in the round's window; else None."""
    train = Path(root) / "logs" / "training"
    st = _read(train / APPEND)
    month, table = st.get("month"), train / str(st.get("table") or "-")
    if not (st.get("selector_ready") and month and month not in set(window_months)
            and table.is_file() and _append_verified(train, st)):
        return None
    units = st.get("units") or []
    if "scope_id" not in st and (not all((train / u).is_file() for u in units)
                                 or generation(train, units, table) != st.get("manifest")):
        return None   # what is on disk is not the generation the status names
    lo = bc.month_ms(month)
    return lo, int(st["data_end_ms"]), table


def rows(root: Path, names, strategies=None, spans=None, *, coins=None, calibration=None,
         include_label_end=False) -> Iterator[tuple]:
    """(coin, variant, strategy, decision_ms, net_fixed_bps, net_sim_bps, reason, mfe_bps, mae_bps, hold_min) for every
    stored row of these variants, filtered by strategy, decision month or coin when supplied. The simulated
    net uses the supplied calibration or the round's calibration (logs/training/fill_calibration.json).
    With include_label_end, append the persisted exit candle close timestamp."""
    train = Path(root) / "logs" / "training"
    picked = None if coins is None else set(coins)
    if coins is not None and not picked:
        return
    cal = fs.load(train) if calibration is None else calibration
    home, shown = train / HOME, published(train, coins=picked)
    pins = _published_pins(train)
    index = None if pins is None else set(pins)
    by_folder = defaultdict(list)
    if index is not None:
        for rel in sorted(index | shown):
            path = train / rel
            by_folder[path.parent].append(path)
    at_k, o = 5 + len(bt.OUTCOME), {k: 5 + j for j, k in enumerate(bt.OUTCOME)}
    for sym in scope_coins(train, index, shown):
        if picked is not None and sym not in picked:
            continue
        d = home / sym
        for name in names:
            folder = d / slug(name)
            # Use catalog names for required files, so disappearance is an error instead of an empty cohort.
            files = unit_files(train, folder, None, shown) if index is None else by_folder.get(folder, ())
            for f in files:
                lo = bc.month_ms(f.name[:7])
                if spans is not None and not any(a <= lo < b for a, b in spans):
                    continue
                if partial(f) and f.relative_to(train).as_posix() not in shown:
                    continue   # a partial generation not (or no longer) published
                rel = f.relative_to(train).as_posix()
                records = (_verified_unit_rows(f, pins[rel]) if pins and rel in pins else _cached_unit(f))
                for r in records:
                    if strategies is not None and r[0] not in strategies:
                        continue
                    sim = fs.costs_of(cal, d.name, dict(zip(fs.AT, r[at_k:])), r[1], r[3], COST,
                                      stop=r[4] in rs.STOPS)["net_sim_bps"]
                    if not math.isfinite(sim):
                        continue
                    record = (d.name, name, r[0], r[2], r[3], sim, r[4], r[o["mfe_bps"]], r[o["mae_bps"]], r[o["hold_min"]])
                    yield (*record, r[-1]) if include_label_end else record


# ---------- the Cow table, made from the round's table ----------
def _verify_primary_manifest(train, source):
    if not source or not source.get("manifest"):
        return
    name = source["manifest"]
    if (not re.fullmatch(r"manifest_\d{8}-\d{4}\.json", name)
            or _file_stamp(train / name)[0] > 4 << 20
            or _exact_file(train / name)[3] != source.get("manifest_sha256")):
        raise ValueError("the original B151 primary receipt changed")


def _verified_cow(train, row, *, content=True, parent_pin=None, allow_partial=False):
    """Authenticate an existing ranked Cow publication without deriving one from filenames."""
    if not isinstance(row, dict):
        return None
    scope = row.get("scope")
    name = row.get("table")
    omitted = row.get("missing_coins", [])
    prefix = "partial_" if omitted else ""
    if (not isinstance(scope, dict) or not isinstance(name, str)
            or not re.fullmatch(rf"{prefix}trades_cow_milker_[A-Za-z0-9_-]+\.csv\.gz", name)
            or not _coin_names(omitted) or (omitted and not allow_partial)
            or (not omitted and (row.get("missing") != 0 or row.get("excluded")))
            or type(row.get("published_s")) not in (int, float)
            or row.get("proof") != _scope_digest({k: v for k, v in row.items() if k != "proof"})
            or not _verified_scope(train, {"outcome_scope": scope, "table": scope.get("table")})):
        return None
    table, primary = train / "cow_milker" / name, train / scope["table"]
    try:
        _verify_primary_manifest(train, row.get("primary_source"))
        if not omitted and table.with_name(name + ".key").read_text(encoding="utf-8").strip() != f"outcomes:{scope['table']}":
            return None
        for path, pin in ((table, row.get("table_pin")), (primary, row.get("primary_pin"))):
            if not isinstance(pin, list) or len(pin) != 4 or _file_stamp(path) != pin[:3]:
                return None
            if content and (parent_pin if path == primary and parent_pin is not None else _exact_file(path)) != pin:
                return None
        selected = (row.get("primary_source") or {}).get("selection")
        if content and selected and selected["reader"] != primary.name and _primary_selection(
                train, scope, row["primary_pin"], row["primary_readers"], train / selected["table"]) != selected:
            return None
    except (OSError, ValueError):
        return None
    return row


def last_ranked_cow(train):
    proof = _verified_cow(train, _read(train / STATUS).get("last_complete_cow"), content=False)
    if not proof:
        return None
    source = (proof.get("primary_source") or {}).get("selection")
    if source and source["reader"] != proof["scope"]["table"]:
        try:
            if _primary_selection(train, proof["scope"], proof["primary_pin"], proof["primary_readers"],
                                  train / source["table"]) != source:
                return None
        except (OSError, ValueError):
            return None
    return proof


def ranked_cow_required(train):
    return "scope" in _read(train / STATUS) or "outcome_scope" in rs.read_status(train)


def _cow_publication(train, primary, *, verify_units=True):
    """Resolve the current completed application and its original Cow publication."""
    train, primary = Path(train), Path(primary)
    if not ranked_cow_required(train):
        from tools import train_all_strategies as ta

        return ta.newest_table(train / "cow_milker"), None
    scope, status = load_scope(train.parent.parent), _read(train / STATUS)
    reason = "WAIT: no complete ranked Cow publication for this primary replay"
    if scope is None or primary.parent.resolve() != train.resolve():
        return None, reason
    raw = primary.name.replace("_tfm.csv.gz", ".csv.gz")
    if raw != scope["table"] or status.get("scope") != scope:
        return None, reason
    blocked = status.get("cow_table") or {}
    if any(blocked.get(k) for k in ("excluded", "missing", "missing_coins")):
        return None, blocked.get("said", reason)
    catalog = _catalog(train, status, scope)
    if not catalog:
        return None, reason
    proof = status.get("last_complete_cow")
    if (not isinstance(proof, dict) or not isinstance(proof.get("scope"), dict)
            or _scope_basis(proof["scope"]) != _scope_basis(scope)
            or proof.get("unit_data_sha256") != status.get("unit_data_sha256")
            or not _verified_cow(train, proof, content=False)):
        return None, reason
    selected = (proof.get("primary_source") or {}).get("selection")
    if selected:
        from tools import train_all_strategies as ta

        if primary.name != selected["table"] or (ta._fresh_parquet(primary) or primary).name != selected["reader"]:
            return None, "WAIT: the selected primary reader has changed since the Cow publication"
    try:
        if verify_units and any(_exact_file(train / name)[3] != pin[3]
                                for name, pin in catalog.items() if name.split("/")[2] == "cow_milker"):
            return None, reason
    except (OSError, ValueError):
        return None, reason
    return proof, None


def current_cow(train, primary):
    """The named direct Cow publication, for callers that only inspect its availability."""
    proof, reason = _cow_publication(train, primary)
    if not isinstance(proof, dict):
        return proof, reason
    from tools import train_all_strategies as ta

    train, primary = Path(train), Path(primary)
    cow = train / "cow_milker" / proof["table"]
    try:
        reader = ta._fresh_parquet(primary) or primary
        if reader != train / proof["scope"]["table"]:
            size, _, _, digest = _exact_file(reader)
            if proof.get("primary_readers", {}).get(reader.name) != {"size": size, "sha256": digest}:
                raise ValueError("the primary reader is unpinned")
        if ta._fresh_parquet(cow) is not None or not _verified_cow(train, proof):
            raise ValueError("the Cow reader or its producer changed")
    except (OSError, ValueError):
        return None, "WAIT: the ranked Cow table or its primary reader changed"
    return cow, None


def _cow_primary_readers(root, scope, primary_pin, *, measured=None, job=None):
    """B151's alternate files from the exact published primary attempt; job is the caller's snapshot, if any."""
    from tools import manifest

    job = _ranked_job(root, COW_FIELDS) if job is None else job
    if job is None:
        return {}
    outer = measured if measured is not None else job.get("measurement") or {}
    child = outer.get("child") or {}
    stage = child.get("stages", {}).get("manifest") or {}
    identity = {k: outer.get(k) for k in _ATTEMPT}
    committed = job.get("measurement") or {}
    name = stage.get("outcome")
    if (job.get("state") != "running" or outer.get("scope") != "full"
            or any(committed.get(k) != v for k, v in identity.items())   # explicit measured: the committed attempt
            or outer.get("resume_id") != scope["round_s"] or outer.get("started_s") != scope["started_s"]
            or not identity["run_id"] or child.get("bound") is not True
            or any(child.get(k) != v for k, v in identity.items()) or stage.get("state") != "succeeded"
            or not isinstance(name, str) or not re.fullmatch(r"manifest_\d{8}-\d{4}\.json", name)):
        return {}
    receipt = Path(root) / "logs" / "training" / name
    try:
        if _file_stamp(receipt)[0] > 4 << 20:
            return {}
        before = _file_stamp(receipt)
        raw = receipt.read_bytes()
        if _file_stamp(receipt) != before:
            return {}
        saved = json.loads(raw)
    except (OSError, ValueError):
        return {}
    runtime = saved.get("audit", {}).get("pins", {}).get("runtime") or {}
    if (runtime.get("mode") not in ("frozen", "fallback") or (runtime.get("pin") or None) != job.get("round_pin")
            or any((runtime.get("attempt") or {}).get(k) != v for k, v in identity.items())):
        return {}
    tables = saved.get("tables") or {}
    if tables.get(scope["table"]) != {"size": primary_pin[0], "sha256": primary_pin[3]}:
        return {}
    readers = {path.name: entry for path in manifest.tables_of(receipt.with_name(scope["table"]))
               if isinstance(entry := tables.get(path.name), dict) and type(entry.get("size")) is int
               and isinstance(entry.get("sha256"), str) and re.fullmatch(r"[a-f0-9]{64}", entry["sha256"])}
    return {"readers": readers, "manifest": name, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "attempt": identity, "round_pin": runtime.get("pin")}


def _primary_selection(train, scope, raw_pin, readers, table=None):
    """The actual selected primary reader and its original content pin."""
    from tools import train_all_strategies as ta

    selected = ta.newest_table(train) if table is None else table
    if selected is None or selected.name not in (scope["table"], scope["table"].removesuffix(".csv.gz") + "_tfm.csv.gz"):
        return None
    reader = ta._fresh_parquet(selected) or selected
    pin = {"size": raw_pin[0], "sha256": raw_pin[3]} if reader.name == scope["table"] else readers.get(reader.name)
    if not pin:
        return None
    observed = raw_pin if reader.name == scope["table"] else _exact_file(reader)
    if (observed[0], observed[3]) != (pin["size"], pin["sha256"]):
        return None
    return {"table": selected.name, "reader": reader.name, "pin": pin}


def primary_checkpoint(root, learned, measured):
    """Seal the primary attempt in the same native state write as the successful learning boundary."""
    train = Path(root) / "logs" / "training"
    scope = load_scope(root, publisher=True)
    if scope is None or learned.get("rc") != 0:
        return None
    try:
        raw = _exact_file(train / scope["table"])
        original = _cow_primary_readers(root, scope, raw, measured=measured)
        chosen = _primary_selection(train, scope, raw, original.get("readers", {}))
        finished = learned.get("got") or {}
        claimed = finished.get("table")
        if (chosen is None or chosen != finished.get("primary_reader")
                or (claimed and (not original or Path(claimed).name != chosen["table"]))):
            return None
        fit_inputs = finished.get("table_inputs")
        if fit_inputs:
            csv_pin = original.get("readers", {}).get(chosen["table"]) or (
                {"sha256": raw[3]} if chosen["table"] == scope["table"] else {})
            parquet_sha = chosen["pin"]["sha256"] if chosen["reader"].endswith(".parquet") else None
            if _scope_digest([csv_pin.get("sha256"), parquet_sha]) != fit_inputs:
                return None
        # Last read: a newer attempt committed since load_scope must not get this attempt's seal, raw fallback included.
        job = _ranked_job(root, ATTEMPT_FIELDS)
        committed = (job or {}).get("measurement") or {}
        origin = measured.get("dispatch_id") or measured.get("log_id") or "manual"
        if (job is None or job.get("state") != "running" or not measured.get("run_id")
                or any(committed.get(k) != measured.get(k) for k in _ATTEMPT)
                or measured.get("resume_id") != scope["round_s"]
                or scope["attempt_id"] != f"{origin}:{measured.get('started_s')}"):
            return None
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    body = {"scope": scope, "raw": raw, "selection": chosen, "original": original,
            "learning": _scope_digest(learned)}
    return {**body, "id": _scope_digest(body)}


def _cow_primary(root, scope, raw):
    """Recover the verified producer, without moving its B151 child receipt to the new attempt."""
    train = Path(root) / "logs" / "training"
    job = _ranked_job(root, COW_FIELDS)
    if job is None:
        raise ValueError("the primary checkpoint is unreadable")
    resume = job.get("resume") or {}
    learned = (resume.get("done") or {}).get("learning round")
    if learned is None:   # standalone publish: use only the directly bound producer, if any
        direct = _cow_primary_readers(root, scope, raw, job=job)
        return direct.get("readers", {}), None
    saved = resume.get("primary_outcome")
    if not isinstance(saved, dict) or saved.get("id") != _scope_digest({k: v for k, v in saved.items() if k != "id"}):
        raise ValueError("the primary reader checkpoint is missing")
    original, source = saved["scope"], saved["original"]
    readers = source.get("readers", {})
    _verify_primary_manifest(train, source)
    if (job.get("state") != "running" or resume.get("id") != original["round_s"] or scope["round_s"] != original["round_s"]
            or scope.get("origin") != original.get("origin") or _scope_basis(scope) != _scope_basis(original)
            or saved["learning"] != _scope_digest(learned) or raw != saved["raw"]
            or _primary_selection(train, scope, raw, readers) != saved["selection"]):
        raise ValueError("the selected primary reader does not match the saved learning round")
    return readers, {"id": saved["id"], "attempt_id": original["attempt_id"], "started_s": original["started_s"],
                     "manifest": source.get("manifest"), "manifest_sha256": source.get("manifest_sha256"),
                     "selection": saved["selection"]}


def _cow_read(path, pin, inputs, target):
    """Hash and parse the same open local file. No alternate or partial fallback."""
    from tools import train_all_strategies as ta

    stamp = _file_stamp(path)
    with path.open("rb") as stream:
        def stable():
            opened = os.fstat(stream.fileno())
            return stamp == _file_stamp(path) == [opened.st_size, opened.st_mtime_ns, opened.st_ino]

        if not stable() or stamp[0] != pin["size"] or hashlib.file_digest(stream, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError("the Cow comparison reader differs from its publication")
        stream.seek(0)
        cols = (*inputs, "side") if "side" not in inputs else inputs
        if path.suffix == ".parquet":
            data = ta._read_parquet(stream, cols, target)
        else:
            with gzip.open(stream, "rt", encoding="utf-8", newline="") as content:
                data = ta._read_csv(csv.reader(content), cols, target, False)
        if not stable():
            raise ValueError("the Cow comparison reader changed during parsing")
    return data


def _same_cow_cohort(primary, cow, missing_coins=()):
    import numpy as np
    from tools import train_all_strategies as ta

    names = {name: n for n, name in enumerate(primary["coin_names"])}

    def keys(data):
        x, _net, ts, strat = ta.arrays(data)
        codes = np.array([names.get(name, -1) for name in data["coin_names"]], dtype=np.int64)
        coin = codes[np.frombuffer(data["coin"], dtype=np.uint16)]
        side = x[:, data["inputs"].index("side")]
        order = np.lexsort((side, strat, ts, coin))
        return np.rec.fromarrays([coin[order], ts[order], strat[order], side[order]])

    a, b = keys(primary), keys(cow)
    identity = a[["f0", "f1", "f2"]]
    if (a.f0 < 0).any() or not np.isin(a.f3, (-1, 1)).all() or (identity[1:] == identity[:-1]).any():
        return False
    if missing_coins:
        a = a[~np.isin(a.f0, [names[name] for name in missing_coins if name in names])]
    return np.array_equal(a, b)


def read_cow_pair(train, primary, load_primary, *, target="net_bps", load_on_wait=True):
    """Load the selected primary and Cow files for a ranked comparison, or withhold the Cow leg."""
    from tools import train_all_strategies as ta

    train, primary = Path(train), Path(primary)
    proof, reason = _cow_publication(train, primary)
    if not isinstance(proof, dict):
        return load_primary(ta.read) if load_on_wait else None, proof, None, reason
    raw = train / proof["scope"]["table"]
    cow = train / "cow_milker" / proof["table"]
    data = None
    try:
        reader = ta._fresh_parquet(primary) or primary
        rp, cp = proof["primary_pin"], proof["table_pin"]
        pin = {"size": rp[0], "sha256": rp[3]} if reader == raw else proof.get("primary_readers", {}).get(reader.name)
        if (pin is None or ta._fresh_parquet(cow) is not None
                or (reader != raw and _exact_file(raw) != rp)):
            raise ValueError("the selected Cow comparison reader is not pinned")
        selected = None

        def read(path, inputs, target="net_bps"):
            nonlocal selected
            if path != primary or selected is not None:
                raise ValueError("the Cow comparison selected a different primary reader")
            selected = _cow_read(reader, pin, inputs, target)
            return selected

        data = load_primary(read)
        other = _cow_read(cow, {"size": cp[0], "sha256": cp[3]}, ("strategy",), target)
        current, _ = _cow_publication(train, primary, verify_units=False)
        if (selected is None or not _same_cow_cohort(selected, other) or current != proof
                or (ta._fresh_parquet(primary) or primary) != reader
                or ta._fresh_parquet(cow) is not None):
            raise ValueError("the selected readers do not share the complete published Cow decision cohort")
        return data, cow, other, None
    except (OSError, ValueError, *ta.DAMAGE):
        return (load_primary(ta.read) if data is None and load_on_wait else data), None, None, (
            "WAIT: the exact primary and Cow readers or their complete decision cohort could not be verified")


def main_table(train: Path) -> Optional[Path]:
    """The round's own replay table (not its TimesFM copy): the one replay_store.json names, else the newest whole one."""
    named = rs.read_status(train).get("table")
    if named and (Path(train) / named).is_file():
        return Path(train) / named
    found = sorted((f for f in Path(train).glob("trades_*.csv.gz") if not f.name.endswith(("_tfm.csv.gz", SHORT_TABLE))
                    and f.with_name(f.name + ".key").is_file()), key=lambda f: f.stat().st_mtime)
    return found[-1] if found else None


class _HashedUnit:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        block = self.stream.read(size)
        self.digest.update(block)
        return block


def _verified_unit_rows(path, pin):
    """Parse only the gzip descriptor whose bytes match the catalogued content."""
    stamp = _file_stamp(path)
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if stamp != [opened.st_size, opened.st_mtime_ns, opened.st_ino]:
            raise ValueError("the catalogued unit was replaced")
        hashed = _HashedUnit(stream)
        with gzip.GzipFile(fileobj=hashed, mode="rb") as decoded, io.TextIOWrapper(decoded, encoding="utf-8") as fh:
            data = list(_parse_unit(fh))
        if _file_stamp(path) != stamp or hashed.digest.hexdigest() != pin[3]:
            raise ValueError("the read Cow unit does not match its catalogued bytes")
    return data


def cow_table(root: Path, rule: str = "cow_milker") -> Dict[str, Any]:
    """Join Cow exits for finished coins and publish partial coverage separately from whole comparison tables."""
    train = Path(root) / "logs" / "training"
    src, scope, outcome_status = main_table(train), load_scope(root), _read(train / STATUS)
    if ranked_cow_required(train) and (scope is None or src is None or src.name != scope["table"]
                                       or outcome_status.get("scope") != scope):
        return {"table": None, "missing": 1, "said": "WAIT: the B341 outcome publication is unavailable"}
    if src is None:
        return {"table": None, "said": "no replay table yet"}
    catalog = _catalog(train, outcome_status, scope, allow_partial=True) if scope else None
    missing_coins = set(outcome_status["left_out"]) if scope and _coin_names(outcome_status.get("left_out")) else set()
    if scope and not catalog:
        reason = "WAIT: the exact Cow outcome catalog is unavailable"
        if missing_coins:
            reason += "; missing coins: " + ", ".join(sorted(missing_coins))
        return {"table": None, "missing": 1, "missing_coins": sorted(missing_coins), "said": reason}
    cal = fs.load(train)
    primary_pin = None
    readers, primary_source = {}, None
    if scope:
        try:
            primary_pin = _exact_file(src)
            readers, primary_source = _cow_primary(root, scope, primary_pin)
        except (OSError, ValueError, KeyError, TypeError):
            return {"table": None, "missing": 1, "said": "WAIT: the completed primary reader could not be verified"}
    out_dir = train / rule
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{scope['id'][:12]}" if scope else ""
    name = f"trades_{rule}_{time.strftime('%Y%m%d-%H%M')}{suffix}.csv.gz"
    written, missing, excluded = 0, 0, set()
    ranked = set(scope["ranked"]) if scope else None
    unit_names = {}
    for path in catalog or {}:
        _, sym, variant, _ = path.split("/")
        if variant == slug(rule):
            unit_names.setdefault(sym, []).append(path)
    with tempfile.TemporaryDirectory(prefix="cow-", dir=out_dir) as stage:
        tmp = Path(stage) / name
        try:
            with src.open("rb") as source, open(tmp, "wb") as raw:
                hashed = _HashedUnit(source)
                with gzip.open(hashed, "rt", encoding="utf-8", newline="") as fin, \
                        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
                        io.TextIOWrapper(gz, encoding="utf-8", newline="") as fout:
                    r = csv.reader(fin)
                    head = next(r)
                    csv.writer(fout).writerow(head)
                    at = {c: k for k, c in enumerate(head)}
                    x0, net, label_end = at[assist.FEATURES[0]], at["net_bps"], at["label_end_ms"]
                    sims, outs = [at[c] for c in fs.COLUMNS], [at[c] for c in bt.OUTCOME]
                    for sym, rows in groupby(r, key=itemgetter(1)):
                        if ranked is not None and sym not in ranked:
                            excluded.add(sym)
                            continue
                        if sym in missing_coins:
                            missing += sum(1 for _ in rows)
                            continue
                        units = (_verified_unit_rows(train / p, catalog[p]) for p in unit_names.get(sym, ())) if catalog else (
                            _cached_unit(p) for p in unit_files(train, train / HOME / sym / slug(rule), None))
                        mine = {(u[0], u[2]): u for unit in units for u in unit}
                        selected, short = 0, False
                        with tempfile.SpooledTemporaryFile(max_size=1 << 20, mode="w+t", encoding="utf-8", newline="",
                                                           dir=stage) as coin_rows:
                            writer = csv.writer(coin_rows)
                            for row in rows:
                                selected += 1
                                if short:
                                    continue
                                u = mine.get((row[0], int(float(row[2]))))
                                if u is None:
                                    short = True
                                    continue
                                cost = fs.costs_of(cal, sym, dict(zip(fs.AT, u[5 + len(bt.OUTCOME):])), float(row[x0]),
                                                   u[3], COST, stop=u[4] in rs.STOPS)
                                if cost.get("skip_reason"):
                                    continue
                                row[net] = rt._cell(u[3])
                                row[label_end] = str(u[-1])
                                for k, c in zip(sims, fs.COLUMNS):
                                    row[k] = rt._cell(cost[c])
                                for k, v in zip(outs, u[5:5 + len(bt.OUTCOME)]):
                                    row[k] = rt._cell(v)
                                writer.writerow(row)
                            if short:
                                missing_coins.add(sym)
                                missing += selected
                            else:
                                coin_rows.seek(0)
                                shutil.copyfileobj(coin_rows, fout)
                                written += selected
            if scope and (hashed.digest.hexdigest() != primary_pin[3] or _file_stamp(src) != primary_pin[:3]):
                raise ValueError("the primary replay changed while reading it")
        except (OSError, EOFError, ValueError, zlib.error, KeyError, StopIteration, IndexError):
            return {"table": None, "missing": 1, "said": "WAIT: a Cow input could not be read from its exact publication"}
        omitted = sorted(missing_coins | excluded)
        result = {"table": None, "from": src.name, "rows": written, "missing": missing,
                  "missing_coins": omitted, "excluded": sorted(excluded)}
        failures = outcome_status.get("left_out_reasons") or {}
        if reasons := {coin: failures[coin] for coin in omitted if coin in failures}:
            result["missing_reasons"] = reasons
        reason = f"{written:,} rows from {src.name}"
        if omitted:
            reason += "; missing coins: " + ", ".join(omitted)
            if missing:
                reason += f" ({missing:,} selected rows withheld)"
            if not written or not scope or not _coin_names(omitted):
                return {**result, "said": "WAIT: no Cow table published; " + reason}
        if scope:
            from tools import train_all_strategies as ta

            selection = (primary_source or {}).get("selection") or {
                "reader": src.name, "pin": {"size": primary_pin[0], "sha256": primary_pin[3]}}
            try:
                primary = _cow_read(train / selection["reader"], selection["pin"], ("strategy",), "net_bps")
                size, _, _, digest = _exact_file(tmp)
                cow = _cow_read(tmp, {"size": size, "sha256": digest}, ("strategy",), "net_bps")
                if (not _same_cow_cohort(primary, cow, omitted) or load_scope(root) != scope
                        or _read(train / STATUS) != outcome_status or _file_stamp(src) != primary_pin[:3]):
                    raise ValueError("the selected readers or the Cow publication changed")
                _verify_primary_manifest(train, primary_source)
            except (OSError, ValueError, *ta.DAMAGE):
                return {**result, "missing": max(1, missing), "said": "WAIT: the primary reader or Cow cohort could not be verified"}
        out = out_dir / ("partial_" + name if omitted else name)
        durable_replace(tmp, out)
        if not omitted:
            atomic_write(out.with_name(out.name + ".key"), f"outcomes:{src.name}")   # a whole table
        result.update(table=out.name, said=("Partial Cow table: " if omitted else "") + reason)
        if scope:
            result.update(scope=scope, unit_data_sha256=outcome_status["unit_data_sha256"],
                          primary_pin=primary_pin, primary_readers=readers, primary_source=primary_source,
                          table_pin=_exact_file(out), published_s=time.time())
            result["proof"] = _scope_digest(result)
        return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B164a: the outcome table, every signal x every exit variant (a store).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--scope-id", help="the same frozen B341 scope used by desktop outcomes")
    ap.add_argument("--data-dir", type=Path, help="read only the staged Compass market inputs")
    ap.add_argument("--cow-table", action="store_true", help="also write the Cow table from the round's table")
    a = ap.parse_args(argv)
    scope = load_scope(a.root, publisher=True)
    if a.scope_id and (scope is None or scope["id"] != a.scope_id):
        print("Outcome table (B164a): the requested B341 scope is not current.", flush=True)
        return 1
    got = build(a.root, a.workers, scope=scope, **({"data_dir": a.data_dir} if a.data_dir is not None else {}))
    if got.get("scope_error"):
        print(got["scope_error"], flush=True)
        return 1
    if not got["left_out"] and not got.get("primary_data_sha256"):
        print("Outcome table (B164a): the required primary replay table is unavailable.", flush=True)
        return 1
    print(f"Outcome table (B164a): {got['replayed']} coin-months replayed, {got['reused']} reused, in {got['seconds']} s; "
          f"window {', '.join(got['window']) or 'none'}" + (f"; left out: {', '.join(got['left_out'])}" if got["left_out"] else ""),
          flush=True)
    if got["left_out"] and got["left_out"] == got.get("deferred"):
        return rt.DEFERRED
    if a.cow_table:
        cow = cow_table(a.root)
        print(f"Cow table (B164a): {cow['said']}.", flush=True)
        if _read(Path(a.root) / "logs" / "training" / STATUS) != got:
            return 1
        got["cow_table"] = cow
        if cow.get("proof") and not cow.get("missing_coins"):
            got["last_complete_cow"] = cow
        atomic_write(Path(a.root) / "logs" / "training" / STATUS, json.dumps(got, indent=1))
        if cow.get("missing"):
            return 1
    return int(bool(got["left_out"]))


if __name__ == "__main__":
    sys.exit(main())
