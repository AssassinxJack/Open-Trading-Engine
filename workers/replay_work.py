"""Ask workers to compute missing replay units using verified input snapshots."""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from state import atomic_output
import backtest as bt  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import fill_sim as fs  # noqa: E402
import replay_store as rs  # noqa: E402
import rule_test as rt  # noqa: E402
import train_entry_model as tm  # noqa: E402
from tools.worker_farm import spool  # noqa: E402
from tools.worker_farm.training import (KEY, MONTH, SYM, _identity, _inside, _sha, checked_recipe, cost_inputs,
                                        verify_inputs)  # noqa: E402

KINDS = ("replay",)
# The label contract for bt.record_replay_backend counts in a result: at most 16 labels matching _BACKEND, each an
# int 0..1e9. New labels must follow the same contract.
_BACKEND = re.compile(r"[a-z_]{1,32}")


def versions() -> Dict[str, Any]:
    """The code a replay unit depends on (its key holds it too; this only gives a clearer refusal)."""
    return {"trade_code": rs.fingerprint(), "prefilter": rt.engine()}


_files = rs.market_files


def daily() -> bool:
    """The round reads the running month's whole days (binance_candles DAILY=1); its desktop work does too."""
    return os.environ.get(bc.DAILY) == "1"


@contextmanager
def daily_as(payload: Dict[str, Any]):
    """The worker reads the day files exactly when the plan did. They are staged with the inputs (bc.files lists
    them under DAILY=1), and a replay unit's key signs every candle file it read, so a worker that read otherwise gets
    another key and is refused (_check_keys)."""
    want = payload.get("daily", False)
    if not isinstance(want, bool):
        raise ValueError("bad daily flag")
    before = os.environ.get(bc.DAILY)
    if want:
        os.environ[bc.DAILY] = "1"
    else:
        os.environ.pop(bc.DAILY, None)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(bc.DAILY, None)
        else:
            os.environ[bc.DAILY] = before


def _fresh(path: Path, since: Optional[float]) -> bool:
    """A unit counts when it exists and, in a full replay (since = the round's start), was written this round."""
    try:
        written = path.stat().st_mtime
    except OSError:
        return False
    return (since is None or written >= since) and rs.unit_ready(path, cache=True)


def cached(root: Path, payload: Dict[str, Any]) -> bool:
    """Every planned unit is already in the store (this round's, in a full replay): nothing left for a desktop."""
    home = Path(root) / "logs" / "training" / rs.HOME
    return all(_fresh(home / rel, payload.get("fresh_since")) for rel in expected_paths(payload))


def plan_replay(root: Path, rule: str = "auto_bodem", start: str = "2020-01", strategies=None, cost: Optional[float] = None,
                funding: float = 1.0, coins: Optional[List[str]] = None, *, counts=None,
                fresh_since: Optional[float] = None, batch: int = 1, view=None, jobs=None) -> List[Dict[str, Any]]:
    """One JSON-ready payload per coin whose periods have units the store (logs/training/replay_store) lacks, with the
    defaults of the round's replay (rule_test: --rule auto_bodem, --binance 2020-01, cost 2 x (fee + slip), flat
    funding 1 bp per 8 h, its STRATEGIES); [] when the store is whole. Counts describe exact-key path checks."""
    root = Path(root)
    train = root / "logs" / "training"
    home, out = train / rs.HOME, []
    if view is None:
        data, folder = root / "data", root / "data" / "klines"
        strategies = list(strategies or rt.STRATEGIES)
        cost = float(cost if cost is not None else 2 * (5.0 + 2.0))
        start_ms, cal = bc.month_ms(start), fs.load(train)
        markets = coins or tm.binance_markets(folder, "alle")
        ranks = bt.model_entries.cmom_decisions(folder, markets, start_ms) if "cmom" in strategies else {}
        identity = lambda p: _identity(root, p)
    else:
        # The child has verified its saved calibration and already ranked the full cohort. Use only its pending jobs.
        folder, _, start_ms, rule, strategies, cost, funding, data, cal, _, _ = next(iter(jobs.values()))
        folder, data = Path(folder), Path(data)
        if (data != view.path or folder != data / "klines"
                or any(job[-2].get("store") != str(home) or job[-2].get("full") for job in jobs.values())):
            raise ValueError("Pinned replay jobs do not match the Compass producer")
        markets = jobs
        ranks = {sym: job[-2].get("cmom_rows", ()) for sym, job in jobs.items()}
        identity = view.identity
    s = tm.settings(rule)
    recipe = {"analyst": s["analyst"], "risk": s["risk"]}   # what coin_trades uses and fingerprints
    checked_recipe(recipe["analyst"], recipe["risk"])
    base = rs.base_key(recipe, rule, cost, funding, rt.engine())
    scanned = misses = 0
    version = None
    for sym in markets:
        files, src = _files(folder, sym), rs.signal_sources(data, sym)
        cmom_rows = ranks.get(sym, ())
        rank_key = {"cmom_rows": cmom_rows} if cmom_rows else {}
        periods, stamps = [], {}
        months = jobs[sym][-2].get("months") if view is not None else None
        for (lo, hi), whole, us in rt.wanted_units(folder, sym, start_ms, months):
            signatures = rs.unit_inputs((lo, hi), whole, files, src, stamps=stamps)
            keys = {(n, u): rs.unit_key(base, n, (lo, hi), u, files, None, None, signatures[u], **rank_key)
                    for n in strategies for u in us}
            todo = [{"strategy": n, "unit": list(u), "key": k} for (n, u), k in keys.items()
                    if not _fresh(rs.unit_path(home, sym, n, u, k), fresh_since)]
            scanned += len(keys)
            misses += len(todo)
            if todo:
                periods.append({"period": [lo, hi], "whole": len(todo) == len(strategies) * len(whole), "units": todo})
        # A full replay goes `batch` periods (years) per payload, made side by side on the desktop, so one lease
        # takes about one year's time (spool.MAX_LEASE) and the desktop uses the room its cap gives
        step = max(1, int(batch))
        for group in ([periods[i:i + step] for i in range(0, len(periods), step)] if fresh_since is not None
                      else [periods] if periods else []):
            paths = rs.period_paths(folder, data, sym, files, [p["period"] for p in group], src)
            try:
                inputs = [identity(p) for p in paths]
            except spool.UnsafeName as error:   # this coin stays here; the others still go to the PCs
                print(f"  {sym} stays on this PC: {error}", flush=True)
                break
            if version is None:
                version = versions()
            out.append({"kind": "replay", "sym": sym, "versions": version, "rule": rule, "recipe": recipe,
                        "strategies": strategies, "cost": cost, "funding": funding, "calibration": cost_inputs(cal, sym),
                        "periods": group, "inputs": inputs,
                        "daily": daily(), "cmom_rows": cmom_rows,
                        **({"fresh_since": float(fresh_since)} if fresh_since is not None else {})})
    if counts is not None:
        counts.update(scanned_units=scanned, cache_hits=scanned - misses, cache_misses=misses)
    return out


def _check(payload: Dict[str, Any]) -> None:
    if payload.get("kind") not in KINDS:
        raise ValueError(f"unknown kind {payload.get('kind')!r}")
    if not SYM.match(str(payload.get("sym"))):
        raise ValueError(f"bad coin {payload.get('sym')!r}")
    if not isinstance(payload.get("fresh_since", 0.0), (int, float)):
        raise ValueError("bad fresh_since")
    for p in payload["periods"]:
        for u in p["units"]:
            if (not MONTH.match(str(u["unit"][0])) or not KEY.match(str(u["key"]))
                    or u["strategy"] not in payload["strategies"] or u["strategy"] not in rt.STRATEGIES):
                raise ValueError(f"bad unit {u!r}")


def stage_inputs(root: Path, payload: Dict[str, Any], input_root: Path) -> Path:
    """Copy the payload's exact files below input_root (new or empty), size and mtime_ns kept; refused when a source
    changed since the plan."""
    _check(payload)
    root, input_root = Path(root), Path(input_root)
    if input_root.exists() and any(input_root.iterdir()):
        raise FileExistsError(f"{input_root} is not empty")
    for f in payload["inputs"]:
        src, dst = _inside(root, f["path"]), _inside(input_root, f["path"])
        st = src.stat()
        if (st.st_size, st.st_mtime_ns) != (f["bytes"], f["mtime_ns"]):
            raise RuntimeError(f"{f['path']} changed since the plan")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))   # the unit key reads name, size and mtime_ns
    verify_inputs(payload, input_root)
    return input_root


def expected_paths(payload: Dict[str, Any]) -> List[str]:
    return sorted(rs.unit_path(Path(), payload["sym"], u["strategy"], tuple(u["unit"]), u["key"]).as_posix()
                  for p in payload["periods"] for u in p["units"])


def _period(job):
    """One period's units, as coin_trades makes them, written below output_root; the files it made and the backend
    counts bt.replay_backends measured (picklable, so a pool child returns them too)."""
    folder, sym, src, p, payload, output_root = job
    folder, output_root = Path(folder), Path(output_root)
    s, cost, funding = payload["recipe"], payload["cost"], payload["funding"]
    lo, hi = p["period"]
    todo = {(u["strategy"], tuple(u["unit"])): u["key"] for u in p["units"]}
    made = []
    with rs.bt.replay_backends() as backends:
        for name, by_unit in rs.period_trade_units(folder, sym, (lo, hi), src, s, payload["strategies"], cost, funding,
                                                   payload["calibration"], todo):
            for unit, trades in by_unit.items():
                path = rs.unit_path(output_root, sym, name, unit, todo[name, unit])
                rs.write_unit(path, trades, span=unit[1:])
                made.append({"path": path.relative_to(output_root).as_posix(), "sha256": _sha(path),
                             "bytes": path.stat().st_size})
    if backends:
        print(f"Replay prefilter for {sym} at {lo}: {dict(backends)}", flush=True)
    return made, dict(backends)


def fill_local(root, payload, cal, data=None) -> None:
    """Fill just this claim's missing units using the local copies of the pinned inputs."""
    pinned = data is not None
    data = root / "data" if data is None else Path(data)
    folder, store = data / "klines", root / "logs" / "training" / rs.HOME
    sym, periods = payload["sym"], []
    src = {**rs.signal_sources(data, sym), "cmom_rows": payload.get("cmom_rows", ())}
    _check_keys(payload, _files(folder, sym), src)
    for period in payload["periods"]:
        todo = [u for u in period["units"] if not _fresh(
            rs.unit_path(store, sym, u["strategy"], tuple(u["unit"]), u["key"]), payload.get("fresh_since"))]
        if todo:
            periods.append({**period, "units": todo})
    if periods:
        claim = {**payload, "periods": periods, "calibration": cal}
        store.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="replay-claim-", dir=store.parent) as temp:
            output = Path(temp)
            files = [f for p in periods for f in _period((folder, sym, src, p, claim, output))[0]]
            if pinned and rt.TrainingPaused.requested():
                raise RuntimeError("Replay paused before publishing the local claim")
            publish(root, claim, output, {"kind": "replay", "sym": sym, "versions": claim["versions"], "files": files},
                    data=data)
    if not cached(root, payload):
        raise RuntimeError("The local replay did not fill every claimed unit")


def _parallel_periods(jobs, proceed):
    """Keep waiting for results interruptible while every year runs in the same capped job."""
    from multiprocessing import TimeoutError as PoolTimeout, get_context

    width = rt.fit_workers(min(len(jobs), os.cpu_count() or 1), rt.free_commit_gb())
    if not width:
        raise MemoryError("Not enough commit memory to start a replay period")
    pool = get_context("spawn").Pool(width)
    try:
        results = pool.imap_unordered(_period, jobs, chunksize=1)
        made = []
        for _ in jobs:
            while True:
                if proceed:
                    proceed()
                try:
                    made.append(results.next(timeout=0.25))
                    break
                except PoolTimeout:
                    continue
        if proceed:
            proceed()
    except BaseException:
        # This private pool owns only the current lease's scratch work. No result can publish after a drain.
        pool.terminate()
        raise
    else:
        pool.close()
        return made
    finally:
        pool.join()


def _check_keys(payload: Dict[str, Any], files, src) -> None:
    base = rs.base_key(payload["recipe"], payload["rule"], payload["cost"], payload["funding"], rt.engine())
    stamps = {}
    for p in payload["periods"]:
        period = tuple(p["period"])
        signatures = rs.unit_inputs(period, set(tuple(u["unit"]) for u in p["units"]), files, src, stamps=stamps)
        for u in p["units"]:
            unit = tuple(u["unit"])
            key = rs.unit_key(base, u["strategy"], period, unit, files, None, None, signatures[unit],
                              cmom_rows=payload.get("cmom_rows", ()))
            if key != u["key"]:
                raise RuntimeError(f"{payload['sym']} {unit[0]} {u['strategy']}: another key from the replay inputs")


def execute(kind: str, payload: Dict[str, Any], input_root: Path, output_root: Path, *, proceed=None) -> Dict[str, Any]:
    """The worker: make the payload's units from the staged inputs into output_root (new or empty, never the store)."""
    with daily_as(payload):   # Its pool (spawn) inherits the switch
        return _execute(kind, payload, input_root, output_root, proceed=proceed)


def _execute(kind: str, payload: Dict[str, Any], input_root: Path, output_root: Path, *, proceed=None) -> Dict[str, Any]:
    _check(payload)
    if kind != payload["kind"]:
        raise ValueError(f"kind {kind!r} for a {payload['kind']!r} payload")
    if payload["versions"] != versions():
        raise RuntimeError(f"other code here: {versions()} vs planned {payload['versions']}")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots overlap")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"{output_root} is not empty")
    input_root = verify_inputs(payload, input_root)
    sym, folder, data = payload["sym"], input_root / "data" / "klines", input_root / "data"
    s = payload["recipe"]
    checked_recipe(s["analyst"], s["risk"])
    src = {**rs.signal_sources(data, sym), "cmom_rows": payload.get("cmom_rows", ())}
    _check_keys(payload, _files(folder, sym), src)   # a mismatch costs no replay
    started, jobs = time.time(), [(str(folder), sym, src, p, payload, str(output_root)) for p in payload["periods"]]
    if proceed:
        proceed()
    if len(jobs) > 1:   # The periods of one lease side by side, within this PC's CPU cap (its job object)
        parts = _parallel_periods(jobs, proceed)
    else:
        parts = [_period(job) for job in jobs]
    if proceed:
        proceed()
    made, backends = [f for files, _ in parts for f in files], Counter()
    for _, counts in parts:
        backends.update(counts)
    # Measured counts only, never a verdict: {} (no evidence) or "unfiltered" is neither Rust nor a fallback.
    return {"kind": kind, "sym": sym, "versions": payload["versions"], "files": sorted(made, key=lambda f: f["path"]),
            "replayed": len(made), "seconds": round(time.time() - started, 1), "backends": dict(backends)}


def validate_result(payload: Dict[str, Any], output_root: Path, result: Dict[str, Any]) -> None:
    """Validate the entire receipt before accepting a lease or publishing any checkpoint."""
    _check(payload)
    if (result.get("kind") != payload["kind"] or result.get("sym") != payload["sym"]
            or result.get("versions") != payload["versions"]):
        raise RuntimeError("the result is not this payload's")
    backends = result.get("backends", {})   # optional: older workers send none; telemetry only, never routing
    # shortcut: fixed caps (16 names, 1e9 each) instead of a per-payload bound; tighten if receipts grow
    if (type(backends) is not dict or len(backends) > 16
            or any(type(k) is not str or not _BACKEND.fullmatch(k) or type(v) is not int or not 0 <= v <= 10**9
                   for k, v in backends.items())):
        raise ValueError("malformed replay backend counts")
    if payload["versions"] != versions():
        raise RuntimeError("the controller's code changed since the plan: plan again")
    spans = {rs.unit_path(Path(), payload["sym"], u["strategy"], tuple(u["unit"]), u["key"]).as_posix(): u["unit"][1:]
             for period in payload["periods"] for u in period["units"]}
    names = sorted(f["path"] for f in result["files"])
    if names != sorted(spans) or len(spans) != sum(len(period["units"]) for period in payload["periods"]):
        raise ValueError("unplanned file, duplicate, or incomplete replay result")
    for f in result["files"]:
        src = _inside(Path(output_root), f["path"])
        if src.stat().st_size != f["bytes"] or _sha(src) != f["sha256"]:
            raise RuntimeError(f"{f['path']}: sha256 differs from the worker's")
        rs.validate_unit(src, spans[f["path"]])


def publish(root: Path, payload: Dict[str, Any], output_root: Path, result: Dict[str, Any], *, data=None) -> List[Path]:
    """Atomically publish checked units whose keys still match the controller's inputs."""
    validate_result(payload, output_root, result)
    home, output_root = Path(root) / "logs" / "training" / rs.HOME, Path(output_root)
    data = Path(root) / "data" if data is None else Path(data)
    sym = payload["sym"]
    _check_keys(payload, _files(data / "klines", sym), rs.signal_sources(data, sym))
    done = []
    for f in result["files"]:
        src, dst = _inside(output_root, f["path"]), _inside(home, f["path"])
        if _fresh(dst, payload.get("fresh_since")):   # A stale unit of the same name gives way in a full replay
            continue
        with atomic_output(dst) as tmp:
            shutil.copyfile(src, tmp)
            if _sha(tmp) != f["sha256"]:
                raise RuntimeError(f"{f['path']}: the result changed during publication")
        done.append(dst)
    return done


def run_local(root: Path, work: Path, **plan) -> Dict[str, Any]:
    """The whole path on one PC (the controller's fallback and the golden test): plan, stage, execute, publish."""
    import json
    work, tally = Path(work), {"payloads": 0, "published": 0}
    for i, p in enumerate(plan_replay(root, **plan)):
        p = json.loads(json.dumps(p))   # what goes over the wire
        inp, outp = work / f"{i}_{p['sym']}" / "in", work / f"{i}_{p['sym']}" / "out"
        stage_inputs(root, p, inp)
        tally["payloads"] += 1
        tally["published"] += len(publish(root, p, outp, execute(p["kind"], p, inp, outp)))
    return tally
