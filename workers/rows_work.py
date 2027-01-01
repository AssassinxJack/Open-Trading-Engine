"""Read and cost outcome table rows by coin on workers for the round’s reports."""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools.paths import BOT as ROOT
from tools import manifest
from tools import outcomes as ot
from tools.worker_farm import spool as sf

KINDS = ("outcome_rows",)
CACHE = "logs/training/outcome_rows"
BUDGET_S = 20 * 60
KEEP_S = 2 * 86_400          # a result older than this is pruned at the next dispatch
MAX_UNITS = 4096             # unit files per coin
MAX_INPUT_BYTES = 2 * 1024**3
MAX_RESULT_BYTES = 512 * 1024**2
SOURCES = ("tools/outcomes.py", "tools/fill_sim.py", "tools/replay_store.py", "tools/backtest.py", "tools/holdout.py",
           "tools/worker_farm/rows_work.py")
FLOATS = ("fixed", "sim", "mfe", "mae", "hold")
KEYS = ("identity", "count", "strategy_names", "strategy", "reason_names", "reason", "ms", *FLOATS)
_COIN = re.compile(r"[A-Z0-9]{2,24}")
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, AttributeError, BadZipFile)


def versions():
    """Pure-Python parsing and costing: the interpreter and the exact code bytes decide every number."""
    return {"python": manifest.packages()["python"],
            "sources": {name: manifest.sha256(ROOT / name) for name in SOURCES}}


def compatible_release(release):
    from tools.worker_farm.release import source_matches

    env, files = versions(), release.get("files") or {}
    return (release.get("python_version") == env["python"]
            and all(source_matches(ROOT, files, name, sha) for name, sha in env["sources"].items()))


def _costs(cal, sym):
    """Only what fill_sim.costs_of reads for this coin, values as they are (JSON keeps int, float and their bits)."""
    return ot.fs.coin_costs(cal, sym)


def _walk(root, names, spans):
    """outcomes.rows' own choice of unit files: (its calibration, [(coin, variant, file)] in its order)."""
    train = Path(root) / "logs" / "training"
    home, cal, shown, index = train / ot.HOME, ot.fs.load(train), ot.published(train), ot.unit_index(train)
    order = []
    for sym in ot.scope_coins(train, index, shown):
        d = home / sym
        for name in names:
            for f in ot.unit_files(train, d / ot.slug(name), index, shown):
                lo = ot.bc.month_ms(f.name[:7])
                if spans is not None and not any(a <= lo < b for a, b in spans):
                    continue
                if ot.partial(f) and f.relative_to(train).as_posix() not in shown:
                    continue
                order.append((d.name, name, f))
    return cal, order


def _unit(cal, sym, name, f, strategies):
    """outcomes.rows' loop body for one unit file."""
    at_k, o = 5 + len(ot.bt.OUTCOME), {k: 5 + j for j, k in enumerate(ot.bt.OUTCOME)}
    for r in ot._cached_unit(f):
        if strategies is not None and r[0] not in strategies:
            continue
        sim = ot.fs.costs_of(cal, sym, dict(zip(ot.fs.AT, r[at_k:])), r[1], r[3], ot.COST,
                             stop=r[4] in ot.rs.STOPS)["net_sim_bps"]
        if sim != sim:
            continue
        yield (sym, name, r[0], r[2], r[3], sim, r[4], r[o["mfe_bps"]], r[o["mae_bps"]], r[o["hold_min"]])


def plan(root, names, strategies, spans):
    """(calibration, [(coin, variant, file, its index in the coin's payload or None)], payloads)."""
    from tools.worker_farm import trigger

    root = Path(root)
    cal, walked = _walk(root, names, spans)
    order, units = [], {}
    for sym, name, f in walked:
        rel = f.relative_to(root).as_posix()
        slot = None
        if _COIN.fullmatch(sym) and trigger.generation_path(rel, "learning"):
            st = f.stat()
            slot = len(units.setdefault(sym, []))
            units[sym].append((name, {"path": rel, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}))
        order.append((sym, name, f, slot))
    chosen = None if strategies is None else sorted(set(strategies))
    env, payloads, shipped = versions(), [], set()
    for sym, got in units.items():
        if len(got) > MAX_UNITS or sum(i["bytes"] for _n, i in got) > MAX_INPUT_BYTES:
            continue   # read here
        payloads.append({"kind": KINDS[0], "coin": sym, "names": [n for n, _i in got], "strategies": chosen,
                         "costs": _costs(cal, sym), "versions": env, "inputs": [i for _n, i in got]})
        shipped.add(sym)
    return cal, [(s, n, f, slot if s in shipped else None) for s, n, f, slot in order], payloads


def _identity(payload):
    return manifest.digest({k: payload[k] for k in ("coin", "names", "strategies", "costs", "versions", "inputs")})


def _check(payload):
    from tools.worker_farm import trigger

    coin, names, inputs, chosen = payload.get("coin"), payload.get("names"), payload.get("inputs"), payload.get("strategies")
    if payload.get("kind") not in KINDS or not isinstance(coin, str) or not _COIN.fullmatch(coin):
        raise ValueError("Invalid outcome-row kind or coin")
    if (not isinstance(names, list) or not isinstance(inputs, list) or len(names) != len(inputs) or not inputs
            or len(inputs) > MAX_UNITS or not all(isinstance(n, str) for n in names)
            or not (chosen is None or isinstance(chosen, list) and all(isinstance(s, str) for s in chosen))
            or not isinstance(payload.get("costs"), dict) or not isinstance(payload.get("versions"), dict)):
        raise ValueError("Invalid outcome-row plan")
    for item in inputs:
        path = item.get("path") if isinstance(item, dict) else None
        if (not isinstance(path, str) or not path.startswith(f"logs/training/{ot.HOME}/{coin}/")
                or not trigger.generation_path(path, "learning")
                or type(item.get("bytes")) is not int or item["bytes"] < 0 or type(item.get("mtime_ns")) is not int):
            raise ValueError("Outcome-row input is not a unit of this coin that may leave the coordinator")
    if sum(i["bytes"] for i in inputs) > MAX_INPUT_BYTES:
        raise ValueError("Outcome-row inputs exceed the transfer budget")


def expected_paths(payload):
    _check(payload)
    return [f"{CACHE}/{payload['coin']}_{_identity(payload)[:32]}.npz"]


def _compute(payload, input_root, output_root, proceed, *, exact_mtime):
    import numpy as np

    path, = expected_paths(payload)
    if payload["versions"] != versions():
        raise ValueError("Outcome-row versions differ from the planned code")
    sym, chosen, costs = payload["coin"], payload["strategies"], payload["costs"]
    counts, strat, reason, ms, cols = [], [], [], [], {k: [] for k in FLOATS}
    strat_names, reason_names = {}, {}
    for name, item in zip(payload["names"], payload["inputs"]):
        f = sf.beneath(input_root, item["path"])
        st = f.stat()
        if st.st_size != item["bytes"] or (exact_mtime and st.st_mtime_ns != item["mtime_ns"]):
            raise ValueError("Outcome unit changed since planning")
        proceed()
        n = 0
        for _sym, _name, s, t, fixed, sim, why, mfe, mae, hold in _unit(costs, sym, name, f, chosen):
            values = (fixed, sim, mfe, mae, hold)
            if type(t) is not int or not all(type(v) is float for v in values) or type(s) is not str or type(why) is not str:
                raise ValueError("An outcome row is not of the stored types")   # exact types, or this coin is read at home
            strat.append(strat_names.setdefault(s, len(strat_names)))
            reason.append(reason_names.setdefault(why, len(reason_names)))
            ms.append(t)
            for k, v in zip(FLOATS, values):
                cols[k].append(v)
            n += 1
        counts.append(n)
    if any("\x00" in s for s in (*strat_names, *reason_names)):
        raise ValueError("An outcome label cannot be stored exactly")
    dst = sf.beneath(output_root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, identity=np.array(_identity(payload)), count=np.asarray(counts, np.int64),
                        strategy_names=np.array(list(strat_names), dtype=str), strategy=np.asarray(strat, np.int64),
                        reason_names=np.array(list(reason_names), dtype=str), reason=np.asarray(reason, np.int64),
                        ms=np.asarray(ms, np.int64), **{k: np.asarray(v, np.float64) for k, v in cols.items()})
    if dst.stat().st_size > MAX_RESULT_BYTES:
        raise ValueError("Outcome-row result exceeds the transfer budget")
    return {"kind": KINDS[0], "identity": _identity(payload),
            "files": [{"path": path, "sha256": sf.sha(dst), "bytes": dst.stat().st_size}]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    _check(payload)
    if (kind != payload["kind"] or payload["versions"] != versions()
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible outcome-row worker or staging paths")
    proceed = proceed or (lambda: None)
    proceed()
    return _compute(payload, Path(input_root), Path(output_root), proceed, exact_mtime=False)


def _arrays(root, payload):
    """The published result's arrays after every bound, type and index check."""
    import numpy as np

    src = sf.beneath(root, expected_paths(payload)[0])
    if not 0 < src.stat().st_size <= MAX_RESULT_BYTES:
        raise ValueError("Unbounded outcome-row result")
    with ZipFile(src) as archive:
        entries = archive.infolist()
        if sorted(i.filename for i in entries) != sorted(f"{k}.npy" for k in KEYS) or sum(
                i.file_size for i in entries) > 4 * MAX_RESULT_BYTES:
            raise ValueError("Unexpected outcome-row arrays")
    with np.load(src, allow_pickle=False) as z:
        a = {k: z[k] for k in KEYS}
    n = len(a["ms"])
    count = a["count"]
    if (a["identity"].shape != () or str(a["identity"]) != _identity(payload) or count.dtype != np.int64
            or count.shape != (len(payload["inputs"]),) or (count < 0).any() or int(count.sum()) != n
            or a["ms"].dtype != np.int64 or a["ms"].ndim != 1
            or any(a[k].dtype != np.float64 or a[k].shape != (n,) for k in FLOATS)
            or any(a[k].dtype.kind != "U" or a[k].ndim != 1 for k in ("strategy_names", "reason_names"))
            or any(a[k].dtype != np.int64 or a[k].shape != (n,) or (n and not 0 <= a[k].min() <= a[k].max() < len(a[f"{k}_names"]))
                   for k in ("strategy", "reason"))):
        raise ValueError("Outcome-row result does not match its plan")
    chosen = payload["strategies"]
    if chosen is not None and not set(a["strategy_names"].tolist()) <= set(chosen):
        raise ValueError("Outcome-row result holds a strategy that was not asked for")
    return a


def _read(root, payload):
    """Per planned unit file, its row tuples exactly as outcomes.rows yields them."""
    a = _arrays(root, payload)
    sym = payload["coin"]
    snames, rnames = a["strategy_names"].tolist(), a["reason_names"].tolist()
    strat, reason, ms = a["strategy"].tolist(), a["reason"].tolist(), a["ms"].tolist()
    fixed, sim, mfe, mae, hold = (a[k].tolist() for k in FLOATS)
    out, j = [], 0
    for name, n in zip(payload["names"], a["count"].tolist()):
        out.append([(sym, name, snames[strat[i]], ms[i], fixed[i], sim[i], rnames[reason[i]], mfe[i], mae[i], hold[i])
                    for i in range(j, j + n)])
        j += n
    return out


def validate_result(payload, output_root, detail):
    path, = expected_paths(payload)
    files = detail.get("files") or []
    if (detail.get("kind") != KINDS[0] or detail.get("identity") != _identity(payload)
            or len(files) != 1 or files[0].get("path") != path):
        raise ValueError("Result is not this coin's outcome rows")
    src = sf.beneath(output_root, path)
    if src.stat().st_size != files[0].get("bytes") or sf.sha(src) != files[0].get("sha256"):
        raise ValueError("Outcome-row result changed after it was made")
    _arrays(output_root, payload)


def cached(root, payload):
    try:
        _arrays(root, payload)
        return True
    except ERRORS:
        return False


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    path, = expected_paths(payload)
    dst = sf.beneath(root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        draft = Path(temp) / dst.name
        shutil.copyfile(sf.beneath(output_root, path), draft)
        if sf.sha(draft) != detail["files"][0]["sha256"]:
            raise ValueError("Outcome-row result changed during publication")
        try:
            os.link(draft, dst)   # first publication wins; a second receipt cannot replace it
        except FileExistsError:
            return []
    return [dst]


def local(root, payload):
    """The coordinator's own share: the same reader and costing on its own files, then the same publication."""
    dst = sf.beneath(root, expected_paths(payload)[0])
    if not cached(root, payload):
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
            output = Path(temp)
            detail = _compute(payload, Path(root), output, lambda: None, exact_mtime=True)
            publish(root, payload, output, detail)
    return [dst]


def _prune(root):
    folder, cutoff = Path(root) / CACHE, time.time() - KEEP_S
    for f in folder.glob("*.npz") if folder.is_dir() and not folder.is_symlink() else ():
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass


def _lanes_free(root, controller):
    """Another stage holds the desks now: run_parts would read every coin here anyway, so read them the plain way.
    shortcut: a moment's look, not a hold; a stage that takes the lanes right after only makes this one local."""
    try:
        with sf.locked(sf.beneath(root, controller.LANE_LOCK), attempts=1):
            return True
    except ERRORS:
        return False


def rows(root, names, strategies=None, spans=None):
    """outcomes.rows, tuple for tuple and in its order; ready pool workers read and cost the coins' unit files."""
    from tools.worker_farm import controller

    got = None
    try:
        if controller.preflight(root, sys.modules[__name__], KINDS)["remote"] and _lanes_free(root, controller):
            got = plan(root, names, strategies, spans)
    except ERRORS:
        got = None
    if not got or not got[2]:
        yield from ot.rows(root, names, strategies, spans)
        return
    cal, order, payloads = got
    try:
        _prune(root)
        done = controller.run_parts(root, sys.modules[__name__], payloads, stage="outcome_rows",
                                    deadline=time.time() + BUDGET_S, local=lambda p: local(root, p))
        print(f"  Outcome rows: {len(payloads)} coins, {done['consumed']} parts (remote, reused, local, cached).",
              flush=True)
    except ERRORS as error:   # whatever was published is used; the rest is read here
        print(f"  Outcome rows: some coins read on this PC ({type(error).__name__}).", flush=True)
    by_coin, current = {p["coin"]: p for p in payloads}, (None, None)
    for sym, name, f, slot in order:
        if slot is not None:
            if current[0] != sym:   # one coin's rows in memory at a time
                try:
                    current = (sym, _read(root, by_coin[sym]))
                except ERRORS:
                    current = (sym, None)
            if current[1] is not None:
                yield from current[1][slot]
                continue
        yield from _unit(cal, sym, name, f, strategies)
