"""Build replay tables from cached coin units and verified inputs, distributing work according to available capacity."""
from __future__ import annotations

import gzip
import json
import os
import platform
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

from state import durable_replace
from tools.worker_farm import controller, parity_work, replay_work, spool, training
from workers import second_check

rt, rs = replay_work.rt, replay_work.rs
KINDS = ("replay_table_part",)
BATCH = 3            # coins per lease, made side by side on the desktop: one lease must finish within spool.MAX_LEASE
LOCAL_SHARE = 1.0    # The coordinator may use its full share; remote work follows worker capacity.
RAM_GB = 2.0         # memory a part's process may need; a desktop runs no more parts at once than its free RAM allows
RESERVE_GB = 50      # the spool keeps blobs (about 1 GB of inputs per coin, mostly bookDepth): leave this free
_PART_DIR = re.compile(r"logs/training/replay_parts/[0-9a-f]{16}")


def versions():
    return {"replay": rs.replay_code(), "prefilter": rt.engine(), "python": platform.python_version()}


def compatible_release(release):
    """Every file the worker release ships is byte for byte the Worker_local's, on the same Python and packages: a part made
    there is the part made here."""
    if release.get("python_version") != platform.python_version():
        return False
    from tools.worker_farm.release import AGENT_DEPENDENCY_PINS, LAUNCH_ONLY, differing

    for name, pinned in (release.get("dependencies") or {}).items():
        try:
            if metadata.version(name) != pinned:
                return False
        except metadata.PackageNotFoundError:
            if AGENT_DEPENDENCY_PINS.get(name) != pinned:   # only the agent Python holds these; parts never load them
                return False
    return not differing(controller.ROOT, release.get("files") or {}, LAUNCH_ONLY)


def _check(payload):
    coins = payload.get("coins")
    if (payload.get("kind") not in KINDS or not isinstance(coins, list) or not coins or len(set(coins)) != len(coins)
            or not all(isinstance(c, str) and training.SYM.fullmatch(c) for c in coins)
            or not _PART_DIR.fullmatch(str(payload.get("part_dir")))):
        raise ValueError("Invalid replay table batch")


def expected_paths(payload):
    _check(payload)
    return [f"{payload['part_dir']}/{coin}.csv.gz" for coin in payload["coins"]]


def _units(root, sym, start, rule, strategies, cost, funding, recipe, cmom_rows=(), data=None, months=None):
    """The coin's replay unit files as coin_trades reads them, or None when the store lacks one (made on the Worker_local)."""
    data = root / "data" if data is None else data
    folder = data / "klines"
    files = replay_work._files(folder, sym)
    base = rs.base_key(recipe, rule, cost, funding, rt.engine())
    home, src, paths = root / "logs" / "training" / rs.HOME, rs.signal_sources(data, sym), []
    stamps = {}
    for (lo, hi), whole, units in rt.wanted_units(folder, sym, start, months):
        signatures = rs.unit_inputs((lo, hi), whole, files, src, stamps=stamps)
        for name in strategies:
            for unit in units:
                key = rs.unit_key(base, name, (lo, hi), unit, files, None, None, signatures[unit], cmom_rows=cmom_rows)
                path = rs.unit_path(home, sym, name, unit, key)
                if not spool.io_path(path).is_file():
                    return None
                paths.append(path)
    return paths


def plan(root, jobs, share, spool_root=None, *, view=None):
    """Batches for the desktops: about `share` of the work (by 1m candle bytes), only coins whose units are all
    cached, the largest first so the Worker_local's tail stays short. spool_root: a coin goes only while the blobs its inputs
    add to the spool still leave RESERVE_GB free there (blobs already published cost nothing)."""
    root = Path(root)
    first = next(iter(jobs.values()))
    folder, _, start, rule, strategies, cost, funding, data, cal, _, part = first
    from engine.market.input_registry import LOCAL_JOIN_FILES
    from tools.worker_farm.trigger import generation_path

    if data and any((Path(data) / name).is_file() for name in LOCAL_JOIN_FILES):
        return []   # the intact research archive includes exam minutes; keep the joined rows here
    configured = rt.tm.settings(rule)
    recipe = {name: configured[name] for name in ("analyst", "risk")}
    training.checked_recipe(recipe["analyst"], recipe["risk"])
    part_dir = Path(part).parent.relative_to(root).as_posix()
    size = {sym: sum(Path(f).stat().st_size for _, f in rt.bc.files(Path(folder), sym, "1m")) for sym in jobs}
    budget, chosen = share * sum(size.values()), []
    room, seen, records = None, set(), {}
    if spool_root is not None:
        blobs = Path(spool_root) / "blobs"
        room = shutil.disk_usage(spool_root).free - RESERVE_GB * 1024**3
    ranks = {sym: job[-2].get("cmom_rows", ()) for sym, job in jobs.items()}
    months = {sym: job[-2]["months"] for sym, job in jobs.items() if job[-2].get("months") is not None}
    for sym in sorted(jobs, key=lambda s: (-size[s], s)):
        if sum(size[c] for c, _ in chosen) + size[sym] > budget:
            continue
        units = _units(root, sym, start, rule, list(strategies), cost, funding, recipe, ranks[sym],
                       view.path if view is not None else None, months.get(sym))
        if units is None or (view is not None
                             and any(not generation_path(p.relative_to(root).as_posix(), "learning") for p in units)):
            continue
        try:
            inputs = parity_work._inputs(root, Path(folder), Path(data), sym, view, start=start)
        except spool.UnsafeName as error:   # this coin stays here; the others still go to the PCs
            print(f"  {sym} stays on this PC: {error}", flush=True)
            continue
        if view is not None and any(not generation_path(record["path"], "inputs") for record in inputs):
            continue   # one protected part must not force its whole batch to fall back
        if room is not None:
            new = 0
            # The worker must already have the exact sealed market blobs for a producer view.
            market = [root / record["path"] for record in inputs] if view is None else []
            new_blobs = {}
            for p in [*market, *units]:
                st = spool.io_path(p).stat()
                key = (p, st.st_size, st.st_mtime_ns)
                if key not in records:
                    records[key] = spool.file_record(p, source_root=root)
                blob = records[key]["sha256"]
                if blob not in seen and not (blobs / blob).exists():
                    new_blobs[blob] = records[key]["size"]
            new = sum(new_blobs.values())
            if new > room:
                continue
            seen.update(new_blobs)
            room -= new
        chosen.append((sym, [*inputs, *(training._identity(root, p) for p in units)]))
    payloads = []
    for i in range(0, len(chosen), BATCH):
        batch = chosen[i:i + BATCH]
        identities = {file["path"]: file for _, inputs in batch for file in inputs}
        payloads.append({"kind": KINDS[0], "coins": [sym for sym, _ in batch], "part_dir": part_dir, "start": start,
                         "rule": rule, "strategies": list(strategies), "recipe": recipe, "versions": versions(),
                         "cost": cost, "funding": funding, "calibration": cal, "daily": replay_work.daily(),
                         "cmom_rows": {sym: ranks[sym] for sym, _ in batch},
                         **({"months": {sym: months[sym] for sym, _ in batch}} if months else {}),
                         "inputs": sorted(identities.values(), key=lambda f: f["path"])})
    return payloads


def _pin(recipe):   # each worker process replays with the payload's settings, never a local settings file
    rt.tm.settings = lambda _rule: recipe


def _coin(job):
    rt.replay_coin(job)
    path = Path(job[-1])
    return job[1], {"sha256": spool.sha(path), "bytes": path.stat().st_size}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    with replay_work.daily_as(payload):   # Its pool inherits the switch; the units' keys sign the day files
        return _execute(kind, payload, input_root, output_root, proceed=proceed)


def _execute(kind, payload, input_root, output_root, *, proceed=None):
    _check(payload)
    if kind not in KINDS or payload["kind"] != kind or payload["versions"] != versions():
        raise ValueError("Replay table adapter or runtime mismatch")
    input_root, output_root = training.verify_inputs(payload, input_root), Path(output_root)
    recipe = payload["recipe"]
    training.checked_recipe(recipe["analyst"], recipe["risk"])
    args = (payload["start"], payload["rule"], payload["strategies"], payload["cost"], payload["funding"], recipe)
    ranks, months = payload.get("cmom_rows", {}), payload.get("months")
    for sym in payload["coins"]:   # every unit staged under its key: the desktop joins, it never replays
        if _units(input_root, sym, *args, ranks.get(sym, ()), None, None if months is None else months[sym]) is None:
            raise RuntimeError(f"{sym}: a replay unit is missing from the staged store")
    opts = {"store": str(input_root / "logs" / "training" / rs.HOME), "full": False}
    jobs = [(str(input_root / "data" / "klines"), sym, payload["start"], payload["rule"], payload["strategies"],
             payload["cost"], payload["funding"], str(input_root / "data"), payload["calibration"], {**opts, "cmom_rows": ranks.get(sym, ()), **rt._only(months, sym)},
             str(spool.beneath(output_root, f"{payload['part_dir']}/{sym}.csv.gz"))) for sym in payload["coins"]]
    Path(jobs[0][-1]).parent.mkdir(parents=True, exist_ok=True)
    if proceed:
        proceed()
    with ProcessPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 2) // 2)),
                             initializer=_pin, initargs=(recipe,)) as pool:
        made = dict(pool.map(_coin, jobs))
    if proceed:
        proceed()
    return {"coins": made}


def validate_result(payload, output_root, detail):
    made = (detail or {}).get("coins")
    if not isinstance(made, dict) or sorted(made) != sorted(payload["coins"]):
        raise ValueError("Invalid replay table result")
    for sym, path in zip(payload["coins"], expected_paths(payload)):
        file = spool.beneath(output_root, path)
        if spool.sha(file) != made[sym]["sha256"]:
            raise ValueError(f"{sym}: the part's sha256 differs from the worker's")
        with gzip.open(file, "rb") as stream:   # whole gzip members with valid checksums, or this raises
            while stream.read(1 << 20):
                pass
    return made


def publish(root, payload, output_root, detail):
    """Each checked part into the round's replay_parts folder, whole (.remote, then renamed); a coin already there
    stays as it is: one part per coin, consumed once."""
    validate_result(payload, output_root, detail)
    done = []
    for path in expected_paths(payload):
        src, dst = spool.beneath(output_root, path), spool.beneath(root, path)
        if not dst.parent.is_dir():
            raise RuntimeError("the round's replay parts folder is gone")
        if not dst.exists():
            tmp = dst.with_name(dst.name + ".remote")
            shutil.copyfile(src, tmp)
            durable_replace(tmp, dst)
        done.append(dst)
    return done


def capacity(share, manifest, peers):
    """Parts a ready desktop can make at once within its own CPU cap and free RAM, by role."""
    out = {}
    for role in controller.eligible(share, manifest, peers, time.time()):
        beat = spool.get(spool.beneath(spool.lane(share, role, "outbox"), "worker.json")) or {}
        cores = int((beat.get("logical_cpus") or 0) * (beat.get("cap_pct") or 0) / 100 / 2)   # physical, within the cap
        out[role] = max(0, min(cores, int((beat.get("free_ram_gb") or 0) // RAM_GB)))
    return out


def _distributed(original, root, jobs, workers, faults, fn=None, why=None, *, view=None):
    """The round's replay_all with the desktops taking a share; everything they do not deliver is made here.
    why: the reasons coins were left out, filled by every Worker_local pass."""
    if fn is not None or not jobs:
        return original(jobs, workers, faults, fn, why)
    first = next(iter(jobs.values()))
    folder, _, _, _, _, _, _, data, _, _, part = first
    source = root / "data" if view is None else view.path
    train = root / "logs" / "training"
    part_dir = Path(part).parent
    if (Path(folder) != source / "klines" or Path(data) != source
            or not part_dir.is_relative_to(train / rt.PARTS)
            or any(job[0] != folder or job[1] != sym or job[2:9] != first[2:9] or job[9].get("full")
                   or Path(job[9].get("store") or "") != train / rs.HOME
                   or Path(job[-1]) != part_dir / f"{sym}.csv.gz" for sym, job in jobs.items())):
        return original(jobs, workers, faults, fn, why)
    adapter = sys.modules[__name__]
    here = controller.NAMES[controller.roles(root)[0]]
    try:
        reading = controller.validated(root)   # Before the release is verified and the parts planned
        farm = controller._peers_for(root, adapter, set(KINDS))
        if isinstance(farm, str):
            raise LookupError(farm)
        share_root, manifest, peers = farm
        lanes = {role: n for role, n in capacity(share_root, manifest, peers).items() if n >= 1}
        if not lanes:
            raise LookupError("no ready desktop with room for a part")
        local = max(1, int(workers * LOCAL_SHARE))
        payloads = plan(root, jobs, sum(lanes.values()) / (sum(lanes.values()) + local), share_root, view=view)
        if not payloads:
            raise LookupError("no coin with every replay unit cached")
    except (LookupError, OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"  every table part on the {here} ({exc}).", flush=True)
        return original(jobs, workers, faults, fn, why)
    remote = {sym for p in payloads for sym in p["coins"]}
    print(f"  {len(remote)} coins' table parts to {', '.join(sorted(lanes))}; the {here} makes "
          f"{len(jobs) - len(remote)} with {local} of {workers} processes.", flush=True)
    box = {}

    def away():
        try:
            box["got"] = controller.dispatch(root, share_root, manifest, {r: peers[r] for r in lanes}, adapter,
                                             payloads, deadline=time.time() + 3 * spool.MAX_LEASE, reading=reading,
                                             **({"data_view": view} if view is not None else {}))
        except Exception as exc:  # noqa: BLE001  every part it did not deliver is made below
            box["got"] = {"detail": f"{type(exc).__name__}"}

    thread = threading.Thread(target=away, name="B224 table parts", daemon=True)
    thread.start()
    counts, skipped = original({s: j for s, j in jobs.items() if s not in remote}, local, faults, None, why)
    thread.join()
    back = {s: jobs[s] for s in sorted(remote) if not Path(jobs[s][-1]).is_file()}
    delivered = remote - set(back)
    if second_check.drop(root):   # what this PC's parts went into is gone too, so every coin is joined again here
        return original(jobs, workers, faults, None, why)
    print(f"  the desktops delivered {len(delivered)} parts; {len(back)} made on the {here} with all its "
          f"processes. {json.dumps(box.get('got', {}), sort_keys=True)}", flush=True)
    more, missed = original(back, workers, faults, None, why) if back else ({}, [])
    for sym in delivered:   # every unit of a delivered coin was cached: reused, none replayed
        n = len(jobs[sym][4]) * sum(len(units) for _p, _all, units in rt.wanted_units(
            Path(folder), sym, jobs[sym][2], jobs[sym][-2].get("months")))
        counts[sym] = {"units": {"reused": n, "replayed": 0}}
    return {**counts, **more}, [*skipped, *missed]


@contextmanager
def route(root, replay_module, *, view=None):
    """Scope the split to the round's own replay_all call, as parity_work.route does for the parity samples."""
    original = replay_module.replay_all
    replay_module.replay_all = lambda jobs, workers, faults, fn=None, why=None: _distributed(
        original, Path(root), jobs, workers, faults, fn, why, view=view)
    try:
        yield
    finally:
        replay_module.replay_all = original
