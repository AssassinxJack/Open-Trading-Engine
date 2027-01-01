"""Distribute TimesFM forecasts to workers with a verified runtime snapshot and compare their output with the coordinator’s output."""
from __future__ import annotations

import base64
import contextlib
import csv
import gzip
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import threading
import time
import zipfile
from array import array
from pathlib import Path, PurePosixPath

import runlock
from state import durable_replace
from tools.worker_farm import controller, replay_work, spool as sf, training

KINDS = ("timesfm_forecast",)
RUNTIME = "logs/training/timesfm_runtime"
PINS = {"torch": "2.15.0+cpu", "timesfm": "3.0.2", "safetensors": "0.8.0"}   # the forecasts' numbers depend on these
CHECKPOINT = {"model.safetensors": "a7592b0a8432baee54483254e5647856911ce69e09d09a9bb65904b2d98f17da"}   # HF LFS 43046b85
CHECKPOINT_FILES = ("LICENSE", "config.json", "model.safetensors")
BUILD_ONLY = (".lib", ".h", ".hpp", ".cuh", ".cu", ".cc", ".cpp", ".pyc", ".exe", ".pdb", ".a", ".cmake")
SOURCES = ("tools/add_timesfm.py", "assist.py", "tools/extra_inputs.py", "tools/binance_candles.py",
           "tools/worker_farm/replay_work.py", "tools/worker_farm/timesfm_work.py")
LEASE_BATCHES = 256   # batches of add_timesfm.BATCH per lease: minutes of work beside one model load
MIN_BATCHES = 64      # fewer than this: not worth a desktop's model load
RAM_GB = 4            # what one TimesFM process may hold on a desktop (torch, the 1.3 GB checkpoint, its batches)
READY_S = 900         # how long the first round waits for each desktop to fetch the runtime (POOL_LEAD computes meanwhile)
JOIN_S = 60
# Pin CPU instruction paths and math settings so forecasts match across workers.
MATH = {"ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "AVX2,STRICT", "ONEDNN_MAX_CPU_ISA": "AVX2"}
_ACTIVE = None        # the running _Run of the round's forecast_all, read by cached() and publish()


def chunk_key(series):
    """The exact batch: how many series, each one's length and float64 bytes."""
    h = hashlib.sha256(len(series).to_bytes(4, "little"))
    for s in series:
        values = array("d", s)
        h.update(len(values).to_bytes(4, "little"))
        h.update(values.tobytes())
    return h.hexdigest()


def _bits(answers):
    return [[float(v).hex() for v in a] for a in answers]


def _encode(chunk, m15):   # first quarter-hour in ms, then each next one in quarter-hours
    return [chunk[0], *((b - a) // m15 for a, b in zip(chunk, chunk[1:]))]


def _decode(encoded, m15):
    out = [encoded[0]]
    for step in encoded[1:]:
        out.append(out[-1] + step * m15)
    return out


def _at():
    from tools import add_timesfm
    return add_timesfm


def versions():
    from tools import manifest

    return {"python": platform.python_version(), "numpy": manifest.packages().get("numpy"),
            "sources": {name: manifest.sha256(controller.ROOT / name) for name in SOURCES}}


def compatible_release(release):
    """The worker release carries POOL_LEAD's own code for the series and the forecaster, on POOL_LEAD's Python and NumPy."""
    from tools.worker_farm.release import source_matches

    env = versions()
    return (release.get("python_version") == env["python"] and env["numpy"] is not None
            and (release.get("dependencies") or {}).get("numpy") == env["numpy"]
            and all(source_matches(controller.ROOT, release.get("files") or {}, name, sha)
                    for name, sha in env["sources"].items()))


def _check(payload):
    m15 = _at().M15
    coins, runtime, cfg = payload.get("coins"), payload.get("runtime") or {}, payload.get("cfg") or {}
    ok = (payload.get("kind") in KINDS and isinstance(coins, list) and coins and type(payload.get("context")) is int
          and payload["context"] > 0 and isinstance(payload.get("daily"), bool)
          and isinstance(cfg.get("checkpoint"), str) and type(cfg.get("threads", 3)) is int
          and all(isinstance(runtime.get(k), str) and len(runtime[k]) == 64 and set(runtime[k]) <= set("0123456789abcdef")
                  for k in ("id", "stamp", "sha256"))
          and runtime.get("path") == f"{RUNTIME}/{runtime.get('id', '')[:32]}.zip")
    for item in coins if ok else ():
        ok = (isinstance(item, list) and len(item) == 2 and isinstance(item[0], str) and training.SYM.fullmatch(item[0])
              and isinstance(item[1], list) and item[1] and all(
                  isinstance(c, list) and 0 < len(c) <= _at().BATCH and all(type(v) is int for v in c)
                  and c[0] > 0 and c[0] % m15 == 0 and all(v > 0 for v in c[1:]) for c in item[1]))
        if not ok:
            break
    if not ok or len({sym for sym, _ in coins}) != len(coins):
        raise ValueError("Invalid TimesFM forecast batch")


def expected_paths(payload):
    _check(payload)
    return [f"timesfm/{sf.digest(payload)[:32]}.json"]


# ---- POOL_LEAD: the round's forecast_all with the desktops beside it

class _Run:
    """The serving forecaster forecast_all gets: a desktop's exact answer for a batch it made, else POOL_LEAD's own."""

    def __init__(self, make_local):
        self.lock = threading.Lock()
        self.answers, self.started, self.coin = {}, set(), None
        self.checked, self.bad, self.hosts = set(), {}, set()
        self.remaining = {}
        self.make_local, self.local = make_local, None
        self.served = self.made = 0

    def add(self, chunks, host, report=None):
        packed = {key: array("d", [float.fromhex(x) for a in answers for x in a]).tobytes()   # 24 bytes an answer
                  for key, answers in chunks.items()}
        with self.lock:
            refusal = self.bad.get(host)
            if refusal is None:
                if packed and report is not None:
                    self.remaining[report] = len(packed)
                for key, value in packed.items():
                    self.answers.setdefault(key, (value, host, report))
        if refusal is not None and report is not None:
            report(refusal)

    def _refuse(self, host, report):
        reason = f"TimesFM answers differ from POOL_LEAD bit for bit ({self.coin})"
        with self.lock:
            self.bad[host] = reason
            reports = {report}
            for key, (_, source, pending) in list(self.answers.items()):
                if source == host:
                    del self.answers[key]
                    reports.add(pending)
            for pending in reports:
                self.remaining.pop(pending, None)
        for pending in reports - {None}:
            pending(reason)

    def _here(self, series):
        if self.local is None:
            self.local = self.make_local()
        self.made += 1
        return self.local.predict(series)

    def predict(self, series):
        with self.lock:
            got = self.answers.pop(chunk_key(series), None)
        if got is None:
            return self._here(series)
        packed, host, report = got
        if len(packed) != 24 * len(series):
            return self._here(series)
        values = array("d")
        values.frombytes(packed)
        answers = [tuple(values[i:i + 3]) for i in range(0, len(values), 3)]
        if (host, self.coin) not in self.checked:   # each coin a desktop answered: its first batch is made here too
            self.checked.add((host, self.coin))
            mine = self._here(series)
            if _bits(mine) != _bits(answers):
                self._refuse(host, report)
                print(f"  {host}'s TimesFM answers differ from POOL_LEAD's ({self.coin}); POOL_LEAD makes the rest of "
                      "its batches.", flush=True)
                return mine
        if report is not None:
            with self.lock:
                self.remaining[report] -= 1
                complete = self.remaining[report] == 0
                if complete:
                    del self.remaining[report]
            if complete:
                report(None)
        self.served += 1
        self.hosts.add(host)
        return answers


def _done_keys(cache_path):
    """The (coin, quarter-hour) pairs the cache file holds; quietly, while forecast_all appends to it."""
    keys = set()
    if Path(cache_path).exists():
        with open(cache_path, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                try:   # as read_cache takes a line: a damaged one is forecast again
                    sym, ts, close, lo, hi = row
                    if close:
                        float(close), float(lo), float(hi)
                    keys.add((sym, int(ts)))
                except ValueError:
                    continue
    return keys


def _todo(at, table, strategies, start_ms, cache_path, stop):
    """forecast_all's own plan: per coin, in the table's order, the quarter-hours it will forecast."""
    wanted = {}
    with gzip.open(table, "rt", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        when = next(rd).index("decision_ms")
        for index, row in enumerate(rd):
            if index % 65536 == 0 and stop.is_set():
                return {}
            ts = int(float(row[when]))
            if row[0] in strategies and ts >= start_ms and ts % at.M15:
                wanted.setdefault(row[1], set()).add(ts // at.M15 * at.M15)
    done = _done_keys(cache_path)
    return {sym: sorted(b for b in buckets if (sym, b) not in done) for sym, buckets in wanted.items()}


def _chunks(at, todo, context):
    """Every batch forecast_all will make, as it will make it (buckets[i:i + BATCH] per coin), in its order."""
    return [(sym, buckets[i:i + at.BATCH]) for sym, buckets in todo.items() for i in range(0, len(buckets), at.BATCH)]


def _payloads(at, root, share, generation, chunks, cfg, context, runtime):
    """LEASE_BATCHES batches per lease from the far end; each with the coin's candle files of the sealed generation."""
    candles, listings = {}, []   # coin -> its 1m, 4h and 1d files (bc.files reads the 4h and 1d of each day file)
    for name in sf.read_generation(share, generation)["files"]:
        parts = name.split("/")
        if len(parts) == 5 and parts[:2] == ["data", "klines"] and parts[3] in ("1m", "4h", "1d"):
            candles.setdefault(parts[2], []).append(name)
        elif name == "data/klines/listings.json":   # bc.window: listing dates
            listings.append(name)
    out, pinned, daily = [], versions(), replay_work.daily()
    backward = [(sym, chunk) for sym, chunk in chunks[::-1] if any("/1m/" in n for n in candles.get(sym, ()))]
    for i in range(0, len(backward), LEASE_BATCHES):
        group, coins = backward[i:i + LEASE_BATCHES], {}
        for sym, chunk in group:
            coins.setdefault(sym, []).append(_encode(chunk, at.M15))
        names = sorted([*listings, *(n for sym in coins for n in candles[sym])])
        out.append({"kind": KINDS[0], "coins": [[sym, c] for sym, c in coins.items()], "context": context,
                    "cfg": cfg, "daily": daily, "runtime": runtime, "versions": pinned,
                    "rows": LEASE_BATCHES * at.BATCH,   # equal planned sizes: dispatch keeps this far-end-first order
                    "inputs": [training._identity(root, sf.beneath(root, n)) for n in names]})
    return out


def _dists():
    """timesfm[torch] and every distribution it requires on this Python, by canonical name."""
    import re
    from importlib import metadata
    from packaging.requirements import Requirement

    seen, todo = {}, [("timesfm", {"torch"})]
    while todo:
        name, extras = todo.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        seen[key] = dist = metadata.distribution(name)
        for raw in dist.requires or ():
            req = Requirement(raw)
            if not req.marker or any(req.marker.evaluate({"extra": e}) for e in (extras or {""})):
                todo.append((req.name, req.extras))
    return seen


def _members(at, cfg):
    """(member, source, sha256, size) of the pinned runtime, from the wheels' RECORDs and the checkpoint pins."""
    dists = _dists()
    for name, pin in PINS.items():
        if dists[name].version != pin:
            raise LookupError(f"POOL_LEAD has {name} {dists[name].version}, the runtime pin is {pin}")
    out = []
    for key, dist in sorted(dists.items()):
        if key == "numpy":   # the release pins it: the desktop's own NumPy is POOL_LEAD's
            continue
        for f in dist.files or ():
            rel = f.as_posix()
            if (f.hash is None or f.hash.mode != "sha256" or rel.startswith("../") or "__pycache__" in rel
                    or rel.endswith(BUILD_ONLY)):
                continue
            sha = base64.urlsafe_b64decode(f.hash.value + "=" * (-len(f.hash.value) % 4)).hex()
            out.append((f"site-packages/{rel}", Path(f.locate()), sha, f.size))
    folder = at.assist.timesfm_dir(cfg)
    for name in CHECKPOINT_FILES:
        path = folder / name
        out.append((f"models/{folder.name}/{name}", path, CHECKPOINT.get(name) or sf.sha(path), path.stat().st_size))
    return sorted(out)


def _build(path, members, inventory, stop):
    """The runtime ZIP, every member checked against its pin while it is written; deterministic for the same pins."""
    draft = path.with_name(path.name + ".new")
    draft.parent.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(draft, "w") as zf:
            for name, source, sha, size in members:
                if stop.is_set():
                    raise RuntimeError("stopped while packing the TimesFM runtime")
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED if name.endswith(".safetensors") else zipfile.ZIP_DEFLATED
                info.file_size = size
                digest = hashlib.sha256()
                with open(source, "rb") as src, zf.open(info, "w") as dst:
                    while block := src.read(1 << 20):
                        digest.update(block)
                        dst.write(block)
                if digest.hexdigest() != sha:
                    raise ValueError(f"{name} differs from its pinned SHA-256")
            zf.writestr(zipfile.ZipInfo("runtime.json", date_time=(2026, 1, 1, 0, 0, 0)), sf.canonical(inventory))
        durable_replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def _runtime(at, root, share, cfg, stop):
    members = _members(at, cfg)
    inventory = {name: [sha, size] for name, _source, sha, size in members}
    ident = sf.digest(inventory)
    rel = f"{RUNTIME}/{ident[:32]}.zip"
    path = sf.beneath(root, rel)
    if not path.is_file():
        print(f"  packing the TimesFM runtime for the desktops ({len(members)} files) ...", flush=True)
        _build(path, members, inventory, stop)
    stamp = sf.snapshot(share, root, [rel])
    return {"id": ident, "path": rel, "stamp": stamp, "sha256": sf.read(share / "snapshots" / f"{stamp}.json")[rel]["sha256"]}


def _holders(share, manifest, peers, stamp, stop, clock=time.time, sleep=time.sleep):
    """The desktops that hold the runtime snapshot, each asked to fetch it; waits up to READY_S for every
    desktop with a fresh heartbeat, while POOL_LEAD forecasts."""
    request, began = {"inputs": stamp}, clock()
    while True:
        holders, fresh = {}, set(controller.eligible(share, manifest, peers, clock()))
        for role, host in peers.items():
            ask = sf.beneath(sf.lane(share, role, "inbox"), f"{stamp}.prepare")
            if controller.proven(share, role, request, manifest["release_id"]):
                ask.unlink(missing_ok=True)
                holders[role] = host
            elif not ask.is_file():
                sf.save(ask, {"schema": sf.SCHEMA, "inputs": stamp})
        if stop.is_set() or (holders and fresh <= set(holders)) or clock() - began >= READY_S:
            return holders
        sleep(controller.WAIT_S)


def _away(run, at, root, table, strategies, start_ms, context, cache_path, cfg, stop):
    adapter = sys.modules[__name__]
    try:
        reading = controller.validated(root)
        farm = controller._peers_for(root, adapter, set(KINDS))
        if isinstance(farm, str):
            raise LookupError(farm)
        share, manifest, peers = farm
        chunks = _chunks(at, _todo(at, table, strategies, start_ms, cache_path, stop), context)
        if len(chunks) < MIN_BATCHES:
            raise LookupError(f"{len(chunks)} batches to share")
        runtime = _runtime(at, root, share, cfg, stop)
        generation = controller._dispatch_generation(root, share, manifest, [{"inputs": [{"path": "data/klines/"}]}])
        if not generation:
            raise LookupError("no sealed input generation holds the candles")
        payloads = _payloads(at, root, share, generation, chunks, cfg, context, runtime)
        hosts = _holders(share, manifest, peers, runtime["stamp"], stop)
        if not hosts:
            raise LookupError("no desktop holds the TimesFM runtime yet")
        print(f"  TimesFM batches from the far end to {', '.join(sorted(hosts))}: {len(chunks)} of them in "
              f"{len(payloads)} leases; POOL_LEAD goes on from the start.", flush=True)
        controller.dispatch(root, share, manifest, hosts, adapter, payloads, hold=stop.is_set, reading=reading)
    except (LookupError, OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as exc:
        print(f"  every TimesFM batch on POOL_LEAD ({type(exc).__name__}: {exc}).", flush=True)


def _pin_math():
    """True when this process's torch computes on the MATH paths: they are set here before torch loads."""
    if "torch" not in sys.modules:
        os.environ.update(MATH)
    return all(os.environ.get(k) == v for k, v in MATH.items())


def _distributed(original, root, at, table, folder, strategies, start_ms, context, cache_path, forecaster=None):
    global _ACTIVE
    if forecaster is not None or Path(folder) != root / "data" / "klines":
        return original(table, folder, strategies, start_ms, context, cache_path, forecaster)
    saved = {k: os.environ.get(k) for k in MATH}
    if not _pin_math():
        print("  every TimesFM batch on POOL_LEAD (torch was loaded before the math pin).", flush=True)
        return original(table, folder, strategies, start_ms, context, cache_path, forecaster)
    cfg = at.assist.models_cfg(at.tm.settings())["timesfm"]
    run = _Run(lambda: at.assist.TimesFM(cfg))   # what forecast_all itself would make
    stop = threading.Event()
    away = threading.Thread(target=_away, args=(run, at, root, table, strategies, start_ms, context, cache_path, cfg,
                                                stop), name="B382 TimesFM desktops", daemon=True)
    real = at.xi.minute_closes

    def watched(klines, symbol="BTCUSDT"):   # forecast_all reads each coin's candles once, right before its batches
        run.coin = symbol
        run.started.add(symbol)
        return real(klines, symbol)

    _ACTIVE = run
    away.start()
    at.xi.minute_closes = watched
    try:
        return original(table, folder, strategies, start_ms, context, cache_path, run)
    finally:
        at.xi.minute_closes = real
        stop.set()
        away.join(JOIN_S)
        _ACTIVE = None
        for k, v in saved.items():   # this torch keeps the pin; the round's later child processes do not inherit it
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        if run.served or run.checked:
            print(f"  {run.served} TimesFM batches came from {', '.join(sorted(run.hosts)) or 'no desktop'}, "
                  f"{run.made} were made on POOL_LEAD ({len(run.checked)} checked bit for bit"
                  f"{', answers of ' + ', '.join(sorted(run.bad)) + ' dropped' if run.bad else ''}).", flush=True)


@contextlib.contextmanager
def route(root, module):
    """Scope the split to the round's own forecast_all call, as table_work.route does for the table parts."""
    original = module.forecast_all
    module.forecast_all = lambda *a, **k: _distributed(original, Path(root), module, *a, **k)
    try:
        yield
    finally:
        module.forecast_all = original


def cached(root, payload):
    """A batch of a coin POOL_LEAD has reached goes to no desktop any more (POOL_LEAD makes it)."""
    run = _ACTIVE
    return run is None or any(sym in run.started for sym, _ in payload["coins"])


def validate_result(payload, output_root, detail):
    path = sf.beneath(output_root, expected_paths(payload)[0])
    if not isinstance(detail, dict) or sf.sha(path) != detail.get("sha256") or not isinstance(detail.get("host"), str):
        raise ValueError("TimesFM result differs from the worker's receipt")
    chunks = sf.read(path).get("chunks")
    if not isinstance(chunks, dict) or len(chunks) > sum(len(c) for _, c in payload["coins"]) or not all(
            len(k) == 64 and isinstance(v, list) and 0 < len(v) <= _at().BATCH
            and all(isinstance(a, list) and len(a) == 3 and all(isinstance(x, str) for x in a) for a in v)
            for k, v in chunks.items()):
        raise ValueError("Invalid TimesFM result")
    for answers in chunks.values():
        for a in answers:
            list(map(float.fromhex, a))   # ValueError unless each is an exact float
    return chunks


def publish(root, payload, output_root, detail, *, report=None):
    """The answers go to the round's forecast_all in memory; nothing is written: its cache lines are its own."""
    chunks = validate_result(payload, output_root, detail)
    run = _ACTIVE
    if run is not None:
        run.add(chunks, detail["host"], report)
    return []


# ---- the desktop: one lease

def _long(path):
    """Windows extended-length form: a wheel's notice files run past MAX_PATH; imports never read them."""
    return Path("\\\\?\\" + os.path.abspath(path)) if os.name == "nt" else Path(path)


def _unpack(source, runtime, target):
    if sf.sha(source) != runtime["sha256"]:
        raise ValueError("TimesFM runtime differs from its pin")
    draft = _long(target.with_name(target.name + ".new"))
    shutil.rmtree(draft, ignore_errors=True)
    with zipfile.ZipFile(source) as zf:
        inventory = json.loads(zf.read("runtime.json"))
        names = {i.filename for i in zf.infolist()} - {"runtime.json"}
        if sf.digest(inventory) != runtime["id"] or set(inventory) != names:
            raise ValueError("TimesFM runtime inventory differs from its pin")
        for name in sorted(names):
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or ":" in name or "\\" in name or rel.parts[0] not in ("site-packages", "models"):
                raise ValueError("Unsafe TimesFM runtime member")
            dest = draft.joinpath(*rel.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with zf.open(name) as src, dest.open("xb") as out:
                while block := src.read(1 << 20):
                    digest.update(block)
                    out.write(block)
            if [digest.hexdigest(), dest.stat().st_size] != inventory[name]:
                raise ValueError(f"{name} differs from the runtime inventory")
    os.rename(draft, _long(target))
    sf.save(target / "ready.json", {"id": runtime["id"]})


def _site(input_root, runtime, proceed):
    """The unpacked runtime in this worker folder: <local>/tfm/<id>, made once from the prepared snapshot."""
    if input_root.parent.name != "snapshots":
        raise ValueError("TimesFM lease inputs are not a worker snapshot")
    local = input_root.parent.parent
    target = local / "tfm" / runtime["id"][:16]
    while True:
        if sf.get(target / "ready.json") == {"id": runtime["id"]}:
            return target
        handle = runlock.acquire(local / "tfm.lock", attempts=1)
        if handle is None:   # another lease unpacks it
            proceed()
            time.sleep(2)
            continue
        try:
            if sf.get(target / "ready.json") != {"id": runtime["id"]}:
                source = sf.beneath(local / "snapshots" / runtime["stamp"], runtime["path"])
                if not source.is_file():
                    raise RuntimeError("TimesFM runtime not fetched yet (Sync)")
                shutil.rmtree(_long(target), ignore_errors=True)
                _unpack(source, runtime, target)
        finally:
            runlock.release(handle)


@contextlib.contextmanager
def _slot(local, cfg, proceed):
    """At most as many TimesFM processes on this desktop as its RAM and cores hold; a lease waits for a free one."""
    from tools.worker_farm.resources import _memory

    threads = max(1, cfg.get("threads", 3))
    while True:
        _, free = _memory()
        limit = min(max(1, (os.cpu_count() or 1) // threads), available_slots({"free_ram_gb": free}))
        if not limit:
            raise RuntimeError("Not enough free RAM for TimesFM and the desktop reserve")
        for i in range(limit):
            handle = runlock.acquire(local / f"tfm-slot-{i}.lock", attempts=1)
            if handle is not None:
                try:
                    yield
                finally:
                    runlock.release(handle)
                return
        proceed()
        time.sleep(2)


def available_slots(beat):
    """Use the same memory reserve before offering a lease and immediately before loading the model."""
    from tools.worker_farm.resources import DESK_RESERVE_GB

    free = beat.get("free_ram_gb")
    return max(0, int((free - DESK_RESERVE_GB) // RAM_GB)) if type(free) in (float, int) and 0 <= free < float("inf") else 0


def _forecaster(site, cfg):
    """assist.TimesFM itself, from the unpacked runtime and checkpoint; refused unless torch, TimesFM and safetensors
    load from there at their pinned versions."""
    from importlib import metadata

    folder = site / "models" / cfg["checkpoint"].split("/")[-1]
    if folder.resolve().parent != (site / "models").resolve():
        raise ValueError("Invalid TimesFM checkpoint name")
    if not _pin_math():
        raise RuntimeError("torch was loaded before the TimesFM math pin")
    sys.path.insert(0, str(site / "site-packages"))
    assist = _at().assist
    assist.timesfm_dir = lambda _cfg: folder
    made = assist.TimesFM(cfg)
    import safetensors
    import timesfm3
    import torch

    for module in (torch, timesfm3, safetensors):
        if not Path(module.__file__).resolve().is_relative_to(site.resolve()):
            raise RuntimeError(f"{module.__name__} does not load from the pinned runtime")
    if any(metadata.version(name) != pin for name, pin in PINS.items()):
        raise RuntimeError("The TimesFM runtime versions differ from their pins")
    return made


def execute(kind, payload, input_root, output_root, *, proceed=None):
    proceed = proceed or (lambda: None)
    _check(payload)
    if kind != payload["kind"] or payload["versions"] != versions():
        raise ValueError("TimesFM worker code, Python or NumPy differs from POOL_LEAD")
    input_root, output_root = training.verify_inputs(payload, input_root), Path(output_root)
    at = _at()
    chunks = {}
    with _slot(input_root.parent.parent, payload["cfg"], proceed):
        site = _site(input_root, payload["runtime"], proceed)
        forecaster = _forecaster(site, payload["cfg"])
        with replay_work.daily_as(payload):
            for sym, encoded in payload["coins"]:
                proceed()
                t0, closes = at.xi.minute_closes(input_root / "data" / "klines", sym)
                for chunk in encoded:
                    proceed()
                    ready = [s for s in (at.series_for(t0, closes, b, payload["context"]) for b in _decode(chunk, at.M15))
                             if len(s) >= at.assist.MIN_CONTEXT]
                    if ready:
                        chunks[chunk_key(ready)] = _bits(forecaster.predict(ready))
    out = sf.beneath(output_root, expected_paths(payload)[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.save(out, {"chunks": chunks})
    return {"sha256": sf.sha(out), "chunks": len(chunks), "host": socket.gethostname()}
