"""Run the existing legacy parity samples on peers while Worker_local checks the store."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from functools import cached_property
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import time

from tools.worker_farm import controller, replay_work, spool, training

rt = replay_work.rt
KINDS = ("replay_parity",)
DECISIONS = "logs/training/replay_parity"


class ProducerView:
    """Coordinator-only mapping from pinned round files to canonical worker input names."""

    def __init__(self, path, digest, calibration):
        self.path = path
        receipt = spool.beneath(path.parent, "outcome-inputs.json").read_bytes()
        if hashlib.sha256(receipt).hexdigest() != spool.version(digest):
            raise ValueError("The Compass producer receipt changed")
        record = json.loads(receipt)
        if record["calibration_sha256"] != calibration:
            raise ValueError("The Compass producer calibration differs from its receipt")
        self.pins = record["files"]
        self.stamps = {}
        from engine.learning.compass_producer_inputs import _visible

        if _visible(path) != self.pins.keys():
            raise ValueError("The Compass producer view does not match its inventory")

    def identity(self, path):
        name = path.relative_to(self.path).as_posix()
        path = spool.beneath(self.path, name)
        size, mtime_ns, _, digest = self.pins[name]
        identity = training._identity(self.path, path)
        if (identity["bytes"], identity["mtime_ns"]) != (size, mtime_ns):
            raise ValueError("A Compass producer file changed after it was pinned")
        stamp = self._stamp(path)
        if self.stamps.setdefault(name, stamp) != stamp:
            raise ValueError("A Compass producer file changed during planning")
        return {**identity, "path": f"data/{name}", "sha256": spool.version(digest)}

    @cached_property
    def btc_archives(self):
        def read_rows(path):
            rt.TrainingPaused.check()
            identity = self.identity(path)
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != identity["sha256"]:
                raise ValueError("A Compass BTC archive changed while checking its decision coverage")
            stream = io.BytesIO(raw)
            stream.name = path.name
            return rt.bc.read_zip(stream)

        return tuple(rt.btc_join_archives(self.path / "klines", read_rows))

    @staticmethod
    def _stamp(path):
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_ctime_ns

    def check(self, payload):
        for source in payload["inputs"]:
            if source["path"].startswith("data/"):
                name = source["path"].removeprefix("data/")
                if self._stamp(spool.beneath(self.path, name)) != self.stamps[name]:
                    raise ValueError("A Compass producer file changed during dispatch")

    def verify_payload(self, payload):
        from engine.learning.compass_producer_inputs import verify_content

        names = [source["path"].removeprefix("data/") for source in payload["inputs"]
                 if source["path"].startswith("data/")]
        verify_content(self.path, {name: self.pins[name] for name in names})


@contextmanager
def producer_routes(root, replay_module, folder, data, out, digest, calibration):
    """Register routes inside the replay child only for the round's exact producer view."""
    from tools.worker_farm import table_work

    root = spool.real_root(root)
    train = root / "logs" / "training"
    try:
        relative = data.relative_to(train).as_posix()
        if (out != train or folder != data / "klines"
                or not re.fullmatch(r"compass/[a-f0-9]{32}/producer-data", relative)
                or spool.beneath(train, relative) != data):
            raise ValueError("The Compass producer view is outside its round")
        view = ProducerView(data, digest, calibration)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"  Compass producer farm deferred ({exc}); replay stays local.", flush=True)
        yield
        return
    with ExitStack() as routes:
        routes.enter_context(route(root, replay_module, view=view))
        routes.enter_context(table_work.route(root, replay_module, view=view))
        routes.enter_context(controller.replay_route(root, replay_module, view=view))
        yield


def _inputs(root, folder, data, coin, view=None, start=None, period=None):
    # The legacy replay derives period boundaries from the full monthly index,
    # so retain the sampled asset's history. Only the separate BTC context has a bounded lookback.
    btc_paths = None
    if view is not None and start is not None:
        spans = rt.tm.year_spans(folder, coin, start)
        btc_paths = rt.btc_join_paths(view.btc_archives, [(lo, hi) for lo, hi in spans if period is None or lo == period])
    paths = sorted(rt.joined_input_paths(folder, data, coin, btc_paths=btc_paths))
    if view is not None:
        return [view.identity(path) for path in paths]
    return [training._identity(root, spool.beneath(root, path.relative_to(root).as_posix()))
            for path in paths]


def _calibration(calibration, coin):
    return rt.fs.coin_costs(calibration, coin)


def expected_paths(payload):
    coin, period = payload["coin"], payload["period"]
    if not training.SYM.fullmatch(coin) or type(period) is not int or period <= 0:
        raise ValueError("Invalid parity sample")
    return [f"{DECISIONS}/{coin}-{period}.json"]


def _digest(path):
    with gzip.open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _legacy(payload, input_root, output_root, *, data=None):
    data = input_root / "data" if data is None else data
    dest = spool.beneath(output_root, expected_paths(payload)[0])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        file = Path(scratch) / "legacy.csv.gz"
        rt.replay_coin_old((str(data / "klines"), payload["coin"], payload["start"],
                            payload["rule"], payload["strategies"], payload["cost"], payload["funding"],
                            str(data), payload["calibration"],
                            {"period": payload["period"], "cmom_rows": payload.get("cmom_rows", ())}, str(file)))
        with gzip.open(file, "rb") as stream:
            rows = sum(1 for _ in stream)
        spool.save(dest, {"rows": rows, "sha256": _digest(file)})
    return dest


def execute(kind, payload, input_root, output_root, *, proceed=None):
    with replay_work.daily_as(payload):   # The day files staged with the inputs are read as the round reads them
        return _execute(kind, payload, input_root, output_root, proceed=proceed)


def _execute(kind, payload, input_root, output_root, *, proceed=None):
    if kind not in KINDS or payload["kind"] != kind or payload["versions"] != _versions():
        raise ValueError("Parity adapter or runtime mismatch")
    input_root = training.verify_inputs(payload, input_root)
    recipe = payload["recipe"]
    training.checked_recipe(recipe["analyst"], recipe["risk"])
    original = rt.tm.settings
    try:
        # Worker execution is isolated per lease. Supply only the validated strategy inputs.
        rt.tm.settings = lambda _rule: recipe
        if proceed:
            proceed()
        _legacy(payload, input_root, output_root)
        if proceed:
            proceed()
    finally:
        rt.tm.settings = original
    return {"coin": payload["coin"], "period": payload["period"]}


def validate_result(payload, output_root, detail):
    result = spool.read(spool.beneath(output_root, expected_paths(payload)[0]))
    rows, digest = result["rows"], result["sha256"]
    if (detail != {"coin": payload["coin"], "period": payload["period"]} or type(rows) is not int or rows < 0
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ValueError("Invalid parity result")
    return result


def publish(root, payload, output_root, detail):
    result = validate_result(payload, output_root, detail)
    dest = spool.beneath(root, expected_paths(payload)[0])
    spool.save(dest, result)
    return [dest]


def _versions():
    return {"replay": rt.rs.replay_code(), "prefilter": rt.engine()}


def _gated(fn, coin, *args, **kwargs):
    # The coordinator's own parity work starts through rule_test's commit-memory gate, as its parity does.
    with rt.ADMISSION.slot(coin):
        return fn(*args, **kwargs)


def _modern(base, coin, period, store, home, cmom_rows=()):
    part = home / f"{coin}-{period}.csv.gz"
    rt._NEW_PATH((base[0], coin, *base[1:], {"store": str(store), "period": period, "cmom_rows": cmom_rows}, str(part)))
    return _digest(part)


def _distributed(original, root, base, markets, store, out, workers, *, view=None):
    folder, start, rule, strategies, cost, funding, data, calibration = base
    source = root / "data" if view is None else view.path
    if (Path(folder) != source / "klines" or Path(data) != source
            or out != root / "logs" / "training"):
        return original(base, markets, store, out, workers)
    from engine.market.input_registry import LOCAL_JOIN_FILES

    if any((Path(data) / name).is_file() for name in LOCAL_JOIN_FILES):
        return original(base, markets, store, out, workers)
    adapter = sys.modules[__name__]
    if not controller.preflight(root, adapter, KINDS)["remote"]:
        return original(base, markets, store, out, workers)
    try:
        configured = rt.tm.settings(rule)
        recipe = {name: configured[name] for name in ("analyst", "risk")}
        training.checked_recipe(recipe["analyst"], recipe["risk"])
        samples = rt.parity_sample(Path(folder), markets, start)
        versions = _versions()
        ranks = rt.tm.bt.model_entries.cmom_decisions(Path(folder), markets, start) if "cmom" in strategies else {}
        payloads = [{"kind": KINDS[0], "coin": coin, "period": period, "start": start, "rule": rule,
                     "strategies": strategies, "recipe": recipe, "versions": versions, "cost": cost,
                     "funding": funding, "calibration": _calibration(calibration, coin),
                     "inputs": _inputs(root, Path(folder), Path(data), coin, view, start, period),
                     "daily": replay_work.daily(), "cmom_rows": ranks.get(coin, ())} for coin, period in samples]
        if not payloads:
            return original(base, markets, store, out, workers)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return original(base, markets, store, out, workers)

    home = root / DECISIONS
    home.mkdir(parents=True, exist_ok=True)
    destinations = [spool.beneath(root, expected_paths(payload)[0]) for payload in payloads]
    try:
        with tempfile.TemporaryDirectory(dir=home) as scratch, ThreadPoolExecutor(1) as pool:
            local = [pool.submit(_gated, _modern, coin, base, coin, period, store, Path(scratch), ranks.get(coin, ()))
                     for coin, period in samples]
            deferred = []   # A local start deferred for memory, which run_parts reports as a failed part

            def fallback(payload):
                # Respect the same single local parity lane while peers are eligible.
                try:
                    return pool.submit(_gated, _legacy, payload["coin"], payload, root, root,
                                       **({"data": view.path} if view is not None else {})).result(),
                except rt.MemoryShort as short:
                    deferred.append(short)
                    raise

            try:
                controller.run_parts(root, adapter, payloads, stage=KINDS[0], deadline=time.time() + spool.MAX_LEASE,
                                     local=fallback, **({"data_view": view} if view is not None else {}))
            except RuntimeError:
                if deferred:   # deferred, as rule_test's own parity is: never the old way, the store stays
                    raise deferred[0] from None
                raise
            checked = []
            for payload, (coin, period), future, dest in zip(payloads, samples, local, destinations):
                expected = future.result()
                legacy = spool.read(dest)
                if expected != legacy["sha256"]:
                    # Confirm a mismatch on Worker_local before the existing gate can discard its store.
                    legacy = spool.read(fallback(payload)[0])
                month = time.strftime("%Y-%m", time.gmtime(period / 1000))
                checked.append({"coin": coin, "from": month, "rows": legacy["rows"],
                                "same": expected == legacy["sha256"]})
                print(f"  Parity {coin} from {month}: " + ("the same" if checked[-1]["same"] else "DIFFERENT"), flush=True)
            return checked
    except rt.MemoryShort:   # Deferred as rule_test's parity is, never counted as a difference
        raise
    except (OSError, RuntimeError, TypeError, ValueError, KeyError):
        return original(base, markets, store, out, workers)
    finally:
        for dest in destinations:
            dest.unlink(missing_ok=True)


@contextmanager
def route(root, replay_module, *, view=None):
    # Scope the alternate parity implementation to the ordinary replay call.
    original = replay_module.parity
    # A round's own few months (months=...) are compared here: a sample is then cheaper than its shipping.
    replay_module.parity = lambda *args, **months: (original(*args, **months) if months
                                                    else _distributed(original, root, *args, view=view))
    try:
        yield
    finally:
        replay_module.parity = original
