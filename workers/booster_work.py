"""Fit a pinned challenger on replay fit and validation rows, then return its typed model and gains."""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402

from tools import manifest
from state import durable_replace
from tools.worker_farm import fold_work, spool as sf

KINDS = ("booster_fit",)
SUFFIX = {"cat": ".cbm", "xgb": ".ubj", "ert": ".txt", "lin": ".npz", "lgbw": ".txt"}
OPTIONAL_PACKAGE = {"cat": "catboost", "xgb": "xgboost"}
CACHE = "logs/training/booster_fits"
SOURCES = ("tools/boosters.py", "tools/train_all_strategies.py", "tools/train_entry_model.py", "tools/walk_forward.py",
           "tools/worker_farm/fold_work.py", "tools/worker_farm/booster_work.py")
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
MAX_META_BYTES = 16_384


def versions(kind=None):
    from tools import boosters

    packages = manifest.packages()
    deps = ("python", "numpy", "lightgbm")
    if kind in OPTIONAL_PACKAGE:
        deps += (OPTIONAL_PACKAGE[kind],)
    return {**{k: packages[k] for k in deps},
            "machine": platform.machine().casefold(),
            "recipe": manifest.digest([boosters.ta.INPUTS, boosters.ta.STRATEGIES, boosters.ta.PARAMS]),
            "sources": {file: manifest.sha256(ROOT / file) for file in SOURCES}}


def compatible_release(release):
    from tools.worker_farm.release import source_matches

    env = versions()
    packages = manifest.packages()
    deps, files = release.get("dependencies", {}), release.get("files", {})
    return (release.get("python_version") == env["python"]
            and all(env[k] and deps.get(k) == env[k] for k in ("numpy", "lightgbm"))
            and all(deps.get(k) == packages[k] for k in OPTIONAL_PACKAGE.values() if packages[k])
            and all(source_matches(ROOT, files, name, sha) for name, sha in env["sources"].items()))


def _threads(values):
    return set(values) == set(THREAD_ENV) and all(isinstance(v, str) and v.isascii() and v.isdecimal()
                                                and len(v) <= 2 and int(v) > 0 for v in values.values())


def _identity(payload):
    return manifest.digest({k: payload[k] for k in ("challenger", "sample", "cut", "versions", "threads")})


def expected_paths(payload):
    kind, inputs = payload.get("challenger"), payload["inputs"]
    if (payload.get("kind") not in KINDS or kind not in SUFFIX or type(payload.get("cut")) is not int
            or payload["cut"] <= 0 or not all(fold_work._HASH.fullmatch(str(payload.get(k))) for k in ("sample", "bundle_sha256"))
            or (not _threads(payload["threads"]) if kind == "lin" else bool(payload["threads"]))):
        raise ValueError("Invalid challenger fit identity or thread pins")
    bundle = f"{CACHE}/inputs/{payload['sample']}.npz"
    if (len(inputs) != 1 or inputs[0]["path"] != bundle or type(inputs[0]["bytes"]) is not int
            or not 0 < inputs[0]["bytes"] <= fold_work.MAX_BUNDLE_BYTES or type(inputs[0]["mtime_ns"]) is not int):
        raise ValueError("Invalid challenger fit bundle")
    folder = f"{CACHE}/{kind}_{_identity(payload)}"
    return [f"{folder}/model{SUFFIX[kind]}", f"{folder}/fit.json"]


def _prepare(root, X, y, ts, fit, val, cut, kinds, threads, *, create=True):
    import numpy as np
    from tools import walk_forward as wf

    rows = fit | val
    count = int(rows.sum())
    raw = count * (X.shape[1] * X.dtype.itemsize + y.dtype.itemsize + ts.dtype.itemsize)
    if raw > fold_work.MAX_RAW_BYTES:
        return [], f"fit sample exceeds the memory budget ({raw:,} bytes)"
    sample = wf.MonthModels.inputs(X, y, ts, fit, val, None)
    relative = f"{CACHE}/inputs/{sample}.npz"
    bundle = sf.beneath(root, relative)
    if not sf.ready_bundle(bundle):
        if not create:
            return [], "no saved challenger sample"
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
            draft = Path(temp) / "sample.npz"
            np.savez_compressed(draft, X=X[rows], y=y[rows], ts=ts[rows])
            if draft.stat().st_size > fold_work.MAX_BUNDLE_BYTES:
                return [], "fit bundle exceeds the transfer budget"
            durable_replace(draft, bundle)
    st = bundle.stat()
    if not 0 < st.st_size <= fold_work.MAX_BUNDLE_BYTES:
        return [], "fit bundle exceeds the transfer budget"
    common = {"kind": KINDS[0], "cut": cut, "sample": sample, "bundle_sha256": sf.sha(bundle),
              "inputs": [{"path": relative, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}]}
    return [{**common, "challenger": kind, "versions": versions(kind), "threads": threads if kind == "lin" else {}}
            for kind in kinds], None


def _fit(payload, output_root, X, y, ts, proceed):
    import numpy as np
    from tools import boosters, walk_forward as wf

    model_rel, meta_rel = expected_paths(payload)
    if payload["versions"] != versions(payload["challenger"]):
        raise ValueError("Challenger fit versions differ from the pinned recipe")
    if not (X.dtype == np.float32 and y.dtype == np.float32 and ts.dtype == np.int64 and ts.ndim == 1 and len(ts)
            and y.shape == ts.shape and X.shape == (len(ts), len(boosters.ta.INPUTS))):
        raise ValueError("Invalid challenger sample or final-exam rows")
    fit, val, _ = wf.masks(ts, payload["cut"], payload["cut"])
    if (min(fit.sum(), val.sum()) == 0 or not (fit | val).all()
            or wf.MonthModels.inputs(X, y, ts, fit, val, None) != payload["sample"]):
        raise ValueError("Challenger fit rows differ from the planned split")
    proceed()
    _, gain, save, version = boosters.fit_one(payload["challenger"], X, y, fit, val, ts)
    proceed()
    model, meta = sf.beneath(output_root, model_rel), sf.beneath(output_root, meta_rel)
    model.parent.mkdir(parents=True, exist_ok=True)
    save(model.with_suffix(""))
    model_hash = sf.sha(model)
    sf.save(meta, {"identity": _identity(payload), "gain": gain, "version": version, "model_sha256": model_hash})
    return {"kind": KINDS[0], "identity": _identity(payload), "files": [
        {"path": model_rel, "sha256": model_hash, "bytes": model.stat().st_size},
        {"path": meta_rel, "sha256": sf.sha(meta), "bytes": meta.stat().st_size}]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    expected_paths(payload)
    if (kind != payload["kind"]
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible challenger worker or staging paths")
    threads = payload["threads"]
    if "numpy" in sys.modules and any(os.environ.get(k) != v for k, v in threads.items()):
        raise ValueError("NumPy is already initialized with different thread pins")
    os.environ.update(threads)   # This is the worker's dedicated lease process, before NumPy reads them.
    if payload["versions"] != versions(payload["challenger"]):
        raise ValueError("Challenger worker versions differ from the planned recipe")
    proceed = proceed or (lambda: None)
    proceed()
    return _fit(payload, Path(output_root), *fold_work._bundle(payload, input_root), proceed)


def _predictor(kind, model):
    from tools import boosters

    if kind == "cat":
        from catboost import CatBoostError, CatBoostRegressor

        fit = CatBoostRegressor()
        try:
            fit.load_model(str(model))
        except CatBoostError as error:
            raise ValueError("Invalid CatBoost challenger model") from error
        if len(fit.feature_names_) != len(boosters.ta.INPUTS) or not 0 < fit.tree_count_ <= boosters.ROUNDS:
            raise ValueError("Unexpected CatBoost challenger model dimensions")
        return fit.predict

    if kind == "xgb":
        import xgboost as xgb

        fit = xgb.Booster(model_file=str(model))
        if fit.num_features() != len(boosters.ta.INPUTS) or not 0 < fit.num_boosted_rounds() <= boosters.ROUNDS:
            raise ValueError("Unexpected XGBoost challenger model dimensions")
        best = (0, fit.best_iteration + 1)
        return lambda rows: fit.predict(xgb.DMatrix(rows), iteration_range=best)

    if kind != "lin":
        import lightgbm

        try:
            fit = lightgbm.Booster(model_file=str(model))
        except lightgbm.basic.LightGBMError as error:
            raise ValueError("Invalid LightGBM challenger model") from error
        if fit.num_feature() != len(boosters.ta.INPUTS) or not 0 < fit.num_trees() <= boosters.ROUNDS:
            raise ValueError("Unexpected challenger model dimensions")
        return fit.predict

    import numpy as np

    n = len(boosters.ta.INPUTS)
    try:
        with ZipFile(model) as archive:
            entries = archive.infolist()
            if sorted(f.filename for f in entries) != ["mu.npy", "sd.npy", "w.npy"] or sum(f.file_size for f in entries) > MAX_META_BYTES:
                raise ValueError("Invalid linear challenger archive")
    except BadZipFile as error:
        raise ValueError("Invalid linear challenger archive") from error
    with np.load(model, allow_pickle=False) as fit:
        mu, sd, w = fit["mu"], fit["sd"], fit["w"]
    if (mu.shape != (n,) or sd.shape != (n,) or w.shape != (n + 2 + len(boosters.ta.STRATEGIES),)
            or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (mu, sd, w)) or not (sd > 0).all()):
        raise ValueError("Invalid linear challenger coefficients")
    return lambda rows: boosters.linear_predict(rows, mu, sd, w)


def fitted(root, payload):
    """The native Fitted tuple, with prediction and final publication still performed by boosters.train."""
    from tools import boosters

    model_rel, meta_rel = expected_paths(payload)
    model, meta_path = sf.beneath(root, model_rel), sf.beneath(root, meta_rel)
    if not 0 < meta_path.stat().st_size <= MAX_META_BYTES or not 0 < model.stat().st_size <= fold_work.MAX_MODEL_BYTES:
        raise ValueError("Unbounded challenger fit cache")
    meta = sf.read(meta_path)
    gain = meta.get("gain")
    if (meta.get("identity") != _identity(payload) or meta.get("model_sha256") != sf.sha(model)
            or not isinstance(meta.get("version"), str) or not meta["version"] or not isinstance(gain, list)
            or len(gain) != len(boosters.ta.INPUTS) or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in gain)):
        raise ValueError("Challenger fit receipt does not match the typed model or gains")
    return (_predictor(payload["challenger"], model), gain,
            lambda stem: shutil.copyfile(model, Path(f"{stem}{model.suffix}")), meta["version"])


def validate_result(payload, output_root, detail):
    paths = expected_paths(payload)
    files = detail.get("files") or []
    if (detail.get("kind") != KINDS[0] or detail.get("identity") != _identity(payload)
            or len(files) != len(paths) or {f.get("path") for f in files} != set(paths)):
        raise ValueError("Result is not this challenger fit")
    fitted(output_root, payload)
    for file in files:
        src = sf.beneath(output_root, file["path"])
        if file.get("bytes") != src.stat().st_size or file.get("sha256") != sf.sha(src):
            raise ValueError("Challenger artifact changed after fitting")


def cached(root, payload):
    try:
        fitted(root, payload)
        return True
    except (OSError, ValueError, RuntimeError, TypeError, KeyError):
        return False


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions(payload["challenger"]):
        raise ValueError("Challenger controller versions changed since planning")
    paths = expected_paths(payload)
    fixed = [sf.beneath(root, path) for path in paths]
    final = fixed[0].parent
    final.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=final.parent) as temp:
        draft = Path(temp) / "fit"
        draft.mkdir()
        for file in detail["files"]:
            src = sf.beneath(output_root, file["path"])
            dst = draft / src.name
            shutil.copyfile(src, dst)
            if sf.sha(dst) != file["sha256"]:
                raise ValueError("Challenger artifact changed during publication")
        try:
            os.rename(draft, final)
        except OSError:
            if cached(root, payload):
                return []
            raise
    return fixed


def dispatch(root, X, y, ts, fit, val, cut, skip):
    from tools.worker_farm import controller

    packages = manifest.packages()
    pending = [kind for kind in SUFFIX if kind not in skip
               and (kind not in OPTIONAL_PACKAGE or packages[OPTIONAL_PACKAGE[kind]])]
    if not pending or not hasattr(controller, "preflight"):
        return {}
    threads = {k: os.environ.get(k) for k in THREAD_ENV}
    if "lin" in pending and not _threads(threads):
        print("  Linear challenger stays local: Worker_local BLAS threads are not pinned.", flush=True)
        pending.remove("lin")
    if not pending:
        return {}
    seconds = sf.HEAVY_LEASE if {"cat", "xgb"}.intersection(pending) else fold_work.STAGE_SECONDS
    deadline, payloads = time.time() + seconds, []
    try:
        ready = controller.preflight(root, sys.modules[__name__], KINDS)
        if not ready["remote"] and not sf.beneath(root, f"{CACHE}/inputs").is_dir():
            print(f"  Challenger fits stay local: {ready['reason']}.", flush=True)
            return {}
        payloads, reason = _prepare(root, X, y, ts, fit, val, cut, pending, threads, create=ready["remote"])

        def local(payload):
            paths = [sf.beneath(root, path) for path in expected_paths(payload)]
            if not cached(root, payload):
                rows = fit | val
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    output = Path(temp)
                    detail = _fit(payload, output, X[rows], y[rows], ts[rows], lambda: None)
                    publish(root, payload, output, detail)
            return paths

        if ready["remote"] and not reason and time.time() < deadline:
            controller.run_parts(root, sys.modules[__name__], payloads, stage="booster_fit", deadline=deadline, local=local)
        elif ready["remote"]:
            print(f"  Challenger fits stay local: {reason or 'bundle preparation used the dispatch window'}.", flush=True)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"  Challenger dispatch deferred ({type(error).__name__}).", flush=True)
    got = {}
    for payload in payloads:
        try:
            got[payload["challenger"]] = fitted(root, payload)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError):
            pass   # The existing trainer fits any missing challenger locally.
    return got
