"""Optuna hyperparameter search on a bounded numeric snapshot, then publish and reuse by exact key."""

from __future__ import annotations

import math
import os
import platform
import shutil
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402

from tools import manifest
from state import durable_replace
from tools.worker_farm import fold_work, spool as sf

KINDS = ("optuna_tune",)
CACHE = "logs/training/tune_fits"
SOURCES = ("tools/tune.py", "tools/walk_forward.py", "tools/boosters.py", "tools/holdout.py",
           "tools/train_all_strategies.py", "tools/train_entry_model.py", "tools/worker_farm/tune_work.py")
MAX_META_BYTES = 256 * 1024


def versions():
    from tools import tune as tn

    packages = manifest.packages()
    try:
        optuna_version = metadata.version("optuna")
    except metadata.PackageNotFoundError:
        optuna_version = None
    return {**{k: packages[k] for k in ("python", "numpy", "lightgbm")}, "optuna": optuna_version,
            "machine": platform.machine().casefold(),
            "recipe": manifest.digest([tn.ta.INPUTS, tn.ta.STRATEGIES, tn.ta.PARAMS, tn.SPACE,
                                       tn.TUNE_MONTHS, tn.LEAST, tn.SEED]),
            "sources": {file: manifest.sha256(ROOT / file) for file in SOURCES}}


def compatible_release(release):
    from tools.worker_farm.release import source_matches

    env = versions()
    deps, files = release.get("dependencies", {}), release.get("files", {})
    return (release.get("python_version") == env["python"]
            and all(env[k] and deps.get(k) == env[k] for k in ("numpy", "lightgbm", "optuna"))
            and all(source_matches(ROOT, files, name, sha) for name, sha in env["sources"].items()))


def _identity(payload):
    return manifest.digest({k: payload[k] for k in ("sample", "side", "trials", "max_minutes", "versions")})


def expected_paths(payload):
    side = payload.get("side")
    trials = payload.get("trials")
    max_minutes = payload.get("max_minutes")
    if (payload.get("kind") not in KINDS or type(side) is not int or side <= 0
            or type(trials) is not int or trials <= 0
            or type(max_minutes) not in (int, float) or not math.isfinite(max_minutes) or max_minutes <= 0
            or not all(fold_work._HASH.fullmatch(str(payload.get(k))) for k in ("sample", "bundle_sha256"))):
        raise ValueError("Invalid Optuna tune identity")
    inputs = payload["inputs"]
    bundle = f"{CACHE}/inputs/{payload['sample']}.npz"
    if (len(inputs) != 1 or inputs[0]["path"] != bundle or type(inputs[0]["bytes"]) is not int
            or not 0 < inputs[0]["bytes"] <= fold_work.MAX_BUNDLE_BYTES or type(inputs[0]["mtime_ns"]) is not int):
        raise ValueError("Invalid Optuna tune bundle")
    return [f"{CACHE}/tune_{_identity(payload)}/params.json"]


def _sample_key(X, y, ts):
    import numpy as np
    from tools import walk_forward as wf

    all_rows = np.ones(len(ts), dtype=bool)
    no_rows = np.zeros(len(ts), dtype=bool)
    return wf.MonthModels.inputs(X, y, ts, all_rows, no_rows, None)


def _prepare(root, X, y, ts, side, max_minutes, trials, *, create=True):
    import numpy as np
    from tools import walk_forward as wf

    mask = ts < side
    count = int(mask.sum())
    if not count:
        return None, "no learning-side rows for Optuna"
    raw = count * (X.shape[1] * X.dtype.itemsize + y.dtype.itemsize + ts.dtype.itemsize)
    if raw > fold_work.MAX_RAW_BYTES:
        return None, f"tune sample exceeds the memory budget ({raw:,} bytes)"
    X_sub, y_sub, ts_sub = X[mask], y[mask], ts[mask]
    sample = _sample_key(X_sub, y_sub, ts_sub)
    relative = f"{CACHE}/inputs/{sample}.npz"
    bundle = sf.beneath(root, relative)
    if not sf.ready_bundle(bundle):
        if not create:
            return None, "no saved Optuna sample"
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
            draft = Path(temp) / "sample.npz"
            np.savez_compressed(draft, X=X_sub, y=y_sub, ts=ts_sub)
            if draft.stat().st_size > fold_work.MAX_BUNDLE_BYTES:
                return None, "tune bundle exceeds the transfer budget"
            durable_replace(draft, bundle)
    st = bundle.stat()
    if not 0 < st.st_size <= fold_work.MAX_BUNDLE_BYTES:
        return None, "tune bundle exceeds the transfer budget"
    return {"kind": KINDS[0], "sample": sample, "side": int(side), "trials": int(trials),
            "max_minutes": float(max_minutes), "versions": versions(), "bundle_sha256": sf.sha(bundle),
            "inputs": [{"path": relative, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}]}, None


def _fit(payload, output_root, X, y, ts, proceed):
    import numpy as np
    from tools import tune as tn, walk_forward as wf

    meta_rel, = expected_paths(payload)
    if payload["versions"] != versions():
        raise ValueError("Optuna tune versions differ from the pinned recipe")
    if (X.dtype != np.float32 or y.dtype != np.float32 or ts.dtype != np.int64
            or ts.ndim != 1 or not len(ts) or y.shape != ts.shape
            or X.shape != (len(ts), len(tn.ta.INPUTS))
            or not (ts < payload["side"]).all()
            or _sample_key(X, y, ts) != payload["sample"]):
        raise ValueError("Invalid Optuna tune sample or held-out rows")
    proceed()
    result = tn._run_study(X, y, ts, payload["side"], payload["max_minutes"], payload["trials"], proceed=proceed)
    proceed()
    meta_path = sf.beneath(output_root, meta_rel)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    sf.save(meta_path, {"identity": _identity(payload), "result_sha256": manifest.digest(result), "result": result})
    return {"kind": KINDS[0], "identity": _identity(payload),
            "files": [{"path": meta_rel, "sha256": sf.sha(meta_path), "bytes": meta_path.stat().st_size}]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    expected_paths(payload)
    if (kind != payload["kind"]
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible Optuna tune worker or staging paths")
    if payload["versions"] != versions():
        raise ValueError("Optuna tune worker versions differ from the planned recipe")
    proceed = proceed or (lambda: None)
    proceed()
    return _fit(payload, Path(output_root), *fold_work._bundle(payload, input_root), proceed)


def _read_result(root, payload):
    meta_rel, = expected_paths(payload)
    meta_path = sf.beneath(root, meta_rel)
    if not 0 < meta_path.stat().st_size <= MAX_META_BYTES:
        raise ValueError("Unbounded Optuna tune cache")
    receipt = sf.read(meta_path)
    got = receipt.get("result")
    if (receipt.get("identity") != _identity(payload) or not isinstance(got, dict)
            or receipt.get("result_sha256") != manifest.digest(got)
            or got.get("read_until_ms") != payload["side"]
            or not isinstance(got.get("trials"), list)
            or not 1 <= len(got["trials"]) <= payload["trials"]
            or not isinstance(got.get("params"), dict)
            or not isinstance(got.get("months"), list)
            or not isinstance(got.get("usable"), bool)):
        raise ValueError("Optuna tune receipt does not match expected schema")
    return got


def validate_result(payload, output_root, detail):
    paths = expected_paths(payload)
    files = detail.get("files") or []
    if (detail.get("kind") != KINDS[0] or detail.get("identity") != _identity(payload)
            or len(files) != len(paths) or {f.get("path") for f in files} != set(paths)):
        raise ValueError("Result is not this Optuna tune")
    _read_result(output_root, payload)
    for file in files:
        src = sf.beneath(output_root, file["path"])
        if file.get("bytes") != src.stat().st_size or file.get("sha256") != sf.sha(src):
            raise ValueError("Optuna tune artifact changed after fitting")


def cached(root, payload):
    try:
        _read_result(root, payload)
        return True
    except (OSError, ValueError, RuntimeError, TypeError, KeyError):
        return False


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions():
        raise ValueError("Optuna tune controller versions changed since planning")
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
                raise ValueError("Optuna tune artifact changed during publication")
        try:
            os.rename(draft, final)
        except OSError:
            if cached(root, payload):
                return []
            raise
    return fixed


def dispatch(root, X, y, ts, side, max_minutes, trials):
    from tools.worker_farm import controller

    if not hasattr(controller, "preflight"):
        return None
    # Optuna finishes the last in-flight trial after its study timeout.
    deadline = time.time() + sf.HEAVY_LEASE
    try:
        ready = controller.preflight(root, sys.modules[__name__], KINDS)
        if not ready["remote"] and not sf.beneath(root, f"{CACHE}/inputs").is_dir():
            print(f"  Optuna tune stays local: {ready['reason']}.", flush=True)
            return None
        payload, reason = _prepare(root, X, y, ts, side, max_minutes, trials, create=ready["remote"])
        if payload and cached(root, payload):
            return _read_result(root, payload)
        if not ready["remote"]:
            return None
        if reason or payload is None or time.time() >= deadline:
            print(f"  Optuna tune stays local: {reason or 'bundle preparation used the dispatch window'}.", flush=True)
            return None

        def local(item):
            paths = [sf.beneath(root, path) for path in expected_paths(item)]
            if not cached(root, item):
                mask = ts < side
                with tempfile.TemporaryDirectory(dir=root) as temp:
                    output = Path(temp)
                    detail = _fit(item, output, X[mask], y[mask], ts[mask], lambda: None)
                    publish(root, item, output, detail)
            return paths

        controller.run_parts(root, sys.modules[__name__], [payload],
                             stage="optuna_tune", deadline=deadline, local=local)
        return _read_result(root, payload)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"  Optuna tune dispatch deferred ({type(error).__name__}).", flush=True)
        return None
