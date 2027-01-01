"""Run walk-forward fold fits (LightGBM and non-LightGBM) from a bounded, shared numeric snapshot."""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools import manifest
from state import durable_replace
from tools.worker_farm import spool as sf

KINDS = ("walk_forward_fold",)
CACHE = "logs/training/walk_forward_models"
STAGE_SECONDS = 120
MAX_RAW_BYTES = 768 * 1024**2
MAX_BUNDLE_BYTES = 256 * 1024**2
MAX_MODEL_BYTES = 32 * 1024**2
_HASH = re.compile(r"[0-9a-f]{64}")
_MONTH = re.compile(r"20\d\d-(?:0[1-9]|1[0-2])")
_PREVIOUS_WALK = "0d846687e8d9f785962ee67beb8cd3f84df377f9b72778d0c82229a9a4016451"
_B193_WALK = "44fd8c4bd9d3b3f69ff99735945fc1b00172441710d9f5d006a2ee2c56821f0f"
_B222_WALK = "24d10189c98d7033d671646340d3a3ad0e5c821ef45975ca3db589038f470228"
_B293_WALK = "d4001576e18d12ffe10545fd66a4d9c7da98af4c3f2d3590d0b8631e66c48fd2"
_PREVIOUS_BOOSTERS = "88aa27b8d5317569c51c988a48f428a3698c6c4ac75ea1724de034705260f975"
_B193_BOOSTERS = "3320f9e10e86ce9a3ba414c1538f9e793901e1da513912c2ae47d99290cdcdb4"
_B219_BOOSTERS = "d9863644f3ef09572ceb7607ac5a56cc35a466ab864d751ba877744333872abb"
_B242B_BOOSTERS = "4075bfe4b145f44b823995ca69ab1390f68996071dd221b32d0da46d1338ade7"
_B242_RECHECK_BOOSTERS = "3f4578e11e847eb016bdce0c9c121d0a0de81c655847680dada937214fad1249"
_B275_BOOSTERS = "01c633b7e4bfbc3f836feb8d371c6c54f9252eb0e46f2527f69dd6aace63b87d"
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
MAX_LIN_BYTES = 16_384


def cache_source(source, *, fold=False):
    # Changed the real-trade study, lgbr's signal rows, train and judge, and re-check
    # Answers check, and kept new-strategy rows out of train, fit_real_weights and recent_test: all outside
    # the fold fitters (fit_one, linear_predict). The round still sees the new code; walk-forward folds keep their recipes.
    if fold and source in (_B219_BOOSTERS, _B242B_BOOSTERS, _B242_RECHECK_BOOSTERS, _B275_BOOSTERS):
        return _PREVIOUS_BOOSTERS
    # And dispatch changes and report-only score bands preserve the original fold samples and recipes.
    # Later edits rekey as before.
    return {_B193_WALK: _PREVIOUS_WALK, _B222_WALK: _PREVIOUS_WALK, _B293_WALK: _PREVIOUS_WALK,
            _B193_BOOSTERS: _PREVIOUS_BOOSTERS}.get(source, source)


def _threads(values):
    return (isinstance(values, dict) and set(values) == set(THREAD_ENV)
            and all(isinstance(v, str) and v.isascii() and v.isdecimal() and len(v) <= 2 and int(v) > 0
                    for v in values.values()))


def versions(kind="lightgbm"):
    from tools import walk_forward as wf

    packages = manifest.packages()
    deps = {"python", "numpy", "lightgbm", wf.MODEL_PACKAGE[kind]}
    return {**{name: packages[name] for name in deps},
            "machine": platform.machine().casefold(), "params": manifest.digest(wf.ta.PARAMS),
            "walk_source": manifest.sha256(wf.ROOT / "tools" / "walk_forward.py"),
            "boosters_source": manifest.sha256(wf.ROOT / "tools" / "boosters.py")}


def compatible_release(release):
    from tools import walk_forward as wf
    from tools.worker_farm.release import source_matches

    env = versions()
    packages = manifest.packages()
    dependencies = release.get("dependencies", {})
    files = release.get("files", {})
    # Moved the sources behind shims: compare the member at the resolved path, as booster_work does
    return (release.get("python_version") == env["python"]
            and source_matches(wf.ROOT, files, "tools/walk_forward.py", env["walk_source"])
            and source_matches(wf.ROOT, files, "tools/boosters.py", env["boosters_source"])
            and all(env[name] and dependencies.get(name) == env[name] for name in ("numpy", "lightgbm"))
            and all(dependencies.get(name) == version for name in ("catboost", "xgboost")
                    if (version := packages[name])))


def _check(payload):
    from tools import walk_forward as wf

    model_kind = payload.get("model_kind", "lightgbm")
    if payload.get("kind") not in KINDS or model_kind not in wf.MODEL_SUFFIX or not _MONTH.fullmatch(str(payload.get("month"))):
        raise ValueError("Invalid walk-forward fold kind or month")
    threads = payload.get("threads", {})
    if not (_threads(threads) if model_kind == "lin" else threads == {}):
        raise ValueError("Invalid walk-forward fold thread pins")
    if not all(_HASH.fullmatch(str(payload.get(k))) for k in ("sample", "recipe", "bundle_id", "bundle_sha256")):
        raise ValueError("Invalid walk-forward fold identity")
    inputs = payload["inputs"]
    bundle = f"{CACHE}/inputs/{payload['bundle_id']}.npz"
    if (len(inputs) != 1 or inputs[0]["path"] != bundle or type(inputs[0]["bytes"]) is not int
            or not 0 < inputs[0]["bytes"] <= MAX_BUNDLE_BYTES or type(inputs[0]["mtime_ns"]) is not int):
        raise ValueError("Invalid walk-forward bundle")


def expected_paths(payload):
    from tools import walk_forward as wf

    _check(payload)
    model_kind = payload.get("model_kind", "lightgbm")
    name = manifest.digest([payload["sample"], payload["recipe"]])
    return [f"{CACHE}/{payload['month']}_{model_kind}_{name}{wf.MODEL_SUFFIX[model_kind]}"]


def prepare(root, cache, X, y, ts, folds, frozen_only, inputs, status, *, kinds=("lightgbm",), threads=None):
    """Only missing fits. All payloads name the same bundle, with each row placed in original table order."""
    import numpy as np
    from tools import walk_forward as wf

    if cache.folder.resolve() != sf.beneath(root, CACHE).resolve() or not cache.standard:
        status["reason"] = "nonstandard walk-forward cache or recipe"
        return []
    env = versions()
    if not env["lightgbm"] or not env["numpy"]:
        status["reason"] = "pinned LightGBM or NumPy unavailable"
        return []
    packages = manifest.packages()
    active = []
    for kind in kinds:
        if kind not in wf.MODEL_SUFFIX:
            continue
        if not packages.get(wf.MODEL_PACKAGE[kind]):
            continue
        if kind == "lin" and not _threads(threads):
            continue
        active.append(kind)
    status["local_backends"] = {kind: "the backend or its required thread pins are unavailable"
                                for kind in kinds if kind not in active}
    if not active:
        status["reason"] = "no worker-capable fold backends in this environment"
        return []
    folds_list = list(folds)
    if frozen_only and active == ["lightgbm"]:
        folds_list = folds_list[:1]
    samples = {}
    for month, fit, val, _test in folds_list:
        samples[month] = inputs[month] = cache.inputs(X, y, ts, fit, val, None)
    union, missing, present = np.zeros(len(ts), dtype=bool), [], 0
    for kind in active:
        for month, fit, val, _test in folds_list:
            sample = samples[month]
            if cache.path(kind, month, sample).is_file():
                present += 1
            else:
                missing.append((month, kind, sample))
                union |= fit | val
            if kind == "lightgbm" and frozen_only:
                break
    status.update(present_before=present, missing_folds=len(missing))
    if not missing:
        status["reason"] = "no missing default LightGBM folds" if active == ["lightgbm"] else "no missing walk-forward folds"
        return []
    count = int(union.sum())
    raw_bytes = count * (X.shape[1] * X.dtype.itemsize + y.dtype.itemsize + ts.dtype.itemsize)
    status.update(sample_rows=count, raw_bytes=raw_bytes)
    if raw_bytes > MAX_RAW_BYTES:
        status["reason"] = "numeric sample exceeds the memory budget"
        return []
    bundle_id = manifest.digest(missing)
    relative = f"{CACHE}/inputs/{bundle_id}.npz"
    bundle = sf.beneath(root, relative)
    status["bundle_reused"] = bundle.is_file()
    if not sf.ready_bundle(bundle):
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
            draft = Path(temp) / "folds.npz"
            np.savez_compressed(draft, X=X[union], y=y[union], ts=ts[union])
            if draft.stat().st_size > MAX_BUNDLE_BYTES:
                status.update(reason="numeric bundle exceeds the transfer budget", bundle_bytes=draft.stat().st_size)
                return []
            durable_replace(draft, bundle)
    st = bundle.stat()
    status["bundle_bytes"] = st.st_size
    if not 0 < st.st_size <= MAX_BUNDLE_BYTES:
        status["reason"] = "numeric bundle exceeds the transfer budget"
        return []
    common = {"kind": KINDS[0], "bundle_id": bundle_id, "bundle_sha256": sf.sha(bundle),
              "inputs": [{"path": relative, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}]}
    backend_versions = {kind: versions(kind) for kind in active}
    payloads = []
    for month, kind, sample in missing:
        item = {**common, "recipe": cache.recipes[kind], "month": month, "sample": sample,
                "versions": backend_versions[kind]}
        if kind != "lightgbm":
            item["model_kind"] = kind
        if kind == "lin":
            item["threads"] = dict(threads)
        payloads.append(item)
    return payloads


def _bundle(payload, root):
    import numpy as np

    source, = payload["inputs"]
    path = sf.beneath(root, source["path"])
    st = path.stat()
    if (st.st_size, st.st_mtime_ns) != (source["bytes"], source["mtime_ns"]) or sf.sha(path) != payload["bundle_sha256"]:
        raise ValueError("Walk-forward snapshot changed since planning")
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (sorted(i.filename for i in entries) != ["X.npy", "ts.npy", "y.npy"]
                    or sum(i.file_size for i in entries) > MAX_RAW_BYTES + 4096):
                raise ValueError("Unbounded walk-forward snapshot or unexpected arrays")
        with np.load(path, allow_pickle=False) as data:
            return data["X"], data["y"], data["ts"]
    except BadZipFile as error:
        raise ValueError("Invalid walk-forward snapshot archive") from error


def _fit(payload, output_root, X, y, ts, proceed):
    import numpy as np
    from tools import walk_forward as wf

    path, = expected_paths(payload)
    model_kind = payload.get("model_kind", "lightgbm")
    if (payload["versions"] != versions(model_kind)
            or payload["recipe"] != wf.MonthModels(output_root / "logs/training", payload["bundle_id"]).recipes[model_kind]):
        raise ValueError("Walk-forward backend or recipe differs from the native cache")
    if not (X.dtype == np.float32 and y.dtype == np.float32 and ts.dtype == np.int64
            and ts.ndim == 1 and len(ts) and y.shape == ts.shape and X.shape == (len(ts), len(wf.ta.INPUTS))):
        raise ValueError("Invalid walk-forward feature schema or held data")
    start = wf.holdout._ms(payload["month"])
    fit, val, _ = wf.masks(ts, start, wf.month_start(start + 32 * 86_400_000))
    if min(fit.sum(), val.sum()) < wf.LEAST or wf.MonthModels.inputs(X, y, ts, fit, val, None) != payload["sample"]:
        raise ValueError("Walk-forward fit or validation rows differ from the native fold")
    proceed()
    dst = sf.beneath(output_root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if model_kind == "lightgbm":
        model = wf.ta.fit_booster(X, y, fit, val)
        proceed()
        model.save_model(str(dst), num_iteration=model.best_iteration)
    else:
        _, _, save, _ = wf.boosters.fit_one(model_kind, X, y, fit, val, ts)
        proceed()
        save(dst.with_suffix(""))
    return {"kind": payload["kind"], "month": payload["month"], "sample": payload["sample"],
            "versions": payload["versions"], "files": [{"path": path, "sha256": sf.sha(dst), "bytes": dst.stat().st_size}]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    threads = payload.get("threads") or {}
    if threads:
        if payload.get("model_kind") != "lin" or not _threads(threads):
            raise ValueError("Invalid walk-forward fold thread pins")
        if "numpy" in sys.modules and any(os.environ.get(k) != v for k, v in threads.items()):
            raise ValueError("NumPy is already initialized with different thread pins")
        os.environ.update(threads)
    _check(payload)
    if (kind != payload["kind"] or payload["versions"] != versions(payload.get("model_kind", "lightgbm"))
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible walk-forward worker or staging paths")
    proceed = proceed or (lambda: None)
    proceed()
    return _fit(payload, Path(output_root), *_bundle(payload, input_root), proceed)


def _validate_model(path, model_kind="lightgbm"):
    from tools import walk_forward as wf

    if model_kind in ("lightgbm", "lgbw", "ert"):
        import lightgbm

        try:
            model = lightgbm.Booster(model_file=str(path))
        except lightgbm.basic.LightGBMError as error:
            raise ValueError("Invalid LightGBM walk-forward model") from error
        if ((model.feature_name() != list(wf.ta.INPUTS) if model_kind == "lightgbm"
             else model.num_feature() != len(wf.ta.INPUTS)) or not 0 < model.num_trees() <= 600):
            raise ValueError("Unexpected walk-forward model schema")
    elif model_kind == "xgb":
        import xgboost as xgb

        model = xgb.Booster(model_file=str(path))
        if model.num_features() != len(wf.ta.INPUTS) or not 0 < model.num_boosted_rounds() <= 600:
            raise ValueError("Unexpected XGBoost walk-forward model schema")
    elif model_kind == "cat":
        from catboost import CatBoostError, CatBoostRegressor

        model = CatBoostRegressor()
        try:
            model.load_model(str(path))
        except CatBoostError as error:
            raise ValueError("Invalid CatBoost walk-forward model") from error
        if len(model.feature_names_) != len(wf.ta.INPUTS) or not 0 < model.tree_count_ <= wf.boosters.ROUNDS:
            raise ValueError("Unexpected CatBoost walk-forward model schema")
    elif model_kind == "lin":
        import numpy as np

        n = len(wf.ta.INPUTS)
        try:
            with ZipFile(path) as archive:
                entries = archive.infolist()
                if sorted(f.filename for f in entries) != ["mu.npy", "sd.npy", "w.npy"] or sum(f.file_size for f in entries) > MAX_LIN_BYTES:
                    raise ValueError("Invalid linear walk-forward archive")
        except BadZipFile as error:
            raise ValueError("Invalid linear walk-forward archive") from error
        with np.load(path, allow_pickle=False) as fit:
            mu, sd, w = fit["mu"], fit["sd"], fit["w"]
        if (mu.shape != (n,) or sd.shape != (n,) or w.shape != (n + 2 + len(wf.ta.STRATEGIES),)
                or any(a.dtype.kind != "f" or not np.isfinite(a).all() for a in (mu, sd, w)) or not (sd > 0).all()):
            raise ValueError("Invalid linear walk-forward coefficients")


def validate_result(payload, output_root, detail):
    path, = expected_paths(payload)
    files = detail.get("files") or []
    if (any(detail.get(k) != payload[k] for k in ("kind", "month", "sample", "versions"))
            or len(files) != 1 or files[0].get("path") != path):
        raise ValueError("Worker result does not identify this walk-forward fold")
    src = sf.beneath(output_root, path)
    size = src.stat().st_size
    if not 0 < size <= MAX_MODEL_BYTES or size != files[0].get("bytes") or sf.sha(src) != files[0].get("sha256"):
        raise ValueError("Walk-forward worker model failed size or hash validation")
    _validate_model(src, payload.get("model_kind", "lightgbm"))


def cached(root, payload):
    return sf.beneath(root, expected_paths(payload)[0]).is_file()


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions(payload.get("model_kind", "lightgbm")):
        raise ValueError("Walk-forward controller version changed since planning")
    path, = expected_paths(payload)
    dst = sf.beneath(root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        draft = Path(temp) / dst.name
        shutil.copyfile(sf.beneath(output_root, path), draft)
        if sf.sha(draft) != detail["files"][0]["sha256"]:
            raise ValueError("Walk-forward result changed during publication")
        try:
            os.link(draft, dst)   # Atomic first publication. A second receipt cannot replace the first.
        except FileExistsError:
            return []
    return [dst]


def run_local(root, payload, X, y, ts):
    """Use the already loaded Worker_local sample through the same fit and publication checks."""
    dst = sf.beneath(root, expected_paths(payload)[0])
    if not dst.is_file():
        # Stage below the desk root to avoid repeating the cache path on Windows.
        with tempfile.TemporaryDirectory(dir=root) as temp:
            output = Path(temp)
            detail = _fit(payload, output, X, y, ts, lambda: None)
            publish(root, payload, output, detail)
    return [dst]
