"""Use workers to fit missing historical LightGBM models from the staged rows for each month."""
from __future__ import annotations

import os
import platform
import re
import shutil
import tempfile
import time
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools import manifest
from state import durable_replace
from tools.worker_farm import spool as sf

KINDS = ("selector_fit",)
CACHE = "logs/training/selector/walk_forward_models"
BUDGET_S = 20 * 60
MAX_RAW_BYTES = 768 * 1024**2      # as fold_work: the numeric sample a month may stage
MAX_BUNDLE_BYTES = 256 * 1024**2
MAX_MODEL_BYTES = 32 * 1024**2
_HASH = re.compile(r"[0-9a-f]{64}")
_MONTH = re.compile(r"20\d\d-(?:0[1-9]|1[0-2])")
# Audited orchestration-only revisions keep the identity of the source they replace (rows, features, masks and
# fit unchanged), so the selector's cached fits, signature and policy schema stay valid. Any later edit rekeys.
ALIASES = {
    "tools/strategy_selector.py": {
        "078f7eaebde8b2f833b4f943b15f6fb6a6cf3c3ec3de3e1770acf93a092ccdcc":
        "cf57e04560a4ce271417ac4c87dad6c2d462f8e1efddd347c8a99776fd6ef24d",
        # Reports existing selector decisions and adds historical looks.
        "525af9e3ed01121f0b632a67865b99e62f1535d4f1218928b9bcf264c98a732f":
        "f4eebe1ff2dc1884b8ef07973682f80b6cd1d00d741acb5eba863550d54e0c0f",
        # _fit_inputs reads the frozen job's copy; rows, features, masks and fit unchanged.
        "8fa3a8e7e8cad3d943e8862578b6967c2aed055279590da4f9d2db27e5ab7ee4":
        "182462392c6b3bdd4e132e7a9f54e9840f2dca51f5ff8de2f10fd1fa5042f53c",
    },
    "tools/adaptive_exit.py": {"6e636af12da1f0348eeb1a084b51ad87cd116d3d74515c6bde823a8d56564fcb":
                               "a4aecbd6c496b5475dbb8917dfa0cba0ca8e93e5f58994925fd4bd45ca5b2365"},
}
_CODE = ("tools/strategy_selector.py", "tools/walk_forward.py", "tools/train_all_strategies.py",
         "tools/train_entry_model.py", "tools/worker_farm/selector_work.py", "tools/worker_farm/runner.py")


def cache_source(name, sha):
    if name == "tools/walk_forward.py":
        from tools.worker_farm.fold_work import cache_source as fold_source

        return fold_source(sha)
    return ALIASES.get(name, {}).get(sha, sha)


def versions():
    packages = manifest.packages()
    return {**{name: packages[name] for name in ("python", "numpy", "lightgbm")},
            "machine": platform.machine().casefold()}


def _check(payload):
    if payload.get("kind") not in KINDS or not _MONTH.fullmatch(str(payload.get("month"))):
        raise ValueError("Invalid selector fit kind or month")
    if not all(_HASH.fullmatch(str(payload.get(k))) for k in ("sample", "recipe", "bundle_sha256")):
        raise ValueError("Invalid selector fit identity")
    inputs = payload["inputs"]
    if (len(inputs) != 1 or inputs[0]["path"] != f"{CACHE}/inputs/{payload['sample']}.npz"
            or type(inputs[0]["bytes"]) is not int or not 0 < inputs[0]["bytes"] <= MAX_BUNDLE_BYTES
            or type(inputs[0]["mtime_ns"]) is not int):
        raise ValueError("Invalid selector fit bundle")


def expected_paths(payload):
    _check(payload)
    return [f"{CACHE}/{payload['month']}_lightgbm_{manifest.digest([payload['sample'], payload['recipe']])}.txt"]


def ready(root, farm):
    """A pinned release that runs this fit as the Worker_local does (same Python, NumPy, LightGBM and code bytes), and a fresh
    POOL_LEAD or Worker_peer heartbeat on it. Checked before anything is staged.
    shortcut: a check of its own; use COO 3's shared ready check once the controller has one."""
    from tools.worker_farm import controller
    from tools.worker_farm.release import source_matches

    share, manifest_, hosts = farm
    env, deps, files = versions(), manifest_.get("dependencies") or {}, manifest_.get("files") or {}
    if manifest_.get("python_version") != env["python"] or any(deps.get(n) != env[n] or not env[n] for n in ("numpy", "lightgbm")):
        return False
    if not all(source_matches(root, files, name) for name in _CODE):
        return False
    peers = controller.roles(root)[1]   # the profile's remote workers: pool lanes under POOL_LEAD, else POOL_LEAD/Worker_peer
    return any(role in peers for role in controller.eligible(share, manifest_, hosts, time.time()))


def prepare(root, data, spans, cache, params, code, status):
    """One payload per month historical() would fit whose model is missing, each with its exact rows staged."""
    import numpy as np
    from tools import holdout
    from tools import strategy_selector as ss

    if Path(cache.folder).resolve() != (Path(root) / CACHE).resolve():
        status["reason"] = "another selector cache"
        return []
    out, present = [], 0
    for start, end in spans:
        if not ss.mature(data, start, end).any():
            continue
        month = time.strftime("%Y-%m", time.gmtime(start / 1000))
        got = ss.fit_rows(data, start, ())
        if got is None:
            continue
        x, y, t, f, v, _cal = got
        sample = cache.inputs(x, y, t, f, v, params)
        if cache.path("lightgbm", month, sample).is_file():
            present += 1
            continue
        rows = f | v
        raw = int(rows.sum()) * (x.shape[1] * x.dtype.itemsize + y.dtype.itemsize + t.dtype.itemsize + 2)
        if raw > MAX_RAW_BYTES:   # too large: fitted on the Worker_local
            status.setdefault("local_months", []).append(month)
            continue
        relative = f"{CACHE}/inputs/{sample}.npz"
        bundle = Path(root) / relative
        if not sf.ready_bundle(bundle):
            bundle.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
                draft = Path(temp) / "month.npz"
                np.savez_compressed(draft, x=x, y=y, t=t, f=f, v=v)
                if draft.stat().st_size > MAX_BUNDLE_BYTES:
                    status.setdefault("local_months", []).append(month)
                    continue
                durable_replace(draft, bundle)
        st = bundle.stat()
        out.append({"kind": KINDS[0], "month": month, "sample": sample, "recipe": cache.recipes["lightgbm"],
                    "code": code, "params": params, "bundle_sha256": sf.sha(bundle), "versions": versions(),
                    "inputs": [{"path": relative, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}]})
    status.update(present_before=present, missing=len(out))
    return out


def _bundle(payload, root):
    import numpy as np

    source, = payload["inputs"]
    path = sf.beneath(root, source["path"])
    st = path.stat()
    if (st.st_size, st.st_mtime_ns) != (source["bytes"], source["mtime_ns"]) or sf.sha(path) != payload["bundle_sha256"]:
        raise ValueError("Selector fit snapshot changed since planning")
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (sorted(i.filename for i in entries) != ["f.npy", "t.npy", "v.npy", "x.npy", "y.npy"]
                    or sum(i.file_size for i in entries) > MAX_RAW_BYTES + 8192):
                raise ValueError("Unbounded selector snapshot or unexpected arrays")
        with np.load(path, allow_pickle=False) as z:
            return z["x"], z["y"], z["t"], z["f"], z["v"]
    except BadZipFile as error:
        raise ValueError("Invalid selector snapshot archive") from error


def _fit(payload, output_root, x, y, t, f, v, proceed):
    import numpy as np
    from tools import holdout, walk_forward as wf
    from tools import strategy_selector as ss

    path, = expected_paths(payload)
    here = wf.MonthModels(Path(output_root) / "logs/training/selector", "worker", ss.FEATURES, ss.CATEGORICAL,
                          payload["code"])
    if payload["versions"] != versions() or here.recipes["lightgbm"] != payload["recipe"]:
        raise ValueError("Selector backend or recipe differs from the native cache")
    if not (x.dtype == np.float32 and x.ndim == 2 and x.shape[1] == len(ss.FEATURES) and t.dtype == np.int64
            and len(t) == len(x) == len(y) == len(f) == len(v) and f.dtype == v.dtype == np.bool_):
        raise ValueError("Invalid selector feature schema or held data")
    if wf.MonthModels.inputs(x, y, t, f, v, payload["params"]) != payload["sample"]:
        raise ValueError("Selector fit or validation rows differ from the native month")
    proceed()
    model = ss.ta.fit_booster(x, y, f, v, params=payload["params"], inputs=ss.FEATURES, categorical=ss.CATEGORICAL)
    proceed()
    dst = sf.beneath(output_root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(dst), num_iteration=model.best_iteration)
    return {"kind": payload["kind"], "month": payload["month"], "sample": payload["sample"],
            "versions": payload["versions"], "files": [{"path": path, "sha256": sf.sha(dst), "bytes": dst.stat().st_size}]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    _check(payload)
    if (kind != payload["kind"] or payload["versions"] != versions()
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible selector worker or staging paths")
    proceed = proceed or (lambda: None)
    proceed()
    return _fit(payload, Path(output_root), *_bundle(payload, input_root), proceed)


def validate_result(payload, output_root, detail):
    import lightgbm
    from tools import strategy_selector as ss

    path, = expected_paths(payload)
    files = detail.get("files") or []
    if (any(detail.get(k) != payload[k] for k in ("kind", "month", "sample", "versions"))
            or len(files) != 1 or files[0].get("path") != path):
        raise ValueError("Worker result does not identify this selector month")
    src = sf.beneath(output_root, path)
    size = src.stat().st_size
    if not 0 < size <= MAX_MODEL_BYTES or size != files[0].get("bytes") or sf.sha(src) != files[0].get("sha256"):
        raise ValueError("Selector worker model failed size or hash validation")
    model = lightgbm.Booster(model_file=str(src))
    if model.feature_name() != list(ss.FEATURES) or not 0 < model.num_trees() <= 600:
        raise ValueError("Unexpected selector model schema")


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions():
        raise ValueError("Selector controller version changed since planning")
    path, = expected_paths(payload)
    dst = sf.beneath(root, path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        draft = Path(temp) / dst.name
        shutil.copyfile(sf.beneath(output_root, path), draft)
        if sf.sha(draft) != detail["files"][0]["sha256"]:
            raise ValueError("Selector result changed during publication")
        try:
            os.link(draft, dst)   # atomic first publication: a second receipt cannot replace the first
        except FileExistsError:
            return []
    return [dst]


def cached(root, payload):
    return sf.beneath(root, expected_paths(payload)[0]).is_file()


def local(root, payload):
    """The Worker_local's own share: the same checks, fit and publication from the staged month."""
    dst = sf.beneath(root, expected_paths(payload)[0])
    if not dst.is_file():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            output = Path(temp)
            detail = _fit(payload, output, *_bundle(payload, root), lambda: None)
            publish(root, payload, output, detail)
    return [dst]


def dispatch(root, data, spans, cache, params, code):
    """Receipt of the missing month fits sent through COO 3's controller.run_parts; nothing is staged unless a ready
    POOL_LEAD/Worker_peer peer can take them. historical() then fits whatever is still missing."""
    import sys
    from tools.worker_farm import controller

    run_parts = getattr(controller, "run_parts", None)
    if run_parts is None:
        return {"mode": "local", "detail": "no shared part dispatch"}
    farm = None if os.environ.get("OKX_B175_LOCAL_ONLY") == "1" else controller.profile(root)
    if farm is None:
        return {"mode": "local", "detail": "no farm profile"}
    if not ready(root, farm):
        return {"mode": "local", "detail": "no ready POOL_LEAD/Worker_peer worker on a release with this fit"}
    started, status = time.monotonic(), {"mode": "parts", "stage": "selector_fit"}
    payloads = prepare(root, data, spans, cache, params, code, status)
    status["prep_s"] = round(time.monotonic() - started, 2)
    if payloads:
        status["run_parts"] = run_parts(root, sys.modules[__name__], payloads, stage="selector_fit",
                                        deadline=time.time() + BUDGET_S, local=lambda p: local(root, p))
    status["published"] = sum(cached(root, p) for p in payloads)
    status["elapsed_s"] = round(time.monotonic() - started, 2)
    return status
