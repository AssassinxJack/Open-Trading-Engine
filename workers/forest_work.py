"""Fit Adaptive Random Forest on a bounded numeric snapshot, then publish and reuse by exact key.
a pool desktop fits it (online_forest.first_rows, first_half); POOL_LEAD reads the forest back with River's classes only."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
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

KINDS = ("forest_fit",)
CACHE = "logs/training/forest_fits"
BUNDLES = f"{CACHE}/learning"   # Early rows only; the older inputs/ bundles held exam rows and stay on POOL_LEAD
ARRAYS = ("X", "net", "ts", "learn", "score")
# What a pickled River forest is made of; the desktop's pickle may name nothing else (_load_forest)
PLAIN = {("builtins", "dict"), ("builtins", "float"), ("builtins", "int"), ("builtins", "list"), ("builtins", "set"),
         ("builtins", "tuple"), ("collections", "defaultdict"), ("collections", "Counter"), ("functools", "partial"),
         ("random", "Random")}
RIVER = ("river.forest.", "river.tree.", "river.drift.", "river.metrics.", "river.proba.", "river.stats.",
         "river._river_rust.")
SOURCES = ("tools/online_forest.py", "tools/boosters.py", "tools/train_all_strategies.py",
           "tools/train_entry_model.py", "tools/holdout.py", "tools/worker_farm/forest_work.py")
MAX_META_BYTES = 16_384
MAX_FOREST_BYTES = 256 * 1024**2


def versions():
    from tools import online_forest as of

    packages = manifest.packages()
    return {**{k: packages[k] for k in ("python", "numpy", "lightgbm", "river")},
            "machine": platform.machine().casefold(),
            "recipe": manifest.digest([of.ta.INPUTS, of.ta.STRATEGIES, of.TREES, of.SEED, of.GRACE, of.DEPTH,
                                       of.LEARN, of.SCORE, of.ta.GAP]),
            "sources": {file: manifest.sha256(ROOT / file) for file in SOURCES}}


def compatible_release(release):
    from tools.worker_farm.release import source_matches

    env = versions()
    deps, files = release.get("dependencies", {}), release.get("files", {})
    return (release.get("python_version") == env["python"]
            and all(env[k] and deps.get(k) == env[k] for k in ("numpy", "lightgbm", "river"))
            and all(source_matches(ROOT, files, name, sha) for name, sha in env["sources"].items()))


def _identity(payload):
    return manifest.digest({k: payload[k] for k in ("sample", "max_minutes", "versions")})


def expected_paths(payload):
    max_minutes = payload.get("max_minutes")
    if (payload.get("kind") not in KINDS or type(max_minutes) not in (int, float)
            or not math.isfinite(max_minutes) or max_minutes <= 0
            or not all(fold_work._HASH.fullmatch(str(payload.get(k))) for k in ("sample", "bundle_sha256"))):
        raise ValueError("Invalid forest fit identity")
    inputs = payload["inputs"]
    bundle = f"{BUNDLES}/{payload['sample']}.npz"
    if (len(inputs) != 1 or inputs[0]["path"] != bundle or type(inputs[0]["bytes"]) is not int
            or not 0 < inputs[0]["bytes"] <= fold_work.MAX_BUNDLE_BYTES or type(inputs[0]["mtime_ns"]) is not int):
        raise ValueError("Invalid forest fit bundle")
    folder = f"{CACHE}/forest_{_identity(payload)}"
    return [f"{folder}/answers.npy", f"{folder}/forest.pkl", f"{folder}/meta.json"]


def _sample_digest(*arrays):
    import numpy as np

    h = hashlib.sha256(manifest.digest([(a.dtype.str, a.shape) for a in arrays]).encode())
    for a in arrays:
        h.update(str(len(a)).encode() + b"\0")
        for start in range(0, len(a), 32_768):
            h.update(np.ascontiguousarray(a[start:start + 32_768]))
    return h.hexdigest()


def _prepare(root, X, net, ts, max_minutes, *, create=True):
    import numpy as np
    from tools import online_forest as of

    half = of.first_rows(X, net, ts)
    raw = sum(a.nbytes for a in half)
    if raw > fold_work.MAX_RAW_BYTES:
        return None, f"forest sample exceeds the memory budget ({raw:,} bytes)"
    if not len(half[2]):
        return None, "no forest sample"
    sample = _sample_digest(*half)
    relative = f"{BUNDLES}/{sample}.npz"
    bundle = sf.beneath(root, relative)
    if not sf.ready_bundle(bundle):
        if not create:
            return None, "no saved forest sample"
        bundle.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
            draft = Path(temp) / "sample.npz"
            np.savez_compressed(draft, **dict(zip(ARRAYS, half)))
            if draft.stat().st_size > fold_work.MAX_BUNDLE_BYTES:
                return None, "forest bundle exceeds the transfer budget"
            durable_replace(draft, bundle)
    st = bundle.stat()
    if not 0 < st.st_size <= fold_work.MAX_BUNDLE_BYTES:
        return None, "forest bundle exceeds the transfer budget"
    return {"kind": KINDS[0], "sample": sample, "max_minutes": float(max_minutes), "versions": versions(),
            "bundle_sha256": sf.sha(bundle),
            "inputs": [{"path": relative, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}]}, None


def _bundle(payload, root):
    import numpy as np

    source, = payload["inputs"]
    path = sf.beneath(root, source["path"])
    st = path.stat()
    if (st.st_size, st.st_mtime_ns) != (source["bytes"], source["mtime_ns"]) or sf.sha(path) != payload["bundle_sha256"]:
        raise ValueError("Forest snapshot changed since planning")
    try:
        with ZipFile(path) as archive:
            entries = archive.infolist()
            if (sorted(i.filename for i in entries) != sorted(f"{name}.npy" for name in ARRAYS)
                    or sum(i.file_size for i in entries) > fold_work.MAX_RAW_BYTES + 8192):
                raise ValueError("Unbounded forest snapshot or unexpected arrays")
        with np.load(path, allow_pickle=False) as data:
            return tuple(data[name] for name in ARRAYS)
    except BadZipFile as error:
        raise ValueError("Invalid forest snapshot archive") from error


def _fit(payload, output_root, X, net, ts, learn, score, proceed):
    import numpy as np
    from tools import online_forest as of

    ans_rel, pkl_rel, meta_rel = expected_paths(payload)
    if payload["versions"] != versions():
        raise ValueError("Forest fit versions differ from the pinned recipe")
    n_inputs = len(of.ta.INPUTS)
    if (X.dtype != np.float32 or net.dtype != np.float32 or ts.dtype != np.int64
            or learn.dtype != np.int64 or score.dtype != np.int64
            or ts.ndim != 1 or not len(ts) or net.shape != ts.shape or X.shape != (len(ts), n_inputs)
            or learn.ndim != 1 or score.ndim != 1
            or any(len(rows) and (rows.min() < 0 or rows.max() >= len(ts)) for rows in (learn, score))
            or _sample_digest(X, net, ts, learn, score) != payload["sample"]):
        raise ValueError("Invalid forest sample or held-out rows")
    proceed()
    forest, answers, carry = of.first_half(X, net, ts, learn, score, of.ta.INPUTS,
                                           time.time() + payload["max_minutes"] * 60, proceed=proceed)
    proceed()
    ans_path = sf.beneath(output_root, ans_rel)
    pkl_path = sf.beneath(output_root, pkl_rel)
    meta_path = sf.beneath(output_root, meta_rel)
    ans_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(ans_path, answers)
    with open(pkl_path, "wb") as fh:
        pickle.dump(forest, fh)
    file_hashes = {"answers.npy": sf.sha(ans_path), "forest.pkl": sf.sha(pkl_path)}
    sf.save(meta_path, {"rows": len(ts), "carry": carry, "identity": _identity(payload), "file_sha256": file_hashes})
    out_files = [ans_path, pkl_path, meta_path]
    out_rels = [ans_rel, pkl_rel, meta_rel]
    return {"kind": KINDS[0], "identity": _identity(payload),
            "files": [{"path": rel, "sha256": sf.sha(p), "bytes": p.stat().st_size}
                      for rel, p in zip(out_rels, out_files, strict=True)]}


def execute(kind, payload, input_root, output_root, *, proceed=None):
    expected_paths(payload)
    if (kind != payload["kind"]
            or Path(output_root).resolve().is_relative_to(Path(input_root).resolve())
            or Path(input_root).resolve().is_relative_to(Path(output_root).resolve())):
        raise ValueError("Incompatible forest worker or staging paths")
    if payload["versions"] != versions():
        raise ValueError("Forest worker versions differ from the planned recipe")
    proceed = proceed or (lambda: None)
    proceed()
    return _fit(payload, Path(output_root), *_bundle(payload, input_root), proceed)


def _read_result(root, payload):
    ans_rel, pkl_rel, meta_rel = expected_paths(payload)
    ans_path = sf.beneath(root, ans_rel)
    pkl_path = sf.beneath(root, pkl_rel)
    meta_path = sf.beneath(root, meta_rel)
    if (not 0 < meta_path.stat().st_size <= MAX_META_BYTES
            or not 0 < ans_path.stat().st_size <= MAX_FOREST_BYTES
            or not 0 < pkl_path.stat().st_size <= MAX_FOREST_BYTES):
        raise ValueError("Unbounded forest fit cache")
    meta = sf.read(meta_path)
    hashes = meta.get("file_sha256") or {}
    if (meta.get("identity") != _identity(payload)
            or hashes.get("answers.npy") != sf.sha(ans_path)
            or hashes.get("forest.pkl") != sf.sha(pkl_path)):
        raise ValueError("Forest fit receipt does not match artifact hashes")
    carry = meta.get("carry")
    if (not isinstance(carry, dict) or set(carry) != {"learned", "stopped", "sums", "counts"}
            or [type(v) for v in carry["sums"]] != [float, float] or [type(v) for v in carry["counts"]] != [int, int]
            or min(carry["counts"]) < 0 or carry["learned"] != sum(carry["counts"])
            or not (carry["stopped"] is None or type(carry["stopped"]) is int)):
        raise ValueError("Forest fit receipt has no valid stream state")
    import numpy as np
    ans = np.load(ans_path, allow_pickle=False)
    if ans.ndim != 1 or len(ans) != meta.get("rows"):
        raise ValueError("Forest fit array shapes do not match receipt")
    return {"answers": ans_path, "forest": pkl_path, "meta_path": meta_path}, meta


class _Forest(pickle.Unpickler):
    """A desktop's forest is rebuilt from River's own classes and plain types (PLAIN, RIVER) only."""

    def find_class(self, module, name):
        if (module, name) in PLAIN:
            return super().find_class(module, name)
        found = super().find_class(module, name) if module.startswith(RIVER) and "." not in name else None
        if isinstance(found, type) and found.__module__.startswith(RIVER):
            return found
        raise pickle.UnpicklingError(f"{module}.{name} is no part of a River forest")


def _load_forest(path):
    from river import forest

    try:
        with open(path, "rb") as fh:
            loaded = _Forest(fh).load()
    except Exception as error:  # noqa: BLE001  any refused or broken pickle: POOL_LEAD fits the forest itself
        raise ValueError(f"Forest pickle refused ({type(error).__name__})") from error
    if type(loaded) is not forest.ARFClassifier:
        raise ValueError("Forest pickle is not an Adaptive Random Forest")
    return loaded


def validate_result(payload, output_root, detail):
    paths = expected_paths(payload)
    files = detail.get("files") or []
    if (detail.get("kind") != KINDS[0] or detail.get("identity") != _identity(payload)
            or len(files) != len(paths) or {f.get("path") for f in files} != set(paths)):
        raise ValueError("Result is not this forest fit")
    _read_result(output_root, payload)
    for file in files:
        src = sf.beneath(output_root, file["path"])
        if file.get("bytes") != src.stat().st_size or file.get("sha256") != sf.sha(src):
            raise ValueError("Forest artifact changed after fitting")


def cached(root, payload):
    try:
        _read_result(root, payload)
        return True
    except (OSError, ValueError, RuntimeError, TypeError, KeyError):
        return False


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions():
        raise ValueError("Forest controller versions changed since planning")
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
                raise ValueError("Forest artifact changed during publication")
        try:
            os.rename(draft, final)
        except OSError:
            if cached(root, payload):
                return []
            raise
    return fixed


def dispatch(root, X, net, ts, max_minutes):
    """fit_stream's (forest, answers, record), from a pool desktop or, when no lease brings
    it back in time, from POOL_LEAD; None when POOL_LEAD fits the whole stream itself (fit_stream)."""
    from tools.worker_farm import controller

    if not hasattr(controller, "preflight"):
        return None
    # Learning can stop at max_minutes while scoring and publishing still have work left.
    deadline = time.time() + sf.HEAVY_LEASE
    try:
        ready = controller.preflight(root, sys.modules[__name__], KINDS)
        if not ready["remote"] and not sf.beneath(root, BUNDLES).is_dir():
            print(f"  Adaptive Random Forest stays local: {ready['reason']}.", flush=True)
            return None
        payload, reason = _prepare(root, X, net, ts, max_minutes, create=ready["remote"])
        if not (payload and cached(root, payload)):
            if not ready["remote"]:
                return None
            if reason or payload is None or time.time() >= deadline:
                print(f"  Adaptive Random Forest stays local: {reason or 'bundle preparation used the dispatch window'}.", flush=True)
                return None

            def local(item):
                paths = [sf.beneath(root, path) for path in expected_paths(item)]
                if not cached(root, item):
                    with tempfile.TemporaryDirectory(dir=root) as temp:
                        output = Path(temp)
                        publish(root, item, output, _fit(item, output, *_bundle(item, root), lambda: None))
                return paths

            controller.run_parts(root, sys.modules[__name__], [payload],
                                 stage="forest_fit", deadline=deadline, local=local)
        import numpy as np
        from tools import online_forest as of

        paths, meta = _read_result(root, payload)
        return of.second_half(_load_forest(paths["forest"]), meta["carry"],
                              np.load(paths["answers"], allow_pickle=False), net, ts)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        print(f"  Adaptive Random Forest dispatch deferred ({type(error).__name__}).", flush=True)
        return None
