"""Score cells for adaptive exits on worker computers and verify results before reuse."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))

from state import atomic_output, atomic_write
from tools import adaptive_exit as ae
from tools.worker_farm import spool as sf
from tools.worker_farm.training import _identity, _inside, _sha, verify_inputs

KINDS = ("adaptive_exit_part",)
HOME = "logs/training/adaptive_exit"
PARTS = 4                       # two workers, the controller and one spare share
BUDGET_S = 20 * 60
_CODE = ("tools/adaptive_exit.py", "tools/bootstrap.py", "tools/worker_farm/adaptive_work.py")


def versions() -> Dict[str, Any]:
    import numpy as np
    from tools.paths import BOT as root, code_bytes
    h = hashlib.sha256()
    for rel in _CODE:
        h.update(code_bytes(root, rel).replace(b"\r\n", b"\n"))
    return {"code": h.hexdigest()[:20], "numpy": np.__version__}


def _arrays(d: Dict[str, Any]):
    import numpy as np
    col = {n: j for j, n in enumerate(d["names"])}
    pool = [c for c in ae.choices() if c in col]
    tables = [sorted({c[i] for c in d["cell"]}) for i in range(3)]
    index = [{v: j for j, v in enumerate(t)} for t in tables]
    codes = np.asarray([[index[i][c[i]] for i in range(3)] for c in d["cell"]], dtype=np.int16).reshape(-1, 3)
    ms = np.ascontiguousarray(d["ms"], dtype=np.int64)
    sim = np.ascontiguousarray(d["sim"][:, [col[v] for v in pool]], dtype=np.float64)
    return ms, codes, sim, pool, tables


def _digest(ms, codes, sim) -> str:
    return hashlib.sha256(ms.tobytes() + codes.tobytes() + sim.tobytes()).hexdigest()


def _stage(root: Path, d: Dict[str, Any]) -> Tuple[str, str, List[str], List[List[str]]]:
    import numpy as np
    ms, codes, sim, pool, tables = _arrays(d)
    digest = _digest(ms, codes, sim)
    rel = f"{HOME}/stage/{digest[:20]}.npz"
    path = Path(root) / rel
    if not sf.ready_bundle(path):
        with atomic_output(path) as draft, draft.open("wb") as file:
            np.savez(file, ms=ms, codes=codes, sim=sim)
    return rel, digest, pool, tables


def parts(root: Path, d: Dict[str, Any], below_ms: Optional[int], k: int = PARTS) -> List[Dict[str, Any]]:
    """The cells learn() scores for this mask, in k shares balanced by decisions, one payload each."""
    import numpy as np
    rel, digest, pool, tables = _stage(root, d)
    mask = np.ones(len(d["ms"]), dtype=bool) if below_ms is None else d["ms"] < below_ms
    sizes = {c: len(rows) for c, rows in ae.members(d["cell"], mask).items() if len(rows) >= ae.MIN_N}
    shares: List[List[str]] = [[] for _ in range(max(1, k))]
    load = [0] * len(shares)
    for c in sorted(sizes, key=lambda c: (-sizes[c], c)):
        i = load.index(min(load))
        shares[i].append(c)
        load[i] += sizes[c]
    ver, out = versions(), []
    for cells in (sorted(s) for s in shares if s):
        body = {"kind": KINDS[0], "stage_file": rel, "data_digest": digest, "below_ms": below_ms, "cells": cells,
                "pool": pool, "tables": tables, "min_n": ae.MIN_N, "versions": ver}
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:20]
        out.append({**body, "key": key, "inputs": [_identity(Path(root), Path(root) / rel)]})
    return out


def _out(payload) -> str:
    return f"{HOME}/parts/{payload['key']}.json"


def _check(payload: Dict[str, Any]) -> None:
    if payload.get("kind") not in KINDS:
        raise ValueError(f"unknown kind {payload.get('kind')!r}")
    if not (str(payload.get("stage_file", "")).startswith(f"{HOME}/stage/") and len(str(payload.get("key"))) == 20):
        raise ValueError("bad stage file or key")
    _inside(Path("."), payload["stage_file"])


def _compute(npz: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    with np.load(npz, allow_pickle=False) as z:
        ms, codes, sim = z["ms"], z["codes"], z["sim"]
    if _digest(ms, codes, sim) != payload["data_digest"]:
        raise RuntimeError("the staged arrays are not the planned ones")
    if payload["min_n"] != ae.MIN_N:
        raise RuntimeError("another MIN_N here")
    t = payload["tables"]
    cell_of = [(t[0][a], t[1][b], t[2][c]) for a, b, c in codes.tolist()]
    below = payload["below_ms"]
    mask = np.ones(len(ms), dtype=bool) if below is None else ms < below
    found, pool = ae.members(cell_of, mask), payload["pool"]
    col = {v: j for j, v in enumerate(pool)}
    out = {}
    for c in payload["cells"]:
        rows = found.get(c) or []
        if len(rows) < ae.MIN_N:
            raise RuntimeError(f"cell {c!r} has another membership here")
        out[c] = ae.score(ms[rows], lambda v, rows=rows: sim[rows, col[v]], pool)
    return out


def stage_inputs(root: Path, payload: Dict[str, Any], input_root: Path) -> Path:
    import shutil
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
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))
    verify_inputs(payload, input_root)
    return input_root


def expected_paths(payload: Dict[str, Any]) -> List[str]:
    _check(payload)
    return [_out(payload)]


def execute(kind: str, payload: Dict[str, Any], input_root: Path, output_root: Path, *, proceed=None) -> Dict[str, Any]:
    """The worker: this payload's cell scores from the staged arrays into output_root (never the store)."""
    _check(payload)
    if kind != payload["kind"]:
        raise ValueError(f"kind {kind!r} for a {payload['kind']!r} payload")
    if payload["versions"] != versions():
        raise RuntimeError(f"other code here: {versions()} vs planned {payload['versions']}")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots overlap")
    verify_inputs(payload, input_root)
    if proceed:
        proceed()
    scores = _compute(_inside(input_root, payload["stage_file"]), payload)
    dst = _inside(output_root, _out(payload))
    dst.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(dst, json.dumps(scores, sort_keys=True, allow_nan=False))
    return {"kind": kind, "key": payload["key"], "versions": payload["versions"],
            "files": [{"path": _out(payload), "sha256": _sha(dst), "bytes": dst.stat().st_size}]}


def _valid(payload: Dict[str, Any], got: Any) -> bool:
    if not (isinstance(got, dict) and sorted(got) == sorted(payload["cells"])):
        return False
    for s in got.values():
        lows = s.get("lows") if isinstance(s, dict) else None
        if not (isinstance(lows, dict) and type(s.get("weeks")) is int and set(s) == {"weeks", "lows"}
                and set(lows) in ({"auto_bodem"}, set(payload["pool"]))
                and all(v is None or type(v) in (int, float) for v in lows.values())):
            return False
    return True


def validate_result(payload: Dict[str, Any], output_root: Path, detail: Dict[str, Any]) -> None:
    if detail.get("kind") != payload["kind"] or detail.get("key") != payload["key"] or detail.get("versions") != payload["versions"]:
        raise RuntimeError("the result is not this payload's")
    if [f.get("path") for f in detail.get("files") or []] != expected_paths(payload):
        raise ValueError("the result names other files than planned")
    src = _inside(Path(output_root), _out(payload))
    if _sha(src) != detail["files"][0]["sha256"]:
        raise RuntimeError("sha256 differs from the worker's")
    if not _valid(payload, json.loads(src.read_bytes())):
        raise ValueError("not this payload's cell scores")


def publish(root: Path, payload: Dict[str, Any], output_root: Path, detail: Dict[str, Any]) -> List[Path]:
    validate_result(payload, output_root, detail)
    dst = Path(root) / _out(payload)
    if dst.exists():
        return []
    dst.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(dst, _inside(Path(output_root), _out(payload)).read_text(encoding="utf-8"))
    return [dst]


def local(root: Path, payload: Dict[str, Any]) -> List[Path]:
    """The controller's own share: the same scores, published to the same cache."""
    _check(payload)
    dst = Path(root) / _out(payload)
    if dst.exists():
        return []
    scores = _compute(Path(root) / payload["stage_file"], payload)
    dst.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(dst, json.dumps(scores, sort_keys=True, allow_nan=False))
    return [dst]


def published(root: Path, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        got = json.loads((Path(root) / _out(payload)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return got if _valid(payload, got) else None


def cached(root: Path, payload: Dict[str, Any]) -> bool:
    return published(root, payload) is not None


def ready(root: Path, farm) -> bool:
    """A peer can take a part: the pinned release holds this adapter, and the runner byte for byte (an older
    release lacks the kind), and an POOL_LEAD or Worker_peer heartbeat is fresh on it.
    shortcut: a check of its own; use COO 3's shared ready check once the controller has one."""
    from tools.worker_farm import controller
    from tools.worker_farm.release import source_matches

    share, manifest, hosts = farm
    files = manifest.get("files") or {}
    if not all(source_matches(root, files, name) for name in (*_CODE, "tools/worker_farm/runner.py")):
        return False
    peers = controller.roles(root)[1]   # the profile's remote workers: pool lanes under POOL_LEAD, else POOL_LEAD/Worker_peer
    return any(role in peers for role in controller.eligible(share, manifest, hosts, time.time()))


def distributed_scores(root: Path, d: Dict[str, Any], below_ms: Optional[int]):
    """(scores, receipt): the cells workers and the controller published for this mask, or (None, receipt) when
    there is no farm or no shared part dispatch: learn then scores every cell itself, as before. Each pass has its
    own stage label, so the window pass's host receipt is not overwritten by the whole-window pass."""
    from tools.worker_farm import controller

    run_parts = getattr(controller, "run_parts", None)
    if run_parts is None:
        return None, {"mode": "local", "detail": "no shared part dispatch"}
    farm = None if os.environ.get("OKX_B175_LOCAL_ONLY") == "1" else controller.profile(root)
    if farm is None:
        return None, {"mode": "local", "detail": "no farm profile"}
    if not ready(root, farm):   # checked before the arrays are written: ~130 MiB for a whole window
        return None, {"mode": "local", "detail": "no ready POOL_LEAD/Worker_peer worker on a release with this adapter"}
    stage = "adaptive_exit_all" if below_ms is None else "adaptive_exit_window"
    started = time.monotonic()
    payloads = parts(root, d, below_ms)
    todo = [p for p in payloads if published(root, p) is None]
    receipt = {"mode": "parts", "stage": stage, "payloads": len(payloads), "cached": len(payloads) - len(todo),
               "prep_s": round(time.monotonic() - started, 2)}   # staging the arrays and planning the shares
    if todo:
        receipt["run_parts"] = run_parts(root, sys.modules[__name__], todo, stage=stage,
                                         deadline=time.time() + BUDGET_S, local=lambda p: local(root, p))
    receipt["elapsed_s"] = round(time.monotonic() - started, 2)
    scores = {}
    for p in payloads:
        scores.update(published(root, p) or {})
    receipt["cells_from_parts"] = len(scores)
    return scores, receipt
