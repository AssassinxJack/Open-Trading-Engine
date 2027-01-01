"""Compute per-coin and per-window entry research partitions on remote workers."""
from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from state import atomic_write
from tools import entry_search as es
from tools import manifest, outcomes
from tools import rule_test as rt
from tools import train_entry_model as tm
from tools.worker_farm.training import SYM, _identity, _inside, _sha, verify_inputs

KINDS = ("entry_search",)
WORKERS = ("pool_lead", "worker_peer")   # never the Worker_local lane: the controller keeps its own CPU for Training
ROW_KEYS = {"score", "known", "traded", "side", "decision_ms", "regime", "unresolved"}


def versions() -> Dict[str, Any]:
    """The code a unit depends on: the engine is in its key, the recipe code in every proposal."""
    return {"engine": rt.engine(), "recipe_code": es.recipe()["code"]}


def _check(payload: Dict[str, Any]) -> None:
    if payload.get("kind") not in KINDS:
        raise ValueError(f"unknown kind {payload.get('kind')!r}")
    if not SYM.match(str(payload.get("coin"))):
        raise ValueError(f"bad coin {payload.get('coin')!r}")
    w = payload.get("window")
    if not (isinstance(w, list) and len(w) == 3 and all(type(x) is int for x in w) and w[0] < w[1] <= w[2]):
        raise ValueError("bad window")
    ids = [p.get("id") for p in payload["proposals"]]
    if not ids or len(set(ids)) != len(ids) or set(payload["units"]) != set(ids):
        raise ValueError("proposals and units do not match")
    for rel in payload["units"].values():
        if not (rel.startswith(f"logs/training/{es.HOME}/units/") and rel.endswith(".json")):
            raise ValueError(f"bad unit path {rel!r}")
        _inside(Path("."), rel)


def plan_entry(root: Path, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One JSON-ready payload per (coin, window) of the frozen plan that still lacks a unit; [] when all exist."""
    root = Path(root)
    data = es.snapshot(root)
    if data is None or not es._matches_inputs(plan, data, es.recipe()):
        raise ValueError("the B135 plan changed before dispatch")
    folder, train = root / "data" / "klines", root / "logs" / "training"
    cal = outcomes.fs.load(train)
    if manifest.digest(cal) != plan["data"]["calibration"]:
        raise ValueError("the measured calibration changed since the plan")
    out = []
    for window in plan["windows"]:
        lo, _, end = window
        for coin in plan["markets"]:
            funding = outcomes.xi.funding(root / "data", coin)
            todo = {}
            for item in plan["proposals"]:
                dst = es.unit_path(root, coin, window, item, plan["data"], funding)
                got = es.read(dst)
                if es.read(es.marker(dst)).get("reason"):   # Left out for missing candles, never sent again
                    continue
                if not ("control" in got and "candidate" in got):   # a verified pair is never sent again
                    todo[item["id"]] = (item, dst.relative_to(root).as_posix())
            if not todo:
                continue
            warm = max(item["recipe"].get("warm_ms", tm.WARM) for item, _ in todo.values())
            floor = lo - warm - tm.bc.MONTH_MS                   # what unit_path's 1m signature reads
            paths = [f for start, f in tm.bc.files(folder, coin, "1m") if floor <= start <= end]
            if any(item["recipe"]["risk"].get("sr_swing") for item, _ in todo.values()):
                paths += [f for i in ("4h", "1d") for _, f in tm.bc.files(folder, coin, i)]
            paths += [p for p in [folder / tm.bc.LISTINGS] if p.is_file()]
            paths += sorted((outcomes.xi._folder(root / "data", "fundingRate") / coin).glob(f"{coin}-fundingRate-*.zip"))
            out.append({"kind": "entry_search", "coin": coin, "window": list(window), "versions": versions(),
                        "plan_digest": manifest.digest(plan), "data": plan["data"], "calibration": cal,
                        "proposals": [item for item, _ in todo.values()],
                        "units": {pid: rel for pid, (_, rel) in todo.items()},
                        "inputs": [_identity(root, p) for p in sorted(set(paths))]})
    return out


def stage_inputs(root: Path, payload: Dict[str, Any], input_root: Path) -> Path:
    """Copy the payload's exact files below input_root (new or empty), size and mtime_ns kept; refused when a source
    changed since the plan."""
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
    return sorted(payload["units"].values())


def execute(kind: str, payload: Dict[str, Any], input_root: Path, output_root: Path, *, proceed=None) -> Dict[str, Any]:
    """The worker: the payload's partitions from the staged inputs into output_root (new or empty, never the store)."""
    _check(payload)
    if kind != payload["kind"]:
        raise ValueError(f"kind {kind!r} for a {payload['kind']!r} payload")
    if payload["versions"] != versions():
        raise RuntimeError(f"other code here: {versions()} vs planned {payload['versions']}")
    if manifest.digest(payload["calibration"]) != payload["data"]["calibration"]:
        raise RuntimeError("the calibration does not match the plan's digest")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots overlap")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"{output_root} is not empty")
    # A desktop reuses one materialized snapshot for every lease on the same inputs. partition writes its units
    # below its root, so it runs on a private copy of exactly the planned files: the shared snapshot stays as planned,
    # and a stray file already in it is neither read nor reused.
    with tempfile.TemporaryDirectory(prefix="entry-", dir=output_root.parent) as tmp:
        work = stage_inputs(input_root, payload, Path(tmp) / "inputs")
        coin, window = payload["coin"], payload["window"]
        funding = outcomes.xi.funding(work / "data", coin)
        for item in payload["proposals"]:   # every key first: a mismatch costs no replay
            rel = es.unit_path(work, coin, window, item, payload["data"], funding).relative_to(work).as_posix()
            if rel != payload["units"][item["id"]]:
                raise RuntimeError(f"{coin} {item['id']}: another unit key from the staged inputs")
        sub = {"proposals": payload["proposals"], "data": payload["data"]}
        # A coin-window the candles cannot cover is left out (named, per unit) exactly as on the Worker_local
        *_, gone = es.covered_partition(work, coin, window, sub, payload["calibration"], proceed or (lambda: None))
        left_out = {payload["units"][pid]: reason for pid, reason in gone.items()}
        files = []
        for rel in sorted(payload["units"].values()):
            src, dst = _inside(work, rel), _inside(output_root, rel)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel in left_out:   # the spool wants every planned name: this one carries only its reason
                atomic_write(dst, json.dumps({"left_out": left_out[rel]}))
            else:
                shutil.copyfile(src, dst)
            files.append({"path": rel, "sha256": _sha(dst), "bytes": dst.stat().st_size})
    return {"kind": kind, "coin": coin, "window": window, "versions": payload["versions"], "files": files,
            **({"left_out": left_out} if left_out else {})}


def _rows_ok(rows) -> bool:
    for r in rows if isinstance(rows, list) else [None]:
        if not (isinstance(r, dict) and set(r) <= ROW_KEYS and {"score", "known", "traded"} <= set(r)
                and type(r["score"]) in (int, float) and math.isfinite(r["score"]) and type(r["known"]) is bool):
            return False
        t = r["traded"]
        if t is not None and not (isinstance(t, list) and len(t) == 5 and type(t[0]) is int and type(t[1]) is int
                                  and t[0] <= t[1] and t[2] and type(t[4]) in (int, float) and math.isfinite(t[4])):
            return False
    return True


def validate_result(payload: Dict[str, Any], output_root: Path, detail: Dict[str, Any]) -> None:
    """Only the planned unit names, each with the reported sha256 and the native unit shape."""
    want = set(expected_paths(payload))
    if (detail.get("kind") != payload["kind"] or detail.get("coin") != payload["coin"]
            or detail.get("window") != payload["window"] or detail.get("versions") != payload["versions"]):
        raise RuntimeError("the result is not this payload's")
    left_out = detail.get("left_out") or {}
    if not (isinstance(left_out, dict) and set(left_out) <= want
            and all(v == f"{payload['coin']} {es.UNCOVERED}" for v in left_out.values())):
        raise ValueError("a left-out unit needs the candle-coverage reason")
    if {f.get("path") for f in detail.get("files") or []} != want:
        raise ValueError("the result names other unit files than planned")
    for f in detail["files"]:
        src = _inside(Path(output_root), f["path"])
        if _sha(src) != f["sha256"]:
            raise RuntimeError(f"{f['path']}: sha256 differs from the worker's")
        got = json.loads(src.read_bytes())
        if f["path"] in left_out:
            if got != {"left_out": left_out[f["path"]]}:
                raise ValueError(f"{f['path']}: not the left-out record")
            continue
        if not (isinstance(got, dict) and set(got) == {"control", "candidate"} and all(map(_rows_ok, got.values()))):
            raise ValueError(f"{f['path']}: not a B135 unit")


def local(root: Path, payload: Dict[str, Any]) -> List[Path]:
    """POOL_LEAD computes one part beside the desktops exactly as a desktop does, and installs it the same way."""
    with tempfile.TemporaryDirectory(prefix="entry-local-") as tmp:   # outside the bot folder: execute() refuses overlap
        out = Path(tmp) / "out"
        return publish(root, payload, out, execute(payload["kind"], payload, root, out))


def publish(root: Path, payload: Dict[str, Any], output_root: Path, detail: Dict[str, Any]) -> List[Path]:
    """Install a worker's checked units under their native keys. Every file is checked before the first one moves;
    a unit already there is left as it is."""
    validate_result(payload, output_root, detail)
    if payload["versions"] != versions():
        raise RuntimeError("the controller's code changed since the plan: plan again")
    done, left_out = [], detail.get("left_out") or {}
    for f in detail["files"]:
        dst = _inside(Path(root), f["path"])
        if f["path"] in left_out:   # The Worker_local skips these like its own
            es.marker(dst).parent.mkdir(parents=True, exist_ok=True)
            atomic_write(es.marker(dst), json.dumps({"reason": left_out[f["path"]]}))
            continue
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(dst, _inside(Path(output_root), f["path"]).read_text(encoding="utf-8"))
        done.append(dst)
    return done
