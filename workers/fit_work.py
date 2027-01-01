"""The old years' coin-months (engine/learning/fit_history.py) made on a worker PC. Training only: no key, no orders, no
internet, no settings file on the worker.

    controller:  offer(root, data, jobs, done)               # beside its own pass, from the far end of the same list
    worker:      execute("fit_history", p, input_root, output_root)   # fit_history.coin itself, on the staged files
    controller:  publish(root, p, output_root, result)       # checked, then into logs/training/fit_history

One payload is one coin and year. The round's own pass is unchanged: it reuses every part it finds and makes the rest. A
worker with other code, other market sources or another candle file refuses, and a month it cannot make fails the whole
payload: then this PC makes it and names the month itself.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from state import atomic_output  # noqa: E402
from engine.learning import compass_replay, fit_history, holdout, manifest, outcomes  # noqa: E402
from tools.worker_farm.replay_work import daily, daily_as  # noqa: E402
from tools.worker_farm.training import SYM, _identity, _inside, _sha, checked_recipe, verify_inputs  # noqa: E402

KINDS = ("fit_history",)
HOME = f"logs/training/{fit_history.HOME}"
rs, bc = outcomes.rs, outcomes.bc


def versions():
    """All code a part is made with, as its key counts it, and the row format."""
    return {"code": fit_history.code(ROOT), "rows": fit_history.ROWS}


def sources(data):
    """What the shared market files say, as one digest: a file the PCs do not get may not matter unseen."""
    got = compass_replay.Archive.market_sources(SimpleNamespace(data=Path(data)))
    return hashlib.sha256(repr(got).encode()).hexdigest()


def plan(root, data, jobs):
    """One payload per job of fit_history.prepare that still lacks a part. A month without its own file stays here."""
    root, data = Path(root), Path(data)
    if (data / compass_replay.OKX_TICKS).is_file():
        return []   # shortcut: the tick evidence is not among the files the PCs may get; add it there once it exists
    train, folder, out = root / "logs" / "training", data / "klines", []
    analyst, market = outcomes.tm.settings("cow_milker")["analyst"], None
    checked_recipe(analyst, {})
    for _, _, sym, wanted, actions, recipe, targets in jobs:
        units, bases = {}, {}
        for month, span in sorted(wanted.items()):
            if not (folder / compass_replay.minute_name(sym, month)).is_file():
                continue
            try:
                basis = fit_history.metric_basis(data, sym, month, span)
                key = fit_history.key(root, data, sym, month, span, actions, recipe, targets, basis=basis)
            except (OSError, ValueError):
                continue   # the local pass names the skipped month
            path = train / fit_history.HOME / sym / f"{month}_{key}.bin"
            if not path.is_file():
                units[month] = path.relative_to(root).as_posix()
                bases[month] = basis
        if not units:
            continue
        market = market or sources(data)
        index = [holdout._index(month) for month in units]
        near = [holdout._month(i) for i in range(min(index) - 2, max(index) + 2)]
        periods = [[holdout._ms(month), outcomes._after(month)] for month in units]
        files = rs.market_files(folder, sym)
        paths = {p for p in rs.period_paths(folder, data, sym, files, periods, {}) if "metrics" not in p.parts}
        paths.add(folder / bc.LISTINGS)
        paths.add(files["1m"][0][1])   # the coin's years count from its first month (year_spans) and cut a month in two
        paths.update(compass_replay.aux_paths(data, sym, include_metrics=False))
        paths.update(data / name for basis in bases.values() for name in basis["metrics"])
        paths |= {p for coin in (sym, "BTCUSDT") for month in near
                  if (p := folder / compass_replay.minute_name(coin, month)).is_file()}
        if not all(_public(p.relative_to(data)) for p in paths):
            continue   # a file of the coin itself that the PCs may not get: made here
        # A shared market file they may not get is left out; the digest of sources() refuses the work if it says anything.
        paths |= {p for p in compass_replay.market_paths(data) if _public(p.relative_to(data))}
        out.append({"kind": KINDS[0], "sym": sym, "versions": versions(), "analyst": analyst, "market": market, "daily": daily(),
                    "months": {month: list(wanted[month]) for month in units}, "units": units, "basis": bases, "actions": actions,
                    "recipe": recipe, "targets": targets,
                    "inputs": [{**_identity(data, p), "path": f"data/{p.relative_to(data).as_posix()}"} for p in sorted(paths)]})
    return out


def _public(name):
    from tools.worker_farm import trigger

    return trigger.generation_path(f"data/{name.as_posix()}", "inputs")


def _check(payload):
    if payload.get("kind") not in KINDS or not SYM.match(str(payload.get("sym"))):
        raise ValueError("not a coin's old months")
    if not payload["units"] or not (payload["units"].keys() == payload["months"].keys() == payload["basis"].keys()):
        raise ValueError("months and parts do not match")
    for month, rel in payload["units"].items():
        name = f"{HOME}/{payload['sym']}/{month}_"
        if (holdout._month(holdout._index(month)) != month or not rel.startswith(name)
                or not rel.endswith(".bin") or len(rel) != len(name) + 24 or not rel[len(name):-4].isalnum()):
            raise ValueError(f"bad part {rel!r}")
    checked_recipe(payload["analyst"], {})


def expected_paths(payload):
    _check(payload)
    return sorted(payload["units"].values())


def execute(kind, payload, input_root, output_root, *, proceed=None):
    """The worker: fit_history.coin for each month, on exactly the planned files, in a folder of its own."""
    _check(payload)
    if kind != payload["kind"] or payload["versions"] != versions():
        raise RuntimeError(f"other code here: {versions()} vs planned {payload['versions']}")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots overlap")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"{output_root} is not empty")
    data, files, started, before = verify_inputs(payload, input_root) / "data", [], time.time(), outcomes.ANALYST
    if sources(data) != payload["market"]:
        raise RuntimeError("the market files here say something else than the round's")
    with daily_as(payload), tempfile.TemporaryDirectory(prefix="fit-", dir=output_root.parent) as tmp:
        (Path(tmp) / "logs" / "training").mkdir(parents=True)
        outcomes.ANALYST = payload["analyst"]
        try:
            for month, span in sorted(payload["months"].items()):
                if proceed:
                    proceed()
                _, tally = fit_history.coin((tmp, str(data), payload["sym"], {month: span}, payload["actions"],
                                             payload["recipe"], payload["targets"]), expected_basis=payload["basis"])
                if tally["left"]:
                    raise ValueError(f"{payload['sym']} {tally['left']}"[:300])
                (name, _), = tally["units"].items()
                rel = payload["units"][month]
                dst = _inside(output_root, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(Path(tmp) / "logs" / "training" / name, dst)
                files.append({"path": rel, "sha256": _sha(dst), "bytes": dst.stat().st_size})
        finally:
            outcomes.ANALYST = before
            bc.KEEP = 0   # fit_history.coin kept the last minute files
            bc._KEPT.clear()
    return {"kind": kind, "sym": payload["sym"], "versions": payload["versions"], "files": files,
            "basis_sha256": manifest.digest(payload["basis"]),
            "seconds": round(time.time() - started, 1)}


def _whole(path, payload, month):
    """A part reads whole, is this coin and month, and has the round's own columns and actions."""
    import numpy as np
    from engine.decisions import round_decision, strategy_selector

    part = fit_history.read(path)
    count = len(part["ms"])
    codes = strategy_selector._round_action_codes(round_decision.actions_by_id(payload["actions"]))
    shapes = {"x": (count, len(round_decision.FEATURES)), "at": (count, len(outcomes.fs.AT)), "coin": (),
              "at_names": (len(outcomes.fs.AT),), "actions": (len(codes), 3)}
    if (any(part[name].shape != shapes.get(name, (count,)) for name in fit_history.FIELDS)
            or str(part["coin"]) != payload["sym"] or part["at_names"].tolist() != list(outcomes.fs.AT)
            or part["actions"].tolist() != [list(action) for action in sorted(codes, key=codes.get)]
            or count and not (holdout._ms(month) <= part["ms"].min() and part["ms"].max() < outcomes._after(month)
                              and 0 <= part["action"].min() and part["action"].max() < len(codes)
                              and (part["end"] > part["ms"]).all() and np.isfinite(part["fixed"]).all())):
        raise ValueError(f"{path.name}: not this coin and month's part")


def validate_result(payload, output_root, detail):
    """Every file before any part is taken."""
    if (detail.get("kind") != payload["kind"] or detail.get("sym") != payload["sym"]
            or detail.get("versions") != payload["versions"] or detail.get("basis_sha256") != manifest.digest(payload["basis"])):
        raise RuntimeError("the result is not this payload's")
    if payload["versions"] != versions():
        raise RuntimeError("the controller's code changed since the plan: plan again")
    if sorted(f["path"] for f in detail["files"]) != expected_paths(payload):
        raise ValueError("unplanned file or incomplete result")
    months = {rel: month for month, rel in payload["units"].items()}
    for f in detail["files"]:
        src = _inside(Path(output_root), f["path"])
        if src.stat().st_size != f["bytes"] or _sha(src) != f["sha256"]:
            raise RuntimeError(f"{f['path']}: sha256 differs from the worker's")
        _whole(src, payload, months[f["path"]])


def cached(root, payload):
    return all((Path(root) / rel).is_file() for rel in expected_paths(payload))


def publish(root, payload, output_root, detail):
    validate_result(payload, output_root, detail)
    data = Path(root) / "data"
    for month, span in payload["months"].items():
        if fit_history.metric_basis(data, payload["sym"], month, span) != payload["basis"][month]:
            raise ValueError(f"{payload['sym']} {month}: listing or metrics changed since dispatch")
    done = []
    for f in detail["files"]:
        dst = _inside(Path(root), f["path"])
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with atomic_output(dst) as tmp:
                shutil.copyfile(_inside(Path(output_root), f["path"]), tmp)
                if _sha(Path(tmp)) != f["sha256"]:
                    raise RuntimeError(f"{f['path']}: the result changed during publication")
            done.append(dst)
    return done


def offer(root, data, jobs, done):
    """The PCs take jobs from the far end until done is set. Whatever goes wrong here, this PC makes the parts itself."""
    from tools.worker_farm import controller

    try:
        reading = controller.validated(root)   # before profile(): a change from here on stops every lease
        farm = controller._peers_for(Path(root), sys.modules[__name__], set(KINDS))
        if isinstance(farm, str):
            print(f"  Old years: this PC alone ({farm}).", flush=True)
            return
        payloads = json.loads(json.dumps(plan(root, data, jobs)))[::-1]
        if payloads:
            # In a running round a PC works only from the round's own sealed list of input files, each checked by it. The
            # old years are the one step of a round that needs that list, so it is made here.
            manifest = farm[1]
            controller.seal_round_inputs(root, manifest, controller._generation_round(controller._training_status(root)),
                                         sorted({payload["sym"] for payload in payloads}))
            if controller._round_generation(root, manifest) == "":
                print("  Old years: this PC alone (the round's input files could not be sealed for the PCs).", flush=True)
                return
            got = controller.dispatch(root, *farm, sys.modules[__name__], payloads, hold=done.is_set, reading=reading)
            print(f"  Old years: the PCs made {got['remote_units']} coin-months.", flush=True)
    except Exception as error:   # noqa: BLE001
        print(f"  Old years: this PC alone ({type(error).__name__}: {error}).", flush=True)
