"""Build outcome units on workers using staged inputs and publish verified results."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import backtest as bt  # noqa: E402
import binance_candles as bc  # noqa: E402
import extra_inputs as xi  # noqa: E402
import fill_sim as fs  # noqa: E402
import outcomes as ot  # noqa: E402
import replay_store as rs  # noqa: E402
import rule_test as rt  # noqa: E402
import train_entry_model as tm  # noqa: E402
from config import DEFAULTS, EXIT_RULES  # noqa: E402
from workers import spool  # noqa: E402

KINDS = ("outcomes",)   # Shortcut: replay units (rs.coin_trades) plan and write in one function; add once split
SYM = re.compile(r"^[A-Z0-9]{2,30}$")
MONTH = re.compile(r"^\d{4}-\d{2}$")
KEY = re.compile(r"^[0-9a-f]{20}$")


def versions() -> Dict[str, Any]:
    """The code a unit depends on; the unit keys hold it too, this only gives a clearer refusal."""
    return {"outcomes": ot.ENGINE, "prefilter": rt.engine(), "trade_code": rs.fingerprint(),
            "strategies": list(rt.STRATEGIES)}


_files = rs.market_files


def _bases(sym: str, analyst: Dict[str, Any], risk: Dict[str, Dict[str, Any]], cost: float, funding: float) -> Dict[str, str]:
    """outcomes.coin's base keys."""
    return {n: rs.base_key({"analyst": analyst, "risk": r}, n, cost, funding,
                           f"outcomes-{ot.ENGINE}-{rt.engine()}-{','.join(rt.STRATEGIES)}") for n, r in risk.items()}


def _no_daily() -> None:
    if os.environ.get(bc.DAILY) == "1":   # the round never reads the daily files; a unit made with them is another unit
        raise RuntimeError("DAILY=1 is set: outcome units are made without the daily files")


def checked_recipe(analyst, risk):
    """Keep the replay and outcome key fields and reject unknown or credential-shaped fields."""
    risk_fields = set(DEFAULTS["risk"]) | {"exit_rule"} | {field for rule in EXIT_RULES.values() for field in rule}
    modes = {*EXIT_RULES, *rt.STRATEGIES, "breakout", "accel", "trend_long", "trend_short", "ema", "ema5",
             "bounce", "snapback", "atr", "pct", "auto", "fixed", "1H", "15m", "5m"}
    if set(analyst) - set(DEFAULTS["analyst"]) or set(risk) - risk_fields:
        raise ValueError("Training recipe includes an unapproved field")

    def safe(value):
        if isinstance(value, dict):
            return all(isinstance(k, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", k)
                       and not re.search(r"secret|token|password|credential|api|settings|key", k, re.I)
                       and safe(v) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return len(value) <= 64 and all(safe(v) for v in value)
        if isinstance(value, str):
            return value in modes
        return value is None or isinstance(value, (int, float)) and math.isfinite(value)

    if not safe(analyst) or not safe(risk):
        raise ValueError("Training recipe contains a value unsuitable for workers")


def cost_inputs(cal, sym):
    """Copy only the numeric cost aggregates required by Costs.at, with the given coin's spread."""
    fields = ("default_half_spread_bps", "k", "fee_taker_bps", "fee_maker_bps", "size_usd")
    costs = {field: float(cal[field]) for field in fields}
    costs["volume_assumed"] = fs.uses_starter(cal, sym)
    half = cal["half_spread_bps"].get(fs.base(sym))
    costs["half_spread_bps"] = {} if half is None else {fs.base(sym): float(half)}
    return costs


def _scope_id(scope):
    return spool.digest({k: v for k, v in scope.items() if k != "id"})


def check_scope(root, payload):
    scope = payload.get("outcome_scope")
    if not scope or scope != ot.load_scope(Path(root)) or payload.get("sym") not in scope["ranked"]:
        raise ValueError("Outcome scope is missing, changed, or does not include this coin")


def plan_outcomes(root: Path, *, scope=None, data_view=None) -> List[Dict[str, Any]]:
    """One JSON-ready payload per coin with units the store lacks; [] when the store is whole. The units, names and
    keys are outcomes.coin's (shortcut: its loop is mirrored here; the golden test catches a drift; split coin() into
    plan and make if it changes often)."""
    root = Path(root)
    current = ot.load_scope(root)
    if scope is not None and scope != current:
        raise ValueError("Outcome plan does not match the current round scope")
    if not current or not current["ranked"]:
        return []
    _no_daily()
    train = root / "logs" / "training"
    data = root / "data" if data_view is None else data_view.path
    folder = data / "klines"
    if data_view is not None:
        from engine.learning.compass_producer_inputs import _visible, verify_content

        if _visible(data) != data_view.pins.keys():
            raise ValueError("the Compass outcome view differs from its inventory")
        verify_content(data, data_view.pins)
    window = set(current["window"])
    missing = ot._scope_missing(folder, current)
    risk, home = ot.scope_rules(current), train / ot.HOME
    analyst = tm.settings("cow_milker")["analyst"]
    cal = fs.load(train)
    out = []
    ranks = ot.outcome_ranks(folder, current)
    for sym in current["ranked"]:
        if sym in missing:
            continue   # The native outcome receipt reports missing selected inputs.
        files = _files(folder, sym)
        src = rs.signal_sources(data, sym)
        base = _bases(sym, analyst, risk, ot.COST, ot.FUNDING)
        whole = {time.strftime("%Y-%m", time.gmtime(start / 1000)) for start, _f in files["1m"]}
        units: List[dict] = []
        stamps = {}
        if data_view is not None:
            try:
                for _, path in files["1m"] + files["far"]:
                    identity = data_view.identity(path)
                    stamps[path] = [identity["bytes"], identity["mtime_ns"], identity["sha256"]]
            except spool.UnsafeName as error:   # this coin stays here; the others still go to the PCs
                print(f"  {sym} stays on this PC: {error}", flush=True)
                continue
        for lo, hi in tm.year_spans(folder, sym, bc.month_ms(ot.START)):
            for u in rs.units(lo, hi):
                if u[0] not in whole:
                    continue   # A partial append has its own validated admission and unit index.
                names = [n for n in risk if n in ot.FULL or bc.month_ms(u[0]) in window]
                if not names:
                    continue
                signature = rs.unit_inputs(u[1:], (u,), files, src, stamps=stamps)[u]
                keys = {n: rs.unit_key(base[n], "outcomes", (u[1], u[2]), u, files, None, None, signature,
                                       cmom_rows=ranks.get(sym, ())) for n in names}
                todo = {n: k for n, k in keys.items() if not ot._unit_ready(ot.unit_path(home, sym, n, u, k))}
                if todo:
                    units.append({"unit": list(u), "keys": todo})
        if units:
            paths = rs.period_paths(folder, data, sym, files, [u["unit"][1:] for u in units], src)
            try:
                inputs = [data_view.identity(p) if data_view is not None else _identity(root, p) for p in paths]
            except spool.UnsafeName as error:
                print(f"  {sym} stays on this PC: {error}", flush=True)
                continue
            names = sorted({n for u in units for n in u["keys"]})
            for n in names:
                checked_recipe(analyst, risk[n])
            out.append({"kind": "outcomes", "sym": sym, "versions": versions(), "analyst": analyst,
                        "outcome_scope": current, "cmom_rows": ranks.get(sym, ()),
                        "risk": {n: risk[n] for n in names}, "cost": ot.COST, "funding": ot.FUNDING,
                        "calibration": cost_inputs(cal, sym), "units": units,
                        "inputs": inputs})
    return out


def _identity(root: Path, p: Path) -> Dict[str, Any]:
    st = spool.io_path(p).stat()
    return {"path": p.relative_to(root).as_posix(), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def _inside(base: Path, rel: str) -> Path:
    """base/rel, refused when rel is absolute or leaves base."""
    if not rel or rel.startswith(("/", "\\")) or ":" in rel or ".." in Path(rel).parts:
        raise ValueError(f"unsafe path {rel!r}")
    p = spool.io_path(base / rel).resolve()
    if not spool.io_path(p, extended=True).is_relative_to(spool.io_path(base.resolve(), extended=True)):
        raise ValueError(f"path {rel!r} leaves {base}")
    return spool.io_path(p)


def _check(payload: Dict[str, Any]) -> None:
    if payload.get("kind") not in KINDS:
        raise ValueError(f"unknown kind {payload.get('kind')!r}")
    if not SYM.match(str(payload.get("sym"))):
        raise ValueError(f"bad coin {payload.get('sym')!r}")
    scope = payload.get("outcome_scope")
    if (not isinstance(scope, dict) or scope.get("schema") != 1 or scope.get("id") != _scope_id(scope)
            or not isinstance(scope.get("ranked"), list) or not 1 <= len(scope["ranked"]) <= 50
            or payload["sym"] not in scope["ranked"] or not isinstance(scope.get("window"), list)):
        raise ValueError("Invalid or off-scope outcome request")
    for u in payload["units"]:
        if not MONTH.match(str(u["unit"][0])) or not all(KEY.match(str(k)) for k in u["keys"].values()):
            raise ValueError(f"bad unit {u['unit']!r}")
        if set(u["keys"]) - set(payload["risk"]):
            raise ValueError("a unit names a variant without its risk settings")
        if set(u["keys"]) - set(ot.FULL) and bc.month_ms(u["unit"][0]) not in scope["window"]:
            raise ValueError("Outcome unit is outside the ranked scope's month window")


def stage_inputs(root: Path, payload: Dict[str, Any], input_root: Path) -> Path:
    """Copy the payload's exact files below input_root, size and mtime_ns kept; refused when a source changed since
    the plan (plan again). input_root is new or empty."""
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
        os.utime(dst, ns=(st.st_atime_ns, st.st_mtime_ns))   # the unit key reads name, size and mtime_ns
    verify_inputs(payload, input_root)
    return input_root


def verify_inputs(payload: Dict[str, Any], input_root: Path) -> Path:
    """input_root holds exactly the payload's files, each with its planned size and mtime_ns: nothing more (a stray
    candle file would be read), nothing less."""
    want = {f["path"]: (f["bytes"], f["mtime_ns"]) for f in payload["inputs"]}
    # Scan the entire tree in extended form, including unexpected long paths.
    scan = spool.io_path(input_root, extended=True)
    got = {}
    for p in scan.rglob("*"):
        if p.is_file():
            st = p.stat()
            got[p.relative_to(scan).as_posix()] = (st.st_size, st.st_mtime_ns)
    if got != want:
        extra, missing = sorted(set(got) - set(want)), sorted(set(want) - set(got))
        changed = sorted(k for k in set(got) & set(want) if got[k] != want[k])
        raise RuntimeError(f"staged inputs differ: extra {extra[:3]}, missing {missing[:3]}, changed {changed[:3]}")
    longest = max((1 + spool.windows_path_units(name) for name in want), default=0)
    return spool.io_path(input_root, longest=longest)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def expected_paths(payload: Dict[str, Any]) -> List[str]:
    """Every unit file the worker writes, relative to output_root (and to the store when published)."""
    return sorted(ot.unit_path(Path(), payload["sym"], n, tuple(u["unit"]), k).as_posix()
                  for u in payload["units"] for n, k in u["keys"].items())


def execute(kind: str, payload: Dict[str, Any], input_root: Path, output_root: Path, *, proceed=None) -> Dict[str, Any]:
    """The worker: make the payload's units from the staged inputs into output_root (new or empty, never the store)."""
    _no_daily()
    _check(payload)
    if kind != payload["kind"]:
        raise ValueError(f"kind {kind!r} for a {payload['kind']!r} payload")
    if payload["cost"] != ot.COST or payload["funding"] != ot.FUNDING:
        raise ValueError("Outcome cost or funding inputs changed")
    for recipe in payload["risk"].values():
        checked_recipe(payload["analyst"], recipe)
    if payload["versions"] != versions():
        raise RuntimeError(f"other code here: {versions()} vs planned {payload['versions']}")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root) or input_root.is_relative_to(output_root):
        raise ValueError("input and output roots overlap")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"{output_root} is not empty")
    input_root = verify_inputs(payload, input_root)
    sym, folder, data = payload["sym"], input_root / "data" / "klines", input_root / "data"
    risk, cal = payload["risk"], payload["calibration"]
    an = tm.AnalystConfig(**{k: v for k, v in payload["analyst"].items() if k in tm.AnalystConfig.__dataclass_fields__})
    files, src = _files(folder, sym), rs.signal_sources(data, sym)
    base = _bases(sym, payload["analyst"], risk, payload["cost"], payload["funding"])
    cmom_rows = payload.get("cmom_rows", ())
    stamps = {}
    for u in payload["units"]:   # every key first: a mismatch costs no replay
        unit = tuple(u["unit"])
        signature = rs.unit_inputs(unit[1:], (unit,), files, src, stamps=stamps)[unit]
        for n, k in u["keys"].items():
            key = rs.unit_key(base[n], "outcomes", (unit[1], unit[2]), unit, files, None, None, signature,
                              cmom_rows=cmom_rows)
            if key != k:
                raise RuntimeError(f"{sym} {unit[0]} {n}: another key from the staged inputs")
    far, made, started = None, [], time.time()
    for u in payload["units"]:
        if proceed:
            proceed()
        unit, todo = tuple(u["unit"]), u["keys"]
        got: Dict[str, List[list]] = {n: [] for n in todo}
        c1 = bc.load(folder, sym, "1m", *rs.candle_window(unit[1:]))
        if len(c1) > bt.WINDOW + 2:   # as outcomes.coin: too few candles give no trades
            far = tm.far_levels(folder, sym) if far is None else far
            got = ot.replayed(c1, an, sym, unit[1], unit[2], {n: risk[n] for n in todo}, cal, far,
                              src["funding"], src["metrics"], cmom_rows)
        del c1
        for n, k in todo.items():
            p = ot.unit_path(output_root, sym, n, unit, k)
            ot.write_unit(p, got[n], replace=False)
            made.append({"path": p.relative_to(output_root).as_posix(), "sha256": _sha(p), "bytes": p.stat().st_size})
    m = ot.peak_mb()
    return {"kind": kind, "sym": sym, "versions": payload["versions"], "outcome_scope_id": payload["outcome_scope"]["id"],
            "files": sorted(made, key=lambda f: f["path"]),
            "replayed": len(made), "seconds": round(time.time() - started, 1), "peak_ws_mb": m["ws"],
            "peak_private_mb": m["private"]}


def validate_result(payload: Dict[str, Any], output_root: Path, result: Dict[str, Any]) -> None:
    """Verify every file before accepting any unit."""
    _check(payload)
    if (result.get("kind") != "outcomes" or result.get("sym") != payload["sym"]
            or result.get("versions") != payload["versions"]
            or result.get("outcome_scope_id") != payload["outcome_scope"]["id"]):
        raise RuntimeError("the result is not this payload's")
    if payload["versions"] != versions():
        raise RuntimeError("the controller's code changed since the plan: plan again")
    if sorted(file["path"] for file in result["files"]) != expected_paths(payload):
        raise ValueError("unplanned file or incomplete result")
    for f in result["files"]:
        src = _inside(output_root, f["path"])
        if src.stat().st_size != f["bytes"] or _sha(src) != f["sha256"]:
            raise RuntimeError(f"{f['path']}: sha256 differs from the worker's")
        ot.read_unit(src)


def publish(root: Path, payload: Dict[str, Any], output_root: Path, result: Dict[str, Any]) -> List[Path]:
    """Publish immutable outcome units. The ordinary outcome pass prunes older variants."""
    output_root = Path(output_root)
    check_scope(root, payload)
    validate_result(payload, output_root, result)
    home, done = Path(root) / "logs" / "training" / ot.HOME, []
    for f in result["files"]:
        src, dst = _inside(output_root, f["path"]), _inside(home, f["path"])
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="write-", dir=dst.parent) as tmp:
            copy = Path(tmp) / dst.name
            shutil.copyfile(src, copy)
            try:
                os.link(copy, dst)
            except FileExistsError:
                continue
            done.append(dst)
    return done


def run_local(root: Path, work: Path, *, scope=None) -> Dict[str, Any]:
    """The whole path on one PC (the controller's fallback and the golden test): plan, stage, execute, publish."""
    work, tally = Path(work), {"payloads": 0, "published": 0}
    for i, p in enumerate(plan_outcomes(root, scope=scope)):
        p = json.loads(json.dumps(p))   # what goes over the wire
        inp, outp = work / f"{i}_{p['sym']}" / "in", work / f"{i}_{p['sym']}" / "out"
        stage_inputs(root, p, inp)
        tally["payloads"] += 1
        tally["published"] += len(publish(root, p, outp, execute(p["kind"], p, inp, outp)))
    return tally
