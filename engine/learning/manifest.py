"""The reproducible baseline of a training round.

Every learning round writes logs/training/manifest_<YYYYMMDD-HHMM>.json just before its champion test:
  code       the round's code fingerprint (auto_train.fingerprint, B148) and a sha256 per code file
  settings   B148's hash of the analyst and risk values the replay reads (never the file, nothing shown)
  packages   the Python and package versions the round runs on
  data       the data cut-off (the newest month of 1m candles), per coin its first and last month, and a digest of the
             candle and input archive listing (names and sizes; hashing every zip would take too long)
  tables     sha256 and size of the trades table the model learned and was tested on (csv.gz, _tfm, Parquet copy)
  models     sha256 and size of the model files of that sitting (the champion in place and the challenger)
The champion test, the final exam and the walk-forward report name the manifest of their table (line()).
check() re-reads a manifest: the same code and settings, the same tables, and every model still kept somewhere under
models/ (a winner moves, so a model is found by its sha256, not by its place). C24 in tools/checks.py runs it at the
end of every round. It reads files only: no settings or key file is ever opened here, nothing trains or trades.

    .venv\\Scripts\\python.exe tools\\manifest.py --check [logs\\training\\manifest_....json]   (default: the newest)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
from tools.paths import bot_of  # noqa: E402
sys.path.insert(0, str(ROOT))
from state import atomic_write  # noqa: E402
from tools.paths import SHIM_MARKER, code_bytes, real_file  # noqa: E402

PACKAGES = ("numpy", "pandas", "pyarrow", "lightgbm", "xgboost", "catboost", "scikit-learn", "numba", "torch",
            "stable-baselines3", "river", "timesfm")
PROVISIONAL = "-provisional.zip"   # the running month's funding until its month file (download_binance)
INPUTS = ("fundingRate", "fundingrates", "metrics", "macro", "etf", "onchain", "news", "bookDepth", "coinalyze",
          "dukascopy", "Whale_alert", "m2", "dashboard_feeds")
SKIP_MODELS = ("hf-cache",)   # TimesFM's downloaded weights: their version is in packages and their folder name
CHUNK = 1 << 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        block = f.read(CHUNK)
        if block.startswith(SHIM_MARKER):   # never a move shim, always the file it forwards to
            return sha256(real_file(path))
        while block:
            h.update(block)
            block = f.read(CHUNK)
    return h.hexdigest()


def digest(inputs) -> str:
    """Content identity for the inputs to an individual step."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def table_inputs(table: Path) -> str:
    """The B151 content hashes of the CSV and its eligible Parquet copy, independent of the table's date in its name."""
    parquet = table.with_name(table.name.removesuffix(".csv.gz") + ".parquet")
    return digest([sha256(table), sha256(parquet) if parquet.is_file()
                   and parquet.stat().st_mtime_ns >= table.stat().st_mtime_ns else None])


def fit_inputs(root: Path, inputs, sources: Iterable[str], versions, *, fit_source=None) -> str:
    """Hash the inputs and code a trainer actually reads, without hashing unrelated models in a round."""
    from tools.frozen_round import code_root   # a frozen job hashes the code it runs, not the bot folder's

    paths = [code_root(root) / name for name in sources]
    hashes = [sha256(p) if p.is_file() else None for p in paths]
    return digest([inputs, versions, [fit_source(h) for h in hashes] if fit_source else hashes])


def unchanged_since(record: Dict[str, Any]) -> str:
    return "unchanged since " + time.strftime("%Y-%m-%d %H:%M", time.localtime(record["trained_s"]))


def _file(path: Path) -> Dict[str, Any]:
    return {"sha256": sha256(path), "size": path.stat().st_size}


def key(name: str) -> str:
    """A table's name without its suffixes, so trades_x.csv.gz, trades_x_tfm.csv.gz and their Parquet copies match."""
    return name.removesuffix(".csv.gz").removesuffix(".parquet").removesuffix("_tfm")


def tables_of(table: Path) -> List[Path]:
    """The table and its twins beside it: with and without TimesFM, and their Parquet copies."""
    base = key(Path(table).name)
    names = (f"{base}.csv.gz", f"{base}_tfm.csv.gz", f"{base}.parquet", f"{base}_tfm.parquet")
    return [Path(table).with_name(n) for n in names if Path(table).with_name(n).exists()]


def packages() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def data(klines: Path, extra: Optional[Path]) -> Dict[str, Any]:
    """The cut-off, each coin's first and last month of 1m candles, a digest of the candle archive's names and sizes,
    and per input folder (fundingRate/, metrics/, macro/, ...) its file count, size and newest file name.
    shortcut: names and sizes, not the bytes of every zip (that takes hours); a same-size rewrite goes unseen. Hash
    the bytes once the archive keeps dated versions.
    the daily candle files and the provisional funding files are left out: the round reads neither."""
    coins: Dict[str, List[str]] = {}
    listing = hashlib.sha256()
    for f in sorted(Path(klines).glob("*/*/*.zip")):
        if re.search(r"-\d{4}-\d{2}-\d{2}\.zip$", f.name):   # a daily file (download_binance --daily)
            continue
        listing.update(f"{f.relative_to(klines).as_posix()}\0{f.stat().st_size}\n".encode())
        if f.parent.name == "1m" and (m := re.search(r"-1m-(\d{4}-\d{2})\.zip$", f.name)):
            month = m.group(1)
            span = coins.setdefault(f.parent.parent.name, [month, month])
            span[0], span[1] = min(span[0], month), max(span[1], month)
    inputs = {}
    from engine.market.input_registry import JOINED_MARKET_FILES
    from engine.market.extra_inputs import M2_FILES

    named = set(JOINED_MARKET_FILES) | {f"m2/{name}" for name in M2_FILES.values()}
    here = sorted(p for p in Path(extra).iterdir() if p.is_dir() and p.name in INPUTS) if extra and Path(extra).is_dir() else []
    for folder in here:
        files = ([Path(extra) / name for name in named if name.startswith(folder.name + "/")
                  and (Path(extra) / name).is_file()] if folder.name in ("m2", "dashboard_feeds") else
                 [f for f in folder.rglob("*") if f.is_file() and not f.name.endswith(PROVISIONAL)])
        inputs[folder.name] = {"files": len(files), "bytes": sum(f.stat().st_size for f in files),
                               "newest": max((f.name for f in files), default=None)}
    return {"cut_off": max((s[1] for s in coins.values()), default=""), "coins": coins, "archive": listing.hexdigest(),
            "inputs": inputs}


def code_hash(root: Path, name: str) -> Optional[str]:
    """Use the round manifest's LF-normalized hash of an implementation."""
    try:
        return hashlib.sha256(code_bytes(root, name).replace(b"\r\n", b"\n")).hexdigest()
    except FileNotFoundError:
        return None


def _code(root: Path) -> Dict[str, Any]:
    import auto_train   # B148's fingerprint and settings hash: the same the round's trigger uses
    files = {name: code_hash(root, name) for name in auto_train.CODE}
    return {"fingerprint": auto_train.fingerprint(root), "files": files}, auto_train.settings_part(root).decode()


def _runtime_provenance(root: Path) -> Dict[str, Any]:
    import auto_train
    from engine.learning import training_store
    from tools import frozen_round

    unknown = {"mode": "unknown", "reason": "no matching runtime receipt"}
    try:
        binding = json.loads(os.environ.get(auto_train.MEASUREMENT_ENV, "null"))
        if not isinstance(binding, dict) or not binding.get("run_id"):
            return unknown
        status, _ = training_store.read_fields(auto_train.status_file(root), [
            ("state",), ("round_pin",), *(("measurement", key) for key in ("schema", *auto_train.MEASUREMENT_ID))])
        parent = status.get("measurement")
        if (status.get("state") != "running" or not isinstance(parent, dict) or parent.get("schema") != 1
                or binding != auto_train.measurement_identity(parent) or "round_pin" not in status):
            return unknown
        origin = Path(root).resolve()
        implementation = bot_of(__file__)
        pin = status["round_pin"]
        copy = frozen_round.code_root(origin).resolve()
        if pin and implementation == copy and copy.parent == frozen_round.home(origin).resolve() and copy.name == pin:
            return {"mode": "frozen", "pin": pin, "attempt": binding}
        if (pin is None and implementation == origin
                and not (os.environ.get(frozen_round.ENV) or os.environ.get(frozen_round.FROM_ENV))):
            return {"mode": "fallback", "attempt": binding}
    except (OSError, ValueError, RecursionError, sqlite3.Error):
        pass
    return unknown


def _provenance_audit(root: Path, name: str, tables: Dict[str, Any]) -> Dict[str, Any]:
    """Reuse the selected table's existing hash. Archive inventory does not identify consumed rows."""
    table = tables.get(name)
    runtime = _runtime_provenance(root)
    return {
        "schema": 1, "id": "round-recovery-provenance", "title": "Training recovery provenance",
        "source_s": time.time(), "source_kind": "manifest",
        "status": "unverified" if table else "wait",
        "reason": ("Selected table bytes recorded. Raw archive coverage is inventory only."
                   if table else "Selected table unavailable at the manifest checkpoint."),
        "dependency": ("Reader receipts for the input bytes consumed, plus a matching run receipt when unavailable."
                       if table else "The selected table must be available to hash."),
        "pins": {"table": name, "table_sha256": table["sha256"] if table else None, "runtime": runtime},
        "facts": [{"name": "Selected table size", "unit": "bytes", "value": table["size"]}] if table else [],
    }


def make(root: Path, table: Path, models: Iterable[Path], klines: Path, extra: Optional[Path] = None,
         stamp: Optional[str] = None) -> Dict[str, Any]:
    code, settings = _code(root)
    name = Path(table).name
    tables = {p.name: _file(p) for p in tables_of(table)}
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "stamp": stamp or time.strftime("%Y%m%d-%H%M"),
            "table": name, "code": code, "settings": settings, "packages": packages(),
            "data": data(klines, extra), "tables": tables,
            "models": {_under(root, Path(m)): _file(Path(m)) for m in models if m and Path(m).exists()},
            "audit": _provenance_audit(root, name, tables)}


def _under(root: Path, path: Path) -> str:
    """A model's place under models/ (the champion and the challenger share a file name)."""
    try:
        return path.resolve().relative_to((Path(root) / "models").resolve()).as_posix()
    except ValueError:
        return path.name


def write(out_dir: Path, manifest: Dict[str, Any]) -> Path:
    path = Path(out_dir) / f"manifest_{manifest['stamp']}.json"
    atomic_write(path, json.dumps(manifest, indent=1))
    return path


def newest(out_dir: Path, table: Optional[Path | str] = None) -> Optional[Path]:
    """The newest manifest in out_dir; with table, the newest one made for that table (or one of its twins)."""
    want = key(Path(table).name) if table else None
    for p in sorted(Path(out_dir).glob("manifest_*.json"), reverse=True):
        if want is None:
            return p
        try:
            if key(json.loads(p.read_text(encoding="utf-8")).get("table", "")) == want:
                return p
        except (OSError, ValueError):
            continue
    return None


def line(out_dir: Path, table: Path | str) -> str:
    """The line a report ends with: which manifest pins it."""
    m = newest(out_dir, table)
    return (f"Manifest (B151): {m.name}: the code, settings, packages, data cut-off, table and model files of this "
            "sitting, by sha256; re-check with tools/manifest.py --check." if m
            else "Manifest (B151): none was made for this table (a round from before B151).")


def _models_by_sha(models_dir: Path, sizes: set) -> set:
    """The sha256 of every kept model file whose size matches one asked for (only those are hashed)."""
    found = set()
    for f in Path(models_dir).rglob("*"):
        if f.is_file() and not any(s in f.parts for s in SKIP_MODELS) and f.stat().st_size in sizes:
            found.add(sha256(f))
    return found


def check(root: Path, path: Path) -> Tuple[bool, List[str]]:
    """Re-reads a manifest. (fine, lines): what still matches and what does not; newer candles are said, never a fault."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    out_dir, bad, said = Path(path).parent, [], []
    code, settings = _code(root)
    if code["fingerprint"] != m["code"]["fingerprint"]:
        changed = [n for n, s in code["files"].items() if s != m["code"]["files"].get(n)]
        bad.append("code changed since: " + (", ".join(changed) or "the trained parts"))
    if settings != m["settings"]:
        bad.append("the analyst or risk values changed since")
    for name, f in m["tables"].items():
        p = out_dir / name
        if not p.exists():
            bad.append(f"table {name} is gone")
        elif p.stat().st_size != f["size"] or sha256(p) != f["sha256"]:
            bad.append(f"table {name} differs")
    want = {f["sha256"] for f in m["models"].values()}
    have = _models_by_sha(Path(root) / "models", {f["size"] for f in m["models"].values()}) if want else set()
    gone = [n for n, f in m["models"].items() if f["sha256"] not in have]
    if gone:
        bad.append("model file no longer kept: " + ", ".join(gone))
    if packages() != m["packages"]:
        said.append("other package versions now")
    now = data(Path(root) / "data" / "klines", None)["cut_off"]
    if now and now != m["data"]["cut_off"]:
        said.append(f"candles now up to {now} (the manifest's cut-off is {m['data']['cut_off']})")
    lines = bad or [f"{len(m['tables'])} table(s), {len(m['models'])} model(s), code and settings as made"]
    return not bad, lines + said


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Re-check a training round's manifest (B151). Reads files only.")
    ap.add_argument("--check", nargs="?", const="", default=None, help="the manifest; default: the newest")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    if a.check is None:
        ap.print_help()
        return 2
    root = Path(a.root)
    path = Path(a.check) if a.check else newest(root / "logs" / "training")
    if path is None or not path.exists():
        print("No manifest yet: the next learning round writes one.")
        return 1
    ok, lines = check(root, path)
    print(f"{path.name}: {'the same' if ok else 'NOT the same'}")
    for x in lines:
        print("  " + x)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
