"""Prune obsolete training tables and optionally archive old market-data folders.

  .venv\\Scripts\\python.exe tools\\prune_tables.py --dry-run          what it would delete; nothing happens
  .venv\\Scripts\\python.exe tools\\prune_tables.py --data --dry-run   and what it would move out of the way

Tables (logs/training, 5 to 8 GB a round): keeps the newest KEEP whole tables (with .key) and every table a state file
names (NAMING), each with its TimesFM copy, .key and .fill.json; of an older kept one that no state file names only the
Parquet copy. Deletes the other trades tables with the files beside them, half tables without a .key, half-written .new
files, the old .delen part folders, a Compass round's short table (it never counts as a whole one) once no state file or
kept round names it, and replay_parts folders older than the newest whole table.
Of the rounds: exit outcome units and catalogues no kept catalogue names, and producer-data folders, both only when older
than the newest completed round; that round and the rounds in round-code/retained.json keep theirs. The reports stay.
Signal traces older than TRACE_S go too. While another process holds the training lock, or while a round can still go on
from its checkpoint, it only lists. Scheduled maintenance can run it with the existing lock.
(main, with --inside-job: it holds the lock itself); each(path, size, why it stayed) then gets every path.
Old data folders (--data): the files of data/New folder/fundingRate move into data/fundingRate where that has no such
file; then data/New folder, logs/demo (the old OKX demo) and logs/grid_paper move into data/_archive/. Nothing there is
deleted, and a folder written in the last 2 days stays where it is. data/candles and data/candles_live stay: tools
still keep their caches there.
Writes logs/training/prune.json (kept, deleted, moved, GB freed) for the engine map; a dry run writes nothing."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import runlock  # noqa: E402
from tools.paths import SHORT_TABLE  # noqa: E402
from state import atomic_write  # noqa: E402
from tools import frozen_round  # noqa: E402

KEEP = 2
NAMING = ("replay_store.json", "outcomes.json", "exam_reserve.json")   # in logs/training: these name a table in use
TRACE_S = 14 * 86_400
ARCHIVE = ("data/New folder", "logs/demo", "logs/grid_paper")
QUIET_S = 2 * 86_400   # a folder written more recently than this is still in use: it is not moved
SIDES = (".key", ".fill.json")


def _base(name: str) -> str:
    """trades_X.csv.gz, for trades_X.csv.gz and for its TimesFM copy trades_X_tfm.csv.gz."""
    return name.replace("_tfm.csv.gz", ".csv.gz")


def _size(p: Path) -> int:
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return p.stat().st_size if p.exists() else 0


def _newest_s(p: Path) -> float:
    """When anything in a file or folder was last written (seconds)."""
    return max((f.stat().st_mtime for f in p.rglob("*")), default=p.stat().st_mtime) if p.is_dir() else p.stat().st_mtime


def _read(path: Path) -> Dict[str, Any]:
    """{} only when there is no such file; a file that cannot be read raises, so nothing is deleted on a guess."""
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(got, dict):
        raise ValueError(f"{Path(path).name} is not readable")
    return got


def kept_rounds(root: Path) -> Tuple[Optional[Path], set]:
    """(the newest completed round's folder, that one and the rounds a rollback window keeps)."""
    home = Path(root) / "logs" / "training" / "compass"
    ended = {f.parent: _read(f).get("completed_ms") or 0 for f in home.glob("*/completed.json")}
    newest = max(ended, key=ended.get, default=None)
    retained = _read(frozen_round.home(root) / frozen_round.RETAIN).get("copies") or {}
    return newest, {*([newest] if newest else ()), *(home / str(copy["compass_id"]) for copy in retained.values())}


def named_by_state(root: Path) -> set:
    """The tables (base names) the state files and the kept rounds' own receipts name."""
    train = Path(root) / "logs" / "training"
    files = [*(train / file for file in NAMING), *(folder / "outcome-replay.json" for folder in kept_rounds(root)[1])]
    return {f"{name}.csv.gz" for file in files
            for name in re.findall(r"(trades_[A-Za-z0-9_-]+?)(?:_tfm)?\.(?:csv\.gz|parquet)", json.dumps(_read(file)))}


def unfinished(root: Path) -> bool:
    return frozen_round._checkpoint(root).get("resume") is not None


def round_plan(root: Path) -> Tuple[List[Path], List[Path]]:
    """(outcome units and catalogues, producer-data folders) that no reader can name any more."""
    train, (newest, kept) = Path(root) / "logs" / "training", kept_rounds(root)
    if newest is None:
        return [], []
    began = (newest / "round.json").stat().st_mtime
    folders = [d for d in sorted((train / "compass").glob("*/producer-data"))
               if d.parent not in kept and d.stat().st_mtime < began]
    status, home = _read(train / "outcomes.json"), train / "outcome_store"
    catalogues = {month["catalog_sha256"] for folder in kept for month in _read(folder / "outcome-publications.json").values()}
    if status.get("units_sha256"):
        catalogues.add(status["units_sha256"])
    if not catalogues:
        return [], folders
    keep = {f"outcome_store/published-{digest}.json" for digest in catalogues}
    units = set(_read(train / "outcome_append.json").get("units") or ())
    for name in keep:
        units.update(json.loads((train / name).read_text(encoding="utf-8"))["units"])   # a missing catalogue raises
    keep |= units
    return [f for f in sorted((*home.glob("published-*.json"), *home.glob("*/*/*.csv.gz")))
            if f.stat().st_mtime < began and f.relative_to(train).as_posix() not in keep], folders


def plan(root: Path, now: Optional[float] = None) -> Dict[str, Any]:
    """What stays and what goes in logs/training. Nothing happens here."""
    train = Path(root) / "logs" / "training"
    keyed = sorted(train.glob("trades_*.csv.gz.key"), key=lambda k: k.stat().st_mtime)
    whole = [k for k in keyed if not k.name.endswith(SHORT_TABLE + ".key")]   # a round's short table never counts as a whole one
    newest, named = [k.name.removesuffix(".key") for k in whole[-KEEP:]], named_by_state(root)
    keep = {*newest, *named}
    tables = sorted({_base(f.name) for f in train.glob("trades_*.csv.gz")} | {k.name.removesuffix(".key") for k in keyed})
    go: List[Path] = []
    for base in tables:
        tfm = base.replace(".csv.gz", "_tfm.csv.gz")
        copies = [train / n.replace(".csv.gz", ".parquet") for n in (base, tfm)]
        if base not in keep:
            go += [p for p in (train / base, train / tfm, *(train / (n + s) for n in (base, tfm) for s in SIDES), *copies)
                   if p.exists()]
        elif base not in named and base != newest[-1]:
            go += [train / n for n, copy in zip((base, tfm), copies)
                   if (train / n).exists() and (copy.exists() or copies[1].exists())]   # the TimesFM copy holds every column
    go += sorted(train.glob("trades_*.csv.gz.new")) + sorted(train.glob("trades_*.delen"))   # a replay that died
    edge = whole[-1].stat().st_mtime if whole else 0.0
    parts = train / "replay_parts"
    if parts.is_dir():
        go += [d for d in sorted(parts.iterdir()) if d.is_dir() and _newest_s(d) < edge]
    now = time.time() if now is None else now
    go += [f for f in sorted(train.glob("signal_trace_*")) if now - f.stat().st_mtime > TRACE_S]
    units, folders = round_plan(root)
    return {"kept": [t for t in tables if t in keep], "go": go + folders, "units": units}


def data_plan(root: Path, now: float) -> Tuple[List[Tuple[Path, Path]], List[str]]:
    """The moves of the old data folders, and the folders left where they are because they are still written."""
    root, moves, stay = Path(root), [], []
    src, dst = root / "data" / "New folder" / "fundingRate", root / "data" / "fundingRate"
    if src.is_dir():
        moves += [(f, dst / f.relative_to(src)) for f in sorted(src.rglob("*"))
                  if f.is_file() and not (dst / f.relative_to(src)).exists()]
    for rel in ARCHIVE:
        p = root / rel
        if not p.exists():
            continue
        if now - _newest_s(p) < QUIET_S:
            stay.append(f"{rel}: written in the last 2 days, still in use: left where it is")
        else:
            moves.append((p, root / "data" / "_archive" / f"{p.parent.name}-{p.name}"))
    return moves, stay


def main(argv=None, each=lambda path, size, why="": None) -> int:
    ap = argparse.ArgumentParser(description="Tidy the old trade tables (and with --data the old data folders).")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true", help="only list what would go; delete and move nothing")
    ap.add_argument("--data", action="store_true", help="also move the old data folders (finding 14)")
    ap.add_argument("--inside-job", action="store_true", help="Run with the maintenance lock already held")
    a = ap.parse_args(argv)
    root, dry = Path(a.root), a.dry_run
    if not dry and not a.inside_job and runlock.is_locked(root / "state" / "training.lock"):
        print("A training round runs now: only listing, nothing is deleted.", flush=True)
        dry = True
    elif not dry and unfinished(root):
        print("A round can still go on from its checkpoint: only listing, nothing is deleted.", flush=True)
        dry = True
    p = plan(root)
    size = {x: _size(x) for x in (*p["go"], *p["units"])}
    train = root / "logs" / "training"
    if bad := [x for x in size if train not in x.parents or frozen_round._is_link(x) or x.resolve() != train.resolve() / x.relative_to(train)]:
        raise ValueError(f"{bad[0]} is a link or outside {train}")
    print(f"Dry run first: {len(size)} files and folders would go, {sum(size.values()) / 1e9:.2f} GB, of which "
          f"{len(p['units'])} old exit outcome files, {sum(size[x] for x in p['units']) / 1e9:.2f} GB.", flush=True)
    print(f"Kept ({len(p['kept'])}): " + (", ".join(p["kept"]) or "none"), flush=True)
    print(f"{'Would delete' if dry else 'Deleting'} {len(size)} files and folders, "
          f"{sum(size.values()) / 1e9:.2f} GB:", flush=True)
    for x in p["go"]:
        print(f"  {x.relative_to(root).as_posix()}  ({size[x] / 1e6:,.0f} MB)", flush=True)
    deleted, failed, freed = [], [], 0
    for x in size if dry else ():
        each(x, size[x])
    if not dry:
        for x in size:
            try:
                shutil.rmtree(x) if x.is_dir() else x.unlink()
                deleted.append(x.name if x.name != "producer-data" else f"{x.parent.name}/{x.name}")
                freed += size[x]
            except OSError as e:   # in use (a reader has it open): tried again after the next round
                failed.append(f"{x.name}: {type(e).__name__}")
                each(x, size[x], f"{type(e).__name__}: {e}")
            else:
                each(x, size[x])
    moved: List[str] = []
    if a.data:
        moves, stay = data_plan(root, time.time())
        print(f"{'Would move' if dry else 'Moving'} {len(moves)} files and folders (nothing is deleted):", flush=True)
        funding = [m for m in moves if m[0].is_file()]
        if funding:
            print(f"  {len(funding)} files of data/New folder/fundingRate into data/fundingRate (it has none of them)", flush=True)
        for src, dst in moves:
            if src.is_dir():
                print(f"  {src.relative_to(root).as_posix()} -> {dst.relative_to(root).as_posix()}  ({_size(src) / 1e6:,.0f} MB)",
                      flush=True)
        for s in stay:
            print(f"  {s}", flush=True)
        if not dry:
            for src, dst in moves:
                try:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
                    moved.append(src.relative_to(root).as_posix())
                except OSError as e:
                    failed.append(f"{src.name}: {type(e).__name__}")
    if dry:
        print("Dry run: nothing was deleted or moved.", flush=True)
        return 0
    units = {x.name for x in p["units"]}
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "kept": p["kept"], "deleted": [n for n in deleted if n not in units],
           "units_deleted": sum(n in units for n in deleted), "failed": failed,
           "freed_gb": round(freed / 1e9, 2), "freed_bytes": freed, "moved": len(moved),
           "moved_folders": [m for m in moved if not m.startswith("data/New folder/fundingRate/")]}
    atomic_write(root / "logs" / "training" / "prune.json", json.dumps(out, indent=1))
    print(f"Done: {len(deleted)} deleted, about {out['freed_gb']:.2f} GB freed, {len(moved)} moved"
          + (f"; {len(failed)} could not be done ({', '.join(failed[:5])})" if failed else "."), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
