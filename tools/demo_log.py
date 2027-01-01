"""Keeps Demo's own records small . Only logs/paper_lab/logs/demo; never Live's log or a trade file.

  decisions.jsonl   whole past UTC days go to archive/decisions-YYYYMMDD.jsonl.gz, each read back and compared before the
                    live file is shortened. The archives and then the live file are byte for byte the old log. At least
                    the newest KEEP bytes stay in the live file: no page looks further back.
  desk.sqlite       a line older than DB_DAYS leaves when it is no close and stands in a checked archive.

    python tools/demo_log.py --start     the first run, in the background; from then on the dashboard starts one a day
    python tools/demo_log.py             one run here; the background runs say what they did in logs/demo_log.log
    python tools/demo_log.py --dry-run   counts only, changes nothing
    python tools/demo_log.py --shrink    Demo stopped: gives the database's free space back, the old file stays as .old

Stopping it at any moment loses nothing; the next run goes on. records() reads the archives and the live file as one log.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import zlib
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import runlock  # noqa: E402
from log_io import jsonl_records, open_append_lock  # noqa: E402
from state import atomic_write, durable_replace, read_json_object  # noqa: E402

LOG = Path("logs/paper_lab/logs/demo/decisions.jsonl")
KEEP = 256 << 20    # dashboard/data.py: DECISION_WINDOW and _last_start look back this far
DB_DAYS, DAY_MS, BLOCK, BATCH = 7, 86_400_000, 1 << 20, 5000
CLOSES = ("position_closed", "position_flat", "stop_hit", "take_profit", "time_exit")   # paper_lab.log_exit
STAMP = re.compile(rb'^\{"ts_ms": (\d{13}),', re.M)
NORMAL, IDLE = 0x20, 0x40


class Busy(Exception):
    """Live has an order in progress."""


def _archive(log: Path, day: int) -> Path:
    return log.parent / "archive" / f"decisions-{time.strftime('%Y%m%d', time.gmtime(day * 86_400))}.jsonl.gz"


def records(log, *, containing=(), since_ms: int = 0):
    """log_io.read_jsonl for a log whose older days may be archived: the same rows in the same order. since_ms only
    skips whole archived days before it."""
    log = Path(log)
    try:
        live = log.open("rb")   # first: while it is open Windows refuses the cut, so no day can fall between the two
    except FileNotFoundError:
        return
    with live:
        head = live.readline()
        live.seek(0)
        for part in sorted((log.parent / "archive").glob("decisions-*.jsonl.gz")):
            with gzip.open(part, "rb") as file:
                if file.readline() == head:   # archived but not cut yet: from here on all is still in the live file
                    break
                if part.name >= _archive(log, since_ms // DAY_MS).name:
                    file.seek(0)
                    yield from jsonl_records(file, part, containing=containing)
        yield from jsonl_records(live, log, containing=containing)


def _day_part(src, start: int, stop: int, write=lambda block: None):
    """(end, lines, sha256) of the UTC day that begins at byte start; None when it is not over before byte stop."""
    src.seek(start)
    day, end, lines, digest = None, start, 0, hashlib.sha256()
    while block := src.read(BLOCK) + src.readline():
        cut = None
        for m in STAMP.finditer(block):
            that = int(m[1]) // DAY_MS
            day = that if day is None else day
            if that > day:
                cut = m.start()
                break
        block = block[:cut]
        end += len(block)
        if end > stop:
            return None
        write(block)
        lines += block.count(b"\n")
        digest.update(block)
        if cut is not None:
            return end, lines, digest.hexdigest()
    return None


def _unpacked(path: Path):
    """(lines, sha256) of what a compressed file holds; None when it cannot be read whole."""
    lines, digest = 0, hashlib.sha256()
    try:
        with gzip.open(path, "rb") as file:
            while block := file.read(BLOCK):
                lines += block.count(b"\n")
                digest.update(block)
    except (EOFError, OSError, zlib.error):
        return None
    return lines, digest.hexdigest()


def archive(log: Path, check=lambda: None, say=print) -> int:
    """Archives every whole day that leaves KEEP bytes behind it, then cuts them all at once. Returns the bytes cut."""
    new = log.parent / "archive" / "part.new"
    new.parent.mkdir(exist_ok=True)
    with log.open("rb") as src:
        stop, start = src.seek(0, 2) - KEEP, 0
        while start < stop:
            check()
            src.seek(start)
            first = STAMP.search(src.read(BLOCK))
            if first is None:
                raise ValueError(f"no time found at byte {start} of {log.name}")
            target = _archive(log, int(first[1]) // DAY_MS)
            if target.exists():   # an earlier run stopped before its cut
                source, part = target, _day_part(src, start, stop)
            else:
                source = new
                with gzip.open(new, "wb", compresslevel=6) as out:
                    part = _day_part(src, start, stop, out.write)
            if part is None:
                break
            end, *want = part
            if _unpacked(source) != tuple(want):
                if source is target:   # damaged, and the log still holds this day: put it aside and make it again
                    os.replace(target, target.with_suffix(".bad"))
                    continue
                raise ValueError(f"{target.name} is not the same as the log; nothing was removed")
            if source is new:
                durable_replace(new, target)
            say(f"{target.name}: {want[0]:,} lines, {(end - start) / 1e6:,.0f} MB in {target.stat().st_size / 1e6:,.1f} MB, checked")
            start = end
    new.unlink(missing_ok=True)
    if start:
        check()
        _cut(log, start)
    return start


def _priority(level: int) -> None:
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), level)


@contextmanager
def _normal():
    """Around every lock Demo may wait for: an idle process can hold one for seconds while the PC is busy."""
    _priority(NORMAL)
    try:
        yield
    finally:
        _priority(IDLE)


def _copy_rest(log: Path, new: Path, start: int, sync: bool) -> None:
    """Adds to new the whole lines of log from byte start that it does not hold yet."""
    with log.open("rb") as src, new.open("ab") as out:
        src.seek(start + out.tell())
        while block := src.read(BLOCK) + src.readline():
            out.write(block[:block.rfind(b"\n") + 1])
            if not block.endswith(b"\n"):   # half a line: the next call takes it whole
                break
        out.flush()
        if sync:
            os.fsync(out.fileno())


def _cut(log: Path, start: int) -> None:
    """Replaces the log by its part from byte start. Demo waits only while its last lines are copied and it is renamed."""
    need = log.stat().st_size - start
    if shutil.disk_usage(log.parent).free < 2 * need + (1 << 30):
        raise OSError(f"the cut needs {need / 1e9:.1f} GB beside the log and more free space than there is")
    new, old = log.with_name(log.name + ".new"), log.with_name(log.name + ".old")
    new.unlink(missing_ok=True)
    old.unlink(missing_ok=True)
    os.link(log, old)   # so the rename only swaps names; Windows frees the old file's many pieces at its unlink, after the lock
    fd = open_append_lock(log)
    why = ""
    try:
        for _ in range(240):
            _copy_rest(log, new, start, sync=True)
            with _normal():
                if runlock.acquire_fd(fd, attempts=50, pause_s=0.01):
                    held = time.monotonic()
                    try:
                        _copy_rest(log, new, start, sync=False)   # a flush can take longer than Demo waits (0.2 s)
                        if new.stat().st_size != log.stat().st_size - start:
                            why = "the log ends in half a line, which Demo's next line repairs"
                        elif time.monotonic() - held > 0.05:
                            why = "the disk was too busy"
                        else:
                            os.replace(new, log)
                            return
                    except PermissionError:
                        why = "the log stayed open in another program"
                    finally:
                        runlock.release_fd(fd)
            time.sleep(0.25)
        raise TimeoutError(f"{why or 'the log stayed locked'}; the archives are ready, the cut follows next time")
    finally:
        os.close(fd)
        new.unlink(missing_ok=True)
        old.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _archived_lines(path: Path) -> frozenset:
    try:
        with gzip.open(path, "rb") as file:
            return frozenset(hash(line.rstrip(b"\r\n")) for line in file)
    except FileNotFoundError:
        return frozenset()


def trim(log: Path, now_ms: int, check=lambda: None) -> int:
    """Deletes the database's old lines in short transactions; Demo writes between them. Returns how many."""
    cutoff, after, gone = now_ms - DB_DAYS * DAY_MS, 0, 0
    with closing(sqlite3.connect(log.with_name("desk.sqlite"), timeout=5)) as db:
        while True:
            check()
            with _normal():
                rows = db.execute("SELECT rowid, ts_ms, event, data FROM events WHERE rowid > ? ORDER BY rowid LIMIT ?",
                                  (after, BATCH)).fetchall()
            if not rows or rows[0][1] >= cutoff:
                break
            after = rows[-1][0]
            old = [(rowid,) for rowid, ts, event, data in rows if ts < cutoff and event not in CLOSES
                   and hash(data.encode()) in _archived_lines(_archive(log, ts // DAY_MS))]
            if old:
                began = time.monotonic()
                with _normal(), db:   # Demo cannot write during this moment: keep it short, then leave Demo twice as long
                    db.executemany("DELETE FROM events WHERE rowid = ?", old)
                gone += len(old)
                time.sleep(2 * (time.monotonic() - began))
    _archived_lines.cache_clear()
    return gone


def database(log: Path):
    """(GB, GB of it free) of desk.sqlite."""
    with closing(sqlite3.connect(f"file:{log.with_name('desk.sqlite').as_posix()}?mode=ro", uri=True, timeout=5)) as db:
        size, pages, free = (db.execute(f"PRAGMA {name}").fetchone()[0] for name in ("page_size", "page_count", "freelist_count"))
    return size * pages / 1e9, size * free / 1e9


def shrink(root: Path, say=print) -> None:
    """Demo stopped: a compact copy takes the database's place."""
    lock = runlock.acquire(runlock.lock_path("demo", root))
    if lock is None:
        raise RuntimeError("Demo is running: stop it first")
    try:
        db_path = Path(root) / LOG.with_name("desk.sqlite")
        new, old = db_path.with_name("desk.sqlite.new"), db_path.with_name("desk.sqlite.old")
        if old.exists():
            raise RuntimeError(f"{old.name} of an earlier time is still there: delete it first")
        new.unlink(missing_ok=True)
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("VACUUM INTO ?", (str(new),))
            count = "SELECT count(*), (SELECT count(*) FROM seen_bills) FROM events"
            with closing(sqlite3.connect(new)) as copy:
                if db.execute(count).fetchone() != copy.execute(count).fetchone():
                    raise ValueError("the compact copy misses lines; the database stays as it was")
        with new.open("r+b") as file:
            os.fsync(file.fileno())
        os.link(db_path, old)   # a second name first, so there is a database at every moment
        os.replace(new, db_path)
        say(f"Database {old.stat().st_size / 1e9:.2f} GB is now {db_path.stat().st_size / 1e9:.2f} GB. "
            f"Demo can start; delete {old.name} when it runs well.")
    finally:
        runlock.release(lock)


def dry_run(log: Path, now_ms: int, say=print) -> None:
    began, packed = time.time(), 0
    with log.open("rb") as src:
        size = src.seek(0, 2)
        start, days = 0, 0
        while start < size - KEEP and (part := _day_part(src, start, size - KEEP)):
            src.seek(start)
            sample = src.read(16 * BLOCK)[:part[0] - start]
            packed += (part[0] - start) * len(gzip.compress(sample, 6)) / len(sample)
            start, days = part[0], days + 1
    say(f"Log: {days} whole days, {start / 1e9:.2f} of {size / 1e9:.2f} GB, would become about {packed / 1e9:.2f} GB; "
        f"{(size - start) / 1e9:.2f} GB stays in the live file.")
    lines = old = after = 0
    with closing(sqlite3.connect(f"file:{log.with_name('desk.sqlite').as_posix()}?mode=ro", uri=True, timeout=5)) as db:
        last = db.execute("SELECT max(rowid) FROM events").fetchone()[0] or 0
        while after < last:   # in parts: one long read would keep Demo from writing
            with _normal():
                n, gone = db.execute(f"SELECT count(*), total(ts_ms < ? AND event NOT IN ({','.join('?' * len(CLOSES))})) "
                                     "FROM events WHERE rowid > ? AND rowid <= ?",
                                     (now_ms - DB_DAYS * DAY_MS, *CLOSES, after, after + 10 * BATCH)).fetchone()
            lines, old, after = lines + n, old + int(gone), after + 10 * BATCH
    gb = database(log)[0]
    free = shutil.disk_usage(log.parent).free / 1e9
    say(f"Database: {old:,} of {lines:,} lines would go; {gb:.2f} GB would be about {gb * (1 - old / max(lines, 1)):.2f} GB after --shrink.")
    say(f"Free now {free:.0f} GB; meanwhile it needs about {(packed + size - start) / 1e9:.1f} GB, and --shrink "
        f"{gb * (1 - old / max(lines, 1)):.1f} GB. Counting took {time.time() - began:.0f} s. Nothing was changed.")


def _live_ordering(root: Path) -> bool:
    state = Path(root) / "state"
    return runlock.is_locked(runlock.lock_path("live", root)) and any(
        s.get("pending_entry") or s.get("close_order") for s in
        (read_json_object(f, default={"pending_entry": "unreadable"})
         for f in (*state.glob("live_state.json"), *(state / "live_state_markets").glob("*.json"))))


def status_file(root: Path) -> Path:
    return Path(root) / "state" / "demo_log.json"


def due(root: Path, now: float) -> bool:
    """Once a day (an hour's room), and not while a run holds the lock. Never before someone gave the first --start."""
    last = read_json_object(status_file(root), default={}).get("started_s")
    return last is not None and (Path(root) / LOG).is_file() and now - last >= 23 * 3600 and not runlock.is_locked(Path(root) / "state" / "demo_log.lock")


def start(root: Path, popen=subprocess.Popen) -> None:
    """The dashboard's hourly look: one run in the background, as tools/coinalyze.py's."""
    atomic_write(status_file(root), json.dumps({"started_s": time.time()}))   # also when it fails: tomorrow again
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS} if os.name == "nt" else {}
    with open(Path(root) / "logs" / "demo_log.log", "ab") as out:
        popen([sys.executable, "-u", str(Path(root) / "tools" / "demo_log.py"), "--root", str(root)], cwd=str(root),
              stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **flags)


def warning(root: Path):
    """For the dashboard's warnings: the newest run's last line when it neither finished nor waits for Live, else None."""
    try:
        with open(Path(root) / "logs" / "demo_log.log", "rb") as file:
            file.seek(max(0, file.seek(0, 2) - 4096))
            last = file.read().decode("utf-8", "replace").strip().rpartition("\n")[2].strip()
    except OSError:
        return None
    if not last or "done in" in last or "order in progress" in last or runlock.is_locked(Path(root) / "state" / "demo_log.lock"):
        return None
    return f"Demo's old records could not be cleaned up; nothing is lost, it tries again within a day. Last line: {last[:300]}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Archives Demo's old log lines and trims its database.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shrink", action="store_true")
    a = ap.parse_args(argv)
    log, looked = a.root / LOG, 0.0

    def say(line):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} Demo log: {line}", flush=True)

    def check():
        nonlocal looked
        if time.monotonic() - looked > 1:
            if _live_ordering(a.root):
                raise Busy
            looked = time.monotonic()

    if a.start:
        start(a.root)
        say("started in the background; read logs/demo_log.log. From now on the dashboard starts one run a day.")
        return 0
    _priority(IDLE)
    lock = runlock.acquire(a.root / "state" / "demo_log.lock", attempts=5)
    if lock is None:
        say("another run is going.")
        return 0
    try:
        if a.dry_run:
            dry_run(log, int(time.time() * 1000), say)
        elif a.shrink:
            _priority(NORMAL)   # Demo waits for it
            shrink(a.root, say)
        else:
            began, cut = time.time(), archive(log, check, say)
            gone = trim(log, int(time.time() * 1000), check)
            gb, free = database(log)
            say(f"done in {time.time() - began:.0f} s: {cut / 1e6:,.0f} MB archived and removed from the live file, now "
                f"{log.stat().st_size / 1e6:,.0f} MB; {gone:,} old lines out of the database, now {gb:.2f} GB of which {free:.2f} GB free.")
    except Busy:
        if status_file(a.root).exists():   # not a try-out by hand before the first --start
            atomic_write(status_file(a.root), json.dumps({"started_s": 0}))
        say("Live has an order in progress: stopped, nothing lost, goes on within about an hour.")
    except Exception as e:  # noqa: BLE001  one line; what was checked stays, the next day tries again
        say(f"FAILED ({type(e).__name__}: {e}). Nothing is lost.")
        return 1
    finally:
        runlock.release(lock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
