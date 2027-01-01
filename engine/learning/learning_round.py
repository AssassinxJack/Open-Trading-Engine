"""The fixed learning round: new prices, replay, train, test, verdict. One start, no questions.
Read-only for the bots: public downloads, no key, no orders.

  .venv\\Scripts\\python.exe tools\\learning_round.py

 1. New months from Binance into the folders the replay reads: candles (1m, 4h, 1d), open interest, funding and the
    Fear & Greed index, and Coinbase's BTC hours and Deribit's DVOL from the newest month on. What is there
    already is not fetched again. One source that fails stops the round, which tries again later.
    also every coin Live scans now (logs/live/watchlist.json) that Binance trades as a USDT perpetual: a coin
    new to the replay first gets its history from its listing month (2020-01 at the earliest), and every coin
    with candles here stays in the downloads and the replay.
    then every USDT perpetual in Binance's public archive, also the delisted ones and those never watched, with
    its 1m, 4h and 1d candles and funding (download_binance --survivors): a size estimate first, and nothing while
    C: would keep less than 5 GB free. Each month's replay then holds the coins Binance listed that month, each
    between its listing and delisting date. It never stops the round; a coin delisted over a month ago is no longer
    asked for new months.
    before it, the running month's whole UTC days (download_binance --daily), and the round
    reads them from then on (binance_candles DAILY=1: replay, TimesFM, every later step), so Training sees the days
    Demo trades. A missing or late day and the days after it wait, said in the report.
    the archive (~29 GB the first time) downloads at most ARCHIVE_MINUTES per round, then the
    round goes on with the candles it has and says so; the next round fetches only what is still missing. A download
    that raises is logged and never stops the round.
    then, in the minutes of that cap the archive left, each replay coin's
    missing open interest (metrics) from its first 1m month (2021-12 at the earliest) up to its first metrics day,
    one coin at a time (metrics_backfill); skipped while it would leave under 20 GB free.
 2. Only when candles arrived that the newest table has not seen: the rule test over all of it (hours) and TimesFM
    for the new quarter-hours.
 3. Train the one model on the newest table, aside in models/uitdager. The model in place is the champion.
 4. The champion test: the new model against the champion, against what Live does and against the crowd rule.
 5. The verdict, against the champion (without one: against what Live does). Only a winner takes the place, and the
    champion is kept under its date: ready for the paper test. A loser moves to models/afgevallen. So the place holds
    a tested model all the time, also when a bot starts during the round or the test fails (without a champion the
    new model takes the place either way, to watch).
Live notices nothing either way: the bot loads this model at its start, to observe only.
Nothing new since the last round (no new candles, and a round was finished on the newest table): it says so and stops.
A finished round writes logs/training/leerronde_....txt; the steps' own reports are where they always are.
One round at a time: it holds state/training.lock, which the dashboard's automatic training (auto_train.py) holds too.
  --code-changed   replay again and finish the round even without new candles: the code changed
  --status FILE    write the step it is at, and at the end the outcome (winner, kept, nothing, failed) as JSON
shortcut: the whole table is replayed again each round, not only the new months. Replay per month and append once
those hours start to matter.
shortcut: S&P 500, VIX and the dollar (data/macro) are not downloaded here: Live adds each new row FRED gives out to
those files (live_inputs.py, keep), so they only grow while Live runs.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sqlite3
import sys
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools.frozen_round import TrainingPaused  # noqa: E402
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
import add_timesfm  # noqa: E402
import binance_candles as bc  # noqa: E402
import champion_test  # noqa: E402
import config  # noqa: E402
import download_binance  # noqa: E402
import evidence  # noqa: E402   B152: a candidate is frozen before its window starts
import extra_inputs as xi  # noqa: E402
import manifest  # noqa: E402   B151
import rule_test  # noqa: E402
import runlock  # noqa: E402
import train_all_strategies as ta  # noqa: E402
from tools import refit_policy  # noqa: E402

STEPS: Dict[str, Callable] = {"download": download_binance.main, "replay": rule_test.main, "timesfm": add_timesfm.main,
                              "train": ta.main, "test": champion_test.run, "listings": download_binance.listings}
FIRST = "2020-01"   # a new coin's history from its listing month, never before this
ARCHIVE_MINUTES = 30   # the B156 archive download's share of one round; the rest comes in later rounds
TOP_COINS = 50   # Use the most traded surviving markets.
KEEP_FREE_GB = 5   # Preserve this much free space.
ONE_MODEL_CODE = ("tools/train_all_strategies.py", "tools/train_entry_model.py", "tools/holdout.py", "assist.py")


def daily_said(klines: Path, month: str, rc: Any) -> str:
    """One line for the report: how far the replay reads `month`'s day files, and per coin why later days wait
    (binance_candles.files: from day 1 on, each with its 1m, 4h and 1d; a missing or late day stops the month there)."""
    lo, reach, waits = bc.month_ms(month), [], []
    before = os.environ.get(bc.DAILY)
    os.environ[bc.DAILY] = "1"
    try:
        for d in sorted(Path(klines).glob("*/1m")):
            sym = d.parent.name
            have = len(list(d.glob(f"{sym}-1m-{month}-??.zip")))
            if not have or (d / f"{sym}-1m-{month}.zip").exists():
                continue
            read = sum(start >= lo for start, _f in bc.files(klines, sym, "1m"))
            reach.append(read)
            if read < have:
                waits.append(f"{sym} (day {read + 1} not whole: its 1m, 4h or 1d file is missing; the days after it wait)")
    finally:
        if before is None:
            os.environ.pop(bc.DAILY, None)
        else:
            os.environ[bc.DAILY] = before
    if not reach:
        return f"1. B312: no whole day of {month} here yet; the replay ends with the month files."
    text = (f"1. B312: the replay also reads {month}'s whole UTC days: {len(reach)} coins, up to day {max(reach)}"
            + ("" if rc == 0 else f" (the day download was not whole, exit {rc}; what is whole is read)"))
    if waits:
        text += f". Skipped: {'; '.join(waits[:10])}" + (f"; and {len(waits) - 10} more" if len(waits) > 10 else "")
    return text + "."


def newest_month(klines: Path) -> str:
    """The last month any coin has 1m candles of, as YYYY-MM; empty when the folder has none."""
    return max((f.name[-11:-4] for f in Path(klines).glob("*/1m/*-1m-????-??.zip")), default="")


def failed_coins(left: dict) -> set:
    """B266 with B360 final: the coins a replay's left-out record (rule_test.LEFT_OUT) says failed. A coin whose start
    was deferred for memory never failed, so deferring it again on the retry never makes a round report-only."""
    return set(left.get("coins") or ()) - set(left.get("deferred") or ())


def full_start(out: Path, round_start: float) -> float:
    """The start of this month's full replay under this replay code. A round that was stopped, crashed or failed
    before its full replay finished leaves that start in replay_store.json; the next round passes it on as the replay's
    start, so every unit written whole since then (by the Worker_local or a desktop) and still under the same unit key is
    reused, not deleted. A new month or new replay code starts over; rule_test's status after a finished replay (or a
    parity fallback, which clears the store) drops the mark. Here, not in rule_test or replay_store: those are hashed
    into the replay code and the unit keys."""
    st = rule_test.rs.read_status(out)
    code = rule_test.replay_code()
    for when, made_by in (("full_started_s", "full_started_code"), ("full_s", "full_code")):
        # the mark, else a full replay of this month that already finished (a resumed round reuses its table)
        first = st.get(when)
        if (isinstance(first, (int, float)) and st.get(made_by) == code and first <= round_start
                and time.localtime(first)[:2] == time.localtime(round_start)[:2]):
            return float(first)
    atomic_write(out / rule_test.rs.STATUS, json.dumps({**st, "full_started_s": round_start, "full_started_code": code}))
    return round_start


def kept_said(out: Path, klines: Path, since: float, coins: Optional[List[str]] = None) -> str:
    """One line for the round log: the units this month's full replay already has and what is left.
    over exactly the coins the replay is given (B341's ranked and always-kept coins; None: every coin with
    candles, as --symbols alle), each unit (strategy, month, start) counted once and only when it is one of them.
    counted by file name, so the line says it is an estimate; the replay checks each unit's key as it
    reads it (a key is not read here: a log line never opens thousands of files)."""
    home, names, total, kept = out / rule_test.rs.HOME, rule_test.STRATEGIES, 0, 0
    markets = rule_test.tm.binance_markets(klines, ",".join(coins or ["alle"]))   # as rule_test reads --symbols
    for sym in markets:
        spans = rule_test.tm.year_spans(klines, sym, bc.month_ms("2020-01"))   # rule_test's --binance default
        want = {(u[0], str(u[1])) for lo, hi in spans for u in rule_test.rs.units(lo, hi)}
        total += len(names) * len(want)
        for n in names:
            fresh = set()
            for f in (home / sym / n).glob("*.csv.gz"):   # <YYYY-MM>_<from ms>_<key>.csv.gz (replay_store.unit_path)
                try:
                    if f.stat().st_mtime >= since:
                        fresh.add(tuple(f.name.split("_")[:2]))
                except OSError:
                    pass
            kept += len(fresh & want)
    return (f"Full replay (B342): {kept} of {total} units kept from this month's earlier rounds (made since "
            f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(since))}); a count by file name, so an estimate: the "
            f"replay checks each unit's key as it reads it and replays one whose key or candles changed; about "
            f"{total - kept} left to do, over the {len(markets)} coins this round replays"
            f"{'' if coins else ' (no ranking: every coin with candles)'}.")


def new_coins(klines: Path, root: Path, steps: Dict[str, Callable]) -> Dict[str, Any]:
    """{"new": {symbol: from month} of the coins Live scans now that Binance trades and whose listing month the
    replay lacks yet; "all": the coins to keep up to date: the old list, those, and every coin that has candles here,
    so a coin that leaves Live's list stays in the replay}. Binance not answering: no new coins this round."""
    want = [s for s in download_binance.live_coins(root) if s not in download_binance.SYMBOLS]
    listed: Dict[str, str] = {}
    if want:
        try:
            listed = steps["listings"](folder=Path(klines))   # and their dates saved
        except Exception as e:  # noqa: BLE001  the old coins go on
            print(f"  Binance's list of coins could not be read ({type(e).__name__}); no new coins this round.", flush=True)
    new = {s: max(listed[s], FIRST) for s in want if s in listed
           and not (Path(klines) / s / "1m" / f"{s}-1m-{max(listed[s], FIRST)}.zip").exists()}
    dates, gone = download_binance.bc.listed(Path(klines)), time.time() * 1000 - download_binance.bc.MONTH_MS
    adds = {s for s in want if s in listed and (dates.get(s) or (0, 10 ** 15))[1] > gone}   # none long delisted
    return {"new": new, "all": sorted({*download_binance.training_coins(klines), *adds})}   # Demo's list too


METRICS_FROM = "2021-12"   # Binance's metrics archive starts here for almost every coin (BTCUSDT: 2020-09, here)
BACKFILL_FREE_GB = 20      # Stop backfilling before free space falls below this limit.
METRIC_BYTES = 11_000      # one metrics day file, about 11 KB
MIN_LEFT_S = 5             # under this many seconds of the cap left, no next coin starts
BACKFILL = "b339_metrics_backfill.json"   # in state/: {coin: the from month whose back-fill finished}


def metrics_gaps(klines: Path, metrics: Path) -> Dict[str, tuple]:
    """{coin: (from month, to month)} of the replay coins whose open interest (metrics) starts after their first
    1m month (never before METRICS_FROM), or that have none: up to the month of their first metrics day, or their last
    candles."""
    out = {}
    for d in sorted(Path(klines).glob("*/1m")):
        sym = d.parent.name
        months = sorted(f.name[-11:-4] for f in d.glob(f"{sym}-1m-????-??.zip"))
        if not months:
            continue
        first = max(months[0], METRICS_FROM)
        have = min((f.name[-14:-4] for f in (Path(metrics) / sym).glob(f"{sym}-metrics-????-??-??.zip")), default="")
        last = have[:7] or months[-1]
        if (not have or have[:7] > first) and first <= last:
            out[sym] = (first, last)
    return out


def metrics_backfill(klines: Path, metrics: Path, memory: Path, steps: Dict[str, Callable], minutes: float) -> str:
    """The round's own download fetches the missing metrics days of metrics_gaps' coins, one coin at a time and
    within `minutes` (B311: what does not fit waits; every file is whole). memory keeps {coin: [from, to, finished]}:
    a coin keeps its range until its run finishes (a cut run's first days would hide the rest of the gap), and a
    finished coin is never asked again (one still without metrics then: Binance has none). A download that raises
    waits for the next round; the round catches anything else."""
    have = lambda s: any((Path(metrics) / s).glob(f"{s}-metrics-*.zip"))  # noqa: E731
    try:
        book = json.loads(Path(memory).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        book = {}
    for s, g in metrics_gaps(klines, metrics).items():
        if (book.get(s) or [None])[0] != g[0]:   # new, or earlier candles came: ask from the new first month
            book[s] = [*g, False]
    Path(memory).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(memory, json.dumps(book, sort_keys=True))
    todo = {s: (f, t) for s, (f, t, ok) in sorted(book.items()) if not ok}
    none = sum(ok and not have(s) for s, (_f, _t, ok) in book.items())
    need = sum(len(list(download_binance.days(*g))) for g in todo.values()) * METRIC_BYTES
    Path(metrics).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(metrics).free
    if todo and free - need < BACKFILL_FREE_GB * 1e9:
        return (f"1. B339: open-interest back-fill skipped: about {need / 1e9:.1f} GB for {len(todo)} coins would leave "
                f"under {BACKFILL_FREE_GB} GB free ({free / 1e9:.0f} GB free now).")
    filled, end = [], time.monotonic() + minutes * 60
    for sym, (first, last) in todo.items():
        left = (end - time.monotonic()) / 60
        if left < MIN_LEFT_S / 60:   # never a cap that rounds to 0: the helper reads 0 as no cap at all
            break
        try:
            got = steps["download"](["--symbols", sym, "--interval", "", "--metrics", "--metrics-out", str(metrics),
                                     "--start", first, "--end", last, "--keep-free-gb", str(BACKFILL_FREE_GB),
                                     "--workers", "8", "--max-minutes", f"{left:.3f}"])
        except Exception as e:  # noqa: BLE001  the next round asks again
            print(f"  B339 {sym}: the metrics back-fill failed ({type(e).__name__}: {e}); the next round asks again.",
                  flush=True)
            continue
        if got == 0:
            filled.append(sym)
            book[sym] = [first, last, True]
            atomic_write(memory, json.dumps(book, sort_keys=True))
            none += not have(sym)
        elif got == 2:   # the disk would keep less than BACKFILL_FREE_GB: the rest waits
            break
    return (f"1. B339: open-interest (metrics) back-fill: {len(filled)} coins finished this round, "
            f"{len(todo) - len(filled)} wait for a later round, {none} have no metrics history at Binance "
            f"(about {need / 1e9:.1f} GB asked; at least {BACKFILL_FREE_GB} GB stays free).")


def top_coins(klines: Path, now_ms: Optional[float] = None, keep=()) -> Tuple[str, List[str], int, List[str]]:
    """(month, the TOP_COINS coins listed now with the highest quote volume in month, how many are listed now,
    the coins of keep listed now and below the cut: they are replayed too).
    month: the newest whole month with daily candles here, at most the last calendar month. Each coin's 1d file of that
    month (column 7, quote volume), only inside its listing window; a missing or damaged file counts as none. Ties go
    by name. Today's list for every year: survivors only."""
    klines, now_ms = Path(klines), time.time() * 1000 if now_ms is None else now_ms
    y, m = time.gmtime(now_ms / 1000)[:2]
    last = f"{y - (m == 1)}-{(m - 2) % 12 + 1:02d}"   # the last calendar month
    month = max((m for m in (f.name[-11:-4] for f in klines.glob("*/1d/*-1d-????-??.zip")) if m <= last), default="")
    dates = bc.listed(klines)
    now = [d.name for d in sorted(klines.glob("*")) if (d / "1m").is_dir()
           and (dates.get(d.name) or (0, 10 ** 15))[1] > now_ms]
    vol = {}
    for sym in now if month else ():
        if dates and sym not in dates:
            continue   # Skip earlier months when the listing date is unavailable.
        on, off = dates.get(sym) or (0, 10 ** 15)
        q = 0.0
        try:
            with zipfile.ZipFile(klines / sym / "1d" / f"{sym}-1d-{month}.zip") as z, z.open(z.namelist()[0]) as fh:
                for line in io.TextIOWrapper(fh, encoding="utf-8"):
                    f = line.split(",")
                    if f[0].isdigit() and on <= (int(f[0]) // 1000 if int(f[0]) > 10 ** 14 else int(f[0])) < off:
                        q += float(f[7])
        except (OSError, zipfile.BadZipFile, ValueError, IndexError):
            continue
        if q > 0:
            vol[sym] = q
    top = sorted(vol, key=lambda s: (-vol[s], s))[:TOP_COINS]
    return month, top, len(now), sorted(set(keep) & set(now) - set(top))


CANDIDATE = "candidate"   # in models/, the winner of a champion test that waits for its final exam


def refit_plan(root: Path, tables: str, out: Path, rule: str):
    """Inside the automatic job, the refit policy's plan for this table (kept as a receipt beside the round's
    reports) and the part of it that decides the fit: its schema, the daily inputs it keeps and the table."""
    plan = refit_policy.plan(root, tables)
    atomic_write(out / f"one_model_refit_plan_{rule}.json", json.dumps(plan, sort_keys=True))
    return plan, manifest.digest({k: plan.get(k) for k in ("schema", "keep_daily", "table_inputs")})


def waiting_path(models: Path, place: Path) -> Path:
    """Where a new one model waits for the final exam before it may take the champion's place."""
    return Path(models) / CANDIDATE / Path(place).name


def queued(models: Path, place: Path) -> List[Path]:
    """The winners waiting behind the slot (models/candidate/queue/<stamp>/<place name>), first frozen first."""
    found = Path(models) / CANDIDATE / "queue"
    files = [f for f in found.glob(f"*/{Path(place).name}") if f.is_file()] if found.is_dir() else []
    return sorted(files, key=lambda f: (int((evidence.frozen_of(models, f) or {}).get("freeze_time") or 0), f.parent.name))


def wait_for_exam(models: Path, place: Path, mine: Path, *, train: Optional[Path] = None, control=None) -> Path:
    """A champion-test winner is frozen where it waits for the final exam: the slot when it is free,
    else the queue (never set aside unexamined). Returns where it waits."""
    slot = waiting_path(models, place)
    if slot.exists():
        slot = Path(models) / CANDIDATE / "queue" / str(time.time_ns()) / Path(place).name
    _move(mine, slot)
    evidence.freeze(models, slot, train=train, control=control)   # pin the B151 replay recipe before the window starts
    return slot


def _move(model: Path, to: Path) -> None:
    """A model file and its .json."""
    to.parent.mkdir(parents=True, exist_ok=True)
    for old, new in ((model, to), (model.with_suffix(".json"), to.with_suffix(".json"))):
        if old.exists():
            old.replace(new)


# B343: estimate physical cores as half the logical CPUs. The B299 memory check can lower this limit.
REPLAY_WORKERS = max(1, (os.cpu_count() or 2) // 2)


def _balance(root, workers, every=30):
    """Sample each PC's CPU through the replay step; the
    returned function stops it, prints the planned split and the averages, and saves them
    (logs/training/worker_farm/replay_balance.json). A reading that fails is skipped; it never stops the round."""
    import threading
    from tools.worker_farm import controller, resources, runner, spool

    stop, samples = threading.Event(), {}
    own, peers = controller.roles(root)   # the profile's coordinator (the Worker_local in schema 1) and its workers

    def beat(role):
        try:   # the validated profile's share
            return spool.get(spool.beneath(spool.lane(controller.membership(root)["share"], role, "outbox"),
                                           "worker.json")) or {}
        except (OSError, ValueError, TypeError, KeyError):
            return {}
    planned = {f"{own}_processes": workers, **{r: {"leases": runner.room(beat(r))} for r in peers}}

    def sample():
        while not stop.wait(every):
            try:
                now = {own: resources.discover().get("cpu_percent"),
                       **{r: d.get("cpu_percent") for r, d in controller.desk_state(root).items()}}
            except Exception:  # noqa: BLE001
                continue
            for k, v in now.items():
                if isinstance(v, (int, float)):
                    samples.setdefault(k, []).append(float(v))
    thread = threading.Thread(target=sample, daemon=True)
    thread.start()

    def done():
        stop.set()
        thread.join(timeout=5)
        mean = {k: round(sum(v) / len(v), 1) for k, v in samples.items() if v}
        print("B224 replay balance: planned " + json.dumps(planned, sort_keys=True) + "; average CPU "
              + (", ".join(f"{k} {v}%" for k, v in sorted(mean.items())) or "not measured"), flush=True)
        try:
            spool.save(root / "logs" / "training" / "worker_farm" / "replay_balance.json",
                       {"planned": planned, "average_cpu_pct": mean, "samples": {k: len(v) for k, v in samples.items()},
                        "made": int(time.time())})
        except OSError:
            pass
    return done


def main(argv=None, steps: Dict[str, Callable] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The learning round: new prices, replay, train, test, verdict (read-only).")
    ap.add_argument("--binance-dir", default=str(ROOT / "data" / "klines"), help="the candles the replay reads")
    ap.add_argument("--extra-dir", default=str(ROOT / "data"), help="the folder that holds fundingRate/, metrics/ and macro/")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    ap.add_argument("--rule", default="auto_bodem", help="the exit rule the trades are replayed with")
    ap.add_argument("--workers", type=int, default=config.TRAIN_THREADS,   # 5 (was 3)
                    help="coins replayed at the same time")
    ap.add_argument("--code-changed", action="store_true", help="replay and finish the round even without new candles")
    ap.add_argument("--round-replay", choices=("full", "reuse"))
    ap.add_argument("--round-start", type=float)
    ap.add_argument("--status", default="", help="write the step and the outcome to this JSON file")
    ap.add_argument("--b406", action="store_true")
    ap.add_argument("--inside-job", action="store_true", help="the caller already holds the training lock (auto_train.py)")
    a = ap.parse_args(argv)
    if bool(a.round_replay) != (a.round_start is not None):
        ap.error("--round-replay and --round-start must be supplied together")
    lock = None
    if not a.inside_job:
        lock = runlock.acquire(Path(a.models).parent / "state" / "training.lock", attempts=5)
        if lock is None:
            print("Another training is running. Start the learning round again when it is done.", flush=True)
            return 1
    before = os.environ.get(bc.DAILY)
    previous_pause = os.environ.get(TrainingPaused.ENV)
    if a.inside_job and a.round_start is not None and a.status:
        os.environ[TrainingPaused.ENV] = str(Path(a.models).parent / "state" / "train_pause.json")
    try:
        return _round(a, {**STEPS, **(steps or {})})
    finally:
        if previous_pause is None:
            os.environ.pop(TrainingPaused.ENV, None)
        else:
            os.environ[TrainingPaused.ENV] = previous_pause
        if before is None:   # the day files' switch was this round's only
            os.environ.pop(bc.DAILY, None)
        else:
            os.environ[bc.DAILY] = before
        runlock.release(lock)


def _round(a: argparse.Namespace, steps: Dict[str, Callable]) -> int:
    klines, extra, models, out = Path(a.binance_dir), Path(a.extra_dir), Path(a.models), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    lines = [f"LEERRONDE, gemaakt op {time.strftime('%Y-%m-%d %H:%M')}"]
    from auto_train import (MEASUREMENT_ENV, MEASUREMENT_ID, measurement_admit, measurement_chain, measurement_close,
                            measurement_identity, measurement_open, measurement_stage, measurement_stamp)
    from engine.learning import training_store
    from tools import outcomes

    timings = {}
    enabled = a.inside_job and a.round_start is not None and bool(a.status)
    started_s = time.time()
    measurement = dict(schema=1, **measurement_identity({"run_id": uuid4().hex, "started_s": started_s,
                                                          "origin": "manual"}), scope="learning", bound=False,
                       state="running", source_s=started_s, ordinal=0, stages={})
    legacy_status = {}
    if enabled and Path(a.status).name == "auto_train_round.json":
        try:
            binding = json.loads(os.environ.get(MEASUREMENT_ENV, "null"))
            parent = training_store.read_fields(Path(a.status).with_name("auto_train.json"), [
                ("measurement", key) for key in ("schema", "state", *MEASUREMENT_ID)])[0].get("measurement")
            if (isinstance(parent, dict) and parent.get("schema") == 1 and parent.get("state") == "running"
                    and isinstance(binding, dict) and binding.get("run_id")
                    and binding.get("resume_id") == a.round_start and binding == measurement_identity(parent)):
                measurement.update(**binding, bound=True)
        except (OSError, ValueError, TypeError, sqlite3.Error):
            pass

    attempt = None
    if measurement["bound"]:
        start = measurement["started_s"]
        attempt = {"attempt_id": f"{measurement.get('dispatch_id') or measurement.get('log_id') or 'manual'}:{start}",
                   "started_s": start, "round_s": a.round_start}

    if a.status:
        measurement_open(measurement, "learning", "inputs", "replay", "model")
        measurement_admit(measurement, "downloads", started_s, scope="inputs", parent="learning round")
        measurement_admit(measurement, "replay", started_s, scope="replay", parent="learning round", after=("downloads",))
        measurement_chain(measurement, "model", ("timesfm", "parquet", "primary fit", "manifest",
                                                  "champion comparison", "inner verdict"), started_s,
                          parent="learning round", after=("replay",))

    def note(name, state, *, parent="learning round", at_s=None, publish=True, **details):
        if not a.status:
            return
        now = time.time()
        measurement_stage(measurement, name, state, now if at_s is None else at_s, parent=parent, **details)
        measurement["source_s"] = now
        if publish:
            try:
                status(best_effort=True)
            except Exception:  # an optional boundary write cannot end the learning round
                pass

    def measured(name, step):
        def run(*args, **kwargs):
            if name in ("download", "listings") and enabled:
                TrainingPaused.check()
            stage = {"replay": "replay", "timesfm": "timesfm", "train": "primary fit", "test": "champion comparison"}.get(name)
            if stage:
                note(stage, "running")
            start = time.monotonic()
            try:
                result = step(*args, **kwargs)
            except Exception as error:
                if stage:
                    note(stage, "paused" if isinstance(error, TrainingPaused) else "failed", reason=type(error).__name__)
                raise
            finally:
                timings[name] = timings.get(name, 0) + time.monotonic() - start
            if stage:
                if name == "replay" and result == rule_test.DEFERRED:
                    note(stage, "deferred", outcome=result, reason="worker_memory")
                elif name == "replay" and result == 3:
                    note(stage, "partial", outcome=result, reason="replay_left_out_coins")
                elif type(result) is int and result != 0:
                    note(stage, "failed", outcome=result, reason="nonzero_exit")
                else:
                    note(stage, "succeeded", outcome=result if type(result) is int else None)
            return result
        return run

    standard_champion_test = steps["test"] is champion_test.run
    steps = {name: measured(name, step) for name, step in steps.items()}

    def say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    def reserve_exam(table) -> None:
        """The newest unseen weeks, reserved before this round learns, tunes or chooses.
        A table that cannot be read does not stop the round; that round then has no exam."""
        if table is None or not Path(table).is_file():
            return
        from engine.learning import exam_window
        got = exam_window.reserve_or_skip(out, table, models)
        if "start_ms" not in got:
            say(f"  The exam window was not reserved ({got.get('why')}). This round will not sit an exam.")

    def status(*, best_effort=False, **what) -> None:
        if not a.status:
            return
        if what:
            legacy_status.clear()
            legacy_status.update(what)
        if (outcome := what.get("outcome")) is not None:
            now = time.time()
            state = "paused" if outcome == "paused" else "failed" if outcome == "failed" else (
                "partial" if what.get("report_only") else "succeeded")
            measurement.update(state=state, outcome=outcome, reason=what.get("message"), finished_s=now, source_s=now)
            for name, stage in list(measurement["stages"].items()):
                if stage["state"] == "running":
                    note(name, "paused" if state == "paused" else "interrupted", parent=stage["parent"],
                         at_s=now, publish=False, reason="learning_round_ended")
            graph = measurement["graph"]
            for name, node in graph["nodes"].items():
                if node["admission"] == "pending" and state in ("failed", "partial"):
                    measurement_admit(measurement, name, now, admission="blocked", reason="learning_round_ended")
            if state == "succeeded":
                for scope in graph["scopes"]:
                    measurement_close(measurement, scope)
        elapsed = {name: round(seconds, 3) for name, seconds in timings.items()}
        data = json.dumps({**legacy_status, "timings_s": elapsed, "measurement": measurement})
        if best_effort:
            atomic_write(a.status, data, tries=1)
        else:
            atomic_write(a.status, data)
        if what.get("outcome") in ("kept", "winner", "nothing"):   # a checkpoint is an unfinished round only
            Path(a.status).with_suffix(".checkpoint.json").unlink(missing_ok=True)

    def replay_evidence(table, before, launched_s, prior_receipt):
        if not a.status or table is None:
            return
        raw = out / (table.name.removesuffix("_tfm.csv.gz") + ".csv.gz") if table.name.endswith("_tfm.csv.gz") else table
        try:
            latest = measurement_stamp(out / rule_test.rs.STATUS)
            if latest is None or latest == prior_receipt or latest / 1e9 < launched_s - 1:
                return
            receipt_time = latest / 1e9
            found = rule_test.rs.read_status(out)
            if found.get("table") != raw.name:
                return
            values = {key: found[key] for key in ("replayed", "reused", "coins_resumed")
                      if type(found.get(key)) is int and found[key] >= 0}
            if values and (stage := measurement["stages"].get("replay")):
                note("replay", stage["state"], at_s=receipt_time, publish=False, counts=values,
                     outcome=stage.get("outcome"), reason=stage.get("reason"))
            same_table = before == (table, table.stat().st_mtime_ns)
            note("table join", "reused" if same_table else "resolved", outcome=raw.name,
                 parent="replay", at_s=receipt_time, publish=False)
            parity = found.get("parity")
            if isinstance(parity, list) and all(isinstance(item, dict) and type(item.get("same")) is bool for item in parity):
                matched = sum(item["same"] for item in parity)
                note("replay parity", "skipped" if not parity else "succeeded" if matched == len(parity) else "failed",
                     outcome="fallback" if found.get("fallback") else None, parent="replay", at_s=receipt_time, publish=False,
                     progress={"done": matched, "total": len(parity), "unit": "samples", "kind": "matched"})
            coverage = raw.with_name(raw.name + ".fill.json")
            if not same_table and coverage.is_file() and (coverage_s := coverage.stat().st_mtime) >= launched_s - 1:
                note("replay coverage", "succeeded", outcome=coverage.name, parent="replay", at_s=coverage_s, publish=False)
        except (OSError, ValueError, TypeError):
            return  # the wrapper cannot identify a current receipt

    missing = ""   # coins a report-only round goes on without

    def stop(text: str, retry: bool = False) -> int:
        say(f"STOPPED: {text}")
        say("The champion model is unchanged. Restart the learning round after resolving the error.")
        report = out / f"leerronde-mislukt_{stamp}.txt"
        atomic_write(report, "\n".join(lines) + "\n")
        status(outcome="failed", report=str(report), message=text, **({"retry": True} if retry else {}))
        return 1

    # The parent owns the round id and the outer step ledger. This receipt owns progress inside the learning subprocess.
    receipt = Path(a.status).with_suffix(".checkpoint.json") if enabled else None
    identity = [a.round_start, a.round_replay, a.rule]
    def table_digest(stage, table):
        return manifest.table_inputs(table) if stage == "fit" else manifest.sha256(table)

    saved = {}
    if receipt and receipt.is_file():
        try:
            record = json.loads(receipt.read_text(encoding="utf-8"))
            same_round = record["round"] == identity
        except (OSError, ValueError, KeyError, TypeError):
            return stop("Cannot read the training checkpoint. Its original receipt is required.")
        if same_round:
            saved = record
    phase = saved.get("next", "download")
    ranking = saved.get("outcome_rank")
    table = None
    fresh = False
    if saved:
        if phase not in ("download", "replay", "forecast", "parquet", "fit"):
            return stop("Unrecognized training checkpoint.")
        if phase in ("forecast", "parquet", "fit"):
            name = saved["table"]
            if Path(name).name != name or not name.startswith("trades_") or not name.endswith(".csv.gz"):
                return stop("Invalid training checkpoint table.")
            table = out / name
            if not table.is_file() or table_digest(phase, table) != saved["sha256"]:
                return stop("Checkpoint table is missing or changed; resume requires its original contents.")
        missing = saved["missing"]
        if saved["daily"]:
            os.environ[bc.DAILY] = "1"
        else:
            os.environ.pop(bc.DAILY, None)
        stamp, lines, timings = saved["stamp"], saved["lines"], saved["timings"]
        say(f"Resuming the saved round at {phase}.")
        stages = ("downloads", "replay", "timesfm", "parquet")
        for stage in stages[:("download", "replay", "forecast", "parquet", "fit").index(phase)]:
            note(stage, "reused", publish=False, reason="resume_checkpoint")

    def save_checkpoint(next_stage, current_table=None):
        data = {"round": identity, "next": next_stage, "daily": os.environ.get(bc.DAILY) == "1",
                "missing": missing, "stamp": stamp, "lines": lines, "timings": timings, "outcome_rank": ranking}
        if current_table is not None:
            data.update(table=current_table.name, sha256=table_digest(next_stage, current_table))
        atomic_write(receipt, json.dumps(data))

    def checkpoint(next_stage, current_table=None):
        save_checkpoint(next_stage, current_table)
        status(outcome="paused", step=next_stage)
        return 0

    def boundary(next_stage, current_table=None):
        if not receipt:
            return False
        save_checkpoint(next_stage, current_table)
        if TrainingPaused.requested():
            status(outcome="paused", step=next_stage)
            return True
        return False

    def download_prices():
        # 1. new prices
        had = newest_month(klines)
        status(step="1 of 5: new prices")
        print(f"Stap 1 van 5: nieuwe koersen ophalen bij Binance (de koersen lopen nu t/m {had or 'niets'}) ...", flush=True)
        per_coin = ["--interval", "1m,4h,1d", "--candles-out", str(klines), "--workers", "3",
                    "--metrics", "--metrics-out", str(xi._folder(extra, "metrics")),
                    "--funding", "--funding-out", str(xi._folder(extra, "fundingRate"))]
        if a.status:
            measurement_chain(measurement, "inputs", ("coin discovery", "new coin downloads", "monthly inputs",
                                                       "daily inputs", "archive inputs", "open-interest backfill"),
                              time.time(), parent="downloads")
            measurement_close(measurement, "inputs")
        note("coin discovery", "running", parent="downloads")
        coins = new_coins(klines, models.parent, steps)   # every coin Live scans that Binance has, from its listing
        note("coin discovery", "resolved", parent="downloads")
        total = len(coins["new"])
        successful = 0
        if total:
            note("new coin downloads", "running", parent="downloads",
                 progress={"done": 0, "total": total, "unit": "coin downloads", "kind": "successful"})
        for sym, first in coins["new"].items():
            print(f"  {sym}: new in the replay, its history from {first} ...", flush=True)
            if steps["download"](["--symbols", sym, "--start", first, *per_coin]) != 0:
                print(f"  {sym}: not whole yet; the next round goes on with it", flush=True)
            else:
                successful += 1
        note("new coin downloads", "skipped" if not total else "succeeded" if successful == total else "partial",
             parent="downloads", reason="no_new_coin_downloads_admitted" if not total else None,
             progress={"done": successful, "total": total, "unit": "coin downloads", "kind": "successful"})
        note("monthly inputs", "running", parent="downloads")
        if steps["download"](["--symbols", ",".join(coins["all"]), "--start", had or FIRST, *per_coin,
                              "--fear-greed", "--coinbase", "--dvol",   # the rule test's Coinbase premium and DVOL
                              "--macro-out", str(xi._folder(extra, "macro"))]) != 0:
            note("monthly inputs", "failed", parent="downloads", reason="incomplete_download", publish=False)
            note("downloads", "failed", reason="monthly_inputs_failed", publish=False)
            return stop("Some price data could not be fetched.")
        note("monthly inputs", "succeeded", parent="downloads")
        month = time.strftime("%Y-%m", time.gmtime())   # the running month, from Binance's day files
        note("daily inputs", "running", parent="downloads")
        try:   # never a reason to stop the round: without it the replay ends with the month files, as before
            got = steps["download"](["--symbols", ",".join(coins["all"]), "--start", month, "--end", month, "--daily",
                                     *per_coin])
            say(daily_said(klines, month, got))
            os.environ[bc.DAILY] = "1"   # the replay, TimesFM and every later step of this round read the whole days
            note("daily inputs", "succeeded" if got == 0 else "partial", parent="downloads",
                 outcome=got if type(got) is int else None)
        except Exception as e:  # noqa: BLE001
            note("daily inputs", "paused" if isinstance(e, TrainingPaused) else "failed",
                 parent="downloads", reason=type(e).__name__)
            say(f"1. B312: this month's day candles were not read ({type(e).__name__}: {e}); the replay ends with the "
                "month files.")
        note("archive inputs", "running", parent="downloads")
        archive_from = time.monotonic()
        try:   # never a reason to stop the round; B311: at most ARCHIVE_MINUTES of it per round
            got = steps["download"](["--survivors", "--interval", "", "--start", FIRST, "--candles-out", str(klines),
                                     "--funding-out", str(xi._folder(extra, "fundingRate")),
                                     "--keep-free-gb", str(KEEP_FREE_GB), "--workers", "3",
                                     "--max-minutes", str(ARCHIVE_MINUTES)])
        except Exception as e:  # noqa: BLE001
            got = f"{type(e).__name__}: {e}"
        archive_state = "failed" if isinstance(got, str) else "deferred" if got == 2 else (
            "succeeded" if got == 0 else "partial")
        note("archive inputs", archive_state, parent="downloads", outcome=got if type(got) is int else None,
             reason=got[:200] if isinstance(got, str) else "disk_floor" if got == 2 else None, publish=False)
        if got != 0:
            say("1. B156: Binance's archive (delisted and never watched coins) is not whole here yet"
                + (f" (the download failed: {got})" if isinstance(got, str) else
                   f" (at most {ARCHIVE_MINUTES} minutes of it per round, B311; see the download's lines)")
                + ". This round goes on with the candles it has; the next round fetches the rest.")
        try:   # the minutes of ARCHIVE_MINUTES the archive left; never a reason to stop the round
            metrics = xi._folder(extra, "metrics")
            remaining = ARCHIVE_MINUTES - (time.monotonic() - archive_from) / 60
            note("open-interest backfill", "running", parent="downloads")
            say(metrics_backfill(klines, metrics, models.parent / "state" / BACKFILL, steps, remaining))
            note("open-interest backfill", "resolved", parent="downloads")
        except Exception as e:  # noqa: BLE001
            note("open-interest backfill", "failed", parent="downloads", reason=type(e).__name__)
            say(f"1. B339: the open-interest back-fill did not run ({type(e).__name__}: {e}); the next round tries again.")
        have = newest_month(klines)
        say(f"1. Nieuwe koersen: de koersen lopen nu t/m {have}." if have != had else
            f"1. Nieuwe koersen: geen nieuwe maand. De koersen lopen t/m {have or 'niets'}.")

    if phase == "download":
        note("downloads", "running", publish=False)
        try:
            rc = download_prices()
        except TrainingPaused:
            return checkpoint("download")
        if rc is not None:
            return rc
        download_rows = (row["state"] for row in measurement["stages"].values() if row["parent"] == "downloads")
        note("downloads", "partial" if any(state in ("failed", "partial", "paused") for state in download_rows) else "resolved")
        if boundary("replay"):
            return 0

    if phase in ("download", "replay"):
        # 2. The automatic round always checks parity. It only rejoins the table when its inputs changed or a full is due.
        table = ta.newest_table(out)
        before = (table, table.stat().st_mtime_ns) if table else None
        fresh = a.code_changed or table is None or any(f.stat().st_mtime > table.stat().st_mtime
                                                        for f in klines.glob("*/1m/*-1m-????-??.zip"))
        if not fresh and not a.inside_job and any(
                f.stat().st_mtime >= table.stat().st_mtime for f in out.glob("leerronde_*.txt")):
            print("No new price data. A learning round already used this table.", flush=True)
            for stage in ("replay", "timesfm", "parquet", "primary fit", "manifest", "champion comparison", "inner verdict"):
                note(stage, "skipped", publish=False, reason="no_new_inputs")
            reserve_exam(table)
            status(outcome="nothing")
            return 0
        if fresh or a.inside_job:
            if a.status:
                measurement_chain(measurement, "replay", ("table join", "replay parity", "replay coverage", "rule report"),
                                  time.time(), parent="replay")
            status(step="2 of 5: replaying and checking parity")
            print("Stap 2 van 5: naspelen en de parity check ...", flush=True)
            try:   # the coins the previous replay left out; failing again on its retry makes this round report-only
                before_lost = failed_coins(json.loads((out / rule_test.LEFT_OUT).read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                before_lost = set()
            last = max(out.glob("leerronde*.txt"), key=lambda f: f.stat().st_mtime, default=None)
            if not (last and last.name.startswith("leerronde-mislukt_") and time.time() - last.stat().st_mtime < 3 * 3600):
                before_lost = set()   # a retry only right after a stopped round (it retries in ~1 h), never a stale file
            start = full_start(out, a.round_start) if a.round_replay == "full" else a.round_start
            if ranking is None:
                top_month, top, listed_now, kept = top_coins(
                    klines, keep={*download_binance.SYMBOLS, *download_binance.live_coins(models.parent)})
                ranking = {"rank_month": top_month, "ranked": top, "primary_extra": kept, "listed": listed_now,
                           "window": outcomes.scope_window(klines, top, int(time.time() * 1000)), "origin": attempt}
                if receipt:
                    save_checkpoint("replay")
            top_month, top, listed_now, kept = (ranking[k] for k in ("rank_month", "ranked", "listed", "primary_extra"))
            if top:
                say(f"  Replay: {len(top)} most traded coins of {top_month} plus {len(kept)} always-kept coins "
                    f"(of {listed_now} listed)")
                top = top + kept
                say("  B341: survivors only, results can look better than a test that includes removed coins")
            else:
                say("  Replay: no quote volume on disk to rank the coins by; every coin with candles, as before B341.")
            top = top or None
            if a.round_replay == "full":
                try:   # a log line only: never a reason to stop the round; B360: the coins this replay is given
                    print(kept_said(out, klines, start, top), flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"Full replay (B342): units not counted ({type(e).__name__}: {e}).", flush=True)
            replay_plan =["--round-replay", a.round_replay, "--round-start", str(start)] if a.round_replay else []
            parity_route = table_route = ranked_route = nullcontext()
            if (a.inside_job and a.round_replay and klines == ROOT / "data" / "klines"
                    and extra == ROOT / "data" and out == ROOT / "logs" / "training"
                    and (ROOT / "state" / "worker_farm.json").is_file()):
                from tools.worker_farm import controller, parity_work, table_work

                ranked_route = controller.replay_route(ROOT, rule_test, a.rule,
                                                       fresh_since=start if a.round_replay == "full" else None, coins=top)
                if a.round_replay == "reuse":
                    parity_route = parity_work.route(ROOT, rule_test)
                    table_route = table_work.route(ROOT, rule_test)
            from tools.worker_farm import controller, resources

            pool_lead_cores = resources.pool_lead_training_cores() if a.inside_job else None
            replay_workers = min(a.workers, pool_lead_cores or REPLAY_WORKERS)
            own = "pool_lead" if pool_lead_cores else controller.roles(ROOT)[0]
            basis = "two cores reserved; starts subject to commit memory" if pool_lead_cores else "one per real core"
            print(f"  B343: the {resources.NAMES[own]} replays up to {replay_workers} coins side by side "
                  f"({basis}).", flush=True)
            sampler = _balance(ROOT, replay_workers) if a.inside_job and (ROOT / "state" / "worker_farm.json").is_file() else None
            print(f"  Replay: {len(top) if top else sum((d / '1m').is_dir() for d in klines.glob('*'))} coins (B156: each "
                  "between its listing and delisting date).", flush=True)
            prior_receipt = measurement_stamp(out / rule_test.rs.STATUS) if a.status else None
            prior_scope = outcomes._verified_scope(out, rule_test.rs.read_status(out)) if enabled else None
            replay_launched_s = time.time()
            try:
                with parity_route, table_route, ranked_route:
                    rc = steps["replay"](["--binance-dir", str(klines), "--extra-dir", str(extra), "--rule", a.rule,
                                          "--workers", str(replay_workers), "--out-dir", str(out),
                                          "--symbols", ",".join(top or ["alle"]),
                                          *(["--check-parity"] if a.inside_job else []), *replay_plan])
            except TrainingPaused:
                return checkpoint("replay")
            finally:
                if sampler is not None:
                    sampler()
            if rc == 3:   # coins left out after 3 tries: never a table without them
                try:
                    left = json.loads((out / rule_test.LEFT_OUT).read_text(encoding="utf-8"))
                    lost, why = ", ".join(left["coins"]), left.get("why") or {}
                    said = "; ".join(f"{c}: {why[c]}" for c in left["coins"] if c in why)   # the real reason
                except (OSError, ValueError, KeyError, TypeError, AttributeError):
                    left, lost, said = {}, "some coins", ""
                partial = out / str(left.get("table") or "-")
                # B360 retry: a coin still deferred for memory keeps the explicit retry; report-only would never replay it
                if before_lost and failed_coins(left) & before_lost and partial.is_file() and not left.get("deferred"):
                    missing = lost   # the same coin failed on its retry: go on without it, a report only
                    say(f"2. Naspelen: REPORT ONLY. The replay left out {missing} again on its retry"
                        f"{' (' + said + ')' if said else ''}; this round goes on without it and can never replace the "
                        "champion or the Live/Demo models.")
                else:
                    return stop(f"the replay left out {lost} ({said or 'see the round log and logs/training/replay_faults.log'}). "
                                "The next try, in about an hour, replays only those.", retry=True)
            elif rc == rule_test.DEFERRED:   # no start had room in the commit memory; nothing was discarded
                return stop("the replay was deferred: the commit memory stayed under what a worker start needs (see the "
                            "round log). The next try, in about an hour, goes on from here.", retry=True)
            elif rc != 0:
                return stop("The replay failed.")
            if missing:
                table = partial
                fresh = True
            elif a.inside_job:
                table = ta.newest_table(out)
                if table is None:
                    note("replay", "failed", reason="joined_table_missing", publish=False)
                    return stop("The replay produced no table.")
                fresh = before != (table, table.stat().st_mtime_ns) or not table.name.endswith("_tfm.csv.gz")
            if rc == 0:
                note("rule report", "succeeded", parent="replay", publish=False)
                replay_evidence(table, before, replay_launched_s, prior_receipt)
                if enabled:
                    replay = rule_test.rs.read_status(out)
                    made = replay.get("made_s")
                    reused = None if type(made) in (int, float) and made >= replay_launched_s else prior_scope or {}
                    outcomes.bind_scope(out, ranking, attempt, reused=reused)
            elif missing:
                note("rule report", "partial", parent="replay", publish=False, reason="replay_left_out_coins")
            measurement_close(measurement, "replay")
        else:
            note("replay", "reused", reason="matching_table", publish=False)
    else:
        fresh = phase == "forecast"
        if enabled:
            applicable = outcomes._verified_scope(out, rule_test.rs.read_status(out))
            raw = table.name.replace("_tfm.csv.gz", ".csv.gz")
            if applicable is None or applicable["table"] != raw:
                applicable = {}
            outcomes.bind_scope(out, ranking, attempt, reused=applicable)

    if fresh and table is not None and table.name.endswith("_tfm.csv.gz"):
        table = table.with_name(table.name.removesuffix("_tfm.csv.gz") + ".csv.gz")
    if fresh and boundary("forecast", table):
        return 0
    if phase != "fit":
        if fresh:
            print("Stap 2 van 5: TimesFM voor de nieuwe kwartieren ...", flush=True)
            source_table = table if enabled or missing else None
            forecast_args = ["--binance-dir", str(klines), "--out-dir", str(out)]
            if source_table:
                forecast_args += ["--table", str(source_table)]
            timesfm_route = nullcontext()
            if (a.inside_job and klines == ROOT / "data" / "klines" and out == ROOT / "logs" / "training"
                    and (ROOT / "state" / "worker_farm.json").is_file()):
                from tools.worker_farm import timesfm_work   # the desktops take batches beside POOL_LEAD

                timesfm_route = timesfm_work.route(ROOT, add_timesfm)
            try:
                with timesfm_route:
                    forecast_rc = steps["timesfm"](forecast_args)
            except TrainingPaused:
                return checkpoint("forecast", table)
            if forecast_rc != 0:
                return stop("Could not add TimesFM forecasts.")
            enriched = source_table.with_name(source_table.name.removesuffix(".csv.gz") + "_tfm.csv.gz") if source_table else ""
            table = ta.newest_table(out, str(enriched))
            if table is None:
                note("timesfm", "failed", reason="enriched_table_missing", publish=False)
                return stop("The replay produced no table.")
            if boundary("parquet", table):
                return 0
        if fresh or phase == "parquet":
            note("parquet", "running")
            try:   # the Parquet copy every later step reads from; without pyarrow or on a failure, the csv.gz
                if ta.write_parquet(table):
                    print(f"  Parquet copy: {ta.parquet_of(table).name}", flush=True)
                    note("parquet", "succeeded")
                else:
                    note("parquet", "skipped", reason="no_parquet_written")
            except Exception as e:  # noqa: BLE001  never a reason to stop the round: read() keeps the csv.gz then
                note("parquet", "failed", reason=type(e).__name__)
                ta.parquet_of(table).with_name(ta.parquet_of(table).name + ".new").unlink(missing_ok=True)
                print(f"  No Parquet copy ({type(e).__name__}: {e}); the steps read the csv.gz.", flush=True)
            say(f"2. Naspelen: nieuwe tabel {table.name}.")
            if rule_test.rs.read_status(out).get("table") == table.name.replace("_tfm", ""):   # what it reused
                say("   " + rule_test.rs.said(rule_test.rs.read_status(out)))
        else:
            note("timesfm", "reused", reason="existing_enriched_table")
            note("parquet", "skipped", reason="no_new_enriched_table")
            say(f"2. Naspelen: overgeslagen, de tabel {table.name} kent deze koersen al.")
            if a.inside_job:
                say("   " + rule_test.rs.said(rule_test.rs.read_status(out)))

    if phase == "fit" and TrainingPaused.requested():
        return checkpoint("fit", table)
    if phase != "fit" and boundary("fit", table):
        reserve_exam(table)
        return 0

    # 3. train aside; the model in place is the champion and stays where it is until the test is won.
    # reserve the exam weeks before this fit and before the later walk-forward, Optuna and selector reads.
    reserve_exam(table)
    place = models / f"lightgbm_all_{ta.rule_of(table)}.txt"
    mine = models / "uitdager" / place.name
    champion = place if place.exists() else None
    if getattr(a, "b406", False):
        from engine.learning import learned_loop
        if pin := learned_loop.active_bundle(models.parent):
            champion = learned_loop.bundle_path(models.parent, pin) / learned_loop.ENTRY
    tables = manifest.table_inputs(table)
    plan, plan_id = refit_plan(models.parent, tables, out, a.rule) if a.inside_job else (None, None)
    # what decides the fit (the plan's kept inputs, the policy's code) is part of its identity; counts and times
    # in the plan's receipt are not, so unchanged data never refits
    fit = (manifest.fit_inputs(models.parent, tables, ONE_MODEL_CODE, manifest.packages()) if plan is None else
           manifest.fit_inputs(models.parent, [tables, plan_id], (*ONE_MODEL_CODE, "tools/refit_policy.py"),
                               manifest.packages()))
    own_feedback = out / "own_feedback.json"
    if getattr(a, "b406", False) and own_feedback.is_file():
        fit = manifest.digest([fit, manifest.sha256(own_feedback)])
    fitted_file = out / f"one_model_inputs_{a.rule}.json"
    try:
        fitted = json.loads(fitted_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        fitted = {}
    if not isinstance(fitted, dict):
        fitted = {}

    def pin() -> None:
        note("manifest", "running")
        try:
            sitting = manifest.make(models.parent, table, (champion, mine if not fitted.get("judged") else None),
                                    klines, extra, stamp)
            sitting["training_inputs"] = {"one_model": fitted}
            if ranking and not missing:
                markets = ranking["ranked"] + ranking["primary_extra"] or rule_test.tm.binance_markets(klines, "alle")
                try:
                    sitting["b392_prospective"] = evidence.replay_source(sitting, table, klines, markets)
                except (OSError, ValueError, TypeError, KeyError):
                    pass   # a missing input cannot qualify the prospective test, but B151's baseline still gets written
            pinned = manifest.write(out, sitting)
            say(f"   Manifest: {pinned.name}.")
            note("manifest", "succeeded", outcome=pinned.name)
        except Exception as e:  # noqa: BLE001  never a reason to stop the round
            note("manifest", "failed", reason=type(e).__name__)
            print(f"  No manifest ({type(e).__name__}: {e}).", flush=True)

    def observed_reader(observed):
        return observed[0] if observed and all(item == observed[0] for item in observed) else None

    from engine.learning.learned_loop import drift_open
    if drift_open(Path(models).parent):
        fitted = dict(fitted)
        fitted["hash"] = None
        fitted["judged"] = False
        say("Drift is open: the champion is trained again at this boundary.")
    if fitted.get("hash") == fit and fitted.get("judged"):
        note("primary fit", "reused", reason="unchanged_already_judged_fit")
        note("champion comparison", "skipped", reason="fit_already_judged")
        note("inner verdict", "skipped", reason="fit_already_judged")
        say(f"3. One model: {manifest.unchanged_since(fitted)}.")
        if a.inside_job:
            pin()
        status(outcome="nothing", table=str(table), table_inputs=tables, primary_reader=fitted.get("primary_reader"))
        return 0
    status(step="3 of 5: training")
    if fitted.get("hash") == fit and mine.is_file() and manifest.sha256(mine) == fitted.get("model"):
        note("primary fit", "reused", reason="saved_fit_matches")
        say(f"3. One model: {manifest.unchanged_since(fitted)}. Testing the existing fit.")
    else:
        print("Stap 3 van 5: het ene model trainen ...", flush=True)
        with ta.observe_primary_reads(table if enabled else None) as observed:
            rc = steps["train"](["--table", str(table), "--out", str(mine), "--out-dir", str(out),
                                 *(["--refit-plan", json.dumps(plan, sort_keys=True)] if plan is not None else [])])
        primary_reader = observed_reader(observed)
        if plan is not None and rc == ta.TOO_FEW:
            note("primary fit", "skipped", outcome=rc, reason="too_few_eligible_rows")
            fitted = {"hash": fit, "trained_s": time.time(), "judged": True, "too_few_eligible": True,
                      "refit_plan": plan_id, "primary_reader": primary_reader}
            atomic_write(fitted_file, json.dumps(fitted))
            say("3. One model: too few rows with every fast input known for a fit; the champion stays.")
            note("champion comparison", "skipped", reason="too_few_eligible_rows")
            note("inner verdict", "skipped", reason="too_few_eligible_rows")
            if a.inside_job:
                pin()
            status(outcome="nothing", table=str(table), table_inputs=tables, primary_reader=primary_reader)
            return 0
        if rc != 0 or not mine.exists():
            if rc == 0:
                note("primary fit", "failed", reason="model_missing")
            return stop("Training failed.")
        fitted = {"hash": fit, "model": manifest.sha256(mine), "trained_s": time.time(), "primary_reader": primary_reader,
                  **({"refit_plan": plan_id} if plan is not None else {})}
        atomic_write(fitted_file, json.dumps(fitted))
        say(f"3. Trainen: het ene model is getraind op {table.name}.")
    demo_candidate, complete_candidate = None, False
    if getattr(a, "b406", False):
        demo_candidate, complete_candidate = learned_loop.try_publish_candidate(models.parent, mine, partial=bool(missing))
        if demo_candidate:
            say(f"Demo candidate {demo_candidate[:16]} published.")
    if enabled and TrainingPaused.requested():
        return checkpoint("fit", table)   # the fit receipt above verifies the model before reuse
    pin()   # before the test

    # 4. the test
    status(step="4 of 5: champion test")
    print("Stap 4 van 5: de toets ...", flush=True)
    champions = ["breakout", "massa", *([str(champion)] if champion else [])]
    try:
        with ta.observe_primary_reads(table if enabled else None) as observed:
            entry_context = {"entry_root": models.parent} if enabled and standard_champion_test else {}
            text, won = steps["test"](table, str(mine), champions, **entry_context)
        if enabled and observed_reader(observed) != fitted.get("primary_reader"):
            fitted["primary_reader"] = None
    except ValueError as e:
        return stop(f"the exam could not run: {e}")
    atomic_write((out / f"toets_{place.stem}_{stamp}.txt"), text.rstrip("\n") + "\n" + manifest.line(out, table) + "\n")
    say("4. De toets, het nieuwe model tegen:")
    for c, w in zip(champions, won):
        say(f"     {champion_test.FIXED.get(c) or 'de kampioen ' + Path(c).name}: {'gewonnen' if w else 'verloren'}")
    bands = text.split("B293 SCORE BANDS", 1)   # the same test trades by score band, from the test's own report
    for row in ("B293 SCORE BANDS" + bands[1]).split("\n\n")[0].splitlines() if len(bands) == 2 else ():
        say(f"  {row}")
    for row in text.splitlines():
        if row.startswith("B392 COST-AWARE BREAKOUT"):
            say(row)

    # 5. the verdict: against the champion, and without one against what Live does
    note("inner verdict", "running", publish=False)
    status(step="5 of 5: verdict")
    win = bool(won[-1] if champion else won[0])
    if demo_candidate and not missing:
        learned_loop.record_candidate_comparison(models.parent, demo_candidate, win, complete_candidate)
    waiting = False
    problems = ta.damage_problems(out)   # a damaged table read in this round is a named problem line
    for p in problems:
        say(p)
    if missing:   # never a model from a table without every coin
        _move(mine, models / "afgevallen" / f"{mine.stem}_reportonly_{stamp}{mine.suffix}")
        say(f"UITSLAG: REPORT ONLY, missing coins: {missing}. The champion and the Live/Demo models stay as they are.")
        report = out / f"leerronde_{stamp}.txt"
        atomic_write(report, "\n".join(lines) + "\n")
        note("inner verdict", "partial", outcome="report_only", reason="replay_left_out_coins", publish=False)
        status(outcome="kept", report=str(report), report_only=True, missing=missing.split(", "), problems=problems,
               message=f"Report only: the replay left out {missing} twice; nothing replaced.")
        return 0
    if demo_candidate and not complete_candidate:
        _move(mine, models / "afgevallen" / f"{mine.stem}_paper_{stamp}{mine.suffix}")
        say("Demo is running the entry model. Exam admission needs fitted exit choice and timing.")
    elif win and (champion or getattr(a, "b406", False)):   # it waits for the final exam; the champion keeps its place until it passes
        say("UITSLAG: DE UITDAGER WINT DE TOETS")
        slot = wait_for_exam(models, place, mine, train=out, control=champion)
        waiting = True
        if slot != waiting_path(models, place):   # queued behind the waiting one, never set aside unexamined
            say(f"  B279: a frozen candidate already waits; this winner is frozen and queued in {slot.parent} "
                f"({len(queued(models, place))} in the queue); it sits the exam after the ones frozen before it.")
        else:
            say(f"  B145: the new model is frozen and waits in {slot} for the rolling final exam; "
                f"the champion stays in {place} until it passes. Live is unchanged.")
    elif win:
        say("UITSLAG: DE UITDAGER WINT")
        _move(mine, place)
        say("  The first model starts in observe mode.")
    else:
        say("UITSLAG: DE KAMPIOEN BLIJFT")
        if champion:
            lost = models / "afgevallen"
            lost.mkdir(parents=True, exist_ok=True)
            _move(mine, lost / f"{mine.stem}_{stamp}{mine.suffix}")
            say(f"  Het nieuwe model is verplaatst naar {lost}. De kampioen staat nog op zijn plek: {place}.")
        else:
            _move(mine, place)
            say("  The first model starts in observe mode.")
    say("  The model stays in observe mode in Live until explicitly approved.")
    say("  Look in the same folder for the regeltest_, een_model_ and toets_ reports.")
    report = out / f"leerronde_{stamp}.txt"
    atomic_write(report, "\n".join(lines) + "\n")
    atomic_write(fitted_file, json.dumps({**fitted, "judged": True}))
    note("inner verdict", "succeeded", outcome="awaiting_exam" if waiting else "winner" if win else "kept",
         publish=False)
    status(outcome="winner" if win else "kept", report=str(report), table=str(table), table_inputs=tables, problems=problems,
           primary_reader=fitted.get("primary_reader"),
           **({"waiting": True} if waiting else {}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
