"""Loads and replays the prior model in the engine exam.

Its signals and inputs come from the desk's own replay of breakout on the exam months, made in its own process while the round does its other
steps. Two of its inputs are TimesFM forecasts, 0.1 seconds and more each, so one is only made for
a signal whose decision some forecast could change (reach() gives a lowest and a highest score for any forecast, from the trees), and
only when its account has room for that signal (Word).
"""
import gzip
import inspect
import json
import math
import os
import io
import re
from importlib import metadata
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time
import zipfile
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor

if __name__ == "__main__":   # launched by path: the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
    sys.path.insert(1, str(Path(sys.path[0]) / "tools"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from engine.core import exam_lock  # noqa: E402
from engine.core.state import atomic_output, atomic_write  # noqa: E402
from engine.learning import frozen_round, manifest, replay_store as rule_store  # noqa: E402
from engine.learning.engine_model import START, later  # noqa: E402
from engine.market.extra_inputs import CLOSES_SINCE, bc  # noqa: E402

MODEL = Path("models/lightgbm_all_auto_bodem.txt")
OLD_CHAMPION = "e2916df29daa57225e7150a490c581335e91987ee560812d020c4ccba0d67eb0"   # the one CRITERIA D names; any other file is not the comparison
HOME = "closed-until-the-lock"   # everything of the old champion's exam months lies here; entries() opens it, with the round's lock only
CLOSES, LOOKS_BACK, MINUTE = "closes", 16, 60_000   # the shortest forecast reads 64 quarters
INPUTS = "undecided.parquet"   # the inputs of the signals only a forecast decides
SIGNALS, FAULT, LOG, STOP = "entries.parquet", "fault.txt", "log.txt", "stop"
COSTS = "fill_calibration.json"
INCOMPLETE = "the old champion's replay is incomplete for "
TFM = ("tfm_15m_bps", "tfm_15m_width_bps")
STORE = Path("logs/training/engine/closed-replay-store")   # the replay's own months, kept for a next round: each file's name is the digest of all it was made from
TOGETHER = 32   # forecasts asked at a time
BLOCK = 1 << 26   # bytes of the trades table read at a time
LIGHT = pa.schema([("symbol", pa.string()), ("decision_ms", pa.int64()), ("side", pa.int8()), ("sure", pa.bool_()), ("row", pa.int64())])
CLOSE_ERRORS = (OSError, ValueError, IndexError, TypeError, EOFError, OverflowError, RuntimeError, zlib.error)


def borders(model, free):
    """Per input in free one number for every stretch between the borders the trees know: its upper border, which goes left as all below it."""
    places, found = [model["feature_names"].index(name) for name in free], [set() for _ in free]

    def look(node):
        if "split_feature" in node:
            if node["split_feature"] in places:
                found[places.index(node["split_feature"])].add(node["threshold"])
            look(node["left_child"])
            look(node["right_child"])
    for tree in model["tree_info"]:
        look(tree["tree_structure"])
    return [np.array([*sorted(one), np.inf]) for one in found]


def reach(booster, x, free):
    """Per row a number under the lowest and one above the highest score the model can give when the inputs in free may be any number: the sum of
    each tree's own lowest (or highest) value over every cell between the borders the trees know. Where both are on one side of 0 no forecast can
    change the decision. The true limits lie closer, but to add up all trees in every cell takes an hour for all coins, and Word asks only the few
    signals there is room for."""
    model = booster.dump_model()
    names, trees = model["feature_names"], [tree["tree_structure"] for tree in model["tree_info"]]
    places, sides = [names.index(name) for name in free], borders(model, free)
    cells = np.meshgrid(*sides, indexing="ij") if places else [np.zeros(1)]

    def left(node, column):
        unknown = np.isnan(column)
        if node["decision_type"] == "==":   # the strategy's number, one of a set
            return np.isin(column, [int(one) for one in str(node["threshold"]).split("||")])
        if node["missing_type"] == "Zero":
            unknown |= np.abs(column) <= 1e-35
        elif node["missing_type"] == "None":
            column, unknown = np.where(unknown, 0.0, column), np.zeros(len(column), dtype=bool)
        return np.where(unknown, node["default_left"], column <= node["threshold"])

    def ways(node, rows):
        """(the few different values over the cells, which of them each row has), only along the ways these rows really go."""
        if "split_feature" not in node:
            return np.full((1, cells[0].size), node["leaf_value"]), np.zeros(len(rows), dtype=np.int64)
        if node["split_feature"] not in places:
            goes, out = left(node, x[rows, node["split_feature"]]), np.empty(len(rows), dtype=np.int64)
            tables, before = [], 0
            for side, child in ((goes, "left_child"), (~goes, "right_child")):
                if side.any():
                    table, which = ways(node[child], rows[side])
                    out[side] = which + before
                    before += len(table)
                    tables.append(table)
            return np.concatenate(tables), out
        (one, first), (two, second) = ways(node["left_child"], rows), ways(node["right_child"], rows)
        pairs, which = np.unique(first * len(two) + second, return_inverse=True)
        return np.where(cells[places.index(node["split_feature"])].ravel() <= node["threshold"], one[pairs // len(two)], two[pairs % len(two)]), which.ravel()

    everyone = np.arange(len(x))
    made = [ways(tree, everyone) for tree in trees]
    low, high = (sum(getattr(table, end)(axis=1)[which] for table, which in made) for end in ("min", "max"))   # each tree at its own best cell
    return low, high


def begin(root, folder, window, pins):
    """Starts the preparation in its own process at idle priority, beside the round's other steps: its replay and forecasts are inputs of a
    model that is fixed already. Returns the process, or None when it is done."""
    home = Path(folder) / HOME
    if ready(home, pins, window, root=root):
        return None
    home.mkdir(parents=True, exist_ok=True)
    if (home / FAULT).is_file():   # why the attempt before this one ended stays there to be read
        os.replace(home / FAULT, home / f"earlier-{FAULT}")
    for name in (STOP, SIGNALS, INPUTS):   # what can not be read, or was made by another model, is made again
        (home / name).unlink(missing_ok=True)
    kind = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS} if os.name == "nt" else {}
    with open(home / LOG, "ab") as out:
        return subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), str(Path(root).resolve()), str(Path(folder).resolve()), *map(str, window), *pins],
                                cwd=root, stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "3", bc.DAILY: "0", CLOSES_SINCE: str(later(window[0], -4)), frozen_round.TrainingPaused.ENV: str(home / STOP)}, **kind)


def ready(home, pins, window, *, root=None):
    """The entries stand there whole, made by this model for these months."""
    try:
        note = json.loads(pq.read_table(home / SIGNALS).schema.metadata[b"note"])
        return (isinstance(note["lost_minutes_by_month"], dict)
                and [note["model_sha256"], note["about_sha256"], note["window"], note["inputs_sha256"]]
                == [*pins, list(window), manifest.sha256(home / INPUTS)]
                and (root is None or Path(root).resolve() == Path(note["source_root"]))
                and note["costs_sha256"] == manifest.sha256(home.parent / COSTS)
                and note["sources_sha256"] == replay_sources(Path(note["source_root"]), window))
    except (OSError, ValueError, KeyError, TypeError):   # pyarrow's own errors are among these
        return False


def wait(folder, process, *, check, progress):
    """Until it is done; check() may raise (Pause, Stop). Returns what went wrong, or None: without the old champion there is an exam, but nobody
    is promoted."""
    home = Path(folder) / HOME
    while process is not None and process.poll() is None:
        check()
        try:
            for coins in home.glob("replay_parts/*/coins.json"):
                progress(len(list(coins.parent.glob("*USDT.csv.gz"))), len(json.loads(coins.read_bytes())))
        except (OSError, ValueError):
            pass   # just being written
        time.sleep(3)
    if (home / SIGNALS).is_file():
        return None
    if not (home / FAULT).is_file():
        (home / FAULT).write_text(killed(home, process), encoding="utf-8")
    fault = (home / FAULT).read_text(encoding="utf-8")
    return fault if fault.startswith(f"RuntimeError: {INCOMPLETE}") else fault[:300]


def killed(home, process):
    """What is known of a process that ended without an error of its own, as Windows or a library ends it."""
    code = getattr(process, "returncode", None)
    try:
        with open(home / LOG, "rb") as file:
            file.seek(max(0, file.seek(0, 2) - 4000))
            last = [line.strip() for line in file.read().decode("utf-8", "replace").splitlines() if line.strip()][-5:]
    except OSError:
        last = []
    short = next((line for line in reversed(last) if re.search("memory|bad_alloc|bad allocation", line, re.I)), None)
    return (f"it was ended from outside (exit code {'unknown' if code is None else hex(code & 0xFFFFFFFF)})" + (
        f": the PC had no memory left. {short}" if short else f". Its last line: {last[-1]}" if last else ""))


def end(process):
    """A paused or stopped round takes it along: closing its input is the sign to stop, as the round's own death is. It and the replay it started
    stop by themselves after the coin or forecast at hand, never by force. Every month, forecast and coin that is ready stays."""
    if process is not None and process.poll() is None:
        process.stdin.close()
        process.wait()


def main(argv):
    root, folder, first, last, *pins = argv
    home = Path(folder) / HOME

    def listen():
        while os.read(0, 1):   # ends when the round closes it, or is gone; no Python lock is held, so this process can end while it waits
            pass
        (home / STOP).touch()
    threading.Thread(target=listen, daemon=True).start()

    def command(*args):
        code = frozen_round.code_args(Path(root), args)
        done = subprocess.run([str(a) for a in code], cwd=root, stdin=subprocess.DEVNULL, creationflags=subprocess.IDLE_PRIORITY_CLASS if os.name == "nt" else 0)
        frozen_round.TrainingPaused.check()   # the replay looks at the same sign itself, after every unit
        if done.returncode:
            raise RuntimeError(f"{Path(str(code[2])).name} returned {done.returncode}")
    try:
        prepare(root, folder, (int(first), int(last)), pins, command=command, check=frozen_round.TrainingPaused.check)
    except Exception as error:
        (home / FAULT).write_text(f"{type(error).__name__}: {error}", encoding="utf-8")
        raise


def pins_of(root):
    """The digests of the old champion's file and of the description beside it (its inputs, and until when it learned); (None, None) without them."""
    paths = [Path(root) / MODEL, (Path(root) / MODEL).with_suffix(".json")]
    return [manifest.sha256(path) for path in paths] if all(path.is_file() for path in paths) else [None, None]


def unfit(root, pins, window):
    """Why the old champion can not sit this exam, or None."""
    from engine.learning import champion_test

    if None in pins:
        return "The incumbent could not sit the exam: its model or its description is not on this desk."
    if pins[0] != OLD_CHAMPION:
        return f"The incumbent could not sit the exam: the file on this desk is {pins[0][:8]}, not {OLD_CHAMPION[:8]}. Without that comparison nothing is promoted."
    try:
        learned = champion_test.learned_until(str(pinned(root, pins)))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        return f"The incumbent could not sit the exam: {error}."[:300]
    if learned < START:
        return "The incumbent could not sit the exam: its description does not say until when it learned."
    if learned >= window[0]:
        return ("The incumbent learned from trades after the border. Its recipe belongs to the old engine and can not be taught again here, so there is no fair "
                "comparison and nothing is promoted.")
    return None


def pinned(root, pins):
    """The old champion's file, with its description exactly the one the round began with."""
    if pins_of(root) != list(pins):
        raise ValueError("the old champion's file or its description is not the one this round began with")
    return Path(root) / MODEL


def prepare(root, folder, window, pins, *, command, check):
    """The signals of the exam months that the old champion takes (sure) or could take, in SIGNALS. No result is read or kept there. command: runs a
    script of the frozen code. A stop keeps every coin that is done."""
    home = Path(folder) / HOME
    model = pinned(root, pins)
    home.mkdir(parents=True, exist_ok=True)
    root = Path(root).resolve()
    sources = replay_sources(root, window)
    costs = manifest.sha256(home.parent / COSTS)
    table, coins = replayed(root, home, window, command)
    close_pins = {}

    def closes(klines, coin):
        plan = close_plan(window[0], window[1], klines, coin)
        got = cached_closes(home, coin, plan)
        close_pins[coin] = plan[-1]
        return got

    history, lost = coverage(root, window, coins, closes, check)
    names, columns = json.loads(model.with_suffix(".json").read_bytes())["features"], input_columns()
    booster = lgb_model(root)
    order = [columns.index(name) for name in names]
    if booster.feature_name() != names:
        raise ValueError("the old champion's file and its description name other inputs")
    free, asked, judged, taken = [name for name in TFM if name in names], 0, 0, 0
    parts, wide = [LIGHT.empty_table()], pa.schema([("row", pa.int64()), *((name, pa.float64()) for name in names)])
    with atomic_output(home / INPUTS) as draft, pq.ParquetWriter(draft, wide) as undecided:   # to the disk block by block: they can be 3 GB
        for got, x in inputs_of(table, window, columns):
            check()
            asked += len(got)
            symbols, minutes = got["symbol"].to_numpy(zero_copy_only=False), got["decision_ms"].to_numpy()
            inside = np.zeros(len(got), dtype=bool)
            for coin, places in by_symbol(symbols):
                if coin in history:
                    inside[places] = decisions(history[coin], minutes[places])
            x, got = x[inside][:, order], got.filter(pa.array(inside))
            if not len(got):
                continue
            judged += len(got)
            low, top = reach(booster, x, free)
            # in the first minute of a quarter the bot has no forecast yet either, and a row can have one already: those are decided as they are
            now = (got["decision_ms"].to_numpy() % 900_000 == 0) | np.isfinite(x[:, [names.index(name) for name in free]]).all(axis=1)
            if now.any():
                low[now] = top[now] = booster.predict(x[now])
            keep = np.flatnonzero(top > 0)
            x, got, sure = x[keep], got.take(keep), low[keep] > 0   # sure: it takes these whatever the forecast says
            rows, open_ = np.arange(taken, taken + len(keep)), np.flatnonzero(~sure)
            taken += len(keep)
            undecided.write_table(pa.table({"row": rows[open_], **{name: x[open_, number] for number, name in enumerate(names)}}, schema=wide))
            parts.append(pa.table({"symbol": got["symbol"], "decision_ms": got["decision_ms"], "side": x[:, names.index("side")].astype(np.int8), "sure": sure, "row": rows}, schema=LIGHT))
    out = pa.concat_tables(parts)
    if replay_sources(root, window) != sources or manifest.sha256(home.parent / COSTS) != costs:
        raise ValueError("the old champion's replay sources changed while making its entries")
    note = {"signals": asked, "outside_decision_history": asked - judged, "lost_minutes_by_month": lost, "could_be_taken": taken,
            "sure_without_forecast": pc.sum(out["sure"]).as_py() or 0, "inputs_sha256": manifest.sha256(home / INPUTS),
            "table": Path(table).name, "window": list(window), "model_sha256": pins[0], "about_sha256": pins[1],
            "source_root": str(root), "sources_sha256": sources, "costs_sha256": costs, "close_pins": close_pins}
    with atomic_output(home / SIGNALS) as draft:
        pq.write_table(out.replace_schema_metadata({"note": json.dumps(note)}), draft)


def file_stamp(path, folder):
    st = path.stat()
    return [path.relative_to(folder).as_posix(), st.st_size, st.st_mtime_ns]


def monthly_files(folder, symbol, kind):
    prefix = f"{symbol}-{kind}-"
    return sorted((bc.month_ms(path.stem.removeprefix(prefix)), path) for path in folder.glob(f"{prefix}[0-9][0-9][0-9][0-9]-[0-9][0-9].zip"))


def close_plan(first_ms, end_ms, klines, symbol):
    since = later(first_ms, -1)
    end = end_ms if end_ms is not None else 10**15
    files = [(at, path) for at, path in monthly_files(klines / symbol / "1m", symbol, "1m") if since <= at < end]
    on, off = bc.window(klines, symbol)
    bounds = on, min(off, end)
    stamps = [file_stamp(path, klines) for _, path in files]
    cuts = [(max(on, at), min(bounds[1], later(at, 1))) for at, _ in files]
    key = manifest.digest(["month-bounds-v2", stamps, [(lo, hi) if lo < hi else None for lo, hi in cuts]])
    return files, bounds, klines, stamps, key


def closes_of(home, first_ms, klines, symbol, *, end_ms=None, pin=None):
    """Find or make a coin's closes for these months, with the same inputs that were used to check its coverage."""
    plan = close_plan(first_ms, end_ms, klines, symbol)
    if pin is not None and plan[-1] != pin:
        raise ValueError("the minute candles used for coverage changed")
    return cached_closes(home, symbol, plan)


def cached_closes(home, symbol, plan):
    files, bounds, klines, stamps, key = plan
    path = home / CLOSES / f"{symbol}-{key}.npy"
    expected = files[0][0] if files else 0
    if path.is_file():
        try:
            got = np.load(path, mmap_mode="r")
            if isinstance(got, np.ndarray) and got.ndim == 1 and got.dtype == np.float64 and len(got) and got[0] == expected:
                return expected, got[1:]
            del got
        except (OSError, EOFError, ValueError):
            pass
        print(f"{path.name}: rebuilding unreadable minute closes", flush=True)
    t0, closes = read_closes(files, bounds)
    if [file_stamp(path, klines) for _, path in files] != stamps:
        raise OSError("the minute candles changed while they were being read")
    with atomic_output(path) as draft, open(draft, "wb") as out:
        np.save(out, np.r_[float(t0), np.asarray(closes)])   # the first number is the first minute
    got = np.load(path, mmap_mode="r")
    return t0, got[1:]


def late_closes(klines, symbol, since):
    """extra_inputs.minute_closes of the monthly files from `since` on, read by Arrow."""
    files = [one for one in monthly_files(klines / symbol / "1m", symbol, "1m") if one[0] >= since]
    return read_closes(files, bc.window(klines, symbol))


def close_month(path, month, end):
    from pyarrow import csv

    try:
        with zipfile.ZipFile(path) as z:
            data = z.read(z.namelist()[0])
        if not data.isascii():
            raise ValueError("use the replay reader for this encoding")
        if not re.match(rb"-?[0-9]+,", data):
            data = data[data.index(b"\n") + 1:]
        line_end = data.find(b"\n")
        fields = (1, 2, 3, 4, 5, 8, 9) if data.count(b",", 0, len(data) if line_end < 0 else line_end) >= 9 else (1, 2, 3, 4, 5)
        types = {"f0": pa.string(), **{f"f{i}": pa.float64() for i in fields}}
        got = csv.read_csv(io.BytesIO(data), read_options=csv.ReadOptions(autogenerate_column_names=True), convert_options=csv.ConvertOptions(
            include_columns=list(types), column_types=types, null_values=[]), parse_options=csv.ParseOptions(quote_char=False))
        if not pc.all(pc.match_substring_regex(got["f0"], r"^-?[0-9]+$")).as_py():
            raise ValueError("use the replay reader for mixed candle rows")
        ts = pc.cast(got["f0"], pa.int64()).to_numpy()
        ts = np.where(ts > 10**14, ts // 1000, ts)
        close = got["f4"].to_numpy()
    except (zipfile.BadZipFile, OSError, ValueError, IndexError):
        rows = bc.read_zip(path)   # Arrow and the replay can disagree on what to skip or parse
        if any(not month <= b["ts"] < end for b in rows):
            raise ValueError("candle timestamp outside the named month")
        ts, close = np.array([b["ts"] for b in rows], dtype=np.int64), np.array([b["c"] for b in rows])
    if np.any((ts < month) | (ts >= end) | (ts % MINUTE != 0)):
        raise ValueError("candle timestamp outside the named month or off its minute grid")
    return ts, close


def read_closes(files, bounds):
    on, off = bounds
    t0, out = files[0][0] if files else 0, np.empty(0)
    for month, path in files:
        try:
            ts, close = close_month(path, month, later(month, 1))
        except CLOSE_ERRORS as error:
            print(f"{path.name}: {type(error).__name__}: {error}", flush=True)
            continue
        if not len(ts):
            continue
        at = (ts - t0) // MINUTE
        length = int(at.max()) + 1
        if length > len(out):
            out = np.r_[out, np.full(length - len(out), np.nan)]
        fair = (at >= 0) & (ts >= on) & (ts < off)
        out[at[fair]] = close[fair]
    return t0, out


def decision_spans(t0, closes):
    """Half-open runs of decision minutes with complete earlier history."""
    good = np.isfinite(closes) & (closes > 0)
    edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
    start, stop = edges[::2] + LOOKS_BACK * 60, edges[1::2] + 1
    valid = start < stop
    return t0 + start[valid] * MINUTE, t0 + stop[valid] * MINUTE


def decisions(spans, at):
    """A candle starting at the decision minute cannot make that decision available."""
    starts, stops = spans
    if not len(starts):
        return np.zeros(len(at), dtype=bool)
    place = np.searchsorted(starts, at, side="right") - 1
    return (place >= 0) & (at < stops[place])


def coverage(root, window, months, closes, check):
    """The rival's own month-clipped minute spans and counts of uncovered decision minutes."""
    klines = Path(root) / "data" / "klines"
    wanted = replay_months(root, window)
    archive_coins = {coin for row in wanted.values() for coin in row["coins"]}
    listed = {coin: bounds for coin, bounds in bc.listed(klines).items() if coin in archive_coins}
    empty = np.empty(0, dtype=np.int64)

    def read(coin):
        check()
        try:
            return coin, decision_spans(*closes(klines, coin))
        except CLOSE_ERRORS as error:
            print(f"{coin}: {type(error).__name__}: {error}", flush=True)
            return coin, (empty, empty)

    with ThreadPoolExecutor(4) as pool:
        found = dict(pool.map(read, sorted({coin for coins in months.values() for coin in coins})))
    clipped, lost = {}, {}
    start = later(window[0], 0)
    while start < window[1]:
        month = time.strftime("%Y-%m", time.gmtime(start / 1000))
        following = later(start, 1)
        done = set(months.get(month, ()))
        listed_here = {coin for coin, (on, off) in listed.items() if on < following and off > start}
        coins = set(wanted.get(month, {}).get("coins", ())) | listed_here
        lost[month] = 0
        for coin in coins:
            on, off = listed.get(coin, (0, 10**15))
            first = max(window[0], start, -(-on // MINUTE) * MINUTE + LOOKS_BACK * 60 * MINUTE)
            end = min(window[1], following, -(-off // MINUTE) * MINUTE)
            starts, stops = found[coin] if coin in done else (empty, empty)
            lo, hi = np.maximum(starts, first), np.minimum(stops, end)
            keep = lo < hi
            if keep.any():
                clipped.setdefault(coin, []).append((lo[keep], hi[keep]))
            lost[month] += max(0, (end - first) // MINUTE) - int((hi[keep] - lo[keep]).sum() // MINUTE)
        start = following
    return {coin: tuple(map(np.concatenate, zip(*parts))) for coin, parts in clipped.items()}, lost


def by_symbol(symbols):
    codes = pa.array(symbols, pa.string()).dictionary_encode()
    place = codes.indices.to_numpy(zero_copy_only=False)
    order = np.argsort(place, kind="stable")
    edges = np.searchsorted(place[order], np.arange(len(codes.dictionary) + 1))
    for number, symbol in enumerate(codes.dictionary.to_pylist()):
        yield symbol, order[edges[number]:edges[number + 1]]


def at_whole_hours(whole, symbols, decision_ms):
    """Which of these decisions fall inside an hour of {coin: hours}. A decision inside an hour belongs to the whole hour before it."""
    hour, out = np.asarray(decision_ms, dtype=np.int64) // 3_600_000 * 3_600_000, np.zeros(len(symbols), dtype=bool)
    for symbol, at in by_symbol(symbols):
        if symbol in whole:
            out[at] = np.isin(hour[at], whole[symbol])
    return out


def lgb_model(root):
    import lightgbm as lgb

    return lgb.Booster(model_file=str(Path(root) / MODEL))


def input_columns():
    from tools import train_all_strategies as ta

    return [*ta.INPUTS, *ta.OPTIONAL]


def _read(table, columns):
    """The breakout rows as they are written, block by block: a whole year of all coins at once takes 17 GB."""
    from pyarrow import csv

    with gzip.open(table, "rt", encoding="utf-8") as file:
        there = set(file.readline().strip().split(","))
    names = [name for name in columns if name in there]
    how = csv.ConvertOptions(include_columns=names, column_types=dict.fromkeys(names, pa.string()), strings_can_be_null=True)   # no guess from a first block
    try:
        blocks = csv.open_csv(table, read_options=csv.ReadOptions(block_size=BLOCK), convert_options=how)
    except pa.ArrowInvalid as error:
        if "Empty CSV" not in str(error):
            raise
        return
    with blocks:
        for block in blocks:
            yield pa.Table.from_batches([block]).filter(pc.equal(block["strategy"], "breakout"))


def _numbers(column):
    """A column of the table as numbers; empty is NaN, and yes or no is 1 or 0."""
    try:
        got = pc.cast(column, pa.float64())
    except pa.ArrowInvalid:
        got = pc.cast(pc.cast(column, pa.bool_()), pa.float64())
    return pc.fill_null(got, np.nan).to_numpy()


def _moments(column):
    try:
        return pc.cast(column, pa.int64())
    except pa.ArrowInvalid:
        return pc.cast(pc.cast(column, pa.float64()), pa.int64(), safe=False)


def replay_months(root, window):
    months = {}
    at = window[0]
    while at < window[1]:
        month = time.strftime("%Y-%m", time.gmtime(at / 1000))
        coins = sorted(path.parent.parent.name for path in (Path(root) / "data/klines").glob(f"*USDT/1m/*-1m-{month}.zip") if path.name == f"{path.parent.parent.name}-1m-{month}.zip")
        if coins:
            months[month] = {"coins": coins}
        at = later(at, 1)
    return months


def replay_sources(root, window):
    """Monthly sources of the chosen replay periods and of the candles used to check coverage."""
    from engine.learning.rule_test import ranked_input_pins

    data = root / "data"
    klines, by_coin = data / "klines", {}
    for month, row in replay_months(root, window).items():
        for coin in row["coins"]:
            by_coin.setdefault(coin, []).append(bc.month_ms(month))

    def stamps(files, spans, listed):
        on, off = listed
        used = []
        for at, path in files:
            end = later(at, 1)
            cuts = [(max(at, lo, on), min(end, hi, off)) for lo, hi in spans]
            if cuts := [(lo, hi) for lo, hi in cuts if lo < hi]:
                used.append([file_stamp(path, data), cuts])
        return used

    year = rule_store.tm.YEAR
    all_stamps = {}
    for coin, months in by_coin.items():
        listed = bc.window(klines, coin)
        minutes = monthly_files(klines / coin / "1m", coin, "1m")
        first, last = max(START, minutes[0][0]), minutes[-1][0] + bc.MONTH_MS
        periods = [(at, min(last, at + year)) for at in range(first, last, year)]
        spans = [rule_store.candle_window((lo, hi)) for lo, hi in periods if any(lo < later(month, 1) and month < hi for month in months)]
        hi = spans[-1][1]
        all_stamps[coin] = [stamps(minutes, [*spans, (later(window[0], -1), window[1])], listed),
                            *[stamps(monthly_files(klines / coin / kind, coin, kind), [(0, hi)], listed) for kind in ("4h", "1d")]]
    btc = "BTCUSDT"
    listed = bc.window(klines, btc)
    shared = [stamps(monthly_files(klines / btc / kind, btc, kind), [(lo, window[1])], listed)
              for kind, lo in (("1m", later(window[0], -4)), ("4h", 0))] if by_coin else []
    pins = ranked_input_pins(klines, data, {coin: [time.strftime("%Y-%m", time.gmtime(ms / 1000)) for ms in months]
                                        for coin, months in by_coin.items()}, daily=False)
    return manifest.digest([by_coin, all_stamps, shared, {path.as_posix(): pin for path, pin in pins.items()}])


def replayed(root, home, window, command):
    """(table, {month: the coins that were really replayed}). The report and results stay in the closed folder."""
    months = replay_months(root, window)
    if not months:
        raise ValueError("there are no candles for the old champion's signals")
    home.mkdir(parents=True, exist_ok=True)
    kept, here = (Path(root) / STORE).resolve(), home / rule_store.HOME
    if not here.exists():   # not the desk's own store: the replay removes the older version of a month it writes
        kept.mkdir(parents=True, exist_ok=True)
        frozen_round._link_dir(kept, here.absolute())
    asked = home / "months.json"
    prior = json.loads(asked.read_bytes()) if asked.is_file() else {}
    started = prior.get("started_s", time.time())
    if prior.get("months") != months:
        atomic_write(asked, json.dumps({"months": months, "started_s": started}))
    coins = {coin for row in months.values() for coin in row["coins"]}
    left = home / "replay_left_out.json"

    def stamp(path):
        try:
            st = path.stat()
            return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        except FileNotFoundError:
            return None

    def tables():
        return {path: stamp(path) for path in home.glob("trades_*.csv.gz")}

    before, left_before = tables(), stamp(left)
    gone = set()
    from engine.demo import fill_sim
    calibration = json.dumps(fill_sim.pinned(home.parent), sort_keys=True, separators=(",", ":")).encode() + b"\n"
    atomic_write(home / COSTS, calibration)
    try:
        command(sys.executable, "-u", Path(root) / "tools" / "rule_test.py", "--binance-dir", Path(root) / "data" / "klines", "--extra-dir", Path(root) / "data",
                "--fixed-calibration", manifest.digest(json.loads(calibration)), "--out-dir", home, "--rule", "auto_bodem", "--strategies", "breakout", "--workers", "6", "--ranking", asked,
                "--symbols", ",".join(sorted(coins)), "--round-replay", "reuse", "--round-start", str(started), "--table-only")
    except RuntimeError:
        changed = {path.name: path for path, state in tables().items() if state is not None and before.get(path) != state}
        for path in changed.values():
            path.with_name(path.name + ".key").unlink(missing_ok=True)   # a partial table can replace a whole one in the same minute
        left_now = stamp(left)
        detail = {}
        if changed and left_now is not None and left_now != left_before:
            try:
                detail = json.loads(left.read_bytes())
            except (OSError, ValueError):
                pass
        table_name = detail.get("table") if isinstance(detail, dict) else None
        skipped = detail.get("coins") if isinstance(detail, dict) else None
        if not (isinstance(table_name, str) and table_name in changed and isinstance(skipped, list) and skipped
                and all(isinstance(coin, str) and coin in coins for coin in skipped)):
            raise
        from engine.learning.rule_test import DEFERRAL, WORKER_DIED

        why = detail.get("why", {})
        owed = sorted(coin for coin in skipped if coin in detail.get("deferred", ()) or why.get(coin, "").startswith((DEFERRAL, WORKER_DIED)))
        if owed:
            raise RuntimeError(INCOMPLETE + ", ".join(owed)) from None
        table, gone = changed[table_name], set(skipped)
    else:
        after = tables()
        made = [path for path, state in after.items() if state is not None and before.get(path) != state]
        reusable = [path for path in after if path.with_name(path.name + ".key").is_file()]
        saved = home / (rule_store.read_status(home).get("table") or "")
        if not made and saved in reusable:
            table = saved
        elif not made and len(reusable) != 1:
            raise ValueError("the replay did not identify one finished table")
        else:
            table = max(made or reusable, key=lambda path: after[path][2])
    return table, {month: [coin for coin in row["coins"] if coin not in gone] for month, row in months.items()}


def inputs_of(table, window, columns):
    """Block by block, never an empty one: (table of symbol and decision_ms, matrix of the inputs)."""
    from tools import train_all_strategies as ta

    for got in _read(table, ["strategy", "symbol", "decision_ms", *(name for name in columns if name != "strategy")]):
        at = _moments(got["decision_ms"])
        inside = pc.and_(pc.greater_equal(at, window[0]), pc.less(at, window[1]))
        got, at = got.filter(inside), at.filter(inside)
        if not len(got):
            continue
        x = np.column_stack([np.full(len(got), float(ta.STRATEGIES.index("breakout"))) if name == "strategy" else
                             _numbers(got[name]) if name in got.column_names else np.full(len(got), np.nan) for name in columns])
        yield pa.table({"symbol": got["symbol"], "decision_ms": at}), x


class Word:
    """The old champion's yes or no to a signal that only a forecast decides, asked at the moment its account has room for it. Most signals of a
    burst find the account full, so of some 500,000 forecasts only a few thousand are ever needed, and the account stays the same to the last
    trade. The forecast is made as add_timesfm makes it and kept with this exam. missing: forecasts that should be there and are not."""

    def __init__(self, root, folder, *, check, forecaster=None):
        from engine.learning import add_timesfm as at

        self.at, self.home, self.root, self.check, self.forecaster = at, Path(folder) / HOME, Path(root), check, forecaster
        self.names, self.rows, self.x = [], np.empty(0, np.int64), np.empty((0, 0))
        if (self.home / INPUTS).is_file():
            with pq.ParquetFile(self.home / INPUTS) as table:
                self.names = [name for name in table.schema_arrow.names if name != "row"]
                self.rows = table.read(columns=["row"])["row"].to_numpy()   # rising, as they were written
                if len(self.rows):   # they can be 3 GB and are asked for one by one, in any order: a file of plain numbers, which goes with the last reader
                    with tempfile.TemporaryFile(dir=self.home) as plain:
                        for number in range(table.num_row_groups):
                            got = table.read_row_group(number, columns=self.names)
                            plain.write(np.column_stack([got[name].to_numpy() for name in self.names]).astype(np.float64).tobytes())
                        plain.flush()
                        self.x = np.memmap(plain, dtype=np.float64, mode="r", shape=(len(self.rows), len(self.names)))
        note = json.loads(pq.read_schema(self.home / SIGNALS).metadata[b"note"]) if len(self.rows) else {}
        self.window, self.close_pins = note.get("window"), note.get("close_pins", {})
        self.cfg = at.assist.models_cfg(at.tm.settings())["timesfm"]
        self.context, self.closes = int(self.cfg.get("context", 256)), {}
        self.cache, self.cells, self.fixed, self.booster, self.asked, self.made, self.missing = None, None, {}, lgb_model(root), 0, 0, 0

    def inputs(self, row):
        """A copy of the inputs of this signal."""
        place = int(np.searchsorted(self.rows, row))
        if place == len(self.rows) or self.rows[place] != row:
            raise KeyError(row)
        return np.array(self.x[place])

    def __call__(self, trade):
        if trade["sure"]:
            return True
        self.check()
        if (yes := self.settled(trade["row"])) is not None:
            return yes
        self.asked += 1
        yes = self.answer(trade["symbol"], trade["decision_ms"], trade["row"])
        self.missing += yes is None
        return bool(yes)

    def answer(self, symbol, ms, row):
        """Its yes or no to this signal; None without a forecast."""
        if (seen := self.seen(symbol, ms)) is None or (one := self.forecast(*seen[1:])) is None:
            return None
        x = self.inputs(row)
        x[[self.names.index(name) for name in TFM]] = self.at.assist.forecast_inputs(x[self.names.index("side")], seen[0], one)
        return bool(self.booster.predict(x.reshape(1, -1), num_threads=1)[0] > 0)

    def settled(self, row):
        """The yes or no to this signal when it is the same for every forecast, else None: the model's own score at each pair of numbers its trees can tell
        apart. Some ten milliseconds, a forecast takes many times that."""
        if row not in self.fixed:
            if self.cells is None:
                sides = np.meshgrid(*(np.append(one, 0.0) for one in borders(self.booster.dump_model(), TFM)), indexing="ij")
                self.cells = np.column_stack([side.ravel() for side in sides])
            every = np.repeat(self.inputs(row)[None], len(self.cells), axis=0)
            every[:, [self.names.index(name) for name in TFM]] = self.cells
            yes = self.booster.predict(every, num_threads=3) > 0
            self.fixed[row] = bool(yes[0]) if yes.all() or not yes.any() else None
        return self.fixed[row]

    def seen(self, symbol, ms):
        """(the last close, the coin with the digest of its history, the quarter, the history) of a forecast at this moment, or None."""
        if symbol not in self.closes:
            try:
                self.closes[symbol] = closes_of(self.home, self.window[0], self.root / "data" / "klines", symbol,
                                               end_ms=self.window[1], pin=self.close_pins.get(symbol))
            except CLOSE_ERRORS as error:
                print(f"{symbol}: {type(error).__name__}: {error}", flush=True)
                self.closes[symbol] = 0, ()
        t0, closes = self.closes[symbol]
        i = (ms - self.at.M1 - t0) // self.at.M1
        if not 0 <= i < len(closes) or not np.isfinite(close := closes[i]):
            return None
        bucket = ms // self.at.M15 * self.at.M15
        history = self.at.series_for(t0, closes, bucket, self.context)
        return None if len(history) < self.at.assist.MIN_CONTEXT else (close, f"{symbol}-{manifest.digest(history)}", bucket, history)   # the actual context read from the pinned closes

    def forecast(self, coin, bucket, history):
        for _ in range(2):   # an answer that can not be a price is asked once more, and never used
            if (coin, bucket) not in self.known():
                self.make([(coin, bucket, history)])
            if sensible(one := self.cache[coin, bucket], history[-1]):
                return {name: float(f"{value:.10g}") for name, value in one.items()}   # as its file keeps it, so a resumed exam reads the same
            del self.cache[coin, bucket]
        return None

    def known(self):
        """The forecasts made so far, by exactly the TimesFM that lies on the desk now: also those of a round that began before this one, which asked for most of the same months. A forecast is
        found by its quarter and the digest of the closes before it, so nothing later than its own moment can have made it."""
        if self.cache is None:
            from engine.learning.compass_round import HOME as ROUNDS

            self.model_key = self.key_of_model()
            self.path = self.home / f"timesfm_cache_{self.context}_{self.model_key}.csv"
            if not self.path.is_file():
                mine, older = began(self.home), (self.root / ROUNDS).glob(f"*/{HOME}/{self.path.name}")
                if old := max((path for path in older if began(path.parent) < mine), key=lambda path: path.stat().st_size, default=None):
                    shutil.copyfile(old, self.path)   # each holds those of the rounds before it too, so the longest has them all
            with self.at.append_csv(self.path):   # a last line that a crash cut off is no forecast
                pass
            self.cache = self.at.read_cache(self.path)
        return self.cache

    def key_of_model(self):
        """What makes a forecast beside its closes: every byte of the model, the settings, the code that asks it and that calls it, the libraries and the processor."""
        folder, code = self.at.assist.timesfm_dir(self.cfg), (self.at.assist.TimesFM, self.at.series_for, Word.seen, Word.forecast, Word.make)
        return manifest.digest([self.cfg, [inspect.getsource(one) for one in code], [metadata.version(name) for name in ("timesfm", "torch", "numpy", "huggingface_hub", "safetensors")], platform.processor(),
                                [[path.relative_to(folder).as_posix(), manifest.sha256(path)] for path in sorted(folder.rglob("*")) if path.is_file()]])

    def make(self, wanted):
        """Forecasts for [(coin, quarter, history)], TOGETHER at a time, into the cache and its file: one alone takes as long as four or more together."""
        if self.forecaster is None:
            for when in ("before its forecasts were made", "while it was loading"):
                if self.key_of_model() != self.model_key:
                    raise self.at.assist.ModelUnavailable(f"TimesFM changed {when}")
                self.forecaster = self.forecaster or self.at.assist.TimesFM(self.cfg)
        for start in range(0, len(wanted), TOGETHER):
            self.check()
            part = wanted[start:start + TOGETHER]
            answers = self.forecaster.predict([history for _, _, history in part])
            with self.at.append_csv(self.path) as out:
                for (coin, bucket, _), (middle, low, high) in zip(part, answers, strict=True):
                    one = self.cache[coin, bucket] = {"close": middle, "lo": min(low, middle), "hi": max(high, middle)}   # as the bot stores it (ModelHub.refresh)
                    out.write(f"{coin},{bucket}," + ",".join(f"{one[name]:.10g}" for name in ("close", "lo", "hi")) + "\n")
            self.made += len(part)

    def ahead(self, trades):
        """Makes the forecasts an account over these trades will ask, TOGETHER at a time. It walks on from the last place that is certain, with a guess where a
        forecast is missing, makes what was guessed, and goes back to the first guess. The account itself decides afterwards, word by word: a wrong
        guess only costs time."""
        columns = {name: trades[name].to_numpy(zero_copy_only=False) for name in ("symbol", "decision_ms", "side", "entry_ms", "exit_ms", "sure", "row")}
        says, ratios, place = {}, [3.0], (0, [])
        while True:
            place, guessed = self.walk(columns, says, place, float(np.median(ratios[-500:])))
            if not guessed:
                return
            wanted = {seen[1:3]: seen[3] for _, seen, _ in guessed if seen}
            self.known()
            self.make([(*key, history) for key, history in wanted.items() if key not in self.cache])
            for i, seen, moves in guessed:
                says[i] = bool(self.answer(columns["symbol"][i], int(columns["decision_ms"][i]), columns["row"][i]))
                if seen and moves > 0 and (one := self.cache.get(seen[1:3])):
                    ratios.append(self.at.assist.forecast_inputs(1.0, seen[0], one)[1] / moves)

    def walk(self, columns, says, place, ratio):
        """((the first trade that had to be guessed, what was held there), [(trade, its history, how much the coin moves)]): engine_exam.account without its
        money, which chooses nothing. ratio: how wide a forecast usually is, against how much the coin moves."""
        from engine.risk import limits

        symbols, sides, enters, leaves, sure, rows = (columns[name] for name in ("symbol", "side", "entry_ms", "exit_ms", "sure", "row"))
        (i, held), guessed, first = place, [], None
        while i < len(enters) and len(guessed) < TOGETHER:
            held = [one for one in held if one[0] > enters[i]]
            if len(held) >= limits.MAX_OPEN:
                i = max(i + 1, int(np.searchsorted(enters, min(held)[0])))   # nobody gets in before the first one leaves
                continue
            side = "long" if sides[i] == 1 else "short"
            if not any(one[1] == symbols[i] for one in held) and not limits.refusal([one[2] for one in held], side, limits.MAX_OPEN):
                self.check()
                if sure[i] or i not in says and (known := self.settled(rows[i])) is not None:
                    says[i] = bool(sure[i]) or known
                if (yes := says.get(i)) is None:
                    first = first or (i, list(held))
                    seen, moves, yes = self.seen(symbols[i], int(columns["decision_ms"][i])), 0.0, False
                    if seen:   # a price that stays, and a width that follows the last sixteen hours
                        moves = float(np.std(np.diff(np.log(seen[3][-65:])))) * 1e4
                        x = self.inputs(rows[i])
                        x[[self.names.index(name) for name in TFM]] = 0.0, ratio * moves
                        yes = bool(self.booster.predict(x.reshape(1, -1), num_threads=1)[0] > 0)
                    guessed.append((i, seen, moves))
                if yes:
                    held.append((leaves[i], symbols[i], side))
            i += 1
        return first or (i, held), guessed


def began(home):
    """When the round of this folder began; endless when nobody can say."""
    try:
        return int(json.loads((home.parent / "round.json").read_bytes())["data_cutoff_ms"])
    except (OSError, ValueError, KeyError, TypeError):
        return math.inf


def sensible(one, last):
    """A whole forecast of a price: three finite numbers in their order, and not five times away from the last close."""
    return bool(one) and set(one) == {"close", "lo", "hi"} and all(map(math.isfinite, one.values())) and 0 < one["lo"] <= one["close"] <= one["hi"] and last / 5 <= one["close"] <= last * 5


def entries(folder):
    """The locked entries, lost decision minutes by month, and the preparation note."""
    lock, home = exam_lock.read(Path(folder) / exam_lock.NAME), Path(folder) / HOME
    got = pq.read_table(home / SIGNALS)
    note = json.loads(got.schema.metadata[b"note"])
    if [note["model_sha256"], note["about_sha256"], note["window"], note["inputs_sha256"]] != [
            lock["incumbent_sha256"], lock["incumbent_about_sha256"], lock["window"], manifest.sha256(home / INPUTS)]:
        raise ValueError("the old champion's entries were made by another model or for other months than this round locked")
    try:
        same = (note["sources_sha256"] == replay_sources(Path(note["source_root"]), lock["window"])
                and note["costs_sha256"] == manifest.sha256(home.parent / COSTS))
    except (OSError, KeyError, TypeError, ValueError):
        same = False
    if not same:
        raise ValueError("the old champion's replay sources changed since its entries were made")
    return got, note["lost_minutes_by_month"], note


if __name__ == "__main__":
    main(sys.argv[1:])
