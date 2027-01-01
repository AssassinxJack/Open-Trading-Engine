"""News counts from GDELT for the data store. Reads every 15-minute file (GKG 2) into memory, counts, drops it.

    python -B -m engine.market.market_news        goes on where it stopped; put a file STOP beside the log to end it
    ... market_news after=1234                    first waits until process 1234 has ended
Only one copy runs: a second one says so in the log and ends. First 2020 to now, then back to GDELT's first day, 18 Feb
2015. The log says READY when everything is in.

An article counts as crypto when its line names bitcoin, btc, ethereum, ether, crypto..., blockchain or stablecoin; econ
with a theme ECON_...; rates with a theme of inflation, deflation, interest rates, central banks or exchange rates.
The tones are sums of GDELT's tone per article: divide by the count for the average.
"""
from __future__ import annotations

import bisect
import calendar
import ctypes
import io
import json
import msvcrt
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import requests

from engine.market import market_store as store
from tools import paths

WORK = store.ROOT / "_news"
STATE, LOG, STOP, LOCK = WORK / "files.jsonl", WORK / "log.txt", WORK / "STOP", WORK / "lock"
SEED = paths.folder("data") / "news" / "_work" / "files.jsonl"
URL = "https://data.gdeltproject.org/gdeltv2/{}.gkg.csv.zip"
FIRST, THEN, STEP = calendar.timegm((2020, 1, 1, 0, 0, 0)), calendar.timegm((2015, 2, 18, 23, 0, 0)), 900   # 2020 on, then the years before
TOGETHER, EVERY = 4, 8_000   # connections; files between two writings of the parquet
HERE = threading.local()
SURE, MAYBE = (b"bitcoin", b"ethereum", b"crypto", b"blockchain", b"stablecoin"), (b"btc", b"ether")
WORD = re.compile(r"\b(btc|ether)\b", re.I)
RATES = re.compile(rb"(?:^|;)ECON_(?:INFLATION|DEFLATION|INTEREST_RATES|CENTRALBANK|CURRENCY_EXCHANGE_RATE)(?=[,;]|$)")
KEYS = ("articles", "crypto", "crypto_tone", "econ", "econ_tone", "rates", "rates_tone")


def count(raw: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        body = z.read(z.namelist()[0])
    low, ends, at = body.lower(), [], body.find(b"\n")
    while at >= 0:
        ends.append(at)
        at = body.find(b"\n", at + 1)
    if body and not body.endswith(b"\n"):
        ends.append(len(body))
    crypto = set()   # the numbers of the lines with one of the words: searching the whole text at once is ten times faster
    for word in SURE + MAYBE:
        at = low.find(word)
        while at >= 0:
            k = bisect.bisect_left(ends, at)
            if word in SURE or k in crypto or WORD.search(body[max(0, at - 8):at + 16].decode("utf-8", "ignore")):
                crypto.add(k)
                at = low.find(word, ends[k])
            else:
                at = low.find(word, at + 1)
    c, start = dict.fromkeys(KEYS, 0), 0
    for k, end in enumerate(ends):
        f, start = body[start:end].split(b"\t", 16), end + 1
        if len(f) < 16:
            continue
        try:
            tone = float(f[15].split(b",", 1)[0])
        except ValueError:
            tone = 0.0
        econ = f[8].startswith(b"ECON_") or b";ECON_" in f[8]
        for name, yes in (("crypto", k in crypto), ("econ", econ), ("rates", econ and RATES.search(f[8]))):
            if yes:
                c[name] += 1
                c[name + "_tone"] += tone
        c["articles"] += 1
    return c


def say(text: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")


def one(stamp: str) -> dict:
    """The counts of one file. Never gives up while the site or the line is away: waits longer every time, at most an hour."""
    if not hasattr(HERE, "session"):   # one lasting connection per thread
        HERE.session = requests.Session()
        HERE.session.headers["User-Agent"] = "market-data-store/1.0"
    name, wait = f"{stamp}.gkg.csv.zip", 3
    while not STOP.exists():
        try:
            r = HERE.session.get(URL.format(stamp), timeout=(10, 120))
            if r.status_code == 404:
                return {"file": name, "missing": True}
            if r.status_code == 200:
                return {"file": name, **count(r.content)}
            wait = max(wait, 60)
            say(f"{stamp}: HTTP {r.status_code}, waits {wait} s")
        except zipfile.BadZipFile:
            if wait > 90:   # five times: the file itself is broken at the source
                return {"file": name, "missing": True, "broken": True}
        except OSError as e:
            if wait > 20:
                say(f"{stamp}: {type(e).__name__}, waits {wait} s")
        for _ in range(wait):
            if STOP.exists():
                break
            time.sleep(1)
        wait = min(wait * 2, 3600)
    return {}


def rows() -> dict:
    out = {}
    for line in STATE.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            out[r["file"][:14]] = r
        except (ValueError, KeyError):
            continue   # a line cut off by a stop: its file is fetched again
    return out


def seconds(stamp: str) -> int:
    return calendar.timegm(time.strptime(stamp, "%Y%m%d%H%M%S"))


def publish(done: dict) -> None:
    good = sorted((seconds(s) * 1000, r) for s, r in done.items() if not r.get("missing"))
    cols = {"ts_ms": pa.array([t - STEP * 1000 for t, _ in good], pa.int64()), "known_ms": pa.array([t + STEP * 1000 for t, _ in good], pa.int64())}
    cols.update({k: pa.array([r[k] for _, r in good], pa.float64() if k.endswith("tone") else pa.int64()) for k in KEYS})
    store.write(pa.table(cols), "news", "gdelt_15m", interval=None, owner="b", symbol="news", source="gdelt", address=URL.format("<time>"),
                terms="GDELT, open data, name the source", step_ms=STEP * 1000, add=True,
                note="articles of 15 minutes; _tone: the sum of the tones. The file is stamped with the end of its 15 minutes; known_ms is a late "
                     "estimate: 15 minutes after that. Grows until the stream is done: _news/log.txt")
    store.catalogue("b")


def alone():
    """The open lock file, or None when another copy has it. Windows lets go of it when the process ends, however it ends."""
    held = LOCK.open("a")
    try:
        msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
        return held
    except OSError:
        held.close()
        return None


def wait_for(pid: int) -> None:
    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenProcess.restype = ctypes.c_void_p
    process = kernel.OpenProcess(0x100000, False, pid)   # the right to wait for it
    while process and not STOP.exists() and kernel.WaitForSingleObject(ctypes.c_void_p(process), 5000):
        pass


def main(args=()) -> None:
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x40)   # idle
    WORK.mkdir(parents=True, exist_ok=True)
    held = alone()
    if held is None:
        say("a copy runs already: this second one ends")
        return
    pid = next((int(a[6:]) for a in args if a.startswith("after=")), 0)
    if pid:
        say(f"waits for process {pid}, then goes on by itself with what is left and with 2015 to 2019")
        wait_for(pid)
        if STOP.exists():
            say("stopped by the file STOP while waiting; start again to go on")
            return
    STOP.unlink(missing_ok=True)
    if not STATE.exists():
        STATE.write_bytes(SEED.read_bytes())
    elif STATE.stat().st_size and not STATE.read_bytes().endswith(b"\n"):
        with STATE.open("a", encoding="utf-8") as f:
            f.write("\n")
    done = rows()
    until = int(time.time()) // STEP * STEP - 3600
    todo = [s for s in (time.strftime("%Y%m%d%H%M%S", time.gmtime(t)) for t in [*range(FIRST, until, STEP), *range(THEN, FIRST, STEP)]) if s not in done]
    say(f"start: {len(done)} files in, {len(todo)} to go")
    begin, n = time.time(), 0
    with ThreadPoolExecutor(TOGETHER) as pool:
        for i in range(0, len(todo), 40):
            got = [r for r in pool.map(one, todo[i:i + 40]) if r]
            fresh = [r for r in got if not (r.get("missing") and seconds(r["file"][:14]) > time.time() - 3 * 86_400)]
            with STATE.open("a", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in fresh)
            done.update((r["file"][:14], r) for r in fresh)
            before, n = n, n + len(got)
            if STOP.exists():
                say(f"stopped by the file STOP after {n} files; start again to go on")
                break
            if n // 400 != before // 400:
                left = (len(todo) - n) * (time.time() - begin) / n / 3600
                say(f"{n} of {len(todo)} files, now at {todo[min(i + 39, len(todo) - 1)][:8]}, {n / (time.time() - begin):.2f} a second, {left:.1f} hours left")
            if n // EVERY != before // EVERY:
                publish(done)
        else:
            say(f"READY, February 2015 to now: {len(done)} files in, {sum(bool(r.get('missing')) for r in done.values())} not at the source")
    publish(done)


if __name__ == "__main__":
    main(sys.argv[1:])
