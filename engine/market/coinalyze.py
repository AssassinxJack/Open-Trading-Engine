"""Coinalyze's open interest, funding and liquidations, summed over the USDT perpetuals of Binance,
Bybit and OKX, for every coin of the replay (data/klines).

    .venv\\Scripts\\python.exe tools\\coinalyze.py

Coinalyze keeps every daily row (the history here starts 2020-03-28), but only 1,500 to 2,000 rows of each intraday
interval: 5 minutes is about 6 days, 1 hour about 2.5 months (its API docs). So one run adds what is new to ours: the
daily rows since our last one (the first run: since SINCE), and the 1-hour and 5-minute rows Coinalyze still holds.
The dashboard's hourly look starts it once a day (due, start), in the background without a window, at idle priority;
a run that fails tries again the next day.
The owner's free key is read from coinalyze_key.txt beside the bot, as crowd.py reads it, and is never printed or
written anywhere. Without it the tool says so and does nothing.
Budget: Coinalyze allows 40 calls a minute per key, shared with Live's and Demo's crowd reads (crowd.py), and each
symbol in a request counts as one call. This tool spends at most PER_MINUTE a minute and waits out a 429 (its
Retry-After), so Live keeps the other half.
Writes data/coinalyze/<COIN>_<interval>.csv: ms (the row's start), oi_usd and liq_long_usd, liq_short_usd summed over
the venues that have the coin, funding_pct weighted by each venue's open interest. Read-only for the bots: public
figures with the owner's data key, no orders, no account.
The rule test reads the daily file (extra_inputs.coinalyze_values) as candidate columns. Live does not read Coinalyze
daily, so they stay training and report columns.
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import append_csv  # noqa: E402
from state import atomic_write  # noqa: E402
import runlock  # noqa: E402

URL = "https://api.coinalyze.net/v1"
KEY_FILE = ROOT / "coinalyze_key.txt"   # the owner's, as crowd.py reads it
VENUES = ("A", "6", "3")                 # Coinalyze's codes for Binance, Bybit, OKX
SINCE = "2020-03-28"
PER_MINUTE = 20
INTERVALS = {"daily": 86_400, "1hour": 3_600, "5min": 300}   # seconds per row
HEAD = "ms,oi_usd,funding_pct,liq_long_usd,liq_short_usd\n"
DAY_S, HOUR_S = 86_400, 3_600


class Coinalyze:
    """Requests with the key, paced: never more than PER_MINUTE symbols in any 60 seconds."""

    def __init__(self, key: str, get: Callable[..., Any] | None = None, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], Any] = time.sleep):
        if get is None:
            from engine.market import source_links
            get = source_links.get
        self.key, self.get, self.clock, self.sleep, self.spent = key, get, clock, sleep, []

    def ask(self, path: str, cost: int = 1, **params: Any) -> Any:
        """cost: the symbols asked for, each one call to Coinalyze."""
        for _ in range(4):
            while True:
                now = self.clock()
                self.spent = [t for t in self.spent if now - t < 60]
                if len(self.spent) + cost <= PER_MINUTE:
                    break
                self.sleep(60 - (now - self.spent[0]) + 0.5)
            self.spent += [self.clock()] * cost
            r = self.get(URL + path, headers={"api_key": self.key}, params=params, timeout=30)
            if getattr(r, "status_code", 200) == 429:   # Live's reads came first: wait as Coinalyze says
                self.sleep(float((getattr(r, "headers", None) or {}).get("Retry-After") or 60) + 1)
                continue
            got = r.json()
            if isinstance(got, dict) and got.get("message"):
                raise RuntimeError(str(got["message"])[:120])
            return got
        raise RuntimeError("Coinalyze kept answering 429")


def symbols(api: Coinalyze, coins: List[str]) -> Dict[str, List[str]]:
    """Each coin's USDT perpetual on each of VENUES, in Coinalyze's spelling (a coin a venue lacks: left out there)."""
    rows = api.ask("/future-markets")
    out: Dict[str, List[str]] = {}
    for coin in coins:
        base = coin[:-4] if coin.endswith("USDT") else coin
        found = [next((m["symbol"] for m in rows if m.get("exchange") == v and m.get("base_asset") == base
                       and m.get("quote_asset") == "USDT" and m.get("is_perpetual")), None) for v in VENUES]
        out[coin] = [s for s in found if s]
    return out


def rows_of(api: Coinalyze, syms: List[str], interval: str, start: int, end: int) -> Dict[int, List[float]]:
    """{row start s: [oi_usd, funding_pct, liq_long_usd, liq_short_usd]} summed over the venues."""
    common = {"symbols": ",".join(syms), "interval": interval, "from": start, "to": end}
    oi = api.ask("/open-interest-history", len(syms), convert_to_usd="true", **common)
    fund = api.ask("/funding-rate-history", len(syms), **common)
    liq = api.ask("/liquidation-history", len(syms), convert_to_usd="true", **common)
    by_venue = {r["symbol"]: {p["t"]: p["c"] for p in r.get("history") or []} for r in oi}
    out: Dict[int, List[float]] = {}
    for t in sorted({t for h in by_venue.values() for t in h}):
        out[t] = [sum(h.get(t, 0.0) for h in by_venue.values()), 0.0, 0.0, 0.0]
    weight: Dict[int, float] = {}
    for r in fund:
        own = by_venue.get(r["symbol"], {})
        for p in r.get("history") or []:
            w = own.get(p["t"], 0.0)
            if p["t"] in out and w > 0:
                out[p["t"]][1] += w * p["c"]
                weight[p["t"]] = weight.get(p["t"], 0.0) + w
    for t, w in weight.items():
        out[t][1] /= w
    for r in liq:
        for p in r.get("history") or []:
            if p["t"] in out:
                out[p["t"]][2] += float(p.get("l") or 0)
                out[p["t"]][3] += float(p.get("s") or 0)
    return {t: v for t, v in out.items() if v[0] > 0}


def last_ms(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return int(lines[-1].split(",")[0]) if len(lines) > 1 else 0
    except (OSError, ValueError):
        return 0


def collect(root: Path, api: Coinalyze, now: float) -> int:
    """Adds to each coin's three files what Coinalyze has beyond our last row. Returns the rows added."""
    coins = sorted(p.name for p in (Path(root) / "data" / "klines").glob("*USDT") if p.is_dir())
    folder, added = Path(root) / "data" / "coinalyze", 0
    folder.mkdir(parents=True, exist_ok=True)
    since = calendar.timegm(time.strptime(SINCE, "%Y-%m-%d"))
    for coin, syms in symbols(api, coins).items():
        if not syms:
            continue
        for interval, step in INTERVALS.items():
            f = folder / f"{coin}_{interval}.csv"
            have = last_ms(f) // 1000
            start = have + step if have else (since if interval == "daily" else int(now) - 2000 * step)
            end = int(now) // step * step - step   # whole rows only: the one still forming is left out
            if start > end:
                continue
            new = [(t, v) for t, v in sorted(rows_of(api, syms, interval, start, end).items()) if t > have]
            if new:
                with append_csv(f, newline="\n") as fh:
                    fh.write(("" if fh.tell() else HEAD) +
                             "".join(f"{t * 1000},{v[0]:.0f},{v[1]:.6g},{v[2]:.0f},{v[3]:.0f}\n" for t, v in new))
                added += len(new)
    return added


def status_file(root: Path) -> Path:
    return Path(root) / "state" / "coinalyze.json"


def due(root: Path, now: float) -> bool:
    """Once a day (an hour's room), and not while a run holds the lock."""
    try:
        last = float(json.loads(status_file(root).read_text(encoding="utf-8")).get("started_s") or 0)
    except (OSError, ValueError):
        last = 0.0
    return now - last >= DAY_S - HOUR_S and not runlock.is_locked(Path(root) / "state" / "coinalyze.lock")


def start(root: Path, popen: Callable[..., Any] = subprocess.Popen) -> None:
    """The dashboard's hourly look: one run in the background, as auto_train.start_job starts a round."""
    status_file(root).parent.mkdir(parents=True, exist_ok=True)
    atomic_write(status_file(root), json.dumps({"started_s": time.time()}))   # also when it fails: tomorrow again
    kw: Dict[str, Any] = {"cwd": str(root), "stdin": subprocess.DEVNULL, "env": {**os.environ, "PYTHONIOENCODING": "utf-8"}}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.IDLE_PRIORITY_CLASS
    log = Path(root) / "logs" / "coinalyze.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "ab") as out:
        popen([sys.executable, "-u", str(Path(root) / "tools" / "coinalyze.py"), "--root", str(root)],
              stdout=out, stderr=subprocess.STDOUT, **kw)


def main(argv=None, get: Callable[..., Any] | None = None) -> int:
    ap = argparse.ArgumentParser(description="B108: Coinalyze's daily, hourly and 5-minute figures, added to data/coinalyze.")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    from engine.market import source_links
    key = source_links.key("coinalyze", Path(a.root) / KEY_FILE.name)
    if not key:
        print("No Coinalyze key: the owner sets it himself. Nothing fetched.", flush=True)
        return 0
    lock = runlock.acquire(Path(a.root) / "state" / "coinalyze.lock")
    if lock is None:
        print("Another Coinalyze run is going.", flush=True)
        return 0
    try:
        added = collect(Path(a.root), Coinalyze(key, get), time.time())
    except Exception as e:  # noqa: BLE001  one line, never the key; the next day tries again
        print(f"Coinalyze: stopped ({type(e).__name__}: {str(e).replace(key, '***')[:120]})", flush=True)
        return 1
    finally:
        runlock.release(lock)
    print(f"Coinalyze: {added} new rows in data/coinalyze.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
