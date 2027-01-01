"""BTC and ETH options on Deribit, one snapshot an hour from now on: no free history exists (the
analyst's U20). Public figures, no key, no account, no orders.

    .venv\\Scripts\\python.exe tools\\collect_options.py        one snapshot now

The dashboard's hourly look takes one when the newest row is from an earlier hour (due, snapshot): one request per
currency (get_book_summary_by_currency, kind=option). Per snapshot, in data/options/<CUR>_hourly.csv:
  put_call_oi      open interest of all puts over that of all calls
  put_call_volume  the same for the last 24 hours' volume
  atm_iv           the next expiry at least a day away: the mark IV of the put and the call nearest the price, averaged
  skew_iv          on that expiry: the mark IV of the put nearest 95% of the price minus the call nearest 105%; above
                   0: puts cost more, the market pays for protection
  expiry_ms        that expiry (Deribit's options expire at 08:00 UTC)
A row counts from its own minute: it is what Deribit showed then. The rule test reads BTC's as candidate columns
(extra_inputs.options_values); Live does not read Deribit, so they stay training and report columns.
"""
from __future__ import annotations

import argparse
import calendar
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from log_io import append_csv  # noqa: E402
URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
CURRENCIES = ("BTC", "ETH")
HEAD = "ms,put_call_oi,put_call_volume,atm_iv,skew_iv,expiry_ms\n"
HOUR_MS, DAY_MS = 3_600_000, 86_400_000
MONTHS = {m: k for k, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1)}


def expiry_ms(code: str) -> Optional[int]:
    """'29NOV26' -> 08:00 UTC that day, in ms; None when it is no date."""
    try:
        return calendar.timegm((2000 + int(code[-2:]), MONTHS[code[-5:-2]], int(code[:-5]), 8, 0, 0)) * 1000
    except (KeyError, ValueError):
        return None


def summary(rows: List[Dict[str, Any]], now_ms: int) -> Optional[Dict[str, float]]:
    """The snapshot's figures from Deribit's book summaries of one currency's options; None without options."""
    opts = []
    for r in rows:
        p = str(r.get("instrument_name") or "").split("-")   # BTC-29NOV26-60000-P
        when = expiry_ms(p[1]) if len(p) == 4 else None
        if when and p[3] in ("C", "P"):
            opts.append((when, float(p[2]), p[3], float(r.get("open_interest") or 0), float(r.get("volume") or 0),
                         r.get("mark_iv"), float(r.get("underlying_price") or 0)))
    if not opts:
        return None
    total = lambda side, k: sum(o[k] for o in opts if o[2] == side)  # noqa: E731
    out: Dict[str, float] = {"put_call_oi": total("P", 3) / total("C", 3) if total("C", 3) else float("nan"),
                             "put_call_volume": total("P", 4) / total("C", 4) if total("C", 4) else float("nan")}
    later = sorted({o[0] for o in opts if o[0] - now_ms >= DAY_MS})
    out.update(atm_iv=float("nan"), skew_iv=float("nan"), expiry_ms=float(later[0]) if later else float("nan"))
    if later:
        mine = [o for o in opts if o[0] == later[0] and o[5] is not None]
        price = max((o[6] for o in mine), default=0.0)
        near = lambda side, at: min((o for o in mine if o[2] == side), key=lambda o: abs(o[1] - at), default=None)  # noqa: E731
        if price > 0:
            put, call = near("P", price), near("C", price)
            if put and call:
                out["atm_iv"] = (float(put[5]) + float(call[5])) / 2
            low, high = near("P", 0.95 * price), near("C", 1.05 * price)
            if low and high:
                out["skew_iv"] = float(low[5]) - float(high[5])
    return out


def last_ms(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return int(lines[-1].split(",")[0]) if len(lines) > 1 else 0
    except (OSError, ValueError):
        return 0


def due(root: Path, now: float) -> bool:
    """When BTC's newest row is from an earlier hour."""
    return last_ms(Path(root) / "data" / "options" / "BTC_hourly.csv") // HOUR_MS < int(now * 1000) // HOUR_MS


def snapshot(root: Path, now: float, get: Callable[..., Any] | None = None) -> int:
    """One row per currency, added to its file. Returns the rows written; a currency that fails is skipped."""
    if get is None:
        from engine.market import source_links
        get = source_links.get
    folder, ms, done = Path(root) / "data" / "options", int(now * 1000) // 60_000 * 60_000, 0
    folder.mkdir(parents=True, exist_ok=True)
    for cur in CURRENCIES:
        try:
            got = summary(get(URL, params={"currency": cur, "kind": "option"}, timeout=15).json()["result"], ms)
        except Exception:  # noqa: BLE001  that currency only; the next hour tries again
            continue
        if got is None:
            continue
        f = folder / f"{cur}_hourly.csv"
        with append_csv(f, newline="\n") as fh:
            fh.write(("" if fh.tell() else HEAD) + ",".join(
                [str(ms), *(f"{got[k]:.6g}" for k in ("put_call_oi", "put_call_volume", "atm_iv", "skew_iv")),
                 "" if got["expiry_ms"] != got["expiry_ms"] else str(int(got["expiry_ms"]))]) + "\n")
        done += 1
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B109: one snapshot of Deribit's BTC and ETH options (public, read-only).")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    print(f"Options snapshot: {snapshot(a.root, time.time())} of {len(CURRENCIES)} currencies written.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
