"""What Live left lying: every breakout signal Live saw and did not take, replayed with the bot's own exit rule.
Read-only: Live's log, and OKX's public candles (history-candles: an address the bot itself never asks; no key).

  .venv\\Scripts\\python.exe tools\\missed_signals.py           the last 3 days of logs/live
  ... --days 6

Live writes down every signal with a direction and why it left it: its filter's codes (OVEREXTENDED, ...), a score
too low after costs, or Risk's veto. Per market the candles of those days are fetched once and kept in
data/candles_live (a later run only asks what is newer). Each signal is then replayed as the rule test replays: in
at the first minute that opens after Live's decision, out by the exit rule, costs off (Live's own estimate for that
signal where it wrote one, else the rule test's). One trade at a time per market with the bot's cooldown, so a
signal that repeats every minute counts once. What Live took is replayed the same way next to it, so both are
measured alike; the real result of the real trades is live_result.py's.
The report (logs/training/gemist_live_...txt) counts per reason; the csv next to it holds every replayed signal.
shortcut: a signal counts under each of its reasons, so the reasons add up to more than the total.
The older bottoms and tops of the 4H and 1D candles count as in Live (risk._read_level): each market's are fetched too.
shortcut: the candles older than a day before the first signal are hours, not minutes: enough for the 1H ATR and
the 7-day level, and a tenth of the requests.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from log_io import jsonl_records  # noqa: E402
from state import atomic_output, atomic_write  # noqa: E402
import train_entry_model as tm  # noqa: E402
from analyst import LONG, SHORT  # noqa: E402
from config import EXIT_RULES  # noqa: E402

bt = tm.bt
HOST = "https://eea.okx.com"   # public, no key; the host the bots use too
M1, HOUR, DAY = bt.M1, 3_600_000, 86_400_000
PAUSE_S = 0.2                  # between requests: a quarter of what OKX allows for history-candles
COOLDOWN_MS = 300_000          # after an exit, per market, as the bot
ENOUGH = 300                   # fewer trades than this prove nothing; the rule test asks the same of a rule
TAKEN, LOW, UNSAID, PASSED = "genomen door Live", "score na kosten te laag", "geen reden gelogd", "goedgekeurd, niet genomen"
CODE = re.compile(r"\b([A-Z][A-Z_]{4,}):")
Signal = Dict[str, Any]


def get(path: str, params: Dict[str, str]) -> List[Any]:
    req = urllib.request.Request(HOST + path + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "Mozilla/5.0"})
    body = json.load(urllib.request.urlopen(req, timeout=15))
    if body.get("code") != "0":
        raise ValueError(body.get("msg") or "OKX refused")
    return body["data"]


# ---------- Live's log ----------
def _label(text: str) -> str:
    """A reason without its numbers, so the same reason on another day or coin lands in the same row."""
    return re.sub(r"\s+", " ", re.sub(r"[-+]?\d[\d.,:]*", "#", str(text))).strip()[:50]


def read_log(path: Path, since_ms: int) -> List[Signal]:
    """Live's signals with a direction since since_ms, one per market and minute, each with why Live left it
    ([TAKEN] when its order filled): {"inst", "ts", "action", "score", "cost", "why"}."""
    seen: Dict[Tuple[str, int], Signal] = {}
    by_id: Dict[str, Signal] = {}
    with Path(path).open("rb") as file:
        rows = (raw for raw in file if b'"NO_TRADE"' not in raw)
        for e in jsonl_records(rows, path, containing=('candidate"', '"veto"', '"fill_filled"')):
            ts, ev = int(e.get("ts_ms") or 0), e.get("event")
            if ts < since_ms:
                continue
            if ev in ("candidate", "fast_candidate") and e.get("action") in (LONG, SHORT):
                s = seen.setdefault((e["inst_id"], ts // M1), {
                "inst": e["inst_id"], "ts": ts, "action": e["action"], "score": e.get("raw_score") or e.get("score"),
                "cost": (e.get("costs") or {}).get("total_bps"), "why": [], "ok": False, "low": False, "taken": False})
                # the fast look writes its filter's codes in a sentence: "filter rejected: CODE: why; CODE: why"
                codes = e.get("reject_codes") or CODE.findall((e.get("reason") or "").partition("filter rejected:")[2])
                s["why"] += [c for c in dict.fromkeys(map(_label, codes)) if c not in s["why"]]
                s["ok"] = s["ok"] or bool(e.get("qualified"))
                s["low"] = s["low"] or "minus costs" in (e.get("reason") or "")
                if e.get("signal_id"):
                    by_id[e["signal_id"]] = s
            elif ev in ("veto", "fill_filled"):
                s = by_id.get(e.get("signal_id")) or seen.get((e.get("inst_id"), ts // M1)) or seen.get((e.get("inst_id"), ts // M1 - 1))
                if s is None or (ev == "fill_filled" and e.get("signal_id") not in by_id):
                    continue   # a fill without a signal of ours is a position closing
                if ev == "fill_filled":
                    s["taken"] = True
                elif (label := "veto: " + _label(e.get("reason", ""))) not in s["why"]:
                    s["why"].append(label)
    for s in seen.values():
        if s["taken"]:
            s["why"] = [TAKEN]
        elif not s["why"]:
            s["why"] = [PASSED if s["ok"] else LOW if s["low"] else UNSAID]
    return sorted(seen.values(), key=lambda s: s["ts"])


# ---------- OKX's public candles ----------
def fetch(get, inst: str, bar: str, since_ms: int, sleep=time.sleep, until_ms: int | None = None) -> List[Dict[str, Any]]:
    """Closed candles of this size from since_ms on, oldest first. OKX hands them out newest first, 100 at a time.
    until_ms: start there instead of now (B89: one trade's minutes only)."""
    out: Dict[int, Dict[str, Any]] = {}
    after = str(until_ms) if until_ms else None
    while True:
        p = {"instId": inst, "bar": bar, "limit": "100"}
        if after:
            p["after"] = after
        rows = get("/api/v5/market/history-candles", p) or []
        for r in rows:
            if str(r[8]) == "1":
                out[int(r[0])] = {"ts": int(r[0]), "o": float(r[1]), "h": float(r[2]), "l": float(r[3]), "c": float(r[4]),
                                  "vol": float(r[7] or r[5] or 0), "confirm": "1"}
        if not rows or int(rows[-1][0]) <= since_ms:
            break
        after = rows[-1][0]
        sleep(PAUSE_S)
    return [out[t] for t in sorted(out) if t >= since_ms]


def kept(get, inst: str, bar: str, since_ms: int, cache: Path, sleep=time.sleep) -> List[Dict[str, Any]]:
    """The candles from since_ms on: what the cache holds, topped up with what is newer."""
    f = cache / f"{inst}_{bar}.json"
    have = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    if not have or have[0]["ts"] > since_ms + HOUR:   # the cache does not reach back far enough: start over
        have = []
    new = fetch(get, inst, bar, have[-1]["ts"] if have else since_ms, sleep)
    rows = {b["ts"]: b for b in (*have, *new) if b["ts"] >= since_ms}
    out = [rows[t] for t in sorted(rows)]
    cache.mkdir(parents=True, exist_ok=True)
    atomic_write(f, json.dumps(out))
    return out


def candles(get, inst: str, since_ms: int, cache: Path, sleep=time.sleep) -> List[Dict[str, Any]]:
    """What a replay from since_ms on needs: minutes from a day before it, and before those a week of hours (each as
    one candle at its hour's start), so the 1H ATR and the 7-day level see what the bot saw."""
    c1 = kept(get, inst, "1m", since_ms - DAY, cache, sleep)
    if not c1:
        raise ValueError("no minute candles")
    return [b for b in kept(get, inst, "1H", since_ms - 8 * DAY, cache, sleep) if b["ts"] + HOUR <= c1[0]["ts"]] + c1


def older_candles(get, inst: str, since_ms: int, sleep=time.sleep) -> Dict[str, Tuple[List[int], List[list]]]:
    """The 4H and 1D candles Live reads for the older bottoms/tops, from 300 candles before since_ms on, as
    bt.replay takes them: {bar: (start times, [ts, o, h, l, c] rows)}."""
    out = {}
    for bar, ms in bt.FAR_BARS.items():
        rows = [[b["ts"], b["o"], b["h"], b["l"], b["c"]] for b in fetch(get, inst, bar, since_ms - 301 * ms, sleep)]
        out[bar] = ([r[0] for r in rows], rows)
    return out


def live_far(older: Dict[str, Tuple[List[int], List[list]]], ts: int) -> Dict[str, Tuple[List[int], List[list]]]:
    """What Live had at a decision (risk._candles_before): of the 300 candles that began before it, the closed ones."""
    far = {}
    for bar, ms in bt.FAR_BARS.items():
        starts, rows = older[bar]
        hi = bisect.bisect_left(starts, ts)
        part = [r for r in rows[max(0, hi - 300):hi] if r[0] + ms <= ts]
        far[bar] = ([r[0] for r in part], part)
    return far


# ---------- the replay ----------
def replay_market(c1: List[Dict[str, Any]], sigs: List[Signal], risk: Dict[str, Any], cost: float,
                  funding: float, older=None) -> Tuple[List[Dict[str, Any]], Counter]:
    """One market's signals in time order, one trade at a time with the bot's cooldown.
    Returns (the replayed trades, each with its signal, and how many signals fell out and why)."""
    starts, c5 = [b["ts"] for b in c1], bt.to_5m(c1)
    starts5 = [b["ts"] for b in c5]
    rows, out, free = [], Counter(), 0
    for s in sorted(sigs, key=lambda s: s["ts"]):
        e = bisect.bisect_left(starts, s["ts"])   # the first minute that opens after Live's decision
        if e < bt.WINDOW or e >= len(c1) or c1[e]["ts"] - s["ts"] > 2 * M1 or c1[e]["ts"] - c1[e - 1]["ts"] != M1:
            out["geen koersen rond het signaal"] += 1
            continue
        if c1[e]["ts"] < free:
            out["herhaling terwijl de trade nog liep"] += 1
            continue
        sig = {"i": e - 1, "action": s["action"], "strategy": "breakout", "score": s["score"],
               "c5_end": bisect.bisect_right(starts5, c1[e - 1]["ts"] + M1 - bt.M5)}
        t = bt.replay(c1, c5, sig, risk, s["cost"] or cost, funding, far=older and live_far(older, c1[e]["ts"]))
        if t["reason"] == "open_at_end":
            out["nog niet afgelopen"] += 1
            continue
        free = t["exit_ts"] + M1 + COOLDOWN_MS
        rows.append({**s, **t})
    return rows, out


# ---------- the report ----------
def _stat(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return f"{0:6d}"
    nets = [r["net_bps"] for r in rows]
    return (f"{len(nets):6d}   {sum(n > 0 for n in nets) / len(nets):5.0%}   {sum(nets) / len(nets) / 100:+.2f}% per trade"
            + ("" if len(nets) >= ENOUGH else "   (te weinig om iets te bewijzen)"))


def report(rows: List[Dict[str, Any]], seen: int, out: Counter, since_ms: int, now_ms: int, rule: str) -> str:
    day = lambda ms: time.strftime("%d-%m %H:%M", time.localtime(ms / 1000))   # noqa: E731
    taken, missed = [r for r in rows if r["why"] == [TAKEN]], [r for r in rows if r["why"] != [TAKEN]]
    why = Counter(w for r in missed for w in r["why"])
    lines = [
        f"MISSED LIVE SIGNALS, generated at {time.strftime('%Y-%m-%d %H:%M')}",
        f"Live log from {day(since_ms)} to {day(now_ms)}, replayed on OKX minute prices using exit rule {rule}.",
        f"Live zag {seen} signalen met een richting (een per markt en minuut). Nagespeeld: {len(rows)} trades.",
        "Replay enters on the first minute after the Live decision, takes one trade at a time per market, and deducts costs.",
        "",
        f"  {'':58} trades   won   result after costs",
        f"  {'Genomen door Live (nagespeeld)':58} {_stat(taken)}",
        f"  {'Laten liggen, alles samen':58} {_stat(missed)}",
        "",
        "BY REASON (a signal with two reasons counts in both)",
        *(f"  {w:58} {_stat([r for r in missed if w in r['why']])}" for w, _n in why.most_common()),
        "",
        "EXCLUDED FROM REPLAY",
        *(f"  {n:6d}  {w}" for w, n in out.most_common()),
        "",
        "NOTES",
        "  - This report uses replayed trades. See the live_result.py report for actual trades.",
        f"  - Fewer than {ENOUGH} trades is too little to draw a conclusion.",
        "  - A positive result suggests the filter missed gains. A negative result suggests it avoided losses.",
        "  - The older bottoms and tops of the 4H and 1D candles count here as in Live.",
        "  - This report leaves Live rules unchanged. Changes require your explicit approval.",
        "  - This is not financial advice.",
        ""]
    return "\n".join(lines)


def main(argv=None, get=get, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description="The signals Live left lying, replayed on OKX's public candles (read-only).")
    ap.add_argument("--days", type=float, default=3.0, help="how far back in Live's log")
    ap.add_argument("--log", default=str(ROOT / "logs" / "live" / "decisions.jsonl"))
    ap.add_argument("--rule", choices=tuple(EXIT_RULES), default="auto_bodem", help="the exit rule every signal is replayed with")
    ap.add_argument("--fee-bps", type=float, default=5.0)
    ap.add_argument("--slip-bps", type=float, default=2.0)
    ap.add_argument("--funding-bps-8h", type=float, default=1.0)
    ap.add_argument("--cache", default=str(ROOT / "data" / "candles_live"), help="where the fetched candles are kept")
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "training"))
    a = ap.parse_args(argv)
    now = int(time.time() * 1000)
    since = now - int(a.days * DAY)
    if not Path(a.log).exists():
        print(f"Live log missing: {a.log}", flush=True)
        return 1
    print(f"Reading the last {a.days:g} days of the Live log.", flush=True)
    sigs = read_log(Path(a.log), since)
    if not sigs:
        print("  No directional signals in that period.", flush=True)
        return 1
    markets: Dict[str, List[Signal]] = {}
    for s in sigs:
        markets.setdefault(s["inst"], []).append(s)
    print(f"  {len(sigs)} signals across {len(markets)} markets. Fetching candles and replaying each market ...", flush=True)
    risk, cost = tm.settings(a.rule)["risk"], 2 * (a.fee_bps + a.slip_bps)
    rows: List[Dict[str, Any]] = []
    out: Counter = Counter()
    for n, (inst, ss) in enumerate(sorted(markets.items()), 1):
        try:
            c1 = candles(get, inst, since, Path(a.cache), sleep)
            older = older_candles(get, inst, since, sleep)
        except Exception as e:  # noqa: BLE001  a market OKX no longer lists, or a dropped line: the others go on
            out[f"geen koersen van OKX ({type(e).__name__})"] += len(ss)
            print(f"  {n}/{len(markets)} {inst}: skipped because candles were unavailable ({type(e).__name__})", flush=True)
            continue
        for part in ([s for s in ss if s["why"] == [TAKEN]], [s for s in ss if s["why"] != [TAKEN]]):
            r, o = replay_market(c1, part, risk, cost, a.funding_bps_8h, older)   # what Live took and what it left, each alone
            rows += r
            out.update(o)
        print(f"  {n}/{len(markets)} {inst}: {len(ss)} signals", flush=True)
    if not rows:
        print("  No signals could be replayed. No report was created.", flush=True)
        return 1
    folder, stamp = Path(a.out_dir), time.strftime("%Y%m%d-%H%M")
    folder.mkdir(parents=True, exist_ok=True)
    with atomic_output(folder / f"gemist_live_{stamp}.csv") as draft, draft.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("inst", "decision_ms", "action", "score", "taken", "why", "net_bps", "exit", "hold_min", "mae_bps", "mfe_bps"))
        for r in sorted(rows, key=lambda r: r["ts"]):
            w.writerow((r["inst"], r["ts"], r["action"], r["score"], int(r["why"] == [TAKEN]), " | ".join(r["why"]),
                        r["net_bps"], r["reason"], r["hold_min"], r["mae_bps"], r["mfe_bps"]))
    text = report(rows, len(sigs), out, since, now, a.rule)
    rep = folder / f"gemist_live_{stamp}.txt"
    atomic_write(rep, text)
    print("\n" + text, flush=True)
    print(f"  Report: {rep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
