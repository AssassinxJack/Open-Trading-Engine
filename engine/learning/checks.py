"""Run scheduled checks and report warnings.

    .venv\\Scripts\\python.exe tools\\checks.py            the daily ones (the dashboard runs them itself, once a day)
    .venv\\Scripts\\python.exe tools\\checks.py --round    the automatic round, at its end: the daily ones, and each
                                                          weekly one that has not run for WEEK_S

Daily
  C4   every open Live position has a confirmed stop: from Live's own state files, never a question to OKX
  C8   free disk space (red under FREE_GB) and the size of Live's log
  C21  the liquidation files in data/liquidations (OKX's and Binance's) grew in the last 2 hours
  C3   report the paper scoreboard for each account
  C25  the signal trace of the last 2 days (tools/signal_trace.py): each Live and Demo opportunity from signal
       to exit, missing signals and missing evidence
Weekly
  C5   the veto test (tools/model_eval.py --profile live, as "Veto test.bat")
  C17  the replay of the signals Live skipped, 7 days (tools/missed_signals.py: OKX's public candles, no key)
  U9   the breakouts Live skipped as too far past the level (OVEREXTENDED) against those it took, both replayed the
       same way: n, mean, spread and the chance test's p per side; answered once each side has ENOUGH trades.
       A report only: no rule changes.
  C18  the drift guard on that replay (tools/drift_watch.py): its one line
  C14  what the one model expected in Live against how Live's own trades ended
Every round (--round)
  C24  the newest round manifest re-read (tools/manifest.py): the same code, settings, tables and kept models
Writes logs/checks/checks.json: per check whether it is fine, one line and when. Both dashboard pages show one green or
red line per check, and the learning ledger (tools/ledger.py) a row per check.
A check only warns: it never starts, stops or restarts a bot, never ends a process, never sends an order and never
opens settings.json.
"""
from __future__ import annotations

import argparse
import bisect
import calendar
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from state import atomic_write  # noqa: E402   B71: one safe write with the Windows retry
HOUR_S, DAY_S = 3_600, 86_400
WEEK_S = 6 * DAY_S         # a weekly check runs again from this long after its last run: a weekly round always runs it
FREE_GB = 5                # Minimum free space for the check.
FRESH_S = 2 * HOUR_S       # C21
C3_FROM = calendar.timegm((2026, 12, 1, 0, 0, 0))
ENOUGH = 50                # C3, U9: trades before a number says something (as the ledger)
PAIRED = 30                # C14: Live trades per group before a group's average says something (as drift_watch)
NAMES = {"C4": "Live stops", "C8": "disk and Live log", "C21": "liquidation files", "C3": "paper scoreboard",
         "C5": "veto test", "C17": "missed Live signals", "U9": "skipped breakouts", "C18": "drift guard",
         "C14": "Live model against its trades", "C23": "database against the files (B138)",
         "C24": "round manifest (B151)", "C25": "signal trace (B242b)"}
DAILY, WEEKLY = ("C4", "C8", "C21", "C3", "C23", "C25"), ("C5", "C17", "U9", "C18", "C14")
ROUND = ("C24",)   # at the end of every round, whatever the week says
Result = tuple   # (fine, one line) and, for U9, a dict of more fields


def path(root: Path) -> Path:
    return Path(root) / "logs" / "checks" / "checks.json"


def read(root: Path) -> Dict[str, Any]:
    try:
        got = json.loads(path(root).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _json(p: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(p).read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _newest(folder: Path, pattern: str) -> Optional[Path]:
    found = sorted(Path(folder).glob(pattern), key=lambda f: f.stat().st_mtime)
    return found[-1] if found else None


# ---------- daily ----------
def c4(root: Path, now: float, runner) -> Result:
    import dashboard_data as dd
    open_ = dd._market_positions(Path(root) / "state" / "live_state.json")
    if not open_:
        return True, "no open Live position"
    bad = [p["inst_id"] for p in open_ if not p["stop_confirmed"]]
    return not bad, f"{len(open_) - len(bad)} of {len(open_)} open Live positions have a confirmed stop" + (
        f"; NOT: {', '.join(bad)}" if bad else "")


def c8(root: Path, now: float, runner) -> Result:
    free = shutil.disk_usage(root).free / 1e9
    live = Path(root) / "logs" / "live"
    size = sum(f.stat().st_size for f in (live / "decisions.jsonl", live / "desk.sqlite") if f.exists()) / 1e6
    return free >= FREE_GB, f"{free:,.0f} GB free" + (f" (under {FREE_GB} GB: time to clean up)" if free < FREE_GB
                                                      else "") + f"; Live's log {size:,.0f} MB"


def c21(root: Path, now: float, runner) -> Result:
    folder = Path(root) / "data" / "liquidations"
    late = [ex for ex in ("okx", "binance")
            if now - max((f.stat().st_mtime for f in folder.glob(f"{ex}_*.csv")), default=0) > FRESH_S]
    return not late, ("OKX's and Binance's files grew in the last 2 hours" if not late else
                      f"{' and '.join(late)}: nothing written for 2 hours; start \"Collect liquidations.bat\" again")


def c23(root: Path, now: float, runner) -> Result:
    """Check the current file rows and catch up missing database rows without deleting the database's history."""
    from tools import desk_db   # ROOT is on the path, both run as a script and imported by the dashboard
    got = desk_db.check(root, catch_up=True)
    if not got["db"]:
        return False, "no data/desk.db yet: Setup OKX Desk.bat or tools/desk_db.py --migrate makes it"
    off = [f"{k} unreadable" if v["unreadable"] else
           f"{k}: {v['missing']} file-only rows, {v['different']} shared rows differ"
           for k, v in got["tables"].items() if not v["same"]]
    line = "storage comparison: " + ("; ".join(off) if off else "every table matches the current files")
    retained = [f"{k}: {v['retained']}" for k, v in got["tables"].items() if v["retained"]]
    restored = sum(v["caught_up"] for v in got["tables"].values())
    if retained:
        line += "; database-only rows retained (" + ", ".join(retained) + ")"
    if restored:
        line += f"; {restored} missing rows restored"
    return not off, line


def c24(root: Path, now: float, runner) -> Result:
    """The newest manifest the learning round wrote, re-read: what still matches, and what changed since."""
    from tools import manifest
    m = manifest.newest(Path(root) / "logs" / "training")
    if m is None:
        return True, "no manifest yet: the next learning round writes one"
    ok, lines = manifest.check(Path(root), m)
    return ok, f"{m.name}: " + "; ".join(lines)


def c25(root: Path, now: float, runner) -> Result:
    """The signal trace of the last 2 days (tools/signal_trace.py, read-only); red when a log is missing or an
    opportunity's chain breaks or a scan gap leaves a stretch without evidence (missing evidence)."""
    from tools import signal_trace
    got = signal_trace.write(Path(root), hi=int(now * 1000))
    broken = sum(o["class"] == "missing evidence" for o in got["opportunities"])
    return not broken and not got["missing_sources"] and not got["gaps"], signal_trace.summary(got)


def c3(root: Path, now: float, runner) -> Result:
    board = _json(Path(root) / "logs" / "paper_lab" / "board.json")
    accounts = [a for a in board.get("accounts") or [] if isinstance(a, dict)]
    enough = [a for a in accounts if int(a.get("trades") or 0) >= ENOUGH]
    up = sorted((a for a in enough if float(a.get("net_closed") or 0) > 0), key=lambda a: -float(a["net_closed"]))
    line = (f"per account: {len(up)} of the {len(enough)} with {ENOUGH}+ closed trades above zero ({len(accounts)} "
            "accounts)" + "".join(f"; {a['name']} ${float(a['net_closed']):+,.2f} over {a['trades']}" for a in up[:3]))
    running = now * 1000 - float(board.get("last_ms") or 0) < 10 * 60_000
    return running, line if running else f"{line}; the paper lab is not running"


# ---------- weekly ----------
def _tool(runner, root: Path, name: str, *args: str) -> int:
    return runner([sys.executable, "-u", str(Path(root) / "tools" / name), *args], cwd=str(root)).returncode


def c5(root: Path, now: float, runner) -> Result:
    rc = _tool(runner, root, "model_eval.py", "--profile", "live")
    f = _newest(Path(root) / "logs" / "backtest", "model_eval_live_*.json")
    if rc != 0 or f is None or f.stat().st_mtime < now - 5:
        return False, f"the veto test did not finish (code {rc})"
    pct = lambda v: f"{v:+.2f}%" if isinstance(v, (int, float)) else str(v)  # noqa: E731
    return True, "; ".join(f"{k}: {pct(v.get('total_pct'))} over {v.get('trades')} trades"
                           for k, v in (_json(f).get("variants") or {}).items())


def c17(root: Path, now: float, runner) -> Result:
    rc = _tool(runner, root, "missed_signals.py", "--days", "7")
    rep = _newest(Path(root) / "logs" / "training", "gemist_live_*.txt")
    if rc != 0 or rep is None or rep.stat().st_mtime < now - 5:
        return False, f"the replay of the signals Live skipped did not finish (code {rc})"
    text = rep.read_text(encoding="utf-8", errors="replace")
    said = lambda label: next((x.split(label, 1)[1].strip() for x in text.splitlines() if label in x), "?")  # noqa: E731
    return True, (f"7 days replayed: taken by Live {said('Genomen door Live (nagespeeld)')}; left "
                  f"{said('Laten liggen, alles samen')} (trades, won, result after costs)")


DRIFT = (("wijkt af", "off"), ("te weinig signalen om iets te zeggen", "too few signals to say anything"),
         ("geen afwijking gezien", "no drift seen"), ("nagespeelde signalen waarvan het model winst verwacht",
                                                      "replayed signals the model expected profit from"),
         ("de toets beloofde", "the test promised"), ("toevalsmarge", "margin of chance"), (" van de ", " of the "),
         (" nodige", " needed"))


def c18(root: Path, now: float, runner) -> Result:
    rc = _tool(runner, root, "drift_watch.py", "--days", "7")
    rep = _newest(Path(root) / "logs" / "training", "drift_*.txt")
    if rc != 0 or rep is None or rep.stat().st_mtime < now - 5:
        line = f"the drift guard did not finish (code {rc})"
        return False, line, {"audit": {"schema": 1, "id": "c18", "title": "C18 drift and coverage", "source_s": None,
                                      "status": "wait", "reason": line, "owner": "Training", "source_kind": "training_replay",
                                      "dependency": "A new checked drift report with replay coverage", "pins": {}, "facts": {}}}
    lines = rep.read_text(encoding="utf-8").splitlines()
    line = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("OORDEEL:")), "?")
    audit = {}
    try:
        audit = json.loads(next((x.removeprefix("B377 evidence ") for x in reversed(lines)
                                 if x.startswith("B377 evidence ")), "{}"))
    except ValueError:
        pass
    if not isinstance(audit, dict) or audit.get("schema") != 1 or audit.get("id") != "c18":
        audit = {"schema": 1, "id": "c18", "title": "C18 drift and coverage", "source_s": None,
                 "status": "unverified", "reason": "The saved report has a verdict without a coverage receipt.",
                 "owner": "Training", "source_kind": "training_replay", "dependency": "A fresh C18 coverage receipt",
                 "pins": {"report": rep.name}, "facts": {}}
    for nl, en in DRIFT:
        line = line.replace(nl, en)
    return not line.startswith("off"), line, {"audit": audit}


def c14(root: Path, now: float, runner) -> Result:
    """Each of Live's own closed trades with the one model's expectation for that market just before it opened."""
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    import drift_watch
    live = Path(root) / "logs" / "live"
    trades = [t for t in _json(live / "closed_trades.json").get("rows") or []
              if t.get("by_bot") and t.get("fully_closed") and isinstance(t.get("net"), (int, float)) and t.get("open_ms")]
    if not trades or not (live / "decisions.jsonl").exists():
        return True, "no closed Live trade of the bot yet"
    seen, _loads = drift_watch.read_log(live / "decisions.jsonl", min(int(t["open_ms"]) for t in trades) - 10 * 60_000)
    by: Dict[str, List[tuple]] = {}
    for d in seen:
        if isinstance(d.get("expected"), (int, float)):
            by.setdefault(d["inst"], []).append((d["ts"], d["expected"]))
    groups: Dict[bool, List[float]] = {True: [], False: []}
    for t in trades:   # the last expectation from 10 minutes before the fill to a minute after it
        mine = by.get(t.get("inst_id")) or []
        k = bisect.bisect_right(mine, (int(t["open_ms"]) + 60_000, float("inf")))
        if k and mine[k - 1][0] >= int(t["open_ms"]) - 10 * 60_000:
            groups[mine[k - 1][1] > 0].append(float(t["net"]))
    said = lambda xs: f"{len(xs)} trades, ${sum(xs) / len(xs):+,.2f} each" if xs else "0 trades"  # noqa: E731
    yes, no = groups[True], groups[False]
    line = f"the model expected profit: {said(yes)}; the rest: {said(no)} (real results, Live's own trades)"
    if min(len(yes), len(no)) < PAIRED:
        return True, f"{line}; too few to say anything ({PAIRED} per side needed)"
    worse = sum(yes) / len(yes) < sum(no) / len(no)
    return not worse, line + ("; the trades it expected profit from did WORSE" if worse else "")


def u9(root: Path, now: float, runner) -> Result:
    """Every replay C17 wrote (gemist_live_*.csv; a signal in two files counts once, from the newest file)."""
    import csv
    import statistics
    sys.path[:0] = [str(ROOT / "tools")]
    import bootstrap
    rows: Dict[tuple, Dict[str, str]] = {}
    for f in sorted((Path(root) / "logs" / "training").glob("gemist_live_*.csv")):   # the name holds its date and time
        with f.open(encoding="utf-8", newline="") as fh:
            rows.update({(r.get("inst"), r.get("decision_ms"), r.get("action")): r for r in csv.DictReader(fh)})
    if not rows:
        return False, "no replay of Live's signals yet (C17)"
    sides: Dict[str, List[tuple]] = {"taken": [], "skipped": []}
    for r in rows.values():
        side = "taken" if r.get("taken") == "1" else "skipped" if "OVEREXTENDED" in (r.get("why") or "") else None
        try:
            if side:
                sides[side].append((int(r["decision_ms"]), float(r["net_bps"])))
        except (TypeError, ValueError):
            continue   # a signal the replay could not finish
    more, said = {}, []
    for side, title in (("taken", "taken by Live"), ("skipped", "skipped as too far past the level")):
        nets = [n for _m, n in sides[side]]
        c = bootstrap.chance([m for m, _n in sides[side]], nets)
        sd = statistics.stdev(nets) if len(nets) > 1 else None
        more[side] = {**c, "sd": None if sd is None else round(sd, 2)}
        said.append(f"{title} {len(nets)} trades" + (f", {c['mean'] / 100:+.2f}% each" if nets else "") +
                    (f" (spread {sd / 100:.2f}%, p {c['p']:.2f})" if sd is not None else ""))
    answered = min(len(v) for v in sides.values()) >= ENOUGH
    return True, "; ".join(said) + (f"; answered: {ENOUGH}+ trades on each side" if answered else
                                    f"; open until each side has {ENOUGH} trades"), {"answered": answered, "sides": more}


CHECKS: Dict[str, Callable[..., Result]] = {"C4": c4, "C8": c8, "C21": c21, "C3": c3, "C5": c5, "C17": c17, "U9": u9,
                                              "C18": c18, "C14": c14, "C23": c23, "C24": c24, "C25": c25}


def run(root: Path = ROOT, now: Optional[float] = None, weekly: bool = False,
        runner: Callable[..., Any] = subprocess.run, *, progress=None) -> Dict[str, Any]:
    """Runs the daily checks, and with weekly the weekly ones that are due; writes and returns checks.json."""
    now = time.time() if now is None else now
    got = read(root).get("checks") or {}
    todo = [c for c in DAILY if c != "C3" or now >= C3_FROM]
    if weekly:
        todo += [c for c in WEEKLY if now - float((got.get(c) or {}).get("when_s") or 0) >= WEEK_S] + list(ROUND)
    if progress is not None:
        progress(f"Scheduled checks queued: {', '.join(todo)}.")
    for c in todo:
        started = time.monotonic()
        try:
            ok, line, *more = CHECKS[c](Path(root), now, runner)
        except Exception as e:  # noqa: BLE001  a check that breaks says so, it never stops the others
            ok, line, more = False, f"the check could not run ({type(e).__name__}: {e})"[:300], []
        got[c] = {"name": NAMES[c], "ok": bool(ok), "line": line, "every": "daily" if c in DAILY else "every round" if c in ROUND else "weekly",
                  "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(now)), "when_s": now,
                  "elapsed_s": round(time.monotonic() - started, 3), **(more[0] if more else {})}
        if progress is not None:
            progress(f"Scheduled check {c} recorded: {'OK' if ok else 'warning'} · {NAMES[c]}.")
    # two writers (the dashboard's daily look and the round's weekly checks, which take minutes): read the file
    # again just before writing, and keep per check the newer result, so neither drops the other's
    now_on_disk = read(root).get("checks") or {}
    for c, v in now_on_disk.items():
        if isinstance(v, dict) and float(v.get("when_s") or 0) > float((got.get(c) or {}).get("when_s") or 0):
            got[c] = v
    out = {"made": time.strftime("%Y-%m-%d %H:%M", time.localtime(now)), "checks": {c: got[c] for c in CHECKS if c in got}}
    atomic_write(path(root), json.dumps(out, indent=1))
    return out


def daily(root: Path, now: float) -> bool:
    """The dashboard's hourly look: the daily checks when the last ran a day ago (an hour's room). True if they ran."""
    if now - float((read(root).get("checks", {}).get("C4") or {}).get("when_s") or 0) < DAY_S - HOUR_S:
        return False
    run(root, now)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The checks that run by themselves; they only warn.")
    ap.add_argument("--round", action="store_true", help="also the weekly checks that are due (the automatic round)")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    sys.path[:0] = [str(ROOT)]

    def report_progress(line):
        try:
            print(f"  {line}", flush=True)
        except (OSError, ValueError):
            pass

    for c, v in run(a.root, weekly=a.round, progress=report_progress if a.round else None)["checks"].items():
        print(f"  {'ok ' if v['ok'] else 'RED'} {c} {v['name']}: {v['line']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
