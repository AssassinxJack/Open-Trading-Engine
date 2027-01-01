"""Warn about missing cost data, refused models and clock drift."""
import json
import time
from pathlib import Path

import dashboard_data as dd
from engine.demo import fill_sim

HOUR = 3_600_000
FIX_COSTS = "When no Training round runs, run tools/fill_sim.py; Demo reads its result within an hour."
_seen = {}
_since = lambda ms, now: time.strftime("%d-%m %H:%M", time.localtime(ms / 1000)) + " or earlier" * (now - ms > 71 * HOUR)  # noqa: E731


def clock(root, _progs, now):
    path = max((root / "data" / "liquidations").glob("binance_*.csv"))
    with open(path, "rb") as fh:   # the line first, then the file's time: a new line in between only adds time
        fh.seek(max(0, fh.seek(0, 2) - 400))
        stamp = int(fh.read().rsplit(b"\n", 2)[-2].split(b",")[0])
    wrote = path.stat().st_mtime * 1000
    if now - wrote < HOUR / 4 and wrote < stamp:   # The file appears to have been saved before the event.
        yield 1, ("The clock of this PC runs behind the exchange: Demo and Live refuse fresh prices and may not close. Press Sync now "
                  "in Windows Settings, Time & language, Date & time.")


def costs(root, _progs, now):
    path = root / "logs" / "training" / "fill_calibration.json"
    cal = fill_sim.load(path.parent)
    if cal.get("starter"):
        yield 3, f"{fill_sim.ASSUMED} {cal['starter']}"
    elif not cal.get("half_spread_bps"):
        yield 1, f"The file with measured costs is empty: accounts that need it refuse every signal. {FIX_COSTS}"
    elif now - path.stat().st_mtime * 1000 > 14 * 24 * HOUR:
        yield 2, f"The measured costs are more than 14 days old. {FIX_COSTS}"


def inputs(root, _progs, now):
    """Model inputs that were empty in every signal for 12 hours: a look at 64 KB of the log for each hour back."""
    if now - _seen.get(root, (0,))[0] > 300_000:
        since, gone, last = {}, None, now
        with open(root / "logs" / "paper_lab" / "signal_rows.jsonl", "rb") as fh:
            pos = fh.seek(0, 2)
            while pos > 0 and now - last < 72 * HOUR and gone != set():
                fh.seek(max(0, pos - 65_536))
                for row in map(json.loads, reversed(fh.read(min(pos, 65_536)).split(b"\n")[1:-1])):
                    empty = {k for k, v in row["inputs"].items() if v is None and k[:4] != "tfm_"}   # tfm_: only with Live
                    gone, last = empty if gone is None else gone & empty, row["ts_ms"]
                    since.update(dict.fromkeys(gone, last))
                pos -= 1 << 19
        _seen[root] = now, {k: t for k, t in since.items() if now - t >= 12 * HOUR}
    if gone := _seen[root][1]:
        yield 1, (f"No signal has had {dd._some(sorted(gone), 8)} since {_since(max(gone.values()), now)}: the models decide "
                  "without it. Tell the coordinator that this data source gives nothing.")


def files(root, _progs, now):
    from tools import daily_freshness
    feeds = daily_freshness.statuses(root / "data", int(now))
    late = {}
    for name, file in daily_freshness.TRAINING_FILES.items():
        if feeds[name]["status"] == "late" and (root / "data" / "macro").is_dir():
            newest = daily_freshness._newest(root / "data" / "macro" / file)
            late.setdefault((feeds[name]["expected_day_ms"] - newest // (24 * HOUR) * 24 * HOUR) // (24 * HOUR) if newest else None, []).append(name)
    said = [f"{' and '.join(filter(None, [', '.join(names[:-1]), names[-1]]))} file{'s are' if len(names) > 1 else ' is'} "
            + ("missing" if days is None else f"{days} day{'s' * (days != 1)} late") for days, names in late.items()]
    if said:
        yield 2, f"{', '.join(said)}. Only Training reads {'them' if sum(map(len, late.values())) > 1 else 'it'}: run tools/refresh_daily.py."


def accounts(root, progs, now):
    lab, groups = root / "logs" / "paper_lab", {}
    live = dd._read_json(root / "state" / "live_last_start.json").get("account") if (progs.get("live") or {}).get("running") else None
    for a in dd._desk_file(lab / "lab.json", dd._file_mark(lab / "lab.json"))["accounts"]:
        tele, stuck = a.get("tele") or {}, []
        if a.get("blown") or a.get("retiring") or a.get("removing") or now - tele.get("last_ms", 0) > HOUR / 4:
            continue
        hours = [(int(h) * HOUR, *(r.get(k) or 0 for k in ("sig", "fault", "approval", "rest"))) for h, r in tele["b"].items()]
        for at, sig, fault, ok, _ in sorted(hours, reverse=True):   # back from now while it could judge (almost) nothing
            if ok or fault < .8 * sig:
                break
            stuck += [at] * bool(fault)
        if len(stuck) > 2:   # this hour and two whole ones; in normal hours at most a quarter of its signals
            why = next((e["reason"] for e in reversed(dd._tail_jsonl(lab / "logs" / "demo" / "decisions.jsonl"))
                        if e.get("reason") and (e.get("account") == a["name"] or str(e.get("ref")).split(":")[0] == a.get("experiment_id"))), "")
            do = "Fit its model again, or delete it." if a.get("model_fault") else FIX_COSTS if "cost cal" in why else "Tell the coordinator."
            why = dd._account_broken(a, why) or (why[:1].upper() + why[1:] or "The reason is not recorded") + "."
            groups.setdefault((1, why, do), []).append((stuck[-1], a["name"]))
        elif len(hours) > 71 and sum(h[1] for h in hours) > 99 and not any(h[3] + h[4] for h in hours) and not a.get("positions"):
            groups.setdefault((2, "Its own rules refused every signal.", "Wait, or delete it."), []).append((min(hours)[0], a["name"]))
    for (level, why, do), found in groups.items():
        yield level, (f"Not trading since {_since(min(found)[0], now)}: {dd._some([n for _, n in sorted(found)], 3)}"
                      f"{' (Live copies it)' if live in dict(map(reversed, found)) else ''}. {why} {do}")


def warnings(root, programs, now=None):
    """[{key, level (1 first), text}] as the page's other warnings; only while Demo runs, the clock always."""
    root, progs, now, out = Path(root), {p.get("id"): p for p in programs or [] if isinstance(p, dict)}, (now or time.time()) * 1000, []
    for part in (clock, costs, inputs, files, accounts) if (progs.get("demo") or {}).get("running") else (clock,):
        try:
            out += [{"key": f"still_{part.__name__}_{n}", "level": level, "text": text} for n, (level, text) in enumerate(part(root, progs, now))]
        except Exception:  # noqa: BLE001  a missing or half-written file says nothing
            pass
    return out
