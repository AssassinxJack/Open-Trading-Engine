"""Current entry and exit against a new entry, a new exit, and both.

On one set of opportunities (the outcome table's simulated cost, tools/outcomes.py rows()), four arms:

  1  current entry, current exit   Live's chain (entry cut + champion veto, as attribution step 7
                                   builds it) and atr_1u
  2  new entry only                the newest LightGBM candidate or frozen selector the round produced, with atr_1u
  3  new exit only                 Live's chain and B128's frozen adaptive exit
  4  both                          that new entry and that new exit

The window is untouched later data only: at or after the newest freeze of the policies in the comparison,
plus the 14-day embargo. A set that starts before that freeze is refused.

Each arm reports net after costs (the sum and per trade), the worst drawdown of its own equity path,
the trade count and the effective count (attribution's overlap weight). Each other arm minus arm 1 is
one look in the evidence ledger: the 7-day block range (attribution.stats) and the ledger's three
answers. If none of those answers is credible positive, the report says no winner.

A report only. It changes no exit, entry, size or risk value. No key, no orders, no internet.

Integration (do not add it here). In auto_train.py, inside `if has_table:`, immediately after the
tune / champion-test block (`every("tune", tuned, ...)`) and after `side_by_side` has finished
`cow replay` (the outcome table) and `adaptive exit`. The strategy selector has already run
there too, so both new-entry sources are on disk:

    if done.get("cow replay") is True:
        once("factorial", lambda: say_step(
            "entry and exit together on untouched later periods, a report only") or fair(
            "The factorial comparison did not run",
            (sys.executable, "-u", root / "tools" / "factorial.py", "--root", root)))

Also add "tools/factorial.py" to tools/scheduler.py CONSUMERS, beside adaptive_exit.py, so a change
to this file re-runs the step without a new replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_write  # noqa: E402
import attribution  # noqa: E402
import evidence  # noqa: E402
import holdout  # noqa: E402
import outcomes as ot  # noqa: E402

CURRENT_EXIT = "atr_1u"
FORMAL_WEEKS = 16   # the one formal window of an exact comparison
NO_ENTRY = "no new entry this round"
NO_EXIT = "no frozen adaptive exit this round"
NO_WINNER = "no winner"
COST = "net_sim_bps"
WHAT = "B242c factorial"
ANSWERS = ("credible positive", "credible negative", "inconclusive")
WINDOW_RULE = ("decisions at or after the newest freeze of the policies in the comparison, "
               "plus the 14-day embargo")
# (name, which entry, which exit). "current" is Live's chain / atr_1u; "new" is the round's candidate.
SPECS = (
    ("current entry, current exit", "current", "current"),
    ("new entry only", "new", "current"),
    ("new exit only", "current", "new"),
    ("both", "new", "new"),
)


def worst_drawdown(nets) -> float:
    """Worst fall of the running sum from its peak. The peak is never below zero, as the chance test's
    equity path, on this order (the arm's own trades, not a shuffle)."""
    import numpy as np
    x = np.asarray(list(nets) if nets is not None else [], dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0
    run = np.cumsum(x)
    top = np.maximum(np.maximum.accumulate(run), 0.0)
    return round(float((top - run).max()), 4)


def window_start(freezes_ms) -> int:
    """The first decision that is after every listed freeze and the embargo."""
    if not freezes_ms:
        raise ValueError("no policy freeze: there is no untouched later period")
    return int(max(freezes_ms)) + evidence.EMBARGO_MS


def require_untouched(decision_ms, start_ms) -> None:
    """Refuse a set that contains a decision before `start_ms`."""
    import numpy as np
    ms = np.asarray(list(decision_ms) if decision_ms is not None else [], dtype=np.int64)
    if not len(ms):
        return
    if np.any(ms < int(start_ms)):
        raise ValueError("a decision is before the newest freeze: not an untouched later period")


def untouched_mask(decision_ms, start_ms):
    """True for decisions at or after the start."""
    import numpy as np
    ms = np.asarray(decision_ms, dtype=np.int64)
    return ms >= int(start_ms)


def _gap(entry_side: str, exit_side: str, has_entry: bool, has_exit: bool) -> str:
    parts = []
    if entry_side == "new" and not has_entry:
        parts.append(NO_ENTRY)
    if exit_side == "new" and not has_exit:
        parts.append(NO_EXIT)
    return "; ".join(parts)


def _day(ms: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(int(ms) / 1000))


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf"))


def _stress(ms, coin, take, net):
    """Descriptive opportunity losses and coincident losses, using the same after-cost rows."""
    import numpy as np

    if not len(ms):
        return {}
    values = np.where(take, net, 0.0)
    _, days = np.unique(ms // 86_400_000, return_inverse=True)
    _, coins = np.unique(coin, return_inverse=True)
    _, weeks = np.unique(ms // evidence.WEEK_MS, return_inverse=True)
    losses = np.maximum(-values, 0.0)
    loss_total = float(losses.sum())
    return {"net_bps_per_opportunity": round(float(values.mean()), 4),
            "p05_opportunity_bps": round(float(np.quantile(values, .05)), 4),
            "worst_same_day_bps": round(min(0.0, float(np.bincount(days, weights=values).min())), 4),
            "top_coin_loss_share": round(float(np.bincount(coins, weights=losses).max()) / loss_total, 4)
            if loss_total else None,
            "top_week_loss_share": round(float(np.bincount(weeks, weights=losses).max()) / loss_total, 4)
            if loss_total else None}


def judge(ms, strat, coin, hold_current, net_current, current_entry, *, start_ms: int, train: Path,
          has_new_entry: bool, has_new_exit: bool, new_entry=None, hold_new=None, net_new=None,
          entry_name: str = "", exit_name: str = "", current_entry_name: str = "Live chain",
          code_hashes: Optional[Dict[str, str]] = None, end_ms: Optional[int] = None) -> Dict[str, Any]:
    """The four arms on these rows. Every row is one opportunity. Costs are the simulated column the caller
    took from the outcome table: arm 1 and arm 2 read `net_current`, arm 3 and arm 4 read `net_new`.
    Raises when any decision is before `start_ms`, or when a cost the arms need
    is missing (the arms would no longer be on the same opportunities)."""
    import numpy as np
    import executable

    require_untouched(ms, start_ms)
    ms_a = np.asarray(list(ms) if not hasattr(ms, "shape") else ms, dtype=np.int64)
    n = len(ms_a)
    strat_a = np.asarray(strat, dtype=np.int64)
    coin_a = np.asarray(coin, dtype=np.int64)
    hold_c = np.asarray(hold_current, dtype=float)
    net_c = np.asarray(net_current, dtype=float)
    take_c = np.asarray(current_entry, dtype=bool)
    if len(strat_a) != n or len(coin_a) != n or len(hold_c) != n or len(net_c) != n or len(take_c) != n:
        raise ValueError("the arms were given different numbers of opportunities")
    if len(set(zip(ms_a.tolist(), strat_a.tolist(), coin_a.tolist()))) != n:
        raise ValueError("opportunity identities are duplicated")
    if n and not np.isfinite(net_c).all():
        raise ValueError("a current-exit cost is missing: the arms would not be matched")
    if n and not np.isfinite(hold_c).all():
        raise ValueError("a current-exit hold is missing: the arms would not be matched")
    take_n = np.zeros(n, dtype=bool) if new_entry is None else np.asarray(new_entry, dtype=bool)
    if has_new_entry and len(take_n) != n:
        raise ValueError("the new entry does not cover the same opportunities")
    hold_n = net_n = None
    if has_new_exit:
        hold_n = np.asarray(hold_new, dtype=float)
        net_n = np.asarray(net_new, dtype=float)
        if len(hold_n) != n or len(net_n) != n:
            raise ValueError("the new exit does not cover the same opportunities")
        if n and (not np.isfinite(net_n).all() or not np.isfinite(hold_n).all()):
            raise ValueError("a new-exit cost is missing: the arms would not be matched")
    hashes = code_hashes or {}

    def one(name: str, entry_side: str, exit_side: str) -> Dict[str, Any]:
        gap = _gap(entry_side, exit_side, has_new_entry, has_new_exit)
        if gap:
            return {"name": name, "missing": gap}
        take = take_n if entry_side == "new" else take_c
        net = net_n if exit_side == "new" else net_c
        hold = hold_n if exit_side == "new" else hold_c
        exit_id = (exit_name or "adaptive exit") if exit_side == "new" else CURRENT_EXIT
        who = (entry_name or "new entry") if entry_side == "new" else current_entry_name
        if not n or not take.any():
            stats = attribution.stats(ms_a[:0], net[:0] if n else net)
            return {"name": name, "entry": who, "exit": exit_id, "cost": COST, "trades": 0, "effective": 0,
                    "skipped": n, "stress": _stress(ms_a, coin_a, take, net),
                    "net_sum_bps": 0.0, "net_per_trade_bps": None, "worst_drawdown_bps": 0.0,
                    "low": stats["low"], "high": stats["high"], "blocks": stats["blocks"],
                    "versus_zero": attribution.label(stats, 1)}
        w = executable.overlap_weight(strat_a, coin_a, ms_a, executable.ends(ms_a, hold))
        order = np.argsort(ms_a[take], kind="mergesort")
        path = net[take][order]
        stats = attribution.stats(ms_a[take], path)
        return {"name": name, "entry": who, "exit": exit_id, "cost": COST, "trades": int(take.sum()),
                "skipped": n - int(take.sum()), "stress": _stress(ms_a, coin_a, take, net),
                "effective": round(float(w[take].sum())), "net_sum_bps": round(float(path.sum()), 4),
                "net_per_trade_bps": round(float(path.mean()), 4), "worst_drawdown_bps": worst_drawdown(path),
                "low": stats["low"], "high": stats["high"], "blocks": stats["blocks"], "block_days": stats["block_days"],
                "versus_zero": attribution.label(stats, 1)}

    arms = [one(*spec) for spec in SPECS]
    base_take, base_net = take_c, net_c
    comparisons = []
    train = Path(train)
    for spec, arm in zip(SPECS, arms):
        name, entry_side, exit_side = spec
        if name == SPECS[0][0] or arm.get("missing"):
            continue
        take = take_n if entry_side == "new" else take_c
        net = net_n if exit_side == "new" else net_c
        diff = np.where(take, net, 0.0) - np.where(base_take, base_net, 0.0) if n else np.zeros(0)
        stats = attribution.stats(ms_a, diff)
        stats["all_zero"] = bool(n and not np.any(diff))
        hi = int(ms_a.max()) if n else int(start_ms)
        line = evidence.line(WHAT, name, stats, code_hash=hashes.get(name), freeze_time=int(start_ms) - evidence.EMBARGO_MS,
                             data_window=[int(start_ms), int(end_ms) if end_ms else hi], post_freeze=True, cost_column="sim",
                             exploratory=end_ms is None,   # before the window is whole, an interim, never a look
                             months=evidence.months_of(ms_a, diff) if n else [0, 0],
                             compared_to=SPECS[0][0], arm_trades=[int(take.sum()) if n else 0, int(base_take.sum()) if n else 0])
        stored = _remember(train, line) if n else {}
        label = stored.get("label") or "inconclusive"
        if label not in ANSWERS:
            label = "inconclusive"
        comparisons.append({"arm": name, "versus": SPECS[0][0], "mean_bps": stats["mean"], "low": stats["low"],
                            "high": stats["high"], "blocks": stats["blocks"], "block_days": stats.get("block_days"),
                            "p": stats.get("p"), "label": label, "why": stored.get("why"), "q": stored.get("q"),
                            "look_count": stored.get("look_count"), "answers": list(ANSWERS)})
    winners = [c["arm"] for c in comparisons if c["label"] == "credible positive"]
    out = {"opportunities": n, "cost": COST, "arms": arms, "comparisons": comparisons,
           "verdict": NO_WINNER if not winners else ", ".join(winners),
           "window": {"rule": WINDOW_RULE, "from_ms": int(start_ms)}}
    out["text"] = report(out)
    return out


def _remember(train: Path, line: Dict[str, Any]) -> Dict[str, Any]:
    """Append the look. The same id with the same result is already the ledger's line."""
    written = evidence.append(train, [line])
    if written:
        return written[0]
    for old in reversed(evidence.read(train)):   # the newest receipt of this look, never a superseded one
        if old.get("id") == line["id"]:
            return old
    return line


def report(r: Dict[str, Any]) -> str:
    """Plain text. The verdict line is `no winner` when no arm's ledger answer is credible positive."""
    w = r.get("window") or {}
    lines = ["ENTRY X EXIT (B242c)", f"Window: {w.get('rule') or WINDOW_RULE}."]
    if w.get("from_ms"):
        lines.append(f"From {_day(w['from_ms'])} on.")
    if w.get("freezes"):
        lines.append("Freezes: " + "; ".join(f"{f['name']} {_day(f['freeze_ms'])}" for f in w["freezes"]) + ".")
    if why := r.get("why") or r.get("reason"):
        lines.append(str(why))
    if dependency := r.get("dependency"):
        lines.append(dependency)
    lines.append(f"Opportunities: {r.get('opportunities', 0):,}. Cost: {r.get('cost', COST)} (the same column for every arm).")
    lines.append("")
    lines.append("ARMS")
    for a in r.get("arms") or []:
        if a.get("missing"):
            lines.append(f"  {a['name']}: {a['missing']}")
            continue
        per = "no trades" if a.get("net_per_trade_bps") is None else f"{a['net_per_trade_bps']:+.4f} bps per trade"
        lines.append(f"  {a['name']}: {a.get('entry')} / {a.get('exit')}; {a.get('trades', 0):,} trades, "
                     f"effective {a.get('effective', 0)}; net {a.get('net_sum_bps', 0):+.4f} bps ({per}); "
                     f"worst drawdown {a.get('worst_drawdown_bps', 0):.4f} bps")
    lines += ["", "AGAINST THE CURRENT ARM"]
    if not r.get("comparisons"):
        lines.append("  nothing new to compare.")
    for c in r.get("comparisons") or []:
        mean = "no trades" if c.get("mean_bps") is None else f"{c['mean_bps']:+.2f} bps"
        low, high = c.get("low"), c.get("high")
        span = "no 7-day range" if low is None or high is None else f"95% {low:+.2f} to {high:+.2f}, {c.get('blocks')} blocks of 7 days"
        lines.append(f"  {c['arm']} minus current: {mean} ({span}); {c['label']} ({c.get('why')})")
    lines += ["", r.get("verdict") or NO_WINNER, ""]
    return "\n".join(lines)


def _selector_meta(root: Path, now_ms: int) -> Optional[Dict[str, Any]]:
    train = root / "logs" / "training"
    path = train / "selector_policies.json"
    if not path.is_file():
        return None
    try:
        policies = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(policies, dict) or not policies:
        return None
    import strategy_selector as ss
    try:
        cid, policy = ss.newest_selector(train, policies, now_ms)
    except (KeyError, TypeError, ValueError):
        return None
    if cid is None or not isinstance(policy, dict) or not policy.get("freeze"):
        return None
    return {"kind": "selector", "name": str(cid), "policy": policy, "freeze_ms": int(policy["freeze"]),
            "produced_ms": int(path.stat().st_mtime * 1000),
            "hash": str(policy.get("receipt") or policy.get("code") or cid)}


def _challengers(root: Path) -> List[Dict[str, Any]]:
    found = []
    for folder in (root / "models" / "challengers", root / "models" / "candidate"):
        if not folder.is_dir():
            continue
        for f in folder.iterdir():
            # the removed models' old files (xgb_, cat_, ert_, lin_, lgbw_) never compete
            if not f.is_file() or f.suffix.lower() not in {".npy", ".txt", ".pt"} or not f.name.startswith("lightgbm_"):
                continue
            meta_path = f.with_suffix(".json")
            if not meta_path.is_file():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(meta, dict) or ("split_ms" not in meta and "champion_test" not in meta):
                continue
            produced = int(max(f.stat().st_mtime, meta_path.stat().st_mtime) * 1000)
            # frozen when its files were written, never its split: it was chosen on rows after the split
            found.append({"kind": "challenger", "name": f.name, "path": f,
                          "freeze_ms": max(int(meta.get("split_ms") or 0), produced), "produced_ms": produced,
                          "hash": evidence.file_hash(f) or f.name})
    return found


def _entry_choice(root: Path, now_ms: int) -> Optional[Dict[str, Any]]:
    """The newest of the frozen selector and the challenger files. None when the round produced neither."""
    options = [o for o in (_selector_meta(root, now_ms),) if o]
    options += _challengers(root)
    if not options:
        return None
    return max(options, key=lambda o: (int(o["produced_ms"]), str(o["name"])))


def _exit_choice(root: Path, now_ms: int) -> Optional[Dict[str, Any]]:
    """B128's frozen adaptive exit while it may still be judged. None when there is none."""
    models = root / "models"
    path = models / "adaptive_exit.json"
    if not path.is_file():
        return None
    fz = evidence.frozen_of(models, path)
    if not fz or not fz.get("freeze_time") or not fz.get("code_hash"):
        return None
    if evidence.set_aside(root / "logs" / "training", models, fz["code_hash"], now_ms):
        return None
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(policy, dict):
        return None
    return {"name": "adaptive exit", "freeze_ms": int(fz["freeze_time"]), "policy": policy,
            "hash": fz["code_hash"]}


def _described(choice: Optional[Dict[str, Any]], missing: str, why: Optional[str] = None) -> Dict[str, Any]:
    if choice is None:
        return {"missing": missing, "why": why}
    return {"name": choice.get("name"), "kind": choice.get("kind"), "freeze_ms": choice.get("freeze_ms"),
            "hash": choice.get("hash"), "why": why}


class _Unreadable(ValueError):
    def __init__(self, stage, sources, error):
        super().__init__(f"{stage}: {type(error).__name__}: {error}")
        self.stage, self.sources = stage, sources


def _source(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    info = path.stat()
    return {"name": path.name, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def _damage(path: Optional[Path]) -> Optional[str]:
    """Consult B310's existing damage receipt only for the exact bytes it describes."""
    if path is None:
        return None
    import train_all_strategies as ta

    try:
        known = json.loads(path.with_name(ta.DAMAGE_FILE).read_text(encoding="utf-8"))
        row, info = known.get(path.name), path.stat()
        if isinstance(row, dict) and (row.get("size"), row.get("mtime")) == (info.st_size, info.st_mtime):
            return row.get("problem")
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _selector_mask(root: Path, table: Path, keys, choice):
    import numpy as np
    import strategy_selector as ss
    import train_all_strategies as ta

    plan = ss.setup(root, table)
    if plan is None:
        raise ValueError("the strategy selector has no published outcome window")
    train, spans, _rule, _champion, limit, _source_name = plan
    chosen = choice["policy"]
    current = ss.current_table(root, spans)
    sources = {"replay": _source(table), "published_current": _source(current), "selector": choice["hash"]}
    try:
        if problem := _damage(table) or _damage(current):
            raise ValueError(problem)
        data = ss.load(root, table, spans)
        if problem := _damage(table) or _damage(current):
            raise ValueError(problem)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        raise _Unreadable("selector inputs", sources, error) from error
    keep = data["complete"]
    picked = ss.policy_picks(train, data, keep, chosen, int(chosen.get("limit") or limit), {})
    if picked is None:
        raise ValueError("the selector's exact frozen exit is unavailable or coupled to the entry")
    rows, _exits = picked
    names = data["coin_names"]

    def key(i):
        return names[int(data["coin"][i])], ta.STRATEGIES[int(data["strat"][i])], int(data["ts"][i])

    taken = {key(i) for i in rows}
    covered = {key(i) for i in np.flatnonzero(keep)}
    return (np.fromiter((k in taken for k in keys), dtype=bool, count=len(keys)),
            np.fromiter((k in covered for k in keys), dtype=bool, count=len(keys)))


def _books(root: Path, names: List[str], want: set, start: int, through: int) -> Dict[str, Dict[tuple, tuple]]:
    books = {name: {} for name in names}
    month = time.strftime("%Y-%m", time.gmtime(start / 1000))
    for sym, name, strategy, ms, _fixed, sim, reason, _mfe, _mae, hold in ot.rows(
            root, names, spans=[(holdout._ms(month), through + 1)]):
        key = (sym, strategy, int(ms))
        if key not in want or name not in books:
            continue
        if key in books[name]:
            raise ValueError("duplicate outcome for the same opportunity and exit")
        books[name][key] = ((float(sim), float(hold)) if reason not in ot.UNFINISHED
                            and _finite(sim) and _finite(hold) and hold >= 0 else None)
    return books


def _waiting(got, why, dependency, *, failed=False):
    got["why"] = why
    got["dependency"] = dependency
    got["status"] = "failed" if failed else "wait"
    got["arms"] = [{"name": name, "missing": _gap(e, x, not got["entry"].get("missing"),
                                                 not got["exit"].get("missing")) or why}
                   for name, e, x in SPECS]
    return got


def _from_table(root: Path, table: Path, entry: Optional[Dict[str, Any]], exit_choice: Optional[Dict[str, Any]],
                now_ms: int, got: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    import champion_test as ct
    import train_all_strategies as ta
    import adaptive_exit
    from bot import LIVE_MIN_SCORE

    champion = root / "models" / f"lightgbm_all_{ta.rule_of(table)}.txt"
    control = evidence.file_hash(champion)
    freezes = got["window"]["freezes"]
    if control:
        champ_freeze = max(int(ct.learned_until(str(champion)) or 0), int(champion.stat().st_mtime * 1000))
        freezes.append({"name": "champion", "freeze_ms": champ_freeze})
    start = window_start([f["freeze_ms"] for f in freezes]) if freezes else None
    end = start + FORMAL_WEEKS * evidence.WEEK_MS if start is not None else None
    got["window"].update(from_ms=start, planned_to_ms=end, formal_to_ms=None)
    got["versions"]["control"] = {"entry": control, "cut": float(LIVE_MIN_SCORE), "exit": CURRENT_EXIT,
                                  "outcome_source": ot.ENGINE}
    if problem := _damage(table):
        raise _Unreadable("round replay table", {"replay": got["versions"]["table"]}, ValueError(problem))
    if start is None or now_ms < start:
        return _waiting(got, "the embargo has not opened an untouched comparison window",
                        "Wait for the latest freeze plus the existing embargo")
    if control is None:
        return _waiting(got, "the exact champion control is unavailable", "Restore the dated champion receipt")
    if not entry and not exit_choice:
        return _waiting(got, "no frozen entry or exit candidate is available", "Publish a frozen candidate")

    players = [str(champion)] + ([str(entry["path"])] if entry and entry["kind"] == "challenger" else [])
    sources = {"replay": got["versions"]["table"]}
    try:
        model_cols = ct.inputs_for(players)
        extra = [c for c in ("side", "btc_30d_pct", "btc_wild") if c not in model_cols]
        data = ta.read(table, (*model_cols, *extra), target=None)
        if data.get("damaged_members") or data.get("problem"):
            raise ValueError(data.get("problem") or "the replay reader omitted damaged gzip members")
        X, _net, ts, strat = ta.arrays(data)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        raise _Unreadable("round replay table", sources, error) from error
    got["seen"] = len(ts)
    asof = min(now_ms, int(ts.max())) if len(ts) else None
    got["observed_through_ms"] = asof
    eligible_idx = np.flatnonzero(untouched_mask(ts, start) & (ts < end) & (ts <= now_ms))
    eligible = len(eligible_idx)
    coverage = got["coverage"] = {"eligible": eligible, "matched": 0, "missing": 0, "immature": 0}
    if not eligible:
        return _waiting(got, "no decisions in the eligible window", "Wait for the first eligible replay and outcome receipts")
    names = list(data["coin_names"])
    coin_ix = np.frombuffer(data["coin"], dtype=np.uint16)
    keys = [(names[int(coin_ix[i])], ta.STRATEGIES[int(strat[i])], int(ts[i]))
            if 0 <= int(strat[i]) < len(ta.STRATEGIES) else None for i in eligible_idx]
    wanted = {k for k in keys if k is not None}
    if len(wanted) != sum(k is not None for k in keys):
        return _waiting(got, "duplicate opportunity identities in the replay table", "Publish a unique replay table", failed=True)

    col = {name: i for i, name in enumerate((*model_cols, *extra))}
    score = X[eligible_idx, col["raw_score"]] if "raw_score" in col else np.full(eligible, np.nan)
    candidate_x = X[eligible_idx, :len(model_cols)]
    candidate_strat = strat[eligible_idx]
    entry_covered = np.ones(eligible, dtype=bool)
    new_mask = np.zeros(eligible, dtype=bool)
    try:
        current = (score >= float(LIVE_MIN_SCORE)) & ct.picks(str(champion), candidate_x, candidate_strat)
        if entry and entry["kind"] == "challenger":
            path = Path(entry["path"])
            keep = np.zeros(len(ts), dtype=bool)
            keep[eligible_idx] = True
            if path.suffix.lower() == ".npy":
                from tools import boosters

                meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                if meta.get("table") != table.name or not boosters.answers_ok(meta, path):
                    raise ValueError("the challenger predictions do not match this table and version")
            new_mask = ct.picks(str(path), candidate_x, candidate_strat, keep)
        elif entry:
            new_mask, entry_covered = _selector_mask(root, table, keys, entry)
    except _Unreadable:
        raise
    except (OSError, EOFError, ValueError, KeyError, zlib.error) as error:
        raise _Unreadable("entry evaluation", {**sources, "entry": got["entry"], "control": control}, error) from error

    policy = (exit_choice or {}).get("policy") or {}
    variants = [CURRENT_EXIT]
    if exit_choice:
        variants += sorted((set((policy.get("cells") or {}).values()) | {"auto_bodem"}) - {CURRENT_EXIT})
    try:
        books = _books(root, variants, wanted, start, min(asof, end - 1))
    except (OSError, EOFError, ValueError, zlib.error) as error:
        raise _Unreadable("outcome cohort", {"outcome_receipt": got["versions"]["outcomes"], "variants": variants}, error) from error

    rows = []
    for j, (i, key) in enumerate(zip(eligible_idx, keys)):
        if key is None or not np.isfinite(score[j]) or not entry_covered[j]:
            coverage["missing"] += 1
            continue
        decision = key[2]
        baseline = books[CURRENT_EXIT].get(key)
        changed = None
        if exit_choice:
            trend = float(X[i, col["btc_30d_pct"]] * X[i, col["side"]])
            wild = float(X[i, col["btc_wild"]])
            variant = adaptive_exit.choose(policy, key[1], adaptive_exit.situation(trend, wild), adaptive_exit.group(key[0]))
            changed = books.get(variant, {}).get(key)
        outcomes = [baseline, changed] if exit_choice else [baseline]
        if any(outcome is None for outcome in outcomes):
            coverage["immature" if decision + ta.GAP > asof else "missing"] += 1
            continue
        latest_end = decision + round(max(hold for _, hold in outcomes) * 60_000)
        if latest_end > asof:
            coverage["immature"] += 1
            continue
        rows.append((decision, int(strat[i]), int(coin_ix[i]), baseline[1], baseline[0], bool(current[j]),
                     bool(new_mask[j]), changed[1] if changed else None, changed[0] if changed else None))
    coverage["matched"] = len(rows)
    if not rows:
        return _waiting(got, "no mature, completely matched opportunities", "Publish matched entry and settled exit outcomes")
    calibration = got["versions"]["cost"]
    cost_path = ot.fs.where(root / "logs" / "training")
    if _source(table) != got["versions"]["table"] or evidence.file_hash(cost_path) != (calibration or {}).get("hash"):
        return _waiting(got, "a pinned input changed during evaluation", "Read one stable replay and cost generation", failed=True)
    cost_cutoff = bool(calibration and calibration["mtime_ns"] // 1_000_000 < start)
    formal = asof >= end + ta.GAP and not coverage["missing"] and not coverage["immature"] and cost_cutoff
    got["window"]["formal_to_ms"] = end if formal else None
    pins = got["versions"]
    # Reuse the published outcome and calibration identities in the receipt. The formal look
    # ID pins both policies and the fixed comparison window, so new rows never create a new trial.
    trial_pins = [pins["control"], got["entry"], got["exit"], start, end, COST,
                  calibration["hash"] if cost_cutoff else None]
    hashes = {name: hashlib.sha256(json.dumps([trial_pins, name], sort_keys=True).encode()).hexdigest()
              for name, _, _ in SPECS[1:]}
    ms, strategies, coins, hc, nc, take, new_take, hn, nn = zip(*rows)
    judged = judge(ms, strategies, coins, hc, nc, take, start_ms=start, train=root / "logs" / "training",
                   has_new_entry=entry is not None, has_new_exit=exit_choice is not None,
                   new_entry=new_take, hold_new=hn, net_new=nn, entry_name=(entry or {}).get("name") or "",
                   exit_name=(exit_choice or {}).get("name") or "",
                   current_entry_name=f"Live chain: entry cut {float(LIVE_MIN_SCORE):.2f} and the champion veto",
                   code_hashes=hashes, end_ms=end if formal else None)
    got.update({k: v for k, v in judged.items() if k not in ("window", "text")})
    for comparison in got["comparisons"]:
        comparison["trial_id"] = hashes[comparison["arm"]]
    got.update(status="recorded" if formal else "wait",
               reason=None if formal else "no calibration fixed before the observation window" if not cost_cutoff else
               "the exact formal window or its matched coverage is incomplete",
               dependency=None if formal else "Provide the pre-window calibration receipt" if not cost_cutoff else
               "Wait for complete mature outcomes over the fixed formal window")
    return got


def _write(root: Path, got: Dict[str, Any]) -> None:
    out = root / "logs" / "training"
    out.mkdir(parents=True, exist_ok=True)
    body = {k: v for k, v in got.items() if k != "text"}
    atomic_write(out / "factorial.json", json.dumps(body, indent=1, sort_keys=True))
    atomic_write(out / "factorial.txt", got.get("text") or report(got))


def run(root: Path, now_ms: Optional[int] = None) -> Dict[str, Any]:
    root = Path(root)
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    train = root / "logs" / "training"
    entry, exit_choice, table = _entry_choice(root, now), _exit_choice(root, now), ot.main_table(train)
    freezes = [{"name": choice["name"], "freeze_ms": int(choice["freeze_ms"])}
               for choice in (entry, exit_choice) if choice and choice.get("freeze_ms")]
    window = {"rule": WINDOW_RULE, "freezes": freezes,
              "from_ms": window_start([f["freeze_ms"] for f in freezes]) if freezes else None}
    got = {"made": time.strftime("%Y-%m-%d %H:%M", time.localtime(now / 1000)), "opportunities": 0,
           "cost": COST, "window": window, "entry": _described(entry, NO_ENTRY),
           "exit": _described(exit_choice, NO_EXIT), "arms": [], "comparisons": [], "verdict": NO_WINNER,
           "versions": {"table": None, "outcomes": evidence.file_hash(train / ot.STATUS), "cost": None}}
    try:
        cost_path = ot.fs.where(train)
        if cost_hash := evidence.file_hash(cost_path):
            got["versions"]["cost"] = {**_source(cost_path), "hash": cost_hash}
        if table is None:
            _waiting(got, "no replay table yet", "Publish the frozen round replay table")
        else:
            got["versions"]["table"] = _source(table)
            _from_table(root, table, entry, exit_choice, now, got)
    except _Unreadable as error:
        got["unreadable"] = {"stage": error.stage, "sources": error.sources}
        _waiting(got, str(error), "Rebuild and verify the named inputs in a future authorized round", failed=True)
    except (OSError, EOFError, ValueError, zlib.error) as error:
        _waiting(got, f"{type(error).__name__}: {error}", "Verify the pinned replay and comparison inputs", failed=True)
    got["trial_counts"] = {"screened": None, "assessed": len(got["comparisons"]) if got["status"] == "recorded" else 0,
                           "failed": 1 if got["status"] == "failed" else 0, "discarded": None}
    observed = got.get("observed_through_ms")
    got["audit"] = {"schema": 1, "id": "factorial", "title": "Entry and exit comparison",
                    "source_s": observed / 1000 if observed is not None else None,
                    "source_kind": "training_replay", "status": got["status"],
                    "reason": got.get("why") or got.get("reason"), "owner": "Training",
                    "dependency": got.get("dependency"), "pins": got["versions"],
                    "facts": {"matched_opportunities": {"value": got["opportunities"], "unit": "opportunities"},
                              "eligible_from": {"value": window["from_ms"], "unit": "utc_ms"},
                              "observed_through": {"value": got.get("observed_through_ms"), "unit": "utc_ms"}}}
    got["text"] = report(got)
    _write(root, got)
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Four entry/exit arms on untouched later periods (B242c). A report only.")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    got = run(Path(a.root))
    print(got["text"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
