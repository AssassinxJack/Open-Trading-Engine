"""Demo's real results back beside Training's.

    .venv\\Scripts\\python.exe tools\\demo_feedback.py [--report <round report>]
        writes logs\\training\\demo_feedback.json and demo_feedback.txt (the automatic round runs it before the ledger)

Every Demo account's closed trades (logs/paper_lab/trades.jsonl and experiment_trades.jsonl: net after fees and the
funding Demo settled, in bps of each trade's own size) beside Training's replay of the same strategy with the same exit
(tools/outcomes.py's store: net after the simulated costs) on the same period and Demo's own coins:
  - same period: Demo's trades and Training's signals from the account's first Demo trade up to the newest decision
    Training has replayed (the replay runs some days behind), each side's mean per trade, the gap and both counts;
  - matched: each Demo trade paired with Training's signal of the same coin and strategy within JOIN_MS of its decision
    minute, the gap per pair (Demo minus Training), its mean and median, and U28's 7-day verdict (live_mirror.verdict).
A large matched gap, or Demo trades that Training never sees, is flagged "parity bug to investigate". A Demo exit with
no replay twin (its own exits, Cow, grid, mirror, switch, adaptive, opposite) is listed with Demo's result only, and why.
Limit-entry and spot accounts fill differently by design: shown, never flagged.
every account per 7-day block from its first Demo trade: Demo's closed trades and,
where the period is shared, Training's signals of the same days beside them; Demo's Cow accounts get their replay twin
(B313's outcome-table variants). A part that fails is a problem line; the file is still written.
Demo trades Training's whole coin list, so every account also gets the same numbers on Live's coins alone
(board.json live_coins), Demo and Training side by side.
The legacy comparison report is independent of the completed-round paper evidence returned by round_evidence.
No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from engine.demo import compass_journal
from log_io import read_jsonl
from state import atomic_write  # noqa: E402


def round_evidence(root: Path, cutoff_ms: int, *, holdout_windows=()) -> dict:
    from engine.learning import round_feedback

    return round_feedback.read(root, cutoff_ms, holdout_windows=holdout_windows)

# Demo's exit words (paper_lab.board) -> the replay exit of that candle size (paper_lab.ATR_RULES); exact words only
EXITS = {"1 hour": "atr_1u", "15 min": "atr_15m", "5 min": "atr_5m"}
JOIN_MS = 120_000   # a Demo decision (its 1m candle's close, else its decision time) to Training's within 2 minutes
MIN_PAIRS = 20      # matched trades before a gap may be flagged (as few as a week of a busy account)
LARGE_BPS = 14.0    # a median gap this big (one round trip of the replay's fixed costs) is a parity bug to look at
MIN_COVER = 0.5     # under this share of Demo trades with a Training twin: Training misses what Demo trades
UNFINISHED = ("open_at_end", "no_data")   # outcomes.UNFINISHED: no result yet
WEEK_MS = 7 * 86_400_000   # the block Demo is judged on


def _lines(path: Path) -> Iterable[Dict[str, Any]]:
    try:
        yield from read_jsonl(path)
    except OSError:
        return


def demo_trades(lab: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Per account its closed Demo trades: {coin, strategy, at (decision ms), closed_ms, bps, model}."""
    from fill_sim import base
    out: Dict[str, List[Dict[str, Any]]] = {}
    for name in ("trades.jsonl", "experiment_trades.jsonl"):
        rows = compass_journal.read_trades(lab) if name == "experiment_trades.jsonl" else _lines(Path(lab) / name)
        for t in rows:
            notional, net = t.get("notional"), t.get("net_after_funding", t.get("net"))
            coin = t.get("coin") or t.get("inst")
            if not (t.get("account") and coin and net is not None and notional and t.get("closed_ms")):
                continue
            x = t.get("inputs") if isinstance(t.get("inputs"), dict) else {}
            at = int(x["candle_ms"]) + 60_000 if x.get("candle_ms") else int(
                x.get("decision_ms") or t.get("decision_ms") or t.get("opened_ms") or 0)
            amounts = {name: float(t[name]) / abs(float(notional)) * 1e4 for name in ("fees", "funding")
                       if type(t.get(name)) in (int, float) and math.isfinite(t[name])}
            out.setdefault(str(t["account"]), []).append(
                {"coin": base(coin), "strategy": t.get("strategy") or x.get("strategy"), "at": at,
                 "closed_ms": int(t["closed_ms"]), "bps": float(net) / abs(float(notional)) * 1e4,
                 "decision_ms": t.get("decision_ms"), "experiment_id": t.get("experiment_id"),
                 "policy_hash": t.get("policy_hash"), "signal_id": t.get("signal_id"), "inst": t.get("inst"),
                 "exit": t.get("exit_variant"), "paper_cost_bps": amounts})
    return out


def _decision_feedback(lab: Path, trades: List[Dict[str, Any]], now_ms: int) -> Dict[str, Any]:
    """Join one account's B190 decision observations to its exact, already closed outcomes."""
    versions = {v for t in trades if isinstance(v := t.get("experiment_id"), str)}
    receipt = {"matched_decisions": 0, "missing_or_ambiguous_decisions": len(trades), "latest": None,
               "forecast": {"status": "wait", "matched": 0, "latest": None,
                            "dependency": "A decision-time forecast cache identity and issuance receipt"}}
    if len(versions) != 1 or not re.fullmatch(r"[a-f0-9]{20}", str(version := next(iter(versions)))):
        return receipt
    path = lab / "decisions" / f"{version}.jsonl"
    try:
        # A long or rotating receipt can be incomplete. Never imply full historical coverage from a tail.
        with path.open("rb") as file:
            end = file.seek(0, 2)
            offset = max(0, end - 256 * 1024)
            file.seek(offset)
            raw = file.read(end - offset)
        if offset:
            raw = raw.partition(b"\n")[2]
    except OSError:
        return receipt
    wanted = {t["signal_id"] for t in trades if isinstance(t.get("signal_id"), str)}
    rows = {}
    for line in raw.split(b"\n")[:-1]:
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(row, dict) and isinstance(sid := row.get("signal_id"), str) and sid in wanted:
            rows[sid] = row if sid not in rows else None
    trade_ids = {}
    for trade in trades:
        if isinstance(sid := trade.get("signal_id"), str):
            trade_ids[sid] = trade_ids.get(sid, 0) + 1
    matches = []
    for t in trades:
        sid = t.get("signal_id")
        row = rows.get(sid) if isinstance(sid, str) and trade_ids[sid] == 1 else None
        if not row or row.get("status") != "RECORDED" or row.get("action") != "trade":
            continue
        bind = row.get("binding")
        times = (row.get("availability_ms"), row.get("decision_ms"), row.get("observed_ms"), t["closed_ms"], now_ms)
        if (not isinstance(bind, dict) or bind.get("id") != version or not t.get("policy_hash")
                or bind.get("policy_hash") != t["policy_hash"] or not isinstance(row.get("inputs_hash"), str)
                or not t["inst"] or row.get("inst_id") != t["inst"] or row.get("strategy") != t["strategy"]
                or not t["exit"] or row.get("exit") != t["exit"] or row.get("decision_ms") != t["decision_ms"]
                or not all(type(v) is int for v in times) or not all(a <= b for a, b in zip(times, times[1:]))):
            continue
        observed = {"signal_id": sid, "version": version, "policy_hash": t["policy_hash"],
                    "decision_ms": times[1], "closed_ms": times[3], "decision_latency_ms": times[2] - times[1],
                    "inputs_hash": row["inputs_hash"], "exit": t["exit"], "net_bps": t["bps"],
                    "paper_cost_bps": t["paper_cost_bps"]}
        forecast = row.get("forecast_observation")
        if isinstance(forecast, dict):
            digest, issued, target = (forecast.get(k) for k in ("cache_sha256", "issued_ms", "target_ms"))
            if (isinstance(digest, str) and re.fullmatch(r"[a-f0-9]{64}", digest)
                    and type(issued) is int and type(target) is int and 0 < issued <= times[0] <= times[1] < target):
                observed["forecast"] = {"cache_sha256": digest, "issued_ms": issued, "target_ms": target,
                                        "age_ms": times[1] - issued}
        matches.append(observed)
    if offset:
        return {**receipt, "tail_limited": True, "observed_tail_matches": len(matches)}
    full = [m for m in matches if m.get("forecast") and {"fees", "funding"} <= m["paper_cost_bps"].keys()]
    forecast = {**receipt["forecast"], "matched": len(full), "latest": max(full, key=lambda x: x["closed_ms"], default=None)}
    if full:
        forecast.update(status="recorded", dependency=None)
    return {**receipt, "matched_decisions": len(matches), "missing_or_ambiguous_decisions": len(trades) - len(matches),
            "latest": max(matches, key=lambda x: x["closed_ms"], default=None), "tail_limited": False, "forecast": forecast}


def training(root: Path, want: set, since_ms: int) -> Dict[tuple, List[tuple]]:
    """Training's replayed signals per (exit, strategy, coin): sorted (decision_ms, net after simulated costs, bps)."""
    import outcomes
    import binance_candles as bc
    from fill_sim import base
    month = bc.month_ms(time.strftime("%Y-%m", time.gmtime(since_ms / 1000)))
    got: Dict[tuple, List[tuple]] = {}
    exits, strategies = {e for e, _s in want}, {s for _e, s in want}
    for coin, exit_, strategy, ms, _fixed, sim, reason, *_ in outcomes.rows(root, exits, strategies, [(month, 1 << 62)]):
        if sim is None or reason in UNFINISHED or (exit_, strategy) not in want:
            continue
        got.setdefault((exit_, strategy, base(coin)), []).append((int(ms), float(sim)))
    for v in got.values():
        v.sort()
    return got


def _mean(v: List[float]) -> Optional[float]:
    return round(statistics.mean(v), 2) if v else None


def weeks(demo: List[Dict[str, Any]], sig: Optional[List[tuple]]) -> List[Dict[str, Any]]:
    """Per 7-day block from the account's first Demo trade (decision times, as the pairing): Demo's closed trades
    and, with sig (a shared period), Training's signals of the same days."""
    if not demo:
        return []
    start, got = min(t["at"] for t in demo), {}
    for t in demo:
        got.setdefault((t["at"] - start) // WEEK_MS, ([], []))[0].append(t["bps"])
    for _c, ms, b in sig or []:
        if ms >= start:
            got.setdefault((ms - start) // WEEK_MS, ([], []))[1].append(b)
    out = []
    for k, (d, t) in sorted(got.items()):
        w = {"from_ms": start + k * WEEK_MS, "demo_trades": len(d), "demo_mean_bps": _mean(d)}
        if sig is not None:
            w.update(train_trades=len(t), train_mean_bps=_mean(t),
                     gap_bps=round(_mean(d) - _mean(t), 2) if d and t else None)
        out.append(w)
    return out


def on_live(row: Dict[str, Any], demo: List[Dict[str, Any]], sig: List[tuple], live: List[str]) -> Dict[str, Any]:
    """The same account on Live's coins alone (Demo trades Training's whole coin list); Training's side only when
    a period is shared (sig not None)."""
    d = [t["bps"] for t in demo if t["coin"] in live]
    out = {"coins": live, "demo_trades": len(d), "demo_mean_bps": _mean(d)}
    if sig is not None:
        t = [b for c, _ms, b in sig if c in live]
        out.update(train_trades=len(t), train_mean_bps=_mean(t),
                   gap_bps=round(_mean(d) - _mean(t), 2) if d and t else None)
    return {**row, "live_coins": out}


def compare(account: Dict[str, Any], mine: List[Dict[str, Any]], train: Dict[tuple, List[tuple]],
            coins: List[str], live: Optional[List[str]] = None) -> Dict[str, Any]:
    """One account: Demo beside Training on the same period, matched pairs, the gap and the flag; with live the
    same on Live's coins alone."""
    from live_mirror import verdict
    name, strategy, exit_words = str(account.get("name")), account.get("strategy"), str(account.get("exit") or "")
    demo_all = [t["bps"] for t in mine]
    row = {"account": name, "strategy": strategy, "model": account.get("model_label") or "no model", "exit": exit_words,
           "demo_trades": len(mine), "demo_mean_bps": _mean(demo_all),
           "replay_exit": account.get("replay_exit") or EXITS.get(exit_words), "flag": None, "weeks": weeks(mine, None)}
    if row["replay_exit"] is None:
        row = {**row, "note": f"no Training twin for the exit \"{exit_words}\": Demo's result only"}
        return on_live(row, mine, None, live) if live else row
    own = [k for k in train if k[0] == row["replay_exit"] and k[1] == strategy]
    end = max((train[k][-1][0] for k in own), default=None)   # the newest decision Training has replayed
    start = min((t["at"] for t in mine), default=None)
    if end is None or start is None or end < start:
        row = {**row, "note": "no shared period yet: Training's replay has not reached Demo's first trade"}
        return on_live(row, mine, None, live) if live else row
    demo = [t for t in mine if t["at"] <= end]
    sig = [(c, ms, bps) for c in set(coins or [t["coin"] for t in mine])
           for ms, bps in train.get((row["replay_exit"], strategy, c), []) if start <= ms <= end]
    pairs, taken = [], set()
    for t in sorted(demo, key=lambda t: t["at"]):
        near = [(abs(ms - t["at"]), ms, bps) for ms, bps in train.get((row["replay_exit"], strategy, t["coin"]), [])
                if abs(ms - t["at"]) <= JOIN_MS and (t["coin"], ms) not in taken]
        if near:
            _d, ms, bps = min(near)
            taken.add((t["coin"], ms))
            pairs.append({"opened_ms": t["at"], "gap_bps": round(t["bps"] - bps, 2)})
    gaps = [p["gap_bps"] for p in pairs]
    d_mean, t_mean = _mean([t["bps"] for t in demo]), _mean([b for _c, _m, b in sig])
    row.update(period_from_ms=start, period_to_ms=end, same_demo_trades=len(demo), same_demo_mean_bps=d_mean,
               train_trades=len(sig), train_mean_bps=t_mean,
               gap_bps=round(d_mean - t_mean, 2) if d_mean is not None and t_mean is not None else None,
               matched=len(pairs), cover=round(len(pairs) / len(demo), 3) if demo else None,
               matched_gap_mean_bps=_mean(gaps), matched_gap_median_bps=round(statistics.median(gaps), 2) if gaps else None,
               verdict=verdict(pairs), weeks=weeks(demo, sig))
    if "limit" in name or account.get("market") == "spot":
        row["note"] = "limit entries or spot fill differently by design: shown, not flagged"
    elif len(demo) >= MIN_PAIRS and row["cover"] < MIN_COVER:
        row["flag"] = (f"parity bug to investigate: only {len(pairs)} of {len(demo)} Demo trades have a Training twin")
    elif len(pairs) >= MIN_PAIRS and (abs(row["matched_gap_median_bps"]) >= LARGE_BPS
                                      or row["verdict"]["label"].startswith("credible")):
        row["flag"] = (f"parity bug to investigate: Demo minus Training {row['matched_gap_median_bps']:+.1f} bps a trade "
                       f"(median of {len(pairs)} matched trades)")
    return on_live(row, demo, sig, live) if live else row


def build(root: Path) -> Dict[str, Any]:
    root = Path(root)
    lab = root / "logs" / "paper_lab"
    try:
        board = json.loads((lab / "board.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        board = {}
    from dashboard_data import account_model_label   # the words the Demo page uses
    from fill_sim import base
    trades, accounts = demo_trades(lab), [a for a in board.get("accounts") or [] if isinstance(a, dict)]
    for a in accounts:
        a["model_label"] = account_model_label(a)
    seen = {str(a.get("name")) for a in accounts}
    accounts += [{"name": n, "strategy": (t[0].get("strategy") if t else None), "exit": "unknown (no longer on the board)",
                  "model_label": "unknown"} for n, t in sorted(trades.items()) if n not in seen]
    problems = []
    try:   # Demo's Cow accounts have a replay twin since B313 (the 1-hour exit with Demo's lock and giveback)
        import demo_exits
        import paper_lab
        cow = {a["name"]: demo_exits.exit_of(a)[0] for a in paper_lab.new_accounts() if a.get("milk") and not a.get("twin_of")}
    except Exception as e:   # noqa: BLE001  the other accounts still compare
        cow = {}
        problems.append(f"Demo's Cow accounts could not be matched to Training's variants: {type(e).__name__}: {e}")
    for a in accounts:
        if cow.get(str(a.get("name"))):
            a["replay_exit"] = cow[str(a.get("name"))]
    want = {(a.get("replay_exit") or EXITS[str(a.get("exit"))], a.get("strategy")) for a in accounts
            if a.get("replay_exit") or str(a.get("exit")) in EXITS}
    since = min((t["at"] for n in trades for t in trades[n]), default=None)
    try:
        train = training(root, want, since) if want and since else {}
    except Exception as e:   # noqa: BLE001  Demo's own numbers still go in the file
        train = {}
        problems.append(f"Training's replay could not be read: {type(e).__name__}: {e}")
    coins = [base(c) for c in board.get("coins") or []]
    live = sorted(base(c) for c in board.get("live_coins") or [])   # Live's coins, beside Demo's whole list
    rows = [compare(a, trades.get(str(a.get("name")), []), train, coins, live) for a in accounts
            if trades.get(str(a.get("name")))]
    now_ms = int(time.time() * 1000)
    for row in rows:
        row["match_kind"] = "approximate_coin_strategy_and_time"
        row["decision_feedback"] = _decision_feedback(lab, trades[row["account"]], now_ms)
        row["training_unmatched"] = row["train_trades"] - row["matched"] if "matched" in row else None
        row["demo_unmatched"] = row["same_demo_trades"] - row["matched"] if "matched" in row else None
    exact = sum(r["decision_feedback"]["matched_decisions"] for r in rows)
    forecast_count = sum(r["decision_feedback"]["forecast"]["matched"] for r in rows)
    forecast = max((r["decision_feedback"]["forecast"]["latest"] for r in rows if r["decision_feedback"]["forecast"]["latest"]),
                   key=lambda x: x["closed_ms"], default=None)
    latest = forecast or max((r["decision_feedback"]["latest"] for r in rows if r["decision_feedback"]["latest"]),
                             key=lambda x: x["closed_ms"], default=None)
    pins = {k: latest[k] for k in ("version", "policy_hash", "signal_id", "inputs_hash")} if latest else {}
    if forecast:
        pins["forecast_cache"] = forecast["forecast"]["cache_sha256"]
    audit = {"schema": 1, "id": "demo_feedback", "title": "Signal and outcome feedback",
             "source_s": latest["closed_ms"] / 1000 if latest else None, "source_kind": "forward_demo",
             "status": "recorded" if forecast_count else "wait",
             "reason": ("Recorded exact Demo decisions with a forecast cache pin and their own costed closes." if forecast_count else
                        "A matching forecast cache observation and costed close have not been recorded together."),
             "owner": "Training", "dependency": (None if forecast_count else
                                                 "Wait for forecast issuance and close receipts on the same Demo signal"),
             "pins": pins,
             "facts": {"exact_demo_closes": {"value": exact, "unit": "trades"},
                       "matched_forecast_closes": {"value": forecast_count, "unit": "trades"}}}
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "join_ms": JOIN_MS, "min_pairs": MIN_PAIRS, "large_bps": LARGE_BPS,
            "accounts": rows, "flagged": [r["account"] for r in rows if r.get("flag")], "problems": problems, "audit": audit}


def _b(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:+.1f}"


def text(got: Dict[str, Any]) -> str:
    day = lambda ms: time.strftime("%d-%m", time.gmtime(ms / 1000))  # noqa: E731
    lines = ["", "DEMO RESULTS BESIDE TRAINING (B286), per Demo account, in bps a trade after costs",
             "Same period: Demo's trades and Training's replayed signals of the same strategy and exit on Demo's coins, "
             "from the account's first Demo trade to the newest decision Training has replayed.",
             f"Matched: a Demo trade and Training's signal of the same coin within {got['join_ms'] // 60_000} minutes; "
             "gap = Demo minus Training.", ""]
    for r in got["accounts"]:
        head = f"  {r['account']} [{r['strategy']} · {r['model']} · exit {r['exit']}]"
        if r.get("period_from_ms") is None:
            lines.append(f"{head}: Demo {_b(r['demo_mean_bps'])} on {r['demo_trades']} trades; {r['note']}")
            continue
        lines.append(f"{head}, {day(r['period_from_ms'])} to {day(r['period_to_ms'])}: Demo {_b(r['same_demo_mean_bps'])} "
                     f"on {r['same_demo_trades']} trades, Training {_b(r['train_mean_bps'])} on {r['train_trades']}, gap "
                     f"{_b(r['gap_bps'])}; matched {r['matched']}, gap median {_b(r['matched_gap_median_bps'])}, "
                     f"{r['verdict']['label']} ({r['verdict']['why']})")
        lc = r.get("live_coins")
        if lc and lc["demo_trades"]:
            lines.append(f"    Live's coins only ({', '.join(lc['coins'])}): Demo {_b(lc['demo_mean_bps'])} on "
                         f"{lc['demo_trades']} trades" + (f", Training {_b(lc['train_mean_bps'])} on {lc['train_trades']}, "
                                                          f"gap {_b(lc['gap_bps'])}" if "train_trades" in lc else ""))
        if r.get("weeks"):   # closed trades per 7-day block, Training beside them on the same days
            lines.append("    7-day blocks (Demo | Training, same days): " + "; ".join(
                f"{day(w['from_ms'])} {_b(w['demo_mean_bps'])} on {w['demo_trades']}"
                + (f" | {_b(w['train_mean_bps'])} on {w['train_trades']}" if "train_trades" in w else "")
                for w in r["weeks"]))
        if r.get("flag") or r.get("note"):
            lines.append(f"    -> {r.get('flag') or r.get('note')}")
    lines += [f"  problem: {p}" for p in got.get("problems") or []]
    lines += ["", f"Flagged: {', '.join(got['flagged']) or 'none'}. A report only: it changes no exit, threshold, size or "
              "account, and Demo trades never become training rows here.", ""]
    return "\n".join(lines)


def run(root: Path, report: str = "") -> Dict[str, Any]:
    got = build(root)
    train = Path(root) / "logs" / "training"
    train.mkdir(parents=True, exist_ok=True)
    atomic_write(train / "demo_feedback.json", json.dumps(got, indent=1))
    atomic_write(train / "demo_feedback.txt", text(got))
    if report and Path(report).is_file():   # the round report (leerronde_*.txt), as cycle.py does
        with open(report, "a", encoding="utf-8") as fh:
            fh.write(text(got))
    return got


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="B286: Demo's closed trades beside Training's replay, per account.")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--report", default="", help="append the block to this round report")
    a = ap.parse_args(argv)
    try:
        print(text(run(a.root, a.report)), flush=True)
    except Exception as e:   # noqa: BLE001  B315: a plain reason in the round's report; the round goes on (auto_train: fair)
        print(f"\nThe Demo-beside-Training report (B286) stopped: {type(e).__name__}: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
