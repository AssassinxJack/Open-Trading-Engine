"""Live's real result per trade after costs, from logs/live/closed_trades.json (OKX Position History, kept by the bot).
Read-only: one file, no key, no network, no orders.

    .venv\\Scripts\\python.exe tools\\live_result.py           (--file <path> for another table)
    .venv\\Scripts\\python.exe tools\\live_result.py --demo    Compare trades from a copied Demo account with Live.

The measure is the average result per trade as a share of the position, not the share of winners. A position's size in
money is not in the table: it follows from the gross result and the price move (gross / move). A trade that closed at
its entry price has no move, so its size is estimated from its fee, at the fee rate of the other trades."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
ENOUGH = 300   # fewer closed trades than this prove nothing; the rule test asks the same of a rule


def sized(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every fully closed trade with its gross result, costs and net result as shares of its own position."""
    moved, flat = [], []
    for r in rows:
        if not r.get("fully_closed") or None in (r.get("entry_px"), r.get("exit_px"), r.get("gross"), r.get("net")):
            continue   # still open in part, or OKX did not give the numbers
        move = abs(r["exit_px"] / r["entry_px"] - 1)
        (moved if move and r["gross"] else flat).append((r, abs(r["gross"]) / move if move and r["gross"] else 0.0))
    rate = statistics.median(-(r.get("fees") or 0.0) / n for r, n in moved) if moved else 0.0
    out = []
    for r, n in moved + flat:
        n = n or (-(r.get("fees") or 0.0) / rate if rate > 0 else 0.0)
        if n > 0:
            out.append({"long": r.get("direction") == "long", "bot": r.get("closed_by") == "bot", "open_ms": r.get("open_ms"),
                        "close_ms": r.get("close_ms"), "size": n, "gross": r["gross"] / n, "net": r["net"] / n,
                        "cost": (r["gross"] - r["net"]) / n, "fee": -(r.get("fees") or 0.0) / n})
    return out


def _line(name: str, ts: List[Dict[str, Any]]) -> str:
    if not ts:
        return f"  {name:<24}      0"
    avg = lambda k: 100 * statistics.fmean(t[k] for t in ts)   # noqa: E731
    wins = 100 * sum(t["net"] > 0 for t in ts) / len(ts)
    return f"  {name:<24} {len(ts):>6} {wins:>6.0f}% {avg('gross'):>+12.2f}% {avg('cost'):>8.2f}% {avg('net'):>+10.2f}%"


def report(table: Dict[str, Any]) -> str:
    """The table in plain English: what an average Live trade did before costs, what it cost and what was left."""
    ts = sized(table.get("rows") or [])
    if not ts:
        return "LIVE: There are no closed trades with complete data."
    day = lambda ms: time.strftime("%d-%m-%Y", time.localtime(ms / 1000))   # noqa: E731
    total, size = sum(t["net"] * t["size"] for t in ts), sum(t["size"] for t in ts)
    wins, losses = [t["net"] for t in ts if t["net"] > 0], [t["net"] for t in ts if t["net"] <= 0]
    out = ["LIVE: CLOSED TRADE RESULTS",
           f"Source: closed_trades.json (OKX settlement records), {len(ts)} closed trades,",
           f"opened from {day(min(t['open_ms'] for t in ts))} through {day(max(t['open_ms'] for t in ts))}.",
           f"Totals: {total:+.2f} after costs across {size:.0f} in positions, or {100 * total / size:+.2f}%.",
           "",
           "Average per trade as a share of the position, weighting each trade equally:",
           f"  {'':<24} {'trades':>6} {'wins':>7} {'before costs':>13} {'costs':>9} {'after costs':>11}",
           _line("all trades", ts),
           _line("long", [t for t in ts if t["long"]]),
           _line("short", [t for t in ts if not t["long"]]),
           _line("closed by the bot", [t for t in ts if t["bot"]]),
           _line("closed manually", [t for t in ts if not t["bot"]]),
           ""]
    if wins and losses:
        out.append(f"Average winning trade: {100 * statistics.fmean(wins):+.2f}%, average losing trade: {100 * statistics.fmean(losses):+.2f}%.")
    out += [f"Average round-trip fee: {100 * statistics.fmean(t['fee'] for t in ts):.2f}% per trade.",
            "Replay assumes 0.14% costs (0.10% fees and 0.04% slippage). The Live fill prices already include slippage.",
            ""]
    if len(ts) < ENOUGH:
        out.append(f"CAUTION: {len(ts)} trades. This report requires at least {ENOUGH} to draw a conclusion.")
    out.append("This is not investment advice.")
    return "\n".join(out)


MINUTE = 60_000
SEEN = re.compile(rb'"event": "(start|ready|stopped|heartbeat|cycle|round_expired|b406_parity|signal_row|order_placed|fill_[a-z_]+)"')


def live_run(log: Path, account: str, wanted: set) -> Dict[str, Any] | None:
    """What Live's own log says of its last start that got ready: {start_ms, end_ms, coins, rounds, rows, said, orders,
    fills}. wanted: the (market, minute) pairs of Demo's trades; the other rounds are not kept."""
    run = starting = None
    on = False
    with log.open("rb") as lines:
        for line in lines:
            if not SEEN.search(line[:160]):
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue   # a line cut off by a crash
            event, at = r["event"], r["ts_ms"]
            if event == "start":
                starting, on = r, False
            elif event == "ready" and starting:
                run, on = {"start_ms": starting["ts_ms"], "end_ms": at, "coins": starting.get("coins") or [], "rounds": {},
                           "rows": {}, "said": {}, "orders": {}, "fills": {}}, True
            elif on:
                run["end_ms"] = at
                if event == "stopped":
                    on = False
                elif event == "b406_parity":
                    if r["part"] == "entry" and r["account"] == account and (r["inst_id"], r["cutoff_ms"]) in wanted:
                        run["rounds"][r["inst_id"], r["cutoff_ms"]] = r
                elif event == "signal_row":
                    run["rows"][r["ref"]] = r["outcome"]
                elif event == "order_placed":
                    run["orders"][r["signal_id"]] = r
                elif event.startswith("fill_") and r.get("signal_id") and float(r.get("acc_fill_sz") or 0) > 0:
                    run["fills"][r["signal_id"]] = r
                elif event == "round_expired":
                    run["said"][r["cutoff_ms"]] = r["message"]
                elif event == "cycle" and r.get("reason"):
                    run["said"].setdefault(at // MINUTE * MINUTE, r["reason"])
    return run


def demo_trades(root: Path, account: str) -> List[Dict[str, Any]]:
    """Every trade of the Demo account, oldest first: the closed ones and those still open (without closed_ms)."""
    books = root / "logs" / "paper_lab"
    with (books / "trades.jsonl").open("rb") as lines:
        out = [r for r in map(json.loads, filter(bytes.strip, lines)) if r.get("account") == account and r.get("opened_ms")]
    book = json.loads((books / "lab.json").read_text(encoding="utf-8"))
    out += [p for a in book["accounts"] if a["name"] == account for p in a.get("positions") or []]
    return sorted(out, key=lambda r: r["opened_ms"])


def _missed(run: Dict[str, Any], trade: Dict[str, Any], refused: Dict[str, str]) -> str:
    """Why Live did not trade this Demo trade, in the words its log has."""
    minute = trade["opened_ms"] // MINUTE * MINUTE
    said, coin = run["rounds"].get((trade["inst"], minute)), trade["inst"].split("-")[0]
    if said is None:
        return (f"{coin} was not in the coin list of this Live start" if run["coins"] and coin not in run["coins"]
                else f"Live cannot trade {coin}: {refused[coin]}" if coin in refused
                else run["said"].get(minute) or "Live's log has no decision for this coin in that minute")
    if said["reference_action"] is None:
        return "Demo's decision did not reach Live within the minute"
    if said["reference_action"] != "trade":
        return f"Demo's published decision was {said['reference_action']}"
    return run["rows"].get(said["reference_id"]) or run["said"].get(minute) or "Live's log gives no outcome"


def compare(root: Path) -> str:
    """Per Demo trade of the copied account since Live's last start: Live's own trade beside it, or why not."""
    live = root / "logs" / "live"
    account = json.loads((live / "b406_pick.json").read_text(encoding="utf-8"))["pick"]["name"]
    trades = demo_trades(root, account)
    run = live_run(live / "decisions.jsonl", account, {(t["inst"], t["opened_ms"] // MINUTE * MINUTE) for t in trades})
    if run is None:
        return "Live has not run yet: nothing to compare."
    closed = json.loads((live / "closed_trades.json").read_text(encoding="utf-8")).get("rows") or []
    try:
        listed = json.loads((live / "coins.json").read_text(encoding="utf-8"))
        refused = {x["coin"]: x["why"] for x in listed["refused"]} if listed["at_ms"] >= run["start_ms"] else {}
    except (OSError, ValueError, KeyError):
        refused = {}
    when = lambda ms: time.strftime("%d %b %H:%M", time.localtime(ms / 1000))   # noqa: E731
    pct = lambda v: "-" if v is None else f"{100 * v:+.2f}%"   # noqa: E731
    num = lambda v: "-" if v is None else f"{v:+.1f}"   # noqa: E731
    out, both, used, traded = [], [], set(), 0
    during = [t for t in trades if run["start_ms"] <= t["opened_ms"] <= run["end_ms"]]
    for t in during:
        head = f"{when(t['opened_ms']):<13}{t['inst'].split('-')[0]:<9}{t['side']:<6}"
        sid = (run["rounds"].get((t["inst"], t["opened_ms"] // MINUTE * MINUTE)) or {}).get("reference_id")
        fill = run["fills"].get(sid)
        if fill is None:
            out.append(f"{head}MISSED: {_missed(run, t, refused)}")
            continue
        used.add(sid)
        traded += 1
        sign, order = 1 if t["side"] == "long" else -1, run["orders"].get(sid)
        near = [r for r in closed if r["inst_id"] == t["inst"] and r["direction"] == t["side"]
                and abs(r["open_ms"] - fill["ts_ms"]) < MINUTE]
        row = min(near, key=lambda r: abs(r["open_ms"] - fill["ts_ms"]), default=None)
        # what Live put in: the order's own value, for the part of it that filled
        size = order["gross_value"] * fill["acc_fill_sz"] / order["sz"] if order else None
        done = bool(row and row.get("fully_closed") and size and row.get("exit_px") and row.get("net") is not None)
        x = {"entry_s": ((row["open_ms"] if row else fill["ts_ms"]) - t["opened_ms"]) / 1000,
             "entry_bps": sign * (fill["avg_px"] / t["entry"] - 1) * 1e4}
        if t.get("closed_ms"):
            x.update(demo=(t["net"] + (t.get("funding") or 0)) / t["notional"], demo_funding=(t.get("funding") or 0) / t["notional"])
        if done:
            x.update(live=row["net"] / size, live_funding=(row.get("funding") or 0) / size)
        if done and t.get("closed_ms"):
            x.update(exit_s=(row["close_ms"] - t["closed_ms"]) / 1000, exit_bps=sign * (1 - row["exit_px"] / t["exit"]) * 1e4)
            both.append(x)
        note = ("" if done else "  Live: no full close in its table") + ("" if t.get("closed_ms") else "  Demo: still open")
        out.append(head + f"{num(x['entry_s']):>8}{num(x['entry_bps']):>8}{num(x.get('exit_s')):>9}{num(x.get('exit_bps')):>8}"
                   f"{pct(x.get('demo')):>9}{pct(x.get('live')):>9}{pct(x.get('demo_funding')):>9}{pct(x.get('live_funding')):>9}{note}")
    total = [f"Demo made {len(during)} trades, Live traded {traded} of them and missed {len(during) - traded}."]
    if both:
        mean = {k: statistics.fmean(x[k] for x in both) for k in both[0]}
        total.append(f"Closed in both: {len(both)}. Average Demo {pct(mean['demo'])}, Live {pct(mean['live'])}; funding Demo "
                     f"{pct(mean['demo_funding'])}, Live {pct(mean['live_funding'])}; entry {num(mean['entry_s'])} s and "
                     f"{num(mean['entry_bps'])} bps, exit {num(mean['exit_s'])} s and {num(mean['exit_bps'])} bps.")
    if alone := len(set(run["fills"]) - used):
        total.append(f"Live also has {alone} entries without a Demo trade beside them.")
    if later := sum(t["opened_ms"] > run["end_ms"] for t in trades):
        total.append(f"After Live's last sign of life Demo made {later} more trades: Live was off.")
    return "\n".join([f"LIVE BESIDE DEMO: {account}", f"Live's last run: {when(run['start_ms'])} to {when(run['end_ms'])}.",
                      "Results and funding are shares of each one's own position, after costs. s: seconds Live was later.",
                      "bps: how much worse Live's price was (minus is better).", "",
                      f"{'opened':<13}{'coin':<9}{'side':<6}{'entry s':>8}{'bps':>8}{'exit s':>9}{'bps':>8}{'Demo':>9}{'Live':>9}"
                      f"{'fund D':>9}{'fund L':>9}", *out, "", *total])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Live's real result per trade after costs")
    p.add_argument("--file", default=str(ROOT / "logs" / "live" / "closed_trades.json"))
    p.add_argument("--demo", action="store_true", help="each trade of the copied Demo account beside Live's own")
    p.add_argument("--root", default=str(ROOT), help="the desk folder that --demo reads")
    a = p.parse_args(argv)
    if a.demo:
        try:
            print(compare(Path(a.root)))
        except (OSError, ValueError, KeyError) as e:
            print(f"Live and Demo cannot be compared ({type(e).__name__}: {e}).")
            return 1
        return 0
    try:
        table = json.loads(Path(a.file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"Cannot read {a.file} ({type(e).__name__}). The bot creates this file when Live records closed trades.")
        return 1
    print(report(table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
