"""The stricter paper bar : what a Demo account must show on top of bar (tools/ledger.py) before the
page calls it proven, "Ready for Live" lists it, or Live picks it by itself. Put on Live only warns with these facts: that
stays the user's own decision. It can only refuse more than the ledger does. It stands outside ledger.py because that file is part of the training fingerprint: a change
there starts a round. The ledger takes the same rule over in the next training release."""
import json
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

from engine.demo import compass_journal
from engine.learning import bootstrap

DAY_MS = 86_400_000
SHUFFLE_DAYS, SHUFFLE_PERIODS = 3, 8   # days are mixed per 3, as trades opened together win and lose together; fewer periods say nothing
TRADED_DAYS = 7   # so many different days (UTC) with an entry: one busy day is one bet
_lock, _read = threading.Lock(), {}   # {trades.jsonl: [bytes read, the last line read, {account: [(opened, closed, net)]}]}


def _keep(rows, trade):
    net = trade.get("net_after_funding")
    try:
        row = int(trade["opened_ms"]), int(trade["closed_ms"]), float(trade["net"] if net is None else net)
    except (KeyError, TypeError, ValueError):
        return
    if math.isfinite(row[2]):
        rows.setdefault(trade.get("account"), []).append(row)


def _ordinary(path):
    """The closes in trades.jsonl: read whole once, then only the lines added since (whole again when it was rewritten)."""
    with _lock:
        try:
            with open(path, "rb") as fh:
                memo = _read.setdefault(path, [0, b"", {}])
                fh.seek(memo[0] - len(memo[1]))
                if fh.read(len(memo[1])) != memo[1]:
                    memo[:] = 0, b"", {}
                    fh.seek(0)
                for line in fh:
                    if not line.endswith(b"\n"):
                        break   # still being written
                    memo[0], memo[1] = memo[0] + len(line), line
                    try:
                        trade = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(trade, dict):
                        _keep(memo[2], trade)
                return {name: list(rows) for name, rows in memo[2].items()}
        except OSError:
            _read.pop(path, None)
            return {}


@lru_cache(maxsize=2)
def _experimental(folder, marks):
    """The other closes: experiments, Compass models, and every account's closes on the loss rule."""
    rows = {}
    for trade in compass_journal.read_trades(folder):
        _keep(rows, trade)
    return rows


def _mark(path):
    try:
        st = path.stat()
        return st.st_size, st.st_mtime_ns
    except OSError:
        return None


def _judge(x, trades, now, enough, days_needed):
    """(what this account still lacks, the three facts, its days since its first closed trade), in the page's words."""
    if not trades:
        said = ["its closed trades can not be read" if x["trades"] else "no closed trade yet"]
        return said, said, 0.0
    days = max(0.0, (now - min(closed for _o, closed, _n in trades)) / DAY_MS)
    by_day = {}
    for opened, _closed, net in trades:
        by_day[opened // DAY_MS] = by_day.get(opened // DAY_MS, 0.0) + net
    # a gain the journal does not hold could belong to the best day, so the lower of the two totals counts
    rest = min(x["net"], sum(by_day.values())) - max(0.0, *by_day.values())
    said = []
    if x["trades"] < enough:
        said.append(f"{x['trades']} closed trades, needs {enough}")
    if days < days_needed:
        said.append(f"{int(days)} day{'' if int(days) == 1 else 's'} since its first closed trade, needs {days_needed}")
    if len(by_day) < TRADED_DAYS:
        said.append(f"traded on {len(by_day)} day{'' if len(by_day) == 1 else 's'}, needs {TRADED_DAYS}")
    if not rest > 0:
        said.append("not above zero without its best day")
    return said, [f"{int(days)} days since its first closed trade (needs {days_needed})", f"traded on {len(by_day)} days (needs {TRADED_DAYS})",
                  f"{'-' if rest < 0 else ''}${abs(rest):,.2f} without its best day (needs above zero)"], days


def survives(x, trades, open_nets, strict_ms, model, enough):
    """Would the profit hold on other days and with slightly other settings? Plain words for the page: it ranks and chooses nothing.
    trades: the closed ones; only those since the strict fills count. open_nets: (opened, result if closed now) of every open trade.
    model: fragility.json's champion on measured costs, when this account trades it."""
    if x["account"].get("strategy") == "grid":
        return "Not tested: a grid closes only its winners."
    trades = [t for t in trades if strict_ms and t[0] >= strict_ms]
    near = [r["mean"] / 100 for r in model["rows"] if r["n"] >= model["least"]] if model else []
    held = len(near) > 1 and model["verdict"] == "stable" and model["lost"] < bootstrap.P
    said = (f"Its model on past prices: {'yes' if held else 'no'}. {model['lost']:.0%} of the mixes ended without profit; with a slightly lower or higher "
            f"entry limit it made {min(near):+.2f}% to {max(near):+.2f}% per trade." if len(near) > 1 else "Other settings: not tested with measured costs yet.")
    periods = len({t[0] // (SHUFFLE_DAYS * DAY_MS) for t in trades})
    since = time.strftime("%d %B", time.gmtime((strict_ms or 0) / 1000)).lstrip("0")
    if len(trades) < enough or periods < SHUFFLE_PERIODS:
        return (f"Too early to say: {len(trades)} closed trades in {periods} periods of {SHUFFLE_DAYS} days since {since}; "
                f"needed are {enough} trades in {SHUFFLE_PERIODS} periods. {said}")
    if len(open_nets) != (x["account"].get("open") or 0) or not all(isinstance(n, (int, float)) and math.isfinite(n) for _o, n in open_nets):
        return f"Can not say now: an open trade has no known value. {said}"
    rows = [(t[0], t[2]) for t in trades] + open_nets
    lost = bootstrap.chance([o for o, _n in rows], [n for _o, n in rows], drawdown=False, block_days=SHUFFLE_DAYS)["p"]
    answer = "No" if lost >= bootstrap.P or near and not held else "Yes" if near else "Yes for other days"
    return (f"{answer}. Its trading days were mixed 10,000 times: {lost:.0%} of the mixes ended without profit (to pass: under 5%). "
            f"Counted: {len(trades)} trades closed since {since} and {len(open_nets)} open ones at their value now. {said}")


def numbers(root):
    """ledger.paper_numbers, with `survives` (one line, never part of the bar), `missing` (what this bar still asks), `facts` (its three measures), `days` since the first closed trade, and `ready` only
    when the ledger's bar and this one are both met."""
    from tools import ledger   # here: the ledger reads the dashboard, which reads this
    root = Path(root)
    folder = root / "logs" / "paper_lab"
    board = ledger._read(folder / "board.json")
    now = board.get("last_ms") or 0
    tested = ledger._read(root / "logs" / "training" / "fragility.json").get("champion") or {}
    held = {}
    for p in board.get("positions") or ():
        held.setdefault(p.get("exit_rule"), []).append((p.get("opened_ms") or now, p.get("net")))   # a Demo position names its account there
    db = compass_journal.DB_NAME
    plain = _ordinary(folder / "trades.jsonl")
    other = _experimental(folder, tuple(_mark(folder / n) for n in ("experiment_trades.jsonl", db, db + "-wal")))
    out = []
    for x in ledger.paper_numbers(root):
        trades = [t for t in (*plain.get(x["name"], ()), *other.get(x["name"], ())) if t[1] >= x["start"]]
        missing, facts, days = _judge(x, trades, now, ledger.ENOUGH, ledger.DAYS)
        same = tested.get("cost") == "net_sim_bps" and f"champion-{tested.get('version')} auto_bodem " in x["name"]   # this model with the exit it was tested on
        out.append({**x, "survives": survives(x, trades, held.get(x["name"], []), board.get("strict_since_ms"), tested if same else None, ledger.ENOUGH), "days": days, "missing": missing, "facts": facts, "ready": bool(x["ready"] and not missing)})
    return out


def ready(root):
    """ledger.ready (the "Ready for Live" list) without the accounts this bar still refuses."""
    from tools import ledger
    passed = {x["name"]: x for x in numbers(root) if x["ready"]}
    return [{**r, "days": round(passed[r["name"]]["days"], 1)} for r in ledger.ready(Path(root)) if r["name"] in passed]
