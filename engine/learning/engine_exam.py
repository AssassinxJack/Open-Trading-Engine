"""The final exam of the One Engine model (B449, CRITERIA D; B450, CRITERIA-4.md and CRITERIA-5.md): locked, opened once, able to name a champion and to say there is none.

Every arm gets the same moments, costs, 1,000 dollars, sizes as Demo, 10 positions and 6 one way. One ledger decides: the dollars of trades that closed, and were
known, inside the year. Drawdown counts closed trades, as in the desk's other accounts; beside it stands the worst case with every open trade at its worst point.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
import json
import math
import time
from pathlib import Path

import numpy as np

from engine.core import exam_lock
from engine.core.state import atomic_write
from engine.learning.engine_model import BORDER, DAY_MS, EXAM_END, later
from engine.learning.manifest import digest, sha256
from engine.risk import limits

LOCK, OPENED = "LOCK.json", Path("logs/training/engine/exams.json")
PROGRESS, LATE = "exam_progress.json", "closed_after_the_year"
LEAST_TRADES, WORST_DRAWDOWN, WORSE_THAN_INCUMBENT, TIE_USD, DRAWS, SURE, BLOCK = 50, 0.20, 1.25, 1.0, 10_000, 0.95, 4   # BLOCK: weeks
WEEK_MS = 7 * DAY_MS
NOVEMBER = "2026-11"
FIRST_LABEL = "The engine was designed by people who had already seen December 2025 to November 2026, so this is no proof on unseen months."


def month_of(at_ms):
    return time.strftime("%Y-%m", time.gmtime(at_ms / 1000))


def months_of(window):
    """Every month of a window by name."""
    out, at = [], window[0]
    while at < window[1]:
        out.append(month_of(at))
        at = later(at, 1)
    return out


SEEN_BEFORE = months_of((BORDER, EXAM_END))   # already seen during design


def exams(root):
    """Every exam exposure, oldest first. Only opened rows have a lock."""
    path = Path(root) / OPENED
    return json.loads(path.read_bytes()) if path.is_file() else []


def borders(root, now_ms):
    """(first day of the exam, its end, the earlier lock that opens older months or None). The first round has the contract's year; from
    the second on it is the twelve newest whole months (CRITERIA E2)."""
    seen = [row for row in exams(root) if row.get("opened_ms") and row.get("lock")]
    if not seen:
        return BORDER, EXAM_END, None
    end = max(later(now_ms, 0), EXAM_END)
    return later(end, -12), end, str(Path(root) / "logs/training/compass" / seen[-1]["round_id"] / LOCK)


def _save_exams(root, rows):
    book = Path(root) / OPENED
    book.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(book, json.dumps(rows, indent=1))


def touched(root, folder, window, now_ms):
    """Record the rival's exposure before starting it. Resuming the same round counts once."""
    rows = exams(root)
    round_id = Path(folder).name
    mine = next((row for row in rows if row["round_id"] == round_id), None)
    if mine is None:
        rows.append({"round_id": round_id, "window": list(window), "touched_ms": now_ms})
        _save_exams(root, rows)
    elif mine["window"] != list(window):
        raise ValueError("the round already exposed another exam window")


def lock(folder, window, body):
    """Everything the exam may depend on, fixed before it. A second, different lock in the same round is refused."""
    from engine.learning.compass_round import write_once

    body = {**body, "window": list(window), "gates": {"net_above": 0, "least_trades": LEAST_TRADES, "worst_drawdown": WORST_DRAWDOWN,
            "times_incumbent": WORSE_THAN_INCUMBENT, "certainty": SURE, "tie_usd": TIE_USD}}
    write_once(Path(folder) / LOCK, {**body, "lock": digest(body)})
    return Path(folder) / LOCK


def opened(root, folder, *, policy, approved_path, now_ms):
    """The exam opens: only with its lock, only for exactly what was locked. Written down before anything of the exam months is read, and again at
    every resume. Returns the months of this exam that somebody looked at before: another round of this build, or one before it."""
    saved = exam_lock.read(Path(folder) / LOCK)
    if saved["model_version"] != policy["model_version"] or saved["approved_sha256"] != sha256(approved_path):
        raise RuntimeError("the exam stays closed: the model or the approved list is not the locked one")
    rows = exams(root)
    mine = next((row for row in rows if row["round_id"] == saved["round_id"]), None)
    if mine is None:
        mine = {"round_id": saved["round_id"], "window": saved["window"]}
        rows.append(mine)
    if mine["window"] != saved["window"] or mine.get("lock", saved["lock"]) != saved["lock"]:
        raise RuntimeError("the exam stays closed: the round already recorded another exam")
    mine["lock"] = saved["lock"]
    mine.setdefault("opened_ms", []).append(now_ms)
    _save_exams(root, rows)
    before = {*SEEN_BEFORE, *(month for row in rows if row is not mine for month in months_of(row["window"]))}
    return [month for month in months_of(saved["window"]) if month in before]


def label_of(root, folder):
    """The first line of the report: what was seen before, how often, and which try this is."""
    rows = exams(root)
    mine = next(i for i, row in enumerate(rows) if row["round_id"] == Path(folder).name)
    window, before = rows[mine]["window"], [months_of(row["window"]) for row in rows[:mine]]
    stood = {month: sum(month in some for some in before) for month in months_of(window)}
    counts = [f"{month} {times} on record" for month, times in stood.items()]
    attempt = 1 + sum(any(month in stood for month in some) for some in before)
    return (f"{FIRST_LABEL} Prior exposures by month: " + ", ".join(counts)
            + f". This is try {attempt} on record across these months. Unseen proof requires a lock before the first month and one continuous exam.")


def cut(trades):
    try:
        net = math.fsum(t["pnl_usd"] for t in trades)
    except (ValueError, OverflowError):
        net = None
    return {"trades": len(trades), "won": sum(t["pnl_usd"] > 0 for t in trades), "net_usd": json_figures(net)}


def json_figures(value):
    """Keep unavailable figures null in reports and trade records."""
    if isinstance(value, dict):
        return {key: json_figures(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_figures(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def show_progress(root, folder, lock):
    """Start a display snapshot for this opening. Replaying an account rebuilds it from scratch."""
    try:
        frozen = exam_lock.read(lock)
        opened_ms = next(row["opened_ms"][-1] for row in exams(root)
                         if row.get("opened_ms") and row.get("lock") == frozen["lock"] and row["round_id"] == folder.name and row["window"] == frozen["window"])
        return ExamProgress(folder, frozen, opened_ms)
    except Exception:
        return None   # display evidence is optional


class ExamProgress:
    def __init__(self, folder, frozen, opened_ms):
        self.path = folder / PROGRESS
        window = frozen["window"]
        self.months = months_of(window)
        self.ends = [later(window[0], i + 1) for i in range(len(self.months))]
        self.snapshot = {"round_id": folder.name, "lock": frozen["lock"], "opened_ms": opened_ms, "window": window,
                         "arms": {"challenger": {}, "fixed": {}, "incumbent": {}}}
        self.write()

    def write(self):
        try:
            atomic_write(self.path, json.dumps(self.snapshot, allow_nan=False), tries=1)
        except Exception:
            pass   # a busy or unavailable file never changes the account

    def arm(self, name, strategy=None):
        months = self.snapshot["arms"][name]
        dates = [*self.months, LATE]
        ends = [*self.ends, math.inf]
        pending = [defaultdict(list) for _ in dates]
        at = 0

        def closed(trade):
            pending[bisect_right(self.ends, trade["booked_ms"])][strategy or trade["strategy"]].append(trade)

        def through(until):
            nonlocal at
            while at < len(ends) and ends[at] <= until:
                groups = pending[at]
                strategies = {}
                for key, trades in groups.items():
                    coins = defaultdict(list)
                    for trade in trades:
                        coins[trade["symbol"]].append(trade)
                    strategies[key] = {**cut(trades), "coins": {coin: cut(rows) for coin, rows in coins.items()}}
                months[dates[at]] = {**cut([t for ts in groups.values() for t in ts]), "strategies": strategies}
                groups.clear()
                at += 1
                self.write()

        return closed, through


def account(trades, *, demo_rules=False, word=None, observe=None, end_ms=math.inf, risk=None):
    """One account over the trades an arm decided for, in order of decision: sized as Demo sizes, on the cash of the trades whose dollars were known by then. The
    limits come here, after the decision: a signal the arm refused is not in trades and hides nothing. trades: dicts with symbol, side,
    decision_ms, entry_ms, exit_ms, net_bps, mae_bps, market, and known_ms when the dollars came later than the exit. end_ms: what is known from then on is told
    apart and counts for nothing. demo_rules: also Demo's five minutes of rest per coin after a close and no new trade under 90% of the start; that account
    is only shown. word: asked for a trade there is room for, when its yes or no costs time (engine_incumbent.Word); a no changes nothing, as if the
    signal had not been given. risk: portfolio.Risk; then all signals of an hour come together and it says which add something to what is open."""
    from engine.demo import paper_lab as paper

    cash = peak = paper.MONEY
    worst = deepest = 0.0
    held, owed, taken, booked, late, refused, stopped, rests, why = [], [], [], [], [], 0, None, {}, {}

    def show(part, value):
        nonlocal observe
        if observe is not None:
            try:
                observe[part](value)
            except Exception:
                observe = None

    def close(until, *, last=False):
        """The places of what left by then are free; its dollars count when they were known before."""
        nonlocal cash, peak, worst, stopped
        for trade in [t for t in held if t["exit_ms"] <= until]:
            held.remove(trade)
            rests[trade["symbol"]] = trade["exit_ms"] + paper.COOLDOWN_MS
        for trade in sorted((t for t in owed if last or t["booked_ms"] < until), key=lambda t: (t["booked_ms"], t["symbol"])):
            owed.remove(trade)
            trade["pnl_usd"] = trade["usd"] * trade["net_bps"] / 10_000
            if trade["booked_ms"] >= end_ms:
                late.append(trade)
            else:
                booked.append(trade)
                cash += trade["pnl_usd"]
                if stopped is None and cash < paper.MONEY * .90:   # Demo takes no new trade from here on; CRITERIA D does not ask it, so it is only told
                    stopped = trade["booked_ms"]
                peak = max(peak, cash)
                worst = max(worst, 1 - cash / peak)
            if observe is not None:
                show(0, trade)

    def barred(trade):
        return cash <= 0 or demo_rules and (stopped is not None or trade["entry_ms"] < rests.get(trade["symbol"], 0))

    def take(trade):
        nonlocal deepest
        trade = {**trade, "usd": cash * paper.MARGIN_PCT * paper.ROUND_LEVERAGE, "booked_ms": max(trade["exit_ms"], trade.get("known_ms", 0))}
        if math.isfinite(trade["booked_ms"]):   # the table keeps known_ms as a float, because endless is one of its values; days and weeks are counted in whole numbers
            trade["booked_ms"] = int(trade["booked_ms"])
        held.append(trade)
        owed.append(trade)
        taken.append(trade)
        low = cash + sum(t["usd"] * min(0.0, -abs(t["mae_bps"]) if math.isfinite(t["mae_bps"]) else 0.0) / 10_000 for t in held)
        deepest = max(deepest, 1 - low / peak)

    if risk is not None:
        for now, some in groupby(trades, key=lambda t: t["decision_ms"]):
            close(now)
            some = [{**trade, "share": paper.MARGIN_PCT * paper.ROUND_LEVERAGE} for trade in some]
            show(1, now)
            able = [trade for trade in some if not barred(trade)]
            chosen, said = risk.admit(now, cash, held, able)
            for place in chosen:
                take(able[place])
            why.update({trade["row"]: one for trade, one in zip(able, said) if one})
            why.update({trade["row"]: ("the account rests", []) for trade in some if barred(trade) and trade["row"] not in why})
            refused += len(some) - len(chosen)
    else:
        for trade in trades:
            close(trade["entry_ms"])
            if observe is not None:
                # A later decision cannot close a trade before this month boundary.
                show(1, trade["decision_ms"])
            side = "long" if trade["side"] == 1 else "short"
            if (barred(trade) or any(t["symbol"] == trade["symbol"] for t in held)
                    or limits.refusal(["long" if t["side"] == 1 else "short" for t in held], side, limits.MAX_OPEN)):
                refused += 1
                continue
            if word is not None and not word(trade):
                continue
            take(trade)
    close(math.inf, last=True)
    show(1, math.inf)
    return {"start_usd": paper.MONEY, "end_usd": cash, "net_usd": cash - paper.MONEY, "trades": len(booked), "no_room": refused, "demo_stop_ms": stopped,
            "won": sum(t["pnl_usd"] > 0 for t in booked), "drawdown": worst, "drawdown_open_at_worst": max(worst, deepest), "taken": taken, "booked": booked, "late": late, "why": why}


def weekly(book, window):
    """The dollars per week of the exam, by the week in which they were known; empty weeks too, and nothing of after the year."""
    first, last = window
    weeks = np.zeros(math.ceil((last - first) / WEEK_MS))
    for trade in book["booked"]:
        weeks[(trade["booked_ms"] - first) // WEEK_MS] += trade["pnl_usd"]
    return weeks


def draws(n):
    """[draw, n] weeks: whole blocks of four neighbouring weeks (the last week is followed by the first), because a trade can run for 14 days and neighbours share it.
    The same for every comparison."""
    starts = np.random.default_rng(449).integers(0, n, (DRAWS, n // BLOCK + 1))
    whole = (starts[:, 1:, None] + np.arange(BLOCK)) % n
    return np.concatenate([whole.reshape(DRAWS, -1), (starts[:, :1] + np.arange(n % BLOCK)) % n], axis=1)


def better(challenger, other, window):
    """How sure it is that the challenger made more: the share of 10,000 draws in which the difference is above 0."""
    with np.errstate(over="ignore", invalid="ignore"):
        difference = weekly(challenger, window) - weekly(other, window)
        if not difference.any():
            return 0.0
        totals = difference[draws(len(difference))].sum(axis=1)
    return float((totals > 0).mean()) if np.isfinite(totals).all() else None


def beside(book, plain, window):
    """What portfolio awareness did (CRITERIA-5 rule 9): the same arm with and without it. passed: not less, and a smaller drawdown, as they were. The draws
    only describe: each week's dollars in their order, from 1,000 dollars again."""
    n, weeks = len(weekly(book, window)), []
    for one in (book, plain):
        by = [[] for _ in range(n)]
        for trade in one["booked"]:
            by[(trade["booked_ms"] - window[0]) // WEEK_MS].append(trade["pnl_usd"])
        weeks.append(np.array([row + [0.0] * (max(map(len, by)) - len(row)) for row in by]))
    order, made = draws(n), []
    for events in weeks:
        cash = np.full(DRAWS, float(book["start_usd"]))
        peak, worst = cash.copy(), np.zeros(DRAWS)
        for week in order.T:
            for step in range(events.shape[1]):
                cash += events[week, step]
                peak = np.maximum(peak, cash)
                worst = np.maximum(worst, 1 - cash / peak)
        made.append((cash, worst))
    net, drop = made[0][0] - made[1][0], made[0][1] - made[1][1]
    delta, drawdown = book["net_usd"] - plain["net_usd"], book["drawdown"] - plain["drawdown"]
    if not (math.isfinite(delta) and math.isfinite(drawdown) and np.isfinite(net).all() and np.isfinite(drop).all()):
        return None
    return {"passed": bool(delta >= 0 and drawdown < 0), "net_usd": delta, "drawdown": drawdown, "net_not_less": float((net >= 0).mean()), "drawdown_smaller": float((drop < 0).mean()),
            "both": float(((net >= 0) & (drop < 0)).mean()), "net_usd_95": np.percentile(net, [2.5, 97.5]).tolist(), "drawdown_95": np.percentile(drop, [2.5, 97.5]).tolist(), "said": ONE_PATH}


ONE_PATH = ("This comparison covers one path. Roughly 13 four-week blocks cannot establish a lasting benefit or reliable crash protection. Resampling reorders cash flows and cannot "
            "recreate alternative trading histories.")


def open_bets(book, risk, window):
    """How many really different bets were open, hour by hour, and when four or more trades were one bet. Proxies, not results."""
    from engine.learning.engine_model import HOUR_MS

    days, linked, effective = defaultdict(list), [], []
    book_ = sorted(book["taken"], key=lambda t: t["decision_ms"])
    held, at = [], 0
    for now in range(*window, HOUR_MS):
        held = [t for t in held if t["exit_ms"] > now]
        while at < len(book_) and book_[at]["decision_ms"] <= now:
            if book_[at]["exit_ms"] > now:
                held.append(book_[at])
            at += 1
        count, groups = risk.bets(now, held)
        effective.append([now, count])
        days[now // DAY_MS].append(len(held))
        if groups:
            linked.append([now, groups])
    return json_figures({"by_day": {time.strftime("%Y-%m-%d", time.gmtime(day * 86_400)): [sum(some) / len(some), max(some)] for day, some in days.items()},
                         "effective_by_hour": effective, "hours_with_four_as_one": len(linked), "which": linked})


def _finite_book(book):
    fields = ("start_usd", "end_usd", "net_usd", "trades", "won", "drawdown", "drawdown_open_at_worst")
    return (all(math.isfinite(book[name]) for name in fields if name in book)
            and all(math.isfinite(trade["pnl_usd"]) for trade in book["booked"]))


def judge(challenger, incumbent, fixed=None, *, plain=None, inputs_complete, missing=(), window=(BORDER, EXAM_END), hours):
    """CRITERIA D. challenger: ADAPTIVE with portfolio awareness, the only one that can win. incumbent: the account points 3 and 4 use, or None when there is none
    that could sit the exam. fixed: the same lists and model as at the border, never changed. plain: the challenger without portfolio awareness. hours: per
    month the coin-hours that count and those a whole month has, after everything that was left out."""
    thin = [f"{month} ({have:,} of {whole:,} coin-hours)" for month, (have, whole) in hours.items() if 2 * have < whole or not have]
    bad = [name for name, book in (("challenger", challenger), ("incumbent", incumbent), ("fixed", fixed), ("without portfolio awareness", plain))
           if book is not None and not _finite_book(book)]
    profitable = incumbent is not None and "incumbent" not in bad and incumbent["net_usd"] > 0
    cap = min(WORST_DRAWDOWN, WORSE_THAN_INCUMBENT * incumbent["drawdown"]) if profitable else WORST_DRAWDOWN
    net, trades, drawdown = (challenger[name] for name in ("net_usd", "trades", "drawdown"))
    gates = [("earned after costs", math.isfinite(net) and net > 0, f"${net:+,.2f}" if math.isfinite(net) else "not available"),
             (f"at least {LEAST_TRADES} trades", math.isfinite(trades) and trades >= LEAST_TRADES, f"{trades}" if math.isfinite(trades) else "not available"),
             (f"drawdown at most {cap:.1%}", math.isfinite(drawdown) and drawdown <= cap, f"{drawdown:.1%}" if math.isfinite(drawdown) else "not available")]
    if bad:
        gates.append(("finite figures", False, "figures are not finite for " + ", ".join(bad)))
    sures, tie = {}, None
    for arm, name, rival in (("incumbent", "the incumbent", incumbent), ("fixed", "the fixed model", fixed)):
        if rival is None:
            gates.append((f"{name} sat the exam", False, "not available"))
            continue
        lead = challenger["net_usd"] - rival["net_usd"]
        sure = better(challenger, rival, window) if arm not in bad and "challenger" not in bad and math.isfinite(lead) else None
        if sure is None:
            gates.append((f"better than {name} with 95% certainty", False, "not available, figures are not finite"))
            continue
        sures[name] = sure
        if name == "the incumbent":
            tie = abs(lead) < TIE_USD
        gates.append((f"better than {name} with 95% certainty", sures[name] >= SURE and lead >= TIE_USD, f"{sures[name]:.1%} sure, ${lead:+,.2f}" + (", a tie" if abs(lead) < TIE_USD else "")))
    aware = None
    if plain is not None and "challenger" not in bad and "without portfolio awareness" not in bad:
        with np.errstate(over="ignore", invalid="ignore"):
            aware = beside(challenger, plain, window)
        if aware is None:
            gates.append(("finite portfolio comparison", False, "figures are not finite"))
    gates += [("portfolio awareness: not less net and a smaller drawdown", bool(aware) and aware["passed"], f"${aware['net_usd']:+,.2f}, drawdown {aware['drawdown']:+.1%}" if aware else "the arm without it is missing"),
              ("all twelve months", len(hours) == 12 and not thin, "too little left of " + ", ".join(thin) if thin else f"{len(hours)} months"),
              ("inputs complete", bool(inputs_complete), ", ".join(missing) or "all feeds present")]
    if FIRST_RUN:
        gates.append(("a champion may be named", False, FIRST_RUN))
    passed = all(ok for _, ok, _ in gates)
    reasons = [f"{name}: {said}" for name, ok, said in gates if not ok]
    champion = "challenger" if passed else "incumbent" if profitable else None
    said = ("The new model passed every gate and becomes champion, for Demo only." if passed else
            "The incumbent stays champion. The new model failed: " + "; ".join(reasons) if champion else
            "No eligible champion. Neither earned enough proof: " + "; ".join(reasons) + ". The incumbent stays where it is.")
    return {"champion": champion, "promotes": passed, "sure": sures.get("the incumbent"), "sure_fixed": sures.get("the fixed model"), "tie": tie, "portfolio": aware, "reasons": reasons, "said": said,
            "gates": [{"gate": name, "passed": bool(ok), "value": value} for name, ok, value in gates]}


FIRST_RUN = "champion selection is deferred and the model still gets a Demo account"      # None allows the exam to select a champion.


def demo_label(verdict, has_strategies):
    if verdict["promotes"]:
        label = "The model passed its exam."
    else:
        reason = (verdict.get("reasons") or ["proof of performance"])[0].split(":", 1)[0]
        label = f'The model did not pass its exam because it missed the "{reason}" requirement.'
    return label if has_strategies else f"{label} It has no strategies and trades nothing."


def told(got, at, coin_best, accepted):
    """What the challenger's word was worth on the moments with a signal it could score. at: the best signal of each coin and hour; accepted: which of those moments
    had one that may trade."""
    y = got["net_bps"][at[coin_best]].astype(float)
    refused = y[~accepted]
    return json_figures({"moments_with_signal": len(coin_best), "accepted": int(accepted.sum()), "refused": int(len(refused)),
            "refused_would_have_lost": int((refused < 0).sum()), "loss_avoided_bps": float(-refused[refused < 0].sum()),
            "refused_would_have_won": int((refused > 0).sum()), "profit_missed_bps": float(refused[refused > 0].sum())})


def said_of(book, window, seen):
    """An account without its trades, with the lines the report always shows. seen: the months that were in an exam before."""
    first, end = window
    days, taken, by_day = (end - first) // DAY_MS, book["booked"], Counter()
    block_size = BLOCK * WEEK_MS
    blocks = [0] * math.ceil((end - first) / block_size)
    for trade in taken:
        by_day[trade["booked_ms"] // DAY_MS] += trade["pnl_usd"] / book["start_usd"]
        blocks[(trade["booked_ms"] - first) // block_size] += 1
    open_ = [trade for trade in book["taken"] if trade["entry_ms"] < end <= trade["exit_ms"]]
    settling = [trade for trade in book["late"] if trade["exit_ms"] < end]
    return json_figures({**{name: value for name, value in book.items() if name not in ("taken", "booked", "late", "why", "no_stop")}, "share_won": book["won"] / book["trades"] if book["trades"] else None,
            "average_day_pct": 100 * book["net_usd"] / book["start_usd"] / days,
            "days_up_1pct": sum(v >= .01 for v in by_day.values()), "days_down_1pct": sum(v <= -.01 for v in by_day.values()),
            "by_month": {month: cut([t for t in taken if month_of(t["booked_ms"]) == month]) for month in months_of(window)},
            "closed_after_the_year": cut(book["late"]), "late_apart": True, "not_simulated": sum(bool(t.get("imputed")) for t in book["taken"]),
            "open_at_year_end": {"trades": len(open_), "symbols": sorted(t["symbol"] for t in open_)},
            "late_settlements": cut(settling), "closed_trades_per_block": blocks,
            "by_market": {market: cut([t for t in taken if t["market"] == market]) for market in sorted({t["market"] for t in taken})},
            "never_seen_before": cut([t for t in taken if month_of(t["decision_ms"]) not in seen]),
            "november_2026": cut([t for t in taken if month_of(t["decision_ms"]) == NOVEMBER])})
