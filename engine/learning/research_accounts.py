"""Two $1,000 accounts on the exam months of a research round. A keeps the round's model, B is the same recipe
taught again before every later month on what was known by then. Same signals, sizes, position limits and costs.

The costs are the round's own: Market-specific OKX calibrations where available, and estimates elsewhere. So every result here is an estimate, and best_model never lets such a round replace the best model.
"""
import math

from engine.learning import evidence
from engine.learning.paired_exam import spans

COSTS_NOTICE = ("Research with estimated costs: Historical replay uses available OKX calibrations, and a market without its own "
                "measurement pays an estimate. Drawdown counts closed trades only.")
BARRED = "This was a research round with estimated costs, so it cannot replace the best model."


def cost_basis(calibration, coin, side, paid):
    """Which costs of one trade are an estimate even for today's market."""
    from engine.demo import fill_sim

    guessed = []
    if fill_sim.base(coin) not in calibration["half_spread_bps"]:
        guessed.append("spread")
    if not str(fill_sim.real_bps(calibration, "entry", coin, f"{side}|market")[1]).startswith("coin "):
        guessed.append("entry slippage")
    if not str(fill_sim.real_bps(calibration, "fee", coin, "all")[1]).startswith("coin "):
        guessed.append("fee")
    if paid is None:
        guessed.append("funding")
    return guessed


def trades(frozen, arm, calibration, funding):
    """The admitted trades of one arm, each with its result after costs and what of those costs is guessed."""
    from engine.learning import outcomes

    settled = {tuple(row["action"]): row for row in frozen["settled"]}
    found = []
    for record in frozen["cohort"]:
        if not record[arm]:
            continue
        key = tuple(record[arm]["action"])
        row, coin, side = settled.get(key), key[0].rsplit(":", 1)[0], "long" if record[arm]["side"] == 1 else "short"
        if row is None:   # the exam leaves such a chance out for both arms
            raise ValueError(f"{key[0]} was admitted without a settled result")
        opened, closed = record["decision_ms"], row["closed_ms"]
        paid = outcomes.tm.paid_funding(funding(coin), side, opened, closed)
        found.append({"id": key[0], "strategy": key[1], "opened_ms": opened, "closed_ms": closed, "net_bps": evidence._finite(row["net_bps"], "net result"),
                      "funding_bps": outcomes.FUNDING * (closed - opened) / 3_600_000 / 8 if paid is None else paid,
                      "guessed": cost_basis(calibration, coin, side, paid)})
    return sorted(found, key=lambda t: (t["opened_ms"], t["id"]))


def replay(rows, months, fee_bps):
    """One account through all months: sized as Demo sizes, on the cash of the trades closed by then; open trades go on into the next
    month. Under 90% of its start it takes no new trade, as Demo's own rule. fee_bps: coin -> both fees of a trade."""
    from engine.demo import paper_lab as paper

    cash = peak = paper.MONEY
    worst = fees = funding = 0.0
    open_, taken, refused, stopped, out = [], 0, 0, None, {}
    queue = iter(rows)
    trade = next(queue, None)

    def close(until):
        nonlocal cash, peak, worst, fees, funding, stopped
        for t in sorted((t for t in open_ if t["closed_ms"] <= until), key=lambda t: (t["closed_ms"], t["id"])):
            open_.remove(t)
            cash += t["usd"] * t["net_bps"] / 10_000
            fees += t["usd"] * fee_bps(t["id"].rsplit(":", 1)[0]) / 10_000
            funding -= t["usd"] * t["funding_bps"] / 10_000
            peak = max(peak, cash)
            worst, month["worst"] = max(worst, peak - cash), max(month["worst"], month["peak"] - cash)
            month["peak"] = max(month["peak"], cash)
            if cash < paper.MONEY * .90 and stopped is None:
                stopped = t["closed_ms"]

    def state():
        return {"cash_usd": cash, "drawdown_usd": worst, "month_drawdown_usd": month["worst"], "posted_fees_usd": fees,
                "posted_funding_usd": funding, "funding_pending": 0, "trades": taken, "refused_after_loss_limit": refused,
                "open_positions": len(open_), "stopped_ms": stopped, **({} if open_ else {"equity_usd": cash})}

    for name, (_, end) in months.items():
        month = {"peak": cash, "worst": 0.0}
        while trade is not None and trade["opened_ms"] < end:
            close(trade["opened_ms"])
            if stopped is None:
                open_.append({**trade, "usd": cash * paper.MARGIN_PCT * paper.ROUND_LEVERAGE})
                taken += 1
            else:
                refused += 1
            trade = next(queue, None)
        close(end - 1)
        out[name] = state()
    if trade is not None:
        raise ValueError("a trade was decided after the exam")
    close(math.inf)   # what was still open closes at its own recorded exit
    return out, {**state(), "net_usd": cash - paper.MONEY, "marked_net_usd": cash - paper.MONEY}


def report(window, seed, frozen, policies, calibration, funding, chance):
    """The same fields as the strict paired exam, so the page shows both alike. frozen: B as "model", A as "reference"."""
    from engine.demo import fill_sim

    months, books = spans(window), {}
    for name, arm in (("A", "reference"), ("B", "model")):
        rows = trades(frozen, arm, calibration, funding)
        by_month, final = replay(rows, months, lambda coin: 2 * fill_sim.taker_fee_bps(calibration, coin))
        guessed = {}
        for t in rows:
            for what in t["guessed"]:
                guessed[what] = guessed.get(what, 0) + 1
        books[name] = by_month, {**final, "admitted": len(rows), "estimated_costs": guessed}
    a, b = (books[name][1] for name in ("A", "B"))
    return {"window": list(window), "seed": seed["model_version"], "status": "complete", "research": True, "promotion_eligible": False, "gaps": {},
            "months": {month: {"window": span, "status": "complete", "accounts": {name: books[name][0][month] for name in books},
                               "policies": {"A": seed["model_version"], "B": policies[month]["model_version"], "B_cutoff_ms": policies[month]["cutoff_ms"],
                                            "B_fit_rows": policies[month]["fit_rows"], "B_validation_rows": policies[month]["validation_rows"],
                                            **({"B_listed": [[row["strategy"], row["regime"], row["proven"]] for row in policies[month]["winners"]["list"]]} if "winners" in policies[month] else {})}}
                       for month, span in months.items()},
            "final": {name: books[name][1] for name in books}, "difference_bps": chance,
            "selection": {"winner": None, "candidate": None, "benchmark": None},
            "demo_parity": {"status": "unverified", "reason": COSTS_NOTICE},
            "said": f"A, the fixed model, ended at ${a['cash_usd']:,.2f} in {a['trades']:,} trades. B, taught again every month, ended at "
                    f"${b['cash_usd']:,.2f} in {b['trades']:,}. Both started with $1,000. {COSTS_NOTICE}",
            "costs_said": " ".join(f"Account {name}: of {row['admitted']:,} admitted trades, "
                               + (", ".join(f"{n:,} had an estimated {what}" for what, n in sorted(row["estimated_costs"].items())) or "none had an estimated part")
                               + "." for name, row in (("A", a), ("B", b)))}


def unavailable(window, seed, why):
    return {"window": list(window), "seed": seed["model_version"], "status": "incomplete", "research": True, "promotion_eligible": False,
            "gaps": {"inputs": why}, "months": {month: {"window": span, "status": "unavailable"} for month, span in spans(window).items()},
            "final": None, "selection": {"winner": None, "candidate": None, "benchmark": None},
            "demo_parity": {"status": "unverified", "reason": COSTS_NOTICE}, "said": f"The two accounts could not be compared. {why}"}
