"""What the comparisons of a round say (CRITERIA-10): figures and words only. Every account is made by engine_exam.account; nothing here is read by a verdict, Demo or Live."""
from collections import Counter, defaultdict
import math

import numpy as np

from engine.decisions import evidence, portfolio
from engine.learning import engine_adaptive, engine_exam
from engine.learning.engine_model import ms

UNSEEN = ms(2027, 2)   # the untouched year begins: from here on the basket waits for its lock
FIVE, TWO, LISTS, CAPPED = "crowd basket, five places", "crowd basket, two places", "the lists without a model", "the model with capped wins"
WAITS = "The crowd basket is left out: from 1 February 2027 it waits for the locked unseen year"


def without_model(part):
    """The same signals when only the list, its evidence and its alarm decide: of a coin the first line of the list goes first. Its place is an order, no prediction."""
    known = np.isfinite(part["got"]["expected_cost_bps"][part["at"]])
    return {**part, "said": np.where(known, -part["line"].astype(float), np.nan), "chosen": {"threshold_bps": -math.inf}}


def costs_up(parts):
    """These parts with spread and slippage 1.5 times as high, and the same fees. A trade that nobody could simulate stays its whole stop with its expected costs."""
    if not parts:
        return parts
    got = parts[0]["got"]
    got = {**got, "net_bps": got["net_bps"] - np.nan_to_num(.5 * (got["spread_bps"] + got["slippage_bps"]))}
    return [{**part, "got": got} for part in parts]


def eligible(parts):
    """How many signals could trade on their own, before the places of the account."""
    return int(sum((engine_adaptive.passed(part) & part["fair"]).sum() for part in parts))


def same_bets(book):
    """Entries of one hour on one side: how many, what they made together, and what the account loses when all their stops are hit. The dollars are those of the year's profit;
    what closed after the year stands apart."""
    from engine.demo import paper_lab as paper

    late, groups, at_stop = {id(t) for t in book["late"]}, defaultdict(list), lambda some: paper.MARGIN_PCT * paper.ROUND_LEVERAGE * math.fsum(t["stop_bps"] for t in some) / 1e4
    for trade in book["taken"]:
        groups[trade["decision_ms"], trade["side"]].append(trade)
    shared, everything = [some for some in groups.values() if len(some) > 1], at_stop(book["taken"])
    made, risk = [math.fsum(t["pnl_usd"] for t in some if id(t) not in late) for some in shared], [at_stop(some) for some in shared]
    return {"groups": len(shared), "entries": sum(map(len, shared)), "of_entries": len(book["taken"]), "largest": max(map(len, shared), default=0), "lost_together": sum(usd < 0 for usd in made),
            "joint_loss_usd": math.fsum(usd for usd in made if usd < 0), "worst_usd": min([0.0, *made]),
            "closed_after_the_year_usd": math.fsum(t["pnl_usd"] for some in shared for t in some if id(t) in late), "share_of_account_mean": math.fsum(risk) / len(risk) if risk else 0.0,
            "share_of_account_max": max(risk, default=0.0), "share_of_all_risk": math.fsum(risk) / everything if everything else 0.0}


def without_best(book):
    """What is left without the best coin, month, and hour of entries on one side: on which one it leans."""
    out = {}
    for name, of in (("coin", lambda t: t["symbol"]), ("month", lambda t: engine_exam.month_of(t["booked_ms"])), ("group", lambda t: (t["decision_ms"], t["side"]))):
        made = defaultdict(float)
        for trade in book["booked"]:
            made[of(trade)] += trade["pnl_usd"]
        out[name] = book["net_usd"] - max([0.0, *made.values()])
    return out


def by_entry(book):
    """This account for the draws, each trade in the week of its entry: what was entered in one hour stays together, whenever it closed."""
    return {"booked": [{"booked_ms": t["decision_ms"], "pnl_usd": t["pnl_usd"]} for t in book["booked"]]}


def proof(book, window):
    """(the lower 95% end against cash over the exam's own draws of four weeks, why it is unproven: empty only when nothing stands in the way)."""
    totals = engine_exam.weekly(by_entry(book), window)
    totals = totals[engine_exam.draws(len(totals))].sum(axis=1)
    low = float(np.percentile(totals, 2.5)) if np.isfinite(totals).all() else None
    least, once = engine_exam.LEAST_TRADES, len({(t["decision_ms"], t["side"]) for t in book["booked"]})
    return low, [why for bad, why in ((len(book["booked"]) < least, f"fewer than {least} closed trades"), (once < least, f"fewer than {least} when entries of one hour and side count once"),
                                      (not book["net_usd"] > 0, "it earned nothing after costs"), (low is None or low <= 0, "the lower 95% end is not above zero")) if bad]


def figures(book, window, seen, *, could, stopped, costs_up=None):
    """One arm. could: its signals before the places of the account. stopped, costs_up: the same signals with no new trade once 10% of the start is lost in closed trades,
    and with higher costs."""
    low, unproven = proof(book, window)
    return {**engine_exam.said_of(book, window, seen), "could": could, "taken": len(book["taken"]), "same_bets": same_bets(book), "without_best": without_best(book), "lower_95_usd": low, "unproven": unproven,
            "not_known": sorted(book["no_stop"]), "by_rule": {name: engine_exam.cut([t for t in book["booked"] if t["strategy"] == name]) for name in sorted({t["strategy"] for t in book["booked"]})},
            "no_new_trade_after_10pct_closed_loss": {name: stopped[name] for name in ("net_usd", "trades", "drawdown", "demo_stop_ms")}, "costs_up_net_usd": None if costs_up is None else costs_up["net_usd"]}


def paired(one, other, window):
    return {"lead_usd": one["net_usd"] - other["net_usd"], "ahead": engine_exam.better(by_entry(one), by_entry(other), window), "drawdown": one["drawdown"] - other["drawdown"]}


def refusals(parts, refused):
    """Why the signals of the model that adapts did not trade. refused: {reason: its counts} of the round itself (engine_round.became)."""
    many = lambda *why: sum(refused.get(one, {}).get("signals", 0) for one in why)   # noqa: E731
    bare = [part for part in parts if not part["chosen"] or part["chosen"]["threshold_bps"] is None]
    without = int(sum((part["fair"] & (part["why"] == 0) & np.isfinite(part["said"])).sum() for part in bare))
    out = {"evidence": many(evidence.WEAK), "alarm": many(evidence.OFF), "no score": many(engine_adaptive.NO_MODEL), "no threshold that month": without, "below the threshold": many(engine_adaptive.REFUSED) - without,
           "no place in the account": many(portfolio.LIMITS), "another line of the coin first": many(portfolio.RANKED), "portfolio check": many(portfolio.ALONE, portfolio.SAME)}
    return {**out, "other": sum(one["signals"] for one in refused.values()) - sum(out.values()), "months_without_threshold": [engine_exam.month_of(part["border_ms"]) for part in bare]}


def lines(said, arms, money):
    """The comparisons in plain lines for the report. arms: those of the exam itself."""
    made, pairs, usual = said["arms"], said["pairs"], said["normal"]
    part = lambda value, form="{:.0%}": "not available" if value is None else form.format(value)   # noqa: E731

    def arm(name):
        one = made[name]
        return (f"{money(one['net_usd'])} in {one['trades']:,} trades, {part(one['share_won'])} won, {part(one['average_day_pct'], '{:+.2f}%')} a day, {one['days_up_1pct']} days of 1% or more, "
                f"drawdown {part(one['drawdown'], '{:.1%}')}, {part(one['drawdown_open_at_worst'], '{:.1%}')} with every open trade at its worst; {money(one['no_new_trade_after_10pct_closed_loss']['net_usd'])} with no new trade after 10% loss of closed money")

    def against(name, other):
        one = pairs[name]
        return f"{money(one['lead_usd'])} against {other}, ahead in {part(one['ahead'])} of the draws, drawdown {part(one['drawdown'], '{:+.1%}')}"

    def bets(one):
        return (f"{one['entries']:,} of {one['of_entries']:,} entries shared their hour and side, {one['lost_together']:,} of {one['groups']:,} groups lost together ({money(one['joint_loss_usd'])}, "
                f"worst {money(one['worst_usd'])}{'; closed after the year ' + money(one['closed_after_the_year_usd']) if one['closed_after_the_year_usd'] else ''}); all stops of one group are {part(one['share_of_account_mean'], '{:.1%}')} of the account on average, {part(one['share_of_account_max'], '{:.1%}')} at most")
    out = [f"Comparisons only (criteria 10): nothing below reaches the verdict, Demo or Live. These months were seen before, so all of it is exploratory; the one test of the crowd basket waits for the locked unseen year. It took {said['elapsed_s'] / 60:.0f} minutes."]
    if FIVE in made:
        one, spare = made[FIVE], made[FIVE]["without_best"]
        out.append(f"Crowd basket with five places a market{'' if said['frozen'] else ' (NOT the frozen basket: a rule is missing or changed, so this is no primary number)'}: {arm(FIVE)}; {money(one['costs_up_net_usd'])} at 1.5 times spread and slippage. "
                   f"Lower 95% end against cash {money(one['lower_95_usd'])}; without its best coin {money(spare['coin'])}, month {money(spare['month'])}, group {money(spare['group'])}. " + (f"Unproven: {'; '.join(one['unproven'])}." if one["unproven"] else "Exploratory, no proof."))
        out.append(f"The same basket with two places: {arm(TWO)}. The extra places brought {against('five against two', 'two places')}, and {one['same_bets']['entries']:,} shared entries against {made[TWO]['same_bets']['entries']:,}. Evidence decides in the basket, no alarm: an alarm needs a model's prediction. A basket proves none of its rules.")
        out.append(f"Crowd rules, months with a place of {len(said['rules'])}: " + "; ".join(rules_said(said["rules"])) + ".")
    if LISTS in made:
        out.append(f"The monthly lists without a model (evidence, alarms and all limits kept, the first line of the list first, no portfolio check): {arm(LISTS)}; {against('lists against the model', 'the model')}. "
                   f"Of {made[LISTS]['could']:,} signals {made[LISTS]['taken']:,} fitted; the model let {usual['could']:,} through and {usual['taken']:,} fitted. Another comparison, every signal of the opening list all year: {money((arms.get('take every approved signal') or {}).get('net_usd'))}.")
    if CAPPED in made:
        out.append(f"The model taught with its wins capped at the 99th percentile, same lists and rows, judged on the real results: {arm(CAPPED)}; {against('capped against the model', 'the model')}." + (f" It is {money(pairs['capped against the lists']['lead_usd'])} against the lists without a model." if "capped against the lists" in pairs else ""))
    why, bare = usual["refusals"], usual["refusals"]["months_without_threshold"]
    out.append("Signals the model's account refused: " + ", ".join(f"{name} {many:,}" for name, many in why.items() if name != "months_without_threshold") + f". Months without a threshold: {', '.join(bare) or 'none'}.")
    out += [f"Same bet: of the {name} {bets(one['same_bets'])}." for name, one in (("model", usual), *([("basket", made[FIVE])] if FIVE in made else []))]
    out.append("These accounts are a proxy, not a profit OKX would have paid: marks, fills and the days before OKX listed a coin are not checked. The account with no new trade after 10% loss of closed money does not count open losses, so Demo can stop earlier."
               + (" Left out: " + "; ".join(f"{name}: {why}" for name, why in said["failed"].items()) + "." if said["failed"] else "") + (f" {said['waits']}." if said.get("waits") else ""))
    return out


def rules_said(rules):
    """Each crowd rule once: in how many months it had a place, and what kept it out most often. rules: {month: {rule: what became of it}}."""
    for name in next(iter(rules.values())):
        why = Counter(one[name]["why"] for one in rules.values() if not one[name]["places"])
        yield f"{name} {sum(one[name]['places'] > 0 for one in rules.values())}" + (f" ({why.most_common(1)[0][0]})" if why else "")
