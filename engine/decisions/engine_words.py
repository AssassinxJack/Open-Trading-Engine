"""One current account and model summary for the Live confirmations and Saved models."""

from datetime import datetime, timezone
from pathlib import Path

from engine.core.state import read_json_object
from engine.decisions import approved
from engine.demo import fill_sim
from engine.risk import limits
from tools import live_copy


NOTHING = "This model trades nothing now: its list is empty."


def okx_coin(symbol):
    from engine.market.feature_hours import base_of
    from engine.market.feature_live import OTHER_CONTRACT

    base = base_of(symbol)[0]
    # The old Binance LUNA is a different contract from the one OKX calls LUNA.
    return next((coin for coin, contract in OTHER_CONTRACT.items() if base == base_of(contract)[0]),
                symbol if base in OTHER_CONTRACT else base)


def _utc(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def _day(ms):
    date = _utc(ms)
    return f"{date.day} {date:%b %Y}"


def _age(ms):
    hours, minutes = divmod(ms // 60_000, 60)
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h" if days else f"{hours}h" if hours else f"{minutes}m"


def _brief(text, limit):
    # Keep one line and count characters as the page does, including emoji.
    raw = " ".join(text.split()).encode("utf-16-le", errors="replace")
    return raw.decode("utf-16-le") if len(raw) <= 2 * limit else raw[:2 * (limit - 1)].decode("utf-16-le", errors="ignore") + "…"


def _count(number, noun):
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _coin_report(root, account, now_ms):
    seen = read_json_object(Path(root) / "logs/live/coins.json", default={})
    at, coins, rows = (seen.get(k) for k in ("at_ms", "coins", "refused"))
    if (seen.get("account") != account or type(at) is not int or not 0 < at <= now_ms
            or not isinstance(coins, list) or not all(isinstance(coin, str) for coin in coins)
            or not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("coin"), str)
                                                     and isinstance(row.get("why"), str) and row["why"] for row in rows)):
        return None, set(), {}
    checked = set(coins)
    return at, checked, {row["coin"]: row["why"] for row in rows if row["coin"] in checked}


def summary(root, pick, policy, now_ms, demo_said=""):
    """demo_said: how this very account did in Demo (live_copy's evidence); its losses are never left out."""
    papers, profile = pick["papers"], pick["manual_profile"]
    first, end = papers["exam"]
    window = f"{_utc(first):%B %Y} to {_utc(end - 1):%B %Y}"
    exam = (_brief(f"This model did NOT pass its exam: {papers['failed']}.", 240) if not papers["passed"] else
            f"The exam was won by the version that learned until {_day(papers['examined_until_ms'])}. "
            f"This one learned further until {_day(papers['learned_until_ms'])}; it did not sit the twelve-month exam itself."
            if papers["taught_further"] else f"This version won the exam of {window}.")
    name, = pick["accounts"]
    model = pick["label"]
    leverage = profile["leverage"]
    entry = f"{leverage:g}x leverage, {profile['entry']} entry."
    cap = min(profile["max_positions"], pick["position_limit"], limits.MAX_OPEN)
    stop = min(profile["stop_limit"], .06) * 100
    envelope = f"Up to {cap} positions, {limits.MAX_ONE_WAY} one way, {stop:.4g}% stop limit."
    # Use the same sizing and 6.4% loss scenario as deskWorstCase without treating it as a loss ceiling.
    estimate = (8 / 3 * cap * .064) * leverage
    worst = f"You could lose the whole account, with about {estimate:.2g}% lost if all {cap} positions lose 6.4% each including fees."
    if policy.get("adaptive"):
        from engine.decisions import compass_live

        envelope += " " + compass_live.NEW_MONTH
    lines = policy["approved"]["lines"]
    luck = sum(line["level"] == approved.BEST for line in lines)
    proof = f'{luck} of {len(lines)} lines are "best, not proven". That can be luck.' if lines else NOTHING

    demo = set(live_copy.coins(root))
    at, looked, refused = _coin_report(root, name, now_ms)
    refused = {coin: refused[coin] for coin in demo & refused.keys()}
    unavailable = refused.copy()
    gaps, blocked, basket_gaps, line_words = 0, 0, 0, []
    for line in lines:
        strategy, exit_name, scope, level = (line[k] for k in ("strategy", "exit", "scope", "level"))
        only = {okx_coin(symbol) for symbol in (line.get("spec") or {}).get("coins") or ()}
        wanted = only or demo
        absent = dict.fromkeys(wanted - demo, "absent from Demo's coin list")
        lost = {**absent, **{coin: refused[coin] for coin in wanted & refused.keys()}}
        unavailable.update(absent)
        detail = f"{strategy} with {exit_name} ({scope['market']}, {scope['coins']}, {level})."
        if settings_id := line.get("settings_id"):
            detail += f" Settings {settings_id}."
        if only:
            detail += " Its coins are " + ", ".join(sorted(only)) + "."
        if (idea := approved.not_live(line)) or lost or not demo:
            gaps += 1
            blocked += bool(idea) or lost.keys() == wanted or not demo
            basket_gaps += level == approved.TOGETHER
            if idea:
                detail += f" Not on Live: {idea}."
            if lost:
                detail += " Live cannot enter " + ", ".join(f"{coin} ({lost[coin]})" for coin in sorted(lost)) + "."
        line_words.append(detail)

    gap = (f"Live is blocked on {_count(blocked, 'line')} and limited on {_count(gaps - blocked, 'line')}."
           if gaps else "No known line gaps.")
    coins = f"Live cannot enter {_count(len(unavailable), 'coin')}." if unavailable else "No known refused coins."
    basket = "The basket was proven only as one whole." if any(line["level"] == approved.TOGETHER for line in lines) else ""
    if basket_gaps:
        basket += f" Live has gaps in {basket_gaps} basket lines, so that proof does not carry over."
    demo_unknown = "Demo's coin list is unavailable." if not demo else ""
    unseen = demo - looked
    if at is None or not demo & looked:
        size_brief = "order sizes unknown"
        sizes = "Order sizes are not known for this model."
    else:
        size_brief = f"{'some ' if unseen else ''}order sizes checked {_day(at)}"
        sizes = f"Order sizes last checked {_day(at)} {_utc(at):%H:%M} UTC ({_age(now_ms - at)} old)."
        size_refusals = sum(why.startswith("order size:") for why in refused.values())
        if size_refusals:
            sizes += f" Size ruled out {_count(size_refusals, 'coin')}."
        if unseen:
            sizes += f" Still unknown for {len(unseen)} of {len(demo)} Demo coins."
    risk = ("A partial fill can have no stop. Slippage can put the first stop beyond 6%. "
            "Repairs and time exits need the bot online. Demo exits can lag.")
    availability = (f"Live cannot trade {_count(blocked, 'line')} or {_count(len(unavailable), 'coin')}"
                    if blocked or unavailable else "No known Live trading gaps")
    availability += f" ({size_brief}). See details."
    if basket_gaps:
        availability += " Live lacks the proven whole basket."
    demo_result = demo_said or "Demo result for this account is unavailable."
    costs = list(filter(None, [fill_sim.assumed(root, policy.get("round_id"), name)]))
    # Only the name and Demo evidence can contain long text. Keep the loss warnings at the front of the evidence.
    money = f"REAL MONEY. Demo account {_brief(name, 48)}. {leverage:g}x leverage."
    short = "\n".join([*([money, exam] if papers["passed"] else [exam, money]), *costs, risk, _brief(demo_result, 160), worst, envelope, proof, availability])
    full = [*([] if papers["passed"] else [exam]), f"REAL MONEY. Model {model}. Demo account {name}. {entry}", *([exam] if papers["passed"] else []), *costs, risk, demo_result, worst, envelope, proof]
    full.extend(filter(None, [demo_unknown, gap, coins, basket, sizes]))
    full += ["The daily loss limit only stops new entries.", "Live opens nothing while Demo is off or silent.",
             "A closer stop stays closer when the bot adjusts a stop from the fill.",
             "The bot tries to place the target order after the fill.",
             "The time limit and trail need the bot or a close from Demo. Live and Demo prices can differ."]
    full += [f"Exam window {window}. Examined version {papers['examined_as']}.",
             f"Model version {pick['model_version']}. Published policy hash {pick['publication']}."]
    if demo:
        full.append("Demo coins: " + ", ".join(sorted(demo)) + ".")
    if unseen and at is not None:
        full.append("Order sizes still unknown for " + ", ".join(sorted(unseen)) + ".")
    full.extend(f"{coin} ({unavailable[coin]})." for coin in sorted(unavailable))
    full.extend(line_words)
    return {"short": short, "full": full}
