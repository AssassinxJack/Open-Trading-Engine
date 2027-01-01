"""The Strategy Manager: Settings > Strategy Engine, the same section on the Strategy lab.

The list is the engine's own (strategy_registry.REGISTRY) plus what the operator copied or imported. What changed is in
state/strategies.json (engine/learning/strategy_choices.py reads it for the next round). Every number shown comes from a
record; without one the reason is shown. Nothing here starts a round, trades, or reaches Live.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import auto_train
from engine.learning import frozen_round
from dashboard import gear_store, strategy_import
from dashboard.gear_store import Refused
from dashboard.training_page import COMPASS_REPORT_BYTES, _compass_receipt
from engine.learning import strategy_choices as choices
from engine.learning.strategy_registry import REGISTRY
from engine.learning.strategy_tuning import TRIALS

CHANNEL = "https://www.tradingview.com/support/solutions/43000599828-channel-breakout-strategy/"
DESK = "Written for this desk"
WORDS = {   # name: (title, what it does, source, link); the rules themselves are in engine/strategies
    "breakout": ("Breakout", "A 1-minute close outside the recent range (15 minutes by default), scored on distance, volume and a strong close.", DESK, ""),
    "accel": ("Acceleration", "Volume and price speed up together over the last 3 minutes, and the last 5-minute candle agrees.", DESK, ""),
    "trend_long": ("Trend long", "The first 5-minute close of a rising stretch that moved at least twice the trading costs.", DESK, ""),
    "trend_short": ("Trend short", "The mirror of Trend long: the first close of a falling stretch.", DESK, ""),
    "ema5": ("EMA cross 5m", "The 9 and 21 averages cross on 5-minute candles.", DESK, ""),
    "ema": ("EMA cross 1m", "The 9 and 21 averages cross on 1-minute candles.", DESK, ""),
    "squeeze": ("Squeeze", "The first hour that leaves a quiet stretch (Bollinger inside Keltner), in the direction of the 20-hour slope.", DESK, ""),
    "funding_div": ("Funding divergence", "Fades a new 20-hour high or low when open interest disagrees and funding is at least 3 bps.", DESK, ""),
    "meanrev_trend": ("Pullback in trend", "RSI 30/70 or a close outside the Bollinger band, only with the 4-hour trend.", DESK, ""),
    "mtf_momentum": ("Two-timeframe momentum", "An hourly 9/21 cross in the direction of the daily average.", DESK, ""),
    "channel_breakout": ("Channel breakout 4h", "The first minute that crosses the highest or lowest price of the last five 4-hour candles.",
                         "TradingView help: Channel BreakOut Strategy, rules restated", CHANNEL),
    "cmom": ("Weekly momentum", "Each Monday: long the strongest 30% of coins over 21 days, short the weakest 30%.",
             "Liu, Tsyvinski and Wu (2019), Common Risk Factors in Cryptocurrency", ""),
    "snapback": ("Snap-back", "Fades a fast move of at least 2% in 30 minutes once it turns.", DESK, ""),
    "vol_breakout": ("Volatility breakout (UTC day)", "The first minute of the day that closes more than half of yesterday's range away from today's open. "
                     "At most once per side per day.", DESK, ""),
    "turtle_soup": ("Turtle Soup 4h", "A 4-hour bar closed outside the extreme of the 20 bars before it, and the next one closes back inside: "
                    "against the failed break.", DESK, ""),
    "supertrend_4h": ("Supertrend flip 4h", "The 4-hour bar on which Supertrend (ATR 10, factor 3) turns, always counted over the last 120 bars.", DESK, ""),
    "vix_fix": ("Williams Vix Fix 1h", "Buys the first calm hour that closes higher after a fear spike. Long only.", DESK, ""),
    "nr7_breakout": ("Narrow day breakout", "Yesterday was the narrowest of 7 days and lay inside the day before. The first minute that closes "
                     "above its high or under its low, at most once per side.", DESK, ""),
    "kama_trend": ("Efficient trend 1h (KAMA)", "Kaufman's adaptive average (14, 2, 30) turns on the hour while prices move efficiently (ratio at least 0.3).", DESK, ""),
    "streak_4h": ("Three in a row 4h", "The third 4-hour close in a row above the one before it, or below it. Not the fourth.", DESK, ""),
    "residual_btc": ("Strength against BTC 4h", "What a coin moved in 7 days beyond its usual share of Bitcoin's moves becomes unusually large. "
                     "With that move. Not for BTC. Needs 38 days of candles of the coin and of BTC.", DESK, ""),
    "tsmom_1d": ("Daily momentum", "At 00:00 UTC: the returns of 7, 14 and 28 days, each measured against 30 days of volatility: their mean crosses 0.5.", DESK, ""),
    "camarilla_fade": ("Camarilla fade", "A 15-minute candle goes through the S3 or R3 level of yesterday's range and closes back. Once per side per day, "
                       "not after a close beyond S4 or R4.", DESK, ""),
    "rsi2_pullback": ("RSI(2) pullback 1h", "The 2-hour RSI drops under 10 above the 200-hour average, or rises over 90 under it.", DESK, ""),
    "taker_divergence": ("Order-flow divergence 1h", "A new 24-hour closing high with less net buying than at the high before it, or the mirror at a low: "
                         "against the move. Needs Binance's bought volume.", DESK, ""),
    "vwap_reclaim": ("VWAP band reclaim 15m", "A 15-minute candle goes through the band of 2 deviations around the 24-hour average price by volume, and closes back. "
                     "Not when the band is narrower than three times the costs.", DESK, ""),
    "ichimoku_4h": ("Ichimoku breakout 4h", "The first 4-hour close beyond the cloud, with the short lines and the close of 26 bars ago in agreement.", DESK, ""),
    "funding_extreme": ("Funding extreme", "Funding stands 2.5 deviations from its last 90 payments and the price moved the same way for 24 hours: against it, "
                        "on the hour after the payment.", DESK, ""),
    "outside_bar_4h": ("Outside bar 4h", "A 4-hour candle beyond both ends of the one before it, in the direction it closed.", DESK, ""),
    "session_breakout": ("First-hour breakout", "The first minute between 01:00 and 07:00 UTC that closes outside the first hour of the day. Once per side.", DESK, ""),
    "pivot_fade_4h": ("Swing point fade 4h", "Against a 4-hour high above the 4 candles before and the 2 after it, once those 2 have closed. Mirrored for a low.", DESK, ""),
    "weekend_long": ("Weekend long", "Buys every coin on Friday 16:00 New York time. Long only. The research calls its support weak.", DESK, ""),
    "rsi_divergence": ("RSI divergence 1h", "Price makes a lower low but RSI(14) a higher one (from under 30), or the mirror at a high. "
                       "Known 3 hours after the turn.", DESK, ""),
    "atr_momentum_6h": ("Six-hour momentum with a trailing stop", "Follow a coin that moved more than 10% in a week, with a stop that trails the price. Own stop and exit.", "Rules in our own words after the linked source", "https://arxiv.org/html/2602.11708v1"),
    "max_day_momentum": ("Biggest day of the week", "Each week buy the three coins that had the biggest single up day and sell the three whose best day was smallest. Own stop and exit.", "Rules in our own words after the linked source", "https://link.springer.com/10.1186/s40854-021-00291-9"),
    "daily_ladder": ("Daily breakout with a stop ladder", "Buy a five-day high in a rising market and lift the stop one step for every step of profit. Own stop and exit.", "Rules in our own words after the linked source", "https://www.tradingview.com/script/rnYfjVk4-Daily-Trend-Breakout-R-Ladder-Trail/"),
    "flush_rebound": ("Leverage flush rebound", "Buy after a day on which crowded buyers were forced out: open positions fall sharply while the price falls. Own stop and exit.", "Rules in our own words after the linked source", "https://cryptoquant.com/blog/6b00240125900016f06619dd-Bitcoin-Funding-Rates-and-Open-Interest-How-to-Read-a-Leverage-Flush"),
    "coinbase_extreme": ("Coinbase premium extreme", "Follow American buyers or sellers when the price gap between Coinbase and Binance is extreme. Own stop and exit.", "Rules in our own words after the linked source", "https://cryptoquant.com/blog/6b045e2925900016f066580b-Coinbase-Premium-Index-Explained-How-to-Read-US-Spot-Demand-for-Bitcoin"),
    "crowded_carry_break": ("Crowded funding, then a break down", "When buyers have paid extreme funding for a week and the price then breaks down, go short. Own stop and exit.", "Rules in our own words after the linked source", "https://www.bis.org/publ/work1087.htm"),
    "negative_funding_hold": ("Negative funding month", "Buy when funding has been negative on average for a month: too many are short. Own stop and exit.", "Rules in our own words after the linked source", "https://www.theblock.co/news/markets/2026-05-06-bitcoin-longest-negative-funding-streak-this-decade-k33-flags-short-squeeze-risk-400182"),
    "leverage_buildup_fade": ("Leverage build-up fade", "Go short after a day on which open positions jump while the price does not fall. Own stop and exit.", "Rules in our own words after the linked source", "https://cryptoquant.com/blog/6b00240125900016f06619dd-Bitcoin-Funding-Rates-and-Open-Interest-How-to-Read-a-Leverage-Flush"),
    "premium_stretch": ("Perpetual far from spot", "When the perpetual trades unusually far below spot and starts to come back, buy it; the mirror above spot. Own stop and exit.", "Rules in our own words after the linked source", "https://arxiv.org/html/2212.06888v7"),
    "coinbase_trend": ("Trend with American buying", "Hold Bitcoin only while the trend is up and Coinbase buyers pay more than usual. Own stop and exit.", "Rules in our own words after the linked source", "https://algolab.co.kr/backtest-btc-coinbase-premium"),
    "holiday_drift": ("Before a US holiday", "Buy Bitcoin before a US stock market holiday, but only if it stands at a ten-day high. Own stop and exit.", "Rules in our own words after the linked source", "https://quantpedia.com/surprisingly-profitable-pre-holiday-drift-signal-for-bitcoin/"),
    "monday_asia_trend": ("Monday opening in Asia", "When Tokyo opens on Monday, join the trend of the last two weeks for one day. Own stop and exit.", "Rules in our own words after the linked source", "https://concretumgroup.com/seasonality-in-bitcoin-intraday-trend-trading/"),
    "night_at_high": ("The night after a ten-day high", "Hold Bitcoin only while Wall Street is closed, and only after a ten-day high. Own stop and exit.", "Rules in our own words after the linked source", "https://quantpedia.com/how-to-profitably-trade-bitcoins-overnight-sessions/"),
    "shock_day_follow": ("Follow a shock day", "When today's move is already abnormally large, go with it until the end of the day. Own stop and exit.", "Rules in our own words after the linked source", "https://link.springer.com/article/10.1007/s11408-020-00357-1"),
    "base_break": ("Panic under a base", "Buy when a coin falls 5% through a level from which it bounced before, and sell when it is back at that level. Own stop and exit.", "Rules in our own words after the linked source", "https://www.tradingview.com/script/SDRM0bBY-3C-QFL-Mean-reversal/"),
    "volume_climax": ("Volume climax", "After a huge-volume bar at the end of a fall, buy once the next bar holds its low. Mirror at a top. Own stop and exit.", "Rules in our own words after the linked source", "https://www.tradingview.com/script/bV5x4Wxe-Volume-Climax-Detector-AGPro-Series/"),
    "quiet_range_fade": ("Fade the edges of a quiet market", "In a quiet market without a trend, buy at the lower band and leave at the middle. Own stop and exit.", "Rules in our own words after the linked source", "https://www.tradingview.com/script/Syv6Sd57-BB-Breakout-Momentum-Reversion-Strategies/"),
    "spent_pump_short": ("Short a spent pump", "Sell a coin that shot up on huge volume, once the volume has died and the price is well under its top. Own stop and exit.", "Rules in our own words after the linked source", "https://id.tradingview.com/script/42mquG04-Pump-Reaper-Exhausted-Pump-Short-Indicator/"),
    "month_turn": ("Turn of the month", "Hold Bitcoin from the last day of the month for four days. Own stop and exit.", "Rules in our own words after the linked source", "https://emerald.com/insight/content/doi/10.1108/MF-02-2022-0084/full/html"),
    "funding_breakout": ("Breakout with paid funding", "Buy a 24-hour high while the sellers pay the buyers: the last funding is -0.10% per 8 hours or lower. Own stop and exit.", DESK, ""),
    "bounce": ("Bottom bounce", "Buys when price dips under the low of the last 24 hours and closes back above it. Long only.", DESK, ""),
}
RESEARCH = Path(__file__).with_name("strategy_research.json")
MOST_OWN, MOST_ROUNDS, MOST_SAVED = 100, 5, 1_000_000
DRAFT = "It is not approved as it is now. Approve it first."
PHONE = "Only on the desk PC itself."
PHONE_MAY = ("training", "edit", "duplicate", "build", "claude", "hmm")   # with the settings PIN; the rest reaches Demo and Live, or trusts a script
NOT_BUILT = "Saved, not built yet. A builder must first make an engine strategy of it."
DEMO_NOTE = ("Off: no new Demo entries of this strategy from the next minute. Open positions keep their exits. Live follows this switch only "
             "when it copies a Demo account or runs a Compass round model. A saved LightGBM model or a plain Start on Live does not follow it. "
             "On for Demo never adds to Live what was off when you approved it: that takes a new approval.")
_lock = threading.Lock()


@lru_cache(maxsize=1)
def research() -> List[Dict[str, Any]]:
    try:
        return json.loads(RESEARCH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []   # research notes are not shipped in the clean copy


def _state(root: Path) -> str:
    """What the page saw. A change made on another screen gives another answer."""
    try:
        return choices.digest(choices.load(root))
    except ValueError:
        return ""


# ---------- one strategy ----------
def _package(sid: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """The strategy as it stands now, in the format Export writes and Import reads."""
    if sid in REGISTRY:
        title, about, author, url = WORDS.get(sid, (sid, "", DESK, ""))
        got = {"format": strategy_import.FORMAT, "format_version": 1, "name": title, "description": about, "version": "1", "rules": {"engine": sid},
               "parameters": dict(REGISTRY[sid].defaults), "ranges": {k: list(v) for k, v in REGISTRY[sid].ranges},
               "source": {"kind": "engine", "url": url, "author": author, "licence": ""}}
    else:
        got = dict(entry["package"])
    return {**got, "name": entry.get("title", got["name"]), "description": entry.get("description", got["description"]),
            "parameters": entry.get("parameters", got["parameters"]), "ranges": entry.get("ranges", got["ranges"])}


def _filters(package: Dict[str, Any]) -> List[Dict[str, Any]]:
    return choices.filters(*choices.settings_of({"package": package}))


def _scripts(saved: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """What a builder can still make a strategy of, or made one of: the saved scripts and the researched strategies."""
    own = {sid: {"id": sid, "name": e["title"], "description": e.get("description", ""), **e["script"], "made_ms": e["made_ms"], "archived": bool(e.get("archived"))}
           for sid, e in saved.items() if "script" in e}
    studied = {r["id"]: {**r, "kind": "research", "url": r["links"][0], "author": r["name"], "licence": "Rules in our own words, no code copied", "archived": False} for r in research()}
    return {sid: {**row, "chosen_ms": saved.get(sid, {}).get("chosen_ms")} for sid, row in {**own, **studied}.items()}


def _training(sid: str, entry: Dict[str, Any], saved: Dict[str, Any], frozen: Optional[Dict[str, Any]], approved: frozenset) -> str:
    if entry.get("archived"):
        return "Archived"
    on, base = choices.enabled(sid, entry, approved), choices.base_of(sid, entry)
    if not on:
        return "In the open round, off from the next one" if frozen and sid in frozen else "Off"
    if sid not in REGISTRY and not choices.enabled(base, saved.get(base, {})):
        return f"Waits: switch {WORDS.get(base, (base,))[0]} on too"
    if sid not in REGISTRY:
        return f"On, tested inside {WORDS.get(base, (base,))[0]}"
    return "On, from the next round" if frozen is not None and sid not in frozen else "On"


def _demo_said(sid: str, on: bool, board: Dict[str, Any]) -> str:
    """What the running Demo says it does now, from its own board."""
    if sid not in REGISTRY:
        return "Follows the strategy it was copied from"
    if board.get("switches_unreadable"):
        return "Demo opens nothing new: it cannot read the switches"
    off = board.get("strategies_off")
    if not isinstance(off, list):
        return f"{'On' if on else 'Off'}, once Demo has restarted with this version"
    return "On" if on and sid not in off else "Off" if not on and sid in off else f"{'On' if on else 'Off'} from Demo's next minute"


def live_now(root: Path) -> Optional[Dict[str, Any]]:
    """What the running Live trades, from its own receipt. None: Live does not run. follows: the Demo switches count for its
    new trades too (True, False, or None when that cannot be read). strategies: what it trades, None when it chooses itself.
    kept_out: off when the operator approved it, so a switch alone never brings it back on Live."""
    import runlock
    from tools import live_copy

    root = Path(root)
    if not gear_store.live_running(root):
        return None
    got = {"name": None, "since_ms": None, "follows": None, "strategies": None, "kept_out": []}
    try:
        note = runlock.pid_path("live", root)
        receipt = live_copy.running_choice(root)
        if receipt.get("pid") != int(note.read_text(encoding="utf-8")):
            return got   # the receipt of an earlier start
        got["since_ms"] = int(note.stat().st_mtime * 1000)
        pick, account, kind = receipt["pick"], receipt.get("bundle_account"), receipt["identity"]["kind"]
        got["name"] = pick["name"]
        if account:   # Live opens only what Demo publishes for the account it copies
            key = live_copy.approval_key(account)
            got.update(follows=True, strategies=account.get("strategies") or ([account["strategy"]] if account.get("strategy") in REGISTRY else None))
        elif kind == "model":   # a Compass model reads the same switches itself (compass_live.strategies_off); no other model does
            from engine.decisions import compass_live

            key = pick["model"]
            got.update(follows=compass_live.is_publication(key), strategies=pick.get("strategies"))
        elif "variant_id" not in pick:   # Live's own configured strategies
            return {**got, "follows": False}
        else:
            return got
        got["kept_out"] = sorted(live_copy.approved_off(root).get(key, ()))
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        got["follows"] = None
    return got


def ask(name: str, sid: str, on: bool, live: Optional[Dict[str, Any]]) -> str:
    """The question before a change that switches a strategy for Demo: what it does to Live, which trades real money."""
    demo = f"Demo {'may open' if on else 'opens no'} new {name} trades from its next minute."
    keep = "Open trades stay open and keep their exits and stops, in Demo and on Live."
    said = "Live is not running now. Started on a Demo account or a Compass model that trades it, Live follows this switch too."
    if live is not None:
        what, mine = f'"{live["name"]}"', live["strategies"] is None or sid in live["strategies"]
        if live["follows"] is None:
            said = f"LIVE, REAL MONEY: Live is running, but this page cannot read what it trades. It may {'open' if on else 'stop opening'} new {name} trades too."
        elif not live["follows"]:
            said = f"Live runs {what}, which does not follow this switch. Nothing changes on Live."
        elif not mine:
            said = f"Live follows {what}, which does not trade {name}. Nothing changes on Live."
        elif on and sid in live["kept_out"]:
            said = f"Live follows {what}. {name} was off when you approved that, so Live still leaves it out until you approve again."
        else:
            when = "" if live["strategies"] else f" where that account would choose {name}"
            said = f"LIVE, REAL MONEY: Live follows {what} now. Live {'may open' if on else 'stops opening'} new {name} trades too{when}, from the next minute."
    return f"Switch {name} {'on' if on else 'off'} for Demo?\n\n{demo}\n\n{said}\n\n{keep}"


def _row(sid, entry, saved, frozen, demo, latest, approved, board, origin, live) -> Dict[str, Any]:
    package, engine = _package(sid, entry), sid in REGISTRY
    base = choices.base_of(sid, entry)
    spec = REGISTRY.get(base)
    return {"id": sid, "name": package["name"], "description": package["description"], "version": package["version"], "source": origin or package["source"],
            "engine": engine, "approved": bool(entry.get("licence_ok")) if origin else engine or sid in approved, "licence_ok": entry.get("licence_ok"), "archived": bool(entry.get("archived")),
            "training": choices.enabled(sid, entry, approved), "training_said": _training(sid, entry, saved, frozen, approved),
            "demo": (on := engine and choices.enabled(sid, entry, switch="demo")), "demo_said": _demo_said(sid, on, board), "parameters": package["parameters"], "ranges": package["ranges"],
            "exits": [spec.reference, *(e for e in spec.exits if e != spec.reference)] if spec else [], "needs": list(spec.needs) if spec else [],
            "base": base, "default_parameters": dict(spec.defaults) if engine else entry["package"]["parameters"],
            "default_ranges": dict(spec.ranges) if engine else entry["package"]["ranges"],
            # the Demo switch, and the archive that switches it as well: asked first, because Live may follow
            "ask": ask(package["name"], sid, not on, live) if engine else None,
            "ask_archive": ask(package["name"], sid, bool(entry.get("archived")), live)
            if engine and choices.enabled(sid, {**entry, "archived": False}, switch="demo") else None,
            "results": {"demo": demo.get(base) if engine else None, "round": latest.get(base) if engine else None,
                        "why": None if engine else f"Counted inside {WORDS.get(base, (base,))[0]}: a round tests it as extra settings of that strategy."
                        if sid in approved else "It is not approved, so it never ran."}}


# ---------- results, from the records only ----------
def _board(lab: Path) -> Dict[str, Any]:
    try:
        got = json.loads((lab / "board.json").read_bytes())
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _demo(board: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Closed paper trades per strategy, over the Demo accounts on the board now."""
    accounts = board.get("accounts")
    out: Dict[str, Dict[str, Any]] = {}
    for row in accounts if isinstance(accounts, list) else ():
        if not isinstance(row, dict) or not isinstance(row.get("strategy"), str) or any(type(row.get(k)) not in (int, float) for k in ("trades", "wins", "net_closed", "worst")):
            continue
        got = out.setdefault(row["strategy"], {"accounts": 0, "trades": 0, "wins": 0, "net": 0.0, "worst": 0.0})
        got.update(accounts=got["accounts"] + 1, trades=got["trades"] + row["trades"], wins=got["wins"] + row["wins"],
                   net=got["net"] + row["net_closed"], worst=max(got["worst"], row["worst"]))
    return out


def _arm(got: Any) -> Dict[str, Any]:
    return {k: got.get(k) for k in ("trades", "win_rate", "total_bps", "mean_bps", "weekly_drawdown_bps")} if isinstance(got, dict) else {}


def _taught(report: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
    """The model's own exam trades of one strategy, and what all its signals of the old years made."""
    from engine.learning.lessons import setting_said

    name, winners = action["strategy"], (report.get("lessons") or {}).get("winners")
    got = ((report.get("exam") or {}).get("strategies") or {}).get(name)
    result = {"trades": got["trades"], "win_rate": got["won"] / got["trades"], "total_bps": got["net_bps"], "mean_bps": got["net_bps"] / got["trades"]} if got else {}
    return {"parameters": action["parameters"], "exits": action["allowed_exits"], "status": None, "reason": None if got else "the model took no trade of it",
            **({"chosen": [f"{row['regime']}: {setting_said(row)}" for row in winners["list"] if row["strategy"] == name]} if winners else {}),
            "result": _arm(result), "reference": {}, "old": ((report.get("lessons") or {}).get("strategies") or {}).get(name),
            "stays_out": [row["regime"] for row in report.get("applied_exit_findings") or () if row["strategy"] == name]}


@lru_cache(maxsize=16)
def _report(folder: Path, pin: str) -> Dict[str, Any]:
    """One completed round's own report, checked against its completion marker (pin)."""
    report = _compass_receipt(folder / "report.json", COMPASS_REPORT_BYTES, checksum=pin)
    if report.get("round_id") != folder.name:
        raise ValueError("another round's report")
    scored, tuning = report["performance"], report.get("tuning")   # Older rounds reported per-strategy settings.
    strategies = {}
    if "engine_exam" in report:
        from dashboard.live_view import model_exam

        exam = model_exam(folder.parents[3], folder.name, report=report)
        for sid, trades, won, unit_total in exam.get("picked", []):
            if sid in REGISTRY and trades:
                # The existing view normalizes each trade to 100. Share only a per-trade rate.
                strategies[sid] = {"parameters": {}, "exits": [], "status": "Exam",
                                   "result": _arm({"trades": trades, "win_rate": won / trades,
                                                   "total_bps": unit_total * 100, "mean_bps": unit_total * 100 / trades}),
                                   "reference": {}}
        return {"round_id": folder.name, "completed_ms": report["completed_ms"], "window": report["windows"]["evaluation"],
                "verdict": scored["verdict"], "model": scored["model"], "reference": scored["fixed_reference"],
                "strategies": strategies, "excluded": {}}
    for action in report["actions"]:
        if tuning is None:
            strategies[action["strategy"]] = _taught(report, action)
            continue
        got = tuning["evaluation"].get(action["strategy"]) or {}
        strategies[action["strategy"]] = {
            "parameters": action["parameters"], "exits": action["allowed_exits"], "status": got.get("status"), "reason": got.get("reason"),
            "result": _arm(got.get("candidate")), "reference": _arm(got.get("control"))}
    return {"round_id": report["round_id"], "completed_ms": report["completed_ms"], "window": report["windows"]["evaluation"],
            "verdict": scored["verdict"], "model": scored["model"], "reference": scored["fixed_reference"], "strategies": strategies,
            "excluded": tuning["excluded"] if tuning else {name: row["why_not"] for name, row in report["strategies_learned"].items() if row.get("why_not")}}


def _rounds(root: Path) -> Dict[str, Any]:
    done, broken = [], 0
    for path in (root / "logs" / "training" / "compass").glob("*/completed.json"):
        try:
            marker, folder = json.loads(path.read_bytes()), path.parent.resolve()
            if (marker["schema"] != 1 or marker["round_id"] != folder.name or type(marker["completed_ms"]) is not int or marker["completed_ms"] <= 0
                    or not re.fullmatch(r"[a-f0-9]{64}", marker["report_sha256"])):
                raise ValueError("not a completion marker")
            done.append((marker["completed_ms"], folder, marker["report_sha256"]))
        except (OSError, ValueError, KeyError, TypeError):
            broken += 1
    out = []
    for completed, folder, pin in sorted(done, reverse=True)[:MOST_ROUNDS]:
        try:
            got = _report(folder, pin)
            if got["completed_ms"] != completed:
                raise ValueError("another completion")
            out.append(got)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            broken += 1
    return {"rows": out, "unreadable": broken}


def _open_round(root: Path) -> Optional[Dict[str, Any]]:
    """What a started, unfinished round froze. A round whose own code copy knows no choice uses every strategy; one whose
    code does, but whose choice is missing or wrong, will stop when it goes on."""
    resume = auto_train._read(auto_train.status_file(root)).get("resume")
    if not isinstance(resume, dict) or not resume.get("compass_id"):
        return None
    got = {"round_id": str(resume["compass_id"]), "strategies": dict.fromkeys(REGISTRY), "own_choice": False, "damaged": False}
    copy = frozen_round.checkpoint_copy(root, {"resume": resume})
    try:
        reads = copy is not None and b"strategy_choices" in (copy / "engine" / "learning" / "compass_round.py").read_bytes()
    except OSError:
        reads = False
    if reads or "strategies" in resume:
        try:
            receipt = json.loads((root / "logs" / "training" / "compass" / got["round_id"] / choices.RECEIPT).read_bytes())
            good = list(choices.registry(resume.get("strategies"))) and receipt["strategies"] == resume["strategies"]
        except (OSError, ValueError, KeyError, TypeError):
            good = False
        got.update(strategies=resume["strategies"] if good else {}, own_choice=bool(good), damaged=not good)
    return got


def count(root: Path) -> int:
    """How many strategies the desk has: the Library without its archive (Home's Strategies card)."""
    saved = choices.load(root)
    return sum(not saved.get(sid, {}).get("archived") for sid in {*REGISTRY, *(sid for sid, entry in saved.items() if "package" in entry)})


def view(root: Path, lab: Path) -> Dict[str, Any]:
    root = Path(root)
    seen, board = _state(root), _board(Path(lab))
    try:
        saved, error = choices.load(root), None
        approved = choices.approvals(root, saved)
    except ValueError as problem:
        saved, approved, error = {}, frozenset(), str(problem)
    opened, rounds, demo = _open_round(root), _rounds(root), _demo(board)
    latest = rounds["rows"][0]["strategies"] if rounds["rows"] else {}
    frozen = opened["strategies"] if opened else None
    scripts, live = _scripts(saved), live_now(root)
    rows = [_row(sid, saved.get(sid, {}), saved, frozen, demo, latest, approved, board, scripts.pop(choices.BUILT_FROM.get(sid), None), live)
            for sid in (*REGISTRY, *(s for s in saved if "package" in saved[s]))]
    try:
        coming = choices.chosen(saved, approved) if not error else {}
        tests = sum(len(list(spec.options())) for spec in choices.registry(coming).values()) if coming else 0
    except ValueError as problem:
        coming, tests, error = {}, 0, str(problem)
    from engine.market.binance_candles import listed
    from engine.market.download_binance import SYMBOLS

    public_symbols = {symbol for symbol, dates in listed(root / "data" / "klines").items()
                      if re.fullmatch(r"[A-Z0-9]{1,14}USDT", symbol) and isinstance(dates, list)
                      and len(dates) == 2 and all(type(at) is int and at > 0 for at in dates)}
    share = {"symbols": sorted(set(SYMBOLS) | public_symbols),
             "version": Path(__file__).with_name("release.txt").read_text(encoding="utf-8").strip(),
             "strategies": {sid: WORDS.get(sid, (sid,))[0] for sid in REGISTRY}}
    return {"seen": seen, "error": error, "rows": rows, "defaults": dict(choices.DEFAULTS),
            "share": share, "hmm": choices.training_on(root, choices.HMM), "claude": choices.claude_on(root),
            "training_defaults": {"hmm": choices.training_default(choices.HMM), "claude": choices.training_default(choices.CLAUDE)},
            "scripts": list(scripts.values()), "not_built": NOT_BUILT,
            "next": {"strategies": list(coming), "tests": tests, "budget": TRIALS}, "open": opened, "rounds": rounds["rows"], "unreadable": rounds["unreadable"],
            "demo_note": DEMO_NOTE, "most_text": strategy_import.MOST_TEXT,
            "no_demo": None if demo else "Demo's board has no closed trade record that can be read here."}


def export(root: Path, sid: str) -> Dict[str, Any]:
    entry = choices.load(root).get(sid, {})
    if sid not in REGISTRY and "package" not in entry:
        raise Refused("Unknown strategy.", 404)
    return _package(sid, entry)


# ---------- one change ----------
def change(root: Path, body: Any, *, who: str, local: bool) -> str:
    """Check, audit and save one change. Returns what happens next."""
    root, now = Path(root), int(time.time() * 1000)
    if not isinstance(body, dict) or not isinstance(body.get("action"), str) or not isinstance(body.get("id", ""), str):
        raise Refused("Invalid request.")
    action, sid = body["action"], body.get("id", "")
    if not local and action not in PHONE_MAY:
        raise Refused(PHONE, 403)
    with _lock:
        if action == "restart":
            return _restart(root, who)
        if body.get("seen") != _state(root):
            raise Refused("The strategies were changed on another screen. Look again, then repeat your change.", 409)
        try:
            saved = choices.load(root)
        except ValueError as error:
            raise Refused(str(error), 409) from None
        if action in ("claude", "hmm"):
            choice, title = (choices.HMM, "HMM") if action == "hmm" else (choices.CLAUDE, "Claude")
            on = choices.training_default(choice) if body.get("reset") is True else body.get("on")
            if type(on) is not bool:
                raise Refused(f"Choose {title} on or off.")
            with gear_store.logged(root, who, "strategy", title, choices.training_on(root, choice), on, "action"):
                choices.save(root, {**saved, choice: {"training": on}}, who=who, now_ms=now)
            return "Saved. The change counts from the next training."
        entry = dict(saved.get(sid, {}))
        script = _scripts(saved).get(sid)
        if action != "import" and sid not in REGISTRY and "package" not in entry and not script:
            raise Refused("Unknown strategy.", 404)
        if script and action != "build" and ("script" not in entry or action not in ("archive", "restore", "edit")):
            raise Refused(NOT_BUILT, 409)
        name = script["name"] if script else _package(sid, entry)["name"] if action != "import" else ""
        try:
            approved = choices.approvals(root, saved)
            sid, entry, said, after, approve = _apply(action, sid, entry, body, name, now, who, sid in approved)
            approve = approve and local   # another device never approves anything, a copy of approved rules included
            saved = {**saved, sid: entry}
            choices.chosen(saved, approved | ({sid} if approve else set()))   # the next round must be able to start with this
        except ValueError as error:
            raise error if isinstance(error, Refused) else Refused(str(error)) from None
        if sum(len(e["script"]["text"]) for e in saved.values() if "script" in e) > MOST_SAVED:   # Demo reads the file every minute
            raise Refused(f"All saved scripts together may hold {MOST_SAVED:,} characters.", 409)
        if sum("package" in e or "script" in e for e in saved.values()) > MOST_OWN:
            raise Refused(f"At most {MOST_OWN} copies, imports and saved scripts.", 409)
        with gear_store.logged(root, who, "strategy", (_scripts(saved).get(sid) or _package(sid, entry))["name"], None, said, "action"):
            choices.save(root, saved, approve=sid if approve else None, who=who, now_ms=now)
    return after


def _restart(root: Path, who: str) -> str:
    """Only when the choices are lost or damaged: the operator starts again from the engine's own list, knowingly."""
    try:
        choices.load(root)
    except ValueError:
        pass
    else:
        raise Refused("The strategy choices are readable. There is nothing to start again.", 409)
    journal, aside = root / choices.JOURNAL, root / choices.JOURNAL.with_name(f"strategies.journal-{int(time.time())}.old")
    with gear_store.logged(root, who, "strategy", "All strategies", None, "started again from the engine's own list", "action"):
        if journal.exists():
            journal.replace(aside)   # kept, never deleted
        choices.save(root, {}, who=who)
    return "Started again: every engine strategy has its own default. Copies, imports and saved scripts have to be made again. Check the switches now."


def _apply(action, sid, entry, body, name, now, who, approved):
    """(id, new entry, audit words, answer, approved with this) of one action."""
    engine = sid in REGISTRY
    coming = "It counts from the next training round. The open round keeps its own list."
    if action in ("training", "demo"):
        on = body.get("on")
        if type(on) is not bool:
            raise Refused("Choose on or off.")
        if entry.get("archived"):
            raise Refused(f"Restore {name} first.", 409)
        if action == "demo" and not engine:
            raise Refused("A copy has no Demo switch: Demo follows the strategy it was copied from.", 409)
        if on and not (action == "training" or entry.get("licence_ok") if sid in choices.BUILT_FROM else engine or approved and choices.base_of(sid, entry)):
            raise Refused(DRAFT, 409)
        entry[action] = on
        return sid, entry, f"{action.title()} {'on' if on else 'off'}", DEMO_NOTE if action == "demo" else f"Saved. {coming}", False
    if action in ("archive", "restore"):
        entry["archived"] = action == "archive"
        return sid, entry, "archived" if entry["archived"] else "restored", ("Archived. Its history stays. " if entry["archived"] else "Restored with its earlier choices. ") + ("" if "script" in entry else coming), False
    if action == "edit":
        fields = body.get("fields")
        if not isinstance(fields, dict) or not fields or fields.keys() - {"title", "description", "parameters", "ranges"}:
            raise Refused("Nothing to change.")
        for key, value in fields.items():
            if value is None and key in ("parameters", "ranges"):
                entry.pop(key, None)
            else:
                entry[key] = strategy_import.words(value, "Name" if key == "title" else "Description", 60 if key == "title" else 1000, need=key == "title") if key in ("title", "description") else value
        if choices.base_of(sid, entry):
            _filters(_package(sid, entry))
        elif fields.keys() & {"parameters", "ranges"}:
            raise Refused(NOT_BUILT, 409)
        return sid, entry, "changed " + ", ".join(sorted(fields)), "Saved. " + ("" if not fields.keys() & {"parameters", "ranges"} else coming if engine else "Its settings changed, so it needs your approval again."), False
    if action == "duplicate":
        package = _package(sid, entry)
        source = package["source"]
        if source["kind"] == "engine":
            source = {**source, "kind": "copy"}
        new = {"package": {**package, "name": f"{package['name'][:55]} copy", "source": source}, "made_ms": now}
        ready = engine or approved   # the engine's own rules, or a strategy approved just as it is
        if ready:
            new["licence_ok"] = entry.get("licence_ok") or {"at_ms": now, "who": who, "licence": "the engine's own rules"}
        return f"own_{uuid.uuid4().hex[:12]}", new, f"copy of {name}", "Copied. It is off. After you change its settings, approve it and switch it on.", ready
    if action == "import":
        new = {**strategy_import.read(body.get("kind"), body.get("text"), **{k: body.get(k) for k in ("title", "url", "author", "licence")}), "made_ms": now}
        if "script" in new:
            return f"own_{uuid.uuid4().hex[:12]}", new, f"{new['script']['kind']} script saved as text", "Saved as text. Press Build this when a builder should make it.", False
        if not choices.base_of("", new):
            raise Refused("The engine has no strategy with this name.")
        _filters(new["package"])
        return f"own_{uuid.uuid4().hex[:12]}", new, "imported from Compass JSON", "Imported. It is off: approve it before you switch it on.", False
    if action == "build":
        if engine or "package" in entry:
            raise Refused("The engine already has this strategy.", 409)
        if type(on := body.get("on")) is not bool:
            raise Refused("Choose on or off.")
        entry.pop("chosen_ms", None)
        return sid, {**entry, "chosen_ms": now} if on else entry, "Build this" if on else "Build this taken back", (
            "Marked for a builder. Nothing is built or switched on by itself." if on else "No longer marked for a builder."), False
    if action == "approve":
        if engine and sid not in choices.BUILT_FROM:
            raise Refused("The engine's own strategies need no approval.", 409)
        if not choices.base_of(sid, entry):
            raise Refused(NOT_BUILT, 409)
        _filters(_package(sid, entry))
        licence = strategy_import.words(body.get("licence"), "Licence", need=True)
        entry["licence_ok"] = {"at_ms": now, "who": who, "licence": licence}   # an approval never switches anything on by itself
        if engine:   # rounds learn from it without a press; this is for accounts of its own
            return sid, entry, f"approved, licence confirmed: {licence}", "Approved. In Demo it is still off: switch it on there. Live is not touched.", False
        entry["training"] = False
        return sid, entry, f"approved for Training, licence confirmed: {licence}", "Approved, with the settings it has now. It is still off: switch it on for the next round. Live is not touched.", True
    raise Refused("Unknown action.")
