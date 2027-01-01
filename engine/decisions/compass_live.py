"""Adapt one owner-selected Compass publication to the existing protected Live order path."""

import json
import re
import sqlite3
import time
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from config import ConfigError, EXIT_KEYS, EXIT_RULES
from engine.decisions import approved as approvals, engine_policy, round_decision
from engine.demo import compass_journal, places, round_accounts
from engine.learning import exit_evidence, manifest, paper_experiments
from engine.market.feature_hours import base_of
from engine.market.feature_live import OTHER_CONTRACT
from engine.risk import limits
from engine.risk.risk import stop_distances
from engine.strategies import compass_signals
from engine.strategies.analyst import Analyst, AnalystConfig
from tools.paths import BOT as ROOT


KIND = "compass"
MINUTE = 60_000
HOUR = 60 * MINUTE
DEMO_QUIET_MS = 30_000   # Demo's loop writes its board every few seconds
LONGEST_HOLD = 336 * HOUR   # BLOCKS section 6
ENGINE_CODE = ("engine/decisions/compass_live.py", "engine/decisions/engine_closes.py", "engine/decisions/engine_papers.py", "engine/decisions/approved.py", "engine/decisions/engine_policy.py",
               "engine/decisions/evidence.py", "engine/decisions/portfolio.py", "engine/demo/adaptive_book.py", "engine/demo/paper_lab.py", "engine/backtest/engine.py")   # what decides and carries out an engine model's trade
MONTH_BY_ITSELF = True   # Live switches to the next monthly list when it becomes available.
NEW_MONTH = ("At a new month Live goes on with the new list by itself." if MONTH_BY_ITSELF else
             "At a new month Live opens nothing new until you press Go Live again; open trades are looked after.")
CROSSES = {"ema", "ema5"}
ORDER_EXIT_KEYS = {*EXIT_KEYS, "time_exit_skip_if_trailing"}


def is_publication(ident):
    return isinstance(ident, str) and Path(ident).parts[:-1] == round_accounts.HOME.parts


@lru_cache(maxsize=1)
def implementation():
    from engine.decisions import assist, strategy_selector
    from engine.learning import compass_cmom, exit_choice, strategy_registry
    from engine.market import live_inputs, new_inputs
    from engine.risk import risk
    from engine.strategies import analyst, b275_strategies, model_entries, new_rules, opposite_exit, scanner_analyst
    from tools.live_shadow import _lab

    lab = _lab()
    files = [Path(m.__file__) for m in (assist, strategy_selector, round_decision, exit_choice, exit_evidence,
                                        compass_cmom, strategy_registry, paper_experiments, round_accounts, live_inputs,
                                        analyst, b275_strategies, compass_signals, model_entries, opposite_exit, scanner_analyst, risk, new_rules, new_inputs)]
    # The compatibility forwarder is not the implementation running Demo.
    files.extend([Path(lab.round_opportunity.__code__.co_filename), Path(__file__)])
    return manifest.digest([manifest.sha256(path) for path in files])


def _validate(saved):
    from lightgbm.basic import LightGBMError

    from engine.decisions.strategy_selector import load_round
    from engine.learning.strategy_registry import DEFAULTS, REGISTRY, fits, native

    if engine_policy.is_engine(saved["policy"]):   # its lines carry their own entry, stop and exit; Demo works them out
        if not 0 < saved["policy"]["cutoff_ms"] <= saved["completed_ms"] or type(saved["position_limit"]) is not int or saved["position_limit"] <= 0:
            raise ValueError("invalid round boundaries or position limit")
        return engine_policy.load(saved["policy"])
    policy, signal, recipes = (saved[name] for name in ("policy", "signal_recipe", "exit_recipes"))
    times = (policy["validation_start_ms"], policy["cutoff_ms"], saved["completed_ms"])
    if (any(type(t) is not int for t in times) or not 0 < times[0] < times[1] <= times[2]
            or type(saved["position_limit"]) is not int or saved["position_limit"] <= 0):
        raise ValueError("invalid round boundaries or position limit")
    analyst = AnalystConfig(**signal["analyst"])
    fields = {"analyst", "window", "cost_bps"}
    if "entry_contract" in signal and signal["entry_contract"] == compass_signals.VERSION:
        fields.add("entry_contract")
    if (set(signal) != fields or type(signal["window"]) is not int
            or any(type(getattr(analyst, k)) is not t for k, t in (
                ("range_bars", int), ("volume_lookback", int), ("sentiment_enabled", bool)))
            or not 0 < min(analyst.range_bars, analyst.volume_lookback)
            or any(round_decision.number(value) is None for key, value in vars(analyst).items() if key != "sentiment_enabled")
            or not max(60, analyst.range_bars + 1, analyst.volume_lookback + 1) <= signal["window"] < 300
            or round_decision.number(signal["cost_bps"]) is None or signal["cost_bps"] < 0):
        raise ConfigError("The frozen Compass signal recipe is unsupported.")
    finding_fields = {"kind", "verdict", "available_ms", "regime", "control_exit", "strategy", "settings_id", "result_id"}
    findings = policy["exit_findings"]
    if not isinstance(findings, list) or any(
            not isinstance(finding, dict) or not finding_fields <= finding.keys()
            or type(finding["available_ms"]) is not int or finding["available_ms"] >= policy["cutoff_ms"]
            or finding["verdict"] != "validated" for finding in findings):
        raise ValueError("missing frozen Compass findings")
    approved = round_accounts._frozen_exits(policy)
    if approved.keys() != recipes.keys():
        raise ConfigError("The publication does not contain every frozen Compass exit.")
    for name, recipe in recipes.items():
        if native(name):
            if recipe != approved[name]:
                raise ConfigError("The published native exit planner differs from the Live implementation.")
            continue
        if (recipe["exit_rule"] != approved[name]["exit_rule"] or recipe["exit_rule"] not in EXIT_RULES
                or recipe["stop_mode"] != "atr" or type(recipe["atr_period"]) is not int
                or not 0 < recipe["atr_period"] < 299
                or not 0 <= (recipe.get("sr_lookback") or 0) < 300
                or round_decision.number(recipe["initial_stop_pct"]) is None or recipe["initial_stop_pct"] <= 0):
            raise ConfigError(f"Compass exit {name} has no supported protected Live execution.")
        if recipe["atr_bar"] == "auto":
            frames = {arm["atr_bar"] for arm in recipe["auto_rules"]}
        else:
            frames = {recipe["atr_bar"]}
        if not frames or not frames <= {"1m", "5m", "15m", "1H"}:
            raise ConfigError(f"Compass exit {name} uses an unsupported ATR timeframe.")
    for action in policy["actions"]:
        strategy, params, exits, control = (action[k] for k in ("strategy", "parameters", "allowed_exits", "control_exit"))
        if strategy not in REGISTRY or not fits(strategy, exits):
            raise ConfigError(f"Compass strategy {strategy} has no supported Live signal and exit.")
        if (action["settings_id"] != manifest.digest([strategy, params])
                or not params.keys() <= dict(DEFAULTS).keys()
                or any(round_decision.number(v) is None or v < 0 for k, v in params.items()
                       if k != "max_range_bps" or v is not None)):
            raise ConfigError(f"Compass strategy {strategy} has invalid frozen settings.")
        if exit_evidence.ALTERNATE in exits and not exit_evidence.offered(strategy, control):
            raise ConfigError("The Compass automatic target requires its published matched-stop control.")
    text = policy["model_text"]
    if not any(line.split()[:1] == ["objective=regression"] for line in text.split("\n", 16)[:16]):
        raise ConfigError("The Compass model does not predict net basis points.")
    try:
        return load_round(policy)
    except LightGBMError as error:
        raise ConfigError("LightGBM could not read the completed Compass model.") from error


@lru_cache(maxsize=4)
def _load(path, publication):
    saved = round_accounts.read(path)
    if saved["policy_hash"] != publication:
        raise ConfigError("The Compass publication changed. Review it again before Live Start.")
    return saved, _validate(saved)


def resolve(root, ident, profile, month=None):
    """Return both the dashboard approval and the exact verified inference runtime. month: the one that was chosen, of a model that goes on learning; None: its newest."""
    relative = Path(ident)
    if (not is_publication(ident) or relative.is_absolute() or relative.as_posix() != ident
            or not re.fullmatch(r"[a-f0-9]{20}\.json", relative.name)):
        raise ConfigError("Invalid Compass publication location.")
    if not profile["multi_market"] or profile["entry"] != "market":
        raise ConfigError("Compass needs multi-market Live with market entry.")
    if profile["opposite"]:
        raise ConfigError("The configured opposite-signal exit conflicts with the published Compass exits.")
    path = root / relative
    try:
        saved = round_accounts.read(path)
        if saved["completed_ms"] > int(time.time() * 1000):
            raise ValueError("publication is from the future")
        publication = saved["policy_hash"]
        loaded = _load(path, publication)
        engine = engine_policy.is_engine(saved["policy"])
        code = manifest.digest([manifest.sha256(ROOT / file) for file in ENGINE_CODE]) if engine else implementation()
    except (AttributeError, ImportError, OSError, TypeError, ValueError, KeyError, RuntimeError) as error:
        raise ConfigError("The completed Compass publication could not be verified and loaded.") from error
    from engine.learning.lessons import model_said

    policy = saved["policy"]
    if engine:
        from engine.decisions import engine_papers

        try:
            month, policy = engine_papers.month(root, saved, month)
            won = engine_papers.papers(root, saved, month, policy)
        except engine_papers.NoPapers as error:
            raise ConfigError(f"This model cannot go on Live: {error}.") from error
        return {"model": ident, "file": ident, "label": saved["account"], "kind": KIND, "engine": True, "champion": None,
                "version": manifest.digest([publication, code, policy["model_version"]]), "publication": publication, "implementation": code,
                "model_version": policy["model_version"], "month": month, "manual_profile": profile,
                "position_limit": min(limits.MAX_OPEN, saved["position_limit"]),   # Respect the position limit stored with the selected model.
                "papers": won,
                "accounts": [saved["account"]], **engine_said(policy, profile.get("stop_limit"))}, ({**saved, "policy": policy, "month": month}, loaded[1])
    pick = {"model": ident, "file": ident, "label": saved["account"], "kind": KIND, "champion": None,
            "version": manifest.digest([publication, code]), "publication": publication, "implementation": code,
            "model_version": policy["model_version"], "manual_profile": profile, "position_limit": saved["position_limit"],
            "strategies": sorted({a["strategy"] for a in policy["actions"]}), "accounts": [saved["account"]],
            "exits": sorted(saved["exit_recipes"]), **model_said(policy, profile.get("stop_limit"))}   # strategies: the candles it reads. lines: what it can trade
    return pick, loaded


def _line_said(line):
    return f"{line['strategy']} {line['exit']} ({line['scope']['market']}, {line['scope']['coins']}; {line['level']})" + (f". Not on Live: {why}" if (why := approvals.not_live(line)) else "")


def engine_said(policy, stop_limit=None):
    """What an engine model trades and what the owner must know of it, in plain words, before he types LIVE."""
    lines = policy["approved"]["lines"]
    luck = sum(line["level"] == approvals.BEST for line in lines)
    said = [f"WARNING: {luck} of its {len(lines)} lines are \"best, not proven\": they were the best of very many tries, and that can be luck."] if luck else []
    said.append("Live follows this model's trades in Demo: it can miss an entry, and it can leave later than Demo. While Demo is off Live opens nothing.")
    if stop_limit is not None and stop_limit < 0.06:
        said.append(f"Live refuses a trade whose planned stop is wider than {stop_limit * 100:.4g}%, so it may trade less than Demo.")
    return {"strategies": sorted({line["strategy"] for line in lines}), "exits": sorted({line["exit"] for line in lines}),
            "lines": [_line_said(line) for line in lines], "warning": " ".join(said)}


def engine_list(loaded):
    """The approved list of the engine model Live runs, or None: it runs none."""
    saved = loaded[0] if loaded else None
    return saved["policy"]["approved"] if isinstance(saved, dict) and engine_policy.is_engine(saved["policy"]) else None


def decided_by(saved, border):
    """The policy of the month in which Demo opened a trade, when that is the chosen one or Live goes on by itself. ValueError: Live does not follow it."""
    from engine.decisions import engine_papers

    if border == saved.get("month"):
        return saved["policy"]
    if saved.get("month") and type(border) is int and border < saved["month"]:   # never back to a list from before the chosen one
        raise ValueError("Demo still decides with the list of the month before the one chosen for Live. Demo takes the new list over at midnight UTC")
    if MONTH_BY_ITSELF and saved.get("month") and type(border) is int:
        return engine_papers.month(ROOT, saved, border)[1]
    raise ValueError("Demo decides with the list of another month than the one chosen for Live. After a new month press Go Live again; Demo takes a new list over at midnight UTC")


def month_over(root, run):
    """What the page says beside a chosen model once Demo has a newer month for it, or None."""
    from engine.decisions import engine_papers

    try:
        over = not MONTH_BY_ITSELF and run.get("month") and engine_papers.newest(root, _engine_id(run)) > run["month"]
    except (OSError, ValueError):
        return None   # its own check says what is wrong
    return "A new month's list is there: Live opens nothing new until you press Go Live again. Open trades are looked after, also after a restart." if over else None


def _engine_id(pick):
    return Path(pick["model"]).stem


def _engine_account(pick, book=None):
    """The Demo account that trades this very publication; None: it is not there. book: a verified one, else the one Demo published last."""
    from tools import live_copy

    accounts = {a["name"]: a for a in book["accounts"]} if book else live_copy.accounts(ROOT / "logs" / "paper_lab")
    account = accounts.get(pick["label"])
    return account if account and (account.get("experiment_id"), account.get("experiment_hash")) == (_engine_id(pick), pick["publication"]) else None


def _trading(account):
    """Whether Demo's account opens trades. One with a position nobody can watch any more (engine_broken) opens nothing on Live."""
    return bool(account and places.active([account]) and not account.get("engine_broken"))


def _engine_decisions(pick, cutoff):
    """What Demo decided at this hour, once it is on file. Demo saves its book first, so the trades stand in the book by then. Raises when one record of this account and
    hour, also a close of one of its trades, can not be read: then nothing of the hour is taken."""
    from engine.decisions import engine_closes as written

    rows = compass_journal.whole_hour(ROOT / "logs" / "paper_lab" / "decisions" / f"{_engine_id(pick)}.jsonl", cutoff)
    for made in rows:
        if made.get("fill") == "paper":
            written.readable(ROOT, f"{_engine_id(pick)}:{cutoff}:{made.get('inst')}")
    return rows


def demo_quiet(now):
    """Why Demo does not count as running now, or None. Its lock alone says only that a process lives, so its loop must have written the board too."""
    from engine.core import runlock
    from engine.core.state import read_json_object

    lock = runlock.lock_path("demo", ROOT)
    if not lock.exists() or not runlock.is_locked(lock):
        return "Demo is not running"
    seen = (read_json_object(ROOT / "logs" / "paper_lab" / "board.json") or {}).get("last_ms")
    if type(seen) is not int or not -5_000 <= now - seen <= DEMO_QUIET_MS:
        return "Demo has shown no sign of life for more than 30 seconds"
    return None


def _demo_book(cutoff, now):
    """Demo's newest book with its checksum, saved after this hour began: never an older copy that was put back. ValueError with the reason."""
    from tools import paper_book

    if why := demo_quiet(now):
        raise ValueError(why)
    try:
        book, saved_ms, _ = paper_book.load(ROOT / "logs" / "paper_lab" / "lab.json")
    except paper_book.BookError as error:
        raise ValueError(f"Demo's book can not be verified: {error}") from error
    if book is None or type(saved_ms) is not int or not cutoff <= saved_ms <= now + 5_000:
        raise ValueError("Demo's book is older than this hour's decision")
    return book


def _there(pick, cutoff):
    try:
        return bool(_engine_decisions(pick, cutoff))
    except (OSError, sqlite3.Error, ValueError):
        return False   # Demo may be writing: asked again within the minute


def engine_wait(desk, cutoff):
    """At a whole hour Demo decides some twenty seconds after it: wait for that within this minute. Live's monitor goes on on its own thread."""
    if cutoff % HOUR:
        return
    account = _engine_account(desk.pick)
    if not _trading(account):
        desk.logger.log("RISK", "compass_decision_wait", cutoff_ms=cutoff, reason="Demo's account of this model is not trading now")
        return
    while not _there(desk.pick, cutoff):
        if time.time() * 1000 >= cutoff + MINUTE - 3000 or desk._stop_requested():
            desk.logger.log("RISK", "compass_decision_wait", cutoff_ms=cutoff, reason=demo_quiet(int(time.time() * 1000)) or " ".join(
                filter(None, ("Demo's decision did not reach Live within the minute.", account.get("adaptive_said")))))
            return
        time.sleep(.25)


def engine_closes(desk):
    """{episode: Demo's reason} of the engine trades Live holds and Demo has closed, for whatever reason: without Demo's position nobody watches
    its trail and its own exit any more. Only a written close counts, never a position that is merely missing."""
    from engine.decisions import engine_closes as written
    from tools import live_copy

    held = [(own, plan.get("compass_decision")) for market in list(desk.markets.values())
            if (own := (plan := (market.state.get("risk_position") or {}).get("exit_overrides") or {}).get("replay_episode")) and own["variant_id"] == desk.pick["model"]]
    closes = written.closes(held, ROOT, desk.logger.log)
    still = {p.get("ref") for p in (_engine_account(desk.pick) or {}).get("positions") or ()}
    for own, _ in held:
        if live_copy.episode_id(own) not in closes and f"{_engine_id(desk.pick)}:{own['decision_ms']}:{own['inst']}" not in still:
            desk.logger.log("RISK", "compass_exit_wait", inst_id=own["inst"], reason="Demo no longer shows this trade and wrote no close: the stop, target and time limit stay")
    return closes


def _same_coin(inst, symbol, units):
    """Whether Binance's contract holds this OKX coin, that many in one unit."""
    coin = inst.split("-")[0].upper()
    return base_of(symbol) == (base_of(OTHER_CONTRACT[coin])[0] if coin in OTHER_CONTRACT else coin, units)


def _number(value, least=0.0):
    return type(value) in (int, float) and least < value < float("inf")


def _engine_trade(pick, saved, book, cutoff, made, now):
    """One decision of Demo and the position it opened, bound to each other term by term: (position, stop and target as shares of the fill).
    ValueError with the reason when anything differs, is missing or can not be right. The decision, not the book, says what was filled."""
    from engine.decisions import engine_closes as written

    account, inst, choice, terms = _engine_account(pick, book), made["inst"], made["selected"], made.get("terms")
    if not _trading(account):
        raise ValueError("Demo's account of this model is not trading now")
    if not isinstance(terms, dict):
        raise ValueError("Demo's journal does not say at which prices it filled")
    ref = f"{_engine_id(pick)}:{cutoff}:{inst}"
    found = [p for p in account["positions"] if p.get("ref") == ref or p.get("inst") == inst]
    if written.terminal(ROOT, ref, account=pick["label"], inst=inst, side=terms["side"], decision_ms=cutoff, decision_id=made["decision_id"]) is not None:
        raise ValueError("Demo has closed this trade already")   # a written close wins over a book that still shows it
    if len(found) != 1:
        raise ValueError("Demo's book does not show this trade" if not found else "Demo's book shows two trades of this name")
    p, = found
    policy = decided_by(saved, p["engine"].get("border_ms"))
    held = {"ref": p["ref"], "side": p["side"], "entry": p["entry"], "stop": p["first_stop"], "target": p["tp"], "deadline_ms": p["deadline"], "opened_ms": p["opened_ms"],
            "units": p["engine"].get("units", 1), "market": p["engine"]["market"], "busy30": p["engine"]["busy30"]}
    if held != {name: terms[name] for name in held} or terms["ref"] != ref or p["inst"] != inst or p["stop"] != p["first_stop"]:
        raise ValueError("Demo's trade is not the one its journal wrote down")
    sign = {"long": 1, "short": -1}[p["side"]]
    if (choice["side"] != sign or made["bar_cutoff_ms"] != cutoff or made["decision_ms"] != cutoff or p["decision_ms"] != cutoff
            or made["decision_id"] != manifest.digest([policy["model_version"], made["symbol"], cutoff]) or p["round_decision_id"] != made["decision_id"]
            or {made["policy_hash"], p["policy_hash"]} != {pick["publication"]} or {made["model_version"], p["round_model_version"]} != {policy["model_version"]}
            or (p["strategy"], p["round_settings_id"], p["exit_variant"]) != tuple(choice[k] for k in ("strategy", "settings_id", "exit"))
            or made["market"] != terms["market"]):
        raise ValueError("Demo's trade is not the one it decided")
    if p["engine"]["symbol"] != made["symbol"] or not _same_coin(inst, made["symbol"], terms["units"]):
        raise ValueError(f"{made['symbol']} is not the contract of {inst}")
    place, why = approvals.line_of(policy["approved"], choice, terms["market"], terms["busy30"])
    if why := why or approvals.not_live(policy["approved"]["lines"][place]):
        raise ValueError(why)
    line = policy["approved"]["lines"][place]
    spec = line.get("spec") or {}
    if spec.get("coins") and made["symbol"] not in spec["coins"] or spec.get("side", "both") not in ("both", p["side"]) or approvals.key(policy["approved"]["lines"][p["engine"]["line"]]) != approvals.key(line) or p["engine"]["level"] != choice["level"]:
        raise ValueError("its approved line does not hold this coin, side or place")
    if not (_number(terms["entry"]) and _number(terms["stop"]) and (terms["target"] is None or _number(terms["target"]))
            and all(type(terms[name]) is int for name in ("deadline_ms", "opened_ms"))):
        raise ValueError("its prices or times are no numbers")
    if not cutoff <= terms["opened_ms"] <= min(now + 5_000, cutoff + MINUTE - 1) or not now < terms["deadline_ms"] <= cutoff + LONGEST_HOLD:
        raise ValueError("it was not opened in this minute, or its time limit can not be right")
    stop = sign * (1 - terms["stop"] / terms["entry"])
    target = 0.0 if terms["target"] is None else sign * (terms["target"] / terms["entry"] - 1)
    if not 0 < stop <= 0.0601 or terms["target"] is not None and not target > 0:   # Demo asks 6% of the last price; the fill lies a hair beside it
        raise ValueError("its stop or target is on the wrong side or too far away")
    return p, stop, target


def engine_still(desk, row, now=None):
    """Asked again at the last moment before the order leaves: why this trade may not be sent any more, or None."""
    now = int(time.time() * 1000) if now is None else now
    cutoff, made = row["candle_ts"] + MINUTE, row["engine_made"]
    try:
        now_said = [one for one in _engine_decisions(desk.pick, cutoff) if one.get("inst") == made["inst"] or one.get("symbol") == made["symbol"]]
        if len(now_said) != 1 or manifest.digest(now_said[0]) != manifest.digest(made):   # taken back, changed, a second one, or the journal can not be read
            return "Demo's journal does not hold exactly this one decision any more"
        _engine_trade(desk.pick, desk._pick_model[0], _demo_book(cutoff, now), cutoff, made, now)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as error:
        return f"{error}"[:200] if type(error) is ValueError else f"Demo's trade can not be verified ({type(error).__name__}: {error})"[:200]
    return None


def _engine_rows(desk, snaps, cutoff, off):
    """The trades Demo's account of this model opened at this hour, each with its stop, target and time limit counted from Live's own fill."""
    from tools import live_copy

    pick, saved, now = desk.pick, desk._pick_model[0], int(time.time() * 1000)
    if cutoff % HOUR or not cutoff <= now < cutoff + MINUTE:
        return []
    every = _engine_decisions(pick, cutoff)
    decided = [made for made in every if made.get("fill") == "paper"]
    if not decided:
        return []
    book, rows = _demo_book(cutoff, now), []
    names, coins = ([made.get(name) for made in every] for name in ("inst", "symbol"))
    for made in decided:
        inst, sid = made.get("inst"), manifest.digest([pick["publication"], made.get("decision_id")])
        desk.logger.log("RISK", "b406_parity", environment="live", inst_id=inst, cutoff_ms=cutoff, account=pick["label"], bundle=None, part="entry",
                        reference_id=sid, reference_action="trade", status="matched")   # as every copied trade: live_result.py reads it
        try:
            if names.count(inst) != 1 or coins.count(made["symbol"]) != 1:
                raise ValueError("Demo's journal holds two decisions for this coin and hour")
            p, stop, target = _engine_trade(pick, saved, book, cutoff, made, now)
            choice, mark, sign = made["selected"], (snaps.get(inst) or {}).get("mark_px"), 1 if p["side"] == "long" else -1
            if stop > stop_cap(desk.s["risk"]):
                raise ValueError("its stop is wider than Live's own limit")
            if mark and sign * (mark - p["first_stop"]) <= 0:
                raise ValueError("the price is past Demo's stop already")   # also what a price in another unit looks like
            plan = live_copy.plan({"name": pick["label"]}, {"stop": stop, "tp": target, "be": 0.0, "hold_min": (p["deadline"] - now) / MINUTE})
            plan.update(version_id=pick["publication"], compass_exit=choice["exit"], compass_position_limit=pick["position_limit"], attach_stop_pct=stop, hold_until_ms=p["deadline"],
                        compass_decision=made["decision_id"],   # only a close of this decision ends the trade
                        replay_episode=live_copy.episode({"name": pick["label"], "variant_id": pick["model"], "policy_id": pick["publication"]}, inst, p["side"], cutoff))
            rows.append({"signal_id": sid, "inst_id": inst, "action": p["side"].upper(), "strategy": choice["strategy"], "score": 1.0, "raw_score": 1.0,
                         "rank": -_engine_account(pick, book)["positions"].index(p),   # the order in which Demo opened them, so fewer places hold Demo's first ones
                         "candle_ts": cutoff - MINUTE, "ts": now, "copy": pick["label"], "reason": f"copies Demo account {pick['label']} (B449)", "engine_made": made,
                         "engine_line": {**{k: choice[k] for k in ("strategy", "settings_id", "exit")}, "market": p["engine"]["market"], "busy30": p["engine"]["busy30"], "month": p["engine"].get("border_ms"), "off": sorted(off)},
                         "components": {"exit": plan}})
        except (OSError, sqlite3.Error, KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError) as error:
            why = str(error) if type(error) is ValueError else f"Demo's trade can not be verified ({type(error).__name__}: {error})"
            desk.logger.log("RISK", "compass_exit_refused", ref=sid, inst_id=inst, cutoff_ms=cutoff, reason=why[:200])
    return rows


def decision(lab, loaded, market, c1, hours, extra, native, cutoff, at, vol, quote,
             eligible_for, history_for, *, cmom_rank=None, clock=None, five=(), days=(), off=(), older=None):
    """Run Demo's signal projection, alternate gate and LightGBM on one as-of frame."""
    from engine.decisions.strategy_selector import demo_decision

    saved, runtime = loaded
    opportunity, orders = lab.round_opportunity(
        None, saved, market, c1, hours, extra, native, cutoff, at, vol, {market["fut"]: quote},
        eligible_for=eligible_for, cmom_rank=cmom_rank, off=off, older=older,
        **({"five": five, "days": days} if saved["signal_recipe"].get("entry_contract") else {}))
    lab.round_target_signals(runtime, opportunity, orders, saved["exit_recipes"], quote, cutoff, history_for)
    if clock is not None:
        # Alternate evidence may require a closed-history read after the signal was ready.
        opportunity["decision_ms"] = clock()
        if not at <= opportunity["decision_ms"] < cutoff + MINUTE:
            raise TimeoutError("the Compass decision minute ended")
    return demo_decision(runtime, opportunity), orders


def _as_of(rows, span, cutoff, observed):
    return [b for b in rows if b["ts"] + span <= cutoff and str(b.get("confirm", "1")) == "1"
            and type(b.get("available_ms", observed)) is int and b.get("available_ms", observed) <= observed]


def _quote(lab, snap, at):
    sources = {"book_ts" if snap.get(side) else "ticker_ts" for side in ("bids", "asks")}
    stamps = [snap.get(source) for source in sources]
    quote = tuple(round_decision.number(snap.get(field)) for field in ("last_px", "bid_px", "ask_px"))
    if (all(type(stamp) is int and 0 <= at - stamp <= 2 * lab.POLL_S * 1000 for stamp in stamps)
            and all(value is not None and value > 0 for value in quote) and quote[1] <= quote[2]):
        return quote, min(stamps) + 2 * lab.POLL_S * 1000
    return None, None


def _readers(desk, lab, cutoff):
    from tools.b240_follow import reader

    read_raw = reader(desk.market_scanner)

    def public(path, **params):
        if desk._expired(cutoff, "compass inputs"):
            raise TimeoutError("the Compass decision minute ended")
        return desk.client.get(path, params) or []

    def read(inst, frame, limit):
        if desk._expired(cutoff, "compass inputs"):
            raise TimeoutError("the Compass decision minute ended")
        return lab.closed_candles(read_raw(inst, frame, limit))

    return read, public


def _bars(lab, market, c1, strategies, cutoff, read, cache):
    bars = {}
    if strategies & (set(lab.b275_strategies.NAMES) | set(lab.model_entries.NAMES)):
        _, bars = lab.larger_bars(market, cutoff, cache, int(time.time() * 1000), read)
    if "ema5" in strategies:
        held = cache.setdefault("ema5", {})
        inst = market["fut"]
        end = cutoff // lab.FIVE_MS * lab.FIVE_MS
        five = held.get(inst, [])
        if not five or five[-1]["ts"] + lab.FIVE_MS < end:
            five = held[inst] = read(inst, "5m", 300)
        bars = {**bars, "5m": five}
    at = int(time.time() * 1000)
    return (_as_of(c1, MINUTE, cutoff, at),
            {name: _as_of(rows, {"1D": lab.DAY_MS, "5m": lab.FIVE_MS, **lab.BAR_MS}[name], cutoff, at)
             for name, rows in bars.items()})


def _plan(lab, pick, saved, choice, order, cutoff, quote, history_for):
    from engine.learning.strategy_registry import native
    from tools import live_copy

    vid, strategy = choice["exit_variant"], choice["strategy"]
    side = order["action"].lower()
    recipes = saved["exit_recipes"]
    receipt = {"version_id": pick["publication"], "compass_strategy": strategy, "compass_exit": vid,
               "compass_position_limit": saved["position_limit"]}
    if contract := saved["signal_recipe"].get("entry_contract"):
        receipt["compass_entry_contract"] = contract
    if native(vid):
        plan = order["plans"].get(vid) if "plans" in order else order["b277_plan"]
        if plan is None:
            raise ValueError("this signal has no plan for the chosen setting")
        exact = {"strategy": strategy, "side": side, "cutoff_ms": cutoff, "stop": plan["stop"], "target": plan["tp"],
                 "deadline_ms": plan.get("until") or cutoff + recipes[vid]["max_hold_minutes"] * MINUTE, "opposite": False,
                 **({"setting": vid} if "until" in plan else {})}   # its hourly exit and its moved stop need the setting
        return {**live_copy.plan({"replay": True, "strategy": strategy, "name": pick["label"],
                                  "policy_id": pick["publication"]}, {"exact_b277": exact}), **receipt}
    fill = quote[2 if side == "long" else 1]
    history = history_for(recipes[vid])
    basis = {}
    if vid == exit_evidence.ALTERNATE:
        # Arm the already matched control protection and target. The alternate becomes executable only on a fill.
        if not exit_evidence.offered(strategy, exit_evidence.CONTROL):
            raise ValueError("the Compass alternate has no matched control for this strategy")
        pair = deepcopy({name: recipes[name] for name in (exit_evidence.CONTROL, vid)})
        history = deepcopy(history)
        lab.round_target_plan(side, fill, cutoff, pair, history)
        basis = {"compass_target_basis": {"side": side, "cutoff_ms": cutoff, "recipes": pair, "bars": history}}
    rule, atr, _, target, _ = paper_experiments.exit_plan(
        side, fill, cutoff, recipes[exit_evidence.CONTROL if basis else vid], history, lab.atr)
    if basis and rule.get("sr_lookback"):
        raise ValueError("the Compass alternate has no fixed control target")
    frozen = {**{k: rule[k] for k in ORDER_EXIT_KEYS & rule.keys()}, "frozen_atr": atr, "sr_lookback": 0,
              "atr_take_profit_mult": target / atr}
    plan = live_copy.plan({"replay": True, "name": pick["label"]}, frozen)
    if plan is None:
        raise ValueError("the selected Compass exit has no protected Live plan")
    return {**plan, **receipt, **basis}


def stop_cap(cfg):
    return min(cfg["initial_stop_pct"], cfg.get("first_stop_cap_pct") or 1)


def fill_target(own, entry, desk):
    """Resolve the target only. The armed 1H control and Live's stop limits protect either target."""
    from tools.live_shadow import _lab

    basis, atr = own["compass_target_basis"], own["frozen_atr"]
    side = basis["side"]
    distances = stop_distances(entry, entry, own, atr)
    variant, target = exit_evidence.CONTROL, distances["tp"]
    if distances["init"] <= entry * stop_cap(desk):
        try:
            lab = _lab()
            _, actual_atr, _, alternate, _ = lab.round_target_plan(
                side, entry, basis["cutoff_ms"], basis["recipes"], basis["bars"])
            if actual_atr == atr:
                variant, target = exit_evidence.ALTERNATE, alternate
        except (ImportError, ValueError, KeyError, TypeError, RuntimeError):
            pass
    return variant, entry + (target if side == "long" else -target)


def strategies_off(root, pick):
    """What Demo's account of this publication leaves out now: off for Demo, or off when the owner approved it for Live."""
    from engine.learning import strategy_choices
    from tools import live_copy

    approved = live_copy.approved_off(root).get(pick["model"])
    if approved is None:
        raise ValueError("no approval records which strategies were off")
    return approved | strategy_choices.demo_off(root, "model")


def entry_rows(desk, snaps, specs, open_ids, inputs, cutoff):
    """A missing decision or unexecutable selected exit leaves the market untraded."""
    if engine_list(desk._pick_model) is not None:   # Demo's own trades, never a second calculation
        if cutoff <= desk._started_ms:
            return []
        try:
            return _engine_rows(desk, snaps, cutoff, strategies_off(ROOT, desk.pick))
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, RuntimeError) as error:
            desk.logger.log("RISK", "compass_decision_wait", cutoff_ms=cutoff, reason=(str(error) if type(error) is ValueError else f"{type(error).__name__}: {error}")[:200])
            return []
    from tools.live_shadow import _lab

    lab = _lab()
    pick, loaded = desk.pick, desk._pick_model
    saved, _ = loaded
    if cutoff <= desk._started_ms or cutoff < saved["completed_ms"] or cutoff <= saved["policy"]["cutoff_ms"]:
        return []
    try:
        off = strategies_off(Path(lab.ROOT), pick)
    except (OSError, ValueError) as error:
        desk.logger.log("RISK", "compass_decision_wait", cutoff_ms=cutoff, reason=f"strategy switches: {error}"[:200])
        return []
    strategies = set(pick["strategies"]) - off
    cache = desk.__dict__.setdefault("_compass_cache", {"hours": {}, "exits": {}})
    read, public = _readers(desk, lab, cutoff)
    volumes = desk._minute_volumes(list(snaps), cutoff) if "accel" in strategies else {}
    cmom_rank = None
    if "cmom" in strategies:
        from engine.learning import compass_cmom

        cmom_rank, why = compass_cmom.demo_rank(Path(lab.ROOT), cutoff, int(time.time() * 1000))
        if why:
            desk.logger.log("ANALYST", "compass_cmom_abstained", cutoff_ms=cutoff, reason=why)
    rows, reader = [], getattr(getattr(desk, "models", None), "inputs", None)   # Binance's figures, read on its own threads
    own = {name: some for name, some in round_decision.own_exits(saved["policy"]).items() if name in strategies} if reader is not None else {}
    if reader is not None and (own or cache.get("own_said")):   # said every minute, read on its own thread; nothing waits here
        cache["own_said"] = bool(own)
        reader.own_need(sorted(snaps.keys() & specs.keys()), own)
    for inst in sorted(snaps.keys() & specs.keys()):
        if desk._expired(cutoff, "compass decision"):
            break
        market = {"fut": inst, "coin": inst.split("-")[0], "tick": specs[inst].tick_sz}
        vol, extra = volumes.get(inst, {}), (inputs or {}).get(inst)
        try:
            recipe = saved["signal_recipe"]
            versioned = recipe.get("entry_contract") == compass_signals.VERSION
            limit = max(recipe["window"] + 1, 250 if "channel_breakout" in strategies else 100)
            if versioned and "ema" in strategies:
                limit = max(limit, compass_signals.EMA_BARS + 1)
            c1, bars = _bars(lab, market, read(inst, "1m", limit), strategies, cutoff, read, cache)
            hours = bars.get("1H", [])
            lab.keep_history(cache, inst, strategies, cutoff, c1, hours, reader)
            native = {}
            if not versioned:
                native = lab.read_signals(inst, c1[-100:], bars, cutoff, vol, extra) if c1 else {}
                side = None
                if cmom_rank is not None:
                    from engine.market.live_inputs import symbol

                    side = {1: lab.LONG, -1: lab.SHORT}.get(compass_cmom.proven_side(cmom_rank, symbol(inst), cutoff))
                native.update(lab.model_entries.latest(c1, hours, cutoff, strategies & set(lab.model_entries.NAMES), side))
            at = int(time.time() * 1000)
            quote, quote_deadline = _quote(lab, snaps[inst], at)
            exit_histories = {}

            def history_for(recipe):
                key = id(recipe)
                if key not in exit_histories:
                    exit_histories[key] = lab.exit_history(inst, cutoff, recipe, cache["exits"], read=read, public=public)
                return exit_histories[key]

            held = desk.markets.get(inst)
            eligible = (quote is not None and inst not in open_ids and not (held and held.busy())
                        and len(open_ids) < saved["position_limit"])
            receipt, orders = decision(lab, loaded, market, c1, hours, extra, native, cutoff, at, vol, quote,
                                       lambda _: eligible, history_for, cmom_rank=cmom_rank,
                                       clock=lambda: int(time.time() * 1000), five=bars.get("5m", ()), days=bars.get("1D", ()),
                                       off=off, older=lab.entry_history(cache, inst, reader))
            choice = receipt["selected"]
            desk.logger.log("ANALYST", "compass_decision", ref=receipt["decision_id"], inst_id=inst, cutoff_ms=cutoff,
                            model_version=receipt["model_version"], publication=pick["publication"],
                            selected=choice, skip_reason=receipt["skip_reason"])
            if choice:
                order = orders[choice["strategy"], choice["settings_id"]]
                plan = _plan(lab, pick, saved, choice, order, cutoff, quote, history_for)
                if atr := plan.get("frozen_atr"):
                    fill = quote[2 if order["action"] == lab.LONG else 1]
                    stop = stop_distances(fill, fill, plan, atr)["init"]
                    risk = desk.s["risk"]
                    if stop > fill * stop_cap(risk):
                        desk.logger.log("RISK", "compass_exit_refused", inst_id=inst, cutoff_ms=cutoff,
                                        reason="the existing Live stop cap would change the published stop")
                        continue
                components = {"exit": plan, "compass_quote_deadline_ms": quote_deadline}
                if choice["strategy"] == "breakout":
                    recipe = saved["signal_recipe"]
                    closed = paper_experiments.completed(c1, cutoff, MINUTE, recipe["window"])
                    if versioned:
                        closed = compass_signals.base_volume(closed)
                    breakout = Analyst(AnalystConfig(**recipe["analyst"]))._evaluate(
                        {"inst_id": inst, "ts": cutoff, "candles": closed})
                    edge = "range_high" if order["action"] == "LONG" else "range_low"
                    components[edge] = breakout.components[edge]
                if int(time.time() * 1000) > quote_deadline:
                    raise ValueError("the Compass executable quote expired")
                sid = manifest.digest([pick["publication"], receipt["opportunity_id"]])
                rows.append({"signal_id": sid, "inst_id": inst, "action": order["action"],
                             "strategy": choice["strategy"], "score": order["score"], "raw_score": order["score"],
                             "rank": choice["score_bps"], "candle_ts": cutoff - MINUTE, "ts": at,
                             "reason": f"Compass {choice['exit_variant']}", "components": components})
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            desk.logger.log("RISK", "compass_decision_wait", inst_id=inst, cutoff_ms=cutoff, reason=type(error).__name__)
    lab.fetch_history(cache)
    return rows


def check_held_cross(pos, strategy, rows, cutoff, observed, *, versioned, checked):
    """Return the last evaluated boundary and first opposite cross in the available prefix."""
    from engine.strategies import opposite_exit

    step = MINUTE if strategy == "ema" else 5 * MINUTE
    warmup = compass_signals.bt.WINDOW + 1
    limit = compass_signals.EMA_BARS if versioned else 100 if strategy == "ema" else 300
    if len(rows) < warmup:
        return checked, None
    start = max((max(pos["opened_ms"], checked) // step + 1) * step,
                rows[0]["ts"] + warmup * step)
    for boundary in range(start, min(cutoff, observed, rows[-1]["ts"] + step) + 1, step):
        prefix = compass_signals.tail(rows, boundary, observed, step, limit)
        if len(prefix) < warmup or len(_as_of(prefix, step, boundary, observed)) != len(prefix):
            break
        if versioned:
            signal, ready = compass_signals.ema_signal(prefix, boundary, observed, step)
            if not ready:
                break
            action = signal["action"] if signal else None
        else:
            action = compass_signals.bt.ema_crosses(prefix).get(len(prefix) - 1)
        checked = boundary
        if opposite_exit.closes_now(pos["opened_ms"], pos["side"], action, boundary):
            return checked, boundary
    return checked, None


def request_cross_closes(desk, cutoff):
    """Deliver confirmed crosses through the protected Live close monitor."""
    from tools.live_shadow import _lab

    lab = _lab()
    for inst, market in list(desk.markets.items()):
        pos = market.state.get("risk_position") or {}
        own = pos.get("exit_overrides") or {}
        strategy, publication = own.get("compass_strategy"), own.get("version_id")
        if (strategy not in CROSSES or not publication or not pos.get("opened_ms")
                or not pos.get("pos_id") or not pos.get("pos_ctime") or market.state.get("close_asked")):
            continue
        versioned = own.get("compass_entry_contract") == compass_signals.VERSION
        lifetime = ("side", "opened_ms", "pos_id", "pos_ctime")
        identity = [*(pos[k] for k in lifetime), publication, strategy, versioned]
        cursor = market.state.get("compass_cross_check") or {}
        if cursor.get("position") != identity:
            cursor = {}
        if cursor.get("trigger_ms"):
            continue
        checked = cursor.get("checked_ms", 0)
        try:
            read, _ = _readers(desk, lab, cutoff)
            rows = read(inst, "1m" if strategy == "ema" else "5m", 300)
            at = int(time.time() * 1000)
            held = {**pos, "opened_ms": max(int(pos["opened_ms"]), int(pos["pos_ctime"]))}
            through, trigger = check_held_cross(held, strategy, rows, cutoff, at,
                                                versioned=versioned, checked=checked)
            if through == checked:
                continue
            with market.risk._lock:
                current = market.state.get("risk_position") or {}
                latest = market.state.get("compass_cross_check") or {}
                if (any(current.get(k) != pos[k] for k in lifetime)
                        or (current.get("exit_overrides") or {}) != own or market.state.get("close_asked")
                        or (latest.get("position") == identity and (latest.get("trigger_ms") or latest["checked_ms"] >= through))):
                    continue
                changes = {"compass_cross_check": {"position": identity, "checked_ms": through, "trigger_ms": trigger}}
                if trigger is not None:
                    changes["close_asked"] = {**{k: pos[k] for k in lifetime},
                                              "at_ms": at, "trigger_ms": trigger,
                                              "compass": publication, "reason": "ema_cross"}
                market.state.update(**changes)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            desk.logger.log("RISK", "compass_exit_wait", inst_id=inst, cutoff_ms=cutoff)
