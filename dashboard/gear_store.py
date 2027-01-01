"""The dashboard's own settings: one list of rows, one file, one audit line per change.

  state/dashboard_settings.json       only what the operator changed: {card: {key: value}}. Only the dashboard reads it.
  logs/dashboard/settings_audit.jsonl one line per change: when, from where, old and new. A key is only "set" or "cleared".
  settings.json                       a "restart" row or a key is written where its reader already looks, those fields only.

Marks: safe = only the dashboard uses it, from the next refresh. restart = its program reads it at its next start.
not_now = shown, never written here: it would touch training, the round's fingerprint or money. saved = kept and shown,
nothing uses it yet. No training code reads the file above, and no training constant is changed: apply sets display
constants inside the dashboard's own process.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import config
import runlock
from log_io import append_jsonl, read_jsonl
from state import atomic_write, durable_replace

STORE = Path("state") / "dashboard_settings.json"
LEGACY_CMOM = Path("state") / "cmom_daily.enabled"
AUDIT = Path("logs") / "dashboard" / "settings_audit.jsonl"
ENGINES = {"market_data": "Market Data Engine", "market_regime": "Market Regime Engine", "strategy": "Strategy Engine",
           "forecast": "Forecast Engine", "prediction": "LightGBM Champion", "online_learning": "Drift Watch",
           "ai_decision": "AI Decision Engine", "risk": "Independent Risk Engine", "execution": "Smart Execution Engine",
           "experience": "Experience Database", "learning": "Learning Loop"}
HOME = {**ENGINES, "engine_map": "Engine map", "scoreboard": "Scoreboard", "recent_activity": "Recent activity",
        "attention": "Actions and status", "ready": "Ready for Live", "accounts": "Strategy accounts and positions",
        "paper_lab": "Paper lab", "open_positions": "Open positions", "overview": "Overview", "equity": "Equity",
        "scanner": "Multi-market scanner", "position": "Position and protection", "decisions": "Recent decisions",
        "closed_trades": "Closed trades", "min_orders": "Minimum orders", "workers": "Workers"}
TRAINING = {"live_view": "Live view", "compass_now": "Training round",
            "training_device": "Training device", "market_downloads": "Market downloads", "champion": "The champion",
            "champion_inputs": "What the champion reads", "data_status": "Data and health status",
            "compass_evidence": "Training evidence", "computers": "Computers and worker pool",
            "challengers": "Research challengers",
            "demo_learning": "Demo model learning", "strategy_lab": "Strategy lab", "strategy_tables": "Per-strategy tables",
            "model_comparison": "Latest saved model comparison", "rounds": "Rounds",
            "compass_history": "Training round history", "saved_models": "Saved models for Live",
            "champion_history": "Champion history", "tuning": "Tuning (Optuna)", "adaptation": "Adaptation",
            "shared_experience": "Shared experience", "luck_test": "Luck test", "situation_map": "Situation map",
            "loss_review": "Loss review", "step_times": "Round speed per step", "round_speed": "Round speed, reuse",
            "strategy_search": "Strategy search", "fragility": "Fragility"}
CARDS = {"demo": HOME, "live": HOME, "training": TRAINING}
# One definition, one stored value, one panel: the Strategy lab shows the Strategy Engine's own section.
SAME = {"strategy_lab": "strategy"}
ABOUT = {"strategy": "Nothing here puts a strategy on Live, or changes a running round or the protection of open positions. The Demo switch "
                     "works from the next minute and reaches Live as its own line says. Other changes count from the next training round. The values shown only count toward the training round and steer Live."}
# these hold the Stop, Pause and warning lines, and the engine tiles hold the map's wires: renamed, never hidden
ALWAYS_SHOWN = frozenset((*ENGINES, "engine_map", "scoreboard", "attention", "data_status",
                          "position", "open_positions"))
# Cards trade places only with the cards they stand beside: page -> place -> cards. The rest open inside an engine's drawer or
# stand alone. test_gear_browser.py checks the places against the pages.
_HOME_PLACES = {"Under the map": ("recent_activity", "attention"), "Below that": ("ready", "accounts")}
MOVABLE = {"demo": _HOME_PLACES, "live": _HOME_PLACES,
           "training": {"Now": ("compass_now", "market_downloads", "champion"),
                        "Computers": ("data_status", "training_device", "computers"),
                        "Evidence": ("model_comparison", "compass_evidence", "demo_learning", "saved_models"),
                        "Before Compass": ("challengers", "strategy_tables",
                                     "champion_history", "tuning", "adaptation", "shared_experience", "luck_test", "situation_map", "loss_review",
                                     "step_times", "round_speed", "strategy_search", "fragility"),
                        "History": ("rounds", "compass_history")}}
_lock = threading.RLock()


class Refused(ValueError):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


def _constant(target: str) -> Any:
    """The value of "module:NAME" or "module:NAME[key]" as the code has it now."""
    module, name = target.split(":")
    name, _, key = name.rstrip("]").partition("[")
    got = getattr(importlib.import_module(module), name)
    return got[key] if key else got


def _set_constant(target: str, value: Any) -> None:
    module, name = target.split(":")
    name, _, key = name.rstrip("]").partition("[")
    if key:
        getattr(importlib.import_module(module), name)[key] = value
    else:
        setattr(importlib.import_module(module), name, value)


def _row(card, key, label, kind, where, mark="safe", **more):
    row = {"card": card, "key": key, "label": label, "type": kind, "where": where, "mark": mark, **more}
    if "constant" in row:
        row["default"] = _constant(row["constant"])
    elif "path" in row and "default" not in row:
        got = config.DEFAULTS
        for part in row["path"]:
            got = got[part]
        row["default"] = got
    return row


def _screen(card, key, label, low, high, target, unit="s", **more):
    kind = "int" if type(_constant(target)) is int else "number"
    return _row(card, key, label, kind, target.replace(":", ".py · ").replace("dashboard.", "dashboard/", 1),
                constant=target, min=low, max=high, unit=unit, **more)


PLAIN = {   # settings.json name: (what it is, unit). "%" is stored as a fraction, 0.06 is shown as 6%
    "risk.initial_stop_pct": ("First stop, at most this far from the entry", "%"), "risk.stop_mode": ("How the first stop is set", ""),
    "risk.trail_activation_pct": ("Trailing stop starts at a gain of", "%"), "risk.trail_distance_pct": ("Trailing stop follows at", "%"),
    "risk.breakeven_trigger_pct": ("Stop to the entry price at a gain of", "%"), "risk.take_profit_pct": ("Set the target at a gain of", "%"),
    "risk.atr_bar": ("ATR: candle size", ""), "risk.atr_period": ("ATR: candles it averages", "candles"), "risk.atr_init_mult": ("ATR: first stop at", "x ATR"),
    "risk.atr_trail_activation_mult": ("ATR: trailing stop starts at", "x ATR"), "risk.atr_trail_mult": ("ATR: trailing stop follows at", "x ATR"),
    "risk.max_hold_minutes": ("Close after (0: no time limit)", "min"), "risk.time_exit_skip_if_trailing": ("No time limit once the stop trails", ""),
    "risk.max_positions": ("Live and older OKX Demo bot: configured position limit", ""), "risk.max_daily_loss_pct": ("No new trades after a day's loss of", "%"),
    "risk.max_drawdown_pct": ("No new trades after a fall from the account's peak of", "%"), "risk.cooldown_after_exit_s": ("Pause in a market after a close", "s"),
    "risk.unprotected_close_s": ("Close a position whose stop OKX keeps refusing after", "s"), "risk.close_retry_s": ("Try a failed close again after", "s"),
    "risk.monitor_interval_s": ("Check open positions every", "s"), "risk.min_amend_ticks": ("Move the stop on OKX only by at least", "price steps"),
    "risk.liq_buffer_px": ("Room between stop and liquidation, in price (the base contract)", ""), "risk.liq_buffer_pct": ("Room between stop and liquidation (other contracts)", "%"),
    "risk.liq_buffer_px_by_inst": ("Own room per contract", ""), "risk.assumed_mmr": ("Maintenance margin assumed", "%"),
    "risk.dedupe_window_s": ("Settling time after a position opens", "s"),
    "exit_rule.demo": ("Exit rule of the old OKX Demo bot", ""), "exit_rule.live": ("Exit rule of a plain Start on Live", ""),
    "executor.max_position_pct_of_equity": ("Position value per trade, part of the account", "%"), "executor.max_signal_age_s": ("A signal is too old after", "s"),
    "executor.fill_poll_s": ("Ask OKX about a new order every", "s"), "executor.fill_timeout_s": ("Wait for a fill at most", "s"),
    "sizing.cap_ladder": ("Position value per trade, the steps when the smallest order is larger", "%"), "sizing.slippage_buffer_bps": ("Room kept for slippage", "bps"),
    "sizing.fee_buffer_round_trips": ("Room kept for fees", "round trips"), "sizing.margin_buffer_pct": ("Extra margin on top of fees and slippage", "%"),
    "sizing.demo_max_order_usd": ("Largest order of the old OKX Demo bot", "$"),
    "analyst.range_bars": ("Breakout: range over the last", "minutes"), "analyst.breakout_buffer_pct": ("Breakout: close at least this far outside the range", "%"),
    "analyst.volume_lookback": ("Breakout: average volume over the last", "minutes"), "analyst.min_score": ("Lowest score that counts as a signal", ""),
    "analyst.max_range_pct": ("Breakout: a range wider than this is no base", "%"), "analyst.w_breakout": ("Score: weight of the distance outside the range", ""),
    "analyst.w_volume": ("Score: weight of the volume", ""), "analyst.w_close_strength": ("Score: weight of a strong close", ""),
    "analyst.strategies": ("Strategies of a plain Start on Live", ""), "analyst.demo_strategies": ("Extra strategies of the old OKX Demo bot", ""),
    "analyst.snapback": ("Own numbers for Snap-back", ""), "analyst.bounce": ("Own numbers for Bottom bounce", ""),
}


def _fixed(card, section, why):
    """Every value of one settings.json section, shown and never written here."""
    rows = []
    for name in config.DEFAULTS[section]:
        label, unit = PLAIN.get(f"{section}.{name}", (name.replace("_", " "), ""))
        rows.append(_row(card, f"{section}.{name}", label, "text", f"settings.json · {section}.{name}", "not_now", path=(section, name), note=why, unit=unit))
    return rows


_OLD_DEMO = ("Today's Demo is the paper lab: it uses no key and none of these settings. Only the old OKX Demo bot "
             "(bot.py --demo) and the optional Demo history sync read this.")
_STOP_LIVE = "Live is running or starting. Stop Live first, then change this."
_MONEY = "Read-only here because this setting affects real-money trading."
_ROUND = "Counts toward the training round and Live. A change here would start a new round."


def _rows() -> List[Dict[str, Any]]:
    rows = []
    for env, section in (("demo", "okx"), ("live", "okx_live")):
        rows.append(_row("market_data", f"{section}.key", f"OKX {env.title()} · key", "keys", f"settings.json · {section}", "restart",
                         section=section, env=env, parts=[["api_key", "API key"], ["secret_key", "Secret key"], ["passphrase", "Passphrase"]],
                         note="The three parts are saved together. " + (_OLD_DEMO if env == "demo" else
                              "Live reads them at its next start. Accepted only while Live is stopped.")))
        rows.append(_row("market_data", f"{section}.base_url", f"OKX {env.title()} · REST link", "url",
                         f"settings.json · {section}.base_url", "restart", path=(section, "base_url"), env=env, scheme="https",
                         note=_OLD_DEMO if env == "demo" else ""))
        rows.append(_row("market_data", f"runtime.ws_public_url.{env}", f"OKX {env.title()} · price stream link", "text",
                         f"settings.json · runtime.ws_public_url.{env}", "not_now", path=("runtime", "ws_public_url", env),
                         note="Counts toward the approval of the saved Live model. A change here would make Live refuse its next start."))
    rows += [
        _row("market_data", "sentiment.api_key", "xAI sentiment · key", "secret", "settings.json · sentiment.api_key", "restart",
             path=("sentiment", "api_key"), env="live", note="Set sentiment.enabled to true in settings.json to send the instrument ID and a BTC sentiment prompt to xAI, billed to your xAI API account."),
        _screen("market_data", "month_old_s", "Monthly archives count as old after", 86_400, 90 * 86_400, "dashboard.data:FRESH_S[month]"),
        _screen("market_data", "macro_old_s", "Macro series count as old after", 86_400, 60 * 86_400, "dashboard.data:FRESH_S[macro]"),
        _screen("market_data", "liquidations_old_s", "Liquidations count as silent after", 600, 86_400, "dashboard.data:FRESH_S[liquidations]"),
        _screen("market_data", "coverage_s", "Look at the data folders again after", 60, 86_400, "dashboard.data:COVERAGE_S"),
        _screen("market_data", "months_s", "List the candle months again after", 60, 86_400, "dashboard.data:OLD_DATA_S"),
        _screen("market_regime", "wild_at", "Say \"unusually wild\" from", 0.1, 10, "dashboard.data:WILD_AT", "x normal", note="A word on the screen only, never a trading rule."),
        _screen("market_regime", "regime_pct", "Bullish or bearish from", 0.1, 10, "dashboard.data:REGIME_PCT", "% in 24 h", note="A word on the screen only, never a trading rule."),
        *_fixed("ai_decision", "analyst", _ROUND),
        *_fixed("risk", "risk", _ROUND), *_fixed("risk", "exit_rule", _ROUND),
        *_fixed("execution", "executor", _MONEY), *_fixed("execution", "sizing", _MONEY),
        _row("experience", "trades.sync_s", "Live reads its closed trades every", "int", "settings.json · trades.sync_s", "restart",
             path=("trades", "sync_s"), min=30, max=3600, unit="s", env="live"),
        _row("experience", "trades.history_days", "Live's trade history goes back", "int", "settings.json · trades.history_days",
             "restart", path=("trades", "history_days"), min=1, max=365, unit="days", env="live"),
        _screen("closed_trades", "shown", "Closed trades shown", 10, 1000, "dashboard.data:CLOSED_SHOWN", "rows"),
        _row("decisions", "shown", "Decisions shown", "int", "dashboard/index.html", default=40, min=5, max=200, unit="rows"),
        _row("learning", "train_threads", "Processors for training", "text", "engine/core/config.py · TRAIN_THREADS", "not_now",
             default=config.TRAIN_THREADS, note="Training code. The Pause, Resume and Force buttons stay on the Training page."),
        _row("learning", "auto_train", "Training starts by itself", "text", "engine/core/config.py · AUTO_TRAIN", "not_now",
             default=config.AUTO_TRAIN, note="Training code."),
        _row("online_learning", "limits", "Watch and drift limits", "text", "dashboard/b406_api.py", "not_now",
             default="set in the drift code", note="Belongs to the champion's own check."),
        _screen("attention", "silent_live_s", "Red bar when Live writes nothing for", 60, 3600, "dashboard.data:SILENT_ALARM_S"),
        _screen("attention", "worker_silent_s", "Warn when a worker's heartbeat is older than", 60, 3600, "dashboard.data:WARN_SILENT_S"),
        _screen("attention", "worker_idle_s", "Warn when a ready worker has had no job for", 60, 7200, "dashboard.data:DESK_IDLE_S"),
        _screen("attention", "worker_stale_s", "Count a worker as doing nothing after", 60, 7200, "dashboard.data:DESK_STALE_S"),
        _row("engine_map", "poll_s", "Refresh Home every", "int", "dashboard/index.html", default=3, min=2, max=120, unit="s"),
        _row("compass_now", "poll_s", "Refresh the Training report every", "int", "dashboard/training.html", default=30, min=2, max=120, unit="s"),
        _row("live_view", "poll_s", "Refresh Live view every", "int", "dashboard/training.html", default=4, min=2, max=120, unit="s"),
        _row("market_downloads", "daily", "Download gold and US M2 every day", "bool", "dashboard/market_downloads.py", default=True,
             note="Schedules daily gold and US M2 updates. Update now is also available on Training."),
        _row("market_downloads", "cmom", "Download weekly momentum data daily", "bool", "dashboard/market_downloads.py", default=False,
             note="Updates the daily market files used to rank coins for weekly momentum."),
        _screen("step_times", "target_min", "Target for one round", 30, 1440, "dashboard.training_page:TARGET_MIN", "min", note="A line on the screen. It does not speed up or stop a round."),
        _screen("step_times", "shown", "Finished rounds shown", 1, 20, "dashboard.training_page:SHOWN", "rounds"),
        _row("training_device", "device", "Train on", "choice", "state/dashboard_settings.json", "saved", default="cpu",
             choices=[["cpu", "CPU"], ["gpu", "GPU"], ["cpu_gpu", "CPU & GPU"]]),
        _row("training_device", "others_take_all", "Other workers take all the work", "bool", "state/dashboard_settings.json",
             "saved", default=False, button=True),
    ]
    for card, model, name in (("forecast", "timesfm", "TimesFM"), ("prediction", "lightgbm", "LightGBM")):
        rows += [
            _row(card, f"models.live.{model}", f"{name} on Live", "text", f"settings.json · models.live.{model}", "not_now",
                 path=("models", "live", model), note="Live changes only through Put on Live."),
            _row(card, f"models.{model}.max_influence", f"{name} may move a score by at most", "text",
                 f"settings.json · models.{model}.max_influence", "not_now", path=("models", model, "max_influence"), unit="%",
                 note="One value for Demo and Live together, so it stays locked with Live."),
        ]
    rows.append(_row("strategy", "analyst.strategies", "Strategies on Live", "text", "settings.json · analyst.strategies",
                     "not_now", path=("analyst", "strategies"), note=_ROUND))
    rows.append(_row("strategy", "analyst.demo_strategies", "Extra strategies of the old OKX Demo bot", "text",
                     "settings.json · analyst.demo_strategies", "not_now", path=("analyst", "demo_strategies"), note=_ROUND))
    from engine.risk.limits import MAX_OPEN, MAX_ONE_WAY

    rows.extend((
        _row("risk", "paper_positions", "Position ceiling per paper account and in the exam", "text", "engine/risk/limits.py", "not_now",
             default=MAX_OPEN, note="Paper accounts can use lower limits. Live uses its own configured limit and can be capped by the saved model."),
        _row("risk", "positions_one_way", "Positions in one direction", "text", "engine/risk/limits.py", "not_now",
             default=MAX_ONE_WAY, note="Applies to the paper lab, the exam and Live."),
        _row("risk", "leverage", "Leverage", "text", "engine/core/config.py", "not_now",
             default="Set by the account or saved model", note="Leverage sets the exposure for each unit of margin."),
    ))
    return rows


ROWS = {(row["card"], row["key"]): row for row in _rows()}
OPENED = "Saved. Used when the page is opened or reloaded."
AFTER = {"safe": "Saved. Shows on the next refresh.", "saved": "Saved. Not used by Training yet.",
         "restart": "Saved. Only the old OKX Demo bot reads this, at its next start."}


def _overlay(root: Path) -> Dict[str, Any]:
    """What the operator changed. A damaged file is an error for a writer: saving over it would lose the rest."""
    try:
        got = json.loads((Path(root) / STORE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(got, dict) or not all(isinstance(v, dict) for v in got.values()):
        raise ValueError("not a settings object")
    return got


def overlay(root: Path) -> Dict[str, Any]:
    try:
        return _overlay(root)
    except (OSError, ValueError):
        return {}


def value(root: Path, card: str, key: str) -> Any:
    """A dashboard-only setting: the operator's choice when it is valid, else the code's own value."""
    row, saved = ROWS[card, key], overlay(root).get(card, {})
    try:
        if key in saved:
            return check(row, saved[key])
        if (card, key) == ("market_downloads", "cmom") and (Path(root) / LEGACY_CMOM).is_file():
            return True
        return row["default"]
    except Refused:
        return row["default"]


def apply(root: Path) -> None:
    """the operator's display limits, set in this process only (the dashboard server calls it; training never does)."""
    for (card, key), row in ROWS.items():
        if "constant" in row:
            _set_constant(row["constant"], value(root, card, key))


def for_browser(root: Path) -> Dict[str, Any]:
    """What /dashboard-settings.js hands the pages: the two pages' own settings and the display choices. No key, no file."""
    return {"values": {f"{card}.{key}": value(root, card, key) for (card, key), row in ROWS.items()
                       if row["mark"] == "safe" and not {"constant", "path"} & row.keys()},
            "display": {key: got for key, got in overlay(root).get("display", {}).items() if _display_ok(key, got)},
            "cards": CARDS, "movable": MOVABLE, "same": SAME, "always_shown": sorted(ALWAYS_SHOWN)}


# ---------- checks ----------
def check(row: Dict[str, Any], got: Any) -> Any:
    kind, label = row["type"], row["label"]
    if kind in ("int", "number"):
        if type(got) not in ((int,) if kind == "int" else (int, float)) or not row["min"] <= got <= row["max"]:
            raise Refused(f"{label}: use a {'whole ' if kind == 'int' else ''}number from {row['min']:,} to {row['max']:,} {row.get('unit', '')}".strip() + ".")
    elif kind == "bool":
        if type(got) is not bool:
            raise Refused(f"{label}: choose on or off.")
    elif kind == "choice":
        if got not in [c[0] for c in row["choices"]]:
            raise Refused(f"{label}: choose one of {', '.join(c[1] for c in row['choices'])}.")
    elif kind == "url":
        try:
            url = urlsplit(got if isinstance(got, str) and len(got) <= 200 and got.isascii() and not re.search(r"[\s\x00-\x1f\\]", got) else "")
            good = (url.scheme == row["scheme"] and (url.hostname or "").endswith(".okx.com") and "@" not in url.netloc
                    and not url.query and not url.fragment and (url.port or 443) in (443, 8443))
        except ValueError:
            good = False
        if not good:   # signed requests go to this address: never to another site
            raise Refused(f"{label}: use a {row['scheme']}:// address of okx.com.")
    elif kind == "keys":
        if not isinstance(got, dict) or got.keys() != {name for name, _ in row["parts"]}:
            raise Refused(f"{label}: fill in all three parts. They belong together.")
        for name, part in row["parts"]:
            check({"type": "secret", "label": f"{label}, {part}"}, got[name])
    elif kind == "secret":
        if not isinstance(got, str) or not 1 <= len(got) <= 200 or not re.fullmatch(r"[!-~]+", got) or config.is_placeholder(got):
            raise Refused(f"{label}: paste the whole key, without spaces.")   # never the value itself
    else:
        raise Refused(f"{label} cannot be changed here.", 403)
    return got


TEXT = re.compile(r"[^<>\x00-\x1f]{1,60}")


def _names(got: Any) -> bool:
    return isinstance(got, list) and len(got) <= 60 and all(isinstance(x, str) and TEXT.fullmatch(x) for x in got) and len(set(got)) == len(got)


def _display_ok(key: str, got: Any) -> bool:
    """"<page>.order": the page's movable card ids in order. "<page>.<card>": {title, show, fields: order, hidden, labels}."""
    page, _, card = key.partition(".")
    if page not in CARDS:
        return False
    if card == "order":
        return _names(got) and all(any(name in cards for cards in MOVABLE[page].values()) for name in got)
    if card not in CARDS[page] or not isinstance(got, dict) or got.keys() - {"title", "show", "fields", "hidden", "labels"}:
        return False
    labels = got.get("labels", {})
    return (("title" not in got or isinstance(got["title"], str) and bool(TEXT.fullmatch(got["title"])))
            and type(got.get("show", True)) is bool and (got.get("show", True) or card not in ALWAYS_SHOWN)
            and _names(got.get("fields", [])) and _names(got.get("hidden", []))
            and isinstance(labels, dict) and _names(list(labels)) and all(isinstance(v, str) and TEXT.fullmatch(v) for v in labels.values()))


# ---------- reading ----------
def _settings(root: Path) -> Optional[Dict[str, Any]]:
    try:
        return config.load_settings(Path(root) / "settings.json", use_env=False)
    except (OSError, ValueError, AttributeError, TypeError):
        return None


def _dig(settings: Any, path) -> Any:
    for part in path:
        settings = settings.get(part) if isinstance(settings, dict) else None
    return settings


START_S = 180   # Live reads settings.json before it takes its lock: that long after a Start it counts as starting


def _secret_state(root: Path, row, settings) -> str:
    if "section" in row:
        have = [not config.is_placeholder(_dig(settings, (row["section"], name))) for name, _ in row["parts"]]
        return "set" if all(have) else "incomplete" if any(have) else "cleared"
    return "cleared" if config.is_placeholder(_dig(settings, row["path"])) else "set"


def live_running(root: Path) -> bool:
    lock = runlock.lock_path("live", root)
    return lock.exists() and runlock.is_locked(lock) or _live_starting(root)


def _live_starting(root: Path) -> bool:
    """The dashboard's own note of its last Start (server.run_file) is newer than any Stop, and too fresh to be judged."""
    try:
        note = json.loads(runlock.lock_path("live", root).with_name("live_run.json").read_text(encoding="utf-8"))
        return not note.get("stop_ms") and 0 <= time.time() - (note.get("started_ms") or 0) / 1000 < START_S
    except (OSError, ValueError, AttributeError, TypeError):
        return False


@contextmanager
def _live_stopped(root: Path):
    """Holds Live's own lock, so no Live can come up between the check and the write."""
    lock = None if _live_starting(root) else runlock.acquire(runlock.lock_path("live", root))
    if lock is None:
        raise Refused(_STOP_LIVE, 409)
    try:
        yield
    finally:
        runlock.release(lock)


def blocked(row: Dict[str, Any], *, local: bool, live: bool) -> Optional[str]:
    """Why this row cannot be changed from here now, or None."""
    if row["mark"] == "not_now":
        return row.get("note") or "Shown only."
    if not local and (row["type"] in ("secret", "keys", "url") or row.get("env") == "live"):
        return ("Only on the desk PC itself: this connection is not encrypted." if row["type"] in ("secret", "keys")
                else "Only on the desk PC itself.")
    if row.get("env") == "live" and live:
        return _STOP_LIVE
    return None


def view(root: Path, card: Optional[str], *, local: bool) -> List[Dict[str, Any]]:
    """The rows as the panel shows them. A key is only {"set": true or false}."""
    settings, saved, live, out = _settings(root), overlay(root), live_running(root), []
    for (row_card, key), row in ROWS.items():
        if card is not None and row_card != card:
            continue
        shown = {k: row[k] for k in ("card", "key", "label", "type", "where", "mark", "min", "max", "unit", "choices", "note", "button", "parts") if k in row}
        if row["type"] in ("secret", "keys"):
            state = _secret_state(root, row, settings)
            shown["set"], shown["incomplete"] = state == "set", state == "incomplete"
        elif "path" in row:
            shown["value"] = _dig(settings, row["path"])
            shown["default"] = row["default"]
        else:
            shown["value"], shown["default"] = value(root, row_card, key), row["default"]
            shown["changed"] = key in saved.get(row_card, {})
        if settings is None and {"path", "section"} & row.keys():
            shown["why"] = "settings.json could not be read, so nothing here is changed."
        else:
            shown["why"] = blocked(row, local=local, live=live)
        out.append(shown)
    return out


def audit(root: Path, last: Optional[int] = 50) -> List[Dict[str, Any]]:
    """One row per change with how it ended: saved, failed, or not confirmed (the dashboard stopped in between)."""
    rows: Dict[Any, Dict[str, Any]] = {}
    for row in read_jsonl(Path(root) / AUDIT):
        rows.setdefault(row.get("id"), {}).update(row)
    out = [{**row, "state": "not confirmed" if row.get("state") == "started" else row.get("state")} for row in rows.values()]
    return out if last is None else out[-last:]


@contextmanager
def logged(root: Path, who: str, card: str, key: str, old: Any, new: Any, mark: str, **more: Any):
    """The log line is on the disk before anything changes, and gets its outcome after. No line, no change."""
    file, line = Path(root) / AUDIT, uuid.uuid4().hex[:12]
    file.parent.mkdir(parents=True, exist_ok=True)

    def put(row: Dict[str, Any]) -> None:
        with append_jsonl(file, sync=True) as log:
            log.write(json.dumps({"id": line, **row}, ensure_ascii=False) + "\n")

    put({"ts_ms": int(time.time() * 1000), "who": who, "card": card, "key": key, "old": old, "new": new, "mark": mark, **more, "state": "started"})
    state = "failed"
    try:
        yield
        state = "saved"
    finally:
        try:
            put({"state": state})
        except OSError:
            pass   # the change stands or fell by itself; the log then says "not confirmed"


# ---------- changing ----------
DRAFT = ".dashboard.new"   # settings.json.dashboard.new: one fixed name, so a draft left by a crash is found and removed


def clear_drafts(root: Path) -> None:
    """At the dashboard's start: a draft that a hard stop left behind may hold a key."""
    for name in ("settings.json", "data_source_keys.json"):
        (Path(root) / (name + DRAFT)).unlink(missing_ok=True)


def _same_access(source: Path, draft: Path) -> None:
    """The draft gets the file's own Windows access list before anything is written in it, and keeps it when it takes its place."""
    if os.name != "nt":
        os.chmod(draft, source.stat().st_mode & 0o777)
        return
    import ctypes
    from ctypes import wintypes

    api, dacl, need = ctypes.WinDLL("advapi32", use_last_error=True), 4, wintypes.DWORD()
    api.GetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    api.SetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
    api.GetSecurityDescriptorControl.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD)]
    api.GetFileSecurityW(str(source), dacl, None, 0, ctypes.byref(need))
    body, control = ctypes.create_string_buffer(need.value or 1), wintypes.WORD()
    if (not api.GetFileSecurityW(str(source), dacl, body, need.value, ctypes.byref(need))
            or not api.GetSecurityDescriptorControl(body, ctypes.byref(control), ctypes.byref(wintypes.DWORD()))
            or not api.SetFileSecurityW(str(draft), dacl | (0x80000000 if control.value & 0x1000 else 0x20000000), body)):
        raise Refused(f"The protection of {source.name} could not be kept, so nothing was changed.", 409)


def _replace(file: Path, text: str, before: Optional[bytes]) -> None:
    """Writes the file whole, unless somebody else changed it since `before` was read."""
    draft = file.with_name(file.name + DRAFT)
    try:
        draft.unlink(missing_ok=True)
        draft.touch()
        if before is not None:
            _same_access(file, draft)
        draft.write_text(text, encoding="utf-8")
        if (file.read_bytes() if file.exists() else None) != before:
            raise Refused(f"{file.name} was changed by another program just now. Nothing was saved. Try again.", 409)
        durable_replace(draft, file)
    finally:
        draft.unlink(missing_ok=True)


def configure_open() -> bool:
    """Configure OKX Keys writes back everything it read when it opened, so the two never work at the same time."""
    if os.name != "nt":
        return False
    ask = "@(Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%' AND CommandLine LIKE '%configure_keys.py%'\").Count"
    try:
        got = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ask], timeout=20, check=True, capture_output=True,
                             text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        return int(got.stdout.strip()) > 0
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Refused("It could not be checked whether Configure OKX Keys is open, so nothing was changed. Try again.", 409) from None


def _write_fields(root: Path, fields: Dict[tuple, Any]) -> None:
    """Configure OKX Keys' rule: read settings.json again, change only these fields, keep the rest, write it whole."""
    if configure_open():
        raise Refused("Configure OKX Keys is open. Close it first: it writes back everything it read when it opened.", 409)
    file = Path(root) / "settings.json"
    try:
        before = file.read_bytes()
        data = json.loads(before.decode("utf-8-sig"))
    except FileNotFoundError:
        before, data = None, {}
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise Refused("settings.json could not be read, so nothing was changed. Repair the settings file before trying again.", 409)
    for path, got in fields.items():
        at = data
        for part in path[:-1]:
            at = at.setdefault(part, {})
            if not isinstance(at, dict):
                raise Refused(f"settings.json holds something unexpected at {part}, so nothing was changed.", 409)
        if got is None:
            at.pop(path[-1], None)
        else:
            at[path[-1]] = got
    _replace(file, json.dumps(data, indent=2, ensure_ascii=False) + "\n", before)


def _commit(root: Path, row: Optional[Dict[str, Any]], card: str, key: str, got: Any) -> None:
    if row and "section" in row:   # one write: a Start reads the old three or the new three, never a mix
        _write_fields(root, {(row["section"], name): got and got[name] for name, _ in row["parts"]})
    elif row and "path" in row:
        _write_fields(root, {row["path"]: got})
    else:
        _store(root, card, key, got)


def _store(root: Path, card: str, key: str, got: Any) -> None:
    try:
        saved = _overlay(root)
    except ValueError:
        raise Refused(f"{STORE.as_posix()} is damaged, so nothing was changed. Rename or repair that file first.", 409) from None
    if got is None:
        saved.get(card, {}).pop(key, None)
    else:
        saved.setdefault(card, {})[key] = got
    write_overlay(root, saved)


def write_overlay(root: Path, saved: Dict[str, Any]) -> None:
    atomic_write(Path(root) / STORE, json.dumps({k: v for k, v in saved.items() if v}, indent=1, sort_keys=True))


def change(root: Path, card: Any, key: Any, got: Any = None, *, who: str, local: bool, undo_of: Optional[str] = None) -> str:
    """One setting to a new value; None puts the default back (a key: clears it). Returns what happens next."""
    root = Path(root)
    row = (ROWS.get((card, key)) if isinstance(card, str) and isinstance(key, str) else None)
    display = card == "display" and isinstance(key, str)
    if not row and not (display and key.partition(".")[0] in CARDS and (got is None or _display_ok(key, got))):
        raise Refused("This display choice is not valid. Titles take 1 to 60 characters." if display else "Unknown setting.")
    with _lock:
        if row:
            why = blocked(row, local=local, live=live_running(root))
            if why:
                raise Refused(why, 403 if row["mark"] == "not_now" or not local else 409)
            if got is not None:
                check(row, got)
        settings = _settings(root) if row and {"path", "section"} & row.keys() else None
        secret = bool(row) and row["type"] in ("secret", "keys")
        if secret:
            old = _secret_state(root, row, settings)
        elif row and "path" in row:
            old = _dig(settings, row["path"])
        else:
            old = overlay(root).get(card, {}).get(key)
        if got is None and undo_of is None and (card, key) == ("market_downloads", "cmom") and (root / LEGACY_CMOM).is_file():
            got = row["default"]  # An explicit reset supersedes the older marker.
        new = ("cleared" if got is None else "set") if secret else got
        with (_live_stopped(root) if row and row.get("env") == "live" else nullcontext()), logged(
                root, who, card, key, old, new, row["mark"] if row else "safe", **({"undo_of": undo_of} if undo_of else {})):
            _commit(root, row, card, key, got)
        if row and "constant" in row:
            _set_constant(row["constant"], value(root, card, key))
    if row and row.get("env") == "live":
        return "Saved. Live reads it at its next start; only you start Live."
    if display:
        return "Saved. This page shows it now; a page that is already open elsewhere shows it after a reload."
    if row and row["where"].startswith("dashboard/") and row["where"].endswith(".html"):
        return OPENED   # the page reads it once, when it opens
    return AFTER[row["mark"] if row else "safe"]


def undo(root: Path, card: Optional[str], *, who: str, local: bool) -> str:
    """The newest change (of this card) not undone yet goes back to its old value, with its own audit line."""
    with _lock:
        rows = [row for row in audit(root, None) if row["state"] != "failed"]
        done = {row.get("undo_of") for row in rows}
        last = next((row for row in reversed(rows) if not row.get("undo_of") and row.get("id") not in done and row.get("mark") != "action"
                     and (card is None or row.get("card") == card or row.get("card") == "display"
                          and str(row.get("key")).partition(".")[2] == card)), None)
        if last is None:
            raise Refused("There is no change to undo.", 409)
        row = ROWS.get((last["card"], last["key"]))
        if row and row["type"] in ("secret", "keys"):
            raise Refused(f"The last change was {row['label']}. A key is never kept, so enter it again instead.", 409)
        now = _dig(_settings(root), row["path"]) if row and "path" in row else overlay(root).get(last["card"], {}).get(last["key"])
        expected = row["default"] if row and "path" in row and last["new"] is None else last["new"]
        if now != expected:
            raise Refused("This setting was changed somewhere else since. Nothing was undone.", 409)
        change(root, last["card"], last["key"], last["old"], who=who, local=local, undo_of=last["id"])
        return f"Undone: {row['label'] if row else 'the display choice'} is back to its previous value."
