"""Settings loading. Real credentials live only in the local settings.json (never shipped) or in
environment variables. settings.example.json contains placeholders only."""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as BASE_DIR  # noqa: E402
DEFAULT_SETTINGS_FILE = BASE_DIR / "settings.json"
PLACEHOLDER_PREFIX = "YOUR_"
# Enable automatic training while the dashboard is running.
# False turns it off. A constant here on purpose: not read from settings.json.
AUTO_TRAIN = True
# The processor limit applies to automatic training and replay workers. Model trainers set their own thread limits.
TRAIN_THREADS = 12

DEFAULTS: Dict[str, Any] = {
    "okx": {"api_key": "", "secret_key": "", "passphrase": "", "base_url": "https://eea.okx.com", "timeout_s": 10},
    "instrument": {"inst_id": "BTC-USD_UM_XPERP-310328", "inst_type": "FUTURES", "td_mode": "cross", "leverage": 3},
    "scout": {"bar": "1m", "candle_limit": 100, "book_depth": 50, "spec_refresh_s": 300},
    "filter": {"max_data_age_s": 15, "max_candle_age_s": 180, "max_future_skew_s": 5, "max_spread_bps": 10.0,
               "max_mark_mid_dev_bps": 50.0, "min_24h_volume_usd": 10000000, "depth_band_bps": 25.0,
               "min_depth_usd_per_side": 1000, "min_candles": 30},
    "analyst": {"range_bars": 15, "breakout_buffer_pct": 0.0005, "volume_lookback": 15, "min_score": 0.60,
                "max_range_pct": 0.03, "w_breakout": 0.45, "w_volume": 0.35, "w_close_strength": 0.20,
                "strategies": ["breakout"],
                # extra strategies on Demo only (bot.scan_strategies). snapback: fade a fast 2% move once it turns,
                # with its own stop, target and 60-minute limit (scanner_analyst.SnapbackConfig; "snapback": {...}
                # here overrides its numbers). Bounce uses its own settings and runs in Demo.
                "demo_strategies": ["bounce"], "snapback": {}, "bounce": {}},
    "sentiment": {"enabled": False, "api_key": "", "base_url": "https://api.x.ai/v1", "model": "grok-3",
                  "timeout_s": 10, "weight": 0.15},
    "executor": {"max_position_pct_of_equity": 0.08, "max_signal_age_s": 20, "fill_poll_s": 1.0, "fill_timeout_s": 30},
    "risk": {"initial_stop_pct": 0.06, "trail_activation_pct": 0.12, "trail_distance_pct": 0.06,
             "liq_buffer_px": 500.0, "monitor_interval_s": 2.0, "max_drawdown_pct": 0.20, "min_amend_ticks": 1,
             "close_retry_s": 5.0, "cooldown_after_exit_s": 300, "assumed_mmr": 0.005,
             "liq_buffer_pct": 0.005, "liq_buffer_px_by_inst": {},
             "stop_mode": "pct", "atr_bar": "5m", "atr_period": 14, "atr_init_mult": 2.0,
             "atr_trail_activation_mult": 3.0, "atr_trail_mult": 2.0,
             "max_hold_minutes": 0, "time_exit_skip_if_trailing": True,
             # Apply the same move thresholds to longs and shorts.
             # trade was +0.5% in favour, take the profit at +2%. 0 turns either off.
             "breakeven_trigger_pct": 0.005, "take_profit_pct": 0.02,
             "max_positions": 3,             # open at the same time, at most one per market
             "max_daily_loss_pct": 0.05,     # no new entries once equity is 5% below the day's start (UTC)
             "unprotected_close_s": 20,      # close a position whose stop OKX keeps refusing for this long
             "dedupe_window_s": 60},
    "okx_live": {"api_key": "", "secret_key": "", "passphrase": "", "base_url": "https://eea.okx.com", "timeout_s": 10},
    "live": {"orders_enabled": False, "inst_id": "BTC-USD_UM_XPERP-310404"},
    "sizing": {"cap_ladder": [0.08, 0.20, 0.30], "slippage_buffer_bps": 20.0, "fee_buffer_round_trips": 1.0,
               "margin_buffer_pct": 0.10,
               # Demo only: no order above this position value (at 10x that is 100 of margin). Live never reads it.
               "demo_max_order_usd": 1000.0},
    "trades": {"sync_s": 120, "history_days": 90},
    "logger": {"log_dir": "logs", "bills_poll_s": 60},
    "runtime": {"signal_interval_s": 30, "state_file": "state/desk_state.json", "multi_market": True,
                "rediscover_s": 300,
                # every round starts this many seconds after the whole minute, just after a 1m candle closed, so an
                # entry follows a breakout within about half a minute instead of about a minute (bot.seconds_to_scan).
                # None = the old behaviour: a fixed pause of signal_interval_s between rounds
                "scan_at_second": 5,
                # the fast pass (bot.MultiDesk.fast_pass): between two rounds the live prices are read every 2 s and
                # a market that leaves its range is decided at once, by the same rules. Per environment "on",
                # "observe" (decides and logs what it would have entered, never an order) or "off". Counts from the
                # next bot start.
                "fast_entries": {"demo": "on", "live": "on"},
                # OKX's public price stream for the fast pass (stream.py; no key, EEA hosts). Without a URL, or
                # while the stream is down, the fast pass asks for the prices every 2 s.
                "ws_public_url": {"demo": "wss://wseeapap.okx.com/ws/v5/public",
                                  "live": "wss://wseea.okx.com/ws/v5/public"}},
    # Model assist per environment (assist.py): "off", "observe" (shown and logged, never changes a decision) or
    # "assist" (may lower, raise or drop a candidate's score, at most max_influence). Counts from the next bot start.
    # Exit rule per environment, one of EXIT_RULES (Configure OKX Keys, option 5); counts from the next bot start.
    "exit_rule": {"demo": "vast", "live": "vast"},
    "models": {"demo": {"lightgbm": "observe", "timesfm": "observe"},
               "live": {"lightgbm": "observe", "timesfm": "observe"},
               "lightgbm": {"max_influence": 0.10, "model_file": "models/lightgbm_entry.txt"},
               "timesfm": {"max_influence": 0.05, "checkpoint": "google/timesfm-3.0-pytorch",
                           "revision": "43046b85ec22d584a13f8098c2ed39c889e129c2", "context": 256, "threads": 3}},
}

# Laid over "risk" by apply_env. vast keeps the percentages of the risk section; the ATR rules scale with how much the
# coin moved per candle (ATR of 14 candles, frozen at entry), so a wild coin gets a wider stop and target than a calm one.
# Trailing is off in the ATR rules: the stop goes to the entry, then the target or the stop ends the trade.
EXIT_RULES: Dict[str, Dict[str, Any]] = {
    "vast": {},   # the risk section as it is: by default stop 6%, stop to the entry at +0.5%, profit at +2%
    "atr_1m": {"stop_mode": "atr", "atr_bar": "1m", "atr_init_mult": 10.0, "atr_breakeven_mult": 5.0,
               "atr_take_profit_mult": 20.0, "atr_trail_activation_mult": 1000.0},
    "atr_5m": {"stop_mode": "atr", "atr_bar": "5m", "atr_init_mult": 4.0, "atr_breakeven_mult": 3.0,
               "atr_take_profit_mult": 8.0, "atr_trail_activation_mult": 1000.0},
    "atr_15m": {"stop_mode": "atr", "atr_bar": "15m", "atr_init_mult": 3.0, "atr_breakeven_mult": 2.0,
                "atr_take_profit_mult": 8.0, "atr_trail_activation_mult": 1000.0},
    "atr_1u": {"stop_mode": "atr", "atr_bar": "1H", "atr_init_mult": 3.0, "atr_breakeven_mult": 1.5,
               "atr_take_profit_mult": 3.0, "atr_trail_activation_mult": 1000.0},
}
# auto: per trade the slowest candles whose stop fits inside initial_stop_pct (risk.choose_auto), chosen once at entry.
# The one-minute ATR rule is available separately.
AUTO_ORDER = ("atr_1u", "atr_15m", "atr_5m")
EXIT_RULES["auto"] = {"stop_mode": "atr", "atr_bar": "auto",
                      "auto_rules": [{"name": n, **EXIT_RULES[n]} for n in AUTO_ORDER]}
# The _bodem variants set a target before a recent or older swing level when it lies within the valid target range.
# Use the level itself when the ATR buffer would place the target too close and the level meets the minimum distance.
BODEM = {"sr_lookback": 168, "sr_tp_atr": 0.5, "sr_swing": 3, "sr_min_pct": 0.01}
for _n in ("auto", "atr_1m", "atr_5m", "atr_15m", "atr_1u"):
    EXIT_RULES[f"{_n}_bodem"] = {**EXIT_RULES[_n], **BODEM}
# Cow Milker adds a stop that locks in a gain beyond estimated costs and trails the best price.
EXIT_RULES["cow_milker"] = {**EXIT_RULES["auto_bodem"], "milk_cost_bps": 14.0, "milk_trigger_bps": 10.0,
                            "milk_lock_bps": 5.0, "milk_giveback": 0.5}
# The tight variant caps the first stop distance and uses a higher lock trigger with a smaller trailing giveback.
EXIT_RULES["cow_milker_tight"] = {**EXIT_RULES["cow_milker"], "first_stop_cap_pct": 0.005, "milk_trigger_bps": 50.0,
                                  "milk_giveback": 0.33}
# the risk keys that decide how a trade ends (the LightGBM labels depend on them)
EXIT_KEYS = ("exit_rule", "stop_mode", "initial_stop_pct", "trail_activation_pct", "trail_distance_pct",
             "breakeven_trigger_pct", "take_profit_pct", "atr_bar", "atr_period", "atr_init_mult",
             "atr_trail_activation_mult", "atr_trail_mult", "atr_breakeven_mult", "atr_take_profit_mult",
             "auto_rules", "max_hold_minutes", "sr_lookback", "sr_tp_atr", "sr_swing", "sr_min_pct",
             "milk_cost_bps", "milk_trigger_bps", "milk_lock_bps", "milk_giveback",
             "first_stop_cap_pct")

ENV_OVERRIDES = {("okx", "api_key"): "OKX_DEMO_API_KEY", ("okx", "secret_key"): "OKX_DEMO_SECRET_KEY",
                 ("okx", "passphrase"): "OKX_DEMO_PASSPHRASE", ("sentiment", "api_key"): "XAI_API_KEY",
                 ("okx_live", "api_key"): "OKX_LIVE_API_KEY", ("okx_live", "secret_key"): "OKX_LIVE_SECRET_KEY",
                 ("okx_live", "passphrase"): "OKX_LIVE_PASSPHRASE"}
ENVIRONMENTS = ("demo", "live")


class ConfigError(Exception):
    pass


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def is_placeholder(v: Any) -> bool:
    return not v or (isinstance(v, str) and v.startswith(PLACEHOLDER_PREFIX))


def load_settings(path: Path | str | None = None, use_env: bool = True) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_SETTINGS_FILE
    data: Dict[str, Any] = {}
    if p.exists():
        with p.open("r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    s = _merge(DEFAULTS, data)
    if use_env:
        for (sec, key), env in ENV_OVERRIDES.items():
            if os.environ.get(env):
                s[sec][key] = os.environ[env]
    return s


def apply_env(s: Dict[str, Any], env: str = "demo") -> Dict[str, Any]:
    """Return a copy of the settings bound to one environment.

    demo: credentials from "okx" / OKX_DEMO_*, logs in logs/demo, state in state/demo_state.json
    live: credentials from "okx_live" / OKX_LIVE_*, logs in logs/live, state in state/live_state.json,
          instrument from live.inst_id (the live BTC X-Perp has a different expiry than demo)
    Both: exit_rule[env] (EXIT_RULES) is laid over "risk".
    Demo and live never share a log, state file or key."""
    if env not in ENVIRONMENTS:
        raise ConfigError(f"unknown environment {env!r}")
    out = copy.deepcopy(s)
    out["env"] = env
    if env == "live":
        out["okx"] = copy.deepcopy(s.get("okx_live") or {})
        if (s.get("live") or {}).get("inst_id"):
            out["instrument"]["inst_id"] = s["live"]["inst_id"]
    out["okx_live"] = {}  # the other environment's keys are never carried along
    rule = (s.get("exit_rule") or {}).get(env) or "vast"
    if rule not in EXIT_RULES:
        raise ConfigError(f"exit_rule {env}: {rule!r} is not one of {', '.join(EXIT_RULES)}")
    out["risk"].update(copy.deepcopy(EXIT_RULES[rule]), exit_rule=rule)
    root = Path(out["logger"].get("log_dir") or "logs")
    out["logger"]["log_dir"] = str(root / env)
    sf = Path(out["runtime"].get("state_file") or "state/desk_state.json")
    out["runtime"]["state_file"] = str(sf.with_name(f"{env}_state.json"))
    return out


LEVERAGES = (3, 5, 10)   # the dashboard's choices
STRATEGY_CHOICES = ("breakout", "accel")   # what the dashboard's Start may pick as a run's one strategy


def with_leverage(s: Dict[str, Any], lev: int) -> Dict[str, Any]:
    """Run with another leverage than settings.json (chosen at Start on the dashboard). The margin per position
    stays the same, so the position grows with the leverage: 8% of equity at 3x, 13.3% at 5x, 26.7% at 10x.
    The 6% stop is unchanged; RISK refuses any entry whose estimated liquidation would come before the stop."""
    if lev not in LEVERAGES:
        raise ConfigError(f"leverage {lev!r} is not one of {LEVERAGES}")
    out = copy.deepcopy(s)
    base = float(out["instrument"]["leverage"])
    out["executor"]["max_position_pct_of_equity"] = float(out["executor"]["max_position_pct_of_equity"]) * lev / base
    out["instrument"]["leverage"] = lev
    return out


def require_credentials(s: Dict[str, Any]) -> None:
    missing = [k for k in ("api_key", "secret_key", "passphrase") if is_placeholder(s["okx"].get(k))]
    if missing and s.get("env") == "live":
        raise ConfigError("OKX LIVE credentials missing (" + ", ".join(missing) + "). Fill in the okx_live section "
                          "of settings.json, or set OKX_LIVE_API_KEY / OKX_LIVE_SECRET_KEY / OKX_LIVE_PASSPHRASE.")
    if missing:
        raise ConfigError("OKX demo credentials missing (" + ", ".join(missing) + "). Copy settings.example.json "
                          "to settings.json and fill in your DEMO API key, or set OKX_DEMO_API_KEY / "
                          "OKX_DEMO_SECRET_KEY / OKX_DEMO_PASSPHRASE.")


def secrets_of(s: Dict[str, Any]) -> List[str]:
    vals = [s["okx"].get(k) for k in ("api_key", "secret_key", "passphrase")] + [s["sentiment"].get("api_key")]
    vals += [(s.get("okx_live") or {}).get(k) for k in ("api_key", "secret_key", "passphrase")]
    return [v for v in vals if v and not is_placeholder(v)]


def resolve_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else BASE_DIR / q
