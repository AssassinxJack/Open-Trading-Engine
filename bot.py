"""Six-role OKX trading desk: one runner, explicit handoffs.

    SCOUT --snapshot--> FILTER --approved snapshot--> ANALYST --signal--> RISK (veto?) --> EXECUTOR
       \\                 \\ rejections                  \\ no-trade                         | fills
        `------------------`-----------------------------`----------> LOGGER <------- RISK monitor thread

Usage (PowerShell, from this folder; normally you use the dashboard's Start/Stop buttons instead):
    py bot.py --dry-run          read-only: validates keys/instruments, runs the full pipeline, never POSTs
    py bot.py --demo             OKX Demo Trading (header x-simulated-trading: 1): automatic entries and exits
    py bot.py --dry-run --once   a single cycle, then exit
    py bot.py --live-check       OKX Europe LIVE, read-only: keys, permissions, balance, margin, minimum orders
    py bot.py --live             OKX Europe LIVE orders. Refused unless settings.json has
                                 "live": {"orders_enabled": true} or --confirm-live is given (the dashboard's
                                 Start Live button passes it after you type LIVE), and the key has no withdraw.

Several markets (runtime.multi_market, on by default): each cycle the scanner snapshots every eligible crypto
X-Perp, Filter + Analyst rank them after costs, and the best fresh signals enter until risk.max_positions
positions are open, at most one per market. Each market keeps its own Executor, Risk manager and state file.
With multi_market false the desk trades only instrument.inst_id, as before.

Demo and Live use separate keys (okx / okx_live, OKX_DEMO_* / OKX_LIVE_*), logs (logs/demo, logs/live)
and state files (state/demo_*, state/live_*). Only one bot per environment can run at a time.
Stop: Ctrl+C in the bot's window, or the dashboard's Stop button (it leaves state/<env>_state.stop).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (EXIT_RULES, STRATEGY_CHOICES, ConfigError, LEVERAGES, apply_env, load_settings,  # noqa: E402
                    require_credentials, resolve_path, secrets_of, with_leverage)
import assist  # noqa: E402
import crowd  # noqa: E402
import live_inputs  # noqa: E402
import runlock  # noqa: E402
import trade_history  # noqa: E402
from okx_client import OkxClient, OkxError, protection  # noqa: E402
from logger import DeskLogger  # noqa: E402
from state import PROMOTION_JOURNAL, StateError, StateStore, atomic_write, read_trading_state, settled_pair  # noqa: E402
from scout import InstrumentSpec, Scout  # noqa: E402
from filter import Filter, ScanFilter  # noqa: E402
from analyst import LONG, SHORT, Analyst, AnalystConfig, Proposal, _norm_candles, grok_sentiment_provider  # noqa: E402
from engine.strategies import new_rules  # noqa: E402
from risk import RiskApproval, RiskManager, TechPause, _f, _g, compute_required_stop, entry_block, track_equity  # noqa: E402
from executor import ENTRY_CHOICES, TERMINAL_STATES, Executor, cl_ord_id_for, exact_stop_problem  # noqa: E402
from scanner import MarketScanner  # noqa: E402
from stream import MarketStream  # noqa: E402
from scanner_analyst import (BounceConfig, ScanConfig, ScannerAnalyst, SnapbackConfig,  # noqa: E402
                             trend_long_signals, trend_short_signals)
from sizing import settlement_currency  # noqa: E402
from engine.risk import limits  # noqa: E402

ACTIVE_KEYS = ("position", "risk_position", "stop", "pending_entry", "close_order")
RECORD_KEYS = ACTIVE_KEYS + ("tp", "next_exit", "close_asked", "compass_cross_check", "protective_close_refusal")   #
SETTLE_LOOKUPS = 3      # order lookups for resting or unknown entries per monitor pass or scan, after protection
MONITOR_BACKOFF_S = 8.0  # after OKX's position list could not be read, the next RISK pass waits this long
# Live and Demo use the same fixed entry score threshold.
LIVE_MIN_SCORE = 0.30


COIN_GONE = {   # why OKX's contract list leaves a copied coin out (scanner.discover), in plain words
    "NOT_LIVE": "OKX has paused or closed its contract",
    "EXPIRES_SOON": "its contract ends within days",
    "INCOMPLETE_SPEC": "OKX gives no order size or tick size for it, so no valid order or stop",
    "MISSING_PUBLIC_SPEC": "OKX gives no order size or tick size for it, so no valid order or stop",
    "EXCLUDED_BY_SETTINGS": "left out in Live's own settings",
    "NOT_IN_INCLUDE_LIST": "left out in Live's own settings",
    "NOT_CRYPTO": "its contract is not a crypto contract",
}


def run_settings(s: Dict[str, Any], leverage: Optional[int] = None, exit_rule: Optional[str] = None,
                 strategy: Optional[str] = None, entry: Optional[str] = None,
                 coins: Optional[List[str]] = None, pick: Optional[Dict[str, Any]] = None,
                 opposite: bool = False) -> Dict[str, Any]:
    """Apply the Start selections, keeping the configured defaults for unspecified choices.
    The selected model supplies its strategy list. The coin list limits entries and keeps open positions protected.
    With opposite exits enabled, the first opposing signal can close a position while its existing controls remain in effect."""
    if opposite:
        s["opposite_close"] = True
    if pick:
        s["pick"] = pick
        if not isinstance(pick, dict) or pick.get("kind") != "compass":
            s["analyst"] = {**s["analyst"], "strategies": list(pick.get("strategies") or []) if isinstance(pick, dict) else []}
    if coins:
        scan = s.get("scanner") or {}
        s["scanner"] = {**scan, "coins": [c.upper() for c in coins]}
        if not pick or isinstance(pick, dict) and pick.get("engine"):   # A copied account can scan every market it needs, beyond the standard scan cap.
            s["scanner"]["max_contracts"] = max(len(coins), int(scan.get("max_contracts") or 40))
    if entry:
        s["executor"] = {**(s.get("executor") or {}), "entry": entry}
    if leverage:
        s = with_leverage(s, leverage)
    if exit_rule:
        s["exit_rule"] = {"demo": exit_rule, "live": exit_rule}
    if strategy:
        s["analyst"] = {**s["analyst"], "strategies": [strategy]}
    return s


def scan_strategies(settings: Dict[str, Any], env: str) -> tuple:
    """analyst.strategies, plus analyst.demo_strategies on Demo only: a new strategy runs on practice money first."""
    a = settings["analyst"]
    return (tuple(a.get("strategies") or ("breakout", "accel"))
            + (tuple(a.get("demo_strategies") or ()) if env == "demo" else ()))


def engine_refusal(loaded: Any, row: Dict[str, Any]) -> Optional[str]:
    """Return why a model entry lacks approval, or None if the approved list allows it or does not apply."""
    if not loaded or not isinstance(loaded[0], dict):
        return None
    from engine.decisions import approved, compass_live
    if compass_live.engine_list(loaded) is None:
        return None
    line = row.get("engine_line")
    if not isinstance(line, dict):
        return "it carries no approved line"
    try:
        listed = compass_live.decided_by(loaded[0], line.get("month"))["approved"]
    except ValueError as error:
        return str(error)
    return approved.live_refusal(listed, line, line.get("market"), line.get("busy30"))


def _pick_lab():
    """Load the shared paper-trading model evaluator when Live starts with a model selection."""
    try:
        from tools.live_shadow import _lab
        return _lab()
    except Exception as e:  # noqa: BLE001  any import fault: Live does not start with this pick
        raise ConfigError(f"the picked model cannot be judged as Demo judges it: the paper lab does not load "
                          f"({type(e).__name__}: {e}); start without a model or fix the lab") from e


def check_pick(pick: Any, root: Optional[Path] = None) -> tuple:
    """The model and strategies selected at Start.
    {model, label, file, kind, version, proven, strategies}, checked again here because it comes over the command line.
    Returns (pick, (the loaded model, None) as paper_lab.model_says takes it, or None for no model, the model needs
    TimesFM's forecast). ConfigError when anything does not hold: Live then does not start."""
    root = Path(root or Path(__file__).resolve().parent).resolve()
    if not isinstance(pick, dict):
        raise ConfigError("the Start pick cannot be read: pick again on the dashboard")
    if pick.get("kind") == "compass":
        from engine.decisions import compass_live
        from tools import live_models

        if "manual_profile" not in pick or not compass_live.is_publication(pick.get("model")):
            raise ConfigError("Compass needs the owner-confirmed saved model selection.")
        loaded, _ = live_models.load_approved(root, pick)
        return pick, loaded, False
    st = pick.get("strategies")
    if not isinstance(st, list) or not st or len(set(st)) != len(st) or any(x not in STRATEGY_CHOICES for x in st):
        raise ConfigError("the Start pick needs one or more of these strategies: " + ", ".join(STRATEGY_CHOICES))
    if "manual_profile" in pick:
        from tools import live_models

        try:
            loaded, tfm = live_models.load_approved(root, pick)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
            raise ConfigError("The saved Live model could not be verified.") from error
        if not callable(getattr(_pick_lab(), "model_says", None)):
            raise ConfigError("The existing Live entry judge is unavailable.")
        return pick, (loaded, None), tfm
    f = pick.get("file")
    if f is None:   # no model: every signal of the picked strategies goes on, as Demo's plain accounts
        return pick, None, False
    paths = []
    for x in (f, pick.get("champion")):   # a blend has a second file, the champion it averages with
        if x is None and paths:
            continue
        p = (root / str(x)).resolve() if isinstance(x, str) and not Path(x).is_absolute() else None
        if p is None or root not in p.parents or not p.is_file():
            raise ConfigError(f"the picked model file {x} is not in the models folder: pick again")
        paths.append(p)
    if "+".join(str(assist.model_version(p)) for p in paths) != pick.get("version"):
        raise ConfigError(f"the picked model file {f} changed since Start: pick again")
    p = paths[0]
    loaded, why = _pick_lab().load_challenger({"path": f, "kind": pick.get("kind") or "lgb",   # Demo's own loader
                                               "champion": pick.get("champion")}, root)
    if loaded is None:
        raise ConfigError(f"the picked model cannot be used: {why}")
    if [x for x in st if x not in loaded[1]]:
        raise ConfigError(f"the picked model does not know {', '.join(x for x in st if x not in loaded[1])}")
    try:
        tfm = bool(json.loads(p.with_suffix(".json").read_text(encoding="utf-8")).get("uses_timesfm"))
    except (OSError, ValueError, AttributeError):
        tfm = False
    return pick, (loaded, None), tfm


def copy_account(name: str, root: Optional[Path] = None, *, variant_id=None, fingerprint=None) -> Dict[str, Any]:
    """The Demo account selected for Live, read from
    Demo's books now (tools/live_copy.account). ConfigError with the plain reason when Live cannot copy it: Live then
    does not start with it."""
    from tools import live_copy
    root = Path(root or Path(__file__).resolve().parent)
    if variant_id is not None or fingerprint is not None:
        cfg, why = live_copy.resolve_variant(root, variant_id, fingerprint)
        if cfg is not None and cfg["name"] != name:
            cfg, why = None, "the account name does not match the selected variant"
    else:
        cfg, why = live_copy.account(root / "logs" / "paper_lab", name)
    if cfg is None:
        raise ConfigError(f"{name} cannot run on Live: {why}")
    return cfg


def exact_copy_start(args, pick):
    """Revalidate the selected copy and its command-line overrides before creating a desk."""
    if args.copy_variant_id is None and args.copy_fingerprint is None:
        return None
    if not args.live or not args.confirm_live or not args.account or pick is not None:
        raise ConfigError("the exact Demo selection requires the separately confirmed Live account start")
    from tools import live_copy
    cfg, why = live_copy.start_variant(Path(__file__).resolve().parent, args.copy_variant_id, args.copy_fingerprint)
    if not cfg or cfg["name"] != args.account:
        raise ConfigError(why or "the account name does not match the saved variant")
    actual = {"name": args.account, "strategy": args.strategy, "exit_rule": args.exit_rule, "leverage": args.leverage,
              "entry": args.entry or "market", "coins": [c.strip() for c in args.coins.split(",") if c.strip()],
              "opposite": args.opposite, "policy_id": args.copy_fingerprint}
    if actual != live_copy.launch_projection(cfg, Path(__file__).resolve().parent):
        raise ConfigError("the Start options do not match the exact Demo selection; preview it again")
    return cfg


def entry_order(row: Dict[str, Any], checks: Dict[str, Any]) -> tuple:
    """Rank copied entries in Demo order, then rank other entries by score after costs and market name."""
    return (-(row["rank"] if "rank" in row else checks[row["signal_id"]]["final_score"]), row["inst_id"])


def seconds_to_scan(now: float, at_second: float) -> float:
    """Seconds until the next whole minute + at_second. A round then starts just after a 1m candle closed, so a
    breakout is acted on within seconds instead of up to a minute later (the backtest enters at the next open)."""
    return 60.0 - (now - at_second) % 60.0


def log_live_gap(logger, started_ms):
    """Report the previous Live run's last activity before writing this run's start."""
    path = getattr(logger, "jsonl", None)
    if path is None:
        return
    try:
        with path.open("rb") as file:
            end = file.seek(0, 2)
            offset = max(0, end - 262_144)
            file.seek(offset)
            if offset:
                file.readline()
            lines = file.read().splitlines()
    except OSError:
        return
    last_ms = None
    requested = False
    for line in reversed(lines):
        try:
            row = json.loads(line)
            stamp = row["ts_ms"]
            if type(stamp) is not int or stamp > started_ms:
                continue
        except (ValueError, KeyError, TypeError):
            continue
        if last_ms is None:
            last_ms = stamp
        if row.get("module") != "RUNNER":
            continue
        event = row.get("event")
        if event == "stopped":
            return
        if event == "stop_requested":
            requested = True
        if event in ("start", "heartbeat"):
            break
    if last_ms is not None:
        logger.log("RUNNER", "unplanned_stop", previous_activity_ms=last_ms, gap_ms=started_ms - last_ms,
                   stop_requested=requested, message="The prior Live run has no completed stop record")


class Desk:
    def __init__(self, settings: Dict[str, Any], mode: str, client=None, logger=None, state=None,
                 confirm_live: bool = False):
        assert mode in ("dry-run", "demo", "live-check", "live")
        self.env = "live" if mode.startswith("live") else "demo"
        if settings.get("env") != self.env:
            settings = apply_env(settings, self.env)
        self.s, self.mode = settings, mode
        self.dry = mode in ("dry-run", "live-check")
        self.pick, self._pick_model, tfm = check_pick(settings["pick"]) if settings.get("pick") else (None, None, False)
        if self.pick and (self.env != "live" or not isinstance(self, MultiDesk)):
            raise ConfigError("a model pick at Start is for Live on several markets (runtime.multi_market) only")
        if settings.get("copy_account") and (self.env != "live" or not isinstance(self, MultiDesk) or self.pick):
            raise ConfigError("Copying a Demo account requires multi-market Live mode and no model selection")
        # the hub reads the picked model's inputs (lightgbm) and TimesFM's forecast when it needs one, as Demo's
        # model accounts get them; observe never changes a decision
        need = [k for k, on in (("lightgbm", bool(self._pick_model) and self.pick.get("kind") != "compass"), ("timesfm", tfm))
                if on and assist.modes_for(settings, "live")[k] == "off"]
        if need:
            m = assist.models_cfg(settings)
            settings["models"] = {**m, "live": {**(m.get("live") or {}), **{k: "observe" for k in need}}}
        self._pick_tfm = tfm
        enabled = bool((settings.get("live") or {}).get("orders_enabled"))
        live_orders = mode == "live" and (enabled or bool(confirm_live))
        if mode == "live" and not live_orders:
            raise ConfigError('live orders are disabled. Run "py bot.py --live-check" first, then use the '
                              "dashboard's Start Live button, or set \"live\": {\"orders_enabled\": true} yourself.")
        ok = settings["okx"]
        self.client = client or OkxClient(ok["api_key"], ok["secret_key"], ok["passphrase"], ok["base_url"],
                                          ok.get("timeout_s", 10), read_only=self.dry, env=self.env,
                                          allow_live_orders=live_orders)
        self.logger = logger or DeskLogger(resolve_path(settings["logger"]["log_dir"]), secrets=secrets_of(settings))
        self.pause = TechPause()   # a technical fault on any market stops new positions for a minute
        if isinstance(getattr(self.logger, "listeners", None), list):
            self.logger.listeners.append(self.pause.note)
        if isinstance(self.client, OkxClient):   # Pause even if the request eventually succeeded after a rate limit.
            self.client.on_rate_limit = lambda error: self.logger.log("RUNNER", "rate_limit_retry", error=str(error))
        sf = settings["runtime"]["state_file"]
        if self.dry:  # read-only runs never touch the trading state file
            sf = str(Path(sf).with_name("dry_run_state.json"))
        self.state = state if state is not None else StateStore(resolve_path(sf), strict=mode == "live")
        self._shutdown_requested = threading.Event()
        self.stop_file: Optional[Path] = None if self.dry or state is not None else runlock.stop_request_path(self.env)

        # ---- the six modules
        self.scout = Scout(self.client, settings, self.logger)
        self.filter = Filter(settings["filter"])
        an_cfg = dict(settings["analyst"])
        if self.env == "live":   # Live's own strategy, the fast pass, the scan and 's routed trades
            an_cfg["min_score"] = LIVE_MIN_SCORE
        sent = settings["sentiment"]
        an_cfg.update(sentiment_enabled=bool(sent.get("enabled")), sentiment_weight=float(sent.get("weight", 0.15)),
                      sentiment_timeout_s=float(sent.get("timeout_s", 10)))
        fields = AnalystConfig.__dataclass_fields__
        provider = None
        if sent.get("enabled") and sent.get("api_key") and not str(sent["api_key"]).startswith("YOUR_"):
            provider = grok_sentiment_provider(sent["api_key"], sent.get("model", "grok-3"),
                                               float(sent.get("timeout_s", 10)), sent.get("base_url", "https://api.x.ai/v1"))
        self.analyst = Analyst(AnalystConfig(**{k: v for k, v in an_cfg.items() if k in fields}), provider,
                               log=lambda ev, d: None)  # proposals are logged by the runner via logger.signal
        self.risk = None       # needs the instrument spec, built in start()
        self.executor = Executor(self.client, settings, self.logger, self.state, on_fill=self._fill_to_risk)
        self.spec = None
        self.models: Optional[assist.ModelHub] = None   # LightGBM + TimesFM, started by run(); tests inject one
        self._last_bills = 0.0
        self._started_ms = int(time.time() * 1000)
        self._running = True

    # ---------------------------------------------------------------- handoff: EXECUTOR -> RISK
    def _fill_to_risk(self, fill) -> None:
        if self.risk is not None:
            self.risk.on_fill(fill)

    def _account(self) -> Dict[str, Any]:
        """Account config + the withdraw-permission guard, shared by both desks."""
        cfg = (self.client.get("/api/v5/account/config", {}, auth=True) or [{}])[0]
        self.executor.pos_mode = cfg.get("posMode") or "net_mode"
        perms = [p.strip() for p in str(cfg.get("perm") or "").split(",") if p.strip()]
        if self.env == "live" and "withdraw" in perms and not self.dry:
            raise ConfigError("this live API key has WITHDRAW permission. Make a new key with Read + Trade only.")
        return {"cfg": cfg, "perms": perms}

    def _reserved(self) -> set:
        return set()

    def _saved_dir(self) -> Optional[Path]:
        market_dir = getattr(self, "market_dir", None)
        if market_dir is None and self.state.path:
            path = self.state.path
            market_dir = path.with_name(path.stem + "_markets")
        return market_dir

    def _saved_markets(self) -> set:
        """Markets this bot left unfinished state for (written BEFORE every order, so a crash is covered)."""
        ids = set()
        if any(self.state.get(k) for k in ACTIVE_KEYS):   # state from the one-market desk
            ids.add(self.s["instrument"]["inst_id"])
        market_dir = self._saved_dir()
        if market_dir is not None and market_dir.exists():
            if self.mode == "live":
                for aside in market_dir.glob("*.unreadable"):
                    if not aside.with_suffix(".json").exists():
                        raise StateError(f"Only an unreadable copy of {aside.with_suffix('.json')} exists")
            for p in market_dir.glob("*.json"):
                try:
                    d = read_trading_state(p)
                except StateError:
                    if self.mode == "live":
                        raise
                    ids.add(p.stem)   # reconcile the Demo market against OKX
                    continue
                if any(d.get(k) for k in ACTIVE_KEYS):
                    ids.add(p.stem)
        return ids

    def _live_flat(self):
        """Check account-wide venue positions and orders and the local reservations. A no leaves its reason in _flat_why."""
        self._flat_why = self._not_flat()
        return self._flat_why is None

    def _not_flat(self) -> Optional[str]:
        """Why the account is not known to be flat, in plain words, or None. Positions are read last: an order that fills
        between the reads was still listed as an order or is listed as a position."""
        coins = lambda ids: ", ".join(sorted({str(i or "unnamed coin").split("-")[0] for i in ids}))   # noqa: E731
        what = "positions and orders"
        try:
            if held := self._reserved():
                return f"{coins(held)}: the desk still holds a position or an order there"
            for what, path, query in (("stop or target order", "orders-algo-pending", {"ordType": "conditional"}),
                                      ("stop or target order", "orders-algo-pending", {"ordType": "oco"}),
                                      ("order", "orders-pending", {})):
                rows = self.client.get(f"/api/v5/trade/{path}", query, auth=True)
                if not isinstance(rows, list):
                    return f"OKX gave no clear answer about every open {what}"
                if rows:
                    return f"{coins(r.get('instId') for r in rows)}: OKX still has an open {what}"
            what = "position"
            rows = self.client.get("/api/v5/account/positions", {}, auth=True)
            if not isinstance(rows, list):
                return "OKX gave no clear answer about every open position"
            held = [r for r in rows if float(r["pos"]) != 0]
            return f"{coins(r.get('instId') for r in held)}: OKX still has an open position" if held else None
        except Exception as e:  # noqa: BLE001  venue state could not be verified
            return f"OKX gave no clear answer about every open {what} ({type(e).__name__})"

    def _closable(self, saved) -> list:
        """Return saved market records only after every entry order has ended and two venue checks confirm the account is flat."""
        from risk import FLAT_RECHECK_S

        found, self._flat_why = [], None
        for iid in sorted(saved):
            coin = iid.split("-")[0]
            try:
                stores = [self.state] if iid == self.s["instrument"].get("inst_id") else []   # the one-market desk's file
                path = self._saved_dir() / f"{iid}.json"
                stores += [StateStore(path, strict=True)] if path.exists() else []
                stores = [st for st in stores if any(st.get(k) for k in ACTIVE_KEYS)]
            except (StateError, AttributeError, TypeError, KeyError):
                stores = []
            if not stores:
                self._flat_why = f"{coin}: its saved record cannot be read"
                return []
            for st in stores:
                if pend := st.get("pending_entry"):
                    try:
                        row, = self.client.get("/api/v5/trade/order", {"instId": iid, "clOrdId": pend["cl_ord_id"]}, auth=True)
                        ended = (row["clOrdId"], row["instId"]) == (pend["cl_ord_id"], iid) and row["state"] in TERMINAL_STATES
                    except Exception:  # noqa: BLE001  not found, no answer or an unclear one
                        ended = False
                    if not ended:
                        self._flat_why = f"{coin}: OKX does not confirm that the entry order sent earlier has ended"
                        return []
                found.append((iid, st))
        if not self._live_flat():
            return []
        time.sleep(FLAT_RECHECK_S)
        return found if self._live_flat() else []

    def _close_record(self, iid: str, st: StateStore) -> None:
        """Archive and clear a stale local position record when the exchange confirms it has closed."""
        now = int(time.time() * 1000)
        try:
            kept = st.path.with_name(f"{st.path.name}.closed-outside-{now}")
            atomic_write(kept, st.path.read_bytes())
            self.logger.log("RISK", "closed_outside_desk", inst_id=iid, kept=kept.name,
                            record={k: st.get(k) for k in RECORD_KEYS if st.get(k)},
                            message=f"{iid.split('-')[0]}: closed outside the desk. OKX said twice at this start that the "
                                    "whole account has no position and no normal, conditional or oco order (other order "
                                    "kinds were not asked); the old record is kept")
            st.update(**dict.fromkeys(RECORD_KEYS), last_exit_ms=now)
        except OSError as error:
            raise ConfigError(f"{iid}: its old record could not be closed ({type(error).__name__})") from error
        if st.save_error:
            raise ConfigError(f"{iid}: its old record could not be closed ({st.save_error})")

    def _live_policy(self):
        """The effective decision and execution settings, without account credentials."""
        fields = ("analyst", "executor", "filter", "instrument", "models", "risk", "scanner", "opposite_close")
        own = {k: self.s.get(k) for k in fields}
        if (getattr(self, "pick", None) or {}).get("engine"):   # Use the published engine market list when a model copies Demo decisions.
            own["scanner"] = {k: v for k, v in (own["scanner"] or {}).items() if k not in ("coins", "max_contracts")}   # Keep all held positions under watch.
        return {**own, "multi_market": isinstance(self, MultiDesk),
                "venue_account": getattr(self, "_acct_cfg", {}).get("uid")}

    def _live_handoff(self, saved_markets=()):
        """Validate and commit the authorized launch before either desk can reconcile."""
        from tools import live_copy

        root = Path(__file__).resolve().parent
        cfg = self.s.get("copy_account") or {}
        model = getattr(self, "pick", None)
        manual = bool(model and "manual_profile" in model)
        revision = getattr(self, "_launch_revision", None)
        try:
            closing = []

            def flat():
                if not saved_markets:
                    return self._live_flat()
                closing[:] = self._closable(saved_markets)   #
                return bool(closing)

            with live_copy.selection_gate(root, self.logger.dir, flat, int(time.time() * 1000), os.getpid(),
                                          manual=manual) as gate:
                saved, previous, commit = gate
                if revision is not None and revision != live_copy.choice_revision(saved):
                    raise ConfigError("The saved Live selection changed before Start")
                request = getattr(self, "_launch_request", None)
                dashboard_args = getattr(self, "_launch_args", None)
                if revision is not None or manual:
                    live_copy.verify_launch(root, request, dashboard_args, saved, previous, manual=manual)
                matches = live_copy.matches_choice(saved, cfg, model)
                if manual and (not matches or dashboard_args is None or revision is None):
                    raise ConfigError("The saved model requires its matching owner-confirmed dashboard Start")
                if cfg.get("variant_id"):
                    if not matches and (live_copy.referenced(cfg) or saved and not getattr(self, "_dashboard_launch", False)):
                        raise ConfigError("The saved Live approval changed before Start")
                    checked, why = live_copy.start_variant(root, cfg["variant_id"], cfg["policy_id"])
                    if checked is None or live_copy.binding(checked) != live_copy.binding(cfg):
                        raise ConfigError(why or "The exact Demo selection changed before Start")
                elif cfg:
                    checked = copy_account(cfg["name"], root)
                    if checked != cfg or getattr(self, "_launch_account_pin", None) not in (None, live_copy.account_pin(cfg)):
                        raise ConfigError("The copied Demo account changed before Start")
                if model:
                    self.pick, self._pick_model, self._pick_tfm = check_pick(model, root)

                start = live_copy.start_selection(cfg, model, self._live_policy())
                start.update(launch_request=request, launch_source="dashboard" if dashboard_args is not None else "cli")
                resume = previous.get("follow") if previous.get("start_identity") == start["start_identity"] else None
                local_follow = self.state.get("b240_follow") if hasattr(self, "state") else None
                if previous.get("start_identity") == start["start_identity"] and (
                        live_copy.follow_selection(start, local_follow)["identity"] == previous.get("identity")):
                    resume = local_follow or resume
                selection = live_copy.follow_selection(start, resume)
                if not commit(selection, release_saved=matches, manual_request=request):
                    why = getattr(self, "_flat_why", None)
                    raise ConfigError("Live must be verified flat with no unresolved or resting orders before switching accounts"
                                      + (f". {why}" if why else "")
                                      + (". On file here: " + ", ".join(sorted(i.split("-")[0] for i in saved_markets))
                                         if saved_markets else ""))
                for iid, st in closing:
                    self._close_record(iid, st)
                self._start_selection = start
                if hasattr(self, "state") and self.state.get("b240_follow") != resume:
                    self.state.set("b240_follow", resume)
        except (OSError, ValueError, RecursionError) as error:
            raise ConfigError(f"Live selection could not be committed: {error}") from error

    _b406_handoff = _live_handoff  # Older offline handoff probes exercise this same gate.

    # ---------------------------------------------------------------- startup
    def start(self) -> None:
        L = self.logger
        if self.env == "live":
            log_live_gap(L, self._started_ms)
        L.log("RUNNER", "start", mode=self.mode, env=self.env, inst_id=self.s["instrument"]["inst_id"],
              leverage=self.s["instrument"]["leverage"], exit_rule=self.s["risk"].get("exit_rule"),
              strategies=list(scan_strategies(self.s, self.env)),   # what this run trades
              coins=list((self.s.get("scanner") or {}).get("coins") or []),   # empty = every scanned coin
              max_daily_loss_pct=self.s["risk"].get("max_daily_loss_pct"),   # for the dashboard
              pick=self.pick, client=repr(self.client))   # the selected model and strategies, or None
        self._log_pick()
        if self.executor.entry != "market":   # only the multi-market desk follows a resting limit entry
            L.log("RUNNER", "entry_fallback", entry=self.executor.entry,
                  message=f"limit entries ({self.executor.entry}) need the multi-market desk: market orders instead")
            self.executor.entry = "market"
        require_credentials(self.s)
        spec, validated, errs = self.scout.validate_instrument(force=True)
        if spec is None or not validated:
            raise SystemExit(f"Instrument check failed: {errs}")
        acct = self._account()
        self._acct_cfg = acct["cfg"]
        if self.env == "live":
            spec = replace(spec, settle_ccy=settlement_currency(self.executor.inst_id, spec.settle_ccy, acct["cfg"]))
        self.spec = spec
        self.risk = LiveRisk(self.client, self.s, self.state, spec, self.logger, dry_run=self.dry, pause=self.pause)
        funds = self.executor.account_funds(spec)
        L.log("RUNNER", "account", env=self.env, pos_mode=self.executor.pos_mode, permissions=acct["perms"],
              equity=funds["equity"], available_margin=funds.get("available"), settle_ccy=funds.get("ccy"),
              total_eq_usd=funds.get("total_eq_usd"))
        if self.mode == "live":
            leverage = self.client.get("/api/v5/account/leverage-info",
                                       {"instId": self.executor.inst_id, "mgnMode": self.executor.td_mode}, auth=True)
            if not leverage or any(float(row.get("lever") or 0) != float(self.executor.leverage) for row in leverage):
                raise ConfigError("Live leverage at OKX does not match the configured leverage.")
        elif not self.dry:
            self.executor.ensure_leverage()
        if self.env == "live" and not self.dry:
            self._live_handoff(self._saved_markets())
        # restart safety: EXECUTOR resolves any half-sent entry first, then RISK re-attaches stops
        self.executor.reconcile()
        self.risk.reconcile()
        if not self.dry:
            self.risk.start()      # independent monitor thread
        L.log("RUNNER", "ready", mode=self.mode)

    # ---------------------------------------------------------------- one signal cycle
    def _observe_btc_trend(self, snap: Dict[str, Any]) -> None:
        """Log an observation (never an order) when a BTC down- or uptrend starts at the latest completed
        five-minute interval. Each direction keeps its own last-reported interval in state."""
        iid = snap["inst_id"]
        if not iid.startswith("BTC-"):
            return
        close_ms = snap["taken_at_ms"] // 300_000 * 300_000
        candles = snap["candles"]
        for signals, key, event, word in ((trend_short_signals, "btc_trend_observed_", "trend_short_observed", "downtrend"),
                                          (trend_long_signals, "btc_trend_long_observed_", "trend_long_observed", "uptrend")):
            key += iid
            if close_ms <= self.state.get(key, 0):
                continue
            # Include the previous full window so a trend already in progress does not trigger again.
            if any(i >= 24 and candles[i]["ts"] + 60_000 == close_ms for i in signals(candles, cost_bps=14.0)):
                self.logger.log("ANALYST", event, ref=f"{iid}:{close_ms}", inst_id=iid, candle_close_ms=close_ms,
                                message=f"BTC {word} seen ({self.env.capitalize()} observation)")
                self.state.set(key, close_ms)

    def _models_allow(self, rec: Dict[str, Any], signal_id: str) -> bool:
        """Log one model record (unless every model is off); True when the entry may go on to RISK."""
        if any(rec[m]["mode"] != "off" for m in assist.MODELS) or "one_model" in rec:
            self.logger.log("ANALYST", "model_decision", ref=signal_id, **rec)
        return rec["decision"] == "enter"

    def _log_pick(self) -> None:
        """Log the exact model and strategies confirmed at Start."""
        p = self.pick
        if not p:
            return
        model = (f"{p.get('label') or p['file']} version {p.get('version')}" + ("" if p.get("proven") else ", unproven")
                 if p.get("file") else "no model")
        self.logger.log("RUNNER", "live_pick", pick=p, b240_follow="off for this run",
                        message=f"Model confirmed at Start: {model}. Strategies: {', '.join(p['strategies'])}. "
                                "Automatic follow is off for this run.")

    def _pick_veto(self, sid: str, strategy: str, iid: str, side: str, score: Any, raw: Any,
                   candles: List[Dict[str, Any]]) -> Optional[str]:
        """Use the shared Demo evaluator with Live inputs and record its decision once per signal."""
        p = self.pick
        if not p or not p.get("file") or p.get("kind") == "compass":
            return None
        try:   # the lab loaded at Start (check_pick); a fault here leaves the signal, never trades it unjudged
            bps, why = _pick_lab().model_says(self._pick_model, strategy, iid, {"action": side, "score": score,
                                                                                "raw_score": raw}, candles, self.models)
        except Exception as e:  # noqa: BLE001  a model fault leaves the signal, as in Demo
            bps, why = None, f"the model failed: {type(e).__name__}"
        problem = why
        why = why or (None if bps > 0 else f"the model expects {bps:+.1f} bps after costs")
        self.logger.log("ANALYST", "model_decision", ref=sid, inst_id=iid, action=side, decision="skip" if why else "enter",
                        one_model={"mode": "pick", "strategy": strategy, "file": p["file"], "version": p.get("version"),
                                   "unproven": not p.get("proven"), "problem": problem,
                                   "expected_bps": None if bps is None else round(bps, 2)},
                        **({"veto": why} if why else {}))
        return why

    @staticmethod
    def _models_why(rec: Dict[str, Any]) -> str:
        return rec.get("veto") or f"score {rec['base_score']} -> {rec['final_score']} < {rec['min_score']}"

    def _note_switches(self) -> None:
        """Log each change to the Live switches when the bot reads it."""
        if self.env != "live":
            return
        now = assist.read_small(assist.switches_path())
        if now != getattr(self, "_switches_seen", None):
            self._switches_seen = now
            self.logger.log("RUNNER", "live_switch", switches=now,
                            message="Live settings applied from the dashboard")

    def cycle(self) -> Dict[str, Any]:
        L = self.logger
        self.executor.settle_pending()   # an entry whose outcome was unknown is followed until OKX answers
        snap = self.scout.take_snapshot()                         # SCOUT (logs its own snapshot)
        snapshot = snap.to_dict()
        if self.models is not None:
            self.models.watch([snap.inst_id])
        self._observe_btc_trend(snapshot)
        fres = self.filter.check(snap)                            # FILTER
        L.filter_result(fres)
        if not fres.approved:
            return {"stage": "filter", "reasons": fres.reasons}
        prop = self.analyst.evaluate(snapshot)                    # ANALYST
        L.signal(prop)
        if not prop.is_trade:
            return {"stage": "analyst", "action": prop.action, "reason": prop.reason}
        rec = assist.evaluate(self.models, self.s, self.env, prop.inst_id, prop.action, prop.score,
                              float(prop.components.get("technical_score", prop.score)), self.analyst.cfg.min_score,
                              _norm_candles(snapshot.get("candles", [])), int(time.time() * 1000))
        if not self._models_allow(rec, prop.signal_id):          # LightGBM / TimesFM in assist mode
            return {"stage": "models", "inst_id": prop.inst_id, "reason": self._models_why(rec)}
        ref = prop.entry_ref_px or snap.mark_px
        return self._enter(self.risk, self.executor, self.spec, prop, fres, snap.taken_at_ms, ref,
                           snap.mark_px or ref, self.executor.equity_usd())

    _deadline_ms: Optional[int] = None   # the minute round's end; no new order is sent from then on
    _short: Dict[str, list] = {}   # position OKX lists without live stops for its whole size: [checks in a row, since when]

    def _short_block(self) -> Optional[str]:
        """Explain why repeated checks for missing exchange-stop coverage temporarily block new entries."""
        bare = sorted(iid for iid, (checks, _) in self._short.items() if checks > 1)
        return f"{', '.join(bare)}: OKX shows no live stop for the whole position" if bare else None

    @protection   # its stop's candle reads never wait behind a scan
    def _enter(self, risk, executor, spec, prop, fres, snapshot_ts, ref_px, price, equity, **last) -> Dict[str, Any]:
        """RISK veto, then EXECUTOR, for one approved signal on one market. last: an engine model's last question (Executor.try_enter)."""
        L = self.logger
        if why := self._short_block():
            L.log("RISK", "veto", ref=prop.signal_id, inst_id=prop.inst_id, reason=why)
            return {"stage": "risk", "inst_id": prop.inst_id, "reason": why}
        sig = prop.to_dict()
        own = (sig.get("components") or {}).get("exit") or {}
        sig["ref_px"] = price if own.get("exact_b277") is not None else ref_px
        rappr = risk.pre_trade_check(sig, equity)                # RISK veto
        L.approval(rappr)
        approvals = {
            "FILTER": {"module": "FILTER", "signal_id": prop.signal_id, "snapshot_ts": snapshot_ts,
                       "approved": fres.approved, "reason": "; ".join(fres.reasons) or "pass", "at_ms": fres.checked_at_ms},
            "ANALYST": {"module": "ANALYST", "signal_id": prop.signal_id, "snapshot_ts": prop.snapshot_ts,
                        # a routed recipe signal without a score has no cut in Demo either
                        "approved": prop.is_trade and (prop.score is None or prop.score >= self.analyst.cfg.min_score
                                                       or bool((prop.components or {}).get("follow"))),   #
                        "reason": prop.reason, "at_ms": prop.created_ts},
            "RISK": rappr,
        }
        if not rappr.approved:
            return {"stage": "risk", "inst_id": prop.inst_id, "reason": rappr.reason}
        quote_deadline = (prop.components or {}).get("compass_quote_deadline_ms")
        if quote_deadline is not None and time.time() * 1000 > quote_deadline:
            return {"stage": "expired", "inst_id": prop.inst_id, "reason": "the Compass executable quote expired"}
        if self._deadline_ms is not None and time.time() * 1000 >= self._deadline_ms:   #
            L.log("RUNNER", "round_expired", stage="order", ref=prop.signal_id, inst_id=prop.inst_id,
                  cutoff_ms=self._deadline_ms - 60_000, message=f"{prop.inst_id}: not sent, the round ran past its minute")
            return {"stage": "expired", "inst_id": prop.inst_id, "reason": "the round ran past its minute"}
        if self.dry:
            plan = executor.plan(spec, price)
            why_not = executor.check_approvals(prop, approvals)
            L.log("EXECUTOR", "dry_run_would_enter", ref=prop.signal_id, inst_id=prop.inst_id, action=prop.action,
                  sz=plan["sz"], gross_value=plan["gross_value"], cap=plan["cap_value"], cap_pct=plan["cap_pct"],
                  sizing=plan["reason"], code=plan["code"], gate=why_not or "all three approvals match")
            return {"stage": "dry_run", "inst_id": prop.inst_id, "sz": plan["sz"]}
        res = executor.try_enter(prop, approvals, spec, price, **last)   # EXECUTOR
        if res.status == "expired":
            return {"stage": "expired", "inst_id": prop.inst_id, "reason": res.reason}
        return {"stage": "executor", "inst_id": prop.inst_id, "status": res.status, "reason": res.reason,
                "filled": res.filled}

    def _enter_followed(self, risk, executor, spec, prop, fres, snapshot_ts, ref_px, price, equity) -> Dict[str, Any]:
        """One entry from the followed Demo account at its own leverage and
        Demo's size rule (paper_lab.open_position: margin = equity x MARGIN_PCT, notional = margin x leverage, whole
        lots down; OKX's margin check stays the last limit), at the market as Demo (never the Start choice's resting
        limit entry, whose later fill would lose the exit plan). The leverage is set on OKX first: a failure means no
        entry. The desk's own leverage, size cap and entry kind are back afterwards, whatever happens, and an entry
        that was not sent leaves no exit plan waiting."""
        fol, saved = prop.components["follow"], (executor.leverage, executor.cap_ladder, executor.entry)
        executor.leverage, executor.cap_ladder, executor.entry = fol["lev"], [fol["notional_pct"]], "market"
        res: Dict[str, Any] = {"stage": "error", "inst_id": prop.inst_id}
        try:
            if not self.dry:
                try:
                    _ensure_leverage(executor, risk)
                except Exception as e:  # noqa: BLE001
                    self.logger.error("EXECUTOR", f"{prop.inst_id}: leverage {fol['lev']}x could not be set: "
                                                  f"{type(e).__name__}: {e}")
                    res = {"stage": "leverage", "inst_id": prop.inst_id, "reason": f"leverage {fol['lev']}x could not be set"}
                    return res
            res = self._enter(risk, executor, spec, prop, fres, snapshot_ts, ref_px, price, equity)
            return res
        finally:
            executor.leverage, executor.cap_ladder, executor.entry = saved
            if res.get("stage") != "executor" or res.get("status") in ("skipped", "duplicate"):
                risk.state.set("next_exit", None)   # not sent: no exit plan waits for a fill

    # ---------------------------------------------------------------- accounting
    def accounting(self) -> None:
        now = time.time()
        if now - self._last_bills < float(self.s["logger"].get("bills_poll_s", 60)):
            return
        self._last_bills = now
        try:
            bills = self.client.get("/api/v5/account/bills",
                                    {"instType": self.s["instrument"]["inst_type"], "limit": "100"}, auth=True)
            # only bills created while this desk runs count toward this session's fees/funding
            self.logger.ingest_bills([b for b in bills or [] if int(b.get("ts") or 0) >= self._started_ms])
            eq = self.executor.equity_usd()
            self.logger.equity(eq)
            if eq > 0:
                self._track(eq)   # drawdown peak + the day's starting equity for the daily limit
        except Exception as e:  # noqa: BLE001
            self.logger.error("LOGGER", f"accounting poll failed: {type(e).__name__}: {e}")
        self.sync_trades()

    STABLE = ("USD", "USDC", "USDT", "USDG")   # a transfer in one of these is its amount in dollars

    def _track(self, eq: float) -> None:
        """Drawdown peak and day start for the loss limits, corrected for money moved in or out of the account.
        The limit that now stops new entries (or None) goes to the state file for the dashboard."""
        if not (math.isfinite(eq) and eq > 0):   # an unreadable balance never becomes the peak or the day start
            return
        if self.state.get("transfers_ms") is None:
            # Initialize the loss-limit baselines before counting exchange transfers.
            self.state.update(transfers_ms=int(time.time() * 1000), equity_peak=eq, day_start_equity=eq)
            moved = 0.0
        else:
            moved = self._moved()
        why = entry_block(track_equity(self.state, eq, moved), eq, self.s["risk"])
        if why != self.state.get("entry_block"):
            self.state.set("entry_block", why)
            if why and "daily limit" in why and self.env == "live":   # every model in assist back to observe
                for k in assist.guard_stop_all(f"the daily loss limit was hit: {why}", int(time.time() * 1000)):
                    self.logger.log("RISK", "model_guard_off", model=k, why=why,
                                    message=f"{k} stopped by its guard: the daily loss limit was hit")

    def _moved(self) -> float:
        """Dollars transferred into (+) or out of (-) the trading account since the last reading, from OKX's
        transfer bills. A failed read counts nothing: the transfer then reads as profit or loss, the strict side.
        shortcut: a transfer in another coin than STABLE is not counted, value it from the balance details when one
        shows up as transfer_not_counted. A transfer that lands between the balance read and this read can leave
        the peak too high (never too low); the dashboard then shows the block, add a reset when that happens."""
        try:
            bills = self.client.get("/api/v5/account/bills", {"type": "1", "limit": "100"}, auth=True) or []
            since = int(self.state.get("transfers_ms") or 0)
            new = [b for b in bills if str(b.get("type")) == "1" and int(b.get("ts") or 0) > since]   # never a trade bill
            counted = [b for b in new if str(b.get("ccy", "")).upper() in self.STABLE]
            moved = sum(float(b.get("balChg") or 0) for b in counted)
        except Exception as e:  # noqa: BLE001
            self.logger.error("RISK", f"cannot read transfers: {type(e).__name__}: {e}")
            return 0.0
        if not new:
            return 0.0
        self.state.set("transfers_ms", max(int(b["ts"]) for b in new))
        self.logger.log("RISK", "money_moved", amount=round(moved, 8), transfers=len(counted),
                        transfer_not_counted=[b.get("ccy") for b in new if b not in counted])
        return moved

    def _db_put(self, table: str, rows: List[Dict[str, Any]], drop: Optional[tuple] = None) -> None:
        """Queue a database copy without blocking trading or protection, and log any write failure."""
        try:
            if getattr(self, "_db", None) is None:
                from tools import desk_db
                folder = Path(getattr(self.logger, "dir", ""))   # the log writer's own folder: logs/<env>
                if folder.parent.name != "logs":   # not the bot's own layout (a test's stand-in logger): no database
                    self._db = False
                    return
                self._db = desk_db.Writer(folder.parent.parent, log=lambda said: self.logger.log("LOGGER", "db_write_failed",
                                                                                                  error=said))
            if self._db:
                self._db.put(table, rows, drop)
        except Exception:  # noqa: BLE001
            pass

    def sync_trades(self, force: bool = False) -> None:
        """Read-only: closed trades from OKX Position History for the dashboard (logs/<env>/closed_trades.json)."""
        now = time.time()
        if not force and now - getattr(self, "_last_trades", 0.0) < float(self.s.get("trades", {}).get("sync_s", 120)):
            return
        self._last_trades = now
        try:
            v = trade_history.refresh(self.client, resolve_path(self.s["logger"]["log_dir"]),
                                      int(self.s.get("trades", {}).get("history_days", 90)))
            self.logger.log("LOGGER", "trades_synced", rows=len(v["rows"]), totals=v["totals"])
            try:   # the same view into the database; its open rows are replaced each sync
                from tools import desk_db
                self._db_put("trades", desk_db.live_trade_rows(v), drop=("id LIKE 'live-open:%'", ()))
            except Exception:  # noqa: BLE001
                pass
            router = getattr(self, "router", None)   #: each version's own Live result
            if router is not None:
                try:
                    router.settle(v["rows"], v.get("unrealized") if v.get("unrealized_available") else None,
                                  int(now * 1000))
                except Exception as e:  # noqa: BLE001
                    self.logger.log("RISK", "live_route_failed", error=f"{type(e).__name__}: {e}"[:200])
            if self.env == "live":   # the assist trades' results, and a model that keeps losing goes back
                for x in assist.guard_settle(v["rows"], int(now * 1000)):
                    self.logger.log("RISK", "model_guard_off", model=x["model"], why=x["why"],
                                    message=f"{x['model']} stopped by its guard: {x['why']}")
        except Exception as e:  # noqa: BLE001
            self.logger.error("LOGGER", f"closed-trades sync failed: {type(e).__name__}: {e}")

    # ---------------------------------------------------------------- run / stop
    def _stop_requested(self) -> bool:
        if self._shutdown_requested.is_set():
            return True
        if self.stop_file is None or not self.stop_file.exists():
            return False
        try:
            self.stop_file.unlink()
        except OSError:
            pass
        self.logger.log("RUNNER", "stop_requested", source="dashboard")
        return True

    def _wait(self, seconds: float) -> None:
        end = time.time() + seconds
        while self._running and time.time() < end:
            if self._stop_requested():
                self._running = False
                return
            time.sleep(min(1.0, max(0.0, end - time.time())))

    def _settled_one_model(self):
        """Load the model and metadata from the same promotion generation."""
        f = assist.model_path("models/lightgbm_all.txt", (self.s.get("risk") or {}).get("exit_rule"))
        try:
            return settled_pair(self.models._load_one_model, f, assist.ROOT / "logs" / "training" / PROMOTION_JOURNAL)
        except LookupError:
            raise assist.ModelUnavailable("the champion is being replaced: it loads at the next start") from None

    def run(self, once: bool = False) -> None:
        if self.stop_file is not None and self.stop_file.exists():
            self.stop_file.unlink()   # a stop request left from before this start
        self.start()
        if self.models is None:   # loads in its own thread; until then entries use the base decision
            reader = (live_inputs.LiveInputs(   # Live keeps FRED's rows and the books
                **live_inputs.SOURCES, keep=Path(__file__).resolve().parent / "data" if self.env == "live" else None)
                if isinstance(self.client, OkxClient) else None)   # the real exchange only: a test desk never goes online
            self.models = assist.ModelHub(self.s, self.env, self.state.path or resolve_path(self.s["runtime"]["state_file"]),
                                          self.logger, inputs=reader, one_factory=self._settled_one_model)
            if reader is not None:   # accel's volume from Binance, also when the models are off
                self.volumes = reader.minute_volumes
        if self._pick_tfm and "15m" not in getattr(self.models, "bars", ["15m"]):
            self.models.bars.append("15m")   # the running 15-minute candle's forecast, as Demo's model reads it
        self.models.start()
        if hasattr(self, "market_scanner"):   # the flow is read before the first round
            self._watch_models([s.inst_id for s in self.market_scanner.eligible])
        at, slot = float(live_inputs.DECIDE_AT_S), None   # the same moment as Demo; not settings
        try:
            while self._running and not self._stop_requested():
                if not once or self.mode == "live":   # every round waits for its slot, after reconcile and monitor
                    if slot is not None and time.time() - slot >= 60:
                        self.logger.log("RUNNER", "missed_slot", missed=int((time.time() - slot) // 60),
                                        message="the last round ran past the next decision moment")
                    self._wait(seconds_to_scan(time.time(), at))
                    if not self._running:
                        break
                    slot = time.time() - (time.time() - at) % 60   # the scheduled slot, not the moment it woke
                try:
                    out = self.cycle()
                    self.logger.log("RUNNER", "cycle", **out)
                except Exception as e:  # noqa: BLE001  one bad cycle never kills the Risk monitor
                    self.logger.error("RUNNER", f"cycle failed: {type(e).__name__}: {e}")
                self.accounting()
                if once:
                    break
        finally:
            self.shutdown()

    def _recap(self) -> Dict[str, Any]:
        """Summarize this session and its model input failures by source."""
        inputs = getattr(self.models, "inputs", None)
        return {**self.logger.recap(self._started_ms), "input_errors": dict(getattr(inputs, "errors", None) or {})}

    def shutdown(self) -> None:
        self._running = False
        if self.models is not None:
            self.models.stop()
        if self.risk is not None:
            self.risk.stop()
        self.logger.log("RUNNER", "stopped", recap=self._recap())
        if not self.dry and self.state.get("risk_position"):
            print(f"NOTE: a {self.env} position is still open. Its stop-market order stays on OKX; "
                  "restart the bot to resume trailing.")


def _ensure_leverage(executor: Any, risk: Any) -> None:
    """Store the leverage confirmed by the exchange for calculating the position's displayed stake."""
    risk.okx_lever = None
    executor.ensure_leverage()
    risk.okx_lever = float(executor.leverage)


class LiveRisk(RiskManager):
    """Recover a missing exchange stop from history, without changing replay's risk implementation."""

    stop_trigger_grace_cap_s = 30

    def read_algo(self, algo_id):
        position = self.state.get("risk_position") or {}
        if (position.get("triggered_stop") or {}).get("algo_id") == algo_id:
            return {"algoId": algo_id, "state": "effective"}
        stop = self.state.get("stop") or {}
        if str(stop.get("algo_id")) != str(algo_id):
            return super().read_algo(algo_id)
        try:
            row = super().read_algo(algo_id)
        except OkxError as error:
            if error.code != "51603":
                raise
            row = None
        if not row:
            history = self.client.get("/api/v5/trade/orders-algo-history", auth=True,
                                      params={"ordType": "conditional", "algoId": algo_id})
            row = self._one_algo(history, algo_id)
        if (position and row and row.get("state") in ("effective", "partially_effective")
                and self._own_stop_row(row, algo_id, position.get("side"), position.get("pos_side_param"),
                                       stop.get("algo_cl_ord_id"))):
            # Keep the fired order separate from the replacement stop, across passes and restarts.
            receipt = {"algo_id": algo_id, "px": stop.get("px")}
            self.state.set("risk_position", {**position, "triggered_stop": receipt})
        return row

    def _handle_flat(self, stop):
        position = self.state.get("risk_position") or {}
        return super()._handle_flat(position.get("triggered_stop") or stop)


class VersionRisk(LiveRisk):
    """Apply the admitted strategy's frozen exit settings with the usual stop cap.
    Opposite signals are bound to the position side and opening time, and the exchange stop stays until its close fills.
    The dashboard stake uses the sizing value and confirmed leverage when both are available."""

    def __init__(self, client: Any, settings: Dict[str, Any], state: Any, instrument: Any, *a: Any, **kw: Any):
        super().__init__(client, settings, state, instrument, *a, **kw)
        self._spec = instrument
        self.okx_lever: Optional[float] = None   # set by _ensure_leverage when OKX confirmed it for an order

    def _position_lifetime(self, pos, live):
        now = super()._position_lifetime(pos, live)
        if (pos.get("exit_overrides") or {}).get("replay_episode") and not now.get("exit_overrides"):
            self._ev("replay_trade_lost", held=live["side"],
                     reason="OKX's position is not provably the one of Demo's trade: Demo's closes no longer reach it")
        return now

    def _book_fill_exit(self, pos, fill, nxt):
        cid = _g(fill, "cl_ord_id")
        filled = self._stamp(_g(fill, "fill_time"))
        if filled and pos.get("awaiting_identity_ms") and pos.get("entry_cl_ord_id") in (None, cid):
            # Use the exchange fill time until the exchange lists the position.
            pos["awaiting_identity_ms"] = filled + 1000
        planned = (nxt or {}).get("cfg") or {}
        first = bool(cid and (nxt or {}).get("cl_ord_id") == cid and planned.get("compass_target_basis"))
        own = planned if first else pos.get("exit_overrides") or {}
        basis = own.get("compass_target_basis")
        if not basis:
            return super()._book_fill_exit(pos, fill, nxt)
        if not first and nxt and nxt.get("cl_ord_id") == cid:
            return super()._book_fill_exit(pos, fill, nxt)

        pending = self.state.get("pending_entry") or {}
        booked = own.get("compass_entry") or {}
        previous = own.get("compass_target_fill") or {}
        oid = _g(fill, "ord_id") or _g(fill, "ordId")
        acc = _f(_g(fill, "acc_fill_sz") or _g(fill, "accFillSz"), 0)
        if (not cid or pending.get("cl_ord_id") != cid or not oid or not pending.get("signal_id")
                or any(known and known != oid for known in (pending.get("ord_id"), booked.get("ord_id")))
                or _g(fill, "inst_id") != self.inst.inst_id or _g(fill, "signal_id") != pending.get("signal_id")
                or basis["side"] != pending.get("pos_side") or basis["side"] != _g(fill, "pos_side")
                or not math.isfinite(acc) or acc <= 0
                or (not first and (booked.get("cl_ord_id") != cid or acc < booked["sz"]))):
            return False

        own = {**own, "compass_entry": {"cl_ord_id": cid, "ord_id": oid, "sz": acc}}
        current = previous.get("ord_id") == oid and previous.get("sz") == acc
        avg = _f(_g(fill, "avg_px") or _g(fill, "avgPx"), 0)
        usable_average = math.isfinite(avg) and avg > 0
        corrected = usable_average and _g(fill, "state") in TERMINAL_STATES and avg != previous.get("avg_px")
        if not current or corrected:
            own.pop("compass_target_fill", None)
            if usable_average:
                from engine.decisions.compass_live import fill_target

                variant, px = fill_target(own, avg, self.cfg)
                if math.isfinite(px) and px > 0:
                    own["compass_target_fill"] = {"ord_id": oid, "sz": acc, "avg_px": avg, "variant": variant, "px": px}
        pos["exit_overrides"] = own
        return first

    def on_fill(self, fill: Any) -> None:
        super().on_fill(fill)
        try:   # display data only; never in the way of an order or a stop
            with self._lock:
                pos, sp = self.state.get("risk_position") or {}, self._spec
                ct = float(getattr(sp, "ct_val", 0) or 0) * float(getattr(sp, "ct_mult", 1) or 1)
                lev = float(self.okx_lever or 0)   # confirmed on OKX for this order (follow, copy, pick, Start)
                if not pos.get("opened_ms") or "ct_val" in pos or ct <= 0 or lev <= 0 \
                        or getattr(sp, "ct_type", "") == "inverse":   # inverse: P/L in the coin, no quote stake
                    return
                self.state.set("risk_position", {**pos, "ct_val": ct, "lever": lev})
                self.desk_state.set("stakes", (self.desk_state.get("stakes") or [])[-199:] + [
                    {"inst_id": self.inst.inst_id, "opened_ms": pos["opened_ms"], "ct_val": ct, "lever": lev}])
        except Exception:  # noqa: BLE001
            pass

    def _protect(self, live: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        res = super()._protect(live)
        ask, pos = self.state.get("close_asked"), self.state.get("risk_position") or {}
        if ask is None:
            return res
        identity = self._close_identity(pos)
        if not isinstance(ask, dict) or not identity or any(ask.get(k) != v for k, v in identity.items()):
            self.state.set("close_asked", None)
            return res
        reason = ask.get("reason")
        if ask.get("compass"):
            own = pos.get("exit_overrides") or {}
            valid = own.get("compass_strategy") in ("ema", "ema5") and ask["compass"] == own.get("version_id")
        elif ask.get("replay"):
            from tools import live_copy
            episode = (pos.get("exit_overrides") or {}).get("replay_episode")
            valid = isinstance(episode, dict) and ask["replay"] == live_copy.episode_id(episode)
        elif ask.get("b277"):
            exact = (pos.get("exit_overrides") or {}).get("exact_b277") or {}
            valid = ask["b277"] == exact.get("policy_id")
        else:
            valid, reason = self.settings.get("opposite_close"), "opposite signal"
        if not valid or not reason:
            self.state.set("close_asked", None)
        elif res.get("action") in ("placed", "hold", "amended", "amend_failed"):
            live = self._discretionary_close_position()
            if live:
                return self._close_remaining(live, reason=reason, close_request=ask)
        return res

    def _exit_cfg(self, pos: Dict[str, Any]) -> Dict[str, Any]:
        own = pos.get("exit_overrides")
        if not (own and own.get("version_id")):
            return super()._exit_cfg(pos)
        if exact := own.get("exact_b277"):
            # Keep the levels from the confirmed hour through partial fills and restart. The generic
            # monitor still reconciles exchange protection and enforces its stop cap and liquidation floor.
            entry = float(pos["entry_px"])
            sign = 1 if pos["side"] == "long" else -1
            remaining = (exact["deadline_ms"] - int(pos.get("opened_ms") or exact["cutoff_ms"])) / 60_000
            pos["exit_rule"] = "B277"
            stop = exact["stop"]
            if exact["strategy"] in new_rules.MOVING:   # as Demo; the monitor's confirmed stop is its floor, so it only comes closer
                stop = float(new_rules.next_stop(exact["strategy"], pos["side"], entry, stop, stop, float(pos.get("best_px") or entry)))
            return {**self.cfg, "stop_mode": "pct",
                    "initial_stop_pct": min(sign * (entry - stop) / entry, self.cfg["initial_stop_pct"]),
                    "take_profit_pct": sign * (exact["target"] - entry) / entry if exact["target"] is not None else 0,
                    "breakeven_trigger_pct": 0, "trail_activation_pct": math.inf, "sr_lookback": 0,
                    "milk_trigger_bps": None, "max_hold_minutes": max(1 / 60_000, remaining),
                    "time_exit_skip_if_trailing": False}
        if own.get("frozen_atr"):   # always Demo's frozen ATR (live_copy.plan), even if a pre-fill pass read Live's own
            pos.update(atr=float(own["frozen_atr"]), atr_bar=own.get("atr_bar"))
        desk, rule_keys = self.cfg, set().union(*map(set, EXIT_RULES.values()))
        self.cfg = {**{k: v for k, v in desk.items() if k not in rule_keys}, **own,
                    "initial_stop_pct": min(float(own.get("initial_stop_pct") or 1), float(desk["initial_stop_pct"]))}
        if own.get("compass_strategy") and desk.get("first_stop_cap_pct"):
            self.cfg["first_stop_cap_pct"] = min(desk["first_stop_cap_pct"], own.get("first_stop_cap_pct") or 1)
        if own.get("hold_until_ms") and pos.get("opened_ms"):   # an engine trade ends at Demo's own moment, however late it filled here
            self.cfg["max_hold_minutes"] = max(1 / 60_000, (own["hold_until_ms"] - int(pos["opened_ms"])) / 60_000)
        pos.pop("exit_overrides")
        try:
            return super()._exit_cfg(pos)   # its ATR is read on the recipe's own candle size (fetch_atr reads self.cfg)
        finally:
            pos["exit_overrides"], self.cfg = own, desk

    listed: Optional[list] = None   # the waiting stops as OKX listed them in this check, None: not read

    def _pending_algos(self):
        self.listed = None
        self.listed = super()._pending_algos()
        return self.listed

    def _place_stop(self, pos, sz, px, calc):
        own = pos.get("exit_overrides") or {}
        if pos.get("unseen") and (own.get("exact_b277") or own.get("attach_stop_pct")):   # an engine trade's own distance too, never the general one
            # The base monitor's unseen-fill guard calls this before the position is listed.
            entry = float(pos["entry_px"])
            calc = compute_required_stop(pos["side"], entry, entry, self._exit_cfg(pos), tick=self.inst.tick_sz)
            px = calc["required"]
        return super()._place_stop(pos, sz, px, calc)

    def _one_way(self, action: Any) -> Optional[str]:
        """At most 6 positions in one direction, the same rule as Demo (engine/risk/limits.py). Demo refuses first;
        this counts what Demo can not know. A market with an entry out, or a side OKX does not name, counts as the same side."""
        try:
            rows = self.fetch_open_positions()
            sides = [r["pos_side"] if r["pos_side"] in ("long", "short") else "long" if float(r["pos"]) > 0 else "short" for r in rows]
        except Exception as e:  # noqa: BLE001  cannot verify: no entry
            return f"cannot verify the direction of the open positions: {type(e).__name__}"
        waiting = set(self.reserved() if self.reserved else ()) - {r["inst_id"] for r in rows}
        return limits.refusal(sides + [None] * len(waiting), "long" if action == "LONG" else "short")

    def pre_trade_check(self, signal: Any, equity: Optional[float] = None) -> Any:
        """Reject an entry unless the stop fits inside liquidation and the account has room. All other checks still apply."""
        action, sid = (signal.get(k) if isinstance(signal, dict) else getattr(signal, k, None) for k in ("action", "signal_id"))
        if why := self._one_way(action):
            self._ev("veto", signal_id=sid, action=action, reason=why)
            return RiskApproval("RISK", sid, False, why)
        components = (signal.get("components") or {}) if isinstance(signal, dict) else {}
        own = components.get("exit") or {}
        exact = own.get("exact_b277")
        if exact is not None:
            with self._lock:
                side = {"LONG": "long", "SHORT": "short"}.get(signal["action"])
                ref = float(signal.get("ref_px") or 0)
                why = exact_stop_problem(exact, side, ref, self.inst.tick_sz, self.cfg)
                if why is None:
                    lev = float(self.settings["instrument"]["leverage"])
                    need = (abs(exact["stop"] - ref) + self.liq_buffer(ref)) / ref
                    if need >= 1 / lev - float(self.cfg.get("assumed_mmr", 0.005)):
                        why = "the liquidation buffer would change the frozen stop"
                if why:
                    self._ev("veto", signal_id=signal["signal_id"], action=signal["action"], reason=why)
                    return RiskApproval("RISK", signal["signal_id"], False, why)
        fol = components.get("follow")
        compass_limit = own.get("compass_position_limit")
        if not fol and compass_limit is None:
            return super().pre_trade_check(signal, equity)
        with self._lock:   # the monitor reads cfg under the same lock
            cfg, settings = self.cfg, self.settings
            if fol:
                self.cfg = {**cfg, "max_positions": fol["max_open"]}
                self.settings = {**settings, "instrument": {**settings["instrument"], "leverage": fol["lev"]}}
            else:
                desk_limit = max(int(cfg.get("max_positions", 1) or 1), 1)
                self.cfg = {**cfg, "max_positions": min(desk_limit, compass_limit)}
            try:
                return super().pre_trade_check(signal, equity)
            finally:
                self.cfg, self.settings = cfg, settings


@dataclass
class Market:
    """One market's own EXECUTOR, RISK manager and state file."""
    spec: Any
    executor: Executor
    risk: RiskManager
    state: StateStore

    def busy(self) -> bool:
        snap = self.state.snapshot()   # one locked read, so a market mid-fill never looks free
        return any(snap.get(k) for k in ACTIVE_KEYS)


class MultiDesk(Desk):
    """Up to risk.max_positions positions at once, at most one per market (see the module docstring).
    Per-market state lives in state/<env>_state_markets/<instId>.json; the drawdown peak and the daily loss
    limit stay in the desk state file. One monitor thread guards every market that has a position."""

    def __init__(self, settings: Dict[str, Any], mode: str, **kw: Any):
        super().__init__(settings, mode, **kw)
        scan = dict(self.s.get("scanner") or {})
        scan.setdefault("benchmark", self.s["instrument"]["inst_id"])
        self.market_scanner = MarketScanner(self.client, {**self.s, "scanner": scan}, self.logger)
        self.market_filter = ScanFilter(self.s.get("filter_scan"))
        self.market_analyst = ScannerAnalyst(ScanConfig(
            min_score=self.analyst.cfg.min_score, breakout=self.analyst.cfg,
            snapback=SnapbackConfig(**(self.s["analyst"].get("snapback") or {})),
            bounce=BounceConfig(**(self.s["analyst"].get("bounce") or {})),
            strategies=scan_strategies(self.s, self.env)))
        self._bounce = "bounce" in self.market_analyst.cfg.strategies   # Demo only (analyst.demo_strategies)
        self._day_lows: Dict[str, tuple] = {}   # inst_id -> (hour it was read in, lowest low of the 24 full hours before)
        self.markets: Dict[str, Market] = {}
        self._acct_cfg: Dict[str, Any] = {}
        self._fee_rate: Optional[float] = None
        self._discovered = 0.0
        self._mon_stop = threading.Event()
        self._mon: Optional[threading.Thread] = None
        self._adopt_retry: Dict[str, float] = {}
        self._unreconciled: set[str] = set()
        self._stream: Optional[MarketStream] = None   # OKX's live market data; None: everything is asked for
        self._entry_lock = threading.RLock()     # a stop waits for the minute round's orders
        self.volumes = None   # inst_ids -> {inst_id: {minute ms: Binance volume}} (live_inputs.minute_volumes)
        self._rows_logged: set = set()           # signal ids already written as a signal_row
        self._guard_wait: Dict[str, Dict[str, Any]] = {}   # resting limit entries the guard waits for
        self._settle_turn = 0   # where the bounded order follow-up resumes
        self._settle_lock = threading.RLock()   # the monitor and the scan follow orders one at a time
        self._shadow_round: tuple = ([], {})   # the last minute round's qualified rows and outcomes, for the shadow
        self.shadow = None   # what Demo's frozen versions would decide (tools/live_shadow.py); never decides
        if self.env == "live":
            try:
                from tools.live_shadow import LiveShadow
                self.shadow = LiveShadow(lambda iid, ts: self.models.extra(iid, ts) if self.models is not None else {},
                                         stream=lambda: self._stream, out=Path(self.logger.dir) / "shadow_decisions.jsonl",
                                         log=lambda event, **kw: self.logger.log("RUNNER", event, **kw),
                                         volumes_at=self._minute_volumes)
            except Exception as e:  # noqa: BLE001  Live trades as before without it
                self.logger.log("RUNNER", "live_shadow_failed", error=f"{type(e).__name__}: {e}"[:200])
        self.router = None   # trades for the admitted Demo versions (tools/live_routing.py); none: Live as before
        if self.env == "live" and not self.dry:
            try:
                from tools.live_routing import LiveRouter
                self.router = LiveRouter(stream=lambda: self._stream,
                                         log=lambda event, **kw: self.logger.log("RISK", event, **kw),
                                         volumes_at=self._minute_volumes)
            except Exception as e:  # noqa: BLE001  Live trades as before without it
                self.logger.log("RISK", "live_route_failed", error=f"{type(e).__name__}: {e}"[:200])
        sp = self.state.path
        self.market_dir: Optional[Path] = sp.with_name(sp.stem + "_markets") if sp else None

    # ---------------------------------------------------------------- markets
    def _settled(self, spec: Any) -> Any:
        if self.env == "live":
            return replace(spec, settle_ccy=settlement_currency(spec.inst_id, spec.settle_ccy, self._acct_cfg))
        return spec

    def _market(self, spec: Any) -> Market:
        m = self.markets.get(spec.inst_id)
        if m is not None:
            return m
        spec = self._settled(spec)
        st = StateStore(self.market_dir / f"{spec.inst_id}.json" if self.market_dir else None, strict=self.mode == "live")
        scoped = {**self.s, "instrument": {**self.s["instrument"], "inst_id": spec.inst_id}}
        risk = VersionRisk(self.client, self.s, st, spec, self.logger, dry_run=self.dry, desk_state=self.state,
                           pause=self.pause)
        ex = Executor(self.client, scoped, self.logger, st, on_fill=risk.on_fill)
        ex.pos_mode = self.executor.pos_mode
        risk.reserved = self._reserved   # RISK's max-positions check counts every reservation too
        m = self.markets[spec.inst_id] = Market(spec, ex, risk, st)
        return m

    def _spec_for(self, inst_id: str) -> Optional[Any]:
        for s in self.market_scanner.eligible:
            if s.inst_id == inst_id:
                return s
        rows = self.client.get("/api/v5/public/instruments",
                               {"instType": self.s["instrument"]["inst_type"], "instId": inst_id}) or []
        return InstrumentSpec.from_okx(rows[0]) if rows else None

    def _open_positions(self) -> list:
        rows = self.client.get("/api/v5/account/positions", {"instType": self.s["instrument"]["inst_type"]}, auth=True)
        if self.mode == "live" and not isinstance(rows, list):
            raise ValueError("OKX did not return a position list")
        positions = [r for r in rows or [] if float(r.get("pos") or 0) != 0]
        if self.mode == "live" and any(not r.get("instId") for r in positions):
            raise ValueError("OKX returned an open position without an instrument")
        return positions

    def _okx_position_ids(self) -> set:
        """Every market with an open position on OKX, also ones this bot did not open (another PC, the OKX app)."""
        try:
            return {r.get("instId") for r in self._open_positions() if r.get("instId")}
        except Exception as e:  # noqa: BLE001
            self.logger.error("RUNNER", f"Cannot read OKX positions at startup ({type(e).__name__}: {e}). "
                              "Protection will retry the list and entry checks require a fresh read.")
            return set()

    def _adopt(self, iid: str) -> None:
        """Take over a position this bot has no state for: Risk adopts its stop (or places the 6% one) and from
        then on trails and protects it like its own; it shows on the dashboard and counts toward max_positions."""
        if time.time() < self._adopt_retry.get(iid, 0.0):
            return
        spec = self._spec_for(iid)
        if spec is None:
            self._retry_market(iid, "instrument unavailable")
            return
        m = self._market(spec)
        m.executor.reconcile()
        res = m.risk.reconcile()
        self._unreconciled.discard(iid)
        self.logger.log("RISK", "position_adopted", inst_id=iid, position=res.get("position"),
                        message=f"open position {iid} taken over: the stop and trailing follow the bot's rules")

    def _retry_market(self, iid: str, reason: str) -> None:
        self._adopt_retry[iid] = time.time() + 60
        self.logger.error("RUNNER", f"Cannot reconcile {iid} ({reason}). It will be retried in 60 seconds. "
                          "Its existing exchange stop stays in place. Check that market in the OKX app.")

    def _taker_fee(self) -> Optional[float]:
        if self._fee_rate is None:
            try:
                rows = self.client.get("/api/v5/account/trade-fee", {"instType": self.s["instrument"]["inst_type"]}, auth=True)
                fee = (rows or [{}])[0].get("takerU") or (rows or [{}])[0].get("taker")
                if fee not in (None, ""):
                    self._fee_rate = abs(float(fee))
            except OkxError as e:
                self.logger.error("RUNNER", f"cannot read the OKX taker fee: {e.code}")
        return self._fee_rate

    # ---------------------------------------------------------------- startup
    def start(self) -> None:
        saved = self._saved_markets()   # verify all position files before any exchange reconciliation
        L = self.logger
        if self.env == "live":
            log_live_gap(L, self._started_ms)
        L.log("RUNNER", "start", mode=self.mode, env=self.env, multi_market=True,
              max_positions=self.s["risk"].get("max_positions"), leverage=self.s["instrument"]["leverage"],
              exit_rule=self.s["risk"].get("exit_rule"), client=repr(self.client),
              entry=(self.s.get("executor") or {}).get("entry") or "market",   # market or a limit entry
              strategies=list(scan_strategies(self.s, self.env)),   # what this run trades
              coins=list((self.s.get("scanner") or {}).get("coins") or []),   # empty = every scanned coin
              max_daily_loss_pct=self.s["risk"].get("max_daily_loss_pct"),   # for the dashboard
              pick=self.pick)   # the selected model and strategies, or None
        self._log_pick()
        require_credentials(self.s)
        acct = self._account()
        self._acct_cfg = acct["cfg"]
        L.log("RUNNER", "account", env=self.env, pos_mode=self.executor.pos_mode, permissions=acct["perms"],
              total_eq_usd=self.executor.equity_usd())
        self.market_scanner.discover()
        self._discovered = time.time()
        if self.env == "live" and not self.dry:
            self._live_handoff(saved)
            saved = self._saved_markets()   # Refresh the saved market list after clearing closed records.
        # restart safety: every market with unfinished state, and every position open on OKX (also one opened on
        # another PC or by hand), is reconciled before any new entry
        for iid in sorted(saved | self._okx_position_ids()):
            try:
                spec = self._spec_for(iid)
            except (OkxError, OSError, ValueError, TypeError, KeyError) as error:
                if iid in saved:
                    self._unreconciled.add(iid)
                self._retry_market(iid, type(error).__name__)
                continue
            if spec is None:
                if iid in saved:
                    self._unreconciled.add(iid)
                self._retry_market(iid, "instrument unavailable")
                continue
            market = self._market(spec)   # an unreadable state is still a startup refusal
            try:
                self._reconcile(market)
            except (OkxError, OSError) as error:
                L.error("RUNNER", f"Startup could not verify protection for {iid} ({type(error).__name__}: {error}). "
                        "Check its stops in the OKX app, then retry Live Start when OKX is responding.")
                raise
        if self.router is not None and self.markets:   # a fill whose registry line was never written
            try:
                rows = self._open_positions()
                okx = {r.get("instId"): r for r in rows}
                self.router.reconcile({
                    iid: {"signal_id": (m.state.get("position") or {}).get("signal_id"),
                          "version_id": ((m.state.get("risk_position") or {}).get("exit_overrides") or {}).get("version_id"),
                          "opened_ms": int(okx[iid].get("cTime") or 0), "pos_key": self._pos_key(iid, rows)}
                    for iid, m in self.markets.items() if iid in okx})
            except Exception as e:  # noqa: BLE001  Live trades on; that position keeps its exit and stop
                L.log("RISK", "live_route_failed", error=f"{type(e).__name__}: {e}"[:200])
        if not self.dry:
            self._mon_stop.clear()
            self._mon = threading.Thread(target=self._monitor_loop, name="risk-monitor", daemon=True)
            self._mon.start()
            url = (self.s["runtime"].get("ws_public_url") or {}).get(self.env)
            if url and isinstance(self.client, OkxClient):   # the real exchange only: a test desk never goes online
                self._stream = MarketStream(url, L)   # the scan's candles, book, prices and funding
                self._stream.watch(s.inst_id for s in self.market_scanner.eligible)
                self._stream.start()
                self.market_scanner.stream = self._stream
        L.log("RUNNER", "ready", mode=self.mode, markets=len(self.market_scanner.eligible),
              reconciled=sorted(self.markets))

    @protection
    def _reconcile(self, m: Market, wait_s: float = 2.0) -> None:
        """Retry safe market reconciliation after an exchange rate limit, without placing duplicate orders or stops."""
        for left in (3, 2, 1, 0):
            try:
                m.executor.reconcile()
                m.risk.reconcile()
                return
            except OkxError as e:
                if e.code != "50011" or not left:
                    raise
                self.logger.log("RUNNER", "reconcile_waits", inst_id=m.spec.inst_id, wait_s=wait_s,
                                message=f"OKX: too many requests while checking the open positions; trying again in {wait_s:g}s")
                time.sleep(wait_s)

    # ---------------------------------------------------------------- RISK monitor
    def _monitor_loop(self) -> None:
        interval = float(self.s["risk"].get("monitor_interval_s", 2.0))
        wait = interval
        last_heartbeat = time.monotonic()
        while not self._mon_stop.wait(wait):
            if self.env == "live" and time.monotonic() - last_heartbeat >= 60:
                self.logger.log("RUNNER", "heartbeat")
                last_heartbeat = time.monotonic()
            wait = interval if self.protect_all() else MONITOR_BACKOFF_S   # OKX's list failed: wait longer

    def _resting(self) -> set:
        """List markets with resting entries or entries whose outcomes are still unknown."""
        return {iid for iid, m in list(self.markets.items())
                if {"rest_until_ms", "unknown_ms"} & set(m.state.get("pending_entry") or {})}

    def _reserved(self) -> set:
        """Count positions and pending entries from locked snapshots so a fill never frees its market slot prematurely."""
        return self._unreconciled | {iid for iid, m in list(self.markets.items()) if m.busy()}

    def _settle_resting(self, why: Optional[str] = None, budget: Optional[int] = None) -> None:
        """Follow resting and unresolved entries within the lookup budget, even when new entries are blocked.
        Cancel resting entries at expiry or when trading pauses, and pass late fills to the risk guard."""
        # Skip follow-up while another thread is querying orders. Shutdown waits for its turn.
        if not self._settle_lock.acquire(blocking=budget is None):
            return
        try:
            self._settle_orders(why, budget)
        finally:
            self._settle_lock.release()
        self._settle_guard()

    def _settle_orders(self, why: Optional[str], budget: Optional[int]) -> None:
        block = self.pause.reason() or self.state.get("entry_block")
        why = why or (f"no new entries: {block}" if block else None)
        todo, used = sorted(self._resting()), 0
        if budget and todo:
            k = self._settle_turn % len(todo)
            todo = todo[k:] + todo[:k]
        for iid in todo:
            left = budget - used if budget else None
            if left is not None and left <= 0:
                break
            if budget:
                self._settle_turn += 1
            ex = self.markets[iid].executor
            before = ex.lookups
            ex.cap = None if left is None else before + left   # checked before every lookup
            try:
                ex.cancel_resting(why) if why else ex.settle_pending()
            except Exception as e:  # noqa: BLE001  one market's error never stops the others
                self.logger.log("EXECUTOR", "settle_failed", inst_id=iid, error=f"{type(e).__name__}: {e}")
            finally:
                ex.cap = None
            used += ex.lookups - before

    def _settle_guard(self) -> None:
        for iid, w in list(self._guard_wait.items()):
            if w.get("pre"):   # its order is not sent yet (no intent saved): nothing to follow
                continue
            m = self.markets.get(iid)
            try:
                pos = (m.state.get("position") or {}) if m is not None else {}
                sz = float(pos.get("filled_sz") or 0) if pos.get("cl_ord_id") == w["cid"] else 0.0
                if sz > w["sz"]:   # opened (or grew): booked from its first fill, as guard_settle matches the trade
                    w.update(sz=sz, at=w["at"] or int(time.time() * 1000))
                    assist.guard_open(iid, w["at"], w["models"], sz * m.spec.contract_value_usd(float(pos.get("avg_px") or 0)))
            except Exception as e:  # noqa: BLE001  bookkeeping only: never stops the monitor
                self.logger.log("EXECUTOR", "settle_failed", inst_id=iid, error=f"guard: {type(e).__name__}: {e}")
            if m is None or (m.state.get("pending_entry") or {}).get("cl_ord_id") != w["cid"]:
                self._guard_wait.pop(iid, None)   # its entry is done

    def protect_all(self) -> bool:
        """Read the venue position list once per protection pass to preserve capacity for stop and close requests.
        If that read fails, return False so the monitor backs off while the exchange stops stay in force.
        A market may request a specific fresh position read after a rejected close."""
        try:
            rows = self._open_positions()
            on_okx = {r.get("instId") for r in rows}
        except Exception as e:  # noqa: BLE001
            self.logger.log("RISK", "monitor_error", error=f"positions read failed: {type(e).__name__}: {e}")
            self._settle_resting(budget=SETTLE_LOOKUPS)   # open orders are still followed, bounded
            for iid, m in list(self.markets.items()):   # Protect fills that the venue position list has not shown.
                try:
                    m.risk.guard()
                except Exception as e:  # noqa: BLE001
                    self.logger.log("RISK", "monitor_error", inst_id=iid, error=f"{type(e).__name__}: {e}")
            return False
        for iid in sorted((on_okx - set(self.markets)) | self._unreconciled):
            try:
                self._adopt(iid)
            except Exception as e:  # noqa: BLE001
                self.logger.log("RISK", "monitor_error", inst_id=iid, error=f"take-over failed: {type(e).__name__}: {e}")
        for iid, m in list(self.markets.items()):
            if iid in on_okx or m.busy():
                try:
                    fresh = m.risk.take_fresh_read()   # after a 51169 its own read, not the list
                    m.risk.protect(m.risk.fetch_position(None if fresh else rows) if iid in on_okx else None)
                    if iid in on_okx and self.env == "live":
                        self._b406_position(m, iid, rows)
                except Exception as e:  # noqa: BLE001  one market's error never stops the others' protection
                    self.logger.log("RISK", "monitor_error", inst_id=iid, error=f"{type(e).__name__}: {e}")
        # a resting entry's fills reach RISK (on_fill protects them); after every market's protection,
        # bounded per pass, and an entry whose outcome is unknown too
        self._settle_resting(budget=SETTLE_LOOKUPS)
        if self.env == "live":
            self._count_stops(rows)
        return True

    def _count_stops(self, rows: list) -> None:
        """Check that exchange stops cover each position and block new entries if coverage is missing."""
        now, short = int(time.time() * 1000), {}
        for r in rows:
            iid, size, side = r["instId"], abs(float(r["pos"])), r.get("posSide")
            m, stops = self.markets.get(iid), 0.0
            side = side if side in ("long", "short") else "long" if float(r["pos"]) > 0 else "short"
            try:
                if m is not None and m.risk.listed is not None:
                    stops = sum(_f(o.get("sz")) or 0 for o in m.risk.fetch_our_stops(m.risk.listed) if m.risk._usable_stop(o, side, r.get("posSide") or "net"))
            except Exception as e:  # noqa: BLE001  a row nobody can read is no stop, and never ends the monitor
                self.logger.log("RISK", "monitor_error", inst_id=iid, error=f"{type(e).__name__}: {e}")
            if stops < size - 1e-9:
                checks, since = self._short.get(iid, (0, now))
                short[iid] = [checks + 1, since]
                if checks == 1:
                    self.logger.log("RISK", "unprotected", inst_id=iid, size=size, stops=stops,
                                    message=f"CAREFUL, {iid}: OKX shows live stops for {stops:g} of {size:g}. No new entries until that is right. Look in the OKX app.")
        for m in list(self.markets.values()):
            m.risk.listed = None   # the next check has to read it again
        self._short = short
        said = {iid: {"why": "has no live stop for its whole size at OKX", "since_ms": since} for iid, (checks, since) in short.items() if checks > 1} or None
        if said != self.state.get("unprotected"):
            self.state.set("unprotected", said)

    # ---------------------------------------------------------------- one scan cycle
    @staticmethod
    def _ref_px(row: Dict[str, Any], snap: Dict[str, Any]) -> Optional[float]:
        """Same entry reference the scan used: the broken range edge (breakout) or the last 1m close (accel)."""
        comps = row.get("components") or {}
        if row.get("strategy") == "breakout":
            edge = comps.get("range_high") if row["action"] == "LONG" else comps.get("range_low")
            if edge:
                return float(edge)
        c1m = _norm_candles(snap.get("candles", []))
        return c1m[-1]["c"] if c1m else snap.get("mark_px")

    def _day_low(self, iid: str) -> Optional[float]:
        """Cache the low of the last 24 complete hourly candles for the bounce signal and skip signals when it is unavailable."""
        hour = int(time.time() // 3600)
        got = self._day_lows.get(iid)
        if got and got[0] == hour:
            return got[1]
        try:
            rows = self.client.get("/api/v5/market/candles", {"instId": iid, "bar": "1H", "limit": "25"}) or []
            lows = [float(r[3]) for r in rows if str(r[8]) == "1"][:24]   # newest first; r[8] "1" = the hour is full
        except Exception as e:  # noqa: BLE001  the next scan tries again
            self.logger.error("ANALYST", f"{iid}: cannot read 1H candles for the day low: {type(e).__name__}: {e}")
            return None
        low = min(lows) if len(lows) == 24 else None   # a market listed less than a day ago has no day low yet
        self._day_lows[iid] = (hour, low)
        return low

    def cycle(self) -> Dict[str, Any]:
        minute = int(time.time() * 1000) // 60_000 * 60_000   # this round's candles, pinned at its start
        inputs = getattr(self.models, "inputs", None)   # one input snapshot at the slot, for every use below
        frozen = inputs.freeze(minute, [s.inst_id for s in self.market_scanner.eligible]) if inputs is not None else None
        rediscover = time.time() - self._discovered >= float(self.s["runtime"].get("rediscover_s", 300))
        if rediscover:
            self._discovered = time.time()
        scan = self.market_scanner.scan(rediscover=rediscover, cutoff_ms=minute)
        snaps = {row["inst_id"]: row for row in scan["candidates"]}
        if self.models is not None:   # TimesFM keeps a fresh forecast for every scanned market and open position
            self._watch_models(snaps)
        for snap in snaps.values():
            self._observe_btc_trend(snap)
            if self._bounce:
                snap["day_low"] = self._day_low(snap["inst_id"])
        if self._stream is not None:
            self._stream.watch(snaps)
        self._route_look()   # the admission files are read before the entry lock, not inside it
        flow = sorted(i for i in snaps if "buy_60" not in frozen.get(i, {})) if frozen is not None else []
        with self._entry_lock:
            if self._expired(minute, "decide"):
                return {"stage": "expired", "scanned": len(snaps), "qualified": 0, "flow_missing": flow}
            self._deadline_ms = minute + 60_000
            try:
                if (getattr(self, "pick", None) or {}).get("kind") == "compass":
                    out = self._decide(snaps, scan["scan_id"], compass_inputs=frozen)
                else:
                    out = self._decide(snaps, scan["scan_id"])
                if not self._expired(minute, "route"):
                    self._route(snaps, out, minute)   # after Live's own entries, in the same lock
            finally:
                self._deadline_ms = None
        out["flow_missing"] = flow
        self._shadow(snaps, out, minute)
        return out

    def _expired(self, minute: int, stage: str) -> bool:
        """Leave candles that close after this round's deadline for the next round."""
        late = time.time() * 1000 >= minute + 60_000
        if late:
            self.logger.log("RUNNER", "round_expired", stage=stage, cutoff_ms=minute,
                            message=f"the round of {minute} ran past its minute: no {stage} this round")
        return late

    def _shadow(self, snaps: Dict[str, Any], out: Dict[str, Any], minute: int) -> None:
        """Send the round to a background logger whose output does not affect decisions."""
        if self.shadow is None:
            return
        try:
            qualified, why = self._shadow_round
            self.shadow.submit(qualified, snaps, {r.get("signal_id"): why.get(r.get("signal_id")) or out.get("reason")
                                                  or "not reached" for r in qualified}, int(time.time() * 1000),
                               cutoff=minute)
        except Exception as e:  # noqa: BLE001
            try:
                self.logger.log("RUNNER", "live_shadow_failed", error=f"{type(e).__name__}: {e}"[:200])
            except Exception:  # noqa: BLE001
                pass

    def _route(self, snaps: Dict[str, Any], out: Dict[str, Any], minute: int) -> None:
        """Run admitted versions after the main entry pass through the same risk checks, position limits and exchange protection."""
        from tools import live_copy
        if (self.router is None or (self.s.get("pick") or {}).get("manual_profile")
                or live_copy.referenced(self.s.get("copy_account") or {})):
            return
        L = self.logger
        try:
            now = int(time.time() * 1000)
            held = self._route_held(now)
            if not self.router.active():
                return
            found = self.router.decide(list(snaps), minute,
                                       lambda iid, ts: self.models.extra(iid, ts)
                                       if self.models is not None and hasattr(self.models, "extra") else {}, now)
            if not found:
                return
            specs = {s.inst_id: s for s in self.market_scanner.eligible}
            balance = self.client.get("/api/v5/account/balance", {}, auth=True)
            equity = float((balance or [{}])[0].get("totalEq") or 0)
            fee = self._taker_fee()
            open_ids = {r.get("instId") for r in self._open_positions()} | self._reserved()   # one count
            max_pos = max(int(self.s["risk"].get("max_positions", 1) or 1), 1)
            out["routed"] = []
            for c in found:
                vid, iid, side, sid = c["version_id"], c["inst_id"], c["action"], c["signal_id"]
                m = self.markets.get(iid)
                spec, snap = specs.get(iid), snaps.get(iid)
                why = ("OKX taker fee unavailable" if fee is None
                       else f"max {max_pos} positions open" if len(open_ids) >= max_pos
                       else "its market has a position or another signal went first" if iid in open_ids
                       else "its market is not tradable now" if spec is None or snap is None
                       else "its market is busy or the signal was used" if m is not None and (
                           m.busy() or sid in (m.state.get("used_signal_ids") or []))
                       else "the version holds its frozen position limit"
                       if held.get(vid, 0) >= int(c["position_limit"] or 1)
                       else "leverage above the market's maximum"
                       if spec.max_lever and float(self.executor.leverage) > spec.max_lever else None)
                res: Dict[str, Any] = {}
                took, order_ms, fill_ms = False, None, None   # order -> fill latency, apart from signal -> decision
                if why is None:
                    size = self.executor.plan(self._settled(spec), snap.get("mark_px") or 0,
                                              self.executor.account_funds(self._settled(spec), balance))["sz"]
                    ref = snap.get("mark_px")
                    fres = self.market_filter.check_candidate(snap, side, size, ref, fee)
                    L.filter_result(fres)
                    if not fres.approved:
                        why = "filter: " + "; ".join(map(str, fres.reasons or []))[:200]
                if why is None:
                    m = self._market(spec)
                    if not self.dry:
                        _ensure_leverage(m.executor, m.risk)
                    prop = Proposal(sid, iid, side, c["score"], f"{c['strategy']}: version {vid} routed",
                                    snap["taken_at_ms"], c["candle_ts"], now, ref,
                                    {"exit": c["exit_cfg"], "version_id": vid})
                    L.signal(prop)
                    m.risk.state.set("next_exit", {"at_ms": now, "cfg": c["exit_cfg"],   # before the order, as snapback
                                                   "cl_ord_id": cl_ord_id_for(sid)})   # for its own fill only
                    order_ms = int(time.time() * 1000)
                    res = self._enter(m.risk, m.executor, m.spec, prop, fres, snap["taken_at_ms"], ref, ref, equity)
                    fill_ms = int(time.time() * 1000) if res.get("filled") else None   # a resting entry has no fill yet
                    took = bool(res.get("filled") or "resting" in str(res.get("reason") or ""))
                    if took:
                        open_ids.add(iid)
                        held[vid] = held.get(vid, 0) + 1
                        m.state.set("version_id", vid)
                        self.router.opened(vid, iid, now, sid, self._pos_key(iid) if res.get("filled") else None)
                    elif m.busy():   # its outcome is unknown: the order holds its slot and keeps its exit plan
                        open_ids.add(iid)
                        held[vid] = held.get(vid, 0) + 1   # Reserve a slot for its version too.
                    else:
                        m.risk.state.set("next_exit", None)
                    why = f"{res.get('stage')}: {res.get('status') or ''} {res.get('reason') or ''}".strip()
                L.log("RISK", "live_route", ref=sid, version_id=vid, inst_id=iid, action=side, strategy=c["strategy"],
                      exit=c["exit"], score=c["score"], rank=c["rank"], policy_why=c.get("why"), outcome=why,
                      message=f"version {vid} {side} {iid} with exit {c['exit']}: {why}")
                out["routed"].append({"version_id": vid, "inst_id": iid, "outcome": why, **res})
                self.router.entered(c, took, why, order_ms, fill_ms)   # ENTER or SKIP, once per opportunity
        except Exception as e:  # noqa: BLE001  routing ends for this minute; Live's own entries and stops stand
            L.log("RISK", "live_route_failed", error=f"{type(e).__name__}: {e}"[:200])

    def _route_held(self, now: int) -> Dict[str, int]:
        """Count pending entries and late fills toward the routed version's frozen position limit."""
        held = self.router.held()
        for iid, m in list(self.markets.items()):
            ordered = str((m.state.get("pending_entry") or {}).get("signal_id") or "")
            sid = ordered or str((m.state.get("position") or {}).get("signal_id") or "")
            vid = next((v for v in held if sid.endswith(f":{v}")), None)
            if not vid or iid in (self.router.versions[vid].get("open") or {}):
                continue
            if not ordered:   # Book an entry that filled after its scan.
                self.router.opened(vid, iid, now, sid, self._pos_key(iid))
            held[vid] += 1
        return held

    def _route_look(self) -> None:
        """Refresh the admitted Demo versions and their equity before entering."""
        if self.router is None or (self.s.get("pick") or {}).get("manual_profile"):
            return
        try:
            self.router.look(time.time(), lambda: float(((self.client.get("/api/v5/account/balance", {}, auth=True)
                                                          or [{}])[0]).get("totalEq") or 0))
        except Exception as e:  # noqa: BLE001  nothing new is admitted this minute; Live trades on
            self.logger.log("RISK", "live_route_failed", error=f"{type(e).__name__}: {e}"[:200])

    def _pos_key(self, iid: str, rows: Optional[list] = None) -> Optional[str]:
        """Return the exchange position identity used to match it to the closed position history."""
        try:
            r = next((r for r in (self._open_positions() if rows is None else rows) if r.get("instId") == iid), None)
        except Exception:  # noqa: BLE001  its close is then matched by its open time
            return None
        return trade_history.pos_key(r) if r and r.get("posId") and r.get("cTime") else None

    def _watch_models(self, scanned) -> None:
        """Load forecasts and inputs only for the markets needed by the selected model or account."""
        from tools import live_copy
        held = [iid for iid, m in list(self.markets.items()) if m.busy()]
        if not (self.s.get("scanner") or {}).get("coins"):
            return self.models.watch([*scanned, *held])
        six = [iid for iid in (*scanned, *held) if iid.split("-")[0].upper() in live_copy.LIVE_COINS]
        self.models.watch(six)
        cfg, inputs = self.s.get("copy_account") or {}, getattr(self.models, "inputs", None)
        if inputs is not None and (not live_copy.referenced(cfg) or cfg.get("b406_bundle") and not cfg.get("replay")):
            inputs.watch([*six, *held])   # a pick, or learned exits: their own inputs for what they hold, never a forecast

    def _coin_report(self, snaps, specs, balance) -> None:
        """Every coin of the copied account that Live cannot enter now, with its reason, for
        the page (logs/live/coins.json; made again after each look at OKX's contract list, written when it changed).
        A report only: Live's entry checks (its own contract list, the data checks, the size rule, the stop on the
        order) do the refusing, and this asks the same ones."""
        want = list((self.s.get("scanner") or {}).get("coins") or [])
        if not want or not specs or getattr(self, "_coins_at", None) == self._discovered:   # no list read: no verdict
            return
        self._coins_at = self._discovered
        try:
            gone = {x["inst_id"].split("-")[0].upper(): str(x["reason"]).split(":")[0]
                    for x in getattr(self.market_scanner, "excluded", None) or ()
                    if x.get("reason") != "NOT_IN_PAPER_ACCOUNT"}
            listed, refused = {iid.split("-")[0].upper(): spec for iid, spec in specs.items()}, []
            for coin in want:
                spec, why = listed.get(coin), None
                snap = snaps.get(spec.inst_id) if spec is not None else None
                if spec is None:
                    why = COIN_GONE.get(gone.get(coin), "OKX does not offer its contract to this account")
                elif snap is None or snap.get("errors"):
                    why = "no fresh prices: " + "; ".join(map(str, (snap or {}).get("errors") or ["not scanned"]))[:120]
                else:
                    spec, px = self._settled(spec), snap.get("mark_px") or 0
                    p = self.executor.plan(spec, px, self.executor.account_funds(spec, balance))
                    if p["code"] in ("MIN_ORDER_ABOVE_MAX_CAP", "ABOVE_CAP", "SPEC_UNAVAILABLE"):
                        why = "order size: " + p["reason"]
                    elif not all(self.executor.attached_stop_px(side, px, spec) for side in ("long", "short")):
                        why = "no valid stop possible at its price and tick size"
                if why:
                    refused.append({"coin": coin, "why": why})
            said = {"account": (self.s.get("copy_account") or {}).get("name") or self.pick["label"], "coins": want, "refused": refused}
            if said != getattr(self, "_coins_said", None):
                from engine.learning import learned_loop
                learned_loop.write(Path(self.logger.dir) / "coins.json", {**said, "at_ms": int(time.time() * 1000)})
                self._coins_said = said
        except Exception as e:  # noqa: BLE001  a report only: Live trades on
            self.logger.log("RUNNER", "live_coins_failed", error=f"{type(e).__name__}: {e}"[:200])

    def _minute_volumes(self, insts, cutoff):
        reader = getattr(self.models, "inputs", None)
        if isinstance(reader, live_inputs.LiveInputs):
            return reader.minute_volumes(insts, cutoff=cutoff)
        return self.volumes(insts) if self.volumes is not None else {}

    def _decide(self, snaps: Dict[str, Any], scan_id: str, *, compass_inputs=None) -> Dict[str, Any]:
        """Analyst, Filter, Risk and Executor over the minute round's snapshots."""
        L = self.logger
        self._note_switches()
        specs = {s.inst_id: s for s in self.market_scanner.eligible}
        balance = self.client.get("/api/v5/account/balance", {}, auth=True)
        equity = float((balance or [{}])[0].get("totalEq") or 0)
        fee = self._taker_fee()

        def size_for(snap: Dict[str, Any]):
            spec = specs.get(snap.get("inst_id"))
            if spec is None:
                return 0.0, "instrument spec unavailable"
            spec = self._settled(spec)
            p = self.executor.plan(spec, snap.get("mark_px") or 0, self.executor.account_funds(spec, balance))
            return p["sz"], p["reason"]

        compass = (getattr(self, "pick", None) or {}).get("kind") == "compass"
        engine = compass and bool(self.pick.get("engine"))   # Demo's trades of a One Engine model
        if self.s.get("copy_account") or engine:
            self._coin_report(snaps, specs, balance)
        cutoff = self._deadline_ms - 60_000 if self._deadline_ms else None
        open_ids = None
        if compass:
            from engine.decisions.compass_live import engine_closes, engine_still, engine_wait, entry_rows, request_cross_closes

            self._b277_exits()
            if engine and cutoff is not None:
                try:
                    engine_wait(self, cutoff)
                except Exception as error:  # noqa: BLE001  Demo's files cannot be read: no trade this hour, the closes below try on
                    L.log("RISK", "compass_decision_wait", cutoff_ms=cutoff, reason=f"{type(error).__name__}: {error}"[:200])
                self._replay_closes(engine_closes)   # after the wait: Demo closes and opens in one go
            qualified, decision = [], "Compass"
            if cutoff is not None:
                request_cross_closes(self, cutoff)
            if cutoff is not None and fee is not None:
                try:
                    self._settle_resting(budget=SETTLE_LOOKUPS)
                    open_ids = {r.get("instId") for r in self._open_positions()} | self._reserved()
                except Exception as error:  # noqa: BLE001  venue state could not be verified
                    L.log("RISK", "compass_decision_wait", reason=f"cannot read open positions: {type(error).__name__}")
                if open_ids is not None:
                    qualified = entry_rows(self, snaps, specs, open_ids, compass_inputs, cutoff)
        else:
            if self.volumes is not None and "accel" in self.market_analyst.cfg.strategies:   #
                got = self._minute_volumes(list(snaps), cutoff)
                for iid, snap in snaps.items():
                    snap["binance_vol_1m"] = got.get(iid) or {}
            result = self.market_analyst.scan_pass(list(snaps.values()), self.market_filter, size_for, fee, L, scan_id)
            qualified, decision = result["qualified"], result["decision"]
            copied = self.s.get("copy_account")   # the selected Demo account
            self._b277_exits()
            from tools import live_copy

            if copied and live_copy.referenced(copied):   # bundle or selector: Demo's published decisions
                frames = self._b406_frames(snaps, copied)
                self._replay_closes()   # after the wait, as Demo publishes this minute's closes before its reference
                self._b406_exits(snaps, frames)
                follow = self._copy(snaps, frames)
            else:
                self._replay_closes()
                if self.s.get("opposite_close") and not copied:
                    self._opposite(result["qualified"] + result["rejected"])
                follow = self._copy(snaps) if copied else self._follow(snaps)
            if follow is not None:
                qualified = follow
        out: Dict[str, Any] = {"stage": "scan", "scanned": len(snaps), "qualified": len(qualified),
                               "decision": decision, "entries": []}
        why: Dict[str, str] = {}   # what became of each signal, for its signal_row line
        self._shadow_round = (qualified, why)   # read by _shadow after this round, never by a decision
        if not qualified:
            return out
        if fee is None:
            return {**out, "reason": "OKX taker fee unavailable"}
        if equity > 0:
            self._track(equity)   # before Risk reads the peak: money moved in since the last poll is not profit
        if open_ids is None:
            try:
                self._settle_resting(budget=SETTLE_LOOKUPS)   # the scan follows a resting limit entry too
                open_ids = {r.get("instId") for r in self._open_positions()} | self._reserved()   # one count
            except Exception as e:  # noqa: BLE001
                return {**out, "reason": f"cannot read open positions: {type(e).__name__}: {e}"}
        max_pos = max(int(self.s["risk"].get("max_positions", 1) or 1), 1)
        if compass:
            max_pos = min(max_pos, self.pick["position_limit"])
        tried: set = set()
        now = int(time.time() * 1000)
        checks = {r["signal_id"]: assist.evaluate(
            self.models, self.s, self.env, r["inst_id"], r["action"], r["score"], r.get("raw_score", r["score"]),
            self.analyst.cfg.min_score, _norm_candles((snaps.get(r["inst_id"]) or {}).get("candles", [])), now,
            strategy=r["strategy"])
            for r in qualified}
        # best score after costs first; in assist mode the models' contributions are part of that score
        ranked = sorted(qualified, key=lambda r: entry_order(r, checks))
        for row in ranked:
            sid = row["signal_id"]
            fol = (row.get("components") or {}).get("follow")   # the followed account's leverage and size
            if len(open_ids) >= (fol["max_open"] if fol else max_pos):   # a follow: its own maximum (open or reserved)
                out["reason"] = f"max {fol['max_open'] if fol else max_pos} positions open"
                break
            iid, side = row["inst_id"], row["action"]
            if iid in tried or iid in open_ids or iid not in specs or iid not in snaps:
                why[sid] = "its market has a position or another signal went first"
                continue
            m = self.markets.get(iid)
            if m is not None and (m.busy() or row["signal_id"] in (m.state.get("used_signal_ids") or [])):
                why[sid] = "its market is busy or the signal was used"
                continue
            # A signal skipped by a model does not reserve the market for that strategy.
            veto = self._pick_veto(sid, row["strategy"], iid, side, row["score"], row.get("raw_score", row["score"]),
                                   _norm_candles((snaps.get(iid) or {}).get("candles", [])))
            if veto:
                out["entries"].append({"stage": "pick", "inst_id": iid, "reason": veto})
                why[sid] = "picked model: " + veto
                continue
            if refused := engine_refusal(getattr(self, "_pick_model", None), row):   # only an approved line of an engine model
                why[sid] = refused
                continue
            tried.add(iid)
            spec, snap = specs[iid], snaps[iid]
            if row.get("copy"):
                from tools import live_copy
                if engine or live_copy.referenced(self.s["copy_account"]):   # the scan's quote aged while Demo decided
                    snap = self.market_scanner.requote(snap)
            if spec.max_lever and float(fol["lev"] if fol else self.executor.leverage) > spec.max_lever:
                why[sid] = "leverage above the market's maximum"
                continue
            ref = self._ref_px(row, snap)
            fres = self.market_filter.check_candidate(snap, side, size_for(snap)[0], ref, fee)
            L.filter_result(fres)
            if fol or row.get("copy"):   #  Apply the data checks and the 0.5% spread guard.
                from tools import b240_follow
                fres = b240_follow.data_only(fres, snap)
            if not fres.approved:
                why[sid] = "filter: " + "; ".join(map(str, fres.reasons or []))[:200]
                continue
            rec = checks[row["signal_id"]]
            plan = (row.get("components") or {}).get("exit")   # this entry's own exits (snapback), else the exit rule
            if plan and plan.get("exact_b277"):   # the hour's levels on this market's tick grid, as Demo's
                from tools import live_copy
                x = plan["exact_b277"]
                stop, target = live_copy.on_grid(x.get("side"), x.get("stop"), x.get("target"), spec.tick_sz)
                plan = {**plan, "exact_b277": {**x, "stop": stop, "target": target}}
                row["components"] = {**row["components"], "exit": plan}
            # LightGBM / TimesFM in assist mode. They learned from trades under the exit rule, so an entry with
            # its own exits is not theirs to judge.
            if not plan and not self._models_allow(rec, row["signal_id"]):
                out["entries"].append({"stage": "models", "inst_id": iid, "reason": self._models_why(rec)})
                why[sid] = "models: " + out["entries"][-1]["reason"]
                continue
            sifted = self.env == "live" and assist.smart_filter_since() is not None and not row.get("follow") and not row.get("copy")   #
            if sifted:
                extra = (self.models.extra(iid, int(row.get("candle_ts") or now) + 60_000)
                         if self.models is not None and hasattr(self.models, "extra") else {})
                ok, said = assist.smart_filter(row["strategy"], side, extra)
                if not ok:
                    L.log("ANALYST", "smart_filter_skip", ref=sid, inst_id=iid, action=side, strategy=row["strategy"],
                          reason=said, message=f"skipped by the smart filter: {said}")
                    out["entries"].append({"stage": "smart_filter", "inst_id": iid, "reason": said})
                    why[sid] = "skipped by the smart filter: " + said
                    continue
            m = self._market(spec)
            if not self.dry and not fol:   # a followed entry sets its own leverage (_enter_followed)
                try:
                    _ensure_leverage(m.executor, m.risk)
                except Exception as e:  # noqa: BLE001
                    L.error("EXECUTOR", f"{iid}: leverage could not be set: {type(e).__name__}: {e}")
                    why[sid] = "leverage could not be set"
                    continue
            prop = Proposal(row["signal_id"], iid, side, row["score"],
                            f"{row['strategy']}: {row['reason']}",
                            snap["taken_at_ms"], row["candle_ts"], row["ts"], ref, row.get("components") or {})
            L.signal(prop)
            if isinstance(self.client, OkxClient):   # the real exchange only: a test desk never goes online
                crowd.watch(L, prop.signal_id, iid, side)   # observation on its own thread; the entry does not wait
            cid = cl_ord_id_for(row["signal_id"])
            m.risk.state.set("next_exit", {"at_ms": now, "cfg": plan, "cl_ord_id": cid}
                             if plan else None)   # applied only to its own order's fill
            used = [k for k in assist.SWITCHED if (rec.get(k) or {}).get("mode") == "assist" and rec[k].get("applied")]
            used += ["smart_filter"] if sifted else []   # its trades and their result, for the page
            guarded = self.env == "live" and not plan and bool(used)   # for the guard
            # Register an entry before sending it so the monitor can account for fills that arrive first.
            # Keep the pre-send marker until the intent is available to the monitor.
            if guarded:
                self._guard_wait[iid] = {"cid": cid, "models": used, "sz": 0.0, "at": None, "pre": True}
            try:
                res = (self._enter_followed if fol else self._enter)(m.risk, m.executor, m.spec, prop, fres,
                                                                      snap["taken_at_ms"], ref or snap.get("mark_px"),
                                                                      snap.get("mark_px") or ref, equity,
                                                                      **({"still": lambda row=row: self._short_block() or engine_still(self, row), "deadline_ms": self._deadline_ms} if engine else {}))
            finally:
                if guarded and (self._guard_wait.get(iid) or {}).get("cid") == cid:
                    self._guard_wait[iid].pop("pre", None)   # the order is out (or refused): followed from now
            if res.get("stage") == "expired":   # not sent, so no exit waits for it
                m.risk.state.set("next_exit", None)
            out["entries"].append(res)
            if guarded and res.get("filled"):
                assist.guard_open(iid, now, used, float(res["filled"]) * m.spec.contract_value_usd(snap.get("mark_px") or ref))
                w = self._guard_wait.get(iid)
                if w and w["cid"] == cid:
                    w.update(sz=max(w["sz"], float(res["filled"])), at=w["at"] or now)
            why[sid] = f"{res.get('stage')}: {res.get('status') or ''} {res.get('reason') or ''}".strip()
            if res.get("filled") or res.get("stage") == "dry_run" or m.busy():
                open_ids.add(iid)   # a resting limit entry takes its place too; so does an unknown one
        for row in qualified:
            self._log_row(row, snaps, why.get(row.get("signal_id")) or out.get("reason") or "not reached", now)
        return out

    def _copy(self, snaps: Dict[str, Any], frames=None) -> list:
        """Run the selected Demo account's strategy with Live inputs and keep the normal Live position limits and exchange protection."""
        cfg, now = self.s["copy_account"], int(time.time() * 1000)
        try:
            from tools import b240_follow, live_copy
            if cfg.get("exact_hourly"):
                return self._b277_entries(cfg, snaps, now)
            if live_copy.referenced(cfg):
                cutoff = self._b406_cutoff()
                root = Path(__file__).resolve().parent
                checked = live_copy.approved_protection(root, cfg)
                if checked is None or now >= cutoff + 60_000:
                    return []
                if frames is None:
                    frames = live_copy.read_reference(root, checked, cutoff, now)
                lines = []
                for iid in snaps:
                    frame = frames.get(iid)
                    record = frame["accounts"][cfg["name"]]["entry"] if frame else None
                    if record:
                        self._b406_log(iid, cutoff, cfg, record, "entry")
                        if record["action"] == "trade":
                            lines.append(record["candidate"])
                    else:
                        self._b406_log(iid, cutoff, cfg, None, "entry")
                return live_copy.rows(checked, lines, now)
            lines, done = b240_follow.decide(Path(__file__).resolve().parent, {"id": f"copy:{cfg['name']}"}, snaps, now,
                                             self.__dict__.setdefault("_copy_cache", {}),
                                             b240_follow.reader(self.market_scanner), self._stream, self.models,
                                             {s.inst_id: s for s in self.market_scanner.eligible},
                                             minute=(self._deadline_ms - 60_000) if self._deadline_ms else None,
                                             volumes=self.volumes, account=cfg)
            b240_follow.record(self.logger.dir, lines, done)
            if cfg.get("opposite"):
                self._opposite(live_copy.signals(lines), copied=f"copy:{cfg['name']}")
            return live_copy.rows(cfg, lines, now)
        except Exception as e:  # noqa: BLE001  no new entry this minute; the exchange stops stay
            self.logger.log("RISK", "b323_copy_failed", account=cfg.get("name"), error=f"{type(e).__name__}: {e}"[:200])
            return []

    def _b406_position(self, market, iid, rows):
        from engine.core.log_io import append_jsonl

        with market.risk._lock:
            pos = market.state.get("risk_position") or {}
            plan = (pos.get("exit_overrides") or {}).get("b406_trade")
            if not plan or pos.get("b406_venue_key"):
                return
            key = self._pos_key(iid, rows)
            spec = market.risk.inst
            if key is None or spec.ct_type == "inverse":
                return
            contract_value = spec.contract_value_usd(1.0)
            with append_jsonl(self.logger.dir / "b406_positions.jsonl", sync=True) as fh:
                fh.write(json.dumps({"venue_key": key, "inst": iid, "side": pos["side"],
                                     "contract_value": contract_value, "b406_trade": plan}, allow_nan=False) + "\n")
            market.state.set("risk_position", {**pos, "b406_venue_key": key})

    def _b406_cutoff(self):
        return self._deadline_ms - 60_000 if self._deadline_ms else int(time.time()) // 60 * 60_000

    def _b406_frames(self, snaps, cfg):
        """Wait within this decision minute while the independent risk monitor keeps running."""
        from tools import live_copy

        root, cutoff = Path(__file__).resolve().parent, self._b406_cutoff()
        wanted = set(snaps) | {iid for iid, market in self.markets.items()
                              if ((market.state.get("risk_position") or {}).get("exit_overrides") or {}).get("b406_pick")
                              == live_copy.binding(cfg)}
        while True:
            frames = live_copy.read_reference(root, cfg, cutoff, int(time.time() * 1000))
            if (frames or not wanted or not self._deadline_ms or time.time() * 1000 >= self._deadline_ms - 3000
                    or self._stop_requested()):
                return frames
            time.sleep(.1)

    def _b406_log(self, iid, cutoff, cfg, record, part, **result):
        self.logger.log("RISK", "b406_parity", environment="live", inst_id=iid, cutoff_ms=cutoff,
                        account=cfg["name"], bundle=cfg.get("b406_bundle"), part=part,
                        reference_id=record["id"] if record else None,
                        reference_action=record["action"] if record else None,
                        status="matched" if record else "reference unavailable", **result)

    def _b406_exits(self, snaps, frames=None):
        """Evaluate one closed bar for a held position from the selected Demo account."""
        cfg = self.s.get("copy_account") or {}
        if self.env != "live" or not cfg.get("b406_bundle"):
            return
        from engine.learning import exit_timing, learned_loop
        from tools import live_copy

        root = Path(__file__).resolve().parent
        checked = live_copy.approved_protection(root, cfg)
        if checked is None:
            return
        cutoff = self._b406_cutoff()
        if frames is None:
            frames = live_copy.read_reference(root, checked, cutoff, int(time.time() * 1000))
        from engine.market.input_registry import position_snapshot, write_freshness

        if not self.dry:
            receipt = live_copy.running_choice(root, self.logger.dir)
            if receipt.get("pick") == live_copy.binding(checked):
                learned_loop.write(self.logger.dir / "b406_pick.json", {**receipt, "observed_ms": int(time.time() * 1000)})
        if self.models is not None:
            write_freshness(self.logger.dir / "b406_inputs.json", cutoff, [self.models.extra(iid, cutoff) for iid in snaps])
        model = None
        for iid, market in list(self.markets.items()):
            risk = market.risk
            pos = market.state.get("risk_position") or {}
            plan = (pos.get("exit_overrides") or {}).get("b406_trade")
            if not plan or not pos.get("opened_ms") or pos.get("b406_checked", 0) >= cutoff:
                continue
            try:
                frame = frames.get(iid)
                episode = live_copy.timing_key(pos["side"], plan["decision_ms"])
                ref = frame["accounts"][cfg["name"]]["timing"].get(episode) if frame else None
                if ref:
                    row, decision = ref["inputs"], {"action": ref["action"], "reason": "same closed Demo inputs"}
                else:
                    bars = _norm_candles((snaps.get(iid) or {}).get("candles", []))
                    bar = next((b for b in reversed(bars) if b["ts"] == cutoff - 60_000), None)
                    if bar is None:
                        self._b406_log(iid, cutoff, cfg, None, "timing", decision="hold")
                        continue
                    extra = self.models.extra(iid, cutoff) if self.models is not None else {}
                    forecast_for = getattr(self.models, "forecast", None)
                    try:
                        forecast = forecast_for(iid, "15m") if forecast_for is not None else None
                    except assist.ModelUnavailable:
                        forecast = None
                    inputs = position_snapshot(extra, forecast, cutoff, bar["c"])
                    row = exit_timing.prefix({**plan, **pos}, bar, cutoff, inputs)
                    if not row:
                        continue
                    if model is None:
                        model = learned_loop.load_bundle(root, cfg["b406_bundle"])["timing"]
                    decision = exit_timing.decide(model, row)
                with risk._lock:
                    current = market.state.get("risk_position") or {}
                    if current != pos:
                        continue
                    stop = market.state.get("stop") or {}
                    position = {**current, "inst": iid, "stop_px": stop.get("px")}
                    result = exit_timing.dispatch_live(risk, position, decision, picked=cfg, account=checked)
                    if market.state.get("risk_position") == current:
                        market.state.set("risk_position", {**current, "b406_checked": cutoff})
                learned_loop.record_prefix(self.logger.dir / "b406_prefix.jsonl", plan, iid, pos["side"], cutoff, row)
                self._b406_log(iid, cutoff, cfg, ref, "timing", decision=result["action"], sent=result["sent"])
                self.logger.log("RISK", "b406_exit_decision", inst_id=iid, bundle=cfg["b406_bundle"],
                                decision_ms=cutoff, decision=result["action"], sent=result["sent"])
            except (OSError, ValueError, TypeError, KeyError) as error:
                self.logger.log("RISK", "b406_exit_wait", inst_id=iid, reason=f"{type(error).__name__}: {error}"[:200])

    def _b277_inputs(self, inst, cutoff, lab):
        from tools import b240_follow
        cache = self.__dict__.setdefault("_b277_cache", {})
        current = self.__dict__.get("_b277_minute")
        if current is None or current[0] != cutoff:
            current = self._b277_minute = (cutoff, {})
        if inst not in current[1]:
            current[1][inst] = b240_follow.hourly_inputs(
                inst, cutoff, b240_follow.reader(self.market_scanner), cache, self.models, lab)
        return current[1][inst]

    def _b277_entries(self, cfg, snaps, now):
        from tools import b240_follow, live_copy
        root = Path(__file__).resolve().parent
        checked, why = live_copy.resolve_variant(root, cfg["variant_id"], cfg["policy_id"])
        if checked is None:
            self.logger.log("RISK", "exact_copy_refused", reason=why)
            self._exact_copy_refused = True
            return []
        if self.__dict__.pop("_exact_copy_refused", False):
            self.logger.log("RISK", "exact_copy_resolved")
        cutoff = self._deadline_ms - 60_000 if self._deadline_ms else now // 60_000 * 60_000
        lab = b240_follow._lab()
        specs = {s.inst_id: s for s in self.market_scanner.eligible}
        lines, missed, evaluated = [], {}, []
        for inst in sorted(snaps.keys() & specs.keys()):
            try:
                data, reason = self._b277_inputs(inst, cutoff, lab)
                if data is None:
                    missed[inst] = reason
                    continue
                market = self._market(specs[inst])
                with market.risk._lock:
                    hour = cutoff // 3_600_000
                    # A different strategy selection or process restart cannot reuse this completed hour.
                    prior = market.state.get("b277_entry_hours") or {}
                    if prior.get(cfg["variant_id"], 0) >= hour:
                        missed[inst] = "this confirmed hour was already considered"
                        continue
                    recent = {key: when for key, when in prior.items() if when >= hour}
                    market.state.set("b277_entry_hours", {**recent, cfg["variant_id"]: hour})
                    if market.state.save_error:
                        missed[inst] = "the confirmed-hour decision could not be saved"
                        continue
                line, why = b240_follow.hourly_decision(checked, inst, cutoff, data, lab)
                evaluated.append(inst)
                if line is not None:
                    lines.append(line)
                elif why:
                    self.logger.log("ANALYST", "b277_abstained", inst_id=inst, decision_ms=cutoff, reason=why)
            except Exception as error:
                missed[inst] = f"{type(error).__name__}: {error}"[:200]
        b240_follow.record(self.logger.dir, lines, {"event": "round", "id": f"copy:{cfg['name']}",
                            "decision_ms": cutoff, "ts_ms": now, "markets": evaluated, "sat_out": missed})
        return live_copy.rows(checked, lines, now)

    def _b277_exits(self):
        now = int(time.time() * 1000)
        cutoff = self._deadline_ms - 60_000 if self._deadline_ms else now // 60_000 * 60_000
        reader = getattr(getattr(self, "models", None), "inputs", None)
        exacts = {inst: ((market.state.get("risk_position") or {}).get("exit_overrides") or {}).get("exact_b277") or {} for inst, market in list(self.markets.items())}
        held = {(inst, exact["strategy"]) for inst, exact in exacts.items() if exact.get("strategy") in new_rules.TRADED}
        if reader is not None and (held or getattr(self, "_own_said", False)):   # all of them at once, read on its own thread
            self._own_said = bool(held)
            reader.own_held(held)
        for inst, market in list(self.markets.items()):
            pos = market.state.get("risk_position") or {}
            exact = (pos.get("exit_overrides") or {}).get("exact_b277")
            if not exact:
                continue
            try:
                from tools import b240_follow, live_copy
                if exact.get("implementation") != live_copy.hourly_version():
                    self.logger.log("RISK", "b277_exit_wait", inst_id=inst, reason="the held strategy's exit logic is unavailable")
                    continue
                lab = b240_follow._lab()
                data, _why = self._b277_inputs(inst, cutoff, lab)
                if data is None:
                    continue  # the independently enforced exchange stop stays in force
                c1, bars, extra = data
                closed_at = bars["1H"][-1]["ts"] + 3_600_000
                if max(pos["opened_ms"], pos.get("b277_checked_hour", 0)) >= closed_at:
                    continue
                strategy = exact["strategy"]
                if strategy in new_rules.TRADED:   # raises while the hour is not in; the exchange stop stays in force
                    reason = reader.own_exit(inst, strategy, exact["setting"], pos["side"], pos["opened_ms"], closed_at)
                else:
                    reason = lab.b275_strategies.bar_exit(strategy, pos["side"], bars["1H"], bars["1D"], extra)
                if not reason and exact.get("opposite"):
                    sig = lab.read_signals(inst, c1, bars, cutoff, extra=extra)[strategy]
                    if (lab.opposite_exit.signal_counts(sig["action"], "exit" in sig, c1[-1]["ts"], cutoff)
                            and lab.opposite_exit.closes_now(pos["opened_ms"], pos["side"], sig["action"], cutoff)):
                        reason = "opposite signal"
                with market.risk._lock:
                    current = market.state.get("risk_position") or {}
                    identity = market.risk._close_identity(pos)
                    if (identity and market.risk._close_identity(current) == identity
                            and (current.get("exit_overrides") or {}).get("exact_b277") == exact
                            and current.get("b277_checked_hour", 0) < closed_at):
                        changes = {"risk_position": {**current, "b277_checked_hour": closed_at}}
                        was = market.state.get("close_asked")
                        bound = (isinstance(was, dict) and was.get("b277") == exact["policy_id"]
                                 and was.get("reason") and all(was.get(k) == v for k, v in identity.items()))
                        # Close reconciliation uses the original request, including its timestamp.
                        if reason and not bound:
                            changes["close_asked"] = {**identity,
                                                      "at_ms": cutoff, "b277": exact["policy_id"], "reason": reason}
                        elif not bound and isinstance(was, dict) and was.get("b277"):
                            changes["close_asked"] = None
                        market.state.update(**changes)
            except Exception as error:
                self.logger.log("RISK", "b277_exit_wait", inst_id=inst, reason=f"{type(error).__name__}: {error}"[:200])

    def _replay_closes(self, read=None):
        """Apply a published Demo close only to the same approved trade, identified by account generation, fingerprint, market, side and decision minute.
        Keep the exchange stop until the close fills, and log any close that cannot be matched."""
        from tools import live_copy
        try:
            closes = read(self) if read else live_copy.replay_closes(Path(__file__).resolve().parent)
        except Exception as error:  # noqa: BLE001  no close asked this minute; every exit and exchange stop stays
            self.logger.log("RISK", "replay_close_wait", reason=f"{type(error).__name__}: {error}"[:200])
            return
        now = int(time.time() * 1000)
        for iid, market in list(self.markets.items()):
            pos = market.state.get("risk_position") or {}
            identity = market.risk._close_identity(pos)
            episode = (pos.get("exit_overrides") or {}).get("replay_episode")
            key = live_copy.episode_id(episode) if isinstance(episode, dict) else None
            if key not in closes:
                continue
            skipped = None
            if episode.get("inst") != iid or episode.get("side") != pos.get("side"):
                skipped = "the position has another coin or side than Demo's trade"
            elif not identity:
                skipped = "OKX's position id or creation time is not known yet"
            else:
                with market.risk._lock:
                    current, was = market.state.get("risk_position") or {}, market.state.get("close_asked") or {}
                    if (market.risk._close_identity(current) != identity
                            or (current.get("exit_overrides") or {}).get("replay_episode") != episode):
                        skipped = "the position changed during this check"
                    elif all(was.get(k) == v for k, v in identity.items()):
                        continue
                    else:
                        market.state.set("close_asked", {**identity, "at_ms": now,
                                                         "replay": key, "reason": f"Demo closed it: {closes[key]}"})
            if skipped:
                said = self.__dict__.setdefault("_replay_skips", set())
                if (iid, key, skipped) not in said:
                    said.add((iid, key, skipped))
                    self.logger.log("RISK", "replay_close_skipped", inst_id=iid, held=pos.get("side"), reason=skipped,
                                    message=f"{iid}: Demo closed this trade ({closes[key]}), Live did not: {skipped}")
                continue
            self.logger.log("RISK", "replay_close", inst_id=iid, held=pos["side"], reason=closes[key],
                            message=f"{iid}: Demo closed this replayed trade ({closes[key]}): close asked")

    def _opposite(self, rows: list, copied: Optional[str] = None) -> None:
        """Use the shared opposite-signal rule to request a close for the selected account's position.
        Keep the exchange stop until the close fills and let separately admitted versions keep their own exits."""
        from tools import opposite_exit
        now = int(time.time() * 1000)
        for r in rows:
            m = self.markets.get(r.get("inst_id"))
            # Use the time the candle closed so this close follows the same condition as Demo.
            if m is None or (not copied and r.get("strategy") not in self.market_analyst.cfg.strategies) \
                    or not opposite_exit.signal_counts(r.get("action"), True, r.get("candle_ts"), now):
                continue
            pos = m.state.get("risk_position") or {}
            identity = m.risk._close_identity(pos)
            own = (pos.get("exit_overrides") or {}).get("version_id")
            if not pos.get("side") or (own != copied if copied else pos.get("exit_overrides")) \
                    or not identity:
                continue
            if opposite_exit.closes_now(pos["opened_ms"], pos["side"], r["action"], min(int(r["candle_ts"]) + 60_000, now)):
                ask = {**identity, "at_ms": now, "signal_id": r.get("signal_id")}
                with m.risk._lock:
                    was = m.state.get("close_asked") or {}
                    current = m.state.get("risk_position") or {}
                    if (m.risk._close_identity(current) != identity
                            or current.get("exit_overrides") != pos.get("exit_overrides")
                            or all(was.get(k) == v for k, v in identity.items())):
                        continue
                    m.state.set("close_asked", ask)
                    self.logger.log("RISK", "opposite_signal", inst_id=r["inst_id"], strategy=r["strategy"],
                                    held=pos["side"], signal=r["action"],
                                    message=f"{r['inst_id']}: {r['strategy']} {r['action']} against the {pos['side']} position: close asked")

    def _follow(self, snaps: Dict[str, Any]) -> Optional[list]:
        """Skip automatic follow while Live trades the account or model selected at Start.
        Otherwise follow the current eligible Demo account only when the handoff is safe, using its frozen exits and the Live risk checks."""
        if self.env != "live" or self.pick or self.s.get("opposite_close"):   # the selected account keeps its own rules
            return None
        prev = self.state.get("b240_follow")
        followed = isinstance(prev, dict) and bool(prev.get("id"))
        L, now, root = self.logger, int(time.time() * 1000), Path(__file__).resolve().parent
        try:
            from tools import b240_follow, live_copy

            mon = self.__dict__.setdefault("_follow_mon", b240_follow.Background())
            if self.dry:
                st, changed = b240_follow.update(root, self.logger.dir, prev, self._live_flat, now, self.s["risk"], mon)
            else:
                start = self._start_selection
                flat = lambda: not self._saved_markets() and self._live_flat()
                with live_copy.selection_gate(root, L.dir, flat, now, os.getpid()) as gate:
                    _saved, confirmed, commit = gate
                    if confirmed.get("start_identity") != start["start_identity"]:
                        raise ConfigError("The confirmed Live selection is unavailable")
                    if live_copy.follow_selection(start, prev)["identity"] != confirmed.get("identity"):
                        prev = confirmed.get("follow")
                    st, changed = b240_follow.update(root, L.dir, prev, self._live_flat, now, self.s["risk"], mon,
                                                     confirm=lambda selected: commit(live_copy.follow_selection(start, selected)))
            if changed:
                self.state.set("b240_follow", st)
                L.log("RISK", "b240_follow", follow=st, message=b240_follow.said(st))
            if not st["id"]:
                return None
            if not st["entries"]:
                return []
            lines, done = b240_follow.decide(root, st, snaps, now, self.__dict__.setdefault("_follow_cache", {}),
                                             b240_follow.reader(self.market_scanner), self._stream, self.models,
                                             {s.inst_id: s for s in self.market_scanner.eligible},
                                             minute=(self._deadline_ms - 60_000) if self._deadline_ms else None,
                                             volumes=self.volumes)   # the round's minute, frozen inputs, accel volume
            b240_follow.record(self.logger.dir, lines, done)
            return b240_follow.rows(st, lines, now)
        except Exception as e:  # noqa: BLE001  On failure, this account opens no trades this minute.
            L.log("RISK", "b240_follow_failed", error=f"{type(e).__name__}: {e}"[:200])
            return [] if followed else None

    def _log_row(self, row: Dict[str, Any], snaps: Dict[str, Any], why: str, now: int) -> None:
        """Write one signal row per accepted analyst signal for future training, independently of order handling."""
        try:
            sid = row["signal_id"]
            if sid in self._rows_logged:
                return
            if len(self._rows_logged) > 5000:
                self._rows_logged.clear()
            self._rows_logged.add(sid)
            data = self.models.row(row["inst_id"], _norm_candles((snaps.get(row["inst_id"]) or {}).get("candles", [])),
                                   row["action"], row.get("raw_score", row["score"]), row["strategy"], now) \
                if self.models is not None and hasattr(self.models, "row") else {}
            data["candle_ms"] = data.get("candle_ms") or row.get("candle_ts")   # the scan's own time when no candles
            from tools import okx_listings  # listing age and announced delistings, logged only
            data.update(okx_listings.for_signal(
                row["inst_id"], now, lambda path, params: self.client.get(path, params),
                Path(__file__).resolve().parent / "data" / okx_listings.HISTORY_NAME))
            self.logger.log("ANALYST", "signal_row", ref=sid, inst_id=row["inst_id"], action=row["action"],
                            score=row["score"], outcome=why, **data)
            self._db_put("signal_rows", [{"ts_ms": now, "ref": sid, "inst_id": row["inst_id"],
                                          "action": row["action"], "score": row["score"], "outcome": why,
                                          **data, "source": self.env, "strategy": row.get("strategy") or ""}])   #
        except Exception as e:  # noqa: BLE001  logging only
            try:
                self.logger.log("ANALYST", "signal_row_failed", ref=row.get("signal_id"), error=f"{type(e).__name__}: {e}"[:200])
            except Exception:  # noqa: BLE001
                pass

    def shutdown(self) -> None:
        self._running = False
        if self.models is not None:
            self.models.stop()
        self._mon_stop.set()
        if self._mon is not None:
            self._mon.join(timeout=10)
        if self._entry_lock.acquire(timeout=40):   # a minute round that is placing an order finishes first
            self._entry_lock.release()
        self._settle_resting("the bot stopped")   # no limit entry rests on OKX while the bot is off
        if self._stream is not None:
            self._stream.stop()
        self.logger.log("RUNNER", "stopped", recap=self._recap())
        still = [iid for iid, m in self.markets.items() if m.state.get("risk_position")]
        if still and not self.dry:
            print(f"NOTE: {len(still)} {self.env} position(s) still open ({', '.join(still)}). Their stops stay "
                  "on OKX; restart the bot to resume trailing.")


def _set_title(env: str) -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f"Open Trading Engine {env.upper()}" + (" - REAL MONEY" if env == "live" else ""))
        except Exception:  # noqa: BLE001
            pass


def _live_state_refused(error: StateError) -> int:
    if isinstance(error.__cause__, OSError) and not isinstance(error.__cause__, FileNotFoundError):
        action = ("Retry Live Start once the file is accessible. If it stays unreadable, restore "
                  "the named file from the last verified Live-state backup.")
    else:
        action = ("Restore the named file from the last verified Live-state backup "
                  "before trying Live Start again.")
    print(f"Live startup blocked. {error}. Existing stops stay on OKX. Check open positions in the OKX app. {action}",
          flush=True)
    return 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Six-role OKX desk (Demo by default)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true", help="Demo, read-only checks, no orders")
    g.add_argument("--demo", action="store_true", help="OKX Demo Trading with automatic entries and exits")
    g.add_argument("--live-check", action="store_true", help="OKX Europe LIVE, read-only check, never orders")
    g.add_argument("--live", action="store_true", help="OKX Europe LIVE orders (needs live.orders_enabled=true "
                                                       "or --confirm-live)")
    ap.add_argument("--confirm-live", action="store_true",
                    help="you confirm live orders for this run (the dashboard's Start Live button passes this)")
    ap.add_argument("--leverage", type=int, choices=LEVERAGES, default=None,
                    help="leverage for this run; the position grows with it (the dashboard's choice at Start)")
    ap.add_argument("--exit-rule", choices=tuple(EXIT_RULES), default=None,
                    help="exit rule for this run (the dashboard's choice at Start); default: exit_rule in settings.json")
    ap.add_argument("--strategy", default=None,
                    help="the one strategy of this run (the dashboard's choice at Start); default: analyst.strategies")
    ap.add_argument("--entry", choices=ENTRY_CHOICES, default=None,
                    help="market or a post-only limit at the best bid or ask, cancelled after 1 or 5 minutes")
    ap.add_argument("--coins", default="", help="comma-separated markets for new entries (default: all)")
    ap.add_argument("--pick", default=None, help="dashboard model and strategy selection as JSON")
    ap.add_argument("--opposite", action="store_true",
                    help="close at the first opposite signal from the selected strategy")
    ap.add_argument("--account", default=None,
                    help="Demo account selected for Live, using that account's rules")
    ap.add_argument("--copy-variant-id", default=None, help="exact Demo account generation from the saved Live selection")
    ap.add_argument("--copy-fingerprint", default=None, help="configuration fingerprint from the saved Live selection")
    ap.add_argument("--once", action="store_true", help="run a single cycle and exit")
    ap.add_argument("--live-revision", help=argparse.SUPPRESS)
    ap.add_argument("--live-intent", help=argparse.SUPPRESS)
    ap.add_argument("--copy-account-pin", help=argparse.SUPPRESS)
    ap.add_argument("--settings", default=None, help="path to settings.json")
    a = ap.parse_args(argv)
    if a.strategy is not None and a.strategy not in STRATEGY_CHOICES and a.copy_variant_id is None:
        ap.error("the Start strategy must be one of " + ", ".join(STRATEGY_CHOICES))
    try:
        try:
            pick = json.loads(a.pick) if a.pick else None
        except ValueError:
            raise ConfigError("the Start pick cannot be read: pick again on the dashboard")
        if a.live:
            from tools import live_copy
            root = Path(__file__).resolve().parent
            revision = a.live_revision or live_copy.choice_revision(live_copy.saved_choice(root))
            request = live_copy.launch_request(root).get("id")
            launch_args = None
            if a.live_intent is not None:
                raw = list(argv if argv is not None else sys.argv[1:])
                if raw[-2:] != ["--live-intent", a.live_intent] or not a.live_revision or not a.confirm_live:
                    raise ConfigError("The dashboard Live Start arguments could not be verified")
                request, launch_args = a.live_intent, raw[:-2]
        manual = isinstance(pick, dict) and "manual_profile" in pick
        if manual:
            from tools import live_models

            if (not a.live or launch_args is None or any(x is not None for x in (
                    a.leverage, a.exit_rule, a.strategy, a.entry, a.account, a.settings,
                    a.copy_variant_id, a.copy_fingerprint, a.copy_account_pin)) or a.coins or a.opposite):
                raise ConfigError("The saved model needs a dashboard Start with the reviewed Live configuration")
            try:
                saved = live_copy.saved_choice(root, strict=True)
            except (OSError, ValueError, RecursionError) as error:
                raise ConfigError("The saved Live model approval could not be read") from error
            if revision != live_copy.choice_revision(saved) or not live_copy.matches_choice(saved, {}, pick):
                raise ConfigError("The saved Live model approval changed before Start")
            live_copy.verify_launch(root, request, launch_args, saved, live_copy.running_choice(root), manual=True)
        exact = exact_copy_start(a, pick)
        hourly = exact is not None and exact.get("exact_hourly")
        s = load_settings(a.settings)
        if manual and pick["manual_profile"] != live_models.review_profile(
                live_models.profile(apply_env(s, "live")), pick.get("kind")):
            raise ConfigError("The reviewed Live configuration changed before Start")
        engine_coins = live_copy.coins(root) if manual and pick.get("engine") else []   # the coins Demo trades, as every copy
        if manual and pick.get("engine") and not engine_coins:
            raise ConfigError("Demo's coin list cannot be read, so Live does not know this model's coins")
        s = run_settings(s, a.leverage, a.exit_rule, None if hourly else a.strategy,
                         a.entry or ("market" if exact is not None else None),
                         [c.strip() for c in a.coins.split(",") if c.strip()] or engine_coins, pick, a.opposite)
        if exact and (hourly or live_copy.referenced(exact)) and not (s.get("runtime") or {}).get("multi_market"):
            raise ConfigError("the exact Demo copy requires the existing multi-market protected order path")
        if a.account:   #
            s["copy_account"] = exact if exact is not None else copy_account(a.account)
            if exact is not None:
                s["opposite_close"] = bool(exact.get("opposite"))
            elif s["copy_account"].get("opposite"):
                s["opposite_close"] = True
        mode ="dry-run" if a.dry_run else "demo" if a.demo else "live-check" if a.live_check else "live"
        if mode == "live-check":
            from tools.live_check import run_live_check
            return run_live_check(s)
        desk_cls = MultiDesk if (s.get("runtime") or {}).get("multi_market") else Desk
        desk = desk_cls(s, mode, confirm_live=a.confirm_live)
        if a.live:
            desk._launch_revision = revision
            desk._dashboard_launch = launch_args is not None
            desk._launch_request, desk._launch_args = request, launch_args
            desk._launch_account_pin = a.copy_account_pin
    except StateError as e:
        return _live_state_refused(e)
    except ConfigError as e:
        print(f"Config error: {e}")
        return 2

    lock = None
    if not desk.dry:
        lock = runlock.acquire(runlock.lock_path(desk.env), attempts=5)
        if lock is None:
            print(f"A {desk.env} bot is already active. Check the dashboard before starting another.")
            return 3
    try:
        if lock is not None:
            atomic_write(runlock.pid_path(desk.env), str(os.getpid()))
            _set_title(desk.env)
        with runlock.stop_signals(desk._shutdown_requested):
            desk.run(once=a.once)
    except KeyboardInterrupt:
        print("Stopped by user.")
    except StateError as e:
        return _live_state_refused(e)
    except ConfigError as e:
        print(f"Config error: {e}")
        return 2
    finally:
        try:
            desk.logger.close()
        finally:
            if lock is not None:
                try:
                    runlock.pid_path(desk.env).unlink()
                except OSError:
                    pass
                runlock.release(lock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
