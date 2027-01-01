"""The practice world for the learning agent: one coin's old per-minute prices, played trade by trade.
Read-only: no key, no orders, no internet, and the bot does not load it. settings.json is not read.

    world = PracticeWorld.from_binance(Path(r"...\\data\\klines"), "BTCUSDT", "2024-01", "2024-02")
    obs = world.reset()
    obs, reward, done, info = world.step(action)       # the Gym shape, so B20 can wrap it

action is 0 or 1. At a breakout signal: SKIP or TAKE. In a trade, once a minute: HOLD or CLOSE. The agent chooses
nothing else: leverage and position size are fixed, and the exit rule's stop and target keep working in every trade.

Signals, entry (next minute's open) and exits are the backtest's own (tools/backtest.py), so "always take, always
hold" gives the rule test's trades, one at a time with the bot's cooldown. CLOSE fills at the next minute's open.
The observation at a minute uses nothing after that minute's close (OBS names it); unknown values are 0.

Reward, in percent of the starting balance:
    result    change of the open trade's result after costs, marked at each minute's close (sums to the trade's net)
  - dip       w_dip x how much deeper the balance fell below its peak than ever before in this episode
  - trade     w_trade for every trade taken
  - exposure  w_exposure x position (share of the balance) x hours in the market
The three penalties are zero by default, so the reward uses each trade result after
the real costs and funding only. Their code stays, so they can come back.

LIMITS
- Fees and slippage are the rule test's fixed numbers below, or with costs= the simulated ones of tools/fill_sim.py (B33:
  spread and impact per coin and moment); every order fills, in full, at the candle's price. No queue or delay.
  Funding counts as a cost for longs and shorts alike.
- Dips are seen at minute closes only, not inside a minute.
- Not in here: the bot's market filters, its daily-loss and drawdown stops, other coins, other strategies.
"""
from __future__ import annotations

import bisect
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import assist  # noqa: E402
import backtest as bt  # noqa: E402
import binance_candles as bc  # noqa: E402
import fill_sim as fs  # noqa: E402
import train_entry_model as tm  # noqa: E402
from analyst import LONG, AnalystConfig  # noqa: E402
from config import DEFAULTS, EXIT_RULES, with_leverage  # noqa: E402
from scanner_analyst import AccelConfig  # noqa: E402

M1 = 60_000
SKIP, TAKE = 0, 1
HOLD, CLOSE = 0, 1
FEE_BPS, SLIP_BPS = 5.0, 2.0          # per side, as tools/rule_test.py and tools/backtest.py
FUNDING_BPS_8H = 1.0
COST_BPS = 2 * (FEE_BPS + SLIP_BPS)   # a round trip
# Penalty weights used only when training the agent.
W_DIP = 0.0           # per 1% of balance that the deepest dip gets deeper
W_TRADE = 0.0         # percent of balance per trade taken
W_EXPOSURE = 0.0      # percent of balance per hour with the whole balance in the market
PRICE_INPUTS = assist.FEATURES[:-len(assist.EXTRA)]   # what the model reads from the candles themselves
OBS = ("in_trade", "open_pct", "held_hours", "dip_pct", "worst_dip_pct", *PRICE_INPUTS)


class PracticeWorld:
    def __init__(self, c1: List[Dict[str, Any]], symbol: str = "BTCUSDT", far: Dict[str, Any] | None = None,
                 rule: str = "auto_bodem", leverage: int = 10, position_pct: float | None = None, start_ms: int = 0,
                 w_dip: float = W_DIP, w_trade: float = W_TRADE, w_exposure: float = W_EXPOSURE,
                 costs: Dict[str, Any] | None = None):
        """c1: 1m candles, oldest first. far: the coin's 4H/1D history (train_entry_model.far_levels).
        position_pct: position value as a share of the balance, default the bot's default at this leverage.
        costs: a calibration of tools/fill_sim.py: each trade's costs then follow its coin and moment.
        start_ms: signals before it are left out; those candles are only warm-up."""
        self.c1, self.far, self.leverage = c1, far, leverage
        self.risk = {**DEFAULTS["risk"], **EXIT_RULES[rule]}
        if position_pct is None:
            position_pct = with_leverage(DEFAULTS, leverage)["executor"]["max_position_pct_of_equity"]
        self.position_pct = float(position_pct)
        self.w_dip, self.w_trade, self.w_exposure = w_dip, w_trade, w_exposure
        self.ts = [b["ts"] for b in c1]
        self.costs = fs.Costs(costs, symbol, c1) if costs else None
        self.c5 = bt.to_5m(c1)
        an = AnalystConfig(**{**{k: v for k, v in DEFAULTS["analyst"].items() if k in AnalystConfig.__dataclass_fields__},
                              "min_score": tm.TRAIN_MIN_SCORE})   # the agents' world takes Training's cut
        self.signals = [s for s in bt.signals(c1, an, AccelConfig(), an.min_score, COST_BPS, symbol, ("breakout",))
                        if self.ts[s["i"]] >= start_ms and self._inputs(s["i"], s) is not None
                        and (self.costs is None or math.isfinite(self.costs.side(s["i"])))]
        if not self.signals:
            raise ValueError("no breakout signal in these candles")
        self.done = True   # until reset()

    @classmethod
    def from_binance(cls, folder: Path, symbol: str, start: str, before: str, **kw) -> "PracticeWorld":
        """The downloaded files (data\\klines, read only), months start (YYYY-MM) up to, not including, before.
        A trade still open at the end closes on the last candle, so nothing of the next period is seen."""
        lo, hi = bc.month_ms(start), bc.month_ms(before)
        c1 = bc.load(Path(folder), symbol, "1m", lo - tm.WARM, hi)
        return cls(c1, symbol, tm.far_levels(Path(folder), symbol), start_ms=lo, **kw)

    # ---------- the Gym shape ----------
    def reset(self, start: int = 0) -> List[float]:
        """start: the signal the episode begins at (0: the first)."""
        self.n, self.trade, self.done = start, None, False
        self.balance = self.peak = self.worst = 0.0   # result so far, percent of the starting balance
        return self._obs()

    def step(self, action: int) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        if self.done:
            raise RuntimeError("the episode is over: call reset()")
        if action not in (0, 1):
            raise ValueError(f"action must be 0 or 1, not {action!r}")
        parts = dict.fromkeys(("result", "dip", "trade", "exposure"), 0.0)
        closed = None
        if self.trade is None:
            if action == TAKE:
                self._open()
                parts["trade"] = -self.w_trade
                closed = self._minute(self.trade["entry_i"], parts)
            else:
                self.n += 1
        elif action == CLOSE:
            t, i = self.trade, self.t + 1   # i exists: a trade still open ends on a later candle
            net = self._net(t, self.c1[i]["o"], i)
            self._book(net, parts)
            closed = self._close(i, net, "agent_close")
        else:
            closed = self._minute(self.t + 1, parts)
        self.done = self.trade is None and self.n >= len(self.signals)
        info = {"parts": parts, "closed": closed, "in_trade": self.trade is not None,
                "ts": None if self.done else self.ts[self._now()]}   # the minute the new observation is about
        return self._obs(), sum(parts.values()), self.done, info

    def hold_to_exit(self) -> Tuple[List[float], float, bool, Dict[str, Any]]:
        """Every HOLD until the exit rule ends the open trade, in one call: the same minutes, marks, dips and reward as
        stepping HOLD minute by minute, without making the observations of the minutes in between (those are what
        is slow). For one decision per signal (tools/train_agent.make_env)."""
        if self.done or self.trade is None:
            raise RuntimeError("no open trade to hold")
        parts = dict.fromkeys(("result", "dip", "trade", "exposure"), 0.0)
        closed = None
        while closed is None:
            closed = self._minute(self.t + 1, parts)
        self.done = self.n >= len(self.signals)
        info = {"parts": parts, "closed": closed, "in_trade": False, "ts": None if self.done else self.ts[self._now()]}
        return self._obs(), sum(parts.values()), self.done, info

    # ---------- inside ----------
    def _open(self) -> None:
        s = self.signals[self.n]
        i = s["i"] + 1
        plan = bt._exit_plan(self.c1, self.c5, s, self.risk, i, far=self.far)
        # How the exit rule alone ends this trade. This looks ahead on purpose: it is the world, not the agent.
        # Nothing of it is shown before that minute is reached.
        cost = self.costs.round_trip(s["i"]) if self.costs else COST_BPS
        end = bt._replay_exit(self.c1, s, i, *plan, cost, FUNDING_BPS_8H)
        self.trade = {"signal": s, "entry_i": i, "px": self.c1[i]["o"], "d": 1 if s["action"] == LONG else -1, "cost": cost,
                      "end_i": bisect.bisect_left(self.ts, end["exit_ts"]), "end": end, "value": 0.0}

    def _net(self, t: Dict[str, Any], px: float, i: int) -> float:
        """Result after costs in bps if the trade ended at px in candle i (the backtest's formula)."""
        hold_h = (self.ts[i] - self.ts[t["entry_i"]]) / 3_600_000
        return t["d"] * (px / t["px"] - 1) * 1e4 - t["cost"] - FUNDING_BPS_8H * hold_h / 8

    def _minute(self, i: int, parts: Dict[str, float]) -> Dict[str, Any] | None:
        """One minute in the market: candle i."""
        t = self.trade
        self.t = i
        parts["exposure"] -= self.w_exposure * self.position_pct / 60
        if i >= t["end_i"]:
            self._book(t["end"]["net_bps"], parts)
            return self._close(i, t["end"]["net_bps"], t["end"]["reason"])
        self._book(self._net(t, self.c1[i]["c"], i), parts)
        return None

    def _book(self, net_bps: float, parts: Dict[str, float]) -> None:
        value = net_bps * self.position_pct / 100   # percent of the balance
        change = value - self.trade["value"]
        self.trade["value"] = value
        parts["result"] += change
        self.balance += change
        self.peak = max(self.peak, self.balance)
        deeper = self.peak - self.balance - self.worst
        if deeper > 0:
            parts["dip"] -= self.w_dip * deeper
            self.worst += deeper

    def _close(self, i: int, net_bps: float, reason: str) -> Dict[str, Any]:
        t, self.trade = self.trade, None
        out = {"entry_ts": self.ts[t["entry_i"]], "exit_ts": self.ts[i], "side": t["signal"]["action"],
               "net_bps": round(net_bps, 2), "reason": reason}
        free = self.ts[i] + M1 + float(self.risk["cooldown_after_exit_s"]) * 1000   # as backtest.chronological
        while self.n < len(self.signals) and self.ts[self.signals[self.n]["i"] + 1] < free:
            self.n += 1
        return out

    def _now(self) -> int:
        return self.t if self.trade else self.signals[self.n]["i"]

    def _inputs(self, i: int, s: Dict[str, Any]):
        """assist.features of the candles up to and including i; None when a minute is missing."""
        return assist.features(self.c1[max(0, i - assist.HISTORY + 1):i + 1], s["action"], s["raw"])

    def _obs(self) -> List[float]:
        if self.done:
            return [0.0] * len(OBS)
        t = self.trade
        i = self._now()
        x = self._inputs(i, t["signal"] if t else self.signals[self.n])
        x = x[:len(PRICE_INPUTS)] if x else [0.0] * len(PRICE_INPUTS)
        state = ([1.0, t["value"], (self.ts[i] - self.ts[t["entry_i"]]) / 3_600_000] if t else [0.0, 0.0, 0.0])
        return [v if v == v else 0.0 for v in (*state, self.peak - self.balance, self.worst, *x)]
