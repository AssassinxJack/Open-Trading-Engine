"""Offline breakout comparisons use only completed candles and a chronological entry."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import backtest as bt
from analyst import AnalystConfig
from config import DEFAULTS, EXIT_RULES


def candle(i, *, o=100.0, h=100.15, l=99.85, c=100.0, vol=10, confirm="1"):
    return dict(ts=i * bt.M1, o=o, h=h, l=l, c=c, vol=vol, confirm=confirm)


def breakout_series():
    c1 = [candle(i) for i in range(130)]
    c1[94].update(h=101.0, l=99.0)
    c1[100].update(h=101.55, l=100.1, c=101.55, vol=50)
    c1[101].update(o=101.1, h=101.1)
    c1[102].update(o=101.2, h=101.2)
    return c1


def candidates(c1, **kwargs):
    return [s for s in bt.experiment_signals(c1, AnalystConfig(), 14, "BTC", **kwargs) if s["i"] == 100]


def test_atr_scoring_can_admit_a_signal_close_to_the_entry_boundary():
    c1 = breakout_series()
    assert candidates(c1) == []
    signal, = candidates(c1, atr_score=True)
    assert signal["score"] == pytest.approx(0.86)
    assert (signal["ref_px"], signal["entry_i"], signal["signal_close"]) == (101.0, 101, 101.55)
    assert signal["entry_extension_bps"] < signal["signal_extension_bps"]
    assert not bt.experiment_signals(c1, AnalystConfig(), 25.01, "BTC", atr_score=True)


def test_delay_still_checks_extension_at_the_delayed_entry():
    c1 = breakout_series()
    original, = candidates(c1, atr_score=True)
    delayed, = candidates(c1, atr_score=True, delay_minutes=1)
    assert delayed["entry_i"] == 102
    assert original["score"] == delayed["score"]
    c1[102].update(o=102, h=102)
    assert candidates(c1, atr_score=True, delay_minutes=1) == []
    c1[102].update(o=101.2, h=101.2)
    c1[101]["confirm"] = "0"
    assert candidates(c1, atr_score=True, delay_minutes=1) == []
    assert candidates(c1[:101] + c1[102:], atr_score=True) == []


def test_target_gate_uses_the_existing_bodem_rule_and_never_uses_partial_bars():
    entry_i = 1002
    c1 = [candle(i, h=100.4, l=99.9) for i in range(1020)]
    c1[500]["h"] = 102
    c1[1001]["h"] = 110  # Incomplete 5m candle before entry.
    c1[1002]["h"] = 105
    sig = dict(i=1001, entry_i=entry_i, action="LONG", strategy="breakout")
    fives = bt.to_5m(c1)
    bodem = {**DEFAULTS["risk"], **EXIT_RULES["atr_5m_bodem"]}
    ordinary = {**DEFAULTS["risk"], **EXIT_RULES["atr_5m"]}
    t = bt.experiment_trade(c1, fives, sig, bodem, 14, 0)
    assert t["entry_ts"] == c1[entry_i]["ts"]
    assert t["reason"] == "take_profit"
    assert t["bodem_used"] and t["selected_atr_bar"] == "5m"
    assert t["target_bps"] == pytest.approx(175)
    assert bt.experiment_trade(c1, fives, sig, bodem, 14, 0,
                               min_target_multiple=3, estimated_cost_bps=60) is None
    assert bt.experiment_trade(c1, fives, sig, ordinary, 14, 0,
                               min_target_multiple=3, estimated_cost_bps=60)["target_bps"] == pytest.approx(400)


def test_target_gate_includes_exact_equality_and_missing_exit_atr_skips():
    c1 = breakout_series()
    sig, = candidates(c1, atr_score=True)
    fives = bt.to_5m(c1)
    pct = {**DEFAULTS["risk"], "take_profit_pct": 0.0042}
    t = bt.experiment_trade(c1, fives, sig, pct, 14, 0, min_target_multiple=3)
    assert t["target_bps"] == pytest.approx(42)
    assert t["entry_px"] == c1[101]["o"]
    assert bt.experiment_trade(c1, fives, sig, {**pct, **EXIT_RULES["atr_1u"]}, 14, 0) is None




def test_experiment_can_find_exits_beyond_legacy_replay_horizon(monkeypatch):
    monkeypatch.setattr(bt, "HORIZONS", (1, 2, 3))
    c1 = [candle(i) for i in range(12)]
    c1[8]["h"] = 103
    sig = dict(i=0, entry_i=1, action="LONG", strategy="breakout", c5_end=0)
    fives = bt.to_5m(c1)
    old = bt.replay(c1, fives, sig, DEFAULTS["risk"], 14, 0)
    assert old["reason"] == "open_at_end"
    trade = bt.experiment_trade(c1, fives, sig, DEFAULTS["risk"], 14, 0)
    assert trade["reason"] == "take_profit"
    assert trade["exit_ts"] == c1[8]["ts"]
