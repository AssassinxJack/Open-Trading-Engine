"""Synthetic calibration, rotation, pinning and disclosure. No account or network is needed."""
import json

import pytest

from dashboard import engine_view
from engine.demo import fill_sim as fs, paper_lab
from engine.learning import engine_round

AT = {"wild": 1.3, "range60": 9.0, "volume60": 2e5, "day_usd": 1e8, "close": 100.0,
      "open": 100.1, "low1": 99.0, "high1": 101.0, "low5": 99.0, "high5": 101.0}


def measured():
    cal = fs.calibrate(None)
    cal.update(made="2030-01-01 00:00", books_read=50, live_fills=30, fee_fills=30, maker_fills=2,
               size_samples=30, size_usd=42.5, k=0.8, fee_taker_bps=4.5, fee_maker_bps=1.5,
               half_spread_bps={"BTC": 0.4}, spread_counts={"BTC": 50}, default_half_spread_bps=28.9,
               live_vs_signal_bps=2.1, fills_with_book=20, live_vs_book_bps=-0.2, estimate_at_fills_bps=1.0)
    cal["real"] = {"trades": 30, **{kind: {f"coin:BTC|{key}": {"bps": bps, "n": 12} for key in fs.STARTER_ROWS[kind]}
                                   for kind, bps in (("fee", 5.2), ("entry", 3.0), ("stop", 6.0))}}
    return cal


def test_new_pc_and_whole_record_validation(tmp_path):
    train = tmp_path / "logs" / "training"
    got = fs.measure(tmp_path / "logs", train)
    assert got == fs.read_costs(train / fs.FILE) and "0 order books" in got["starter"]
    assert fs.said(got).startswith(fs.ASSUMED) and fs.describe(got)[0].startswith(fs.ASSUMED)
    assert fs.assumed(tmp_path) == fs.ASSUMED
    assert not fs.usable({}) and not fs.usable({"books_read": 1, "live_fills": 1}) and not fs.usable(fs.calibrate(None))
    for key in got:
        assert not fs.usable({k: v for k, v in got.items() if k != key}), key
    for field, value in (("made", "tomorrow"), ("fee_maker_bps", False), ("fee_taker_bps", 0), ("size_usd", 1),
                         ("k", 0.5), ("live_fills", True), ("books_read", -1), ("starter", "maybe"),
                         ("half_spread_bps", {"BTC": float("nan")}), ("paper_limit", {"1": [2, 1]}),
                         ("live_limit", {"all": [0, False]}), ("real", []), ("live_vs_signal_bps", 0)):
        assert not fs.sound({**got, field: value}), field
    bad = measured()
    bad["real"]["stop"]["coin:BTC|short"]["n"] = 9
    assert not fs.sound(bad)


def test_damaged_shared_file_kept_and_replaced(tmp_path, capsys):
    for text in ('{"fee":', '{"books_read":1,"live_fills":1}', '{"real":{},"real":{}}'):
        (tmp_path / fs.FILE).write_text(text)
        assert fs.load(tmp_path)["starter"] and fs.read_costs(tmp_path / fs.FILE)["starter"]
        assert any(p.read_text() == text for p in tmp_path.glob("*.damaged-*.json"))
        assert "Invalid costs kept" in capsys.readouterr().out


def test_pin_never_falls_back_to_shared(tmp_path, monkeypatch):
    train = tmp_path / "logs" / "training"
    folder = train / "compass" / "first"
    monkeypatch.setenv(fs.ROUND_COSTS, str(folder))
    engine_round.freeze_costs(tmp_path, folder)
    (folder / "round.json").write_text("{}")
    (train / fs.FILE).write_text(json.dumps(measured()))
    assert fs.load(train)["starter"]
    for damaged in (False, True):
        if damaged:
            (folder / fs.FILE).write_text("{}")
        else:
            (folder / fs.FILE).unlink()
        for call in (lambda: fs.load(train), lambda: fs.load(folder), lambda: engine_round.freeze_costs(tmp_path, folder)):
            with pytest.raises(ValueError, match="pinned costs"):
                call()


def test_only_own_coin_and_side_can_lower_starter_costs():
    cal = measured()
    del cal["real"]["entry"]["coin:BTC|short|market"]
    for level in ("all:all", "group:other coins"):
        cal["real"]["entry"][level + "|long|market"] = {"bps": 1, "n": 10}
    mixed = fs.starter(cal)
    assert fs.sound(mixed) and mixed["starter"]
    assert fs.real_bps(mixed, "entry", "BTC", "long|market")[0] == 3
    assert fs.real_bps(mixed, "entry", "BTC", "short|market")[0] == 20
    assert fs.real_bps(mixed, "stop", "BTC", "short")[0] == 6
    assert fs.real_bps(mixed, "entry", "ALT", "long|market") == (20, "starter")
    assert paper_lab.selector_live_cost(mixed, "ALT", paper_lab.LONG) > 0
    assert fs.costs_of(mixed, "ALT", AT, 1, 0, 0, True)["net_sim_bps"] == fs.costs_of(fs.starter(), "ALT", AT, 1, 0, 0, True)["net_sim_bps"]
    one = fs.calibrate(None)
    one.update(made=cal["made"], books_read=1, live_fills=1, live_vs_signal_bps=1, fee_fills=1)
    assert fs.sound(fs.starter(one)) and fs.starter(one)["starter"]


def test_legacy_and_rotated_measurements_survive(tmp_path):
    old = measured()
    fs.save(old, tmp_path)
    for count in (50, 20):
        mixed = measured()
        mixed.update(books_read=count, spread_counts={"BTC": count}, half_spread_bps={"BTC": 0.1},
                     size_samples=20, made="2031-02-01 00:00")
        mixed["real"]["stop"].clear()
        fs.save(fs.starter(mixed), tmp_path)
        got = fs.load(tmp_path)
        assert got["half_spread_bps"] == old["half_spread_bps"] and got["real"] == old["real"]
    new = fs.calibrate(None)
    new.update(made="2032-03-01 00:00", books_read=20, spread_counts={"ALT": 20}, half_spread_bps={"ALT": 2.5})
    fs.save(fs.starter(new), tmp_path)
    got = fs.load(tmp_path)
    assert got["starter"] and got["half_spread_bps"] == {"BTC": 0.4, "ALT": 2.5}
    assert got["real"] == old["real"] and got["fee_maker_bps"] == old["fee_maker_bps"]
    legacy = {k: v for k, v in new.items() if k not in ("spread_counts", "size_samples", "maker_fills")}
    path = tmp_path / fs.FILE
    path.write_text(json.dumps(legacy))
    fs.save(fs.starter(), tmp_path)
    assert json.loads(path.read_text()) == legacy and fs.load(tmp_path)["half_spread_bps"] == {"ALT": 2.5}


def candles():
    return [dict(ts=(10_000_000 + i) * fs.M1, o=100., h=100.125, l=99.875, c=100., vol=0.) for i in range(1443)]


def native(cal, bars):
    import ctypes
    import numpy as np
    from engine.backtest import engine

    ts = np.array([b["ts"] for b in bars], np.int64)
    cols = np.array([[b.get(k, 0.) for b in bars] for k in ("o", "h", "l", "c", "vol", "bought")], np.float64)
    known = np.array([b.get("known_ms", b["ts"] + fs.M1) for b in bars], np.int64)
    job, alive = engine.job("BTC", ts, cols, 0, ([], [], []), cal, minute_known=known)
    ask = np.array([(ts[1441], 1, 0.02, fs.M1)], engine.MOMENT)
    told = np.zeros(1, engine.OUT)
    assert engine.library().engine_moments_v1(ctypes.byref(job), ask.ctypes.data, None, 0, told.ctypes.data, 1) == 0
    return engine.WHY[told["why"][0]], told["expected"][0]


def test_normal_minute_keeps_hourly_impact():
    from engine.backtest import engine

    bars, cal = candles(), fs.starter()
    bars[1440]["vol"] = 600.
    why, expected = native(cal, bars)
    assert why == "time"
    assert expected == 2 * (5 + 28.9 + 25)
    assert engine.signal_cost(cal, "BTC", bars[:1441], 1) == (expected, None)


def test_quiet_minute_uses_only_turnover_known_in_the_last_day():
    from engine.backtest import engine

    bars, cal = candles(), fs.starter()
    bars[0]["vol"] = bars[1441]["vol"] = 1e9  # outside the window, and after the decision
    bars[2].update(vol=1e9, known_ms=bars[1442]["ts"])  # reported too late
    bars[1439]["vol"] = 14400.  # 1,440,000 USD over the day, 1,000 per minute
    for volume in (0., None, float("nan"), float("inf")):
        bars[1440]["vol"] = volume
        why, expected = native(cal, bars)
        assert why == "time" and expected == 2 * (5 + 28.9 + 25)
        assert engine.signal_cost(cal, "BTC", bars[:1441], 1) == (expected, None)
        costs = fs.Costs(cal, "BTC", bars)
        assert costs.at(1440)["volume60"] == 1000.
        assert costs.trade(1440, 1, 0., 0.)["net_sim_bps"] == -expected
    assert fs.side_cost(cal, "BTC", 1_440_000., 1., 0., 25.) == (28.9, 53.9)


def test_no_volume_is_a_named_refusal_in_replay_training_and_demo(monkeypatch):
    import math
    import numpy as np
    import pyarrow as pa
    from engine.backtest import engine
    from engine.decisions import engine_policy
    from engine.learning import engine_model

    bars, cal = candles(), fs.starter()
    bars[0]["vol"] = bars[1441]["vol"] = 100.
    reason, expected = native(cal, bars)
    assert reason == engine.COUNTED[6] == fs.NO_VOLUME and math.isnan(expected)
    sim = fs.Costs(cal, "BTC", bars).trade(1440, 1, 0., 0.)
    assert sim["skip_reason"] == reason and all(math.isnan(sim[key]) for key in fs.COLUMNS)
    def moments(*args, **kwargs):
        return pa.table({"reason": [reason], "net_bps": [math.nan], "exit_ms": [0], "known_ms": [0]})
    scan = engine_model.scan_table(moments, None, np.array(["BTC"]), np.array([bars[1441]["ts"]]),
                                   prepared=(np.zeros((1, 1)), np.array([True]), np.array([False])))
    assert not scan["net"].size and scan["left_out"] == {reason: 1}
    cost, refusal = engine.signal_cost(cal, "BTC", bars[:1441], 1)
    assert cost is None and refusal == reason
    line = dict(strategy="example", settings_id="one", exit="time", level="proven", scope=dict(market="all markets", coins="all coins"))
    policy = dict(model_version="one", features=["test"], cutoff_ms=0, approved={"lines": [line]})
    monkeypatch.setattr(engine_policy, "scan_scores", lambda *args: np.zeros((2, 1)))
    row = engine_policy.decide({"policy": policy}, dict(symbol="BTC", decision_ms=1, market="test", busy30=False,
                               features=[1.], fires=[dict(line, side=1, expected_cost_bps=cost, cost_refusal=refusal)]))
    assert row["selected"] is None and row["skip_reason"] == reason


def test_measured_empty_hour_keeps_original_spread_and_refusal():
    bars, cal = candles(), measured()
    assert native(cal, bars)[0] == "nothing traded in the hour before"
    assert fs.Costs(cal, "BTC", bars).side(1440) == pytest.approx(.8 * .4)


def test_flat_day_with_known_turnover_still_prices_impact():
    bars, cal = candles(), fs.starter()
    for bar in bars:
        bar.update(h=100., l=100.)
    bars[1]["vol"] = 14400.
    why, expected = native(cal, bars)
    assert why == "time" and expected == pytest.approx(2 * (5 + 28.9 + 28.9))
    assert fs.Costs(cal, "BTC", bars).side(1440) == pytest.approx(2 * 28.9)
    bars[1]["vol"] = 0.
    assert native(cal, bars)[0] == fs.NO_VOLUME


def test_measured_costs_keep_the_old_hour_rule():
    bars, cal = candles(), measured()
    bars[1]["vol"] = 14400.
    assert native(cal, bars)[0] == "nothing traded in the hour before"
    bars[1439]["vol"] = 600.
    why, expected = native(cal, bars)
    assert why == "time" and fs.Costs(cal, "BTC", bars).at(1440)["volume60"] == 1000.
    assert expected == pytest.approx(2 * 5.2 + 2 * .8 * (.4 + 25 * (.0425 ** .5)))


def test_paired_exam_needs_every_used_coin_and_rejects_mixed():
    good = measured()
    assert fs.measured(good, {"BTC"}) and not fs.measured(good, {"BTC", "ALT"})
    mixed = fs.starter(good, ["ALT"])
    assert all(fs.counted(mixed)) and fs.usable(mixed) and not fs.measured(mixed, {"BTC"})
    assert not fs.measured(fs.starter({**good, "maker_fills": 0, "fee_maker_bps": fs.MAKER_BPS}))


def test_demo_snapshot_and_live_question_survive_shared_change(tmp_path, monkeypatch):
    train = tmp_path / "logs" / "training"
    folder = train / "compass" / "one"
    folder.mkdir(parents=True)
    (folder / fs.FILE).write_text(json.dumps(measured()))
    (folder / "report.json").write_text(json.dumps({"costs_said": fs.said(measured())}))
    monkeypatch.setattr(paper_lab, "ROOT", tmp_path)
    monkeypatch.setattr(paper_lab, "_CAL", {"at": 0, "cal": fs.starter()})
    account = dict(name="example", grid=None, positions=[], market="fut", strategy="example", lev=1, bar="1H",
                   money=100, realized=0, trades=0, wins=0, worst=0, blown=False, round_id="one", round_model_version="test")
    lab = dict(start_ms=1, markets=[{"coin": "BTC"}], accounts=[account], learn={})
    board = tmp_path / "logs" / "paper_lab" / "board.json"
    board.parent.mkdir()
    board.write_text(json.dumps(paper_lab.board(lab, {}, 2)))
    fs.save(measured(), train)
    assert account["costs_said"] == fs.assumed(tmp_path, "one", "example") == fs.ASSUMED
    assert engine_view._costs(train / fs.FILE)["starter"]
    paper_lab.real_cal(train)
    board.write_text(json.dumps(paper_lab.board(lab, {}, 3)))
    (train / fs.FILE).unlink()
    assert account["costs_said"] == fs.assumed(tmp_path, "one", "example") == ""
    assert "starter" not in engine_view._costs(train / fs.FILE)
    (folder / "report.json").write_text(json.dumps({"costs_said": fs.ASSUMED}))
    assert fs.assumed(tmp_path, "one", "example") == fs.ASSUMED
    assert engine_view._costs(folder / fs.FILE, compact=True, notice=fs.ASSUMED)["starter"]


def test_public_fee_schedule_and_complete_measured_prices(tmp_path):
    assert fs.PUBLIC_FEES_BPS == (5, 2)
    assert (paper_lab.FEE["fut"], paper_lab.MAKER_FEE) == (0.0005, 0.0002)
    cal = measured()
    assert fs.starter(cal) == cal and fs.sound(cal)
    fs.save(cal, tmp_path)
    assert fs.load(tmp_path) == cal
    for side in (-1, 1):
        for stop in (False, True):
            assert fs.costs_of(cal, "BTC", AT, side, 0, 0, stop) == fs.costs_of(fs.coin_costs(cal, "BTC"), "BTC", AT, side, 0, 0, stop)


def test_other_coins_tariff_cannot_discount_a_resting_order():
    for side in (-1, 1):
        for cal in (measured(), fs.coin_costs(measured(), "ALT")):
            assert fs.costs_of(cal, "ALT", AT, side, 0, 0) == fs.costs_of(fs.starter(), "ALT", AT, side, 0, 0)


def test_etf_notice_only_when_flow_rows_were_used():
    empty = {"first_days": {"etf_btc": None, "etf_trade": "2030-01-01"}}
    assert not engine_round.etf_warning(empty, empty)
    for feed in ("etf_btc", "etf_eth"):
        used = {"first_days": {feed: "2030-01-01"}}
        assert "corrections" in engine_round.etf_warning(used, empty)[0]
        assert "corrections" in engine_round.etf_warning(empty, used)[0]
