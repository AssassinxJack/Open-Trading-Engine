"""Filter tests, built on Scout's real MarketSnapshot/InstrumentSpec/Candle classes."""
import dataclasses, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from scout import Candle, InstrumentSpec, MarketSnapshot
from filter import Filter

NOW = 1_763_390_000_000

def spec(**kw):
    d = dict(inst_id="BTC-USDT-SWAP", inst_type="SWAP", ct_type="linear", ct_val=0.01, ct_mult=1.0,
             ct_val_ccy="BTC", settle_ccy="USDT", lot_sz=0.01, min_sz=0.01, tick_sz=0.1, state="live")
    d.update(kw); return InstrumentSpec(**d)

def snap(**kw):
    candles = [Candle(NOW - (39 - i) * 60_000, 90000, 90050, 89950, 90010, 9e6, i < 39) for i in range(40)]
    s = MarketSnapshot("s1", "BTC-USDT-SWAP", NOW - 500, spec(), True, 90000.0, 90000.5, NOW - 400,
                       89999.9, 90000.1, 50.0, 40.0, NOW - 300,
                       bids=[[89999.9, 50, 0, 3], [89990, 200, 0, 5]], asks=[[90000.1, 40, 0, 2], [90010, 200, 0, 4]],
                       vol_24h_ccy=4.5e9, ticker_ts=NOW - 400, candles=candles)
    return dataclasses.replace(s, **kw)

F = lambda **c: Filter(c, clock=lambda: NOW)

@pytest.mark.parametrize("as_dict", [False, True])
def test_good_snapshot_passes_object_and_dict(as_dict):
    s = snap(); r = F().check(s.to_dict() if as_dict else s)
    assert r.approved, r.reasons
    assert r.metrics["spread_bps"] == pytest.approx(0.0222, abs=1e-3)

@pytest.mark.parametrize("kw,code", [
    (dict(mark_ts=NOW - 60_000), "STALE_DATA"),
    (dict(taken_at_ms=NOW - 60_000), "STALE_DATA"),
    (dict(book_ts=None), "DATA_MISSING"),
    (dict(ticker_ts=None), "DATA_MISSING"),
    (dict(mark_px=None), "DATA_MISSING"),
    (dict(ask_px=None), "DATA_MISSING"),
    (dict(bid_px=89900.0), "EXCESSIVE_SPREAD"),
    (dict(bid_px=90001.0), "CROSSED_BOOK"),
    (dict(vol_24h_ccy=1e6), "INSUFFICIENT_LIQUIDITY"),
    (dict(vol_24h_ccy=None), "DATA_MISSING"),
    (dict(bids=[[89999.9, 0.5]]), "INSUFFICIENT_LIQUIDITY"),
    (dict(bid_sz=0.001), "INSUFFICIENT_LIQUIDITY"),
    (dict(asks=[]), "DATA_MISSING"),
    (dict(instrument=None), "INSTRUMENT_MISSING"),
    (dict(instrument_validated=False), "INSTRUMENT_NOT_VALIDATED"),
    (dict(instrument=spec(state="suspend")), "INSTRUMENT_UNAVAILABLE"),
    (dict(instrument=spec(exp_time=str(NOW - 1))), "INSTRUMENT_EXPIRED"),
    (dict(instrument=spec(inst_id="BTC-USD-SWAP")), "INSTRUMENT_MISMATCH"),
    (dict(candles=[]), "INSUFFICIENT_CANDLES"),
    (dict(errors=["timeout /market/books"]), "SCOUT_ERROR"),
    (dict(mark_px=91000.0), "MARK_DIVERGENCE"),
    (dict(taken_at_ms=NOW + 60_000), "CLOCK_SKEW"),
])
def test_rejections(kw, code):
    r = F().check(snap(**kw))
    assert not r.approved and any(x.startswith(code) for x in r.reasons), r.reasons

def test_stale_and_bad_candles():
    s = snap(); s.candles = [dataclasses.replace(c, ts=c.ts - 3_600_000) for c in s.candles]
    assert any(x.startswith("STALE_CANDLES") for x in F().check(s).reasons)
    s = snap(); s.candles[5] = dataclasses.replace(s.candles[5], h=1.0)
    assert any(x.startswith("CANDLE_INVALID") for x in F().check(s).reasons)

def test_thresholds_are_configurable():
    assert not F(max_spread_bps=0.01).check(snap()).approved
    assert F(min_24h_volume_usd=1).check(snap(vol_24h_ccy=1e6)).approved

def test_inverse_depth_uses_usd_face_value():
    r = F().check(snap(instrument=spec(ct_type="inverse", ct_val=100, ct_val_ccy="USD")))
    assert r.approved, r.reasons
    assert r.metrics["bid_depth_usd"] == 25000.0   # (50 + 200) contracts x $100

def test_linear_depth():
    r = F().check(snap())
    assert r.metrics["ask_depth_usd"] == pytest.approx(40 * 0.01 * 90000.1 + 200 * 0.01 * 90010)

class FakeLogger:
    def __init__(self): self.rows = []
    def filter_result(self, d): self.rows.append(d)

def test_handoff_routes_to_analyst_and_logger():
    calls, lg, f = [], FakeLogger(), F()
    f.run(snap(), lambda s, r: calls.append(s["snapshot_id"]), lg)
    f.run(snap(mark_px=None), lambda s, r: calls.append(s["snapshot_id"]), lg)
    assert calls == ["s1"]
    assert [r["approved"] for r in lg.rows] == [True, False] and lg.rows[1]["reasons"]

def test_works_with_real_logger(tmp_path):
    import logger as L
    cls = next(v for v in vars(L).values() if isinstance(v, type) and hasattr(v, "filter_result"))
    import inspect
    params = inspect.signature(cls).parameters
    kw = {k: str(tmp_path) for k in params if "dir" in k or "path" in k}
    lg = cls(**kw) if kw else cls(str(tmp_path))
    F().run(snap(bid_px=89900.0), lambda s, r: None, lg)
