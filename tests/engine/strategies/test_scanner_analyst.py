import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scanner_analyst import ScannerAnalyst, AccelConfig, accel_signal, walk_forward, simulate
from analyst import NO_TRADE, LONG, SHORT

def bars(closes, vols, t0=0):
    out, prev = [], closes[0]
    for i, (c, v) in enumerate(zip(closes, vols)):
        out.append({"ts": t0 + i * 60000, "o": prev, "h": max(prev, c) + 1, "l": min(prev, c) - 1, "c": c, "vol": v, "confirm": "1"})
        prev = c
    return out

def flat_then_accel(sign=1, n=70):
    closes = [1000.0] * n + [1000 + sign * x for x in (1, 2, 3)] + [1000 + sign * x for x in (5, 9, 15)]
    vols = [10] * n + [10, 11, 12] + [25, 30, 40]
    return bars(closes, vols)

def cand(inst, c1m, approved=True, cost=4.0, c5m=None, rs=None, reasons=None):
    return {"inst_id": inst, "snapshot": {"ts": 1, "candles": c1m}, "candles_5m": c5m or [], "rs_vs_btc": rs,
            "filter": {"approved": approved, "est_cost_bps": cost, "reasons": reasons or []}}

class T(unittest.TestCase):
    def test_accel_long_and_short(self):
        self.assertEqual(accel_signal(flat_then_accel(1), [], None, AccelConfig())["action"], LONG)
        self.assertEqual(accel_signal(flat_then_accel(-1), [], None, AccelConfig())["action"], SHORT)
    def test_accel_needs_volume(self):
        c = flat_then_accel(1)
        for b in c[-3:]: b["vol"] = 10
        r = accel_signal(c, [], None, AccelConfig())
        self.assertEqual(r["action"], NO_TRADE); self.assertIn("volume", r["reason"])
    def test_5m_disagreement_blocks(self):
        c5 = [{"ts": 0, "o": 1010, "h": 1011, "l": 999, "c": 1000, "vol": 1, "confirm": "1"}]
        self.assertEqual(accel_signal(flat_then_accel(1), c5, None, AccelConfig())["action"], NO_TRADE)
    def test_rank_orders_and_filters(self):
        sa = ScannerAnalyst()
        res = sa.rank([cand("A", flat_then_accel(1), cost=2.0, rs=0.01),
                       cand("B", flat_then_accel(1), cost=8.0, rs=0.01),
                       cand("C", flat_then_accel(1), approved=False, reasons=["EXCESSIVE_SPREAD: 30 bps"])])
        names = [r["inst_id"] for r in res["qualified"]]
        self.assertEqual(names[0], "A"); self.assertNotIn("C", names)
        c_rows = [r for r in res["rejected"] if r["inst_id"] == "C"]
        self.assertTrue(all("EXCESSIVE_SPREAD" in r["reason"] for r in c_rows))
    def test_costs_can_kill_signal(self):
        res = ScannerAnalyst().rank([cand("A", flat_then_accel(1), cost=40.0)])
        self.assertEqual(res["decision"], NO_TRADE)
        self.assertTrue(any("cost" in r["reason"] for r in res["rejected"] if r["strategy"] == "accel"))
    def test_missing_cost_rejects(self):
        res = ScannerAnalyst().rank([cand("A", flat_then_accel(1), cost=None)])
        self.assertEqual(res["decision"], NO_TRADE)
    def test_no_trade_when_flat(self):
        c = bars([1000.0] * 80, [10] * 80)
        self.assertEqual(ScannerAnalyst().rank([cand("A", c)])["decision"], NO_TRADE)
    def test_walk_forward_reports_holdout_separately(self):
        import random; random.seed(1)
        cl, p = [], 1000.0
        for _ in range(600): p *= 1 + random.gauss(0, 0.001); cl.append(p)
        wf = walk_forward(bars(cl, [10 + random.random() * 20 for _ in cl]), cost_bps=6.0)
        for s in ("breakout", "accel"):
            self.assertIn("holdout", wf[s]); self.assertIn("params", wf[s])
    def test_simulate_applies_costs(self):
        c = flat_then_accel(1, n=100) + bars([1015 + i for i in range(20)], [40] * 20, t0=106 * 60000)
        r = simulate("accel", c, 0, len(c), {}, cost_bps=10.0)
        for t in r["list"]: self.assertAlmostEqual(t["net_bps"], t["gross_bps"] - 10.0, places=2)

class BinanceVolume(unittest.TestCase):
    """On Live accel reads Binance's 1-minute volume (in the snapshot as binance_vol_1m), as the replay does."""

    def test_an_okx_row_without_volume_still_gives_accel_its_binance_volume(self):
        from scanner_analyst import accel_candles
        okx = flat_then_accel(1)
        binance = {b["ts"]: b["vol"] for b in okx}                     # Binance's volume, minute by minute
        for b in okx:
            b["vol"] = 0.0                                             # OKX's row has no volume
        self.assertEqual(accel_signal(okx, [], None, AccelConfig())["reason"], "zero volume baseline")   # as before
        self.assertEqual(accel_signal(accel_candles(okx, {"binance_vol_1m": binance}), [], None, AccelConfig())["action"], LONG)
        del binance[okx[-30]["ts"]]                                    # one baseline minute Binance has no volume for
        r = accel_signal(accel_candles(okx, {"binance_vol_1m": binance}), [], None, AccelConfig())
        self.assertEqual((r["action"], r["reason"]), (NO_TRADE, "no volume baseline"))
        self.assertIs(accel_candles(okx, {}), okx)                     # the paper lab: its own candles' volume
        r = accel_signal(accel_candles(okx, {"binance_vol_1m": {}}), [], None, AccelConfig())   # Binance lists it not
        self.assertEqual(r["reason"], "no volume baseline")


if __name__ == "__main__": unittest.main()

class FakeScanFilter:
    def __init__(self, ok): self.ok = ok; self.calls = []
    def check_candidate(self, snap, side, size, ref, fee):
        self.calls.append((snap["inst_id"], side, size, ref))
        class R:
            def __init__(s, ok): s.ok = ok
            def to_dict(s):
                return {"approved": s.ok, "reasons": [] if s.ok else ["COSTS_TOO_HIGH: round trip 40bps > 25bps"],
                        "metrics": {"round_trip_cost_bps": 3.0 if s.ok else 40.0, "fee_bps": 2.0}}
        return R(self.ok)

class FakeLogger:
    def __init__(self): self.cands, self.done = [], []
    def candidate(self, *a, **k): self.cands.append((a, k))
    def scan_done(self, *a, **k): self.done.append((a, k))

class ScanPass(unittest.TestCase):
    def test_scan_pass_checks_side_and_logs(self):
        snap = {"inst_id": "A", "ts": 1, "candles": flat_then_accel(1), "candles_5m": [], "scan_id": "s1",
                "features": {"rs_vs_btc_15m": 0.01}}
        f, lg = FakeScanFilter(True), FakeLogger()
        res = ScannerAnalyst().scan_pass([snap], f, lambda s: 5, 0.0005, lg)
        self.assertTrue(any(c[1] == LONG for c in f.calls))
        self.assertEqual(res["qualified"][0]["inst_id"], "A")
        self.assertEqual(len(lg.cands), 2); self.assertEqual(lg.done[0][0][0], "s1")
    def test_scan_pass_filter_reject_codes(self):
        snap = {"inst_id": "A", "ts": 1, "candles": flat_then_accel(1), "candles_5m": []}
        lg = FakeLogger()
        res = ScannerAnalyst().scan_pass([snap], FakeScanFilter(False), lambda s: 5, None, lg)
        self.assertEqual(res["decision"], NO_TRADE)
        self.assertTrue(any(k.get("reject_codes") == ["COSTS_TOO_HIGH"] for a, k in lg.cands))

class SizeLadder(unittest.TestCase):
    def test_min_order_above_cap_rejected_with_reason(self):
        snap = {"inst_id": "A", "ts": 1, "candles": flat_then_accel(1), "candles_5m": []}
        lg, f = FakeLogger(), FakeScanFilter(True)
        res = ScannerAnalyst().scan_pass([snap], f, lambda s: (0, "MIN_ORDER_ABOVE_CAP: 1 contract = 36.46 USDC > 30% of 100 USDC"), None, lg)
        self.assertEqual(res["decision"], NO_TRADE); self.assertEqual(f.calls, [])
        self.assertTrue(any(k.get("reject_codes") == ["MIN_ORDER_ABOVE_CAP"] for a, k in lg.cands))
    def test_tuple_size_passed_through(self):
        snap = {"inst_id": "A", "ts": 1, "candles": flat_then_accel(1), "candles_5m": []}
        f = FakeScanFilter(True)
        ScannerAnalyst().scan_pass([snap], f, lambda s: (1, "cap 20%"), None, FakeLogger())
        self.assertTrue(all(c[2] == 1 for c in f.calls))


def test_a_rejected_candidate_is_logged_with_what_is_needed_to_replay_it():
    class TwoReasons(FakeScanFilter):
        def check_candidate(self, snap, side, size, ref, fee):
            class R:
                def to_dict(s):
                    return {"approved": False,
                            "reasons": ["OVEREXTENDED: fill 1.40 ATR past entry ref > 1 ATR", "COSTS_TOO_HIGH: 30bps"],
                            "metrics": {"round_trip_cost_bps": 30.0, "est_entry_px": 1016.2, "atr_1m": 0.9,
                                        "extension_atr": 1.4}}
            return R()
    c1 = flat_then_accel(1)
    snap = {"inst_id": "A", "ts": 1, "candles": c1, "candles_5m": [], "book_ts": 1234}
    lg = FakeLogger()
    ScannerAnalyst().scan_pass([snap], TwoReasons(False), lambda s: 5, None, lg)
    k = next(k for a, k in lg.cands if a[3] == LONG)
    assert k["signal_id"] and k["candle_ts"] == c1[-1]["ts"] and k["close"] == c1[-1]["c"]
    assert (k["atr_1m"], k["extension_atr"], k["book_ts"], k["est_entry_px"]) == (0.9, 1.4, 1234, 1016.2)
    assert k["reasons"] == ["OVEREXTENDED: fill 1.40 ATR past entry ref > 1 ATR", "COSTS_TOO_HIGH: 30bps"]
    assert k["reject_codes"] == ["OVEREXTENDED", "COSTS_TOO_HIGH"]
