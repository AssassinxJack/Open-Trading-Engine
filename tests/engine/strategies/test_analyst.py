import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyst import Analyst, AnalystConfig, LONG, SHORT, NO_TRADE

def candles(last_c, last_h, last_l, last_vol, n=15, base=100_000.0, vol=10.0):
    rows = []
    for i in range(n):
        rows.append([str(i * 60000), base, base + 100, base - 100, base, vol, 0, 0, "1"])
    rows.append([str(n * 60000), base, last_h, last_l, last_c, last_vol, 0, 0, "1"])
    rows.append([str((n + 1) * 60000), base, base, base, 99_000, 99, 0, 0, "0"])  # unconfirmed, ignored
    return list(reversed(rows))  # OKX returns newest first

def snap(rows): return {"inst_id": "BTC-USDT-SWAP", "ts": 1, "mark_px": 100_000, "candles": rows}

class T(unittest.TestCase):
    def test_long_breakout(self):
        p = Analyst().evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
        self.assertEqual(p.action, LONG); self.assertGreaterEqual(p.score, 0.6)
    def test_short_breakout(self):
        p = Analyst().evaluate(snap(candles(99_750, 100_000, 99_740, 30)))
        self.assertEqual(p.action, SHORT); self.assertGreaterEqual(p.score, 0.6)
    def test_weak_breakout_below_threshold(self):
        p = Analyst().evaluate(snap(candles(100_160, 100_200, 100_000, 10)))
        self.assertEqual(p.action, NO_TRADE); self.assertIn("<", p.reason)
    def test_inside_range(self):
        self.assertEqual(Analyst().evaluate(snap(candles(100_050, 100_080, 99_950, 30))).action, NO_TRADE)
    def test_reproducible_id(self):
        a = Analyst().evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
        b = Analyst().evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
        self.assertEqual((a.signal_id, a.score), (b.signal_id, b.score))
    def test_too_few_candles(self):
        self.assertEqual(Analyst().evaluate(snap([])).action, NO_TRADE)
    def test_sentiment_missing_skips(self):
        cfg = AnalystConfig(sentiment_enabled=True)
        for resp in (None, "", "not json", '{"sentiment": 5}', '{"x":1}'):
            p = Analyst(cfg, lambda i, c, r=resp: r).evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
            self.assertEqual(p.action, NO_TRADE, resp); self.assertIn("skipped", p.reason)
    def test_sentiment_exception_skips(self):
        def boom(i, c): raise TimeoutError()
        p = Analyst(AnalystConfig(sentiment_enabled=True), boom).evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
        self.assertEqual(p.action, NO_TRADE)
    def test_sentiment_valid_adjusts_score_only(self):
        p = Analyst(AnalystConfig(sentiment_enabled=True), lambda i, c: '{"sentiment": 1, "rationale": "ok"}') \
            .evaluate(snap(candles(100_250, 100_260, 100_000, 30)))
        self.assertEqual(p.action, LONG); self.assertGreater(p.score, p.components["technical_score"])
        self.assertNotIn("size", p.to_dict())

if __name__ == "__main__": unittest.main()
