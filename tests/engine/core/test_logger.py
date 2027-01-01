import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from logger import DeskLogger


def test_redaction_pnl_drawdown_and_bill_dedupe(tmp_path):
    L = DeskLogger(tmp_path, secrets=["SUPERSECRETKEY123", "my-passphrase"], echo=False)
    L.log("EXECUTOR", "http", headers={"OK-ACCESS-KEY": "abc", "OK-ACCESS-SIGN": "zz", "x-simulated-trading": "1"},
          note="leaked SUPERSECRETKEY123 and my-passphrase")
    L.filter_result({"snapshot_id": "s1", "approved": False, "reasons": ["spread_too_wide: 14bps"]})
    L.fill({"inst_id": "BTC-USDT-SWAP", "ord_id": "o1", "state": "partially_filled", "acc_fill_sz": 3})
    L.stop_change("amend_failed", "a1", 84000, 85000, "trail", confirmed=False, kept_px=84000)
    bills = [{"billId": "b1", "type": "8", "balChg": "-0.2", "ccy": "USDT"},
             {"billId": "b2", "type": "2", "fee": "-0.5", "ordId": "o1"}]
    assert L.ingest_bills(bills) == 2
    assert L.ingest_bills(bills) == 0                      # duplicate poll ignored
    L.position_closed("BTC-USDT-SWAP", 10.0)
    L.equity(1000); L.equity(950)
    txt = (tmp_path / "decisions.jsonl").read_text()
    assert "SUPERSECRETKEY123" not in txt and "my-passphrase" not in txt and '"abc"' not in txt
    assert '"x-simulated-trading": "1"' in txt              # demo header stays visible
    r = L.recap()
    assert r["net_pnl"] == round(10 - 0.5 - 0.2, 8)
    assert abs(r["max_drawdown"] - 0.05) < 1e-9
    assert r["rejection_reasons"] == {"spread_too_wide": 1}
    assert r["counts"]["EXECUTOR.partial_fill"] == 1 and r["counts"]["RISK.stop_amend_failed"] == 1
    L.close()
    L2 = DeskLogger(tmp_path, echo=False)                  # restart: bills still deduped
    assert L2.ingest_bills(bills) == 0
    L2.close()


def test_the_sqlite_copy_commits_in_batches_and_the_recap_can_count_one_run(tmp_path):
    """The SQLite copy commits every 50 lines or 5 s, at "stopped" and at close; the log file has every line at
    once. The recap from a time counts only what came after it."""
    import sqlite3
    from contextlib import closing
    L = DeskLogger(tmp_path, echo=False)

    def seen():
        with closing(sqlite3.connect(str(tmp_path / "desk.sqlite"))) as db:
            return db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    for _ in range(49):
        L.log("SCOUT", "snapshot")
    assert seen() == 0 and len((tmp_path / "decisions.jsonl").read_text().splitlines()) == 49
    L.log("SCOUT", "snapshot")
    assert seen() == 50                                      # 50 lines
    L.log("SCOUT", "snapshot")
    L._flushed -= 6
    L.log("SCOUT", "snapshot")
    assert seen() == 52                                      # or 5 s since the last commit
    L.db.execute("INSERT INTO events VALUES (1000, 'ANALYST', 'signal', NULL, '{}')")   # a run of long ago
    L.log("RUNNER", "stopped", recap=L.recap(2000))
    assert seen() == 54                                      # "stopped" commits at once
    assert L.recap(2000)["counts"] == {"SCOUT.snapshot": 52, "RUNNER.stopped": 1} and L.recap()["counts"]["ANALYST.signal"] == 1
    L.log("SCOUT", "snapshot")
    L.close()
    assert seen() == 55
