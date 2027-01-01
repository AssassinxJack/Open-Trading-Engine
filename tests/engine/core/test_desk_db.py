"""The one database. It is made and upgraded without losing a row, a write never raises (a locked or broken file
is logged and the caller goes on), the background writer never waits, the migration loads today's files once and
again changes nothing, and the check finds a difference between the database and the files."""
import json
import sqlite3
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tools")]
import checks  # noqa: E402
import desk_db as db  # noqa: E402

T0 = 1_795_000_000_000


def files(root: Path) -> None:
    lab, live, train = root / "logs" / "paper_lab", root / "logs" / "live", root / "logs" / "training"
    for d in (lab, live, train, root / "data" / "experience", root / "models"):
        d.mkdir(parents=True, exist_ok=True)
    (lab / "trades.jsonl").write_text(json.dumps({"account": "breakout fut 10x", "inst": "BTC-FUT", "opened_ms": T0,
                                                  "closed_ms": T0 + 60_000, "net": 2.5, "notional": 100.0}) + "\n", encoding="utf-8")
    (lab / "lab.json").write_text(json.dumps({"accounts": [{"name": "accel fut 10x", "positions": [
        {"inst": "ETH-FUT", "opened_ms": T0, "notional": 100.0}]}]}), encoding="utf-8")
    (lab / "signal_rows.jsonl").write_text(json.dumps({"ref": "1", "inst_id": "BTC-FUT", "strategy": "breakout"}) + "\n",
                                           encoding="utf-8")
    (live / "closed_trades.json").write_text(json.dumps({"rows": [
        {"inst_id": "SOL-X", "direction": "short", "open_ms": T0, "close_ms": T0 + 5, "net": -1.25, "by_bot": True,
         "fully_closed": True},
        {"inst_id": "SOL-X", "open_ms": T0, "net": 9.0, "by_bot": False, "fully_closed": True}],          # by hand: out
        "unrealized": [{"inst_id": "XRP-X", "upl": 0.4}]}), encoding="utf-8")
    (live / "decisions.jsonl").write_text(json.dumps({"event": "signal_row", "ref": "s1", "inst_id": "SOL-X",
                                                      "strategy": "accel"}) + "\n"
                                          + json.dumps({"event": "signal", "ref": "s1"}) + "\n", encoding="utf-8")
    (root / "data" / "experience" / "trades.jsonl").write_text(json.dumps({"id": "live:SOL-X:1:2", "source": "live", "coin": "SOL", "order": "market", "side": "short", "inst": "SOL-X", "opened_ms": 1, "closed_ms": 2, "decision_ms": 1, "net": -1.25}) + "\n",
                                                                encoding="utf-8")
    (train / "rounds.jsonl").write_text(json.dumps({"started": "2026-11-30 15:05", "reason": "week", "outcome": "kept"}) + "\n",
                                        encoding="utf-8")
    (train / "ledger.json").write_text(json.dumps({"rows": [{"id": "model:one", "state": "idea"}]}), encoding="utf-8")
    (root / "models" / "register.json").write_text(json.dumps({"models": [{"name": "lightgbm_all_auto_bodem.txt"}]}),
                                                   encoding="utf-8")


def test_the_migration_loads_every_table_once_and_the_check_matches(tmp_path):
    files(tmp_path)
    got = db.migrate(tmp_path)
    assert got == {"trades": 4, "signal_rows": 2, "experience": 1, "round_results": 1, "ledger_rows": 1, "model_register": 1}
    assert db.migrate(tmp_path) == got and len(db.read(tmp_path, "trades")) == 4           # again: nothing doubles
    con = sqlite3.connect(str(db.path(tmp_path)))
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert con.execute("SELECT status FROM trades WHERE id LIKE 'live:%'").fetchall() == [("closed",)]
    con.close()
    paper = db.read(tmp_path, "trades", "source = ? AND status = ?", ("paper", "closed"))
    assert paper[0]["net_bps"] == 250.0 and paper[0]["id"] == f"paper:breakout fut 10x:BTC-FUT:{T0}:{T0 + 60_000}"
    assert db.check(tmp_path)["same"]
    ok, line = checks.c23(tmp_path, 0, None)
    assert ok and line == "storage comparison: every table matches the current files"
    with open(tmp_path / "logs" / "paper_lab" / "trades.jsonl", "a", encoding="utf-8") as fh:   # a file row the db lacks
        fh.write(json.dumps({"account": "x", "inst": "Y", "opened_ms": 1, "closed_ms": 2, "net": 1.0}) + "\n")
    assert db.main(["--root", str(tmp_path), "--check"]) == 0
    assert not json.loads((tmp_path / "logs" / "training" / "desk_db_check.json").read_text(encoding="utf-8"))["same"]
    assert db.check(tmp_path)["tables"]["trades"]["missing"] == 1
    ok, line = checks.c23(tmp_path, 0, None)
    assert ok and "1 missing rows restored" in line
    assert db.check(tmp_path)["same"]


def test_current_demo_rows_match_settled_net_and_keep_database_history(tmp_path):
    files(tmp_path)
    lab = tmp_path / "logs" / "paper_lab"
    ordinary = {**next(db._lines(lab / "trades.jsonl")), "net_after_funding": 2.2}
    experimental = {**ordinary, "account": "demo experiment", "net": 1.75, "net_after_funding": 1.65}
    (lab / "trades.jsonl").write_text(json.dumps(ordinary) + "\n", encoding="utf-8")
    (lab / "experiment_trades.jsonl").write_text(json.dumps(experimental) + "\n", encoding="utf-8")
    db.migrate(tmp_path)
    closed = db.paper_trade_row(ordinary)
    assert closed["net"] == 2.2
    db.write(tmp_path, "trades", [{**closed, "net": 2.5}])  # an older migration kept both amounts
    stale = {"id": "model:archived", "state": "kept"}
    db.write(tmp_path, "ledger_rows", [stale])
    got = db.check(tmp_path)
    assert got["same"] and got["tables"]["trades"]["files"]["n"] == 3
    assert got["tables"]["ledger_rows"]["retained"] == 1
    current = db.from_files(tmp_path)["ledger_rows"]
    assert db.rows_or_file(tmp_path, "ledger_rows", current) == current

    # Equal row counts and a newer row alone never hide a missing current ID or replace a conflicting amount.
    missing = {"id": "model:current", "state": "new"}
    assert db.rows_or_file(tmp_path, "ledger_rows", [*current, missing]) == [*current, missing]
    conflicting = {**closed, "net_after_funding": 1.2}
    db.write(tmp_path, "trades", [conflicting])
    got = db.check(tmp_path, catch_up=True)
    assert not got["same"] and got["tables"]["trades"]["different"] == 1
    assert db.read(tmp_path, "trades", "id = ?", (closed["id"],)) == [conflicting]
    assert stale in db.read(tmp_path, "ledger_rows")
    ok, line = checks.c23(tmp_path, 0, None)
    assert not ok and line.startswith("storage comparison: trades: 0 file-only rows, 1 shared rows differ")
    assert "database-only rows retained (ledger_rows: 1)" in line


def test_catch_up_never_overwrites_a_concurrent_insert(tmp_path, monkeypatch):
    files(tmp_path)
    db.migrate(tmp_path)
    register = tmp_path / "models" / "register.json"
    register.write_text('{"models":[{"name":"new.txt","made":1}]}', encoding="utf-8")
    write = db.write

    def newer_write(root, table, rows, **kwargs):
        write(root, table, [{"name": "new.txt", "made": 2}])
        return write(root, table, rows, **kwargs)

    monkeypatch.setattr(db, "write", newer_write)
    got = db.check(tmp_path, catch_up=True)["tables"]["model_register"]
    assert got["missing"] == 0 and got["different"] == 1
    assert db.read(tmp_path, "model_register", "name = ?", ("new.txt",)) == [{"name": "new.txt", "made": 2}]


def test_a_failing_write_never_raises_and_the_writer_never_waits(tmp_path):
    said = []
    assert db.write(tmp_path, "trades", [{"id": "a", "net": 1.0}], said.append) == 1   # the file and its table are made
    con = sqlite3.connect(str(db.path(tmp_path)))
    con.execute("BEGIN EXCLUSIVE")                                                         # another writer holds it
    db.TIMEOUT_S, old = 0.05, db.TIMEOUT_S
    try:
        assert db.write(tmp_path, "trades", [{"id": "b"}], said.append) is None and "not written" in said[-1]
        w = db.Writer(tmp_path, said.append)
        w.put("trades", [{"id": "c"}])                                                     # returns at once
    finally:
        con.rollback()
        con.close()
        db.TIMEOUT_S = old
    w.flush()
    assert db.write(tmp_path, "nothing", [{"id": "x"}], said.append) is None              # a wrong table: said, no raise
    assert {r["id"] for r in db.read(tmp_path, "trades")} >= {"a"}
    assert db.write(tmp_path, "trades", [], drop=("id = ?", ("a",))) == 0 and db.read(tmp_path, "trades", "id = 'a'") == []
    assert db.read(tmp_path / "missing", "trades") == []
    assert db.main(["--root", str(tmp_path), "--upgrade"]) == 0


def test_the_writers_fill_the_database_beside_their_files(tmp_path, monkeypatch):
    """Part b: the experience store, the ledger, a paper signal row and Live's writer (through the bot's own
    helper, only in the bot's own folder layout) all land in data/desk.db; the files are written as before."""
    import types
    import bot
    import experience
    import ledger
    import okx_listings
    import paper_lab
    monkeypatch.setattr(okx_listings, "for_signal", lambda *_: {})
    files(tmp_path)
    experience.write(tmp_path)
    assert {r["id"] for r in db.read(tmp_path, "experience")} == {t["id"] for t in db._lines(
        tmp_path / "data" / "experience" / "trades.jsonl")}
    ledger.write(tmp_path)
    rows = json.loads((tmp_path / "logs" / "training" / "ledger.json").read_text(encoding="utf-8"))["rows"]
    assert {r["id"] for r in db.read(tmp_path, "ledger_rows")} >= {r["id"] for r in rows}
    w = db.Writer(tmp_path)
    line = paper_lab.keep_row("9", "BTC-FUT", "breakout", {"action": "LONG", "score": 1.0}, [], None, None,
                              path=tmp_path / "rows.jsonl", db=w)
    w.flush()
    assert line and db.read(tmp_path, "signal_rows", "source = 'paper' AND ref = '9'")
    said = []
    live = types.SimpleNamespace(logger=types.SimpleNamespace(dir=tmp_path / "logs" / "live",
                                                              log=lambda *a, **k: said.append(k)))
    bot.Desk._db_put(live, "trades", [{"id": "live:X:1:2", "source": "live", "status": "closed", "net": 1.0}])
    live._db.flush()
    assert db.read(tmp_path, "trades", "id = 'live:X:1:2'")
    stand_in = types.SimpleNamespace(logger=types.SimpleNamespace(dir=tmp_path / "elsewhere", log=print))
    bot.Desk._db_put(stand_in, "trades", [{"id": "nope"}])
    assert stand_in._db is False and not db.read(tmp_path, "trades", "id = 'nope'")


def test_the_page_merges_round_history_and_setup_makes_the_database(tmp_path):
    """The training page merges both sources, and Setup loads and reports the current schema."""
    import setup_check
    import training_page as tp
    files(tmp_path)
    assert db.meta(tmp_path) == {}
    file_rows = [{"started_s": 1, "reason": "week", "outcome": "kept"}, {"started_s": 2, "reason": "code", "outcome": "winner", "finish_id": "two"}]
    (tmp_path / "logs" / "training" / "rounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in file_rows),
                                                                 encoding="utf-8")
    db.write(tmp_path, "round_results", [db.round_row(file_rows[0])])                     # the database missed one
    assert [r["verdict"] for r in tp.rounds(tmp_path)["rounds"]] == ["winner", "kept"]    # so the file's rows
    db.migrate(tmp_path)
    assert db.meta(tmp_path)["migrated"] and db.meta(tmp_path)["version"] == str(db.VERSION)
    db.write(tmp_path, "round_results", [{**db.round_row(file_rows[1]), "outcome": "from the database"}])
    assert [r["verdict"] for r in tp.rounds(tmp_path)["rounds"]] == ["from the database", "kept"]
    lines = setup_check.ready(tmp_path, run=lambda *a, **k: type("R", (), {"returncode": 0})(), startup=tmp_path)
    assert any(line.strip().startswith(rf"Database (data\desk.db):        OK, version {db.VERSION}") for line in lines)


def test_a_locked_or_slow_database_never_slows_the_bots_call(tmp_path):
    """The Live and Demo loop hands rows to the writer's queue and goes on: with the database locked
    by another writer, a put returns within a few ms, and a full queue drops the row instead of waiting."""
    import time
    db.upgrade(tmp_path)
    con = sqlite3.connect(str(db.path(tmp_path)))
    con.execute("BEGIN EXCLUSIVE")
    try:
        w = db.Writer(tmp_path, log=lambda s: None, size=2)
        took = []
        for k in range(50):                                                                  # far more than the queue holds
            t0 = time.perf_counter()
            w.put("trades", [{"id": f"x{k}"}])
            took.append(time.perf_counter() - t0)
        assert max(took) < 0.005                                                             # a few ms at most, each
    finally:
        con.rollback()
        con.close()
    w.flush(timeout=10)


def test_migration_reads_experimental_closes_from_the_compass_journal(tmp_path):
    from engine.demo.compass_journal import save_batch

    files(tmp_path)
    lab = tmp_path / "logs" / "paper_lab"
    trade = {"account": "experiment", "opened_ms": T0, "closed_ms": T0 + 1,
             "inst": "ETH-USDT-SWAP", "net": 1.0, "ref": "close-one", "round_decision_id": "one"}
    save_batch(lab, {}, [trade])
    (lab / "experiment_trades.jsonl").write_text(json.dumps(trade) + '\n', encoding="utf-8")
    assert db.migrate(tmp_path)["trades"] == 5
    experimental, = db.read(tmp_path, "trades", "account = ?", ("experiment",))
    assert experimental["round_decision_id"] == "one"
