"""The round's manifest pins code, settings, packages, data, the table and the model files; the re-check
finds a changed table or a model that is no longer kept, and a moved model by its sha256. Made-up files only."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from tools import checks, manifest  # noqa: E402


def world(tmp_path):
    out, models, klines = tmp_path / "logs" / "training", tmp_path / "models", tmp_path / "data" / "klines"
    for sym, months in (("BTCUSDT", ("2020-01", "2026-10")), ("1000PEPEUSDT", ("2023-05", "2026-10"))):
        for m in months:
            (klines / sym / "1m").mkdir(parents=True, exist_ok=True)
            (klines / sym / "1m" / f"{sym}-1m-{m}.zip").write_bytes(b"candles " + m.encode())
    (tmp_path / "data" / "metrics").mkdir()
    (tmp_path / "data" / "metrics" / "m.csv").write_text("x")
    (tmp_path / "data" / "liquidations").mkdir()                     # a live log: never part of the inputs
    (tmp_path / "data" / "liquidations" / "l.jsonl").write_text("y")
    out.mkdir(parents=True)
    table = out / "trades_auto_bodem_20261201-0100_tfm.csv.gz"
    table.write_bytes(b"table with tfm")
    (out / "trades_auto_bodem_20261201-0100.csv.gz").write_bytes(b"table")
    (models / "uitdager").mkdir(parents=True)
    champion, mine = models / "lightgbm_all_auto_bodem.txt", models / "uitdager" / "lightgbm_all_auto_bodem.txt"
    champion.write_text("champion")
    mine.write_text("challenger")
    return out, models, klines, table, champion, mine


def test_the_manifest_pins_the_sitting_and_the_reports_name_it(tmp_path):
    out, models, klines, table, champion, mine = world(tmp_path)
    m = manifest.make(tmp_path, table, (champion, mine), klines, tmp_path / "data", "20261201-0100")
    path = manifest.write(out, m)
    assert path.name == "manifest_20261201-0100.json" and json.loads(path.read_text(encoding="utf-8"))["stamp"] == m["stamp"]
    assert m["data"]["cut_off"] == "2026-10"
    assert m["data"]["coins"] == {"BTCUSDT": ["2020-01", "2026-10"], "1000PEPEUSDT": ["2023-05", "2026-10"]}
    assert list(m["data"]["inputs"]) == ["metrics"]                  # the replay's inputs only
    assert set(m["tables"]) == {"trades_auto_bodem_20261201-0100.csv.gz", "trades_auto_bodem_20261201-0100_tfm.csv.gz"}
    assert set(m["models"]) == {"lightgbm_all_auto_bodem.txt", "uitdager/lightgbm_all_auto_bodem.txt"}
    assert len(m["code"]["fingerprint"]) == 64 and len(m["settings"]) == 64 and m["packages"]["python"]
    for name in (table.name, "trades_auto_bodem_20261201-0100.csv.gz", "trades_auto_bodem_20261201-0100.parquet"):
        assert f"Manifest (B151): {path.name}" in manifest.line(out, name)   # every twin finds it
    assert "none was made" in manifest.line(out, "trades_auto_bodem_20261101-0100.csv.gz")


def test_manifest_names_the_changed_implementation_behind_a_shim(tmp_path, monkeypatch):
    import auto_train as at
    from tools import paths

    old, new = "assist.py", "engine/decisions/assist.py"
    monkeypatch.setitem(paths.PATH_ALIAS, old, new)
    monkeypatch.setattr(at, "settings_part", lambda _: b"fixture")
    (tmp_path / old).write_bytes(paths.SHIM_MARKER + b"\n")
    implementation = tmp_path / new
    implementation.parent.mkdir(parents=True)
    implementation.write_bytes(b"x = 1\r\n")
    out, _, klines, table, _, _ = world(tmp_path)
    recorded = manifest.make(tmp_path, table, (), klines, stamp="fixture")
    assert recorded["code"]["files"][old] == hashlib.sha256(b"x = 1\n").hexdigest()
    path = manifest.write(out, recorded)
    assert manifest.check(tmp_path, path)[0]
    implementation.write_bytes(b"x = 2\r\n")
    ok, lines = manifest.check(tmp_path, path)
    assert not ok and "code changed since: assist.py" in lines


def test_the_recheck_finds_a_moved_model_and_flags_a_changed_table_or_a_lost_model(tmp_path):
    out, models, klines, table, champion, mine = world(tmp_path)
    path = manifest.write(out, manifest.make(tmp_path, table, (champion, mine), klines, None, "20261201-0100"))
    assert manifest.check(tmp_path, path)[0]
    (models / "afgevallen").mkdir()
    mine.replace(models / "afgevallen" / "lightgbm_all_auto_bodem_20261201-0100.txt")   # the loser is kept elsewhere
    ok, lines = manifest.check(tmp_path, path)
    assert ok, lines
    (klines / "BTCUSDT" / "1m" / "BTCUSDT-1m-2026-11.zip").write_bytes(b"new month")      # newer candles: said, no fault
    ok, lines = manifest.check(tmp_path, path)
    assert ok and any("up to 2026-11" in x for x in lines)
    table.write_bytes(b"another table")
    (models / "afgevallen" / "lightgbm_all_auto_bodem_20261201-0100.txt").unlink()
    ok, lines = manifest.check(tmp_path, path)
    assert not ok and any("differs" in x for x in lines) and any("no longer kept" in x for x in lines)


def test_c24_runs_at_every_round_end_and_says_when_there_is_no_manifest_yet(tmp_path):
    ok, line = checks.c24(tmp_path, 0, None)
    assert ok and "no manifest yet" in line
    out, models, klines, table, champion, mine = world(tmp_path)
    manifest.write(out, manifest.make(tmp_path, table, (champion, mine), klines, None, "20261201-0100"))
    ok, line = checks.c24(tmp_path, 0, None)
    assert ok and line.startswith("manifest_20261201-0100.json: ")
    assert "C24" in checks.ROUND and "C24" not in checks.DAILY + checks.WEEKLY


def test_b377_provenance_is_bound_to_runtime_and_scoped_to_the_selected_table(tmp_path, monkeypatch):
    import auto_train
    from tools import frozen_round

    _, _, klines, table, champion, _ = world(tmp_path)
    root = tmp_path.resolve()
    binding = auto_train.measurement_identity({"run_id": "fixture", "dispatch_id": "round-fixture", "attempt": 2})
    receipt = {"state": "running", "round_pin": None, "measurement": {"schema": 1, **binding}}
    path = auto_train.status_file(root)
    path.parent.mkdir()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setenv(auto_train.MEASUREMENT_ENV, json.dumps(binding))
    monkeypatch.delenv(frozen_round.ENV, raising=False)
    monkeypatch.delenv(frozen_round.FROM_ENV, raising=False)
    module = Path("engine/learning/reports/manifest.py")
    (root / "tools").mkdir()
    (root / "tools" / "paths.py").touch()
    monkeypatch.setattr(manifest, "__file__", str(root / module))

    def audit():
        return manifest.make(root, table, (champion,), klines, root / "data")["audit"]

    now = audit()
    assert now["pins"]["runtime"] == {"mode": "fallback", "attempt": binding}
    assert now["pins"]["table_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert now["facts"] == [{"name": "Selected table size", "unit": "bytes", "value": table.stat().st_size}]
    assert now["status"] == "unverified" and "inventory only" in now["reason"]

    pin = "20261212-132439-a10ede75"
    monkeypatch.setattr(frozen_round, "home", lambda _: root / "round-code")
    frozen = frozen_round.home(root) / pin
    (frozen / "tools").mkdir(parents=True)
    (frozen / "tools" / "paths.py").touch()
    monkeypatch.setenv(frozen_round.ENV, str(frozen))
    monkeypatch.setenv(frozen_round.FROM_ENV, str(root))
    monkeypatch.setattr(manifest, "__file__", str(frozen / module))
    receipt["round_pin"] = pin
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert audit()["pins"]["runtime"] == {"mode": "frozen", "pin": pin, "attempt": binding}

    receipt["measurement"]["attempt"] = 3
    path.write_text(json.dumps(receipt), encoding="utf-8")
    assert audit()["pins"]["runtime"]["mode"] == "unknown"
    path.unlink()
    table.unlink()
    absent = audit()
    assert absent["status"] == "wait" and absent["pins"]["runtime"]["mode"] == "unknown"
    assert absent["pins"]["table_sha256"] is None and absent["facts"] == []
