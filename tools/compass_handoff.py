"""Offline v1 Compass persistence handoff. Run as python -m tools.compass_handoff."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
from tempfile import TemporaryDirectory

from engine.learning import scheduler_store as scheduler, training_store as training
from tools import desk_db, paper_book
from workers import attempt_store

OLD, CURRENT = "24d8daa", "3c4a960"
CHECKPOINT, TRAINING = "state/auto_train.json", "state/auto_train.sqlite3"
JOBS, SCHEDULER = "state/jobs.json", "state/scheduler.sqlite3"
POLL = scheduler.LEARNING_POLL.as_posix()
ROUNDS, DESK = "logs/training/rounds.jsonl", "data/desk.db"
PAPER = "logs/paper_lab"
BOOK, BOOK_DB = f"{PAPER}/lab.json", f"{PAPER}/lab.sqlite3"
CLOSES, TRADES = f"{PAPER}/experiment_trades.jsonl", f"{PAPER}/trades.jsonl"
JOURNAL = f"{PAPER}/compass_journal.sqlite3"
EXITS = f"{PAPER}/compass_exit_receipts/exit_paths.sqlite3"
ATTEMPTS, ATTEMPT_DB = attempt_store.LEGACY, attempt_store.DATABASE
MODERN = {TRAINING, SCHEDULER, ATTEMPT_DB, JOURNAL}
DATABASES = MODERN | {DESK, BOOK_DB, EXITS}
SIDECARS = {name + suffix for name in DATABASES for suffix in ("-wal", "-journal")}
FILES = DATABASES | SIDECARS | {CHECKPOINT, JOBS, POLL, ROUNDS, ATTEMPTS, BOOK, CLOSES, TRADES}
DECISION = re.compile(rf"{PAPER}/decisions/[a-zA-Z0-9][a-zA-Z0-9_.-]*\.jsonl")
RECEIPT = re.compile(rf"{PAPER}/compass_exit_receipts/[0-9a-f]{{64}}\.json")
MANIFEST, COMPLETE = "handoff-input.json", "handoff-receipt.json"


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path):
    path = path.absolute()
    for part in (*reversed(path.parents), path):
        need(not re.search("settings|key|secret|token|api", part.name, re.I), "Protected path")
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        need(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400,
             f"Linked path: {part}")
        if part == path:
            need(stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                 f"Unsupported file: {part}")
    return path.resolve()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=pairs)


def obj(path, default=None):
    value = decode(path.read_bytes()) if path.exists() else default
    need(value is None or isinstance(value, dict), f"Invalid object: {path.name}")
    return value


def rows(path):
    if not path.exists():
        return []
    with path.open("rb") as stream:
        result = []
        for line in stream:
            need(line.endswith(b"\n"), f"Incomplete JSONL: {path.name}")
            value = decode(line)
            need(isinstance(value, dict), f"Invalid row: {path.name}")
            result.append(value)
        return result


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def put(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(encode(record) + "\n")


def merge(records, identity, compare=encode):
    result = {}
    for row in records:
        key = identity(row)
        need(key not in result or compare(result[key]) == compare(row), f"Conflicting record: {key}")
        result.setdefault(key, row)
    return result


def stable(row, key):
    need(isinstance(row, dict), f"Invalid record for {key}")
    value = row.get(key)
    need(isinstance(value, str) and value, f"Missing stable {key}")
    return value


def db(path, mode="ro"):
    return closing(sqlite3.connect(path.as_uri() + f"?mode={mode}", uri=True))


def query(path, sql):
    if not path.exists():
        return []
    with db(path) as connection:
        return connection.execute(sql).fetchall()


def verified(path):
    need(query(path, "PRAGMA integrity_check") == [("ok",)], f"Invalid SQLite: {path.name}")


def inventory(root, files):
    need(isinstance(files, dict) and FILES <= files.keys(), "Incomplete named-file coverage")
    need(len({name.casefold() for name in files}) == len(files), "Aliased snapshot members")
    for name, expected in files.items():
        need(name in FILES or DECISION.fullmatch(name) or RECEIPT.fullmatch(name),
             f"Unsupported member: {name}")
        need(not getattr(os.path, "isreserved", lambda _: False)(name), f"Reserved member: {name}")
        path = checked(root / name)
        need((digest(path) if path.exists() else None) == expected, f"Snapshot changed: {name}")
        if expected and name.endswith("-wal"):
            need(files[name[:-4]], f"WAL without database: {name}")
        need(expected is None or not name.endswith("-journal"), f"Rollback journal present: {name}")


def capture(root, files, stage, scratch):
    inventory(root, files)
    for name, expected in files.items():
        if expected is None or name in SIDECARS:
            continue
        destination = stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        for member in (name, name + "-wal") if name in DATABASES else (name,):
            if files[member] is None:
                continue
            copy = scratch / member if name in DATABASES else destination
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / member, copy)
            need(digest(copy) == files[member], f"Snapshot changed during copy: {member}")
        if name in DATABASES:
            with db(scratch / name) as original, closing(sqlite3.connect(destination)) as backup:
                original.backup(backup)
                backup.execute("PRAGMA journal_mode=DELETE")
            verified(destination)


def round_records(root):
    records = rows(root / ROUNDS)
    if query(root / DESK, "PRAGMA table_info(round_results)"):
        records += [decode(body) for (body,) in query(root / DESK, "SELECT row FROM round_results ORDER BY rowid")]
    return merge(map(desk_db.round_row, records), desk_db._round_key)


def apply_rounds(root, writer, target, rounds, pending):
    path = root / DESK
    old = ["started", "reason", "outcome", "row"]
    new = ["started", "reason", "outcome", "round_key", "row"]
    columns = [row[1] for row in query(path, "PRAGMA table_info(round_results)")]
    version = "1" if writer == OLD else "2"
    need(not path.exists() or columns == (old if writer == OLD else new)
         and query(path, "SELECT value FROM meta WHERE key='version'") == [(version,)], "Unexpected desk schema")
    combined = merge([*rounds.values(), *pending.values()], desk_db._round_key)
    if target == OLD:
        merge(combined.values(), lambda row: (row["started"], row["reason"]))
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            connection.execute("DROP TABLE IF EXISTS round_results")
            connection.execute("CREATE TABLE round_results (started, reason, outcome, row TEXT, PRIMARY KEY(started, reason))")
            connection.execute("INSERT OR REPLACE INTO meta VALUES ('version', '1')")
            connection.executemany("INSERT INTO round_results VALUES (?, ?, ?, ?)", (
                (r["started"], r["reason"], r.get("outcome"), encode(r)) for r in rounds.values()))
    else:
        desk_db.upgrade(root)
        need(not rounds or desk_db.write(root, "round_results", rounds.values()) == len(rounds),
             "Integrated round history write failed")
    put(root / ROUNDS, rounds.values())
    saved = [decode(body) for (body,) in query(path, "SELECT row FROM round_results")]
    need(merge(map(desk_db.round_row, saved), desk_db._round_key) == rounds, "Staged round history differs")


def checkpoint(root):
    status = training.read_status(root / CHECKPOINT)
    if query(root / TRAINING, "PRAGMA user_version") == [(1,)]:
        legacy = obj(root / CHECKPOINT)
        marked = legacy is not None and type(legacy.get(training.MARKER)) is int and legacy[training.MARKER] == 1
        need(legacy is None or marked or encode(legacy) == encode(status),
             "Conflicting full JSON training checkpoint")
    return status


def poll_summary(poll):
    summary = {k: poll[k] for k in ("schema", "hour_s", "observed_s", "next_poll_s", "waiting") if k in poll}
    if "observation" in poll:
        need(isinstance(poll["observation"], dict), "Invalid poll observation")
        summary["observation"] = {k: v for k, v in poll["observation"].items()
                                  if k in ("reason", "force_wait", "force_id", "launched")}
    return summary


def poll_follows(previous, current):
    return (current["hour_s"] >= previous["hour_s"]
            and (current["observed_s"] > previous["observed_s"] or current == previous))


def scheduler_data(root):
    jobs, poll = obj(root / JOBS, {}), obj(root / POLL, {})
    path = root / SCHEDULER
    polls = [poll] if poll else []
    if path.exists():
        need(query(path, "PRAGMA user_version") == [(1,)], "Unsupported scheduler schema")
        if query(path, "SELECT id FROM jobs_imported"):
            saved_jobs = {key: decode(body) for key, body in query(path, "SELECT id, body FROM jobs")}
            for key, legacy in jobs.items():
                saved_job = saved_jobs.get(key)
                need(saved_job is not None and (saved_job == legacy or
                     saved_job.get("updated_s", 0) > legacy.get("updated_s", 0)),
                     f"Unexplained legacy scheduler write: {key}")
            jobs = saved_jobs
        saved = []
        for hour, observed, body in query(path, "SELECT hour, observed, body FROM polls ORDER BY observed"):
            record = decode(body)
            need((record["hour_s"], record["observed_s"]) == (hour, observed), "Invalid SQLite poll identity")
            need(not saved or poll_follows(saved[-1], record), "Conflicting SQLite poll ordering")
            saved.append(record)
        if saved:
            polls = saved
            if poll:
                same_hour = next((row for row in saved if row["hour_s"] == poll["hour_s"]), None)
                compact = ({"schema", "next_poll_s", "waiting", "observation"} <= poll.keys()
                           and poll == poll_summary(poll))
                if same_hour and poll in (same_hour, poll_summary(same_hour)):
                    pass
                elif not compact and poll["hour_s"] < saved[0]["hour_s"] and poll_follows(poll, saved[0]):
                    polls = [poll, *saved]
                else:
                    # The integrated writer commits before publishing its compact JSON summary.
                    need(same_hour and compact and poll_follows(poll, same_hour),
                         "Unexplained legacy poll write")
    for key, job in jobs.items():
        need(stable(job, "id") == key, "Invalid scheduler job identity")
    return jobs, polls


def active_job(job):
    return job["state"] in ("queued", "running") or (
        job.get("source") == scheduler.FORCE_SOURCE and job["state"] == "failed")


def job_follows(older, newer):
    if encode(older) == encode(newer) or newer.get("updated_s", 0) > older.get("updated_s", 0):
        return True
    pressed = newer.get("pressed_s")
    last_start = max(older.get("starts") or [0])
    return (older.get("source") == scheduler.FORCE_SOURCE and older["state"] == "failed"
            and type(pressed) in (int, float)
            and older.get("pressed_s", 0) <= last_start < pressed
            and encode(newer) == encode({**older, "retry_s": 0, "pressed_s": pressed}))


def replay_scheduler(history, archived, prior, final_jobs, final_polls):
    need(isinstance(history, list), "Missing B420 scheduler write coverage")
    jobs = archived.copy()
    polls = {row["hour_s"]: row for row in prior}
    latest = prior[-1:]
    for event in history:
        need(isinstance(event, dict), "Invalid B420 scheduler write")
        if event.keys() == {"jobs"}:
            need(isinstance(event["jobs"], list), "Invalid B420 job save")
            batch = merge(event["jobs"], lambda row: stable(row, "id"))
            need(len(batch) == len(event["jobs"]) and jobs.keys() <= batch.keys(),
                 "Incomplete B420 job save")
            for key, row in batch.items():
                need(key not in archived or job_follows(archived[key], row), f"Conflicting rollback job: {key}")
            archived.update(batch)
            recent = sorted(batch.values(), key=lambda job: job.get("updated_s", 0), reverse=True)
            ablation = next((job for job in recent if job["kind"] == "ablation" and job.get("started_month")), None)
            kept = sorted(recent, key=lambda job: job is ablation or active_job(job), reverse=True)
            need(not any(map(active_job, kept[scheduler.HISTORY:])), "B420 pruned active jobs")
            jobs = {row["id"]: row for row in kept[:scheduler.HISTORY]}
        else:
            need(event.keys() == {"poll"}, "Unsupported B420 scheduler write")
            poll = event["poll"]
            need(isinstance(poll, dict) and {"hour_s", "observed_s"} <= poll.keys(), "Invalid B420 poll")
            need(not latest or poll_follows(latest[0], poll), "Rollback poll missing or regressed")
            polls[poll["hour_s"]] = poll
            latest = [poll]
    need(encode(jobs) == encode(final_jobs) and encode(latest) == encode(final_polls),
         "B420 scheduler write coverage differs from final snapshot")
    return archived, list(polls.values())


def without_clock(row):
    return encode({key: value for key, value in row.items() if key != "at_s"})


def journal_rows(path):
    if not path.exists():
        return [], []
    need(query(path, "PRAGMA user_version") == [(0,)], "Unsupported Demo journal schema")
    decisions_schema = [("account", "TEXT", 1, None, 0), ("decision", "TEXT", 1, None, 0),
                        ("bar", "INTEGER", 0, None, 0), ("fill", "TEXT", 0, None, 0),
                        ("payload", "TEXT", 1, None, 0)]
    trades_schema = [("ref", "TEXT", 1, None, 1), ("closed_ms", "INTEGER", 1, None, 0),
                     ("payload", "TEXT", 1, None, 0)]
    for table, columns in (("decisions", decisions_schema), ("trades", trades_schema)):
        need([row[1:] for row in query(path, f"PRAGMA table_info({table})")] == columns,
             "Unexpected Demo journal schema")
    decisions, closes = [], []
    for account, identity, bar, fill, body in query(
            path, "SELECT account, decision, bar, fill, payload FROM decisions ORDER BY bar, rowid"):
        row = decode(body)
        need(encode((stable(row, "decision_id"), row.get("bar_cutoff_ms"), row.get("fill")))
             == encode((identity, bar, fill)),
             "Invalid SQLite Demo decision identity")
        decisions.append((account, row))
    for ref, closed, body in query(path, "SELECT ref, closed_ms, payload FROM trades ORDER BY closed_ms, rowid"):
        row = decode(body)
        need(encode((stable(row, "ref"), row.get("closed_ms"))) == encode((ref, closed)),
             "Invalid SQLite Demo close identity")
        closes.append(row)
    return decisions, closes


def close_records(records):
    ordered, referenced = [], {}
    for row in records:
        ref = row.get("ref")
        if ref is None and row.get("round_decision_id") is None:
            # Can append multiple indistinguishable loss-retirement closes.
            need(row.get("why") == "net equity below 90% of starting equity",
                 "Missing stable ref")
        else:
            ref = stable(row, "ref")
            if ref in referenced:
                need(encode(row) == encode(referenced[ref]), f"Conflicting record: {ref}")
                continue
            referenced[ref] = row
        ordered.append(row)
    return ordered, referenced


def evidence(root, names, book=None):
    attempts = rows(root / ATTEMPTS)
    attempts += [decode(body) for (body,) in query(root / ATTEMPT_DB, "SELECT body FROM attempts ORDER BY rowid")]
    decisions = {name: rows(root / name) for name in names if DECISION.fullmatch(name)}
    journal_decisions, journal_closes = journal_rows(root / JOURNAL)
    for account, row in journal_decisions:
        name = f"{PAPER}/decisions/{account}.jsonl"
        need(name in decisions, f"Decision account missing from inventory: {account}")
        decisions[name].append(row)
    result = {name: merge(records, lambda row: stable(row, "decision_id")) for name, records in decisions.items()}
    result[CLOSES], referenced = close_records([*rows(root / CLOSES), *journal_closes])
    result[ATTEMPTS] = merge(attempts, attempt_store._identity, without_clock)
    pending = (book or {}).get("round_pending", {})
    for account, records in pending.get("decisions", {}).items():
        name = f"{PAPER}/decisions/{account}.jsonl"
        need(name in result, "Pending Demo account missing from inventory")
        merge([*result[name].values(), *records], lambda row: stable(row, "decision_id"))
    for ref, row in merge(pending.get("closes", []), lambda row: stable(row, "ref")).items():
        if ref in referenced:
            need(matches_close(row, referenced[ref]), f"Conflicting pending close: {ref}")
    for receipt, body in query(root / EXITS, "SELECT digest, body FROM receipts"):
        need(hashlib.sha256(body).hexdigest() == receipt, "Exit receipt digest mismatch")
    for name in names:
        if RECEIPT.fullmatch(name) and (root / name).exists():
            need(digest(root / name) == Path(name).stem, f"Invalid legacy receipt: {name}")
    return result


def retain(original, current, label, compare=encode):
    need(all(key in current and compare(current[key]) == compare(row) for key, row in original.items()),
         f"Rollback lost or changed {label}")


def pending_rounds(status):
    records = merge(status.get("pending_round_results", []), lambda row: stable(row, "finish_id"))
    return {desk_db._round_key(row): desk_db.round_row(row) for row in records.values()}


def matches_close(raw, saved):
    projected = dict(raw)
    if "net" in raw:
        projected["net"] = round(raw["net"], 6)
    if "funding_events" in raw:
        projected["funding_settlements"] = sorted(int(ts) for ts in raw["funding_events"])
    required = {"ref", "account", "opened_ms", "closed_ms", "net", "experiment_id", "round_decision_id"}
    return required <= projected.keys() and required <= saved.keys() and all(
        isinstance(raw[key], str) and raw[key] for key in ("ref", "account", "experiment_id", "round_decision_id")
    ) and all(
        key not in projected or projected[key] == value for key, value in saved.items())


def reconcile(baseline, manifest, stage, rounds, pending, jobs, polls, logs, book):
    baseline = checked(Path(baseline))
    seal = checked(baseline / COMPLETE)
    receipt = obj(seal)
    need(receipt and receipt.get("format") == 1 and receipt.get("direction") == "rollback"
         and manifest.get("parent") == digest(seal)
         and manifest.get("continuity") == "exclusive B420 writer; no uncaptured history",
         "Rollback writer continuity is unproven")
    before, after = receipt["files"], manifest["files"]
    inventory(baseline, before)
    need(before.keys() <= after.keys(), "Rollback coverage lost")
    for name in before:
        if name == EXITS or RECEIPT.fullmatch(name):
            need(before[name] == after[name] and not after.get(name + "-wal"), f"Exit escrow changed: {name}")
    retain(round_records(baseline), rounds, "round history")
    retain(pending_rounds(obj(baseline / CHECKPOINT)), {**pending, **rounds}, "pending finishes")
    for name, records in evidence(baseline, before).items():
        if name == CLOSES:
            need(encode(logs[name][:len(records)]) == encode(records), "Rollback lost or changed Demo closes")
        else:
            retain(records, logs[name], name, without_clock if name == ATTEMPTS else encode)
    if before[TRADES]:
        need(after[TRADES], "Rollback lost the ordinary Demo ledger")
        with (baseline / TRADES).open("rb") as old, (stage / TRADES).open("rb") as new:
            while chunk := old.read(1024 * 1024):
                need(new.read(len(chunk)) == chunk, "Rollback rewrote the ordinary Demo ledger")
    old_book = obj(baseline / BOOK)
    need(old_book is None or book is not None, "Rollback lost the Demo book")
    for account, records in (old_book or {}).get("round_pending", {}).get("decisions", {}).items():
        name = f"{PAPER}/decisions/{account}.jsonl"
        new = (book or {}).get("round_pending", {}).get("decisions", {}).get(account, [])
        retain(merge(records, lambda row: stable(row, "decision_id")),
               merge([*logs[name].values(), *new], lambda row: stable(row, "decision_id")), "pending decisions")
    remaining_closes = {row["ref"]: row for row in (book or {}).get("round_pending", {}).get("closes", [])}
    saved_closes = {row["ref"]: row for row in logs[CLOSES] if row.get("ref")}
    for row in (old_book or {}).get("round_pending", {}).get("closes", []):
        ref = row["ref"]
        saved = saved_closes.get(ref)
        need(remaining_closes.get(ref) == row or saved and matches_close(row, saved),
             f"Rollback lost or changed pending close: {ref}")
    return replay_scheduler(manifest.get("scheduler_writes"), obj(baseline / JOBS), receipt["polls"], jobs, polls)


def handoff(source, output, direction, baseline=None):
    source, output = checked(Path(source)), checked(Path(output))
    need(not output.exists() and not output.is_relative_to(source) and not source.is_relative_to(output),
         "Use a fresh output outside the snapshot")
    writer, target = {"migrate": (OLD, CURRENT), "rollback": (CURRENT, OLD), "reinstall": (OLD, CURRENT)}[direction]
    manifest = obj(checked(source / MANIFEST))
    need(manifest and manifest.get("format") == 1 and manifest.get("writer") == writer
         and manifest.get("quiesced") is True and manifest.get("coverage") == "complete"
         and (baseline is not None) == (direction == "reinstall"), "Snapshot coverage or writer is unproven")
    if direction == "migrate":
        need(manifest.get("continuity") == "exclusive B420 writer; no rollback lineage"
             and manifest.get("parent") is None and not checked(source / COMPLETE).exists(),
             "B420 migration requires proof of a fresh lineage")
    files = manifest["files"]
    need(writer != OLD or all(files.get(name) is None for name in MODERN), "Integrated database in B420 snapshot")
    with TemporaryDirectory(prefix="compass-handoff-", dir=output.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        capture(source, files, stage, Path(temp) / "capture")
        status = checkpoint(stage)
        need(status and not (status.get("resume") or {}).get("frozen_copy"),
             "Missing checkpoint or unsupported frozen writer")
        pending, rounds = pending_rounds(status), round_records(stage)
        book, _, publication = paper_book.load(stage / BOOK)
        if publication is not None:
            (stage / BOOK).write_text(publication, encoding="utf-8", newline="\n")
        if direction == "rollback":
            need(not any(account.get("round_exit_paths") or
                         any(position.get("round_exit_regime") for position in account["positions"])
                         for account in (book or {}).get("accounts", [])), "Active Compass exit capture requires current writer")
        jobs, polls = scheduler_data(stage)
        if target == OLD:
            need(sum(map(active_job, jobs.values())) < scheduler.HISTORY, "Active jobs exceed B420 writer capacity")
        logs = evidence(stage, files, book)
        if baseline is not None:
            jobs, polls = reconcile(baseline, manifest, stage, rounds, pending, jobs, polls, logs, book)
        (stage / DESK).parent.mkdir(parents=True, exist_ok=True)
        apply_rounds(stage, writer, target, rounds, pending)
        for name in MODERN:
            (stage / name).unlink(missing_ok=True)
        put(stage / CHECKPOINT, [status])
        put(stage / JOBS, [jobs])
        polls.sort(key=lambda poll: poll["observed_s"])
        if polls:
            put(stage / POLL, [polls[-1]])
        if target == CURRENT:
            training.write_status(stage / CHECKPOINT, status)
            scheduler.save_jobs(stage, jobs, legacy_writer=lambda _: False)
            for poll in polls:
                need(scheduler.save_poll(stage, poll), "Scheduler rejected poll")
            need(scheduler_data(stage) == (jobs, polls), "Scheduler round trip differs")
        for name, records in logs.items():
            put(stage / name, records if name == CLOSES else records.values())
        need(training.read_status(stage / CHECKPOINT) == status, "Checkpoint round trip differs")
        need(evidence(stage, files, book) == logs and paper_book.load(stage / BOOK)[0] == book,
             "Demo or attempt evidence round trip differs")
        for name in DATABASES:
            path = stage / name
            if path.exists():
                with db(path, "rw") as connection:
                    connection.execute("PRAGMA journal_mode=DELETE")
                verified(path)
        inventory(source, files)
        need(obj(checked(source / MANIFEST)) == manifest, "Manifest changed during handoff")
        members = {name: digest(stage / name) if (stage / name).exists() else None for name in files}
        need(not any(members[name] is not None for name in SIDECARS), "Staged SQLite depends on a sidecar")
        put(stage / COMPLETE, [{"format": 1, "direction": direction, "writer": target, "polls": polls,
                                "files": members}])
        need(not output.exists(), "Output appeared during staging")
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=("migrate", "rollback", "reinstall"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    try:
        handoff(args.source, args.output, args.direction, args.baseline)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Handoff refused: {error}\n")


if __name__ == "__main__":
    main()
