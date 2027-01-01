"""Offline, recorded supersession of an owner-paused frozen Compass preflight, so can start a new round.

    python -m tools.compass_supersede retain SOURCE --plan PLAN.json
    python -m tools.compass_supersede stage SOURCE OUTPUT --plan PLAN.json
    python -m tools.compass_supersede verify OUTPUT
    python -m tools.compass_supersede rollback OUTPUT RESTORED

SOURCE is a complete, quiesced snapshot with its handoff-input.json, as tools.compass_handoff reads it. PLAN is
written independently and binds the source, output, digests, dispatch, attempt, round, pause, managed round-code home
and the exact frozen copy. "retain" checks the attempt and adds that one copy to <home>/retained.json, which
frozen_round.clean honours whatever later checkpoints say. "stage" refuses without that record, then writes a fresh
snapshot that tools.compass_handoff can migrate: every member keeps its bytes except the checkpoint, whose
interrupted attempt moves from "resume" into an explicit "superseded" entry. The original manifest, checkpoint and
pause are archived under OUTPUT/supersession. "verify" (before activation) and "rollback" recheck the retention record
and the copy's folder identity. SOURCE is only read. The frozen copy is never listed, read, copied or moved: only its
own folder entry is inspected. Nothing is installed, started or resumed here.

Limits on real use (checked only with synthetic fixtures):
- Run only on the user's instruction, inside the installer's dry run, backup and rollback check, on a snapshot taken
  while the desk is stopped: no Training lock, worker lease or Demo publication. Quiescence is the snapshot writer's
  claim; this tool only rechecks digests before and after staging.
- Install the frozen_round (which honours retained.json) and run "retain" before applying the output.
- The folder identity (volume and file index) proves the same folder, not its contents. Keep an independent backup
  of <home>/<copy>, with its junctions, for the rollback window; this tool proves nothing about the files inside.
- Retention lasts until the user ends the rollback window and the entry is removed by hand; nothing expires it.
- The owner's state/train_pause.json is not a handoff member. The installer must leave the desk's own pause in place;
  the copy here is evidence. Only the user's Resume starts the new round.
- Only a preflight is accepted (no frozen cohort, cutoff or round result in the checkpoint). Compass round folders,
  worker results and other files outside the handoff set are not visible here: confirm the round folder holds no
  round.json or staged inputs, and leave them untouched.
- The old failed job stays as recorded. No checkpoint names it any more, and a new job's identity includes the
  release's code fingerprint, which differs from the frozen fingerprint the old job carries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import shutil
import stat
from tempfile import TemporaryDirectory

from engine.core.state import atomic_write
from engine.learning import frozen_round
from tools import compass_handoff as handoff, paper_book

need, digest = handoff.need, handoff.digest
PAUSE = "state/train_pause.json"
PAUSED = "paused by you"   # auto_train.PAUSED: the verdict of a round the user paused
CONTINUITY = "exclusive B420 writer; no rollback lineage"
RECORD, ORIGINAL = "supersession/record.json", "supersession/original"
PLAN = {"format", "decision", "source", "output", "source_manifest_sha256", "checkpoint_sha256", "jobs_sha256",
        "pause_sha256", "dispatch_id", "attempt", "compass_id", "resume_id", "round_s", "reason", "code",
        "managed_home", "frozen_copy"}


def fresh(output, source):
    need(not output.exists() and not output.is_relative_to(source) and not source.is_relative_to(output),
         "Use a fresh output outside the snapshot")


def copy(root, files, stage):
    for name, expected in files.items():
        if expected is not None:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(handoff.checked(root / name), target)
            need(digest(target) == expected, f"Snapshot changed during copy: {name}")


def identity(home, name):
    """The frozen copy's own folder entry (volume, file index); never its contents."""
    need(isinstance(name, str) and frozen_round.COPY_NAME.fullmatch(name), "Invalid frozen copy name")
    home = handoff.checked(Path(home))
    try:
        info = os.lstat(handoff.checked(home / name))
    except FileNotFoundError:
        raise ValueError("Frozen copy is missing") from None
    need(stat.S_ISDIR(info.st_mode) and info.st_ino, "Frozen copy is not a plain folder")
    return home, [info.st_dev, info.st_ino]


def held(home, name, entry):
    """The copy is still the recorded folder and retained.json still keeps it, exactly as recorded."""
    home, found = identity(home, name)
    record = handoff.obj(handoff.checked(home / frozen_round.RETAIN))
    need(record and record.get("format") == 1 and record.get("home") == str(home)
         and (record.get("copies") or {}).get(name) == entry and entry["identity"] == found,
         "Frozen copy retention is missing, changed or names another folder")


def snapshot(source):
    raw = handoff.checked(source / handoff.MANIFEST).read_bytes()
    manifest = handoff.decode(raw)
    need(isinstance(manifest, dict) and manifest.get("format") == 1 and manifest.get("writer") == handoff.OLD
         and manifest.get("quiesced") is True and manifest.get("coverage") == "complete"
         and manifest.get("continuity") == CONTINUITY and manifest.get("parent") is None
         and "supersession" not in manifest and not handoff.checked(source / handoff.COMPLETE).exists(),
         "Snapshot is not a complete, quiesced B420 snapshot of a fresh lineage")
    files = manifest["files"]
    need(all(files.get(name) is None for name in handoff.MODERN), "Integrated database in B420 snapshot")
    handoff.inventory(source, files)
    return raw, manifest, files


def attempt(status, jobs, plan):
    """The single idle, owner-paused preflight the plan names; refuses anything that could still write or resume."""
    resume = status.get("resume")
    need(isinstance(resume, dict) and resume.get("frozen_copy"), "No frozen attempt to supersede")
    need(status.get("state") == "paused" and (status.get("verdict") or {}).get("message") == PAUSED
         and resume.get("pause_checkpoint") is True, "Attempt is not owner-paused at a confirmed checkpoint")
    need("cohort" not in resume and "data_cutoff_ms" not in resume
         and (status.get("compass_round") or {}).get("dispatch_id") != plan["dispatch_id"],
         "Attempt is past its preflight")
    need(not status.get("pending_round_results"), "Unresolved round results")
    need(isinstance(status.get("superseded", []), list), "Invalid supersession history")
    measurement = status.get("measurement") or {}
    need((status.get("dispatch_id"), measurement.get("dispatch_id"), measurement.get("attempt"),
          resume.get("compass_id"), resume.get("id"), status.get("round_s"), resume.get("reason"), resume.get("code"),
          resume.get("frozen_copy"), status.get("round_pin"))
         == (plan["dispatch_id"], plan["dispatch_id"], plan["attempt"], plan["compass_id"], plan["resume_id"],
             plan["round_s"], plan["reason"], plan["code"], plan["frozen_copy"], plan["frozen_copy"]),
         "Checkpoint differs from the plan")
    job = jobs.get(plan["dispatch_id"])
    need(isinstance(job, dict), "Dispatched job is missing")
    inputs = job.get("inputs") or {}
    need(job.get("kind") == "full_round" and job.get("state") == "failed" and job.get("lease") is None
         and "source" not in job and job.get("attempts") == plan["attempt"] and job.get("reason") == plan["reason"]
         and inputs.get("code") == plan["code"] and inputs.get("round_s") == plan["round_s"],
         "Dispatched job is not the idle stopped attempt of this round")
    need(not any(handoff.active_job(row) or row.get("lease") for row in jobs.values()), "Outstanding job or lease")
    rivals = [key for key, row in jobs.items() if row.get("kind") == "full_round" and key != job["id"]
              and row.get("state") in ("queued", "running", "failed") and row.get("reason") == plan["reason"]
              and (row.get("inputs") or {}).get("round_s") == plan["round_s"]]
    need(not rivals, "Another job could resume this round")
    return job


def places(source, output, plan_path):
    """The independent plan, and the source and output it names, checked before anything is written."""
    plan_bytes = handoff.checked(Path(plan_path)).read_bytes()
    plan = handoff.decode(plan_bytes)
    need(isinstance(plan, dict) and plan.keys() == PLAN and plan["format"] == 1
         and isinstance(plan["decision"], str) and plan["decision"].strip(), "Incomplete supersession plan")
    source, output, home = (handoff.checked(Path(path)) for path in (source, output, plan["managed_home"]))
    need((handoff.checked(Path(plan["source"])), handoff.checked(Path(plan["output"]))) == (source, output),
         "Plan names another source or output")
    fresh(output, source)
    need(not output.is_relative_to(home) and not home.is_relative_to(output), "Use an output outside round-code")
    return source, output, plan, plan_bytes


def inspect(source, plan, plan_bytes, temp):
    """Bind the plan to the snapshot and check the attempt on a scratch copy. Returns what staging needs."""
    raw, manifest, files = snapshot(source)
    need((hashlib.sha256(raw).hexdigest(), files[handoff.CHECKPOINT], files[handoff.JOBS])
         == (plan["source_manifest_sha256"], plan["checkpoint_sha256"], plan["jobs_sha256"]),
         "Snapshot differs from the plan")
    pause = handoff.checked(source / PAUSE)
    need(pause.is_file() and digest(pause) == plan["pause_sha256"] and isinstance(handoff.obj(pause), dict),
         "Owner pause is missing or differs from the plan")
    probe = Path(temp) / "probe"
    copy(source, files, probe)   # readers may touch SQLite files: never the source or staged bytes
    status = handoff.checkpoint(probe)
    jobs, _polls = handoff.scheduler_data(probe)
    job = attempt(status, jobs, plan)
    book, _saved, publication = paper_book.load(probe / handoff.BOOK)
    need(publication is None and not any(((book or {}).get("round_pending") or {}).values()),
         "Unresolved Demo publication")
    home, found = identity(plan["managed_home"], plan["frozen_copy"])
    entry = {"identity": found, "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
             **{key: plan[key] for key in ("source_manifest_sha256", "checkpoint_sha256", "dispatch_id",
                                           "compass_id", "code")}}
    return raw, manifest, files, status, job, home, entry


def retain(source, plan_path):
    """Add the plan's one frozen copy to <home>/retained.json. Repeating it is a no-op; a different entry refuses."""
    plan = handoff.decode(handoff.checked(Path(plan_path)).read_bytes())
    need(isinstance(plan, dict) and isinstance(plan.get("output"), str), "Incomplete supersession plan")
    source, output, plan, plan_bytes = places(source, plan["output"], plan_path)
    with TemporaryDirectory(prefix="compass-supersede-", dir=output.parent) as temp:
        *_checked, home, entry = inspect(source, plan, plan_bytes, temp)
    path = handoff.checked(home / frozen_round.RETAIN)
    record = handoff.obj(path, {"format": 1, "home": str(home), "copies": {}})
    need(record.get("format") == 1 and record.get("home") == str(home) and isinstance(record.get("copies"), dict),
         "Unexpected retention record")
    known = record["copies"].get(plan["frozen_copy"])
    need(known in (None, entry), "Retention record already names this copy differently")
    if known is None:
        record["copies"][plan["frozen_copy"]] = entry
        atomic_write(path, handoff.encode(record) + "\n", newline="\n")
    held(home, plan["frozen_copy"], entry)


def stage(source, output, plan_path):
    source, output, plan, plan_bytes = places(source, output, plan_path)
    with TemporaryDirectory(prefix="compass-supersede-", dir=output.parent) as temp:
        raw, manifest, files, status, job, home, entry = inspect(source, plan, plan_bytes, temp)
        held(home, plan["frozen_copy"], entry)
        staged = Path(temp) / "stage"
        copy(source, files, staged)
        superseded = {"resume": status["resume"], "dispatch_id": status["dispatch_id"], "decision": plan["decision"],
                      "source_checkpoint_sha256": files[handoff.CHECKPOINT]}
        checkpoint = {key: value for key, value in status.items() if key not in ("resume", "dispatch_id")}
        checkpoint["superseded"] = [*status.get("superseded", []), superseded]
        handoff.put(staged / handoff.CHECKPOINT, [checkpoint])
        for name in (handoff.MANIFEST, handoff.CHECKPOINT, PAUSE):
            target = staged / ORIGINAL / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
        need((hashlib.sha256(raw).hexdigest(), files[handoff.CHECKPOINT], plan["pause_sha256"])
             == tuple(digest(staged / ORIGINAL / name) for name in (handoff.MANIFEST, handoff.CHECKPOINT, PAUSE)),
             "Snapshot changed during archive")
        shutil.copyfile(staged / ORIGINAL / PAUSE, staged / PAUSE)
        members = {name: digest(staged / name) if (staged / name).exists() else None for name in files}
        handoff.put(staged / RECORD, [{
            "format": 1, "plan": plan, "source_manifest_sha256": plan["source_manifest_sha256"],
            "superseded_job": job, "pause_sha256": plan["pause_sha256"], "files": members,
            "retention": {"home": str(home), "copy": plan["frozen_copy"], "entry": entry}}])
        sealed = {**manifest, "files": members, "supersession": digest(staged / RECORD)}
        handoff.put(staged / handoff.MANIFEST, [sealed])
        handoff.inventory(source, files)
        need(handoff.checked(source / handoff.MANIFEST).read_bytes() == raw
             and digest(source / PAUSE) == plan["pause_sha256"], "Source changed during staging")
        held(home, plan["frozen_copy"], entry)
        need(not output.exists(), "Output appeared during staging")
        staged.rename(output)


def verify(output):
    """Before activation and before rollback: the sealed output and the retained original copy are unchanged."""
    output = handoff.checked(Path(output))
    manifest = handoff.obj(handoff.checked(output / handoff.MANIFEST))
    need(manifest and isinstance(manifest.get("supersession"), str), "Not a supersession output")
    handoff.inventory(output, manifest["files"])
    need(digest(handoff.checked(output / RECORD)) == manifest["supersession"], "Supersession record changed")
    record = handoff.obj(output / RECORD)
    original = output / ORIGINAL
    need(digest(handoff.checked(original / handoff.MANIFEST)) == record["source_manifest_sha256"]
         and digest(handoff.checked(original / PAUSE)) == record["pause_sha256"]
         and digest(handoff.checked(original / handoff.CHECKPOINT)) == record["plan"]["checkpoint_sha256"],
         "Archived original changed")
    retention = record["retention"]
    held(retention["home"], retention["copy"], retention["entry"])
    return output, manifest, record


def rollback(output, restored):
    """Rebuild the exact original snapshot into a fresh folder; its checkpoint again names the retained copy."""
    output, manifest, record = verify(output)
    restored = handoff.checked(Path(restored))
    fresh(restored, output)
    original = output / ORIGINAL
    files = handoff.obj(original / handoff.MANIFEST)["files"]
    with TemporaryDirectory(prefix="compass-supersede-", dir=restored.parent) as temp:
        staged = Path(temp) / "stage"
        copy(output, {**manifest["files"], handoff.CHECKPOINT: None}, staged)
        for name in (handoff.MANIFEST, handoff.CHECKPOINT, PAUSE):
            shutil.copyfile(handoff.checked(original / name), staged / name)
        handoff.inventory(staged, files)
        need(digest(staged / handoff.MANIFEST) == record["source_manifest_sha256"]
             and digest(staged / PAUSE) == record["pause_sha256"], "Rollback differs from the original")
        verify(output)
        need(not restored.exists(), "Output appeared during rollback")
        staged.rename(restored)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("retain", "stage", "verify", "rollback"))
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    count = {"retain": 1, "stage": 2, "verify": 1, "rollback": 2}[args.action]
    if len(args.paths) != count or (args.plan is not None) != (args.action in ("retain", "stage")):
        parser.error("retain SOURCE --plan; stage SOURCE OUTPUT --plan; verify OUTPUT; rollback OUTPUT RESTORED")
    try:
        if args.action == "retain":
            retain(args.paths[0], args.plan)
        elif args.action == "stage":
            stage(*args.paths, args.plan)
        elif args.action == "verify":
            verify(args.paths[0])
        else:
            rollback(*args.paths)
    except (OSError, ValueError, sqlite3.Error, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Supersession refused: {error}\n")


if __name__ == "__main__":
    main()
