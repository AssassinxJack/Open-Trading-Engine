"""Worker results are not recalculated, so a PC with faulty memory could put a wrong number in a round. In each round the
POOL_LEAD calculates one early part of every PC again, and later a share() of them, from the same input bytes, and compares the
output files byte for byte. The PCs never wait for it. A difference: that PC gets no more work in this round (pool_modes)
and everything it made in this round is removed (drop), so the round makes it again. The same when no part of a PC could
be calculated again: its results are not used unchecked. A single wrong part passes most of the time; a PC that is often
wrong does not.

    dispatch:     Checks.add(accepted entry, request); step() between other work; finish() at its end
    safe points:  drop(root), before anything reads what the PCs made (table_work, controller.replay_route, compass_round)

Only the kinds in HOMES: a Compass round shares no other work whose bytes are fixed. A parity sample is itself a check."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

if __name__ == "__main__":   # Launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))

from tools.worker_farm import spool as sf  # noqa: E402

LEDGER = "state/worker_second_check.json"
SHARE = 0.03      # of a PC's parts after its first one, drawn when the POOL_LEAD accepts the part, so no PC can know which
SUSPECT = {"worker_local": 0.10}   # Sample this worker role more often.
TRIES = 3         # parts that may stay without a verdict before a PC without one good check is out
LIMIT_S = 7200    # one second calculation; then it is stopped without a verdict
DIFFERENT = 3   # exit code of the second calculation
HOMES = {"replay": "logs/training/replay_store", "outcomes": "logs/training/outcome_store", "replay_table_part": ""}


def share(role):
    return next((part for word, part in SUSPECT.items() if word in role), SHARE)


def _round(root):
    """The running round's own id, the same after every pause and retry, also when it was started by hand."""
    from tools.worker_farm import controller

    if not (now := controller._round(root)):
        return None
    return ((controller._training_status(root).get("resume") or {}).get("compass_id") or now.get("dispatch_id")
            or now.get("started_s"))


def _ledger(root):
    book, now = sf.get(sf.beneath(root, LEDGER)) or {}, _round(root)
    return book if book and book.get("round") == now else {"round": now, "parts": {}, "passed": {}, "wrong": {}}


def wrong(root):
    """{lane: what was wrong} of the PCs that may not work in the running round."""
    book = sf.get(sf.beneath(root, LEDGER)) or {}
    return book["wrong"] if book.get("wrong") and book["round"] == _round(root) else {}


def pending(root):
    """The PCs with a wrong result whose parts still have to be removed."""
    return [role for role, found in wrong(root).items() if not found.get("dropped")]


def unproven(root):
    """At the end of the PCs' work: a PC with parts but without one good check counts as a wrong one."""
    book = _ledger(root)
    roles = [role for role, jobs in book["parts"].items() if jobs and role not in book["passed"] and role not in book["wrong"]]
    for role in roles:
        _unchecked(root, book, role)
    if roles:
        sf.save(sf.beneath(root, LEDGER), book)
    return roles


def _unchecked(root, book, role):
    from tools.worker_farm import controller

    book["wrong"][role] = {"at": time.time(), "part": None}
    name = controller.pool_name(root, role)
    controller.round_line(root, f"Second calculation: none of {name}'s parts could be checked on the POOL_LEAD. {name} gets no more "
                                "work in this round and all its parts of this round are calculated again.")


def drop(root):
    """Remove everything those PCs made in this round, and the table parts it may already be joined into."""
    from tools.worker_farm import controller

    root = Path(root)
    if not (roles := pending(root)):
        return []
    book = _ledger(root)
    control = sf.Controller(controller.membership(root)["share"])
    for role in roles:
        for job in book["parts"].get(role, ()):
            request = sf.read(sf.lease_record(control.root, {"job": job}))["request"]
            for name in request["outputs"]:
                path = sf.beneath(root, f"{HOMES[request['kind']]}/{name}".lstrip("/"))
                for file in path.parent.glob(path.name.removesuffix(".csv.gz") + ".*"):   # also its Parquet copy
                    file.unlink()
            if (kept := control._accepted_path(job, request)).is_dir():   # never published again from the spool
                shutil.rmtree(kept)
        book["wrong"][role]["dropped"] = True
    for part in (root / "logs/training/replay_parts").glob("*/*.csv.gz"):
        part.unlink()
    sf.save(sf.beneath(root, LEDGER), book)
    names = ", ".join(controller.pool_name(root, role) for role in roles)
    controller.round_line(root, f"  Everything {names} made in this round is calculated again.")
    return roles


class Checks:
    """One dispatch's second calculations, one at a time, in their own process beside the local work."""

    def __init__(self, root, share, view, say):
        self.root, self.share, self.view, self.say = Path(root), share, view, say
        self.book, self.queue, self.run = _ledger(root), deque(), None
        self.items, self.missed = {}, {}   # per PC: its first parts here, and how often a check gave no verdict
        for left in (self.root / "logs/training").glob("second-*"):   # of a killed round; only one dispatch runs at a time
            shutil.rmtree(left, ignore_errors=True)

    def add(self, entry, request):
        role, job = entry["worker"], entry["job"]
        parts = self.book["parts"].setdefault(role, [])
        known = job in parts   # accepted before a restart
        if not known:
            parts.append(job)
            self._save()
        item = role, request, {name: file["sha256"] for name, file in entry["files"].items()}
        first = self.items.setdefault(role, [])
        if len(first) < TRIES:
            first.append(item)
        waiting = {item[0] for item in (*self.queue, *([self.run[0]] if self.run else ()))}
        if role not in self.book["passed"]:
            if role not in waiting and role not in self.book["wrong"]:
                self.queue.appendleft(item)
        elif not known and random.random() < share(role):
            self.queue.append(item)

    def step(self, room=lambda: True):
        if self.run and self.run[1].poll() is None and time.monotonic() - self.run[3] > LIMIT_S:
            self.run[1].kill()
            self.run[1].wait()
        if self.run and (code := self.run[1].poll()) is not None:
            self._judge(code)
        if self.run is None and self.queue and room():
            item = self.queue.popleft()
            try:
                self._start(item)
            except OSError as error:
                self._no_verdict(item[0], "a part", type(error).__name__)
                self._save()

    def finish(self, every, sleep, cancelled=None):
        """Finish the checks. every: False when the round has moved on: then only those of PCs without a good one."""
        while not (cancelled and cancelled()):
            if not every:
                self.queue = deque(item for item in self.queue if item[0] not in self.book["passed"])
            self.step()
            if not self.queue and (self.run is None or not every and self.run[0][0] in self.book["passed"]):
                break
            sleep(1)
        self._save()
        if self.run:
            self.run[1].kill()
            self.run[1].wait()
            shutil.rmtree(self.run[2], ignore_errors=True)
            self.run = None

    def _save(self):
        try:
            sf.save(sf.beneath(self.root, LEDGER), self.book)
        except OSError:
            pass   # held open for a moment: the whole record is written again at the next part and at the end

    def _start(self, item):
        _role, request, files = item
        work = Path(tempfile.mkdtemp(prefix="second-", dir=self.root / "logs/training"))
        (work / "job.json").write_text(json.dumps({
            "root": str(self.root), "share": str(self.share), "view": str(self.view.path) if self.view else None,
            "request": request, "files": files}), encoding="utf-8")
        with open(work / "said.txt", "wb") as said:   # inherits this Training job's low priority and its cap
            self.run = item, subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), str(work / "job.json")],
                                              cwd=self.root, stdin=subprocess.DEVNULL, stdout=said,
                                              stderr=subprocess.STDOUT), work, time.monotonic()

    def _judge(self, code):
        from tools.worker_farm import controller

        (role, request, _files), _process, work, _began = self.run
        self.run = None
        payload, name = request["payload"], controller.pool_name(self.root, role)
        part = f"{request['kind'].replace('_', ' ')} {payload.get('sym') or ' '.join(payload.get('coins', ()))}"
        if code == 0:
            self.book["passed"][role] = self.book["passed"].get(role, 0) + 1
            self.say(f"Second calculation: {name}'s {part} is the same on the POOL_LEAD.")
        elif code == DIFFERENT:
            self.book["wrong"].setdefault(role, {"at": time.time(), "part": part})
            self.queue = deque(item for item in self.queue if item[0] != role)
            self.say(f"Second calculation: {name}'s {part} is WRONG, the POOL_LEAD gets another result. {name} gets no more work "
                     "in this round and all its parts of this round are calculated again.")
        else:
            last = (work / "said.txt").read_text("utf-8", "replace").strip().splitlines()[-1:]
            self._no_verdict(role, part, sf.short_message(" ".join(last)) or "stopped")
        self._save()
        shutil.rmtree(work, ignore_errors=True)

    def _no_verdict(self, role, part, why):
        from tools.worker_farm import controller

        self.say(f"Second calculation: {controller.pool_name(self.root, role)}'s {part} could not be calculated on the POOL_LEAD ({why}).")
        if role in self.book["passed"] or role in self.book["wrong"]:
            return
        self.missed[role] = tries = self.missed.get(role, 0) + 1
        self.queue = deque(item for item in self.queue if item[0] != role)
        if tries < TRIES:   # another of its parts, or the same once more
            first = self.items[role]
            self.queue.appendleft(first[tries % len(first)])
        else:
            _unchecked(self.root, self.book, role)


def main(path):
    from tools.worker_farm import runner

    job, work = json.loads(Path(path).read_text(encoding="utf-8")), Path(path).parent
    request, view = job["request"], job["view"]
    inventory = sf.read(Path(job["share"]) / "snapshots" / f"{request['inputs']}.json")
    if sf.digest(inventory) != request["inputs"]:
        raise ValueError("the input list changed")
    inputs, files = work / "in", work / "out"
    files.mkdir()
    for name, record in inventory.items():   # the same bytes and times the PC had, checked again
        pinned = view and name.startswith("data/")
        source = sf.beneath(Path(view), name.removeprefix("data/")) if pinned else sf.beneath(Path(job["root"]), name)
        sf.copy_file(source, sf.beneath(inputs, name), record)
    runner.run_payload(request, inputs, files)
    return 0 if all(sf.sha(sf.beneath(files, name)) == sha for name, sha in job["files"].items()) else DIFFERENT


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
