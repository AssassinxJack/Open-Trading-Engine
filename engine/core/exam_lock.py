"""The one question every program asks before it reads the exam year: does this LOCK.json really open these months?

Not a file name but its content: the digest it was closed with, the round's folder it lies in, and only the months of its own window. Months
before that window stay open when an earlier round really opened them: its lock is in the desk's book of exams and still whole.
A later round learns from older exam months with the lock of the round that opened them; its own exam months need its own lock."""
import json
from pathlib import Path

from engine.learning.manifest import digest

NAME = "LOCK.json"
# what engine_exam.lock freezes; a lock without one of these is none (an incumbent that does not exist is there as null)
FROZEN = ("round_id", "model_version", "threshold_bps", "approved_version", "approved_sha256", "code", "criteria_sha256", "features_version", "features_manifest", "costs_sha256",
          "incumbent_sha256", "incumbent_about_sha256", "incumbent_round", "demo_off", "gates")
MAY_BE_NULL = ("threshold_bps", "incumbent_sha256", "incumbent_about_sha256", "incumbent_round", "demo_off")   # none of it is an answer too
FIRST_BORDER = 1_764_547_200_000   # 1 December 2025: everything from here on is closed without a lock


class Closed(PermissionError):
    """These months are not open."""


def read(lock):
    """The lock's content, or Closed when it is not a lock as engine_exam.lock wrote it."""
    path = Path(lock) if lock else None
    try:
        body = json.loads(path.read_bytes()) if path and path.name == NAME else None
        window = body["window"]
        whole = (body["lock"] == digest({name: value for name, value in body.items() if name != "lock"}) and body["round_id"] == path.resolve().parent.name
                 and len(window) == 2 and all(type(at) is int for at in window) and FIRST_BORDER <= window[0] < window[1]
                 and all(name in body and (body[name] or name in MAY_BE_NULL) for name in FROZEN))
    except (OSError, ValueError, KeyError, TypeError):
        whole = False
    if not whole:
        raise Closed("the exam months stay closed: there is no whole LOCK.json of a round")
    return body


def earlier(lock):
    """The windows that rounds before this one opened, by the desk's book (engine_exam.OPENED), each with its own whole lock beside this one. A window
    that begins later is a later round's, and none reaches behind the end of this lock's own."""
    rounds, (begin, end) = Path(lock).resolve().parent.parent, read(lock)["window"]
    try:
        book = json.loads((rounds.parent / "engine" / "exams.json").read_bytes())
    except (OSError, ValueError):
        return []
    found = []
    for row in book:
        if not isinstance(row, dict) or not row.get("opened_ms") or not row.get("lock"):
            continue
        try:
            said = read(rounds / row["round_id"] / NAME)
        except (Closed, KeyError, TypeError):
            continue
        if said["lock"] == row["lock"] and said["window"] == row.get("window") and said["window"][0] < begin:
            found.append([said["window"][0], min(said["window"][1], end)])
    return found


def allow(end_ms, lock=None, start_ms=FIRST_BORDER):
    """Raises Closed unless decisions from start_ms up to end_ms may be read: before the first border always; after it every month between must lie
    in the lock's own window or in one that an earlier round opened, nothing between them."""
    at = max(start_ms, FIRST_BORDER)
    if end_ms <= at:
        return
    windows = [read(lock)["window"], *earlier(lock)]
    while at < end_ms:
        ends = [last for first, last in windows if first <= at < last]
        if not ends:
            raise Closed("the exam months stay closed: they lie after the end of this lock's own window" if at >= windows[0][1] else
                         "the exam months stay closed: some lie before this lock's own window and no earlier round opened them")
        at = max(ends)
