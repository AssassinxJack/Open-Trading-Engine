"""Eligibility and exam information for a candidate engine model that can be used in Live.
first in the question. Still needed: the round's own files whole and as they were sealed, and the very version it gave to Demo. A
list that is empty goes too: that model trades nothing (engine_words.NOTHING); one that can not be read does not.
Asked at the choice, at going back and at Start (compass_live.resolve). It never picks another version than the one asked."""
from functools import lru_cache
import json
import math
from pathlib import Path

from engine.core import exam_lock
from engine.decisions import engine_policy
from engine.demo import round_accounts
from engine.learning import manifest

HOME = Path("logs/training/compass")


class NoPapers(ValueError):
    """Why this version may not go on Live, in plain words."""


def _failed(exam):
    """Its own exam report, in words."""
    from engine.learning import engine_exam

    arm, verdict = exam["arms"]["challenger"], exam["verdict"]

    def better(sure, old):   # the percentage only when it is the reason
        return f"it is {math.floor(sure * 100) / 100:.0%} sure to be better than {old}, 95% is needed" if sure < engine_exam.SURE else f"it is less than $1 better than {old}"
    words = {"earned after costs": lambda _: f"it made ${arm['net_usd']:+,.2f} after costs",   # rounded so that a miss never reads as the limit itself
             "at least": lambda gate: f"it made {arm['trades']} trades, {gate.split()[2]} are needed",
             "drawdown at most": lambda gate: f"it fell {math.ceil(arm['drawdown'] * 1000) / 1000:.1%} at its worst, the limit is {gate.split()[-1]}".replace(".0%", "%"),
             "better than the incumbent": lambda _: better(1 if verdict["tie"] else verdict["sure"], "the old model"),
             "better than the fixed model": lambda _: better(verdict["sure_fixed"], "the fixed model"),
             "all twelve months": lambda _: "too little data in some of its months", "inputs complete": lambda _: "some of its market data was missing",
             "the incumbent sat": lambda _: "no old model sat the exam to compare it with"}

    def said(one):
        try:
            return next(say for start, say in words.items() if one["gate"].startswith(start))(one["gate"])
        except (StopIteration, KeyError, TypeError, ValueError, OverflowError):   # a gate or a number of a later build: as the exam wrote it
            return f"{one['gate']}: {one['value']}"
    return "; ".join(said(one) for one in verdict["gates"] if not one["passed"]
                     and ("incumbent" in exam["arms"] or not one["gate"].startswith("better than the incumbent")))   # nobody sat: the judge compared with zero


def _month_file(root, account_id, border):
    from engine.demo import adaptive_book

    return Path(root) / adaptive_book.HOME / account_id / f"month-{border}.json"


def newest(root, account_id):
    """The border of the newest month Demo has for this account."""
    return max(int(path.stem[6:]) for path in _month_file(root, account_id, 0).parent.glob("month-*.json"))


@lru_cache(maxsize=4)
def _month(path, changed_ns, round_id):
    body = json.loads(path.read_bytes())
    if body.pop("digest") != manifest.digest(body) or path.stem != f"month-{body['border_ms']}" or body["policy"]["round_id"] != round_id or not body["policy"].get("adaptive"):
        raise ValueError(f"{path.name} is not what was written")
    engine_policy.load(body["policy"])
    return body["policy"]


def month(root, saved, border=None):
    """(border, policy) this publication decides with: (None, its own), or of a model that goes on learning that month's, else the newest Demo has for it. Such a file is
    written once, in one go, and never changed; nothing else of Demo's adaptive record is read here."""
    if not saved["policy"].get("adaptive"):
        return None, saved["policy"]
    try:
        border = newest(root, saved["account_id"]) if border is None else border
        path = _month_file(root, saved["account_id"], border)
        return border, _month(path, path.stat().st_mtime_ns, saved["round_id"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise NoPapers(f"its monthly list is missing or damaged ({type(error).__name__}: {str(error)[:120]})") from error


def papers(root, saved, border, policy):
    """What the owner must know of the exam of this publication, or NoPapers. border, policy: month()."""
    from engine.learning import engine_exam, engine_round

    folder = Path(root) / HOME / saved["round_id"]
    try:
        record = engine_round.completed(folder)   # every file still what it was at completion
        exam = engine_round.sealed(folder, folder / engine_exam.LOCK)
        lock, mine, today = exam_lock.read(folder / engine_exam.LOCK), engine_round.read(folder / "policy.json"), engine_round.read(folder / engine_round.TODAY)
        given = [round_accounts.encoded(one) for one in (mine, (today or {}).get("policy")) if one]   # only a round of before 450 has a today.json
        if not record or saved["completed_ms"] != record["completed_ms"] or round_accounts.encoded(saved["policy"]) not in given or lock["model_version"] != mine["model_version"]:
            raise NoPapers("it is not the version its round gave to Demo")
        exam = {**exam, "verdict": engine_round.verdict_of(record, exam)}
        if border == exam["window"][1] and exam["demo"][(path := _month_file(root, saved["account_id"], border)).name] != manifest.sha256(path):
            raise NoPapers("its first monthly list is not the one its exam ended with")
        if saved["policy"].get("examined_as", mine["model_version"]) != mine["model_version"]:
            raise NoPapers("the version it was taught from did not sit this exam")
        passed = exam["verdict"]["promotes"] is True
        return {"passed": passed, "failed": None if passed else _failed(exam), "exam": list(exam["window"]), "learned_until_ms": policy["cutoff_ms"], "examined_until_ms": mine["cutoff_ms"],
                "taught_further": saved["policy"]["model_version"] != mine["model_version"], "examined_as": mine["model_version"]}
    except NoPapers:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration, RecursionError, OverflowError) as error:
        raise NoPapers(f"its exam papers are missing or damaged ({type(error).__name__}: {str(error)[:120]})") from error
