"""Read Demo's written closes for the exact engine trades Live holds."""

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from engine.core.log_io import read_jsonl
from engine.demo.compass_journal import DB_NAME
from tools import live_copy, paper_book


_log = logging.getLogger(__name__)


def _book(out):
    path = out / "lab.json"
    try:
        book = paper_book.projection(path)
        if not book:
            # The projection hides recovery errors from ordinary readers.
            book, _, _ = paper_book.load(path)
    except (OSError, ValueError, RecursionError, paper_book.BookError) as error:
        return (), error
    book = book or {}
    pending = book.get("round_pending")
    groups = book.get("round_native_closes"), pending.get("closes") if isinstance(pending, dict) else None
    return [row for rows in groups if isinstance(rows, list) for row in rows], None


def _journal(out, ref):
    uri = (out / DB_NAME).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
        found = db.execute("SELECT payload FROM trades WHERE ref = ?", (ref,)).fetchone()
    if found is not None:
        try:
            row = json.loads(found[0])
        except (TypeError, ValueError, RecursionError):
            return {}
        return row if isinstance(row, dict) else {}


def _terminal(out, ref, *, account, inst, side, decision_ms, decision_id, book=None):
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise ValueError("missing decision_id")
    if (not isinstance(ref, str) or not isinstance(account, str) or not account
            or not isinstance(inst, str) or not inst or side not in ("long", "short") or type(decision_ms) is not int):
        return None, None, None
    experiment_id = ref.rsplit(":", 2)[0]
    if not experiment_id or ref != f"{experiment_id}:{decision_ms}:{inst}":
        return None, None, None

    expected = {"ref": ref, "account": account, "experiment_id": experiment_id, "inst": inst, "side": side,
                "decision_ms": decision_ms, "round_decision_id": decision_id}
    mismatch = None

    def matches(row, *, indexed=False):
        nonlocal mismatch
        if not isinstance(row, dict) or (not indexed and row.get("ref") != ref):
            return False
        for field, value in expected.items():
            actual = row.get(field)
            if actual != value or (field == "decision_ms" and type(actual) is not int):
                break
        else:
            why, closed_ms = row.get("why"), row.get("closed_ms")
            if not isinstance(why, str) or not why.strip():
                field = "why"
            elif type(closed_ms) is not int or closed_ms < decision_ms:
                field = "closed_ms"
            else:
                return True
        if mismatch is None:
            mismatch = f"written close differs in {field}"
        return False

    rows, book_error = _book(out) if book is None else book
    for row in rows:
        if matches(row):
            return row, mismatch, None
    journal_error = None
    try:
        row = _journal(out, ref)
    except (OSError, sqlite3.Error) as error:
        row, journal_error = None, error
    if row is not None and matches(row, indexed=True):
        return row, mismatch, None
    # A rejected journal row must leave the legacy close a chance.
    if row is not None or journal_error is not None:
        try:
            for record in read_jsonl(out / "experiment_trades.jsonl", containing=(ref,)):
                if matches(record):
                    return record, mismatch, None
        except OSError as error:
            return None, mismatch, error
    return None, mismatch, journal_error or book_error


def terminal(root, ref, *, account, inst, side, decision_ms, decision_id=None):
    """Return this trade's verified close if Demo wrote one; for an entry, so whatever is not clear raises."""
    out = Path(root) / "logs" / "paper_lab"
    row, mismatch, error = _terminal(out, ref, account=account, inst=inst, side=side,
                                     decision_ms=decision_ms, decision_id=decision_id)
    if error is not None:
        raise error
    if mismatch and row is None:
        raise ValueError(mismatch)   # something is written there and nobody can say what: no entry on it
    if mismatch:
        _log.warning("%s: %s", inst, mismatch, extra={"inst_id": inst, "reason": mismatch})
    return row


def readable(root, ref):
    """Raises when Demo wrote a close for this trade that can not be read."""
    if _journal(Path(root) / "logs" / "paper_lab", ref) == {}:
        raise ValueError(f"the close Demo wrote for {ref.rsplit(':', 1)[1]} can not be read")


def closes(held, root, log):
    """Return the close reason for each held episode with a verified Demo close."""
    if not held:
        return {}
    out = Path(root) / "logs" / "paper_lab"
    book = _book(out)
    closed, seen = {}, set()
    for pair in held:
        inst = reason = None
        try:
            own, decision_id = pair
            inst = own["inst"]
            ident = live_copy.episode_id(own)
            if ident in seen:
                continue
            seen.add(ident)
            decision_ms = own["decision_ms"]
            ref = f"{Path(own['variant_id']).stem}:{decision_ms}:{inst}"
            row, mismatch, error = _terminal(out, ref, account=own["name"], inst=inst, side=own["side"],
                                             decision_ms=decision_ms, decision_id=decision_id, book=book)
            if row is not None:
                closed[ident] = row["why"]
            reason = mismatch or (str(error) if error is not None else None)
        except (OSError, sqlite3.Error, paper_book.BookError, KeyError, TypeError, ValueError, RecursionError) as error:
            reason = str(error)
        if reason is not None:
            log("RISK", "compass_exit_wait", inst_id=inst, reason=reason)
    return closed
