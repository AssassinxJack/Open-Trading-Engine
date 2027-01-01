"""Offline OKX funding input for the B437 paired exam."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation


_SWAP = re.compile(r"[A-Z0-9]+-USDT-SWAP")
_MONTH = re.compile(r"[0-9]{4}-(?:0[1-9]|1[0-2])")
_ARCHIVE_TZ = timezone(timedelta(hours=8))
_HEADER = ["instrument_name", "funding_rate", "funding_time"]


def _month(inst, label, zone=timezone.utc):
    if not _SWAP.fullmatch(inst) or not _MONTH.fullmatch(label):
        raise ValueError("expected an exact OKX USDT swap and YYYY-MM")
    year, month = map(int, label.split("-"))
    start = datetime(year, month, 1, tzinfo=zone)
    stop = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=zone)
    return int(start.timestamp()) * 1000, int(stop.timestamp()) * 1000


def _stamp(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer timestamp or revision")
    return value


def _wire_time(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{13}", value):
        raise ValueError("expected an OKX millisecond timestamp")
    return int(value)


def _decimal(value):
    if type(value) not in (int, float, str, Decimal):
        raise ValueError("invalid funding number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("invalid funding number") from error
    if not number.is_finite():
        raise ValueError("nonfinite funding number")
    return number


def _paired_number(value):
    number = float(value)
    if not math.isfinite(number) or (value and not number):
        raise ValueError("funding number is out of paired-exam range")
    return number


def _store(rows, key, value, context):
    if key in rows and value != rows[key]:
        raise ValueError(f"conflicting {context} at {key}")
    rows[key] = value


def archive_rates(raw, inst, label, sha256):
    """Read pinned OKX module 3 ZIP bytes. Return reported rates by nominal time."""
    start, stop = _month(inst, label, _ARCHIVE_TZ)
    if hashlib.sha256(raw).hexdigest() != sha256.lower():
        raise ValueError(f"{inst} {label}: funding archive differs from its pin")
    filename = f"{inst}-fundingrates-{label}.csv"
    rates = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.namelist() != [filename]:
            raise ValueError(f"{inst} {label}: unexpected funding archive member")
        with archive.open(filename) as member, io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            if next(rows, None) != _HEADER:
                raise ValueError(f"{inst} {label}: unsupported funding archive header")
            for identity, rate, at in rows:
                at = _wire_time(at)
                if identity != inst or not start <= at < stop:
                    raise ValueError(f"{inst} {label}: row identity or UTC+8 month mismatch at {at}")
                _store(rates, at, _decimal(rate), "archive rate")
    return rates


def history_rates(rows, inst):
    """Read public funding-rate-history rows. An empty realizedRate is unknown."""
    if not _SWAP.fullmatch(inst):
        raise ValueError("expected an exact OKX USDT swap")
    rates = {}
    for row in rows:
        if row["instId"] != inst:
            raise ValueError(f"{inst}: funding history identity mismatch")
        at, rate = _wire_time(row["fundingTime"]), row["realizedRate"]
        _store(rates, at, None if rate in ("", None) else _decimal(rate), "history rate")
    return rates


def _publications(rows, charges, end):
    versions = defaultdict(dict)
    for observed, charged, revision, mark, rate in rows:
        observed, charged, revision = _stamp(observed), _stamp(charged), _stamp(revision)
        if charged not in charges or not charged <= observed < end:
            raise ValueError(f"publication without a verified assessment or outside observation coverage at {charged}")
        rate = _decimal(rate)
        mark = None if mark is None else _decimal(mark)
        if (mark is None and rate) or (mark is not None and mark <= 0):
            raise ValueError(f"exact funding charge mark missing or invalid at {charged}")
        _store(versions[charged], revision, (observed, mark, rate), f"publication for {charged}, revision")
    for charged in sorted(charges):
        known = versions[charged]
        if not known:
            raise ValueError(f"settled rate, first observation and revision history unavailable at {charged}")
        last = charged - 1
        for expected, revision in enumerate(sorted(known)):
            observed, mark, rate = known[revision]
            if revision != expected or observed <= last:
                raise ValueError(f"missing or out-of-order funding revision at {charged}")
            last = observed
            yield [observed, charged, revision, mark, rate]


def verify_month(inst, month, *, observed_before, window=None, reports=(), schedule=None, observations=None):
    """Return one UTC coin-month's paired history rows, or named gaps.

    The producer independently verifies and pins schedule and observation sources.
    Schedule rows are [nominal_ms, actual_ms], including mapped boundary events.
    Observations cover revisions strictly before their exclusive end_ms.
    """
    lo, hi = _month(inst, month)
    start, stop = (lo, hi) if window is None else map(_stamp, window)
    if not lo <= start < stop <= hi or _stamp(observed_before) < stop:
        raise ValueError("invalid UTC funding verification window")
    status = {"instrument": inst, "month": month, "window": [start, stop], "ledger": None, "gaps": []}
    missing = []
    if schedule is None:
        missing.append("complete actual assessment schedule unverified")
    if observations is None:
        missing.append("exact charge marks and settled observation/revision history unverified")
    if missing:
        status["gaps"] = [f"{inst} {month}: {gap}" for gap in missing]
        return status

    try:
        if schedule["inst"] != inst or tuple(schedule["window"]) != (start, stop) or observations["inst"] != inst:
            raise ValueError("evidence does not attest the requested swap and UTC window")
        observed_end = _stamp(observations["end_ms"])
        if observed_end < observed_before:
            raise ValueError("observation and revision coverage ends before the required cutoff")
        actual = {}
        for nominal, charged in schedule["rows"]:
            nominal, charged = _stamp(nominal), _stamp(charged)
            if charged < nominal or not (start <= nominal < stop or start <= charged < stop):
                raise ValueError(f"assessment outside the verified schedule at {charged}")
            _store(actual, nominal, charged, "actual assessment")
        if len(set(actual.values())) != len(actual):
            raise ValueError("multiple nominal slots for one actual assessment")
        charges = {charged for charged in actual.values() if start <= charged < stop}
        publications = list(_publications(observations["rows"], charges, observed_end))
        observed_rates = defaultdict(set)
        for _, charged, _, _, rate in publications:
            observed_rates[charged].add(rate)
        for group in reports:
            for nominal, rate in group.items():
                charged = actual.get(nominal)
                if start <= nominal < stop and charged is None:
                    raise ValueError(f"reported funding outside the verified schedule at {nominal}")
                if charged in charges and rate is not None and rate not in observed_rates[charged]:
                    raise ValueError(f"reported rate has no matching witnessed version at {nominal}")
        posts = []
        for observed, charged, revision, mark, rate in sorted(publications):
            if observed < observed_before:
                rate = _paired_number(rate)
                mark = None if mark is None else _paired_number(mark)
                if mark is not None:
                    cash = mark * rate
                    if not math.isfinite(cash) or (rate and not cash):
                        raise ValueError(f"funding cash is out of paired-exam range at {charged}")
                posts.append([observed, charged, revision, mark, rate])
        status["ledger"] = {"charges": sorted(charges), "posts": posts}
    except (KeyError, TypeError, ValueError) as error:
        status["gaps"].append(f"{inst} {month}: {error}")
    return status
