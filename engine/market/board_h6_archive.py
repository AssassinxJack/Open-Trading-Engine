"""Read and validate the Board H.6 archive shared by model inputs and publication."""

import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Context, Decimal, DecimalException, localcontext

ATTRIBUTION = "Board of Governors of the Federal Reserve System, H.6 Money Stock Measures, Table 1"
ARCHIVE = "us_board_h6.json"
START = date(2019, 12, 1)
MONTHLY_START = date(2021, 2, 23)
_PARSE_ERRORS = (ValueError, KeyError, TypeError, AttributeError)


def months(start, end):
    current = start.replace(day=1)
    while current <= end:
        yield current
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)


def release_url(day):
    return f"https://www.federalreserve.gov/releases/h6/{day:%Y%m%d}/"


def eligible_at(day):
    return datetime.combine(day + timedelta(days=1), datetime.min.time(), timezone.utc)


def yoy_pct(latest, base):
    try:
        with localcontext(Context(prec=32)):
            return ((latest / base - 1) * 100).quantize(Decimal("0.00000001"))
    except DecimalException as exc:
        raise ValueError("Board H.6 YoY is outside the supported numeric range") from exc


def prior_month(day):
    return (day.replace(day=1) - timedelta(days=1)).replace(day=1)


def expected_observation_month(day):
    # Earlier weekly issues could still report the same monthly level in the next month.
    if day >= MONTHLY_START:
        return prior_month(day)
    return None


def validate_months(day, levels):
    numeric = {}
    for month, value in levels.items():
        observed = date.fromisoformat(month + "-01")
        if observed.isoformat()[:7] != month or observed >= day.replace(day=1):
            raise ValueError(f"Invalid Board H.6 monthly level for {month}")
        if value is not None:
            try:
                level = float(value) if type(value) in (int, float, Decimal) else math.nan
            except OverflowError:
                level = math.inf
            if not 0 < level < math.inf:
                raise ValueError(f"Invalid Board H.6 monthly level for {month}")
            numeric[month] = level
    latest = date.fromisoformat(max(levels) + "-01")
    expected = expected_observation_month(day)
    if expected and latest != expected:
        raise ValueError(f"Expected M2 observation month {expected:%Y-%m}, found {latest:%Y-%m}")
    if expected is None and latest < prior_month(prior_month(day)):
        raise ValueError(f"Stale M2 observation month {latest:%Y-%m} for weekly release {day}")
    base = latest.replace(year=latest.year - 1)
    missing = [month.strftime("%Y-%m") for month in months(base, latest)
               if levels.get(month.strftime("%Y-%m")) is None]
    if missing:
        raise ValueError(f"Incomplete 13-month M2 window: {', '.join(missing)}")
    # Validate what JSON and model readers will receive, including rounding on conversion to float.
    yoy_pct(Decimal(str(numeric[latest.isoformat()[:7]])), Decimal(str(numeric[base.isoformat()[:7]])))
    return base


def parse_archive(body):
    archive = json.loads(body)
    if archive["schema"] != 1 or archive["source"] != ATTRIBUTION:
        raise ValueError("Unexpected Board H.6 archive schema or attribution")
    releases = archive["releases"]
    for stamp, item in releases.items():
        day = date.fromisoformat(stamp)
        if (stamp != day.isoformat() or day < START or item["url"] != release_url(day)
                or datetime.fromisoformat(item["gate"]) != eligible_at(day)):
            raise ValueError("Invalid Board H.6 release identity")
        digest, levels = item["sha256"], item["months"]
        if not isinstance(levels, dict) or (digest is None) != (not levels):
            raise ValueError("Invalid Board H.6 release payload")
        if digest is not None and not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("Invalid Board H.6 release checksum")
        if levels:
            try:
                validate_months(day, levels)
            except ValueError as exc:
                raise ValueError(f"Release {stamp}: {exc}") from exc
    return releases


def validate_archive(path):
    body = path.read_bytes()
    try:
        return parse_archive(body)
    except _PARSE_ERRORS as exc:
        raise ValueError(f"Invalid Board H.6 archive at {path}: {exc}") from exc


def read_archive(path):
    try:
        return validate_archive(path)
    except FileNotFoundError:
        return {}
