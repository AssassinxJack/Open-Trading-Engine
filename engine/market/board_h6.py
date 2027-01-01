"""Incrementally stage the Federal Reserve Board's dated H.6 M2 releases."""

import argparse
import csv
import io
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path

from engine.core.state import atomic_output, atomic_write
from engine.market.board_h6_archive import (
    ARCHIVE, ATTRIBUTION, START, eligible_at, expected_observation_month, months, parse_archive,
    prior_month, read_archive, release_url, validate_archive, validate_months, yoy_pct,
)
from engine.market.board_h6_table import extract_release
from engine.market.board_h6_sources import (
    INDEX, PARSE_ERRORS, BoardClient, SourceStore, calendar_dates, calendar_url, index_dates, sha256,
)

STORE = "board_sources.sqlite3"
MANIFEST = "coverage.json"
UPDATE_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, sqlite3.Error)
RELEASE_FIELDS = (
    "release_date", "available_at_utc", "latest_observation_month", "m2_sa_usd_billions",
    "latest_estimated", "yoy_base_month", "m2_yoy_pct", "missing_yoy_months",
    "published_monthly_rows", "source_url", "source_sha256",
)
OBSERVATION_FIELDS = (
    "release_date", "available_at_utc", "observation_month", "m2_sa_usd_billions",
    "estimated", "published_cell", "table_row_id", "source_url", "source_sha256",
)


def current_day():
    return datetime.now(timezone.utc).date()


def describe(source, parser):
    if source is None:
        return "not_cached", None, None
    if source.status != 200:
        return f"http_{source.status}", None, None
    try:
        return "ok", parser(source.body), None
    except PARSE_ERRORS as exc:
        return "parse_failed", None, str(exc)


def discover(load, as_of):
    source = load(INDEX, "index", index_dates)
    status, indexed, error = describe(source, index_dates)
    index = {"status": status, "error": error, "source": source.provenance() if source else None}
    calendars = []
    scheduled = set()
    previous_month = prior_month(as_of)
    for month in months(START, as_of):
        url = calendar_url(month)
        fallback = calendar_url(month, numeric=True)
        role = "current_calendar" if month >= previous_month else "calendar"
        validate = partial(calendar_dates, month=month)
        source = load(url, role, validate, fallback=fallback)
        attempts = [{"url": url, "source": source.provenance() if source else None}]
        if source and source.status in {404, 410}:
            url = fallback
            source = load(url, role, validate)
            attempts.append({"url": url, "source": source.provenance() if source else None})
        status, days, error = describe(source, validate)
        scheduled.update(days or set())
        calendars.append({
            "month": month.strftime("%Y-%m"),
            "url": url,
            "status": status,
            "error": error,
            "scheduled_dates": sorted(day.isoformat() for day in days or set()),
            "attempts": attempts,
        })
    return indexed or set(), scheduled, index, calendars


def csv_bytes(fields, rows):
    with io.StringIO(newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue().encode("utf-8")


def checked_release(body, day, known):
    observations = extract_release(body, day)
    levels = {obs.month.strftime("%Y-%m"): obs.value for obs in observations}
    base = validate_months(day, levels)
    lost = [month for month, value in known.items()
            if month not in levels or (value is not None and levels[month] is None)]
    if lost:
        raise ValueError(f"Previously verified M2 records missing: {', '.join(lost)}")
    # The published CSV retains the precision of the original cells.
    return observations, base, yoy_pct(observations[-1].value, levels[base.isoformat()[:7]])


def render(load, as_of, *, previous=None):
    previous = previous or {}
    indexed, scheduled, index, calendars = discover(load, as_of)
    release_rows, observation_rows, outcomes = [], [], []
    latest_months, available_months = set(), set()
    remembered = {date.fromisoformat(stamp) for stamp in previous}
    candidates = sorted(day for day in indexed | scheduled | remembered if START <= day.replace(day=1) <= as_of)
    last_expected_month = None
    for day in candidates:
        gate = eligible_at(day)
        url = release_url(day)
        confirmed = {"in_h6_archive_index": day in indexed, "in_board_calendar": day in scheduled}
        key = {"release_date": day.isoformat(), "available_at_utc": gate.isoformat().replace("+00:00", "Z")}
        outcome = {**key, **confirmed, "url": url, "status": "pending", "source": None, "error": None}
        outcomes.append(outcome)
        if gate.date() > as_of:
            if day == as_of:
                outcome["status"] = "awaiting_utc_gate"
            continue
        last_expected_month = expected_observation_month(day)
        known = previous.get(key["release_date"], {}).get("months", {})
        validate = partial(checked_release, day=day, known=known)
        source = load(url, "release", validate)
        status, release, error = describe(source, validate)
        outcome.update(status=status, source=source.provenance() if source else None, error=error)
        if release is None:
            continue
        observations, base, yoy = release
        latest = observations[-1]
        outcome["latest_observation_month"] = latest.month.strftime("%Y-%m")
        outcome["missing_yoy_months"] = []
        evidence = {**key, "source_url": source.url, "source_sha256": source.digest}
        latest_months.add(latest.month)
        release_rows.append({
            **evidence,
            "latest_observation_month": latest.month.strftime("%Y-%m"),
            "m2_sa_usd_billions": latest.value,
            "latest_estimated": str(latest.estimated).lower(),
            "yoy_base_month": base.strftime("%Y-%m"),
            "m2_yoy_pct": yoy,
            "missing_yoy_months": "",
            "published_monthly_rows": len(observations),
        })
        for obs in observations:
            if obs.value is not None:
                available_months.add(obs.month)
            observation_rows.append({
                **evidence,
                "observation_month": obs.month.strftime("%Y-%m"),
                "m2_sa_usd_billions": obs.value,
                "estimated": str(obs.estimated).lower(),
                "published_cell": obs.published_text,
                "table_row_id": obs.table_row_id,
            })

    reference_end = max(latest_months | ({last_expected_month} if last_expected_month else set()), default=None)
    reference_months = list(months(START, reference_end)) if reference_end else []
    release_counts = Counter(entry["status"] for entry in outcomes)
    data = {
        "m2_releases.csv": csv_bytes(RELEASE_FIELDS, release_rows),
        "m2_observations.csv": csv_bytes(OBSERVATION_FIELDS, observation_rows),
    }
    manifest = {
        "schema_version": 1,
        "source_attribution": ATTRIBUTION,
        "as_of_utc_date": as_of.isoformat(),
        "first_release_month": START.strftime("%Y-%m"),
        "archive_index_url": INDEX,
        "archive_index": index,
        "independent_board_calendars": calendars,
        "release_status_counts": dict(sorted(release_counts.items())),
        "releases_with_yoy": sum(row["m2_yoy_pct"] is not None for row in release_rows),
        "monthly_observation_rows": len(observation_rows),
        "first_eligible_release": release_rows[0]["release_date"] if release_rows else None,
        "last_eligible_release": release_rows[-1]["release_date"] if release_rows else None,
        "latest_observation_month": max(latest_months).strftime("%Y-%m") if latest_months else None,
        "reference_gap_check_through": reference_end.strftime("%Y-%m") if reference_end else None,
        "months_absent_from_all_vintages": [
            month.strftime("%Y-%m") for month in reference_months if month not in available_months
        ],
        "months_absent_as_latest_observation": [
            month.strftime("%Y-%m") for month in reference_months if month not in latest_months
        ],
        "release_dates": outcomes,
        "files": {name: {"sha256": sha256(body), "bytes": len(body)} for name, body in data.items()},
    }
    data[MANIFEST] = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return manifest, data


@contextmanager
def writer_lock(path):
    # Operating system locks are released if the process exits mid-download.
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is updating this H.6 directory") from exc
        yield


def verify(output, store):
    pinned = json.loads((output / MANIFEST).read_bytes())
    catalog = {pinned["archive_index_url"]: pinned["archive_index"]["source"]}
    for entry in pinned["release_dates"]:
        catalog[entry["url"]] = entry["source"]
    for entry in pinned["independent_board_calendars"]:
        for attempt in entry["attempts"]:
            catalog[attempt["url"]] = attempt["source"]

    def load_pinned(url, _role, _validate, *, fallback=None):
        metadata = catalog[url]
        if metadata is None:
            return None
        source = store.load(id=metadata["cache_id"])
        if source is None or source.url != url or source.provenance() != metadata:
            raise ValueError(f"Cached provenance mismatch for {url}")
        return source

    manifest, rebuilt = render(load_pinned, date.fromisoformat(pinned["as_of_utc_date"]))
    for name, body in rebuilt.items():
        if (output / name).read_bytes() != body:
            raise ValueError(f"{name} does not match the checksummed Board sources")
    return manifest, rebuilt


def result_status(manifest):
    date_status = manifest["release_status_counts"]
    dates_ok = date_status.get("ok", 0)
    calendar_gaps = sum(row["status"] != "ok" for row in manifest["independent_board_calendars"])
    missing = [
        row for row in manifest["release_dates"]
        if row["status"] not in {"ok", "pending", "awaiting_utc_gate"}
    ]
    print(f"{dates_ok} dated releases, {manifest['releases_with_yoy']} with YoY, "
          f"{manifest['monthly_observation_rows']} monthly rows, "
          f"{len(missing)} unresolved eligible dates, {calendar_gaps} calendar gaps")
    return 2 if (
        not dates_ok or missing or calendar_gaps or manifest["archive_index"]["status"] != "ok"
        or manifest["months_absent_as_latest_observation"] or manifest["months_absent_from_all_vintages"]
        or manifest["releases_with_yoy"] != dates_ok
    ) else 0


def engine_archive(manifest, files):
    """Keep the printed months and source evidence together in one atomic model input."""
    releases = {}
    for row in manifest["release_dates"]:
        source = row["source"]
        releases[row["release_date"]] = {
            "gate": row["available_at_utc"], "url": row["url"],
            "sha256": source["sha256"] if row["status"] == "ok" else None, "months": {},
        }
    for row in csv.DictReader(io.StringIO(files["m2_observations.csv"].decode("utf-8"))):
        value = row["m2_sa_usd_billions"]
        releases[row["release_date"]]["months"][row["observation_month"]] = float(value) if value else None
    return {"schema": 1, "source": ATTRIBUTION, "releases": releases}


def publish_archive(folder, archive):
    body = (json.dumps(archive, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    parse_archive(body)
    path = folder / ARCHIVE
    if not path.is_file() or path.read_bytes() != body:
        atomic_write(path, body)


def stage(data, seed):
    """Verify all exported bytes against the original Board responses before installing the seed."""
    folder = Path(data) / "m2"
    seed = Path(seed)
    with SourceStore(seed / STORE, readonly=True) as store:
        manifest, files = verify(seed / "output", store)
    if result_status(manifest):
        raise ValueError("Board H.6 seed has incomplete coverage")
    archive = engine_archive(manifest, files)
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder / ".board_h6.lock"):
        previous = read_archive(folder / ARCHIVE)
        # A seed staged by older code may only be missing its pending dates.
        existing_seed = {stamp: item for stamp, item in archive["releases"].items()
                         if item["sha256"] or stamp in previous}
        if previous and previous != existing_seed:
            raise ValueError("Board H.6 seed would overwrite an existing archive")
        target = folder / STORE
        if not target.exists():
            with atomic_output(target) as pending:
                shutil.copyfile(seed / STORE, pending)
                # Check the copied database before either file enters the active directory.
                with SourceStore(pending, readonly=True) as store:
                    verify(seed / "output", store)
        else:
            with SourceStore(target, readonly=True) as store:
                verify(seed / "output", store)
        publish_archive(folder, archive)
    return manifest


def refresh(data, *, as_of=None, recheck=None):
    """Adds what is new. On a new PC there is no file yet: then it takes every release since START, a few minutes."""
    folder = Path(data) / "m2"
    as_of = as_of or current_day()
    if not START <= as_of <= current_day() or (recheck and not START <= recheck < as_of):
        raise ValueError("Board H.6 refresh dates are outside eligible coverage")
    folder.mkdir(parents=True, exist_ok=True)
    with writer_lock(folder / ".board_h6.lock"):
        previous = read_archive(folder / ARCHIVE)
        return _refresh_archive(folder, previous, as_of, recheck)


def _refresh_archive(folder, previous, as_of, recheck):
    with SourceStore(folder / STORE) as store:
        latest = max((stamp for stamp, item in previous.items() if item["sha256"]), default="")
        rechecks = {release_url(day) for day in (date.fromisoformat(latest) if latest else None, recheck) if day}
        client = BoardClient(store, 1.25)
        failure = None

        def load(url, role, validate, *, fallback=None):
            nonlocal failure
            refresh = role in {"index", "current_calendar"} or url in rechecks
            if failure is None:
                try:
                    return client.get(url, refresh=refresh, fallback=fallback, validate=validate)
                except (RuntimeError, ValueError, OSError) as exc:
                    failure = exc
                    if role == "release":
                        return None
            return store.load_cached(url, successful=True, validate=validate)

        manifest, files = render(load, as_of, previous=previous)
        archive = engine_archive(manifest, files)
        offered = archive["releases"]
        # A failed or truncated source fetch cannot erase an already verified release.
        for stamp, item in previous.items():
            if not offered.get(stamp, {}).get("sha256"):
                offered[stamp] = item
        if offered:
            publish_archive(folder, archive)
        if failure is not None:
            raise RuntimeError(f"Board H.6 refresh failed: {failure}") from failure
        index = manifest["archive_index"]
        if index["status"] != "ok":
            raise ValueError(f"Board H.6 date index could not be validated: {_source_error(index)}")
        rejected = []
        for row in manifest["release_dates"]:
            stamp, status = row["release_date"], row["status"]
            verified = bool(previous.get(stamp, {}).get("sha256"))
            missing = status in {"http_404", "http_410"}
            if status == "parse_failed" or (status.startswith("http_") and (verified or not missing)):
                rejected.append(f"{stamp}: {_source_error(row)}")
        if rejected:
            raise ValueError(f"Board H.6 release refresh failed ({', '.join(rejected)})")
        saved = [stamp for stamp, item in offered.items() if item["sha256"]]
        gaps = sum(not item["sha256"] and date.fromisoformat(stamp) < as_of for stamp, item in offered.items())
        calendar_gaps = [f"{row['month']}: {_source_error(row)}"
                         for row in manifest["independent_board_calendars"] if row["status"] != "ok"]
        if gaps or calendar_gaps or not saved:
            detail = f" ({', '.join(calendar_gaps)})" if calendar_gaps else ""
            raise ValueError(f"Board H.6 refresh incomplete: {gaps} missing, {len(calendar_gaps)} calendar gaps{detail}")
        return f"{len(saved)} Board H.6 releases saved, newest {max(saved)}"


def _source_error(row):
    status = row["status"]
    if status.startswith("http_"):
        return "HTTP " + status.removeprefix("http_")
    return row["error"] or status.replace("_", " ")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    operation = cli.add_mutually_exclusive_group(required=True)
    operation.add_argument("--stage", type=Path, metavar="QA_BOARD_H6")
    operation.add_argument("--update", action="store_true")
    operation.add_argument("--validate-archive", action="store_true", help="check the local archive without writing")
    cli.add_argument("--recheck", type=date.fromisoformat, help="also refetch this eligible dated release")
    args = cli.parse_args(argv)
    if args.recheck and not args.update:
        cli.error("--recheck requires --update")
    try:
        if args.stage:
            stage(args.data, args.stage)
        elif args.validate_archive:
            releases = validate_archive(args.data / "m2" / ARCHIVE)
            verified = sum(item["sha256"] is not None for item in releases.values())
            print(f"Valid Board H.6 archive with {verified} filled releases and {len(releases) - verified} pending dates")
        else:
            print(refresh(args.data, recheck=args.recheck))
        return 0
    except UPDATE_ERRORS as exc:
        print(f"Board H.6: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
