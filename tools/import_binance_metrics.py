"""Stage missing Binance USD-M daily metrics from a checked local export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from dashboard import data_input as inbox
from engine.learning.compass_inputs import _day_ms, archive_folder
from engine.market import extra_inputs as xi
from engine.market.download_binance import METRICS


FIELDS = ("symbol", "date_utc", "archive_path", "sha256", "zip_bytes")
DAILY_NAME = re.compile(r"([A-Z0-9]{1,30}USDT)-metrics-(\d{4}-\d{2}-\d{2})\.zip")
RELEASE_BYTES = 1 << 30


def _day(text):
    day = date.fromisoformat(text)
    if day.isoformat() != text:
        raise ValueError("expected YYYY-MM-DD")
    return day


def _plain(root, path):
    if ".." in path.parts or not path.is_relative_to(root):
        raise inbox.Bad("path is outside its input or staging folder")
    inbox._plain(root, path)


def _root(path):
    path = path.absolute()
    _plain(Path(path.anchor), path)
    return path


def _source(archives, recorded, name):
    path = Path(recorded)
    if not path.anchor:
        parent = archives.parent if path.parts[:1] == (archives.name,) else archives
        path = parent / path
    if path.name != name:
        raise inbox.Bad("archive filename does not match the coin, day and type")
    _plain(archives, path)
    return path


def _existing(root, path, size, digest):
    _plain(root, path)
    if not path.exists():
        return False
    if path.is_file() and path.stat().st_size == size and inbox._digest(path) == digest:
        return True
    raise FileExistsError(f"different file already present at {path}")


def _stage(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete copy. link() refuses an existing name on Windows and POSIX.
    with NamedTemporaryFile(dir=target.parent, suffix=".draft", delete_on_close=False) as draft:
        draft.write(content)
        draft.flush()
        os.fsync(draft.fileno())
        draft.close()
        os.link(draft.name, target)


def _check_archive(content, target, symbol, start):
    spec = {"target": target, "symbol": symbol, "kind": METRICS, "start": start, "end": start + xi.DAY}
    inbox._check_rows(io.BytesIO(content), spec)


def release_files(desk, staged, expected):
    """Validate the offline additions and bind the release to their sorted paths and hashes."""
    desk, staged = map(_root, (desk, staged))
    if not staged.is_dir() or staged.is_relative_to(desk) or desk.is_relative_to(staged):
        raise inbox.Bad("use a staging folder separate from the desk")
    data = desk / "data"
    _plain(desk, data)
    if inbox.shadows(desk):
        raise inbox.Bad("move shadow data folders out of the desk inbox before installing metrics")
    folder = staged / METRICS
    _plain(staged, folder)
    inventory, additions, total = hashlib.sha256(), {}, 0
    found = False
    for coin in sorted(folder.iterdir()):
        _plain(staged, coin)
        if not coin.is_dir() or not re.fullmatch(r"[A-Z0-9]{1,30}USDT", coin.name):
            raise inbox.Bad(f"unexpected staging entry: {coin.name}")
        for path in sorted(coin.iterdir()):
            _plain(staged, path)
            name = DAILY_NAME.fullmatch(path.name)
            if not name or name[1] != coin.name or not path.is_file():
                raise inbox.Bad(f"unexpected staged ZIP: {path.name}")
            day = _day(name[2])
            start = _day_ms(day.isoformat())
            if day.year < 2020 or start + xi.DAY + xi.PUBLISHED_AFTER > time.time() * 1000:
                raise inbox.Bad(f"staged ZIP is outside closed 2020+ days: {path.name}")
            with path.open("rb") as archive:
                body = archive.read(inbox.BIG + 1)
            total += len(body)
            if not 0 < len(body) <= inbox.BIG or total > RELEASE_BYTES:
                raise inbox.Bad("the staged metrics exceed the release byte limit")
            target = archive_folder(data, name[1], METRICS) / path.name
            _check_archive(body, target, name[1], start)
            sha = hashlib.sha256(body).hexdigest()
            inventory.update(f"{path.relative_to(staged).as_posix()} {sha}\n".encode("ascii"))
            found = True
            if not _existing(data, target, len(body), sha):
                additions[target.relative_to(desk).as_posix()] = body
    if not found:
        raise inbox.Bad("the metrics stage is empty")
    actual = inventory.hexdigest()
    if expected is not None and actual != expected:
        raise inbox.Bad(f"staged metrics SHA-256 differs: {actual}")
    if additions and shutil.disk_usage(desk).free < 60 * 10**9 + total:
        raise inbox.Bad("insufficient space above the 60 GB desk reserve")
    return additions, actual


def _inspect(data, staged, archives, row, write, now_ms):
    symbol, day, recorded, digest, size_text = row
    if not (recorded or digest) and size_text in ("", "0"):
        return "missing", "no archive in the export"
    if not (recorded and re.fullmatch(r"[a-fA-F0-9]{64}", digest) and size_text.isascii() and size_text.isdecimal()):
        raise inbox.Bad("archive path, SHA-256 or byte count is missing or invalid")
    digest = digest.lower()
    size = int(size_text)
    if not 0 < size <= inbox.BIG:
        raise inbox.Bad("archive size is outside the ZIP limit")
    start = _day_ms(day)
    end = start + xi.DAY
    if now_ms < end + xi.PUBLISHED_AFTER:
        return "deferred", "the UTC day and publication delay have not elapsed"

    name = f"{symbol}-{METRICS}-{day}.zip"
    src = _source(archives, recorded, name)
    baseline = archive_folder(data, symbol, METRICS) / name
    target = staged / METRICS / symbol / name
    present = _existing(data, baseline, size, digest)
    staged_already = _existing(staged, target, size, digest)
    if present or staged_already:
        return "known", "already in the baseline" if present else "already staged"
    if not src.is_file():
        return "missing", "the pinned ZIP is absent"
    with src.open("rb") as archive:
        content = archive.read(size + 1)
    if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
        raise inbox.Bad("ZIP differs from the manifest byte count or SHA-256")
    _check_archive(content, target, symbol, start)
    if write:
        _plain(staged, target)
        try:
            _stage(target, content)
        except FileExistsError:
            if _existing(staged, target, size, digest):
                return "known", "already staged"
            raise
        return "staged", ""
    return "ready", ""


def intake(manifest, data, staged, start, through, *, write=False, now=None):
    """Report one outcome per manifest row in scope. Read the baseline without changing its inputs."""
    manifest, data, staged = map(_root, (manifest, data, staged))
    if manifest.name != "manifest.csv":
        raise inbox.Bad("expected the export manifest.csv")
    archives = _root(manifest.parent / "archives")
    if any(staged.is_relative_to(root) or root.is_relative_to(staged) for root in (data, manifest.parent)):
        raise inbox.Bad("staging must be separate from the baseline and export")
    if staged.exists() and not staged.is_dir():
        raise inbox.Bad("the staging path is not a directory")
    if not data.is_dir():
        raise inbox.Bad("the baseline data directory does not exist")
    first, last = _day(start), _day(through)
    if first > last:
        raise inbox.Bad("start is after through")
    now_ms = (time.time() if now is None else now) * 1000

    rows = []
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        fields = reader.fieldnames or []
        if any(fields.count(field) != 1 for field in FIELDS):
            raise inbox.Bad("the manifest does not have one of each required column")
        for record in reader:
            try:
                day = _day(record["date_utc"] or "")
                if not first <= day <= last:
                    continue
                symbol = record["symbol"] or ""
                if not re.fullmatch(r"[A-Z0-9]{1,30}USDT", symbol):
                    raise ValueError("invalid Binance USD-M USDT symbol")
            except ValueError as error:
                yield f"line {reader.line_num}", "", "invalid", str(error)
                continue
            rows.append(tuple(record[field] or "" for field in FIELDS))

    counts = Counter(row[:2] for row in rows)
    for row in rows:
        symbol, day = row[:2]
        try:
            if counts[(symbol, day)] != 1:
                raise FileExistsError("duplicate coin/day in the manifest")
            status, reason = _inspect(data, staged, archives, row, write, now_ms)
        except FileExistsError as error:
            status, reason = "conflict", str(error)
        except FileNotFoundError:
            status, reason = "missing", "a required file disappeared during the check"
        except (ValueError, OSError, OverflowError) as error:
            status, reason = "invalid", str(error)
        yield symbol, day, status, reason


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="export manifest beside its archives folder")
    parser.add_argument("--baseline", type=Path, required=True, help="read-only data directory to check for existing ZIPs")
    parser.add_argument("--stage", type=Path, required=True, help="separate offline output directory")
    parser.add_argument("--start", required=True, help="first eligible UTC day, YYYY-MM-DD")
    parser.add_argument("--through", required=True, help="last eligible UTC day, YYYY-MM-DD")
    parser.add_argument("--write", action="store_true", help="stage the verified missing ZIPs. Default is dry check")
    args = parser.parse_args()
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(("symbol", "date_utc", "status", "reason"))
    try:
        report.writerows(intake(args.manifest, args.baseline, args.stage, args.start, args.through, write=args.write))
    except (ValueError, OSError, csv.Error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
