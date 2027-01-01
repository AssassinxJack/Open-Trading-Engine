"""Read exact Binance USDT perpetual daily rows for Compass CMOM."""

import csv
from functools import lru_cache
import io
import json
import math
import os
from pathlib import Path
import re
import zipfile
import zlib

from engine.core import runlock
from engine.learning import holdout, manifest
from engine.market import binance_candles as bc

DAY = bc.DAY_MS
PUBLICATION = "publication.json"
PUBLICATION_LOCK = "publication.lock"
SYMBOL = re.compile(r"[A-Z0-9]{1,20}USDT")
ZIP_ERRORS = (OSError, ValueError, IndexError, RuntimeError, zipfile.BadZipFile, zlib.error)


class MissingDay(ValueError):
    pass


def store(klines):
    return Path(klines).parent / "cmom_daily"


def slot_folder(klines, decision):
    return store(klines) / str(decision)


def read_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"invalid CMOM document {path.name}")
    return value


def listing_spans(listing, *, allow_unsupported=False):
    """allow_unsupported: a name or date the round cannot use leaves that coin out; otherwise it refuses the list."""
    if allow_unsupported and isinstance(listing, dict):
        listing = {coin: span for coin, span in listing.items()
                   if isinstance(span, list) and len(span) == 2 and all(type(ms) is int for ms in span) and 0 <= span[0] < span[1]}
    if not isinstance(listing, dict) or any(
        not isinstance(coin, str) or not isinstance(span, list) or len(span) != 2
        or any(type(ms) is not int for ms in span) or not 0 <= span[0] < span[1]
        for coin, span in listing.items()
    ):
        raise ValueError("CMOM needs valid Binance USDT perpetual listing dates")
    supported = {coin: span for coin, span in listing.items() if SYMBOL.fullmatch(coin)}
    if not supported or (not allow_unsupported and len(supported) != len(listing)):
        raise ValueError("CMOM needs valid Binance USDT perpetual listing dates")
    return supported


def effective_listing(klines, decision, observation):
    """Use the final exchange snapshot and dated local delistings for vanished contracts."""
    local = listing_spans(bc.listed(klines), allow_unsupported=True)
    provider = listing_spans(observation["listing"], allow_unsupported=True)
    week = decision - 60_000
    month = bc.month_ms(holdout._day(decision)[:7])
    dates = dict(provider)
    for coin, (on, off) in local.items():
        if coin not in provider:
            if on >= month or off <= month:
                continue  # ineligible for the previous month's rank
            if off > week:
                raise ValueError(f"CMOM listing {coin} vanished from exchangeInfo without an effective delivery date")
            dates[coin] = [on, off]
    return dates


def published_in_time(folder, coverage, decision):
    """Admit only a completed publication checked under the publisher's OS lock."""
    verified = coverage.get("updated_ms")
    if (coverage.get("status") != "ready" or coverage.get("decision_ms") != decision
            or coverage.get("slot_ms") != decision - 60_000 or type(verified) is not int):
        return False
    try:
        with (folder / PUBLICATION_LOCK).open("rb") as gate:
            # An empty gate is pending. Skip it even during the writer's open-to-lock interval.
            if not gate.seek(0, os.SEEK_END) or not runlock.acquire_fd(gate.fileno()):
                return False
            pin = gate.readline()
            approval = gate.read()
            if not approval.endswith(b"\n"):
                return False
            observed = json.loads(approval)
            publication = read_object(folder / PUBLICATION)
    except (OSError, ValueError):
        return False
    published = publication.get("published_ms")
    return (type(published) is int and type(observed) is int and verified <= published <= observed < decision
            and publication.get("receipt_pin") == manifest.digest(coverage)
            and pin == (manifest.digest(publication) + "\n").encode("ascii"))


def decision_listing(klines, decision, *, require_receipt=False):
    """Return the listing and the verified-time receipt metadata, if prepared."""
    folder = slot_folder(klines, decision)
    if not folder.exists():
        if require_receipt:
            raise ValueError("missing CMOM preparation receipt at 00:01 UTC")
        return listing_spans(bc.listed(klines), allow_unsupported=True), None
    observed = read_object(folder / "listing.json")
    stamp = observed.get("observed_ms")
    if type(stamp) is not int or not decision - 60_000 <= stamp < decision:
        raise ValueError("CMOM needs a fresh Monday exchangeInfo snapshot before 00:01 UTC")
    coverage = read_object(folder / "coverage.json")
    verified = coverage.get("updated_ms")
    pin = coverage.get("rank_pin")
    if (not published_in_time(folder, coverage, decision) or verified < stamp
            or not isinstance(pin, str) or len(pin) != 64):
        raise ValueError("CMOM daily preparation is incomplete at 00:01 UTC. See local CMOM coverage")
    inputs = coverage.get("inputs")
    if not isinstance(inputs, dict) or not isinstance(inputs.get("sources"), dict) or not inputs["sources"]:
        raise ValueError("invalid CMOM candle sources in preparation receipt")
    return listing_spans(inputs.get("listing")), coverage


def contenders(listing, prior, end):
    """The same whole listing days and month-open eligibility as the official rank."""
    for coin, (on, off) in sorted(listing.items()):
        start = -(-max(on, prior) // DAY) * DAY
        if start < end < off:
            yield coin, start


def _integer_stamp(value):
    if type(value) is not int and (not isinstance(value, str) or not value.isascii() or not value.isdecimal()):
        raise ValueError("noninteger kline timestamp")
    return int(value)


def candle(row, stamp):
    """The open and inclusive close must prove one complete UTC day."""
    opened, closed = _integer_stamp(row[0]), _integer_stamp(row[6])
    end = stamp + DAY
    if stamp % DAY or opened not in (stamp, stamp * 1000) or closed not in (end - 1, end * 1000 - 1):
        raise ValueError("kline does not cover the expected UTC day")
    op, close, base, quote = (float(row[i]) for i in (1, 4, 5, 7))
    if not all(map(math.isfinite, (op, close, base, quote))) or min(op, close) <= 0 or min(base, quote) < 0:
        raise ValueError("invalid prices or volumes")
    return op, close, base, quote


def archive_rows(path):
    try:
        with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as stream:
            result = {}
            for row in csv.reader(io.TextIOWrapper(stream, encoding="utf-8")):
                if row and row[0] not in ("open_time", "openTime"):
                    stamp = _integer_stamp(row[0])
                    result.setdefault(stamp // 1000 if stamp > 10**14 else stamp, []).append(row)
            return result
    except ZIP_ERRORS as error:
        raise ValueError(f"unreadable CMOM daily archive {path.name}") from error


def _archive_names(folder):
    try:
        return {path.name for path in folder.iterdir()}
    except FileNotFoundError:
        return set()


class ClosedDays:
    def __init__(self, klines, decision, archive_reader=archive_rows, *, cached_through=None, sources=None,
                 check=lambda: None):
        self.klines = Path(klines)
        self.decision = decision
        self.cached_through = cached_through
        self.sources = sources
        self.used = {}
        self.check = check
        self.archive = lru_cache(maxsize=2048)(archive_reader)
        self.cached = lru_cache(maxsize=1024)(read_object)
        self.names = lru_cache(maxsize=1024)(_archive_names)

    def __call__(self, coin, stamp):
        self.check()
        date = holdout._day(stamp)
        if not SYMBOL.fullmatch(coin) or stamp + DAY > self.decision:
            raise ValueError(f"invalid CMOM day request for {coin} on {date}")
        prefix = self.klines / coin / "1d" / f"{coin}-1d-{date[:7]}.zip"
        daily = prefix.with_name(f"{coin}-1d-{date}.zip")
        key = f"{coin}/{date}"
        try:
            if self.sources is None:
                names = self.names(prefix.parent)
                source = "month" if prefix.name in names else "day" if daily.name in names else "observed"
            else:
                # A new monthly archive must not displace a source verified before the cutoff.
                source = self.sources.get(key)
            row = None
            if source in ("month", "day"):
                path = prefix if source == "month" else daily
                rows = self.archive(path).get(stamp, ())
                if not rows:
                    raise ValueError(f"missing weekly candle inside {path.name}")
                row, = rows
            elif source == "observed" and self.cached_through is not None:
                cached = self.cached(store(self.klines) / coin / f"{date[:7]}.json").get(str(stamp))
                if cached is not None:
                    observed, candidate = cached
                    if type(observed) is not int or observed < stamp + DAY:
                        raise ValueError("invalid Binance observation time")
                    if observed <= self.cached_through and observed < self.decision:
                        row = candidate
            if row is not None:
                value = candle(row, stamp)
                self.used[key] = source
                return value
        except (OSError, TypeError, ValueError, IndexError, OverflowError) as error:
            raise ValueError(f"invalid weekly candle for {coin} on {date} ({error})") from error
        raise MissingDay(f"missing weekly candle archive for {coin} on {date}")
