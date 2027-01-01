"""Owner-enabled Binance daily preparation from the dashboard's market download scheduler."""

from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import tempfile
from threading import Lock
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from xml.etree import ElementTree

from engine.core import runlock, state
from engine.learning import compass_cmom, holdout, manifest
from engine.market import binance_candles as bc, cmom_daily as daily, download_binance as binance
from engine.strategies import cmom

PREFETCH_MS = 15 * cmom.M1
PREFETCH_BUDGET_MS = 25_000
FINISH_BUFFER_MS = 8_000
PACE_S = 0.2
MAX_IN_FLIGHT = 6
BACKOFF_MS = 10 * cmom.M1
KLINES = binance.FAPI_INFO.replace("/exchangeInfo", "/klines")


def now_ms():
    return int(time.time() * 1000)


def schedule(now):
    """Sunday prefetch slots, then Monday's single bounded close refresh."""
    week = cmom.MONDAY + (now - cmom.MONDAY) // cmom.WEEK * cmom.WEEK
    if now < week + cmom.DELAY:
        return week, week, week + cmom.DELAY - FINISH_BUFFER_MS
    week += cmom.WEEK
    if now >= week - cmom.DAY:
        slot = now // PREFETCH_MS * PREFETCH_MS
        return week, slot, min(week, now + PREFETCH_BUDGET_MS)
    return None


def coverage_status(klines, now):
    week = cmom.MONDAY + (now + cmom.DAY - cmom.MONDAY) // cmom.WEEK * cmom.WEEK
    decision = week + cmom.DELAY
    folder = daily.slot_folder(klines, decision)
    coverage = daily.read_object(folder / "coverage.json")
    if coverage.get("status") == "ready" and not daily.published_in_time(folder, coverage, decision):
        coverage["status"] = "running"
    coverage.pop("inputs", None)
    if now >= decision and (coverage.get("slot_ms") != week or coverage.get("status") == "running"):
        status = "missed Monday cutoff"
    else:
        status = coverage.get("status", "waiting for Sunday prefetch")
    return {**coverage, "decision_ms": decision, "status": status}


class Requests:
    def __init__(self, opener, clock, deadline, stopped, retry_ms):
        self.opener, self.clock, self.deadline, self.stopped = opener, clock, deadline, stopped
        self.retry_ms = retry_ms
        self.lock = Lock()
        self.next_start = 0.0
        self.stop_at = time.monotonic() + max(0, deadline - clock()) / 1000

    def time_left(self):
        return min((self.deadline - self.clock()) / 1000, self.stop_at - time.monotonic())

    def get(self, url, *, load=json.load):
        with self.lock:
            delay = self.next_start - time.monotonic()
            if 0 < delay < self.time_left():
                time.sleep(delay)
            left = self.time_left()
            if left < 0.3 or self.stopped() or self.clock() < self.retry_ms:
                raise TimeoutError("CMOM refresh budget, shutdown or Binance backoff")
            self.next_start = time.monotonic() + PACE_S
        try:
            with self.opener(url, timeout=min(2.5, left)) as response:
                result = load(response)
        except HTTPError as error:
            if error.code in (418, 429):
                retry = error.headers.get("Retry-After", "") if error.headers else ""
                now = self.clock()
                until = now + (6 if error.code == 418 else 1) * BACKOFF_MS
                try:
                    advised = now + int(retry) * 1000 if retry.isdecimal() else int(parsedate_to_datetime(retry).timestamp() * 1000)
                    until = max(until, advised)
                except (ValueError, OverflowError):
                    pass
                with self.lock:
                    self.retry_ms = max(self.retry_ms, until)
            raise
        observed = self.clock()
        if self.time_left() <= 0 or self.stopped():
            raise TimeoutError("Binance response arrived after the refresh budget")
        return result, observed


def _has_trading_history(klines, coin):
    return (any((klines / coin).glob(f"*/{coin}-*.zip"))
            or any((klines.parent / binance.FUNDING / coin).glob(f"{coin}-*.zip"))
            or any((daily.store(klines) / coin).glob("????-??.json")))


def _empty_archive_prefixes(request, coin):
    prefixes = [f"data/futures/um/{cadence}/klines/{coin}/" for cadence in ("monthly", "daily")]
    for prefix in prefixes:
        query = urlencode({"list-type": 2, "max-keys": 1, "prefix": prefix})
        try:
            index, _ = request.get(f"{binance.ARCHIVE}?{query}", load=ElementTree.parse)
        except ElementTree.ParseError:
            return []
        if (index.getroot().tag.rsplit("}", 1)[-1] != "ListBucketResult"
                or index.findtext("{*}Name") != "data.binance.vision" or index.findtext("{*}Prefix") != prefix
                or index.findtext("{*}KeyCount") != "0" or index.findtext("{*}IsTruncated") != "false"
                or index.find("{*}Contents") is not None):
            return []
    return prefixes


def _observe_listing(klines, request, decision, final):
    response, observed = request.get(binance.FAPI_INFO)
    records = [row for row in response["symbols"]
               if row.get("contractType") == "PERPETUAL" and row.get("quoteAsset") == "USDT"]
    listing = {row["symbol"]: [row["onboardDate"], row.get("deliveryDate") or binance.NO_DELIVERY] for row in records}
    if len(listing) != len(records):
        raise ValueError("Binance exchangeInfo has duplicate perpetual symbols")
    supported = daily.listing_spans(listing, allow_unsupported=True)
    warm_start = decision - cmom.DELAY - cmom.LOOKBACK * cmom.DAY
    month_open, _ = _month_bounds(decision)
    never_opened = {}
    for row in records:
        coin = row["symbol"]
        if coin not in supported or row.get("status") == "TRADING":
            continue
        on, off = supported[coin]
        if (row.get("status") == "PENDING_TRADING" and row.get("deliveryDate") == binance.NO_DELIVERY
                and (on < month_open or on <= warm_start) and bc.listed(klines).get(coin) == listing[coin]
                and not _has_trading_history(klines, coin)):
            prefixes = _empty_archive_prefixes(request, coin)
            if prefixes and bc.listed(klines).get(coin) == listing[coin] and not _has_trading_history(klines, coin):
                never_opened[coin] = {"status": row["status"], "empty_prefixes": prefixes}
                continue
        if final and on <= warm_start and decision < off:
            raise ValueError(f"CMOM listing {coin} has ambiguous trading status at the cutoff")
    observation = {"observed_ms": observed, "listing": listing}
    if never_opened:
        observation["never_opened"] = never_opened
    return observation


def _requirements(klines, listing, week, end, reader, stopped):
    """At rollover, cover contenders before assuming which symbols will be in the top 50."""
    decision = week + cmom.DELAY
    month_open, prior = _month_bounds(decision)
    start = week - cmom.LOOKBACK * cmom.DAY
    needed = {coin: set(range(first, min(month_open, end), cmom.DAY))
              for coin, first in daily.contenders(listing, prior, month_open)}
    selected = needed
    if month_open <= end:
        try:
            selected = compass_cmom.month_rank(klines, listing, decision, reader)["coins"]
        except (OSError, ValueError):
            pass  # cover every contender while its rank is unknown
        else:
            needed = {coin: set() for coin in selected}
    for coin in selected:
        on, off = listing[coin]
        if on <= start and off > decision:
            needed[coin].update(range(start, end, cmom.DAY))

    gaps, invalid = {}, []
    for coin, days in needed.items():
        if stopped():
            raise TimeoutError("CMOM planning exceeded its refresh budget")
        for stamp in sorted(days):
            try:
                reader(coin, stamp)
            except daily.MissingDay:
                gaps.setdefault(coin, []).append(stamp)
            except ValueError as error:
                if len(invalid) < 8:
                    invalid.append(str(error))
    return gaps, invalid


def _fetch(request, folder, coin, missing):
    lo, hi = missing[0], missing[-1] + cmom.DAY
    query = urlencode(dict(symbol=coin, interval="1d", startTime=lo, endTime=hi - 1, limit=(hi - lo) // cmom.DAY))
    try:
        rows, observed = request.get(f"{KLINES}?{query}")
        if not isinstance(rows, list) or len(rows) > (hi - lo) // cmom.DAY:
            raise ValueError("expected a bounded list of Binance daily klines")
        months, seen = {}, set()
        for row in rows:
            stamp = int(row[0])
            if not lo <= stamp < hi or stamp + cmom.DAY > observed or stamp in seen:
                raise ValueError("duplicate, out-of-range or open Binance kline")
            daily.candle(row, stamp)
            seen.add(stamp)
            months.setdefault(holdout._day(stamp)[:7], {})[str(stamp)] = [observed, row]
        for month, closed in months.items():
            path = folder / coin / f"{month}.json"
            stored = daily.read_object(path)
            state.atomic_write(path, json.dumps(closed | stored, allow_nan=False))
        remaining = [stamp for stamp in missing if stamp not in seen]
        return remaining, f"{coin}: Binance response omitted required UTC days" if remaining else None
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError) as error:
        return missing, f"{coin}: {type(error).__name__}: {error}"


def _publish_ready(path, coverage, in_time):
    file = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".new", delete=False)
    draft = Path(file.name)
    try:
        with file:
            file.write(json.dumps(coverage).encode())
        return state.durable_replace(draft, path, in_time=in_time)
    finally:
        draft.unlink(missing_ok=True)


def _publish_attestation(folder, coverage, clock, in_time):
    decision = coverage["decision_ms"]
    published_ms = clock()
    if not coverage["updated_ms"] <= published_ms < decision or not in_time():
        return False
    publication = {"published_ms": published_ms, "receipt_pin": manifest.digest(coverage)}
    with (folder / daily.PUBLICATION_LOCK).open("x+b", buffering=0) as gate:
        if not runlock.acquire_fd(gate.fileno()):
            return False
        if not _publish_ready(folder / daily.PUBLICATION, publication, in_time):
            return False
        pin = (manifest.digest(publication) + "\n").encode("ascii")
        if gate.write(pin) != len(pin):
            return False
        os.fsync(gate.fileno())
        checked_ms = clock()
        if not published_ms <= checked_ms < decision or not in_time():
            return False
        # All durable bytes are now on disk. A complete approval line makes them visible;
        # losing that line in a crash leaves the rank unavailable.
        approval = f"{checked_ms}\n".encode("ascii")
        return gate.write(approval) == len(approval)


def tick(root, *, stopped=lambda: False, clock=now_ms, opener=binance.http_open):
    """Advance one due slot; write coverage even when only part of the window was available."""
    now = clock()
    window = schedule(now)
    if window is None or stopped():
        return
    week, slot, deadline = window
    decision = week + cmom.DELAY
    if now >= deadline:
        return
    klines = Path(root) / "data/klines"
    folder = daily.store(klines)
    folder.mkdir(parents=True, exist_ok=True)
    lock = runlock.acquire(folder / "refresh.lock")
    if lock is None:
        return
    try:
        _prepare(klines, week, slot, deadline, stopped, clock, opener)
    finally:
        runlock.release(lock)


def _prepare(klines, week, slot, deadline, stopped, clock, opener):
    decision = week + cmom.DELAY
    final = slot == week
    folder = daily.store(klines)
    attempt = daily.slot_folder(klines, decision)
    latest = folder / "coverage.json"
    previous = daily.read_object(latest)
    if clock() >= deadline:
        return
    path = attempt / "coverage.json"
    previous_slot = daily.read_object(path).get("slot_ms")
    if type(previous_slot) is int and previous_slot >= slot:
        return
    coverage = {"status": "running", "decision_ms": decision, "slot_ms": slot, "retry_ms": previous.get("retry_ms", 0)}
    state.atomic_write(path, json.dumps(coverage))
    state.atomic_write(latest, json.dumps(coverage))
    request = Requests(opener, clock, deadline, stopped, coverage["retry_ms"])

    def in_time():
        return (not stopped() and clock() < (decision if final else deadline)
                and time.monotonic() < request.stop_at + (FINISH_BUFFER_MS / 1000 if final else 0))

    def check_time():
        if not in_time():
            raise TimeoutError("CMOM validation exceeded its refresh budget")

    reader = daily.ClosedDays(klines, decision, cached_through=deadline, check=check_time)
    errors = []
    try:
        observation = _observe_listing(klines, request, decision, final)
        listing = daily.effective_listing(klines, decision, observation)
        for coin in observation.get("never_opened", ()):
            del listing[coin]
        if final:
            if observation["observed_ms"] < week:
                raise ValueError("CMOM clock moved back across the UTC close")
            state.atomic_write(attempt / "listing.json", json.dumps(observation))
        end = week if final else week - cmom.DAY
        gaps, invalid = _requirements(klines, listing, week, end, reader, lambda: stopped() or request.time_left() <= 0)
        remaining = gaps
        if gaps:
            def fetch(item):
                coin, missing = item
                return _fetch(request, folder, coin, missing)

            with ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT) as pool:
                results = dict(zip(gaps, pool.map(fetch, gaps.items())))
                if final and request.time_left() >= 3 and clock() >= request.retry_ms and not stopped():
                    pending = {coin: days for coin, (days, _) in results.items() if days}
                    results.update(zip(pending, pool.map(fetch, pending.items())))
                errors = [issue for _, issue in results.values() if issue]
                remaining = {coin: days for coin, (days, _) in results.items() if days}
            reader.cached.cache_clear()
        coverage.update(missing_symbols=len(remaining), missing_days=sum(map(len, remaining.values())),
                        examples={coin: [holdout._day(stamp) for stamp in remaining[coin]]
                                  for coin in list(remaining)[:8]})
        errors.extend(invalid)
        if final:
            reader.used.clear()
            cohort = compass_cmom.month_rank(klines, listing, decision, reader)
            proof = compass_cmom.weekly(klines, cohort["listing"], cohort, decision, daily=reader)
            month_open, prior = _month_bounds(decision)
            coverage.update(status="ready", rank_pin=manifest.digest(proof), updated_ms=clock(),
                            inputs={"sources": reader.used, "listing": listing},
                            retry_ms=request.retry_ms, issue_count=0, issues=[],
                            missing_symbols=0, missing_days=0, examples={},
                            contenders=sum(1 for _ in daily.contenders(listing, prior, month_open)),
                            cohort=len(cohort["coins"]), ranked_sides=len(proof["sides"]))
            if not _publish_ready(path, coverage, in_time):
                raise TimeoutError("CMOM proof was not ready before Monday 00:01 UTC")
        else:
            coverage.update(status="prefetch incomplete" if remaining or invalid else "prefetched")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        errors.insert(0, str(error))
        coverage.update(status="incomplete")
    if coverage["status"] == "ready" and not _publish_attestation(attempt, coverage, clock, in_time):
        errors.insert(0, "CMOM proof was not ready before Monday 00:01 UTC")
        coverage.update(status="incomplete")
    if coverage["status"] != "ready":
        coverage.pop("rank_pin", None)
        coverage.pop("inputs", None)
        coverage.update(updated_ms=clock(), retry_ms=request.retry_ms, issue_count=len(errors), issues=errors[:8])
        state.atomic_write(path, json.dumps(coverage))
    coverage.pop("inputs", None)
    state.atomic_write(latest, json.dumps(coverage))


def _month_bounds(decision):
    month = holdout._day(decision)[:7]
    return bc.month_ms(month), bc.month_ms(holdout._month(holdout._index(month) - 1))
