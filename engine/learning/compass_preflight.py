"""The one rule for a bad coin, file or month: it is left out, for every model alike, it is named, and the round goes on.

Bad is: a file the source does not have, not whole, or with a checksum that stays wrong; a file that keeps failing while the
source answers; a coin whose worker keeps crashing, each at its third failed attempt. A listing date the files contradict is set right first, so a coin that
stopped trading early keeps its real last days in the exam and is named there. A fault of the whole PC or line (memory, disk,
no internet) is not a bad coin: it waits and goes on. More than a tenth of the coins is a fault of ours: training pauses and says so."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import shutil
import time

from engine.core.state import atomic_write
from engine.learning import compass_inputs, compass_windows
from tools import entry_search, holdout, manifest, outcomes

TRIES = 3   # failed attempts of the round, about an hour apart, before a coin or a file that fails alone counts as bad
SAVED_LIST = "compass-exchange-list.json"   # what the exchange last said of every contract, for when it does not answer
MEMORY = ("MemoryError", "WinError 8]", "WinError 1450", "WinError 1455", "Errno 12]")
DISK = ("No space left", "Errno 28]", "WinError 112]")


class Again(compass_windows.Deferred):
    """Something was found and noted. The round plans once more, at once."""
    retry_s = 60


class Crashed(compass_windows.Deferred):
    """bad: {coin: why}, the coins whose worker failed in this attempt."""

    def __init__(self, bad):
        super().__init__("; ".join(bad.values()))
        self.bad = bad


class TooMany(compass_windows.Deferred):
    """More coins would go than bad coins can explain: training pauses until somebody has looked."""


def crashed(error, coins, left, why, deferred, root):
    """After a step that ran one worker per coin: name the coins that failed, or raise what it really was. Short memory and a
    full disk are faults of the PC, whatever error they came as: the step waits and goes on."""
    from engine.learning import rule_test

    bad = {coin: f"{coin}: {why.get(coin) or 'its worker gave no result'}"[:300] for coin in left if coin in coins and coin not in deferred}
    if not bad:
        raise error
    said, free = "; ".join(bad.values()), rule_test.free_commit_gb()
    if shutil.disk_usage(root).free < 5 * 10**9 or any(word in said for word in DISK):
        raise OSError(f"the disk is full: {said}") from error
    if any(word in said for word in MEMORY) or free is not None and free < rule_test.RESERVE_GB + rule_test.WORKER_GB:
        raise MemoryError(f"short of memory: {said}") from error
    raise Crashed(bad) from error


def third_time(resume, step, bad):
    """Count a failed attempt of each coin in this step; the coins of which it was the third."""
    tries = resume.setdefault("crashed", {})
    for coin in bad:
        tries[f"{step}: {coin}"] = tries.get(f"{step}: {coin}", 0) + 1
    return {coin: why for coin, why in bad.items() if tries[f"{step}: {coin}"] >= TRIES}


def limit(gone, coins):
    """gone: {coin: why}, every coin this round leaves out, earlier ones too. More than a tenth is a fault of ours."""
    if len(gone) > max(3, len(coins | gone.keys()) // 10):
        raise TooMany(f"{len(gone)} of {len(coins | gone.keys())} coins would be left out, so this is a fault in the code, the data or the PC and "
                      f"not bad coins. First: " + "; ".join(list(gone.values())[:3]))


def _ended(months):
    """Per month the chosen coins that stopped trading in it. They stay in, with their last trades."""
    found = {}
    for month, rank in months.items():
        gone = {coin: f"{coin} stopped trading on {holdout._day(off - 1)}" for coin, (_, off) in sorted(rank["listing"].items())
                if off < outcomes._after(month)}
        if gone:
            found[month] = gone
    return found


def compass_cohort(root, cutoff_ms, *, receipt=None, allow_download=False, check=lambda: None, skip=None, failed=None,
                   windows=None):
    """Check the dates, admissibility and ranked archives before freezing a Compass round. A coin whose file of a month the
    source does not have, or not whole, is left out of that month, for every arm alike. A gap before a coin's month is a short
    warm-up, as for a new coin; a gap after it leaves its last trades without a result. Neither moves the choice of the
    coins: that would use later knowledge. skip: {coin: why}, the coins whose worker kept crashing in this round. failed:
    {file: tries}, kept by the caller: how often a download failed in this round. With sealed windows, check only
    that calendar for the round."""
    from engine.learning import compass_producer_inputs, fit_history
    from engine.market import cmom_daily

    root = Path(root)
    data = root / "data"
    klines = data / "klines"
    months = {month for month in entry_search._archive_months(klines) if outcomes._after(month) <= cutoff_ms}
    if allow_download and months:
        # A missing month can still be planned for repair. Evidence checks below gate its admission.
        months = {holdout._month(i) for i in range(holdout._index(min(months)), holdout._index(max(months)) + 1)}
    if windows is None:
        windows = compass_windows.plan(months, cutoff_ms, fit_weeks=compass_windows.FRAME_WEEKS)
    else:
        compass_windows.require_coverage(windows, months, cutoff_ms)
    historical = {}
    accepted = (receipt or {}).get("archives", {})
    failures, gaps, left_out, dates, notes = [], {}, defaultdict(dict), {}, []
    counted = set()
    skip, failed = skip or {}, {} if failed is None else failed
    absent = {} if allow_download else fit_history.absent(root / "logs/training")   # without the net: what the last fetch found
    disk_full = False
    opener = compass_inputs.binance.http_open

    @lru_cache(maxsize=1)
    def pending_contracts():
        return compass_inputs.pending_contracts(opener, check)

    @lru_cache(maxsize=1)
    def exchange_says():
        """Per contract its state now, else as last saved, else None: then the files alone decide. And what to say about it."""
        rows, saved = pending_contracts(), klines / SAVED_LIST
        if rows:
            states = {coin: row.get("status") for coin, row in sorted(rows.items())}
            atomic_write(saved, json.dumps({"on": holdout._day(int(time.time() * 1000)), "status": states}))
            return states, None
        try:
            old = json.loads(saved.read_bytes())
            return old["status"], f"the exchange list did not answer; the one saved on {old['on']} was used"
        except (OSError, ValueError, KeyError):
            return None, "the exchange list did not answer and none was saved; the files alone say which coins stopped"

    @lru_cache(maxsize=1)
    def answers():
        return compass_inputs.source_answers(opener, check, holdout._month(holdout._index(holdout._day(cutoff_ms - 1)[:7]) - 1))

    @lru_cache(maxsize=None)
    def stopped(coin, month, on, off):
        """A coin that is gone from the exchange and whose files end early: its last traded minute becomes its end."""
        states, note = exchange_says()
        if note and note not in notes:
            notes.append(note)
        end = compass_inputs.last_trade(opener, check, klines, coin, month, on, off, states)
        if end is not None:   # every later month without files gives an end too, a looser one
            dates[coin] = [on, min(end, dates.get(coin, [on, off])[1])]

    def set_dates_right():
        # The staged copy of this file dates every later step, so the correction belongs in the file itself. Binance's
        # own list may set it back on another day; then the next round sets it right again.
        if dates:
            atomic_write(klines / outcomes.bc.LISTINGS, json.dumps({**outcomes.bc.listed(klines), **dates}))
            raise Again("the files show other trading dates than the exchange list, which now says: " + "; ".join(
                f"{coin} {holdout._day(on)} to {holdout._day(off - 1) if off < compass_inputs.binance.NO_DELIVERY else 'today'}"
                for coin, (on, off) in sorted(dates.items())))

    def third(name):   # counted once per attempt, however often it is asked
        if name not in counted:
            counted.add(name)
            failed[name] = failed.get(name, 0) + 1
        return failed[name] >= TRIES

    # Adjacent phases share a month and can also share its warm-up, labels and rank inputs.
    # Cache only within this attempt so a corrected archive is read on retry.
    @lru_cache(maxsize=None)
    def verify_archive(coin, kind, month, on, off):
        nonlocal disk_full
        check()
        lo = holdout._ms(month)
        hi = outcomes._after(month)
        if hi > cutoff_ms:
            raise ValueError(f"unclosed historical {kind} archive for {coin} in {month}")
        url = compass_inputs.binance.file_url("um", coin, kind, month)
        path = compass_inputs.archive_folder(data, coin, kind) / url.rsplit("/", 1)[1]
        name = path.relative_to(data).as_posix()
        args = compass_inputs._archive_args(coin, kind, month, lo, hi, on, off)
        digest = accepted.get(name)
        if digest is None:
            state, digest = compass_inputs._archive(path, *args)
            attempted = (receipt or {}).get("per_symbol", {}).get(coin, {}).get(name, {}).get("status")
            if digest is None:
                state = absent.get(name, state) if attempted in (None, "available", "downloaded") else attempted
            if digest is None and allow_download:
                if (kind == "1d" and state == "missing" and off == compass_inputs.binance.NO_DELIVERY
                        and not compass_inputs._traded_locally(klines, coin)):
                    proof = compass_inputs.record_pending(klines, coin, listing[coin], pending_contracts().get(coin, {}),
                                                          cutoff_ms, opener, check)
                    if proof:
                        pending[coin] = proof
                        return None
                if disk_full:
                    state = "deferred_disk_full"
                elif attempted is None:
                    state, digest = compass_inputs._fetch(opener, check, url, path, args)
                    disk_full = state == "full"
        if digest is None:
            said = f"{state} historical {kind} archive for {coin} in {month}"
            if state == "failed" and allow_download:
                if third(name) and answers():
                    state = "invalid"
            # "invalid" after a download: its checksum was right, so this is how the source has it
            if state in (*fit_history.SOURCE_GAP, "invalid") if allow_download else name in absent:
                if allow_download and state in ("missing", "incomplete"):
                    try:
                        stopped(coin, month, on, off)
                    except OSError as error:   # no answer whether it stopped: ask again before the coin loses the month
                        if not third(f"the end of {coin}"):
                            failures.append(f"{said}, and no answer whether it stopped trading ({error})")
                            return None
                gaps[coin, kind, month] = said
            else:
                failures.append(said)
        else:
            historical[name] = digest
        return digest

    def require_archives():
        if failures:
            summary = "; ".join(failures[:5])
            if len(failures) > 5:
                summary += f"; {len(failures) - 5} more unresolved archives"
            raise ValueError(summary)

    try:
        path = klines / outcomes.bc.LISTINGS
        raw = path.read_bytes()
        listing = json.loads(raw)
        if not isinstance(listing, dict):
            raise ValueError("entry tuning needs valid historical listing evidence")
        historical[path.relative_to(klines.parent).as_posix()] = hashlib.sha256(raw).hexdigest()
        supported = entry_search._rank_listing(listing, True)
        if allow_download:
            exchange_says()   # saved every round, for a day it does not answer
        pending = compass_inputs.pending_pins(klines, supported, cutoff_ms)
        for month in sorted({month for lo, hi in windows.values() for month in entry_search._rank_months(lo, hi)}):
            previous, prior, lo = entry_search._rank_period(month)
            for coin, on, off, _ in entry_search._rank_candidates(supported, prior, lo):
                if coin in skip:
                    left_out[month][coin] = skip[coin]
                elif coin in pending:
                    continue
                elif verify_archive(coin, "1d", previous, on, off) is not None:
                    if on > prior and (first := compass_inputs.first_day(klines, coin, previous, on)) is not None:
                        dates[coin] = [first, dates.get(coin, [on, off])[1]]   # it opened a day or more after the announced date
                elif (coin, "1d", previous) in gaps:
                    left_out[month][coin] = gaps[coin, "1d", previous]
        set_dates_right()
        require_archives()
        for path, digest in pending.values():
            historical[path.relative_to(data).as_posix()] = digest
        eligible = {coin: span for coin, span in supported.items() if coin not in pending}
        while True:   # a coin that leaves a month makes room for the next one, whose files are checked too
            cohort = entry_search._round_cohort(klines, windows, verify_archive=verify_archive, listing=eligible, compass=True, left_out=left_out)
            again = False
            for coin, month, on, off, needed in sorted(set(entry_search._compass_archive_months(cohort))):
                for kind in (*compass_inputs.bc.DAY_BARS, compass_inputs.binance.FUNDING):
                    if (verify_archive(coin, kind, month, on, off) is None and month == needed
                            and (coin, kind, month) in gaps):
                        left_out[month][coin], again = gaps[coin, kind, month], True
            if not again or dates:
                break
        set_dates_right()
        require_archives()
        limit({**skip, **{coin: why for gone in left_out.values() for coin, why in gone.items()}}, {*cohort["coins"]})
        metric_inputs = compass_producer_inputs.validated_metrics(data, cohort["coins"], listing, cutoff_ms,
                                                                   receipt or {}, check)
    except compass_windows.Deferred:
        raise
    except (OSError, ValueError) as exc:
        raise compass_windows.Deferred(str(exc)) from exc
    excluded = {coin: "unsupported_symbol" for coin in sorted(listing) if not cmom_daily.SYMBOL.fullmatch(coin)}
    excluded.update(dict.fromkeys(sorted(pending), "provider_pending_trading"))
    if excluded:
        cohort["excluded_symbols"] = excluded
    if ended := _ended(cohort["months"]):
        cohort["stopped_trading"] = ended
    if notes:
        cohort["notes"] = notes
    if gaps:
        cohort["source_gaps"] = sorted(gaps.values())
    return {**cohort, "required_archives": sorted(historical), "metric_inputs": metric_inputs,
            "historical_inputs": historical,
            "historical_inputs_sha256": manifest.digest(historical)}
