"""The exact market files visible to both Compass producers."""

import errno
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory

from engine.core.state import durable_replace
from engine.learning import manifest


RECEIPT = "outcome-inputs.json"
OKX_TICKS = "compass-okx-ticks.json"
ARCHIVE_DATE = re.compile(r"-(\d{4}-\d{2})(?:-\d{2}|-provisional)?\.zip$")


def _metrics(name):
    return "metrics" in PurePosixPath(name).parts[:-1]


def validated_metrics(data, coins, listing, cutoff_ms, receipt, check):
    from engine.learning import compass_inputs as inputs

    pins = {}
    target = receipt.get("target_month")
    for coin in sorted(set(coins) | {"BTCUSDT"}):
        if coin not in listing:
            continue
        on, off = listing[coin]
        folder = inputs.archive_folder(data, coin, inputs.binance.METRICS)
        prefix = f"{coin}-metrics-"
        for path in sorted(folder.glob(f"{prefix}????-??-??.zip")):
            check()
            name = path.relative_to(data).as_posix()
            day = path.stem.removeprefix(prefix)
            try:
                lo = inputs._day_ms(day)
            except ValueError:
                continue
            hi = lo + inputs.binance.DAY
            start, stop = max(lo, on), min(hi, off)
            if hi > cutoff_ms or start >= stop:
                continue
            expected = None
            if day[:7] == target:
                expected = receipt["archives"].get(name)
                if not expected:
                    continue
                if (start, stop) == (lo, hi):
                    pins[name] = expected
                    continue
            digest = inputs._archive(path, coin, inputs.binance.METRICS, lo, hi, start, stop)[1]
            if digest and (expected is None or digest == expected):
                pins[name] = digest
    return pins


def inventory(data, coins, cutoff_ms=None, *, windows=None):
    from engine.learning import holdout, rule_test
    from engine.market.input_registry import JOINED_MARKET_FILES

    klines = data / "klines"
    files = {path for name in JOINED_MARKET_FILES if (path := data / name).is_file()}
    if (ticks := data / OKX_TICKS).is_file():
        files.add(ticks)
    for coin in sorted(set(coins) | {"BTCUSDT"}):
        files.update(rule_test.joined_input_paths(klines, data, coin))
    if windows:
        from engine.market import cmom_daily
        from engine.strategies import cmom

        # A prepared week may use daily archives or observed closes when a whole archive is unavailable.
        for lo, hi in windows.values():
            for week in cmom.mondays(lo - cmom.DELAY, hi - cmom.DELAY):
                slot = cmom_daily.slot_folder(klines, week + cmom.DELAY)
                files.update(path for name in ("listing.json", "coverage.json", cmom_daily.PUBLICATION)
                             if (path := slot / name).is_file())
        first_month = holdout._day(min(lo for lo, _ in windows.values()))[:7]
        first = holdout._month(holdout._index(first_month) - 1)
        files.update(path for path in klines.glob("*USDT/1d/*-1d-????-??-??.zip")
                     if cmom_daily.SYMBOL.fullmatch(path.parent.parent.name) and path.is_file()
                     and path.name[-14:-7] >= first)
        files.update(path for path in cmom_daily.store(klines).glob("*USDT/????-??.json")
                     if cmom_daily.SYMBOL.fullmatch(path.parent.name) and path.is_file() and path.stem >= first
                     and (cutoff_ms is None or path.stem < holdout._day(cutoff_ms)[:7]))
    return {
        path.relative_to(data).as_posix() for path in files
        if cutoff_ms is None or not (date := ARCHIVE_DATE.search(path.name)) or holdout._ms(date[1]) < cutoff_ms
    }


def _member(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
        raise ValueError("invalid Compass producer input path")
    path = root / relative
    if path.resolve() != path:
        raise ValueError(f"redirected Compass producer input: {name}")
    return path


def historical_pins(ranking, *, required=False):
    """Reopen the complete set of files validated before the scheduler froze the cohort."""
    digest = ranking.get("historical_inputs_sha256")
    files = ranking.get("historical_inputs")
    if not required and "reserve" not in ranking and "required_archives" not in ranking and files is None and digest is None:
        return {}
    if (not isinstance(files, dict) or len(files) < 2 or "klines/listings.json" not in files
            or any(not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha) for sha in files.values())
            or manifest.digest(files) != digest or ranking.get("required_archives", sorted(files)) != sorted(files)):
        raise ValueError("the frozen Compass cohort has missing or incomplete historical input pins")
    return files


def frozen_archives(ranking, receipt, *, required=False):
    historical = historical_pins(ranking, required=required)
    target = (receipt or {}).get("target_month")
    accepted = (receipt or {}).get("archives")
    if "required_archives" not in ranking and "reserve" not in ranking and not target:
        return historical, None
    metrics = ranking.get("metric_inputs")
    if ("required_archives" not in ranking or not isinstance(metrics, dict)
            or any(not _metrics(name) or not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{64}", sha)
                   for name, sha in metrics.items())):
        raise ValueError("the frozen Compass cohort lacks its verified archive inventory")
    if not isinstance(target, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", target) or not isinstance(accepted, dict) or not accepted:
        raise ValueError("the frozen Compass cohort lacks its accepted monthly intake")
    if any((date := ARCHIVE_DATE.search(name)) and date[1] == target and accepted.get(name) != sha
           for name, sha in metrics.items()):
        raise ValueError("the frozen Compass metrics differ from the accepted intake")
    coins = {*ranking["coins"], "BTCUSDT"}
    target_pins = {name: sha for name, sha in accepted.items()
                   if target_archive(name, target) and PurePosixPath(name).name.split("-", 1)[0] in coins}
    if any(name in historical and historical[name] != sha for name, sha in target_pins.items()):
        raise ValueError("the frozen Compass archive differs from the accepted intake")
    return {**target_pins, **historical, **metrics}, target


def b420_pending_pins(ranking):
    """Recognize the pre-inventory B420 cohort from its already sealed ranking."""
    if ranking.keys() != {"coins", "months", "windows", "reserve", "historical_inputs", "historical_inputs_sha256"}:
        return None
    historical = historical_pins(ranking, required=True)
    # B420 pinned ranking candles (1d) and replay candles (1m). The replacement
    # inventory always added 4h and funding pins for the ranked replay months.
    kinds = set()
    for name in historical.keys() - {"klines/listings.json"}:
        match = re.fullmatch(r"klines/([A-Z0-9]+USDT)/(1m|1d)/\1-\2-\d{4}-\d{2}\.zip", name)
        if match is None:
            return None
        kinds.add(match[2])
    return historical if kinds == {"1m", "1d"} else None


def target_archive(name, month):
    parts = PurePosixPath(name).parts
    return (month is not None and (date := ARCHIVE_DATE.search(name)) is not None and date[1] == month
            and (parts[0] == "klines" and len(parts) == 4 and parts[2] in ("1m", "4h", "1d")
                 or "fundingRate" in parts[:-1]))


def admitted_inventory(names, target):
    if target is None:
        return names
    return {name for name in names if not (_metrics(name) or target_archive(name, target))}


def require_archive_inventory(files, frozen, target):
    require_historical_pins(files, frozen)
    if files.keys() - admitted_inventory(files.keys(), target) - frozen.keys():
        raise ValueError("the Compass producer receipt contains archives outside the frozen inventory")


def require_historical_pins(files, historical):
    if not isinstance(files, dict):
        raise ValueError("the Compass producer receipt lacks frozen input files")
    for name, digest in historical.items():
        pin = files.get(name)
        if (not isinstance(pin, list) or len(pin) != 4 or any(type(value) is not int for value in pin[:3])
                or pin[3] != digest):
            raise ValueError(f"the Compass producer receipt lacks the exact frozen historical input: {name}")


def pin(data, names, *, historical=None):
    from engine.learning.outcomes import _exact_file

    historical = historical or {}
    pins = {}
    for name in sorted(set(names) | historical.keys()):
        pins[name] = _exact_file(_member(data, name))
        if name in historical and pins[name][3] != historical[name]:
            raise ValueError(f"frozen Compass historical input changed: {name}")
    return pins


def _stage_file(source, target, original, scratch_dir):
    from engine.learning.learning_round import KEEP_FREE_GB
    from engine.learning.outcomes import _exact_file

    if _stamp(source)[:3] != original[:3]:
        raise ValueError(f"original Compass producer input changed: {source.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".zip":
        try:
            os.link(source, target)
        except OSError as error:
            if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
                raise
        else:
            if not source.samefile(target):
                raise ValueError(f"Compass producer archive was replaced during staging: {source.name}")
            return
    reserve = KEEP_FREE_GB * 10**9 if source.suffix == ".zip" else 0
    if shutil.disk_usage(target.parent).free < original[0] + reserve:
        raise OSError(errno.ENOSPC, f"insufficient space to stage Compass producer input {source.name}")
    # Keep interrupted drafts outside the producer's input tree and on the target volume.
    with TemporaryDirectory(dir=scratch_dir, prefix=".compass-copy-") as scratch:
        draft = Path(scratch) / "input"
        shutil.copy2(source, draft)
        actual = _exact_file(draft)
        if actual[:2] != original[:2] or actual[3] != original[3]:
            raise ValueError(f"original Compass producer input changed: {source.name}")
        durable_replace(draft, target)


def stage(data, view, pins, *, create=True, verify_view=True):
    """Stage exact copies or hard links, then verify the view independently of its source."""
    if view.resolve() != view or _visible(view) - pins.keys():
        raise ValueError("Compass producer input view contains unexpected files")
    stamps = {}
    for name, original in pins.items():
        target = _member(view, name)
        if create and not target.exists():
            _stage_file(_member(data, name), target, original, view.parent)
        stamps[target] = _stamp(target)
    if verify_view:
        verify(view, pins, stamps)
    else:
        verify_stamps(view, pins, stamps)
    return stamps


def _stamp(path):
    st = path.stat(follow_symlinks=False)
    return [st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]


def _visible(view):
    return {p.relative_to(view).as_posix() for p in view.rglob("*")
            if not p.is_dir() or p.is_symlink() or p.is_junction()}


def verify_stamps(view, pins, stamps):
    if _visible(view) != pins.keys() or any(_stamp(path) != expected for path, expected in stamps.items()):
        raise ValueError("the frozen Compass producer inputs changed during production")


def verify(view, pins, stamps):
    verify_stamps(view, pins, stamps)
    verify_content(view, pins)
    verify_stamps(view, pins, stamps)


def verify_content(view, pins):
    from engine.learning.outcomes import _exact_file

    # Windows ctime can stay fixed when a same-size in-place write restores mtime.
    for name, original in pins.items():
        actual = _exact_file(_member(view, name))
        if actual[:2] != original[:2] or actual[3] != original[3]:
            raise ValueError(f"frozen Compass producer input changed: {name}")
