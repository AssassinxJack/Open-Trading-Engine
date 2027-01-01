"""Build a draft schema 3 comparison for independent review from pinned Training inputs."""

import csv
import hashlib
import heapq
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable

from engine.decisions import round_decision
from engine.learning import comparison_costs, compass_replay, compass_windows, entry_search, fit_history, holdout, manifest
from engine.learning import paired_exam, paired_preparation
from engine.risk.risk import BAR_MS, FAR_BARS
from engine.strategies import compass_signals as entry

Gap = paired_exam.Gap
SOURCE_ERRORS = (*paired_preparation.INPUT_ERRORS, zipfile.BadZipFile)
SIMULATION = "Frozen current OKX per-coin fees and measured Demo execution costs. Simulation only."
KEEP_FREE = 60 * 10**9
MAX_DAILY = 1024**2
MAX_PART = 128 * 1024**2
MAX_FRAME = 32 * 1024**2
MAX_TAPE = 24 * 1024**3
MAX_LABEL_PARTS = 8192
QUOTE_MS = 10_000  # The paired reader's opening, closing and executable quote limit.
COIN = re.compile(r"[A-Z0-9]+USDT")
SWAP = re.compile(r"[A-Z0-9]+-USDT-SWAP")


@dataclass(frozen=True)
class LabelSource:
    history: Path
    sha256: str
    coin: str
    month: str
    first_decision_ms: int
    contract: tuple  # exact swap, listed ms, end ms, identity observation ms
    closes_sha256: str
    closes: Callable[[], Iterable[list]]  # the funding builder's schema 3 close rows


def _json(body):
    return (json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _hash(path, check, limit):
    size = path.stat().st_size
    if size > limit:
        raise Gap(f"{path.name} exceeds its {limit}-byte limit")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while raw := stream.read(manifest.CHUNK):
            check()
            size -= len(raw)
            if size < 0:
                raise Gap(f"{path.name} grew during its read")
            digest.update(raw)
    if size:
        raise Gap(f"{path.name} shrank during its read")
    return digest.hexdigest()


@contextmanager
def _file(path, check, limit):
    """Publish an immutable file after flush. An identical existing file is a valid retry."""
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".paired-") as temp:
        draft = Path(temp) / path.name
        if shutil.disk_usage(path.parent).free <= KEEP_FREE:
            raise Gap("the comparison stage needs over 60 GB free")
        with draft.open("wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        size = draft.stat().st_size
        if size > limit:
            raise Gap(f"{path.name} exceeds its {limit}-byte limit")
        try:
            os.link(draft, path)
        except FileExistsError:
            if _hash(path, check, limit) != _hash(draft, check, limit):
                raise Gap(f"{path.name} differs from the original draft. Use a new stage for changed evidence.") from None


def _write(path, body, check):
    return _write_bytes(path, _json(body), check)


def _write_bytes(path, raw, check):
    if len(raw) > MAX_PART:
        raise Gap(f"{path.name} exceeds its document limit")
    if shutil.disk_usage(path.parent).free <= KEEP_FREE + len(raw):
        raise Gap(f"Writing {path.name} would leave less than 60 GB free")
    with _file(path, check, MAX_PART) as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def _report(folder, report, check):
    name = f"producer-report-{manifest.digest(report)[:20]}.json"
    _write(folder / name, report, check)
    return {**report, "report": name}


def _pinned_rows(rows, sha, name, limit, check):
    if not paired_exam.SHA.fullmatch(sha):
        raise Gap(f"{name} has no verified stream pin")
    digest, size = hashlib.sha256(), 0
    for i, row in enumerate(rows):
        if i % 2048 == 0:
            check()
        raw = _json(row)
        size += len(raw)
        if size > limit:
            raise Gap(f"{name} exceeds its stream size limit")
        digest.update(raw)
        yield row
    if digest.hexdigest() != sha:
        raise Gap(f"{name} differs from its verified stream pin")


def opening_rank(klines, month, raw):
    """Read exact prior daily quote volume bytes and check them against the opening observations."""
    previous, prior, opening = entry_search._rank_period(month)
    listing = {coin: list(row[:2]) for coin, row in raw["listing"].items()}
    if not entry_search._valid_listing(listing) or any(not COIN.fullmatch(coin) for coin in listing):
        raise Gap(f"{month} has invalid listing evidence")
    day = entry.DAY
    volumes, daily_pins = {}, {}
    for coin, _, _, days in entry_search._rank_candidates(listing, prior, opening):
        if coin in raw["left_out"]:
            continue
        want = range(opening - days * day, opening, day)
        try:
            pin, observations = raw["daily"][coin]
            path = klines / coin / "1d" / f"{coin}-1d-{previous}.zip"
            with path.open("rb") as stream:
                compressed = stream.read(MAX_DAILY + 1)
            if len(compressed) > MAX_DAILY or hashlib.sha256(compressed).hexdigest() != pin:
                raise Gap("prior daily archive differs from its pin or size limit")
            with zipfile.ZipFile(io.BytesIO(compressed)) as archive:
                member, = archive.infolist()
                if member.file_size > MAX_DAILY:
                    raise Gap("prior daily archive exceeds its decoded size limit")
                with archive.open(member) as stream:
                    decoded = stream.read(MAX_DAILY + 1)
            if len(decoded) > MAX_DAILY:
                raise Gap("prior daily archive exceeds its decoded size limit")
            actual = {}
            for row in csv.reader(io.StringIO(decoded.decode("utf-8-sig"))):
                if not row or not row[0].isdigit():
                    continue
                when = int(row[0])
                when = when // 1000 if when > 10**14 else when
                if max(prior, listing[coin][0]) <= when < opening:
                    if when not in want or when in actual:
                        raise Gap(f"duplicate or off-grid prior daily candle at {when}")
                    actual[when] = float(row[7])
            if set(actual) != set(observations) or set(actual) != set(want):
                raise Gap("prior daily volume or its observation is missing")
            if any(actual[when] != observations[when][0] for when in want):
                raise Gap("prior daily archive differs from the observed volumes")
            volumes[coin] = [[when, actual[when], observations[when][1]] for when in want]
            daily_pins[coin] = pin
        except SOURCE_ERRORS as error:
            raise Gap(f"{month} {coin} opening volume: {error}") from error
    receipt = {key: raw[key] for key in ("listing", "left_out", "contracts", "sources")}
    receipt.update(opening_ms=opening, volumes=volumes, daily_sha256=daily_pins)
    rank, _ = paired_preparation.monthly_rank(month, opening, receipt)
    return receipt, rank


def training_view(root, data, cohort, weekly_ranks, check):
    """Use the ordinary sealed cohort and admitted archives without running the ordinary outcome producer."""
    paired_preparation.require_calendar(cohort, compass_windows.approved_paired())
    if data.resolve() == (root / "data").resolve():
        raise Gap("use an admitted, cutoff-bounded Training data view")
    phase = "evaluation"
    window = compass_windows.fixed(cohort["windows"][phase])
    months = paired_exam.spans(window)
    universes = {phase: {month: cohort["months"][month] for month in months}}
    candles = {phase: {}}
    inputs = compass_replay.freeze_inputs(root, universes, candles, window[1], {}, check=check, data_dir=data)
    # Training's weekly results are available only in the comparison's decision window.
    ranks = {str(at): rank for at, rank in weekly_ranks.items() if window[0] <= int(at) < window[1]}
    return SimpleNamespace(root=root, data=data, windows=cohort["windows"], cmom={phase: {"ranks": ranks}},
                           frozen={"universes": universes, "candles": candles, "decision_inputs": inputs})


def _contract(row):
    inst, on, off, seen = row
    if not SWAP.fullmatch(inst) or not paired_exam.stamp(on, "swap list time") < paired_exam.stamp(off, "swap end time"):
        raise Gap(f"{inst} has an invalid swap lifetime")
    return inst, on, off, paired_exam.stamp(seen, "swap identity observation")


def _spans(months, receipts, recipes):
    """Conservatively cover all instruments which could still be held, even after a rank drop."""
    until, lifetimes = {}, {}
    hold = max(recipe["max_hold_minutes"] for recipe in recipes.values()) * entry.M1
    result = {}
    for month, (start, stop) in months.items():
        entries = receipts[month]["contracts"]
        active = {inst: end for inst, end in until.items() if end > start}
        gaps = {}
        for coin, row in entries.items():
            inst, on, off, _ = _contract(row)
            if inst in lifetimes and lifetimes[inst] != (coin, on, off):
                raise Gap(f"{month} {inst} opening proofs disagree on its instrument identity or lifetime")
            lifetimes[inst] = coin, on, off
            active[inst] = min(stop, off) + hold + QUOTE_MS
        for inst, end in active.items():
            if start <= lifetimes[inst][2] < min(stop, end):
                gaps[inst] = "Potential carry reaches swap expiry. The paired reader has no explicit expiry settlement event."
        until = active
        result[month] = ({inst: [start, min(stop, end, lifetimes[inst][2])]
                          for inst, end in active.items() if start < lifetimes[inst][2]}, gaps)
    return result


def _bar_clock(rows, step, cutoff, now):
    if len(rows) > 300:
        raise Gap("bar witness exceeds the replay history cap")
    last = -step
    for bar in rows:
        when = paired_exam.stamp(bar["ts"], "bar open")
        seen = paired_exam.stamp(bar["available_ms"], "bar availability")
        if not (when > last and when % step == 0 and when + step <= min(cutoff, seen) and seen <= now):
            raise Gap(f"bar at {when} has an invalid close or observation clock")
        last = when


def _offer(inst, cutoff, now, observed, roster, recipe, replay, history, tick):
    from engine.learning.strategy_registry import NATIVE_EXITS
    from tools.live_copy import on_grid

    _, closed, extra, hits, missing, _ = replay
    market, vectors, liquidity = entry.features(closed, extra, hits)
    if missing or vectors.keys() != hits.keys():
        names = sorted(set(missing) | (hits.keys() - vectors.keys()))
        raise Gap(f"{inst} decision {cutoff} has incomplete inputs for {names}")
    signals, orders, absent = [], [], []
    for (name, settings), spec in roster.items():
        if name not in vectors:
            absent.append([name, settings])
            continue
        hit = hits[name]
        order = {"action": hit["action"], "score": hit["raw_score"], "exit": hit.get("exit")}
        if name in NATIVE_EXITS:
            if not hit.get("b277_plan") or paired_exam.number(tick, "native tick") <= 0:
                raise Gap(f"{inst} {name} has no verified native plan or tick at {cutoff}")
            plan = hit["b277_plan"]
            stop, tp = on_grid(order["action"].lower(), plan["stop"], plan["tp"], tick)
            order["b277_plan"] = {**plan, "stop": stop, "tp": tp}
        signals.append(entry.action_signal(spec, vectors[name], observed, liquidity, recipe["cost_bps"], True))
        orders.append({"strategy": name, "settings_id": settings, "order": order})
    opportunity = {"opportunity_id": f"okx:{inst}:{cutoff}", "decision_ms": now,
                   "market": {"available_ms": observed, **market}, "signals": signals}
    if round_decision.market_context(opportunity)[1] == "situation unknown":
        raise Gap(f"{inst} market context is missing at {cutoff}")
    for bar, series in history.items():
        if bar not in ("swing_start_ms", "listed_ms"):
            _bar_clock(series, (BAR_MS | FAR_BARS)[bar], cutoff, now)
    return {"inst": inst, "cutoff_ms": cutoff, "opportunity": opportunity, "orders": orders,
            "no_signal": absent, "exit_history": history}


def _coin_offers(archive, month, span, coin, row, listing, roster, recipe, scans, check):
    inst, _, off, _ = _contract(row)
    lo, hi = span
    start, stop = lo, min(hi, off, listing[1])
    bars = entry.bt.Tape(bar for bar in archive.minutes(coin, month) if bar["ts"] >= listing[0])
    replay = compass_replay.decision_rows(archive, {name for name, _ in roster}, recipe, coin, bars,
                                         start, stop, month, check)
    count = 0
    for result, witness in zip(replay, scans(coin, month, (start, stop)), strict=True):
        cutoff = start + count * entry.M1
        actual, now, observed, tick, history = witness
        if (result[0] != cutoff or actual != cutoff or not 0 <= paired_exam.stamp(observed, "feature observation") <= cutoff
                or not cutoff <= paired_exam.stamp(now, "scan observation") < min(cutoff + entry.M1, stop)):
            raise Gap(f"{inst} scan or input clock disagrees at {cutoff}")
        count += 1
        yield now, _offer(inst, cutoff, now, observed, roster, recipe, result, history, tick)
    if count != len(range(start, stop, entry.M1)):
        raise Gap(f"{inst} missing decision scan at {start + count * entry.M1}")


def _read_events(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def _quotes(raw, carried, ema_names, previous, now, gaps):
    quotes, ema = {}, {}
    for inst, (start, stop) in carried.items():
        if not start <= now < stop:
            continue
        try:
            seen, last, bid, ask = raw["quotes"][inst]
            if (not 0 <= now - paired_exam.stamp(seen, "quote observation") <= QUOTE_MS
                    or not 0 < paired_exam.number(bid, "bid") <= paired_exam.number(ask, "ask")
                    or paired_exam.number(last, "last") <= 0):
                raise Gap(f"no fresh executable quote at {now}")
            quotes[inst] = [seen, last, bid, ask]
            for name in ema_names:
                step = entry.M1 if name == "ema" else entry.M5
                cutoff = now // step * step
                if previous < cutoff:
                    rows = raw["ema"][inst][name]
                    _bar_clock(rows, step, cutoff, now)
                    times = [bar["ts"] for bar in rows]
                    if len(times) < entry.bt.WINDOW + 1 or times != list(range(cutoff - step * len(times), cutoff, step)):
                        raise Gap(f"{name} has incomplete held-cross history at {cutoff}")
                    ema.setdefault(inst, {})[name] = rows
        except SOURCE_ERRORS as error:
            gaps.setdefault(inst, f"Carry or execution evidence at {now}: {error}")
    return quotes, ema


def _tape(stream, span, offers, frames, funding, carried, ema_names, gaps, check, space):
    counts = dict.fromkeys(("frames", "offers", "charges", "posts"), 0)
    start, stop = span
    last, written = start - 1, 0
    # Equal-time rows must be combined before replay. The reader posts funding before closes and offers.
    merged = heapq.merge(((at, 0, offer) for at, offer in offers),
                         ((raw["ms"], 1, raw) for raw in frames),
                         ((raw["ms"], 2, raw) for raw in funding), key=lambda row: (row[0], row[1]))
    for now, rows in groupby(merged, key=lambda row: row[0]):
        if counts["frames"] % 2048 == 0:
            check()
        if not last < paired_exam.stamp(now, "frame clock") < stop:
            raise Gap(f"out-of-order frame or observation outside month at {now}")
        if now - max(start, last) > QUOTE_MS:
            gaps.setdefault("scan_clock", f"No verified execution clock after {max(start, last)}")
        frame_offers, raw, charges, posts = [], None, None, None
        for _, kind, payload in rows:
            if kind == 0:
                frame_offers.append(payload)
                if len(frame_offers) > len(carried):
                    raise Gap(f"duplicate offers at {now}")
            elif kind == 1 and raw is None:
                raw = payload
            elif kind == 2 and charges is None:
                charges, posts = payload.get("charges", []), payload.get("posts", [])
            else:
                raise Gap(f"duplicate execution or funding frame at {now}")
        if raw is None:
            gaps.setdefault("okx_quotes", f"No verified execution frame at decision or funding clock {now}")
            raw = {"quotes": {}}
        quotes, ema = _quotes(raw, carried, ema_names, last, now, gaps)
        for inst, charged in charges or []:
            if not SWAP.fullmatch(inst) or paired_exam.stamp(charged, "effective funding clock") != now:
                raise Gap(f"{inst} funding charge does not belong to frame {now}")
        for inst, charged, revision, mark, rate in posts or []:
            paired_exam.stamp(revision, "funding revision")
            if (not SWAP.fullmatch(inst) or paired_exam.stamp(charged, "effective funding clock") > now
                    or ((paired_exam.number(rate, "funding rate") or mark is not None)
                        and paired_exam.number(mark, "funding mark") <= 0)):
                raise Gap(f"{inst} has an invalid funding publication at {now}")
        frame = {"ms": now, "quotes": quotes, "costs": {}, "ema": ema, "offers": frame_offers,
                 "charges": charges or [], "posts": posts or []}
        raw_line = _json(frame)
        written += len(raw_line)
        if len(raw_line) > MAX_FRAME or written > MAX_TAPE:
            raise Gap("monthly execution tape exceeds its byte limit")
        if written > space:
            raise Gap("monthly execution tape would take the comparison stage below 60 GB free")
        stream.write(raw_line)
        for key in counts:
            counts[key] += 1 if key == "frames" else len(frame[key])
        last = now
    if stop - last > QUOTE_MS:
        gaps.setdefault("scan_clock", f"No verified month-end execution clock after {last}")
    return counts


def _month(folder, month, span, carried, gaps, receipt, scope, rank_pin, inputs, training, roster, recipe, check):
    audit = folder / f"{month}.coverage.json"
    tape = folder / f"{month}.jsonl"
    if not paired_preparation.digest_pins(inputs["pins"], paired_exam.COVERAGE):
        raise Gap(f"{month} has no complete independent source receipt inventory")
    if inputs["pins"]["okx_costs"] != inputs["execution"]:
        raise Gap(f"{month} cost coverage differs from the frozen comparison snapshot")
    basis = manifest.digest([inputs["pins"], inputs["execution"], inputs["training"], inputs["scans_sha256"],
                             inputs["frames_sha256"], inputs["funding_sha256"], rank_pin, carried, gaps, inputs.get("gaps", {})])
    if audit.exists():
        if audit.stat().st_size > MAX_PART:
            raise Gap(f"{audit.name} exceeds its document limit")
        cover = json.loads(audit.read_bytes())
        if (cover["scope"] != scope or cover["window"] != span or cover["sources"] != inputs["pins"] or cover["basis"] != basis
                or cover["tape"] != _hash(tape, check, MAX_TAPE)):
            raise Gap(f"{month} staged coverage or tape differs from this draft")
    else:
        gaps = {**gaps, **inputs.get("gaps", {})}
        ema = sorted({name for name, _ in roster} & {"ema", "ema5"})
        with tempfile.TemporaryDirectory(dir=folder, prefix=f".{month}-offers-") as temp:
            paths = []
            space = min(MAX_TAPE, shutil.disk_usage(folder).free - KEEP_FREE)
            archive = None
            for coin, contract in sorted(receipt["contracts"].items()):
                check()
                path = Path(temp) / f"{coin}.jsonl"
                try:
                    if archive is None:
                        archive = compass_replay.Archive(training, "evaluation")

                    def scans(symbol, label, clock):
                        return _pinned_rows(inputs["scans"](symbol, label, clock), inputs["scans_sha256"][symbol],
                                            f"{label} {symbol} scans", MAX_TAPE, check)

                    with path.open("wb") as stream:
                        for event in _coin_offers(archive, month, span, coin, contract, receipt["listing"][coin],
                                                  roster, recipe, scans, check):
                            raw = _json(event)
                            space -= len(raw)
                            if len(raw) > MAX_FRAME or space < 0:
                                raise Gap("decision spool exceeded its byte or free disk limit")
                            stream.write(raw)
                    paths.append(path)
                except SOURCE_ERRORS as error:
                    gaps[f"{coin} scan"] = str(error)
            readers = [_read_events(path) for path in paths]
            offers = heapq.merge(*readers, key=lambda row: row[0])
            try:
                with _file(tape, check, MAX_TAPE) as stream:
                    frames = _pinned_rows(inputs["frames"](), inputs["frames_sha256"], f"{month} execution frames", MAX_TAPE, check)
                    funding = _pinned_rows(inputs["funding"](), inputs["funding_sha256"], f"{month} funding frames", MAX_TAPE, check)
                    counts = _tape(stream, span, offers, frames, funding, carried,
                                   ema, gaps, check, shutil.disk_usage(folder).free - KEEP_FREE)
            finally:
                for rows in readers:
                    rows.close()
        cover = {"scope": scope, "window": span, "tape": _hash(tape, check, MAX_TAPE), "sources": inputs["pins"],
                 "counts": counts, "gaps": gaps, "basis": basis}
        _write(audit, cover, check)
    return {"sha256": cover["tape"], "coverage_sha256": _hash(audit, check, MAX_PART), "rank_sha256": rank_pin}, cover["gaps"]


def _label_rows(source, inst, check):
    """Index the witnessed closes with their independently evidenced dated fees and charges."""
    rows = {}
    for row in _pinned_rows(source.closes(), source.closes_sha256, f"{inst} independent closes", MAX_PART, check):
        decision, strategy, settings, variant, *_ = row
        key = paired_exam.stamp(decision, "close decision"), (strategy, settings, variant)
        if key in rows:
            raise Gap(f"duplicate independent close at {decision} for {key[1]}")
        rows[key] = row
    return rows


def _part(folder, source, start, stop, actions, check):
    import numpy as np

    coin, month = source.coin, source.month
    inst, on, off, seen = _contract(source.contract)
    source_name = f"fit_history/{coin}/{source.history.name}"
    match = paired_preparation.PART.fullmatch(source_name)
    if (match is None or match.groups() != (coin, month) or source.history.parent.name != coin
            or inst != f"{coin[:-4]}-USDT-SWAP" or not paired_exam.SHA.fullmatch(source.sha256)
            or not paired_exam.SHA.fullmatch(source.closes_sha256)):
        raise Gap(f"{coin} {month} has no unambiguous fit-history and OKX swap identity")
    name = f"settled-{coin}-{month}.bin"
    proof = folder / name.replace(".bin", ".closes.json")
    checkpoint = folder / name.replace(".bin", ".stage.json")
    basis = manifest.digest([source.sha256, source.closes_sha256, source.contract, source.first_decision_ms])
    if checkpoint.exists():
        if checkpoint.stat().st_size > MAX_PART:
            raise Gap(f"{checkpoint.name} exceeds its document limit")
        saved = json.loads(checkpoint.read_bytes())
        if saved["basis"] != basis or _hash(proof, check, MAX_PART) != saved["close"]:
            raise Gap(f"{name} changes the staged close or history source")
        if (folder / name).stat().st_size > MAX_PART:
            raise Gap(f"{name} exceeds its staged history size limit")
        paired_preparation.verify_bytes(folder / name, saved["part"], check, part=True)
        return name, saved["part"], saved["close"], saved["first"], saved["gaps"]
    if source.history.stat().st_size > MAX_PART:
        raise Gap(f"{source.history.name} exceeds the settled part size limit")
    part = fit_history.read(source.history, source.sha256)
    ms, ends, numbers = (part[key] for key in ("ms", "end", "action"))
    start_month = holdout._ms(month)
    stop_month = holdout._ms(holdout._month(holdout._index(month) + 1))
    codes = [tuple(action) for action in part["actions"].tolist()]
    side_column = round_decision.FEATURES.index("side")
    if (part["coin"].item() not in (coin, coin[:-4]) or not len(ms) or "settled_net_bps" in part
            or any(a.shape != ms.shape or a.ndim != 1 or a.dtype.kind not in "iu" for a in (ms, ends, numbers))
            or part["x"].shape != (len(ms), len(round_decision.FEATURES))
            or len(codes) != len(set(codes)) or np.any((numbers < 0) | (numbers >= len(codes)))
            or np.any((ms < max(start, start_month)) | (ms >= min(stop, stop_month)))
            or int(ms.min()) != source.first_decision_ms):
        raise Gap(f"{coin} {month} history rows disagree with their pinned partition")
    by_strategy = {(name, variant) for name, _, variant in actions}
    if any((code[0], code[2]) in by_strategy and code not in actions for code in (codes[i] for i in np.unique(numbers))):
        raise Gap(f"{coin} {month} history settings differ from the frozen seed roster")
    keep = np.flatnonzero(np.asarray([action in actions for action in codes])[numbers])
    if not len(keep):
        return None
    closes = _label_rows(source, inst, check)
    output, missing, keys = [], {}, set()
    for i in keep:
        decision, end, number = int(ms[i]), int(ends[i]), int(numbers[i])
        key = decision, codes[number]
        if key in keys:
            raise Gap(f"{coin} {month} duplicates a history outcome at {decision}")
        keys.add(key)
        row = closes.get(key)
        try:
            if row is None:
                raise Gap("missing close witness")
            _, _, _, _, side, opened, closed, observed, entry_px, exit_px, fee_in, fee_out, charges = row
            opened, closed, observed = (paired_exam.stamp(value, "close witness clock") for value in (opened, closed, observed))
            if (not max(on, seen) <= decision <= opened <= end == closed < off or observed < closed
                    or type(side) is not int or side not in (-1, 1) or side != part["x"][i, side_column]):
                raise Gap("close witness disagrees with the decision, side, fill time or swap lifetime")
            paired_exam.dated_fill_values(name, closed, entry_px, exit_px, fee_in, fee_out)
            if (type(charges) is not list or charges != sorted(set(charges))
                    or any(not opened < paired_exam.stamp(at, "applicable charge") <= closed for at in charges)):
                raise Gap("close witness has invalid applicable charge clocks")
        except SOURCE_ERRORS as error:
            missing.setdefault(str(error), decision)
            row = None  # The reader withholds the refit at the first eligible unresolved decision.
        output.append(row)
    if shutil.disk_usage(folder).free <= KEEP_FREE + MAX_PART:
        raise Gap("the settled history stage needs over 60 GB free")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".settled-") as temp:
        target = Path(temp) / name
        arrays = {**part, **{key: part[key][keep] for key in ("x", "fixed", "stop", "at", "ms", "end", "known", "range", "volume", "action")},
                  "coin": np.asarray(coin[:-4])}
        sha = fit_history.write(target, arrays)
        try:
            os.link(target, folder / name)
        except FileExistsError:
            paired_preparation.verify_bytes(folder / name, sha, check, part=True)
    close_sha = _write(proof, {"inst": inst, "rows": output}, check)
    first = int(ms[keep].min())
    _write(checkpoint, {"basis": basis, "part": sha, "close": close_sha, "first": first, "gaps": missing}, check)
    return name, sha, close_sha, first, missing


def _copy_funding(folder, source, sha, span, scope, check):
    if source.name != "funding-history.json" or _hash(source, check, MAX_PART) != sha:
        raise Gap("independent funding history differs from its pin")
    # Reuse the same ledger validation and keep its publication and revision clocks intact.
    body = paired_exam.pinned_json(source, sha)
    ledger = paired_exam.Funding(body, span, scope)
    target = folder / source.name
    with _file(target, check, MAX_PART) as dest, source.open("rb") as origin:
        actual = hashlib.sha256()
        total = 0
        while raw := origin.read(manifest.CHUNK):
            check()
            total += len(raw)
            if total > MAX_PART:
                raise Gap("independent funding history exceeds its byte limit")
            actual.update(raw)
            dest.write(raw)
        if actual.hexdigest() != sha:
            raise Gap("independent funding history changed during staging")
    return ledger.covered_instruments


def stage(root, folder, code, strategies, training, sources, snapshot, snapshot_sha256, check):
    """Stage a draft from independently pinned local evidence. See PAIR-COMBINED-437.md."""
    material, _, _, _ = paired_preparation.verified_preparation(
        root, code, strategies, check, mode=comparison_costs.MODE)
    window, recipe, fit = material["window"], material["signal_recipe"], material["fit_recipe"]
    months = paired_exam.spans(window)
    roster = round_decision.actions_by_id(material["roster"])
    snapshot_bytes = comparison_costs.encode(snapshot)
    if hashlib.sha256(snapshot_bytes).hexdigest() != snapshot_sha256:
        raise Gap("no independently pinned comparison-only execution snapshot")
    if not paired_exam.SHA.fullmatch(sources.sha256):
        raise Gap("the comparison source inventory has no independent pin")
    if folder.resolve().is_relative_to(root.resolve()):
        raise Gap("use a review stage outside the Training source root")
    folder.mkdir(parents=True, exist_ok=True)
    preparation = manifest.digest(material)
    report = {"preparation": preparation, "comparison": SIMULATION, "promotion_allowed": False, "gaps": {}}
    gaps = report["gaps"]
    _write(folder / "producer-basis.json", {"preparation": preparation, "execution": snapshot_sha256,
                                             "sources": sources.sha256}, check)
    _write_bytes(folder / comparison_costs.FILE, snapshot_bytes, check)
    comparison = comparison_costs.load(folder, snapshot_sha256)
    receipts, ranks, rank_pins = {}, {}, {}
    for month in months:
        check()
        try:
            receipt, rank = opening_rank(training.data / "klines", month, sources.opening(month))
            rank_pins[month] = _write(folder / f"{month}.rank.json", receipt, check)
            receipts[month], ranks[month] = receipt, rank
        except SOURCE_ERRORS as error:
            gaps[f"{month} opening rank"] = str(error)
    if len(ranks) != len(months):
        return _report(folder, report, check)
    phase = "evaluation"
    if (compass_windows.fixed(training.windows[phase]) != window
            or {month: training.frozen["universes"][phase].get(month) for month in months} != ranks):
        gaps["ordinary cohort"] = "The Training replay calendar, rank or listing differs from the sealed opening evidence."
        return _report(folder, report, check)
    scope = paired_exam.scope(recipe, material["recipes"], material["roster"], material["cap"]["limit"], ranks)
    report["scope"] = scope
    try:
        carried = _spans(months, receipts, material["recipes"])
    except SOURCE_ERRORS as error:
        gaps["carry inventory"] = str(error)
        return _report(folder, report, check)
    training_pin = manifest.digest([training.frozen["decision_inputs"], training.frozen["candles"][phase],
                                    training.cmom.get(phase, {})])
    history_start = material["history"]["span"][0]
    fund_sha, funding_instruments = None, frozenset()
    try:
        funding, pin = sources.funding_history(scope, [history_start, window[0]])
        funding_instruments = _copy_funding(folder, funding, pin, [history_start, window[0]], scope, check)
        fund_sha = pin
    except SOURCE_ERRORS as error:
        gaps["pre-exam funding"] = str(error)
    parts, closes, first, label_gaps = {}, {}, {}, {}
    actions = {(a["strategy"], a["settings_id"], exit_) for a in material["actions"] for exit_ in a["allowed_exits"]}
    seen = {}
    try:
        inventory, inventory_sha = sources.label_inventory(scope, [history_start, window[1]])
        if (manifest.digest(inventory) != inventory_sha or inventory["scope"] != scope
                or inventory["execution"] != snapshot_sha256 or inventory["window"] != [history_start, window[1]]
                or len(inventory["parts"]) + len(inventory["gaps"]) > MAX_LABEL_PARTS
                or inventory["parts"].keys() & inventory["gaps"].keys()):
            raise Gap("settled source inventory differs from its pin or partition limit")
        planned = {}
        for key, (part_pin, close_pin) in inventory["parts"].items():
            coin, month = key.split(" ")
            if (not COIN.fullmatch(coin) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month)
                    or not all(paired_exam.SHA.fullmatch(pin) for pin in (part_pin, close_pin))):
                raise Gap(f"{key} has no valid settled history inventory pin")
            planned[coin, month] = part_pin, close_pin
        for key, why in inventory["gaps"].items():
            coin, month = key.split(" ")
            if not COIN.fullmatch(coin) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month) or not isinstance(why, str) or not why:
                raise Gap(f"{key} has no named settled history gap")
            label_gaps[coin, month] = why
        report["settled_inventory"] = inventory_sha
        for i, item in enumerate(sources.label_parts(scope, [history_start, window[1]])):
            check()
            if i >= MAX_LABEL_PARTS:
                raise Gap("settled source inventory exceeds its part limit")
            key = item.coin, item.month
            if key in seen:
                label_gaps[key] = "duplicate history partition"
                continue
            seen[key] = item.sha256
            if planned.get(key) != (item.sha256, item.closes_sha256):
                label_gaps[key] = "history part differs from the independently pinned inventory"
                continue
            try:
                result = _part(folder, item, history_start, window[1], actions, check)
                if result:
                    name, parts_sha, closes_sha, bounds, missing = result
                    if fund_sha and item.contract[0] not in funding_instruments:
                        label_gaps[key] = f"{item.contract[0]} lacks independent pre-exam funding coverage"
                    parts[name], closes[name], first[name] = parts_sha, closes_sha, bounds
                    if missing:
                        gaps[name] = {why: at for why, at in missing.items()}
            except SOURCE_ERRORS as error:
                label_gaps[key] = str(error)
        for key in planned.keys() - seen.keys():
            label_gaps[key] = "pinned history partition was unavailable"
    except SOURCE_ERRORS as error:
        gaps["settled inventory"] = str(error)
        label_gaps["inventory", min(months)] = str(error)
    for name, pin in material["history"]["parts"].items():
        key = paired_preparation.PART.fullmatch(name).groups()
        if seen.get(key) != pin:
            label_gaps[key] = "Missing exact part from approved pre-exam history"
    for (coin, month), why in label_gaps.items():
        gaps[f"{coin} {month} settled source"] = why

    tapes = {}
    for month, span in months.items():
        check()
        instruments, month_gaps = carried[month]
        for inst in instruments:
            try:
                comparison.require(inst)
            except comparison_costs.CostGap as error:
                month_gaps[inst] = str(error)
        for (coin, label_month), why in label_gaps.items():
            if span[0] != window[0] and (label_month not in months or label_month < month):
                month_gaps[f"{coin} {label_month} settled source"] = why
        try:
            inputs = sources.month(month, span, instruments, scope, training_pin, snapshot_sha256)
            if inputs["training"] != training_pin or inputs["execution"] != snapshot_sha256:
                raise Gap("month evidence differs from the pinned Training decision or cost source")
            tapes[month], month_gaps = _month(folder, month, span, instruments, month_gaps, receipts[month],
                                             scope, rank_pins[month], inputs, training, roster, recipe, check)
            if month_gaps:
                gaps[month] = month_gaps
        except SOURCE_ERRORS as error:
            gaps[month] = str(error)
    if fund_sha and parts and len(tapes) == len(months):
        info = {"schema": 3, "venue": "OKX", "window": window, "preparation": preparation, "fit_recipe": fit,
                "opening_scope": material["scope"], "scope": scope, "months": tapes,
                comparison_costs.PIN: snapshot_sha256,
                "settled": {"start_ms": history_start, "parts": parts, "closes": closes,
                            "first_decision_ms": first, "funding_sha256": fund_sha},
                "comparison": {"label": SIMULATION, "execution_sha256": snapshot_sha256, "promotion_allowed": False},
                "provenance": {"sources": sources.sha256, "training": training_pin,
                               "settled_inventory": report.get("settled_inventory")}}
        paired_exam.settled_manifest(info, material["seed_cutoff"], window)
        report["manifest_sha256"] = _write(folder / "manifest.json", info, check)
    return _report(folder, report, check)
