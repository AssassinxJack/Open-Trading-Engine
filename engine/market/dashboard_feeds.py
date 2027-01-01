"""Coverage and refresh for public gold archives and Board H.6 releases."""
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import requests

from state import atomic_write
from engine.market import board_h6, extra_inputs as xi, gold_extension

GOLD = {
    "gold.jsonl": ("Gold · Hugging Face M1", "https://huggingface.co/datasets/ZombitX64/xauusd-gold-price-historical-data-2004-2025/resolve/main/XAU_1m_data.jsonl"),
    "sepaul.zip": ("Gold · Sepaul M1", "https://raw.githubusercontent.com/sepaulresearch/market-datasets/main/data/xauusd/xauusd_raw_spread_multitf.zip"),
    "dukascopy.zip": ("Gold · Dukascopy bid/ask M1", "https://codeload.github.com/kevingtlin/Market-Data-Lab/zip/refs/heads/main"),
}


def _feeds():
    yield from ((name, *spec) for name, spec in GOLD.items())


def _bounds(lines):
    first = next(lines)
    last = first
    count = 1
    for current in lines:
        if current < last:
            raise ValueError("unsorted input")
        last = current
        count += 1
    return first, last, count


def _coverage(path, name):
    if name == "gold.jsonl":
        with path.open("rb") as file:
            def days():
                for line in file:
                    stamp = json.loads(line)["Date"]
                    yield stamp[:10].replace(".", "-")
            return _bounds(days())
    with ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > 2_000_000_000:
            raise ValueError("oversized archive")
        if name == "sepaul.zip":
            with archive.open("xauusd_m1.csv") as f:
                if not next(f).startswith(b"time,open,high,low,close,"):
                    raise ValueError("unexpected gold archive")
                return _bounds(line[:10].decode("ascii") for line in f)
        bounds = []
        for side in ("bid", "ask"):
            files = sorted(n for n in archive.namelist() if re.search(fr"/xauusd_{side}_m1_\d{{4}}_\d{{2}}\.csv$", n))
            def stamps():
                for member in files:
                    with archive.open(member) as f:
                        if not next(f).startswith(b"timestamp,open,high,low,close"):
                            raise ValueError("unexpected gold candles")
                        for line in f:
                            yield int(line.split(b",", 1)[0])
            first, last, count = _bounds(stamps())
            bounds.append((first, last, count))
        return (*(datetime.fromtimestamp(ms / 1000, timezone.utc).date().isoformat()
                  for ms in (min(b[0] for b in bounds), max(b[1] for b in bounds))), sum(b[2] for b in bounds))


def _folder(root):
    return Path(root) / "data" / "dashboard_feeds"


def _saved_status(root):
    try:
        state = json.loads((_folder(root) / "coverage.json").read_text(encoding="utf-8"))
        allowed = {name for name, _, _ in _feeds()}
        state["sources"] = [row for row in state["sources"] if row["id"] in allowed]
        return state
    except (OSError, ValueError, KeyError, TypeError):
        return {"sources": [dict(id=n, label=l, start=None, end=None, rows=0, updated_s=0, error=None)
                            for n, l, _ in _feeds()], "updated_s": 0}


def status(root):
    state = _saved_status(root)
    item = dict(id=Path(gold_extension.GOLD_OVERLAY).name, label="Gold ? Direct Dukascopy bid M1",
                start=None, end=None, rows=0, updated_s=state.get("gold_updated_s", 0),
                error=state.get("gold_error"))
    data = Path(root) / "data"
    try:
        overlay = gold_extension.load(data)
        if overlay:
            item.update(gold_extension.coverage(overlay))
    except gold_extension.READ_ERRORS:
        item["error"] = "Dukascopy bid extension is invalid for this archive."
    try:
        retry_at = gold_extension.next_attempt(data)
        if retry_at is not None:
            item["next_attempt_utc"] = retry_at.isoformat()
            item["health"] = f"Next allowed Dukascopy attempt {item['next_attempt_utc']}"
    except gold_extension.READ_ERRORS:
        item["error"] = "Dukascopy retry deadline is unreadable."
    if item["error"] or item.get("checked_through_utc") or item.get("next_attempt_utc"):
        state["sources"].append(item)
    state["sources"].append(board_status(data, state=state))
    return state


def board_status(data, *, now_ms=None, state=None):
    state = state or {}
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    vintages = xi.us_m2_archive(Path(data) / "m2")
    eligible = {day: levels for day, levels in vintages.items()
                if int(board_h6.eligible_at(date.fromisoformat(day)).timestamp() * 1000) <= now_ms}
    saved = sorted(day for day, levels in eligible.items() if levels)
    latest = max(eligible, default=None)
    error = state.get("board_error")
    if latest is None:
        health = "No eligible Board H.6 release"
    elif not eligible[latest]:
        health = f"Release {latest} is missing or has an incomplete YoY window"
    elif xi._m2_at(xi.us_m2_series(eligible), now_ms) is None:
        health = f"Latest eligible observation is stale (release {latest})"
    else:
        health = f"Eligible through release {latest}"
    return dict(id=board_h6.ARCHIVE, label="US M2 ? Federal Reserve Board H.6",
                start=saved[0] if saved else None, end=saved[-1] if saved else None, rows=len(saved),
                updated_s=state.get("board_updated_s", 0), health=health,
                current=bool(latest and health.startswith("Eligible")), missing_releases=len(eligible) - len(saved),
                error=error)


def _download(url, draft, tag, limit):
    headers = {"If-None-Match": tag} if tag else {}
    with requests.get(url, headers=headers, stream=True, timeout=(10, 90)) as response:
        if response.status_code == 304 and tag:
            return None
        response.raise_for_status()
        with draft.open("wb") as file:
            for chunk in response.iter_content(512 * 1024):
                if file.tell() + len(chunk) > limit:
                    raise ValueError("download exceeds size limit")
                file.write(chunk)
        return response.headers.get("ETag", "")


def refresh(root, *, import_existing=False, incremental=False):
    folder = _folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    state = _saved_status(root)
    if incremental:
        try:
            board_h6.refresh(folder.parent)
            state.update(board_error=None, board_updated_s=time.time())
        except board_h6.UPDATE_ERRORS as exc:
            state["board_error"] = str(exc)
        try:
            if gold_extension.refresh(folder.parent) is None:
                state.update(gold_error=None, gold_updated_s=time.time())
        except gold_extension.READ_ERRORS as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            state["gold_error"] = f"Dukascopy update failed ({detail})"
        state["updated_s"] = time.time()
        atomic_write(folder / "coverage.json", json.dumps(state))
        return status(root)
    previous = {s["id"]: s for s in state["sources"]}
    state["sources"] = []
    for name, label, url in _feeds():
        item = previous.get(name, dict(start=None, end=None, rows=0, updated_s=0))
        item.update(id=name, label=label, error=None)
        target = folder / name
        draft = folder / (name + ".part")
        try:
            local = import_existing or name == Path(gold_extension.GOLD_ARCHIVE).name
            if local:
                tag = ""
            else:
                tag = _download(url, draft, item.get("etag") if target.is_file() else None,
                                900_000_000)
            if tag is not None:
                start, end, rows = _coverage(target if local else draft, name)
                if (date.fromisoformat(start) > date.fromisoformat(end) or rows < item["rows"]
                        or (item["end"] and end < item["end"]) or (item["start"] and start > item["start"])):
                    raise ValueError("coverage regressed")
                if not local:
                    draft.replace(target)
                item.update(start=start, end=end, rows=rows, etag=tag)
            item["updated_s"] = time.time()
        except Exception as exc:
            item["error"] = f"Update failed ({type(exc).__name__})"
        finally:
            draft.unlink(missing_ok=True)
        state["sources"].append(item)
    state["updated_s"] = time.time()
    atomic_write(folder / "coverage.json", json.dumps(state))
    return status(root)
