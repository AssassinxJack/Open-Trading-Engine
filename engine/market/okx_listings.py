"""OKX swap listings and announced delistings, as known at decision time.

Public endpoints only (no key): the SWAP instrument list (listTime) and the
delisting announcements list. Nothing here skips a coin or feeds a model.
Announcement history is only the pages OKX returns now, so older notices are missing.
"""
from __future__ import annotations

import calendar
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as REPO  # noqa: E402
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from state import atomic_write, read_json_object  # noqa: E402

DAY = 86_400_000
INST_PATH = "/api/v5/public/instruments"
ANN_PATH = "/api/v5/support/announcements"
ANN_TYPE = "announcements-delistings"
HISTORY_NAME = "okx_listings_history.json"
NOTE = ("Announcement history is only the pages OKX's public announcements API "
        "returns when the file is built (recent pages, not a full archive). "
        "listTime is the listing instant of swaps still on the instrument list, "
        "so days_listed is point-in-time for those. A swap already gone from the "
        "list has no listTime here. delist_announced uses the announcement time, "
        "never the delist date before that announcement existed.")
_STOP = {"OKX", "USDT", "USDC", "USD", "SWAP", "PERP", "PERPETUAL", "FUTURES", "MARGIN",
         "WILL", "THE", "AND", "FOR", "NEW", "LIST", "LISTING", "DELIST", "DELISTING",
         "SEVERAL", "SPOT", "CONTRACT", "CONTRACTS"}
_MONTHS = {m: i for i, m in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1)}
_TICKER = re.compile(r"\b[A-Z][A-Z0-9]{1,14}\b")
_ISO = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")
_DMY = re.compile(r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*,?\s*(20\d{2})\b", re.I)
_MDY = re.compile(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s*(20\d{2})\b", re.I)

_CACHE: Dict[str, Any] = {"at": 0, "book": None}
_THREAD: Optional[threading.Thread] = None
_LOCK = threading.Lock()
BUDGET_S = 8.0
Get = Callable[[str, Dict[str, Any]], Any]


def coin_of(inst_id: str) -> str:
    return (inst_id or "").split("-")[0].upper()


def _ms(value: Any) -> Optional[int]:
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _nan() -> float:
    return float("nan")


def empty_fields() -> Dict[str, Any]:
    return {"days_listed": _nan(), "delist_announced": 0, "days_to_delist": _nan()}


def parse_instruments(rows: Any) -> List[Dict[str, Any]]:
    out = []
    for row in rows or []:
        if not isinstance(row, dict) or not row.get("instId"):
            continue
        out.append({"inst_id": row["instId"], "list_ms": _ms(row.get("listTime")),
                    "state": row.get("state") or ""})
    return out


def _date_ms(title: str) -> Optional[int]:
    m = _ISO.search(title or "")
    if m:
        y, mo, d = (int(x) for x in m.groups())
    else:
        m = _DMY.search(title or "") or _MDY.search(title or "")
        if not m:
            return None
        if m.re is _DMY:
            d, mon, y = int(m.group(1)), m.group(2).lower()[:3], int(m.group(3))
        else:
            mon, d, y = m.group(1).lower()[:3], int(m.group(2)), int(m.group(3))
        mo = _MONTHS[mon]
    try:
        return calendar.timegm((y, mo, d, 0, 0, 0, 0, 0, 0)) * 1000
    except (OverflowError, ValueError):
        return None


def _known_coin(title: str, start: int, end: int, tok: str, known: Set[str]) -> bool:
    """A ticker counts only when it is a SWAP base. 'BTC-margined' is not BTC."""
    if tok not in known or tok in _STOP:
        return False
    rest = title[end:]
    if rest.startswith("-") and not re.match(r"-(?:USDT|USDC|USD|SWAP)\b", rest):
        return False
    return True


def parse_announcements(details: Any, known: Optional[Set[str]] = None) -> List[Dict[str, Any]]:
    names = {c.upper() for c in (known or set())}
    out = []
    for row in details or []:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "")
        p_ms = _ms(row.get("pTime"))
        if p_ms is None:
            continue
        coins = []
        for hit in _TICKER.finditer(title):
            tok = hit.group(0)
            if _known_coin(title, hit.start(), hit.end(), tok, names) and tok not in coins:
                coins.append(tok)
        delist_ms = _date_ms(title)
        if delist_ms is not None and delist_ms < p_ms:
            delist_ms = None
        out.append({"p_ms": p_ms, "title": title, "coins": coins, "delist_ms": delist_ms,
                    "url": row.get("url") or ""})
    return out


def book_from(instruments: List[Dict[str, Any]], announcements: List[Dict[str, Any]], built_ms: int) -> Dict[str, Any]:
    return {"built_ms": built_ms, "note": NOTE, "instruments": instruments, "announcements": announcements}


def at(book: Optional[Dict[str, Any]], inst_id: str, now_ms: int) -> Dict[str, Any]:
    """Three fields as known at now_ms. A later announcement does not count."""
    fields = empty_fields()
    if not book or now_ms is None:
        return fields
    coin = coin_of(inst_id)
    rows = [r for r in (book.get("instruments") or []) if r.get("inst_id") == inst_id]
    if not rows and coin:
        rows = [r for r in book.get("instruments") or [] if coin_of(r.get("inst_id") or "") == coin]
    listed = [r["list_ms"] for r in rows if r.get("list_ms")]
    list_ms = min(listed) if listed else None
    if list_ms is not None and list_ms <= now_ms:
        fields["days_listed"] = (now_ms - list_ms) / DAY
    announced = None
    for ann in book.get("announcements") or []:
        if ann.get("p_ms") is None or ann["p_ms"] > now_ms:
            continue
        if coin and coin in (ann.get("coins") or []):
            if announced is None or ann["p_ms"] < announced["p_ms"]:
                announced = ann
    if announced is not None:
        fields["delist_announced"] = 1
        if announced.get("delist_ms") is not None:
            fields["days_to_delist"] = (announced["delist_ms"] - now_ms) / DAY
    return fields


def _details(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list) and data and isinstance(data[0], dict) and "details" in data[0]:
        return list(data[0].get("details") or [])
    if isinstance(data, dict):
        return list(data.get("details") or [])
    return []


def _total_pages(data: Any) -> int:
    block = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else data
    try:
        return max(1, int((block or {}).get("totalPage") or 1))
    except (TypeError, ValueError):
        return 1


def fetch_book(get: Get, now_ms: int, pages: int = 3) -> Dict[str, Any]:
    """Read the public instrument list and up to `pages` delisting-announcement pages."""
    instruments = parse_instruments(get(INST_PATH, {"instType": "SWAP"}))
    known = {coin_of(row["inst_id"]) for row in instruments}
    details: List[Dict[str, Any]] = []
    page = 1
    while page <= pages:
        data = get(ANN_PATH, {"annType": ANN_TYPE, "page": str(page)})
        details.extend(_details(data))
        if page >= _total_pages(data):
            break
        page += 1
    return book_from(instruments, parse_announcements(details, known), now_ms)


def merge(old: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
    """Keep every announcement already stored. A later fetch adds notices, it does not drop them."""
    inst = {row["inst_id"]: row for row in (old or {}).get("instruments") or [] if row.get("inst_id")}
    for row in new.get("instruments") or []:
        if row.get("inst_id"):
            inst[row["inst_id"]] = row
    anns: Dict[Any, Dict[str, Any]] = {}
    for ann in list((old or {}).get("announcements") or []) + list(new.get("announcements") or []):
        anns[(ann.get("p_ms"), ann.get("title"))] = ann
    ordered = sorted(anns.values(), key=lambda ann: (ann.get("p_ms") or 0, ann.get("title") or ""))
    return book_from(list(inst.values()), ordered, int(new.get("built_ms") or 0))


def save(path: Path, book: Dict[str, Any]) -> None:
    atomic_write(path, json.dumps(book, ensure_ascii=False, indent=1) + "\n", newline="\n")


def load(path: Path) -> Optional[Dict[str, Any]]:
    return read_json_object(path)


def remember(book: Dict[str, Any], now_ms: int) -> None:
    _CACHE["book"] = book
    _CACHE["at"] = now_ms


def _limited(get: Get, budget_s: float) -> Get:
    started = time.monotonic()

    def wrapped(path: str, params: Dict[str, Any]) -> Any:
        if time.monotonic() - started > budget_s:
            raise TimeoutError("listings refresh budget")
        return get(path, params)

    return wrapped


def refresh_once(get: Get, now_ms: int, save_to: Optional[Path] = None, pages: int = 3,
                 budget_s: float = BUDGET_S) -> None:
    """One public refresh. The hour stamp is set first, so a failure waits out the hour."""
    _CACHE["at"] = now_ms
    fresh = fetch_book(_limited(get, budget_s), now_ms, pages)
    book = merge(load(save_to) if save_to is not None else None, fresh)
    remember(book, now_ms)
    if save_to is not None:
        save(save_to, book)


def _loop(get: Get, save_to: Optional[Path], ttl_ms: int, pages: int) -> None:
    while True:
        try:
            refresh_once(get, int(time.time() * 1000), save_to, pages)
        except Exception:
            pass
        time.sleep(max(60.0, ttl_ms / 1000.0))


def start(get: Get, save_to: Optional[Path] = None, ttl_ms: int = 3_600_000, pages: int = 3) -> None:
    """Hourly refresh on a daemon thread. Never called from a test run."""
    global _THREAD
    if get is None or "pytest" in sys.modules:
        return
    with _LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return
        _THREAD = threading.Thread(target=_loop, args=(get, save_to, ttl_ms, pages),
                                   name="okx-listings", daemon=True)
        _THREAD.start()


def for_signal(inst_id: str, now_ms: int, get: Optional[Get] = None, save_to: Optional[Path] = None,
               ttl_ms: int = 3_600_000, pages: int = 3) -> Dict[str, Any]:
    """Fields for one signal from the cache only. Starts the hourly refresh, then returns.
    A missing cache is filled from the history file. Never calls OKX on this path."""
    try:
        start(get, save_to, ttl_ms, pages)
        if _CACHE["book"] is None and save_to is not None:
            loaded = load(save_to)
            if loaded:
                remember(loaded, int(_CACHE["at"] or now_ms))
    except Exception:
        pass
    return at(_CACHE["book"], inst_id, now_ms)
