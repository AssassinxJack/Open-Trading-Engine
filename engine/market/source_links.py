"""The address of each public data source, and the one key among them, as the owner set them on the Data sources panel.

The readers keep their own addresses in their own code. A request that starts with a source's own address goes to the changed one
instead; without a change it goes out exactly as before. One file holds every change, and a link and its key stand in it as one
pair, so a key can never go to an address it was not typed for. Rollback: older code does not read the file and asks the first
address with the first key (coinalyze_key.txt, never changed here).

Not in this list, so never changeable: OKX (Live's prices and orders go to one address), the price streams, and the sources whose
address is part of the training code or of a checked archive.
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import requests

from tools.paths import BOT

FILE = "data_source_keys.json"   # {source: {"now": {"link", "key"} or null, "before": the same}}; null: as the code has it
FIRST_KEY = {"coinalyze": "coinalyze_key.txt"}
LINKS = {
    "binance": "https://fapi.binance.com", "coinbase": "https://api.exchange.coinbase.com", "deribit": "https://www.deribit.com",
    "yahoo": "https://query1.finance.yahoo.com", "farside": "https://farside.co.uk", "cboe": "https://cdn.cboe.com",
    "treasury": "https://home.treasury.gov", "newyorkfed": "https://markets.newyorkfed.org", "fred": "https://fred.stlouisfed.org",
    "ecb": "https://data-api.ecb.europa.eu", "boj": "https://www.stat-search.boj.or.jp", "feargreed": "https://api.alternative.me",
    "coinmarketcap": "https://api.coinmarketcap.com", "coinmetrics": "https://community-api.coinmetrics.io",
    "defillama": "https://stablecoins.llama.fi", "bybit": "https://api.bybit.com", "bitfinex": "https://api-pub.bitfinex.com",
    "coinalyze": "https://api.coinalyze.net/v1", "coinpaprika": "https://api.coinpaprika.com", "calendar": "https://nfs.faireconomy.media",
    "whales": "https://t.me", "gdelt": "https://data.gdeltproject.org", "worldbank": "https://www.worldbank.org"}
_LOCK = threading.Lock()
_LAST: Dict[Path, Dict[str, Dict[str, Any]]] = {}


class Unsafe(ValueError):
    """Why an address or a key is not used, in plain words. Never holds the key."""


def place(root: Optional[Path] = None) -> Path:
    return Path(root or os.environ.get("OKX_FROZEN_FROM") or BOT) / FILE


def _read(path: Path) -> Dict[str, Dict[str, Any]]:
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except OSError:
        raise Unsafe(f"{FILE} can not be read") from None
    except (ValueError, RecursionError):
        got = None
    if not isinstance(got, dict):
        raise Unsafe(f"{FILE} is damaged")
    for source, entry in got.items():
        if not isinstance(entry, dict) or "now" not in entry:
            raise Unsafe(f"{FILE} is damaged")
        for pair in (entry["now"], entry.get("before")):
            if pair is None:
                continue
            if not isinstance(pair, dict) or not isinstance(pair.get("key", ""), str):
                raise Unsafe(f"{FILE} is damaged")
            try:
                _url(pair.get("link"))
            except Unsafe:
                raise Unsafe(f"{FILE} is damaged") from None
            if source in FIRST_KEY and "key" not in pair:
                raise Unsafe(f"{FILE} is damaged")
    return got


def current(root: Optional[Path] = None, *, strict: bool = False) -> tuple[Dict[str, Dict[str, Any]], str]:
    """Re-read every time. Keep a whole, last good snapshot while a present file is unreadable."""
    path = place(root).absolute()
    with _LOCK:
        try:
            got = _read(path)
        except Unsafe as error:
            if strict:
                raise
            return _LAST.get(path, {}), str(error)
        if got:
            _LAST[path] = got
        else:
            _LAST.pop(path, None)
        return got, ""


def saved(root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    return current(root, strict=True)[0]


def link(source: str, root: Optional[Path] = None) -> str:
    return ((current(root)[0].get(source) or {}).get("now") or {}).get("link") or LINKS[source]


def key(source: str, first: Optional[Path] = None) -> str:
    """The key that belongs to the link of now; "" when there is none. first: the file of the key as it was before any change here."""
    first = first or place().parent / FIRST_KEY[source]
    return key_for((current(first.parent)[0].get(source) or {}).get("now"), first)


def key_for(now: Optional[dict], first: Path) -> str:
    if now:   # An explicit empty key in a saved pair means cleared; only a missing pair uses the fallback.
        return now.get("key") or ""
    try:
        return first.read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def public(host: str, look=socket.getaddrinfo) -> bool:
    """Every address behind the name lies on the open internet: not this PC, not the home network, not the VPN."""
    try:
        found = {row[4][0].partition("%")[0] for row in look(host, 443, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        raise Unsafe("this address does not exist or can not be found now") from None
    for text in found:
        ip = ipaddress.ip_address(text)
        inside = [ip, *(x for x in (getattr(ip, "ipv4_mapped", None), getattr(ip, "sixtofour", None)) if x)]
        if ip.version == 6 and ip in ipaddress.ip_network("64:ff9b::/96"):
            inside.append(ipaddress.ip_address(int(ip) & 0xFFFFFFFF))
        if any(not x.is_global or x.is_multicast or getattr(x, "is_site_local", False) for x in inside):
            return False
        if ip.version == 6 and int(ip) >> 32 == 0:
            return False
    return bool(found)


def _url(text: Any):
    try:
        url = urlsplit(text if isinstance(text, str) and len(text) <= 200 and text.isascii() and text.isprintable() and not set(text) & set(" \\%") else "")
        good = url.scheme == "https" and url.hostname and "@" not in url.netloc and "?" not in text and "#" not in text and (url.port is None or url.port > 0)
    except ValueError:
        good = False
    if not good:
        raise Unsafe("use a whole https:// address, without a name, password, ? or #")
    return url


def checked(text: Any, look=socket.getaddrinfo) -> str:
    """The typed link when it may be used, without a slash at its end."""
    url = _url(text)
    if not public(url.hostname, look):
        raise Unsafe("this address lies inside this PC or the home network; only addresses on the internet are used")
    return text.rstrip("/")


def source_of(url: str) -> Optional[str]:
    return next((s for s, first in LINKS.items() if url == first or url.startswith((first + "/", first + "?"))), None)


def get(url: str, *, send=None, **kw: Any) -> Any:
    """requests.get, with the source's own address changed for the one the owner set."""
    return request("GET", url, send=send or (lambda _method, to, **k: requests.get(to, **k)), **kw)


def request(method: str, url: str, *, send=requests.request, looked_up=None, **kw: Any) -> Any:
    """looked_up: called between the lookup of a changed link and its sending, for a reader whose leave to ask may have ended meanwhile."""
    source = source_of(url)
    if source is None:
        return send(method, url, **kw)
    root = place().parent
    now = (current(root)[0].get(source) or {}).get("now")
    keyed = source in FIRST_KEY
    if keyed:
        if (kw.get("headers") or {}).get("api_key") != key_for(now, root / FIRST_KEY[source]):
            raise Unsafe("the key was changed a moment ago; the next look uses the new one")
    changed = now and now["link"] != LINKS[source]
    if not changed and not keyed:
        return send(method, url, **kw)
    # Looked up again at every use, and no other address is followed. A name that changes its address in between can not
    # reach the home network either: https first asks for a certificate on that name.
    to = checked(now["link"]) + url[len(LINKS[source]):] if changed else url
    if changed and looked_up:
        looked_up()
    got = send(method, to, **{**kw, "allow_redirects": False})
    if 300 <= got.status_code < 400:
        raise Unsafe(f"the link of {source} sends the reader on to another address; that is not followed")
    return got
