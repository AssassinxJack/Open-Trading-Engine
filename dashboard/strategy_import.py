"""What the operator brings into the Strategy Manager.

A Pine or Python script is saved as the text it is: never run, parsed or translated. A builder makes the strategy from it.
Compass JSON (FORMAT, what Export writes) is one of the engine's own strategies with its own settings, checked strictly."""
from __future__ import annotations

import json
import re
from typing import Any, Dict
from urllib.parse import urlsplit

from dashboard.gear_store import Refused

FORMAT = "compass-strategy"
MOST_TEXT = 100_000   # characters pasted
TOP = {"format", "format_version", "name", "description", "version", "rules", "parameters", "ranges", "source"}
SOURCE = {"kind", "url", "author", "licence"}


def words(got: Any, what: str, most: int = 200, need: bool = False) -> str:
    if got is None and not need:
        return ""
    if not isinstance(got, str) or len(got) > most or re.search(r"[\x00-\x08\x0b-\x1f\x7f]", got.replace("\r", "")) or need and not got.strip():
        raise Refused(f"{what}: use 1 to {most:,} plain characters." if need else f"{what}: use at most {most:,} plain characters.")
    return got.strip()


def link(got: Any) -> str:
    got = words(got, "Link", 500)
    try:
        url = urlsplit(got)
        good = not got or url.scheme in ("http", "https") and bool(url.hostname) and "@" not in url.netloc and not re.search(r"[\s\"'<>\\]", got)
    except ValueError:
        good = False
    if not good:
        raise Refused("Link: use a full http or https address.")
    return got


def _once(pairs):
    got = dict(pairs)
    if len(got) != len(pairs):
        raise ValueError("a name is written twice")
    return got


def _never(name):
    raise ValueError(f"{name} is not a number")


def read(kind: Any, text: Any, *, title=None, url=None, author=None, licence=None) -> Dict[str, Any]:
    """One paste as the entry it becomes: {"title", "script"} or {"package"}. Refused, with a plain reason, when it cannot be."""
    if kind not in ("pine", "python", "json"):
        raise Refused("Choose Pine, Python or Compass JSON.")
    if not isinstance(text, str) or not text.strip() or len(text) > MOST_TEXT or "\0" in text:
        raise Refused(f"Paste the script itself: 1 to {MOST_TEXT:,} characters.")
    source = {"kind": kind, "url": link(url), "author": words(author, "Author"), "licence": words(licence, "Licence")}
    if kind != "json":
        return {"title": words(title, "Name", 60, need=True), "script": {**source, "text": text}}
    try:
        got = json.loads(text, object_pairs_hook=_once, parse_constant=_never)
    except (ValueError, RecursionError):
        raise Refused("This is not valid Compass JSON.") from None
    if not isinstance(got, dict) or got.get("format") != FORMAT or got.get("format_version") != 1 or not got.keys() <= TOP:
        raise Refused("This is not a Compass strategy file (format compass-strategy, version 1).")
    said, rules, settings = got.get("source") or {}, got.get("rules"), {key: got.get(key) or {} for key in ("parameters", "ranges")}
    if not isinstance(said, dict) or not said.keys() <= SOURCE or not isinstance(rules, dict) or rules.keys() != {"engine"} or not isinstance(rules["engine"], str):
        raise Refused("The rules or the source of this file are not in the Compass format.")
    return {"package": {
        "format": FORMAT, "format_version": 1, "name": words(title, "Name", 60) or words(got.get("name"), "Name", 60, need=True),
        "description": words(got.get("description"), "Description", 1000), "version": words(got.get("version"), "Version", 20) or "1", "rules": rules, **settings,
        "source": {"kind": "json", "url": source["url"] or link(said.get("url")), "author": source["author"] or words(said.get("author"), "Author"),
                   "licence": source["licence"] or words(said.get("licence"), "Licence")}}}
