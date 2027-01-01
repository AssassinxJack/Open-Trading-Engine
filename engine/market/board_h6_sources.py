"""Board-only acquisition and versioned, checksummed source storage."""

import gzip
import hashlib
import json
import re
import sqlite3
import time
import zlib
from calendar import month_name
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from fractions import Fraction
from html.parser import HTMLParser
from http.client import HTTPException, HTTPResponse, HTTPSConnection
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

BOARD = "https://www.federalreserve.gov"
INDEX = BOARD + "/releases/h6/releaseDates.json"
ROBOTS = BOARD + "/robots.txt"
START = date(2019, 12, 1)
PRODUCT = "BoardH6Archive"
USER_AGENT = PRODUCT + "/1.0"
SOURCE_LIMIT = 4 * 1024 * 1024
TRAILER_LIMIT = 8 * 1024
PARSE_ERRORS = (ValueError, KeyError, TypeError, AttributeError)


def sha256(body):
    return hashlib.sha256(body).hexdigest()


def months(start, end):
    current = start.replace(day=1)
    while current <= end:
        yield current
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)


def release_url(day):
    return BOARD + f"/releases/h6/{day:%Y%m%d}/"


def calendar_url(month, *, numeric=False):
    month_part = f"{month.month:02d}" if numeric else month_name[month.month]
    return BOARD + f"/newsevents/{month.year}-{month_part}.htm"


def index_dates(body):
    result = set()
    for year in json.loads(body):
        for month in year["Months"]:
            for entry in month["Dates"]:
                value = entry.rstrip("*")
                day = datetime.strptime(value, "%Y%m%d").date()
                if day.strftime("%Y%m%d") != value or value[:6] != month["MonthValue"]:
                    raise ValueError(f"Invalid H.6 archive date {value!r}")
                if value[:4] != year["yearValue"] or day in result:
                    raise ValueError(f"Duplicate or invalid H.6 archive date {value!r}")
                result.add(day)
    if not result:
        raise ValueError("Board H.6 archive date index is empty")
    return result


class CalendarText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tag = None
        self.parts = []
        self.paragraphs = []
        self.titles = []
        self.headings = []
        self.in_releases = False

    def handle_starttag(self, tag, attrs):
        if tag in {"p", "title", "h4"}:
            self.tag, self.parts = tag, []

    def handle_data(self, data):
        if self.tag:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == self.tag:
            value = " ".join("".join(self.parts).split())
            if value:
                if tag == "h4":
                    self.headings.append(value)
                    self.in_releases = value == "Statistical Releases"
                elif tag == "title":
                    self.titles.append(value)
                elif self.in_releases:
                    self.paragraphs.append(value)
            self.tag = None


def calendar_dates(body, month):
    parser = CalendarText()
    parser.feed(body.decode("utf-8-sig"))
    label = f"{month_name[month.month]} {month.year}"
    if f"Federal Reserve Board - Calendar: {label}" not in parser.titles:
        raise ValueError(f"Calendar page does not match {label}")
    if "Statistical Releases" not in parser.headings:
        raise ValueError(f"Calendar has no statistical releases section for {label}")
    days = set()
    for index, value in enumerate(parser.paragraphs):
        if re.fullmatch(r"H\.6\s*[-–]\s*Money Stock (?:and Debt )?Measures", value, re.I):
            payload = parser.paragraphs[index + 1:index + 2]
            if not payload or not re.fullmatch(r"\d{1,2}(?:\s*,\s*\d{1,2})*", payload[0]):
                raise ValueError(f"Unexpected H.6 calendar days for {label}: {payload}")
            days.update(month.replace(day=int(day)) for day in payload[0].split(","))
    if not days:
        raise ValueError(f"Calendar has no H.6 release dates for {label}")
    return days


def robots_policy(body):
    text = body.decode("utf-8-sig")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", text):
        raise ValueError("robots.txt contains a prohibited control character")
    product = PRODUCT.lower()
    groups = {}
    agents = set()
    has_rules = False
    for line in re.split(r"\r\n|\r|\n", text):
        field, separator, value = line.partition("#")[0].partition(":")
        field, value = field.strip(" \t").lower(), value.strip(" \t")
        if (field not in {"user-agent", "allow", "disallow"} or not separator) and re.match(
            r"(?:user-agent|allow|disallow)(?![a-z0-9_-])", field
        ):
            raise ValueError("robots.txt has a malformed directive")
        if not separator:
            continue
        if field == "user-agent":
            if not re.fullmatch(r"[a-zA-Z0-9_-]+|\*", value):
                raise ValueError("robots.txt has no usable user-agent policy")
            if has_rules:
                agents.clear()
                has_rules = False
            agent = value.lower()
            agents.add(agent)
            groups.setdefault(agent, [])
        elif field in {"allow", "disallow", "crawl-delay", "request-rate"}:
            if field in {"allow", "disallow"} and (
                not agents or (value and (
                    not value.startswith("/") or re.search(r"\s|\$(?!\Z)|%(?![0-9a-fA-F]{2})", value)
                ))
            ):
                raise ValueError("robots.txt has an invalid access rule")
            has_rules = bool(agents)
            for agent in agents & {product, "*"}:
                groups[agent].append((field, value))
    if not groups:
        raise ValueError("robots.txt has no usable user-agent policy")

    # Give the standard parser one group so its substring fallback cannot select another agent.
    lines = [f"User-agent: {PRODUCT}"]
    delay, rate = 0, Fraction(0)
    for field, value in groups.get(product, groups.get("*", ())):
        if field in {"allow", "disallow"}:
            lines.append(f"{field}: {value}")
        elif field == "crawl-delay" and value.isdecimal():
            delay = max(delay, int(value))
        elif field == "request-rate":
            before, _, after = value.partition("/")
            requests, seconds = before.strip(), after.strip()
            if requests.isdecimal() and seconds.isdecimal() and int(requests):
                rate = max(rate, Fraction(int(seconds), int(requests)))
    lines.extend((f"Crawl-delay: {delay}", f"Request-rate: {rate.denominator}/{rate.numerator}"))
    policy = RobotFileParser(ROBOTS)
    policy.parse(lines)
    return policy


@dataclass(frozen=True)
class Source:
    id: int | None
    url: str
    fetched_utc: str
    status: int
    etag: str | None
    last_modified: str | None
    digest: str | None
    body: bytes | None

    def provenance(self):
        return {
            "cache_id": self.id,
            "url": self.url,
            "fetched_utc": self.fetched_utc,
            "http_status": self.status,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "sha256": self.digest,
        }


class SourceIntegrityError(ValueError):
    """A stored response failed decompression or checksum verification."""


class SourceStore:
    def __init__(self, path, *, readonly=False):
        self.db = sqlite3.connect(path.resolve().as_uri() + ("?mode=ro" if readonly else ""), uri=True)
        if not readonly:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS source (
                    id INTEGER PRIMARY KEY,
                    url TEXT NOT NULL,
                    fetched_utc TEXT NOT NULL,
                    status INTEGER NOT NULL,
                    etag TEXT,
                    last_modified TEXT,
                    digest TEXT,
                    compressed BLOB
                );
                CREATE INDEX IF NOT EXISTS source_url ON source(url, id DESC);
                CREATE TABLE IF NOT EXISTS access_pause (
                    until_utc TEXT NOT NULL,
                    status INTEGER NOT NULL
                );
            """)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def load(self, *, id=None, url=None, successful=False):
        if id is not None:
            row = self.db.execute("SELECT * FROM source WHERE id = ?", (id,)).fetchone()
        else:
            status = " AND status = 200" if successful else ""
            row = self.db.execute(
                f"SELECT * FROM source WHERE url = ?{status} ORDER BY id DESC LIMIT 1", (url,)
            ).fetchone()
        if row is None:
            return None
        *metadata, compressed = row
        try:
            body = gzip.decompress(compressed) if compressed is not None else None
        except (gzip.BadGzipFile, EOFError, TypeError, zlib.error) as exc:
            raise SourceIntegrityError(f"Invalid compressed source for {metadata[1]} (id {metadata[0]})") from exc
        source = Source(*metadata, body)
        if (sha256(body) if body is not None else None) != source.digest:
            raise SourceIntegrityError(f"Source checksum mismatch for {source.url} (id {source.id})")
        return source

    def load_cached(self, url, *, successful=False, validate=None):
        """Return a reusable response for online refresh."""
        try:
            source = self.load(url=url, successful=successful)
        except SourceIntegrityError:
            return None
        if source and source.status == 200 and validate is not None:
            try:
                validate(source.body)
            except PARSE_ERRORS:
                return None
        return source

    def save(self, url, status, headers, body):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        digest = sha256(body) if body is not None else None
        compressed = gzip.compress(body, mtime=0) if body is not None else None
        with self.db:
            ident = self.db.execute(
                "INSERT INTO source VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)",
                (url, now, status, headers.get("ETag"), headers.get("Last-Modified"), digest, compressed),
            ).lastrowid
        return self.load(id=ident)


class AccessStopped(RuntimeError):
    """The host refused access or asked clients to slow down."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HeaderReader:
    def __init__(self, stream):
        self.stream = stream
        self.last_line = b""
        self.complete_lines = True

    def readline(self, limit):
        self.last_line = self.stream.readline(limit)
        self.complete_lines &= self.last_line.endswith(b"\r\n")
        return self.last_line


class BoardResponse(HTTPResponse):
    def begin(self):
        if self.headers is not None:
            return
        stream = self.fp
        self.fp = reader = HeaderReader(stream)
        try:
            super().begin()
        finally:
            self.fp = stream
        if not reader.complete_lines or reader.last_line != b"\r\n" or self.headers.defects:
            raise HTTPException("Incomplete or malformed Board response headers")


class BoardHTTPSConnection(HTTPSConnection):
    response_class = BoardResponse


class BoardHTTPSHandler(HTTPSHandler):
    def https_open(self, request):
        return self.do_open(BoardHTTPSConnection, request, context=self._context)


def robots_framing(headers, *, has_body):
    lengths = headers.get_all("Content-Length", [])
    encodings = headers.get_all("Transfer-Encoding", [])
    if lengths:
        if len(lengths) != 1 or encodings or not re.fullmatch(r"[0-9]+", lengths[0].strip(" \t")):
            raise AccessStopped("Cannot check Board robots policy: ambiguous response framing")
        # Compare as text first to bound conversion even for an enormous decimal header.
        digits = lengths[0].strip(" \t").lstrip("0") or "0"
        if len(digits) > len(str(SOURCE_LIMIT)) or int(digits) > SOURCE_LIMIT:
            raise AccessStopped("Cannot check Board robots policy: response exceeds size limit")
        return int(digits)
    if len(encodings) == 1 and encodings[0].strip(" \t").lower() == "chunked":
        return None
    if encodings or has_body:
        raise AccessStopped("Cannot check Board robots policy: ambiguous response framing")
    return None


def read_robots_trailers(stream, remaining):
    remaining = min(remaining, TRAILER_LIMIT)
    while True:
        line = stream.readline(remaining + 1)
        remaining -= len(line)
        if remaining < 0:
            raise AccessStopped("Cannot check Board robots policy: chunk trailers exceed size limit")
        if line == b"\r\n":
            return
        field = re.fullmatch(rb"([!#$%&'*+.^_`|~0-9A-Za-z-]+):[\t\x20-\x7e\x80-\xff]*\r\n", line)
        if not field:
            raise AccessStopped("Cannot check Board robots policy: incomplete or malformed chunked response trailers")
        # These fields are defined for trailer use and have no role in the Board access decision.
        if field[1].lower() not in {b"server-timing", b"content-digest", b"repr-digest"}:
            raise AccessStopped("Cannot check Board robots policy: unsafe chunk trailer")


def read_robots_body(response):
    if any(value.strip().lower() != "identity" for value in response.headers.get_all("Content-Encoding", [])):
        raise AccessStopped("Cannot check Board robots policy: unsupported content encoding")
    length = robots_framing(response.headers, has_body=True)
    if length is not None:
        body = response.read(length + 1)
        if len(body) != length:
            raise AccessStopped("Cannot check Board robots policy: incomplete response body")
        return body

    # http.client tolerates EOF in the trailer and discards chunk delimiters without checking them.
    # Read the framed stream here so EOF cannot turn a truncated policy into permission.
    connection = response.fp if isinstance(response, HTTPError) else response
    stream = connection.fp
    body = bytearray()
    remaining = SOURCE_LIMIT
    while True:
        line = stream.readline(1024)
        match = re.fullmatch(rb"([0-9a-fA-F]+)(?:;[^\r\n]*)?\r\n", line)
        if not match:
            break
        size = int(match[1], 16)
        remaining -= len(line) + (size + 2 if size else 0)
        if remaining < 0:
            raise AccessStopped("Cannot check Board robots policy: response exceeds size limit")
        if size == 0:
            read_robots_trailers(stream, remaining)
            return bytes(body)
        chunk = stream.read(size)
        if len(chunk) != size or stream.read(2) != b"\r\n":
            break
        body.extend(chunk)
    raise AccessStopped("Cannot check Board robots policy: incomplete or malformed chunked response")


class BoardClient:
    def __init__(self, store, delay):
        self.store = store
        self.delay = max(1.25, delay)
        self.earliest = 0.0
        self.opener = build_opener(NoRedirect(), BoardHTTPSHandler())
        self.robots = None

    def pause(self, status, retry_after):
        now = datetime.now(timezone.utc)
        until = now + timedelta(hours=24 if status in {401, 403} else 1)
        if retry_after:
            try:
                retry_time = (now + timedelta(seconds=int(retry_after)) if retry_after.isdecimal()
                              else parsedate_to_datetime(retry_after))
                until = max(until, retry_time)
            except (TypeError, ValueError, OverflowError):
                pass
        with self.store.db:
            self.store.db.execute("INSERT INTO access_pause VALUES (?, ?)", (until.isoformat(), status))
        return until

    def request(self, url, prior=None, *, validate=None):
        parts = urlsplit(url)
        if (parts.scheme, parts.netloc) != ("https", "www.federalreserve.gov"):
            raise ValueError(f"Disallowed source URL {url}")
        pause = self.store.db.execute(
            "SELECT until_utc, status FROM access_pause WHERE until_utc > ? ORDER BY until_utc DESC LIMIT 1",
            (datetime.now(timezone.utc).isoformat(),),
        ).fetchone()
        if pause:
            until, status = pause
            raise AccessStopped(f"Board returned HTTP {status}. Requests are paused until {until}.")
        if url != ROBOTS and self.robots is None:
            self.read_robots()
        if url != ROBOTS and not self.robots.can_fetch(PRODUCT, url):
            raise AccessStopped(f"Board robots policy disallows {url}")
        headers = {"User-Agent": USER_AGENT, "Accept": "text/html, application/json, text/plain"}
        if prior and prior.status == 200:
            if prior.etag:
                headers["If-None-Match"] = prior.etag
            if prior.last_modified:
                headers["If-Modified-Since"] = prior.last_modified
        conditional = "If-None-Match" in headers or "If-Modified-Since" in headers
        time.sleep(max(0, self.earliest - time.monotonic()))
        self.earliest = time.monotonic() + self.delay
        try:
            try:
                response = self.opener.open(Request(url, headers=headers), timeout=30)
            except HTTPError as exc:
                response = exc
            with response:
                status, headers = response.status, response.headers
                retry_after = headers.get("Retry-After")
                access_notice = "CF-Mitigated" in headers or (
                    (url == ROBOTS or status == 304)
                    and ("Retry-After" in headers or "WWW-Authenticate" in headers)
                )
                refused = status in {401, 403, 429} or 500 <= status <= 599
                if refused or access_notice:
                    if refused:
                        self.store.save(url, status, headers, None)
                    until = self.pause(status, retry_after)
                    reason = " (unexpected HTML or challenge)" if "CF-Mitigated" in headers else ""
                    raise AccessStopped(
                        f"Board returned HTTP {status} for {url}{reason}. Requests are paused until {until.isoformat()}."
                    )
                if url == ROBOTS and status in {200, 304} and "html" in headers.get("Content-Type", "").lower():
                    raise AccessStopped("Cannot check Board robots policy: unexpected HTML or challenge")
                if status == 304:
                    if conditional and prior.body is not None:
                        if url == ROBOTS:
                            robots_framing(headers, has_body=False)
                        return prior
                    raise ValueError(f"Board returned unsolicited HTTP 304 for {url}")
                if url == ROBOTS and status in {200, 404, 410}:
                    body = read_robots_body(response)
                    if status in {404, 410}:
                        # The Board serves a branded HTML 404. Other bodies must be ordinary status messages.
                        message = body.removeprefix(b"\xef\xbb\xbf").strip()
                        if (message.lower() not in {b"", b"not found", b"404 not found", b"gone", b"410 gone"}
                                and b"<title>Federal Reserve Board - Page not Found</title>" not in message):
                            raise AccessStopped(f"Cannot verify Board robots policy is absent (HTTP {status})")
                        return self.store.save(url, status, headers, None)
                elif isinstance(response, HTTPError):
                    return self.store.save(url, status, headers, None)
                else:
                    body = response.read(SOURCE_LIMIT + 1)
                if len(body) > SOURCE_LIMIT:
                    raise ValueError(f"Board response exceeds size limit for {url}")
                if status == 200 and validate is not None:
                    try:
                        validate(body)
                    except PARSE_ERRORS:
                        # Let render report the rejection without advancing the cache or its validators.
                        return Source(None, url, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      200, None, None, sha256(body), body)
                return self.store.save(url, status, headers, body)
        except (URLError, HTTPException, TimeoutError) as exc:
            raise RuntimeError(f"Board request failed for {url}: {exc}") from exc

    def read_robots(self):
        source = self.get(ROBOTS, refresh=True, validate=robots_policy)
        if source.status in {404, 410}:
            # RFC 9309 §2.3.1.3 permits fetching when the official policy is absent.
            policy = RobotFileParser(ROBOTS)
            policy.allow_all = True
        elif source.status != 200:
            raise AccessStopped(f"Cannot check Board robots policy (HTTP {source.status})")
        else:
            try:
                policy = robots_policy(source.body)
            except PARSE_ERRORS as exc:
                raise AccessStopped(f"Cannot check Board robots policy: {exc}") from exc
        crawl_delay = policy.crawl_delay(PRODUCT)
        request_rate = policy.request_rate(PRODUCT)
        try:
            if crawl_delay:
                self.delay = max(self.delay, crawl_delay)
            if request_rate and request_rate.requests:
                self.delay = max(self.delay, request_rate.seconds / request_rate.requests)
            self.earliest = max(self.earliest, time.monotonic() + self.delay)
        except OverflowError as exc:
            raise AccessStopped("Cannot check Board robots policy: invalid pacing interval") from exc
        self.robots = policy

    def get(self, url, *, refresh=False, fallback=None, validate=None):
        prior = self.store.load_cached(url, validate=validate)
        if not refresh and prior:
            if prior.status == 200:
                return prior
            # Reuse a missing named calendar only while its numeric alternative is usable.
            if prior.status in {404, 410} and fallback:
                cached = self.store.load_cached(fallback, validate=validate)
                if cached and cached.status == 200:
                    return prior
        return self.request(url, prior, validate=validate)
