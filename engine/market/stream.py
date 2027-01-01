"""Live prices pushed by OKX's public WebSocket: the tickers channel, no key and no account.

The fast pass (bot.MultiDesk.fast_pass) asked OKX for all prices every 2 s. On the stream OKX sends every price
change itself, at most one per 100 ms per market, so a market that leaves its range is noticed within a fraction
of a second. The stream only says WHERE to look: the decision still reads that market's candles and order book
itself. While the stream is down or silent prices() returns None and the fast pass asks every 2 s as before.

MarketStream (below) keeps the market data the scan reads (1m and 5m candles, the order book, tickers, mark
prices and funding) from the same public stream, so the scan no longer asks OKX for them every minute; it falls back
to a request for anything the stream cannot vouch for (down, silent, not seeded since the last connect, a gap, an
unfinished older candle, a book whose sequence has a gap). Orders, stops and every account call stay requests.

Standard library only, so nothing has to be installed: a WebSocket client just big enough for this (text frames,
fragments, ping/pong, close).
shortcut: no compression and no Sec-WebSocket-Accept check (TLS already proves the host); use a WebSocket library
when the bot needs more from the stream than public prices.

    py stream.py <url> <instId> [<instId> ...]     prints the prices it receives for 8 seconds
"""
from __future__ import annotations

import base64
import json
import os
import socket
import ssl
import struct
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit

M = "SCOUT"


def encode_frame(payload: bytes, op: int = 1) -> bytes:
    """One client frame; a client must mask what it sends."""
    n, mask = len(payload), os.urandom(4)
    size = bytes([0x80 | n]) if n < 126 else (bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536
                                              else bytes([0x80 | 127]) + struct.pack(">Q", n))
    return bytes([0x80 | op]) + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def take_frame(buf: bytearray) -> Optional[Tuple[bool, int, bytes]]:
    """(final, opcode, payload) of the first whole frame in buf, removed from it; None while it is incomplete, so
    a read that times out halfway never loses its place."""
    if len(buf) < 2:
        return None
    n, at = buf[1] & 0x7F, 2
    if n == 126:
        if len(buf) < 4:
            return None
        n, at = struct.unpack(">H", buf[2:4])[0], 4
    elif n == 127:
        if len(buf) < 10:
            return None
        n, at = struct.unpack(">Q", buf[2:10])[0], 10
    mask = None
    if buf[1] & 0x80:
        if len(buf) < at + 4:
            return None
        mask, at = bytes(buf[at:at + 4]), at + 4
    if len(buf) < at + n:
        return None
    data = bytes(buf[at:at + n])
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    out = bool(buf[0] & 0x80), buf[0] & 0x0F, data
    del buf[:at + n]
    return out


class PriceStream:
    def __init__(self, url: str, logger=None, max_age_s: float = 8.0, timeout_s: float = 5.0,
                 channels: Tuple[str, ...] = ("tickers",), sink=None, name: str = "price-stream"):
        # quiet markets (Demo) can be silent for seconds: after timeout_s without a byte the stream pings, and the
        # pong keeps prices() alive; a dead connection is given up after max_age_s
        self.url, self.logger, self.max_age_s, self.timeout_s = url, logger, max_age_s, timeout_s
        self.channels, self.sink, self.name = tuple(channels), sink, name   # what to subscribe, who gets it
        self.session_ms = 0.0   # when this connection subscribed; data seeded before it may have a gap
        self._ids: frozenset = frozenset()
        self._px: Dict[str, float] = {}
        self._last_msg = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def alive(self) -> bool:
        """OKX said something (data or a pong) within max_age_s."""
        return time.time() - self._last_msg <= self.max_age_s

    def last_frame_ms(self) -> int:
        return int(self._last_msg * 1000)

    def watch(self, inst_ids: Iterable[str]) -> None:
        """The markets to follow. Another list than before: the stream connects again and subscribes to that."""
        self._ids = frozenset(inst_ids)

    def prices(self) -> Optional[Dict[str, float]]:
        """Last price per market; None when OKX said nothing for max_age_s (down, or not connected yet)."""
        if time.time() - self._last_msg > self.max_age_s:
            return None
        return dict(self._px)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s + 2)

    # ---------------------------------------------------------------- internals
    def _log(self, event: str, **f: Any) -> None:
        if self.logger is not None:
            try:
                self.logger.log(M, event, **f)
            except Exception:  # noqa: BLE001
                pass

    def _run(self) -> None:
        wait = 1.0
        while not self._stop.is_set():
            ids = self._ids
            if not ids:
                self._stop.wait(1.0)
                continue
            started = time.monotonic()
            try:
                self._session(ids)   # returns on stop, or when another list of markets was asked for
                wait = 1.0
            except Exception as e:  # noqa: BLE001  the fast pass asks OKX itself meanwhile
                # Repeated short sessions need a cooldown even if the last frame just arrived.
                wait = 1.0 if time.monotonic() - started > 60 else min(wait * 2, 60.0)
                self._log("stream_down", reason=f"{type(e).__name__}: {e}", retry_s=wait)
                self._stop.wait(wait)

    def _session(self, ids: frozenset) -> None:
        u = urlsplit(self.url)
        sock = socket.create_connection((u.hostname, u.port or (443 if u.scheme == "wss" else 80)), timeout=self.timeout_s)
        try:
            if u.scheme == "wss":
                sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
            sock.settimeout(self.timeout_s)
            key = base64.b64encode(os.urandom(16)).decode()
            sock.sendall((f"GET {u.path or '/'} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    raise ConnectionError("closed during the handshake")
                buf.extend(chunk)
            head, _, rest = bytes(buf).partition(b"\r\n\r\n")
            if b" 101" not in head.split(b"\r\n", 1)[0]:
                raise ConnectionError(f"no WebSocket upgrade: {head[:60]!r}")
            buf = bytearray(rest)
            sub = {"op": "subscribe", "args": [{"channel": c, "instId": i} for c in self.channels for i in sorted(ids)]}
            sock.sendall(encode_frame(json.dumps(sub).encode()))
            self._px = {}   # prices from before a gap are not live prices
            self.session_ms = time.time() * 1000
            if self.sink is not None:
                self.sink.reset(self)   # what came before this connection may have a gap
            self._log("stream_up", markets=len(ids), channels=list(self.channels), stream=self.name)
            text, pinged = b"", False
            while not self._stop.is_set() and self._ids == ids:
                frame = take_frame(buf)
                if frame is None:
                    try:
                        chunk = sock.recv(65536)
                    except (socket.timeout, TimeoutError):
                        if pinged:
                            raise ConnectionError("no answer to ping") from None
                        sock.sendall(encode_frame(b"ping"))   # OKX closes a connection that is silent for 30 s
                        pinged = True
                        continue
                    if not chunk:
                        raise ConnectionError("closed by OKX")
                    buf.extend(chunk)
                    pinged = False
                    continue
                fin, op, data = frame
                if op == 8:
                    raise ConnectionError(f"closed by OKX: {data[2:].decode('utf-8', 'replace')}")
                if op == 9:
                    sock.sendall(encode_frame(data, 10))
                elif op in (0, 1, 2):
                    text += data
                    if fin:
                        self._on_text(text)
                        text = b""
        finally:
            if self.sink is not None:
                self.sink.reset(self)   # readers must fall back while this feed is disconnected
            try:
                sock.close()
            except OSError:
                pass

    def _on_text(self, raw: bytes) -> None:
        self._last_msg = time.time()
        if raw == b"pong":
            return
        d = json.loads(raw)
        if d.get("event") == "error":
            self._log("stream_error", code=d.get("code"), reason=d.get("msg"), stream=self.name)
            return
        if (d.get("arg") or {}).get("channel", "tickers") == "tickers":
            for row in d.get("data") or []:
                px = float(row.get("last") or 0)
                if row.get("instId") and px > 0:
                    self._px[row["instId"]] = px
        if self.sink is not None and d.get("data") is not None:
            self.sink.on_message(self, d)   # B158; an error there ends this connection and the next one starts afresh


BAR_MS = {"1m": 60_000, "5m": 300_000}
KEEP_BARS = 1500   # candles kept per market and bar (the scan reads at most a few hundred)
BOOK_MAX_AGE_S = 60.0   # a book with no update of its own for this long is asked for (its feed may have stopped)


class MarketStream:
    """The market data one scan reads, kept from OKX's public WebSocket (no key, no account): the order book
    (books: the full book, checked for sequence gaps), tickers, mark prices and funding on
    the public endpoint; 1m and 5m candles on the business endpoint (OKX serves candles there). Two connections per
    process, each with all its subscriptions; each reconnects with a backoff (PriceStream).

    Every reader returns rows in the shape OKX's REST answer has, or None when it cannot vouch for them, and the
    caller then asks OKX as before. Candles count only once seeded (one REST answer, seed()) since the business
    connection was made, with no gap, the current bar present and every older bar final (confirm 1), so a scan
    never reads a missing or a not-yet-final candle. The readers never wait: a busy cache answers None.
    A book, ticker or mark price that did not change is still current while its connection lives, so its ts is the
    later of its own and the connection's last frame (the filter's staleness check sees the stream's freshness)."""

    PUBLIC = ("tickers", "books", "mark-price", "funding-rate")

    def __init__(self, url: str, logger=None, business_url: Optional[str] = None, bars: Tuple[str, ...] = ("1m", "5m"),
                 public: Tuple[str, ...] = PUBLIC, max_age_s: float = 8.0, timeout_s: float = 5.0):
        self.logger = logger
        self._lock = threading.Lock()
        self.pub = PriceStream(url, logger, max_age_s, timeout_s, channels=public, sink=self, name="market-public")
        biz = business_url or url.replace("/ws/v5/public", "/ws/v5/business")
        self.biz = (PriceStream(biz, logger, max_age_s, timeout_s, channels=tuple(f"candle{b}" for b in bars), sink=self,
                                name="market-business") if bars else None)
        self._candles: Dict[Tuple[str, str], Dict[int, list]] = {}
        self._seeded: Dict[Tuple[str, str], float] = {}
        self._books: Dict[str, Dict[str, Any]] = {}
        self._rows: Dict[str, Dict[str, Tuple[dict, float]]] = {"tickers": {}, "mark-price": {}, "funding-rate": {}}

    # ---------------------------------------------------------------- the two connections
    def watch(self, inst_ids: Iterable[str]) -> None:
        ids = frozenset(inst_ids)
        self.pub.watch(ids)
        if self.biz is not None:
            self.biz.watch(ids)

    def start(self) -> None:
        for f in (self.pub, self.biz):
            if f is not None:
                f.start()

    def stop(self) -> None:
        for f in (self.pub, self.biz):
            if f is not None:
                f.stop()

    def prices(self) -> Optional[Dict[str, float]]:
        return self.pub.prices()

    def reset(self, feed: PriceStream) -> None:
        with self._lock:
            if feed is self.pub:
                self._books.clear()
                for rows in self._rows.values():
                    rows.clear()
            else:
                self._candles.clear()
                self._seeded.clear()

    def on_message(self, feed: PriceStream, d: Dict[str, Any]) -> None:
        arg, data, now = d.get("arg") or {}, d.get("data") or [], time.time() * 1000
        ch, iid = str(arg.get("channel") or ""), arg.get("instId")
        if not iid:
            return
        with self._lock:
            if ch.startswith("candle"):
                series = self._candles.setdefault((iid, ch[len("candle"):]), {})
                for row in data:
                    _keep(series, row)
            elif ch == "books" and data:
                self._book(iid, d.get("action"), data[0])
            elif ch in self._rows:
                for row in data:
                    self._rows[ch][iid] = (dict(row), now)

    def _book(self, iid: str, action: Optional[str], x: Dict[str, Any]) -> None:
        # Publish only after validating and applying the message under the cache lock.
        b = self._books.pop(iid, None)
        if action == "snapshot":
            b = {"bids": {}, "asks": {}, "seq": -1}
        prev, seq = x.get("prevSeqId"), x.get("seqId")
        # OKX retired checksum. A heartbeat or maintenance reset still links to the last sequence.
        if (action not in ("snapshot", "update") or type(prev) is not int or type(seq) is not int or seq < 0
                or (b is not None and prev != b["seq"])):
            raise ConnectionError(f"order book {iid}: sequence gap, the stream starts afresh")
        if b is None:
            return   # an update without its snapshot
        for side in ("bids", "asks"):
            for lvl in x.get(side) or []:
                if float(lvl[1]) == 0:
                    b[side].pop(lvl[0], None)
                else:
                    b[side][lvl[0]] = list(lvl)
        b.update(seq=seq, ts=x.get("ts"), at=time.time())
        self._books[iid] = b

    # ---------------------------------------------------------------- what a scan reads
    def seed(self, iid: str, bar: str, rows: List[list]) -> None:
        """One REST answer of candles: the history the stream builds on (after a connect, a gap or a fallback)."""
        if bar not in BAR_MS or not rows:
            return
        with self._lock:
            series = self._candles.setdefault((iid, bar), {})
            for row in rows:
                _keep(series, row)
            self._seeded[(iid, bar)] = time.time() * 1000

    def candles(self, iid: str, bar: str, limit: int, now_ms: Optional[float] = None) -> Optional[List[list]]:
        """The newest `limit` candles, newest first; None for REST-only bars or when the stream cannot vouch."""
        if bar not in BAR_MS:
            return None
        feed = self.biz
        if feed is None or not feed.alive() or not self._lock.acquire(timeout=0.2):
            return None
        try:
            if self._seeded.get((iid, bar), 0.0) < feed.session_ms:
                return None   # not seeded since this connection began: a candle may be missing
            series, step = self._candles.get((iid, bar)) or {}, BAR_MS[bar]
            ts = sorted(series, reverse=True)[:limit]
            now = time.time() * 1000 if now_ms is None else now_ms
            if len(ts) < limit or ts[0] != int(now // step * step):
                return None   # too short, or the current bar not pushed yet
            if any(ts[k] - ts[k + 1] != step for k in range(len(ts) - 1)):
                return None   # a gap
            if any(str(series[t][8]) != "1" for t in ts[1:]):
                return None   # an older bar not final yet
            return [list(series[t]) for t in ts]
        finally:
            self._lock.release()

    def book(self, iid: str, depth: int) -> Optional[Dict[str, Any]]:
        """The top `depth` levels each side, as OKX's REST books answer; None when not known for sure."""
        if not self.pub.alive() or not self._lock.acquire(timeout=0.2):
            return None
        try:
            b = self._books.get(iid)
            if not b or b["ts"] is None or time.time() - b["at"] > BOOK_MAX_AGE_S:
                return None   # unknown, broken, or silent itself for a minute while the connection talks
            return {"bids": [list(v) for v in sorted(b["bids"].values(), key=lambda lvl: -float(lvl[0]))[:depth]],
                    "asks": [list(v) for v in sorted(b["asks"].values(), key=lambda lvl: float(lvl[0]))[:depth]],
                    "ts": str(max(int(b["ts"]), self.pub.last_frame_ms()))}
        finally:
            self._lock.release()

    def rows(self, channel: str, inst_ids: Iterable[str]) -> Optional[Dict[str, Dict[str, Any]]]:
        """tickers or mark-price rows per market, as OKX's REST bulk answer; None unless every market has one."""
        if not self.pub.alive() or not self._lock.acquire(timeout=0.2):
            return None
        try:
            got, frame = {}, self.pub.last_frame_ms()
            for iid in inst_ids:
                row = (self._rows[channel].get(iid) or (None, 0))[0]
                if row is None:
                    return None
                got[iid] = {**row, "ts": str(max(int(row.get("ts") or 0), frame))}
            return got
        finally:
            self._lock.release()

    def funding(self) -> Dict[str, Tuple[dict, float]]:
        """The funding rows the stream received, with when (local ms): the scanner keeps its own freshness rules."""
        if not self.pub.alive() or not self._lock.acquire(timeout=0.2):
            return {}
        try:
            return {iid: (dict(row), at) for iid, (row, at) in self._rows["funding-rate"].items()}
        finally:
            self._lock.release()


def _keep(series: Dict[int, list], row: list) -> None:
    """One candle into a series: a final candle is never replaced by an unfinished one."""
    t = int(row[0])
    old = series.get(t)
    if old is None or str(old[8] if len(old) > 8 else "1") != "1":
        series[t] = list(row)
    if len(series) > KEEP_BARS:
        for k in sorted(series)[:len(series) - KEEP_BARS]:
            del series[k]


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) < 2:
        print(__doc__)
        return 2

    class Echo:
        def log(self, module, event, **f):
            print(module, event, f)

    s = PriceStream(a[0], Echo())
    s.watch(a[1:])
    s.start()
    for _ in range(8):
        time.sleep(1)
        print(s.prices())
    s.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
