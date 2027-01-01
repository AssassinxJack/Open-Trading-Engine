"""Forced closes (liquidations) as they happen, kept per exchange and per day: there is no free history of them, so
every day not collected is gone. Read-only: public
streams, no key, no account, no orders. The bots do not load this.

  .venv\\Scripts\\python.exe tools\\collect_liquidations.py              runs until it is stopped
  ... --seconds 60                                                       a short try

The dashboard starts it without a window when the dashboard starts and it is not running, and its
Start/Stop button and Programs line show it (dashboard_server.BotControl). One at a time: it holds the lock
state/liquidations_bot.lock as the bots hold theirs, and stops within a second or two when the dashboard leaves the
stop request state/liquidations_state.stop (never ended hard). What it prints goes to logs/liquidations_console.log.

  OKX      the public channel liquidation-orders, swaps and futures: every forced close on the exchange
  Binance  the stream !forceOrder@arr: at most one forced close per coin per second, so it misses some

Writes data/liquidations/<exchange>_<YYYY-MM-DD>.csv (UTC day): ts_ms, inst, side (the position that was closed:
long or short), price, size (OKX: contracts; Binance: coins for USDT futures, contracts for coin futures,
whose names end in _PERP or a date: the stream carries both since 2026). A line already in today's file is not written again
(a reconnect may repeat). A dropped connection never stops it: it waits and connects again, longer each time.
The WebSocket client is stream.py's frames (standard library only).
shortcut: the handshake is copied from stream.PriceStream._session rather than shared, so the bot's file stays as
it is; share it when stream.py changes anyway.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import socket
import ssl
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
from log_io import append_csv  # noqa: E402
from state import atomic_write  # noqa: E402
import runlock  # noqa: E402  the bots' "one at a time" lock and stop request; it reads no settings
from stream import encode_frame, take_frame  # noqa: E402

OKX = "wss://wseea.okx.com:8443/ws/v5/public"   # the public address the Live bot uses (config ws_public_url)
BINANCE = "wss://fstream.binance.com/market/ws/!forceOrder@arr"   # /market since 2026: /ws alone stays silent
COLUMNS = ("ts_ms", "inst", "side", "price", "size")
NAME = "liquidations"   # its name for runlock (lock, pid and stop request) and the dashboard
Row = Tuple[int, str, str, str, str]


# ---------- what the exchanges send ----------
def okx_rows(msg: Dict[str, Any]) -> List[Row]:
    """OKX liquidation-orders: per instrument a list of details; posSide is the position that was closed (in net
    mode it is "net" and side says which: a buy closes a short)."""
    out = []
    for d in msg.get("data") or []:
        for x in d.get("details") or []:
            side = x.get("posSide") if x.get("posSide") in ("long", "short") else "short" if x.get("side") == "buy" else "long"
            out.append((int(x["ts"]), d["instId"], side, str(x.get("bkPx")), str(x.get("sz"))))
    return out


def binance_rows(msg: Dict[str, Any]) -> List[Row]:
    """Binance forceOrder: a SELL is the exchange closing a long."""
    o = msg.get("o") or {}
    if msg.get("e") != "forceOrder" or not o:
        return []
    return [(int(o["T"]), o["s"], "long" if o.get("S") == "SELL" else "short", str(o.get("ap") or o.get("p")),
             str(o.get("z") or o.get("q")))]


# ---------- the files ----------
class Writer:
    """Appends rows to <out>/<exchange>_<UTC day>.csv, each line once (also across a restart the same day)."""

    def __init__(self, out: Path, exchange: str):
        self.out, self.exchange, self.day, self.seen = Path(out), exchange, None, set()
        self.lock = threading.Lock()

    def _file(self, day: str) -> Path:
        f = self.out / f"{self.exchange}_{day}.csv"
        if day != self.day:   # a new day: the lines of that day's file, if it is already there
            self.day = day
            self.seen = set()
            if f.exists():
                with f.open(encoding="utf-8", newline="") as fh:
                    self.seen = {tuple(r) for r in list(csv.reader(fh))[1:]}
        return f

    def write(self, rows: List[Row]) -> int:
        n = 0
        with self.lock:
            for r in rows:
                f = self._file(time.strftime("%Y-%m-%d", time.gmtime(r[0] / 1000)))
                key = tuple(map(str, r))
                if key in self.seen:
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                with append_csv(f) as fh:
                    w = csv.writer(fh)
                    if not fh.tell():
                        w.writerow(COLUMNS)
                    w.writerow(key)
                self.seen.add(key)
                n += 1
        return n


# ---------- the connection ----------
def connect(url: str, timeout_s: float = 20.0) -> Tuple[socket.socket, bytearray]:
    """An open WebSocket and what came after its handshake (as stream.PriceStream._session opens one)."""
    u = urlsplit(url)
    sock = socket.create_connection((u.hostname, u.port or 443), timeout=timeout_s)
    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=u.hostname)
    sock.settimeout(timeout_s)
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
    return sock, bytearray(rest)


def session(name: str, url: str, sub: Optional[dict], parse, writer: Writer, stop: threading.Event) -> None:
    """One connection until it drops or stop is set. OKX wants a "ping" when it is quiet for 30 s; Binance pings
    itself and gets a pong; quiet for 10 minutes counts as dropped."""
    sock, buf = connect(url)
    try:
        if sub:
            sock.sendall(encode_frame(json.dumps(sub).encode()))
        print(f"{time.strftime('%H:%M:%S')} {name}: connected", flush=True)
        text, last = b"", time.time()
        while not stop.is_set():
            frame = take_frame(buf)
            if frame is None:
                try:
                    chunk = sock.recv(65536)
                except (socket.timeout, TimeoutError):
                    if time.time() - last > 600:
                        raise ConnectionError("silent for 10 minutes") from None
                    if sub:
                        sock.sendall(encode_frame(b"ping"))
                    continue
                if not chunk:
                    raise ConnectionError("closed by the exchange")
                buf.extend(chunk)
                last = time.time()
                continue
            fin, op, data = frame
            if op == 8:
                raise ConnectionError(f"closed: {data[2:].decode('utf-8', 'replace')}")
            if op == 9:
                sock.sendall(encode_frame(data, 10))
            elif op in (0, 1, 2):
                text += data
                if fin:
                    if text != b"pong":
                        msg = json.loads(text)
                        if msg.get("event") == "error":
                            raise ConnectionError(f"refused: {msg.get('msg')}")
                        n = writer.write(parse(msg))
                        if n:
                            print(f"{time.strftime('%H:%M:%S')} {name}: {n} forced close(s)", flush=True)
                    text = b""
    finally:
        try:
            sock.close()
        except OSError:
            pass


def keep(name: str, url: str, sub: Optional[dict], parse, writer: Writer, stop: threading.Event) -> None:
    """session() again after every drop: 5 s, then longer, at most 5 minutes; never gives up."""
    wait = 5.0
    while not stop.is_set():
        began = time.time()
        try:
            session(name, url, sub, parse, writer, stop)
        except Exception as e:  # noqa: BLE001  a network error never stops the collector
            wait = 5.0 if time.time() - began > 300 else min(wait * 2, 300.0)
            print(f"{time.strftime('%H:%M:%S')} {name}: {type(e).__name__}: {e}; again in {wait:.0f}s", flush=True)
            stop.wait(wait)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Collect forced closes from OKX and Binance (public, read-only).")
    ap.add_argument("--out", default=str(ROOT / "data" / "liquidations"))
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0: until it is stopped)")
    a = ap.parse_args(argv)
    lock = runlock.acquire(runlock.lock_path(NAME, ROOT))
    if lock is None:
        print("The liquidation collector already runs (the dashboard starts it in the background).", flush=True)
        return 0
    pid, request = runlock.pid_path(NAME, ROOT), runlock.stop_request_path(NAME, ROOT)
    stop = threading.Event()
    threads = []
    try:
        atomic_write(pid, str(os.getpid()))
        request.unlink(missing_ok=True)   # a request left for an earlier run
        okx_sub = {"op": "subscribe", "args": [{"channel": "liquidation-orders", "instType": t} for t in ("SWAP", "FUTURES")]}
        for name, url, sub, parse in (("OKX", OKX, okx_sub, okx_rows), ("Binance", BINANCE, None, binance_rows)):
            thread = threading.Thread(target=keep, args=(name, url, sub, parse, Writer(Path(a.out), name.lower()), stop),
                                      daemon=True)
            thread.start()
            threads.append(thread)
        print(f"Collecting forced closes into {a.out}. Stop it with the dashboard's button.", flush=True)
        end = time.time() + a.seconds if a.seconds else None
        with runlock.stop_signals(stop):
            while not stop.wait(1):
                if request.exists() or (end and time.time() >= end):
                    break
        if request.exists():
            print(f"{time.strftime('%H:%M:%S')} stopped from the dashboard", flush=True)
            request.unlink(missing_ok=True)
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=2)
        pid.unlink(missing_ok=True)
        runlock.release(lock)
    return 0


if __name__ == "__main__":
    sys.exit(main())
