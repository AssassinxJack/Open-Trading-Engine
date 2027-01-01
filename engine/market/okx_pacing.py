"""Rate-limit REST request starts without holding a lock during a request."""

import logging
import sqlite3
import threading
from contextlib import closing
from time import monotonic, sleep

MAX_WAIT_S = 1.0   # an ordinary request books its slot after this long, so protection reads never starve it


class RequestPacer:
    def __init__(self, database=None):
        self.database = database
        self._lock = threading.Lock()
        self._next = {}
        self._warned = False

    @staticmethod
    def _window(previous, now, seconds, cooldown):
        # A stored monotonic timestamp from before a reboot can be far in the future.
        remaining = previous - now
        if not 0 < remaining <= 5.0:
            remaining = 0.0
        if cooldown == "book":   # the next free slot, after every booked one and any cooldown
            return now + remaining + seconds, remaining
        if cooldown:
            return now + max(remaining, seconds), 0.0
        return (None, remaining) if remaining else (now + seconds, 0.0)

    def _shared_window(self, path, seconds, cooldown):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database, timeout=1.0, isolation_level=None)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS pacing (path TEXT PRIMARY KEY, next_at REAL NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT next_at FROM pacing WHERE path = ?", (path,)).fetchone()
            next_at, wait = self._window(row[0] if row else 0.0, monotonic(), seconds, cooldown)
            if next_at is not None:
                db.execute("INSERT OR REPLACE INTO pacing VALUES (?, ?)", (path, next_at))
            db.commit()
        return wait

    def _update(self, path, seconds, cooldown):
        if self.database is not None:
            try:
                return self._shared_window(path, seconds, cooldown)
            except (OSError, sqlite3.Error):
                with self._lock:
                    if not self._warned:
                        logging.getLogger(__name__).warning("Shared OKX pacing unavailable; using process-local pacing")
                        self._warned = True
        with self._lock:
            next_at, wait = self._window(self._next.get(path, 0.0), monotonic(), seconds, cooldown)
            if next_at is not None:
                self._next[path] = next_at
            return wait

    def wait(self, path, seconds, first=False):
        """Start once this path's slot is free; every start stays `seconds` apart, cooldowns included. B244: first (a
        protection read) books the next free slot at once; the others take a slot when they find one free and book
        after MAX_WAIT_S, so protection goes first and the scans still move on."""
        late = monotonic() + MAX_WAIT_S
        while True:
            book = first or monotonic() >= late
            wait = self._update(path, seconds, cooldown="book" if book else False)
            if wait > 0:
                sleep(wait)
            if book or wait <= 0:
                return

    def cooldown(self, path, seconds):
        self._update(path, seconds, cooldown=True)
