"""The PIN that lets another device open the pages and change a setting. Set, changed and removed on the desk PC only.

state/dashboard_pin.json holds a salted scrypt hash and the count of wrong tries, never the PIN. A right PIN gives that
browser a random session, kept in this process only: it ends after SESSION_S, at a restart and when the PIN changes.
A PIN opens nothing by itself: gear_store.blocked still refuses other devices every key, every link and Live.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Tuple

from dashboard import gear_store
from dashboard.gear_store import Refused
from state import atomic_write

FILE = Path("state") / "dashboard_pin.json"
PIN = re.compile(r"[0-9]{6,32}")
SCRYPT = {"n": 2 ** 15, "r": 8, "p": 1, "maxmem": 64 << 20}
SESSION_S = 15 * 60
FREE, FIRST_WAIT_S, LAST_WAIT_S = 5, 60, 3600   # five wrong tries, then a wait that doubles up to an hour
NO_PIN = "Changes from other devices need a PIN, and none is set. Set it on the desk PC: Settings, Changes from other devices."


def _hash(pin: str, salt: str) -> str:
    return hashlib.scrypt(pin.encode("ascii"), salt=bytes.fromhex(salt), **SCRYPT).hex()


class Gate:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._lock = threading.Lock()   # one try at a time: parallel guesses are counted one by one
        self._sessions: Dict[str, Tuple[str, float]] = {}

    def _read(self) -> Dict[str, Any]:
        """The saved PIN, {} when none is set. A damaged file refuses: it is not the same as no wrong tries."""
        try:
            got = json.loads((self.root / FILE).read_text(encoding="utf-8"))
            bytes.fromhex(got["salt"]), bytes.fromhex(got["hash"]), int(got["wrong"]), float(got["wait_until_s"])
            return got
        except FileNotFoundError:
            return {}
        except (ValueError, KeyError, TypeError):
            raise Refused("The saved PIN cannot be read. Set it again on the desk PC: Settings, Changes from other devices.", 409) from None

    def _write(self, body: Dict[str, Any]) -> None:
        atomic_write(self.root / FILE, json.dumps(body))

    def status(self) -> Dict[str, Any]:
        """For the pages: whether a PIN is set and how many wrong tries came in since the last right one."""
        try:
            got = self._read()
        except (Refused, OSError):
            return {"set": False, "unreadable": True, "wrong": 0}
        return {"set": bool(got), "wrong": got.get("wrong", 0)}

    def set(self, pin: Any, who: str) -> str:
        """The desk PC only: the server asks for that before it calls."""
        if not isinstance(pin, str) or not PIN.fullmatch(pin):
            raise Refused("Use a PIN of 6 to 32 digits.")
        with self._lock:
            word = "changed" if (self.root / FILE).exists() else "set"
            salt = secrets.token_hex(16)
            body = {"salt": salt, "hash": _hash(pin, salt), "wrong": 0, "wait_until_s": 0}
            self._sessions.clear()
            with gear_store.logged(self.root, who, "other_devices", "pin", None, word, "action"):
                self._write(body)
        return f"The PIN is {word}. Devices that were allowed must enter it again."

    def remove(self, who: str) -> str:
        with self._lock:
            if not (self.root / FILE).exists():
                raise Refused("No PIN is set.", 409)
            self._sessions.clear()
            with gear_store.logged(self.root, who, "other_devices", "pin", None, "removed", "action"):
                (self.root / FILE).unlink()
        return "The PIN is removed. Other devices can no longer open the pages."

    def unlock(self, pin: Any, visitor: str) -> str:
        """A session for this visitor. The try is saved as wrong before the PIN is compared, so ending the dashboard
        halfway or asking twice at once never gives a free guess."""
        with self._lock:
            got, now = self._read(), time.time()
            if not got:
                raise Refused(NO_PIN, 403)
            wait = min(got["wait_until_s"] - now, LAST_WAIT_S)   # a clock that was set back never locks longer
            if wait > 0:
                raise Refused(f"Too many wrong tries. Try again {self._when(now + wait)}. The desk PC itself still works.", 429)
            if not isinstance(pin, str) or not PIN.fullmatch(pin):
                raise Refused("The PIN has 6 to 32 digits.")   # cannot be right, so it is no guess
            wrong = got["wrong"] + 1
            pause = min(FIRST_WAIT_S * 2 ** min(wrong - FREE, 10), LAST_WAIT_S) if wrong >= FREE else 0
            self._write({**got, "wrong": wrong, "wait_until_s": now + pause if pause else 0})
            if not hmac.compare_digest(_hash(pin, got["salt"]), got["hash"]):
                raise Refused("Wrong PIN. " + (f"Try again {self._when(now + pause)}." if pause else f"{FREE - wrong} more before a wait."), 429 if pause else 403)
            self._write({**got, "wrong": 0, "wait_until_s": 0})
            tick = time.monotonic()
            self._sessions = {k: v for k, v in self._sessions.items() if v[1] > tick}
            session = secrets.token_urlsafe(32)
            self._sessions[session] = visitor, tick + SESSION_S
            return session

    @staticmethod
    def _when(at: float) -> str:
        return time.strftime("after %H:%M:%S on %d %b", time.localtime(at + 1))

    def allowed(self, session: Any, visitor: str) -> bool:
        with self._lock:
            owner, until = self._sessions.get(session, ("", 0.0)) if isinstance(session, str) else ("", 0.0)
            return bool(owner) and owner == visitor and time.monotonic() < until
