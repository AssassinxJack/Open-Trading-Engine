"""Shared OKX v5 REST client (EEA host) used by all six modules.

* Two explicit environments, chosen by `env`:
    - "demo" (default): every request carries the Demo Trading header `x-simulated-trading: 1`.
    - "live": OKX Europe Live, no demo header. A live client refuses every POST unless it was
      built with `allow_live_orders=True` (only `py bot.py --live` with live.orders_enabled=true
      in settings.json does that). `py bot.py --live-check` builds a read-only live client.
* Signing per https://my.okx.com/docs-v5/en/#overview-rest-authentication:
  base64(HMAC-SHA256(secret, timestamp + METHOD + requestPath[?query] + body)).
* `read_only=True` (used by `py bot.py --dry-run`) refuses every POST before it leaves the PC.
* Credentials never appear in exceptions, reprs or logs.
"""
from __future__ import annotations

import base64
import datetime as _dt
import functools
import hashlib
import hmac
import json
import logging
import time
from threading import current_thread, local
from time import sleep
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlencode

import requests

from okx_pacing import RequestPacer
from tools.paths import folder

# Europe, US and Australia, other countries (two): a key goes nowhere else
HOSTS = ("https://eea.okx.com", "https://us.okx.com", "https://openapi.okx.com", "https://www.okx.com")
DEMO_HEADER = {"x-simulated-trading": "1"}
FUNDING = "/api/v5/public/funding-rate"
POSITIONS = "/api/v5/account/positions"
PUBLIC_SPACING = {
    FUNDING: 0.22,
    "/api/v5/market/candles": 0.06,
    "/api/v5/market/books": 0.06,
    "/api/v5/market/ticker": 0.11,
    "/api/v5/market/tickers": 0.11,
    "/api/v5/public/instruments": 0.11,
    "/api/v5/public/mark-price": 0.22,
}
# At most seven ordinary reads and three monitor reads in any two seconds.
POSITION_SPACING_S = 0.30
MONITOR_POSITION_SPACING_S = 0.70
PROTECTION_READS = {POSITIONS, "/api/v5/trade/order-algo", "/api/v5/trade/orders-algo-pending"}
RATE_WINDOW_S = 2.1
AMBIGUOUS_CODES = ("50001", "50004", "50013", "50026")   # OKX: unavailable, timed out, busy, system error: no verdict
_public_pacer = RequestPacer(folder("state") / "okx_request_pacing.sqlite3")
_protecting = local()


class OkxError(Exception):
    """API-level error. `code` is OKX's top-level code, `data` the per-item results (sCode/sMsg)."""

    def __init__(self, code: str, msg: str, data: Optional[list] = None, path: str = ""):
        self.code, self.msg, self.data, self.path = str(code), msg, data or [], path
        detail = ""
        if self.data and isinstance(self.data[0], dict) and self.data[0].get("sCode"):
            detail = f" sCode={self.data[0].get('sCode')} sMsg={self.data[0].get('sMsg')}"
        super().__init__(f"OKX {path} code={self.code} msg={msg}{detail}")

    @property
    def s_code(self) -> str:
        if self.data and isinstance(self.data[0], dict):
            return str(self.data[0].get("sCode") or "")
        return ""

    @property
    def outcome_unknown(self) -> bool:
        """No verdict on the request. Both levels count on their own: an outcome-unknown code at the top level or
        for the item is no verdict; else the item's own non-zero code is one, else only a real OKX error code (five
        digits) is. A proxy's 502, a body that is not OKX's, or a bare "1" is no verdict."""
        if self.code == "auth":   # refused before it left the PC (no credentials)
            return False
        if self.code in AMBIGUOUS_CODES or self.s_code in AMBIGUOUS_CODES:
            return True
        if self.s_code not in ("", "0"):
            return False
        return not (self.code.isdigit() and len(self.code) == 5)


class ReadOnlyViolation(Exception):
    pass


def protection(fn):
    """The public reads made inside fn (an entry and its stop, a restart's reconcile) go before the scans'."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        was, _protecting.on = getattr(_protecting, "on", False), True
        try:
            return fn(*args, **kwargs)
        finally:
            _protecting.on = was
    return run


def public_get(path, fetch, *, bulk_funding=False):
    """Run a public GET through the same endpoint bucket in Live and Demo. A protection read (the risk monitor, or
    inside protection) books the bucket's next free slot ahead of the scans; a rate-limit answer cools it."""
    spacing = PUBLIC_SPACING.get(path)
    if spacing is None:
        return fetch()
    first = getattr(_protecting, "on", False) or current_thread().name == "risk-monitor"
    for attempt in range(2):
        _public_pacer.wait(path, spacing, first=first)
        try:
            return fetch()
        except OkxError as exc:
            if exc.code not in ("50011", "429"):   # an HTTP 429 without OKX's body cools the bucket too
                raise
            _public_pacer.cooldown(path, RATE_WINDOW_S)
            if attempt or bulk_funding:
                # The scanner already applies a longer backoff to the ANY probe.
                raise


class OkxClient:
    def __init__(self, api_key: str = "", secret_key: str = "", passphrase: str = "",
                 base_url: str = "https://eea.okx.com", timeout_s: float = 10.0,
                 read_only: bool = False, session: Optional[requests.Session] = None,
                 env: str = "demo", allow_live_orders: bool = False):
        if env not in ("demo", "live"):
            raise ValueError("env must be 'demo' or 'live'")
        self.env = env
        self.allow_live_orders = bool(allow_live_orders) and env == "live"
        self._key, self._secret, self._pass = api_key or "", secret_key or "", passphrase or ""
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.read_only = read_only
        self.session = session or requests.Session()
        self._position_pacer = RequestPacer()
        self.on_rate_limit: Optional[Callable[[OkxError], None]] = None

    def __repr__(self) -> str:  # never leak credentials
        return f"OkxClient(env={self.env!r}, base_url={self.base_url!r}, read_only={self.read_only}, creds={'yes' if self.has_credentials else 'no'})"

    @property
    def has_credentials(self) -> bool:
        return bool(self._key and self._secret and self._pass) and not any(
            v.startswith("YOUR_") for v in (self._key, self._secret, self._pass))

    # ------------------------------------------------------------------ signing
    @staticmethod
    def _timestamp() -> str:
        return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
            f"{int(time.time() * 1000) % 1000:03d}Z"

    def _headers(self, method: str, request_path: str, body: str, auth: bool) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.env == "demo":
            h.update(DEMO_HEADER)
        if auth:
            if not self.has_credentials:
                raise OkxError("auth", f"{self.env} credentials missing", path=request_path)
            # For each request: an address can come with a copied settings file, and a path without its slash would change the host
            if self.base_url.lower() not in HOSTS or not request_path.startswith("/"):
                raise OkxError("auth", "nothing was sent: the address in the settings is not one of OKX", path=request_path)
            ts = self._timestamp()
            prehash = f"{ts}{method.upper()}{request_path}{body}"
            sign = base64.b64encode(hmac.new(self._secret.encode(), prehash.encode(), hashlib.sha256).digest()).decode()
            h.update({"OK-ACCESS-KEY": self._key, "OK-ACCESS-SIGN": sign,
                      "OK-ACCESS-TIMESTAMP": ts, "OK-ACCESS-PASSPHRASE": self._pass})
        return h

    def _handle(self, resp: requests.Response, path: str) -> List[Any]:
        status = getattr(resp, "status_code", None)
        if isinstance(status, int) and (status >= 500 or 300 <= status < 400):   # a server error or a redirect is no verdict, whatever its body
            raise OkxError(str(status), f"HTTP {status}", path=path)
        try:
            payload = resp.json()
        except ValueError:
            raise OkxError(str(resp.status_code), f"non-JSON HTTP {resp.status_code}", path=path)
        if not isinstance(payload, dict) or "code" not in payload:   # not OKX's answer (a proxy's JSON)
            raise OkxError(str(resp.status_code), f"non-OKX answer HTTP {resp.status_code}", path=path)
        code = str(payload.get("code", ""))
        data = payload.get("data") or []
        if code != "0":
            raise OkxError(code, payload.get("msg", ""), data, path)
        return data

    def _protection_request(self, path, fetch):
        """Retry explicit rejections in the same pass, keeping failure handling for unknown outcomes."""
        positions = path == POSITIONS
        # MultiDesk and RiskManager both run protection on the risk-monitor worker.
        monitor = positions and current_thread().name == "risk-monitor"
        lane = "monitor" if monitor else "ordinary"
        spacing = MONITOR_POSITION_SPACING_S if monitor else POSITION_SPACING_S
        for backoff in (RATE_WINDOW_S, 2 * RATE_WINDOW_S, None):
            if positions:
                self._position_pacer.wait(lane, spacing)
            try:
                return fetch()
            except OkxError as exc:
                if exc.code != "50011" or exc.data:
                    raise
                if positions:
                    self._position_pacer.cooldown(lane, backoff or RATE_WINDOW_S)
                if backoff is None:
                    raise
                if self.on_rate_limit is not None:
                    try:
                        self.on_rate_limit(exc)
                    except Exception:  # logging must not interrupt a protection retry
                        logging.getLogger(__name__).warning("Could not report OKX protection retry")
                if not positions:
                    sleep(backoff)

    # ------------------------------------------------------------------ public API
    def get(self, path: str, params: Optional[Dict[str, Any]] = None, auth: bool = False) -> List[Any]:
        params = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        rp = path + (("?" + urlencode(params)) if params else "")

        def fetch():
            r = self.session.get(self.base_url + rp, headers=self._headers("GET", rp, "", auth), timeout=self.timeout_s,
                                 allow_redirects=not auth)
            return self._handle(r, path)

        if auth and path in PROTECTION_READS:
            return self._protection_request(path, fetch)
        if not auth:
            return public_get(path, fetch, bulk_funding=path == FUNDING and params.get("instId") == "ANY")
        return fetch()

    def post(self, path: str, body: Dict[str, Any], *, exp_time_ms: Optional[int] = None) -> List[Any]:
        if self.read_only:
            raise ReadOnlyViolation(f"read-only: refused POST {path}")
        if self.env == "live" and not self.allow_live_orders:
            raise ReadOnlyViolation(f"live orders are not enabled: refused POST {path}")
        b = json.dumps(body, separators=(",", ":"))

        def send():
            late = {"expTime": str(exp_time_ms)} if exp_time_ms is not None else {}   # OKX drops an order that arrives after it
            r = self.session.post(self.base_url + path, data=b, headers={**self._headers("POST", path, b, True), **late},
                                  timeout=self.timeout_s, allow_redirects=False)
            return self._handle(r, path)

        if path == "/api/v5/trade/amend-algos" or (path == "/api/v5/trade/order-algo" and "slTriggerPx" in body):
            data = self._protection_request(path, send)
        else:
            data = send()
        # Order-style endpoints return code 0 with per-item sCode; treat a failed item as an error.
        for item in data:
            if isinstance(item, dict) and str(item.get("sCode", "0")) not in ("0", ""):
                raise OkxError("item", item.get("sMsg", ""), data, path)
        return data
