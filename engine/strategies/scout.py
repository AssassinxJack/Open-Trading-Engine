"""SCOUT: reads one configurable OKX BTC derivatives contract and hands a timestamped
MarketSnapshot to FILTER.

Read-only. Endpoints (OKX v5, EEA host https://eea.okx.com, demo header x-simulated-trading: 1
is added by the shared OKX client):
  GET /api/v5/public/instruments   contract spec (ctVal, ctMult, lotSz, minSz, tickSz, state)
  GET /api/v5/account/instruments  (signed) confirms the DEMO account can trade this instId
  GET /api/v5/market/candles       [ts,o,h,l,c,vol,volCcy,volCcyQuote,confirm], newest first
  GET /api/v5/public/mark-price    markPx + ts
  GET /api/v5/market/ticker        last, best bid/ask + sizes, volCcy24h, ts
  GET /api/v5/market/books         bids/asks [px, sz(contracts), _, numOrders]

Scout never decides anything: every missing or failed piece is left as None and recorded in
snapshot.errors so FILTER can reject it with a reason. Scout never raises out of take_snapshot().

Client contract (provided by the shared OKX client):
  client.get(path: str, params: dict, auth: bool = False) -> list   # the response "data" array,
      raises on HTTP error or code != "0"
  client.has_credentials -> bool
"""
from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from dataclasses import asdict, dataclass, field


def now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class InstrumentSpec:
    inst_id: str
    inst_type: str
    ct_type: str
    ct_val: float
    ct_mult: float
    ct_val_ccy: str
    settle_ccy: str
    lot_sz: float
    min_sz: float
    tick_sz: float
    state: str
    rule_type: str = "normal"
    max_mkt_sz: float = 0.0
    max_lever: float = 0.0
    exp_time: str = ""

    def contract_value_usd(self, price: float) -> float:
        """Gross USD value of ONE contract: linear ctVal*ctMult*price, inverse ctVal*ctMult."""
        if self.ct_type == "inverse":
            return self.ct_val * self.ct_mult
        return self.ct_val * self.ct_mult * price

    @classmethod
    def from_okx(cls, d: Dict[str, Any]) -> "InstrumentSpec":
        f = lambda k: float(d.get(k) or 0)  # noqa: E731
        return cls(inst_id=d["instId"], inst_type=d.get("instType", ""), ct_type=d.get("ctType") or "linear",
                   ct_val=f("ctVal"), ct_mult=f("ctMult") or 1.0, ct_val_ccy=d.get("ctValCcy", ""),
                   settle_ccy=d.get("settleCcy", ""), lot_sz=f("lotSz"), min_sz=f("minSz"), tick_sz=f("tickSz"),
                   state=d.get("state", ""), rule_type=d.get("ruleType") or "normal", max_mkt_sz=f("maxMktSz"),
                   max_lever=f("lever"), exp_time=d.get("expTime", ""))


@dataclass
class Candle:
    ts: int
    o: float
    h: float
    l: float  # noqa: E741
    c: float
    vol: float          # quote-currency (USD/USDT) volume
    confirmed: bool


@dataclass
class MarketSnapshot:
    """SCOUT -> FILTER handoff. Prices in quote ccy, book sizes in contracts, times in ms."""
    snapshot_id: str
    inst_id: str
    taken_at_ms: int
    instrument: Optional[InstrumentSpec]
    instrument_validated: bool
    last_px: Optional[float]
    mark_px: Optional[float]
    mark_ts: Optional[int]
    bid_px: Optional[float]
    ask_px: Optional[float]
    bid_sz: Optional[float]
    ask_sz: Optional[float]
    book_ts: Optional[int]
    bids: List[List[float]] = field(default_factory=list)
    asks: List[List[float]] = field(default_factory=list)
    vol_24h_ccy: Optional[float] = None   # 24h volume converted to USD
    ticker_ts: Optional[int] = None
    candles: List[Candle] = field(default_factory=list)  # oldest -> newest
    errors: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {"snapshot_id": self.snapshot_id, "inst_id": self.inst_id, "taken_at_ms": self.taken_at_ms,
                "validated": self.instrument_validated, "last_px": self.last_px, "mark_px": self.mark_px,
                "bid_px": self.bid_px, "ask_px": self.ask_px, "candles": len(self.candles), "errors": self.errors}

    def to_dict(self) -> Dict[str, Any]:
        """Plain dict for FILTER/ANALYST. 'ts' = snapshot time; candles carry 'confirm' as '1'/'0'."""
        d = asdict(self)
        d["ts"] = self.taken_at_ms
        d["vol_24h_usd"] = self.vol_24h_ccy
        d["candles"] = [{"ts": c.ts, "o": c.o, "h": c.h, "l": c.l, "c": c.c, "vol": c.vol,
                         "confirm": "1" if c.confirmed else "0"} for c in self.candles]
        return d


BTC_PREFIXES = ("BTC-",)
SUPPORTED_INST_TYPES = ("SWAP", "FUTURES")  # X-Perps are FUTURES with ruleType=xperp


def _f(v: Any) -> Optional[float]:
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _i(v: Any) -> Optional[int]:
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


class Scout:
    MODULE = "SCOUT"

    def __init__(self, client, settings: Dict[str, Any], logger=None, clock=time.time):
        self.client = client
        inst = settings["instrument"]
        sc = settings.get("scout", {})
        self.inst_id: str = inst["inst_id"]
        self.inst_type: str = inst.get("inst_type", "SWAP").upper()
        self.bar: str = sc.get("bar", "1m")
        self.candle_limit: int = int(sc.get("candle_limit", 100))
        self.book_depth: int = int(sc.get("book_depth", 50))
        self.spec_ttl_s: float = float(sc.get("spec_refresh_s", 300))
        self.logger = logger
        self.clock = clock
        self._spec: Optional[InstrumentSpec] = None
        self._spec_at: float = 0.0
        self._validated: bool = False
        self._validation_errors: List[str] = []

    # ------------------------------------------------------------------ instrument
    def validate_instrument(self, force: bool = False) -> tuple[Optional[InstrumentSpec], bool, List[str]]:
        """Returns (spec, validated_against_demo_account, errors). Cached for spec_refresh_s."""
        if not force and self._spec is not None and self.clock() - self._spec_at < self.spec_ttl_s:
            return self._spec, self._validated, list(self._validation_errors)

        errors: List[str] = []
        spec: Optional[InstrumentSpec] = None
        validated = False

        if not self.inst_id.upper().startswith(BTC_PREFIXES):
            errors.append(f"instrument {self.inst_id} is not a BTC contract")
        if self.inst_type not in SUPPORTED_INST_TYPES:
            errors.append(f"instType {self.inst_type} not supported (use SWAP or FUTURES)")

        try:
            rows = self.client.get("/api/v5/public/instruments",
                                   {"instType": self.inst_type, "instId": self.inst_id})
            if rows:
                spec = InstrumentSpec.from_okx(rows[0])
                if spec.state != "live":
                    errors.append(f"instrument state is '{spec.state}', not live")
                if spec.ct_val <= 0 or spec.lot_sz <= 0 or spec.min_sz <= 0 or spec.tick_sz <= 0:
                    errors.append("instrument spec incomplete (ctVal/lotSz/minSz/tickSz)")
            else:
                errors.append(f"instrument {self.inst_id} ({self.inst_type}) not found on OKX")
        except Exception as e:  # noqa: BLE001
            errors.append(f"public instruments request failed: {type(e).__name__}: {e}")

        if spec is not None:
            if getattr(self.client, "has_credentials", False):
                try:
                    acct = self.client.get("/api/v5/account/instruments",
                                           {"instType": self.inst_type, "instId": self.inst_id}, auth=True)
                    match = [r for r in acct or [] if r.get("instId") == self.inst_id]
                    if not match:
                        errors.append("instrument not tradable on this demo account")
                    elif match[0].get("state") not in (None, "", "live"):
                        errors.append(f"demo account reports state '{match[0].get('state')}'")
                    else:
                        validated = not errors
                except Exception as e:  # noqa: BLE001
                    errors.append(f"demo account instrument check failed: {type(e).__name__}: {e}")
            else:
                errors.append("no demo credentials: instrument not validated against the demo account")

        self._spec, self._spec_at, self._validated, self._validation_errors = spec, self.clock(), validated, errors
        self._log("instrument_validation", inst_id=self.inst_id, validated=validated, errors=errors)
        return spec, validated, list(errors)

    # ------------------------------------------------------------------ market data
    def _candles(self, errors: List[str]) -> List[Candle]:
        try:
            rows = self.client.get("/api/v5/market/candles",
                                   {"instId": self.inst_id, "bar": self.bar, "limit": str(self.candle_limit)})
        except Exception as e:  # noqa: BLE001
            errors.append(f"candles request failed: {type(e).__name__}: {e}")
            return []
        out: List[Candle] = []
        for r in rows or []:
            try:
                vol_q = _f(r[7]) if len(r) > 7 else None
                out.append(Candle(ts=int(r[0]), o=float(r[1]), h=float(r[2]), l=float(r[3]), c=float(r[4]),
                                  vol=vol_q if vol_q is not None else float(r[5]),  # quote-ccy volume
                                  confirmed=str(r[8] if len(r) > 8 else "1") == "1"))
            except (IndexError, TypeError, ValueError):
                errors.append("malformed candle row skipped")
        out.sort(key=lambda c: c.ts)  # OKX returns newest first; handoff is oldest -> newest
        if not out:
            errors.append("no candles returned")
        return out

    def _mark(self, errors: List[str]) -> tuple[Optional[float], Optional[int]]:
        try:
            rows = self.client.get("/api/v5/public/mark-price", {"instType": self.inst_type, "instId": self.inst_id})
            if rows:
                return _f(rows[0].get("markPx")), _i(rows[0].get("ts"))
            errors.append("mark price missing")
        except Exception as e:  # noqa: BLE001
            errors.append(f"mark price request failed: {type(e).__name__}: {e}")
        return None, None

    def _ticker(self, errors: List[str]) -> Dict[str, Any]:
        try:
            rows = self.client.get("/api/v5/market/ticker", {"instId": self.inst_id})
            if rows:
                return rows[0]
            errors.append("ticker missing")
        except Exception as e:  # noqa: BLE001
            errors.append(f"ticker request failed: {type(e).__name__}: {e}")
        return {}

    def _book(self, errors: List[str]) -> Dict[str, Any]:
        try:
            rows = self.client.get("/api/v5/market/books", {"instId": self.inst_id, "sz": str(self.book_depth)})
            if rows:
                return rows[0]
            errors.append("order book missing")
        except Exception as e:  # noqa: BLE001
            errors.append(f"order book request failed: {type(e).__name__}: {e}")
        return {}

    @staticmethod
    def _levels(raw: Any) -> List[List[float]]:
        out = []
        for lvl in raw or []:
            px, sz = _f(lvl[0]) if lvl else None, _f(lvl[1]) if len(lvl) > 1 else None
            if px and sz is not None:
                out.append([px, sz])
        return out

    # ------------------------------------------------------------------ handoff
    def take_snapshot(self) -> MarketSnapshot:
        """Build one timestamped snapshot for FILTER. Never raises."""
        errors: List[str] = []
        try:
            spec, validated, v_errs = self.validate_instrument()
        except Exception as e:  # noqa: BLE001
            spec, validated, v_errs = None, False, [f"instrument validation crashed: {e}"]
        errors.extend(v_errs)

        candles = self._candles(errors)
        mark_px, mark_ts = self._mark(errors)
        tk = self._ticker(errors)
        book = self._book(errors)

        bids, asks = self._levels(book.get("bids")), self._levels(book.get("asks"))
        last_px = _f(tk.get("last"))
        # Prefer the full book's top level; fall back to ticker best bid/ask.
        bid_px = bids[0][0] if bids else _f(tk.get("bidPx"))
        bid_sz = bids[0][1] if bids else _f(tk.get("bidSz"))
        ask_px = asks[0][0] if asks else _f(tk.get("askPx"))
        ask_sz = asks[0][1] if asks else _f(tk.get("askSz"))
        book_ts = _i(book.get("ts")) or _i(tk.get("ts"))
        if bid_px is None or ask_px is None:
            errors.append("best bid/ask missing")

        # 24h volume in USD: linear volCcy24h is base ccy (BTC) -> x price; inverse volCcy24h is
        # also BTC for coin-margined contracts. Both convert with last/mark price.
        vol_ccy = _f(tk.get("volCcy24h"))
        ref = last_px or mark_px
        vol_24h_usd = vol_ccy * ref if (vol_ccy is not None and ref) else None
        if vol_24h_usd is None:
            errors.append("24h volume missing")

        snap = MarketSnapshot(
            snapshot_id=f"snap-{uuid.uuid4().hex[:12]}", inst_id=self.inst_id, taken_at_ms=now_ms(),
            instrument=spec, instrument_validated=validated, last_px=last_px, mark_px=mark_px, mark_ts=mark_ts,
            bid_px=bid_px, ask_px=ask_px, bid_sz=bid_sz, ask_sz=ask_sz, book_ts=book_ts, bids=bids, asks=asks,
            vol_24h_ccy=vol_24h_usd, ticker_ts=_i(tk.get("ts")), candles=candles, errors=errors,
        )
        if self.logger is not None and hasattr(self.logger, "snapshot"):
            try:
                self.logger.snapshot(snap)
            except Exception:  # noqa: BLE001
                pass
        else:
            self._log("snapshot", **snap.summary())
        return snap

    def _log(self, event: str, **fields: Any) -> None:
        if self.logger is not None:
            try:
                self.logger.log(self.MODULE, event, **fields)
            except Exception:  # noqa: BLE001  logging must never break the data path
                pass
