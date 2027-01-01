"""SCOUT multi-market scanner (read-only): discovers eligible crypto X-Perps on the OKX Europe
Demo account and builds one candidate snapshot per contract for FILTER / ANALYST.

Eligibility (all must hold): listed in the signed DEMO /api/v5/account/instruments (instType
FUTURES), ruleType == "xperp", instCategory == "1" (crypto), state == "live", complete spec
(ctVal, lotSz, minSz, tickSz), not expiring within `min_days_to_expiry`. Everything else is
returned in `excluded` with a reason.

Per contract it tracks (only CONFIRMED candles feed the features):
  * 1m and 5m candles (OKX row order newest-first is normalised to oldest -> newest)
  * relative volume: last confirmed bar's quote volume / median of the contract's OWN prior bars
  * relative strength vs BTC over 15m and 60m (contract return minus BTC return)
  * best bid/ask, spread in bps, book depth in USD within +/- depth_band_bps per side
  * mark price + timestamps of every input so FILTER can reject stale data

Each candidate is MarketSnapshot.to_dict() (same fields the BTC desk already uses, so the
existing Filter runs on it unchanged) plus "candles_5m", "features" and "scan_id".
Network: tickers and mark prices are fetched once per scan for all FUTURES; candles (x2) and
books are per contract, paced to stay under OKX's 40 req / 2 s public limits.
"""
from __future__ import annotations

import dataclasses
import statistics
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from scout import Candle, InstrumentSpec, MarketSnapshot, Scout, _f, _i, now_ms

DEFAULTS: Dict[str, Any] = {
    "enabled": True,
    "inst_type": "FUTURES",
    "rule_type": "xperp",
    "inst_category": "1",            # 1 = crypto per OKX docs
    "benchmark": "BTC-USD_UM_XPERP-310328",
    "include": [],                   # optional allow-list of instIds (empty = all eligible)
    "coins": [],                     # optional allow-list of coins (BTC, ETH, ...): a paper account's, at Start
    "exclude": [],
    "min_days_to_expiry": 7,
    "candle_limit_1m": 100,
    "candle_limit_5m": 60,
    "rel_vol_lookback_1m": 30,
    "rel_vol_lookback_5m": 24,
    "min_baseline_vol_usd_1m": 1000.0,   # per-bar median quote volume needed for rel_vol_1m
    "min_baseline_vol_usd_5m": 5000.0,
    "book_depth": 50,
    "depth_band_bps": 25.0,
    "request_pause_s": 0.05,
    "funding_pause_s": 0.21,          # per-contract fallback: OKX allows 10 req / 2 s
    "funding_retry_s": 1.0,
    "funding_max_age_s": 300,         # a funding row is reused this long, and never past its settlement
    "funding_per_scan": 8,            # rows past half that age: refreshed early, at most this many per scan
    "funding_backoff_s": 60,          # after 50011 the instId=ANY call pauses this long, doubling ...
    "funding_backoff_max_s": 900,     # ... up to this
    "max_contracts": 40,
}

M = "SCOUT"


def _parse_candles(rows: List[Any]) -> List[Candle]:
    out: List[Candle] = []
    for r in rows or []:
        try:
            vq = _f(r[7]) if len(r) > 7 else None
            out.append(Candle(ts=int(r[0]), o=float(r[1]), h=float(r[2]), l=float(r[3]), c=float(r[4]),
                              vol=vq if vq is not None else float(r[5]),
                              confirmed=str(r[8] if len(r) > 8 else "1") == "1"))
        except (IndexError, TypeError, ValueError):
            continue
    out.sort(key=lambda c: c.ts)
    return out


def _pinned(cs: List[Candle], cutoff_ms: int, bar_ms: int) -> List[Candle]:
    """The candles as they stood at the round's minute: none that opened later, none confirmed that closed later."""
    return [dataclasses.replace(c, confirmed=c.confirmed and c.ts + bar_ms <= cutoff_ms) for c in cs if c.ts <= cutoff_ms]


def _confirmed(cs: List[Candle]) -> List[Candle]:
    return [c for c in cs if c.confirmed]


def rel_volume(cs: List[Candle], lookback: int, min_baseline: float = 0.0) -> Optional[float]:
    """Last confirmed bar's quote volume vs the median of the `lookback` confirmed bars before it.
    None when history is short or the contract's own baseline is below `min_baseline` USD per bar
    (a near-zero baseline would turn one trade into a meaningless 1000x spike)."""
    c = _confirmed(cs)
    if len(c) < lookback + 1:
        return None
    base = statistics.median(x.vol for x in c[-lookback - 1:-1])
    if base <= 0 or base < min_baseline:
        return None
    return round(c[-1].vol / base, 4)


def ret_over(cs: List[Candle], bars: int) -> Optional[float]:
    c = _confirmed(cs)
    if len(c) < bars + 1 or c[-bars - 1].c <= 0:
        return None
    return c[-1].c / c[-bars - 1].c - 1.0


def depth_usd(levels: List[List[float]], ref_px: float, band_bps: float, spec: InstrumentSpec, side: str) -> float:
    lim = ref_px * (1 - band_bps / 1e4) if side == "bid" else ref_px * (1 + band_bps / 1e4)
    tot = 0.0
    for px, sz in levels:
        if (side == "bid" and px < lim) or (side == "ask" and px > lim):
            break
        tot += sz * spec.contract_value_usd(px)
    return round(tot, 2)


class MarketScanner:
    MODULE = M

    def __init__(self, client, settings: Dict[str, Any], logger=None, clock=time.time, sleep=time.sleep):
        self.client = client
        self.stream = None   # stream.MarketStream; None: every market datum is asked for, as before
        self.cfg = {**DEFAULTS, **(settings.get("scanner") or {})}
        self.logger = logger
        self.clock, self.sleep = clock, sleep
        self.eligible: List[InstrumentSpec] = []
        self.excluded: List[Dict[str, str]] = []
        self.categories: Dict[str, str] = {}
        self.funding_rows: Dict[str, Tuple[Dict[str, Any], float]] = {}   # instId -> (OKX row, fetched at ms)
        self._bulk_pause_s, self._bulk_retry_ms = 0.0, 0.0

    # ---------------------------------------------------------------- discovery
    def discover(self) -> Tuple[List[InstrumentSpec], List[Dict[str, str]]]:
        cfg, it = self.cfg, self.cfg["inst_type"]
        eligible: List[InstrumentSpec] = []
        excluded: List[Dict[str, str]] = []
        if not getattr(self.client, "has_credentials", False):
            self._log("discovery_failed", reason="no demo credentials: cannot read the demo account's instrument list")
            self.eligible, self.excluded = [], [{"inst_id": "*", "reason": "NO_CREDENTIALS"}]
            return self.eligible, self.excluded
        try:
            acct = self.client.get("/api/v5/account/instruments", {"instType": it}, auth=True)
            pub = {d["instId"]: d for d in self.client.get("/api/v5/public/instruments", {"instType": it})}
        except Exception as e:  # noqa: BLE001
            self._log("discovery_failed", reason=f"{type(e).__name__}: {e}")
            self.eligible, self.excluded = [], [{"inst_id": "*", "reason": f"DISCOVERY_FAILED: {e}"}]
            return self.eligible, self.excluded
        inc, exc = set(cfg["include"]), set(cfg["exclude"])
        coins = {str(c).upper() for c in cfg.get("coins") or ()}   # only new entries; positions stay protected
        now = self.clock() * 1000
        for a in acct:
            iid = a.get("instId", "")
            if (a.get("ruleType") or "normal") != cfg["rule_type"]:
                continue  # dated futures etc. are not part of this scanner's universe; not reported
            p = {**pub.get(iid, {}), **{k: v for k, v in a.items() if v not in (None, "")}}
            why = None
            if str(p.get("instCategory", "")) != cfg["inst_category"]:
                why = f"NOT_CRYPTO: instCategory={p.get('instCategory') or 'n/a'}"
            elif p.get("state") != "live":
                why = f"NOT_LIVE: state={p.get('state')}"
            elif inc and iid not in inc:
                why = "NOT_IN_INCLUDE_LIST"
            elif coins and iid.split("-")[0].upper() not in coins:
                why = "NOT_IN_PAPER_ACCOUNT"
            elif iid in exc:
                why = "EXCLUDED_BY_SETTINGS"
            elif iid not in pub:
                why = "MISSING_PUBLIC_SPEC"
            if why is None:
                spec = InstrumentSpec.from_okx(p)
                exp = _i(p.get("expTime"))
                if min(spec.ct_val, spec.lot_sz, spec.min_sz, spec.tick_sz) <= 0:
                    why = "INCOMPLETE_SPEC"
                elif exp and exp - now < cfg["min_days_to_expiry"] * 86_400_000:
                    why = "EXPIRES_SOON"
                else:
                    eligible.append(spec)
                    self.categories[iid] = str(p.get("instCategory", ""))
            if why:
                excluded.append({"inst_id": iid, "reason": why})
        # Busiest first (24h volume in USD), so max_contracts keeps the most traded markets, not the first ones in
        # the alphabet. Without tickers every volume is 0 and the order falls back to the alphabet.
        tickers = self._bulk("/api/v5/market/tickers", [])
        usd = {iid: (_f(t.get("volCcy24h")) or 0.0) * (_f(t.get("last")) or 0.0) for iid, t in tickers.items()}
        eligible.sort(key=lambda s: (s.inst_id != cfg["benchmark"], -usd.get(s.inst_id, 0.0), s.inst_id))
        eligible = eligible[: int(cfg["max_contracts"])]
        self.eligible, self.excluded = eligible, excluded
        listed = ([s.inst_id for s in eligible], excluded)
        if listed != getattr(self, "_listed", None):   # only when the list changed (it was 9 kB every 5 min)
            self._listed = listed
            self._log("discovery", eligible=listed[0], excluded=excluded,
                      ranked_by="24h USD volume" if usd else "alphabet (tickers unavailable)")
        return eligible, excluded

    # ---------------------------------------------------------------- scan
    def _bulk(self, path: str, errors: List[str]) -> Dict[str, Dict[str, Any]]:
        try:
            return {d["instId"]: d for d in self.client.get(path, {"instType": self.cfg["inst_type"]})}
        except Exception as e:  # noqa: BLE001
            errors.append(f"{path} failed: {type(e).__name__}: {e}")
            return {}

    def _fresh_funding(self, iid: str, part: float = 1.0) -> bool:
        """Usable: younger than part x funding_max_age_s, and not within a minute of its settlement (a scan may
        take that long between this check and the snapshot, and the rate changes there)."""
        row, at = self.funding_rows.get(iid, ({}, 0.0))
        now = self.clock() * 1000
        return (bool(row) and now - at < part * self.cfg["funding_max_age_s"] * 1000
                and now < (_f(row.get("fundingTime")) or 0) - 60_000)

    def _funding(self, inst_ids: List[str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        """Funding rows per contract, reused while fresh (funding_max_age_s, and only until their settlement at
        fundingTime). One instId=ANY call (OKX docs) refreshes all; after 50011 Too Many Requests (the EEA hosts
        answer that often) it pauses funding_backoff_s, doubling up to funding_backoff_max_s. Meanwhile contracts
        are fetched one by one, paced for the 10 req / 2 s limit: every one without a usable row, plus at most
        funding_per_scan rows past half their age (oldest first), so they do not all expire in the same scan. A
        network error or 50011 ends that for this scan. Returns (fresh rows, per-contract errors): a contract
        without fresh funding gets an error, so the filter rejects it."""
        cfg, errs = self.cfg, {}
        if self.stream is not None:   # rows OKX pushed count as fetched when they arrived
            for iid, (row, at) in self.stream.funding().items():
                if at > self.funding_rows.get(iid, ({}, 0.0))[1]:
                    self.funding_rows[iid] = (row, at)
        todo = [i for i in inst_ids if not self._fresh_funding(i, 0.5)]
        if todo and self.clock() * 1000 >= self._bulk_retry_ms:
            try:
                got = self.client.get("/api/v5/public/funding-rate", {"instId": "ANY"}) or []
                at = self.clock() * 1000
                self.funding_rows.update({d["instId"]: (d, at) for d in got if d.get("instId")})
                self._bulk_pause_s = 0.0
            except Exception as e:  # noqa: BLE001
                if "50011" in str(e):
                    self._bulk_pause_s = min(max(2 * self._bulk_pause_s, cfg["funding_backoff_s"]),
                                             cfg["funding_backoff_max_s"])
                    self._bulk_retry_ms = self.clock() * 1000 + self._bulk_pause_s * 1000
                self._log("funding_bulk_failed", reason=f"{type(e).__name__}: {e}", fallback="per_contract",
                          bulk_pause_s=self._bulk_pause_s)
        need = [i for i in inst_ids if not self._fresh_funding(i)]
        soon = sorted((i for i in inst_ids if i not in need and not self._fresh_funding(i, 0.5)),
                      key=lambda i: self.funding_rows[i][1])[: int(cfg["funding_per_scan"])]
        for iid in need + soon:
            self.sleep(cfg["funding_pause_s"])
            for attempt in range(2):
                try:
                    got = self.client.get("/api/v5/public/funding-rate", {"instId": iid}) or []
                    if got:
                        self.funding_rows[iid] = (got[0], self.clock() * 1000)
                    else:
                        errs[iid] = "funding-rate returned no row"
                    break
                except Exception as e:  # noqa: BLE001
                    last = e
                    errs[iid] = f"funding-rate request failed: {type(e).__name__}: {e}"
                    if attempt == 0:
                        self.sleep(cfg["funding_retry_s"])
            else:
                if isinstance(last, OSError) or "50011" in str(last):   # DNS / timeout / rate limit: next scan
                    break
        rows = {i: self.funding_rows[i][0] for i in inst_ids if self._fresh_funding(i)}
        for i in inst_ids:
            if i not in rows and i not in errs:
                errs[i] = ("funding stale: older than the limit or past its settlement" if i in self.funding_rows
                           else "funding not fetched yet")
        return rows, errs

    def _candles(self, iid: str, bar: str, limit: int, errors: List[str], used: Dict[str, int]) -> List[Any]:
        """The stream's candles when it can vouch for them, else one request, which also seeds the stream."""
        rows = self.stream.candles(iid, bar, int(limit)) if self.stream is not None else None
        if rows is not None:
            used["candles"] += 1
            return rows
        rows = self._get("/api/v5/market/candles", {"instId": iid, "bar": bar, "limit": str(limit)}, errors,
                         f"{bar} candles")
        if self.stream is not None:
            self.stream.seed(iid, bar, rows)
        return rows

    def _get(self, path: str, params: Dict[str, Any], errors: List[str], what: str) -> List[Any]:
        self.sleep(self.cfg["request_pause_s"])
        try:
            return self.client.get(path, params) or []
        except Exception as e:  # noqa: BLE001
            errors.append(f"{what} request failed: {type(e).__name__}: {e}")
            return []

    def scan(self, rediscover: bool = False, cutoff_ms: Optional[int] = None) -> Dict[str, Any]:
        """One pass over every eligible contract. Never raises. cutoff_ms: the round's minute; a scan that runs
        past it still sees each market's candles as they stood then (default: the minute this scan starts in)."""
        cutoff = now_ms() // 60_000 * 60_000 if cutoff_ms is None else int(cutoff_ms)
        if rediscover or not self.eligible:
            self.discover()
        cfg, scan_id, started = self.cfg, f"scan-{uuid.uuid4().hex[:10]}", now_ms()
        # Fetch order keeps the quote data fresh: slow candle history first, then books in a tight
        # loop, then one bulk ticker + mark-price call, so every snapshot's price timestamps are
        # within a few seconds of each other no matter how many contracts are scanned.
        raw: Dict[str, Dict[str, Any]] = {}
        used = {"candles": 0, "books": 0, "tickers": 0, "marks": 0}   # read from the stream, not asked for
        for spec in self.eligible:
            iid, errs = spec.inst_id, []
            c1 = _pinned(_parse_candles(self._candles(iid, "1m", cfg["candle_limit_1m"], errs, used)), cutoff, 60_000)
            c5 = _pinned(_parse_candles(self._candles(iid, "5m", cfg["candle_limit_5m"], errs, used)), cutoff, 300_000)
            raw[iid] = {"spec": spec, "c1": c1, "c5": c5, "book": {}, "errs": errs}
        funding, fund_errs = self._funding(list(raw))  # not time-critical: fetched before the quotes
        for iid, r in raw.items():
            if iid in fund_errs:
                r["errs"].append(fund_errs[iid])  # only that contract, never the whole scan
            book = self.stream.book(iid, int(cfg["book_depth"])) if self.stream is not None else None
            if book is not None:
                used["books"] += 1
                r["book"] = book
                continue
            bk = self._get("/api/v5/market/books", {"instId": iid, "sz": str(cfg["book_depth"])}, r["errs"], "order book")
            r["book"] = bk[0] if bk else {}
        bulk_err: List[str] = []
        tickers = self.stream.rows("tickers", list(raw)) if self.stream is not None and raw else None
        marks = self.stream.rows("mark-price", list(raw)) if self.stream is not None and raw else None
        used["tickers"], used["marks"] = int(tickers is not None), int(marks is not None)
        tickers = tickers if tickers is not None else self._bulk("/api/v5/market/tickers", bulk_err)
        marks = marks if marks is not None else self._bulk("/api/v5/public/mark-price", bulk_err)
        for r in raw.values():
            r["errs"].extend(bulk_err)

        bench = raw.get(cfg["benchmark"])
        b15 = ret_over(bench["c1"], 15) if bench else None
        b60 = ret_over(bench["c1"], 60) if bench else None

        candidates = []
        for iid, r in raw.items():
            spec, errs, book = r["spec"], r["errs"], r["book"]
            tk, mk = tickers.get(iid, {}), marks.get(iid, {})
            bids, asks = Scout._levels(book.get("bids")), Scout._levels(book.get("asks"))
            book_ts = _i(book.get("ts"))
            bid = bids[0][0] if bids else _f(tk.get("bidPx"))
            ask = asks[0][0] if asks else _f(tk.get("askPx"))
            last, mark = _f(tk.get("last")), _f(mk.get("markPx"))
            for name, v in (("ticker", tk), ("mark price", mk)):
                if not v:
                    errs.append(f"{name} missing")
            if bid is None or ask is None:
                errs.append("best bid/ask missing")
            if not _confirmed(r["c1"]):
                errs.append("no confirmed 1m candles")
            if not _confirmed(r["c5"]):
                errs.append("no confirmed 5m candles")
            ref = last or mark
            vol_ccy = _f(tk.get("volCcy24h"))
            # volCcy24h is in the contract's base coin (ctValCcy); convert to USD with price.
            vol_usd = vol_ccy * ref if (vol_ccy is not None and ref) else None
            mid = (bid + ask) / 2 if (bid and ask) else None
            spread_bps = round((ask - bid) / mid * 1e4, 3) if mid else None
            r15, r60 = ret_over(r["c1"], 15), ret_over(r["c1"], 60)
            feats = {
                "rel_vol_1m": rel_volume(r["c1"], cfg["rel_vol_lookback_1m"], cfg["min_baseline_vol_usd_1m"]),
                "rel_vol_5m": rel_volume(r["c5"], cfg["rel_vol_lookback_5m"], cfg["min_baseline_vol_usd_5m"]),
                "ret_15m": None if r15 is None else round(r15, 6),
                "ret_60m": None if r60 is None else round(r60, 6),
                "rs_vs_btc_15m": None if (r15 is None or b15 is None) else round(r15 - b15, 6),
                "rs_vs_btc_60m": None if (r60 is None or b60 is None) else round(r60 - b60, 6),
                "spread_bps": spread_bps,
                "depth_bid_usd": depth_usd(bids, mid, cfg["depth_band_bps"], spec, "bid") if mid and book_ts is not None else None,
                "depth_ask_usd": depth_usd(asks, mid, cfg["depth_band_bps"], spec, "ask") if mid and book_ts is not None else None,
                "depth_band_bps": cfg["depth_band_bps"],
                "last_1m_confirmed_ts": (_confirmed(r["c1"]) or [Candle(0, 0, 0, 0, 0, 0, True)])[-1].ts or None,
                "last_5m_confirmed_ts": (_confirmed(r["c5"]) or [Candle(0, 0, 0, 0, 0, 0, True)])[-1].ts or None,
                "is_benchmark": iid == cfg["benchmark"],
            }
            snap = MarketSnapshot(
                snapshot_id=f"snap-{uuid.uuid4().hex[:12]}", inst_id=iid, taken_at_ms=now_ms(), instrument=spec,
                instrument_validated=True,  # came from the signed demo-account list this session
                last_px=last, mark_px=mark, mark_ts=_i(mk.get("ts")), bid_px=bid, ask_px=ask,
                bid_sz=bids[0][1] if bids else _f(tk.get("bidSz")), ask_sz=asks[0][1] if asks else _f(tk.get("askSz")),
                book_ts=book_ts, bids=bids, asks=asks, vol_24h_ccy=vol_usd,
                ticker_ts=_i(tk.get("ts")), candles=r["c1"], errors=errs)
            d = snap.to_dict()
            d["candles_5m"] = [{"ts": c.ts, "o": c.o, "h": c.h, "l": c.l, "c": c.c, "vol": c.vol,
                                "confirm": "1" if c.confirmed else "0"} for c in r["c5"]]
            d["features"], d["scan_id"] = feats, scan_id
            d["inst_category"] = self.categories.get(iid, "")
            d["funding"] = funding.get(iid)  # raw OKX /public/funding-rate row, or None if not fresh
            d["funding_age_ms"] = int(now_ms() - self.funding_rows[iid][1]) if iid in funding else None
            candidates.append(d)
            self._log("candidate_snapshot", ref=d["snapshot_id"], scan_id=scan_id, inst_id=iid,
                      mark_px=mark, spread_bps=spread_bps, errors=errs,
                      **{k: feats[k] for k in ("rel_vol_1m", "rel_vol_5m", "rs_vs_btc_15m", "depth_bid_usd", "depth_ask_usd")})

        out = {"scan_id": scan_id, "started_ms": started, "cutoff_ms": cutoff, "finished_ms": now_ms(), "benchmark": cfg["benchmark"],
               "benchmark_found": bench is not None, "candidates": candidates, "excluded": list(self.excluded)}
        self._log("scan_complete", ref=scan_id, scanned=len(candidates), excluded=len(self.excluded),
                  duration_ms=out["finished_ms"] - started, from_stream=used)
        return out

    def requote(self, snap: Dict[str, Any]) -> Dict[str, Any]:
        """This snapshot with the stream's book, ticker and mark price of now, for an entry whose decision came
        after the scan. Unless the stream vouches for all three, the old quote stays with its own times and the filter
        judges its age. Funding the scan did not have: only a row the desk holds by now, under the scan's own rule."""
        iid, out = snap["inst_id"], dict(snap)
        if not out.get("funding"):
            pushed = self.stream.funding().get(iid) if self.stream is not None else None
            if pushed and pushed[1] > self.funding_rows.get(iid, ({}, 0.0))[1]:
                self.funding_rows[iid] = pushed
            if self._fresh_funding(iid):
                row, at = self.funding_rows[iid]
                out.update(funding=row, funding_age_ms=int(now_ms() - at),
                           errors=[e for e in out.get("errors") or [] if not str(e).startswith("funding")])
        if self.stream is None:
            return out
        book = self.stream.book(iid, int(self.cfg["book_depth"])) or {}
        tk = (self.stream.rows("tickers", [iid]) or {}).get(iid)
        mk = (self.stream.rows("mark-price", [iid]) or {}).get(iid)
        bids, asks = Scout._levels(book.get("bids")), Scout._levels(book.get("asks"))
        if tk and mk and bids and asks:
            out.update(taken_at_ms=now_ms(), last_px=_f(tk.get("last")), ticker_ts=_i(tk.get("ts")),
                       mark_px=_f(mk.get("markPx")), mark_ts=_i(mk.get("ts")), book_ts=_i(book.get("ts")),
                       bids=bids, asks=asks, bid_px=bids[0][0], bid_sz=bids[0][1], ask_px=asks[0][0], ask_sz=asks[0][1])
        return out

    def _log(self, event: str, ref: Optional[str] = None, **f: Any) -> None:
        if self.logger is None:
            return
        try:
            self.logger.log(M, event, ref=ref, **f)
        except TypeError:
            try:
                self.logger.log(M, event, **f)
            except Exception:  # noqa: BLE001
                pass
        except Exception:  # noqa: BLE001
            pass


def main() -> int:  # py scanner.py  -> read-only scan report (needs demo credentials)
    import json
    from config import load_settings
    from okx_client import OkxClient
    s = load_settings()
    ok = s["okx"]
    c = OkxClient(ok["api_key"], ok["secret_key"], ok["passphrase"], ok["base_url"], ok.get("timeout_s", 10), read_only=True)
    res = MarketScanner(c, s).scan()
    print(json.dumps({"scan_id": res["scan_id"], "excluded": res["excluded"],
                      "candidates": [{"inst_id": d["inst_id"], "mark_px": d["mark_px"], "errors": d["errors"], **d["features"]}
                                     for d in res["candidates"]]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
