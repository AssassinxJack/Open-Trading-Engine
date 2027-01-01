"""LOGGER -> dashboard data layer (read-only).

Turns the desk's real files into one JSON view for the browser dashboard:
  logs/decisions.jsonl          every module decision (written by logger.DeskLogger)
  state/desk_state.json         demo state (state/dry_run_state.json for --dry-run)
  settings.json / defaults      non-secret settings only (instrument, risk buffer, intervals)

Never writes anything, never calls OKX, never reads or returns credentials.
`sample_view` returns clearly labelled SAMPLE data so the GUI opens without an API key.

CLI:  py dashboard_data.py            -> live view JSON
      py dashboard_data.py --sample   -> sample view JSON
"""
from __future__ import annotations

import calendar
import fnmatch
import json
import os
import re
import sys
import threading
import time
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as BASE_DIR  # noqa: E402
from tools.paths import SHORT_TABLE, real_file  # noqa: E402

from log_io import jsonl_records
from state import read_json_object
from dashboard.training_page import checkpoint_time, checkpoint_version, training_summary_state
from engine.learning.scheduler_store import read_jobs, read_poll
from engine.demo import compass_journal, fill_sim
from tools.desk_db import read_round_results

MODULES = ["SCOUT", "FILTER", "ANALYST", "EXECUTOR", "RISK", "LOGGER"]
DISPLAY = {"SCOUT": "Scout", "FILTER": "Filter", "ANALYST": "Analyst", "EXECUTOR": "Executer",
           "RISK": "Risk", "LOGGER": "Logger"}
COLORS = {"SCOUT": "#38bdf8", "FILTER": "#a78bfa", "ANALYST": "#facc15", "EXECUTOR": "#34d399",
          "RISK": "#f87171", "LOGGER": "#94a3b8"}
HANDOFFS = [["SCOUT", "FILTER", "market snapshot"], ["FILTER", "ANALYST", "approved snapshot"],
            ["FILTER", "LOGGER", "rejection reasons"], ["ANALYST", "RISK", "signal + score"],
            ["RISK", "EXECUTOR", "approval / veto"], ["EXECUTOR", "RISK", "confirmed fills"],
            ["ANALYST", "LOGGER", "no trade"], ["RISK", "LOGGER", "vetoes, stop changes"],
            ["EXECUTOR", "LOGGER", "orders, fills, fees"]]


def _handoff(e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Map one logged event to the arrow it travelled along, or None. Only real events light an arrow:
    FILTER->ANALYST only for an approved snapshot, FILTER->LOGGER for a rejection with its reasons."""
    m, ev = e.get("module"), e.get("event") or ""
    edge = None
    if m == "SCOUT" and ev == "snapshot":
        edge = ("SCOUT", "FILTER", "snapshot", True, f"mark {e.get('mark_px')}")
    elif m == "FILTER" and ev == "approved":
        edge = ("FILTER", "ANALYST", "passed", True, "all checks passed")
    elif m == "FILTER" and ev == "rejected":
        edge = ("FILTER", "LOGGER", "rejected", False, "; ".join(map(str, e.get("reasons") or [])) or "rejected")
    elif m == "ANALYST" and ev == "signal":
        edge = ("ANALYST", "RISK", "signal", True, f"{e.get('action')} score {e.get('score')}")
    elif m == "ANALYST" and ev == "no_trade":
        edge = ("ANALYST", "LOGGER", "no trade", False,
                (f"score {e.get('score')}: " if e.get("score") is not None else "") + str(e.get("reason", "")))
    elif m == "RISK" and ev == "approve":
        edge = ("RISK", "EXECUTOR", "approved", True, str(e.get("reason", "")))
    elif m == "RISK" and ev == "veto":
        edge = ("RISK", "LOGGER", "veto", False, str(e.get("reason", "")))
    elif m == "EXECUTOR" and (ev == "partial_fill" or (ev.startswith("fill_") and "error" not in ev)):
        edge = ("EXECUTOR", "RISK", ev.replace("_", " "), True, f"{e.get('acc_fill_sz')} @ {e.get('avg_px')}")
    elif m == "EXECUTOR" and ev.startswith("order_"):
        edge = ("EXECUTOR", "LOGGER", ev.replace("_", " "), "fail" not in ev and "reject" not in ev,
                f"ord {e.get('ord_id') or '-'}" + (f": {e['reason']}" if e.get("reason") else ""))
    elif m == "RISK" and ev in ("close_sent", "close_failed", "exit_in_progress"):
        edge = ("RISK", "LOGGER", ev.replace("_", " "), ev != "close_failed", _summary(e))
    elif m == "RISK" and ev.startswith("stop_"):
        edge = ("RISK", "LOGGER", ev.replace("_", " "), not any(x in ev for x in ("fail", "unconfirmed", "breached")),
                _summary(e))
    if not edge:
        return None
    a, b, kind, ok, detail = edge
    codes = [str(r).split(":")[0].strip() for r in (e.get("reasons") or [])] if m == "FILTER" else []
    return {"id": f"{e.get('ts_ms')}-{m}-{ev}-{e.get('ref') or ''}", "ts_ms": e.get("ts_ms"), "from": a, "to": b,
            "kind": kind, "ok": ok, "detail": detail[:200], "codes": codes,
            "snapshot_id": (e.get("snapshot_id") or e.get("ref")) if m in ("SCOUT", "FILTER") else None}


def _scanner(events: List[Dict[str, Any]], log_dir: Optional[Path] = None, *, compact: bool = False) -> Dict[str, Any]:
    """Watchlist from the latest completed scan + strategy comparison (out-of-sample only ranks). the log holds
    the signal rows only; the scan's whole watchlist is in <log dir>/watchlist.json (scanner_analyst)."""
    sc = [e for e in events if e.get("module") == "SCANNER"]
    done = [e for e in sc if e.get("event") == "scan_done"]
    last_scan = done[-1] if done else None
    sid = last_scan.get("scan_id") if last_scan else None
    if sid is None:  # scan still running or no scan_done logged: use the newest scan_id seen
        sid = next((e.get("scan_id") for e in reversed(sc) if e.get("event") == "candidate"), None)
    rows = [e for e in sc if e.get("event") == "candidate" and e.get("scan_id") == sid]
    path = Path(log_dir) / "watchlist.json" if log_dir is not None else None
    kept = _desk_file(path, _file_mark(path)) if path is not None else {}
    if kept.get("scan_id") == sid and isinstance(kept.get("rows"), list):   # every row of that scan
        rows = kept["rows"]
    if compact:
        return {"scan_id": sid, "scan_ts_ms": (last_scan or {}).get("ts_ms") or (rows[-1].get("ts_ms") if rows else None),
                "scanned": (last_scan or {}).get("scanned"), "qualified": sum(bool(row.get("qualified")) for row in rows)}
    watch = [{"ts_ms": e.get("ts_ms"), "inst_id": e.get("inst_id"), "strategy": e.get("strategy"),
              "action": e.get("action"), "score": _f(e.get("score")), "reason": e.get("reason"),
              "qualified": bool(e.get("qualified")), "rank": e.get("rank"), "costs": e.get("costs") or {},
              "est_cost_bps": _f((e.get("costs") or {}).get("total_bps")),
              "reject_codes": e.get("reject_codes") or []} for e in rows]
    watch.sort(key=lambda r: (not r["qualified"], r["rank"] if r["rank"] is not None else 9999, -(r["score"] or 0)))
    latest: Dict[tuple, Dict[str, Any]] = {}
    for e in sc:
        if e.get("event") == "strategy_result":
            latest[(e.get("strategy"), e.get("exit_mode") or "original", e.get("split"))] = e
    strategies = []
    for (name, xm, split), e in sorted(latest.items(), key=lambda kv: (kv[0][2] != "out_of_sample", str(kv[0][0]), kv[0][1])):
        strategies.append({"exit_mode": xm, **{k: e.get(k) for k in ("strategy", "split", "trades", "net_bps_total", "gross_bps_total",
                                                  "cost_bps_total", "win_rate", "max_drawdown_bps", "period_start_ms",
                                                  "period_end_ms", "tuned_period", "markets", "ts_ms")}})
    oos = [r for r in strategies if r["split"] == "out_of_sample"]
    best = max(oos, key=lambda r: r.get("net_bps_total") or float("-inf")) if oos else None
    q = [r for r in watch if r["qualified"]]
    return {"scan_id": sid, "scan_ts_ms": (last_scan or {}).get("ts_ms") or (rows[-1]["ts_ms"] if rows else None),
            "scan_complete": last_scan is not None and last_scan.get("scan_id") == sid,
            "scanned": (last_scan or {}).get("scanned"), "qualified": len(q), "failed": len(watch) - len(q),
            "no_trade": bool(watch) and not q, "watchlist": watch, "strategies": strategies,
            "oos_leader": (f"{best['strategy']} / {best['exit_mode']}"
                           if best and (best.get("net_bps_total") or 0) > 0 else None),
            "note": "Strategies are compared only on out_of_sample data (not used for tuning), after costs."}


def _stat(m: str, mine: List[Dict[str, Any]], run: List[Dict[str, Any]], inst_id: Optional[str],
          position: Optional[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, Any]:
    """The 'useful number' for each bot's row in the activity panel."""
    cnt = lambda pred: sum(1 for e in mine if pred(e))  # noqa: E731
    if m == "SCOUT":
        n = cnt(lambda e: e.get("event") == "snapshot" and e.get("inst_id") in (None, inst_id))
        return {"label": f"{inst_id or 'BTC'} snapshots checked", "value": n, "text": f"{n} snapshots"}
    if m == "FILTER":
        ok, bad = cnt(lambda e: e.get("event") == "approved"), cnt(lambda e: e.get("event") == "rejected")
        last = next((e for e in reversed(mine) if e.get("event") in ("approved", "rejected")), {})
        mt = last.get("metrics") or {}
        return {"label": "checks passed / rejected", "passed": ok, "rejected": bad,
                "spread_bps": _f(mt.get("spread_bps")), "vol_24h_usd": _f(mt.get("vol_24h_usd")),
                "last_codes": [str(r).split(":")[0].strip() for r in (last.get("reasons") or [])],
                "text": f"{ok} passed / {bad} rejected"}
    if m == "ANALYST":
        last = next((e for e in reversed(mine) if e.get("event") in ("signal", "no_trade")), None)
        if not last:
            return {"label": "latest signal", "text": "no signal yet"}
        sc = _f(last.get("score"))
        return {"label": "latest signal", "action": last.get("action"), "score": sc,
                "text": f"{last.get('action')} {sc:.2f}" if sc is not None else str(last.get("action"))}
    if m == "EXECUTOR":
        orders = cnt(lambda e: e.get("event") in ("order_placed", "order_close_placed"))
        fills = cnt(lambda e: e.get("event") in ("fill_filled", "partial_fill"))
        partial = cnt(lambda e: e.get("event") == "partial_fill")
        return {"label": "orders / fills", "orders": orders, "fills": fills, "partial_fills": partial,
                "text": f"{orders} orders / {fills} fills" + (f" ({partial} partial)" if partial else "")}
    if m == "RISK":
        if not position:
            stop = state.get("stop") or {}
            return {"label": "OKX stop / liquidation", "text": "flat, no stop needed" if not stop else
                    f"stop {stop.get('px')} (no position)", "stop_status": "none"}
        st = position["stop"]
        lab = {"confirmed": "OKX-confirmed stop", "unconfirmed": "UNCONFIRMED stop", "pending": "stop PENDING",
               "failed": "stop FAILED", "missing": "stop MISSING"}[st["status"]]
        liq = position.get("liq_px")
        liq_txt = (f"liq {liq}" if position.get("liq_px_source") == "okx" else f"liq ~{liq} (estimated)") if liq else "liq n/a"
        return {"label": "OKX stop / liquidation", "stop_status": st["status"], "stop_px": st.get("px"),
                "liq_px": liq, "liq_px_source": position.get("liq_px_source"),
                "text": f"{lab} {st.get('px') if st.get('px') is not None else ''}".strip() + f" · {liq_txt}"}
    if m == "LOGGER":
        last = run[-1] if run else None
        return {"label": "latest recorded event", "events": len(run),
                "text": f"{last.get('module')}.{last.get('event')}" if last else "nothing recorded yet"}
    return {"label": "", "text": ""}
SAFE_SETTING_SECTIONS = ("instrument", "risk", "runtime", "logger", "executor", "models")
_SECRETISH = ("key", "secret", "passphrase", "password", "token", "sign")


SILENT_ALARM_S = 300   # Live writing nothing for this long while positions are open puts a red bar on its page


def silent_alarm(env: str, last_ms: Optional[int], open_positions: int, now: int) -> Optional[str]:
    """Warn when the Live log has been silent past the threshold while positions remain open."""
    if env != "live" or not last_ms or open_positions <= 0 or now - int(last_ms) <= SILENT_ALARM_S * 1000:
        return None
    return (f"LIVE IS SILENT since {_hm(last_ms)} while {open_positions} "
            f"{'position is' if open_positions == 1 else 'positions are'} open")


def _now_ms() -> int:
    return int(time.time() * 1000)


_TAILS: Dict[Tuple[str, int], tuple] = {}
_TAIL_LOCK = threading.Lock()


def _tail_jsonl(path: Path, max_lines: int = 20000) -> List[Dict[str, Any]]:
    """Read the bounded tail, parsing only newly appended lines when the same log grows."""
    with _TAIL_LOCK:   # status and map ask at the same moment: the second waits and gets the first one's lines
        return _read_tail(path, max_lines)


def _read_tail(path: Path, max_lines: int) -> List[Dict[str, Any]]:
    key = str(path), max_lines
    try:
        st = path.stat()
        mark = st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        kept = _TAILS.get(key)
        if kept and kept[0] == mark:
            return kept[-1]
        with path.open("rb") as fh:
            if kept and kept[0][0] == st.st_ino and 0 < st.st_size - kept[0][1] <= 8 << 20:
                old_mark, offset, anchor, complete, _ = kept
                fh.seek(old_mark[1] - len(anchor))
                if fh.read(len(anchor)) == anchor:
                    pos = offset
                    fh.seek(pos)
                    data = fh.read(st.st_size - pos)
                else:
                    kept = None
            else:
                kept = None
            if kept is None:
                pos, found, blocks = st.st_size, 0, []
                while pos > 0 and found <= max_lines:
                    step = min(1 << 20, pos)
                    pos -= step
                    fh.seek(pos)
                    blocks.append(fh.read(step))
                    found += blocks[-1].count(b"\n")
                data = b"".join(reversed(blocks))
                if pos > 0:
                    cut = data.find(b"\n") + 1
                    data = data[cut:]
                    pos += cut
                complete = []
            offset = pos + data.rfind(b"\n") + 1
            fh.seek(max(0, st.st_size - 256))
            anchor = fh.read(min(st.st_size, 256))
        lines = data.split(b"\n")
        partial = lines.pop()
        lines = lines[-max_lines:]
        slots = [None] * len(lines)

        def indexed_lines():
            nonlocal index
            for index, line in enumerate(lines):
                yield line

        index = 0
        for row in jsonl_records(indexed_lines(), path):
            slots[index] = row
        complete = (complete + slots)[-max_lines:]
        out = [row for row in (complete[-max_lines + 1:] if partial and max_lines > 1
                               else [] if partial else complete) if row is not None]
        if partial:
            out.extend(jsonl_records((partial,), path))
        _TAILS[key] = (mark, offset, anchor, complete, out)
        return out
    except OSError:
        _TAILS.pop(key, None)
        return []

_START =b'"event": "start"'      # as the logger's json.dumps writes it
_starts: Dict[str, Any] = {}      # log path -> (looked at, the start line found): searched at most once a minute


def _last_start(path: Path, limit: int = 256 << 20) -> Dict[str, Any]:
    """The newest RUNNER start line of a log whose tail no longer holds it. A desk on many markets writes the tail's
    20,000 lines in about four hours; after that the page had lost the run's mode, leverage and start time (the Live
    page then said "unknown"). Searched backwards as bytes, at most `limit` back; {} when there is none."""
    return _last_line(path, _START, lambda e: e.get("module") == "RUNNER" and e.get("event") == "start", limit, _starts)


def _last_line(path: Path, needle: bytes, ok: Callable[[Dict[str, Any]], bool], limit: int,
               memo_of: Dict[str, Any]) -> Dict[str, Any]:
    """The newest line of a log that holds `needle` and that ok accepts, searched backwards as bytes at most
    `limit` back; {} when there is none. Remembered in memo_of for a minute per log."""
    memo = memo_of.get(str(path))
    if memo and time.time() - memo[0] < 60:
        return memo[1]
    found: Dict[str, Any] = {}
    try:
        with path.open("rb") as fh:
            end = pos = fh.seek(0, 2)
            keep = b""
            while pos > 0 and end - pos < limit and not found:
                step = min(1 << 20, pos)
                pos -= step
                fh.seek(pos)
                block = fh.read(step) + keep
                keep = block[:len(needle) - 1]   # a needle cut in two by the block's edge
                at = block.rfind(needle)
                while at >= 0 and not found:
                    lo = max(0, pos + at - 65536)   # the whole line around the needle, wherever the block was cut
                    fh.seek(lo)
                    chunk = fh.read(131072)
                    a, b = chunk.rfind(b"\n", 0, pos + at - lo) + 1, chunk.find(b"\n", pos + at - lo)
                    try:
                        e = json.loads(chunk[a:b if b >= 0 else None].decode("utf-8", errors="replace"))
                    except ValueError:
                        e = {}
                    if isinstance(e, dict) and ok(e):
                        found = e
                    at = block.rfind(needle, 0, at)
    except OSError:
        pass
    memo_of[str(path)] = (time.time(), found)
    return found


def _read_json(path: Path) -> Dict[str, Any]:
    return read_json_object(path, default={})


def live_unprotected(root: Path) -> Dict[str, Any]:
    saved = _read_json(root / "state" / "live_state.json").get("unprotected")
    return saved if isinstance(saved, dict) else {}


def _strip_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_secrets(v) for k, v in obj.items() if not any(s in str(k).lower() for s in _SECRETISH)}
    if isinstance(obj, list):
        return [_strip_secrets(v) for v in obj]
    return obj


def _safe_settings(base: Path) -> Dict[str, Any]:
    try:
        from engine.core.config import load_settings
        s = load_settings(base / "settings.json", use_env=False)
    except Exception:  # noqa: BLE001
        s = _read_json(base / "settings.json") or _read_json(base / "settings.example.json")
    return _strip_secrets({k: s.get(k, {}) for k in SAFE_SETTING_SECTIONS})


def _forecasts(state_file: Path) -> Dict[str, Any]:
    """The bot's model cache (assist.ModelHub): modes, load status and TimesFM forecasts per instrument."""
    return _read_json(state_file.with_name(state_file.stem + "_forecasts.json"))


def _fc_view(entry: Optional[Dict[str, Any]], bar: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The TimesFM forecast on this candle size. entry: {candle size: forecast}, or one 15m forecast from a bot
    started before this field existed."""
    if not entry:
        return None
    fc = entry if ("close" in entry or "error" in entry) else (entry.get(bar) or next(iter(entry.values()), None))
    if not fc:
        return None
    return {**{k: fc.get(k) for k in ("close", "lo", "hi", "target_ms", "made_ms", "error")}, "bar": fc.get("bar", "15m")}


def _market_positions(state_file: Path, forecasts: Optional[Dict[str, Any]] = None, lev: float = 0,
                      mmr: float = 0.005) -> List[Dict[str, Any]]:
    """Open positions of the multi-market desk, one state file per market (state/<env>_state_markets/).
    *_pct: price move from the entry, + = in your favour. net: OKX unrealised P&L + fees and funding paid so far
    + a closing fee estimated equal to the entry fee (both negative), i.e. roughly what closing now leaves."""
    forecasts = forecasts or {}
    out = []
    d = state_file.with_name(state_file.stem + "_markets")
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        st = _read_json(p)
        rp, stop, tp = st.get("risk_position") or {}, st.get("stop") or {}, st.get("tp") or {}
        if not rp:
            continue
        entry, mark, side = _f(rp.get("entry_px")), _f(rp.get("mark_px")), rp.get("side")
        sgn = 1 if side == "long" else -1
        pct = lambda px: (px / entry - 1) * sgn if px and entry else None   # noqa: E731
        move = pct(mark)
        upl, fee = _f(rp.get("upl")), _f(rp.get("fee"))
        okx_liq, stop_px = _f(rp.get("liq_px")), _f(stop.get("px"))
        tp_px, be_px = _f(tp.get("px")) or _f(rp.get("tp_px")), _f(rp.get("be_px"))
        out.append({"inst_id": rp.get("inst_id") or p.stem, "side": side, "sz": _f(rp.get("sz")), "entry_px": entry,
                    "mark_px": mark, "best_px": _f(rp.get("best_px")), "stop_px": stop_px,
                    "stop_pct": pct(stop_px), "stop_confirmed": bool(stop.get("confirmed")),
                    "trail_active": bool(rp.get("trail_active")),
                    "be_px": be_px, "be_pct": pct(be_px), "tp_px": tp_px, "tp_pct": pct(tp_px),
                    "tp_on_okx": bool(tp.get("algo_id")),
                    "sr_px": _f(rp.get("sr_px")), "sr_used": bool(rp.get("sr_used")),
                    "liq_px": okx_liq or _est_liq(side, entry, lev, mmr), "liq_estimated": not okx_liq,
                    "upl": upl, "net": upl + 2 * fee + (_f(rp.get("funding_fee")) or 0)
                    if upl is not None and fee is not None else None, "ccy": rp.get("ccy"),
                    "opened_ms": rp.get("opened_ms"), "mark_ts_ms": rp.get("mark_ts_ms"), "move": move,
                    "exit_rule": rp.get("exit_rule"), "ct_val": _f(rp.get("ct_val")), "lever": _f(rp.get("lever")),
                    "forecast": _fc_view(forecasts.get(rp.get("inst_id") or p.stem), rp.get("atr_bar"))})
    return out


def _px(v: Any) -> str:
    return f"{float(v):.6g}" if _f(v) is not None else "?"


def _hm(ms: Any) -> str:
    return time.strftime("%H:%M", time.localtime(int(ms) / 1000)) if ms else "?"


def _model_line(e: Dict[str, Any]) -> str:
    """Recent decisions: what each model said about one entry candidate and what the desk did."""
    def part(name: str, label: str, said) -> Optional[str]:
        d = e.get(name) or {}
        if d.get("mode") in (None, "off"):
            return None
        if d.get("problem"):
            return f"{label} ({d['mode']}): not used, {d['problem']}"
        c = _f(d.get("contribution")) or 0.0
        return f"{label} {said(d)} {c:+.2f}" + ("" if d.get("applied") else " (observe only)")
    parts = [part("lightgbm", "LightGBM", lambda d: f"{_f(d.get('p')) * 100:.0f}% chance of a gain"
                  + (f" with {len(d['inputs'])} live inputs" if d.get("inputs") else "")),
             part("timesfm", "TimesFM", lambda d: f"{d.get('bar') or '15m'} {_px(d.get('close'))} [{_px(d.get('lo'))}-{_px(d.get('hi'))}] "
                                                  f"at {_hm(d.get('target_ms'))}")]
    verdict = "enter" if e.get("decision") == "enter" else "skipped"
    one = e.get("one_model") or {}   # the model over all strategies: it watches, it is never part of the score
    watching = ("" if not one else f" · One model: not used, {one['problem']}" if one.get("problem")
                else f" · One model expects {(_f(one.get('expected_bps')) or 0) / 100:+.2f}% after costs (observe only)"
                + (f", pushed most by " + ", ".join(f"{w.get('input')} {_f(w.get('bps')) or 0:+.1f}" for w in one["why"])
                   + " bps" if one.get("why") else ""))
    return (f"Models {e.get('inst_id', '')} {e.get('action', '')}: base {_f(e.get('base_score')) or 0:.2f} · "
            + " · ".join(p for p in parts if p) + f" · final {_f(e.get('final_score')) or 0:.2f} -> {verdict}" + watching)


def _f(v: Any) -> Optional[float]:
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _summary(e: Dict[str, Any]) -> str:
    """One readable line for an agent row."""
    m, ev = e.get("module"), e.get("event", "")
    if m == "FILTER":
        if ev == "rejected":
            return "Rejected: " + "; ".join(map(str, e.get("reasons") or [])) or "Rejected"
        return "Approved snapshot"
    if m == "ANALYST" and ev == "model_decision":
        return _model_line(e)
    if m == "ANALYST" and ev == "model_status":
        label = {"lightgbm": "LightGBM", "timesfm": "TimesFM", "one_model": "One model"}.get(e.get("model"), e.get("model"))
        return f"{label} ({e.get('mode')}): {e.get('status')}"
    if m == "ANALYST" and ev == "timesfm_forecast":
        return (f"TimesFM: {e.get('markets')} forecast(s); {e.get('inst_id')} {e.get('bar') or '15m'} {_px(e.get('close'))} "
                f"[{_px(e.get('lo'))}-{_px(e.get('hi'))}] at {_hm(e.get('target_ms'))}")
    if m == "ANALYST" and ev in ("signal", "no_trade"):
        sc = _f(e.get("score"))
        return f"{e.get('action', '?')} score {sc:.2f}: {e.get('reason', '')}" if sc is not None \
            else f"{e.get('action', '?')}: {e.get('reason', '')}"
    if m == "SCOUT" and ev == "snapshot":
        errs = e.get("errors") or []
        return f"Snapshot mark {e.get('mark_px')} bid {e.get('bid_px')} ask {e.get('ask_px')}" + \
            (f" errors: {'; '.join(errs)}" if errs else "")
    if m == "RISK" and ev == "money_moved":
        return f"Money moved {_f(e.get('amount')) or 0:+.2f}: excluded from the trading result"
    if m == "RISK" and ev.startswith("stop_"):
        px = e.get("new_px") or e.get("trigger_px") or e.get("required") or e.get("px")
        err = e.get("error")
        return f"{ev.replace('_', ' ')}" + (f" @ {px}" if px else "") + (f": {err}" if err else "")
    if m in ("FILTER", "ANALYST", "RISK", "EXECUTOR") and ev in ("approve", "veto"):
        return f"{ev}: {e.get('reason', '')}"
    if m == "EXECUTOR" and ev.startswith("order_"):
        return f"{ev.replace('_', ' ')} ord {e.get('ord_id') or '-'} cl {e.get('cl_ord_id') or '-'}" + \
            (f": {e.get('reason')}" if e.get("reason") else "")
    if m == "EXECUTOR" and (ev.startswith("fill") or ev == "partial_fill"):
        return f"{ev.replace('_', ' ')} {e.get('acc_fill_sz')} @ {e.get('avg_px')}"
    if m == "LOGGER" and ev == "equity":
        return f"Equity {e.get('equity'):,.2f}, net P&L {e.get('net_pnl')}" if _f(e.get("equity")) else "Equity"
    if m == "LOGGER" and ev in ("fee", "funding"):
        return f"{ev} {e.get('fee', e.get('amount'))} {e.get('ccy', '')}"
    if ev == "error":
        return f"Error: {e.get('message', '')}"
    for k in ("reason", "message", "error"):
        if e.get(k):
            return f"{ev.replace('_', ' ')}: {e[k]}"
    return ev.replace("_", " ")


def _est_liq(side: str, entry: Optional[float], lev: float, mmr: float) -> Optional[float]:
    if not entry or not lev or lev <= 1:   # without leverage there is nothing to liquidate (the paper lab's accounts without leverage)
        return None
    d = 1.0 / lev - mmr
    return float(f"{entry * (1 - d if side == 'long' else 1 + d):.6g}")   # 6 digits: also right for $0.10 coins


def env_paths(base: Path, st: Dict[str, Any], env: str) -> tuple[Path, Path]:
    """Demo and Live keep separate logs and state (logs/<env>, state/<env>_state.json). A pre-update demo
    folder (logs/decisions.jsonl, state/desk_state.json) is still read for Demo."""
    root = Path(st.get("logger", {}).get("log_dir", "logs"))
    root = root if root.is_absolute() else base / root
    log_dir = root / env
    if env == "demo" and not (log_dir / "decisions.jsonl").exists() and (root / "decisions.jsonl").exists():
        log_dir = root
    sf = Path(st.get("runtime", {}).get("state_file", "state/desk_state.json"))
    sf = sf if sf.is_absolute() else base / sf
    env_sf = sf.with_name(f"{env}_state.json")
    if env == "demo" and not env_sf.exists() and sf.exists():
        env_sf = sf
    return log_dir, env_sf


def _closed_with_rules(closed: Optional[Dict[str, Any]], rules: Any) -> Optional[Dict[str, Any]]:
    """Closed trades with the exit rule each one ran under, and the net result per rule. RISK notes the rule in the
    desk state when a position goes flat ("closed_rules"); a trade is matched on its market and on its closing time,
    or on its opening time when the bot was off at the close. Totals count fully closed bot trades only, per chosen
    rule (auto_bodem:atr_15m counts under auto_bodem)."""
    if not closed:
        return closed
    if closed.get("paper"):   # the paper lab names each row's account itself, and its scoreboard has the totals
        closed["by_rule"] = []
        return closed
    rules = [r for r in rules or [] if isinstance(r, dict)]
    totals: Dict[tuple, Dict[str, Any]] = {}
    for row in closed.get("rows") or []:
        hit = [r for r in rules if r.get("inst_id") == row.get("inst_id") and (
            abs((r.get("closed_ms") or 0) - (row.get("close_ms") or 0)) <= 120_000
            or abs((r.get("opened_ms") or 0) - (row.get("open_ms") or 0)) <= 120_000)]
        row["exit_rule"] = hit[-1].get("exit_rule") if hit else None
        net = _f(row.get("net"))
        if row["exit_rule"] and row.get("by_bot") and row.get("fully_closed", True) and net is not None:
            t = totals.setdefault((str(row["exit_rule"]).split(":")[0], row.get("ccy")), {"trades": 0, "won": 0, "net": 0.0})
            t["trades"] += 1
            t["won"] += int(net > 0)
            t["net"] = round(t["net"] + net, 8)
    closed["by_rule"] = [{"exit_rule": k[0], "ccy": k[1], **v}
                         for k, v in sorted(totals.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))]
    return closed


CLOSED_MS = re.compile(rb'"closed_ms": ?([0-9]+)')
_daily_close_cache = {}
_daily_close_lock = threading.Lock()


def _daily_closes(path: Path, midnight: int):
    """Keep only today's close time, account and settled net. Follow appends and retry an unfinished last line."""
    try:
        with _daily_close_lock, path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            stamp = (midnight, stat.st_ino)
            prev_stamp, offset, prev_size, mtime, rows = _daily_close_cache.get(path, (None, 0, 0, 0, ()))
            if prev_stamp == stamp and prev_size == stat.st_size and mtime == stat.st_mtime_ns:
                return rows
            if prev_stamp != stamp or stat.st_size <= prev_size:
                offset, rows = 0, ()
            stream.seek(offset)
            added = []
            while offset < stat.st_size:
                line = stream.readline(stat.st_size - offset)
                if not line.endswith(b"\n"):
                    break
                if (m := CLOSED_MS.search(line)) and int(m[1]) < midnight:   # weeks of older trades: not worth a parse
                    offset += len(line)
                    continue
                for trade in jsonl_records((line,), path):
                    closed = _fin(trade.get("closed_ms"))
                    if closed is not None and closed >= midnight:
                        settled = trade.get("net_after_funding")
                        net = _fin(settled if settled is not None else trade.get("net"))
                        added.append((trade.get("account"), closed, net))
                offset += len(line)
            rows += tuple(added)
            _daily_close_cache[path] = stamp, offset, stat.st_size, stat.st_mtime_ns, rows
            return rows
    except OSError:
        return None


@lru_cache(maxsize=8)
def _experiment_daily_closes(folder: Path, midnight: int, stamps: tuple):
    if not any(stamps):
        return None
    rows = []
    for trade in compass_journal.read_trades(folder):
        closed = _fin(trade.get("closed_ms"))
        if closed is not None and closed >= midnight:
            settled = trade.get("net_after_funding")
            rows.append((trade.get("account"), closed, _fin(settled if settled is not None else trade.get("net"))))
    return rows


def _set_daily_closed(board: dict, folder: Path, now: int) -> None:
    midnight = _local_midnight(now)
    as_of = min(now, int(_fin(board.get("last_ms")) or 0))
    accounts = {a["name"]: a for a in board["accounts"] if isinstance(a, dict) and isinstance(a.get("name"), str)}
    for experimental, filename in ((False, "trades.jsonl"), (True, "experiment_trades.jsonl")):
        group = {name: a for name, a in accounts.items() if bool(a.get("experiment_id")) == experimental}
        if not group:
            continue
        rows = None
        if as_of >= midnight:
            if experimental:
                db = compass_journal.DB_NAME
                stamps = tuple(_file_mark(folder / name) for name in (filename, db, db + "-wal"))
                rows = _experiment_daily_closes(folder, midnight, stamps)
            else:
                rows = _daily_closes(folder / filename, midnight)
        for account in group.values():
            known = as_of >= midnight and (rows is not None or account.get("trades") == 0)
            account["daily_net_closed"] = 0.0 if known else None
        for name, closed, net in rows or ():
            account = group.get(name)
            if account is None or closed > as_of or closed < (_fin(account.get("since_ms")) or 0):
                continue
            total = account["daily_net_closed"]
            account["daily_net_closed"] = None if total is None or net is None else total + net


def _file_mark(path: Path) -> Optional[tuple]:
    try:
        st = path.stat()
        return st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    except OSError:
        return None


@lru_cache(maxsize=12)
def _desk_file(path: Path, stamp: Optional[tuple]) -> Dict[str, Any]:
    return _read_json(path)


def _paper_lab(folder: Path, now: int) -> Optional[Dict[str, Any]]:
    """The paper lab's board (tools/paper_lab.py writes board.json every few seconds): the scoreboard of its accounts,
    every open position in the form of _market_positions, and what it learned. None when it never ran or the file
    cannot be read: this must never break the page."""
    path = folder / "board.json"
    saved = _desk_file(path, _file_mark(path))
    if not isinstance(saved.get("accounts"), list) or not isinstance(saved.get("positions"), list):
        return None
    board = _with_accounts(saved, folder, now)
    board["running"] = now - int(_f(board.get("last_ms")) or 0) < 60_000
    return board


def shown_names(root: Path, accounts: Iterable[Any], now: float) -> Dict[str, Tuple[str, str]]:
    """{an account's own name: (what the pages show for it, one small line for under it)}, in the operator's request. The own name stays the key everywhere.
    What a round's record does not say is left out."""
    out, ends = {}, {}
    for a in accounts:
        name, ident = (str(a.get("name") or ""), str(a.get("round_id") or "")) if isinstance(a, dict) else ("", "")
        if re.fullmatch(r"[a-f0-9]{32}", ident):
            home = Path(root) / "logs" / "training" / "compass" / ident
            started, ended = _read_json(home / "round.json"), _read_json(home / "completed.json").get("completed_ms")
            if type(ended) is not int:
                continue
            at, today = time.localtime(ended / 1000), time.localtime(now / 1000)
            recent = (today.tm_year - at.tm_year) * 12 + today.tm_mon - at.tm_mon <= 1 or today.tm_year == at.tm_year
            claude = "" if not started else " with Claude" if started.get("discovery") and started.get("claude") else " without Claude"   # before 455 no round could ask Claude
            missed = re.search(r'because it missed the "(.+)" requirement', name)
            exam = f" · Did not pass its exam: {missed[1]}" if missed else " · Passed its exam" if "passed its exam" in name else ""
            out[name] = f"Training {at.tm_mday} {time.strftime('%b', at)}{'' if recent else f' {at.tm_year}'}{claude}", time.strftime("%d %b %Y, %H:%M", at) + exam
            ends[name] = time.strftime("%H:%M", at)
        elif name.startswith(("breakout champion-", "all champion-")):
            out[name] = "Old champion breakout" if name.startswith("breakout") else "Old champion all strategies", ""
    twice = [shown for shown, _ in out.values()]
    return {name: (f"{shown} {ends.get(name, name)}" if twice.count(shown) > 1 else shown, small) for name, (shown, small) in out.items()}


def _with_accounts(saved: Dict[str, Any], folder: Path, now: int) -> Dict[str, Any]:
    """The board with every account's model, result, group and what is wrong with it."""
    board = {**saved, "accounts": [dict(row) if isinstance(row, dict) else row for row in saved["accounts"]]}
    _set_daily_closed(board, folder, now)
    kinds, bar = _experiment_kinds(folder), _paper_bar(folder)
    asked = _read_json(folder.parent / "training" / "retrain_requests.json").get("accounts")
    asked = asked if isinstance(asked, dict) else {}
    book = _desk_file(folder / "lab.json", _file_mark(folder / "lab.json")).get("accounts") or []   # what the board leaves out
    book = {a.get("name"): a for a in book if isinstance(a, dict)}
    idle = _read_json(folder.parent / "training" / "demo_inactivity.json").get("accounts") or {}
    faults = {e.get("account"): e.get("reason") for e in _tail_jsonl(folder / "logs" / "demo" / "decisions.jsonl")
              if e.get("event") == "paper_account_fault"} if any(row.get("model_fault") for row in board["accounts"]) else {}
    root = folder.parent.parent
    shown = shown_names(root, board["accounts"], now)
    for row in board["accounts"]:
        if isinstance(row, dict):
            row["shown"], row["shown_small"] = shown.get(row.get("name"), (row.get("name"), ""))
            got = asked.get(row.get("name"))
            row["retrain"] = got if isinstance(got, dict) else None   # no trade for 24 h, sent to Training or why not
            if row.get("experiment_id"):
                row["experiment_kind"] = kinds.get(row["experiment_id"])
            row["model_label"] = account_model_label(row)
            # only paper bar counts as proven; an unproven or exploratory account never does
            row["passed_bar"], missing = bar.get(row.get("name"), (False, None))
            row["proven"] = row["passed_bar"] and row.get("label") is None
            full = {**book.get(row.get("name"), {}), **row}
            pct, trades = closed_result(row)
            row["costs_said"] = full.get("costs_said", fill_sim.ASSUMED)
            row.update(identity=_account_identity(root, full), peak=full.get("peak"), closed_pct=pct,
                       judged=pct is not None and missing == [] and row.get("strategy") != "grid", bar_missing=missing)
            row["broken"] = _account_broken(row, faults.get(row.get("name")))
            row["attention"] = row["broken"] or _account_idle(row, trades, idle.get(row.get("name")) or {})
            row["group"] = "exit" if row.get("exit_test") else "attention" if row["attention"] else _account_group(row)
            row["live_refused"] = not_for_live(row)
    return board


def not_for_live(row: Dict[str, Any]) -> Optional[str]:
    """Explain why this account cannot be selected for Live."""
    return f"This account does not work now, so it cannot go on Live. {row['broken']}" if row["broken"] else None


def live_refusals(root: Path) -> Dict[str, Optional[str]]:
    """{account: why it may not go on Live, or None} of every account in Demo, from the same board the page shows. A board that is there but unreadable is an error."""
    folder = Path(root) / "logs" / "paper_lab"
    if not (folder / "board.json").exists():
        return {}
    saved = _desk_file(folder / "board.json", _file_mark(folder / "board.json"))
    if not isinstance(saved.get("accounts"), list):
        raise ValueError("Demo's board could not be read")
    rows = _with_accounts(saved, folder, int(time.time() * 1000))["accounts"]
    return {row["name"]: row["live_refused"] for row in rows if isinstance(row, dict)}


# A whole Compass model that Demo does not trade (not taken in yet, or its account was deleted or ended) has nobody watching it and
# nothing to show. The minute Demo takes it in it may go on Live, with a warning that it has no result yet.
NO_ROUND_ACCOUNT = "Demo has no account of this model now: it was not taken in yet, or the account was deleted or ended. Without it nothing shows that the model works, so it cannot go on Live. Look again a few minutes after Demo took it in."


def round_refusal(root: Path, why: Dict[str, Optional[str]], run: Dict[str, Any]) -> Optional[str]:
    """Why a whole Compass model may not go on Live: the same rule, for the one Demo account that trades it."""
    if run.get("kind") != "compass":
        return None
    path = Path(root) / "logs" / "paper_lab" / "experiments.json"   # first who closed: the board can be older
    events = _desk_file(path, _file_mark(path)).get("events") or []
    if next((e.get("status") for e in reversed(events) if e.get("id") == Path(run["model"]).stem), None) == "retired":
        return "Its Demo account is closed."
    return next(filter(None, (why.get(name, NO_ROUND_ACCOUNT) for name in run.get("accounts") or [None])), None)


# ---------- the paper accounts: which model, why it is there, what is wrong with it ----------
PAPER_TRADES, PAPER_DAYS = 50, 14   # tools/ledger.py ENOUGH and DAYS: fewer say nothing about an account
PAPER_RULE = (f"{PAPER_TRADES} closed trades, {PAPER_DAYS} days since the first one, trades on 7 different days, "
              "above zero without its best day")   # tools/paper_bar.py
_MODEL_NAMES = {"lgb": "LightGBM", "lightgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "lin": "Linear model",
                "ert": "ExtraTrees", "blend": "LightGBM + XGBoost blend"}


def closed_result(a: Dict[str, Any]) -> tuple:
    """(closed trades alone, in % of the start money, how many), all generations. None without a closed trade."""
    e = a.get("earlier") or {}
    trades, money, net = int(a.get("trades") or 0) + int(e.get("trades") or 0), _f(a.get("money")), _f(a.get("net_closed"))
    return (None if not trades or not money or net is None else (net + (_f(e.get("net")) or 0)) / money * 100), trades


@lru_cache(maxsize=64)
def _model_facts(path: Path, stamp: Optional[tuple]) -> Dict[str, Any]:
    """What Training wrote beside a model. It learns from the first part of its table and is tested on the rest."""
    meta = _read_json(path)
    period, split = meta.get("period") or {}, _f(meta.get("split_ms"))
    day = time.strftime("%Y-%m-%d", time.gmtime(split / 1000)) if split else None
    return {"learned": f"{period['from']} to {day}" if period.get("from") and day else None,
            "tested": period.get("to"), "trained": meta.get("trained_at")}


def _account_identity(root: Path, a: Dict[str, Any]) -> Dict[str, Any]:
    """The account's model in words, from its own state and the model's own file. What nobody recorded reads so."""
    label, version, path, facts = a["model_label"], None, None, []
    if a.get("selector_model"):
        policy = a.get("selector_policy") or {}
        name, version = f"{_MODEL_NAMES.get(a['selector_model'], a['selector_model'])} strategy selector", policy.get("model_version")
        facts = [("Selector", policy.get("candidate")), ("Mode", a.get("selector_mode")), ("Selector frozen", policy.get("frozen_ms"))]
    elif a.get("b406_bundle"):
        name, version = "LightGBM", a["b406_bundle"]
        path = root / "models" / "b406" / version / "entry.json"
    elif a.get("model"):
        path = (root / str(a.get("model_path") or f"models/{_CHAMPION_FILE}")).with_suffix(".json")
        name, version = _MODEL_NAMES.get(a.get("model_kind") or "lgb", a.get("model_kind")), a.get("model_hash")
    elif a.get("round_id"):
        name, version = "Model of a training round", a.get("model_version")
    elif label.startswith("no model") or a.get("twin_of") or a.get("three_level") == "control":
        name = "Copies Live, no model of its own" if a.get("strategy") == "mirror" else "Rules only, no model"
    else:
        name = label.split(" · ")[0]
    if ruled := name.endswith(("no model", "of its own")):
        learned = None
    else:
        got = _model_facts(path, _file_mark(path)) if path else {}
        learned = got.get("learned")
        facts = [("Version", version), ("Learned from", learned), ("Tested up to", got.get("tested")), ("Trained", got.get("trained")),
                 ("Training round", a.get("round_id")), *facts]
    if found := a.get("experiment"):
        rule = found.get("definition") or {}
        facts += [("Frozen", found.get("frozen_ms")), ("Found by", "Training's strategy search" if found.get("kind") == "b131" else found.get("why")),
                  ("Enters only when", " and ".join(f"{f[0]} is {'below' if f[1] == 'top' else 'above'} {f[2]:.4g}"   # a filter names the part it skips
                                                    for f in rule.get("filters") or []) or "no extra condition"),
                  ("Market", rule.get("situation")), ("Coins", rule.get("coins"))]
    if e := a.get("earlier"):
        facts.append(("Earlier run, not in the figures above", f"{e.get('trades')} closed trades, net ${_f(e.get('net')) or 0:,.2f}"))
    return {"name": name, "version": str(version)[:12] if version else None, "ruled": bool(ruled), "learned": learned,
            "facts": [[k, v if v not in (None, "") else "not recorded"] for k, v in (*facts, ("Account started", a.get("since_ms")))]}


def _account_group(a: Dict[str, Any]) -> str:
    if a.get("control") or a.get("strategy") == "mirror" or a.get("three_level") == "control":
        return "control"
    if a.get("selector_model") or a.get("strategy") == "selector":
        return "selector"
    if a.get("experiment_id") or a.get("twin_of") or a.get("round_id"):
        return "experiment"
    if a.get("strategies"):
        return "all"
    return "strategy" if a["identity"]["ruled"] else "model"


def _account_broken(a: Dict[str, Any], why: Optional[str]) -> Optional[str]:
    """Why this account can not trade at all, None when it can."""
    if a.get("blown"):
        return "Its money is gone."
    if fault := a.get("model_fault"):
        why = {"the model belongs to other inputs": "trained on other inputs than the bot has now"}.get(why, why)
        return f"Model not used: {why or fault}. No new trades."
    if a.get("selector_wait"):
        return f"Waiting: {a['selector_wait']}."
    return None


def _account_idle(a: Dict[str, Any], trades: int, idle: Dict[str, Any]) -> Optional[str]:
    """Why this account never traded, None when it did."""
    if trades or a.get("open"):
        return None
    why = str(idle.get("reason") or "").split(";")[0]
    return "No trade yet: " + (why or (f"it left all {a['left']:,} signals" if a.get("left") else "the reason is not recorded")) + "."


_KINDS: Dict[Path, Any] = {}   # experiments.json is ~400 KB: parse it again only when it changes


def _experiment_kinds(folder: Path) -> Dict[str, str]:
    """{experiment id: kind} from the paper lab's registry (tools/paper_experiments.py). Empty when unreadable."""
    path = folder / "experiments.json"
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return {}
    hit = _KINDS.get(path)
    if not hit or hit[0] != stamp:
        events = _read_json(path).get("events")
        hit = _KINDS[path] = (stamp, {e.get("id"): e.get("kind") for e in events if isinstance(e, dict)}
                              if isinstance(events, list) else {})
    return hit[1]


@lru_cache(maxsize=4)
def _paper_proof(root: Path, board_mark: Optional[tuple], bootstrap_mark: Optional[tuple]) -> dict:
    from tools import paper_bar
    return {x["name"]: (x["ready"], x["missing"]) for x in paper_bar.numbers(root)}


def _paper_bar(folder: Path) -> dict:
    """{account: (it passed the paper bar, what it still lacks in days and trades)} (tools/paper_bar.py). Empty when the bar
    cannot be read: then no account passed."""
    if folder.name != "paper_lab" or folder.parent.name != "logs":
        return {}
    try:
        return _paper_proof(folder.parent.parent, _file_mark(folder / "board.json"),
                            _file_mark(folder.parent / "training" / "bootstrap.json"))
    except Exception:  # noqa: BLE001  the table still shows, every account unproven
        return {}


# The file the "model fut 10x" accounts judge with (paper_lab.MODEL_RULE). Display only.
_CHAMPION_FILE = "lightgbm_all_auto_bodem.txt"
_OWN_EXIT = frozenset(("squeeze", "funding_div", "meanrev_trend", "mtf_momentum"))
# what a frozen Demo experiment trades with, by its registry kind (tools/paper_experiments.py)
_EXPERIMENT_MODEL = {
    "variant": "no model · frozen exit variant",
    "b131": "no model · strategy-search recipe",
    "selector": "strategy selector model · frozen",
    "b128": "adaptive exit model · frozen",
    "selector_b128": "strategy selector + adaptive exit models · frozen",
    "selector_b166": "strategy selector + exit-now models · frozen",
}


def account_model_label(row: Dict[str, Any]) -> str:
    """Which model judges this Demo account's signals. Words only: no build numbers."""
    if not isinstance(row, dict):
        return "no model"
    strategy, name = str(row.get("strategy") or ""), str(row.get("name") or "")
    if strategy in _OWN_EXIT:
        return "no model · own TradingView exits"
    if row.get("round_id"):
        return "Compass round model · all its strategies"
    low = name.lower()
    if "opposite signal" in low:   # an exit test, not a model, although its name ends "(unproven)"
        return "no model · exits on the first opposite signal"
    if row.get("three_level") == "model" or low.startswith("three-level model"):
        return "three-level model · strategy pick + adaptive exit + searched versions · self-adjusting · unproven"
    if row.get("three_level") == "control" or low.startswith("three-level control"):
        return "three-level control · the model's entries, fixed exit"
    if "adaptive" in low:
        return "adaptive exit · frozen policy"
    unproven =(row.get("label") == "unproven" or row.get("unproven") or row.get("challenger")
                or name.endswith("(unproven)"))
    if unproven:
        tag = str(row.get("challenger_tag") or "").strip()
        if not tag:
            rest = name[len(strategy) + 1:] if strategy and name.startswith(strategy + " ") else name
            tag = rest.split(" fut ")[0].strip()
            tag = "" if tag.startswith("fut ") else tag   # "trend_long fut 10x (unproven)" has no model
        return f"{tag or ('challenger' if row.get('challenger') else 'no model')} · unproven"
    if bundle := re.search(r"\bLightGBM ([0-9a-f]{12})[0-9a-f]*\b", name):   # a  bundle: the board names its model only here
        return f"LightGBM {bundle[1]}"
    if row.get("model") is True or " model fut " in f" {name} ":
        file = str(row.get("model_file") or _CHAMPION_FILE).replace("\\", "/").split("/")[-1]
        return f"champion LightGBM · {file}"
    if row.get("twin_of") or name.endswith(" · opposite close"):
        return "opposite-signal exit · same entries as its control"
    if row.get("experiment_id") or name.startswith("evo-"):
        return _EXPERIMENT_MODEL.get(str(row.get("experiment_kind")), "experiment · frozen policy")
    if strategy == "switch":
        return "no model · trades the allowed cells"
    if strategy == "smart":
        return "no model · learned average"
    if strategy == "mirror":
        return "no model · copies Live"
    if strategy == "grid":
        return "no model · grid lines"
    return "no model"


# ---------- the live architecture picture  ----------
# Automatic Training uses the default --rule in tools/learning_round.py.
_TRAINING_RULE = "auto_bodem"
ARCH_CACHE_S = 30     # Cache the architecture view between dashboard polls.
REGIME_PCT = 1.0      # screen label only, never a trading rule: BTC over 24 hours from +1% up bullish, to -1% bearish
ARCH_EDGES = [("market_data", "market_regime"), ("market_data", "strategy"), ("market_data", "forecast"),
              ("market_data", "prediction"), ("market_data", "online_learning"), ("market_regime", "ai_decision"),
              ("strategy", "ai_decision"), ("forecast", "ai_decision"), ("prediction", "ai_decision"),
              ("online_learning", "ai_decision"), ("risk", "ai_decision"), ("risk", "execution"),
              ("ai_decision", "execution"), ("execution", "experience"), ("experience", "learning"),
              ("learning", "ai_decision"), ("learning", "online_learning")]
_arch_memo: Dict[str, Any] = {}
_lasts: Dict[str, Any] = {}
_rows_seen: Dict[str, Dict[str, Any]] = {}   # per key: _last_line's memo
# Age limits for the latest recorded output.
FRESH_S = {"book": 600, "signal": 12 * 3600, "round": 8 * 86_400,
           "other": 16 * 86_400,   # a step that runs every other round, or weekly, may sit out one round
           # the collector writes every forced close (C21 calls 2 hours silent red); a new month of candles comes
           # once a month; the model hub keeps its forecasts every few minutes while Live runs
           "liquidations": 2 * 3600, "month": 35 * 86_400, "hub": 600,
           "day": 30 * 3600,   # built once a day with the daily checks, and in every round
           "macro": 10 * 86_400}   # FRED's day series as Live keeps them (extra_inputs.FRESH["macro"])
WILD_AT = 1.5   # from here the picture calls the market unusually wild; a warning on the screen only


def _joined(train: Path) -> str:
    """the shared store's trades with their inputs, per source, and why the others have none."""
    got = _read_json(Path(train) / "experience.json")
    trades, joined = got.get("trades") or {}, got.get("joined") or {}
    if not trades:
        return "Inputs joined: no store yet"
    parts = [f"{s} {joined.get(s, 0)} of {n} ({joined.get(s, 0) / n:.0%})" for s, n in trades.items() if n]
    why = [f"{k} {v}" for k, v in (got.get("no_row") or {}).items() if v]
    return "Inputs joined: " + ", ".join(parts) + (f"; without: {', '.join(why)}" if why else "")


def _gap(train: Path) -> str:
    """the reality gap, the two pairs with the most trades: paper against Live on the same signals."""
    got = _read_json(Path(train) / "experience.json")
    rows = got.get("reality_gap") or []
    if not rows:
        return "Reality gap: no Live trade paired with a paper trade yet"
    since = got.get("strict_since_ms")
    when = f"; stricter paper fills since {time.strftime('%d-%m %H:%M', time.localtime(since / 1000))}" if since else ""
    return "Reality gap (paper minus Live, same signals): " + "; ".join(
        f"{r['strategy']} ({r['live_exit']} vs {r['paper_account']}"
        f"{'' if r.get('match', 'same setup') == 'same setup' else ', ' + r['match']}) {r['gap_bps'] / 100:+.2f}% a trade, n {r['n']}"
        for r in rows[:2]) + when


def _line(text: str, n: Optional[float] = None, fmt: Optional[str] = None, tone: Optional[str] = None) -> Dict[str, Any]:
    """One line of a block. With n, "{n}" in text is that number, which the page lets count to its new value; text_n is the same line with the number filled in, for a reader that runs no script.
    fmt: pct (signed, %), num (signed, 2 decimals), int. tone: ok (works, pass: green), warn (waiting, stale, needs
    action: amber), bad (a real failure: red), off (switched off: grey); _toned gives a line without one its tone."""
    out = {"text": text, "n": None if n is None else round(float(n), 4), "fmt": fmt, "tone": tone}
    if n is not None:
        v = float(n)
        out["text_n"] = text.replace("{n}", f"{v:+.2f}%" if fmt == "pct" else f"{v:+.2f}" if fmt == "num"
                                     else f"{round(v):,}" if fmt == "int" else f"{v:g}")
    return out


# the Dutch words of older reports, in English where the page shows them
ENGLISH = (("UITSLAG: ", ""), ("DE KAMPIOEN BLIJFT", "the champion stays"), ("DE UITDAGER WINT", "the challenger wins"),
           ("GESTOPT: ", "stopped: "), ("TEGEN: ", "against "), ("Live zag", "Live saw"), (" signalen", " signals"),
           ("Genomen door Live", "Taken by Live"), ("Laten liggen", "Left"), ("Model verwacht", "Model expects"),
           ("Naspeelbestand", "Replay file"),
           # the Dutch the checks and the drift watch still write, as the engine map shows them (after the lines above)
           ("basis (geen modellen / observe)", "base (no model / observe)"), ("beide assist", "both assist"),
           ("te weinig om iets te bewijzen", "too few trades to judge"),
           ("te weinig signals om iets te zeggen", "too few signals to say"),
           (" nodige nagespeelde signals waarvan het model winst verwacht",
            " replayed signals needed where the model expects a gain"),
           ("de massa-regel (breakout als minstens 3 van de 4 accounts andersom staan)",
            "the crowd rule (breakout when at least 3 of the 4 accounts stand the other way)"),
           ("het model ", "the model "), ("Model expects geen winst", "Model expects no gain"),
           ("Model expects winst", "Model expects a gain"),
           (" met een richting (een per markt en minuut). Nagespeeld:", " with a direction (one per market and minute). Replayed:"),
           ("(nagespeeld)", "(replayed)"), (" van de ", " of the "), ("te weinig", "too few"))


def _english(text: str) -> str:
    for nl, en in ENGLISH:
        text = text.replace(nl, en)
    return text


def _test_lines(test: Optional[Path]) -> List[str]:
    """a champion test's opponents with its verdict against each, in English (TEGEN/UITSLAG pairs)."""
    out, who = [], None
    for x in (s.strip() for s in _head(test)):
        if x.startswith("TEGEN:"):
            who = x.split(":", 1)[1].strip()
        elif x.startswith("UITSLAG:"):
            out.append(f"against {who or '?'}: {_english(x.split(':', 1)[1].strip())}")
    return out


# a line that is off, waiting, stale or failed shows in its own colour. Most lines carry their tone;
# one without gets it here from its own words, so a new line (or one another file words, as the next round's) is
# coloured by itself. In order: the first group that has one of its words in the line wins.
TONE_WORDS = (("warn", ("no candidate", "no verdict", "did not finish")),
              ("bad", ("failed", "stopped:", "could not", "did not run")),
              ("warn", (" yet", "not built", "waiting for", "not in the log's tail", "no forecast saved",
                        "no champion model found", "due now", "none until", "unknown (")),
              ("off", (": off", " is off", "no model switched on")))


def _english_line(line: Dict[str, Any]) -> Dict[str, Any]:
    """a block line with the Dutch words of an older report in English (text and its filled-in text_n)."""
    if not isinstance(line, dict):
        return line
    out = {**line, "text": _english(str(line.get("text", "")))}
    if "text_n" in line:
        out["text_n"] = _english(str(line["text_n"]))
    return out


def _toned(line: Dict[str, Any]) -> Dict[str, Any]:
    """the line with a tone when it had none and its words say it waits, failed or is off; else as it was."""
    if line.get("tone"):
        return line
    said = str(line.get("text", "")).lower()
    tone = next((t for t, words in TONE_WORDS if any(w in said for w in words)), None)
    return {**line, "tone": tone} if tone else line


def _block(bid: str, name: str, group: str, status: str, lines: List[Dict[str, Any]], details: List[str] = (),
           construction: List[tuple] = (), last_ms: Optional[int] = None, **extra: Any) -> Dict[str, Any]:
    """group: data, decision, risk, execution or learning.
    status: works, observes or construction. construction: (task or None, what) pairs still to build."""
    return {"id": bid, "name": name, "group": group, "status": status, "lines": [_toned(_english_line(l)) for l in lines],
            "details": [_english(d) if isinstance(d, str) else d for d in details],   # no Dutch on the map
            "construction": [{"task": t, "what": w} for t, w in construction], "last_ms": last_ms, **extra}


_scan = threading.local()   # while one engine map is built, each folder is listed once (dirs: folder -> [(mtime, name)])
OLD_DATA_S = 300   # the candle zips' names are listed at most this often (16,000+ files; a new month comes monthly)
_old_memo: Dict[str, tuple] = {}


def _newest(folder: Path, pattern: str) -> Optional[Path]:
    dirs = getattr(_scan, "dirs", None)
    if dirs is not None and "/" not in pattern:
        key = str(folder)
        if key not in dirs:
            try:
                with os.scandir(folder) as it:
                    dirs[key] = [(e.stat().st_mtime, e.name) for e in it]
            except OSError:
                dirs[key] = None
        match = re.compile(fnmatch.translate(os.path.normcase(pattern))).match
        hit = max(((stamp, i, name) for i, (stamp, name) in enumerate(dirs[key] or ())
                   if match(os.path.normcase(name))), default=None)
        return Path(folder) / hit[2] if hit else None
    try:
        found = sorted(Path(folder).glob(pattern), key=lambda f: f.stat().st_mtime)
    except OSError:
        return None
    return found[-1] if found else None


def _head(path: Optional[Path], n: int = 80) -> List[str]:
    if path is None:
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return [fh.readline().rstrip("\n") for _ in range(n)]
    except OSError:
        return []


def _mtime_ms(path: Optional[Path]) -> Optional[int]:
    try:
        return int(path.stat().st_mtime * 1000) if path else None
    except OSError:
        return None


def _day(ms: Optional[int]) -> str:
    return time.strftime("%d-%m %H:%M", time.localtime(ms / 1000)) if ms else "?"


def _old_data(klines: Path) -> Dict[str, Any]:
    """Binance's downloaded 1m candles, from their file names only (<SYMBOL>-1m-YYYY-MM.zip): per coin its months.
    kept OLD_DATA_S seconds."""
    kept = _old_memo.get(str(klines))
    if kept and time.monotonic() - kept[0] < OLD_DATA_S:
        return kept[1]
    coins: Dict[str, List[str]] = {}
    try:
        for d in sorted(p for p in Path(klines).iterdir() if (p / "1m").is_dir()):
            months = sorted(f.name[-11:-4] for f in (d / "1m").glob(f"{d.name}-1m-????-??.zip"))
            if months:
                coins[d.name] = months
    except OSError:
        pass
    _old_memo[str(klines)] = (time.monotonic(), coins)
    return coins


def _last_decision(events: List[Dict[str, Any]], log: Path) -> Dict[str, Any]:
    """The newest model_decision with BTC's 4- and 24-hour move (the one model's inputs): in the log's tail, else
    searched further back (a signal reaches the analyst some 17 times a day)."""
    has = lambda e: e.get("event") == "model_decision" and _f(((e.get("one_model") or {}).get("inputs") or {}).get("btc_24h_pct")) is not None  # noqa: E731
    return (next((e for e in reversed(events) if has(e)), None)
            or _last_line(log, b'"btc_24h_pct"', has, 64 << 20, _lasts))


def _last_row(events: List[Dict[str, Any]], log: Path, key: Optional[str] = None) -> Dict[str, Any]:
    """The newest signal_row  in the log's tail, else searched further back; with key, the newest that knew it
    (btc_wild, or buy_5 among its inputs)."""
    def has(e: Dict[str, Any]) -> bool:
        v = e.get(key) if key else 0
        return e.get("event") == "signal_row" and _f((e.get("inputs") or {}).get(key) if v is None else v) is not None
    return (next((e for e in reversed(events) if has(e)), None)
            or _last_line(log, f'"{key or "signal_row"}"'.encode(), has, 64 << 20, _rows_seen.setdefault(key or "", {})))


def _signal_gap_lines(rows: List[Dict[str, Any]], log: Path, now: int) -> List[Dict[str, Any]]:
    from assist import WATCHED_SIGNAL_INPUTS, missing_signal_inputs
    from tools.daily_freshness import etf_schedule

    labels = {"tfm_15m_bps": "TimesFM forecast", "tfm_15m_width_bps": "TimesFM range",
              "etf_btc_flow_musd": "BTC ETF flow", "etf_eth_flow_musd": "ETH ETF flow"}

    def missing(row):
        if row.get("event") != "signal_row" or type(row.get("ts_ms")) is not int or row["ts_ms"] > now:
            return []
        recorded = row.get("missing_inputs")
        if isinstance(recorded, list):
            return [name for name in labels if name in recorded]
        inputs = row.get("inputs")
        return (missing_signal_inputs(inputs) if isinstance(inputs, dict)
                and all(name in inputs for name in WATCHED_SIGNAL_INPUTS) else [])

    latest = next((row for row in reversed(rows) if missing(row)), None)
    if latest is None:
        latest = _last_line(log, b'"missing_inputs"', missing, 64 << 20, _rows_seen.setdefault("missing_inputs", {}))
    if not latest or not missing(latest):
        return []
    stamp = latest["ts_ms"]
    phase = etf_schedule(stamp)[0]
    open_now = etf_schedule(now)[0] != "closed"
    parts, warn = [], False
    for name in missing(latest):
        is_etf = name.startswith("etf_")
        notes = {"closed": "closed, as expected", "waiting": "awaiting scheduled publication"}
        note = notes.get(phase, "missing") if is_etf else "missing"
        parts.append(f"{labels[name]} {note}")
        warn |= note == "missing" and (open_now or not is_etf)
    return [_line(f"Last signal input gap: {', '.join(parts)} for {latest.get('inst_id') or 'a market'} at {_day(stamp)}",
                  tone="warn" if warn and now - stamp <= 86_400_000 else None)]


def _span(ms: float) -> str:
    s = max(0, ms) / 1000
    return f"{max(1, s // 60):.0f} min" if s < 5400 else f"{s / 3600:.0f} h" if s < 172_800 else f"{s / 86_400:.0f} days"


def _stream_line(ev: List[Dict[str, Any]]) -> Dict[str, Any]:
    """use of Live's public stream, with sequence checks for order books."""
    sc = next((e for e in reversed(ev) if e.get("event") == "scan_complete" and isinstance(e.get("from_stream"), dict)), None)
    if sc is None:
        return _line("OKX stream: waiting for scan data", tone="warn")
    f, n = sc["from_stream"], int(sc.get("scanned") or 0)
    return _line(f"OKX stream: last scan {f.get('candles', 0)} of {2 * n} candle series and {f.get('books', 0)} of "
                 f"{n} order books from the stream. Order books are checked by sequence. Tickers "
                 f"{'from stream' if f.get('tickers') else 'requested'}, mark prices "
                 f"{'from stream' if f.get('marks') else 'requested'}", tone="ok" if f.get("candles") or f.get("books") else "warn")


def _part(what: str, code: Path, last_ms: Optional[int], fresh_s: float, now: int) -> Dict[str, Any]:
    """a built part, judged by its own files. Green: its output is fresher than fresh_s; amber: no output yet;
    red: its output is older. Without its code file: not built."""
    if not Path(code).exists():
        return _line(f"{what}: not built ({Path(code).name} is missing)")
    if not last_ms:
        return _line(f"{what}: built, waiting for its first data", tone="warn")
    if now - last_ms <= fresh_s * 1000:
        return _line(f"{what}: works, last {_span(now - last_ms)} ago", tone="ok")
    return _line(f"{what}: built, but silent for {_span(now - last_ms)} (expected within {_span(fresh_s * 1000)})", tone="bad")


# every tool an engine runs has its line: (label, the folder and pattern of the file that shows it ran, how fresh).
# A new or changed engine, tool or data source gets its line here in the same commit.
# The guard is in tests/dashboard/test_dashboard_up_to_date.py.
TOOLS = {
    "engine/learning/compass_round.py": ("Compass round: frozen inputs, replay, tuning of every enabled strategy, one LightGBM "
                                         "policy, untouched evaluation and one Demo paper account per completed round "
                                         "(round_accounts.py, round_decision.py, round_booster.py)",
                                         "logs/training/compass", "*/completed.json", "round"),
    "tools/collect_liquidations.py": ("Liquidations collector (OKX and Binance)", "data/liquidations", "*.csv", "liquidations"),
    "tools/download_binance.py": ("Downloads for training: candles, funding, open interest, macro (read by extra_inputs.py); "
                                  "every coin Live scans that Binance trades, each from its listing month. "
                                  "preserves the first fetch of each stablecoin and Bybit day. "
                                  "the newest round's coins get their daily open interest files of yesterday, between rounds. every USDT perpetual in Binance's "
                                  "archive, also delisted and never watched ones (1m/4h/1d and funding), after a size estimate, "
                                  "only while 5 GB stays free on C:; at most 30 minutes of the archive per "
                                  "round, the rest in later rounds, never a stopped round. "
                                  "training_coins is the one coin list Training tests and Demo trades. "
                                  "at most 2 files per download worker wait in its queue, none starts after the cap, "
                                  "and each file left counts as already here or waiting for the next run; a file is whole and "
                                  "named before the cap or waits for the next run, and the archive's list stops at the cap",
                                  "data/klines", "*/1m/*.zip", "month"),
    "dashboard/training_findings.py": ("Training evidence", "logs/training", "round_measurements.json", "round"),
    "dashboard/training_replay_findings.py": ("Replay evidence", "logs/training", "replay_store.json", "round"),
    "dashboard/b406_api.py": ("Verified LightGBM bundle status", "models/b406", "active.json", "round"),
    "engine/market/input_registry.py": ("Point-in-time input registry", "logs/paper_lab", "b406_inputs.json", "hub"),
    "engine/learning/learned_loop.py": ("Attribution and feedback", "logs/training", "own_feedback.json", "round"),
    "engine/learning/exit_choice.py": ("LightGBM entry-time exit choice", "models/b406", "*/exit_choice.txt", "round"),
    "engine/learning/exit_timing.py": ("LightGBM close or hold", "models/b406", "*/exit_timing.txt", "round"),
    "assist.py": ("Live model hub: LightGBM and TimesFM, including the 15m forecast for Live and Demo signal rows. "
                  "logs missing TimesFM and ETF values at each signal. "
                  "retires the two CryptoQuant inputs and keeps legacy model scoring with missing values.",
                  "state", "live_state_forecasts.json", "hub"),
    "tools/add_timesfm.py": ("TimesFM forecasts for the replay table", "logs/training", "trades_*_tfm.csv.gz", "round"),
    "tools/train_all_strategies.py": ("One model trainer; also the Coinbase premium, the order book within 0.2%, "
                                      "stablecoin supply and Bybit's long share as inputs; US 2- and 10-year yields, Fed funds and the "
                                      "10y-2y gap; every step reads the trades table from its Parquet copy when "
                                      "there is one (made once a round), else the csv.gz. "
                                      "automatic refits use complete decision-time trade flow and TimesFM. "
                                      "drops CryptoQuant from new fits. Champion comparisons and attribution still "
                                      "score legacy models with missing values in the retired slots. "
                                      "reads the Parquet copy in batches, one input column at a time, into one "
                                      "matrix: the same arrays with far less memory.", "models",
                                      "**/lightgbm_all_*.txt", "round"),
    "tools/boosters.py": ("XGBoost and CatBoost challengers, ExtraTrees and a linear baseline too; the one "
                          "model with newer trades weighing more (half-life 180 days); Training compares fixed "
                          "Live and Demo trade weights on unseen data after costs, counting each pair in the evidence "
                          "ledger; lgbr also learns Live's and Demo's taken and skipped signals (simulated labels of the "
                          "same exit, actual fills kept apart) and sits the champion test on the days after; "
                          "one that wins its champion "
                          "test also sits the final exam; Demo runs each one as unproven paper accounts, and one "
                          "it cannot load sits out with its reason on this page", "models/challengers", "*.json", "round"),
    "tools/blend.py": ("blend: the LightGBM champion, XGBoost, and the average of their scores, judged on the "
                       "same unseen trades after costs. A Training report. It never replaces the champion and "
                       "never reaches Live by itself. Demo runs the same average as an unproven paper twin of the model "
                       "accounts", "logs/training", "blend_*.txt", "round"),
    "tools/drift_watch.py": ("Drift watch (C18)", "logs/training", "drift_*.txt", "round"),
    "tools/live_mirror.py": ("Live mirror: Demo's \"live mirror\" account repeats Live's own entries and exits on paper "
                             "(strict fills, Live's funding), Live against paper per trade", "logs/paper_lab", "mirror.json",
                             "signal"),
    "tools/live_shadow.py": ("Live shadow: once a minute after Live decided, what each frozen Demo version would decide on "
                             "Live's markets with Live's own candles and inputs (the lab's own decision code), next to what "
                             "Live did; no orders", "logs/live", "shadow_decisions.jsonl", "signal"),
    "tools/live_routing.py": ("Live routing: a Demo version qualifies is admitted to Live with its equity; each "
                              "minute its own decisions trade through Live's filter, risk limits, sizing and exchange "
                              "stop with its frozen exit; removed at -5% of that equity or a failed exam. only "
                              "breakout versions, only while the lab's score cut is the one frozen into them. one frozen "
                              "under 0.60 waits for a positive result in Demo (its own account above zero after costs)",
                              "state", "live_admissions.json", "other"),
    "tools/b240_follow.py": ("Live follows the single best qualified normal Demo account, else the best "
                             "past earner (its strategy, filters and exit, through Live's own orders and exchange "
                             "stops), switching only while flat; a divergence from Demo ends a follow; none: your "
                             "Start configuration", "state", "live_state.json", "other"),
    "tools/live_copy.py": ("Live copies one Demo account as it is: only after the operator confirms the account and "
                           "starts Live. Live trades that account's own signals, filters, entry, exit and leverage "
                           "by Demo's own code on Live's data and the coins Demo trades; Live's size, max positions and exchange stops "
                           "stay; spot, 1x, grid, CMOM, smart, switch, the four, adaptive and frozen exits are "
                           "refused with the reason", "logs/live", "b240_follow.jsonl", "signal"),
    "tools/missed_signals.py": ("Missed signals replayed (C17)", "logs/training", "gemist_live_*.txt", "round"),
    "tools/signal_trace.py": ("signal trace (C25): each Live and Demo opportunity of the last 2 days from signal, score, risk and order to fill and exit; missing signals, scanner rejections, valid skips, non-fills and missing evidence apart. traces exact order outcomes and records gaps in frozen decision coverage", "logs/training", "signal_trace_*.txt", "day"),
    "tools/learning_round.py": ("Learning round; also replays the running month's whole UTC days (a missing day "
                                "and the days after it wait); replays only today's 50 "
                                "most traded coins (last whole month's quote volume), survivors only; the full "
                                "replay's unit count covers exactly the coins it replays", "logs/training",
                                "leerronde*.txt", "round"),   # a stopped round's report too
    "tools/replay_store.py": ("replay store: each coin's trades kept per strategy and month under a key of what "
                              "makes them; a round replays only the new month, the one before it and what changed, a "
                              "full replay runs monthly or after replay code changes, and a parity sample against the "
                              "old replay falls back to it "
                              "when they differ. rechecks desktop unit keys before publishing and preserves "
                              "current cache entries. includes funding and open interest in the shared replay "
                              "and outcome inputs and invalidates tables after feature backfills",
                              "logs/training", "replay_store.json", "round"),
    "tools/rule_test.py": ("Replay of every strategy (rule test); each trade pays its coin's own funding of its hours "
                           "(B82; the flat rate only where no funding file covers it); US spot ETF flows of BTC and "
                           "ETH, and Coin Metrics exchange flows and active addresses, as candidate columns (the "
                           "analyst's downloads, refreshed daily by B117); gates stablecoin and Bybit backfills by first fetch "
                           "when it joins replay inputs. Whale Alert flows to exchanges. "
                           "the inputs and simulated costs are joined to the "
                           "trades in a step of their own; one pass over the candles for all strategies, the "
                           "breakout evaluation skipped where a pre-filter (Numba when installed) is sure of no signal; "
                           "each coin only between Binance's listing and delisting date, and the report counts "
                           "per month the coins in the replay beside the perpetuals Binance had then; CoinPaprika "
                           "BTC dominance (btc_dom_pct) as a research column only; four research columns of M2 "
                           "money supply growth (US, euro area, Japan, and the three in US$), each from its release, "
                           "never a model input. removes the two CryptoQuant exchange-flow columns. a trade "
                           "still open when its coin is delisted settles at the last real price (exit reason delisted). "
                           "a coin whose replay raises gets the same two fresh tries as a crashed worker, and the "
                           "round names the reason a coin was left out. Training replays at Live's score cut (0.30 after costs, was 0.60); every judgement shows the 0.30-0.60 band, the 0.60+ band and both, with counts. "
                           "only as many coins side by side as the free commit memory holds, and a retried coin "
                           "keeps the years it already replayed; every worker start and retry, the first one too, "
                           "waits for its own fresh memory reading (5.5 GB free: 4 GB kept, 1.5 GB a worker; none on an "
                           "unread one), more start when memory frees, and a replay that gets no room for 15 minutes is "
                           "deferred to the next try, nothing discarded",
                           "logs/training", "trades_*.csv.gz.key", "round"),   # whole only
    "tools/champion_test.py": ("Champion test", "logs/training", "toets_*.txt", "round"),
    "tools/bootstrap.py": ("chance test; ratio of gains to losses, longest losing streak and worst 5% of trades per "
                           "strategy, model test and paper account; each strategy's weak spot (proposals.md)",
                           "logs/training", "bootstrap.json", "round"),
    "tools/adaptation.py": ("adaptation test", "logs/training", "adaptation.json", "round"),
    "tools/random_entry.py": ("accel against 20 sets of random entries (BTC, ETH, the newest year); weekly",
                              "logs/training", "random_entry.json", "other"),
    "tools/evidence.py": ("the rejection engine: frozen exam rules and one append-only ledger, with results by "
                          "market regime where recorded; each test is against zero "
                          "with its 7-day range, its look count and one many-tests correction: credible positive, "
                          "credible negative or inconclusive, including comparisons with empty arms or no observed difference; "
                          "an underpowered final exam leaves the block available; the published strategies (B248, B249): "
                          "one look per whole quarter, proven only on weeks that arrived as they happened. records frozen and observed controls separately when a legacy unpinned exam is blocked or times out; pins today's rules late to a legacy freeze only when no exam trace since its freeze proves the block unread, else rejects it; "
                          "every champion-test winner sits the final exam: a second winner is frozen into a queue (first frozen, first "
                          "examined; past the timeout after its own freeze it leaves with a reason), and each sitting faces q < 0.05 / m, "
                          "m = sittings so far + 1",
                          "logs/training", "experiments.jsonl", "round"),
    "tools/demo_feedback.py": ("Demo's closed trades beside Training's replay of the same strategy and exit, on the "
                               "same period and coins: both means, the gap, matched trades and their gap; a large gap is "
                               "flagged as a parity bug to investigate; a report only. each account also on Live's "
                               "coins alone. closed trades per 7-day block, Training beside them on the same days; "
                               "Cow accounts against their replay twin", "logs/training", "demo_feedback.json",
                               "round"),
    "tools/executable.py": ("Live's executable view of the replay: Live's max positions, one per coin, the best score "
                            "first, in time order, and an overlap weight per label, beside the raw view; a report only",
                            "logs/training", "executable.json", "round"),
    "tools/input_months.py": ("monthly score per model input, on the newest table", "logs/training",
                              "input_months.json", "round"),
    "tools/desk_db.py": ("one database (data/desk.db, SQLite, WAL): trades of Live and paper, signal rows, the "
                         "experience store, round results, ledger and model register, written beside the old files "
                         "and checked by row ID every day. catches up missing rows and keeps history", "data", "desk.db", "day"),
    "tools/news.py": ("news per hour (GDELT, the analyst's stream): crypto and economy counts and tone; rule-test "
                      "columns only; shows the backfill checkpoint or finished coverage. records its status daily.",
                      "data/news", "_work/files.jsonl", "day"),
    "tools/refresh_daily.py": ("daily refresh of the US spot ETF flows (Farside) and Coin Metrics' on-chain day "
                               "file, public, no key; the BTC and ETH flows and BTC's active addresses are model inputs, "
                               "read by Live and Demo; each Farside file now comes from its own page, an ETF day "
                               "Farside has not filled in on an open market day counts as unknown (not 0) in training and "
                               "Live (a market holiday stays 0); CoinPaprika BTC dominance once a day, one new row appended to "
                               "data/macro/BTC_DOMINANCE.csv (never rewritten), research column only; M2 money supply "
                               "in data/m2, with US vintages from the Federal Reserve Board H.6 Table 1, euro-area data from the ECB, "
                               "Japan from the Bank of Japan, and ECB month-average exchange rates. Euro-area and Japanese "
                               "revisions count from their recorded first-seen time. "
                               "refreshes stablecoin supply and existing Bybit ratio archives, stamping each new day when first fetched. "
                               "It also records the Whale Alert export and news checkpoint status. "
                               "The last run comes from the refresh receipt. ETF and US macro deadlines use daily_freshness.py. "
                               "removes CryptoQuant from collection and from Live, Demo and Training inputs.",
                               "state", "refresh_daily.json", "day"),
    "tools/collect_options.py": ("options (Deribit, public): BTC and ETH put/call, ATM IV and skew of the next "
                                 "expiry, one snapshot an hour from 28-11-2026 on (no free history); rule-test columns "
                                 "only", "data/options", "*_hourly.csv", "day"),
    "tools/coinalyze.py": ("Coinalyze: open interest, funding and liquidations over Binance, Bybit and OKX (USDT "
                           "perpetuals): daily since 2020, 1 h and 5 min collected once a day (20 calls a minute at "
                           "most); rule-test columns only", "data/coinalyze", "*_daily.csv", "day"),
    "tools/loss_review.py": ("loss review: why the replay's losers lost, per strategy and situation; market context; "
                             "the engine's own ideas and why the model picked its losers, each tested next round on unseen "
                             "trades (never switched on by itself)", "logs/training", "loss_review.json", "round"),
    "tools/loss_tests.py": ("one change at a time from a loss: each losing group (strategy x situation) linked to "
                            "its losing decisions; one other exit, or a skip, tested alone against today's exit on "
                            "unseen decisions in the shared open outcome window, after simulated costs; every "
                            "test a look in the one ledger: proven, rejected or insufficient; repeat runs reuse their looks. "
                            "also tests entry on matured selector margin skips in the selector report", "logs/training",
                            "loss_tests.json", "round"),
    "tools/evolve.py": ("strategy search: candidates evolve from today's strategies with filters, situation, coin "
                        "group and exit; judged on both halves, then on trades they have not seen; admits eligible "
                        "new discoveries through the paper experiment registry", "logs/training", "evolve.json", "round"),
    "tools/paper_experiments.py": ("exploratory paper accounts: frozen policy admission, at most 12 active and 2 new "
                                   "per UTC day; ordinary accounts below 90% of start are closed and archived, "
                                   "and controls are flagged. reports trade counts, cost coverage and net results for "
                                   "paired Demo accounts", "logs/paper_lab", "experiments.json", "other"),
    "tools/switch.py": ("situation switch: per market situation and coin group the strategy and exit that earned "
                        "after costs on the learn months and the newest month, or stay out; Demo's switch paper "
                        "account trades only that (Live does not use it)", "logs/training", "switch.json", "round"),
    "tools/cow_estimate.py": ("Cow Milker exit beside today's: an estimate every round (too rosy) and the full replay "
                              "of every strategy every other round, total net per strategy. a tight-loss "
                              "variant (first stop max 0.5%, lock at +0.5% past costs, keeps 2/3) as a Live choice "
                              "and the Demo account cow milker tight loss", "logs/training",
                              "cow_milker.json", "round"),
    "tools/outcomes.py": ("outcome table: every signal of every strategy with the trade each exit variant makes of it "
                          "(today's exits, the Cow Milker grid and wider ATR stops and later ATR break-evens; cow_milker over all history, the other 39 on the newest 6 open months), net after fixed and simulated costs, MFE, MAE, hold, "
                          "exit reason; only new coin-months replayed; writes the Cow table in place of the Cow replay; between rounds "
                          "the running month's matured outcomes and their decision inputs (cutoff 14 days before the data end); "
                          "verifies gzip before publishing new units and logs unreadable units as cache misses",
                          "logs/training", "outcomes.json", "round"),
    "tools/worker_farm/controller.py": ("Training worker queue, stage receipts and local fallback; adds desktop CatBoost, "
                                       "XGBoost, forest, Optuna and challenger walk-forward fits. every part, local or remote, "
                                       "names its PC, round or job, attempt, time and seconds, and each PC its release and idle reason. "
                                       "busy desktops still count toward the Worker_local Training ceiling when their availability heartbeat is late. "
                                       "POOL_LEAD is tried first when eligible, then Worker_peer, with fallback reasons recorded. "
                                       "logs every attempt (PC, work, start, end, inputs, outcome, accepted) in work_attempts.sqlite3 and reads legacy JSONL history. "
                                       "a desk takes only as many jobs as its RAM above the 4 GB floor allows, one replay year "
                                       "per job, and a stopped desktop job reports why. beside the Worker_local's replay a busy "
                                       "or full desktop is asked again every 5 s, so it takes work whenever it frees up. "
                                       "a desk keeps 2 GB free and counts 1 GB per job (up to one job per core); "
                                       "Worker_local Training may use 95% at idle priority, slowed only when free RAM is under 4 GB; "
                                       "a desktop replay job may run 60 min (was 20). "
                                       "a desk's own running jobs' RAM counts as its room; a beating lease is renewed "
                                       "(up to 4x its length), a silent one ends at 90 s; desk jobs may finish inside the "
                                       "whole budget; a failed desk job goes once to the other desk, then the Worker_local; no 30% "
                                       "Worker_local cap; POOL_LEAD 95% in use; each PC's CPU share, jobs and idle reason for warnings. "
                                       "sizes replay coin-years before dispatch, fills POOL_LEAD then Worker_peer then the Worker_local from one queue, "
                                       "and proves each lease's inputs, using the verified mirror when available. Ready slots depend on threads and free RAM. "
                                       "Adaptive Random Forest stays on the Worker_local with its final-exam rows. "
                                       "Replay input sealing reports its elapsed time and gives an update after a minute. "
                                       "The round log shows accepted jobs, speed and time preparing, computing and waiting by stage and PC. "
                                       "POOL_LEAD coordinates approved devices through an HTTPS pool and accepts one result per unit. "
                                       "an opt-in schema 2 profile names its coordinator (role and host) and workers, so POOL_LEAD "
                                       "can coordinate with the Worker_local as a remote worker; the legacy profile runs on the Worker_local only; "
                                       "one validated membership (local spool and release, distinct hosts) serves dispatch, pruning, "
                                       "input generations and this page; an off, missing or refused profile says why. Workers the "
                                       "profile routes through POOL_LEAD's Prefect (pool ComputeCluster) get one runner session per "
                                       "wake.",
                                       "logs/training",
                                       "worker_farm.json", "round"),
    "workers/update.py": ("After an install, between rounds: builds the matching worker release from the installed files, "
                          "checks and activates it, and gives the PCs up to 10 minutes before the next round. A failed "
                          "update leaves the old release in use.", "state", "worker_update.json", "after an install"),
    "workers/second_check.py": ("Per round and PC, the POOL_LEAD calculates the first part and 1 in 33 later ones again. A "
                                "different result: no more work for that PC in the round, and its parts are made again.",
                                "state", "worker_second_check.json", "round"),
    "tools/entry_search.py": ("Training entry search compares one parameter change against the same strategy with "
                              "unchanged entries, using the same markets and after-cost accounting. shares the two-pair budget. "
                              "records the loss evidence, evaluator verdict and frozen recipes for loss-derived proposals. "
                              "records same-minute ambiguity and saves the other verdicts. "
                              "runs each desktop entry-search task in private staging to keep its shared inputs intact. "
                              "takes its recipes from the declared research batch. "
                              "screens the newest whole months (up to 3) that span the gate's 8 weekly blocks.",
                              "logs/training", "entry_search.json", "other"),
    "tools/research_batches.py": ("declares each entry-research batch before it starts (families, parameters, coins, "
                                  "dates, costs, benchmark, code), lists every recipe once, and breeds the next generation "
                                  "from the best screened parents; counts pending, running, completed and failed",
                                  "logs/training/entry_search", "batches.json", "other"),
    "tools/research_report.py": ("research and Training accountability: batches, accepted work per PC, one candidate "
                                 "from generation to disposition, and the actual Live UTC days kept apart",
                                 "logs/training", "research_report.json", "other"),
    "tools/b275_strategies.py": ("four Demo and replay strategies: squeeze, funding and open-interest fade, "
                                 "mean reversion with the 4-hour trend, and daily trend plus a 1-hour momentum cross. "
                                 "those four use their own stop, target and hour exit in the replay and on their "
                                 "Demo accounts. Same signal in the replay and on the Demo paper accounts. Not a Live choice",
                                 "logs/paper_lab", "board.json", "other"),
    "dashboard/b407_deployment.py": ("publishes the separate champion and candidate Demo account sets, "
                                      "their strategy lists, and the exam and paper results",
                                      "logs/paper_lab", "board.json", "other"),
    "engine/strategies/model_entries.py": ("shared LightGBM entries for channel breakout, weekly CMOM membership, "
                                           "snapback and bounce, and twenty researched entries that start switched off, using only "
                                           "minutes and hours closed at the decision",
                                           "logs/training", "replay_store.json", "other"),
    "engine/strategies/new_rules.py": ("the rules of twenty strategies on whole hours, days and weeks, each with its own stop, exit and "
                                       "settings, the same ones in the replay, Demo and Live",
                                       "logs/training", "fit-history.json", "other"),
    "engine/market/new_inputs.py": ("the hours, funding, open interest, premium and Coinbase prices those rules read, from the saved "
                                    "files, and in Demo and Live also from Binance's public service",
                                    "logs/training", "fit-history.json", "other"),
    "engine/strategies/researched_rules.py": ("The rules of the researched entries 03 and 06 to 20 as pure functions of closed "
                                              "bars, the same ones in the replay, Demo and Live",
                                              "logs/training", "replay_store.json", "other"),
    "tools/market_hypotheses.py": ("original closed-bar market entries and controls based on public TradingView hypotheses",
                                    "logs/training", "entry_search.json", "other"),
    "tools/channel_breakout.py": ("published TradingView Channel Breakout (5 x 4h, stop and reverse) and its ATR "
                                  "adaptation against donchian and breakout, after costs; replay only",
                                  "logs/training/research", "b248_tv_channel_breakout_len5_4h_sar.json", "other"),
    "tools/paper_recipes.py": ("validates frozen recipe definitions and reconstructs their closed-bar Demo entries. "
                                "freezes the old and new recipes for a shared future Demo period.",
                                "logs/paper_lab", "experiments.json", "other"),
    "tools/training_events.py": ("Training reviews closed trade evidence and changes in performance or market regime. "
                                 "retains hashed close identities for loss cohort membership. "
                                 "links new Demo closes to their causal signal and decision time.",
                                  "logs/training", "training_events.json", "other"),
    "tools/scheduler.py": ("scheduler polls, next eligible work, owner requests, and completed job receipts; "
                           "refreshes the desktops' market archive daily and decision features every five minutes "
                           "in a background process. "
                           "pins research choices by code and evidence inputs. "
                           "records why no new test starts. "
                           "starts the event reports beside a running round on their own lock "
                           "and closes records whose worker is gone. "
                           "runs the published strategies' research jobs and their ledger looks once a day "
                           "(research_daily, never during a round). "
                           "a finished job brings the next look forward; the poll says what it waits on and since when.",
                           "state", "learning_poll.json", "other"),
    "tools/training_input_coverage.py": ("collected market inputs, fitted feature coverage and closed actual losses. "
                                         "reads the feature record next to the pinned model. "
                                         "removes retired CryptoQuant coverage. uses only ablation coverage for the pinned table "
                                         "and reports US daily feeds against their market calendars.",
                                         "logs/training", "training_input_coverage.json", "other"),
    "tools/refit_policy.py": ("records recent Live signal coverage and the daily inputs that cleared after-cost evidence. "
                              "removes CryptoQuant from refit eligibility.",
                              "logs/training", "one_model_refit_plan_*.json", "round"),
    "tools/retrain_requests.py": ("a Demo account without a trade for 24 h goes back to Training: the strategy search "
                                  "re-searches its entry and exit; a proven version joins Demo next to the old one",
                                  "logs/training", "retrain_requests.json", "other"),
    "tools/demo_inactivity.py": ("Demo reviews each account version after more than 24 eligible hours without a fill",
                                  "logs/training", "demo_inactivity.json", "other"),
    "tools/strategy_selector.py": ("Training selector: scores entry and exit pairs after costs, compares with "
                                   "fixed strategies, the champion and no trade, and uses a frozen policy after "
                                   "independent positive evidence; every frozen candidate (selector, selector x "
                                   "exit variants, hold or close policies, and bounded variants) runs each round as exploratory "
                                   "research after its freeze. Candidates that pass the historical technical check "
                                   "go to demo_candidates.json for experimental paper trading. selector minus "
                                   "champion on the same unseen opportunities after costs, with who takes or skips "
                                   "what by market regime and month, and too few trades marked insufficient. counts "
                                   "opportunities, entries and skip reasons per window and reports missed-winner tests",
                                   "logs/training", "strategy_selector.json", "round"),
    "tools/policy_runtime.py": ("shared inference of a frozen Training candidate for the paper lab: every "
                                "artifact checked by its byte hash, then the entry, exit and leave/hold "
                                "decisions as Training makes them", "logs/training", "demo_candidates.json", "round"),
    "tools/demo_equity.py": ("prospective net marked Demo equity by frozen version", "logs/paper_lab/equity",
                             "*.jsonl", "other"),
    "tools/demo_log.py": ("Demo's own records kept small: whole past days of its log compressed and checked, its database "
                          "keeps 7 days and every close; once a day", "logs", "demo_log.log", "day"),
    "tools/cleanup.py": ("Disk clean-up: once a day and after a round it removes old tables and round files, build folders "
                         "nobody uses, finished git worktrees and old backups", "logs", "cleanup.jsonl", "day"),
    "tools/three_level.py": ("three-level model account in Demo: Training's newest frozen strategy pick + adaptive "
                             "exit + searched versions, beside a control with its entries and a fixed exit; between "
                             "rounds its margin and exit adjust from its own closed trades, each step logged on the "
                             "account. Never Live", "logs/paper_lab", "board.json", "other"),
    "tools/live_admissions.py": ("recorded version admissions based on Demo equity, validation and exact parity",
                                 "state", "live_admissions.json", "other"),
    "tools/version_trace.py": ("per-version trace: freeze, offer to Demo, admission checks and the first "
                               "ENTER or SKIP (one decision per opportunity, stale after one candle), or the "
                               "exact blocking check", "logs/paper_lab", "version_trace.json", "signal"),
    "tools/live_eligibility.py": ("report-only check of every Demo version: qualified, not qualified or "
                                  "insufficient, with every evidence gap; it never admits into Live. a version "
                                  "frozen under 0.60 says it waits for a positive result in Demo",
                                  "logs/paper_lab", "live_eligibility.json", "other"),
    "tools/demo_accounts.py": ("Demo = Live for the normal Demo accounts: each one Live can run is bound by its whole "
                               "config (a changed config is a new version) with an equity history anchored there; Demo "
                               "decides with the one shared decision code Live will run for the account it follows; the "
                               "check judges it like a frozen version; part 2: Live follows the best one "
                               "(tools/b240_follow.py)",
                               "logs/paper_lab", "account_bindings.json", "other"),
    "tools/b240_eligibility.py": ("phase 1's own Live check of the versions and normal accounts (with its gates, "
                                  "tools/b240_gates.py), in logs/paper_lab/b240: a gap starts a new evidence window; it never "
                                  "writes the report the Live router reads",
                                  "logs/paper_lab/b240", "live_eligibility.json", "other"),
    "tools/live_gates.py": ("Gate receipts per Demo version: its own Demo account above 5% net "
                            "with the worst drop under 5%, no waiting time, an exam for model versions, or the named gap",
                            "logs/paper_lab", "live_gates", "other"),
    "tools/adaptive_exit.py": ("adaptive exit: per strategy, market situation and coin group the exit with the best "
                               "lower bound from the outcome table (every exit it holds, on the same entries, "
                               "after fees and slippage, against today's auto_bodem; in-trade hold/close judged apart); "
                               "frozen for model comparison after its freeze. one unproven Demo account loads "
                               "models/adaptive_exit.json and picks the exit at entry with the same function. It never "
                               "qualifies for Live. Live uses its existing exit",
                               "logs/training", "adaptive_exit.json", "round"),
    "tools/inposition.py": ("in-position exit challenger (Training only): every 15 minutes inside a Cow Milker trade, "
                            "with only what was known then, it learns on earlier months whether leaving now beats the "
                            "exit that runs; a frozen policy, acts only past a margin, a decision can only end a trade "
                            "earlier (stops never loosen), judged apart from in the evidence ledger, and beside the adaptive exit's "
                            "frozen-at-entry pick on the same trades (report only); moving a stop to a level without "
                            "leaving is not built; F2: each frozen version's leave/hold result per trade after its "
                            "freeze, for the selector's research (inposition_trades.json)", "logs/training",
                            "inposition.json", "round"),
    "tools/opposite_exit.py": ("opposite-signal close (Training only): on the same outcome-table trades per Live "
                               "exit, keep against closing at the first opposite signal of the same coin and strategy, "
                               "one episode per position, after simulated costs, per regime and drawdown; PROVEN, "
                               "REJECTED or INSUFFICIENT in the evidence ledger; no Live change. one unproven "
                               "breakout Demo account closes at the first opposite signal and never qualifies for Live. "
                               "Demo runs it on "
                               "exploratory twins of the live mirror and the two busiest 10x accel accounts, each against "
                               "its control (logs/paper_lab/opposite_twins.json). only when you put a Demo "
                               "opposite account on Live (Put on Live, then restart Live and type LIVE) does Live also "
                               "close at the first opposite signal, by the same closes_now", "logs/training", "opposite_exit.json",
                               "round"),
    "tools/demo_exits.py": ("Demo's own exits against their controls (Training only): Demo's Cow exits (the 1-hour "
                            "exit with Demo's lock and giveback, outcome-table variants) against the plain 1-hour exit on "
                            "the same signals, and the opposite close per Demo account against keep (opposite-signal episodes); "
                            "PROVEN, REJECTED or NOT ENOUGH EVIDENCE in the evidence ledger; no Live or Demo change",
                            "logs/training", "demo_exits.json", "round"),
    "tools/cow_settings.py": ("Cow settings test: breakout's newest six months replayed with 18 Cow Milker variants "
                              "(first-stop cap x lock trigger x share kept) beside today's two exits; average win and "
                              "loss, net per trade and per day, each variant one look in the evidence ledger; a "
                              "shortlist where the average loss is below the average win; every other round",
                              "logs/training", "cow_settings.json", "round"),
    "tools/situation_map.py": ("situation map: every input against the trade's result and the coin 5 min, 1 h and "
                               "1 day on, per strategy, market situation and coin group, with a luck guard. "
                               "removes CryptoQuant from the map's inputs.",
                               "logs/training", "situation_map.json", "round"),
    "tools/fragility.py": ("fragility check: the score cut-off and the champion's threshold moved 10% and 20%",
                           "logs/training", "fragility.json", "round"),
    "tools/ledger.py": ("learning ledger", "logs/training", "ledger.json", "round"),
    "tools/bench.py": ("bench rule: a challenger that lost its test 4 rounds in a row runs every 4th round until "
                       "one win brings it back; never deleted, the champion and its tests never benched", "state",
                       "bench.json", "round"),
    "tools/prune_tables.py": ("Old tables, exit outcomes and round files tidied after each finished round", "logs/training", "prune.json", "round"),
    "tools/training_page.py": ("training page (Training, in the header), from the rounds; minutes per step of the last 5 rounds against the 4-hour target; the outcome table cache on the Round speed card (coin-months reused, rows, peak memory, seconds); a 24-hour scheduler evidence block (jobs started by origin, jobs finished, recorded waits and eligible delay) that lists the missing observations and never reads a gap as quiet; per PC the newest accepted result and the failed attempts of the last 24 h, with their recorded reason", "logs/training",
                               "rounds.jsonl", "round"),
    "tools/experience.py": ("shared experience: Live's and paper's closed trades with their inputs; Live's with "
                            "why they closed and the exit slippage past the stop, and how far each went against "
                            "and for it; paper trades keep their inputs with the order, the join rate shown; "
                            "the reality gap, paper against Live on the same signals", "data/experience",
                            "trades.jsonl", "day"),
    "tools/factorial.py": ("entry x exit on untouched later periods: current entry and exit, new entry only, "
                           "new exit only, and both, on the same opportunities and the same simulated costs; net, "
                           "drawdown and trade count, or no winner",
                           "logs/training", "factorial.json", "round"),
    "tools/cycle.py": ("round summary: every test the round wrote with its verdict (proven, rejected, not enough "
                       "evidence), credible winners offered to Demo only as a pair with their control on the same "
                       "entries (admission, frozen, never the old Live router); a pair winner proven in Demo "
                       "against zero and its control becomes eligible for Live review. "
                       "the rows fed back (actual and simulated fills apart) and the next trigger; published "
                       "strategies in the ledger against no trade and matched controls, each look kept "
                       "across rounds, research-only Demo pairs after replay-vs-paper parity (never Live)",
                       "logs/training", "cycle.json", "round"),
    "tools/okx_listings.py": ("OKX listings: days since the public SWAP listTime, whether a delisting "
                              "announcement was already public, and days until the date in that announcement. "
                              "Written on Live and Demo signal rows from a cache refreshed hourly off the signal path. "
                              "Not a model input and no coin is skipped. "
                              "The history file is the pages OKX returns when it is built, not a full archive",
                              "data", "okx_listings_history.json", "day"),
    "tools/cmom.py": ("published crypto momentum (CMOM, Liu-Tsyvinski-Wu 2019) as a weekly long/short portfolio "
                      "replay, research only: equal-weight OKX adaptation against no-trade and long-only controls, "
                      "after fees, slippage and actual funding; a subset run is labelled a smoke test. the same "
                      "ranking, legs and weights run as Demo's own unproven \"cmom fut 10x\" basket on Demo's coins, "
                      "rebalanced each Monday; never Live",
                      "logs/training/research", "b249_cmom_okx_ew.json", "round")}
# the data sources' lines, on the Live and the Demo page ( next to the first two)
DATA_TOOLS = ("tools/collect_liquidations.py", "tools/download_binance.py", "tools/coinalyze.py", "tools/collect_options.py",
              "tools/refresh_daily.py", "tools/news.py", "tools/desk_db.py", "tools/okx_listings.py", "tools/demo_log.py", "tools/cleanup.py")
LEARNING_TOOLS = ("engine/learning/compass_round.py", "tools/learning_round.py", "tools/rule_test.py", "tools/champion_test.py", "tools/bootstrap.py",
                  "tools/adaptation.py", "tools/random_entry.py", "tools/input_months.py", "tools/situation_map.py", "tools/cow_estimate.py",
                  "tools/loss_review.py", "tools/loss_tests.py", "tools/evolve.py", "tools/switch.py", "tools/fragility.py", "tools/bench.py",
                  "tools/ledger.py", "tools/training_page.py", "tools/prune_tables.py", "tools/executable.py", "tools/demo_feedback.py",
                  "tools/evidence.py", "tools/factorial.py", "tools/cycle.py", "tools/entry_search.py",
                  "tools/research_batches.py", "tools/research_report.py",
                  "tools/training_events.py", "tools/demo_inactivity.py", "tools/market_hypotheses.py", "tools/channel_breakout.py",
                  "tools/scheduler.py",
                  "tools/training_input_coverage.py", "tools/refit_policy.py", "tools/worker_farm/controller.py",
                  "tools/cmom.py",
                  "tools/demo_equity.py", "tools/live_admissions.py", "tools/live_eligibility.py", "tools/version_trace.py",
                  "tools/demo_accounts.py", "tools/b240_eligibility.py", "tools/three_level.py",
                  "tools/retrain_requests.py")


def _news_line(label: str, code: Path, data: Path, fresh_s: float, now: int) -> Dict[str, Any]:
    from tools import news

    folder = data / "news"
    finished = (folder / "gdelt_hourly_crypto_econ.csv").is_file()
    checkpoint_ms = _mtime_ms(folder / "_work" / "files.jsonl")
    if not code.exists() or not (finished or checkpoint_ms):
        return _part(f"{label} (no news file yet)", code, None, fresh_s, now)
    try:
        coverage = news.progress(data)
    except (AttributeError, OverflowError):
        coverage = None
    if not coverage:
        return _line(f"{label}: unreadable {'finished hourly output' if finished else 'backfill checkpoint'}", tone="bad")
    if finished:
        try:
            _, last = news.archive_ends(folder / "gdelt_hourly_crypto_econ.csv", True)
            age = now - news._hour_ms(last.split(",", 1)[0]) - news.HOUR
        except (OSError, ValueError):
            return _line(f"{label}: unreadable finished hourly output", tone="bad")
        if age > fresh_s * 1000:
            return {**_line(f"{label}: finished file is stale, newest hour {_span(age)} old ({coverage})", tone="bad"),
                    "status": "stale"}
        return {**_line(f"{label}: complete ({coverage})", tone="ok"), "status": "complete"}
    age = now - checkpoint_ms
    paused = age > fresh_s * 1000
    return {**_line(f"{label}: {'Paused' if paused else 'Backfill checkpoint'} ({coverage}, checkpoint {_span(age)} old)",
                    tone="warn"), "status": "paused" if paused else "backfill"}


def _tools(root: Path, now: int, *codes: str) -> List[Dict[str, Any]]:
    """one _part line per tool, judged by the newest file it writes."""
    out = []
    for code in codes:
        label, folder, pattern, fresh = TOOLS[code]
        if code == "tools/download_binance.py":   # the newest of every source and of the last run's status
            last = max(_coverage(root, now)[2] or 0,
                       int(_read_json(root / "state" / "download.json").get("updated_ms") or 0)) or None
            out.append(_part(label, root / code, last, FRESH_S[fresh], now))
            continue
        if code == "tools/news.py":   # how far the analyst's stream has come
            out.append(_news_line(label, root / code, root / "data", FRESH_S[fresh], now))
            continue
        if code == "tools/version_trace.py":   # how far each frozen version got
            from tools import version_trace
            label += f" ({version_trace.said(_read_json(root / folder / pattern))})"
        if code == "tools/demo_accounts.py":   # each normal account's Live-check verdict and gap; phase 1: not routed
            from tools import b240_eligibility, demo_accounts, live_shadow
            from tools import paper_book

            book = paper_book.projection(root / folder / "lab.json")
            lab = live_shadow._lab()   # the lab's module, imported the way Live's tools import it
            said = demo_accounts.said(_read_json(root / b240_eligibility.REPORT), demo_accounts.load(root / folder),
                                      book.get("accounts") or [], now, book.get("markets") or [],
                                      lambda a: lab.decision_rules(book, a))
            label += f" ({said})"
        if code == "tools/b240_follow.py":   # which Demo account Live follows, since when and why
            from tools import b240_follow
            label += f" ({b240_follow.said(_read_json(root / folder / pattern).get('b240_follow'))})"
        if code == "tools/live_mirror.py":   # how many Live trades found their mirror, and the gap
            label += f" ({_read_json(root / folder / pattern).get('said') or 'no pair yet'})"
        if code == "tools/evidence.py":   # the looks so far and this round's labels
            from tools import evidence
            label += f" ({evidence.said(_read_json(root / folder / 'evidence.json')) if (root / folder / 'evidence.json').exists() else 'no ledger yet'})"
        if code == "tools/entry_search.py":
            latest = _read_json(root / folder / pattern).get("latest") or {}
            families = ", ".join(run["proposal"]["strategy"] for run in latest.get("evaluated", ()))
            label += f" (evaluated: {families})" if families else (
                " (no evaluated strategies in the latest receipt)" if latest else " (evaluated strategies: not recorded yet)")
        if code == "tools/worker_farm/controller.py":
            receipt = _read_json(root / folder / pattern)
            kind = receipt.get("kind") if receipt else None
            last = _mtime_ms(root / folder / pattern)
            if (root / code).exists():
                out.append(_line(f"Training workers: latest {kind or 'stage'} receipt {_day(last)}" if last and receipt else
                                 "Training worker stage receipt: not recorded yet"))
                continue
        if code == "tools/prune_tables.py":   # what the last tidy did
            p = _read_json(root / folder / pattern)
            label += f" ({len(p.get('kept') or [])} kept, {float(p.get('freed_gb') or 0):.1f} GB freed)" if p else ""
        if pattern == "rounds.jsonl":
            last = max((_fin(row.get("finished_s")) or 0 for row in read_round_results(root)), default=0)
            last_ms = int(last * 1000) if last > 0 else None
        else:
            last_ms = _mtime_ms(_newest(root / folder, pattern))
        out.append(_part(label, root / code, last_ms, FRESH_S[fresh], now))
    return out


# the day files the readers use (extra_inputs): (name, file or files under data/, the column of its day, how many days
# old its newest day may be before the line says STALE). ETF and US macro use their release calendars separately.
# M2 files are monthly: a new US vintage comes about every 4 to 5 weeks; the euro area's and Japan's files are judged by
# the time we last saw a new row (column 2); the month-average rates are final at a month's end and a month has them from the
# next one (the newest row's month starts up to 2 months back). BTC dominance has its own line (_btc_dominance_line).
DAY_FILES = (("Coin Metrics on-chain", "onchain/coinmetrics_btc_eth_daily.csv", 1, 3),
             ("Coinalyze daily", "coinalyze/*_daily.csv", 0, 3),
             ("Stablecoin USDC", "macro/STABLE_USDC.csv", 0, 3), ("Stablecoin USDT", "macro/STABLE_USDT.csv", 0, 3),
             ("Bybit ratio", "bybit/*_ratio_1d.csv", 0, 3),
             ("Whale Alert (manual export)", "Whale_alert/whale_hourly_flows.csv", 0, 1),
             ("M2 euro area (ECB)", "m2/ea_m2.csv", 2, 45),
             ("M2 Japan (BoJ)", "m2/jp_m2.csv", 2, 45), ("M2 month-average rates (ECB)", "m2/fx_ecb_month.csv", 0, 75))


def _newest_day(path: Path, col: int) -> Optional[int]:
    """The newest day (ms) among the last rows of a day file, from the date or time in column col; None without one."""
    try:
        with open(path, "rb") as fh:
            at = fh.seek(0, 2)
            fh.seek(max(0, at - 4096))
            rows = fh.read().decode("utf-8", "replace").splitlines()[1 if at > 4096 else 0:]   # a cut first row is dropped
    except OSError:
        return None
    days = [_date_ms(p[col].strip().split("T")[0].split(" ", 1)[0]) for p in (r.split(",") for r in rows) if len(p) > col]
    return max((d for d in days if d), default=None)


def _day_files(root: Path, now: int) -> List[Dict[str, Any]]:
    """one line per day file the readers use: its newest day against how old that may normally be (DAY_FILES).
    Several files under one name (Coinalyze, a file per coin): the oldest of their newest days."""
    from engine.market.dashboard_feeds import board_status
    from tools import daily_freshness
    from tools.refresh_daily import bybit_archives

    out = [{**_line(f"{name}: {feed['message']}", tone={"current": "ok", "late": "bad"}.get(feed["status"])),
            "status": feed["status"]}
           for name, feed in daily_freshness.statuses(root / "data", now).items()]
    board = board_status(root / "data", now_ms=now)
    out.append(_line(f"U.S. M2 (Board H.6): {board['health']}", tone="ok" if board["current"] else "warn"))
    for name, where, col, limit in DAY_FILES:
        data = Path(root) / "data"
        files = bybit_archives(data) if name == "Bybit ratio" else sorted(data.glob(where))
        newest = [_newest_day(f, col) for f in files]
        if not files or None in newest:
            out.append(_line(f"{name}: " + ("no file yet" if not files else "no readable day in a file"), tone="warn"))
            continue
        day, age = min(newest), now - min(newest)
        text = f"{name}: newest day {time.strftime('%d-%m', time.gmtime(day / 1000))}, {_span(age)} old"
        out.append(_line(text + (f" - STALE, normally at most {limit} days" if age > limit * 86_400_000 else ""),
                         tone="bad" if age > limit * 86_400_000 else "ok"))
    return out


def _btc_dominance_line(root: Path, now: int) -> Dict[str, Any]:
    """the newest row of data/macro/BTC_DOMINANCE.csv (its fetch time). Stale after 3 days, the reader's limit.
    Its own line: the refresh tool's line still watches the ETF file."""
    path = Path(root) / "data" / "macro" / "BTC_DOMINANCE.csv"
    newest = None
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines[1:]:
        cell = line.split(",", 1)[0].strip()
        if cell.lstrip("-").isdigit():
            ms = int(cell)
            newest = ms if newest is None else max(newest, ms)
    if newest is None:
        return _line("BTC dominance: no file yet", tone="warn")
    age = now - newest
    text = f"BTC dominance: newest row {time.strftime('%d-%m', time.gmtime(newest / 1000))}, {_span(age)} old"
    if age > 3 * 86_400_000:
        text += " - STALE, normally at most 3 days"
        return _line(text, tone="bad")
    return _line(text, tone="ok")


def champion_approval(root: Path) -> Dict[str, Any]:
    """the one model files in place (models/lightgbm_all_<rule>.txt, not the dated copies) with their version,
    training time, champion test and final exam; which versions the operator approved for Live's veto; and which are
    waiting for his approval. Live's veto uses only an approved version (assist.version_approved)."""
    import re
    import assist
    approved = ((_read_json(Path(root) / "state" / "live_switches.json").get("models") or {}).get("one_model") or {}).get("approved") or {}
    rows = []
    for f in sorted((Path(root) / "models").glob("lightgbm_all_*.txt")):
        if re.search(r"_\d{8}-\d{4}$", f.stem):
            continue   # an older champion kept under its date
        meta, ver = _read_json(f.with_suffix(".json")), assist.model_version(f)
        ct, ex = meta.get("champion_test") or {}, meta.get("final_exam") or {}
        per = (ct.get("per_trade_bps") or {}).get("challenger")
        rows.append({"name": f.name, "version": ver, "trained_at": meta.get("trained_at"), "approved": approved.get(f.name) == ver,
                     "test": (f"champion test {ct.get('made')}: {per:+.1f} bps a trade" if per is not None else "no champion test"),
                     "exam": (f"final exam {'passed' if ex.get('passed') else 'failed'}: {ex.get('per_trade_bps')} bps a trade on "
                              f"{ex.get('taken')} trades" if ex else "no final exam")})
    return {"in_place": rows, "approved": approved, "waiting": [r["name"] for r in rows if not r["approved"]]}


def _some(names, most=12):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _live_coins_said(root, start):
    """the operator: the coins of this Live run, and each coin of the copied account Live cannot enter with its
    reason (logs/live/coins.json, written by the bot: bot.MultiDesk._coin_report)."""
    coins = [str(c).upper() for c in start.get("coins") or []]
    if not coins:
        return ""
    if start.get("pick"):   # a model pick keeps its own list and copies no account
        return f", entries only on {_some(coins)}"
    said = _read_json(Path(root) / "logs" / "live" / "coins.json")
    if sorted(said.get("coins") or []) != sorted(coins):   # another run's report, or none yet
        return f", entries on {len(coins)} coins ({_some(coins)}); Live has not checked them yet"
    refused = [r for r in said.get("refused") or [] if isinstance(r, dict) and r.get("coin")]
    return (f", entries on {len(coins) - len(refused)} of the {len(coins)} coins this account trades in Demo"
            + ("; refused: " + "; ".join(f"{r['coin']} ({r.get('why')})" for r in refused) if refused else "; none refused"))


def _pick_line(start: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
    """Live's model and strategies as the operator picked them at Start (the run's start line), and whether a model judges.
    The  switches are retired: a saved switch never acts (assist.live_mode)."""
    p = (start or {}).get("pick")
    if not isinstance(p, dict):
        return _line("Live's pick: none at this start (started as a paper account); the old model switches are "
                     "retired"), False
    plays = ", ".join(p.get("strategies") or [])
    if not p.get("file"):
        return _line(f"Live's pick: no model, every {plays} signal; automatic follow off"), False
    said = "proven: passed the final exam" if p.get("proven") else "unproven: your own choice at Start"
    return _line(f"Live's pick: {p.get('label')} version {p.get('version')} ({said}) judging {plays}; "
                 "automatic follow off", tone="ok" if p.get("proven") else "warn"), True


def _ready_count(root: Path) -> Optional[int]:
    if not _read_json(root / "logs" / "training" / "bootstrap.json"):
        return None
    try:
        from tools import paper_bar   # here: it reads the ledger, which reads this module
        return len(paper_bar.ready(root))
    except Exception:  # noqa: BLE001  a display value only
        return None


def _ready_line(root: Path, now: int) -> Dict[str, Any]:
    """paper accounts that cleared the ledger's Ready for Live bar."""
    n = _ready_count(root)
    if n is None:
        return _line("Ready for Live: not recorded yet", tone="warn")
    return _part(f"Ready for Live: {n} paper account{'' if n == 1 else 's'} cleared the bar", root / "tools" / "paper_bar.py",
                 _mtime_ms(root / "logs" / "training" / "bootstrap.json"), FRESH_S["round"], now)


_round_memo: Dict[str, tuple] = {}


def _round_lines(root: Path, now: int) -> List[Dict[str, Any]]:
    """when the next round comes (auto_train.next_round, by the round's own rules), and how many tests have been
    tried on the same history (the ledger's replay and final-exam tests): the more ideas tried, the likelier one wins
    by luck. Ready for Live is line in the Strategy Engine."""
    state = training_summary_state(root / "state" / "auto_train.json")
    phase = (state.get("state"), state.get("step"))
    held = _round_memo.get(str(root))
    if held and held[2] == phase and now - held[0] < 60_000:   # due reads every candle file and the code: once a minute is plenty
        nxt = held[1]
    else:
        try:
            import auto_train   # here: it is a whole program; the page only asks it this
            nxt = auto_train.next_round(root, now / 1000)
        except Exception:  # noqa: BLE001  a line only
            nxt = "Next round: not recorded yet"
        _round_memo[str(root)] = (now, nxt, phase)
    tried, ideas = _tried(root)
    return [_line(nxt), _line(f"Tests tried on the same history so far: {tried}, over {ideas} ideas in the ledger "
                              "(the more ideas tried, the likelier one wins by luck)" if tried is not None else
                              "Tests tried so far: no ledger yet (the round writes it)")]


def _tried(root: Path) -> tuple:
    """(tests on the same history, ideas they tested) in the ledger (logs/training/ledger.json); (None, 0) without it."""
    rows = _read_json(root / "logs" / "training" / "ledger.json").get("rows") or []
    on = [[t for t in r.get("tests") or [] if t.get("level") in ("replay", "unseen")] for r in rows]
    return (sum(map(len, on)), sum(1 for x in on if x)) if rows else (None, 0)


VERDICT = {"winner": "a new champion", "kept": "champion kept", "nothing": "nothing new to learn", "failed": "it failed"}


def _panel(root: Path, blocks: List[Dict[str, Any]], ev: List[Dict[str, Any]], now: int) -> Dict[str, Any]:
    """beside the Live engine map, a status panel, the key metrics and one key takeaway, from what
    the page already reads: the Live lock, its log, the stop check (C4), the switches, the training status, the closed
    trades, the ledger  and ready count. Rule-based words, never advice."""
    import runlock
    live, hms = root / "logs" / "live", _hms
    running = runlock.is_locked(runlock.lock_path("live", root))
    scan = _scanner(ev, live).get("scan_ts_ms")
    start = next((e for e in reversed(ev) if e.get("module") == "RUNNER" and e.get("event") == "start"), None) \
        or (_last_start(live / "decisions.jsonl") if ev else {}) or {}
    plays = list(start.get("strategies") or [])
    risk = next((b["lines"][0] for b in blocks if b["id"] == "risk" and b["lines"]), {})
    blocked = _read_json(root / "state" / "live_state.json").get("entry_block")
    row = lambda name, state, detail, tone=None: {"name": name, "state": state, "detail": detail, "tone": tone}  # noqa: E731
    interval = _f(_safe_settings(root).get("runtime", {}).get("signal_interval_s")) or 60   # silent after three missed scans
    fresh = scan is not None and now - int(scan) < 3000 * interval
    rows = [row("Data feed", ("connected" if fresh else "silent") if running else "off", _scan_said(scan, now),
                "ok" if running and fresh else "bad" if running else None),
            row("Strategy", "active" if running else "off",
                ((f"{plays[0]} only" if len(plays) == 1 else ", ".join(plays)) if plays else "not started yet")
                + _live_coins_said(root, start),
                "ok" if running else None),
            row("Models", "picked at Start" if start.get("pick") else "no pick", _pick_line(start)[0]["text"]),
            row("Risk", "entries blocked" if blocked else "saved state",
                str(blocked) if blocked else risk.get("text", "not recorded yet"),
                "bad" if blocked else risk.get("tone")),
            _follow_row(root),
            _training_row(root)]
    tot = next(iter(_read_json(live / "closed_trades.json").get("totals") or []), {})
    ready = _ready_count(root)
    net, ccy = tot.get("net_closed"), tot.get("ccy") or ""
    metrics = [{"label": "Engines working", "value": f"{sum(b['status'] == 'works' for b in blocks)} of {len(blocks)}"},
               {"label": "Live trades closed", "value": tot.get("trades_closed")},
               {"label": "Live net, closed trades", "value": None if net is None else f"{net:+.2f} {ccy}".strip(),
                "tone": None if net is None else "ok" if net > 0 else "bad"},
               {"label": "Tests tried on history", "value": _tried(root)[0]},
               {"label": "Ready for Live", "value": ready}]
    said = (f"{ready} paper account{'' if ready == 1 else 's'} cleared the bar for Live; Live changes only on your own word"
            if ready else "No paper account cleared the bar for Live" if ready == 0 else
            "Ready for Live evidence: not recorded yet")
    if start.get("pick"):
        said += f". {_pick_line(start)[0]['text']}."
    if net is not None:
        said += f" Live's closed trades so far: {net:+.2f} {ccy}.".replace(" .", ".")
    return {"name": "Live bot", "running": running, "rows": rows, "metrics": metrics, "takeaway": said}


_hms = lambda ms: time.strftime("%H:%M:%S", time.localtime(ms / 1000))  # noqa: E731


def _scan_said(scan: Any, now: int) -> str:
    if not scan:
        return "no scan yet"
    age = now - int(scan)
    return f"last scan {_hms(int(scan))}" + (f", {_span(age)} ago" if age >= 60_000 else "")


def _follow_row(root: Path) -> Dict[str, Any]:
    """the status panel's row, the same on Live and Demo: which Demo account Live follows, since when, why."""
    from tools import b240_follow
    st = _read_json(root / "state" / "live_state.json").get("b240_follow")
    on = isinstance(st, dict) and bool(st.get("id"))
    return {"name": "Live follows", "state": (f"{st.get('name')} ({st.get('mode') or 'qualified'})" if on
                                              else "Start configuration") if isinstance(st, dict) else "not recorded",
            "detail": b240_follow.said(st),
            "tone": ("ok" if st.get("entries", True) else "bad") if on else None}


def training_progress_line(root: Path, st: Dict[str, Any]) -> str:
    """one percentage (steps done of steps planned, plus this step's own share), the step name and elapsed time.
    When the round wrote no progress the line is still the step name, with the time when the start is known."""
    step = st.get("step") or "starting"
    if st.get("state") != "running":
        return step
    from tools.training_page import round_progress
    p = round_progress(root, st)
    parts = [f"{p['pct']}%" ] if p.get("pct") is not None else []
    parts.append(p.get("step") or step)
    inner = p.get("inner") or {}
    if inner.get("total"):
        parts.append(f"{inner.get('done', 0)} of {inner['total']} {inner.get('what') or ''}".strip())
    elapsed = p.get("elapsed_min")
    if isinstance(elapsed, int):
        hours, minutes = divmod(elapsed, 60)
        parts.append(f"{hours} h {minutes} min" if hours else f"{minutes} min")
    return " · ".join(parts)


def _training_row(root: Path) -> Dict[str, Any]:
    """the status panel's Training row, the same on Live and Demo: running and its step, or the last round."""
    import runlock
    path = root / "state" / "auto_train.json"
    st = training_summary_state(path)
    held = runlock.is_locked(root / "state" / "training.lock")
    if st.get("state") == "running" and not held:   # the lock dies with its process: what is left is an old status
        seen = checkpoint_time(checkpoint_version(path))
        return {"name": "Training", "state": "ended", "tone": "bad",
                "detail": "the training process ended without finishing" + (f"; its last status is from {_day(int(seen * 1000))}" if seen else "")
                          + (f", at: {st['step']}" if st.get("step") else "")}
    on = held
    poll = read_poll(root)
    observed = _f(poll.get("observed_s"))
    last_look = (poll.get("observation") or {}).get("reason") if observed and 0 <= _now_ms() / 1000 - observed <= 600 else None
    if on and st.get("state") == "running":
        detail = training_progress_line(root, st)
    else:
        detail = st.get("step") or last_look or "starting" if on else last_look or (
            f"last round {_day(int(float(st['round_s']) * 1000))}, {VERDICT.get(st.get('state'), st.get('state') or '?')}"
            if st.get("round_s") else "no round yet")
    return {"name": "Training", "state": "running" if on else "idle", "tone": None, "detail": detail}


def _panel_demo(root: Path, blocks: List[Dict[str, Any]], ev: List[Dict[str, Any]], now: int) -> Dict[str, Any]:
    """panel on the Demo page, from the paper lab's own data: its lock, its log and board,
    the training status and ready count. Every account is judged on its own, never all of them added up (the
    owner's rule): no money total of the lab. Rule-based words, never advice."""
    import runlock
    lab = root / "logs" / "paper_lab"
    running = runlock.is_locked(runlock.lock_path("demo", root))
    board = _paper_lab(lab, now) or {}
    accounts = board.get("accounts") or []
    scan = _scanner(ev).get("scan_ts_ms") or board.get("last_ms")
    fresh = scan is not None and now - int(scan) < 3 * 60_000
    plays = sorted({str(a.get("strategy")) for a in accounts if a.get("strategy")})
    follow = [a for a in accounts if a.get("taken") is not None]   # the accounts that follow the one model
    row = lambda name, state, detail, tone=None: {"name": name, "state": state, "detail": detail, "tone": tone}  # noqa: E731
    rows = [row("Data feed", ("connected" if fresh else "silent") if running else "off", _scan_said(scan, now),
                "ok" if running and fresh else "bad" if running else None),
            row("Strategies", "running" if running else "off",
                f"{len(accounts)} accounts: {', '.join(plays)}" if accounts else "the paper lab has not run yet", "ok" if running else None),
            row("Models", "recorded decisions", f"{len(follow)} account{' has' if len(follow) == 1 else 's have'} one-model counters"
                if follow else "Demo one-model account decisions: not recorded yet"),
            row("Risk", "paper only", "pretend money: no order goes to OKX"),
            _follow_row(root),
            _training_row(root)]
    accts = _accounts(board)
    up, best = sum(p > 0 for _a, p in accts), next(((a, p) for a, p in accts if a.get("judged")), None)
    ready = _ready_count(root)
    metrics = [{"label": "Engines working", "value": f"{sum(b['status'] == 'works' for b in blocks)} of {len(blocks)}"},
               {"label": "Accounts running", "value": f"{len(accounts) if running else 0} of {len(accounts)}"},
               {"label": "Paper trades closed", "value": sum(int(a.get("trades") or 0) for a in accounts) if accounts else None},
               {"label": "Accounts with a positive closed result", "value": f"{up} of {len(accts)}" if accts else None},
               {"label": "Best account, closed trades", "value": f"{best[0].get('name')} {best[1]:+.2f}%" if best else "none passed the test yet",
                "tone": None if not best else "ok" if best[1] > 0 else "bad"},
               {"label": "Ready for Live", "value": ready}]
    said = (f"{ready} paper account{'' if ready == 1 else 's'} cleared the bar for Live; Live changes only on your own word."
            if ready else "No paper account has cleared the bar for Live yet." if ready == 0 else
            "Ready for Live evidence: not recorded yet.")
    said += " Each account is judged on its own, never all together; paper money only."
    return {"name": "Paper lab", "running": running, "rows": rows, "metrics": metrics, "takeaway": said,
            "execution": "paper orders"}


def _book_line(root: Path, now: int) -> Dict[str, Any]:
    """Live's order book history (live_inputs.py, data/live_book/<coin>/<UTC day>.csv)."""
    try:
        newest = [max(d.glob("*.csv")) for d in (root / "data" / "live_book").iterdir() if any(d.glob("*.csv"))]
    except (OSError, ValueError):
        newest = []
    return _part(f"Order book history (live_book, {len(newest)} coins)", root / "live_inputs.py",
                 max((_mtime_ms(f) or 0 for f in newest), default=None), FRESH_S["book"], now)


def _flow_line(root: Path, events: List[Dict[str, Any]], log: Path, now: int) -> Dict[str, Any]:
    """the trade flow (buy_5) as the last signal_row that knew it."""
    return _part("Trade flow (Binance candles)", root / "live_inputs.py",
                 _last_row(events, log, "buy_5").get("ts_ms"), FRESH_S["signal"], now)


def _built_lines(root: Path, now: int) -> tuple:
    """ (fill_sim.py, its calibration from every replay) and  (tune.py, Optuna's settings)."""
    train, tuned = root / "logs" / "training", root / "models" / "tuned"
    return (_part("Slippage and fill simulator: " + (fill_sim.assumed(root) or "calibrated on Live costs"), root / "tools" / "fill_sim.py",
                  _mtime_ms(train / "fill_calibration.json"), FRESH_S["round"], now),
            _part(f"Optuna tuning (Training rule: {_TRAINING_RULE}, up to 40 tries over 7 parameters in 45 minutes, every other round)",
                  root / "tools" / "tune.py",
                  _mtime_ms(tuned / f"params_{_TRAINING_RULE}.json"),
                  FRESH_S["other"], now))


def _trend_wild(row: Dict[str, Any]) -> tuple:
    """(lines, details) of BTC's 30-day trend and the wild-market warning, from a signal_row line."""
    lines, details = [], []
    trend = _f(row.get("btc_30d_pct"))   # logged in the trade's direction, so turned back for a short
    if trend is not None and row.get("action") in ("LONG", "SHORT"):
        lines.append(_line("BTC 30 days {n}", trend if row["action"] == "LONG" else -trend, "pct"))
    if row:
        w = float(row["btc_wild"])
        lines.append(_line(f"{'UNUSUALLY WILD' if w >= WILD_AT else 'Not unusually wild'}: BTC moves {w:.1f}x its normal "
                           f"({_day(row.get('ts_ms'))})", tone="warn" if w >= WILD_AT else None))
        details.append(f"Wild: BTC's average hourly move of the last 24 hours against that of the 30 days before, "
                       f"as logged at a signal. From {WILD_AT:g}x it says unusually wild. A warning only: nothing "
                       "blocks a trade on it.")
    return lines, details


ROW_SHOWN = ("btc_30d_pct", "btc_wild", "book_imb_02", "book_imb_1", "cb_premium_bps", "stable_7d_pct", "by_long")


def architecture(root: Path | str = BASE_DIR, env: str = "live", now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Build the engine map from the latest recorded activity."""
    now = now_ms or _now_ms()
    key = f"{root}|{env}"
    memo = _arch_memo.get(key)
    if now_ms is None and memo and now - memo[0] < ARCH_CACHE_S * 1000:
        return memo[1]
    _scan.dirs = {}
    try:
        blocks, ev = (_demo_arch if env == "demo" else _live_arch)(Path(root), now)
    finally:
        _scan.dirs = None
    out = {"env": "demo" if env == "demo" else "live", "generated_ms": now, "blocks": blocks,
           "edges": [list(e) for e in ARCH_EDGES], "flows": _flows(ev, env, now),
           # the newest handoff on each line, however old, and how far back the log's tail goes: what a line says when asked
           "line_flows": list({tuple(e): {**f, "edges": [e]} for f in _all_flows(ev, env) for e in f["edges"]}.values()),
           "log_since_ms": ev[0].get("ts_ms") if ev else None,
           "construction": [dict(c, block=b["name"]) for b in blocks for c in b["construction"]]}
    try:   # the status panel, key metrics and key takeaway; on the Demo page too, from the paper lab
        out["panel"] = (_panel_demo if env == "demo" else _panel)(Path(root), blocks, ev, now)
    except Exception as e:  # noqa: BLE001  the panel never takes the picture with it
        out["panel"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    _arch_memo[key] = (now, out)
    return out


def _local_midnight(now: int) -> int:
    local_date = time.localtime(now / 1000)[:3]
    try:
        return int(time.mktime(local_date + (0, 0, 0, 0, 0, -1)) * 1000)
    except OverflowError:
        # Windows cannot represent a midnight before the Unix epoch.
        if local_date <= (1970, 1, 1):
            return 0
        raise


def _window(ev: List[Dict[str, Any]], now: int) -> tuple:
    """(since, its words, the events since): today from local midnight, or from the oldest line the tail holds."""
    midnight = _local_midnight(now)
    since = max(midnight, int(ev[0].get("ts_ms") or 0)) if ev else midnight
    return since, "today" if since == midnight else f"since {_hm(since)}", [e for e in ev if int(e.get("ts_ms") or 0) >= since]


def _accounts(board: Dict[str, Any]) -> List[tuple]:
    """The paper accounts with closed trades, best closed result first: open profit never ranks one. Controls stand apart."""
    return sorted(((a, closed_result(a)[0]) for a in board.get("accounts") or []
                   if not a.get("control") and closed_result(a)[0] is not None), key=lambda x: -x[1])


def _best_line(accts: List[tuple]) -> Dict[str, Any]:
    best = next(((a, p) for a, p in accts if a.get("judged")), None)
    return (_line(f"Best paper account by closed trades: {best[0].get('name')} {{n}}", best[1], "pct", "ok" if best[1] > 0 else "bad") if best else
            _line(f"Best paper account: none passed the test yet ({PAPER_RULE})"))


def _paper_experiment_lines(board):
    summary = board.get("experiments")
    if not isinstance(summary, dict):
        return []
    active = summary.get("active") or []
    controls = [a["name"] for a in board.get("accounts") or [] if a.get("control") and a.get("loss_limit_hit")]
    return [_line(f"Active exploratory paper experiments ({len(active)})" +
                  (f" — {', '.join(a['name'] for a in active)}" if active else "")),
            _line("Archived paper accounts {n}", summary.get("archived_count", 0), "int"),
            *[_line(f"Paper control below 90% of start — {name}") for name in controls]]


def _twin_lines(lab: Path) -> List[Dict[str, Any]]:
    """one line per opposite-close twin (tools/paper_lab.twin_report), against its control."""
    twins = _read_json(lab / "opposite_twins.json").get("twins") or []
    return [_line(f"{t.get('twin')} (exploratory) against {t.get('control')}: {t.get('said')}") for t in twins
            if isinstance(t, dict)]


def _agent_lines(models: Path) -> List[Dict[str, Any]]:
    """one line per coin with the PPO agent's newest test (models/rl/latest.json, tools/train_agent.py).
    Nothing loads an agent."""
    out = []
    for key, v in sorted(_read_json(models / "rl" / "latest.json").items()):
        if not isinstance(v, dict):
            continue
        coin, who = v.get("coin") or key, v.get("agent") or "PPO"   # PPO, or a challenger of it
        if v.get("check") == "failed":   # the set-up itself is broken: no result at all
            out.append(_line(f"{who} agent {v.get('made')} ({coin}): agent set-up failed the known-answer check: no verdict; benched",
                             tone="warn"))
            continue
        a, b = (_f(v.get(k)) for k in ("agent_pct", "baseline_pct"))
        if a is None or b is None:
            continue
        if _f(v.get("trades")) == 0:   # +0.00% by doing nothing is no win and no loss
            out.append(_line(f"{who} agent {v.get('made')} ({coin}): test month {v.get('test_month')}, took no trades in the "
                             "test month: no verdict; benched", tone="warn"))
            continue
        word = "better" if a > b else "worse" if a < b else "the same"
        few = (f" (it took only {v.get('trades')} of {v.get('baseline_trades')} trades)"   # skipping loses nothing
               if (_f(v.get("trades")) or 0) < 0.1 * (_f(v.get("baseline_trades")) or 0) else "")
        out.append(_line(f"{who} agent {v.get('made')} ({coin}): test month {v.get('test_month')}, agent {a:+.2f}% vs "
                         f"take/hold {b:+.2f}% after costs - {word}{few}; benched", tone="warn"))
    if out:
        return out
    at = _mtime_ms(_newest(models / "rl", "ppo_*.zip"))
    return [_line((f"PPO agent: newest {_day(at)}, a challenger only; benched" if at
                   else "PPO agent: none trained yet; benched"), tone="warn")]


def _boosters_line(models: Path, rule: Optional[str]) -> Dict[str, Any]:
    """the XGBoost and CatBoost challengers' dates. The bots never load them."""
    found = [(name, _mtime_ms(models / "challengers" / f"{kind}_{rule}.json"))
             for kind, name in (("xgb", "XGBoost"), ("cat", "CatBoost"), ("ert", "ExtraTrees"), ("lin", "Linear baseline"),
                               ("lgbw", "LightGBM, recent weighted"), ("lgbr", "LightGBM, recent weighted + real trades"))]
    said = ", ".join(f"{name} {_day(at)}" for name, at in found if at)
    if said:
        return _line(f"Challengers (trained on {rule}): {said}")
    if rule != _TRAINING_RULE:
        return _boosters_line(models, _TRAINING_RULE)
    return _line("Challengers: training results not recorded yet")


def _forest_line(models: Path) -> Dict[str, Any]:
    """the newest Adaptive Random Forest's champion test (tools/online_forest.py). Nothing loads the forest."""
    rule = _TRAINING_RULE
    runs = sorted((models / "arf").glob(f"arf_{rule}_[0-9]*.json"), key=lambda f: f.name)
    meta = _read_json(runs[-1]) if runs else {}
    if not meta:
        return _line("Adaptive Random Forest: training results not recorded yet")
    per = (meta.get("champion_test") or {}).get("per_trade_bps") or {}
    champ = f"lightgbm_all_{rule}.txt"   # the champion; without one, every breakout (what Live does)
    other, who = (champ, "champion") if champ in per else ("breakout", "every breakout")
    pct = lambda bps: "no trades" if _f(bps) is None else f"{float(bps) / 100:+.2f}%/trade"  # noqa: E731
    said = f"score {pct(per.get('challenger'))} vs {who} {pct(per.get(other))}" if per else "not tested yet"
    return _line(f"Adaptive Random Forest (trained on {rule}): {said}, drift resets {meta.get('drift_resets', 'not recorded yet')} (observe only)")


def _walk_line(train: Path) -> Dict[str, Any]:
    """the walk-forward test of the one model's recipe (tools/walk_forward.py). A report only."""
    one = (_read_json(train / "walk_forward.json").get("models") or {}).get("lightgbm") or {}
    if not one.get("months_tested"):
        return _line("Walk-forward: not run yet")
    bps = _f(one.get("net_bps"))
    said = "took no trades" if bps is None else f"{bps / 100:+.2f}% per trade"
    return _line(f"Walk-forward: champion {said}, {one.get('months_above')} months above zero of {one.get('months_tested')}")


def _attribution_line(train: Path) -> Dict[str, Any]:
    """what each part adds on the same trades (tools/attribution.py): one word per gate, the whole report beside it.
    each wider ATR exit's verdict against its own base, from the same report."""
    got = _read_json(train / "attribution.json")
    if not got.get("gates"):
        return _line("Result attribution: not run yet")
    said = {g.get("key"): g.get("label") for g in got["gates"]}
    exit_ = got.get("exit") or {}
    parts = [f"{n} {said[n]}" for n in ("champion veto", "entry cut 0.60 vs 0.30", "btc brake", "forecast") if n in said]
    parts.append(f"Cow exit {exit_['label']}" if exit_.get("n") else "Cow exit not measured")
    exits = [e for e in (got.get("exits") or []) if isinstance(e, dict)]
    if exits:
        labels = [e.get("label") for e in exits if e.get("label")]
        counted = ", ".join(f"{labels.count(k)} {k}" for k in ("credible positive", "credible negative", "inconclusive")
                            if labels.count(k))
        bit = f"B241 {counted}" if counted else "B241 none judged"
        missing = sum(1 for e in exits if e.get("missing"))
        if missing:
            bit += f", {missing} not in the outcome table yet"
        parts.append(bit)
    return _line(f"Result attribution {str(got.get('made') or '')[5:]} (matched trades): " + ", ".join(parts))


def _exam_line(train: Path) -> Dict[str, Any]:
    """the final exam's last word (tools/final_exam.py). The detailed evidence stays in its report."""
    got = _read_json(train / "final_exam.json")
    verdict, when = got.get("verdict"), str(got.get("made") or "")[5:]
    if not verdict:
        return _line("Final exam: not run yet")
    if verdict == "no exam this round":
        return _line(f"Final exam {when}: no exam this round ({got.get('why')})", tone="warn")
    if verdict == "no candidate":
        return _line(f"Final exam {when}: no candidate ({got.get('why')})")
    point = f" (point check: {got['point_check']})" if got.get("point_check") else ""   # a detail only
    if verdict == "passed":
        return _line(f"Final exam {when}: {got.get('model')} PASSED and goes to Demo. Live is unchanged.{point}", tone="ok")
    if verdict == "insufficient evidence":
        return _line(f"Final exam {when}: insufficient evidence ({got.get('why')})", tone="warn")
    if verdict == "failed":
        return _line(f"Final exam {when}: {got.get('model')} failed, it stays a challenger only{point}")
    return _line(f"Final exam {when}: did not run ({got.get('why')})", tone="warn")


def _manifest_line(root: Path, train: Path) -> Dict[str, Any]:
    """the newest round manifest (tools/manifest.py) and its re-check C24 at the round's end (tools/checks.py)."""
    m = max(train.glob("manifest_*.json"), default=None)
    if m is None:
        return _line("Round manifest: none yet, the next learning round writes one")
    c = (_read_json(root / "logs" / "checks" / "checks.json").get("checks") or {}).get("C24") or {}
    if not str(c.get("line") or "").startswith(f"{m.name}:"):
        c = {}
    said = "re-check for this manifest: not recorded yet" if not c else "re-check: the same" if c.get("ok") else "re-check: NOT the same"
    return _line(f"Round manifest {m.stem.removeprefix('manifest_')}: code, settings, data, table and models pinned"
                 f" by sha256; {said}", tone=None if not c else "ok" if c.get("ok") else "warn")


EXAM_NAMES = {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "Linear baseline", "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades",
              "arf": "Adaptive Random Forest"}   # by the answers file's first letters


def _exam_lines(train: Path) -> List[Dict[str, Any]]:
    """line for the one model, then 's: one line per challenger that sat the exam (final_exam.json,
    "challengers"). One that did not win its champion test sat nothing and gets no line: that is the usual case.
    Pass or fail only, as for the one model: the exam's numbers stay in its report."""
    got = _read_json(train / "final_exam.json")
    when, out = str(got.get("made") or "")[5:], [_exam_line(train)]
    if got.get("next_exam_m"):   # who waits behind the slot, and the bar the next sitting faces
        left = len(got.get("queue_left") or [])
        out.append(_line(f"Final exam queue: {got.get('queued', 0)} more winner(s) wait; the oldest sits first, "
                         f"and a waiting model leaves after 12 weeks"
                         + (f"; {left} left the queue this round" if left else ""), tone="warn"))
    if got.get("overlap_warning"):
        out.append(_line(f"Final exam: {got['overlap_warning']}", tone="warn"))
    for c in got.get("challengers") or []:
        verdict = c.get("verdict") if isinstance(c, dict) else None
        name = EXAM_NAMES.get(str((c or {}).get("model"))[:3], (c or {}).get("model")) if verdict else None
        if verdict == "passed":
            out.append(_line(f"Final exam {when}: {name} PASSED; nothing changes until you say so", tone="ok"))
        elif verdict == "failed":
            out.append(_line(f"Final exam {when}: {name} failed, it stays a challenger only", tone="bad"))
        elif verdict == "not run":
            out.append(_line(f"Final exam {when}: {name} did not run ({c.get('why')})", tone="warn"))
    return out


def _adwin_lines(train: Path, side: str) -> List[Dict[str, Any]]:
    """the drift watch's ADWIN lines for this page's side ("Live" or "paper")."""
    found = [x[6:] for x in _head(_newest(train, "drift_*.txt")) if x.startswith(f"ADWIN {side} ")]
    return [_line(f"ADWIN {x}", tone="warn" if "drift yes" in x else None) for x in found]


def _check_lines(root: Path) -> List[Dict[str, Any]]:
    """The checks that run by themselves (tools/checks.py): one green or red line each, as they stood last."""
    got = _read_json(root / "logs" / "checks" / "checks.json").get("checks") or {}
    return [_line(f"{c} {v.get('name')}: {v.get('line')} ({v.get('when')})", tone="ok" if v.get("ok") else "bad")
            for c, v in got.items() if isinstance(v, dict)]


def _register(models: Path) -> tuple:
    """(line, details) from the model register (tools/model_register.py writes it after each automatic round)."""
    reg = _read_json(models / "register.json")
    found = [m for m in reg.get("models") or [] if isinstance(m, dict)]
    if not found:
        return _line("Model register: not written yet"), []
    return (_line(f"Model register: {len(found)} models, as of {reg.get('made')}"),
            [f"{m.get('role')} {m.get('name')} ({m.get('date')}): {m.get('test')}" for m in found
             if m.get("role") in ("current", "challenger")][:12])


def _whole_table(train: Path) -> Optional[Path]:
    """the newest whole trades table, as train_all_strategies.newest_table takes it (without loading that): one
    with its.key, or its TimesFM copy when there is one. A half table of a replay that died is never it."""
    key = max((k for k in Path(train).glob("trades_*.csv.gz.key") if not k.name.endswith(SHORT_TABLE + ".key")),
              key=lambda k: k.stat().st_mtime, default=None)
    if key is None:
        return None
    base = key.with_name(key.name.removesuffix(".key"))
    tfm = base.with_name(base.name.removesuffix(".csv.gz") + "_tfm.csv.gz")
    return tfm if tfm.exists() else base


# the downloaded sources on the Market Data engine: (name, kind, (folder in data/, sub folder or file pattern),
# the trade table's columns they fill, FRESH_S key: how old their newest data may be). kind "zip": a folder per coin
# with dated zips (<SYM>-...-YYYY-MM[-DD].zip); "csv": files whose first column is a day or a time in ms; "live": a
# collector's day files, judged by when it last wrote.
COVERAGE = (("klines", "zip", ("klines", "1m"), (), "month"),
            ("funding", "zip", ("fundingRate", ""), ("funding_bps",), "month"),
            ("open interest", "zip", ("metrics", ""), ("oi_1h_pct", "long_short"), "month"),
            ("premium", "zip", ("premium", "1m"), ("premium_bps",), "month"),
            ("bookDepth", "zip", ("bookDepth", ""), ("book_imb_02",), "month"),
            ("Bybit ratio", "csv", ("bybit", "*_ratio_1d.csv"), ("by_long",), "round"),
            ("stablecoins", "csv", ("macro", "STABLE_*.csv"), ("stable_7d_pct",), "round"),
            ("SP500", "csv", ("macro", "SP500.csv"), ("spx_1d_pct",), "macro"),
            ("VIXCLS", "csv", ("macro", "VIXCLS.csv"), ("vix",), "macro"),
            ("DTWEXBGS", "csv", ("macro", "DTWEXBGS.csv"), ("usd_5d_pct",), "macro"),
            ("Fear & Greed", "csv", ("macro", "FEARGREED.csv"), ("fear_greed",), "macro"),
            ("Coinbase", "csv", ("macro", "COINBASE_BTCUSD.csv"), ("cb_premium_bps",), "round"),
            ("DVOL", "csv", ("macro", "DVOL_BTC.csv"), ("dvol",), "round"),
            ("liquidations", "live", ("liquidations", "*_????-??-??.csv"), (), "liquidations"))
COVERAGE_S = 300   # the folders are looked at again after this long (metrics alone are 36,000 files)
_coverage_memo: Dict[str, Tuple[int, List[Dict[str, Any]]]] = {}


def _date_ms(s: str) -> Optional[int]:
    """'2026-11-27', '2026-11' or a time in ms (or s) -> ms; None for anything else."""
    s = s.strip().strip('"')
    try:
        if len(s) in (7, 10) and s[4] == "-":
            return calendar.timegm((int(s[:4]), int(s[5:7]), int(s[8:10]) if len(s) == 10 else 1, 0, 0, 0)) * 1000
        v = int(float(s))
        return v * 1000 if v < 100_000_000_000 else v
    except (ValueError, IndexError):
        return None


def _csv_ends(path: Path) -> Tuple[Optional[int], Optional[int], int]:
    """(first, last time in ms, one row's length in ms) of a two-column file with a header, from its ends only."""
    with open(path, "rb") as fh:
        head = fh.readline().decode("utf-8", "replace").lower()
        first = fh.readline().decode("utf-8", "replace").split(",")[0]
        fh.seek(max(0, fh.seek(0, 2) - 4096))
        rows = [x for x in fh.read().decode("utf-8", "replace").splitlines() if x.strip()]
    return _date_ms(first), _date_ms(rows[-1].split(",")[0]) if rows else None, 3_600_000 if head.startswith("hour") else 86_400_000


ZIP_DATE = re.compile(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$")   # <coin>-...-2026-11.zip or -2026-10-31.zip


def _source(data: Path, kind: str, where: Tuple[str, str]) -> Dict[str, Any]:
    """one source's facts from its files: coins, first and last date, the end of its newest data, last written."""
    name, sub = where
    folder = data / name
    if kind == "zip" and not (folder.is_dir() and any(folder.iterdir())):   # as extra_inputs._folder: one level deeper
        folder = next((p for p in sorted(data.glob(f"*/{name}")) if p.is_dir()), folder)
    coins, first, last, end, wrote, skipped = [], None, None, None, 0, 0
    try:
        if kind == "zip":
            with os.scandir(folder) as entries:   # names only, as text: 40,000 Path objects took seconds
                names = sorted(e.name for e in entries if e.is_dir())
            for coin in names:
                try:
                    files = sorted(n for n in os.listdir(folder / coin / sub) if n.startswith(f"{coin}-") and n.endswith(".zip"))
                except OSError:
                    continue
                # only whole months or days, as Training reads them: <month>-provisional.zip is left out;
                # any other name without a date is counted as skipped (one such name crashed every look, 4-8 s each)
                dated = [(m[1], f) for f in files if (m := ZIP_DATE.search(f))]
                skipped += sum(1 for f in files if not f.endswith("-provisional.zip")) - len(dated)
                if not dated:
                    continue
                coins.append(coin.removesuffix("USDT"))
                lo, hi = dated[0][0], dated[-1][0]
                first, last = min(first or lo, lo), max(last or hi, hi)
                wrote = max(wrote, int((folder / coin / sub / dated[-1][1]).stat().st_mtime * 1000))
            if last:   # the end of the newest day or month
                y, m = int(last[:4]), int(last[5:7])
                end = _date_ms(last) + 86_400_000 if len(last) == 10 else calendar.timegm((y + m // 12, m % 12 + 1, 1, 0, 0, 0)) * 1000
        else:
            for f in sorted(folder.glob(sub)):
                wrote = max(wrote, int(f.stat().st_mtime * 1000))
                if kind == "live":
                    coins.append(f.name.split("_")[0])
                    day = f.name[-14:-4]
                    first, last = min(first or day, day), max(last or day, day)
                    continue
                lo, hi, step = _csv_ends(f)
                if hi is None:
                    continue
                coins.append(f.stem.split("_ratio")[0].removesuffix("USDT") if "_ratio" in f.stem
                             else f.stem.removeprefix("STABLE_"))   # BTC of BTCUSDT_ratio_1d; USDT of STABLE_USDT
                fmt = "%Y-%m-%d %H:00" if step < 86_400_000 else "%Y-%m-%d"
                lo_s, hi_s = time.strftime(fmt, time.gmtime(lo / 1000)), time.strftime(fmt, time.gmtime(hi / 1000))
                first, last, end = min(first or lo_s, lo_s), max(last or hi_s, hi_s), max(end or 0, hi + step)
            coins = sorted(set(coins))
    except (OSError, ValueError):   # one odd file never takes the scan, and its caches, with it
        pass
    return {"coins": coins, "first": first, "last": last, "end_ms": end, "wrote_ms": wrote or None, "skipped": skipped,
            "folder": folder.relative_to(data.parent).as_posix() if folder.is_relative_to(data.parent) else str(folder)}


def _coverage(root: Path, now: int) -> Tuple[List[Dict[str, Any]], int, Optional[int]]:
    """one row per downloaded source ({text, tone}: red when it has no files or its newest data is older than its
    limit), how many are red, and when the newest was written. "% filled": how full its columns are in the newest
    whole trade table, as the replay counted it (rule_test.count_filled)."""
    from tools import daily_freshness

    daily = daily_freshness.statuses(root / "data", now)
    macro = {"SP500": "spx", "VIXCLS": "vix", "DTWEXBGS": "usd"}
    key = str(root)
    kept = _coverage_memo.get(key)
    if not kept or now - kept[0] > COVERAGE_S * 1000:
        kept = (now, [_source(Path(root) / "data", kind, where) for _n, kind, where, _c, _f in COVERAGE])
        _coverage_memo[key] = kept
    table = _whole_table(Path(root) / "logs" / "training")
    fill = (_read_json(table.with_name(table.name.replace("_tfm.csv.gz", ".csv.gz") + ".fill.json")).get("filled") or {}
            if table else {})
    rows, red = [], 0
    for (name, kind, _w, cols, fresh), s in zip(COVERAGE, kept[1]):
        feed = daily[daily_freshness.MACRO_LABELS[macro[name]]] if name in macro else None
        note = f" · {feed['message']}" if feed else ""
        if not s["coins"]:
            old = not feed or feed["status"] == "late"
            rows.append({"text": f"{name}: no files ({s['folder']})" + note, "tone": "bad" if old else None})
            red += old
            continue
        age = now - (s["wrote_ms"] if kind == "live" else s["end_ms"] or 0)
        old = (feed["status"] == "late") if feed else age > FRESH_S[fresh] * 1000
        red += old
        n = len(s["coins"])
        many = f"{n} {'coin' if kind == 'zip' else 'file' if kind == 'csv' else 'venue'}{'s' * (n != 1)}"
        cells = ", ".join(f"{c} {fill[c]:.1f}% filled" for c in cols if c in fill) if fill else \
            ("not in a table yet: counted at the next replay" if cols else "")
        rows.append({"text": f"{name}: {many} ({' '.join(s['coins'][:15])}{' ...' if len(s['coins']) > 15 else ''}), "
                             f"{s['first']} to {s['last']}, downloaded {_day(s['wrote_ms'])}" + (f", {cells}" if cells else "")
                             + (f" · OLD: newest data {_span(age)} ago (limit {_span(FRESH_S[fresh] * 1000)})" if old and not feed else note)
                             + (f" · {s['skipped']} file{'s' * (s['skipped'] != 1)} skipped: no date in the name" if s.get("skipped") else ""),
                     "tone": "bad" if old else None if feed and feed["status"] in ("closed", "waiting") else "ok"})
    return rows, red, max((s["wrote_ms"] or 0 for s in kept[1]), default=0) or None


def _round_kept(train: Path, table: Path, rule: Optional[str]) -> Optional[int]:
    """When the newest learning round trained on this table and its champion test kept the one model: the test's time."""
    report = _newest(train, "leerronde_*.txt")
    said = _head(report)
    if not (f"3. Trainen: het ene model is getraind op {table.name}." in said and "UITSLAG: DE KAMPIOEN BLIJFT" in said
            and any(f"de kampioen lightgbm_all_{rule}.txt:" in x for x in said)):
        return None
    stamp = report.stem.removeprefix("leerronde_")
    return _mtime_ms(train / f"toets_lightgbm_all_{rule}_{stamp}.txt") or _mtime_ms(report)


def _champion(train: Path, models: Path) -> tuple:
    """(lines, details, last_ms) of the learning round, the champion and the last test: the same on both pages."""
    round_, test = _newest(train, "leerronde*.txt"), _newest(train, "toets_*.txt")
    said = next((x.strip() for x in _head(round_) if x.startswith(("UITSLAG:", "GESTOPT:"))), None)
    champ = _mtime_ms(models / f"lightgbm_all_{_TRAINING_RULE}.txt")
    return ([_line(f"Latest core Training report {_day(_mtime_ms(round_))}: {_english(said) if said else 'no verdict'}" if round_
                   else "no learning round yet"),
             _line(f"Training champion ({_TRAINING_RULE}) since {_day(champ)}" if champ else "Training champion: not recorded yet")],
            ([f"Last test ({test.name}):"] + _test_lines(test) if test else []), _mtime_ms(round_) or _mtime_ms(test))


FLOW_SHOWN_MS = 20 * 60_000   # signals of this long ago still go round the picture's list
_SHORT = lambda iid: str(iid or "").split("-")[0]  # noqa: E731


def _new_input_line(inputs: Any) -> Dict[str, Any]:
    """Premium, options volatility, the 1% book and OKX listing age. Green only when the last signal carried them."""
    keys = (("premium_bps", "premium"), ("dvol", "DVOL"), ("book_imb_1", "1% book"), ("days_listed", "listings"))
    if not isinstance(inputs, dict) or not inputs:
        return _line("Premium, DVOL, 1% book and listings: waiting for a signal", tone="warn")
    missing = [label for key, label in keys if inputs.get(key) is None]
    if missing:
        return _line("Premium, DVOL, 1% book and listings: waiting (" + ", ".join(missing) + " unknown on the last signal)",
                     tone="warn")
    return _line("Premium, DVOL, 1% book and listings: read on the last signal", tone="ok")


def _account_status_lines(board: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The new Demo strategies, their exits, and the unproven model accounts. Yellow until one is proven."""
    accounts = [a for a in (board or {}).get("accounts") or [] if isinstance(a, dict)]
    lines = []
    for key, label in (("squeeze", "Squeeze"), ("funding_div", "Funding divergence"),
                       ("meanrev_trend", "Mean reversion with the trend"),
                       ("mtf_momentum", "Multi-timeframe momentum")):
        n = sum(1 for a in accounts if a.get("strategy") == key)
        lines.append(_line(f"{label}: unproven, own exits, {n} Demo account" + ("" if n == 1 else "s") if n
                           else f"{label}: waiting for its Demo account", tone="warn"))
    adaptive = any("adaptive" in str(a.get("name") or "").lower() for a in accounts)
    opposite = any("opposite" in str(a.get("name") or "").lower() for a in accounts)
    lines.append(_line("Adaptive exit: unproven" if adaptive else "Adaptive exit: waiting for its Demo account", tone="warn"))
    lines.append(_line("Opposite-signal exit: unproven" if opposite
                       else "Opposite-signal exit: waiting for its Demo account", tone="warn"))
    named = {k for k, _ in (("squeeze", ""), ("funding_div", ""), ("meanrev_trend", ""), ("mtf_momentum", ""))}
    n = sum(1 for a in accounts if (a.get("label") == "unproven" or a.get("unproven"))
            and a.get("strategy") not in named and "adaptive" not in str(a.get("name") or "").lower()
            and "opposite" not in str(a.get("name") or "").lower())
    lines.append(_line(f"Challenger model accounts: {n} unproven" if n else "Challenger model accounts: waiting",
                       tone="warn"))
    return lines


def _model_status_lines(models: Path, now: int) -> List[Dict[str, Any]]:
    """Optuna stays in the round. The blend stays yellow until an exam passes it. Agents stay on their own lines."""
    tuned = _newest(models / "tuned", "params_*.json")
    optuna = _part("Optuna tuning, still in the round", models.parent / "tools" / "tune.py", _mtime_ms(tuned),
                   FRESH_S["round"], now)
    return [optuna]


def _tag_input_source(blocks: List[Dict[str, Any]], inputs: Any) -> None:
    line = _new_input_line(inputs)
    for b in blocks:
        if b["id"] == "market_data":
            b.setdefault("sources", []).append(
                {"id": "new_inputs", "name": "Premium, DVOL, book, listings", "kind": "data", "ts_ms": None,
                 "summary": line["text"], "details": [line["text"]]})


def _flow_via(e: Dict[str, Any]) -> List[str]:
    """Which new map parts this recorded event actually used. The page lights only these."""
    strategy = str(e.get("strategy") or "")
    reason = str(e.get("reason") or "").lower()
    text = f"{strategy} {reason}"
    via = []
    if strategy in _OWN_EXIT:
        via.append("new_strategy")
    if any(word in text for word in ("unproven", "adaptive", "opposite")):
        via.append("challenger")
    if any(e.get(key) is not None for key in ("premium_bps", "dvol", "book_imb_1", "days_listed")):
        via.append("new_inputs")
    return via


def _flows(ev: List[Dict[str, Any]], env: str, now: int) -> List[Dict[str, Any]]:
    """What went from engine to engine in the last FLOW_SHOWN_MS, oldest first."""
    return [f for f in _all_flows(ev, env) if now - f["ts_ms"] <= FLOW_SHOWN_MS][-40:]


def _all_flows(ev: List[Dict[str, Any]], env: str) -> List[Dict[str, Any]]:
    """Every handoff in the log's tail, oldest first: {"id", "ts_ms", "edges": [[from, to]], "label", "kind": pass, reject
    or info}. A scan counts once (its newest), or it would drown every signal."""
    signal = ([["strategy", "ai_decision"], ["online_learning", "ai_decision"]] if env == "demo" else
              [["strategy", "ai_decision"], ["market_regime", "ai_decision"], ["forecast", "ai_decision"],
               ["prediction", "ai_decision"]])
    out, scan, seen = [], None, {}   # seen: signal id -> its coin, for the lines that name only the signal (Live)
    for e in ev:
        ts, mod, name = int(e.get("ts_ms") or 0), e.get("module"), e.get("event")
        coin = f"{_SHORT(e.get('inst_id'))} {e.get('action') or ''}".strip()
        if mod == "ANALYST" and e.get("ref") and coin:
            seen[e["ref"]] = coin
        coin = coin or seen.get(e.get("ref")) or seen.get(e.get("signal_id")) or ""
        if mod == "SCANNER" and name == "scan_done":
            scan = (ts, [["market_data", "strategy"]], f"scan of {e.get('scanned') or '?'} coins", "info")
            continue
        if mod == "ANALYST" and name == ("signal" if env == "demo" else "model_decision"):
            f = (signal, f"signal {coin}", "info")
        elif mod == "RISK" and name in ("approve", "veto"):
            f = ([["risk", "ai_decision"]], f"{coin + ': ' if coin else ''}{'approved' if name == 'approve' else 'refused: ' + str(e.get('reason') or '')[:60]}",
                 "pass" if name == "approve" else "reject")
        elif mod == "EXECUTOR" and name in ("order_placed", "fill_filled", "order_canceled"):
            f = ([["ai_decision", "execution"]], f"{coin + ': ' if coin else ''}{name.split('_')[1].replace('placed', 'order sent')}",
                 "reject" if name == "order_canceled" else "pass")
        elif mod == "RISK" and name in ("position_closed", "position_flat", "stop_hit", "take_profit"):
            f = ([["execution", "experience"]], f"{_SHORT(e.get('inst_id') or e.get('ref'))}: "
                 + {"stop_hit": "stop hit", "take_profit": "target hit"}.get(name, "closed"), "info")
        else:
            continue
        out.append({"id": f"{ts}:{mod}:{name}:{e.get('inst_id') or e.get('ref') or ''}", "ts_ms": ts, "edges": f[0],
                    "label": f[1], "kind": f[2], "via": _flow_via(e)})
    if scan:
        out.append({"id": f"{scan[0]}:scan", "ts_ms": scan[0], "edges": scan[1], "label": scan[2], "kind": scan[3]})
    return sorted(out, key=lambda f: f["ts_ms"])


def _demo_arch(root: Path, now: int) -> tuple:
    """The paper lab's engines (tools/paper_lab.py: OKX's live prices, pretend money, nothing on OKX): what runs
    there, and what does not yet as under construction. (blocks, its log's tail)."""
    lab, train, models = root / "logs" / "paper_lab", root / "logs" / "training", root / "models"
    ev = _tail_jsonl(lab / "logs" / "demo" / "decisions.jsonl")
    since, when, today = _window(ev, now)
    count = lambda mod, *names: sum(e.get("module") == mod and e.get("event") in names for e in today)  # noqa: E731
    last_of = lambda mod: next((e.get("ts_ms") for e in reversed(ev) if e.get("module") == mod), None)  # noqa: E731
    board = _paper_lab(lab, now) or {}
    closed = _read_json(lab / "logs" / "demo" / "closed_trades.json")
    tot = (closed.get("totals") or [{}])[0]
    sc, accts, learned = _scanner(ev), _accounts(board), board.get("learned") or []
    old = _old_data(root / "data" / "klines")
    live_start = _last_start(root / "logs" / "live" / "decisions.jsonl")
    rows_log = lab / "signal_rows.jsonl"   # the whole row of inputs at every signal, as Live's signal_row
    rows = _tail_jsonl(rows_log, 2000)
    last = rows[-1] if rows else {}
    shown = {**{k: last.get(k) for k in ROW_SHOWN}, **(last.get("inputs") or {})} if last else {}
    blocks = []
    sources = [
        {"id": "okx", "name": "OKX live prices", "ts_ms": sc.get("scan_ts_ms"),
         "summary": f"{len(board.get('coins') or [])} coins: {', '.join(board.get('coins') or [])}" if board else "the paper lab has not run yet",
         "details": [f"{w['inst_id']} {w['strategy'] or ''}: {w['action'] or '-'}, " + (w["reason"] or "")[:90]
                     for w in sc["watchlist"][:60]]},
        {"id": "situation", "name": "Crowd and order book", "ts_ms": board.get("last_ms"),
         "summary": f"read at every signal: {len(learned)} situations so far",
         "details": [f"{x.get('strategy')} {x.get('side')}: {x.get('crowd')}, {x.get('book')}" for x in learned]},
        {"id": "binance_live", "name": "Binance live", "ts_ms": last.get("ts_ms"),
         "summary": f"{sum(v is not None for v in shown.values())} of {len(shown)} inputs known at the last signal"
         if last else "built, waiting for the first signal",
         "details": ([f"at {(last.get('action') or '').lower()} {last.get('inst_id')} {_hm(last.get('ts_ms'))}:"]
                     + [f"{k}: {'unknown' if v is None else v}" for k, v in shown.items()]) if last else []},
        {"id": "binance_old", "name": "Binance old data", "ts_ms": None,
         "summary": f"{len(old)} coins up to {max((m[-1] for m in old.values()), default='?')}: for training, not used here" if old else "no downloaded candles",
         "details": [f"{c}: {m[0]} to {m[-1]} ({len(m)} months)" for c, m in old.items()]}]
    blocks.append(_block("market_data", "Market Data Engine", "data", "works",
                         [_line(f"{len(sources)} sources: click one"), _line(f"OKX: {sources[0]['summary']}"),
                          _book_line(root, now), _flow_line(root, rows, rows_log, now),
                          *_signal_gap_lines(rows, rows_log, now),
                          _new_input_line(last),
                          _line("OKX stream: the lab's prices and 1m candles come from OKX's public stream; "
                                "a request only when it cannot vouch for them"),
                          *_tools(root, now, *DATA_TOOLS), *_day_files(root, now),
                          _btc_dominance_line(root, now)],
                         last_ms=sc.get("scan_ts_ms"), sources=sources))
    wild = _last_row(rows, rows_log, "btc_wild")
    more, why = _trend_wild(wild)
    blocks.append(_block("market_regime", "Market Regime Engine", "data", "observes",
                         [_line("the paper lab works out no regime"), _line("The BTC brake uses BTC's 4-hour move"),
                          *more, _part("BTC's 30-day trend and wild market", root / "live_inputs.py", wild.get("ts_ms"),
                                       FRESH_S["signal"], now)], why, [], wild.get("ts_ms"), regime=None))
    blocks.append(_block("strategy", "Strategy Engine", "data", "works",
                         [_best_line(accts) if board else _line("the paper lab has not run yet")]
                         + ([_line(f"{len(board.get('accounts') or [])} accounts, {{n}} positions open",
                                   len(board.get("positions") or []), "int")] if board else
                            [_line("Demo account and position counts: not recorded yet")])
                         + [_ready_line(root, now),
                            _line("Training's trend_long, trend_short and ema5, the opposite-signal close, the "
                                  "champion's own pair and auto_bodem twins of the model accounts run as unproven "
                                  "accounts, never Live"),
                            _line(f"Demo trades Training's coin list ({len(board.get('coins') or [])} coins), and "
                                  "Live copies those same coins; 1H, 15m and daily candles are read once each "
                                  "bar closes"),
                            _line("\"cmom fut 10x (unproven)\" holds Training's weekly CMOM basket (top 30% long, "
                                  "bottom 30% short on 21 days' return), rebalanced each Monday from 00:01 UTC; never Live")]
                         + _paper_experiment_lines(board) + _twin_lines(lab)
                         + _account_status_lines(board),
                         [f"{a.get('name')}: closed {p:+.2f}% · {a.get('trades', 0)} trades · {a.get('wins', 0)} won" for a, p in accts],
                         last_ms=board.get("last_ms")))
    fcs = _read_json(root / "state" / "live_state_forecasts.json")   # the model accounts read Live's forecasts
    coins = set(board.get("coins") or [])
    current = 0
    for inst, per in (fcs.get("forecasts") or {}).items():
        fc = per.get("15m") if isinstance(per, dict) else None
        if _SHORT(inst) in coins and isinstance(fc, dict) and not fc.get("error") and (_f(fc.get("target_ms")) or 0) > now:
            current += 1
    blocks.append(_block("forecast", "Forecast Engine", "data", "observes", [
        _line("Demo can read Live's saved TimesFM forecast for the current 15-minute candle"),
        _line(f"{current} current 15-minute forecast{'s' if current != 1 else ''} saved for Demo coins" if board and fcs else
              "Current Demo forecast coverage: not recorded yet")], last_ms=fcs.get("written_ms")))
    follows = [a for a in board.get("accounts") or [] if a.get("taken") is not None]   # the model accounts
    register, listed = _register(models)
    blocks.append(_block("prediction", "LightGBM Champion", "data", "works" if follows else "construction",
                         [_line((f"{len(follows)} paper account{' has' if len(follows) == 1 else 's have'} one-model counters"
                                 + (f"; {sum(1 for a in follows if a.get('label') == 'unproven')} unproven challenger"
                                    " accounts, never Live" if any(a.get("label") == "unproven" for a in follows) else ""))
                                if follows else "Demo one-model account decisions: not recorded yet"),
                          *[_line(f"No Demo account: {why}", tone="warn")   # a model Demo cannot run says why
                            for why in board.get("models_sitting_out") or []],
                          _line("LightGBM champion, learned exit choice and in-position exit timing"), *_model_status_lines(models, now),
                          _walk_line(train), _attribution_line(train), register,
                          *_tools(root, now, "tools/train_all_strategies.py", "dashboard/b406_api.py",
                                  "engine/market/input_registry.py", "engine/learning/learned_loop.py",
                                  "engine/learning/exit_choice.py", "engine/learning/exit_timing.py")],
                         [f"{a.get('name')}: {a.get('taken') or 0} signals taken, {a.get('left') or 0} left" for a in follows]
                         + listed))
    takes = sum(x.get("smart") == "takes" for x in learned)
    leaves = sum(x.get("smart") == "skips" for x in learned)
    blocks.append(_block("online_learning", "Drift Watch", "learning", "works", [
        _line("The smart account learns per situation"),
        _line(f"{len(learned)} situations: {takes} it takes, {leaves} it leaves, {len(learned) - takes - leaves} still learning")]
        + _adwin_lines(train, "paper") + [_line("Drift watch: live results against what the champion expected"),
                                          *_tools(root, now, "tools/drift_watch.py")],
        [f"{x.get('strategy')} {x.get('side')} · {x.get('crowd')} · {x.get('book')}: {x.get('n')} trades, "
         f"{(_f(x.get('avg')) or 0):+.2f}% each, {x.get('smart')}" for x in learned],
        [], board.get("last_ms")))
    sig = [e for e in today if e.get("module") == "ANALYST" and e.get("event") == "signal"]
    ok, no = count("RISK", "approve"), count("RISK", "veto")
    blocks.append(_block("ai_decision", "AI Decision Engine", "decision", "works", [
        _line("The smart account takes or leaves each signal by what it learned"),
        _line(f"Signals {when}: {len(sig)} seen, {{n}} taken by an account", ok, "int")],
        [f"{_hm(e.get('ts_ms'))} {_SHORT(e.get('inst_id'))}: {e.get('reason')}" for e in
         [x for x in today if x.get("module") == "RISK" and x.get("event") in ("approve", "veto")][-8:][::-1]],
        [], (sig[-1] if sig else {}).get("ts_ms"),
        actions=[{"label": "Take", "n": ok}, {"label": "Skip", "n": no}, {"label": "Hold", "n": None}, {"label": "Close", "n": None}]))
    blocks.append(_block("risk", "Independent Risk Engine", "risk", "works", [
        _line("Paper stops and targets are tracked per position when applicable"),
        _line("After a price gap, Demo checks missed minute candles when available"),
        _line(f"{when.capitalize()}: {count('RISK', 'stop_hit')} stops, {count('RISK', 'take_profit')} targets hit"),
        _line(f"{no} logged paper vetoes {when}"), *_check_lines(root),
        _line("A stop on the exchange, the technical pause and the daily loss limit: only in Live")],
        [f"{_hm(e.get('ts_ms'))} {_SHORT(e.get('inst_id'))}: {e.get('reason')}" for e in
         [x for x in today if x.get("module") == "RISK" and x.get("event") == "veto"][-8:][::-1]],
        [], last_of("RISK")))
    limit = [a for a in board.get("accounts") or [] if a.get("placed") is not None]
    blocks.append(_block("execution", "Smart Execution Engine", "execution", "works", [
        _line(f"{when.capitalize()}: {{n}} paper entry orders", count("EXECUTOR", "order_placed"), "int"),
        _line(f"{count('EXECUTOR', 'fill_filled', 'partial_fill')} fill events (entries and exits), "
              f"{count('EXECUTOR', 'order_canceled')} limit orders cancelled"),
        _line(f"{len(limit)} Demo accounts report limit-order counters" if board else
              "Demo limit-order accounts: not recorded yet"),
        _built_lines(root, now)[0]],
        [f"{a.get('name')}: {a.get('filled') or 0} of {a.get('placed')} limit orders filled" for a in limit],
        [], last_of("EXECUTOR")))
    blocks.append(_block("experience", "Experience Database", "learning", "works", [
        _line("{n} closed paper trades", tot.get("trades_closed"), "int") if tot.get("trades_closed") is not None
        else _line("no closed paper trades yet"),   # the count only: never all accounts' money added up
        _part("Inputs kept with Demo decision time; paper accounts choose their strategy and exit per model",
              root / "tools" / "paper_lab.py",
              last.get("ts_ms"), FRESH_S["signal"], now),
        _part("Demo book checkpoints", root / "tools" / "paper_book.py",
              _mtime_ms(lab / "lab.sqlite3"), FRESH_S["book"], now),
        _line(_joined(train)),   # how many stored trades have their inputs
        _line(_gap(train)),   # paper against Live on the same signals
        *_tools(root, now, "tools/experience.py", "tools/live_mirror.py", "tools/live_shadow.py",
                "tools/live_routing.py", "tools/signal_trace.py", "tools/b240_follow.py"),
        _line("Durable state writes and journal recovery")],
        [f"{_hm(r.get('close_ms'))} {_SHORT(r.get('inst_id'))} {r.get('direction')}: net {(_f(r.get('net')) or 0):+.2f}"
         for r in (closed.get("rows") or [])[:8]],   # the lab writes them newest first
        [], closed.get("synced_ms")))
    lines, details, at = _champion(train, models)
    blocks.append(_block("learning", "Learning Loop", "learning", "works",
                         [*lines, *_round_lines(root, now), *_exam_lines(train), _manifest_line(root, train), _built_lines(root, now)[1],
                          *_tools(root, now, *LEARNING_TOOLS)], details,
                         [], at))
    _tag_input_source(blocks, last)
    _with_sources(blocks, lambda: _demo_sources(root, ev, rows, board, closed, fcs, live_start.get("exit_rule")))
    return blocks, ev


LOG_SHOWN = 10   # lines in an engine's sub-panel log, newest first


def _plain(l: Dict[str, Any]) -> str:
    """A _line's text with its number filled in, for a sub-panel log."""
    n, f = l.get("n"), l.get("fmt")
    said = "—" if n is None else f"{n:+.2f}%" if f == "pct" else f"{int(n):,}" if f == "int" else f"{n:+.2f}" if f == "num" else str(n)
    return str(l.get("text", "")).replace("{n}", said)


def _sub(sid: str, name: str, kind: str, rows: Iterable[Dict[str, Any]] = (), line=None, summary: str = "",
         extra: Iterable[Any] = ()) -> Optional[Dict[str, Any]]:
    """one sub-panel of an engine (as the Market Data Engine's sources): its newest LOG_SHOWN lines of the log's
    tail, newest first, and lines from files the page already reads (extra). kind gives its colour: data, strategy,
    model, risk, execution or check. None when it has nothing: a part without data is not shown. a line of extra
    that has a tone keeps it ({text, tone}), so a silent or waiting part shows in its colour here too."""
    rows = list(rows)
    extra = [_toned(x) if isinstance(x, dict) else x for x in extra]
    say = line or (lambda e: (f"{e['inst_id']}: " if e.get("inst_id") else "") + _summary(e))
    details = [f"{_hm(e.get('ts_ms'))} {say(e)}" for e in rows[-LOG_SHOWN:][::-1]] + \
              [({"text": _plain(x), "tone": x["tone"]} if x.get("tone") else _plain(x)) if isinstance(x, dict) else str(x)
               for x in extra]
    if not details:
        return None
    return {"id": sid, "name": name, "kind": kind, "ts_ms": rows[-1].get("ts_ms") if rows else None,
            "summary": summary or (f"{len(rows)} in the log's tail" if rows else "from its report"), "details": details}


def _regime_subs(rows: List[Dict[str, Any]], train: Path, side_name: str) -> List[Optional[Dict[str, Any]]]:
    """the Market Regime Engine's parts, from this page's own signal rows ("Live" or "paper")."""
    side = lambda e: 1 if e.get("action") == "LONG" else -1  # noqa: E731
    return [_sub("btc30", "BTC 30-day trend", "data", [e for e in rows if _f(e.get("btc_30d_pct")) is not None],
                 lambda e: f"{e.get('inst_id')}: BTC {side(e) * float(e['btc_30d_pct']):+.1f}% over 30 days"),
            _sub("wild", "Wild-market warning", "data", [e for e in rows if _f(e.get("btc_wild")) is not None],
                 lambda e: f"BTC moves {float(e['btc_wild']):.1f}x its normal" + (" (unusually wild)" if float(e["btc_wild"]) >= WILD_AT else "")),
            _sub("adwin", "Drift (ADWIN)", "check", extra=_adwin_lines(train, side_name))]


def live_reason(root: Path, reason: Optional[str]) -> Optional[str]:
    """The scheduler's last wait reason, unless a round runs now: its checkpoint reads to the planner as one to resume."""
    import runlock
    st = training_summary_state(root / "state" / "auto_train.json")
    lock = root / "state" / "training.lock"
    if st.get("state") not in ("running", "publishing") or not lock.exists() or not runlock.is_locked(lock):
        return reason
    from dashboard.compass_steps import words
    return f"Running · {words(st['step'])[0] if st.get('step') else 'starting'}"   # the same words as on the Scoreboard


def _learning_subs(root: Path, side_name: str) -> Dict[str, List[Optional[Dict[str, Any]]]]:
    """the parts of Online Learning and the Continuous Learning Engine: the training is one, for both pages."""
    train, models = root / "logs" / "training", root / "models"
    st = training_summary_state(root / "state" / "auto_train.json")
    poll = read_poll(root)
    observation = poll.get("observation") or {}
    observed = _f(poll.get("observed_s"))
    next_s = _f(observation.get("next_eligible_s"))
    activity = ([f"Last scheduler check at {_hms(int(observed * 1000))}. {live_reason(root, observation.get('reason'))}",
                 f"Job receipts for this hour: {len(poll.get('completed') or [])}"] if observed else [])
    if next_s:
        activity.append(f"Next known eligibility at {_hm(int(next_s * 1000))}, subject to the Training lease.")
    return {
        "online_learning": [
            _sub("adwin_ol", "Drift watch", "check", extra=_adwin_lines(train, side_name))],
        "learning": [
            _sub("round", "Learning round", "check", extra=[
                (training_progress_line(root, st) if st.get("state") == "running"
                 else f"state {st.get('state')}, step {st.get('step') or '-'}")
                + (f", last round {_day(int(float(st['round_s']) * 1000))}" if st.get("round_s") else ""),
                "Automatic Training checks for eligible work every five minutes.", *activity] if st else activity),
            _sub("champion", "Champion test", "check", extra=_champion(train, models)[1]),
            _sub("walk", "Walk-forward and final exam", "check", extra=[_walk_line(train), *_exam_lines(train)]),
            _sub("tools", "Report tools", "check", extra=_tools(root, _now_ms(), *LEARNING_TOOLS))]}


def _forecast_rows(fcs: Dict[str, Any]) -> List[str]:
    """Live's saved TimesFM forecasts (state/live_state_forecasts.json), newest first, as sub-panel lines."""
    fc = sorted((f for per in (fcs.get("forecasts") or {}).values() if isinstance(per, dict) for f in per.values()
                 if isinstance(f, dict) and f.get("made_ms")), key=lambda f: f["made_ms"])
    return [f"{f.get('inst_id')} {f.get('bar')}: near {_px(f.get('close'))} (80% {_px(f.get('lo'))} to "
            f"{_px(f.get('hi'))}) at {_hm(f.get('target_ms'))}" for f in fc[-LOG_SHOWN:][::-1]]


def _demo_sources(root: Path, ev: List[Dict[str, Any]], rows: List[Dict[str, Any]], board: Dict[str, Any],
                  closed: Dict[str, Any], fcs: Dict[str, Any], rule: Optional[str]) -> Dict[str, List[Dict[str, Any]]]:
    """sub-panels on the Demo page, one per part the paper lab really uses, from its own log's
    tail, its signal rows, its board and its closed trades. A part that has nothing is left out, never made up. No
    panel adds the accounts' money together."""
    train, models = root / "logs" / "training", root / "models"
    on = lambda *names, mod=None: [e for e in ev if e.get("event") in names and (mod is None or e.get("module") == mod)]  # noqa: E731
    why = lambda e: f"{_SHORT(e.get('inst_id'))}: {e.get('reason') or ''}".removeprefix(": ")  # noqa: E731
    one = [e for e in on("model_decision") if isinstance((e.get("one_model") or {}).get("expected_bps"), (int, float))]
    plays = [e for e in ev if e.get("strategy") and e.get("event") in ("signal", "candidate")]
    told = on("approve", "veto", mod="RISK")   # an account took a signal, or its rule left it
    out = {
        "market_regime": _regime_subs(rows, train, "paper"),
        "strategy": [
            *[_sub(f"strat_{s}", s, "strategy", [e for e in plays if e["strategy"] == s],
                   lambda e: f"{_SHORT(e.get('inst_id'))} {e.get('action')}: {e.get('reason') or ''}")
              for s in sorted({e["strategy"] for e in plays})],
            _sub("smart", "Smart account", "strategy", [e for e in told if "smart" in str(e.get("reason"))], why),
            _sub("new_strategy", "New strategies and exits", "strategy", extra=_account_status_lines(board))],
        "forecast": [_sub("timesfm", "TimesFM (Live's forecasts, read only)", "model", extra=_forecast_rows(fcs))],
        "prediction": [
            _sub("one_model", "The one model", "model", one,
                 lambda e: f"{_SHORT(e.get('inst_id'))} {e.get('action')}: expects {e['one_model']['expected_bps'] / 100:+.2f}% after costs"),
            _sub("followers", "Accounts that follow the model", "model", extra=[
                f"{a.get('name')}: {a.get('taken') or 0} signals taken, {a.get('left') or 0} left"
                for a in board.get("accounts") or [] if a.get("taken") is not None]),
            _sub("exit_choice", "Learned exit choice", "model"),
            _sub("exit_timing", "Exit timing in position", "model")],
        "ai_decision": [
            _sub("taken", "Signals taken", "strategy", on("approve", mod="RISK"), why),
            _sub("left", "Signals left by a rule", "strategy", on("veto", mod="RISK"), why),
            _sub("veto", "The one model's word", "model", one,
                 lambda e: f"{_SHORT(e.get('inst_id'))} {e.get('action')}: its accounts "
                           f"{'take it' if e['one_model']['expected_bps'] > 0 else 'leave it'}")],
        "risk": [
            _sub("stops", "Paper stops hit", "risk", on("stop_hit", mod="RISK"), why),
            _sub("targets", "Targets and time exits", "risk", on("take_profit", "time_exit", mod="RISK"), why),
            _sub("checks", "Checks that run by themselves", "check", extra=_check_lines(root))],
        "execution": [
            _sub("entries", "Paper entries", "execution", on("order_placed", mod="EXECUTOR"), why),
            _sub("fills", "Fills", "execution", [e for e in ev if e.get("module") == "EXECUTOR"
                                                 and str(e.get("event")).startswith(("fill", "partial"))]),
            _sub("cancels", "Limit orders cancelled", "execution", on("order_canceled", mod="EXECUTOR"), why),
            _sub("closes", "Closes", "execution", on("position_closed", mod="RISK"), lambda e: str(e.get("reason") or "closed"))],
        "experience": [
            _sub("paper", "Paper trades", "data", extra=[
                " ".join(f"{_hm(r.get('close_ms'))} {r.get('exit_rule') or ''} {_SHORT(r.get('inst_id'))} {r.get('direction')}: "
                         f"net {_f(r.get('net')) or 0:+.2f} {r.get('ccy') or ''}".split())
                for r in (closed.get("rows") or [])[:LOG_SHOWN]]),
            _sub("inputs", "Inputs kept at every signal", "data", rows,
                 lambda e: f"{_SHORT(e.get('inst_id'))} {e.get('action')}: "
                           f"{sum(v is not None for v in (e.get('inputs') or {}).values())} of {len(e.get('inputs') or {})} inputs known"),
            _sub("learn", "The learn table (shared store)", "data", extra=[
                f"{k}: {v}" for k, v in (_read_json(train / "experience.json").get("trades") or {}).items()])],
        **_learning_subs(root, "paper"),
    }
    return {k: [s for s in v if s] for k, v in out.items()}


def _with_sources(blocks: List[Dict[str, Any]], make) -> None:
    """put each engine's sub-panels on its block; a fault here never takes the map with it."""
    try:
        subs = make()
        for b in blocks:
            if b["id"] == "market_data":
                for s in b.get("sources") or []:
                    s.setdefault("kind", "data")
            elif subs.get(b["id"]):
                b["sources"] = subs[b["id"]]
    except Exception as e:  # noqa: BLE001
        blocks[-1]["details"] = list(blocks[-1]["details"]) + [f"sub-panels could not be made: {type(e).__name__}: {e}"[:200]]


def _live_sources(root: Path, ev: List[Dict[str, Any]], closed: Dict[str, Any], board: Dict[str, Any],
                  fcs: Dict[str, Any], rule: Optional[str]) -> Dict[str, List[Dict[str, Any]]]:
    """every Live engine's own sub-panels, one per part it really uses, from the log's tail and
    the small files the page already reads. A part that has nothing is left out, never made up."""
    from risk import technical_fault
    train, models = root / "logs" / "training", root / "models"
    on = lambda *names, mod=None: [e for e in ev if e.get("event") in names and (mod is None or e.get("module") == mod)]  # noqa: E731
    rows = on("signal_row")
    one = [e for e in on("model_decision") if isinstance((e.get("one_model") or {}).get("expected_bps"), (int, float))]
    trades = [r for r in closed.get("rows") or [] if r.get("by_bot")][:LOG_SHOWN]
    c4 = (_read_json(root / "logs" / "checks" / "checks.json").get("checks") or {}).get("C4") or {}
    out = {
        "market_regime": _regime_subs(rows, train, "Live"),
        "strategy": [
            *[_sub(f"strat_{s}", s, "strategy", [e for e in rows + on("candidate", mod="SCANNER") if e.get("strategy") == s],
                   lambda e: f"{e.get('inst_id')} {e.get('action')}: {e.get('outcome') or e.get('reason') or ''}")
              for s in sorted({e.get("strategy") for e in rows + on("candidate", mod="SCANNER") if e.get("strategy")})],
            _sub("smart", "Smart filter", "strategy", on("smart_filter_skip")),
            _sub("new_strategy", "New strategies and exits", "strategy", extra=_account_status_lines(board))],
        "forecast": [
            _sub("timesfm", "TimesFM", "model", on("timesfm_forecast", "timesfm_error"),
                 extra=[] if on("timesfm_forecast") else _forecast_rows(fcs))],
        "prediction": [
            _sub("one_model", "The one model", "model", one,
                 lambda e: f"{e.get('inst_id')} {e.get('action')}: expects {e['one_model']['expected_bps'] / 100:+.2f}% after costs"),
            _sub("lightgbm", "LightGBM entry model", "model", [e for e in on("model_decision") if e.get("lightgbm")]),
            _sub("exit_choice", "Learned exit choice", "model"),
            _sub("exit_timing", "Exit timing in position", "model")],
        "ai_decision": [
            _sub("veto", "The one model's veto", "model", one,
                 lambda e: f"{e.get('inst_id')} {e.get('action')}: would {'let it through' if e['one_model']['expected_bps'] > 0 else 'stop it'}"),
            _sub("smart_ai", "Smart filter", "strategy", on("smart_filter_skip")),
            _sub("guard", "Model guard", "check", on("model_guard_off"))],
        "risk": [
            _sub("stops", "Stops on OKX", "risk", [e for e in ev if e.get("module") == "RISK" and str(e.get("event")).startswith("stop_")],
                 extra=[f"Stop check C4: {c4.get('line')}"] if c4 else []),
            _sub("vetoes", "Risk vetoes", "risk", on("veto", mod="RISK")),
            _sub("limits", "Daily loss and drawdown", "risk", on("equity", mod="LOGGER"),
                 lambda e: f"equity {_f(e.get('equity')) or 0:,.2f}, drawdown {(_f(e.get('drawdown')) or 0) * 100:.1f}%"),
            _sub("pause", "Technical pause (kill switch)", "risk", [e for e in ev if technical_fault(e)],
                 lambda e: str(technical_fault(e)))],
        "execution": [
            _sub("entries", "Entries", "execution", [e for e in ev if e.get("module") == "EXECUTOR"
                                                     and str(e.get("event")).startswith("order_") and "close" not in str(e.get("event"))]),
            _sub("fills", "Fills", "execution", [e for e in ev if e.get("module") == "EXECUTOR" and str(e.get("event")).startswith(("fill", "partial"))]),
            _sub("closes", "Closes and exit reasons", "execution", on("close_sent", "position_flat", "time_exit", "take_profit", "stop_breached", mod="RISK"),
                 lambda e: f"{e.get('event').replace('_', ' ')}" + (f": {e.get('close_reason') or e.get('closed_by') or e.get('reason')}"
                                                                     if e.get('close_reason') or e.get('closed_by') or e.get('reason') else ""))],
        "experience": [
            _sub("live_trades", "Live trades", "data", extra=[
                f"{_hm(r.get('close_ms'))} {r.get('inst_id')} {r.get('direction')}: net {_f(r.get('net')) or 0:+.2f} {r.get('ccy') or ''}"
                + (f", {r['exit_reason']}" if r.get("exit_reason") else "") for r in trades],
                 summary=f"{len(closed.get('rows') or [])} closed trades read" if closed.get("rows") else ""),
            _sub("paper", "Paper trades", "data", extra=[
                f"{a.get('name')}: {a.get('trades', 0)} trades, {a.get('net_closed') or 0:+.2f}" for a in (board.get("accounts") or [])[:LOG_SHOWN]]),
            _sub("learn", "The learn table (shared store)", "data", extra=[
                f"{k}: {v}" for k, v in (_read_json(train / "experience.json").get("trades") or {}).items()])],
        **_learning_subs(root, "Live"),
    }
    return {k: [s for s in v if s] for k, v in out.items()}


def _live_arch(root: Path, now: int) -> tuple:
    """The Live bot's engines: (blocks, its log's tail)."""
    from risk import TECH_PAUSE_S, technical_fault   # the bot's own list of technical faults
    train, models, live = root / "logs" / "training", root / "models", root / "logs" / "live"
    log = live / "decisions.jsonl"
    ev = _tail_jsonl(log)
    start = next((e for e in reversed(ev) if e.get("module") == "RUNNER" and e.get("event") == "start"), None) \
        or (_last_start(log) if ev else {})
    rule = start.get("exit_rule")
    since, when, today = _window(ev, now)
    count = lambda mod, *names: sum(e.get("module") == mod and e.get("event") in names for e in today)  # noqa: E731
    last_of = lambda mod: next((e.get("ts_ms") for e in reversed(ev) if e.get("module") == mod), None)  # noqa: E731
    desk = _read_json(root / "state" / "live_state.json")
    fcs = _read_json(root / "state" / "live_state_forecasts.json")
    mdir = root / "state" / "live_state_markets"
    markets = [_read_json(p) for p in sorted(mdir.glob("*.json"))] if mdir.is_dir() else []
    board = _paper_lab(root / "logs" / "paper_lab", now) or {}
    closed = _read_json(live / "closed_trades.json")
    modes = fcs.get("modes") or {}
    blocks = []

    # Market Data Engine: the sources, each a button
    sc = _scanner(ev, live)
    inp = next((e for e in reversed(ev) if e.get("event") == "model_decision"
                and ((e.get("lightgbm") or {}).get("inputs"))), None)
    row = next((e for e in reversed(ev) if e.get("event") == "signal_row" and isinstance(e.get("inputs"), dict)), None)
    err = next((e for e in reversed(ev) if e.get("event") == "live_inputs_error"), None)
    old = _old_data(root / "data" / "klines")
    newest = max((m[-1] for m in old.values()), default=None)
    sources = [
        {"id": "okx", "name": "OKX live", "ts_ms": sc.get("scan_ts_ms"),
         "summary": f"{sc.get('scanned') or len(sc['watchlist'])} coins in the last scan" if sc.get("scan_id") else "no scan in the log yet",
         "details": [f"{w['inst_id']}: {w['action'] or '-'} {w['strategy'] or ''}, "
                     + ("passed" if w["qualified"] else ", ".join(w["reject_codes"]) or (w["reason"] or "")[:90])
                     for w in sc["watchlist"][:60]]},
        {"id": "binance_live", "name": "Binance live", "ts_ms": (row or inp or {}).get("ts_ms"),
         "summary": (f"{sum(v is not None for v in row['inputs'].values())} of {len(row['inputs'])} inputs known at the last signal"
                     if row else f"{len(inp['lightgbm']['inputs'])} inputs at the last signal" if inp else "not used in the log's tail"),
         "details": ([f"at {(row.get('action') or '').lower()} {row.get('inst_id')} {_hm(row.get('ts_ms'))}:"]
                     + [f"{k}: {v}" for k, v in row["inputs"].items() if v is not None] if row else
                     [f"at {(inp.get('action') or '').lower()} {inp.get('inst_id')} {_hm(inp.get('ts_ms'))}:"]
                     + [f"{k}: {v}" for k, v in inp["lightgbm"]["inputs"].items()] if inp else [])
         + ([f"last problem {_hm(err.get('ts_ms'))}: {err.get('message')}"] if err else [])},
        {"id": "binance_old", "name": "Binance old data", "ts_ms": None,
         "summary": f"{len(old)} coins up to {newest}" if old else "no downloaded candles",
         "details": [f"{c}: {m[0]} to {m[-1]} ({len(m)} months)" for c, m in old.items()]},
    ]
    cover, red, wrote = _coverage(root, now)   # every downloaded source, red when empty or too old
    current = sum(row["tone"] == "ok" for row in cover)
    sources.append({"id": "coverage", "name": "Data coverage", "ts_ms": wrote,
                    "summary": f"{len(cover)} sources, {red} red" if red else f"{current} of {len(cover)} sources up to date",
                    "details": cover})
    blocks.append(_block("market_data", "Market Data Engine", "data", "works",
                         [_line(f"{len(sources)} sources: click one"), _line(f"OKX: {sources[0]['summary']}"),
                          _line(f"Data coverage: {current} of {len(cover)} sources up to date",
                                tone="bad" if red else "ok" if current == len(cover) else None),
                          _book_line(root, now), _flow_line(root, ev, log, now), _stream_line(ev),
                          *_signal_gap_lines(ev, log, now),
                          _new_input_line(row or {}),
                          *_tools(root, now, *DATA_TOOLS), *_day_files(root, now),
                          _btc_dominance_line(root, now)],
                         last_ms=sc.get("scan_ts_ms"), sources=sources))

    # Market Regime Engine: BTC's move as last logged at a signal; the label is for the screen only
    dec = _last_decision(ev, log)
    if dec:
        d = 1 if dec.get("action") == "LONG" else -1   # the one model's inputs lean towards the trade: turn them back
        inputs = dec["one_model"]["inputs"]
        move_4h = _f(inputs.get("btc_4h_pct"))
        h4 = d * move_4h if move_4h is not None else None
        h24 = d * float(inputs["btc_24h_pct"])
        regime = "bullish" if h24 >= REGIME_PCT else "bearish" if h24 <= -REGIME_PCT else "sideways"
        lines = [_line(f"{regime.upper()} on BTC's 24 h move"), _line("BTC 24 h {n}", h24, "pct"),
                 _line("BTC 4 h {n}", h4, "pct") if h4 is not None else _line("BTC 4 h: not recorded yet"),
                 _line(f"as logged {_day(dec.get('ts_ms'))}")]
        details = [f"BTC moved {h24:+.2f}% over 24 hours, as the bot logged it at the "
                   f"{dec.get('action')} signal on {dec.get('inst_id')} at {_day(dec.get('ts_ms'))}.",
                   f"Bullish from +{REGIME_PCT:g}% over 24 hours, bearish from -{REGIME_PCT:g}%, else sideways.",
                   "The bot itself works out no regime: this label is only for the screen."]
    else:
        regime, lines, details = None, [_line("BTC 24 h at a signal: not recorded yet")], []
    row = _last_row(ev, log, "btc_wild")
    more, why = _trend_wild(row)
    lines = lines + more + [_part("BTC's 30-day trend and wild market", root / "live_inputs.py", row.get("ts_ms"),
                                  FRESH_S["signal"], now)]
    blocks.append(_block("market_regime", "Market Regime Engine", "data", "observes", lines, details + why, [],
                         (dec or {}).get("ts_ms"), regime=regime))

    # Strategy Engine: the paper lab per account (never all of them added up), and Live's own closed trades
    accts = _accounts(board)
    used = sorted({w["strategy"] for w in sc["watchlist"] if w.get("strategy")}
                  or ({(dec.get("one_model") or {}).get("strategy")} - {None} if dec else set()))
    tot = (closed.get("totals") or [{}])[0]
    rows = [r for r in closed.get("rows") or [] if r.get("fully_closed") is not False]
    lines = [_best_line(accts) if board else _line("the paper lab has not run yet")]
    lines.append(_line(f"Live uses {', '.join(used)}" if used else "Live's strategy is not in the log's tail"))
    if tot.get("trades_closed") is not None:
        lines.append(_line(f"Live: {tot['trades_closed']} closed, {sum((_f(r.get('net')) or 0) > 0 for r in rows)} won, "
                           f"net {{n}} {tot.get('ccy') or ''}".rstrip(), tot.get("net_closed"), "num",
                           "ok" if (_f(tot.get("net_closed")) or 0) > 0 else "bad"))
    lines.append(_ready_line(root, now))
    lines.extend(_paper_experiment_lines(board))
    lines.extend(_account_status_lines(board))
    acc = [w for w in sc.get("watchlist") or [] if w.get("strategy") == "accel"]
    if acc:   # accel's volume comes from Binance; a coin without it gives no accel signal
        lines.append(_line(f"Accel volume from Binance: {sum('no volume baseline' in (w.get('reason') or '') for w in acc)} "
                           f"of {len(acc)} coins without it in the last scan; the newest minute is read about 5 s after "
                           "it closed, while Binance may still add to it for up to 6 s, so it can read a bit low "
                           "(fewer accel signals than the replay, never more)"))
    blocks.append(_block("strategy", "Strategy Engine", "data", "works", lines,
                         [f"{a.get('name')}: closed {p:+.2f}% · {a.get('trades', 0)} trades · {a.get('wins', 0)} won"
                          for a, p in accts], last_ms=board.get("last_ms")))

    # Forecast Engine: TimesFM
    fc = [f for per in (fcs.get("forecasts") or {}).values() if isinstance(per, dict)
          for f in per.values() if isinstance(f, dict) and f.get("made_ms")]
    top = max(fc, key=lambda f: f["made_ms"]) if fc else None
    mode = modes.get("timesfm")
    blocks.append(_block("forecast", "Forecast Engine", "data", "works" if mode == "assist" else "observes", [
        _line({"assist": "TimesFM mode: assist", "observe": "TimesFM only watches",
               "off": "TimesFM is off"}.get(mode, "TimesFM mode: not recorded yet")),
        _line("no training needed: it comes pre-trained"),
        _line(f"{len(fc)} saved forecasts, newest {_day(top['made_ms'])}" if top else "TimesFM forecasts: not recorded yet"),
        *_tools(root, now, "assist.py", "tools/add_timesfm.py")],
        ([f"Newest: {top.get('inst_id')} {top.get('bar')} candle closes near {_px(top.get('close'))} "
          f"(80% between {_px(top.get('lo'))} and {_px(top.get('hi'))}) at {_hm(top.get('target_ms'))}, made {_day(top['made_ms'])}"]
         if top else []) + ([f"Status: {(fcs.get('status') or {}).get('timesfm')}"] if (fcs.get("status") or {}).get("timesfm") else []),
        last_ms=(top or {}).get("made_ms")))

    # Prediction Engine: the two LightGBM models, by file name and date (and the one model's.json)
    table = _whole_table(train)
    lines, details = [], []
    for label, f, how in (("Entry model", models / f"lightgbm_entry_{rule}.txt", modes.get("lightgbm")),
                          ("One model", models / f"lightgbm_all_{rule}.txt", None)):
        at = _mtime_ms(f) if rule else None
        if at is None:
            lines.append(_line(f"{label}: no local artifact for Live rule {rule}" if rule else
                               f"{label}: Live rule not recorded yet", tone="warn"))
            continue
        mode_text = f", hub mode: {how}" if how else ""
        lines.append(_line(f"{label}: artifact for {rule} dated {_day(at)}{mode_text}"))
        if label == "Entry model":
            lines.append(_line("  Entry model trains separately on candles"))
        elif rule == _TRAINING_RULE and table is not None and (_mtime_ms(table) or 0) > at:
            kept = _round_kept(train, table, rule)
            lines.append(_line(f"  tested {_day(kept)} on the newest table: champion stays" if kept else
                               "  Newer trades table available; test result not recorded yet"))
    meta = _read_json(models / f"lightgbm_all_{rule}.json") if rule else {}
    if meta.get("table"):
        details.append(f"The one model learned from {meta['table']} ({(meta.get('period') or {}).get('from', '?')} to "
                       f"{(meta.get('period') or {}).get('to', '?')}), trained {meta.get('trained_at', '?')}.")
    test = _newest(train, "toets_*.txt")
    details += [f"Last test ({test.name}):"] + _test_lines(test) if test else []
    register, listed = _register(models)
    lines += [*[_line(f"No Demo account: {why}", tone="warn")   # also on Live's page, from Demo's board
                for why in board.get("models_sitting_out") or []],
              _line("LightGBM champion, learned exit choice and in-position exit timing"), *_model_status_lines(models, now), _walk_line(train),
              _attribution_line(train), register,
              *_tools(root, now, "tools/train_all_strategies.py")]
    details += listed
    switch, assisting = _pick_line(start)
    lines.insert(0, switch)
    blocks.append(_block("prediction", "LightGBM Champion", "data",
                         "works" if modes.get("lightgbm") == "assist" or assisting else "observes", lines, details,
                         [], (inp or {}).get("ts_ms")))

    # Online Learning: the drift watch's last verdict
    drift = _newest(train, "drift_*.txt")
    text = _head(drift)
    verdict = next((x.split(":", 1)[1].strip() for x in text if x.startswith("OORDEEL:")), None)
    blocks.append(_block("online_learning", "Drift Watch", "learning", "observes",
                         [_line(f"Drift watch {_day(_mtime_ms(drift))}: {verdict}" if verdict else "no drift report yet")]
                         + _adwin_lines(train, "Live") + [_line("Drift watch: live results against what the champion expected"),
                                                          _line("Learning per situation: only the paper lab's smart account"),
                                                          *_tools(root, now, "tools/drift_watch.py")],
                         [_english(x.strip()) for x in text if x.startswith(("  Model verwacht", "Naspeelbestand:"))],
                         [], _mtime_ms(drift)))

    # AI Decision Engine: nothing learned decides yet; the fixed rules do
    decs = [e for e in today if e.get("event") == "model_decision"]
    seen = [e for e in today if e.get("event") == "signal_row" and not e.get("fast")]   # every signal, also
    taken = count("EXECUTOR", "order_placed")                                         # one refused before the models
    shown = len(seen) or len(decs)
    blocks.append(_block("ai_decision", "AI Decision Engine", "decision", "observes", [
        _line(switch["text"]),
        _line(f"{when.capitalize()}: {shown} logged signals, {{n}} entry order{'s' if taken != 1 else ''}", taken, "int")],
        [f"{_hm(e.get('ts_ms'))} {e.get('inst_id')} {e.get('action')} {e.get('strategy') or ''}: {e.get('outcome') or '?'}"
         for e in seen[-8:][::-1]] or
        [f"{_hm(e.get('ts_ms'))} {e.get('inst_id')} {e.get('action')}: {e.get('decision')}"
         + (f", one model expects {e['one_model']['expected_bps'] / 100:+.2f}%"
            if isinstance((e.get("one_model") or {}).get("expected_bps"), (int, float)) else "")
         for e in decs[-8:][::-1]],
        [], ((seen or decs)[-1] if (seen or decs) else {}).get("ts_ms"),
        actions=[{"label": "Take", "n": taken}, {"label": "Skip", "n": None},
                 {"label": "Hold", "n": None}, {"label": "Close", "n": None}]))

    # Independent Risk Engine
    open_ = [m for m in markets if m.get("risk_position")]
    ok = sum(bool((m.get("stop") or {}).get("confirmed")) for m in open_)
    eq = next((e.get("equity") for e in reversed(ev) if e.get("module") == "LOGGER" and e.get("event") == "equity"), None)
    day0 = _f(desk.get("day_start_equity"))
    fault = next(((e, w) for e in reversed(ev) for w in [technical_fault(e)] if w), None)
    paused = bool(fault) and now - int(fault[0].get("ts_ms") or 0) < TECH_PAUSE_S * 1000
    lines = [_line(f"{ok} of {len(open_)} open positions in the latest saved market state have a confirmed stop"
                   if open_ else "No open positions in the latest saved market state" if markets else
                   "Live position and stop state: not recorded yet", tone=None if ok == len(open_) else "bad")]
    limit = _f(start.get("max_daily_loss_pct"))   # the bot writes it in its start line; never from settings.json
    if _f(eq) and day0:
        lines.append(_line("Today {n} of the account" + (f", limit -{limit * 100:g}%" if limit else ""),
                           (float(eq) / day0 - 1) * 100, "pct", "bad" if float(eq) < day0 else "ok"))
    elif limit:
        lines.append(_line(f"Daily loss limit -{limit * 100:g}%"))
    if not limit:   # Older start records can omit the limit.
        lines.append(_line("Daily loss limit: not recorded yet", tone="warn"))
    lines.append(_line(f"Technical pause: ON ({fault[1]}, {(now - fault[0]['ts_ms']) / 1000:.0f}s ago)" if paused
                       else "Technical pause: off", tone="bad" if paused else "ok"))
    failed = sum(e.get("event") == "monitor_error" and "positions read failed" in str(e.get("error")) for e in today)
    failures = "failure" if failed == 1 else "failures"
    lines.append(_line(f"OKX position list: {failed} logged read {failures} {when}" if failed else
                       "OKX position list: no read failures in the displayed log window", tone="warn" if failed else None))
    if desk.get("entry_block"):
        lines.append(_line(f"NOT opening new trades: {desk['entry_block']}", tone="bad"))
    lines += _check_lines(root)
    vetoes = [e for e in ev if e.get("module") == "RISK" and e.get("event") == "veto"]
    blocks.append(_block("risk", "Independent Risk Engine", "risk", "works", lines,
                         [f"{_hm(e.get('ts_ms'))} {e.get('inst_id') or ''}: {e.get('reason')}" for e in vetoes[-8:][::-1]],
                         [], last_of("RISK")))

    # Smart Execution Engine
    limit = [a for a in board.get("accounts") or [] if a.get("placed")]
    fill, tune = _built_lines(root, now)
    blocks.append(_block("execution", "Smart Execution Engine", "execution", "works", [
        _line(f"{when.capitalize()}: {{n}} entry orders", taken, "int"),
        _line(f"{count('EXECUTOR', 'fill_filled', 'partial_fill')} fills, {count('EXECUTOR', 'order_close_placed')} closes"),
        _line({"limit1": "Entries: post-only limit at the best bid/ask, cancelled after 1 min, at a stop or "
                         "restart, or while new entries are blocked",
               "limit5": "Entries: post-only limit at the best bid/ask, cancelled after 5 min, at a stop or "
                         "restart, or while new entries are blocked"}.get(
            start.get("entry"), "Entries: market orders" if start else "Live entry order type: not recorded yet")), fill],
        [f"{a.get('name')}: {a.get('filled') or 0} of {a.get('placed')} limit orders filled (paper lab)" for a in limit],
        [], last_of("EXECUTOR")))

    # Experience Database
    missed = _newest(train, "gemist_live_*.txt")
    text = _head(missed, 12)
    blocks.append(_block("experience", "Experience Database", "learning", "works", [
        _line("{n} closed Live trades kept", tot.get("trades_closed"), "int") if tot.get("trades_closed") is not None
        else _line("no closed trades read yet"),
        _part("Inputs of every signal kept, scan scheduled 35 s after the close, as Demo", root / "bot.py",
              _last_row(ev, log).get("ts_ms"), FRESH_S["signal"], now),
        _line(_joined(train)),   # how many stored trades have their inputs
        _line(_gap(train)),   # paper against Live on the same signals
        *_tools(root, now, "tools/missed_signals.py", "tools/experience.py", "tools/live_mirror.py", "tools/live_shadow.py",
                "tools/live_routing.py", "tools/signal_trace.py", "tools/b240_follow.py", "tools/live_copy.py"),
        _line("Durable state writes and journal recovery")],
        [_english(x.strip()) for x in text if x.startswith(("Live zag", "  Genomen door Live", "  Laten liggen"))],
        [], _mtime_ms(missed) or closed.get("synced_ms")))

    # Continuous Learning Engine
    lines, details, at = _champion(train, models)
    blocks.append(_block("learning", "Learning Loop", "learning", "works",
                         [*lines, *_round_lines(root, now), *_exam_lines(train), _manifest_line(root, train), tune, *_tools(root, now, *LEARNING_TOOLS)],
                         details, [], at))
    _tag_input_source(blocks, row or {})
    _with_sources(blocks, lambda: _live_sources(root, ev, closed, board, fcs, rule))
    return blocks, ev


def _desk_log(base: Path, env: str):
    st = _safe_settings(base)
    log_dir, env_sf = env_paths(base, st, env)
    events = _tail_jsonl(log_dir / "decisions.jsonl")

    # current run = everything since the last RUNNER.start
    start_idx = max((i for i, e in enumerate(events) if e.get("module") == "RUNNER" and e.get("event") == "start"),
                    default=0)
    run = events[start_idx:]
    start = run[0] if run and run[0].get("event") == "start" else _last_start(log_dir / "decisions.jsonl") if events else {}
    inst_id = start.get("inst_id") or st.get("instrument", {}).get("inst_id")
    return st, log_dir, env_sf, events, run, start, inst_id


def build_view(base_dir: Path | str = BASE_DIR, now_ms: Optional[int] = None, env: str = "demo",
               *, include_agents: bool = True, compact: bool = False) -> Dict[str, Any]:
    base = Path(base_dir)
    now = now_ms or _now_ms()
    env = env if env in ("demo", "live") else "demo"
    st, log_dir, env_sf, events, run, start, inst_id = _desk_log(base, env)
    mode = start.get("mode") or "unknown"
    stopped = any(e.get("module") == "RUNNER" and e.get("event") == "stopped" for e in run)

    sf = env_sf
    if mode in ("dry-run", "live-check"):
        sf = sf.with_name("dry_run_state.json")
    state = _strip_secrets(_read_json(sf))
    fcs = _forecasts(sf)
    from assist import modes_for   # this env's model modes as the next start will use them
    models = {"modes": modes_for(st, env), "running_modes": fcs.get("modes"), "status": fcs.get("status") or {},
              "written_ms": fcs.get("written_ms"), "forecasts": len(fcs.get("forecasts") or {})}

    last_ts = run[-1]["ts_ms"] if run else None
    interval = float(st.get("runtime", {}).get("signal_interval_s", 30))
    stale_after_ms = int(max(interval * 2.5, 60) * 1000)
    if not events:
        status = "no_data"
    elif stopped:
        status = "offline"
    elif now - last_ts > stale_after_ms * 4:
        status = "offline"
    elif now - last_ts > stale_after_ms:
        status = "stale"
    else:
        status = "live"

    feed = [{"ts_ms": e.get("ts_ms"), "module": e.get("module"), "event": e.get("event"),
             "summary": _summary(e)} for e in run[-60:] if e.get("module") in MODULES][::-1]

    # money
    eq_events = [e for e in events if e.get("module") == "LOGGER" and e.get("event") == "equity"]
    last_eq = eq_events[-1] if eq_events else {}
    equity_series = [[e["ts_ms"], e.get("equity")] for e in eq_events[-500:]]
    fees = sum(_f(e.get("fee")) or 0 for e in run if e.get("module") == "LOGGER" and e.get("event") == "fee")
    funding = sum(_f(e.get("amount")) or 0 for e in run if e.get("module") == "LOGGER" and e.get("event") == "funding")
    realized = sum(_f(e.get("realized_pnl")) or 0 for e in run if e.get("event") == "position_closed")

    # position & protection
    rp = state.get("risk_position") or None
    snap = next((e for e in reversed(run) if e.get("module") == "SCOUT" and e.get("event") == "snapshot"), {})
    # freshness: the one-market desk logs "snapshot", the multi-market scanner "candidate_snapshot"
    last_snapshot_ms = next((e.get("ts_ms") for e in reversed(run) if e.get("module") == "SCOUT"
                             and e.get("event") in ("snapshot", "candidate_snapshot")), None)
    risk_cfg = st.get("risk", {})
    started = next((e for e in reversed(run) if e.get("module") == "RUNNER" and e.get("event") == "start"), start)
    lev = _f(started.get("leverage")) or _f(st.get("instrument", {}).get("leverage")) or 0
    position = None
    if rp and rp.get("side"):
        stop = state.get("stop") or None
        open_ts = rp.get("opened_ms") or 0
        risk_after = [e for e in run if e.get("module") == "RISK" and (e.get("ts_ms") or 0) >= open_ts]
        last_fail = next((e for e in reversed(risk_after) if e.get("event") in
                          ("stop_place_failed", "stop_amend_failed", "stop_confirm_failed",
                           "stop_amend_unconfirmed", "stop_place_unconfirmed")), None)
        if stop and stop.get("confirmed"):
            stop_status = "confirmed"
        elif stop:
            stop_status = "unconfirmed"   # placed, but OKX read-back did not match
        elif last_fail and last_fail.get("event") == "stop_place_failed":
            stop_status = "failed"
        elif open_ts and now - int(open_ts) < 15_000:
            stop_status = "pending"       # fill just confirmed, Risk is placing the stop
        else:
            stop_status = "missing"
        okx_liq = _f(rp.get("liq_px"))
        position = {
            "side": rp.get("side"), "sz": rp.get("sz"), "entry_px": rp.get("entry_px"), "best_px": rp.get("best_px"),
            "mark_px": _f(rp.get("mark_px")) or snap.get("mark_px"),
            "mark_ts_ms": rp.get("mark_ts_ms") or snap.get("ts_ms"),
            "liq_px": okx_liq if okx_liq else _est_liq(rp.get("side"), _f(rp.get("entry_px")), lev,
                                                       float(risk_cfg.get("assumed_mmr", 0.005))),
            "liq_px_source": "okx" if okx_liq else "estimate",
            "liq_px_label": "OKX liquidation price" if okx_liq else "Estimated liquidation price (OKX gave none)",
            "liq_px_est": _est_liq(rp.get("side"), _f(rp.get("entry_px")), lev, float(risk_cfg.get("assumed_mmr", 0.005))),
            "required_stop_px": rp.get("required_stop_px"), "stop_binding": rp.get("stop_binding"),
            "trail_active": rp.get("trail_active"),
            "forecast": _fc_view((fcs.get("forecasts") or {}).get(rp.get("inst_id") or inst_id), rp.get("atr_bar")),
            "liq_buffer_px": risk_cfg.get("liq_buffer_px"),
            "stop": {"status": stop_status, "px": (stop or {}).get("px"), "sz": (stop or {}).get("sz"),
                     "algo_id": (stop or {}).get("algo_id"), "confirmed_ms": (stop or {}).get("at_ms"),
                     "last_problem": ({"event": last_fail["event"], "ts_ms": last_fail["ts_ms"],
                                       "detail": last_fail.get("error") or last_fail.get("reason")}
                                      if last_fail else None)},
        }

    positions = _market_positions(sf, fcs.get("forecasts"), lev, float(risk_cfg.get("assumed_mmr", 0.005)))

    # agents: latest event per module, plus latest "decision" for the key modules
    agents = []
    for m in MODULES if include_agents else ():
        mine = [e for e in run if e.get("module") == m]
        latest = mine[-1] if mine else None
        key = None
        if m == "FILTER":
            key = next((e for e in reversed(mine) if e.get("event") in ("approved", "rejected")), None)
        elif m == "ANALYST":
            key = next((e for e in reversed(mine) if e.get("event") in ("signal", "no_trade")), None)
        elif m == "RISK":
            key = next((e for e in reversed(mine) if e.get("event", "").startswith("stop_")
                        or e.get("event") in ("veto", "approve")), None)
        elif m == "EXECUTOR":
            key = next((e for e in reversed(mine) if e.get("event", "").startswith(("order_", "fill", "partial"))), None)
        shown = key or latest
        agents.append({
            "id": m, "name": DISPLAY[m], "color": COLORS[m],
            "event": shown.get("event") if shown else None, "ts_ms": shown.get("ts_ms") if shown else None,
            "summary": _summary(shown) if shown else "No activity yet",
            "score": _f(shown.get("score")) if shown and m == "ANALYST" else None,
            "reasons": shown.get("reasons") if shown and m == "FILTER" else None,
            "last_any": {"event": latest.get("event"), "ts_ms": latest.get("ts_ms")} if latest else None,
            "count": len(mine),
            "stat": _stat(m, mine, run, inst_id, position, state),
            "recent": [{"ts_ms": e.get("ts_ms"), "event": e.get("event"), "summary": _summary(e)}
                       for e in mine[-15:]][::-1],
        })
    handoff_events = [h for h in (_handoff(e) for e in run[-400:]) if h][-40:] if include_agents else []

    closed_file = log_dir / "closed_trades.json"
    if compact:
        closed = _desk_file(closed_file, _file_mark(closed_file))
        closed = {key: closed[key] for key in ("synced_ms", "totals") if key in closed}
    else:
        closed = _closed_with_rules(_read_json(closed_file) or None, state.get("closed_rules"))
    return {
        "sample": False,
        "generated_ms": now,
        "meta": {"mode": mode, "env": env, "log_dir": log_dir.name, "inst_id": inst_id, "status": status, "last_event_ms": last_ts,
                 "multi_market": bool(start.get("multi_market")) or (env == "demo" and log_dir.name == "logs" and bool(st.get("runtime", {}).get("multi_market"))),
                 "max_positions": risk_cfg.get("max_positions"), "last_snapshot_ms": last_snapshot_ms,
                 "age_s": round((now - last_ts) / 1000, 1) if last_ts else None,
                 "stale_after_s": stale_after_ms / 1000, "run_started_ms": start.get("ts_ms"),
                 "state_file": sf.name, "log_events": len(events)},
        "overview": {"equity": last_eq.get("equity"), "equity_peak": last_eq.get("peak"),
                     "drawdown": last_eq.get("drawdown"), "max_drawdown": last_eq.get("max_drawdown"),
                     "net_pnl": round(realized + fees + funding, 8), "realized": realized,
                     "fees": round(fees, 8), "funding": round(funding, 8), "equity_series": equity_series},
        "agents": agents,
        "handoffs": HANDOFFS,
        "handoff_events": handoff_events,
        "scanner": _scanner(events, log_dir, compact=compact),
        "feed": feed,
        "position": position,
        "positions": positions,
        "silent": silent_alarm(env, last_ts, len(positions) or int(position is not None), now),
        "models": models,
        "mark_px": snap.get("mark_px"),
        "settings": {"liq_buffer_px": risk_cfg.get("liq_buffer_px"), "leverage": lev,
                     "exit_rule": started.get("exit_rule") or risk_cfg.get("exit_rule"),
                     "initial_stop_pct": risk_cfg.get("initial_stop_pct"),
                     "trail_activation_pct": risk_cfg.get("trail_activation_pct"),
                     "trail_distance_pct": risk_cfg.get("trail_distance_pct")},
        "closed_trades": closed,
        "min_orders": None if compact else _read_json(log_dir / "min_orders.json") or None,
        "blocked": state.get("entry_block"),   # the loss limit that stops new entries (bot.Desk._track), or None
    }


# ---------- the positions of one Demo account or of Live, open and closed, each with its decision record ----------
# Read-only, made only when the operator opens an account (or the Live page asks): never on the 3-second status poll.
# One row form for both pages (POS_FIELDS); a field a side never writes stays None and the page says "not recorded".
POS_FIELDS = ("coin", "inst_id", "side", "strategy", "model", "score", "cut", "opened_ms", "entry_px", "size", "ccy",
              "leverage", "stop_px", "tp_px", "mark_px", "closed_ms", "exit_px", "exit_reason", "fees", "funding", "net",
              "ran_for_pct", "ran_against_pct", "signal", "taken", "inputs", "model_said", "open",
              "margin", "net_pct", "tp_net", "tp_pct")
POS_INPUTS = ("ret_15_bps", "ret_60_bps", "relvol_5", "vol_60_bps", "buy_5", "funding_bps", "oi_1h_pct", "long_short",
              "btc_60_bps", "btc_24h_pct", "premium_bps", "dvol", "book_imb_1", "tfm_15m_bps", "fear_greed")
DECISION_WINDOW = 256 << 20   # the decision log's last bytes searched for a position's record (Live: about 6 days)
CLOSED_SHOWN = 200            # closed positions per account or for Live, newest first
_DEC_NEEDLES = (b'"model_decision"', b'"signal_row"', b'"event": "signal"', b'"approve"', b'"stop_hit"',
                b'"take_profit"', b'"time_exit"')
_dec_memo: Dict[str, Dict[str, Any]] = {}
_dec_lock = threading.Lock()
EXIT_WORDS = {"stop_hit": "stop", "take_profit": "target", "time_exit": "time limit"}
SOURCE_WORDS = {"opposite_signal": "opposite signal", "live_mirror": "followed Live's close",
                "missed_candle": "stop or target inside a missed candle", "quote_after_gap": "after a price gap"}


def _fin(v: Any, digits: Optional[int] = None) -> Optional[float]:
    """A finite number or None (the logs hold NaN, which JSON cannot carry)."""
    x = _f(v)
    if x is None or x != x or x in (float("inf"), float("-inf")):
        return None
    return round(x, digits) if digits is not None else x


def _inputs_of(row: Any) -> Dict[str, float]:
    """The few signal inputs shown with a position (POS_INPUTS), from a signal_row line; the nested ones first."""
    if not isinstance(row, dict):
        return {}
    inner = row.get("inputs") if isinstance(row.get("inputs"), dict) else {}
    out = {}
    for k in POS_INPUTS:
        v = _fin(inner[k] if k in inner else row.get(k), 4)
        if v is not None:
            out[k] = v
    return out


def _raw_inputs(row: dict) -> dict:
    inner = row.get("inputs")
    inner = inner if isinstance(inner, dict) else {}
    return {key: inner[key] if key in inner else row[key] for key in POS_INPUTS if key in inner or key in row}


def _follow(key: str, path: Path, take: Callable[[bytes], List[Any]], window: Optional[int], step: Optional[int],
            keep: int = 50_000) -> List[Any]:
    """what take finds in the newest `window` bytes of a growing log (all of it with None), oldest first.
    The first call reads only the newest `step` bytes; each later call reads what was added and one more `step` further
    back until the window is covered. The file is read and parsed outside the lock; a call that comes while another
    reads gets the rows found so far."""
    with _dec_lock:
        try:
            st = path.stat()
        except OSError:
            _dec_memo.pop(key, None)
            return []
        size = st.st_size
        m = _dec_memo.get(key)
        mark = st.st_ino, st.st_mtime_ns, size
        if not m or size < m["size"] or m["inode"] != st.st_ino or (size == m["size"] and mark != m["mark"]):
            m = _dec_memo[key] = {"start": size, "end": size, "rows": [], "busy": False, "fresh": True,
                                  "size": size, "inode": st.st_ino, "mark": mark}
        if m["busy"]:
            return list(m["rows"])
        m["busy"] = True
        start, end, fresh = m["start"], m["end"], m["fresh"]
        m["size"], m["mark"] = size, mark
    floor = 0 if window is None else max(0, size - window)
    old, new, new_start, new_end = [], [], start, end
    try:
        with open(path, "rb") as f:
            if start > floor:   # one step further back (the first time: the newest step)
                a = floor if step is None else max(floor, start - step)
                f.seek(a)
                data = f.read(start - a)
                cut = data.find(b"\n") + 1 if a > 0 else 0   # a step that starts inside a line skips that half line
                last = data.rfind(b"\n") + 1 if fresh else len(data)   # the newest line may still be written
                if last > cut:
                    old = take(data[cut:last])
                    new_start = a + cut
                    if fresh:
                        new_end = a + last
                elif fresh:
                    new_start = new_end = start
            f.seek(new_end)
            carry = b""
            while new_end + len(carry) < size:   # what was added since
                data = carry + f.read(min(64 << 20, size - new_end - len(carry)))
                last = data.rfind(b"\n") + 1
                if not last:
                    break
                new += take(data[:last])
                new_end += last
                carry = data[last:]
    except OSError:
        pass
    finally:
        with _dec_lock:
            m["rows"] = (old + m["rows"] + new)[-keep:]
            m["start"], m["end"], m["busy"], m["fresh"] = new_start, new_end, False, False
            out = list(m["rows"])
    return out


DECISION_STEP = 8 << 20   # bytes read per look; the window fills over the next looks (30 s apart)


def _decision_events(log: Path, needles: tuple = _DEC_NEEDLES, window: int = DECISION_WINDOW,
                     step: int = DECISION_STEP) -> List[Dict[str, Any]]:
    """The ANALYST and RISK lines a position's record needs, from the log's last `window` bytes, oldest first. Found as
    bytes (the log is hundreds of MB); read through _follow. signal_row lines keep POS_INPUTS only."""
    def take(body: bytes) -> List[Dict[str, Any]]:
        hits, out = {}, []
        for n in needles:
            j = body.find(n)
            while j >= 0:
                s, e = body.rfind(b"\n", 0, j) + 1, body.find(b"\n", j)
                e = len(body) if e < 0 else e
                hits[s] = body[s:e]
                j = body.find(n, e)
        for s in sorted(hits):
            try:
                ev = json.loads(hits[s])
            except ValueError:
                continue
            if isinstance(ev, dict) and ev.get("module") in ("ANALYST", "RISK"):
                if ev.get("event") == "signal_row":
                    ev = {k: ev.get(k) for k in ("ts_ms", "module", "event", "ref", "inst_id", "action", "score",
                                                 "raw_score", "strategy", "outcome")} | {"inputs": _raw_inputs(ev)}
                out.append(ev)
        return out
    return _follow(f"{log}|{needles}", log, take, window, step)


def _trade_lines(path: Path) -> List[bytes]:
    """the paper lab's trades.jsonl as raw lines; read whole once, then only the lines added since."""
    return _follow(f"{path}|lines", path, lambda body: [ln for ln in body.split(b"\n") if ln.strip()], None, None)


def _record(notional: Any = None, upl: Any = None, **kw: Any) -> Dict[str, Any]:
    row = dict.fromkeys(POS_FIELDS)
    row.update(kw)
    for k in ("score", "cut", "entry_px", "size", "leverage", "stop_px", "tp_px", "mark_px", "exit_px", "fees",
              "funding", "net", "ran_for_pct", "ran_against_pct"):
        row[k] = _fin(row[k])
    row["coin"] = row["coin"] or _SHORT(row["inst_id"])
    # net and take profit as % of the position's own margin (notional at entry / leverage); unknown: no %.
    # The take profit's net keeps the costs the Net amount already holds (net - upl) and swaps in the upl at the TP.
    n, lev, up, net, tp, entry = _fin(notional), row["leverage"], _fin(upl), row["net"], row["tp_px"], row["entry_px"]
    m = n / lev if n and lev and lev > 0 else None
    row["margin"] = m
    row["net_pct"] = net / m * 100 if m and net is not None else None
    sgn = {"long": 1, "short": -1}.get(row["side"])
    # a take profit only counts on the profit side of entry (long above, short below); otherwise a dash
    if row["open"] and n and sgn and tp and entry and (tp - entry) * sgn > 0 and net is not None and up is not None:
        row["tp_net"] = net - up + sgn * (tp / entry - 1) * n
        row["tp_pct"] = row["tp_net"] / m * 100 if m else None
    return row


def _move_pct(side: Any, entry: Any, px: Any) -> Optional[float]:
    e, p = _fin(entry), _fin(px)
    return None if not e or p is None else round((p / e - 1) * (1 if side == "long" else -1) * 100, 3)


def demo_positions(lab: Path, name: str) -> Dict[str, Any]:
    """One paper account's open positions (board.json) and newest closed ones (trades.jsonl), each with its decision
    record from the paper lab's decision log: the signal and its reason, which accounts took it, the exit."""
    board = _read_json(lab / "board.json")
    acct = next((a for a in board.get("accounts") or [] if isinstance(a, dict) and a.get("name") == name), None)
    if acct is None:
        return {"env": "demo", "account": name, "error": "this account is not on the paper lab's board", "open": [], "closed": []}
    # This optional drawer follows two logs at once. Keep each scan bounded and report the covered window.
    step = DECISION_STEP // 2
    ev = _decision_events(lab / "logs" / "demo" / "decisions.jsonl", step=step)
    sig = {(e.get("ref"), e.get("inst_id")): e for e in ev if e.get("event") == "signal"}
    took = {}
    for e in ev:
        if e.get("event") == "approve" and name in str(e.get("reason") or "").removeprefix("taken by ").split(", "):
            took.setdefault(e.get("inst_id"), []).append(e)
    exits = {(e.get("inst_id"), e.get("trigger_ms")): e for e in ev if e.get("event") in EXIT_WORDS
             and str(e.get("reason") or "").startswith(name + ":")}
    rows_of = {(e.get("ref"), e.get("inst_id")): e for e in _decision_events(lab / "signal_rows.jsonl", (b'"signal_row"',), 64 << 20, step)}
    model, strategy, lev = account_model_label(acct), acct.get("strategy"), acct.get("lev")
    window_ms = ev[0].get("ts_ms") if ev else None

    def why(inst: Any, at: Any, inputs: Any = None) -> Dict[str, Any]:
        near = [e for e in took.get(inst, ()) if at and abs(int(e.get("ts_ms") or 0) - int(at)) <= 120_000]
        a = min(near, key=lambda e: abs(int(e.get("ts_ms") or 0) - int(at))) if near else {}
        s = sig.get((a.get("ref"), inst)) or {}
        row = rows_of.get((a.get("ref"), inst)) or {}
        score = _fin((inputs or {}).get("score") if isinstance(inputs, dict) else None) or _fin(s.get("score")) or _fin(row.get("score"))
        return {"score": score, "signal": s.get("reason"), "taken": a.get("reason"),
                "inputs": _inputs_of(inputs) if isinstance(inputs, dict) and inputs else _inputs_of(row)}

    opened = []
    for p in board.get("positions") or []:
        if isinstance(p, dict) and p.get("exit_rule") == name:
            w = why(p.get("inst_id"), p.get("opened_ms"))
            opened.append(_record(inst_id=p.get("inst_id"), side=p.get("side"), strategy=strategy, model=model,
                                  opened_ms=p.get("opened_ms"), entry_px=p.get("entry_px"), size=p.get("sz"),
                                  ccy=p.get("ccy"), leverage=lev, stop_px=p.get("stop_px"), tp_px=p.get("tp_px"),
                                  mark_px=p.get("mark_px"), funding=p.get("funding"), net=p.get("net"), open=True,
                                  notional=(_fin(p.get("sz")) or 0) * (_fin(p.get("entry_px")) or 0), upl=p.get("upl"), **w))
    closed = []
    needle = b'"account": ' + json.dumps(name).encode()
    matches = (ln for ln in reversed(_trade_lines(lab / "trades.jsonl")) if needle in ln)
    for ln in reversed(list(islice(matches, CLOSED_SHOWN))):
        try:
            t = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(t, dict) or t.get("account") != name:
            continue
        inputs = t.get("inputs") if isinstance(t.get("inputs"), dict) else {}
        out = exits.get((t.get("inst"), t.get("trigger_ms")))
        reason = (EXIT_WORDS[out["event"]] if out else SOURCE_WORDS.get(t.get("exit_source")))
        w = why(t.get("inst"), t.get("opened_ms"), inputs)
        file = ((inputs.get("model") or {}).get("file") if isinstance(inputs.get("model"), dict) else None)
        net = t.get("net_after_funding") if t.get("net_after_funding") is not None else t.get("net")
        closed.append(_record(coin=t.get("coin"), inst_id=t.get("inst"), side=t.get("side"),
                              strategy=t.get("strategy") or strategy, model=model, opened_ms=t.get("opened_ms"),
                              entry_px=t.get("entry"), size=t.get("qty"), ccy="USD", leverage=lev,
                              closed_ms=t.get("closed_ms"), exit_px=t.get("exit"), exit_reason=reason,
                              fees=t.get("fees"), funding=t.get("funding"), net=net, open=False,
                              notional=t.get("notional") or (_fin(t.get("qty")) or 0) * (_fin(t.get("entry")) or 0),
                              model_said=f"score {w['score']:.2f}" + (f" · model file {file}" if file else "")
                              if w["score"] is not None else None,
                              ran_against_pct=_move_pct(t.get("side"), t.get("entry"), out.get("px")) if out and out["event"] == "stop_hit" else None,
                              **w))
    closed.sort(key=lambda r: -(r["closed_ms"] or 0))
    return {"env": "demo", "account": name, "strategy": strategy, "model": model, "money": _fin(acct.get("money")),
            "open": sorted(opened, key=lambda r: -(r["opened_ms"] or 0)), "closed": closed, "log_from_ms": window_ms}


def live_positions(root: Path) -> Dict[str, Any]:
    """Live's open positions (its state files) and newest closed ones (closed_trades.json), each with the model
    decision that let it in (score against the cut, what the models said) from Live's decision log."""
    live = root / "logs" / "live"
    log = live / "decisions.jsonl"
    start = _last_start(log) if log.exists() else {}
    ev = _decision_events(log)
    md = [e for e in ev if e.get("event") == "model_decision" and e.get("decision") == "enter"]
    rows_of = {(e.get("ref"), e.get("inst_id")): e for e in ev if e.get("event") == "signal_row"}
    plays = ", ".join(start.get("strategies") or []) or None
    lev = start.get("leverage")

    def why(inst: Any, at: Any) -> Dict[str, Any]:
        near = [e for e in md if e.get("inst_id") == inst and at and -900_000 <= int(e.get("ts_ms") or 0) - int(at) <= 60_000]
        placed = lambda e: "placed" in str((rows_of.get((e.get("ref"), inst)) or {}).get("outcome") or "")  # noqa: E731
        d = max(near, key=lambda e: (placed(e), int(e.get("ts_ms") or 0))) if near else {}   # the one that sent the order
        if not d:
            return {"strategy": plays}
        row = rows_of.get((d.get("ref"), inst)) or {}
        om, lg = d.get("one_model") or {}, d.get("lightgbm") or {}
        said = []
        if lg.get("mode") not in (None, "off") and _fin(lg.get("p")) is not None:
            said.append(f"LightGBM {_fin(lg['p']) * 100:.0f}% chance of a gain ({'used' if lg.get('applied') else 'observe only'})")
        if om.get("file") and _fin(om.get("expected_bps")) is not None:
            said.append(f"{Path(str(om['file'])).stem} expected {_fin(om['expected_bps']):+.1f} bps after costs")
        model = (Path(str(om["file"])).stem if om.get("file") and om.get("mode") not in (None, "off", "observe") else
                 "LightGBM" if lg.get("applied") else "no model (models watch only)")
        return {"strategy": row.get("strategy") or om.get("strategy") or plays, "model": model,
                "score": _fin(d.get("final_score")) if d.get("final_score") is not None else _fin(d.get("base_score")),
                "cut": d.get("min_score"), "signal": row.get("outcome"), "inputs": _inputs_of(row) or _inputs_of(lg),
                "taken": f"decision: {d.get('decision')}" + (f" · {d['veto']}" if d.get("veto") else ""),
                "model_said": " · ".join(said) or None}

    rows = [t for t in _read_json(live / "closed_trades.json").get("rows") or [] if isinstance(t, dict)]
    # the exact stake the bot kept at the entry fill (contract value from the instrument spec, the leverage set on
    # OKX); notional = contracts x contract value x entry price. A position or trade without it shows amounts only.
    stakes = [s for s in _read_json(root / "state" / "live_state.json").get("stakes") or [] if isinstance(s, dict)]
    notional = lambda sz, ct, px: (_fin(sz) or 0) * (_fin(ct) or 0) * (_fin(px) or 0) or None   # noqa: E731
    opened = []
    for p in _market_positions(root / "state" / "live_state.json", None, _fin(lev) or 0):
        exact = bool(p.get("ct_val") and p.get("lever"))
        opened.append(_record(inst_id=p.get("inst_id"), side=p.get("side"), opened_ms=p.get("opened_ms"),
                              entry_px=p.get("entry_px"), size=p.get("sz"), ccy=p.get("ccy"),
                              leverage=p["lever"] if exact else lev, upl=p.get("upl"),
                              notional=notional(p.get("sz"), p.get("ct_val"), p.get("entry_px")) if exact else None,
                              stop_px=p.get("stop_px"), tp_px=p.get("tp_px"), mark_px=p.get("mark_px"), net=p.get("net"),
                              ran_for_pct=_move_pct(p.get("side"), p.get("entry_px"), p.get("best_px")), open=True,
                              **why(p.get("inst_id"), p.get("opened_ms"))))
    closed = []
    for t in sorted(rows, key=lambda t: -(_fin(t.get("close_ms")) or 0))[:CLOSED_SHOWN]:
        after = start.get("ts_ms") and (t.get("open_ms") or 0) >= start["ts_ms"]
        k = next((s for s in stakes if s.get("inst_id") == t.get("inst_id") and s.get("ct_val") and s.get("lever")
                  and abs((_fin(s.get("opened_ms")) or 0) - (_fin(t.get("open_ms")) or 0)) <= 5_000), None)
        closed.append(_record(inst_id=t.get("inst_id"), side=t.get("direction"), opened_ms=t.get("open_ms"),
                              entry_px=t.get("entry_px"), size=t.get("size"), ccy=t.get("ccy"),
                              leverage=k["lever"] if k else lev if after else None, stop_px=t.get("stop_px"),
                              notional=notional(t.get("size"), k["ct_val"], t.get("entry_px")) if k else None,
                              closed_ms=t.get("close_ms"),
                              exit_px=t.get("exit_px"), exit_reason=t.get("exit_reason"), fees=t.get("fees"),
                              funding=t.get("funding"), net=t.get("net"), open=False,
                              **why(t.get("inst_id"), t.get("open_ms"))))
    closed.sort(key=lambda r: -(r["closed_ms"] or 0))
    return {"env": "live", "strategies": start.get("strategies") or [], "exit_rule": start.get("exit_rule"),
            "leverage": lev, "pick": _pick_line(start)[0]["text"] if start else None, "started_ms": start.get("ts_ms"),
            "open": sorted(opened, key=lambda r: -(r["opened_ms"] or 0)), "closed": closed,
            "log_from_ms": ev[0].get("ts_ms") if ev else None}


def _sample_scanner(now: int) -> Dict[str, Any]:
    c = lambda fee, spr, slip, fund: {"fee_bps": fee, "spread_bps": spr, "slippage_bps": slip,  # noqa: E731
                                      "funding_bps": fund, "total_bps": round(fee + spr + slip + fund, 2)}
    watch = [
        {"ts_ms": now - 9000, "inst_id": "SAMPLE-ETH-XPERP", "strategy": "range_breakout_15", "action": "LONG",
         "score": 0.68, "reason": "SAMPLE: broke 15-bar high, volume 2.1x baseline, RS vs BTC +0.4%",
         "qualified": True, "rank": 1, "costs": c(10, 1.2, 2.5, 0.3), "est_cost_bps": 14.0, "reject_codes": []},
        {"ts_ms": now - 9000, "inst_id": "SAMPLE-SOL-XPERP", "strategy": "volume_acceleration", "action": "NO TRADE",
         "score": 0.52, "reason": "SAMPLE: price already 1.9% past entry (max 0.8%)", "qualified": False,
         "rank": None, "costs": c(10, 3.1, 6.0, 0.4), "est_cost_bps": 19.5, "reject_codes": ["EXTENDED_MOVE"]},
        {"ts_ms": now - 9000, "inst_id": "SAMPLE-DOGE-XPERP", "strategy": "range_breakout_15", "action": "NO TRADE",
         "score": None, "reason": "SAMPLE: depth within 25 bps below minimum", "qualified": False, "rank": None,
         "costs": {}, "est_cost_bps": None, "reject_codes": ["INSUFFICIENT_LIQUIDITY"]},
    ]
    strat = lambda n, sp, t, g, cst, w, dd: {"strategy": n, "split": sp, "trades": t, "gross_bps_total": g,  # noqa: E731
                                            "cost_bps_total": cst, "net_bps_total": round(g - cst, 1), "win_rate": w,
                                            "max_drawdown_bps": dd, "period_start_ms": now - 14 * 86_400_000,
                                            "period_end_ms": now - 86_400_000, "tuned_period": "SAMPLE",
                                            "markets": ["SAMPLE"], "ts_ms": now - 60_000}
    return {"scan_id": "sample-scan", "scan_ts_ms": now - 9000, "scan_complete": True, "scanned": 3, "qualified": 1,
            "failed": 2, "no_trade": False, "watchlist": watch,
            "strategies": [strat("range_breakout_15", "out_of_sample", 0, 0.0, 0.0, 0.0, 0.0),
                           strat("volume_acceleration", "out_of_sample", 0, 0.0, 0.0, 0.0, 0.0)],
            "oos_leader": None, "note": "SAMPLE numbers. Strategies are compared only on out_of_sample data."}


def _sample_architecture(now: int) -> Dict[str, Any]:
    """A made-up picture for the sample page: the same form as architecture, none of it real."""
    t = lambda s: now - s * 1000  # noqa: E731
    src = [{"id": "okx", "name": "OKX live", "ts_ms": t(12), "summary": "40 coins in the last scan",
            "details": ["BTC-USD_UM_XPERP-310404: LONG breakout, passed", "SOL-USD_UM_XPERP-310404: SHORT breakout, OVEREXTENDED"]},
           {"id": "binance_live", "name": "Binance live", "ts_ms": t(300), "summary": "6 inputs at the last signal",
            "details": ["btc_15_bps: 12.4", "long_short: 0.41"]},
           {"id": "binance_old", "name": "Binance old data", "ts_ms": None, "summary": "15 coins up to 2026-10",
            "details": ["BTCUSDT: 2020-01 to 2026-10 (82 months)"]}]
    blocks = [
        _block("market_data", "Market Data Engine", "data", "works", [_line("3 sources: click one"), _line("OKX: 40 coins in the last scan"),
                _line("Order book history (live_book, 53 coins): works, last 1 min ago", tone="ok"),
                _line("Trade flow (Binance candles): works, last 5 min ago", tone="ok")], last_ms=t(12), sources=src),
        _block("market_regime", "Market Regime Engine", "data", "observes",
               [_line("BULLISH on BTC's 4 and 24 hours"), _line("BTC 24 hours {n}", 1.8, "pct"), _line("BTC 4 hours {n}", 0.4, "pct")],
               ["The bot itself works out no regime: this label is only for the screen."],
               [], t(300), regime="bullish"),
        _block("strategy", "Strategy Engine", "data", "works",
               [_line("Demo: {n} closed trades", 0, "int", "ok"), _line("Live uses breakout"),
                _line("Live: 0 closed, 0 won, net {n} USDC", 0.0, "num", "ok")],
               ["accel fut 10x: 0.00% · 0 trades · 0 won", "breakout fut 10x: 0.00% · 0 trades · 0 won"], last_ms=t(4)),
        _block("forecast", "Forecast Engine", "data", "observes",
               [_line("TimesFM only watches"), _line("no training needed: it comes pre-trained"), _line("40 forecasts, newest 12:00")],
               ["Newest: BTC 15m candle closes near 64910 (80% between 64780 and 65040)"], last_ms=t(30)),
        _block("prediction", "LightGBM Champion", "data", "observes",
               [_line("Entry model: only watches"), _line("  training needed: no"),
                _line("One model: only watches"), _line("  training needed: no")],
               ["No training verdict recorded"], [], t(300)),
        _block("online_learning", "Drift Watch", "learning", "observes",
               [_line("Drift watch: too few signals to report"),
                _line("Drift watch: live results against what the champion expected")], [], [], t(3600)),
        _block("ai_decision", "AI Decision Engine", "decision", "observes",
               [_line("Observing: the models do not decide, the fixed rules do"), _line("Signals today: 9 seen, {n} taken", 3, "int")],
               ["12:00 BTC-USD_UM_XPERP-310404 LONG: enter, one model expects +0.05%"], [],
               t(3), actions=[{"label": "Take", "n": 3}, {"label": "Skip", "n": 6}, {"label": "Hold", "n": None}, {"label": "Close", "n": None}]),
        _block("risk", "Independent Risk Engine", "risk", "works",
               [_line("2 of 2 open positions have a confirmed stop"), _line("Today {n} of the account, limit -5%", 0.0, "pct", "ok"),
                _line("Technical pause: off", tone="ok")], ["11:58 ETH-USD_UM_XPERP-310404: cooldown after last exit"],
               [], t(1)),
        _block("execution", "Smart Execution Engine", "execution", "works",
               [_line("Today: {n} entry orders", 3, "int"), _line("3 fills, 0 closes"), _line("Live sends market orders"),
                _line("Slippage and fill simulator: works, last 20 h ago", tone="ok")],
               ["breakout limit 1min fut 10x: 0 of 0 limit orders filled in Demo"], [], t(2)),
        _block("experience", "Experience Database", "learning", "works",
               [_line("{n} closed Live trades kept", 0, "int"), _line("No missed signals replayed")], [],
               [], t(7200)),
        _block("learning", "Learning Loop", "learning", "works",
               [_line("no learning round yet"), _line("No trained champion recorded"),
                _line("Final exam: not run yet"), _line("Optuna tuning: waiting for data", tone="warn"),
                _line("Training shows rounds and compares models")],
               [], [], t(9000)),
    ]
    flows = [(40, [["market_data", "strategy"]], "scan of 40 coins", "info"),
             (30, [["strategy", "ai_decision"], ["market_regime", "ai_decision"], ["forecast", "ai_decision"],
                   ["prediction", "ai_decision"]], "signal BTC LONG", "info"),
             (28, [["risk", "ai_decision"]], "BTC LONG: approved", "pass"),
             (26, [["ai_decision", "execution"]], "BTC LONG: order sent", "pass"),
             (20, [["risk", "ai_decision"]], "ETH SHORT: refused: cooldown after last exit", "reject"),
             (8, [["execution", "experience"]], "SOL: stop confirmed", "info")]
    return {"env": "live", "generated_ms": now, "blocks": blocks, "edges": [list(e) for e in ARCH_EDGES],
            "flows": [{"id": f"{t(a)}:{i}", "ts_ms": t(a), "edges": e, "label": l, "kind": k} for i, (a, e, l, k) in enumerate(flows)],
            "construction": [dict(c, block=b["name"]) for b in blocks for c in b["construction"]]}


def sample_view(now_ms: Optional[int] = None) -> Dict[str, Any]:
    """Made-up SAMPLE data so the GUI can be previewed without an API key. Not from OKX."""
    now = now_ms or _now_ms()
    eq0 = 10000.0
    series = [[now - (120 - i) * 60_000, round(eq0 + i * 0.0 + (0 if i % 9 < 4 else 0), 2)] for i in range(121)]
    t = lambda s: now - s * 1000  # noqa: E731
    rows = [
        ("SCOUT", "snapshot", t(4), "Snapshot mark 64891.1 bid 64890.9 ask 64891.3", None, None),
        ("FILTER", "rejected", t(64), "Rejected: spread_too_wide: 14.2 bps > 10.0", None, ["spread_too_wide: 14.2 bps > 10.0"]),
        ("ANALYST", "signal", t(3), "LONG score 0.71: close broke 15-bar high by 0.21%, volume 1.8x avg", 0.71, None),
        ("EXECUTOR", "partial_fill", t(2), "partial fill 0.0080 @ 64893.0", None, None),
        ("RISK", "stop_amended", t(1), "stop amended @ 61000.0", None, None),
        ("LOGGER", "equity", t(1), "Equity 10,000.00, net P&L 0.00", None, None),
    ]
    stats = {
        "SCOUT": {"label": "BTC-USD_UM_XPERP-310328 snapshots checked", "value": 240, "text": "240 snapshots"},
        "FILTER": {"label": "checks passed / rejected", "passed": 212, "rejected": 28, "text": "212 passed / 28 rejected"},
        "ANALYST": {"label": "latest signal", "action": "LONG", "score": 0.71, "text": "LONG 0.71"},
        "EXECUTOR": {"label": "orders / fills", "orders": 1, "fills": 2, "partial_fills": 1,
                     "text": "1 orders / 2 fills (1 partial)"},
        "RISK": {"label": "OKX stop / liquidation", "stop_status": "confirmed", "stop_px": 61000.0,
                 "liq_px": 43585.8, "liq_px_source": "okx", "text": "OKX-confirmed stop 61000.0 · liq 43585.8"},
        "LOGGER": {"label": "latest recorded event", "events": 1310, "text": "RISK.stop_amended"},
    }
    # Scripted handoffs, one new event every 3 s (the dashboard's refresh), so highlights can be previewed.
    script = [("SCOUT", "FILTER", "snapshot", True, "mark 64891.1"),
              ("FILTER", "LOGGER", "rejected", False, "spread_too_wide: 14.2 bps > 10.0"),
              ("SCOUT", "FILTER", "snapshot", True, "mark 64893.4"),
              ("FILTER", "ANALYST", "passed", True, "all checks passed"),
              ("ANALYST", "LOGGER", "no trade", False, "score 0.41: close inside 15-bar range"),
              ("SCOUT", "FILTER", "snapshot", True, "mark 64990.0"),
              ("FILTER", "ANALYST", "passed", True, "all checks passed"),
              ("ANALYST", "RISK", "signal", True, "LONG score 0.71"),
              ("RISK", "EXECUTOR", "approved", True, "entry checks passed"),
              ("EXECUTOR", "RISK", "partial fill", True, "0.0040 @ 64893.0"),
              ("EXECUTOR", "RISK", "fill filled", True, "0.0080 @ 64893.0"),
              ("RISK", "LOGGER", "stop amended", True, "stop amended @ 61000.0")]
    tick = now // 3000
    handoff_events = []
    for k in range(23, -1, -1):
        a, b, kind, ok, detail = script[(tick - k) % len(script)]
        ts = (tick - k) * 3000
        handoff_events.append({"id": f"sample-{tick - k}", "ts_ms": ts, "from": a, "to": b, "kind": kind,
                               "ok": ok, "detail": detail})
    agents = []
    for m, ev, ts, sm, sc, rs in rows:
        recent = [{"ts_ms": h["ts_ms"], "event": h["kind"].replace(" ", "_"), "summary": h["detail"]}
                  for h in reversed(handoff_events) if h["from"] == m][:15]
        agents.append({"id": m, "name": DISPLAY[m], "color": COLORS[m], "event": ev, "ts_ms": ts, "summary": sm,
                       "score": sc, "reasons": rs, "last_any": {"event": ev, "ts_ms": ts}, "count": 0,
                       "stat": stats[m], "recent": recent or [{"ts_ms": ts, "event": ev, "summary": sm}]})
    return {
        "sample": True, "sample_label": "SAMPLE DATA - not from OKX, no API key used",
        "architecture": _sample_architecture(now),
        "generated_ms": now,
        "meta": {"mode": "sample", "env": "demo", "inst_id": "BTC-USD_UM_XPERP-310328", "status": "live", "last_event_ms": t(1),
                 "age_s": 1.0, "stale_after_s": 75.0, "run_started_ms": now - 7_200_000, "state_file": None,
                 "log_events": 0},
        "overview": {"equity": series[-1][1], "equity_peak": max(v for _, v in series), "drawdown": 0.0,
                     "max_drawdown": 0.0, "net_pnl": 0.0, "realized": 0.0, "fees": 0.0, "funding": 0.0,
                     "equity_series": series},
        "agents": agents, "handoffs": HANDOFFS, "handoff_events": handoff_events,
        "scanner": _sample_scanner(now),
        "feed": [{"ts_ms": a["ts_ms"], "module": a["id"], "event": a["event"], "summary": a["summary"]}
                 for a in sorted(agents, key=lambda a: -a["ts_ms"])],
        "position": {"side": "long", "sz": 0.008, "entry_px": 64893.0, "best_px": 64990.0, "mark_px": 64891.1,
                     "mark_ts_ms": t(4), "liq_px": 43585.8, "liq_px_source": "okx",
                     "liq_px_label": "OKX liquidation price", "liq_px_est": 43585.8, "required_stop_px": 61000.0,
                     "stop_binding": "initial_stop", "trail_active": False, "liq_buffer_px": 500.0,
                     "stop": {"status": "confirmed", "px": 61000.0, "sz": 0.008, "algo_id": "SAMPLE",
                              "confirmed_ms": t(1), "last_problem": None}},
        "positions": [{"inst_id": "BTC-USD_UM_XPERP-310404", "side": "long", "sz": 0.008, "entry_px": 64893.0,
                       "mark_px": 64891.1, "best_px": 64990.0, "stop_px": 61000.0, "stop_pct": -0.06,
                       "stop_confirmed": True, "trail_active": False, "be_px": 65866.0, "be_pct": 0.015,
                       "tp_px": 66840.0, "tp_pct": 0.03, "tp_on_okx": True, "liq_px": 43585.8, "liq_estimated": False,
                       "upl": 0.0, "net": 0.0, "ccy": "USDC", "opened_ms": t(3600), "move": -0.00003,
                       "exit_rule": "atr_1u", "forecast": None}],   # the panel reads this list
        "mark_px": 64891.1,
        "settings": {"liq_buffer_px": 500.0, "leverage": 3, "exit_rule": "atr_1u", "initial_stop_pct": 0.06,
                     "trail_activation_pct": 0.12, "trail_distance_pct": 0.06},
        "closed_trades": _sample_closed(now),
        "min_orders": _sample_min_orders(now),
    }


def _sample_closed(now: int) -> Dict[str, Any]:
    def row(i, d, ent, ex, gross, fee, fund, net, label, by_bot=True, full=True, closed_by="bot", ccy="USDC"):
        return {"key": f"sample-{i}", "inst_id": "BTC-USD_UM_XPERP-310404", "direction": d,
                "open_ms": now - (i + 1) * 5_400_000, "close_ms": now - i * 5_400_000 - 600_000,
                "entry_px": ent, "exit_px": ex, "size": 1.0, "gross": gross, "fees": fee, "funding": fund,
                "net": net, "ccy": ccy, "fully_closed": full, "by_bot": by_bot, "closed_by": closed_by, "label": label}
    rows = [row(0, "long", 64210.5, 64588.0, 0.0, 0.0, 0.0, 0.0, "Closed by bot"),
            row(1, "short", 64990.0, 65120.0, 0.0, 0.0, None, 0.0, "Closed manually",
                closed_by="manual"),
            row(2, "long", 63880.0, 64010.0, 0.0, 0.0, 0.0, 0.0, "Partly closed", full=False),
            row(3, "long", 64400.0, None, None, None, None, None, "Closed (source unknown)", closed_by="unknown")]
    return {"rows": rows, "na": "Not available", "synced_ms": now - 30_000, "oldest_ms": now - 90 * 86_400_000,
            "totals": [{"ccy": "USDC", "net_closed": 0.0, "trades_closed": 2, "net_partial": 0.0,
                        "trades_partial": 1, "missing": 1}],
            "unrealized": [{"inst_id": "BTC-USD_UM_XPERP-310404", "pos": 1.0, "avg_px": 64893.0,
                            "mark_px": 64891.1, "upl": 0.0, "ccy": "USDC"}], "unrealized_available": True}


def _sample_min_orders(now: int) -> Dict[str, Any]:
    def r(base, mv, f8, f20, f30, code, cap):
        return {"inst_id": f"{base}-USD_UM_XPERP-310404", "base": base, "settle_ccy": "USDC", "min_order_value": mv,
                "price_ts_ms": now - 4000, "fits": {"8%": f8, "20%": f20, "30%": f30}, "cap_used": cap,
                "code": code, "reason": ""}
    rows = [r("BTC", 6.46, True, True, True, "OK", 0.08), r("ETH", 1.81, True, True, True, "OK", 0.08),
            r("NEAR", 3.37, True, True, True, "OK", 0.08),
            r("ENA", 31.35, False, False, False, "MIN_ORDER_ABOVE_MAX_CAP", None)]
    rows[-1]["reason"] = "minimum order 1 ct = 31.35 is above the 30% cap (30.00) of equity 100.00"
    return {"equity": 100.0, "ladder": [0.08, 0.2, 0.3], "rows": rows, "market_data_ms": now - 4000,
            "summary": {"8%": 3, "20%": 3, "30%": 3}, "env": "sample"}


WARN_SILENT_S = 300   # a desktop heartbeat older than this is silent (READY_AGE is 40 s; a few missed beats are fine)
WARN_FAILS = 3        # failed desktop jobs in 24 h before a warning
WARN_HERE_GB = 60     # Warn when free space is low for training.
WARN_DISK_GB = 5      # as C8's FREE_GB
WARN_CPU_LOW = 40     # % of its CPU under which a working desktop is far under full use during a round
PC_NAMES = {"pool_lead": "POOL_LEAD", "worker_peer": "Worker_peer", "worker_local": "Worker_local"}
DESK_IDLE_S = 900    # an eligible desktop without a job this long while the round has desktop work to give
DESK_STALE_S = 600   # a heartbeat this old during a desktop step: that desktop does nothing
_B337_LINE = re.compile(rb"(?:B175 )?desktop (\w+) work could not start")   # Worker dispatch diagnostic in workers/controller.py.
_desk_memo: Dict[str, Any] = {}


def _desk_step(root: Path, train: Dict[str, Any], now: float) -> Optional[Dict[str, Any]]:
    """while a round runs a step that gives the desktops work: {kind, label, since: when the step (or its live
    dispatch) began, None when unknown, broken: the round log says desktop work could not start}; None when no such
    step runs or a receipt says its desktop work ended."""
    from tools.worker_farm import controller
    started = train.get("started_s") if isinstance(train.get("started_s"), (int, float)) else 0
    step = str(train.get("step") or "")
    farm = _read_json(root / controller.STATUS)
    # receipts keep whole seconds (int(time.time)), the round's clock keeps fractions: compare whole seconds
    mine = farm.get("kind") if isinstance(farm.get("made"), (int, float)) and farm["made"] >= int(started) else None
    desk = None
    trail = train.get("trail") or [[None, None]]   # the step's start, from the round's own state
    begun = trail[-1][-1] if isinstance(trail[-1], list) and isinstance(trail[-1][-1], (int, float)) else None
    sub = _read_json(root / "state" / "auto_train_round.json")
    if step == "learning round" and "replaying" in str(sub.get("step")):
        if mine == "replay" and "elapsed_s" in farm and "preflight failed" not in str(farm.get("detail")):
            return None   # the final receipt: the desktop part of the replay ended (or nothing was planned)
        took = sub.get("timings_s") if isinstance(sub.get("timings_s"), dict) else {}
        done = sum(v for v in took.values() if isinstance(v, (int, float)))   # the learning round's steps before replay
        # Detect idle workers even if a receipt could not be saved.
        since = begun + done if begun is not None else None
        if mine == "replay" and "elapsed_s" not in farm:   # the live "dispatching to the desktops" receipt
            since = max(since or 0, farm["made"])
        desk = {"kind": "replay", "label": "round is replaying", "since": since}
    elif step.startswith("the outcome table"):
        if mine == "outcomes" and begun is not None and farm["made"] >= int(begun):
            return None   # saved when its desktop work ended
        desk = {"kind": "outcomes", "label": "round is making the outcome table", "since": begun}
    else:
        memo = _desk_memo.get(("stages", str(root)))
        if not memo or time.time() - memo[0] > 30:   # the  stage receipts: up to 20 small files, so at most every 30 s
            memo = (time.time(), controller.training_status(root).get("stages", []))
            _desk_memo[("stages", str(root))] = memo
        for s in memo[1]:
            q, dl = s.get("queue") or {}, s.get("deadline")
            jobs = q.get("total", q.get("waiting"))
            if (s.get("current") and not s.get("finished") and isinstance(jobs, int) and jobs > 0
                    and not (isinstance(dl, (int, float)) and now >= dl)):
                desk = {"kind": s.get("stage"), "label": f"round is in its {str(s.get('stage')).replace('_', ' ')} step",
                        "since": s.get("made") if isinstance(s.get("made"), (int, float)) else None}
                break
    if desk is not None:
        desk["broken"] = str(desk["kind"]).encode() in _b337_kinds(train.get("log"))
        if controller._STAGE.fullmatch(str(desk["kind"])):
            activity = _read_json(root / controller.STAGES / f"activity-{desk['kind']}.json")
            updated = activity.get("updated")
            if isinstance(updated, (int, float)) and updated >= max(started, desk["since"] or 0):
                if activity.get("finished") and not desk["broken"]:
                    return None
                desk["pcs"] = activity.get("pcs") or {}
    return desk


def _b337_kinds(log: Any) -> set:
    """the desktop kinds the round log says could not start (line); reads only bytes it has not read."""
    if not isinstance(log, str):
        return set()
    offset, kinds = _desk_memo.get(("log", log), (0, set()))
    try:
        with open(log, "rb") as f:
            size = f.seek(0, 2)
            if size < offset:   # a new log under the same name
                offset, kinds = 0, set()
            f.seek(offset)
            chunk = f.read(size - offset)
    except OSError:
        return kinds
    cut = chunk.rfind(b"\n") + 1   # a half-written last line is read again next time
    kinds = kinds | {m.group(1) for m in _B337_LINE.finditer(chunk[:cut])}
    _desk_memo[("log", log)] = (offset + cut, kinds)
    return kinds


def _last_jobs(root: Path) -> Dict[str, float]:
    """Newest receipt end time per machine."""
    from workers.attempt_store import DATABASE, LEGACY, last_attempts_by_machine

    key = ("jobs", str(root))
    stamp = tuple(_file_mark(root / name) for name in (DATABASE, DATABASE + "-wal", LEGACY))
    held = _desk_memo.get(key)
    if held and held[0] == stamp:
        return held[1]
    out = last_attempts_by_machine(root)
    _desk_memo[key] = stamp, out
    return out


# Stop first would leave Live off with open trades that nobody moves: Start refuses an approval that no longer counts.
LIVE_ORDER = "First press Put on Live on the account and type LIVE. Then press Stop. Then press Start Live and type LIVE."


def _live_approved(root: Path) -> Optional[bool]:
    """Whether the Demo account saved for Live would pass Start's own check now. None: no account is saved."""
    from tools import live_copy
    try:
        saved = live_copy.saved_start(root)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return saved and bool(saved["allowed"])


def desk_warnings(root: Path, training: Optional[Dict[str, Any]] = None, programs: Optional[List[Dict[str, Any]]] = None,
             now: Optional[float] = None) -> List[Dict[str, Any]]:
    """, read only: what needs the operator,
    one plain sentence each saying what is wrong and what to do, most important first: [{key, level (1 first), text}].
    training: the Training page's view when one is at hand (failing desktop jobs); programs: dashboard_server.programs.
    A missing source says nothing."""
    import shutil
    root, now = Path(root), time.time() if now is None else now
    out: List[Dict[str, Any]] = []
    add = lambda key, level, text: out.append({"key": key, "level": level, "text": text})  # noqa: E731
    hm = lambda s: time.strftime("%d-%m %H:%M", time.localtime(s))  # noqa: E731
    num = lambda v: type(v) in (int, float)  # noqa: E731
    train = training_summary_state(root / "state" / "auto_train.json")
    round_on = train.get("state") == "running"
    jobs = read_jobs(root)
    work_waits = round_on or any(isinstance(j, dict) and j.get("state") in ("queued", "running") for j in jobs.values())
    progs = {p.get("id"): p for p in programs or [] if isinstance(p, dict)}

    for env in ("live", "demo"):
        p = progs.get(env)
        if p and not p.get("running") and p.get("died"):   # a Stop from the dashboard is the operator's choice: no warning
            add(f"{env}_off", 2, f"{p.get('name') or env.title()} stopped by itself. " + (
                "Start it again from the header." if env == "demo" else "Start it again from the header (you type LIVE)."
                if _live_approved(root) is not False else "Its approval no longer counts, so Start alone is refused. First press "
                "Put on Live on the account and type LIVE. Then press Start Live and type LIVE."))
    nx = root / "state" / "live_next.json"   # the strategy the operator put on Live (dashboard_server.put_on_live)
    if nx.exists() and not _read_json(nx).get("name"):
        add("live_next", 2, "The strategy you put on Live cannot be read: Live keeps its current strategy. "
                            "Press Put on Live on the strategy again.")
    if (progs.get("live") or {}).get("running"):
        live_log = root / "logs" / "live" / "decisions.jsonl"
        start = _last_start(live_log)
        copy_events = {("RUNNER", "start"), ("RISK", "exact_copy_refused"), ("RISK", "exact_copy_resolved")}
        copy_status = next((e["event"] for e in reversed(_tail_jsonl(live_log, 512))
                            if (e.get("module"), e.get("event")) in copy_events), None)
        if copy_status == "exact_copy_refused":
            add("live_exact_copy", 1, f"Live has paused new entries: its approval no longer fits the Demo account. {LIVE_ORDER}")
        if "coins" in start and not start.get("pick"):   # start line; an older one says nothing, a model pick keeps its six
            from tools import live_copy
            coins, demo = {str(c).upper() for c in start.get("coins") or []}, set(live_copy.coins(root))
            if demo and coins != demo:   # the operator: Live copies Demo's coins; a running Live keeps its Start's list
                new, gone = sorted(demo - coins), sorted(coins - demo)
                add("live_coins", 1, f"Live started with {len(coins) or 'every scanned'} coins, Demo trades {len(demo)}"
                                     + (f"; not copied yet: {_some(new)}" if new else "")
                                     + (f"; no longer in Demo: {_some(gone)}" if gone else "")
                                     + ". Live takes Demo's list at its next Start. "
                                     + ("Your approval waits: press Stop, then Start Live and type LIVE." if _live_approved(root) else
                                        f"The approval of before no longer counts, so do not press Stop first. {LIVE_ORDER}"))

    t = progs.get("training") or {}
    if t and not t.get("running") and train.get("state") in ("running", "failed"):
        message = (train.get("verdict") or {}).get("message")
        hold = root / "state" / "train_pause.json"   # auto_train.pause_file: the operator's pause is no problem, training's own is
        if hold.exists() and (why := (_read_json(hold) or {}).get("why")):
            add("training_paused", 1, f"Training paused itself, it needs a look: {why}. When that is repaired, press Resume training on the Training page.")
        if not hold.exists():
            again = t.get("next_ms")
            if train.get("state") == "running":
                add("training_stopped", 3, "Training was stopped before it finished; it tries again within about an "
                                           "hour. If it does not, press Force training on the Training page.")
            elif again:
                add("training_failed", 3, f"Training failed ({message or 'see its report'}). It tries again at "
                                          f"{hm(again / 1000)}; if it fails again, open its report on the Training page.")
            else:
                add("training_failed", 1, f"Training failed ({message or 'see its report'}) and no new try is planned. "
                                          "Press Force training on the Training page.")
    latest_failures: Dict[str, Any] = {}
    for job in jobs.values():
        if not isinstance(job, dict) or job.get("state") != "failed":
            continue
        kind = job.get("kind")
        if not isinstance(kind, str) or not kind or kind == "full_round":
            continue
        starts = job.get("starts")
        recent = [s for s in starts if num(s) and 0 <= now - s < 86400] if isinstance(starts, list) else []
        if len(recent) < 2:
            continue
        receipt = job["receipt"] if isinstance(job.get("receipt"), dict) else {}
        finished = receipt.get("finished_s") or job.get("updated_s")
        if not num(finished) or not 0 <= now - finished < 86400:
            continue
        if kind not in latest_failures or finished > latest_failures[kind][0]:
            latest_failures[kind] = (finished, len(recent), receipt.get("reason"), job.get("retry_s"))
    for kind, (finished, attempts, reason, retry) in latest_failures.items():
        when = f" Earliest retry recorded for {hm(retry)}." if num(retry) and retry > now else ""
        add(f"job_{kind}", 3, f"{kind.replace('_', ' ').capitalize()} failed at {hm(finished)} after "
                              f"{attempts} attempts in the last 24 h. Reason: {reason or 'not recorded'}.{when}")

    try:
        from tools.worker_farm import controller, spool as sf
        reading = controller.validated(root)   # the validated membership; one for this view
        farm, refused = reading
        if refused and (_read_json(root / controller.PROFILE) or {}).get("enabled") is True:
            add("farm_refused", 2, f"The worker profile is not used on this PC: {refused}. Training runs here alone.")
        peers = farm["peers"] if farm and farm["enabled"] else {}
        release = farm["release"].name if farm else None
        results = ((training or {}).get("worker_farm") or {}).get("results") or {}
        try:
            desk = _desk_step(root, train, now) if round_on and peers else None
        except Exception:  # noqa: BLE001  a half-written receipt never hides the other lines
            desk = None
        pcs = desk.get("pcs", {}) if desk else {}
        own, remote = controller.roles(root, reading)   # the profile's coordinator (Worker_local in schema 1), workers
        lead = PC_NAMES.get(own, own)
        if pcs.get(own, {}).get("cause") == "no work to offer":
            add("worker_local_queue", 3, f"There is no work waiting for the {lead} ({desk['label']}).")
        for role, host in sorted((peers if isinstance(peers, dict) else {}).items()):
            if role not in remote:
                continue
            pc = PC_NAMES.get(role, role)
            try:   # the validated share
                beat = sf.get(sf.beneath(sf.lane(farm["share"], role, "outbox"), "worker.json"))
            except (OSError, ValueError):
                beat = None
            beat = beat if isinstance(beat, dict) else {}
            at = beat.get("at")
            if desk:   # one red row per desktop that does no work while the round has work for it
                said = f" ({desk['label']}). The round is slower."
                if desk["broken"]:
                    add(f"{role}_nowork", 1, f"The {pc} does no Training work: the round could not start its desktop "
                                             f"work{said} The {lead} does it alone. Check the worker log.")
                    continue
                if not num(at) or now - at > DESK_STALE_S:
                    add(f"{role}_nowork", 1, f"The {pc} does no Training work: no heartbeat"
                                             + (f" for {int((now - at) // 60)} min" if num(at) else "")
                                             + f"{said} Check it is on, awake and on the network.")
                    continue
                busy = type(beat.get("running_leases")) is int and beat["running_leases"] > 0
                row = pcs.get(role) or {}
                cause = controller.desk_cause(beat, host, release, now, fresh_for=DESK_STALE_S)
                last = row.get("cause")
                if cause or (not busy and (last in ("failed jobs", "low disk") or
                                          str(last).startswith(("stale data", "off or asleep")))):
                    add(f"{role}_nowork", 1, f"The {pc} does no Training work due to {cause or last}{said}")
                    continue
                if not busy and str(last).startswith("job input stays on the POOL_LEAD"):
                    add(f"{role}_queue", 4, f"The {pc} is ready. This {last}.")
                    continue
                if not busy and last == "no work to offer":
                    add(f"{role}_queue", 3, f"There is no work waiting for the {pc} ({desk['label']}).")
                    continue
                if row.get("phase") == "preparing":
                    continue
                if (num(desk["since"]) and not busy and beat.get("eligible") is True
                        and (not release or beat.get("release") == release)):
                    idle = now - max(desk["since"], _last_jobs(root).get(role, 0.0))
                    if idle > DESK_IDLE_S:
                        add(f"{role}_nowork", 1, f"The {pc} does no Training work for {int(idle // 60)} min{said} "
                                                 "If it lasts, check the worker log.")
            if not beat:
                if work_waits:   # an enrolled desktop that is simply off says nothing while no work waits
                    add(f"{role}_silent", 1,
                        f"The {pc} sends no heartbeat. Check it is on and its Training worker runs.")
                continue
            if not num(at) or now - at > WARN_SILENT_S:
                age = f" for {int((now - at) // 60)} min" if num(at) else ""
                if work_waits:   # a desktop switched off while nothing waits says nothing
                    add(f"{role}_silent", 1,
                        f"The {pc} has been silent{age}. Check it is on, awake and on the network.")
                continue
            if release and beat.get("release") != release:
                add(f"{role}_version", 2, f"The {pc} runs worker version {beat.get('release') or 'unknown'}; Training "
                                          f"uses {release}. Install the new worker version on it.")
            elif round_on and beat.get("eligible") is not True:
                mode, free = beat.get("mode"), beat.get("free_ram_gb")
                add(f"{role}_idle", 2,
                    f"The {pc} takes no Training work while a game is fullscreen. Close the game when it should help."
                    if mode == "gaming" else
                    f"The {pc} takes no Training work: its free memory is low"
                    + (f" ({free:.1f} GB)" if num(free) else "") + ". Close programs on it."
                    if mode == "pressure" else
                    f"The {pc}'s Training worker is paused. Resume it on that PC." if mode == "paused" else
                    f"The {pc} takes no Training work: {beat.get('reason') or 'no reason given'}. Check its worker.")
            elif round_on and num(beat.get("cpu_share_pct")) and beat["cpu_share_pct"] < WARN_CPU_LOW \
                    and isinstance(beat.get("idle_reason"), str) and beat["idle_reason"]:   # fields, when present
                add(f"{role}_low", 3, f"The {pc} uses only {beat['cpu_share_pct']:.0f}% of its CPU during the round "
                                      f"({beat['idle_reason']}). If it lasts, check the worker log.")
            for disk in beat.get("disks") or []:
                if isinstance(disk, dict) and num(disk.get("free_gb")) and disk["free_gb"] < WARN_DISK_GB:
                    add(f"{role}_disk", 2, f"The {pc} has only {disk['free_gb']:.1f} GB free on {disk.get('path') or 'a disk'}"
                                           ". Free disk space on it, or it cannot take Training work.")
            r = results.get(role) or {}
            if num(r.get("failed")) and r["failed"] >= WARN_FAILS:
                last = r.get("last_failure") or {}
                said = ", ".join(str(x) for x in (last.get("kind"), last.get("reason")) if x)
                add(f"{role}_failing", 2, f"The {pc} failed {r['failed']} Training jobs in 24 h"
                                          + (f" (last: {said})" if said else "")
                                          + f". The {lead} redoes them; if it goes on, check the worker log.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError):
        pass   # no readable farm: the Training page's computers card says so

    try:   # this PC is the coordinator the profile names (the Worker_local in schema 1)
        from tools.worker_farm.controller import roles
        here = PC_NAMES.get(roles(root)[0], "Worker_local")
    except Exception:  # noqa: BLE001  no worker farm code: the legacy name
        here = "Worker_local"
    try:
        free = shutil.disk_usage(root).free / 1e9
        if free < WARN_HERE_GB:
            from tools.scheduler import NEW_ROUND_FREE_GB
            stop = free < NEW_ROUND_FREE_GB
            add("worker_local_disk", 1 if stop else 2, f"The {here} has only {free:.1f} GB free on disk. Delete downloads or old "
                                 "backups you do not need: Live, Demo and Training write there."
                                 + (f" No new Training round starts under {NEW_ROUND_FREE_GB} GB." if stop else ""))
    except OSError:
        pass
    try:
        from tools.worker_farm import resources
        _total, free = resources._memory()
        if free < resources.RAM_RESERVE_GB:
            add("worker_local_memory", 2, f"The {here} has only {free:.1f} GB memory free, so Training slows down. Close "
                                   "programs you do not need on it.")
    except Exception:  # noqa: BLE001  no reading (not Windows, no sensor): nothing to say
        pass
    try:
        from tools import demo_log
        if said := demo_log.warning(root):
            add("demo_log", 3, said)
    except Exception:  # noqa: BLE001  never hides the other lines
        pass
    try:   # the watchdog, the hardware lines, failing nightly tests and the health line (level 4, last)
        from tools import robustness
        out += robustness.extra(root, progs, now)
    except Exception:  # noqa: BLE001  a half-written file never hides lines
        pass
    return sorted(out, key=lambda w: w["level"])


if __name__ == "__main__":
    v = sample_view() if "--sample" in sys.argv else build_view()
    json.dump(v, sys.stdout, indent=2, default=str)
    print()


_NEEDS_PROTECTED = re.compile(r"key|secret|token|api|settings", re.I)   # such a file is never opened, not even stat'ed
_needs_memo: Dict[str, Any] = {}
_needs_lock = threading.Lock()
NEEDS_CACHE_S = 300.0


def _needs_data(root: Path, now: float) -> List[Dict[str, Any]]:
    """data Training wants and only the operator can fetch or allow: from file names and dates only."""
    from tools import binance_candles as bc
    out: List[Dict[str, Any]] = []
    add = lambda key, level, text: out.append({"key": key, "level": level, "text": text})  # noqa: E731
    files = lambda folder, pat: [p for p in Path(folder).glob(pat) if not _NEEDS_PROTECTED.search(p.name)]  # noqa: E731

    kl = root / "data" / "klines"
    y, m = time.gmtime(now)[:2]
    done = (y * 12 + m - 2)   # the last whole month, as a month count
    behind, size, unlisted = 0, [], 0
    listed = bc.listed(kl)
    for coin in sorted(d for d in kl.glob("*") if (d / "1m").is_dir()):
        got = bc.files(kl, coin.name, "1m")
        on_off = listed.get(coin.name)
        end = done
        if on_off:   # no months after its delisting are missing
            oy, om = time.gmtime(on_off[1] / 1000)[:2] if on_off[1] < 10 ** 13 else (9999, 1)
            end = min(done, oy * 12 + om - 1)
        if got:
            gy, gm = time.gmtime(got[-1][0] / 1000)[:2]
            lag = end - (gy * 12 + gm - 1)
            if lag >= 2 and listed and not on_off:
                unlisted += 1   # not in Binance's list (listings.json): likely delisted, said apart
            elif lag >= 2:   # one month behind is the round's own download
                behind += lag
                size.append(got[-1][1].stat().st_size)
    if behind:
        mb = behind * sum(size) / len(size) / 1e6
        add("need_candles", 4, f"{behind} coin-months of 1-minute Binance candles are missing "
                               f"(about {mb:,.0f} MB estimated from local archive files). The Training archive step fetches these automatically.")
    if unlisted:
        add("need_unlisted", 4, f"{unlisted} coins have ended local 1-minute history and are absent from the saved Binance listings.")
    gone = [s for s, (_on, off) in listed.items() if off < now * 1000 and not (kl / s / "1m").is_dir()]
    if gone:
        add("need_b156", 4, f"{len(gone)} Binance perpetuals marked delisted in the saved listings have no local 1-minute archive directory.")

    def newest(folder: Path, pat: str):
        got = [p.stat().st_mtime for p in files(folder, pat)]
        return max(got) if got else None

    liq = newest(root / "data" / "liquidations", "*")
    if liq is None or now - liq > 86400:
        add("need_liquidations", 2, "Liquidation data is not being collected. Press Start for the liquidation collector "
                                    "in the header (free, from the exchanges' public streams).")
    ca = newest(root / "data" / "coinalyze", "*_daily.csv")
    if ca is not None and now - ca > 3 * 86400:
        add("need_coinalyze", 4, f"The latest local Coinalyze daily file is {int((now - ca) // 86400)} days old. No cause was recorded here.")
    return out


def _cached_data_needs(root: Path, now: Optional[float]) -> List[Dict[str, Any]]:
    if now is not None:
        try:
            return _needs_data(root, now)
        except (OSError, ValueError, TypeError, KeyError):
            return []
    with _needs_lock:
        memo = _needs_memo.get(root)
        if not memo or time.monotonic() - memo[0] >= NEEDS_CACHE_S:
            try:
                data = _needs_data(root, time.time())
            except (OSError, ValueError, TypeError, KeyError):
                data = memo[1] if memo else []
            memo = _needs_memo[root] = (time.monotonic(), data)
        return memo[1]


def data_notices(root: Path, now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Recorded coverage and refresh results for the Data status section."""
    root = Path(root)
    out = [w for w in _cached_data_needs(root, now) if w["level"] == 4]
    refresh = _read_json(root / "state" / "refresh_daily.json")
    said = refresh.get("said")
    if not isinstance(said, dict):
        return out
    ran = refresh.get("ran_s")
    when = "time not recorded"
    if isinstance(ran, (int, float)) and 0 < ran < 32503680000:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(ran))
    for name, result in sorted(said.items()):
        if not isinstance(result, str) or not result.startswith("failed"):
            continue
        label = "U.S. M2" if name == "m2 us" else name
        out.append({"key": f"daily_{name}", "level": 4,
                    "text": f"{label} daily refresh {result}. Last saved attempt: {when}.",
                    "source": "Daily refresh report"})
    return out


def owner_needs(root: Path, bots: Optional[Dict[str, Any]] = None, programs: Optional[List[Dict[str, Any]]] = None,
                now: Optional[float] = None) -> List[Dict[str, Any]]:
    """Actions requiring the operator. The Live key check comes from the control status."""
    progs = {p.get("id"): p for p in programs or [] if isinstance(p, dict)}
    collector = progs.get("liquidations")
    out = [w for w in _cached_data_needs(Path(root), now)
           if w["level"] < 4 and (w["key"] != "need_liquidations" or (collector and not collector.get("running")))]
    live = (bots or {}).get("live") or {}
    if live and live.get("keys") is False:
        out.append({"key": "need_live_keys", "level": 1, "text": "Demo needs no key. For Live, enter your OKX key on this PC under First setup. "
                    "Never give it to a chat or an AI."})
    nx = live.get("next") or {}
    if nx.get("name") and not nx.get("applied"):
        out.append({"key": "need_live_restart", "level": 2, "text": (
            f"{nx['name']} is put on Live, but that approval does not count now. " + (LIVE_ORDER if live.get("running") else
                "Press Put on Live on the account again and type LIVE. Then press Start Live and type LIVE.") if live.get("start_problem") else
            f"{nx['name']} is put on Live but Live still runs its old choice: Stop Live, then Start Live and type LIVE."
            if live.get("running") else f"{nx['name']} is put on Live: Start Live and type LIVE to run it.")})
    return sorted(out, key=lambda w: w["level"])


def _release(root: Path):
    try:
        text = (Path(root) / "dashboard" / "release.txt").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None
    return re.fullmatch(r"([1-9][0-9]{0,5}) ([A-Za-z][A-Za-z0-9 -]{0,39})", text)


def installed_build(root: Path) -> Optional[int]:
    """Use installed release metadata, falling back to backup names on old desks."""
    release = _release(root)
    if release:
        return int(release[1])
    from tools.paths import folder

    try:
        newest = max((d.name for d in folder("backups", root).iterdir() if d.is_dir()
                      and re.match(r"\d{8}-\d{6}-", d.name) and re.search(r"-B\d+", d.name)), default="")
    except OSError:
        return None
    found = [int(n) for n in re.findall(r"-B(\d+)", newest)]
    return max(found) if found else None


def version_view(root: Path, programs: Optional[List[Dict[str, Any]]], dashboard_started_ms: int) -> Dict[str, Any]:
    """{build, old: [names still on older code]}: Demo and Live from the programs' own old_code check, the
    dashboard when its files changed after it started, the desktops when their release is not the Worker_local's."""
    root, old = Path(root), []
    sources = (real_file(root / name) for name in ("dashboard_server.py", "dashboard_data.py"))
    for f in (*sources, *(root / "dashboard").glob("*.html")):
        try:
            if int(f.stat().st_mtime * 1000) > dashboard_started_ms:
                old.append("Dashboard")
                break
        except OSError:
            pass
    old += [p["name"] for p in programs or [] if isinstance(p, dict) and p.get("old_code") and p.get("id") in ("live", "demo")]
    try:
        from tools.worker_farm import controller
        reading = controller.validated(root)   # one profile reading for both
        pcs, own = controller.machines(root, reading=reading), controller.roles(root, reading)[0]   # its release
        want = (pcs.get(own) or {}).get("release")
        old += [PC_NAMES.get(r, r) + " (desktop)" for r, m in pcs.items()
                if r != own and want and isinstance(m, dict) and m.get("release") and m["release"] != want]
    except Exception:  # noqa: BLE001  a missing profile just means no desktop check
        pass
    release = _release(root)
    if release:
        return {"build": int(release[1]), "name": release[2], "old": old}
    return {"build": None, "old": old}


def round_detail(root: Path) -> Dict[str, Any]:
    """the running round's stages and PCs in percent, from the receipts the Training page already reads
    (queue.total/done per stage, accepted parts per PC). {stages: [{stage, done, total, pct}], pcs: [{role, name, done, pct}]}."""
    from tools.worker_farm import controller
    reading = controller.validated(root)
    farm, _ = reading
    local, peers = controller.roles(root, reading)
    names = {role: PC_NAMES.get(role, role) for role in (local, *peers)}
    if farm:
        names.update(farm["peers"])
    stages, parts = [], {}
    for s in controller.training_status(root, reading).get("stages", []):
        if not s.get("current"):
            continue
        q = s.get("queue") or {}
        total, done = q.get("total"), q.get("done")
        if isinstance(total, int) and total > 0 and isinstance(done, int):
            stages.append({"stage": str(s.get("stage")).replace("_", " "), "done": min(done, total), "total": total,
                           "pct": min(100, 100 * done // total), "finished": bool(s.get("finished"))})
        for a in s.get("accepted") or []:
            if isinstance(a, dict) and a.get("worker") in names:
                parts[a["worker"]] = parts.get(a["worker"], 0) + 1
    every = sum(parts.values())
    return {"stages": stages, "pcs": [{"role": role, "name": name, "done": parts.get(role, 0),
                                       "pct": 100 * parts.get(role, 0) // every if every else 0}
                                      for role, name in names.items()]}
