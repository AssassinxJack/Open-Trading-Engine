r"""Read-only multi-market scan report: Scout -> Filter -> Analyst -> Logger. Places no orders.

    py tools\scan_report.py              # uses settings.json (demo keys) for the signed instrument list
    py tools\scan_report.py --public     # no key: public demo instrument list instead (marked in the log)
    py tools\scan_report.py --no-backtest

Each run logs one watchlist (logger.candidate per market and strategy, then logger.scan_done) and,
unless --no-backtest, a walk-forward comparison of both strategies after costs (logger.strategy_result,
in_sample = data used for tuning, out_of_sample = held-out data). The dashboard's Scanner card reads it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import apply_env, load_settings, resolve_path, secrets_of  # noqa: E402
from sizing import plan_size, settle_balance  # noqa: E402
from okx_client import OkxClient                      # noqa: E402
from logger import DeskLogger                         # noqa: E402
from scanner import MarketScanner                     # noqa: E402
from filter import ScanFilter, contract_usd           # noqa: E402
from scanner_analyst import ScannerAnalyst, walk_forward  # noqa: E402
from analyst import _norm_candles                     # noqa: E402

PLACEHOLDER = "YOUR_DEMO"


class PublicListClient:
    """Keyless stand-in: answers the signed account-instrument call with the public demo list."""
    has_credentials = True   # tells the scanner a list is available; every call here is public

    def __init__(self, inner):
        self.inner = inner

    def get(self, path, params=None, auth=False):
        if path == "/api/v5/account/instruments":
            path, auth = "/api/v5/public/instruments", False
        return self.inner.get(path, params, auth=False)


def entry_plan(snap: dict, range_bars: int = 15):
    """Side and breakout reference from the last `range_bars` confirmed 1m bars before the latest one."""
    cs = [c for c in _norm_candles(snap.get("candles", [])) if str(c.get("confirm", "1")) == "1"]
    if len(cs) < range_bars + 1:
        return "LONG", None
    win, last = cs[-range_bars - 1:-1], cs[-1]["c"]
    hi, lo = max(c["h"] for c in win), min(c["l"] for c in win)
    return ("LONG", hi) if last >= (hi + lo) / 2 else ("SHORT", lo)


def size_plan(inst: dict, mid: float, equity: float, ladder, leverage: float = 3.0, available=None,
              fee: float = 0.0005) -> dict:
    """The size Executer would really send: 8% cap, then 20% / 30% only for the minimum order."""
    spec = {"ct_val": inst.get("ct_val"), "ct_mult": inst.get("ct_mult") or 1.0,
            "ct_type": inst.get("ct_type") or "linear", "lot_sz": inst.get("lot_sz"), "min_sz": inst.get("min_sz")}
    return plan_size(equity, mid or 0.0, spec, ladder, leverage=leverage, available_margin=available,
                     taker_fee_rate=fee or 0.0005)


def intended_size(inst: dict, mid: float, equity: float, cap_pct: float) -> float:
    cu = contract_usd(inst, mid) or 0.0
    lot, mn = float(inst.get("lot_sz") or 0), float(inst.get("min_sz") or 0)
    if cu <= 0 or lot <= 0:
        return 0.0
    n = math.floor(equity * cap_pct / cu / lot) * lot
    return round(max(n, mn), 10)


def history_1m(client, inst_id: str, bars: int) -> list:
    out, after = [], None
    while len(out) < bars:
        p = {"instId": inst_id, "bar": "1m", "limit": "100"}
        if after:
            p["after"] = after
        try:
            rows = client.get("/api/v5/market/history-candles", p)
        except Exception:  # noqa: BLE001
            break
        if not rows:
            break
        out.extend(rows)
        after = rows[-1][0]
        time.sleep(0.12)
    rows = [r for r in out if len(r) > 8 and str(r[8]) == "1"]
    return sorted(_norm_candles(rows), key=lambda c: c["ts"])[-bars:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--settings", default=str(ROOT / "settings.json"))
    ap.add_argument("--public", action="store_true", help="no key: use the public demo instrument list")
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--history-bars", type=int, default=1440, help="1m bars per market for the walk-forward test")
    ap.add_argument("--equity", type=float, default=None,
                    help="equity used to size the order (default: the account's settlement-currency equity, "
                         "or 100 without a key)")
    ap.add_argument("--env", choices=("demo", "live"), default="demo", help="market data / keys (default demo)")
    ap.add_argument("--out", default=None, help="also write the report JSON here")
    a = ap.parse_args()

    p = Path(a.settings)
    s = apply_env(load_settings(p if p.exists() else ROOT / "settings.example.json"), a.env)
    ok = s["okx"]
    have_key = bool(ok.get("api_key")) and PLACEHOLDER not in str(ok.get("api_key"))
    public = a.public or not have_key
    raw = OkxClient(ok["api_key"] if have_key else "", ok["secret_key"] if have_key else "",
                    ok["passphrase"] if have_key else "", ok["base_url"], ok.get("timeout_s", 10), read_only=True,
                    env=a.env)
    client = PublicListClient(raw) if public else raw
    L = DeskLogger(resolve_path(s["logger"]["log_dir"]), secrets=secrets_of(s), echo=False)

    equity, fee, available = a.equity, None, None
    if not public:
        try:
            fb = settle_balance(raw.get("/api/v5/account/balance", {}, auth=True), "USDC")
            equity = equity if equity is not None else fb["equity"]
            available = fb["available"]
        except Exception:  # noqa: BLE001
            pass
        try:
            tf = raw.get("/api/v5/account/trade-fee", {"instType": "FUTURES"}, auth=True)[0]
            fee = abs(float(tf.get("takerU") or tf.get("taker")))
        except Exception:  # noqa: BLE001
            fee = None
    equity = 100.0 if equity is None else equity
    cap = float(s.get("executor", {}).get("max_position_pct_of_equity", 0.08))
    ladder = [cap] + [c for c in ((s.get("sizing") or {}).get("cap_ladder") or [0.08, 0.20, 0.30])[1:] if c <= 0.30]
    lev = float(s["instrument"].get("leverage", 3))

    sc = MarketScanner(client, s, L)
    res = sc.scan()
    sid = res["scan_id"]
    L.log("SCANNER", "scan_start", ref=sid, scan_id=sid, instrument_list="public (no key)" if public else "signed demo account",
          equity_for_sizing=round(equity, 2), cap_pct=cap, cap_ladder=ladder, env=a.env,
          taker_fee_rate=fee if fee is not None else "placeholder 0.0005 (no key)")
    flt = ScanFilter(s.get("filter_scan") or s.get("scan_filter"))
    verdicts = {}
    for d in res["candidates"]:
        iid = d["inst_id"]
        if not d.get("funding"):
            # Scout's single instId=ANY call is often rate-limited (code 50011); fetch this contract's row instead
            try:
                fr = raw.get("/api/v5/public/funding-rate", {"instId": iid})
                time.sleep(0.11)
                if fr:
                    d["funding"] = fr[0]
                    d["errors"] = [e for e in d.get("errors") or [] if not str(e).startswith("funding-rate request failed")]
            except Exception:  # noqa: BLE001
                pass
        # discovery keeps only instCategory "1" (crypto) contracts, so every candidate here is crypto
        d.setdefault("inst_category", (d.get("instrument") or {}).get("inst_category") or "1")
        side, ref = entry_plan(d, int(s.get("analyst", {}).get("range_bars", 15)))
        bid, ask = d.get("bid_px"), d.get("ask_px")
        mid = (bid + ask) / 2 if bid and ask else (d.get("mark_px") or 0)
        plan = size_plan(d.get("instrument") or {}, mid, equity, ladder, lev, available, fee or 0.0005)
        size = plan["sz"] or (d.get("instrument") or {}).get("min_sz") or 0.0
        r = flt.check_candidate(d, side, size, ref, fee)
        if not plan["sz"]:  # Executer would skip this market: say why on the dashboard
            r.approved = False
            r.reasons = [f"{plan['code']}: {plan['reason']}"] + list(r.reasons)
        r.metrics.update(cap_used=plan["cap_pct"], min_order_value=round(plan["min_order_value"], 4),
                         cap_fits=plan["fits"], planned_sz=plan["sz"])
        L.log("FILTER", "candidate_approved" if r.approved else "candidate_rejected", ref=r.snapshot_id,
              inst_id=iid, scan_id=sid, reasons=r.reasons, metrics=r.metrics)
        m = r.metrics
        costs = {"fee_bps": m.get("fee_bps"), "spread_bps": m.get("spread_cost_bps", m.get("spread_bps")),
                 "slippage_bps": m.get("slippage_bps"), "funding_bps": m.get("funding_cost_bps"),
                 "total_bps": m.get("round_trip_cost_bps"), "size_usd": m.get("notional_usd")}
        verdicts[iid] = (r, costs, side, size)

    sizes = {iid: v[0].metrics.get("planned_sz") or 0.0 for iid, v in verdicts.items()}
    ranked = ScannerAnalyst().scan_pass(res["candidates"], flt, lambda snap: sizes.get(snap.get("inst_id"), 0.0),
                                        fee, None, scan_id=sid)
    rows = ranked["qualified"] + ranked["rejected"]
    # Log every market and strategy with costs: Analyst's per-side Filter verdict when a signal fired,
    # otherwise this market's check at the planned side, so each watchlist row shows estimated costs.
    for n, r in enumerate(rows):
        v, costs, side, size = verdicts[r["inst_id"]]
        why = r.get("reason") or ""
        codes = ([x.split(":")[0].strip() for x in why[len("filter rejected: "):].split("; ")]
                 if why.startswith("filter rejected: ") else [x.split(":")[0].strip() for x in v.reasons])
        L.candidate(sid, r["inst_id"], r["strategy"], r["action"], r.get("score"), why, r["qualified"],
                    costs=costs, reject_codes=list(dict.fromkeys(codes)) or None,
                    rank=n + 1 if r["qualified"] else None, raw_score=r.get("raw_score"),
                    filter_market="pass" if v.approved else "fail", intended_size=size)
    L.scan_done(sid, len(verdicts), len({r["inst_id"] for r in ranked["qualified"]}), decision=ranked["decision"])
    report = {"scan_id": sid, "instrument_list": "public (no key)" if public else "signed demo account",
              "equity_for_sizing": round(equity, 2), "taker_fee_rate": fee, "decision": ranked["decision"],
              "excluded": res["excluded"],
              "markets": [{"inst_id": iid, "filter": "pass" if v[0].approved else "fail", "reasons": v[0].reasons,
                           "costs": v[1], "side": v[2], "size": v[3], "cap_used": v[0].metrics.get("cap_used"),
                           "min_order_value": v[0].metrics.get("min_order_value"),
                           "cap_fits": v[0].metrics.get("cap_fits")} for iid, v in verdicts.items()],
              "signals": [{k: r.get(k) for k in ("inst_id", "strategy", "action", "raw_score", "score", "qualified", "reason")}
                          for r in rows]}

    if not a.no_backtest:
        passed = [iid for iid, v in verdicts.items() if v[0].approved]   # only markets that cleared Filter
        agg = {}
        for iid in passed:
            c1 = history_1m(raw, iid, a.history_bars)
            if len(c1) < 300:
                continue
            cost = verdicts[iid][1].get("total_bps") or 25.0
            wf = walk_forward(c1, cost)
            for strat in ("breakout", "accel"):
                for split, key in (("in_sample", "tune"), ("out_of_sample", "holdout")):
                    r = wf[strat][key]
                    g = agg.setdefault((strat, split), {"trades": 0, "net": 0.0, "cost": 0.0, "wins": 0.0,
                                                        "start": None, "end": None, "markets": []})
                    g["trades"] += r["trades"]; g["net"] += r["total_net_bps"]; g["cost"] += r["trades"] * cost
                    g["wins"] += (r["win_rate"] or 0) * r["trades"]; g["markets"].append(iid)
                    lo, hi = (c1[0]["ts"], wf["split_ts"]) if split == "in_sample" else (wf["split_ts"], c1[-1]["ts"])
                    g["start"] = lo if g["start"] is None else min(g["start"], lo)
                    g["end"] = hi if g["end"] is None else max(g["end"], hi)
        names = {"breakout": "range_breakout_15", "accel": "volume_acceleration"}
        report["strategies"] = []
        for (strat, split), g in sorted(agg.items()):
            row = dict(strategy=names[strat], split=split, trades=g["trades"], net_bps_total=round(g["net"], 1),
                       gross_bps_total=round(g["net"] + g["cost"], 1), cost_bps_total=round(g["cost"], 1),
                       win_rate=round(g["wins"] / g["trades"], 3) if g["trades"] else None, max_drawdown_bps=None,
                       period_start_ms=g["start"], period_end_ms=g["end"],
                       tuned_period="first 60% of each market's history", markets=g["markets"],
                       exit_mode="fixed_0.6pct_15bar")
            L.strategy_result(**row)
            report["strategies"].append(row)
    L.close()
    txt = json.dumps(report, indent=2, default=str)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
