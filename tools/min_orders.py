"""Minimum order per crypto X-Perp versus the 8% / 20% / 30% caps (read-only).

    py tools\\min_orders.py                    Demo, 100 USDC test equity
    py tools\\min_orders.py --env live         Live market data (public), 100 USDC
    py tools\\min_orders.py --equity 50

Uses the current OKX contract specs (ctVal, ctMult, minSz, lotSz) and the last price, and writes
logs/<env>/min_orders.json, which the dashboard shows with the time of the market data used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from state import atomic_write  # noqa: E402

from sizing import DEFAULT_LADDER, plan_size  # noqa: E402

TEST_EQUITY = 100.0


def _f(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def crypto_xperps(client, signed: bool) -> List[Dict[str, Any]]:
    path = "/api/v5/account/instruments" if signed else "/api/v5/public/instruments"
    rows = client.get(path, {"instType": "FUTURES"}, auth=signed) or []
    out = []
    for r in rows:
        if r.get("state") != "live":
            continue
        is_xperp = str(r.get("ruleType", "")).lower() == "xperp" or "XPERP" in str(r.get("instId", ""))
        cat = str(r.get("instCategory") or "1")
        if is_xperp and cat == "1":
            out.append(r)
    return out


def min_order_table(client, equity: float = TEST_EQUITY, ladder=DEFAULT_LADDER, signed: bool = False,
                    available_margin: Optional[float] = None, leverage: float = 3.0) -> Dict[str, Any]:
    insts = crypto_xperps(client, signed)
    tick = {t["instId"]: t for t in (client.get("/api/v5/market/tickers", {"instType": "FUTURES"}) or [])}
    rows = []
    for r in insts:
        t = tick.get(r["instId"]) or {}
        px = _f(t.get("last")) or _f(t.get("askPx"))
        spec = {"ct_val": _f(r.get("ctVal")), "ct_mult": _f(r.get("ctMult")) or 1.0,
                "ct_type": r.get("ctType") or "linear", "lot_sz": _f(r.get("lotSz")), "min_sz": _f(r.get("minSz"))}
        p = plan_size(equity, px, spec, ladder, leverage=leverage, available_margin=available_margin)
        rows.append({"inst_id": r["instId"], "base": r["instId"].split("-")[0], "settle_ccy": r.get("settleCcy"),
                     "ct_val": spec["ct_val"], "ct_val_ccy": r.get("ctValCcy"), "min_sz": spec["min_sz"],
                     "lot_sz": spec["lot_sz"], "price": px or None, "price_ts_ms": int(t.get("ts") or 0) or None,
                     "min_order_value": round(p["min_order_value"], 4) if px else None, "fits": p["fits"],
                     "cap_used": p["cap_pct"], "sz": p["sz"], "code": p["code"], "reason": p["reason"]})
    rows.sort(key=lambda x: (x["base"] != "BTC", x["min_order_value"] if x["min_order_value"] is not None else 1e18))
    ts = [x["price_ts_ms"] for x in rows if x["price_ts_ms"]]
    return {"equity": equity, "ladder": list(ladder), "leverage": leverage, "rows": rows,
            "market_data_ms": max(ts) if ts else None, "oldest_price_ms": min(ts) if ts else None,
            "generated_ms": int(time.time() * 1000), "signed_list": signed,
            "summary": {f"{c:.0%}": sum(1 for x in rows if x["fits"].get(f"{c:.0%}")) for c in ladder}}


def main(argv=None) -> int:
    from config import apply_env, load_settings, resolve_path
    from okx_client import OkxClient
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env", choices=("demo", "live"), default="demo")
    ap.add_argument("--equity", type=float, default=TEST_EQUITY)
    ap.add_argument("--public", action="store_true", help="use the public instrument list, not the account's")
    a = ap.parse_args(argv)
    s = apply_env(load_settings(), a.env)
    ok = s["okx"]
    c = OkxClient(ok["api_key"], ok["secret_key"], ok["passphrase"], ok["base_url"], ok.get("timeout_s", 10),
                  read_only=True, env=a.env)
    signed = c.has_credentials and not a.public
    ladder = (s.get("sizing") or {}).get("cap_ladder") or DEFAULT_LADDER
    t = min_order_table(c, a.equity, ladder, signed, leverage=float(s["instrument"].get("leverage", 3)))
    t["env"] = a.env
    out = resolve_path(s["logger"]["log_dir"]) / "min_orders.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, json.dumps(t, indent=1))
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((t["market_data_ms"] or 0) / 1000))
    print(f"{a.env.upper()} minimum orders at {a.equity:g} equity, market data {when} (local time)")
    print(f"{'market':<10}{'min order':>12}  " + "  ".join(f"{k:>4}" for k in t["summary"]))
    for r in t["rows"]:
        mv = f"{r['min_order_value']:.2f}" if r["min_order_value"] is not None else "n/a"
        print(f"{r['base']:<10}{mv:>12}  " + "  ".join(f"{'yes' if v else 'no':>4}" for v in r["fits"].values()))
    print("fits:", t["summary"], f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
