"""Read the Live account configuration, balances, minimum-order estimates, and closed trades for the local diagnostics report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from state import atomic_write  # noqa: E402


def run_live_check(settings) -> int:
    from config import ConfigError, apply_env, require_credentials, resolve_path
    from okx_client import OkxClient, OkxError
    import trade_history
    from sizing import settle_balance, settlement_currency
    from tools.min_orders import TEST_EQUITY, min_order_table

    s = apply_env(settings, "live")
    try:
        require_credentials(s)
    except ConfigError as e:
        print(f"Config error: {e}")
        return 2
    ok = s["okx"]
    c = OkxClient(ok["api_key"], ok["secret_key"], ok["passphrase"], ok["base_url"], ok.get("timeout_s", 10),
                  read_only=True, env="live")
    log_dir = resolve_path(s["logger"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    report = {"env": "live", "read_only": True, "warnings": []}
    try:
        cfg = (c.get("/api/v5/account/config", {}, auth=True) or [{}])[0]
    except OkxError as e:
        print(f"Live key rejected by OKX: {e}")
        return 2
    perms = [p.strip() for p in str(cfg.get("perm") or "").split(",") if p.strip()]
    report.update(permissions=perms, account_level=cfg.get("acctLv"), pos_mode=cfg.get("posMode"))
    if "withdraw" in perms:
        report["warnings"].append("This key has WITHDRAW permission. Delete it and create one with Read + Trade only.")
    inst_id = s["instrument"]["inst_id"]
    inst = (c.get("/api/v5/public/instruments", {"instType": "FUTURES", "instId": inst_id}) or [{}])[0]
    settle = settlement_currency(inst_id, inst.get("settleCcy") or "USDC", cfg)
    bal = c.get("/api/v5/account/balance", {}, auth=True) or []
    funds = settle_balance(bal, settle)
    report.update(inst_id=inst_id, inst_state=inst.get("state"), settle_ccy=settle, funds=funds,
                  balances=[{"ccy": d.get("ccy"), "eq": d.get("eq"), "avail": d.get("availBal")}
                            for d in (bal[0].get("details") if bal else []) or []])
    if not funds["equity"]:
        report["warnings"].append(f"No {settle} in the trading account: other currencies (e.g. EUR) do not count as "
                                  f"margin for {inst_id}. Convert some to {settle} in the OKX app first.")
    lev = float(s["instrument"].get("leverage", 3))
    ladder = (s.get("sizing") or {}).get("cap_ladder")
    report["min_orders_actual"] = min_order_table(c, funds["equity"] or 0.0, ladder, signed=True,
                                                  available_margin=funds["available"], leverage=lev)
    test = min_order_table(c, TEST_EQUITY, ladder, signed=True, leverage=lev)
    test["env"] = "live"
    atomic_write((log_dir / "min_orders.json"), json.dumps(test, indent=1))
    try:
        tv = trade_history.refresh(c, log_dir, int(s.get("trades", {}).get("history_days", 90)))
        report["closed_trades"] = {"rows": len(tv["rows"]), "totals": tv["totals"]}
    except Exception as e:  # noqa: BLE001
        report["closed_trades"] = {"error": f"{type(e).__name__}: {e}"}
    report["orders_enabled_in_settings"] = bool((s.get("live") or {}).get("orders_enabled"))
    atomic_write((log_dir / "live_check.json"), json.dumps(report, indent=1, default=str))

    print("OKX Europe LIVE check (read-only, no orders sent)")
    print(f"  permissions: {', '.join(perms) or 'unknown'}   account level {cfg.get('acctLv')}   {cfg.get('posMode')}")
    print(f"  {settle} equity {funds['equity']:.2f}, available {funds['available']:.2f} "
          f"(whole account {funds['total_eq_usd']:.2f} USD)")
    btc = next((r for r in report["min_orders_actual"]["rows"] if r["inst_id"] == inst_id), None)
    if btc:
        print(f"  {inst_id}: minimum order {btc['min_order_value']} {settle}; {btc['reason'] or btc['code']}")
    print(f"  at {TEST_EQUITY:g} {settle} test equity, markets whose minimum order fits: {test['summary']}")
    for w in report["warnings"]:
        print("  WARNING:", w)
    print(f"  live orders enabled in settings.json: {report['orders_enabled_in_settings']}")
    print(f"  details: {log_dir / 'live_check.json'}")
    return 0
