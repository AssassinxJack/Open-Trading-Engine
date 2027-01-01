"""One-off OKX DEMO check that the close-only, mark-price stop works for the configured contract.

    py tools\verify_demo_stop.py

Opens the minimum size (one lot) LONG on OKX Demo Trading through the real Executor and Risk code,
lets Risk place its stop, reads it back from OKX, amends it by 10 ticks, then closes the position and
lets Risk cancel the leftover stop. Every request carries x-simulated-trading: 1 (demo money only).
"""
import sys, time, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import load_settings, require_credentials, secrets_of
from okx_client import OkxClient
from logger import DeskLogger
from state import StateStore
from scout import Scout
from risk import RiskManager
from executor import Executor
s = load_settings(ROOT / "settings.json")
s["risk"]["cooldown_after_exit_s"] = 0
require_credentials(s)
ok = s["okx"]
c = OkxClient(ok["api_key"], ok["secret_key"], ok["passphrase"], ok["base_url"])
L = DeskLogger(ROOT / "logs" / "verify", secrets=secrets_of(s), echo=True)
st = StateStore(ROOT / "state" / "verify_state.json")
spec, val, errs = Scout(c, s, L).validate_instrument(force=True)
assert val, errs
risk = RiskManager(c, s, st, spec, L)
ex = Executor(c, s, L, st, on_fill=risk.on_fill)
ex.load_account_config()
ex.ensure_leverage()
print("reconcile", ex.reconcile(), risk.reconcile())
now = int(time.time()*1000)
mark = float(c.get("/api/v5/public/mark-price", {"instType": "FUTURES", "instId": spec.inst_id})[0]["markPx"])
sid = f"verify{now}"
sig = {"signal_id": sid, "action": "LONG", "score": 1, "snapshot_ts": now, "created_ts": now, "ref_px": mark}
ra = risk.pre_trade_check(sig, ex.equity_usd())
appr = {m: {"signal_id": sid, "snapshot_ts": now, "approved": True, "reason": "manual verification", "at_ms": now} for m in ("FILTER", "ANALYST")}
appr["RISK"] = ra
print("risk", ra)
# equity * cap must be >= one min contract; compute cap so exactly minSz fits
eq = ex.equity_usd(); ex.cap_pct = (spec.min_sz * mark * 1.5) / eq
r = ex.try_enter(sig, appr, spec, mark)
print("entry", r)
time.sleep(2)
stops = risk.fetch_our_stops()
print("stops", json.dumps([{k: a.get(k) for k in ("algoId","slTriggerPx","slTriggerPxType","sz","reduceOnly","state","side")} for a in stops]))
# amendment test: tighten by 10 ticks via the risk helper
stop = st.get("stop"); print("state stop", stop)
ok_amend = risk._amend(stop, new_px=round(stop["px"] + 10*spec.tick_sz, 1))
print("amend ok", ok_amend, st.get("stop"))
# close remaining exposure via Risk's close path, then let Risk handle flat
live = risk.fetch_position(); print("live", live)
print("close", risk._close_remaining(live, "verification done"))
time.sleep(3)
print("protect", risk.protect())
print("after", risk.fetch_position(), [a.get("algoId") for a in risk.fetch_our_stops()])

st_stop = [a for a in stops if a.get("slTriggerPxType") == "mark" and a.get("reduceOnly") == "true"]
print("\nRESULT:", "OKX Demo ACCEPTED the mark-price, close-only stop" if st_stop and ok_amend
      else "stop NOT verified, see output above")
