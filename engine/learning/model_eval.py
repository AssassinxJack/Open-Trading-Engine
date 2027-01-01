"""Held-out comparison after costs, per environment profile: the base strategy, LightGBM Assist, TimesFM Assist and
both together, on the same signals. Read-only: cached OKX candles (data/candles), no key, no orders.

    python tools\\model_eval.py --profile live      (or demo; --candles-dir, --rule, --leverage to override)
    "Veto test.bat" runs it (B6): the veto test, breakout with and without the models side by side.

Held-out period: from the LightGBM model's test start (models/lightgbm_entry*.json), or the first cached candle when
that is later, to the end of the cached data: data it was not trained on; the part after its training run is shown on
its own. Every strategy signal in it is
decided by assist.evaluate, the bot's own decision code, with what the bot would have had at that minute:
* LightGBM: the model the bot loads for the profile's exit rule (models/lightgbm_entry_<rule>.txt, else the shared
  one, flagged when it was trained on another exit rule), on the 1m candles up to the decision.
* TimesFM: the forecast for the candle size this trade's exit rule uses (assist.trade_bar: auto picks it from the
  ATRs like RISK will), made from the latest completed candle of that size, one candle ahead.
Kept signals are ranked by their final score and traded in time order with the bot's exit rules, costs, funding,
one position per market and at most risk.max_positions at once (backtest.chronological). Observe mode is the base.
Results: trades, net return on equity at the profile's leverage, and the largest drawdown including open positions
(marked to the 1m close every minute). Costs are listed per part; the minimum order per market comes from OKX's
public instrument list.
"""
from __future__ import annotations

import argparse
import bisect
import calendar
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from state import atomic_write  # noqa: E402
import assist  # noqa: E402
import backtest as bt  # noqa: E402
from analyst import AnalystConfig  # noqa: E402
from config import DEFAULTS, apply_env, with_leverage  # noqa: E402
from risk import atr_from_candles  # noqa: E402
from scanner_analyst import AccelConfig  # noqa: E402

M1 = assist.M1
VARIANTS = {"basis (geen modellen / observe)": ("off", "off"), "LightGBM assist": ("assist", "off"),
            "TimesFM assist": ("off", "assist"), "beide assist": ("assist", "assist")}
# Replay defaults for comparing the model variants. Demo uses cached prices from the matching Live markets.
PROFILES = {"live": {"rule": "auto_bodem", "leverage": 10, "coins": None},
            "demo": {"rule": "atr_5m_bodem", "leverage": 10,
                     "coins": ("BTC", "ETH", "HYPE", "NEAR", "DOGE", "UNI", "ONDO", "XRP")}}


class ReplayHub:
    """What the bot's ModelHub would have answered for one signal: per candle size the ATR and forecast."""

    def __init__(self, p, by_bar):
        self.p, self.by_bar = p, by_bar

    def lightgbm_p(self, feats):
        return self.p

    def forecast(self, inst_id, bar=None):
        return self.by_bar.get(bar)


def complete_bars(c1: List[Dict[str, Any]], step: int) -> List[Dict[str, Any]]:
    """Candles of `step` built only from complete, contiguous 1m candles."""
    n, groups = step // M1, {}
    for b in c1:
        groups.setdefault(b["ts"] // step * step, []).append(b)
    return [{"ts": k, "o": g[0]["o"], "h": max(b["h"] for b in g), "l": min(b["l"] for b in g), "c": g[-1]["c"]}
            for k, g in sorted(groups.items()) if len(g) == n and g[-1]["ts"] - g[0]["ts"] == (n - 1) * M1]


def profile_settings(rule: str, lev: int) -> Dict[str, Any]:
    return with_leverage(apply_env({**DEFAULTS, "exit_rule": {"live": rule}}, "live"), lev)


def lightgbm_model(rule: str, model_file: str):
    """The file the bot loads for this exit rule, its metadata, and a note when it was trained on other exits."""
    from config import EXIT_KEYS
    f = assist.model_path(model_file, rule)
    if not f.exists():
        f = assist.model_path(model_file)
    meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
    s = profile_settings(rule, 3)
    trained = meta.get("exit_rules") or {}
    note = None if all(trained.get(k) == s["risk"].get(k) for k in EXIT_KEYS) else \
        f"trained on {trained.get('exit_rule')}, profile uses {rule}"
    return f, meta, note


def open_drawdown(trades, candles, cap_pct: float, cost_bps: float, funding_bps_8h: float) -> float:
    """Largest fall of equity (in % of equity) with open trades marked to every 1m close: realized results plus
    each open trade's result if closed at that minute (all costs and the funding so far counted)."""
    idx = {m: {b["ts"]: n for n, b in enumerate(c)} for m, c in candles.items()}
    unreal: Dict[int, float] = {}
    for t in trades:
        c1, sgn = candles[t["inst_id"]], 1 if t["side"] == "long" else -1
        i0, i1 = idx[t["inst_id"]][t["entry_ts"]], idx[t["inst_id"]].get(t["exit_ts"], len(c1) - 1)
        entry = c1[i0]["o"]
        for b in c1[i0:i1]:
            held_h = (b["ts"] + M1 - t["entry_ts"]) / 3_600_000
            u = sgn * (b["c"] / entry - 1) * 1e4 - cost_bps - funding_bps_8h * held_h / 8
            unreal[b["ts"]] = unreal.get(b["ts"], 0.0) + u
    exits = sorted((t["exit_ts"], t["net_bps"]) for t in trades)
    xs, cum, k, peak, dd = [e for e, _ in exits], 0.0, 0, 0.0, 0.0
    for ts in sorted(set(unreal) | set(xs)):
        while k < len(exits) and exits[k][0] <= ts:
            cum += exits[k][1]
            k += 1
        eq = (cum + unreal.get(ts, 0.0)) / 1e4 * cap_pct * 100
        peak, dd = max(peak, eq), max(dd, peak - eq)
    return round(dd, 2)


def min_orders(markets: List[str], candles, s) -> Dict[str, Any]:
    """Minimum order per market in USD at the last cached price, and the equity the bot needs to trade it
    (it may go up to 30% of equity at 3x when 8% is too small; the share grows with the leverage)."""
    try:
        from okx_client import OkxClient
        rows = {r["instId"]: r for r in OkxClient(env="live", read_only=True).get(
            "/api/v5/public/instruments", {"instType": "FUTURES"}) or []}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    lev = float(s["instrument"]["leverage"])
    out = {}
    for m in markets:
        r = rows.get(m)
        if not r:
            continue
        usd = float(r["minSz"]) * float(r["ctVal"]) * candles[m][-1]["c"]
        out[m] = {"min_order_usd": round(usd, 2), "equity_needed_usd": round(usd / (0.30 * lev / 3), 2)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Held-out comparison: base vs LightGBM / TimesFM Assist (read-only).")
    ap.add_argument("--profile", choices=list(PROFILES), default="live")
    ap.add_argument("--rule", default=None, help="exit rule (default: the profile's)")
    ap.add_argument("--leverage", type=int, default=None)
    ap.add_argument("--candles-dir", default=str(ROOT / "data" / "candles"))
    ap.add_argument("--model-file", default=None, help="default: settings models.lightgbm.model_file")
    ap.add_argument("--fee-bps", type=float, default=5.0, help="taker fee per side")
    ap.add_argument("--slip-bps", type=float, default=2.0, help="half the spread plus slippage, per side")
    ap.add_argument("--funding-bps-8h", type=float, default=1.0)
    ap.add_argument("--out-dir", default=str(ROOT / "logs" / "backtest"), help="where the result (.json) goes")
    a = ap.parse_args(argv)
    prof = PROFILES[a.profile]
    rule, lev = a.rule or prof["rule"], a.leverage or prof["leverage"]
    s = profile_settings(rule, lev)
    mcfg = assist.models_cfg(s)
    cost = 2 * (a.fee_bps + a.slip_bps)
    model, meta, note = lightgbm_model(rule, a.model_file or mcfg["lightgbm"]["model_file"])
    cut = int(meta["split_ms"])
    trained_until = calendar.timegm(time.strptime(meta["period"]["to"], "%Y-%m-%d %H:%M UTC")) * 1000
    files = sorted(Path(a.candles_dir).glob("*_1m.json"))
    candles = {}
    for f in files:
        m = f.name[:-len("_1m.json")]
        if prof["coins"] and m.split("-")[0] not in prof["coins"]:
            continue
        c = json.loads(f.read_text(encoding="utf-8"))   # read only
        if c and c[-1]["ts"] > cut:
            candles[m] = c
    if not candles:
        print(f"No cached candles after {time.strftime('%Y-%m-%d', time.gmtime(cut / 1000))} in {a.candles_dir}: "
              "nothing the model has not seen.", flush=True)
        return 1
    t1 = max(c[-1]["ts"] for c in candles.values())
    cut = max(cut, min(c[0]["ts"] for c in candles.values()))
    if cut >= t1:
        print("The cached candles end before the test period. Newer candles are needed.", flush=True)
        return 1
    an_fields = AnalystConfig.__dataclass_fields__
    an = AnalystConfig(**{k: v for k, v in s["analyst"].items() if k in an_fields})
    strategies = tuple(s["analyst"].get("strategies") or ("breakout",))
    ctx, period = int(mcfg["timesfm"].get("context", 256)), int(s["risk"].get("atr_period", 14))
    bars = assist.forecast_bars(s)
    print(f"[{a.profile}] regel {rule}, {lev}x, {len(candles)} markten, LightGBM {model.name}"
          f"{' (' + note + ')' if note else ''}, TimesFM op {', '.join(bars)}", flush=True)

    # signals of the held-out period with what each model had at the decision minute
    sigs, need = {}, {}
    for m, c1 in candles.items():
        cb = {b: complete_bars(c1, assist.BAR_MS[b]) for b in bars}
        cts = {b: [x["ts"] for x in cb[b]] for b in bars}
        rows = []
        for sg in bt.signals(c1, an, AccelConfig(), an.min_score, cost, m, strategies):
            decision = c1[sg["i"]]["ts"] + M1
            if decision < cut:
                continue
            hist = c1[max(0, sg["i"] - assist.HISTORY + 1):sg["i"] + 1]
            by_bar = {}
            for b in bars:
                step = assist.BAR_MS[b]
                close = decision // step * step
                k = bisect.bisect_left(cts[b], close)                  # candles of this size closed by `close`
                done = cb[b][:k]
                info = {"atr": atr_from_candles(done[-(period + 5):], period),
                        "error": f"no {b} forecast (too few consecutive candles)"}
                tail = assist.contiguous_tail(done, step, ctx) if done else []
                if tail and tail[-1]["ts"] + step == close and len(tail) >= assist.MIN_CONTEXT:
                    info["key"] = (m, b, close)
                    need.setdefault((m, b, close), [x["c"] for x in tail])
                by_bar[b] = info
            tb = assist.trade_bar(ReplayHub(None, by_bar), s, m, hist[-1]["c"])
            rows.append({"sg": sg, "decision": decision, "hist": hist, "by_bar": by_bar, "bar": tb,
                         "x": assist.features(hist, sg["action"], sg["raw"])})
        sigs[m] = rows
    keys = sorted({r["by_bar"][r["bar"]]["key"] for rows in sigs.values() for r in rows
                   if "key" in r["by_bar"].get(r["bar"], {})})
    n_sig = sum(len(v) for v in sigs.values())
    print(f"{n_sig} signals in the test period, {len(keys)} TimesFM predictions required. Loading TimesFM ...", flush=True)
    tfm = assist.TimesFM(mcfg["timesfm"])
    fc: Dict[tuple, Dict[str, Any]] = {}
    t = time.time()
    for k in range(0, len(keys), 64):
        chunk = keys[k:k + 64]
        for key, (med, lo, hi) in zip(chunk, tfm.predict([need[c] for c in chunk])):
            step = assist.BAR_MS[key[1]]
            fc[key] = {"close": med, "lo": min(lo, med), "hi": max(hi, med), "target_ms": key[2] + step,
                       "made_ms": key[2]}
        if k // 64 % 10 == 0:
            print(f"  {min(k + 64, len(keys))}/{len(keys)} ({time.time() - t:.0f}s)", flush=True)
    for rows in sigs.values():
        for r in rows:
            for b, info in r["by_bar"].items():
                if info.get("key") in fc:
                    info.update(fc[info["key"]])
                    info.pop("error")

    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(model))
    for rows in sigs.values():
        xs = [assist.for_model(booster, r["x"]) for r in rows if r["x"] is not None]   # an older model: fewer inputs
        ps = iter(booster.predict(xs).tolist()) if xs else iter(())
        for r in rows:
            r["p"] = next(ps) if r["x"] is not None else None

    risk, cap = s["risk"], float(s["executor"]["max_position_pct_of_equity"])
    mx = int(risk.get("max_positions", 3))
    results = {}
    for name, (lg_mode, tf_mode) in VARIANTS.items():
        sv = {**s, "models": {**mcfg, "live": {"lightgbm": lg_mode, "timesfm": tf_mode}}}
        kept: Dict[str, List[Dict[str, Any]]] = {}
        problems: Dict[str, int] = {}
        for m, rows in sigs.items():
            kept[m] = []
            for r in rows:
                sg = r["sg"]
                rec = assist.evaluate(ReplayHub(r["p"], r["by_bar"]), sv, "live", m, sg["action"], sg["score"],
                                      sg["raw"], an.min_score, r["hist"], r["decision"])
                for mdl in assist.MODELS:
                    pr = (rec.get(mdl) or {}).get("problem")
                    if pr:
                        problems[f"{mdl}: {pr}"] = problems.get(f"{mdl}: {pr}", 0) + 1
                if rec["decision"] == "enter":
                    kept[m].append(dict(sg, rank_score=rec["final_score"]))
        trades = bt.chronological(candles, kept, risk, cost, a.funding_bps_8h, mx)
        summ = bt.summarize(trades, cap, cut, t1)
        new = [t for t in trades if t["entry_ts"] >= trained_until]
        funding_paid = sum(a.funding_bps_8h * t["hold_min"] / 60 / 8 for t in trades)
        summ.update(signals=n_sig, signals_kept=sum(len(v) for v in kept.values()),
                    max_drawdown_open_pct=open_drawdown(trades, candles, cap, cost, a.funding_bps_8h),
                    after_training={"trades": len(new), "total_pct": bt.summarize(new, cap, cut, t1)["total_pct"]},
                    costs_pct_of_equity={"fees": round(len(trades) * 2 * a.fee_bps / 1e4 * cap * 100, 2),
                                         "spread_slippage": round(len(trades) * 2 * a.slip_bps / 1e4 * cap * 100, 2),
                                         "funding": round(funding_paid / 1e4 * cap * 100, 2)},
                    model_problems=problems)
        results[name] = summ
    iso = lambda ms: time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ms / 1000))  # noqa: E731
    out = {"profile": a.profile, "exit_rule": rule, "leverage": lev, "position_pct_of_equity": round(cap * 100, 2),
           "max_positions": mx, "held_out": {"from": iso(cut), "to": iso(t1), "model_trained_until": iso(trained_until)},
           "markets": sorted(candles), "costs_bps": {"fee_per_side": a.fee_bps, "spread_slippage_per_side": a.slip_bps,
                                                     "round_trip": cost, "funding_per_8h": a.funding_bps_8h},
           "lightgbm": {"model": model.name, "note": note}, "timesfm_bars": bars,
           "min_orders": min_orders(sorted(candles), candles, s), "variants": results}
    f = Path(a.out_dir) / f"model_eval_{a.profile}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(f, json.dumps(out, indent=1, default=str))
    print(f"\n[{a.profile}] {rule}, {lev}x ({cap * 100:.1f}% of equity per position), up to {mx} at once. "
          f"Test period {iso(cut)} to {iso(t1)}. Costs {cost:g} bps plus funding of {a.funding_bps_8h:g} bps per 8 hours.")
    print(f"{'Variant':34} {'signals':>9} {'trades':>6} {'net%':>7} {'1st half':>8} {'2nd half':>8} "
          f"{'drawdown':>8} {'+open':>6} {'after training':>12}")
    for name, v in results.items():
        print(f"{name:34} {v['signals_kept']:>9} {v['trades']:>6} {v['total_pct']:>7} {v['first_half_pct']:>8} "
              f"{v['second_half_pct']:>8} {v['max_drawdown_pct']:>8} {v['max_drawdown_open_pct']:>6} "
              f"{v['after_training']['trades']:>4} tr {v['after_training']['total_pct']:>5}")
    print(f"Saved: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
