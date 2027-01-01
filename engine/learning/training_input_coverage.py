"""Report source, fit and decision coverage alongside versioned loss evidence.

    report(root, now) -> dict          read only
    write(root, now) -> dict           the same, saved to logs/training/training_input_coverage.json (opt-in per round)

Sections use existing receipts and bounded source checks.
  sources     per input folder of the newest B151 manifest: files, bytes, newest file (as recorded at that round) and
              the folder's age now; the publication contract per input group (TIMING).
  fit         per model in that manifest: its sha256, the features it was fitted with (the model's .json), the
              B165 CAUSAL inputs it lacks; per bounded recipe selector the inputs with positive gain; B171b's measured
              per-column coverage of each input group.
  decisions   the newest closed trades of the B67 store (Live and paper apart, at most TAIL_BYTES read from the end):
              the finite share of every fitted feature in their decision-time rows.
  losses      the same trades, causal only (closed at or before now): per source, strategy, regime, entry, exit rule
              and exit reason: trades, losers, near misses (losers that stood >= NEAR_BPS in profit), net, mean
              slippage and fees. Synthetic counterfactual rows (B186 recipe outcomes) are counted apart, never mixed.
  value       incremental value only where a frozen matched comparison observed it: B171b ablation verdicts and B183
              offline comparison statuses. A logged value alone is never evidence.
  waits       every missing receipt or provenance gap, as WAIT lines.
Nothing reads keys, the network, or a protected file; nothing is fitted, ordered or changed.
"""
from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List

from log_io import jsonl_records
from state import atomic_write

TIMING = {
    "rates": "Unavailable: FRED rate histories have no recorded vintages in this archive.",
    "macro": "Contract (B72): S&P/VIX from next NYSE session 16:30 UTC, Fear & Greed from its UTC day; "
             "10-day freshness. The latest-only FRED dollar history has no vintages.",
    "ETF": "Contract (B107/B171a): Farside market day + 1 day at 12:00 UTC, 5-day freshness; "
           "unpublished totals stay missing. Final totals have no per-row publication/revision timestamp.",
    "on-chain": "Coin Metrics: require actual status timestamps for both flow legs (and both active-address "
                "observations); use no earlier than the B110 next-day 12:00 UTC gate, fresh for 3 days from that gate.",
    "stablecoin": "B49/B246: both supply series from the next UTC day and from their recorded fetch times; "
                  "7-day comparison, 3 UTC days fresh.",
    "premium/book": "Exact: Binance closed minute and book snapshots strictly before decision (2 minutes fresh); "
                    "Coinbase BTC/USD hourly close matched to the same Binance BTC close (2 hours since close).",
    "Coinalyze": "Contract (B108): previous closed day out from 01:00 UTC, at most 3 days since its close. "
                 "Zeros in funding and liquidation components have ambiguous venue coverage.",
    "news": "Contract (B113): completed UTC GDELT hours only, inside archived coverage and with enough prior hours.",
    "whales": "Contract (B118): completed UTC hours inside the Whale Alert export, with 30 days of prior scale; "
              "no posts count as zero only inside export coverage.",
    "options/DVOL": "Deribit snapshots have a minute-rounded request clock; allow 2 minutes for collection, "
                    "with 2 hours of freshness since the recorded minute. DVOL uses an hourly close, 2 hours fresh.",
    "btc_dominance": "Exact (B172): first CoinPaprika print at fetched_utc_ms, 3 days fresh.",
    "m2": "B173: US from the UTC day after a Board H.6 release date (contract); ECB/BoJ from recorded seen_ms (exact). "
          "75-day release freshness; USD sum also needs all members and finished-month ECB FX + 3 days (contract).",
    "funding/metrics": "Exact funding settlements (3 days fresh); B11 metrics contract is row time + 7 minutes "
                       "(15 minutes fresh from that gate).",
    "market context": "Exact: Binance BTCUSDT futures minute candles at close; wildness uses completed hours.",
    "Bybit": "B49/B246: previous closed UTC day, gated by recorded fetch time; 3 UTC days fresh.",
    "gold": "Exact hourly closes: paxg_1h_pct is Binance spot PAXGUSDT (gold-token proxy); xauusd_1h_pct is "
            "Dukascopy XAUUSD bid, from the last closed minute of each hour. Both need adjacent hour closes.",
}

OUT = Path("logs") / "training" / "training_input_coverage.json"
STORE = Path("data") / "experience" / "trades.jsonl"
TAIL_BYTES = 8 << 20             # the decision and loss sections read at most this much of the store's end
NEAR_BPS = 50.0                  # as rule_test.PLUS_BPS: a loser that stood this far in profit is a near miss
MAX_GROUPS = 200


def _read(path: Path) -> Dict[str, Any]:
    try:
        got = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return got if isinstance(got, dict) else {}


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _flat(row: Any) -> Dict[str, Any]:
    """A decision row's values by name: its top level and its nested "inputs" (B129 / B60 signal rows)."""
    if not isinstance(row, dict):
        return {}
    nested = row.get("inputs")
    return {**{k: v for k, v in row.items() if k != "inputs"}, **(nested if isinstance(nested, dict) else {})}


def _tail(path: Path, now_ms: int) -> List[Dict[str, Any]]:
    """Closed trades from the store's last TAIL_BYTES, causal only."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.seek(max(0, fh.tell() - TAIL_BYTES))
            data = fh.read()
    except OSError:
        return []
    lines = data.split(b"\n")[1 if size else 0:]   # a cut first line is dropped
    return [t for t in jsonl_records(lines, path)
            if isinstance(t.get("closed_ms"), int) and t["closed_ms"] <= now_ms]


def _sources(root: Path, man: Dict[str, Any], now: float, waits: List[str]) -> Dict[str, Any]:
    from tools import daily_freshness
    from engine.market import extra_inputs as xi
    from engine.market import gold_extension

    folders = {}
    for name, info in ((man.get("data") or {}).get("inputs") or {}).items():
        p = root / "data" / name
        try:
            age = round(now - p.stat().st_mtime)
        except OSError:
            age = None
            waits.append(f"WAIT source folder {name}: recorded in the manifest, missing now")
        folders[name] = {**info, "folder_age_s": age}
    if not folders:
        waits.append("WAIT sources: no B151 manifest input record")
    publication = {**TIMING,
                   "rates": "Training and Live/Demo use B106: 22:00 UTC on the next Fed working day. "
                            "B183 offline comparisons omit the latest-only rate histories because they lack recorded vintages.",
                   "gold": "Market Data Lab and direct Dukascopy XAUUSD bid open-to-close return for exactly the last closed UTC minute. "
                           "Missing and flat candles stay unknown. Training ablation only.",
                   "m2_us": "Federal Reserve Board H.6 Table 1 releases, eligible from the next UTC day. Missing releases, stale observations "
                            "and incomplete 13-month vintages stay unknown."}
    data = root / "data"
    now_ms = int(now * 1000)
    vintages = xi.us_m2_archive(data / "m2")
    saved = {day for day, rows in vintages.items() if rows}
    missing = vintages.keys() - saved
    gold_present = (data / xi.GOLD_ARCHIVE).is_file()
    gold_months, gold_unavailable = xi.gold_archive_months(data) if gold_present else ((), ())
    gold_usable = bool(gold_months) and not gold_unavailable
    gold_overlay = None
    if (data / xi.GOLD_OVERLAY).is_file():
        try:
            snapshot = gold_extension.load(data)
            if snapshot:
                gold_overlay = gold_extension.coverage(snapshot)
        except gold_extension.READ_ERRORS:
            waits.append("WAIT source gold: corrupt, future or mismatched Dukascopy bid extension")
    if not gold_present:
        waits.append("WAIT source gold: missing Dukascopy bid archive")
    elif not gold_usable:
        waits.append("WAIT source gold: corrupt or unusable Dukascopy bid archive")
    if not saved:
        waits.append("WAIT source US M2: no usable release vintage" if vintages else "WAIT source US M2: no release calendar")
    else:
        if missing:
            waits.append(f"WAIT source US M2: {len(missing)} listed releases are missing")
        series = xi.us_m2_series(vintages)
        i = bisect.bisect_right(series["times"], now_ms) - 1
        if i < 0:
            waits.append("WAIT source US M2: no release is eligible yet")
        elif series["states"][i] and xi._m2_at(series, now_ms) is None:
            waits.append("WAIT source US M2: latest eligible observation is stale")
        elif series["states"][i] and not math.isfinite(xi.m2_values({"us": series}, now_ms)[0]):
            waits.append("WAIT source US M2: latest eligible vintage has no finite year-over-year value")
    return {"folders": folders, "publication": publication,
            "daily_feeds": daily_freshness.statuses(data, now_ms),
            "gold_archive_present": gold_present, "gold_archive_usable": gold_usable,
            "gold_bid_extension": gold_overlay,
            "gold_bid_months": {"usable": list(gold_months), "unavailable": list(gold_unavailable)},
            "m2_us_vintages": {"saved": len(saved), "first": min(saved, default=None), "last": max(saved, default=None),
                              "calendar_available": bool(vintages), "missing": sorted(missing)},
            "note": "folder age is file time. Daily feeds use their publication calendars. Ablation receipt age is separate."}


def _fit_meta(root: Path, rel: str, expected_hash: Any, stamp: Any):
    """Read historical fit metadata only after finding the exact manifest-pinned model."""
    from tools import manifest
    from tools.paper_experiments import FORBIDDEN_PATH

    relative = Path(rel)
    if relative.parts[:1] == ("models",):
        relative = relative.relative_to("models")
    invalid = "invalid model path in the B151 manifest"
    if relative.anchor or not relative.parts or ".." in relative.parts or any(
        word in part.lower() for part in relative.parts for word in FORBIDDEN_PATH
    ):
        return None, invalid, None
    home = root.resolve() / "models"
    candidates = [relative]
    # The ordinary round moves a losing challenger and its metadata to this exact dated path.
    if relative.parts[:1] == ("uitdager",) and len(relative.parts) == 2 and isinstance(stamp, str) and re.fullmatch(
        r"\d{8}-\d{4}", stamp
    ):
        candidates.extend(Path("afgevallen") / f"{relative.stem}{tag}_{stamp}{relative.suffix}"
                          for tag in ("", "_reportonly"))
    wait = "pinned model is unavailable"
    for candidate in candidates:
        model = home / candidate
        sidecar = model.with_suffix(".json")
        try:
            if model.resolve() != model or sidecar.resolve() != sidecar:
                return None, invalid, None
            if expected_hash and manifest.sha256(model) == expected_hash:
                return _read(sidecar), None, candidate.as_posix()
            wait = "pinned model hash differs or is missing"
        except OSError:
            continue
        except (RuntimeError, ValueError):
            return None, invalid, None
    return {}, wait, None


def ablation_receipt(train: Path, man: Dict[str, Any], now: float) -> tuple:
    """Relate the ablation receipt to the manifest's table name and content hash."""
    path = train / "ablation.json"
    receipt = _read(path)
    table, current, version = receipt.get("table"), man.get("table"), receipt.get("version")
    expected = ((man.get("tables") or {}).get(current) or {}).get("sha256") if current else None
    try:
        age = max(0, round(now - path.stat().st_mtime)) if receipt else None
    except OSError:
        age = None
    if not receipt:
        freshness = "missing"
    elif current and table and (table != current or (expected and version and version != expected)):
        freshness = "stale"
    elif current and table == current and expected and version == expected:
        freshness = "current"
    else:
        freshness = "unverified"
    return {"table": table, "current_table": current, "version": version, "status": receipt.get("status"),
            "age_s": age, "freshness": freshness, "current_sha256": expected}, receipt


def _fit(root: Path, train: Path, man: Dict[str, Any], ablation: dict, groups: dict, waits: List[str]) -> Dict[str, Any]:
    from tools import manifest
    from tools.strategy_selector import CAUSAL

    models = {}
    for rel, f in (man.get("models") or {}).items():
        meta, wait, resolved = _fit_meta(root, rel, f.get("sha256"), man.get("stamp"))
        if meta is None:
            waits.append(f"WAIT fit: {wait}")
            continue
        feats = meta.get("features") or []
        if not feats:
            waits.append(f"WAIT fit {rel}: {wait or 'no feature record beside the model'}")
        gain = meta.get("importance_gain") or {}
        models[rel] = {"sha256": f.get("sha256"), "resolved_path": resolved,
                       "historical_only": bool(resolved and resolved.startswith("afgevallen/")), "trained_at": meta.get("trained_at"), "features": feats,
                       "used": sorted(k for k, g in gain.items() if _num(g) and g > 0) if gain else None,
                       "unused": sorted(k for k in feats if not (_num(gain.get(k)) or 0) > 0) if gain else None,
                       "missing_causal": sorted(set(CAUSAL) - set(feats)) if feats else None}
        if feats and not gain:
            waits.append(f"WAIT fit {rel}: no gain record, so actual use inside the model is unknown")
    if not models:
        waits.append("WAIT fit: no model in the newest B151 manifest")
    sel = _read(train / "recipe_selector.json")
    recipes = {"status": sel.get("status"),
               "frozen_models": sorted({m.get("model_hash") for fold in sel.get("folds") or []
                                        for m in (fold.get("models") or {}).values() if m.get("model_hash")}),
               "note": "fold models record hashes, not per-input gain"}
    coverage = {g: r.get("column_coverage") for g, r in groups.items() if g != "cryptoquant"}
    if not coverage:
        waits.append("WAIT fit coverage: no complete B171b ablation coverage for the current table"
                     f" ({ablation['freshness']}, {ablation['status'] or 'no result'})")
    return {"manifest": man.get("stamp"), "table": man.get("table"), "models": models,
            "recipe_selectors": recipes, "group_coverage": coverage, "ablation_receipt": ablation,
            "consumption": "WAIT: Live's decision log records model loads without a model hash; "
                           "a decision is tied to a frozen model only by load time (drift_watch)",
            "catalog_digest": manifest.digest(list(CAUSAL))}


def _decisions(trades, features: List[str]) -> Dict[str, Any]:
    out = {}
    for src in ("live", "paper"):
        rows = [_flat(t.get("inputs")) for t in trades if t.get("source") == src]
        with_row = [r for r in rows if r]
        finite = {f: sum(_num(r.get(f)) is not None for r in with_row) for f in features}
        out[src] = {"trades": len(rows), "with_decision_row": len(with_row),
                    "finite_rows": finite, "missing_rows": {f: len(with_row) - n for f, n in finite.items()},
                    "finite_share": {f: round(n / len(with_row), 3) for f, n in finite.items()} if with_row else {}}
    return out


def _losses(trades) -> List[Dict[str, Any]]:
    from tools.experience import _situation

    groups: Dict[tuple, Dict[str, Any]] = {}
    for t in trades:
        net = _num(t.get("net_bps"))
        if net is None:
            continue
        key = (t.get("source"), t.get("strategy"), _situation(t) or "no decision row", t.get("entry") or t.get("order"),
               t.get("exit_rule"), t.get("exit_reason"))
        g = groups.setdefault(key, {"trades": 0, "losers": 0, "near_misses": 0, "net_bps": 0.0, "slip": [], "fees": 0.0})
        g["trades"] += 1
        g["net_bps"] += net
        if net < 0:
            g["losers"] += 1
            g["near_misses"] += (_num(t.get("mfe_bps")) or 0) >= NEAR_BPS
        if _num(t.get("slippage_bps")) is not None:
            g["slip"].append(t["slippage_bps"])
        g["fees"] += _num(t.get("fees")) or 0.0
    out = []
    for (src, strat, regime, entry, exit_rule, reason), g in groups.items():
        out.append({"source": src, "strategy": strat, "regime": regime, "entry": entry, "exit_rule": exit_rule,
                    "exit_reason": reason, "trades": g["trades"], "losers": g["losers"], "near_misses": g["near_misses"],
                    "mean_net_bps": round(g["net_bps"] / g["trades"], 2),
                    "mean_slippage_bps": round(sum(g["slip"]) / len(g["slip"]), 2) if g["slip"] else None,
                    "fees": round(g["fees"], 6)})
    out.sort(key=lambda r: (r["mean_net_bps"] * r["trades"], r["source"] or "", r["strategy"] or ""))
    return out[:MAX_GROUPS]


def _value(train: Path, ablation: dict, groups: dict, waits: List[str]) -> Dict[str, Any]:
    observed = {}
    for name, g in groups.items():
        if name == "cryptoquant":
            continue
        verdicts = {label: {k: s.get(k) for k in ("n", "mean", "q", "verdict")}
                    for label, s in (g.get("comparisons") or {}).items() if isinstance(s, dict) and "verdict" in s}
        observed[name] = {"status": g.get("status"), "verdicts": verdicts}
    off = _read(train / "offline_comparisons.json")
    learners = {k: {g: (v or {}).get("status") for g, v in groups.items() if g != "cryptoquant"}
                for k, groups in (off.get("learners") or {}).items() if isinstance(groups, dict)}
    if not any(v["verdicts"] for v in observed.values()) and not learners:
        waits.append("WAIT value: no frozen matched comparison has observed an input group yet")
    return {"ablation": {**ablation, "groups": observed},
            "offline_comparisons": {"status": off.get("status"), "learners": learners},
            "rule": "logged values alone are not evidence; only these observed matched comparisons count"}


def _audit(now, pin, sources, fit, decisions, value, waits, trades):
    """Source, model, observed-decision and ablation denominators have different meanings."""
    pins = {"manifest": pin.name if pin else None, "table": fit["table"],
            "table_sha256": fit["ablation_receipt"]["current_sha256"],
            "models": {name: m["sha256"] for name, m in fit["models"].items()}}
    rows = []

    def add(id_, title, kind, status, reason, dependency, counts, source_s):
        rows.append({"schema": 1, "id": f"training-input-{id_}", "title": title, "source_s": source_s,
                     "status": status, "reason": reason, "dependency": dependency, "source_kind": kind,
                     "pins": pins, "facts": [{"name": name, "unit": unit, "value": count}
                                              for name, unit, count in counts]})

    try:
        manifest_s = pin.stat().st_mtime if pin else None
    except OSError:
        manifest_s = None
    source_waits = [w for w in waits if w.startswith("WAIT source")]
    add("sources", "Source inventory", "training-manifest", "wait" if source_waits else "recorded",
        "; ".join(source_waits) or "Manifest inventory recorded", "Source folders and B151 manifest",
        [("Manifest input folders", "folders", len(sources["folders"]))] if pin else [], manifest_s)
    models = fit["models"]
    fitted = [m for m in models.values() if m["features"]]
    model_waits = [w for w in waits if w.startswith(("WAIT fit:", "WAIT fit "))
                   and not w.startswith("WAIT fit coverage")]
    add("fit", "Fitted input coverage", "model-fit-metadata", "wait" if model_waits else "recorded",
        "; ".join(model_waits) or "Feature metadata checked against pinned model bytes",
        "Exact model artifact and adjacent feature metadata",
        [("Pinned model rows", "models", len(models)), ("Models with feature metadata", "models", len(fitted)),
         ("Historical-only models with feature metadata", "models", sum(m["historical_only"] for m in fitted))]
        if pin else [], manifest_s)
    add("decisions", "Observed decision input coverage", "closed-trade-sample", "unverified",
        "Finite inputs on sampled closed trades only. Exact model use and availability at the decision cutoff require linked receipts",
        "Exact decision snapshot, model version and observation timestamps",
        [(f"{src} {label}", "trades", row[field]) for src, row in decisions.items()
         for field, label in (("trades", "closed sample"), ("with_decision_row", "with decision rows"))
         if row["trades"]], max((t["closed_ms"] / 1000 for t in trades), default=None))
    receipt = value["ablation"]
    current = receipt["freshness"] == "current" and receipt["status"] == "complete"
    matched = current and any(g["verdicts"] for g in receipt["groups"].values())
    add("value", "Feature-group value", "training-report", "recorded" if matched else "wait",
        "Matched feature-group results recorded" if matched else
        f"B171b receipt {receipt['freshness']} ({receipt['status'] or 'no result'}), "
        "exact current-table matched results are required",
        "Ordinary B171b job for the current B151 table hash",
        [("Feature groups with matched results", "groups",
          sum(bool(g["verdicts"]) for g in receipt["groups"].values()))] if current else [],
        now - receipt["age_s"] if receipt["age_s"] is not None else None)
    return rows


def report(root: Path, now: float) -> Dict[str, Any]:
    from tools import manifest

    root, waits = Path(root), []
    train = root / "logs" / "training"
    pin = manifest.newest(train)
    man = _read(pin) if pin else {}
    if not man:
        waits.append("WAIT: no B151 manifest yet (an ordinary round writes it)")
    ablation, receipt = ablation_receipt(train, man, now)
    groups = (receipt.get("groups") or {}) if ablation["freshness"] == "current" and ablation["status"] == "complete" else {}
    fit = _fit(root, train, man, ablation, groups, waits)
    store = root / STORE
    trades = _tail(store, int(now * 1000))
    if not trades:
        waits.append("WAIT decisions and losses: no closed trade in the B67 store")
    features = sorted({f for m in fit["models"].values() for f in m["features"]})
    try:
        st = store.stat()
        provenance = {"store": STORE.as_posix(), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                      "tail_bytes": min(st.st_size, TAIL_BYTES)}
    except OSError:
        provenance = None
    recipe = _read(train / "recipe_outcomes.json")
    sources = _sources(root, man, now, waits)
    decisions = _decisions(trades, features)
    value = _value(train, ablation, groups, waits)
    return {"schema": 1, "made_s": now, "manifest": pin.name if pin else None,
            "sources": sources, "fit": fit,
            "decisions": decisions, "losses": {"actual": _losses(trades), "provenance": provenance},
            "synthetic": {"kind": "counterfactual recipe outcomes (B186), never actual evidence",
                          "generation": recipe.get("generation"),
                          "rows": sum(u.get("rows", 0) for u in recipe.get("units") or [])},
            "value": value, "waits": waits, "audit": _audit(now, pin, sources, fit, decisions, value, waits, trades)}


def write(root: Path, now: float) -> Dict[str, Any]:
    got = report(root, now)
    path = Path(root) / OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(got, sort_keys=True, allow_nan=False))
    return got
