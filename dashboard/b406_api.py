"""Return verified model fields on /api/training. The page reads `champion`. Sections that existed only for the removed models are dropped."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

REMOVED_KEYS = ("agents",)


def _read(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def deployment(root: Path, pin=None) -> Dict[str, Any]:
    from engine.learning import learned_loop
    from tools import live_copy
    import runlock
    import time

    root = Path(root)
    pin = pin or learned_loop.active_bundle(root)
    books = live_copy.accounts(root / "logs" / "paper_lab")
    demo = sorted(a["name"] for a in books.values()
                  if pin and a.get("b406_bundle") == pin and not any(a.get(k) for k in ("blown", "retiring", "drain_only")))
    receipt = live_copy.running_choice(root)
    choice = receipt.get("pick") or {}
    live = None
    lock = runlock.lock_path("live", root)
    try:
        pid = int(runlock.pid_path("live", root).read_text(encoding="utf-8"))
        running = pid == receipt.get("pid") and lock.is_file() and runlock.is_locked(lock)
    except (OSError, ValueError):
        running = False
    observed = receipt.get("observed_ms")
    held = {**choice, "bundle_account": receipt.get("bundle_account")}
    if (live_copy.referenced(choice) or (held["bundle_account"] or {}).get("selector_model")) and type(observed) is int             and 0 <= time.time()*1000 - observed <= 180_000 and running:
        cfg = live_copy.approved_protection(root, held)
        if cfg:
            live = {"account": cfg["name"], "bundle": cfg.get("b406_bundle"),   # or the selector's policy pin
                    "selector": (cfg.get("selector_policy") or {}).get("version"),
                    "reference_active": live_copy.reference_active(books.get(cfg["name"]), cfg)}
    return {"demo": {"bundle": pin, "accounts": demo}, "live": live, "saved": live_copy.saved_start(root)}


def champion(root: Path) -> Dict[str, Any]:
    from engine.learning import learned_loop
    from engine.learning.train_all_strategies import strategy_names
    from engine.market.input_registry import GOLD_SKIPPED, REGISTRY, dashboard_row
    import time

    now = int(time.time() * 1000)
    root = Path(root)
    train = root / "logs" / "training"
    live = root / "logs" / "live"
    pin = learned_loop.active_bundle(root)
    pending = learned_loop.pending_bundle(root)
    feedback = _read(train / "own_feedback.json")
    stats = feedback.get("counts") or {}
    own = (feedback.get("versions") or {}).get(pin, 0)
    exam = {}
    importance = {}
    if pin:
        _, exam, _ = learned_loop.evidence(root, pin)
        meta = _read(learned_loop.bundle_path(root, pin) / "entry.json")
        importance = meta.get("importance_gain") or {}
    deployed = deployment(root, pin)
    live_pin = (deployed["live"] or {}).get("bundle")
    live_ok = bool(pin and pin == live_pin)
    state = "live" if live_ok else "demo" if pin else "waiting"
    samples = [_read(path) for path in (root / "logs" / "paper_lab" / "b406_inputs.json", live / "b406_inputs.json")]
    recent = [item["available"] for item in samples if type(item.get("observed_ms")) is int
              and 0 <= now - item["observed_ms"] <= 180_000 and isinstance(item.get("available"), dict)]
    total = sum(v for v in importance.values() if type(v) in (float, int) and v > 0) or None
    inputs = []
    for spec in REGISTRY:
        results = [r[spec.name] > 0 for r in recent if type(r.get(spec.name)) is int]
        gain = importance.get(spec.name)
        share = gain / total if total and type(gain) in (float, int) and gain >= 0 else None
        inputs.append(dashboard_row(spec, share, fresh=any(results) if results else None))
    drift = _read(train / learned_loop.DRIFT_NAME) if pin else {}
    lines = []
    if stats:
        lines.append(f"{stats['attributed']} matched outcomes, including {stats['stop_triggered']} stops and "
                     f"{stats['late_exit']} late exits.")
    if exam:
        gained = [(v, spec.label) for spec in REGISTRY if type(v := importance.get(spec.name)) in (int, float) and v > 0]
        if gained:
            lines.append(f"{max(gained)[1]} contributed the most LightGBM gain among registered inputs.")
        lines.append(f"The held-out exit replay covered {exam['exit_trades']} trades.")
    if drift.get("bundle") != pin:
        drift = {}
    stages = {"data": "done" if pin or pending else "idle",
              "train": "done" if pin or pending else "idle", "test": "done" if pin or pending else "idle",
              "promote": "done" if pin else "idle", "deploy": state if pin else "idle",
              "results": "done" if pin and own else "idle"}
    summary = "The pinned bundle is in Live." if live_ok else "The verified bundle is in Demo." if pin else (
        "Waiting for Demo results from the examined bundle." if pending else "Waiting for an examined bundle.")
    if live_pin and not live_ok:
        summary += f" the approved LightGBM {live_pin[:12]} is in Live."
    names = {"entry": ("Entry model", "entry_metric"), "exit_choice": ("Exit choice", "choice_delta_bps"),
             "exit_timing": ("Exit timing", "timing_delta_bps")}
    parts = {}
    for key, (title, metric_key) in names.items():
        value = exam.get(metric_key)
        parts[key] = {"state": state, "text": f"{title} is in {state.title() if state == 'demo' else 'Live'}." if pin else f"{title} is waiting for bundle acceptance.",
                      "metric": f"{value:+.1f} bps per trade on the exam" if type(value) in (float, int) else None}
    return {
        "schema": 1, "made": exam.get("made"), "model": f"LightGBM {pin[:12]}" if pin else None, "bundle": pin,
        "live_bundle": live_pin, "deployment": deployed,
        "since": exam.get("made"), "strategies": list(strategy_names()), "parts": parts,
        "importance_kind": "share of the model's gain", "inputs": inputs,
        "loop": {"stages": stages, "text": summary},
        "learned": {"round": exam.get("made"), "lines": lines or ["No matched outcomes yet."]},
        "drift": drift or {"state": "unknown", "text": "No measured drift yet.", "inputs": []},
        "gold": {"status": "skipped", "reason": GOLD_SKIPPED},
        "removed_steps": ["boosters", "blend", "forest", "agents"],
    }


def attach(root: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add the champion object and drop payload sections that served only the removed models and agents."""
    out = dict(payload)
    for key in REMOVED_KEYS:
        out.pop(key, None)
    out["champion"] = champion(root)
    return out
