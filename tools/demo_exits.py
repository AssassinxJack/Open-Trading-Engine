"""Replay Demo exit variants in Training with the same entries and simulated costs, and record their evidence separately by policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np  # noqa: E402
from state import atomic_write  # noqa: E402
import bootstrap  # noqa: E402
import evidence  # noqa: E402
import opposite_exit as ox  # noqa: E402
import outcomes as oc  # noqa: E402

CONTROL = "atr_1u"   # Demo's Cow accounts trade the 1-hour exit; without the lock it is their static control
HOME, STATUS = "demo_exits", "demo_exits.json"   # models/<HOME>/<hash>.json (the freeze); logs/training/<STATUS>
ATR_RULES = {"1H": "atr_1u", "15m": "atr_15m", "5m": "atr_5m"}   # Match paper_lab.ATR_RULES.
ENGINE = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
ANSWER = {"PROVEN": "PROVEN", "REJECTED": "REJECTED", "INSUFFICIENT": "NOT ENOUGH EVIDENCE"}


def exit_of(a: Dict[str, Any]) -> Tuple[Optional[str], str]:
    """(the outcome table's variant this Demo account exits with, or None, and why not)."""
    s = a.get("strategy")
    if s == "mirror":
        return None, "Live's own exit (the live mirror): Training has no replay of it"
    if s not in oc.rt.STRATEGIES:
        return None, f"the round's replay does not take {s} signals"
    if s in ("snapback", "bounce", "cmom"):
        return None, f"{s} uses a native exit outside the hourly ATR comparison"
    if a.get("policy") or a.get("exit_variant") or a.get("b406_bundle"):
        return None, "its exit is a model's pick (B128, B289), judged in their own tests"
    rule = ATR_RULES.get(a.get("bar") or "1H")
    if not a.get("milk"):
        return (rule, "") if rule else (None, f"no replay exit for the candle size {a.get('bar')}")
    want = {**a["milk"], **({"first_stop_cap_pct": a["stop_cap"]} if a.get("stop_cap") else {})}
    hit = [n for n, over in oc.DEMO_COW.items() if over == want]
    if rule != CONTROL or not hit:
        return None, "parity bug to look at: Demo's Cow settings match no Training variant"
    return hit[0], ""


def tests(accounts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One test per (kind, strategy, variant), with the Demo accounts it stands for."""
    by = {a["name"]: a for a in accounts}
    out: Dict[tuple, Dict[str, Any]] = {}
    for a in accounts:
        base = by.get(a.get("twin_of"), a)   # a twin closes when its control does: the control's exit
        opposite = bool(a.get("opposite") or a.get("twin_of"))
        if not (base.get("milk") or opposite):
            continue
        variant, why = exit_of(base)
        kind = "opposite close" if opposite else "cow"
        key = (kind, base.get("strategy"), variant or why)
        t = out.setdefault(key, {"kind": kind, "strategy": base.get("strategy"), "variant": variant, "why": why,
                                 "control": f"keep: {variant}" if opposite else CONTROL, "accounts": []})
        t["accounts"].append(a["name"])
    return list(out.values())


def freeze(root: Path, name: str, now_ms: int) -> Dict[str, Any]:
    """The test's record, written once under its hash with the time of its first run (as opposite_exit.freeze)."""
    h = hashlib.sha256(json.dumps([ENGINE, name, ox.MIN_HALF, oc.COST, oc.FUNDING]).encode("utf-8")).hexdigest()[:16]
    path = Path(root) / "models" / HOME / f"{h}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    meta = {"hash": h, "freeze_ms": int(now_ms), "test": name, "engine": ENGINE}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json.dumps(meta, indent=1, sort_keys=True))
    return meta


def cow_pairs(root: Path, strategy: str, variant: str) -> List[Dict[str, Any]]:
    """The same signals under the account's exit (b) and the control (a), after the simulated costs, as episodes
    (acted: always, every signal is a pair)."""
    from tools.worker_farm import rows_work   # outcomes.rows, its coins read on the pool workers
    got: Dict[tuple, Dict[str, tuple]] = {}
    for coin, name, _s, ms, fixed, sim, reason, *_ in rows_work.rows(root, [variant, CONTROL], [strategy]):
        got.setdefault((coin, int(ms)), {})[name] = (float(fixed), float(sim), reason)
    out = []
    for (coin, ms), v in got.items():
        if len(v) < 2 or any(r[2] in oc.UNFINISHED for r in v.values()):
            continue
        a, b = v[CONTROL], v[variant]
        out.append({"entry": ms, "coin": coin, "acted": True, "signals": 1, "a_fixed": a[0], "a_sim": a[1],
                    "b_fixed": b[0], "b_sim": b[1]})
    return out


def opposite_episodes(root: Path, variants: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Episodes per exit variant, every strategy, with the regime label (as opposite_exit.run)."""
    train = Path(root) / "logs" / "training"
    home, cal, shown, index = train / oc.HOME, oc.fs.load(train), oc.published(train), oc.unit_index(train)
    found: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
    for coin in oc.scope_coins(train, index, shown):
        funding = ox.xi.funding(Path(root) / "data", coin) if (Path(root) / "data").is_dir() else None
        hours = None
        for v in variants:
            rows = [r for f in ox.units(home / coin / oc.slug(v), shown, train, index) for r in oc._cached_unit(f)]
            if not rows:
                continue
            if hours is None:
                lo, hi = min(int(r[2]) for r in rows) - 2 * 86_400_000, max(int(r[2]) for r in rows) + 2 * 86_400_000
                h1 = ox.bc.load(Path(root) / "data" / "klines", coin, "1h", lo, hi)
                hours = (np.asarray([b["ts"] for b in h1], dtype=np.int64), np.asarray([b["c"] for b in h1], dtype=float))
            for e in ox.episodes(rows, coin, cal, funding):
                e.update(regime=ox.regime(*hours, e["entry"]), coin=coin)
                found[v].append(e)
    return found


def ledger_line(t: Dict[str, Any], meta: Dict[str, Any], ep: List[Dict[str, Any]], post: bool) -> Optional[Dict[str, Any]]:
    hit = sorted((e for e in ep if e["acted"]), key=lambda e: e["entry"])
    if not hit:
        return None
    entry = np.asarray([e["entry"] for e in hit], dtype=np.int64)
    diff = np.asarray([e["b_sim"] - e["a_sim"] for e in hit])
    return evidence.line(f"Demo exit vs its control (B313, {t['kind']}), {'after its freeze' if post else 'history'}",
                         f"B313 {t['strategy']} {t['kind']} ({t['variant']}, {meta['hash']})",
                         bootstrap.chance(entry, diff, drawdown=False, block_days=7), code_hash=meta["hash"],
                         freeze_time=meta["freeze_ms"], data_window=[int(entry.min()), int(entry.max())],
                         post_freeze=post, cost_column="sim", months=evidence.months_of(entry, diff),
                         compared_to=t["control"])


def judge(root: Path, t: Dict[str, Any], ep: List[Dict[str, Any]], now_ms: int) -> Tuple[Dict[str, Any], list]:
    """One test's numbers and its ledger lines (labels come after the append)."""
    if not ep:
        return {"skipped": "no stored trades of this strategy and exit yet"}, []
    meta = freeze(root, f"{t['kind']}|{t['strategy']}|{t['variant']}", now_ms)
    hist = [e for e in ep if e["entry"] < meta["freeze_ms"]]
    post = [e for e in ep if e["entry"] >= meta["freeze_ms"]]
    lines = [x for x in (ledger_line(t, meta, hist, False), ledger_line(t, meta, post, True)) if x]
    return {"hash": meta["hash"], "freeze_ms": meta["freeze_ms"], "history": ox.stats(hist),
            "after_freeze": ox.stats(post)}, lines


def run(root: Path, now_ms: Optional[int] = None, accounts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    root = Path(root)
    train, now = root / "logs" / "training", int(time.time() * 1000) if now_ms is None else int(now_ms)
    made: Dict[str, Any] = {"made": time.strftime("%Y-%m-%d %H:%M"), "engine": ENGINE, "min_half": ox.MIN_HALF,
                            "tests": [], "problems": []}
    if accounts is None:
        import paper_lab
        accounts = paper_lab.new_accounts()
    todo = tests(accounts)
    try:
        opp = opposite_episodes(root, sorted({t["variant"] for t in todo if t["variant"] and t["kind"] != "cow"}))
    except Exception as e:   # noqa: BLE001  the cow tests still run
        opp = {}
        made["problems"].append(f"opposite-close episodes could not be read: {type(e).__name__}: {e}")
    parts, lines = [], []
    for t in todo:
        if not t["variant"]:
            made["tests"].append({**t, "answer": "NOT TESTABLE"})
            continue
        try:
            ep = (cow_pairs(root, t["strategy"], t["variant"]) if t["kind"] == "cow"
                  else [e for e in opp.get(t["variant"], []) if e["strategy"] == t["strategy"]])
            got, mine = judge(root, t, ep, now)
        except Exception as e:   # noqa: BLE001  one test that fails never stops the others
            made["tests"].append({**t, "answer": "NOT ENOUGH EVIDENCE", "why": f"the test failed: {type(e).__name__}: {e}"})
            continue
        parts.append((t, got, mine))
        lines += mine
    if lines:
        evidence.append(train, lines)
    held = {r.get("id"): r for r in evidence.read(train)} if lines else {}
    for t, got, mine in parts:
        if "skipped" in got:
            made["tests"].append({**t, **got, "answer": "NOT ENOUGH EVIDENCE", "why": got["skipped"]})
            continue
        got["ledger"] = {("after" if x["post_freeze"] else "history"): (held.get(x["id"]) or {}).get("label") for x in mine}
        verdict, why = ox.verdict(got["history"], got["after_freeze"], got["ledger"].get("after"))
        made["tests"].append({**t, **got, "answer": ANSWER[verdict], "why": why})
    atomic_write(train / STATUS, json.dumps(made, indent=1))
    return made


def said(made: Dict[str, Any]) -> str:
    out = ["", "DEMO EXITS AGAINST THEIR CONTROLS (B313), Training only, after the simulated costs, in bps a trade:",
           f"cow: the account's exit minus {CONTROL} on the same signals; opposite close: close at the first opposite "
           "signal minus keep, per B237 episode. Each test one look in the B152 ledger (the many-tests count)."]
    for t in made["tests"]:
        head = f"  {t['kind']}, {t['strategy']}, {t['variant'] or '-'} ({', '.join(t['accounts'])})"
        h = t.get("history")
        if not h:
            out.append(f"{head}: {t['answer']}: {t['why']}")
            continue
        p, g = t["after_freeze"], h.get("gain_sim") or {}
        out.append(f"{head}: history {h['affected']} paired (halves {h['halves']}), gain {g.get('mean_bps')} "
                   f"[{g.get('low_bps')}, {g.get('high_bps')}]; after the freeze {p['affected']}: {t['answer']}: {t['why']}")
    out += [f"  problem: {p}" for p in made.get("problems") or []]
    out.append("  A report only: it changes no exit, entry, size or risk value. This is not investment advice.")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Demo's own exits against their static controls (training only).")
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    try:
        print(said(run(Path(a.root))), flush=True)
    except Exception as e:   # noqa: BLE001  a plain reason in the round's report; the round goes on (auto_train: fair)
        print(f"\nThe Demo-exit test stopped: {type(e).__name__}: {e}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
