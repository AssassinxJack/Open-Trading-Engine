"""The model register: every model in models\\ with its date, inputs and test result, and the way back.

    .venv\\Scripts\\python.exe tools\\model_register.py                     write models\\register.json and show the list
    .venv\\Scripts\\python.exe tools\\model_register.py --ask               list, ask which one to put back ("Roll back a model.bat")
    .venv\\Scripts\\python.exe tools\\model_register.py --rollback <name>   put this older model back as the current one

A rollback copies an older copy or a rejected model over the current one of the same kind and exit rule; the current one
is first kept under its date, and the older file stays. Only you run it, by hand: nothing else calls --rollback or --ask.
The bots read a model when they start, so stop and start them afterwards. No key, no orders, no internet.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if __name__ == "__main__":   # launched by path; the bot folder is the nearest parent with tools/paths.py
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())))
from tools.paths import BOT as ROOT  # noqa: E402
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from state import atomic_output, atomic_write  # noqa: E402   B71: one safe write with the Windows retry
import champion_test as ct  # noqa: E402
import runlock  # noqa: E402
from config import EXIT_RULES  # noqa: E402

ta, assist = ct.ta, ct.ta.assist
# where models lie and which files there are models (an agent's .txt beside it is its report)
PLACES = (("", "lightgbm_*.txt"), ("", "nn_*.pt"), ("afgevallen", "lightgbm_*.txt"), ("afgevallen", "nn_*.pt"),
          ("challengers", "*.json"), ("rl", "*.zip"), ("afgevallen/rl", "*.zip"),
          ("arf", "arf_*.json"), ("afgevallen/arf", "arf_*.json"))
OLD = re.compile(r"(_vorige|_\d{8}-\d{4})+$")   # what a kept copy has after the name of the file the bot reads
SLOTS = {"lightgbm_entry", *(f"lightgbm_{k}_{r}" for k in ("all", "entry") for r in EXIT_RULES)}   # what a bot reads
RESTART = "A bot reads a model when it starts: stop and start Demo and Live (and the dashboard) to use it."


def _meta(model: Path) -> Dict[str, Any]:
    try:
        got = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def kind_of(place: str, name: str) -> str:
    if place.endswith("arf"):
        return "Adaptive Random Forest"
    if place.endswith("rl"):
        return {"rppo": "Recurrent PPO agent", "sac": "SAC agent"}.get(name.split("_")[0], "PPO agent")
    if place == "challengers":
        return {"xgb": "XGBoost", "cat": "CatBoost", "ert": "ExtraTrees", "lin": "Linear baseline", "lgbw": "LightGBM, recent weighted", "lgbr": "LightGBM, recent weighted + real trades"}.get(
            name.split("_")[0], "CatBoost") + " challenger"   # ert, lin
    return ("neural network" if name.endswith(".pt") else "entry model" if name.startswith("lightgbm_entry")
            else "one model" if name.startswith("lightgbm_all") else "try with extra inputs")


def role_of(place: str, stem: str) -> str:
    if place:
        return {"afgevallen": "rejected", "challengers": "challenger", "rl": "agent", "afgevallen/rl": "old agent",
                "arf": "challenger", "afgevallen/arf": "old challenger"}[place]
    return "current" if stem in SLOTS else "old copy" if OLD.sub("", stem) in SLOTS else "try"


def test_of(place: str, meta: Dict[str, Any]) -> str:
    """The newest test result its .json holds, in one line."""
    if place.endswith("rl"):
        if "agent_pct" not in meta:
            return "see the report beside it"
        return (f"test month {meta.get('test_month')}: agent {meta['agent_pct']:+.2f}% vs take/hold "
                f"{meta.get('baseline_pct', 0):+.2f}% after costs")
    t = meta.get("champion_test")
    if t:
        return f"champion test {t.get('made')}: " + ", ".join(
            f"{'beat' if won else 'lost to'} {c}" for c, won in (t.get("won") or {}).items())
    h = meta.get("held_out") or {}
    pct = lambda bps: "?" if bps is None else f"{bps / 100:+.2f}%"  # noqa: E731
    if "n_expected_positive" in h:
        return f"own test: {h['n_expected_positive']} trades expected to win, {pct(h.get('avg_net_bps_expected_positive'))} each"
    if "avg_net_bps_highest_third" in h:
        return f"own test: best third {pct(h['avg_net_bps_highest_third'])} per trade, all {pct(h.get('avg_net_bps_all'))}"
    return "no test result in its file"


def entries(models: Path) -> List[Dict[str, Any]]:
    out = []
    for place, pattern in PLACES:
        for f in sorted((Path(models) / place).glob(pattern)):
            meta = _meta(f)
            ms = int(f.stat().st_mtime * 1000)
            out.append({"name": f"{place}/{f.name}" if place else f.name, "kind": kind_of(place, f.name),
                        "role": role_of(place, f.stem), "ms": ms,
                        "date": (meta.get("trained_at") or meta.get("made")
                                 or time.strftime("%Y-%m-%d %H:%M", time.localtime(ms / 1000))),
                        "table": meta.get("table"), "inputs": len(meta["features"]) if meta.get("features") else None,
                        "hidden_inputs": meta.get("hidden_inputs"), "test": test_of(place, meta)})
    return out


def refresh(models: Path) -> List[Dict[str, Any]]:
    """Writes models/register.json (what the dashboard shows) and returns its entries."""
    found = entries(models)
    atomic_write(Path(models) / "register.json", json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "models": found}, indent=1))
    from tools import desk_db   # the register in the database too (a failure is said, never raised)
    desk_db.write(Path(models).parent, "model_register", [m for m in found if isinstance(m, dict) and m.get("name")])
    return found


def can_go_back(entry: Dict[str, Any]) -> bool:
    return entry["role"] in ("old copy", "rejected") and entry["kind"] in ("entry model", "one model")


def rollback(models: Path, name: str) -> str:
    """Puts the older model `name` (as the register names it) back as the current one. Returns what it did; ValueError
    with the reason when it may not."""
    models = Path(models)
    entry = next((e for e in entries(models) if e["name"] == name), None)
    if entry is None or not can_go_back(entry):
        raise ValueError(f"{name}: not an older or rejected entry model or one model in the register")
    old = models / name
    current = models / f"{OLD.sub('', old.stem)}{old.suffix}"
    meta = _meta(old)
    feats = tuple(meta.get("features") or ())
    if not meta:
        raise ValueError(f"{name}: its .json is missing, so nobody can tell which inputs it needs")
    if entry["kind"] == "one model":   # what the bot itself would refuse to load, and another exit rule's model
        if not assist.one_model_inputs_match(feats) or not set(assist.NOT_LIVE) <= set(meta.get("hidden_inputs") or ()):
            raise ValueError(f"{name}: the bot would not load it (other inputs, or ones it does not have live)")
        if meta.get("table") and ta.rule_of(meta["table"]) != current.stem.removeprefix("lightgbm_all_"):
            raise ValueError(f"{name}: it learned another exit rule than {current.name} is for")
    elif feats != assist.FEATURES[:len(feats)]:
        raise ValueError(f"{name}: the bot would not load it (other inputs)")
    warn = ("" if entry["kind"] == "one model" or set(assist.NOT_LIVE) <= set(meta.get("hidden_inputs") or ()) else
            "\nWARNING: this older entry model learned from inputs the bot does not have live: keep it on observe.")
    if current.exists():
        stamp = time.strftime("%Y%m%d-%H%M", time.localtime(current.stat().st_mtime))
        kept = current.with_name(f"{current.stem}_{stamp}{current.suffix}")
        if kept.exists() and kept.read_bytes() != current.read_bytes():
            raise ValueError(f"{kept.name} already holds another model: wait a minute and try again")
    ta.tm.keep_old(current)
    for source, target in ((old, current), (old.with_suffix(".json"), current.with_suffix(".json"))):
        with atomic_output(target) as draft:
            shutil.copyfile(source, draft)   # the drift watch dates a model by when it was put here
    refresh(models)
    return f"{name} is now the current {current.name}.{warn}\n{RESTART}"


def show(found: List[Dict[str, Any]]) -> None:
    for e in found:
        print(f"  {e['role']:<10} {e['kind']:<22} {e['name']}\n             {e['date']}; {e['test']}", flush=True)


def main(argv=None, ask=input) -> int:
    ap = argparse.ArgumentParser(description="The list of all models, and putting an older one back (by hand only).")
    ap.add_argument("--root", type=Path, default=ROOT, help="the bot folder")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--rollback", metavar="NAME", help="an old copy or rejected model, as the list names it")
    what.add_argument("--ask", action="store_true", help="list them and ask which one to put back")
    a = ap.parse_args(argv)
    models = a.root / "models"
    found = refresh(models)
    name = a.rollback
    if a.ask:
        choices = [e for e in found if can_go_back(e)]
        print("In use now:", flush=True)
        show([e for e in found if e["role"] == "current"])
        if not choices:
            print("\nThere is no older model to put back.", flush=True)
            return 0
        print("\nCan be put back:", flush=True)
        for k, e in enumerate(choices, 1):
            print(f"  {k:>2}. {e['name']}\n      {e['kind']}, {e['date']}; {e['test']}", flush=True)
        said = ask("\nNumber to put back (Enter = nothing): ").strip()
        if not (said.isdigit() and 1 <= int(said) <= len(choices)):
            print("Nothing changed.", flush=True)
            return 0
        name = choices[int(said) - 1]["name"]
        if ask(f"Put {name} back as the current model? Type YES: ").strip() != "YES":
            print("Nothing changed.", flush=True)
            return 0
    if not name:
        show(found)
        print(f"{len(found)} models; written to {models / 'register.json'}", flush=True)
        return 0
    lock = runlock.acquire(a.root / "state" / "training.lock", attempts=5)
    if lock is None:
        print("A training is running and may replace the model itself. Try again when it is done.", flush=True)
        return 1
    try:
        print(rollback(models, name), flush=True)
        return 0
    except ValueError as e:
        print(f"Nothing changed. {e}", flush=True)
        return 1
    finally:
        runlock.release(lock)


if __name__ == "__main__":
    sys.exit(main())
