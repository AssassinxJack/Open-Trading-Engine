"""The ready list at the end of Setup OKX Desk.bat: both Pythons, the TimesFM weights, the models, autostart,
and whether the settings file is there (by its existence only: it is never opened, read or shown), then the next step.

    .venv\\Scripts\\python.exe tools\\setup_check.py"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Callable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
MAIN = ("lightgbm", "torch", "timesfm", "pystray")
AGENT = ("torch", "stable_baselines3", "sb3_contrib", "gymnasium", "xgboost", "catboost", "lightgbm", "optuna", "river")


def imports(python: Path, names: Tuple[str, ...], run: Callable = subprocess.run) -> bool:
    if not Path(python).exists():
        return False
    return run([str(python), "-c", "import " + ", ".join(names)], capture_output=True, timeout=600).returncode == 0


def ready(root: Path = ROOT, run: Callable = subprocess.run, startup: Path | None = None) -> List[str]:
    import auto_train
    import autostart
    root = Path(root)
    agent = auto_train.agent_python(root)
    weights = [d for d in (root / "models").glob("timesfm*") if d.is_dir() and any(d.rglob("*.safetensors"))]
    models = sorted(f.name for f in (root / "models").glob("lightgbm_*.txt"))
    on = autostart.is_on(startup if startup is not None else autostart.startup_folder())
    settings = (root / "settings.json").exists()   # existence only: never opened here
    import desk_db
    db = desk_db.meta(root)
    yes = lambda ok: "OK" if ok else "MISSING"  # noqa: E731
    lines = ["", "READY LIST",
             f"  Main Python (.venv):            {yes(imports(root / '.venv' / 'Scripts' / 'python.exe', MAIN, run))}",
             f"  Agent Python (.venv-agent):    {yes(imports(agent, AGENT, run))}"
             + ("" if agent.parent.parent == root / ".venv-agent" else f"  (using the old one: {agent})"),
             f"  TimesFM weights:                {yes(weights)}",
             f"  Models:                         {', '.join(models) if models else 'none yet (the first training round makes them)'}",
             f"  Start with Windows:             {'on' if on else 'off'}",
             f"  Database (data\\desk.db):        "
             + (f"OK, version {db.get('version')}, loaded from the files {db.get('migrated') or 'not yet'}" if db
                else "MISSING"),
             f"  Settings file (settings.json):  {'present' if settings else 'not there yet'}", ""]
    lines.append("Run Start Open Trading Engine.bat. Demo needs no key. To use Live, enter your key on this PC under First setup.")
    return lines


def main() -> int:
    print("\n".join(ready()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
