"""Setup step after the packages: TimesFM 3.0 weights and the LightGBM entry model, then a short self-test.

Safe to run again: weights already in models/timesfm-3.0-pytorch are checked, not downloaded again, and settings.json is never
overwritten (it is only created from settings.example.json when it is missing). Places no orders, needs no key.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def folder_mb(p: Path) -> float:
    """Real size: links are not followed, so nothing counts twice."""
    return sum(f.lstat().st_size for f in p.rglob("*") if not f.is_symlink() and f.is_file()) / 1e6 if p.exists() else 0.0


def main() -> int:
    import assist
    from config import load_settings

    settings_file = ROOT / "settings.json"
    if not settings_file.exists():
        shutil.copyfile(ROOT / "settings.example.json", settings_file)
        print("Created settings.json from the template. If you use Live, enter your OKX key on this PC under First setup.")
    else:
        print("Using the existing settings.json.")
    cfg = assist.models_cfg(load_settings(settings_file, use_env=False))

    tf = cfg["timesfm"]
    folder = assist.timesfm_dir(tf)
    print(f"\nTimesFM: {tf['checkpoint']} (revision {tf['revision'][:10]}) to models\\{folder.name} ...")
    print("  Google provides the TimesFM 3.0 weights under its TimesFM Non-Commercial License v1.0.\n"
          "  The weights are for non-commercial testing and research. For live trading with real money, use\n"
          "  a commercial license from Google or Google Cloud BigQuery ML.")
    from huggingface_hub import snapshot_download
    t = time.time()
    snapshot_download(tf["checkpoint"], revision=tf["revision"], local_dir=str(folder))   # a re-run only checks
    print(f"  Available ({folder_mb(folder):,.0f} MB, {time.time() - t:.0f}s)")

    lg = cfg["lightgbm"]
    model = Path(lg["model_file"])
    model = model if model.is_absolute() else ROOT / model
    if not model.exists():
        print("\nLightGBM model missing. Training on public OKX prices (15 to 30 minutes) ...")
        import train_entry_model
        if train_entry_model.main(["--out", str(model)]) != 0:
            return 1
    import lightgbm as lgb
    import json
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    probe = [{"ts": k * 60_000, "o": 100.0, "h": 100.2, "l": 99.8, "c": 100.0 + k * 0.01, "vol": 10.0, "confirm": "1"}
             for k in range(assist.HISTORY)]
    booster = lgb.Booster(model_file=str(model))
    p = float(booster.predict([assist.for_model(booster, assist.features(probe, "LONG", 0.8))])[0])
    held = meta.get("held_out") or {}
    print(f"\nLightGBM: {model.name} loaded (sample prediction {p:.0%}). Trained {meta['train']['from']} -> {meta['train']['to']}, "
          f"tested {meta['test']['from']} -> {meta['test']['to']} (AUC {held.get('auc')}).")

    print("\nTimesFM self-test on the CPU (loading takes 1 to 2 minutes) ...")
    t = time.time()
    tfm = assist.TimesFM(tf)
    load_s = time.time() - t
    series = [65000 + 30 * ((k * 7) % 11) + 5 * k for k in range(256)]
    t = time.time()
    med, lo, hi = tfm.predict([series])[0]
    print(f"  Loaded in {load_s:.0f}s; forecast {med:,.1f} (80%: {lo:,.1f} - {hi:,.1f}) in {time.time() - t:.1f}s")
    if not lo <= med <= hi:
        print("  Setup failed because TimesFM returned an invalid forecast.")
        return 1
    print(f"\nDisk space in this folder: Python environment {folder_mb(ROOT / '.venv'):,.0f} MB, "
          f"models {folder_mb(ROOT / 'models'):,.0f} MB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
