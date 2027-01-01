"""Configure OKX Keys: enter or replace the OKX Demo and Live API key, secret and passphrase, and choose the model
modes and the exit rule. Saves into settings.json next to this file and keeps every other setting. Run it whenever you like:

    .venv\\Scripts\\python.exe configure_keys.py

Values are never shown: the secret and passphrase stay hidden while you type, and the menu only says whether a
value is set. Press Enter to keep a value, type - to clear it. Demo and Live keys live in separate sections
(okx / okx_live) and are never mixed. A running bot keeps its keys until its next start.
"""
from __future__ import annotations

import getpass
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETTINGS = ROOT / "settings.json"
TEMPLATE = ROOT / "settings.example.json"
FIELDS = (("api_key", "API key", False), ("secret_key", "Secret key", True), ("passphrase", "Passphrase", True))
SECTIONS = {"demo": "okx", "live": "okx_live"}
MODES = ("off", "observe", "assist")
MODELS = (("lightgbm", "LightGBM (scores entry signals)"), ("timesfm", "TimesFM (forecasts the 15-minute close)"))
RULES = {   # Use the same rule IDs as config.EXIT_RULES.
    "vast": "vast: 6% stop, move the stop to entry at +0.5%, take profit at +2%",
    "auto": "auto: choose the longest bar interval (1 hour, 15 minutes or 5 minutes) with a stop within 6%",
    "atr_1m": "atr_1m: per market, measured on 1-minute candles (tightest)",
    "atr_5m": "atr_5m: per market, measured on 5-minute candles",
    "atr_15m": "atr_15m: per market, measured on 15-minute candles",
    "atr_1u": "atr_1u: per market, measured on hourly candles (wider, for moves lasting hours)",
    **{f"{n}_bodem": f"{n}_bodem: like {n}, with a profit target just before a previous low or high, up to months back" for n in ("auto", "atr_1m", "atr_5m", "atr_15m", "atr_1u")},
}


def is_set(v) -> bool:
    return bool(v) and not str(v).startswith("YOUR_")


def load() -> dict:
    for p in (SETTINGS, TEMPLATE):
        if p.exists():
            with p.open("r", encoding="utf-8-sig") as fh:
                return json.load(fh)
    return {}


def save(data: dict) -> None:
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, SETTINGS)   # atomic: a crash never leaves half a settings file
    print("  Saved to settings.json.")


def ask(prompt: str, hidden: bool = False) -> str:
    if hidden and sys.stdin.isatty():
        return getpass.getpass(prompt).strip().lstrip("﻿")   # nothing is echoed
    print(prompt, end="", flush=True)
    line = sys.stdin.readline()
    if not line:
        raise EOFError
    if not sys.stdin.isatty():
        print()
    return line.strip().lstrip("﻿")   # a pasted or piped text may start with a byte-order mark


def status(data: dict) -> None:
    print("\nOKX keys in settings.json")
    for env, sec in SECTIONS.items():
        s = data.get(sec) or {}
        print(f"  {env.capitalize():5}: " + " · ".join(f"{label} {'set' if is_set(s.get(f)) else 'empty'}"
                                                   for f, label, _ in FIELDS))
    m = data.get("models") or {}
    for env in SECTIONS:
        e = m.get(env) or {}
        print(f"  Models for {env.capitalize():5}: LightGBM {e.get('lightgbm', 'observe')} · TimesFM {e.get('timesfm', 'observe')}")
    r = data.get("exit_rule") or {}
    print("  Exit rule: " + " · ".join(f"{env.capitalize()} {r.get(env, 'vast')}" for env in SECTIONS))


def edit_keys(data: dict, env: str) -> None:
    name = env.capitalize()
    sec = data.setdefault(SECTIONS[env], {})
    print(f"\n{name} keys" + (" (OKX Europe, real money. Use Read + Trade permissions only.)" if env == "live" else
                                  " (OKX Demo Trading)") + ". Press Enter to keep, or type - to clear.")
    changed = False
    for field, label, hidden in FIELDS:
        v = ask(f"  {label} [{'set' if is_set(sec.get(field)) else 'empty'}]: ", hidden)
        if v == "-":
            sec[field], changed = "", True
        elif v:
            if any(ch.isspace() for ch in v):
                print(f"  {label} contains whitespace. Paste the value again.")
                continue
            sec[field], changed = v, True
    if changed:
        save(data)
    else:
        print("  No changes made.")


def edit_models(data: dict) -> None:
    env = ask("\nWhich environment? (demo/live): ").lower()
    if env not in SECTIONS:
        print("  Choose demo or live.")
        return
    cur = data.setdefault("models", {}).setdefault(env, {})
    print("  off = disabled · observe = display and log only · assist = may affect entry decisions")
    changed = False
    for model, label in MODELS:
        v = ask(f"  {label} [{cur.get(model, 'observe')}]: ").lower()
        if v in MODES:
            cur[model], changed = v, True
        elif v:
            print(f"  '{v}' is invalid. {model} stays at {cur.get(model, 'observe')}.")
    if changed:
        save(data)
        print("  Applies the next time the bot starts.")


def edit_rule(data: dict) -> None:
    env = ask("\nWhich environment? (demo/live): ").lower()
    if env not in SECTIONS:
        print("  Choose demo or live.")
        return
    cur = data.setdefault("exit_rule", {})
    print("\n".join(f"  {text}" for text in RULES.values()))
    v = ask(f"  Exit rule for {env} [{cur.get(env, 'vast')}]: ").lower()
    if v not in RULES:
        print(f"  '{v}' is invalid. {env} stays at {cur.get(env, 'vast')}." if v else "  No changes made.")
        return
    cur[env] = v
    save(data)
    print("  The dashboard offers this rule by default each time you start.")


def test_keys(data: dict) -> None:
    env = ask("\nWhich keys should be checked? (demo/live): ").lower()
    if env not in SECTIONS:
        print("  Choose demo or live.")
        return
    sec = data.get(SECTIONS[env]) or {}
    if not all(is_set(sec.get(f)) for f, _, _ in FIELDS):
        print("  The key, secret and passphrase are required.")
        return
    try:
        sys.path.insert(0, str(ROOT))
        from okx_client import OkxClient, OkxError
    except ImportError:
        print("  Install the requirements as described in README.md.")
        return
    client = OkxClient(sec["api_key"], sec["secret_key"], sec["passphrase"], sec.get("base_url", "https://eea.okx.com"),
                       10, read_only=True, env=env)   # read-only: GET only, Demo sends the simulated-trading header
    try:
        cfg = (client.get("/api/v5/account/config", {}, auth=True) or [{}])[0]
    except OkxError as e:
        print(f"  Check failed: OKX code {e.code} {e.msg}")
        return
    except Exception as e:  # noqa: BLE001
        print(f"  Check failed: {type(e).__name__}")
        return
    perms = str(cfg.get("perm") or "")
    print(f"  The {env} key works. Permissions: {perms or 'unknown'}.")
    if env == "live" and "withdraw" in perms:
        print("  The bot rejects Live keys with Withdraw permission. Make a key with Read + Trade permissions only.")


def main() -> int:
    try:
        data = load()
    except (OSError, ValueError) as e:
        print(f"Can’t read settings.json ({type(e).__name__}). No changes made.")
        return 1
    actions = {"1": lambda: edit_keys(data, "demo"), "2": lambda: edit_keys(data, "live"),
               "3": lambda: edit_models(data), "4": lambda: test_keys(data), "5": lambda: edit_rule(data)}
    try:
        while True:
            status(data)
            print("\n  1) Enter or change Demo keys\n  2) Enter or change Live keys\n"
                  "  3) Configure models (off / observe / assist)\n  4) Check keys (read-only)\n"
                  "  5) Default exit rule (vast / auto / atr_1m / atr_5m / atr_15m / atr_1u, or any supported rule with the _bodem suffix)\n  q) Quit")
            choice = ask("Choice: ").lower()
            if choice in ("q", "0", ""):
                return 0
            if choice in actions:
                actions[choice]()
            else:
                print("  Choose 1, 2, 3, 4, 5 or q.")
    except (EOFError, KeyboardInterrupt):
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
