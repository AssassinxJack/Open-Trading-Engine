"""The dashboard starts with Windows, or not (Setup OKX Desk.bat asks). Only the dashboard and its tray: Demo and
Live never start by themselves, and Live still needs LIVE typed on the page.

    .venv\\Scripts\\python.exe tools\\autostart.py --on | --off | --status

On: a small launcher in the user's Startup folder (shell:startup) that runs Start OKX Desk.bat hidden, so no window
flashes at login. Off: that launcher is removed. Nothing else is touched."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "OKX Desk.vbs"


def startup_folder() -> Path:
    """The user's Startup folder (what shell:startup opens)."""
    return Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def is_on(folder: Path) -> bool:
    return (Path(folder) / NAME).exists()


def turn_on(folder: Path, root: Path = ROOT) -> Path:
    """Writes the launcher; the folder's path is inside it, so a desk moved later needs Setup once more."""
    bat = Path(root) / "Start OKX Desk.bat"
    Path(folder).mkdir(parents=True, exist_ok=True)
    link = Path(folder) / NAME
    link.write_text('CreateObject("WScript.Shell").Run """" & "' + str(bat).replace('"', '') + '" & """", 0, False\r\n',
                    encoding="utf-8")
    return link


def turn_off(folder: Path) -> bool:
    """Removes the launcher. True when there was one."""
    link = Path(folder) / NAME
    if link.exists():
        link.unlink()
        return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="start the dashboard with Windows, or not.")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--on", action="store_true")
    what.add_argument("--off", action="store_true")
    what.add_argument("--status", action="store_true")
    ap.add_argument("--folder", type=Path, default=None, help="the Startup folder (default: the user's own)")
    a = ap.parse_args(argv)
    folder = a.folder or startup_folder()
    if a.on:
        turn_on(folder)
        print("The dashboard now starts when Windows starts (Demo and Live do not).", flush=True)
    elif a.off:
        turn_off(folder)
        print("The dashboard does not start with Windows.", flush=True)
    print(f"Autostart: {'on' if is_on(folder) else 'off'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
