@echo off
rem Opens the dashboard in the browser, with an icon beside the clock to open, restart or stop it. No window stays open;
rem what it prints is in logs\dashboard_console.log. A second start only opens the page. It starts no trading.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo This folder is not ready yet. Double-click "Setup Open Trading Engine.bat" first.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" dashboard_server.py --console-log --tray %*
exit /b 0
