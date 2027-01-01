@echo off
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  exit /b 1
)
".venv\Scripts\python.exe" dashboard_server.py --env demo --no-control %*
