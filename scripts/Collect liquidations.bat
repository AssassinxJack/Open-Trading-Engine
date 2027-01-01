@echo off
cd /d "%~dp0.."
title Open Trading Engine - Collect liquidations
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
".venv\Scripts\python.exe" tools\collect_liquidations.py
pause
