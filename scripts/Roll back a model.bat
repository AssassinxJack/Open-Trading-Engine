@echo off
cd /d "%~dp0.."
title Open Trading Engine - Roll back a model
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" tools\model_register.py --ask
echo.
pause
