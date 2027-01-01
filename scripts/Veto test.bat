@echo off
cd /d "%~dp0.."
title Open Trading Engine - Veto test
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
start "" /low /b /wait ".venv\Scripts\python.exe" tools\model_eval.py --profile live
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
  pause
  exit /b 1
)
echo.
if exist "logs\backtest" start "" "logs\backtest"
pause
