@echo off
cd /d "%~dp0.."
title Open Trading Engine - Train LightGBM on all strategies
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
".venv\Scripts\python.exe" tools\train_all_strategies.py
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
  if exist "logs\training" start "" "logs\training"
)
pause
