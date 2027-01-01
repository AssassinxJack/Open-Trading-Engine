@echo off
cd /d "%~dp0.."
title Open Trading Engine - Learning round
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
start "" /belownormal /b /wait ".venv\Scripts\python.exe" tools\learning_round.py
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
)
pause
