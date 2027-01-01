@echo off
cd /d "%~dp0.."
title Open Trading Engine - Replay missed Live signals
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
set "DAGEN="
set /p "DAGEN=Number of days to replay (Enter = 3): "
if "%DAGEN%"=="" set "DAGEN=3"
echo.
".venv\Scripts\python.exe" tools\missed_signals.py --days %DAGEN%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
)
pause
