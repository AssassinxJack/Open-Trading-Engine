@echo off
cd /d "%~dp0.."
title Open Trading Engine - Train LightGBM
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
set "RULE="
set /p "RULE=Exit rule (Enter = all): "
if "%RULE%"=="" set "RULE=alle"
echo.
".venv\Scripts\python.exe" tools\train_entry_model.py --rule %RULE%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
)
pause
