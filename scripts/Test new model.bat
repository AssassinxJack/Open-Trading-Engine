@echo off
cd /d "%~dp0.."
title Open Trading Engine - Test new model
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
set "CHAMP="
set /p "CHAMP=Reference model (Enter = breakout,massa,lightgbm): "
if "%CHAMP%"=="" set "CHAMP=breakout,massa,lightgbm"
set CHAMP=%CHAMP:"=%
echo.
".venv\Scripts\python.exe" tools\champion_test.py --champion "%CHAMP%"
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
  if exist "logs\training" start "" "logs\training"
)
pause
