@echo off
cd /d "%~dp0.."
title Open Trading Engine - Train LightGBM on Binance
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
set "DEF=data\binance\um"
if exist "data\klines" set "DEF=data\klines"
set "DIR="
set /p "DIR=Market data directory (Enter = %DEF%): "
if "%DIR%"=="" set "DIR=%DEF%"
set DIR=%DIR:"=%
if not exist "%DIR%" (
  echo Directory "%DIR%" does not exist.
  pause
  exit /b 1
)
echo.
set "START="
set /p "START=First month, YYYY-MM (Enter = 2020-01): "
if "%START%"=="" set "START=2020-01"
set "RULE="
set /p "RULE=Exit rule (Enter = auto_bodem): "
if "%RULE%"=="" set "RULE=auto_bodem"
set "COINS="
set /p "COINS=Coin symbols, separated by commas (Enter = defaults, or type 'alle' for all): "
set "EXTRA="
if not "%RULE%"=="" set "EXTRA=%EXTRA% --rule %RULE%"
if not "%COINS%"=="" set "EXTRA=%EXTRA% --symbols %COINS%"
echo.
".venv\Scripts\python.exe" tools\train_entry_model.py --binance %START% --binance-dir "%DIR%"%EXTRA%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
  if exist "logs\training" start "" "logs\training"
)
pause
