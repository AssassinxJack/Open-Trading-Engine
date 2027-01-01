@echo off
cd /d "%~dp0.."
title Open Trading Engine - Test strategies on Binance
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
set "N="
set /p "N=Coins to process at the same time (Enter = 3): "
if "%N%"=="" set "N=3"
set "EXTRA="
if not "%COINS%"=="" set "EXTRA= --symbols %COINS%"
echo.
".venv\Scripts\python.exe" tools\rule_test.py --binance %START% --binance-dir "%DIR%" --rule %RULE% --workers %N%%EXTRA%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
  if exist "logs\training" start "" "logs\training"
)
pause
