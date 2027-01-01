@echo off
cd /d "%~dp0.."
title Open Trading Engine - Add TimesFM to the table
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
set "STRAT="
set /p "STRAT=Strategies (Enter = breakout,accel, or type 'alle' for all): "
if "%STRAT%"=="" set "STRAT=breakout,accel"
echo.
set "START="
set /p "START=First month, YYYY-MM (Enter = all): "
set "EXTRA="
if not "%START%"=="" set "EXTRA= --from %START%"
echo.
".venv\Scripts\python.exe" tools\add_timesfm.py --binance-dir "%DIR%" --strategies %STRAT%%EXTRA%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
)
pause
