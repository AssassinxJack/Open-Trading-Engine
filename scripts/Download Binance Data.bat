@echo off
cd /d "%~dp0.."
title Open Trading Engine - Download Binance Data
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo 1. Open interest and the Fear and Greed index
echo 2. Candles, open interest, the Fear and Greed index, and OKX data
echo 3. The Fear and Greed index
echo 4. OKX candles and funding
echo 5. Additional market inputs
echo 6. Binance order-book depth
set "WAT="
set /p "WAT=Download choice (Enter = 1): "
if "%WAT%"=="" set "WAT=1"
set "START="
if not "%WAT%"=="3" set /p "START=First month, YYYY-MM (Enter = 2020-01): "
if "%START%"=="" set "START=2020-01"
set "TRADES="
if "%WAT%"=="2" (
  echo.
  set /p "TRADES=Individual trades from YYYY-MM (Enter = skip): "
)
set "EXTRA=--metrics --fear-greed --okx"
if "%WAT%"=="1" set EXTRA=--metrics --fear-greed --interval ""
if "%WAT%"=="3" set EXTRA=--fear-greed --interval ""
if "%WAT%"=="4" set EXTRA=--okx --interval ""
if "%WAT%"=="5" set EXTRA=--premium --coinbase --dvol --stablecoins --bybit --interval ""
if "%WAT%"=="6" set EXTRA=--book --interval ""
if not "%TRADES%"=="" set "EXTRA=%EXTRA% --trades-start %TRADES%"
echo.
".venv\Scripts\python.exe" tools\download_binance.py --start %START% %EXTRA%
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
) else (
  echo.
)
pause
