@echo off
cd /d "%~dp0.."
title Open Trading Engine - Train neural network
if not exist ".venv\Scripts\python.exe" (
  echo Create the Python environment described in README.md first.
  pause
  exit /b 1
)
echo.
echo.
".venv\Scripts\python.exe" tools\train_nn.py
if errorlevel 1 (
  echo.
  echo The command failed. Read the message above.
  pause
  exit /b 1
)
echo.
".venv\Scripts\python.exe" tools\champion_test.py --champion breakout,massa,lightgbm
echo.
if exist "logs\training" start "" "logs\training"
pause
