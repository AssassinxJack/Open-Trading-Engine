@echo off
rem For a copy without the setup program. Makes a Python of its own in this folder, with the packages of requirements.txt.
rem It changes nothing else, starts nothing and places no order.
setlocal
cd /d "%~dp0"
title Open Trading Engine - Setup
if exist ".venv" (
  echo This folder has its Python already. Double-click "Start Open Trading Engine.bat".
  echo Does it not start? Delete the folder .venv here, then run this again.
  pause
  exit /b 1
)
call installer\python.cmd requirements.txt
if errorlevel 1 (
  if exist ".venv" rmdir /s /q ".venv"
  echo.
  echo The setup did NOT finish. Read the message above. You can run it again.
  pause
  exit /b 1
)
echo.
echo Ready. Double-click "Start Open Trading Engine.bat".
pause
exit /b 0
