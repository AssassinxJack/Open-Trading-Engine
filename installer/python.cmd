@echo off
rem Makes a Python of its own in this folder: .venv-python (the plain zip of python.org) and .venv with the packages
rem of one list. No registry, no PATH, no global Python, no administrator. Safe to run again: what is right stays.
rem     installer\python.cmd requirements.txt
rem The versions stand only here and in the list. The SHA-256 is the one python.org gives in <zip>.spdx.json.
rem RUNTIME: Microsoft's own C++ files, which PyTorch and LightGBM need and a new Windows does not have.
setlocal
set "VERSION=3.13.17"
set "SHA256=b26ca4b4ee51e157836049934d2b8eabd55939be296f3130254251b6df96ec2f"
set "RUNTIME=14.51.36231"
set "PIP=-I -m pip install --isolated --disable-pip-version-check --no-cache-dir --no-input --progress-bar off --no-warn-script-location --only-binary :all: --index-url https://pypi.org/simple"
set "ZIP=python-%VERSION%-amd64.zip"
set "SYS=%SystemRoot%\System32"
set "LIST=%~1"
if not defined LIST exit /b 2
cd /d "%~dp0.."

if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" if /i not "%PROCESSOR_ARCHITEW6432%"=="AMD64" (
  echo This engine needs 64-bit Windows on an Intel or AMD processor.
  exit /b 1
)
set "HAVE="
if exist ".venv-python\python.exe" for /f "delims=" %%v in ('.venv-python\python.exe -I -c "import platform; print(platform.python_version())" 2^>nul') do set "HAVE=%%v"
if "%HAVE%"=="%VERSION%" goto :venv

echo Downloading Python %VERSION% from python.org, 31 MB...
if exist ".venv" rmdir /s /q ".venv"
if exist ".venv-python" rmdir /s /q ".venv-python"
if exist ".venv-python" (
  echo The old Python is still in use. Stop the engine first, then run the setup again.
  exit /b 1
)
mkdir ".venv-python"
"%SYS%\curl.exe" --location --fail --silent --show-error --proto "=https" --proto-redir "=https" --retry 3 -o ".venv-python\%ZIP%" "https://www.python.org/ftp/python/%VERSION%/%ZIP%"
if errorlevel 1 (
  echo Python could not be downloaded. Check the internet connection, then run the setup again.
  exit /b 1
)
"%SYS%\certutil.exe" -hashfile ".venv-python\%ZIP%" SHA256 | "%SYS%\findstr.exe" /i /x "%SHA256%" >nul
if errorlevel 1 (
  del ".venv-python\%ZIP%"
  echo The Python download is not the file python.org published, so it is not used. Run the setup again.
  exit /b 1
)
"%SYS%\tar.exe" -xf ".venv-python\%ZIP%" -C ".venv-python"
if errorlevel 1 (
  rmdir /s /q ".venv-python"
  echo Python could not be unpacked. Is the disk full? Run the setup again.
  exit /b 1
)
del ".venv-python\%ZIP%"

:venv
rem A folder that was moved or copied has a .venv that points to the old place: made again.
if exist ".venv" ".venv\Scripts\python.exe" -I -c "import os, sys; sys.exit(os.path.normcase(sys.base_prefix) != os.path.normcase(os.path.abspath('.venv-python')))" >nul 2>&1 || rmdir /s /q ".venv"
if not exist ".venv" ".venv-python\python.exe" -I -m venv ".venv"
if errorlevel 1 (
  echo The Python environment could not be made.
  exit /b 1
)
echo Downloading and installing the packages of %LIST%. The first time this takes several minutes...
rem pip compares each package with the SHA-256 the index gives. Only ready-made packages: nothing is built on this PC.
".venv-python\python.exe" %PIP% msvc-runtime==%RUNTIME% && ".venv\Scripts\python.exe" %PIP% -r "%LIST%"
if errorlevel 1 (
  echo The packages could not be installed. Read the lines above, then run the setup again.
  exit /b 1
)
exit /b 0
