@echo off
setlocal
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3,9) else 1)" >nul 2>nul
if errorlevel 1 goto nopython
if not exist ".venv\Scripts\python.exe" (
  %PY% -m venv .venv
  if errorlevel 1 goto nopython
)
call ".venv\Scripts\activate.bat"
python -c "import flask, cv2, numpy, PIL, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
  echo First run: installing, a few minutes. You will see progress...
  python -m pip install --upgrade pip
  python -m pip install --only-binary=:all: -r requirements.txt
  if errorlevel 1 (
    echo.
    echo Install failed. Check the internet connection and double-click again.
    pause
    exit /b 1
  )
)
start "" /b cmd /c "timeout /t 3 >nul & start http://127.0.0.1:5056"
echo Running at http://127.0.0.1:5056  - keep this window open, close it to stop.
python app.py %*
pause
exit /b 0

:nopython
echo ------------------------------------------------------------
echo  Python is needed once. A download page will open.
echo  1. Download Python 3.12 (the big yellow button works too).
echo  2. Run the installer and TICK "Add python.exe to PATH" on the first screen.
echo  3. Click Install Now, wait, then double-click this file again.
echo ------------------------------------------------------------
start https://www.python.org/downloads/
pause
exit /b 1
