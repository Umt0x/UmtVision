@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "QT_LOGGING_RULES=qt.multimedia*=false"
set "MPLCONFIGDIR=%~dp0.venv\matplotlib"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(name) is None for name in ('cv2','mediapipe','cv2_enumerate_cameras','PIL','numpy','PyQt6','moderngl','winrt')))" >nul 2>&1
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
if "%~1"=="" (
    start "" ".venv\Scripts\pythonw.exe" src\umtvision.py
    exit /b 0
)
".venv\Scripts\python.exe" src\umtvision.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
pause
exit /b 1
