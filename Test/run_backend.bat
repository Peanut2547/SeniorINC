@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    py -m venv .venv
    if errorlevel 1 goto error
)
echo [2/3] Installing Python requirements...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo [3/3] Starting Spatio Dashboard Backend...
echo API: http://127.0.0.1:8765
echo Keep this window open while using Live Server.
".venv\Scripts\python.exe" backend\dashboard_server.py
pause
goto end
:error
echo.
echo Setup failed. Check Python installation and internet connection.
pause
:end
