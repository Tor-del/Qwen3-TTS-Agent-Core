@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Run install.ps1 first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe app.py --headless --admin-port 8881 --local-admin-key %*
if errorlevel 1 pause
