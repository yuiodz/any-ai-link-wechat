@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found: ".venv\Scripts\python.exe"
    pause
    exit /b 1
)
echo [copilot] Starting WeChat Twin Agent in read-only copilot draft mode...
echo [copilot] Safety lock active: mode=copilot (no messages sent to real contacts).
".venv\Scripts\python.exe" -m src.main --copilot
set "EXIT_CODE=%errorlevel%"
echo.
echo [copilot] Stopped with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
