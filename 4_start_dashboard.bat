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
echo [dashboard] Starting WeChat Twin Agent + Web Copilot Console...
echo [dashboard] Local console URL: "http://127.0.0.1:8765"
echo [dashboard] Safety boundary: loopback 127.0.0.1 only, dual-lock auto-send enforced.
".venv\Scripts\python.exe" -m src.main --copilot
set "EXIT_CODE=%errorlevel%"
echo.
echo [dashboard] Stopped with exit code %EXIT_CODE%.
pause
exit /b %EXIT_CODE%
