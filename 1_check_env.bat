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
echo [check_env] Running Visual WeChat 4.2 + RapidOCR diagnostics...
".venv\Scripts\python.exe" -m src.tools.check_env --dump-regions
set "EXIT_CODE=%errorlevel%"
echo.
echo [check_env] Done (exit code %EXIT_CODE%). Log: logs\check_env.log
pause
exit /b %EXIT_CODE%
