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
echo [simulate] Running offline end-to-end simulation (no real WeChat access)...
".venv\Scripts\python.exe" -m src.main --simulate
set "EXIT_CODE=%errorlevel%"
echo.
echo [simulate] Done (exit code %EXIT_CODE%). Report: logs\simulation_report.log
pause
exit /b %EXIT_CODE%
