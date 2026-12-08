@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0"

if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -m gta_autopilot.main --exit-with-game %*
) else (
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3 -m gta_autopilot.main --exit-with-game %*
    ) else (
        python -m gta_autopilot.main --exit-with-game %*
    )
)

if %errorlevel% neq 0 (
    echo.
    echo [gta-autopilot] Cikista hata olustu ^(kod: %errorlevel%^).
    pause
)
