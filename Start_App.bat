@echo off
title DSKG Knowledge Graph Explorer
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_app.py
) else (
    python run_app.py
)
echo.
echo The app has stopped. Press any key to close this window.
pause >nul
