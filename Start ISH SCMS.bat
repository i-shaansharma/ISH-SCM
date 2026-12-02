@echo off
setlocal
title ISH-SCM | Ishaan Sharma
set "PROJECT_DIR=%~dp0"
set "PYTHON_EXE=%PROJECT_DIR%.venv\Scripts\python.exe"
set "DASHBOARD=%PROJECT_DIR%showcase_dashboard.py"

if not exist "%PYTHON_EXE%" (
    echo ERROR: The project Python environment was not found.
    echo Expected: "%PYTHON_EXE%"
    pause
    exit /b 1
)

if not exist "%DASHBOARD%" (
    echo ERROR: The ISH-SCM dashboard file was not found.
    echo Expected: "%DASHBOARD%"
    pause
    exit /b 1
)

cd /d "%PROJECT_DIR%"
echo Starting ISH-SCM...
echo The first launch may take about one minute.
"%PYTHON_EXE%" "%DASHBOARD%"

if errorlevel 1 (
    echo.
    echo ISH-SCM stopped with an error. Please take a photo of this window
    echo or copy the error text and send it to Codex.
    pause
)
