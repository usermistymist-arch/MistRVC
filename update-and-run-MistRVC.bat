@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
title MistRVC
cd /d "%~dp0"

set "SELF=update-and-run-MistRVC.bat"

if not exist "env\python.exe" (
    echo Error: the Python environment was not found.
    echo Run 'run-MistRVC-installer.bat' first.
    pause
    exit /b 1
)

if not exist "run-MistRVC.bat" (
    echo Error: run-MistRVC.bat was not found.
    pause
    exit /b 1
)

set "PYTHON=env\python.exe"

"%PYTHON%" -c "import socket; socket.create_connection(('raw.githubusercontent.com', 443), timeout=5)" >nul 2>&1
if errorlevel 1 (
    echo No internet connection detected. Skipping the update check.
) else (
    echo Checking for updates...
    "%PYTHON%" -m assets.self_update --protect "%SELF%"
)
echo.

rem Keep the update report on screen: run-MistRVC.bat skips cls when this is set.
set "MISTRVC_NO_CLS=1"
call run-MistRVC.bat %*
set "APP_EXIT_CODE=%errorlevel%"

rem cmd.exe keeps the running .bat open, so the updater saves the new launcher
rem next to it as .pending. A detached process swaps it in once this file exits.
if exist "%SELF%.pending" (
    start "MistRVC" /min cmd /c "timeout /t 2 /nobreak >nul & move /y %SELF%.pending %SELF% >nul 2>&1"
)
exit /b %APP_EXIT_CODE%