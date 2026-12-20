@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
title MistRVC
cd /d "%~dp0"

if not exist "env\python.exe" (
    echo Error: the Python environment was not found.
    echo Run 'install-MistRVC.bat' first.
    pause
    exit /b 1
)

set "PYTHON=env\python.exe"
set "SCRIPT=app.py"

call :check_internet_connection

rem Код 42 — приложение попросило перезапуск (команда R в консоли).
:restart_loop
call :running_interface %*
set "APP_EXIT_CODE=!errorlevel!"
rem Отчёт об обновлении нужен только на первом запуске: дальше экран очищается.
set "MISTRVC_NO_CLS="
if "!APP_EXIT_CODE!"=="42" goto :restart_loop
if not "!APP_EXIT_CODE!"=="0" (
    echo.
    echo Error: the application failed to start ^(exit code !APP_EXIT_CODE!^).
    echo.
    pause
)
exit /b !APP_EXIT_CODE!

:check_internet_connection
echo Checking the internet connection...
"%PYTHON%" -c "import socket; socket.create_connection(('huggingface.co', 443), timeout=5)" >nul 2>&1
if errorlevel 1 goto :connection_unavailable
echo Internet connection is available.
set "INTERNET_AVAILABLE=1"
goto :check_end

:connection_unavailable
echo No internet connection detected.
set "INTERNET_AVAILABLE=0"

:check_end
echo.
exit /b 0

:running_interface
if not defined MISTRVC_NO_CLS cls
echo ==== Starting MistRVC ====

if not exist "%SCRIPT%" (
    echo Critical error: main script %SCRIPT% was not found.
    exit /b 1
)

if "%INTERNET_AVAILABLE%"=="0" (
    echo Starting in OFFLINE mode...
    "%PYTHON%" "%SCRIPT%" --offline %*
) else (
    echo Starting in ONLINE mode...
    "%PYTHON%" "%SCRIPT%" %*
)

exit /b !errorlevel!