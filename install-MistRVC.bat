@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
title MistRVC Installer
cd /d "%~dp0"

echo =============================================
echo  MistRVC Installer
echo =============================================
echo.

set "PYTHON_VERSION=3.11"
set "PRINCIPAL=%cd%"
set "MINICONDA_DIR=%UserProfile%\Miniconda3"
set "ENV_DIR=%PRINCIPAL%\env"
set "MINICONDA_URL=https://repo.anaconda.com/miniconda/Miniconda3-py311_26.7.1-1-Windows-x86_64.exe"

call :install_miniconda
if errorlevel 1 goto :error
call :create_conda_env
if errorlevel 1 goto :error
call :install_dependencies
if errorlevel 1 goto :error
call :download_ffmpeg
if errorlevel 1 goto :error
call :install_ffmpeg_shared
if errorlevel 1 goto :error
call :verify_installation
if errorlevel 1 goto :error

cls
echo.
echo MistRVC installed successfully!
echo To start MistRVC, run 'run-MistRVC.bat'.
echo.
pause
exit /b 0

:install_miniconda
if exist "%MINICONDA_DIR%\_conda.exe" (
    echo Miniconda is already installed. Skipping.
    exit /b 0
)

echo Miniconda was not found. Downloading and installing...
powershell -NoProfile -Command "& {Invoke-WebRequest -Uri '%MINICONDA_URL%' -OutFile 'miniconda.exe'}"
if not exist "miniconda.exe" goto :download_error

start /wait "" miniconda.exe /InstallationType=JustMe /RegisterPython=0 /S /D=%MINICONDA_DIR%
if errorlevel 1 goto :install_error

del miniconda.exe
echo Miniconda installed.
echo.
exit /b 0

:create_conda_env
cls
set "FORCE_CREATE="
set "ENV_PY="
if not exist "%ENV_DIR%\python.exe" goto :create_conda_env_new
"%ENV_DIR%\python.exe" -c "import sys;sys.stdout.write(f'{sys.version_info[0]}.{sys.version_info[1]}')" > "%TEMP%\mistrvc_pyver.txt" 2>nul
set /p ENV_PY=<"%TEMP%\mistrvc_pyver.txt"
del "%TEMP%\mistrvc_pyver.txt" 2>nul
if "!ENV_PY!"=="%PYTHON_VERSION%" (
    echo A Python %PYTHON_VERSION% environment already exists. Skipping.
    echo.
    exit /b 0
)
echo The environment uses Python !ENV_PY!; recreating it for Python %PYTHON_VERSION%...
echo.
set "FORCE_CREATE=--force"

:create_conda_env_new
if exist "%ENV_DIR%" set "FORCE_CREATE=--force"
echo Creating Python environment (Python %PYTHON_VERSION%)...
set "CONDA_NUMBER_CHANNEL_NOTICES=0"
set "PYTHONWARNINGS=ignore:Unverified HTTPS request"
call "%MINICONDA_DIR%\_conda.exe" create --no-shortcuts -y --prefix "%ENV_DIR%" python=%PYTHON_VERSION% !FORCE_CREATE!
if errorlevel 1 exit /b 1
set "PYTHONWARNINGS="
set "CONDA_NUMBER_CHANNEL_NOTICES="
echo Environment created.
echo.
exit /b 0

:install_dependencies
cls
echo Installing dependencies. This may take a while...

set "TORCH_BACKEND=cpu"
set "NVIDIA_GPUS=0"
for /f %%g in ('powershell -NoProfile -Command "(Get-CimInstance Win32_VideoController ^| Where-Object { $_.Name -match 'NVIDIA' } ^| Measure-Object).Count"') do set "NVIDIA_GPUS=%%g"
if not "!NVIDIA_GPUS!"=="0" set "TORCH_BACKEND=cu128"

echo  PyTorch: %TORCH_BACKEND%

rem uv вместо pip: только он умеет --override, которым обходится
rem жёсткий пин gradio у PolUVR (см. overrides.txt).
"%ENV_DIR%\python.exe" -m pip install --no-warn-script-location --upgrade pip "setuptools<82" uv
if errorlevel 1 exit /b 1

if /i "%TORCH_BACKEND%"=="cpu" (
    echo Installing PyTorch ^(CPU^)...
        "%ENV_DIR%\python.exe" -m uv pip install --python "%ENV_DIR%\python.exe" torch==2.11 torchaudio==2.11 torchvision==0.26 --index-url https://download.pytorch.org/whl/cpu
) else (
    echo Installing PyTorch ^(CUDA^)...
        "%ENV_DIR%\python.exe" -m uv pip install --python "%ENV_DIR%\python.exe" torch==2.11 torchaudio==2.11 torchvision==0.26 --index-url https://download.pytorch.org/whl/cu128
)
if errorlevel 1 exit /b 1

"%ENV_DIR%\python.exe" -m uv pip install --python "%ENV_DIR%\python.exe" torchcodec==0.11 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1

"%ENV_DIR%\python.exe" -m uv pip install --python "%ENV_DIR%\python.exe" -r "%PRINCIPAL%\requirements.txt" -c "%PRINCIPAL%\constraints.txt" --override "%PRINCIPAL%\overrides.txt"
if errorlevel 1 exit /b 1

echo Dependencies installed.
echo.
exit /b 0

:download_ffmpeg
cls
echo Checking for ffmpeg and ffprobe...
if exist "%PRINCIPAL%\ffmpeg.exe" (
    if exist "%PRINCIPAL%\ffprobe.exe" (
        echo ffmpeg and ffprobe are already installed. Skipping.
        exit /b 0
    )
)

echo Downloading ffmpeg and ffprobe...
powershell -NoProfile -Command "& {Invoke-WebRequest -Uri 'https://huggingface.co/user-misty-mist/MistRVC_resources/resolve/main/tools/ffmpeg/ffmpeg.exe?download=true' -OutFile 'ffmpeg.exe'}"
if not exist "ffmpeg.exe" goto :download_error

powershell -NoProfile -Command "& {Invoke-WebRequest -Uri 'https://huggingface.co/user-misty-mist/MistRVC_resources/resolve/main/tools/ffmpeg/ffprobe.exe?download=true' -OutFile 'ffprobe.exe'}"
if not exist "ffprobe.exe" goto :download_error

echo ffmpeg and ffprobe downloaded.
echo.
exit /b 0

:install_ffmpeg_shared
if exist "%ENV_DIR%\Library\bin\ffmpeg-shared.ok" (
    echo Shared FFmpeg is already installed. Skipping.
    exit /b 0
)
echo Downloading shared FFmpeg 8 for torchcodec...
powershell -NoProfile -Command "& {$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip' -OutFile 'ffmpeg-shared.zip'}"
if not exist "ffmpeg-shared.zip" goto :download_error
powershell -NoProfile -Command "& {Expand-Archive -Path 'ffmpeg-shared.zip' -DestinationPath 'ffmpeg-shared' -Force}"
powershell -NoProfile -Command "& {Get-ChildItem -Path 'ffmpeg-shared' -Recurse -Filter '*.dll' | Where-Object { $_.Name -match '^(av|sw)' } | Copy-Item -Destination '%ENV_DIR%\Library\bin' -Force}"
if not exist "%ENV_DIR%\Library\bin\avcodec-62.dll" goto :download_error
echo ok > "%ENV_DIR%\Library\bin\ffmpeg-shared.ok"
del ffmpeg-shared.zip
rmdir /s /q ffmpeg-shared
echo Shared FFmpeg installed.
echo.
exit /b 0


:verify_installation
cls
echo Checking the installation...
"%ENV_DIR%\python.exe" -c "import torch, torchaudio, torchcodec, torchvision, numpy, scipy, sklearn, librosa, soundfile, gradio, faiss, omegaconf, gdown"
if errorlevel 1 goto :verify_error
echo All packages are available.
echo.

"%ENV_DIR%\python.exe" -c "import torch; print('CUDA_OK' if torch.cuda.is_available() else 'CUDA_NO')" | findstr /C:"CUDA_OK" >nul
if %errorlevel% equ 0 (
    echo CUDA is available; voice conversion will use the GPU.
) else (
    if /i not "%TORCH_BACKEND%"=="cpu" (
        echo WARNING: CUDA is unavailable, although an NVIDIA GPU was detected.
        echo   Update the driver from https://www.nvidia.com
    ) else (
        echo The application will run on the CPU ^(much slower^).
    )
)
echo.
exit /b 0

:verify_error
echo.
echo Could not import some packages.
echo Run the installer again.
exit /b 1

:download_error
echo.
echo Download failed. Check your internet connection and try again.
exit /b 1

:install_error
echo.
echo Could not install Miniconda.
exit /b 1

:error
echo.
echo An installation error occurred. See the output above for details.
pause
exit /b 1
