@echo off
setlocal enabledelayedexpansion

echo ================================================
echo   InsightFace 0.7.3 Installer for Windows (CMD)
echo ================================================
echo.

REM ---------------------------
REM  1. Check conda
REM ---------------------------
where conda >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Conda not found. Install Anaconda/Miniconda first.
    exit /b 1
)

REM Enable conda in batch scripts
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" 2>nul
call "%USERPROFILE%\miniconda3\Scripts\activate.bat" 2>nul

set ENV_NAME=facecc

echo [INFO] Checking if environment "%ENV_NAME%" exists...
conda env list | findstr /r /c:"^%ENV_NAME% " >nul
if %errorlevel% neq 0 (
    echo [INFO] Creating environment "%ENV_NAME%" with Python 3.11 from conda-forge...
    conda create -y -n %ENV_NAME% python=3.11 -c conda-forge
) else (
    echo [INFO] Environment exists. Reusing it.
)

echo [INFO] Activating environment "%ENV_NAME%"...
call conda activate %ENV_NAME%

REM ---------------------------
REM Detect Python version
REM ---------------------------
for /f "delims=" %%a in ('python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}') "') do (
    set PYVER=%%a
)

echo [INFO] Python version detected: %PYVER%

set SUPPORT_MXNET=1
if "%PYVER%"=="3.12" (
    echo [WARN] Python 3.12 detected — MXNet not supported. Will skip MXNet.
    set SUPPORT_MXNET=0
)

REM ---------------------------
REM 2. Detect GPU
REM ---------------------------
echo Checking for NVIDIA GPU...
nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    echo [INFO] GPU detected. Will install onnxruntime-gpu.
    set USE_GPU=1
) else (
    echo [INFO] No GPU detected. Installing CPU onnxruntime.
    set USE_GPU=0
)

REM ---------------------------
REM 3. Install dependencies
REM ---------------------------

echo.
echo === Installing OnnxRuntime ===
if %USE_GPU%==1 (
    pip install onnxruntime-gpu
) else (
    pip install onnxruntime
)

echo.
echo === Skipping MXNet (not required for InsightFace 0.7.3) ===

echo.
echo === Installing SciPy (insightface dependency) ===
pip install scipy

echo.
echo === Installing Cython (required for building) ===
pip install Cython

echo.
echo === Downgrading NumPy for InsightFace compatibility ===
pip install "numpy>=1.24,<2.0"

echo.
echo === Installing InsightFace 0.7.3 ===
pip install insightface==0.7.3

echo.
echo ================================================
echo   Installation complete!
echo   Active Environment: %ENV_NAME%
echo   InsightFace version:
python -c "import insightface; print(insightface.__version__)"
echo ================================================
echo.
pause