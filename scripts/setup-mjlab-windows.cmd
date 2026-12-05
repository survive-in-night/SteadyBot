@echo off
setlocal
set "REPOSITORY=%~dp0.."
set "VENV=%REPOSITORY%\.venv-mjlab-win"
set "PYTHON=%VENV%\Scripts\python.exe"
set "PIP_COMMON=--use-feature=truststore --timeout 300 --retries 8 --disable-pip-version-check --progress-bar off"

where py.exe >nul 2>&1 || (echo [ERROR] Python launcher py.exe was not found.& exit /b 1)
if not exist "%PYTHON%" (
  echo [SETUP] Creating native Windows Python 3.11 environment...
  py -3.11 -m venv "%VENV%" || exit /b 1
)

echo [SETUP] Updating pip through the Windows certificate store...
"%PYTHON%" -m pip install %PIP_COMMON% --upgrade pip || exit /b 1

echo [SETUP] Installing PyTorch 2.9.1 with CUDA 12.8...
"%PYTHON%" -m pip install %PIP_COMMON% torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 || exit /b 1

echo [SETUP] Installing SteadyBot MJLab training dependencies...
"%PYTHON%" -m pip install %PIP_COMMON% -e "%REPOSITORY%[training]" || exit /b 1

echo [SETUP] Checking native Windows CUDA, 64 Warp worlds and Torch interop...
"%PYTHON%" -m steadybot.entrypoints.windows_check || exit /b 1
echo [SETUP] Native Windows training environment is ready.
exit /b 0
