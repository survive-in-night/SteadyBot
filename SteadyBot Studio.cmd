@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYGAME_HIDE_SUPPORT_PROMPT=1"
set "STUDIO_PY=%USERPROFILE%\anaconda3\envs\torch\python.exe"
if not exist "%STUDIO_PY%" set "STUDIO_PY=python"
"%STUDIO_PY%" -u -m studio %*
if errorlevel 1 (
  echo See studio\README.md for setup and troubleshooting.
  pause
  exit /b 1
)
