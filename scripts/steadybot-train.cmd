@echo off
setlocal
set "REPOSITORY=%~dp0.."
"%REPOSITORY%\.venv-mjlab-win\Scripts\steadybot-train.exe" %*
exit /b %ERRORLEVEL%
