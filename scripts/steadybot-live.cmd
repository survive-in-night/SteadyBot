@echo off
setlocal
set "REPOSITORY=%~dp0.."
"%REPOSITORY%\.venv-mjlab-win\Scripts\steadybot-live.exe" %*
exit /b %ERRORLEVEL%
