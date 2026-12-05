@echo off
setlocal
set "REPOSITORY=%~dp0.."
"%REPOSITORY%\.venv-mjlab-win\Scripts\steadybot-export.exe" %*
exit /b %ERRORLEVEL%
