@echo off
setlocal
set "REPOSITORY=%~dp0.."
"%REPOSITORY%\.venv-mjlab-win\Scripts\steadybot-eval.exe" %*
exit /b %ERRORLEVEL%
