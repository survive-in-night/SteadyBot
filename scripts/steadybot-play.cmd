@echo off
setlocal
set "REPOSITORY=%~dp0.."
"%REPOSITORY%\.venv-mjlab-win\Scripts\steadybot-play.exe" %*
exit /b %ERRORLEVEL%
