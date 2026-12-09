@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0auto-pipeline.ps1" %*
exit /b %ERRORLEVEL%
