@echo off
call "%~dp0start.cmd" --counts %*
exit /b %errorlevel%
