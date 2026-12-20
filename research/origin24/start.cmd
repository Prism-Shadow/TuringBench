@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%CD%\src"
set "TB_ROOT=%CD%"
set "reader=python"
if exist "%CD%\.venv\Scripts\python.exe" set "reader=%CD%\.venv\Scripts\python.exe"
if defined TB_PYTHON set "reader=%TB_PYTHON%"
set "autobrowse=--open-browser"
set "engine=review"
set "device=auto"
:options
if "%~1"=="" goto read
if /i "%~1"=="--no-browser" set "autobrowse="
if /i "%~1"=="--passages" set "engine=passages"
if /i "%~1"=="--counts" set "engine=counts"
if /i "%~1"=="--archive" set "engine=archive"
if /i "%~1"=="--cpu" set "device=cpu"
shift
goto options
:read
echo Checking Python dependencies...
"%reader%" -c "import numpy, scipy, torch, peft, transformers" >nul 2>nul
if errorlevel 1 (
    echo Missing dependencies. See research\origin24\README.md or run setup.cmd.
    if not defined autobrowse exit /b 1
    echo Opening the offline report.
    start "" "research\origin24\explorer.html"
    pause
    exit /b 1
)
echo Starting %engine% on this computer. Press Ctrl+C to quit.
"%reader%" -m turingbench.origin --serve --port 0 --engine %engine% --device %device% %autobrowse%
if errorlevel 1 (
    if defined autobrowse pause
    exit /b 1
)
exit /b 0
