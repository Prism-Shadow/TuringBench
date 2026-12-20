@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%CD%\src"
set "TB_ROOT=%CD%"
set "HF_HUB_OFFLINE=1"
set "reader=python"
if exist "%CD%\.venv\Scripts\python.exe" set "reader=%CD%\.venv\Scripts\python.exe"
if defined TB_PYTHON set "reader=%TB_PYTHON%"
set "browser=--open-browser"
if /i "%~1"=="--no-browser" set "browser="
if not defined TB_ARCHIVE (
    echo This reader requires an existing private study workspace.
    echo Set TB_ARCHIVE to its full path. See research\origin24\LIBRARY.md.
    if defined browser pause
    exit /b 1
)
echo Opening the local archive reader. Please do not share the session address.
"%reader%" -m turingbench.origin.pairbook serve --workspace "%TB_ARCHIVE%" %browser%
if errorlevel 1 (
    if defined browser pause
    exit /b 1
)
exit /b 0
