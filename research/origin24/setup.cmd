@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.." || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%CD%\src"
set "TB_ROOT=%CD%"
set "UV_PROJECT_ENVIRONMENT=%CD%\.venv"
where uv >nul 2>nul
if errorlevel 1 (
    echo Install uv or follow the Python instructions in README.md.
    goto problem
)
echo Installing dependencies in .venv and verifying about 3.32 GB of base weights.
uv sync --locked --inexact --extra origin --extra origin-pdf --extra origin-model --default-index https://pypi.org/simple
if errorlevel 1 goto problem
".venv\Scripts\python.exe" -m turingbench.origin.fetch --model student dino clip
if errorlevel 1 goto problem
echo Ready. Open start.cmd to analyze a sample on this computer.
if /i not "%~1"=="--no-pause" pause
exit /b 0
:problem
echo Setup failed. You can still open explorer.html for the offline report.
if /i not "%~1"=="--no-pause" pause
exit /b 1
