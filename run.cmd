@echo off
python "%~dp0run.py" %*
if errorlevel 1 (
    echo.
    pause
)
