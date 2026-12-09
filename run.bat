@echo off
REM Double-click to start IntelliRAG (backend + app). Use "run.bat --classic" or "run.bat --test" for the other modes.
cd /d "%~dp0"
python run.py %*
pause
