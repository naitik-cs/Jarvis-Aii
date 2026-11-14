@echo off
title JARVIS AI Assistant
cd /d "%~dp0"

if not "%minimized%"=="" goto :minimized
set minimized=true
start /min cmd /c "%~f0" %*
exit /b

:minimized
call .venv\Scripts\activate.bat
python main.py --mode hybrid
pause
