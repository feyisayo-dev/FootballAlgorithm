@echo off
rem Starts the daily watcher silently (no console window). Logs go to logs\daily_*.log.
rem You do not normally run this by hand - install_startup.bat puts a copy in your Startup folder.
cd /d "%~dp0"

set "PY=pythonw.exe"
where pythonw.exe >nul 2>nul || set "PY=python.exe"

start "sporty-daily" /min %PY% "%~dp0daily.py" --version all --at 09:00 --interval 20
