@echo off
rem Removes the daily watcher from your Startup folder.
setlocal
cd /d "%~dp0"
python "%~dp0daily.py" --uninstall
pause
