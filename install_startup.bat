@echo off
rem Installs the daily watcher so it starts (hidden) every time you log in.
rem Double-click this file once. Remove it again with uninstall_startup.bat.
setlocal
cd /d "%~dp0"
python "%~dp0daily.py" --install
pause
