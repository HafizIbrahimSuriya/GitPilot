@echo off
rem Double-click launcher: works even when .py files are not associated with Python.
cd /d "%~dp0"
where py >nul 2>nul && (py -3 GitPilot.py %* & goto done)
where python >nul 2>nul && (python GitPilot.py %* & goto done)
echo Python was not found. Install Python 3.9+ from https://python.org
echo (tick "Add python.exe to PATH" in the installer).
:done
if errorlevel 1 pause
