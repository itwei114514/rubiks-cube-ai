@echo off
rem ===== start the Rubik's Cube web UI =====
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\..\Agent\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
echo Starting web UI at http://127.0.0.1:8000/ ...
echo Phone on the same Wi-Fi should use the LAN address printed below.
start "" http://127.0.0.1:8000/
"%PY%" server.py
pause
