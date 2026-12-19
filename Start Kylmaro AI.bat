@echo off
cd /d "%~dp0agent"
if not exist "..\.venv\Scripts\pythonw.exe" (echo Run install.bat first. & pause & exit /b 1)
start "" "..\.venv\Scripts\pythonw.exe" kylmaro_app.py
