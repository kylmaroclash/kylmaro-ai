@echo off
cd /d "%~dp0"
echo Setting up Kylmaro AI in this folder (about 1 GB)...
py -3.12 -m venv .venv || (echo Install Python 3.12 from python.org first, then run this again. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo The download failed. Check your internet connection and run this again. & pause & exit /b 1)
echo Done. Open "Start Kylmaro AI.bat".
pause
