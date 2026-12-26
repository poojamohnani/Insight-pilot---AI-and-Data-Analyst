@echo off
rem One-click launcher for Windows: installs dependencies if needed, then starts InsightPilot.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python not found. Install Python 3.11 or newer and try again. & pause & exit /b 1)
python -m pip install -r requirements.txt --quiet
python -m streamlit run app.py
pause
