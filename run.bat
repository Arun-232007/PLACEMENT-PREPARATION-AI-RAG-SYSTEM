@echo off
title AI Placement Preparation Assistant
echo ========================================================
echo   Starting AI Placement Preparation Assistant
echo ========================================================
cd /d "%~dp0"

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    streamlit run app.py
) else (
    echo [!] Virtual environment not found at venv.
    echo [!] Running with default python...
    streamlit run app.py
)
pause
