@echo off
REM Starts the ProctorVision server. Open http://127.0.0.1:8001 in your browser.
cd /d "%~dp0"
call venv\Scripts\activate
python -m uvicorn app.main:app --port 8001
