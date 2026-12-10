@echo off
REM One-time setup: creates a virtual environment and installs everything (PyTorch is large, ~5 min).
cd /d "%~dp0"
python -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete. Now run:  run.bat
pause
