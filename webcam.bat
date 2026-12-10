@echo off
REM Proctors a session directly from the webcam with OpenCV (no browser). Press Q in the window to stop.
cd /d "%~dp0"
call venv\Scripts\activate
set /p NAME=Candidate name:
python scripts\proctor_webcam.py --name "%NAME%"
pause
