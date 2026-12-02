@echo off
REM Start Local AI with a visible window (close the window to stop).
REM To run it hidden and start automatically with Windows, run setup_local_ai.bat once instead.
cd /d "%~dp0"
python local_ai_chat.py
pause
