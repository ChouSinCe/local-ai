@echo off
REM One-time setup: run Local AI in the background and start it automatically at Windows logon.
REM Safe to run again (it replaces the old setting).
cd /d "%~dp0"
setlocal

for /f "delims=" %%i in ('python -c "import sys,os;print(os.path.join(os.path.dirname(sys.executable),'pythonw.exe'))" 2^>nul') do set "PYW=%%i"
if not defined PYW (
  echo Python was not found. Install Python first, then run this again.
  pause & exit /b 1
)
if not exist "%PYW%" (
  echo pythonw.exe not found at "%PYW%".
  pause & exit /b 1
)

echo Installing / updating the Python packages Local AI uses...
python -m pip install --quiet --upgrade faster-whisper pypdf python-docx python-pptx openpyxl fastmcp matplotlib pandas numpy pillow pillow-heif

echo Registering Local AI to start at logon...
schtasks /Create /TN "Local AI" /TR "\"%PYW%\" \"%~dp0local_ai_chat.py\" --background" /SC ONLOGON /RL LIMITED /F >nul
if errorlevel 1 (
  echo Could not create the startup task. Try running this file as Administrator.
  pause & exit /b 1
)

echo Stopping any old copy and starting Local AI in the background...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name like 'python%%.exe'\" | Where-Object { $_.CommandLine -like '*local_ai_chat.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
start "" "%PYW%" "%~dp0local_ai_chat.py" --background

echo.
echo Done. Local AI now runs in the background and starts with Windows.
echo Open http://localhost:8765  (or your Tailscale address from the phone).
echo Updates: Settings (gear icon) - Check for updates.
pause
