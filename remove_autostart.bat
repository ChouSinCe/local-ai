@echo off
REM Undo setup_local_ai.bat: stop starting Local AI automatically.
schtasks /Delete /TN "Local AI" /F
echo Local AI will no longer start with Windows. (It keeps running until you stop it or restart the PC.)
pause
