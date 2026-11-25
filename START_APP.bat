@echo off
REM Starts Isolate. Keep this window open while you use the app. Close it to stop the app.
cd /d "%~dp0"
call .venv\Scripts\activate.bat || (echo Do the one-time setup in README.md first & pause & exit /b 1)
python -c "import fastapi, uvicorn, multipart" 2>nul || pip install fastapi "uvicorn[standard]" python-multipart
REM stop an older Isolate still holding port 8000 (otherwise the browser keeps talking to the old copy)
for /f "tokens=5" %%p in ('netstat -ano ^| findstr ":8000 " ^| findstr LISTENING') do taskkill /F /PID %%p >nul 2>&1
echo.
echo   Isolate is starting.  On this laptop open:  http://localhost:8000
python -c "import socket;s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(('8.8.8.8',80));print('  On a phone on the same Wi-Fi open:  http://'+s.getsockname()[0]+':8000   (camera button opens the phone camera)')" 2>nul
echo.
start "" http://localhost:8000
python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
pause
