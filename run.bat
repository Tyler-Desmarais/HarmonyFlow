@echo off
REM HarmonyFlow — Start Server
REM Double-click this to start the app, then open http://localhost:8000

REM Change to the directory where this .bat file lives (critical for double-click)
cd /d "%~dp0"

IF NOT EXIST ".venv" (
    echo ERROR: Virtual environment not found.
    echo Please run setup.bat first.
    pause
    exit /b 1
)

echo.
echo  ============================================
echo   HarmonyFlow is starting...
echo  ============================================
echo.
echo  Once you see "Application startup complete"
echo  open your browser to: http://localhost:8000
echo.
echo  Press Ctrl+C to stop the server.
echo  ============================================
echo.

call .venv\Scripts\activate.bat
uvicorn api.app:app --host 0.0.0.0 --port 8000

echo.
echo Server stopped.
pause
