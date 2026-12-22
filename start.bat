@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo ClipForge environment is missing. Run setup.bat first.
  pause
  exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo [WARNING] ffmpeg was not found on PATH. Video rendering will fail unless FFMPEG_BIN is set in .env.
)

rem Refuse to attach to an unmanaged existing server. Report its owner instead.
set "PORT_PID="
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":8000 .*LISTENING"') do set "PORT_PID=%%P"
if defined PORT_PID (
  echo Port 8000 is already owned by process %PORT_PID%.
  tasklist /FI "PID eq %PORT_PID%"
  echo Stop that ClipForge instance from its own console before starting another one.
  pause
  exit /b 2
)

echo ============================================================
echo   ClipForge V2 - Vexryn Gaming Factory (Shorts + 16:9)
echo   Dashboard: http://127.0.0.1:8000
echo ============================================================

rem Run in the foreground, attached to this console. Ctrl+C is delivered to Python.
"%~dp0.venv\Scripts\python.exe" -m app.main
if errorlevel 1 (
  echo.
  echo ClipForge failed to start. The error above is required for diagnosis.
  pause
)
