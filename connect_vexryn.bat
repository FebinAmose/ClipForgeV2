@echo off
cd /d "%~dp0"
set "CH_SLUG=%~1"
if "%CH_SLUG%"=="" set "CH_SLUG=vexryn_gta6"
echo ===================================================
echo   CONNECTING YOUTUBE CHANNEL: %CH_SLUG%
echo ===================================================
if not exist .venv\Scripts\python.exe (
  echo ClipForge environment is missing. Run setup.bat first.
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" connect_youtube.py "%CH_SLUG%"
pause
