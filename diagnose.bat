@echo off
cd /d "%~dp0"
echo === FFmpeg ===
where ffmpeg
ffmpeg -version | findstr /B "ffmpeg version"
echo.
echo === Python & Hardware ===
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -c "import fastapi,uvicorn,yt_dlp,faster_whisper,cv2,googleapiclient; from app.editor import detect_hw_encoder; from app.db import init_db, get_channels; init_db(); print('Python packages: OK'); print('Hardware encoder:', detect_hw_encoder()); print('Active channels:', [c['slug'] for c in get_channels(active_only=True)])"
) else (
  echo .venv\Scripts\python.exe not found. Run setup.bat first.
)
pause
