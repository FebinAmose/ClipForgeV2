import os
import sys
import subprocess
import json
from pathlib import Path

BASE = Path(r"c:\Users\febin\OneDrive\Desktop\ClipForgeV2")
sys.path.insert(0, str(BASE))

from app.config import DOWNLOADS, OUTPUT
from app.editor import generate_dynamic_ass, render_vertical_clip
from app.pipeline import transcribe

OUT_DIR = OUTPUT / "foltyn_gta6_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR = DOWNLOADS / "foltyn_segments"
RAW_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://www.youtube.com/watch?v=bFFST0lu-jM"

# Clip definition: Basket Knockdown Myth (215.0s to 258.0s -> ~43 seconds)
# Clean, hilarious, punchy, myth confirmed, high virality
clip_meta = {
    "title": "Foltyn Busts The Crazy Basketball Myth In GTA 6! 🏀",
    "hook": "CAN YOU KNOCK OUT PEOPLE IN GTA 6?!",
    "start_sec": 215.0,
    "end_sec": 258.0,
    "duration": 43.0,
    "caption": "@FoltynFamily Can you knock out NPCs with a basketball in GTA 6?! 🏀💀\n\nFoltyn puts GTA 6 physics to the ultimate test!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
}

print(f"=== PROCESSING FOLTYN GTA 6 CLIP ===")
print(f"Title: {clip_meta['title']}")
print(f"Duration: {clip_meta['duration']}s ({clip_meta['start_sec']}s - {clip_meta['end_sec']}s)")

# 1. Fetch highest-quality 1080p/1440p stream URLs
import yt_dlp
ydl_opts = {
    'format': 'bestvideo[height<=1440]+bestaudio/best',
    'quiet': True
}
print("Connecting to YouTube stream...")
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(URL, download=False)
    formats = info.get('requested_formats', [])
    v_url = formats[0]['url'] if len(formats) >= 2 else info['url']
    a_url = formats[1]['url'] if len(formats) >= 2 else None

raw_seg = RAW_DIR / "foltyn_basketball_raw.mp4"
if not raw_seg.exists() or raw_seg.stat().st_size < 500000:
    print(f"-> Downloading pristine source segment...")
    cmd_dl = [
        "ffmpeg", "-y",
        "-ss", str(clip_meta['start_sec']), "-t", str(clip_meta['duration']), "-i", v_url,
    ]
    if a_url:
        cmd_dl += ["-ss", str(clip_meta['start_sec']), "-t", str(clip_meta['duration']), "-i", a_url]
    cmd_dl += [
        "-c:v", "libx264", "-preset", "faster", "-crf", "16",
        "-c:a", "aac", "-b:a", "320k",
        "-avoid_negative_ts", "make_zero",
        str(raw_seg)
    ]
    subprocess.run(cmd_dl, check=True)

# Probe resolution
import cv2
cap = cv2.VideoCapture(str(raw_seg))
src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
cap.release()

# Foltyn facecam in top-left:
# x: 0.015, y: 0.015, w: 0.25, h: 0.32
cam_crop = {
    "x": int(src_w * 0.015),
    "y": int(src_h * 0.015),
    "w": int(src_w * 0.25),
    "h": int(src_h * 0.32)
}
print(f"Source size: {src_w}x{src_h} | Facecam crop: {cam_crop}")

# 2. Transcribe with Whisper for dynamic subtitles
print("-> Transcribing with Faster-Whisper...")
segs, dur = transcribe(str(raw_seg))
all_words = []
for s in segs:
    for w in s.get('words', []):
        all_words.append(w)

ass_path = RAW_DIR / "foltyn_basketball.ass"
generate_dynamic_ass(
    output_ass_path=ass_path,
    words=all_words,
    start_time=0.0,
    end_time=clip_meta['duration'],
    style_preset="gaming_punchy",
    facecam_layout="top",
    hook_text=clip_meta['hook']
)

# 3. Render 1080x1920 60FPS vertical clip via ClipForge
out_video = OUT_DIR / "foltyn_gta6_clip_01.mp4"
print(f"-> Rendering vertical 1080x1920 clip to: {out_video.name}")

render_vertical_clip(
    source_path=str(raw_seg),
    start_time=0.0,
    end_time=clip_meta['duration'],
    output_path=str(out_video),
    subtitle_ass_path=str(ass_path),
    audio_normalize=True,
    video_mode="streamer",
    facecam_layout="top",
    facecam_crop=cam_crop,
    logo_path=None # STRICTLY NO EXTERNAL LOGOS (per campaign guidelines)
)

print(f"\n[SUCCESS] Rendered {out_video.name} ({out_video.stat().st_size / (1024*1024):.1f} MB)")
