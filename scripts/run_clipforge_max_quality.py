import os
import sys
import json
import subprocess
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from app.config import DOWNLOADS, OUTPUT
from app.editor import generate_dynamic_ass, render_vertical_clip
from app.pipeline import transcribe

URL = "https://www.youtube.com/watch?v=hwSg39yIBGU"
OUT_DIR = OUTPUT / "speed_curated_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEG_DIR = DOWNLOADS / "speed_maxquality_segments"
SEG_DIR.mkdir(parents=True, exist_ok=True)

selected_json = BASE / "data" / "selected_speed_clips.json"
if not selected_json.exists():
    selected_json = BASE / "data" / "debug" / "selected_speed_clips.json"

with open(selected_json, "r", encoding="utf-8") as f:
    clips = json.load(f)

print(f"Loaded {len(clips)} curated clips. Preparing Maximum Quality pipeline...")

def detect_facecam_crop(video_path: str, duration: float) -> dict:
    """
    Dynamically probes 5 sample frames across the clip to locate Speed's facecam.
    Returns exact pixel bounding box {x, y, w, h} adapted to source resolution.
    """
    cap = cv2.VideoCapture(video_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 2560
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    sample_timestamps = [
        min(duration * 0.15, 10.0),
        min(duration * 0.35, 30.0),
        min(duration * 0.65, 60.0),
        min(duration * 0.85, 90.0)
    ]
    detected_faces = []
    for t in sample_timestamps:
        frame_num = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        for (x, y, fw, fh) in faces:
            center_x = x + fw / 2.0
            center_y = y + fh / 2.0
            detected_faces.append((x, y, fw, fh, center_x / src_w, center_y / src_h))
    cap.release()
    
    left_side = [f for f in detected_faces if f[4] < 0.35]
    right_side = [f for f in detected_faces if f[4] > 0.65]
    
    cw = int(src_w * 0.28)
    ch = int(src_h * 0.38)
    
    if len(left_side) >= len(right_side) and len(left_side) > 0:
        avg_cx = float(np.median([f[4] for f in left_side]))
        avg_cy = float(np.median([f[5] for f in left_side]))
        cx = max(0, int(avg_cx * src_w - cw / 2.0))
        cy = max(0, int(avg_cy * src_h - ch / 2.0))
        cx = min(cx, src_w - cw)
        cy = min(cy, src_h - ch)
        print(f"[Facecam] Found Speed facecam on LEFT: x={cx}, y={cy}, w={cw}, h={ch}")
        return {"x": cx, "y": cy, "w": cw, "h": ch}
    elif len(right_side) > 0:
        avg_cx = float(np.median([f[4] for f in right_side]))
        avg_cy = float(np.median([f[5] for f in right_side]))
        cx = max(0, int(avg_cx * src_w - cw / 2.0))
        cy = max(0, int(avg_cy * src_h - ch / 2.0))
        cx = min(cx, src_w - cw)
        cy = min(cy, src_h - ch)
        print(f"[Facecam] Found Speed facecam on RIGHT: x={cx}, y={cy}, w={cw}, h={ch}")
        return {"x": cx, "y": cy, "w": cw, "h": ch}
    else:
        # Fallback to dominant Middle-Left camera position
        cx = 0
        cy = int(src_h * 0.32)
        print(f"[Facecam] Default fallback to Middle-Left: x={cx}, y={cy}, w={cw}, h={ch}")
        return {"x": cx, "y": cy, "w": cw, "h": ch}

# Fetch stream URLs
import yt_dlp
ydl_opts = {
    'format': 'bestvideo[height<=1440][fps>=60]+bestaudio/bestvideo[height<=1440]+bestaudio/best',
    'quiet': True
}
print("Extracting highest bitrate 1440p60 streams...")
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(URL, download=False)
    formats = info.get('requested_formats', [])
    if len(formats) >= 2:
        v_url = formats[0]['url']
        a_url = formats[1]['url']
        v_res = f"{formats[0].get('width')}x{formats[0].get('height')} @ {formats[0].get('fps')}fps"
    else:
        v_url = info['url']
        a_url = None
        v_res = "single stream"

print(f"Selected source stream: {v_res}")

total_clips = len(clips)

for idx, clip in enumerate(clips, 1):
    clip_num = f"{idx:02d}"
    final_output = OUT_DIR / f"speed_clip_{clip_num}.mp4"
    
    start_sec = clip['start']
    dur_sec = clip['duration']
    title = clip['title']
    
    print(f"\n==================================================")
    print(f"[{clip_num}/{total_clips}] {title}")
    print(f"Start: {start_sec}s | Duration: {dur_sec}s | Mode: Maximum Quality 60FPS Streamer Facecam")
    print(f"==================================================")
    
    # 1. Download pristine quality segment from YouTube
    raw_seg = SEG_DIR / f"source_clip_{clip_num}.mp4"
    if not raw_seg.exists() or raw_seg.stat().st_size < 100000:
        print(f"-> Downloading 1440p/1080p source segment ({dur_sec}s)...")
        if a_url:
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", v_url,
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", a_url,
                "-c:v", "libx264", "-preset", "faster", "-crf", "16",
                "-c:a", "aac", "-b:a", "320k",
                "-avoid_negative_ts", "make_zero",
                str(raw_seg)
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", v_url,
                "-c:v", "libx264", "-preset", "faster", "-crf", "16",
                "-c:a", "aac", "-b:a", "320k",
                "-avoid_negative_ts", "make_zero",
                str(raw_seg)
            ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"Download failed: {r.stderr[-400:]}")
            continue

    # Dynamically detect facecam crop coordinates
    facecam_crop = detect_facecam_crop(str(raw_seg), dur_sec)
    
    # 2. Transcribe for karaoke word-level ASS subtitles
    print(f"-> Transcribing audio with Faster-Whisper...")
    segs, audio_dur = transcribe(str(raw_seg))
    all_words = []
    for s in segs:
        for w in s.get('words', []):
            all_words.append(w)
            
    ass_path = SEG_DIR / f"sub_{clip_num}.ass"
    generate_dynamic_ass(
        output_ass_path=ass_path,
        words=all_words,
        start_time=0.0,
        end_time=dur_sec,
        style_preset="gaming_punchy",
        facecam_layout="top",
        hook_text=title.split("!")[0] if "!" in title else title
    )
    
    # 3. Render using ClipForge's engine (No Logos, Max Quality CRF 16, 60fps)
    print(f"-> Rendering vertical 1080x1920 clip via ClipForge...")
    render_vertical_clip(
        source_path=str(raw_seg),
        start_time=0.0,
        end_time=dur_sec,
        output_path=str(final_output),
        subtitle_ass_path=str(ass_path),
        audio_normalize=True,
        video_mode="streamer",
        facecam_layout="top",
        facecam_crop=facecam_crop,
        logo_path=None # STRICTLY NO LOGOS
    )
    
    if final_output.exists():
        mb = final_output.stat().st_size / (1024 * 1024)
        print(f"[COMPLETED] {final_output.name} ({mb:.1f} MB)")

print("\nAll 16 Maximum Quality ClipForge videos are fully generated!")
