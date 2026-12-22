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

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def get_facecam_box(src_w: int, src_h: int) -> dict:
    """
    Exact golden ratio from speed_gta6_clips/speed_clip_01.mp4:
    On 1080p: x=0, y=455, w=390, h=196 (x=0.0, y=0.4213, w=0.2031, h=0.1815)
    On 1440p (2560x1440): x=0, y=606, w=520, h=261
    """
    return {
        "x": 0,
        "y": int(src_h * 0.4213),
        "w": int(src_w * 0.2031),
        "h": int(src_h * 0.1815)
    }

def verify_rendered_video(video_path: Path) -> bool:
    if not video_path.exists() or video_path.stat().st_size < 1000000:
        return False
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return False
        
    detected_faces = 0
    checks = 0
    for pct in [0.20, 0.40, 0.60, 0.80]:
        fn = int(total_frames * pct)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ret, frame = cap.read()
        if ret and frame is not None:
            checks += 1
            top_box = frame[0:640, 0:1080]
            gray = cv2.cvtColor(top_box, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(60, 60))
            if len(faces) > 0:
                detected_faces += 1
    cap.release()
    print(f"[Verification] Top cam face detected in {detected_faces}/{checks} sample frames")
    return detected_faces >= 1

# Fetch high-bitrate stream URLs
import yt_dlp
ydl_opts = {'format': 'bestvideo[height<=1440][fps>=60]+bestaudio/best', 'quiet': True}
print("Connecting to YouTube stream formats...")
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(URL, download=False)
    formats = info.get('requested_formats', [])
    v_url = formats[0]['url'] if len(formats) >= 2 else info['url']
    a_url = formats[1]['url'] if len(formats) >= 2 else None

print("Stream ready. Beginning sequential Render -> Verify -> Next...")

results = {}

for idx, clip in enumerate(clips, 1):
    clip_num = f"{idx:02d}"
    out_file = OUT_DIR / f"speed_clip_{clip_num}.mp4"
    start_sec = clip['start']
    dur_sec = clip['duration']
    title = clip['title']
    
    print(f"\n=======================================================")
    print(f"[{clip_num}/{len(clips)}] {title} ({dur_sec}s)")
    print(f"=======================================================")
    
    # Download segment if needed
    raw_seg = SEG_DIR / f"source_clip_{clip_num}.mp4"
    if not raw_seg.exists() or raw_seg.stat().st_size < 100000:
        print(f"-> Downloading 1440p segment ({dur_sec}s)...")
        cmd_dl = [
            "ffmpeg", "-y",
            "-ss", str(start_sec), "-t", str(dur_sec), "-i", v_url,
        ]
        if a_url:
            cmd_dl += ["-ss", str(start_sec), "-t", str(dur_sec), "-i", a_url]
        cmd_dl += [
            "-c:v", "libx264", "-preset", "faster", "-crf", "16",
            "-c:a", "aac", "-b:a", "320k",
            "-avoid_negative_ts", "make_zero",
            str(raw_seg)
        ]
        r = subprocess.run(cmd_dl, capture_output=True)
        if r.returncode != 0:
            print("Download failed, skipping...")
            continue
            
    # Probe source resolution
    cap = cv2.VideoCapture(str(raw_seg))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 2560
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    cap.release()
    
    cam_crop = get_facecam_box(src_w, src_h)
    print(f"-> Exact Golden Facecam Crop: {cam_crop}")
    
    # Transcribe & generate dynamic karaoke ASS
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
    
    # Render Vertical Clip with Top Facecam and Bottom Gameplay
    print(f"-> Rendering vertical 1080x1920 clip...")
    render_vertical_clip(
        source_path=str(raw_seg),
        start_time=0.0,
        end_time=dur_sec,
        output_path=str(out_file),
        subtitle_ass_path=str(ass_path),
        audio_normalize=True,
        video_mode="streamer",
        facecam_layout="top",
        facecam_crop=cam_crop,
        logo_path=None # NO LOGOS
    )
    
    # Immediate Verification Step
    print(f"-> Verifying rendered video {out_file.name}...")
    is_valid = verify_rendered_video(out_file)
    if is_valid:
        print(f"[VERIFIED OK] Clip {clip_num} passed quality & facecam verification!")
        results[clip_num] = True
    else:
        print(f"[WARNING] Clip {clip_num} facecam verification failed.")
        results[clip_num] = False

print("\n" + "="*50)
print(f"Pipeline Complete! Verified {sum(1 for v in results.values() if v)} / {len(clips)} clips.")
