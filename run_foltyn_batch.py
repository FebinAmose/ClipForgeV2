import os
import sys
import json
import subprocess
import cv2
import yt_dlp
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

with open(BASE / "data" / "foltyn_campaign_clips_plan.json", "r", encoding="utf-8") as f:
    clips_plan = json.load(f)

# Cache stream formats by URL to avoid refetching
stream_cache = {}

def get_stream_urls(url):
    if url in stream_cache:
        return stream_cache[url]
    ydl_opts = {'format': 'bestvideo[height<=1440]+bestaudio/best', 'quiet': True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
        formats = info.get('requested_formats', [])
        v_url = formats[0]['url'] if len(formats) >= 2 else info['url']
        a_url = formats[1]['url'] if len(formats) >= 2 else None
        stream_cache[url] = (v_url, a_url)
        return v_url, a_url

print(f"=== LAUNCHING FOLTYN BATCH RENDER ({len(clips_plan)} CLIPS) ===")

for clip in clips_plan:
    cid = f"{clip['id']:02d}"
    out_video = OUT_DIR / f"foltyn_gta6_clip_{cid}.mp4"
    
    if out_video.exists() and out_video.stat().st_size > 1000000:
        print(f"[{cid}] Already exists and valid: {out_video.name}")
        continue
        
    print(f"\n=======================================================")
    print(f"[{cid}] {clip['title']} ({clip['duration']}s)")
    print(f"=======================================================")
    
    v_url, a_url = get_stream_urls(clip['video_url'])
    raw_seg = RAW_DIR / f"foltyn_raw_{cid}.mp4"
    
    if not raw_seg.exists() or raw_seg.stat().st_size < 500000:
        print(f"-> Downloading 1440p raw segment ({clip['duration']}s)...")
        cmd_dl = [
            "ffmpeg", "-y",
            "-ss", str(clip['start']), "-t", str(clip['duration']), "-i", v_url,
        ]
        if a_url:
            cmd_dl += ["-ss", str(clip['start']), "-t", str(clip['duration']), "-i", a_url]
        cmd_dl += [
            "-c:v", "libx264", "-preset", "faster", "-crf", "16",
            "-c:a", "aac", "-b:a", "320k",
            "-avoid_negative_ts", "make_zero",
            str(raw_seg)
        ]
        subprocess.run(cmd_dl, check=True)
        
    # Probe source resolution
    cap = cv2.VideoCapture(str(raw_seg))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 2560
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    cap.release()
    
    # Foltyn facecam crop: top-left reaction camera
    cam_crop = {
        "x": int(src_w * 0.015),
        "y": int(src_h * 0.015),
        "w": int(src_w * 0.25),
        "h": int(src_h * 0.32)
    }
    
    # Transcribe
    print("-> Transcribing with Faster-Whisper...")
    segs, dur = transcribe(str(raw_seg))
    all_words = []
    for s in segs:
        for w in s.get('words', []):
            all_words.append(w)
            
    ass_path = RAW_DIR / f"foltyn_sub_{cid}.ass"
    generate_dynamic_ass(
        output_ass_path=ass_path,
        words=all_words,
        start_time=0.0,
        end_time=clip['duration'],
        style_preset="gaming_punchy",
        facecam_layout="top",
        hook_text=clip['hook']
    )
    
    # Render with ClipForge engine
    print(f"-> Rendering 1080x1920 vertical video (60 FPS, CRF 16, NO LOGOS)...")
    render_vertical_clip(
        source_path=str(raw_seg),
        start_time=0.0,
        end_time=clip['duration'],
        output_path=str(out_video),
        subtitle_ass_path=str(ass_path),
        audio_normalize=True,
        video_mode="streamer",
        facecam_layout="top",
        facecam_crop=cam_crop,
        logo_path=None
    )
    
    print(f"[SUCCESS] Finished {out_video.name} ({out_video.stat().st_size / (1024*1024):.1f} MB)")

print("\n" + "="*50)
print(f"All {len(clips_plan)} Foltyn campaign clips successfully generated!")
