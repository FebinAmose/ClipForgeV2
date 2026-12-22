import os
import sys
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
OUT_DIR = BASE_DIR / "data" / "output" / "speed_curated_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR = BASE_DIR / "data" / "downloads" / "speed_segments"
RAW_DIR.mkdir(parents=True, exist_ok=True)

FFMPEG = r"ffmpeg"
URL = "https://www.youtube.com/watch?v=hwSg39yIBGU"

selected_json = BASE_DIR / "data" / "selected_speed_clips.json"
if not selected_json.exists():
    selected_json = BASE_DIR / "data" / "debug" / "selected_speed_clips.json"

with open(selected_json, "r", encoding="utf-8") as f:
    clips = json.load(f)

print(f"Loaded {len(clips)} clips to process.")

def get_stream_urls():
    import yt_dlp
    ydl_opts = {'format': 'bestvideo[height<=1080]+bestaudio/best[height<=1080]/best', 'quiet': True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(URL, download=False)
        # Check if single stream or separate audio/video
        if 'requested_formats' in info and len(info['requested_formats']) >= 2:
            video_url = info['requested_formats'][0]['url']
            audio_url = info['requested_formats'][1]['url']
            return video_url, audio_url
        else:
            return info['url'], None

video_url, audio_url = get_stream_urls()
print("Direct stream URLs extracted successfully.")

def escape_ass_text(text):
    return text.replace('\\', '\\\\').replace('{', '\\{').replace('}', '\\}').replace('\n', ' ')

for idx, clip in enumerate(clips, 1):
    clip_num = f"{idx:02d}"
    out_file = OUT_DIR / f"speed_clip_{clip_num}.mp4"
    if out_file.exists() and out_file.stat().st_size > 500000:
        print(f"[{clip_num}/{len(clips)}] Already exists: {out_file.name}")
        continue
        
    start_sec = clip['start']
    dur_sec = clip['duration']
    title = clip['title']
    print(f"\n==================================================")
    print(f"[{clip_num}/{len(clips)}] Processing: {title}")
    print(f"Start: {start_sec}s | Duration: {dur_sec}s | Type: {clip['type'].upper()}")
    print(f"==================================================")
    
    # 1. Download raw segment using ffmpeg seeking direct stream URL
    raw_seg = RAW_DIR / f"seg_{clip_num}.mp4"
    if not raw_seg.exists() or raw_seg.stat().st_size < 100000:
        print(f"[1/3] Downloading segment {clip_num} ({dur_sec}s)...")
        if audio_url:
            cmd_dl = [
                FFMPEG, "-y",
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", video_url,
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", audio_url,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-c:a", "aac", "-b:a", "192k",
                "-avoid_negative_ts", "make_zero",
                str(raw_seg)
            ]
        else:
            cmd_dl = [
                FFMPEG, "-y",
                "-ss", str(start_sec), "-t", str(dur_sec), "-i", video_url,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-c:a", "aac", "-b:a", "192k",
                "-avoid_negative_ts", "make_zero",
                str(raw_seg)
            ]
        p = subprocess.run(cmd_dl, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"Error downloading segment: {p.stderr[-500:]}")
            continue
            
    # 2. Extract audio and transcribe with Whisper for word-level subtitles
    print(f"[2/3] Transcribing with Whisper for subtitles...")
    from app.pipeline import transcribe
    segs, audio_dur = transcribe(str(raw_seg))
    
    # Generate ASS subtitle file
    ass_path = RAW_DIR / f"sub_{clip_num}.ass"
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial Black,72,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,5,2,2,40,40,920,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def format_ts(sec):
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = int(sec % 60)
        cs = int(round((sec - int(sec)) * 100))
        if cs >= 100: cs = 99
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    events = []
    for s in segs:
        words = s.get('words', [])
        if not words:
            st = format_ts(s['start'])
            et = format_ts(s['end'])
            txt = escape_ass_text(s['text'].strip())
            if txt:
                events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{txt}")
        else:
            # Group into 3-4 words for dynamic snappy punchy karaoke-style appearance
            chunk_size = 3
            for i in range(0, len(words), chunk_size):
                chunk = words[i:i+chunk_size]
                st = format_ts(chunk[0]['start'])
                et = format_ts(chunk[-1]['end'])
                txt = " ".join([escape_ass_text(w['word'].strip()) for w in chunk]).strip().upper()
                if txt:
                    # Highlight active words with bright yellow &H0000FFFF
                    colored_txt = f"{{\\c&H0000FFFF\\}}{txt}{{\\c&H00FFFFFF\\}}"
                    events.append(f"Dialogue: 0,{st},{et},Default,,0,0,0,,{colored_txt}")
                    
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header + "\n".join(events) + "\n")

    # 3. Render Streamer Vertical Layout (Facecam top, GTA 6 gameplay bottom)
    print(f"[3/3] Rendering 1080x1920 60FPS vertical clip...")
    # Speed's facecam in his 16:9 stream is typically in the top-right corner.
    # We crop facecam (top-right) -> scale to 1080x800 -> place on top
    # We crop gameplay center -> scale to 1080x1120 -> place on bottom
    # Subtitles in the center separator
    escaped_ass = str(ass_path).replace("\\", "/").replace(":", "\\:")
    filter_complex = (
        f"[0:v]split=2[cam_in][game_in];"
        f"[cam_in]crop=w=iw*0.28:h=ih*0.38:x=iw*0.71:y=ih*0.02,scale=1080:800:force_original_aspect_ratio=decrease,pad=1080:800:(ow-iw)/2:(oh-ih)/2:black[cam];"
        f"[game_in]crop=w=ih*(9/16)*1.4:h=ih:x=(iw-ow)/2:y=0,scale=1080:1120[game];"
        f"[cam][game]vstack=inputs=2[v_stacked];"
        f"[v_stacked]subtitles='{escaped_ass}'[v_out]"
    )
    
    cmd_render = [
        FFMPEG, "-y",
        "-i", str(raw_seg),
        "-filter_complex", filter_complex,
        "-map", "[v_out]",
        "-map", "0:a",
        "-c:v", "libx264", "-preset", "faster", "-crf", "18",
        "-af", "loudnorm=I=-14:LRA=7:tp=-1.5",
        "-c:a", "aac", "-b:a", "256k",
        "-r", "60",
        str(out_file)
    ]
    
    res = subprocess.run(cmd_render, capture_output=True, text=True)
    if res.returncode == 0:
        mb = out_file.stat().st_size / (1024 * 1024)
        print(f"[SUCCESS] Finished speed_clip_{clip_num}.mp4 ({mb:.1f} MB)")
    else:
        print(f"[FAIL] Rendering failed: {res.stderr[-500:]}")

print("\nAll curated clips processing completed!")
