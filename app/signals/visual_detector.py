import json
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

from ..config import FFMPEG_BIN


def _probe_duration(video_path: Path) -> float:
    ffprobe = FFMPEG_BIN.replace("ffmpeg", "ffprobe") if "ffmpeg" in FFMPEG_BIN else "ffprobe"
    try:
        out = subprocess.check_output(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video_path)],
            stderr=subprocess.DEVNULL,
            timeout=10
        )
        return float(json.loads(out.decode("utf-8", errors="ignore")).get("format", {}).get("duration", 0.0) or 0.0)
    except Exception:
        return 0.0


def analyze_visual_motion(
    video_path: str,
    anchor_points: Optional[List[float]] = None,
    max_samples: int = 15,
    sample_interval_sec: float = 2.0
) -> List[Dict[str, Any]]:
    """
    Single-pass full-timeline visual action & scene-cut detector via FFmpeg pipe.
    Samples 1 fps (or 0.5 fps on multi-hour VODs) across the entire video in one
    streaming decode pass so every clip candidate receives real visual motion data.
    """
    p = Path(video_path)
    if not p.is_file():
        return []

    duration = _probe_duration(p)
    # Use 0.5 fps with keyframe-only decoding (-skip_frame nokey) so even
    # multi-hour 1440p60 VODs scan in seconds instead of decoding millions of frames.
    sample_fps = 0.25 if duration > 7200 else (0.5 if duration > 1800 else 1.0)
    dt = 1.0 / sample_fps
    w, h = 96, 54
    frame_bytes = w * h

    cmd = [
        FFMPEG_BIN,
        "-v", "error",
        "-skip_frame", "nokey",
        "-i", str(p),
        "-an",
        "-vf", f"fps={sample_fps},scale={w}:{h}",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "-"
    ]

    deltas: List[float] = []
    flash_deltas: List[float] = []
    prev_frame = None

    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(h, w).astype(np.int16)
            if prev_frame is not None:
                diff = np.abs(frame - prev_frame)
                mean_diff = float(np.mean(diff))
                # High-percentile pixel change detects explosions/UI flashes/cuts.
                p90_diff = float(np.percentile(diff, 90))
                deltas.append(mean_diff)
                flash_deltas.append(p90_diff)
            prev_frame = frame
        proc.wait()
    except Exception as e:
        print(f"[VisualDetector] Single-pass motion analysis error: {e}")
        return []

    if len(deltas) < 3:
        return []

    arr = np.asarray(deltas, dtype=np.float32)
    flash = np.asarray(flash_deltas, dtype=np.float32)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    baseline = max(2.0, med)

    motion_events: List[Dict[str, Any]] = []
    cur_start_idx: Optional[int] = None
    cur_end_idx = 0
    cur_peak_score = 0.0
    cur_peak_diff = 0.0

    for i, val in enumerate(arr):
        z = (float(val) - med) / max(mad, baseline * 0.35, 1.0)
        # Normalize motion score cleanly to 0..100 relative to stream baseline.
        rel_score = (float(val) / baseline) * 32.0 + max(0.0, z) * 14.0
        if flash[i] > 55.0:
            rel_score += 12.0
        motion_score = min(100.0, max(0.0, rel_score))

        if motion_score >= 42.0:
            if cur_start_idx is None:
                cur_start_idx = i
                cur_end_idx = i
                cur_peak_score = motion_score
                cur_peak_diff = float(val)
            elif i - cur_end_idx <= 2:
                cur_end_idx = i
                cur_peak_score = max(cur_peak_score, motion_score)
                cur_peak_diff = max(cur_peak_diff, float(val))
            else:
                motion_events.append({
                    "start": round(cur_start_idx * dt, 2),
                    "end": round((cur_end_idx + 1) * dt, 2),
                    "motion_score": round(cur_peak_score, 1),
                    "category": "high_action" if cur_peak_score >= 65.0 or cur_peak_diff >= baseline * 2.4 else "active_gameplay"
                })
                cur_start_idx = i
                cur_end_idx = i
                cur_peak_score = motion_score
                cur_peak_diff = float(val)

    if cur_start_idx is not None:
        motion_events.append({
            "start": round(cur_start_idx * dt, 2),
            "end": round((cur_end_idx + 1) * dt, 2),
            "motion_score": round(cur_peak_score, 1),
            "category": "high_action" if cur_peak_score >= 65.0 or cur_peak_diff >= baseline * 2.4 else "active_gameplay"
        })

    return motion_events
