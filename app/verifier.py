"""Post-render MP4 Quality Control verifier using FFprobe, FFmpeg, and OpenCV."""

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .config import FFMPEG_BIN

try:
    import cv2
except Exception:
    cv2 = None


def _ffprobe_path() -> str:
    return FFMPEG_BIN.replace("ffmpeg", "ffprobe") if "ffmpeg" in FFMPEG_BIN else "ffprobe"


def _parse_fps(rate_str: str) -> float:
    try:
        if "/" in str(rate_str):
            num, den = str(rate_str).split("/", 1)
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        return float(rate_str)
    except Exception:
        return 0.0


def _sample_frame(mp4_path: Path, timestamp: float) -> Optional[np.ndarray]:
    if cv2 is None:
        return None
    try:
        raw = subprocess.check_output(
            [
                FFMPEG_BIN, "-v", "error",
                "-ss", f"{max(0.0, timestamp):.2f}",
                "-i", str(mp4_path),
                "-vframes", "1",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-",
            ],
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    except Exception:
        pass
    return None


def verify_rendered_mp4(
    mp4_path: str,
    expected_duration: float,
    video_mode: str = "normal",
    facecam_layout: str = "top",
    expected_width: int = 1080,
    expected_height: int = 1920,
    content_type: str = "short",
) -> Dict[str, Any]:
    """
    Verifies an exported MP4 for container integrity, resolution, aspect ratio,
    FPS, audio sync/sample rate, duration accuracy, black/incomplete frames,
    and layout (9:16 for shorts, 16:9 horizontal for long_form).
    """
    if content_type == "long_form" and expected_width == 1080 and expected_height == 1920:
        expected_width = 1920
        expected_height = 1080
    p = Path(mp4_path)
    issues: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {}

    if not p.is_file() or p.stat().st_size < 50_000:
        return {
            "passed": False,
            "status": "failed",
            "issues": ["Output MP4 is missing or smaller than 50 KB."],
            "warnings": [],
            "metrics": {"size_bytes": p.stat().st_size if p.is_file() else 0},
        }

    metrics["size_bytes"] = p.stat().st_size

    # 1. FFprobe stream & format inspection
    try:
        raw = subprocess.check_output(
            [
                _ffprobe_path(), "-v", "error",
                "-show_format", "-show_streams",
                "-of", "json", str(p),
            ],
            stderr=subprocess.PIPE,
            timeout=15,
        )
        probe = json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception as e:
        return {
            "passed": False,
            "status": "failed",
            "issues": [f"FFprobe failed to read MP4: {e}"],
            "warnings": [],
            "metrics": metrics,
        }

    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    if not v_stream:
        issues.append("No video stream found in exported MP4.")
    else:
        w = int(v_stream.get("width", 0) or 0)
        h = int(v_stream.get("height", 0) or 0)
        fps = _parse_fps(v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate") or "0")
        pix_fmt = str(v_stream.get("pix_fmt", ""))
        v_codec = str(v_stream.get("codec_name", ""))
        v_dur = float(v_stream.get("duration") or fmt.get("duration") or 0.0)

        metrics.update({
            "width": w,
            "height": h,
            "fps": round(fps, 2),
            "pix_fmt": pix_fmt,
            "video_codec": v_codec,
            "duration": round(v_dur, 2),
        })

        if content_type == "long_form":
            if w < h or w < 1280:
                issues.append(f"Long-form resolution {w}x{h} is not horizontal 16:9 (>=1280px wide).")
        elif w != expected_width or h != expected_height:
            issues.append(f"Unexpected resolution {w}x{h} (expected {expected_width}x{expected_height}).")
        if v_codec != "h264":
            warnings.append(f"Video codec is {v_codec} instead of h264.")
        if pix_fmt and pix_fmt != "yuv420p":
            warnings.append(f"Pixel format is {pix_fmt} instead of yuv420p.")
        if fps < 10.0 or fps > 125.0:
            issues.append(f"Invalid FPS: {fps:.2f}")
        if v_dur < 3.0:
            issues.append(f"Rendered duration too short ({v_dur:.2f}s).")
        elif expected_duration > 0 and abs(v_dur - expected_duration) > max(1.5, expected_duration * 0.12):
            issues.append(
                f"Duration mismatch: rendered {v_dur:.2f}s vs expected {expected_duration:.2f}s."
            )

    if not a_stream:
        warnings.append("No audio stream found (source may have been silent).")
    else:
        a_sr = int(a_stream.get("sample_rate", 0) or 0)
        a_dur = float(a_stream.get("duration") or fmt.get("duration") or 0.0)
        a_codec = str(a_stream.get("codec_name", ""))
        metrics.update({
            "audio_codec": a_codec,
            "audio_sample_rate": a_sr,
            "audio_duration": round(a_dur, 2),
        })
        if a_sr != 48000:
            warnings.append(f"Audio sample rate is {a_sr} Hz (expected 48000 Hz).")
        v_dur_cmp = float(metrics.get("duration", 0.0))
        if v_dur_cmp > 0 and a_dur > 0 and abs(v_dur_cmp - a_dur) > 1.5:
            issues.append(f"Audio/video duration desync: video={v_dur_cmp:.2f}s, audio={a_dur:.2f}s.")

        # Audio level / clipping / silence check via FFmpeg volumedetect
        try:
            vd = subprocess.run(
                [FFMPEG_BIN, "-v", "info", "-i", str(p), "-af", "volumedetect", "-f", "null", "-"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=20,
            )
            for line in vd.stderr.splitlines():
                if "mean_volume:" in line:
                    mv = float(line.split("mean_volume:")[1].split("dB")[0].strip())
                    metrics["audio_mean_db"] = mv
                    if mv < -48.0:
                        warnings.append(f"Audio track is near-silent (mean {mv:.1f} dB).")
                elif "max_volume:" in line:
                    mx = float(line.split("max_volume:")[1].split("dB")[0].strip())
                    metrics["audio_max_db"] = mx
        except Exception:
            pass

    # 2. Visual frame integrity & layout check
    dur_val = float(metrics.get("duration", expected_duration) or expected_duration or 10.0)
    if cv2 is not None and dur_val > 1.0:
        sample_ts = [
            min(dur_val * 0.10, 2.0),
            dur_val * 0.35,
            dur_val * 0.65,
            max(0.2, dur_val - 0.25),
        ]
        black_frames = 0
        readable_frames = 0
        face_hits = 0
        cascade = None
        if video_mode == "streamer" and facecam_layout == "top":
            try:
                cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
            except Exception:
                cascade = None

        for ts in sample_ts:
            frame = _sample_frame(p, ts)
            if frame is None:
                continue
            readable_frames += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < 8.0 and float(np.std(gray)) < 4.0:
                black_frames += 1

            if video_mode == "streamer" and facecam_layout == "top" and frame.shape[0] >= 736:
                top_cam = gray[0:736, :]
                bot_game = gray[740:, :]
                if float(np.mean(top_cam)) < 6.0 and float(np.std(top_cam)) < 3.0:
                    warnings.append(f"Top facecam region appears black at {ts:.1f}s.")
                if float(np.mean(bot_game)) < 6.0 and float(np.std(bot_game)) < 3.0:
                    warnings.append(f"Bottom gameplay region appears black at {ts:.1f}s.")
                if cascade is not None and not cascade.empty():
                    faces = cascade.detectMultiScale(top_cam, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
                    if len(faces) > 0:
                        face_hits += 1

        metrics["readable_sample_frames"] = readable_frames
        metrics["black_sample_frames"] = black_frames
        if video_mode == "streamer" and facecam_layout == "top":
            metrics["face_visible_samples"] = face_hits
            if readable_frames >= 2 and face_hits == 0:
                warnings.append("No frontal face detected in top facecam panel during spot-check.")

        if readable_frames == 0:
            issues.append("Could not decode any video frames for visual verification.")
        elif black_frames >= max(2, readable_frames):
            issues.append(f"Detected {black_frames}/{readable_frames} black/empty sample frames.")

    passed = len(issues) == 0
    status = "passed" if (passed and not warnings) else ("warning" if passed else "failed")

    return {
        "passed": passed,
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "metrics": metrics,
    }
