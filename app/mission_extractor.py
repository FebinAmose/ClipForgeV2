"""Mission extraction (manual timestamps + AI-assisted boundary detection) for Vexryn long-form videos."""

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .config import FFMPEG_BIN, OLLAMA_URL, OUTPUT
from .tournament import resolve_ollama_model

MISSION_START_CUES = (
    "mission", "heist", "setup", "finale", "contract", "objective",
    "let's start", "starting", "next up", "we are doing", "time to",
    "briefing", "loadout", "get ready", "chapter", "job",
)

MISSION_END_CUES = (
    "mission passed", "heist passed", "mission complete", "completed",
    "we did it", "finally", "that's done", "escaped", "payout",
    "respect+", "gg", "onto the next", "finished", "survived",
)


def parse_timestamp(value: Any) -> float:
    """Parse seconds (float/int) or HH:MM:SS / MM:SS string into seconds."""
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    s = str(value or "").strip()
    if not s:
        return 0.0
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return max(0.0, float(s))
    parts = s.split(":")
    if len(parts) == 2:
        m, sec = float(parts[0]), float(parts[1])
        return max(0.0, m * 60.0 + sec)
    if len(parts) == 3:
        h, m, sec = float(parts[0]), float(parts[1]), float(parts[2])
        return max(0.0, h * 3600.0 + m * 60.0 + sec)
    raise ValueError(f"Invalid timestamp format: {value!r}")


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or H:MM:SS for YouTube chapters."""
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def validate_segments(segments: List[Dict[str, Any]], video_duration: float = 0.0) -> List[Dict[str, Any]]:
    """Validate and normalize manual or AI-proposed mission segments."""
    cleaned: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments or []):
        start = parse_timestamp(seg.get("start", 0))
        end = parse_timestamp(seg.get("end", 0))
        if video_duration > 0:
            start = max(0.0, min(start, video_duration))
            end = max(0.0, min(end, video_duration))
        if end <= start + 0.5:
            continue
        label = str(seg.get("label") or f"Part {idx + 1}").strip()
        cleaned.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "duration": round(end - start, 2),
            "label": label[:80],
        })
    cleaned.sort(key=lambda x: x["start"])
    if not cleaned:
        raise ValueError("No valid segments provided (end must be greater than start).")
    return cleaned


def generate_chapters_from_segments(segments: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build stitched output-timeline YouTube chapter markers from segments."""
    chapters: List[Dict[str, str]] = []
    cursor = 0.0
    for idx, seg in enumerate(segments):
        label = str(seg.get("label") or f"Section {idx + 1}").strip()
        chapters.append({
            "timestamp": format_timestamp(cursor),
            "seconds": round(cursor, 2),
            "title": label,
        })
        cursor += float(seg.get("duration") or (float(seg["end"]) - float(seg["start"])))
    return chapters


def detect_mission_boundaries(
    segs: List[Dict[str, Any]],
    duration: float,
    source_title: str = "",
) -> List[Dict[str, Any]]:
    """
    AI-assisted + heuristic mission boundary detector.
    Works with Whisper transcript segments and falls back to full-video or
    pause-based segmentation when transcript cues are sparse.
    """
    if duration <= 0:
        return []

    if not segs:
        return [{
            "label": source_title[:70] or "Full Gameplay Session",
            "start": 0.0,
            "end": round(duration, 2),
            "duration": round(duration, 2),
            "confidence": 0.5,
            "reason": "No transcript available; defaulting to full source duration.",
            "chapters": [{"timestamp": "00:00", "seconds": 0.0, "title": "Full Gameplay"}],
        }]

    # Identify major pauses (>= 10s) and explicit mission start/end cues
    boundaries: List[float] = [0.0]
    cue_notes: List[Dict[str, Any]] = []

    for i, s in enumerate(segs):
        txt = (s.get("text") or "").lower()
        t_start = float(s.get("start", 0.0))
        t_end = float(s.get("end", t_start))

        if i > 0:
            prev_end = float(segs[i - 1].get("end", 0.0))
            if t_start - prev_end >= 12.0:
                boundaries.append(t_start)
                cue_notes.append({"time": t_start, "kind": "pause", "text": s.get("text", "")[:80]})

        if any(c in txt for c in MISSION_START_CUES):
            cue_notes.append({"time": t_start, "kind": "start", "text": s.get("text", "")[:80]})
            if t_start - boundaries[-1] >= 120.0:
                boundaries.append(max(0.0, t_start - 2.0))

        if any(c in txt for c in MISSION_END_CUES):
            cue_notes.append({"time": t_end, "kind": "end", "text": s.get("text", "")[:80]})
            if duration - t_end >= 60.0 and (t_end + 5.0) - boundaries[-1] >= 120.0:
                boundaries.append(min(duration, t_end + 5.0))

    if duration - boundaries[-1] >= 45.0:
        boundaries.append(round(duration, 2))
    else:
        boundaries[-1] = round(duration, 2)

    # Deduplicate close boundaries (< 90s apart) unless it's the final end
    merged_bounds = [boundaries[0]]
    for b in boundaries[1:-1]:
        if b - merged_bounds[-1] >= 90.0:
            merged_bounds.append(b)
    if boundaries[-1] > merged_bounds[-1] + 5.0:
        merged_bounds.append(boundaries[-1])

    candidates: List[Dict[str, Any]] = []
    for idx in range(len(merged_bounds) - 1):
        st = round(merged_bounds[idx], 2)
        en = round(merged_bounds[idx + 1], 2)
        dur = round(en - st, 2)
        if dur < 30.0:
            continue
        seg_texts = [
            (s.get("text") or "").strip()
            for s in segs
            if float(s.get("end", 0)) >= st and float(s.get("start", 0)) <= en
        ]
        snippet = " ".join(seg_texts[:5])[:240]
        label = f"Mission {idx + 1}"
        if source_title and len(merged_bounds) == 2:
            label = source_title[:70]
        candidates.append({
            "label": label,
            "start": st,
            "end": en,
            "duration": dur,
            "confidence": 0.72 if cue_notes else 0.55,
            "reason": f"Detected from transcript/gameplay pacing ({len(seg_texts)} speech segments).",
            "preview_text": snippet,
            "chapters": [{"timestamp": "00:00", "seconds": 0.0, "title": label}],
        })

    # Optional local Ollama refinement for naming & chapter labels
    model_name = resolve_ollama_model()
    if model_name and candidates and len(candidates) <= 8:
        try:
            summary_lines = [
                f"{i+1}. {format_timestamp(c['start'])}-{format_timestamp(c['end'])}: {c.get('preview_text','')[:140]}"
                for i, c in enumerate(candidates)
            ]
            prompt = (
                f"Source video: {source_title or 'GTA Gameplay'}\n"
                "Give short, accurate GTA mission/section titles (3-6 words each) for these segments:\n"
                + "\n".join(summary_lines)
                + '\nReturn JSON: {"titles": ["..."]}'
            )
            resp = requests.post(
                OLLAMA_URL,
                json={"model": model_name, "prompt": prompt, "stream": False, "format": "json"},
                timeout=18,
            )
            if resp.status_code == 200:
                parsed = json.loads(resp.json().get("response") or "{}")
                titles = parsed.get("titles") or []
                for i, t in enumerate(titles):
                    if i < len(candidates) and isinstance(t, str) and t.strip():
                        candidates[i]["label"] = t.strip()[:70]
                        candidates[i]["chapters"][0]["title"] = candidates[i]["label"]
        except Exception:
            pass

    if not candidates:
        candidates.append({
            "label": source_title[:70] or "Full Mission Gameplay",
            "start": 0.0,
            "end": round(duration, 2),
            "duration": round(duration, 2),
            "confidence": 0.5,
            "reason": "Full source selected.",
            "chapters": [{"timestamp": "00:00", "seconds": 0.0, "title": "Full Mission"}],
        })

    return candidates


def extract_segment_preview(source_path: str, start: float, end: float, out_name: Optional[str] = None) -> Path:
    """Fast stream-copy preview extraction for a user-selected timestamp range."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {source_path}")
    dur = max(1.0, min(60.0, float(end) - float(start)))
    preview_dir = OUTPUT / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fname = out_name or f"preview_{src.stem}_{int(start)}_{int(end)}.mp4"
    out_path = preview_dir / fname
    cmd = [
        FFMPEG_BIN, "-y",
        "-ss", str(max(0.0, float(start))),
        "-i", str(src),
        "-t", str(dur),
        "-c", "copy",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size < 1024:
        raise RuntimeError(f"Preview extraction failed: {proc.stderr[-400:]}")
    return out_path
