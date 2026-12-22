import os
import json
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .config import (
    FFMPEG_BIN,
    WHISPER_MODEL,
    WHISPER_DEVICE,
    WHISPER_COMPUTE_TYPE,
    MAX_CLIPS_PER_SOURCE,
    LOGOS,
)
from .signals import generate_multisignal_candidates
from .tournament import run_clip_tournament
from .intelligence import find_candidate_clips
from .reviewer import review_candidate
from .editor import generate_dynamic_ass, escape_ffmpeg_filter_path, render_vertical_clip
from .db import execute, one, now

_MODEL = None


def transcribe(path):
    global _MODEL

    cache_file = Path(path).with_suffix('.transcript.json')
    if cache_file.is_file():
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached = json.load(f)
                if cached.get('segs') and cached.get('duration'):
                    print(f"[Whisper] Loaded cached transcript with {len(cached['segs'])} segments.")
                    return cached['segs'], float(cached['duration'])
        except Exception:
            pass

    if _MODEL is None:
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE
        )

    segs, info = _MODEL.transcribe(
        path,
        word_timestamps=True,
        vad_filter=True
    )

    out = []

    for s in segs:
        out.append({
            'start': s.start,
            'end': s.end,
            'text': s.text.strip(),
            'words': [
                {
                    'word': w.word,
                    'start': w.start,
                    'end': w.end
                }
                for w in (s.words or [])
            ]
        })

    dur = (
        getattr(info, 'duration', 0)
        or (out[-1]['end'] if out else 0)
    )

    try:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump({'segs': out, 'duration': dur}, f)
    except Exception:
        pass

    return (out, dur)


def choose_clips(
    segs,
    duration,
    job_id: int = 0,
    channel_slug: str = "vexryn_gta6",
    video_path: str = None
):
    """
    ClipForge 3.0 Multi-Signal Tournament Engine:
    1. Multi-Signal Detection (Audio spikes + OpenCV visual motion + Speech reactions + Arc)
    2. AI Clip Tournament (Hybrid AI evaluation: Gemini / Ollama Qwen & Llama / Rules)
    3. Boundary Optimization & Deduplication
    """
    if duration <= 0:
        return []

    # Try Multi-Signal Tournament first if video_path exists (especially for gameplay)
    if video_path and Path(video_path).is_file():
        try:
            print("[ClipForge 3.0] Running Multi-Signal Detection (Audio, Visual Motion, Dialogue)...")
            multi_candidates = generate_multisignal_candidates(
                video_path=video_path,
                segs=segs,
                total_duration=duration,
                channel_slug=channel_slug
            )

            if multi_candidates:
                print(f"[ClipForge 3.0] Launching AI Tournament for {len(multi_candidates)} contenders...")
                top_cap = MAX_CLIPS_PER_SOURCE if MAX_CLIPS_PER_SOURCE > 0 else None
                tournament_winners = run_clip_tournament(
                    candidates=multi_candidates,
                    job_id=job_id,
                    top_n=top_cap,
                    segs=segs,
                    total_duration=duration,
                )

                if tournament_winners:
                    class RichChoice(tuple):
                        def __new__(cls, a, b, i, score, cand):
                            obj = super().__new__(cls, (a, b, i, score))
                            obj.cand = cand
                            return obj

                    return [
                        RichChoice(
                            w["optimized_start"],
                            w["optimized_end"],
                            idx,
                            w["final_score"],
                            w
                        )
                        for idx, w in enumerate(tournament_winners, 1)
                    ]
        except Exception as e:
            print(f"[ClipForge 3.0] Multi-signal tournament error: {e}. Falling back to intelligence finder.")

    # Fallback to Transcript Intelligence & Reviewer
    candidates = find_candidate_clips(
        segs=segs,
        total_duration=duration,
        channel_slug=channel_slug
    )

    now_ts = now()
    evaluated_picks = []

    for idx, cand in enumerate(candidates, 1):
        execute(
            '''
            INSERT INTO clip_candidates
            (job_id, channel_slug, start, end, duration, title, transcript, hook_score, standalone_score, quality_score, reasoning, status, created_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'reviewed', ?)
            ''',
            (
                job_id,
                channel_slug,
                cand["start"],
                cand["end"],
                cand["duration"],
                cand["title"],
                cand["transcript"],
                cand["hook_score"],
                cand["standalone_score"],
                cand["quality_score"],
                cand["reasoning"],
                now_ts
            )
        )
        cand_db = one("SELECT id FROM clip_candidates ORDER BY id DESC LIMIT 1")
        cand_id = cand_db["id"] if cand_db else idx

        review = review_candidate(cand, channel_slug)

        execute(
            '''
            INSERT INTO clip_evaluations
            (candidate_id, clip_id, reviewer_score, verdict, hook_critique, context_critique, payoff_critique, alternative_hooks, adjusted_start, adjusted_end, created_at)
            VALUES(?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                cand_id,
                review["reviewer_score"],
                review["verdict"],
                review["hook_critique"],
                review["context_critique"],
                review["payoff_critique"],
                json.dumps(review.get("alternative_hooks", [])),
                review.get("adjusted_start", cand["start"]),
                review.get("adjusted_end", cand["end"]),
                now_ts
            )
        )

        if review["verdict"] == "rejected":
            continue

        final_start = review.get("adjusted_start", cand["start"])
        final_end = review.get("adjusted_end", cand["end"])
        final_score = (cand["quality_score"] * 0.5) + (review["reviewer_score"] * 0.5)

        cand["final_start"] = final_start
        cand["final_end"] = final_end
        cand["final_score"] = round(final_score, 1)
        cand["review"] = review

        evaluated_picks.append(cand)

    if not evaluated_picks and candidates:
        for c in candidates:
            c["final_start"] = c["start"]
            c["final_end"] = c["end"]
            c["final_score"] = c["quality_score"]
            c["review"] = {
                "verdict": "approved_fallback",
                "reviewer_score": c["quality_score"],
                "alternative_hooks": []
            }
            evaluated_picks.append(c)

    evaluated_picks.sort(key=lambda x: x["final_score"], reverse=True)
    top_picks = evaluated_picks

    class RichChoice(tuple):
        def __new__(cls, a, b, i, score, cand):
            obj = super().__new__(cls, (a, b, i, score))
            obj.cand = cand
            return obj

    return [
        RichChoice(
            p["final_start"],
            p["final_end"],
            i,
            p["final_score"],
            p
        )
        for i, p in enumerate(top_picks, 1)
    ]


def render(source, a, b, segs, outdir, n, style_preset: str = "gaming_punchy",
           video_mode: str = "streamer", facecam_layout: str = "top",
           facecam_crop: dict = None, hook_text: str = ""):
    """
    Renders vertical 1080x1920 clip with word-level highlighted dynamic subtitles,
    optional 3.5s on-screen hook banner, loudness normalization, and
    automatic campaign logo overlay (reads active_logo from DB settings).
    """
    from .db import execute as _exec

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    af = outdir / f'clip_{n:02d}.ass'
    mp4 = outdir / f'clip_{n:02d}.mp4'

    words = [
        w
        for s in segs
        for w in (s.get('words') or [])
    ]

    generate_dynamic_ass(
        output_ass_path=af,
        words=words,
        start_time=a,
        end_time=b,
        style_preset=style_preset,
        facecam_layout=facecam_layout if video_mode == "streamer" else "normal",
        hook_text=hook_text
    )

    # ── Read logo settings from DB ────────────────────────────────────────────
    ss = {r['key']: r['value'] for r in _exec('SELECT key,value FROM settings', fetch=True)}
    active_logo_name = ss.get('active_logo', '')
    logo_p = None
    if active_logo_name:
        candidate = LOGOS / active_logo_name
        if candidate.exists():
            logo_p = candidate
    else:
        # Auto-detect default logo
        for ext in ['.png', '.webp', '.jpg', '.jpeg']:
            candidate = LOGOS / f'default{ext}'
            if candidate.exists():
                logo_p = candidate
                break

    logo_position = ss.get('logo_position', 'bottom_right')
    logo_scale = float(ss.get('logo_scale', '0.18'))
    logo_opacity = float(ss.get('logo_opacity', '0.92'))

    render_vertical_clip(
        source_path=source,
        start_time=a,
        end_time=b,
        output_path=str(mp4),
        subtitle_ass_path=str(af),
        audio_normalize=True,
        video_mode=video_mode,
        facecam_layout=facecam_layout,
        facecam_crop=facecam_crop or {},
        logo_path=str(logo_p) if logo_p else None,
        logo_position=logo_position,
        logo_scale=logo_scale,
        logo_opacity=logo_opacity,
    )

    return str(mp4)
