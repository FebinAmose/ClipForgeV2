import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

from .config import FFMPEG_BIN


def format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp: H:MM:SS.cs"""
    seconds = max(0.0, float(seconds))
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        s += 1
        cs -= 100
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def escape_ffmpeg_filter_path(path: Any) -> str:
    """
    Escapes paths strictly for FFmpeg filter arguments.
    FFmpeg subtitles filter requires special handling of Windows drive colons,
    backslashes, single quotes, commas, and brackets.
    """
    p = str(Path(path).resolve()).replace("\\", "/")
    p = p.replace(":", r"\:")
    p = p.replace("[", r"\[").replace("]", r"\]")
    p = p.replace(",", r"\,")
    p = p.replace("'", r"\'")
    return p


def _wrap_hook_lines(text: str, max_chars: int = 26) -> str:
    words = (text or "").strip().split()
    if not words:
        return ""
    lines = []
    cur = []
    for w in words:
        if cur and sum(len(x) + 1 for x in cur) + len(w) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
        if len(lines) == 2:
            break
    if cur and len(lines) < 2:
        lines.append(" ".join(cur))
    return r"\N".join(lines)


def generate_dynamic_ass(
    output_ass_path: Path,
    words: List[Dict[str, Any]],
    start_time: float,
    end_time: float,
    style_preset: str = "gaming_punchy",
    facecam_layout: str = "normal",
    hook_text: str = ""
) -> Path:
    """
    Generates dynamic word-by-word highlighted ASS subtitles plus an optional
    3.5-second top hook banner positioned cleanly in the layout safe zone.
    """
    clip_words = [
        w for w in words
        if float(w.get("end", 0)) >= start_time and float(w.get("start", 0)) <= end_time
    ]

    font_name = "Arial"
    font_size = 68
    primary_color = "&H00FFFFFF"      # Crisp White
    highlight_color = "&H0000FFFF"    # Neon Yellow in ASS &H00BBGGRR
    outline_color = "&H00000000"
    back_color = "&HA0000000"
    # In bottom-cam layout, lift captions above the 640px facecam bar.
    if facecam_layout == "bottom":
        margin_v = 700
        hook_margin_v = 210
    elif facecam_layout == "top":
        # Captions sit cleanly in lower-mid gameplay; 3.5s hook sits just below the 736px facecam seam.
        margin_v = 410
        hook_margin_v = 768
    else:
        margin_v = 420
        hook_margin_v = 220

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},{primary_color},&H000000FF,{outline_color},{back_color},-1,0,0,0,100,100,0,0,1,6,2,2,60,60,{margin_v},1
Style: HookBanner,{font_name},56,&H0000FFFF,&H000000FF,&H00000000,&HC0000000,-1,0,0,0,100,100,0,0,1,7,3,8,70,70,{hook_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    clean_hook = _wrap_hook_lines(str(hook_text or "").replace("{", "").replace("}", ""), max_chars=26)
    if clean_hook:
        hook_end = min(max(1.5, float(end_time) - float(start_time)), 3.5)
        events.append(
            f"Dialogue: 1,{format_ass_time(0.0)},{format_ass_time(hook_end)},HookBanner,,0,0,0,,{clean_hook}"
        )
    # Build natural phrase chunks (max 4 words, split on sentence endings or >0.45s pauses).
    chunks: List[List[Dict[str, Any]]] = []
    cur_chunk: List[Dict[str, Any]] = []
    for idx, w in enumerate(clip_words):
        raw_w = str(w.get("word", "")).strip()
        if not raw_w:
            continue
        if cur_chunk:
            prev_end = float(cur_chunk[-1].get("end", 0.0))
            cur_start = float(w.get("start", prev_end))
            prev_text = str(cur_chunk[-1].get("word", "")).strip()
            if len(cur_chunk) >= 4 or (cur_start - prev_end) >= 0.45 or prev_text.endswith((".", "!", "?")):
                chunks.append(cur_chunk)
                cur_chunk = []
        cur_chunk.append(w)
    if cur_chunk:
        chunks.append(cur_chunk)

    prev_event_end = 0.0
    for chunk in chunks:
        if not chunk:
            continue

        chunk_start = max(0.0, float(chunk[0]["start"]) - start_time)
        chunk_end = min(end_time - start_time, float(chunk[-1]["end"]) - start_time)

        if chunk_end <= chunk_start:
            continue

        for target_idx, active_word in enumerate(chunk):
            w_start = max(prev_event_end, max(0.0, float(active_word["start"]) - start_time))
            w_end = min(end_time - start_time, float(active_word["end"]) - start_time)
            if target_idx < len(chunk) - 1:
                next_s = max(0.0, float(chunk[target_idx + 1]["start"]) - start_time)
                if next_s > w_start:
                    w_end = min(w_end, next_s)

            if w_end <= w_start + 0.02:
                continue

            parts = []
            for j, w in enumerate(chunk):
                raw_text = str(w.get("word", "")).strip().replace("{", "").replace("}", "")
                if j == target_idx:
                    parts.append(r"{\c" + highlight_color + r"}" + raw_text + r"{\r}")
                else:
                    parts.append(raw_text)

            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Default,,0,0,0,,{line_text}"
            )
            prev_event_end = w_end

    output_ass_path.parent.mkdir(parents=True, exist_ok=True)
    output_ass_path.write_text(header + "\n".join(events), encoding="utf-8")
    return output_ass_path


def render_vertical_clip(
    source_path: str,
    start_time: float,
    end_time: float,
    output_path: str,
    subtitle_ass_path: Optional[str] = None,
    audio_normalize: bool = True,
    video_mode: str = "streamer",
    facecam_layout: str = "top",
    facecam_crop: Optional[dict] = None,
    logo_path: Optional[str] = None,
    logo_position: str = "bottom_right",
    logo_scale: float = 0.18,
    logo_opacity: float = 0.92,
) -> str:
    """
    Renders high-quality 1080x1920 vertical video with aspect-ratio-safe
    facecam split layouts (defaulting to Top 1080x640 Facecam + Bottom 1080x1280 Gameplay),
    ASS dynamic subtitles applied cleanly after compositing, loudness normalization,
    and an optional campaign logo overlay burned in at a chosen corner.

    logo_position: "bottom_right" | "bottom_left" | "top_right" | "top_left"
    logo_scale: fraction of output width (0.0–1.0), default 0.18 (~194px wide on 1080)
    logo_opacity: 0.0–1.0
    """
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_subs = bool(subtitle_ass_path and Path(subtitle_ass_path).exists())
    escaped_sub_path = escape_ffmpeg_filter_path(Path(subtitle_ass_path)) if has_subs else ""

    crop = facecam_crop or {}
    streamer = video_mode == "streamer" and all(k in crop for k in ("x", "y", "w", "h"))

    filter_complex = None
    video_filter = None

    if streamer:
        x, y, w, h = [int(float(crop[k])) for k in ("x", "y", "w", "h")]
        w = max(32, w & ~1)
        h = max(32, h & ~1)
        x = max(0, x & ~1)
        y = max(0, y & ~1)

        if facecam_layout == "top":
            # Pro split: Top 1080x736 (~38.3%) reaction facecam + Bottom 1080x1184 (~61.7%) gameplay + clean seam.
            core = (
                f"[0:v]crop={w}:{h}:{x}:{y},scale=1080:736:force_original_aspect_ratio=increase,crop=1080:736,setsar=1[cam];"
                f"[0:v]scale=1080:1184:force_original_aspect_ratio=increase,crop=1080:1184,setsar=1[base];"
                f"[cam][base]vstack=inputs=2,drawbox=x=0:y=734:w=1080:h=4:color=0x0f172a@0.95:t=fill"
            )
        elif facecam_layout == "bottom":
            core = (
                f"[0:v]scale=1080:1280:force_original_aspect_ratio=increase,crop=1080:1280,setsar=1[base];"
                f"[0:v]crop={w}:{h}:{x}:{y},scale=1080:640:force_original_aspect_ratio=increase,crop=1080:640,setsar=1[cam];"
                f"[base][cam]vstack=inputs=2,drawbox=x=0:y=1278:w=1080:h=4:color=0x0f172a@0.95:t=fill"
            )
        elif facecam_layout == "side_by_side":
            core = (
                f"[0:v]scale=720:1920:force_original_aspect_ratio=increase,crop=720:1920,setsar=1[base];"
                f"[0:v]crop={w}:{h}:{x}:{y},scale=360:1920:force_original_aspect_ratio=increase,crop=360:1920,setsar=1[cam];"
                f"[base][cam]hstack=inputs=2"
            )
        else:  # pip
            core = (
                f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[base];"
                f"[0:v]crop={w}:{h}:{x}:{y},scale=380:-2,pad=iw+8:ih+8:4:4:0x0f172a,setsar=1[cam];"
                f"[base][cam]overlay=W-w-28:44"
            )

        if has_subs:
            filter_complex = f"{core},subtitles='{escaped_sub_path}',format=yuv420p[v]"
        else:
            filter_complex = f"{core},format=yuv420p[v]"
    else:
        filters = [
            "scale=1080:1920:force_original_aspect_ratio=increase",
            "crop=1080:1920",
            "setsar=1",
        ]
        if has_subs:
            filters.append(f"subtitles='{escaped_sub_path}'")
        filters.append("format=yuv420p")
        video_filter = ",".join(filters)

    tmp_p = out_p.with_name(f"{out_p.stem}.tmp{out_p.suffix}")

    cmd = [
        FFMPEG_BIN,
        "-y",
        "-ss", str(start_time),
        "-i", str(source_path),
        "-t", str(max(1.0, end_time - start_time)),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
    ]

    # ── Logo overlay: if a valid logo PNG/WebP is provided, composite it
    # onto the rendered video using a two-pass approach (render first, then
    # overlay) so the logo always sits above subtitles and facecam layers.
    has_logo = bool(logo_path and Path(logo_path).exists())

    if has_logo:
        # Build overlay position expression (1080×1920 canvas, safe margins)
        logo_w = int(1080 * logo_scale)
        pos_map = {
            "bottom_right": ("W-w-36", "H-h-50"),
            "bottom_left":  ("36", "H-h-50"),
            "top_right":    ("W-w-36", "40"),
            "top_left":     ("36", "40"),
        }
        ox, oy = pos_map.get(logo_position, pos_map["bottom_right"])
        alpha = max(0.0, min(1.0, logo_opacity))
        logo_filter = (
            f"[1:v]scale={logo_w}:-1,format=rgba,colorchannelmixer=aa={alpha:.2f}[logo];"
            f"[0:v][logo]overlay={ox}:{oy}:format=auto,format=yuv420p[vout]"
        )

        if filter_complex:
            # Replace [v] output label with intermediate [vbase], then chain logo
            combined = filter_complex.replace("[v]", "[vbase]", 1)
            combined += (
                f";[1:v]scale={logo_w}:-1,format=rgba,colorchannelmixer=aa={alpha:.2f}[logo];"
                f"[vbase][logo]overlay={ox}:{oy}:format=auto,format=yuv420p[vout]"
            )
            cmd[cmd.index("-c:v"):cmd.index("-c:v")] = [
                "-i", str(logo_path),
                "-filter_complex", combined,
                "-map", "[vout]",
                "-map", "0:a?",
            ]
        else:
            # Simple vf: append logo after current filters
            new_vf = video_filter.replace(",format=yuv420p", "")
            combined_fc = (
                f"[0:v]{new_vf}[vbase];"
                f"[1:v]scale={logo_w}:-1,format=rgba,colorchannelmixer=aa={alpha:.2f}[logo];"
                f"[vbase][logo]overlay={ox}:{oy}:format=auto,format=yuv420p[vout]"
            )
            cmd[cmd.index("-c:v"):cmd.index("-c:v")] = [
                "-i", str(logo_path),
                "-filter_complex", combined_fc,
                "-map", "[vout]",
                "-map", "0:a?",
            ]
    else:
        if filter_complex:
            cmd[cmd.index("-c:v"):cmd.index("-c:v")] = ["-filter_complex", filter_complex, "-map", "[v]", "-map", "0:a?"]
        else:
            cmd[cmd.index("-c:v"):cmd.index("-c:v")] = ["-vf", video_filter]

    if audio_normalize:
        cmd.extend(["-af", "loudnorm=I=-14:LRA=11:TP=-1.5"])

    cmd.append(str(tmp_p))

    process = subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    if process.returncode != 0 or not tmp_p.exists() or tmp_p.stat().st_size < 10000:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except Exception:
                pass
        raise RuntimeError(f"FFmpeg render failed with code {process.returncode}: {process.stderr[-500:]}")

    if out_p.exists():
        out_p.unlink()
    tmp_p.replace(out_p)

    return str(out_p)


_HW_ENCODER_CACHE = None


def detect_hw_encoder(force_refresh: bool = False) -> dict:
    """
    Probe available FFmpeg H.264 encoders without assuming CUDA/NVENC.
    On Intel i5-1135G7 / Iris Xe, tests h264_qsv before using it; falls back to libx264.
    """
    global _HW_ENCODER_CACHE
    if _HW_ENCODER_CACHE is not None and not force_refresh:
        return _HW_ENCODER_CACHE

    result = {"encoder": "libx264", "hw": False, "label": "CPU (libx264)"}
    try:
        enc_out = subprocess.check_output(
            [FFMPEG_BIN, "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        if "h264_qsv" in enc_out:
            # Verify h264_qsv actually initializes on this hardware
            probe = subprocess.run(
                [
                    FFMPEG_BIN, "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=black:s=320x240:d=0.2",
                    "-c:v", "h264_qsv", "-f", "null", "-",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if probe.returncode == 0:
                result = {"encoder": "h264_qsv", "hw": True, "label": "Intel QuickSync (h264_qsv)"}
    except Exception:
        pass

    _HW_ENCODER_CACHE = result
    return result


def generate_longform_ass(
    words: List[Dict[str, Any]],
    segments: List[Dict[str, Any]],
    out_ass_path: str,
) -> Path:
    """Generate clean 1920x1080 bottom-centered ASS subtitles mapped to stitched output timeline."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,52,&H00FFFFFF,&H000000FF,&H00000000,&H90000000,-1,0,0,0,100,100,0,0,1,4,2,2,120,120,68,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    out_cursor = 0.0
    for seg in segments:
        s_start = float(seg["start"])
        s_end = float(seg["end"])
        seg_words = [
            w for w in (words or [])
            if float(w.get("end", 0)) >= s_start and float(w.get("start", 0)) <= s_end
        ]
        chunk_size = 6
        for i in range(0, len(seg_words), chunk_size):
            chunk = seg_words[i:i + chunk_size]
            if not chunk:
                continue
            rel_s = max(0.0, float(chunk[0]["start"]) - s_start) + out_cursor
            rel_e = max(rel_s + 0.25, float(chunk[-1]["end"]) - s_start) + out_cursor
            text = " ".join(str(w.get("word", "")).strip() for w in chunk if str(w.get("word", "")).strip())
            if text:
                lines.append(
                    f"Dialogue: 0,{format_ass_time(rel_s)},{format_ass_time(rel_e)},Default,,0,0,0,,{text}\n"
                )
        out_cursor += (s_end - s_start)

    p = Path(out_ass_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(lines), encoding="utf-8")
    return p


def render_long_form_video(
    source_path: str,
    segments: List[Dict[str, Any]],
    out_path: str,
    quality_preset: str = "balanced",
    preserve_resolution: bool = True,
    target_width: int = 1920,
    target_height: int = 1080,
    ass_path: Optional[str] = None,
    logo_path: Optional[str] = None,
    logo_position: str = "top_right",
    logo_opacity: float = 0.85,
    audio_normalize: bool = False,
    remove_dead_air: bool = False,
    intro_path: Optional[str] = None,
    outro_path: Optional[str] = None,
    bgm_path: Optional[str] = None,
    bgm_volume: float = 0.12,
    facecam_crop: Optional[Dict[str, int]] = None,
) -> str:
    """
    Render a horizontal 16:9 full-mission / long-form video.
    Uses fast stream-copy (-c copy) when no visual/audio filters are needed.
    """
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {source_path}")
    if not segments:
        raise ValueError("At least one [start, end] segment is required.")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.mp4")
    temp_files: List[Path] = []

    needs_reencode = any([
        bool(ass_path and Path(ass_path).is_file()),
        bool(logo_path and Path(logo_path).is_file()),
        bool(audio_normalize),
        bool(remove_dead_air),
        bool(bgm_path and Path(bgm_path).is_file()),
        bool(facecam_crop and facecam_crop.get("w", 0) > 0),
        not preserve_resolution,
    ])

    preset_map = {
        "fast": ("ultrafast", "24"),
        "balanced": ("veryfast", "21"),
        "high": ("medium", "18"),
    }
    x264_preset, x264_crf = preset_map.get(quality_preset, preset_map["balanced"])
    hw = detect_hw_encoder()

    try:
        # Step 1: Extract each requested segment cleanly
        # Use frame-accurate re-encode for short/multi-segment cuts so boundaries & concat keyframes are exact;
        # use fast stream-copy for single long (>=30s) segments when no filters are needed.
        seg_files: List[Path] = []
        for idx, seg in enumerate(segments):
            s_start = max(0.0, float(seg["start"]))
            s_dur = max(0.5, float(seg["end"]) - s_start)
            seg_file = out_p.parent / f".tmp_{out_p.stem}_seg{idx}.mp4"
            temp_files.append(seg_file)
            use_stream_copy = (
                not needs_reencode
                and not intro_path
                and not outro_path
                and len(segments) == 1
                and s_dur >= 30.0
            )
            cmd = [
                FFMPEG_BIN, "-y",
                "-ss", f"{s_start:.3f}",
                "-i", str(src),
                "-t", f"{s_dur:.3f}",
            ]
            if use_stream_copy:
                cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero", str(seg_file)]
            else:
                cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(seg_file)]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0 or not seg_file.is_file() or seg_file.stat().st_size < 1024:
                raise RuntimeError(f"Segment {idx} extraction failed: {proc.stderr[-400:]}")
            seg_files.append(seg_file)

        # Optional intro / outro
        concat_inputs: List[Path] = []
        if intro_path and Path(intro_path).is_file():
            concat_inputs.append(Path(intro_path))
        concat_inputs.extend(seg_files)
        if outro_path and Path(outro_path).is_file():
            concat_inputs.append(Path(outro_path))

        # Step 2: Stitch segments
        if len(concat_inputs) == 1:
            stitched = concat_inputs[0]
        else:
            concat_list = out_p.parent / f".tmp_{out_p.stem}_concat.txt"
            temp_files.append(concat_list)
            concat_list.write_text(
                "\n".join(f"file '{str(p.resolve()).replace(chr(39), chr(39)+chr(92)+chr(39)+chr(39))}'" for p in concat_inputs),
                encoding="utf-8",
            )
            stitched = out_p.parent / f".tmp_{out_p.stem}_stitched.mp4"
            temp_files.append(stitched)
            c_proc = subprocess.run(
                [FFMPEG_BIN, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(stitched)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if c_proc.returncode != 0 or not stitched.is_file():
                raise RuntimeError(f"Segment stitching failed: {c_proc.stderr[-400:]}")

        # Fast path: stream-copy directly to final output
        if not needs_reencode:
            fast_proc = subprocess.run(
                [FFMPEG_BIN, "-y", "-i", str(stitched), "-c", "copy", "-movflags", "+faststart", str(tmp_p)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            if fast_proc.returncode != 0 or not tmp_p.is_file() or tmp_p.stat().st_size < 10_000:
                raise RuntimeError(f"Stream-copy finalize failed: {fast_proc.stderr[-400:]}")
        else:
            # Re-encode path with optional 16:9 filters
            v_filters: List[str] = []
            if not preserve_resolution:
                v_filters.append(
                    f"scale={target_width}:{target_height}:force_original_aspect_ratio=decrease,"
                    f"pad={target_width}:{target_height}:(ow-iw)/2:(oh-ih)/2:black"
                )
            if ass_path and Path(ass_path).is_file():
                esc_ass = escape_ffmpeg_filter_path(ass_path)
                v_filters.append(f"ass='{esc_ass}'")

            cmd = [FFMPEG_BIN, "-y", "-i", str(stitched)]
            extra_inputs = 0
            fc_parts: List[str] = []
            v_label = "0:v"
            if v_filters:
                fc_parts.append(f"[{v_label}]{','.join(v_filters)}[vbase]")
                v_label = "vbase"

            if logo_path and Path(logo_path).is_file():
                extra_inputs += 1
                logo_idx = extra_inputs
                cmd += ["-i", str(logo_path)]
                pos_map = {
                    "bottom_right": ("W-w-36", "H-h-36"),
                    "bottom_left": ("36", "H-h-36"),
                    "top_right": ("W-w-36", "36"),
                    "top_left": ("36", "36"),
                }
                ox, oy = pos_map.get(logo_position, pos_map["top_right"])
                alpha = max(0.0, min(1.0, float(logo_opacity)))
                fc_parts.append(
                    f"[{logo_idx}:v]scale=180:-1,format=rgba,colorchannelmixer=aa={alpha:.2f}[logo];"
                    f"[{v_label}][logo]overlay={ox}:{oy}:format=auto[vlogo]"
                )
                v_label = "vlogo"

            a_label = "0:a?"
            if bgm_path and Path(bgm_path).is_file():
                extra_inputs += 1
                bgm_idx = extra_inputs
                cmd += ["-stream_loop", "-1", "-i", str(bgm_path)]
                vol = max(0.02, min(0.5, float(bgm_volume)))
                fc_parts.append(
                    f"[{bgm_idx}:a]volume={vol:.2f}[bgm];"
                    f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[amix]"
                )
                a_label = "amix"

            a_filters: List[str] = []
            if remove_dead_air:
                a_filters.append("silenceremove=stop_periods=-1:stop_duration=2.0:stop_threshold=-42dB")
            if audio_normalize:
                a_filters.append("loudnorm=I=-14:LRA=11:TP=-1.5")

            if fc_parts:
                if v_label != "0:v":
                    fc_parts.append(f"[{v_label}]format=yuv420p[vout]")
                    v_map = "[vout]"
                else:
                    v_map = "0:v"
                cmd += ["-filter_complex", ";".join(fc_parts), "-map", v_map]
                cmd += ["-map", f"[{a_label}]" if a_label == "amix" else "0:a?"]
            else:
                cmd += ["-map", "0:v", "-map", "0:a?"]

            if a_filters:
                cmd += ["-af", ",".join(a_filters)]

            if hw["encoder"] == "h264_qsv" and quality_preset == "fast":
                cmd += ["-c:v", "h264_qsv", "-global_quality", "23"]
            else:
                cmd += ["-c:v", "libx264", "-preset", x264_preset, "-crf", x264_crf, "-pix_fmt", "yuv420p"]

            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(tmp_p)]

            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0 or not tmp_p.is_file() or tmp_p.stat().st_size < 10_000:
                raise RuntimeError(f"Long-form FFmpeg render failed ({proc.returncode}): {proc.stderr[-500:]}")

        if out_p.exists():
            out_p.unlink()
        tmp_p.replace(out_p)
        return str(out_p)
    finally:
        for tf in temp_files:
            if tf.exists():
                try:
                    tf.unlink()
                except Exception:
                    pass
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except Exception:
                pass
