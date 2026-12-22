import bisect
import re
from typing import List, Dict, Any, Optional, Tuple

NARRATOR_TRANSITION_RE = re.compile(
    r"^(this player|another player|next up|meanwhile|in this clip|speaking of|moving on|"
    r"performing certain|there's so much|gta 6 is so|gta vi is so)\b",
    re.IGNORECASE,
)


def _is_narrator_transition(text: str) -> bool:
    return bool(NARRATOR_TRANSITION_RE.search((text or "").strip()))


def _detect_scene_breaks(
    segs: List[Dict[str, Any]],
    motion_events: Optional[List[Dict[str, Any]]] = None,
) -> List[float]:
    """
    Detect likely scene/topic transitions (compilation segment boundaries,
    long speech pauses paired with visual cuts, or narrator reset phrases)
    without splitting ordinary connected camera cuts.
    """
    breaks: List[float] = []
    if not segs:
        return breaks
    m_list = motion_events or []
    for i, s in enumerate(segs):
        s_start = float(s.get("start", 0.0))
        txt = (s.get("text") or "").strip()
        if i > 0:
            prev_end = float(segs[i - 1].get("end", s_start))
            gap = s_start - prev_end
            if gap >= 6.5:
                breaks.append(round((prev_end + s_start) / 2.0, 2))
                continue
            if gap >= 4.5:
                has_cut = any(
                    float(m.get("motion_score", 0.0)) >= 90.0
                    and float(m.get("end", 0.0)) >= prev_end - 1.5
                    and float(m.get("start", 0.0)) <= s_start + 1.5
                    for m in m_list
                )
                if has_cut:
                    breaks.append(round((prev_end + s_start) / 2.0, 2))
                    continue
        if i > 0 and _is_narrator_transition(txt):
            breaks.append(round(max(0.0, s_start - 0.08), 2))
    return sorted(set(breaks))

from .audio_detector import analyze_audio_spikes
from .visual_detector import analyze_visual_motion
from .speech_detector import analyze_speech_dialogue, is_weak_opening, is_clean_ending
from ..config import MIN_CLIP_SECONDS, MAX_CLIP_SECONDS, MAX_CLIPS_PER_SOURCE
from ..intelligence import compute_hook_score, compute_payoff_score, jaccard_word_similarity
from ..learning import get_learning_stats


def _find_segment_index(segs: List[Dict[str, Any]], t: float) -> int:
    starts = [float(s.get("start", 0.0)) for s in segs]
    idx = bisect.bisect_left(starts, t)
    if idx >= len(segs):
        return max(0, len(segs) - 1)
    if idx > 0 and abs(float(segs[idx - 1].get("start", 0.0)) - t) < abs(starts[idx] - t):
        return idx - 1
    return idx


def _snap_window_to_speech(
    peak_start: float,
    peak_end: float,
    segs: List[Dict[str, Any]],
    total_duration: float,
    min_len: float,
    max_len: float,
    scene_breaks: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """
    Expand and snap a highlight peak onto clean Whisper sentence and pause
    boundaries like a human short-form editor:
      - Start on a complete thought (after a natural pause or sentence end),
        never mid-word or on a dangling conjunction if avoidable.
      - End after the reaction/payoff completes on punctuation or a pause.
    """
    if not segs:
        start_t = max(0.0, peak_start - 10.0)
        end_t = min(total_duration, max(start_t + min_len, peak_end + 12.0))
        if end_t - start_t > max_len:
            end_t = start_t + max_len
        return round(start_t, 2), round(end_t, 2)

    ideal_pre = 18.0
    ideal_post = 28.0
    target_start = max(0.0, peak_start - ideal_pre)
    target_end = min(total_duration, peak_end + ideal_post)

    # Search segments near target_start .. peak_start for a contextual opening.
    start_idx = _find_segment_index(segs, max(0.0, peak_start - min(35.0, max_len * 0.45)))
    peak_idx = _find_segment_index(segs, peak_start)
    best_start_idx = start_idx
    best_open_rank = -1e9

    search_lo = max(0, start_idx - 2)
    search_hi = min(len(segs) - 1, max(start_idx + 2, peak_idx))
    sb_list = scene_breaks or []

    for i in range(search_lo, search_hi + 1):
        seg = segs[i]
        s_t = float(seg.get("start", 0.0))
        if peak_start - s_t > min(40.0, max_len * 0.50):
            continue
        if peak_start - s_t < 3.0 and i > search_lo:
            continue
        # Do not cross backward over a scene break into an unrelated prior scene.
        if any(s_t + 0.25 < b < peak_start - 0.25 for b in sb_list):
            continue

        txt = (seg.get("text") or "").strip()
        prev_txt = (segs[i - 1].get("text") or "").strip() if i > 0 else "."
        gap = (s_t - float(segs[i - 1].get("end", s_t))) if i > 0 else 1.0

        rank = 0.0
        if is_clean_ending(prev_txt):
            rank += 38.0
        if gap >= 0.40:
            rank += 25.0
        elif gap >= 0.20:
            rank += 10.0
        if is_weak_opening(txt):
            rank -= 35.0
        rank += (compute_hook_score(txt, txt) - 40.0) * 0.6
        # Gentle preference for ~12-24s setup before the climax without forcing fixed length.
        pre_dur = peak_start - s_t
        if pre_dur < 6.0:
            rank -= (6.0 - pre_dur) * 2.5

        if rank > best_open_rank:
            best_open_rank = rank
            best_start_idx = i

    chosen_seg = segs[best_start_idx]
    first_word_t = float(chosen_seg["words"][0]["start"]) if chosen_seg.get("words") else float(chosen_seg.get("start", 0.0))
    # Leave ~0.20s breath room before the first word without grabbing trailing words.
    prev_end = float(segs[best_start_idx - 1].get("end", 0.0)) if best_start_idx > 0 else 0.0
    start_t = max(prev_end + 0.05 if best_start_idx > 0 else 0.0, first_word_t - 0.20)
    start_t = max(0.0, start_t)

    # Search forward from peak_end toward up to +55s (within max_len) for a natural payoff closing.
    end_idx = _find_segment_index(segs, min(total_duration, peak_end + min(55.0, max_len * 0.60)))
    peak_end_idx = _find_segment_index(segs, peak_end)
    best_end_idx = max(best_start_idx, peak_end_idx)
    best_close_rank = -1e9

    fwd_lo = max(best_start_idx, peak_end_idx)
    fwd_hi = min(len(segs) - 1, end_idx + 2)

    for j in range(fwd_lo, fwd_hi + 1):
        seg = segs[j]
        e_t = float(seg.get("end", 0.0))
        dur = e_t - start_t
        if dur < min_len:
            continue
        if dur > max_len:
            break

        # Stop extending if we cross a scene break or a dead-air gap (> 3.0s) after peak_end.
        if j > peak_end_idx:
            seg_s = float(seg.get("start", e_t))
            prev_e = float(segs[j - 1].get("end", e_t))
            if seg_s - prev_e > 3.0:
                break
            if any(peak_end + 0.25 < b <= seg_s + 0.15 for b in sb_list):
                break

        txt = (seg.get("text") or "").strip()
        next_gap = (float(segs[j + 1].get("start", e_t)) - e_t) if j + 1 < len(segs) else 1.0

        rank = 0.0
        if is_clean_ending(txt):
            rank += 42.0
        if txt.endswith(("!", "?")):
            rank += 12.0
        if next_gap >= 0.45:
            rank += 25.0
        elif next_gap >= 0.20:
            rank += 10.0
        if txt.endswith((",", "-", "...")):
            rank -= 28.0
        # Prefer the shortest complete story after payoff without artificially stretching,
        # with a gentle sweet-spot bonus for tight 20-48s Shorts when complete.
        if 20.0 <= dur <= 48.0 and is_clean_ending(txt):
            rank += 8.0
        post_dur = e_t - peak_end
        if post_dur > 14.0:
            rank -= (post_dur - 14.0) * 1.1

        if rank > best_close_rank:
            best_close_rank = rank
            best_end_idx = j

    end_seg = segs[best_end_idx]
    last_word_t = float(end_seg["words"][-1]["end"]) if end_seg.get("words") else float(end_seg.get("end", start_t + min_len))
    next_start = float(segs[best_end_idx + 1].get("start", total_duration)) if best_end_idx + 1 < len(segs) else total_duration
    end_t = min(total_duration, next_start - 0.04, last_word_t + 0.35)

    # Enforce hard duration bounds.
    if end_t - start_t < min_len:
        end_t = min(total_duration, start_t + min_len)
    if end_t - start_t > max_len:
        end_t = start_t + max_len

    return round(start_t, 2), round(end_t, 2)


def snap_bounds_to_speech(
    start_t: float,
    end_t: float,
    segs: List[Dict[str, Any]],
    total_duration: float,
    min_len: float = 12.0,
    max_len: float = 58.0,
) -> Tuple[float, float]:
    """
    Snap arbitrary [start_t, end_t] (such as LLM-adjusted bounds) onto clean
    Whisper word/segment boundaries without cutting mid-word, and clamp to video duration.
    """
    start_t = max(0.0, float(start_t))
    end_t = float(end_t)
    if total_duration > 0:
        end_t = min(total_duration, end_t)

    if segs:
        s_idx = _find_segment_index(segs, start_t)
        s_seg = segs[s_idx]
        s_words = s_seg.get("words") or []
        if s_words:
            # Snap to closest word start inside this segment so we don't slice mid-word
            closest_w = min(s_words, key=lambda w: abs(float(w.get("start", start_t)) - start_t))
            w_start = float(closest_w.get("start", start_t))
            if abs(w_start - start_t) <= 2.5:
                start_t = max(0.0, w_start - 0.12)
        else:
            seg_s = float(s_seg.get("start", start_t))
            if abs(seg_s - start_t) <= 2.0:
                start_t = max(0.0, seg_s - 0.12)

        e_idx = _find_segment_index(segs, end_t)
        # Prefer ending on a segment with clean terminal punctuation (., !, ?) within +-3s
        # rather than cutting mid-sentence (e.g. "we're taking our...").
        chosen_e_idx = e_idx
        for cand_idx in (e_idx, e_idx - 1, e_idx + 1, e_idx - 2):
            if 0 <= cand_idx < len(segs):
                c_end = float(segs[cand_idx].get("end", end_t))
                c_txt = (segs[cand_idx].get("text") or "").strip()
                if abs(c_end - end_t) <= 3.5 and is_clean_ending(c_txt) and not c_txt.endswith("..."):
                    chosen_e_idx = cand_idx
                    break
        e_seg = segs[chosen_e_idx]
        e_words = e_seg.get("words") or []
        if e_words:
            last_w_end = float(e_words[-1].get("end", end_t))
            if chosen_e_idx != e_idx or abs(last_w_end - end_t) <= 3.5:
                end_t = last_w_end + 0.25
            else:
                closest_w = min(e_words, key=lambda w: abs(float(w.get("end", end_t)) - end_t))
                w_end = float(closest_w.get("end", end_t))
                if abs(w_end - end_t) <= 2.5:
                    end_t = w_end + 0.22
        else:
            seg_e = float(e_seg.get("end", end_t))
            if chosen_e_idx != e_idx or abs(seg_e - end_t) <= 2.5:
                end_t = seg_e + 0.22

    if total_duration > 0:
        end_t = min(total_duration, end_t)
    if end_t - start_t < min_len:
        end_t = min(total_duration, start_t + min_len) if total_duration > 0 else (start_t + min_len)
    if end_t - start_t > max_len:
        end_t = start_t + max_len
    return round(start_t, 2), round(end_t, 2)


def _cluster_anchors(
    audio_spikes: List[Dict[str, Any]],
    motion_events: List[Dict[str, Any]],
    speech_events: List[Dict[str, Any]],
    segs: List[Dict[str, Any]],
    total_duration: float
) -> List[Tuple[float, float, float]]:
    """
    Combine multimodal hotspots into weighted (peak_start, peak_end, strength)
    clusters instead of blindly spawning a 42s window around every single blip.
    """
    raw_points: List[Tuple[float, float, float]] = []

    for a in audio_spikes:
        raw_points.append((float(a["start"]), float(a["end"]), float(a.get("energy_ratio", 1.5)) * 18.0))
    for m in motion_events:
        raw_points.append((float(m["start"]), float(m["end"]), float(m.get("motion_score", 40.0)) * 0.55))
    for sp in speech_events:
        raw_points.append((float(sp["start"]), float(sp["end"]), float(sp.get("reaction_intensity", 40.0)) * 0.65))

    # Fallback evenly spaced chapter anchors if source is very calm/ambient.
    if not raw_points and segs:
        step = max(1, len(segs) // 20)
        for s in segs[::step]:
            raw_points.append((float(s["start"]), float(s["end"]), 20.0))
    elif not raw_points and total_duration > 0:
        t = 10.0
        while t < total_duration - 10.0:
            raw_points.append((t, t + 5.0, 15.0))
            t += max(30.0, total_duration / 12.0)

    raw_points.sort(key=lambda x: x[0])
    if not raw_points:
        return []

    clusters: List[Tuple[float, float, float]] = []
    c_start, c_end, c_weight = raw_points[0]

    for p_start, p_end, p_weight in raw_points[1:]:
        # Merge signals occurring within 8s into the same narrative beat.
        if p_start - c_end <= 8.0 and (p_end - c_start) <= 22.0:
            c_end = max(c_end, p_end)
            c_weight += p_weight
        else:
            clusters.append((c_start, c_end, c_weight))
            c_start, c_end, c_weight = p_start, p_end, p_weight

    clusters.append((c_start, c_end, c_weight))
    return clusters


def generate_multisignal_candidates(
    video_path: str,
    segs: List[Dict[str, Any]],
    total_duration: float,
    max_candidates: Optional[int] = None,
    channel_slug: str = "vexryn_gta6"
) -> List[Dict[str, Any]]:
    """
    ClipForge Pro Multi-Signal Fusion Engine:
      1. Streaming local-baseline audio spike detection
      2. Full-timeline single-pass FFmpeg visual action & cut detection
      3. Faster-Whisper speech reaction & hook detection
      4. Speech-boundary-snapped setup/climax/payoff extraction
      5. Score-first Non-Maximum Suppression (NMS) + adaptive feedback bias
    """
    if total_duration <= 0:
        return []

    min_len = max(8.0, float(MIN_CLIP_SECONDS))
    max_len = max(min_len + 5.0, float(MAX_CLIP_SECONDS))

    audio_spikes = analyze_audio_spikes(video_path)
    motion_events = analyze_visual_motion(video_path)
    speech_events = analyze_speech_dialogue(segs)

    print(
        f"[Fusion] Detected {len(audio_spikes)} audio bursts, "
        f"{len(motion_events)} visual action events, {len(speech_events)} speech reactions."
    )

    scene_breaks = _detect_scene_breaks(segs, motion_events)
    clusters = _cluster_anchors(audio_spikes, motion_events, speech_events, segs, total_duration)
    if not clusters:
        return []

    try:
        action_bias = float(get_learning_stats(channel_slug).get("learned_action_bias", 1.0))
    except Exception:
        action_bias = 1.0

    # Cap pre-snapping clusters on huge multi-hour VODs by cluster strength.
    if len(clusters) > 90:
        clusters.sort(key=lambda x: x[2], reverse=True)
        clusters = sorted(clusters[:90], key=lambda x: x[0])

    raw_candidates: List[Dict[str, Any]] = []
    seen_windows = set()

    for idx, (pk_start, pk_end, _) in enumerate(clusters, 1):
        w_start, w_end = _snap_window_to_speech(pk_start, pk_end, segs, total_duration, min_len, max_len, scene_breaks=scene_breaks)
        dur = round(w_end - w_start, 2)
        if dur < min_len:
            continue

        key = (round(w_start, 1), round(w_end, 1))
        if key in seen_windows:
            continue
        seen_windows.add(key)

        # Overlap helpers
        audio_hits = [a for a in audio_spikes if a["end"] >= w_start and a["start"] <= w_end]
        motion_hits = [m for m in motion_events if m["end"] >= w_start and m["start"] <= w_end]
        speech_hits = [sp for sp in speech_events if sp["end"] >= w_start and sp["start"] <= w_end]

        peak_audio_ratio = max((float(a.get("energy_ratio", 1.0)) for a in audio_hits), default=1.0)
        audio_score = min(
            100.0,
            25.0 + (peak_audio_ratio - 1.0) * 24.0 + min(25.0, len(audio_hits) * 8.0)
        ) if audio_hits else 25.0

        peak_motion = max((float(m.get("motion_score", 0.0)) for m in motion_hits), default=0.0)
        visual_score = min(
            100.0,
            20.0 + peak_motion * 0.65 + min(20.0, len(motion_hits) * 7.0)
        ) if motion_hits else 25.0

        peak_speech = max((float(sp.get("reaction_intensity", 0.0)) for sp in speech_hits), default=0.0)
        speech_score = min(
            100.0,
            25.0 + peak_speech * 0.45 + min(30.0, len(speech_hits) * 9.0)
        ) if speech_hits else 30.0

        window_segs = [
            s for s in segs
            if float(s.get("end", 0.0)) >= w_start and float(s.get("start", 0.0)) <= w_end
        ]
        transcript_str = " ".join((s.get("text") or "").strip() for s in window_segs).strip()
        opening_txt = " ".join((s.get("text") or "").strip() for s in window_segs[:2]).strip()
        closing_txt = " ".join((s.get("text") or "").strip() for s in window_segs[-2:]).strip()

        hook_s = compute_hook_score(opening_txt, opening_txt) if opening_txt else 35.0
        payoff_s = compute_payoff_score(closing_txt) if closing_txt else 45.0

        # Narrative arc score combines multimodal alignment + hook + payoff completeness.
        multimodal_hits = int(bool(audio_hits)) + int(bool(motion_hits)) + int(bool(speech_hits))
        arc_score = min(
            100.0,
            25.0 + multimodal_hits * 15.0 + (hook_s * 0.15) + (payoff_s * 0.20)
        )

        # Do not let pure loudness/gunfire without context or dialogue dominate.
        word_count = len(transcript_str.split()) if transcript_str else 0
        effective_audio = audio_score
        if word_count < 6 and speech_score <= 35.0:
            effective_audio = min(audio_score, 52.0)

        # Synergy bonus when audio reaction + high motion + speech collide together.
        synergy = 8.0 if multimodal_hits == 3 else (3.0 if multimodal_hits == 2 else 0.0)
        silence_penalty = 14.0 if (dur >= 18.0 and word_count < 5 and peak_motion < 45.0) else 0.0

        base_quality = (
            (visual_score * 0.26 * action_bias) +
            (effective_audio * 0.24) +
            (speech_score * 0.22) +
            (arc_score * 0.28) +
            synergy -
            silence_penalty
        )
        base_quality = min(100.0, max(0.0, base_quality))

        if transcript_str:
            words = transcript_str.split()[:8]
            suggested_title = " ".join(words).strip(" ,.!?") + "..."
        else:
            suggested_title = f"High Action Moment #{idx}"

        pre_segs = [
            s for s in segs
            if float(s.get("end", 0.0)) >= max(0.0, w_start - 18.0) and float(s.get("end", 0.0)) <= w_start + 0.1
        ]
        post_segs = [
            s for s in segs
            if float(s.get("start", 0.0)) >= w_end - 0.1 and float(s.get("start", 0.0)) <= w_end + 18.0
        ]
        pre_context = " ".join((s.get("text") or "").strip() for s in pre_segs).strip()
        post_context = " ".join((s.get("text") or "").strip() for s in post_segs).strip()

        internal_breaks = [b for b in scene_breaks if w_start + 1.5 < b < w_end - 1.5]
        raw_candidates.append({
            "id": idx,
            "start": w_start,
            "end": w_end,
            "duration": dur,
            "title": suggested_title,
            "transcript": transcript_str,
            "pre_context": pre_context,
            "post_context": post_context,
            "scene_breaks": scene_breaks,
            "scene_breaks_inside": len(internal_breaks),
            "signals": {
                "audio": round(audio_score, 1),
                "visual": round(visual_score, 1),
                "speech": round(speech_score, 1),
                "arc": round(arc_score, 1),
                "hook": round(hook_s, 1),
                "payoff": round(payoff_s, 1),
            },
            "initial_score": round(base_quality, 1),
            "evidence": {
                "audio_spikes_count": len(audio_hits),
                "high_motion_events": len(motion_hits),
                "speech_reactions": len(speech_hits),
                "multimodal_alignment": multimodal_hits,
                "action_bias": action_bias,
            }
        })

    # Score-first Non-Maximum Suppression so peak highlights suppress weaker overlaps.
    raw_candidates.sort(key=lambda x: x["initial_score"], reverse=True)
    selected: List[Dict[str, Any]] = []

    for cand in raw_candidates:
        a, b = cand["start"], cand["end"]
        is_dup = False
        for chosen in selected:
            ca, cb = chosen["start"], chosen["end"]
            inter = max(0.0, min(b, cb) - max(a, ca))
            if inter > 0.25 * min(b - a, cb - ca):
                is_dup = True
                break
            if cand["transcript"] and chosen["transcript"]:
                if jaccard_word_similarity(cand["transcript"], chosen["transcript"]) > 0.55:
                    is_dup = True
                    break
        if not is_dup:
            selected.append(cand)

    # Keep a curated candidate pool for the AI Tournament (avoids 1,500 LLM calls on VODs).
    pool_limit = max_candidates if max_candidates is not None else max(18, MAX_CLIPS_PER_SOURCE * 3)
    return selected[:pool_limit]
