import re
from typing import List, Dict, Any, Tuple
from .config import MIN_CLIP_SECONDS, MAX_CLIP_SECONDS

# Hook trigger phrases & curiosity patterns
HOOK_TRIGGERS = [
    r"\b(wait until|you won't believe|did you know|the reason why|here's what|what actually happened)\b",
    r"\b(secret|never|always|mistake|shocking|insane|impossible|unbelievable|crazy)\b",
    r"\b(why|how|what if|the truth|the problem|nobody noticed|everyone missed)\b",
    r"\b(holy|oh my god|no way|bro|look at this|check this out|watch this)\b",
]

# Payoff and punchline patterns
PAYOFF_TRIGGERS = [
    r"\b(and that is why|that's how|in the end|finally|turns out|boom|solved)\b",
    r"\b(i didn't expect|never again|worst mistake|best moment)\b",
    r"[\?!]$"
]

# Weak opening indicators (severed thoughts, dangling conjunctions, dangling pronouns)
WEAK_OPENERS = [
    r"^(and\b|but\b|or\b|so\b|because\b|then\b)",
    r"^(he\b|she\b|it\b|they\b|him\b|her\b|them\b|this\b|that\b|these\b|those\b)"
]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def compute_hook_score(first_few_words: str, opening_text: str) -> float:
    """Evaluate hook strength based on curiosity gap, urgency, and opening punch."""
    score = 40.0  # baseline
    lower_open = opening_text.lower()

    for pattern in HOOK_TRIGGERS:
        if re.search(pattern, lower_open):
            score += 15.0

    # Question marks in opening indicate intrigue
    if "?" in opening_text[:80]:
        score += 15.0

    # Check for weak openers
    for weak in WEAK_OPENERS:
        if re.search(weak, lower_open):
            score -= 20.0
            break

    # Pacing: reward high speech energy in the first 10 words
    words = lower_open.split()
    if 5 <= len(words) <= 15:
        score += 10.0

    return max(0.0, min(100.0, score))


def compute_payoff_score(closing_text: str) -> float:
    """Evaluate whether the candidate ends on a satisfying conclusion or punchline."""
    score = 45.0
    lower_close = closing_text.lower()

    for pattern in PAYOFF_TRIGGERS:
        if re.search(pattern, lower_close):
            score += 20.0

    if closing_text.rstrip().endswith((".", "!", "?")):
        score += 15.0
    elif closing_text.rstrip().endswith((",", "-", "…")):
        score -= 25.0  # cut off mid-thought

    return max(0.0, min(100.0, score))


def compute_pacing_and_length_score(duration: float, word_count: int) -> float:
    """Score pacing without forcing every clip into a fixed duration."""
    if duration <= 0:
        return 0.0

    words_per_sec = word_count / duration

    # Prefer compact clips, but accept complete 8-180 second stories.
    if 20.0 <= duration <= 60.0:
        dur_score = 100.0
    elif 8.0 <= duration < 20.0 or 60.0 < duration <= 120.0:
        dur_score = 75.0
    else:
        dur_score = 60.0

    # Words per second score: 2.2 - 3.8 is engaging, < 1.5 is sluggish, > 4.5 is rushed
    if 2.2 <= words_per_sec <= 3.8:
        pacing_score = 100.0
    elif 1.5 <= words_per_sec < 2.2:
        pacing_score = 70.0
    else:
        pacing_score = 50.0

    return (dur_score * 0.6) + (pacing_score * 0.4)


def jaccard_word_similarity(text_a: str, text_b: str) -> float:
    """Calculate overlap between two candidate transcripts."""
    words_a = set(clean_text(text_a).lower().split())
    words_b = set(clean_text(text_b).lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a.intersection(words_b)
    union = words_a.union(words_b)
    return len(intersection) / len(union)


def find_candidate_clips(
    segs: List[Dict[str, Any]],
    total_duration: float,
    max_candidates: int = None,
    channel_slug: str = "vexryn_gta6"
) -> List[Dict[str, Any]]:
    """
    Analyzes faster-whisper transcript segments to discover top candidate clips.
    Ranks by combined hook score, pacing, story completeness, and payoff.
    """
    if not segs or total_duration <= 0:
        return []

    min_len = max(1.0, MIN_CLIP_SECONDS)
    max_len = MAX_CLIP_SECONDS
    preferred_len = 40.0

    candidates = []

    for i, start_seg in enumerate(segs):
        start = max(0.0, float(start_seg["start"]) - 0.35)

        # Build forward window up to max_len
        current_text = []
        current_words_count = 0
        last_seg_idx = i

        for j in range(i, len(segs)):
            seg = segs[j]
            seg_end = float(seg["end"])

            if seg_end <= start:
                continue

            current_text.append(seg["text"])
            current_words_count += len(seg.get("words", []) or seg["text"].split())
            dur = seg_end - start

            if dur < min_len:
                continue

            if dur > max_len:
                break

            last_seg_idx = j
            end = seg_end + 0.5  # brief breath room

            full_clip_text = clean_text(" ".join(current_text))
            opening_text = clean_text(" ".join(current_text[:2]))
            closing_text = clean_text(" ".join(current_text[-2:]))

            # Do not begin on a dangling sentence when a stronger opening is
            # available in the first few transcript segments.
            best_opening = start
            best_opening_score = compute_hook_score(start_seg["text"], opening_text)
            for k in range(i, min(i + 4, len(segs))):
                candidate_open = clean_text(segs[k].get("text", ""))
                candidate_score = compute_hook_score(candidate_open, candidate_open)
                if candidate_score > best_opening_score and float(segs[k]["start"]) < end - 4:
                    best_opening = max(0.0, float(segs[k]["start"]) - 0.15)
                    best_opening_score = candidate_score

            # Compute individual dimension scores
            hook_s = max(best_opening_score, compute_hook_score(start_seg["text"], opening_text))
            payoff_s = compute_payoff_score(closing_text)
            pacing_s = compute_pacing_and_length_score(dur, current_words_count)

            # Overall quality score (0 - 100)
            overall_quality = (hook_s * 0.35) + (payoff_s * 0.30) + (pacing_s * 0.35)

            # Generate reasoning explanation
            reasons = []
            if hook_s >= 65:
                reasons.append("Strong curiosity hook")
            elif hook_s <= 35:
                reasons.append("Weak/abrupt opening")

            if payoff_s >= 65:
                reasons.append("Clean resolution")
            elif payoff_s <= 30:
                reasons.append("Cut off mid-sentence")

            if 30 <= dur <= 50:
                reasons.append("Optimal Shorts duration")

            reason_str = "; ".join(reasons) if reasons else "Balanced segment flow"

            # Auto title summary
            first_words = full_clip_text.split()[:8]
            suggested_title = " ".join(first_words).strip(" ,.!?")
            if len(suggested_title) > 50:
                suggested_title = suggested_title[:50].rsplit(" ", 1)[0]
            suggested_title += "..."

            candidates.append({
                "start": round(best_opening, 2),
                "end": round(end, 2),
                "duration": round(dur, 2),
                "title": suggested_title,
                "transcript": full_clip_text,
                "hook_score": round(hook_s, 1),
                "standalone_score": round(payoff_s, 1),
                "quality_score": round(overall_quality, 1),
                "reasoning": reason_str,
                "word_count": current_words_count,
                "channel_slug": channel_slug
            })

    # Sort descending by quality score
    candidates.sort(key=lambda x: x["quality_score"], reverse=True)

    # Deduplicate candidate windows (prevent severe temporal overlap and text duplication)
    selected: List[Dict[str, Any]] = []

    for cand in candidates:
        a = cand["start"]
        b = cand["end"]

        # Check temporal overlap > 30% with any already selected candidate
        is_overlapping = False
        for chosen in selected:
            c_a = chosen["start"]
            c_b = chosen["end"]
            overlap_start = max(a, c_a)
            overlap_end = min(b, c_b)
            overlap_duration = max(0.0, overlap_end - overlap_start)

            if overlap_duration > 0.3 * min(cand["duration"], chosen["duration"]):
                is_overlapping = True
                break

            # Also check textual similarity
            if jaccard_word_similarity(cand["transcript"], chosen["transcript"]) > 0.50:
                is_overlapping = True
                break

        if not is_overlapping:
            selected.append(cand)

        if max_candidates is not None and len(selected) >= max_candidates:
            break

    return selected
