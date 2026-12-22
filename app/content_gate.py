"""Automatic Content Quality Gate for ClipForgeV2.

Validates and repairs clip boundaries using speech timing, pauses, and
linguistic completeness (without relying solely on Whisper punctuation).
Rejects clips that remain incomplete, lack context, or have no payoff.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from .config import MIN_CLIP_SECONDS, MAX_CLIP_SECONDS

DANGLING_END_WORDS = {
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "his", "her", "its", "our", "their",
    "and", "but", "or", "so", "because", "if", "when", "while", "then",
    "with", "for", "to", "in", "on", "at", "of", "from", "by", "about", "into",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "can", "could", "will", "would",
    "gonna", "wanna", "trying", "going", "getting", "taking", "looking",
    "yellow", "red", "blue", "green", "black", "white", "big", "small", "rare", "new", "old",
    "like", "just", "very", "really", "actually", "literally", "probably",
}

WEAK_OPEN_RE = re.compile(
    r"^(and|but|or|so|because|then|also|though|which|who|that)\b",
    re.IGNORECASE,
)

AI_CRITICAL_END_RE = re.compile(
    r"\b(ending is abrupt|ending is incomplete|ends abruptly|abrupt and incomplete|"
    r"cut off before|cuts off before|ends mid-sentence|unfinished|no ending|"
    r"making it incomplete|lacks a clear beginning and ending)\b",
    re.IGNORECASE,
)
AI_CRITICAL_PAYOFF_RE = re.compile(
    r"\b(no payoff|no clear payoff|mostly filler|mostly driving|unrelated scenes|multiple unrelated)\b",
    re.IGNORECASE,
)
AI_CRITICAL_CONTEXT_RE = re.compile(
    r"\b(starts mid-conversation|no clear beginning|missing context)\b",
    re.IGNORECASE,
)


def _extract_ai_critical_flaws(explanation: str) -> Dict[str, List[str]]:
    exp = (explanation or "").strip()
    flaws: Dict[str, List[str]] = {"ending": [], "payoff": [], "context": []}
    if not exp:
        return flaws
    for m in AI_CRITICAL_END_RE.finditer(exp):
        flaws["ending"].append(m.group(0))
    for m in AI_CRITICAL_PAYOFF_RE.finditer(exp):
        flaws["payoff"].append(m.group(0))
    for m in AI_CRITICAL_CONTEXT_RE.finditer(exp):
        flaws["context"].append(m.group(0))
    return flaws


def _last_word(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9']+", text or "")
    return tokens[-1].lower() if tokens else ""


def _is_incomplete_ending(
    text: str,
    end_t: float,
    segs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[bool, str]:
    t = (text or "").strip()
    if not t:
        return True, "Empty transcript at clip ending."
    if t.endswith(("...", ",", "-", ";", ":")):
        return True, f"Clip ends on trailing punctuation ('{t[-12:]}')."

    lw = _last_word(t)
    if lw in DANGLING_END_WORDS:
        return True, f"Clip ends mid-phrase on dangling word '{lw}'."

    if segs:
        # Check if the very next segment continues immediately (< 0.45s gap) without terminal punctuation
        has_terminal_punct = t.endswith((".", "!", "?"))
        for s in segs:
            s_start = float(s.get("start", 0.0))
            if s_start >= end_t - 0.15:
                gap = s_start - end_t
                next_txt = (s.get("text") or "").strip()
                if not has_terminal_punct and gap < 0.45 and next_txt and next_txt[0].islower():
                    return True, f"Dialogue continues immediately ({gap:.2f}s gap) into '{next_txt[:30]}'."
                break

    return False, ""


def _is_incomplete_opening(text: str) -> Tuple[bool, str]:
    t = (text or "").strip()
    if not t:
        return True, "Empty opening transcript."
    if WEAK_OPEN_RE.match(t):
        return True, f"Opening starts mid-thought ('{t[:32]}')."
    return False, ""


def _clip_text(segs: List[Dict[str, Any]], start_t: float, end_t: float) -> str:
    return " ".join(
        (s.get("text") or "").strip()
        for s in segs
        if float(s.get("end", 0.0)) >= start_t and float(s.get("start", 0.0)) <= end_t
    ).strip()


def evaluate_and_repair_content(
    start_t: float,
    end_t: float,
    segs: List[Dict[str, Any]],
    total_duration: float,
    tournament_data: Optional[Dict[str, Any]] = None,
    min_len: Optional[float] = None,
    max_len: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Validates opening context, story completeness, payoff, and natural ending.
    Attempts bounded boundary repair (up to max_len=180s) when an ending or
    opening is cut mid-thought; rejects if no complete standalone clip can be formed.
    """
    min_d = max(8.0, float(min_len if min_len is not None else MIN_CLIP_SECONDS))
    max_d = max(min_d + 5.0, float(max_len if max_len is not None else MAX_CLIP_SECONDS))

    cur_start = max(0.0, float(start_t))
    cur_end = min(float(total_duration), float(end_t)) if total_duration > 0 else float(end_t)
    repaired = False

    if segs:
        # 1. Repair incomplete ending by searching forward (up to +45s within max_d)
        # for a natural speech pause (>= 0.65s) or terminal punctuation without a dangling word.
        txt = _clip_text(segs, cur_start, cur_end)
        inc_end, _ = _is_incomplete_ending(txt, cur_end, segs)
        if inc_end:
            best_fwd_end = None
            for i, s in enumerate(segs):
                s_end = float(s.get("end", 0.0))
                if s_end <= cur_end + 0.3:
                    continue
                if s_end - cur_start > max_d or s_end - cur_end > 48.0:
                    break
                s_txt = (s.get("text") or "").strip()
                next_start = float(segs[i + 1].get("start", total_duration)) if i + 1 < len(segs) else total_duration
                pause_after = next_start - s_end
                lw = _last_word(s_txt)
                has_punct = s_txt.endswith((".", "!", "?")) and not s_txt.endswith("...")
                if lw not in DANGLING_END_WORDS and not s_txt.endswith((",", "-", "...")) and (has_punct or pause_after >= 0.85):
                    best_fwd_end = min(total_duration, s_end + 0.30) if total_duration > 0 else (s_end + 0.30)
                    # Prefer stopping at the first solid pause/completion >= 1.0s or terminal punctuation.
                    if pause_after >= 1.0 or has_punct:
                        break

            if best_fwd_end is not None:
                cur_end = best_fwd_end
                repaired = True
            else:
                # Try trimming backward (up to -15s while keeping >= min_d) to a clean pause/sentence.
                for i in range(len(segs) - 1, -1, -1):
                    s = segs[i]
                    s_end = float(s.get("end", 0.0))
                    if s_end >= cur_end - 0.5:
                        continue
                    if cur_end - s_end > 15.0 or s_end - cur_start < min_d:
                        break
                    s_txt = (s.get("text") or "").strip()
                    next_start = float(segs[i + 1].get("start", total_duration)) if i + 1 < len(segs) else total_duration
                    pause_after = next_start - s_end
                    lw = _last_word(s_txt)
                    if lw not in DANGLING_END_WORDS and not s_txt.endswith((",", "-", "...")) and (s_txt.endswith((".", "!", "?")) or pause_after >= 0.60):
                        cur_end = s_end + 0.25
                        repaired = True
                        break

        # 2. Repair incomplete opening if it starts mid-thought
        txt = _clip_text(segs, cur_start, cur_end)
        inc_open, _ = _is_incomplete_opening(txt)
        if inc_open:
            for i, s in enumerate(segs):
                s_start = float(s.get("start", 0.0))
                if cur_start - 18.0 <= s_start <= cur_start + 8.0:
                    s_txt = (s.get("text") or "").strip()
                    if not _is_incomplete_opening(s_txt)[0] and (cur_end - s_start) >= min_d and (cur_end - s_start) <= max_d:
                        cur_start = max(0.0, s_start - 0.15)
                        repaired = True
                        break

    final_txt = _clip_text(segs, cur_start, cur_end) if segs else ""
    dur = round(cur_end - cur_start, 2)
    word_count = len(final_txt.split())

    rejection_reasons: List[str] = []
    inc_open, open_reason = _is_incomplete_opening(final_txt)
    inc_end, end_reason = _is_incomplete_ending(final_txt, cur_end, segs)

    if dur < min_d or dur > max_d:
        rejection_reasons.append(f"Duration {dur:.1f}s outside allowed {min_d:.0f}-{max_d:.0f}s.")
    if word_count < 10 and dur >= 15.0:
        rejection_reasons.append(f"Insufficient dialogue/context ({word_count} words in {dur:.1f}s).")
    if inc_open:
        rejection_reasons.append(open_reason)
    if inc_end:
        rejection_reasons.append(end_reason)

    t_data = tournament_data or {}
    story_score = float(t_data.get("complete_story", 70.0) or 70.0)
    hook_score = float(t_data.get("opening_hook", 70.0) or 70.0)
    ent_score = float(t_data.get("entertainment", 70.0) or 70.0)
    ai_explanation = str(t_data.get("explanation", "") or "")
    scene_breaks_inside = int(t_data.get("scene_breaks_inside", 0) or 0)
    ai_flaws = _extract_ai_critical_flaws(ai_explanation)

    if story_score < 50.0:
        rejection_reasons.append(f"Weak story completeness score ({story_score:.1f}/100).")
    if hook_score < 45.0:
        rejection_reasons.append(f"Weak opening hook/context ({hook_score:.1f}/100).")
    if ent_score < 50.0:
        rejection_reasons.append(f"Low entertainment/payoff score ({ent_score:.1f}/100).")
    if scene_breaks_inside > 0:
        rejection_reasons.append(f"Detected {scene_breaks_inside} internal scene/compilation break(s) inside clip.")

    # Enforce AI decision consistency: never allow a passing score to override
    # critical flaws explicitly stated in the AI's own explanation.
    if ai_flaws["payoff"]:
        rejection_reasons.append(
            f"AI flagged missing payoff/filler/unrelated scenes ({', '.join(set(ai_flaws['payoff']))})."
        )
    if ai_flaws["ending"] and (not repaired or story_score < 70.0):
        rejection_reasons.append(
            f"AI flagged incomplete/abrupt ending ({', '.join(set(ai_flaws['ending']))})."
        )
    if ai_flaws["context"] and (not repaired or hook_score < 70.0):
        rejection_reasons.append(
            f"AI flagged missing context/mid-conversation start ({', '.join(set(ai_flaws['context']))})."
        )

    passed = len(rejection_reasons) == 0
    return {
        "passed": passed,
        "content_status": "ready_for_approval" if passed else "rejected",
        "start": round(cur_start, 2),
        "end": round(cur_end, 2),
        "duration": dur,
        "repaired": repaired,
        "rejection_reasons": rejection_reasons,
        "checks": {
            "opening_ok": not inc_open and not (ai_flaws["context"] and not repaired),
            "ending_ok": not inc_end and not (ai_flaws["ending"] and not repaired),
            "story_ok": story_score >= 50.0 and word_count >= 10 and not ai_flaws["payoff"],
            "scene_coherent": scene_breaks_inside == 0,
            "duration_ok": min_d <= dur <= max_d,
        },
        "assessments": {
            "scene_continuity": "coherent" if scene_breaks_inside == 0 else f"multi_scene_break ({scene_breaks_inside})",
            "beginning": "clear" if (not inc_open and not ai_flaws["context"]) else "weak_or_missing_context",
            "payoff": "present" if not ai_flaws["payoff"] else "missing_or_filler",
            "ending": "complete" if (not inc_end and not ai_flaws["ending"]) else "incomplete_or_abrupt",
        },
    }
