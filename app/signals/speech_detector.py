import re
from typing import List, Dict, Any

HIGH_REACTION_PATTERNS = [
    r"\b(no way|holy|what the|oh my god|omg|wtf|lmao|hahaha|bro what|wait what|are you serious|yo what|let's go|lets go)\b",
    r"\b(run|help|cops|police|busted|wasted|crashed|exploded|shot|stolen|dead|killed|chase|escape|arrested|robbery|heist)\b",
    r"\b(insane|impossible|crazy|secret|cheat|glitch|clutch|saved|unbelievable|actually|hidden|mystery|discovered|never seen)\b",
]

HOOK_PATTERNS = [
    r"\b(watch this|look at this|wait until|did you know|you won't believe|the secret|nobody noticed|this is why|what happens if|how did)\b",
    r"\b(first time|100%|best|worst|most insane|never|every single)\b",
]

WEAK_START_RE = re.compile(
    r"^(and|but|or|so|because|then|also|anyway|yeah|um|uh|well|like)\b",
    re.IGNORECASE
)


def is_weak_opening(text: str) -> bool:
    t = (text or "").strip()
    if not t or len(t.split()) < 2:
        return True
    return bool(WEAK_START_RE.match(t))


def is_clean_ending(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    return t.endswith((".", "!", "?"))


def analyze_speech_dialogue(segs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Scans Faster-Whisper segments for high-retention reactions, curiosity hooks,
    emotional spikes, and rapid-fire speech delivery.
    """
    events = []
    for s in segs:
        text = s.get("text", "").strip()
        if not text:
            continue
        lower = text.lower()
        start = float(s.get("start", 0.0))
        end = float(s.get("end", start))
        dur = max(0.3, end - start)

        reaction_hits = sum(len(re.findall(pat, lower)) for pat in HIGH_REACTION_PATTERNS)
        hook_hits = sum(len(re.findall(pat, lower)) for pat in HOOK_PATTERNS)

        words = s.get("words") or text.split()
        wps = len(words) / dur
        is_rapid_delivery = wps >= 3.6 and len(words) >= 6

        has_q = "?" in text
        has_ex = "!" in text

        if reaction_hits > 0 or hook_hits > 0 or has_q or has_ex or is_rapid_delivery:
            intensity = 35.0
            intensity += reaction_hits * 18.0
            intensity += hook_hits * 16.0
            if has_ex:
                intensity += 12.0
            if has_q:
                intensity += 10.0
            if is_rapid_delivery:
                intensity += 10.0

            events.append({
                "start": start,
                "end": end,
                "text": text,
                "reaction_intensity": round(min(100.0, intensity), 1),
                "has_question": has_q,
                "has_exclamation": has_ex,
                "is_hook": hook_hits > 0 or has_q,
                "wps": round(wps, 2),
            })

    return events
