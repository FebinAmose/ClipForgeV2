import json
import re
import requests
from typing import Dict, Any, List
from .config import OLLAMA_URL, OLLAMA_MODEL
from .tournament import resolve_ollama_model


REVIEWER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["approved", "rejected", "adjust"]
        },
        "reviewer_score": {
            "type": "number"
        },
        "hook_critique": {
            "type": "string"
        },
        "context_critique": {
            "type": "string"
        },
        "payoff_critique": {
            "type": "string"
        },
        "suggested_start_offset": {
            "type": "number"
        },
        "suggested_end_offset": {
            "type": "number"
        },
        "alternative_hooks": {
            "type": "array",
            "items": {"type": "string"}
        }
    },
    "required": [
        "verdict",
        "reviewer_score",
        "hook_critique",
        "context_critique",
        "payoff_critique",
        "alternative_hooks"
    ]
}


_OLLAMA_ONLINE = None

def _is_ollama_online() -> bool:
    global _OLLAMA_ONLINE
    if _OLLAMA_ONLINE is not None:
        return _OLLAMA_ONLINE
    try:
        res = requests.get(OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=0.8)
        _OLLAMA_ONLINE = (res.status_code == 200)
    except Exception:
        _OLLAMA_ONLINE = False
    return _OLLAMA_ONLINE


def _fallback_review(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Independent deterministic evaluation fallback if Ollama is unreachable."""
    transcript = candidate.get("transcript", "")
    duration = float(candidate.get("duration", 30))
    first_words = transcript.split()[:6]
    lower = transcript.lower()

    # Rule checks
    hook_ok = not any(lower.startswith(w) for w in ["and", "so", "but", "he", "they", "this is"])
    context_ok = len(transcript.split()) >= 35
    payoff_ok = transcript.rstrip().endswith((".", "!", "?"))

    score = 60.0
    if hook_ok:
        score += 15.0
    if context_ok:
        score += 10.0
    if payoff_ok:
        score += 15.0

    verdict = "approved" if score >= 70.0 else ("adjust" if score >= 55.0 else "rejected")

    # Generate 3 alternative hooks
    topic = " ".join(first_words).strip(" ,.!?")
    alt_hooks = [
        f"You won't believe what happens with {topic}...",
        f"The real reason nobody talks about this moment:",
        f"Wait until you see how this actually ended!"
    ]

    return {
        "verdict": verdict,
        "reviewer_score": round(score, 1),
        "hook_critique": "Solid opening hook" if hook_ok else "Weak or dangling opening conjunction",
        "context_critique": "Complete self-contained story" if context_ok else "Might lack surrounding context",
        "payoff_critique": "Clean ending punchline" if payoff_ok else "Ends mid-thought",
        "adjusted_start": candidate.get("start", 0.0),
        "adjusted_end": candidate.get("end", 30.0),
        "alternative_hooks": alt_hooks
    }


def review_candidate(
    candidate: Dict[str, Any],
    channel_slug: str = "vexryn_gta6"
) -> Dict[str, Any]:
    """
    Independent AI Second Opinion stage.
    Judges the candidate clip with an unbiased rubric to approve, reject, or adjust.
    """
    model_name = resolve_ollama_model()
    if not model_name:
        return _fallback_review(candidate)

    transcript = candidate.get("transcript", "").strip()
    duration = candidate.get("duration", 0.0)

    prompt = f"""
You are an expert Short-form Video Editor and Producer serving as an INDEPENDENT REVIEWER.
Your job is to give an honest SECOND OPINION on whether this candidate clip will perform well on YouTube Shorts / Instagram Reels, or if it should be REJECTED or ADJUSTED.

CHANNEL: {channel_slug}
DURATION: {duration} seconds
TRANSCRIPT:
"{transcript}"

EVALUATE STRICTLY:
1. HOOK: Does the first 2-3 seconds grab attention? Or does it start on an awkward trailing word like "and", "so", "he said"?
2. STANDALONE CONTEXT: Does this clip make complete sense to a viewer who has NEVER seen the original video?
3. PAYOFF: Does it have an exciting climax, funny reaction, or satisfying conclusion?
4. DURATION: Is it within the optimal 20-55s range?
5. ALTERNATIVE HOOKS: Provide EXACTLY 3 punchy, high-CTR alternative text hooks that could be overlaid on the video.

VERDICT RULES:
- "approved": Hook is strong, standalone context is clear, payoff is good.
- "adjust": Good moment, but start or end needs a second trimmed or padded.
- "rejected": Boring, confusing, incomplete story, or severed conversation.
""".strip()

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": REVIEWER_SCHEMA,
                "options": {
                    "temperature": 0.2
                }
            },
            timeout=120
        )
        response.raise_for_status()
        raw = response.json().get("response", "").strip()
        data = json.loads(raw)

        # Calculate adjusted timestamps if suggested
        orig_start = float(candidate.get("start", 0.0))
        orig_end = float(candidate.get("end", 30.0))
        start_offset = float(data.get("suggested_start_offset", 0.0))
        end_offset = float(data.get("suggested_end_offset", 0.0))

        adj_start = max(0.0, orig_start + start_offset)
        adj_end = max(adj_start + 15.0, orig_end + end_offset)

        alt_hooks = data.get("alternative_hooks", [])
        if not isinstance(alt_hooks, list) or len(alt_hooks) < 3:
            alt_hooks = _fallback_review(candidate)["alternative_hooks"]

        return {
            "verdict": data.get("verdict", "approved"),
            "reviewer_score": round(float(data.get("reviewer_score", 75.0)), 1),
            "hook_critique": str(data.get("hook_critique", "")).strip(),
            "context_critique": str(data.get("context_critique", "")).strip(),
            "payoff_critique": str(data.get("payoff_critique", "")).strip(),
            "adjusted_start": round(adj_start, 2),
            "adjusted_end": round(adj_end, 2),
            "alternative_hooks": alt_hooks[:3]
        }
    except Exception as e:
        print(f"[Reviewer] Ollama review failed: {e}. Falling back to rule-based reviewer.")
        return _fallback_review(candidate)
