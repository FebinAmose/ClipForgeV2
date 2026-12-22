import hashlib
import json
import re
import requests
from typing import List

from .config import OLLAMA_URL
from .db import execute
from .tournament import resolve_ollama_model

HOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "hooks": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
    "required": ["hooks"],
}


def _diverse_fallback_hooks(transcript: str, topic_context: str = "", channel_slug: str = "vexryn_gta6") -> List[str]:
    clean = re.sub(r"\s+", " ", (transcript or "")).strip()
    src = (topic_context or "").lower()
    game = "GTA 5" if ("gta 5" in src or "gta v" in src) and "gta 6" not in src else "GTA 6"

    # Extract a short subject phrase from the middle/start of speech rather than dead filler.
    sentences = [s.strip() for s in re.split(r"[.!?]+", clean) if len(s.split()) >= 4]
    key_phrase = sentences[0] if sentences else clean
    key_words = [w for w in key_phrase.split() if w.lower() not in {"uh", "um", "like", "yeah", "okay", "so", "and", "but"}]
    short_topic = " ".join(key_words[:6]).strip(" ,.!?\"'")

    seed = int(hashlib.md5((clean[:120] + topic_context).encode("utf-8", errors="ignore")).hexdigest()[:8], 16)

    pool = [
        f"Wait until you see what happens in {game}...",
        f"Don't do this in {game} — instant regret!",
        f"You're playing {game} WRONG if you missed this:",
        f"This {game} NPC interaction is unreal...",
        f"99% of {game} players miss this secret!",
        f"Watch the exact moment everything goes wrong:",
        f"Insane {game} physics fail caught live!",
        f"Why did that actually work in {game}?!",
    ]
    if short_topic and len(short_topic) >= 10:
        pool.append(f"{game}: {short_topic[:36]}...")

    # Pick 3 distinct hooks rotated by transcript hash so uploads never look identical.
    picks = []
    for offset in range(len(pool)):
        candidate = pool[(seed + offset) % len(pool)]
        if candidate not in picks:
            picks.append(candidate)
        if len(picks) == 3:
            break
    return picks


def generate_alternative_hooks(
    transcript: str,
    topic_context: str = "",
    channel_slug: str = "vexryn_gta6"
) -> List[str]:
    """Generates 3 distinct, high-CTR hook options tailored to the channel niche."""
    model_name = resolve_ollama_model()
    if model_name and (transcript or "").strip():
        niche = "VEXRYN (GTA 6 gaming clips, missions & funny moments)"
        ctx_line = f"SOURCE CONTEXT: {topic_context}\n" if topic_context else ""
        prompt = f"""
You are a viral YouTube Shorts & Reels strategist for {niche}.
{ctx_line}
TRANSCRIPT:
"{(transcript or '')[:500]}"

Create EXACTLY 3 short, scroll-stopping on-screen text hooks (4-9 words each) for the first 3 seconds of this video.
Proven >100x GTA outlier styles to draw inspiration from (adapt strictly to this clip):
- Warning / consequence ("Don't steal this car in GTA 6")
- Mechanic / secret ("You're using Focus WRONG in GTA 6")
- NPC / physics / streamer reaction ("NPC humbled him in GTA 6")
Rules:
- Each hook MUST use a completely different style (1: shock/warning/NPC fail, 2: secret/mechanic curiosity, 3: suspense payoff).
- Do NOT use the phrase "The one thing nobody noticed".
- Keep hooks faithful to the gaming/story context.
""".strip()

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": HOOK_SCHEMA,
                    "keep_alive": "10m",
                    "options": {"temperature": 0.45, "num_predict": 140},
                },
                timeout=60,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "").strip()
            data = json.loads(raw)
            hooks = [str(h).strip() for h in data.get("hooks", []) if str(h).strip()]
            # Filter out overused template clones.
            hooks = [h for h in hooks if "one thing nobody noticed" not in h.lower()]
            if len(hooks) >= 3:
                return hooks[:3]
        except Exception as e:
            print(f"[Hooks] Ollama hook generation failed: {e}. Using varied fallback hooks.")

    return _diverse_fallback_hooks(transcript, topic_context=topic_context, channel_slug=channel_slug)


def set_clip_hook(clip_id: int, selected_hook: str):
    """Saves the user's chosen hook for a clip."""
    execute(
        "UPDATE clips SET selected_hook = ? WHERE id = ?",
        (selected_hook, clip_id),
    )
