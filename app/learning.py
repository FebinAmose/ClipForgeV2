import json
from typing import Dict, Any, List
from .db import execute, one, now


def record_clip_decision(clip_id: int, user_choice: str, channel_slug: str = "vexryn_gta6") -> Dict[str, Any]:
    """
    Records user feedback: 'good', 'bad', or 'save'.
    Extracts features of the clip (action level, dialogue ratio, duration)
    to adjust future tournament scoring.
    """
    clip = one("SELECT * FROM clips WHERE id=?", (clip_id,))
    if not clip:
        return {"ok": False, "error": "Clip not found"}

    signals_raw = clip.get("signals_summary") or "{}"
    try:
        signals = json.loads(signals_raw)
    except Exception:
        signals = {}

    features = {
        "duration": clip.get("duration", 30),
        "quality_score": clip.get("quality_score", 70),
        "signals": signals
    }

    execute(
        '''
        INSERT INTO clip_learning_feedback
        (clip_id, channel_slug, user_choice, features, created_at)
        VALUES (?, ?, ?, ?, ?)
        ''',
        (clip_id, channel_slug, user_choice.lower(), json.dumps(features), now())
    )

    return {"ok": True, "choice": user_choice}


def get_learning_stats(channel_slug: str = "vexryn_gta6") -> Dict[str, Any]:
    """Returns analytics on user preferences for the Learning Center."""
    rows = execute(
        "SELECT user_choice, count(*) as count FROM clip_learning_feedback WHERE channel_slug=? GROUP BY user_choice",
        (channel_slug,),
        fetch=True
    )
    counts = {r["user_choice"]: r["count"] for r in rows}
    total = sum(counts.values()) or 1

    good = counts.get("good", 0)
    bad = counts.get("bad", 0)
    save = counts.get("save", 0)

    # Dynamic bias weights based on learning:
    # If user repeatedly approves high action, increase visual weight
    action_bias = round(1.0 + (good - bad) * 0.02, 2)

    return {
        "good": good,
        "bad": bad,
        "save": save,
        "approval_rate": round((good + save) / total * 100, 1),
        "learned_action_bias": max(0.8, min(1.3, action_bias))
    }
