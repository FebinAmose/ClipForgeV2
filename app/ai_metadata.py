import json
import re
import requests
from typing import List, Optional

from .config import OLLAMA_URL, FALLBACK_AI_MODEL
from .tournament import resolve_ollama_model

METADATA_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "title_options": {
            "type": "array",
            "items": {"type": "string"},
        },
        "hook_options": {
            "type": "array",
            "items": {"type": "string"},
        },
        "description": {"type": "string"},
        "hashtags": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
    "required": ["title", "title_options", "hook_options", "description", "hashtags"],
}

# Off-niche tags that local 3B models frequently hallucinated from GTA dialogue.
BANNED_OFF_NICHE_TAGS = {
    "#polarbear", "#polarbearattack", "#polarbearchase", "#wildlife", "#wildlifeencounters",
    "#wildlifeencounter", "#wildlifephotography", "#wildliferescue", "#wildlifeconservation",
    "#canadianwildlife", "#wildlifecrime", "#zooescape", "#animalliberation", "#bearliberation",
    "#bearsafety", "#bearsofTwitter", "#bearsoftwitter", "#bearstealscar", "#bearbehavior",
    "#wildlifeproblems", "#turtlesquad", "#tortoisetales", "#homeinvasion", "#sneakyanimals",
    "#rockmusic", "#musicproduction", "#songwriting", "#musicianlife", "#creativityunleashed",
    "#volleyballlife", "#sportsmoments", "#sportsreactions", "#weightliftingmotivation",
    "#benchpresspr", "#gains", "#fitnessinspiration", "#weightliftingcommunity",
    "#buspassengerprobs", "#planeplease", "#anxietyattack", "#travelstruggles", "#buslife",
    "#homelessstory", "#homelesslife", "#goodsamaritan", "#surprisingwindfall", "#jewelrystorefind",
    "#fortniterobbery", "#fortnite", "#reallifeheist", "#storerobbery", "#securitycam",
    "#autonomousvehicles", "#drivingtips", "#miamibeach", "#cartech", "#gps",
    "#fastandfurious", "#paulwalkerscar", "#fastandfuriousfranchise", "#kingpinmode",
    "#retrogaming", "#notobullying", "#respectiskey", "#respectforall", "#latestscandal",
    "#challengeaccepted", "#winningbig", "#lifechangingmoment", "#challengewinner",
}


def _channel_defaults(channel_slug: str, source_title: str = "") -> dict:
    src_lower = (source_title or "").lower()
    is_gta5 = ("gta 5" in src_lower or "gta v" in src_lower or "grand theft auto v" in src_lower) and (
        "gta 6" not in src_lower and "gta vi" not in src_lower
    )
    game_label = "GTA 5" if is_gta5 else "GTA 6"
    req = ["#GTA5", "#Shorts"] if is_gta5 else ["#GTA6", "#Shorts"]
    defaults = (
        ["#GTA5", "#GrandTheftAutoV", "#Gaming", "#GTAClips", "#Shorts"]
        if is_gta5
        else ["#GTA6", "#GTAVI", "#GTA6Clips", "#Gaming", "#Shorts"]
    )
    return {
        "niche": f"VEXRYN — {game_label} gaming highlights, funny moments, secrets, and streamer reactions",
        "required_tags": req,
        "default_tags": defaults,
        "game_label": game_label,
    }


def _clean_hashtags(values, channel_slug: str = "vexryn_gta6", source_title: str = "") -> List[str]:
    """Normalize hashtags, strip hallucinated off-niche tags, and ensure channel tags."""
    cfg = _channel_defaults(channel_slug, source_title)
    result: List[str] = []

    for value in values or []:
        if not isinstance(value, str):
            continue
        value = value.strip()
        if not value:
            continue
        if not value.startswith("#"):
            value = "#" + value
        value = re.sub(r"[^#A-Za-z0-9_]", "", value)
        if len(value) < 2:
            continue
        low = value.lower()
        if low in BANNED_OFF_NICHE_TAGS:
            continue
        if cfg["game_label"] == "GTA 6" and low in {"#gtav", "#gta5", "#grandtheftautov", "#gtavgameplay", "#gtavicecity", "#lossantos"}:
            continue
        if low not in [x.lower() for x in result]:
            result.append(value)

    # Ensure core required channel tags come first or are present.
    for req in reversed(cfg["required_tags"]):
        if req.lower() not in [x.lower() for x in result]:
            result.insert(0, req)

    # Top up to 5 hashtags using clean channel defaults.
    for dtag in cfg["default_tags"]:
        if len(result) >= 5:
            break
        if dtag.lower() not in [x.lower() for x in result]:
            result.append(dtag)

    return result[:5]


def _clean_short_line(text: str, max_len: int = 60) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().strip('"').strip("'")
    s = re.sub(r"\.\.\.$", "", s).strip()
    if len(s) > 18 and s.isupper():
        s = s.title()
    if len(s) > max_len:
        s = s[:max_len].rsplit(" ", 1)[0].rstrip(".,!?-:")
    return s


def _validate_metadata(data, channel_slug: str = "vexryn_gta6", source_title: str = "", ai_provider: str = "ollama"):
    """Validate structured Ollama output."""
    if not isinstance(data, dict):
        raise ValueError("AI response is not an object")

    title = _clean_short_line(data.get("title", ""), 60)
    raw_titles = data.get("title_options") or []
    title_options = []
    for t in ([title] + (raw_titles if isinstance(raw_titles, list) else [])):
        ct = _clean_short_line(t, 60)
        if ct and ct not in title_options:
            title_options.append(ct)
    if not title_options:
        raise ValueError("AI returned an empty title")
    title = title_options[0]

    raw_hooks = data.get("hook_options") or []
    hook_options = []
    if isinstance(raw_hooks, list):
        for h in raw_hooks:
            ch = _clean_short_line(h, 55)
            if ch and ch not in hook_options:
                hook_options.append(ch)

    description = str(data.get("description", "")).strip()
    hashtags = data.get("hashtags", [])

    if not description:
        raise ValueError("AI returned an empty description")
    if not isinstance(hashtags, list):
        hashtags = []

    hashtags = _clean_hashtags(hashtags, channel_slug=channel_slug, source_title=source_title)
    description = re.sub(r"\s+", " ", description).strip().strip('"').strip("'")

    if not description:
        raise ValueError("Description became empty after cleaning")

    return {
        "title": title,
        "title_options": title_options[:3],
        "hook_options": hook_options[:2],
        "description": description,
        "hashtags": hashtags,
        "ai_provider": ai_provider,
    }


def _ask_ollama(
    transcript: str,
    channel_slug: str = "vexryn_gta6",
    source_title: str = "",
    avoid_titles: Optional[List[str]] = None,
):
    cfg = _channel_defaults(channel_slug, source_title)
    src_line = f"SOURCE VIDEO: {source_title}\n" if source_title else ""
    avoid_line = (
        "ALREADY USED TITLES ON OTHER CLIPS (DO NOT repeat or slightly reword these):\n- "
        + "\n- ".join(avoid_titles[:8])
        + "\n"
        if avoid_titles
        else ""
    )
    game_rule = (
        f"- This clip is from {cfg['game_label']} video game footage. NEVER treat in-game events (cars, heists, NPCs, bears, Rockstar Games, buses, money) as real life, music bands, gym fitness, travel, or wildlife documentaries.\n"
        f"- Mention {cfg['game_label']} or gaming context naturally when accurate.\n"
        if cfg["game_label"]
        else ""
    )

    prompt = f"""
Create high-CTR YouTube Shorts / Reels metadata for this video clip.

CHANNEL: {cfg['niche']}
{src_line}{avoid_line}
Requirements:

TITLE & OPTIONS
- Provide `title` (best option) and `title_options` (3 distinct, specific titles <= 60 chars).
- Use proven high-CTR gaming Shorts framing when accurate to the clip: secrets/Easter eggs, warnings ("Don't..."), mechanic tips ("You're Using ... WRONG"), NPC fails, 6-star/heist twists, or streamer reactions.
- Base every title STRICTLY on the specific event, twist, or payoff inside THIS clip's transcript (for example: full jewelry bags, 4-star police chase, cop car switch, mansion robbery).
- DO NOT copy or repeat phrases from the SOURCE VIDEO title unless that exact event happens in this clip.
- No generic filler ("Heist Goes Wrong", "Ends in Disaster"), no clickbait, no trailing "...".
{game_rule}
HOOK OPTIONS
- Provide `hook_options` (2 punchy 4-8 word opening hooks grounded in this exact moment).
DESCRIPTION
- One or two natural sentences describing this clip.
- Do not invent unrelated stories or mention AI.

HASHTAGS
- Exactly 5 relevant hashtags for this channel niche (must include {' and '.join(cfg['required_tags'])}).

TRANSCRIPT:
{transcript[:1200]}
""".strip()

    model_name = resolve_ollama_model() or FALLBACK_AI_MODEL
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "format": METADATA_SCHEMA,
            "keep_alive": "10m",
            "options": {"temperature": 0.15, "num_predict": 200},
        },
        timeout=180,
    )
    response.raise_for_status()
    raw = response.json().get("response", "").strip()
    if not raw:
        raise ValueError("Ollama returned an empty response")
    data = json.loads(raw)
    return _validate_metadata(data, channel_slug=channel_slug, source_title=source_title, ai_provider=f"ollama:{model_name}")


def _fallback_metadata(
    transcript: str,
    channel_slug: str = "vexryn_gta6",
    source_title: str = "",
    hook_text: str = ""
):
    """Clean channel-grounded metadata when local Ollama is offline."""
    cfg = _channel_defaults(channel_slug, source_title)
    game = cfg["game_label"]

    clean_src = re.sub(r"\[[A-Za-z0-9_-]{8,}\]", "", source_title or "").strip()
    words = [w.strip(",.!?\"'") for w in (transcript or "").split() if w.strip(",.!?\"'")]

    if hook_text and len(hook_text.strip()) >= 12:
        title = hook_text.strip()
    elif game and clean_src:
        base_topic = re.sub(r"\s+", " ", clean_src)[:38].rstrip(" -|:")
        title = f"{game}: {base_topic}" if game.lower() not in base_topic.lower() else base_topic
    elif words:
        snippet = " ".join(words[:7])
        title = f"{game} Moment: {snippet}" if game else snippet
    else:
        title = f"Insane {game} Moment" if game else "Unexplained Mystery"

    if len(title) > 60:
        title = title[:60].rsplit(" ", 1)[0].rstrip(".,!?-:")

    desc_excerpt = " ".join(words[:24])
    game_label = game or "GTA 6"
    description = (
        f"Watch this {game_label} highlight: \"{desc_excerpt}...\""
        if desc_excerpt
        else f"An intense {game_label} gameplay highlight from VEXRYN."
    )

    title_options = [title[:60]]
    if game:
        for alt in (f"{game}: High-Stakes Moment", f"{game} Gameplay Highlight"):
            if alt not in title_options:
                title_options.append(alt)

    return {
        "title": title[:60],
        "title_options": title_options[:3],
        "hook_options": [title[:55]],
        "description": description[:300],
        "hashtags": cfg["default_tags"][:5],
        "ai_provider": "deterministic_fallback",
    }


def generate_metadata(
    transcript: str,
    channel_slug: str = "vexryn_gta6",
    source_title: str = "",
    hook_text: str = "",
    avoid_titles: Optional[List[str]] = None,
):
    """
    Generate channel-grounded metadata with structured Ollama output.
    Falls back cleanly to channel-accurate gaming/mystery metadata when offline.
    """
    transcript = (transcript or "").strip()

    if not transcript or not resolve_ollama_model():
        return _fallback_metadata(
            transcript,
            channel_slug=channel_slug,
            source_title=source_title,
            hook_text=hook_text,
        )

    for attempt in range(1, 3):
        try:
            result = _ask_ollama(
                transcript,
                channel_slug=channel_slug,
                source_title=source_title,
                avoid_titles=avoid_titles,
            )
            print(f"[AI] Metadata generated successfully (attempt {attempt})")
            return result
        except Exception as error:
            print(f"[AI] Metadata attempt {attempt} failed: {error}")

    return _fallback_metadata(
        transcript,
        channel_slug=channel_slug,
        source_title=source_title,
        hook_text=hook_text,
    )


def generate_long_form_metadata(
    transcript: str,
    channel_slug: str = "vexryn_gta6",
    source_title: str = "",
    chapters: Optional[List[dict]] = None,
    channel_name: str = "",
    variant_hint: str = "",
):
    """
    Generate SEO-friendly metadata for full-length (16:9) YouTube gaming videos,
    including formatted chapter timestamps and gaming hashtags (without #Shorts).
    """
    cfg = _channel_defaults(channel_slug, source_title)
    game = cfg["game_label"] or "GTA 6"
    clean_src = re.sub(r"\[[A-Za-z0-9_-]{8,}\]", "", source_title or "").strip()
    chapter_lines = []
    for ch in (chapters or []):
        ts = ch.get("timestamp") or "00:00"
        ct = ch.get("title") or "Gameplay"
        chapter_lines.append(f"{ts} {ct}")
    chapters_block = "\n".join(chapter_lines)

    base_tags = [t for t in cfg["default_tags"] if t.lower() != "#shorts"]
    if "#FullGameplay" not in base_tags:
        base_tags.append("#FullGameplay")
    if "#Walkthrough" not in base_tags:
        base_tags.append("#Walkthrough")

    model_name = resolve_ollama_model()
    if model_name:
        try:
            prompt = (
                f"Create SEO-friendly YouTube long-form gaming video metadata.\n"
                f"CHANNEL: {channel_name or cfg['niche']}\n"
                f"GAME: {game}\n"
                f"SOURCE TITLE: {clean_src or 'Full Mission Gameplay'}\n"
                f"VARIANT ANGLE: {variant_hint or 'Primary full mission walkthrough'}\n"
                f"CHAPTERS:\n{chapters_block or '00:00 Full Mission'}\n"
                f"TRANSCRIPT EXCERPT:\n{(transcript or '')[:1400]}\n\n"
                "Requirements:\n"
                "- `title` and `title_options` (3 distinct SEO titles <= 90 chars, no #Shorts, no clickbait).\n"
                "- `hook_options` (2 concise intro lines for the first 10 seconds).\n"
                "- `description`: 2-3 natural paragraphs summarizing the full mission/gameplay without keyword stuffing.\n"
                "- `hashtags`: 5 relevant gaming hashtags (NO #Shorts).\n"
            )
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": METADATA_SCHEMA,
                    "keep_alive": "10m",
                    "options": {"temperature": 0.25, "num_predict": 320},
                },
                timeout=120,
            )
            if resp.status_code == 200:
                data = json.loads(resp.json().get("response") or "{}")
                title = _clean_short_line(data.get("title") or clean_src or f"{game} Full Mission Gameplay", 90)
                title_options = [
                    _clean_short_line(t, 90)
                    for t in ([title] + (data.get("title_options") or []))
                    if _clean_short_line(t, 90)
                ]
                seen = []
                for t in title_options:
                    if t not in seen:
                        seen.append(t)
                desc = re.sub(r"\s+", " ", str(data.get("description") or "")).strip()
                if chapters_block:
                    desc = f"{desc}\n\nChapters:\n{chapters_block}".strip()
                raw_tags = [
                    t for t in (data.get("hashtags") or [])
                    if isinstance(t, str) and t.strip() and t.strip().lower() != "#shorts"
                ]
                tags = []
                for t in raw_tags + base_tags:
                    nt = t if t.startswith("#") else f"#{t}"
                    nt = re.sub(r"[^#A-Za-z0-9_]", "", nt)
                    if len(nt) > 1 and nt.lower() != "#shorts" and nt.lower() not in [x.lower() for x in tags]:
                        tags.append(nt)
                    if len(tags) >= 5:
                        break
                if desc:
                    return {
                        "title": seen[0] if seen else title,
                        "title_options": (seen or [title])[:3],
                        "hook_options": [
                            _clean_short_line(h, 70)
                            for h in (data.get("hook_options") or [])
                            if _clean_short_line(h, 70)
                        ][:2] or [f"Full {game} mission playthrough"],
                        "description": desc,
                        "hashtags": tags[:5],
                        "chapters": chapters or [],
                        "ai_provider": f"ollama:{model_name}",
                    }
        except Exception as err:
            print(f"[AI] Long-form metadata fallback: {err}")

    title = _clean_short_line(clean_src or f"{game}: Full Mission Walkthrough", 90)
    desc = f"Complete {game} mission playthrough and highlights from {channel_name or 'Vexryn'}."
    if chapters_block:
        desc += f"\n\nChapters:\n{chapters_block}"
    return {
        "title": title,
        "title_options": [title, f"{game} Full Mission Gameplay", f"{game} Complete Walkthrough"][:3],
        "hook_options": [f"Full {game} mission playthrough"],
        "description": desc,
        "hashtags": base_tags[:5],
        "chapters": chapters or [],
        "ai_provider": "deterministic_fallback",
    }


def generate_metadata_for_channels(
    transcript: str,
    channels: List[dict],
    content_type: str = "short",
    source_title: str = "",
    chapters: Optional[List[dict]] = None,
) -> dict:
    """Generate distinct channel-specific metadata keyed by channel_slug."""
    out = {}
    used_titles = []
    for idx, ch in enumerate(channels or []):
        slug = ch.get("slug") or "vexryn_gta6"
        cname = ch.get("name") or slug
        if content_type == "long_form":
            meta = generate_long_form_metadata(
                transcript=transcript,
                channel_slug=slug,
                source_title=source_title,
                chapters=chapters,
                channel_name=cname,
                variant_hint=f"Channel {cname} unique perspective #{idx + 1}",
            )
        else:
            meta = generate_metadata(
                transcript=transcript,
                channel_slug=slug,
                source_title=source_title,
                avoid_titles=used_titles,
            )
        if meta.get("title"):
            used_titles.append(meta["title"])
        out[slug] = meta
    return out
