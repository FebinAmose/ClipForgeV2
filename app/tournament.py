import json
import time
import requests
from typing import List, Dict, Any, Optional

from .config import (
    OLLAMA_URL,
    PRIMARY_AI_MODEL,
    FALLBACK_AI_MODEL,
    GEMINI_API_KEY,
    MAX_CLIPS_PER_SOURCE,
    MIN_CLIP_QUALITY_SCORE,
    MIN_CLIP_SECONDS,
    MAX_CLIP_SECONDS,
)
from .db import execute, now

WEIGHTS = {
    "entertainment": 0.25,
    "visual_excitement": 0.20,
    "humor_surprise": 0.20,
    "opening_hook": 0.15,
    "complete_story": 0.10,
    "audio_quality": 0.10,
}

TOURNAMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "entertainment": {"type": "integer"},
        "visual_excitement": {"type": "integer"},
        "humor_surprise": {"type": "integer"},
        "opening_hook": {"type": "integer"},
        "complete_story": {"type": "integer"},
        "audio_quality": {"type": "integer"},
        "verdict": {"type": "string", "enum": ["winner", "contender", "eliminated"]},
        "explanation": {"type": "string"},
        "hook_text": {"type": "string"},
        "trim_start_sec": {"type": "number"},
        "extend_end_sec": {"type": "number"},
    },
    "required": [
        "entertainment",
        "visual_excitement",
        "humor_surprise",
        "opening_hook",
        "complete_story",
        "audio_quality",
        "verdict",
        "explanation",
        "hook_text",
    ],
}

_OLLAMA_CACHE = {"ts": 0.0, "online": False, "models": []}


def _get_ollama_models(ttl: float = 60.0) -> List[str]:
    now_t = time.time()
    if now_t - _OLLAMA_CACHE["ts"] < ttl:
        return _OLLAMA_CACHE["models"] if _OLLAMA_CACHE["online"] else []
    try:
        res = requests.get(OLLAMA_URL.replace("/api/generate", "/api/tags"), timeout=1.5)
        if res.status_code == 200:
            models = [m.get("name", "") for m in res.json().get("models", []) if m.get("name")]
            _OLLAMA_CACHE.update({"ts": now_t, "online": True, "models": models})
            return models
    except Exception:
        pass
    _OLLAMA_CACHE.update({"ts": now_t, "online": False, "models": []})
    return []


def resolve_ollama_model() -> Optional[str]:
    models = _get_ollama_models()
    if not models:
        return None
    for pref in ("qwen2.5:3b", "llama3.2:3b", PRIMARY_AI_MODEL, FALLBACK_AI_MODEL, "qwen2.5:7b", "qwen2.5-coder:7b"):
        if pref in models:
            return pref
    return models[0]


def _clamp_score(val: Any, default: float = 55.0) -> float:
    try:
        return max(0.0, min(100.0, float(val)))
    except (TypeError, ValueError):
        return default


def _evaluate_with_gemini(candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Optional Gemini Developer API evaluation if GEMINI_API_KEY is configured."""
    if not GEMINI_API_KEY:
        return None

    sig = candidate.get("signals", {})
    pre_ctx = str(candidate.get("pre_context", "") or "")[-350:]
    post_ctx = str(candidate.get("post_context", "") or "")[:350:]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = f"""
You are an elite viral short-form video editor judging a candidate clip (up to 180 seconds allowed when the story needs context).
Be strict: a clip with missing context, an abrupt start, filler driving/walking, or no payoff must be "eliminated".

CLIP DURATION: {candidate.get('duration')}s
CONTEXT RIGHT BEFORE CLIP: "{pre_ctx}"
CANDIDATE TRANSCRIPT:
"{candidate.get('transcript', '')[:1400]}"
CONTEXT RIGHT AFTER CLIP: "{post_ctx}"
SIGNAL METRICS: Audio={sig.get('audio', 0)}/100, Visual={sig.get('visual', 0)}/100, Speech={sig.get('speech', 0)}/100, Hook={sig.get('hook', 0)}/100, Payoff={sig.get('payoff', 0)}/100

Score each criterion 0-100:
- entertainment, visual_excitement, humor_surprise, opening_hook, complete_story (beginning+buildup+payoff+natural ending), audio_quality
Provide:
- verdict: "winner" | "contender" | "eliminated"
- explanation: 1 specific sentence citing Beginning, Payoff, and Ending of this clip
- hook_text: short 5-9 word on-screen hook overlay tailored to this exact moment
- trim_start_sec: seconds to shift start (-25 to +15; negative pulls earlier for missing setup)
- extend_end_sec: seconds to shift end (-15 to +35; positive extends for full payoff/reaction)
""".strip()
    try:
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"response_mime_type": "application/json"}
        }
        res = requests.post(url, json=payload, timeout=20)
        if res.status_code == 200:
            text = res.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
    except Exception as e:
        print(f"[Tournament] Gemini review skipped/failed: {e}")
    return None


def _evaluate_with_ollama(candidate: Dict[str, Any], model_name: str) -> Optional[Dict[str, Any]]:
    """Local Ollama evaluation using strict JSON schema and no numeric anchoring."""
    if not model_name:
        return None
    sig = candidate.get("signals", {})
    pre_ctx = str(candidate.get("pre_context", "") or "")[-350:]
    post_ctx = str(candidate.get("post_context", "") or "")[:350:]
    prompt = f"""
You are a senior short-form video editor picking ONLY complete, engaging stories (up to 180 seconds allowed when context requires it).
Be strict: if a clip starts mid-conversation without context, is mostly driving/waiting/filler, or cuts off before the payoff, mark it "eliminated" (< 55).

DURATION: {candidate.get('duration')} seconds
TELEMETRY:
- Audio reaction energy: {sig.get('audio', 0)}/100
- Visual motion/action: {sig.get('visual', 0)}/100
- Speech reaction intensity: {sig.get('speech', 0)}/100
- Rule hook strength: {sig.get('hook', 0)}/100
- Ending completeness: {sig.get('payoff', 0)}/100

CONTEXT BEFORE CLIP: "{pre_ctx}"
TRANSCRIPT:
"{candidate.get('transcript', '')[:1300]}"
CONTEXT AFTER CLIP: "{post_ctx}"

Scoring rubric (use full 0-100 range):
- entertainment (0-100): Would a stranger stop scrolling and watch to the end?
- visual_excitement (0-100): Action, stunts, chaos, or intense gameplay implied + visual telemetry.
- humor_surprise (0-100): Unexpected twist, comedy, shock, or genuine streamer reaction.
- opening_hook (0-100): Clear beginning + immediate curiosity or tension?
- complete_story (0-100): Beginning context + build-up + satisfying payoff + natural ending?
- audio_quality (0-100): Clear speech, strong reaction energy, minimal dead air.

Also return:
- verdict: "winner" (complete & viral-worthy), "contender" (usable), or "eliminated" (incomplete/boring)
- explanation: One specific sentence covering Beginning, Payoff, and Ending.
- hook_text: A punchy 5-10 word curiosity hook specifically for this clip.
- trim_start_sec: Number from -25 to 15 (negative pulls start earlier to include missing context; positive trims dead intro).
- extend_end_sec: Number from -15 to 35 (positive keeps the full payoff/reaction).
""".strip()
    try:
        res = requests.post(
            OLLAMA_URL,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "format": TOURNAMENT_SCHEMA,
                "keep_alive": "10m",
                "options": {"temperature": 0.25, "num_predict": 220}
            },
            timeout=45
        )
        if res.status_code == 200:
            raw = res.json().get("response", "").strip()
            data = json.loads(raw)
            if isinstance(data, dict) and str(data.get("explanation", "")).strip():
                return data
    except Exception as e:
        print(f"[Tournament] Ollama ({model_name}) evaluation skipped: {e}")
    return None


def _rule_based_tournament_eval(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic multi-signal evaluator when no LLM is reachable."""
    sig = candidate.get("signals", {})
    v_score = float(sig.get("visual", 25.0))
    a_score = float(sig.get("audio", 25.0))
    s_score = float(sig.get("speech", 30.0))
    arc_score = float(sig.get("arc", 40.0))
    hook_s = float(sig.get("hook", 40.0))
    payoff_s = float(sig.get("payoff", 45.0))

    entertainment = min(100.0, (v_score * 0.35) + (a_score * 0.30) + (s_score * 0.35))
    visual_excitement = v_score
    humor_surprise = min(100.0, (a_score * 0.50) + (s_score * 0.50))
    opening_hook = hook_s
    complete_story = min(100.0, (arc_score * 0.55) + (payoff_s * 0.45))
    audio_quality = min(100.0, 30.0 + (a_score * 0.70))

    total = (
        entertainment * WEIGHTS["entertainment"] +
        visual_excitement * WEIGHTS["visual_excitement"] +
        humor_surprise * WEIGHTS["humor_surprise"] +
        opening_hook * WEIGHTS["opening_hook"] +
        complete_story * WEIGHTS["complete_story"] +
        audio_quality * WEIGHTS["audio_quality"]
    )

    verdict = "winner" if total >= 68.0 else ("contender" if total >= 54.0 else "eliminated")
    ev = candidate.get("evidence", {})
    explanation = (
        f"Multi-signal highlight ({ev.get('audio_spikes_count', 0)} audio peaks, "
        f"{ev.get('high_motion_events', 0)} action bursts, "
        f"{ev.get('speech_reactions', 0)} reaction lines)."
    )

    return {
        "entertainment": round(entertainment, 1),
        "visual_excitement": round(visual_excitement, 1),
        "humor_surprise": round(humor_surprise, 1),
        "opening_hook": round(opening_hook, 1),
        "complete_story": round(complete_story, 1),
        "audio_quality": round(audio_quality, 1),
        "total_score": round(total, 1),
        "verdict": verdict,
        "explanation": explanation,
        "hook_text": "",
    }


def run_clip_tournament(
    candidates: List[Dict[str, Any]],
    job_id: int = 0,
    top_n: Optional[int] = None,
    segs: Optional[List[Dict[str, Any]]] = None,
    total_duration: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Executes the ClipForge Pro AI Tournament:
      1. Evaluates candidates with Gemini -> local Ollama -> multi-signal rules
      2. Blends LLM editorial score (65%) with objective signal telemetry (35%)
      3. Applies bounded LLM start/end trim adjustments
      4. Eliminates weak/rejected candidates and enforces quality threshold
      5. Deduplicates and returns top non-overlapping winners up to top_n
    """
    now_ts = now()
    ollama_model = resolve_ollama_model()
    if ollama_model:
        print(f"[Tournament] Using local Ollama model: {ollama_model}")

    tournament_results: List[Dict[str, Any]] = []

    for cand in candidates:
        used_llm = False
        ai_provider = "deterministic_fallback"
        eval_data = _evaluate_with_gemini(cand)
        if eval_data:
            used_llm = True
            ai_provider = "gemini:gemini-2.0-flash"
        elif ollama_model:
            eval_data = _evaluate_with_ollama(cand, ollama_model)
            if eval_data:
                used_llm = True
                ai_provider = f"ollama:{ollama_model}"

        if not eval_data:
            eval_data = _rule_based_tournament_eval(cand)
            ai_provider = "deterministic_fallback"

        c_ent = _clamp_score(eval_data.get("entertainment"), 55.0)
        c_vis = _clamp_score(eval_data.get("visual_excitement"), 50.0)
        c_hum = _clamp_score(eval_data.get("humor_surprise"), 50.0)
        c_hook = _clamp_score(eval_data.get("opening_hook"), 50.0)
        c_story = _clamp_score(eval_data.get("complete_story"), 55.0)
        c_aud = _clamp_score(eval_data.get("audio_quality"), 55.0)

        llm_total = (
            c_ent * WEIGHTS["entertainment"] +
            c_vis * WEIGHTS["visual_excitement"] +
            c_hum * WEIGHTS["humor_surprise"] +
            c_hook * WEIGHTS["opening_hook"] +
            c_story * WEIGHTS["complete_story"] +
            c_aud * WEIGHTS["audio_quality"]
        )

        # Anchor LLM scores with objective multimodal telemetry so empty moments don't inflate.
        signal_score = float(cand.get("initial_score", llm_total))
        total = round((llm_total * 0.65 + signal_score * 0.35) if used_llm else llm_total, 1)

        llm_verdict = str(eval_data.get("verdict", "")).lower()
        if llm_verdict == "eliminated" or total < 52.0:
            verdict = "eliminated"
        elif total >= 70.0 and llm_verdict != "contender":
            verdict = "winner"
        elif total >= MIN_CLIP_QUALITY_SCORE:
            verdict = "contender"
        else:
            verdict = "eliminated"

        explanation = str(eval_data.get("explanation", "Multi-signal highlight")).strip()
        hook_text = str(eval_data.get("hook_text", "")).strip()

        orig_start = float(cand["start"])
        orig_end = float(cand["end"])
        trim_s = max(-25.0, min(15.0, float(eval_data.get("trim_start_sec", 0.0) or 0.0)))
        ext_e = max(-15.0, min(35.0, float(eval_data.get("extend_end_sec", 0.0) or 0.0)))

        opt_start = max(0.0, orig_start + trim_s)
        opt_end = max(opt_start + max(8.0, float(MIN_CLIP_SECONDS)), orig_end + ext_e)
        if total_duration > 0:
            opt_end = min(float(total_duration), opt_end)
        if opt_end - opt_start > float(MAX_CLIP_SECONDS):
            opt_end = opt_start + float(MAX_CLIP_SECONDS)

        # Prevent LLM trim/extend from pulling bounds across a hard scene break.
        sb_list = cand.get("scene_breaks") or []
        for b in sb_list:
            if opt_start < b < orig_start - 0.25:
                opt_start = b + 0.10
            if orig_end + 0.25 < b < opt_end:
                opt_end = b - 0.10

        if segs:
            from .signals.fusion import snap_bounds_to_speech
            from .content_gate import evaluate_and_repair_content
            opt_start, opt_end = snap_bounds_to_speech(
                opt_start,
                opt_end,
                segs,
                total_duration,
                min_len=max(8.0, float(MIN_CLIP_SECONDS)),
                max_len=float(MAX_CLIP_SECONDS),
            )
            breaks_inside = len([b for b in sb_list if opt_start + 1.5 < b < opt_end - 1.5])
            gate = evaluate_and_repair_content(
                opt_start,
                opt_end,
                segs,
                total_duration,
                tournament_data={
                    "entertainment": c_ent,
                    "opening_hook": c_hook,
                    "complete_story": c_story,
                    "explanation": explanation,
                    "scene_breaks_inside": breaks_inside,
                },
                min_len=max(8.0, float(MIN_CLIP_SECONDS)),
                max_len=float(MAX_CLIP_SECONDS),
            )
            opt_start, opt_end = gate["start"], gate["end"]
            cand["content_gate"] = gate
            if not gate["passed"]:
                verdict = "eliminated"
                total = min(total, 54.0)
                reasons_str = "; ".join(gate["rejection_reasons"])
                explanation = f"{explanation} [Content Gate Rejected: {reasons_str}]".strip()

        cand["optimized_start"] = round(opt_start, 2)
        cand["optimized_end"] = round(opt_end, 2)
        cand["final_score"] = total
        cand["ai_provider"] = ai_provider
        cand["tournament"] = {
            "entertainment": round(c_ent, 1),
            "visual_excitement": round(c_vis, 1),
            "humor_surprise": round(c_hum, 1),
            "opening_hook": round(c_hook, 1),
            "complete_story": round(c_story, 1),
            "audio_quality": round(c_aud, 1),
            "total_score": total,
            "verdict": verdict,
            "explanation": explanation,
            "ai_provider": ai_provider,
        }
        if hook_text:
            cand["review"] = {
                "verdict": verdict,
                "alternative_hooks": [hook_text],
            }

        execute(
            '''
            INSERT INTO tournament_rounds
            (job_id, candidate_id, title, score_entertainment, score_visual, score_humor, score_hook, score_story, score_audio, total_score, verdict, evidence, explanation, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                job_id,
                cand["id"],
                cand["title"],
                round(c_ent, 1),
                round(c_vis, 1),
                round(c_hum, 1),
                round(c_hook, 1),
                round(c_story, 1),
                round(c_aud, 1),
                total,
                verdict,
                json.dumps(cand.get("evidence", {})),
                explanation,
                now_ts,
            ),
        )
        tournament_results.append(cand)

    tournament_results.sort(key=lambda x: x["final_score"], reverse=True)

    # Filter out eliminated clips; do not force weak eliminated clips through.
    passing = [c for c in tournament_results if c["tournament"]["verdict"] != "eliminated"]

    limit = top_n if top_n is not None else (MAX_CLIPS_PER_SOURCE if MAX_CLIPS_PER_SOURCE > 0 else None)

    winners: List[Dict[str, Any]] = []
    for cand in passing:
        c_start = cand["optimized_start"]
        c_end = cand["optimized_end"]
        is_dup = False

        for w in winners:
            w_start = w["optimized_start"]
            w_end = w["optimized_end"]
            inter = max(0.0, min(c_end, w_end) - max(c_start, w_start))
            if inter > 0.25 * min(c_end - c_start, w_end - w_start):
                is_dup = True
                break

        if not is_dup:
            winners.append(cand)

        if limit is not None and len(winners) >= limit:
            break

    return winners
