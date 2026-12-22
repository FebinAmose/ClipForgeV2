import re
import json

def parse_vtt(path):
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    pattern = re.compile(r'(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})')
    lines = content.splitlines()
    cues = []
    current_start = None
    current_end = None
    text_buffer = []
    def to_secs(h, m, s, ms):
        h = int(h[:-1]) if h else 0
        return h * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    for line in lines:
        line = line.strip()
        m = pattern.search(line)
        if m:
            if current_start is not None and text_buffer:
                clean_text = ' '.join(text_buffer)
                clean_text = re.sub(r'<[^>]+>', '', clean_text).strip()
                if clean_text:
                    cues.append({'start': current_start, 'end': current_end, 'text': clean_text})
                text_buffer = []
            g = m.groups()
            current_start = to_secs(g[0], g[1], g[2], g[3])
            current_end = to_secs(g[4], g[5], g[6], g[7])
        elif current_start is not None:
            if line and not line.isdigit():
                text_buffer.append(line)
    if current_start is not None and text_buffer:
        clean_text = re.sub(r'<[^>]+>', '', ' '.join(text_buffer)).strip()
        if clean_text:
            cues.append({'start': current_start, 'end': current_end, 'text': clean_text})
    return cues

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
vtt_file = BASE_DIR / 'data' / 'speed_stream_captions.en.vtt'
if not vtt_file.exists():
    vtt_file = BASE_DIR / 'data' / 'debug' / 'speed_stream_captions.en.vtt'

cues = parse_vtt(str(vtt_file))

def find_precise_boundary(start_approx, duration, title):
    # Search within [start_approx - 30, start_approx + duration + 30]
    target_end_approx = start_approx + duration
    
    # Clean cues in window
    window = [c for c in cues if start_approx - 20 <= c['start'] <= target_end_approx + 40]
    
    # We want start to begin at the start of a clear sentence or line
    best_start = start_approx
    for c in window:
        if c['start'] >= start_approx - 5:
            best_start = c['start']
            break
            
    # We want end to conclude cleanly after target duration at a sentence stop or pause
    best_end = best_start + duration
    for c in window:
        if c['end'] >= target_end_approx - 5:
            # check if punctuation or clean break
            text = c['text'].strip()
            best_end = c['end']
            if text.endswith(('.', '!', '?', '"')):
                break
            if c['end'] >= target_end_approx + 15:
                break
                
    actual_dur = round(best_end - best_start, 1)
    return {
        'title': title,
        'start': round(best_start, 1),
        'end': round(best_end, 1),
        'duration': actual_dur,
    }

# 16 High-impact segments:
# Extended clips (2-3 min, 120s - 175s) for full story/heist missions
# Punchy clips (40s - 65s) for hilarious rages, crashes, NPC interactions

candidate_definitions = [
    # 1. Opening hype / first mission panic (Extended story ~145s)
    (1450, 140, "Speed Tries To Reason With GTA 6 Cops! 😂", "extended"),
    # 2. Car engine dies & Speed loses his mind (Punchy ~55s)
    (7200, 55, "Speed's Engine Dies at the WORST Time! 💀", "punchy"),
    # 3. Police chase & dangerous outfit in GTA 6 (Punchy ~60s)
    (11240, 58, "Speed Gets Stalked by Cops in GTA 6! 🚨", "punchy"),
    # 4. Massive stream milestone & chat roast (Punchy ~50s)
    (1560, 48, "Speed Celebrates Too Early in GTA 6! 🏆", "punchy"),
    # 5. The $63 Million Big Heist Briefing with Jason & Lucia (Extended story ~160s)
    (27120, 155, "The $63 MILLION GTA 6 Heist Mission Begins! 💰", "extended"),
    # 6. 'Watch your feet!' Intense shootout in the vault room (Punchy ~60s)
    (28000, 62, "Speed Trapped in Chaotic Gunfight! 🔥", "punchy"),
    # 7. Speed discovering the hypercar & reaction (Extended story ~135s)
    (34420, 130, "Speed Tests the Most Expensive Car in GTA 6! 🏎️", "extended"),
    # 8. Speed needing gum to stay awake & fighting NPCs (Punchy ~55s)
    (37550, 55, "Speed Tries Staying Awake After 10 Hours of GTA 6! 😴", "punchy"),
    # 9. Change of Plans: Infiltrating the Vault (Extended story ~150s)
    (51480, 145, "Change of Plans: Speed Breaks Into the Vault! 🚨", "extended"),
    # 10. NPC takes Snapmatic photo & Speed confronts him (Punchy ~55s)
    (57250, 55, "Speed Catches NPC Taking Photos of Him! 📸", "punchy"),
    # 11. 18 Hours In: 'I Swear on My Life I'm Not Sleeping!' (Punchy ~58s)
    (67760, 58, "Speed Loses His Sanity After 18 Hours of GTA 6! 😱", "punchy"),
    # 12. Dre Launch Party Shootout (Extended story ~155s)
    (69140, 150, "Speed Gets Ambushed at the VIP Launch Party! 💥", "extended"),
    # 13. Can Speed beat GTA 6 with ZERO sleep? (Punchy ~60s)
    (72350, 60, "Speed's Zero Sleep Challenge in GTA 6! ⚡", "punchy"),
    # 14. Speed finds millions in secret loot (Extended story ~140s)
    (79080, 135, "Speed Escapes 5 Stars With Secret Loot! 💎", "extended"),
    # 15. Speed learning to drift & raging at chat controls (Punchy ~50s)
    (82040, 52, "Speed Asks Chat How to Drift and Instantly Crashes! 🚗", "punchy"),
    # 16. Final Mission Climax: 24 Hours Completed! (Extended story ~165s)
    (83460, 160, "Speed Finishes the Insane 24-Hour GTA 6 Marathon! 👑", "extended"),
]

refined_clips = []
for start, dur, title, ctype in candidate_definitions:
    clip_info = find_precise_boundary(start, dur, title)
    clip_info['type'] = ctype
    refined_clips.append(clip_info)

out_json = BASE_DIR / 'data' / 'selected_speed_clips.json'
if not out_json.parent.exists():
    out_json = BASE_DIR / 'data' / 'debug' / 'selected_speed_clips.json'

with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(refined_clips, f, indent=2)

print(f"Generated {len(refined_clips)} selected clips:")
for i, c in enumerate(refined_clips, 1):
    h = int(c['start'] // 3600)
    m = int((c['start'] % 3600) // 60)
    s = int(c['start'] % 60)
    print(f"{i:02d}. [{c['type'].upper():8}] {h:02d}:{m:02d}:{s:02d} ({c['duration']}s) - {c['title']}")
