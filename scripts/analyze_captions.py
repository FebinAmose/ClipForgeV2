import re
import json

def parse_vtt(path):
    with open(path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # regex for VTT cue timing: 00:00:00.000 --> 00:00:00.000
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
                # remove html tags like <c> </c>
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
print(f"Total cues parsed: {len(cues)}")
if cues:
    print(f"Time range: {cues[0]['start']}s to {cues[-1]['end']}s ({cues[-1]['end']/3600:.1f} hours)")

# Deduplicate repeating rolling lines in youtube auto-subs
deduped = []
last_text = ""
for c in cues:
    t = c['text']
    if t != last_text:
        deduped.append(c)
        last_text = t

print(f"Deduped cues: {len(deduped)}")

# Let's search for hype / peak phrases
keywords = [
    'gta', 'police', 'cop', 'busted', 'wasted', 'mission', 'heist', 'lucia', 'jason',
    'oh my god', 'what the f', 'no way', 'holy', 'scream', 'help', 'run', 'shoot',
    'gun', 'money', 'car', 'fast', 'die', 'dead', 'bro', 'chat', 'look at this'
]

# Bin into 60s windows and score density
from collections import defaultdict
window_scores = defaultdict(lambda: {'score': 0, 'keywords': defaultdict(int), 'texts': []})

for c in deduped:
    w = int(c['start'] // 60) * 60
    t_lower = c['text'].lower()
    score = 0
    for kw in keywords:
        if kw in t_lower:
            score += 1
            window_scores[w]['keywords'][kw] += 1
    # Check for ALL CAPS (screaming)
    words = c['text'].split()
    caps = [w for w in words if w.isupper() and len(w) > 1]
    if len(caps) >= 2:
        score += 2
    
    if score > 0:
        window_scores[w]['score'] += score
        window_scores[w]['texts'].append(c['text'])

sorted_windows = sorted(window_scores.items(), key=lambda x: x[1]['score'], reverse=True)
print("\nTop 15 excitement windows (by 60s window start):")
for w, d in sorted_windows[:20]:
    hrs = int(w // 3600)
    mins = int((w % 3600) // 60)
    print(f"{hrs:02d}:{mins:02d}:00 ({w}s) | Score: {d['score']} | Sample: {' '.join(d['texts'][:3])[:100]}...")
