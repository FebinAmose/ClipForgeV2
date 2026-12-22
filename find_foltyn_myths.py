import re

with open('data/foltyn_myths_captions.en.vtt', 'r', encoding='utf-8') as f:
    text = f.read()

pattern = re.compile(r'(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})')
lines = text.splitlines()

cues = []
current_start = None
current_end = None
buf = []

def to_secs(h, m, s, ms):
    h = int(h[:-1]) if h else 0
    return h * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

for line in lines:
    line = line.strip()
    m = pattern.search(line)
    if m:
        if current_start is not None and buf:
            clean = re.sub(r'<[^>]+>', '', ' '.join(buf)).strip()
            if clean:
                cues.append({'start': current_start, 'end': current_end, 'text': clean})
            buf = []
        g = m.groups()
        current_start = to_secs(g[0], g[1], g[2], g[3])
        current_end = to_secs(g[4], g[5], g[6], g[7])
    elif current_start is not None and line and not line.isdigit():
        buf.append(line)

# Deduplicate
deduped = []
last = ""
for c in cues:
    if c['text'] != last:
        deduped.append(c)
        last = c['text']

print(f"Total cues: {len(deduped)}")

# Let's search for "myth" occurrences or test setups
for i, c in enumerate(deduped):
    t = c['text'].lower()
    if 'myth' in t or 'busted' in t or 'confirmed' in t or 'number' in t:
        print(f"[{c['start']:.1f}s - {c['end']:.1f}s] {c['text']}")
