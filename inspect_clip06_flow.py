import re

with open('data/foltyn_myths_captions.en.vtt', 'r', encoding='utf-8') as f:
    text = f.read()

lines = text.splitlines()
pattern = re.compile(r'(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})\s*-->\s*(\d{2}:)?(\d{2}):(\d{2})\.(\d{3})')
def to_secs(h, m, s, ms):
    h = int(h[:-1]) if h else 0
    return h * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

cues = []
cur_start = None
cur_end = None
buf = []
for line in lines:
    line = line.strip()
    m = pattern.search(line)
    if m:
        if cur_start is not None and buf:
            clean = re.sub(r'<[^>]+>', '', ' '.join(buf)).strip()
            if clean:
                cues.append({'start': cur_start, 'end': cur_end, 'text': clean})
            buf = []
        g = m.groups()
        cur_start = to_secs(g[0], g[1], g[2], g[3])
        cur_end = to_secs(g[4], g[5], g[6], g[7])
    elif cur_start is not None and line and not line.isdigit():
        buf.append(line)

# Let's inspect 810s to 925s
sub = [c for c in cues if 810 <= c['start'] <= 925]
print(f"=== Car Flipping Myth Full Flow (810s - 925s) ===")
last = ""
for c in sub:
    if c['text'] != last:
        print(f"[{c['start']:.1f}s - {c['end']:.1f}s] {c['text']}")
        last = c['text']
