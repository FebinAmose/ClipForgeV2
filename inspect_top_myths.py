with open('data/foltyn_myths_captions.en.vtt', 'r', encoding='utf-8') as f:
    text = f.read()

import re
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

# Let's inspect 590s - 622s (Riding Alligators in GTA 6)
sub_alligator = [c for c in cues if 590 <= c['start'] <= 622]
print("=== Alligator Myth (590s - 622s) ===")
for c in sub_alligator:
    print(f"[{c['start']:.1f} - {c['end']:.1f}] {c['text']}")

# Also inspect Selfie with Strangers (269s - 326s)
sub_selfie = [c for c in cues if 269 <= c['start'] <= 326]
print("\n=== Selfie with Strangers (269s - 326s) ===")
for c in sub_selfie:
    print(f"[{c['start']:.1f} - {c['end']:.1f}] {c['text']}")
