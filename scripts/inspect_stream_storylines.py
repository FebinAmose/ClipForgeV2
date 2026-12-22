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

# Target: 16-20 high quality clips spread across the 24 hours
# Mix of:
# - Punchy clips: 40s - 65s
# - Extended story clips: 120s - 180s (2 to 3 minutes)

# Let's inspect specific sections across the entire stream:
# 1. Start / Opening gameplay (0h - 2h)
# 2. First major heist / heist prep (2h - 5h)
# 3. Andrea, Kareem, Nicole, Jason, Lucia heist briefing (7h - 8h)
# 4. Vault mission & car chase (9h - 11h)
# 5. Massive bank / vault run (14h - 16h)
# 6. Streamer delirium / intense moments (18h - 20h)
# 7. Climax & high-stakes missions (21h - 23.5h)

ranges_to_inspect = [
    ("Start Intro & First Encounter", 1400, 1800),
    ("Engine dead & car rage", 7100, 7500),
    ("Cop chase & escape", 11200, 11600),
    ("Amazing discovery & chat rage", 23100, 23500),
    ("Heist Refresher & Planning (Jason/Lucia)", 27100, 27500),
    ("Watch your feet / intense room", 27900, 28300),
    ("Symphfa money & heist deal", 34400, 34800),
    ("Speed yapping & NPC fight", 37500, 37900),
    ("Change of plans: We going to the vault!", 51400, 51800),
    ("Snapmatic & NPC encounter", 57200, 57600),
    ("Sleep deprivation & swear to god", 67700, 68100),
    ("Dre & Launch Party shootout", 69100, 69600),
    ("Beating GTA without sleeping challenge", 72300, 72700),
    ("Valuable loot discovery", 79000, 79400),
    ("Why do you have three guns?!", 82000, 82400),
    ("Final stretch / end game push", 83400, 83800),
]

output_segments = []

for label, s_start, s_end in ranges_to_inspect:
    sub = [c for c in cues if c['start'] >= s_start and c['end'] <= s_end]
    full_text = " ".join([c['text'] for c in sub])
    # clean multiple spaces
    full_text = re.sub(r'\s+', ' ', full_text)
    print(f"=== {label} ({s_start}s - {s_end}s | {s_start//3600}h {(s_start%3600)//60}m) ===")
    print(full_text[:400] + "...\n")
