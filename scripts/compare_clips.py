import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
debug_dir = BASE / 'data' / 'debug' if (BASE / 'data' / 'debug').exists() else BASE / 'data'

# Load old clip 01 frame vs new clip 02 frame
old_img = cv2.imread(str(debug_dir / 'old_speed_clip_01.jpg'))
new_img = cv2.imread(str(debug_dir / 'new_speed_clip_02.jpg'))

print("Old clip 01 shape:", old_img.shape)
print("New clip 02 shape:", new_img.shape)

# Top 640px is facecam
old_top = old_img[0:640, 0:1080]
new_top = new_img[0:640, 0:1080]

cv2.imwrite(str(debug_dir / 'comparison_old_top.jpg'), old_top)
cv2.imwrite(str(debug_dir / 'comparison_new_top.jpg'), new_top)

print("Saved comparison_old_top.jpg and comparison_new_top.jpg!")

# Also inspect the database / job history to see what facecam_crop was used for speed_gta6_clips/speed_clip_01.mp4!
import sqlite3
conn = sqlite3.connect(str(BASE / 'data' / 'clipforge.sqlite3'))
cur = conn.cursor()
cur.execute("SELECT id, title, video_path FROM clips WHERE video_path LIKE '%speed_gta6_clips%' LIMIT 3")
rows = cur.fetchall()
print("DB clips matching speed_gta6_clips:", rows)

cur.execute("SELECT id, channel_slug, status, meta FROM jobs WHERE channel_slug LIKE '%vexryn%' ORDER BY id DESC LIMIT 5")
job_rows = cur.fetchall()
for j in job_rows:
    print(f"Job {j[0]}: {j[1]} status={j[2]} meta={j[3][:120] if j[3] else ''}")
