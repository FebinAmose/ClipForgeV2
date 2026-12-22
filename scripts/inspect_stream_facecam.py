import cv2
import subprocess
from pathlib import Path

# Extract frames at 10s, 30s, 60s, 100s
times = [10, 30, 60, 100]
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

for t in times:
    out_p = f"c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/debug_frame_{t}.png"
    cmd = [
        "ffmpeg", "-y", "-ss", str(t),
        "-i", "c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/downloads/speed_maxquality_segments/source_clip_01.mp4",
        "-vframes", "1", out_p
    ]
    subprocess.run(cmd, capture_output=True)
    img = cv2.imread(out_p)
    if img is not None:
        h, w, _ = img.shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        print(f"\n--- Frame at {t}s ({w}x{h}) ---")
        for (x, y, fw, fh) in faces:
            print(f"Face: x={x}, y={y}, w={fw}, h={fh} | rel: x={x/w:.2f}, y={y/h:.2f}, w={fw/w:.2f}, h={fh/h:.2f}")

# Also check rendered output speed_clip_01.mp4 frame to see what actually rendered on top
cmd_rendered = [
    "ffmpeg", "-y", "-ss", "10",
    "-i", "c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/output/speed_curated_clips/speed_clip_01.mp4",
    "-vframes", "1", "c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/debug_rendered_01.png"
]
subprocess.run(cmd_rendered, capture_output=True)
print("\nExtracted frame from speed_clip_01.mp4 for inspection.")
