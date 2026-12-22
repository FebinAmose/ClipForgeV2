import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
frame_path = BASE / 'data' / 'debug_frame.png'
if not frame_path.exists():
    frame_path = BASE / 'data' / 'debug' / 'debug_frame.png'

img = cv2.imread(str(frame_path))
h, w, _ = img.shape
print(f"Frame shape: {w}x{h}")

# Load Haar cascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 4)

print(f"Detected {len(faces)} face(s):")
for (x, y, fw, fh) in faces:
    print(f"Face at x={x}, y={y}, w={fw}, h={fh} (rel: x={x/w:.2f}, y={y/h:.2f}, w={fw/w:.2f}, h={fh/h:.2f})")

# Let's also inspect multiple frames at 10s, 30s, 60s, 90s across source_clip_01 to see where Speed is
