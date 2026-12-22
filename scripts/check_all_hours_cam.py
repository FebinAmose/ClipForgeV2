import cv2
import yt_dlp
import subprocess
from pathlib import Path

# Let's extract 1 frame at hour 1, hour 5, hour 10, hour 15, hour 20 from YouTube directly
URL = "https://www.youtube.com/watch?v=hwSg39yIBGU"
ydl_opts = {'format': 'bestvideo[height<=720]/best', 'quiet': True}
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(URL, download=False)
    v_url = info['url'] if 'url' in info else info['requested_formats'][0]['url']

test_times = [
    (1800, "0.5h"),
    (14400, "4h"),
    (27000, "7.5h"),
    (54000, "15h"),
    (75000, "20.8h")
]

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

for sec, label in test_times:
    out_img = f"c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/stream_sample_{label}.jpg"
    cmd = ["ffmpeg", "-y", "-ss", str(sec), "-i", v_url, "-vframes", "1", out_img]
    subprocess.run(cmd, capture_output=True)
    img = cv2.imread(out_img)
    if img is not None:
        h, w, _ = img.shape
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        print(f"\nTime {label} ({sec}s) - Resolution {w}x{h}:")
        for (x, y, fw, fh) in faces:
            print(f"  Face at x={x}, y={y}, w={fw}, h={fh} | Rel: x={x/w:.2f}, y={y/h:.2f}, w={fw/w:.2f}, h={fh/h:.2f}")
