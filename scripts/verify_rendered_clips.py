import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT_DIR = BASE / "data" / "output" / "speed_curated_clips"
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

for i in range(1, 6):
    clip_p = OUT_DIR / f"speed_clip_{i:02d}.mp4"
    if not clip_p.exists():
        print(f"Clip {i:02d}: Not found")
        continue
    cap = cv2.VideoCapture(str(clip_p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample at 25%, 50%, 75%
    detected_count = 0
    tested = 0
    for pct in [0.25, 0.50, 0.75]:
        fn = int(total_frames * pct)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
        ret, frame = cap.read()
        if ret and frame is not None:
            tested += 1
            top_half = frame[0:640, 0:1080]
            gray = cv2.cvtColor(top_half, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                detected_count += 1
    cap.release()
    print(f"speed_clip_{i:02d}.mp4: Face detected in {detected_count}/{tested} test positions in top cam!")
