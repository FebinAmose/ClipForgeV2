import cv2
import numpy as np

def detect_speed_cam(video_path: str, duration: float) -> dict:
    """
    Detects Speed's facecam specifically by looking for consistent stream cam faces:
    - Min face size: at least 75x75 pixels (in 1440p) to ignore tiny in-game pedestrians.
    - Speed sits in the webcam window which is either:
      1) Middle-Left (y: 450-1050, x: 0-700)
      2) Top-Right / Middle-Right
    """
    cap = cv2.VideoCapture(video_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 2560
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1440
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    sample_timestamps = [
        min(duration * 0.1, 5.0),
        min(duration * 0.25, 15.0),
        min(duration * 0.5, 30.0),
        min(duration * 0.75, 50.0),
        min(duration * 0.9, 70.0)
    ]
    
    # We collect faces that are >= 70px in height
    left_cams = []
    right_cams = []
    
    for t in sample_timestamps:
        frame_num = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(70, 70))
        for (x, y, fw, fh) in faces:
            cx = (x + fw / 2.0) / src_w
            cy = (y + fh / 2.0) / src_h
            # Check left cam zone (x < 0.28 and y between 0.35 and 0.75)
            if cx < 0.28 and 0.35 <= cy <= 0.75:
                left_cams.append((x, y, fw, fh, cx, cy))
            # Check right cam zone (x > 0.70)
            elif cx > 0.70:
                right_cams.append((x, y, fw, fh, cx, cy))
                
    cap.release()
    
    cw = int(src_w * 0.28)
    ch = int(src_h * 0.38)
    
    if len(right_cams) > len(left_cams) and len(right_cams) >= 2:
        avg_cx = float(np.median([f[4] for f in right_cams]))
        avg_cy = float(np.median([f[5] for f in right_cams]))
        cx = max(0, int(avg_cx * src_w - cw / 2.0))
        cy = max(0, int(avg_cy * src_h - ch / 2.0))
        cx = min(cx, src_w - cw)
        cy = min(cy, src_h - ch)
        print(f"[Cam Detector] Locked on Speed RIGHT cam ({len(right_cams)} hits)")
        return {"x": cx, "y": cy, "w": cw, "h": ch, "side": "right"}
    else:
        # If left cam hits or default
        if len(left_cams) >= 1:
            avg_cy = float(np.median([f[5] for f in left_cams]))
            cy = max(0, int(avg_cy * src_h - ch / 2.0))
            cy = min(cy, src_h - ch)
            print(f"[Cam Detector] Locked on Speed LEFT cam ({len(left_cams)} hits at y={cy})")
            return {"x": 0, "y": cy, "w": cw, "h": ch, "side": "left"}
        else:
            # Solid standard middle-left
            print("[Cam Detector] Standard Left fallback (y=480)")
            return {"x": 0, "y": 480, "w": cw, "h": ch, "side": "left"}

# Test on clip 01, 02, 03
for i in [1, 2, 3]:
    p = f"c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/downloads/speed_maxquality_segments/source_clip_{i:02d}.mp4"
    res = detect_speed_cam(p, 60.0)
    print(f"Clip {i:02d} -> {res}")
