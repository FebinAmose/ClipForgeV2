import cv2
import numpy as np

def detect_facecam_crop(video_path: str, duration: float) -> dict:
    """
    Dynamically probes 5 sample frames across the clip to locate Speed's facecam.
    Returns exact pixel bounding box {x, y, w, h} adapted to source resolution.
    """
    cap = cv2.VideoCapture(video_path)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    sample_timestamps = [
        min(duration * 0.15, 10.0),
        min(duration * 0.35, 30.0),
        min(duration * 0.65, 60.0),
        min(duration * 0.85, 90.0)
    ]
    
    detected_faces = []
    
    for t in sample_timestamps:
        frame_num = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        for (x, y, fw, fh) in faces:
            # We want faces that are either in left margin (x < 0.35*w) or right margin (x > 0.65*w)
            center_x = x + fw / 2.0
            center_y = y + fh / 2.0
            detected_faces.append((x, y, fw, fh, center_x / src_w, center_y / src_h))
            
    cap.release()
    
    # Analyze detected face locations
    left_side = [f for f in detected_faces if f[4] < 0.35]
    right_side = [f for f in detected_faces if f[4] > 0.65]
    
    print(f"[Facecam Detector] Detected {len(left_side)} on Left, {len(right_side)} on Right")
    
    if len(left_side) >= len(right_side) and len(left_side) > 0:
        # Cam is on the left!
        avg_cx = np.median([f[4] for f in left_side])
        avg_cy = np.median([f[5] for f in left_side])
        # Box around face: w ~ 0.28*src_w, h ~ 0.38*src_h
        cw = int(src_w * 0.28)
        ch = int(src_h * 0.38)
        cx = max(0, int(avg_cx * src_w - cw / 2.0))
        cy = max(0, int(avg_cy * src_h - ch / 2.0))
        # Ensure it stays within bounds
        cx = min(cx, src_w - cw)
        cy = min(cy, src_h - ch)
        return {"x": cx, "y": cy, "w": cw, "h": ch, "side": "left"}
    elif len(right_side) > 0:
        # Cam is on the right
        avg_cx = np.median([f[4] for f in right_side])
        avg_cy = np.median([f[5] for f in right_side])
        cw = int(src_w * 0.28)
        ch = int(src_h * 0.38)
        cx = max(0, int(avg_cx * src_w - cw / 2.0))
        cy = max(0, int(avg_cy * src_h - ch / 2.0))
        cx = min(cx, src_w - cw)
        cy = min(cy, src_h - ch)
        return {"x": cx, "y": cy, "w": cw, "h": ch, "side": "right"}
    else:
        # Fallback to the known dominant position (Middle-Left: x=0.0 to 0.28, y=0.32 to 0.70)
        return {
            "x": 0,
            "y": int(src_h * 0.32),
            "w": int(src_w * 0.28),
            "h": int(src_h * 0.38),
            "side": "left_default"
        }

# Test on source_clip_01.mp4
test_crop = detect_facecam_crop("c:/Users/febin/OneDrive/Desktop/ClipForgeV2/data/downloads/speed_maxquality_segments/source_clip_01.mp4", 134.2)
print("Detected Crop Box:", test_crop)
