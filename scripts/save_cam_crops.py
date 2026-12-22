import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
debug_dir = BASE / 'data' / 'debug' if (BASE / 'data' / 'debug').exists() else BASE / 'data'

for label in ["0.5h", "4h", "7.5h", "15h", "20.8h"]:
    img = cv2.imread(str(debug_dir / f"stream_sample_{label}.jpg"))
    if img is None:
        continue
    h, w, _ = img.shape
    # Left cam area crop
    left_crop = img[int(h*0.30):int(h*0.75), 0:int(w*0.30)]
    cv2.imwrite(str(debug_dir / f"cam_crop_{label}.jpg"), left_crop)

print("Saved cam crops for visual verification!")
