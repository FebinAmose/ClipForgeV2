import cv2
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
debug_dir = BASE / 'data' / 'debug' if (BASE / 'data' / 'debug').exists() else BASE / 'data'

old_top = cv2.imread(str(debug_dir / 'comparison_old_top.jpg'))
new_top = cv2.imread(str(debug_dir / 'comparison_new_top.jpg'))

print("Old top (from speed_gta6_clips/speed_clip_01.mp4):")
print("  Dimensions:", old_top.shape)

print("New top (from speed_curated_clips/speed_clip_02.mp4):")
print("  Dimensions:", new_top.shape)

# Let's inspect what is in the old clip 01 top:
# Where was it cropped from in the original stream?
# Also what was the original stream for speed_gta6_clips?
# In previous session summary:
# "Processed all 24 hours of IShowSpeed stream (https://www.youtube.com/watch?v=qSyo5d-dVzA)"
# WAIT! Look at the YouTube URLs:
# Old stream URL: https://www.youtube.com/watch?v=qSyo5d-dVzA
# New stream URL: https://www.youtube.com/watch?v=hwSg39yIBGU
