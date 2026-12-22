import os
import sys
import json
import subprocess
import cv2
from pathlib import Path

BASE = Path(r"c:\Users\febin\OneDrive\Desktop\ClipForgeV2")
sys.path.insert(0, str(BASE))

from app.config import DOWNLOADS, OUTPUT
from app.editor import generate_dynamic_ass, render_vertical_clip
from app.pipeline import transcribe

OUT_DIR = OUTPUT / "foltyn_gta6_clips"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR = DOWNLOADS / "foltyn_segments"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# 8 High-Impact Viral Clips spanning Foltyn's top GTA 6 videos
# Strictly adhering to:
# - GTA 6 only (no GTA 5)
# - No external logos
# - High quality (1080x1920 60FPS)
# - Tag Foltyn in first line
# - High engagement hooks
CLIPS_PLAN = [
    {
        "id": 3,
        "video_url": "https://www.youtube.com/watch?v=bFFST0lu-jM",
        "title": "What Happens If You Take A Selfie With Strangers in GTA 6?! 📸",
        "hook": "NEVER TAKE SELFIES WITH NPCS IN GTA 6!",
        "start": 270.0,
        "end": 325.0,
        "duration": 55.0,
        "caption": "@FoltynFamily What happens if you take selfies with random strangers in GTA 6?! 📸💀\n\nFoltyn tests if Vice City NPCs get aggressive!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 4,
        "video_url": "https://www.youtube.com/watch?v=bFFST0lu-jM",
        "title": "Can You Fly A Plane Into Space in GTA 6?! 🚀",
        "hook": "CAN YOU FLY INTO SPACE IN GTA 6?!",
        "start": 10.0,
        "end": 70.0,
        "duration": 60.0,
        "caption": "@FoltynFamily Can you actually fly a plane into outer space in GTA 6?! 🚀😱\n\nFoltyn tests GTA 6 altitude limits!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 5,
        "video_url": "https://www.youtube.com/watch?v=bFFST0lu-jM",
        "title": "Can You Hide In Bushes To Lose 5 Stars in GTA 6?! 🚨",
        "hook": "DOES BUSH HIDING WORK IN GTA 6?!",
        "start": 335.0,
        "end": 418.0,
        "duration": 83.0,
        "caption": "@FoltynFamily Can you hide in bushes to escape the cops in GTA 6?! 🚨🌿\n\nFoltyn tests the brand new GTA 6 police stealth mechanics!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 6,
        "video_url": "https://www.youtube.com/watch?v=bFFST0lu-jM",
        "title": "Can You Push A Flipped Car Back Over in GTA 6?! 🚗",
        "hook": "CAN YOU FLIP CARS WITH HULK STRENGTH?!",
        "start": 810.0,
        "end": 860.0,
        "duration": 50.0,
        "caption": "@FoltynFamily Can Jason use his bare hands to flip a car in GTA 6?! 🚗💥\n\nFoltyn puts GTA 6 vehicle physics to the test!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 7,
        "video_url": "https://www.youtube.com/watch?v=Vp4a1L7KatA",
        "title": "Foltyn Gets Hunted By A Panther In GTA 6! 🐆",
        "hook": "GTA 6 PANTHERS ARE TERRIFYING!",
        "start": 120.0,
        "end": 165.0,
        "duration": 45.0,
        "caption": "@FoltynFamily Watch out for panthers in the GTA 6 Everglades! 🐆💀\n\nFoltyn tests the wild predator mechanics in GTA 6!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 8,
        "video_url": "https://www.youtube.com/watch?v=Vp4a1L7KatA",
        "title": "Foltyn Swims With A Great White Shark In GTA 6! 🦈",
        "hook": "GTA 6 SHARKS DO NOT PLAY AROUND!",
        "start": 210.0,
        "end": 260.0,
        "duration": 50.0,
        "caption": "@FoltynFamily Swimming with Great White Sharks in GTA 6 ocean! 🦈🌊\n\nFoltyn tests underwater attack ragdoll physics!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 9,
        "video_url": "https://www.youtube.com/watch?v=nUl1fdc5k34",
        "title": "Stealing A $5,000,000 Supercar In GTA 6! 🏎️",
        "hook": "HOW TO STEAL MILLIONAIRE SUPERCARS!",
        "start": 180.0,
        "end": 240.0,
        "duration": 60.0,
        "caption": "@FoltynFamily Stealing a 1-of-1 billionaire supercar in GTA 6! 🏎️💰\n\nFoltyn breaks into luxury garages in Vice City!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    },
    {
        "id": 10,
        "video_url": "https://www.youtube.com/watch?v=Cwv3u-4HIMI",
        "title": "Infiltrating The Military Base In GTA 6! 🪖",
        "hook": "BREAKING INTO THE GTA 6 MILITARY BASE!",
        "start": 90.0,
        "end": 150.0,
        "duration": 60.0,
        "caption": "@FoltynFamily Breaking into the military base in GTA 6! 🪖💥\n\nFoltyn tries to steal top secret military hardware!\n\nIG: @realfoltyn\nYT: @FoltynFamily\nTT: @klfoltyn\n\n#GTA6 #Foltyn #Gaming #GTA6Gameplay #Shorts #Viral"
    }
]

with open(BASE / "data" / "foltyn_campaign_clips_plan.json", "w", encoding="utf-8") as f:
    json.dump(CLIPS_PLAN, f, indent=2)

print(f"Saved {len(CLIPS_PLAN)} Foltyn campaign clips plan!")
