import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.db import init_db, get_channel, get_channels
from app.providers import connect_channel_youtube_oauth


def authenticate_channel(channel_key: str):
    init_db()
    slug = "vexryn_gta6" if channel_key.lower() == "vexryn" else channel_key.strip()
    ch = get_channel(slug)
    channel_name = ch["name"] if ch else slug
    print("=" * 65)
    print(f"  CONNECTING YOUTUBE FOR: {channel_name.upper()} ({slug})")
    print("=" * 65)
    result = connect_channel_youtube_oauth(slug)
    print(f"  SUCCESS! {channel_name} connected (YouTube ID: {result.get('youtube_channel_id') or 'verified'})")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Connect a Vexryn YouTube channel via OAuth.")
    parser.add_argument("channel", nargs="?", default="vexryn_gta6", help="Channel slug (e.g. vexryn_gta6)")
    args = parser.parse_args()
    authenticate_channel(args.channel)
