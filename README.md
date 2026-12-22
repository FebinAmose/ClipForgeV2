# ClipForge Local V2 — Vexryn Gaming Content Factory

Local-first multi-channel Vexryn gaming video production, clipping, and scheduling dashboard.

## Included
- **Multi-Channel Vexryn Support:** Manage multiple YouTube channels with independent OAuth tokens, scheduling, and duplicate-upload prevention.
- **Mode A (9:16 YouTube Shorts / Reels):** Multi-signal clip detection, AI tournament ranking, facecam split/PiP layouts, word-level ASS subtitles, and QC verification.
- **Mode B (16:9 Full-Length Missions):** Manual timestamp or AI-assisted mission boundary extraction, multi-segment stitching, stream-copy when safe, optional 16:9 subtitles, watermark, and loudnorm.
- **Publishing & Analytics:** Chunked resumable YouTube uploads, Instagram/Facebook Reels support for Shorts, persistent SQLite scheduling, and per-channel analytics.

## Windows
1. Install Python 3.11+ and FFmpeg.
2. Run `setup.bat` (creates `.venv` and installs `requirements.txt`).
3. Connect YouTube OAuth via the dashboard (`📺 Channels` → `🔗 Connect YT`) or `connect_vexryn.bat [channel_slug]`.
4. Run `start.bat` and open `http://127.0.0.1:8000`.
5. Run `diagnose.bat` to verify FFmpeg, Python packages, hardware encoder, and active channels.
