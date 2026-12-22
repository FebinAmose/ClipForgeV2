# ClipForgeV2

Local-first, multi-channel gaming video production, AI clipping, and scheduling dashboard built for **Windows 11**.

ClipForgeV2 automates the end-to-end workflow from long-form gaming VODs and YouTube streams to quality-verified **9:16 Vertical Shorts/Reels** (Mode A) and **16:9 Full-Length Mission Videos** (Mode B), with manual approval before publishing.

---

## Key Features

- **Multi-Signal Moment Detection (`app/signals/`):** Combines Whisper word-level transcripts, audio energy/excitement peaks, visual motion/scene-break detection, and speech-boundary snapping.
- **AI Tournament & Content Quality Gate (`app/tournament.py`, `app/content_gate.py`, `app/reviewer.py`):** Ranks story-complete candidates (up to 180s) using local **Ollama** or **Gemini** (with deterministic fallback), rejecting incomplete endings, missing context, and AI score/explanation contradictions.
- **Facecam Detection & Dual-Layout Rendering (`app/facecam.py`, `app/editor.py`):**
  - **Mode A (9:16 Shorts, 1080×1920):** Top streamer facecam (~38–40%) + bottom gameplay (~60–62%), with automatic fallback to gameplay-only rendering when no facecam is detected.
  - **Mode B (16:9 Long-Form):** Mission boundary extraction, multi-segment stitching, chapter generation, optional watermark, and loudness normalization.
- **Synchronized ASS Captions:** Word-level/phrase-level ASS subtitle generation for Shorts, with captions disabled by default on long-form videos.
- **Post-Render Technical QC (`app/verifier.py`):** Validates container integrity, resolution, FPS, 48 kHz AAC audio sync, duration accuracy, and black/incomplete frames via FFprobe, FFmpeg, and OpenCV.
- **Multi-Channel OAuth & Persistent Scheduler (`app/main.py`, `app/providers.py`, `app/db.py`):** Independent per-channel YouTube OAuth tokens, Instagram/Facebook Reels support (with S3 temporary staging), duplicate-upload prevention, and restart-safe SQLite scheduling.
- **FastAPI Dashboard:** Review candidates, inspect AI reasoning/QC reports/rejection reasons, preview renders, retry failed uploads, and approve before scheduling.

---

## Architecture

```mermaid
flowchart LR
    A["VOD / YouTube URL<br/>(app/downloader.py)"] --> B["Whisper Transcription<br/>(faster-whisper, CPU int8)"]
    B --> C["Multi-Signal Detection<br/>(audio, visual, speech, fusion)"]
    C --> D["AI Tournament & Content Gate<br/>(Ollama / Gemini + coherence checks)"]
    D --> E["Facecam Detection & Rendering<br/>(9:16 Shorts / 16:9 Long-Form)"]
    E --> F["Post-Render MP4 QC<br/>(FFprobe, FFmpeg, OpenCV)"]
    F --> G["FastAPI Review Dashboard<br/>(Manual Approval)"]
    G --> H["SQLite Scheduler & Publishers<br/>(YouTube, Instagram, Facebook)"]
```

---

## Hardware & OS Compatibility

Designed and optimized for **Windows 11** laptops without a dedicated NVIDIA GPU (e.g., Intel Core i5, 16 GB RAM, Intel Iris Xe):
- CPU-compatible `faster-whisper` (`int8` compute type)
- Transcript & analysis caching to avoid redundant re-transcription
- Local **Ollama** support (no paid AI API required)
- Atomic FFmpeg rendering with hardware-encoder auto-detection and `libx264` fallback

---

## Windows 11 Installation & Setup

### Prerequisites
- **Windows 11**
- **Python 3.11+** (added to PATH)
- **FFmpeg & FFprobe** installed and available on PATH (`ffmpeg -version`)
- *(Optional)* **Ollama** running locally (`http://127.0.0.1:11434`) for local AI moment ranking

### Setup Steps
1. **Clone the repository:**
   ```powershell
   git clone https://github.com/FebinAmose/ClipForgeV2.git
   cd ClipForgeV2
   ```
2. **Run the setup script** (creates `.venv` and installs `requirements.txt`):
   ```powershell
   .\setup.bat
   ```
3. **Create your `.env` file** from the template:
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` to configure your local settings and optional API/OAuth credentials. **Never commit `.env`, `client_secret*.json`, or `*token*.json`.**
4. **Verify your environment:**
   ```powershell
   .\diagnose.bat
   ```
5. **Start ClipForgeV2:**
   ```powershell
   .\start.bat
   ```
   Open `http://127.0.0.1:8000` in your browser.
6. **Connect YouTube OAuth (optional, for publishing):**
   Use the dashboard (`Channels` -> `Connect YT`) or run:
   ```powershell
   .\connect_vexryn.bat
   ```

---

## Configuration (`.env.example`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | FastAPI dashboard bind address |
| `FFMPEG_BIN` | `ffmpeg` | Path to FFmpeg executable |
| `WHISPER_MODEL` / `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | `base` / `cpu` / `int8` | CPU-friendly Whisper transcription settings |
| `MIN_CLIP_SECONDS` / `MAX_CLIP_SECONDS` | `15` / `180` | Clip duration bounds (up to 3 minutes) |
| `TIMEZONE` | `Asia/Kolkata` | Local timezone for daily publish slots |
| `DAILY_SLOTS` | `08:00,14:00,20:00` | Daily Shorts publishing slots |
| `LONG_DAILY_SLOTS` | `18:00` | Daily long-form publishing slot |
| `YOUTUBE_CLIENT_SECRET_FILE` | `client_secret_vexryn.json` | Local Google OAuth client secret file (gitignored) |
| `YOUTUBE_TOKEN_FILE` | `data/youtube_token_vexryn.json` | Local YouTube OAuth token file (gitignored) |

---

## Testing

Run the master regression test suite locally on Windows (no real API credentials required):

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_clipforge_master.py -v
```

---

## Dashboard & Screenshots

The web dashboard at `http://127.0.0.1:8000` includes:
- **Pipeline & Jobs:** Submit local files or URLs and track transcription, signal detection, and rendering progress.
- **Clip Review & QC:** Inspect quality scores, AI selection reasoning, beginning/payoff/ending assessments, facecam detection status, and technical QC checks before manual approval.
- **Schedule & Channels:** Manage per-channel daily slots, preview scheduled items, and retry partial or failed platform uploads.

*(Add dashboard screenshots under `docs/screenshots/` and embed them here when ready.)*
