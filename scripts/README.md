# ClipForge V2 — Auxiliary & Research Scripts

This directory contains standalone tools, research utilities, and experimental scripts developed for ClipForge V2.

## Categories

### 1. Facecam Detection & Calibration
- `find_facecam.py`: Detects webcam bounding box on sample frames using Haar cascades.
- `inspect_stream_facecam.py`: Samples video frames across long stream clips to verify webcam placement.
- `save_cam_crops.py`: Crops and exports webcam regions across sample timestamps for manual visual verification.
- `check_all_hours_cam.py`: Probes webcam consistency across 20+ hour livestreams.
- `test_dynamic_facecam.py`: Prototype for multi-frame dynamic webcam bounding box detection.
- `test_refined_cam.py`: Streamer-specific webcam locator tuned to ignore tiny background faces.

### 2. Captions & Storyline Inspection
- `analyze_captions.py`: Parses YouTube VTT subtitles, deduplicates rolling lines, and prints cue stats.
- `inspect_stream_storylines.py`: Inspects major stream storyline intervals (heists, bank runs, climax).
- `generate_curated_clips.py`: Finds natural sentence boundaries for curated stream highlight selections.

### 3. Rendering & Quality Pipelines
- `batch_render_curated.py`: Batch render curated clips with ASS word captions.
- `run_clipforge_max_quality.py`: Renders vertical clips with optimal quality settings and dynamic layout.
- `run_golden_crop_all.py`: Batch runner applying refined facecam crop coordinates across clips.
- `run_verified_pipeline.py`: End-to-end verified pipeline runner.
- `verify_rendered_clips.py`: Inspects rendered vertical output to confirm face visibility in the top split.
- `check_urls.py`: Validates sample crop dimensions and compares old vs. new stream URLs.
- `compare_clips.py`: Compares crops and verifies job database records.

### 4. Authentication
- `test_youtube_auth.py`: Standalone CLI test for YouTube OAuth credentials and token refresh.
