import inspect
import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.ai_metadata import _fallback_metadata, _validate_metadata
from app.config import MAX_CLIP_SECONDS, MIN_CLIP_SECONDS
from app.content_gate import evaluate_and_repair_content
from app.db import execute
from app.facecam import detect_facecam_crop
from app.main import _start_background_services, app, autoschedule, publisher
from app.queue import TaskQueue
from app.signals.fusion import _detect_scene_breaks, _snap_window_to_speech
from app.verifier import verify_rendered_mp4

BASE = Path(__file__).resolve().parent.parent


class TestClipForgeMaster(unittest.TestCase):
    def test_duration_policy_180s(self):
        self.assertGreaterEqual(MAX_CLIP_SECONDS, 180)
        self.assertGreaterEqual(MIN_CLIP_SECONDS, 8)

    def test_scene_break_detection_and_window_coherence(self):
        segs = [
            {"start": 0.0, "end": 10.0, "text": "Scene one setup."},
            {"start": 12.2, "end": 22.0, "text": "Connected gameplay pause 2.2s."},
            {"start": 30.0, "end": 38.0, "text": "This player decided to rob a bank next."},
            {"start": 38.5, "end": 52.0, "text": "He got busted immediately!"},
        ]
        breaks = _detect_scene_breaks(segs, motion_events=[])
        # Should NOT break at 2.2s pause (10->12.2), SHOULD break at 8s gap / narrator transition (~26s / 29.92s)
        self.assertTrue(any(24.0 <= b <= 30.1 for b in breaks), f"Expected scene break near 26-30s, got {breaks}")
        self.assertFalse(any(10.0 < b < 12.5 for b in breaks), f"False break on 2.2s pause: {breaks}")

        w_start, w_end = _snap_window_to_speech(35.0, 48.0, segs, 60.0, 12.0, 180.0, scene_breaks=breaks)
        self.assertGreaterEqual(w_start, 29.5, "Window crossed backward into unrelated prior scene")

    def test_content_gate_rejects_incomplete_and_contradictions(self):
        # Dangling word without Whisper punctuation
        segs_bad = [{"start": 0.0, "end": 18.0, "text": "Do you see that yellow"}]
        g_bad = evaluate_and_repair_content(0.0, 18.0, segs_bad, 18.0)
        self.assertFalse(g_bad["passed"])
        self.assertEqual(g_bad["content_status"], "rejected")

        # AI contradiction: high numeric score but explicit critical flaw in explanation
        segs_ok = [{"start": 0.0, "end": 25.0, "text": "We jumped off the bridge and survived."}]
        g_contra = evaluate_and_repair_content(
            0.0, 25.0, segs_ok, 25.0,
            tournament_data={
                "entertainment": 90.0,
                "opening_hook": 85.0,
                "complete_story": 80.0,
                "explanation": "Exciting jump, but the ending is abrupt and incomplete with no payoff.",
                "scene_breaks_inside": 0,
            },
        )
        self.assertFalse(g_contra["passed"])
        self.assertEqual(g_contra["content_status"], "rejected")

        # AI contradiction: explicit "making it incomplete" phrasing from local 3B model
        g_contra2 = evaluate_and_repair_content(
            0.0, 25.0, segs_ok, 25.0,
            tournament_data={
                "entertainment": 85.0,
                "opening_hook": 90.0,
                "complete_story": 80.0,
                "explanation": "Strong visual excitement, but lacks a clear beginning and ending, making it incomplete.",
                "scene_breaks_inside": 0,
            },
        )
        self.assertFalse(g_contra2["passed"])
        self.assertEqual(g_contra2["content_status"], "rejected")

    def test_metadata_validation_and_fallback(self):
        validated = _validate_metadata(
            {
                "title": "GTA 6: Full Bags Ruined the Heist...",
                "title_options": [
                    "GTA 6: Full Bags Ruined the Heist...",
                    "Why Nolan Couldn't Grab the Cash",
                    "Maximum Security Bank Mistake",
                ],
                "hook_options": ["He forgot to empty his bags", "13 minutes left on the clock"],
                "description": "Nolan realizes his bags are full mid-heist.",
                "hashtags": ["GTA6", "Shorts", "polarbear"],
            },
            channel_slug="vexryn_gta6",
            source_title="If You Steal a Car in GTA 6, I'll Pay For It!",
            ai_provider="ollama:qwen2.5:3b",
        )
        self.assertEqual(len(validated["title_options"]), 3)
        self.assertFalse(validated["title"].endswith("..."))
        self.assertEqual(len(validated["hook_options"]), 2)
        self.assertNotIn("#polarbear", [h.lower() for h in validated["hashtags"]])

        fb = _fallback_metadata("Test transcript about a heist.", channel_slug="vexryn_gta6")
        self.assertEqual(fb["ai_provider"], "deterministic_fallback")
        self.assertGreaterEqual(len(fb["title_options"]), 2)

    def test_exported_outputs_and_non_gta_sample_qc(self):
        samples = [
            (BASE / "data/output/_validation_phase3_Ra6sNe8s2Hc/clip_01.mp4", 101.58, "streamer"),
            (BASE / "data/output/_validation_phase4_iR2NLwDw6JE/clip_02.mp4", 63.69, "streamer"),
            (BASE / "data/output/_validation_phase5/GMZzFJsf844/clip_01.mp4", 114.65, "normal"),
            (BASE / "data/output/_validation_phase5/long_120_180_test/clip_01.mp4", 129.02, "normal"),
        ]
        for path, dur, mode in samples:
            if path.is_file():
                qc = verify_rendered_mp4(str(path), expected_duration=dur, video_mode=mode, facecam_layout="top")
                self.assertTrue(qc["passed"], f"QC failed for {path.name}: {qc}")
                self.assertEqual(qc["metrics"]["width"], 1080)
                self.assertEqual(qc["metrics"]["height"], 1920)
                self.assertEqual(qc["metrics"]["audio_sample_rate"], 48000)

        # Non-GTA variety streamer sample check
        kai_sample = BASE / "data/output/kai_live1_clips/kai1_clip_01.mp4"
        if kai_sample.is_file():
            qc_kai = verify_rendered_mp4(str(kai_sample), expected_duration=0.0, video_mode="streamer", facecam_layout="top")
            self.assertEqual(qc_kai["metrics"]["width"], 1080)
            self.assertEqual(qc_kai["metrics"]["height"], 1920)
            self.assertGreaterEqual(qc_kai["metrics"].get("face_visible_samples", 0), 1)

    def test_fastapi_dashboard_and_production_safety(self):
        client = TestClient(app)
        for ep in ["/", "/api/channels", "/api/jobs", "/api/clips", "/api/schedules", "/api/providers", "/api/automation/status"]:
            r = client.get(ep)
            self.assertEqual(r.status_code, 200, f"{ep} returned {r.status_code}")

        html = client.get("/").text
        for token in ["selectTitleByIndex", "approveClip", "rejectClip", "rerenderClip", "Content Gate:", "Scene:"]:
            self.assertIn(token, html)

        # Verify manual approval & publishing guards
        src_auto = inspect.getsource(autoschedule)
        self.assertIn("WHERE status='ready'", src_auto)
        src_pub = inspect.getsource(publisher)
        self.assertIn("ready_for_approval", src_pub)
        self.assertIn("rejected", src_pub)

        # Verify restart recovery
        self.assertTrue(hasattr(TaskQueue, "recover_interrupted_tasks"))
        self.assertIn("status='uploading'", inspect.getsource(_start_background_services))

        # Verify channels & credentials intact (Vexryn-only, Midnight Theory removed)
        slugs = {r["slug"] for r in execute("SELECT slug FROM channels", fetch=True)}
        self.assertIn("vexryn_gta6", slugs)
        self.assertNotIn("midnight_theory", slugs)
        self.assertNotIn("Midnight Theory", html)
        for tf in ["client_secret.json", "client_secret_vexryn.json", "data/youtube_token_vexryn.json"]:
            self.assertTrue((BASE / tf).is_file(), f"Missing credential file: {tf}")

    def test_channel_management_and_oauth_token_resolution(self):
        from app.providers import resolve_youtube_paths
        client = TestClient(app)
        test_slug = "vexryn_test_ch2"
        try:
            r = client.post("/api/channels", json={"slug": test_slug, "name": "Vexryn Test 2"})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json()["ok"])

            s1, t1 = resolve_youtube_paths("vexryn_gta6")
            s2, t2 = resolve_youtube_paths(test_slug)
            self.assertEqual(t1.name, "youtube_token_vexryn.json")
            self.assertEqual(t2.name, f"youtube_token_{test_slug}.json")
            self.assertNotEqual(str(t1), str(t2))

            r_tog = client.post(f"/api/channels/{test_slug}/toggle", json={"is_active": False})
            self.assertEqual(r_tog.status_code, 200)
            self.assertEqual(r_tog.json()["channel"]["is_active"], 0)
        finally:
            client.delete(f"/api/channels/{test_slug}")

    def test_multi_channel_scheduling_and_duplicate_prevention(self):
        from app.db import one, now
        client = TestClient(app)
        ch2 = "vexryn_sched_test2"
        clip_id = None
        try:
            client.post("/api/channels", json={"slug": ch2, "name": "Vexryn Sched 2"})
            execute(
                "INSERT INTO clips(job_id, path, title, duration, status, created_at, channel_slug, content_type, content_status) "
                "VALUES(0, 'data/output/test_dummy.mp4', 'Test Multi Clip', 30.0, 'ready', ?, 'vexryn_gta6', 'long_form', 'content_passed')",
                (now(),),
            )
            clip_id = one("SELECT id FROM clips ORDER BY id DESC LIMIT 1")["id"]

            # Schedule onto two channels at once; instagram should be stripped for long_form
            r_multi = client.post("/api/schedules/multi", json={
                "clip_id": clip_id,
                "run_at": "2099-01-01T12:00:00+00:00",
                "channel_slugs": ["vexryn_gta6", ch2],
                "platforms": ["youtube", "instagram"],
            })
            self.assertEqual(r_multi.status_code, 200)
            data = r_multi.json()
            self.assertEqual(len(data["created"]), 2)

            # Duplicate schedule on same channel must be skipped/prevented
            r_dup = client.post("/api/schedules/multi", json={
                "clip_id": clip_id,
                "run_at": "2099-01-01T13:00:00+00:00",
                "channel_slugs": ["vexryn_gta6"],
                "platforms": ["youtube"],
            })
            self.assertEqual(r_dup.status_code, 200)
            self.assertEqual(len(r_dup.json()["created"]), 0)
            self.assertEqual(len(r_dup.json()["skipped"]), 1)
        finally:
            if clip_id:
                execute("DELETE FROM publication_records WHERE clip_id=?", (clip_id,))
                execute("DELETE FROM schedules WHERE clip_id=?", (clip_id,))
                execute("DELETE FROM clips WHERE id=?", (clip_id,))
            execute("DELETE FROM channels WHERE slug=?", (ch2,))

    def test_manual_mission_extraction_and_16x9_rendering(self):
        import subprocess
        from app.config import FFMPEG_BIN, OUTPUT
        from app.editor import render_long_form_video, detect_hw_encoder, generate_longform_ass
        from app.mission_extractor import validate_segments, generate_chapters_from_segments

        hw = detect_hw_encoder()
        self.assertIn("encoder", hw)

        tmp_dir = OUTPUT / "_test_longform"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        src_mp4 = tmp_dir / "src_16x9.mp4"
        out_mp4 = tmp_dir / "out_mission_16x9.mp4"
        ass_file = tmp_dir / "out_mission_16x9.ass"
        try:
            subprocess.run(
                [
                    FFMPEG_BIN, "-y",
                    "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-ar", "48000", "-ac", "2",
                    str(src_mp4),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            segs = validate_segments([
                {"start": "00:00", "end": "00:02", "label": "Mission Intro"},
                {"start": "00:03", "end": "00:05.5", "label": "Mission Finale"},
            ], video_duration=6.0)
            chapters = generate_chapters_from_segments(segs)
            self.assertEqual(len(chapters), 2)
            self.assertEqual(chapters[0]["timestamp"], "00:00")

            generate_longform_ass(
                [{"word": "GTA", "start": 0.2, "end": 0.8}, {"word": "Mission", "start": 3.2, "end": 4.0}],
                segs,
                str(ass_file),
            )
            rendered = render_long_form_video(
                source_path=str(src_mp4),
                segments=segs,
                out_path=str(out_mp4),
                preserve_resolution=True,
                ass_path=str(ass_file),
                audio_normalize=True,
            )
            qc = verify_rendered_mp4(rendered, expected_duration=4.5, content_type="long_form")
            self.assertTrue(qc["passed"], f"Long-form QC failed: {qc}")
            self.assertEqual(qc["metrics"]["width"], 1280)
            self.assertEqual(qc["metrics"]["height"], 720)
        finally:
            for p in (src_mp4, out_mp4, ass_file):
                if p.exists():
                    p.unlink()
            if tmp_dir.exists():
                try:
                    tmp_dir.rmdir()
                except Exception:
                    pass

    def test_upload_failure_and_retry_handling(self):
        from unittest.mock import patch
        from app.db import one, now
        from app.main import publish
        client = TestClient(app)
        clip_id = None
        sched_id = None
        try:
            execute(
                "INSERT INTO clips(job_id, path, title, duration, status, created_at, channel_slug, content_type, content_status) "
                "VALUES(0, 'data/output/nonexistent_retry.mp4', 'Retry Test Clip', 20.0, 'ready', ?, 'vexryn_gta6', 'short', 'content_passed')",
                (now(),),
            )
            clip_id = one("SELECT id FROM clips ORDER BY id DESC LIMIT 1")["id"]
            client.post("/api/schedules", json={
                "clip_id": clip_id,
                "run_at": "2099-01-01T14:00:00+00:00",
                "platforms": ["youtube"],
                "channel_slug": "vexryn_gta6",
            })
            sched = one("SELECT * FROM schedules WHERE clip_id=? ORDER BY id DESC LIMIT 1", (clip_id,))
            sched_id = sched["id"]

            with patch("app.main.youtube_upload", side_effect=RuntimeError("Simulated quota error")):
                publish(dict(sched))

            after_fail = one("SELECT status, last_error FROM schedules WHERE id=?", (sched_id,))
            self.assertNotEqual(after_fail["status"], "published")
            self.assertIn("Simulated quota error", after_fail["last_error"] or "")

            r_retry = client.post(f"/api/schedules/{sched_id}/retry")
            self.assertEqual(r_retry.status_code, 200)
            after_retry = one("SELECT status FROM schedules WHERE id=?", (sched_id,))
            self.assertEqual(after_retry["status"], "scheduled")
        finally:
            if sched_id:
                execute("DELETE FROM publication_records WHERE schedule_id=?", (sched_id,))
                execute("DELETE FROM schedules WHERE id=?", (sched_id,))
            if clip_id:
                execute("DELETE FROM clips WHERE id=?", (clip_id,))

    def test_database_migrations_idempotent(self):
        from app.db import init_db, connect
        init_db()
        c = connect()
        clip_cols = {r["name"] for r in c.execute("PRAGMA table_info(clips)").fetchall()}
        sched_cols = {r["name"] for r in c.execute("PRAGMA table_info(schedules)").fetchall()}
        chan_cols = {r["name"] for r in c.execute("PRAGMA table_info(channels)").fetchall()}
        c.close()
        for col in ("content_type", "chapters_json", "segments_json", "channel_metadata"):
            self.assertIn(col, clip_cols)
        for col in ("upload_progress", "content_type", "channel_slug"):
            self.assertIn(col, sched_cols)
        for col in ("is_active", "oauth_token_path", "oauth_secret_path", "meta_prefix"):
            self.assertIn(col, chan_cols)


if __name__ == "__main__":
    unittest.main(verbosity=2)
