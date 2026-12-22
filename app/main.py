import json
import asyncio
import sys
import threading
import time
import traceback
import requests
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from uuid import uuid4
from typing import Optional, List

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from .config import *
from .db import *
from .downloader import download_url
from .pipeline import transcribe, choose_clips, render
from .facecam import detect_facecam_crop
from .verifier import verify_rendered_mp4
from .providers import (
    status as provider_status,
    youtube_upload,
    meta_upload,
    get_meta_credentials,
    get_channel_oauth_status,
    connect_channel_youtube_oauth,
    _recover_recent_facebook_video,
    _recover_recent_instagram_media,
)
from .ai_metadata import generate_metadata, generate_long_form_metadata, generate_metadata_for_channels
from .editor import detect_hw_encoder, generate_longform_ass, render_long_form_video
from .mission_extractor import (
    validate_segments,
    generate_chapters_from_segments,
    detect_mission_boundaries,
    extract_segment_preview,
)
from .hooks import generate_alternative_hooks, set_clip_hook
from .learning import record_clip_decision, get_learning_stats
from .queue import TASK_QUEUE
from .analytics import (
    full_analytics_summary,
    youtube_channel_stats, youtube_recent_videos,
    instagram_account_stats, instagram_recent_media,
    facebook_page_stats, facebook_recent_posts,
)
from .playlist_manager import (
    list_playlists, create_playlist, rename_playlist, delete_playlist,
    set_playlist_privacy, list_playlist_items,
    add_video_to_playlist, remove_video_from_playlist,
    reorder_video_in_playlist, bulk_add_videos_to_playlist,
)

LOCK = threading.Lock()
_BG_STARTED = False
_BG_LOCK = threading.Lock()


def _start_background_services():
    global _BG_STARTED
    with _BG_LOCK:
        if _BG_STARTED:
            return
        _BG_STARTED = True
        # Recover any schedule stuck in 'uploading' from a prior crash/restart.
        stuck = execute("SELECT id, platform_results FROM schedules WHERE status='uploading'", fetch=True)
        for row in stuck:
            try:
                pr = json.loads(row['platform_results'] or '{}')
                has_ok = isinstance(pr, dict) and any(isinstance(v, dict) and v.get('ok') for v in pr.values())
            except Exception:
                has_ok = False
            recover_status = 'partially_published' if has_ok else 'scheduled'
            execute("UPDATE schedules SET status=?, updated_at=? WHERE id=?", (recover_status, now(), row['id']))
        TASK_QUEUE.start()
        threading.Thread(target=publisher, daemon=True).start()
        print("[Scheduler] Background publisher started (single instance).", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _start_background_services()
    yield


app = FastAPI(title='ClipForge Local V2 - Vexryn Gaming Factory', lifespan=lifespan)

init_db()


class URLReq(BaseModel):
    url: str
    channel_slug: Optional[str] = "vexryn_gta6"
    video_mode: str = "streamer"
    facecam_layout: str = "top"
    facecam_crop: dict = {}
    include_longform: bool = True


class SReq(BaseModel):
    clip_id: int
    run_at: str
    title: str = ''
    description: str = ''
    hashtags: str = ''
    platforms: list[str] = ['youtube']
    channel_slug: Optional[str] = 'vexryn_gta6'


class ModeReq(BaseModel):
    mode: str


class AutoReq(BaseModel):
    enabled: bool


class ChannelCreateReq(BaseModel):
    slug: str
    name: str
    description: str = ''
    meta_prefix: str = 'VEXRYN_'
    oauth_secret_path: str = 'client_secret_vexryn.json'
    is_active: bool = True


class ChannelToggleReq(BaseModel):
    is_active: bool


class MultiScheduleReq(BaseModel):
    clip_id: int
    run_at: str
    channel_slugs: list[str]
    platforms: list[str] = ['youtube']
    use_channel_metadata: bool = True
    title: str = ''
    description: str = ''
    hashtags: str = ''


class MissionDetectReq(BaseModel):
    url: str = ''
    source_path: str = ''
    source_title: str = ''


class SegmentPreviewReq(BaseModel):
    source_path: str
    start: str
    end: str


class LongFormProduceReq(BaseModel):
    url: str = ''
    source_path: str = ''
    title: str = ''
    channel_slug: str = 'vexryn_gta6'
    segments: list[dict]
    quality_preset: str = 'balanced'
    preserve_resolution: bool = True
    include_subtitles: bool = False
    include_logo: bool = True
    audio_normalize: bool = True
    remove_dead_air: bool = False
    intro_path: str = ''
    outro_path: str = ''
    bgm_path: str = ''
    generate_per_channel_metadata: bool = False


class ChannelMetadataReq(BaseModel):
    channel_slugs: list[str] = []


class ChannelActiveReq(BaseModel):
    slug: str


def ensure_publication_records(schedule_id, clip_id, platforms, status='scheduled', channel_slug='vexryn_gta6'):
    for platform in platforms:
        execute(
            '''INSERT OR IGNORE INTO publication_records
               (clip_id, schedule_id, platform, attempt_id, status, channel_slug, created_at, updated_at)
               VALUES(?,?,?,?,?,?,?,?)''',
            (clip_id, schedule_id, platform, f'schedule-{schedule_id}-{platform}', status, channel_slug, now(), now())
        )


@app.get('/', response_class=HTMLResponse)
def home():
    return HTML


# ─────────────────────────────────────────────────────────────
#  ANALYTICS ROUTES
# ─────────────────────────────────────────────────────────────

class PlaylistCreateReq(BaseModel):
    title: str
    description: str = ''
    privacy: str = 'public'
    channel_slug: str = 'vexryn_gta6'

class PlaylistRenameReq(BaseModel):
    new_title: str
    new_description: str = None
    channel_slug: str = 'vexryn_gta6'

class PlaylistPrivacyReq(BaseModel):
    privacy: str
    channel_slug: str = 'vexryn_gta6'

class PlaylistAddVideoReq(BaseModel):
    video_id: str
    position: int = None
    channel_slug: str = 'vexryn_gta6'

class PlaylistBulkAddReq(BaseModel):
    video_ids: list
    channel_slug: str = 'vexryn_gta6'

class PlaylistReorderReq(BaseModel):
    item_id: str
    new_position: int
    video_id: str
    channel_slug: str = 'vexryn_gta6'


@app.get('/api/analytics')
def api_analytics(days: int = 28):
    """Full cross-platform analytics dashboard (YT + IG + FB)."""
    try:
        return full_analytics_summary(days=days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/api/analytics/youtube')
def api_analytics_youtube(days: int = 28):
    """YouTube channel stats + recent videos."""
    try:
        return {
            'channel': youtube_channel_stats(days),
            'recent_videos': youtube_recent_videos(10),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/api/analytics/instagram')
def api_analytics_instagram(days: int = 28):
    """Instagram account stats + recent media."""
    try:
        return {
            'account': instagram_account_stats(days),
            'recent_media': instagram_recent_media(10),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/api/analytics/facebook')
def api_analytics_facebook(days: int = 28):
    """Facebook page stats + recent posts."""
    try:
        return {
            'page': facebook_page_stats(days),
            'recent_posts': facebook_recent_posts(10),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
#  PLAYLIST MANAGER ROUTES
# ─────────────────────────────────────────────────────────────

@app.get('/api/playlists')
def api_list_playlists(channel_slug: str = 'vexryn_gta6'):
    """List all playlists on the channel."""
    try:
        return list_playlists(channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/playlists')
def api_create_playlist(r: PlaylistCreateReq):
    """Create a new playlist."""
    try:
        return create_playlist(r.title, r.description, r.privacy, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put('/api/playlists/{playlist_id}/rename')
def api_rename_playlist(playlist_id: str, r: PlaylistRenameReq):
    """Rename a playlist (and optionally update its description)."""
    try:
        return rename_playlist(playlist_id, r.new_title, r.new_description, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put('/api/playlists/{playlist_id}/privacy')
def api_playlist_privacy(playlist_id: str, r: PlaylistPrivacyReq):
    """Change playlist privacy: public | private | unlisted."""
    try:
        return set_playlist_privacy(playlist_id, r.privacy, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete('/api/playlists/{playlist_id}')
def api_delete_playlist(playlist_id: str, channel_slug: str = 'vexryn_gta6'):
    """Delete a playlist (videos are NOT deleted)."""
    try:
        return delete_playlist(playlist_id, channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get('/api/playlists/{playlist_id}/items')
def api_list_playlist_items(playlist_id: str, channel_slug: str = 'vexryn_gta6'):
    """List all videos in a playlist."""
    try:
        return list_playlist_items(playlist_id, channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/playlists/{playlist_id}/items')
def api_add_video_to_playlist(playlist_id: str, r: PlaylistAddVideoReq):
    """Add a video to a playlist."""
    try:
        return add_video_to_playlist(playlist_id, r.video_id, r.position, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post('/api/playlists/{playlist_id}/items/bulk')
def api_bulk_add_videos(playlist_id: str, r: PlaylistBulkAddReq):
    """Add multiple videos to a playlist."""
    try:
        return bulk_add_videos_to_playlist(playlist_id, r.video_ids, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete('/api/playlists/{playlist_id}/items/{item_id}')
def api_remove_video_from_playlist(playlist_id: str, item_id: str, channel_slug: str = 'vexryn_gta6'):
    """Remove a video from a playlist by item_id."""
    try:
        return remove_video_from_playlist(item_id, channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put('/api/playlists/{playlist_id}/items/{item_id}/reorder')
def api_reorder_video(playlist_id: str, item_id: str, r: PlaylistReorderReq):
    """Move a video to a new position within the playlist."""
    try:
        return reorder_video_in_playlist(playlist_id, item_id, r.new_position, r.video_id, r.channel_slug)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class HookSelectReq(BaseModel):
    hook: str


class FeedbackReq(BaseModel):
    rating: int
    feedback_type: str = ''
    notes: str = ''


class LearningChoiceReq(BaseModel):
    choice: str


@app.get('/api/channels')
def api_get_channels(active_only: bool = False):
    rows = get_channels(active_only=active_only)
    for row in rows:
        row['oauth_status'] = get_channel_oauth_status(row['slug'])
    return rows


@app.post('/api/channels')
def api_upsert_channel(r: ChannelCreateReq):
    slug = ''.join(ch for ch in r.slug.lower().strip().replace(' ', '_') if ch.isalnum() or ch in ('_', '-'))
    if not slug or slug == 'midnight_theory':
        raise HTTPException(400, 'Invalid channel slug')
    ch = upsert_channel(
        slug=slug,
        name=r.name.strip() or slug,
        description=r.description.strip(),
        oauth_secret_path=r.oauth_secret_path.strip(),
        meta_prefix=r.meta_prefix.strip() or 'VEXRYN_',
        is_active=1 if r.is_active else 0,
    )
    ch['oauth_status'] = get_channel_oauth_status(slug)
    return {'ok': True, 'channel': ch}


@app.post('/api/channels/{slug}/toggle')
def api_toggle_channel(slug: str, r: ChannelToggleReq):
    ch = get_channel(slug)
    if not ch:
        raise HTTPException(404, 'Channel not found')
    updated = set_channel_active(slug, r.is_active)
    return {'ok': True, 'channel': updated}


@app.delete('/api/channels/{slug}')
def api_delete_channel(slug: str):
    if slug == 'vexryn_gta6':
        raise HTTPException(400, 'Primary Vexryn channel cannot be deleted')
    ch = get_channel(slug)
    if not ch:
        raise HTTPException(404, 'Channel not found')
    delete_channel(slug)
    return {'ok': True}


@app.post('/api/channels/{slug}/connect-youtube')
def api_connect_channel_youtube(slug: str):
    ch = get_channel(slug)
    if not ch:
        raise HTTPException(404, 'Channel not found')
    try:
        return connect_channel_youtube_oauth(slug)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get('/api/system/hardware')
def api_hardware_info():
    return detect_hw_encoder()


@app.post('/api/channels/active')
def set_active_channel(r: ChannelActiveReq):
    execute(
        "INSERT OR REPLACE INTO settings(key, value) VALUES('active_channel', ?)",
        (r.slug,)
    )
    return {"active_channel": r.slug}


@app.get('/api/jobs')
def jobs(channel: Optional[str] = None):
    if channel:
        rows = execute(
            'SELECT * FROM jobs WHERE channel_slug=? ORDER BY id DESC LIMIT 30',
            (channel,),
            fetch=True
        )
    else:
        rows = execute('SELECT * FROM jobs ORDER BY id DESC LIMIT 30', fetch=True)
    return [dict(x) for x in rows]


@app.get('/api/clips')
def clips(channel: Optional[str] = None):
    sql = '''
        SELECT c.*, j.title source_title
        FROM clips c
        LEFT JOIN jobs j ON j.id = c.job_id
    '''
    args = ()
    if channel:
        sql += ' WHERE c.channel_slug = ?'
        args = (channel,)
    sql += ' ORDER BY c.id DESC LIMIT 100'
    return [dict(x) for x in execute(sql, args, fetch=True)]


@app.get('/api/candidates')
def candidates(job_id: Optional[int] = None, channel: Optional[str] = None):
    sql = '''
        SELECT c.*, e.reviewer_score, e.verdict, e.hook_critique, e.context_critique,
               e.payoff_critique, e.alternative_hooks
        FROM clip_candidates c
        LEFT JOIN clip_evaluations e ON e.candidate_id = c.id
    '''
    params = []
    conds = []
    if job_id:
        conds.append("c.job_id = ?")
        params.append(job_id)
    if channel:
        conds.append("c.channel_slug = ?")
        params.append(channel)
    if conds:
        sql += " WHERE " + " AND ".join(conds)
    sql += " ORDER BY c.id DESC LIMIT 40"
    return [dict(x) for x in execute(sql, tuple(params), fetch=True)]


def _validate_local_media_path(path_str: str) -> str:
    p = Path(path_str).resolve()
    if DATA.resolve() not in p.parents and OUTPUT.resolve() not in p.parents:
        raise HTTPException(403, 'source_path must reside inside data/ or output/')
    return str(p)


@app.post('/api/longform/detect-missions')
def api_detect_missions(r: MissionDetectReq):
    if not r.source_path and not r.url:
        raise HTTPException(400, 'Provide a video URL or local source_path')
    src = _validate_local_media_path(r.source_path.strip()) if r.source_path.strip() else ''
    title = r.source_title.strip() or 'Vexryn Gameplay Session'
    if not src and r.url:
        src, dl_title = download_url(r.url.strip())
        if dl_title:
            title = dl_title
    if not Path(src).is_file():
        raise HTTPException(404, f'Source video not found: {src}')
    segs, dur = transcribe(src)
    missions = detect_mission_boundaries(segs, dur, source_title=title)
    return {'ok': True, 'source_path': src, 'source_title': title, 'duration': dur, 'missions': missions}


@app.post('/api/longform/preview')
def api_preview_segment(r: SegmentPreviewReq):
    try:
        from .mission_extractor import parse_timestamp
        src_p = _validate_local_media_path(r.source_path)
        st = parse_timestamp(r.start)
        en = parse_timestamp(r.end)
        p = extract_segment_preview(src_p, st, en)
        return {'ok': True, 'preview_path': str(p), 'preview_url': f'/api/media?path={p}'}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, str(e))


def _process_longform_job(jid: int, req: LongFormProduceReq):
    LOCK.acquire()
    try:
        def upd(status=None, progress=None, message=None):
            parts, vals = [], []
            if status is not None:
                parts.append('status=?'); vals.append(status)
            if progress is not None:
                parts.append('progress=?'); vals.append(progress)
            if message is not None:
                parts.append('message=?'); vals.append(message)
            parts.append('updated_at=?'); vals.append(now())
            vals.append(jid)
            execute(f"UPDATE jobs SET {','.join(parts)} WHERE id=?", tuple(vals))

        src = req.source_path.strip()
        src_title = req.title.strip() or 'Vexryn Full Mission'
        if not src and req.url:
            upd(status='downloading', progress=10, message='Downloading source video for long-form...')
            src, dl_title = download_url(req.url.strip())
            if dl_title and not req.title.strip():
                src_title = dl_title
            execute("UPDATE jobs SET source=?, title=? WHERE id=?", (src, src_title, jid))

        if not Path(src).is_file():
            raise FileNotFoundError(f'Source file not found: {src}')

        upd(status='transcribing', progress=25, message='Loading transcript & validating segments...')
        segs, vid_dur = transcribe(src)
        validated_segs = validate_segments(req.segments, video_duration=vid_dur)
        chapters = generate_chapters_from_segments(validated_segs)
        total_dur = round(sum(s['duration'] for s in validated_segs), 2)

        outdir = OUTPUT / f"longform_{jid}_{Path(src).stem[:50]}"
        outdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = outdir / f"mission_{jid}.mp4"

        ass_path = None
        if req.include_subtitles:
            words = [w for s in segs for w in (s.get('words') or [])]
            ass_path = str(generate_longform_ass(words, validated_segs, str(outdir / f"mission_{jid}.ass")))

        logo_p = str(_active_logo_path()) if (req.include_logo and _active_logo_path()) else None

        upd(status='rendering', progress=50, message=f'Rendering 16:9 long-form video ({len(validated_segs)} segments)...')
        mp4 = render_long_form_video(
            source_path=src,
            segments=validated_segs,
            out_path=str(out_mp4),
            quality_preset=req.quality_preset,
            preserve_resolution=req.preserve_resolution,
            ass_path=ass_path,
            logo_path=logo_p,
            audio_normalize=req.audio_normalize,
            remove_dead_air=req.remove_dead_air,
            intro_path=req.intro_path.strip() or None,
            outro_path=req.outro_path.strip() or None,
            bgm_path=req.bgm_path.strip() or None,
        )

        upd(status='verifying', progress=80, message='Running 16:9 quality control & generating metadata...')
        qc = verify_rendered_mp4(mp4, expected_duration=total_dur, content_type='long_form')
        clip_status = 'ready_for_approval' if qc.get('passed') else 'qc_failed'
        content_status = 'ready_for_approval' if qc.get('passed') else 'rejected'
        render_err = '' if qc.get('passed') else '; '.join(qc.get('issues') or ['QC failed'])

        combined_txt = ' '.join(
            s['text'] for s in segs
            if any(s['end'] >= seg['start'] and s['start'] <= seg['end'] for seg in validated_segs)
        ).strip()

        meta = generate_long_form_metadata(
            transcript=combined_txt,
            channel_slug=req.channel_slug,
            source_title=src_title,
            chapters=chapters,
        )
        per_ch_meta = {}
        if req.generate_per_channel_metadata:
            active_chs = get_channels(active_only=True)
            per_ch_meta = generate_metadata_for_channels(
                transcript=combined_txt,
                channels=active_chs,
                content_type='long_form',
                source_title=src_title,
                chapters=chapters,
            )

        execute(
            '''
            INSERT INTO clips
            (job_id, path, title, duration, transcript, description, hashtags, status, created_at, channel_slug,
             quality_score, reviewer_verdict, hook_options, selected_hook, clip_uid, start_time, end_time,
             qc_status, qc_report, render_error, content_status, ai_provider, title_options,
             content_type, chapters_json, segments_json, channel_metadata)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ''',
            (
                jid, mp4, meta['title'], total_dur, combined_txt[:8000], meta['description'],
                json.dumps(meta['hashtags']), clip_status, now(), req.channel_slug,
                90.0 if qc.get('passed') else 0.0, 'approved' if qc.get('passed') else 'rejected',
                json.dumps(meta.get('hook_options', [])), (meta.get('hook_options') or [''])[0],
                f'clip_{uuid4()}', validated_segs[0]['start'], validated_segs[-1]['end'],
                qc.get('status', 'failed'), json.dumps(qc), render_err, content_status,
                meta.get('ai_provider', 'deterministic_fallback'), json.dumps(meta.get('title_options', [])),
                'long_form', json.dumps(chapters), json.dumps(validated_segs), json.dumps(per_ch_meta),
            )
        )
        upd(status='done', progress=100, message=f'Long-form video produced ({total_dur:.0f}s)')
    except Exception as e:
        traceback.print_exc()
        execute("UPDATE jobs SET status='failed', message=?, updated_at=? WHERE id=?", (str(e)[:500], now(), jid))
    finally:
        LOCK.release()


@app.post('/api/longform/produce')
def api_produce_longform(r: LongFormProduceReq):
    if not r.segments:
        raise HTTPException(400, 'At least one segment is required')
    if not r.source_path and not r.url:
        raise HTTPException(400, 'Provide source_path or url')
    if r.source_path.strip():
        r.source_path = _validate_local_media_path(r.source_path.strip())
    ts = now()
    execute(
        '''
        INSERT INTO jobs(source, title, status, progress, message, created_at, updated_at, channel_slug, content_type, extraction_mode, segments_json)
        VALUES(?, ?, 'queued', 0, 'Queued long-form mission render', ?, ?, ?, 'long_form', 'manual', ?)
        ''',
        (r.source_path or r.url, r.title or 'Long-form Mission', ts, ts, r.channel_slug, json.dumps(r.segments)),
    )
    row = one('SELECT id FROM jobs ORDER BY id DESC LIMIT 1')
    jid = row['id']
    threading.Thread(target=_process_longform_job, args=(jid, r), daemon=True).start()
    return {'ok': True, 'job_id': jid}


@app.post('/api/clips/{cid}/metadata/channels')
def api_generate_channel_metadata(cid: int, r: ChannelMetadataReq):
    c = one('SELECT * FROM clips WHERE id=?', (cid,))
    if not c:
        raise HTTPException(404, 'Clip not found')
    target_slugs = r.channel_slugs or [ch['slug'] for ch in get_channels(active_only=True)]
    chs = [get_channel(s) for s in target_slugs]
    chs = [ch for ch in chs if ch]
    chapters = []
    try:
        chapters = json.loads(c.get('chapters_json') or '[]')
    except Exception:
        pass
    per_ch = generate_metadata_for_channels(
        transcript=c.get('transcript') or '',
        channels=chs,
        content_type=c.get('content_type') or 'short',
        source_title=c.get('title') or '',
        chapters=chapters,
    )
    execute("UPDATE clips SET channel_metadata=? WHERE id=?", (json.dumps(per_ch), cid))
    return {'ok': True, 'channel_metadata': per_ch}


@app.post('/api/clips/{cid}/hooks/select')
def select_hook(cid: int, r: HookSelectReq):
    set_clip_hook(cid, r.hook)
    return {"ok": True, "selected_hook": r.hook}


@app.post('/api/clips/{cid}/feedback')
def give_feedback(cid: int, r: FeedbackReq):
    c = one("SELECT channel_slug FROM clips WHERE id=?", (cid,))
    channel = c["channel_slug"] if c else "vexryn_gta6"
    execute(
        '''
        INSERT INTO clip_feedback(clip_id, channel_slug, rating, feedback_type, notes, created_at)
        VALUES(?, ?, ?, ?, ?, ?)
        ''',
        (cid, channel, r.rating, r.feedback_type, r.notes, now())
    )
    return {"ok": True}


@app.delete('/api/clips/clear')
def clear_all_clips(channel: Optional[str] = None):
    if channel:
        clips_to_del = execute("SELECT id, path FROM clips WHERE channel_slug=?", (channel,), fetch=True)
        execute("DELETE FROM clips WHERE channel_slug=?", (channel,))
        execute("DELETE FROM schedules WHERE channel_slug=? AND status NOT IN ('published')", (channel,))
    else:
        clips_to_del = execute("SELECT id, path FROM clips", fetch=True)
        execute("DELETE FROM clips")
        execute("DELETE FROM schedules WHERE status NOT IN ('published')")

    removed_files = 0
    for row in clips_to_del:
        try:
            p = Path(row['path'])
            if p.is_file():
                p.unlink()
                removed_files += 1
            ass_p = p.with_suffix('.ass')
            if ass_p.is_file():
                ass_p.unlink()
        except Exception:
            pass

    return {"ok": True, "deleted": len(clips_to_del), "files_removed": removed_files}


@app.delete('/api/clips/{cid}')
def delete_clip(cid: int):
    c = one("SELECT id, path FROM clips WHERE id=?", (cid,))
    if not c:
        raise HTTPException(404, "Clip not found")
    try:
        p = Path(c['path'])
        if p.is_file():
            p.unlink()
        ass_p = p.with_suffix('.ass')
        if ass_p.is_file():
            ass_p.unlink()
    except Exception:
        pass
    execute("DELETE FROM clips WHERE id=?", (cid,))
    execute("DELETE FROM schedules WHERE clip_id=? AND status NOT IN ('published')", (cid,))
    return {"ok": True}


@app.get('/api/tournament')
def get_tournament_rounds(job_id: Optional[int] = None):
    sql = 'SELECT * FROM tournament_rounds'
    params = ()
    if job_id:
        sql += ' WHERE job_id = ?'
        params = (job_id,)
    sql += ' ORDER BY id DESC LIMIT 25'
    return [dict(x) for x in execute(sql, params, fetch=True)]


@app.get('/api/learning')
def get_learning(channel: Optional[str] = "vexryn_gta6"):
    return get_learning_stats(channel or "vexryn_gta6")


@app.post('/api/clips/{cid}/learning')
def save_clip_learning(cid: int, r: LearningChoiceReq):
    return record_clip_decision(cid, r.choice)


@app.post('/api/clips/{cid}/approve')
def approve_clip(cid: int):
    clip = one('SELECT id FROM clips WHERE id=?', (cid,))
    if not clip:
        raise HTTPException(404, 'clip not found')
    execute("UPDATE clips SET status='ready', content_status='content_passed' WHERE id=?", (cid,))
    return {'ok': True, 'status': 'ready', 'content_status': 'content_passed'}


@app.post('/api/clips/{cid}/reject')
def reject_clip(cid: int):
    clip = one('SELECT id FROM clips WHERE id=?', (cid,))
    if not clip:
        raise HTTPException(404, 'clip not found')
    execute("UPDATE clips SET status='rejected', content_status='rejected' WHERE id=?", (cid,))
    execute("UPDATE schedules SET status='cancelled', updated_at=? WHERE clip_id=? AND status='scheduled'", (now(), cid))
    return {'ok': True, 'status': 'rejected', 'content_status': 'rejected'}


class TitleSelectReq(BaseModel):
    title: str


@app.post('/api/clips/{cid}/title/select')
def select_clip_title(cid: int, r: TitleSelectReq):
    clip = one('SELECT id FROM clips WHERE id=?', (cid,))
    if not clip:
        raise HTTPException(404, 'clip not found')
    new_title = (r.title or '').strip()[:100]
    if not new_title:
        raise HTTPException(400, 'title cannot be empty')
    execute("UPDATE clips SET title=? WHERE id=?", (new_title, cid))
    return {'ok': True, 'title': new_title}


@app.post('/api/clips/{cid}/rerender')
def rerender_clip(cid: int):
    clip = one('SELECT * FROM clips WHERE id=?', (cid,))
    if not clip:
        raise HTTPException(404, 'clip not found')
    job = one('SELECT * FROM jobs WHERE id=?', (clip['job_id'],))
    if not job:
        raise HTTPException(404, 'parent job not found')

    start_t = float(clip['start_time'] or 0.0)
    end_t = float(clip['end_time'] or 0.0)
    if end_t <= start_t:
        raise HTTPException(400, 'clip timestamps unavailable for re-render')

    try:
        path, _ = download_url(job['source'])
        segs, _ = transcribe(path)
        video_mode = job['video_mode'] or 'normal'
        facecam_layout = job['facecam_layout'] or 'top'
        try:
            facecam_crop = json.loads(job['facecam_crop'] or '{}')
        except Exception:
            facecam_crop = {}

        facecam_status = clip['facecam_status'] or 'unknown'
        facecam_conf = float(clip['facecam_confidence'] or 0.0)
        if video_mode == 'streamer' and not facecam_crop:
            detected = detect_facecam_crop(path, start_time=start_t, end_time=end_t)
            if detected:
                facecam_crop = detected
                facecam_status = detected.get('status', 'detected')
                facecam_conf = float(detected.get('confidence', 0.0))
            else:
                video_mode = 'normal'
                facecam_status = 'unavailable'
                facecam_conf = 0.0

        style_preset = 'gaming_punchy'
        outdir = Path(clip['path']).parent if clip['path'] else (OUTPUT / f"{job['id']}_{Path(path).stem[:70]}")
        n_idx = int(clip['tournament_rank'] or cid)
        mp4 = render(
            path, start_t, end_t, segs, outdir, n_idx,
            style_preset=style_preset,
            video_mode=video_mode,
            facecam_layout=facecam_layout,
            facecam_crop=facecam_crop or {},
            hook_text=clip['selected_hook'] or clip['title'] or '',
        )
        qc = verify_rendered_mp4(
            mp4,
            expected_duration=(end_t - start_t),
            video_mode=video_mode,
            facecam_layout=facecam_layout,
        )
        new_status = 'ready' if qc['passed'] else 'qc_failed'
        err_msg = '' if qc['passed'] else '; '.join(qc.get('issues') or ['QC failed'])
        execute(
            '''
            UPDATE clips
            SET path=?, status=?, facecam_status=?, facecam_confidence=?, qc_status=?, qc_report=?, render_error=?
            WHERE id=?
            ''',
            (mp4, new_status, facecam_status, facecam_conf, qc['status'], json.dumps(qc), err_msg, cid),
        )
        return {'ok': qc['passed'], 'status': new_status, 'qc': qc, 'path': mp4}
    except Exception as e:
        err_msg = str(e)[:400]
        execute(
            "UPDATE clips SET status='render_failed', qc_status='failed', render_error=? WHERE id=?",
            (err_msg, cid),
        )
        raise HTTPException(500, err_msg)


@app.get('/api/schedules')
def schedules(channel: Optional[str] = None):
    if channel:
        rows = execute('SELECT s.*, c.clip_uid FROM schedules s JOIN clips c ON c.id=s.clip_id WHERE s.channel_slug=? ORDER BY s.run_at', (channel,), fetch=True)
    else:
        rows = execute('SELECT s.*, c.clip_uid FROM schedules s JOIN clips c ON c.id=s.clip_id ORDER BY s.run_at', fetch=True)
    out = []
    for x in rows:
        item = dict(x)
        pubs = execute('SELECT platform, status, external_id, url, published_at, verified_at, error FROM publication_records WHERE schedule_id=?', (item['id'],), fetch=True)
        item['publication_records'] = [dict(p) for p in pubs]
        out.append(item)
    return out


@app.get('/api/settings')
def settings():
    return {
        x['key']: x['value']
        for x in execute('SELECT key,value FROM settings', fetch=True)
    }

@app.post('/api/settings')
def save_settings(payload: dict):
    """Batch-save arbitrary settings key/value pairs."""
    ALLOWED_KEYS = {'logo_position', 'logo_scale', 'logo_opacity', 'daily_slots', 'long_daily_slots'}
    for k, v in payload.items():
        if k in ALLOWED_KEYS:
            execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (k, str(v)))
    return {'ok': True}


@app.get('/api/providers')
def providers():
    return provider_status()


@app.post('/api/jobs')
def newjob(r: URLReq):
    channel = r.channel_slug or "vexryn_gta6"
    if r.video_mode not in ('normal', 'streamer'):
        raise HTTPException(400, 'invalid video mode')
    if r.facecam_layout not in ('pip', 'top', 'bottom', 'side_by_side'):
        raise HTTPException(400, 'invalid facecam layout')
    crop = r.facecam_crop or {}
    if r.video_mode == 'streamer':
        try:
            if crop and (any(float(crop.get(k, 0)) < 0 for k in ('x', 'y', 'w', 'h')) or not all(float(crop.get(k, 0)) > 0 for k in ('w', 'h'))):
                raise ValueError
        except (TypeError, ValueError):
            raise HTTPException(400, 'streamer mode requires positive facecam crop x,y,w,h')
    execute(
        '''
        INSERT INTO jobs (source,status,progress,message,created_at,updated_at,channel_slug,video_mode,facecam_layout,facecam_crop)
        VALUES(?,?,?,?,?,?,?,?,?,?)
        ''',
        (r.url, 'queued', 0, 'Queued', now(), now(), channel, r.video_mode, r.facecam_layout, json.dumps(crop))
    )
    j = one('SELECT * FROM jobs ORDER BY id DESC LIMIT 1')

    threading.Thread(
        target=process,
        args=(j['id'], r.url, channel, r.video_mode, r.facecam_layout, crop, r.include_longform),
        daemon=True
    ).start()

    return j


def upd(jid, **kw):
    q = ','.join(f'{k}=?' for k in kw)
    execute(
        f'UPDATE jobs SET {q},updated_at=? WHERE id=?',
        tuple(kw.values()) + (now(), jid)
    )


def process(jid, url, channel_slug="vexryn_gta6", video_mode="streamer", facecam_layout="top", facecam_crop=None, include_longform=True):
    if not LOCK.acquire(False):
        threading.Timer(5, process, args=(jid, url, channel_slug, video_mode, facecam_layout, facecam_crop, include_longform)).start()
        return

    try:
        upd(jid, status='downloading', progress=10, message='Downloading source with yt-dlp')
        path, title = download_url(url)

        facecam_status = 'normal' if video_mode == 'normal' else 'manual'
        facecam_conf = 1.0 if (video_mode == 'streamer' and facecam_crop) else 0.0

        if video_mode == 'streamer' and not facecam_crop:
            upd(jid, status='detecting_facecam', progress=18, message='Detecting facecam locally')
            facecam_crop = detect_facecam_crop(path)
            if not facecam_crop:
                # Facecam is an optional enhancement. Continue with gameplay-only
                # rendering instead of fabricating a facecam.
                video_mode = 'normal'
                facecam_status = 'unavailable'
                facecam_conf = 0.0
                upd(jid, status='transcribing', progress=22, message='Facecam unavailable; continuing with gameplay-only layout')
                print('[Facecam] automatic detection unavailable; continuing in normal mode')
            else:
                facecam_status = facecam_crop.get('status', 'detected')
                facecam_conf = float(facecam_crop.get('confidence', 0.0))
                execute('UPDATE jobs SET facecam_crop=? WHERE id=?', (json.dumps(facecam_crop), jid))
                print(f"[Facecam] automatic crop={facecam_crop}")

        upd(jid, status='transcribing', progress=30, message='Transcribing locally with Faster-Whisper')
        segs, dur = transcribe(path)

        upd(jid, status='selecting', progress=55, message='ClipForge 3.0 Multi-Signal Fusion & AI Tournament')
        choices = choose_clips(segs, dur, job_id=jid, channel_slug=channel_slug, video_path=path)

        out = OUTPUT / f'{jid}_{Path(path).stem[:70]}'
        style_preset = "gaming_punchy"

        # Prevent duplicate clip records if job is re-run
        execute("DELETE FROM schedules WHERE clip_id IN (SELECT id FROM clips WHERE job_id=?) AND status NOT IN ('published')", (jid,))
        execute("DELETE FROM clips WHERE job_id=?", (jid,))

        used_titles = []
        for n, choice in enumerate(choices, 1):
            a, b, i, score = choice[0], choice[1], choice[2], choice[3]
            cand = getattr(choice, 'cand', {})
            review = cand.get('review', {})
            quality_score = cand.get('final_score', score)
            verdict = review.get('verdict', cand.get('tournament', {}).get('verdict', 'approved'))
            alt_hooks = review.get('alternative_hooks', [])
            signals_summary = json.dumps(cand.get('signals', {}))

            txt = ' '.join(
                s['text']
                for s in segs
                if s['end'] >= a and s['start'] <= b
            ).strip()

            if not alt_hooks:
                alt_hooks = generate_alternative_hooks(txt, topic_context=title, channel_slug=channel_slug)
            elif len(alt_hooks) < 3:
                extra_hooks = [
                    h for h in generate_alternative_hooks(txt, topic_context=title, channel_slug=channel_slug)
                    if h not in alt_hooks
                ]
                alt_hooks = (alt_hooks + extra_hooks)[:3]

            ai = generate_metadata(
                txt,
                channel_slug=channel_slug,
                source_title=title,
                hook_text=alt_hooks[0] if alt_hooks else '',
                avoid_titles=used_titles,
            )
            ai_title = ai.get('title', f'{title} — Clip {n}').strip()
            used_titles.append(ai_title)
            ai_title_options = ai.get('title_options') or [ai_title]
            ai_description = ai.get('description', '').strip()
            ai_hashtags = ai.get('hashtags', [])
            ai_provider = cand.get('ai_provider') or ai.get('ai_provider') or 'deterministic_fallback'
            if ai.get('hook_options'):
                for h in ai['hook_options']:
                    if h not in alt_hooks:
                        alt_hooks.append(h)
                alt_hooks = alt_hooks[:3]

            if not isinstance(ai_hashtags, list):
                ai_hashtags = []
            ai_hashtags = [str(x).strip() for x in ai_hashtags if str(x).strip()]

            default_hook = alt_hooks[0] if alt_hooks else ai_title
            selection_reason = (
                cand.get('tournament', {}).get('explanation')
                or cand.get('review', {}).get('hook_critique')
                or cand.get('reasoning')
                or ''
            ).strip()

            upd(
                jid,
                status='rendering',
                progress=min(95, 55 + n * 8),
                message=f'Rendering & verifying clip {n}/{len(choices)}'
            )

            mp4 = ''
            clip_status = 'ready_for_approval'
            content_status = 'ready_for_approval'
            qc_report = {'passed': False, 'status': 'pending', 'issues': [], 'warnings': [], 'metrics': {}}
            render_err = ''
            try:
                mp4 = render(
                    path, a, b, segs, out, n, style_preset=style_preset,
                    video_mode=video_mode, facecam_layout=facecam_layout,
                    facecam_crop=facecam_crop or {}, hook_text=default_hook
                )
                qc_report = verify_rendered_mp4(
                    mp4,
                    expected_duration=(b - a),
                    video_mode=video_mode,
                    facecam_layout=facecam_layout,
                )
                if cand.get('content_gate'):
                    qc_report['content_gate'] = cand['content_gate']
                if not qc_report.get('passed'):
                    clip_status = 'qc_failed'
                    content_status = 'rejected'
                    render_err = '; '.join(qc_report.get('issues') or ['Quality control check failed'])
            except Exception as render_exc:
                clip_status = 'render_failed'
                content_status = 'rejected'
                qc_report = {'passed': False, 'status': 'failed', 'issues': [str(render_exc)[:400]], 'warnings': [], 'metrics': {}}
                render_err = str(render_exc)[:400]

            execute(
                '''
                INSERT INTO clips
                (job_id, path, title, duration, transcript, description, hashtags, status, created_at, channel_slug, quality_score, reviewer_verdict, hook_options, selected_hook, signals_summary, tournament_rank, clip_uid, start_time, end_time, selection_reason, facecam_status, facecam_confidence, qc_status, qc_report, render_error, content_status, ai_provider, title_options)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ''',
                (
                    jid,
                    mp4,
                    ai_title,
                    round(b - a, 2),
                    txt,
                    ai_description,
                    json.dumps(ai_hashtags),
                    clip_status,
                    now(),
                    channel_slug,
                    quality_score,
                    verdict,
                    json.dumps(alt_hooks),
                    default_hook,
                    signals_summary,
                    n,
                    f'clip_{uuid4()}',
                    round(a, 2),
                    round(b, 2),
                    selection_reason,
                    facecam_status,
                    facecam_conf,
                    qc_report.get('status', 'failed'),
                    json.dumps(qc_report),
                    render_err,
                    content_status,
                    ai_provider,
                    json.dumps(ai_title_options),
                )
            )

        longform_created = 0
        if include_longform and dur >= 120.0:
            try:
                upd(jid, status='rendering', progress=96, message='Detecting missions & rendering 16:9 Long-Form video...')
                missions = detect_mission_boundaries(segs, dur, source_title=title)
                if missions:
                    picked = [m for m in missions if float(m.get('duration', 0)) >= 90.0][:3]
                    if not picked:
                        picked = [max(missions, key=lambda m: float(m.get('duration', 0)))]
                    raw_segs = [{'start': m['start'], 'end': m['end'], 'label': m.get('label', 'Mission')} for m in picked]
                    validated_segs = validate_segments(raw_segs, video_duration=dur)
                    chapters = generate_chapters_from_segments(validated_segs)
                    total_lf_dur = round(sum(s['duration'] for s in validated_segs), 2)

                    lf_outdir = OUTPUT / f"longform_{jid}_{Path(path).stem[:50]}"
                    lf_outdir.mkdir(parents=True, exist_ok=True)
                    lf_out_mp4 = lf_outdir / f"mission_{jid}.mp4"

                    logo_p = str(_active_logo_path()) if _active_logo_path() else None

                    mp4_lf = render_long_form_video(
                        source_path=path,
                        segments=validated_segs,
                        out_path=str(lf_out_mp4),
                        quality_preset='balanced',
                        preserve_resolution=True,
                        ass_path=None,
                        logo_path=logo_p,
                        audio_normalize=True,
                        remove_dead_air=False,
                    )
                    lf_qc = verify_rendered_mp4(mp4_lf, expected_duration=total_lf_dur, content_type='long_form')
                    lf_status = 'ready_for_approval' if lf_qc.get('passed') else 'qc_failed'
                    lf_content_status = 'ready_for_approval' if lf_qc.get('passed') else 'rejected'
                    lf_err = '' if lf_qc.get('passed') else '; '.join(lf_qc.get('issues') or ['QC failed'])

                    combined_txt = ' '.join(
                        s['text'] for s in segs
                        if any(s['end'] >= seg['start'] and s['start'] <= seg['end'] for seg in validated_segs)
                    ).strip()
                    lf_meta = generate_long_form_metadata(
                        transcript=combined_txt,
                        channel_slug=channel_slug,
                        source_title=title,
                        chapters=chapters,
                    )
                    execute(
                        '''
                        INSERT INTO clips
                        (job_id, path, title, duration, transcript, description, hashtags, status, created_at, channel_slug,
                         quality_score, reviewer_verdict, hook_options, selected_hook, clip_uid, start_time, end_time,
                         qc_status, qc_report, render_error, content_status, ai_provider, title_options,
                         content_type, chapters_json, segments_json)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        ''',
                        (
                            jid, mp4_lf, lf_meta['title'], total_lf_dur, combined_txt[:8000], lf_meta['description'],
                            json.dumps(lf_meta['hashtags']), lf_status, now(), channel_slug,
                            90.0 if lf_qc.get('passed') else 0.0, 'approved' if lf_qc.get('passed') else 'rejected',
                            json.dumps(lf_meta.get('hook_options', [])), (lf_meta.get('hook_options') or [''])[0],
                            f'clip_{uuid4()}', validated_segs[0]['start'], validated_segs[-1]['end'],
                            lf_qc.get('status', 'failed'), json.dumps(lf_qc), lf_err, lf_content_status,
                            lf_meta.get('ai_provider', 'deterministic_fallback'), json.dumps(lf_meta.get('title_options', [])),
                            'long_form', json.dumps(chapters), json.dumps(validated_segs),
                        )
                    )
                    longform_created = 1
            except Exception as lf_exc:
                print(f"[LongForm] Auto long-form generation skipped/failed for job {jid}: {lf_exc}")

        upd(jid, status='done', progress=100, message=f'Produced {len(choices)} Shorts + {longform_created} Long-Form video')

        # Lock newly created clips into publishing schedule immediately
        try:
            autoschedule()
        except Exception as auto_err:
            print(f"[AutoSchedule] Immediate schedule lock error: {auto_err}")

    except Exception as e:
        traceback.print_exc()
        upd(jid, status='failed', progress=0, message=str(e)[:500])
    finally:
        LOCK.release()


@app.post('/api/schedules')
def add(r: SReq):
    c = one('SELECT * FROM clips WHERE id=?', (r.clip_id,))
    if not c:
        raise HTTPException(404, 'Clip not found')

    channel = r.channel_slug or c.get('channel_slug', 'vexryn_gta6')
    content_type = c.get('content_type') or 'short'

    existing = one(
        "SELECT id, status FROM schedules WHERE clip_id=? AND channel_slug=? AND status NOT IN ('failed', 'cancelled')",
        (r.clip_id, channel)
    )
    if existing:
        raise HTTPException(409, f"Clip is already scheduled on {channel} (schedule {existing['id']})")

    platforms = list(r.platforms or ['youtube'])
    if content_type == 'long_form':
        platforms = [p for p in platforms if p == 'youtube']
        if not platforms:
            raise HTTPException(400, 'Long-form 16:9 videos can only be scheduled to YouTube')

    title = r.title or c['title'] or ''
    description = r.description or c.get('description', '') or ''
    hashtags = r.hashtags
    if not hashtags:
        raw = c.get('hashtags', '') or ''
        try:
            tags = json.loads(raw)
            hashtags = ' '.join(str(x) for x in tags) if isinstance(tags, list) else raw
        except Exception:
            hashtags = raw

    execute(
        '''
        INSERT INTO schedules
        (clip_id, run_at, title, description, hashtags, platforms, status, created_at, updated_at, platform_results, channel_slug, content_type)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
        ''',
        (
            r.clip_id,
            r.run_at,
            title,
            description,
            hashtags,
            json.dumps(platforms),
            'scheduled',
            now(),
            now(),
            '{}',
            channel,
            content_type,
        )
    )
    created = one('SELECT id FROM schedules WHERE clip_id=? AND channel_slug=? AND run_at=? ORDER BY id DESC', (r.clip_id, channel, r.run_at))
    if created:
        ensure_publication_records(created['id'], r.clip_id, platforms, channel_slug=channel)
    return {'ok': True}


@app.post('/api/schedules/multi')
def add_multi_schedule(r: MultiScheduleReq):
    c = one('SELECT * FROM clips WHERE id=?', (r.clip_id,))
    if not c:
        raise HTTPException(404, 'Clip not found')
    if not r.channel_slugs:
        raise HTTPException(400, 'Select at least one channel')

    content_type = c.get('content_type') or 'short'
    platforms = list(r.platforms or ['youtube'])
    if content_type == 'long_form':
        platforms = [p for p in platforms if p == 'youtube']
        if not platforms:
            raise HTTPException(400, 'Long-form 16:9 videos can only be scheduled to YouTube')

    ch_meta_map = {}
    if r.use_channel_metadata:
        try:
            ch_meta_map = json.loads(c.get('channel_metadata') or '{}')
        except Exception:
            ch_meta_map = {}

    created_ids = []
    skipped = []
    for slug in r.channel_slugs:
        existing = one(
            "SELECT id, status FROM schedules WHERE clip_id=? AND channel_slug=? AND status NOT IN ('failed', 'cancelled')",
            (r.clip_id, slug)
        )
        if existing:
            skipped.append({'channel_slug': slug, 'reason': f"Already active (schedule {existing['id']})"})
            continue

        cm = ch_meta_map.get(slug) or {}
        title = cm.get('title') or r.title or c['title'] or ''
        description = cm.get('description') or r.description or c.get('description', '') or ''
        raw_tags = cm.get('hashtags') or c.get('hashtags') or ''
        if r.hashtags:
            hashtags = r.hashtags
        elif isinstance(raw_tags, list):
            hashtags = ' '.join(str(x) for x in raw_tags)
        else:
            try:
                parsed_t = json.loads(raw_tags)
                hashtags = ' '.join(str(x) for x in parsed_t) if isinstance(parsed_t, list) else str(raw_tags)
            except Exception:
                hashtags = str(raw_tags)

        execute(
            '''
            INSERT INTO schedules
            (clip_id, run_at, title, description, hashtags, platforms, status, created_at, updated_at, platform_results, channel_slug, content_type)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            ''',
            (
                r.clip_id, r.run_at, title, description, hashtags,
                json.dumps(platforms), 'scheduled', now(), now(), '{}', slug, content_type,
            )
        )
        created = one('SELECT id FROM schedules WHERE clip_id=? AND channel_slug=? ORDER BY id DESC LIMIT 1', (r.clip_id, slug))
        if created:
            ensure_publication_records(created['id'], r.clip_id, platforms, channel_slug=slug)
            created_ids.append({'channel_slug': slug, 'schedule_id': created['id']})

    return {'ok': True, 'created': created_ids, 'skipped': skipped}


@app.put('/api/schedules/{sid}')
def edit(sid: int, r: SReq):
    existing = one('SELECT * FROM schedules WHERE id=?', (sid,))
    if not existing:
        raise HTTPException(404, 'Schedule not found')
    if existing['status'] == 'published':
        raise HTTPException(400, 'Published schedules cannot be edited')
    if existing['status'] == 'uploading':
        raise HTTPException(400, 'Schedule is currently uploading')

    c = one('SELECT id FROM clips WHERE id=?', (r.clip_id,))
    if not c:
        raise HTTPException(404, 'Clip not found')

    execute(
        '''
        UPDATE schedules
        SET clip_id=?, run_at=?, title=?, description=?, hashtags=?, platforms=?, status='scheduled', updated_at=?
        WHERE id=?
        ''',
        (r.clip_id, r.run_at, r.title, r.description, r.hashtags, json.dumps(r.platforms), now(), sid)
    )
    return {'ok': True}


@app.delete('/api/schedules/{sid}')
def delete(sid: int):
    s = one('SELECT * FROM schedules WHERE id=?', (sid,))
    if not s:
        raise HTTPException(404, 'Schedule not found')
    if s['status'] == 'published':
        raise HTTPException(400, 'Published schedule history cannot be deleted')
    execute('DELETE FROM schedules WHERE id=?', (sid,))
    return {'ok': True}


@app.post('/api/schedules/{sid}/retry')
def retry_schedule(sid: int):
    s = one('SELECT * FROM schedules WHERE id=?', (sid,))
    if not s:
        raise HTTPException(404, 'Schedule not found')

    # Failed history rows are permitted by the partial unique index, but a
    # retry must never reactivate one when another row already owns the clip.
    # Return an actionable conflict instead of leaking SQLite as HTTP 500.
    active = one(
        "SELECT id, status FROM schedules "
        "WHERE clip_id=? AND channel_slug=? AND id<>? AND status NOT IN ('failed','cancelled') "
        "ORDER BY id LIMIT 1",
        (s['clip_id'], s.get('channel_slug') or 'vexryn_gta6', sid)
    )
    if active:
        raise HTTPException(
            409,
            f"Clip {s['clip_id']} already has active schedule "
            f"{active['id']} ({active['status']}); retry that schedule instead."
        )

    execute(
        "UPDATE schedules SET status='scheduled', attempts=0, last_error=NULL, updated_at=? WHERE id=?",
        (now(), sid)
    )
    return {'ok': True, 'id': sid, 'status': 'scheduled'}


@app.post('/api/schedules/{sid}/publish-now')
def publish_now_endpoint(sid: int):
    s = one('SELECT * FROM schedules WHERE id=?', (sid,))
    if not s:
        raise HTTPException(404, 'Schedule not found')
    claimed = execute(
        "UPDATE schedules SET status='uploading', attempts=0, last_error=NULL, updated_at=? "
        "WHERE id=? AND status IN ('scheduled','failed','partially_published','pending_verification')",
        (now(), sid)
    )
    if not claimed:
        raise HTTPException(409, 'Schedule is already publishing or published')
    s_updated = one('SELECT * FROM schedules WHERE id=?', (sid,))
    threading.Thread(target=publish, args=(dict(s_updated), True), daemon=True).start()
    return {'ok': True, 'id': sid, 'message': 'Publishing started in background'}


@app.get('/api/automation/status')
def automation_status(channel: Optional[str] = None):
    ch_clause = "WHERE channel_slug=?" if (channel and channel != 'all') else ""
    ch_args = (channel,) if (channel and channel != 'all') else ()

    sched_rows = execute(
        f"SELECT status, count(*) as cnt FROM schedules {ch_clause} GROUP BY status",
        ch_args,
        fetch=True
    )
    sched_counts = {r['status']: r['cnt'] for r in sched_rows}

    # Clips awaiting review
    clip_ch_clause = "WHERE channel_slug=?" if (channel and channel != 'all') else ""
    used_clip_ids = {r['clip_id'] for r in execute("SELECT clip_id FROM schedules WHERE status NOT IN ('failed','cancelled')", fetch=True)}
    ready_clips = execute(f"SELECT id FROM clips {clip_ch_clause} {'AND' if clip_ch_clause else 'WHERE'} status='ready'", ch_args, fetch=True)
    awaiting_review = sum(1 for c in ready_clips if c['id'] not in used_clip_ids)

    # Active jobs
    active_jobs = execute("SELECT count(*) as cnt FROM jobs WHERE status IN ('queued', 'running', 'processing')", fetch=True)
    active_job_count = active_jobs[0]['cnt'] if active_jobs else 0

    ss = settings()
    is_running = (ss.get('auto_schedule_enabled') == '1' or ss.get('automation_mode') == 'full')

    published_count = sched_counts.get('published', 0)
    scheduled_count = sched_counts.get('scheduled', 0)
    uploading_count = sched_counts.get('uploading', 0)
    partial_count = sched_counts.get('partially_published', 0) + sched_counts.get('pending_verification', 0)
    failed_count = sched_counts.get('failed', 0) + partial_count
    ready_count = len(ready_clips)

    pipeline_stage = 1
    if published_count > 0:
        pipeline_stage = 7
    elif scheduled_count > 0 or uploading_count > 0:
        pipeline_stage = 6
    elif awaiting_review > 0:
        pipeline_stage = 5
    elif ready_count > 0:
        pipeline_stage = 4
    elif active_job_count > 0:
        pipeline_stage = 2

    return {
        'status': 'Running' if is_running else 'Standby',
        'is_running': is_running,
        'mode': ss.get('automation_mode', 'full'),
        'scheduled': scheduled_count,
        'published': published_count,
        'failed': failed_count,
        'awaiting_review': awaiting_review,
        'active_jobs': active_job_count,
        'pipeline_stage': pipeline_stage,
        'channel': channel or 'all'
    }


@app.post('/api/settings/mode')
def mode(r: ModeReq):
    if r.mode not in ('manual', 'review', 'full'):
        raise HTTPException(400, 'invalid mode')
    execute("INSERT OR REPLACE INTO settings(key,value) VALUES('automation_mode',?)", (r.mode,))
    return {'mode': r.mode}


@app.post('/api/settings/auto')
def auto(r: AutoReq):
    execute("INSERT OR REPLACE INTO settings(key,value) VALUES('auto_schedule_enabled',?)", ('1' if r.enabled else '0',))
    return {'enabled': r.enabled}


# ── CAMPAIGN LOGO API ─────────────────────────────────────────────────────────

ALLOWED_LOGO_EXTS = {'.png', '.webp', '.jpg', '.jpeg'}

def _active_logo_path() -> Optional[Path]:
    """Return the path of the active logo, or None."""
    ss = settings()
    name = ss.get('active_logo', '')
    if name:
        p = LOGOS / name
        if p.exists():
            return p
    # Fallback: pick default.png/webp if present
    for ext in ['.png', '.webp', '.jpg', '.jpeg']:
        p = LOGOS / f'default{ext}'
        if p.exists():
            return p
    return None

@app.get('/api/logo/active')
def get_active_logo():
    """Returns info about the currently active campaign logo."""
    p = _active_logo_path()
    if not p:
        return {'active': False, 'filename': None, 'preview_url': None}
    return {'active': True, 'filename': p.name, 'preview_url': f'/api/logo/preview/{p.name}'}

@app.get('/api/logo/list')
def list_logos():
    """Lists all logos available in the logos folder."""
    logos = []
    ss = settings()
    active_name = ss.get('active_logo', '')
    for f in sorted(LOGOS.iterdir()):
        if f.suffix.lower() in ALLOWED_LOGO_EXTS:
            logos.append({
                'filename': f.name,
                'preview_url': f'/api/logo/preview/{f.name}',
                'active': f.name == active_name,
            })
    return {'logos': logos}

@app.get('/api/logo/preview/{filename}')
def logo_preview(filename: str):
    """Serves a logo image file for preview."""
    safe = Path(filename).name
    p = LOGOS / safe
    if not p.exists() or p.suffix.lower() not in ALLOWED_LOGO_EXTS:
        raise HTTPException(404, 'Logo not found')
    return FileResponse(str(p))

@app.post('/api/logo/upload')
async def upload_logo(file: UploadFile = File(...), set_active: bool = Form(True)):
    """Upload a new logo PNG/WebP. Optionally set it as active immediately."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_LOGO_EXTS:
        raise HTTPException(400, f'Only PNG/WebP/JPG allowed, got {suffix}')
    safe_name = Path(file.filename).name
    dest = LOGOS / safe_name
    contents = await file.read()
    dest.write_bytes(contents)
    if set_active:
        execute("INSERT OR REPLACE INTO settings(key,value) VALUES('active_logo',?)", (safe_name,))
    return {'ok': True, 'filename': safe_name, 'active': set_active}

@app.post('/api/logo/activate/{filename}')
def activate_logo(filename: str):
    """Set an already-uploaded logo as the active campaign logo."""
    safe = Path(filename).name
    p = LOGOS / safe
    if not p.exists():
        raise HTTPException(404, 'Logo not found')
    execute("INSERT OR REPLACE INTO settings(key,value) VALUES('active_logo',?)", (safe,))
    return {'ok': True, 'active': safe}

@app.post('/api/logo/disable')
def disable_logo():
    """Disable logo overlay (no logo on rendered clips)."""
    execute("INSERT OR REPLACE INTO settings(key,value) VALUES('active_logo',?)", ('',))
    return {'ok': True, 'active': False}

@app.delete('/api/logo/{filename}')
def delete_logo(filename: str):
    """Delete a logo file permanently."""
    safe = Path(filename).name
    p = LOGOS / safe
    if not p.exists():
        raise HTTPException(404, 'Logo not found')
    ss = settings()
    if ss.get('active_logo') == safe:
        execute("INSERT OR REPLACE INTO settings(key,value) VALUES('active_logo',?)", ('',))
    p.unlink()
    return {'ok': True, 'deleted': safe}


@app.post('/api/auto-schedule')
def autoschedule():
    ss = settings()
    short_slots = json.loads(ss.get('daily_slots', '["08:00","14:00","20:00"]'))
    long_slots = json.loads(ss.get('long_daily_slots', '["18:00"]'))
    max_short_per_day = max(1, min(3, len(short_slots)))
    max_long_per_day = 1
    tz = ZoneInfo(ss.get('timezone', TIMEZONE))
    nowdt = datetime.now(tz)

    ready = [dict(r) for r in execute("SELECT id, title, description, hashtags, channel_slug, content_type FROM clips WHERE status='ready' ORDER BY id", fetch=True)]
    # Keep one schedule row per clip. Failed history must not be used as a
    # loophole to create a second row that later collides with retry.
    used_clips = {x['clip_id'] for x in execute("SELECT clip_id FROM schedules WHERE status != 'cancelled'", fetch=True)}

    daily_counts = {}
    existing = [dict(r) for r in execute("SELECT run_at, channel_slug, content_type FROM schedules WHERE status NOT IN ('failed','cancelled')", fetch=True)]
    for x in existing:
        try:
            dt = datetime.fromisoformat(x['run_at'])
            dt = dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
            date_str = dt.date().isoformat()
            ch = x.get('channel_slug') or 'all'
            ct = x.get('content_type') or 'short'
            key = (ch, ct, date_str)
            daily_counts[key] = daily_counts.get(key, 0) + 1
        except Exception:
            continue

    used_slots = set()
    for x in existing:
        try:
            dt = datetime.fromisoformat(x['run_at'])
            dt = dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)
            ch = x.get('channel_slug') or 'all'
            used_slots.add((ch, dt.isoformat()))
        except Exception:
            continue

    used_titles = {
        (x['channel_slug'] or 'vexryn_gta6', (x['title'] or '').strip().lower())
        for x in execute("SELECT channel_slug, title FROM schedules WHERE status IN ('scheduled','published','partially_published')", fetch=True)
        if (x['title'] or '').strip()
    }

    made = 0
    for c in ready:
        if c['id'] in used_clips:
            continue
        ch_slug_chk = c.get('channel_slug') or 'vexryn_gta6'
        t_norm = (c.get('title') or '').strip().lower()
        if t_norm and (ch_slug_chk, t_norm) in used_titles:
            continue
        # Concurrency safety: check DB directly
        if one("SELECT id FROM schedules WHERE clip_id=? AND status NOT IN ('failed','cancelled')", (c['id'],)):
            used_clips.add(c['id'])
            continue
        scheduled = False
        channel = c.get('channel_slug') or 'vexryn_gta6'
        ctype = c.get('content_type') or 'short'
        target_slots = long_slots if ctype == 'long_form' else short_slots
        target_cap = max_long_per_day if ctype == 'long_form' else max_short_per_day
        target_platforms = ['youtube'] if ctype == 'long_form' else ['youtube', 'instagram', 'facebook']

        for off in range(60):
            d = (nowdt + timedelta(days=off)).replace(hour=0, minute=0, second=0, microsecond=0)
            date_key = d.date().isoformat()
            if daily_counts.get((channel, ctype, date_key), 0) >= target_cap:
                continue

            for slot in target_slots:
                h, m = map(int, slot.split(':'))
                dt = d.replace(hour=h, minute=m)
                if dt <= nowdt:
                    continue
                run_at = dt.isoformat()
                if (channel, run_at) in used_slots:
                    continue

                hashtags = c['hashtags'] or ''
                try:
                    tags = json.loads(hashtags)
                    if isinstance(tags, list):
                        hashtags = ' '.join(str(x) for x in tags)
                except Exception:
                    pass

                execute(
                    '''
                    INSERT OR IGNORE INTO schedules (clip_id, run_at, title, description, hashtags, platforms, status, created_at, updated_at, platform_results, channel_slug, content_type)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''',
                    (c['id'], run_at, c['title'] or '', c['description'] or '', hashtags, json.dumps(target_platforms), 'scheduled', now(), now(), '{}', channel, ctype)
                )
                created = one('SELECT id FROM schedules WHERE clip_id=? AND run_at=?', (c['id'], run_at))
                if created:
                    ensure_publication_records(created['id'], c['id'], target_platforms)
                used_slots.add((channel, run_at))
                daily_counts[(channel, ctype, date_key)] = daily_counts.get((channel, ctype, date_key), 0) + 1
                used_clips.add(c['id'])
                made += 1
                scheduled = True
                break
            if scheduled:
                break

    return {'scheduled': made, 'short_slots_per_day': len(short_slots), 'long_slots_per_day': len(long_slots)}


def publisher():
    while True:
        try:
            cleanup_published_clips()
            ss = settings()
            if ss.get('auto_schedule_enabled') == '1':
                autoschedule()

            now_utc = datetime.now(timezone.utc)
            scheds = [
                dict(s) for s in execute(
                    "SELECT * FROM schedules WHERE status IN ('scheduled', 'partially_published', 'pending_verification') ORDER BY run_at",
                    fetch=True
                )
            ]
            for s in scheds:
                clip_row = one("SELECT status FROM clips WHERE id=?", (s['clip_id'],))
                if not clip_row or clip_row['status'] in ('rejected', 'qc_failed', 'render_failed', 'ready_for_approval'):
                    continue
                attempts = int(s['attempts'] or 0)
                if attempts >= PUBLISH_MAX_ATTEMPTS:
                    if s['status'] != 'partially_published':
                        execute(
                            "UPDATE schedules SET status='failed', last_error=?, updated_at=? WHERE id=?",
                            (f'Maximum publish attempts ({PUBLISH_MAX_ATTEMPTS}) reached', now(), s['id'])
                        )
                    continue

                try:
                    run_at = datetime.fromisoformat(s['run_at'])
                except Exception:
                    continue
                if run_at.tzinfo is None:
                    run_at = run_at.replace(tzinfo=ZoneInfo(TIMEZONE))
                run_at_utc = run_at.astimezone(timezone.utc)

                # Do not auto-retry stale partial/pending schedules older than 48h; manual Retry remains available.
                if s['status'] in ('partially_published', 'pending_verification') and (now_utc - run_at_utc) > timedelta(hours=48):
                    continue

                if attempts == 0:
                    if run_at_utc > now_utc:
                        continue
                else:
                    try:
                        updated_at = datetime.fromisoformat(s['updated_at'])
                    except Exception:
                        continue
                    if updated_at.tzinfo is None:
                        updated_at = updated_at.replace(tzinfo=timezone.utc)
                    else:
                        updated_at = updated_at.astimezone(timezone.utc)

                    retry_at = updated_at + timedelta(seconds=PUBLISH_RETRY_DELAY_SECONDS)
                    if retry_at > now_utc:
                        continue

                publish(dict(s))
        except Exception:
            traceback.print_exc()

        time.sleep(SCHEDULER_INTERVAL_SECONDS)


def publish(s, already_claimed=False):
    schedule_id = s['id']
    if s.get('status') == 'published':
        return

    raw_results = s.get('platform_results') or '{}'
    try:
        platform_results = json.loads(raw_results)
        if not isinstance(platform_results, dict):
            platform_results = {}
    except Exception:
        platform_results = {}

    current_attempts = int(s.get('attempts') or 0)
    if current_attempts >= PUBLISH_MAX_ATTEMPTS:
        execute(
            "UPDATE schedules SET status='failed', last_error=?, updated_at=? WHERE id=?",
            (f'Maximum publish attempts ({PUBLISH_MAX_ATTEMPTS}) reached', now(), schedule_id)
        )
        return

    try:
        # Claim the schedule atomically. Never steal an already 'uploading' row.
        if already_claimed:
            claimed = execute(
                "UPDATE schedules SET attempts=attempts+1, updated_at=? WHERE id=? AND status='uploading'",
                (now(), schedule_id)
            )
        else:
            claimed = execute(
                "UPDATE schedules SET status='uploading', attempts=attempts+1, updated_at=? "
                "WHERE id=? AND status IN ('scheduled', 'partially_published', 'pending_verification')",
                (now(), schedule_id)
            )
        if not claimed:
            return
        print(f"[Scheduler] Publishing schedule #{schedule_id}: {(s.get('title') or '')[:50]}", flush=True)
        c = one('SELECT * FROM clips WHERE id=?', (s['clip_id'],))
        if not c:
            raise ValueError(f"Clip {s['clip_id']} not found")

        path = c['path']
        title = s['title'] or c['title'] or ''
        description = s['description'] or c.get('description', '') or ''
        hashtags = s['hashtags'] or ''

        if hashtags and hashtags.strip().lower() not in description.lower():
            description = f"{description}\n\n{hashtags}".strip()

        platforms = json.loads(s['platforms'] or '[]')
        errors = {}

        for p in platforms:
            if p in platform_results and platform_results[p].get('ok'):
                continue
            try:
                channel_slug = s.get('channel_slug') or c.get('channel_slug') or 'vexryn_gta6'
                content_type = c.get('content_type') or s.get('content_type') or 'short'
                if content_type == 'long_form' and p in ('instagram', 'facebook'):
                    platform_results[p] = {
                        'ok': False,
                        'status': 'skipped',
                        'error': 'Long-form 16:9 videos are not sent to Reels/Facebook.',
                    }
                    continue
                if p == 'youtube':
                    def _yt_prog(pct):
                        execute("UPDATE schedules SET upload_progress=?, updated_at=? WHERE id=?", (pct, now(), schedule_id))
                    tag_list = [t.strip() for t in str(hashtags or '').split() if t.strip()]
                    vid = youtube_upload(
                        path, title, description,
                        channel_slug=channel_slug,
                        tags=tag_list,
                        progress_callback=_yt_prog,
                    )
                    url = f'https://youtu.be/{vid}' if vid else ''
                    platform_results[p] = {'ok': True, 'id': vid, 'url': url, 'published_at': now()}
                elif p == 'facebook':
                    token, page_id, _ = get_meta_credentials(channel_slug)
                    vid = None
                    if platform_results.get(p, {}).get('status') == 'unknown':
                        recovered = _recover_recent_facebook_video(page_id, token, title, wait_seconds=0, max_age_seconds=3600)
                        if recovered and recovered.get('id'):
                            vid = recovered['id']
                            print(f"[Scheduler] Schedule #{schedule_id} facebook recovered existing Video ID: {vid}", flush=True)
                    if not vid:
                        vid = meta_upload(path, title, description, 'facebook', channel_slug=channel_slug)
                    url = f'https://www.facebook.com/{page_id}/videos/{vid}' if vid and page_id else ''
                    platform_results[p] = {'ok': True, 'id': vid, 'url': url, 'published_at': now()}
                elif p == 'instagram':
                    token, _, ig_id = get_meta_credentials(channel_slug)
                    vid = None
                    if platform_results.get(p, {}).get('status') == 'unknown':
                        recovered = _recover_recent_instagram_media(ig_id, token, title, wait_seconds=0, max_age_seconds=3600)
                        if recovered and recovered.get('id'):
                            vid = recovered['id']
                            print(f"[Scheduler] Schedule #{schedule_id} instagram recovered existing Media ID: {vid}", flush=True)
                    if not vid:
                        vid = meta_upload(path, title, description, 'instagram', channel_slug=channel_slug)
                    permalink = None
                    try:
                        if token:
                            p_res = requests.get(
                                f'https://graph.facebook.com/v20.0/{vid}',
                                params={'fields': 'permalink', 'access_token': token},
                                timeout=10
                            )
                            if p_res.status_code == 200:
                                permalink = p_res.json().get('permalink')
                    except Exception:
                        pass
                    url = permalink or f'https://www.instagram.com/reel/{vid}/'
                    platform_results[p] = {'ok': True, 'id': vid, 'url': url, 'published_at': now()}
                else:
                    errors[p] = f'Unsupported platform {p}'

                # Persist each confirmed platform result immediately. If a
                # later platform fails or the worker dies, retries skip the
                # confirmed upload instead of creating a duplicate.
                execute(
                    "UPDATE schedules SET platform_results=?, updated_at=? WHERE id=?",
                    (json.dumps(platform_results), now(), schedule_id)
                )
                print(f"[Scheduler] Schedule #{schedule_id} {p} URL: {platform_results[p].get('url', '')}", flush=True)
            except Exception as pe:
                errors[p] = str(pe)
                # A timeout may happen after the remote API accepted the
                # upload. Do not blindly retry an uncertain request.
                uncertain = isinstance(pe, (requests.Timeout, requests.ConnectionError))
                platform_results[p] = {
                    'ok': False,
                    'error': str(pe),
                    'status': 'unknown' if uncertain else 'failed',
                    'failed_at': now()
                }
                execute(
                    "UPDATE schedules SET platform_results=?, updated_at=? WHERE id=?",
                    (json.dumps(platform_results), now(), schedule_id)
                )
                print(f"[Scheduler] Schedule #{schedule_id} {p} failed: {pe}", flush=True)

        execute(
            "UPDATE schedules SET platform_results=?, updated_at=? WHERE id=?",
            (json.dumps(platform_results), now(), schedule_id)
        )
        for platform in platforms:
            result = platform_results.get(platform, {})
            record_status = 'published' if result.get('ok') else ('verification_pending' if result.get('status') == 'unknown' else 'failed')
            execute(
                '''UPDATE publication_records
                   SET status=?, external_id=?, url=?, published_at=?, verified_at=?, error=?, updated_at=?
                   WHERE schedule_id=? AND platform=?''',
                (record_status, result.get('id'), result.get('url'), result.get('published_at'), result.get('published_at') if record_status == 'published' else None, result.get('error'), now(), schedule_id, platform)
            )

        all_ok = platforms and all(platform_results.get(p, {}).get('ok') for p in platforms)
        has_unknown = any(platform_results.get(p, {}).get('status') == 'unknown' for p in platforms)
        has_success = any(platform_results.get(p, {}).get('ok') for p in platforms)
        if all_ok:
            execute(
                "UPDATE schedules SET status='published', published_at=?, last_error=NULL, updated_at=? WHERE id=?",
                (now(), now(), schedule_id)
            )
        else:
            status_to_set = 'pending_verification' if has_unknown else ('partially_published' if has_success else ('failed' if current_attempts + 1 >= PUBLISH_MAX_ATTEMPTS else 'scheduled'))
            execute(
                "UPDATE schedules SET status=?, last_error=?, updated_at=? WHERE id=?",
                (status_to_set, json.dumps(errors), now(), schedule_id)
            )
    except Exception as e:
        status_to_set = 'failed' if current_attempts + 1 >= PUBLISH_MAX_ATTEMPTS else 'scheduled'
        execute(
            "UPDATE schedules SET status=?, last_error=?, updated_at=? WHERE id=?",
            (status_to_set, str(e)[:500], now(), schedule_id)
        )


def cleanup_published_clips():
    """Keep published clip files for 24 hours (1 day), then remove the MP4/ASS and empty dirs."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    cutoff_iso = cutoff.isoformat()
    rows = execute(
        '''
        SELECT s.clip_id, c.path
        FROM schedules s
        JOIN clips c ON c.id = s.clip_id
        WHERE s.status='published' AND s.published_at IS NOT NULL AND s.published_at <= ?
        ''',
        (cutoff_iso,),
        fetch=True
    )
    for row in rows:
        clip_id = row['clip_id']
        path_str = row['path']
        try:
            p = Path(path_str)
            if p.exists():
                p.unlink()
            ass_p = p.with_suffix('.ass')
            if ass_p.exists():
                ass_p.unlink()
            if p.parent != OUTPUT and p.parent.exists() and not any(p.parent.iterdir()):
                p.parent.rmdir()
        except Exception:
            continue
        execute("DELETE FROM clips WHERE id=?", (clip_id,))

    # Also remove raw downloaded VODs/partials older than 24h when no job is actively running.
    try:
        active_job = one(
            "SELECT id FROM jobs WHERE status IN ('downloading','detecting_facecam','transcribing','selecting','rendering','verifying','running') LIMIT 1"
        )
        if not active_job:
            dl_cutoff = cutoff.timestamp()
            for f in DOWNLOADS.iterdir():
                if f.is_file() and f.suffix.lower() in ('.mp4', '.mkv', '.webm', '.mov', '.part'):
                    if f.stat().st_mtime <= dl_cutoff:
                        try:
                            f.unlink()
                        except Exception:
                            pass
    except Exception:
        pass


# Background tasks are started via FastAPI startup event to avoid duplicate threads under -m app.main.


@app.get('/api/media')
def media(path: str):
    p = Path(path).resolve()
    if OUTPUT.resolve() not in p.parents and DATA.resolve() not in p.parents:
        raise HTTPException(403)
    return FileResponse(p)


HTML = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ClipForge 2.0 — Multi-Channel AI Content Factory</title>
<style>
:root {
    --bg-dark: #0c0d11;
    --card-bg: #14161d;
    --border: #232733;
    --text: #e6e9f0;
    --text-muted: #8b92a5;
    --accent-midnight: #9370db;
    --accent-vexryn: #00e676;
    --accent-gold: #f5b041;
}
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg-dark);
    color: var(--text);
    margin: 0;
    padding: 0;
}
header {
    background: #101218;
    border-bottom: 1px solid var(--border);
    padding: 14px 28px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 100;
}
.brand {
    font-size: 18px;
    font-weight: 800;
    letter-spacing: -0.5px;
    display: flex;
    align-items: center;
    gap: 10px;
}
.badge-version {
    font-size: 11px;
    padding: 2px 7px;
    border-radius: 12px;
    background: #2a2f3f;
    color: #a5b4fc;
    font-weight: 600;
}
.channel-switcher {
    display: flex;
    background: #181b24;
    border: 1px solid var(--border);
    border-radius: 30px;
    padding: 3px;
    gap: 4px;
}
.channel-btn {
    padding: 7px 18px;
    border-radius: 24px;
    border: none;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    background: transparent;
    color: var(--text-muted);
    transition: all 0.2s;
    display: flex;
    align-items: center;
    gap: 6px;
}
.channel-btn.active.midnight {
    background: #4b367c;
    color: #fff;
    box-shadow: 0 0 14px rgba(147, 112, 219, 0.4);
}
.channel-btn.active.vexryn {
    background: #007944;
    color: #fff;
    box-shadow: 0 0 14px rgba(0, 230, 118, 0.3);
}
.wrap {
    max-width: 1280px;
    margin: 0 auto;
    padding: 24px 20px 80px;
}
.grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    margin-bottom: 24px;
}
.card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.25);
}
.card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 16px;
}
h3 {
    margin: 0;
    font-size: 16px;
    font-weight: 700;
}
.row {
    display: flex;
    gap: 10px;
    align-items: center;
}
input, textarea, select, button {
    background: #0d0f14;
    color: #eee;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    box-sizing: border-box;
    font-size: 14px;
}
input:focus, textarea:focus, select:focus {
    outline: none;
    border-color: #556285;
}
button {
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s;
}
.btn-primary {
    background: #2563eb;
    border-color: #1d4ed8;
    color: #fff;
}
.btn-primary:hover {
    background: #1d4ed8;
}
.btn-midnight {
    background: #7c3aed;
    border-color: #6d28d9;
    color: #fff;
}
.btn-midnight:hover {
    background: #6d28d9;
}
.btn-vexryn {
    background: #059669;
    border-color: #047857;
    color: #fff;
}
.btn-vexryn:hover {
    background: #047857;
}
.small {
    font-size: 12px;
    color: var(--text-muted);
}
.clip-card {
    background: #181b24;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.clip-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.tag-badge {
    font-size: 11px;
    padding: 3px 8px;
    border-radius: 8px;
    font-weight: 700;
}
.tag-midnight { background: #3c246b; color: #d8b4fe; }
.tag-vexryn { background: #064e3b; color: #6ee7b7; }
.tag-score { background: #78350f; color: #fde68a; }
.tag-verdict { background: #1e3a8a; color: #bfdbfe; }
.hooks-container {
    background: #101218;
    border: 1px dashed #303646;
    border-radius: 8px;
    padding: 10px;
}
.hook-option {
    padding: 6px 10px;
    border-radius: 6px;
    font-size: 12px;
    cursor: pointer;
    background: #181a22;
    margin-top: 4px;
    border: 1px solid transparent;
    transition: all 0.15s;
}
.hook-option:hover {
    border-color: #4f5875;
}
.hook-option.selected {
    background: #1e293b;
    border-color: #38bdf8;
    color: #38bdf8;
    font-weight: 600;
}
.calendar-grid {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 8px;
    margin-top: 10px;
}
.day-cell {
    min-height: 120px;
    background: #12141c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
}
.sched-item {
    font-size: 11px;
    padding: 5px;
    background: #232733;
    border-radius: 6px;
    margin-top: 5px;
    cursor: pointer;
}
.sched-item.published { background: #064e3b; }
.sched-item.failed { background: #7f1d1d; }
.sched-item.uploading { background: #78350f; }
.modal-overlay {
    position: fixed;
    top:0; left:0; right:0; bottom:0;
    background: rgba(0,0,0,0.8);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 200;
}
.modal-overlay.active { display: flex; }
.modal {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    max-width: 650px;
    width: 90%;
    max-height: 85vh;
    overflow-y: auto;
}
@media(max-width: 860px) {
    .grid { grid-template-columns: 1fr; }
    header { flex-direction: column; gap: 12px; }
    .auto-stats-grid { grid-template-columns: repeat(2, 1fr) !important; }
    .pipeline-grid { grid-template-columns: repeat(2, 1fr) !important; }
}
.auto-stat-card {
    background: #141824;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    transition: transform 0.15s, border-color 0.15s;
}
.auto-stat-card:hover {
    border-color: #3b82f6;
    transform: translateY(-2px);
}
.pipeline-step {
    background: #171d2b;
    border: 1px solid #28334a;
    border-radius: 8px;
    padding: 10px 8px;
    text-align: center;
    transition: all 0.2s;
}
</style>
</head>
<body>

<header>
    <div class="brand">
        <span>🎬 ClipForge</span>
        <span class="badge-version">2.0 Factory</span>
    </div>

    <div class="channel-switcher" id="dynamic-channel-switcher">
        <button id="btn-vexryn" class="channel-btn active vexryn" onclick="switchChannel('vexryn_gta6')">
            🎮 Vexryn Main
        </button>
        <button id="btn-all" class="channel-btn" onclick="switchChannel('all')">
            🌟 All Vexryn Channels
        </button>
    </div>

    <div style="display: flex; gap: 8px;">
        <button onclick="togglePanel('channels-manager-panel')" style="font-size:12px;">📺 Channels</button>
        <button onclick="togglePanel('longform-panel')" style="font-size:12px;">🎬 Full Mission (16:9)</button>
        <button onclick="autoSchedule()" style="font-size:12px;">⚡ Auto-Schedule</button>
        <button onclick="loadAll()" style="font-size:12px;">🔄 Refresh</button>
    </div>
</header>

<div class="wrap">

    <!-- MULTI-CHANNEL VEXRYN MANAGER -->
    <div id="channels-manager-panel" class="card" style="margin-bottom: 24px; border-color: #1d4ed8; display:none;">
        <div class="card-header">
            <h3>📺 Vexryn Multi-Channel Manager</h3>
            <span class="tag-badge tag-vexryn">Independent OAuth & Scheduling</span>
        </div>
        <div id="channels-list" style="display:flex; flex-direction:column; gap:8px; margin-bottom:14px;"></div>
        <div class="row" style="gap:8px; align-items:center;">
            <input id="new-ch-slug" placeholder="Slug (e.g. vexryn_gaming_2)" style="flex:1;">
            <input id="new-ch-name" placeholder="Display Name (e.g. Vexryn Gaming 2)" style="flex:1;">
            <input id="new-ch-secret" placeholder="OAuth client secret (default: client_secret_vexryn.json)" style="flex:1;">
            <button class="btn-vexryn" onclick="addNewChannel()">➕ Add Channel</button>
        </div>
    </div>

    <!-- MODE B: FULL-LENGTH MISSION / LONG-FORM 16:9 STUDIO -->
    <div id="longform-panel" class="card" style="margin-bottom: 24px; border-color: #0e7490; display:none;">
        <div class="card-header">
            <h3>🎬 Mode B: Full Mission & Long-Form Video (16:9)</h3>
            <span class="tag-badge" style="background:#164e63; color:#67e8f9;">5–60+ Min · Horizontal 16:9</span>
        </div>
        <p class="small" style="margin-top:-8px; margin-bottom:14px;">
            Extract complete GTA missions or gameplay sessions via AI-assisted boundary detection or manual timestamps. Preserves 16:9 framing and uses stream-copy when no filters are needed.
        </p>
        <div style="display:flex; flex-direction:column; gap:10px;">
            <div class="row">
                <input id="lf-url" placeholder="YouTube/Twitch URL (or leave blank if using local path)" style="flex:2;">
                <input id="lf-source-path" placeholder="Optional local MP4 path (e.g. data/downloads/...)" style="flex:2;">
                <input id="lf-title" placeholder="Mission / Video Title" style="flex:1;">
            </div>
            <div class="row" style="align-items:center;">
                <input id="lf-segments" placeholder='Segments JSON e.g. [{"start":"00:00","end":"12:30","label":"Heist Setup"}]' style="flex:3;">
                <button onclick="detectMissionsAI()" style="background:#0e7490; color:#fff;">🧠 AI Detect Missions</button>
                <button class="btn-vexryn" onclick="produceLongForm()">🚀 Render 16:9 Mission</button>
            </div>
            <div class="row" style="gap:14px; font-size:12px; color:#cbd5e1; flex-wrap:wrap;">
                <label>Quality:
                    <select id="lf-quality">
                        <option value="fast">Fast (QSV if available)</option>
                        <option value="balanced" selected>Balanced</option>
                        <option value="high">High</option>
                    </select>
                </label>
                <label><input type="checkbox" id="lf-preserve-res" checked> Preserve Source Resolution</label>
                <label><input type="checkbox" id="lf-subtitles"> Burn 16:9 Subtitles</label>
                <label><input type="checkbox" id="lf-logo" checked> Vexryn Watermark</label>
                <label><input type="checkbox" id="lf-loudnorm" checked> Audio Normalize</label>
                <label><input type="checkbox" id="lf-deadair"> Trim Dead Air</label>
                <label><input type="checkbox" id="lf-per-ch-meta"> Generate Per-Channel Metadata</label>
            </div>
            <div id="lf-missions-preview" class="small" style="color:#a5f3fc;"></div>
            <div id="lf-status" class="small" style="color:#67e8f9; font-weight:600; display:none;"></div>
        </div>
    </div>

    <!-- VEXRYN GAMEPLAY CLIPPER (MODE A: SHORTS) -->
    <div id="vexryn-panel" class="card" style="margin-bottom: 24px; border-color: #064e3b; display:block;">
        <div class="card-header">
            <h3>🎮 Vexryn (GTA 6) — Multi-Signal Intelligence 3.0</h3>
            <span class="tag-badge tag-vexryn">Audio + Visual + Speech + Tournament</span>
        </div>
        <p class="small" style="margin-top:-8px; margin-bottom:14px;">
            Provide a YouTube or Twitch gameplay URL. Faster-Whisper transcribes speech, OpenCV analyzes visual motion velocity & stunt cuts, and audio detectors catch screams, laughs, and explosions. The AI Clip Tournament ranks the best moments before rendering.
        </p>
        <div class="row">
            <input id="yt-url" placeholder="Paste YouTube or Twitch gameplay URL..." style="flex:2;">
            <select id="video-mode" title="Video mode">
                <option value="streamer" selected>Streamer Facecam (Auto)</option>
                <option value="normal">Normal (Full Screen)</option>
            </select>
            <select id="facecam-layout" title="Facecam layout">
                <option value="top" selected>Facecam top + Gameplay bottom</option>
                <option value="pip">Picture-in-picture</option>
                <option value="bottom">Facecam bottom</option>
                <option value="side_by_side">Side-by-side</option>
            </select>
            <button class="btn-vexryn" onclick="startClipJob()">🚀 Run Multi-Signal Tournament & Clip</button>
        </div>
        <div class="small" style="margin-top:8px; color:#94a3b8; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <span>Streamer mode automatically detects and pads the largest consistent face locally. Optional x/y/w/h values override detection.</span>
            <label style="display:flex; align-items:center; gap:6px; color:#e2e8f0; font-weight:600; cursor:pointer;">
                <input type="checkbox" id="include-longform" checked> Also create 16:9 Long-Form Video
            </label>
        </div>
        <div class="row" style="margin-top:8px;">
            <input id="facecam-x" type="number" min="0" placeholder="Facecam X">
            <input id="facecam-y" type="number" min="0" placeholder="Facecam Y">
            <input id="facecam-w" type="number" min="1" placeholder="Facecam W">
            <input id="facecam-h" type="number" min="1" placeholder="Facecam H">
        </div>
        <div id="job-progress" style="margin-top:12px; display:none;">
            <div class="small" id="job-msg" style="margin-bottom:4px; font-weight:600;"></div>
            <div style="background:#202430; height:6px; border-radius:3px; overflow:hidden;">
                <div id="job-bar" style="background:#00e676; height:100%; width:0%; transition:width 0.3s;"></div>
            </div>
        </div>

        <!-- 3.0 LIVE SIGNAL METRICS & LEARNING -->
        <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:10px; margin-top:16px; padding-top:14px; border-top:1px solid #1f2937;">
            <div style="background:#111827; padding:10px; border-radius:8px; border:1px solid #1e293b; text-align:center;">
                <div style="font-size:18px;">🔊</div>
                <div style="font-size:12px; font-weight:700; color:#38bdf8;">Audio Reaction</div>
                <div class="small">Loudness & Shouts</div>
            </div>
            <div style="background:#111827; padding:10px; border-radius:8px; border:1px solid #1e293b; text-align:center;">
                <div style="font-size:18px;">🎬</div>
                <div style="font-size:12px; font-weight:700; color:#4ade80;">OpenCV Motion</div>
                <div class="small">Chases & Crashes</div>
            </div>
            <div style="background:#111827; padding:10px; border-radius:8px; border:1px solid #1e293b; text-align:center;">
                <div style="font-size:18px;">💬</div>
                <div style="font-size:12px; font-weight:700; color:#facc15;">Speech & Dialogue</div>
                <div class="small">Punchlines & Banter</div>
            </div>
            <div style="background:#111827; padding:10px; border-radius:8px; border:1px solid #1e293b; text-align:center;">
                <div style="font-size:18px;">🏆</div>
                <div style="font-size:12px; font-weight:700; color:#f472b6;">AI Tournament</div>
                <div class="small" id="learned-bias-text">Adaptive: 1.0x</div>
            </div>
        </div>
    </div>

    <!-- ⚡ AUTOMATION DASHBOARD -->
    <div id="automation-dashboard" class="card" style="margin-bottom: 24px; border-color: #2563eb; background: linear-gradient(180deg, #131722 0%, #0e1017 100%);">
        <div class="card-header" style="margin-bottom: 14px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <h3 style="font-size:17px; display:flex; align-items:center; gap:8px;">
                    <span>⚡ Automation Dashboard</span>
                </h3>
                <span id="auto-status-pill" class="tag-badge" style="background:#064e3b; color:#34d399; font-weight:700; padding:4px 10px; font-size:12px; border-radius:20px; display:flex; align-items:center; gap:6px;">
                    <span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10b981; box-shadow:0 0 8px #10b981;"></span>
                    <span id="auto-status-text">Status: Running</span>
                </span>
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
                <button onclick="loadAutomationStatus()" style="font-size:12px; padding:4px 10px; background:#1e293b; border-color:#334155;">🔄 Update Stats</button>
            </div>
        </div>

        <!-- 4 METRIC CARDS -->
        <div class="auto-stats-grid" style="display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-bottom:20px;">
            <div class="auto-stat-card" style="border-left:4px solid #38bdf8;">
                <div class="small" style="color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">Scheduled</div>
                <div id="stat-scheduled" style="font-size:28px; font-weight:800; color:#38bdf8; margin-top:4px;">0</div>
                <div class="small" style="color:#64748b; margin-top:2px;">Locked in queue</div>
            </div>
            <div class="auto-stat-card" style="border-left:4px solid #10b981;">
                <div class="small" style="color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">Published</div>
                <div id="stat-published" style="font-size:28px; font-weight:800; color:#10b981; margin-top:4px;">0</div>
                <div class="small" style="color:#64748b; margin-top:2px;">Live on YT / FB / IG</div>
            </div>
            <div class="auto-stat-card" style="border-left:4px solid #ef4444;">
                <div class="small" style="color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">Failed</div>
                <div id="stat-failed" style="font-size:28px; font-weight:800; color:#ef4444; margin-top:4px;">0</div>
                <div class="small" style="color:#64748b; margin-top:2px;">Visible & retryable</div>
            </div>
            <div class="auto-stat-card" style="border-left:4px solid #f59e0b;">
                <div class="small" style="color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">Awaiting Review</div>
                <div id="stat-awaiting" style="font-size:28px; font-weight:800; color:#f59e0b; margin-top:4px;">0</div>
                <div class="small" style="color:#64748b; margin-top:2px;">Ready to schedule</div>
            </div>
        </div>

        <!-- 7-STEP PUBLISHING PIPELINE -->
        <div style="background:#0f131c; border:1px solid #1f293d; border-radius:10px; padding:14px 16px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <span style="font-size:12px; font-weight:700; color:#cbd5e1; text-transform:uppercase; letter-spacing:0.5px;">Publishing Pipeline</span>
                <span id="pipeline-status-text" class="small" style="color:#38bdf8; font-weight:600;">Active Flow</span>
            </div>
            <div class="pipeline-grid" style="display:grid; grid-template-columns: repeat(7, 1fr); gap:8px;" id="pipeline-steps-container">
                <div class="pipeline-step" id="step-1">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 1</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Video received</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">📥</div>
                </div>
                <div class="pipeline-step" id="step-2">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 2</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Best clips identified</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">🔍</div>
                </div>
                <div class="pipeline-step" id="step-3">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 3</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">AI review completed</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">🏆</div>
                </div>
                <div class="pipeline-step" id="step-4">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 4</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Video edited</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">🎬</div>
                </div>
                <div class="pipeline-step" id="step-5">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 5</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Human approval</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">🔒</div>
                </div>
                <div class="pipeline-step" id="step-6">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 6</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Scheduled</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">⏳</div>
                </div>
                <div class="pipeline-step" id="step-7">
                    <div style="font-size:11px; font-weight:700; color:#94a3b8; margin-bottom:4px;">STEP 7</div>
                    <div style="font-size:12px; font-weight:600; color:#e2e8f0; line-height:1.2;">Published & verified</div>
                    <div class="pipeline-icon" style="font-size:14px; margin-top:6px;">🚀</div>
                </div>
            </div>
        </div>
    </div>

    <div class="grid">
        <!-- RECENT JOBS & STATUS -->
        <div class="card">
            <div class="card-header">
                <h3>Processing Queue & Jobs</h3>
                <span id="queue-count" class="small">0 active</span>
            </div>
            <div id="jobs-list" style="max-height:260px; overflow-y:auto;"></div>
        </div>

        <!-- PUBLISHING & CHANNELS STATUS -->
        <div class="card">
            <div class="card-header">
                <h3>Automation & Integrations</h3>
                <span class="tag-badge tag-verdict">6 Slots / Day</span>
            </div>
            <div class="row" style="margin-bottom:12px;">
                <label class="small" style="flex:1;">Automation Mode:</label>
                <select id="auto-mode" onchange="changeMode()" style="flex:2;">
                    <option value="review">Review (Approval Required)</option>
                    <option value="full">Full Automation</option>
                    <option value="manual">Manual</option>
                </select>
            </div>
            <div class="row" style="margin-bottom:12px;">
                <label class="small" style="flex:1;">Auto-Schedule:</label>
                <input type="checkbox" id="auto-enabled" onchange="toggleAutoSchedule()" style="width:20px; height:20px; flex:none;">
                <span class="small">Fill daily slots automatically</span>
            </div>
            <div id="providers-status" style="font-size:12px; color:var(--text-muted); padding-top:8px; border-top:1px solid var(--border);"></div>
        </div>

        <!-- CAMPAIGN LOGO OVERLAY -->
        <div class="card">
            <div class="card-header">
                <h3>🎯 Campaign Logo Overlay</h3>
                <span id="logo-status-badge" class="tag-badge" style="background:#1e3a5f; color:#7dd3fc;">Loading…</span>
            </div>
            <div style="font-size:12px; color:var(--text-muted); margin-bottom:12px;">
                Logo is burned bottom-right on every rendered clip. PNG/WebP with transparency recommended.
                Drop the GTA Clipper (or any campaign) logo here and it will apply to all future clips.
            </div>

            <!-- Active logo preview -->
            <div id="logo-active-preview" style="display:flex; align-items:center; gap:14px; background:#0f172a; border:1px solid var(--border); border-radius:8px; padding:12px; margin-bottom:14px;">
                <div id="logo-thumb-wrap" style="width:90px; height:90px; display:flex; align-items:center; justify-content:center; background:#1e293b; border-radius:6px; overflow:hidden; flex-shrink:0;">
                    <span id="logo-no-thumb" style="font-size:28px;">🚫</span>
                    <img id="logo-thumb" src="" alt="Active Logo" style="max-width:86px; max-height:86px; display:none; object-fit:contain;">
                </div>
                <div style="flex:1;">
                    <div style="font-size:13px; font-weight:700; color:#e2e8f0;" id="logo-active-name">No logo active</div>
                    <div style="font-size:11px; color:var(--text-muted); margin-top:4px;">Clips render without a logo until you upload or activate one.</div>
                    <div style="margin-top:10px; display:flex; gap:8px; flex-wrap:wrap;">
                        <button onclick="disableLogo()" style="background:#7f1d1d; border-color:#991b1b; padding:5px 12px; font-size:11px; border-radius:5px; cursor:pointer;">❌ Disable Logo</button>
                    </div>
                </div>
            </div>

            <!-- Position & opacity controls -->
            <div class="row" style="margin-bottom:10px; gap:12px; flex-wrap:wrap;">
                <label class="small" style="flex:none; align-self:center;">Position:</label>
                <select id="logo-position" onchange="saveLogoSettings()" style="flex:1; min-width:130px;">
                    <option value="bottom_right">Bottom Right ↘</option>
                    <option value="bottom_left">Bottom Left ↙</option>
                    <option value="top_right">Top Right ↗</option>
                    <option value="top_left">Top Left ↖</option>
                </select>
                <label class="small" style="flex:none; align-self:center;">Size:</label>
                <select id="logo-scale" onchange="saveLogoSettings()" style="flex:1; min-width:110px;">
                    <option value="0.12">Small (12%)</option>
                    <option value="0.18" selected>Medium (18%)</option>
                    <option value="0.25">Large (25%)</option>
                    <option value="0.32">XL (32%)</option>
                </select>
                <label class="small" style="flex:none; align-self:center;">Opacity:</label>
                <input type="range" id="logo-opacity" min="40" max="100" value="92" oninput="document.getElementById('logo-opacity-val').innerText=this.value+'%'" onchange="saveLogoSettings()" style="flex:1; min-width:80px;">
                <span id="logo-opacity-val" class="small" style="flex:none; width:36px;">92%</span>
            </div>

            <!-- Upload new logo -->
            <div style="border-top:1px solid var(--border); padding-top:12px; margin-top:4px;">
                <div class="small" style="margin-bottom:8px; font-weight:700; color:#94a3b8;">Upload New Logo</div>
                <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
                    <input type="file" id="logo-file-input" accept=".png,.webp,.jpg,.jpeg" style="font-size:12px; color:#e2e8f0; flex:1; min-width:0;" onchange="previewUploadedLogo(this)">
                    <button onclick="uploadLogo()" style="padding:6px 14px; font-size:12px; border-radius:5px; cursor:pointer; background:#1d4ed8; border-color:#2563eb; font-weight:700;">⬆ Upload & Set Active</button>
                </div>
                <div id="logo-upload-preview" style="margin-top:10px; display:none; align-items:center; gap:10px;">
                    <img id="logo-upload-thumb" src="" style="max-height:60px; max-width:120px; border-radius:4px; border:1px solid var(--border); object-fit:contain;">
                    <span id="logo-upload-name" class="small" style="color:#94a3b8;"></span>
                </div>
            </div>

            <!-- Library of saved logos -->
            <div style="border-top:1px solid var(--border); padding-top:12px; margin-top:12px;">
                <div class="small" style="margin-bottom:8px; font-weight:700; color:#94a3b8;">Saved Logos (click to activate)</div>
                <div id="logo-library" style="display:flex; flex-wrap:wrap; gap:10px; min-height:48px;">
                    <span class="small" style="color:var(--text-muted);">No logos saved yet.</span>
                </div>
            </div>
        </div>
    </div>

    <!-- CONTENT LIBRARY & SMART HOOKS -->
    <div class="card" style="margin-bottom: 24px;">
        <div class="card-header">
            <h3>🎬 Ready Clips</h3>
            <div style="display:flex; align-items:center; gap:10px;">
                <span id="clip-count" class="small">0 clips</span>
                <button onclick="clearAllClips()" style="background:#7f1d1d; border-color:#991b1b; padding:5px 12px; font-size:12px; font-weight:700; border-radius:6px; cursor:pointer;">🗑️ Clear All Clips</button>
            </div>
        </div>
        <div id="clips-list" style="max-height: 650px; overflow-y: auto;"></div>
    </div>

    <!-- 3.0 AI TOURNAMENT & LEARNING CENTER -->
    <div id="tournament-panel" class="card" style="margin-bottom: 24px; display:none;">
        <div class="card-header">
            <h3>🏆 AI Clip Tournament & Learning Center</h3>
            <span id="learning-stats-badge" class="tag-badge tag-score">Learned Preferences: 0 votes</span>
        </div>
        <div style="font-size:12px; color:var(--text-muted); margin-bottom:12px;">
            Weighted criteria: <b>Entertainment (25%)</b>, <b>Visual Motion (20%)</b>, <b>Humor/Reactions (20%)</b>, <b>Opening Hook (15%)</b>, <b>Complete Story (10%)</b>, <b>Audio Quality (10%)</b>.
        </div>
        <div id="tournament-list" style="max-height: 320px; overflow-y: auto;">
            <div class="small" style="padding:10px;">Run a video above to see live tournament contender rankings and evidence.</div>
        </div>
    </div>

    <!-- CONTENT CALENDAR -->
    <div class="card">
        <div class="card-header">
            <h3>📅 Content Publishing Calendar</h3>
            <span class="small">Scheduled Multi-Platform Posts</span>
        </div>
        <div class="calendar-grid" id="calendar-view"></div>
    </div>

    <!-- ───────────────────────────────────────── -->
    <!-- 📊 ANALYTICS DASHBOARD                    -->
    <!-- ───────────────────────────────────────── -->
    <div id="analytics-panel" class="card" style="margin-top:24px; border-color:#7c3aed; background:linear-gradient(180deg,#13111f 0%,#0e0d16 100%);">
        <div class="card-header" style="margin-bottom:16px;">
            <div style="display:flex; align-items:center; gap:12px;">
                <h3 style="font-size:17px;">📊 Analytics Dashboard</h3>
                <span id="analytics-days-label" style="font-size:12px; color:#a78bfa; font-weight:600;">Last 28 days</span>
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
                <select id="analytics-days" onchange="loadAnalytics()" style="font-size:12px; padding:4px 8px; background:#1a1625; border-color:#4c1d95;">
                    <option value="7">Last 7 days</option>
                    <option value="28" selected>Last 28 days</option>
                    <option value="90">Last 90 days</option>
                </select>
                <button onclick="loadAnalytics()" style="font-size:12px; padding:4px 10px; background:#4c1d95; border-color:#7c3aed; color:#e9d5ff;">🔄 Refresh</button>
            </div>
        </div>

        <!-- PLATFORM TABS -->
        <div style="display:flex; gap:0; border-bottom:1px solid #2d1b69; margin-bottom:20px;">
            <button class="atab active" id="atab-yt"   onclick="switchAnalyticsTab('yt')"   style="padding:8px 18px; background:transparent; border:none; border-bottom:2px solid #00e676; color:#00e676; font-weight:700; font-size:13px; cursor:pointer;">▶ YouTube</button>
            <button class="atab"        id="atab-ig"   onclick="switchAnalyticsTab('ig')"   style="padding:8px 18px; background:transparent; border:none; border-bottom:2px solid transparent; color:#a78bfa; font-weight:600; font-size:13px; cursor:pointer;">📸 Instagram</button>
            <button class="atab"        id="atab-fb"   onclick="switchAnalyticsTab('fb')"   style="padding:8px 18px; background:transparent; border:none; border-bottom:2px solid transparent; color:#a78bfa; font-weight:600; font-size:13px; cursor:pointer;">👥 Facebook</button>
        </div>

        <!-- YOUTUBE TAB -->
        <div id="analytics-yt">
            <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px;">
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #ff0000; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Subscribers</div>
                    <div id="yt-subscribers" style="font-size:28px; font-weight:800; color:#ff4444; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #00e676; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Period Views</div>
                    <div id="yt-period-views" style="font-size:28px; font-weight:800; color:#00e676; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #38bdf8; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Watch Time (hrs)</div>
                    <div id="yt-watch-time" style="font-size:28px; font-weight:800; color:#38bdf8; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #f59e0b; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Likes</div>
                    <div id="yt-likes" style="font-size:28px; font-weight:800; color:#f59e0b; margin-top:4px;">—</div>
                </div>
            </div>
            <div style="margin-bottom:14px; font-size:13px; font-weight:700; color:#94a3b8;">📹 Recent Videos</div>
            <div id="yt-recent-videos" style="display:flex; flex-direction:column; gap:8px; max-height:300px; overflow-y:auto;"></div>
        </div>

        <!-- INSTAGRAM TAB -->
        <div id="analytics-ig" style="display:none;">
            <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px;">
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #e1306c; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Followers</div>
                    <div id="ig-followers" style="font-size:28px; font-weight:800; color:#e1306c; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #f77737; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Reach</div>
                    <div id="ig-reach" style="font-size:28px; font-weight:800; color:#f77737; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #833ab4; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Impressions</div>
                    <div id="ig-impressions" style="font-size:28px; font-weight:800; color:#833ab4; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #fcaf45; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Profile Views</div>
                    <div id="ig-profile-views" style="font-size:28px; font-weight:800; color:#fcaf45; margin-top:4px;">—</div>
                </div>
            </div>
            <div style="margin-bottom:14px; font-size:13px; font-weight:700; color:#94a3b8;">📸 Recent Reels / Posts</div>
            <div id="ig-recent-media" style="display:flex; flex-direction:column; gap:8px; max-height:300px; overflow-y:auto;"></div>
        </div>

        <!-- FACEBOOK TAB -->
        <div id="analytics-fb" style="display:none;">
            <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px;">
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #1877f2; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Page Fans</div>
                    <div id="fb-fans" style="font-size:28px; font-weight:800; color:#1877f2; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #42b72a; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Post Reach</div>
                    <div id="fb-reach" style="font-size:28px; font-weight:800; color:#42b72a; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #f0a500; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Video Views</div>
                    <div id="fb-video-views" style="font-size:28px; font-weight:800; color:#f0a500; margin-top:4px;">—</div>
                </div>
                <div style="background:#0d1117; border:1px solid #1a2744; border-left:4px solid #e14d4d; border-radius:10px; padding:14px;">
                    <div style="font-size:11px; color:#94a3b8; text-transform:uppercase; font-weight:700; letter-spacing:.5px;">Engagements</div>
                    <div id="fb-engagements" style="font-size:28px; font-weight:800; color:#e14d4d; margin-top:4px;">—</div>
                </div>
            </div>
            <div style="margin-bottom:14px; font-size:13px; font-weight:700; color:#94a3b8;">👥 Recent Posts</div>
            <div id="fb-recent-posts" style="display:flex; flex-direction:column; gap:8px; max-height:300px; overflow-y:auto;"></div>
        </div>

        <div id="analytics-loading" style="display:none; text-align:center; padding:40px; color:#a78bfa; font-weight:600;">⏳ Fetching live analytics…</div>
        <div id="analytics-error"  style="display:none; text-align:center; padding:20px; color:#ef4444; font-size:13px;"></div>
    </div>

    <!-- ───────────────────────────────────────── -->
    <!-- 📌 PLAYLIST MANAGER                       -->
    <!-- ───────────────────────────────────────── -->
    <div id="playlist-panel" class="card" style="margin-top:24px; border-color:#065f46;">
        <div class="card-header" style="margin-bottom:16px;">
            <h3 style="font-size:17px;">📌 YouTube Playlist Manager</h3>
            <div style="display:flex; gap:8px;">
                <button onclick="loadPlaylists()" style="font-size:12px; padding:4px 10px; background:#064e3b; border-color:#065f46;">🔄 Refresh</button>
                <button onclick="showCreatePlaylist()" style="font-size:12px; padding:4px 10px; background:#065f46; border-color:#10b981; color:#a7f3d0;">＋ New Playlist</button>
            </div>
        </div>

        <!-- Create form (hidden by default) -->
        <div id="playlist-create-form" style="display:none; background:#0a1a12; border:1px solid #065f46; border-radius:10px; padding:14px; margin-bottom:16px;">
            <div style="font-size:13px; font-weight:700; color:#34d399; margin-bottom:10px;">Create New Playlist</div>
            <div style="display:flex; flex-direction:column; gap:8px;">
                <input id="new-pl-title" placeholder="Playlist title…" style="width:100%; box-sizing:border-box;">
                <textarea id="new-pl-desc" rows="2" placeholder="Description (optional)…" style="width:100%; box-sizing:border-box; resize:vertical;"></textarea>
                <div style="display:flex; gap:8px;">
                    <select id="new-pl-privacy" style="flex:1;">
                        <option value="public">🌍 Public</option>
                        <option value="unlisted">🔗 Unlisted</option>
                        <option value="private">🔒 Private</option>
                    </select>
                    <button onclick="createPlaylist()" style="background:#065f46; border-color:#10b981; color:#a7f3d0; padding:8px 16px;">✓ Create</button>
                    <button onclick="hideCreatePlaylist()" style="padding:8px 12px; background:#1f2937; border-color:#374151;">✕</button>
                </div>
            </div>
        </div>

        <div id="playlist-list" style="display:flex; flex-direction:column; gap:10px;">
            <div style="text-align:center; padding:30px; color:#4b5563; font-size:13px;">Click 🔄 Refresh to load your playlists</div>
        </div>

        <!-- Items panel (shown when a playlist is expanded) -->
        <div id="playlist-items-panel" style="display:none; margin-top:16px; background:#0a1a12; border:1px solid #065f46; border-radius:10px; padding:14px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div id="playlist-items-title" style="font-size:13px; font-weight:700; color:#34d399;"></div>
                <button onclick="closePlaylistItems()" style="padding:3px 10px; font-size:12px; background:#1f2937;">✕ Close</button>
            </div>
            <div id="playlist-items-list" style="display:flex; flex-direction:column; gap:6px; max-height:300px; overflow-y:auto;"></div>
        </div>
    </div>

</div>

<!-- PREVIEW MODAL -->
<div id="preview-modal" class="modal-overlay">
    <div class="modal">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">
            <h3 id="modal-clip-title">Preview Clip</h3>
            <button onclick="closeModal()" style="padding:4px 10px;">✕</button>
        </div>
        <video id="modal-video" controls style="width:100%; max-height:480px; border-radius:8px; background:#000;" src=""></video>
        <div id="modal-meta" style="margin-top:12px; font-size:13px; color:var(--text-muted);"></div>
    </div>
</div>

<script>
let currentChannel = localStorage.getItem('clipforge_channel') || 'vexryn_gta6';
let allClips = [];
let allSchedules = [];
try {
    const cachedSchedules = JSON.parse(localStorage.getItem('clipforge_schedules') || '[]');
    if (Array.isArray(cachedSchedules)) allSchedules = cachedSchedules;
} catch (e) {}

function togglePanel(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.style.display = (el.style.display === 'none' || !el.style.display) ? 'block' : 'none';
}

function switchChannel(channel) {
    if (channel === 'midnight_theory') channel = 'vexryn_gta6';
    currentChannel = channel;
    localStorage.setItem('clipforge_channel', channel);

    document.querySelectorAll('#dynamic-channel-switcher .channel-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.slug === channel);
    });
    const btnVexryn = document.getElementById('btn-vexryn');
    const btnAll = document.getElementById('btn-all');
    if (btnVexryn) btnVexryn.classList.toggle('active', channel === 'vexryn_gta6');
    if (btnAll) btnAll.classList.toggle('active', channel === 'all');

    const vexrynPanel = document.getElementById('vexryn-panel');
    const tournamentPanel = document.getElementById('tournament-panel');
    if (vexrynPanel) vexrynPanel.style.display = 'block';
    if (tournamentPanel) tournamentPanel.style.display = 'block';

    if (channel !== 'all') {
        fetch('/api/channels/active', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({slug: channel})
        });
    }

    renderClips();
    renderCalendar();
    loadAutomationStatus();
    loadTournament();
    loadLearning();
}

async function loadChannels() {
    try {
        const res = await fetch('/api/channels');
        const chs = await res.json();
        window.allChannels = chs;
        const sw = document.getElementById('dynamic-channel-switcher');
        if (sw && Array.isArray(chs) && chs.length) {
            sw.innerHTML = chs.filter(c => c.is_active !== 0).map(c =>
                `<button class="channel-btn vexryn ${currentChannel === c.slug ? 'active' : ''}" data-slug="${escapeHtml(c.slug)}" onclick="switchChannel('${escapeHtml(c.slug)}')">🎮 ${escapeHtml(c.name)}</button>`
            ).join('') + `<button id="btn-all" class="channel-btn ${currentChannel === 'all' ? 'active' : ''}" data-slug="all" onclick="switchChannel('all')">🌟 All Vexryn Channels</button>`;
        }
        const listEl = document.getElementById('channels-list');
        if (listEl && Array.isArray(chs)) {
            listEl.innerHTML = chs.map(c => {
                const oa = c.oauth_status || {};
                const badge = oa.connected ? '<span style="color:#34d399;">● YouTube Connected</span>' : '<span style="color:#fbbf24;">○ Not Connected</span>';
                return `<div style="display:flex; justify-content:space-between; align-items:center; padding:8px 12px; background:#0f172a; border:1px solid #1e293b; border-radius:6px;">
                    <div><b>${escapeHtml(c.name)}</b> <span class="small" style="color:#94a3b8;">(${escapeHtml(c.slug)})</span> · ${badge}</div>
                    <div style="display:flex; gap:6px;">
                        <button onclick="connectChannelYT('${escapeHtml(c.slug)}')" style="font-size:11px;">🔗 Connect YT</button>
                        <button onclick="toggleChannelActive('${escapeHtml(c.slug)}', ${c.is_active === 0 ? 'true' : 'false'})" style="font-size:11px;">${c.is_active === 0 ? 'Enable' : 'Disable'}</button>
                        ${c.slug !== 'vexryn_gta6' ? `<button onclick="deleteChannel('${escapeHtml(c.slug)}')" style="font-size:11px; color:#fca5a5;">🗑️</button>` : ''}
                    </div>
                </div>`;
            }).join('');
        }
    } catch (e) {}
}

async function addNewChannel() {
    const slug = document.getElementById('new-ch-slug').value.trim();
    const name = document.getElementById('new-ch-name').value.trim();
    const oauth_secret_path = document.getElementById('new-ch-secret').value.trim() || 'client_secret_vexryn.json';
    if (!slug || !name) return alert('Enter both slug and display name.');
    const res = await fetch('/api/channels', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({slug, name, oauth_secret_path})
    });
    if (!res.ok) { const d = await res.json(); return alert(d.detail || 'Failed'); }
    document.getElementById('new-ch-slug').value = '';
    document.getElementById('new-ch-name').value = '';
    await loadChannels();
}

async function toggleChannelActive(slug, active) {
    await fetch(`/api/channels/${slug}/toggle`, {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({is_active: active})
    });
    await loadChannels();
}

async function deleteChannel(slug) {
    if (!confirm(`Remove channel ${slug}?`)) return;
    await fetch(`/api/channels/${slug}`, {method: 'DELETE'});
    await loadChannels();
}

async function connectChannelYT(slug) {
    const res = await fetch(`/api/channels/${slug}/connect-youtube`, {method: 'POST'});
    const d = await res.json();
    if (!res.ok) return alert(d.detail || 'OAuth failed');
    alert(`Connected ${slug} (YouTube ID: ${d.youtube_channel_id || 'OK'})`);
    await loadChannels();
}

async function loadAll() {
    await Promise.all([
        loadChannels(),
        loadJobs(),
        loadClips(),
        loadSchedules(),
        loadAutomationStatus(),
        loadProviders(),
        loadTournament(),
        loadLearning()
    ]);
}

// ─────────────────────────────────────────────
// 📊 ANALYTICS
// ─────────────────────────────────────────────

let _analyticsLoaded = false;

function switchAnalyticsTab(tab) {
    ['yt','ig','fb'].forEach(t => {
        document.getElementById('analytics-' + t).style.display = t === tab ? 'block' : 'none';
        const btn = document.getElementById('atab-' + t);
        if (btn) {
            const colors = {yt:'#00e676', ig:'#e1306c', fb:'#1877f2'};
            btn.style.borderBottom = t === tab ? `2px solid ${colors[t]}` : '2px solid transparent';
            btn.style.color = t === tab ? colors[t] : '#a78bfa';
        }
    });
    if (!_analyticsLoaded) loadAnalytics();
}

function fmt(n) {
    if (n == null || n === undefined) return '—';
    if (n >= 1000000) return (n/1000000).toFixed(1) + 'M';
    if (n >= 1000) return (n/1000).toFixed(1) + 'K';
    return String(n);
}

async function loadAnalytics() {
    _analyticsLoaded = true;
    const days = document.getElementById('analytics-days').value;
    document.getElementById('analytics-days-label').innerText = `Last ${days} days`;
    document.getElementById('analytics-loading').style.display = 'block';
    document.getElementById('analytics-error').style.display   = 'none';

    try {
        const res  = await fetch('/api/analytics?days=' + days, {cache:'no-store'});
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        document.getElementById('analytics-loading').style.display = 'none';

        // ── YouTube ──
        const yt = data.youtube || {};
        const ch = yt.channel || {};
        document.getElementById('yt-subscribers').innerText    = fmt(ch.subscribers);
        document.getElementById('yt-period-views').innerText   = fmt(ch.period_views);
        document.getElementById('yt-watch-time').innerText     = fmt(ch.period_watch_time_minutes != null ? Math.round(ch.period_watch_time_minutes/60) : null);
        document.getElementById('yt-likes').innerText          = fmt(ch.period_likes);

        const ytVids = document.getElementById('yt-recent-videos');
        const vids = (yt.recent_videos || []).filter(v => !v.error);
        ytVids.innerHTML = vids.length ? vids.map(v => `
            <a href="${v.url}" target="_blank" style="display:block; text-decoration:none;">
            <div style="background:#0d1117; border:1px solid #1a2744; border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center; transition:border-color .2s;" onmouseover="this.style.borderColor='#4ade80'" onmouseout="this.style.borderColor='#1a2744'">
                <div style="flex:1; min-width:0;">
                    <div style="font-size:13px; font-weight:600; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(v.title)}</div>
                    <div style="font-size:11px; color:#64748b; margin-top:2px;">${(v.published_at||'').slice(0,10)}</div>
                </div>
                <div style="display:flex; gap:14px; flex-shrink:0; margin-left:12px; font-size:12px; color:#94a3b8;">
                    <span>👁 ${fmt(v.views)}</span><span>👍 ${fmt(v.likes)}</span><span>💬 ${fmt(v.comments)}</span>
                </div>
            </div></a>`) .join('') : '<div style="color:#4b5563; font-size:13px; padding:16px;">No recent videos found.</div>';

        // ── Instagram ──
        const ig = data.instagram || {};
        const iga = ig.account || {};
        document.getElementById('ig-followers').innerText    = fmt(iga.followers);
        document.getElementById('ig-reach').innerText        = fmt(iga.reach);
        document.getElementById('ig-impressions').innerText  = fmt(iga.impressions);
        document.getElementById('ig-profile-views').innerText= fmt(iga.profile_views);

        const igMedia = document.getElementById('ig-recent-media');
        const medias = (ig.recent_media || []).filter(m => !m.error);
        igMedia.innerHTML = medias.length ? medias.map(m => `
            <div style="background:#0d1117; border:1px solid #1a2744; border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center;">
                <div style="flex:1; min-width:0;">
                    <div style="font-size:11px; font-weight:700; color:#f77737;">${m.type || 'POST'}</div>
                    <div style="font-size:13px; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(m.caption || '(no caption)')}</div>
                    <div style="font-size:11px; color:#64748b; margin-top:2px;">${(m.timestamp||'').slice(0,10)}</div>
                </div>
                <div style="display:flex; gap:14px; flex-shrink:0; margin-left:12px; font-size:12px; color:#94a3b8;">
                    <span>❤️ ${fmt(m.likes)}</span><span>💬 ${fmt(m.comments)}</span><span>📡 ${fmt(m.reach)}</span><span>▶ ${fmt(m.plays)}</span>
                </div>
            </div>`) .join('') : '<div style="color:#4b5563; font-size:13px; padding:16px;">No recent media found.</div>';

        // ── Facebook ──
        const fb = data.facebook || {};
        const fba = fb.page || {};
        document.getElementById('fb-fans').innerText         = fmt(fba.page_fans);
        document.getElementById('fb-reach').innerText        = fmt(fba.post_reach);
        document.getElementById('fb-video-views').innerText  = fmt(fba.video_views);
        document.getElementById('fb-engagements').innerText  = fmt(fba.post_engagements);

        const fbPosts = document.getElementById('fb-recent-posts');
        const posts = (fb.recent_posts || []).filter(p => !p.error);
        fbPosts.innerHTML = posts.length ? posts.map(p => `
            <div style="background:#0d1117; border:1px solid #1a2744; border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center;">
                <div style="flex:1; min-width:0;">
                    <div style="font-size:13px; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(p.message || '(no text)')}</div>
                    <div style="font-size:11px; color:#64748b; margin-top:2px;">${(p.created_time||'').slice(0,10)}</div>
                </div>
                <div style="display:flex; gap:14px; flex-shrink:0; margin-left:12px; font-size:12px; color:#94a3b8;">
                    <span>👍 ${fmt(p.likes)}</span><span>💬 ${fmt(p.comments)}</span><span>🔁 ${fmt(p.shares)}</span>
                </div>
            </div>`) .join('') : '<div style="color:#4b5563; font-size:13px; padding:16px;">No recent posts found.</div>';

    } catch (err) {
        document.getElementById('analytics-loading').style.display = 'none';
        const el = document.getElementById('analytics-error');
        el.style.display = 'block';
        el.innerText = '⚠️ ' + (err.message || 'Failed to load analytics. Check your API credentials.');
    }
}

// ─────────────────────────────────────────────
// 📌 PLAYLIST MANAGER
// ─────────────────────────────────────────────

let _openPlaylistId = null;

function showCreatePlaylist()  { document.getElementById('playlist-create-form').style.display = 'block'; }
function hideCreatePlaylist()  { document.getElementById('playlist-create-form').style.display = 'none'; }
function closePlaylistItems()  { document.getElementById('playlist-items-panel').style.display = 'none'; _openPlaylistId = null; }

async function loadPlaylists() {
    const container = document.getElementById('playlist-list');
    container.innerHTML = '<div style="color:#a78bfa; padding:16px; text-align:center;">⏳ Loading playlists…</div>';
    try {
        const res   = await fetch('/api/playlists?channel_slug=vexryn_gta6', {cache:'no-store'});
        if (!res.ok) throw new Error(await res.text());
        const lists = await res.json();

        if (!lists.length) {
            container.innerHTML = '<div style="color:#4b5563; font-size:13px; padding:16px;">No playlists found on this channel.</div>';
            return;
        }

        container.innerHTML = lists.map(pl => `
            <div id="pl-row-${escapeHtml(pl.playlist_id)}" style="background:#0d1117; border:1px solid #065f46; border-radius:10px; padding:12px 14px;">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                    <div style="flex:1; min-width:0;">
                        <div style="font-size:14px; font-weight:700; color:#34d399; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(pl.title)}</div>
                        <div style="font-size:11px; color:#64748b; margin-top:2px;">
                            ${pl.item_count} videos · ${pl.privacy}
                            <a href="${pl.url}" target="_blank" style="color:#34d399; margin-left:6px;">↗ Open</a>
                        </div>
                    </div>
                    <div style="display:flex; gap:6px; flex-shrink:0;">
                        <button onclick="viewPlaylistItems('${pl.playlist_id}','${escapeHtml(pl.title).replace(/'/g,"\\'")}',this)" style="font-size:11px; padding:4px 8px; background:#064e3b; border-color:#065f46; color:#a7f3d0;">📋 Videos</button>
                        <button onclick="renamePlaylistPrompt('${pl.playlist_id}','${escapeHtml(pl.title).replace(/'/g,"\\'")}')" style="font-size:11px; padding:4px 8px; background:#1f2937; border-color:#374151;">✏️</button>
                        <button onclick="deletePlaylistConfirm('${pl.playlist_id}','${escapeHtml(pl.title).replace(/'/g,"\\'")}')" style="font-size:11px; padding:4px 8px; background:#450a0a; border-color:#7f1d1d; color:#fca5a5;">🗑️</button>
                    </div>
                </div>
            </div>`).join('');

    } catch(err) {
        container.innerHTML = `<div style="color:#ef4444; font-size:13px; padding:16px;">⚠️ ${escapeHtml(err.message)}</div>`;
    }
}

async function createPlaylist() {
    const title   = document.getElementById('new-pl-title').value.trim();
    const desc    = document.getElementById('new-pl-desc').value.trim();
    const privacy = document.getElementById('new-pl-privacy').value;
    if (!title) { alert('Playlist title is required.'); return; }
    try {
        const res = await fetch('/api/playlists', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({title, description:desc, privacy, channel_slug:'vexryn_gta6'})
        });
        if (!res.ok) throw new Error(await res.text());
        document.getElementById('new-pl-title').value = '';
        document.getElementById('new-pl-desc').value  = '';
        hideCreatePlaylist();
        await loadPlaylists();
    } catch(err) { alert('Failed to create playlist: ' + err.message); }
}

async function renamePlaylistPrompt(id, currentTitle) {
    const newTitle = prompt('New playlist title:', currentTitle);
    if (!newTitle || newTitle === currentTitle) return;
    try {
        const res = await fetch(`/api/playlists/${id}/rename`, {
            method:'PUT', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({new_title:newTitle, channel_slug:'vexryn_gta6'})
        });
        if (!res.ok) throw new Error(await res.text());
        await loadPlaylists();
    } catch(err) { alert('Rename failed: ' + err.message); }
}

async function deletePlaylistConfirm(id, title) {
    if (!confirm(`Delete playlist "${title}"?\n\nVideos will NOT be deleted, only the playlist.`)) return;
    try {
        const res = await fetch(`/api/playlists/${id}?channel_slug=vexryn_gta6`, {method:'DELETE'});
        if (!res.ok) throw new Error(await res.text());
        await loadPlaylists();
        if (_openPlaylistId === id) closePlaylistItems();
    } catch(err) { alert('Delete failed: ' + err.message); }
}

async function viewPlaylistItems(id, title) {
    _openPlaylistId = id;
    const panel = document.getElementById('playlist-items-panel');
    panel.style.display = 'block';
    document.getElementById('playlist-items-title').innerText = '📋 ' + title;
    const list = document.getElementById('playlist-items-list');
    list.innerHTML = '<div style="color:#a78bfa; padding:10px;">⏳ Loading…</div>';

    try {
        const res   = await fetch(`/api/playlists/${id}/items?channel_slug=vexryn_gta6`, {cache:'no-store'});
        if (!res.ok) throw new Error(await res.text());
        const items = await res.json();

        if (!items.length) {
            list.innerHTML = '<div style="color:#4b5563; font-size:13px; padding:10px;">This playlist is empty.</div>';
            return;
        }

        list.innerHTML = items.map((item, idx) => `
            <div style="background:#0a1a12; border:1px solid #064e3b; border-radius:8px; padding:8px 12px; display:flex; justify-content:space-between; align-items:center;">
                <div style="display:flex; gap:10px; align-items:center; flex:1; min-width:0;">
                    <span style="font-size:12px; color:#64748b; min-width:22px;">#${item.position+1}</span>
                    <div style="flex:1; min-width:0;">
                        <div style="font-size:13px; color:#e2e8f0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(item.title)}</div>
                        <a href="${item.url}" target="_blank" style="font-size:11px; color:#34d399;">↗ ${item.video_id}</a>
                    </div>
                </div>
                <button onclick="removeFromPlaylist('${id}','${item.item_id}')" style="font-size:11px; padding:3px 8px; background:#450a0a; border-color:#7f1d1d; color:#fca5a5; flex-shrink:0; margin-left:8px;">Remove</button>
            </div>`).join('');

        panel.scrollIntoView({behavior:'smooth', block:'nearest'});
    } catch(err) {
        list.innerHTML = `<div style="color:#ef4444; font-size:13px; padding:10px;">⚠️ ${escapeHtml(err.message)}</div>`;
    }
}

async function removeFromPlaylist(playlistId, itemId) {
    if (!confirm('Remove this video from the playlist?')) return;
    try {
        const res = await fetch(`/api/playlists/${playlistId}/items/${itemId}?channel_slug=vexryn_gta6`, {method:'DELETE'});
        if (!res.ok) throw new Error(await res.text());
        await viewPlaylistItems(playlistId, document.getElementById('playlist-items-title').innerText.replace('📋 ',''));
    } catch(err) { alert('Remove failed: ' + err.message); }
}

async function loadJobs() {
    try {
        const res = await fetch('/api/jobs?channel=' + currentChannel, {cache: 'no-store'});
        if (!res.ok) throw new Error('Job request failed');
        const jobs = await res.json();
        const active = jobs.filter(j => ['queued','running','processing','downloading','transcribing','selecting','rendering'].includes(j.status));
        const count = document.getElementById('queue-count');
        if (count) count.innerText = `${active.length} active`;
        const list = document.getElementById('jobs-list');
        if (list) {
            list.innerHTML = jobs.slice(0, 10).map(j => `
                <div class="small" style="padding:6px 0; border-bottom:1px solid #1f2937;">
                    <b>${escapeHtml(j.title || j.source || ('Job ' + j.id))}</b>
                    <span style="color:#94a3b8; float:right;">${escapeHtml(j.status || '')}</span>
                </div>`).join('') || '<div class="small" style="color:#64748b;">No jobs yet</div>';
        }
    } catch (e) {
        console.warn('Jobs refresh failed:', e);
    }
}

async function loadTournament() {
    try {
        const res = await fetch('/api/tournament');
        const list = await res.json();
        const container = document.getElementById('tournament-list');
        if (!list.length) {
            container.innerHTML = '<div class="small" style="padding:10px;">Run a video above to see live tournament contender rankings and evidence.</div>';
            return;
        }
        container.innerHTML = list.map((t, idx) => `
            <div style="background:#111827; border:1px solid #1f2937; border-radius:8px; padding:10px; margin-bottom:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b>#${idx+1} ${escapeHtml(t.title)}</b>
                    <span class="tag-badge ${t.verdict === 'winner' ? 'tag-vexryn' : 'tag-score'}">Score: ${t.total_score}/100</span>
                </div>
                <div style="display:flex; gap:10px; font-size:11px; color:#94a3b8; margin:6px 0;">
                    <span>🎮 Fun: <b>${t.score_entertainment}%</b></span>
                    <span>🎬 Action: <b>${t.score_visual}%</b></span>
                    <span>😂 Humor: <b>${t.score_humor}%</b></span>
                    <span>🎣 Hook: <b>${t.score_hook}%</b></span>
                    <span>📈 Story: <b>${t.score_story}%</b></span>
                </div>
                <div class="small" style="color:#cbd5e1;">💡 <i>${escapeHtml(t.explanation)}</i></div>
            </div>
        `).join('');
    } catch(e){}
}

async function loadLearning() {
    try {
        const res = await fetch('/api/learning?channel=' + currentChannel);
        const data = await res.json();
        document.getElementById('learning-stats-badge').innerText = `👍 ${data.good} | 👎 ${data.bad} | ⭐ ${data.save} (Approval: ${data.approval_rate}%)`;
        document.getElementById('learned-bias-text').innerText = `Adaptive Bias: ${data.learned_action_bias}x`;
    } catch(e){}
}

async function voteLearning(clipId, choice) {
    await fetch(`/api/clips/${clipId}/learning`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({choice: choice})
    });
    alert(choice === 'good' ? "👍 Choice recorded! AI learned to favor this type of moment." : (choice === 'bad' ? "👎 Choice recorded! AI will deprioritize similar moments." : "⭐ Favorite saved!"));
    loadLearning();
}

let CLIPS_MAP = {};

function previewClipById(cid) {
    const c = CLIPS_MAP[cid];
    if (!c) return;
    previewClip(c.path, c.title, c.description || '');
}

function selectHookByIndex(cid, hookIdx) {
    const c = CLIPS_MAP[cid];
    if (!c) return;
    let hooks = [];
    try { hooks = JSON.parse(c.hook_options || '[]'); } catch(e){}
    const h = hooks[hookIdx];
    if (h) selectHook(cid, h);
}

async function loadClips() {
    try {
        const res = await fetch('/api/clips?channel=' + currentChannel, {cache: 'no-store'});
        if (!res.ok) throw new Error('Clip request failed');
        allClips = await res.json();
    } catch (e) {
        console.warn('Clips refresh failed:', e);
    }
    renderClips();
}

function renderClips() {
    const filtered = allClips.filter(c => !currentChannel || currentChannel === 'all' || c.channel_slug === currentChannel);
    const container = document.getElementById('clips-list');
    const channelLabel = currentChannel === 'all' ? 'All Vexryn Channels' : currentChannel;
    document.getElementById('clip-count').innerText = filtered.length + ' clips (' + channelLabel + ')';

    CLIPS_MAP = {};
    for (const c of filtered) {
        CLIPS_MAP[c.id] = c;
    }

    if (!filtered.length) {
        container.innerHTML = '<div class="small" style="padding:20px; text-align:center;">No clips available for this channel yet. Generate or process a video above!</div>';
        return;
    }

    container.innerHTML = filtered.map(c => {
        let hooks = [];
        try { hooks = JSON.parse(c.hook_options || '[]'); } catch(e){}
        let titleOpts = [];
        try { titleOpts = JSON.parse(c.title_options || '[]'); } catch(e){}
        let signals = {};
        try { signals = JSON.parse(c.signals_summary || '{}'); } catch(e){}
        const selectedHook = c.selected_hook || c.title;
        const sched = allSchedules.find(s => s.clip_id === c.id && s.status !== 'failed' && s.status !== 'cancelled');
        const qcStatus = c.qc_status || 'pending';
        const qcBadge = qcStatus === 'passed'
            ? `<span class="tag-badge" style="background:#064e3b; color:#6ee7b7;">✅ Tech QC Passed</span>`
            : (qcStatus === 'warning'
                ? `<span class="tag-badge" style="background:#78350f; color:#fcd34d;">⚠️ Tech QC Warning</span>`
                : (qcStatus === 'failed'
                    ? `<span class="tag-badge" style="background:#7f1d1d; color:#fca5a5;">❌ Tech QC Failed</span>`
                    : `<span class="tag-badge" style="background:#1e293b; color:#94a3b8;">⏳ Tech QC ${escapeHtml(qcStatus)}</span>`));
        const contentStatus = c.content_status || (c.status === 'ready' ? 'content_passed' : 'ready_for_approval');
        const contentBadge = contentStatus === 'content_passed'
            ? `<span class="tag-badge" style="background:#065f46; color:#a7f3d0;">🎬 Content Approved</span>`
            : (contentStatus === 'rejected'
                ? `<span class="tag-badge" style="background:#7f1d1d; color:#fecaca;">🚫 Rejected</span>`
                : `<span class="tag-badge" style="background:#312e81; color:#c7d2fe;">📝 Needs Approval</span>`);
        const aiProv = c.ai_provider ? `<span class="tag-badge" style="background:#1e293b; color:#cbd5e1;">🤖 ${escapeHtml(c.ai_provider)}</span>` : '';
        const fcStatus = c.facecam_status || 'unknown';
        const fcBadge = fcStatus === 'detected' || fcStatus === 'manual'
            ? `<span class="tag-badge" style="background:#1e3a8a; color:#93c5fd;">📷 Facecam ${Math.round((c.facecam_confidence || 1) * 100)}%</span>`
            : (fcStatus === 'unavailable' ? `<span class="tag-badge" style="background:#334155; color:#cbd5e1;">🎮 Gameplay Only</span>` : '');
        let qcObj = {};
        try { qcObj = JSON.parse(c.qc_report || '{}'); } catch(e){}
        const cg = qcObj.content_gate || {};
        const cgReasons = Array.isArray(cg.rejection_reasons) ? cg.rejection_reasons : [];
        const cgAssess = cg.assessments || {};
        const tsLabel = (c.end_time && c.end_time > c.start_time)
            ? `${Math.floor(c.start_time / 60)}:${String(Math.floor(c.start_time % 60)).padStart(2, '0')}–${Math.floor(c.end_time / 60)}:${String(Math.floor(c.end_time % 60)).padStart(2, '0')} · `
            : '';

        return `
            <div class="clip-card">
                <div class="clip-header">
                    <div>
                        <span class="tag-badge tag-vexryn">
                            🎮 ${escapeHtml(c.channel_slug || 'vexryn_gta6')}
                        </span>
                        <span class="tag-badge" style="background:${c.content_type === 'long_form' ? '#164e63; color:#67e8f9' : '#312e81; color:#c7d2fe'};">
                            ${c.content_type === 'long_form' ? '🎬 Long-Form 16:9' : '📱 Short 9:16'}
                        </span>
                        <span class="tag-badge tag-score">Quality: ${c.quality_score || 85}%</span>
                        <span class="tag-badge tag-verdict">${c.reviewer_verdict || 'approved'}</span>
                        ${fcBadge}
                        ${qcBadge}
                        ${contentBadge}
                        ${aiProv}
                        ${sched ? `<span class="tag-badge" style="background:#064e3b; color:#34d399; border:1px solid #059669; font-weight:700;">🔒 Locked: ${sched.run_at.substring(11, 16)}</span>` : ''}
                    </div>
                    <span class="small">⏱️ ${tsLabel}${Math.round(c.duration)}s</span>
                </div>

                <div style="font-weight:700; font-size:15px; color:#f1f5f9;">${escapeHtml(c.title || selectedHook)}</div>
                ${titleOpts.length > 1 ? `<div class="small" style="color:#94a3b8; margin-top:4px; display:flex; flex-wrap:wrap; gap:4px; align-items:center;"><b>Title options:</b> ${titleOpts.map((t, ti) => `<button onclick="selectTitleByIndex(${c.id}, ${ti})" style="font-size:11px; padding:2px 6px; border-radius:4px; background:${t === c.title ? '#1d4ed8' : '#1e293b'}; color:#e2e8f0; border:1px solid ${t === c.title ? '#3b82f6' : '#334155'};">${escapeHtml(t)}</button>`).join('')}</div>` : ''}
                ${c.selection_reason ? `<div class="small" style="color:#a5b4fc; margin-top:2px;">💡 ${escapeHtml(c.selection_reason)}</div>` : ''}
                ${cgAssess.scene_continuity ? `<div class="small" style="color:#94a3b8; margin-top:2px;">🧩 Scene: <b>${escapeHtml(cgAssess.scene_continuity)}</b> · Beginning: <b>${escapeHtml(cgAssess.beginning || 'ok')}</b> · Payoff: <b>${escapeHtml(cgAssess.payoff || 'ok')}</b> · Ending: <b>${escapeHtml(cgAssess.ending || 'ok')}</b></div>` : ''}
                ${cgReasons.length ? `<div class="small" style="color:#fcd34d; background:#451a03; padding:4px 8px; border-radius:4px; margin-top:4px;">🚫 Content Gate: ${escapeHtml(cgReasons.join('; '))}</div>` : ''}
                ${c.render_error ? `<div class="small" style="color:#fca5a5; background:#450a0a; padding:4px 8px; border-radius:4px; margin-top:4px;">⚠️ ${escapeHtml(c.render_error)}</div>` : ''}
                
                ${(signals.visual || signals.audio) ? `
                    <div style="display:flex; gap:10px; font-size:11px; color:#94a3b8; margin:4px 0;">
                        <span>🎬 OpenCV Action: <b>${signals.visual || 70}%</b></span>
                        <span>🔊 Audio Spikes: <b>${signals.audio || 75}%</b></span>
                        <span>💬 Dialogue Arc: <b>${signals.speech || 65}%</b></span>
                    </div>
                ` : ''}

                <div class="small" style="color:var(--text-muted); max-height:48px; overflow:hidden;">"${escapeHtml(c.transcript || '')}"</div>

                <!-- OPTIONAL HOOK ACCORDION (AI ALREADY AUTO-SELECTED THE BEST HOOK) -->
                ${hooks.length ? `
                    <details style="font-size:12px; margin-top:4px;">
                        <summary style="cursor:pointer; color:#818cf8; font-weight:600;">✨ AI Auto-Hook Selected: "${escapeHtml(selectedHook)}" (Click to switch)</summary>
                        <div class="hooks-container" style="margin-top:6px;">
                            ${hooks.map((h, i) => `
                                <div class="hook-option ${h === selectedHook ? 'selected' : ''}" onclick="selectHookByIndex(${c.id}, ${i})">
                                    <b>Hook ${i+1}:</b> "${escapeHtml(h)}"
                                </div>
                            `).join('')}
                        </div>
                    </details>
                ` : ''}

                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:8px;">
                    <div style="display:flex; gap:6px; align-items:center;">
                        <button onclick="previewClipById(${c.id})" style="font-size:12px;">▶️ Watch</button>
                        ${contentStatus !== 'content_passed' ? `<button onclick="approveClip(${c.id})" style="background:#065f46; border-color:#059669; font-size:12px; padding:4px 8px;">✅ Approve</button>` : ''}
                        ${contentStatus !== 'rejected' ? `<button onclick="rejectClip(${c.id})" style="background:#78350f; border-color:#b45309; font-size:12px; padding:4px 8px;">🚫 Reject</button>` : ''}
                        ${(c.end_time && c.end_time > c.start_time) ? `<button onclick="rerenderClip(${c.id}, this)" style="background:#1e293b; border-color:#475569; font-size:12px; padding:4px 8px;" title="Re-render and re-verify this clip">${c.status === 'render_failed' || c.status === 'qc_failed' ? '🔁 Retry Render' : '🔄 Re-render'}</button>` : ''}
                        ${sched ? `
                            <button disabled style="background:#064e3b; color:#6ee7b7; border:1px solid #059669; font-size:12px; cursor:default; font-weight:700; padding:4px 8px; border-radius:4px;" title="This clip is permanently locked into the publishing schedule">🔒 Locked (${sched.run_at.substring(11, 16)})</button>
                        ` : `
                            <button onclick="quickSchedule(${c.id})" class="btn-primary" style="font-size:12px;">📅 Schedule</button>
                        `}
                        <button onclick="scheduleMultiClip(${c.id})" style="background:#1e3a8a; border-color:#3b82f6; font-size:12px; padding:4px 8px;" title="Schedule across multiple active Vexryn channels">📺 Multi-Channel</button>
                        <button onclick="deleteClip(${c.id})" style="background:#3b1818; border-color:#5c2424; font-size:12px; padding:4px 8px;" title="Delete this clip">🗑️ Delete</button>
                    </div>
                    <div style="display:flex; gap:6px; align-items:center;">
                        <span class="small" style="font-weight:600;">Learn:</span>
                        <button onclick="voteLearning(${c.id}, 'good')" style="background:#064e3b; border-color:#059669; padding:4px 8px; font-size:12px;" title="Good - Prioritize clips like this">👍 Good</button>
                        <button onclick="voteLearning(${c.id}, 'bad')" style="background:#7f1d1d; border-color:#b91c1c; padding:4px 8px; font-size:12px;" title="Bad - Avoid moments like this">👎 Bad</button>
                        <button onclick="voteLearning(${c.id}, 'save')" style="background:#78350f; border-color:#d97706; padding:4px 8px; font-size:12px;" title="Save - Favorite">⭐ Save</button>
                    </div>
                </div>
            </div>
        `;
    }).join('');
}

async function clearAllClips() {
    if (!confirm("Are you sure you want to delete all ready clips and clean up video files from disk?")) return;
    await fetch('/api/clips/clear', {method: 'DELETE'});
    await loadClips();
}

async function selectTitleByIndex(cid, titleIdx) {
    const c = CLIPS_MAP[cid];
    if (!c) return;
    let opts = [];
    try { opts = JSON.parse(c.title_options || '[]'); } catch(e){}
    const chosen = opts[titleIdx];
    if (!chosen) return;
    await fetch('/api/clips/' + cid + '/title/select', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({title: chosen})
    });
    await loadClips();
}

async function approveClip(cid) {
    await fetch('/api/clips/' + cid + '/approve', {method: 'POST'});
    await loadClips();
}

async function rejectClip(cid) {
    await fetch('/api/clips/' + cid + '/reject', {method: 'POST'});
    await loadClips();
}

async function rerenderClip(cid, btn) {
    if (btn) { btn.disabled = true; btn.innerText = '⏳ Rendering...'; }
    try {
        const res = await fetch('/api/clips/' + cid + '/rerender', {method: 'POST'});
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            alert('Re-render failed: ' + (err.detail || res.statusText));
        }
        await loadClips();
    } catch (e) {
        alert('Re-render error: ' + e);
    } finally {
        if (btn) { btn.disabled = false; }
    }
}

async function scheduleMultiClip(cid) {
    const chs = (window.allChannels || []).filter(c => c.is_active !== 0);
    if (!chs.length) return alert('No active channels found.');
    const slugsPrompt = chs.map(c => c.slug).join(', ');
    const chosen = prompt(`Enter comma-separated channel slugs to schedule on:\nAvailable: ${slugsPrompt}`, slugsPrompt);
    if (!chosen) return;
    const channel_slugs = chosen.split(',').map(s => s.trim()).filter(Boolean);
    if (!channel_slugs.length) return;
    const runAt = new Date(Date.now() + 15 * 60000).toISOString();
    const res = await fetch('/api/schedules/multi', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({clip_id: cid, run_at: runAt, channel_slugs, platforms: ['youtube'], use_channel_metadata: true})
    });
    const d = await res.json();
    if (!res.ok) return alert(d.detail || 'Multi-schedule failed');
    alert(`Scheduled on ${(d.created || []).length} channel(s). Skipped: ${(d.skipped || []).length}`);
    await loadSchedules();
}

async function deleteClip(cid) {
    if (!confirm("Delete this clip?")) return;
    await fetch('/api/clips/' + cid, {method: 'DELETE'});
    await loadClips();
}

async function selectHook(clipId, hookText) {
    await fetch(`/api/clips/${clipId}/hooks/select`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({hook: hookText})
    });
    await loadClips();
}

async function sendFeedback(clipId, rating, feedbackType) {
    await fetch(`/api/clips/${clipId}/feedback`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({rating, feedback_type: feedbackType})
    });
    alert(rating > 0 ? "Thanks! ClipForge learned this was a strong selection." : "Thanks! ClipForge will prioritize stronger moments.");
}

async function detectMissionsAI() {
    const url = document.getElementById('lf-url').value.trim();
    const source_path = document.getElementById('lf-source-path').value.trim();
    const source_title = document.getElementById('lf-title').value.trim();
    const status = document.getElementById('lf-status');
    const prev = document.getElementById('lf-missions-preview');
    status.style.display = 'block';
    status.innerText = 'Analyzing gameplay transcript for mission boundaries...';
    const res = await fetch('/api/longform/detect-missions', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, source_path, source_title})
    });
    const data = await res.json();
    if (!res.ok) { status.innerText = '❌ ' + (data.detail || 'Detection failed'); return; }
    document.getElementById('lf-source-path').value = data.source_path || source_path;
    const segs = (data.missions || []).map(m => ({start: m.start, end: m.end, label: m.label}));
    document.getElementById('lf-segments').value = JSON.stringify(segs);
    status.innerText = `✅ Detected ${segs.length} mission segment(s). Review timestamps above and click Render 16:9 Mission.`;
    prev.innerHTML = (data.missions || []).map(m => `• <b>${escapeHtml(m.label)}</b> (${Math.round(m.start)}s–${Math.round(m.end)}s)`).join('<br>');
}

async function produceLongForm() {
    const url = document.getElementById('lf-url').value.trim();
    const source_path = document.getElementById('lf-source-path').value.trim();
    const title = document.getElementById('lf-title').value.trim();
    const status = document.getElementById('lf-status');
    let segments = [];
    try { segments = JSON.parse(document.getElementById('lf-segments').value.trim() || '[]'); }
    catch(e) { return alert('Invalid Segments JSON'); }
    if (!segments.length) return alert('Provide at least one segment or click AI Detect Missions.');
    status.style.display = 'block';
    status.innerText = 'Queueing 16:9 long-form mission render...';
    const res = await fetch('/api/longform/produce', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            url, source_path, title,
            channel_slug: currentChannel === 'all' ? 'vexryn_gta6' : currentChannel,
            segments,
            quality_preset: document.getElementById('lf-quality').value,
            preserve_resolution: document.getElementById('lf-preserve-res').checked,
            include_subtitles: document.getElementById('lf-subtitles').checked,
            include_logo: document.getElementById('lf-logo').checked,
            audio_normalize: document.getElementById('lf-loudnorm').checked,
            remove_dead_air: document.getElementById('lf-deadair').checked,
            generate_per_channel_metadata: document.getElementById('lf-per-ch-meta').checked
        })
    });
    const d = await res.json();
    if (!res.ok) { status.innerText = '❌ ' + (d.detail || 'Failed'); return; }
    status.innerText = `🚀 Long-form render job #${d.job_id} started! Check Jobs/Library below.`;
    await loadJobs();
}

async function startClipJob() {
    const url = document.getElementById('yt-url').value.trim();
    if (!url) return;
    const prog = document.getElementById('job-progress');
    const msg = document.getElementById('job-msg');
    const bar = document.getElementById('job-bar');

    prog.style.display = 'block';
    msg.innerText = 'Queueing video...';
    bar.style.width = '10%';

    const mode = document.getElementById('video-mode').value;
    const layout = document.getElementById('facecam-layout').value;
    const enteredCrop = {
        x: Number(document.getElementById('facecam-x').value || 0),
        y: Number(document.getElementById('facecam-y').value || 0),
        w: Number(document.getElementById('facecam-w').value || 0),
        h: Number(document.getElementById('facecam-h').value || 0)
    };
    const crop = enteredCrop.w > 0 && enteredCrop.h > 0 ? enteredCrop : {};
    const includeLongform = document.getElementById('include-longform') ? document.getElementById('include-longform').checked : true;
    const res = await fetch('/api/jobs', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({url, channel_slug: currentChannel, video_mode: mode, facecam_layout: layout, facecam_crop: crop, include_longform: includeLongform})
    });
    const job = await res.json();
    if (!res.ok) {
        msg.innerText = job.detail || 'Unable to start the job';
        bar.style.width = '0%';
        return;
    }
    document.getElementById('yt-url').value = '';

    const poll = setInterval(async () => {
        const jres = await fetch('/api/jobs');
        const jobs = await jres.json();
        const active = jobs.find(x => x.id === job.id);
        if (active) {
            msg.innerText = active.message || active.status;
            bar.style.width = active.progress + '%';
            if (active.status === 'done' || active.status === 'failed') {
                clearInterval(poll);
                setTimeout(() => { prog.style.display = 'none'; }, 3000);
                await loadClips();
                await loadJobs();
            }
        }
    }, 2000);
}

async function quickSchedule(clipId) {
    const now = new Date();
    now.setHours(now.getHours() + 2);
    const runAt = now.toISOString();
    await fetch('/api/schedules', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            clip_id: clipId,
            run_at: runAt,
            platforms: ['youtube', 'instagram', 'facebook'],
            channel_slug: currentChannel
        })
    });
    await loadSchedules();
    alert('Scheduled for publication!');
}

async function loadSchedules() {
    try {
        const res = await fetch('/api/schedules', {cache: 'no-store'});
        if (!res.ok) throw new Error(`Schedule request failed (${res.status})`);
        const schedules = await res.json();
        if (!Array.isArray(schedules)) throw new Error('Invalid schedule response');

        // The API is the source of truth. Do not keep stale localStorage data
        // when the server correctly returns an empty schedule list; otherwise
        // an old Published/Scheduled card can survive AutoSchedule or refresh.
        allSchedules = schedules;
        localStorage.setItem('clipforge_schedules', JSON.stringify(allSchedules));
    } catch (e) {
        console.warn('Keeping cached calendar schedules:', e);
    }
    renderCalendar();
    renderClips();
}

async function loadAutomationStatus() {
    try {
        const res = await fetch('/api/automation/status?channel=' + currentChannel);
        const data = await res.json();
        
        const pill = document.getElementById('auto-status-pill');
        const text = document.getElementById('auto-status-text');
        if (data.is_running) {
            pill.style.background = '#064e3b';
            pill.style.color = '#34d399';
            text.innerText = 'Status: Running';
        } else {
            pill.style.background = '#78350f';
            pill.style.color = '#fde68a';
            text.innerText = 'Status: Standby (' + data.mode + ')';
        }

        document.getElementById('stat-scheduled').innerText = data.scheduled;
        document.getElementById('stat-published').innerText = data.published;
        document.getElementById('stat-failed').innerText = data.failed;
        document.getElementById('stat-awaiting').innerText = data.awaiting_review;

        const stage = data.pipeline_stage || 1;
        const stageNames = [
            '',
            'Step 1: Video received',
            'Step 2: Best clips identified',
            'Step 3: AI review completed',
            'Step 4: Video edited',
            'Step 5: Human approval / Locked',
            'Step 6: Scheduled for publishing',
            'Step 7: Published and verified'
        ];
        document.getElementById('pipeline-status-text').innerText = stageNames[stage] || 'Active Flow';

        for (let i = 1; i <= 7; i++) {
            const stepEl = document.getElementById('step-' + i);
            if (!stepEl) continue;
            if (i < stage) {
                stepEl.style.background = '#064e3b';
                stepEl.style.borderColor = '#059669';
                const icon = stepEl.querySelector('.pipeline-icon');
                if (icon) {
                    icon.innerText = '✓';
                    icon.style.color = '#34d399';
                }
            } else if (i === stage) {
                stepEl.style.background = '#1e3a8a';
                stepEl.style.borderColor = '#3b82f6';
                stepEl.style.boxShadow = '0 0 10px rgba(59, 130, 246, 0.4)';
            } else {
                stepEl.style.background = '#171d2b';
                stepEl.style.borderColor = '#28334a';
                stepEl.style.boxShadow = 'none';
            }
        }
    } catch(e){}
}

async function retrySchedule(sid) {
    try {
        let res = await fetch(`/api/schedules/${sid}/publish-now`, {method: 'POST'});
        if (!res.ok) {
            res = await fetch(`/api/schedules/${sid}/retry`, {method: 'POST'});
        }
        const data = await res.json();
        if (data.ok) {
            await loadSchedules();
            await loadAutomationStatus();
        } else {
            alert(data.detail || 'Retry failed');
        }
    } catch(e) {
        alert('Failed to retry: ' + e);
    }
}

async function publishNow(sid) {
    if (!confirm('Publish this clip immediately to YouTube, Instagram, and Facebook?')) return;
    try {
        const res = await fetch(`/api/schedules/${sid}/publish-now`, {method: 'POST'});
        const data = await res.json();
        if (data.ok) {
            alert('🚀 Publishing started in background! Live URLs will appear once published.');
            await loadSchedules();
            await loadAutomationStatus();
        }
    } catch(e) {
        alert('Failed to publish now: ' + e);
    }
}

function renderCalendar() {
    const container = document.getElementById('calendar-view');
    const today = new Date();
    let daysHtml = '';

    for (let i = 0; i < 7; i++) {
        const d = new Date(today);
        d.setDate(today.getDate() + i);
        const dayParts = new Intl.DateTimeFormat('en-CA', {
            timeZone: 'Asia/Kolkata', year: 'numeric', month: '2-digit', day: '2-digit'
        }).formatToParts(d).reduce((out, part) => {
            out[part.type] = part.value;
            return out;
        }, {});
        const dateKey = `${dayParts.year}-${dayParts.month}-${dayParts.day}`;

        const dayScheds = allSchedules.filter(s => {
            if (!s.run_at) return false;
            if (currentChannel && currentChannel !== 'all' && s.channel_slug && s.channel_slug !== currentChannel) {
                return false;
            }
            // Schedule timestamps are stored with an explicit timezone. Compare
            // calendar days in the app timezone rather than the browser timezone.
            const runDate = new Date(s.run_at);
            const parts = new Intl.DateTimeFormat('en-CA', {
                timeZone: 'Asia/Kolkata', year: 'numeric', month: '2-digit', day: '2-digit'
            }).formatToParts(runDate).reduce((out, part) => {
                out[part.type] = part.value;
                return out;
            }, {});
            const runDateKey = `${parts.year}-${parts.month}-${parts.day}`;
            return runDateKey === dateKey;
        });

        daysHtml += `
            <div class="day-cell">
                <div style="font-weight:700; font-size:12px; margin-bottom:6px; color:#a5b4fc;">
                    ${d.toLocaleDateString('en-US', {weekday:'short', month:'numeric', day:'numeric'})}
                    ${i === 0 ? '<span style="color:#4ade80; font-size:10px; margin-left:4px;">(Today)</span>' : ''}
                </div>
                ${dayScheds.length ? dayScheds.map(s => {
                    let res = {};
                    try { res = JSON.parse(s.platform_results || '{}'); } catch(e){}
                    if (Array.isArray(s.publication_records)) {
                        for (const p of s.publication_records) {
                            res[p.platform] = {
                                ok: p.status === 'published',
                                status: p.status,
                                id: p.external_id,
                                url: p.url,
                                published_at: p.published_at,
                                verified_at: p.verified_at,
                                error: p.error
                            };
                        }
                    }
                    const defaultFbPage = '1427000950499962';
                    const defaultIgProfile = 'https://www.instagram.com/vexxrynx/reels/';

                    let ytUrl = res.youtube ? (typeof res.youtube === 'object' ? res.youtube.url : `https://youtu.be/${res.youtube}`) : null;
                    let fbUrl = res.facebook ? (typeof res.facebook === 'object' ? res.facebook.url : `https://www.facebook.com/${defaultFbPage}/videos/${res.facebook}`) : null;
                    let igUrl = res.instagram ? (typeof res.instagram === 'object' ? res.instagram.url : defaultIgProfile) : null;
                    const platformState = (key) => {
                        const value = res[key];
                        if (value && typeof value === 'object' && value.status) return value.status;
                        if (value && typeof value === 'object' && value.ok === true) return 'published';
                        if (value && (s.status === 'published')) return 'published';
                        return s.status === 'pending_verification' ? 'verification_pending' : s.status;
                    };
                    const platformBadge = (label, key) => {
                        const state = platformState(key);
                        const labels = {
                            published: 'Uploaded',
                            scheduled: 'Scheduled',
                            uploading: 'Uploading',
                            failed: 'Failed',
                            verification_pending: 'Verification pending',
                            partially_published: 'Partially Published'
                        };
                        const colors = {
                            published: '#059669', scheduled: '#4f46e5', uploading: '#d97706',
                            failed: '#b91c1c', verification_pending: '#92400e', partially_published: '#b45309'
                        };
                        return `<span style="background:${colors[state] || '#475569'}; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px;">${label}: ${labels[state] || state}</span>`;
                    };
                    const calendarLabel = s.status === 'published'
                        ? 'Uploaded'
                        : (s.status === 'uploading' && s.upload_progress > 0
                            ? `Uploading (${s.upload_progress}%)`
                            : (s.status === 'pending_verification' ? 'Verification pending' : s.status));

                    return `
                        <div class="sched-item ${s.status}" style="padding:6px; margin-bottom:6px; border-radius:6px; font-size:11px; background:#1e293b; border-left:3px solid ${s.status === 'published' ? '#10b981' : (s.status === 'failed' ? '#ef4444' : '#6366f1')};">
                            <div style="font-weight:700; color:#38bdf8; display:flex; justify-content:space-between; align-items:center;">
                                <span>⏰ ${s.run_at.substring(11, 16)}</span>
                                <span style="font-weight:400; color:#94a3b8; font-size:10px;">🎮 ${escapeHtml(s.channel_slug || 'vexryn_gta6')}</span>
                            </div>
                            <div style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:#e2e8f0; margin-top:2px; font-weight:600;">${escapeHtml(s.title || 'Clip ' + s.clip_id)}</div>
                            <div style="color:#94a3b8; font-size:9px; margin-top:2px;">Clip ID: ${escapeHtml(s.clip_uid || 'legacy-' + s.clip_id)}</div>
                            
                            <div style="display:flex; flex-wrap:wrap; gap:4px; margin-top:4px;">
                                ${platformBadge('YT', 'youtube')}
                                ${platformBadge('IG', 'instagram')}
                                ${platformBadge('FB', 'facebook')}
                            </div>
                            <div style="margin-top:4px; color:#cbd5e1; font-size:10px;">Status: <b>${calendarLabel}</b></div>

                            ${(s.status === 'published' || s.status === 'partially_published' || s.status === 'pending_verification') ? `
                                <div style="display:flex; flex-wrap:wrap; gap:4px; margin-top:4px;">
                                    ${ytUrl ? `<a href="${ytUrl}" target="_blank" style="text-decoration:none; background:#991b1b; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; display:inline-flex; align-items:center; gap:2px;" title="View on YouTube">🔴 YT ↗</a>` : ''}
                                    ${igUrl ? `<a href="${igUrl}" target="_blank" style="text-decoration:none; background:#831843; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; display:inline-flex; align-items:center; gap:2px;" title="View on Instagram">📸 IG ↗</a>` : ''}
                                    ${fbUrl ? `<a href="${fbUrl}" target="_blank" style="text-decoration:none; background:#1e40af; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; display:inline-flex; align-items:center; gap:2px;" title="View on Facebook">📘 FB ↗</a>` : ''}
                                </div>
                            ` : ''}

                            ${(s.status === 'failed' || s.status === 'partially_published' || s.status === 'pending_verification') ? `
                                <div style="margin-top:4px; display:flex; justify-content:space-between; align-items:center;">
                                    <span class="small" style="color:#f87171; font-size:10px; max-width:90px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${escapeHtml(s.last_error || 'Publishing failed')}">⚠️ Error</span>
                                    <button onclick="retrySchedule(${s.id})" style="background:#b91c1c; border-color:#ef4444; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; cursor:pointer;" title="Retry failed platforms immediately">🔄 Retry</button>
                                </div>
                            ` : ''}

                            ${s.status === 'scheduled' ? `
                                <div style="margin-top:4px; display:flex; justify-content:space-between; align-items:center;">
                                    <span class="small" style="color:#a3e635; font-size:10px;">🔒 Scheduled</span>
                                    <button onclick="publishNow(${s.id})" style="background:#059669; border-color:#10b981; color:#fff; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; cursor:pointer;" title="Publish immediately to all platforms">🚀 Now</button>
                                </div>
                            ` : ''}

                            ${s.status === 'uploading' ? `
                                <div class="small" style="font-size:10px; color:#f59e0b; margin-top:2px;">⏳ Uploading...</div>
                            ` : ''}
                        </div>
                    `;
                }).join('') : '<div class="small" style="color:#64748b; font-size:11px; padding:8px 0;">No scheduled clips</div>'}
            </div>
        `;
    }
    container.innerHTML = daysHtml;
}

async function loadSettings() {
    const res = await fetch('/api/settings');
    const s = await res.json();
    if (s.automation_mode) document.getElementById('auto-mode').value = s.automation_mode;
    if (s.auto_schedule_enabled) document.getElementById('auto-enabled').checked = (s.auto_schedule_enabled === '1');
    // Logo settings
    if (s.logo_position) document.getElementById('logo-position').value = s.logo_position;
    if (s.logo_scale) document.getElementById('logo-scale').value = s.logo_scale;
    if (s.logo_opacity) {
        const pct = Math.round(parseFloat(s.logo_opacity) * 100);
        document.getElementById('logo-opacity').value = pct;
        document.getElementById('logo-opacity-val').innerText = pct + '%';
    }
}

// ── CAMPAIGN LOGO FUNCTIONS ───────────────────────────────────────────────────

async function loadLogoStatus() {
    const [activeRes, listRes] = await Promise.all([
        fetch('/api/logo/active'),
        fetch('/api/logo/list'),
    ]);
    const active = await activeRes.json();
    const list = await listRes.json();

    const badge = document.getElementById('logo-status-badge');
    const nameEl = document.getElementById('logo-active-name');
    const thumb = document.getElementById('logo-thumb');
    const noThumb = document.getElementById('logo-no-thumb');

    if (active.active) {
        badge.textContent = '✅ Logo Active';
        badge.style.background = '#14532d';
        badge.style.color = '#86efac';
        nameEl.textContent = active.filename;
        thumb.src = active.preview_url + '?t=' + Date.now();
        thumb.style.display = 'block';
        noThumb.style.display = 'none';
    } else {
        badge.textContent = '⚪ No Logo';
        badge.style.background = '#1e293b';
        badge.style.color = '#94a3b8';
        nameEl.textContent = 'No logo active';
        thumb.style.display = 'none';
        noThumb.style.display = 'block';
    }

    // Render logo library
    const lib = document.getElementById('logo-library');
    if (list.logos.length === 0) {
        lib.innerHTML = '<span class="small" style="color:var(--text-muted);">No logos saved yet.</span>';
    } else {
        lib.innerHTML = list.logos.map(l => `
            <div style="display:flex; flex-direction:column; align-items:center; gap:5px; cursor:pointer;" onclick="activateLogo('${escapeHtml(l.filename)}')">
                <div style="width:70px; height:70px; background:#0f172a; border:2px solid ${l.active ? '#3b82f6' : 'var(--border)'}; border-radius:7px; display:flex; align-items:center; justify-content:center; overflow:hidden; position:relative;">
                    <img src="${l.preview_url}?t=${Date.now()}" style="max-width:66px; max-height:66px; object-fit:contain;">
                    ${l.active ? '<div style="position:absolute;bottom:2px;right:2px;font-size:9px;background:#3b82f6;color:#fff;border-radius:3px;padding:1px 3px;">ACTIVE</div>' : ''}
                </div>
                <span class="small" style="font-size:10px; color:#94a3b8; max-width:70px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; text-align:center;">${escapeHtml(l.filename)}</span>
                <button onclick="event.stopPropagation(); deleteLogo('${escapeHtml(l.filename)}')" style="font-size:9px; padding:1px 6px; background:#7f1d1d; border-color:#991b1b; border-radius:3px; cursor:pointer;">🗑</button>
            </div>
        `).join('');
    }
}

function previewUploadedLogo(input) {
    const f = input.files[0];
    if (!f) return;
    const wrap = document.getElementById('logo-upload-preview');
    const thumb = document.getElementById('logo-upload-thumb');
    const name = document.getElementById('logo-upload-name');
    thumb.src = URL.createObjectURL(f);
    name.textContent = f.name;
    wrap.style.display = 'flex';
}

async function uploadLogo() {
    const input = document.getElementById('logo-file-input');
    if (!input.files.length) { alert('Select a logo file first.'); return; }
    const fd = new FormData();
    fd.append('file', input.files[0]);
    fd.append('set_active', 'true');
    const res = await fetch('/api/logo/upload', { method: 'POST', body: fd });
    const j = await res.json();
    if (j.ok) {
        input.value = '';
        document.getElementById('logo-upload-preview').style.display = 'none';
        await loadLogoStatus();
    } else {
        alert('Upload failed: ' + JSON.stringify(j));
    }
}

async function activateLogo(filename) {
    await fetch('/api/logo/activate/' + encodeURIComponent(filename), { method: 'POST' });
    await loadLogoStatus();
}

async function disableLogo() {
    await fetch('/api/logo/disable', { method: 'POST' });
    await loadLogoStatus();
}

async function deleteLogo(filename) {
    if (!confirm('Delete logo ' + filename + '?')) return;
    await fetch('/api/logo/' + encodeURIComponent(filename), { method: 'DELETE' });
    await loadLogoStatus();
}

async function saveLogoSettings() {
    const pos = document.getElementById('logo-position').value;
    const scale = document.getElementById('logo-scale').value;
    const opacity = (parseInt(document.getElementById('logo-opacity').value) / 100).toFixed(2);
    await fetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ logo_position: pos, logo_scale: scale, logo_opacity: opacity })
    });
}

async function changeMode() {
    const m = document.getElementById('auto-mode').value;
    await fetch('/api/settings/mode', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: m})
    });
}

async function toggleAutoSchedule() {
    const e = document.getElementById('auto-enabled').checked;
    await fetch('/api/settings/auto', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({enabled: e})
    });
}

async function autoSchedule() {
    await fetch('/api/auto-schedule', {method: 'POST'});
    await loadSchedules();
    alert('6 daily slots populated with available ready clips!');
}

async function loadProviders() {
    const res = await fetch('/api/providers');
    const p = await res.json();
    document.getElementById('providers-status').innerHTML = `
        <b>Publishing Status:</b>
        YouTube: ${p.youtube ? '🟢 Connected' : '🔴 Missing Client Secret'} &nbsp;|&nbsp;
        Instagram: ${p.instagram ? '🟢 Configured' : '⚪ Token needed'} &nbsp;|&nbsp;
        Facebook: ${p.facebook ? '🟢 Configured' : '⚪ Page needed'}
    `;
}

function previewClip(path, title, desc) {
    document.getElementById('modal-clip-title').innerText = title;
    document.getElementById('modal-video').src = '/api/media?path=' + encodeURIComponent(path);
    document.getElementById('modal-meta').innerText = desc;
    document.getElementById('preview-modal').classList.add('active');
}

function closeModal() {
    document.getElementById('modal-video').pause();
    document.getElementById('modal-video').src = '';
    document.getElementById('preview-modal').classList.remove('active');
}

function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#039;");
}

window.onload = async () => {
    // Load persisted settings before rendering the dashboard. This prevents the
    // HTML defaults (Review/off) from flashing over saved Full Automation state
    // during a refresh and avoids the startup race between channel and settings.
    await loadSettings();
    await loadLogoStatus();
    switchChannel(currentChannel);
    await loadAll();
    // Keep the dashboard calendar and automation cards synchronized with the
    // publisher while the page remains open. The publisher updates SQLite in
    // the background, so refreshing jobs alone leaves stale schedule badges.
    setInterval(() => {
        loadJobs();
        loadSchedules();
        loadAutomationStatus();
    }, 4000);
};
</script>
</body>
</html>
'''


if __name__ == '__main__':
    import uvicorn
    # Windows' Proactor loop can log noisy WinError 10054 tracebacks when a
    # browser cancels a ranged video request during seek/pause/close. The
    # selector loop lets Uvicorn treat that normal disconnect as a closed
    # client connection while preserving genuine application exceptions.
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    uvicorn.run(app, host=HOST, port=PORT, reload=False)
