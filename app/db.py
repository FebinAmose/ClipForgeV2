import sqlite3
import json
import uuid
from datetime import datetime, timezone

from .config import DB_PATH, DAILY_SLOTS, LONG_DAILY_SLOTS, TIMEZONE


def now():
    return datetime.now(timezone.utc).isoformat()


def connect():
    c = sqlite3.connect(
        DB_PATH,
        check_same_thread=False
    )
    c.row_factory = sqlite3.Row
    return c


def init_db():
    c = connect()

    c.executescript(
        '''
        CREATE TABLE IF NOT EXISTS jobs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            title TEXT,
            status TEXT DEFAULT 'queued',
            progress INTEGER DEFAULT 0,
            message TEXT,
            created_at TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clips(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER,
            path TEXT,
            title TEXT,
            duration REAL,
            transcript TEXT,
            status TEXT DEFAULT 'ready',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS schedules(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_id INTEGER,
            run_at TEXT,
            title TEXT,
            description TEXT,
            hashtags TEXT,
            platforms TEXT,
            status TEXT DEFAULT 'scheduled',
            attempts INTEGER DEFAULT 0,
            last_error TEXT,
            created_at TEXT,
            updated_at TEXT,
            platform_results TEXT DEFAULT '{}',
            published_at TEXT
        );

        CREATE TABLE IF NOT EXISTS publication_records(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_id INTEGER NOT NULL,
            schedule_id INTEGER NOT NULL,
            platform TEXT NOT NULL,
            attempt_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled',
            external_id TEXT,
            url TEXT,
            published_at TEXT,
            verified_at TEXT,
            error TEXT,
            created_at TEXT,
            updated_at TEXT,
            UNIQUE(schedule_id, platform),
            UNIQUE(attempt_id)
        );

        CREATE UNIQUE INDEX IF NOT EXISTS uq_schedules_active_clip_channel
        ON schedules(clip_id, channel_slug)
        WHERE status NOT IN ('failed', 'cancelled');

        CREATE TABLE IF NOT EXISTS settings(
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE IF NOT EXISTS accounts(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT UNIQUE,
            status TEXT,
            account_name TEXT,
            details TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS channels(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT UNIQUE,
            name TEXT,
            mode TEXT,
            description TEXT,
            settings TEXT DEFAULT '{}',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clip_candidates(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER,
            channel_slug TEXT DEFAULT 'vexryn_gta6',
            start REAL,
            end REAL,
            duration REAL,
            title TEXT,
            transcript TEXT,
            hook_score REAL DEFAULT 0.0,
            standalone_score REAL DEFAULT 0.0,
            quality_score REAL DEFAULT 0.0,
            reasoning TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clip_evaluations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id INTEGER,
            clip_id INTEGER,
            reviewer_score REAL DEFAULT 0.0,
            verdict TEXT,
            hook_critique TEXT DEFAULT '',
            context_critique TEXT DEFAULT '',
            payoff_critique TEXT DEFAULT '',
            alternative_hooks TEXT DEFAULT '[]',
            adjusted_start REAL,
            adjusted_end REAL,
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS tasks(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_type TEXT,
            channel_slug TEXT,
            status TEXT DEFAULT 'queued',
            progress INTEGER DEFAULT 0,
            payload TEXT DEFAULT '{}',
            result TEXT DEFAULT '{}',
            error TEXT DEFAULT '',
            attempts INTEGER DEFAULT 0,
            created_at TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clip_feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_id INTEGER,
            channel_slug TEXT,
            rating INTEGER DEFAULT 0,
            feedback_type TEXT DEFAULT '',
            notes TEXT DEFAULT '',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS story_generations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_slug TEXT DEFAULT 'vexryn_gta6',
            topic TEXT,
            script TEXT,
            voice TEXT,
            audio_path TEXT,
            video_path TEXT,
            status TEXT DEFAULT 'draft',
            metadata TEXT DEFAULT '{}',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS tournament_rounds(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER,
            candidate_id INTEGER,
            title TEXT,
            score_entertainment REAL DEFAULT 0.0,
            score_visual REAL DEFAULT 0.0,
            score_humor REAL DEFAULT 0.0,
            score_hook REAL DEFAULT 0.0,
            score_story REAL DEFAULT 0.0,
            score_audio REAL DEFAULT 0.0,
            total_score REAL DEFAULT 0.0,
            verdict TEXT DEFAULT 'contender',
            evidence TEXT DEFAULT '{}',
            explanation TEXT DEFAULT '',
            created_at TEXT
        );

        CREATE TABLE IF NOT EXISTS clip_learning_feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            clip_id INTEGER,
            channel_slug TEXT DEFAULT 'vexryn_gta6',
            user_choice TEXT,
            features TEXT DEFAULT '{}',
            created_at TEXT
        );
        '''
    )

    # ---------------------------------------------------------
    # Safe migrations for columns
    # ---------------------------------------------------------

    def get_columns(table):
        return {
            row['name']
            for row in c.execute(f'PRAGMA table_info({table})').fetchall()
        }

    # Schedules migrations
    sched_cols = get_columns('schedules')
    if 'platform_results' not in sched_cols:
        c.execute("ALTER TABLE schedules ADD COLUMN platform_results TEXT DEFAULT '{}'")
    if 'published_at' not in sched_cols:
        c.execute("ALTER TABLE schedules ADD COLUMN published_at TEXT")
    if 'channel_slug' not in sched_cols:
        c.execute("ALTER TABLE schedules ADD COLUMN channel_slug TEXT DEFAULT 'vexryn_gta6'")
    if 'upload_progress' not in sched_cols:
        c.execute("ALTER TABLE schedules ADD COLUMN upload_progress INTEGER DEFAULT 0")
    if 'content_type' not in sched_cols:
        c.execute("ALTER TABLE schedules ADD COLUMN content_type TEXT DEFAULT 'short'")

    # Replace legacy single-clip unique index with per-(clip_id, channel_slug) unique index
    # so the same video can be scheduled across multiple Vexryn channels while still preventing
    # duplicate uploads to the same channel.
    c.execute("DROP INDEX IF EXISTS uq_schedules_active_clip")
    c.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_schedules_active_clip_channel
        ON schedules(clip_id, channel_slug)
        WHERE status NOT IN ('failed', 'cancelled')
        """
    )

    # Optional streamer layout & long-form settings. Existing jobs remain normal shorts.
    job_cols = get_columns('jobs')
    for col, definition in [
        ('video_mode', "TEXT DEFAULT 'streamer'"),
        ('facecam_layout', "TEXT DEFAULT 'top'"),
        ('facecam_crop', "TEXT DEFAULT '{}'"),
        ('content_type', "TEXT DEFAULT 'short'"),
        ('extraction_mode', "TEXT DEFAULT 'auto'"),
        ('segments_json', "TEXT DEFAULT '[]'"),
        ('render_options', "TEXT DEFAULT '{}'"),
    ]:
        if col not in job_cols:
            c.execute(f"ALTER TABLE jobs ADD COLUMN {col} {definition}")

    # Clips migrations
    clip_cols = get_columns('clips')
    if 'clip_uid' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN clip_uid TEXT")
    for row in c.execute("SELECT id FROM clips WHERE clip_uid IS NULL OR clip_uid='' ").fetchall():
        c.execute("UPDATE clips SET clip_uid=? WHERE id=?", (f"clip_{uuid.uuid4()}", row['id']))
    if 'description' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN description TEXT DEFAULT ''")
    if 'hashtags' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN hashtags TEXT DEFAULT '[]'")
    if 'channel_slug' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN channel_slug TEXT DEFAULT 'vexryn_gta6'")
    if 'quality_score' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN quality_score REAL DEFAULT 0.0")
    if 'reviewer_verdict' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN reviewer_verdict TEXT DEFAULT 'approved'")
    if 'hook_options' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN hook_options TEXT DEFAULT '[]'")
    if 'selected_hook' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN selected_hook TEXT DEFAULT ''")
    if 'signals_summary' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN signals_summary TEXT DEFAULT '{}'")
    if 'tournament_rank' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN tournament_rank INTEGER DEFAULT 0")
    if 'start_time' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN start_time REAL DEFAULT 0.0")
    if 'end_time' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN end_time REAL DEFAULT 0.0")
    if 'selection_reason' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN selection_reason TEXT DEFAULT ''")
    if 'facecam_status' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN facecam_status TEXT DEFAULT 'unknown'")
    if 'facecam_confidence' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN facecam_confidence REAL DEFAULT 0.0")
    if 'qc_status' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN qc_status TEXT DEFAULT 'pending'")
    if 'qc_report' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN qc_report TEXT DEFAULT '{}'")
    if 'render_error' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN render_error TEXT DEFAULT ''")
    if 'content_status' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN content_status TEXT DEFAULT 'ready_for_approval'")
    if 'ai_provider' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN ai_provider TEXT DEFAULT 'deterministic_fallback'")
    if 'title_options' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN title_options TEXT DEFAULT '[]'")
    if 'content_type' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN content_type TEXT DEFAULT 'short'")
    if 'chapters_json' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN chapters_json TEXT DEFAULT '[]'")
    if 'segments_json' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN segments_json TEXT DEFAULT '[]'")
    if 'channel_metadata' not in clip_cols:
        c.execute("ALTER TABLE clips ADD COLUMN channel_metadata TEXT DEFAULT '{}'")

    # Jobs migrations
    job_cols = get_columns('jobs')
    if 'channel_slug' not in job_cols:
        c.execute("ALTER TABLE jobs ADD COLUMN channel_slug TEXT DEFAULT 'vexryn_gta6'")

    # Channels migrations
    chan_cols = get_columns('channels')
    for col, definition in [
        ('is_active', 'INTEGER DEFAULT 1'),
        ('youtube_channel_id', "TEXT DEFAULT ''"),
        ('oauth_secret_path', "TEXT DEFAULT ''"),
        ('oauth_token_path', "TEXT DEFAULT ''"),
        ('meta_prefix', "TEXT DEFAULT 'VEXRYN_'"),
        ('content_types', "TEXT DEFAULT '[\"short\",\"long_form\"]'"),
        ('updated_at', "TEXT DEFAULT ''"),
    ]:
        if col not in chan_cols:
            c.execute(f"ALTER TABLE channels ADD COLUMN {col} {definition}")

    # Publication records migrations
    pub_cols = get_columns('publication_records')
    if 'channel_slug' not in pub_cols:
        c.execute("ALTER TABLE publication_records ADD COLUMN channel_slug TEXT DEFAULT 'vexryn_gta6'")
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_pub_records_clip_channel ON publication_records(clip_id, channel_slug, platform)"
    )

    # Discontinue Midnight Theory channel entry while preserving historical clips/schedules/records
    c.execute("DELETE FROM channels WHERE slug = 'midnight_theory'")
    c.execute("UPDATE settings SET value = 'vexryn_gta6' WHERE key = 'active_channel' AND value = 'midnight_theory'")

    # ---------------------------------------------------------
    # Seed Vexryn Channel Profile
    # ---------------------------------------------------------
    default_channels = [
        (
            'vexryn_gta6',
            'Vexryn (GTA 6)',
            'clipper',
            'High-energy gameplay highlights, full GTA missions, unexpected reactions, and cinematic moments.',
            json.dumps({
                'caption_style': 'gaming_punchy',
                'vibe': 'gameplay_action',
                'tags': ['#gta6', '#gaming', '#gameplay', '#shorts', '#funnygamermoments']
            }),
            1,
            'client_secret_vexryn.json',
            'data/youtube_token_vexryn.json',
            'VEXRYN_',
            json.dumps(['short', 'long_form']),
            now(),
            now(),
        )
    ]

    for (
        slug, name, mode, desc, settings_json,
        is_active, secret_path, token_path, meta_prefix, content_types,
        created_at, updated_at
    ) in default_channels:
        c.execute(
            '''
            INSERT OR IGNORE INTO channels(
                slug, name, mode, description, settings,
                is_active, oauth_secret_path, oauth_token_path, meta_prefix, content_types,
                created_at, updated_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                slug, name, mode, desc, settings_json,
                is_active, secret_path, token_path, meta_prefix, content_types,
                created_at, updated_at
            )
        )
        # Ensure existing vexryn_gta6 row has token/secret paths populated if empty
        c.execute(
            '''
            UPDATE channels
            SET oauth_secret_path = CASE WHEN COALESCE(oauth_secret_path, '') = '' THEN ? ELSE oauth_secret_path END,
                oauth_token_path = CASE WHEN COALESCE(oauth_token_path, '') = '' THEN ? ELSE oauth_token_path END,
                meta_prefix = CASE WHEN COALESCE(meta_prefix, '') = '' THEN ? ELSE meta_prefix END,
                is_active = COALESCE(is_active, 1)
            WHERE slug = ?
            ''',
            (secret_path, token_path, meta_prefix, slug)
        )

    # ---------------------------------------------------------
    # Default settings
    # ---------------------------------------------------------
    daily_slots = [
        x.strip()
        for x in DAILY_SLOTS
        if x.strip()
    ]

    long_daily_slots = [
        x.strip()
        for x in LONG_DAILY_SLOTS
        if x.strip()
    ]

    defaults = {
        'automation_mode': 'review',
        'daily_slots': str(daily_slots).replace("'", '"'),
        'long_daily_slots': str(long_daily_slots).replace("'", '"'),
        'timezone': TIMEZONE,
        'auto_schedule_enabled': '0',
        'active_channel': 'vexryn_gta6'
    }

    for k, v in defaults.items():
        c.execute(
            '''
            INSERT OR IGNORE INTO settings(key, value)
            VALUES(?, ?)
            ''',
            (k, v)
        )

    # Backfill independently persisted publication records from historical
    # schedule JSON. Existing posts are preserved; this is idempotent.
    for s in c.execute("SELECT id, clip_id, platforms, platform_results, status, created_at, updated_at FROM schedules").fetchall():
        try:
            platforms = json.loads(s['platforms'] or '[]')
            results = json.loads(s['platform_results'] or '{}')
        except Exception:
            continue
        for platform in platforms:
            value = results.get(platform)
            if not value:
                continue
            if isinstance(value, str):
                value = {'ok': True, 'status': 'published', 'id': value}
            status = value.get('status') or ('published' if value.get('ok') else 'failed')
            if status == 'published':
                attempt_id = f"schedule-{s['id']}-{platform}"
                c.execute(
                    '''INSERT OR IGNORE INTO publication_records
                       (clip_id,schedule_id,platform,attempt_id,status,external_id,url,published_at,verified_at,created_at,updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
                    (s['clip_id'], s['id'], platform, attempt_id, 'published', value.get('id'), value.get('url'), value.get('published_at'), value.get('published_at') or s['updated_at'], s['created_at'], s['updated_at'])
                )

    c.commit()
    c.close()


def execute(sql, args=(), fetch=False):
    c = connect()
    cur = c.execute(sql, args)
    rows = cur.fetchall() if fetch else None
    changed = cur.rowcount
    c.commit()
    c.close()
    return rows if fetch else changed


def one(sql, args=()):
    r = execute(sql, args, True)
    return dict(r[0]) if r else None


def get_channels(active_only: bool = False):
    sql = "SELECT * FROM channels"
    if active_only:
        sql += " WHERE COALESCE(is_active, 1) = 1"
    sql += " ORDER BY id ASC"
    return [dict(r) for r in execute(sql, fetch=True)]


def get_channel(slug: str):
    if not slug:
        return None
    return one("SELECT * FROM channels WHERE slug = ?", (slug,))


def upsert_channel(
    slug: str,
    name: str,
    description: str = "",
    mode: str = "clipper",
    oauth_secret_path: str = "",
    oauth_token_path: str = "",
    meta_prefix: str = "VEXRYN_",
    youtube_channel_id: str = "",
    is_active: int = 1,
    settings: dict = None,
    content_types: list = None,
):
    existing = get_channel(slug)
    ts = now()
    settings_json = json.dumps(settings or {
        'caption_style': 'gaming_punchy',
        'vibe': 'gameplay_action',
        'tags': ['#gta6', '#gaming', '#gameplay', '#shorts']
    })
    ct_json = json.dumps(content_types or ['short', 'long_form'])
    token_path = oauth_token_path or f"data/youtube_token_{slug}.json"
    secret_path = oauth_secret_path or "client_secret_vexryn.json"
    if existing:
        execute(
            """
            UPDATE channels
            SET name = ?, description = ?, mode = ?,
                oauth_secret_path = CASE WHEN ? != '' THEN ? ELSE oauth_secret_path END,
                oauth_token_path = CASE WHEN ? != '' THEN ? ELSE oauth_token_path END,
                meta_prefix = ?, youtube_channel_id = CASE WHEN ? != '' THEN ? ELSE youtube_channel_id END,
                is_active = ?, settings = ?, content_types = ?, updated_at = ?
            WHERE slug = ?
            """,
            (
                name, description, mode,
                secret_path, secret_path,
                token_path, token_path,
                meta_prefix, youtube_channel_id, youtube_channel_id,
                int(bool(is_active)), settings_json, ct_json, ts, slug
            )
        )
    else:
        execute(
            """
            INSERT INTO channels(
                slug, name, mode, description, settings,
                is_active, youtube_channel_id, oauth_secret_path, oauth_token_path,
                meta_prefix, content_types, created_at, updated_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                slug, name, mode, description, settings_json,
                int(bool(is_active)), youtube_channel_id, secret_path, token_path,
                meta_prefix, ct_json, ts, ts
            )
        )
    return get_channel(slug)


def set_channel_active(slug: str, is_active: bool):
    execute("UPDATE channels SET is_active = ?, updated_at = ? WHERE slug = ?", (1 if is_active else 0, now(), slug))
    return get_channel(slug)


def delete_channel(slug: str):
    execute("DELETE FROM channels WHERE slug = ?", (slug,))
