
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import boto3
import requests
from dotenv import load_dotenv

# =============================================================
# CONFIGURATION
# =============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / '.env')


def project_path(value):
    """Resolve relative paths from the ClipForge project directory."""
    path = Path(value)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path


# =============================================================
# PROVIDER STATUS
# =============================================================

def status():
    secret = project_path(
        os.getenv('YOUTUBE_CLIENT_SECRET_FILE', 'client_secret.json')
    )

    return {
        'youtube': secret.is_file(),

        'instagram': bool(
            os.getenv('System_Access_Token')
            and os.getenv('VEXRYN_INSTAGRAM_BUSINESS_ACCOUNT_ID', os.getenv('INSTAGRAM_BUSINESS_ACCOUNT_ID'))
        ),

        'facebook': bool(
            os.getenv('System_Access_Token')
            and os.getenv('VEXRYN_META_PAGE_ID', os.getenv('META_PAGE_ID'))
        )
    }


# =============================================================
# YOUTUBE UPLOAD
# =============================================================

YOUTUBE_UPLOAD_SCOPES = [
    'https://www.googleapis.com/auth/youtube.upload',
    'https://www.googleapis.com/auth/youtube.readonly',
]


def resolve_youtube_paths(channel_slug=None):
    """Resolve (client_secret_path, token_path) for any Vexryn channel slug."""
    slug = (channel_slug or 'vexryn_gta6').strip() or 'vexryn_gta6'
    ch = None
    try:
        from .db import get_channel
        ch = get_channel(slug)
    except Exception:
        ch = None

    vexryn_secret = project_path('client_secret_vexryn.json')
    if not vexryn_secret.is_file():
        vexryn_secret = project_path('data/client_secret_vexryn.json')
    default_secret = project_path(os.getenv('YOUTUBE_CLIENT_SECRET_FILE', 'client_secret.json'))

    secret = None
    if ch and ch.get('oauth_secret_path'):
        cand = project_path(ch['oauth_secret_path'])
        if cand.is_file():
            secret = cand
    if secret is None:
        slug_secret = project_path(f'client_secret_{slug}.json')
        if slug_secret.is_file():
            secret = slug_secret
        elif vexryn_secret.is_file():
            secret = vexryn_secret
        else:
            secret = default_secret

    if ch and ch.get('oauth_token_path'):
        token = project_path(ch['oauth_token_path'])
    elif slug == 'vexryn_gta6':
        token = project_path('data/youtube_token_vexryn.json')
    else:
        token = project_path(f'data/youtube_token_{slug}.json')

    return secret, token


def get_channel_oauth_status(channel_slug=None):
    """Return non-sensitive OAuth connection status for a channel."""
    secret, token = resolve_youtube_paths(channel_slug)
    token_exists = token.is_file()
    secret_exists = secret.is_file()
    connected = False
    needs_reauth = False
    if token_exists:
        try:
            from google.oauth2.credentials import Credentials
            creds = Credentials.from_authorized_user_file(str(token), YOUTUBE_UPLOAD_SCOPES)
            connected = bool(creds and (creds.valid or creds.refresh_token))
            needs_reauth = not connected
        except Exception:
            needs_reauth = True
    return {
        'channel_slug': channel_slug or 'vexryn_gta6',
        'secret_exists': secret_exists,
        'token_exists': token_exists,
        'connected': connected,
        'needs_reauth': needs_reauth,
        'secret_file': secret.name,
        'token_file': token.name,
    }


def get_youtube_service(channel_slug=None, interactive=False, scopes=None):
    """Load, refresh, or authorize YouTube API credentials and return a service client."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google.auth.exceptions import RefreshError
    from googleapiclient.discovery import build

    use_scopes = scopes or YOUTUBE_UPLOAD_SCOPES
    secret, token = resolve_youtube_paths(channel_slug)

    if not secret.is_file():
        raise RuntimeError(f'YouTube OAuth client file is missing: {secret.name}')

    creds = None
    if token.is_file():
        try:
            creds = Credentials.from_authorized_user_file(str(token), use_scopes)
        except (ValueError, OSError):
            print('[YouTube] Existing token is unreadable.')
            creds = None

    if creds and not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                print('[YouTube] Refreshing access token...')
                creds.refresh(Request())
                print('[YouTube] Token refreshed successfully.')
                token.parent.mkdir(parents=True, exist_ok=True)
                token.write_text(creds.to_json(), encoding='utf-8')
            except RefreshError:
                print('[YouTube] Refresh token rejected. Re-authorization is required.')
                creds = None
        else:
            creds = None

    if not creds or not creds.valid:
        if not interactive:
            raise RuntimeError(
                f"YouTube channel '{channel_slug or 'vexryn_gta6'}' is not authorized or token expired. "
                "Please connect/re-authorize the channel in Settings -> Channels."
            )
        print('[YouTube] Starting Google OAuth authorization...')
        flow = InstalledAppFlow.from_client_secrets_file(str(secret), use_scopes)
        creds = flow.run_local_server(port=0, access_type='offline', prompt='consent')
        if not creds or not creds.valid:
            raise RuntimeError('Google OAuth authorization failed.')
        if not creds.refresh_token:
            raise RuntimeError(
                'Google did not return a refresh token. '
                'Please revoke this app access in your Google Account and authorize again.'
            )
        token.parent.mkdir(parents=True, exist_ok=True)
        token.write_text(creds.to_json(), encoding='utf-8')
        print('[YouTube] Authentication token saved.')

    return build('youtube', 'v3', credentials=creds)


def connect_channel_youtube_oauth(channel_slug: str):
    """Run interactive OAuth for a channel and record its YouTube channel ID."""
    all_scopes = [
        'https://www.googleapis.com/auth/youtube.upload',
        'https://www.googleapis.com/auth/youtube.readonly',
        'https://www.googleapis.com/auth/youtube',
        'https://www.googleapis.com/auth/yt-analytics.readonly',
    ]
    service = get_youtube_service(channel_slug=channel_slug, interactive=True, scopes=all_scopes)
    resp = service.channels().list(part='snippet', mine=True).execute()
    items = resp.get('items') or []
    yt_id = items[0]['id'] if items else ''
    yt_title = items[0]['snippet']['title'] if items else ''
    try:
        from .db import execute, now
        _, token = resolve_youtube_paths(channel_slug)
        rel_token = str(token.relative_to(PROJECT_ROOT)).replace('\\', '/') if token.is_relative_to(PROJECT_ROOT) else str(token)
        execute(
            "UPDATE channels SET youtube_channel_id = ?, oauth_token_path = ?, updated_at = ? WHERE slug = ?",
            (yt_id, rel_token, now(), channel_slug),
        )
    except Exception:
        pass
    return {'ok': True, 'channel_slug': channel_slug, 'youtube_channel_id': yt_id, 'youtube_title': yt_title}


def youtube_upload(path, title, description, channel_slug=None, tags=None, category_id='20', progress_callback=None):
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload

    if not Path(path).is_file():
        raise RuntimeError(f'Video file does not exist: {path}')

    service = get_youtube_service(channel_slug=channel_slug, interactive=False)

    snippet = {
        'title': (title or 'Vexryn Gaming')[:100],
        'description': (description or '')[:5000],
        'categoryId': str(category_id or '20'),
    }
    if tags:
        clean_tags = [str(t).lstrip('#').strip() for t in tags if str(t).strip()]
        if clean_tags:
            snippet['tags'] = clean_tags[:20]

    body = {
        'snippet': snippet,
        'status': {
            'privacyStatus': 'public',
            'selfDeclaredMadeForKids': False,
        },
    }

    chunk_size = 10 * 1024 * 1024  # 10 MB resumable chunks for reliable long-form uploads
    request = service.videos().insert(
        part='snippet,status',
        body=body,
        media_body=MediaFileUpload(
            str(path),
            chunksize=chunk_size,
            resumable=True,
        ),
    )

    response = None
    print(f'[YouTube] Upload started for channel={channel_slug or "vexryn_gta6"}...')

    try:
        while response is None:
            status_obj, response = request.next_chunk()
            if status_obj and progress_callback:
                try:
                    progress_callback(int(status_obj.progress() * 100))
                except Exception:
                    pass
    except HttpError as err:
        reason = ''
        try:
            reason = err.error_details[0].get('reason', '') if err.error_details else ''
        except Exception:
            pass
        if err.resp.status == 403 and 'quota' in (str(err).lower() + reason.lower()):
            raise RuntimeError('YouTube API daily quota exceeded. Schedule will retry safely later.') from err
        if err.resp.status == 401:
            raise RuntimeError('YouTube OAuth authorization expired or revoked. Please reconnect the channel.') from err
        raise RuntimeError(f'YouTube API error ({err.resp.status}): {reason or err}') from err

    video_id = (response or {}).get('id')
    if not video_id:
        raise RuntimeError('YouTube upload completed without returning a video ID.')

    if progress_callback:
        try:
            progress_callback(100)
        except Exception:
            pass

    print(f'[YouTube] Upload successful. Video ID: {video_id}')
    return video_id


# =============================================================
# FACEBOOK AND INSTAGRAM UPLOAD
# =============================================================

def get_meta_credentials(channel_slug=None):
    slug = (channel_slug or 'vexryn_gta6').lower()
    prefix = ""
    try:
        from .db import get_channel
        ch = get_channel(slug)
        if ch and ch.get('meta_prefix'):
            prefix = ch['meta_prefix']
    except Exception:
        pass
    if not prefix and 'vexryn' in slug:
        prefix = "VEXRYN_"

    # Never fall back from one creator to another.  A missing creator-specific
    # mapping must fail closed instead of silently publishing to the legacy
    # META_PAGE_ID or Instagram account.
    if not prefix:
        return '', '', ''

    # Prefer the System User credential so expired legacy tokens cannot win.
    system_token = (os.getenv('System_Access_Token') or '').strip()
    ch_token = system_token or (os.getenv(f'{prefix}META_PAGE_ACCESS_TOKEN') or '').strip()
    ch_page_id = (os.getenv(f'{prefix}META_PAGE_ID') or '').strip()
    ch_ig_id = (os.getenv(f'{prefix}INSTAGRAM_BUSINESS_ACCOUNT_ID') or '').strip()

    # A System User token is the source credential, but Page publishing APIs
    # require the Page token derived from that System User. Derive it at
    # runtime so it is never persisted, logged, or confused with the source
    # System User token.
    if system_token and ch_page_id:
        try:
            page_response = requests.get(
                'https://graph.facebook.com/v20.0/me/accounts',
                params={'fields': 'id,access_token', 'access_token': system_token},
                timeout=30,
            )
            if page_response.status_code == 200:
                for page in page_response.json().get('data', []):
                    if str(page.get('id')) == str(ch_page_id) and page.get('access_token'):
                        ch_token = page['access_token']
                        break
        except requests.RequestException:
            pass

    if ch_token:
        access_token = ch_token
        page_id = ch_page_id
        instagram_id = ch_ig_id
        return access_token, page_id, instagram_id

    access_token = (os.getenv(f'{prefix}META_PAGE_ACCESS_TOKEN') or '').strip()
    page_id = ch_page_id
    instagram_id = ch_ig_id
    return access_token, page_id, instagram_id


def _is_recent_iso_timestamp(ts, max_age_seconds=300):
    """Return True if an ISO-8601 timestamp string is within max_age_seconds of now."""
    if not ts:
        return True
    try:
        norm_ts = ts.strip()
        if norm_ts.endswith('Z'):
            norm_ts = norm_ts[:-1] + '+00:00'
        elif len(norm_ts) >= 5 and norm_ts[-5] in ('+', '-') and ':' not in norm_ts[-5:]:
            norm_ts = norm_ts[:-2] + ':' + norm_ts[-2:]
        dt = datetime.fromisoformat(norm_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() <= max_age_seconds
    except Exception:
        return True


def _title_matches(candidate, title):
    """Return True if candidate text shares the leading prefix of title."""
    title_prefix = (title or '').strip().lower()[:40]
    if not title_prefix:
        return True
    cand = (candidate or '').strip().lower()
    return cand.startswith(title_prefix) or title_prefix in cand


def _recover_recent_instagram_media(instagram_id, access_token, title, wait_seconds=4, max_age_seconds=240):
    """Check recent IG Reels after a 5xx/timeout in case Meta published silently."""
    if not (instagram_id and access_token):
        return None
    try:
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        res = requests.get(
            f'https://graph.facebook.com/v20.0/{instagram_id}/media',
            params={'fields': 'id,caption,permalink,timestamp', 'limit': 5, 'access_token': access_token},
            timeout=15,
        )
        if res.status_code != 200:
            return None
        for item in res.json().get('data', []):
            if not _is_recent_iso_timestamp(item.get('timestamp'), max_age_seconds):
                continue
            if _title_matches(item.get('caption'), title):
                return item
    except Exception:
        pass
    return None


def _recover_recent_facebook_video(page_id, access_token, title, wait_seconds=3, max_age_seconds=300):
    """Check recent Facebook Page videos after a timeout/error in case upload succeeded."""
    if not (page_id and access_token):
        return None
    try:
        if wait_seconds > 0:
            time.sleep(wait_seconds)
        res = requests.get(
            f'https://graph.facebook.com/v20.0/{page_id}/videos',
            params={'fields': 'id,title,description,created_time,permalink_url,status', 'limit': 5, 'access_token': access_token},
            timeout=15,
        )
        if res.status_code != 200:
            return None
        for item in res.json().get('data', []):
            if not _is_recent_iso_timestamp(item.get('created_time'), max_age_seconds):
                continue
            video_status = ((item.get('status') or {}).get('video_status') or '').lower()
            if video_status == 'error':
                continue
            if _title_matches(item.get('title'), title) or _title_matches(item.get('description'), title):
                return item
    except Exception:
        pass
    return None


@contextmanager
def _staged_s3_video_url(path, label):
    """Upload a video temporarily to S3 and yield a presigned URL, deleting it afterward."""
    size_mb = Path(path).stat().st_size / (1024 * 1024)
    print(f'[{label}] Staging video to S3 ({size_mb:.1f} MB)...', flush=True)
    bucket = os.getenv('CLIPFORGE_S3_BUCKET', 'clipforge-temp-343218199395')
    region = os.getenv('AWS_REGION', 'us-east-1')
    s3 = boto3.client('s3', region_name=region)
    object_key = f'clipforge/{int(time.time())}/{Path(path).name}'
    s3.upload_file(path, bucket, object_key, ExtraArgs={'ContentType': 'video/mp4'})
    try:
        yield s3.generate_presigned_url(
            'get_object',
            Params={'Bucket': bucket, 'Key': object_key},
            ExpiresIn=3600,
        )
    finally:
        try:
            s3.delete_object(Bucket=bucket, Key=object_key)
            print(f"[S3] Cleaned up temporary object {object_key}", flush=True)
        except Exception as clean_err:
            print(f"[S3] Warning: Failed to delete temporary S3 object {object_key}: {clean_err}", flush=True)


def meta_upload(path, title, description, platform, channel_slug=None):

    if platform == 'facebook':
        print(f'[Facebook] Checking access token (channel={channel_slug or "default"})...', flush=True)
    elif platform == 'instagram':
        print(f'[Instagram] Checking access token (channel={channel_slug or "default"})...', flush=True)

    access_token, page_id, instagram_id = get_meta_credentials(channel_slug)

    # =========================================================
    # FACEBOOK PAGE
    # =========================================================

    if platform == 'facebook':

        if not access_token:
            raise RuntimeError(
                'META_PAGE_ACCESS_TOKEN is missing.'
            )

        if not page_id:
            raise RuntimeError(
                'META_PAGE_ID is missing.'
            )

        print(f'[Facebook] Token ready (Page ID: {page_id}).', flush=True)
        file_size = Path(path).stat().st_size
        size_mb = file_size / (1024 * 1024)

        def _fb_chunked_upload():
            gv_url = f'https://graph-video.facebook.com/v20.0/{page_id}/videos'
            print(f'[Facebook] Upload started ({size_mb:.1f} MB, chunked)...', flush=True)
            start_res = requests.post(
                gv_url,
                data={
                    'access_token': access_token,
                    'upload_phase': 'start',
                    'file_size': str(file_size),
                },
                timeout=(20, 60),
            )
            if start_res.status_code >= 400:
                raise RuntimeError(f'Facebook chunked upload start failed: {start_res.status_code} {start_res.text}')
            start_data = start_res.json()
            session_id = start_data.get('upload_session_id')
            video_id = start_data.get('video_id')
            start_offset = int(start_data.get('start_offset', 0))
            end_offset = int(start_data.get('end_offset', 0))

            chunk_idx = 0
            with open(path, 'rb') as vf:
                while start_offset < end_offset and end_offset > 0:
                    chunk_idx += 1
                    pct = min(100, int((start_offset / max(1, file_size)) * 100))
                    print(f'[Facebook] Uploading chunk {chunk_idx} ({pct}%)...', flush=True)
                    vf.seek(start_offset)
                    chunk = vf.read(end_offset - start_offset)
                    tr_res = requests.post(
                        gv_url,
                        data={
                            'access_token': access_token,
                            'upload_phase': 'transfer',
                            'upload_session_id': session_id,
                            'start_offset': str(start_offset),
                        },
                        files={'video_file_chunk': (Path(path).name, chunk, 'video/mp4')},
                        timeout=(20, 300),
                    )
                    if tr_res.status_code >= 400:
                        raise RuntimeError(f'Facebook chunked transfer failed: {tr_res.status_code} {tr_res.text}')
                    tr_data = tr_res.json()
                    start_offset = int(tr_data.get('start_offset', end_offset))
                    end_offset = int(tr_data.get('end_offset', start_offset))

            print('[Facebook] Finalizing video upload...', flush=True)
            fin_res = requests.post(
                gv_url,
                data={
                    'access_token': access_token,
                    'upload_phase': 'finish',
                    'upload_session_id': session_id,
                    'title': title[:255],
                    'description': description[:5000],
                },
                timeout=(20, 60),
            )
            if fin_res.status_code >= 500:
                recovered = _recover_recent_facebook_video(page_id, access_token, title)
                if recovered and recovered.get('id'):
                    print(f"[Facebook] Upload successful (recovered after {fin_res.status_code}). Video ID: {recovered['id']}", flush=True)
                    return recovered['id']
            if fin_res.status_code >= 400 or not fin_res.json().get('success'):
                raise RuntimeError(f'Facebook chunked finish failed: {fin_res.status_code} {fin_res.text}')
            return video_id

        def _fb_url_upload():
            with _staged_s3_video_url(path, 'Facebook') as video_url:
                print('[Facebook] Uploading via Graph file_url...', flush=True)
                url_res = requests.post(
                    f'https://graph.facebook.com/v20.0/{page_id}/videos',
                    data={
                        'access_token': access_token,
                        'file_url': video_url,
                        'title': title[:255],
                        'description': description[:5000],
                    },
                    timeout=(20, 180),
                )
            if url_res.status_code >= 500:
                recovered = _recover_recent_facebook_video(page_id, access_token, title)
                if recovered and recovered.get('id'):
                    print(f"[Facebook] Upload successful (recovered after {url_res.status_code}). Video ID: {recovered['id']}", flush=True)
                    return recovered['id']
            if url_res.status_code >= 400:
                raise RuntimeError(f'Facebook video upload failed: {url_res.status_code} {url_res.text}')
            vid = url_res.json().get('id')
            if not vid:
                raise RuntimeError(f'Facebook did not return a video ID: {url_res.text}')
            return vid

        def _run_fb_chunked_with_fallback():
            try:
                vid = _fb_chunked_upload()
            except (requests.Timeout, requests.ConnectionError) as net_err:
                print('[Facebook] Chunked upload network error; checking recent Page videos...', flush=True)
                recovered = _recover_recent_facebook_video(page_id, access_token, title)
                if recovered and recovered.get('id'):
                    print(f"[Facebook] Upload successful (recovered). Video ID: {recovered['id']}", flush=True)
                    return recovered['id']
                print(f'[Facebook] Chunked endpoint unreachable ({net_err}); falling back to S3 file_url upload...', flush=True)
                try:
                    vid = _fb_url_upload()
                except (requests.Timeout, requests.ConnectionError) as fallback_err:
                    recovered = _recover_recent_facebook_video(page_id, access_token, title)
                    if recovered and recovered.get('id'):
                        print(f"[Facebook] Upload successful (recovered after fallback timeout). Video ID: {recovered['id']}", flush=True)
                        return recovered['id']
                    raise fallback_err
            if not vid:
                raise RuntimeError('Facebook chunked upload did not return a video ID.')
            print(f'[Facebook] Upload successful. Video ID: {vid}', flush=True)
            return vid

        # Use chunked resumable upload for >45 MB MP4s to avoid HTTP 413.
        if file_size > 45 * 1024 * 1024:
            return _run_fb_chunked_with_fallback()

        print(f'[Facebook] Upload started ({size_mb:.1f} MB, direct)...', flush=True)
        upload_url = (
            f'https://graph.facebook.com/v26.0/'
            f'{page_id}/videos'
        )

        try:
            with open(path, 'rb') as video_file:
                response = requests.post(
                    upload_url,
                    params={
                        'access_token': access_token,
                        'title': title[:255],
                        'description': description[:5000],
                    },
                    files={
                        'source': (
                            Path(path).name,
                            video_file,
                            'video/mp4'
                        )
                    },
                    timeout=(20, 300)
                )
        except (requests.Timeout, requests.ConnectionError) as net_err:
            print('[Facebook] Direct upload timed out; checking recent Page videos...', flush=True)
            recovered = _recover_recent_facebook_video(page_id, access_token, title)
            if recovered and recovered.get('id'):
                print(f"[Facebook] Upload successful (recovered). Video ID: {recovered['id']}", flush=True)
                return recovered['id']
            raise net_err

        if response.status_code == 413:
            print('[Facebook] Direct upload hit 413; switching to chunked upload...', flush=True)
            return _run_fb_chunked_with_fallback()

        if response.status_code >= 500:
            recovered = _recover_recent_facebook_video(page_id, access_token, title)
            if recovered and recovered.get('id'):
                print(f"[Facebook] Upload successful (recovered after {response.status_code}). Video ID: {recovered['id']}", flush=True)
                return recovered['id']

        if response.status_code >= 400:
            raise RuntimeError(
                f'Facebook video upload failed: '
                f'{response.status_code} '
                f'{response.text}'
            )

        video_id = response.json().get('id')

        if not video_id:
            raise RuntimeError(
                f'Facebook did not return a video ID: '
                f'{response.text}'
            )

        print(f'[Facebook] Upload successful. Video ID: {video_id}', flush=True)
        return video_id

    # =========================================================
    # INSTAGRAM REELS
    # =========================================================

    if platform == 'instagram':

        if not access_token:
            raise RuntimeError(
                'META_PAGE_ACCESS_TOKEN or META_ACCESS_TOKEN is missing.'
            )

        if not instagram_id:
            raise RuntimeError(
                'INSTAGRAM_BUSINESS_ACCOUNT_ID is missing.'
            )

        print(f'[Instagram] Token ready (IG ID: {instagram_id}).', flush=True)

        with _staged_s3_video_url(path, 'Instagram') as video_url:

            # -----------------------------------------------------
            # CREATE INSTAGRAM REEL CONTAINER
            # -----------------------------------------------------

            graph_url = (
                f'https://graph.facebook.com/v20.0/{instagram_id}/media'
            )

            print('[Instagram] Upload started (creating Reel container)...', flush=True)
            response = requests.post(
                graph_url,

                params={
                    'media_type': 'REELS',
                    'video_url': video_url,
                    'caption': (
                        f'{title}\n\n'
                        f'{description}'
                    )[:2200],
                    'access_token': access_token
                },

                timeout=60
            )

            if response.status_code >= 400:
                raise RuntimeError(
                    f'Instagram container creation failed: '
                    f'{response.status_code} '
                    f'{response.text}'
                )

            container_id = response.json().get('id')

            if not container_id:
                raise RuntimeError(
                    f'Instagram did not return a container ID: '
                    f'{response.text}'
                )

            print(f'[Instagram] Container created ({container_id}). Processing video...', flush=True)

            # -----------------------------------------------------
            # WAIT FOR INSTAGRAM PROCESSING
            # -----------------------------------------------------

            status_url = (
                f'https://graph.facebook.com/v20.0/{container_id}'
            )

            deadline = time.time() + 300
            last_status_logged = None

            while time.time() < deadline:

                status_response = requests.get(
                    status_url,

                    params={
                        'fields': 'status_code,status',
                        'access_token': access_token
                    },

                    timeout=30
                )

                if status_response.status_code >= 400:
                    raise RuntimeError(
                        f'Instagram status check failed: '
                        f'{status_response.status_code} '
                        f'{status_response.text}'
                    )

                data = status_response.json()

                status_code = data.get('status_code')
                if status_code != last_status_logged:
                    print(f'[Instagram] Processing status: {status_code}', flush=True)
                    last_status_logged = status_code

                if status_code == 'FINISHED':
                    break

                if status_code == 'ERROR':
                    raise RuntimeError(
                        f'Instagram media processing failed: '
                        f'{data.get("status", data)}'
                    )

                time.sleep(10)

            else:
                raise RuntimeError(
                    'Instagram media processing timed out '
                    'after 5 minutes.'
                )

            # -----------------------------------------------------
            # PUBLISH REEL
            # -----------------------------------------------------

            print(f'[Instagram] Publishing Reel container {container_id}...', flush=True)
            publish_url = (
                f'https://graph.facebook.com/v20.0/{instagram_id}/media_publish'
            )

            try:
                publish_response = requests.post(
                    publish_url,
                    params={
                        'creation_id': container_id,
                        'access_token': access_token
                    },
                    timeout=60
                )
            except (requests.Timeout, requests.ConnectionError) as net_err:
                print('[Instagram] Publish request timed out; verifying recent Reels on account...', flush=True)
                recovered = _recover_recent_instagram_media(instagram_id, access_token, title)
                if recovered and recovered.get('id'):
                    print(f"[Instagram] Upload successful (recovered). Media ID: {recovered['id']} ({recovered.get('permalink', '')})", flush=True)
                    return recovered['id']
                raise net_err

            if publish_response.status_code >= 500:
                print(f'[Instagram] Publish returned {publish_response.status_code}; checking if Reel actually went live...', flush=True)
                recovered = _recover_recent_instagram_media(instagram_id, access_token, title)
                if recovered and recovered.get('id'):
                    print(f"[Instagram] Upload successful (recovered after {publish_response.status_code}). Media ID: {recovered['id']} ({recovered.get('permalink', '')})", flush=True)
                    return recovered['id']

            if publish_response.status_code >= 400:
                raise RuntimeError(
                    f'Instagram publishing failed: '
                    f'{publish_response.status_code} '
                    f'{publish_response.text}'
                )

            media_id = publish_response.json().get('id')

            if not media_id:
                raise RuntimeError(
                    f'Instagram did not return a media ID: '
                    f'{publish_response.text}'
                )

            print(f'[Instagram] Upload successful. Media ID: {media_id}', flush=True)
            return media_id


    # =========================================================
    # UNSUPPORTED PLATFORM
    # =========================================================

    raise RuntimeError(
        f'{platform} publishing is not implemented yet.'
    )
