"""
playlist_manager.py — YouTube Playlist Manager for Vexryn GTA6
Create, list, rename, delete playlists and add/remove videos.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / '.env')


# ─────────────────────────────────────────────────────────────
#  AUTH HELPER
# ─────────────────────────────────────────────────────────────

def _yt_service(channel_slug: str = 'vexryn_gta6'):
    """Return an authenticated YouTube Data API v3 service.

    Uses the broadest scopes available in the existing token.  If the token
    lacks write scopes the caller will get a 403 from the YouTube API for
    mutating operations, but read-only calls (list playlists, list items) will
    still work fine.
    """
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    import json

    from .providers import resolve_youtube_paths
    _, token_path = resolve_youtube_paths(channel_slug)

    if not token_path.is_file():
        raise RuntimeError(f'YouTube token not found: {token_path}')

    # Read the raw token to discover which scopes it was minted with.
    raw = json.loads(token_path.read_text(encoding='utf-8'))
    existing_scopes = raw.get('scopes') or raw.get('scope', '').split()

    # Prefer broad write scope; fall back to what the token already has.
    WRITE_SCOPES = [
        'https://www.googleapis.com/auth/youtube',
        'https://www.googleapis.com/auth/youtube.force-ssl',
    ]
    # Always include at minimum read scope so the credentials object is valid.
    READ_SCOPE = 'https://www.googleapis.com/auth/youtube.readonly'
    has_write = any(s in existing_scopes for s in WRITE_SCOPES)

    if has_write:
        scopes = WRITE_SCOPES
    else:
        scopes = list(set(existing_scopes) | {READ_SCOPE}) if existing_scopes else [READ_SCOPE]

    creds = Credentials.from_authorized_user_file(str(token_path), scopes)

    # Only attempt refresh when the token is expired AND we have internet.
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding='utf-8')
        except Exception as refresh_err:
            # If the refresh fails (e.g. no network in sandbox, or token revoked)
            # carry on with the stale credentials — the API call itself will fail
            # with a clearer error if the token is truly unusable.
            print(f'[PlaylistManager] Token refresh warning: {refresh_err}')

    if not has_write:
        # Warn callers that mutating operations will likely fail.
        import warnings
        warnings.warn(
            'YouTube token was minted without write scopes '
            '(youtube / youtube.force-ssl). '
            'Playlist creation, rename, delete and reorder will return 403. '
            'Re-authorise via connect_youtube.py or start.bat to get full access.',
            stacklevel=2,
        )

    return build('youtube', 'v3', credentials=creds)


# ─────────────────────────────────────────────────────────────
#  PLAYLIST CRUD
# ─────────────────────────────────────────────────────────────

def list_playlists(channel_slug: str = 'vexryn_gta6') -> list:
    """
    List all playlists on the channel.
    Returns a list of dicts: {playlist_id, title, description, item_count, privacy}.
    """
    yt = _yt_service(channel_slug)
    playlists = []
    page_token = None

    while True:
        params = dict(part='snippet,contentDetails,status', mine=True, maxResults=50)
        if page_token:
            params['pageToken'] = page_token

        resp = yt.playlists().list(**params).execute()

        for pl in resp.get('items', []):
            playlists.append({
                'playlist_id':  pl['id'],
                'title':        pl['snippet']['title'],
                'description':  pl['snippet'].get('description', ''),
                'item_count':   pl['contentDetails']['itemCount'],
                'privacy':      pl['status']['privacyStatus'],
                'url':          f'https://www.youtube.com/playlist?list={pl["id"]}',
            })

        page_token = resp.get('nextPageToken')
        if not page_token:
            break

    return playlists


def create_playlist(
    title: str,
    description: str = '',
    privacy: str = 'public',
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Create a new YouTube playlist.
    privacy: 'public' | 'private' | 'unlisted'
    Returns the new playlist's metadata.
    """
    yt = _yt_service(channel_slug)

    resp = yt.playlists().insert(
        part='snippet,status',
        body={
            'snippet': {
                'title': title[:150],
                'description': description[:5000],
            },
            'status': {
                'privacyStatus': privacy,
            },
        },
    ).execute()

    return {
        'playlist_id': resp['id'],
        'title':       resp['snippet']['title'],
        'description': resp['snippet'].get('description', ''),
        'privacy':     resp['status']['privacyStatus'],
        'url':         f'https://www.youtube.com/playlist?list={resp["id"]}',
    }


def rename_playlist(
    playlist_id: str,
    new_title: str,
    new_description: str = None,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Rename (and optionally update the description of) a playlist.
    """
    yt = _yt_service(channel_slug)

    # Fetch current snippet to preserve fields
    current = yt.playlists().list(
        part='snippet,status', id=playlist_id
    ).execute()

    if not current.get('items'):
        raise RuntimeError(f'Playlist not found: {playlist_id}')

    snippet = current['items'][0]['snippet']
    snippet['title'] = new_title[:150]
    if new_description is not None:
        snippet['description'] = new_description[:5000]

    resp = yt.playlists().update(
        part='snippet',
        body={'id': playlist_id, 'snippet': snippet},
    ).execute()

    return {
        'playlist_id': resp['id'],
        'title':       resp['snippet']['title'],
        'description': resp['snippet'].get('description', ''),
    }


def delete_playlist(
    playlist_id: str,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Permanently delete a playlist (videos are NOT deleted).
    """
    yt = _yt_service(channel_slug)
    yt.playlists().delete(id=playlist_id).execute()
    return {'deleted': True, 'playlist_id': playlist_id}


def set_playlist_privacy(
    playlist_id: str,
    privacy: str,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Change privacy status: 'public' | 'private' | 'unlisted'.
    """
    if privacy not in ('public', 'private', 'unlisted'):
        raise ValueError("privacy must be 'public', 'private', or 'unlisted'")

    yt = _yt_service(channel_slug)

    # Need snippet for update
    current = yt.playlists().list(part='snippet,status', id=playlist_id).execute()
    if not current.get('items'):
        raise RuntimeError(f'Playlist not found: {playlist_id}')

    snippet = current['items'][0]['snippet']

    resp = yt.playlists().update(
        part='snippet,status',
        body={
            'id': playlist_id,
            'snippet': snippet,
            'status': {'privacyStatus': privacy},
        },
    ).execute()

    return {
        'playlist_id': resp['id'],
        'privacy':     resp['status']['privacyStatus'],
    }


# ─────────────────────────────────────────────────────────────
#  PLAYLIST ITEM MANAGEMENT
# ─────────────────────────────────────────────────────────────

def list_playlist_items(
    playlist_id: str,
    channel_slug: str = 'vexryn_gta6',
) -> list:
    """
    List all videos in a playlist.
    Returns [{position, video_id, title, url}, ...]
    """
    yt = _yt_service(channel_slug)
    items = []
    page_token = None

    while True:
        params = dict(
            part='snippet,contentDetails',
            playlistId=playlist_id,
            maxResults=50,
        )
        if page_token:
            params['pageToken'] = page_token

        resp = yt.playlistItems().list(**params).execute()

        for item in resp.get('items', []):
            sn = item['snippet']
            cd = item['contentDetails']
            items.append({
                'item_id':    item['id'],
                'position':   sn['position'],
                'video_id':   cd.get('videoId', sn.get('resourceId', {}).get('videoId', '')),
                'title':      sn['title'],
                'added_at':   sn.get('publishedAt', ''),
                'url':        f'https://youtube.com/watch?v={cd.get("videoId", "")}',
            })

        page_token = resp.get('nextPageToken')
        if not page_token:
            break

    return sorted(items, key=lambda x: x['position'])


def add_video_to_playlist(
    playlist_id: str,
    video_id: str,
    position: int = None,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Add a video to a playlist. Optionally specify a 0-based position.
    Returns the new playlist item metadata.
    """
    yt = _yt_service(channel_slug)

    body = {
        'snippet': {
            'playlistId': playlist_id,
            'resourceId': {
                'kind':    'youtube#video',
                'videoId': video_id,
            },
        },
    }

    if position is not None:
        body['snippet']['position'] = position

    resp = yt.playlistItems().insert(part='snippet', body=body).execute()

    return {
        'item_id':     resp['id'],
        'playlist_id': playlist_id,
        'video_id':    video_id,
        'position':    resp['snippet'].get('position'),
    }


def remove_video_from_playlist(
    item_id: str,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Remove a video from a playlist by its playlist item ID
    (use list_playlist_items to get item_id values).
    """
    yt = _yt_service(channel_slug)
    yt.playlistItems().delete(id=item_id).execute()
    return {'deleted': True, 'item_id': item_id}


def reorder_video_in_playlist(
    playlist_id: str,
    item_id: str,
    new_position: int,
    video_id: str,
    channel_slug: str = 'vexryn_gta6',
) -> dict:
    """
    Move a video to a new 0-based position within the playlist.
    Requires item_id (from list_playlist_items) and video_id.
    """
    yt = _yt_service(channel_slug)

    resp = yt.playlistItems().update(
        part='snippet',
        body={
            'id': item_id,
            'snippet': {
                'playlistId': playlist_id,
                'position':   new_position,
                'resourceId': {
                    'kind':    'youtube#video',
                    'videoId': video_id,
                },
            },
        },
    ).execute()

    return {
        'item_id':     item_id,
        'new_position': resp['snippet'].get('position'),
    }


def bulk_add_videos_to_playlist(
    playlist_id: str,
    video_ids: list,
    channel_slug: str = 'vexryn_gta6',
) -> list:
    """
    Add multiple videos to a playlist in order.
    Returns a list of results for each video.
    """
    results = []
    for vid in video_ids:
        try:
            r = add_video_to_playlist(playlist_id, vid, channel_slug=channel_slug)
            results.append({'video_id': vid, 'status': 'added', **r})
        except Exception as e:
            results.append({'video_id': vid, 'status': 'error', 'error': str(e)})
    return results
