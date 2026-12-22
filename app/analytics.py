"""
analytics.py — Vexryn GTA6 Cross-Platform Analytics
Fetches views, likes, reach, and engagement from YouTube, Instagram, and Facebook.
"""

import os
import time
from pathlib import Path
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / '.env')


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def _yt_service(channel_slug: str = 'vexryn_gta6'):
    """Return an authenticated YouTube Data API v3 service object."""
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    from .providers import resolve_youtube_paths
    secret, token_path = resolve_youtube_paths(channel_slug)

    if not token_path.is_file():
        raise RuntimeError(f'YouTube token not found: {token_path}')

    import json as _json
    raw = _json.loads(token_path.read_text(encoding='utf-8'))
    existing_scopes = raw.get('scopes') or raw.get('scope', '').split()
    scopes = list(existing_scopes) if existing_scopes else [
        'https://www.googleapis.com/auth/youtube.readonly',
        'https://www.googleapis.com/auth/yt-analytics.readonly',
    ]

    creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as e:
            print(f'[Analytics] YT token refresh failed (continuing with stale token): {e}')

    return build('youtube', 'v3', credentials=creds)


def _yt_analytics_service(channel_slug: str = 'vexryn_gta6'):
    """Return an authenticated YouTube Analytics API service."""
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    from .providers import resolve_youtube_paths
    _, token_path = resolve_youtube_paths(channel_slug)

    if not token_path.is_file():
        raise RuntimeError(f'YouTube token not found: {token_path}')

    import json as _json
    raw = _json.loads(token_path.read_text(encoding='utf-8'))
    existing_scopes = raw.get('scopes') or raw.get('scope', '').split()
    scopes = list(existing_scopes) if existing_scopes else [
        'https://www.googleapis.com/auth/youtube.readonly',
        'https://www.googleapis.com/auth/yt-analytics.readonly',
    ]

    creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as e:
            print(f'[Analytics] YT Analytics token refresh failed (continuing): {e}')

    return build('youtubeAnalytics', 'v2', credentials=creds)


def _meta_token() -> str:
    """Return Meta System User access token from env."""
    token = (os.getenv('System_Access_Token') or
             os.getenv('VEXRYN_META_PAGE_ACCESS_TOKEN') or '').strip()
    if not token:
        raise RuntimeError('Meta access token not found in environment.')
    return token


def _vexryn_ig_id() -> str:
    return (os.getenv('VEXRYN_INSTAGRAM_BUSINESS_ACCOUNT_ID') or
            os.getenv('INSTAGRAM_BUSINESS_ACCOUNT_ID') or '').strip()


def _vexryn_page_id() -> str:
    return (os.getenv('VEXRYN_META_PAGE_ID') or
            os.getenv('META_PAGE_ID') or '').strip()


# ─────────────────────────────────────────────────────────────
#  YOUTUBE ANALYTICS
# ─────────────────────────────────────────────────────────────

def youtube_channel_stats(days: int = 28) -> dict:
    """
    Return aggregate channel stats for the past `days` days.
    Uses YouTube Data API v3 for channel totals and
    YouTube Analytics API for time-series metrics.
    """
    result = {
        'platform': 'youtube',
        'days': days,
        'subscribers': None,
        'total_views': None,
        'total_videos': None,
        'period_views': None,
        'period_watch_time_minutes': None,
        'period_avg_view_duration_seconds': None,
        'period_likes': None,
        'period_comments': None,
        'period_shares': None,
        'error': None,
    }

    try:
        yt = _yt_service()

        # Channel totals
        ch = yt.channels().list(part='statistics', mine=True).execute()
        if ch.get('items'):
            stats = ch['items'][0]['statistics']
            result['subscribers']   = int(stats.get('subscriberCount', 0))
            result['total_views']   = int(stats.get('viewCount', 0))
            result['total_videos']  = int(stats.get('videoCount', 0))

        # Analytics time-series
        try:
            ya = _yt_analytics_service()
            end   = datetime.now(timezone.utc).date()
            start = end - timedelta(days=days)
            resp = ya.reports().query(
                ids='channel==MINE',
                startDate=str(start),
                endDate=str(end),
                metrics='views,estimatedMinutesWatched,averageViewDuration,likes,comments,shares',
            ).execute()

            rows = resp.get('rows', [])
            if rows:
                totals = [sum(r[i] for r in rows) for i in range(len(rows[0]))]
                result['period_views']                    = int(totals[0])
                result['period_watch_time_minutes']       = int(totals[1])
                result['period_avg_view_duration_seconds']= round(totals[2] / len(rows), 1) if rows else 0
                result['period_likes']                    = int(totals[3])
                result['period_comments']                 = int(totals[4])
                result['period_shares']                   = int(totals[5])
        except Exception as ya_err:
            result['analytics_note'] = f'Analytics API unavailable: {ya_err}'

    except Exception as e:
        result['error'] = str(e)

    return result


def youtube_recent_videos(limit: int = 10) -> list:
    """
    Return stats for the most recent `limit` Shorts/videos.
    """
    videos = []
    try:
        yt = _yt_service()

        # Get uploads playlist ID
        ch = yt.channels().list(part='contentDetails', mine=True).execute()
        if not ch.get('items'):
            return []

        uploads_id = ch['items'][0]['contentDetails']['relatedPlaylists']['uploads']

        # Fetch recent items
        pl = yt.playlistItems().list(
            part='contentDetails',
            playlistId=uploads_id,
            maxResults=limit,
        ).execute()

        video_ids = [i['contentDetails']['videoId'] for i in pl.get('items', [])]

        if not video_ids:
            return []

        # Batch fetch stats
        vr = yt.videos().list(
            part='snippet,statistics,contentDetails',
            id=','.join(video_ids),
        ).execute()

        for v in vr.get('items', []):
            s = v.get('statistics', {})
            sn = v.get('snippet', {})
            cd = v.get('contentDetails', {})
            videos.append({
                'video_id':     v['id'],
                'title':        sn.get('title', ''),
                'published_at': sn.get('publishedAt', ''),
                'duration':     cd.get('duration', ''),
                'views':        int(s.get('viewCount',    0)),
                'likes':        int(s.get('likeCount',    0)),
                'comments':     int(s.get('commentCount', 0)),
                'url':          f'https://youtube.com/watch?v={v["id"]}',
            })

    except Exception as e:
        videos.append({'error': str(e)})

    return videos


# ─────────────────────────────────────────────────────────────
#  INSTAGRAM ANALYTICS
# ─────────────────────────────────────────────────────────────

def instagram_account_stats(days: int = 28) -> dict:
    """
    Return IG Business account stats using the Instagram Graph API.
    """
    result = {
        'platform': 'instagram',
        'days': days,
        'followers': None,
        'reach': None,
        'impressions': None,
        'profile_views': None,
        'accounts_engaged': None,
        'error': None,
    }

    try:
        token   = _meta_token()
        ig_id   = _vexryn_ig_id()

        if not ig_id:
            raise RuntimeError('VEXRYN_INSTAGRAM_BUSINESS_ACCOUNT_ID not set')

        base = f'https://graph.facebook.com/v20.0/{ig_id}'

        # Follower count
        bio = requests.get(base, params={
            'fields': 'followers_count,media_count',
            'access_token': token,
        }, timeout=20).json()

        result['followers']    = bio.get('followers_count')
        result['media_count']  = bio.get('media_count')

        # Insights — period=day for last N days
        metrics = 'reach,impressions,profile_views,accounts_engaged'
        since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
        until = int(datetime.now(timezone.utc).timestamp())

        ins = requests.get(f'{base}/insights', params={
            'metric': metrics,
            'period': 'day',
            'since': since,
            'until': until,
            'access_token': token,
        }, timeout=20).json()

        agg = {}
        for m in ins.get('data', []):
            key    = m['name']
            values = m.get('values', [])
            agg[key] = sum(v.get('value', 0) for v in values)

        result['reach']             = agg.get('reach')
        result['impressions']       = agg.get('impressions')
        result['profile_views']     = agg.get('profile_views')
        result['accounts_engaged']  = agg.get('accounts_engaged')

    except Exception as e:
        result['error'] = str(e)

    return result


def instagram_recent_media(limit: int = 10) -> list:
    """
    Return stats for recent IG posts/Reels.
    """
    media_list = []
    try:
        token = _meta_token()
        ig_id = _vexryn_ig_id()

        if not ig_id:
            raise RuntimeError('VEXRYN_INSTAGRAM_BUSINESS_ACCOUNT_ID not set')

        resp = requests.get(
            f'https://graph.facebook.com/v20.0/{ig_id}/media',
            params={
                'fields': 'id,caption,media_type,timestamp,like_count,comments_count,reach,plays',
                'limit': limit,
                'access_token': token,
            },
            timeout=30,
        ).json()

        for item in resp.get('data', []):
            media_list.append({
                'media_id':      item.get('id'),
                'type':          item.get('media_type'),
                'caption':       (item.get('caption') or '')[:100],
                'timestamp':     item.get('timestamp'),
                'likes':         item.get('like_count', 0),
                'comments':      item.get('comments_count', 0),
                'reach':         item.get('reach', 0),
                'plays':         item.get('plays', 0),
                'url':           f'https://www.instagram.com/p/{item.get("id")}/',
            })

    except Exception as e:
        media_list.append({'error': str(e)})

    return media_list


# ─────────────────────────────────────────────────────────────
#  FACEBOOK ANALYTICS
# ─────────────────────────────────────────────────────────────

def facebook_page_stats(days: int = 28) -> dict:
    """
    Return Facebook Page insights for the past `days` days.
    """
    result = {
        'platform': 'facebook',
        'days': days,
        'page_fans': None,
        'page_views': None,
        'post_impressions': None,
        'post_reach': None,
        'post_engagements': None,
        'video_views': None,
        'error': None,
    }

    try:
        token   = _meta_token()
        page_id = _vexryn_page_id()

        if not page_id:
            raise RuntimeError('VEXRYN_META_PAGE_ID not set')

        # Derive page token from system token
        page_token = token
        try:
            accts = requests.get(
                'https://graph.facebook.com/v20.0/me/accounts',
                params={'fields': 'id,access_token', 'access_token': token},
                timeout=20,
            ).json()
            for p in accts.get('data', []):
                if str(p.get('id')) == str(page_id) and p.get('access_token'):
                    page_token = p['access_token']
                    break
        except Exception:
            pass

        base = f'https://graph.facebook.com/v20.0/{page_id}'

        # Page fan count
        bio = requests.get(base, params={
            'fields': 'fan_count,followers_count,name',
            'access_token': page_token,
        }, timeout=20).json()

        result['page_name']      = bio.get('name')
        result['page_fans']      = bio.get('fan_count')
        result['page_followers'] = bio.get('followers_count')

        # Page insights
        metrics = [
            'page_views_total',
            'page_post_engagements',
            'page_impressions',
            'page_reach',
            'page_video_views',
        ]
        since = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
        until = int(datetime.now(timezone.utc).timestamp())

        ins = requests.get(f'{base}/insights', params={
            'metric': ','.join(metrics),
            'period': 'day',
            'since': since,
            'until': until,
            'access_token': page_token,
        }, timeout=30).json()

        agg = {}
        for m in ins.get('data', []):
            key    = m['name']
            values = m.get('values', [])
            agg[key] = sum(v.get('value', 0) for v in values)

        result['page_views']        = agg.get('page_views_total')
        result['post_engagements']  = agg.get('page_post_engagements')
        result['post_impressions']  = agg.get('page_impressions')
        result['post_reach']        = agg.get('page_reach')
        result['video_views']       = agg.get('page_video_views')

    except Exception as e:
        result['error'] = str(e)

    return result


def facebook_recent_posts(limit: int = 10) -> list:
    """
    Return stats for recent Facebook page posts/videos.
    """
    posts = []
    try:
        token   = _meta_token()
        page_id = _vexryn_page_id()

        if not page_id:
            raise RuntimeError('VEXRYN_META_PAGE_ID not set')

        # Derive page token
        page_token = token
        try:
            accts = requests.get(
                'https://graph.facebook.com/v20.0/me/accounts',
                params={'fields': 'id,access_token', 'access_token': token},
                timeout=20,
            ).json()
            for p in accts.get('data', []):
                if str(p.get('id')) == str(page_id) and p.get('access_token'):
                    page_token = p['access_token']
                    break
        except Exception:
            pass

        resp = requests.get(
            f'https://graph.facebook.com/v20.0/{page_id}/posts',
            params={
                'fields': 'id,message,created_time,shares,likes.summary(true),comments.summary(true)',
                'limit': limit,
                'access_token': page_token,
            },
            timeout=30,
        ).json()

        for item in resp.get('data', []):
            posts.append({
                'post_id':      item.get('id'),
                'message':      (item.get('message') or '')[:100],
                'created_time': item.get('created_time'),
                'likes':        item.get('likes', {}).get('summary', {}).get('total_count', 0),
                'comments':     item.get('comments', {}).get('summary', {}).get('total_count', 0),
                'shares':       item.get('shares', {}).get('count', 0),
                'url':          f'https://www.facebook.com/{item.get("id").replace("_", "/posts/")}',
            })

    except Exception as e:
        posts.append({'error': str(e)})

    return posts


# ─────────────────────────────────────────────────────────────
#  COMBINED DASHBOARD
# ─────────────────────────────────────────────────────────────

def full_analytics_summary(days: int = 28) -> dict:
    """
    Returns aggregated analytics from all three platforms.
    """
    return {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'days': days,
        'youtube': {
            'channel': youtube_channel_stats(days),
            'recent_videos': youtube_recent_videos(10),
        },
        'instagram': {
            'account': instagram_account_stats(days),
            'recent_media': instagram_recent_media(10),
        },
        'facebook': {
            'page': facebook_page_stats(days),
            'recent_posts': facebook_recent_posts(10),
        },
    }
