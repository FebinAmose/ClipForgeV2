
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from dotenv import load_dotenv
load_dotenv(root / '.env')

from app.providers import youtube_upload
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google.auth.exceptions import RefreshError
token = root / os.getenv(
    'YOUTUBE_TOKEN_FILE',
    'data/youtube_token.json'
)

secret = root / os.getenv(
    'YOUTUBE_CLIENT_SECRET_FILE',
    'client_secret.json'
)

print("Checking YouTube OAuth configuration...")

assert secret.is_file(), "Client secret file missing"

print("Client secret: FOUND")

if token.exists():
    print("Existing token: FOUND")
else:
    print("Existing token: NOT FOUND")

print("Starting authentication test...")

from google_auth_oauthlib.flow import InstalledAppFlow

flow = InstalledAppFlow.from_client_secrets_file(
    str(secret),
    ['https://www.googleapis.com/auth/youtube.upload']
)

creds = flow.run_local_server(
    port=0,
    access_type='offline',
    prompt='consent'
)

if not creds.valid:
    raise RuntimeError("Authentication failed")

if not creds.refresh_token:
    raise RuntimeError("No refresh token received")

token.parent.mkdir(parents=True, exist_ok=True)
token.write_text(creds.to_json(), encoding='utf-8')

print("GOOGLE OAUTH SUCCESS")
print("Refresh token saved successfully.")
