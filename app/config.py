import os
from pathlib import Path
from dotenv import load_dotenv
BASE=Path(__file__).resolve().parent.parent
load_dotenv(BASE/'.env')
DATA=BASE/'data'
INBOX=DATA/'inbox'
PROCESSING=DATA/'processing'
OUTPUT=DATA/'output'
FAILED=DATA/'failed'
DOWNLOADS=DATA/'downloads'
BACKGROUNDS=DATA/'backgrounds'
AUDIO=DATA/'audio'
SIGNALS=DATA/'signals'
LOGOS=DATA/'logos'
for p in [INBOX, PROCESSING, OUTPUT, FAILED, DOWNLOADS, BACKGROUNDS, AUDIO, SIGNALS, LOGOS]:
    p.mkdir(parents=True, exist_ok=True)
DB_PATH=DATA/'clipforge.sqlite3'
HOST=os.getenv('HOST','127.0.0.1'); PORT=int(os.getenv('PORT','8000'))
FFMPEG_BIN=os.getenv('FFMPEG_BIN','ffmpeg')
OLLAMA_URL=os.getenv('OLLAMA_URL','http://127.0.0.1:11434/api/generate')
OLLAMA_MODEL=os.getenv('OLLAMA_MODEL','llama3.2:3b')
PRIMARY_AI_MODEL=os.getenv('PRIMARY_AI_MODEL','llama3.2:3b')
FALLBACK_AI_MODEL=os.getenv('FALLBACK_AI_MODEL','llama3.2:3b')
GEMINI_API_KEY=os.getenv('GEMINI_API_KEY','')
DEFAULT_TTS_VOICE=os.getenv('DEFAULT_TTS_VOICE','en-US-ChristopherNeural')
WHISPER_MODEL=os.getenv('WHISPER_MODEL','base'); WHISPER_DEVICE=os.getenv('WHISPER_DEVICE','cpu'); WHISPER_COMPUTE_TYPE=os.getenv('WHISPER_COMPUTE_TYPE','int8')
# Clip count and quality safeguards.
MAX_CLIPS_PER_SOURCE=int(os.getenv('MAX_CLIPS_PER_SOURCE','10'))
MIN_CLIP_QUALITY_SCORE=float(os.getenv('MIN_CLIP_QUALITY_SCORE','62.0'))
MIN_CLIP_SECONDS=int(os.getenv('MIN_CLIP_SECONDS','15')); MAX_CLIP_SECONDS=int(os.getenv('MAX_CLIP_SECONDS','180'))
TIMEZONE=os.getenv('TIMEZONE','Asia/Kolkata')
DAILY_SLOTS=[x.strip() for x in os.getenv('DAILY_SLOTS','08:00,14:00,20:00').split(',')]
LONG_DAILY_SLOTS=[x.strip() for x in os.getenv('LONG_DAILY_SLOTS','18:00').split(',')]
SCHEDULER_INTERVAL_SECONDS=int(os.getenv('SCHEDULER_INTERVAL_SECONDS','15'))
PUBLISH_MAX_ATTEMPTS=int(os.getenv('PUBLISH_MAX_ATTEMPTS','5'))
PUBLISH_RETRY_DELAY_SECONDS=int(os.getenv('PUBLISH_RETRY_DELAY_SECONDS','300'))
META_ACCESS_TOKEN=os.getenv('META_ACCESS_TOKEN','')
INSTAGRAM_BUSINESS_ACCOUNT_ID=os.getenv('INSTAGRAM_BUSINESS_ACCOUNT_ID','')
META_PAGE_ID=os.getenv('META_PAGE_ID','')
CLIPFORGE_S3_BUCKET=os.getenv('CLIPFORGE_S3_BUCKET','clipforge-temp-343218199395')
AWS_REGION=os.getenv('AWS_REGION','us-east-1')
