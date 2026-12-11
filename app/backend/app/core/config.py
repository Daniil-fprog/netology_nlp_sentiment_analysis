"""Application settings read from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR.parent / ".env"

# Shell variables take precedence over values from app/.env.
load_dotenv(ENV_FILE, override=False)

# ML MODEL
SENTIMENT_ARTIFACT_DIR = Path(
    os.getenv(
        "SENTIMENT_ARTIFACT_DIR",
        str(BASE_DIR / "model_artifacts"),
    )
)

# WHISPER
WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "").strip() or None

TRANSLATION_MODEL_NAME = os.getenv(
    "TRANSLATION_MODEL_NAME", "Helsinki-NLP/opus-mt-ru-en"
)

# DIRECT AUDIO UPLOAD
ANALYSIS_MAX_AUDIO_SIZE_MB = min(
    max(int(os.getenv("ANALYSIS_MAX_AUDIO_SIZE_MB", "20")), 1),
    100,
)

# TELEGRAM
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_MODE = os.getenv("TELEGRAM_MODE", "polling").strip().lower()
TELEGRAM_WEBHOOK_URL = os.getenv("TELEGRAM_WEBHOOK_URL", "").strip().rstrip("/")
TELEGRAM_WEBHOOK_SECRET = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
TELEGRAM_API_BASE_URL = (
    os.getenv("TELEGRAM_API_BASE_URL", "https://api.telegram.org").strip().rstrip("/")
)
TELEGRAM_POLL_TIMEOUT = int(os.getenv("TELEGRAM_POLL_TIMEOUT", "30"))

# Telegram Bot API getFile currently allows downloads up to 20 MB.
TELEGRAM_MAX_AUDIO_SIZE_MB = min(
    int(os.getenv("TELEGRAM_MAX_AUDIO_SIZE_MB", "20")),
    20,
)

