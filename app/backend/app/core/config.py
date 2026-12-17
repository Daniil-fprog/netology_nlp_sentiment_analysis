"""Application settings read from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = BASE_DIR.parent / ".env"

# Shell variables take precedence over values from app/.env.
load_dotenv(ENV_FILE, override=False)


def setting(name: str, default: str) -> str:
    """Prefer project settings, including explicit empty values, over legacy names."""
    return os.getenv(f"NLP_SA_{name}", os.getenv(name, default))


# ML MODEL
SENTIMENT_ARTIFACT_DIR = Path(
    setting(
        "SENTIMENT_ARTIFACT_DIR",
        str(BASE_DIR / "model_artifacts"),
    )
)

# WHISPER
WHISPER_MODEL_SIZE = setting("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = setting("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = setting("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_LANGUAGE = setting("WHISPER_LANGUAGE", "").strip() or None

TRANSLATION_MODEL_NAME = setting(
    "TRANSLATION_MODEL_NAME", "Helsinki-NLP/opus-mt-ru-en"
)

# DIRECT AUDIO UPLOAD
ANALYSIS_MAX_AUDIO_SIZE_MB = min(
    max(int(setting("ANALYSIS_MAX_AUDIO_SIZE_MB", "20")), 1),
    100,
)

# TELEGRAM
TELEGRAM_BOT_TOKEN = setting("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_MODE = setting("TELEGRAM_MODE", "polling").strip().lower()
TELEGRAM_WEBHOOK_URL = setting("TELEGRAM_WEBHOOK_URL", "").strip().rstrip("/")
TELEGRAM_WEBHOOK_SECRET = setting("TELEGRAM_WEBHOOK_SECRET", "").strip()
TELEGRAM_API_BASE_URL = (
    setting("TELEGRAM_API_BASE_URL", "https://api.telegram.org").strip().rstrip("/")
)
TELEGRAM_POLL_TIMEOUT = int(setting("TELEGRAM_POLL_TIMEOUT", "30"))

# Telegram Bot API getFile currently allows downloads up to 20 MB.
TELEGRAM_MAX_AUDIO_SIZE_MB = min(
    int(setting("TELEGRAM_MAX_AUDIO_SIZE_MB", "20")),
    20,
)

