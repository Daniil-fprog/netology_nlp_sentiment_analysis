"""FastAPI application and Telegram bot for voice sentiment analysis."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routers import analysis, telegram
from app.core.config import (
    TELEGRAM_BOT_TOKEN,
    TELEGRAM_MODE,
    TELEGRAM_WEBHOOK_SECRET,
    TELEGRAM_WEBHOOK_URL,
)
from app.services.sentiment_service import get_sentiment_predictor
from app.services.telegram_bot_service import TelegramBotService
from app.services.telegram_update_handler import TelegramUpdateHandler
from app.services.transcription_service import get_whisper_model
from app.services.translation_service import get_translator


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Load every ML model before accepting requests. The cached getters ensure that
    # text and audio processing reuse these instances for the process lifetime.
    predictor = get_sentiment_predictor()
    logger.info("Sentiment model loaded: %s", predictor.name)

    get_whisper_model()
    logger.info("Whisper model loaded")
    
    get_translator()
    logger.info("Translation model loaded")

    polling_task: asyncio.Task | None = None
    bot: TelegramBotService | None = None

    if TELEGRAM_BOT_TOKEN:
        bot = TelegramBotService(TELEGRAM_BOT_TOKEN)
        handler = TelegramUpdateHandler(bot)
        application.state.telegram_bot = bot
        application.state.telegram_handler = handler

        if TELEGRAM_MODE == "polling":
            await bot.delete_webhook()
            polling_task = asyncio.create_task(handler.run_polling())

        elif TELEGRAM_MODE == "webhook":
            if not TELEGRAM_WEBHOOK_URL:
                raise RuntimeError("Для webhook задайте TELEGRAM_WEBHOOK_URL")

            webhook_url = f"{TELEGRAM_WEBHOOK_URL}/api/telegram/webhook"
            
            await bot.set_webhook(webhook_url, TELEGRAM_WEBHOOK_SECRET)
            logger.info("Telegram webhook configured: %s", webhook_url)

        else:
            raise RuntimeError("TELEGRAM_MODE должен быть polling или webhook")

    try:
        yield
    finally:
        if polling_task is not None:
            polling_task.cancel()

            try:
                await polling_task
            except asyncio.CancelledError:
                pass

        if bot is not None:
            await bot.close()


app = FastAPI(
    title="Voice Sentiment API",
    description="Расшифровка голосовых сообщений и бинарный анализ тональности.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok"}


app.include_router(telegram.router)
app.include_router(analysis.router)
