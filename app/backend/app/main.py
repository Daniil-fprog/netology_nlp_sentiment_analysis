"""FastAPI application and Telegram bot for voice sentiment analysis."""

import asyncio
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from app.api.routers import analysis, telegram
from app.core import monitoring as log
from app.core.config import (
    WHISPER_MODEL_SIZE,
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


@asynccontextmanager
async def lifespan(application: FastAPI):
    polling_task = None
    status_task = None
    bot = None
    log.event("INFO", "Запуск сервиса")
    try:
        for name, load in (
            ("Загрузка классификатора", get_sentiment_predictor),
            (f"Загрузка Whisper {WHISPER_MODEL_SIZE}", get_whisper_model),
            ("Загрузка переводчика RU → EN", get_translator),
        ):
            async with log.watch(log.Job(total=0, phase=name)):
                with log.stage(name):
                    model = await run_in_threadpool(load)
                    if load is get_sentiment_predictor:
                        log.event("INFO", f"Модель: {model.name}")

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
                    raise RuntimeError("Для webhook задайте NLP_SA_TELEGRAM_WEBHOOK_URL")
                webhook_url = f"{TELEGRAM_WEBHOOK_URL}/api/telegram/webhook"
                await bot.set_webhook(webhook_url, TELEGRAM_WEBHOOK_SECRET)
            else:
                raise RuntimeError("NLP_SA_TELEGRAM_MODE должен быть polling или webhook")
            log.event("SUCCESS", f"Telegram подключён · {TELEGRAM_MODE}")
        else:
            log.event("WARNING", "Telegram отключён · токен не задан")

        if log.SERVICE_INTERVAL:
            status_task = asyncio.create_task(log.service_status())
        log.event("SUCCESS", "Сервис готов к работе")
        yield
    except Exception as exc:
        log.event("CRITICAL", f"Ошибка сервиса · {type(exc).__name__}")
        raise
    finally:
        for task in (status_task, polling_task):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        if bot is not None:
            await bot.close()
        log.event("INFO", "Сервис остановлен")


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
