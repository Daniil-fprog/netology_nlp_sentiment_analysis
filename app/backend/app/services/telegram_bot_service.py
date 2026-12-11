"""Telegram Bot API adapter for voice sentiment analysis."""

import asyncio
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx
from starlette.concurrency import run_in_threadpool

from app.core.config import (
    TELEGRAM_API_BASE_URL,
    TELEGRAM_MAX_AUDIO_SIZE_MB,
    TELEGRAM_POLL_TIMEOUT,
)
from app.services.audio_analysis_service import AudioAnalysisResult, analyze_audio
from app.services.text_analysis_service import TextAnalysisResult, analyze_text


logger = logging.getLogger(__name__)


class TelegramAPIError(RuntimeError):
    pass


class TelegramBotService:
    def __init__(self, token: str):
        if not token:
            raise ValueError("TELEGRAM_BOT_TOKEN не задан")
        self.token = token
        self.api_url = f"{TELEGRAM_API_BASE_URL}/bot{token}"
        self.file_url = f"{TELEGRAM_API_BASE_URL}/file/bot{token}"
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(45.0))

    async def close(self) -> None:
        await self.http.aclose()

    async def call(
        self,
        method: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        try:
            response = await self.http.post(
                f"{self.api_url}/{method}",
                json=payload or {},
                timeout=timeout,
            )
        except httpx.RequestError:
            # Do not include the request URL here: it contains the bot token.
            raise TelegramAPIError(
                f"Сетевая ошибка при запросе Telegram {method}"
            ) from None

        try:
            body = response.json()
        except ValueError:
            body = {}

        if not response.is_success or not body.get("ok"):
            description = body.get("description", f"HTTP {response.status_code}")
            raise TelegramAPIError(
                f"Telegram отклонил {method}: {description}"
            )
        return body.get("result")

    async def send_message(
        self, chat_id: int, text: str, *, reply_to_message_id: int | None = None
    ) -> None:
        payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_parameters"] = {"message_id": reply_to_message_id}
        await self.call("sendMessage", payload)

    async def send_chat_action(self, chat_id: int, action: str = "typing") -> None:
        await self.call("sendChatAction", {"chat_id": chat_id, "action": action})

    async def get_file_path(self, file_id: str) -> str:
        result = await self.call("getFile", {"file_id": file_id})
        file_path = result.get("file_path") if isinstance(result, dict) else None
        if not file_path:
            raise TelegramAPIError("Telegram не вернул file_path для голосового сообщения")
        return file_path

    async def download_file(self, file_path: str, destination: Path) -> int:
        max_bytes = TELEGRAM_MAX_AUDIO_SIZE_MB * 1024 * 1024
        downloaded = 0
        try:
            async with self.http.stream("GET", f"{self.file_url}/{file_path}") as response:
                response.raise_for_status()
                with destination.open("wb") as output:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        downloaded += len(chunk)
                        if downloaded > max_bytes:
                            raise ValueError(
                                f"Голосовое сообщение больше {TELEGRAM_MAX_AUDIO_SIZE_MB} МБ"
                            )
                        output.write(chunk)
        except httpx.HTTPError:
            # The download URL also contains the bot token.
            raise TelegramAPIError(
                "Не удалось скачать голосовое сообщение из Telegram"
            ) from None
        if downloaded == 0:
            raise ValueError("Telegram вернул пустой аудиофайл")
        return downloaded

    async def set_webhook(self, url: str, secret: str) -> None:
        payload: dict[str, Any] = {
            "url": url,
            "allowed_updates": ["message"],
        }
        if secret:
            payload["secret_token"] = secret
        await self.call("setWebhook", payload)

    async def delete_webhook(self) -> None:
        await self.call("deleteWebhook", {"drop_pending_updates": False})

    async def get_updates(self, offset: int | None) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "timeout": TELEGRAM_POLL_TIMEOUT,
            "allowed_updates": ["message"],
        }
        if offset is not None:
            payload["offset"] = offset
        result = await self.call(
            "getUpdates", payload, timeout=TELEGRAM_POLL_TIMEOUT + 10
        )
        return result if isinstance(result, list) else []


def format_sentiment_response(result: AudioAnalysisResult) -> str:
    explanations = {
        "positive": "Позитивная — в сообщении преобладает положительная тональность.",
        "negative": "Негативная — в сообщении преобладает отрицательная тональность.",
    }
    transcript = result.transcript.strip()
    if len(transcript) > 3000:
        transcript = transcript[:2997] + "..."
    return (
        f"Расшифровка:\n{transcript}\n\n"
        f"Тональность: {explanations[result.sentiment_label]}\n"
        f"Уверенность модели: {result.model_confidence:.2f}%"
    )


def format_text_sentiment_response(result: TextAnalysisResult) -> str:
    explanations = {
        "positive": "Позитивная — в тексте преобладает положительная тональность.",
        "negative": "Негативная — в тексте преобладает отрицательная тональность.",
    }
    return (
        f"Тональность: {explanations[result.sentiment_label]}\n"
        f"Уверенность модели: {result.model_confidence:.2f}%"
    )


async def send_processing_error(
    bot: TelegramBotService,
    chat_id: int,
    message_id: int | None,
    error: Exception,
) -> None:
    logger.exception("Telegram message processing failed")
    try:
        await bot.send_message(
            chat_id,
            f"Не удалось обработать сообщение: {error}",
            reply_to_message_id=message_id,
        )
    except TelegramAPIError:
        logger.exception("Could not send Telegram error response")


async def process_telegram_update(
    update: dict[str, Any], bot: TelegramBotService
) -> None:
    message = update.get("message")
    if not isinstance(message, dict):
        return
    chat_id = message.get("chat", {}).get("id")
    message_id = message.get("message_id")
    if not isinstance(chat_id, int):
        return

    text = str(message.get("text") or "").strip()
    if text.startswith(("/start", "/help")):
        await bot.send_message(
            chat_id,
            "Отправьте текст, голосовое сообщение или аудиофайл. "
            "Я определю тональность: позитивную или негативную.",
            reply_to_message_id=message_id,
        )
        return

    if text:
        try:
            result = await run_in_threadpool(analyze_text, text)
            await bot.send_message(
                chat_id,
                format_text_sentiment_response(result),
                reply_to_message_id=message_id,
            )
        except (ValueError, RuntimeError, TelegramAPIError) as exc:
            await send_processing_error(bot, chat_id, message_id, exc)
        return

    media = message.get("voice") or message.get("audio")
    if not isinstance(media, dict) or not media.get("file_id"):
        await bot.send_message(
            chat_id,
            "Пожалуйста, отправьте текст, голосовое сообщение или аудиофайл.",
            reply_to_message_id=message_id,
        )
        return

    max_bytes = TELEGRAM_MAX_AUDIO_SIZE_MB * 1024 * 1024
    file_size = media.get("file_size")
    if isinstance(file_size, int) and file_size > max_bytes:
        await bot.send_message(
            chat_id,
            f"Файл слишком большой. Максимум — {TELEGRAM_MAX_AUDIO_SIZE_MB} МБ.",
            reply_to_message_id=message_id,
        )
        return

    suffix = ".ogg" if message.get("voice") else ".mp3"
    temp_path: Path | None = None
    try:
        await bot.send_chat_action(chat_id, "typing")
        file_path = await bot.get_file_path(str(media["file_id"]))
        telegram_suffix = Path(file_path).suffix.lower()
        if telegram_suffix in {".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a"}:
            suffix = telegram_suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = Path(temp_file.name)
        await bot.download_file(file_path, temp_path)
        result = await run_in_threadpool(analyze_audio, temp_path)
        await bot.send_message(
            chat_id,
            format_sentiment_response(result),
            reply_to_message_id=message_id,
        )
    except (ValueError, RuntimeError, TelegramAPIError) as exc:
        await send_processing_error(bot, chat_id, message_id, exc)
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


async def run_polling(bot: TelegramBotService) -> None:
    offset: int | None = None
    logger.info("Telegram bot started in long-polling mode")
    while True:
        try:
            updates = await bot.get_updates(offset)
            for update in updates:
                update_id = update.get("update_id")
                if isinstance(update_id, int):
                    offset = update_id + 1
                await process_telegram_update(update, bot)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Telegram polling iteration failed")
            await asyncio.sleep(3)
