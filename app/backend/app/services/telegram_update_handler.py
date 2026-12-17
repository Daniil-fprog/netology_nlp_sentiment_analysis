"""Telegram update orchestration for text and audio sentiment analysis."""

import asyncio
import tempfile
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool

from app.core import monitoring as log
from app.core.config import TELEGRAM_MAX_AUDIO_SIZE_MB
from app.services.audio_analysis_service import AudioAnalysisResult, analyze_audio
from app.services.telegram_bot_service import TelegramAPIError, TelegramBotService
from app.services.text_analysis_service import TextAnalysisResult, analyze_text
from app.utils import remove_file_if_exists


class TelegramUpdateHandler:
    SUPPORTED_AUDIO_SUFFIXES = {".ogg", ".oga", ".opus", ".mp3", ".wav", ".m4a"}

    def __init__(self, bot: TelegramBotService):
        self.bot = bot

    async def process_update(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return

        chat_id = message.get("chat", {}).get("id")
        message_id = message.get("message_id")
        if not isinstance(chat_id, int):
            return

        text = str(message.get("text") or "").strip()
        if text.startswith(("/start", "/help")):
            await self._send_start_message(chat_id, message_id)
            return

        media = message.get("voice") or message.get("audio")
        if not text and (not isinstance(media, dict) or not media.get("file_id")):
            await self.bot.send_message(
                chat_id,
                "Пожалуйста, отправьте текст, голосовое сообщение или аудиофайл.",
                reply_to_message_id=message_id,
            )
            return

        if text:
            description = f"Текст · {len(text)} символов"
            if log.MESSAGE_TEXT:
                description += " · " + log.safe(text)
        else:
            description = "Голосовое" if message.get("voice") else "Аудио"
            description += (
                f" · {log.safe(media.get('duration', '?'))} с"
                f" · {log.safe(media.get('file_size', '?'))} байт"
            )

        async with log.task(
            "Telegram · " + description + log.sender(message), 3 if text else 5
        ) as job:
            try:
                if text:
                    result = await run_in_threadpool(analyze_text, text)
                    response = self._format_text_response(result)
                else:
                    file_size = media.get("file_size")
                    if (
                        isinstance(file_size, int)
                        and file_size > TELEGRAM_MAX_AUDIO_SIZE_MB * 1024**2
                    ):
                        job.failure = "Превышен лимит размера"
                        await self.bot.send_message(
                            chat_id,
                            f"Файл слишком большой. Максимум — {TELEGRAM_MAX_AUDIO_SIZE_MB} МБ.",
                            reply_to_message_id=message_id,
                        )
                        return
                    result = await self._process_audio(chat_id, message, media)
                    response = self._format_audio_response(result)

                log.classified(result)
                with log.stage("Отправка ответа в Telegram"):
                    await self.bot.send_message(
                        chat_id, response, reply_to_message_id=message_id
                    )
            except (ValueError, RuntimeError, TelegramAPIError) as exc:
                job.failure = type(exc).__name__
                await self._send_processing_error(chat_id, message_id, exc)

    async def run_polling(self) -> None:
        offset: int | None = None
        log.event("INFO", "Telegram · long polling запущен")

        while True:
            try:
                updates = await self.bot.get_updates(offset)

                for update in updates:
                    update_id = update.get("update_id")

                    if isinstance(update_id, int):
                        offset = update_id + 1

                    await self.process_update(update)

            except asyncio.CancelledError:
                raise

            except Exception as exc:
                log.event(
                    "ERROR",
                    f"Telegram polling · {type(exc).__name__} · повтор через 3 с",
                )
                await asyncio.sleep(3)

    async def _send_start_message(self, chat_id: int, message_id: int | None) -> None:
        await self.bot.send_message(
            chat_id,
            "Отправьте текст, голосовое сообщение или аудиофайл. "
            "Я определю тональность: позитивную или негативную.",
            reply_to_message_id=message_id,
        )

    async def _process_audio(
        self, chat_id: int, message: dict[str, Any], media: dict[str, Any]
    ) -> AudioAnalysisResult:
        suffix = ".ogg" if message.get("voice") else ".mp3"
        temp_path: Path | None = None
        try:
            with log.stage("Скачивание аудио"):
                await self.bot.send_chat_action(chat_id, "typing")
                file_path = await self.bot.get_file_path(str(media["file_id"]))
                telegram_suffix = Path(file_path).suffix.lower()
                if telegram_suffix in self.SUPPORTED_AUDIO_SUFFIXES:
                    suffix = telegram_suffix
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=suffix
                ) as temp_file:
                    temp_path = Path(temp_file.name)
                await self.bot.download_file(file_path, temp_path)
            return await run_in_threadpool(analyze_audio, temp_path)
        finally:
            remove_file_if_exists(temp_path)
            if temp_path:
                log.event("INFO", "Временный файл удалён")

    async def _send_processing_error(
        self,
        chat_id: int,
        message_id: int | None,
        error: Exception,
    ) -> None:
        try:
            await self.bot.send_message(
                chat_id,
                f"Не удалось обработать сообщение: {error}",
                reply_to_message_id=message_id,
            )
            log.event("INFO", "Пользователь уведомлён об ошибке")
        except TelegramAPIError:
            log.event("ERROR", "Не удалось уведомить пользователя")

    @staticmethod
    def _format_audio_response(result: AudioAnalysisResult) -> str:
        explanations = {
            "positive": (
                "Позитивная — в сообщении преобладает положительная тональность."
            ),
            "negative": (
                "Негативная — в сообщении преобладает отрицательная тональность."
            ),
        }

        transcript = result.transcript.strip()
        if len(transcript) > 3000:
            transcript = transcript[:2997] + "..."

        return (
            f"Расшифровка:\n{transcript}\n\n"
            f"Тональность: {explanations[result.sentiment_label]}\n"
            f"Уверенность модели: {result.model_confidence:.2f}%"
        )

    @staticmethod
    def _format_text_response(result: TextAnalysisResult) -> str:
        explanations = {
            "positive": "Позитивная — в тексте преобладает положительная тональность.",
            "negative": "Негативная — в тексте преобладает отрицательная тональность.",
        }

        return (
            f"Тональность: {explanations[result.sentiment_label]}\n"
            f"Уверенность модели: {result.model_confidence:.2f}%"
        )
