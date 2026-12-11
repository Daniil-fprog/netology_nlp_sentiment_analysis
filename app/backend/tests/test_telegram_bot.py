"""Telegram adapter tests without network calls or ML model loading."""

import asyncio
from pathlib import Path

import httpx
import pytest

from app.services.audio_analysis_service import AudioAnalysisResult
from app.services.text_analysis_service import TextAnalysisResult
import app.services.telegram_bot_service as telegram_service


class FakeBot:
    def __init__(self):
        self.messages = []
        self.actions = []
        self.downloaded = False

    async def send_message(self, chat_id, text, *, reply_to_message_id=None):
        self.messages.append((chat_id, text, reply_to_message_id))

    async def send_chat_action(self, chat_id, action="typing"):
        self.actions.append((chat_id, action))

    async def get_file_path(self, file_id):
        assert file_id == "voice-file-id"
        return "voice/file_1.oga"

    async def download_file(self, file_path, destination: Path):
        assert file_path == "voice/file_1.oga"
        destination.write_bytes(b"fake-ogg")
        self.downloaded = True
        return destination.stat().st_size


def voice_update(file_size=1024):
    return {
        "update_id": 10,
        "message": {
            "message_id": 20,
            "chat": {"id": 30},
            "voice": {"file_id": "voice-file-id", "file_size": file_size},
        },
    }


def test_voice_is_downloaded_analyzed_and_answered(monkeypatch):
    bot = FakeBot()
    monkeypatch.setattr(
        telegram_service,
        "analyze_audio",
        lambda _: AudioAnalysisResult(
            transcript="Сегодня прекрасный день",
            detected_language="ru",
            analysis_text="Today is a wonderful day",
            sentiment_label="positive",
            sentiment_score=93.0,
            model_confidence=93.0,
        ),
    )

    asyncio.run(telegram_service.process_telegram_update(voice_update(), bot))

    assert bot.downloaded is True
    assert bot.actions == [(30, "typing")]
    assert len(bot.messages) == 1
    assert "Сегодня прекрасный день" in bot.messages[0][1]
    assert "Позитивная" in bot.messages[0][1]
    assert "93.00%" in bot.messages[0][1]


def test_start_command_returns_instructions():
    bot = FakeBot()
    update = {
        "update_id": 11,
        "message": {"message_id": 21, "chat": {"id": 31}, "text": "/start"},
    }
    asyncio.run(telegram_service.process_telegram_update(update, bot))
    assert "Отправьте текст, голосовое сообщение" in bot.messages[0][1]
    assert bot.downloaded is False


def test_text_is_analyzed_and_answered(monkeypatch):
    bot = FakeBot()
    monkeypatch.setattr(
        telegram_service,
        "analyze_text",
        lambda text: TextAnalysisResult(
            original_text=text,
            analysis_text="Today is a wonderful day",
            sentiment_label="positive",
            sentiment_score=91.0,
            model_confidence=91.0,
        ),
    )
    update = {
        "update_id": 12,
        "message": {
            "message_id": 22,
            "chat": {"id": 32},
            "text": "Сегодня прекрасный день",
        },
    }

    asyncio.run(telegram_service.process_telegram_update(update, bot))

    assert len(bot.messages) == 1
    assert "Позитивная" in bot.messages[0][1]
    assert "91.00%" in bot.messages[0][1]
    assert bot.downloaded is False


def test_too_large_voice_is_rejected_before_download():
    bot = FakeBot()
    too_large = (telegram_service.TELEGRAM_MAX_AUDIO_SIZE_MB + 1) * 1024 * 1024
    asyncio.run(
        telegram_service.process_telegram_update(voice_update(too_large), bot)
    )
    assert "Файл слишком большой" in bot.messages[0][1]
    assert bot.downloaded is False


def test_chat_action_error_is_handled():
    class ChatActionErrorBot(FakeBot):
        async def send_chat_action(self, chat_id, action="typing"):
            raise telegram_service.TelegramAPIError("chat not found")

    bot = ChatActionErrorBot()

    asyncio.run(telegram_service.process_telegram_update(voice_update(), bot))

    assert bot.downloaded is False
    assert len(bot.messages) == 1
    assert "Не удалось обработать сообщение" in bot.messages[0][1]
    assert "chat not found" in bot.messages[0][1]


def test_network_error_does_not_expose_bot_token():
    token = "super-secret-test-token"
    bot = telegram_service.TelegramBotService(token)

    class FailingHTTPClient:
        async def post(self, url, **kwargs):
            request = httpx.Request("POST", url)
            raise httpx.ConnectError("connection failed", request=request)

    original_http = bot.http
    bot.http = FailingHTTPClient()

    async def call_and_close():
        try:
            with pytest.raises(telegram_service.TelegramAPIError) as error:
                await bot.call("sendChatAction", {"chat_id": 0})
            return error.value
        finally:
            await original_http.aclose()

    error = asyncio.run(call_and_close())

    assert token not in str(error)
    assert "sendChatAction" in str(error)
    assert error.__cause__ is None
