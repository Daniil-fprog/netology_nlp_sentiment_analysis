"""Observability checks without a Telegram connection or model weights."""

import asyncio
from types import SimpleNamespace

import pytest
from starlette.concurrency import run_in_threadpool

from app.core import monitoring as log
from app.services import text_analysis_service as text_service
from app.services import transcription_service as speech
from app.services.telegram_update_handler import TelegramUpdateHandler
from tests.test_telegram_bot import FakeBot, process_update, voice_update


@pytest.fixture
def events(monkeypatch):
    records = []
    sink = log.logger.add(lambda msg: records.append(msg.record))
    monkeypatch.setattr(log, "stats", log.Stats())
    monkeypatch.setattr(log, "MESSAGE_TEXT", False)
    monkeypatch.setattr(log, "TRANSCRIPT", False)
    monkeypatch.setattr(log, "USER_INFO", True)
    try:
        yield records
    finally:
        log.logger.remove(sink)


def test_voice_lifecycle_and_privacy(events, monkeypatch):
    model = SimpleNamespace(
        transcribe=lambda *args, **kwargs: (
            [SimpleNamespace(text="private transcript", end=2)],
            SimpleNamespace(language="en", duration=3),
        )
    )
    monkeypatch.setattr(speech, "get_whisper_model", lambda: model)
    monkeypatch.setattr(
        text_service, "predict_sentiment", lambda text: ("positive", 94, 94)
    )
    update = voice_update()
    update["message"]["from"] = {"id": 555, "username": "demo"}
    process_update(FakeBot(), update)
    assert len({r["extra"]["task_id"] for r in events}) == 1
    assert "@demo ID=555" in events[0]["message"]
    messages = " ".join(r["message"] for r in events)
    assert "private transcript" not in messages
    assert all(f"[{i}/5]" in messages for i in range(1, 6))
    assert "Завершено" in events[-1]["message"]
    assert "94.00%" in events[-1]["message"]
    assert log.stats.success == 1 and log.stats.active == 0


def test_error_cannot_leak_text_or_claim_success(events, monkeypatch):
    monkeypatch.setattr(log, "USER_INFO", False)

    def fail(text):
        raise RuntimeError("sensitive exception")

    monkeypatch.setattr(text_service, "predict_sentiment", fail)
    process_update(
        FakeBot(),
        {
            "message": {
                "chat": {"id": 1},
                "from": {"username": "hidden"},
                "text": "private text",
            }
        },
    )
    messages = " ".join(r["message"] for r in events)
    assert not any(
        term in messages
        for term in ("private text", "hidden", "sensitive exception", "Завершено")
    )
    assert events[-1]["level"].name == "ERROR"
    assert "[2/3]" in events[-1]["message"]
    assert log.stats.errors == 1 and log.stats.active == log.stats.success == 0


def test_parallel_tasks_keep_separate_progress(events, monkeypatch):
    monkeypatch.setattr(log, "TASK_INTERVAL", 0.01)
    monkeypatch.setattr(log, "SLOW_AFTER", 1)

    async def work(end):
        async with log.task(f"task {end}", 1) as job:
            job.started -= 2
            with log.stage("Whisper"):
                await run_in_threadpool(log.segment_progress, end, 10)
                await asyncio.sleep(0.06)
            return job.id

    async def run():
        ids = await asyncio.gather(work(2), work(7))
        assert ids[0] != ids[1]
        for task_id, expected in zip(ids, ("20%", "70%")):
            own = [r for r in events if r["extra"]["task_id"] == task_id]
            assert any(
                r["level"].name == "WARNING" and expected in r["message"] for r in own
            )
            assert "Завершено" in own[-1]["message"]
        assert log.current.get() is None

    asyncio.run(run())
    assert log.stats.active == 0 and log.stats.success == 2


def test_opt_in_text_is_single_line_and_redacted(events, monkeypatch):
    monkeypatch.setattr(log.config, "TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setattr(log, "MESSAGE_TEXT", True)
    monkeypatch.setattr(
        text_service, "predict_sentiment", lambda text: ("negative", 5, 95)
    )
    process_update(
        FakeBot(),
        {"message": {"chat": {"id": 1}, "text": "sample\ntest-token\x1b[31m"}},
    )
    line = events[0]["message"]
    assert "sample" in line and "[скрыто]" in line
    assert "\n" not in line and "\x1b" not in line and "test-token" not in line


def test_status_and_slow_task_notifications(events, monkeypatch):
    monkeypatch.setattr(log, "TASK_INTERVAL", 0.01)
    monkeypatch.setattr(log, "SERVICE_INTERVAL", 0.01)
    monkeypatch.setenv("NLP_SA_LOG_RESOURCE_USAGE", "false")

    async def run():
        timer = asyncio.create_task(log.service_status())
        async with log.task("HTTP", 1):
            await asyncio.sleep(0.06)
        timer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await timer

    asyncio.run(run())
    assert any(r["level"].name == "WORKING" for r in events)
    assert any(
        r["level"].name == "HEALTH" and "активных 1" in r["message"] for r in events
    )
