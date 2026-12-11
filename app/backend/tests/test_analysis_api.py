"""Tests for direct audio upload analysis."""

from fastapi.testclient import TestClient
import pytest

import app.main as main
from app.services.audio_analysis_service import AudioAnalysisResult
import app.api.routers.analysis as analysis_router


class StubPredictor:
    name = "test"


@pytest.fixture(autouse=True)
def stub_startup_sentiment_model(monkeypatch):
    """Keep endpoint tests independent from local ML artifacts."""
    monkeypatch.setattr(main, "get_sentiment_predictor", lambda: StubPredictor())
    monkeypatch.setattr(main, "get_whisper_model", lambda: object())
    monkeypatch.setattr(main, "get_translator", lambda: object())
    monkeypatch.setattr(main, "TELEGRAM_BOT_TOKEN", "")


def test_audio_upload_returns_analysis(monkeypatch):
    analyzed_paths = []

    def fake_analyze(path):
        analyzed_paths.append(path)
        return AudioAnalysisResult(
            transcript="Сегодня прекрасный день",
            detected_language="ru",
            analysis_text="Today is a wonderful day",
            sentiment_label="positive",
            sentiment_score=93.0,
            model_confidence=93.0,
        )

    monkeypatch.setattr(
        analysis_router,
        "analyze_audio",
        fake_analyze,
    )

    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze",
            files={"file": ("voice.ogg", b"fake-ogg", "audio/ogg")},
        )

    assert response.status_code == 200
    assert response.json() == {
        "transcript": "Сегодня прекрасный день",
        "detected_language": "ru",
        "analysis_text": "Today is a wonderful day",
        "sentiment_label": "positive",
        "sentiment_score": 93.0,
        "model_confidence": 93.0,
    }
    assert len(analyzed_paths) == 1
    assert not analyzed_paths[0].exists()


def test_empty_audio_is_rejected():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Загружен пустой аудиофайл"


def test_unsupported_extension_is_rejected():
    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze",
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )

    assert response.status_code == 415
    assert "Неподдерживаемый формат аудио" in response.json()["detail"]


def test_audio_over_size_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(analysis_router, "ANALYSIS_MAX_AUDIO_SIZE_MB", 1)

    with TestClient(main.app) as client:
        response = client.post(
            "/api/analyze",
            files={"file": ("large.wav", b"x" * (1024 * 1024 + 1), "audio/wav")},
        )

    assert response.status_code == 413
    assert "Аудиофайл слишком большой" in response.json()["detail"]
