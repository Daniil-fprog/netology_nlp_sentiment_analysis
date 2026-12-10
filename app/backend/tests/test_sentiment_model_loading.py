"""Checks for the notebook-to-backend model artifact contract."""

import json

import pytest

import app.services.sentiment_service as sentiment_service


def test_missing_manifest_explains_how_to_train(monkeypatch, tmp_path):
    monkeypatch.setattr(sentiment_service, "SENTIMENT_ARTIFACT_DIR", tmp_path)
    sentiment_service.get_sentiment_predictor.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="01_train_compare_models.ipynb"):
            sentiment_service.get_sentiment_predictor()
    finally:
        sentiment_service.get_sentiment_predictor.cache_clear()


def test_missing_selected_artifact_is_reported(monkeypatch, tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"best_model": "classic", "classic_path": "classic_model.joblib"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sentiment_service, "SENTIMENT_ARTIFACT_DIR", tmp_path)
    sentiment_service.get_sentiment_predictor.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="Артефакт модели не найден"):
            sentiment_service.get_sentiment_predictor()
    finally:
        sentiment_service.get_sentiment_predictor.cache_clear()
