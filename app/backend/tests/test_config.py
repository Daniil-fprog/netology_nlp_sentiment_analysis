"""Project settings override legacy environment variables."""

from app.core.config import setting


def test_project_setting_precedence(monkeypatch):
    monkeypatch.delenv("NLP_SA_LOG_FORMAT", raising=False)
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    assert setting("LOG_FORMAT", "pretty") == "pretty"
    monkeypatch.setenv("LOG_FORMAT", "json")
    assert setting("LOG_FORMAT", "pretty") == "json"
    monkeypatch.setenv("NLP_SA_LOG_FORMAT", "pretty")
    assert setting("LOG_FORMAT", "pretty") == "pretty"


def test_empty_project_token_disables_legacy_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "old")
    monkeypatch.setenv("NLP_SA_TELEGRAM_BOT_TOKEN", "")
    assert setting("TELEGRAM_BOT_TOKEN", "") == ""
