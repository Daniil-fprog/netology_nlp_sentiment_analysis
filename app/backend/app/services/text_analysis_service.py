"""Text sentiment analysis shared by Telegram and other interfaces."""

from dataclasses import dataclass

from app.core import monitoring as log
from app.services.sentiment_service import predict_sentiment
from app.services.translation_service import contains_cyrillic, translate_to_english


@dataclass(frozen=True)
class TextAnalysisResult:
    original_text: str
    analysis_text: str
    sentiment_label: str
    sentiment_score: float
    model_confidence: float


def analyze_text(text: str) -> TextAnalysisResult:
    original_text = text.strip()
    if not original_text:
        raise ValueError("Текст для анализа пуст")

    translation = (
        "Перевод RU → EN"
        if contains_cyrillic(original_text)
        else "Перевод не требуется"
    )
    with log.stage(translation):
        analysis_text = translate_to_english(original_text)
    with log.stage("Классификация тональности"):
        label, score, confidence = predict_sentiment(analysis_text)

    return TextAnalysisResult(
        original_text=original_text,
        analysis_text=analysis_text,
        sentiment_label=label,
        sentiment_score=score,
        model_confidence=confidence,
    )
