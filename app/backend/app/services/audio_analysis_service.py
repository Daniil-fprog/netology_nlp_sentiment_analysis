"""Shared audio analysis pipeline used by HTTP uploads and Telegram."""

from dataclasses import dataclass
from pathlib import Path

from app.services.sentiment_service import predict_sentiment
from app.services.transcription_service import transcribe_audio
from app.services.translation_service import translate_to_english


@dataclass(frozen=True)
class AudioAnalysisResult:
    transcript: str
    detected_language: str | None
    analysis_text: str
    sentiment_label: str
    sentiment_score: float
    model_confidence: float


def analyze_audio(audio_path: Path) -> AudioAnalysisResult:
    transcript, detected_language = transcribe_audio(audio_path)
    analysis_text = translate_to_english(transcript)
    label, score, confidence = predict_sentiment(analysis_text)
    return AudioAnalysisResult(
        transcript=transcript,
        detected_language=detected_language,
        analysis_text=analysis_text,
        sentiment_label=label,
        sentiment_score=score,
        model_confidence=confidence,
    )
