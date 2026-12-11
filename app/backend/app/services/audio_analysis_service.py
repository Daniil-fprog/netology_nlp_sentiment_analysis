"""Shared audio analysis pipeline used by HTTP uploads and Telegram."""

from dataclasses import dataclass
from pathlib import Path

from app.services.text_analysis_service import analyze_text
from app.services.transcription_service import transcribe_audio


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
    text_result = analyze_text(transcript)

    return AudioAnalysisResult(
        transcript=transcript,
        detected_language=detected_language,
        analysis_text=text_result.analysis_text,
        sentiment_label=text_result.sentiment_label,
        sentiment_score=text_result.sentiment_score,
        model_confidence=text_result.model_confidence,
    )
