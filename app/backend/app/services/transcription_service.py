"""Speech-to-text service backed by faster-whisper."""

from functools import lru_cache
from pathlib import Path

from app.core import monitoring as log
from app.core.config import (
    WHISPER_COMPUTE_TYPE,
    WHISPER_DEVICE,
    WHISPER_LANGUAGE,
    WHISPER_MODEL_SIZE,
)


@lru_cache(maxsize=1)
def get_whisper_model():
    try:
        from faster_whisper import WhisperModel

    except ImportError as exc:
        raise RuntimeError("Не установлен пакет faster-whisper") from exc

    return WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type=WHISPER_COMPUTE_TYPE,
    )


def transcribe_audio(path: Path) -> tuple[str, str | None]:
    with log.stage(f"Распознавание речи · Whisper {WHISPER_MODEL_SIZE}"):
        segments, info = get_whisper_model().transcribe(
            str(path), language=WHISPER_LANGUAGE, vad_filter=True, beam_size=5
        )
        parts = []
        for segment in segments:
            parts.append(segment.text.strip())
            log.segment_progress(segment.end, info.duration)

        transcript = " ".join(parts).strip()
        if not transcript:
            raise ValueError("В аудио не удалось распознать речь")
        language = getattr(info, "language", WHISPER_LANGUAGE)
        details = f"Язык {language} · {len(transcript)} символов"
        if log.TRANSCRIPT:
            details += " · " + log.safe(transcript)
        log.event("INFO", details)
        return transcript, language
