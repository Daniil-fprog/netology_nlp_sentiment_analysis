"""Direct HTTP audio analysis endpoint."""

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.core import monitoring as log
from app.core.config import ANALYSIS_MAX_AUDIO_SIZE_MB
from app.services.audio_analysis_service import analyze_audio
from app.utils import remove_file_if_exists

router = APIRouter(prefix="/api", tags=["analysis"])

ALLOWED_AUDIO_SUFFIXES = {
    ".aac",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".oga",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
}
UPLOAD_CHUNK_SIZE = 1024 * 1024


class AudioAnalysisResponse(BaseModel):
    transcript: str
    detected_language: str | None
    analysis_text: str
    sentiment_label: str
    sentiment_score: float
    model_confidence: float


@router.post(
    "/analyze",
    response_model=AudioAnalysisResponse,
    summary="Transcribe audio and determine its sentiment",
)
async def analyze_uploaded_audio(file: UploadFile = File(...)) -> AudioAnalysisResponse:
    """Analyze an uploaded audio file with the same pipeline as Telegram."""
    async with log.task("HTTP · POST /api/analyze · аудио", 4):
        result = await _analyze_upload(file)
        log.classified(result)
        return result


async def _analyze_upload(file: UploadFile) -> AudioAnalysisResponse:
    original_suffix = Path(file.filename or "").suffix.lower()
    max_bytes = ANALYSIS_MAX_AUDIO_SIZE_MB * 1024 * 1024
    uploaded_bytes = 0
    temp_path: Path | None = None

    try:
        with log.stage("Приём аудиофайла"):
            if original_suffix not in ALLOWED_AUDIO_SUFFIXES:
                supported = ", ".join(sorted(ALLOWED_AUDIO_SUFFIXES))
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=(
                        f"Неподдерживаемый формат аудио. Допустимые расширения: {supported}"
                    ),
                )

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=original_suffix
            ) as temp_file:
                temp_path = Path(temp_file.name)
                while chunk := await file.read(UPLOAD_CHUNK_SIZE):
                    uploaded_bytes += len(chunk)

                    if uploaded_bytes > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            detail=(
                                "Аудиофайл слишком большой. "
                                f"Максимум — {ANALYSIS_MAX_AUDIO_SIZE_MB} МБ."
                            ),
                        )
                    temp_file.write(chunk)

            if uploaded_bytes == 0:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Загружен пустой аудиофайл",
                )

        try:
            result = await run_in_threadpool(analyze_audio, temp_path)

        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            ) from exc

        return AudioAnalysisResponse(
            transcript=result.transcript,
            detected_language=result.detected_language,
            analysis_text=result.analysis_text,
            sentiment_label=result.sentiment_label,
            sentiment_score=result.sentiment_score,
            model_confidence=result.model_confidence,
        )

    finally:
        await file.close()
        remove_file_if_exists(temp_path)
        if temp_path:
            log.event("INFO", "Временный файл удалён")
