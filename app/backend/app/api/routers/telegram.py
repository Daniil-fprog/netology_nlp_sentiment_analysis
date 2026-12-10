"""Webhook endpoint for Telegram updates."""

import secrets
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from app.core.config import TELEGRAM_WEBHOOK_SECRET
from app.services.telegram_bot_service import process_telegram_update


router = APIRouter(prefix="/api/telegram", tags=["telegram"])


@router.post("/webhook", include_in_schema=False)
async def telegram_webhook(
    update: dict[str, Any],
    request: Request,
    background_tasks: BackgroundTasks,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
):
    bot = getattr(request.app.state, "telegram_bot", None)

    if bot is None:
        raise HTTPException(status_code=503, detail="Telegram-бот не настроен")

    if TELEGRAM_WEBHOOK_SECRET and not secrets.compare_digest(
        x_telegram_bot_api_secret_token or "", TELEGRAM_WEBHOOK_SECRET
    ):
        raise HTTPException(status_code=403, detail="Неверный секрет webhook")

    background_tasks.add_task(process_telegram_update, update, bot)

    return {"ok": True}
