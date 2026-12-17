"""Task-scoped terminal events shared by the event loop and AnyIO workers."""

import asyncio
import logging
import sys
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

import psutil
from loguru import logger

from app.core import config


def flag(name, default=True):
    return config.setting(name, str(default)).lower() in {"true", "1", "yes", "on"}


TASK_INTERVAL = max(0, int(config.setting("LOG_TASK_HEARTBEAT_SECONDS", "5")))
SERVICE_INTERVAL = max(0, int(config.setting("LOG_SERVICE_HEARTBEAT_SECONDS", "60")))
SLOW_AFTER = max(0, int(config.setting("LOG_SLOW_TASK_SECONDS", "30")))
USER_INFO = flag("LOG_USER_INFO")
MESSAGE_TEXT = flag("LOG_MESSAGE_TEXT", False)
TRANSCRIPT = flag("LOG_TRANSCRIPT", False)
ICONS = flag("LOG_EMOJI")
SYMBOLS = {
    "INFO": "▶",
    "SUCCESS": "✅",
    "ERROR": "❌",
    "WARNING": "⚠",
    "WORKING": "⏳",
    "HEALTH": "🟢",
    "CRITICAL": "🔴",
}


def configure():
    # HTTP client request URLs contain the Telegram token.
    for name in ("httpx", "httpcore", "faster_whisper"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logger.remove()
    logger.configure(extra={"task_id": "SYSTEM"})
    logger.level("WORKING", no=21, color="<magenta>")
    logger.level("HEALTH", no=22, color="<cyan>")
    structured = config.setting("LOG_FORMAT", "pretty").lower() == "json"
    logger.add(
        sys.stdout,
        level=config.setting("LOG_LEVEL", "INFO").upper(),
        colorize=flag("LOG_COLORS") and not structured,
        serialize=structured,
        diagnose=False,
        backtrace=False,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
        "<cyan>{extra[task_id]}</cyan> | <level>{message}</level>",
    )


configure()


def safe(value, limit=200):
    text = str(value)
    for secret in (config.TELEGRAM_BOT_TOKEN, config.TELEGRAM_WEBHOOK_SECRET):
        if secret:
            text = text.replace(secret, "[скрыто]")
    return " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())[
        :limit
    ]


def sender(message):
    if not USER_INFO:
        return ""
    user = message.get("from") or {}
    name = " ".join(
        safe(user[k], 64) for k in ("first_name", "last_name") if user.get(k)
    )
    username = "@" + safe(user["username"], 40) if user.get("username") else ""
    return f" · отправитель: {name} {username} ID={safe(user.get('id', '—'))}"


@dataclass
class Stats:
    started: float = field(default_factory=monotonic)
    active: int = 0
    success: int = 0
    errors: int = 0
    elapsed: float = 0


stats = Stats()


@dataclass
class Job:
    total: int
    id: str = field(default_factory=lambda: uuid4().hex[:10])
    started: float = field(default_factory=monotonic)
    number: int = 0
    phase: str = "Приём запроса"
    progress: str = ""
    result: str = ""
    failure: str = ""


current: ContextVar[Job | None] = ContextVar("job", default=None)


def event(level, message):
    job = current.get()
    icon = SYMBOLS.get(level, "") if ICONS else ""
    logger.bind(
        task_id=job.id if job else "SYSTEM", stage=job.phase if job else ""
    ).log(level, "{}{}", icon + " " if icon else "", safe(message, 700))


@contextmanager
def stage(name):
    job = current.get()
    if job:
        job.number += 1
        name = f"[{job.number}/{job.total}] {name}"
        job.phase, job.progress = name, ""
    start = monotonic()
    event("INFO", name)
    yield
    event("SUCCESS", f"{name} · {monotonic() - start:.2f} с")


def segment_progress(end, duration):
    job = current.get()
    if job and duration and duration > 0:
        percent = min(100, max(0, int(end / duration * 100)))
        bar = "█" * (percent // 10) + "░" * (10 - percent // 10)
        job.progress = f" · [{bar}] {percent}% · аудио {end:.1f}/{duration:.1f} с"


def classified(result):
    job = current.get()
    if job:
        job.result = (
            f"{result.sentiment_label} · уверенность {result.model_confidence:.2f}%"
        )


async def heartbeat(job):
    while True:
        await asyncio.sleep(TASK_INTERVAL)
        elapsed = monotonic() - job.started
        level = "WARNING" if SLOW_AFTER and elapsed >= SLOW_AFTER else "WORKING"
        event(level, f"{job.phase}{job.progress} · прошло {elapsed:.0f} с")


@asynccontextmanager
async def watch(job):
    timer = asyncio.create_task(heartbeat(job)) if TASK_INTERVAL else None
    try:
        yield
    finally:
        if timer:
            timer.cancel()
            with suppress(asyncio.CancelledError):
                await timer


@asynccontextmanager
async def task(description, total):
    job = Job(total)
    token = current.set(job)
    stats.active += 1
    event("INFO", description)
    try:
        async with watch(job):
            yield job
    except (Exception, asyncio.CancelledError) as exc:
        status = getattr(exc, "status_code", None)
        job.failure = f"HTTP {status}" if status else type(exc).__name__
        raise
    finally:
        elapsed = monotonic() - job.started
        stats.active -= 1
        if job.failure:
            stats.errors += 1
            event(
                "ERROR", f"Ошибка · {job.phase} · {job.failure} · всего {elapsed:.2f} с"
            )
        else:
            stats.success += 1
            stats.elapsed += elapsed
            event("SUCCESS", f"Завершено · {job.result} · всего {elapsed:.2f} с")
        current.reset(token)


async def service_status():
    process = psutil.Process() if flag("LOG_RESOURCE_USAGE") else None
    if process:
        try:
            process.cpu_percent()
        except psutil.Error:
            process = None
    while True:
        await asyncio.sleep(SERVICE_INTERVAL)
        resources = ""
        if process:
            try:
                resources = (
                    f" · CPU {process.cpu_percent():.1f}%"
                    f" · RAM {process.memory_info().rss / 1024**2:.0f} МиБ"
                )
            except psutil.Error:
                resources = " · ресурсы недоступны"
        event(
            "HEALTH",
            f"Работаем {monotonic() - stats.started:.0f} с · активных {stats.active}"
            f" · успешно {stats.success} · ошибок {stats.errors}"
            f" · среднее {stats.elapsed / max(1, stats.success):.2f} с{resources}",
        )
