# Telegram Voice Sentiment Bot

FastAPI-бэкенд принимает текст, голосовые сообщения и аудиофайлы из Telegram, расшифровывает речь при необходимости и классифицирует тональность как `positive` или `negative`.

## Как работает

1. Бот получает текст, `voice` или аудиофайл через long polling либо webhook.
2. Текст сразу переводится на английский при необходимости и передаётся классификатору.
3. Для аудио сервер вызывает Telegram `getFile` и скачивает файл во временный каталог.
4. `faster-whisper` преобразует речь в текст; временный файл удаляется в `finally`.
5. Русский текст переводится в английский, поскольку Sentiment140 — англоязычный корпус.
6. Классификатор загружает победителя первого ноутбука из `backend/model_artifacts/manifest.json`. Поддерживаются classic, BiLSTM и transformer. Legacy fallback отсутствует.
7. Пользователь получает пояснение класса и уверенность, а для аудио ещё и расшифровку.

## Запуск в Docker

Сначала полностью выполните `sentiment_classification/01_train_compare_models.ipynb`. Ноутбук создаст `backend/model_artifacts/manifest.json` и сохранит выбранную модель. Без этих файлов backend намеренно не запускается.

Затем из папки `app`:

```bash
export TELEGRAM_BOT_TOKEN="токен_от_BotFather"
docker compose up --build
```

Swagger: <http://localhost:8000/docs>  
Healthcheck: <http://localhost:8000/api/health>

Прямой анализ аудиофайла без Telegram:

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@/path/to/audio.ogg"
```

Ответ содержит расшифровку, определённый язык, текст для анализа, класс
тональности, positive score и уверенность модели. Максимальный размер файла
задаётся через `ANALYSIS_MAX_AUDIO_SIZE_MB` (20 МБ по умолчанию, не более 100 МБ).

По умолчанию бот работает через long polling, поэтому публичный домен не нужен. При старте backend загружает sentiment-модель, Whisper `small` и переводчик `Helsinki-NLP/opus-mt-ru-en`; приложение начинает принимать запросы только после их полной загрузки. Загруженные экземпляры переиспользуются до остановки процесса, а скачанные файлы моделей кэшируются в Docker volume.

## Локальный запуск backend

```bash
cd backend
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Настройки и секреты хранятся в `app/.env`. Создайте его из примера и укажите
токен бота:

```bash
cd app
cp .env.example .env
```

```dotenv
TELEGRAM_BOT_TOKEN=токен_от_BotFather
TELEGRAM_MODE=polling
```

Backend автоматически читает этот файл. Переменные, явно заданные в shell,
имеют приоритет над значениями из `.env`. Docker Compose также автоматически
использует `app/.env` при запуске из каталога `app`.

## Режим webhook

Webhook и long polling взаимоисключающие. Для webhook сервер должен иметь публичный HTTPS-адрес:

```bash
export TELEGRAM_BOT_TOKEN="токен_от_BotFather"
export TELEGRAM_MODE=webhook
export TELEGRAM_WEBHOOK_URL="https://example.org"
export TELEGRAM_WEBHOOK_SECRET="случайная_строка_A-Za-z0-9_-"
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

При старте backend регистрирует `https://example.org/api/telegram/webhook` через `setWebhook`. Заголовок `X-Telegram-Bot-Api-Secret-Token` проверяется через constant-time comparison.

## Переменные окружения

- `WHISPER_MODEL_SIZE=small`;
- `WHISPER_LANGUAGE` — код языка или пустая строка для автоопределения;
- `WHISPER_DEVICE=cpu`;
- `WHISPER_COMPUTE_TYPE=int8`;
- `SENTIMENT_ARTIFACT_DIR` — каталог с `manifest.json` и моделями первого ноутбука;
- `ANALYSIS_MAX_AUDIO_SIZE_MB` — лимит прямой загрузки аудио, по умолчанию 20 МБ;
- `TELEGRAM_BOT_TOKEN` — токен от BotFather;
- `TELEGRAM_MODE` — `polling` (по умолчанию) или `webhook`;
- `TELEGRAM_WEBHOOK_URL` — публичный HTTPS origin без пути;
- `TELEGRAM_WEBHOOK_SECRET` — секрет проверки webhook;
- `TELEGRAM_MAX_AUDIO_SIZE_MB` — максимум 20 МБ из-за ограничения Bot API `getFile`.

## Тесты

```bash
cd backend
PYTHONPATH=. pytest -q
```

Тесты проверяют контракт модельных артефактов и Telegram-сценарии: `/start`, голосовое сообщение и ограничение размера.
