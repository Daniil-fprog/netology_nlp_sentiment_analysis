# Telegram Sentiment Classification

Материалы задания 3 по классификации тональности текстовых расшифровок голосовых сообщений Telegram.

- [`telegram_sentiment_classification.ipynb`](./telegram_sentiment_classification.ipynb) — выполненный эксперимент;
- [`report.md`](./report.md) — короткий отчёт для публикации и отправки в ЛМС;
- `data/audio_samples/` — 20 TTS-аудиофайлов для проверки полного конвейера;
- `models/` — место для сохранённой модели при необходимости.

Ноутбук использует исходный датасет `../ml_eda/data/Sentiment140.csv` и не создаёт его копию.

Итоговый результат взвешенного ансамбля Word TF-IDF + Logistic Regression и Char TF-IDF + SGDClassifier: **Test Accuracy 82,12%**, Macro F1 — **0,82**. Веса `0,85 / 0,15` подобраны на validation. На дополнительной ручной выборке из 20 текстов получена Accuracy **95,00%**.

Полный конвейер `аудио → faster-whisper → текст → ансамбль` протестирован на 20 синтетических записях: средний WER — **11,88%**, Accuracy классификации — **100%**.

Для запуска аудиораздела требуется:

```bash
python -m pip install faster-whisper==1.2.1
```
