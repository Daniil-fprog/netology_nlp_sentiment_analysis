# Telegram Sentiment Classification

Материалы задания 3 по классификации тональности текстовых расшифровок голосовых сообщений Telegram.

- [`telegram_sentiment_classification.ipynb`](./telegram_sentiment_classification.ipynb) — выполненный эксперимент;
- [`report.md`](./report.md) — короткий отчёт для публикации и отправки в ЛМС;
- `data/` — место для дополнительной выборки транскрипций;
- `models/` — место для сохранённой модели при необходимости.

Ноутбук использует исходный датасет `../ml_eda/data/Sentiment140.csv` и не создаёт его копию.

Итоговый результат взвешенного ансамбля Word TF-IDF + Logistic Regression и Char TF-IDF + SGDClassifier: **Test Accuracy 82,12%**, Macro F1 — **0,82**. Веса `0,85 / 0,15` подобраны на validation. На дополнительной ручной выборке из 20 текстов получена Accuracy **95,00%**.
