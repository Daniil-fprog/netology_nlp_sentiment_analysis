"""Binary sentiment classification using the winner selected in the notebook."""

import html
import json
import re
from functools import lru_cache
from typing import Protocol

import joblib
import numpy as np

from app.core.config import SENTIMENT_ARTIFACT_DIR


def clean_text(text: str) -> str:
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class SentimentPredictor(Protocol):
    name: str

    def positive_probability(self, text: str) -> float: ...


def _positive_class(classes: list[object]) -> object:
    for candidate in (1, 4, "1", "4", "positive", "pos"):
        if candidate in classes:
            return candidate
    if len(classes) == 2:
        return classes[-1]
    raise RuntimeError(f"Модель должна иметь два класса, получено: {classes}")


class ClassicPredictor:
    def __init__(self, path, *, name: str = "classic"):
        self.name = name
        self.model = joblib.load(path)

    def positive_probability(self, text: str) -> float:
        probabilities = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        return float(probabilities[classes.index(_positive_class(classes))])


def _torch_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BiLSTMPredictor:
    def __init__(self, path):
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pack_padded_sequence

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.name = "bilstm"
        self.vocab = checkpoint["vocab"]
        self.config = checkpoint["config"]
        self.torch = torch
        self.device = _torch_device(torch)

        class BiLSTMClassifier(nn.Module):
            def __init__(inner_self):
                super().__init__()
                inner_self.embedding = nn.Embedding(
                    len(self.vocab), self.config["embedding_dim"], padding_idx=0
                )
                inner_self.lstm = nn.LSTM(
                    self.config["embedding_dim"],
                    self.config["hidden_dim"],
                    batch_first=True,
                    bidirectional=True,
                )
                inner_self.dropout = nn.Dropout(self.config["dropout"])
                inner_self.classifier = nn.Linear(self.config["hidden_dim"] * 2, 1)

            def forward(inner_self, tokens, lengths):
                embedded = inner_self.dropout(inner_self.embedding(tokens))
                packed = pack_padded_sequence(
                    embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
                )
                _, (hidden, _) = inner_self.lstm(packed)
                features = torch.cat([hidden[-2], hidden[-1]], dim=1)
                return inner_self.classifier(inner_self.dropout(features)).squeeze(1)

        self.model = BiLSTMClassifier()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    def positive_probability(self, text: str) -> float:
        ids = [
            self.vocab.get(token, 1)
            for token in text.split()[: self.config["max_length"]]
        ] or [1]
        tokens = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        lengths = self.torch.tensor([len(ids)], dtype=self.torch.long)
        with self.torch.inference_mode():
            return float(self.torch.sigmoid(self.model(tokens, lengths)).item())


class TransformerPredictor:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = "transformer"
        self.torch = torch
        self.device = _torch_device(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        self.model.to(self.device).eval()

    def positive_probability(self, text: str) -> float:
        encoded = self.tokenizer(
            [text], padding=True, truncation=True, max_length=96, return_tensors="pt"
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits
            return float(self.torch.softmax(logits, dim=1)[0, 1].item())


@lru_cache(maxsize=1)
def get_sentiment_predictor() -> SentimentPredictor:
    manifest_path = SENTIMENT_ARTIFACT_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Модель тональности не найдена: {manifest_path}. "
            "Сначала полностью выполните "
            "app/sentiment_classification/01_train_compare_models.ipynb"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Не удалось прочитать manifest модели: {exc}") from exc

    winner = manifest.get("best_model")
    path_key_by_model = {
        "classic": "classic_path",
        "bilstm": "bilstm_path",
        "transformer": "transformer_path",
    }
    path_key = path_key_by_model.get(winner)
    if path_key is None:
        raise RuntimeError(f"Неизвестная модель в manifest.json: {winner!r}")
    relative_path = manifest.get(path_key)
    if not relative_path:
        raise RuntimeError(f"В manifest.json отсутствует поле {path_key}")
    model_path = SENTIMENT_ARTIFACT_DIR / relative_path
    if not model_path.exists():
        raise RuntimeError(
            f"Артефакт модели не найден: {model_path}. "
            "Повторно выполните 01_train_compare_models.ipynb"
        )

    if winner == "classic":
        return ClassicPredictor(model_path, name=winner)
    if winner == "bilstm":
        return BiLSTMPredictor(model_path)
    return TransformerPredictor(model_path)


def predict_sentiment(text: str) -> tuple[str, float, float]:
    """Return label, positive score (0..100), and confidence (0..100)."""
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("После подготовки текст для анализа пуст")

    predictor = get_sentiment_predictor()
    positive_probability = float(np.clip(predictor.positive_probability(cleaned), 0, 1))
    label = "positive" if positive_probability >= 0.5 else "negative"
    confidence = max(positive_probability, 1 - positive_probability)
    return label, round(positive_probability * 100, 2), round(confidence * 100, 2)


predict_sentimental = predict_sentiment
