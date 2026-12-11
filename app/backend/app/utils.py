"""Utilities shared across backend services and API routes."""

import html
import re
from pathlib import Path


def clean_text(text: str) -> str:
    """Normalize English text using the preprocessing from model training."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_positive_class(classes: list[object]) -> object:
    """Find the positive label in a binary classifier's class list."""
    for candidate in (1, 4, "1", "4", "positive", "pos"):
        if candidate in classes:
            return candidate

    if len(classes) == 2:
        return classes[-1]

    raise RuntimeError(f"Модель должна иметь два класса, получено: {classes}")


def get_torch_device(torch):
    """Select the best available PyTorch device."""
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def remove_file_if_exists(path: Path | None) -> None:
    """Remove a temporary file if it was created and still exists."""
    if path is not None:
        path.unlink(missing_ok=True)
