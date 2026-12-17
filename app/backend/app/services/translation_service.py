"""Lazy Russian-to-English translation for the English sentiment model."""

import re
from functools import lru_cache

from app.core.config import TRANSLATION_MODEL_NAME

# The default branch only ships legacy PyTorch weights. This snapshot includes
# the safetensors conversion and the matching Marian tokenizer and config.
TRANSLATOR_REVISION = "7c84e70e05294db4fead6135d04585020413f78b"


def contains_cyrillic(text: str) -> bool:
    return bool(re.search(r"[Ѐ-ӿ]", text))


@lru_cache(maxsize=1)
def get_translator():
    """Load and cache the translation model for the lifetime of the process."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    options = {}
    if TRANSLATION_MODEL_NAME == "Helsinki-NLP/opus-mt-ru-en":
        options["revision"] = TRANSLATOR_REVISION
    tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL_NAME, **options)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        TRANSLATION_MODEL_NAME, use_safetensors=True, **options
    )

    model.to(torch.device("cpu"))
    model.eval()

    return tokenizer, model, torch


def translate_to_english(text: str) -> str:
    if not text.strip() or not contains_cyrillic(text):
        return text

    tokenizer, model, torch = get_translator()

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        output = model.generate(**inputs, max_length=512, num_beams=4)

    return tokenizer.decode(output[0], skip_special_tokens=True)
