"""Run explicitly in the production image, without mocks or a host model cache."""

import re

from app.services.translation_service import contains_cyrillic, translate_to_english


def main():
    source = "Сегодня прекрасный день!"
    translated = translate_to_english(source).strip()
    if contains_cyrillic(translated) or not re.search(r"\bday\b", translated, re.I):
        raise RuntimeError(f"Unexpected RU → EN translation: {translated!r}")
    print(f"RU → EN OK: {source} → {translated}")


if __name__ == "__main__":
    main()
