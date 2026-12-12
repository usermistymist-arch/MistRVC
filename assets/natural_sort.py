"""Естественная сортировка имён (file2 < file10).

Только стандартная библиотека: ключ нужен и gradio_ui, и скриптам обучения,
которые запускаются в подпроцессах, где gradio может быть недоступен.
"""

import re


def natural_key(text: str):
    """Ключ сортировки: числовые части сравниваются как числа."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", text)
    ]
