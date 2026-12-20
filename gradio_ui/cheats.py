"""Чит-коды интерфейса.

Эффекты живут только в памяти процесса: на диск ничего не пишется, поэтому
перезапуск интерфейса сбрасывает всё. Сами коды в файлах не хранятся — только
SHA-256 от «соль + код», прочитать их из проекта нельзя.
"""

import hashlib

import gradio as gr

_SALT = "mistrvc:"

_CODES = {
    "bd4049270183c2f65cd7d6611ec09881e393ba18d08e137c8083462330115ae7": "no_info",
}

# Разметка Gradio 5.35: info компонента — <div><span class="md prose">,
# gr.Markdown — div.prose, gr.HTML — div.html-container > div.prose.
_CSS = {
    "no_info": (
        ".prose{display:none !important}"
        "div:has(> span.md.prose){display:none !important}"
        ".html-container{display:none !important}"
        "#cheat-style .prose,#cheat-style .html-container{display:block !important}"
    ),
}

_active: set[str] = set()
_slot = None


def style_slot() -> gr.HTML:
    """Пустой HTML-слот под CSS эффектов; создаётся один раз в app.py."""
    global _slot
    _slot = gr.HTML("", elem_id="cheat-style", padding=False)
    return _slot


def style_outputs() -> list:
    """Компоненты, которым отдаётся CSS (пусто, если слот ещё не создан)."""
    return [_slot] if _slot is not None else []


def _style_value() -> str:
    rules = "".join(_CSS[name] for name in sorted(_active))
    return f"<style>{rules}</style>" if rules else ""


def _effect(code):
    """Эффект по коду или None, если код не распознан."""
    text = _SALT + (code or "").strip().lower()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return _CODES.get(digest)


def button_label(code):
    """Подпись кнопки: «Деактивировать», если введённый код уже активен."""
    effect = _effect(code)
    if effect is not None and effect in _active:
        return gr.update(value="Деактивировать")
    return gr.update(value="Активировать")


def apply_code(code):
    """Активирует код; повторный ввод того же кода отменяет эффект."""
    effect = _effect(code)
    if effect is None:
        return gr.update(), "Код не распознан", gr.update()
    if effect in _active:
        _active.discard(effect)
        message = "Код деактивирован"
    else:
        _active.add(effect)
        message = "Код активирован"
    return gr.update(value=_style_value()), message, button_label(code)
