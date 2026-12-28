import json
import os

import gradio as gr

from assets.notebook_check import colab_check, kaggle_check
from assets.paths import PROJECT_ROOT
from gradio_ui.cheats import apply_code, button_label, style_outputs

# Настройки там же, где модели обучения: Drive в Colab, working в Kaggle,
# корень репозитория локально. MISTRVC_SETTINGS_DIR переопределяет.
if colab_check():
    _DEFAULT_SETTINGS_DIR = "/content/drive/MyDrive/MistRVC"
elif kaggle_check():
    _DEFAULT_SETTINGS_DIR = "/kaggle/working/Models"
else:
    _DEFAULT_SETTINGS_DIR = PROJECT_ROOT

SETTINGS_DIR = os.environ.get("MISTRVC_SETTINGS_DIR", _DEFAULT_SETTINGS_DIR)
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")

# Дефолтные настройки
DEFAULT_SETTINGS = {
    "theme_color": "teal",
    "infer_name_template": "{PITCH_SHIFT}{ }{AUDIO_NAME} - {MODEL}{_}{SPEAKER}",
}

# Список поддерживаемых цветов Gradio (отображаемое имя, внутреннее значение)
AVAILABLE_COLORS = [
    ("Индиго", "indigo"),
    ("Синий", "blue"),
    ("Фиолетовый", "purple"),
    ("Розовый", "pink"),
    ("Красный", "red"),
    ("Оранжевый", "orange"),
    ("Жёлтый", "yellow"),
    ("Зелёный", "green"),
    ("Бирюзовый", "teal"),
    ("Металлический", "slate"),
    ("Серый", "neutral"),
]


def _write_settings(data: dict) -> None:
    """Единая точка записи settings.json: создаёт каталог при необходимости."""
    os.makedirs(SETTINGS_DIR, exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_settings():
    """Загружает настройки из settings.json. Отсутствующие ключи восполняются
    значениями по умолчанию — совместимость со старыми файлами.
    """
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                return {**DEFAULT_SETTINGS, **json.load(f)}
        except (json.JSONDecodeError, OSError):
            pass
    return DEFAULT_SETTINGS.copy()


def save_theme_color(color):
    """Сохраняет только цвет темы, не трогая другие настройки."""
    settings = load_settings()
    settings["theme_color"] = color
    _write_settings(settings)


def update_filename_template(template: str):
    """Обновляет только шаблон именования, сохраняя остальные настройки."""
    settings = load_settings()
    settings["infer_name_template"] = template
    _write_settings(settings)
    return f"Шаблон сохранён: '{template}'"


def filename_template_accordion():
    """Аккордеон «Имена файлов» под настройками конвертации.

    Вызывается из common.conversion_settings(), поэтому появляется и в одиночной,
    и в пакетной подвкладке. Значение перечитывается при каждом раскрытии.
    """
    settings = load_settings()
    current_template = settings.get(
        "infer_name_template", DEFAULT_SETTINGS["infer_name_template"]
    )
    with gr.Accordion("Имена файлов", open=True) as accordion:
        template_input = gr.Textbox(
            label="Шаблон имени файла",
            value=current_template,
            # Gradio 6 рендерит info своим markdown: два одиночных «_» в одной
            # строке становятся курсивом. Перенос строки разрывает пару,
            # пример в backticks — единообразно со списком ключей выше.
            info="Доступные ключи: "
            "`{PITCH_SHIFT}`, `{AUDIO_NAME}`, `{MODEL}`, `{SPEAKER}`. "
            "Опциональные разделители: `{ }` (пробел) и `{_}` (нижнее подчёркивание) — "
            "если после подстановки оказались по краям имени — убираются. "
            "Сохраняется нажатием кнопки конвертации.\n"
            "Пример: `{PITCH_SHIFT}{ }{AUDIO_NAME} - {MODEL}{_}{SPEAKER}`.",
        )

    def _reload_template():
        fresh = load_settings()
        return gr.update(
            value=fresh.get(
                "infer_name_template", DEFAULT_SETTINGS["infer_name_template"]
            )
        )

    accordion.expand(_reload_template, outputs=template_input, api_name=False)
    return template_input


def apply_theme(color):
    """Сохраняет цвет и возвращает сообщение о статусе."""
    save_theme_color(color)
    return f"Цвет темы сохранён: '{color}'. Перезапустите интерфейс для применения."


def settings_tab():
    """Создаёт содержимое вкладки 'Настройки' (только глобальные)."""
    settings = load_settings()
    current_color = settings.get("theme_color", DEFAULT_SETTINGS["theme_color"])

    with gr.Accordion("Цвет интерфейса", open=True):
        with gr.Column(scale=1):
            gr.Markdown(
                "Изменения вступят в силу после перезапуска интерфейса (ячейки кода в Google Colab)."
            )
            color_dropdown = gr.Dropdown(
                label="Цвет темы",
                choices=AVAILABLE_COLORS,
                value=current_color,
            )
            apply_btn = gr.Button("Сохранить цвет", variant="primary")

    with gr.Accordion("Чит-коды", open=False):
        with gr.Column(scale=1):
            cheat_input = gr.Textbox(
                label="Чит-код",
                placeholder="Введите код",
            )
            cheat_btn = gr.Button("Активировать", variant="primary")

    status_text = gr.Textbox(label="Статус", interactive=False)

    apply_btn.click(
        fn=apply_theme,
        inputs=[color_dropdown],
        outputs=[status_text],
    )

    cheat_btn.click(
        fn=apply_code,
        inputs=[cheat_input],
        outputs=[*style_outputs(), status_text, cheat_btn],
        show_progress="hidden",
        api_name=False,
    )
    cheat_input.input(
        fn=button_label,
        inputs=[cheat_input],
        outputs=[cheat_btn],
        trigger_mode="always_last",
        show_progress="hidden",
        api_name=False,
    )
