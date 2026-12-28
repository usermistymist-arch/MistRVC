"""Общие константы и компоненты интерфейса MistRVC."""

import os
from collections import OrderedDict

import gradio as gr
from gradio.themes.utils import colors

from assets.natural_sort import natural_key
from assets.paths import LOADED_AUDIO_DIR, RVC_MODELS_DIR
from gradio_ui.settings import (
    DEFAULT_SETTINGS,
    filename_template_accordion,
    load_settings,
)

OUTPUT_FORMATS = ["wav", "flac", "mp3", "ogg", "m4a"]
F0_METHODS = ["hpa-rmvpe", "rmvpe", "fcpe", "crepe", "crepe-tiny"]
# Gradio 6 по умолчанию показывает у плееров ещё и «поделиться»: вне HF Spaces
# кнопка падает с ошибкой, поэтому кнопки задаём явно у каждого gr.Audio.
# Входное аудио пользователь только что загрузил сам — скачивать его назад
# незачем. Именно пустой список: None вернул бы кнопки по умолчанию.
INPUT_AUDIO_BUTTONS = []
# Результат создан на сервере — его нужно уметь скачать.
OUTPUT_AUDIO_BUTTONS = ["download"]


def audio_waveform_options() -> dict:
    """Прогресс и обрезка волны — цветом темы (c500 = цвет primary-кнопок).

    Gradio 6 красит их в darkorange независимо от темы. Цвет темы, как и сама
    тема, применяется после перезапуска — читаем сохранённое значение.
    """
    name = load_settings().get("theme_color", DEFAULT_SETTINGS["theme_color"])
    palette = getattr(colors, name, colors.teal)
    return {
        "waveform_progress_color": palette.c500,
        "trim_region_color": palette.c500,
    }


def list_rvc_models() -> list:
    """Имена папок голосовых моделей, отсортированные естественным порядком."""
    if not os.path.isdir(RVC_MODELS_DIR):
        return []
    return sorted(
        (
            name
            for name in os.listdir(RVC_MODELS_DIR)
            if os.path.isdir(os.path.join(RVC_MODELS_DIR, name))
        ),
        key=natural_key,
    )


def read_speakers(model_name: str) -> list[str]:
    """Имена спикеров из speakers.txt; индекс спикера = номер строки."""
    if not model_name:
        return []
    path = os.path.join(RVC_MODELS_DIR, model_name, "speakers.txt")
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            return [line.split("=", 1)[1].strip() for line in f if "=" in line]
    except (OSError, UnicodeDecodeError):
        return []


# Списки моделей во вкладках: обновляются разом после загрузки модели
# и при открытии вкладки «Конвертация».
_MODEL_DROPDOWNS = []


def model_dropdowns() -> list:
    """Все созданные списки голосовых моделей (для вывода обновлений разом)."""
    return list(_MODEL_DROPDOWNS)


def refresh_models() -> list:
    """Обновления для всех списков моделей; подходит как `outputs=model_dropdowns()`."""
    choices = list_rvc_models()
    return [gr.update(choices=choices) for _ in _MODEL_DROPDOWNS]


def model_select() -> gr.Dropdown:
    """Список голосовых моделей; обновляется автоматически (см. `model_dropdowns`)."""
    with gr.Group():
        model = gr.Dropdown(
            label="Голосовая модель", choices=list_rvc_models(), value=None
        )
    _MODEL_DROPDOWNS.append(model)
    return model


def pitch_slider():
    """Слайдер регулировки высоты тона."""
    return gr.Slider(
        minimum=-24,
        maximum=24,
        step=1,
        value=0,
        label="Сдвиг высоты тона",
        info="-12 — на октаву ниже, 12 — на октаву выше",
    )


def resolve_path(item) -> str | None:
    """Путь из gr.File, строки или None. Пустая строка -> None."""
    if item is None:
        return None
    if isinstance(item, str):
        return item.strip() or None
    return getattr(item, "name", None)


def wire_file_or_path(upload_col, path_col, path_box, file_box, upload_btn, enter_btn):
    """Подключает переключение между загрузкой файла и вводом пути.

    Возвращает обработчик enter_btn — его можно продолжить через `.then(...)`.
    """
    upload_btn.click(
        swap_visibility,
        outputs=[upload_col, path_col, path_box, file_box],
        api_name=False,
    )
    enter = enter_btn.click(
        swap_visibility,
        outputs=[path_col, upload_col, path_box, file_box],
        api_name=False,
    )
    upload_btn.click(swap_buttons, outputs=[upload_btn, enter_btn], api_name=False)
    enter_btn.click(swap_buttons, outputs=[enter_btn, upload_btn], api_name=False)
    return enter


def wire_checkbox_visibility(checkbox, target):
    """Подключает переключение видимости target по чекбоксу."""
    checkbox.change(
        lambda v: gr.update(visible=v),
        inputs=checkbox,
        outputs=target,
        api_name=False,
    )


def process_file_upload(file):
    """Путь загруженного аудио для поля «Путь к файлу».

    Само аудио не перезаписываем: .change срабатывает и на программную
    установку значения, поэтому возврат в тот же компонент зацикливает
    загрузку — плеер пересоздаётся по кругу.
    """
    return file


def swap_visibility():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(value=""),
        gr.update(value=None),
    )


def swap_buttons():
    return gr.update(visible=False), gr.update(visible=True)


def list_loaded_audio() -> "dict[str, str]":
    """{отображаемое имя: абсолютный путь} для всех аудио в папке тестов."""
    found = OrderedDict()
    if not os.path.isdir(LOADED_AUDIO_DIR):
        return found
    for name in sorted(os.listdir(LOADED_AUDIO_DIR), key=natural_key):
        path = os.path.join(LOADED_AUDIO_DIR, name)
        if os.path.isfile(path):
            stem = os.path.splitext(name)[0]
            label = stem.replace("_", " ").strip() or name
            found[label] = path
    return found


def refresh_loaded_audio() -> dict:
    """Обновление списка аудио для одиночного дропдауна (возвращаем не список)."""
    return gr.update(choices=list(list_loaded_audio().keys()), value=None)


def loaded_audio_select() -> gr.Dropdown:
    """Список ранее загруженного аудио; обновляется при раскрытии панели."""
    return gr.Dropdown(
        label="Ранее загруженные",
        info="Аудиофайлы, ранее загруженные через интерфейс.",
        choices=list(list_loaded_audio().keys()),
        value=None,
        allow_custom_value=False,
    )


def conversion_settings():
    """Настройки конвертации."""
    with gr.Accordion("Настройки конвертации", open=True):
        with gr.Group():
            f0_method = gr.Dropdown(
                value="hpa-rmvpe",
                label="Метод выделения тона",
                choices=F0_METHODS,
            )
            index_rate = gr.Slider(
                minimum=0,
                maximum=1,
                step=0.1,
                value=0.1,
                label="Влияние индекса",
                info="Влияние .index файла модели на выходное аудио. Чем выше значение, тем ближе в мелких деталях звучание модели к звучанию датасета, на котором она обучалась, но тем больше артефактов в аудио. [По умолчанию: 0,1]",
            )
            volume_envelope = gr.Slider(
                minimum=0,
                maximum=1,
                step=0.05,
                value=0.5,
                label="Баланс громкости",
                info="Влияние громкости модели на громкость выходного аудио. Чем выше значение, тем ближе к оригинальной громкости модели, чем ниже - тем ближе к громкости входного аудио. [По умолчанию: 0,5]",
            )
            protect = gr.Slider(
                minimum=0,
                maximum=0.5,
                step=0.05,
                value=0.4,
                label="Защита согласных",
                info="Защита согласных и звуков дыхания, во избежание артефактов. Может влиять на акцент модели. Значение 0,5 - полная защита. [По умолчанию: 0,4]",
            )
    name_template = filename_template_accordion()
    return {
        "f0_method": f0_method,
        "index_rate": index_rate,
        "protect": protect,
        "volume_envelope": volume_envelope,
        "name_template": name_template,
    }
