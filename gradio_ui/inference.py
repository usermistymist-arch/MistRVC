"""Вкладка «Конвертация»: одиночная и пакетная замена голоса (классический вид)."""

import os
import sys
from datetime import datetime

import gradio as gr

from assets.paths import LOADED_AUDIO_DIR, RVC_OUTPUT_DIR
from gradio_ui.common import (
    INPUT_AUDIO_BUTTONS,
    OUTPUT_AUDIO_BUTTONS,
    OUTPUT_FORMATS,
    audio_waveform_options,
    conversion_settings,
    list_loaded_audio,
    loaded_audio_select,
    model_select,
    pitch_slider,
    process_file_upload,
    read_speakers,
    refresh_loaded_audio,
    resolve_path,
    wire_file_or_path,
)
from gradio_ui.settings import DEFAULT_SETTINGS, update_filename_template
from rvc.inference.cancel import ConversionCancelled

AUDIO_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".webm",
    ".mp4",
)


def _get_speaker_update(model_name: str):
    """Обновление dropdown speaker_id: виден только при двух и более спикерах."""
    names = read_speakers(model_name)
    if len(names) > 1:
        return gr.update(visible=True, choices=names, value=names[0])
    return gr.update(visible=False, value=None)


def _normalized_template(name_template) -> str:
    """Шаблон имени: пустой заменяется дефолтным; сохранённый = использованный."""
    template = (name_template or "").strip()
    template = template or DEFAULT_SETTINGS["infer_name_template"]
    update_filename_template(template)
    return template


def _resolve_speaker(rvc_model, speaker_id) -> tuple[int, str]:
    """ID спикера и его имя: имя из speakers.txt -> номер строки, иначе 0."""
    if speaker_id is None:
        return 0, ""
    if not isinstance(speaker_id, str):
        return int(speaker_id), ""
    names = read_speakers(rvc_model)
    if speaker_id in names:
        return names.index(speaker_id), speaker_id
    return 0, ""


def _unique_batch_dir() -> str:
    """Новая подпапка пакета внутри общей папки вывода; повторы исключены."""
    stamp = datetime.now().strftime("batch_%Y%m%d_%H%M%S")
    target = os.path.join(RVC_OUTPUT_DIR, stamp)
    num = 2
    while os.path.exists(target):
        target = os.path.join(RVC_OUTPUT_DIR, f"{stamp}_{num}")
        num += 1
    return target


def _convert(
    rvc_model,
    input_path,
    f0_method,
    rvc_pitch,
    output_format,
    index_rate,
    protect,
    volume_envelope,
    speaker_id,
    name_template,
    progress=gr.Progress(track_tqdm=True),
):
    from rvc.inference.infer import rvc_infer

    if not rvc_model:
        raise gr.Error("Выберите модель.")
    input_path = (input_path or "").strip()
    if not input_path:
        raise gr.Error("Загрузите аудио или укажите путь к файлу.")
    if not os.path.isfile(input_path):
        raise gr.Error(f"Файл не найден: {input_path}")

    filename_template = _normalized_template(name_template)
    speaker_id_int, speaker_name = _resolve_speaker(rvc_model, speaker_id)

    try:
        return rvc_infer(
            rvc_model=rvc_model,
            input_path=input_path,
            f0_method=f0_method,
            rvc_pitch=rvc_pitch,
            protect=protect,
            index_rate=index_rate,
            volume_envelope=volume_envelope,
            output_format=output_format,
            speaker_id=speaker_id_int,
            speaker_name=speaker_name,
            filename_template=filename_template,
            progress=progress,
        )
    except ConversionCancelled:
        # Запрос устарел: результат не показываем и ошибку не поднимаем —
        # плеер остаётся за новой конвертацией.
        print("[i] Конвертация прервана новым запросом.")
        return gr.update()


def _convert_batch(
    rvc_model,
    dir_input,
    files,
    f0_method,
    rvc_pitch,
    output_format,
    index_rate,
    protect,
    volume_envelope,
    speaker_id,
    name_template,
    progress=gr.Progress(track_tqdm=True),
):
    from rvc.inference.infer import collect_batch_inputs, rvc_batch_infer

    if not rvc_model:
        raise gr.Error("Выберите модель.")
    folder = (dir_input or "").strip()
    if not folder and not files:
        raise gr.Error("Укажите папку с аудио или прикрепите файлы.")
    if folder and not os.path.isdir(folder):
        raise gr.Error(f"Папка не найдена: {folder}")
    if not collect_batch_inputs(folder, files):
        raise gr.Error("Нет аудиофайлов: укажите папку или прикрепите файлы.")

    filename_template = _normalized_template(name_template)
    speaker_id_int, speaker_name = _resolve_speaker(rvc_model, speaker_id)

    output_dir = _unique_batch_dir()
    try:
        summary = rvc_batch_infer(
            rvc_model=rvc_model,
            dir_input=dir_input,
            files=files,
            output_dir=output_dir,
            f0_method=f0_method,
            rvc_pitch=rvc_pitch,
            protect=protect,
            index_rate=index_rate,
            volume_envelope=volume_envelope,
            output_format=output_format,
            speaker_id=speaker_id_int,
            speaker_name=speaker_name,
            filename_template=filename_template,
            progress=progress,
        )
    except ConversionCancelled:
        print("[i] Пакетная конвертация прервана новым запросом.")
        # Отмена до первого файла оставляет пустую папку пакета — убираем.
        # Непустую os.rmdir не тронет: готовые файлы остаются пользователю.
        try:
            os.rmdir(output_dir)
        except OSError:
            pass
        return gr.update()
    results = sorted(
        os.path.join(output_dir, name)
        for name in os.listdir(output_dir)
        if os.path.isfile(os.path.join(output_dir, name))
    )
    if not results:
        raise gr.Error(summary)
    return results


def _save_loaded_audio(file_path):
    """Копирует загруженное аудио в папку тестов и обновляет dropdown."""
    if not file_path or not os.path.isfile(file_path):
        return gr.update(choices=list(list_loaded_audio().keys()), value=None)

    os.makedirs(LOADED_AUDIO_DIR, exist_ok=True)
    filename = os.path.basename(file_path)
    dest = os.path.join(LOADED_AUDIO_DIR, filename)
    try:
        import shutil

        shutil.copy2(file_path, dest)
    except Exception:
        pass  # Ошибка копирования не критична
    return gr.update(choices=list(list_loaded_audio().keys()), value=None)


def _save_batch_loaded_audio(files):
    """Копирует аудио из пакетной загрузки в папку тестов и обновляет dropdown."""
    if files:
        os.makedirs(LOADED_AUDIO_DIR, exist_ok=True)
        import shutil

        for item in files:
            path = resolve_path(item)
            if (
                path
                and os.path.isfile(path)
                and path.lower().endswith(AUDIO_EXTENSIONS)
            ):
                try:
                    shutil.copy2(
                        path, os.path.join(LOADED_AUDIO_DIR, os.path.basename(path))
                    )
                except Exception:
                    pass  # Ошибка копирования не критична
    return gr.update(choices=list(list_loaded_audio().keys()), value=None)


def _pick_loaded_audio(label):
    """Возвращает путь по выбранному имени в dropdown."""
    if not label:
        return ""
    loaded_audios = list_loaded_audio()
    return loaded_audios.get(label, "")


def _model_pitch_column():
    """Колонка «модель + спикер + питч»; общая для одиночной и пакетной вкладок."""
    with gr.Column(scale=1):
        with gr.Column(variant="panel"):
            with gr.Group():
                rvc_model = model_select()

                speaker_id = gr.Dropdown(
                    choices=[0],
                    value=0,
                    label="Спикер",
                    visible=False,
                )

            with gr.Group():
                rvc_pitch = pitch_slider()

        rvc_model.change(
            fn=_get_speaker_update,
            inputs=rvc_model,
            outputs=speaker_id,
            api_name=False,
        )
    return rvc_model, speaker_id, rvc_pitch


def _single_conversion_tab():
    with gr.Row():
        rvc_model, speaker_id, rvc_pitch = _model_pitch_column()

        with gr.Column(scale=2, variant="panel"):
            with gr.Column() as upload_file:
                local_file = gr.Audio(
                    label="Входное аудио",
                    type="filepath",
                    buttons=INPUT_AUDIO_BUTTONS,
                    waveform_options=audio_waveform_options(),
                )

            with gr.Column(visible=False) as enter_local_file:
                song_input = gr.Textbox(
                    label="Путь к файлу:",
                    info="Введите полный путь к файлу.",
                )
                loaded_audio_dropdown = loaded_audio_select()

            with gr.Column():
                show_upload_button = gr.Button(
                    value="Загрузить файл с устройства",
                    visible=False,
                )
                show_enter_button = gr.Button(
                    value="Ввести путь или выбрать из ранее загруженных"
                )

    with gr.Group(), gr.Row(equal_height=True):
        generate_btn = gr.Button(
            value="Конвертировать",
            variant="primary",
            scale=2,
        )
        converted_voice = gr.Audio(
            label="Выходное аудио",
            interactive=False,
            scale=9,
            buttons=OUTPUT_AUDIO_BUTTONS,
            waveform_options=audio_waveform_options(),
        )
        with gr.Column(min_width=160):
            output_format = gr.Dropdown(
                value="flac",
                label="Формат файла",
                choices=OUTPUT_FORMATS,
            )

    settings = conversion_settings()

    # Загрузка файлов
    local_file.change(
        process_file_upload,
        inputs=local_file,
        outputs=[song_input],
        api_name=False,
    )
    local_file.change(
        _save_loaded_audio,
        inputs=local_file,
        outputs=[loaded_audio_dropdown],
        api_name=False,
    )
    # .select, а не .change: программный сброс списка (value=None после
    # загрузки файла) не должен затирать путь только что загруженного аудио.
    loaded_audio_dropdown.select(
        _pick_loaded_audio,
        inputs=[loaded_audio_dropdown],
        outputs=[song_input],
        api_name=False,
    )

    # Переключение между загрузкой и вводом пути
    wire_file_or_path(
        upload_file,
        enter_local_file,
        song_input,
        local_file,
        show_upload_button,
        show_enter_button,
    ).then(
        refresh_loaded_audio,
        outputs=[loaded_audio_dropdown],
        api_name=False,
    )

    # Запуск процесса преобразования
    generate_btn.click(
        _convert,
        inputs=[
            rvc_model,
            song_input,
            settings["f0_method"],
            rvc_pitch,
            output_format,
            settings["index_rate"],
            settings["protect"],
            settings["volume_envelope"],
            speaker_id,
            settings["name_template"],
        ],
        outputs=[converted_voice],
        # Без лимита конкурентности: повторное нажатие стартует сразу и
        # обрывает предыдущий запрос, а не ждёт его в очереди.
        concurrency_limit=None,
    )
    return loaded_audio_dropdown


def _batch_conversion_tab():
    with gr.Row():
        rvc_model, speaker_id, rvc_pitch = _model_pitch_column()

        with gr.Column(scale=2, variant="panel"):
            dir_input = gr.Textbox(
                label="Папка с аудио:",
                info="Введите полный путь к папке с аудиофайлами.",
            )
            batch_files = gr.File(
                label="…или прикрепите файлы", file_count="multiple", height=180
            )

    with gr.Group(), gr.Row(equal_height=True):
        batch_btn = gr.Button(
            value="Конвертировать пакет",
            variant="primary",
            scale=2,
        )
        batch_result = gr.File(
            label="Результат",
            file_count="multiple",
            height=190,
            interactive=False,
            scale=9,
        )
        with gr.Column(min_width=160):
            output_format = gr.Dropdown(
                value="flac",
                label="Формат файла",
                choices=OUTPUT_FORMATS,
            )

    settings = conversion_settings()

    batch_btn.click(
        _convert_batch,
        inputs=[
            rvc_model,
            dir_input,
            batch_files,
            settings["f0_method"],
            rvc_pitch,
            output_format,
            settings["index_rate"],
            settings["protect"],
            settings["volume_envelope"],
            speaker_id,
            settings["name_template"],
        ],
        outputs=[batch_result],
        # То же: новый пакет обрывает идущий (и одиночную конвертацию тоже).
        concurrency_limit=None,
    )
    return batch_files


def conversion_tab():
    from gradio_ui.models import models_tab

    with gr.Tab("Одиночная конвертация"):
        loaded_audio_dropdown = _single_conversion_tab()
    with gr.Tab("Пакетная конвертация"):
        batch_files = _batch_conversion_tab()
    with gr.Tab("Модели"):
        models_tab("--offline" in sys.argv)

    # Аудио, загруженные в пакетной вкладке, попадают в общий список
    # «Ранее загруженные» одиночной конвертации.
    batch_files.change(
        _save_batch_loaded_audio,
        inputs=batch_files,
        outputs=loaded_audio_dropdown,
        api_name=False,
    )
