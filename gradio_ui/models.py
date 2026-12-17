"""Вкладка «Модели»: загрузка RVC-моделей."""

import os

import gradio as gr

from gradio_ui.common import (
    model_dropdowns,
    refresh_models,
    resolve_path,
    wire_file_or_path,
)


def _download_from_url(url, dir_name, progress=gr.Progress()):
    from rvc.inference.modules.model_manager import download_from_url

    url = (url or "").strip()
    dir_name = (dir_name or "").strip()
    if not url:
        raise gr.Error("Вставьте ссылку на ZIP-архив.")
    if not dir_name:
        raise gr.Error("Укажите имя модели.")
    return download_from_url(url, dir_name, progress=progress)


def _upload_zip(zip_file, dir_name, progress=gr.Progress()):
    from rvc.inference.modules.model_manager import upload_zip_file

    dir_name = (dir_name or "").strip()
    if zip_file is None:
        raise gr.Error("Прикрепите ZIP-файл.")
    if not dir_name:
        raise gr.Error("Укажите имя модели.")
    return upload_zip_file(zip_file, dir_name, progress=progress)


def _autofill_name(file_obj, current_name):
    """Подставляет имя файла без расширения, если поле имени пустое."""
    if (current_name or "").strip():
        return gr.update()
    path = resolve_path(file_obj)
    if not path:
        return gr.update()
    stem = os.path.splitext(os.path.basename(path))[0].strip()
    return stem or gr.update()


def _upload_files_with_paths(
    pth_file,
    pth_path,
    index_file,
    index_path,
    speakers_file,
    speakers_path,
    dir_name,
    progress=gr.Progress(),
):
    import types

    from rvc.inference.modules.model_manager import upload_separate_files

    # Создаём обёртки для совместимости с upload_separate_files (ожидает .name)
    def wrap_path(file_obj, path_str):
        resolved = resolve_path(path_str)
        if resolved:
            if not os.path.isfile(resolved):
                raise gr.Error(f"Файл не найден: {resolved}")
            return types.SimpleNamespace(name=resolved)
        return file_obj

    pth_final = wrap_path(pth_file, pth_path)
    index_final = wrap_path(index_file, index_path)
    speakers_final = wrap_path(speakers_file, speakers_path)

    if not pth_final:
        raise gr.Error("Файл .pth обязателен: прикрепите его или укажите путь.")
    if not (dir_name or "").strip():
        raise gr.Error("Укажите имя модели.")

    return upload_separate_files(
        pth_final, index_final, speakers_final, dir_name, progress=progress
    )


def models_tab(offline: bool):
    gr.Markdown(
        "Список голосовых моделей обновляется сам при открытии вкладки «Конвертация»."
    )

    if not offline:
        with gr.Accordion("По ссылке (ZIP)", open=True):
            gr.Markdown(
                "HuggingFace · Pixeldrain · Google Drive · Mega · Яндекс Диск · Dropbox"
            )
            with gr.Row():
                zip_link = gr.Textbox(label="Ссылка", scale=3)
                url_name = gr.Textbox(label="Имя модели", scale=2)
            url_btn = gr.Button("Скачать", variant="primary")

    with gr.Accordion("ZIP-файл", open=False):
        zip_file = gr.File(
            label="ZIP", file_types=[".zip"], file_count="single", scale=3
        )
        zip_name = gr.Textbox(label="Имя модели", scale=2)
        zip_btn = gr.Button("Загрузить", variant="primary")

    with gr.Accordion("Раздельно .pth, .index, speakers.txt", open=False):
        gr.Markdown("Файл speakers.txt опционален, нужен лишь мультиспикерным моделям.")
        with gr.Row():
            with gr.Column():
                with gr.Column() as pth_upload:
                    pth_file = gr.File(
                        label=".pth", file_types=[".pth"], file_count="single"
                    )
                with gr.Column(visible=False) as pth_enter:
                    pth_path = gr.Textbox(
                        label="Путь к .pth:",
                        info="Введите полный путь к файлу .pth",
                    )
                with gr.Row():
                    pth_show_upload = gr.Button(
                        value="Загрузить .pth", visible=False, scale=1
                    )
                    pth_show_enter = gr.Button(value="Ввести путь к .pth", scale=1)
            with gr.Column():
                with gr.Column() as index_upload:
                    index_file = gr.File(
                        label=".index", file_types=[".index"], file_count="single"
                    )
                with gr.Column(visible=False) as index_enter:
                    index_path = gr.Textbox(
                        label="Путь к .index:",
                        info="Введите полный путь к файлу .index",
                    )
                with gr.Row():
                    index_show_upload = gr.Button(
                        value="Загрузить .index", visible=False, scale=1
                    )
                    index_show_enter = gr.Button(value="Ввести путь к .index", scale=1)
            with gr.Column():
                with gr.Column() as speakers_upload:
                    speakers_file = gr.File(
                        label="speakers.txt",
                        file_types=[".txt"],
                        file_count="single",
                    )
                with gr.Column(visible=False) as speakers_enter:
                    speakers_path = gr.Textbox(
                        label="Путь к speakers.txt:",
                        info="Введите полный путь к файлу speakers.txt",
                    )
                with gr.Row():
                    speakers_show_upload = gr.Button(
                        value="Загрузить speakers.txt", visible=False, scale=1
                    )
                    speakers_show_enter = gr.Button(
                        value="Ввести путь к speakers.txt", scale=1
                    )
        files_name = gr.Textbox(label="Имя модели")
        files_btn = gr.Button("Загрузить", variant="primary")

    # Показываем результат после всех полей и кнопок, чтобы его не путали с URL.
    message = gr.Textbox(label="Результат", interactive=False)

    if not offline:
        url_btn.click(
            _download_from_url, inputs=[zip_link, url_name], outputs=message
        ).then(
            refresh_models,
            outputs=model_dropdowns(),
            api_name=False,
        )
    zip_btn.click(_upload_zip, inputs=[zip_file, zip_name], outputs=message).then(
        refresh_models,
        outputs=model_dropdowns(),
        api_name=False,
    )
    zip_file.upload(
        _autofill_name,
        inputs=[zip_file, zip_name],
        outputs=zip_name,
        api_name=False,
    )
    pth_file.upload(
        _autofill_name,
        inputs=[pth_file, files_name],
        outputs=files_name,
        api_name=False,
    )
    pth_path.blur(
        _autofill_name,
        inputs=[pth_path, files_name],
        outputs=files_name,
        api_name=False,
    )
    pth_path.submit(
        _autofill_name,
        inputs=[pth_path, files_name],
        outputs=files_name,
        api_name=False,
    )

    # Переключение видимости для .pth
    wire_file_or_path(
        pth_upload, pth_enter, pth_path, pth_file, pth_show_upload, pth_show_enter
    )

    # Переключение видимости для .index
    wire_file_or_path(
        index_upload,
        index_enter,
        index_path,
        index_file,
        index_show_upload,
        index_show_enter,
    )

    # Переключение видимости для speakers.txt
    wire_file_or_path(
        speakers_upload,
        speakers_enter,
        speakers_path,
        speakers_file,
        speakers_show_upload,
        speakers_show_enter,
    )

    files_btn.click(
        _upload_files_with_paths,
        inputs=[
            pth_file,
            pth_path,
            index_file,
            index_path,
            speakers_file,
            speakers_path,
            files_name,
        ],
        outputs=message,
    ).then(
        refresh_models,
        outputs=model_dropdowns(),
        api_name=False,
    )
