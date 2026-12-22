import urllib.request
import zipfile
from urllib.parse import urlparse

import gradio as gr
import requests


# Универсальная функция для скачивания файла с разных источников
def download_file(url, zip_name, progress=gr.Progress(track_tqdm=True)):
    try:
        parsed_url = urlparse(url)
        hostname = parsed_url.hostname
        if hostname == "drive.google.com":
            download_from_google_drive(url, zip_name, progress)
        elif hostname == "huggingface.co":
            download_from_huggingface(url, zip_name, progress)
        elif hostname == "pixeldrain.com":
            download_from_pixeldrain(url, zip_name, progress)
        elif hostname == "mega.nz":
            download_from_mega(url, zip_name, progress)
        elif hostname in {"disk.yandex.ru", "yadi.sk"}:
            download_from_yandex(url, zip_name, progress)
        elif hostname in ("www.dropbox.com", "dropbox.com"):
            download_from_dropbox(url, zip_name, progress)
        else:
            raise ValueError(f"Неподдерживаемый источник: {url}")
    except Exception as e:
        raise gr.Error(f"Ошибка при скачивании: {e!s}")


def _validate_zip(zip_path, source_name):
    """Проверяет, что скачанный файл — валидный ZIP, а не HTML-страница ошибки."""
    with open(zip_path, "rb") as f:
        magic = f.read(4)
    if magic != b"PK\x03\x04":
        raise ValueError(
            f"Скачанный файл не является ZIP-архивом (magic: {magic!r}). "
            f"Возможно, {source_name} вернул страницу ошибки или капчу."
        )
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.testzip()
    except zipfile.BadZipFile as e:
        raise ValueError(f"Файл повреждён или не является ZIP: {e}")


# Скачивание файла с Google Drive
def download_from_google_drive(url, zip_name, progress):
    import gdown

    progress(0.5, desc="[~] Загрузка модели с Google Drive...")
    file_id = (
        url.split("file/d/")[1].split("/")[0]
        if "file/d/" in url
        else url.split("id=")[1].split("&")[0]
    )
    result = gdown.download(id=file_id, output=str(zip_name), quiet=False)
    if not result:
        raise ValueError(
            "gdown не смог скачать файл. Проверьте, что файл доступен "
            "в режиме 'Anyone with the link'."
        )
    _validate_zip(zip_name, "Google Drive")


# Скачивание файла с HuggingFace
def download_from_huggingface(url, zip_name, progress):
    progress(0.5, desc="[~] Загрузка модели с HuggingFace...")
    urllib.request.urlretrieve(url, zip_name)
    _validate_zip(zip_name, "HuggingFace")


# Скачивание файла с Pixeldrain
def download_from_pixeldrain(url, zip_name, progress):
    progress(0.5, desc="[~] Загрузка модели с Pixeldrain...")
    file_id = url.split("pixeldrain.com/u/")[1]
    response = requests.get(f"https://pixeldrain.com/api/file/{file_id}")
    if response.status_code != 200:
        raise ValueError(
            f"Pixeldrain вернул статус {response.status_code}. "
            f"Возможно, файл удалён или требуется капча."
        )
    content_type = response.headers.get("Content-Type", "")
    if "text/html" in content_type:
        raise ValueError(
            f"Pixeldrain вернул HTML-страницу (Content-Type: {content_type}). "
            f"Возможно, файл требует капчи или недоступен."
        )
    with open(zip_name, "wb") as f:
        f.write(response.content)
    _validate_zip(zip_name, "Pixeldrain")


# Скачивание файла с Mega
def download_from_mega(url, zip_name, progress):
    from mega import Mega

    progress(0.5, desc="[~] Загрузка модели с Mega...")
    m = Mega()
    m.download_url(url, dest_filename=str(zip_name))
    _validate_zip(zip_name, "Mega")


# Скачивание Яндекс Диска
def download_from_yandex(url, zip_name, progress):
    progress(0.5, desc="[~] Загрузка модели с Яндекс Диска...")
    yandex_public_key = f"download?public_key={url}"  # Формируем публичный ключ
    yandex_api_url = (
        f"https://cloud-api.yandex.net/v1/disk/public/resources/{yandex_public_key}"
    )
    response = requests.get(yandex_api_url)
    if response.status_code == 200:
        download_link = response.json().get("href")  # Получаем ссылку на скачивание
        urllib.request.urlretrieve(download_link, zip_name)
        _validate_zip(zip_name, "Яндекс Диск")
    else:
        # Обработка ошибки при получении ссылки на Яндекс Диск
        raise gr.Error(
            f"Ошибка при получении ссылки с Яндекс Диска: {response.status_code}"
        )


# Скачивание с Dropbox
def download_from_dropbox(url, zip_name, progress):
    progress(0.5, desc="[~] Загрузка модели с Dropbox...")
    # Преобразование стандартной ссылки в прямую для скачивания
    if "?dl=0" in url:
        url = url.replace("?dl=0", "?dl=1")
    elif "?dl=1" not in url:
        url += "?dl=1" if "?" not in url else "&dl=1"
    urllib.request.urlretrieve(url, zip_name)
    _validate_zip(zip_name, "Dropbox")
