import os
import re
import time
import zipfile

import requests
from tqdm import tqdm

from assets.paths import EMBEDDERS_DIR, PREDICTORS_DIR, PRETRAINS_DIR
from assets.pretrains import BASE_URL as PRETRAINS_BASE_URL
from assets.pretrains import (
    PRETRAINS,
    pretrain_files,
    pretrain_rates,
    rate_label,
)

PREDICTORS = (
    "https://huggingface.co/user-misty-mist/MistRVC_resources/resolve/main/predictors/"
)
EMBEDDERS = "https://huggingface.co/user-misty-mist/MistRVC_resources/resolve/main/embedders/pytorch/"


# Создаем папки, если их нет
os.makedirs(PREDICTORS_DIR, exist_ok=True)
os.makedirs(EMBEDDERS_DIR, exist_ok=True)
os.makedirs(PRETRAINS_DIR, exist_ok=True)


def is_valid_checkpoint(path) -> bool:
    """Проверяет, что файл — целый zip-архив чекпоинта PyTorch.

    Читает только центральный каталог zip (последние килобайты), а не весь
    файл, поэтому проверка мгновенная даже на сотнях мегабайт. Ловит ровно
    тот случай, на котором падает torch.load: «failed finding central
    directory» — оборванную закачку или страницу ошибки вместо весов.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            return any(name.endswith("data.pkl") for name in archive.namelist())
    except Exception:
        return False


def dl_model(link, model_name, dir_name):
    file_path = os.path.join(dir_name, model_name)
    if os.path.exists(file_path):
        if is_valid_checkpoint(file_path):
            return  # Файл на месте и читается — качать не нужно.
        print(f"[!] {model_name} повреждён, скачиваю заново…")
        os.remove(file_path)

    # Качаем в .part и подменяем целевой файл только после проверки: иначе
    # обрыв связи оставляет битый файл, который потом считается установленным.
    tmp_path = file_path + ".part"
    r = requests.get(f"{link}{model_name}", stream=True, timeout=(15, 60))
    r.raise_for_status()

    # content-length описывает сжатое тело: при gzip размеры не сравнимы.
    total_size = int(r.headers.get("content-length", 0))
    if r.headers.get("content-encoding", "identity").lower() != "identity":
        total_size = 0
    try:
        with (
            open(tmp_path, "wb") as f,
            tqdm(
                desc=f"Установка {model_name}",
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar,
        ):
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                bar.update(len(chunk))

        downloaded = os.path.getsize(tmp_path)
        if total_size and downloaded != total_size:
            raise OSError(f"скачано {downloaded} из {total_size} байт")
        if not is_valid_checkpoint(tmp_path):
            raise OSError("файл не читается как чекпоинт PyTorch")
        os.replace(tmp_path, file_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def check_and_install_models():
    try:
        for model in ["rmvpe.pt", "hpa-rmvpe.pt"]:
            dl_model(PREDICTORS, model, PREDICTORS_DIR)

        for model in [
            # "hubert_base.pt",
            "contentvec_base.pt",
            # "korean_hubert_base.pt",
            # "chinese_hubert_base.pt",
            # "japanese_hubert_base.pt",
            # "portuguese_hubert_base.pt"
        ]:
            dl_model(EMBEDDERS, model, EMBEDDERS_DIR)
    except Exception as e:
        print(f"Ошибка при загрузке модели: {e}")


def download_with_progress(url, path, attempts=5):
    """Качает файл, отдавая строки прогресса. Обрыв — докачка с места обрыва.

    Качает в .part; при обрыве повторный запрос с Range продолжает файл
    с уже записанного места. Целевой файл появляется только целым.
    """
    tmp_path = path + ".part"
    done, total = 0, 0
    try:
        for attempt in range(1, attempts + 1):
            done = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            try:
                response = requests.get(
                    url, stream=True, timeout=(15, 60), headers=headers
                )
                if response.status_code == 416 and done:
                    # .part уже полного размера — доотдавать нечего.
                    break
                if response.status_code not in (200, 206):
                    raise ValueError(
                        f"Не удалось скачать {url}: HTTP {response.status_code}"
                    )
                # content-length описывает сжатое тело: при gzip размеры не сравнимы.
                length = int(response.headers.get("content-length", 0))
                if (
                    response.headers.get("content-encoding", "identity").lower()
                    != "identity"
                ):
                    length = 0
                if response.status_code == 206:
                    mode = "ab"  # сервер отдал остаток — дописываем
                    total = done + length if length else 0
                else:
                    # Range проигнорирован — качаем с нуля.
                    mode, done, total = "wb", 0, length
                last_shown = done * 100 // total if total else -1
                with open(tmp_path, mode) as out:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        out.write(chunk)
                        done += len(chunk)
                        if total:
                            percent = done * 100 // total
                            if percent >= last_shown + 5:
                                last_shown = percent
                                # "\r" — метка живой строки: журнал обновляет её на месте.
                                yield (
                                    f"\r  {os.path.basename(path)}: {percent}% "
                                    f"({done // 1024 // 1024}/{total // 1024 // 1024} МБ)"
                                )
                if total and done != total:
                    raise OSError(f"скачано {done} из {total} байт")
                break  # тело дочитано целиком
            except (requests.RequestException, OSError) as error:
                if attempt == attempts:
                    raise
                pause = min(10, 2 * attempt)
                yield (
                    f"  [!] Обрыв связи ({error.__class__.__name__}), "
                    f"докачка с {done // 1024 // 1024} МБ через {pause} с "
                    f"(попытка {attempt + 1}/{attempts})…"
                )
                time.sleep(pause)
        if not is_valid_checkpoint(tmp_path):
            raise OSError("файл не читается как чекпоинт PyTorch")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    yield f"  {os.path.basename(path)} ({done // 1024 // 1024} МБ)"


def ensure_pretrains(choice, sample_rate):
    """Скачивает претрейн при необходимости.

    Генератор: отдаёт строки для журнала, возвращает (путь G, путь D).
    Вызывать через `g, d = yield from ensure_pretrains(...)`.
    """
    rate = rate_label(sample_rate)
    if choice not in PRETRAINS:
        raise ValueError(f"Неизвестный претрейн «{choice}».")
    files = pretrain_files(choice, sample_rate)
    if files is None:
        rates = ", ".join(pretrain_rates(choice))
        raise ValueError(f"Претрейн «{choice}» доступен только для {rates}.")

    d_file, g_file = files
    safe_name = re.sub(r"[^\w\-.]", "_", choice)
    paths = {}
    for kind, remote_file in (("D", d_file), ("G", g_file)):
        local_path = os.path.join(PRETRAINS_DIR, f"{safe_name}_{rate}_{kind}.pth")
        if os.path.isfile(local_path) and not is_valid_checkpoint(local_path):
            yield f"  [!] {os.path.basename(local_path)} повреждён — скачиваю заново…"
            os.remove(local_path)
        if os.path.isfile(local_path):
            yield f"  {os.path.basename(local_path)} уже установлен"
        else:
            if remote_file.startswith(("http://", "https://")):
                remote = remote_file
            else:
                remote = f"{PRETRAINS_BASE_URL}{rate}/{remote_file}"
            yield f"Загрузка {choice} ({rate}, {kind})…"
            yield from download_with_progress(remote, local_path)
        paths[kind] = local_path
    return paths["G"], paths["D"]


if __name__ == "__main__":
    check_and_install_models()
