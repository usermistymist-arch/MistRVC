import logging
import os
import sys
import traceback
import warnings
from typing import Any

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

import torch

from gradio_ui.settings import DEFAULT_SETTINGS, load_settings

# Configuring the environment and logging
os.environ["TF_ENABLE_ONEDNN_OPTS"] = (
    "0"  # TensorFlow сам не используется, но подтягивается TensorBoard'ом
)
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # Disabling Gradio analytics
logging.basicConfig(level=logging.WARNING)  # Disable all logs, except WARNING and above
warnings.filterwarnings("ignore")  # Disable all warnings

if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

import gradio as gr

from assets.model_installer import check_and_install_models
from assets.notebook_check import colab_check, kaggle_check
from assets.paths import UVR_MODELS_DIR, UVR_OUTPUT_DIR
from assets.update_check import REPO_URL, check_for_updates
from assets.version import __version__, __version_info__
from gradio_ui.cheats import style_slot
from gradio_ui.common import model_dropdowns, refresh_models
from gradio_ui.inference import conversion_tab
from gradio_ui.jobs import watch_job
from gradio_ui.tools import tools_tab
from gradio_ui.training import training_tab

# Constants
DEFAULT_SERVER_NAME = "127.0.0.1"
DEFAULT_PORT = 4000
MAX_PORT_ATTEMPTS = 10

APP_CSS = """
footer{display:none !important}
.gradio-container{width:100% !important;max-width:1400px !important;margin:0 auto !important}
.app-header{text-align:center !important}
.tab-container{justify-content:center !important}
@media (max-width:768px){
.tab-container{justify-content:flex-start !important;overflow-x:auto !important;max-width:100% !important}
.tab-container>button{flex-shrink:0 !important}
}
.update-banner{background:#fff3cd;border:1px solid #ffc107;color:#664d03;border-radius:8px;padding:10px 14px;margin:0 0 12px;text-align:center;font-size:14px}
.update-banner a{color:#664d03;font-weight:600;text-decoration:underline}
"""

SCROLL_TOP_JS = """() => {
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";
    let touched = false;
    const mark = () => { touched = true; };
    window.addEventListener("pointerdown", mark, { once: true, capture: true });
    window.addEventListener("keydown", mark, { once: true, capture: true });
    const toTop = () => {
        if (touched) return;
        const ae = document.activeElement;
        if (ae && ae !== document.body && typeof ae.blur === "function") ae.blur();
        window.scrollTo(0, 0);
    };
    toTop();
    [50, 150, 400, 900, 1500].forEach((t) => setTimeout(toTop, t));
}"""

RUN_FROM_JUPYTER_NOTEBOOKS = colab_check() or kaggle_check()


def check_uvr() -> tuple[str, str, str, Any]:
    """Проверяет, доступен ли встроенный PolUVR (разделение аудио)."""
    try:
        from gradio_ui.uvr import uvr_tab

        return "PolUVR", "", "", uvr_tab
    except Exception:
        return (
            "PolUVR (!)",
            "PolUVR недоступен: не установлен PolUVR или его зависимости.",
            traceback.format_exc(),
            None,
        )


uvr_title, uvr_message, uvr_error, uvr_ui = check_uvr()


def is_offline_mode() -> bool:
    return "--offline" in sys.argv


def get_title() -> str:
    """Формирует заголовок окна с версией."""
    base_title = f"MistRVC v{__version__}"
    if is_offline_mode():
        return f"{base_title} (offline)"
    return base_title


# Gradio Interface

# Загружаем настройки и получаем цвет
settings = load_settings()
theme_color = settings.get("theme_color", DEFAULT_SETTINGS["theme_color"])

# Проверка обновлений форка при запуске (в оффлайне пропускается).
_new_version = None if is_offline_mode() else check_for_updates()

with gr.Blocks(
    title=get_title(),
    css=APP_CSS,
    js=SCROLL_TOP_JS,
    theme=gr.themes.Soft(
        primary_hue=theme_color,
        secondary_hue="slate",
        neutral_hue="neutral",
        spacing_size="sm",
        radius_size="lg",
    ),
) as MistRVC:
    # Слот под CSS чит-кодов: создаётся до вкладок, чтобы события могли его обновлять.
    style_slot()
    if _new_version:
        gr.HTML(
            "<div class='update-banner'>"
            f"⚠️ Вышла новая версия MistRVC: <b>v{_new_version}</b> "
            f"(у вас v{__version__}). "
            f"<a href='{REPO_URL}' target='_blank'>Открыть репозиторий</a>"
            "</div>"
        )
    with gr.Tab("Конвертация") as conversion_tab_ui:
        conversion_tab()
    # список обновляем при каждом открытии вкладки, а не только кнопкой.
    conversion_tab_ui.select(refresh_models, outputs=model_dropdowns(), api_name=False)

    # Обучение только при наличии CUDA
    training_log = None
    if torch.cuda.is_available():
        with gr.Tab("Обучение"):
            training_log = training_tab()

    with gr.Tab(uvr_title):
        if uvr_ui is not None:
            uvr_ui(UVR_MODELS_DIR, UVR_OUTPUT_DIR)
        else:
            gr.HTML(f"<center><h2>{uvr_message}</h2></center>")
            gr.Code(
                value=uvr_error, language="python", interactive=False, show_label=False
            )

    with gr.Tab("Инструменты"):
        tools_tab()

    with gr.Tab("Настройки"):
        from gradio_ui.settings import settings_tab

        settings_tab()

    # При открытии/переоткрытии страницы подключаем журнал к идущей задаче:
    # вывод процесса читает фоновый поток и переживает обрыв соединения.
    if training_log is not None:
        MistRVC.load(
            watch_job,
            outputs=training_log,
            concurrency_limit=None,
            api_name=False,
        )


def launch_gradio(server_name: str, server_port: int) -> None:
    MistRVC.launch(
        favicon_path="assets/logo.ico",
        inbrowser=not RUN_FROM_JUPYTER_NOTEBOOKS,
        share=RUN_FROM_JUPYTER_NOTEBOOKS and ("--no-share" not in sys.argv),
        quiet=RUN_FROM_JUPYTER_NOTEBOOKS,
        server_name=server_name,
        server_port=server_port,
        show_error=True,
        debug=True,
    )


def get_value_from_args(key: str, default: Any = None) -> Any:
    if key in sys.argv:
        index = sys.argv.index(key) + 1
        if index < len(sys.argv):
            return sys.argv[index]
    return default


if __name__ == "__main__":
    print(
        "Среда запуска: ",
        "Jupyter Notebook" if RUN_FROM_JUPYTER_NOTEBOOKS else "LocalHost",
    )

    # Красивый вывод версии: ширина рамки подстраивается под содержимое
    banner_lines = [f"MistRVC v{__version__}"]
    if __version_info__["is_prerelease"]:
        banner_lines.append("[!] Pre-release версия")
    banner_width = max(len(line) for line in banner_lines) + 4
    print(f"\n╔{'═' * banner_width}╗")
    for banner_line in banner_lines:
        print(f"║{banner_line:^{banner_width}}║")
    print(f"╚{'═' * banner_width}╝\n")

    if _new_version:
        print(
            f"[!] Доступна новая версия MistRVC: v{_new_version} "
            f"(у вас v{__version__}). {REPO_URL}"
        )

    if uvr_ui is None:
        print("[!] PolUVR: импорт не удался, вкладка PolUVR будет отключена!")

    print("Запуск интерфейса MistRVC. Подождите...")
    if is_offline_mode():
        # В оффлайне сети заведомо нет: проверка только сыпала бы ошибками загрузки.
        print("Оффлайн-режим: проверка и загрузка моделей пропущены.")
    else:
        check_and_install_models()  # Checking and installing models

    port = int(get_value_from_args("--port", DEFAULT_PORT))
    server = get_value_from_args("--server-name", DEFAULT_SERVER_NAME)

    for _ in range(MAX_PORT_ATTEMPTS):
        try:
            launch_gradio(server, port)
            break
        except OSError:
            print(
                f"Не удалось запустить на порту {port}, повторите попытку на порту {port - 1}..."
            )
            port -= 1
        except Exception as error:
            print(f"Произошла ошибка при запуске Gradio: {error}")
            break
