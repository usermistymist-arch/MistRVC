import _thread
import logging
import os
import sys
import threading
import time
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

# Gradio печатает полный трейсбек даже для gr.Error — ожидаемых ошибок с
# понятным сообщением. Глушим только их: неожиданные исключения по-прежнему
# печатаются целиком, это важная диагностика.
_orig_print_exc = traceback.print_exc


def _quiet_print_exc(*args, **kwargs):
    if isinstance(sys.exc_info()[1], gr.Error):
        return
    return _orig_print_exc(*args, **kwargs)


traceback.print_exc = _quiet_print_exc

from assets.model_installer import check_and_install_models
from assets.notebook_check import colab_check, kaggle_check
from assets.paths import PROJECT_ROOT, UVR_MODELS_DIR, UVR_OUTPUT_DIR
from assets.update_check import check_for_updates
from assets.version import __version__, __version_info__
from gradio_ui.cheats import style_slot
from gradio_ui.common import model_dropdowns, refresh_models
from gradio_ui.inference import conversion_tab
from gradio_ui.jobs import busy, stop_task, watch_job
from gradio_ui.tools import tools_tab
from gradio_ui.training import refresh_trained_models, training_tab


def _check_gradio_version() -> None:
    """Gradio в окружении должен быть того же мажора, что в requirements.txt.

    Самообновление меняет только файлы проекта: зависимости остаются старыми,
    и после смены мажора компоненты падают с TypeError без внятной причины.
    """
    requirements = os.path.join(PROJECT_ROOT, "requirements.txt")
    pin = ""
    try:
        with open(requirements, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("gradio=="):
                    pin = line.strip().split("==", 1)[1]
                    break
    except OSError:
        return
    installed = gr.__version__
    if not pin or installed.split(".")[0] == pin.split(".")[0]:
        return
    if colab_check() or kaggle_check():
        hint = "перезапустите ячейку установки в ноутбуке"
    elif sys.platform == "win32":
        hint = "запустите install-MistRVC.bat"
    else:
        hint = "запустите ./install-MistRVC.sh"
    print(
        f"[X] Установлен Gradio {installed}, проекту нужен {pin}: {hint}, "
        "затем снова лаунчер.",
        flush=True,
    )
    sys.exit(1)


_check_gradio_version()

# Constants
DEFAULT_SERVER_NAME = "127.0.0.1"
DEFAULT_PORT = 4000
MAX_PORT_ATTEMPTS = 10
RESTART_EXIT_CODE = 42  # лаунчер перезапускает приложение при этом коде выхода

APP_CSS = """
footer{display:none !important}
html,body{overflow-anchor:none !important}
.gradio-container{width:100% !important;max-width:1400px !important;margin:0 auto !important}
.app-header{text-align:center !important}
.tab-container{justify-content:center !important}
@media (max-width:768px){
.tab-container{justify-content:flex-start !important;overflow-x:auto !important;max-width:100% !important}
.tab-container>button{flex-shrink:0 !important}
}
/* Gradio 6 рисует info чекбокса под ним (в 5.x был над). Переворачиваем
   порядок детей блока: описание сверху, чекбокс под ним — как раньше. */
div:has(> .checkbox-container):has(> .info-text){display:flex !important;flex-direction:column-reverse !important}
.update-banner{background:#fff3cd;border:1px solid #ffc107;color:#664d03;border-radius:8px;padding:10px 14px;margin:0 0 12px;text-align:center;font-size:14px}
.update-banner,.update-banner b,.update-banner strong,.update-banner a{color:#664d03 !important}
"""

SCROLL_TOP_JS = """() => {
    if ("scrollRestoration" in history) history.scrollRestoration = "manual";

    // Окно принудительного удержания верха. Пока пользователь не трогал страницу,
    // каждый кадр возвращаем её наверх: это переживает и поздний монтаж
    // компонентов Gradio, и автофокус поля, и восстановление скролла браузером.
    const ACTIVE_MS = 8000;
    let touched = false;
    let deadline = 0;
    let running = false;

    const stop = () => { touched = true; };
    for (const evt of ["pointerdown", "keydown", "wheel", "touchstart"]) {
        window.addEventListener(evt, stop, { once: true, capture: true, passive: true });
    }

    // Прокручен может быть не только window, но и внутренний контейнер.
    const scrollers = () => {
        const app = document.querySelector("gradio-app");
        const root = app && app.shadowRoot ? app.shadowRoot : document;
        return [
            document.scrollingElement,
            document.documentElement,
            document.body,
            app,
            root.querySelector(".gradio-container"),
        ].filter(Boolean);
    };

    const toTop = () => {
        const ae = document.activeElement;
        if (ae && ae !== document.body && typeof ae.blur === "function") ae.blur();
        if (window.scrollY) window.scrollTo(0, 0);
        for (const el of scrollers()) if (el.scrollTop) el.scrollTop = 0;
    };

    const tick = () => {
        if (touched || performance.now() > deadline) { running = false; return; }
        toTop();
        requestAnimationFrame(tick);
    };

    const enforce = () => {
        if (touched) return;
        deadline = performance.now() + ACTIVE_MS;
        if (!running) { running = true; requestAnimationFrame(tick); }
    };

    enforce();
    // Возврат на вкладку и возврат из bfcache тоже начинают с верха.
    window.addEventListener("pageshow", enforce);
    document.addEventListener("visibilitychange", () => {
        if (!document.hidden) enforce();
    });
}"""

# Журнал обучения: Gradio прокручивает Textbox к концу, только если поле уже
# стоит у конца, а при переподключении первое же значение — весь накопленный
# журнал, и поле остаётся наверху. Держим прокрутку у конца сами, пока
# пользователь не отлистал вверх. 300 мс — шаг обновления журнала (jobs.py).
LOG_AUTOSCROLL_JS = """() => {
    const find = () => {
        const app = document.querySelector("gradio-app");
        const root = app && app.shadowRoot ? app.shadowRoot : document;
        return root.querySelector("#mistrvc-log textarea");
    };
    let box = null;
    let seen = "";
    let follow = true;
    const onScroll = () => {
        follow = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
    };
    setInterval(() => {
        if (document.hidden) return;
        const el = find();
        if (!el) return;
        if (el !== box) {
            box = el;
            seen = "";
            follow = true;
            box.addEventListener("scroll", onScroll, { passive: true });
        }
        // Невидимое поле (вкладка свёрнута): прокрутим, когда станет видимым.
        if (!box.clientHeight || box.value === seen) return;
        seen = box.value;
        if (follow) box.scrollTop = box.scrollHeight;
    }, 300);
}"""

# Gradio принимает один js-скрипт, поэтому запускаем оба по очереди.
APP_JS = f"() => {{ ({SCROLL_TOP_JS})(); ({LOG_AUTOSCROLL_JS})(); }}"

RUN_FROM_JUPYTER_NOTEBOOKS = colab_check() or kaggle_check()


def check_uvr() -> Any:
    """Возвращает uvr_tab, если PolUVR доступен, иначе None (вкладка скрывается)."""
    try:
        from gradio_ui.uvr import uvr_tab

        return uvr_tab
    except Exception:
        return None


uvr_ui = check_uvr()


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

# Тема, CSS и JS передаются в launch(): в Gradio 6 конструктор Blocks
# помечает их как перенесённые и печатает предупреждение.
APP_THEME = gr.themes.Soft(
    primary_hue=theme_color,
    secondary_hue="slate",
    neutral_hue="neutral",
    spacing_size="sm",
    radius_size="lg",
)

# Проверка обновлений форка при запуске (в оффлайне пропускается).
_new_version = None if is_offline_mode() else check_for_updates()

with gr.Blocks(title=get_title()) as MistRVC:
    # Слот под CSS чит-кодов: создаётся до вкладок, чтобы события могли его обновлять.
    style_slot()
    if _new_version:
        gr.HTML(
            "<div class='update-banner'>"
            "Данная версия MistRVC устарела! "
            "Запустите <b>update-and-run-MistRVC</b> для обновления."
            "</div>"
        )
    with gr.Tab("Конвертация") as conversion_tab_ui:
        conversion_tab()
    # список обновляем при каждом открытии вкладки, а не только кнопкой.
    conversion_tab_ui.select(refresh_models, outputs=model_dropdowns(), api_name=False)

    # Обучение только при наличии CUDA
    training_log = None
    if torch.cuda.is_available():
        with gr.Tab("Обучение") as training_tab_ui:
            training_log, training_model_pick = training_tab()
        training_tab_ui.select(
            refresh_trained_models, outputs=training_model_pick, api_name=False
        )

    if uvr_ui is not None:
        with gr.Tab("PolUVR"):
            uvr_ui(UVR_MODELS_DIR, UVR_OUTPUT_DIR)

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
        theme=APP_THEME,
        css=APP_CSS,
        js=APP_JS,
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


_exit_requested = False
_restart_requested = False


def _request_exit(restart: bool) -> None:
    """Просит главный поток выйти из блокирующего цикла Gradio.

    Gradio сам ловит KeyboardInterrupt и корректно закрывает сервер,
    поэтому достаточно прервать главный поток. Первый запрос побеждает.
    """
    global _exit_requested, _restart_requested
    if _exit_requested:
        return
    _exit_requested = True
    _restart_requested = restart
    _thread.interrupt_main()


def _exit_when_job_done(restart: bool) -> None:
    """Ждёт завершения задачи после мягкой остановки, затем закрывает приложение."""
    while busy():
        time.sleep(1)
    _request_exit(restart)


def _console_controls() -> None:
    """Команды консоли: «0» + Enter — выход, «R» + Enter — перезапуск.

    При идущей задаче первая команда просит остановку (обучение доучит
    эпоху и сохранится) и ждёт; повторная — останавливает принудительно,
    как второе нажатие кнопки «Завершить процесс».
    """
    waiting = False
    for line in sys.stdin:
        command = line.strip().lower()
        if command == "0":
            restart = False
        elif command in ("r", "к"):  # «к» — та же клавиша в русской раскладке
            restart = True
        else:
            if command:
                print("Команды: 0 + Enter — выход, R + Enter — перезапуск.", flush=True)
            continue
        if busy() and not waiting:
            waiting = True
            status = stop_task()
            after = "перезапустится" if restart else "закроется"
            if status == "soft":
                # Баннер об остановке уже напечатал stop_task — здесь только
                # консольная специфика: судьба приложения и повторная команда.
                print(
                    f"[!] После остановки приложение {after}. "
                    "Повторите команду для принудительной остановки без сохранения.",
                    flush=True,
                )
            elif status == "force":
                print(
                    f"[!] Задача остановлена принудительно. Приложение {after}.",
                    flush=True,
                )
            elif status == "pending":
                print(
                    "[!] Задача завершится перед следующей командой. "
                    f"Приложение {after}.",
                    flush=True,
                )
            elif status == "fail":
                print(
                    "[!] Не удалось остановить процесс — "
                    "проверьте оставшиеся дочерние процессы. "
                    "Повторите команду для принудительного завершения приложения.",
                    flush=True,
                )
            else:  # «none»: задача успела завершиться сама
                print(f"[!] Задача уже завершилась. Приложение {after}.", flush=True)
            threading.Thread(
                target=_exit_when_job_done, args=(restart,), daemon=True
            ).start()
            continue
        if busy():
            # То же, что второе нажатие «Завершить процесс» в интерфейсе.
            status = stop_task()
            if status == "force":
                print("[!] Принудительная остановка без сохранения.", flush=True)
            elif status == "fail":
                print(
                    "[!] Не удалось остановить процесс — "
                    "проверьте оставшиеся дочерние процессы.",
                    flush=True,
                )
        _request_exit(restart)


if __name__ == "__main__":
    print(
        "Среда запуска: ",
        "Jupyter Notebook" if RUN_FROM_JUPYTER_NOTEBOOKS else "LocalHost",
    )

    # Красивый вывод версии: ширина рамки подстраивается под содержимое
    banner_lines = [f"MistRVC v{__version__}"]
    if __version_info__["is_prerelease"]:
        banner_lines.append("Work In Progress")
    banner_width = max(len(line) for line in banner_lines) + 4
    print(f"\n╔{'═' * banner_width}╗")
    for banner_line in banner_lines:
        print(f"║{banner_line:^{banner_width}}║")
    print(f"╚{'═' * banner_width}╝\n")

    if _new_version:
        print(
            "[!] Данная версия MistRVC устарела! "
            "Запустите update-and-run-MistRVC для обновления."
        )

    if uvr_ui is None:
        print("[!] PolUVR: импорт не удался, вкладка PolUVR скрыта.")

    print("Запуск интерфейса MistRVC. Подождите...")
    if is_offline_mode():
        # В оффлайне сети заведомо нет: проверка только сыпала бы ошибками загрузки.
        print("Оффлайн-режим: проверка и загрузка моделей пропущены.")
    else:
        check_and_install_models()  # Checking and installing models

    port = int(get_value_from_args("--port", DEFAULT_PORT))
    server = get_value_from_args("--server-name", DEFAULT_SERVER_NAME)

    # Команды консоли работают только в настоящем терминале: в Colab stdin —
    # pipe, а процессом управляет ячейка ноутбука, не консоль.
    if not RUN_FROM_JUPYTER_NOTEBOOKS and sys.stdin and sys.stdin.isatty():
        print("=" * 66)
        print(
            "Команды консоли: 0 + Enter — выход, R + Enter — перезапуск.\n"
            "Во время обучения команда работает как кнопка «Завершить процесс»:\n"
            "обучение доучит эпоху и сохранится; повторная — остановит сразу."
        )
        print("=" * 66)
        threading.Thread(
            target=_console_controls, daemon=True, name="mistrvc-console"
        ).start()

    try:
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
                sys.exit(1)
        else:
            print("Не удалось найти свободный порт.")
            sys.exit(1)
    except KeyboardInterrupt:
        pass  # «0»/«R» или Ctrl+C — сервер уже закрыт самим Gradio

    if _restart_requested:
        # Лаунчер увидит код 42 и запустит приложение заново.
        print("[i] Перезапуск запрошен — закрываю приложение...")
        sys.exit(RESTART_EXIT_CODE)
