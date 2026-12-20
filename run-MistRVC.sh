#!/bin/bash
# Launch MistRVC (Linux/macOS). Requires ./install-MistRVC.sh.
set -euo pipefail

# Пауза только при ненулевом коде выхода: чистый выход по «0» закрывает окно
# сразу, а при ошибке или Ctrl+C текст остаётся на экране до нажатия Enter.
wait_for_key() {
    printf '\nPress Enter to close...'
    read -r </dev/tty 2>/dev/null || true
}
on_exit() {
    code=$?
    trap - EXIT
    if [ "$code" -ne 0 ]; then
        printf '\nThe application exited with code %s.\n' "$code"
        wait_for_key
    fi
    exit "$code"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$(dirname "$0")"

ENV_PYTHON="env/bin/python"

if [ ! -x "$ENV_PYTHON" ]; then
    echo "Error: the Python environment was not found."
    echo "Run './install-MistRVC.sh' first."
    exit 1
fi

check_internet_connection() {
    echo "Checking the internet connection..."
    if curl -s --max-time 5 https://huggingface.co > /dev/null 2>&1; then
        echo "Internet connection is available."
        INTERNET_AVAILABLE=1
    else
        echo "No internet connection detected."
        INTERNET_AVAILABLE=0
    fi
    echo
}

running_interface() {
    echo "Starting the interface..."
    if [ "$INTERNET_AVAILABLE" -eq 1 ]; then
        echo "Running in ONLINE mode..."
        "$ENV_PYTHON" app.py "$@"
    else
        echo "Running in OFFLINE mode..."
        "$ENV_PYTHON" app.py --offline "$@"
    fi
}

check_internet_connection

# Код 42 — приложение попросило перезапуск (команда R в консоли).
# «|| app_exit_code=$?» обязателен: при set -e ненулевой код иначе оборвал бы
# скрипт до проверки, и вместо перезапуска была бы пауза с ошибкой.
while :; do
    app_exit_code=0
    running_interface "$@" || app_exit_code=$?
    [ "$app_exit_code" -eq 42 ] || break
    # Перезапуск начинает с чистого экрана, как cls в run-MistRVC.bat.
    clear || true
done
exit "$app_exit_code"