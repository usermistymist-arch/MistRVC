#!/bin/bash
# Update MistRVC from GitHub, then launch it (Linux/macOS).
# Requires ./run-MistRVC-installer.sh.
set -euo pipefail

# Не закрывать окно до нажатия Enter — при успехе и при любой ошибке.
wait_for_key() {
    printf '\nPress Enter to close...'
    read -r </dev/tty 2>/dev/null || true
}
trap wait_for_key EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$(dirname "$0")"

ENV_PYTHON="env/bin/python"
SELF="update-and-run-MistRVC.sh"

if [ ! -x "$ENV_PYTHON" ]; then
    echo "Error: the Python environment was not found."
    echo "Run './run-MistRVC-installer.sh' first."
    exit 1
fi

if [ ! -f "run-MistRVC.sh" ]; then
    echo "Error: run-MistRVC.sh was not found."
    exit 1
fi

# Обновление не должно мешать запуску: без сети пропускаем проверку,
# при любом сбое апдейтера просто идём дальше.
if curl -s --max-time 5 https://raw.githubusercontent.com > /dev/null 2>&1; then
    echo "Checking for updates..."
    "$ENV_PYTHON" -m assets.self_update --protect "$SELF" || true
else
    echo "No internet connection detected. Skipping the update check."
fi
echo

# Запуск целиком отдаём обычному лаунчеру: новый процесс, уже обновлённый файл.
exec bash ./run-MistRVC.sh "$@"