"""Проверка обновлений форка: локальная VERSION против версии в main на GitHub."""

import requests

from assets.version import get_version

REPO_URL = "https://github.com/usermistymist-arch/MistRVC"
REMOTE_VERSION_URL = (
    "https://raw.githubusercontent.com/usermistymist-arch/MistRVC/main/VERSION"
)


def _version_key(version: str):
    """Ключ сравнения: (major, minor, patch, релизность, prerelease)."""
    core, _, pre = version.partition("-")
    parts = core.split(".")
    try:
        major, minor, patch = (int(parts[i]) if i < len(parts) else 0 for i in range(3))
    except ValueError:
        return (0, 0, 0, 0, "")
    # Релиз старше любого пре-релиза той же версии; пре-релизы сравниваем строкой.
    return (major, minor, patch, 0 if pre else 1, pre)


def check_for_updates(timeout: float = 5.0):
    """Номер новой версии, если она вышла, иначе None.

    Сетевые ошибки и недоступность репозитория не мешают запуску: просто None.
    """
    try:
        response = requests.get(REMOTE_VERSION_URL, timeout=timeout)
        response.raise_for_status()
        remote = response.text.strip().removeprefix("v")
    except requests.RequestException:
        return None
    local = get_version()
    if not remote or remote == local:
        return None
    if _version_key(remote) > _version_key(local):
        return remote
    return None
