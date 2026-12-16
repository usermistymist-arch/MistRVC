"""Самообновление MistRVC: локальная VERSION против VERSION в main на GitHub.

Если удалённая версия новее, ищем коммит, в котором VERSION стал равен
локальному, и от него до main берём итоговый список изменённых файлов.
Обновляются только файлы из этого списка: личные файлы пользователя, которых
нет в репозитории, не затрагиваются.
"""

import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

import requests

from assets.paths import PROJECT_ROOT
from assets.update_check import REMOTE_VERSION_URL, _version_key
from assets.version import get_version

REPO = "usermistymist-arch/MistRVC"
BRANCH = "main"
WEB = f"https://github.com/{REPO}"
RAW = f"https://raw.githubusercontent.com/{REPO}"
TIMEOUT = 15
COMMIT_RE = re.compile(r"Grit::Commit/([0-9a-f]{40})")


def _get(url):
    """GET с таймаутом и User-Agent: без него GitHub может ответить 403."""
    response = requests.get(
        url,
        timeout=TIMEOUT,
        headers={"User-Agent": "MistRVC-updater"},
    )
    response.raise_for_status()
    return response


def _feed_commits(path=""):
    """SHA коммитов из Atom-ленты GitHub: это не API, троттлинга 429 здесь нет.

    С path возвращаются только коммиты, где менялся этот файл (последние 20).
    """
    suffix = f"/{path}" if path else ""
    try:
        text = _get(f"{WEB}/commits/{BRANCH}{suffix}.atom").text
    except requests.RequestException:
        return []
    return COMMIT_RE.findall(text)


def remote_version():
    """Версия из main на GitHub; None, если сети или файла нет."""
    try:
        return _get(REMOTE_VERSION_URL).text.strip().removeprefix("v")
    except requests.RequestException:
        return None


def find_base_commit(local):
    """Свежайший коммит, где VERSION равен локальной версии.

    Это точка отсчёта для списка изменённых файлов. None — версию не нашли
    в истории или нет сети.
    """
    for sha in _feed_commits("VERSION"):
        try:
            text = _get(f"{RAW}/{sha}/VERSION").text.strip().removeprefix("v")
        except requests.RequestException:
            continue
        if text == local:
            return sha
    return None


DIFF_HEADER_RE = re.compile(r"^diff --git a/(.+) b/(.+)$")


def _head_sha():
    """SHA вершины main: фиксируем его, чтобы все файлы были одного коммита."""
    commits = _feed_commits()
    return commits[0] if commits else None


def _diff_sections(text):
    """Заголовки файлов в unified diff: строки до начала тела патча."""
    sections, header = [], None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            header = [line]
            sections.append(header)
        elif header is not None:
            if line.startswith(("@@", "Binary files", "GIT binary patch")):
                header = None
            else:
                header.append(line)
    return sections


def _parse_diff(text):
    """Пути из unified diff: (скачать, удалить), с учётом переименований."""
    updates, removals = [], []
    for header in _diff_sections(text):
        match = DIFF_HEADER_RE.match(header[0])
        if not match:
            continue
        a_path, b_path = match.group(1), match.group(2)
        old = new = None
        deleted = False
        for line in header[1:]:
            if line.startswith("deleted file"):
                deleted = True
            elif line.startswith("rename from "):
                old = line[len("rename from ") :]
            elif line.startswith("rename to "):
                new = line[len("rename to ") :]
            elif line.startswith("--- a/"):
                a_path = line[6:].split("\t")[0]
            elif line.startswith("+++ b/"):
                b_path = line[6:].split("\t")[0]
        if deleted:
            removals.append(a_path)
            continue
        if old and new:
            removals.append(old)
            b_path = new
        updates.append(b_path)
    return updates, removals


def changed_files(base):
    """Итоговый список изменений от base до вершины main.

    Возвращает (sha, updates, removals): sha — коммит, из которого качаем,
    updates — пути для скачивания, removals — пути для удаления.
    None — сравнить не удалось.
    """
    head = _head_sha()
    if not head:
        return None
    try:
        text = _get(f"{WEB}/compare/{base}...{head}.diff").text
    except requests.RequestException:
        return None
    updates, removals = _parse_diff(text)
    if not updates and not removals:
        return None
    return head, updates, removals


def _safe_target(path):
    """Путь внутри проекта; None, если он ведёт наружу (защита от подмены)."""
    root = Path(PROJECT_ROOT).resolve()
    target = (root / path).resolve()
    if target == root or not target.is_relative_to(root):
        return None
    return target


def _ensure_crlf(path):
    """Конвертирует LF в CRLF для .bat файлов: cmd.exe требует именно их."""
    if not str(path).lower().endswith(".bat"):
        return
    try:
        data = path.read_bytes()
    except OSError:
        return
    normalized = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if normalized != data:
        path.write_bytes(normalized)


def _download(sha, path, dest):
    """Скачивает один файл в staging; при ошибке бросает исключение."""
    response = requests.get(
        f"{RAW}/{sha}/{quote(path)}",
        timeout=TIMEOUT,
        headers={"User-Agent": "MistRVC-updater"},
        stream=True,
    )
    response.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as handle:
        for chunk in response.iter_content(256 * 1024):
            handle.write(chunk)
    _ensure_crlf(dest)


def apply_updates(sha, updates, removals, protected=()):
    """Скачивает всё во временную папку и только потом заменяет файлы.

    protected — пути, которые нельзя перезаписать на месте (запущенный
    лаунчер): они кладутся рядом как <имя>.pending. VERSION заменяется
    последним, чтобы номер версии не обогнал сами файлы.
    Возвращает (заменено, отложено, удалено).
    """
    ordered = [p for p in updates if p != "VERSION"]
    ordered += [p for p in updates if p == "VERSION"]
    staging = Path(tempfile.mkdtemp(prefix=".mistrvc_update_", dir=PROJECT_ROOT))
    replaced = deferred = removed = 0
    try:
        for path in ordered:
            if _safe_target(path) is None:
                print(f"[!] Пропущен небезопасный путь: {path}", flush=True)
                continue
            _download(sha, path, staging / path)
        for path in ordered:
            target = _safe_target(path)
            source = staging / path
            if target is None or not source.is_file():
                continue
            if path in protected:
                os.replace(source, target.with_name(target.name + ".pending"))
                deferred += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            replaced += 1
        for path in removals:
            target = _safe_target(path)
            if path in protected:
                continue  # запущенный лаунчер удалять нельзя
            if target is not None and target.is_file():
                target.unlink()
                removed += 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return replaced, deferred, removed


def _apply_pending():
    """Подставляет отложенные файлы, если их больше ничто не держит."""
    # Лаунчеры лежат в корне: обходить весь проект (env/, models/) незачем.
    for pending in Path(PROJECT_ROOT).glob("*.pending"):
        target = pending.with_name(pending.name[: -len(".pending")])
        try:
            os.replace(pending, target)
        except OSError:
            continue  # файл занят запущенным процессом — попробуем в следующий раз


def main(argv=None):
    """Обновляет проект, если вышла новая версия. Код возврата всегда 0.

    Лаунчер в любом случае продолжает запуск интерфейса: ни отсутствие сети,
    ни сбой обновления не должны мешать работе.
    """
    parser = argparse.ArgumentParser(description="Обновление MistRVC из main.")
    parser.add_argument(
        "--protect",
        action="append",
        default=[],
        help="путь, который нельзя перезаписать на месте (запущенный лаунчер)",
    )
    args = parser.parse_args(argv)
    _apply_pending()
    local = get_version()
    remote = remote_version()
    if remote is None:
        print("[i] GitHub недоступен — запускаем установленную версию.", flush=True)
        return 0
    if _version_key(remote) <= _version_key(local):
        print(f"[i] Установлена актуальная версия {local}.", flush=True)
        return 0
    print(f"[i] Обновление {local} → {remote}", flush=True)
    base = find_base_commit(local)
    if base is None:
        print(
            f"[!] Коммит версии {local} не найден — обновление пропущено.", flush=True
        )
        return 0
    changes = changed_files(base)
    if changes is None:
        print("[!] Список изменений недоступен — обновление пропущено.", flush=True)
        return 0
    sha, updates, removals = changes
    print(f"[i] Файлов: {len(updates)} обновить, {len(removals)} удалить", flush=True)
    try:
        replaced, deferred, removed = apply_updates(
            sha, updates, removals, args.protect
        )
    except (requests.RequestException, OSError) as error:
        print(f"[!] Обновление не удалось: {error}", flush=True)
        print("[i] Запускаем установленную версию.", flush=True)
        return 0
    print(f"[✓] Обновлено {replaced}, удалено {removed}. Версия {remote}.", flush=True)
    if "requirements.txt" in updates:
        print("[!] Менялся requirements.txt — запустите установщик.", flush=True)
    if deferred:
        print(
            "[!] Лаунчер обновлён в <имя>.pending — подставится при запуске.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
