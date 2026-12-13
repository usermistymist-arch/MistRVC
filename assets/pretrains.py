"""Каталог встроенных претрейнов `user-misty-mist/MistRVC_resources`.

Источник: `pretrained/v2/<частота>/<набор>/*.pth` в репозитории.
Имена наборов показываются в интерфейсе как есть, без аннотаций.

Все наборы обучены на HiFi-GAN — единственной архитектуре генератора MistRVC.
Претрейн неотделим от архитектуры генератора: веса другой архитектуры
не загрузятся (несовпадение ключей).
"""

BASE_URL = "https://huggingface.co/user-misty-mist/MistRVC_resources/resolve/main/pretrained/v2/"
NO_PRETRAIN = "Без претрейна"
DEFAULT_PRETRAIN = "Default"

# Набор -> {частота: (D-файл, G-файл)}; пути относительно pretrained/v2/<частота>/
# или полные URL для файлов из других репозиториев.
PRETRAINS = {
    "Default": {
        "32k": ("Default/f0D32k.pth", "Default/f0G32k.pth"),
        "40k": ("Default/f0D40k.pth", "Default/f0G40k.pth"),
        "48k": ("Default/f0D48k.pth", "Default/f0G48k.pth"),
    },
    "VocalCore T4a": {
        "48k": (
            "https://huggingface.co/user-misty-mist/VocalCore/resolve/main/D_VocalCoreTry4a.pth?download=true",
            "https://huggingface.co/user-misty-mist/VocalCore/resolve/main/G_VocalCoreTry4a.pth?download=true",
        ),
    },
}


def rate_label(sample_rate) -> str:
    """Частота вида 48000 -> '48k'."""
    return f"{int(sample_rate) // 1000}k"


def pretrain_choices(sample_rate) -> list:
    """Имена наборов для частоты + пункт без претрейна."""
    rate = rate_label(sample_rate)
    names = [name for name, rates in PRETRAINS.items() if rate in rates]
    return names + [NO_PRETRAIN]


def default_pretrain(sample_rate) -> str:
    """Набор по умолчанию для частоты; без наборов — «Без претрейна»."""
    choices = pretrain_choices(sample_rate)
    return DEFAULT_PRETRAIN if DEFAULT_PRETRAIN in choices else NO_PRETRAIN


def pretrain_files(name, sample_rate):
    """(D-файл, G-файл) набора для частоты или None."""
    rates = PRETRAINS.get(name)
    if not rates:
        return None
    return rates.get(rate_label(sample_rate))


def pretrain_rates(name) -> tuple:
    """Частоты, для которых существует набор."""
    return tuple(PRETRAINS.get(name, {}))
