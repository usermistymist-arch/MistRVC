"""Единый источник путей проекта.

Все пути считаются от корня репозитория, а не от текущего каталога: обучение
идёт в подпроцессах (gradio_ui/jobs.py), а CLI и тесты могут стартовать откуда
угодно. Модуль без побочных эффектов: папки создают те модули, которые пишут.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RVC_MODELS_DIR = os.path.join(_MODELS_DIR, "RVC_models")
UVR_MODELS_DIR = os.path.join(_MODELS_DIR, "UVR_models")
LOADED_AUDIO_DIR = os.path.join(_MODELS_DIR, "loaded_audio")

_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
RVC_OUTPUT_DIR = os.path.join(_OUTPUT_DIR, "RVC_output")
UVR_OUTPUT_DIR = os.path.join(_OUTPUT_DIR, "UVR_output")
TB_CONVERTED_DIR = os.path.join(_OUTPUT_DIR, "tb_converted")

_ASSETS_MODELS_DIR = os.path.join(PROJECT_ROOT, "assets", "models")
PREDICTORS_DIR = os.path.join(_ASSETS_MODELS_DIR, "predictors")
EMBEDDERS_DIR = os.path.join(_ASSETS_MODELS_DIR, "embedders")
PRETRAINS_DIR = os.path.join(_ASSETS_MODELS_DIR, "pretrains")

RMVPE_PATH = os.path.join(PREDICTORS_DIR, "rmvpe.pt")
HPA_RMVPE_PATH = os.path.join(PREDICTORS_DIR, "hpa-rmvpe.pt")
EMBEDDER_PATH = os.path.join(EMBEDDERS_DIR, "contentvec_base.pt")

TRAIN_CONFIGS_DIR = os.path.join(PROJECT_ROOT, "rvc", "training", "configs")
MUTE_DIR = os.path.join(PROJECT_ROOT, "rvc", "training", "mute")
