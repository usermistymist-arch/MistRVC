# MistRVC

Форк проекта [MuXVS](https://github.com/MuXolotl/MuXVS), адаптированный для удобного использования в Google Colab. 

Конвертация голоса и обучение моделей (RVCv2), разделение аудио (PolUVR) в одном минималистичном веб-интерфейсе на Gradio. Работает на Python 3.11–3.13.

## Основные возможности

- **Конвертация** — замена голоса с тонкими настройками и пакетной обработкой.
- **Обучение** — полный цикл: нарезка, извлечение признаков, обучение и создание индекса.
- **PolUVR** — разделение аудио на стемы (Roformer, MDX23C, MDX-NET, VR Arch, Demucs) на базе пакета [PolUVR](https://pypi.org/project/PolUVR/) от Politrees.
- **Инструменты** — разделение чекпоинтов на G/D и экспорт метрик TensorBoard в текст.
- **Настройки** — настроить цвет интерфейса под желаемый.

## Быстрый старт

### Google Colab
Откройте ноутбук и следуйте инструкциям в ячейках:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/usermistymist-arch/MistRVC/blob/main/assets/MistRVC_Colab.ipynb)

### Локально (Windows / Linux / macOS)
  Один раз запустите установщик, затем лаунчер:
  - Windows: `run-MistRVC-installer.bat`, потом `run-MistRVC.bat`
  - Linux/macOS: `./run-MistRVC-installer.sh`, потом `./run-MistRVC.sh`

  Либо после установщика запускайте лаунчер с автообновлением — он сверяет версию с GitHub и скачивает только изменённые файлы:
  - Windows: `update-and-run-MistRVC.bat`
  - Linux/macOS: `./update-and-run-MistRVC.sh`

  Без интернета он работает как обычный лаунчер. Обновляются только файлы проекта: модели, датасеты и личные файлы не затрагиваются.

## Примечание о разработке
Этот форк активно разрабатывается с использованием AI-ассистента (Qwen). Как и в любом проекте, создаваемом в парадигме vibe coding, здесь возможны неточности или ошибки, характерные для автоматической генерации кода.

## Благодарности
Этот проект основан на коде [MuXVS](https://github.com/MuXolotl/MuXVS) от MuXolotl. Спасибо за отличную базу и реализацию fairseq для Python 3.13.
Разделение аудио работает на пакете [PolUVR](https://pypi.org/project/PolUVR/) от Politrees. Спасибо за удобную обёртку UVR и каталог моделей UVR_resources.