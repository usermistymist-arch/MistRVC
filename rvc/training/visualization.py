import math

import matplotlib

# Только неинтерактивный бэкенд. На Windows matplotlib сам выбирает TkAgg:
# фигуры создают Tk-объекты без GUI-цикла, их сборка мусора в фоновом потоке
# сыплет «main thread is not in main loop», а GDI-битмапы копятся до краша
# «Fail to allocate bitmap». Agg рисует в память: buffer_rgba() работает
# нативно, tkinter не задействован вовсе.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import Normalize


def plot_spectrogram_to_numpy(
    spectrogram,
    figsize=(10, 4),
    cmap="viridis",
    sample_rate=None,
    hop_length=None,
    mel_fmin=0.0,
    mel_fmax=None,
):
    """Визуализация Mel-спектрограммы.

    spectrogram — натуральный логарифм мел-амплитуды (spec_to_mel_torch).
    Если переданы sample_rate и hop_length, оси подписываются в Гц и секундах;
    иначе — старая разметка в каналах/кадрах.
    """
    # ln(amplitude) -> dB: те же цвета, что при Normalize(-10, 0) на ln-шкале
    db_per_ln = 20.0 / math.log(10.0)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(
        spectrogram * db_per_ln,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        norm=Normalize(vmin=-10.0 * db_per_ln, vmax=0.0),
    )
    cbar = fig.colorbar(im, ax=ax, format="%+.0f dB")
    cbar.set_label("Уровень, дБ")

    n_mels, n_frames = spectrogram.shape
    if sample_rate and hop_length:
        from librosa import mel_frequencies

        # Тот же slaney-мел, что и librosa.filters.mel в spec_to_mel_torch
        freqs = mel_frequencies(
            n_mels=n_mels, fmin=mel_fmin, fmax=mel_fmax or sample_rate / 2
        )
        ticks, labels = [], []
        for hz in (0, 250, 500, 1000, 2000, 4000, 8000, 16000, 24000):
            if hz > (mel_fmax or sample_rate / 2):
                continue
            ch = int(np.argmin(np.abs(freqs - hz)))
            if ch in ticks:  # на 32k низкие тики могут совпасть каналом
                continue
            ticks.append(ch)
            labels.append(f"{hz // 1000}k" if hz >= 1000 else str(hz))
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)
        ax.set_ylabel("Частота, Гц (mel-шкала)")

        step = max(1, round(0.25 * sample_rate / hop_length))  # тик ~0.25 с
        xs = np.arange(0, n_frames, step)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{i * hop_length / sample_rate:.2f}" for i in xs])
        ax.set_xlabel("Время, с")
    else:
        ax.set_xlabel("Кадры")
        ax.set_ylabel("Частотные каналы")
    plt.tight_layout()

    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    data = np.asarray(buf, dtype=np.uint8)
    plt.close(fig)
    return data


def mel_spectrogram_similarity(y_hat_mel, y_mel):
    """Сходство между сгенерированной и реальной мел-спектрограммами"""
    device = y_hat_mel.device
    y_mel = y_mel.to(device)

    if y_hat_mel.shape != y_mel.shape:
        trimmed_shape = tuple(
            min(dim_a, dim_b) for dim_a, dim_b in zip(y_hat_mel.shape, y_mel.shape)
        )
        y_hat_mel = y_hat_mel[..., : trimmed_shape[-1]]
        y_mel = y_mel[..., : trimmed_shape[-1]]

    loss_mel = F.l1_loss(y_hat_mel, y_mel)
    mel_spec_similarity = 100.0 - (loss_mel * 100.0)
    return mel_spec_similarity.clamp(0.0, 100.0)


def _slice_pitch(pitchf, ids_slice, segment_frames, device):
    """Берет тот же срез pitchf, что и аудио-сегмент для y_hat."""
    target = pitchf.unsqueeze(1)
    target_slices = []
    for idx, start in enumerate(ids_slice.tolist()):
        target_slice = target[idx : idx + 1, :, start : start + segment_frames]
        if target_slice.size(-1) < segment_frames:
            target_slice = F.pad(
                target_slice, (0, segment_frames - target_slice.size(-1))
            )
        target_slices.append(target_slice)
    return torch.cat(target_slices, dim=0).squeeze(1).to(device).float()


def f0_cents_errors(fake_f0, pitchf, ids_slice, segment_frames):
    """Ошибки F0 в центах по voiced-кадрам: 1D тензор или None, если их нет.

    fake_f0 — питч сгенерированного аудио, измеренный тем же экстрактором,
    что и цели датасета (RMVPE, сетка 10 мс). Измеритель живёт в train.py:
    этот модуль — только математика и графики, без зависимостей от предикторов.
    """
    target_f0 = _slice_pitch(pitchf, ids_slice, segment_frames, pitchf.device)
    fake_f0 = fake_f0.to(pitchf.device).float()

    frames = min(fake_f0.size(-1), target_f0.size(-1))
    fake_f0 = fake_f0[..., :frames]
    target_f0 = target_f0[..., :frames]

    voiced_mask = (fake_f0 > 0.0) & (target_f0 > 0.0)
    if not bool(voiced_mask.any()):
        return None

    cents_error = 1200.0 * torch.abs(
        torch.log2(
            fake_f0[voiced_mask].clamp_min(1e-5)
            / target_f0[voiced_mask].clamp_min(1e-5)
        ),
    )
    return cents_error.clamp(max=2400.0)
