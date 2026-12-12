"""DSP-постобработка инференса: шумовой гейт и детекция/восстановление тишин.

Зависимости только numpy + scipy, поэтому модуль можно импортировать из тестов
и CLI без тяги torch/fairseq/gradio.
"""

from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d


@lru_cache(maxsize=8)
def _hpf(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Коэффициенты ФВЧ 48 Гц; кэш, чтобы не считать в каждом вызове."""
    return signal.butter(N=5, Wn=48, btype="high", fs=sample_rate)


def _rms_below_threshold(
    audio: np.ndarray, sample_rate: int, window_ms: float, threshold_linear: float
) -> np.ndarray:
    """Скользящее RMS по HPF-копии; тише порога -> True.

    uniform_filter1d с плавающей точкой после громких участков может давать
    крошечный отрицательный остаток -> обрезаем нулём ДО sqrt, иначе NaN
    не проходит сравнение с порогом.
    """
    if len(audio) < max(1, int(window_ms / 1000.0 * sample_rate)):
        return np.zeros(0, dtype=bool)
    bh, ah = _hpf(sample_rate)
    analysis = signal.filtfilt(bh, ah, audio).astype(np.float64)
    window = max(1, int(window_ms / 1000.0 * sample_rate))
    mean_sq = uniform_filter1d(analysis**2, size=window)
    rms = np.sqrt(np.maximum(mean_sq, 0.0))
    return rms < threshold_linear


def cut_silence(
    audio: np.ndarray,
    sample_rate: int,
    min_duration_sec: float = 2.0,
    buffer_sec: float = 1.0,
    threshold_db: float = -60.0,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Вырезает середину длительных тишин, оставляя буфер по краям.

    Возвращает:
        processed_audio: аудио с вырезанными серединами тишин.
        silence_regions: список кортежей (insert_pos, silence_len) в координатах
                         processed_audio — куда и сколько тишины вставить обратно.
    """
    threshold_linear = 10 ** (threshold_db / 20.0)
    window_size = max(1, int(0.01 * sample_rate))  # 10 мс
    min_silence_samples = int(min_duration_sec * sample_rate)
    buffer_samples = int(buffer_sec * sample_rate)

    if len(audio) < window_size:
        return audio, []

    is_silent = _rms_below_threshold(audio, sample_rate, 10.0, threshold_linear)

    # Находим все участки тишины
    silence_regions_raw = []
    in_silence = False
    start_idx = 0

    for i, silent in enumerate(is_silent):
        if silent and not in_silence:
            in_silence = True
            start_idx = i
        elif not silent and in_silence:
            in_silence = False
            end_idx = i
            if end_idx - start_idx >= min_silence_samples:
                silence_regions_raw.append((start_idx, end_idx))

    if in_silence and len(is_silent) - start_idx >= min_silence_samples:
        silence_regions_raw.append((start_idx, len(is_silent)))

    if not silence_regions_raw:
        return audio, []

    # Центрированное RMS-окно сжимает регион на пол-окна с каждой стороны —
    # расширяем границы обратно, чтобы якоря таймингов были точными до сэмпла.
    silence_regions_raw = [
        (max(0, s - window_size // 2), min(len(audio), e + window_size // 2))
        for s, e in silence_regions_raw
    ]

    # Обрабатываем участки: оставляем буфер, вырезаем середину
    segments = []
    regions_to_restore = []
    current_pos = 0
    processed_len = 0

    for start, end in silence_regions_raw:
        duration = end - start
        if duration <= 2 * buffer_samples:
            continue  # Пауза слишком короткая, чтобы вырезать середину

        # Аудио до начала тишины
        if start > current_pos:
            segments.append(audio[current_pos:start])
            processed_len += start - current_pos

        # Начальный буфер тишины
        segments.append(audio[start : start + buffer_samples])
        processed_len += buffer_samples

        # Вырезаемая середина
        cut_len = duration - 2 * buffer_samples
        regions_to_restore.append((processed_len, cut_len))

        # Пропускаем вырезанную середину, current_pos сдвигаем на конец буфера
        current_pos = end - buffer_samples

    # Оставшееся аудио
    if current_pos < len(audio):
        segments.append(audio[current_pos:])

    if not segments:
        return audio, []

    return np.concatenate(segments), regions_to_restore


def restore_silence(
    audio_opt: np.ndarray,
    silence_regions: list[tuple[int, int]],
    processed_len: int,
    tgt_sr: int,
    crossfade_ms: float = 10.0,
) -> np.ndarray:
    """Вставляет вырезанные середины тишин обратно с кроссфейдом.

    Координаты регионов — сэмплы 16 кГц обработанного аудио. Выход модели имеет
    частоту tgt_sr, а его длина может отличаться от идеальной на ±окно на каждой
    внутренней склейке пайплайна, поэтому:
      * точка вставки берётся по фактическому масштабу len(audio_opt)/processed_len;
      * длина тишины подбирается так, чтобы её конец попал ровно на идеальную
        границу оригинала — вокал после каждой паузы начинается в свой тайминг.
    """
    if not silence_regions or processed_len <= 0:
        return audio_opt

    rate = tgt_sr / 16000.0
    model_len = len(audio_opt)
    scale = model_len / processed_len
    cf_samples = max(1, int((crossfade_ms / 1000.0) * tgt_sr))

    result_segments = []
    model_pos = 0  # курсор по audio_opt
    inserted = 0  # сколько нулей уже вставлено
    cut_before = 0  # сумма вырезанных сэмплов (16 кГц) до текущего региона
    after_zeros = False  # предыдущий шаг вставлял тишину -> нужен fade-in

    for insert_pos, cut_len in silence_regions:
        m = max(model_pos, min(int(round(insert_pos * scale)), model_len))
        ideal_end = int(round((insert_pos + cut_before + cut_len) * rate))
        zeros_len = max(0, ideal_end - m - inserted)

        if m > model_pos:
            segment = audio_opt[model_pos:m].copy()
            fade = min(cf_samples, len(segment))
            segment[-fade:] *= np.linspace(1.0, 0.0, fade)  # fade-out перед тишиной
            if after_zeros:
                fi = min(cf_samples, len(segment))
                segment[:fi] *= np.linspace(0.0, 1.0, fi)  # fade-in после тишины
            result_segments.append(segment)

        if zeros_len > 0:
            result_segments.append(np.zeros(zeros_len, dtype=audio_opt.dtype))
            inserted += zeros_len
        after_zeros = zeros_len > 0

        model_pos = m
        cut_before += cut_len

    if model_pos < model_len:
        segment = audio_opt[model_pos:].copy()
        fade = min(cf_samples, len(segment))
        segment[:fade] *= np.linspace(0.0, 1.0, fade)
        result_segments.append(segment)

    return np.concatenate(result_segments)


def noise_gate(
    audio: np.ndarray,
    sample_rate: int,
    threshold_db: float = -60.0,
    hold_ms: float = 120.0,
    fade_ms: float = 10.0,
) -> np.ndarray:
    """Гейт постобработки: обнуляет участки выхода тише threshold_db (dBFS).

    Детекция — RMS в скользящем окне 20 мс по копии с HPF 48 Гц. После последнего
    громкого участка гейт остаётся открытым ещё hold_ms (вдохи/хвосты), перед
    первым — pre-roll в одно окно (атаки слов). Переходы сглаживаются линейным
    фейдом fade_ms против щелчков. Длина сигнала не меняется.
    """
    window = max(1, int(0.02 * sample_rate))  # 20 мс
    if len(audio) < window:
        return audio

    threshold_linear = 10 ** (threshold_db / 20.0)
    is_open = ~_rms_below_threshold(audio, sample_rate, 20.0, threshold_linear)

    if not is_open.any():
        return np.zeros_like(audio)
    if is_open.all():
        return audio

    # Границы открытых участков: расширяем влево на окно (pre-roll) и
    # вправо на hold_ms, затем сливаем перекрывшиеся интервалы.
    pre = window
    hold = max(1, int(hold_ms / 1000.0 * sample_rate))
    edges = np.diff(np.concatenate(([False], is_open, [False])).astype(np.int8))
    starts = np.maximum(np.flatnonzero(edges == 1) - pre, 0)
    ends = np.minimum(np.flatnonzero(edges == -1) + hold, len(audio))
    merged: list[list[int]] = []
    for s, e in zip(starts, ends):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], int(e))
        else:
            merged.append([int(s), int(e)])

    gain = np.zeros(len(audio), dtype=np.float32)
    for s, e in merged:
        gain[s:e] = 1.0

    # Линейные фейды на границах: скользящее среднее шириной fade_ms.
    k = max(1, int(fade_ms / 1000.0 * sample_rate))
    if k > 1:
        left = k // 2
        right = k - 1 - left
        padded = np.pad(gain, (left, right), mode="edge")
        csum = np.concatenate(([0.0], np.cumsum(padded, dtype=np.float64)))
        gain = ((csum[k:] - csum[:-k]) / k).astype(np.float32)

    return audio * gain
