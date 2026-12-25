import logging
import os

import faiss
import librosa
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from tqdm import tqdm

from rvc._library.predictors.f0 import (
    CREPEF0,
    FCPEF0,
    RMVPEF0,
)

# Фильтр Баттерворта для высоких частот
bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)


def limit_peak(audio: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    """Приводит пик к ceiling, если он выше; иначе возвращает сигнал как есть.

    Экстракторы F0 и ContentVec ждут номинальный диапазон [-1, 1]: torchfcpe
    прямо предупреждает о max > 1, а декодирование mp3/aac и фильтр Баттерворта
    дают выбросы за него. В обучении тот же контроль делает norm_write.
    """
    peak = np.abs(audio).max() / ceiling
    return audio / peak if peak > 1 else audio


def load_faiss_index(file_index):
    """Читает индекс FAISS и его векторы; (None, None), если файла нет или он битый."""
    if not file_index or not os.path.exists(file_index):
        return None, None
    try:
        index = faiss.read_index(file_index)
        big_npy = index.reconstruct_n(0, index.ntotal)
        return index, big_npy
    except Exception as error:
        logging.warning(
            f"Не удалось загрузить индекс FAISS: {error}. Инференс продолжится без него."
        )
        return None, None


# Класс для обработки аудио
class AudioProcessor:
    @staticmethod
    def change_rms(
        source_audio: np.ndarray,
        source_rate: int,
        target_audio: np.ndarray,
        target_rate: int,
        rate: float,
    ):
        rms1 = librosa.feature.rms(
            y=source_audio,
            frame_length=source_rate // 2 * 2,
            hop_length=source_rate // 2,
        )
        rms2 = librosa.feature.rms(
            y=target_audio,
            frame_length=target_rate // 2 * 2,
            hop_length=target_rate // 2,
        )

        rms1 = F.interpolate(
            torch.from_numpy(rms1).float().unsqueeze(0),
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()
        rms2 = F.interpolate(
            torch.from_numpy(rms2).float().unsqueeze(0),
            size=target_audio.shape[0],
            mode="linear",
        ).squeeze()
        rms2 = rms2.clamp(min=1e-6)

        adjusted_audio = (
            target_audio
            * (torch.pow(rms1, 1 - rate) * torch.pow(rms2, rate - 1)).numpy()
        )
        return adjusted_audio


# Класс для преобразования голоса
class VC:
    def __init__(self, tgt_sr, config):
        """Инициализация параметров для преобразования голоса."""
        self.x_pad = config.x_pad
        self.x_query = config.x_query
        self.x_center = config.x_center
        self.x_max = config.x_max
        self.sample_rate = 16000
        self.window = 160
        self.tgt_sr = tgt_sr
        self.t_pad = self.sample_rate * self.x_pad
        self.t_pad_tgt = self.tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sample_rate * self.x_query
        self.t_center = self.sample_rate * self.x_center
        self.t_max = self.sample_rate * self.x_max
        self.device = config.device

    def get_f0(self, audio, p_len, pitch, f0_min, f0_max, f0_method):
        """Получает F0 с использованием выбранного метода."""
        f0 = None
        # Нижний якорь квантования — как в preparing_data.py (61 Гц), не с ползунка
        f0_mel_min = 1127 * np.log(1 + 61 / 700)

        if f0_method in ("crepe", "crepe-tiny"):
            model = CREPEF0(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.window
            )
            f0 = model.get_f0(
                audio,
                f0_min,
                f0_max,
                p_len,
                ("full" if f0_method == "crepe" else "tiny"),
            )
            del model
        elif f0_method in ("rmvpe", "hpa-rmvpe"):
            model = RMVPEF0(device=self.device, sample_rate=self.sample_rate)
            f0 = model.get_f0(
                audio,
                f0_min,
                f0_max,
                f0_method,
                extended=(f0_max > 1438),
            )
            del model
            # Ползунки диапазона реально ограничивают детекцию (до питч-шифта):
            # вне [f0_min, f0_max] -> глухой кадр. В обучении не применяется.
            f0[(f0 < f0_min) | (f0 > f0_max)] = 0
        elif f0_method == "fcpe":
            model = FCPEF0(
                device=self.device, sample_rate=self.sample_rate, hop_size=self.window
            )
            f0 = model.get_f0(audio, f0_min, f0_max, p_len)
            del model

        if f0 is None:
            raise ValueError("Метод F0 не распознан или не смог рассчитать F0.")

        f0 = np.multiply(f0, pow(2, pitch / 12))
        f0_mel = 1127 * np.log(1 + f0 / 700)

        # Расширенный диапазон для квантования: покрывает до C#7 (2218 Hz) после питч-шифта
        extended_f0_mel_max = 1127 * np.log(1 + 2218 / 700)

        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            extended_f0_mel_max - f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_mel = np.rint(f0_mel).astype(np.int32)

        return f0_mel, f0

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        index,
        big_npy,
        index_rate,
        protect,
    ):
        """Преобразует аудио с использованием модели."""
        source = torch.from_numpy(audio0).float()
        if source.dim() == 2:
            source = source.mean(-1)
        assert source.dim() == 1, source.dim()
        source = source.view(1, -1).to(self.device)
        padding_mask = torch.zeros(source.shape, dtype=torch.bool, device=self.device)

        inputs = {
            "source": source,
            "padding_mask": padding_mask,
            "output_layer": 12,
        }

        with torch.no_grad():
            feats = model.extract_features(**inputs)[0]

        if protect < 0.5:
            feats0 = feats.clone()

        if index is not None and big_npy is not None and index_rate != 0:
            npy = feats[0].cpu().numpy()
            score, ix = index.search(npy, k=8)
            weight = np.square(1 / score)
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            feats = (
                torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                + (1 - index_rate) * feats
            )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if protect < 0.5:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(
                0, 2, 1
            )

        p_len = audio0.shape[0] // self.window
        # ContentVec отдаёт на 1-2 кадра меньше, чем audio//window. Раньше p_len
        # урезался до feats, и каждый сегмент терял deficit*hop сэмплов -> тайминги
        # плыли на склейках. Вместо урезания дополняем feats до p_len: эти кадры
        # попадают в обрезаемый правый паддинг и на сохраняемый звук не влияют.
        if feats.shape[1] < p_len:
            pad = p_len - feats.shape[1]
            feats = F.pad(feats, (0, 0, 0, pad))
            if protect < 0.5:
                feats0 = F.pad(feats0, (0, 0, 0, pad))
        elif feats.shape[1] > p_len:
            feats = feats[:, :p_len]
            if protect < 0.5:
                feats0 = feats0[:, :p_len]

        if protect < 0.5:
            pitchff = pitchf.clone()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)

        p_len = torch.tensor([p_len], device=self.device).long()
        with torch.no_grad():
            audio1 = (
                (net_g.infer(feats.float(), p_len, pitch, pitchf, sid)[0][0, 0])
                .data.cpu()
                .float()
                .numpy()
            )

        if protect < 0.5:
            del feats0

        del feats, padding_mask
        # empty_cache на каждом сегменте только тормозит: аллокатор PyTorch сам
        # переиспользует блоки, а cudaFree синхронизирует GPU. Итоговая очистка
        # остаётся в конце pipeline().
        return audio1

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        pitch,
        f0_min,
        f0_max,
        f0_method,
        file_index,
        index_rate,
        volume_envelope,
        protect,
        check_cancel=None,
        preloaded_index=None,
    ):
        """Основной конвейер для преобразования аудио.

        check_cancel — необязательная контрольная точка: вызывается на
        границах этапов и сегментов и бросает исключение, если запрос устарел.
        preloaded_index — готовая пара (index, big_npy) из пакетной конвертации:
        индекс читается один раз на пакет, а не на каждый файл.
        """
        index = big_npy = None
        if preloaded_index is not None:
            # Пакетная конвертация читает индекс один раз и передаёт готовым.
            index, big_npy = preloaded_index
        elif index_rate != 0:
            index, big_npy = load_faiss_index(file_index)

        opt_ts = []
        # Пик после фильтра может выйти за ±1: приводим к номинальному диапазону
        # до анализа — F0 и ContentVec видят те же уровни, что и при обучении.
        audio = limit_peak(signal.filtfilt(bh, ah, audio))
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")

        if audio_pad.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)

            for i in range(self.window):
                audio_sum += audio_pad[i : i - self.window]

            for t in range(self.t_center, audio.shape[0], self.t_center):
                segment = audio_sum[t - self.t_query : t + self.t_query]
                min_index = int(np.abs(segment).argmin())
                opt_ts.append(t - self.t_query + min_index)

        s = 0
        t = None
        audio_opt = []
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window
        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()

        pitch, pitchf = self.get_f0(audio_pad, p_len, pitch, f0_min, f0_max, f0_method)
        if check_cancel is not None:
            check_cancel()
        pitch = pitch[:p_len]
        pitchf = pitchf[:p_len]

        if self.device == "mps":
            pitchf = pitchf.astype(np.float32)

        pitch_tensor = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
        pitchf_tensor = torch.tensor(pitchf, device=self.device).unsqueeze(0).float()

        for t in tqdm(opt_ts, desc="Конвертация"):
            # Новый запрос обрывает этот на границе сегмента.
            if check_cancel is not None:
                check_cancel()
            t = t // self.window * self.window

            audio_segment = audio_pad[s : t + self.t_pad2]
            pitch_segment = pitch_tensor[
                :, s // self.window : (t + self.t_pad2) // self.window
            ]
            pitchf_segment = pitchf_tensor[
                :, s // self.window : (t + self.t_pad2) // self.window
            ]

            audio_opt.append(
                self.vc(
                    model,
                    net_g,
                    sid,
                    audio_segment,
                    pitch_segment,
                    pitchf_segment,
                    index,
                    big_npy,
                    index_rate,
                    protect,
                )[self.t_pad_tgt : -self.t_pad_tgt],
            )
            s = t

        if check_cancel is not None:
            check_cancel()

        pitch_segment = (
            pitch_tensor[:, t // self.window :] if t is not None else pitch_tensor
        )
        pitchf_segment = (
            pitchf_tensor[:, t // self.window :] if t is not None else pitchf_tensor
        )

        audio_opt.append(
            self.vc(
                model,
                net_g,
                sid,
                audio_pad[t:],
                pitch_segment,
                pitchf_segment,
                index,
                big_npy,
                index_rate,
                protect,
            )[self.t_pad_tgt : -self.t_pad_tgt],
        )

        audio_opt = np.concatenate(audio_opt)
        # Склейки и округление //window дают ±доли окна на хвосте;
        # приводим длину ровно к входной, чтобы тайминги не плыли.
        expected = int(round(audio.shape[0] * self.tgt_sr / self.sample_rate))
        if audio_opt.shape[0] > expected:
            audio_opt = audio_opt[:expected]
        elif audio_opt.shape[0] < expected:
            audio_opt = np.pad(audio_opt, (0, expected - audio_opt.shape[0]))
        if volume_envelope != 1:
            audio_opt = AudioProcessor.change_rms(
                audio, self.sample_rate, audio_opt, self.tgt_sr, volume_envelope
            )

        audio_opt = limit_peak(audio_opt)

        del sid, pitch_tensor, pitchf_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return audio_opt
