import os
import sys
import threading
import time
from multiprocessing import cpu_count

import faiss
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

exp_dir = str(sys.argv[1])
index_algorithm = str(sys.argv[2])


def _run_with_timer(label: str, func, *args) -> None:
    r"""Выполняет func(*args) в фоновом потоке, показывая живой таймер.

    Строка с ведущим "\r" — живой прогресс: журнал задачи обновляет её
    на месте, как tqdm-бар; итоговая строка встаёт на её место.
    """
    done = threading.Event()
    failure = []

    def _work():
        try:
            func(*args)
        except BaseException as error:  # noqa: BLE001 — пробрасываем в основной поток
            failure.append(error)
        finally:
            done.set()

    threading.Thread(target=_work, daemon=True).start()
    start = time.monotonic()
    while not done.wait(1.0):
        seconds = int(time.monotonic() - start)
        print(f"\r{label}… {seconds // 60}:{seconds % 60:02d}", end="", flush=True)
    seconds = int(time.monotonic() - start)
    if failure:
        raise failure[0]
    print(f"\r{label} — готово за {seconds // 60}:{seconds % 60:02d}")


try:
    print("\n[3/3] - Запуск процесса генерации индекса...")
    feature_dir = os.path.join(exp_dir, "data", "features")
    model_name = os.path.basename(exp_dir)

    index_filename = f"{model_name}.index"
    index_filepath = os.path.join(exp_dir, index_filename)

    if os.path.exists(index_filepath):
        print(f"✓ Индекс уже существует - '{index_filepath}'. Пропускаем генерацию.")
    else:
        npys = []

        # Проверяем, есть ли подпапки (мульти-спикер)
        speaker_dirs = [
            d
            for d in os.listdir(feature_dir)
            if os.path.isdir(os.path.join(feature_dir, d))
        ]

        files_to_process = []
        if speaker_dirs:
            for speaker_dir in speaker_dirs:
                speaker_feature_dir = os.path.join(feature_dir, speaker_dir)
                for f in os.listdir(speaker_feature_dir):
                    if f.endswith(".npy"):
                        files_to_process.append(os.path.join(speaker_feature_dir, f))
        else:
            for f in os.listdir(feature_dir):
                if f.endswith(".npy"):
                    files_to_process.append(os.path.join(feature_dir, f))

        files_to_process.sort()

        # ncols фиксируем, чтобы при сломанном определении ширины терминала tqdm не игнорировал bar_format
        for file_path in tqdm(
            files_to_process,
            desc="Загрузка признаков HuBERT",
            bar_format="{desc}: {n}/{total}",
            ncols=80,
        ):
            phone = np.load(file_path)
            npys.append(phone)

        big_npy = np.concatenate(npys, axis=0)
        # Список держит вторую полную копию всех признаков до конца процесса —
        # освобождаем сразу: данные уже слиты в big_npy.
        del npys

        big_npy_idx = np.arange(big_npy.shape[0])
        np.random.shuffle(big_npy_idx)
        big_npy = big_npy[big_npy_idx]

        total = big_npy.shape[0]
        # Faiss — все векторы (размер растёт с датасетом), KMeans — всегда
        # 10 000 центроидов (~30 МБ), Auto — сжатие только свыше 200 000 векторов.
        if index_algorithm == "KMeans" or (index_algorithm == "Auto" and total > 2e5):
            clusters = min(10000, total)
            if clusters < total:
                print(f"KMeans: {total} векторов → {clusters} центроидов")
                kmeans = MiniBatchKMeans(
                    n_clusters=clusters,
                    verbose=False,
                    batch_size=256 * cpu_count(),
                    compute_labels=False,
                    init="random",
                )
                _run_with_timer("KMeans: обучение центроидов", kmeans.fit, big_npy)
                big_npy = kmeans.cluster_centers_

        n_ivf = min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39)

        index_added = faiss.index_factory(768, f"IVF{n_ivf},Flat")
        index_ivf_added = faiss.extract_index_ivf(index_added)
        index_ivf_added.nprobe = 1

        _run_with_timer("Обучение индекса", index_added.train, big_npy)

        batch_size_add = 8192
        for i in tqdm(
            range(0, big_npy.shape[0], batch_size_add),
            desc="Добавление векторов в индекс",
            bar_format="{desc}: {n}/{total}",
            ncols=80,
        ):
            index_added.add(big_npy[i : i + batch_size_add])

        faiss.write_index(index_added, index_filepath)
        size_mb = os.path.getsize(index_filepath) / 1024 / 1024
        print(f"✓ Индекс успешно сохранен - '{index_filepath}' ({size_mb:.1f} МБ)")

except Exception as error:
    print(f"Произошла ошибка при извлечении индекса: {error}")
    print(
        "Если вы запускаете этот код в виртуальной среде, убедитесь, что у вас достаточно GPU для генерации файла индекса."
    )
    sys.exit(1)
