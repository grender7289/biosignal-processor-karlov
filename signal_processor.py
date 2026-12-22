# signal_processor.py
"""Ядро обработки ЭКГ (вариант 6).

Конвейер:
    1. filter_signal     — полосовой фильтр Баттерворта 2-го порядка, 5–15 Гц;
    2. detect_events     — локализация R-пиков: первая разность ->
                           возведение в квадрат -> скользящее интегрирование
                           (окно 150 мс) -> пороговый поиск пиков ->
                           уточнение вершины на отфильтрованном сигнале;
    3. extract_features  — индекс триангулярности ЭКГ и средняя ЧСС.

Модуль содержит только «чистые функции» и не зависит от FastAPI/Flask.
"""
import numpy as np
from scipy import signal as sp_signal

import config


# ------------------------------------------------------------ Фильтрация
def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Полосовая фильтрация ЭКГ фильтром Баттерворта (по умолчанию 2-го
    порядка, 5–15 Гц).

    Фильтр применяется в прямом и обратном направлении (sosfiltfilt), поэтому
    фазовый сдвиг равен нулю и вершины R-зубцов не смещаются по времени.

    Необязательные параметры (kwargs): lowcut, highcut (Гц), order.
    """
    lowcut = kwargs.get("lowcut") or config.FILTER_LOW_HZ
    highcut = kwargs.get("highcut") or config.FILTER_HIGH_HZ
    order = int(kwargs.get("order") or config.FILTER_ORDER)

    if fs <= 0:
        raise ValueError("Частота дискретизации должна быть положительной")
    nyquist = fs / 2.0
    if not 0 < lowcut < highcut < nyquist:
        raise ValueError(
            f"Полоса {lowcut}–{highcut} Гц недопустима при fs={fs} Гц "
            f"(должно выполняться 0 < low < high < {nyquist} Гц)")

    sos = sp_signal.butter(order, [lowcut, highcut], btype="bandpass",
                           fs=fs, output="sos")
    # sosfiltfilt требует длину сигнала больше внутреннего «отступа» (padlen)
    min_len = 3 * (2 * sos.shape[0] + 1) + 1
    if len(raw_data) < min_len:
        raise ValueError(
            f"Сигнал слишком короткий: {len(raw_data)} отсчётов "
            f"(минимум {min_len})")

    return sp_signal.sosfiltfilt(sos, raw_data)


# ----------------------------------------------------------- Детекция R
def _integrated_energy(filtered_data: np.ndarray, fs: float) -> np.ndarray:
    """Первая разность -> квадрат -> скользящее интегрирование (150 мс)."""
    derivative = np.diff(filtered_data, prepend=filtered_data[0])
    squared = derivative ** 2
    window = max(1, int(round(config.MWI_WINDOW_S * fs)))
    kernel = np.ones(window) / window
    # mode="same" — окно центрировано, пик энергии приходится на QRS
    return np.convolve(squared, kernel, mode="same")


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Локализация R-пиков.

    Возвращает список индексов (int) вершин R-зубцов на ОТФИЛЬТРОВАННОМ
    сигнале. Пики ищутся на интегрированной энергии производной, затем
    каждый уточняется до локального максимума filtered_data.
    """
    n = len(filtered_data)
    if n < 2:
        return []

    energy = _integrated_energy(filtered_data, fs)
    reference = np.percentile(energy, config.THRESHOLD_PERCENTILE)
    if reference <= 0:
        return []
    threshold = config.THRESHOLD_RATIO * reference

    refractory = max(1, int(round(config.REFRACTORY_PERIOD_S * fs)))
    coarse, _ = sp_signal.find_peaks(energy, height=threshold,
                                     distance=refractory)

    # Уточнение: вершина R — максимум отфильтрованного сигнала возле пика
    half = max(1, int(round(config.REFINE_HALF_WINDOW_S * fs)))
    refined = []
    for idx in coarse:
        lo, hi = max(0, idx - half), min(n, idx + half + 1)
        refined.append(lo + int(np.argmax(filtered_data[lo:hi])))

    # Удаляем дубли и пики, оказавшиеся ближе рефрактерного периода
    result = []
    for idx in sorted(set(refined)):
        if result and idx - result[-1] < refractory:
            if filtered_data[idx] > filtered_data[result[-1]]:
                result[-1] = idx
            continue
        result.append(idx)

    return [int(i) for i in result]


# ------------------------------------------------------------- Признаки
def extract_features(filtered_data: np.ndarray, event_indices: list,
                     fs: float) -> dict:
    """Расчёт признаков варианта 6.

    - mean_hr_bpm        — средняя ЧСС, уд/мин (60 / средний RR);
    - triangular_index   — индекс триангулярности ЭКГ: число R-пиков,
                           делённое на высоту моды (максимального столбца)
                           гистограммы RR-интервалов с шагом 1/128 с.
    Дополнительно: mean_amplitude, std_amplitude, n_r_peaks, mean_rr_ms,
    rr_mode_height.
    """
    features = {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
        "n_r_peaks": int(len(event_indices)),
        "mean_hr_bpm": None,
        "mean_rr_ms": None,
        "rr_mode_height": None,
        "triangular_index": None,
    }

    if len(event_indices) < config.MIN_PEAKS_FOR_FEATURES:
        return features   # данных недостаточно для статистики RR

    rr = np.diff(np.asarray(event_indices, dtype=float)) / fs   # секунды
    mean_rr = float(np.mean(rr))

    bin_w = config.RR_HISTOGRAM_BIN_S
    edges = np.arange(np.floor(rr.min() / bin_w) * bin_w,
                      rr.max() + 2 * bin_w, bin_w)
    counts, _ = np.histogram(rr, bins=edges)
    mode_height = int(counts.max())

    features["mean_rr_ms"] = mean_rr * 1000.0
    features["mean_hr_bpm"] = 60.0 / mean_rr
    features["rr_mode_height"] = mode_height
    features["triangular_index"] = len(event_indices) / mode_height
    return features


# -------------------------------------------------------------- Конвейер
def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS,
                      **kwargs) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)

    # Этап 1: очистка от шумов
    filtered_np = filter_signal(raw_np, fs, **kwargs)
    # Этап 2: поиск событий / паттернов
    events = detect_events(filtered_np, fs)
    # Этап 3: расчёт признаков
    features = extract_features(filtered_np, events, fs)

    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
