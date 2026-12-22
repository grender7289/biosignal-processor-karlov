# signal_processor.py
"""Ядро обработки ЭКГ: фильтрация, поиск R-пиков, расчёт признаков.

Модуль содержит только «чистые функции» и не зависит от FastAPI/Flask.
"""
import numpy as np

import config


def filter_signal(raw_data: np.ndarray, fs: float, **kwargs) -> np.ndarray:
    """Фильтрация сигнала (пока заглушка — сигнал без изменений)."""
    filtered_data = raw_data.copy()
    return filtered_data


def detect_events(filtered_data: np.ndarray, fs: float, **kwargs) -> list:
    """Локализация R-пиков (пока заглушка)."""
    event_indices = []
    return event_indices


def extract_features(filtered_data: np.ndarray, event_indices: list,
                     fs: float) -> dict:
    """Расчёт признаков (пока только базовая статистика)."""
    features = {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
    }
    return features


def process_biosignal(raw_signal_list: list,
                      fs: float = config.DEFAULT_FS) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)

    # Этап 1: очистка от шумов
    filtered_np = filter_signal(raw_np, fs)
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
