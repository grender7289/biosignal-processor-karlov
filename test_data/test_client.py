"""Тестовый клиент: отправляет raw_signal.txt на сервер, проверяет ответ
и строит два графика (исходный и очищенный сигналы с R-пиками).

Запуск (сервер должен работать):
    python test_data/test_client.py [--fs 250] [--no-show]
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8000/analyze"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(HERE / "raw_signal.txt"))
    parser.add_argument("--fs", type=float, default=250.0)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--no-show", action="store_true",
                        help="не открывать окно, только сохранить PNG")
    args = parser.parse_args()

    with open(args.file, "rb") as f:
        response = requests.post(args.url, params={"fs": args.fs},
                                 files={"file": (Path(args.file).name, f)},
                                 timeout=60)
    if response.status_code != 200:
        print("ОШИБКА:", response.status_code, response.text)
        return 1

    data = response.json()
    raw = np.array(data["raw_signal"])
    filtered = np.array(data["filtered_signal"])
    events = np.array(data["detected_events"], dtype=int)
    features = data["calculated_features"]
    t = np.arange(len(raw)) / args.fs

    # ---- автоматические проверки ответа
    assert data["status"] == "success"
    assert len(raw) == len(filtered) > 0
    assert len(events) > 0, "R-пики не найдены"
    assert features["mean_hr_bpm"] is not None
    assert 30 < features["mean_hr_bpm"] < 220, "ЧСС вне физиологических границ"
    assert features["triangular_index"] > 0
    print("Проверки пройдены.")
    print(f"R-пиков: {len(events)}")
    print(f"Средняя ЧСС: {features['mean_hr_bpm']:.1f} уд/мин")
    print(f"Индекс триангулярности: {features['triangular_index']:.2f}")

    # ---- графики
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(t, raw, lw=0.8)
    ax1.set_title("Исходный сигнал ЭКГ")
    ax1.set_ylabel("Амплитуда, усл. ед.")
    ax1.grid(alpha=0.3)

    ax2.plot(t, filtered, lw=0.8, color="tab:green")
    ax2.plot(events / args.fs, filtered[events], "rv", label="R-пики")
    ax2.set_title("Отфильтрованный сигнал (Баттерворт 2 пор., 5–15 Гц) "
                  f"| ЧСС = {features['mean_hr_bpm']:.1f} уд/мин, "
                  f"ТИ = {features['triangular_index']:.2f}")
    ax2.set_xlabel("Время, с")
    ax2.set_ylabel("Амплитуда, усл. ед.")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = HERE / "result_plot.png"
    fig.savefig(out, dpi=120)
    print("График сохранён:", out)
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
