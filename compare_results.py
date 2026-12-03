import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")  # Построение графиков без графического интерфейса
import matplotlib.pyplot as plt
import pandas as pd


METRICS = [
    "model_memory_mib",
    "peak_vram_mib",
    "peak_reserved_vram_mib",
    "training_time_seconds",
    "training_loss",
    "initial_validation_loss",
    "final_validation_loss"
]  # Метрики для сравнения

STATES = {"OFF": False, "ON": True}  # Состояния Double Quantization
COLORS = {"OFF": "#4C78A8", "ON": "#2A9D78"}  # Цвета конфигураций


def load_result(path, double_quant):
    """Загружает JSON и проверяет состояние DQ и числовые метрики"""

    with path.open(encoding="utf-8") as file:
        result = json.load(file)  # Результаты одного запуска

    if (result["double_quant"] is not double_quant
            or result["configuration"]["DOUBLE_QUANT"] is not double_quant):
        raise ValueError(f"Incorrect DQ state: {path}")

    for name in METRICS + ["trainable_parameters", "total_parameters", "training_steps"]:
        value = result["metrics"][name]  # Значение проверяемой метрики
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid metric {name}: {path}")

    history = result["training_history"]  # История обучения
    steps = [entry["step"] for entry in history]  # Шаги журналирования
    if not steps or steps != sorted(set(steps)):
        raise ValueError(f"Invalid training steps: {path}")

    for entry in history:
        if not all(math.isfinite(entry[key]) for key in ("loss", "learning_rate")):
            raise ValueError(f"Invalid training history: {path}")

    return result


def load_experiments(results_dir):
    """Загружает одну пару экспериментов или все пары из директорий run_XX"""

    if not results_dir.is_dir():
        raise FileNotFoundError(results_dir)

    run_dirs = sorted(p for p in results_dir.glob("run_*") if p.is_dir())  # Повторения
    direct_pair = any((results_dir / f"dq_{state.lower()}.json").exists()
                      for state in STATES)  # Наличие JSON в корне

    if direct_pair and run_dirs:
        raise ValueError("Do not mix root JSON files and run_* directories")

    if not run_dirs:
        run_dirs = [results_dir]

    experiments = []  # Список всех загруженных запусков

    for run_dir in run_dirs:
        for state, double_quant in STATES.items():
            path = run_dir / f"dq_{state.lower()}.json"  # Путь к JSON
            result = load_result(path, double_quant)  # Данные запуска
            experiments.append({"run": run_dir.name, "dq": state, **result})

    return experiments


def validate_experiments(experiments):
    """Проверяет совпадение контролируемых условий во всех запусках"""

    reference = experiments[0]  # Первый запуск как эталон
    reference_config = reference["configuration"].copy()  # Эталонные параметры
    reference_config.pop("DOUBLE_QUANT")
    reference_steps = [entry["step"] for entry in reference["training_history"]]  # Шаги

    for experiment in experiments:
        config = experiment["configuration"].copy()  # Параметры текущего запуска
        config.pop("DOUBLE_QUANT")
        label = f"{experiment['run']}/{experiment['dq']}"  # Имя проверяемого запуска

        if config != reference_config:
            raise ValueError(f"Different configuration: {label}")
        if experiment["environment"] != reference["environment"]:
            raise ValueError(f"Different environment: {label}")
        if experiment["mode"] != reference["mode"]:
            raise ValueError(f"Different experiment mode: {label}")

        for key in ("trainable_parameters", "total_parameters", "training_steps"):
            if experiment["metrics"][key] != reference["metrics"][key]:
                raise ValueError(f"Different {key}: {label}")

        steps = [entry["step"] for entry in experiment["training_history"]]  # Шаги
        if steps != reference_steps:
            raise ValueError(f"Different logging steps: {label}")

    print("Experiment validation passed")


def create_tables(experiments):
    """Формирует таблицу отдельных запусков и сводную таблицу статистики"""

    runs = pd.DataFrame([
        {"run": item["run"], "dq": item["dq"], **item["metrics"]}
        for item in experiments
    ])  # Таблица отдельных измерений

    rows = []  # Строки сводной таблицы

    for metric in METRICS:
        off = runs.loc[runs["dq"] == "OFF", metric].tolist()  # Измерения DQ OFF
        on = runs.loc[runs["dq"] == "ON", metric].tolist()  # Измерения DQ ON
        off_mean = mean(off)  # Среднее без DQ
        on_mean = mean(on)  # Среднее с DQ
        difference = on_mean - off_mean  # Абсолютное изменение ON минус OFF

        rows.append({
            "metric": metric,
            "n": len(off),
            "off_mean": off_mean,
            "off_std": stdev(off) if len(off) > 1 else None,
            "on_mean": on_mean,
            "on_std": stdev(on) if len(on) > 1 else None,
            "difference": difference,
            "change_percent": difference / off_mean * 100 if off_mean != 0 else None
        })

    comparison = pd.DataFrame(rows)  # Сводная таблица
    return runs, comparison


def save_plot(fig, plots_dir, name):
    """Сохраняет график в растровом PNG и векторном PDF"""

    fig.tight_layout()
    fig.savefig(plots_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(plots_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_comparison(comparison, metrics, labels, ylabel, title, plots_dir, name):
    """Строит сгруппированную столбчатую диаграмму для выбранных метрик"""

    selected = comparison.set_index("metric").loc[metrics]  # Выбранные метрики
    positions = list(range(len(metrics)))  # Координаты групп столбцов
    width = 0.34  # Ширина столбца
    fig, ax = plt.subplots(figsize=(max(6, len(metrics) * 2.5), 4.5))  # Область графика

    upper_bound = 0  # Максимальная высота столбцов с учётом отклонений

    for state, offset in [("OFF", -width / 2), ("ON", width / 2)]:
        prefix = state.lower()  # Префикс столбцов в таблице
        values = selected[f"{prefix}_mean"].tolist()  # Средние значения
        errors = selected[f"{prefix}_std"].tolist() if selected["n"].min() > 1 else None  # SD
        bars = ax.bar([x + offset for x in positions], values, width,
                      yerr=errors, capsize=4, color=COLORS[state], label=f"DQ {state}")
        ax.bar_label(bars, fmt="%.2f" if ylabel != "Loss" else "%.4f", padding=4)
        upper_bound = max(upper_bound, max(v + e for v, e in zip(values, errors or [0] * len(values))))

    ax.set_xticks(positions, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, upper_bound * 1.18 if upper_bound > 0 else 1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    save_plot(fig, plots_dir, name)


def plot_training_history(experiments, plots_dir):
    """Строит график средней функции потерь по шагам оптимизатора"""

    history = pd.DataFrame([
        {"dq": item["dq"], **entry}
        for item in experiments for entry in item["training_history"]
    ])  # История всех запусков
    fig, ax = plt.subplots(figsize=(8, 4.5))  # Область графика

    for state in STATES:
        group = history.loc[history["dq"] == state]  # История одной конфигурации
        summary = group.groupby("step")["loss"].agg(["mean", "std", "count"])  # Статистика по шагам
        x = summary.index.to_numpy()  # Шаги оптимизатора
        y = summary["mean"].to_numpy()  # Средние значения функции потерь
        ax.plot(x, y, marker="o", markersize=3, color=COLORS[state],
                label=f"DQ {state}", linestyle="-" if state == "OFF" else "--")

        if summary["count"].min() > 1:
            sd = summary["std"].to_numpy()  # Стандартное отклонение
            ax.fill_between(x, y - sd, y + sd, color=COLORS[state], alpha=0.12)

    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("Training loss")
    ax.set_title("Training loss history")
    ax.legend()
    ax.grid(alpha=0.25)
    save_plot(fig, plots_dir, "training_loss")


def main():
    """Управляет загрузкой, проверкой, обработкой и визуализацией результатов"""

    parser = argparse.ArgumentParser(description="Compare QLoRA experiments")  # Параметры запуска
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()  # Аргументы командной строки
    results_dir = args.results_dir  # Директория входных и выходных данных
    plots_dir = results_dir / "plots"  # Директория графиков

    experiments = load_experiments(results_dir)  # Все запуски
    validate_experiments(experiments)
    runs, comparison = create_tables(experiments)  # Исходные и сводные таблицы

    plots_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(results_dir / "runs.csv", index=False)
    comparison.to_csv(results_dir / "comparison.csv", index=False)

    plot_comparison(comparison,
                    ["model_memory_mib", "peak_vram_mib", "peak_reserved_vram_mib"],
                    ["Model memory", "Peak allocated", "Peak reserved"],
                    "Memory (MiB)", "GPU memory consumption", plots_dir, "memory")
    plot_comparison(comparison, ["training_time_seconds"], ["Training"],
                    "Time (s)", "Training time", plots_dir, "training_time")
    plot_comparison(comparison, ["initial_validation_loss", "final_validation_loss"],
                    ["Before training", "After training"],
                    "Loss", "Validation loss", plots_dir, "validation_loss")
    plot_training_history(experiments, plots_dir)

    print(f"\nNumber of paired runs: {len(experiments) // 2}")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nResults saved to: {results_dir}")


if __name__ == "__main__":
    main()
