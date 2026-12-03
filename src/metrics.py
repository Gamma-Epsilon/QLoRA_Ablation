"""Измерение памяти, времени и качества"""

import gc
import json
import math
import time
import platform
import subprocess
import torch

from pathlib import Path
from importlib.metadata import version

import config


def bytes_to_mib(value):
    """Переводит количество байтов в мебибайты"""

    return value / (1024 ** 2)


def get_allocated_memory():
    """Возвращает текущий объём выделенной PyTorch видеопамяти в MiB"""

    torch.cuda.synchronize()

    allocated_memory = torch.cuda.memory_allocated()  # Выделенная видеопамять в байтах

    return bytes_to_mib(allocated_memory)


def get_environment_info():
    """Собирает информацию об аппаратном и программном окружении"""

    gpu_properties = torch.cuda.get_device_properties(0)  # Характеристики видеокарты

    project_root = Path(__file__).resolve().parents[1]  # Корневая директория проекта
    git_commit = None  # SHA коммита исходного кода
    git_dirty = None  # Наличие изменений в отслеживаемых файлах
    git_error = None  # Причина невозможности подтвердить версию исходного кода

    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True
        ).stdout.strip()
        git_dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError) as error:
        git_error = str(error)
        if isinstance(error, subprocess.CalledProcessError):
            git_error += f": {error.stderr.strip()}"

    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "bitsandbytes": version("bitsandbytes"),
        "peft": version("peft"),
        "accelerate": version("accelerate"),
        "datasets": version("datasets"),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "matplotlib": version("matplotlib"),
        "huggingface-hub": version("huggingface-hub"),
        "tokenizers": version("tokenizers"),
        "safetensors": version("safetensors"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "git_error": git_error,
        "cuda": torch.version.cuda,
        "gpu": gpu_properties.name,
        "gpu_total_memory_mib": bytes_to_mib(gpu_properties.total_memory)
    }  # Информация об окружении

    return environment


def get_experiment_config(trainer, double_quant):
    """Собирает параметры текущего эксперимента"""

    experiment_config = {
        name: value
        for name, value in vars(config).items()
        if name.isupper() and not name.startswith("_")
    }  # Параметры из конфигурационного файла

    # Добавляем фактические параметры запуска
    experiment_config["DOUBLE_QUANT"] = double_quant
    experiment_config["TRAIN_SIZE"] = len(trainer.train_dataset)
    experiment_config["VAL_SIZE"] = len(trainer.eval_dataset)
    experiment_config["LOGGING_STEPS"] = trainer.args.logging_steps

    return experiment_config


def get_training_history(trainer):
    """Извлекает историю изменения функции потерь во время обучения"""

    training_history = []  # История обучения

    for entry in trainer.state.log_history:
        if "loss" in entry:
            training_history.append({
                "step": int(entry["step"]),
                "loss": float(entry["loss"]),
                "learning_rate": float(entry["learning_rate"])
            })

    return training_history


def measure_training(trainer, double_quant, model_memory_mib):
    """Проводит обучение и валидацию модели с измерением исследуемых метрик"""

    # Проводим начальную валидацию
    initial_metrics = trainer.evaluate()  # Метрики модели до обучения

    # Освобождаем неиспользуемую память после валидации
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    # Сбрасываем счётчики пиковой памяти перед обучением
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()  # Время начала обучения

    train_output = trainer.train()  # Результаты обучения

    # Ожидаем завершения всех вычислений GPU
    torch.cuda.synchronize()

    end_time = time.perf_counter()  # Время окончания обучения

    training_time = end_time - start_time  # Продолжительность обучения в секундах

    peak_vram = bytes_to_mib(
        torch.cuda.max_memory_allocated()
    )  # Пиковый объём выделенной видеопамяти

    peak_reserved_vram = bytes_to_mib(
        torch.cuda.max_memory_reserved()
    )  # Пиковый объём зарезервированной видеопамяти

    training_history = get_training_history(trainer)  # История обучения

    # Проводим итоговую валидацию после завершения замеров
    final_metrics = trainer.evaluate()  # Метрики модели после обучения

    trainable_parameters, total_parameters = (
        trainer.model.get_nb_trainable_parameters()
    )  # Количество обучаемых и всех параметров модели

    metrics = {
        "model_memory_mib": float(model_memory_mib),
        "peak_vram_mib": peak_vram,
        "peak_reserved_vram_mib": peak_reserved_vram,
        "training_time_seconds": training_time,
        "training_loss": float(train_output.training_loss),
        "initial_validation_loss": float(initial_metrics["eval_loss"]),
        "final_validation_loss": float(final_metrics["eval_loss"]),
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_percentage": trainable_parameters / total_parameters * 100,
        "training_steps": trainer.state.global_step
    }  # Измеренные метрики эксперимента

    # Проверяем отсутствие некорректных числовых значений
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise RuntimeError(f"Invalid metric: {name} = {value}")

    results = {
        "double_quant": double_quant,
        "configuration": get_experiment_config(trainer, double_quant),
        "environment": get_environment_info(),
        "metrics": metrics,
        "training_history": training_history
    }  # Полные результаты эксперимента

    return results


def save_results(results, file_path):
    """Сохраняет результаты эксперимента в JSON-файл"""

    path = Path(file_path)  # Путь к файлу результатов

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(f"Results saved to: {path}")


def print_results(results):
    """Выводит основные метрики эксперимента в консоль"""

    metrics = results["metrics"]  # Измеренные метрики

    print("\nExperiment results")
    print("-" * 50)

    print("Double Quantization:", results["double_quant"])
    print(f"Model memory: {metrics['model_memory_mib']:.2f} MiB")
    print(f"Peak VRAM: {metrics['peak_vram_mib']:.2f} MiB")
    print(f"Peak Reserved VRAM: {metrics['peak_reserved_vram_mib']:.2f} MiB")
    print(f"Training time: {metrics['training_time_seconds']:.2f} s")
    print(f"Training loss: {metrics['training_loss']:.6f}")
    print(f"Initial validation loss: {metrics['initial_validation_loss']:.6f}")
    print(f"Final validation loss: {metrics['final_validation_loss']:.6f}")
    print(f"Trainable parameters: {metrics['trainable_parameters']:,}")
    print(f"Total parameters: {metrics['total_parameters']:,}")
    print(f"Trainable percentage: {metrics['trainable_percentage']:.4f}%")
    print(f"Training steps: {metrics['training_steps']}")

    print("-" * 50)
