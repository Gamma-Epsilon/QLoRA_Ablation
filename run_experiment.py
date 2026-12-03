"""Объединение всех модулей и запуск эксперимента"""


import argparse
import gc
import re
import subprocess
import torch

from pathlib import Path

from config import (
    MODEL_REVISION,
    DATASET_REVISION,
    TRAIN_SIZE,
    VAL_SIZE,
    LOGGING_STEPS,
    RESULTS_DIR,
    CHECKPOINTS_DIR
)

from src.data import prepare_data
from src.model import prepare_model, check_quantization
from src.train import create_trainer

from src.metrics import (
    get_allocated_memory,
    get_environment_info,
    measure_training,
    save_results,
    print_results
)


# Конфигурации режимов запуска
EXPERIMENT_MODES = {
    "smoke": {
        "train_size": 32,
        "val_size": 8,
        "logging_steps": 1
    },
    "pilot": {
        "train_size": 200,
        "val_size": 50,
        "logging_steps": 5
    },
    "full": {
        "train_size": TRAIN_SIZE,
        "val_size": VAL_SIZE,
        "logging_steps": LOGGING_STEPS
    }
}


def parse_arguments():
    """Обрабатывает аргументы командной строки"""

    parser = argparse.ArgumentParser(
        description="QLoRA Double Quantization Ablation Study"
    )  # Обработчик аргументов командной строки

    parser.add_argument(
        "--double-quant",
        type=str,
        choices=["true", "false"],
        required=True,
        help="Enable or disable Double Quantization"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["smoke", "pilot", "full"],
        default="smoke",
        help="Experiment mode"
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(RESULTS_DIR),
        help="Directory for experiment results"
    )

    return parser.parse_args()


def validate_environment():
    """Проверяет зафиксированные условия основного эксперимента без загрузки данных и модели"""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA availability: expected True, actual False")

    environment = get_environment_info()  # Фактическое окружение запуска

    if environment["gpu"] not in ("Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4"):
        raise RuntimeError(
            f"GPU: expected NVIDIA Tesla T4, actual {environment['gpu']!r}"
        )

    project_root = Path(__file__).resolve().parent  # Корневая директория проекта
    pinned_versions = {}  # Версии библиотек из файла зависимостей

    for line in (project_root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, expected = line.strip().split("==", 1)
            pinned_versions[name] = expected

    expected_versions = {"python": "3.13.16", "cuda": "13.0"}  # Условия Colab

    for name in (
        "torch", "transformers", "bitsandbytes", "peft", "accelerate", "datasets",
        "numpy", "pandas", "matplotlib", "huggingface-hub", "tokenizers", "safetensors"
    ):
        if name not in pinned_versions:
            raise RuntimeError(
                f"{name}: expected an exact version in requirements.txt, actual unpinned"
            )
        expected_versions[name] = pinned_versions[name]

    for name, expected in expected_versions.items():
        if environment[name] != expected:
            raise RuntimeError(
                f"{name}: expected {expected!r}, actual {environment[name]!r}"
            )

    if (environment["git_error"] is not None
            or not re.fullmatch(r"[0-9a-f]{40}", environment["git_commit"] or "")):
        raise RuntimeError(
            "Cannot confirm source code version: expected a full Git commit SHA, "
            f"actual {environment['git_commit']!r}; {environment['git_error']}"
        )

    try:
        source_changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             "*.py", "requirements.txt", ".gitignore"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True
        ).stdout.strip()  # Изменения в отслеживаемых исходных файлах
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"Git source status: expected verifiable clean sources, actual {error}"
        ) from error

    if source_changes:
        raise RuntimeError(
            f"Tracked source changes: expected none, actual:\n{source_changes}"
        )

    for name, revision in (("MODEL_REVISION", MODEL_REVISION),
                           ("DATASET_REVISION", DATASET_REVISION)):
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise RuntimeError(
                f"{name}: expected a full commit SHA, actual {revision!r}"
            )


def run_experiment(double_quant: bool, mode: str, results_dir: Path):
    """Проводит полный цикл эксперимента и сохраняет измеренные метрики"""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA availability: expected True, actual False")

    torch.cuda.set_device(0)

    mode_config = EXPERIMENT_MODES[mode]  # Конфигурация выбранного режима

    train_size = mode_config["train_size"]  # Размер обучающей выборки
    val_size = mode_config["val_size"]  # Размер валидационной выборки
    logging_steps = mode_config["logging_steps"]  # Интервал журналирования

    experiment_name = (
        "dq_on" if double_quant else "dq_off"
    )  # Название конфигурации эксперимента

    # Определяем путь для сохранения результатов
    if mode == "full":
        results_path = results_dir / f"{experiment_name}.json"
    else:
        results_path = results_dir / mode / f"{experiment_name}.json"

    # Предотвращаем случайную перезапись результатов
    if results_path.exists():
        raise FileExistsError(
            f"Results already exist: {results_path}"
        )

    if mode == "full":
        validate_environment()

    print("=" * 60)
    print("QLoRA Double Quantization Ablation Study")
    print("=" * 60)

    print("Experiment mode:", mode)
    print("Double Quantization:", double_quant)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Train size:", train_size)
    print("Validation size:", val_size)
    print("Results path:", results_path)

    # Подготавливаем датасет
    print("\n[1/5] Preparing dataset")

    tokenizer, train_dataset, val_dataset = prepare_data()

    train_dataset = train_dataset.select(
        range(train_size)
    )  # Обучающая выборка выбранного режима

    val_dataset = val_dataset.select(
        range(val_size)
    )  # Валидационная выборка выбранного режима

    # Освобождаем неиспользуемую память
    gc.collect()
    torch.cuda.empty_cache()

    initial_memory = get_allocated_memory()  # Память до загрузки модели

    # Загружаем и подготавливаем модель
    print("\n[2/5] Preparing model")

    model = prepare_model(double_quant)  # Квантованная модель с LoRA

    model_memory = (
        get_allocated_memory() - initial_memory
    )  # Память подготовленной модели в MiB

    check_quantization(model, double_quant)

    model.print_trainable_parameters()

    print(f"Model memory: {model_memory:.2f} MiB")

    # Создаём объект управления обучением
    print("\n[3/5] Creating trainer")

    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        output_dir=f"{CHECKPOINTS_DIR}/{mode}/{experiment_name}",
        logging_steps=logging_steps
    )  # Объект управления процессом обучения

    # Проводим обучение и измеряем метрики
    print("\n[4/5] Running experiment")

    results = measure_training(
        trainer=trainer,
        double_quant=double_quant,
        model_memory_mib=model_memory
    )  # Результаты эксперимента

    results["mode"] = mode

    # Сохраняем результаты эксперимента
    print("\n[5/5] Saving results")

    save_results(results, results_path)
    print_results(results)

    print("\nExperiment completed successfully")

    return results


def main():
    """Получает параметры запуска и инициирует проведение эксперимента"""

    args = parse_arguments()  # Аргументы командной строки

    double_quant = (
        args.double_quant == "true"
    )  # Состояние Double Quantization

    run_experiment(
        double_quant=double_quant,
        mode=args.mode,
        results_dir=args.results_dir
    )


if __name__ == "__main__":
    main()
