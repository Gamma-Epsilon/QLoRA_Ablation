"""Объединение всех модулей и запуск эксперимента"""


import argparse
import gc
import torch

from pathlib import Path

from config import (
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


def run_experiment(double_quant: bool, mode: str, results_dir: Path):
    """Проводит полный цикл эксперимента и сохраняет измеренные метрики"""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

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
