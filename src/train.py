"""Процесс дообучения модели"""


from transformers import Trainer, TrainingArguments

from src.data import create_data_collator

from config import (
    SEED,
    NUM_EPOCHS,
    BATCH_SIZE,
    EVAL_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    OPTIMIZER,
    LR_SCHEDULER_TYPE,
    GRADIENT_CHECKPOINTING,
    FP16,
    LOGGING_STEPS,
    CHECKPOINTS_DIR
)


def create_training_arguments(
    output_dir=CHECKPOINTS_DIR,
    logging_steps=LOGGING_STEPS
):
    """Создаёт конфигурацию процесса дообучения модели"""

    training_arguments = TrainingArguments(

        # Основные параметры обучения
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        # Параметры оптимизации
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_RATIO,
        optim=OPTIMIZER,
        lr_scheduler_type=LR_SCHEDULER_TYPE,
        max_grad_norm=1.0,

        # Параметры экономии видеопамяти
        fp16=FP16,
        bf16=False,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Параметры валидации
        eval_strategy="no",
        prediction_loss_only=True,
        label_names=["labels"],

        # Параметры журналирования
        logging_strategy="steps",
        logging_steps=logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        report_to="none",

        # Параметры сохранения
        save_strategy="no",

        # Параметры воспроизводимости
        seed=SEED,
        data_seed=SEED,

        # Дополнительные параметры
        remove_unused_columns=False,
        dataloader_num_workers=0,
        skip_memory_metrics=True

    )  # Конфигурация обучения

    return training_arguments


def create_trainer(
    model,
    tokenizer,
    train_dataset,
    val_dataset,
    output_dir=CHECKPOINTS_DIR,
    logging_steps=LOGGING_STEPS
):
    """Создаёт объект Trainer для обучения и валидации модели"""

    training_arguments = create_training_arguments(
        output_dir,
        logging_steps
    )  # Конфигурация обучения

    data_collator = create_data_collator(
        tokenizer
    )  # Обработчик обучающих и валидационных батчей

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator
    )  # Объект управления процессом обучения

    return trainer
