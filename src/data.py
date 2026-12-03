"""Загрузка и подготовка датасета"""


from datasets import load_dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

from config import (
    MODEL_NAME,
    MODEL_REVISION,
    DATASET_NAME,
    DATASET_REVISION,
    TRAIN_SIZE,
    VAL_SIZE,
    MAX_SEQ_LENGTH,
    SEED
)


def load_tokenizer():
    """Загружает токенизатор предобученной модели"""

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION
    )  # Токенизатор модели

    # Настраиваем токен заполнения при его отсутствии
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


def format_prompt(example):
    """Формирует текст инструкции из исходного примера датасета"""

    instruction = example["instruction"].strip()  # Инструкция
    input_text = example["input"].strip()  # Дополнительные входные данные

    prompt = f"### Instruction:\n{instruction}\n\n"  # Входной текст модели

    if input_text:
        prompt += f"### Input:\n{input_text}\n\n"

    prompt += "### Response:\n"

    return prompt


def tokenize_example(example, tokenizer):
    """Токенизирует инструкцию и ответ, формирует входные данные и целевые значения"""

    prompt = format_prompt(example)  # Текст инструкции
    response = example["output"].strip()  # Ожидаемый ответ

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )  # Токены инструкции

    response_ids = tokenizer.encode(
        response,
        add_special_tokens=False
    )  # Токены ответа

    # Добавляем токен завершения последовательности
    response_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + response_ids  # Полная последовательность токенов

    attention_mask = [1] * len(input_ids)  # Маска внимания

    labels = [-100] * len(prompt_ids) + response_ids  # Целевые токены

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


def is_valid_example(example):
    """Проверяет допустимость длины последовательности и наличие токенов ответа"""

    sequence_length = len(example["input_ids"])  # Длина последовательности

    response_length = sum(
        label != -100 for label in example["labels"]
    )  # Количество целевых токенов

    return sequence_length <= MAX_SEQ_LENGTH and response_length > 1


def prepare_data():
    """Загружает датасет, токенизирует примеры и формирует обучающую и валидационную выборки"""

    tokenizer = load_tokenizer()  # Токенизатор модели

    dataset = load_dataset(
        DATASET_NAME,
        revision=DATASET_REVISION,
        split="train"
    )  # Исходный датасет

    dataset = dataset.shuffle(seed=SEED)

    required_size = TRAIN_SIZE + VAL_SIZE  # Необходимое количество примеров

    candidate_size = min(
        len(dataset),
        required_size * 2
    )  # Количество примеров с запасом для фильтрации

    dataset = dataset.select(range(candidate_size))

    # Токенизируем примеры и удаляем исходные текстовые поля
    dataset = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset"
    )

    # Исключаем слишком длинные последовательности и пустые ответы
    dataset = dataset.filter(
        is_valid_example,
        desc="Filtering dataset"
    )

    if len(dataset) < required_size:
        raise ValueError("Недостаточно подходящих примеров в датасете")

    train_dataset = dataset.select(
        range(TRAIN_SIZE)
    )  # Обучающая выборка

    val_dataset = dataset.select(
        range(TRAIN_SIZE, required_size)
    )  # Валидационная выборка

    return tokenizer, train_dataset, val_dataset


def create_data_collator(tokenizer):
    """Создаёт обработчик для объединения примеров в батчи и заполнения последовательностей"""

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt"
    )  # Обработчик батчей

    return data_collator
