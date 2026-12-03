"""Загрузка модели, квантование, подключение LoRA"""


import torch
import bitsandbytes as bnb

from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from config import (
    MODEL_NAME,
    MODEL_REVISION,
    LOAD_IN_4BIT,
    QUANT_TYPE,
    COMPUTE_DTYPE,
    LORA_RANK,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_TARGET_MODULES,
    GRADIENT_CHECKPOINTING,
    SEED
)


def create_quantization_config(double_quant: bool):
    """Создаёт конфигурацию квантования базовой модели"""

    compute_dtype = getattr(torch, COMPUTE_DTYPE)  # Тип данных для вычислений

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_quant_type=QUANT_TYPE,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=double_quant
    )  # Конфигурация квантования

    return quantization_config


def load_base_model(double_quant: bool):
    """Загружает предобученную модель и выполняет квантование её весов"""

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    quantization_config = create_quantization_config(
        double_quant
    )  # Конфигурация квантования

    compute_dtype = getattr(torch, COMPUTE_DTYPE)  # Вычислительный тип данных

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        quantization_config=quantization_config,
        dtype=compute_dtype,
        device_map={"": 0}
    )  # Предобученная квантованная модель

    model.config.use_cache = False

    return model


def create_lora_config():
    """Создаёт конфигурацию обучаемых LoRA-адаптеров"""

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )  # Конфигурация LoRA-адаптеров

    return lora_config


def prepare_model(double_quant: bool):
    """Подготавливает квантованную модель к параметрически эффективному дообучению"""

    set_seed(SEED)

    model = load_base_model(double_quant)  # Квантованная базовая модель

    # Замораживаем параметры базовой модели и подготавливаем её к обучению
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=GRADIENT_CHECKPOINTING,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = create_lora_config()  # Конфигурация адаптеров

    # Подключаем обучаемые LoRA-адаптеры
    model = get_peft_model(model, lora_config)

    return model


def check_quantization(model, double_quant: bool):
    """Проверяет тип квантования и состояние Double Quantization во всех квантованных слоях"""

    quantized_layers = 0  # Количество квантованных линейных слоёв
    double_quantized_layers = 0  # Количество слоёв с Double Quantization

    for layer in model.modules():
        if isinstance(layer, bnb.nn.Linear4bit):
            quantized_layers += 1

            quant_state = layer.weight.quant_state  # Состояние квантования весов

            if quant_state is None:
                raise RuntimeError("Quantization state is missing")

            if quant_state.quant_type != QUANT_TYPE:
                raise RuntimeError("Incorrect quantization type")

            if quant_state.nested:
                double_quantized_layers += 1

            if quant_state.nested != double_quant:
                raise RuntimeError("Incorrect Double Quantization state")

    if quantized_layers == 0:
        raise RuntimeError("No quantized layers found")

    print("Quantized layers:", quantized_layers)
    print("Double quantized layers:", double_quantized_layers)
    print("Quantization test passed")
