"""Configuration loader and validator for LoRA/QLoRA fine-tuning (T-10)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

VALID_QUANTIZATION_MODES: tuple[str, ...] = ("4bit", "fp16")
VALID_4BIT_QUANT_TYPES: tuple[str, ...] = ("nf4", "fp4")
VALID_COMPUTE_DTYPES: tuple[str, ...] = ("float16", "bfloat16")


@dataclass(frozen=True)
class ModelConfig:
    """Base model and quantization configuration."""

    base_model_id: str
    quantization_mode: str
    bnb_4bit_quant_type: str
    bnb_4bit_compute_dtype: str
    bnb_4bit_use_double_quant: bool


@dataclass(frozen=True)
class LoraConfig:
    """LoRA adapter hyperparameters."""

    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class DataConfig:
    """Dataset, split sizes, and deterministic preprocessing configuration."""

    dataset_id: str
    dataset_revision: str
    source_lang: str
    target_lang: str
    train_size: int
    val_size: int
    test_size: int
    max_seq_length: int
    min_chars: int
    max_chars: int
    deduplicate: bool


@dataclass(frozen=True)
class TrainingConfig:
    """Fine-tuning loop hyperparameters."""

    learning_rate: float
    batch_size: int
    gradient_accumulation_steps: int
    num_epochs: int
    max_steps: int
    warmup_ratio: float
    weight_decay: float
    optimizer: str
    eval_steps: int
    save_steps: int


@dataclass(frozen=True)
class LoraFineTuneConfig:
    """Top-level fine-tuning configuration."""

    seed: int
    model: ModelConfig
    lora: LoraConfig
    data: DataConfig
    training: TrainingConfig


def _require_mapping(parent: dict[str, Any], key: str) -> dict[str, Any]:
    if key not in parent:
        raise ValueError(f"Missing required config section: '{key}'")
    value = parent[key]
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{key}' must be a mapping, got {type(value).__name__}")
    return value


def _require_str(section: dict[str, Any], key: str) -> str:
    if key not in section:
        raise ValueError(f"Missing required config key: '{key}'")
    value = section[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value


def _require_bool(section: dict[str, Any], key: str) -> bool:
    if key not in section:
        raise ValueError(f"Missing required config key: '{key}'")
    value = section[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a bool, got {type(value).__name__}")
    return value


def _require_int(section: dict[str, Any], key: str, min_value: int | None = None) -> int:
    if key not in section:
        raise ValueError(f"Missing required config key: '{key}'")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"Config key '{key}' must be >= {min_value}, got {value}")
    return value


def _require_float(
    section: dict[str, Any],
    key: str,
    min_value: float | None = None,
    max_exclusive: float | None = None,
) -> float:
    if key not in section:
        raise ValueError(f"Missing required config key: '{key}'")
    value = section[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a float, got {type(value).__name__}")
    fval = float(value)
    if min_value is not None and fval < min_value:
        raise ValueError(f"Config key '{key}' must be >= {min_value}, got {fval}")
    if max_exclusive is not None and fval >= max_exclusive:
        raise ValueError(f"Config key '{key}' must be < {max_exclusive}, got {fval}")
    return fval


def _require_str_list(section: dict[str, Any], key: str) -> tuple[str, ...]:
    if key not in section:
        raise ValueError(f"Missing required config key: '{key}'")
    value = section[key]
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x.strip() for x in value):
        raise ValueError(f"Config key '{key}' must be a non-empty list of strings")
    return tuple(value)


def load_lora_config(path: str | Path) -> LoraFineTuneConfig:
    """Load and validate a LoRA/QLoRA YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")

    seed = _require_int(raw, "seed", min_value=0)
    model_raw = _require_mapping(raw, "model")
    lora_raw = _require_mapping(raw, "lora")
    data_raw = _require_mapping(raw, "data")
    train_raw = _require_mapping(raw, "training")

    quant_mode = _require_str(model_raw, "quantization_mode")
    if quant_mode not in VALID_QUANTIZATION_MODES:
        raise ValueError(
            f"Config key 'quantization_mode' must be one of {VALID_QUANTIZATION_MODES}, got '{quant_mode}'"
        )

    quant_type = _require_str(model_raw, "bnb_4bit_quant_type")
    if quant_type not in VALID_4BIT_QUANT_TYPES:
        raise ValueError(
            f"Config key 'bnb_4bit_quant_type' must be one of {VALID_4BIT_QUANT_TYPES}, got '{quant_type}'"
        )

    compute_dtype = _require_str(model_raw, "bnb_4bit_compute_dtype")
    if compute_dtype not in VALID_COMPUTE_DTYPES:
        raise ValueError(
            f"Config key 'bnb_4bit_compute_dtype' must be one of {VALID_COMPUTE_DTYPES}, got '{compute_dtype}'"
        )

    model = ModelConfig(
        base_model_id=_require_str(model_raw, "base_model_id"),
        quantization_mode=quant_mode,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=_require_bool(model_raw, "bnb_4bit_use_double_quant"),
    )

    lora = LoraConfig(
        r=_require_int(lora_raw, "r", min_value=1),
        alpha=_require_int(lora_raw, "alpha", min_value=1),
        dropout=_require_float(lora_raw, "dropout", min_value=0.0, max_exclusive=1.0),
        target_modules=_require_str_list(lora_raw, "target_modules"),
    )

    min_chars = _require_int(data_raw, "min_chars", min_value=1)
    max_chars = _require_int(data_raw, "max_chars", min_value=min_chars)
    data = DataConfig(
        dataset_id=_require_str(data_raw, "dataset_id"),
        dataset_revision=_require_str(data_raw, "dataset_revision"),
        source_lang=_require_str(data_raw, "source_lang"),
        target_lang=_require_str(data_raw, "target_lang"),
        train_size=_require_int(data_raw, "train_size", min_value=1),
        val_size=_require_int(data_raw, "val_size", min_value=1),
        test_size=_require_int(data_raw, "test_size", min_value=1),
        max_seq_length=_require_int(data_raw, "max_seq_length", min_value=16),
        min_chars=min_chars,
        max_chars=max_chars,
        deduplicate=_require_bool(data_raw, "deduplicate"),
    )

    training = TrainingConfig(
        learning_rate=_require_float(train_raw, "learning_rate", min_value=1e-9),
        batch_size=_require_int(train_raw, "batch_size", min_value=1),
        gradient_accumulation_steps=_require_int(train_raw, "gradient_accumulation_steps", min_value=1),
        num_epochs=_require_int(train_raw, "num_epochs", min_value=1),
        max_steps=_require_int(train_raw, "max_steps", min_value=-1),
        warmup_ratio=_require_float(train_raw, "warmup_ratio", min_value=0.0, max_exclusive=1.0),
        weight_decay=_require_float(train_raw, "weight_decay", min_value=0.0),
        optimizer=_require_str(train_raw, "optimizer"),
        eval_steps=_require_int(train_raw, "eval_steps", min_value=1),
        save_steps=_require_int(train_raw, "save_steps", min_value=1),
    )

    return LoraFineTuneConfig(
        seed=seed,
        model=model,
        lora=lora,
        data=data,
        training=training,
    )
