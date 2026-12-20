"""Unit tests for LoRA configuration loading and validation (T-10)."""

from pathlib import Path

import pytest
import yaml

from src.finetune.config import LoraFineTuneConfig, load_lora_config

REPO_ROOT = Path(__file__).resolve().parent.parent
LORA_CONFIG_PATH = REPO_ROOT / "configs" / "lora.yaml"


def _load_raw_lora_yaml() -> dict:
    with LORA_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_yaml(path: Path, data: dict) -> Path:
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f)
    return path


def test_load_repo_lora_yaml_succeeds() -> None:
    """The repository's configs/lora.yaml loads cleanly with locked T-10 defaults."""
    cfg = load_lora_config(LORA_CONFIG_PATH)

    assert isinstance(cfg, LoraFineTuneConfig)
    assert cfg.seed == 42
    assert cfg.model.base_model_id == "Qwen/Qwen2.5-0.5B"
    assert cfg.model.quantization_mode == "4bit"
    assert cfg.lora.r == 16
    assert cfg.lora.alpha == 32
    assert len(cfg.lora.target_modules) > 0
    assert cfg.data.dataset_id == "cfilt/iitb-english-hindi"
    assert cfg.data.train_size == 5000
    assert cfg.data.val_size == 500
    assert cfg.data.test_size == 500
    assert cfg.training.batch_size == 4
    assert cfg.training.gradient_accumulation_steps == 4


def test_load_lora_config_supports_fp16_fallback(tmp_path: Path) -> None:
    """FP16 LoRA fallback mode is accepted as a valid quantization_mode."""
    raw = _load_raw_lora_yaml()
    raw["model"]["quantization_mode"] = "fp16"
    path = _write_yaml(tmp_path / "lora_fp16.yaml", raw)

    cfg = load_lora_config(path)
    assert cfg.model.quantization_mode == "fp16"


def test_load_lora_config_missing_file_raises(tmp_path: Path) -> None:
    """Missing config path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_lora_config(tmp_path / "does_not_exist.yaml")


@pytest.mark.parametrize("missing_section", ["model", "lora", "data", "training"])
def test_load_lora_config_missing_section_raises(tmp_path: Path, missing_section: str) -> None:
    """Missing any required top-level section raises ValueError."""
    raw = _load_raw_lora_yaml()
    del raw[missing_section]
    path = _write_yaml(tmp_path / "missing_section.yaml", raw)

    with pytest.raises(ValueError, match=missing_section):
        load_lora_config(path)


def test_load_lora_config_invalid_quantization_mode_raises(tmp_path: Path) -> None:
    """Unsupported quantization_mode raises ValueError."""
    raw = _load_raw_lora_yaml()
    raw["model"]["quantization_mode"] = "8bit"
    path = _write_yaml(tmp_path / "bad_quant.yaml", raw)

    with pytest.raises(ValueError, match="quantization_mode"):
        load_lora_config(path)


def test_load_lora_config_invalid_split_size_raises(tmp_path: Path) -> None:
    """Non-positive split sizes raise ValueError."""
    raw = _load_raw_lora_yaml()
    raw["data"]["test_size"] = 0
    path = _write_yaml(tmp_path / "bad_split.yaml", raw)

    with pytest.raises(ValueError, match="test_size"):
        load_lora_config(path)


def test_load_lora_config_invalid_types_raise(tmp_path: Path) -> None:
    """Wrong types (e.g. bool for int or string for float) raise ValueError."""
    raw = _load_raw_lora_yaml()
    raw["lora"]["r"] = "sixteen"
    path = _write_yaml(tmp_path / "bad_type.yaml", raw)

    with pytest.raises(ValueError):
        load_lora_config(path)
