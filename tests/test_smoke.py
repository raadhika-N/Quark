"""Basic CPU smoke tests for Quark bootstrap verification (T-01)."""

from pathlib import Path
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILES = ["config_cpu.yaml", "gpt_small.yaml"]

REQUIRED_MODEL_KEYS = {
    "vocab_size",
    "n_layers",
    "n_heads",
    "d_model",
    "context_length",
    "dropout",
    "tie_weights",
}

REQUIRED_TRAINING_KEYS = {
    "batch_size",
    "max_steps",
    "learning_rate",
    "warmup_steps",
    "weight_decay",
    "grad_clip",
    "fp16",
    "eval_interval",
    "checkpoint_interval_minutes",
}


def test_torch_cpu_tensor_ops() -> None:
    """Verify PyTorch can allocate and run basic math on CPU."""
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    y = x + x
    assert y.shape == (2, 2)
    assert y.sum().item() == 20.0


def test_configs_exist_and_match_schema() -> None:
    """Verify CPU and GPU YAML configs load cleanly and contain required PRD keys."""
    for filename in CONFIG_FILES:
        config_path = REPO_ROOT / "configs" / filename
        assert config_path.exists(), f"Missing config file: {config_path}"

        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        assert isinstance(cfg, dict)
        assert isinstance(cfg.get("seed"), int)
        assert REQUIRED_MODEL_KEYS.issubset(cfg.get("model", {}).keys())
        assert REQUIRED_TRAINING_KEYS.issubset(cfg.get("training", {}).keys())


def test_cpu_config_disables_fp16() -> None:
    """Verify config_cpu.yaml keeps fp16 disabled for CPU execution."""
    config_path = REPO_ROOT / "configs" / "config_cpu.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["training"]["fp16"] is False
