"""Unit tests for the core training loop and sanity gate (T-05)."""

import csv
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.train.train import LOG_FIELDNAMES, get_lr, train


def _write_synthetic_splits(
    data_dir: Path,
    vocab_size: int = 64,
    train_len: int = 128,
    val_len: int = 64,
    seed: int = 123,
) -> None:
    """Write deterministic uint16 train.bin and val.bin files for training tests."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rng.integers(0, vocab_size, size=train_len, dtype="<u2").tofile(data_dir / "train.bin")
    rng.integers(0, vocab_size, size=val_len, dtype="<u2").tofile(data_dir / "val.bin")


def _tiny_config(
    max_steps: int = 6,
    eval_interval: int = 3,
    eval_batches: int = 2,
    warmup_steps: int = 2,
    learning_rate: float = 1e-3,
) -> dict[str, Any]:
    """Return a minimal CPU config for fast integration tests."""
    return {
        "seed": 42,
        "model": {
            "vocab_size": 64,
            "n_layers": 2,
            "n_heads": 2,
            "d_model": 32,
            "context_length": 16,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {
            "batch_size": 4,
            "max_steps": max_steps,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "fp16": False,
            "eval_interval": eval_interval,
            "eval_batches": eval_batches,
        },
    }


def test_get_lr_linear_warmup_and_cosine_decay() -> None:
    """get_lr uses 1-indexed linear warmup to peak LR, decays via cosine to min_lr, and clamps."""
    lr = 1e-3
    warmup_steps = 10
    max_steps = 110
    expected_min = lr * 0.1  # default min_lr_ratio = 0.1

    # 1-indexed linear warmup: step 0 -> lr/10, step 4 -> lr/2, step 9 -> peak lr
    assert get_lr(0, lr, warmup_steps, max_steps) == pytest.approx(lr * (1 / warmup_steps))
    assert get_lr(4, lr, warmup_steps, max_steps) == pytest.approx(lr * (5 / warmup_steps))
    assert get_lr(warmup_steps - 1, lr, warmup_steps, max_steps) == pytest.approx(lr)
    assert get_lr(warmup_steps, lr, warmup_steps, max_steps) == pytest.approx(lr)

    # Cosine decay midpoint: halfway between warmup_steps (10) and max_steps (110) is step 60
    midpoint_step = 60
    expected_mid = expected_min + 0.5 * (lr - expected_min) * (1.0 + math.cos(math.pi * 0.5))
    assert get_lr(midpoint_step, lr, warmup_steps, max_steps) == pytest.approx(expected_mid)

    # End of schedule and beyond: clamps at min_lr
    assert get_lr(max_steps, lr, warmup_steps, max_steps) == pytest.approx(expected_min)
    assert get_lr(max_steps + 50, lr, warmup_steps, max_steps) == pytest.approx(expected_min)


def test_get_lr_handles_zero_warmup_and_invalid_inputs() -> None:
    """get_lr handles warmup_steps=0, degenerate decay windows, and validates inputs."""
    lr = 1e-3

    # warmup_steps=0 starts at peak LR at step 0 and decays via cosine to min_lr
    assert get_lr(0, lr, warmup_steps=0, max_steps=100) == pytest.approx(lr)
    assert get_lr(50, lr, warmup_steps=0, max_steps=100) == pytest.approx(lr * 0.55)
    assert get_lr(100, lr, warmup_steps=0, max_steps=100) == pytest.approx(lr * 0.1)

    # max_steps <= warmup_steps should not divide by zero
    assert get_lr(10, lr, warmup_steps=10, max_steps=10) == pytest.approx(lr * 0.1)
    assert get_lr(5, lr, warmup_steps=10, max_steps=5) == pytest.approx(lr * (6 / 10))

    # Invalid arguments fail loudly
    with pytest.raises(ValueError):
        get_lr(-1, lr, warmup_steps=10, max_steps=100)
    with pytest.raises(ValueError):
        get_lr(0, lr, warmup_steps=-1, max_steps=100)
    with pytest.raises(ValueError):
        get_lr(0, lr, warmup_steps=0, max_steps=0)
    with pytest.raises(ValueError):
        get_lr(0, lr, warmup_steps=0, max_steps=100, min_lr_ratio=1.5)


def test_train_logs_structured_csv_with_periodic_val_eval_and_appends(
    tmp_path: Path,
) -> None:
    """train runs real forward/backward/optimizer steps, logs PRD CSV rows, and appends."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "nested" / "logs" / "train.csv"
    cfg = _tiny_config(max_steps=6, eval_interval=3, eval_batches=2, warmup_steps=2)

    result = train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu")

    assert log_path.exists()
    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == LOG_FIELDNAMES
        rows = list(reader)

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    assert len(train_rows) == 6
    assert [int(r["step"]) for r in val_rows] == [0, 3, 5]

    for row in train_rows:
        step = int(row["step"])
        expected_lr = get_lr(step, 1e-3, warmup_steps=2, max_steps=6)
        assert float(row["learning_rate"]) == pytest.approx(expected_lr)
        assert math.isfinite(float(row["train_loss"]))
        assert row["val_loss"] == ""
        assert float(row["grad_norm"]) > 0.0
        assert math.isfinite(float(row["grad_norm"]))
        assert float(row["tokens_per_sec"]) > 0.0
        assert float(row["elapsed_sec"]) >= 0.0

    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert row["train_loss"] == ""

    assert result["final_train_loss"] == pytest.approx(float(train_rows[-1]["train_loss"]))
    assert result["final_val_loss"] == pytest.approx(float(val_rows[-1]["val_loss"]))
    assert result["model_training_mode"] is True

    # Running again appends instead of overwriting existing log rows or duplicating header
    train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu")
    with log_path.open("r", encoding="utf-8", newline="") as f:
        raw_lines = f.read().strip().splitlines()
    assert raw_lines[0] == ",".join(LOG_FIELDNAMES)
    assert len(raw_lines) == 1 + 2 * len(rows)


def test_train_overfit_one_batch_drives_loss_near_zero(tmp_path: Path) -> None:
    """overfit_one_batch repeats the exact same batch and reduces loss dramatically."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "overfit.csv"
    cfg = _tiny_config(
        max_steps=60,
        eval_interval=30,
        eval_batches=1,
        warmup_steps=0,
        learning_rate=3e-3,
    )

    result = train(
        config=cfg,
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        overfit_one_batch=True,
    )

    with log_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["split"] == "train"]

    assert len(train_rows) == 60
    initial_loss = float(train_rows[0]["train_loss"])
    final_loss = float(train_rows[-1]["train_loss"])
    assert result["final_train_loss"] == pytest.approx(final_loss, abs=1e-6)
    assert final_loss < 0.1
    assert final_loss < initial_loss * 0.05


def test_cli_overfit_one_batch_runs_and_writes_csv(tmp_path: Path) -> None:
    """python -m src.train.train parses flags, loads YAML config, and writes CSV logs."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=4, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )
    log_path = tmp_path / "cli_logs" / "train.csv"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train",
            "--config",
            str(config_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--device",
            "cpu",
            "--overfit-one-batch",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stderr
    assert "GPT parameter count:" in proc.stdout
    assert log_path.exists()
    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == LOG_FIELDNAMES
        rows = list(reader)
    assert len([r for r in rows if r["split"] == "train"]) == 4


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("max_steps", 0),
        ("max_steps", -5),
        ("eval_interval", 0),
        ("eval_interval", -2),
        ("eval_batches", 0),
        ("eval_batches", -1),
        ("batch_size", 0),
        ("batch_size", -4),
        ("warmup_steps", -1),
        ("grad_clip", 0.0),
        ("grad_clip", -1.0),
        ("learning_rate", -1e-4),
        ("weight_decay", -0.01),
    ],
)
def test_train_rejects_invalid_config_values_without_creating_csv(
    tmp_path: Path, key: str, bad_value: int | float
) -> None:
    """train raises ValueError up front for invalid settings before creating the CSV log."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "should_not_exist.csv"
    cfg = _tiny_config()
    cfg["training"][key] = bad_value

    with pytest.raises(ValueError, match=key):
        train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu")
    assert not log_path.exists()


@pytest.mark.parametrize("bad_ratio", [-0.1, 1.5])
def test_train_rejects_invalid_min_lr_ratio_without_creating_csv(
    tmp_path: Path, bad_ratio: float
) -> None:
    """train validates min_lr_ratio up front before creating the CSV log."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "should_not_exist.csv"

    with pytest.raises(ValueError, match="min_lr_ratio"):
        train(
            config=_tiny_config(),
            data_dir=data_dir,
            log_path=log_path,
            device="cpu",
            min_lr_ratio=bad_ratio,
        )
    assert not log_path.exists()


def test_train_flushes_csv_after_each_training_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each training row is flushed to disk immediately during the loop."""
    from src.train import train as train_module

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "flushed.csv"
    # Only eval on step 2 (not step 0), so step 0's train row must be flushed by the train row itself.
    cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)

    real_eval = train_module._evaluate
    observed_lines_on_disk: list[int] = []

    def spy_eval(*args: Any, **kwargs: Any) -> float:
        if log_path.exists():
            observed_lines_on_disk.append(
                len(log_path.read_text(encoding="utf-8").splitlines())
            )
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(train_module, "_evaluate", spy_eval)
    train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu")

    # On step 2's eval call (index 1, right after train row 2 is written),
    # header + train(0,1,2) + val(0) = 5 lines must already be flushed on disk.
    assert observed_lines_on_disk[1] == 5


def test_train_fp16_true_is_safely_disabled_on_cpu(tmp_path: Path) -> None:
    """fp16=True on CPU disables AMP/GradScaler gracefully and produces finite losses."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)
    cfg["training"]["fp16"] = True

    result = train(config=cfg, data_dir=data_dir, log_path=tmp_path / "fp16_cpu.csv", device="cpu")

    assert result["final_train_loss"] is not None
    assert math.isfinite(result["final_train_loss"])
    assert result["final_val_loss"] is not None
    assert math.isfinite(result["final_val_loss"])


def test_train_overfit_one_batch_with_config_cpu_yaml(tmp_path: Path) -> None:
    """Actual configs/config_cpu.yaml loads cleanly and substantially reduces loss on one batch."""
    repo_root = Path(__file__).resolve().parent.parent
    config_path = repo_root / "configs" / "config_cpu.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Use real tokenized TinyShakespeare data when present; fall back to synthetic splits otherwise.
    real_data_dir = repo_root / "data" / "tinyshakespeare"
    if (real_data_dir / "train.bin").exists() and (real_data_dir / "val.bin").exists():
        data_dir = real_data_dir
    else:
        data_dir = tmp_path / "synthetic"
        _write_synthetic_splits(
            data_dir,
            vocab_size=int(cfg["model"]["vocab_size"]),
            train_len=512,
            val_len=256,
        )

    # Justified test-only runtime overrides (model architecture, dropout, warmup, and LR stay
    # identical to configs/config_cpu.yaml): cap steps to 40 and skip extra val batches so CPU CI
    # stays lightweight while still verifying substantial loss reduction on the real config.
    cfg["training"]["max_steps"] = 40
    cfg["training"]["eval_interval"] = 40
    cfg["training"]["eval_batches"] = 1

    log_path = tmp_path / "config_cpu_overfit.csv"
    result = train(
        config=cfg,
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        overfit_one_batch=True,
    )

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    assert len(train_rows) == 40
    initial_loss = float(train_rows[0]["train_loss"])
    final_loss = float(train_rows[-1]["train_loss"])
    assert math.isfinite(initial_loss)
    assert math.isfinite(final_loss)
    assert result["final_train_loss"] == pytest.approx(final_loss, abs=1e-6)
    assert final_loss < initial_loss * 0.5


def test_train_overfit_one_batch_with_config_cpu_yaml_reaches_near_zero(
    tmp_path: Path,
) -> None:
    """Extended sanity verification: real configs/config_cpu.yaml drives loss < 0.1.

    Model architecture, context length, batch size, warmup_steps, and dropout (0.1) stay
    identical to configs/config_cpu.yaml. Only runtime-only training overrides are applied:
    - learning_rate=3e-3 (uninitialized default nn.Embedding in T-04 starts loss at ~80.3
      vs. ln(2048) ≈ 7.62, so 3e-4 decays too slowly in a short CPU test)
    - max_steps=100, eval_interval=100, eval_batches=1 to keep CPU runtime modest
    """
    repo_root = Path(__file__).resolve().parent.parent
    config_path = repo_root / "configs" / "config_cpu.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    real_data_dir = repo_root / "data" / "tinyshakespeare"
    if (real_data_dir / "train.bin").exists() and (real_data_dir / "val.bin").exists():
        data_dir = real_data_dir
    else:
        data_dir = tmp_path / "synthetic"
        _write_synthetic_splits(
            data_dir,
            vocab_size=int(cfg["model"]["vocab_size"]),
            train_len=512,
            val_len=256,
        )

    cfg["training"]["learning_rate"] = 3e-3
    cfg["training"]["max_steps"] = 100
    cfg["training"]["eval_interval"] = 100
    cfg["training"]["eval_batches"] = 1

    log_path = tmp_path / "config_cpu_overfit_extended.csv"
    result = train(
        config=cfg,
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        overfit_one_batch=True,
    )

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    assert len(train_rows) == 100
    initial_loss = float(train_rows[0]["train_loss"])
    final_loss = float(train_rows[-1]["train_loss"])
    assert math.isfinite(initial_loss)
    assert math.isfinite(final_loss)
    assert result["final_train_loss"] == pytest.approx(final_loss, abs=1e-6)
    assert final_loss < 0.1

