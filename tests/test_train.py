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


def test_train_resume_matches_uninterrupted_run_and_appends_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stopping at step S and resuming at S+1 matches an uninterrupted run exactly."""
    from src.train.checkpoint import load_checkpoint
    from src.train.data import StepDataLoader

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)

    # Uninterrupted reference run (with dropout > 0 so RNG restore is exercised too).
    ref_cfg = _tiny_config(max_steps=6, eval_interval=2, eval_batches=2, warmup_steps=2)
    ref_cfg["model"]["dropout"] = 0.1
    ref_ckpt_dir = tmp_path / "ref_ckpt"
    ref_log = tmp_path / "ref.csv"

    recorded_batches: list[tuple[str, int]] = []
    real_get_batch = StepDataLoader.get_batch

    def spy_get_batch(self: StepDataLoader, split: str, step: int) -> Any:
        recorded_batches.append((split, step))
        return real_get_batch(self, split, step)  # type: ignore[arg-type]

    monkeypatch.setattr(StepDataLoader, "get_batch", spy_get_batch)

    train(
        config=ref_cfg,
        data_dir=data_dir,
        log_path=ref_log,
        device="cpu",
        checkpoint_dir=ref_ckpt_dir,
    )
    ref_train_batches = [step for split, step in recorded_batches if split == "train"]
    ref_final_weights = load_checkpoint(ref_ckpt_dir / "latest.pt")["model_state_dict"]

    # Split run: steps 0..2, then auto-resume steps 3..5.
    recorded_batches.clear()
    split_ckpt_dir = tmp_path / "split_ckpt"
    split_log = tmp_path / "split.csv"

    part1_cfg = _tiny_config(max_steps=3, eval_interval=2, eval_batches=2, warmup_steps=2)
    part1_cfg["model"]["dropout"] = 0.1
    train(
        config=part1_cfg,
        data_dir=data_dir,
        log_path=split_log,
        device="cpu",
        checkpoint_dir=split_ckpt_dir,
    )
    assert load_checkpoint(split_ckpt_dir / "latest.pt")["step"] == 2

    part2_cfg = _tiny_config(max_steps=6, eval_interval=2, eval_batches=2, warmup_steps=2)
    part2_cfg["model"]["dropout"] = 0.1
    train(
        config=part2_cfg,
        data_dir=data_dir,
        log_path=split_log,
        device="cpu",
        checkpoint_dir=split_ckpt_dir,
    )
    split_train_batches = [step for split, step in recorded_batches if split == "train"]
    assert split_train_batches == ref_train_batches == [0, 1, 2, 3, 4, 5]

    with ref_log.open("r", encoding="utf-8", newline="") as f:
        ref_train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    with split_log.open("r", encoding="utf-8", newline="") as f:
        split_train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    assert len(split_train_rows) == 6
    for ref_row, split_row in zip(ref_train_rows, split_train_rows, strict=True):
        assert int(split_row["step"]) == int(ref_row["step"])
        assert float(split_row["learning_rate"]) == pytest.approx(float(ref_row["learning_rate"]))
        assert float(split_row["train_loss"]) == pytest.approx(float(ref_row["train_loss"]), abs=1e-6)
        assert float(split_row["grad_norm"]) == pytest.approx(float(ref_row["grad_norm"]), abs=1e-6)

    import torch

    resumed_final_weights = load_checkpoint(split_ckpt_dir / "latest.pt")["model_state_dict"]
    for key, ref_tensor in ref_final_weights.items():
        assert torch.allclose(resumed_final_weights[key], ref_tensor, atol=1e-6)


def test_train_resume_trims_uncheckpointed_csv_rows_after_crash(tmp_path: Path) -> None:
    """If CSV logged rows past the saved checkpoint step before a crash, resume trims them."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "crash.csv"

    train(
        config=_tiny_config(max_steps=3, eval_interval=3, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )

    # Simulate step 3 being flushed to CSV before checkpointing crashed.
    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDNAMES)
        writer.writerow(
            {
                "step": 3,
                "split": "train",
                "train_loss": "999.000000",
                "val_loss": "",
                "learning_rate": "0.001",
                "tokens_per_sec": "1.00",
                "grad_norm": "1.000000",
                "elapsed_sec": "0.1000",
            }
        )

    train(
        config=_tiny_config(max_steps=6, eval_interval=3, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    assert [int(r["step"]) for r in train_rows] == [0, 1, 2, 3, 4, 5]
    assert float(train_rows[3]["train_loss"]) != pytest.approx(999.0)


def test_train_resume_already_completed_returns_cleanly(tmp_path: Path) -> None:
    """Resuming a checkpoint with step + 1 >= max_steps performs no extra work or writes."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "done.csv"
    cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)

    train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir)

    csv_before = log_path.read_text(encoding="utf-8")
    ckpt_before = (ckpt_dir / "latest.pt").read_bytes()

    result = train(
        config=cfg, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir
    )

    assert result["steps"] == 0
    assert log_path.read_text(encoding="utf-8") == csv_before
    assert (ckpt_dir / "latest.pt").read_bytes() == ckpt_before


def test_train_periodic_checkpoint_and_sync_callback_receives_final_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Periodic saves trigger on monotonic elapsed time and sync_fn only sees latest.pt."""
    from src.train import train as train_module
    from src.train.checkpoint import load_checkpoint

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "sync.csv"
    cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)
    cfg["training"]["checkpoint_interval_minutes"] = 1

    clock = {"now": 0.0}

    def fake_monotonic() -> float:
        clock["now"] += 35.0
        return clock["now"]

    monkeypatch.setattr(train_module.time, "monotonic", fake_monotonic)

    synced: list[tuple[Path, int]] = []

    def sync_spy(path: Path) -> None:
        assert path == ckpt_dir / "latest.pt"
        assert path.exists()
        assert not path.name.endswith(".tmp")
        synced.append((path, load_checkpoint(path)["step"]))

    train(
        config=cfg,
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
        sync_fn=sync_spy,
    )

    # At least one mid-run periodic save and the final step (step 3) must have been synced.
    synced_steps = [step for _, step in synced]
    assert len(synced_steps) >= 2
    assert synced_steps[-1] == 3
    assert any(step < 3 for step in synced_steps)


def test_train_no_resume_ignores_existing_checkpoint(tmp_path: Path) -> None:
    """resume=False starts from step 0 even when latest.pt already exists."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    cfg = _tiny_config(max_steps=3, eval_interval=3, eval_batches=1)

    train(
        config=cfg,
        data_dir=data_dir,
        log_path=tmp_path / "first.csv",
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )
    second_log = tmp_path / "second.csv"
    train(
        config=cfg,
        data_dir=data_dir,
        log_path=second_log,
        device="cpu",
        checkpoint_dir=ckpt_dir,
        resume=False,
    )

    with second_log.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in train_rows] == [0, 1, 2]


@pytest.mark.parametrize(
    "bad_interval", [0, -5, float("nan"), float("inf"), float("-inf")]
)
def test_train_rejects_invalid_checkpoint_interval_minutes_without_creating_csv(
    tmp_path: Path, bad_interval: int | float
) -> None:
    """Non-finite or non-positive checkpoint_interval_minutes raises ValueError before creating CSV."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    log_path = tmp_path / "should_not_exist.csv"
    cfg = _tiny_config()
    cfg["training"]["checkpoint_interval_minutes"] = bad_interval

    with pytest.raises(ValueError, match="checkpoint_interval_minutes"):
        train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu")
    assert not log_path.exists()


def test_cli_checkpoint_dir_auto_resumes_and_supports_no_resume(tmp_path: Path) -> None:
    """CLI --checkpoint-dir auto-resumes from latest.pt and --no-resume restarts from step 0."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "cli_resume.csv"

    cfg1_path = tmp_path / "part1.yaml"
    cfg1_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=2, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )
    proc1 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train",
            "--config",
            str(cfg1_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, proc1.stderr

    cfg2_path = tmp_path / "part2.yaml"
    cfg2_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=4, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train",
            "--config",
            str(cfg2_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in train_rows] == [0, 1, 2, 3]

    fresh_log = tmp_path / "cli_no_resume.csv"
    proc3 = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.train",
            "--config",
            str(cfg1_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(fresh_log),
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--no-resume",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc3.returncode == 0, proc3.stderr
    with fresh_log.open("r", encoding="utf-8", newline="") as f:
        fresh_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in fresh_rows] == [0, 1]


@pytest.mark.parametrize(
    ("section", "key", "bad_value"),
    [
        ("model", "d_model", 64),
        ("model", "context_length", 8),
        ("model", "n_layers", 3),
        ("model", "vocab_size", 32),
        ("training", "batch_size", 2),
        (None, "seed", 99),
    ],
)
def test_train_resume_rejects_incompatible_config_without_modifying_csv(
    tmp_path: Path, section: str | None, key: str, bad_value: int
) -> None:
    """Resuming with incompatible architecture, batch_size, or seed raises ValueError."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "resume_guard.csv"

    base_cfg = _tiny_config(max_steps=2, eval_interval=2, eval_batches=1)
    train(
        config=base_cfg,
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )
    csv_before = log_path.read_text(encoding="utf-8")

    bad_cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)
    if section is None:
        bad_cfg[key] = bad_value
    else:
        bad_cfg[section][key] = bad_value

    with pytest.raises(ValueError, match=key):
        train(
            config=bad_cfg,
            data_dir=data_dir,
            log_path=log_path,
            device="cpu",
            checkpoint_dir=ckpt_dir,
        )
    assert log_path.read_text(encoding="utf-8") == csv_before


def test_train_resume_allows_extending_max_steps_and_tuning_interval(tmp_path: Path) -> None:
    """Resuming allows increasing max_steps and changing checkpoint_interval_minutes."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "extend.csv"

    cfg1 = _tiny_config(max_steps=2, eval_interval=2, eval_batches=1)
    cfg1["training"]["checkpoint_interval_minutes"] = 10
    train(config=cfg1, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir)

    cfg2 = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)
    cfg2["training"]["checkpoint_interval_minutes"] = 5
    result = train(
        config=cfg2, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir
    )
    assert result["steps"] == 2

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in train_rows] == [0, 1, 2, 3]


def test_train_no_resume_resets_existing_csv_to_avoid_duplicate_steps(tmp_path: Path) -> None:
    """Explicit resume=False with checkpoint_dir resets an existing CSV before starting at 0."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "reset.csv"

    train(
        config=_tiny_config(max_steps=3, eval_interval=3, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )
    train(
        config=_tiny_config(max_steps=2, eval_interval=2, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
        resume=False,
    )

    raw_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert raw_lines[0] == ",".join(LOG_FIELDNAMES)
    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in train_rows] == [0, 1]


def test_cli_sync_dir_and_hf_repo_id_both_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing both --sync-dir and --hf-repo-id executes both sync adapters on finalized latest.pt."""
    from src.train import train as train_module

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    sync_dir = tmp_path / "drive_sync"
    log_path = tmp_path / "both_sync.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=2, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )

    hf_calls: list[dict[str, Any]] = []

    def fake_hf_sync(path: Path, repo_id: str, private: bool = True) -> None:
        assert path == ckpt_dir / "latest.pt"
        assert path.exists()
        hf_calls.append({"path": path, "repo_id": repo_id, "private": private})

    monkeypatch.setattr(train_module, "sync_to_hf_hub", fake_hf_sync)

    train_module.main(
        [
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--sync-dir",
            str(sync_dir),
            "--hf-repo-id",
            "radhika/quark-test",
        ]
    )

    assert (sync_dir / "latest.pt").exists()
    assert (sync_dir / "latest.pt").read_bytes() == (ckpt_dir / "latest.pt").read_bytes()
    assert hf_calls == [
        {
            "path": ckpt_dir / "latest.pt",
            "repo_id": "radhika/quark-test",
            "private": True,
        }
    ]


def test_train_sync_failure_propagates_and_preserves_local_checkpoint(tmp_path: Path) -> None:
    """If sync_fn raises, the error propagates loudly and finalized latest.pt remains intact."""
    from src.train.checkpoint import load_checkpoint

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "sync_fail.csv"
    cfg = _tiny_config(max_steps=2, eval_interval=2, eval_batches=1)

    def failing_sync(_path: Path) -> None:
        raise RuntimeError("simulated hub outage")

    with pytest.raises(RuntimeError, match="simulated hub outage"):
        train(
            config=cfg,
            data_dir=data_dir,
            log_path=log_path,
            device="cpu",
            checkpoint_dir=ckpt_dir,
            sync_fn=failing_sync,
        )

    ckpt_path = ckpt_dir / "latest.pt"
    assert ckpt_path.exists()
    assert not ckpt_path.with_name(f"{ckpt_path.name}.tmp").exists()
    assert load_checkpoint(ckpt_path)["step"] == 1


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--sync-dir", "backup"],
        ["--hf-repo-id", "radhika/quark-test"],
        ["--checkpoint-dir", "ckpt", "--hf-repo-id", "   "],
    ],
)
def test_cli_rejects_sync_flags_without_checkpoint_dir_or_blank_repo_id(
    tmp_path: Path, extra_args: list[str]
) -> None:
    """CLI rejects sync flags without --checkpoint-dir and rejects blank --hf-repo-id."""
    from src.train import train as train_module

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=2, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )

    argv = [
        "--config",
        str(cfg_path),
        "--data-dir",
        str(data_dir),
        "--log-path",
        str(tmp_path / "should_not_exist.csv"),
        "--device",
        "cpu",
        *extra_args,
    ]
    with pytest.raises(SystemExit) as exc_info:
        train_module.main(argv)
    assert exc_info.value.code != 0


def test_train_resume_drops_torn_trailing_csv_row_and_keeps_valid_rows(
    tmp_path: Path,
) -> None:
    """A torn/non-integer trailing CSV row left by a crash is dropped cleanly on resume."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "torn.csv"

    train(
        config=_tiny_config(max_steps=3, eval_interval=3, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )

    with log_path.open("a", encoding="utf-8") as f:
        f.write("not-an-int,train,1.23\n")
        f.write("3,trai")  # simulated torn partial write

    train(
        config=_tiny_config(max_steps=6, eval_interval=3, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )

    with log_path.open("r", encoding="utf-8", newline="") as f:
        train_rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    assert [int(r["step"]) for r in train_rows] == [0, 1, 2, 3, 4, 5]


def test_train_resume_normalizes_tie_weights_default_and_batch_size_type(
    tmp_path: Path,
) -> None:
    """Resuming treats omitted tie_weights as True and compares normalized int(batch_size)."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "norm.csv"

    cfg1 = _tiny_config(max_steps=2, eval_interval=2, eval_batches=1)
    train(config=cfg1, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir)

    cfg2 = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)
    del cfg2["model"]["tie_weights"]
    cfg2["training"]["batch_size"] = "4"  # normalized to int(4)
    result = train(
        config=cfg2, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir
    )
    assert result["steps"] == 2


def test_train_resume_already_completed_cleans_torn_csv_row(tmp_path: Path) -> None:
    """Even when start_step >= max_steps, torn/extra CSV rows past the checkpoint are dropped."""
    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "done_torn.csv"
    cfg = _tiny_config(max_steps=4, eval_interval=2, eval_batches=1)

    train(config=cfg, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir)
    clean_csv = log_path.read_text(encoding="utf-8")

    with log_path.open("a", encoding="utf-8") as f:
        f.write("bad-step,train,0.0\n")

    result = train(
        config=cfg, data_dir=data_dir, log_path=log_path, device="cpu", checkpoint_dir=ckpt_dir
    )
    assert result["steps"] == 0
    assert log_path.read_text(encoding="utf-8") == clean_csv


def test_train_cli_sync_log_and_survives_hf_upload_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI --sync-log uploads log alongside latest.pt and warns instead of crashing on HF outage."""
    import yaml
    from src.train import train as train_module
    from src.train.checkpoint import load_checkpoint

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "train_log.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(_tiny_config(max_steps=2, eval_interval=2, eval_batches=1)),
        encoding="utf-8",
    )

    uploaded: list[str] = []

    def flaky_hf_sync(
        path: Path, repo_id: str, path_in_repo: str | None = None, private: bool = True
    ) -> None:
        uploaded.append(path_in_repo or path.name)
        if path.name == "latest.pt":
            raise RuntimeError("simulated HF outage")

    monkeypatch.setattr(train_module, "sync_to_hf_hub", flaky_hf_sync)

    train_module.main(
        [
            "--config",
            str(cfg_path),
            "--data-dir",
            str(data_dir),
            "--log-path",
            str(log_path),
            "--device",
            "cpu",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--hf-repo-id",
            "radhika/quark-test",
            "--sync-log",
        ]
    )

    captured = capsys.readouterr()
    assert "WARNING:" in captured.err
    assert "simulated HF outage" in captured.err
    assert (ckpt_dir / "latest.pt").exists()
    assert load_checkpoint(ckpt_dir / "latest.pt")["step"] == 1
    assert log_path.exists()
    assert "latest.pt" in uploaded
    assert "train_log.csv" in uploaded


def test_train_records_explicit_resume_steps_sidecar(tmp_path: Path) -> None:
    """Resuming training records the exact resume step in <log_path>.resumes.json."""
    import json

    data_dir = tmp_path / "data"
    _write_synthetic_splits(data_dir)
    ckpt_dir = tmp_path / "ckpt"
    log_path = tmp_path / "train_log.csv"

    train(
        config=_tiny_config(max_steps=2, eval_interval=2, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )
    train(
        config=_tiny_config(max_steps=4, eval_interval=2, eval_batches=1),
        data_dir=data_dir,
        log_path=log_path,
        device="cpu",
        checkpoint_dir=ckpt_dir,
    )

    resumes_path = tmp_path / "train_log.csv.resumes.json"
    assert resumes_path.exists()
    assert json.loads(resumes_path.read_text(encoding="utf-8")) == {"resume_steps": [2]}

