"""Unit tests for the deterministic step-based data loader (T-03)."""

from pathlib import Path

import numpy as np
import torch

from src.train.data import StepDataLoader


def _write_synthetic_splits(data_dir: Path, train_len: int = 64, val_len: int = 32) -> None:
    """Write sequential uint16 train.bin and val.bin files for testing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    train_tokens = np.arange(train_len, dtype="<u2")
    val_tokens = np.arange(train_len, train_len + val_len, dtype="<u2")
    train_tokens.tofile(data_dir / "train.bin")
    val_tokens.tofile(data_dir / "val.bin")


def test_get_batch_returns_expected_shape_dtype_and_shift(tmp_path: Path) -> None:
    """Verify get_batch returns (B, T) int64 tensors with y shifted by +1 token."""
    _write_synthetic_splits(tmp_path, train_len=64, val_len=32)
    batch_size = 4
    context_length = 8
    loader = StepDataLoader(
        data_dir=tmp_path,
        batch_size=batch_size,
        context_length=context_length,
        seed=42,
    )

    x, y = loader.get_batch("train", step=0)

    assert isinstance(x, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert x.shape == (batch_size, context_length)
    assert y.shape == (batch_size, context_length)
    assert x.dtype == torch.int64
    assert y.dtype == torch.int64
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y, x + 1)


def test_get_batch_is_deterministic_for_same_seed_split_and_step(tmp_path: Path) -> None:
    """Same seed, split, and step always yield identical batches regardless of global RNG."""
    _write_synthetic_splits(tmp_path, train_len=256, val_len=128)
    loader = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)

    torch.manual_seed(111)
    x1, y1 = loader.get_batch("train", step=3)

    # Mutate global RNG state before calling again
    torch.manual_seed(999)
    _ = torch.randint(0, 100, (10,))
    x2, y2 = loader.get_batch("train", step=3)

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_get_batch_differs_across_steps(tmp_path: Path) -> None:
    """Different steps should produce different batches."""
    _write_synthetic_splits(tmp_path, train_len=256, val_len=128)
    loader = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)

    x0, _ = loader.get_batch("train", step=0)
    x1, _ = loader.get_batch("train", step=1)

    assert not torch.equal(x0, x1)


def test_get_batch_differs_across_seeds(tmp_path: Path) -> None:
    """Different seeds should produce different batches for the same step."""
    _write_synthetic_splits(tmp_path, train_len=256, val_len=128)
    loader_a = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    loader_b = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=99)

    xa, _ = loader_a.get_batch("train", step=0)
    xb, _ = loader_b.get_batch("train", step=0)

    assert not torch.equal(xa, xb)


def test_get_batch_train_and_val_splits_are_independent(tmp_path: Path) -> None:
    """Train and val splits derive independent RNG streams even on identical token data."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    identical_tokens = np.arange(256, dtype="<u2")
    identical_tokens.tofile(tmp_path / "train.bin")
    identical_tokens.tofile(tmp_path / "val.bin")

    loader = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    x_train, _ = loader.get_batch("train", step=0)
    x_val, _ = loader.get_batch("val", step=0)

    assert not torch.equal(x_train, x_val)


def test_get_batch_reinstantiated_loader_resumes_identically(tmp_path: Path) -> None:
    """Re-instantiating the loader and jumping to step S matches a continuous run."""
    _write_synthetic_splits(tmp_path, train_len=256, val_len=128)
    loader_a = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    for s in range(5):
        _ = loader_a.get_batch("train", step=s)
    xa_5, ya_5 = loader_a.get_batch("train", step=5)
    xa_6, ya_6 = loader_a.get_batch("train", step=6)

    loader_b = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    xb_5, yb_5 = loader_b.get_batch("train", step=5)
    xb_6, yb_6 = loader_b.get_batch("train", step=6)

    assert torch.equal(xa_5, xb_5)
    assert torch.equal(ya_5, yb_5)
    assert torch.equal(xa_6, xb_6)
    assert torch.equal(ya_6, yb_6)


def test_get_batch_is_order_independent(tmp_path: Path) -> None:
    """Calling steps out of order does not affect any step's output."""
    _write_synthetic_splits(tmp_path, train_len=256, val_len=128)
    loader_forward = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    x2_fwd, y2_fwd = loader_forward.get_batch("train", step=2)
    x10_fwd, y10_fwd = loader_forward.get_batch("train", step=10)

    loader_reverse = StepDataLoader(tmp_path, batch_size=4, context_length=8, seed=42)
    x10_rev, y10_rev = loader_reverse.get_batch("train", step=10)
    x2_rev, y2_rev = loader_reverse.get_batch("train", step=2)

    assert torch.equal(x2_fwd, x2_rev)
    assert torch.equal(y2_fwd, y2_rev)
    assert torch.equal(x10_fwd, x10_rev)
    assert torch.equal(y10_fwd, y10_rev)
