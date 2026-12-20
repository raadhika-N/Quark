"""CPU unit tests for T-10 GPU smoke-test validation and error paths."""

import pytest
import torch

from src.finetune.smoke_test import (
    resolve_precision_mode,
    validate_gpu_environment,
    verify_logits,
)


def test_validate_gpu_environment_raises_when_cuda_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing CUDA raises a clear RuntimeError with Kaggle T4 instructions."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA GPU not detected"):
        validate_gpu_environment()


def test_resolve_precision_mode_respects_config_when_supported() -> None:
    """Configured mode is returned unchanged when environment supports it."""
    assert resolve_precision_mode("4bit", bnb_available=True, allow_fp16_fallback=False) == "4bit"
    assert resolve_precision_mode("fp16", bnb_available=False, allow_fp16_fallback=False) == "fp16"


def test_resolve_precision_mode_never_falls_back_silently() -> None:
    """Unsupported 4-bit mode raises instead of silently switching to fp16."""
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        resolve_precision_mode("4bit", bnb_available=False, allow_fp16_fallback=False)


def test_resolve_precision_mode_uses_fp16_only_when_explicitly_allowed() -> None:
    """Explicit fallback flag permits switching from 4bit to fp16 when bnb is unavailable."""
    mode = resolve_precision_mode("4bit", bnb_available=False, allow_fp16_fallback=True)
    assert mode == "fp16"


def test_verify_logits_accepts_valid_3d_finite_tensor() -> None:
    """Valid (batch, seq_len, vocab) finite logits pass verification."""
    logits = torch.randn(1, 8, 32)
    verify_logits(logits, expected_batch=1)


@pytest.mark.parametrize(
    "bad_logits",
    [
        torch.randn(8, 32),                              # wrong rank (2D)
        torch.tensor([[[float("nan"), 1.0]]]),           # NaN
        torch.tensor([[[float("inf"), 1.0]]]),           # Inf
    ],
)
def test_verify_logits_rejects_invalid_shape_or_nonfinite(bad_logits: torch.Tensor) -> None:
    """Wrong rank, NaN, or Inf logits raise ValueError."""
    with pytest.raises(ValueError):
        verify_logits(bad_logits, expected_batch=1)
