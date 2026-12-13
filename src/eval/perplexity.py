"""Held-out validation loss and perplexity evaluation for Quark GPT checkpoints (T-07).

Evaluation convention (Option A — sequential, non-overlapping scanning):
    Given a 1D validation token sequence of length ``N`` (``N >= 2``), every eligible
    next-token target ``tokens[1], ..., tokens[N - 1]`` (``N - 1`` targets total) is
    scored exactly once in sequential, non-overlapping chunks of ``context_length``
    (plus one shorter trailing chunk if ``(N - 1) % context_length != 0``).
"""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.model.gpt import GPT
from src.train.checkpoint import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[GPT, dict[str, Any]]:
    """Load a checkpoint and return ``(model_in_eval_mode, checkpoint_payload)``."""
    ckpt = load_checkpoint(checkpoint_path)
    model = GPT(ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model, ckpt


def _get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True)
class PerplexityMetrics:
    """Validation cross-entropy loss and perplexity metrics."""

    val_loss: float
    perplexity: float
    num_tokens: int
    num_batches: int
    loss_unit: str = "nats"


def evaluate_perplexity(
    model: GPT,
    val_tokens: Sequence[int] | np.ndarray | torch.Tensor,
    context_length: int | None = None,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> PerplexityMetrics:
    """Compute exact sequential, non-overlapping validation loss and perplexity."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    effective_ctx = model.context_length if context_length is None else int(context_length)
    if effective_ctx <= 0 or effective_ctx > model.context_length:
        raise ValueError(
            f"context_length must be in [1, {model.context_length}], got {effective_ctx}"
        )

    if isinstance(val_tokens, torch.Tensor):
        tokens = val_tokens.to(dtype=torch.long, device="cpu")
    else:
        tokens = torch.as_tensor(np.asarray(val_tokens, dtype=np.int64), dtype=torch.long)

    if tokens.ndim != 1:
        raise ValueError(f"val_tokens must be a 1D sequence, got shape {tuple(tokens.shape)}")
    if tokens.numel() < 2:
        raise ValueError(f"val_tokens must contain at least 2 tokens, got {tokens.numel()}")

    vocab_size = int(model.lm_head.out_features)
    if int(tokens.min().item()) < 0 or int(tokens.max().item()) >= vocab_size:
        raise ValueError(
            f"val_tokens contains token IDs outside [0, {vocab_size}) (model vocab_size={vocab_size})"
        )

    model_device = next(model.parameters()).device
    if device is None:
        torch_device = model_device
    else:
        torch_device = torch.device(device)
        if torch_device != model_device:
            raise ValueError(
                f"Requested device {torch_device} does not match model device {model_device}"
            )

    total_targets = tokens.numel() - 1
    num_full_chunks = total_targets // effective_ctx
    tail_len = total_targets % effective_ctx

    was_training = model.training
    model.eval()

    total_nll = 0.0
    num_batches = 0
    try:
        with torch.no_grad():
            if num_full_chunks > 0:
                full_len = num_full_chunks * effective_ctx
                x_all = tokens[:full_len].view(num_full_chunks, effective_ctx)
                y_all = tokens[1 : full_len + 1].view(num_full_chunks, effective_ctx)
                for start in range(0, num_full_chunks, batch_size):
                    xb = x_all[start : start + batch_size].to(torch_device)
                    yb = y_all[start : start + batch_size].to(torch_device)
                    logits, _ = model(xb)
                    loss_sum = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        yb.reshape(-1),
                        reduction="sum",
                    )
                    total_nll += float(loss_sum.item())
                    num_batches += 1

            if tail_len > 0:
                tail_start = num_full_chunks * effective_ctx
                xb = tokens[tail_start : tail_start + tail_len].unsqueeze(0).to(torch_device)
                yb = (
                    tokens[tail_start + 1 : tail_start + 1 + tail_len]
                    .unsqueeze(0)
                    .to(torch_device)
                )
                logits, _ = model(xb)
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    yb.reshape(-1),
                    reduction="sum",
                )
                total_nll += float(loss_sum.item())
                num_batches += 1
    finally:
        model.train(was_training)

    val_loss = total_nll / total_targets
    if not math.isfinite(val_loss):
        raise ValueError(f"Non-finite validation loss computed: {val_loss!r}")
    try:
        perplexity = math.exp(val_loss)
    except OverflowError as exc:
        raise ValueError(f"Perplexity overflowed for val_loss={val_loss!r}") from exc
    if not math.isfinite(perplexity):
        raise ValueError(f"Non-finite perplexity computed: {perplexity!r}")

    return PerplexityMetrics(
        val_loss=val_loss,
        perplexity=perplexity,
        num_tokens=total_targets,
        num_batches=num_batches,
        loss_unit="nats",
    )


def run_perplexity_eval(
    checkpoint_path: Path | str,
    data_dir: Path | str,
    output_path: Path | str,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate a checkpoint on ``<data_dir>/val.bin`` and write a JSON report."""
    ckpt_path = Path(checkpoint_path)
    dataset_dir = Path(data_dir)
    val_path = dataset_dir / "val.bin"
    if not val_path.exists():
        raise FileNotFoundError(f"Missing tokenized split file: {val_path}")

    val_tokens = np.fromfile(val_path, dtype="<u2")
    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device)
    metrics = evaluate_perplexity(
        model=model,
        val_tokens=val_tokens,
        context_length=model.context_length,
        batch_size=batch_size,
        device=device,
    )

    resolved_dir = dataset_dir.resolve()
    try:
        data_dir_str = resolved_dir.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        data_dir_str = str(dataset_dir)

    report: dict[str, Any] = {
        "model": "gpt",
        "checkpoint": str(ckpt_path),
        "checkpoint_step": int(ckpt["step"]),
        "dataset": dataset_dir.name,
        "data_dir": data_dir_str,
        "vocab_size": int(model.lm_head.out_features),
        "context_length": model.context_length,
        "val_tokens": int(len(val_tokens)),
        "num_tokens": metrics.num_tokens,
        "num_batches": metrics.num_batches,
        "val_loss": metrics.val_loss,
        "perplexity": metrics.perplexity,
        "loss_unit": metrics.loss_unit,
        "eval_mode": "sequential_non_overlapping",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for evaluating validation loss and perplexity of a GPT checkpoint."""
    parser = argparse.ArgumentParser(
        description="Evaluate held-out validation loss and perplexity for a GPT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a saved checkpoint file (e.g., ckpt/latest.pt).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "tinyshakespeare",
        help="Directory containing tokenized val.bin.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "gpt_perplexity.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of non-overlapping validation chunks per batch.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run evaluation on (e.g., cpu, cuda).",
    )
    args = parser.parse_args(argv)

    report = run_perplexity_eval(
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_path=args.output,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
