"""Core pretraining loop, LR schedule, CSV logging, and sanity gate (T-05)."""

import argparse
import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.model.gpt import GPT
from src.train.data import StepDataLoader

LOG_FIELDNAMES: list[str] = [
    "step",
    "split",
    "train_loss",
    "val_loss",
    "learning_rate",
    "tokens_per_sec",
    "grad_norm",
    "elapsed_sec",
]


def get_lr(
    step: int,
    learning_rate: float,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute learning rate with linear warmup and cosine decay."""
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

    min_lr = learning_rate * min_lr_ratio
    if warmup_steps > 0 and step < warmup_steps:
        return learning_rate * ((step + 1) / warmup_steps)
    if step >= max_steps or max_steps <= warmup_steps:
        return min_lr
    decay_steps = max_steps - warmup_steps
    progress = (step - warmup_steps) / decay_steps
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (learning_rate - min_lr) * cosine


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _open_csv_logger(log_path: Path) -> tuple[Any, csv.DictWriter]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    file_handle = log_path.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(file_handle, fieldnames=LOG_FIELDNAMES)
    if write_header:
        writer.writeheader()
    return file_handle, writer


def _evaluate(
    model: GPT,
    loader: StepDataLoader,
    eval_batches: int,
    device: torch.device,
    use_fp16: bool,
) -> float:
    if eval_batches <= 0:
        raise ValueError(f"eval_batches must be positive, got {eval_batches}")
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for i in range(eval_batches):
                vx, vy = loader.get_batch("val", step=i)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=use_fp16
                ):
                    _, vloss = model(vx, vy)
                assert vloss is not None
                losses.append(float(vloss.item()))
    finally:
        model.train(was_training)
    return float(sum(losses) / len(losses))


def train(
    config: dict[str, Any],
    data_dir: Path | str,
    log_path: Path | str,
    device: str | torch.device = "cpu",
    min_lr_ratio: float = 0.1,
    overfit_one_batch: bool = False,
) -> dict[str, Any]:
    """Run the pretraining loop and log structured metrics to CSV (append-only).

    Optional training config / argument defaults not listed in PRD Section 10.1:
    - ``training.eval_batches`` (default ``4``): validation batches averaged per eval event.
    - ``min_lr_ratio`` (default ``0.1``): minimum cosine-decayed LR as a fraction of peak LR.
    """
    seed = int(config.get("seed", 42))
    _set_seed(seed)

    model_cfg = config["model"]
    train_cfg = config["training"]

    batch_size = int(train_cfg["batch_size"])
    max_steps = int(train_cfg["max_steps"])
    peak_lr = float(train_cfg["learning_rate"])
    warmup_steps = int(train_cfg["warmup_steps"])
    weight_decay = float(train_cfg["weight_decay"])
    grad_clip = float(train_cfg["grad_clip"])
    eval_interval = int(train_cfg["eval_interval"])
    eval_batches = int(train_cfg.get("eval_batches", 4))
    context_length = int(model_cfg["context_length"])

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if eval_interval <= 0:
        raise ValueError(f"eval_interval must be positive, got {eval_interval}")
    if eval_batches <= 0:
        raise ValueError(f"eval_batches must be positive, got {eval_batches}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if grad_clip <= 0:
        raise ValueError(f"grad_clip must be positive, got {grad_clip}")
    if peak_lr < 0:
        raise ValueError(f"learning_rate must be non-negative, got {peak_lr}")
    if weight_decay < 0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")

    torch_device = torch.device(device)
    use_fp16 = bool(train_cfg.get("fp16", False)) and torch_device.type == "cuda"

    model = GPT(config).to(torch_device)
    print(f"GPT parameter count: {model.num_parameters():,}")
    model.train()

    loader = StepDataLoader(
        data_dir=data_dir,
        batch_size=batch_size,
        context_length=context_length,
        seed=seed,
        device=torch_device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, weight_decay=weight_decay
    )
    scaler = torch.amp.GradScaler(torch_device.type, enabled=use_fp16)

    tokens_per_step = batch_size * context_length
    fixed_batch = loader.get_batch("train", step=0) if overfit_one_batch else None
    start_time = time.perf_counter()
    final_train_loss: float | None = None
    final_val_loss: float | None = None

    file_handle, writer = _open_csv_logger(Path(log_path))
    try:
        for step in range(max_steps):
            step_start = time.perf_counter()
            lr = get_lr(step, peak_lr, warmup_steps, max_steps, min_lr_ratio=min_lr_ratio)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            x, y = fixed_batch if fixed_batch is not None else loader.get_batch("train", step=step)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=torch_device.type, dtype=torch.float16, enabled=use_fp16
            ):
                _, loss = model(x, y)
            assert loss is not None

            scaler.scale(loss).backward()
            if use_fp16:
                scaler.unscale_(optimizer)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            )
            scaler.step(optimizer)
            scaler.update()

            if torch_device.type == "cuda":
                torch.cuda.synchronize(torch_device)
            step_elapsed = max(time.perf_counter() - step_start, 1e-9)
            elapsed_sec = time.perf_counter() - start_time
            tokens_per_sec = tokens_per_step / step_elapsed
            final_train_loss = float(loss.item())

            writer.writerow(
                {
                    "step": step,
                    "split": "train",
                    "train_loss": f"{final_train_loss:.6f}",
                    "val_loss": "",
                    "learning_rate": f"{lr:.8g}",
                    "tokens_per_sec": f"{tokens_per_sec:.2f}",
                    "grad_norm": f"{grad_norm:.6f}",
                    "elapsed_sec": f"{elapsed_sec:.4f}",
                }
            )
            file_handle.flush()

            if step % eval_interval == 0 or step == max_steps - 1:
                val_loss = _evaluate(
                    model=model,
                    loader=loader,
                    eval_batches=eval_batches,
                    device=torch_device,
                    use_fp16=use_fp16,
                )
                final_val_loss = val_loss
                writer.writerow(
                    {
                        "step": step,
                        "split": "val",
                        "train_loss": "",
                        "val_loss": f"{val_loss:.6f}",
                        "learning_rate": f"{lr:.8g}",
                        "tokens_per_sec": "",
                        "grad_norm": "",
                        "elapsed_sec": f"{time.perf_counter() - start_time:.4f}",
                    }
                )
                file_handle.flush()
    finally:
        file_handle.close()

    return {
        "steps": max_steps,
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "model_training_mode": model.training,
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for pretraining and overfit-one-batch sanity checks."""
    parser = argparse.ArgumentParser(description="Train a from-scratch GPT model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing tokenized train.bin and val.bin.",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=Path("reports/train_log.csv"),
        help="Path to CSV metrics log file (appends if it exists).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on (e.g., cpu, cuda).",
    )
    parser.add_argument(
        "--overfit-one-batch",
        action="store_true",
        help="Repeat a single batch to verify loss drops near zero.",
    )
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train(
        config=config,
        data_dir=args.data_dir,
        log_path=args.log_path,
        device=args.device,
        overfit_one_batch=args.overfit_one_batch,
    )


if __name__ == "__main__":
    main()
