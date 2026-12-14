"""Core pretraining loop, LR schedule, CSV logging, and checkpoint/resume (T-05, T-06)."""

import argparse
import csv
import io
import json
import math
import random
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.model.gpt import GPT
from src.train.checkpoint import (
    atomic_write,
    capture_rng_state,
    load_checkpoint,
    load_resume_steps,
    restore_rng_state,
    resume_sidecar_path,
    save_checkpoint,
    sync_to_dir,
    sync_to_hf_hub,
)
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


_RESUME_MODEL_KEYS: tuple[str, ...] = (
    "vocab_size",
    "n_layers",
    "n_heads",
    "d_model",
    "context_length",
    "tie_weights",
)


def _validate_resume_config(saved_config: dict[str, Any], current_config: dict[str, Any]) -> None:
    """Reject resuming from a checkpoint with incompatible architecture, batch_size, or seed."""
    mismatches: list[str] = []

    saved_seed = int(saved_config.get("seed", 42))
    current_seed = int(current_config.get("seed", 42))
    if saved_seed != current_seed:
        mismatches.append(f"seed (saved={saved_seed}, current={current_seed})")

    saved_model = saved_config.get("model", {})
    current_model = current_config.get("model", {})
    for key in _RESUME_MODEL_KEYS:
        saved_val = saved_model.get(key, True if key == "tie_weights" else None)
        current_val = current_model.get(key, True if key == "tie_weights" else None)
        if saved_val != current_val:
            mismatches.append(f"model.{key} (saved={saved_val}, current={current_val})")

    saved_bs = saved_config.get("training", {}).get("batch_size")
    current_bs = current_config.get("training", {}).get("batch_size")
    try:
        saved_bs_norm = int(saved_bs) if saved_bs is not None else None
        current_bs_norm = int(current_bs) if current_bs is not None else None
    except (TypeError, ValueError):
        saved_bs_norm, current_bs_norm = saved_bs, current_bs
    if saved_bs_norm != current_bs_norm:
        mismatches.append(f"training.batch_size (saved={saved_bs}, current={current_bs})")

    if mismatches:
        raise ValueError(
            "Incompatible config for resume: " + "; ".join(mismatches)
        )


def _open_csv_logger(log_path: Path, overwrite: bool = False) -> tuple[Any, csv.DictWriter]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    write_header = overwrite or not log_path.exists() or log_path.stat().st_size == 0
    file_handle = log_path.open(mode, encoding="utf-8", newline="")
    writer = csv.DictWriter(file_handle, fieldnames=LOG_FIELDNAMES)
    if write_header:
        writer.writeheader()
    return file_handle, writer


def _truncate_csv_after_step(log_path: Path, max_step: int) -> None:
    """Atomically drop torn/malformed rows and rows with ``step > max_step`` after a crash."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return
    with log_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    kept: list[dict[str, str]] = []
    for row in rows:
        if None in row or any(row.get(name) is None for name in fieldnames):
            continue
        try:
            row_step = int(row["step"])
        except (TypeError, ValueError):
            continue
        if row_step <= max_step:
            kept.append(row)

    if len(kept) == len(rows):
        return

    def _write_csv(raw_f: Any) -> None:
        text_f = io.TextIOWrapper(raw_f, encoding="utf-8", newline="")
        try:
            writer = csv.DictWriter(text_f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(kept)
            text_f.flush()
        finally:
            text_f.detach()

    atomic_write(log_path, _write_csv)


def _clear_resume_steps(log_path: Path) -> None:
    resume_sidecar_path(log_path).unlink(missing_ok=True)


def _record_resume_step(log_path: Path, resume_step: int) -> None:
    existing = [s for s in load_resume_steps(log_path) if s < resume_step]
    steps = sorted(set(existing) | {resume_step})
    data = (json.dumps({"resume_steps": steps}) + "\n").encode("utf-8")
    atomic_write(resume_sidecar_path(log_path), lambda f: f.write(data))


def _save_and_sync_checkpoint(
    ckpt_path: Path,
    step: int,
    config: dict[str, Any],
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    use_fp16: bool,
    sync_fn: Callable[[Path], None] | None,
) -> None:
    """Finalize local checkpoint first, then run optional sync (errors propagate loudly)."""
    payload = {
        "step": step,
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if use_fp16 else None,
        "rng_state": capture_rng_state(),
    }
    save_checkpoint(ckpt_path, payload)
    if sync_fn is not None:
        sync_fn(ckpt_path)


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
    checkpoint_dir: Path | str | None = None,
    resume: bool = True,
    sync_fn: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Run the pretraining loop and log structured metrics to CSV (append-only).

    Optional training config / argument defaults not listed in PRD Section 10.1:
    - ``training.eval_batches`` (default ``4``): validation batches averaged per eval event.
    - ``training.checkpoint_interval_minutes`` (default ``10``): periodic checkpoint interval.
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
    checkpoint_interval_minutes = float(train_cfg.get("checkpoint_interval_minutes", 10))
    context_length = int(model_cfg["context_length"])

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if eval_interval <= 0:
        raise ValueError(f"eval_interval must be positive, got {eval_interval}")
    if eval_batches <= 0:
        raise ValueError(f"eval_batches must be positive, got {eval_batches}")
    if not math.isfinite(checkpoint_interval_minutes) or checkpoint_interval_minutes <= 0:
        raise ValueError(
            "checkpoint_interval_minutes must be finite and positive, "
            f"got {checkpoint_interval_minutes}"
        )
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

    ckpt_path = Path(checkpoint_dir) / "latest.pt" if checkpoint_dir is not None else None
    start_step = 0
    resumed_rng_state: dict[str, Any] | None = None
    if ckpt_path is not None and resume and ckpt_path.exists():
        ckpt = load_checkpoint(ckpt_path)
        _validate_resume_config(ckpt["config"], config)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if use_fp16 and ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt["step"]) + 1
        resumed_rng_state = ckpt["rng_state"]

    log_file_path = Path(log_path)
    if ckpt_path is not None and not resume:
        _clear_resume_steps(log_file_path)
    if start_step > 0:
        _truncate_csv_after_step(log_file_path, max_step=start_step - 1)

    if start_step >= max_steps:
        return {
            "steps": 0,
            "final_train_loss": None,
            "final_val_loss": None,
            "model_training_mode": model.training,
        }

    if start_step > 0:
        _record_resume_step(log_file_path, start_step)

    tokens_per_step = batch_size * context_length
    fixed_batch = loader.get_batch("train", step=0) if overfit_one_batch else None
    start_time = time.perf_counter()
    checkpoint_interval_sec = checkpoint_interval_minutes * 60.0
    last_save_time = time.monotonic()
    last_saved_step: int | None = None
    final_train_loss: float | None = None
    final_val_loss: float | None = None

    if resumed_rng_state is not None:
        restore_rng_state(resumed_rng_state)

    file_handle, writer = _open_csv_logger(
        log_file_path, overwrite=(ckpt_path is not None and not resume)
    )
    try:
        for step in range(start_step, max_steps):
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

            if ckpt_path is not None and (
                time.monotonic() - last_save_time >= checkpoint_interval_sec
            ):
                _save_and_sync_checkpoint(
                    ckpt_path=ckpt_path,
                    step=step,
                    config=config,
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    use_fp16=use_fp16,
                    sync_fn=sync_fn,
                )
                last_saved_step = step
                last_save_time = time.monotonic()

        if ckpt_path is not None and last_saved_step != max_steps - 1:
            _save_and_sync_checkpoint(
                ckpt_path=ckpt_path,
                step=max_steps - 1,
                config=config,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                use_fp16=use_fp16,
                sync_fn=sync_fn,
            )
    finally:
        file_handle.close()

    return {
        "steps": max_steps - start_step,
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
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for rolling latest.pt checkpoints (disabled when omitted).",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start from step 0 even if latest.pt exists in --checkpoint-dir.",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Optional private Hugging Face Hub repo ID to sync finalized checkpoints to.",
    )
    parser.add_argument(
        "--sync-dir",
        type=Path,
        default=None,
        help="Optional directory (e.g. Google Drive) to atomically copy finalized checkpoints to.",
    )
    parser.add_argument(
        "--sync-log",
        action="store_true",
        help="Also sync the CSV log (and resume metadata) alongside checkpoints.",
    )
    args = parser.parse_args(argv)

    if (args.sync_dir is not None or args.hf_repo_id is not None) and args.checkpoint_dir is None:
        parser.error("--sync-dir and --hf-repo-id require --checkpoint-dir")
    if args.hf_repo_id is not None and not args.hf_repo_id.strip():
        parser.error("--hf-repo-id must be a non-empty string")

    with args.config.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    sync_fn: Callable[[Path], None] | None = None
    if args.sync_dir is not None or args.hf_repo_id is not None:
        sync_dir = args.sync_dir
        hf_repo_id = args.hf_repo_id
        log_path = args.log_path
        sync_log = args.sync_log

        def _sync(ckpt_path: Path) -> None:
            targets: list[Path] = [ckpt_path]
            if sync_log:
                for extra in (log_path, resume_sidecar_path(log_path)):
                    if extra.exists():
                        targets.append(extra)
            for target in targets:
                if sync_dir is not None:
                    sync_to_dir(target, sync_dir)
                if hf_repo_id is not None:
                    try:
                        sync_to_hf_hub(target, repo_id=hf_repo_id, private=True)
                    except Exception as exc:
                        print(
                            f"WARNING: HF Hub sync failed for {target} "
                            f"(local file preserved): {exc}",
                            file=sys.stderr,
                        )

        sync_fn = _sync

    train(
        config=config,
        data_dir=args.data_dir,
        log_path=args.log_path,
        device=args.device,
        overfit_one_batch=args.overfit_one_batch,
        checkpoint_dir=args.checkpoint_dir,
        resume=not args.no_resume,
        sync_fn=sync_fn,
    )


if __name__ == "__main__":
    main()
