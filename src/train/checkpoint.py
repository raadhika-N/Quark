"""Crash-safe atomic checkpointing, RNG state, and push-only sync utilities (T-06).

Remote synchronization in T-06 is push-only (``sync_to_dir`` and ``sync_to_hf_hub``).
Downloading/restoring remote checkpoints on startup for ephemeral runtimes is deferred to T-08.
"""

import json
import os
import random
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

REQUIRED_CHECKPOINT_KEYS: tuple[str, ...] = (
    "step",
    "config",
    "model_state_dict",
    "optimizer_state_dict",
    "scaler_state_dict",
    "rng_state",
)
_REQUIRED_RNG_KEYS: tuple[str, ...] = ("python", "numpy", "torch_cpu", "torch_cuda")


def _validate_rng_state(rng_state: Any) -> None:
    if not isinstance(rng_state, dict):
        raise ValueError(f"rng_state must be a dict, got {type(rng_state).__name__}")
    missing = [key for key in _REQUIRED_RNG_KEYS if key not in rng_state]
    if missing:
        raise ValueError(f"rng_state missing required keys: {', '.join(missing)}")


def _validate_checkpoint_state(state: Any) -> None:
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint payload must be a dict, got {type(state).__name__}")
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in state]
    if missing:
        raise ValueError(f"Checkpoint missing required keys: {', '.join(missing)}")
    step = state["step"]
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"Checkpoint step must be a non-negative int, got {step!r}")
    _validate_rng_state(state["rng_state"])


def _fsync_dir(directory: Path) -> None:
    """Best-effort fsync of a directory entry after atomic rename (POSIX)."""
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def atomic_write(target_path: Path, write_fn: Callable[[BinaryIO], None]) -> None:
    """Write via ``<target>.tmp``, fsync file, atomically replace, and fsync parent dir."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    try:
        with tmp_path.open("wb") as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(target_path.parent)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, CPU Torch, and (if available) CUDA Torch RNG states."""
    torch_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch_cuda,
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore Python, NumPy, CPU Torch, and (when available) CUDA Torch RNG states."""
    _validate_rng_state(rng_state)
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch_cpu"])
    if rng_state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["torch_cuda"])


def save_checkpoint(path: Path | str, state: dict[str, Any]) -> None:
    """Atomically save a checkpoint dict to ``path`` via ``<path>.tmp`` and ``os.replace``."""
    _validate_checkpoint_state(state)
    atomic_write(Path(path), lambda f: torch.save(state, f))


def load_checkpoint(path: Path | str) -> dict[str, Any]:
    """Load and validate a checkpoint from a trusted local path onto CPU.

    Uses ``weights_only=False`` because Python and NumPy RNG states are non-tensor
    objects (PyTorch 2.6+ defaults to ``weights_only=True``). Only load checkpoints
    from trusted sources.
    """
    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {target_path}")

    try:
        payload = torch.load(target_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Failed to load checkpoint from {target_path}: {exc}") from exc

    _validate_checkpoint_state(payload)
    return payload


def sync_to_dir(path: Path | str, dest_dir: Path | str) -> Path:
    """Atomically copy a finalized checkpoint file into ``dest_dir`` (push-only; pull in T-08)."""
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found for sync: {src_path}")

    dest_path = Path(dest_dir) / src_path.name

    def _copy(dst_f: BinaryIO) -> None:
        with src_path.open("rb") as src_f:
            shutil.copyfileobj(src_f, dst_f)

    atomic_write(dest_path, _copy)
    return dest_path


def sync_to_hf_hub(
    path: Path | str,
    repo_id: str,
    path_in_repo: str | None = None,
    private: bool = True,
    max_attempts: int = 3,
    retry_delay_sec: float = 2.0,
) -> None:
    """Upload a finalized file to HF Hub with exponential-backoff retries."""
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found for sync: {src_path}")
    if not repo_id or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty string")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
    if retry_delay_sec < 0:
        raise ValueError(f"retry_delay_sec must be >= 0, got {retry_delay_sec}")

    from huggingface_hub import HfApi

    api = HfApi()
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(src_path),
                path_in_repo=path_in_repo or src_path.name,
                repo_id=repo_id,
            )
            return
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_attempts and retry_delay_sec > 0:
                time.sleep(retry_delay_sec * (2**attempt))

    assert last_exc is not None
    raise last_exc


def resume_sidecar_path(log_path: Path | str) -> Path:
    """Return the sidecar JSON path storing explicit resume steps for ``log_path``."""
    p = Path(log_path)
    return p.with_name(f"{p.name}.resumes.json")


def load_resume_steps(log_path: Path | str) -> list[int]:
    """Load explicit resume steps from ``<log_path>.resumes.json`` if present."""
    sidecar = resume_sidecar_path(log_path)
    if not sidecar.exists():
        return []
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        return sorted({int(s) for s in payload.get("resume_steps", [])})
    except (OSError, ValueError, TypeError):
        return []
