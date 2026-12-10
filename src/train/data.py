"""Deterministic step-based data loader for tokenized binary splits."""

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
import torch

SplitName = Literal["train", "val"]


class StepDataLoader:
    """Step-indexed data loader over little-endian uint16 token files."""

    def __init__(
        self,
        data_dir: Path | str,
        batch_size: int,
        context_length: int,
        seed: int,
        device: str | torch.device = "cpu",
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}")

        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.context_length = context_length
        self.seed = seed
        self.device = torch.device(device)

        self._splits: dict[SplitName, np.memmap] = {
            "train": self._open_split("train.bin"),
            "val": self._open_split("val.bin"),
        }

    def _open_split(self, filename: str) -> np.memmap:
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing tokenized split file: {path}")
        tokens = np.memmap(path, dtype="<u2", mode="r")
        if len(tokens) <= self.context_length:
            raise ValueError(
                f"Split {path} has {len(tokens)} tokens, need > context_length ({self.context_length})"
            )
        return tokens

    def _derive_step_seed(self, split: SplitName, step: int) -> int:
        payload = f"{self.seed}:{split}:{step}".encode("utf-8")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        # Mask to 63 bits so it always fits torch.Generator.manual_seed's signed 64-bit range.
        return int.from_bytes(digest, "little") & ((1 << 63) - 1)

    def get_batch(self, split: SplitName, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x, y)` next-token prediction tensors of shape `(batch_size, context_length)`."""
        if split not in self._splits:
            raise ValueError(f"Unknown split {split!r}; expected 'train' or 'val'")
        if step < 0:
            raise ValueError(f"step must be non-negative, got {step}")

        tokens = self._splits[split]
        max_start = len(tokens) - self.context_length
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self._derive_step_seed(split, step))
        starts = torch.randint(0, max_start, (self.batch_size,), generator=generator)

        offsets = torch.arange(self.context_length, dtype=torch.int64)
        idx = starts.unsqueeze(1) + offsets.unsqueeze(0)

        x_np = np.asarray(tokens[idx.numpy()], dtype=np.int64)
        y_np = np.asarray(tokens[idx.numpy() + 1], dtype=np.int64)

        x = torch.from_numpy(x_np).to(self.device)
        y = torch.from_numpy(y_np).to(self.device)
        return x, y
