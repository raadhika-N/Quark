"""Count-based smoothed Bigram language model baseline."""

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

from src.tokenizer.bpe import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class BigramMetrics:
    """Evaluation metrics for a fitted Bigram model."""

    val_loss: float
    perplexity: float
    num_transitions: int


class BigramModel:
    """Count-based Bigram language model with add-alpha (Laplace-style) smoothing."""

    def __init__(self, vocab_size: int, alpha: float = 1.0) -> None:
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if alpha <= 0.0 or not math.isfinite(alpha):
            raise ValueError(f"alpha must be finite and > 0, got {alpha}")

        self.vocab_size = vocab_size
        self.alpha = float(alpha)
        self.counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
        self._fitted = False

    def _validate_tokens(self, tokens: Sequence[int] | np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D token sequence, got shape {arr.shape}")
        if len(arr) < 2:
            raise ValueError(f"{name} must contain at least 2 tokens, got {len(arr)}")
        if int(arr.min()) < 0 or int(arr.max()) >= self.vocab_size:
            raise ValueError(
                f"{name} contains token IDs outside [0, {self.vocab_size})"
            )
        return arr

    def fit(self, train_tokens: Sequence[int] | np.ndarray) -> "BigramModel":
        """Accumulate consecutive token transition counts from `train_tokens`."""
        arr = self._validate_tokens(train_tokens, "train_tokens")
        self.counts.fill(0)
        np.add.at(self.counts, (arr[:-1], arr[1:]), 1)
        self._fitted = True
        return self

    def probabilities(self) -> np.ndarray:
        """Return the `(vocab_size, vocab_size)` add-alpha smoothed probability matrix."""
        if not self._fitted:
            raise RuntimeError("BigramModel must be fitted before computing probabilities")
        row_totals = self.counts.sum(axis=1, keepdims=True) + self.alpha * self.vocab_size
        return (self.counts + self.alpha) / row_totals

    def evaluate(self, val_tokens: Sequence[int] | np.ndarray) -> BigramMetrics:
        """Compute cross-entropy loss (nats) and perplexity on `val_tokens`."""
        if not self._fitted:
            raise RuntimeError("BigramModel must be fitted before evaluation")
        arr = self._validate_tokens(val_tokens, "val_tokens")

        prev_tokens = arr[:-1]
        next_tokens = arr[1:]

        row_totals = self.counts.sum(axis=1) + self.alpha * self.vocab_size
        pair_counts = self.counts[prev_tokens, next_tokens] + self.alpha
        log_probs = np.log(pair_counts) - np.log(row_totals[prev_tokens])

        val_loss = float(-log_probs.mean())
        perplexity = float(math.exp(val_loss))
        return BigramMetrics(
            val_loss=val_loss,
            perplexity=perplexity,
            num_transitions=len(prev_tokens),
        )


def _load_vocab_size(data_dir: Path) -> int:
    """Read vocabulary size from `stats.json` or fallback `tokenizer.json`."""
    stats_path = data_dir / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if "vocab_size" not in stats:
            raise ValueError(f"Missing 'vocab_size' in {stats_path}")
        return int(stats["vocab_size"])

    tokenizer_path = data_dir / "tokenizer.json"
    if tokenizer_path.exists():
        return Tokenizer.load(tokenizer_path).vocab_size

    raise FileNotFoundError(
        f"Neither stats.json nor tokenizer.json found in {data_dir}"
    )


def _load_token_split(path: Path) -> np.ndarray:
    """Load a little-endian uint16 tokenized binary split."""
    if not path.exists():
        raise FileNotFoundError(f"Missing tokenized split file: {path}")
    return np.fromfile(path, dtype="<u2")


def _get_git_commit() -> str | None:
    """Return the current git HEAD commit hash, or None if unavailable."""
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


def run_bigram_baseline(
    data_dir: Path,
    output_path: Path,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit BigramModel on train.bin, evaluate on val.bin, and write JSON report."""
    vocab_size = _load_vocab_size(data_dir)
    train_tokens = _load_token_split(data_dir / "train.bin")
    val_tokens = _load_token_split(data_dir / "val.bin")

    model = BigramModel(vocab_size=vocab_size, alpha=alpha)
    model.fit(train_tokens)
    metrics = model.evaluate(val_tokens)

    resolved_dir = data_dir.resolve()
    try:
        data_dir_str = resolved_dir.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        data_dir_str = str(data_dir)

    report: dict[str, Any] = {
        "model": "bigram",
        "dataset": data_dir.name,
        "data_dir": data_dir_str,
        "vocab_size": vocab_size,
        "alpha": float(alpha),
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "num_transitions": metrics.num_transitions,
        "val_loss": metrics.val_loss,
        "perplexity": metrics.perplexity,
        "loss_unit": "nats",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _get_git_commit(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for evaluating the count-based Bigram baseline."""
    parser = argparse.ArgumentParser(
        description="Evaluate the count-based Bigram baseline and record metrics."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "tinyshakespeare",
        help="Directory containing train.bin, val.bin, and stats.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "bigram_baseline.json",
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Add-alpha Laplace smoothing parameter (> 0).",
    )
    args = parser.parse_args(argv)

    report = run_bigram_baseline(
        data_dir=args.data_dir,
        output_path=args.output,
        alpha=args.alpha,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
