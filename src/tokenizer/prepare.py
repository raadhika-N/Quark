"""Deterministic train/validation splitting and BPE tokenization pipeline."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import urlretrieve

import numpy as np
import yaml

from src.tokenizer.bpe import Tokenizer, train

UINT16_MAX = 65535
TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class PrepStats:
    """Summary statistics from preparing a tokenized dataset."""

    requested_vocab_size: int
    vocab_size: int
    train_bytes: int
    train_chars: int
    train_tokens: int
    val_bytes: int
    val_chars: int
    val_tokens: int
    train_compression_ratio: float
    val_compression_ratio: float
    total_bytes: int
    total_tokens: int
    overall_compression_ratio: float


def load_prep_config(config_path: Path | str) -> tuple[int, int]:
    """Read `(seed, vocab_size)` from a Quark YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "seed" not in cfg or "model" not in cfg:
        raise ValueError(f"Invalid config schema in {path}")
    seed = int(cfg["seed"])
    vocab_size = int(cfg["model"]["vocab_size"])
    return seed, vocab_size


def split_documents(
    documents: Sequence[str],
    seed: int,
    val_fraction: float = 0.1,
) -> tuple[list[str], list[str]]:
    """Deterministically partition documents into disjoint train and val splits."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if len(documents) < 2:
        raise ValueError("Need at least 2 documents to form train and val splits")

    indices = list(range(len(documents)))
    random.Random(seed).shuffle(indices)

    val_count = max(1, int(len(documents) * val_fraction))
    if val_count >= len(documents):
        val_count = len(documents) - 1
    split_idx = len(documents) - val_count

    train_docs = [documents[i] for i in indices[:split_idx]]
    val_docs = [documents[i] for i in indices[split_idx:]]
    return train_docs, val_docs


def _select_bpe_training_docs(
    train_docs: Sequence[str],
    max_bpe_chars: int | None,
) -> list[str]:
    """Return a deterministic prefix of `train_docs` bounded by `max_bpe_chars`."""
    if max_bpe_chars is None:
        return list(train_docs)
    if max_bpe_chars <= 0:
        raise ValueError(f"max_bpe_chars must be positive, got {max_bpe_chars}")

    selected: list[str] = []
    remaining = max_bpe_chars
    for doc in train_docs:
        if remaining <= 0:
            break
        if len(doc) <= remaining:
            selected.append(doc)
            remaining -= len(doc)
        else:
            selected.append(doc[:remaining])
            remaining = 0
    return selected


def _encode_and_write_bin(
    docs: Sequence[str],
    tokenizer: Tokenizer,
    out_path: Path,
) -> tuple[int, int, int]:
    """Encode documents separated by `\\n` and write little-endian uint16 tokens."""
    if tokenizer.vocab_size - 1 > UINT16_MAX:
        raise ValueError(
            f"Tokenizer vocab_size {tokenizer.vocab_size} exceeds uint16 max ({UINT16_MAX})"
        )

    sep_ids = tokenizer.encode("\n")
    byte_count = 0
    char_count = 0
    token_count = 0
    sep_bytes = len("\n".encode("utf-8"))

    with out_path.open("wb") as f:
        for idx, doc in enumerate(docs):
            if idx > 0:
                np.asarray(sep_ids, dtype="<u2").tofile(f)
                byte_count += sep_bytes
                char_count += 1
                token_count += len(sep_ids)
            ids = tokenizer.encode(doc)
            np.asarray(ids, dtype="<u2").tofile(f)
            byte_count += len(doc.encode("utf-8"))
            char_count += len(doc)
            token_count += len(ids)

    return byte_count, char_count, token_count


def prepare_dataset(
    documents: Sequence[str],
    output_dir: Path | str,
    vocab_size: int,
    seed: int = 42,
    val_fraction: float = 0.1,
    max_bpe_chars: int | None = None,
) -> PrepStats:
    """Split documents, train BPE on train split only, and write uint16 binaries."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs = split_documents(
        documents, seed=seed, val_fraction=val_fraction
    )
    bpe_train_docs = _select_bpe_training_docs(train_docs, max_bpe_chars=max_bpe_chars)
    print(
        f"[prepare] Training BPE tokenizer (vocab_size={vocab_size}, bpe_docs={len(bpe_train_docs)})...",
        file=sys.stderr,
        flush=True,
    )
    t0 = time.perf_counter()
    tokenizer = train(bpe_train_docs, vocab_size=vocab_size)
    tokenizer.save(out_dir / "tokenizer.json")
    print(
        f"[prepare] Trained tokenizer (vocab_size={tokenizer.vocab_size}) in {time.perf_counter() - t0:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    print(f"[prepare] Encoding {len(train_docs)} train documents...", file=sys.stderr, flush=True)
    t1 = time.perf_counter()
    train_bytes, train_chars, train_tokens = _encode_and_write_bin(
        train_docs, tokenizer, out_dir / "train.bin"
    )
    print(
        f"[prepare] Encoded train.bin ({train_tokens:,} tokens) in {time.perf_counter() - t1:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    print(f"[prepare] Encoding {len(val_docs)} val documents...", file=sys.stderr, flush=True)
    t2 = time.perf_counter()
    val_bytes, val_chars, val_tokens = _encode_and_write_bin(
        val_docs, tokenizer, out_dir / "val.bin"
    )
    print(
        f"[prepare] Encoded val.bin ({val_tokens:,} tokens) in {time.perf_counter() - t2:.2f}s",
        file=sys.stderr,
        flush=True,
    )

    total_bytes = train_bytes + val_bytes
    total_tokens = train_tokens + val_tokens
    stats = PrepStats(
        requested_vocab_size=vocab_size,
        vocab_size=tokenizer.vocab_size,
        train_bytes=train_bytes,
        train_chars=train_chars,
        train_tokens=train_tokens,
        val_bytes=val_bytes,
        val_chars=val_chars,
        val_tokens=val_tokens,
        train_compression_ratio=train_bytes / train_tokens if train_tokens else 0.0,
        val_compression_ratio=val_bytes / val_tokens if val_tokens else 0.0,
        total_bytes=total_bytes,
        total_tokens=total_tokens,
        overall_compression_ratio=total_bytes / total_tokens if total_tokens else 0.0,
    )
    (out_dir / "stats.json").write_text(
        json.dumps(asdict(stats), indent=2), encoding="utf-8"
    )
    return stats


def load_tinyshakespeare(
    input_path: Path | None = None,
    download: bool = False,
) -> list[str]:
    """Load TinyShakespeare from disk (or download if requested) as paragraph blocks."""
    path = input_path or (REPO_ROOT / "data" / "raw" / "tinyshakespeare.txt")
    if not path.exists():
        if not download:
            raise FileNotFoundError(
                f"TinyShakespeare file not found at {path}. "
                "Pass --download or provide --input-path."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(TINYSHAKESPEARE_URL, path)

    text = path.read_text(encoding="utf-8")
    blocks = [block for block in text.split("\n\n") if block.strip()]
    return blocks


def load_tinystories(
    input_path: Path | None = None,
    download: bool = False,
    max_stories: int = 10000,
) -> list[str]:
    """Load a TinyStories subset from local text or Hugging Face `datasets`."""
    path = input_path or (REPO_ROOT / "data" / "raw" / "tinystories.txt")
    if path.exists():
        text = path.read_text(encoding="utf-8")
        return [doc for doc in text.split("\n\n") if doc.strip()]

    if not download:
        raise FileNotFoundError(
            f"TinyStories file not found at {path}. "
            "Pass --download to fetch via Hugging Face datasets or provide --input-path."
        )

    from datasets import load_dataset

    ds = load_dataset("roneneldan/TinyStories", split=f"train[:{max_stories}]")
    return [row["text"] for row in ds if row.get("text", "").strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare tokenized datasets for Quark.")
    parser.add_argument(
        "--dataset",
        choices=("tinyshakespeare", "tinystories"),
        required=True,
        help="Which dataset preset to prepare.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config path (defaults to config_cpu.yaml or gpt_small.yaml).",
    )
    parser.add_argument("--input-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-stories", type=int, default=10000)
    parser.add_argument("--max-bpe-chars", type=int, default=500000)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    default_config = (
        REPO_ROOT / "configs" / "config_cpu.yaml"
        if args.dataset == "tinyshakespeare"
        else REPO_ROOT / "configs" / "gpt_small.yaml"
    )
    config_path = args.config or default_config
    seed, vocab_size = load_prep_config(config_path)
    output_dir = args.output_dir or (REPO_ROOT / "data" / args.dataset)

    if args.dataset == "tinyshakespeare":
        docs = load_tinyshakespeare(input_path=args.input_path, download=args.download)
    else:
        docs = load_tinystories(
            input_path=args.input_path,
            download=args.download,
            max_stories=args.max_stories,
        )

    stats = prepare_dataset(
        documents=docs,
        output_dir=output_dir,
        vocab_size=vocab_size,
        seed=seed,
        val_fraction=args.val_fraction,
        max_bpe_chars=args.max_bpe_chars,
    )
    print(json.dumps(asdict(stats), indent=2))


if __name__ == "__main__":
    main()
