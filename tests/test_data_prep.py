"""Unit tests for deterministic dataset splitting and tokenization (T-02)."""

from pathlib import Path

import numpy as np
import pytest

from src.tokenizer.bpe import Tokenizer
from src.tokenizer.prepare import (
    load_prep_config,
    prepare_dataset,
    split_documents,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_prep_config_reads_yaml_configs() -> None:
    cpu_seed, cpu_vocab = load_prep_config(REPO_ROOT / "configs" / "config_cpu.yaml")
    gpu_seed, gpu_vocab = load_prep_config(REPO_ROOT / "configs" / "gpt_small.yaml")
    assert (cpu_seed, cpu_vocab) == (42, 2048)
    assert (gpu_seed, gpu_vocab) == (42, 8192)


def test_split_documents_is_deterministic() -> None:
    docs = [f"document {i}" for i in range(20)]
    train_a, val_a = split_documents(docs, seed=42, val_fraction=0.2)
    train_b, val_b = split_documents(docs, seed=42, val_fraction=0.2)
    train_other, val_other = split_documents(docs, seed=99, val_fraction=0.2)

    assert train_a == train_b
    assert val_a == val_b
    assert (train_a, val_a) != (train_other, val_other)


def test_split_documents_has_no_overlap() -> None:
    docs = [f"unique-doc-{i}" for i in range(20)]
    train_docs, val_docs = split_documents(docs, seed=42, val_fraction=0.1)

    assert len(train_docs) == 18
    assert len(val_docs) == 2
    assert set(train_docs).isdisjoint(set(val_docs))
    assert set(train_docs) | set(val_docs) == set(docs)


def test_prepare_writes_tokenizer_and_uint16_bin_files(tmp_path: Path) -> None:
    docs = [f"once upon a time story {i} " * 4 for i in range(10)]
    out_dir = tmp_path / "prepared"

    stats = prepare_dataset(
        documents=docs,
        output_dir=out_dir,
        vocab_size=270,
        seed=42,
        val_fraction=0.2,
    )

    tokenizer_path = out_dir / "tokenizer.json"
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"
    assert tokenizer_path.exists()
    assert train_bin.exists()
    assert val_bin.exists()

    loaded_tok = Tokenizer.load(tokenizer_path)
    assert loaded_tok.vocab_size == stats.vocab_size

    train_fromfile = np.fromfile(train_bin, dtype="<u2")
    val_memmap = np.memmap(val_bin, dtype="<u2", mode="r")

    assert len(train_fromfile) == stats.train_tokens
    assert len(val_memmap) == stats.val_tokens

    train_docs, val_docs = split_documents(docs, seed=42, val_fraction=0.2)
    assert loaded_tok.decode(train_fromfile.tolist()) == "\n".join(train_docs)
    assert loaded_tok.decode(val_memmap.tolist()) == "\n".join(val_docs)


def test_prepare_trains_tokenizer_on_train_split_only(tmp_path: Path) -> None:
    # Build 10 documents where 9 are normal train docs and 1 contains a unique
    # repeated pair ("qzqzqz...") that will only appear in val when split=0.1.
    # Find a seed that places the marker doc in val_docs.
    marker = "qzqzqzqzqz"
    docs = [f"normal story {i} with repeated words words words" for i in range(9)]
    docs.append(f"{marker} " * 10)

    chosen_seed = None
    for candidate_seed in range(100):
        _, val_docs = split_documents(docs, seed=candidate_seed, val_fraction=0.1)
        if any(marker in doc for doc in val_docs):
            chosen_seed = candidate_seed
            break
    assert chosen_seed is not None

    out_dir = tmp_path / "leak_check"
    prepare_dataset(
        documents=docs,
        output_dir=out_dir,
        vocab_size=265,
        seed=chosen_seed,
        val_fraction=0.1,
    )

    tok = Tokenizer.load(out_dir / "tokenizer.json")
    # 'q' and 'z' never appear in train_docs, so marker must remain unmerged.
    assert len(tok.encode(marker)) == len(marker.encode("utf-8"))


def test_prepare_is_reproducible_end_to_end(tmp_path: Path) -> None:
    docs = [f"alpha beta gamma delta {i}" for i in range(15)]
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    prepare_dataset(docs, output_dir=dir_a, vocab_size=265, seed=42, val_fraction=0.2)
    prepare_dataset(docs, output_dir=dir_b, vocab_size=265, seed=42, val_fraction=0.2)

    for filename in ("tokenizer.json", "train.bin", "val.bin"):
        assert (dir_a / filename).read_bytes() == (dir_b / filename).read_bytes()


def test_prepare_reports_compression_statistics_and_tokenizes_all_docs(
    tmp_path: Path,
) -> None:
    docs = ["abababab cdcdcdcd " * 10 for _ in range(10)]
    out_dir = tmp_path / "stats_check"

    stats = prepare_dataset(
        documents=docs,
        output_dir=out_dir,
        vocab_size=265,
        seed=42,
        val_fraction=0.2,
        max_bpe_chars=100,
    )

    train_docs, val_docs = split_documents(docs, seed=42, val_fraction=0.2)
    expected_train_bytes = len("\n".join(train_docs).encode("utf-8"))
    expected_val_bytes = len("\n".join(val_docs).encode("utf-8"))

    assert stats.vocab_size == 265
    assert stats.train_bytes == expected_train_bytes
    assert stats.val_bytes == expected_val_bytes
    assert stats.train_tokens < stats.train_bytes
    assert stats.val_tokens < stats.val_bytes
    assert stats.overall_compression_ratio == pytest.approx(
        stats.total_bytes / stats.total_tokens
    )
    assert stats.overall_compression_ratio > 1.0
