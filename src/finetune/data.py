"""Deterministic dataset filtering, deduplication, formatting, and splitting (T-10)."""

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from src.finetune.config import DataConfig, LoraFineTuneConfig


@dataclass(frozen=True)
class TranslationExample:
    """A single formatted translation example."""

    source: str
    target: str
    prompt: str
    text: str


@dataclass(frozen=True)
class TranslationSplits:
    """Deterministic, non-overlapping train/val/test translation splits."""

    train: tuple[TranslationExample, ...]
    val: tuple[TranslationExample, ...]
    test: tuple[TranslationExample, ...]
    seed: int
    dataset_id: str
    dataset_revision: str


def _extract_pair(item: Any, source_lang: str, target_lang: str) -> tuple[str, str] | None:
    """Extract and strip a (source, target) pair from nested or flat row formats."""
    if not isinstance(item, Mapping):
        return None
    raw_pair = item["translation"] if "translation" in item else item
    if not isinstance(raw_pair, Mapping):
        return None

    src = raw_pair.get(source_lang)
    tgt = raw_pair.get(target_lang)
    if not isinstance(src, str) or not isinstance(tgt, str):
        return None

    src_clean = src.strip()
    tgt_clean = tgt.strip()
    if not src_clean or not tgt_clean:
        return None
    return src_clean, tgt_clean


def _format_example(source: str, target: str) -> TranslationExample:
    """Format a cleaned (source, target) pair for English-to-Hindi translation."""
    prompt = f"Translate English to Hindi:\nEnglish: {source}\nHindi:"
    text = f"{prompt} {target}"
    return TranslationExample(source=source, target=target, prompt=prompt, text=text)


def prepare_translation_splits(
    examples: Iterable[Mapping[str, Any]],
    config: DataConfig | LoraFineTuneConfig,
    seed: int,
) -> TranslationSplits:
    """Filter, deduplicate, format, and deterministically split translation pairs."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")

    cfg = config.data if isinstance(config, LoraFineTuneConfig) else config

    valid_pairs: list[tuple[str, str]] = []
    for item in examples:
        pair = _extract_pair(item, cfg.source_lang, cfg.target_lang)
        if pair is None:
            continue
        src, tgt = pair
        if not (cfg.min_chars <= len(src) <= cfg.max_chars):
            continue
        if not (cfg.min_chars <= len(tgt) <= cfg.max_chars):
            continue
        valid_pairs.append((src, tgt))

    if cfg.deduplicate:
        # Sort before shuffling so output never depends on set/input iteration order.
        ordered_pairs = sorted(set(valid_pairs))
    else:
        ordered_pairs = sorted(valid_pairs)

    needed = cfg.train_size + cfg.val_size + cfg.test_size
    if len(ordered_pairs) < needed:
        raise ValueError(
            f"Insufficient valid translation pairs: need {needed} "
            f"({cfg.train_size} train + {cfg.val_size} val + {cfg.test_size} test), "
            f"got {len(ordered_pairs)}"
        )

    rng = random.Random(seed)
    rng.shuffle(ordered_pairs)

    train_end = cfg.train_size
    val_end = train_end + cfg.val_size
    test_end = val_end + cfg.test_size

    train = tuple(_format_example(s, t) for s, t in ordered_pairs[:train_end])
    val = tuple(_format_example(s, t) for s, t in ordered_pairs[train_end:val_end])
    test = tuple(_format_example(s, t) for s, t in ordered_pairs[val_end:test_end])

    return TranslationSplits(
        train=train,
        val=val,
        test=test,
        seed=seed,
        dataset_id=cfg.dataset_id,
        dataset_revision=cfg.dataset_revision,
    )
