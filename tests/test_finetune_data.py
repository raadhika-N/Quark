"""Unit tests for deterministic translation dataset preparation (T-10)."""

import pytest

from src.finetune.config import DataConfig
from src.finetune.data import (
    TranslationExample,
    TranslationSplits,
    prepare_translation_splits,
)


def _make_data_config(
    train_size: int = 4,
    val_size: int = 2,
    test_size: int = 2,
    min_chars: int = 2,
    max_chars: int = 100,
    deduplicate: bool = True,
) -> DataConfig:
    return DataConfig(
        dataset_id="cfilt/iitb-english-hindi",
        dataset_revision="main",
        source_lang="en",
        target_lang="hi",
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        max_seq_length=256,
        min_chars=min_chars,
        max_chars=max_chars,
        deduplicate=deduplicate,
    )


def _synthetic_pairs(n: int, nested: bool = False) -> list[dict]:
    items = []
    for i in range(n):
        pair = {"en": f"Hello sentence {i}", "hi": f"नमस्ते वाक्य {i}"}
        items.append({"translation": pair} if nested else pair)
    return items


def test_prepare_splits_returns_exact_sizes_and_metadata() -> None:
    """Splits match requested sizes and preserve seed and dataset revision metadata."""
    cfg = _make_data_config(train_size=5, val_size=2, test_size=3)
    examples = _synthetic_pairs(15)

    splits = prepare_translation_splits(examples, cfg, seed=42)

    assert isinstance(splits, TranslationSplits)
    assert len(splits.train) == 5
    assert len(splits.val) == 2
    assert len(splits.test) == 3
    assert splits.seed == 42
    assert splits.dataset_id == "cfilt/iitb-english-hindi"
    assert splits.dataset_revision == "main"
    assert all(isinstance(ex, TranslationExample) for ex in splits.train)


def test_prepare_splits_formats_prompt_and_text_consistently() -> None:
    """Formatted examples include prompt (without target) and full training text."""
    cfg = _make_data_config(train_size=1, val_size=1, test_size=1)
    examples = [
        {"en": "Good morning", "hi": "सुप्रभात"},
        {"en": "Thank you", "hi": "धन्यवाद"},
        {"en": "See you soon", "hi": "जल्द मिलते हैं"},
    ]

    splits = prepare_translation_splits(examples, cfg, seed=42)
    ex = splits.train[0]

    assert ex.prompt == f"Translate English to Hindi:\nEnglish: {ex.source}\nHindi:"
    assert ex.text == f"Translate English to Hindi:\nEnglish: {ex.source}\nHindi: {ex.target}"


def test_prepare_splits_supports_hf_nested_translation_format() -> None:
    """Supports cfilt/iitb-english-hindi nested {'translation': {'en': ..., 'hi': ...}} rows."""
    cfg = _make_data_config(train_size=2, val_size=1, test_size=1)
    examples = _synthetic_pairs(6, nested=True)

    splits = prepare_translation_splits(examples, cfg, seed=7)
    assert len(splits.train) == 2
    assert len(splits.val) == 1
    assert len(splits.test) == 1


def test_prepare_splits_filters_invalid_empty_and_length_outliers() -> None:
    """Invalid types, empty strings, and out-of-range lengths are filtered out."""
    cfg = _make_data_config(train_size=1, val_size=1, test_size=1, min_chars=3, max_chars=20)
    examples = [
        {"en": "", "hi": "खाली"},                          # empty source
        {"en": "Valid one", "hi": "   "},                  # whitespace target
        {"en": "hi", "hi": "नमस्ते"},                      # source < min_chars
        {"en": "Valid two", "hi": "अ"},                    # target < min_chars
        {"en": "x" * 25, "hi": "बहुत लंबा"},              # source > max_chars
        {"en": None, "hi": "अमान्य"},                      # non-string
        {"other": "missing keys"},                         # invalid structure
        {"en": "  Valid A  ", "hi": "  मान्य अ  "},        # valid (stripped)
        {"en": "Valid B", "hi": "मान्य ब"},                # valid
        {"en": "Valid C", "hi": "मान्य स"},                # valid
    ]

    splits = prepare_translation_splits(examples, cfg, seed=42)
    all_examples = splits.train + splits.val + splits.test

    assert len(all_examples) == 3
    assert {ex.source for ex in all_examples} == {"Valid A", "Valid B", "Valid C"}


def test_prepare_splits_deduplicates_exact_pairs() -> None:
    """Exact duplicate (en, hi) pairs are removed before splitting."""
    cfg = _make_data_config(train_size=2, val_size=1, test_size=1, deduplicate=True)
    examples = [
        {"en": "Pair 1", "hi": "जोड़ी 1"},
        {"en": "Pair 1", "hi": "जोड़ी 1"},  # exact duplicate
        {"en": "Pair 2", "hi": "जोड़ी 2"},
        {"en": "Pair 3", "hi": "जोड़ी 3"},
        {"en": "Pair 4", "hi": "जोड़ी 4"},
    ]

    splits = prepare_translation_splits(examples, cfg, seed=42)
    all_pairs = [(ex.source, ex.target) for ex in (splits.train + splits.val + splits.test)]
    assert len(all_pairs) == 4
    assert len(set(all_pairs)) == 4


def test_prepare_splits_is_deterministic_and_order_independent() -> None:
    """Same inputs (even in different order) and same seed yield identical splits."""
    cfg = _make_data_config(train_size=4, val_size=2, test_size=2)
    examples = _synthetic_pairs(12)

    s1 = prepare_translation_splits(examples, cfg, seed=42)
    s2 = prepare_translation_splits(list(reversed(examples)), cfg, seed=42)
    s3 = prepare_translation_splits(examples, cfg, seed=99)

    assert s1 == s2
    assert s1.train != s3.train or s1.test != s3.test


def test_prepare_splits_guarantees_zero_overlap() -> None:
    """Train, validation, and test splits have zero overlapping pairs."""
    cfg = _make_data_config(train_size=10, val_size=5, test_size=5)
    examples = _synthetic_pairs(30)

    splits = prepare_translation_splits(examples, cfg, seed=42)
    train_set = {(ex.source, ex.target) for ex in splits.train}
    val_set = {(ex.source, ex.target) for ex in splits.val}
    test_set = {(ex.source, ex.target) for ex in splits.test}

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_prepare_splits_insufficient_data_raises() -> None:
    """Raises ValueError with clear message when valid examples are fewer than requested."""
    cfg = _make_data_config(train_size=5, val_size=2, test_size=2)
    examples = _synthetic_pairs(4)

    with pytest.raises(ValueError, match="Insufficient valid translation pairs"):
        prepare_translation_splits(examples, cfg, seed=42)
