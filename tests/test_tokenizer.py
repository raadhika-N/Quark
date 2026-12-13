"""Unit tests for the byte-level BPE tokenizer (T-02)."""

import json
from pathlib import Path

import pytest

from src.tokenizer.bpe import Tokenizer, train


def test_round_trip_ascii() -> None:
    tokenizer = train(["Hello, world! 123"], vocab_size=256)
    text = "Hello, world! 123"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_round_trip_unicode_and_emojis() -> None:
    tokenizer = train(["नमस्ते 🌍🚀 café"], vocab_size=256)
    text = "नमस्ते 🌍🚀 café"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_round_trip_whitespace_and_newlines() -> None:
    tokenizer = train(["  leading\t\n\r\ntrailing  "], vocab_size=256)
    text = "  leading\t\n\r\ntrailing  "
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_round_trip_empty_string() -> None:
    tokenizer = train([""], vocab_size=256)
    assert tokenizer.encode("") == []
    assert tokenizer.decode([]) == ""


def test_encode_returns_valid_byte_ids_in_base_vocab() -> None:
    tokenizer = train(["abc"], vocab_size=256)
    assert tokenizer.encode("abc") == [97, 98, 99]


def test_train_rejects_vocab_size_below_256() -> None:
    with pytest.raises(ValueError):
        train(["hello"], vocab_size=255)


def test_decode_rejects_out_of_range_token_ids() -> None:
    tokenizer = train(["hello"], vocab_size=256)
    with pytest.raises(ValueError):
        tokenizer.decode([256])
    with pytest.raises(ValueError):
        tokenizer.decode([-1])


def test_bpe_merging_reduces_token_count() -> None:
    tokenizer = train(["abababab " * 10], vocab_size=260)
    sample = "abababab"
    encoded = tokenizer.encode(sample)
    assert len(encoded) < len(sample.encode("utf-8"))
    assert tokenizer.decode(encoded) == sample


def test_bpe_round_trip_with_merges_on_unicode_and_whitespace() -> None:
    corpus = [
        "नमस्ते 🌍🚀 café\n" * 5,
        "  leading\t\n\r\ntrailing  " * 5,
    ]
    tokenizer = train(corpus, vocab_size=270)
    for text in ("नमस्ते 🌍🚀 café\n", "  leading\t\n\r\ntrailing  "):
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_train_respects_requested_vocab_size() -> None:
    corpus = ["alpha beta gamma delta epsilon zeta eta theta iota kappa " * 5]
    tokenizer = train(corpus, vocab_size=265)
    assert tokenizer.vocab_size == 265
    encoded = tokenizer.encode("alpha beta gamma delta")
    assert all(0 <= token_id < 265 for token_id in encoded)


def test_train_stops_gracefully_when_no_pairs_left() -> None:
    tokenizer = train(["a"], vocab_size=300)
    assert tokenizer.vocab_size == 256
    assert tokenizer.decode(tokenizer.encode("a")) == "a"


def test_decode_rejects_id_above_trained_vocab_size() -> None:
    tokenizer = train(["abababab " * 10], vocab_size=260)
    with pytest.raises(ValueError):
        tokenizer.decode([260])


def test_save_and_load_preserves_encode(tmp_path: Path) -> None:
    tokenizer = train(["abababab cdcdcdcd " * 10], vocab_size=264)
    path = tmp_path / "nested" / "tokenizer.json"
    tokenizer.save(path)

    loaded = Tokenizer.load(path)
    sample = "abababab cdcdcdcd"
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode(sample) == tokenizer.encode(sample)


def test_save_and_load_preserves_decode(tmp_path: Path) -> None:
    tokenizer = train(["abababab cdcdcdcd " * 10], vocab_size=264)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    ids = tokenizer.encode("abababab cdcdcdcd")
    loaded = Tokenizer.load(path)
    assert loaded.decode(ids) == tokenizer.decode(ids)


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    corpus = [
        "Hello, world! नमस्ते 🌍🚀 café\n" * 5,
        "  leading\t\n\r\ntrailing  " * 5,
    ]
    tokenizer = train(corpus, vocab_size=275)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    loaded = Tokenizer.load(path)
    for text in ("Hello, world! नमस्ते 🌍🚀 café\n", "  leading\t\n\r\ntrailing  ", ""):
        assert loaded.decode(loaded.encode(text)) == text


def test_save_and_load_zero_merges(tmp_path: Path) -> None:
    tokenizer = train(["abc"], vocab_size=256)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)

    loaded = Tokenizer.load(path)
    assert loaded.vocab_size == 256
    assert loaded.encode("abc") == [97, 98, 99]
    assert loaded.decode([97, 98, 99]) == "abc"


@pytest.mark.parametrize(
    "payload",
    [
        "{not valid json",
        json.dumps([1, 2, 3]),
        json.dumps({"base_vocab_size": 256}),
        json.dumps({"base_vocab_size": 255, "merges": []}),
        json.dumps({"base_vocab_size": True, "merges": []}),
        json.dumps({"base_vocab_size": 256, "merges": "not-a-list"}),
        json.dumps({"base_vocab_size": 256, "merges": [[97, 98]]}),
        json.dumps({"base_vocab_size": 256, "merges": [[True, 98, 256]]}),
        json.dumps({"base_vocab_size": 256, "merges": [[97, 98, 257]]}),
    ],
)
def test_load_rejects_corrupted_or_invalid_files(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "bad_tokenizer.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        Tokenizer.load(path)


def test_load_rejects_merge_referencing_undefined_token(tmp_path: Path) -> None:
    path = tmp_path / "undefined_ref.json"
    path.write_text(
        json.dumps({"base_vocab_size": 256, "merges": [[97, 256, 256]]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        Tokenizer.load(path)


def test_decode_errors_parameter_preserves_strict_default() -> None:
    """decode defaults to strict UTF-8 and supports errors='replace' for invalid bytes."""
    tokenizer = Tokenizer()
    invalid_utf8_ids = [0x61, 0xFF]  # 'a' followed by invalid UTF-8 byte
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode(invalid_utf8_ids)
    assert tokenizer.decode(invalid_utf8_ids, errors="replace") == "a\ufffd"
