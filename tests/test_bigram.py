"""Unit tests for the count-based smoothed Bigram baseline (T-03)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.eval.bigram import BigramMetrics, BigramModel, main as bigram_main


def test_bigram_counts_and_smoothed_probabilities_match_hand_calculation() -> None:
    """Verify transition counts and add-alpha probabilities on a hand-computed corpus."""
    model = BigramModel(vocab_size=3, alpha=1.0)
    model.fit([0, 1, 0, 2])

    expected_counts = np.array(
        [
            [0, 1, 1],
            [1, 0, 0],
            [0, 0, 0],
        ],
        dtype=np.int64,
    )
    assert np.array_equal(model.counts, expected_counts)

    probs = model.probabilities()
    expected_probs = np.array(
        [
            [0.2, 0.4, 0.4],
            [0.5, 0.25, 0.25],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(probs, expected_probs)
    assert np.allclose(probs.sum(axis=1), np.ones(3))
    assert np.all(probs > 0.0)


def test_bigram_evaluate_cross_entropy_and_perplexity_with_unseen_bigram() -> None:
    """Verify cross-entropy loss and exp(loss) perplexity including unseen val bigrams."""
    model = BigramModel(vocab_size=3, alpha=1.0)
    model.fit([0, 1, 0, 2])

    # val transitions: (0->1) has p=0.4, (1->2) is unseen and has p=0.25
    # loss = -0.5 * (ln(0.4) + ln(0.25)), perplexity = (0.4 * 0.25)^(-0.5) = sqrt(10)
    metrics = model.evaluate([0, 1, 2])

    expected_loss = -0.5 * (math.log(0.4) + math.log(0.25))
    expected_ppl = math.sqrt(10.0)

    assert isinstance(metrics, BigramMetrics)
    assert metrics.num_transitions == 2
    assert math.isfinite(metrics.val_loss)
    assert math.isfinite(metrics.perplexity)
    assert math.isclose(metrics.val_loss, expected_loss, rel_tol=1e-9)
    assert math.isclose(metrics.perplexity, expected_ppl, rel_tol=1e-9)


def test_bigram_all_unseen_validation_produces_finite_metrics() -> None:
    """Validation containing only unseen transitions must not produce NaN or Inf."""
    model = BigramModel(vocab_size=4, alpha=0.5)
    model.fit([0, 0, 0])

    metrics = model.evaluate([1, 2, 3, 1])

    assert math.isfinite(metrics.val_loss)
    assert math.isfinite(metrics.perplexity)
    assert metrics.val_loss > 0.0
    assert metrics.perplexity > 1.0


def test_bigram_rejects_invalid_params_and_unfitted_eval() -> None:
    """Verify input validation on alpha, vocab_size, and unfitted evaluation."""
    with pytest.raises(ValueError):
        BigramModel(vocab_size=3, alpha=0.0)
    with pytest.raises(ValueError):
        BigramModel(vocab_size=0, alpha=1.0)

    model = BigramModel(vocab_size=3, alpha=1.0)
    with pytest.raises(RuntimeError):
        model.evaluate([0, 1])


def test_cli_writes_valid_report_matching_direct_evaluation(tmp_path: Path) -> None:
    """CLI loads stats.json + uint16 splits, writes JSON report, and matches BigramModel."""
    data_dir = tmp_path / "tiny_corpus"
    data_dir.mkdir()
    train_tokens = np.array([0, 1, 2, 1, 0, 3, 4, 0], dtype="<u2")
    val_tokens = np.array([0, 1, 3, 4, 2], dtype="<u2")
    train_tokens.tofile(data_dir / "train.bin")
    val_tokens.tofile(data_dir / "val.bin")
    (data_dir / "stats.json").write_text(json.dumps({"vocab_size": 5}), encoding="utf-8")

    report_path = tmp_path / "reports" / "bigram_baseline.json"
    bigram_main(
        [
            "--data-dir",
            str(data_dir),
            "--output",
            str(report_path),
            "--alpha",
            "0.5",
        ]
    )

    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))

    for key in (
        "model",
        "dataset",
        "vocab_size",
        "alpha",
        "train_tokens",
        "val_tokens",
        "num_transitions",
        "val_loss",
        "perplexity",
        "loss_unit",
    ):
        assert key in report

    assert report["model"] == "bigram"
    assert report["dataset"] == "tiny_corpus"
    assert report["vocab_size"] == 5
    assert report["alpha"] == 0.5
    assert report["train_tokens"] == len(train_tokens)
    assert report["val_tokens"] == len(val_tokens)
    assert math.isfinite(report["val_loss"])
    assert math.isfinite(report["perplexity"])
    assert report["perplexity"] > 0.0
    assert math.isclose(report["perplexity"], math.exp(report["val_loss"]), rel_tol=1e-9)

    direct = BigramModel(vocab_size=5, alpha=0.5).fit(train_tokens).evaluate(val_tokens)
    assert math.isclose(report["val_loss"], direct.val_loss, rel_tol=1e-12)
    assert math.isclose(report["perplexity"], direct.perplexity, rel_tol=1e-12)
    assert report["num_transitions"] == direct.num_transitions
    assert report["loss_unit"] == "nats"
    assert "timestamp_utc" in report
    assert "data_dir" in report


def test_cli_raises_when_required_artifacts_missing(tmp_path: Path) -> None:
    """CLI raises FileNotFoundError when dataset splits or metadata are absent."""
    missing_dir = tmp_path / "missing_corpus"
    missing_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        bigram_main(
            [
                "--data-dir",
                str(missing_dir),
                "--output",
                str(tmp_path / "out.json"),
            ]
        )
