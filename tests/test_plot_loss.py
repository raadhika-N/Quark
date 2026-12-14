"""Unit and integration tests for loss curve plotting (T-08)."""

import csv
import json
from pathlib import Path

import pytest

from src.eval.plot_loss import load_loss_log, main, plot_loss_curve

CSV_HEADER = [
    "step",
    "split",
    "train_loss",
    "val_loss",
    "learning_rate",
    "tokens_per_sec",
    "grad_norm",
    "elapsed_sec",
]


def _write_rows(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def test_load_loss_log_handles_resumed_segments_and_repeated_headers(tmp_path: Path) -> None:
    """Multiple resumed segments, repeated headers, and torn rows merge cleanly in step order."""
    log_path = tmp_path / "train_log.csv"
    _write_rows(
        log_path,
        [
            CSV_HEADER,
            ["0", "train", "6.5", "", "0.0001", "1000", "1.0", "0.1"],
            ["0", "val", "", "6.4", "0.0001", "", "", "0.2"],
            ["1", "train", "6.1", "", "0.0002", "1000", "0.9", "0.3"],
            ["2", "train", "5.9", "", "0.0003", "1000", "0.8", "0.4"],
            ["bad_step", "train", "5.0", "", "0.0003", "1000", "0.8", "0.5"],
            CSV_HEADER,
            ["2", "train", "5.8", "", "0.0003", "1050", "0.7", "0.1"],
            ["3", "train", "5.5", "", "0.0003", "1050", "0.7", "0.2"],
            ["4", "train", "5.2", "", "0.0003", "1050", "0.7", "0.3"],
            ["4", "val", "", "5.3", "0.0003", "", "", "0.4"],
        ],
    )

    series = load_loss_log(log_path)

    assert series.train_steps == [0, 1, 2, 3, 4]
    assert series.train_losses == pytest.approx([6.5, 6.1, 5.8, 5.5, 5.2])
    assert series.val_steps == [0, 4]
    assert series.val_losses == pytest.approx([6.4, 5.3])
    assert series.resume_steps == [2]


def test_plot_loss_curve_writes_png_with_multiple_logs_and_bigram_line(tmp_path: Path) -> None:
    """Plotting multiple resumed log files produces a valid PNG and detects resume step."""
    part1 = tmp_path / "run1.csv"
    part2 = tmp_path / "run2.csv"
    _write_rows(
        part1,
        [
            CSV_HEADER,
            ["0", "train", "6.2", "", "0.0001", "1000", "1.0", "0.1"],
            ["0", "val", "", "6.1", "0.0001", "", "", "0.2"],
            ["1", "train", "5.9", "", "0.0002", "1000", "0.9", "0.3"],
        ],
    )
    _write_rows(
        part2,
        [
            CSV_HEADER,
            ["2", "train", "5.4", "", "0.0003", "1100", "0.8", "0.1"],
            ["2", "val", "", "5.5", "0.0003", "", "", "0.2"],
            ["3", "train", "5.1", "", "0.0003", "1100", "0.7", "0.3"],
        ],
    )

    out_png = tmp_path / "reports" / "loss_curve.png"
    series = plot_loss_curve(
        [part1, part2],
        output_path=out_png,
        bigram_val_loss=5.8,
        title="TinyStories GPT Pretraining",
    )

    assert series.train_steps == [0, 1, 2, 3]
    assert series.resume_steps == [2]
    assert out_png.exists()
    data = out_png.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(data) > 1000


def test_plot_loss_cli_reads_bigram_json_and_writes_plot(tmp_path: Path) -> None:
    """CLI entrypoint loads CSV + optional bigram JSON and writes the PNG report."""
    log_path = tmp_path / "train_log.csv"
    bigram_json = tmp_path / "bigram.json"
    out_png = tmp_path / "loss.png"
    _write_rows(
        log_path,
        [
            CSV_HEADER,
            ["0", "train", "6.0", "", "0.0001", "900", "1.0", "0.1"],
            ["0", "val", "", "6.1", "0.0001", "", "", "0.2"],
            ["1", "train", "5.7", "", "0.0002", "900", "0.9", "0.3"],
        ],
    )
    bigram_json.write_text(json.dumps({"val_loss": 5.95}), encoding="utf-8")

    main(
        [
            "--log-path",
            str(log_path),
            "--output",
            str(out_png),
            "--bigram-json",
            str(bigram_json),
        ]
    )

    assert out_png.exists()
    assert out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_load_loss_log_raises_on_missing_or_empty_log(tmp_path: Path) -> None:
    """Missing files or logs with no valid rows raise clear errors."""
    with pytest.raises(FileNotFoundError):
        load_loss_log(tmp_path / "missing.csv")

    empty_csv = tmp_path / "empty.csv"
    _write_rows(empty_csv, [CSV_HEADER])
    with pytest.raises(ValueError, match="No valid train or val loss"):
        load_loss_log(empty_csv)


def test_plot_loss_reads_explicit_resume_sidecar_and_cli_flag(tmp_path: Path) -> None:
    """Truncated single-file logs detect resume steps via sidecar JSON or --resume-step CLI."""
    log_path = tmp_path / "train_log.csv"
    _write_rows(
        log_path,
        [
            CSV_HEADER,
            ["0", "train", "6.2", "", "0.0001", "1000", "1.0", "0.1"],
            ["1", "train", "5.9", "", "0.0002", "1000", "0.9", "0.2"],
            ["2", "train", "5.6", "", "0.0003", "1050", "0.8", "0.1"],
            ["3", "train", "5.3", "", "0.0003", "1050", "0.7", "0.2"],
        ],
    )
    (tmp_path / "train_log.csv.resumes.json").write_text(
        json.dumps({"resume_steps": [2]}), encoding="utf-8"
    )

    series = load_loss_log(log_path)
    assert series.resume_steps == [2]

    out_png = tmp_path / "out.png"
    main(["--log-path", str(log_path), "--output", str(out_png), "--resume-step", "3"])
    assert out_png.exists()
