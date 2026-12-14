"""Plot training and validation loss curves from Quark CSV logs (T-08)."""

import argparse
from collections.abc import Sequence
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

from src.eval._common import REPO_ROOT
from src.train.checkpoint import load_resume_steps


@dataclass(frozen=True)
class LossSeries:
    """Parsed training/validation loss points and detected resume boundaries."""

    train_steps: list[int]
    train_losses: list[float]
    val_steps: list[int]
    val_losses: list[float]
    resume_steps: list[int]


def _normalize_log_paths(log_paths: Path | str | Sequence[Path | str]) -> list[Path]:
    if isinstance(log_paths, (Path, str)):
        return [Path(log_paths)]
    paths = [Path(p) for p in log_paths]
    if not paths:
        raise ValueError("At least one log path must be provided")
    return paths


def load_loss_log(log_paths: Path | str | Sequence[Path | str]) -> LossSeries:
    """Load one or more training CSV logs, merging resumed segments by step."""
    paths = _normalize_log_paths(log_paths)
    train_by_step: dict[int, float] = {}
    val_by_step: dict[int, float] = {}
    resume_steps: list[int] = []
    seen_resume: set[int] = set()

    last_step: int | None = None
    for file_idx, path in enumerate(paths):
        if not path.exists():
            raise FileNotFoundError(f"Training log not found: {path}")

        for step_int in load_resume_steps(path):
            if step_int not in seen_resume:
                resume_steps.append(step_int)
                seen_resume.add(step_int)

        file_started = False
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_step = row.get("step")
                if raw_step is None or raw_step == "step":
                    continue
                try:
                    step = int(raw_step)
                except (TypeError, ValueError):
                    continue

                split = (row.get("split") or "").strip().lower()
                if split == "train":
                    raw_loss = row.get("train_loss")
                elif split == "val":
                    raw_loss = row.get("val_loss")
                else:
                    continue

                if raw_loss is None or raw_loss == "":
                    continue
                try:
                    loss = float(raw_loss)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(loss):
                    continue

                is_new_file_resume = file_idx > 0 and not file_started
                is_step_rollback = last_step is not None and step <= last_step and (
                    split == "train" and step in train_by_step
                )
                if (is_new_file_resume or is_step_rollback) and step not in seen_resume:
                    resume_steps.append(step)
                    seen_resume.add(step)

                file_started = True
                last_step = step
                if split == "train":
                    train_by_step[step] = loss
                else:
                    val_by_step[step] = loss

    if not train_by_step and not val_by_step:
        raise ValueError("No valid train or val loss entries found in log(s)")

    sorted_train = sorted(train_by_step.items())
    sorted_val = sorted(val_by_step.items())
    return LossSeries(
        train_steps=[s for s, _ in sorted_train],
        train_losses=[v for _, v in sorted_train],
        val_steps=[s for s, _ in sorted_val],
        val_losses=[v for _, v in sorted_val],
        resume_steps=sorted(resume_steps),
    )


def plot_loss_curve(
    log_paths: Path | str | Sequence[Path | str],
    output_path: Path | str,
    title: str = "Training & Validation Loss",
    bigram_val_loss: float | None = None,
    resume_steps: Sequence[int] | None = None,
) -> LossSeries:
    """Plot train/val loss vs. step from CSV log(s) and save the figure to ``output_path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = load_loss_log(log_paths)
    if resume_steps:
        merged_resumes = sorted(set(series.resume_steps) | {int(s) for s in resume_steps})
        series = LossSeries(
            train_steps=series.train_steps,
            train_losses=series.train_losses,
            val_steps=series.val_steps,
            val_losses=series.val_losses,
            resume_steps=merged_resumes,
        )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    try:
        if series.train_steps:
            ax.plot(
                series.train_steps,
                series.train_losses,
                label="Train loss",
                linewidth=1.6,
                alpha=0.9,
            )
        if series.val_steps:
            ax.plot(
                series.val_steps,
                series.val_losses,
                label="Val loss",
                marker="o",
                markersize=4,
                linewidth=2.0,
            )
        if bigram_val_loss is not None:
            ax.axhline(
                bigram_val_loss,
                color="tab:gray",
                linestyle="--",
                linewidth=1.4,
                label=f"Bigram baseline ({bigram_val_loss:.3f})",
            )
        for idx, step in enumerate(series.resume_steps):
            ax.axvline(
                step,
                color="tab:red",
                linestyle=":",
                linewidth=1.2,
                alpha=0.75,
                label="Checkpoint resume" if idx == 0 else None,
            )

        ax.set_xlabel("Training step")
        ax.set_ylabel("Cross-entropy loss (nats)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path)
    finally:
        plt.close(fig)

    return series


def _load_bigram_val_loss(bigram_json_path: Path) -> float:
    payload = json.loads(bigram_json_path.read_text(encoding="utf-8"))
    if "val_loss" not in payload:
        raise ValueError(f"Missing 'val_loss' in {bigram_json_path}")
    return float(payload["val_loss"])


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for plotting training and validation loss curves."""
    parser = argparse.ArgumentParser(
        description="Plot training and validation loss curves from CSV log(s)."
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        nargs="+",
        default=[REPO_ROOT / "reports" / "train_log.csv"],
        help="One or more CSV training log files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "loss_curve.png",
        help="Output PNG path for the loss curve.",
    )
    parser.add_argument(
        "--bigram-json",
        type=Path,
        default=None,
        help="Optional bigram_baseline.json path to plot a reference line.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Training & Validation Loss",
        help="Plot title.",
    )
    parser.add_argument(
        "--resume-step",
        type=int,
        action="append",
        dest="resume_steps",
        default=None,
        help="Optional explicit resume step marker(s) to overlay on the plot.",
    )
    args = parser.parse_args(argv)

    bigram_val_loss = (
        _load_bigram_val_loss(args.bigram_json) if args.bigram_json is not None else None
    )
    series = plot_loss_curve(
        log_paths=args.log_path,
        output_path=args.output,
        title=args.title,
        bigram_val_loss=bigram_val_loss,
        resume_steps=args.resume_steps,
    )
    print(
        f"Saved loss curve to {args.output} "
        f"(train={len(series.train_steps)}, val={len(series.val_steps)}, "
        f"resumes={series.resume_steps})"
    )


if __name__ == "__main__":
    main()
