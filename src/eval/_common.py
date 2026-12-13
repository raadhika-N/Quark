"""Shared evaluation utilities for Quark eval scripts."""

from pathlib import Path
import subprocess

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def load_token_split(path: Path) -> np.ndarray:
    """Load a little-endian uint16 tokenized binary split."""
    if not path.exists():
        raise FileNotFoundError(f"Missing tokenized split file: {path}")
    return np.fromfile(path, dtype="<u2")


def get_git_commit() -> str | None:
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


def format_data_dir(data_dir: Path) -> str:
    """Format ``data_dir`` relative to ``REPO_ROOT`` when inside the repository."""
    resolved_dir = data_dir.resolve()
    try:
        return resolved_dir.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(data_dir)
