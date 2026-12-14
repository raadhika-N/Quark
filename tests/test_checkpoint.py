"""Unit tests for crash-safe checkpointing and RNG state management (T-06)."""

import os
import random
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.train.checkpoint import (
    REQUIRED_CHECKPOINT_KEYS,
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
    sync_to_dir,
    sync_to_hf_hub,
)


def _make_sample_checkpoint(step: int = 7) -> dict[str, Any]:
    """Build a valid PRD Section 10.2 checkpoint payload using a tiny linear layer."""
    model = torch.nn.Linear(4, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 4)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()
    return {
        "step": step,
        "config": {"seed": 42, "model": {"d_model": 4}, "training": {"batch_size": 2}},
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": None,
        "rng_state": capture_rng_state(),
    }


def test_capture_and_restore_rng_state_reproduces_exact_sequences() -> None:
    """Capturing and restoring RNG state reproduces exact next Python, NumPy, and Torch values."""
    random.seed(1234)
    np.random.seed(5678)
    torch.manual_seed(9012)

    state = capture_rng_state()

    assert set(state.keys()) == {"python", "numpy", "torch_cpu", "torch_cuda"}
    assert isinstance(state["torch_cpu"], torch.Tensor)
    if torch.cuda.is_available():
        assert isinstance(state["torch_cuda"], list)
        assert all(isinstance(t, torch.Tensor) for t in state["torch_cuda"])
    else:
        assert state["torch_cuda"] is None

    expected_py = [random.random() for _ in range(3)]
    expected_np = np.random.rand(5)
    expected_torch = torch.rand(5)

    # Advance all generators so restoring has to rewind real state.
    _ = [random.random() for _ in range(10)]
    _ = np.random.rand(10)
    _ = torch.rand(10)

    restore_rng_state(state)

    actual_py = [random.random() for _ in range(3)]
    actual_np = np.random.rand(5)
    actual_torch = torch.rand(5)

    assert actual_py == expected_py
    assert np.array_equal(actual_np, expected_np)
    assert torch.equal(actual_torch, expected_torch)


def test_restore_rng_state_rejects_missing_keys() -> None:
    """restore_rng_state raises ValueError naming missing keys."""
    state = capture_rng_state()
    del state["numpy"]

    with pytest.raises(ValueError, match="numpy"):
        restore_rng_state(state)


def test_save_and_load_checkpoint_round_trip(tmp_path: Path) -> None:
    """save_checkpoint and load_checkpoint preserve full PRD Section 10.2 payload identically."""
    ckpt_path = tmp_path / "nested" / "latest.pt"
    state = _make_sample_checkpoint(step=12)

    expected_py = random.random()
    expected_np = np.random.rand(3)
    expected_torch = torch.rand(3)
    restore_rng_state(state["rng_state"])

    save_checkpoint(ckpt_path, state)

    assert ckpt_path.exists()
    assert not ckpt_path.with_name(f"{ckpt_path.name}.tmp").exists()

    loaded = load_checkpoint(ckpt_path)
    assert set(REQUIRED_CHECKPOINT_KEYS).issubset(loaded.keys())
    assert loaded["step"] == 12
    assert loaded["config"] == state["config"]
    assert loaded["scaler_state_dict"] is None

    for key, value in state["model_state_dict"].items():
        assert torch.equal(loaded["model_state_dict"][key], value)

    assert loaded["optimizer_state_dict"]["param_groups"] == state["optimizer_state_dict"]["param_groups"]
    for idx, buf in state["optimizer_state_dict"]["state"].items():
        for buf_key, buf_val in buf.items():
            if isinstance(buf_val, torch.Tensor):
                assert torch.equal(loaded["optimizer_state_dict"]["state"][idx][buf_key], buf_val)
            else:
                assert loaded["optimizer_state_dict"]["state"][idx][buf_key] == buf_val

    restore_rng_state(loaded["rng_state"])
    assert random.random() == expected_py
    assert np.array_equal(np.random.rand(3), expected_np)
    assert torch.equal(torch.rand(3), expected_torch)


def test_save_checkpoint_rejects_missing_required_keys(tmp_path: Path) -> None:
    """save_checkpoint validates required keys before touching the filesystem."""
    ckpt_path = tmp_path / "latest.pt"
    state = _make_sample_checkpoint()
    del state["optimizer_state_dict"]

    with pytest.raises(ValueError, match="optimizer_state_dict"):
        save_checkpoint(ckpt_path, state)

    assert not ckpt_path.exists()
    assert not ckpt_path.with_name(f"{ckpt_path.name}.tmp").exists()


def test_load_checkpoint_handles_missing_and_invalid_files(tmp_path: Path) -> None:
    """load_checkpoint raises clear errors for missing, corrupt, non-dict, or incomplete files."""
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "does_not_exist.pt")

    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"not a valid torch checkpoint")
    with pytest.raises(ValueError, match="Failed to load checkpoint"):
        load_checkpoint(corrupt_path)

    non_dict_path = tmp_path / "list.pt"
    torch.save([1, 2, 3], non_dict_path)
    with pytest.raises(ValueError, match="dict"):
        load_checkpoint(non_dict_path)

    incomplete_path = tmp_path / "incomplete.pt"
    incomplete = _make_sample_checkpoint()
    del incomplete["model_state_dict"]
    torch.save(incomplete, incomplete_path)
    with pytest.raises(ValueError, match="model_state_dict"):
        load_checkpoint(incomplete_path)


def test_save_checkpoint_uses_atomic_temp_file_and_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_checkpoint writes to <path>.tmp first and finalizes via os.replace."""
    ckpt_path = tmp_path / "latest.pt"
    expected_tmp = tmp_path / "latest.pt.tmp"
    state = _make_sample_checkpoint(step=3)

    real_replace = os.replace
    recorded: list[tuple[Path, Path]] = []

    def spy_replace(src: Any, dst: Any) -> None:
        src_path, dst_path = Path(src), Path(dst)
        assert src_path.exists()
        recorded.append((src_path, dst_path))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    save_checkpoint(ckpt_path, state)

    assert recorded == [(expected_tmp, ckpt_path)]
    assert ckpt_path.exists()
    assert not expected_tmp.exists()


def test_save_checkpoint_failure_preserves_existing_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-write failure leaves the previous valid checkpoint intact and removes .tmp."""
    ckpt_path = tmp_path / "latest.pt"
    tmp_file = tmp_path / "latest.pt.tmp"
    original = _make_sample_checkpoint(step=5)
    save_checkpoint(ckpt_path, original)

    def failing_save(_obj: Any, f: Any) -> None:
        f.write(b"partial corrupt bytes")
        raise RuntimeError("simulated disk error")

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(RuntimeError, match="simulated disk error"):
        save_checkpoint(ckpt_path, _make_sample_checkpoint(step=6))

    assert not tmp_file.exists()
    reloaded = load_checkpoint(ckpt_path)
    assert reloaded["step"] == 5
    for key, value in original["model_state_dict"].items():
        assert torch.equal(reloaded["model_state_dict"][key], value)


def test_stale_partial_tmp_file_does_not_corrupt_load_or_subsequent_save(
    tmp_path: Path,
) -> None:
    """A leftover .tmp file (e.g. after SIGKILL) never affects load or a later save."""
    ckpt_path = tmp_path / "latest.pt"
    tmp_file = tmp_path / "latest.pt.tmp"
    original = _make_sample_checkpoint(step=4)
    save_checkpoint(ckpt_path, original)

    # Simulate an uncleaned partial write from a hard kill.
    tmp_file.write_bytes(b"\x00\x01corrupt-partial-tmp")

    reloaded = load_checkpoint(ckpt_path)
    assert reloaded["step"] == 4

    updated = _make_sample_checkpoint(step=5)
    save_checkpoint(ckpt_path, updated)
    assert not tmp_file.exists()
    assert load_checkpoint(ckpt_path)["step"] == 5


def test_replace_failure_preserves_existing_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure during os.replace keeps the previous checkpoint valid and removes .tmp."""
    ckpt_path = tmp_path / "latest.pt"
    tmp_file = tmp_path / "latest.pt.tmp"
    original = _make_sample_checkpoint(step=8)
    save_checkpoint(ckpt_path, original)

    def failing_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        save_checkpoint(ckpt_path, _make_sample_checkpoint(step=9))

    assert not tmp_file.exists()
    assert load_checkpoint(ckpt_path)["step"] == 8


def test_save_checkpoint_fsyncs_parent_directory_after_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """save_checkpoint fsyncs both the temp file and its parent directory for crash durability."""
    ckpt_path = tmp_path / "latest.pt"
    events: list[str] = []

    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def spy_replace(src: Any, dst: Any) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)

    save_checkpoint(ckpt_path, _make_sample_checkpoint(step=1))

    assert events == ["fsync", "replace", "fsync"]


def test_sync_to_dir_copies_atomically_and_leaves_no_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync_to_dir copies a finalized checkpoint into dest_dir via .tmp + os.replace."""
    src_path = tmp_path / "run" / "latest.pt"
    dest_dir = tmp_path / "drive_backup"
    expected_dest = dest_dir / "latest.pt"
    expected_tmp = dest_dir / "latest.pt.tmp"
    save_checkpoint(src_path, _make_sample_checkpoint(step=10))

    real_replace = os.replace
    recorded: list[tuple[Path, Path]] = []

    def spy_replace(src: Any, dst: Any) -> None:
        recorded.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    result = sync_to_dir(src_path, dest_dir)

    assert result == expected_dest
    assert recorded == [(expected_tmp, expected_dest)]
    assert expected_dest.read_bytes() == src_path.read_bytes()
    assert not expected_tmp.exists()


def test_sync_to_dir_missing_source_raises_file_not_found(tmp_path: Path) -> None:
    """sync_to_dir fails clearly if the source checkpoint does not exist."""
    with pytest.raises(FileNotFoundError):
        sync_to_dir(tmp_path / "missing.pt", tmp_path / "dest")


def test_sync_to_dir_failure_preserves_existing_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-copy failure leaves the existing destination file intact and removes .tmp."""
    import shutil

    src_v1 = tmp_path / "v1" / "latest.pt"
    src_v2 = tmp_path / "v2" / "latest.pt"
    dest_dir = tmp_path / "backup"
    dest_file = dest_dir / "latest.pt"
    tmp_file = dest_dir / "latest.pt.tmp"

    save_checkpoint(src_v1, _make_sample_checkpoint(step=1))
    save_checkpoint(src_v2, _make_sample_checkpoint(step=2))
    sync_to_dir(src_v1, dest_dir)
    original_bytes = dest_file.read_bytes()

    def failing_copy(_src: Any, dst: Any) -> None:
        dst.write(b"partial backup")
        raise RuntimeError("simulated copy failure")

    monkeypatch.setattr(shutil, "copyfileobj", failing_copy)

    with pytest.raises(RuntimeError, match="simulated copy failure"):
        sync_to_dir(src_v2, dest_dir)

    assert not tmp_file.exists()
    assert dest_file.read_bytes() == original_bytes


def test_sync_to_hf_hub_lazy_imports_and_uses_private_repo_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync_to_hf_hub lazily imports HfApi, ensures private=True, and uploads finalized path."""
    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(ckpt_path, _make_sample_checkpoint(step=7))

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            calls.append(("create_repo", kwargs))

        def upload_file(self, **kwargs: Any) -> None:
            calls.append(("upload_file", kwargs))

    fake_module = types.ModuleType("huggingface_hub")
    fake_module.HfApi = FakeHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    sync_to_hf_hub(ckpt_path, repo_id="radhika/quark-ckpt")

    assert calls == [
        (
            "create_repo",
            {"repo_id": "radhika/quark-ckpt", "private": True, "exist_ok": True},
        ),
        (
            "upload_file",
            {
                "path_or_fileobj": str(ckpt_path),
                "path_in_repo": "latest.pt",
                "repo_id": "radhika/quark-ckpt",
            },
        ),
    ]


def test_sync_to_hf_hub_validates_inputs(tmp_path: Path) -> None:
    """sync_to_hf_hub raises FileNotFoundError for missing files and ValueError for empty repo."""
    with pytest.raises(FileNotFoundError):
        sync_to_hf_hub(tmp_path / "missing.pt", repo_id="radhika/quark-ckpt")

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(ckpt_path, _make_sample_checkpoint(step=1))
    with pytest.raises(ValueError, match="repo_id"):
        sync_to_hf_hub(ckpt_path, repo_id="   ")


def test_sync_to_hf_hub_retries_transient_errors_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sync_to_hf_hub retries transient upload errors before succeeding."""
    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(ckpt_path, _make_sample_checkpoint(step=3))

    attempts = 0

    class FlakyHfApi:
        def create_repo(self, **kwargs: Any) -> None:
            return None

        def upload_file(self, **kwargs: Any) -> None:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError("transient network error")

    fake_module = types.ModuleType("huggingface_hub")
    fake_module.HfApi = FlakyHfApi  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_module)

    sync_to_hf_hub(ckpt_path, repo_id="radhika/quark-ckpt", max_attempts=3, retry_delay_sec=0.0)
    assert attempts == 3


@pytest.mark.parametrize("bad_step", [-1, True, False, 1.5, "3", None])
def test_checkpoint_rejects_invalid_step_values(tmp_path: Path, bad_step: Any) -> None:
    """save_checkpoint and load_checkpoint reject non-integer, boolean, or negative steps."""
    ckpt_path = tmp_path / "bad_step.pt"
    state = _make_sample_checkpoint(step=1)
    state["step"] = bad_step

    with pytest.raises(ValueError, match="step"):
        save_checkpoint(ckpt_path, state)
    assert not ckpt_path.exists()

    torch.save(state, ckpt_path)
    with pytest.raises(ValueError, match="step"):
        load_checkpoint(ckpt_path)


def test_save_and_load_checkpoint_round_trip_with_non_null_scaler_state(
    tmp_path: Path,
) -> None:
    """Non-null GradScaler state dicts survive save/load round-trip identically."""
    ckpt_path = tmp_path / "latest_fp16.pt"
    state = _make_sample_checkpoint(step=4)
    scaler_state = {
        "scale": 32768.0,
        "growth_factor": 2.0,
        "backoff_factor": 0.5,
        "growth_interval": 2000,
        "_growth_tracker": 123,
    }
    state["scaler_state_dict"] = scaler_state

    save_checkpoint(ckpt_path, state)
    loaded = load_checkpoint(ckpt_path)

    assert loaded["scaler_state_dict"] == scaler_state


def test_resumed_step_dataloader_yields_identical_batches_from_step_plus_one(
    tmp_path: Path,
) -> None:
    """Reloading a checkpoint at step S yields identical StepDataLoader batches from S+1."""
    from src.train.data import StepDataLoader

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rng.integers(0, 64, size=128, dtype="<u2").tofile(data_dir / "train.bin")
    rng.integers(0, 64, size=64, dtype="<u2").tofile(data_dir / "val.bin")

    ref_loader = StepDataLoader(data_dir, batch_size=4, context_length=16, seed=42)
    saved_step = 2
    expected = [ref_loader.get_batch("train", step=s) for s in range(saved_step + 1, saved_step + 4)]

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(ckpt_path, _make_sample_checkpoint(step=saved_step))
    loaded = load_checkpoint(ckpt_path)

    resumed_step = int(loaded["step"]) + 1
    resumed_loader = StepDataLoader(
        data_dir, batch_size=4, context_length=16, seed=int(loaded["config"]["seed"])
    )
    actual = [resumed_loader.get_batch("train", step=s) for s in range(resumed_step, resumed_step + 3)]

    for (exp_x, exp_y), (act_x, act_y) in zip(expected, actual, strict=True):
        assert torch.equal(act_x, exp_x)
        assert torch.equal(act_y, exp_y)
