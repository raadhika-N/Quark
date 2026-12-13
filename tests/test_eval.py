"""Unit and integration tests for perplexity evaluation and text sampling (T-07)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.eval.perplexity import (
    PerplexityMetrics,
    evaluate_perplexity,
    run_perplexity_eval,
)
from src.eval.sample import run_sampling, sample_tokens
from src.model.gpt import GPT
from src.tokenizer.bpe import Tokenizer
from src.train.checkpoint import capture_rng_state, save_checkpoint


def _save_test_checkpoint(
    path: Path, model: GPT, config: dict[str, object], step: int = 1
) -> None:
    save_checkpoint(
        path,
        {
            "step": step,
            "config": config,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": {},
            "scaler_state_dict": None,
            "rng_state": capture_rng_state(),
        },
    )


def _make_tiny_gpt(vocab_size: int = 16, context_length: int = 4) -> GPT:
    config = {
        "model": {
            "vocab_size": vocab_size,
            "n_layers": 1,
            "n_heads": 2,
            "d_model": 8,
            "context_length": context_length,
            "dropout": 0.1,
            "tie_weights": True,
        }
    }
    torch.manual_seed(0)
    return GPT(config)


def test_evaluate_perplexity_scores_every_target_once_and_matches_hand_math() -> None:
    """Sequential non-overlapping scan scores all N-1 targets (including short tail)."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    model.train()

    # N = 11 tokens -> N - 1 = 10 targets split into non-overlapping chunks:
    # [0..3 -> 1..4] (4), [4..7 -> 5..8] (4), [8..9 -> 9..10] (2)
    val_tokens = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=torch.long)

    # Independent reference computation in eval mode
    model.eval()
    with torch.no_grad():
        total_nll = 0.0
        for start in (0, 4, 8):
            end = min(start + 4, len(val_tokens) - 1)
            x = val_tokens[start:end].unsqueeze(0)
            y = val_tokens[start + 1 : end + 1].unsqueeze(0)
            logits, _ = model(x)
            total_nll += float(
                F.cross_entropy(logits.view(-1, 16), y.view(-1), reduction="sum").item()
            )
    expected_loss = total_nll / 10
    expected_ppl = math.exp(expected_loss)

    model.train()
    metrics = evaluate_perplexity(model, val_tokens, batch_size=2, device="cpu")

    assert isinstance(metrics, PerplexityMetrics)
    assert metrics.num_tokens == 10
    assert metrics.num_batches == 2  # 1 batch of 2 full chunks + 1 tail batch
    assert metrics.loss_unit == "nats"
    assert math.isclose(metrics.val_loss, expected_loss, rel_tol=1e-6)
    assert math.isclose(metrics.perplexity, expected_ppl, rel_tol=1e-6)
    assert model.training is True  # prior mode restored


def test_evaluate_perplexity_rejects_invalid_inputs() -> None:
    """Reject too-short tokens, non-1D arrays, and non-positive batch_size."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, torch.tensor([1]), batch_size=1)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, torch.tensor([[1, 2], [3, 4]]), batch_size=1)
    with pytest.raises(ValueError):
        evaluate_perplexity(model, torch.tensor([1, 2, 3]), batch_size=0)


def test_run_perplexity_eval_loads_checkpoint_and_writes_json_report(tmp_path: Path) -> None:
    """run_perplexity_eval loads a saved checkpoint, scores val.bin, and saves JSON."""
    config = {
        "seed": 42,
        "model": {
            "vocab_size": 16,
            "n_layers": 1,
            "n_heads": 2,
            "d_model": 8,
            "context_length": 4,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {"batch_size": 2},
    }
    torch.manual_seed(7)
    model = GPT(config)
    ckpt_path = tmp_path / "latest.pt"
    _save_test_checkpoint(ckpt_path, model, config, step=12)

    data_dir = tmp_path / "tinydata"
    data_dir.mkdir()
    val_tokens = np.array([0, 3, 5, 7, 9, 11, 13, 15, 2, 4, 6], dtype="<u2")
    val_tokens.tofile(data_dir / "val.bin")

    output_path = tmp_path / "reports" / "gpt_perplexity.json"
    report = run_perplexity_eval(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        output_path=output_path,
        batch_size=2,
        device="cpu",
    )

    assert output_path.exists()
    on_disk = json.loads(output_path.read_text(encoding="utf-8"))
    assert on_disk == report
    assert report["model"] == "gpt"
    assert report["checkpoint_step"] == 12
    assert report["dataset"] == "tinydata"
    assert report["num_tokens"] == len(val_tokens) - 1
    assert report["loss_unit"] == "nats"
    assert report["eval_mode"] == "sequential_non_overlapping"
    assert math.isfinite(report["val_loss"])
    assert math.isfinite(report["perplexity"])
    assert math.isclose(report["perplexity"], math.exp(report["val_loss"]), rel_tol=1e-9)
    assert "timestamp_utc" in report
    assert "git_commit" in report


def test_evaluate_perplexity_device_inference_and_mismatch_error() -> None:
    """device=None infers model device; mismatched explicit device raises ValueError."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    tokens = torch.tensor([0, 1, 2, 3, 4], dtype=torch.long)

    inferred = evaluate_perplexity(model, tokens, batch_size=2)
    explicit = evaluate_perplexity(model, tokens, batch_size=2, device="cpu")
    assert math.isclose(inferred.val_loss, explicit.val_loss, rel_tol=1e-9)

    with pytest.raises(ValueError, match="device"):
        evaluate_perplexity(model, tokens, batch_size=2, device="meta")


@pytest.mark.parametrize(
    ("requested", "model_device", "should_match"),
    [
        ("cuda", torch.device("cuda:0"), True),
        ("cuda:0", torch.device("cuda:0"), True),
        ("cuda:1", torch.device("cuda:0"), False),
        ("cuda", torch.device("cuda:1"), False),
        ("cpu", torch.device("cpu"), True),
    ],
)
def test_normalize_and_validate_device_handles_cuda_aliases(
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    model_device: torch.device,
    should_match: bool,
) -> None:
    """Unindexed 'cuda' matches current CUDA device (0), while 'cuda:1' never matches 'cuda:0'."""
    from src.eval import perplexity as ppl_mod

    monkeypatch.setattr(ppl_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ppl_mod.torch.cuda, "current_device", lambda: 0)

    if should_match:
        resolved = ppl_mod._resolve_eval_device(requested, model_device)
        assert resolved == model_device
    else:
        with pytest.raises(ValueError, match="device"):
            ppl_mod._resolve_eval_device(requested, model_device)


def test_run_perplexity_eval_cuda_passes_none_or_matches_indexed_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_perplexity_eval(device='cuda') must not crash when model lands on cuda:0."""
    from src.eval import perplexity as ppl_mod

    config = {
        "seed": 42,
        "model": {
            "vocab_size": 16,
            "n_layers": 1,
            "n_heads": 2,
            "d_model": 8,
            "context_length": 4,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {"batch_size": 2},
    }
    model = GPT(config)
    ckpt_path = tmp_path / "latest.pt"
    _save_test_checkpoint(ckpt_path, model, config, step=1)
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    np.array([0, 1, 2, 3, 4], dtype="<u2").tofile(data_dir / "val.bin")

    seen_eval_devices: list[object] = []

    def _fake_eval(model: GPT, val_tokens: object, context_length: int | None = None, batch_size: int = 8, device: object = None) -> PerplexityMetrics:
        seen_eval_devices.append(device)
        return PerplexityMetrics(val_loss=1.0, perplexity=math.e, num_tokens=4, num_batches=1)

    monkeypatch.setattr(
        ppl_mod,
        "load_model_from_checkpoint",
        lambda path, device="cpu": (model, {"step": 1, "config": config}),
    )
    monkeypatch.setattr(ppl_mod, "evaluate_perplexity", _fake_eval)

    report = run_perplexity_eval(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        output_path=tmp_path / "out.json",
        batch_size=2,
        device="cuda",
    )
    assert math.isfinite(report["val_loss"])
    assert seen_eval_devices == [None]


def test_evaluate_perplexity_rejects_out_of_range_token_ids() -> None:
    """Validation tokens outside [0, vocab_size) raise ValueError before forward pass."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    with pytest.raises(ValueError, match="vocab_size"):
        evaluate_perplexity(model, torch.tensor([0, 1, 16, 2]), batch_size=2)
    with pytest.raises(ValueError, match="vocab_size"):
        evaluate_perplexity(model, torch.tensor([0, -1, 2, 3]), batch_size=2)


def test_run_perplexity_eval_supports_flat_checkpoint_config(tmp_path: Path) -> None:
    """run_perplexity_eval succeeds when checkpoint config uses a flat model dict."""
    flat_config = {
        "vocab_size": 16,
        "n_layers": 1,
        "n_heads": 2,
        "d_model": 8,
        "context_length": 4,
        "dropout": 0.0,
        "tie_weights": True,
    }
    torch.manual_seed(3)
    model = GPT(flat_config)
    ckpt_path = tmp_path / "flat.pt"
    _save_test_checkpoint(ckpt_path, model, flat_config, step=4)

    data_dir = tmp_path / "flatdata"
    data_dir.mkdir()
    np.array([0, 1, 2, 3, 4, 5], dtype="<u2").tofile(data_dir / "val.bin")

    report = run_perplexity_eval(
        checkpoint_path=ckpt_path,
        data_dir=data_dir,
        output_path=tmp_path / "flat_report.json",
        batch_size=2,
        device="cpu",
    )
    assert report["vocab_size"] == 16
    assert report["checkpoint_step"] == 4
    assert math.isfinite(report["val_loss"])


def test_sample_tokens_greedy_top_k_cropping_and_seed_reproducibility() -> None:
    """Verify greedy decoding, top_k=1 parity, context cropping, and seeded sampling."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    model.train()

    prompt = [1, 2, 3]
    greedy = sample_tokens(model, prompt, max_new_tokens=5, temperature=0.0)
    assert model.training is True  # prior mode restored
    assert len(greedy) == len(prompt) + 5  # cropped past context_length=4 without crashing
    assert greedy[: len(prompt)] == prompt

    # top_k=1 must match greedy even at high temperature
    top_k_one = sample_tokens(model, prompt, max_new_tokens=5, temperature=2.5, top_k=1)
    assert top_k_one == greedy

    # Fixed generator seed produces identical stochastic samples
    gen_a = torch.Generator().manual_seed(123)
    gen_b = torch.Generator().manual_seed(123)
    s1 = sample_tokens(model, prompt, max_new_tokens=6, temperature=1.0, top_k=4, generator=gen_a)
    s2 = sample_tokens(model, prompt, max_new_tokens=6, temperature=1.0, top_k=4, generator=gen_b)
    assert s1 == s2
    assert len(s1) == len(prompt) + 6


def test_sample_tokens_rejects_invalid_inputs() -> None:
    """Reject empty prompt, negative max_new_tokens, negative temperature, and top_k < 1."""
    model = _make_tiny_gpt(vocab_size=16, context_length=4)
    with pytest.raises(ValueError):
        sample_tokens(model, [], max_new_tokens=2)
    with pytest.raises(ValueError):
        sample_tokens(model, [1], max_new_tokens=-1)
    with pytest.raises(ValueError):
        sample_tokens(model, [1], max_new_tokens=2, temperature=-0.1)
    with pytest.raises(ValueError):
        sample_tokens(model, [1], max_new_tokens=2, temperature=1.0, top_k=0)
    with pytest.raises(ValueError, match="vocab_size"):
        sample_tokens(model, [16], max_new_tokens=1)
    with pytest.raises(ValueError, match="vocab_size"):
        sample_tokens(model, [-1], max_new_tokens=1)


def test_run_sampling_validates_decoding_args_before_file_io(tmp_path: Path) -> None:
    """Invalid decoding args fail with ValueError before touching nonexistent files."""
    missing_ckpt = tmp_path / "does_not_exist.pt"
    missing_tok = tmp_path / "does_not_exist.json"

    with pytest.raises(ValueError, match="max_new_tokens"):
        run_sampling(missing_ckpt, missing_tok, ["A"], max_new_tokens=-1)
    with pytest.raises(ValueError, match="temperature"):
        run_sampling(missing_ckpt, missing_tok, ["A"], temperature=-0.5)
    with pytest.raises(ValueError, match="top_k"):
        run_sampling(missing_ckpt, missing_tok, ["A"], top_k=0)


def test_sample_tokens_top_k_one_matches_greedy_when_logits_are_tied() -> None:
    """With tied max logits, top_k=1 must keep only 1 token and match greedy argmax."""
    model = _make_tiny_gpt(vocab_size=8, context_length=4)
    # Zero out all weights so every logit ties identically at 0.0
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    greedy = sample_tokens(model, [0], max_new_tokens=4, temperature=0.0)
    for seed in range(5):
        gen = torch.Generator().manual_seed(seed)
        sampled = sample_tokens(
            model, [0], max_new_tokens=4, temperature=1.0, top_k=1, generator=gen
        )
        assert sampled == greedy


def test_run_sampling_passes_full_torch_device_to_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_sampling must preserve the full torch.device (including index) for torch.Generator."""
    from src.eval import sample as sample_mod

    tok = Tokenizer()
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    config = {
        "seed": 42,
        "model": {
            "vocab_size": tok.vocab_size,
            "n_layers": 1,
            "n_heads": 2,
            "d_model": 8,
            "context_length": 4,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {"batch_size": 1},
    }
    model = GPT(config)
    ckpt_path = tmp_path / "latest.pt"
    _save_test_checkpoint(ckpt_path, model, config, step=1)

    captured_devices: list[object] = []
    real_generator = torch.Generator

    def _spy_generator(device: object = "cpu") -> torch.Generator:
        captured_devices.append(device)
        return real_generator(device="cpu")

    monkeypatch.setattr(sample_mod.torch, "Generator", _spy_generator)
    # Use indexed device sentinel via load_model_from_checkpoint stub so test runs on CPU
    monkeypatch.setattr(
        sample_mod,
        "load_model_from_checkpoint",
        lambda path, device="cpu": (model, {"step": 1, "config": config}),
    )

    run_sampling(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        prompts=["A"],
        max_new_tokens=2,
        temperature=1.0,
        top_k=4,
        seed=42,
        device="cuda:1",
    )

    assert captured_devices == [torch.device("cuda:1")]


def test_run_sampling_end_to_end_cpu_config_writes_json_report(tmp_path: Path) -> None:
    """run_sampling loads a self-contained checkpoint + tokenizer and writes a JSON report."""
    tokenizer = Tokenizer()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    config = {
        "seed": 42,
        "model": {
            "vocab_size": tokenizer.vocab_size,
            "n_layers": 2,
            "n_heads": 2,
            "d_model": 16,
            "context_length": 32,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {"batch_size": 2},
    }
    torch.manual_seed(42)
    model = GPT(config)
    ckpt_path = tmp_path / "latest.pt"
    _save_test_checkpoint(ckpt_path, model, config, step=5)

    output_path = tmp_path / "reports" / "samples.json"
    result = run_sampling(
        checkpoint_path=ckpt_path,
        tokenizer_path=tokenizer_path,
        prompts=["ROMEO:"],
        max_new_tokens=20,
        temperature=0.8,
        top_k=40,
        seed=42,
        device="cpu",
        output_path=output_path,
    )

    assert output_path.exists()
    on_disk = json.loads(output_path.read_text(encoding="utf-8"))
    assert on_disk == result
    assert result["checkpoint_step"] == 5
    assert result["temperature"] == 0.8
    assert result["top_k"] == 40
    assert result["max_new_tokens"] == 20
    assert result["seed"] == 42
    assert len(result["samples"]) == 1
    sample = result["samples"][0]
    assert sample["prompt"] == "ROMEO:"
    assert isinstance(sample["text"], str) and len(sample["text"]) > len("ROMEO:")
    assert isinstance(sample["generated_text"], str) and len(sample["generated_text"]) > 0
    assert sample["num_generated_tokens"] == 20


def test_run_sampling_rejects_mismatched_tokenizer_vocab_size(tmp_path: Path) -> None:
    """run_sampling raises ValueError when tokenizer and checkpoint vocab sizes differ."""
    tokenizer = Tokenizer()  # vocab_size == 256
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    config = {
        "seed": 42,
        "model": {
            "vocab_size": 64,
            "n_layers": 1,
            "n_heads": 2,
            "d_model": 8,
            "context_length": 4,
            "dropout": 0.0,
            "tie_weights": True,
        },
        "training": {"batch_size": 1},
    }
    model = GPT(config)
    ckpt_path = tmp_path / "mismatch.pt"
    _save_test_checkpoint(ckpt_path, model, config, step=1)

    with pytest.raises(ValueError, match="vocab_size"):
        run_sampling(
            checkpoint_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            prompts=["A"],
            max_new_tokens=2,
            temperature=0.8,
            top_k=4,
            seed=42,
            device="cpu",
        )
