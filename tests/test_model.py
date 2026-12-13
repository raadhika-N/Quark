"""Unit tests for the from-scratch GPT model (T-04)."""

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from src.model.attention import CausalSelfAttention
from src.model.block import TransformerBlock
from src.model.gpt import GPT

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_config(filename: str) -> dict[str, Any]:
    config_path = REPO_ROOT / "configs" / filename
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_cpu_config() -> dict[str, Any]:
    return _load_config("config_cpu.yaml")


def test_gpt_forward_returns_expected_logits_shape_and_none_loss() -> None:
    """GPT forward without targets returns (logits, None) with shape (B, T, vocab_size)."""
    cfg = _load_cpu_config()["model"]
    vocab_size = cfg["vocab_size"]
    batch_size = 2
    seq_len = 16

    model = GPT(cfg)
    idx = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)

    logits, loss = model(idx)

    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert loss is None


def test_gpt_forward_with_targets_returns_scalar_loss_and_supports_backward() -> None:
    """GPT forward with targets returns finite scalar cross-entropy loss and propagates grads."""
    cfg = _load_cpu_config()["model"]
    vocab_size = cfg["vocab_size"]
    batch_size = 2
    seq_len = 16

    model = GPT(cfg)
    model.train()
    idx = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)

    logits, loss = model(idx, targets)

    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"


def test_causal_self_attention_returns_expected_shape() -> None:
    """CausalSelfAttention preserves input shape (B, T, d_model)."""
    cfg = _load_cpu_config()["model"]
    batch_size = 2
    seq_len = 12
    d_model = cfg["d_model"]

    attn = CausalSelfAttention(cfg)
    x = torch.randn(batch_size, seq_len, d_model)

    out = attn(x)

    assert out.shape == (batch_size, seq_len, d_model)


def test_causal_self_attention_prevents_future_peeking() -> None:
    """Changing inputs after position t causes zero change in attention output at <= t."""
    cfg = _load_cpu_config()["model"]
    torch.manual_seed(0)
    attn = CausalSelfAttention(cfg)
    attn.eval()

    batch_size = 2
    seq_len = 10
    cutoff_t = 4
    x1 = torch.randn(batch_size, seq_len, cfg["d_model"])
    x2 = x1.clone()
    x2[:, cutoff_t + 1 :, :] = torch.randn(
        batch_size, seq_len - (cutoff_t + 1), cfg["d_model"]
    )

    with torch.no_grad():
        out1 = attn(x1)
        out2 = attn(x2)

    assert torch.allclose(out1[:, : cutoff_t + 1, :], out2[:, : cutoff_t + 1, :], atol=1e-6)
    assert not torch.allclose(out1[:, cutoff_t + 1 :, :], out2[:, cutoff_t + 1 :, :])


def test_gpt_logits_are_invariant_to_future_tokens() -> None:
    """Changing tokens after position t causes zero change in GPT logits at <= t."""
    cfg = _load_cpu_config()["model"]
    torch.manual_seed(0)
    model = GPT(cfg)
    model.eval()

    vocab_size = cfg["vocab_size"]
    batch_size = 2
    seq_len = 12
    cutoff_t = 5

    tokens1 = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    tokens2 = tokens1.clone()
    tokens2[:, cutoff_t + 1 :] = (tokens1[:, cutoff_t + 1 :] + 1) % vocab_size

    with torch.no_grad():
        logits1, _ = model(tokens1)
        logits2, _ = model(tokens2)

    assert torch.allclose(
        logits1[:, : cutoff_t + 1, :], logits2[:, : cutoff_t + 1, :], atol=1e-6
    )
    assert not torch.allclose(
        logits1[:, cutoff_t + 1 :, :], logits2[:, cutoff_t + 1 :, :]
    )


def test_transformer_block_returns_expected_shape() -> None:
    """TransformerBlock preserves input shape (B, T, d_model)."""
    cfg = _load_cpu_config()["model"]
    block = TransformerBlock(cfg)
    x = torch.randn(2, 10, cfg["d_model"])

    out = block(x)

    assert out.shape == (2, 10, cfg["d_model"])


def test_gpt_constructs_configured_number_of_transformer_blocks() -> None:
    """GPT builds n_layers TransformerBlock instances from config."""
    cfg = _load_cpu_config()["model"]
    model = GPT(cfg)

    assert hasattr(model, "blocks")
    assert len(model.blocks) == cfg["n_layers"]
    assert all(isinstance(block, TransformerBlock) for block in model.blocks)


def test_gpt_gradient_flow_reaches_all_parameters() -> None:
    """Backward pass propagates non-zero finite gradients to all parameters."""
    cfg = _load_cpu_config()["model"]
    model = GPT(cfg)
    model.train()

    idx = torch.randint(0, cfg["vocab_size"], (2, 8), dtype=torch.long)
    logits, loss = model(idx)
    assert loss is None
    logits.pow(2).mean().backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"


def test_gpt_dropout_active_in_train_and_disabled_in_eval() -> None:
    """Dropout introduces variation in train mode and is deterministic in eval mode."""
    cfg = _load_cpu_config()["model"]
    assert cfg["dropout"] > 0.0
    model = GPT(cfg)
    idx = torch.randint(0, cfg["vocab_size"], (2, 12), dtype=torch.long)

    model.train()
    torch.manual_seed(1)
    train_out1, _ = model(idx)
    torch.manual_seed(2)
    train_out2, _ = model(idx)
    assert not torch.allclose(train_out1, train_out2)

    model.eval()
    with torch.no_grad():
        eval_out1, _ = model(idx)
        eval_out2, _ = model(idx)
    assert torch.equal(eval_out1, eval_out2)


def test_gpt_rejects_sequence_exceeding_context_length() -> None:
    """Sequences within context_length succeed; longer sequences raise ValueError."""
    cfg = _load_cpu_config()["model"]
    model = GPT(cfg)
    max_len = cfg["context_length"]

    valid_ids = torch.randint(0, cfg["vocab_size"], (1, max_len), dtype=torch.long)
    logits, _ = model(valid_ids)
    assert logits.shape == (1, max_len, cfg["vocab_size"])

    too_long_ids = torch.randint(0, cfg["vocab_size"], (1, max_len + 1), dtype=torch.long)
    with pytest.raises(ValueError, match="context_length"):
        model(too_long_ids)


def test_causal_self_attention_rejects_sequence_exceeding_context_length() -> None:
    """CausalSelfAttention raises ValueError when sequence length exceeds context_length."""
    cfg = _load_cpu_config()["model"]
    attn = CausalSelfAttention(cfg)
    too_long = torch.randn(1, cfg["context_length"] + 1, cfg["d_model"])

    with pytest.raises(ValueError, match="context_length"):
        attn(too_long)


def test_input_rank_validation_for_attention_and_gpt() -> None:
    """CausalSelfAttention requires 3D inputs and GPT requires 2D token IDs."""
    cfg = _load_cpu_config()["model"]
    attn = CausalSelfAttention(cfg)
    model = GPT(cfg)

    with pytest.raises(ValueError, match="3D"):
        attn(torch.randn(4, cfg["d_model"]))

    with pytest.raises(ValueError, match="2D"):
        model(torch.randint(0, cfg["vocab_size"], (4,), dtype=torch.long))


def test_single_token_sequence_works_for_attention_and_gpt() -> None:
    """Sequence length 1 works cleanly for both CausalSelfAttention and GPT."""
    cfg = _load_cpu_config()["model"]
    attn = CausalSelfAttention(cfg)
    model = GPT(cfg)

    x = torch.randn(2, 1, cfg["d_model"])
    assert attn(x).shape == (2, 1, cfg["d_model"])

    idx = torch.randint(0, cfg["vocab_size"], (2, 1), dtype=torch.long)
    targets = torch.randint(0, cfg["vocab_size"], (2, 1), dtype=torch.long)
    logits, loss = model(idx, targets)
    assert logits.shape == (2, 1, cfg["vocab_size"])
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)


def test_gpt_weight_tying_enabled_shares_embedding_and_head_weights() -> None:
    """When tie_weights is True, token_embedding and lm_head share one Parameter."""
    cfg = dict(_load_cpu_config()["model"])
    cfg["tie_weights"] = True
    tied_model = GPT(cfg)

    untied_cfg = dict(cfg)
    untied_cfg["tie_weights"] = False
    untied_model = GPT(untied_cfg)

    assert tied_model.token_embedding.weight is tied_model.lm_head.weight
    expected_shared = cfg["vocab_size"] * cfg["d_model"]
    assert untied_model.num_parameters() - tied_model.num_parameters() == expected_shared


def test_gpt_weight_tying_disabled_keeps_separate_weights() -> None:
    """When tie_weights is False, token_embedding and lm_head are distinct Parameters."""
    cfg = dict(_load_cpu_config()["model"])
    cfg["tie_weights"] = False
    model = GPT(cfg)

    assert model.token_embedding.weight is not model.lm_head.weight


def test_gpt_num_parameters_counts_unique_trainable_parameters_only() -> None:
    """num_parameters returns int, deduplicates tied weights, and skips frozen/buffers."""
    cfg = dict(_load_cpu_config()["model"])
    cfg["tie_weights"] = True
    model = GPT(cfg)

    count_before = model.num_parameters()
    assert isinstance(count_before, int)

    model.ln_f.weight.requires_grad_(False)
    count_after = model.num_parameters()
    assert count_before - count_after == cfg["d_model"]


def test_gpt_cpu_config_parameter_count_in_expected_range(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CPU config GPT has 1M-3M trainable parameters and does not print in __init__."""
    full_cfg = _load_cpu_config()
    model = GPT(full_cfg)
    captured = capsys.readouterr().out

    param_count = model.num_parameters()
    assert 1_000_000 <= param_count <= 3_000_000
    assert captured == ""


def test_gpt_small_config_parameter_count_and_forward_with_targets() -> None:
    """gpt_small.yaml GPT has 10M-30M params and supports (idx, targets) forward pass."""
    full_cfg = _load_config("gpt_small.yaml")
    model = GPT(full_cfg)

    param_count = model.num_parameters()
    assert 10_000_000 <= param_count <= 30_000_000

    vocab_size = full_cfg["model"]["vocab_size"]
    idx = torch.randint(0, vocab_size, (1, 8), dtype=torch.long)
    targets = torch.randint(0, vocab_size, (1, 8), dtype=torch.long)
    logits, loss = model(idx, targets)
    assert logits.shape == (1, 8, vocab_size)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)


def test_gpt_forward_works_with_and_without_weight_tying() -> None:
    """Forward pass returns (B, T, vocab_size) for both tie_weights settings."""
    base_cfg = _load_cpu_config()["model"]
    batch_size = 2
    seq_len = 8

    for tie_weights in (True, False):
        cfg = dict(base_cfg)
        cfg["tie_weights"] = tie_weights
        model = GPT(cfg)
        idx = torch.randint(0, cfg["vocab_size"], (batch_size, seq_len))
        logits, loss = model(idx)
        assert logits.shape == (batch_size, seq_len, cfg["vocab_size"])
        assert loss is None


def test_gpt_exposes_vocab_size_property() -> None:
    """GPT exposes a public read-only vocab_size property matching config."""
    cfg = _load_cpu_config()["model"]
    model = GPT(cfg)
    assert model.vocab_size == cfg["vocab_size"]
