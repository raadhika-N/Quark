"""From-scratch decoder-only GPT model."""

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from src.model.block import TransformerBlock


class GPT(nn.Module):
    """Decoder-only transformer with token/position embeddings, blocks, and output head."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = (
            config["model"]
            if "model" in config and isinstance(config["model"], dict)
            else config
        )
        vocab_size = int(model_cfg["vocab_size"])
        d_model = int(model_cfg["d_model"])
        context_length = int(model_cfg["context_length"])
        n_layers = int(model_cfg["n_layers"])
        dropout = float(model_cfg.get("dropout", 0.0))
        tie_weights = bool(model_cfg.get("tie_weights", True))

        self.context_length = context_length
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(model_cfg) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    @property
    def vocab_size(self) -> int:
        """Return the model vocabulary size."""
        return int(self.lm_head.out_features)

    def num_parameters(self) -> int:
        """Return the count of unique trainable parameters (excluding buffers)."""
        seen_ptrs: set[int] = set()
        total = 0
        for param in self.parameters():
            if not param.requires_grad:
                continue
            ptr = param.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += param.numel()
        return total

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits and optional cross-entropy loss for `(B, T)` `idx`."""
        if idx.ndim != 2:
            raise ValueError(
                f"Expected 2D token ID tensor (B, T), got {idx.ndim}D with shape {tuple(idx.shape)}"
            )
        _, seq_len = idx.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.context_length}"
            )

        positions = torch.arange(seq_len, device=idx.device)
        x = self.drop(self.token_embedding(idx) + self.position_embedding(positions))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match idx shape {tuple(idx.shape)}"
                )
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss
