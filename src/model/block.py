"""Pre-LayerNorm transformer decoder block implemented from scratch in PyTorch."""

from typing import Any

import torch
from torch import nn

from src.model.attention import CausalSelfAttention


class MLP(nn.Module):
    """Position-wise feed-forward network with 4x expansion, GELU, and dropout."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.fc_in = nn.Linear(d_model, 4 * d_model)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two-layer GELU MLP to `(B, T, d_model)` tensor."""
        x = self.fc_in(x)
        x = self.act(x)
        x = self.fc_out(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with causal self-attention and MLP."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        d_model = int(config["d_model"])
        dropout = float(config.get("dropout", 0.0))

        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Pre-LN causal attention and MLP with residual connections."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
