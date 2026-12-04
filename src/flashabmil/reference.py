"""Plain-PyTorch reference for ahcore's ABMILEncoder (ahcore 0.4.0), without top-k.

The module layout (``embed_mlp`` as an ``nn.Sequential`` built like ahcore's ``build_mlp``,
``attention.U`` / ``attention.V`` / ``attention.w``) mirrors ahcore exactly, so state_dicts are
interchangeable with ahcore checkpoints.

Additions over ahcore:
  * ``mask`` (B, N) bool, True = valid tile. Padded tiles get logit -inf.
  * ``abmil_functional``: same math on raw tensors, with optional explicit dropout masks
    (used to replay the fused kernel's dropout exactly in tests) and fp64 support (oracle).

Conventions (copied from ahcore, including its naming):
  t = tanh(U e), s = sigmoid(V e), logit = (w^T (t*s) + b_w) / T, a = softmax(logit), z = sum a e
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def build_mlp(
    in_features: int,
    out_features: int,
    hidden: Optional[List[int]] = None,
    dropout: Optional[List[float]] = None,
    activation: Optional[nn.Module] = None,
    bias: bool = True,
) -> nn.Sequential:
    """Same structure as ahcore.models.layers.mlp.build_mlp:
    [Linear -> activation -> Dropout(p_i)] per hidden width, then a final plain Linear."""
    if dropout is not None and hidden is not None and len(hidden) != len(dropout):
        raise ValueError("hidden and dropout must have the same length")
    if dropout is not None and hidden is None:
        raise ValueError("dropout requires hidden")
    layers: list[nn.Module] = []
    d = in_features
    for i, h in enumerate(hidden or []):
        layers.append(nn.Linear(d, h, bias=bias))
        if activation is not None:
            layers.append(activation)
        if dropout is not None:
            layers.append(nn.Dropout(dropout[i]))
        d = h
    layers.append(nn.Linear(d, out_features, bias=bias))
    return nn.Sequential(*layers)


class GatedAttention(nn.Module):
    """ahcore GatedAttention without top_k, plus padding mask."""

    def __init__(self, dim: int = 128, temperature: float = 1.0) -> None:
        super().__init__()
        self._dim = dim
        self.V = nn.Linear(dim, dim)
        self.U = nn.Linear(dim, dim)
        self.w = nn.Linear(dim, 1)
        self.temperature = temperature

    @property
    def output_dim(self) -> int:
        return self._dim

    def get_raw_attention_logits(self, e: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.w(torch.tanh(self.U(e)) * torch.sigmoid(self.V(e))) / self.temperature  # (B,N,1)
        if mask is not None:
            logits = logits.masked_fill(~mask[..., None], float("-inf"))
        return logits

    def forward(self, e, mask=None, return_attention_weights: bool = False):
        logits = self.get_raw_attention_logits(e, mask)
        a = torch.softmax(logits, dim=1)
        if mask is not None:
            a = torch.nan_to_num(a, nan=0.0)  # fully masked bag -> zero weights, z = 0
        z = torch.matmul(a.transpose(1, 2), e).squeeze(1)
        return (z, a) if return_attention_weights else z


class ABMILEncoder(nn.Module):
    """Drop-in for ahcore.models.encoders.abmil_encoder.ABMILEncoder (minus attention_top_k)."""

    def __init__(
        self,
        feature_dim: int,
        attention_dim: int,
        temperature: float = 1.0,
        embed_mlp_hidden: Optional[List[int]] = None,
        embed_mlp_dropout: Optional[List[float]] = None,
        embed_mlp_activation: Optional[nn.Module] = None,
        embed_mlp_bias: bool = True,
    ) -> None:
        super().__init__()
        self._feature_dim = feature_dim
        self._attention_dim = attention_dim
        if embed_mlp_activation is None:
            embed_mlp_activation = nn.ReLU()
        self.embed_mlp = build_mlp(
            feature_dim, attention_dim, embed_mlp_hidden, embed_mlp_dropout, embed_mlp_activation, embed_mlp_bias
        )
        self.attention = GatedAttention(dim=attention_dim, temperature=temperature)

    @property
    def output_dim(self) -> int:
        return self._attention_dim

    @property
    def attention_encoder(self) -> "ABMILEncoder":
        return self

    def get_attention_weights(self, features, mask=None):
        _, a = self.attention(self.embed_mlp(features), mask, return_attention_weights=True)
        return a

    def get_raw_attention_logits(self, features, mask=None):
        return self.attention.get_raw_attention_logits(self.embed_mlp(features), mask)

    def forward(self, features, mask=None, return_attention_weights: bool = False):
        return self.attention(self.embed_mlp(features), mask, return_attention_weights)


def abmil_functional(
    x: torch.Tensor,
    mask: Optional[torch.Tensor],
    weights: Sequence[torch.Tensor],
    biases: Sequence[Optional[torch.Tensor]],
    U: torch.Tensor, bU: torch.Tensor, V: torch.Tensor, bV: torch.Tensor,
    w: torch.Tensor, bw: torch.Tensor,
    temperature: float = 1.0,
    dropout_p: Sequence[float] = (),
    dropout_keep: Optional[Sequence[torch.Tensor]] = None,
    training: bool = False,
):
    """Functional reference. Returns (z (B,d), logits (B,N), hidden activations list).

    ``dropout_keep[l]`` (bool, shape of hidden layer l output) replays a given dropout mask exactly;
    if None and training, torch dropout is used.
    """
    e = x
    acts = []
    L = len(weights)
    for l in range(L):
        e = F.linear(e, weights[l], biases[l])
        if l < L - 1:
            e = torch.relu(e)
            p = dropout_p[l] if l < len(dropout_p) else 0.0
            if training and p > 0:
                if dropout_keep is not None:
                    e = torch.where(dropout_keep[l], e / (1 - p), torch.zeros_like(e))
                else:
                    e = F.dropout(e, p, training=True)
        acts.append(e)
    logits = (F.linear(torch.tanh(F.linear(e, U, bU)) * torch.sigmoid(F.linear(e, V, bV)), w, bw).squeeze(-1)
              / temperature)
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))
    a = torch.nan_to_num(torch.softmax(logits, dim=1), nan=0.0)
    z = torch.einsum("bn,bnd->bd", a, e)
    return z, logits, acts
