"""Scale projection + fusion heads (plan 5.1-5.3).  Owner: TV1.

Every fusion module: forward(h [B, 3, d]) -> (z [B, d_out], aux dict with optional "gates" / "agreement").
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ScaleProjector(nn.Module):
    """F_i -> GAP -> Linear(C_i, d) -> LayerNorm(d) for i in {2, 3, 4} (C = 128, 256, 512). Output [B, 3, d]."""

    def __init__(self, in_channels=(128, 256, 512), d: int = 128):
        super().__init__()
        raise NotImplementedError


def cross_layer_agreement(h: torch.Tensor, leave_one_out: bool = True, eps: float = 1e-6) -> torch.Tensor:
    """h [B, 3, d] -> a [B, 3], a_i = cos(h_i, reference_i).

    leave_one_out=True: reference_i = mean of the OTHER two scales. The plan's formula uses the mean
    of all three, which contains h_i itself (one third of the reference IS h_i) and pushes every a_i
    upward. Keep that variant only as an ablation (agreement: mean_incl_self)."""
    raise NotImplementedError


class UniformFusion(nn.Module):
    """A1: z = (h2 + h3 + h4) / 3."""


class ConcatFusion(nn.Module):
    """A1c: z = [h2; h3; h4] (d_out = 3d). Learned but not input-conditioned."""


class GatedFusion(nn.Module):
    """A2 (use_agreement=False) and P (use_agreement=True).

    u = [h2; h3; h4 (; a2; a3; a4)],  g = softmax(W_g GELU(W_u u + b_u) + b_g),  z = sum_i g_i h_i.
    Watch for gate collapse onto layer4 (g4 -> 1 makes P equal to A0): log gate mean and entropy
    every epoch; consider gate dropout / temperature if it collapses."""

    def __init__(self, d: int = 128, hidden: int = 128, use_agreement: bool = False,
                 agreement: str = "leave_one_out"):
        super().__init__()
        raise NotImplementedError
