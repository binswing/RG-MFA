"""Scale projection + fusion heads (plan 5.1-5.3).  Owner: TV1.

Every fusion module: forward(h [B, 3, d]) -> (z [B, d_out], aux dict with optional "gates" / "agreement").
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleProjector(nn.Module):
    """F_i -> GAP -> Linear(C_i, d) -> LayerNorm(d) for i in {2, 3, 4} (C = 128, 256, 512). Output [B, 3, d]."""

    def __init__(
        self,
        in_channels: Sequence[int] = (128, 256, 512),
        d: int = 128,
        layer_names: Sequence[str] = ("layer2", "layer3", "layer4"),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.layer_names = tuple(layer_names)
        self.d = d
        self.projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_features=c, out_features=self.d),
                    nn.LayerNorm(normalized_shape=self.d),
                )
                for c in self.in_channels
            ]
        )

    def forward(
        self,
        feats: dict[str, torch.Tensor] | Sequence[torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(feats, dict):
            tensors = [feats[name] for name in self.layer_names]
        else:
            tensors = list(feats)

        projected = []
        for feat, proj in zip(tensors, self.projs, strict=True):
            pooled = feat.mean(dim=(-2,-1))  # GAP: [B, C_i, H, W] -> [B, C_i]
            projected.append(proj(pooled))   # [B, d]
        return torch.stack(projected, dim=1) # [B, 3, d]

def _parse_agreement(agreement: str) -> bool:
    key = agreement.lower()
    if key == "leave_one_out":
        return True
    if key == "mean_incl_self":
        return False
    raise ValueError(
        f"Unknown agreement mode '{agreement}'. "
        "Expected 'leave_one_out' or 'mean_incl_self'."
    )

def cross_layer_agreement(h: torch.Tensor, leave_one_out: bool = True, eps: float = 1e-6) -> torch.Tensor:
    """h [B, 3, d] -> a [B, 3], a_i = cos(h_i, reference_i).

    leave_one_out=True: reference_i = mean of the OTHER two scales. The plan's formula uses the mean
    of all three, which contains h_i itself (one third of the reference IS h_i) and pushes every a_i
    upward. Keep that variant only as an ablation (agreement: mean_incl_self)."""
    if h.ndim != 3 or h.size(1) < 2:
        raise ValueError(f"Expected h with shape [B, S>=2, d], got {tuple(h.shape)}")

    orig_dtype = h.dtype
    h_f = h.float()
    num_scales = h_f.size(1)

    if leave_one_out:
        total = h_f.sum(dim=1, keepdim=True)
        ref = (total - h_f) / (num_scales - 1)
    else:
        ref = h_f.mean(dim=1, keepdim=True).expand_as(h_f)

    agreement = F.cosine_similarity(h_f, ref, dim=-1, eps=eps)
    return agreement.to(orig_dtype)

class Layer4ProjFusion(nn.Module):
    """A0: keep only the projected layer4 representation h_4."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.out_dim = int(d)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return h[:, -1, :], {}

class UniformFusion(nn.Module):
    """A1: z = (h2 + h3 + h4) / 3."""
    def __init__(self, d: int = 128):
        super().__init__()
        self.out_dim = int(d)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return h.mean(dim=1), {}


class ConcatFusion(nn.Module):
    """A1c: z = [h2; h3; h4] (d_out = 3d). Learned but not input-conditioned."""
    def __init__(self, d: int = 128, num_scales: int = 3):
        super().__init__()
        self.out_dim = int(d) * int(num_scales)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return h.reshape(h.size(0), -1), {}

class GatedFusion(nn.Module):
    """A2 (use_agreement=False) and P (use_agreement=True).

    u = [h2; h3; h4 (; a2; a3; a4)],
    g = softmax(W_g GELU(W_u u + b_u) + b_g),
    z = sum_i g_i h_i.
    """

    def __init__(
        self,
        d: int = 128,
        hidden: int = 128,
        use_agreement: bool = False,
        agreement: str = "leave_one_out",
        num_scales: int = 3,
    ):
        super().__init__()
        self.d = int(d)
        self.hidden = int(hidden)
        self.num_scales = int(num_scales)
        self.out_dim = self.d
        self.use_agreement = bool(use_agreement)
        self.leave_one_out = _parse_agreement(agreement)

        in_dim = self.num_scales * self.d + (
            self.num_scales if self.use_agreement else 0
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.num_scales),
        )
        # Near-zero last layer: every image starts with gates of about 1/3 each (gradients still reach gate_mlp[0]).
        out_proj = self.gate_mlp[-1]
        nn.init.normal_(out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(out_proj.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        flat_h = h.reshape(h.size(0), -1)  # [B, 3*d]
        aux: dict[str, torch.Tensor] = {}

        if self.use_agreement:
            agreement = cross_layer_agreement(
                h, leave_one_out=self.leave_one_out
            )  # [B, 3]
            u = torch.cat([flat_h, agreement], dim=-1)  # [B, 3*d + 3]
            aux["agreement"] = agreement
        else:
            u = flat_h  # [B, 3*d]

        scores = self.gate_mlp(u)  # [B, 3]
        gates_f = F.softmax(scores.float(), dim=-1)  # [B, 3], simplex
        aux["gates"] = gates_f
        z = (gates_f.unsqueeze(-1) * h.float()).sum(dim=1).to(h.dtype)  # [B, d]
        return z, aux
