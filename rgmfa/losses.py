"""CE + Jensen-Shannon consistency (plan 5.4).  Owner: TV3."""
from __future__ import annotations

import torch


def ce_two_view(logits_clean: torch.Tensor, logits_aug: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[CE(clean, y) + CE(aug, y)] / 2, straight from logits (F.cross_entropy)."""
    raise NotImplementedError


def js_consistency(logits_clean: torch.Tensor, logits_aug: torch.Tensor) -> torch.Tensor:
    """JS(p, q) = KL(p||m)/2 + KL(q||m)/2 with m = (p + q)/2, averaged over the batch.
    - cast logits to float32 first (fp16 log-probs underflow under AMP);
    - log p and log q via log_softmax; log m = log(clamp(m, 1e-7));
    - 0 <= JS <= ln 2, so lambda has to be O(1-10) to matter."""
    raise NotImplementedError


def total_loss(logits_clean, logits_aug, y, lam: float) -> tuple[torch.Tensor, dict]:
    """-> (loss, {"ce": float, "js": float}). With lam == 0 it must equal ce_two_view exactly (B1)."""
    raise NotImplementedError
