"""CE + Jensen-Shannon consistency (plan 5.4).  Owner: TV3.

B0: CE on the clean view only (the trainer calls F.cross_entropy directly).
B1: ce_two_view, i.e. CE on the clean and the corrupted view, no consistency (lambda = 0).
B2 / A0..P: ce_two_view + lambda * JS(clean, corrupted). Both views come from one forward pass.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


def ce_two_view(logits_clean: torch.Tensor, logits_aug: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """[CE(clean, y) + CE(aug, y)] / 2, straight from logits (F.cross_entropy), computed in float32."""
    return 0.5 * (F.cross_entropy(logits_clean.float(), y) + F.cross_entropy(logits_aug.float(), y))


def js_consistency(logits_clean: torch.Tensor, logits_aug: torch.Tensor) -> torch.Tensor:
    """JS(p, q) = KL(p||m)/2 + KL(q||m)/2 with m = (p + q)/2, averaged over the batch.
    - cast logits to float32 first (fp16 log-probs underflow under AMP);
    - log p and log q via log_softmax; log m = log(clamp(m, 1e-7));
    - 0 <= JS <= ln 2, so lambda has to be O(1-10) to matter."""
    log_p = F.log_softmax(logits_clean.float(), dim=-1)
    log_q = F.log_softmax(logits_aug.float(), dim=-1)
    p, q = log_p.exp(), log_q.exp()
    log_m = torch.log(torch.clamp(0.5 * (p + q), min=1e-7))
    # p * (log p - log m) is 0 where p == 0; exp(log_p) underflows to exactly 0 there, so no NaN appears.
    kl_pm = (p * (log_p - log_m)).sum(dim=-1)
    kl_qm = (q * (log_q - log_m)).sum(dim=-1)
    js = 0.5 * (kl_pm + kl_qm).mean()
    return js.clamp_min(0.0)           # clamping m only lowers the KL terms, so JS <= ln 2 holds; this removes -1e-9 noise


def total_loss(logits_clean, logits_aug, y, lam: float) -> tuple[torch.Tensor, dict]:
    """-> (loss, {"ce": float, "js": float}). With lam == 0 it must equal ce_two_view exactly (B1)."""
    ce = ce_two_view(logits_clean, logits_aug, y)
    if lam == 0:
        with torch.no_grad():
            js = js_consistency(logits_clean, logits_aug)        # logged for B1, not trained on
        return ce, {"ce": float(ce.detach()), "js": float(js)}
    js = js_consistency(logits_clean, logits_aug)
    return ce + float(lam) * js, {"ce": float(ce.detach()), "js": float(js.detach())}
