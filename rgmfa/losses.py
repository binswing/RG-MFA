"""CE + Jensen-Shannon consistency (plan 5.4).  Owner: TV3.

B0: CE on the clean view only (the trainer calls F.cross_entropy directly).
B1: ce_two_view, i.e. CE on the clean and the corrupted view, no consistency (lambda = 0).
B2 / A0..P: ce_two_view + lambda * JS(clean, corrupted). Both views come from one forward pass.
A2 / P: + gate_balance_weight * KL(batch-mean gate || uniform) (gate_balance_loss), against gate collapse.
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

def gate_balance_loss(gates: torch.Tensor) -> torch.Tensor:
    """Batch-marginal KL(mean_gate || Uniform) >= 0; 0 when batch-mean gates are uniform, ln(S) if collapsed."""
    g_mean = gates.float().mean(dim=0).clamp_min(1e-8)
    return (math.log(g_mean.numel()) + (g_mean * torch.log(g_mean)).sum()).clamp_min(0.0)

def total_loss(
    logits_clean,
    logits_aug,
    y,
    lam: float,
    gates: torch.Tensor | None = None,
    gate_balance_weight: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Loss = CE (both views) + lam * JS + gate_balance_weight * gate_balance_loss(gates).

    -> (loss, {"ce": float, "js": float, "gate_bal": float | None}). Each term is added independently, so the
    balance term also applies with lam == 0. A term with weight 0 is logged but not trained on (JS for B1, the
    balance term of an unbalanced gate); gate_bal is None for models without a gate (gates is None).
    With lam == 0 and no balance term the loss is ce_two_view exactly (B1).
    """
    ce = ce_two_view(logits_clean, logits_aug, y)
    loss = ce
    if lam == 0:
        with torch.no_grad():
            js = js_consistency(logits_clean, logits_aug)        # logged for B1, not trained on
    else:
        js = js_consistency(logits_clean, logits_aug)
        loss = loss + float(lam) * js
    bal = None
    if gates is not None:
        if gate_balance_weight > 0:
            bal = gate_balance_loss(gates)
            loss = loss + float(gate_balance_weight) * bal
        else:
            with torch.no_grad():
                bal = gate_balance_loss(gates)                  # logged, not trained on
    return loss, {"ce": float(ce.detach()), "js": float(js.detach()),
                  "gate_bal": None if bal is None else float(bal.detach())}
