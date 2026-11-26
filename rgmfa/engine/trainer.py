"""One training loop for every config (B0..P, X).  Owner: TV3.

- Param groups: backbone at lr_backbone, everything else at lr_head; AdamW; warmup + cosine over `epochs`.
- two_view: concatenate the clean and corrupted views into ONE batch (BatchNorm sees both, as in
  AugMix), split the logits, then call losses.total_loss.
- Every epoch: validate on clean val + seen-corrupted val (unseen NEVER), append to runs/<id>/log.csv
  (gate mean/entropy for gated models; for P also agreement mean/std per scale, which starts near 0
  and must move away from it for A2 vs P to test agreement, see docs/protocol.md section 5),
  save last.pt (resume) and best.pt (by cfg.select.metric).
- Checkpoint = {state_dict, config, meta (rgmfa.utils.runlog.collect_meta), epoch, best_val}.
- Per-epoch validation cost: 6,296 val images x (clean + 3 seen families x 3 levels) = 62,960 inferences,
  more than a single-view training epoch. scripts/smoke_test.py estimates both options; consider clean +
  seen level 2 only (25,184) per epoch and the full set on the final/best checkpoint.
"""
from __future__ import annotations

import torch


HEAD_PREFIXES = ("projector.", "fusion.", "classifier.")      # see rgmfa/models/__init__.py


def param_groups(model: torch.nn.Module, lr_backbone: float, lr_head: float) -> list[dict]:
    """AdamW groups by name prefix: backbone.* at lr_backbone, the head (projector.*, fusion.*,
    classifier.*) at lr_head. Fails loudly if a model breaks the naming convention, so a new module
    cannot silently land in the wrong learning-rate group."""
    stray = [n for n, _ in model.named_parameters() if not n.startswith(("backbone.", *HEAD_PREFIXES))]
    if stray:
        raise ValueError(f"parameters outside backbone./projector./fusion./classifier.: {stray[:3]}")
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES) and p.requires_grad]
    if not backbone or not head:
        raise ValueError("model must expose backbone.* and head (projector.* / fusion.* / classifier.*) parameters")
    return [{"params": backbone, "lr": lr_backbone, "name": "backbone"},
            {"params": head, "lr": lr_head, "name": "head"}]


def train(cfg: dict, seed: int, run_dir: str) -> dict:
    raise NotImplementedError
