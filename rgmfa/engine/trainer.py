"""One training loop for every config (B0..P, X).  Owner: TV3.

- Param groups: backbone at lr_backbone, everything else at lr_head; AdamW; warmup + cosine over `epochs`.
- two_view: concatenate the clean and corrupted views into ONE batch (BatchNorm sees both, as in
  AugMix), split the logits, then call losses.total_loss.
- Every epoch: validate on clean val + seen-corrupted val (unseen NEVER), append to runs/<id>/log.csv
  (gate mean/entropy for gated models), save last.pt (resume) and best.pt (by cfg.select.metric).
- Checkpoint = {state_dict, config, meta (rgmfa.utils.runlog.collect_meta), epoch, best_val}.
- Per-epoch validation cost: 6,296 val images x (clean + 3 seen families x 3 levels) = 62,960 inferences,
  more than a single-view training epoch. scripts/smoke_test.py estimates both options; consider clean +
  seen level 2 only (25,184) per epoch and the full set on the final/best checkpoint.
"""
from __future__ import annotations

import torch


def param_groups(model: torch.nn.Module, lr_backbone: float, lr_head: float) -> list[dict]:
    """AdamW groups by name prefix: backbone.* at lr_backbone, everything else (fusion.*, classifier.*)
    at lr_head. Fails loudly if a model breaks the naming convention."""
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    if not backbone or not head:
        raise ValueError("model must expose backbone.* and head (fusion.* / classifier.*) parameters")
    return [{"params": backbone, "lr": lr_backbone, "name": "backbone"},
            {"params": head, "lr": lr_head, "name": "head"}]


def train(cfg: dict, seed: int, run_dir: str) -> dict:
    raise NotImplementedError
