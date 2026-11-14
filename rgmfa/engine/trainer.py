"""One training loop for every config (B0..P, X).  Owner: TV3.

- Param groups: backbone at lr_backbone, everything else at lr_head; AdamW; warmup + cosine over `epochs`.
- two_view: concatenate the clean and corrupted views into ONE batch (BatchNorm sees both, as in
  AugMix), split the logits, then call losses.total_loss.
- Every epoch: validate on clean val + seen-corrupted val (unseen NEVER), append to runs/<id>/log.csv
  (gate mean/entropy for gated models), save last.pt (resume) and best.pt (by cfg.select.metric).
- Checkpoint = {state_dict, config, meta (rgmfa.utils.runlog.collect_meta), epoch, best_val}.
"""


def train(cfg: dict, seed: int, run_dir: str) -> dict:
    raise NotImplementedError
