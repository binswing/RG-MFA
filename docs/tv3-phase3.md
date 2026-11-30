# TV3 Phase 3: pilot runs B1, B2 and P (seed 42)

- **Date:** 30 November 2026. **Owner:** TV3. **Branch:** `tv3/phase3-pilots` (from master `4b84401`).
- **Plan, phase 3 (Giai đoạn 3), TV3:** train B1, B2 and P with one seed and fix gradient, loss, checkpoint and VRAM
  problems. Deliverables: pilot checkpoints and training logs. Phase 3 acceptance: validation results for B0, B1, B2
  and P; A1 and A2 ready for ablation (TV1).
- All runs use master `4b84401` (clean tree), suite v2 and `train_seen.yaml` v3. Their `meta.json` records both config hashes.

## P gate pilot (3 epochs): the gate collapses to layer4 immediately

`P_pilot3ep_seed42` (variant, never in the main tables): `P_rgmfa.yaml`, seed 42, `train.epochs=3`, full train split,
2 workers. 0.23 GPU-hours. Training is otherwise healthy: val selection 0.855 / 0.912 / 0.929 after epochs 1–3.

| Epoch | gate L2 / L3 / L4 | gate entropy (max ln 3 = 1.10) | agreement L2 / L3 / L4 | agreement SD |
| --- | --- | --- | --- | --- |
| 1 | 0.000 / 0.000 / 0.9999 | 0.0008 | 0.011 / 0.012 / 0.027 | 0.085 |
| 2 | 0.000 / 0.000 / 1.000 | 0.0004 | 0.001 / 0.030 / 0.028 | 0.087 |
| 3 | 0.000 / 0.000 / 1.000 | 0.0003 | −0.009 / 0.021 / 0.015 | 0.089 |

Per condition (`scripts/evaluate.py` on the pilot's `best.pt`, epoch 3, per-image gates from `predictions_val.npz`):
the gate puts > 0.9 on layer4 for **100 % of images in every condition**, the mean gate is [0, 0, 1] for clean and for
every seen condition, and the clean-to-corrupted shift is 0. Agreement stays between −0.014 and 0.034 per scale in
every condition, with the same SD (0.087–0.091) clean and corrupted.

**Consequence.** As implemented, P is a layer4-only model: the gate is not input-conditioned in practice and the
agreement cue is unused. A2 has the same gate (without the 3 agreement inputs) and should collapse the same way, so
A1 vs A2 vs P would compare a uniform mix with two layer4-only models, and A2 vs P could not test agreement
(protocol §5, agreement check). The Phase 2 smoke run (10 % data, 1 epoch) showed the same; this confirms it on full data.

**Mechanism.** `z = Σ g_i h_i`, `g = softmax(MLP([h2; h3; h4 (; a)]))`, trained at the head learning rate (5e-4, 5× the
backbone). The ImageNet layer4 features separate the classes far better than layer2/3 at the start, so the gradient
pushes the gate toward layer4. Once the softmax saturates, the gradients that reach the layer2/3 projections are
multiplied by gate weights ≈ 0, so those branches stop learning and never become competitive: the collapse is
self-reinforcing (the usual mixture-of-experts gate collapse). The agreement inputs are cosines between projections
that never learned a shared space, so they stay ≈ 0 and carry no signal.

**Options for TV1** (a method decision; protocol §4: any change goes to A2 and P alike, with the same budget):
1. **Balance loss on the batch-mean gate** (MoE-style importance/load-balancing term, e.g. KL(mean_batch g ‖ uniform)):
   keeps all scales in use on average while still allowing per-image choices. The standard fix for gate collapse.
2. **Gate warm-up:** uniform mixing (as A1) for the first 1–2 epochs, then the learned gate, so all projections learn first.
3. **Gate floor:** g' = (1 − ε) g + ε/3 (e.g. ε = 0.2): every branch always gets some gradient. Prevents total
   collapse but the gate can still sit at the floor.
4. **Per-scale auxiliary losses with a shared classifier** (deep supervision): each h_i is trained to classify on its own,
   in the same class space. This fixes the root cause (h2/h3 never learn) and also makes the cosine agreement meaningful,
   because the scales then share one embedding space. It changes the training objective, so it would apply to A1/A2/P alike.
5. Lower gate learning rate, a temperature on the scores, or zero-initialising the last gate layer only slow the
   saturation; the gate is already near-uniform at initialisation and still collapses within one epoch.

Each option can be checked with the same 3-epoch pilot (≈ 15 min): gate entropy, the share of images with max gate > 0.9,
and whether the gate shifts between clean and corrupted conditions (the per-condition means of the
`gates` and `agreement` arrays that `scripts/evaluate.py` saves in `predictions_val.npz`).

## B1 and B2 (seed 42)

In progress: `run_matrix.py --configs B1 B2 --seeds 42 --set data.num_workers=2` (train, then val evaluation) started at `4b84401`, about 2.3 h per run on the RTX 2050. Results are added here when both runs finish.

## Next

- P full run (25 epochs): after TV1's decision, so the pilot checkpoint reflects the method that will be frozen.
- Phase 4 (plan): λ grid on B2 (1, 12), A0/A1/A2 ablation runs, freeze.
