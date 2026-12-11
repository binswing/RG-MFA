# TV1 Phase 4: Validation Ablation Analysis, Gate/Agreement Diagnostics, and Design Freeze Proposal

- **Date:** 3 December 2026; reviewed and corrected by TV3 on 11 December 2026
- **Owner:** TV1 (Research Lead & Model Architect)
- **Scope:** Phase-4 ablation review on the **validation split only** (clean + 9 seen conditions; 6,296 images; suite v2; `train_seen.yaml` v3; no test split and no unseen families).
- **Evidence base:** All 7 models × 3 seeds (`42, 123, 2026`, 21 runs total) trained and evaluated on molab at $\lambda = 1.0$, $\beta = 0.25$ (`docs/tv3-phase3.md`, `docs/tv4-phase3.md`, `results/tv4_phase3/`).

---

## 1. Validation Summary (3 Seeds: 42, 123, 2026)

Mean ± sample SD (%) across three matched seeds on validation (`eval_val.json`, fp32):

| Model | Component Added | Selection (%) | Clean Acc. (%) | Seen Acc. (%) | Worst Seen / JPEG L3 (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| `B0` | Clean ResNet-18 baseline | 85.61 ± 0.29 | 95.94 ± 0.23 | 75.27 ± 0.76 | 52.95 ± 1.39 |
| `B1` | + Seen corruption augmentation | 95.42 ± 0.02 | 96.03 ± 0.04 | 94.81 ± 0.05 | 91.71 ± 0.24 |
| `B2` | + JS consistency ($\lambda = 1$) | **95.46 ± 0.15** | 96.02 ± 0.17 | **94.89 ± 0.13** | 92.10 ± 0.21 |
| `A0` | + 128-d `layer4` projection control | 95.28 ± 0.09 | 95.84 ± 0.16 | 94.71 ± 0.01 | 91.86 ± 0.10 |
| `A1` | + Uniform multi-scale (`l2, l3, l4`) | 95.30 ± 0.11 | 95.97 ± 0.07 | 94.63 ± 0.15 | 91.31 ± 0.19 |
| `A2` | + Learned MLP gate ($\beta = 0.25$) | 95.35 ± 0.12 | 95.99 ± 0.15 | 94.70 ± 0.09 | 91.61 ± 0.26 |
| `P` | + Leave-one-out agreement ($\beta = 0.25$) | 95.36 ± 0.04 | 95.97 ± 0.09 | 94.76 ± 0.04 | **92.10 ± 0.10** |

---

## 2. Step-by-Step Ablation Analysis

Matched-seed deltas (later minus earlier, in percentage points):

| Step | Isolated Factor | $\Delta$ Clean (pp) | $\Delta$ Seen (pp) | $\Delta$ Selection (pp) | $\Delta$ JPEG L3 (pp, exploratory) |
| --- | --- | ---: | ---: | ---: | ---: |
| `B0 -> B1` | Seen corruption augmentation | +0.09 | +19.54 | **+9.81 ± 0.31** | +37.91 |
| `B1 -> B2` | JS consistency ($\lambda = 1$) | −0.01 | +0.08 | +0.04 ± 0.16 | +0.39 |
| `B2 -> A0` | 128-d projection bottleneck | −0.18 | −0.18 | −0.18 ± 0.07 | −0.24 |
| `A0 -> A1` | Uniform multi-scale fusion | +0.12 | −0.08 | +0.02 ± 0.15 | −0.55 |
| `A1 -> A2` | Learned input-conditioned gate | +0.03 | +0.07 | +0.05 ± 0.04 | +0.30 |
| `A2 -> P` | Cross-layer agreement cue | −0.03 | +0.05 | +0.01 ± 0.15 | **+0.49** |
| `A1 -> P` | Gate and agreement vs. uniform fusion | 0.00 | +0.13 | +0.06 ± 0.13 | +0.79 |
| `B2 -> P` | Full RG-MFA vs. robust baseline | −0.06 | −0.13 | −0.10 ± 0.19 | 0.00 |

Paired image-ID bootstrap on the seen validation endpoint (3 seeds, 10,000 resamples, seed 2026; `results/tv4_phase3/stats/`, and `results/tv4_phase4/P_vs_A1.json` for `P vs A1`):

- `P vs B2`: $\Delta$ seen = **−0.13 pp** (95% CI: `−0.31` to `+0.04`), $\Delta$ clean = **−0.06 pp**.
- `P vs A2`: $\Delta$ seen = **+0.05 pp** (95% CI: `−0.11` to `+0.21`), $\Delta$ clean = **−0.03 pp**.
- `P vs A1`: $\Delta$ seen = **+0.13 pp** (95% CI: `−0.05` to `+0.30`), $\Delta$ clean = **0.00 pp**. The plan asks for `P` against both fusion controls; neither difference is clear on validation.
- `A2 vs B2`: $\Delta$ seen = **−0.19 pp** (95% CI: `−0.36` to `−0.01`), $\Delta$ clean = **−0.03 pp**.

### Key Findings

1. **Seen validation is saturated by augmentation:** `B0 -> B1` accounts for almost the entire robustness gain (+9.81 pp selection, +19.54 pp seen). Every subsequent step (`B1` through `P`) is smaller than the 0.5 pp noise floor in `docs/protocol.md` §5. This confirms the protocol rationale: seen families are in the training distribution of all robust models, so seen validation cannot adjudicate the primary hypotheses (`H1: P > B2` and `H3: P > A2`), which are defined on **unseen corruptions on the test split**.
2. **`A0` isolates the source of the small negative gap:** `P` trails `B2` by −0.10 pp on selection (−0.13 pp on seen), which is a small negative finding on validation and must be documented transparently. Crucially, the `A0` control shows that the 512->128 projection bottleneck itself costs **−0.18 ± 0.07 pp** (negative on all 3 seeds). Multi-scale fusion, learned gating, and agreement recover +0.08 pp of that bottleneck cost.
3. **Guardrail `H4` holds comfortably on validation:** `P`'s clean accuracy is 95.97% vs. `B2`'s 96.02% (−0.06 pp), well within the $\le 1.0$ pp clean-drop guardrail.
4. **Exploratory signal at the harshest seen condition (JPEG L3):** Uniform fusion (`A0 -> A1`) drops −0.55 pp at JPEG L3. `A1` adds `layer2` and `layer3` together, so this does not show which of them causes the drop. Learned gating (`A1 -> A2`, +0.30 pp) and agreement (`A2 -> P`, +0.49 pp, positive on all 3 seeds: +0.24 / +0.48 / +0.75) recover more than uniform fusion loses, bringing `P` level with `B2` at 92.10% with lower between-seed variance (SD 0.10 vs. 0.21). Because per-condition tests are exploratory and not multiplicity-adjusted, this is treated as a diagnostic observation rather than a confirmed claim.

---

## 3. Gate Health and Agreement Diagnostics (`A2` vs. `P`)

From `scripts/gate_health.py` across all 6 gated runs (`A2` and `P`, seeds 42/123/2026):

- **No final gate collapse:** with `gate_balance_loss` ($\beta = 0.25$), all six selected checkpoints use all three scales, with mean gates around **0.305 / 0.327 / 0.368** (`layer2 / layer3 / layer4`). Training starts close to a collapse: after epoch 1, `layer4` takes 76–87% of the validation mean gate (`gate_l4` in `log.csv`). Every scale reaches 20% by epoch 3 or 4, and over the last ten epochs no scale's mean moves by more than 0.03.
- **Input-conditioned adaptivity:** `gate_mi` ranges from **0.193 to 0.260** across all 6 runs (0 would mean a static gate), confirming per-image weighting rather than a degenerate uniform average.
- **Corruption-responsive shifting:** Under corruption, both `A2` and `P` shift weight toward `layer4`, with paired clean-to-corrupted shift reaching **0.053–0.057** at JPEG L3.
- **Agreement check (`docs/protocol.md` §5):**
  - On clean validation images, `P`'s leave-one-out agreement values have moved away from their near-zero initialization: `layer2` $\in [-0.107, -0.025]$, `layer3` $\in [0.215, 0.254]$, `layer4` $\in [0.281, 0.308]$.
  - However, **between clean and seen-corrupted conditions, mean agreement changes by at most 0.011–0.033** across the three seeds. Single images move more than the mean: at JPEG L3 the average absolute change per image is 0.035–0.060. That is still small next to the spread between clean images (SD 0.13–0.18).
  - **Interpretation:** Under `docs/protocol.md` §5, `A2 vs P` on seen validation is **uninformative about the agreement cue** (not evidence against it). One possible reason is that training on the seen corruptions, with JS consistency, already makes the features similar for clean and corrupted inputs. This is untested: every P run uses JS, and at $\lambda = 4$ (`P_lam4_seed42`) agreement moves about as much per image as at $\lambda = 1$ (0.034–0.050 against 0.039–0.054 at JPEG L3). Phase 5 will check whether agreement separates more strongly under **unseen** corruptions (`motion_blur`, `haze`) on the test split.

---

## 4. Case C Check: Data, Loss, and Design

On validation `P` is below `B2`, which is case C of the plan's Go/No-Go rule (§15.1). That rule asks for a check of the loss, the data and the design before the result is accepted. The check compares the three seeds of `B2`, `A0`, `A2` and `P` (`config.yaml`, `meta.json`, `log.csv`):

| Check | Result |
| --- | --- |
| Data | All 21 runs use one manifest (`8623eb00`) and one evaluation suite (`5bdc9840`, the file before its fingerprint was pinned); all runs trained with corruption use one training-corruption file (`2353db4a`). `results/tables/pipeline_check.md` has no failed check. |
| Configuration | `P` differs from `B2` only in the fusion head and $\beta$ (0.25 instead of 0), and from `A2` only in the fusion head. |
| Loss | Every epoch's loss is finite. In the last epoch, training cross-entropy is 0.0129–0.0135 for `B2` and 0.0137–0.0143 for `P`, the JS term is 0.0033–0.0038 and 0.0032–0.0035, and training accuracy is 99.8–99.9% for both. |
| Convergence | Validation selection varies by at most 0.25 pp over the last five epochs, and the selected epoch is between 22 and 25 for `B2` and `P`. |
| Design | The only step that lowers the score at every seed is the 128-d projection head (`B2 -> A0`, −0.18 pp). It comes before any multi-scale fusion or gating. |

**Conclusion:** no data, loss or training fault explains the gap. It is a small negative result on validation, to be reported as such.

---

## 5. Go / No-Go Recommendation and Design Freeze Proposal

### Recommendation: **GO — Freeze the Current Design (`P` at $\lambda = 1.0, \beta = 0.25$) Without Architectural Changes**

The team leader chose `P` on 11 December 2026, confirmed the open items below unchanged, and froze the design the same day (`docs/decisions.md`).

1. **No blocking defect:** Gate collapse is resolved across all 3 seeds, clean accuracy guardrail `H4` is met (−0.06 pp), and all 21 checkpoints (7 models × 3 seeds) are complete, verified, and reproducible on one platform (molab).
2. **Do not tune or redesign on validation:** Tuning the architecture further on seen validation risks overfitting to seen corruptions, invalidates all 21 trained checkpoints, and cannot resolve `H1`/`H3` (which depend on unseen corruptions). Both positive and negative test outcomes are valid, publishable findings under `docs/experiment_plan.md`.
3. **Optional runs (`A1c_concat`, `X_augmix`):** Recommend skipping or running at most 1 single-seed molab job (~1 hour) only if TV3 has spare time before the freeze; the 7-model × 3-seed matrix (`B0, B1, B2, A0, A1, A2, P`) already covers every core ablation and the matched-capacity control `A0`.

### Open Items to Confirm at the Team Freeze Meeting

Before appending the `DESIGN FREEZE` line to `docs/decisions.md` and unlocking `scripts/evaluate.py --split test`:

Confirm the remaining `(proposed)` protocol items in `docs/protocol.md`:
- Primary endpoint = **Unseen-family mean Top-1 Accuracy** (`motion_blur` + `haze`).
- Duplicate exclusion rule (`data/splits/exclusions.csv`, 6 images removed -> 18,900 / 6,296 / 6,298).
- Severity calibration rule §2 (5 / 20 / 40 pp B0 targets for seen; SSIM-matching for unseen). The v2 fingerprint `43fa43b7…cdcd332` is already in `configs/corruptions/eval_suite.yaml` (commit `879eea4`, 9 December).
- Agreement check rule §5.

The test scope is settled: all 21 runs (team leader, 11 December, `docs/decisions.md`).

The full-text checks of `CBCAM` and `IMFF` are done (`docs/novelty_matrix.md`). One paper found on 11 December, MLF2Net_SAGM, was read in full the same day: it gates the same three stages from pooled features, without an agreement signal or corruption tests, so the claim of the paper holds.
