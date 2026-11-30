# TV1 Phase 3: Model Integration, Gate-Collapse Mitigation, and Handoff to TV3

- **Date:** 30 November 2026
- **Owner:** TV1 (Research Lead & Model Architect)
- **Branch:** `tv1/phase3-gate-balance`
- **Plan, Phase 3 (Giai doan 3), TV1:** Integrate RG-MFA with ResNet-18, verify gating weights, and deliver runnable `A1`, `A2`, `P` variants (plus controls `A0`, `A1c`) with unit tests.
- **Scope:** Records the finalized `GatedFusion` initialization/AMP fix and the batch-marginal `gate_balance_loss` integration across `rgmfa/models/fusion.py`, `rgmfa/losses.py`, `rgmfa/engine/trainer.py`, and `configs/base.yaml` to resolve TV3's phase-2 Finding #2 (early gate collapse). All experiments below are CPU software/diagnostic checks only; real RESISC45 GPU validation and final `beta` selection await TV3's 3-epoch GPU check.

---

## 1. Summary of Changes

| File | Owner | What Changed | Why |
| --- | --- | --- | --- |
| `rgmfa/models/fusion.py` | TV1 | Kept the clean `GatedFusion` architecture (`Linear -> GELU -> Linear -> Softmax`, 0 added params, no hard floor / temperature / dropout). Initialized `gate_mlp[-1]` with `weight ~ N(0, 1e-3)` and `bias = 0`. Kept `aux["gates"]` in `float32` and computed weighted sum `z` in `float32` before casting back to `h.dtype`. | Starts gates near `[1/3, 1/3, 1/3]` (max entropy `~1.0986`) while keeping step-0 gradients into `gate_mlp[0]` non-zero; prevents `fp16`/`bf16` simplex rounding drift (`~1e-3`) under AMP. |
| `rgmfa/losses.py` | TV3 (proposed by TV1 for review) | Added `gate_balance_loss(gates) = KL(mean_batch_gate | | Uniform)` in `float32`(`>= 0`). Extended`total_loss(..., gates=None, gate_balance_weight=0.0)` to add `gate_balance_weight * gate_balance_loss(gates)` when `gates is not None` and weight `> 0`, returning`{"ce", "js", "gate_bal"}`. | Prevents global collapse onto `layer4` without forcing every individual sample to `[1/3, 1/3, 1/3]` (preserving input-conditioned adaptivity). Backward-compatible: `gate_balance_weight = 0.0` leaves `B0`/`B1`/`B2`/`A0`/`A1`/`A1c` unchanged. |
| `rgmfa/engine/trainer.py` | TV3 (proposed by TV1 for review) | Read `gate_bal_w = float(t.get("gate_balance_weight", 0.0))` (validate `>= 0` in `_check_cfg`). Captured `out = model(x)` (`logits`, `gates`) in the training loop and passed `gates=gates, gate_balance_weight=gate_bal_w` to `total_loss(...)`. | Connects `gate_balance_loss` into the existing training loop without altering checkpoint format, `param_groups`, or per-epoch validation logging (`gate_l2/l3/l4`, `gate_entropy`, `agreement_*`). |
| `configs/base.yaml` | Shared | Added `train.gate_balance_weight: 0.0`. | Keeps default off for non-gated models while enabling CLI overrides (`--set train.gate_balance_weight=...`). Both `A2_gate.yaml` and `P_rgmfa.yaml` will be set to the same chosen `beta` after TV3's GPU check. |
| `tests/test_models.py`, `tests/test_losses.py` | TV1 / TV3 | Added 15 new CPU/CI unit tests covering YAML config integration, parameter counts, two-view JS + balance loss finite forward/backward under autocast, `NaN`/`Inf` edge cases (`zero`, `1e-6`, `1e4`, `fp16`), near-uniform init, `gate_balance_loss` bounds, and shortcut collapse resistance. | Verifies numerical stability and regression safety on CPU/CI. |

*Untouched:* `rgmfa/metrics.py` and `rgmfa/engine/evaluator.py` (TV4) require no changes.

---

## 2. Parameter Counts (Unchanged)

All experiment configs instantiate directly from `scripts/train.py` and `scripts/run_matrix.py` via `rgmfa.models.build_model`:

| Config | Fusion Key | Total Params | Head Params | Delta vs `B0`/`B2` (`layer4`) |
| --- | --- | ---: | ---: | ---: |
| `B0` / `B1` / `B2` | `layer4` | 11,199,597 | 23,085 | -- |
| `A0` | `layer4_proj` | 11,248,237 | 71,725 | +48,640 (+0.43%) |
| `A1` | `uniform` | 11,298,157 | 121,645 | +98,560 (+0.88%) |
| `A1c` | `concat` | 11,309,677 | 133,165 | +110,080 (+0.98%) |
| `A2` | `gate` | 11,347,824 | 171,312 | +148,227 (+1.32%) |
| `P` (RG-MFA) | `agreement_gate` | 11,348,208 | 171,696 | +148,611 (+1.33%; +384 vs `A2`) |

---

## 3. Diagnostic `beta` Sweep for `gate_balance_loss` (CPU, 150 Steps)

To reproduce TV3's phase-2 Finding #2 (`P` collapsing to `[0.000, 0.001, 0.999]` on epoch 1 with pretrained `IMAGENET1K_V1`) and select candidate `gate_balance_weight` (`beta`) values without a hard gate floor (`min_gate = 0.0`), we ran a matched-seed 150-step diagnostic on `P` (`agreement_gate`) with pretrained `ResNet-18` (`IMAGENET1K_V1`), `AdamW` (`lr_backbone=1e-4`, `lr_head=5e-4`, `wd=1e-4`), batch size `16` per view, two-view seen corruptions (`configs/corruptions/train_seen.yaml`), and `lam = 4.0` on synthetic 45-class structured images.

### Summary at Step 150 (Synthetic Diagnostic, Not Real RESISC45 Metrics)

| `beta` | `ce` | `bal` | `g_clean` (`l2 / l3 / l4`) | `ent` | `std_g` | `\|g_c - g_a\|` | `agr_clean` (`l2 / l3 / l4`) | `agr_std` | Status |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |
| `0.00` | `0.045` | `1.0937` | `[0.000, 0.000, 0.999]` | `0.005` | `0.000` | `0.0000` | `[0.065, 0.163, 0.196]` | `0.095` | Collapsed onto `layer4` (reproduces TV3 Finding #2) |
| `0.10` | `0.047` | `1.0684` | `[0.002, 0.003, 0.995]` | `0.033` | `0.002` | `0.0003` | `[0.077, 0.196, 0.224]` | `0.102` | Still collapsed; `0.10` too weak under AdamW |
| **`0.25`** | **`0.098`** | **`0.3569`** | **`[0.080, 0.210, 0.710]`** | **`0.743`** | **`0.077`** | **`0.0079`** | **`[0.137, 0.424, 0.389]`** | **`0.155`** | **Candidate 1:** dips at step 60 (`ent=0.145`), recovers cleanly; lowest `ce` among non-collapsed runs |
| **`0.50`** | **`0.122`** | **`0.1138`** | **`[0.152, 0.321, 0.526]`** | **`0.901`** | **`0.135`** | **`0.0114`** | **`[0.258, 0.570, 0.501]`** | **`0.167`** | **Candidate 2:** no early dip (`ent=0.732` at step 60); highest per-image adaptivity (`std_g`) and agreement separation |

### Key Takeaways

- **Rule out `0.00` and `0.10`:** Both collapse onto `layer4` (`g4 >= 0.995`, `std_g <= 0.002`).
- **Narrow GPU verification to `0.25` vs `0.50`:** Both prevent collapse, keep gates sample-adaptive (`std_g = 0.077–0.135`, not frozen at `[1/3, 1/3, 1/3]`), and allow `agreement` to move clearly away from `0` (`docs/protocol.md` section 5 check) without needing auxiliary per-layer CE heads (avoiding overlap with Deeply-Supervised Nets in `docs/novelty_matrix.md`).
- **Fair ablation rule:** Whatever `beta` is selected on real validation data must be applied identically to both `A2` (`gate`) and `P` (`agreement_gate`) so `A2` vs `P` isolates the cross-layer agreement signal cleanly.

---

## 4. Software & Numerical Stability Verification (CPU)

Environment: Windows, Python 3.11.9, `pytest 9.2.0`, CPU PyTorch (`data/raw/NWPU-RESISC45` not stored on this CPU machine).

- **Full repository test suite (`pytest -q`):** **160 passed, 1 skipped, 9 subtests passed** in `136.00s` (increased from 145 to 160 via 13 new tests in `tests/test_models.py` + 2 new tests in `tests/test_losses.py`; `pyproject.toml` restricts collection to `testpaths = ["tests"]`; the 1 skipped test requires local RESISC45 images).
- **Verified checks:**
  - All 5 multi-scale YAML configs (`A0`, `A1`, `A1c`, `A2`, `P`) load cleanly via `load_config` -> `build_model` -> `param_groups` with exact parameter counts.
  - Two-view JS + `gate_balance_loss` (`lam = 4.0` and `12.0`, `gate_balance_weight = 0.5`) under CPU `bfloat16` autocast produce finite loss, logits, `float32` simplex gates (`atol = 1e-5`), agreement in `[-1, 1]`, and finite gradients on all trainable parameters.
  - Edge cases (`all_zeros`, `1e-6`, `1e4`, `1e3`, `float16`) in `cross_layer_agreement`, `GatedFusion`, and `gate_balance_loss` produce zero `NaN`/`Inf`.

---

## 5. Handoff Actions for TV3 (GPU Verification Before Full Runs)

> **Done on 30/11 (TV3), with two changes to the plan below; see §6.**
> - **Full train split.** The pilots used the full train split, not 10 %, so they compare directly with the collapsed P pilot.
> - **Gate health, not `gate_entropy`.** β was chosen on gate health from `scripts/gate_health.py`.
>   `gate_entropy` is a mean per-image entropy, and it is highest when every image gets the same uniform gate (that is A1).
>
> Result: **β = 0.25** in both A2 and P.

1. **Review changes in `rgmfa/losses.py`, `rgmfa/engine/trainer.py`, and `configs/base.yaml`** on branch `tv1/phase3-gate-balance`.
2. **Run a quick 3-epoch GPU check on 10% real RESISC45** (`phase2_cpu_runs/` is git-ignored, ~5 min per run on RTX 2050) comparing the two shortlisted candidates (`0.25` vs `0.50`):

   ```powershell
   python scripts/train.py --config configs/experiments/P_rgmfa.yaml --seed 42 --variant bal025 --runs-dir phase2_cpu_runs --set data.train_fraction=0.1 train.epochs=3 data.num_workers=2 train.gate_balance_weight=0.25
   python scripts/train.py --config configs/experiments/P_rgmfa.yaml --seed 42 --variant bal050 --runs-dir phase2_cpu_runs --set data.train_fraction=0.1 train.epochs=3 data.num_workers=2 train.gate_balance_weight=0.5
   ```

3. **Inspect `log.csv` (`val_selection`, `gate_l2/l3/l4`, `gate_entropy`, `agreement_l2/l3/l4`, `agreement_std`):**
   - Pick the smaller `beta` (`0.25` preferred if it stays uncollapsed on real RESISC45; otherwise `0.50`) that keeps `gate_l2`/`gate_l3` active (`gate_entropy ~ 0.60–0.95`), preserves `val_selection`, and moves `agreement_*` away from `0` (`docs/protocol.md` section 5).
4. **Lock the chosen `beta`:** Set identical `train.gate_balance_weight: <beta>` in both `configs/experiments/A2_gate.yaml` and `configs/experiments/P_rgmfa.yaml`, record the decision in `docs/decisions.md`, and proceed with the main Phase-3 pilot matrix.

---

## 6. Review (TV3, 30 November 2026)

Reviewed `7af4ef0` and fixed the findings below on this branch. The approach (balance loss on the batch-mean gate,
near-uniform init, float32 gates) is kept unchanged.

### GPU pilots on real data

Setup:
- 3 epochs, seed 42, full train split, val evaluation with `scripts/evaluate.py`.
- Code at `7af4ef0`, clean tree.
- Gate statistics come from `scripts/gate_health.py` and cover all 10 val conditions.

Two terms in the table:
- **gate_mi** is H(mean gate) − mean H(gate): 0 when every image gets the same gate.
- **Shift** is the largest paired clean-to-corrupted change, half the L1 distance per image.

| Run | Mean gate L2 / L3 / L4 | Max gate > 0.9 | gate_mi | Max shift | Agreement (clean) L2 / L3 / L4 | Selection |
| --- | --- | --- | --- | --- | --- | --- |
| `P_pilot3ep` (no balance, before this branch) | 0 / 0 / 1.00 | 100 % | 0.000 | 0.000 | −0.01 / 0.02 / 0.02 | 92.90 |
| `P_pilot3ep.bal0.25` | 0.16 / 0.22 / 0.62 | 0.1 % | 0.113 | 0.067 | 0.06 / 0.32 / 0.30 | 92.88 |
| `P_pilot3ep.bal0.5` | 0.23 / 0.27 / 0.50 | 2.8 % | 0.185 | 0.070 | 0.05 / 0.32 / 0.32 | 92.72 |
| `A2_pilot3ep.bal0.25` | 0.16 / 0.23 / 0.61 | 3.7 % | 0.138 | 0.066 | (no agreement) | 93.01 |

**What the pilots show:**
- **The fix works on real data.** Every scale stays in use, and the gate differs between images.
- **The gate responds to corruption.** Under corruption it moves weight from layer2/3 to layer4, and the move grows
  with severity: the shift is 0.009 at noise L1 and 0.067 at JPEG L3 for P at β = 0.25.
- **Accuracy is unchanged** against the collapsed pilot. The differences are within the noise of a 3-epoch,
  single-seed pilot.
- **β = 0.25 chosen.** It is the smaller shortlisted value that does not collapse (TV1's rule). β = 0.5 also works.
  The decision is recorded in `docs/decisions.md`, dated 30/11.
- **A2 and P behave almost the same at 3 epochs** (shift 0.066 vs 0.067, gate_mi 0.14 vs 0.11). So far the agreement
  inputs don't change how the gate reacts to corruption. A2 vs P in the full runs is exactly what tests this; it is not
  a reason to change β.
- **These are 3-epoch pilots.** Re-check the full A2 and P runs with
  `python scripts/gate_health.py --run runs/A2_seed42 runs/P_seed42`.

### Findings and fixes

1. **The balance weight was 0 in A2 and P.** As committed, the main runs would still collapse.
   - Fixed: both configs now have `gate_balance_weight: 0.25`.
   - A test checks that A2 and P keep the same value.
2. **`total_loss` dropped the balance term when λ = 0**, because it returned before adding it.
   - Fixed: each term is now added independently, and a test covers the λ = 0 case.
   - `_check_cfg` now rejects a negative weight, a weight > 0 on a model without a gate (B0–B2, A0, A1, A1c), and a
     weight > 0 in single-view training, which has no balance term. §1 described this check, but it did not exist.
3. **The balance term was not logged.**
   - `log.csv` now has a `train_gate_bal` column for A2 and P. It is logged even at weight 0, so a collapsing gate shows
     a value near ln 3 = 1.10. The column is empty for models without a gate.
   - `total_loss` returns `gate_bal: None` for those models.
4. **The β rule used `gate_entropy`.** That column rewards a uniform gate on every image.
   - Replaced by `scripts/gate_health.py`. It reports the mean gate, the share of images with a max gate > 0.9, gate_mi,
     the paired clean-to-corrupted shift per condition, and agreement.
   - The pilots used the full train split, and A2 was checked at the chosen β, so β is not tuned on P alone.
5. **The toy collapse test barely separated fixed from unfixed code.** Without the balance term it reached entropy 0.338
   against the 0.35 threshold.
   - Now the same toy runs at β = 0 and β = 0.25, for both the A2 and the P gate.
   - It requires a clear gap: the layer-4 gate is > 0.99 at β = 0, and < 0.85 with the other scales > 0.05 at β = 0.25.
6. **Nits:** missing end-of-file newlines, an `else` after a `return`, and the wording of the init comment.

`pytest`: 169 passed (161 before this review). The 8 new tests are:
- `total_loss` at λ = 0;
- `_check_cfg` rejections (4 cases);
- A2 and P sharing β;
- `gate_health`;
- the toy test, which now runs for both gates.
