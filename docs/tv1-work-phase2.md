# TV1 Phase 2 Verification & Model Architecture Handoff

- **Date:** 24 November 2026
- **Owner:** TV1 (Research Lead & Model Architect)
- **Base commit:** `origin/master` (`cc897409ce4d778fb3df5ece9ad932964d95a639`)
- **Working branch:** `tv1/models-rgmfa`
- **Scope:** Records the implementation and CPU software verification of the multi-scale model architecture under `rgmfa/models/`. This document verifies software interfaces, parameter counts, and gradient flow only; it does **not** certify training convergence, GPU throughput, or research hypotheses.

---

## 1. Implemented Modules & Experiment Config Coverage

All multi-scale architecture components required by `configs/experiments/*.yaml` have been implemented and connected through `rgmfa.models.build_model`:

| File | Implemented Components | Key Design Details |
| --- | --- | --- |
| `rgmfa/models/backbone.py` | `ResNet18Features` | Explicit forward pass through `conv1`--`layer4` (no forward hooks), returning `{"layer2": [B,128,28,28], "layer3": [B,256,14,14], "layer4": [B,512,7,7]}`. |
| `rgmfa/models/fusion.py` | `ScaleProjector`, `cross_layer_agreement`, `Layer4ProjFusion`, `UniformFusion`, `ConcatFusion`, `GatedFusion` | Applies `GAP -> Linear(C_i, 128) -> LayerNorm(128)`. Computes leave-one-out cosine agreement in `float32` for AMP stability (`mean_incl_self` retained for ablation). `GatedFusion` concatenates `u = [h2; h3; h4 (; a2; a3; a4)]` into `Linear -> GELU -> Linear -> Softmax` on the 3-scale simplex. |
| `rgmfa/models/multiscale.py` | `build_fusion`, `MultiScaleClassifier` | Unified forward contract returning `{"logits": [B, 45], "gates": [B, 3] &#124; None, "agreement": [B, 3] &#124; None}`. Preserves `self.backbone`, `self.projector`, `self.fusion`, and `self.classifier` naming for `param_groups`. For `layer4_proj` (`A0`), `ScaleProjector` instantiates only the `layer4` branch so no dead projection parameters remain. |

**Supported experiment configs (`FUSIONS`):**

- `B0`, `B1`, `B2` (`fusion: layer4`): Existing `ResNet18Classifier` baseline (TV3).
- `A0` (`fusion: layer4_proj`): Matched `layer4` projection control (`layer4` only).
- `A1` (`fusion: uniform`): Uniform average `(h2 + h3 + h4) / 3`.
- `A1c` (`fusion: concat`): Static concatenation `[h2; h3; h4]` (`384`-d).
- `A2` (`fusion: gate`): Input-conditioned MLP gate without agreement (`384 -> 128 -> 3`, `GELU`).
- `P` (`fusion: agreement_gate`): Agreement-conditioned MLP gate (`387 -> 128 -> 3`, `GELU`).

---

## 2. Parameter Count Verification

Measured with `num_classes=45`, `latent_dim=128`, `gate_hidden=128`, and `agreement="leave_one_out"` (shared ResNet-18 backbone = `11,176,512` parameters):

```powershell
python -c "
from rgmfa.models import FUSIONS, build_model
for f in FUSIONS:
    m = build_model({'fusion': f, 'weights': None, 'latent_dim': 128, 'gate_hidden': 128, 'agreement': 'leave_one_out'}, 45)
    total = sum(p.numel() for p in m.parameters())
    head = sum(p.numel() for n, p in m.named_parameters() if not n.startswith('backbone.'))
    print(f'{f:15s}  total={total:,}  head={head:,}')
"
```

| Config | Fusion Key | Total Params | Head Params | Delta vs. `layer4` |
| --- | --- | ---: | ---: | ---: |
| `B0` / `B1` / `B2` | `layer4` | 11,199,597 | 23,085 | -- |
| `A0` | `layer4_proj` | 11,248,237 | 71,725 | +48,640 (+0.43%) |
| `A1` | `uniform` | 11,298,157 | 121,645 | +98,560 (+0.88%) |
| `A1c` | `concat` | 11,309,677 | 133,165 | +110,080 (+0.98%) |
| `A2` | `gate` | 11,347,824 | 171,312 | +148,227 (+1.32%) |
| `P` (RG-MFA) | `agreement_gate` | 11,348,208 | 171,696 | +148,611 (+1.33%) |

- `P` (`agreement_gate`) adds exactly **+384 parameters** ($3 \times 128$) over `A2` (`gate`) for the three leave-one-out agreement inputs `(a2, a3, a4)`.

---

## 3. Verification Commands & Observed Results

### 3.1 Focused TV1 Model Unit Tests

```powershell
pytest tests/test_models.py -v
```

- **Result:** **14 passed** in `12.55s` (`Python 3.11.9`, `pytest 9.2.0`, `torch 2.15.0+cpu`, Windows).
- **Verified checks:**
  - `test_logits_shape`: `[2, 45]` output shape and finiteness for `layer4`, `layer4_proj`, `uniform`, `concat`, `gate`, `agreement_gate`.
  - `test_gates_on_simplex`: Non-negativity and sum-to-one simplex constraints for `gate` and `agreement_gate`.
  - `test_gradients_reach_fusion_and_backbone`: Non-zero finite gradients reaching both fusion/head and backbone parameters across all tested fusions.
  - `test_agreement_leave_one_out`: Leave-one-out cosine agreement behavior in `cross_layer_agreement`.

### 3.2 Full Repository Test Suite

```powershell
pytest -v
```

- **Result:** **95 passed, 4 failed, 1 skipped, 9 subtests passed** in `22.47s`.
- All 4 remaining failures are pre-existing `NotImplementedError` stubs outside TV1 scope (owned by TV3 in `rgmfa/losses.py`):
  - `tests/test_losses.py::test_js_zero_for_identical_predictions`
  - `tests/test_losses.py::test_js_nonnegative_bounded_symmetric`
  - `tests/test_losses.py::test_js_finite_for_extreme_and_half_precision_logits`
  - `tests/test_losses.py::test_lambda_zero_equals_ce`

### 3.3 Baseline Environment Smoke Check (Local CPU Machine)

```powershell
python scripts/smoke_test.py
```

- **Result:** **13/14 checks passed** (`torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, 4 CPU cores, commit `cc897409ce4d778fb3df5ece9ad932964d95a639`).
- **Expected non-CUDA failure:** `FAIL  CUDA available [CPU only]`; GPU throughput benchmark skipped.
- **Passing sanity checks:**
  - ResNet-18 baseline parameter count (`11,199,597`), `Linear(512, 45)` head, and `IMAGENET1K_V1` weights loading.
  - One mini-batch forward/backward/step (`logits` shape `[8, 45]`, initial loss `4.155` near $\ln(45) \approx 3.81$, finite non-zero gradients, updated weights, `param_groups` LR `backbone=1e-4` / `head=5e-4`).
  - 60-step single-batch overfit converged cleanly (`3.9221 -> 0.0009`).
- **Artifact note:** Local `results/env/smoke_cpu.json` is an environment scratch output and is **not** committed (the team's GPU baseline record remains `results/env/smoke_nvidia_geforce_rtx_2050.json`).

---

## 4. Handoff Notes & Next TV1 Deliverables

- **For TV3 (`rgmfa/losses.py`, `rgmfa/engine/trainer.py`):** All model variants (`A0`, `A1`, `A1c`, `A2`, `P`) instantiate cleanly via `build_model(cfg["model"], num_classes=45)`, expose `backbone.*` vs. head parameters cleanly for `param_groups`, and return `gates` and `agreement` tensors for per-epoch logging (mean and entropy to diagnose gate collapse).
- **For TV4 (`rgmfa/engine/evaluator.py`, `scripts/benchmark_efficiency.py`):** Forward output keys match the evaluator contract (`logits`, optional `gates` and `agreement` with shape `[B, 3]`).
- **Next TV1 tasks:**
  1. Complete full-text verification for `docs/novelty_matrix.md` and update `paper/references.bib`.
  2. Draft `paper/sections/01_introduction.tex`, `02_related_work.tex`, and the architecture section of `03_method.tex` (with updated architecture diagram reflecting leave-one-out agreement and `GELU` activation).
  3. Participate in validation pilot analysis (`B2` / `A0` / `A1` / `A1c` / `A2` / `P`) and gate-collapse diagnostics prior to `DESIGN FREEZE`.

---

## 5. Review fixes (26 November 2026)

- **Stray import removed:** `backbone.py` no longer has `from turtle import forward`, an unused editor auto-import that loaded
  the Tk GUI toolkit on every model build and failed on Python builds without Tk.
- **Naming convention made explicit and enforced:** parameters are `backbone.*`, `projector.*`, `fusion.*` or `classifier.*`.
  `trainer.param_groups` now refuses any other prefix. `tests/test_models.py` checks that the projector receives gradients
  and that every parameter lands in a learning-rate group, for all six fusions.
- **Agreement design note:** h2, h3 and h4 come from separately initialised projections, so a_i is ≈0 at initialisation
  (measured −0.05 to 0.07). The gate in A2 already sees [h2; h3; h4], so P adds an explicit cue, not new information.
  `docs/protocol.md` §5 now says to check that the trained agreement distribution has moved away from 0 before reading
  A2 vs P. `paper/sections/03_method.tex` asks for this framing.
- **Novelty matrix:** the indentation that made GitHub render the file as a code block is removed. MDC-MobileNetV3 was verified
  from its full text. REOBench, Mei et al. (AID-NN) and Mehra et al. were added. **IMFF and CBCAM (Sensors 2026, cosine-similarity
  cross-attention) still need a reader with browser or library access before the novelty claim is written.**
- **Integration (merged with master `267e388`):** all model tests pass. A P checkpoint goes through TV4's evaluator with gates and
  agreement saved. Two-view batch 32+32 with AMP on an RTX 2050 runs at 349 img/s (P) vs 353 img/s (B-baseline), peak 0.97 GiB.
