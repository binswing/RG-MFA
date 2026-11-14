# Novelty matrix (owner: TV1)

Fill from the **full text**, not abstracts. The contribution is defensible only where every row differs from RG-MFA in at least one column that matters to the claim.

| Work | Multi-depth features | Input-conditioned weights | Cross-scale agreement signal | Corruption-robustness eval | Remote sensing | How RG-MFA differs |
|---|---|---|---|---|---|---|
| FPN (Lin et al., CVPR 2017) | yes | no (static) | no | no | no | |
| SKNet (Li et al., CVPR 2019) | no (kernel sizes, same depth) | yes (softmax over branches) | no | no | no | |
| Attentional Feature Fusion (Dai et al., WACV 2021) | yes | yes | no | no | no | |
| Deeply-Supervised Nets (Lee et al., AISTATS 2015) | per-layer heads | no | no | no | no | |
| ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | — | — | — | benchmark | no | |
| AugMix (Hendrycks et al., ICLR 2020) | no | no | prediction consistency (JS) | yes | no | |
| BN adaptation (Schneider et al., NeurIPS 2020) | no | test-time BN statistics | no | yes | no | |
| IMFF (Yuan et al., 2026), from plan [13] | TODO | TODO | TODO | TODO | yes | |
| MDC-MobileNetV3 (Liu et al., 2026), from plan [14] | TODO | TODO | TODO | TODO | yes | |
| _search: RS scene-classification corruption benchmarks_ | | | | | | |
| _search: gating by inter-layer consistency / agreement_ | | | | | | |

Search strings to run (Google Scholar / Semantic Scholar):
- `remote sensing scene classification common corruptions robustness benchmark`
- `NWPU-RESISC45 corruption` / `AID corrupted` / `UC Merced noise blur robustness`
- `multi-level feature fusion gating remote sensing scene classification`
- `cross-layer agreement` / `inter-layer consistency` `feature fusion` `robustness`

If a published method already gates scales by cross-layer agreement, narrow the claim to the
**evaluation finding** (does agreement help under unseen corruptions on RESISC45?) instead of the architecture.
