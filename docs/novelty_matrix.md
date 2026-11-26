# Novelty matrix (owner: TV1)

Fill from the **full text**, not abstracts. The contribution is defensible only where every row differs from RG-MFA in at least one column that matters to the claim.

**Status, 26 Nov 2026.** Every row added on this date says how it was checked: *full text*, *abstract only*, or *not read* (with the reason).
Two closely related papers could not be read automatically and still need a person with browser or library access: **IMFF** and **CBCAM**.
Do not write the novelty claim until both are checked.

| Work | Multi-depth features | Input-conditioned weights | Cross-scale agreement signal | Corruption-robustness eval | Remote sensing | How RG-MFA differs |
| --- | --- | --- | --- | --- | --- | --- |
| **RG-MFA (ours)** | yes (`layer2/3/4` GAP -> 128-d LayerNorm) | yes (MLP + softmax gate on simplex) | yes (leave-one-out cosine $a_i$ fed to gate) | yes (seen + held-out unseen families) | yes (RESISC45) | Reference design: isolates whether explicit cross-layer agreement improves adaptive multi-scale fusion under unseen corruptions (`A2` vs `P`). |
| FPN (Lin et al., CVPR 2017) | yes | no (static top-down addition) | no | no | no | FPN fuses pyramid maps spatially with fixed 1x1 lateral + additive connections for dense detection; RG-MFA pools depth features to 128-d and applies sample-adaptive agreement-conditioned simplex gating for robust classification. |
| SKNet (Li et al., CVPR 2019) | no (kernel sizes, same depth) | yes (softmax over branches) | no | no | no | SKNet selects receptive-field branches within the same layer depth without a cross-scale agreement signal or corruption-robustness benchmark; RG-MFA gates across backbone depths (`layer2`–`layer4`) using explicit leave-one-out agreement $a_i$. |
| Attentional Feature Fusion (Dai et al., WACV 2021) | yes | yes (MS-CAM spatial/channel mask) | no | no | no | AFF/iAFF computes local+global channel attention weights for pairwise feature fusion on clean vision tasks without an explicit cross-layer consistency/agreement score; RG-MFA fuses 3 depths jointly on a simplex with $a_i$ and isolates `A2` vs `P` under unseen RS corruptions. |
| Deeply-Supervised Nets (Lee et al., AISTATS 2015) | per-layer heads | no | no | no | no | DSN attaches auxiliary classifiers to intermediate layers as a training regularizer while keeping standard inference; RG-MFA uses a single unified classifier over dynamically gated multi-depth features and tests corruption robustness. |
| ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | — | — | — | benchmark | no | Benchmark protocol on natural images (15 corruptions, mCE), not a fusion architecture; RG-MFA adapts deterministic corruption evaluation to RESISC45 with explicit seen/unseen family separation (custom suite, not mCE). |
| AugMix (Hendrycks et al., ICLR 2020) | no | no | prediction consistency (JS) | yes | no | AugMix operates at the input/loss level (stochastic augmentation chains + JS loss on final logits) using a standard single-scale head; RG-MFA keeps two-view JS training as baseline `B2` (and the AugMix control `X`) and tests whether agreement-gated multi-depth fusion adds robustness on top. |
| BN adaptation (Schneider et al., NeurIPS 2020) | no | test-time BN statistics | no | yes | no | Modifies test-time BatchNorm statistics across batches to counter covariate shift without changing the architecture; RG-MFA is single-image, feed-forward, keeps fixed eval BN, and adapts per-sample scale weights via cross-layer agreement. |
| MDC-MobileNetV3 (Liu et al., *Sensors* 26(13):4174, 2026, doi:10.3390/s26134174), plan [14]. *Full text (PMC), Sec. 1–5.3* | **no**: four parallel branches (3×3, 3×3, large-kernel conv, max-pool) on the same final 7×7×960 MobileNetV3-Large map (Sec. 3.3) | **yes**: "Dynamic Feature Weighted Fusion" is channel attention, w = σ(W2·δ(W1·GAP(F))), F ⊙ w (Eqs. 9–11, Sec. 3.4) | no | **no**: "robustness" refers to augmentation (Sec. 5.3); no noise, blur or shift experiments | yes: UC Merced, WHU-RS19, AID, NWPU-RESISC45, CLRS, PatternNet; random 80/20 split | Fuses receptive fields at one depth with SE-style channel weights; no cross-depth agreement and no corruption evaluation. It already uses input-conditioned fusion weights on RS scenes, so **do not claim dynamic/input-conditioned weighting as new**. |
| IMFF (Yuan et al., *Expert Syst. Appl.* 296(C):129163, 2026, doi:10.1016/j.eswa.2025.129163), plan [13]. *Not read: ScienceDirect paywall; automated access refused (HTTP 403)* | multi-level fusion (title) | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED | yes | Search-index summary only (not a source to cite): dual-space framework combining multi-level feature fusion with boundary-aware learning and entropy-guided localisation. **TODO (library access): read Sec. 3–4** for static vs. input-conditioned weights, any inter-level consistency term, and any corruption tests. |
| CBCAM: "Fusing Geometric and Semantic Features via Cosine Similarity Cross-Attention for RS Scene Classification" (*Sensors* 26(5):1613, 2026, doi:10.3390/s26051613). *Not read: MDPI returns 403 and PMC a browser check* | NOT VERIFIED | NOT VERIFIED | NOT VERIFIED (title: cosine-similarity cross-attention) | NOT VERIFIED | yes | **Closest threat to the agreement column. Read before writing the claim.** A search-index summary (not a source to cite) mentions softmax over cosine similarities between shallow and high-level features and "residual gating". Check whether cosine similarity is token-level cross-attention, which would differ from our per-image cross-depth agreement fed to a simplex gate, or a per-level agreement weight. |
| REOBench (Li et al., NeurIPS 2025 Datasets & Benchmarks, arXiv:2505.16793). *Abstract + parts of body* | — | — | — | **yes**: 12 corruption types × 5 severities, including haze, Gaussian noise, motion blur, cloud and geometric | yes: scene classification on **AID** only | Benchmark of Earth-observation foundation models with a linear head; proposes no architecture and describes no held-out-family split. Its suite includes our unseen families (motion blur, haze). **Do not claim the first corruption benchmark for RS scene classification.** |
| Mei et al., "A Comprehensive Study on the Robustness of Image Classification and Object Detection in Remote Sensing" (arXiv:2306.12111, 2023; journal version doi:10.34133/remotesensing.0219, not read). *Abstract + parts of body* | — | — | — | **yes**: AID-NN = AID with 7 natural noises (Gaussian, Poisson, salt-and-pepper, random, rain, snow, fog) × 5 intensities; AID-AN adversarial | yes: AID | Benchmark and survey of CNNs (ResNet-18 to 152, DenseNet, MobileNet, …) and ViT/Swin; proposes no architecture. A held-out-family protocol was not found in the part read. |
| Mehra et al., "Understanding the Robustness of Multi-Exit Models under Common Corruptions" (arXiv:2212.01562, 2022). *Abstract + Sec. 3* | per-exit classifiers | no | prediction agreement across exits, used only as an early-exit criterion | yes: common corruptions | no | Supporting evidence for our premise: "the lack of calibration increases the inconsistency in the predictions of the model across exits" under corruption. It does not use agreement to weight or fuse features (its remedy is AugMix training). |

## Searches run (26 Nov 2026)

| Query (web search) | Outcome |
| --- | --- |
| `remote sensing scene classification robustness common corruptions benchmark NWPU-RESISC45 AID noise blur`, `… ImageNet-C style corrupted AID UC Merced NWPU`, `benchmarking robustness remote sensing image classification models to image corruptions` | REOBench and Mei et al. (AID-NN), both on AID. No corruption benchmark on NWPU-RESISC45 found. Adversarial, inpainting and label-noise work on RS exists but is a different setting. |
| `multi-layer feature fusion gate weighted by cross-layer agreement consistency`, `gating multi-level CNN features by agreement between intermediate layers`, `cross-layer cosine similarity agreement … remote sensing scene classification` | No method found that feeds a per-image cross-depth agreement score to a fusion gate. Closest: CBCAM (not read, see table), multimodal agreement-weighted fusion (across modalities, not depths) and learned multi-level re-weighting without an agreement signal. |
| `multi-exit network agreement between intermediate classifiers robustness to distribution shift corruptions` | Mehra et al. 2022 (in table): disagreement across exits grows under corruption. |

Web search is not a full literature review. Repeat the agreement query on Google Scholar and Semantic Scholar (also `inter-layer disagreement`,
`cross-depth consistency fusion`) before the paper is submitted.

## Full-text verification checklist (before Design Freeze)

1. **IMFF (Yuan et al., 2026):** `https://www.sciencedirect.com/science/article/pii/S0957417425027800`. **Open:** needs library access; inspect Sec. 3 (fusion equations) and Sec. 4 (datasets, any noise/blur tests).
2. **MDC-MobileNetV3 (Liu et al., 2026):** `https://www.mdpi.com/1424-8220/26/13/4174`. **Done (26 Nov):** full text read up to Sec. 5.3 (see table).
3. **CBCAM (Sensors 2026, 26(5):1613):** `https://doi.org/10.3390/s26051613`. **Open:** read in a browser; decide whether its cosine-similarity mechanism overlaps the agreement claim.
4. **Searches:** **Done (26 Nov)** with web search (table above). Repeat on Scholar before submission.

## What the evidence allows us to claim (so far)

- **Not new:** input-conditioned weighting of multi-scale features (SKNet, AFF, MDC-MobileNetV3), and corruption-robustness benchmarking of RS scene classifiers (REOBench, Mei et al.).
- **Possibly new, pending IMFF and CBCAM:** feeding a per-image *cross-depth agreement* score to the fusion gate, evaluated with corruption families *held out* from training and selection, on NWPU-RESISC45.
- **Safest framing either way:** an empirical question. Does an explicit agreement cue help a learned gate (`A2` vs `P`) under unseen corruptions?
  The gate in A2 already sees [h2; h3; h4], so agreement adds an inductive bias, not new information (protocol §5, agreement check).

If a published method already gates scales by cross-layer agreement, narrow the claim to the
**evaluation finding** (does agreement help under unseen corruptions on RESISC45?) instead of the architecture.
