    # Novelty matrix (owner: TV1)

    Fill from the **full text**, not abstracts. The contribution is defensible only where every row differs from RG-MFA in at least one column that matters to the claim.

    | Work | Multi-depth features | Input-conditioned weights | Cross-scale agreement signal | Corruption-robustness eval | Remote sensing | How RG-MFA differs |
    | --- | --- | --- | --- | --- | --- | --- |
    | **RG-MFA (ours)** | yes (`layer2/3/4` GAP -> 128-d LayerNorm) | yes (MLP + softmax gate on simplex) | yes (leave-one-out cosine $a_i$ fed to gate) | yes (seen + held-out unseen families) | yes (RESISC45) | Reference design: isolates whether explicit cross-layer agreement improves adaptive multi-scale fusion under unseen corruptions (`A2` vs `P`). |
    | FPN (Lin et al., CVPR 2017) | yes | no (static top-down addition) | no | no | no | FPN fuses pyramid maps spatially with fixed 1x1 lateral + additive connections for dense detection; RG-MFA pools depth features to 128-d and applies sample-adaptive agreement-conditioned simplex gating for robust classification. |
    | SKNet (Li et al., CVPR 2019) | no (kernel sizes, same depth) | yes (softmax over branches) | no | no | no | SKNet selects receptive-field branches within the same layer depth without a cross-scale agreement signal or corruption-robustness benchmark; RG-MFA gates across backbone depths (`layer2`–`layer4`) using explicit leave-one-out agreement $a_i$. |
    | Attentional Feature Fusion (Dai et al., WACV 2021) | yes | yes (MS-CAM spatial/channel mask) | no | no | no | AFF/iAFF computes local+global channel attention weights for pairwise feature fusion on clean vision tasks without an explicit cross-layer consistency/agreement score; RG-MFA fuses 3 depths jointly on a simplex with $a_i$ and isolates `A2` vs `P` under unseen RS corruptions. |
    | Deeply-Supervised Nets (Lee et al., AISTATS 2015) | per-layer heads | no | no | no | no | DSN attaches auxiliary classifiers to intermediate layers as a training regularizer while keeping standard inference; RG-MFA uses a single unified classifier over dynamically gated multi-depth features and tests corruption robustness. |
    | ImageNet-C (Hendrycks & Dietterich, ICLR 2019) | — | — | — | benchmark | no | Benchmark protocol on natural images (15 corruptions, mCE), not a fusion architecture; RG-MFA adapts deterministic corruption evaluation to RESISC45 with explicit seen/unseen family separation (custom suite, not mCE). |
    | AugMix (Hendrycks et al., ICLR 2020) | no | no | prediction consistency (JS) | yes | no | AugMix operates at the input/loss level (stochastic augmentation chains + JS loss on final logits) using a standard single-scale head; RG-MFA keeps two-view JS training as baseline `B2` (and `X_augmix` control) and tests whether agreement-gated multi-depth fusion adds robustness on top. |
    | BN adaptation (Schneider et al., NeurIPS 2020) | no | test-time BN statistics | no | yes | no | Modifies test-time BatchNorm statistics across batches to counter covariate shift without changing the architecture; RG-MFA is single-image, feed-forward, keeps fixed eval BN, and adapts per-sample scale weights via cross-layer agreement. |
    | IMFF (Yuan et al., 2026), plan [13] | VERIFY FULL TEXT (likely yes) | VERIFY FULL TEXT (check if static or dynamic) | VERIFY FULL TEXT | VERIFY FULL TEXT (likely no) | yes | **TODO (verify PDF):** Check whether IMFF uses static or input-conditioned fusion weights, whether any cross-layer consistency/agreement term exists, and whether it evaluates under synthetic/unseen corruptions. |
    | MDC-MobileNetV3 (Liu et al., 2026), plan [14] | VERIFY FULL TEXT (likely yes) | VERIFY FULL TEXT (dynamic fusion / attention) | VERIFY FULL TEXT | VERIFY FULL TEXT (likely no) | yes | **TODO (verify PDF):** Because it already uses dynamic weighted fusion + attention for aerial scenes, do NOT claim dynamic gating is novel; verify whether it computes explicit inter-layer agreement or tests corruption robustness. |
    | _search: RS scene-classification corruption benchmarks_ | TODO | TODO | TODO | yes (benchmark) | yes | **TODO:** Run search queries below; add 1–2 published RS corruption benchmarks (e.g., corrupted RESISC45/AID/UC Merced studies) and contrast our seen/unseen split protocol. |
    | _search: gating by inter-layer consistency / agreement_ | TODO | TODO | yes | TODO | TODO | **TODO:** Run search queries below; if an existing method already gates scales by inter-layer agreement, narrow the paper's claim to the **empirical evaluation finding** (`A2` vs `P` under unseen RESISC45 corruptions). |

    ## Full-text verification checklist (before Design Freeze)

    1. **IMFF (Yuan et al., 2026):** `https://www.sciencedirect.com/science/article/pii/S0957417425027800` — inspect Section 3 (fusion equations) & Section 4 (datasets, any noise/blur tests).
    2. **MDC-MobileNetV3 (Liu et al., 2026):** `https://www.mdpi.com/1424-8220/26/13/4174` — inspect dynamic weighting module & whether corruption robustness is evaluated.
    3. **Search strings to run (Google Scholar / Semantic Scholar):**
    - `remote sensing scene classification common corruptions robustness benchmark`
    - `NWPU-RESISC45 corruption` / `AID corrupted` / `UC Merced noise blur robustness`
    - `multi-level feature fusion gating remote sensing scene classification`
    - `cross-layer agreement` / `inter-layer consistency` `feature fusion` `robustness`

If a published method already gates scales by cross-layer agreement, narrow the claim to the
**evaluation finding** (does agreement help under unseen corruptions on RESISC45?) instead of the architecture.
