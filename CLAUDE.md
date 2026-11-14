# RG-MFA: project context for Claude

Robust 45-class aerial scene classification on NWPU-RESISC45 under synthetic corruptions, with ResNet-18 plus
an agreement-gated multi-scale head ("RG-MFA" is a working title). This is the CO3133 group project: 4 members,
an LNCS paper in English, and a reproducible codebase. The README covers layout and commands, and `docs/protocol.md`
the pre-registered evaluation rules. Read them before changing protocol-related code.

## Team, ownership, branches
| Role | Owns |
|---|---|
| TV1 Research lead / model | `rgmfa/models/{fusion,multiscale}.py`, `docs/novelty_matrix.md` |
| **TV2 Dataset & corruption** | `rgmfa/data/*`, `scripts/{download_data,verify_data,prepare_splits,audit_dataset,preview_corruptions}.py`, `data/`, `configs/corruptions/` |
| TV3 Training / baseline | `rgmfa/models/{backbone,baseline}.py`, `rgmfa/losses.py`, `rgmfa/engine/trainer.py`, `rgmfa/utils/*`, env |
| TV4 Evaluation / paper | `rgmfa/metrics.py`, `rgmfa/engine/evaluator.py`, `scripts/{evaluate,aggregate_results,stats}.py`, `paper/` |

- `master` is still the scaffold. **The integration base is `origin/tv3/phase1-env-baseline`** (TV3 phase 1 plus TV4's merged PR #1).
  Feature branches: `tvN/phaseK-<topic>`, branched from the integration base. Changes to `rgmfa/{data,models,engine}` need a review from another member.
- Revised schedule (plan doc, part 2): P1 08–11/11 setup · P2 12–15/11 modules · P3 16–20/11 integration/pilot ·
  P4 21–24/11 ablation, **design freeze 24/11** · P5 25–27/11 final runs · P6 28–29/11 paper · 30/11 hand-off. Official deadline 13/12/2026.

## Environment
- Windows 11, local GPU RTX 4050 Laptop (6 GB). Local `.venv` is Python 3.13 + torch 2.14.1+cu130.
  The team reference (TV3, `requirements-lock.txt`) is Python 3.14 + torch 2.14.1+**cu126**.
- Run things with `.venv/Scripts/python.exe` from the repo root, e.g. `.venv/Scripts/python.exe -m pytest -q`.
- DataLoader workers use spawn: keep everything a dataset holds picklable (no lambdas), and keep scripts under `if __name__ == "__main__":`.

## Hard rules (protocol)
- The test split is used once, after a `DESIGN FREEZE:` row in `docs/decisions.md`, and every access is logged in `docs/protocol.md` §6.
- Unseen corruption families (`motion_blur`, `haze`) are never used for training, selection or tuning, and are not evaluated before the freeze.
- Corruption randomness only comes from `corruptions.rng_for(image_id, family, level, seed)` (sha256-keyed). Never Python `hash()`, never global RNGs for eval.
- Nothing is fit on data: normalisation uses fixed ImageNet mean/std.
- Never invent results. Tables stay empty until real runs exist.

## Data-layer contract (what other members code against)
- Image ID = `"<class>/<class>_<nnn>.jpg"`. Labels are line indices of `data/splits/classes.txt` (45 sorted names).
- `data/splits/{train,val,test}.txt` are sorted, LF, one ID per line, with **18,900 / 6,296 / 6,298** images.
  These are TorchGeo's lists minus `exclusions.csv` (6 cross-split duplicates; the later-split member is dropped, train never changes).
  `manifest.csv` = `image_id,class,split,sha256,phash` over all 31,500 images (`split=excluded` for the six).
  `SHA256SUMS` covers the six files. **Data version = sha256(manifest.csv) = `8623eb00…a31e`**, which `runlog` logs. `.gitattributes` forces LF.
  Never hard-code 6,300: read the lists.
- Consistency across machines: raw images are read-only and come only from the pinned TorchGeo source (`scripts/download_data.py`).
  `data/splits/` comes from git, and only TV2 regenerates it. `scripts/verify_data.py` checks a machine, and `RESISC45` refuses split files
  that don't match `SHA256SUMS`. Changing the data means updating `exclusions.csv`, then running prepare_splits, audit and verify,
  then committing along with a decisions.md entry.
- `RESISC45(root, split, ...)` item: `{"image": float[3,224,224] (ImageNet-normalised), "label": int, "image_id": str}`, plus `"image_aug"` when `two_view=True`.
- Pipeline: decode → resize 256→224 (PIL bilinear, no crop) → [train: hflip/vflip/rot90] → [corruption, uint8 in/out] → normalise.
  The corrupted view shares the clean view's geometry.
- Eval conditions use `level_idx` 0,1,2 (paper L1–L3 = idx+1), and clean is `("clean", -1)`, which matches TV4's evaluator.
  `condition_datasets(...)` returns `{(family, level_idx): dataset}` for `evaluate_model`. It is seen-only unless unseen is requested explicitly.

## TV2 status (update when something changes)
**Phase 1 (Giai đoạn 1): done on 2026-11-14.** Branch `tv2/phase1-data` is based on the integration base and was
pushed to `origin/tv2/phase1-data` on 2026-11-15. **No PR yet**: open one into `tv3/phase1-env-baseline` when the user asks.
- [x] Data from the TorchGeo mirror; zip + split lists match TorchGeo's SHA256 (`data/README.md` has the hashes).
- [x] `data/splits/` built with `scripts/prepare_splits.py`. `--check` rebuild is byte-identical. manifest sha256 `98711fa6…488e`.
- [x] Audit (`scripts/audit_dataset.py` → `results/tables/dataset_audit.md`): 31,500 images, 45×700, 0 decode failures,
      all 256×256 RGB JPEG. The split is **not class-stratified** (test 115–169 per class). 8 exact + 2 near duplicate pairs,
      4 of them cross-split (3 val + 1 test images affected, all same label). All source JPEGs are quality ≈75.
- [x] `dataset.py` (`RESISC45`, `build_train_dataset`, `condition_datasets`), `transforms.py` (`ImageTransform`).
- [x] `corruptions.py`: all 5 families, `EvalSuite`, `FixedCorruption`, `RandomSeenCorruption` (refuses unseen families).
      Suite v1 fingerprint `6e865bd0…9697` is identical across processes and OpenCV thread counts. It is **not written** to the yaml yet (that happens at the freeze).
- [x] `scripts/preview_corruptions.py` → `results/tables/corruption_calibration.csv`, `results/figures/corruption_preview.png`.
- [x] Tests: `tests/test_data_pipeline.py` (synthetic, CI-safe) plus split/real-data checks in `tests/test_dataset.py`. All 41 TV2 tests pass.
      The 16 remaining suite failures are TV1/TV3 `NotImplementedError` stubs (losses, fusion heads).
- [x] Real DataLoader (B2 two-view, 4 spawn workers): ~409 img/s. `evaluate_model` accepts `condition_datasets` loaders.

Follow-up (2026-11-15, second commit on `tv2/phase1-data`): **duplicate handling = drop the val/test copy** (the user chose this).
The duplicate search now covers all 8 flips/rotations, which found 2 rotated copies that the plain pHash missed. MAE threshold is 10.
6 images are excluded (4 val, 2 test). See `data/splits/exclusions.csv`, protocol §1 and decisions.md.
Added `scripts/download_data.py` and `scripts/verify_data.py`, plus the `SHA256SUMS` guard in `RESISC45`. A fresh extraction of the pinned zip
passes verify_data, and the `prepare_splits --check` rebuild is identical. 45 TV2 tests pass.

**Open for the 20/11 review (bring the evidence, don't decide alone):**
1. The team should confirm the duplicate rule. It is already applied, and the 20/11 review is before any results exist.
2. JPEG severities are too mild compared with the other families. q=80 lies above the source q≈75, and SSIM is 0.96/0.93/0.86 against blur's
   0.94/0.78/0.66. Candidate levels are around q=[60,30,10]. Calibrate with B0 val accuracy per condition (protocol §2) once B0 exists.
3. Haze v1 is a uniform veil (pure contrast loss). Options: a spatially varying plasma-fractal haze and/or a different-type unseen
   family (pixelate/contrast), as the yaml comment suggests. Decide before the freeze and bump the suite `version` if it changes.

**Phase 2 (12–15/11) TV2 next:** finalise the severities above, write the parameter table for the paper, verify
seed determinism on a teammate's machine (compare the fingerprint), and support the TV3 B0 run with the real loaders.
