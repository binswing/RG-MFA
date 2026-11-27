"""Corruption parameter table (bang thong so nhieu) for the protocol and the paper, generated from the configs.

Reads configs/corruptions/{eval_suite,train_seen}.yaml, the PSNR/SSIM calibration written by
scripts/preview_corruptions.py and, if present, B0's val accuracy at the suite levels written by
scripts/calibrate_severity.py --suite-levels. Writes the same table in three formats, so the text in
docs/ and paper/ never drifts from the yaml:

    results/tables/corruption_parameters.csv   one row per family (parameters + calibration evidence)
    results/tables/corruption_parameters.md    parameter table, evidence table, library versions
    results/tables/corruption_parameters.tex   LNCS/booktabs table for the Experimental Setup section

Refuses to write when the calibration CSVs were produced with other levels than the yaml's (stale evidence).
--check writes nothing and fails when the committed tables differ from what the configs and evidence give now
(the library-version lines of the .md are machine-specific and not compared). tests/test_data_pipeline.py runs it in CI.

Owner: TV2.  Usage:
    python scripts/corruption_table.py
    python scripts/corruption_table.py --check
"""
import argparse
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.data.corruptions import EvalSuite, RandomSeenCorruption   # noqa: E402
from rgmfa.data.dataset import resolve_path                          # noqa: E402

# How each family is implemented (keep in sync with the rgmfa/data/corruptions.py docstring).
IMPL = {
    "gaussian_noise": ("sigma", "std. dev. on [0,1] RGB",
                       "x + sigma*N(0,1) per pixel and channel (float32), clip to [0,1], round to uint8",
                       "NumPy (PCG64)"),
    "gaussian_blur": ("sigma", "pixels",
                      "isotropic Gaussian, kernel 2*ceil(3*sigma)+1, reflect-101 border",
                      "OpenCV GaussianBlur"),
    "jpeg": ("quality", "JPEG quality 1-100",
             "encode + decode, 4:2:0 chroma subsampling, no optimisation",
             "Pillow (libjpeg-turbo)"),
    "motion_blur": ("kernel", "PSF length in pixels",
                    "anti-aliased linear PSF, angle ~ U[0,180) deg per image, reflect-101 border",
                    "NumPy + OpenCV filter2D"),
    "haze": ("opacity", "veil weight alpha",
             "I = (1 - alpha)*J + alpha*A, uniform veil, airlight A = 0.8 grey",
             "NumPy"),
}
TEX_NAME = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "jpeg": "JPEG",
            "motion_blur": "Motion blur", "haze": "Haze"}
TEX_PARAM = {"sigma": r"$\sigma$", "quality": "quality $q$", "kernel": "length $k$ (px)", "opacity": r"opacity $\alpha$"}
# B0's val-accuracy drop (pp) at L1 / L2 / L3 that the seen levels are calibrated to (docs/protocol.md section 2).
TARGET_DROPS_PP = (5, 20, 40)
LIBRARY_HEADER = "Library versions"


def comparable(text: str, suffix: str) -> list[str]:
    """Lines to compare in --check: newline-agnostic, and without the machine-specific library versions of the .md."""
    lines = text.replace("\r\n", "\n").split("\n")
    if suffix == ".md":
        cut = next((i for i, line in enumerate(lines) if line.startswith(LIBRARY_HEADER)), len(lines))
        lines = lines[:cut]
    return lines


def fmt(level) -> str:
    return f"{level:g}" if isinstance(level, float) else str(level)


def lib_versions() -> dict:
    out = {}
    for pkg in ("numpy", "pillow", "opencv-python-headless", "scikit-image"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    try:
        from PIL import features
        out["libjpeg-turbo"] = features.version("libjpeg_turbo")
    except Exception:          # noqa: BLE001 - optional detail
        out["libjpeg-turbo"] = None
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml")
    p.add_argument("--train", default="configs/corruptions/train_seen.yaml")
    p.add_argument("--psnr", default="results/tables/corruption_calibration.csv")
    p.add_argument("--b0", default="results/tables/severity_suite_b0.csv")
    p.add_argument("--out", default="results/tables/corruption_parameters")
    p.add_argument("--check", action="store_true", help="write nothing; fail if the committed tables are stale")
    a = p.parse_args()

    suite = EvalSuite(resolve_path(a.suite))
    train = {name: (lo, hi) for name, _, lo, hi in RandomSeenCorruption(resolve_path(a.train)).families}
    psnr = pd.read_csv(resolve_path(a.psnr))
    b0_path = resolve_path(a.b0)
    b0 = pd.read_csv(b0_path) if b0_path.is_file() else None

    rows = []
    for name, spec in suite.families.items():
        param, unit, impl, lib = IMPL[name]
        if spec["param"] != param:
            sys.exit(f"{name}: yaml param {spec['param']!r} != table param {param!r}; update IMPL")
        levels = list(spec["levels"])
        row = {"family": name, "group": spec["group"], "parameter": param, "unit": unit,
               **{f"L{i + 1}": lv for i, lv in enumerate(levels)},
               "train_range": (f"[{fmt(train[name][0])}, {fmt(train[name][1])}]" if name in train else ""),
               "implementation": impl, "library": lib}
        cal = psnr[psnr["family"] == name].sort_values("level_idx")
        if len(cal) != 3 or not all(abs(float(c) - float(lv)) < 1e-9 for c, lv in zip(cal["level"], levels)):
            sys.exit(f"{a.psnr} has other {name} levels than the suite: rerun scripts/preview_corruptions.py")
        for i, (_, c) in enumerate(cal.iterrows()):
            row[f"psnr_L{i + 1}"], row[f"ssim_L{i + 1}"] = round(c["psnr_mean"], 2), round(c["ssim_mean"], 3)
        if b0 is not None and spec["group"] == "seen":
            clean = float(b0.loc[b0["family"] == "clean", "accuracy_pct"].iloc[0])
            for i, lv in enumerate(levels):
                hit = b0[(b0["family"] == name) & ((b0["level"] - float(lv)).abs() < 1e-9)]
                if hit.empty:
                    sys.exit(f"{a.b0} has no {name} level {lv}: rerun calibrate_severity.py --suite-levels")
                row[f"b0_acc_L{i + 1}"] = round(float(hit["accuracy_pct"].iloc[0]), 2)
                row[f"b0_drop_L{i + 1}"] = round(clean - float(hit["accuracy_pct"].iloc[0]), 2)
            row["b0_clean"] = round(clean, 2)
        rows.append(row)

    df = pd.DataFrame(rows)
    out = resolve_path(a.out)
    texts = {".csv": df.to_csv(index=False, lineterminator="\n")}
    libs = lib_versions()
    drops = " / ".join(str(t) for t in TARGET_DROPS_PP)
    fp = suite.expected_fingerprint or "not written yet (written at the design freeze)"

    # ---- Markdown
    md = [f"# Corruption parameters, eval suite v{suite.version}",
          "",
          f"Generated by `scripts/corruption_table.py` from `{a.suite}` and `{a.train}`. Do not edit by hand.",
          f"Eval seed {suite.seed}; fingerprint {fp}. Corruptions act on the uint8 224x224 image after the resize "
          "and before ImageNet normalisation. Per-image randomness (noise, motion angle) comes from "
          "`rng_for(image_id, family, level, seed)` (sha256-keyed). Paper levels L1-L3 = `level_idx` 0-2.",
          "",
          "| Family | Group | Parameter | L1 | L2 | L3 | Train range (seen only) | Implementation | Library |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| `{r['family']}` | {r['group']} | {r['parameter']} ({r['unit']}) | {fmt(r['L1'])} | {fmt(r['L2'])} | "
                  f"{fmt(r['L3'])} | {r['train_range'] or '-'} | {r['implementation']} | {r['library']} |")
    md += ["", "Calibration evidence (`results/tables/corruption_calibration.csv`, val images; B0 = "
           "`runs/B0_seed42/best.pt` on all val images, seen families only):", "",
           "| Family | PSNR L1 / L2 / L3 (dB) | SSIM L1 / L2 / L3 | B0 val acc L1 / L2 / L3 (%) | B0 drop L1 / L2 / L3 (pp) |",
           "|---|---|---|---|---|"]
    for r in rows:
        acc = " / ".join(f"{r[f'b0_acc_L{i}']:.2f}" for i in (1, 2, 3)) if "b0_acc_L1" in r and pd.notna(r.get("b0_acc_L1")) else "not scored (unseen)"
        drop = " / ".join(f"{r[f'b0_drop_L{i}']:.1f}" for i in (1, 2, 3)) if "b0_drop_L1" in r and pd.notna(r.get("b0_drop_L1")) else "-"
        md.append(f"| `{r['family']}` | {r['psnr_L1']:.1f} / {r['psnr_L2']:.1f} / {r['psnr_L3']:.1f} | "
                  f"{r['ssim_L1']:.3f} / {r['ssim_L2']:.3f} / {r['ssim_L3']:.3f} | {acc} | {drop} |")
    if b0 is not None:
        md.append(f"\nB0 clean val accuracy: {rows[0].get('b0_clean', float('nan')):.2f} %.")
    md += ["", "How the levels were chosen (docs/protocol.md section 2):",
           f"- Seen: B0 loses about {drops} pp of val accuracy at L1 / L2 / L3 (`scripts/calibrate_severity.py`). "
           "These are not ImageNet-C severities, and B0's seen val accuracy is a calibration target, "
           "not an independent result: state both in the paper.",
           "- Unseen: no model. At each level the mean SSIM matches the mean SSIM of the seen families "
           "(`scripts/calibrate_unseen.py`, `results/tables/unseen_calibration.csv`). PSNR is not matched: "
           "a uniform haze veil has a low PSNR although little structure is lost."]
    md += ["", f"{LIBRARY_HEADER} (the corrupted bytes depend on them; `scripts/verify_data.py` checks the fingerprint):", ""]
    md += [f"- {k}: {v}" for k, v in libs.items()]
    texts[".md"] = "\n".join(md) + "\n"

    # ---- LaTeX (booktabs, fits the LNCS text width)
    tex = ["% Generated by scripts/corruption_table.py from the corruption configs; do not edit by hand.",
           r"\begin{table}[tb]",
           (r"\caption{Corruption suite v" + str(suite.version) + r". Seen levels are set so that the clean-trained "
            r"ResNet-18 baseline (B0) loses about " + drops + r" percentage points of validation accuracy at L1 / L2 / L3; "
            r"they are not ImageNet-C severities. Unseen levels match the seen families' mean SSIM at each level and "
            r"were chosen without any model. Corruptions act on the $224\times224$ uint8 image "
            r"before normalisation; per-image randomness is keyed by image ID, family, level and seed. Seen families are "
            r"used for training (continuous range) and model selection; unseen families only for the final test.}"
            r"\label{tab:corruptions}"),
           r"\centering", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{llllll}", r"\toprule",
           r"Family & Group & Parameter & L1 / L2 / L3 & Train range & Implementation\\", r"\midrule"]
    tex_impl = {"gaussian_noise": r"additive, clip to $[0,1]$", "gaussian_blur": r"kernel $2\lceil3\sigma\rceil{+}1$",
                "jpeg": r"Pillow, 4:2:0", "motion_blur": r"line PSF, random angle",
                "haze": r"$(1{-}\alpha)J+\alpha A$, $A{=}0.8$"}
    for r in rows:
        tex.append(f"{TEX_NAME[r['family']]} & {r['group']} & {TEX_PARAM[r['parameter']]} & "
                   f"{fmt(r['L1'])} / {fmt(r['L2'])} / {fmt(r['L3'])} & "
                   f"{r['train_range'].replace('[', '$[').replace(']', ']$') if r['train_range'] else '--'} & "
                   f"{tex_impl[r['family']]}\\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    texts[".tex"] = "\n".join(tex) + "\n"

    if a.check:
        stale = [s for s, text in texts.items() if not out.with_suffix(s).is_file()
                 or comparable(out.with_suffix(s).read_text(encoding="utf-8"), s) != comparable(text, s)]
        if stale:
            sys.exit(f"{out.name}{{{','.join(stale)}}} differ from the configs and calibration evidence: "
                     "rerun python scripts/corruption_table.py and commit the result")
        print(f"OK: {out.name}.csv/.md/.tex match suite v{suite.version} and the calibration evidence")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, text in texts.items():
        out.with_suffix(suffix).write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {out.with_suffix('.csv')}, .md and .tex (suite v{suite.version})")


if __name__ == "__main__":
    main()
