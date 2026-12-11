"""Final check of the corruption suite and the test images before the test evaluation (TV2, phases 4 and 5).

    python scripts/check_test_suite.py                  # about 5 minutes; exit code 1 if a check fails

1. Frozen suite: this machine reproduces the fingerprint, and the file differs from the one that the 21 validation runs
   recorded only in its fingerprint line.
2. Images per condition: what the validation runs scored, and what the test evaluation will score.
3. Test images: every file against the manifest; all 15 corruptions on a sample, deterministic and across processes.
4. Severity: B0's accuracy loss over the three final seeds against the calibration targets (validation, seen families),
   and PSNR/SSIM on test images against the calibration on validation images.

No model is loaded, so no accuracy on a test image or an unseen family is computed. The levels are frozen: section 4
describes them and changes nothing. Writes results/tables/test_suite_check.md and .csv.

Owner: TV2 (written by TV3).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rgmfa.data.corruptions import EvalSuite
from rgmfa.data.dataset import condition_datasets, fingerprint_probe
from rgmfa.data.splits import read_manifest, read_split, text_sha256, verify_data
from scripts.check_pipeline import Report, evenly, md_table
from scripts.run_test import RUNS

SUITE = "configs/corruptions/eval_suite.yaml"
TARGETS = (5, 20, 40)                 # protocol section 2: B0's accuracy loss in pp at L1 / L2 / L3
SSIM_TOLERANCE = 0.02                 # test against validation, mean over the sample


def suite_without_fingerprint(path: Path) -> str:
    """sha256 of the suite file as it was before its fingerprint was filled in."""
    text = path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    text, n = re.subn(r"(?m)^fingerprint: [0-9a-f]{64}", "fingerprint: null", text)
    if n != 1:
        raise ValueError(f"{path}: expected one fingerprint line, found {n}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def val_reports() -> dict[str, dict]:
    return {run: json.loads((REPO / "runs" / run / "eval_val.json").read_text(encoding="utf-8")) for run in RUNS}


def b0_losses(reports: dict[str, dict]) -> pd.DataFrame:
    """B0's accuracy loss in pp per seen condition: mean and range over the seeds, next to the target."""
    rows = []
    b0 = [report for run, report in reports.items() if run.startswith("B0_")]
    clean = [next(c["accuracy"] for c in r["conditions"] if c["condition"] == "clean") for r in b0]
    for cell in b0[0]["conditions"]:
        if cell["condition"] == "clean":
            continue
        key = cell["condition"], cell["level_idx"]
        loss = [100 * (base - next(c["accuracy"] for c in r["conditions"] if (c["condition"], c["level_idx"]) == key))
                for base, r in zip(clean, b0)]
        rows.append(dict(family=key[0], level=f"L{key[1] + 1}", target_pp=TARGETS[key[1]], loss_mean_pp=np.mean(loss),
                         loss_min_pp=min(loss), loss_max_pp=max(loss)))
    return pd.DataFrame(rows)


def measure(task) -> list[dict]:
    """One test image under every corruption: format, determinism, PSNR and SSIM against the clean pixels."""
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from rgmfa.data.transforms import build_eval_transform

    root, image_id = task
    with Image.open(Path(root) / image_id) as im:
        x = build_eval_transform({}).geometric(im.convert("RGB"))
    suite, before, rows = EvalSuite(REPO / SUITE), x.copy(), []
    for cond in suite.conditions(("seen", "unseen")):
        y = suite.corruption(cond)(x, image_id)
        rows.append(dict(image_id=image_id, family=cond.family, group=cond.group, level_idx=cond.level_idx,
                         uint8_224=y.dtype == np.uint8 and y.shape == (224, 224, 3),
                         deterministic=np.array_equal(y, suite.corruption(cond)(x, image_id)),
                         untouched=np.array_equal(x, before), changed=not np.array_equal(x, y), digest=hashlib.sha256(y.tobytes()).hexdigest(),
                         psnr=peak_signal_noise_ratio(x, y, data_range=255),
                         ssim=structural_similarity(x, y, channel_axis=-1, data_range=255)))
    return rows


def check_suite(r: Report, root: Path, reports: dict[str, dict]) -> None:
    S = "1. Frozen suite"
    suite = EvalSuite(REPO / SUITE)

    def fingerprint():
        return suite.verify(fingerprint_probe(root)) == suite.expected_fingerprint, \
            (f"suite v{suite.version}: this machine gives {suite.expected_fingerprint[:8]}..."
             f"{suite.expected_fingerprint[-8:]}, the pinned value")
    r.guard(S, "fingerprint", fingerprint)
    recorded = {report["metadata"]["suite"]["sha256"] for report in reports.values()}
    now = suite_without_fingerprint(REPO / SUITE)
    r.add(S, "same suite as the validation runs", recorded == {now},
          f"without its fingerprint line the file is {now[:12]}, the file that all {len(reports)} validation runs recorded "
          f"(with it: {text_sha256(REPO / SUITE)[:12]})")


def check_counts(r: Report, root: Path, reports: dict[str, dict]) -> None:
    S = "2. Images per condition"
    n_val, test_ids = len(read_split(REPO / "data/splits", "val")), read_split(REPO / "data/splits", "test")
    wrong = [run for run, rep in reports.items()
             if len(rep["conditions"]) != 10 or any(c["n_samples"] != n_val for c in rep["conditions"])]
    r.add(S, "validation, as scored", not wrong,
          f"{len(reports)} runs x 10 conditions x {n_val:,} images = {len(reports) * 10 * n_val:,} predictions; "
          f"wrong: {wrong or 'none'}")

    def test_sets():
        sets = condition_datasets({"data": {"root": str(root)}}, "test", groups=("seen", "unseen"))
        same = all(ds.image_ids == test_ids for ds in sets.values())
        families = sorted({key[0] for key in sets})
        return (len(sets) == 16 and same and len(set(test_ids)) == len(test_ids),
                f"{len(sets)} conditions ({', '.join(families)}) x {len(test_ids):,} images, the IDs of test.txt in the same "
                f"order every time = {len(sets) * len(test_ids):,} predictions per run, "
                f"{len(RUNS) * len(sets) * len(test_ids):,} for the {len(RUNS)} runs")
    r.guard(S, "test, as it will be scored", test_sets)


def check_images(r: Report, root: Path, n: int, workers: int) -> pd.DataFrame:
    S = "3. Test images"
    manifest = read_manifest(REPO / "data/splits/manifest.csv")

    def files():
        problems = verify_data(root, REPO / "data/splits")              # [] when every file is right
        return not problems, (f"all {len(manifest):,} files, the {int((manifest['split'] == 'test').sum()):,} test images among them, "
                              f"match the sha256 in manifest.csv; problems: {problems or 'none'}")
    r.guard(S, "files", files)
    test_ids = read_split(REPO / "data/splits", "test")
    sample = [test_ids[i] for i in evenly(len(test_ids), n)]
    with ProcessPoolExecutor(workers) as pool:
        rows = pd.DataFrame([row for part in pool.map(measure, [(str(root), i) for i in sample], chunksize=8) for row in part])
    good = rows[["uint8_224", "deterministic", "untouched", "changed"]].all()
    r.add(S, "corruptions", bool(good.all()),
          f"15 corruptions on {len(sample)} evenly spaced test images: uint8 224x224 {good['uint8_224']}, same bytes on a second call "
          f"{good['deterministic']}, input untouched {good['untouched']}, image changed {good['changed']}")
    again = pd.DataFrame([row for i in sample[:8] for row in measure((str(root), i))])
    merged = again.merge(rows, on=["image_id", "family", "level_idx"], suffixes=("", "_pool"))
    r.add(S, "same bytes in another process", len(merged) == len(again) == 120 and bool((merged.digest == merged.digest_pool).all()),
          f"{len(merged)} corrupted test images from a worker process and from the main process are identical")
    return rows


def check_severity(r: Report, reports: dict[str, dict], rows: pd.DataFrame) -> pd.DataFrame:
    S = "4. Severity"
    losses = b0_losses(reports)
    r.tables["b0"] = losses.round(1)
    order = losses.pivot(index="family", columns="level", values="loss_mean_pp")
    r.add(S, "B0 loses more at every level (validation)", bool(((order.L1 < order.L2) & (order.L2 < order.L3)).all()),
          "mean over the three molab seeds, for each of the three seen families")
    spread = losses.groupby("level").loss_mean_pp.agg(lambda v: v.max() - v.min())
    off = (losses.loss_mean_pp - losses.target_pp).abs().max()
    r.add(S, "B0 against the targets (validation)", None,
          f"targets 5 / 20 / 40 pp, set on one B0 run; over the three final seeds the family means are at most {off:.1f} pp away, and the "
          f"families differ by {spread['L1']:.1f} / {spread['L2']:.1f} / {spread['L3']:.1f} pp at L1 / L2 / L3. The levels stay as frozen")

    test = (rows.groupby(["family", "group", "level_idx"], sort=False)[["psnr", "ssim"]].mean().reset_index())
    val = pd.read_csv(REPO / "results/tables/corruption_calibration.csv").rename(
        columns={"ssim_mean": "ssim_val", "psnr_mean": "psnr_val"})[["family", "level_idx", "ssim_val", "psnr_val"]]
    test = test.merge(val, on=["family", "level_idx"], validate="one_to_one")
    gap = (test.ssim - test.ssim_val).abs().max()
    r.add(S, "test images against validation images", len(test) == 15 and gap <= SSIM_TOLERANCE,
          f"mean SSIM of every condition is within {gap:.3f} of its calibration value (allowed {SSIM_TOLERANCE})")
    seen = test[test.group == "seen"].groupby("level_idx").ssim.agg(["min", "max", "mean"])
    unseen = test[test.group == "unseen"]
    inside = [seen["min"][i] <= s <= seen["max"][i] for i, s in zip(unseen.level_idx, unseen.ssim)]
    away = max(abs(s - seen["mean"][i]) for i, s in zip(unseen.level_idx, unseen.ssim))
    r.add(S, "unseen levels match the seen ones on test images", all(inside),
          f"the SSIM of motion blur and haze lies inside the range of the three seen families at each level, "
          f"at most {away:.3f} from their mean")
    test.insert(2, "level", [f"L{i + 1}" for i in test.level_idx])
    return test.drop(columns="level_idx")[["family", "group", "level", "ssim", "ssim_val", "psnr", "psnr_val"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--n-images", type=int, default=450, help="test images for the corruption checks, as in the calibration")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tables", type=Path, default=REPO / "results/tables")
    a = p.parse_args()
    root = (REPO / a.root).resolve()
    reports = val_reports()
    r = Report()
    check_suite(r, root, reports)
    check_counts(r, root, reports)
    rows = check_images(r, root, a.n_images, a.workers)
    severity = check_severity(r, reports, rows)

    counts = pd.Series([x["status"] for x in r.rows]).value_counts().to_dict()
    md = ["# Final check of the corruption suite and the test images (TV2, phases 4 and 5)", "",
          f"Generated by `scripts/check_test_suite.py` on {date.today().isoformat()}. Do not edit by hand.",
          "No model was loaded: the check computes no accuracy on a test image or an unseen family.", "",
          f"**Result: {counts.get('PASS', 0)} PASS, {counts.get('FAIL', 0)} FAIL, {counts.get('INFO', 0)} INFO.**", ""]
    for section in dict.fromkeys(x["section"] for x in r.rows):
        md += [f"## {section}", "", "| Check | Status | Detail |", "|---|---|---|"]
        md += [f"| {x['check']} | {x['status']} | {x['detail']} |" for x in r.rows if x["section"] == section] + [""]
    md += ["B0's accuracy loss on validation, in pp (mean, lowest and highest of the three molab seeds):", "",
           md_table(r.tables["b0"]), "",
           f"Image statistics: {a.n_images} test images against the calibration on 450 validation images:", "",
           md_table(severity.round(3)), ""]
    (a.tables / "test_suite_check.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    severity.round(6).to_csv(a.tables / "test_suite_check.csv", index=False, lineterminator="\n")
    print(f"\n{counts}. Wrote {a.tables / 'test_suite_check.md'} and .csv")
    sys.exit(1 if counts.get("FAIL") else 0)


if __name__ == "__main__":  # required on Windows (worker processes use spawn)
    main()
