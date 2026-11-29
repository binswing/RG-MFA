"""Phase-3 pipeline check on the real data: splits, leakage, input items, normalisation, corrupted samples.

Plan, phase 3 (TV2): check the input data, the normalisation, the split and sample corrupted images, and make sure
train and test do not leak. This script runs those checks on the real images and the real experiment configs,
building datasets the way the trainer and the evaluator do, and writes the corruption test report.

- No model is run.
- Test IMAGES are never decoded here (the test split is used once, after the design freeze). The test split
  appears only through its split list and the manifest. scripts/audit_dataset.py (the final audit) is the
  only TV2 tool that decodes test images, to check files and duplicates, never to score them.
- Unseen corruptions are applied to val images only to check the corruption itself, as
  scripts/preview_corruptions.py does. Nothing is scored on them.
- Near-duplicate leakage is read from the audit's results/tables/dataset_duplicates.csv: run the audit first.

Outputs
    results/tables/pipeline_check.md            PASS / FAIL / INFO per check with the numbers (corruption test report)
    results/tables/pipeline_check.json          the same, machine-readable
    results/figures/train_two_view_samples.png  training inputs as B1/B2/P get them: clean view | corrupted view
Exit code 1 when any check fails.

Owner: TV2.  Usage:
    python scripts/audit_dataset.py      # final audit first (duplicates)
    python scripts/check_pipeline.py
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rgmfa.data import corruptions as C                                          # noqa: E402
from rgmfa.data.dataset import RESISC45, build_train_dataset, condition_datasets, fingerprint_probe  # noqa: E402
from rgmfa.data.splits import (SPLITS, check_split_files, class_of, file_sha256, load_classes,  # noqa: E402
                               read_exclusions, read_manifest, read_sha256sums, read_split, text_sha256)
from rgmfa.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform  # noqa: E402
from rgmfa.utils.config import load_config                                       # noqa: E402
from rgmfa.utils.runlog import git_dirty                                         # noqa: E402

# Pre-registered in docs/protocol.md section 1 (checked here, not assumed elsewhere: code reads the lists).
EXPECTED_COUNTS = {"train": 18900, "val": 6296, "test": 6298}
DATA_VERSION = "8623eb0073ba0a5084d6d51ea51853bc3a0d873582343e954718b165505da31e"
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
TRAIN_SEEN = "configs/corruptions/train_seen.yaml"
EVAL_SUITE = "configs/corruptions/eval_suite.yaml"


class Report:
    def __init__(self):
        self.rows, self.tables = [], {}

    def add(self, section: str, name: str, ok, detail: str) -> None:
        status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"section": section, "check": name, "status": status, "detail": detail})
        print(f"[{status}] {section} | {name}: {detail}", flush=True)

    def guard(self, section: str, name: str, fn) -> None:
        """Run fn() -> (ok, detail); an exception is a FAIL with its message."""
        try:
            ok, detail = fn()
        except Exception as e:                                  # noqa: BLE001 - reported, not swallowed
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.add(section, name, ok, detail)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency of DataFrame.to_markdown."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, rule] + ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)])


def evenly(n: int, k: int) -> list[int]:
    return sorted({int(i) for i in np.linspace(0, n - 1, min(k, n))})


def denorm_uint8(t) -> np.ndarray:
    """Inverse of ImageTransform.normalize: FloatTensor[3,H,W] -> uint8 HxWx3."""
    x = t.permute(1, 2, 0).numpy() * np.asarray(IMAGENET_STD, np.float32) + np.asarray(IMAGENET_MEAN, np.float32)
    return np.rint(x * 255.0).astype(np.uint8)


def dihedral8(x: np.ndarray) -> list[np.ndarray]:
    out = []
    for flipped in (x, x[:, ::-1]):
        out += [np.rot90(flipped, k) for k in range(4)]
    return out


# ---------------------------------------------------------------------------------------------- 1. splits
def check_splits(r: Report, sd: Path, tables: Path) -> None:
    S = "1. Splits and leakage"
    classes = load_classes(sd)
    r.add(S, "classes.txt", len(classes) == 45 and classes == sorted(set(classes)),
          f"{len(classes)} names, sorted and unique: {classes == sorted(set(classes))}")
    names = sorted(read_sha256sums(sd))

    def sums():
        check_split_files(sd, names)
        return True, f"{len(names)} files match SHA256SUMS: {', '.join(names)}"
    r.guard(S, "split files unchanged", sums)

    ids = {s: read_split(sd, s) for s in SPLITS}
    r.add(S, "split sizes", all(len(ids[s]) == EXPECTED_COUNTS[s] for s in SPLITS),
          " / ".join(f"{s} {len(ids[s]):,}" for s in SPLITS) + " (protocol: 18,900 / 6,296 / 6,298)")
    per_class = {s: pd.Series([class_of(i) for i in ids[s]]).value_counts() for s in SPLITS}
    r.add(S, "every split has all 45 classes", all(set(per_class[s].index) == set(classes) for s in SPLITS),
          "; ".join(f"{s} {per_class[s].min()}-{per_class[s].max()} per class" for s in SPLITS)
          + " (lists are not class-stratified)")
    r.add(S, "lists sorted, no duplicate lines", all(ids[s] == sorted(set(ids[s])) for s in SPLITS),
          "train/val/test.txt are sorted with unique IDs")
    overlap = {f"{a}&{b}": len(set(ids[a]) & set(ids[b])) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    r.add(S, "no image ID in two splits", not any(overlap.values()), ", ".join(f"{k}: {v}" for k, v in overlap.items()))

    excl = read_exclusions(sd)
    in_split = [i for i in excl["image_id"] if any(i in set(ids[s]) for s in SPLITS)]
    r.add(S, "excluded duplicates are in no split", not in_split,
          f"{len(excl)} excluded ({', '.join(f'{k} {v}' for k, v in excl['source_split'].value_counts().items())}); "
          f"found in a split: {len(in_split)}")
    r.add(S, "train never changed by exclusions", "train" not in set(excl["source_split"]),
          "every excluded image is the val/test member of its pair")

    man = read_manifest(sd / "manifest.csv")
    union = set().union(*map(set, ids.values())) | set(excl["image_id"])
    consistent = all(set(man.loc[man["split"] == s, "image_id"]) == set(ids[s]) for s in SPLITS) and \
        set(man.loc[man["split"] == "excluded", "image_id"]) == set(excl["image_id"])
    r.add(S, "manifest agrees with the lists", len(man) == 31500 and set(man["image_id"]) == union and consistent,
          f"{len(man):,} manifest rows = splits + exclusions; split column consistent: {consistent}")
    got = file_sha256(sd / "manifest.csv")
    r.add(S, "data version", got == DATA_VERSION, f"sha256(manifest.csv) = {got[:8]}...{got[-4:]}")

    kept = man[man["split"] != "excluded"]
    shared = kept.groupby("sha256")["split"].nunique()
    r.add(S, "no identical file in two splits (sha256)", int((shared > 1).sum()) == 0,
          f"{int((shared > 1).sum())} sha256 values shared across splits after exclusions")

    dup_path = tables / "dataset_duplicates.csv"
    if not dup_path.is_file():
        r.add(S, "no near-duplicate across splits", False, f"{dup_path} missing: run scripts/audit_dataset.py first")
        return
    dup = pd.read_csv(dup_path)
    cross = dup[dup["cross_split"] & dup["likely_duplicate"]]
    excluded = set(excl["image_id"])
    unresolved = cross[~(cross["a"].isin(excluded) | cross["b"].isin(excluded))]
    wrong_member = [(a, b) for a, b, sa, sb in cross[["a", "b", "split_a", "split_b"]].itertuples(index=False)
                    if (a if SPLIT_ORDER[sa] > SPLIT_ORDER[sb] else b) not in excluded]
    r.add(S, "no near-duplicate across splits (final audit)", unresolved.empty and not wrong_member,
          f"{len(cross)} likely cross-split pairs (sha256, or pHash <= 4 over 8 flips/rotations with MAE <= 10); "
          f"unresolved: {len(unresolved)}; later-split member not excluded: {len(wrong_member)}")


# ---------------------------------------------------------------------------------------------- 2. protocol
def check_protocol(r: Report, cfgs: dict) -> None:
    S = "2. Protocol guards"
    from rgmfa.engine.evaluator import design_frozen, evaluate

    frozen = design_frozen()
    r.add(S, "design freeze", None, "a DESIGN FREEZE row exists in docs/decisions.md" if frozen
          else "no DESIGN FREEZE row yet: test and unseen evaluation must stay locked")
    if not frozen:
        for label, kwargs in (("evaluator refuses the test split", {"split": "test"}),
                              ("evaluator refuses unseen families", {"split": "val", "include_unseen": True})):
            def refuse(kwargs=kwargs):
                # A run folder that does not exist, never a real run: if the guard ever regressed, evaluate() fails
                # at loading the missing checkpoint instead of scoring a real model on test or unseen images.
                with tempfile.TemporaryDirectory() as empty:
                    try:
                        evaluate(str(Path(empty) / "B0_seed42"), **kwargs)
                    except ValueError as e:
                        return "DESIGN FREEZE" in str(e), f"raises before loading anything: {e}"
                    except Exception as e:                      # noqa: BLE001 - got past the guard
                        return False, f"the guard did not refuse; evaluate() got as far as {type(e).__name__}: {e}"
                return False, "evaluate() did not refuse"
            r.guard(S, label, refuse)

    text = (REPO / "docs/protocol.md").read_text(encoding="utf-8")
    log = text.split("## 6.", 1)[1] if "## 6." in text else ""
    rows = [l for l in log.splitlines() if l.startswith("|") and not set(l) <= set("|- ") and "Date" not in l]
    filled = [l for l in rows if any(c.strip() for c in l.strip().strip("|").split("|"))]
    r.add(S, "test-set access log", None if frozen else not filled,
          f"{len(filled)} test accesses logged in protocol section 6")

    lines = []
    ok = True
    for name, cfg in cfgs.items():
        t, d, e = cfg.get("train", {}), cfg.get("data", {}), cfg.get("eval", {})
        corr = t.get("corruption")
        if corr in (None, "augmix"):
            fams = "none (clean)" if corr is None else "augmix (not implemented)"
        else:
            rc = C.RandomSeenCorruption(REPO / corr)                 # raises on any unseen family
            fams = "+".join(f for f, *_ in rc.families)
            ok &= Path(corr).as_posix() == TRAIN_SEEN
        ok &= Path(e.get("suite", "")).as_posix() == EVAL_SUITE and d.get("splits_dir") == "data/splits"
        ok &= cfg.get("select", {}).get("metric") == "mean_clean_and_seen_val_acc"
        ok &= float(d.get("train_fraction", 1.0)) == 1.0
        lines.append(f"{name}: {fams}")
    r.add(S, "experiment configs", ok,
          f"{len(cfgs)} configs: train split only, train corruption = {TRAIN_SEEN} (seen families) or none, "
          f"eval suite = {EVAL_SUITE}, selection on clean + seen val, full train split. " + "; ".join(lines))

    def refuses_unseen():
        refused = []
        for fam in C.UNSEEN:
            try:
                C.RandomSeenCorruption({"families": {fam: {"x": [1, 2]}}})
            except ValueError:
                refused.append(fam)
        return refused == list(C.UNSEEN), f"RandomSeenCorruption refuses {refused}"
    r.guard(S, "training cannot use unseen families", refuses_unseen)

    def static_norm():
        hits = []
        for p in list((REPO / "rgmfa/models").glob("*.py")) + [REPO / "rgmfa/engine/trainer.py"]:
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"Normalize\(|\.transforms\(\)|\.mean\(\s*dim=\[?0", line):
                    hits.append(f"{p.name}:{n}")
        same = IMAGENET_MEAN == (0.485, 0.456, 0.406) and IMAGENET_STD == (0.229, 0.224, 0.225)
        return same and not hits, (f"fixed ImageNet mean/std {IMAGENET_MEAN} / {IMAGENET_STD}; no second normalisation "
                                   f"or statistics fitted in the model or trainer code (matches: {hits or 'none'})")
    r.guard(S, "normalisation fixed, applied once", static_norm)


# ---------------------------------------------------------------------------------------------- 3. inputs
def check_inputs(r: Report, cfgs: dict, root: Path, sd: Path) -> dict:
    S = "3. Input pipeline (real images)"
    import torch
    from torch.utils.data import DataLoader, Subset

    classes = load_classes(sd)
    train_ds = build_train_dataset(cfgs["B2_aug_js"])               # two-view, seen corruptions, flips/rot90
    val_sets = condition_datasets(cfgs["B0_resnet18"], "val")         # what the trainer validates on
    val = val_sets[("clean", -1)]
    r.add(S, "dataset sizes", len(train_ds) == len(read_split(sd, "train")) and len(val) == len(read_split(sd, "val")),
          f"train {len(train_ds):,} (two_view={train_ds.two_view}, corruption={type(train_ds.corruption).__name__}); "
          f"val {len(val):,}")
    keys = sorted(k for k in val_sets if k != ("clean", -1))
    r.add(S, "trainer validates on clean + seen only", all(f in C.SEEN for f, _ in keys) and len(keys) == 9,
          f"{len(val_sets)} val conditions: clean + {', '.join(f'{f} L{i + 1}' for f, i in keys)}")

    def items():
        bad = []
        for ds, name in ((train_ds, "train"), (val, "val")):
            for i in evenly(len(ds), 64):
                it = ds[i]
                views = ["image", "image_aug"] if name == "train" else ["image"]
                for v in views:
                    x = it[v]
                    if x.dtype != torch.float32 or tuple(x.shape) != (3, 224, 224) or not torch.isfinite(x).all():
                        bad.append(f"{name}[{i}].{v}")
                if it["image_id"] != ds.image_ids[i] or it["label"] != classes.index(class_of(it["image_id"])):
                    bad.append(f"{name}[{i}] label/id")
        return not bad, (f"64 train (both views) + 64 val items: float32 [3,224,224], finite, label = index of the "
                         f"ID's class in classes.txt; problems: {bad or 'none'}")
    r.guard(S, "item contract", items)

    t_eval = build_eval_transform(cfgs["B0_resnet18"])
    idx = evenly(len(val), 300)
    stats = {}

    def norm_stats():
        xs = torch.stack([val[i]["image"] for i in idx])
        m, s = xs.mean(dim=(0, 2, 3)), xs.std(dim=(0, 2, 3))
        stats.update(mean=[round(float(v), 3) for v in m], std=[round(float(v), 3) for v in s])
        sane = bool((m.abs() < 1.5).all() and (s > 0.3).all() and (s < 2.0).all())
        return sane, (f"normalised clean val ({len(idx)} images): channel mean {stats['mean']}, std {stats['std']}. "
                      "Near 0/1 as expected for ImageNet stats on aerial RGB; a missing /255 or a double "
                      "normalisation would leave this range")
    r.guard(S, "normalised value range", norm_stats)

    def round_trip():
        worst = 0
        for i in idx[:100]:
            x8 = t_eval.geometric(val.load_image(val.image_ids[i]))
            worst = max(worst, int(np.abs(denorm_uint8(t_eval.normalize(x8)).astype(int) - x8).max()))
        return worst == 0, f"uint8 -> normalise -> invert -> round gives back every pixel exactly (100 val images, max error {worst})"
    r.guard(S, "normalisation is exactly invertible", round_trip)

    def train_geometry():
        t_train = train_ds.transform
        plain = build_eval_transform(cfgs["B2_aug_js"])
        mismatched = 0
        for k, i in enumerate(evenly(len(train_ds), 64)):
            pil = train_ds.load_image(train_ds.image_ids[i])
            e = plain.geometric(pil)
            x = t_train.geometric(pil, rng=np.random.default_rng(k))
            mismatched += not any(np.array_equal(x, v) for v in dihedral8(e))
        return mismatched == 0, (f"{t_train!r}: every augmented train image is one of the 8 flips/rotations of the "
                                 f"eval pixels (no crop, colour or scale change); mismatches {mismatched}/64")
    r.guard(S, "train augmentation = flips/rot90 of the eval pixels", train_geometry)

    def two_view():
        fixed = C.FixedCorruption("jpeg", 14, 2026)
        ds = RESISC45(train_ds.root, "train", train_ds.splits_dir, transform=train_ds.transform,
                      corruption=fixed, two_view=True)
        worst = 0.0
        torch.manual_seed(0)
        for i in evenly(len(ds), 32):
            it = ds[i]
            clean8 = denorm_uint8(it["image"])
            expected = train_ds.transform.normalize(fixed(clean8, it["image_id"]))
            worst = max(worst, float((expected - it["image_aug"]).abs().max()))
        return worst < 1e-5, (f"corrupted view = corruption(clean view's flipped/rotated pixels) on 32 train images "
                              f"(max abs diff {worst:.1e})")
    r.guard(S, "two views share the geometry", two_view)

    def eval_determinism():
        conds = [("gaussian_noise", 1), ("gaussian_blur", 2), ("jpeg", 2)]
        sub = evenly(len(val), 48)
        worst = []
        for key in conds:
            ds = Subset(val_sets[key], sub)
            torch.manual_seed(0)
            np.random.seed(0)
            a = torch.stack([ds[j]["image"] for j in range(len(ds))])
            torch.manual_seed(123)
            np.random.seed(123)
            b = torch.stack([ds[j]["image"] for j in range(len(ds))])
            c = torch.cat([batch["image"] for batch in DataLoader(ds, batch_size=16, num_workers=2)])
            worst.append(torch.equal(a, b) and torch.equal(a, c))
        return all(worst), ("noise L2, blur L3, JPEG L3 on 48 val images: identical across global seeds and between the "
                            "main process and 2 spawned DataLoader workers")
    r.guard(S, "eval corruption deterministic across processes", eval_determinism)

    suite = C.EvalSuite(REPO / EVAL_SUITE)
    n_seen, n_all = len(suite.conditions(("seen",))), len(suite.conditions(("seen", "unseen")))
    nv, nt = len(read_split(sd, "val")), len(read_split(sd, "test"))
    r.add(S, "images per condition", None,
          f"val: (1 clean + {n_seen} seen) x {nv:,} = {(1 + n_seen) * nv:,} inferences per epoch / evaluation; "
          f"test after the freeze: (1 + {n_all}) x {nt:,} = {(1 + n_all) * nt:,} per checkpoint (from the lists)")
    return stats


# ---------------------------------------------------------------------------------------------- 4. corruptions
def check_corruptions(r: Report, root: Path, sd: Path, n: int, expected_fp: str | None) -> None:
    S = "4. Corruption test report"
    import torch

    suite = C.EvalSuite(REPO / EVAL_SUITE)
    conds = suite.conditions(("seen", "unseen"))
    t = build_eval_transform({})
    val = read_split(sd, "val")
    ids = [val[i] for i in evenly(len(val), n)]
    from PIL import Image
    imgs = []
    for i in ids:
        with Image.open(root / i) as im:
            imgs.append(t.geometric(im.convert("RGB")))

    rows, mae = [], {}
    for c in conds:
        fn = suite.corruption(c)
        shape_ok = det_ok = untouched = True
        changed, maes = 0, []
        for i, x in zip(ids, imgs):
            before = x.copy()
            y = fn(x, i)
            shape_ok &= y.dtype == np.uint8 and y.shape == (224, 224, 3)
            det_ok &= np.array_equal(y, fn(x, i))
            untouched &= np.array_equal(x, before)
            d = float(np.abs(y.astype(np.int16) - x).mean())
            changed += d > 0
            maes.append(d)
        mae[c.key] = np.asarray(maes)
        rows.append({"family": c.family, "group": c.group, "level": f"L{c.level_idx + 1}", "param": c.level,
                     "images": len(ids), "uint8_224": shape_ok, "deterministic": det_ok, "input_untouched": untouched,
                     "changed_pct": round(100 * changed / len(ids), 1), "mae_mean": round(float(np.mean(maes)), 2)})
    table = pd.DataFrame(rows)
    r.tables["conditions"] = table
    ok = bool(table[["uint8_224", "deterministic", "input_untouched"]].all().all() and (table["changed_pct"] == 100).all())
    r.add(S, "every condition: uint8 224x224, deterministic, input untouched, image changed", ok,
          f"{len(conds)} conditions x {len(ids)} val images (table below)")

    mono = []
    for fam in suite.families:
        m = [mae[(fam, k)] for k in range(3)]
        per_image = float(np.mean((m[0] < m[1]) & (m[1] < m[2])))
        mono.append((fam, all(m[k].mean() < m[k + 1].mean() for k in range(2)), per_image))
    r.add(S, "severity grows L1 < L2 < L3", all(o for _, o, _ in mono),
          "mean pixel change increases with the level for every family; per image: "
          + ", ".join(f"{f} {100 * p:.0f} %" for f, _, p in mono))

    def fingerprint():
        got = suite.verify(fingerprint_probe(root, sd))
        if expected_fp is None:
            return None, f"suite v{suite.version} fingerprint {got} (no reference recorded)"
        return got == expected_fp, (f"suite v{suite.version} fingerprint {got[:8]}...{got[-7:]} = the value recorded in "
                                    f"docs/protocol.md section 2 (TV2 and TV3 laptops): {got == expected_fp}")
    r.guard(S, "byte-identical across machines (fingerprint)", fingerprint)

    rc = C.RandomSeenCorruption(REPO / TRAIN_SEEN)
    rng = np.random.default_rng(0)
    draws = pd.DataFrame([rc.sample(rng) for _ in range(30000)], columns=["family", "level"])
    ranges = {f: (lo, hi) for f, _, lo, hi in rc.families}
    share = draws["family"].value_counts(normalize=True)
    in_range = all(ranges[f][0] <= lv <= ranges[f][1] for f, lv in draws.itertuples(index=False))
    rows = []
    for f, (lo, hi) in ranges.items():
        lv = draws.loc[draws["family"] == f, "level"].astype(float)
        levels = suite.families[f]["levels"]
        harsher = [float(((lv <= L) if f == "jpeg" else (lv >= L)).mean()) for L in levels]
        rows.append({"family": f, "range": f"[{lo:g}, {hi:g}]", "share_pct": round(100 * share[f], 1),
                     "min": round(lv.min(), 4), "max": round(lv.max(), 4),
                     **{f"at_least_L{k + 1}_pct": round(100 * h, 1) for k, h in enumerate(harsher)}})
    r.tables["train_draws"] = pd.DataFrame(rows)
    r.add(S, "training corruption draws", set(share.index) == set(C.SEEN) and in_range
          and all(abs(share[f] - 1 / 3) < 0.02 for f in C.SEEN),
          "30,000 draws from train_seen.yaml: only seen families, about 1/3 each, every level inside its range (table below)")

    def train_seed():
        x = imgs[0]
        torch.manual_seed(7)
        a = [rc(x, ids[0]) for _ in range(5)]
        torch.manual_seed(7)
        b = [rc(x, ids[0]) for _ in range(5)]
        torch.manual_seed(8)
        c = [rc(x, ids[0]) for _ in range(5)]
        same = all(np.array_equal(p, q) for p, q in zip(a, b))
        differ = any(not np.array_equal(p, q) for p, q in zip(a, c))
        return same and differ, ("training corruption follows the torch seed (DataLoader: base_seed + worker_id, new "
                                 f"base_seed each epoch): same seed identical {same}, other seed differs {differ}")
    r.guard(S, "training corruption reproducible from the training seed", train_seed)


def two_view_figure(cfgs: dict, path: Path, k: int = 8) -> None:
    """Clean and corrupted training views, drawn exactly as RandomSeenCorruption does, with the draw shown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = build_train_dataset(cfgs["B2_aug_js"])
    rc = C.RandomSeenCorruption(REPO / TRAIN_SEEN)
    fig, axes = plt.subplots(2, k, figsize=(k * 1.25, 2.9), squeeze=False)
    for col, i in enumerate(evenly(len(ds), k)):
        image_id = ds.image_ids[i]
        x = ds.transform.geometric(ds.load_image(image_id), rng=np.random.default_rng(col))
        rng = np.random.default_rng(100 + col)
        family, level = rc.sample(rng)
        y = C.FAMILIES[family](x, level, rng)
        for row, (img, title) in enumerate(((x, class_of(image_id).replace("_", " ")),
                                            (y, f"{family.replace('gaussian_', '')} {level:.3g}"))):
            ax = axes[row, col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            # class above the clean view, the drawn corruption below the corrupted view (no overlap between rows)
            (ax.set_title if row == 0 else ax.set_xlabel)(title, fontsize=6)
    axes[0, 0].set_ylabel("clean view", fontsize=7)
    axes[1, 0].set_ylabel("corrupted view", fontsize=7)
    fig.suptitle("Training inputs of B1/B2/A*/P (train_seen.yaml): same flips/rotations, one random seen corruption",
                 fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.3)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--n-corruption", type=int, default=200, help="val images for the corruption checks")
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--figures", default="results/figures")
    a = p.parse_args()
    root, sd = REPO / a.root, REPO / a.splits_dir
    tables, figures = REPO / a.tables, REPO / a.figures
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    cfgs = {f.stem: load_config(str(f)) for f in sorted((REPO / "configs/experiments").glob("*.yaml"))}
    for cfg in cfgs.values():   # --root wins over the configs' data.root, for every section and the figure
        cfg.setdefault("data", {})["root"] = str(root)
    m = re.search(r"give `([0-9a-f]{64})`", (REPO / "docs/protocol.md").read_text(encoding="utf-8"))
    expected_fp = m.group(1) if m else None

    r = Report()
    check_splits(r, sd, tables)
    check_protocol(r, cfgs)
    stats = check_inputs(r, cfgs, root, sd)
    check_corruptions(r, root, sd, a.n_corruption, expected_fp)
    two_view_figure(cfgs, figures / "train_two_view_samples.png")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = git_dirty()
    state = {False: "", True: " with uncommitted changes (outside runs/ and results/)"}.get(dirty, " (git state unknown)")
    configs = {EVAL_SUITE: {"version": C.EvalSuite(REPO / EVAL_SUITE).version, "sha256_lf": text_sha256(REPO / EVAL_SUITE)},
               TRAIN_SEEN: {"version": yaml.safe_load((REPO / TRAIN_SEEN).read_text(encoding="utf-8")).get("version"),
                            "sha256_lf": text_sha256(REPO / TRAIN_SEEN)}}
    counts = pd.Series([x["status"] for x in r.rows]).value_counts().to_dict()
    md = ["# Pipeline check and corruption test report (TV2, phase 3)", "",
          f"Generated by `scripts/check_pipeline.py` on {date.today().isoformat()} at commit `{commit}`{state}. "
          "Do not edit by hand.",
          "Corruption configs used (sha256 of the file with LF line endings, the same on every OS): "
          + ", ".join(f"`{Path(p).name}` v{c['version']} `{c['sha256_lf'][:12]}`" for p, c in configs.items()) + ".",
          "No model is run and no test image is decoded. Near-duplicate leakage comes from the final audit "
          "(`scripts/audit_dataset.py` -> `results/tables/dataset_audit.md`, `dataset_duplicates.csv`).", "",
          f"**Result: {counts.get('PASS', 0)} PASS, {counts.get('FAIL', 0)} FAIL, {counts.get('INFO', 0)} INFO.**", ""]
    for section in dict.fromkeys(x["section"] for x in r.rows):
        md += [f"## {section}", "", "| Check | Status | Detail |", "|---|---|---|"]
        md += [f"| {x['check']} | {x['status']} | {x['detail']} |" for x in r.rows if x["section"] == section]
        md.append("")
        if section.startswith("4."):
            md += ["Per condition (val images, eval seed of the suite):", "",
                   md_table(r.tables["conditions"]), "",
                   "Training-time draws (`at_least_Lk_pct` = share of the family's draws at least as severe as eval level Lk):", "",
                   md_table(r.tables["train_draws"]), "",
                   "Training inputs as the two-view models get them: `results/figures/train_two_view_samples.png`. "
                   "Eval conditions: `results/figures/corruption_preview.png`.", ""]
    (tables / "pipeline_check.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    (tables / "pipeline_check.json").write_text(json.dumps(
        {"commit": commit, "code_dirty": dirty, "date": date.today().isoformat(), "configs": configs,
         "summary": counts, "normalised_stats": stats,
         "checks": r.rows, "conditions": r.tables["conditions"].to_dict("records"),
         "train_draws": r.tables["train_draws"].to_dict("records")}, indent=1, default=str),
        encoding="utf-8", newline="\n")
    print(f"\n{counts}. Wrote {tables / 'pipeline_check.md'}, .json and {figures / 'train_two_view_samples.png'}")
    sys.exit(1 if counts.get("FAIL") else 0)


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
