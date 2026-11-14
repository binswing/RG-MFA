"""Check that this machine's data is identical to the team's committed data/splits (read-only, fast).

1. every file in data/splits/SHA256SUMS matches (split lists, exclusions, manifest);
2. every image in manifest.csv exists and has the recorded sha256 (or an evenly spaced --sample);
3. no extra or missing JPEGs under --root;
4. this machine's libraries (Pillow, OpenCV, numpy) decode, resize and corrupt the fingerprint probe images
   exactly as the eval suite's fingerprint says. Before the design freeze the yaml has no fingerprint yet:
   the value is printed so teammates can compare theirs.
Prints the data version (sha256 of manifest.csv) that runs log. Exit code 1 on any problem.
Run it after `git pull` / scripts/download_data.py, and with --sample at the start of a Kaggle/Colab session.

Owner: TV2.  Usage:
    python scripts/verify_data.py                     # all 31,500 images (~1 min)
    python scripts/verify_data.py --sample 500        # quick check
"""
import argparse
import sys
from pathlib import Path

from rgmfa.data.corruptions import EvalSuite, FingerprintMismatch
from rgmfa.data.dataset import fingerprint_probe
from rgmfa.data.splits import SPLITS, file_sha256, read_exclusions, read_split, verify_data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml")
    p.add_argument("--sample", type=int, default=None, help="hash only this many evenly spaced images")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    splits_dir = Path(a.splits_dir)
    problems = verify_data(a.root, splits_dir, sample=a.sample, workers=a.workers)
    if (splits_dir / "manifest.csv").is_file():
        sizes = ", ".join(f"{s} {len(read_split(splits_dir, s))}" for s in SPLITS)
        print(f"Splits: {sizes}, excluded {len(read_exclusions(splits_dir))}")
        print(f"Data version (sha256 of manifest.csv): {file_sha256(splits_dir / 'manifest.csv')}")

    suite = EvalSuite(a.suite)
    try:
        fp = suite.verify(fingerprint_probe(a.root, splits_dir))
        state = "matches the yaml" if suite.expected_fingerprint else \
            "the yaml has none yet: compare it with a teammate's before the design freeze"
        print(f"Eval suite v{suite.version} fingerprint on this machine: {fp} ({state})")
    except FingerprintMismatch as e:
        problems.append(str(e))
    except OSError as e:                     # probe images missing: already reported as image problems
        problems.append(f"suite fingerprint not checked: {e}")

    if problems:
        print("PROBLEMS:\n" + "\n".join("  - " + x for x in problems))
        print("Fix: `git checkout -- data/splits` for split files; scripts/download_data.py for images; "
              "`pip install -e .` for the pinned Pillow/OpenCV. Never edit data/raw or the split files by hand.")
        sys.exit(1)
    print(f"OK: data matches the committed manifest ({'sample of ' + str(a.sample) if a.sample else 'all images'}).")


if __name__ == "__main__":
    main()
