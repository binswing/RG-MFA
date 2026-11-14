"""Grid of every family x level on a few VAL images + PSNR/SSIM table + suite fingerprint.

Use it to calibrate severities (levels of different families should hurt comparably) and
write the fingerprint into configs/corruptions/eval_suite.yaml at the design freeze.

Owner: TV2.  Usage:
    python scripts/preview_corruptions.py --n 8 --write-fingerprint
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--write-fingerprint", action="store_true")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
