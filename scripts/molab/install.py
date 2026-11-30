"""Install RG-MFA on molab without touching molab's torch (scripts/molab/README.md, cell 3).

A molab notebook runs in /tmp/uv-venv, which is rebuilt every session, with torch 2.11.0+cu130 preinstalled
for its Blackwell GPU (sm_120). The team pin, torch 2.14.1+cu126 (requirements-lock.txt), has no sm_120
kernels, so molab keeps its own torch: its version and CUDA build go in as constraints, and the script
fails if either changes. Every other package is constrained to requirements-lock.txt, above all Pillow,
OpenCV and numpy, which decide the decoded and corrupted pixels (cell 4 checks them against the suite
fingerprint). torchvision comes at the version that matches molab's torch.

What the team's LiDAR project saw on molab (13 Nov 2026): the preinstalled torch can be imported from the
notebook's environment but is not installed *in* it, so `uv pip install` adds its own copy of the same
version and CUDA build. That is fine; a different version or CUDA build is not.

    python scripts/molab/install.py

Owner: TV3.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "requirements-lock.txt"
TORCH_PACKAGES = ("torch", "torchvision", "torchaudio")
PIXEL_PACKAGES = ("pillow", "opencv-python-headless", "numpy")   # decide the pixels: must equal the lock
EXTRA = ("huggingface_hub",)                                      # molab only: stores the runs (scripts/hf_runs.py)

STATE_CODE = f"""
import importlib.metadata as m, json, os
state = {{"packages": {{}}, "torch": None}}
for name in {TORCH_PACKAGES + PIXEL_PACKAGES!r}:
    try: state["packages"][name] = m.version(name)
    except m.PackageNotFoundError: pass
try:
    import torch
    state["torch"] = {{"version": torch.__version__, "cuda": torch.version.cuda,
                      "path": os.path.dirname(torch.__file__)}}
except Exception as err:
    state["torch_error"] = repr(err)
print(json.dumps(state))
"""


def _name(requirement: str) -> str:
    return re.split(r"[=<>!~;\[\s@]", requirement, maxsplit=1)[0].strip().lower().replace("_", "-")


def lock_constraints(lock_text: str) -> list[str]:
    """requirements-lock.txt without pip options and without the torch build (molab keeps its own)."""
    out = []
    for line in lock_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = _name(line)
        if name in TORCH_PACKAGES or name.startswith("nvidia-") or name == "triton":
            continue
        out.append(line)
    return out


def locked_versions(lock_text: str) -> dict[str, str]:
    return {_name(line): line.split("==", 1)[1] for line in lock_constraints(lock_text) if "==" in line}


def torch_state() -> dict:
    """The torch and pixel packages as a fresh interpreter sees them (so nothing is cached)."""
    out = subprocess.run([sys.executable, "-c", STATE_CODE], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def verdict(before: dict, after: dict, returncode: int, locked: dict[str, str]) -> tuple[int, str]:
    """Exit code and message for the state before and after the install."""
    torch_before = {k: v for k, v in before["packages"].items() if k in TORCH_PACKAGES}
    torch_after = {k: after["packages"].get(k) for k in torch_before}
    same_build = (torch_after == torch_before and after["torch"] is not None
                  and (after["torch"]["version"], after["torch"]["cuda"])
                  == (before["torch"]["version"], before["torch"]["cuda"]))
    if returncode != 0:
        return 1, ("INSTALL FAILED (see the installer output). torch is unchanged." if same_build else
                   "INSTALL FAILED and torch changed; report this before doing anything else.")
    if not same_build:
        return 1, "WARNING: the version or CUDA build of a torch package changed. Stop here and report this."
    wrong = {name: (after["packages"].get(name), locked.get(name)) for name in PIXEL_PACKAGES
             if after["packages"].get(name) != locked.get(name)}
    if wrong:
        return 1, ("WARNING: these packages differ from requirements-lock.txt (installed, locked): "
                   f"{wrong}. They change the corrupted pixels. Stop here and report this.")
    build = f"torch {after['torch']['version']} (CUDA {after['torch']['cuda']})"
    vision = after["packages"].get("torchvision", "missing")
    copy = (f" The installer added its own copy, imported from {after['torch']['path']}."
            if after["torch"]["path"] != before["torch"]["path"] else "")
    return 0, (f"install OK: {build}, torchvision {vision}; Pillow, OpenCV and numpy as locked.{copy}")


def main() -> int:
    before = torch_state()
    if before["torch"] is None:
        print(f"torch cannot be imported ({before.get('torch_error')}); this script expects molab's preinstalled "
              "torch. Nothing done.")
        return 1
    print(f"before: {before}")
    lock_text = LOCK.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp:
        torch_pins = Path(tmp) / "torch.txt"
        torch_pins.write_text("".join(f"{name}=={version}\n" for name, version in before["packages"].items()
                                      if name in TORCH_PACKAGES))
        locked = Path(tmp) / "lock.txt"
        locked.write_text("\n".join(lock_constraints(lock_text)) + "\n")
        if shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            cmd = [sys.executable, "-m", "pip", "install"]
        cmd += ["-c", str(torch_pins), "-c", str(locked), "-e", f"{REPO}[dev]", *EXTRA]
        print("running:", " ".join(cmd), flush=True)
        returncode = subprocess.run(cmd).returncode

    after = torch_state()
    print(f"after:  {after}")
    code, message = verdict(before, after, returncode, locked_versions(lock_text))
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
