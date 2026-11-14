"""TV3 phase-1 smoke test: environment, pretrained ResNet-18 -> 45 classes, one-batch backward,
overfit-one-batch, then train/eval throughput and peak VRAM on this machine.

Owner: TV3.  Usage:
    python scripts/smoke_test.py                  # full run (downloads ImageNet weights once, ~45 MB)
    python scripts/smoke_test.py --quick          # skip the throughput benchmark
    python scripts/smoke_test.py --weights none   # offline: random init, skips the weight check

Writes results/env/smoke_<gpu>.json. Synthetic tensors only, so no dataset is needed.
Throughput EXCLUDES data loading (JPEG decode + corruptions on CPU), which may be the real
bottleneck: re-measure with the real DataLoader once rgmfa.data is implemented.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rgmfa.engine.trainer import param_groups
from rgmfa.models import build_model
from rgmfa.utils.runlog import collect_meta
from rgmfa.utils.seed import seed_everything

REPO = Path(__file__).resolve().parents[1]
NUM_CLASSES = 45
EXPECTED_PARAMS = 11_199_597                 # ResNet-18 without fc (11,176,512) + Linear(512, 45)
TRAIN_IMAGES = 18_900
VAL_IMAGES = 6_300
FINAL_EVAL = 6_300 * (1 + 5 * 3)             # test: clean + 5 families x 3 levels
VAL_FULL = VAL_IMAGES * (1 + 3 * 3)          # per epoch: clean + seen families x 3 levels
VAL_LIGHT = VAL_IMAGES * (1 + 3)             # per epoch: clean + seen families at level 2


class Checks:
    def __init__(self):
        self.rows = []

    def __call__(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
        return ok


def train_step(model, opt, scaler, x, y, amp: bool, device_type: str) -> torch.Tensor:
    with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=amp):
        logits = model(x)["logits"]
    loss = F.cross_entropy(logits.float(), y)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.detach()


def fresh(weights, device, lr_backbone=1e-4, lr_head=5e-4, amp=True):
    model = build_model({"fusion": "layer4", "weights": weights}, NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(param_groups(model, lr_backbone, lr_head), weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    return model, opt, scaler


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def bench_train(weights, device, total_bs: int, amp: bool, warmup: int, steps: int) -> dict:
    free_memory()
    try:
        model, opt, scaler = fresh(weights, device, amp=amp)
        model.train()
        x = torch.randn(total_bs, 3, 224, 224, device=device)
        y = torch.randint(0, NUM_CLASSES, (total_bs,), device=device)
        for _ in range(warmup):
            train_step(model, opt, scaler, x, y, amp, device.type)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            train_step(model, opt, scaler, x, y, amp, device.type)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {"img_per_s": round(total_bs * steps / dt, 1),
                "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    except torch.OutOfMemoryError:
        return {"oom": True}
    finally:
        model = opt = scaler = x = y = None
        free_memory()


def bench_eval(weights, device, bs: int, amp: bool, warmup: int, steps: int) -> dict:
    free_memory()
    try:
        model = build_model({"fusion": "layer4", "weights": weights}, NUM_CLASSES).to(device).eval()
        x = torch.randn(bs, 3, 224, 224, device=device)
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            for _ in range(warmup):
                model(x)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(steps):
                model(x)
            torch.cuda.synchronize()
        return {"img_per_s": round(bs * steps / (time.perf_counter() - t0), 1),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    except torch.OutOfMemoryError:
        return {"oom": True}
    finally:
        model = x = None
        free_memory()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", default="IMAGENET1K_V1", help='"none" for random init (offline)')
    p.add_argument("--quick", action="store_true", help="skip the throughput benchmark")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[16, 32], help="images PER VIEW")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--epochs", type=int, default=25, help="for the GPU-hours estimate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    weights = None if a.weights.lower() == "none" else a.weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not a.no_amp
    seed_everything(a.seed)
    checks = Checks()
    report = {"args": vars(a)}

    # 1. environment ---------------------------------------------------------------------------
    print("== 1. environment")
    meta = collect_meta()
    report["meta"] = meta
    for k in ("python", "torch", "torchvision", "cuda", "cudnn", "gpu", "gpu_mem_total_gb",
              "gpu_mem_free_gb", "gpu_capability", "cpu_count", "git_commit"):
        print(f"  {k:17s} {meta.get(k)}")
    checks("CUDA available", device.type == "cuda", meta.get("gpu") or "CPU only")

    # 2. model ---------------------------------------------------------------------------------
    print("== 2. ResNet-18 -> 45 classes")
    model, opt, scaler = fresh(weights, device, amp=amp)
    n_params = sum(p.numel() for p in model.parameters())
    checks("parameter count", n_params == EXPECTED_PARAMS, f"{n_params:,}")
    checks("classifier is Linear(512, 45)",
           tuple(model.classifier.weight.shape) == (NUM_CLASSES, 512))
    if weights:
        from torchvision.models import ResNet18_Weights
        ref = ResNet18_Weights[weights].get_state_dict(progress=False)["conv1.weight"]
        checks("ImageNet weights loaded", torch.equal(model.backbone.conv1.weight.detach().cpu(), ref))

    # 3. one mini-batch forward/backward (fp32: the AMP GradScaler may legitimately skip its first
    #    steps on overflow, which would make "weights updated" fail for the wrong reason) -----------
    print("== 3. one mini-batch forward / backward / step (fp32)")
    model = opt = scaler = None
    model, opt, scaler = fresh(weights, device, amp=False)
    model.train()
    x = torch.randn(8, 3, 224, 224, device=device)
    y = torch.randint(0, NUM_CLASSES, (8,), device=device)
    out = model(x)
    logits = out["logits"]
    checks("logits shape [8, 45]", tuple(logits.shape) == (8, NUM_CLASSES), str(tuple(logits.shape)))
    checks("logits finite", bool(torch.isfinite(logits).all()))
    checks("gates/agreement None for baseline", out["gates"] is None and out["agreement"] is None)
    loss = F.cross_entropy(logits.float(), y)
    checks("initial loss near ln(45)=3.81", abs(loss.item() - math.log(NUM_CLASSES)) < 1.5, f"{loss.item():.3f}")
    before = {n: p.detach().clone() for n, p in model.named_parameters()
              if n in ("backbone.conv1.weight", "classifier.weight")}
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    for n in before:
        g = dict(model.named_parameters())[n].grad
        checks(f"grad finite and non-zero: {n}", g is not None and bool(torch.isfinite(g).all()) and g.abs().sum() > 0)
    scaler.step(opt)
    scaler.update()
    for n, w in before.items():
        checks(f"weights updated: {n}", not torch.equal(w, dict(model.named_parameters())[n].detach()))
    groups = {g["name"]: g["lr"] for g in opt.param_groups}
    checks("param groups lr", groups == {"backbone": 1e-4, "head": 5e-4}, str(groups))
    model = opt = scaler = None
    free_memory()

    # 4. overfit one batch ---------------------------------------------------------------------
    print("== 4. overfit one fixed batch of 16 (60 steps)")
    seed_everything(a.seed)
    model, opt, scaler = fresh(weights, device, amp=amp)
    model.train()
    x = torch.randn(16, 3, 224, 224, device=device)
    y = torch.randint(0, NUM_CLASSES, (16,), device=device)
    curve = []
    for step in range(60):
        loss = train_step(model, opt, scaler, x, y, amp, device.type)
        if step % 10 == 0 or step == 59:
            curve.append((step, round(loss.item(), 4)))
    print("  loss curve " + "  ".join(f"{s}:{l}" for s, l in curve))
    report["overfit_curve"] = curve
    checks("loss falls below 10% of start", curve[-1][1] < 0.1 * curve[0][1], f"{curve[0][1]} -> {curve[-1][1]}")
    model = opt = scaler = x = y = None
    free_memory()

    # 5. throughput + VRAM ---------------------------------------------------------------------
    if device.type == "cuda" and not a.quick:
        print(f"== 5. throughput (AMP={amp}, cudnn.benchmark={torch.backends.cudnn.benchmark}, synthetic data)")
        rows = []
        for bs in a.batch_sizes:
            for views in (1, 2):
                r = bench_train(weights, device, bs * views, amp, warmup=5, steps=20)
                rows.append({"mode": "train", "per_view_bs": bs, "views": views, **r})
        ev = bench_eval(weights, device, 128, amp, warmup=3, steps=10)
        rows.append({"mode": "eval", "per_view_bs": 128, "views": 1, **ev})
        report["benchmark"] = rows
        print(f"  {'mode':6s} {'bs/view':>7s} {'views':>5s} {'img/s':>8s} {'peak GB':>8s}")
        for r in rows:
            peak = r.get("peak_reserved_gb", "-")
            ips = "OOM" if r.get("oom") else r["img_per_s"]
            print(f"  {r['mode']:6s} {r['per_view_bs']:>7d} {r['views']:>5d} {ips!s:>8s} {peak!s:>8s}")

        # GPU-hours per run, compute only (data loading excluded)
        est = []
        if not ev.get("oom"):
            eval_ips = ev["img_per_s"]
            for r in rows:
                if r["mode"] != "train" or r.get("oom"):
                    continue
                train_s = a.epochs * TRAIN_IMAGES * r["views"] / r["img_per_s"]
                for val_name, val_n in (("full", VAL_FULL), ("light", VAL_LIGHT)):
                    val_s = a.epochs * val_n / eval_ips
                    est.append({"per_view_bs": r["per_view_bs"], "views": r["views"], "val_per_epoch": val_name,
                                "hours_per_run": round((train_s + val_s + FINAL_EVAL / eval_ips) / 3600, 2)})
        report["estimate_hours_per_run"] = est
        if est:
            print(f"  estimated GPU-hours per {a.epochs}-epoch run (compute only):")
            for e in est:
                print(f"    bs/view={e['per_view_bs']:<3d} views={e['views']}  val={e['val_per_epoch']:5s}  {e['hours_per_run']} h")
    else:
        print("== 5. throughput skipped" + (" (no CUDA)" if device.type != "cuda" else " (--quick)"))

    # report ----------------------------------------------------------------------------------
    report["checks"] = checks.rows
    slug = re.sub(r"[^a-z0-9]+", "_", (meta.get("gpu") or "cpu").lower()).strip("_")
    out = Path(a.out) if a.out else REPO / "results" / "env" / f"smoke_{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    failed = [c["check"] for c in checks.rows if not c["ok"]]
    print(f"== {len(checks.rows) - len(failed)}/{len(checks.rows)} checks passed; report -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
