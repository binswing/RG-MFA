"""One training loop for every config (B0..P, X).  Owner: TV3.

- Param groups: backbone at lr_backbone, the head at lr_head; AdamW; linear warm-up for
  `warmup_epochs`, then cosine to 0 at the end of `epochs` (per optimizer step). No early stopping.
- two_view: concatenate the clean and corrupted views into ONE batch (BatchNorm sees both, as in
  AugMix), split the logits, then call losses.total_loss. B0 (single view) uses plain cross-entropy.
- Every epoch: validate on clean val + all nine seen-corrupted val conditions (unseen NEVER), with
  TV4's evaluate_model / evaluate_predictions, so the selection score is computed exactly as in the
  evaluation reports. Append to runs/<id>/log.csv (gate mean/entropy for gated models; for P also
  agreement mean/std per scale, which starts near 0 and must move away from it for A2 vs P to test
  agreement, see docs/protocol.md section 5), save last.pt (resume) and best.pt (by cfg.select.metric).
- Checkpoint = {state_dict, config, meta, epoch, best_val}: plain Python types and tensors only, so
  torch.load(weights_only=True) and rgmfa.engine.evaluator.load_checkpoint accept it.
- Per-epoch validation: 6,296 val images x 10 conditions = 62,960 inferences. All conditions share one
  DataLoader (batches never mix conditions), so Windows spawns workers once per epoch, not per condition.
  It runs under AMP when train.amp is on; the official numbers come from scripts/evaluate.py (fp32).
- Reproducibility: seed_everything(seed); the shuffle order and the DataLoader worker seeds come from a
  generator re-seeded every epoch, so a resumed run sees the same batches and augmentations as an
  uninterrupted one (up to cuDNN non-determinism).
"""
from __future__ import annotations

import copy
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HEAD_PREFIXES = ("projector.", "fusion.", "classifier.")      # see rgmfa/models/__init__.py
GATED_FUSIONS = ("gate", "agreement_gate")                    # A2, P: the only models with a gate to balance
LOG_FIELDS = ("epoch", "lr_backbone", "lr_head", "train_loss", "train_ce", "train_js", "train_gate_bal", "train_acc",
              "val_clean_acc", "val_seen_acc", "val_selection", "best_selection", "is_best",
              "gate_l2", "gate_l3", "gate_l4", "gate_entropy",
              "agreement_l2", "agreement_l3", "agreement_l4", "agreement_std",
              "train_img_per_s", "epoch_seconds", "peak_gpu_gib")
# May differ when a run is resumed on another machine; everything else must match the saved config.
RESUME_FREE_KEYS = (("data", "root"), ("data", "num_workers"), ("eval", "batch_size"), ("train", "resume"))


def param_groups(model: torch.nn.Module, lr_backbone: float, lr_head: float) -> list[dict]:
    """AdamW groups by name prefix: backbone.* at lr_backbone, the head (projector.*, fusion.*,
    classifier.*) at lr_head. Fails loudly if a model breaks the naming convention, so a new module
    cannot silently land in the wrong learning-rate group."""
    stray = [n for n, _ in model.named_parameters() if not n.startswith(("backbone.", *HEAD_PREFIXES))]
    if stray:
        raise ValueError(f"parameters outside backbone./projector./fusion./classifier.: {stray[:3]}")
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if n.startswith(HEAD_PREFIXES) and p.requires_grad]
    if not backbone or not head:
        raise ValueError("model must expose backbone.* and head (projector.* / fusion.* / classifier.*) parameters")
    return [{"params": backbone, "lr": lr_backbone, "name": "backbone"},
            {"params": head, "lr": lr_head, "name": "head"}]


def lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warm-up to 1, then cosine from 1 to 0 at total_steps."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# --------------------------------------------------------------------------- validation data
class ConditionStack(Dataset):
    """Every val condition dataset behind one index range, so one persistent DataLoader serves them all.
    Items are the condition datasets' own items (TV2's corruption and transform), unchanged."""

    def __init__(self, datasets: dict):
        self.keys = list(datasets)
        self.datasets = [datasets[k] for k in self.keys]
        self.offsets = np.cumsum([0] + [len(d) for d in self.datasets])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, index: int) -> dict:
        c = int(np.searchsorted(self.offsets, index, side="right") - 1)
        return self.datasets[c][index - int(self.offsets[c])]

    def batches(self, batch_size: int) -> tuple[list[list[int]], dict]:
        """Batch sampler that never mixes conditions, plus {condition key: number of batches}."""
        batches, counts = [], {}
        for key, start, stop in zip(self.keys, self.offsets[:-1], self.offsets[1:]):
            span = range(int(start), int(stop))
            chunk = [list(span[i:i + batch_size]) for i in range(0, len(span), batch_size)]
            batches += chunk
            counts[key] = len(chunk)
        return batches, counts


class _Take:
    """The next `n` batches of a shared iterator: one condition's share of the stacked loader."""

    def __init__(self, iterator, n: int):
        self.iterator, self.n = iterator, n

    def __iter__(self):
        for _ in range(self.n):
            yield next(self.iterator)


def validate(model, loader, counts: dict, suite_cfg: dict, class_names: list[str], device, amp: bool):
    """-> (evaluate_predictions report, rows) on clean + seen val, through TV4's evaluator functions."""
    from rgmfa.engine.evaluator import evaluate_model, evaluate_predictions

    iterator = iter(loader)
    loaders = {key: _Take(iterator, n) for key, n in counts.items()}
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        rows = evaluate_model(model, loaders, num_classes=len(class_names), device=device)
    return evaluate_predictions(rows, suite_cfg, class_names), rows


def _signal_stats(rows: list[dict]) -> dict:
    """Mean gate weight per scale + mean gate entropy; mean agreement per scale + its overall SD."""
    out = {}
    gates = [r["gates"] for r in rows if "gates" in r]
    if gates:
        g = np.asarray(gates, dtype=np.float64)
        out.update({f"gate_l{i + 2}": float(g[:, i].mean()) for i in range(3)})
        out["gate_entropy"] = float(-(g * np.log(np.clip(g, 1e-12, None))).sum(axis=1).mean())
    agreement = [r["agreement"] for r in rows if "agreement" in r]
    if agreement:
        a = np.asarray(agreement, dtype=np.float64)
        out.update({f"agreement_l{i + 2}": float(a[:, i].mean()) for i in range(3)})
        out["agreement_std"] = float(a.std())
    return out


# --------------------------------------------------------------------------- checkpoints and logs
def _plain(obj):
    """JSON round trip: plain Python types only (weights_only loading, readable meta.json)."""
    return json.loads(json.dumps(obj, default=str))


def _save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)                     # never leave a half-written checkpoint behind


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _without(cfg: dict, keys) -> dict:
    out = copy.deepcopy(cfg)
    for section, key in keys:
        out.get(section, {}).pop(key, None)
    return out


def _read_log(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_log(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=LOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _check_cfg(cfg: dict) -> None:
    t = cfg["train"]
    if t.get("optimizer", "adamw") != "adamw" or t.get("scheduler", "cosine") != "cosine":
        raise ValueError("only optimizer: adamw and scheduler: cosine are implemented")
    if cfg.get("select", {}).get("metric", "mean_clean_and_seen_val_acc") != "mean_clean_and_seen_val_acc":
        raise ValueError("only select.metric: mean_clean_and_seen_val_acc is implemented (protocol section 4)")
    if t.get("two_view") and not t.get("corruption"):
        raise ValueError("two_view training needs train.corruption")
    if not t.get("two_view") and float(t.get("consistency_lambda", 0.0)) != 0.0:
        raise ValueError("consistency_lambda > 0 needs two_view: true")
    balance = float(t.get("gate_balance_weight", 0.0))
    if balance < 0:
        raise ValueError("gate_balance_weight must be >= 0")
    if balance > 0 and cfg.get("model", {}).get("fusion") not in GATED_FUSIONS:
        raise ValueError(f"gate_balance_weight > 0 needs a gated fusion {GATED_FUSIONS}; this model has no gate")
    if balance > 0 and not t.get("two_view"):
        raise ValueError("gate_balance_weight > 0 needs two_view: true (single-view training has no balance term)")


# --------------------------------------------------------------------------- training
def train(cfg: dict, seed: int, run_dir: str, provenance: dict | None = None) -> dict:
    """Train cfg (resolved, see rgmfa.utils.config.load_config) with `seed` into run_dir.

    run_dir gets config.yaml, meta.json, log.csv, last.pt and best.pt. With train.resume and an
    existing last.pt the run continues where it stopped; the saved config must match.
    Returns {"run_dir", "best_epoch", "best_selection", "epochs"}."""
    import yaml

    from rgmfa.data.corruptions import EvalSuite
    from rgmfa.data.dataset import build_train_dataset, condition_datasets, resolve_path
    from rgmfa.engine.evaluator import load_suite
    from rgmfa.losses import total_loss
    from rgmfa.models import build_model
    from rgmfa.utils.runlog import collect_meta
    from rgmfa.utils.seed import seed_everything, worker_init_fn

    run_dir = Path(run_dir)
    cfg = copy.deepcopy(cfg)
    cfg["seed"], cfg["run_id"] = int(seed), run_dir.name
    _check_cfg(cfg)
    t, d = cfg["train"], cfg["data"]
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    amp = bool(t.get("amp", True)) and cuda
    two_view, lam = bool(t.get("two_view")), float(t.get("consistency_lambda", 0.0))
    gate_bal_w = float(t.get("gate_balance_weight", 0.0))
    accum = max(1, int(t.get("grad_accum", 1)))
    epochs = int(t["epochs"])

    last_path, best_path, log_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "log.csv"
    resume = bool(t.get("resume")) and last_path.is_file()
    if not resume and (best_path.exists() or log_path.exists()):
        raise FileExistsError(f"{run_dir} already holds a run; resume it (train.resume) or use a new directory")
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    # ---- data
    train_ds = build_train_dataset(cfg)
    class_names = list(train_ds.classes)
    num_classes = int(d.get("num_classes", 45))
    if len(class_names) != num_classes:
        raise ValueError(f"{len(class_names)} classes in the split files, config says {num_classes}")
    suite_path = resolve_path(cfg.get("eval", {}).get("suite", "configs/corruptions/eval_suite.yaml"))
    suite = EvalSuite(suite_path)
    val_sets = condition_datasets(cfg, "val", suite)                 # clean + seen only; fingerprint check
    workers = int(d.get("num_workers", 0))
    generator = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=int(t["batch_size"]), shuffle=True, drop_last=True,
                              num_workers=workers, generator=generator, worker_init_fn=worker_init_fn,
                              pin_memory=cuda)
    stack = ConditionStack(val_sets)
    val_batches, val_counts = stack.batches(int(cfg.get("eval", {}).get("batch_size", 128)))
    # Not persistent: train and val workers then never coexist (at most `workers` extra processes, which
    # keeps a 16 GB Windows machine below its commit limit); one spawn per epoch costs a few seconds.
    val_loader = DataLoader(stack, batch_sampler=val_batches, num_workers=workers, pin_memory=cuda)
    suite_cfg = load_suite(suite_path)
    steps_per_epoch = len(train_loader) // accum
    if steps_per_epoch < 1:
        raise ValueError("fewer training batches than grad_accum: lower train.batch_size")
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(round(float(t.get("warmup_epochs", 0)) * steps_per_epoch))

    # ---- model and optimizer
    model = build_model(cfg["model"], num_classes).to(device)
    opt = torch.optim.AdamW(param_groups(model, float(t["lr_backbone"]), float(t["lr_head"])),
                            weight_decay=float(t.get("weight_decay", 0.0)))
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    start_epoch, step, best, best_epoch = 0, 0, -math.inf, None
    if resume:
        state = _load(last_path)
        if _without(state["config"], RESUME_FREE_KEYS) != _without(_plain(cfg), RESUME_FREE_KEYS):
            raise ValueError(f"{last_path} was trained with a different config; use a new run directory")
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng_cpu"])
        if cuda and state.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(state["rng_cuda"], device)
        start_epoch, step = state["epoch"] + 1, state["step"]
        best, best_epoch = state["best_val"]["selection_score"], state["best_val"]["epoch"]
        log_rows = [r for r in _read_log(log_path) if int(r["epoch"]) <= state["epoch"]]
        print(f"Resuming {run_dir.name} after epoch {state['epoch']} (best {best:.4f} at epoch {best_epoch})")
    else:
        log_rows = []
        (run_dir / "config.yaml").write_text(yaml.safe_dump(_plain(cfg), sort_keys=False), encoding="utf-8")
        meta = _plain({**collect_meta(cfg), "run_id": run_dir.name, "seed": int(seed), **(provenance or {})})
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    train_seconds = float(meta.get("train_seconds", 0.0))

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        generator.manual_seed(int(seed) * 100_003 + epoch)        # shuffle + worker seeds for this epoch
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        sums = {"loss": 0.0, "ce": 0.0, "js": 0.0, "gate_bal": None, "correct": 0, "n": 0}
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            if i >= steps_per_epoch * accum:
                break
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lr_factor(step, total_steps, warmup_steps)
            y = batch["label"].to(device, non_blocking=True)
            x = batch["image"].to(device, non_blocking=True)
            if two_view:
                x = torch.cat([x, batch["image_aug"].to(device, non_blocking=True)])
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                logits = out["logits"]
                gates = out.get("gates")
            if two_view:
                logits_clean, logits_aug = logits.split(len(y))
                loss, parts = total_loss(logits_clean, logits_aug, y, lam, gates=gates, gate_balance_weight=gate_bal_w)
            else:
                logits_clean = logits
                loss = F.cross_entropy(logits.float(), y)
                parts = {"ce": float(loss.detach()), "js": None, "gate_bal": None}
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}, batch {i}")
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
            n = len(y)
            sums["n"] += n
            sums["loss"] += float(loss.detach()) * n
            sums["ce"] += parts["ce"] * n
            sums["js"] += (parts["js"] or 0.0) * n
            if parts["gate_bal"] is not None:                    # gated models only; logged even when not trained on
                sums["gate_bal"] = (sums["gate_bal"] or 0.0) + parts["gate_bal"] * n
            sums["correct"] += int((logits_clean.detach().argmax(1) == y).sum())
        train_time = time.perf_counter() - t0

        report, rows = validate(model, val_loader, val_counts, suite_cfg, class_names, device, amp)
        summary = report["summary"]
        selection = float(summary["selection_score"])
        is_best = selection > best
        if is_best:
            best, best_epoch = selection, epoch
        best_val = {"epoch": best_epoch, "selection_score": best}
        epoch_seconds = time.perf_counter() - t0
        train_seconds += epoch_seconds
        log_rows.append({
            "epoch": epoch,
            "lr_backbone": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[1]["lr"],
            "train_loss": sums["loss"] / sums["n"], "train_ce": sums["ce"] / sums["n"],
            "train_js": sums["js"] / sums["n"] if two_view else None,
            "train_gate_bal": None if sums["gate_bal"] is None else sums["gate_bal"] / sums["n"],
            "train_acc": sums["correct"] / sums["n"],
            "val_clean_acc": summary["clean_accuracy"], "val_seen_acc": summary["seen_accuracy"],
            "val_selection": selection, "best_selection": best, "is_best": int(is_best),
            **_signal_stats(rows),
            "train_img_per_s": sums["n"] * (2 if two_view else 1) / train_time,
            "epoch_seconds": epoch_seconds,
            "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
        })
        if is_best:
            _save({"state_dict": model.state_dict(), "config": _plain(cfg), "meta": meta, "epoch": epoch,
                   "best_val": {**best_val, "clean_accuracy": summary["clean_accuracy"],
                                "seen_accuracy": summary["seen_accuracy"]}}, best_path)
        _save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "scaler": scaler.state_dict(),
               "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(device) if cuda else None,
               "config": _plain(cfg), "epoch": epoch, "step": step, "best_val": best_val}, last_path)
        _write_log(log_path, log_rows)
        meta.update(train_seconds=round(train_seconds, 1), epochs_done=epoch + 1,
                    best_epoch=best_epoch, best_selection=best)
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"[{run_dir.name}] epoch {epoch + 1}/{epochs}  loss {log_rows[-1]['train_loss']:.4f}  "
              f"train acc {log_rows[-1]['train_acc']:.4f}  val clean {summary['clean_accuracy']:.4f}  "
              f"seen {summary['seen_accuracy']:.4f}  sel {selection:.4f}{'  *' if is_best else ''}  "
              f"({epoch_seconds:.0f}s)", flush=True)

    meta.update(finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                gpu_hours=round(train_seconds / 3600, 3) if cuda else None)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"run_dir": str(run_dir), "best_epoch": best_epoch, "best_selection": best, "epochs": epochs}
