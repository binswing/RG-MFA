"""Build a standalone LNCS source tree and machine-readable tables for one split."""
import csv
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from rgmfa.engine.evaluator import REPO
from rgmfa.engine.reports import MODELS, PAIRS, QUESTIONS, common_seeds, read_runs, write_csv

METRICS = ("clean_accuracy", "seen_accuracy", "unseen_accuracy", "mean_corrupted_accuracy",
           "clean_macro_f1", "seen_macro_f1", "unseen_macro_f1", "mean_corrupted_macro_f1", "worst_condition_accuracy",
           "accuracy_drop_pp", "selection_score")


SPLIT_NAME = {"val": "validation", "test": "test"}


def measured_table(path, caption, headers, rows, columns=None):
    """An LNCS table with the label tab:<file name>. `columns`: LaTeX alignment, by default one left column and numbers."""
    lines = [r"\begin{table}[tb]", r"\caption{" + caption + "}", r"\label{tab:" + path.stem + "}", r"\centering",
             r"\setlength{\tabcolsep}{5pt}",               # llncs sets 1.4pt, too tight for columns of numbers
             r"\begin{tabular}{" + (columns or "l" + "r" * (len(headers) - 1)) + "}", r"\toprule",
             " & ".join(headers) + r"\\", r"\midrule"]
    lines.extend(" & ".join(row) + r"\\" for row in rows)
    path.write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]), encoding="utf-8")


def read_timing(path, runs):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Efficiency CSV has no measurements")
    by_run = {r["metadata"]["run_id"]: r["metadata"].get("checkpoint_sha256") for r in runs.values()}
    protocol = ("device", "torch_version", "cuda_version", "driver", "threads", "dtype", "image_size",
                "warmup", "iterations", "repeats", "scope")
    used = set()
    for r in rows:
        key = (r["model_id"], r["batch_size"])
        if (by_run.get(r["run_id"]) != r["checkpoint_sha256"] or key in used or
            not r["run_id"].startswith(r["model_id"] + "_seed") or any(r[k] != rows[0][k] for k in protocol)):
            raise ValueError("Supply comparable timing on one checkpoint per model and batch from these runs")
        used.add(key)
    return rows


def summaries(runs, split, tables, tex):
    main, conditions, severity, provenance = [], [], [], []
    formatted = {}
    for model in MODELS:
        seeds = sorted(seed for m, seed in runs if m == model)
        if not seeds:
            continue
        row = dict(model_id=model, split=split, n_seeds=len(seeds), seed_ids=" ".join(map(str, seeds)))
        seed_scores = []
        for seed in seeds:
            report = runs[model, seed]
            cells = report["conditions"]
            f1 = {g: [c["macro_f1"] for c in cells if c["group"] == g] for g in ("seen", "unseen")}
            seed_scores.append({**report["summary"], **{f"{g}_macro_f1": np.mean(v) if v else None for g, v in f1.items()}})
            meta = report["metadata"]
            identity = dict(model_id=model, seed=seed, split=split)
            provenance.append(dict(**identity, run_id=meta["run_id"], code_commit=meta.get("code_commit"),
                                   checkpoint_inference=bool(meta.get("checkpoint_inference")),
                                   checkpoint_sha256=meta.get("checkpoint_sha256"),
                                   suite_sha256=meta["suite"]["sha256"], split_sha256=meta["split_list"]["sha256"],
                                   classes_sha256=meta["classes"]["sha256"], selection_score=report["summary"]["selection_score"]))
            for c in cells:
                conditions.append(dict(**identity, condition=c["condition"], group=c["group"],
                                       level_idx=c["level_idx"], n_images=c["n_samples"],
                                       accuracy_pct=100*c["accuracy"], macro_f1_pct=100*c["macro_f1"]))
            for level in range(3):
                for group in ("seen", "unseen"):
                    group_cells = [c for c in cells if c["level_idx"] == level and c["group"] == group]
                    if group_cells:
                        severity.append(dict(**identity, severity=level+1, group=group, n_families=len(group_cells),
                                             accuracy_pct=100*np.mean([c["accuracy"] for c in group_cells]),
                                             macro_f1_pct=100*np.mean([c["macro_f1"] for c in group_cells])))
        for metric in METRICS:
            drop = metric == "accuracy_drop_pp"
            unit = "pp" if drop else "pct"
            name = "accuracy_drop" if drop else metric
            values = np.asarray([s[metric] for s in seed_scores if s[metric] is not None]) * (1 if drop else 100)
            mean = float(values.mean()) if len(values) else None
            sd = float(values.std(ddof=1)) if len(values) > 1 else None
            row[f"{name}_mean_{unit}"], row[f"{name}_sd_{unit}"] = mean, sd
            cell = r"\NA" if mean is None else f"{mean:.2f}"
            formatted[model, metric] = cell + (r"$\pm$" + f"{sd:.2f}" if sd is not None else "")
        main.append(row)
    for name, rows in [("main_results", main), ("conditions", conditions), ("severity", severity), ("run_index", provenance)]:
        write_csv(tables / f"{name}.csv", rows)
    for filename, score, metrics, headers in [
        ("main", "Accuracy", METRICS[:4], ["Clean", "Seen", "Unseen", "Overall"]),
        ("supporting", "Macro-F1", METRICS[4:8], ["Clean", "Seen", "Unseen", "Overall"])]:
        measured_table(tex / f"{filename}.tex", f"{score} on the {SPLIT_NAME[split]} split in percent: "
                       r"mean $\pm$ sample SD over $R$ training seeds. Overall averages all corrupted conditions.",
                       ["Model", "$R$"] + headers,
                       [[r["model_id"], str(r["n_seeds"])] + [formatted[r["model_id"], m] for m in metrics] for r in main])


def variant_rows(variants):
    """One row per variant run (lambda grid, data fraction, ...): kept out of the main tables, listed here."""
    rows = []
    for v in sorted(variants, key=lambda v: (v["model_id"], v["variant"], v["seed"])):
        summary, meta = v["report"]["summary"], v["report"]["metadata"]
        rows.append(dict(run_id=v["run_id"], model_id=v["model_id"], variant=v["variant"], seed=v["seed"],
                         suite_complete=v["report"]["suite_complete"],
                         checkpoint_inference=bool(meta.get("checkpoint_inference")),
                         **{f"{m}_pct": None if summary.get(m) is None else 100 * summary[m]
                            for m in ("clean_accuracy", "seen_accuracy", "selection_score")}))
    return rows


def aggregate(root, split, out, efficiency=None):
    variants = []
    runs = read_runs(root, split, variants)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a fresh report directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        bundle = Path(tmp) / "report"
        paper, tables = bundle / "paper", bundle / "tables"
        shutil.copytree(REPO / "paper", paper, ignore=shutil.ignore_patterns(
            "figures", "main.pdf", "main.aux", "main.log", "main.out", "main.bbl", "main.blg"))
        tex = paper / "tables"
        summaries(runs, split, tables, tex)
        if variants:
            write_csv(tables / "variant_runs.csv", variant_rows(variants))
        ablation, ablation_tex = [], []
        metrics = ("clean_accuracy", "seen_accuracy", "unseen_accuracy", "mean_corrupted_accuracy", "selection_score")
        analysis = [r"\paragraph{Evaluation coverage.} " + f"These tables summarize {len(runs)} completed {split} runs. "
                    + "Each row uses the same split, class order and corruption suite. Dashes indicate unavailable measurements."]
        for a, b, component in PAIRS:
            shared = common_seeds(runs, a, b)
            row = dict(baseline=a, variant=b, component=component, n_seeds=len(shared), seed_ids=" ".join(map(str, shared)))
            for m in metrics:
                delta = [runs[b,s]["summary"][m] - runs[a,s]["summary"][m] for s in shared
                         if runs[b,s]["summary"][m] is not None]
                row[m + "_delta_pp"] = 100 * np.mean(delta) if delta else None
            ablation.append(row)
            if shared:
                ablation_tex.append([a, b, QUESTIONS[component]] + [
                    r"\NA" if row[m+"_delta_pp"] is None else f"${row[m+'_delta_pp']:+.2f}$" for m in metrics[:3]])
                if split == "val" and b == "P" and a in ("B2", "A2"):
                    analysis.append(f"Against {a}, P changed the validation selection score by {row['selection_score_delta_pp']:+.2f} "
                                    f"percentage points across {len(shared)} paired training seeds.")
        write_csv(tables / "ablation.csv", ablation)
        measured_table(tex / "ablation.tex", f"Ablation on the {SPLIT_NAME[split]} split: accuracy of the later model minus the earlier one in "
                       "percentage points, over the matched seeds. Tests: the part that changes, and the research question or hypothesis it answers.",
                       ["Earlier", "Later", "Tests", "Clean", "Seen", "Unseen"], ablation_tex, "lllrrr")
        timing_tex = []
        if efficiency:
            timing = read_timing(efficiency, runs)
            write_csv(tables / "efficiency.csv", timing)
            batches = sorted({int(r["batch_size"]) for r in timing})
            cells = {(r["model_id"], int(r["batch_size"])): r for r in timing}
            for model in dict.fromkeys(r["model_id"] for r in timing):           # one row per model
                kept = [cells.get((model, b)) for b in batches]
                timing_tex.append([model, f"{int(next(r for r in kept if r)['total_params'])/1e6:.2f}"]
                                  + [f"{float(r['latency_ms_per_image']):.2f}" if r else r"\NA" for r in kept]
                                  + [f"{float(r['peak_allocated_gib']):.2f}" if r and r["peak_allocated_gib"] else r"\NA" for r in kept])
        if timing_tex:
            measured_table(tex / "efficiency.tex", "Cost of a forward pass on one " + str(timing[0]["device"]).replace("_", " ") + " at "
                           + str(timing[0]["dtype"]).upper() + ": time per image in ms and peak allocated GPU memory in GiB, with the batch size in brackets.",
                           ["Model", "Params (M)"] + [f"ms ({b})" for b in batches] + [f"GiB ({b})" for b in batches], timing_tex)
        else:
            (tex / "efficiency.tex").write_text("Hardware timing was unavailable for this comparison.\n", encoding="utf-8")
        selected = next(m for m in ("P", "B2", *MODELS) if any(model == m for model, _ in runs))
        selected_runs = [r for (m, _), r in runs.items() if m == selected]
        group = "seen" if split == "val" else "unseen"
        group_accuracy = 100*np.mean([r["summary"][group + "_accuracy"] for r in selected_runs])
        split_label = "validation" if split == "val" else "test"
        headline = (f"Across {len(selected_runs)} {split_label} run(s), {selected} achieved "
                    f"{group_accuracy:.2f}\\% mean accuracy on {group} corruption families.")
        if split == "val":
            headline += " Held-out generalization requires the final test comparison."
        if split == "test":
            from rgmfa.engine.statistics import compare

            findings = []
            for baseline in ("B2", "A2"):
                if not common_seeds(runs, "P", baseline):
                    continue
                result = compare(root, split, "P", baseline)
                (tables / f"P_vs_{baseline}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
                lo, hi = result["ci95_pp"]
                findings.append(f"Relative to {baseline}, P changed mean held-out accuracy by "
                                f"{result['delta_pp']:+.2f} percentage points "
                                f"(95\\% paired interval [{lo:.2f}, {hi:.2f}], "
                                f"{len(result['seeds'])} shared seeds and {result['n_images']} images).")
                decision = "supports" if result["primary_hypothesis_supported"] else "does not support"
                analysis.append(f"The paired comparison with {baseline} {decision} the proposed positive effect "
                                "under the pre-specified interval rule.")
                if baseline == "B2":
                    guardrail = "met" if result["clean_guardrail_met"] else "missed"
                    analysis.append(f"P changed clean accuracy by {result['clean_delta_pp']:+.2f} percentage points "
                                    f"relative to B2 and {guardrail} the one-point clean-accuracy guardrail.")
            if findings:
                headline += " " + " ".join(findings)
                analysis.extend(findings)
        (tex / "headline.tex").write_text(headline + "\n", encoding="utf-8")
        (tex / "coverage.tex").write_text("\n".join(analysis)+"\n", encoding="utf-8")
        bundle.rename(out)
