"""The paper's sources: labels, references, citations, files, and the hand-written numbers against results/test/."""
import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
GENERATED = {"tables/main", "tables/supporting", "tables/ablation", "tables/efficiency",
             "figures/severity.pdf", "figures/families.pdf", "figures/gates.pdf", "figures/errors.pdf"}


def source():
    """main.tex with its sections in order, without comments."""
    text = (PAPER / "main.tex").read_text(encoding="utf-8")
    text = re.sub(r"\\input\{(sections/[^}]+)\}", lambda m: (PAPER / f"{m[1]}.tex").read_text(encoding="utf-8"), text)
    return re.sub(r"(?<!\\)%.*", "", text)


def rows(name):
    with (ROOT / "results/test" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_references_citations_and_files_resolve():
    text = source()
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    assert len(labels) == len(set(labels))
    known = set(labels) | {f"tab:{name.split('/')[1]}" for name in GENERATED if name.startswith("tables/")}
    assert set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)) <= known
    bib = re.findall(r"^@\w+\{([^,]+),", (PAPER / "references.bib").read_text(encoding="utf-8"), flags=re.M)
    cited = {key.strip() for keys in re.findall(r"\\cite\{([^}]+)\}", text) for key in keys.split(",")}
    assert len(bib) == len(set(bib)) and cited == set(bib)                   # nothing undefined, nothing uncited
    for name in re.findall(r"\\input\{([^}]+)\}", text) + re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
        assert name in GENERATED or (PAPER / name).is_file(), name
    for environment in set(re.findall(r"\\begin\{([^}]+)\}", text)):
        assert text.count(rf"\begin{{{environment}}}") == text.count(rf"\end{{{environment}}}"), environment
    plain = re.sub(r"\\[{}]", "", text)
    assert plain.count("{") == plain.count("}")


def test_the_numbers_in_the_text_are_the_test_results():
    text = re.sub(r"\s+", " ", source())
    stats = {b: json.loads((ROOT / f"results/test/stats/P_vs_{b}.json").read_text(encoding="utf-8")) for b in ("B2", "A2", "B1")}
    for b, d in stats.items():
        low, high = (f"{x:+.2f}" for x in d["ci95_pp"])
        row = next(line for line in text.split(r"\\") if f"P $-$ {b} &" in line)
        assert f"$[{low},{high}]$" in row and f"${d['delta_pp']:+.2f}$" in row
    seeds = {r["b"]: r for r in rows("seed_sensitivity.csv") if r["a"] == "P" and r["scope"] == "unseen"}
    for b in stats:
        row = next(line for line in text.split(r"\\") if f"P $-$ {b} &" in line)
        assert all(f"${float(v):+.2f}$" in row for v in seeds[b]["delta_per_seed_pp"].split())
        assert f"$[{float(seeds[b]['images_and_seeds_ci_low']):+.2f},{float(seeds[b]['images_and_seeds_ci_high']):+.2f}]$" in row
    main = {r["model_id"]: r for r in rows("tables/main_results.csv")}
    assert f"{float(main['P']['unseen_accuracy_mean_pct']):.2f}\\%" in text and stats["B2"]["clean_delta_pp"] == pytest.approx(-.14, abs=.005)
    steps = {(r["baseline"], r["variant"]): r for r in rows("tables/ablation.csv")}
    for step, seen, unseen in ((("B0", "B1"), "19.13", "5.90"), (("B1", "B2"), "0.16", "0.38"), (("A1", "A2"), None, "0.22"), (("A2", "P"), None, "0.68")):
        assert f"{abs(float(steps[step]['unseen_accuracy_delta_pp'])):.2f}" == unseen and f"{unseen} pp" in text
        assert seen is None or (f"{abs(float(steps[step]['seen_accuracy_delta_pp'])):.2f}" == seen and f"{seen} pp" in text)
    haze = {m: [float(r["accuracy_pct"]) for r in rows("tables/conditions.csv") if r["condition"] == "haze" and r["model_id"] == m] for m in ("B0", "B1", "B2", "P")}
    assert all(f"{sum(v) / len(v):.2f}\\%" in text for v in haze.values())
    cells = rows("tables/conditions.csv")

    def mean(model, score="accuracy_pct", **where):
        kept = [float(r[score]) for r in cells if r["model_id"] == model and all(r[k] == str(v) for k, v in where.items())]
        return sum(kept) / len(kept)

    for model in ("P", "B2"):
        assert f"{mean(model, 'macro_f1_pct', group='unseen'):.2f}\\%" in text
        assert float(main[model]["unseen_macro_f1_mean_pct"]) == pytest.approx(mean(model, "macro_f1_pct", group="unseen"))
    gains = [mean("P", group="unseen", level_idx=i) - mean("B2", group="unseen", level_idx=i) for i in range(3)]
    assert "from {:.2f} pp at the first level to {:.2f} and {:.2f} pp at the next two".format(*gains) in text
    worst = {f: (mean("B0", condition=f, level_idx=2), mean("B0", "macro_f1_pct", condition=f, level_idx=2))
             for f in ("gaussian_noise", "gaussian_blur", "jpeg", "motion_blur", "haze")}
    assert min(worst.values()) == worst["jpeg"] and max(worst.values()) == worst["haze"]       # RQ1 names both
    assert all(f"{v:.2f}\\%" in text for f in ("jpeg", "haze") for v in worst[f])
    lead = {m: [mean("B0", condition="haze", seed=s) - mean(m, condition="haze", seed=s) for s in (42, 123, 2026)]
            for m in ("B1", "B2", "A0", "A1", "A2", "P")}                                    # B0 under haze, per seed
    assert all(min(v) > 0 for m, v in lead.items() if m != "P")
    assert "at seed 123, by {1:.2f} pp; at seeds 42 and 2026, P is ahead by {0:.2f} and {2:.2f} pp".format(*map(abs, lead["P"])) in text
    assert lead["P"][0] < 0 < lead["P"][1] and lead["P"][2] < 0
    check = {(r["family"], r["layer"]): float(r["change"]) for r in rows("agreement_check.csv")}
    assert f"${check['haze', '2']:.3f}$" in text and f"${check['motion_blur', '2']:.3f}$" in text
    errors = [r for r in rows("analysis/error_counts.csv") if r["condition"] in ("motion_blur", "haze")]
    for outcome in ("recovered", "regressed"):
        for family in (("motion_blur", "haze"), ("haze",)):
            assert f"{sum(int(r['count']) for r in errors if r['outcome'] == outcome and r['condition'] in family):,}" in text
