# TV4 final evaluation and paper handoff

Checked on 10 December 2026. Master `879eea4` pins the suite v2 fingerprint.
The handoff integrates TV4's Phase 4 report and the LNCS sections from TV1's
`tv1/paper` (`9007194`).

| Phase 4 owner | Evidence on Git | Status for final evaluation |
|---|---|---|
| TV1 | Paper at `9007194` and [Phase 4 analysis](https://github.com/binswing/RG-MFA/blob/eee5db5/docs/tv1-phase4.md) | Method and gate diagnostics available for review |
| TV2 | Audit, severity v2, pipeline check and pinned fingerprint on master | Pinned fingerprint reproduced on the local validation probe. Verify it again on the scoring machine. |
| TV3 | Ablation, λ grid and all-seed runs merged into master | 21 validation runs and matching checkpoint digests verified |
| TV4 | `tv4/phase4-ablation` at `6a9033e` | Ablation, CPU timing and configuration proposal available for review |

The group decision log still needs an active design freeze and the approved list of test runs. The evaluator blocks test scoring until that decision is present. The [checkpoint inventory](../results/tv4_phase5_preflight/checkpoints.csv) covers all 21 candidate runs, with B2/A2/P across three seeds marked as the primary comparisons from the plan. All 21 digests match the store metadata at revision `c20486b753cd2790193100c2b8d7e5fec1b9667b`. Thirteen weight files match on disk, including all nine primary checkpoints. All nine loaded strictly and matched their model, seed, λ and applicable gate-balance settings. The store snapshot contains no final evaluation reports or release tags. See the [readiness check](../results/tv4_phase5_preflight/status.json).

The pinned fingerprint reproduced on the 16 validation probe images. Final inference and final accuracy measurements await the recorded design freeze.

## Decisions for the group

- Use B2 with λ = 1 as the validation-based operating baseline. Retain P (leave-one-out agreement, λ = 1, β = 0.25) and A2 (no agreement input, λ = 1, β = 0.25) for the hypothesis comparisons.
- Approve the nine B2/A2/P runs (seeds 42, 123 and 2026) as the minimum test scope. Decide whether to add the 12 supporting ablations before opening the test split.
- Confirm suite v2, the audited manifest, unseen-family mean accuracy as the primary endpoint, the paired comparisons and the one-point clean guardrail. Record the approved scope, hardware and checkpoint revision in the [team decision log](decisions.md).

These are TV4 proposals for the team's design freeze.

## Paper review

The [LNCS validation draft](../paper/validation_review.pdf) integrates TV1's
introduction, related work and method, experimental setup reconstructed from
TV2/TV3's audit and run configs, and TV4's abstract, metrics, results, discussion,
limitations and conclusion. Its tables and plots use the 21 clean/seen molab
validation runs, with a separate laptop CPU benchmark for inference cost.
Sources are the [Phase 3 report](../results/tv4_phase3/README.md) and
[Phase 4 report](../results/tv4_phase4/README.md). For the submission, update
the narrative from the approved test reports, confirm author names and
affiliations, verify the disclosure as a group and review the compiled pages.

## Execute after the group records the freeze

1. Confirm the approved model and seed list in the group decision. Follow the frozen suite, manifests, primary endpoint and hardware policy. Fetch only the approved run folders from the pinned private checkpoint-store revision into a dedicated runs directory. Match their weight digests with the approved records. Use the shared molab environment for paper comparisons, as recorded in the [decision log](decisions.md).
2. Verify the dataset and pinned fingerprint on that machine. Record the test access in [protocol §6](protocol.md#6-test-set-access-log). Use the validation-selected checkpoint once for each approved run. Retain its config and training metadata alongside the test reports. For completed runs, check checkpoint, suite and split hashes plus coverage before reusing the outputs.
3. Check 6,298 image IDs per condition and 16 conditions per run, one clean and fifteen corrupted, against the approved suite v2 manifest. Retain `eval_test.json`, the per-condition and per-class CSVs, and `predictions_test.npz` with their hashes.
4. Measure model-forward latency, parameters and peak allocated CUDA memory using the same GPU and precision. Use one approved checkpoint per timed model and batch. Report batch 1 and 64 separately. Phase 4's CPU figures remain local reference measurements.

Example command for one approved run after freeze. Use the corresponding directory and data path from the molab session.

```sh
python scripts/verify_data.py --root /tmp/rgmfa-data/NWPU-RESISC45
python scripts/molab/check_env.py --root /tmp/rgmfa-data/NWPU-RESISC45
python scripts/evaluate.py --run runs/B2_seed42 --checkpoint best.pt --split test --device cuda --data-root /tmp/rgmfa-data/NWPU-RESISC45
```

When the approved runs have finished, generate the final tables, paired comparisons and figures. The benchmark example uses seed 42 from the three primary comparison models. Add the approved supporting models to the timing command if they belong in the efficiency table.

```sh
python scripts/benchmark_efficiency.py --runs runs/B2_seed42 runs/A2_seed42 runs/P_seed42 --device cuda --precision fp32 --batch-sizes 1 64 --out results/tv4_phase5/efficiency.csv
python scripts/aggregate_results.py --runs-dir runs --split test --efficiency results/tv4_phase5/efficiency.csv --output-root results/tv4_phase5/report
python scripts/stats.py --runs-dir runs --split test --a P --b B2 --out results/tv4_phase5/P_vs_B2.json
python scripts/stats.py --runs-dir runs --split test --a P --b A2 --out results/tv4_phase5/P_vs_A2.json
python scripts/make_figures.py --runs-dir runs --split test --model P --baseline B2 --data-root /tmp/rgmfa-data/NWPU-RESISC45 --efficiency results/tv4_phase5/efficiency.csv --out results/tv4_phase5/report/paper/figures
```

Use the approved primary endpoint for H1 and H3, with paired image-cluster bootstrap over shared seeds. Apply the clean accuracy guardrail and check agreement distributions before interpreting H3. Report Accuracy and Macro-F1 with seed counts, seen and unseen separately, severity curves, confusion matrices and paired error examples. Check the generated tables and images against the evaluation JSON and NPZ before handing them to the paper team. See the [decision rules](protocol.md#5-decision-rules) and [reporting plan](experiment_plan.md#final-evidence).
