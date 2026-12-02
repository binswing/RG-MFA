# TV4 Phase-3 publication review

Primary evaluation: TV4 independently ran the four CPU checkpoint evaluations.
Training/checkpoint authorship: TV3. Main entry point: README.md in this folder.
Reference-only comparison: tables/tv3_reference_comparison.csv.

Files included in the reviewed Phase-3 commit:

- README.md and docs/tv4-phase3.md
- scripts/pilot_report.py and scripts/tv4_handoff.py
- tests/test_pilot_report.py
- runs/tv4_phase3_cpu/ small config/log/metadata/evaluation JSON/CSV and manifest
- results/tv4_phase3/ tables, figures, error images, source manifest and this review note

Checkpoint .pt and prediction .npz files remain Git-ignored. The private local
CPU artifact archive is .test_tmp/tv4_phase3_cpu_artifacts.zip. Preserve it for
team handoff before moving machines. This archive has not been uploaded.

Validation: 203 passed, 1 optional-notebook module skipped, 9 subtests passed.
Independent review found no provenance/checkpoint blocker. Original user
reevaluation and all TV3 Git run records are untouched. Prior exploratory
reports are archived internally in .test_tmp/tv4_phase3_history/.

Publication branch and commit title: `tv4/phase3-evaluation_and_analysis`.
Model/NPZ upload, test/unseen evaluation and design freeze are outside this commit.
