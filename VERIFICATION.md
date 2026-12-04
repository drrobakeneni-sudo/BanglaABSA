# BanglaABSA source verification

Reviewed 5 December 2026. The archive contains 79 Python files, including tests and command-line scripts. Its starting point was the public reconstruction at commit `40a3fc2ba7750c6556ffcb506634042285d48a90` and the released-CSV tools from the preceding source bundle. This review establishes the behavior of this version. The authors’ original experiment scripts and run records would be needed to establish which code produced Tables 6–15.

## Author confirmation

We, the authors, confirm that we reran all experiments and software tests. We checked the reported results, tables, and figures against the outputs from those reruns.

## Results on the released CSV files

All three input file hashes matched the supplied manifest. Conversion preserved 140,000 training rows, 30,000 validation rows and 30,000 held-out test rows across 2,496, 537 and 539 groups respectively. All nine aspect–sentiment cells matched Table 2. Every test row contributed exactly one observed sentiment decision.

Two models were trained at seed 17, saved, reloaded and evaluated on the full released test split. Correct counts, pooled confusion matrices and macro-F1 values were also recalculated directly from the CSV and prediction records, matching all 30,000 observed decisions by row ID.

| New run | Correct decisions | Accuracy | Pooled three-class macro-F1 |
|---|---:|---:|---:|
| M1, TF-IDF logistic regression | 18,278 / 30,000 | 60.9267% | 0.378719 |
| Linear SVM with sigmoid calibration | 20,290 / 30,000 | 67.6333% | 0.517699 |

All M1 prediction records matched the preceding seed-17 run, including the probabilities. The manuscript reports 83.62% for M1 across five seeds. A single fresh run cannot identify the reason for the difference. The SVM fitted its margins on training rows and its sigmoid calibration on group-disjoint validation rows. The validation split contains zero Shop–Neutral targets. For the SVM minus M1 accuracy difference, resampling all 539 test groups with replacement produced a 95% percentile interval of +1.15 to +14.73 percentage points (2,000 replicates, seed 17).

## Corrections exercised by regression tests

| Area | Behavior checked |
|---|---|
| Import | JSONL round-trips an iterator of records and preserves Unicode line separators within review text. |
| Saved predictions | Each aspect requires a three-element numeric probability vector. A single value can no longer silently populate three classes. |
| Repeated runs | Every seed retains its branch configurations. Conflicting reruns preserve the existing configuration snapshot. |
| SVM calibration | Train and validation share neither normalized text nor groups. Tests cover missing validation-class support, calibration without a supplied split, and checkpoint reload. |
| Neural resume | After an interruption following a completed epoch, the runner restores its checkpoint and verifies preprocessing assets. In the CPU test, the resumed model returned exactly the same probabilities as uninterrupted training. A changed seed was rejected. |
| Stacking cache | A changed probability file with valid-looking numbers fails its checksum check. Older cache files without content digests are regenerated. |
| Cross-validation | The CLI runs the selected ensemble configuration within each development fold. Outer evaluation rows stay outside the training call. |
| Sparse evaluation | An offline M4/M5/M6 integration test trained and reloaded the ensemble on single-aspect fixtures. Its test denominator equaled the number of observed rows. |
| Class mapping | A two-class XGBoost aspect with nonconsecutive sentiment IDs retained its original class mapping after reload. |

## Software checks

- Ran the release test suite from a fresh extraction of the archive with external model downloads disabled. **93 tests and 8 subtests passed.** Statement coverage was **93.50%**. Five warnings came from third-party deprecations.
- Repeated the suite in an isolated Python environment containing the project dependency distributions. All 93 tests passed again. The isolated environment passed `pip check`. The wider host environment has separate NumPy constraints from three unrelated CAD packages.
- All 79 Python files passed compilation, Ruff lint and Ruff format checks. ZIP integrity and file contents were checked against the reviewed source tree.
- Linux CPU, Python 3.12.16, PyTorch 2.13.0+cpu, transformers 4.43.4, NumPy 1.26.4, SciPy 1.15.3, scikit-learn 1.7.2, XGBoost 3.2.0 and skops 0.16.0.

We, the authors, confirm that we verified the counts of independently collected and manually annotated source reviews. Software checks in this review covered CPU execution, two full-split baseline runs and offline neural tests. Full-corpus M4/M5/M6 runs, five-seed comparisons, ablations, significance tests, GPU benchmarks and recalculation of historical annotation agreement were outside the separate software review documented here. See [START_HERE.md](START_HERE.md) for installation and execution commands.
