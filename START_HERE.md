# Running BanglaABSA on the released CSV splits

This reviewed source bundle builds on the public Python reference implementation in the BanglaABSA repository at commit `40a3fc2ba7750c6556ffcb506634042285d48a90`. It includes corrected experiment workflows, a released-CSV converter, group-level uncertainty estimates, and regression tests. It can be used to conduct and document new experiments. Historical training scripts, checkpoints, predictions, and individual annotator ratings were not available for comparison. [Base commit](https://github.com/drrobakeneni-sudo/BanglaABSA/commit/40a3fc2ba7750c6556ffcb506634042285d48a90)

## Install and prepare

Clone the repository and run the commands from its top-level directory. Use Python 3.11 or 3.12 in a fresh virtual environment. The examples below use a CPU installation. For GPU training, install the matching PyTorch build for your system first and set the device in the relevant model and branch configuration files. The pretrained neural models need access to their configured Hugging Face checkpoint on first use. Static-vector comparators need a Bangla fastText vector file at the configured path.

```bash
python -m venv .venv
# Activate on Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Activate on Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

The released `splits/` directory and `checksums_sha256.csv` are included in this repository. Point the next command to other local copies if needed.

```bash
python -m bangla_absa.data.release_csv --splits splits --checksums checksums_sha256.csv --out prepared
```

The converter verifies the three input digests, checks IDs and group boundaries, and writes `reviews.jsonl`, `splits.json`, and `release_audit.json` to a new output directory. It preserves row IDs as strings. Each record has one observed sentiment and two missing aspect labels. The loss and evaluation mask the missing labels. The legacy field name `review_id` denotes a released row ID. The metric named `reviews` counts rows for this release. Use `group_id` for related rows. The combined `label` column is checked for consistency and excluded from predictors.

## Train and evaluate

For a CPU baseline, run M1 with the released split. A fresh output directory is required for each training run.

```bash
bangla-absa train --data prepared/reviews.jsonl --manifest prepared/splits.json --config configs/models/m1.json --out runs/m1
bangla-absa test --data prepared/reviews.jsonl --run runs/m1 --out runs/m1-test
```

M6 trains the two neural branches and the stacker. Its configuration uses the weighted, concatenated 18-feature branch outputs and an 18 → 768 → 576 → 9 stacker. The run saves checkpoints and configuration metadata. Checkpoint selection, weight fitting and stacker fitting follow the documented reconstruction protocol in `docs/experiments.md`. The test partition is held out. Some training parameters, seed choices, resources, and layer settings are reconstruction choices; the JSON configuration files identify these assumptions.

```bash
bangla-absa ensemble --data prepared/reviews.jsonl --manifest prepared/splits.json --config configs/models/m6.json --out runs/m6
bangla-absa test --data prepared/reviews.jsonl --run runs/m6 --out runs/m6-test
bangla-absa evaluate --predictions runs/m6-test/predictions.json --out runs/m6-plots --plots
bangla-absa export-tables --predictions runs/m6-test/predictions.json --out runs/m6-metrics.csv
python -m bangla_absa.evaluation.release_groups --test-csv splits/test.csv --predictions runs/m6-test/predictions.json --comparator runs/m1-test/predictions.json
```

The final command matches predictions by row ID, verifies the observed aspect labels against the test CSV, and resamples whole groups to estimate a 95% percentile interval for the paired difference in row accuracy. Omit the comparator to summarize one model. The release has only one test group in each of the Shop–Negative, Shop–Neutral, and Transport–Neutral cells. Interpret class-specific scores in light of that support.

## Find the code

| Task | Location |
|---|---|
| CSV conversion and release verification | `src/bangla_absa/data/release_csv.py` |
| M1–M6 and comparators | `src/bangla_absa/models/` |
| Masked loss, checkpoints, branch fitting, fusion, and grouped folds | `src/bangla_absa/models/common.py` and `src/bangla_absa/training/` |
| Metrics, confidence intervals, prediction alignment, plots, and table export | `src/bangla_absa/evaluation/` |
| Repeated seeds, five-fold CV, and ablations | `scripts/`, `configs/models/`, and `configs/ablations/` |
| Annotation-record utilities and column template | `src/bangla_absa/data/annotation.py` and `data/templates/annotation.csv` |
| Tests | `tests/unit/` and `tests/integration/` |

See `docs/software.md` for the other CLI commands. For this particular dataset, use the released-CSV converter above to preserve the published partitions. The general-purpose `prepare` command can generate a new split when no manifest is provided.

## Verification

```bash
python -m pytest --cov=bangla_absa --cov-report=term --cov-fail-under=80 -q
```

The test suite exercises the model and evaluation code with small offline fixtures. See `VERIFICATION.md` for the checks executed for this source, including the separately executed checks on the public splits.
