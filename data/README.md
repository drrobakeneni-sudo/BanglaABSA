# Local data preparation

The 200,000-row dataset package is in [`../splits/`](../splits) and is documented in the [README](../README.md). Its CSVs are long-form: one text, one target aspect, and one sentiment per row. This directory holds only annotation `templates/`. Put other local data under `private/`, which Git ignores.

Canonical JSONL fields are `review_id` (nonempty opaque string), `text` (nonempty string), optional `labels` with Product/Shop/Transport values Negative/Neutral/Positive/null, and optional string `group_id`, `source_platform`, `date`, plus an optional provenance object. Unknown fields and duplicated IDs are rejected. Missing label keys are unobserved, never Neutral. Label-free prediction records are valid.

The software's CSV importer requires the review-level columns `review_id,text,Product,Shop,Transport`; blank labels become null. The long-form files in `splits/` use a different schema. Convert them with `python -m bangla_absa.data.release_csv --splits splits --checksums checksums_sha256.csv --out prepared`, which keeps the published partitions and writes `reviews.jsonl` and `splits.json` (see [START_HERE.md](../START_HERE.md)). The separate annotation template includes annotator/adjudication columns and must be exported to canonical form before training. Never feed uncertainty notes or source star ratings as sentiment predictors.

For other review-level data:

```bash
bangla-absa prepare --input private/reviews.jsonl --out private/prepared
bangla-absa train --data private/prepared/reviews.jsonl --manifest private/prepared/splits.json --config configs/models/m4.json --out runs/m4
```

`bangla-absa smoke --out runs/smoke` runs the same workflow on synthetic fixtures generated in code. To preserve authorized original split IDs, provide `--manifest private/original-splits.json`. No published split IDs are invented. Group related reviews using `group_id`; duplicates and linked groups cannot cross partitions. `--deduplicate` merges compatible exact duplicate annotations and fails on contradictory labels. Retaining duplicates with common partition membership is the default.

## Optional related dataset

Download the files only from the [Mendeley landing page](https://data.mendeley.com/datasets/n4n5y34p3s/1) using your permitted access. Record the version, filename, license, actual column names and SHA-256 locally. We could verify landing metadata but could not retrieve files (HTTP 403), so no upstream schema is assumed.

Convert the downloaded annotations to one row per review/aspect with explicit ID/text/aspect/sentiment columns and call `data.public_adapter.adapt_long_rows`. Its named column parameters let you map actual fields. It excludes price/packaging, maps product quality/seller service/delivery, and counts conflicts; select `conflict="missing"` explicitly or adjudicate them first. Preserve the dataset citation/license and do not label this as the manuscript's original 200k corpus.

## fastText resources

The static-model configs expect `private/cc.bn.300.vec`, obtainable through the [official fastText vector listing](https://fasttext.cc/docs/en/crawl-vectors.html). Extract the 300-dimensional text vectors locally and preserve their CC BY-SA 3.0 terms. The streaming loader only retains train-vocabulary entries; OOV vectors are random trainable entries and the file checksum/coverage count are recorded. No automatic multi-gigabyte download occurs.
