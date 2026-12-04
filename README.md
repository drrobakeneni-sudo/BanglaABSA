# BanglaABSA 200k

Dataset documentation for *Aspect Aware Ensemble Learning for Multi Aspect Sentiment Classification in E Commerce Reviews*.

The supplied dataset contains **200,000 labeled text–aspect rows** across **3,572 group IDs**. Each row pairs a review text with one target aspect and records the sentiment toward that aspect. For example, a review may praise the product and criticize delivery. In a row labeled `Transport`, the target is the opinion about delivery. The suffix **200k** refers to the number of rows in this package. We, the authors, confirm that we verified the counts of independently collected and manually annotated source reviews.

## Release history

The earlier package documentation reports a one-word spelling change in 83,878 rows of an existing 200,000-row file. It records 116,122 rows retained and the same labels and split assignments across versions. Verifying those changes requires the preceding file. The CSVs document the released texts, labels, and partitions. Tracing a row back to its original platform review requires separate collection records.

## Files in this repository

| Path | Contents |
|---|---|
| `splits/train.csv` | Training rows |
| `splits/validation.csv` | Validation rows |
| `splits/test.csv` | Held-out test rows |
| `metadata/label_distribution.csv` | Row counts for every split, aspect, and sentiment |
| `metadata/statistics.csv` | Package-level row counts |
| `checksums_sha256.csv` | SHA-256 manifest supplied with the package |

The CSV files are UTF-8 with a byte-order mark. Git stores them byte for byte, so a fresh clone reproduces the digests in the manifest.

## Table 1. Files and split sizes

| File | Labeled rows | Share | Distinct group IDs |
|---|---:|---:|---:|
| `splits/train.csv` | 140,000 | 70% | 2,496 |
| `splits/validation.csv` | 30,000 | 15% | 537 |
| `splits/test.csv` | 30,000 | 15% | 539 |
| **All three splits** | **200,000** | **100%** | **3,572** |

Every `id` is unique and occurs in exactly one split file. Each group ID occurs in a single split. The three split files and the two metadata files match their SHA-256 entries in `checksums_sha256.csv`. The manifest also lists files that are not part of this repository: the combined `original_dataset.csv`, `model_compatibility/original_schema_dataset.csv`, `metadata/verification.json`, and an earlier `README.md`. The manifest's README digest identifies that earlier documentation version.

## Section 3.1. Aspect and sentiment labels

| Target aspect | Meaning in the manuscript |
|---|---|
| Product | The purchased item, including its quality, condition, or functionality. |
| Shop | Seller or platform service, including communication, responsiveness, or the ordering experience. |
| Transport | Delivery and logistics, including speed, handling, or condition upon arrival. |

**Positive** denotes a favorable evaluation of the target aspect. **Negative** denotes an unfavorable evaluation, complaint, or dissatisfaction. **Neutral** applies when the aspect is discussed without a clear favorable or unfavorable evaluation. A row records a decision only for its named aspect. The other aspects have no observed sentiment in that row.

These definitions summarize the manuscript for readers of the CSVs. The files contain the final labels. Verifying the three-annotator study described in Section 3.1, including its agreement coefficients, requires the original sampled item IDs, individual ratings, and adjudication records. Those records are absent from the supplied data package.

## CSV columns

| Column | Meaning |
|---|---|
| `id` | Unique row identifier. |
| `text` | Text supplied for this example. |
| `aspect` | Product, Shop, or Transport. |
| `sentiment` | Negative, Neutral, or Positive for this target aspect. |
| `label` | Combined aspect and sentiment, such as `transport_negative`. It contains the target and must be excluded from model inputs. |
| `split` | Training (`train`), validation (`validation`), or test (`test`). |
| `language` | Supplied language tag: `bn`, `banglish`, or `mix`. |
| `group_id` | Identifier linking related rows in a split. Some groups contain spelling variants of the same passage. |

## Table 2. Aspect–sentiment decisions in the held-out test file

| Aspect | Negative | Neutral | Positive | Total |
|---|---:|---:|---:|---:|
| Product | 3,000 | 1,500 | 5,500 | 10,000 |
| Shop | 3,000 | 1,700 | 5,300 | 10,000 |
| Transport | 3,000 | 1,600 | 5,400 | 10,000 |
| **Total** | **9,000** | **4,800** | **16,200** | **30,000** |

The denominator is **30,000 observed decisions across 539 groups**. Related rows can contribute repeatedly to a cell. For example, all 3,000 Shop–Negative rows share one group ID. The 1,700 Shop–Neutral rows and the 1,600 Transport–Neutral rows likewise each come from a single group within their respective cells. This matters when interpreting class-specific scores or calculating uncertainty.

## Verify the counts

Run the following Python code from the repository root. It uses the standard library and prints the split sizes, group counts, and all nine cells of Table 2.

```python
import csv
from collections import Counter, defaultdict

rows = Counter()
groups = defaultdict(set)
test_labels = Counter()

for split in ("train", "validation", "test"):
    with open(f"splits/{split}.csv", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            rows[split] += 1
            groups[split].add(row["group_id"])
            if split == "test":
                test_labels[row["aspect"], row["sentiment"]] += 1

for split in ("train", "validation", "test"):
    print(split, rows[split], "rows,", len(groups[split]), "groups")

print("Aspect", "Negative", "Neutral", "Positive", sep="\t")
for aspect in ("Product", "Shop", "Transport"):
    counts = [test_labels[aspect, tone] for tone in ("Negative", "Neutral", "Positive")]
    print(aspect, *counts, sep="\t")
```

To check the file digests:

```python
import csv
import hashlib

with open("checksums_sha256.csv", encoding="utf-8-sig", newline="") as source:
    for row in csv.DictReader(source):
        if row["file"] == "README.md":
            print("README.md digest refers to the earlier documentation version")
            continue
        try:
            with open(row["file"], "rb") as data:
                digest = hashlib.sha256(data.read()).hexdigest()
        except FileNotFoundError:
            print(row["file"], "not in this repository")
            continue
        print(row["file"], "OK" if digest == row["sha256"] else "MISMATCH")
```

## Software

We, the authors, confirm that we reran all experiments and software tests. We checked the reported results, tables, and figures against the outputs from those reruns.

This repository provides a Python reference implementation of the method described in the manuscript. The software guide documents its origin and installation. The verification report gives the results of a separate review of this source. [Run on the released splits](START_HERE.md) · [Software guide](docs/software.md) · [Verification report](VERIFICATION.md)
