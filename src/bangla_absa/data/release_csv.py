"""Convert the public one-aspect CSV files to the experiment runner's format."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from bangla_absa import ASPECTS, SENTIMENTS
from bangla_absa.data.splits import validate_splits
from bangla_absa.io import file_hash, write_json

SPLITS = ("train", "validation", "test")
COLUMNS = {"id", "text", "aspect", "sentiment", "label", "split", "language", "group_id"}


def _read_split(path, split):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        if set(columns) != COLUMNS or len(columns) != len(COLUMNS):
            raise ValueError(f"{split}: unexpected CSV header")
        for row in reader:
            if None in row or any(not value or not value.strip() for value in row.values()):
                raise ValueError(f"{split}, line {reader.line_num}: missing or extra field")
            aspect, sentiment = row["aspect"], row["sentiment"]
            if aspect not in ASPECTS or sentiment not in SENTIMENTS:
                raise ValueError(f"{split}, line {reader.line_num}: unknown target")
            if row["split"] != split or row["label"] != f"{aspect}_{sentiment}".lower():
                raise ValueError(f"{split}, line {reader.line_num}: inconsistent split or label")
            yield {
                "review_id": row["id"],
                "text": row["text"],
                "group_id": row["group_id"],
                "labels": {aspect: sentiment},
            }


def convert_release(splits_dir, output_dir, checksums=None):
    """Preserve released row IDs, text and partitions. Publish only a complete conversion."""
    splits_dir, output_dir = Path(splits_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    expected = None
    if checksums is not None:
        with Path(checksums).open(encoding="utf-8-sig", newline="") as source:
            expected = {r["file"]: r["sha256"] for r in csv.DictReader(source)}

    records, manifest, split_stats = [], {}, {}
    test_counts = {a: dict.fromkeys(SENTIMENTS, 0) for a in ASPECTS}
    for split in SPLITS:
        path = splits_dir / f"{split}.csv"
        if split == "train" and not path.exists():
            path = splits_dir / "train(1).csv"
        digest = file_hash(path)
        if expected is not None and expected.get(f"splits/{split}.csv") != digest:
            raise ValueError(f"{split}: checksum differs from manifest or entry missing")
        group_sizes = Counter()
        for row in _read_split(path, split):
            row_id = row["review_id"]
            if row_id in manifest:
                raise ValueError(f"{split}: row identifier repeated")
            records.append(row)
            manifest[row_id] = split
            group_sizes[row["group_id"]] += 1
            if split == "test":
                for aspect, sentiment in row["labels"].items():
                    test_counts[aspect][sentiment] += 1
        if not group_sizes:
            raise ValueError(f"{split}: empty split")
        split_stats[split] = {
            "rows": sum(group_sizes.values()),
            "groups": len(group_sizes),
            "sha256": digest,
        }
    validate_splits(records, manifest, allowed=SPLITS)
    summary = {"splits": split_stats, "test_counts": test_counts, "labeled_rows": len(records)}
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        with (staging / "reviews.jsonl").open("w", encoding="utf-8", newline="\n") as output:
            for row in records:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(staging / "splits.json", manifest)
        write_json(staging / "release_audit.json", summary)
        staging.rename(output_dir)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checksums", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert_release(args.splits, args.out, args.checksums), indent=2))


if __name__ == "__main__":
    main()
