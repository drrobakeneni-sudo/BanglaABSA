"""Bootstrap row accuracy or a paired accuracy difference by released group ID."""

import argparse
import json

import numpy as np

from bangla_absa.data.release_csv import _read_split
from bangla_absa.data.schema import labels_array
from bangla_absa.evaluation.predictions import align_predictions, load_predictions


def group_interval(groups, scores, seed=17, repeats=2000):
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(groups),) or not np.isfinite(scores).all() or repeats < 2:
        raise ValueError("Expected one finite score per row and at least two replicates")
    unique, inv = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("At least two distinct groups are required")
    sizes = np.bincount(inv)
    sums = np.bincount(inv, weights=scores)
    rng = np.random.default_rng(seed)
    boot = np.empty(repeats)
    for i in range(repeats):
        draw = rng.integers(len(unique), size=len(unique))
        boot[i] = sums[draw].sum() / sizes[draw].sum()
    return {
        "estimate": float(scores.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "groups": len(unique),
        "decisions": len(groups),
        "seed": seed,
        "bootstrap_replicates": repeats,
    }


def summarize(test_csv, prediction_file, comparator=None, seed=17, repeats=2000):
    test = list(_read_split(test_csv, "test"))
    lookup = {r["review_id"]: r for r in test}
    predictions = load_predictions(prediction_file)
    ids, labels, probs, metadata = predictions
    if metadata["split"] != "test" or len(lookup) != len(test) or set(ids) != set(lookup):
        raise ValueError("Expected a complete prediction set for the released test IDs")
    ordered = [lookup[i] for i in ids]
    if not np.array_equal(labels, labels_array(ordered)):
        raise ValueError("Predictions disagree with the released test labels or masks")
    observed = labels >= 0
    gold = labels[observed]
    scores = (probs[observed].argmax(axis=1) == gold).astype(float)
    if comparator:
        _, _, _, right = align_predictions(predictions, load_predictions(comparator))
        scores -= (right[observed].argmax(axis=1) == gold).astype(float)
    report = group_interval([r["group_id"] for r in ordered], scores, seed, repeats)
    report["metric"] = "paired_accuracy_difference" if comparator else "row_accuracy"
    return report


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-csv", required=True, type=Path)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--comparator")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--repeats", type=int, default=2000)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.test_csv, args.predictions, args.comparator, args.seed, args.repeats),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
