import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from bangla_absa.data.importers import read_records
from bangla_absa.data.release_csv import convert_release
from bangla_absa.data.schema import labels_array
from bangla_absa.io import file_hash, read_json


class TestReleaseCSV(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "prepared"
        self.files = {}
        for index, split in enumerate(("train", "validation", "test")):
            self.files[split] = self.root / (split + ".csv")
            self.make_file(split, index)

    def make_file(self, split, index, **changes):
        row = dict(
            id=str(index),
            text=f"ভালো পণ্য {index}",
            aspect="Product",
            sentiment="Positive",
            label="product_positive",
            split=split,
            language="bn",
            group_id=f"g{index}",
        )
        row.update(changes)
        with self.files[split].open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    def test_preserves_ids_groups_text_and_missing_labels(self):
        convert_release(self.root, self.output)
        rows = read_records(self.output / "reviews.jsonl")
        self.assertEqual(labels_array(rows).tolist(), [[2, -1, -1]] * 3)
        self.assertEqual(rows[-1]["text"], "ভালো পণ্য 2")
        self.assertEqual(rows[-1]["group_id"], "g2")
        self.assertEqual(
            read_json(self.output / "splits.json"), {"0": "train", "1": "validation", "2": "test"}
        )
        summary = read_json(self.output / "release_audit.json")
        self.assertEqual(summary["test_counts"]["Product"]["Positive"], 1)
        self.assertEqual(summary["splits"]["test"]["sha256"], file_hash(self.files["test"]))
        with self.assertRaises(FileExistsError):
            convert_release(self.root, self.output)

    def test_rejects_invalid_inputs_and_leaves_no_partial_output(self):
        for changes in (
            {"id": "0"},
            {"group_id": "g0"},
            {"group_id": ""},
            {"label": "shop_negative"},
            {"aspect": "Delivery"},
            {"sentiment": "Maybe"},
            {"text": ""},
            {"text": "ভালো পণ্য 0"},
        ):
            with self.subTest(changes=changes):
                self.make_file("test", 2, **changes)
                with self.assertRaises(ValueError):
                    convert_release(self.root, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_misplaced_and_missing_file(self):
        self.files["test"].write_bytes(self.files["train"].read_bytes())
        with self.assertRaises(ValueError):
            convert_release(self.root, self.output)
        self.files["test"].unlink()
        with self.assertRaises(FileNotFoundError):
            convert_release(self.root, self.output)

    def test_checks_manifest(self):
        manifest = self.root / "hashes.csv"
        manifest.write_text(
            "file,sha256\n"
            + "".join(f"splits/{name}.csv,{file_hash(path)}\n" for name, path in self.files.items())
        )
        self.make_file("test", 2, text="different source text")
        with self.assertRaisesRegex(ValueError, "checksum"):
            convert_release(self.root, self.output, manifest)
        self.assertFalse(self.output.exists())


class TestGroupInterval(TestCase):
    def test_one_draw_per_group_preserves_within_group_dependence(self):
        from bangla_absa.evaluation.release_groups import group_interval

        result = group_interval(["a", "a", "a", "b"], [1, 1, 1, 0], seed=7, repeats=500)
        self.assertEqual(result["estimate"], 0.75)
        self.assertEqual(result["ci95"], [0.0, 1.0])
        self.assertEqual(result["groups"], 2)
        with self.assertRaises(ValueError):
            group_interval(["a", "a"], [1, 0])

    def test_joins_predictions_by_id_and_checks_gold(self):
        import numpy as np

        from bangla_absa.evaluation.predictions import save_predictions
        from bangla_absa.evaluation.release_groups import summarize

        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "test.csv"
            path.write_text(
                "id,text,aspect,sentiment,label,split,language,group_id\n"
                "a,one,Product,Positive,product_positive,test,bn,g0\n"
                "b,two,Shop,Positive,shop_positive,test,bn,g1\n",
                encoding="utf-8-sig",
            )
            y = np.array([[-1, 2, -1], [2, -1, -1]])
            p = np.zeros((2, 3, 3))
            p[:, :, 2] = 1
            left, right = root / "left.json", root / "right.json"
            save_predictions(left, ["b", "a"], y, p, "test", 17, "L")
            save_predictions(right, ["a", "b"], y[::-1], p[::-1], "test", 17, "R")
            self.assertEqual(summarize(path, left)["estimate"], 1.0)
            self.assertEqual(summarize(path, left, right)["estimate"], 0.0)
            save_predictions(left, ["b", "a"], y[::-1], p, "test", 17, "L")
            with self.assertRaisesRegex(ValueError, "labels or masks"):
                summarize(path, left)
