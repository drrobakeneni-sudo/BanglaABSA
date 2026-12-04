import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from bangla_absa.config import TrainingConfig, tiny_config
from bangla_absa.data.importers import read_records, write_records
from bangla_absa.data.splits import make_splits
from bangla_absa.evaluation.predictions import load_predictions, save_predictions
from bangla_absa.io import read_json
from bangla_absa.models.registry import build_model
from bangla_absa.training.trainer import fit_run, predict_run


def test_roundtrip_unicode_line_separators_and_generator(tmp_path):
    rows = [{"review_id": "1", "text": "বাংলা\u2028text\u0085end", "labels": {}}]
    path = tmp_path / "data.jsonl"
    write_records(path, iter(rows))
    assert read_records(path) == rows
    path.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8-sig")
    assert read_records(path) == rows


def test_rejects_scalar_prediction_probability(tmp_path):
    path = tmp_path / "p.json"
    y = np.array([[0, -1, -1]])
    p = np.full((1, 3, 3), 1 / 3)
    save_predictions(path, ["id"], y, p, "test", 17, "checkpoint")
    payload = read_json(path)
    payload["rows"][0]["probabilities"] = [1 / 3]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="three probabilities"):
        load_predictions(path)


def test_repeat_keeps_seed_specific_branch_configs(tmp_path, monkeypatch):
    from bangla_absa import cli
    from bangla_absa.io import write_json

    data = tmp_path / "records.jsonl"
    write_records(data, [])
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {})
    out = tmp_path / "out"
    configs = tmp_path / "cfg"
    for name in ("m4", "m5", "m6"):
        write_json(configs / f"{name}.json", {"model": {"name": name}, "training": {"seed": 1}})
    paths = []
    monkeypatch.setattr(
        cli, "execute", lambda records, manifest, cfg, directory, resume=False: paths.append(cfg)
    )
    cli.main(
        [
            "repeat",
            "--data",
            str(data),
            "--manifest",
            str(manifest),
            "--config",
            str(configs / "m6.json"),
            "--seeds",
            "17",
            "29",
            "--out",
            str(out),
        ]
    )
    for path, seed in zip(paths, [17, 29], strict=True):
        assert read_json(path)["training"]["seed"] == seed
        assert read_json(path.parent / "m4.json")["training"]["seed"] == seed


def test_svm_rejects_related_groups_in_calibration(records):
    model = build_model(tiny_config("svm"))
    train, val = records[:81], records[81:]
    train[0]["group_id"] = val[0]["group_id"] = "shared"
    with pytest.raises(ValueError, match="leakage"):
        model.fit(train, val)


def test_real_interruption_can_resume(records, tmp_path, monkeypatch):
    cfg = tiny_config("m4")
    train_cfg = TrainingConfig(epochs=2, batch_size=32, learning_rate=0.001)
    manifest = make_splits(records)
    baseline, resumed = tmp_path / "baseline", tmp_path / "interrupted"
    fit_run(records, manifest, cfg, train_cfg, baseline, mode="synthetic")
    original = torch.randperm
    count = 0

    def interrupt(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise KeyboardInterrupt()
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "randperm", interrupt)
        with pytest.raises(KeyboardInterrupt):
            fit_run(records, manifest, cfg, train_cfg, resumed, mode="synthetic")
    assert (resumed / "last.pt").exists()
    with pytest.raises(ValueError, match="mismatch"):
        fit_run(
            records,
            manifest,
            cfg,
            replace(train_cfg, seed=8),
            resumed,
            mode="synthetic",
            resume=True,
        )
    fit_run(records, manifest, cfg, train_cfg, resumed, mode="synthetic", resume=True)
    np.testing.assert_array_equal(
        predict_run(resumed, records[:4])[0], predict_run(baseline, records[:4])[0]
    )


def test_calibration_folds_and_missing_validation_class(records, tmp_path):
    model = build_model(tiny_config("svm")).fit(records[:81])
    for estimator in model.estimators:
        for fit_idx, calib_idx in estimator.cv:
            assert not set(fit_idx) & set(calib_idx)
    from bangla_absa.data.schema import labels_array

    validation = [r for r in records[81:] if r["labels"]["Shop"] != "Neutral"]
    model.fit(records[:81], validation)
    assert 1 not in labels_array(validation)[:, 1]
    before = model.predict_proba(records[:4])
    model.save(tmp_path)
    after = build_model(tiny_config("svm")).load(tmp_path).predict_proba(records[:4])
    np.testing.assert_allclose(after, before)
    np.testing.assert_allclose(after.sum(axis=-1), 1.0)


def test_binary_xgboost_with_sparse_class_codes(records, tmp_path):
    for row in records:
        if row["labels"]["Product"] == "Neutral":
            row["labels"]["Product"] = None
    model = build_model(tiny_config("m2", trees=3)).fit(records[:81], records[81:])
    probabilities = model.predict_proba(records[81:])
    assert (probabilities[:, 0, 1] == 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-6)
    model.save(tmp_path)
    np.testing.assert_allclose(
        build_model(tiny_config("m2")).load(tmp_path).predict_proba(records[81:]), probabilities
    )


def test_probability_cache_rejects_replaced_content(records, tmp_path):
    from bangla_absa.training.ensemble import prediction_cache

    run = tmp_path / "run"
    fit_run(
        records, make_splits(records), tiny_config("m1"), TrainingConfig(), run, mode="synthetic"
    )
    cache = tmp_path / "cache.npz"
    prediction_cache(cache, records[:2], run)
    np.savez_compressed(cache, probabilities=np.full((2, 3, 3), 1 / 3))
    with pytest.raises(ValueError, match="cache"):
        prediction_cache(cache, records[:2], run)


def test_cv_dispatches_requested_vote_on_held_out_data(records, tmp_path, monkeypatch):
    from dataclasses import asdict

    from bangla_absa import cli, experiments
    from bangla_absa.io import write_json
    from bangla_absa.training import folds

    manifest = make_splits(records)
    data = tmp_path / "reviews.jsonl"
    write_records(data, records)
    write_json(tmp_path / "splits.json", manifest)
    path = tmp_path / "equal_vote.json"
    write_json(path, {"mode": "synthetic", "model": asdict(tiny_config("equal_vote"))})
    calls = []

    def capture(rows, split, config, directory, resume=False):
        calls.append((set(split), config))
        assert {r["review_id"] for r in rows} == set(split)

    def predict(directory, rows):
        ids, _ = calls[-1]
        assert ids.isdisjoint({r["review_id"] for r in rows})
        return np.full((len(rows), 3, 3), 1 / 3), {}

    monkeypatch.setattr(experiments, "execute", capture)
    monkeypatch.setattr(folds, "predict_run", predict)
    cli.main(
        [
            "cv",
            "--data",
            str(data),
            "--manifest",
            str(tmp_path / "splits.json"),
            "--config",
            str(path),
            "--out",
            str(tmp_path / "cv"),
        ]
    )
    assert len(calls) == 5
    assert all(Path(config) == path for _, config in calls)


def test_sparse_ensemble_counts_only_observed_targets(records, tmp_path):
    from bangla_absa import ASPECTS
    from bangla_absa.experiments import evaluate_run
    from bangla_absa.training.ensemble import train_ensemble

    for i, row in enumerate(records):
        aspect = ASPECTS[i % 3]
        row["labels"] = {aspect: row["labels"][aspect]}
    cfg = TrainingConfig(epochs=1, batch_size=32)
    manifest = make_splits(records)
    run = tmp_path / "m6"
    train_ensemble(
        records,
        manifest,
        [tiny_config("m4"), tiny_config("m5")],
        [cfg, cfg],
        cfg,
        run,
        mode="synthetic",
    )
    metrics = evaluate_run(run, records, "test", tmp_path / "test")
    assert metrics["decisions"] == list(manifest.values()).count("test")
    assert metrics["fully_labeled_reviews"] == 0


def test_repeat_preserves_existing_snapshot(tmp_path, monkeypatch):
    from bangla_absa import cli
    from bangla_absa.io import write_json

    cfg = tmp_path / "m4.json"
    data = tmp_path / "data.jsonl"
    manifest = tmp_path / "splits.json"
    write_records(data, [])
    write_json(manifest, {})
    write_json(cfg, {"model": {"name": "m4"}, "training": {"seed": 17}})
    monkeypatch.setattr(cli, "execute", lambda *args, **kwargs: None)
    args = [
        "repeat",
        "--data",
        str(data),
        "--manifest",
        str(manifest),
        "--config",
        str(cfg),
        "--seeds",
        "17",
        "--out",
        str(tmp_path / "out"),
    ]
    cli.main(args)
    saved = tmp_path / "out/configs/seed-17/m4.json"
    old = saved.read_bytes()
    write_json(cfg, {"model": {"name": "m4", "heads": 8}, "training": {"seed": 17}})
    with pytest.raises(SystemExit):
        cli.main(args)
    assert saved.read_bytes() == old
