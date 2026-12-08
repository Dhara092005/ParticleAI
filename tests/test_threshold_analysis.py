"""Threshold and leakage safeguards on explicitly synthetic, non-physics fixtures."""

import copy

import numpy as np
import pytest

from src.data_loader import FEATURES
from src.evaluate import ams, evaluate, normalised_weights
from src.preprocessing import encode_labels
from src.threshold_analysis import (
    load_validation_snapshot,
    operating_points,
    prepare_validation_snapshot,
    recall_operating_points,
    save_validation_snapshot,
    threshold_curve,
    threshold_metrics,
)
from src.train import train_experiment
from src.utils import write_json


@pytest.fixture
def synthetic_validation_run(synthetic_events, tmp_path):
    """Artificial data and a known score mapping; never substitute for CERN data."""
    frame = synthetic_events.copy()
    frame["DER_mass_vis"] = frame.EventId.astype(float)
    signal = frame.loc[frame.Label == "s", "EventId"].head(2).tolist()
    background = frame.loc[frame.Label == "b", "EventId"].head(2).tolist()
    ids = [signal[1], background[0], signal[0], background[1]]
    rest = frame.loc[~frame.EventId.isin(ids), "EventId"].tolist()
    validation = frame.set_index("EventId").loc[ids].reset_index()
    scores = np.array([0.95, 0.7, 0.6, 0.1])
    counts = frame.Label.value_counts().to_dict()
    metrics = evaluate(
        encode_labels(validation.Label), scores, normalised_weights(validation, counts), 0.8
    )
    report = {
        "run_id": "synthetic_test_run",
        "selected_model": "test_model",
        "population": len(frame),
        "split_sizes": [len(rest) - 2, 4, 2],
        "split_event_ids": {"train": rest[:-2], "validation": ids, "test": rest[-2:]},
        "validation": {"test_model": metrics},
        "test": {"frozen_marker": "unchanged"},
    }
    return frame, validation, scores, counts, report


def test_exact_point_uses_inclusive_threshold_and_separate_physical_yields():
    point = threshold_metrics([1, 0, 1, 0], [0.8, 0.8, 0.4, 0.1], [2, 3, 5, 7], 0.8)
    assert (point["tp"], point["fp"], point["fn"], point["tn"]) == (1, 1, 1, 1)
    assert point["precision"] == point["recall"] == point["f1"] == 0.5
    assert point["signal_yield"] == 2
    assert point["background_yield"] == 3
    assert point["ams"] == pytest.approx(ams(2, 3))
    assert point["selected_events"] == 2
    rejected = threshold_metrics([1, 0], [1.0, 0.0], [1.0, 2.0], 1.000001)
    assert rejected["selected_events"] == rejected["ams"] == rejected["f1"] == 0


@pytest.mark.parametrize(
    "labels,scores,weights",
    [
        ([], [], []),
        ([0, 1], [0.2], [1, 1]),
        ([1, 1], [0.2, 0.8], [1, 1]),
        ([0, 2], [0.2, 0.8], [1, 1]),
        ([0, 1], [np.nan, 0.8], [1, 1]),
        ([0, 1], [-0.1, 0.8], [1, 1]),
        ([0, 1], [0.1, 1.1], [1, 1]),
        ([0, 1], [0.1, 0.8], [1, -1]),
        ([0, 1], [0.1, 0.8], [1, np.inf]),
    ],
)
def test_invalid_threshold_vectors(labels, scores, weights):
    with pytest.raises(ValueError):
        threshold_metrics(labels, scores, weights, 0.5)


@pytest.mark.parametrize("threshold", [-0.01, np.inf, np.nan, 1.1])
def test_invalid_threshold_value(threshold):
    with pytest.raises(ValueError):
        threshold_metrics([0, 1], [0.1, 0.8], [1, 1], threshold)


def test_grid_tradeoffs_and_preview_do_not_change_saved_choice():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.4, 0.7, 0.9])
    weights = np.array([2.0, 1.0, 3.0, 1.0])
    before = [array.copy() for array in [y, scores, weights]]
    curve = threshold_curve(y, scores, weights, 0.8)
    assert curve.threshold.is_monotonic_increasing
    assert (np.diff(curve.selected_events) <= 0).all()
    assert (np.diff(curve.recall) <= 0).all()
    assert 0.5 in curve.threshold.values and 0.8 in curve.threshold.values
    assert curve.iloc[-1].selected_events == 0
    comparison = operating_points(y, scores, weights, 0.8, 0.3)
    saved = comparison.iloc[0]
    assert saved.threshold == 0.8 and saved.recall == 0.5
    assert comparison.iloc[-1].threshold == 0.3 and comparison.iloc[-1].recall == 1
    for array, expected in zip([y, scores, weights], before):
        np.testing.assert_array_equal(array, expected)


def test_recall_targets_keep_ties_and_use_highest_feasible_cutoff():
    y = np.array([1, 0, 1, 1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.7, 0.7, 0.2, 0.1])
    weights = np.array([1, 10, 2, 3, 20, 4, 30])
    points = recall_operating_points(y, scores, weights, [0.5, 0.8, 1.0])
    assert points.threshold.tolist() == [0.7, 0.2, 0.2]
    assert points.recall.tolist() == [0.75, 1.0, 1.0]
    assert points.fp.tolist() == [2, 2, 2]
    assert points.iloc[0].false_positive_rate == pytest.approx(2 / 3)
    for point in points.to_dict("records"):
        above = threshold_metrics(y, scores, weights, np.nextafter(point["threshold"], np.inf))
        assert above["recall"] < point["target_recall"]
        for threshold in np.r_[0, scores]:
            alternative = threshold_metrics(y, scores, weights, threshold)
            if alternative["recall"] >= point["target_recall"]:
                assert alternative["fp"] >= point["fp"]
    comparison = operating_points(y, scores, weights, 0.9, 0.5)
    assert not comparison.isna().any().any()
    __import__("json").dumps(comparison.to_dict("records"), allow_nan=False)


@pytest.mark.parametrize("targets", [[], [0], [-0.1], [1.01], [np.nan], [np.inf], [[0.5]]])
def test_recall_targets_reject_invalid_targets(targets):
    with pytest.raises(ValueError, match="Recall targets"):
        recall_operating_points([0, 1], [0.1, 0.9], [1, 1], targets)


def test_snapshot_round_trip_and_integrity(synthetic_validation_run, tmp_path):
    _, validation, scores, counts, report = synthetic_validation_run
    original = copy.deepcopy(report)
    saved, metadata = save_validation_snapshot(report, validation, scores, counts, tmp_path)
    loaded, loaded_metadata = load_validation_snapshot(report, tmp_path)
    np.testing.assert_array_equal(saved.signal_score, loaded.signal_score)
    np.testing.assert_array_equal(saved.evaluation_weight, loaded.evaluation_weight)
    assert loaded_metadata["scope"] == "validation_only"
    assert loaded.EventId.tolist() == report["split_event_ids"]["validation"]
    assert report == original
    assert metadata["source"] == "training"
    cache = tmp_path / "reports/validation/synthetic_test_run.csv"
    cache.write_bytes(cache.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="integrity"):
        load_validation_snapshot(report, tmp_path)


def test_reconstruction_only_predicts_saved_validation_and_freezes_artifacts(
    synthetic_validation_run, tmp_path, monkeypatch
):
    frame, _, scores, _, report = synthetic_validation_run
    run_id = report["run_id"]
    report_path = tmp_path / f"reports/metrics/{run_id}.json"
    write_json(report_path, report)
    write_json(tmp_path / "reports/metrics/latest.json", report)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/best.joblib").write_bytes(b"synthetic-model-marker")
    (tmp_path / f"models/{run_id}.joblib").write_bytes(b"synthetic-model-marker")
    frozen = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    data_path = tmp_path / "synthetic_input.csv"
    frame.to_csv(data_path, index=False)
    ids = report["split_event_ids"]["validation"]
    calls = []

    class ValidationOnlySpy:
        def predict_proba(self, inputs):
            assert list(inputs) == FEATURES
            observed = inputs.DER_mass_vis.astype(int).tolist()
            assert observed == ids
            assert not set(observed) & set(report["split_event_ids"]["test"])
            calls.append(observed)
            return np.column_stack([1 - scores, scores])

    bundle = {
        "run_id": run_id,
        "model_name": "test_model",
        "threshold": 0.8,
        "features": FEATURES,
        "pipeline": ValidationOnlySpy(),
    }
    monkeypatch.setattr("src.threshold_analysis.joblib.load", lambda *a, **k: bundle)
    rows, _ = prepare_validation_snapshot(run_id, tmp_path, data_path)
    assert rows.EventId.tolist() == ids and len(calls) == 1
    for path, content in frozen.items():
        assert path.read_bytes() == content
    # Cached diagnostics must work without any raw dataset or model loading.
    data_path.unlink()
    monkeypatch.setattr(
        "src.threshold_analysis.joblib.load",
        lambda *a, **k: pytest.fail("Cached diagnostics loaded a model"),
    )
    prepare_validation_snapshot(run_id, tmp_path, data_path)
    assert len(calls) == 1


def test_overlapping_partitions_and_metric_drift_fail_closed(synthetic_validation_run, tmp_path):
    _, validation, scores, counts, report = synthetic_validation_run
    overlap = copy.deepcopy(report)
    overlap["split_event_ids"]["train"].append(overlap["split_event_ids"]["validation"][0])
    with pytest.raises(ValueError, match="overlap"):
        save_validation_snapshot(overlap, validation, scores, counts, tmp_path)
    drift = copy.deepcopy(report)
    drift["validation"]["test_model"]["roc_auc"] = 0.01
    with pytest.raises(ValueError, match="ROC-AUC"):
        save_validation_snapshot(drift, validation, scores, counts, tmp_path)


def test_training_automatically_persists_only_validation(synthetic_events, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.train.load_data", lambda *a, **k: (synthetic_events, len(synthetic_events))
    )
    report = train_experiment(240, ["logistic"], root=tmp_path)
    rows, _ = load_validation_snapshot(report, tmp_path)
    assert set(rows.EventId) == set(report["split_event_ids"]["validation"])
    assert not set(rows.EventId) & set(report["split_event_ids"]["test"])
    bundle_path = tmp_path / f"models/{report['run_id']}.joblib"
    assert bundle_path.exists()
