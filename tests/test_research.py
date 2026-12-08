"""Research tools verified against explicitly synthetic, non-physics fixtures."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.calibration import calibrate_candidate, reliability
from src.data_loader import validate_features
from src.experiments import compare_runs, development_batch, stability_summary
from src.preprocessing import make_pipeline
from src.quality import drift_report, quality_summary
from src.research_context import research_context
from src.research_report import research_html
from src.robustness import robustness_report, effective_size, slice_metrics
from src.train import train_experiment


def test_reliability_analytic_bins_and_boundaries():
    result = reliability([0, 1, 0, 1], [0.0, 1.0, 0.5, 0.5])
    assert result["brier_score"] == 0.125
    assert result["ece_10_bins"] == 0
    assert sum(row["count"] for row in result["bins"]) == 4
    assert result["bins"][-1]["bin_upper"] == 1
    assert len(result["bins"]) == 3


@pytest.mark.parametrize(
    "y,scores", [([], []), ([0, 2], [0.1, 0.2]), ([0], [1.1]), ([1], [float("nan")])]
)
def test_bad_reliability_inputs(y, scores):
    with pytest.raises(ValueError):
        reliability(y, scores)


def test_calibration_only_fits_training_targets(synthetic_events, monkeypatch):
    train = synthetic_events.head(200)
    validation = pd.DataFrame({"target": [0, 1, 0, 1], "signal_score": [0.1, 0.8, 0.4, 0.9]})
    original = copy.deepcopy(validation)

    def crossfit(model, x, y, **kwargs):
        assert x.index.tolist() == train.index.tolist()
        assert kwargs["cv"].n_splits == 3
        scores = np.where(np.asarray(y) == 1, 0.8, 0.2)
        return np.column_stack([1 - scores, scores])

    monkeypatch.setattr("src.calibration.cross_val_predict", crossfit)
    bundle = {"pipeline": make_pipeline(DummyClassifier())}
    first = calibrate_candidate(train, validation, bundle)
    validation.target = 1 - validation.target
    second = calibrate_candidate(train, validation, bundle)
    assert (first["coefficient"], first["intercept"]) == (
        second["coefficient"],
        second["intercept"],
    )
    pd.testing.assert_series_equal(validation.signal_score, original.signal_score)
    assert first["deployment_changed"] is False


def test_drift_identical_shift_missing_and_empty_feature(synthetic_events):
    identical = drift_report(synthetic_events, synthetic_events)
    assert all(row["ks_distance"] == row["psi"] == 0 for row in identical["features"])
    incoming = synthetic_events.copy()
    incoming["DER_mass_vis"] += 100
    incoming["PRI_tau_pt"] = -999
    result = {row["feature"]: row for row in drift_report(synthetic_events, incoming)["features"]}
    assert result["DER_mass_vis"]["ks_distance"] == 1
    assert result["DER_mass_vis"]["outside_training_range"] == 1
    assert result["PRI_tau_pt"]["incoming_missing"] == 1
    assert result["PRI_tau_pt"]["ks_distance"] is None
    assert quality_summary(incoming)["features"][13]["observed"] == 0
    with pytest.raises(ValueError):
        drift_report(synthetic_events, incoming.drop(columns=["PRI_tau_pt"]))


def test_subgroup_yields_preserve_parent_weights_and_toy_weights(synthetic_events):
    train, validation = synthetic_events.head(160), synthetic_events.tail(80)
    model = make_pipeline(DummyClassifier(strategy="prior")).fit(
        validate_features(train), train.Label.map({"b": 0, "s": 1})
    )
    rows = pd.DataFrame(
        {
            "target": validation.Label.map({"b": 0, "s": 1}).to_numpy(),
            "signal_score": model.predict_proba(validate_features(validation))[:, 1],
            "evaluation_weight": validation.Weight.to_numpy(),
        }
    )
    original = validation.copy(deep=True)
    result = robustness_report(train, validation, rows, {"pipeline": model, "threshold": 0})
    jets = [row for row in result["slices"] if row["slice"].startswith("jets =")]
    assert sum(row["signal_yield"] for row in jets) == pytest.approx(
        result["baseline"]["signal_yield"]
    )
    assert sum(row["background_yield"] for row in jets) == pytest.approx(
        result["baseline"]["background_yield"]
    )
    for row in result["sensitivity"][:3]:
        assert row["recall"] == result["baseline"]["recall"]
    pd.testing.assert_frame_equal(original, validation)
    assert effective_size([1, 1, 1]) == 3
    assert effective_size([0, 0]) == 0
    assert slice_metrics([0, 0], [0.2, 0.8], [1, 2], 0.5)["roc_auc"] is None
    assert slice_metrics([0, 0], [0.2, 0.8], [1, 2], 0.5)["recall"] is None


def test_development_never_tests_or_promotes_and_context_is_exact(
    synthetic_events, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "src.train.load_data", lambda *args: (synthetic_events.copy(), len(synthetic_events))
    )
    protected = [0, 1, 2, 3]
    (tmp_path / "models").mkdir()
    (tmp_path / "models/best.joblib").write_bytes(b"frozen")
    (tmp_path / "reports/metrics").mkdir(parents=True)
    (tmp_path / "reports/metrics/latest.json").write_text("frozen")
    report = train_experiment(
        200, ["baseline"], root=tmp_path, development_only=True, protected_event_ids=protected
    )
    assert report["test"] is None and report["test_evaluated"] is False
    assert all(not set(ids) & set(protected) for ids in report["split_event_ids"].values())
    assert (tmp_path / "models/best.joblib").read_bytes() == b"frozen"
    assert (tmp_path / "reports/metrics/latest.json").read_text() == "frozen"
    source = tmp_path / "source.csv"
    synthetic_events.to_csv(source, index=False)
    train, validation, rows, meta, _ = research_context(report, tmp_path, source)
    assert train.EventId.tolist() == report["split_event_ids"]["train"]
    assert (
        validation.EventId.tolist()
        == rows.EventId.tolist()
        == report["split_event_ids"]["validation"]
    )
    assert not set(train.EventId) & set(report["split_event_ids"]["test"])
    assert len(meta["model_sha256"]) == 64
    table, errors = compare_runs(tmp_path)
    assert len(table) == 1 and not errors
    assert table.scope.iloc[0] == "development_only"
    assert stability_summary(table).runs.iloc[0] == 1
    # Source feature tampering fails the score reproduction check for a feature-sensitive model
    # is covered by using a real logistic development pipeline below.
    logistic = train_experiment(
        200, ["logistic"], root=tmp_path, development_only=True, protected_event_ids=protected
    )
    modified = synthetic_events.copy()
    modified["DER_mass_vis"] += 100
    modified.to_csv(source, index=False)
    with pytest.raises(ValueError, match="reproduce"):
        research_context(logistic, tmp_path, source)


def test_batch_manifest_and_protection(synthetic_events, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.train.load_data", lambda *args: (synthetic_events.copy(), len(synthetic_events))
    )
    anchor = {
        "run_id": "synthetic_anchor",
        "split_sizes": [2, 2, 2],
        "split_event_ids": {"train": [0, 1], "validation": [2, 3], "test": [4, 5]},
    }
    result = development_batch(
        anchor, sizes=[100], seeds=[42, 43], names=["baseline"], root=tmp_path
    )
    assert result["status"] == "complete" and len(result["runs"]) == 2
    for run in result["runs"]:
        report = json.loads((tmp_path / f"reports/metrics/{run}.json").read_text())
        assert report["test"] is None
        assert set(report["protected_event_ids"]) == {2, 3, 4, 5}
    with pytest.raises(ValueError):
        development_batch(anchor, sizes=[100, 100], root=tmp_path)


def test_research_report_escapes_text_and_omits_event_ids():
    report = {
        "run_id": "<script>alert(1)</script>",
        "selected_model": "synthetic",
        "validation": {
            "synthetic": {
                key: 0.5 for key in ["roc_auc", "precision", "recall", "f1", "ams", "threshold"]
            }
        },
        "test": None,
        "split_event_ids": {"train": [123456789]},
    }
    html = research_html(report)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
    assert "123456789" not in html
    assert "Original frozen final test assessment" not in html
