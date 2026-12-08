"""Verify live threshold controls against real saved validation data and frozen artifacts."""

import hashlib
import json

import pytest
from streamlit.testing.v1 import AppTest

from src.threshold_analysis import (
    load_validation_snapshot,
    recall_operating_points,
    threshold_metrics,
)
from src.utils import ROOT


def main() -> None:
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text(encoding="utf-8"))
    run_id = report["run_id"]
    paths = [
        ROOT / "reports/metrics/latest.json",
        ROOT / f"reports/metrics/{run_id}.json",
        ROOT / "models/best.joblib",
        ROOT / f"models/{run_id}.joblib",
        ROOT / f"reports/validation/{run_id}.csv",
        ROOT / f"reports/validation/{run_id}.json",
    ]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    rows, metadata = load_validation_snapshot(report)
    app = AppTest.from_file("app.py", default_timeout=90).run()
    app.sidebar.radio[0].set_value("Model Performance").run()
    assert not app.exception and not app.error
    assert [tab.label for tab in app.tabs] == ["Model evaluation", "Threshold analysis"]
    slider = next(widget for widget in app.slider if widget.label == "Validation threshold")
    assert slider.value == pytest.approx(metadata["saved_threshold"], abs=1e-12)
    slider.set_value(0.5).run()
    assert not app.exception and not app.error
    expected = threshold_metrics(rows.target, rows.signal_score, rows.evaluation_weight, 0.5)
    for metric, label in [
        ("ams", "Validation AMS"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1 score"),
    ]:
        value = next(widget for widget in app.metric if widget.label == label).value
        assert value == f"{expected[metric]:.4f}"
    targets = recall_operating_points(rows.target, rows.signal_score, rows.evaluation_weight)
    for point in targets.to_dict("records"):
        next(
            widget
            for widget in app.button
            if widget.label == f"Preview ≥{point['target_recall']:.0%} recall"
        ).click().run()
        assert not app.exception and not app.error
        slider = next(widget for widget in app.slider if widget.label == "Validation threshold")
        assert slider.value == pytest.approx(point["threshold"], abs=1e-12)
        assert (
            next(widget for widget in app.metric if widget.label == "Recall").value
            == f"{point['recall']:.4f}"
        )
    next(
        widget for widget in app.button if widget.label == "Reset to saved threshold"
    ).click().run()
    assert not app.exception and not app.error
    slider = next(widget for widget in app.slider if widget.label == "Validation threshold")
    assert slider.value == pytest.approx(metadata["saved_threshold"], abs=1e-12)
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert before == after
    print(
        "PASS: threshold slider, three recall-target previews, exact metrics, reset and frozen artifacts."
    )


if __name__ == "__main__":
    main()
