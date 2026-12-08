"""Real validation integration: intervals, stale-result protection and frozen artifacts."""

import hashlib
import json

from streamlit.testing.v1 import AppTest

from src.threshold_analysis import load_validation_snapshot
from src.uncertainty import bootstrap_validation
from src.utils import ROOT


def main():
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    run = report["run_id"]
    paths = [
        ROOT / path
        for path in [
            "reports/metrics/latest.json",
            f"reports/metrics/{run}.json",
            "models/best.joblib",
            f"models/{run}.joblib",
            f"reports/validation/{run}.csv",
            f"reports/validation/{run}.json",
        ]
    ]
    before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    rows, metadata = load_validation_snapshot(report)
    app = AppTest.from_file("app.py", default_timeout=120).run()
    app.sidebar.radio[0].set_value("Model Performance").run()
    next(widget for widget in app.selectbox if widget.label == "Bootstrap replicates").set_value(
        200
    ).run()
    next(
        widget for widget in app.button if widget.label == "Calculate validation uncertainty"
    ).click().run()
    assert not app.exception and not app.error
    result = app.session_state["validation_uncertainty"][1]
    expected = bootstrap_validation(
        rows.target,
        rows.signal_score,
        rows.evaluation_weight,
        metadata["saved_threshold"],
        n_resamples=200,
    )
    assert result["intervals"] == expected["intervals"]
    assert result["snapshot_sha256"] == metadata["csv_sha256"]
    assert any("sparse-tail" in warning.value for warning in app.warning)
    next(widget for widget in app.slider if widget.label == "Validation threshold").set_value(
        0.5
    ).run()
    assert any("Recalculate" in message.value for message in app.info)
    assert not any(
        "metric" in frame.value.columns and "lower" in frame.value.columns
        for frame in app.dataframe
    )
    next(
        widget for widget in app.button if widget.label == "Calculate validation uncertainty"
    ).click().run()
    assert app.session_state["validation_uncertainty"][1]["threshold"] == 0.5
    next(widget for widget in app.selectbox if widget.label == "Confidence level").set_value(
        0.90
    ).run()
    assert any("Recalculate" in message.value for message in app.info)
    assert not app.exception and not app.error
    assert before == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    # Store genuine diagnostics only in the already ignored validation directory.
    result = bootstrap_validation(
        rows.target, rows.signal_score, rows.evaluation_weight, metadata["saved_threshold"]
    )
    result.update(run_id=run, snapshot_sha256=metadata["csv_sha256"])
    (ROOT / f"reports/validation/{run}_uncertainty.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "frozen_artifacts_unchanged": True,
                "intervals": result["intervals"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
