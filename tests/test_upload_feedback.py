"""CSV corrections and privacy checks use synthetic software fixtures only."""

import csv
import io

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import FEATURES, validate_features
from src.predict import predict_batch
from src.preprocessing import encode_labels
from src.train import build_model
from src.upload_validation import inspect_csv


def test_invalid_cells_identify_records_columns_and_keep_preview(synthetic_events):
    frame = synthetic_events.head(3).copy().astype(object)
    frame.loc[0, FEATURES[0]] = "invalid-secret-test-only"
    frame.loc[1, FEATURES[1]] = float("inf")
    frame.loc[1, "PRI_jet_num"] = 1.5
    checked = inspect_csv(frame.to_csv(index=False).encode())
    assert not checked.valid and checked.invalid_records == {1, 2}
    assert {(i["record"], i["column"]) for i in checked.issues if i["severity"] == "error"} == {
        (1, FEATURES[0]),
        (2, FEATURES[1]),
        (2, "PRI_jet_num"),
    }
    assert checked.frame.iloc[0][FEATURES[0]] == "invalid-secret-test-only"
    assert all("invalid-secret" not in str(issue) for issue in checked.issues)


def test_missing_values_are_allowed_and_scoring_preserves_model_context(synthetic_events):
    frame = synthetic_events.head(4).copy()
    frame.loc[0, FEATURES[0]] = np.nan
    frame.loc[1, FEATURES[1]] = -999
    checked = inspect_csv(frame.to_csv(index=False).encode())
    assert checked.valid and checked.missing_cells >= 2
    model = build_model("baseline")
    model.fit(validate_features(synthetic_events), encode_labels(synthetic_events.Label))
    bundle = {
        "pipeline": model,
        "threshold": 0.7,
        "run_id": "synthetic-test-run",
        "model_name": "baseline",
    }
    result = predict_batch(checked.frame, bundle)
    assert result.model_run_id.eq("synthetic-test-run").all()
    assert result.model_name.eq("baseline").all()
    assert result.threshold.eq(0.7).all()
    assert result.score_interpretation.str.contains("Uncalibrated").all()
    np.testing.assert_array_equal(result.signal_score, predict_batch(frame, bundle).signal_score)


@pytest.mark.parametrize(
    "problem", ["duplicate", "missing", "ragged", "empty", "utf8", "boolean", "size", "rows"]
)
def test_bad_files_block_classification(synthetic_events, problem):
    frame = synthetic_events.head(2).copy()
    content = frame.to_csv(index=False).encode()
    kwargs = {}
    if problem == "duplicate":
        content = content.replace(FEATURES[1].encode(), FEATURES[0].encode(), 1)
    elif problem == "missing":
        content = frame.drop(columns=FEATURES[0]).to_csv(index=False).encode()
    elif problem == "ragged":
        content += b"bad,row\n"
    elif problem == "empty":
        content = frame.head(0).to_csv(index=False).encode()
    elif problem == "utf8":
        content = b"\xff\xfe"
    elif problem == "boolean":
        frame[FEATURES[0]] = True
        content = frame.to_csv(index=False).encode()
    elif problem == "size":
        kwargs = {"max_bytes": 1}
    elif problem == "rows":
        kwargs = {"max_rows": 1}
    assert not inspect_csv(content, **kwargs).valid


def test_quoted_multiline_fields_do_not_change_data_record_number(synthetic_events):
    frame = synthetic_events.head(2).copy()
    frame["note"] = ["line one\nline two", "normal"]
    frame.loc[1, "PRI_jet_num"] = 9
    checked = inspect_csv(frame.to_csv(index=False).encode())
    assert any(
        issue["record"] == 2 and issue["column"] == "PRI_jet_num" for issue in checked.issues
    )


def test_issue_details_are_bounded_without_hiding_error_counts(synthetic_events):
    frame = synthetic_events.copy()
    frame["PRI_jet_num"] = 9
    checked = inspect_csv(frame.to_csv(index=False).encode())
    assert checked.error_count == len(frame) and len(checked.invalid_records) == len(frame)
    assert len(checked.issues) <= 200


def test_whitespace_missing_and_reserved_metadata_are_explicit(synthetic_events):
    frame = synthetic_events.head(2).copy().astype(object)
    frame.loc[0, FEATURES[0]] = "   "
    frame["model_run_id"] = "metadata-to-rename"
    checked = inspect_csv(frame.to_csv(index=False).encode())
    assert checked.valid and pd.isna(checked.frame.iloc[0][FEATURES[0]])
    assert any(
        issue["column"] == "model_run_id" and issue["severity"] == "warning"
        for issue in checked.issues
    )


def test_upload_ui_displays_corrections_without_scoring(synthetic_events, monkeypatch):
    frame = synthetic_events.head(2).copy()
    frame["PRI_jet_num"] = 9
    checked = inspect_csv(frame.to_csv(index=False).encode())
    monkeypatch.setattr("src.upload_validation.inspect_csv", lambda *a, **k: checked)
    app = AppTest.from_string(
        "from src.upload_ui import render_upload_check\nfrom src.upload_validation import inspect_csv\nrender_upload_check(inspect_csv(b'test-fixture'))"
    ).run(timeout=30)
    assert not app.exception
    assert "Input checks failed" in app.error[0].value
    table = next(table.value for table in app.dataframe if "correction" in table.value)
    assert table.column.eq("PRI_jet_num").any()


def test_malformed_numeric_scores_fail_closed_and_are_not_exported(synthetic_events):
    class Broken:
        def predict_proba(self, values):
            return np.tile([0.0, np.nan], (len(values), 1))

    with pytest.raises(ValueError, match="invalid classification scores"):
        predict_batch(synthetic_events.head(2), {"pipeline": Broken(), "threshold": 0.5})


def test_many_header_columns_are_rejected_before_quadratic_duplicate_checks():
    payload = io.StringIO()
    csv.writer(payload).writerow([f"metadata_{i}" for i in range(257)])
    assert not inspect_csv(payload.getvalue().encode()).valid
