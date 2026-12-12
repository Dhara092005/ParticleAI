"""Public deployment checks with explicitly synthetic test fixtures, never scientific claims."""

import hashlib
import io
import zipfile

import pytest
from streamlit.testing.v1 import AppTest

from scripts.build_portfolio_runtime import build_runtime
from src.portfolio_runtime import decode_runtime
from src.train import train_experiment


@pytest.fixture
def public_runtime(tmp_path, synthetic_events, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda *a, **k: (synthetic_events.copy(), 240))
    report = train_experiment(240, ["baseline"], root=tmp_path)
    csv = tmp_path / "synthetic-test-only.csv"
    synthetic_events.to_csv(csv, index=False)
    output = tmp_path / "runtime.zip"
    before = (tmp_path / "reports/metrics/latest.json").read_bytes()
    metadata = build_runtime(output, tmp_path, csv)
    assert before == (tmp_path / "reports/metrics/latest.json").read_bytes()
    payload = output.read_bytes()
    bundle, rows, exported = decode_runtime(payload, metadata["sha256"])
    assert set(rows.EventId) == set(report["split_event_ids"]["train"])
    assert not set(rows.EventId) & set(report["split_event_ids"]["test"])
    assert not set(rows.EventId) & set(report["split_event_ids"]["validation"])
    return payload, metadata, (bundle, rows, exported)


def test_runtime_digest_checked_before_deserialization(public_runtime, monkeypatch):
    payload, metadata, _ = public_runtime
    monkeypatch.setattr(
        "src.portfolio_runtime.joblib.load", lambda *a: pytest.fail("Unverified artifact executed")
    )
    with pytest.raises(ValueError, match="integrity"):
        decode_runtime(payload + b"tampering", metadata["sha256"])


def test_runtime_rejects_unexpected_archive_content(public_runtime):
    payload, _, _ = public_runtime
    content = io.BytesIO(payload)
    with zipfile.ZipFile(content, "a") as archive:
        archive.writestr("../private.txt", "unexpected")
    altered = content.getvalue()
    with pytest.raises(ValueError, match="Unexpected"):
        decode_runtime(altered, hashlib.sha256(altered).hexdigest())


def test_public_views_have_no_mutation_controls_and_predict(public_runtime, monkeypatch):
    _, _, loaded = public_runtime
    monkeypatch.setattr("src.portfolio_ui.runtime", lambda: loaded)
    app = AppTest.from_string("from src.portfolio_ui import render\nrender()").run(timeout=30)
    assert not app.exception and not app.error
    for page in [
        "Scientific analysis",
        "Model results",
        "Single event",
        "Batch prediction",
        "About",
    ]:
        app.sidebar.radio[0].set_value(page).run(timeout=30)
        assert not app.exception and not app.error, page
        assert not {
            "Run experiment",
            "Activate",
            "Create administrator",
            "Download / verify official dataset",
        } & {b.label for b in app.button}
        if page == "Single event":
            next(b for b in app.button if b.label == "Classify event").click().run()
            assert not app.exception and not app.error
            assert any(m.label == "Raw signal score" for m in app.metric)


def test_public_missing_runtime_reports_actionable_error(monkeypatch):
    def unavailable():
        raise ValueError("Bad digest")

    monkeypatch.setattr("src.portfolio_ui.runtime", unavailable)
    app = AppTest.from_string("from src.portfolio_ui import render\nrender()").run(timeout=30)
    assert not app.exception
    assert "could not be loaded" in app.error[0].value
    assert not app.get("file_uploader")
