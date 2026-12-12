"""First-run and model-readiness regression checks using synthetic software fixtures only."""

import json

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from src.registry import adopt_current
from src.setup_checks import DATA_FILE, Check, data_check, environment_check, model_check
from src.train import build_model, train_experiment


def test_environment_checks_missing_mismatched_and_platform_specific_packages(
    tmp_path, monkeypatch
):
    (tmp_path / "requirements-lock.txt").write_text(
        "ok==1.0\nwrong==2.0\nmissing==3.0\nignored==4.0 ; sys_platform == 'unknown-platform'\n"
    )
    seen = []

    def installed(name):
        from importlib.metadata import PackageNotFoundError

        seen.append(name)
        if name == "missing":
            raise PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr("src.setup_checks.version", installed)
    check = environment_check(tmp_path)
    assert not check.ready
    assert "wrong: installed 1.0, expected ==2.0" in check.detail
    assert "Missing dependency: missing" in check.detail
    assert seen == ["ok", "wrong", "missing"]


def test_environment_accepts_applicable_lock_and_rejects_wrong_python(tmp_path, monkeypatch):
    (tmp_path / "requirements-lock.txt").write_text("example==1.0\n")
    monkeypatch.setattr("src.setup_checks.version", lambda name: "1.0")
    monkeypatch.setattr("src.setup_checks.sys.version_info", (3, 12))
    assert environment_check(tmp_path).ready
    monkeypatch.setattr("src.setup_checks.sys.version_info", (3, 11))
    assert not environment_check(tmp_path).ready


def test_empty_install_never_creates_artifacts(tmp_path):
    assert not data_check(tmp_path).ready
    check, bundle = model_check(tmp_path)
    assert not check.ready and bundle is None
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def saved_setup(synthetic_events, tmp_path, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda *a, **k: (synthetic_events.copy(), 240))
    report = train_experiment(240, ["baseline"], root=tmp_path)
    return tmp_path, report


def test_ready_model_uses_registered_selection_without_legacy_files(saved_setup):
    root, report = saved_setup
    assert model_check(root)[0].ready
    adopt_current(root=root)
    (root / "models/best.joblib").unlink()
    (root / "reports/metrics/latest.json").unlink()
    check, bundle = model_check(root)
    assert check.ready and bundle["run_id"] == report["run_id"]
    artifact = root / f"models/{report['run_id']}.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tampering")
    assert not model_check(root)[0].ready


@pytest.mark.parametrize(
    "problem", ["schema", "threshold", "unfitted", "classes", "report", "missing_report", "corrupt"]
)
def test_broken_models_fail_closed(saved_setup, problem):
    root, report = saved_setup
    path = root / "models/best.joblib"
    bundle = joblib.load(path)
    if problem == "schema":
        bundle["features"] = bundle["features"][::-1]
    elif problem == "threshold":
        bundle["threshold"] = float("nan")
    elif problem == "unfitted":
        bundle["pipeline"] = build_model("baseline")
    elif problem == "classes":
        bundle["pipeline"].named_steps["model"].classes_ = [1, 0]
    elif problem == "report":
        report["run_id"] = "20200101T000000000000Z"
        (root / "reports/metrics/latest.json").write_text(json.dumps(report))
    elif problem == "missing_report":
        (root / "reports/metrics/latest.json").unlink()
    joblib.dump(bundle, path)
    if problem == "corrupt":
        path.write_bytes(b"not a model")
    check, loaded = model_check(root)
    assert not check.ready and loaded is None
    assert "restore" in check.detail


def setup_app(root):
    return AppTest.from_string(
        "from pathlib import Path\n"
        "import streamlit as st\n"
        "from src.setup_ui import render_setup\n"
        "def navigate(target):\n    st.session_state['destination'] = target\n"
        f"render_setup(navigate, Path({str(root)!r}))\n"
    ).run(timeout=30)


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_setup_refresh_enables_predictions_only_with_ready_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.setup_ui.environment_check", lambda root: Check(True, "Environment", "OK")
    )
    monkeypatch.setattr(
        "src.setup_ui.model_check", lambda root: (Check(False, "Model", "Train first"), None)
    )
    app = setup_app(tmp_path)
    assert not app.exception
    assert button(app, "Open batch prediction").disabled
    assert button(app, "Open single-event prediction").disabled
    assert any("src.train --sample 12000" in code.value for code in app.code)
    monkeypatch.setattr("src.setup_ui.model_check", lambda root: (Check(True, "Model", "OK"), {}))
    button(app, "Refresh readiness").click().run()
    assert not button(app, "Open batch prediction").disabled
    assert button(app, "Open single-event prediction").disabled
    button(app, "Open batch prediction").click().run()
    assert app.session_state["destination"] == "Batch Prediction"
    monkeypatch.setattr(
        "src.setup_ui.environment_check",
        lambda root: Check(False, "Environment", "Missing dependency"),
    )
    button(app, "Refresh readiness").click().run()
    assert button(app, "Open batch prediction").disabled


def test_dataset_validation_exposes_errors_and_checks_full_rows(
    tmp_path, synthetic_events, monkeypatch
):
    monkeypatch.setattr(
        "src.setup_ui.environment_check", lambda root: Check(True, "Environment", "OK")
    )
    path = tmp_path / DATA_FILE
    path.parent.mkdir(parents=True)
    path.write_text("invalid\n1\n")
    app = setup_app(tmp_path)
    button(app, "Validate local dataset").click().run()
    assert not app.exception
    assert "validation failed" in app.error[0].value
    synthetic_events.to_csv(path, index=False)
    button(app, "Validate local dataset").click().run()
    assert not app.exception and not app.error
    assert "240 rows" in app.success[0].value


def test_fresh_training_page_shows_initial_setup_instead_of_an_unusable_job(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.security.login_gate",
        lambda: {"name": "owner", "role": "admin", "mode": "local_owner_setup"},
    )
    monkeypatch.setattr("src.ui.render_sidebar", lambda pages: "Model Training")
    monkeypatch.setattr("src.registry.report_path", lambda: tmp_path / "absent.json")
    monkeypatch.setattr(
        "src.setup_ui.model_check", lambda root: (Check(False, "Model", "Not trained"), None)
    )
    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception and not app.error
    assert any("first saved experiment" in info.value for info in app.info)
    assert not any(item.label == "Run experiment" for item in app.button)
    assert button(app, "Open batch prediction").disabled


def test_batch_csv_can_be_prepared_but_not_classified_without_a_model(
    synthetic_events, monkeypatch
):
    from io import BytesIO

    monkeypatch.setattr(
        "src.security.login_gate",
        lambda: {"name": "owner", "role": "admin", "mode": "local_owner_setup"},
    )
    monkeypatch.setattr("src.ui.render_sidebar", lambda pages: "Batch Prediction")
    monkeypatch.setattr(
        "src.setup_checks.model_check", lambda: (Check(False, "Model", "Not trained"), None)
    )
    monkeypatch.setattr(
        "streamlit.file_uploader",
        lambda *a, **k: BytesIO(synthetic_events.head(2).to_csv(index=False).encode()),
    )
    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception and not app.error
    assert button(app, "Classify uploaded events").disabled
    assert any("prepare a CSV" in info.value for info in app.info)
